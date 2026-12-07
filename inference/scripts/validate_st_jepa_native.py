"""Implementation validation only: no PC/SA, candidate selection, or performance pilot."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'inference'))
from run_threeway_videophy import read,save,sha,stamp


def models():
    import torch
    from physics_guidance import VJEPA2Tokens
    c=read(ROOT/'runs/5b-perturbation-frequency-after-dataset-20261127/guide5.json')
    return VJEPA2Tokens(ROOT,c,torch.device('cuda:0'))


def load_pipeline():
    import torch
    from diffusers import CogVideoXPipeline,CogVideoXDPMScheduler
    pipe=CogVideoXPipeline.from_pretrained(ROOT/'ckpt/cogvideox-5b',torch_dtype=torch.bfloat16,local_files_only=True)
    pipe.scheduler=CogVideoXDPMScheduler.from_config(pipe.scheduler.config,timestep_spacing='trailing')
    for c in [pipe.vae,pipe.transformer,pipe.text_encoder]:c.eval().requires_grad_(False)
    pipe.enable_model_cpu_offload(device=torch.device('cuda:0'));pipe.vae.enable_slicing();pipe.vae.enable_tiling()
    return pipe


def scorer(out):
    import torch,numpy as np
    from decord import VideoReader,cpu
    from st_jepa_score import STScorer,preprocess,gram_energy,sketch
    enc=models();model=STScorer(enc)
    src=ROOT/'runs/5b-videophy-pair-gpu3-20261127/line_0001/cogvideox/prompt_000_seed_42.mp4'
    vr=VideoReader(str(src),ctx=cpu(0),num_threads=2)
    frames=vr.get_batch(np.rint(np.linspace(0,len(vr)-1,16)).astype(int)).asnumpy()
    raw=torch.from_numpy(frames).permute(3,0,1,2)[None].to('cuda',torch.float32)/127.5-1
    x=preprocess(raw);del raw
    start=time.perf_counter();grad,record=model.gradient(x)
    # Direction is fixed by gradient, only for numerical differentiation, not generation or tuning.
    direction=grad/grad.norm();analytic=float((grad.double()*direction.double()).sum())
    checks=[]
    for h in [.03,.01,.003,.001,.0003,.0001,.00003]:
        plus=model.score(x+h*direction)['energy'];minus=model.score(x-h*direction)['energy']
        numeric=(plus-minus)/(2*h);err=abs(numeric-analytic)/max(abs(analytic),1e-12)
        checks.append(dict(h=h,analytic=analytic,numeric=numeric,relative_error=err))
    with torch.enable_grad(),torch.autograd.graph.save_on_cpu(pin_memory=True):
        leaf=x.detach().requires_grad_(True)
        direct_energy=gram_energy(sketch(model.feature,leaf,model.directions,model.delta))
        direct,=torch.autograd.grad(direct_energy,leaf)
    gradient_error=float((direct.double()-grad.double()).norm()/direct.double().norm())
    random_checks=[]
    for seed in [20261205,20261206,20261207]:
        rng=torch.Generator(device='cuda').manual_seed(seed)
        v=torch.randn(x.shape,device=x.device,generator=rng);v/=v.norm()
        target=float((grad.double()*v.double()).sum());items=[]
        for h in [1.,.3,.1,.03,.01]:
            value=(model.score(x+h*v)['energy']-model.score(x-h*v)['energy'])/(2*h)
            items.append(dict(h=h,analytic=target,numeric=value,relative_error=abs(value-target)/max(abs(target),1e-12)))
        random_checks.append(dict(seed=seed,checks=items))
    save(out/'scorer_numerical_diagnostics.json',dict(gradient_aligned_derivatives=checks,random_directional_derivatives=random_checks,sequential=record,direct_energy=float(direct_energy),direct_vs_sequential_relative_error=gradient_error))
    validation_basis='FP32 random directional differences'
    high_precision=None
    if not all(min(r['relative_error'] for r in c['checks'])<.05 for c in random_checks):
        # A highly curved objective reaches the FP32 finite-difference noise
        # floor before its derivative converges. Keep all failures and require
        # an independently evaluated FP64 reference, without changing E.
        reference=out/'fp64_reference.json'
        if not reference.exists():raise RuntimeError('Native FP32 differences unresolved; run independent FP64 reference audit')
        high_precision=read(reference)
        assert high_precision['state']=='complete'
        assert abs(high_precision['fp32_record']['energy']-record['energy'])<1e-10
        assert abs(high_precision['fp32_record']['input_gradient_norm']-record['input_gradient_norm'])<1e-8
        assert all(c['relative_error']<.01 for c in high_precision['checks'][-2:])
        validation_basis='FP32 direct/recomputed AD plus two consecutive FP64 directional differences within1%; native FP32 FD failures preserved'
    assert gradient_error<.001,gradient_error
    assert record['max_recomputed_q_abs_error']<1e-5
    result=dict(state='passed',source_video=str(src),video_sha256=sha(src),token_shape=list(enc(x).shape),
        input_shape=list(x.shape),feature_dimension=len(model.feature(x)),gradient_aligned_derivatives=checks,random_directional_derivatives=random_checks,
        gradient=record,direct_vs_sequential_relative_error=gradient_error,validation_basis=validation_basis,high_precision_reference=high_precision,
        seconds=time.perf_counter()-start,peak_gpu_bytes=torch.cuda.max_memory_allocated(),
        source_hashes={n:sha(ROOT/n) for n in ['inference/st_jepa_score.py']})
    save(out/'scorer_validation.json',result)


def baseline(out):
    import torch
    from diffusers.utils import export_to_video
    from st_jepa_guidance import clean_prediction,native_clean_step
    pipe=load_pipeline();native=pipe.scheduler.step;checks=[];index=0
    def zero(model_output,old_pred_original_sample,timestep,timestep_back,sample,eta=0.,generator=None,return_dict=False,**kwargs):
        nonlocal index
        clone=torch.Generator(device=generator.device);clone.set_state(generator.get_state().clone())
        clean=clean_prediction(pipe.scheduler,model_output,timestep,sample)
        a=native(model_output,old_pred_original_sample,timestep,timestep_back,sample,eta=eta,generator=generator,return_dict=False,**kwargs)
        b=native_clean_step(pipe.scheduler,clean,old_pred_original_sample,timestep,timestep_back,sample,eta=eta,generator=clone,return_dict=False,**kwargs)
        assert torch.equal(a[0],b[0]) and torch.equal(a[1],b[1]) and torch.equal(generator.get_state(),clone.get_state())
        if index==25:torch.save(dict(clean=clean.cpu(),step_index=index,timestep=int(timestep)),out/'clean_step25.pt')
        checks.append(dict(step_index=index,timestep=int(timestep),sample_exact=True,history_exact=True,rng_exact=True));index+=1
        return b
    pipe.scheduler.step=zero
    scene=next(s for s in read(ROOT/'runs/5b-videophy-pair-gpu3-20261127/experiment.json')['scenes'] if s['line_1based']==1)
    torch.manual_seed(42);start=time.perf_counter()
    frames=pipe(prompt=scene['prompt'],height=480,width=720,num_frames=49,num_inference_steps=50,guidance_scale=6.,use_dynamic_cfg=True,generator=torch.Generator('cpu').manual_seed(42)).frames[0]
    video=out/'zero_guidance.mp4';export_to_video(frames,str(video),fps=8)
    ref=ROOT/'runs/5b-videophy-pair-gpu3-20261127/line_0001/cogvideox/prompt_000_seed_42.mp4'
    assert len(checks)==50 and sha(video)==sha(ref),'Full zero-guidance output differs from existing matched baseline'
    save(out/'scheduler_validation.json',dict(state='passed',native_checks=checks,mp4_sha256=sha(video),reference=str(ref),
        reference_sha256=sha(ref),seconds=time.perf_counter()-start,peak_gpu_bytes=torch.cuda.max_memory_allocated()))


def latent(out):
    import torch
    from st_jepa_guidance import STGuidance
    pipe=load_pipeline();enc=models();guide=STGuidance(pipe,enc,out)
    data=torch.load(out/'clean_step25.pt',map_location='cuda',weights_only=True)
    # Same actual clean estimate as the exact-zero native run; no guided video or PC produced here.
    result=guide.correct(data['clean'],25,data['timestep'])
    assert result.shape==data['clean'].shape and torch.isfinite(result).all()
    r=guide.records[0];assert 0<r['relative_correction_rms']<=.010001
    save(out/'latent_validation.json',dict(state='passed',record=r,clean_sha256=sha(out/'clean_step25.pt'),
        energy_direction_not_an_acceptance_gate=True,source_hashes={n:sha(ROOT/n) for n in ['inference/st_jepa_score.py','inference/st_jepa_guidance.py']}))


def vae_unit(out):
    import torch
    from st_jepa_guidance import decode_checkpointed_caches
    from physics_guidance import decode_with_cpu_offload
    pipe=load_pipeline();pipe.vae.to(dtype=torch.float32);pipe.vae.disable_gradient_checkpointing()
    rng=torch.Generator(device='cuda').manual_seed(20261203)
    x=torch.randn((1,5,16,8,8),device='cuda',generator=rng,requires_grad=True)
    with torch.autograd.graph.save_on_cpu(pin_memory=True):
        y=decode_with_cpu_offload(pipe,x)
        weight=torch.randn(y.shape,device='cuda',generator=rng)
        a,=torch.autograd.grad(y,x,grad_outputs=weight)
    z=x.detach().clone().requires_grad_(True)
    pipe.vae.enable_gradient_checkpointing();pipe.vae.decoder.gradient_checkpointing=False
    with torch.autograd.graph.save_on_cpu(pin_memory=True):
        yy=decode_checkpointed_caches(pipe,z)
        b,=torch.autograd.grad(yy,z,grad_outputs=weight)
    error=float((a.double()-b.double()).norm()/a.double().norm())
    assert torch.equal(y,yy) and error<1e-5,(float((y-yy).abs().max()),error)
    save(out/'vae_checkpoint_validation.json',dict(state='passed',shape=list(x.shape),decoded_shape=list(y.shape),output_exact=True,gradient_relative_error=error,temporal_chunks=2,causal_cache_gradients_preserved=True,source_sha256=sha(ROOT/'inference/st_jepa_guidance.py')))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['scorer','baseline','latent','vae_unit']);p.add_argument('--output',type=Path,required=True);a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    gpu=int(os.environ['CUDA_VISIBLE_DEVICES']);assert gpu in [0,3]
    with (ROOT.parent/f'.gpu{gpu}-research.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        import torch
        torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        torch.cuda.set_per_process_memory_fraction(.93)
        try:globals()[a.action](out)
        except BaseException as e:
            save(out/f'{a.action}_failure_{time.time_ns()}.json',dict(state='failed',error=repr(e),at=stamp()));raise
