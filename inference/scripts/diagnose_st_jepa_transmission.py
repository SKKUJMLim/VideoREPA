"""One-prompt causal transmission diagnostic, single step25 intervention on GPU3.

Baseline, physical-gradient impulse, and equal-RMS random impulse share the
same initial latent and diffusion RNG. Record actual transformer inputs and
trajectory divergence through final latent and raw VAE pixels. Not PC evaluation.
"""
import argparse
import fcntl
import gc
import os
from pathlib import Path
import sys
import time
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'inference'))
from run_threeway_videophy import read,save,sha,stamp
from validate_st_jepa_native import load_pipeline,models
from st_jepa_state_guidance import StateSTGuidance
from st_jepa_guidance import clean_prediction
from st_jepa_score import rms
from jepa_spectral_guidance import tensor_sha


def metrics(a,b):
    d=a.float()-b.float()
    return dict(rms=float(rms(d)),relative_rms=float(rms(d)/(rms(b)+1e-12)),
                max_abs=float(d.abs().max()),changed_fraction=float((a!=b).float().mean()))


class CapturedGuidance(StateSTGuidance):
    def gradient(self,clean,index):
        gradient,record=super().gradient(clean,index)
        g=gradient.detach().float().cpu()
        energy=g.square()
        save(self.folder/'gradient_distribution.json',dict(
            temporal_energy_fractions=(energy.sum((0,2,3,4))/energy.sum()).tolist(),
            channel_energy_fractions=(energy.sum((0,1,3,4))/energy.sum()).tolist(),
            top_one_percent_energy_fraction=float(energy.flatten().topk(max(1,g.numel()//100)).values.sum()/energy.sum()),
            maximum_over_rms=float(g.abs().max()/(rms(g)+1e-12))))
        torch.save(g,self.folder/'clean_gradient.pt')
        return gradient,record


def one_case(out,name,reference=None):
    from diffusers.utils import export_to_video
    folder=out/name;folder.mkdir(exist_ok=False)
    status=dict(state='running',case=name,started_at_utc=stamp())
    save(out/'status.json',status)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    pipe=load_pipeline();guide=None;encoder=None
    if name=='physical_impulse':
        encoder=models();guide=CapturedGuidance(pipe,encoder,folder,steps=[25],strength=.01)
    elif name=='random_impulse':
        guide=StateSTGuidance(pipe,None,folder,steps=[25],strength=.01)
        def random_gradient(clean,index):
            rng=torch.Generator('cpu').manual_seed(20261206)
            g=torch.randn(clean.shape,generator=rng).to(clean.device)
            return g,dict(energy_before=None,control='Isotropic Gaussian direction, equal global update RMS; private RNG')
        guide.gradient=random_gradient
    native=pipe.scheduler.step
    records=[];baseline=[];index=0;expected_input=None;actual_input=None;last_prediction=None

    def before_forward(module,args,kwargs):
        nonlocal actual_input
        actual_input=kwargs['hidden_states'][:1].detach().cpu()
        if expected_input is not None:
            assert torch.equal(actual_input,expected_input),'Corrected state did not reach transformer input'

    hook=pipe.transformer.register_forward_pre_hook(before_forward,with_kwargs=True)

    def traced_step(model_output,old_pred_original_sample,timestep,timestep_back,sample,
                    eta=0.,generator=None,return_dict=False,**kwargs):
        nonlocal index,expected_input,last_prediction
        i=index;index+=1
        assert actual_input is not None and torch.equal(actual_input,sample.detach().cpu())
        incoming=sample.detach().cpu()
        prediction=model_output.detach().float().cpu()
        clean=clean_prediction(pipe.scheduler,model_output,timestep,sample).detach().cpu()
        y,history=native(model_output,old_pred_original_sample,timestep,timestep_back,sample,
                         eta=eta,generator=generator,return_dict=return_dict,**kwargs)
        expected_input=y.to(sample.dtype).detach().cpu()
        entry=dict(step=i,timestep=int(timestep),next_transformer_input_expected_sha256=tensor_sha(expected_input),
                   actual_transformer_input_verified=True,noise_rng_sha256=tensor_sha(generator.get_state()))
        if reference is None:
            baseline.append(dict(input=incoming,model_output=prediction,clean=clean,next=expected_input,
                                 rng=generator.get_state().clone()))
        else:
            ref=reference[i]
            assert torch.equal(ref['rng'],generator.get_state()),'Diffusion RNG diverged'
            entry.update(input_vs_baseline=metrics(incoming,ref['input']),
                         prediction_vs_baseline=metrics(prediction,ref['model_output']),
                         clean_vs_baseline=metrics(clean,ref['clean']),
                         next_vs_baseline=metrics(expected_input,ref['next']))
            if i<=25:
                assert torch.equal(incoming,ref['input']) and torch.equal(prediction,ref['model_output'])
            if i<25:assert torch.equal(expected_input,ref['next'])
            if i in [25,26,30,35,40,45,49]:
                torch.save(dict(input=incoming,clean=clean,next=expected_input),folder/f'step_{i:02d}.pt')
        last_prediction=prediction
        records.append(entry)
        save(folder/'trace.json',records)
        save(out/'status.json',dict(state='running',case=name,completed_steps=index,updated_at_utc=stamp()))
        return y,history

    pipe.scheduler.step=traced_step
    # Resolve by source line rather than relying on ordering.
    prompt=next(s['prompt'] for s in read(ROOT/'runs/5b-st-jepa-score-full-20261203/experiment.json')['scenes'] if s['line_1based']==10)
    torch.manual_seed(42);start=time.perf_counter()
    latent=pipe(prompt=prompt,height=480,width=720,num_frames=49,num_inference_steps=50,
                guidance_scale=6.,use_dynamic_cfg=True,generator=torch.Generator('cpu').manual_seed(42),
                output_type='latent').frames
    assert torch.equal(latent.detach().cpu(),expected_input)
    hook.remove()
    torch.save(latent.detach().cpu(),folder/'final_latent.pt')
    with torch.no_grad():decoded=pipe.decode_latents(latent)
    raw=decoded.float().add(1).div(2).clamp(0,1).cpu()
    frames=pipe.video_processor.postprocess_video(video=decoded,output_type='pil')[0]
    export_to_video(frames,str(folder/'video.mp4'),fps=8)
    torch.save(raw,folder/'decoded_pixels.pt')
    save(folder/'manifest.json',dict(status='complete',case=name,prompt=prompt,seed=42,steps=50,
                                    intervention_steps=[] if name=='baseline' else [25],
                                    magnitude=0. if name=='baseline' else .01,
                                    seconds=time.perf_counter()-start,video_sha256=sha(folder/'video.mp4'),
                                    all_transformer_inputs_verified=True))
    if guide is not None:save(folder/'guidance.json',guide.records)
    del pipe,guide,encoder,latent,decoded,frames,raw,native
    gc.collect();torch.cuda.empty_cache()
    return baseline if reference is None else None


def analyze(out):
    base_latent=torch.load(out/'baseline/final_latent.pt',map_location='cpu',weights_only=True)
    base_pixels=torch.load(out/'baseline/decoded_pixels.pt',map_location='cpu',weights_only=True)
    results=[]
    for case in ['physical_impulse','random_impulse']:
        folder=out/case
        trace=read(folder/'trace.json')
        latent=torch.load(folder/'final_latent.pt',map_location='cpu',weights_only=True)
        pixels=torch.load(folder/'decoded_pixels.pt',map_location='cpu',weights_only=True)
        delta=(pixels-base_pixels).abs()
        results.append(dict(case=case,trajectory=[dict(step=r['step'],
                            input=r['input_vs_baseline']['relative_rms'],
                            clean=r['clean_vs_baseline']['relative_rms'],
                            next=r['next_vs_baseline']['relative_rms']) for r in trace],
                            final_latent=metrics(latent,base_latent),
                            raw_rgb_mae_0_255=float(delta.mean()*255),
                            per_frame_raw_mae_0_255=(delta.mean((0,1,3,4))*255).tolist()))
    historical=ROOT/'runs/5b-videophy-pair-gpu3-20261127/line_0010/cogvideox/prompt_000_seed_42.mp4'
    save(out/'analysis.json',dict(results=results,
         baseline_matches_historical_mp4=sha(out/'baseline/video.mp4')==sha(historical),
         limitations=['Single prompt and seed, one step25 impulse, not main repeated-guidance protocol.',
                      'Random control matches global RMS, not spectral or temporal distribution.',
                      'No VideoCon or physical-quality claim.']))


def main(out):
    assert os.environ['CUDA_VISIBLE_DEVICES']=='3'
    out.mkdir(parents=True,exist_ok=True)
    with (out/'.lock').open('a') as lock,(ROOT.parent/'.gpu3-research.lock').open('a') as gpu:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        save(out/'status.json',dict(state='waiting_for_gpu3_lock',updated_at_utc=stamp()))
        fcntl.flock(gpu,fcntl.LOCK_EX)
        import subprocess
        while int(subprocess.check_output(['nvidia-smi','-i','3','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())<23500:
            save(out/'status.json',dict(state='waiting_for_gpu3_memory',updated_at_utc=stamp()));time.sleep(20)
        torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(.93)
        save(out/'protocol.json',dict(version='single-impulse-transmission-v1',line=10,seed=42,
                                     step=25,strength=.01,cases=['baseline','physical_impulse','random_impulse'],
                                     physical_gpu=3,runner_sha256=sha(Path(__file__))))
        try:
            reference=one_case(out,'baseline')
            one_case(out,'physical_impulse',reference)
            one_case(out,'random_impulse',reference)
            analyze(out)
            save(out/'status.json',dict(state='complete',updated_at_utc=stamp()))
        except BaseException as error:
            save(out/'status.json',dict(state='failed',error=repr(error),updated_at_utc=stamp()))
            raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    main(parser.parse_args().output.resolve())
