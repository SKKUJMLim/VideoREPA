"""GPU0 integration audit at an actual first CogVideoX denoising callback.

Compare original and vendored current_decode using real CogVideoX VAE and HF
V-JEPA2, including FP16 preprocessing, tokens, energies, probes and correction.
Stop after the first callback: this checks real component/update parity, not a
complete 50-step MP4 or a reconstruction of an unavailable historical video.
"""
import argparse
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time
from run_cogvideo_current_decode import ROOT, VERSIONS, load_reference, verify_snapshot, sha


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    out=args.output.resolve();out.mkdir(exist_ok=False,parents=True)
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='0':raise ValueError('Physical GPU0 required')
    import torch
    versions={p:importlib.metadata.version(p) for p in VERSIONS};assert versions==VERSIONS
    source=ROOT.parent/'CogVideo/inference';verify_snapshot(source)
    old,old_batch=load_reference(source);new,new_batch=load_reference()
    argv=['batch','--prompts_path',str(ROOT/'inference/videophy_detailed.txt'),
        '--mode','current_decode','--model_path',str(ROOT/'ckpt/cogvideox-5b'),
        '--physics_guidance_model',str(ROOT/'ckpt/vjepa2-hf-reference')]
    old_argv=sys.argv;sys.argv=argv
    try:a=old_batch.parse_args();b=new_batch.parse_args()
    finally:sys.argv=old_argv
    assert vars(a)==vars(b)
    prompt=Path(a.prompts_path).read_text().splitlines()[31].strip()
    report=dict(status='starting',physical_gpu=0,runtime=versions,arguments=vars(a),
        prompt=prompt,line_1based=32,scope='Real first-step component and update parity; not full video parity',
        source=verify_snapshot(source),audit_source_sha256=sha(__file__),
        runtime_lock_sha256=sha(ROOT/'requirements-cogvideo-reference.lock'),
        model_sources={name:json.loads((Path(path)/'baseline_source.json').read_text())
            for name,path in [('generator',a.model_path),('encoder',a.physics_guidance_model)]},
        encoder_weights_sha256=sha(Path(a.physics_guidance_model)/'model.safetensors'))
    def save():
        temp=out/'audit.tmp';temp.write_text(json.dumps(report,indent=2)+'\n');temp.replace(out/'audit.json')
    def digest(x):return sha_bytes(x.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    from hashlib import sha256
    def sha_bytes(x):return sha256(x).hexdigest()
    save();start=time.monotonic()
    try:
        with open(ROOT.parent/'.gpu0-research.lock','a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            torch.cuda.set_device(0)
            pipe=old_batch.load_pipeline(a,torch.float16)
            guides=[old_batch.build_physics_guidance(a,pipe,42),new_batch.build_physics_guidance(b,pipe,42)]
            report.update(status='models_loaded',encoder_classes=[type(g.model).__name__ for g in guides],
                encoder_dtypes=[str(next(g.model.parameters()).dtype) for g in guides],
                frozen_encoder=[all(not p.requires_grad for p in g.model.parameters()) for g in guides],
                pipeline_class=type(pipe).__name__,scheduler_class=type(pipe.scheduler).__name__,
                scheduler_config=dict(pipe.scheduler.config))
            save()
            telemetry=[dict(inputs=[],tokens=[],energies=[],probes=[]) for _ in guides]
            for guide,data in zip(guides,telemetry):
                native_tokens=guide._tokens;native_energy=guide._video_energy
                def tokens(video,_native=native_tokens,_data=data):
                    _data['inputs'].append(dict(shape=list(video.shape),dtype=str(video.dtype),sha256=digest(video)))
                    result=_native(video);_data['tokens'].append(digest(result));return result
                def energy(*args,_native=native_energy,_data=data,**kwargs):
                    result=_native(*args,**kwargs)
                    _data['energies'].append(result[0].float().cpu().tolist())
                    _data['probes'].append([digest(x) for x in result[1]])
                    return result
                guide._tokens=tokens;guide._video_energy=energy
            main_rng=torch.Generator().manual_seed(42)
            steps=[];native_step=pipe.scheduler.step
            def scheduler_step(*args,**kwargs):
                result=native_step(*args,**kwargs);steps.append(digest(result[1]));return result
            pipe.scheduler.step=scheduler_step
            # Preserve the native signature: prepare_extra_step_kwargs inspects
            # it to decide whether to forward the generator.
            import functools
            pipe.scheduler.step=functools.wraps(native_step)(scheduler_step)
            class AuditFinished(Exception):pass
            def callback(pipeline,step,timestep,kwargs):
                assert step==0
                before=kwargs['latents'].clone();rng=main_rng.get_state().clone()
                global_rng=torch.random.get_rng_state().clone();cuda_rng=torch.cuda.get_rng_state().clone()
                outputs=[]
                for guide in guides:
                    inputs=dict(kwargs,latents=before.clone())
                    outputs.append(guide(pipeline,step,timestep,inputs)['latents'])
                assert torch.equal(outputs[0],outputs[1]), 'Latent correction differs'
                assert telemetry[0]==telemetry[1], 'Preprocessing/tokens/energy/probes differ'
                assert torch.equal(main_rng.get_state(),rng), 'Main diffusion RNG advanced'
                assert torch.equal(torch.random.get_rng_state(),global_rng)
                assert torch.equal(torch.cuda.get_rng_state(),cuda_rng)
                assert len(steps)==1, 'Current decode advanced scheduler'
                assert not torch.equal(outputs[0],before), 'No effective correction'
                report.update(status='passed',step_index=step,timestep=int(timestep),
                    exact_corrected_latent_match=True,exact_encoder_inputs_tokens_energies_probes=True,
                    main_rng_unchanged=True,global_rng_unchanged=True,scheduler_calls=len(steps),
                    input_latent_sha256=digest(before),corrected_latent_sha256=digest(outputs[0]),
                    relative_update_rms=float((outputs[0].float()-before.float()).square().mean().sqrt()/before.float().square().mean().sqrt()),
                    telemetry=telemetry,peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3)
                raise AuditFinished()
            try:
                with torch.no_grad():
                    pipe(prompt=prompt,height=a.height,width=a.width,num_frames=a.num_frames,
                        num_inference_steps=a.num_inference_steps,guidance_scale=a.guidance_scale,use_dynamic_cfg=True,
                        generator=main_rng,callback_on_step_end=callback,
                        callback_on_step_end_tensor_inputs=['latents','prompt_embeds','negative_prompt_embeds'])
            except AuditFinished:pass
            assert report['status']=='passed'
    except BaseException as exc:
        report.update(status='failed',error=repr(exc));raise
    finally:
        report['seconds']=time.monotonic()-start;save()
    print(json.dumps({k:v for k,v in report.items() if k not in ('telemetry','scheduler_config','arguments','source')},indent=2),flush=True)


if __name__=='__main__':main()
