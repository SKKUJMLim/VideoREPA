"""Pre-update clean-latent gradient correction using the native DPM sample-prediction branch."""
import copy
import fcntl
import json
from pathlib import Path
import time
import torch
from st_jepa_score import STScorer,preprocess,rms
from physics_guidance import decode_with_cpu_offload
from jepa_spectral_guidance import tensor_sha


def decode_checkpointed_caches(pipe,z):
    """Checkpoint whole causal decoder chunks with CPU cache boundaries.

    Native layer checkpoints retain GPU cache inputs across chunks. Here
    cache transfers occur inside the checkpoint, preserving their gradients
    while only CPU cache tensors cross chunk boundaries.
    """
    from torch.utils._pytree import tree_flatten,tree_unflatten
    decoder=pipe.vae.decoder;original=decoder.forward
    def move(value,device):
        if torch.is_tensor(value):return value.to(device)
        if isinstance(value,dict):return {k:move(v,device) for k,v in value.items()}
        return value
    def chunk(sample,conv_cache=None):
        leaves,spec=tree_flatten(conv_cache)
        output_spec=[]
        class Chunk(torch.autograd.Function):
            @staticmethod
            def forward(ctx,value,*cache_leaves):
                ctx.device=value.device;ctx.spec=spec
                ctx.save_for_backward(value.to('cpu'),*cache_leaves)
                frames,cache=original(value,conv_cache=move(tree_unflatten(list(cache_leaves),spec),value.device))
                flattened,structure=tree_flatten(move(cache,'cpu'));output_spec.append(structure)
                return (frames,*flattened)
            @staticmethod
            def backward(ctx,frame_grad,*cache_grads):
                saved=ctx.saved_tensors
                with torch.enable_grad(),torch.autograd.graph.save_on_cpu(pin_memory=False):
                    value=saved[0].to(ctx.device).detach().requires_grad_(True)
                    restored=[v.detach().requires_grad_(True) if torch.is_tensor(v) else v for v in saved[1:]]
                    frames,cache=original(value,conv_cache=move(tree_unflatten(restored,ctx.spec),ctx.device))
                    flattened,_=tree_flatten(move(cache,'cpu'))
                    targets=[];upstream=[]
                    for target,grad in zip([frames,*flattened],[frame_grad,*cache_grads]):
                        if torch.is_tensor(target) and target.requires_grad and grad is not None:
                            targets.append(target);upstream.append(grad)
                    inputs=[value]+[v for v in restored if torch.is_tensor(v)]
                    gradients=torch.autograd.grad(targets,inputs,grad_outputs=upstream,allow_unused=True)
                it=iter(gradients[1:])
                return (gradients[0],*[next(it) if torch.is_tensor(v) else None for v in restored])
        outputs=Chunk.apply(sample,*leaves)
        return outputs[0],tree_unflatten(list(outputs[1:]),output_spec[0])
    decoder.forward=chunk
    try:return pipe.decode_latents(z)
    finally:decoder.forward=original


def clean_prediction(scheduler,model_output,timestep,sample):
    assert scheduler.config.prediction_type=='v_prediction'
    alpha=scheduler.alphas_cumprod[timestep]
    return alpha**.5*sample-(1-alpha)**.5*model_output


def native_clean_step(scheduler,clean,old,t,back,sample,**kwargs):
    # Private config copy: original scheduler stays v_prediction. The native
    # sample branch consumes clean exactly, avoiding a lossy v round trip.
    proxy=copy.copy(scheduler)
    proxy.register_to_config(prediction_type='sample')
    return type(scheduler).step(proxy,clean,old,t,back,sample,**kwargs)


class STGuidance:
    def __init__(self,pipe,encoder,folder,steps=(25,30,35,40,45),strength=.01):
        self.pipe=pipe;self.encoder=encoder;self.scorer=STScorer(encoder)
        self.folder=folder;self.steps=set(steps);self.strength=strength;self.index=0;self.records=[]
        self.native=pipe.scheduler.step
        pipe.scheduler.step=self.step
    def decode(self,z,grad=False):
        if grad:return preprocess(decode_checkpointed_caches(self.pipe,z))
        with torch.no_grad():return preprocess(self.pipe.decode_latents(z))
    def correct(self,clean,index,t):
        start=time.perf_counter();pipe=self.pipe
        dtype=pipe.vae.dtype;pipe.vae.to(dtype=torch.float32)
        # Recompute individual resnets inside each chunk VJP. The outer
        # decoder checkpoint is redundant with our exact chunk boundary.
        pipe.vae.enable_gradient_checkpointing();pipe.vae.decoder.gradient_checkpointing=False
        try:
            with torch.inference_mode(False),torch.enable_grad():
                z=clean.detach().clone().float()
                print('ST validation/runtime: decode before',index,flush=True)
                x=self.decode(z);input_hash=tensor_sha(x)
                gx,before=self.scorer.gradient(x)
                del x
                z.requires_grad_(True);back_start=time.perf_counter()
                self.encoder.to('cpu');torch.cuda.empty_cache()
                # Shared host-memory admission: only one large VAE backward
                # graph across the two authorized GPU workers at a time.
                with (Path(__file__).resolve().parents[2]/'.st-jepa-vae-backward.lock').open('a') as memory_lock:
                    fcntl.flock(memory_lock,fcntl.LOCK_EX)
                    print('ST validation/runtime: VAE checkpointed backward',index,flush=True)
                    with torch.autograd.graph.save_on_cpu(pin_memory=False):
                        x_graph=self.decode(z,grad=True)
                        if tensor_sha(x_graph)!=input_hash:raise RuntimeError('VAE recomputation changed normalized input')
                        gz,=torch.autograd.grad(x_graph,z,grad_outputs=gx)
                vae_backward_seconds=time.perf_counter()-back_start
                del gx,x_graph
                self.encoder.to(z.device)
                grad_rms=rms(gz);z_rms=rms(z)
                if not torch.isfinite(gz).all():raise FloatingPointError('Invalid clean-latent gradient')
                updated=(z-self.strength*z_rms*gz/(grad_rms+1e-8)).detach()
                correction=rms(updated-z.detach())
                after=self.scorer.score(self.decode(updated))
                record=dict(step_index=index,timestep=int(t),status='applied' if correction>0 else 'zero_gradient',
                    energy_before=before,energy_after=after,energy_decreased=after['energy']<before['energy'],
                    gradient_rms=float(grad_rms),gradient_norm=float(gz.double().norm()),clean_latent_rms=float(z_rms),
                    actual_correction_rms=float(correction),relative_correction_rms=float(correction/z_rms),
                    vae_backward_seconds=vae_backward_seconds,seconds=time.perf_counter()-start,
                    peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),input_sha256=input_hash,
                    clean_before_sha256=tensor_sha(clean),clean_after_sha256=tensor_sha(updated),
                    vae_dtype='float32',encoder_dtype='float32',gram_dtype='float64',automatic_step_adaptation=False)
                del gz,z
        finally:
            pipe.vae.disable_gradient_checkpointing()
            pipe.vae.to(dtype=dtype)
        self.records.append(record)
        with (self.folder/'guidance.jsonl').open('a') as f:f.write(json.dumps(record,allow_nan=False)+'\n')
        print('ST guidance',index,record['energy_before']['energy'],record['energy_after']['energy'],record['seconds'],flush=True)
        return updated
    def step(self,model_output,old_pred_original_sample,timestep,timestep_back,sample,eta=0.,generator=None,return_dict=False,**kwargs):
        kwargs=dict(kwargs,eta=eta,generator=generator,return_dict=return_dict)
        index=self.index;self.index+=1
        if index not in self.steps or self.strength==0:
            return self.native(model_output,old_pred_original_sample,timestep,timestep_back,sample,**kwargs)
        generator=kwargs.get('generator');assert isinstance(generator,torch.Generator)
        rng=generator.get_state().clone();old_sha=tensor_sha(old_pred_original_sample) if old_pred_original_sample is not None else None
        clean=clean_prediction(self.pipe.scheduler,model_output,timestep,sample)
        corrected=self.correct(clean,index,timestep)
        assert torch.equal(rng,generator.get_state()),'Guidance consumed diffusion RNG'
        assert old_sha==(tensor_sha(old_pred_original_sample) if old_pred_original_sample is not None else None)
        result=native_clean_step(self.pipe.scheduler,corrected,old_pred_original_sample,timestep,timestep_back,sample,**kwargs)
        assert torch.equal(result[1],corrected),'Corrected prediction missing from DPM history'
        return result
