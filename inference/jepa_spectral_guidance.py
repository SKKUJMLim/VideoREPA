"""Full pooled JEPA-SCORE energy with bounded, bidirectional latent proposals.

This is derivative-free optimization of E=-sum(log sigma), not a claim of an
exact latent gradient. Encoder Jacobian rows are all evaluated by reverse AD.
The CFG residual proposes a direction; the spectral energy selects its sign or
rejects both candidates. VideoCon is used only after generation.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from cogvideo_rollout_guidance import CogVideoRolloutGuidance
sys.path.insert(0,str(Path(__file__).resolve().parent/'scripts'))
from study_jepa_spectrum import spectrum


def tensor_sha(tensor):
    return hashlib.sha256(tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def select_descent(energy, candidates, minimum_relative_decrease):
    """Valid for positive, negative and zero energy; never reward an increase."""
    if not np.isfinite(energy) or any(not np.isfinite(c['energy']) for c in candidates):
        raise FloatingPointError('Nonfinite spectral energy')
    threshold=minimum_relative_decrease*max(abs(energy),1.)
    eligible=[c for c in candidates if c['energy'] < energy-threshold]
    return min(eligible,key=lambda c:c['energy']) if eligible else None


class FullPooledSpectrum:
    def __init__(self,encoder,folder):
        self.encoder=encoder;self.folder=Path(folder);self.folder.mkdir(exist_ok=True)
        self.calls=0

    def __call__(self,video,metadata):
        start=time.perf_counter();enc=self.encoder
        checkpoint=enc.encoder.use_activation_checkpointing
        enc.encoder.use_activation_checkpointing=False
        try:
            with torch.inference_mode(False),torch.enable_grad(),torch.backends.cudnn.flags(
                    enabled=True,benchmark=False,deterministic=False,allow_tf32=False):
                x=video.detach().clone().float().contiguous().requires_grad_(True)
                assert tuple(x.shape)==(1,3,16,256,256)
                y=enc(x).mean((1,2)).flatten()
                assert len(y)==1024
                jac=np.empty((len(y),x.numel()),np.float32)
                for k in range(len(y)):
                    grad,=torch.autograd.grad(y[k],x,retain_graph=True)
                    jac[k]=grad.detach().flatten().cpu().numpy()
                    if (k+1)%256==0:print(json.dumps(dict(spectral_call=self.calls,rows=k+1,seconds=time.perf_counter()-start)),flush=True)
                jac_seconds=time.perf_counter()-start
                rng=torch.Generator(device=x.device).manual_seed(9001)
                v=torch.randn(y.shape,device=y.device,generator=rng)
                direct,=torch.autograd.grad((v*y).sum(),x)
                assembled=v.detach().double().cpu().numpy()@jac
                target=direct.detach().flatten().double().cpu().numpy()
                adjoint_error=float(np.linalg.norm(assembled-target)/np.linalg.norm(target))
                if not np.isfinite(adjoint_error) or adjoint_error>1e-3:
                    raise FloatingPointError(f'Inaccurate assembled Jacobian: {adjoint_error}')
                del x,y,grad,direct,assembled,target,v
            torch.cuda.empty_cache()
            with torch.no_grad():
                gram=torch.zeros(1024,1024,device=video.device,dtype=torch.float64)
                for col in range(0,jac.shape[1],65536):
                    block=torch.from_numpy(jac[:,col:col+65536].copy()).to(video.device,dtype=torch.float64)
                    gram.addmm_(block,block.T);del block
                normal=enc.encoder.norm.weight.detach().double().reciprocal();normal/=normal.norm()
                result=spectrum(gram,normal)
                del jac,gram
            result.update(**metadata,call=self.calls,seconds=time.perf_counter()-start,jacobian_seconds=jac_seconds,
                assembled_vjp_relative_error=adjoint_error,input_sha256=tensor_sha(video),
                score_definition='Full pooled Jacobian non-null log-volume; 1023 dimensions; structural LayerNorm null removed',
                peak_process_gpu_gib=torch.cuda.max_memory_allocated()/1024**3)
            path=self.folder/f'energy_{self.calls:04d}.json';path.write_text(json.dumps(result,indent=2)+'\n')
            self.calls+=1
            assert all(not p.requires_grad and p.grad is None for p in enc.parameters())
            return result
        finally:
            enc.encoder.use_activation_checkpointing=checkpoint


class JEPASpectralGuidance(CogVideoRolloutGuidance):
    def __init__(self,pipe,encoder,config,output_dir,generation_config):
        super().__init__(pipe,encoder,config,output_dir,generation_config)
        self.minimum=config.get('minimum_relative_energy_decrease',.001)
        if not 0<=self.minimum<1:raise ValueError('Invalid decrease threshold')
        self.scorer=FullPooledSpectrum(encoder,Path(output_dir)/'spectral_energy')
        self.in_rollout=False;self.cfg_direction=None;self.cache={};self.expected_final_sha=None
        self.hook=pipe.transformer.register_forward_hook(self._capture_direction)

    def _capture_direction(self,module,args,output):
        if self.in_rollout:return
        prediction=output[0] if isinstance(output,tuple) else output.sample
        if prediction.shape[0]!=2:raise ValueError('Requires one video and CFG predictions')
        uncond,cond=prediction.detach().float().chunk(2)
        self.cfg_direction=cond-uncond

    def start_sample(self,index,seed):
        super().start_sample(index,seed)
        self.cache={};self.expected_final_sha=None;self.cfg_direction=None

    @torch.no_grad()
    def _evaluate(self,z,step,prompt,label):
        self.in_rollout=True
        try:final=self._rollout_to_final(z,step,prompt,None)
        finally:self.in_rollout=False
        final_sha=tensor_sha(final)
        if final_sha in self.cache:
            return dict(self.cache[final_sha],cache_hit=True)
        decoded=self.pipeline.decode_latents(final)
        video=self._preprocess(decoded).permute(0,2,1,3,4).contiguous()
        del decoded,final
        torch.cuda.empty_cache()
        result=self.scorer(video,dict(step_index=step,candidate=label,final_latent_sha256=final_sha))
        result=dict(energy=result['energy_density'],score=result['score_nonnull'],final_latent_sha256=final_sha,
                    energy_call=result['call'],energy_seconds=result['seconds'],cache_hit=False)
        self.cache[final_sha]=result
        return result

    @torch.no_grad()
    def __call__(self,pipeline,step,timestep,callback_kwargs):
        if not self._should_apply(step):
            if step==len(pipeline.scheduler.timesteps)-1 and self.expected_final_sha is not None:
                actual=tensor_sha(callback_kwargs['latents'])
                verified=actual==self.expected_final_sha
                record=dict(kind='terminal_verification',status='verified' if verified else 'failed',step_index=step,expected=self.expected_final_sha,actual=actual,
                            exact_latent_match=verified)
                self._record(record)
                if not verified:raise RuntimeError('Main continuation did not reproduce selected energy-evaluation rollout')
            return callback_kwargs
        if callback_kwargs['latents'].shape[0]!=1:raise ValueError('One video only')
        started=time.perf_counter();before=callback_kwargs['latents'];current=before.float()
        if self.cfg_direction is None:raise RuntimeError('No CFG residual captured')
        # v-to-epsilon residual conversion. The common positive factor cancels
        # under RMS normalization, but is explicit for provenance.
        alpha=pipeline.scheduler.alphas_cumprod[int(timestep)].to(current.device)
        direction=alpha.sqrt()*self.cfg_direction
        rms=direction.square().mean().sqrt();latent_rms=current.square().mean().sqrt()
        if not torch.isfinite(rms) or float(rms)<=1e-12:raise FloatingPointError('Invalid CFG proposal direction')
        direction=direction/rms
        prompt=callback_kwargs['prompt_embeds']
        base=self._evaluate(before,step,prompt,'nominal')
        if self.expected_final_sha is not None and base['final_latent_sha256']!=self.expected_final_sha:
            raise RuntimeError('Main trajectory diverged from the previous selected rollout')
        attempts=[];latents={}
        for sign in (1,-1):
            candidate=(current+sign*self.config.scale*latent_rms*direction).to(before.dtype)
            if not torch.isfinite(candidate).all():raise FloatingPointError('Invalid candidate')
            value=self._evaluate(candidate,step,prompt,f'sign_{sign:+d}')
            row=dict(sign=sign,**value,relative_update_rms=float((candidate.float()-current).square().mean().sqrt()/latent_rms))
            attempts.append(row);latents[sign]=candidate
        selected=select_descent(base['energy'],attempts,self.minimum)
        chosen=base if selected is None else selected
        if selected is not None:callback_kwargs['latents']=latents[selected['sign']]
        self.expected_final_sha=chosen['final_latent_sha256']
        record=dict(kind='update',step_index=step,timestep=int(timestep),status='applied' if selected else 'rejected_all_candidates',
            energy_before=base['energy'],energy_after=chosen['energy'],score_before=base['score'],score_after=chosen['score'],
            nominal=base,attempts=attempts,selected_sign=selected['sign'] if selected else None,
            relative_update_rms=selected['relative_update_rms'] if selected else 0.,
            proposal='Normalized epsilon CFG residual; both signs tested with full spectral energy',
            optimizer='Bounded derivative-free bidirectional search; not exact gradient or TITAN reproduction',
            energy_direction='Minimize negative non-null log singular-value sum',
            remaining_rollout_steps=len(pipeline.scheduler.timesteps)-step-1,seconds=time.perf_counter()-started)
        self._record(record)
        return callback_kwargs

    def _record(self,record):
        self.records.append(record)
        with self.log_path.open('a') as stream:stream.write(json.dumps(record,allow_nan=False)+'\n')
        print('JEPA guidance: '+json.dumps(record,allow_nan=False),flush=True)
