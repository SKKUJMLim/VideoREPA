"""Forward perturbation sensitivity, with five/all-step candidate selection.

At the final callback there is no next timestep: evaluate decoded final latents
directly. Earlier callbacks reuse audited next-clean prediction/DPM parity.
"""
import math
from pathlib import Path
import time
import torch
from clean_jepa_guidance import CleanJEPAGuidance
from jepa_spectral_guidance import tensor_sha
from perturbation_sensitivity import fixed_probes,evaluate_probe
from scripts.run_threeway_videophy import save


def select_positive_descent(energy,candidates,minimum):
    if not math.isfinite(energy) or energy<0 or not 0<=minimum<1:
        raise ValueError('Invalid positive sensitivity/threshold')
    if any(not math.isfinite(c['energy']) or c['energy']<0 for c in candidates):
        raise ValueError('Invalid candidate sensitivity')
    eligible=[c for c in candidates if c['energy']<energy*(1-minimum)]
    return min(eligible,key=lambda c:c['energy']) if eligible else None


class PerturbationScorer:
    def __init__(self,encoder,folder,epsilon=.01,count=4,seed=20261127):
        if epsilon<=0 or not math.isfinite(epsilon) or count<1:
            raise ValueError('Invalid perturbation configuration')
        self.encoder=encoder;self.folder=Path(folder);self.folder.mkdir(exist_ok=True)
        self.epsilon=epsilon;self.count=count;self.seed=seed;self.calls=0;self.probes=None

    @torch.no_grad()
    def __call__(self,video,metadata):
        if video.shape!=(1,3,16,256,256) or video.dtype!=torch.float32:
            raise ValueError('Requires matched normalized FP32 video')
        if self.probes is None:
            self.probes=fixed_probes(tuple(video.shape),self.seed,self.count,video.device)
        if video.is_cuda:torch.cuda.synchronize(video.device)
        start=time.perf_counter()
        feature=lambda x:self.encoder(x).mean((1,2)).flatten()
        base=feature(video)
        values=[evaluate_probe(feature,video,base,r,self.epsilon) for r in self.probes]
        energy=sum(v['energy'] for v in values)/self.count
        if video.is_cuda:torch.cuda.synchronize(video.device)
        result=dict(**metadata,energy_density=energy,score_nonnull=-energy,
            score_nonnull_compatibility_note='Legacy scorer interface key only; this is negative sensitivity, NOT a spectral score.',
            call=self.calls,seconds=time.perf_counter()-start,input_sha256=tensor_sha(video),
            energy_kind='one_sided_pooled_perturbation_sensitivity',epsilon=self.epsilon,
            probe_count=self.count,probe_seed=self.seed,probes=values,
            input_dimension=video.numel(),output_dimension=base.numel())
        save(self.folder/f'energy_{self.calls:04d}.json',result);self.calls+=1
        return result


class PerturbationCleanGuidance(CleanJEPAGuidance):
    def __init__(self,pipe,encoder,config,output_dir,generation_config):
        n=generation_config['num_inference_steps'];steps=list(config['guidance_steps'])
        if n<2 or not steps or len(steps)!=len(set(steps)) or min(steps)<0 or max(steps)>=n:
            raise ValueError('Invalid guidance schedule')
        # Parent explicitly forbids terminal callbacks; restore requested steps
        # after initialization and handle that endpoint separately below.
        super().__init__(pipe,encoder,dict(config,guidance_steps=[s for s in steps if s<n-1] or [0]),output_dir,generation_config)
        self.steps=set(steps);self.minimum=float(config['perturbation_minimum_relative_decrease'])
        if not 0<=self.minimum<1:raise ValueError('Invalid relative sensitivity margin')
        self.encoder.encoder.use_activation_checkpointing=False
        self.scorer=PerturbationScorer(encoder,Path(output_dir)/'perturbation_energy',
            float(config['perturbation_epsilon']),int(config['perturbation_probes']),int(config['perturbation_seed']))

    def _record(self,record):
        record=dict(record,energy_kind='finite_pooled_perturbation_sensitivity',
            acceptance_rule='candidate_E < nominal_E * (1-minimum_relative_decrease)',
            minimum_relative_decrease=self.minimum)
        super()._record(record)

    @torch.no_grad()
    def _evaluate_terminal(self,z,step,label):
        start=time.perf_counter();decoded=self.pipeline.decode_latents(z)
        video=self._preprocess(decoded).permute(0,2,1,3,4).contiguous();del decoded
        value=self.scorer(video,dict(step_index=step,candidate=label,final_latent_sha256=tensor_sha(z),
            evaluation='Decode final post-step latent directly; no subsequent denoiser exists'))
        return dict(energy=value['energy_density'],score=-value['energy_density'],energy_call=value['call'],
            energy_seconds=value['seconds'],evaluation_seconds=time.perf_counter()-start,final_latent_sha256=tensor_sha(z))

    @torch.no_grad()
    def __call__(self,pipeline,step,timestep,callback_kwargs):
        if self.pending is not None:
            expected_step,expected_sha=self.pending
            if step!=expected_step or self.dpm_state is None:
                raise RuntimeError('Missing next-step DPM verification')
            actual=tensor_sha(self.dpm_state[1]);match=actual==expected_sha
            self._record(dict(kind='next_prediction_verification',step_index=step,
                status='verified' if match else 'failed',exact_clean_prediction_match=match,
                expected=expected_sha,actual=actual))
            if not match:raise RuntimeError('Main clean prediction differs from selected estimate')
            self.pending=None
        if not self._should_apply(step):return callback_kwargs
        terminal=step==self.num_inference_steps-1
        if self.audit_only:
            if not terminal:
                clean=self._estimate_clean(callback_kwargs['latents'],step,callback_kwargs['prompt_embeds'])
                self.pending=(step+1,tensor_sha(clean))
            self._record(dict(kind='audit',status='no_update',step_index=step,terminal_direct=terminal))
            return callback_kwargs
        if self.cfg_direction is None or self.dpm_state is None:raise RuntimeError('Missing direction/history')
        start=time.perf_counter();before=callback_kwargs['latents'];current=before.float()
        history=tensor_sha(self.dpm_state[1]);rng=self.dpm_state[3].clone()
        alpha=pipeline.scheduler.alphas_cumprod[int(timestep)].to(current.device)
        # Native zero-terminal-SNR scheduling has alpha=0 at t999. The
        # normalized epsilon residual is then undefined; explicitly use the
        # continuous alpha->0+ direction, i.e. normalized v-CFG residual.
        zero_alpha=float(alpha)==0
        direction=self.cfg_direction.clone() if zero_alpha else alpha.sqrt()*self.cfg_direction
        rms=direction.square().mean().sqrt();latent_rms=current.square().mean().sqrt()
        if not torch.isfinite(rms) or not torch.isfinite(latent_rms):
            raise FloatingPointError('Nonfinite proposal')
        degenerate=float(rms)<=1e-12 or float(latent_rms)<=1e-12
        direction=torch.zeros_like(direction) if degenerate else direction/rms
        prompt=callback_kwargs['prompt_embeds']
        evaluate=(lambda z,label:self._evaluate_terminal(z,step,label)) if terminal else (lambda z,label:self._evaluate_clean(z,step,prompt,label))
        nominal=evaluate(before,'nominal');attempts=[];candidates={}
        for sign in (1,-1):
            candidate=(current+sign*self.config.scale*latent_rms*direction).to(before.dtype)
            value=evaluate(candidate,f'sign_{sign:+d}')
            update_rms=0. if float(latent_rms)<=1e-12 else float((candidate.float()-current).square().mean().sqrt()/latent_rms)
            attempts.append(dict(sign=sign,**value,relative_update_rms=update_rms))
            candidates[sign]=candidate
        selected=select_positive_descent(nominal['energy'],attempts,self.minimum)
        chosen=nominal if selected is None else selected
        if selected is not None:callback_kwargs['latents']=candidates[selected['sign']]
        if tensor_sha(self.dpm_state[1])!=history or not torch.equal(self.dpm_state[3],rng):
            raise RuntimeError('Candidate evaluation changed DPM history/RNG')
        if terminal:
            if tensor_sha(callback_kwargs['latents'])!=chosen['final_latent_sha256']:
                raise RuntimeError('Terminal callback returned wrong candidate')
        else:self.pending=(step+1,chosen['clean_prediction_sha256'])
        self._record(dict(kind='update',status='applied' if selected else 'rejected_all_candidates',step_index=step,
            timestep=int(timestep),terminal_direct=terminal,energy_before=nominal['energy'],energy_after=chosen['energy'],
            nominal=nominal,attempts=attempts,selected_sign=selected['sign'] if selected else None,
            relative_update_rms=selected['relative_update_rms'] if selected else 0.,auxiliary_denoiser_calls=0 if terminal else 3,
            rollout_steps=0,main_history_unchanged=True,terminal_return_verified=terminal,
            zero_alpha_direction_limit=zero_alpha,degenerate_direction=degenerate,
            proposal='Normalized epsilon CFG residual; continuous normalized v-residual direction at alpha0',
            energy_scope='Decoded final latent before MP4 compression' if terminal else 'Next-timestep clean estimate; no final-video improvement guarantee',
            seconds=time.perf_counter()-start))
        return callback_kwargs
