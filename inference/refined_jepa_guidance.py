"""Smaller JEPA energy-checked steps proposed by earlier three-point trials.

The parabola is only a proposal. Every accepted candidate is reevaluated with
the complete spectral energy. The direction is still a CFG residual, not the
full latent gradient. No PC values are used for optimization.
"""
import json
import math
import time
from pathlib import Path
import torch
from jepa_spectral_guidance import JEPASpectralGuidance,select_descent


class RefinedJEPAGuidance(JEPASpectralGuidance):
    def __init__(self,pipe,encoder,config,output_dir,generation_config):
        super().__init__(pipe,encoder,config,output_dir,generation_config)
        self.proposed_steps={int(k):float(v) for k,v in config['refinement_steps'].items()}
        self.reference_folder=Path(config['refinement_reference'])
        self.factors=config.get('refinement_factors',[1.,.5,.25])
        if set(self.proposed_steps)!=self.steps:raise ValueError('Refinement step mismatch')
        if any(not math.isfinite(v) or not 0<abs(v)<=self.config.scale for v in self.proposed_steps.values()):raise ValueError('Invalid proposed step')
        if not self.factors or any(not 0<f<=1 for f in self.factors):raise ValueError('Invalid backtracking factors')

    def start_sample(self,index,seed):
        super().start_sample(index,seed)
        for file in sorted(self.reference_folder.glob('energy_*.json')):
            r=json.loads(file.read_text())
            # Cache lookup still requires exact final-latent SHA after a fresh
            # rollout, so changed trajectories never reuse a different image's score.
            self.cache[r['final_latent_sha256']]=dict(energy=r['energy_density'],score=r['score_nonnull'],
                final_latent_sha256=r['final_latent_sha256'],energy_call=r['call'],energy_seconds=r['seconds'],
                cached_source=str(file.resolve()),cache_hit=True)

    @torch.no_grad()
    def __call__(self,pipeline,step,timestep,callback_kwargs):
        if not self._should_apply(step):return super().__call__(pipeline,step,timestep,callback_kwargs)
        started=time.perf_counter();before=callback_kwargs['latents'];current=before.float()
        alpha=pipeline.scheduler.alphas_cumprod[int(timestep)].to(current.device)
        direction=alpha.sqrt()*self.cfg_direction
        rms=direction.square().mean().sqrt();latent_rms=current.square().mean().sqrt()
        if not torch.isfinite(rms) or float(rms)<=1e-12:raise FloatingPointError('Invalid direction')
        direction=direction/rms
        prompt=callback_kwargs['prompt_embeds'];base=self._evaluate(before,step,prompt,'nominal')
        if self.expected_final_sha is not None and base['final_latent_sha256']!=self.expected_final_sha:
            raise RuntimeError('Main continuation differs from selected rollout')
        attempts=[];selected=None;chosen=base
        for factor in self.factors:
            relative=self.proposed_steps[step]*factor
            candidate=(current+relative*latent_rms*direction).to(before.dtype)
            value=self._evaluate(candidate,step,prompt,f'refined_{relative:+.9f}')
            row=dict(relative_step=relative,factor=factor,**value,
                relative_update_rms=float((candidate.float()-current).square().mean().sqrt()/latent_rms))
            attempts.append(row)
            if select_descent(base['energy'],[row],self.minimum) is not None:
                selected=row;chosen=row;callback_kwargs['latents']=candidate;break
        self.expected_final_sha=chosen['final_latent_sha256']
        self._record(dict(kind='update',step_index=step,timestep=int(timestep),status='applied' if selected else 'rejected_all_candidates',
            energy_before=base['energy'],energy_after=chosen['energy'],score_before=base['score'],score_after=chosen['score'],
            nominal=base,attempts=attempts,selected_relative_step=selected['relative_step'] if selected else None,
            relative_update_rms=selected['relative_update_rms'] if selected else 0.,
            historical_quadratic_proposal=self.proposed_steps[step],minimum_relative_decrease=self.minimum,
            optimizer='Historical quadratic step proposal with backtracking; all candidates checked using full spectral energy',
            remaining_rollout_steps=len(pipeline.scheduler.timesteps)-step-1,seconds=time.perf_counter()-started))
        return callback_kwargs
