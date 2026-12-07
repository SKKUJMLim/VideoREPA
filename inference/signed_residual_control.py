"""Predetermined signed latent-residual control with no energy selection.

The shared harness loads the frozen encoder but never calls it. One auxiliary
clean prediction per update checks next-step sampler parity, not acceptance.
This is not claimed equivalent to changing pipeline CFG scale.
"""
import time
import torch
from clean_jepa_guidance import CleanJEPAGuidance
from jepa_spectral_guidance import tensor_sha


class SignedResidualControl(CleanJEPAGuidance):
    def __init__(self, pipe, encoder, config, output_dir, generation_config):
        sign = config['fixed_proposal_sign']
        if type(sign) is not int or sign not in (-1, 1):
            raise ValueError('Predetermined sign must be integer -1 or+1')
        super().__init__(pipe, encoder, config, output_dir, generation_config)
        self.fixed_sign = sign
        self.audit_only = True

    @torch.no_grad()
    def __call__(self, pipeline, step, timestep, callback_kwargs):
        if not self._should_apply(step):
            return super().__call__(pipeline, step, timestep, callback_kwargs)
        started = time.perf_counter()
        before = callback_kwargs['latents']; current = before.float()
        if self.cfg_direction is None or self.dpm_state is None:
            raise RuntimeError('Missing native direction/history')
        alpha = pipeline.scheduler.alphas_cumprod[int(timestep)].to(current.device)
        direction = alpha.sqrt()*self.cfg_direction
        norm = direction.square().mean().sqrt(); latent_norm = current.square().mean().sqrt()
        if not torch.isfinite(norm) or norm <= 1e-12 or not torch.isfinite(latent_norm) or latent_norm <= 0:
            raise FloatingPointError('Invalid residual/latent RMS')
        direction = direction/norm
        candidate = (current+self.fixed_sign*self.config.scale*latent_norm*direction).to(before.dtype)
        if not torch.isfinite(candidate).all(): raise FloatingPointError('Nonfinite signed proposal')
        history = tensor_sha(self.dpm_state[1]); rng = self.dpm_state[3].clone()
        callback_kwargs['latents'] = candidate
        # The audited parent checks any pending prediction, then records the
        # new candidate's next clean prediction without a scorer/decoder call.
        result = super().__call__(pipeline, step, timestep, callback_kwargs)
        if history != tensor_sha(self.dpm_state[1]) or not torch.equal(rng,self.dpm_state[3]):
            raise RuntimeError('Signed control mutated sampler history/RNG')
        self._record(dict(kind='control_update', status='applied',step_index=step,
            timestep=int(timestep),fixed_sign=self.fixed_sign,
            relative_update_rms=float((candidate.float()-current).square().mean().sqrt()/latent_norm),
            candidate_sha256=tensor_sha(candidate),energy_evaluations=0,auxiliary_denoiser_calls=1,
            acceptance='Predetermined signed update; no energy or PC consulted',
            main_history_unchanged=True,seconds=time.perf_counter()-started))
        return result

    def _record(self, record):
        record = dict(record, method='fixed_signed_residual_control', fixed_sign=self.fixed_sign)
        if record['kind'] == 'audit':
            record.update(kind='control_prediction_audit',status='awaiting_next_prediction')
        super()._record(record)
