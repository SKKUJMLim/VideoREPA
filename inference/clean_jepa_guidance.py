"""Full JEPA spectral energy on a one-call clean estimate, without rollout.

Candidates modify the post-step noisy latent, exactly as in the rollout pilot.
Each candidate is evaluated at the NEXT scheduler timestep. The selected noisy
latent returns to the unchanged DPM sampler; no clean latent is inserted there.
"""
import time
import math
import torch
from jepa_spectral_guidance import JEPASpectralGuidance, select_descent, tensor_sha


class CleanJEPAGuidance(JEPASpectralGuidance):
    supports_dynamic_cfg = True

    def __init__(self, pipe, encoder, config, output_dir, generation_config):
        super().__init__(pipe, encoder, config, output_dir, generation_config)
        if pipe.scheduler.config.prediction_type != 'v_prediction':
            raise ValueError('This audited clean estimator requires v-prediction')
        if max(self.steps) >= generation_config['num_inference_steps'] - 1:
            raise ValueError('Guidance needs a subsequent denoiser step')
        self.pending = None
        self.audit_only = config.get('clean_audit_only', False)
        self.num_inference_steps = generation_config['num_inference_steps']

    def _cfg_at(self, timestep):
        if not self.use_dynamic_cfg:
            return self.cfg_scale
        # Match the installed CogVideoX pipeline literally: training timestep,
        # not callback index. Do not replace this with a monotonic ramp.
        n = self.num_inference_steps
        return 1 + self.cfg_scale * ((1 - math.cos(math.pi * ((n - timestep.item()) / n) ** 5.0)) / 2)

    def start_sample(self, index, seed):
        super().start_sample(index, seed)
        self.pending = None

    @torch.no_grad()
    def _estimate_clean(self, z, step, prompt):
        pipe = self.pipeline
        timestep = pipe.scheduler.timesteps[step + 1]
        if prompt.shape[0] != 2 * z.shape[0]:
            raise ValueError('One video with CFG required')
        rotary = (pipe._prepare_rotary_positional_embeddings(
            z.shape[-2] * pipe.vae_scale_factor_spatial,
            z.shape[-1] * pipe.vae_scale_factor_spatial, z.size(1), z.device)
            if pipe.transformer.config.use_rotary_positional_embeddings else None)
        model_input = pipe.scheduler.scale_model_input(torch.cat([z, z]), timestep)
        self.in_rollout = True  # Exclude auxiliary forwards from the main CFG hook.
        try:
            prediction = pipe.transformer(
                hidden_states=model_input, encoder_hidden_states=prompt,
                timestep=timestep.expand(model_input.shape[0]), image_rotary_emb=rotary,
                attention_kwargs=getattr(pipe, '_attention_kwargs', None), return_dict=False,
            )[0].float()
        finally:
            self.in_rollout = False
        uncond, cond = prediction.chunk(2)
        prediction = uncond + self._cfg_at(timestep) * (cond - uncond)
        # Keep the scheduler's scalar on its original device. Moving its FP64
        # CPU scalar to CUDA changes BF16 multiplication rounding in PyTorch.
        # This must be exactly the arithmetic used by native DPM.step.
        alpha = pipe.scheduler.alphas_cumprod[timestep]
        clean = (alpha**0.5) * z - ((1-alpha)**0.5) * prediction
        if not torch.isfinite(clean).all():
            raise FloatingPointError('Nonfinite clean estimate')
        return clean

    @torch.no_grad()
    def _evaluate_clean(self, z, step, prompt, label):
        started = time.perf_counter()
        clean = self._estimate_clean(z, step, prompt)
        raw_sha = tensor_sha(clean)
        decoded = self.pipeline.decode_latents(clean.to(z.dtype))
        video = self._preprocess(decoded).permute(0, 2, 1, 3, 4).contiguous()
        del decoded, clean
        torch.cuda.empty_cache()
        result = self.scorer(video, dict(step_index=step, candidate=label,
            estimate_timestep=int(self.pipeline.scheduler.timesteps[step + 1]),
            estimate_cfg_scale=self._cfg_at(self.pipeline.scheduler.timesteps[step + 1]),
            noisy_latent_sha256=tensor_sha(z), clean_prediction_sha256=raw_sha,
            evaluation='One next-timestep denoiser prediction; no scheduler step or rollout'))
        return dict(energy=result['energy_density'], score=result['score_nonnull'],
            clean_prediction_sha256=raw_sha, energy_call=result['call'],
            energy_seconds=result['seconds'], evaluation_seconds=time.perf_counter()-started)

    @torch.no_grad()
    def __call__(self, pipeline, step, timestep, callback_kwargs):
        if self.pending is not None:
            expected_step, expected_sha = self.pending
            if step != expected_step or self.dpm_state is None:
                raise RuntimeError('Missing next-step DPM verification')
            actual = tensor_sha(self.dpm_state[1])
            match = actual == expected_sha
            self._record(dict(kind='next_prediction_verification', step_index=step,
                status='verified' if match else 'failed', exact_clean_prediction_match=match,
                expected=expected_sha, actual=actual))
            if not match:
                raise RuntimeError('Main denoiser clean prediction differs from candidate evaluation')
            self.pending = None
        if not self._should_apply(step):
            return callback_kwargs
        started = time.perf_counter()
        before = callback_kwargs['latents']
        current = before.float()
        if self.audit_only:
            clean = self._estimate_clean(before, step, callback_kwargs['prompt_embeds'])
            self.pending = (step+1, tensor_sha(clean))
            self._record(dict(kind='audit', status='no_update', step_index=step,
                estimate_timestep=int(pipeline.scheduler.timesteps[step+1])))
            return callback_kwargs
        if self.cfg_direction is None or self.dpm_state is None:
            raise RuntimeError('Missing main-step direction/history')
        history_sha = tensor_sha(self.dpm_state[1])
        rng_snapshot = self.dpm_state[3].clone()
        alpha = pipeline.scheduler.alphas_cumprod[int(timestep)].to(current.device)
        direction = alpha.sqrt() * self.cfg_direction
        rms = direction.square().mean().sqrt()
        latent_rms = current.square().mean().sqrt()
        if not torch.isfinite(rms) or float(rms) <= 1e-12:
            raise FloatingPointError('Invalid CFG residual direction')
        direction = direction / rms
        prompt = callback_kwargs['prompt_embeds']
        base = self._evaluate_clean(before, step, prompt, 'nominal')
        attempts, candidates = [], {}
        for sign in (1, -1):
            candidate = (current + sign*self.config.scale*latent_rms*direction).to(before.dtype)
            value = self._evaluate_clean(candidate, step, prompt, f'sign_{sign:+d}')
            attempts.append(dict(sign=sign, **value, relative_update_rms=float(
                (candidate.float()-current).square().mean().sqrt()/latent_rms)))
            candidates[sign] = candidate
        selected = select_descent(base['energy'], attempts, self.minimum)
        chosen = base if selected is None else selected
        if selected is not None:
            callback_kwargs['latents'] = candidates[selected['sign']]
        if tensor_sha(self.dpm_state[1]) != history_sha or not torch.equal(self.dpm_state[3], rng_snapshot):
            raise RuntimeError('Auxiliary clean estimation mutated main DPM history/RNG')
        self.pending = (step+1, chosen['clean_prediction_sha256'])
        self._record(dict(kind='update', step_index=step, timestep=int(timestep),
            estimate_timestep=int(pipeline.scheduler.timesteps[step+1]),
            main_cfg_scale=self._cfg_at(timestep),
            estimate_cfg_scale=self._cfg_at(pipeline.scheduler.timesteps[step+1]),
            status='applied' if selected else 'rejected_all_candidates',
            energy_before=base['energy'], energy_after=chosen['energy'],
            nominal=base, attempts=attempts, selected_sign=selected['sign'] if selected else None,
            relative_update_rms=selected['relative_update_rms'] if selected else 0.,
            proposal='Same normalized main epsilon CFG residual and noisy-latent RMS as rollout pilot',
            auxiliary_denoiser_calls=3, rollout_steps=0, main_history_unchanged=True,
            energy_scope='Current clean estimate only; no guarantee of lower final-video energy',
            seconds=time.perf_counter()-started))
        return callback_kwargs
