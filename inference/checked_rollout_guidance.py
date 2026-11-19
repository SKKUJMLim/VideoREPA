"""Experimental rollout guidance with bounded candidates and separate-probe checks.

This is a new variant, not an unchanged reproduction of CogVideo guidance.
Acceptance checks sensitivity, not physical correctness or visual quality.
"""
import json
import time

import torch

from cogvideo_rollout_guidance import CogVideoRolloutGuidance


class CheckedRolloutGuidance(CogVideoRolloutGuidance):
    def __init__(self, pipe, encoder, config, output_dir, generation_config):
        super().__init__(pipe, encoder, config, output_dir, generation_config)
        self.factors = config.get("backtracking_factors", [1.0, 0.3, 0.1])
        self.check_probes = config.get("acceptance_probes", 4)
        self.minimum_decrease = config.get("minimum_relative_energy_decrease", 0.001)
        if not self.factors or any(not 0 < x <= 1 for x in self.factors):
            raise ValueError("Backtracking factors must be in (0,1]")
        if self.factors != sorted(set(self.factors), reverse=True):
            raise ValueError("Backtracking factors must be unique and decreasing")
        if self.check_probes < 1 or not 0 <= self.minimum_decrease < 1:
            raise ValueError("Invalid acceptance configuration")

    @torch.no_grad()
    def _evaluate(self, z, step, prompt, fit_probes=None, check_probes=None, check=True):
        final = self._rollout_to_final(z, step, prompt, None)
        video = self._preprocess(self.pipeline.decode_latents(final))
        base = self._tokens(video)
        if fit_probes is None:
            fit_probes = self._make_probes(video, self.config.energy_num_directions, self.generator)
        if check and check_probes is None:
            # Independent of the fit probes and latent directions; fixed across candidates.
            generator = torch.Generator(device=self.device).manual_seed(self.config.seed + 1000003 + step)
            check_probes = self._make_probes(video, self.check_probes, generator)

        def energy(probes):
            values = []
            for probe in probes:
                response = (self._tokens(video + self.config.energy_epsilon * probe) - base) / self.config.energy_epsilon
                values.append(response.mean(1).square().mean(-1))
            return torch.stack(values).mean(0)

        fit = energy(fit_probes)
        validation = energy(check_probes) if check else None
        return fit, validation, fit_probes, check_probes

    @staticmethod
    def _make_probes(video, count, generator):
        probes = []
        dims = tuple(range(1, video.ndim))
        for _ in range(count):
            r = torch.randn(video.shape, device=video.device, dtype=video.dtype, generator=generator)
            probes.append(r / r.square().mean(dims, keepdim=True).sqrt().clamp_min(1e-12))
        return probes

    @torch.no_grad()
    def __call__(self, pipeline, step, timestep, callback_kwargs):
        if not self._should_apply(step):
            return callback_kwargs
        start = time.perf_counter()
        before = callback_kwargs["latents"]
        if before.shape[0] != 1:
            raise ValueError("Checked rollout currently supports one video per call")
        prompt = callback_kwargs["prompt_embeds"]
        fit0, check0, fit_probes, check_probes = self._evaluate(before, step, prompt)
        if not torch.isfinite(fit0).all() or not torch.isfinite(check0).all():
            raise FloatingPointError("Nonfinite nominal energy")
        current = before.float()
        dims = tuple(range(1, current.ndim))
        gradient = torch.zeros_like(current)
        derivatives = []
        for _ in range(self.config.latent_num_directions):
            direction = torch.randn(current.shape, device=current.device, generator=self.latent_generator)
            direction /= direction.square().mean(dims, keepdim=True).sqrt().clamp_min(1e-12)
            positive = (current + self.config.latent_epsilon * direction).to(before.dtype)
            negative = (current - self.config.latent_epsilon * direction).to(before.dtype)
            eplus, _, _, _ = self._evaluate(positive, step, prompt, fit_probes, None, check=False)
            eminus, _, _, _ = self._evaluate(negative, step, prompt, fit_probes, None, check=False)
            derivative = (eplus - eminus) / (2 * self.config.latent_epsilon)
            if not torch.isfinite(derivative).all():
                raise FloatingPointError("Nonfinite directional derivative")
            gradient += derivative.reshape(-1, *([1] * (current.ndim - 1))) * direction
            derivatives.append(float(derivative[0]))
        gradient /= self.config.latent_num_directions
        grad_rms = gradient.square().mean(dims, keepdim=True).sqrt()
        latent_rms = current.square().mean(dims, keepdim=True).sqrt()
        attempts = []
        accepted = None
        if torch.isfinite(grad_rms).all() and float(grad_rms.max()) > 1e-12:
            normalized = gradient / grad_rms.clamp_min(1e-12)
            for factor in self.factors:
                candidate = (current - self.config.scale * factor * latent_rms * normalized).to(before.dtype)
                if not torch.isfinite(candidate).all():
                    raise FloatingPointError("Nonfinite candidate latent")
                fit, check, _, _ = self._evaluate(candidate, step, prompt, fit_probes, check_probes)
                if not torch.isfinite(fit).all() or not torch.isfinite(check).all():
                    raise FloatingPointError("Nonfinite candidate energy")
                passed = bool((fit < fit0 * (1-self.minimum_decrease)).all() and
                              (check < check0 * (1-self.minimum_decrease)).all())
                attempts.append(dict(factor=factor, fit_energy=float(fit[0]), check_energy=float(check[0]), accepted=passed))
                if passed:
                    callback_kwargs["latents"] = candidate
                    accepted = factor
                    break
        after = callback_kwargs["latents"]
        delta_rms = (after.float() - current).square().mean().sqrt()
        record = dict(step_index=step, timestep=int(timestep),
            status="applied" if accepted is not None else "rejected_all_candidates",
            fit_energy_before=float(fit0[0]), check_energy_before=float(check0[0]),
            directional_derivatives=derivatives, gradient_rms=float(grad_rms.max()),
            attempts=attempts, accepted_factor=accepted,
            effective_update_rms=float(delta_rms), latent_rms=float(latent_rms.max()),
            relative_update_rms=float(delta_rms/latent_rms.max().clamp_min(1e-12)),
            remaining_rollout_steps=len(pipeline.scheduler.timesteps)-step-1,
            seconds=time.perf_counter()-start,
            caveat="Separate acceptance probes are reused across backtracking candidates; this is not an independent final physics evaluation")
        self.records.append(record)
        with self.log_path.open("a") as stream:
            stream.write(json.dumps(record, allow_nan=False)+"\n")
        print("Checked rollout: "+json.dumps(record, allow_nan=False), flush=True)
        return callback_kwargs
