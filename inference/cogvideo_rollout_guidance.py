"""Pinned CogVideo guidance core, adapted to this runner's DDIM/FP32 encoder.

The inherited energy, probes, finite-difference correction and relative RMS
scaling are upstream code, not the direct-autograd VideoREPA prototype.
Full-frame resize is inherited too. This is not bitwise legacy reproduction:
the native FP32 encoder and constant-CFG DDIM baseline are explicit controls.
"""

import json
import time
from pathlib import Path

import torch
from diffusers import CogVideoXDDIMScheduler, CogVideoXDPMScheduler

from reference.cogvideo_guidance import PhysicsGuidanceConfig, VJEPAPhysicsGuidance


class CogVideoRolloutGuidance(VJEPAPhysicsGuidance):
    supports_dynamic_cfg = False

    def __init__(self, pipe, encoder, config, output_dir, generation_config):
        if type(pipe.scheduler) not in (CogVideoXDDIMScheduler, CogVideoXDPMScheduler):
            raise ValueError("Rollout requires native CogVideoX DDIM or DPM")
        if generation_config["use_dynamic_cfg"] and not self.supports_dynamic_cfg:
            raise ValueError("Reference adapter requires explicit constant CFG")
        self.use_dynamic_cfg = generation_config["use_dynamic_cfg"]
        if config["decode_scale"] != 1:
            raise ValueError("Reference guidance decodes at full resolution")
        if config["strength"] < 0:
            raise ValueError("Reference guidance strength must be nonnegative")
        self.pipeline, self.encoder = pipe, encoder
        self.config = PhysicsGuidanceConfig(
            scale=config["strength"],
            num_frames=config["world_frames"],
            energy_epsilon=config["difference_epsilon"],
            energy_num_directions=config["difference_probes"],
            token_aggregation=config.get("token_aggregation", "pooled"),
            latent_epsilon=config.get("latent_epsilon", 0.05),
            latent_num_directions=config.get("latent_num_directions", 1),
            rollout_to_final=True,
            maximize=False,
        )
        if self.config.token_aggregation != "pooled":
            raise ValueError("Initial reference audit supports pooled energy only")
        if self.config.latent_epsilon <= 0 or self.config.latent_num_directions < 1:
            raise ValueError("Invalid latent finite-difference parameters")
        self.steps = set(config["guidance_steps"])
        self.cfg_scale = generation_config["guidance_scale"]
        self.device, self.dtype = encoder.mean.device, torch.float32
        self.image_mean = encoder.mean.permute(0, 2, 1, 3, 4)
        self.image_std = encoder.std.permute(0, 2, 1, 3, 4)
        self.crop_size = (config["crop_size"], config["crop_size"])
        self.output_dir, self.records = Path(output_dir), []
        self.dpm_state = None
        if type(pipe.scheduler) is CogVideoXDPMScheduler:
            # The pipeline keeps multistep history in a local variable. Capture
            # the native step's returned history without changing its output.
            native_step = pipe.scheduler.step

            def capture_step(model_output, old_pred_original_sample, timestep,
                             timestep_back, sample, eta=0.0, generator=None,
                             return_dict=False, **kwargs):
                if not isinstance(generator, torch.Generator) or return_dict:
                    raise ValueError("DPM guidance requires one explicit generator and tuple output")
                result = native_step(model_output, old_pred_original_sample, timestep,
                                     timestep_back, sample, eta=eta, generator=generator,
                                     return_dict=False, **kwargs)
                self.dpm_state = (int(timestep), result[1].detach().clone(),
                                  generator.device, generator.get_state().clone())
                return result

            pipe.scheduler.step = capture_step

    def start_sample(self, index, seed):
        self.records, self.config.seed = [], seed
        self.dpm_state = None
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        self.latent_generator = torch.Generator(device=self.pipeline._execution_device).manual_seed(seed + 1)
        self.log_path = self.output_dir / f"guidance_prompt_{index:03d}_seed_{seed}.jsonl"

    def _should_apply(self, step):
        return self.config.scale > 0 and step in self.steps

    def _tokens(self, video):
        # Upstream preprocess returns [B,F,C,H,W]; native encoder expects B,C,F,H,W.
        return self.encoder(video.permute(0, 2, 1, 3, 4)).flatten(1, 2).float()

    @torch.no_grad()
    def _rollout_to_final(self, latents, step, prompt_embeds, negative_prompt_embeds):
        if self.use_dynamic_cfg:
            raise ValueError("Legacy rollout does not implement Dynamic CFG")
        del negative_prompt_embeds  # CFG embeddings are already concatenated by the pipeline.
        pipe = self.pipeline
        scheduler = type(pipe.scheduler).from_config(pipe.scheduler.config)
        scheduler.set_timesteps(len(pipe.scheduler.timesteps), device=latents.device)
        if not torch.equal(scheduler.timesteps, pipe.scheduler.timesteps):
            raise ValueError("Reference rollout schedule differs from the main schedule")
        height = latents.shape[-2] * pipe.vae_scale_factor_spatial
        width = latents.shape[-1] * pipe.vae_scale_factor_spatial
        rotary = (pipe._prepare_rotary_positional_embeddings(height, width, latents.size(1), latents.device)
                  if pipe.transformer.config.use_rotary_positional_embeddings else None)
        do_cfg = prompt_embeds.shape[0] == 2 * latents.shape[0]
        if prompt_embeds.shape[0] not in (latents.shape[0], 2 * latents.shape[0]):
            raise ValueError("Unexpected prompt embedding batch")
        x = latents.clone()
        is_dpm = isinstance(scheduler, CogVideoXDPMScheduler)
        old_prediction, generator = None, None
        if is_dpm:
            if self.dpm_state is None or self.dpm_state[0] != int(scheduler.timesteps[step]):
                raise ValueError("DPM rollout lacks history for the current callback step")
            _, old_prediction, generator_device, rng_state = self.dpm_state
            old_prediction = old_prediction.clone()
            generator = torch.Generator(device=generator_device)
            generator.set_state(rng_state.clone())
        # The callback receives x_(t-1). Never repeat the just-completed step.
        for index in range(step + 1, len(scheduler.timesteps)):
            timestep = scheduler.timesteps[index]
            model_input = torch.cat([x, x]) if do_cfg else x
            model_input = scheduler.scale_model_input(model_input, timestep)
            prediction = pipe.transformer(
                hidden_states=model_input,
                encoder_hidden_states=prompt_embeds,
                timestep=timestep.expand(model_input.shape[0]),
                image_rotary_emb=rotary,
                attention_kwargs=getattr(pipe, "_attention_kwargs", None),
                return_dict=False,
            )[0].float()
            if do_cfg:
                uncond, cond = prediction.chunk(2)
                prediction = uncond + self.cfg_scale * (cond - uncond)
            if is_dpm:
                x, old_prediction = scheduler.step(
                    prediction, old_prediction, timestep, scheduler.timesteps[index - 1],
                    x, eta=0.0, generator=generator, return_dict=False)
            else:
                x = scheduler.step(prediction, timestep, x, eta=0.0, return_dict=False)[0]
            x = x.to(prompt_embeds.dtype)
        return x.detach()

    def __call__(self, pipeline, step, timestep, callback_kwargs):
        if not self._should_apply(step):
            return callback_kwargs
        before = callback_kwargs["latents"].detach().clone()
        started = time.perf_counter()
        result = super().__call__(pipeline, step, timestep, callback_kwargs)
        after = result["latents"]
        if not torch.isfinite(after).all():
            raise FloatingPointError("Reference guidance returned nonfinite latents")
        update_rms = (after.float() - before.float()).square().mean().sqrt()
        latent_rms = before.float().square().mean().sqrt()
        record = {
            "step_index": step, "timestep": int(timestep),
            "status": "applied" if update_rms > 0 else "skipped_zero_or_invalid_update",
            "effective_update_rms": float(update_rms), "latent_rms": float(latent_rms),
            "relative_update_rms": float(update_rms / latent_rms.clamp_min(1e-12)),
            "remaining_rollout_steps": len(pipeline.scheduler.timesteps) - step - 1,
            "seconds": time.perf_counter() - started,
        }
        self.records.append(record)
        with self.log_path.open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        print(f"Reference guidance: {json.dumps(record)}", flush=True)
        return result
