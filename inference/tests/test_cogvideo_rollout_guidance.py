"""CPU regression checks for callback timestep, relative scaling, and RNG isolation."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from diffusers import CogVideoXDDIMScheduler, CogVideoXDPMScheduler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cogvideo_rollout_guidance import CogVideoRolloutGuidance


class TinyTransformer:
    config = SimpleNamespace(use_rotary_positional_embeddings=False)

    def __init__(self):
        self.calls = []

    def __call__(self, hidden_states, encoder_hidden_states, timestep, **kwargs):
        self.calls.append(int(timestep[0]))
        condition = encoder_hidden_states.reshape(-1, 1, 1, 1, 1)
        return (hidden_states * 0.02 + condition * 0.03 + timestep[0] * 0.0001,)


class ReferenceTests(unittest.TestCase):
    def test_dpm_rollout_matches_main_continuation_without_advancing_rng(self):
        with tempfile.TemporaryDirectory() as folder:
            scheduler = CogVideoXDPMScheduler(prediction_type="v_prediction", clip_sample=False,
                                             timestep_spacing="trailing", rescale_betas_zero_snr=True)
            scheduler.set_timesteps(8)
            pipe = SimpleNamespace(scheduler=scheduler, transformer=TinyTransformer(),
                                   vae_scale_factor_spatial=8, _execution_device=torch.device("cpu"))
            encoder = SimpleNamespace(mean=torch.zeros(1,3,1,1,1), std=torch.ones(1,3,1,1,1))
            guide = CogVideoRolloutGuidance(pipe, encoder,
                dict(strength=.01,world_frames=4,difference_epsilon=.01,difference_probes=1,
                     guidance_steps=[3],decode_scale=1.,crop_size=4),folder,
                dict(use_dynamic_cfg=False,guidance_scale=3.))
            guide.start_sample(0,42)
            generator = torch.Generator().manual_seed(42)
            x = torch.randn((1,2,1,2,2),generator=generator).to(torch.bfloat16)
            embeds = torch.tensor([[.2],[.8]],dtype=torch.bfloat16)
            old = None
            for i,t in enumerate(scheduler.timesteps):
                prediction = pipe.transformer(torch.cat([x,x]),embeds,t.expand(2))[0].float()
                uncond,cond = prediction.chunk(2)
                x,old = scheduler.step(uncond+3*(cond-uncond),old,t,
                    scheduler.timesteps[i-1] if i else None,x,generator=generator,return_dict=False)
                x = x.to(embeds.dtype)
                if i == 3:
                    state = generator.get_state().clone()
                    expected = guide._rollout_to_final(x,3,embeds,None)
                    repeated = guide._rollout_to_final(x,3,embeds,None)
                    self.assertTrue(torch.equal(state,generator.get_state()))
                    torch.testing.assert_close(expected,repeated,rtol=0,atol=0)
                    self.assertTrue(torch.isfinite(expected).all())
            torch.testing.assert_close(x,expected,rtol=0,atol=0)

    def make_guide(self, folder, strength=0.01):
        scheduler = CogVideoXDDIMScheduler(prediction_type="v_prediction", clip_sample=False)
        scheduler.set_timesteps(8)
        pipe = SimpleNamespace(scheduler=scheduler, transformer=TinyTransformer(),
                               vae_scale_factor_spatial=8, _execution_device=torch.device("cpu"))
        encoder = SimpleNamespace(mean=torch.zeros(1, 3, 1, 1, 1), std=torch.ones(1, 3, 1, 1, 1))
        config = dict(strength=strength, world_frames=4, difference_epsilon=0.01,
                      difference_probes=1, guidance_steps=[3], decode_scale=1.0, crop_size=4)
        guide = CogVideoRolloutGuidance(pipe, encoder, config, folder,
                                       dict(use_dynamic_cfg=False, guidance_scale=3.0))
        guide.start_sample(0, 42)
        return guide, pipe

    def test_rollout_continues_after_callback_step_with_exact_cfg_and_no_rng_mutation(self):
        with tempfile.TemporaryDirectory() as folder:
            guide, pipe = self.make_guide(folder)
            x = torch.linspace(0.1, 0.8, 8).reshape(1, 2, 1, 2, 2)
            original = x.clone()
            embeds = torch.tensor([[0.2], [0.8]])
            rng = torch.random.get_rng_state().clone()
            schedule = pipe.scheduler.timesteps.clone()
            actual = guide._rollout_to_final(x, 3, embeds, None)
            self.assertEqual(pipe.transformer.calls, [int(t) for t in schedule[4:]])
            expected = x.clone()
            independent = CogVideoXDDIMScheduler.from_config(pipe.scheduler.config)
            independent.set_timesteps(8)
            for t in independent.timesteps[4:]:
                uncond = expected * 0.02 + 0.2 * 0.03 + t * 0.0001
                cond = expected * 0.02 + 0.8 * 0.03 + t * 0.0001
                expected = independent.step(uncond + 3.0 * (cond - uncond), t, expected).prev_sample
            torch.testing.assert_close(actual, expected)
            self.assertTrue(torch.equal(x, original))
            self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))
            self.assertTrue(torch.equal(pipe.scheduler.timesteps, schedule))
            self.assertTrue(torch.equal(guide._rollout_to_final(x, 7, embeds, None), x))

    def test_upstream_correction_is_per_sample_relative_and_descends_quadratic(self):
        with tempfile.TemporaryDirectory() as folder:
            guide, pipe = self.make_guide(folder)
            sentinel = object()
            calls = []

            def objective(x, step, prompt, negative, probes=None, selected_indices=None):
                calls.append(probes)
                return x.float().square().flatten(1).sum(1), sentinel, None

            guide._objective = objective
            x = torch.linspace(0.2, 1.8, 16).reshape(2, 2, 1, 2, 2)
            kwargs = dict(latents=x, prompt_embeds=torch.zeros(2, 1), negative_prompt_embeds=None)
            out = guide(pipe, 3, pipe.scheduler.timesteps[3], kwargs)["latents"]
            relative = (out - x).square().flatten(1).mean(1).sqrt() / x.square().flatten(1).mean(1).sqrt()
            torch.testing.assert_close(relative, torch.full((2,), 0.01), atol=1e-6, rtol=1e-5)
            self.assertTrue(torch.all(out.square().flatten(1).sum(1) < x.square().flatten(1).sum(1)))
            self.assertIsNone(calls[0])
            self.assertIs(calls[1], sentinel)

    def test_5b_rotary_embeddings_and_bfloat16_survive_rollout(self):
        with tempfile.TemporaryDirectory() as folder:
            guide, pipe = self.make_guide(folder)
            rotary = (torch.ones(2), torch.zeros(2))
            requested = []
            outer = self

            class RotaryTransformer(TinyTransformer):
                config = SimpleNamespace(use_rotary_positional_embeddings=True)

                def __call__(self, hidden_states, encoder_hidden_states, timestep, **kwargs):
                    outer.assertIs(kwargs["image_rotary_emb"], rotary)
                    outer.assertEqual(hidden_states.dtype, torch.bfloat16)
                    return super().__call__(hidden_states, encoder_hidden_states, timestep, **kwargs)

            pipe.transformer = RotaryTransformer()
            def prepare_rotary(height, width, frames, device):
                requested.append((height, width, frames, device.type))
                return rotary
            pipe._prepare_rotary_positional_embeddings = prepare_rotary
            x = torch.ones(1, 2, 1, 2, 2, dtype=torch.bfloat16)
            result = guide._rollout_to_final(x, 3, torch.zeros(2, 1, dtype=torch.bfloat16), None)
            self.assertEqual(requested, [(16, 16, 2, "cpu")])
            self.assertEqual(result.dtype, torch.bfloat16)
            self.assertTrue(torch.isfinite(result).all())
            self.assertEqual(len(pipe.transformer.calls), 4)

    def test_nonfinite_objective_leaves_latent_untouched(self):
        with tempfile.TemporaryDirectory() as folder:
            guide, pipe = self.make_guide(folder)
            guide._objective = lambda *a, **kw: (torch.tensor([float("nan")]), [], None)
            x = torch.ones(1, 2, 1, 2, 2)
            kwargs = dict(latents=x, prompt_embeds=torch.zeros(1, 1), negative_prompt_embeds=None)
            self.assertTrue(torch.equal(guide(pipe, 3, pipe.scheduler.timesteps[3], kwargs)["latents"], x))

    def test_zero_strength_never_calls_objective_and_preserves_latent(self):
        with tempfile.TemporaryDirectory() as folder:
            guide, pipe = self.make_guide(folder, strength=0)
            guide._objective = lambda *a, **kw: self.fail("zero strength evaluated objective")
            x = torch.ones(1, 2, 1, 2, 2)
            kwargs = dict(latents=x, prompt_embeds=torch.zeros(1, 1), negative_prompt_embeds=None)
            self.assertIs(guide(pipe, 3, pipe.scheduler.timesteps[3], kwargs), kwargs)
            self.assertEqual(guide.records, [])


if __name__ == "__main__":
    unittest.main()
