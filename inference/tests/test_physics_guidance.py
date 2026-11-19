"""Mathematical and integration checks; no downloads or GPU required."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from diffusers import CogVideoXDDIMScheduler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from physics_guidance import (
    PhysicsGuidance,
    PhysicsGuidedDDIMScheduler,
    boundary_scores,
    clean_estimate,
    decode_with_cpu_offload,
    gaussian_mask,
    sensitivity_energy,
    temporal_nms,
)


class NonlinearEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(0.75), requires_grad=False)

    def preprocess(self, decoded):
        return decoded, torch.arange(decoded.shape[2], device=decoded.device)

    def forward(self, video):
        b, c, frames, h, w = video.shape
        values = video.square().reshape(b, c, frames // 2, 2, h, w).mean((3, 4, 5))
        return values.transpose(1, 2).unsqueeze(2) * self.scale


class GuidanceTests(unittest.TestCase):
    def test_offloaded_causal_decode_preserves_outputs_and_cross_chunk_gradients(self):
        class Decoder(torch.nn.Module):
            def forward(self, sample, conv_cache=None):
                previous = sample.new_zeros(sample.shape[0], sample.shape[1], 1, *sample.shape[3:])
                if conv_cache is not None:
                    previous = conv_cache["state"]["previous"]
                output = torch.tanh(sample + 0.25 * previous)
                return output, {"state": {"previous": output[:, :, -1:]}}

        decoder = Decoder()

        def decode(x):
            cache, output = None, []
            for piece in x.split(2, dim=2):
                value, cache = decoder(piece, conv_cache=cache)
                output.append(value)
            return torch.cat(output, dim=2)

        pipe = SimpleNamespace(vae=SimpleNamespace(decoder=decoder), decode_latents=decode)
        x = torch.linspace(-1.0, 1.0, 12).reshape(1, 1, 6, 1, 2).requires_grad_()
        expected = decode(x)
        expected_grad = torch.autograd.grad(expected.square().sum(), x)[0]
        actual = decode_with_cpu_offload(pipe, x)
        actual_grad = torch.autograd.grad(actual.square().sum(), x)[0]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)
        self.assertEqual(decoder.forward.__func__, Decoder.forward)

    def config(self):
        config = json.loads((Path(__file__).resolve().parents[1] / "configs/physics_guidance.json").read_text())
        config.update(decode_scale=1.0, guidance_steps=[0], strength=0.005)
        return config

    def test_event_boundary_and_nms(self):
        features = torch.tensor([[1.0, 0.0]] * 4 + [[0.0, 1.0]] * 4)
        scores = boundary_scores(features)
        self.assertEqual(temporal_nms(scores, 2, 1), [3])
        self.assertEqual(temporal_nms(torch.zeros(8), 2, 1), [])
        self.assertTrue(torch.equal(boundary_scores(torch.ones(8, 4)), torch.zeros(8)))

    def test_soft_mask_has_peak_and_falls_with_distance(self):
        mask = gaussian_mask(torch.arange(9.0), torch.tensor([4.0]), 1.0)
        self.assertEqual(float(mask[4]), 1.0)
        self.assertGreater(float(mask[3]), float(mask[1]))
        self.assertTrue(torch.equal(mask, mask.flip(0)))
        self.assertEqual(float(gaussian_mask(torch.arange(9.0), torch.tensor([]), 1.0).sum()), 0.0)

    def test_finite_difference_energy_and_gradient_match_analytic_quadratic(self):
        x = torch.tensor([0.2, 0.5, 0.8, 1.3]).reshape(1, 1, 4, 1, 1).requires_grad_()
        seed = 123
        r = torch.randint(0, 2, x.shape, generator=torch.Generator().manual_seed(seed)).float() * 2 - 1
        encoder = lambda v: v.square().permute(0, 2, 3, 4, 1).reshape(1, 4, 1, 1)
        expected = (2 * (x * r).mean()).square()
        actual = sensitivity_energy(encoder, x, 0.01, 1, torch.Generator().manual_seed(seed))
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(
            torch.autograd.grad(actual, x)[0], torch.autograd.grad(expected, x)[0], atol=1e-5, rtol=1e-4
        )

    def test_clean_estimate_stops_denoiser_gradient(self):
        x = torch.ones(3, requires_grad=True)
        prediction = x.square() * 3
        clean = clean_estimate(x, prediction, torch.tensor(0.25), "v_prediction")
        torch.testing.assert_close(torch.autograd.grad(clean.sum(), x)[0], torch.full_like(x, 0.5))

    def test_zero_strength_preserves_every_ddim_step_bit_for_bit(self):
        base = CogVideoXDDIMScheduler(prediction_type="v_prediction", clip_sample=False)
        guided = PhysicsGuidedDDIMScheduler.from_config(base.config)
        cfg = self.config()
        cfg["strength"] = 0
        guided.physics_guidance = PhysicsGuidance(None, None, cfg, "event-guidance", Path("."))
        base.set_timesteps(8)
        guided.set_timesteps(8)
        x = torch.randn(1, 5, 4, 2, 2, generator=torch.Generator().manual_seed(2))
        y = x.clone()
        for timestep in base.timesteps:
            noise = x.sin()
            a = base.step(noise, timestep, x)
            b = guided.step(noise, timestep, y)
            self.assertTrue(torch.equal(a.prev_sample, b.prev_sample))
            self.assertTrue(torch.equal(a.pred_original_sample, b.pred_original_sample))
            x, y = a.prev_sample, b.prev_sample

    def test_latent_update_has_gradient_and_does_not_train_parameters(self):
        encoder = NonlinearEncoder()
        pipe = SimpleNamespace(
            vae=SimpleNamespace(dtype=torch.float32), decode_latents=lambda x: x.permute(0, 2, 1, 3, 4), _all_hooks=[]
        )
        cfg = self.config()
        with tempfile.TemporaryDirectory() as folder:
            guidance = PhysicsGuidance(pipe, encoder, cfg, "global-guidance", Path(folder))
            guidance.start_sample(0, 42)
            scheduler = CogVideoXDDIMScheduler(prediction_type="v_prediction")
            sample = torch.linspace(0.1, 1.0, 18).reshape(1, 6, 3, 1, 1)
            previous = sample * 0.9
            with torch.inference_mode():
                updated = guidance.update(scheduler, sample, sample * 0.2, 400, previous)
            self.assertFalse(torch.equal(previous, updated))
            self.assertTrue(torch.isfinite(updated).all())
            self.assertEqual(guidance.records[0]["status"], "applied")
            self.assertGreater(guidance.records[0]["effective_update_rms"], 0)
            self.assertTrue(all(p.grad is None for p in encoder.parameters()))

    def test_event_update_is_the_global_update_weighted_by_its_temporal_mask(self):
        encoder = NonlinearEncoder()
        pipe = SimpleNamespace(
            vae=SimpleNamespace(dtype=torch.float32), decode_latents=lambda x: x.permute(0, 2, 1, 3, 4), _all_hooks=[]
        )
        cfg = self.config()
        cfg.update(top_k=1, temporal_sigma=0.5)
        first = torch.tensor([1.0, 0.2, 0.2]).repeat(8, 1)
        second = torch.tensor([0.2, 1.0, 0.2]).repeat(8, 1)
        sample = torch.cat([first, second]).reshape(1, 16, 3, 1, 1)
        previous = sample * 0.9
        scheduler = CogVideoXDDIMScheduler(prediction_type="v_prediction")
        with tempfile.TemporaryDirectory() as folder:
            updates = {}
            for mode in ("global-guidance", "event-guidance"):
                guidance = PhysicsGuidance(pipe, encoder, cfg, mode, Path(folder))
                guidance.start_sample(0, 42)
                updates[mode] = guidance.update(scheduler, sample, sample * 0.2, 400, previous) - previous
                if mode == "event-guidance":
                    mask = torch.tensor(guidance.records[0]["latent_mask"]).view(1, 16, 1, 1, 1)
            self.assertGreater(float(mask.max()), float(mask.min()))
            torch.testing.assert_close(
                updates["event-guidance"], updates["global-guidance"] * mask, atol=1e-7, rtol=1e-4
            )


if __name__ == "__main__":
    unittest.main()
