"""CPU checks of acceptance, rejection, and preservation of the main path."""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from diffusers import CogVideoXDDIMScheduler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from checked_rollout_guidance import CheckedRolloutGuidance


class CheckedRolloutTests(unittest.TestCase):
    def make(self, folder, strength=0.01):
        scheduler = CogVideoXDDIMScheduler()
        scheduler.set_timesteps(8)
        pipe = SimpleNamespace(scheduler=scheduler, _execution_device=torch.device("cpu"))
        encoder = SimpleNamespace(mean=torch.zeros(1,3,1,1,1), std=torch.ones(1,3,1,1,1))
        config = dict(strength=strength, world_frames=4, difference_epsilon=.01, difference_probes=4,
                      guidance_steps=[3], decode_scale=1., crop_size=4, latent_num_directions=4)
        guide = CheckedRolloutGuidance(pipe, encoder, config, folder, dict(use_dynamic_cfg=False, guidance_scale=6))
        guide.start_sample(0,42)
        return guide, pipe

    def test_accepts_only_when_both_energies_decrease_without_mutating_input_or_rng(self):
        with tempfile.TemporaryDirectory() as folder:
            guide, pipe = self.make(folder)
            fit_probes, check_probes = object(), object()
            calls = []
            def evaluate(z, step, prompt, fit=None, check_set=None, check=True):
                calls.append((fit,check_set,check))
                value=z.square().flatten(1).mean(1)
                return value, value if check else None, fit_probes, check_probes
            guide._evaluate=evaluate
            x=torch.ones(1,2,1,2,2)
            original=x.clone()
            rng=torch.random.get_rng_state().clone()
            out=guide(pipe,3,torch.tensor(500),dict(latents=x,prompt_embeds=None))["latents"]
            self.assertLess(float(out.square().mean()),1)
            self.assertTrue(torch.equal(x,original))
            self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))
            self.assertEqual(guide.records[0]["status"],"applied")
            self.assertIs(calls[-1][0],fit_probes)
            self.assertIs(calls[-1][1],check_probes)
            self.assertLessEqual(guide.records[0]["relative_update_rms"],0.010001)

    def test_rejects_fit_improvement_when_separate_probe_objective_worsens(self):
        with tempfile.TemporaryDirectory() as folder:
            guide, pipe=self.make(folder)
            guide._evaluate=lambda z,*a,**kw: (z.square().flatten(1).mean(1),(z-2).square().flatten(1).mean(1),[],[])
            x=torch.ones(1,2,1,2,2)
            out=guide(pipe,3,torch.tensor(500),dict(latents=x,prompt_embeds=None))["latents"]
            self.assertIs(out,x)
            self.assertEqual(len(guide.records[0]["attempts"]),3)
            self.assertEqual(guide.records[0]["status"],"rejected_all_candidates")

    def test_zero_strength_never_evaluates(self):
        with tempfile.TemporaryDirectory() as folder:
            guide,pipe=self.make(folder,strength=0)
            guide._evaluate=lambda *a,**kw: self.fail("Unexpected objective call")
            kwargs=dict(latents=torch.ones(1,2,1,2,2),prompt_embeds=None)
            self.assertIs(guide(pipe,3,torch.tensor(500),kwargs),kwargs)

    def test_nonfinite_nominal_energy_raises_before_mutation(self):
        with tempfile.TemporaryDirectory() as folder:
            guide,pipe=self.make(folder)
            guide._evaluate=lambda *a,**kw: (torch.tensor([float("nan")]),torch.ones(1),[],[])
            x=torch.ones(1,2,1,2,2)
            kwargs=dict(latents=x,prompt_embeds=None)
            with self.assertRaises(FloatingPointError):
                guide(pipe,3,torch.tensor(500),kwargs)
            self.assertIs(kwargs["latents"],x)


if __name__=="__main__":
    unittest.main()
