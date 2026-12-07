import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'inference'))
from st_jepa_guidance import STGuidance
from st_jepa_exploration import ObservedSTGuidance
from diffusers import CogVideoXDPMScheduler


class InstrumentationTests(unittest.TestCase):
    def test_observation_does_not_change_sampling_rng_or_history(self):
        config = json.loads((ROOT / 'ckpt/cogvideox-5b/scheduler/scheduler_config.json').read_text())
        with tempfile.TemporaryDirectory() as tmp:
            guides = []
            for cls in [STGuidance, ObservedSTGuidance]:
                scheduler = CogVideoXDPMScheduler.from_config(config, timestep_spacing='trailing')
                scheduler.set_timesteps(50)
                guide = cls(SimpleNamespace(scheduler=scheduler), None, Path(tmp), strength=.03)
                guide.correct = lambda clean, index, t: clean * .97
                guides.append(guide)
            x = torch.ones(1, 3, 2, 2, 2, dtype=torch.bfloat16); y = x.clone()
            history = [None, None]
            generators = [torch.Generator().manual_seed(42), torch.Generator().manual_seed(42)]
            for i, t in enumerate(guides[0].pipe.scheduler.timesteps):
                previous = guides[0].pipe.scheduler.timesteps[i-1] if i else None
                prediction = torch.ones_like(x).float() * .1
                x, history[0] = guides[0].step(prediction, history[0], t, previous, x, generator=generators[0])
                y, history[1] = guides[1].step(prediction, history[1], t, previous, y, generator=generators[1])
                self.assertTrue(torch.equal(x, y))
                self.assertTrue(torch.equal(history[0], history[1]))
                self.assertTrue(torch.equal(generators[0].get_state(), generators[1].get_state()))
                x = x.bfloat16(); y = y.bfloat16()
            records = guides[1].transmission
            self.assertEqual([r['step_index'] for r in records], [25, 30, 35, 40, 45])
            self.assertTrue(all(r['next_latent_delta_rms'] > 0 for r in records))


if __name__ == '__main__':
    unittest.main()
