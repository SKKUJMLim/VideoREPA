import sys,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from jepa_spectral_guidance import select_descent,JEPASpectralGuidance,tensor_sha

class SpectralGuidanceTests(unittest.TestCase):
    def test_negative_energy_rejects_small_increase(self):
        self.assertIsNone(select_descent(-100.,[dict(energy=-99.95)],.001))
        best=select_descent(-100.,[dict(energy=-99.95),dict(energy=-101.)],.001)
        self.assertEqual(best['energy'],-101.)
    def test_positive_and_zero_energy_descent(self):
        self.assertEqual(select_descent(10.,[dict(energy=9.)],.01)['energy'],9.)
        self.assertIsNone(select_descent(0.,[dict(energy=.01)],.001))
        self.assertEqual(select_descent(0.,[dict(energy=-.01)],.001)['energy'],-.01)
    def test_nonfinite_energy_rejected(self):
        with self.assertRaises(FloatingPointError):select_descent(-10.,[dict(energy=float('nan'))],.001)
    def make(self,folder):
        g=object.__new__(JEPASpectralGuidance);g.steps={0};g.config=SimpleNamespace(scale=.03)
        g.minimum=.001;g.records=[];g.log_path=Path(folder)/'guide.jsonl';g.expected_final_sha=None
        g.cfg_direction=torch.ones(1,2,1,2,2);g.cache={}
        pipe=SimpleNamespace(scheduler=SimpleNamespace(alphas_cumprod=torch.ones(10),timesteps=torch.arange(3)))
        def evaluate(z,step,prompt,label):
            energy=float(z.float().square().mean())-2
            return dict(energy=energy,score=-energy,final_latent_sha256=tensor_sha(z),energy_call=0,energy_seconds=0,cache_hit=False)
        g._evaluate=evaluate
        return g,pipe
    def test_bidirectional_update_decreases_energy_without_mutating_input_or_rng(self):
        with tempfile.TemporaryDirectory() as folder:
            g,p=self.make(folder);x=torch.ones(1,2,1,2,2);original=x.clone();rng=torch.random.get_rng_state().clone()
            out=g(p,0,torch.tensor(5),dict(latents=x,prompt_embeds=None))['latents']
            self.assertTrue(torch.equal(x,original));self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))
            self.assertLess(g.records[0]['energy_after'],g.records[0]['energy_before'])
            self.assertEqual(g.records[0]['selected_sign'],-1)
            self.assertAlmostEqual(float((out-x).square().mean().sqrt()),.03,places=6)
            g(p,2,torch.tensor(0),dict(latents=out,prompt_embeds=None))
            self.assertTrue(g.records[-1]['exact_latent_match'])
    def test_inconsistent_final_continuation_raises(self):
        with tempfile.TemporaryDirectory() as folder:
            g,p=self.make(folder);g.expected_final_sha=tensor_sha(torch.zeros(1))
            with self.assertRaises(RuntimeError):g(p,2,torch.tensor(0),dict(latents=torch.ones(1)))

if __name__=='__main__':unittest.main()
