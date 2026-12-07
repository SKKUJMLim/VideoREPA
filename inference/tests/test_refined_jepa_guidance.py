import sys,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from refined_jepa_guidance import RefinedJEPAGuidance
from jepa_spectral_guidance import tensor_sha

class RefinementTests(unittest.TestCase):
    def test_backtracks_only_after_full_energy_rejection(self):
        with tempfile.TemporaryDirectory() as folder:
            g=object.__new__(RefinedJEPAGuidance);g.steps={0};g.config=SimpleNamespace(scale=.03);g.minimum=1e-5
            g.proposed_steps={0:.02};g.factors=[1.,.5,.25];g.expected_final_sha=None;g.records=[];g.log_path=Path(folder)/'guide.jsonl';g.cfg_direction=torch.ones(1,2,1,2,2)
            calls=[]
            def evaluate(z,step,prompt,label):
                x=float(z.mean());e=-2+(x-1.007)**2;calls.append(x)
                return dict(energy=e,score=-e,final_latent_sha256=tensor_sha(z))
            g._evaluate=evaluate
            p=SimpleNamespace(scheduler=SimpleNamespace(alphas_cumprod=torch.ones(10),timesteps=torch.arange(3)))
            x=torch.ones(1,2,1,2,2);out=g(p,0,torch.tensor(2),dict(latents=x,prompt_embeds=None))['latents']
            self.assertEqual(len(calls),3)
            self.assertAlmostEqual(float(out.mean()),1.01,places=5)
            self.assertEqual(g.records[0]['status'],'applied')
            self.assertLess(g.records[0]['energy_after'],g.records[0]['energy_before'])
            self.assertTrue(torch.equal(x,torch.ones_like(x)))

if __name__=='__main__':unittest.main()
