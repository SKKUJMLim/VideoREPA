import json
import math
from pathlib import Path
import sys
import unittest
import torch
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'inference'))
from st_jepa_score import probes,sketch,gram_energy,sequential_gradient,representation
from st_jepa_guidance import clean_prediction,native_clean_step


class STTests(unittest.TestCase):
    def test_direct_and_recomputed_gradient(self):
        torch.manual_seed(8)
        a=torch.randn(12,17,dtype=torch.float64)
        feature=lambda x:torch.sin(a@x)+.2*(a@x).square()
        x=torch.randn(17,dtype=torch.float64,requires_grad=True)
        v=probes(x.shape,20261203,8,'cpu',torch.float64);delta=.01*math.sqrt(x.numel())
        e=gram_energy(sketch(feature,x,v,delta));direct,=torch.autograd.grad(e,x)
        recomputed,r=sequential_gradient(feature,x.detach(),v,delta)
        self.assertTrue(torch.allclose(direct,recomputed,rtol=1e-9,atol=1e-10))
        direction=torch.randn_like(x);direction/=direction.norm();h=1e-5
        numeric=(gram_energy(sketch(feature,x.detach()+h*direction,v,delta))-gram_energy(sketch(feature,x.detach()-h*direction,v,delta)))/(2*h)
        self.assertAlmostEqual(float(direct@direction),float(numeric),places=7)
    def test_decomposition_zero_and_scale(self):
        q=torch.randn(20,8,dtype=torch.float64)
        e,r,_=gram_energy(q,diagnostics=True)
        self.assertLess(r['decomposition_error'],1e-11)
        self.assertAlmostEqual(float(e),-.5*float(torch.linalg.slogdet(q.T@q+1e-6*torch.eye(8))[1])/8,places=10)
        e,r,_=gram_energy(torch.zeros_like(q),diagnostics=True)
        self.assertTrue(r['s_zero']);self.assertIsNone(r['normalized_eigenvalues'])
        self.assertAlmostEqual(float(e),-.5*math.log(1e-6),places=10)
        h=torch.randn(1,1,4,7,dtype=torch.float64).repeat(1,8,1,1)
        self.assertAlmostEqual(float(representation(h).square().sum()),float(representation(h,False).square().sum()),places=10)
    def test_probe_rng(self):
        before=torch.get_rng_state().clone();a=probes((17,),20261203,8,'cpu')
        b=probes((17,),20261203,8,'cpu');self.assertTrue(torch.equal(before,torch.get_rng_state()))
        self.assertTrue(all(torch.equal(x,y) for x,y in zip(a,b)))
        self.assertTrue(all(abs(float(x.norm())-1)<1e-6 for x in a))
    def test_native_dpm_clean_branch_and_history_rng(self):
        from diffusers import CogVideoXDPMScheduler
        config=json.loads((ROOT/'ckpt/cogvideox-5b/scheduler/scheduler_config.json').read_text())
        for dtype in [torch.float32,torch.bfloat16]:
            s=CogVideoXDPMScheduler.from_config(config,timestep_spacing='trailing');s.set_timesteps(50)
            g1=torch.Generator().manual_seed(42);g2=torch.Generator().manual_seed(42)
            rand=torch.Generator().manual_seed(17)
            x=torch.randn((1,3,4,5,5),generator=rand).to(dtype);y=x.clone();old1=old2=None
            for i,t in enumerate(s.timesteps):
                output=torch.randn(x.shape,generator=rand)
                back=s.timesteps[i-1] if i else None
                a,old1=s.step(output,old1,t,back,x,generator=g1,return_dict=False)
                clean=clean_prediction(s,output,t,y)
                b,old2=native_clean_step(s,clean,old2,t,back,y,generator=g2,return_dict=False)
                self.assertTrue(torch.equal(a,b));self.assertTrue(torch.equal(old1,old2))
                self.assertTrue(torch.equal(g1.get_state(),g2.get_state()))
                self.assertEqual(s.config.prediction_type,'v_prediction')
                x=a.to(dtype);y=b.to(dtype)
    def test_hook_applies_before_update_and_keeps_generator_signature(self):
        import inspect,tempfile
        from types import SimpleNamespace
        from diffusers import CogVideoXDPMScheduler
        from st_jepa_guidance import STGuidance
        config=json.loads((ROOT/'ckpt/cogvideox-5b/scheduler/scheduler_config.json').read_text())
        s=CogVideoXDPMScheduler.from_config(config,timestep_spacing='trailing');s.set_timesteps(50)
        reference=CogVideoXDPMScheduler.from_config(config,timestep_spacing='trailing');reference.set_timesteps(50)
        with tempfile.TemporaryDirectory() as tmp:
            guide=STGuidance(SimpleNamespace(scheduler=s),None,Path(tmp));calls=[]
            def correct(clean,index,t):calls.append(index);return clean*.99
            guide.correct=correct
            self.assertIn('generator',inspect.signature(s.step).parameters)
            a=torch.ones(1,3,2,2,2);b=a.clone();h1=h2=None
            g1=torch.Generator().manual_seed(42);g2=torch.Generator().manual_seed(42)
            for i,t in enumerate(s.timesteps):
                prediction=torch.ones_like(a)*.1;back=s.timesteps[i-1] if i else None
                clean=clean_prediction(reference,prediction,t,b)
                if i in [25,30,35,40,45]:clean=clean*.99
                b,h2=native_clean_step(reference,clean,h2,t,back,b,generator=g2,return_dict=False)
                a,h1=s.step(prediction,h1,t,back,a,generator=g1,return_dict=False)
                self.assertTrue(torch.equal(a,b) and torch.equal(h1,h2))
                self.assertTrue(torch.equal(g1.get_state(),g2.get_state()))
            self.assertEqual(calls,[25,30,35,40,45])


if __name__=='__main__':unittest.main()
