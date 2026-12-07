import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
import torch
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'inference'))
from st_jepa_state_guidance import StateSTGuidance,state_update,spatial_lowpass
from diffusers import CogVideoXDPMScheduler


class StateTests(unittest.TestCase):
    def test_rms_is_relative_to_native_next_not_clean(self):
        rng=torch.Generator().manual_seed(7)
        x=torch.randn((1,3,4,16,16),generator=rng)
        g=torch.randn(x.shape,generator=rng)
        y,_=state_update(x,g,.01)
        ratio=(y-x).square().mean().sqrt()/x.square().mean().sqrt()
        self.assertAlmostEqual(float(ratio),.01,places=7)
        self.assertLess(float(((y-x)*g).sum()),0.)

    def test_spatial_projector_preserves_dc_and_temporal_structure(self):
        x=torch.arange(3.).reshape(1,3,1,1,1).expand(1,3,2,16,16)
        self.assertTrue(torch.allclose(spatial_lowpass(x),x))
        checker=(torch.arange(16)[:,None]+torch.arange(16)[None,:])%2*2-1
        self.assertLess(float(spatial_lowpass(checker.float()).abs().max()),1e-6)
        g=torch.randn(1,3,2,16,16)
        p=spatial_lowpass(g)
        self.assertTrue(torch.allclose(spatial_lowpass(p),p,atol=1e-6))
        self.assertGreaterEqual(float((g*p).sum()),0.)

    def test_native_history_rng_and_zero_strength(self):
        cfg=json.loads((ROOT/'ckpt/cogvideox-5b/scheduler/scheduler_config.json').read_text())
        for strength in [0.,.01]:
            a=CogVideoXDPMScheduler.from_config(cfg,timestep_spacing='trailing');a.set_timesteps(50)
            b=CogVideoXDPMScheduler.from_config(cfg,timestep_spacing='trailing');b.set_timesteps(50)
            with tempfile.TemporaryDirectory() as tmp:
                guide=StateSTGuidance(SimpleNamespace(scheduler=a),None,Path(tmp),strength=strength)
                guide.gradient=lambda clean,index:(torch.ones_like(clean),{'energy_before':{'energy':1.}})
                x=torch.ones(1,3,2,4,4,dtype=torch.bfloat16);history=None
                ga=torch.Generator().manual_seed(42);gb=torch.Generator().manual_seed(42)
                for i,t in enumerate(a.timesteps):
                    back=a.timesteps[i-1] if i else None
                    pred=torch.ones_like(x).float()*.1
                    native,h=b.step(pred,history,t,back,x,generator=gb,return_dict=False)
                    y,hy=a.step(pred,history,t,back,x,generator=ga,return_dict=False)
                    self.assertTrue(torch.equal(h,hy));self.assertTrue(torch.equal(ga.get_state(),gb.get_state()))
                    if strength and i in guide.steps:
                        expected,_=state_update(native,torch.ones_like(h),strength)
                        self.assertTrue(torch.equal(expected,y))
                    else:self.assertTrue(torch.equal(native,y))
                    x=y.bfloat16();history=hy
                self.assertEqual(len(guide.records),5 if strength else 0)


if __name__=='__main__':unittest.main()
