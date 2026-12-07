import sys
from pathlib import Path
import unittest
import torch
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'inference'))
from st_jepa_balanced_guidance import precondition
from st_jepa_state_guidance import state_update
from st_jepa_score import rms


class BalancedTests(unittest.TestCase):
    def test_sign_descent_and_fixed_update_budget(self):
        rng=torch.Generator().manual_seed(42)
        g=torch.randn((1,3,16,12,12),generator=rng)
        g[:,:,0]*=100
        g[0,1,0,5,5]=10000
        x=torch.randn(g.shape,generator=rng)
        for mode in ['clip3','channelcap10']:
            d,r=precondition(g,mode)
            self.assertTrue(torch.equal(g.sign(),d.sign()))
            self.assertGreater(r['clean_space_gradient_dot_direction'],0)
            y,_=state_update(x,d,.01)
            self.assertAlmostEqual(float(rms(y-x)/rms(x)),.01,places=7)
            self.assertLess(r['transformed']['channel_energy_fractions'][0],r['raw']['channel_energy_fractions'][0])
            if mode=='channelcap10':
                self.assertGreaterEqual(min(r['channel_gains']),.099999)
                self.assertLessEqual(max(r['channel_gains']),1.)

    def test_zero_gradient_stays_zero_and_finite(self):
        g=torch.zeros(1,3,16,4,4)
        for mode in ['clip3','channelcap10']:
            d,r=precondition(g,mode)
            self.assertTrue(torch.equal(g,d));self.assertTrue(r['transformed']['zero'])
            y,_=state_update(torch.ones_like(g),d,.01)
            self.assertTrue(torch.equal(y,torch.ones_like(g)))


if __name__=='__main__':unittest.main()
