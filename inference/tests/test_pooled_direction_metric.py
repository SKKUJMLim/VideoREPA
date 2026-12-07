"""Analytic chain-rule checks, not native encoder/PC validation."""
from pathlib import Path
import sys
import unittest
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pooled_direction_metric import complement, direction_energy, direction_gram


class DirectionMetricTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(20261127)
        self.q = complement(torch.ones(8, dtype=torch.float64))
        self.a = self.q @ torch.randn(7,12,dtype=torch.float64)
        self.gamma = torch.linspace(.6,1.8,8,dtype=torch.float64)
        self.beta = torch.linspace(-.2,.3,8,dtype=torch.float64)
        self.x = torch.randn(12,dtype=torch.float64)

    def test_matches_direct_autograd_nonnull_singular_values(self):
        def encoder(x): return self.gamma*(self.a@x)+self.beta
        def phi(x):
            z=(encoder(x)-self.beta)/self.gamma
            z=z-z.mean()
            return z/z.norm()
        j=torch.autograd.functional.jacobian(encoder,self.x)
        direct=torch.autograd.functional.jacobian(phi,self.x)
        g,meta=direction_gram(j@j.T,encoder(self.x),self.gamma,self.beta)
        expected=torch.linalg.svdvals(direct)[:6].square().sort().values
        torch.testing.assert_close(torch.linalg.eigvalsh(g),expected,rtol=1e-10,atol=1e-12)
        self.assertEqual(meta['dimension'],6)
        score=direction_energy(j@j.T,encoder(self.x),self.gamma,self.beta)
        self.assertAlmostEqual(score['energy'],float(-.5*expected.log().sum()),places=10)

    def test_common_feature_scaling_leaves_direction_energy_unchanged(self):
        j=self.gamma[:,None]*self.a; y=self.gamma*(self.a@self.x)+self.beta
        first=direction_energy(j@j.T,y,self.gamma,self.beta)
        second=direction_energy(9*j@j.T,3*(y-self.beta)+self.beta,self.gamma,self.beta)
        self.assertAlmostEqual(first['energy'],second['energy'],places=10)

    def test_radial_derivative_is_removed(self):
        z=self.a@self.x; y=self.gamma*z+self.beta
        radial=self.gamma*z
        g, _=direction_gram(radial[:,None]@radial[None,:],y,self.gamma,self.beta)
        self.assertLess(float(g.abs().max()),1e-14)
        with self.assertRaises(FloatingPointError):
            direction_energy(radial[:,None]@radial[None,:],y,self.gamma,self.beta)

    def test_invalid_inputs_do_not_produce_a_score(self):
        g=self.a@self.a.T
        with self.assertRaises(ValueError):
            direction_energy(g,self.beta,self.gamma,self.beta)
        with self.assertRaises(ValueError):
            direction_energy(g,self.a@self.x,torch.zeros(8),self.beta)
        with self.assertRaises(FloatingPointError):
            direction_energy(-g,self.a@self.x,self.gamma,self.beta)


if __name__=='__main__': unittest.main()
