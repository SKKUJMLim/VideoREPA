import sys
from pathlib import Path
import unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from perturbation_sensitivity import fixed_probes, evaluate_probe, directional_energy


class PerturbationTests(unittest.TestCase):
    def test_linear_model_matches_directional_jacobian_and_trace(self):
        a=torch.tensor([[1.,2.,3.],[-1.,0.,2.]],dtype=torch.float64)
        x=torch.tensor([.3,.4,-.2],dtype=torch.float64)
        feature=lambda t:a@t
        energies=[]
        for r in torch.eye(3,dtype=torch.float64):
            for eps in [.005,.01,.02]:
                score=evaluate_probe(feature,x,feature(x),r,eps)['energy']
                self.assertAlmostEqual(score,float((a@r).square().sum()),places=10)
            energies.append(score)
        self.assertAlmostEqual(sum(energies)/3,float(a.square().sum())/3,places=10)

    def test_separate_probe_rng_and_pairing(self):
        torch.manual_seed(42);before=torch.get_rng_state().clone()
        a=fixed_probes((1,3,4,8,8),20261127,4,'cpu')
        b=fixed_probes((1,3,4,8,8),20261127,4,'cpu')
        self.assertTrue(torch.equal(before,torch.get_rng_state()))
        for x,y in zip(a,b):
            self.assertTrue(torch.equal(x,y))
            self.assertAlmostEqual(float(x.square().mean()),1.,places=6)

    def test_no_model_gradient_and_actual_displacement_denominator(self):
        layer=torch.nn.Linear(3,2).requires_grad_(False)
        x=torch.tensor([100.,-.2,.8],requires_grad=True)
        r=torch.tensor([1.,-1.,1.])
        value=evaluate_probe(layer,x,layer(x).detach(),r,.005)
        displacement=(x.detach()+.005*r)-x.detach()
        expected=directional_energy(layer(x).detach(),layer(x.detach()+.005*r).detach(),displacement)
        self.assertEqual(value['energy'],expected)
        self.assertIsNone(x.grad)
        self.assertTrue(all(p.grad is None for p in layer.parameters()))

    def test_zero_displacement_rejected(self):
        with self.assertRaises(ValueError):
            directional_energy(torch.ones(2),torch.ones(2),torch.zeros(3))


if __name__=='__main__': unittest.main()
