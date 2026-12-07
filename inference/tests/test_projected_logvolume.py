import sys
from pathlib import Path
import unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_projected_logvolume import projection_basis, projected_energy


class ProjectedLogVolumeTests(unittest.TestCase):
    def test_fixed_basis_avoids_known_null_and_has_orthonormal_columns(self):
        normal=torch.arange(1,9,dtype=torch.float64)
        w=projection_basis(normal,4,42)
        self.assertTrue(torch.equal(w,projection_basis(normal,4,42)))
        torch.testing.assert_close(w.T@w,torch.eye(4),atol=1e-6,rtol=1e-6)
        self.assertLess(float((w.double().T@(normal/normal.norm())).norm()),1e-7)
        with self.assertRaises(ValueError):projection_basis(normal,8,42)

    def test_projected_gram_matches_direct_autograd_of_projected_features(self):
        rng=torch.Generator().manual_seed(7)
        a=torch.randn(8,7,generator=rng,dtype=torch.float64)
        gamma=torch.linspace(.5,1.5,8,dtype=torch.float64)
        x=torch.randn(7,generator=rng,dtype=torch.float64)
        def f(v):
            return torch.nn.functional.layer_norm(a@v,(8,),eps=1e-5)*gamma
        w=projection_basis(1/gamma,4,42).double()
        j=torch.autograd.functional.jacobian(f,x)
        projected=torch.autograd.functional.jacobian(lambda v:w.T@f(v),x)
        torch.testing.assert_close(w.T@(j@j.T)@w,projected@projected.T,atol=1e-11,rtol=1e-11)
        result=projected_energy(j@j.T,w)
        expected=-.5*torch.linalg.slogdet(projected@projected.T).logabsdet
        self.assertAlmostEqual(result['energy'],float(expected),places=10)
        self.assertEqual(result['dimension'],4)

    def test_unresolved_spectrum_fails_instead_of_being_hidden(self):
        with self.assertRaises(FloatingPointError):
            projected_energy(torch.zeros(8,8),projection_basis(torch.ones(8),4,42))


if __name__=='__main__':unittest.main()
