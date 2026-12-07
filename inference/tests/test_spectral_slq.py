import sys,unittest
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_spectral_slq import lanczos_quadrature

class SlqTests(unittest.TestCase):
    def test_complete_krylov_matches_direct_log_quadratic_form(self):
        rng=torch.Generator().manual_seed(1)
        q,_=torch.linalg.qr(torch.randn(12,12,dtype=torch.float64,generator=rng))
        lam=torch.logspace(-3,3,12,dtype=torch.float64)
        a=q@torch.diag(lam)@q.T
        v=torch.randn(12,4,dtype=torch.float64,generator=rng);v/=v.norm(dim=0)
        expected=((q.T@v).square()*lam.log()[:,None]).sum(dim=0)
        result=lanczos_quadrature(a,v,[4,8,12])
        torch.testing.assert_close(result[12],expected,rtol=1e-7,atol=1e-8)
        self.assertGreater(float((result[4]-expected).abs().mean()),float((result[12]-expected).abs().mean()))

    def test_identity_basis_trace_is_exact(self):
        rng=torch.Generator().manual_seed(2)
        q,_=torch.linalg.qr(torch.randn(6,6,dtype=torch.float64,generator=rng))
        lam=torch.tensor([.1,.2,.5,2.,3.,5.],dtype=torch.float64)
        a=q@torch.diag(lam)@q.T
        value=lanczos_quadrature(a,torch.eye(6,dtype=torch.float64),[6])[6].sum()
        torch.testing.assert_close(value,lam.log().sum())

if __name__=='__main__':unittest.main()
