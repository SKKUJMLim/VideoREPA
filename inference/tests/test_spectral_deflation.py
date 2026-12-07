import sys,unittest
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_spectral_deflation import deflate
class DeflationTests(unittest.TestCase):
    def test_correction_preserves_log_volume(self):
        rng=torch.Generator().manual_seed(8)
        q,_=torch.linalg.qr(torch.randn(12,12,dtype=torch.float64,generator=rng))
        lam=torch.logspace(-2,4,12,dtype=torch.float64);a=q@torch.diag(lam)@q.T
        changed,correction=deflate(a,lam,q,3)
        vals=torch.linalg.eigvalsh(changed)
        self.assertAlmostEqual(.5*float(vals.log().sum())+correction,.5*float(lam.log().sum()),places=8)
        self.assertLess(float(vals[-1]/vals[0]),float(lam[-1]/lam[0]))
if __name__=='__main__':unittest.main()
