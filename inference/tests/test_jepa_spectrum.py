import sys
import unittest
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from study_jepa_spectrum import null_complement,spectrum

class SpectrumTests(unittest.TestCase):
    def test_svd_matches_gram_after_rotated_null_removal(self):
        rng=torch.Generator().manual_seed(44)
        q,_=torch.linalg.qr(torch.randn(8,8,dtype=torch.float64,generator=rng))
        right,_=torch.linalg.qr(torch.randn(20,7,dtype=torch.float64,generator=rng))
        singular=torch.tensor([.03,.1,.2,1.,3.,10.,100.],dtype=torch.float64)
        j=q[:,1:]@torch.diag(singular)@right.T
        result=spectrum(j@j.T,q[:,0])
        np.testing.assert_allclose(result['singular_values'],singular.numpy(),rtol=1e-8)
        self.assertAlmostEqual(result['score_nonnull'],float(singular.log().sum()),places=8)
        self.assertAlmostEqual(result['energy_density'],-result['score_nonnull'])
        self.assertLess(result['gram_null_residual'],1e-14)

    def test_trace_does_not_order_log_volume(self):
        a=torch.diag(torch.tensor([0.,100.,.01],dtype=torch.float64))
        b=torch.diag(torch.tensor([0.,4.,4.],dtype=torch.float64))
        n=torch.tensor([1.,0.,0.],dtype=torch.float64)
        sa,sb=spectrum(a,n),spectrum(b,n)
        self.assertGreater(sa['trace_mean'],sb['trace_mean'])
        self.assertLess(sa['score_nonnull'],sb['score_nonnull'])

    def test_floor_is_not_ridge_and_rank_constant_is_explicit(self):
        g=torch.diag(torch.tensor([0.,.01,4.],dtype=torch.float64));n=torch.tensor([1.,0.,0.])
        r=spectrum(g,n,eps=.5)
        self.assertAlmostEqual(r['score_nonnull'],0.,places=12)
        self.assertEqual(r['clipped_nonnull_count'],1)
        self.assertAlmostEqual(r['score_with_structural_zero_floor'],np.log(.5))
        self.assertNotAlmostEqual(r['score_nonnull'],.5*np.log((.01+.25)*(4+.25)))

    def test_unresolved_nonnull_tail_rejected(self):
        with self.assertRaises(FloatingPointError):
            spectrum(torch.diag(torch.tensor([0.,0.,1.])),torch.tensor([1.,0.,0.]))

if __name__=='__main__':unittest.main()
