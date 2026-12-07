"""Numerical and decision invariants for prospective surrogate diagnostics."""
import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_spectral_regularization import log_volume, choose, rank_band_change


class SpectralRegularizationTests(unittest.TestCase):
    def test_exact_limit_and_regularized_logdet_agree(self):
        s=np.array([.1,.5,2.,10.])
        self.assertAlmostEqual(log_volume(s), np.log(s).sum())
        self.assertAlmostEqual(log_volume(s,1e-14),log_volume(s),places=10)
        g=np.diag(s*s)
        for lam in [.01,.3,10.]:
            self.assertAlmostEqual(log_volume(s,lam),.5*np.linalg.slogdet(g+lam*np.eye(4))[1])
    def test_regularization_attenuates_relative_gain_more_in_small_mode(self):
        base=np.array([.1,10.]);small=base.copy();small[0]*=1.01;large=base.copy();large[1]*=1.01
        self.assertAlmostEqual(log_volume(small)-log_volume(base),log_volume(large)-log_volume(base))
        self.assertLess(log_volume(small,1)-log_volume(base,1),log_volume(large,1)-log_volume(base,1))
    def test_acceptance_is_offset_invariant_and_strict(self):
        scores={'nominal':10.,'sign_+1':10.1,'sign_-1':10.2}
        self.assertEqual(choose(scores,.15),'sign_-1')
        self.assertEqual(choose({k:v-1000 for k,v in scores.items()},.15),'sign_-1')
        self.assertEqual(choose({'nominal':1.,'sign_+1':2.},1.),'nominal')
        with self.assertRaises(ValueError):choose({'nominal':float('nan')},.01)
    def test_rank_bands_reconstruct_total_gain(self):
        s=np.geomspace(.1,10,100);changed=s*1.01
        r=rank_band_change(s,changed)
        self.assertAlmostEqual(r['score_gain'],log_volume(changed)-log_volume(s))
        self.assertAlmostEqual(r['lower20_absolute_change_share'],.2)
        for invalid in [[0,1],[-1,1],[float('nan')],[]]:
            with self.assertRaises(ValueError):log_volume(invalid)


if __name__=='__main__':unittest.main()
