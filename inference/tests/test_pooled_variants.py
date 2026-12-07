import sys
import unittest
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from study_pooled_variants import energies,probe_family,familywise_p


class VariantTests(unittest.TestCase):
    def test_unit_normalization_jvp_matches_autograd(self):
        g=torch.tensor([[2.,-1.,3.]],dtype=torch.float64)
        j=torch.tensor([[.1,.3,-.2]],dtype=torch.float64)
        _,actual=torch.func.jvp(lambda z:z/z.norm(dim=-1,keepdim=True),(g,),(j,))
        self.assertAlmostEqual(energies(g,j)['unit'],float(actual.square().mean()),places=12)
        self.assertLess(energies(g,g)['unit'],1e-28)
        self.assertGreater(energies(g,g)['relative'],.99)

    def test_probe_norm_and_static_time_coherence(self):
        torch.manual_seed(9);x=torch.randn(1,3,8,32,32)
        for name in ['white','spatial_smooth','spacetime_smooth','static_smooth']:
            r=probe_family(x,name)
            self.assertAlmostEqual(float(r.square().mean()),1.,places=5)
            if name=='static_smooth': torch.testing.assert_close(r[:,:,1:],r[:,:,:-1])

    def test_familywise_exact_single_method(self):
        self.assertAlmostEqual(familywise_p([[1,2,3,4]],[4,3,2,1])[0],2/24)
        p=familywise_p([[1,2,3,4],[1,3,2,4]],[4,3,2,1])
        self.assertGreaterEqual(p[0],2/24)
        self.assertTrue(np.isfinite(p).all())


if __name__=='__main__': unittest.main()
