import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from analyze_pc_energy import correlation


class CorrelationTests(unittest.TestCase):
    def test_inverse_ranks_exact_permutation(self):
        result=correlation([1.,2.,4.,8.],[.9,.7,.4,.1])
        self.assertAlmostEqual(result['spearman'],-1.)
        self.assertAlmostEqual(result['exact_two_sided_permutation_p'],2/24)
        self.assertEqual(result['permutations'],24)
        self.assertTrue(all(abs(v+1)<1e-10 for v in result['leave_one_out_spearman']))

    def test_constant_pc_is_undefined_not_zero(self):
        result=correlation([1.,2.,3.,4.],[.5,.5,.5,.5])
        self.assertIsNone(result['spearman'])


if __name__=='__main__': unittest.main()
