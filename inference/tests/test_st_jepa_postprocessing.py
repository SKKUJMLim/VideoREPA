from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'inference/scripts'))
from run_st_jepa_exploration import score_record, score_final, read


class PostprocessingTests(unittest.TestCase):
    def test_metadata_preserves_existing_seed(self):
        score = dict(probe_seed=20261203, energy=2.0, k=8)
        self.assertEqual(score_record('baseline', 20261203, score), dict(method='baseline', **score))
        with self.assertRaises(AssertionError):
            score_record('baseline', 20261204, score)

    def test_final_score_serializes_all_methods_and_both_seeds(self):
        class Tensor:
            def permute(self, *args): return self
            def __getitem__(self, item): return self
            def to(self, *args): return self
            def __truediv__(self, value): return self
            def __sub__(self, value): return self
        class Scorer:
            def __init__(self, encoder, seed): self.seed = seed
            def score(self, x): return dict(probe_seed=self.seed, energy=2.0)
        with tempfile.TemporaryDirectory() as tmp, \
             patch('torch.from_numpy', return_value=Tensor()), \
             patch('st_jepa_score.preprocess', side_effect=lambda x: x), \
             patch('st_jepa_score.STScorer', Scorer):
            folder = Path(tmp)
            score_final(folder, 'variant', [np.zeros(1)] * 3, None)
            records = read(folder / 'final_energy.json')
            self.assertEqual(len(records), 6)
            self.assertEqual({(r['method'], r['probe_seed']) for r in records},
                             {(m, s) for m in ['baseline', 'fixed_1pct_5', 'variant']
                              for s in [20261203, 20261204]})


if __name__ == '__main__':
    unittest.main()
