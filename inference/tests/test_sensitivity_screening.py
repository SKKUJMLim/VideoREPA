"""Analytic checks of distinct Jacobian reductions used by the screening."""
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from screen_sensitivity import reduce_response


class EnergyReductionTests(unittest.TestCase):
    def test_opposite_temporal_responses_cancel_only_in_global_pool(self):
        response = torch.tensor([1., -1.]).reshape(1, 2, 1, 1)
        result = reduce_response(response, torch.ones(2))
        self.assertEqual(result["global_pooled"], 0)
        self.assertEqual(result["temporal_mean"], 1)
        self.assertEqual(result["event_weighted"], 1)
        self.assertEqual(result["token_mean"], 1)

    def test_event_weights_are_normalized_and_do_not_change_global_energy(self):
        response = torch.tensor([1., 3.]).reshape(1, 2, 1, 1)
        first = reduce_response(response, torch.tensor([2., 0.]))
        last = reduce_response(response, torch.tensor([0., 7.]))
        self.assertEqual(first["event_weighted"], 1)
        self.assertEqual(last["event_weighted"], 9)
        self.assertEqual(first["global_pooled"], last["global_pooled"])
        self.assertEqual(first["temporal_mean"], 5)

    def test_no_event_is_missing_not_zero_physical_energy(self):
        response = torch.ones(1, 2, 4, 3)
        result = reduce_response(response, torch.zeros(2))
        self.assertIsNone(result["event_weighted"])
        self.assertEqual(result["global_pooled"], 1)


if __name__ == "__main__":
    unittest.main()
