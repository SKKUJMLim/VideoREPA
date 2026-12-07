"""Check shortcut controls and the scientific reduction, independently of V-JEPA."""
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from diagnose_5b_pooled import pooled_energy, variants


class PooledDiagnosticTests(unittest.TestCase):
    def test_temporal_responses_cancel_before_square(self):
        response = torch.tensor([2., -2.]).reshape(1, 2, 1, 1)
        self.assertEqual(float(pooled_energy(response)), 0.)
        self.assertEqual(float(pooled_energy(torch.ones(1, 2, 3, 4)*3)), 9.)

    def test_controls_remove_motion_or_spatial_detail_without_mixing_time(self):
        x = torch.zeros(1, 3, 4, 32, 32)
        for t in range(4):
            x[:, :, t] = float(t)
        controls = variants(x)
        self.assertTrue(torch.equal(controls["original"], x))
        self.assertEqual(float(controls["freeze_first"].abs().max()), 0.)
        self.assertTrue(torch.allclose(controls["blur_sigma3"], x, atol=1e-5))
        impulse = torch.zeros_like(x)
        impulse[:, :, 2, 16, 16] = 1.
        blurred = variants(impulse)["blur_sigma3"]
        self.assertGreater(float(blurred[:, :, 2].sum()), 0.)
        self.assertLess(float(blurred.max()), 1.)
        self.assertEqual(float(blurred[:, :, [0, 1, 3]].abs().max()), 0.)


if __name__ == "__main__":
    unittest.main()
