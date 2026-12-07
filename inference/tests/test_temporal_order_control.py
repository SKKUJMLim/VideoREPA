import sys
import unittest
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from temporal_order_control import ORDERS, reorder


class TemporalOrderTests(unittest.TestCase):
    def test_preserves_every_frame_and_inverse(self):
        x = torch.arange(96, dtype=torch.float64).reshape(1, 3, 16, 1, 2)
        for name, order in ORDERS.items():
            y = reorder(x, name)
            self.assertEqual(sorted(order), list(range(16)))
            self.assertTrue(torch.equal(y.index_select(2, torch.argsort(torch.tensor(order))), x))
            self.assertEqual(float(y.square().sum()), float(x.square().sum()))

    def test_input_permutation_chain_rule_preserves_nonnull_spectrum(self):
        # Derivative through an orthogonal permutation has the same singular
        # values as differentiating at the permuted point in independent axes.
        x = torch.linspace(-.4, .7, 16, dtype=torch.float64).reshape(1, 1, 16, 1, 1)
        def feature(z):
            z = z.flatten()
            return torch.stack((z[0].exp()+z[2]*z[5], z[-1].exp()+z[7]*z[9]))
        for name in ORDERS:
            at_point = torch.autograd.functional.jacobian(feature, reorder(x, name)).reshape(2, -1)
            through = torch.autograd.functional.jacobian(lambda z: feature(reorder(z, name)), x).reshape(2, -1)
            torch.testing.assert_close(torch.linalg.svdvals(at_point), torch.linalg.svdvals(through))
        original = torch.autograd.functional.jacobian(feature, x).reshape(2, -1)
        reverse = torch.autograd.functional.jacobian(feature, reorder(x, 'reverse')).reshape(2, -1)
        self.assertFalse(torch.allclose(torch.linalg.svdvals(original), torch.linalg.svdvals(reverse)))

    def test_rejects_invalid_input(self):
        for x in [torch.zeros(1, 3, 15, 2, 2), torch.zeros(1, 3, 16, 2, 2, dtype=torch.int64),
                  torch.full((1, 3, 16, 2, 2), float('nan'))]:
            with self.assertRaises(ValueError): reorder(x, 'original')


if __name__ == '__main__': unittest.main()
