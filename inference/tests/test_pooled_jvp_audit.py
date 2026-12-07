import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_pooled_jvp import pooled_fd, vector_metrics


class PooledDerivativeTests(unittest.TestCase):
    def test_central_difference_and_jvp_match_cubic_analytic_derivative(self):
        x = torch.tensor([[[[.3, -.5], [.7, .2]]]], dtype=torch.float64)
        r = torch.tensor([[[[.2, .4], [-.3, .5]]]], dtype=torch.float64)
        f = lambda z: z**3
        with torch.no_grad():
            base, tangent = torch.func.jvp(f, (x,), (r,))
        exact = (3*x.square()*r).mean((1, 2))
        torch.testing.assert_close(tangent.mean((1, 2)), exact)
        errors = []
        for eps in (.02, .01):
            fw, central = pooled_fd(base, f(x+eps*r), f(x-eps*r), eps)
            torch.testing.assert_close(central, exact+eps**2*r.pow(3).mean((1, 2)))
            errors.append(vector_metrics(central, exact)['relative_l2_error'])
            self.assertLess(errors[-1], vector_metrics(fw, exact)['relative_l2_error'])
        self.assertAlmostEqual(errors[0]/errors[1], 4., places=6)

    def test_opposing_token_derivatives_cancel_before_energy(self):
        zero = torch.zeros((1, 1, 2, 1), dtype=torch.float64)
        delta = torch.tensor([[[[1.], [-1.]]]], dtype=torch.float64)
        fw, central = pooled_fd(zero, delta, -delta, 1.)
        self.assertEqual(float(fw.square().mean()), 0.)
        self.assertEqual(float(central.square().mean()), 0.)
        self.assertEqual(float(delta.square().mean()), 1.)


if __name__ == '__main__':
    unittest.main()
