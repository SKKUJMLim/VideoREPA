"""Projection/chain-rule checks only; synthetic data do not establish physics."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from temporal_contrast_metric import temporal_contrast_grams


class TemporalContrastTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(20261127)
        self.shape = (2, 4, 3, 5)
        self.jac = self.rng.standard_normal((5, np.prod(self.shape)))

    def test_explicit_input_projection_and_total_decomposition(self):
        result = temporal_contrast_grams(self.jac, self.shape, spatial_block=4)
        projector = np.eye(4) - np.ones((4, 4)) / 4
        j = self.jac.reshape(5, 2, 4, 15)
        explicit = np.einsum('kcts,tu->kcus', j, projector).reshape(5, -1)
        np.testing.assert_allclose(result['contrast'], explicit @ explicit.T, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(result['total'], self.jac @ self.jac.T, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(result['total'], result['static'] + result['contrast'], rtol=1e-13, atol=1e-13)
        self.assertGreater(np.linalg.eigvalsh(result['contrast']).min(), 0)

    def test_orthonormal_temporal_coordinates_give_same_gram(self):
        # Explicit orthonormal basis for the three-dimensional zero-mean space.
        q = np.array([[1,-1,0,0], [1,1,-2,0], [1,1,1,-3]], dtype=float).T
        q /= np.linalg.norm(q, axis=0)
        np.testing.assert_allclose(q.T @ q, np.eye(3), atol=1e-15)
        mapped = np.einsum('kcts,tu->kcus', self.jac.reshape(5,2,4,15), q).reshape(5,-1)
        result = temporal_contrast_grams(self.jac, self.shape)
        np.testing.assert_allclose(result['normalized_contrast'], (4/3) * mapped @ mapped.T,
                                   rtol=1e-13, atol=1e-13)
        self.assertEqual(result['removed_input_dimensions'], 30)
        self.assertEqual(result['retained_input_dimensions'], 90)

    def test_constant_time_sensitivity_removed_without_cancelling_grams(self):
        constant = self.rng.standard_normal((5,2,1,15))
        shifted = (self.jac.reshape(5,2,4,15) + constant).reshape(5,-1)
        original = temporal_contrast_grams(self.jac, self.shape)
        changed = temporal_contrast_grams(shifted, self.shape)
        np.testing.assert_allclose(changed['contrast'], original['contrast'], rtol=1e-13, atol=1e-13)
        self.assertFalse(np.allclose(changed['total'], original['total']))
        pure = np.broadcast_to(constant, (5,2,4,15)).copy().reshape(5,-1)
        result = temporal_contrast_grams(pure, self.shape)
        np.testing.assert_array_equal(result['contrast'], np.zeros((5,5)))

    def test_rejects_incompatible_shape_or_nonfinite_input(self):
        for shape in [(2,1,3,5), (2,4,3,4)]:
            with self.assertRaises(ValueError): temporal_contrast_grams(self.jac, shape)
        invalid = self.jac.copy(); invalid[0,0] = np.nan
        with self.assertRaises(ValueError): temporal_contrast_grams(invalid, self.shape)


if __name__ == '__main__': unittest.main()
