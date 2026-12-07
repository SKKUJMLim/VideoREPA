import hashlib
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import clean_jepa_guidance
from projected_jepa_guidance import (load_basis, projected_jacobian,
    select_projected_descent, ProjectedCleanJEPAGuidance)
from scripts.audit_projected_logvolume import projection_basis


class ProjectedGuidanceTests(unittest.TestCase):
    def test_artifact_validation_rejects_tampering_and_wrong_encoder(self):
        normal = torch.arange(1, 9).double()
        w = projection_basis(normal, 4, 42)
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)/'basis.npy'; np.save(p, w.numpy())
            sha = hashlib.sha256(p.read_bytes()).hexdigest()
            torch.testing.assert_close(load_basis(p, sha, 3, normal), w[:, :3])
            with self.assertRaises(ValueError): load_basis(p, 'bad', 3, normal)
            with self.assertRaises(ValueError): load_basis(p, sha, 3, torch.ones(8))
            with self.assertRaises(ValueError): load_basis(p, sha, 5, normal)

    def test_actual_projected_vjp_matches_full_gram_and_preserves_rng(self):
        gen = torch.Generator().manual_seed(99)
        a = torch.randn(8, 7, generator=gen)
        gamma = torch.linspace(.5, 1.5, 8)
        def encoder(x):
            y = torch.nn.functional.layer_norm(a@x, (8,))*gamma
            return y.reshape(1, 1, 1, 8)
        x = torch.randn(7, generator=gen).requires_grad_(True)
        w = projection_basis(1/gamma.double(), 4, 42)
        state = torch.get_rng_state().clone()
        jac, error = projected_jacobian(encoder, x, w)
        full = torch.autograd.functional.jacobian(lambda z: encoder(z).flatten(), x)
        torch.testing.assert_close(torch.from_numpy(jac), w.T@full, atol=2e-6, rtol=2e-5)
        self.assertLess(error, 1e-5)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_dimension_scaled_acceptance_and_nonfinite_failures(self):
        for offset in [0., 1000., -1000.]:
            candidates = [dict(energy=offset-.06), dict(energy=offset-.07)]
            self.assertEqual(select_projected_descent(offset, candidates, .001, 64), candidates[1])
            self.assertIsNone(select_projected_descent(offset, candidates, .001, 128))
        with self.assertRaises(FloatingPointError): select_projected_descent(float('nan'), [], .001, 64)

    def test_native_dpm_and_selector_restoration(self):
        from test_clean_jepa_guidance import CleanGuidanceTests
        helper = CleanGuidanceTests()
        original = clean_jepa_guidance.select_descent
        with tempfile.TemporaryDirectory() as folder:
            guide, pipe = helper.make(folder, dynamic=True)
            guide.__class__ = ProjectedCleanJEPAGuidance
            guide.rank = 64; guide.minimum = 1e-7
            # Retain the synthetic scorer used by the native DPM fixture.
            scorer = guide.scorer
            class Wrapped:
                basis_sha256 = 'fixture'
                def __call__(self, *args): return scorer(*args)
            guide.scorer = Wrapped()
            helper.simulate(guide, pipe)
            checks = [r for r in guide.records if r['kind']=='next_prediction_verification']
            self.assertEqual(len(checks), 2)
            self.assertTrue(all(r['exact_clean_prediction_match'] for r in checks))
            self.assertIs(clean_jepa_guidance.select_descent, original)
            with patch.object(clean_jepa_guidance.CleanJEPAGuidance, '__call__', side_effect=RuntimeError('fixture')):
                with self.assertRaises(RuntimeError): guide(None, 0, None, {})
            self.assertIs(clean_jepa_guidance.select_descent, original)


if __name__ == '__main__': unittest.main()
