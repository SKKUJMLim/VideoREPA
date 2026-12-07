"""Check surrogate provenance and reuse of the audited native sampler callback."""
import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import clean_jepa_guidance
from regularized_jepa_guidance import (DIMENSION, RegularizedCleanJEPAGuidance,
    FullRegularizedSpectrum, select_mean_log_descent, regularized_record)
from scripts.audit_spectral_regularization import log_volume


class RegularizedGuidanceTests(unittest.TestCase):
    def test_raw_spectrum_preserved_and_lambda0_is_exact(self):
        s=np.geomspace(.1,100,DIMENSION).tolist();score=log_volume(s)
        raw=dict(effective_dimension=DIMENSION,singular_values=s,score_nonnull=score,energy_density=-score,
            floor_sensitivity={'1e-6':score},score_with_structural_zero_floor=score+np.log(1e-6))
        for lam in [0.,8.20617960568988]:
            r=regularized_record(raw,lam)
            self.assertEqual(r['singular_values'],s)
            self.assertEqual(r['exact_score_nonnull'],score)
            self.assertEqual(r['energy_density'],-log_volume(s,lam))
            self.assertIn('exact_floor_sensitivity',r)
            self.assertNotIn('floor_sensitivity',r)
        self.assertIn('floor_sensitivity',raw)
        with self.assertRaises(ValueError):regularized_record(dict(raw,effective_dimension=1000),1.)

    def test_absolute_mean_log_gain_uses_dimension_not_energy_magnitude(self):
        for offset in [0.,1000.,-1000.]:
            candidates=[dict(sign=1,energy=offset-1.),dict(sign=-1,energy=offset-1.1)]
            self.assertEqual(select_mean_log_descent(offset,candidates,.001)['sign'],-1)
            self.assertIsNone(select_mean_log_descent(offset,candidates,.002))

    def test_scorer_preserves_separate_exact_and_objective_records(self):
        import json
        class ExactFixture:
            def __init__(self, encoder, folder):
                self.folder=Path(folder);self.folder.mkdir(exist_ok=True)
            def __call__(self, video, metadata):
                s=np.geomspace(.1,10,DIMENSION).tolist();score=log_volume(s)
                raw=dict(**metadata,call=0,effective_dimension=DIMENSION,singular_values=s,
                    score_nonnull=score,energy_density=-score,seconds=1.)
                (self.folder/'energy_0000.json').write_text(json.dumps(raw))
                return raw
        with tempfile.TemporaryDirectory() as folder, patch('regularized_jepa_guidance.FullPooledSpectrum',ExactFixture):
            scorer=FullRegularizedSpectrum(None,Path(folder)/'spectral_energy',8.)
            result=scorer(None,{'candidate':'nominal','step_index':25})
            exact=json.loads(Path(result['exact_record']).read_text())
            saved=json.loads((Path(folder)/'spectral_energy/energy_0000.json').read_text())
            self.assertEqual(exact['energy_density'],result['exact_energy_density'])
            self.assertEqual(saved,result)
            self.assertNotEqual(saved['energy_density'],exact['energy_density'])

    def test_scoped_selector_restored_after_success_and_failure(self):
        instance=object.__new__(RegularizedCleanJEPAGuidance)
        original=clean_jepa_guidance.select_descent
        def fake(*args):
            self.assertIs(clean_jepa_guidance.select_descent,select_mean_log_descent)
            return {'latents':'unchanged'}
        with patch.object(clean_jepa_guidance.CleanJEPAGuidance,'__call__',fake):
            self.assertEqual(instance(None,0,None,{}),{'latents':'unchanged'})
        self.assertIs(clean_jepa_guidance.select_descent,original)
        with patch.object(clean_jepa_guidance.CleanJEPAGuidance,'__call__',side_effect=RuntimeError('fixture')):
            with self.assertRaises(RuntimeError):instance(None,0,None,{})
        self.assertIs(clean_jepa_guidance.select_descent,original)

    def test_tiny_native_dpm_simulation_preserves_predictions_and_rng(self):
        from test_clean_jepa_guidance import CleanGuidanceTests
        helper=CleanGuidanceTests()
        with tempfile.TemporaryDirectory() as folder:
            guide,pipe=helper.make(folder,dynamic=True)
            # Same audited callback and synthetic scorer; change only the subclass
            # selector and record metadata to exercise actual DPM continuation.
            guide.__class__=RegularizedCleanJEPAGuidance
            guide.regularizer=0.;guide.minimum=1e-7
            helper.simulate(guide,pipe)
            checks=[r for r in guide.records if r['kind']=='next_prediction_verification']
            self.assertEqual(len(checks),2)
            self.assertTrue(all(r['exact_clean_prediction_match'] for r in checks))
            self.assertTrue(all(r['minimum_mean_log_gain']==1e-7 for r in guide.records))


if __name__=='__main__':unittest.main()
