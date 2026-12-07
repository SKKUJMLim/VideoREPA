import sys
from pathlib import Path
import tempfile
import unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from jepa_spectral_guidance import tensor_sha
from signed_residual_control import SignedResidualControl
import test_clean_jepa_guidance as fixtures


class SignedControlTests(unittest.TestCase):
    def test_both_signs_preserve_native_dpm_without_energy_or_decoding(self):
        helper=fixtures.CleanGuidanceTests()
        for sign in [-1,1]:
            with self.subTest(sign=sign),tempfile.TemporaryDirectory() as folder:
                guide,pipe=helper.make(folder,dynamic=True)
                guide.__class__=SignedResidualControl;guide.fixed_sign=sign;guide.audit_only=True
                def forbidden(*args):raise AssertionError('Control must not score energy or decode')
                guide.scorer=forbidden;pipe.decode_latents=forbidden
                helper.simulate(guide,pipe)
                updates=[r for r in guide.records if r['kind']=='control_update']
                checks=[r for r in guide.records if r['kind']=='next_prediction_verification']
                self.assertEqual(len(updates),2);self.assertEqual(len(checks),2)
                self.assertTrue(all(r['exact_clean_prediction_match'] for r in checks))
                self.assertTrue(all(r['fixed_sign']==sign and r['energy_evaluations']==0 for r in updates))
                self.assertTrue(all(.02<r['relative_update_rms']<.04 for r in updates))
                self.assertEqual(len(pipe.transformer.calls),10) #8main+2verification forwards

    def test_matches_original_candidate_arithmetic_when_same_sign_is_selected(self):
        helper=fixtures.CleanGuidanceTests()
        for sign in [-1,1]:
            with self.subTest(sign=sign),tempfile.TemporaryDirectory() as a,tempfile.TemporaryDirectory() as b:
                energy,pipe_a=helper.make(a,dynamic=True)
                control,pipe_b=helper.make(b,dynamic=True)
                control.__class__=SignedResidualControl;control.fixed_sign=sign;control.audit_only=True
                def evaluate(z,step,prompt,label):
                    clean=energy._estimate_clean(z,step,prompt)
                    value=0. if label==f'sign_{sign:+d}' else 10.
                    return dict(energy=value,score=-value,clean_prediction_sha256=tensor_sha(clean),
                        energy_call=0,energy_seconds=0.,evaluation_seconds=0.)
                energy._evaluate_clean=evaluate
                actual_a=helper.simulate(energy,pipe_a)
                actual_b=helper.simulate(control,pipe_b)
                self.assertTrue(torch.equal(actual_a,actual_b))


if __name__=='__main__':unittest.main()
