"""Prevent premature held-out access, configuration drift and unselected runs."""
import fcntl
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import run_energy_validation_gpu3 as validation


class ValidationTests(unittest.TestCase):
    def test_incomplete_or_live_development_blocks_before_selection_or_output(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            validation.save(root / 'status.json', dict(state='running', completed_videos=12, completed_scenes=2))
            with self.assertRaisesRegex(RuntimeError, 'Complete all56'):
                validation.prepare(root / 'must_not_exist', root, root / 'absent_selection')
            self.assertFalse((root / 'must_not_exist').exists())
            validation.save(root / 'status.json', dict(state='complete', completed_videos=56, completed_scenes=8))
            with (root / '.batch.lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with self.assertRaisesRegex(RuntimeError, 'still live'):
                    validation.admission(root, root / 'absent_selection')

    def test_selection_requires_frozen_strength_unexposed_lines_and_all_reviews(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            validation.save(root / 'status.json', dict(state='complete', completed_videos=56, completed_scenes=8))
            protocol = dict(phase='development', strength=.005,
                scenes=[{'line_1based': n} for n in validation.SCENES])
            validation.save(root / 'experiment.json', protocol)
            choice = dict(phase='independent_validation', method='projected64', strength=.005,
                validation_lines=validation.LINES, validation_outputs_seen_before_freeze=False,
                rationale='Development result and action review', reviewed_development_lines=list(validation.SCENES),
                development_protocol_sha256=validation.sha(root / 'experiment.json'),
                development_summary_sha256={}, development_visual_review_sha256={})
            for n in validation.SCENES:
                folder = root / f'line_{n:04d}'
                folder.mkdir()
                validation.save(folder / 'summary.json', {'state':'complete'})
                validation.save(folder / 'method_comparison_visual_review.json', {'review':'recorded'})
                choice['development_summary_sha256'][str(n)] = validation.sha(folder / 'summary.json')
                choice['development_visual_review_sha256'][str(n)] = validation.sha(folder / 'method_comparison_visual_review.json')
            path = root / 'selection.json'
            with patch.object(validation.dev, 'check_protocol'):
                validation.save(path, choice)
                self.assertEqual(validation.admission(root, path)[1]['method'], 'projected64')
                for key, value in [('strength',.02), ('validation_outputs_seen_before_freeze',True),
                                   ('method','positive_control'), ('validation_lines',[32])]:
                    changed = dict(choice, **{key:value})
                    validation.save(path, changed)
                    with self.assertRaises(ValueError):
                        validation.admission(root, path)
                validation.save(path, choice)
                validation.save(root / 'line_0032/method_comparison_visual_review.json', {'review':'changed'})
                with self.assertRaisesRegex(ValueError, 'Missing/stale'):
                    validation.admission(root, path)

    def test_only_frozen_pair_runs_with_single_matched_seed(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            protocol = dict(phase='independent_validation', selected_method='projected64',
                variants=['baseline','projected64'], scenes=[dict(line_1based=n) for n in validation.LINES])
            validation.save(root / 'experiment.json', protocol)
            for variant in protocol['variants']:
                cmd = validation.command(root, root / variant, {'prompt':'frozen detailed prompt'}, variant)
                self.assertEqual(cmd[cmd.index('--seeds')+1], '42')
                self.assertEqual(cmd[cmd.index('--device')+1], 'cuda:0')
                self.assertEqual(cmd[cmd.index('--offload')+1], 'model')
                self.assertEqual(cmd[cmd.index('--physics-config')+1], str(root/'projected64.json'))
            with self.assertRaisesRegex(ValueError, 'Unselected'):
                validation.command(root, root/'regularized', {'prompt':'x'}, 'regularized')
            protocol['scenes'][0]['line_1based'] = 32
            with self.assertRaisesRegex(ValueError, 'Wrong reserved'):
                validation.selected_variants(protocol)

    def test_reused_legacy_validator_cannot_hide_other_physics_drift(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root / 'line_0069/exact_relative'
            expected = dict(strength=.005, guidance_steps=validation.dev.STEPS,
                minimum_relative_energy_decrease=.001, crop_size=256)
            validation.save(root/'exact_relative.json', expected)
            manifest = {'physics':{'config':dict(expected)}}
            with patch.object(validation.dev, 'validate_condition', return_value=(manifest,{},folder/'video.mp4')):
                self.assertIsNotNone(validation.validate_condition(folder, {}, 'exact_relative', {}))
                manifest['physics']['config']['crop_size'] = 224
                with self.assertRaisesRegex(ValueError, 'physics differs'):
                    validation.validate_condition(folder, {}, 'exact_relative', {})


if __name__ == '__main__':
    unittest.main()
