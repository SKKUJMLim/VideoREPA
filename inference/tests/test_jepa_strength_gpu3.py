"""Check GPU isolation, matched conditions and the prospectively fixed pilot."""
import copy
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import run_jepa_strength_gpu3 as pilot


class GPU3PilotTests(unittest.TestCase):
    def test_scope_and_frozen_gpu0_protocol(self):
        self.assertEqual(pilot.ENV['CUDA_VISIBLE_DEVICES'], '3')
        self.assertEqual(pilot.ENV['CUDA_DEVICE_ORDER'], 'PCI_BUS_ID')
        self.assertEqual(list(pilot.STRENGTHS.values()), [.005, .01, .02])
        self.assertEqual(len(pilot.SCENES), 8)
        self.assertFalse(set(pilot.SCENES) & {135, 322})
        original = pilot.read(pilot.FULL_BATCH / 'experiment.json')
        pilot.verify_protocol(pilot.FULL_BATCH, original)
        lookup = {s['line_1based']: s for s in original['scenes']}
        self.assertTrue(set(pilot.SCENES).issubset(lookup))

    def test_videocon_gpu3_copy_only_changes_device_policy_and_provenance(self):
        path = pilot.ROOT / 'inference/scripts'
        original = (path / 'evaluate_videocon_pc.py').read_text()
        adapted = (path / 'evaluate_videocon_pc_gpu3.py').read_text()
        changes = {'on GPU0.': 'on GPU3 (separate strength-pilot entrypoint).',
            "os.environ.get('CUDA_VISIBLE_DEVICES') != '0'": "os.environ.get('CUDA_VISIBLE_DEVICES') != '3'",
            'Set CUDA_VISIBLE_DEVICES=0': 'Set CUDA_VISIBLE_DEVICES=3',
            "state='waiting_for_gpu0'": "state='waiting_for_gpu3'",
            "'.gpu0-research.lock'": "'.gpu3-research.lock'",
            'free on GPU0': 'free on GPU3', 'physical_gpu=0': 'physical_gpu=3'}
        for old, new in changes.items(): original = original.replace(old, new)
        self.assertEqual(adapted, original)

    def test_resume_rejects_wrong_gpu_strength_and_generation_config(self):
        config = pilot.read(pilot.FULL_BATCH / 'baseline_config.json')
        protocol = {'matched_generation': config}
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp); video = folder / 'fixture.mp4'; video.write_bytes(b'fixture')
            scene = dict(prompt='exact prompt')
            m = dict(status='complete', method='jepa-clean', config=config, cuda_visible_devices='3', offload='model',
                samples=[dict(file=video.name, seed=42, prompt=scene['prompt'], sha256=pilot.sha(video))],
                physics={'config': dict(strength=.005, guidance_steps=pilot.STEPS, minimum_relative_energy_decrease=.001)})
            pilot.save(folder / 'manifest.json', m)
            self.assertIsNotNone(pilot.validate_condition(folder, scene, 'alpha_005', protocol))
            for change in ['gpu', 'strength', 'cfg']:
                bad = copy.deepcopy(m)
                if change == 'gpu': bad['cuda_visible_devices'] = '0'
                if change == 'strength': bad['physics']['config']['strength'] = .01
                if change == 'cfg': bad['config']['use_dynamic_cfg'] = False
                pilot.save(folder / 'manifest.json', bad)
                with self.assertRaises(RuntimeError): pilot.validate_condition(folder, scene, 'alpha_005', protocol)


if __name__ == '__main__': unittest.main()
