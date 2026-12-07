"""Protect prompt scope, completed-output integrity, and guidance audit logs."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from run_threeway_videophy import ROOT, STEPS, make_scenes, complete_sample, energy_trace, sha, save


class ThreewayTests(unittest.TestCase):
    def test_full_scope_preserves_line_mapping_and_only_explicit_exclusions(self):
        detailed = (ROOT / 'inference/videophy_detailed.txt').read_text().splitlines()
        captions = (ROOT / 'inference/videophy.txt').read_text().splitlines()
        exclusions = json.loads((ROOT / 'inference/configs/scene_exclusions.json').read_text())
        excluded = {r['line_1based'] for r in exclusions['excluded_scenes']}
        scenes = make_scenes(detailed, captions, excluded)
        self.assertEqual(excluded, {135, 322})
        self.assertEqual(len(scenes), 342)
        self.assertEqual({s['line_1based'] for s in scenes}, set(range(1, 345)) - excluded)
        for s in scenes:
            self.assertEqual(s['prompt'], detailed[s['line_1based'] - 1].strip())
            self.assertEqual(s['caption'], captions[s['line_1based'] - 1].strip())
        with self.assertRaises(ValueError): make_scenes(detailed, captions[:-1], excluded)
        with self.assertRaises(ValueError): make_scenes([''], ['a'], set())

    def test_resume_requires_complete_matching_prompt_seed_and_video_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            self.assertIsNone(complete_sample(folder, 'exact prompt'))
            video = folder / 'video.mp4'; video.write_bytes(b'original fixture')
            sample = dict(file=video.name, prompt='exact prompt', seed=42, sha256=sha(video))
            save(folder / 'manifest.json', dict(status='loading', samples=[]))
            self.assertIsNone(complete_sample(folder, 'exact prompt'))
            save(folder / 'manifest.json', dict(status='complete', samples=[sample]))
            self.assertEqual(complete_sample(folder, 'exact prompt')[2], video)
            with self.assertRaises(ValueError): complete_sample(folder, 'changed prompt')
            with self.assertRaises(ValueError): complete_sample(folder, 'exact prompt', 43)
            video.write_bytes(b'corrupted')
            with self.assertRaises(ValueError): complete_sample(folder, 'exact prompt')

    def test_energy_trace_preserves_unevaluated_steps_and_rejects_failed_parity(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            save(folder / 'manifest.json', dict(samples=[dict(guidance_log='guidance.jsonl')]))
            records = []
            for s in STEPS:
                nominal = dict(energy=-100., energy_seconds=140.)
                attempts = [dict(sign=1, energy=-102., energy_seconds=141., relative_update_rms=.01),
                            dict(sign=-1, energy=-99., energy_seconds=142., relative_update_rms=.01)]
                records += [dict(kind='update', step_index=s, nominal=nominal, attempts=attempts,
                    selected_sign=1, energy_before=-100., energy_after=-102.),
                    dict(kind='next_prediction_verification', step_index=s+1, exact_clean_prediction_match=True)]
            def write():
                (folder / 'guidance.jsonl').write_text('\n'.join(json.dumps(r) for r in records))
            write()
            self.assertEqual(len(energy_trace(folder)), 5)
            import csv
            with (folder / 'energy_trace.csv').open() as f: rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 60)
            self.assertEqual(sum(r['candidate'] == 'not_scheduled' and r['energy'] == '' for r in rows), 45)
            self.assertEqual(sum(r['selected'] == 'True' for r in rows), 5)
            records[-1]['exact_clean_prediction_match'] = False; write()
            with self.assertRaisesRegex(RuntimeError, 'parity'): energy_trace(folder)
            records[-1]['exact_clean_prediction_match'] = True
            records[-1]['step_index'] = 42; write()
            with self.assertRaisesRegex(RuntimeError, 'parity'): energy_trace(folder)
            records[-1]['step_index'] = 46
            records[0]['energy_after'] = -90.; write()
            with self.assertRaisesRegex(RuntimeError, 'selected energy'): energy_trace(folder)


if __name__ == '__main__': unittest.main()
