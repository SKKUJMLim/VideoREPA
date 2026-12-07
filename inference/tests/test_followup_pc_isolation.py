"""CPU orchestration check: evaluated PC/SA cannot tune the next scene.

Uses synthetic records and mocked model/scorer launches in temporary folders.
This checks the real development driver's ordering and command construction;
it does not validate native models, callback internals, or pilot selection.
"""
from contextlib import ExitStack
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import run_energy_followup_gpu3 as followup


class PCIsolationTests(unittest.TestCase):
    def simulate(self, pc, sa):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            scenes = [dict(line_1based=i, prompt=f'synthetic scene {i}', caption='synthetic')
                      for i in (1, 2)]
            protocol = dict(scenes=scenes, reused_conditions=['baseline', 'exact_relative'],
                            strength=.005)
            followup.save(out / 'experiment.json', protocol)
            available = {(i, v) for i in (1, 2) for v in protocol['reused_conditions']}
            commands, events, observed_scores = [], [], []

            def validate(folder, scene, variant, _protocol):
                if (scene['line_1based'], variant) not in available:
                    return None
                return {}, {}, folder / 'synthetic.mp4'

            def launch(_out, status, argv, log, **kwargs):
                # Never invokes subprocess, CUDA, a model, or any actual media.
                line = status['active_line']
                commands.append(([str(x).replace(str(out), '<out>') for x in argv], kwargs))
                events.append((line, status['phase'], status['active_variant']))
                folder = log.parent
                if status['phase'] == 'generation':
                    available.add((line, status['active_variant']))
                elif status['phase'] == 'terminal_exact_energy':
                    (folder / 'terminal_energy').mkdir()
                    followup.save(folder / 'terminal_energy/summary.json', {'synthetic': True})
                elif status['phase'] == 'pc_sa_evaluation':
                    dest = folder / 'evaluation/videocon'
                    dest.mkdir(parents=True)
                    followup.save(dest / 'scores.json', {'pc': pc, 'sa': sa})
                    followup.save(dest / 'status.json', {'state': 'complete'})
                else:
                    self.fail('Unexpected launch phase')

            def evaluation_inputs(folder, scene, _protocol):
                self.assertTrue(all((scene['line_1based'], v) in available
                                    for v in followup.VARIANTS))
                path = folder / 'evaluation'
                path.mkdir()
                return path

            def summarize(folder, scene, _protocol):
                observed_scores.append(followup.read(folder / 'evaluation/videocon/scores.json'))
                events.append((scene['line_1based'], 'summary', 'all'))

            with ExitStack() as stack:
                replacements = dict(check_protocol=lambda *a: None,
                    validate_condition=validate, archive_partial=lambda *a: None,
                    probe_video=lambda *a: None, validate_trace=lambda *a: [],
                    launch=launch, evaluation_inputs=evaluation_inputs, summarize=summarize)
                for name, value in replacements.items():
                    stack.enter_context(patch.object(followup, name, value))
                followup.run(out)

            status = followup.read(out / 'status.json')
            self.assertEqual((status['state'], status['completed_videos'], status['completed_scenes']),
                             ('complete', 14, 2))
            expected = []
            for line in (1, 2):
                expected.extend((line, 'generation', v) for v in followup.METHODS)
                expected.extend([(line, 'terminal_exact_energy', 'all'),
                                 (line, 'pc_sa_evaluation', 'all'), (line, 'summary', 'all')])
            self.assertEqual(events, expected)
            self.assertEqual(observed_scores, [{'pc': pc, 'sa': sa}] * 2)
            return commands

    def test_extreme_pc_sa_changes_do_not_change_generation_commands(self):
        # Two opposite evaluations, including the previous scene's available scores.
        # All five next-scene method commands and scorer calls must be identical.
        self.assertEqual(self.simulate(0., 1.), self.simulate(1., 0.))


if __name__ == '__main__':
    unittest.main()
