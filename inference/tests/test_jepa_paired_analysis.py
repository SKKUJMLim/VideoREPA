import sys
from pathlib import Path
import unittest
import tempfile
import json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from analyze_jepa_comparisons import paired_statistics, collect, RESERVED, VALIDATION, summarize_step_costs


class PairedAnalysisTests(unittest.TestCase):
    def test_rejected_decisions_keep_their_cost_and_conditions_stay_separate(self):
        points=[dict(condition='a',step=25,accepted=True,candidate_count=3,
                     spectral_seconds=12.,callback_seconds=15.),
                dict(condition='a',step=25,accepted=False,candidate_count=3,
                     spectral_seconds=18.,callback_seconds=21.),
                dict(condition='b',step=25,accepted=False,candidate_count=3,
                     spectral_seconds=90.,callback_seconds=100.)]
        a,b=summarize_step_costs(points)
        self.assertEqual(a['scheduled_decisions'],2)
        self.assertEqual(a['acceptance_fraction'],.5)
        self.assertEqual(a['candidate_energy_evaluations'],6)
        self.assertEqual(a['total_spectral_seconds'],30.)
        self.assertEqual(a['total_callback_seconds'],36.)
        self.assertEqual(b['accepted_decisions'],0)
        self.assertEqual(b['total_spectral_seconds'],90.)

    def test_resampling_preserves_paired_condition_relationship(self):
        a=np.array([-.1,.02,.03,.07])
        result=paired_statistics(np.stack([a,2*a],1),['a','b'],repeats=1000)
        self.assertAlmostEqual(result[1]['mean'],2*result[0]['mean'])
        np.testing.assert_allclose(result[1]['descriptive_bootstrap95'],2*np.array(result[0]['descriptive_bootstrap95']))
        self.assertEqual(result[0]['n_prompts'],4)
        self.assertEqual(result[0]['negative'],1)
        self.assertEqual(result[0]['positive'],3)
    def test_one_prompt_has_no_confidence_interval(self):
        result=paired_statistics([[.1,-.1]],['a','b'])
        self.assertIsNone(result[0]['descriptive_bootstrap95'])
        with self.assertRaises(ValueError):paired_statistics([[float('nan')]],['a'])
        with self.assertRaises(ValueError):paired_statistics([[1,2]],['a'])

    def test_validation_summaries_are_not_read_for_tuning(self):
        self.assertEqual(VALIDATION, {69,73,103,126,150,173,224,341})
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            scenes=[{'line_1based':n} for n in sorted(RESERVED)]
            (root/'experiment.json').write_text(json.dumps({'scenes':scenes}))
            for scene in scenes:
                p=root/f'line_{scene["line_1based"]:04d}'
                p.mkdir()
                (p/'summary.json').write_text('UNREADABLE VALIDATION RESULT')
            result=collect(root,'baseline',['guided'])
            self.assertEqual(result['reserved_validation_summaries_withheld'],sorted(RESERVED))
            self.assertEqual(result['completed_scored_scenes'],0)
            self.assertEqual(result['input_summary_sha256'],{})
            with self.assertRaises(json.JSONDecodeError):
                collect(root,'baseline',['guided'],reserve_validation=False)


if __name__=='__main__':unittest.main()
