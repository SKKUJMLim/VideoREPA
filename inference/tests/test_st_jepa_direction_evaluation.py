import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'inference/scripts'))
from evaluate_st_jepa_direction_gpu3 import summarize,read


class PairedSummaryTest(unittest.TestCase):
    def test_pair_by_prompt_and_separate_pc_sa(self):
        lines=[10,40,50,59]
        historical=[dict(line=str(i),method=m,pc='.5',sa='.75',video='test.mp4',video_sha256='hash')
                    for i in lines for m in ['cogvideox','videorepa']]
        records=[]
        for line in reversed(lines):
            for method in ['matched_raw_1pct_5','clip','balanced']:
                for metric in ['pc','sa']:
                    score=(.6 if method=='clip' else .5) if metric=='pc' else .75
                    records.append(dict(line=line,method=method,metric=metric,score=score,
                                        video='test.mp4',video_sha256='hash',control=False))
        with tempfile.TemporaryDirectory() as tmp,patch('evaluate_st_jepa_direction_gpu3.sha',return_value='hash'):
            out=Path(tmp);(out/'videocon').mkdir()
            summarize(out,dict(scenes=[dict(line_1based=i) for i in lines]),dict(historical_rows=historical),records)
            a=read(out/'videocon/paired_analysis.json')
            self.assertEqual(len(a['rows']),20)
            clip=next(s for s in a['summaries'] if s['method']=='clip')
            d=clip['versus_matched_raw_1pct_5']
            self.assertAlmostEqual(d['mean_delta_pc'],.1)
            self.assertEqual(d['mean_delta_sa'],0)
            self.assertEqual(d['pc_up'],4)
            self.assertEqual(d['both_up'],0)


if __name__=='__main__':unittest.main()
