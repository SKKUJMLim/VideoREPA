"""Run in T2V_videocon, the isolated legacy evaluation environment."""
import sys
import unittest
from pathlib import Path
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from evaluate_videocon_pc import yes_score


class ScoreTests(unittest.TestCase):
    def test_last_prompt_token_and_yes_no_normalization(self):
        logits=torch.zeros(1,5,8)
        logits[0,2,3]=2.
        logits[0,2,4]=-1.
        logits[0,3:,4]=10.  # Padding positions must not affect the score.
        row=yes_score(logits,torch.tensor([[1,6,7,0,0]]),0,3,4)
        self.assertEqual(row['answer_position'],2)
        self.assertAlmostEqual(row['score'],float(torch.sigmoid(torch.tensor(3.))),places=6)
        self.assertAlmostEqual(row['score'],row['score_fp32'],places=6)

    def test_without_padding_uses_final_token(self):
        logits=torch.zeros(1,3,8)
        logits[0,2,4]=2.
        row=yes_score(logits,torch.tensor([[1,6,7]]),0,3,4)
        self.assertEqual(row['answer_position'],2)
        self.assertAlmostEqual(row['score'],float(torch.sigmoid(torch.tensor(-2.))),places=6)


if __name__=='__main__': unittest.main()
