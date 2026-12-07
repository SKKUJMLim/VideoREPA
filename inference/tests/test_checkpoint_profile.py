"""Prevent 5B runs being loaded or recorded as the historical FP16 2B baseline."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cogvideox_baseline import checkpoint_profile


class CheckpointProfileTests(unittest.TestCase):
    def test_historical_2b_default_is_preserved(self):
        self.assertEqual(checkpoint_profile({"model_id": "zai-org/CogVideoX-2b"}), ("2b", "float16"))

    def test_5b_uses_distinct_label_and_bfloat16(self):
        self.assertEqual(checkpoint_profile({"model_id": "zai-org/CogVideoX-5b"}), ("5b", "bfloat16"))

    def test_wrong_precision_and_unknown_family_fail(self):
        with self.assertRaises(ValueError):
            checkpoint_profile({"model_id": "zai-org/CogVideoX-5b", "dtype": "float32"})
        with self.assertRaises(ValueError):
            checkpoint_profile({"model_id": "zai-org/CogVideoX-2b", "dtype": "bfloat16"})
        with self.assertRaises(ValueError):
            checkpoint_profile({"model_id": "zai-org/CogVideoX1.5-5B"})

    def test_explicit_fp16_5b_compatibility_path_retains_label(self):
        self.assertEqual(checkpoint_profile({"model_id": "zai-org/CogVideoX-5b", "dtype": "float16"}),
                         ("5b", "float16"))


if __name__ == "__main__":
    unittest.main()
