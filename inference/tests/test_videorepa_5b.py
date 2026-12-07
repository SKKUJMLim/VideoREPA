"""Ensure alignment conversion preserves base denoiser weights and predictions."""
from pathlib import Path
import sys
import unittest
import torch
from diffusers import CogVideoXTransformer3DModel
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from videorepa_5b import alignment_transformer_from_base


class VideoREPATests(unittest.TestCase):
    def test_unfused_alignment_preserves_base_prediction_and_rng(self):
        base = CogVideoXTransformer3DModel(num_attention_heads=2, attention_head_dim=8,
            in_channels=4, out_channels=4, num_layers=2, text_embed_dim=16,
            time_embed_dim=16, sample_width=8, sample_height=8, sample_frames=5,
            patch_size=2, max_text_seq_length=4).eval()
        rng = torch.random.get_rng_state().clone()
        model = alignment_transformer_from_base(base, align_layer=1, align_dims=[8], projector_dim=16).eval()
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        self.assertEqual(model.align_layer, 1)
        for k, v in base.state_dict().items():
            self.assertTrue(torch.equal(v, model.state_dict()[k]), k)
        inputs = dict(hidden_states=torch.randn(1, 2, 4, 8, 8),
            encoder_hidden_states=torch.randn(1, 4, 16), timestep=torch.tensor([50]), return_dict=False)
        with torch.no_grad():
            expected = base(**inputs)[0]
            actual = model(**inputs)[0][0]
        self.assertTrue(torch.equal(actual, expected))


if __name__ == '__main__': unittest.main()
