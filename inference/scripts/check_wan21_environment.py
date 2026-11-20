"""Validate the isolated Wan runtime without downloading pretrained weights."""
import argparse
import importlib.metadata
import json
import os
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true", help="Also check BF16 autograd on physical GPU 0")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.cuda and os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise ValueError("CUDA validation requires CUDA_VISIBLE_DEVICES=0")

    import torch
    import diffusers
    import transformers
    from diffusers import AutoencoderKLWan, FlowMatchEulerDiscreteScheduler, WanPipeline, WanTransformer3DModel
    from transformers import UMT5EncoderModel

    root = Path(__file__).resolve().parents[2]
    for module in (torch, diffusers, transformers):
        if not Path(module.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()):
            raise RuntimeError(f"Package outside this environment: {module.__file__}")
    versions = {name: importlib.metadata.version(name) for name in (
        "torch", "torchvision", "diffusers", "transformers", "accelerate", "huggingface-hub", "timm")}
    assert versions["diffusers"] == "0.35.1", versions
    torch.set_num_threads(2)
    torch.manual_seed(42)

    # Real Wan class, reduced dimensions and random weights: API/autograd smoke check.
    model = WanTransformer3DModel(
        patch_size=(1, 2, 2), num_attention_heads=2, attention_head_dim=32,
        in_channels=16, out_channels=16, text_dim=32, freq_dim=32,
        ffn_dim=64, num_layers=1,
    ).eval().requires_grad_(False)
    latent = torch.randn(1, 16, 2, 4, 4, requires_grad=True)
    velocity = model(hidden_states=latent, timestep=torch.tensor([500.]),
                     encoder_hidden_states=torch.randn(1, 4, 32), return_dict=False)[0]
    gradient = torch.autograd.grad(velocity.square().mean(), latent)[0]
    assert velocity.shape == latent.shape and torch.isfinite(gradient).all() and gradient.abs().max() > 0
    assert all(p.grad is None for p in model.parameters())
    scheduler = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=3.0)
    scheduler.set_timesteps(50)
    assert len(scheduler.timesteps) == 50 and len(scheduler.sigmas) == 51

    # Exercise the existing native V-JEPA source, without allocating the ViT-L checkpoint.
    source = root / "ckpt/vjepa2-source"
    if not (source / "src/models/vision_transformer.py").is_file():
        raise FileNotFoundError("V-JEPA2 source required: run inference/download_physics_encoder.py")
    sys.path.insert(0, str(source))
    from src.models.vision_transformer import VisionTransformer
    encoder = VisionTransformer(img_size=32, patch_size=16, num_frames=4, tubelet_size=2,
                                embed_dim=48, depth=1, num_heads=4, use_sdpa=True,
                                use_rope=True).eval().requires_grad_(False)
    video = torch.randn(1, 3, 4, 32, 32, requires_grad=True)
    tokens = encoder(video)
    input_gradient = torch.autograd.grad(tokens.square().mean(), video)[0]
    assert torch.isfinite(input_gradient).all() and input_gradient.abs().max() > 0
    assert all(p.grad is None for p in encoder.parameters())

    report = dict(python=sys.version.split()[0], prefix=sys.prefix, versions=versions,
                  imports=[c.__name__ for c in (WanPipeline, AutoencoderKLWan, UMT5EncoderModel)],
                  wan_input_gradient=True, frozen_parameters=True, vjepa_input_gradient=True,
                  model_checks_device="cpu", model_checks_weights="tiny_random_initialization",
                  flow_scheduler_steps=50, pretrained_weights_loaded=False,
                  video_generation_tested=False, cuda_tested=False)
    if args.cuda:
        assert torch.cuda.is_available() and torch.cuda.device_count() == 1
        assert torch.cuda.is_bf16_supported()
        x = torch.randn(128, 128, device="cuda:0", dtype=torch.bfloat16, requires_grad=True)
        (x @ x.T).float().square().mean().backward()
        torch.cuda.synchronize()
        assert torch.isfinite(x.grad).all()
        report.update(cuda_tested=True, physical_gpu=0, cuda_runtime=torch.version.cuda,
                      gpu=torch.cuda.get_device_name(0), bf16_autograd=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
