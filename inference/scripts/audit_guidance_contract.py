"""CPU-only diagnostics of existing guidance; does not generate or alter videos.

Run from the repository root with T2V_cogvideox/bin/python. Results concern
software contracts and synthetic objectives, not physical correctness.
"""
import argparse
import hashlib
import json
import logging
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import imageio.v3 as iio
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "inference"))
from physics_guidance import VJEPA2Tokens
from reference.cogvideo_guidance import PhysicsGuidanceConfig, VJEPAPhysicsGuidance


def quadratic_check():
    """Exercise the actual upstream correction on a known high-D objective."""
    shape = (1, 13, 16, 60, 90)  # Native CogVideoX-2B 49-frame latent.
    x = torch.ones(shape)
    rows = []
    for scale in (0.001, 0.01, 0.1):
        for seed in range(5):
            guide = VJEPAPhysicsGuidance.__new__(VJEPAPhysicsGuidance)
            guide.config = PhysicsGuidanceConfig(scale=scale, latent_num_directions=1)
            guide.latent_generator = torch.Generator().manual_seed(seed)
            guide._objective = lambda z, *a, **kw: (
                z.double().square().flatten(1).mean(1), [], None
            )
            args = dict(latents=x, prompt_embeds=None, negative_prompt_embeds=None)
            result = guide(None, 20, torch.tensor(500), args)["latents"]
            delta = result - x
            rows.append(dict(
                scale=scale, seed=seed, before=1.0,
                after=float(result.double().square().mean()),
                relative_update_rms=float(delta.square().mean().sqrt()),
                cosine_to_true_descent=float(torch.nn.functional.cosine_similarity(
                    delta.flatten(), -x.flatten(), dim=0)),
            ))
    return dict(dimensions=x.numel(), objective="mean(z**2), synthetic only", rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    logging.getLogger("reference.cogvideo_guidance").setLevel(logging.ERROR)
    result = dict(device="cpu", quadratic=quadratic_check())

    def save():
        args.output.write_text(json.dumps(result, indent=2) + "\n")

    save()
    print("Synthetic high-dimensional correction checks complete", flush=True)
    config = json.loads((ROOT / "inference/configs/physics_guidance.json").read_text())
    started = time.perf_counter()
    encoder = VJEPA2Tokens(ROOT, config, torch.device("cpu"))
    encoder.encoder.use_activation_checkpointing = False  # Forward-only audit.
    result["model"] = dict(
        provenance=encoder.provenance,
        parameters=sum(p.numel() for p in encoder.parameters()),
        all_frozen=all(not p.requires_grad for p in encoder.parameters()),
        eval_mode=not encoder.encoder.training,
        modules_named_predictor=[name for name, _ in encoder.named_modules() if "predictor" in name],
        load_seconds=time.perf_counter() - started,
    )
    print("Real checkpoint strictly loaded on CPU", flush=True)
    frames = iio.imread(args.video, plugin="FFMPEG")
    decoded = torch.from_numpy(frames.copy()).permute(3, 0, 1, 2).unsqueeze(0).float() / 127.5 - 1
    reference = VJEPAPhysicsGuidance.__new__(VJEPAPhysicsGuidance)
    reference.config = PhysicsGuidanceConfig(num_frames=16)
    reference.device, reference.dtype = torch.device("cpu"), torch.float32
    reference.crop_size = (256, 256)
    reference.image_mean = encoder.mean.permute(0, 2, 1, 3, 4)
    reference.image_std = encoder.std.permute(0, 2, 1, 3, 4)
    with torch.no_grad():
        ref_input = reference._preprocess(decoded).permute(0, 2, 1, 3, 4)
        auto_input, indices = encoder.preprocess(decoded)
    result["input"] = dict(
        source=str(args.video), source_sha256=hashlib.sha256(args.video.read_bytes()).hexdigest(),
        exported_mp4_not_original_vae=True, decoded_shape=list(decoded.shape),
        sampled_frame_indices=indices.tolist(),
        native_shape=list(ref_input.shape), hf_layout_shape=list(ref_input.permute(0, 2, 1, 3, 4).shape),
        dtype=str(ref_input.dtype), normalized_min=float(ref_input.min()),
        normalized_max=float(ref_input.max()),
        reconstructed_rgb_min=float((ref_input * encoder.std + encoder.mean).min()),
        reconstructed_rgb_max=float((ref_input * encoder.std + encoder.mean).max()),
        prototype_vs_reference_input_mae=float((auto_input - ref_input).abs().mean()),
    )
    save()
    captures = []
    hook = encoder.encoder.register_forward_hook(lambda m, inp, out: captures.append(out.detach()))
    with torch.inference_mode():
        started = time.perf_counter()
        base = encoder(ref_input)
        result["output"] = dict(
            raw_shape=list(captures[-1].shape), reshaped_shape=list(base.shape),
            reshape_exact=torch.equal(base.flatten(1, 2), captures[-1]),
            finite=bool(torch.isfinite(base).all()), rms=float(base.square().mean().sqrt()),
            forward_seconds=time.perf_counter() - started,
        )
        captures.clear()
        hook.remove()
        save()
        print("Real encoder forward complete: " + json.dumps(result["output"]), flush=True)
        probe = torch.randn(ref_input.shape, generator=torch.Generator().manual_seed(42))
        probe /= probe.square().mean().sqrt()
        rows = []
        for epsilon in (0.005, 0.01, 0.02):
            positive = encoder(ref_input + epsilon * probe)
            jvp = (positive - base) / epsilon
            pooled = float(jvp.mean((1, 2)).square().mean())
            token = float(jvp.square().mean())
            rows.append(dict(epsilon=epsilon, pooled_energy=pooled, token_mean_energy=token,
                             pooled_to_token_ratio=pooled / token))
            result["encoder_sensitivity"] = rows
            save()
            print("Encoder sensitivity: " + json.dumps(rows[-1]), flush=True)
        repeated = encoder(ref_input)
        result["output"]["repeat_max_abs_difference"] = float((repeated - base).abs().max())
    result["status"] = "complete"
    save()
    print("Audit saved: " + str(args.output), flush=True)


if __name__ == "__main__":
    main()
