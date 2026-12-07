"""Audit pooled sensitivity on retained 5B videos; no generation or physics labels inferred."""
import argparse
import fcntl
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import imageio.v3 as iio
import numpy as np
import torch
from torchvision.transforms.functional import gaussian_blur

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "inference"))
from physics_guidance import VJEPA2Tokens
from reference.cogvideo_guidance import PhysicsGuidanceConfig, VJEPAPhysicsGuidance
from screen_sensitivity import sha, write_json, now


def variants(x):
    """B,C,T,H,W normalized RGB. Blur only spatial dimensions, after resize."""
    b, c, t, h, w = x.shape
    blurred = gaussian_blur(x.permute(0, 2, 1, 3, 4).reshape(b*t, c, h, w),
                            kernel_size=[19, 19], sigma=[3., 3.])
    return {"original": x, "freeze_first": x[:, :, :1].expand_as(x).contiguous(),
            "blur_sigma3": blurred.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4).contiguous()}


def pooled_energy(response):
    # Match CheckedRolloutGuidance: mean token RESPONSES before squaring.
    return response.float().mean((1, 2)).square().mean()


def prepare(out):
    out.mkdir(parents=True, exist_ok=False)
    definitions = [
        ("wine", "runs/5b-failure-screening-20261119/scene_03/baseline", "plausible_preservation_control"),
        ("book", "runs/5b-failure-screening-20261119/scene_04/baseline", "plausible_preservation_control"),
        ("dive_baseline", "runs/cogvideox-5b-dpm-diving-20261119/scene_02/baseline", "prior_diagnostic_no_confirmed_clean_physics_failure"),
        ("dive_late45", "runs/cogvideox-5b-dpm-diving-20261119/scene_02/late45", "prior_guidance_no_clear_physics_improvement"),
    ]
    samples = []
    for name, folder, annotation in definitions:
        manifest_path = ROOT / folder / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        assert manifest["status"] == "complete" and manifest["config"]["model_id"].lower().endswith("cogvideox-5b")
        assert manifest["config"]["scheduler"] == "dpm" and len(manifest["samples"]) == 1
        sample = manifest["samples"][0]
        path = manifest_path.parent / sample["file"]
        assert sha(path) == sample["sha256"] and sample["seed"] == 42
        samples.append(dict(id=name, path=str(path.relative_to(ROOT)), sha256=sample["sha256"],
                            source_manifest=str(manifest_path.relative_to(ROOT)),
                            source_manifest_sha256=sha(manifest_path), prompt=sample["prompt"],
                            generation_seed=42, prior_annotation=annotation))
    config = json.loads((ROOT / "inference/configs/checked_rollout_pooled.json").read_text())
    protocol = dict(created_utc=now(), generator="Retained CogVideoX-5B DPM outputs only",
                    physical_gpu=0, samples=samples, encoder_config=config,
                    preprocessing="Existing rollout preprocessing: 16 uniform rounded source frames, full-frame antialiased bilinear 256x256 resize, ImageNet normalization",
                    variants=["original", "freeze_first", "blur_sigma3"],
                    variant_definition="Freeze repeats first sampled frame; Gaussian blur kernel19 sigma3 applied spatially after resize/normalization; both are shortcut controls, not physics ground truth",
                    estimator="One-sided finite difference, RMS-normalized Gaussian input probes, pooled token response before square, FP32 encoder",
                    epsilons=[0.005, 0.01, 0.02], repeat_seeds=[1729, 2718, 3141], probe_counts=[1, 2, 4, 8],
                    pairing="Same probes across samples/variants/epsilons; nested prefix means for probe counts",
                    runner_sha256=sha(__file__), encoder_code_sha256=sha(ROOT / "inference/physics_guidance.py"),
                    reference_code_sha256=sha(ROOT / "inference/reference/cogvideo_guidance.py"),
                    prior_review="inference/experiment_records/20261119.json",
                    limitations=["4 correlated outputs, 3 prompts, one generation seed; no benchmark or physics classification claim",
                                 "Final MP4 decoded inputs, not intermediate clean estimates or native uncompressed VAE output",
                                 "Forward encoder cost only; no generator, VAE backward or latent guidance cost measured",
                                 "Full-frame resize distorts aspect ratio; retained to match current rollout convention",
                                 "Input perturbations are not clamped, matching current energy estimator"])
    write_json(out / "protocol.json", protocol)


def measure(out):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise RuntimeError("Requires physical GPU 0: CUDA_VISIBLE_DEVICES=0")
    p = json.loads((out / "protocol.json").read_text())
    for expected, path in [(p["runner_sha256"], __file__),
                           (p["encoder_code_sha256"], ROOT / "inference/physics_guidance.py"),
                           (p["reference_code_sha256"], ROOT / "inference/reference/cogvideo_guidance.py")]:
        assert sha(path) == expected, "Code changed after preparation"
    with open(Path.home() / ".gpu0-research.lock", "a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.set_num_threads(4)
        torch.cuda.set_device(0)
        torch.cuda.set_per_process_memory_fraction(0.30)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        if torch.cuda.mem_get_info()[0] < 8 * 1024**3:
            raise RuntimeError("Less than 8 GiB free on GPU0")
        status = dict(state="loading", started_utc=now(), completed_variants=0,
                      total_variants=len(p["samples"])*len(p["variants"]))
        write_json(out / "status.json", status)
        started = time.perf_counter()
        try:
            encoder = VJEPA2Tokens(ROOT, p["encoder_config"], torch.device("cuda:0"))
            encoder.encoder.use_activation_checkpointing = False
            assert not any(q.requires_grad for q in encoder.parameters())
            status["encoder_provenance"] = encoder.provenance
            reference = SimpleNamespace(config=PhysicsGuidanceConfig(num_frames=16),
                crop_size=(256, 256), device=torch.device("cuda:0"), dtype=torch.float32,
                image_mean=encoder.mean.permute(0, 2, 1, 3, 4),
                image_std=encoder.std.permute(0, 2, 1, 3, 4))
            with torch.inference_mode():
                for sample in p["samples"]:
                    path = ROOT / sample["path"]
                    assert sha(path) == sample["sha256"]
                    assert sha(ROOT / sample["source_manifest"]) == sample["source_manifest_sha256"]
                    frames = iio.imread(path, plugin="FFMPEG")
                    assert frames.shape == (49, 480, 720, 3)
                    decoded = torch.from_numpy(frames.copy()).permute(3, 0, 1, 2)[None].float() / 127.5 - 1
                    x = VJEPAPhysicsGuidance._preprocess(reference, decoded).permute(0, 2, 1, 3, 4).contiguous()
                    del decoded, frames
                    if status["completed_variants"] == 0:
                        encoder(x)
                        torch.cuda.synchronize()
                    for name, video in variants(x).items():
                        target = out / f"{sample['id']}_{name}.json"
                        if target.exists():
                            raise FileExistsError(target)
                        status.update(state="running", active=f"{sample['id']}/{name}")
                        write_json(out / "status.json", status)
                        torch.cuda.reset_peak_memory_stats()
                        torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        base = encoder(video)
                        assert torch.isfinite(base).all()
                        rows = []
                        for seed in p["repeat_seeds"]:
                            gen = torch.Generator(device=video.device).manual_seed(seed)
                            for i in range(max(p["probe_counts"])):
                                probe = torch.randn(video.shape, device=video.device, generator=gen)
                                probe /= probe.square().mean().sqrt()
                                for epsilon in p["epsilons"]:
                                    response = (encoder(video + epsilon*probe).float() - base.float()) / epsilon
                                    energy = float(pooled_energy(response))
                                    if not np.isfinite(energy):
                                        raise FloatingPointError("Nonfinite pooled sensitivity")
                                    rows.append(dict(seed=seed, probe=i, epsilon=epsilon, energy=energy))
                        torch.cuda.synchronize()
                        result = dict(sample=sample["id"], variant=name, measurements=rows,
                                      protocol_sha256=sha(out / "protocol.json"),
                                      seconds=time.perf_counter()-t0, forward_calls=1+len(rows),
                                      peak_allocated_bytes=torch.cuda.max_memory_allocated())
                        write_json(target, result)
                        status["completed_variants"] += 1
                        print(json.dumps({k:v for k,v in result.items() if k != "measurements"}), flush=True)
            status.update(state="complete", finished_utc=now(), seconds=time.perf_counter()-started)
        except BaseException as exc:
            status.update(state="failed", error=repr(exc))
            raise
        finally:
            write_json(out / "status.json", status)


def analyze(out):
    p = json.loads((out / "protocol.json").read_text())
    status = json.loads((out / "status.json").read_text())
    assert status["state"] == "complete"
    aggregates, costs = [], []
    for sample in p["samples"]:
        for variant in p["variants"]:
            d = json.loads((out / f"{sample['id']}_{variant}.json").read_text())
            assert d["protocol_sha256"] == sha(out / "protocol.json")
            assert len(d["measurements"]) == len(p["repeat_seeds"])*max(p["probe_counts"])*len(p["epsilons"])
            costs.append({k:v for k,v in d.items() if k not in ("measurements", "protocol_sha256")})
            for eps in p["epsilons"]:
                for k in p["probe_counts"]:
                    values = [float(np.mean([r["energy"] for r in d["measurements"]
                               if r["seed"] == seed and r["epsilon"] == eps and r["probe"] < k])) for seed in p["repeat_seeds"]]
                    mean, std = float(np.mean(values)), float(np.std(values, ddof=1))
                    aggregates.append(dict(sample=sample["id"], variant=variant, epsilon=eps,
                                           probes=k, mean=mean, cv=std/mean, repeat_values=values))
    ratios = []
    for row in aggregates:
        if row["variant"] == "original":
            continue
        original = next(r for r in aggregates if r["sample"] == row["sample"] and r["variant"] == "original"
                        and r["epsilon"] == row["epsilon"] and r["probes"] == row["probes"])
        ratios.append(dict(sample=row["sample"], variant=row["variant"], epsilon=row["epsilon"], probes=row["probes"],
                           mean_ratio=row["mean"]/original["mean"],
                           paired_repeat_ratios=[a/b for a,b in zip(row["repeat_values"], original["repeat_values"])]))
    summary = dict(state="complete", samples=len(p["samples"]), source_prompts=3,
                   generation_seed=42, new_videos_generated=0, physical_gpu=0,
                   primary_setting=dict(epsilon=0.01, probes=4),
                   primary_energies=[r for r in aggregates if r["epsilon"] == 0.01 and r["probes"] == 4],
                   primary_ratios=[r for r in ratios if r["epsilon"] == 0.01 and r["probes"] == 4],
                   median_cv_by_probe_count={str(k):float(np.median([r["cv"] for r in aggregates
                       if r["epsilon"] == 0.01 and r["probes"] == k])) for k in p["probe_counts"]},
                   measured_forward_calls=sum(r["forward_calls"] for r in costs),
                   elapsed_seconds=status["seconds"],
                   max_peak_allocated_gib=max(r["peak_allocated_bytes"] for r in costs)/1024**3,
                   limitations=p["limitations"])
    write_json(out / "aggregates.json", aggregates)
    write_json(out / "ratios.json", ratios)
    write_json(out / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "measure", "analyze"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    globals()[args.stage](args.output.resolve())
