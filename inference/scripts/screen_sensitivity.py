"""Prepare, measure, and analyze a pinned existing-video sensitivity experiment.

Forward-only frozen encoder; no generator training, generation, or video writes.
The measurement stage requires physical GPU 0 via CUDA_VISIBLE_DEVICES=0.
"""
import argparse
import csv
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "inference"))
from physics_guidance import VJEPA2Tokens, boundary_scores, gaussian_mask, temporal_nms


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def now():
    return datetime.now(timezone.utc).isoformat()


def prepare(out):
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    groups = {
        "diverse": ROOT / "runs/diverse-comparison/20261117T045359942867Z",
        "screen": ROOT / "runs/videophy-screening/20261117T072244751948Z",
        "strong": ROOT / "runs/videophy-guidance-strong/20261117T100118132430Z",
        "reference": ROOT / "runs/guidance-reference-audit/20261117T122552323191Z",
    }
    samples, duplicates, seen = [], [], {}
    for family, folder in groups.items():
        for manifest_path in sorted(folder.glob("prompt_*/*/manifest.json")):
            manifest = json.loads(manifest_path.read_text())
            method = manifest_path.parent.name
            if family == "strong" and method == "baseline":
                continue  # Byte-identical baselines already in screen family.
            if family == "reference" and method != "cogvideo-rollout":
                continue
            number = int(manifest_path.parent.parent.name.split("_")[-1])
            for sample in manifest.get("samples", []):
                path = manifest_path.parent / sample["file"]
                digest = sha(path)
                if digest != sample["sha256"]:
                    raise ValueError(f"Video hash mismatch: {path}")
                if digest in seen:
                    duplicates.append(dict(path=str(path), duplicate_of=seen[digest]))
                    continue
                sid = f"v{len(samples)+1:02d}"
                seen[digest] = sid
                prompt = sample["prompt"]
                label = "unassessable_event_or_view"
                note = "Requested event not clearly observable; do not equate prompt mismatch with a physics violation."
                if family == "diverse" and number == 5:
                    label = "plausible_visible_segment_unverified"
                    note = "Pouring and rising water level visible; clipped source and incomplete action prevent a correctness ground truth."
                if family == "screen":
                    if number == 1:
                        label = "observed_violation"
                        note = "Two-ball structure at frames 44-45; identity/shape changes. Prior review and sampled-frame inspection."
                    elif number == 4:
                        label = "observed_violation"
                        note = "Ball identity/color changes; requested collision remains unassessable. Prior review."
                    elif number == 5:
                        label = "suspected_violation"
                        note = "Water appears to originate from ambiguous positions; no volume-conservation ground truth."
                if family == "reference":
                    label = "observed_violation"
                    note = "Prior complete-frame review records simultaneous balls at 44-45 and appearance changes."
                if family == "strong":
                    label = "unassessable_due_to_artifact"
                    note = "Severe central black/colored blocks; physics is not independently assessable."
                damage = "severe" if family == "strong" else "no_severe_damage_reported"
                samples.append(dict(
                    id=sid, family=family, scene_number=number, method=method,
                    prompt=prompt, prompt_group=hashlib.sha256(prompt.encode()).hexdigest()[:12],
                    seed=sample["seed"], path=str(path), sha256=digest,
                    source_manifest=str(manifest_path), source_manifest_sha256=sha(manifest_path),
                    source_review=str(folder / "README.md"),
                    source_review_sha256=sha(folder / "README.md"),
                    annotation=dict(physics=label, visual_damage=damage, note=note,
                        provenance="Existing qualitative reports and assistant sampled-frame review, fixed before this experiment's energy measurement; not blinded human ground truth"),
                ))
    if len(samples) != 30:
        raise ValueError(f"Expected 30 preselected unique videos, got {len(samples)}")
    protocol = dict(
        created_utc=now(), status="prepared", physical_gpu=0,
        model="Frozen native V-JEPA2 ViT-L target_encoder, FP32", generator="Existing CogVideoX-2B outputs only",
        preprocessing="Rollout reference: 49 source frames -> 16 uniform rounded indices; full-frame bilinear antialiased resize to 256x256; ImageNet normalization",
        estimator="One-sided finite difference with RMS-normalized Gaussian input probes; matches reference energy family",
        epsilon_units="standardized RGB, after ImageNet normalization",
        epsilons=[0.005, 0.01, 0.02], repeat_seeds=[1729, 2718, 3141], probe_counts=[1, 2, 4],
        pairing="Same probe directions reused across epsilons and all videos; prefix averages reuse K=4 measurements for K=1 and K=2",
        metrics=["global_pooled", "temporal_mean", "event_weighted", "token_mean"],
        event=dict(boundary_radius=1, top_k=2, nms_radius=1, sigma_tokens=1.0,
                   rule="Nominal-video events frozen across probes; event-weighted temporal ENERGY is a diagnostic alternative, not current event-gradient masking"),
        primary_setting=dict(epsilon=0.01, probes=4),
        limitations=[
            "Exploratory selected clips, one generation seed, correlated methods within prompts; no independent benchmark.",
            "No verified physically valid reference class: do not report physics classification AUROC or general physical detection accuracy.",
            "MP4-decoded full-resolution final videos are not the intermediate clean estimates used during guidance.",
            "Full-frame resize changes aspect ratio; held fixed to audit the current rollout input convention.",
            "Shared GPU timings are descriptive, not uncontended speed benchmarks.",
            "No guidance gradients, VAE, or generator calls in this measurement; costs do not estimate full guidance backward.",
        ],
        runner_sha256=sha(__file__), encoder_code_sha256=sha(ROOT / "inference/physics_guidance.py"),
        samples=samples, duplicates=duplicates,
    )
    write_json(out / "protocol.json", protocol)
    print(json.dumps(dict(status="prepared", videos=len(samples), prompt_groups=len(set(s["prompt_group"] for s in samples)), output=str(out))), flush=True)


def reduce_response(response, weights):
    """All outputs normalized per represented feature dimension."""
    temporal = response.mean(2).square().mean(-1)[0]
    result = dict(global_pooled=float(response.mean((1, 2)).square().mean()),
                  temporal_mean=float(temporal.mean()), token_mean=float(response.square().mean()),
                  temporal_values=temporal.tolist())
    result["event_weighted"] = float((temporal * weights).sum() / weights.sum()) if weights.sum() > 0 else None
    return result


def nvidia_snapshot():
    return subprocess.check_output([
        "nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory", "--format=csv"
    ], text=True)


def measure(out):
    import imageio.v3 as iio
    import torch.nn.functional as F
    from reference.cogvideo_guidance import PhysicsGuidanceConfig, VJEPAPhysicsGuidance
    from types import SimpleNamespace

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise RuntimeError("Run with CUDA_VISIBLE_DEVICES=0; no device fallback")
    protocol_path = out / "protocol.json"
    protocol = json.loads(protocol_path.read_text())
    if protocol["runner_sha256"] != sha(__file__):
        raise RuntimeError("Runner changed since protocol was pinned")
    if protocol["encoder_code_sha256"] != sha(ROOT / "inference/physics_guidance.py"):
        raise RuntimeError("Encoder changed since protocol was pinned")
    lock = open(Path.home() / ".gpu0-research.lock", "a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    # Hold the participating-project lock throughout. Other users may share GPU0.
    torch.set_num_threads(4)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(0.30, 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if torch.cuda.mem_get_info()[0] < 8 * 1024**3:
        raise RuntimeError("Less than 8 GiB free on GPU0; stop without altering other jobs")
    status = dict(state="loading", started_utc=now(), protocol_sha256=sha(protocol_path),
                  gpu=str(torch.cuda.get_device_properties(0)), processes_before=nvidia_snapshot(),
                  cuda_visible_devices=os.environ["CUDA_VISIBLE_DEVICES"], memory_fraction_cap=0.30,
                  completed_videos=0, total_videos=len(protocol["samples"]))
    write_json(out / "status.json", status)
    config = json.loads((ROOT / "inference/configs/physics_guidance.json").read_text())
    encoder = VJEPA2Tokens(ROOT, config, torch.device("cuda:0"))
    encoder.encoder.use_activation_checkpointing = False  # Forward-only, no gradient approximation.
    status["encoder_provenance"] = encoder.provenance
    reference = VJEPAPhysicsGuidance.__new__(VJEPAPhysicsGuidance)
    reference.config = PhysicsGuidanceConfig(num_frames=16)
    reference.device, reference.dtype = torch.device("cuda:0"), torch.float32
    reference.crop_size = (256, 256)
    reference.image_mean = encoder.mean.permute(0, 2, 1, 3, 4)
    reference.image_std = encoder.std.permute(0, 2, 1, 3, 4)
    started = time.perf_counter()
    try:
        with torch.inference_mode():
            for sample in protocol["samples"]:
                target = out / f"{sample['id']}.json"
                if target.exists():
                    raise FileExistsError(target)
                status.update(state="running", active_video=sample["id"])
                write_json(out / "status.json", status)
                if sha(sample["path"]) != sample["sha256"]:
                    raise ValueError("Video changed after selection")
                video_started = time.perf_counter()
                frames = iio.imread(sample["path"], plugin="FFMPEG")
                if frames.shape != (49, 480, 720, 3):
                    raise ValueError(f"Unexpected source shape {frames.shape}")
                decoded = torch.from_numpy(frames.copy()).permute(3, 0, 1, 2).unsqueeze(0).float() / 127.5 - 1
                x = reference._preprocess(decoded).permute(0, 2, 1, 3, 4).contiguous()
                del frames, decoded
                if status["completed_videos"] == 0:
                    encoder(x)  # Warm up kernels, excluded from timed per-forward measurements.
                    torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                t0 = time.perf_counter()
                base = encoder(x)
                torch.cuda.synchronize()
                base_seconds = time.perf_counter() - t0
                if not torch.isfinite(base).all():
                    raise FloatingPointError("Nonfinite base features")
                scores = boundary_scores(base.mean(2)[0], radius=1)
                selected = temporal_nms(scores, top_k=2, radius=1)
                weights = gaussian_mask(torch.arange(8, device=x.device).float(), torch.tensor(selected, device=x.device).float(), 1.0)
                source_indices = torch.linspace(0, 48, 16).round().long()
                centers = source_indices.reshape(-1, 2).float().mean(1)
                measurements = []
                for seed in protocol["repeat_seeds"]:
                    generator = torch.Generator(device="cuda:0").manual_seed(seed)
                    for index in range(4):
                        probe = torch.randn(x.shape, generator=generator, device=x.device, dtype=x.dtype)
                        probe /= probe.square().mean().sqrt()
                        for epsilon in protocol["epsilons"]:
                            t0 = time.perf_counter()
                            positive = encoder(x + epsilon * probe)
                            torch.cuda.synchronize()
                            seconds = time.perf_counter() - t0
                            response = (positive - base) / epsilon
                            if not torch.isfinite(response).all():
                                raise FloatingPointError("Nonfinite sensitivity")
                            values = reduce_response(response, weights)
                            measurements.append(dict(repeat_seed=seed, probe_index=index,
                                                     epsilon=epsilon, forward_seconds=seconds, **values))
                            del positive, response
                        del probe
                result = dict(id=sample["id"], sha256=sample["sha256"], protocol_sha256=sha(protocol_path),
                    input_shape=list(x.shape), output_shape=list(base.shape),
                    selected_event_tokens=selected, selected_source_frames=[float(centers[i]) for i in selected],
                    boundary_scores=scores.tolist(), event_weights=weights.tolist(), base_forward_seconds=base_seconds,
                    measurements=measurements, total_seconds=time.perf_counter()-video_started,
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved())
                write_json(target, result)
                status["completed_videos"] += 1
                status["elapsed_seconds"] = time.perf_counter() - started
                write_json(out / "status.json", status)
                print(json.dumps(dict(video=sample["id"], complete=status["completed_videos"],
                                      seconds=result["total_seconds"], peak_gib=result["peak_allocated_bytes"]/1024**3)), flush=True)
                del base, x
        status.update(state="complete", finished_utc=now(), processes_after=nvidia_snapshot())
        write_json(out / "status.json", status)
    except BaseException as exc:
        status.update(state="failed", error=repr(exc), finished_utc=now())
        write_json(out / "status.json", status)
        raise


def analyze(out):
    from scipy.stats import spearmanr
    protocol = json.loads((out / "protocol.json").read_text())
    status = json.loads((out / "status.json").read_text())
    if status["state"] != "complete":
        raise RuntimeError("All measurement jobs must complete before final analysis")
    aggregates, costs, probes = [], [], []
    metadata = {s["id"]: s for s in protocol["samples"]}
    for sample in protocol["samples"]:
        data = json.loads((out / f"{sample['id']}.json").read_text())
        if data["protocol_sha256"] != sha(out / "protocol.json") or len(data["measurements"]) != 36:
            raise ValueError("Measurement contract mismatch")
        costs.append(dict(id=sample["id"], total_seconds=data["total_seconds"],
                          base_forward_seconds=data["base_forward_seconds"],
                          peak_allocated_gib=data["peak_allocated_bytes"]/1024**3))
        for row in data["measurements"]:
            probes.append(dict(id=sample["id"], **{k:v for k,v in row.items() if k!="temporal_values"}))
        for epsilon in protocol["epsilons"]:
            for k in protocol["probe_counts"]:
                for metric in protocol["metrics"]:
                    values = []
                    seconds = []
                    for seed in protocol["repeat_seeds"]:
                        rows = [r for r in data["measurements"] if r["epsilon"]==epsilon and r["repeat_seed"]==seed and r["probe_index"]<k]
                        if any(r[metric] is None for r in rows):
                            continue
                        values.append(float(np.mean([r[metric] for r in rows])))
                        seconds.append(data["base_forward_seconds"] + sum(r["forward_seconds"] for r in rows))
                    if not values:
                        continue
                    aggregates.append(dict(id=sample["id"], prompt_group=sample["prompt_group"], family=sample["family"],
                        method=sample["method"], physics=sample["annotation"]["physics"],
                        visual_damage=sample["annotation"]["visual_damage"], epsilon=epsilon, probes=k, metric=metric,
                        mean=float(np.mean(values)), std=float(np.std(values, ddof=1)),
                        cv=float(np.std(values, ddof=1)/np.mean(values)),
                        estimated_forward_seconds=float(np.mean(seconds)), repeat_values=values))
    stability = []
    for metric in protocol["metrics"]:
        for epsilon in protocol["epsilons"]:
            for k in protocol["probe_counts"]:
                rows = [r for r in aggregates if r["metric"]==metric and r["epsilon"]==epsilon and r["probes"]==k]
                vectors = np.array([r["repeat_values"] for r in rows])
                correlations = [float(spearmanr(vectors[:,a], vectors[:,b]).statistic) for a,b in ((0,1),(0,2),(1,2))]
                stability.append(dict(metric=metric, epsilon=epsilon, probes=k, median_cv=float(np.median([r["cv"] for r in rows])),
                    p90_cv=float(np.percentile([r["cv"] for r in rows],90)),
                    repeat_rank_spearman=correlations,
                    median_forward_seconds=float(np.median([r["estimated_forward_seconds"] for r in rows]))))
    primary = [r for r in aggregates if r["epsilon"]==0.01 and r["probes"]==4]
    pairs = []
    for row in primary:
        if row["method"]=="baseline":
            continue
        base = [r for r in primary if r["method"]=="baseline" and r["prompt_group"]==row["prompt_group"] and r["metric"]==row["metric"]]
        if len(base)!=1:
            continue
        pairs.append(dict(id=row["id"], baseline_id=base[0]["id"], family=row["family"], metric=row["metric"],
                          method=row["method"], visual_damage=row["visual_damage"],
                          ratio_to_baseline=row["mean"]/base[0]["mean"],
                          repeat_ratios=[a/b for a,b in zip(row["repeat_values"],base[0]["repeat_values"])]))
    epsilon_stability = []
    for metric in protocol["metrics"]:
        for epsilon in (0.005,0.02):
            a = [r for r in aggregates if r["metric"]==metric and r["epsilon"]==0.01 and r["probes"]==4]
            other = {r["id"]:r for r in aggregates if r["metric"]==metric and r["epsilon"]==epsilon and r["probes"]==4}
            b = [other[r["id"]] for r in a]
            epsilon_stability.append(dict(metric=metric, epsilon=epsilon, reference_epsilon=0.01,
                rank_spearman=float(spearmanr([r["mean"] for r in a],[r["mean"] for r in b]).statistic),
                median_energy_ratio=float(np.median([q["mean"]/p["mean"] for p,q in zip(a,b)]))))
    summary = dict(status="complete", videos=len(metadata), prompt_groups=len(set(s["prompt_group"] for s in metadata.values())),
        forward_calls_measured=30*37, repeat_seeds=protocol["repeat_seeds"], stability=stability,
        epsilon_stability=epsilon_stability, matched_pairs=pairs, costs=costs,
        median_video_seconds=float(np.median([r["total_seconds"] for r in costs])),
        max_peak_allocated_gib=max(r["peak_allocated_gib"] for r in costs),
        physics_validity="Not established: no independently verified valid class; no physics AUROC computed",
        label_counts={label:sum(s["annotation"]["physics"]==label for s in metadata.values()) for label in sorted(set(s["annotation"]["physics"] for s in metadata.values()))},
        limitations=protocol["limitations"])
    write_json(out / "summary.json", summary)
    write_json(out / "aggregates.json", aggregates)
    for name, rows in (("aggregates",aggregates),("per_probe",probes),("stability",stability),("matched_pairs",pairs),("costs",costs)):
        with (out / f"{name}.csv").open("w", newline="") as stream:
            writer=csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1,2,figsize=(11,4),layout="constrained")
    for metric in protocol["metrics"]:
        rows=[r for r in stability if r["epsilon"]==0.01 and r["metric"]==metric]
        axes[0].plot([r["probes"] for r in rows],[100*r["median_cv"] for r in rows],"o-",label=metric)
    axes[0].set(xlabel="Input probes",ylabel="Median CV across 3 probe seeds (%)",title="Repeatability (30 correlated development videos)")
    axes[0].legend(fontsize=8)
    severe=[r for r in pairs if r["family"]=="strong" and r["metric"]=="global_pooled"]
    axes[1].bar([r["id"] for r in severe],[r["ratio_to_baseline"] for r in severe])
    axes[1].axhline(1,color="black",linestyle="--")
    axes[1].set(xlabel="Severely damaged video ID",ylabel="Global energy / matched baseline energy",title="Damage response (not physical correctness)")
    fig.savefig(out / "screening_summary.png",dpi=180)
    plt.close(fig)
    print(json.dumps({k:v for k,v in summary.items() if k not in ("stability","matched_pairs","costs","limitations")}),flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["prepare","measure","analyze"])
    parser.add_argument("--output",type=Path,required=True)
    arguments=parser.parse_args()
    globals()[arguments.stage](arguments.output.resolve())
