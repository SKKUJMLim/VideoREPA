"""Generate or resume a three-method prompt batch on one selected physical GPU."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
PYTHON = ROOT / "T2V_cogvideox/bin/python"
METHODS = ("baseline", "global-guidance", "event-guidance")


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def available_gib():
    fields = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    return int(fields["MemAvailable"].split()[0]) / 1024**2


def gpu_uuid(index=2):
    result = subprocess.run(["nvidia-smi", f"--id={index}", "--query-gpu=uuid", "--format=csv,noheader"],
                            capture_output=True, text=True, check=True, timeout=15)
    value = result.stdout.strip()
    if not value.startswith("GPU-") or "\n" in value:
        raise ValueError(f"Expected exactly one physical GPU {index} UUID")
    return value


def gpu_processes(uuid):
    result = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
                            capture_output=True, text=True, check=True, timeout=15)
    return [row for row in result.stdout.splitlines() if row.split(",")[0].strip() == uuid]


def completed_run(batch, output, prompt, method):
    """Reuse only completed, hash-verified samples matching the frozen experiment."""
    path = output / "manifest.json"
    if not path.exists() or json.loads(path.read_text()).get("status") != "complete":
        return None
    from compare_bounce_pair import load_run
    manifest, video, _ = load_run(output)
    config = json.loads((batch / "baseline_config.json").read_text())
    config.update(prompt_protocol="custom_prompt_exact", seeds=[42])
    expected_method = "original_cogvideox_2b" if method == "baseline" else method
    if (manifest["config"] != config or manifest["prompts"] != [prompt]
            or manifest["method"] != expected_method
            or manifest["runner_sha256"] != hashlib.sha256((ROOT / "inference/cogvideox_baseline.py").read_bytes()).hexdigest()):
        raise ValueError(f"Completed run differs from requested experiment: {output}")
    if method != "baseline":
        if (manifest["physics"]["config"] != json.loads((batch / "physics_config.json").read_text())
                or manifest["physics"]["guidance_source_sha256"] != hashlib.sha256((ROOT / "inference/physics_guidance.py").read_bytes()).hexdigest()):
            raise ValueError(f"Completed guidance settings/source differ: {output}")
        if method == "cogvideo-rollout":
            for key, name in (("adapter_sha256", "cogvideo_rollout_guidance.py"),
                              ("reference_sha256", "reference/cogvideo_guidance.py")):
                if manifest["physics"].get(key) != hashlib.sha256((ROOT / "inference" / name).read_bytes()).hexdigest():
                    raise ValueError(f"Completed reference implementation differs: {output}")
    return video


def compare(batch, prompt_index):
    import cv2
    import numpy as np
    from compare_bounce_pair import load_run

    cv2.setNumThreads(1)
    runs = [load_run(batch / f"prompt_{prompt_index:02d}" / method) for method in METHODS]
    base = runs[0][0]
    for method, (manifest, _, _) in zip(METHODS, runs):
        expected = "original_cogvideox_2b" if method == "baseline" else method
        if manifest["method"] != expected:
            raise ValueError("Method mismatch")
        for key in ("config", "prompts", "checkpoint_source", "dtype", "offload", "runner_sha256"):
            if manifest[key] != base[key]:
                raise ValueError(f"Comparison settings differ: {key}")
        scheduler = {k: v for k, v in manifest["scheduler_config"].items() if k != "_class_name"}
        if scheduler != {k: v for k, v in base["scheduler_config"].items() if k != "_class_name"}:
            raise ValueError("Scheduler settings differ")
    if runs[1][0]["physics"] != runs[2][0]["physics"]:
        raise ValueError("Guidance configuration/provenance differs")
    metrics = {}
    for a, b in ((0, 1), (0, 2), (1, 2)):
        diff = runs[a][2].astype(np.float32) - runs[b][2].astype(np.float32)
        mse = float(np.square(diff).mean())
        metrics[f"{METHODS[a]}_vs_{METHODS[b]}"] = {
            "mae_rgb_0_to_255": float(np.abs(diff).mean()),
            "psnr_db": None if mse == 0 else float(10 * np.log10(255**2 / mse)),
        }
    target = batch / f"comparison_prompt_{prompt_index:02d}.mp4"
    filters = []
    labels = ("CogVideoX-2B baseline", "Global physics guidance", "Event-guidance")
    for i, label in enumerate(labels):
        filters.append(f"[{i}:v]pad=iw:ih+40:0:40:color=black,drawtext=text='{label}':fontcolor=white:fontsize=22:x=12:y=9[v{i}]")
    filters.append("[v0][v1][v2]hstack=inputs=3[v]")
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-n", "-filter_complex_threads", "1"]
    for _, video, _ in runs:
        command += ["-i", str(video)]
    command += ["-filter_complex", ";".join(filters), "-map", "[v]", "-an", "-c:v", "libx264",
                "-threads", "2", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(target)]
    subprocess.run(command, check=True)
    probe = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
        "-show_entries", "stream=width,height,avg_frame_rate,nb_read_frames", "-of", "json", str(target)],
        check=True, capture_output=True, text=True).stdout)["streams"][0]
    if (probe["width"], probe["height"], probe["avg_frame_rate"], int(probe["nb_read_frames"])) != (2160, 520, "8/1", 49):
        raise ValueError("Comparison export failed verification")
    write_json(batch / f"comparison_prompt_{prompt_index:02d}.json", {
        "status": "complete", "prompt": base["prompts"][0], "methods_left_to_right": list(METHODS),
        "matched_settings_and_video_hashes_verified": True, "pixel_metrics": metrics,
        "caveat": "Pixel differences do not measure physical correctness.", "video_probe": probe,
        "comparison_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=2, choices=(0, 1, 2, 3))
    parser.add_argument("--resume", action="store_true", help="Validate and retain complete samples; archive incomplete attempts")
    parser.add_argument("--methods", nargs="+", choices=METHODS + ("cogvideo-rollout",), default=list(METHODS))
    parser.add_argument("--prompt-indices", nargs="+", type=int, help="One-based subset; default all prompts")
    args = parser.parse_args()
    batch = args.batch.resolve()
    prompts = (batch / "prompts.txt").read_text().splitlines()
    if not prompts or any(not p.strip() for p in prompts):
        raise ValueError("Expected one or more nonempty prompts, one per line")
    indices = args.prompt_indices or list(range(1, len(prompts) + 1))
    if (len(set(indices)) != len(indices) or any(i < 1 or i > len(prompts) for i in indices)
            or len(set(args.methods)) != len(args.methods)):
        raise ValueError("Prompt indices and methods must be unique and indices in range")
    with (batch / ".runner.lock").open("a") as instance:
        fcntl.flock(instance, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (batch / "status.json").exists() and not args.resume:
            raise FileExistsError("Batch has already been started")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        if args.resume and (batch / "status.json").exists():
            write_json(batch / f"status_before_resume_{stamp}.json", json.loads((batch / "status.json").read_text()))
        uuid = gpu_uuid(args.gpu)
        state = {"manager_pid": os.getpid(), "physical_gpu": args.gpu, "gpu_uuid": uuid,
                 "total_videos": len(indices) * len(args.methods), "completed_videos": 0, "completed": [],
                 "requested_prompt_indices": indices, "requested_methods": args.methods}

        def status(value, **fields):
            state.update(state=value, updated_at_utc=datetime.now(timezone.utc).isoformat(), **fields)
            write_json(batch / "status.json", state)
            print(json.dumps(state), flush=True)

        env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, CUDA_DEVICE_ORDER="PCI_BUS_ID",
                   OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", TOKENIZERS_PARALLELISM="false")
        try:
            with (ROOT.parent / f".gpu{args.gpu}-research.lock").open("a") as gpu_lock:
                status("waiting_for_gpu_lock")
                fcntl.flock(gpu_lock, fcntl.LOCK_EX)
                for index in indices:
                    prompt = prompts[index - 1]
                    for method in args.methods:
                        output = batch / f"prompt_{index:02d}" / method
                        log_path = batch / f"prompt_{index:02d}_{method}.log"
                        if args.resume:
                            video = completed_run(batch, output, prompt, method)
                            if video is not None:
                                state["completed"].append(str(video))
                                status("resuming", completed_videos=len(state["completed"]), child_pid=None)
                                continue
                            if output.exists() or log_path.exists():
                                archive = batch / "interrupted" / stamp / f"prompt_{index:02d}"
                                archive.mkdir(parents=True, exist_ok=True)
                                if output.exists():
                                    output.rename(archive / method)
                                if log_path.exists():
                                    log_path.rename(archive / log_path.name)
                        required_host = 32 if method == "baseline" else 190
                        while gpu_processes(uuid) or available_gib() < required_host:
                            status("waiting_for_resources", active_prompt=index, active_method=method,
                                   available_host_gib=available_gib(), required_host_gib=required_host,
                                   gpu_processes=gpu_processes(uuid))
                            time.sleep(15)
                        command = [str(PYTHON), "-u", str(ROOT / "inference/cogvideox_baseline.py"),
                            "--config", str(batch / "baseline_config.json"), "--physics-config", str(batch / "physics_config.json"),
                            "--prompt", prompt, "--method", method, "--device", "cuda:0", "--world-device", "cuda:0",
                            "--seeds", "42", "--offload", "model", "--output-dir", str(output)]
                        with log_path.open("x") as log:
                            child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log,
                                stderr=subprocess.STDOUT, pass_fds=(gpu_lock.fileno(),))
                            status("generating", active_prompt=index, active_method=method,
                                   child_pid=child.pid, log=str(log_path))
                            try:
                                while child.poll() is None:
                                    if available_gib() < 16:
                                        raise MemoryError("Stopping this experiment to protect shared host memory")
                                    time.sleep(10)
                                if child.returncode:
                                    raise RuntimeError(f"{method} prompt {index} failed: exit {child.returncode}; see {log_path}")
                            finally:
                                if child.poll() is None:
                                    child.terminate()
                                    try:
                                        child.wait(timeout=30)
                                    except subprocess.TimeoutExpired:
                                        child.kill()
                                        child.wait()
                        manifest = json.loads((output / "manifest.json").read_text())
                        if manifest["status"] != "complete" or manifest["cuda_visible_devices"] != uuid:
                            raise ValueError("Generation incomplete or GPU isolation mismatch")
                        state["completed"].append(str(output / manifest["samples"][0]["file"]))
                        status("generated", completed_videos=len(state["completed"]), child_pid=None)
                    if set(args.methods) != set(METHODS):
                        continue
                    status("comparing", active_prompt=index, active_method=None)
                    report_path = batch / f"comparison_prompt_{index:02d}.json"
                    video_path = batch / f"comparison_prompt_{index:02d}.mp4"
                    if args.resume and report_path.exists():
                        report = json.loads(report_path.read_text())
                        if (report["status"] != "complete" or report["prompt"] != prompt
                                or hashlib.sha256(video_path.read_bytes()).hexdigest() != report["comparison_sha256"]):
                            raise ValueError("Existing comparison failed verification")
                    else:
                        if args.resume and video_path.exists():
                            archive = batch / "interrupted" / stamp
                            archive.mkdir(parents=True, exist_ok=True)
                            video_path.rename(archive / video_path.name)
                        compare(batch, index)
            status("complete", active_prompt=None, active_method=None)
        except BaseException as error:
            status("failed", error=f"{type(error).__name__}: {error}")
            raise


if __name__ == "__main__":
    main()
