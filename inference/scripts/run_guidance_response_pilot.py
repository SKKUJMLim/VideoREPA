"""Isolate guidance timing, repetition and magnitude on two VideoPhy prompts."""
import argparse
import fcntl
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from run_checked_comparison import ROOT, PYTHON, sha, write

VARIANTS = [
    ("baseline", [], .01),
    ("late45", [45], .01),
    ("earlier30", [30], .01),
    ("repeat30_40", [30, 40], .01),
    ("stronger30", [30], .03),
]


def prepare(batch):
    from transformers import AutoTokenizer
    source = ROOT / "inference/videophy_detailed.txt"
    short = (ROOT / "inference/videophy.txt").read_text().splitlines()
    detailed = source.read_text().splitlines()
    tokenizer = AutoTokenizer.from_pretrained(ROOT / "ckpt/cogvideox-2b/tokenizer", local_files_only=True)
    scenes = []
    for name, caption in [("Domino chain", "Dominoes toppling one after another on the table."),
                          ("Wringing wet cloth", "Hands wring out water from a soaked cloth.")]:
        matches = [i for i, text in enumerate(short) if text == caption]
        if len(matches) != 1 or len(short) != len(detailed):
            raise ValueError("Ambiguous prompt mapping")
        i = matches[0]
        prompt = detailed[i]
        tokens = len(tokenizer(prompt).input_ids)
        if tokens > 226:
            raise ValueError("Prompt exceeds token limit")
        scenes.append(dict(name=name, prompt=prompt, line_1based=i+1, tokens=tokens))
    batch.mkdir(parents=True, exist_ok=False)
    (batch / "prompts.txt").write_text("\n".join(s["prompt"] for s in scenes)+"\n")
    baseline = json.loads((ROOT / "inference/configs/cogvideox_2b_baseline.json").read_text())
    baseline.update(prompts_file=str(batch / "prompts.txt"), prompt_protocol="videophy_detailed_exact_v1")
    write(batch / "baseline_config.json", baseline)
    physics = json.loads((ROOT / "runs/checked-rollout-diverse-detailed-20261118/physics_config.json").read_text())
    for name, steps, strength in VARIANTS:
        write(batch / f"{name}_physics.json", dict(physics, guidance_steps=steps, strength=strength))
    sources = ["inference/cogvideox_baseline.py", "inference/checked_rollout_guidance.py",
               "inference/cogvideo_rollout_guidance.py", "inference/physics_guidance.py",
               "inference/reference/cogvideo_guidance.py", "inference/scripts/run_guidance_response_pilot.py",
               "inference/scripts/run_checked_comparison.py", "inference/scripts/compare_bounce_pair.py"]
    write(batch / "experiment.json", dict(scenes=scenes, variants=VARIANTS, physical_gpu=0, seed=42,
        generator="CogVideoX-2B development", source=str(source), source_sha256=sha(source),
        source_hashes={p: sha(ROOT / p) for p in sources},
        file_hashes={p.name: sha(p) for p in batch.iterdir()},
        hypotheses=["Earlier intervention may change dynamics more than a late intervention.",
                    "Repeated intervention may increase change; compare against earlier30.",
                    "Larger intervention may increase change or damage; compare against earlier30."],
        limitations=["Exploratory two-prompt one-seed study, not an efficacy benchmark.",
                     "Acceptance measures sensitivity, not physics or visual quality.",
                     "Variants have different compute costs; report runtime and memory.",
                     "Zero accepted updates are retained, not forced or discarded."] ))


def compare(batch, scene_index, experiment):
    import numpy as np
    from compare_bounce_pair import load_run
    inputs, rows, reference = [], [], None
    folder = batch / f"scene_{scene_index:02d}"
    for name, steps, strength in experiment["variants"]:
        manifest, video, frames = load_run(folder / name)
        if manifest["cuda_visible_devices"] != "0":
            raise ValueError("Unexpected GPU")
        if reference is None:
            reference = manifest, frames
        for key in ("prompts", "config", "checkpoint_source", "dtype", "offload", "runner_sha256", "scheduler_config", "gpu_memory_fraction"):
            if manifest[key] != reference[0][key]:
                raise ValueError(f"Mismatched comparison: {key}")
        sample = manifest["samples"][0]
        decisions = []
        if name != "baseline":
            decisions = [json.loads(line) for line in (folder/name/sample["guidance_log"]).read_text().splitlines()]
            if [d["step_index"] for d in decisions] != steps:
                raise ValueError("Unexpected guidance steps")
        diff = np.abs(frames.astype(np.float32)-reference[1].astype(np.float32))
        rows.append(dict(variant=name, pixel_mae=float(diff.mean()), per_frame_mae=diff.mean((1,2,3)).tolist(),
                         exact_decoded_match=bool(np.array_equal(frames, reference[1])),
                         accepted_steps=sum(d["status"]=="applied" for d in decisions), decisions=decisions,
                         seconds=sample["generation_seconds"], peak_allocated_bytes=sample["peak_allocated_bytes"]))
        inputs.append(video)
    filters = []
    for i, (name, _, _) in enumerate(experiment["variants"]):
        filters.append(f"[{i}:v]scale=432:288,pad=iw:ih+40:0:40:color=black,drawtext=text='{name}':fontcolor=white:fontsize=18:x=8:y=10[v{i}]")
    filters.append("".join(f"[v{i}]" for i in range(len(inputs)))+f"hstack=inputs={len(inputs)}[v]")
    output = batch / f"scene_{scene_index:02d}_comparison.mp4"
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-n", "-filter_complex_threads", "1"]
    for video in inputs:
        cmd.extend(["-i", str(video)])
    cmd.extend(["-filter_complex", ";".join(filters), "-map", "[v]", "-an", "-c:v", "libx264", "-threads", "2",
                "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output)])
    subprocess.run(cmd, check=True)
    probe = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
        "-show_entries", "stream=width,height,avg_frame_rate,nb_read_frames", "-of", "json", str(output)], text=True))["streams"][0]
    if (probe["width"],probe["height"],probe["avg_frame_rate"],int(probe["nb_read_frames"])) != (2160,328,"8/1",49):
        raise ValueError("Invalid comparison video")
    write(batch / f"scene_{scene_index:02d}_results.json", dict(scene=experiment["scenes"][scene_index-1],
          results=rows, comparison_sha256=sha(output), caveat="Pixel change is not physical improvement."))


def run(batch):
    experiment = json.loads((batch / "experiment.json").read_text())
    for path, digest in experiment["source_hashes"].items():
        if sha(ROOT/path) != digest:
            raise ValueError(f"Pinned source changed: {path}")
    for path, digest in experiment["file_hashes"].items():
        if sha(batch/path) != digest:
            raise ValueError(f"Pinned input changed: {path}")
    if (batch / "status.json").exists():
        raise FileExistsError("Batch already started")
    status = dict(state="starting", completed_videos=0, total_videos=10, physical_gpu=0)
    def update(state, **kwargs):
        status.update(state=state, updated_utc=datetime.now(timezone.utc).isoformat(), **kwargs)
        write(batch / "status.json", status)
        print(json.dumps(status), flush=True)
    child = None
    try:
        with (ROOT.parent / ".gpu0-research.lock").open("a") as lock:
            update("waiting_for_project_lock")
            fcntl.flock(lock, fcntl.LOCK_EX)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", CUDA_DEVICE_ORDER="PCI_BUS_ID", OMP_NUM_THREADS="4",
                       OPENBLAS_NUM_THREADS="4", TOKENIZERS_PARALLELISM="false")
            for i, scene in enumerate(experiment["scenes"], 1):
                for name, steps, strength in experiment["variants"]:
                    while True:
                        free = int(subprocess.check_output(["nvidia-smi", "--id=0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True).strip())
                        if free >= 17*1024:
                            break
                        update("waiting_for_memory", free_mib=free)
                        time.sleep(15)
                    log = batch / f"scene_{i:02d}_{name}.log"
                    cmd = [str(PYTHON), "-u", str(ROOT/"inference/cogvideox_baseline.py"), "--config", str(batch/"baseline_config.json"),
                           "--physics-config", str(batch/f"{name}_physics.json"), "--prompt", scene["prompt"],
                           "--method", "baseline" if name=="baseline" else "checked-rollout", "--device", "cuda:0",
                           "--world-device", "cuda:0", "--gpu-memory-fraction", "0.65", "--seeds", "42", "--offload", "model",
                           "--output-dir", str(batch/f"scene_{i:02d}"/name)]
                    with log.open("x") as stream:
                        child = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),))
                        update("generating", active_scene=scene["name"], active_variant=name, child_pid=child.pid, log=str(log))
                        returncode = child.wait()
                    child = None
                    if returncode:
                        raise RuntimeError(f"Generation failed: {log}")
                    status["completed_videos"] += 1
                    update("generated", child_pid=None)
                update("comparing")
                compare(batch, i, experiment)
        update("complete", active_scene=None, active_variant=None)
    except BaseException as exc:
        if child is not None and child.poll() is None:
            child.terminate()
            child.wait(timeout=30)
        update("failed", error=repr(exc), child_pid=None)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "run"))
    parser.add_argument("--batch", type=Path, required=True)
    args = parser.parse_args()
    globals()[args.stage](args.batch.resolve())
