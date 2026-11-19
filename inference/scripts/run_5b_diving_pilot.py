"""CogVideoX-5B pilot: baseline screening first, then approved guidance sweeps."""
import argparse
import fcntl
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from run_guidance_response_pilot import VARIANTS, compare
from run_checked_comparison import ROOT, PYTHON, sha, write


def prepare(batch, variant_names=None):
    from transformers import AutoTokenizer
    config_path = ROOT / "inference/configs/cogvideox_5b_baseline.json"
    config = json.loads(config_path.read_text())
    source = ROOT / config["prompts_file"]
    prompts = source.read_text().splitlines()
    if len(prompts) != 2:
        raise ValueError("Expected both user-supplied diving prompts")
    tokenizer = AutoTokenizer.from_pretrained(ROOT/config["model_path"]/"tokenizer", local_files_only=True)
    scenes = []
    for i, (name, prompt) in enumerate(zip(("Diver with sharp splash", "Headfirst dive with minimal splash"), prompts), 1):
        count = len(tokenizer(prompt).input_ids)
        if count > 226:
            raise ValueError("Prompt would be truncated")
        scenes.append(dict(name=name, prompt=prompt, tokens=count, line_1based=i,
                           provenance="Exact user prompt, 2026-11-19"))
    batch.mkdir(parents=True, exist_ok=False)
    (batch/"prompts.txt").write_bytes(source.read_bytes())
    config["prompts_file"] = str(batch/"prompts.txt")
    write(batch/"baseline_config.json", config)
    physics = json.loads((ROOT/"inference/configs/checked_rollout_pooled.json").read_text())
    variants = [v for v in VARIANTS if variant_names is None or v[0] in variant_names]
    if not variants or variants[0][0] != "baseline" or len(variants) < 2:
        raise ValueError("Select baseline and at least one guidance variant")
    for name, steps, strength in variants:
        write(batch/f"{name}_physics.json", dict(physics, guidance_steps=steps, strength=strength))
    sources = ["inference/cogvideox_baseline.py", "inference/checked_rollout_guidance.py",
               "inference/cogvideo_rollout_guidance.py", "inference/physics_guidance.py",
               "inference/reference/cogvideo_guidance.py", "inference/scripts/run_guidance_response_pilot.py",
               "inference/scripts/run_checked_comparison.py", "inference/scripts/compare_bounce_pair.py",
               "inference/scripts/run_5b_diving_pilot.py"]
    write(batch/"experiment.json", dict(generator="CogVideoX-5B", dtype="bfloat16", physical_gpu=0,
        seed=42, scenes=scenes, variants=variants, source=str(source), source_sha256=sha(source),
        source_hashes={p:sha(ROOT/p) for p in sources}, file_hashes={p.name:sha(p) for p in batch.iterdir()},
        baseline_review_required=True, gpu_memory_fraction=.75,
        limitations=["Two prompts and one seed; exploratory, not a benchmark.",
                     "5B uses BF16; historical 2B used FP16, so comparisons are not a pure parameter-count ablation.",
                     "Pixel differences and lower sensitivity do not establish better physics.",
                     "Different variants use different computation; report timings."] ))


def contact_sheet(directory):
    import cv2
    import numpy as np
    from compare_bounce_pair import load_run
    cv2.setNumThreads(1)
    manifest, video, frames = load_run(directory)
    if manifest["method"] != "original_cogvideox_5b" or manifest["dtype"] != "bfloat16":
        raise ValueError("Expected a true BF16 5B baseline")
    tiles = []
    for i, frame in enumerate(frames):
        tile = cv2.resize(frame, (288,192), interpolation=cv2.INTER_AREA)
        cv2.putText(tile, str(i), (5,18), cv2.FONT_HERSHEY_SIMPLEX, .5, (255,255,255), 1)
        tiles.append(tile)
    sheet = np.concatenate([np.concatenate(tiles[i:i+7],axis=1) for i in range(0,49,7)],axis=0)
    if not cv2.imwrite(str(directory/"all_frames.jpg"), sheet):
        raise RuntimeError("Failed to write baseline contact sheet")


def run(batch, phase):
    exp = json.loads((batch/"experiment.json").read_text())
    for name, digest in exp["source_hashes"].items():
        if sha(ROOT/name) != digest:
            raise ValueError(f"Pinned source changed: {name}")
    for name, digest in exp["file_hashes"].items():
        if sha(batch/name) != digest:
            raise ValueError(f"Pinned config changed: {name}")
    approved = set(range(1,3))
    if phase == "guidance":
        baseline_status = json.loads((batch/"baseline_status.json").read_text())
        if baseline_status["state"] != "complete":
            raise ValueError("Baselines must complete before guidance")
        review = json.loads((batch/"baseline_review.json").read_text())
        approved = {row["scene_index"] for row in review["scenes"] if row["proceed_to_guidance"]}
        if not approved or not approved.issubset({1,2}):
            raise ValueError("No valid baseline passed the scene-quality review")
        for row in review["scenes"]:
            path = batch/f"scene_{row['scene_index']:02d}"/"baseline"/"prompt_000_seed_42.mp4"
            if row["baseline_sha256"] != sha(path):
                raise ValueError("Baseline review refers to a different video")
    variants = [v for v in exp["variants"] if (v[0]=="baseline") == (phase=="baseline")]
    state_path = batch/f"{phase}_status.json"
    if state_path.exists():
        raise FileExistsError("Phase already started; inspect before retrying")
    status = dict(phase=phase, state="starting", completed_videos=0, total_videos=len(approved)*len(variants), physical_gpu=0)
    def update(state, **fields):
        status.update(state=state, updated_utc=datetime.now(timezone.utc).isoformat(), **fields)
        write(state_path,status)
        print(json.dumps(status),flush=True)
    child = None
    try:
        with (ROOT.parent/".gpu0-research.lock").open("a") as lock:
            update("waiting_for_project_lock")
            fcntl.flock(lock,fcntl.LOCK_EX)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", CUDA_DEVICE_ORDER="PCI_BUS_ID", OMP_NUM_THREADS="4",
                       OPENBLAS_NUM_THREADS="4", TOKENIZERS_PARALLELISM="false")
            for i, scene in enumerate(exp["scenes"],1):
                if i not in approved:
                    continue
                for name, steps, strength in variants:
                    while True:
                        free = int(subprocess.check_output(["nvidia-smi","--id=0","--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True).strip())
                        if free >= 18*1024:
                            break
                        update("waiting_for_memory",free_mib=free)
                        time.sleep(15)
                    output = batch/f"scene_{i:02d}"/name
                    cmd = [str(PYTHON),"-u",str(ROOT/"inference/cogvideox_baseline.py"),"--config",str(batch/"baseline_config.json"),
                           "--physics-config",str(batch/f"{name}_physics.json"),"--prompt",scene["prompt"],
                           "--method","baseline" if name=="baseline" else "checked-rollout", "--device","cuda:0",
                           "--world-device","cuda:0","--gpu-memory-fraction",str(exp["gpu_memory_fraction"]),"--seeds","42",
                           "--offload","model","--output-dir",str(output)]
                    log = batch/f"scene_{i:02d}_{name}.log"
                    with log.open("x") as stream:
                        child = subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,pass_fds=(lock.fileno(),))
                        update("generating",active_scene=scene["name"],active_variant=name,child_pid=child.pid,log=str(log))
                        code = child.wait()
                    child = None
                    if code:
                        raise RuntimeError(f"Generation failed: {log}")
                    status["completed_videos"] += 1
                    update("generated",child_pid=None)
                    if phase == "baseline":
                        contact_sheet(output)
                if phase == "guidance":
                    compare(batch,i,exp)
        update("complete",active_scene=None,active_variant=None)
    except BaseException as exc:
        if child is not None and child.poll() is None:
            child.terminate()
            child.wait(timeout=30)
        update("failed",error=repr(exc),child_pid=None)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("prepare","baseline","guidance"))
    parser.add_argument("--batch",type=Path,required=True)
    parser.add_argument("--variants",nargs="+",choices=[v[0] for v in VARIANTS])
    args = parser.parse_args()
    batch = args.batch.resolve()
    if args.stage == "prepare":
        prepare(batch,args.variants)
    else:
        run(batch,args.stage)
