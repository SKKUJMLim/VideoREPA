"""Queue four fixed-seed bounce comparisons after Project 1 releases its queue.

Run with --dry-run to inspect the plan without GPU access or creating a batch.
Idle checks do not reserve GPUs against unrelated processes.
"""

import argparse
import fcntl
import hashlib
import json
import os
import shlex
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PROJECT1 = ROOT.parent / "physical-aware-vace"
TRAINING_STATUS = PROJECT1 / "results/restarted_bilevel_can100_inner3_policy224/status.json"
PIPELINE_STATUS = PROJECT1 / "logs/can_inner3_corrected_status.json"
BATCH_ROOT = ROOT / "runs/bounce-comparison"
PROMPT = ROOT / "inference/prompts/physics_bounce_v1.txt"
CASES = (
    ("baseline", None, None),
    ("event_default", 0.005, [30, 40]),
    ("event_stronger", 0.02, [30, 40]),
    ("event_more_frequent", 0.005, [20, 25, 30, 35, 40, 45]),
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_inputs():
    config = read_json(ROOT / "inference/configs/cogvideox_2b_baseline.json")
    physics = read_json(ROOT / "inference/configs/physics_guidance.json")
    fixed = {"height": 480, "width": 720, "num_frames": 49, "num_inference_steps": 50,
             "guidance_scale": 6.0, "use_dynamic_cfg": False, "fps": 8, "seeds": [42]}
    if any(config.get(key) != value for key, value in fixed.items()):
        raise ValueError("Baseline configuration differs from the fixed comparison protocol")
    fixed_physics = {"world_frames": 16, "crop_size": 256, "guidance_steps": [30, 40],
                     "strength": 0.005, "decode_scale": 0.5, "difference_epsilon": 0.01,
                     "difference_probes": 1, "probe_seed": 12345, "energy_reduction": "global",
                     "boundary_radius": 1, "top_k": 2, "nms_radius": 1, "temporal_sigma": 1.0,
                     "minimum_event_score": 0.0, "backward_scale": 1.0}
    if any(physics.get(key) != value for key, value in fixed_physics.items()):
        raise ValueError("Physics configuration differs from the fixed comparison protocol")
    for payload, keys in ((config, ("model_id", "revision", "model_path")),
                          (physics, ("world_source", "world_revision", "world_checkpoint"))):
        if any(not isinstance(payload.get(key), str) or not payload[key] for key in keys):
            raise ValueError("Missing model or encoder configuration")
    prompts = [line.strip() for line in PROMPT.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(prompts) != 1:
        raise ValueError("The bounce comparison requires exactly one nonempty prompt")
    return config, physics, prompts


def upstream_ready(training, pipeline):
    expected = {"updates_requested": 80, "first_step": 47, "last_step": 126, "physical_gpu": "1"}
    if any(training.get(key) != value for key, value in expected.items()):
        raise ValueError("Project 1 training status describes a different run")
    count = training.get("updates_completed")
    if type(count) is not int or not 0 <= count <= 80:
        raise ValueError("Invalid Project 1 completed-update count")
    for name, payload in (("training", training), ("pipeline", pipeline)):
        if payload.get("state") not in ("running", "complete"):
            raise RuntimeError(f"Project 1 {name} is failed or unknown: {payload.get('state')!r}")
    if training["state"] == "complete" and (count != 80 or "active_step" not in training or training["active_step"] is not None):
        raise ValueError("Project 1 training completion is inconsistent")
    if pipeline["state"] == "complete":
        if "active" not in pipeline or pipeline["active"] is not None or pipeline.get("pending") != []:
            raise ValueError("Project 1 pipeline completion is inconsistent")
        if training["state"] != "complete":
            raise ValueError("Project 1 pipeline completed before its training")
    return training["state"] == pipeline["state"] == "complete"


def gpu_state():
    result = subprocess.run(
        ["nvidia-smi", "--id=1,0", "--query-gpu=index,uuid,memory.used,utilization.gpu",
         "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True, timeout=15,
    )
    devices = {}
    for line in result.stdout.strip().splitlines():
        index, uuid, memory, utilization = (part.strip() for part in line.split(","))
        devices[int(index)] = {"uuid": uuid, "memory_mib": int(memory), "utilization_percent": int(utilization)}
    if set(devices) != {0, 1}:
        raise RuntimeError("Both physical GPU 1 and physical GPU 0 must be visible")
    return devices


def build_cases(python, batch):
    common = [str(python), "-u", str(ROOT / "inference/cogvideox_baseline.py"),
              "--config", str(batch / "baseline_config.json"),
              "--physics-config", str(batch / "physics_config.json"),
              "--prompts-file", str(batch / "prompt.txt"), "--seeds", "42",
              "--device", "cuda:0", "--world-device", "cuda:1", "--offload", "model"]
    cases = []
    for name, strength, steps in CASES:
        command = common + ["--method", "baseline" if strength is None else "event-guidance",
                            "--output-dir", str(batch / name)]
        if strength is not None:
            command += ["--physics-strength", str(strength), "--guidance-steps", *map(str, steps)]
        cases.append({"name": name, "strength": strength, "guidance_steps": steps, "command": command})
    return cases


def validate_result(batch, case, config, physics, prompts):
    directory = batch / case["name"]
    manifest = read_json(directory / "manifest.json")
    method = "original_cogvideox_2b" if case["strength"] is None else "event-guidance"
    if (manifest.get("status"), manifest.get("method"), manifest.get("prompts")) != ("complete", method, prompts):
        raise RuntimeError(f"Incomplete or mismatched manifest for {case['name']}")
    expected_config = dict(config, prompts_file=str(batch / "prompt.txt"), prompt_protocol="custom_file_exact")
    if manifest.get("config") != expected_config or manifest.get("cuda_visible_devices") != "1,0":
        raise RuntimeError(f"Generation settings mismatch for {case['name']}")
    if case["strength"] is not None:
        expected_physics = dict(physics, strength=case["strength"], guidance_steps=case["guidance_steps"])
        if manifest.get("physics", {}).get("config") != expected_physics:
            raise RuntimeError(f"Physics settings mismatch for {case['name']}")
    samples = manifest.get("samples", [])
    if len(samples) != 1 or (samples[0].get("seed"), samples[0].get("num_frames")) != (42, 49):
        raise RuntimeError(f"Missing expected sample for {case['name']}")
    video = directory / "prompt_000_seed_42.mp4"
    if samples[0].get("file") != video.name or not video.is_file():
        raise RuntimeError(f"Missing video for {case['name']}")
    if hashlib.sha256(video.read_bytes()).hexdigest() != samples[0].get("sha256"):
        raise RuntimeError(f"Video checksum mismatch for {case['name']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--python", type=Path, default=ROOT / "T2V_cogvideox/bin/python")
    args = parser.parse_args()
    python = args.python.absolute()
    if not python.is_file() or not os.access(python, os.X_OK):
        parser.error("--python must name an executable Python interpreter")
    config, physics, prompts = load_inputs()
    plan = {"training_status": str(TRAINING_STATUS), "pipeline_status": str(PIPELINE_STATUS),
            "conditions": "Exact 80/80 training complete; outer pipeline complete, active=null, pending=[]; both GPUs idle",
            "poll_seconds": 30, "gpu_idle_limits": {"memory_mib": 1024, "utilization_percent": 5},
            "cuda_visible_devices": "1,0", "prompt": prompts[0],
            "notice": "Idle checks do not reserve GPUs against unrelated processes."}
    if args.dry_run:
        training, pipeline = read_json(TRAINING_STATUS), read_json(PIPELINE_STATUS)
        plan["upstream_ready_now"] = upstream_ready(training, pipeline)
        plan["training_now"] = training
        plan["pipeline_now"] = pipeline
        plan["cases"] = build_cases(python, BATCH_ROOT / "DRY_RUN_BATCH")
        print(json.dumps(plan, indent=2))
        return

    BATCH_ROOT.mkdir(parents=True, exist_ok=True)
    with (BATCH_ROOT / ".queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        batch = BATCH_ROOT / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        batch.mkdir(exist_ok=False)
        write_json(batch / "baseline_config.json", config)
        write_json(batch / "physics_config.json", physics)
        (batch / "prompt.txt").write_text(prompts[0] + "\n", encoding="utf-8")
        cases = build_cases(python, batch)
        status = dict(plan, cases=cases, completed=[], active=None, manager_pid=os.getpid())

        def update(state, **fields):
            status.update(state=state, updated_at_utc=datetime.now(timezone.utc).isoformat(), **fields)
            write_json(batch / "status.json", status)

        try:
            update("preflight")
            print(f"Queue status: {batch / 'status.json'}", flush=True)
            update("waiting_for_project1", gpus=gpu_state())  # Verify visibility before waiting.
            for case in cases:
                while True:
                    if not upstream_ready(read_json(TRAINING_STATUS), read_json(PIPELINE_STATUS)):
                        update("waiting_for_project1")
                    else:
                        devices = gpu_state()
                        update("waiting_for_gpus", gpus=devices)
                        if all(gpu["memory_mib"] <= 1024 and gpu["utilization_percent"] <= 5
                               for gpu in devices.values()):
                            break
                    time.sleep(30)
                update("running", active=case["name"])
                print(f"Starting {case['name']}: {shlex.join(case['command'])}", flush=True)
                env = dict(os.environ, CUDA_VISIBLE_DEVICES="1,0", CUDA_DEVICE_ORDER="PCI_BUS_ID", PYTHONUNBUFFERED="1")
                with (batch / f"{case['name']}.log").open("w") as stream:
                    subprocess.run(case["command"], cwd=ROOT, env=env, stdout=stream,
                                   stderr=subprocess.STDOUT, check=True)
                validate_result(batch, case, config, physics, prompts)
                status["completed"].append(case["name"])
                update("between_cases", active=None)
            update("complete")
            print(f"Comparison complete: {batch}", flush=True)
        except KeyboardInterrupt:
            update("interrupted", error="KeyboardInterrupt")
            raise
        except Exception as error:
            update("failed", error=f"{type(error).__name__}: {error}")
            raise


if __name__ == "__main__":
    main()
