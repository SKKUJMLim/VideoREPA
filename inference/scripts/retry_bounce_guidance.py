"""Run one bounce guidance retry with a GPU 1 lock shared by both research projects."""

import argparse
import fcntl
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
LOCK = ROOT.parent / ".gpu1-research.lock"
PYTHON = ROOT / "T2V_cogvideox/bin/python"


def read_json(path):
    return json.loads(path.read_text())


def gpu_processes():
    devices = subprocess.run(
        ["nvidia-smi", "--id=1,2", "--query-gpu=index,uuid", "--format=csv,noheader"],
        check=True, capture_output=True, text=True, timeout=15,
    )
    mapping = {int(row.split(",")[0]): row.split(",")[1].strip()
               for row in devices.stdout.strip().splitlines()}
    if set(mapping) != {1, 2}:
        raise RuntimeError("Expected physical GPUs 1 and 2")
    processes = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
        check=True, capture_output=True, text=True, timeout=15,
    )
    return [row.strip() for row in processes.stdout.splitlines()
            if row.split(",")[0].strip() in mapping.values()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    args = parser.parse_args()
    batch = args.batch.resolve()
    instance_lock = (batch / ".retry.lock").open("a")
    fcntl.flock(instance_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    output = batch / "event_stronger_retry_01"
    comparison = batch / "comparison_retry_01"
    base = read_json(batch / "baseline/manifest.json")
    failed = read_json(batch / "event_stronger/manifest.json")
    if base["status"] != "complete" or base["config"]["seeds"] != [42]:
        raise ValueError("Expected a completed seed-42 baseline")
    if output.exists() or comparison.exists():
        raise FileExistsError("Retry outputs already exist; do not launch a duplicate retry")
    if not (ROOT / "inference/scripts/compare_bounce_pair.py").is_file():
        raise FileNotFoundError("Comparison helper is not installed")
    (batch / "retry_baseline_config.json").write_text(json.dumps(base["config"], indent=2) + "\n")
    (batch / "retry_physics_config.json").write_text(json.dumps(failed["physics"]["config"], indent=2) + "\n")
    status_path = batch / "retry_status.json"

    def status(state, **fields):
        payload = dict(state=state, updated_at_utc=datetime.now(timezone.utc).isoformat(),
                       manager_pid=os.getpid(), gpu_lock=str(LOCK), generator_gpu=1, encoder_gpu=2,
                       generation_output=str(output), comparison_output=str(comparison), **fields)
        temporary = status_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(payload, indent=2) + "\n")
        temporary.replace(status_path)

    try:
        with instance_lock:
            with LOCK.open("a") as shared_lock:
                status("waiting_for_project1_lock")
                fcntl.flock(shared_lock, fcntl.LOCK_EX)
                while True:
                    processes = gpu_processes()
                    if not processes:
                        break
                    status("waiting_for_gpus", processes=processes)
                    time.sleep(15)
                command = [str(PYTHON), "-u", str(ROOT / "inference/cogvideox_baseline.py"),
                           "--config", str(batch / "retry_baseline_config.json"),
                           "--physics-config", str(batch / "retry_physics_config.json"),
                           "--method", "event-guidance", "--physics-strength", "0.02",
                           "--guidance-steps", "30", "40", "--world-device", "cuda:1",
                           "--prompts-file", str(batch / "prompt.txt"), "--seeds", "42",
                           "--output-dir", str(output)]
                env = dict(os.environ, CUDA_VISIBLE_DEVICES="1,2", CUDA_DEVICE_ORDER="PCI_BUS_ID")
                status("generating", command=command)
                with (batch / "event_stronger_retry_01.log").open("x") as log:
                    # The child inherits the lock so it remains held if this manager exits.
                    subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                   check=True, pass_fds=(shared_lock.fileno(),))
                if read_json(output / "manifest.json")["status"] != "complete":
                    raise RuntimeError("Guided run did not complete")
            status("comparing")
            subprocess.run([str(PYTHON), str(ROOT / "inference/scripts/compare_bounce_pair.py"),
                            "--baseline-dir", str(batch / "baseline"), "--guided-dir", str(output),
                            "--output-dir", str(comparison)], check=True, cwd=ROOT)
            status("complete")
    except BaseException as error:
        status("failed", error=f"{type(error).__name__}: {error}")
        raise


if __name__ == "__main__":
    main()
