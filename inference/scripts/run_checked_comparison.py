"""Run four matched baseline / checked-rollout comparisons on physical GPU0."""
import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
PYTHON=ROOT/"T2V_cogvideox/bin/python"
METHODS=("baseline","checked-rollout")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,value):
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    tmp.replace(path)


def prepare(batch):
    prompt_file=ROOT/"inference/prompts/checked_comparison_detailed_v1.txt"
    provenance=json.loads(prompt_file.with_suffix(".json").read_text())
    if sha(prompt_file)!=provenance["prompt_file_sha256"]:
        raise ValueError("Detailed prompts differ from their provenance record")
    prompts=prompt_file.read_text().splitlines()
    if len(prompts)!=4 or prompts!=[entry["prompt"] for entry in provenance["entries"]]:
        raise ValueError("Expected four documented detailed prompts")
    batch.mkdir(parents=True,exist_ok=False)
    (batch/"prompts.txt").write_text("\n".join(prompts)+"\n")
    write(batch/"prompt_provenance.json",provenance)
    baseline=json.loads((ROOT/"inference/configs/cogvideox_2b_baseline.json").read_text())
    baseline.update(prompts_file=str(batch/"prompts.txt"),prompt_protocol=provenance["protocol"])
    physics=json.loads((ROOT/"inference/configs/physics_guidance.json").read_text())
    physics.update(decode_scale=1.0,strength=.01,guidance_steps=[45],difference_probes=4,
                   latent_num_directions=4,latent_epsilon=.05,token_aggregation="pooled",
                   acceptance_probes=4,minimum_relative_energy_decrease=.001,
                   backtracking_factors=[1.,.3,.1])
    write(batch/"baseline_config.json",baseline)
    write(batch/"physics_config.json",physics)
    sources=["inference/cogvideox_baseline.py","inference/physics_guidance.py",
             "inference/cogvideo_rollout_guidance.py","inference/checked_rollout_guidance.py",
             "inference/reference/cogvideo_guidance.py","inference/scripts/run_checked_comparison.py"]
    write(batch/"experiment.json",dict(created_utc=datetime.now(timezone.utc).isoformat(),physical_gpu=0,
        prompts=prompts,methods=METHODS,seed=42,generator="CogVideoX-2B development; not target 5B",
        prompt_protocol=provenance["protocol"],prompts_sha256=sha(batch/"prompts.txt"),
        prompt_provenance_sha256=sha(batch/"prompt_provenance.json"),
        source_hashes={p:sha(ROOT/p) for p in sources},
        baseline_config_sha256=sha(batch/"baseline_config.json"),physics_config_sha256=sha(batch/"physics_config.json"),
        rationale="Single late correction after zero-based step45, four latent directions; bounded relative updates; separate fit and acceptance probes. New experimental variant, not unchanged CogVideo reproduction.",
        resource_policy="GPU0 only, shared project lock, allocator cap65%, require17GiB free before each child; no other jobs stopped",
        limitations=["Energy acceptance is not physical correctness.","Acceptance probes are reused across candidates; not an unbiased final evaluation.",
                     "One generation seed per prompt; no general performance claim.","Sharing GPU with an unrelated process; timings are descriptive.",
                     "No candidate may pass; unchanged outputs must remain in the comparison.","No event-autograd or model training in this experiment."]))
    print(batch,flush=True)


def compare(batch,index):
    import cv2
    import numpy as np
    from compare_bounce_pair import load_run
    cv2.setNumThreads(1)
    folder=batch/f"prompt_{index:02d}"
    a,av,af=load_run(folder/"baseline")
    b,bv,bf=load_run(folder/"checked-rollout")
    for key in ("config","prompts","checkpoint_source","dtype","offload","runner_sha256","scheduler_config","gpu_memory_fraction"):
        if a[key]!=b[key]:
            raise ValueError(f"Comparison mismatch: {key}")
    if a["method"]!="original_cogvideox_2b" or b["method"]!="checked-rollout":
        raise ValueError("Unexpected methods")
    if a["cuda_visible_devices"]!="0" or b["cuda_visible_devices"]!="0":
        raise ValueError("Unexpected physical device visibility")
    logs=[json.loads(line) for line in (folder/"checked-rollout"/b["samples"][0]["guidance_log"]).read_text().splitlines()]
    if len(logs)!=1 or logs[0]["step_index"]!=45:
        raise ValueError("Expected one guidance decision at step45")
    accepted=sum(r["status"]=="applied" for r in logs)
    label=f"Checked rollout | accepted {accepted}/1"
    filters=("[0:v]pad=iw:ih+40:0:40:color=black,drawtext=text='Baseline - seed42':fontcolor=white:fontsize=20:x=12:y=10[a];"
             f"[1:v]pad=iw:ih+40:0:40:color=black,drawtext=text='{label}':fontcolor=white:fontsize=20:x=12:y=10[b];[a][b]hstack=inputs=2[v]")
    target=batch/f"comparison_prompt_{index:02d}.mp4"
    subprocess.run(["ffmpeg","-hide_banner","-loglevel","error","-nostdin","-n","-filter_complex_threads","1",
                    "-i",str(av),"-i",str(bv),"-filter_complex",filters,"-map","[v]","-an","-c:v","libx264",
                    "-threads","2","-crf","18","-pix_fmt","yuv420p","-movflags","+faststart",str(target)],check=True)
    probe=json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-count_frames","-show_entries",
        "stream=width,height,avg_frame_rate,nb_read_frames","-of","json",str(target)],text=True))["streams"][0]
    if (probe["width"],probe["height"],probe["avg_frame_rate"],int(probe["nb_read_frames"]))!=(1440,520,"8/1",49):
        raise ValueError("Comparison video format mismatch")
    diff=np.abs(af.astype(np.float32)-bf.astype(np.float32))
    report=dict(status="complete",prompt=a["prompts"][0],left="baseline",right="checked-rollout",accepted_steps=accepted,
                pixel_mae=float(diff.mean()),exact_decoded_match=bool(np.array_equal(af,bf)),
                original_hashes=[sha(av),sha(bv)],comparison_sha256=sha(target),video_probe=probe,
                guidance_decisions=logs,caveat="Energy descent and pixel differences are not physical correctness.")
    write(batch/f"comparison_prompt_{index:02d}.json",report)
    rows=[]
    for frame in (0,8,16,24,32,40,48):
        pair=np.concatenate([af[frame],bf[frame]],axis=1)
        pair=cv2.resize(pair,(960,320),interpolation=cv2.INTER_AREA)
        cv2.putText(pair,f"frame {frame} | baseline / checked rollout",(8,22),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),2)
        rows.append(pair)
    if not cv2.imwrite(str(batch/f"comparison_prompt_{index:02d}_frames.jpg"),np.concatenate(rows,axis=0)):
        raise RuntimeError("Contact-sheet export failed")
    return report


def run(batch):
    experiment=json.loads((batch/"experiment.json").read_text())
    for path,digest in experiment["source_hashes"].items():
        if sha(ROOT/path)!=digest:
            raise ValueError(f"Pinned source changed: {path}")
    for name in ("baseline_config","physics_config"):
        if sha(batch/f"{name}.json")!=experiment[f"{name}_sha256"]:
            raise ValueError("Pinned config changed")
    if (batch/"status.json").exists():
        raise FileExistsError("This batch was already started")
    status=dict(state="starting",started_utc=datetime.now(timezone.utc).isoformat(),manager_pid=os.getpid(),
                physical_gpu=0,total_videos=8,completed_videos=0,completed_comparisons=[])
    def update(state,**fields):
        status.update(state=state,updated_utc=datetime.now(timezone.utc).isoformat(),**fields)
        write(batch/"status.json",status)
        print(json.dumps(status),flush=True)
    child=None
    try:
        with (ROOT.parent/".gpu0-research.lock").open("a") as lock:
            update("waiting_for_project_lock")
            fcntl.flock(lock,fcntl.LOCK_EX)
            env=dict(os.environ,CUDA_VISIBLE_DEVICES="0",CUDA_DEVICE_ORDER="PCI_BUS_ID",OMP_NUM_THREADS="4",
                     OPENBLAS_NUM_THREADS="4",TOKENIZERS_PARALLELISM="false")
            update("ready",processes_before=subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid,pid,used_memory","--format=csv"],text=True))
            for index,prompt in enumerate(experiment["prompts"],1):
                for method in METHODS:
                    while True:
                        free=int(subprocess.check_output(["nvidia-smi","--id=0","--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True).strip())
                        if free>=17*1024:
                            break
                        update("waiting_for_memory",free_mib=free,active_prompt=index,active_method=method)
                        time.sleep(15)
                    output=batch/f"prompt_{index:02d}"/method
                    log_path=batch/f"prompt_{index:02d}_{method}.log"
                    command=[str(PYTHON),"-u",str(ROOT/"inference/cogvideox_baseline.py"),"--config",str(batch/"baseline_config.json"),
                        "--physics-config",str(batch/"physics_config.json"),"--prompt",prompt,"--method",method,
                        "--device","cuda:0","--world-device","cuda:0","--gpu-memory-fraction","0.65",
                        "--seeds","42","--offload","model","--output-dir",str(output)]
                    with log_path.open("x") as log:
                        child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,pass_fds=(lock.fileno(),))
                        update("generating",active_prompt=index,active_method=method,child_pid=child.pid,log=str(log_path))
                        returncode=child.wait()
                    child=None
                    if returncode:
                        raise RuntimeError(f"Generation failed ({returncode}): {log_path}")
                    status["completed_videos"]+=1
                    update("generated",child_pid=None)
                update("comparing",active_prompt=index,active_method=None)
                compare(batch,index)
                status["completed_comparisons"].append(str(batch/f"comparison_prompt_{index:02d}.mp4"))
                update("comparison_complete")
        update("complete",active_prompt=None,active_method=None,finished_utc=datetime.now(timezone.utc).isoformat())
    except BaseException as exc:
        if child is not None and child.poll() is None:
            child.terminate()
            child.wait(timeout=30)
        update("failed",error=repr(exc),child_pid=None)
        raise


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("prepare","run"))
    parser.add_argument("--batch",type=Path,required=True)
    args=parser.parse_args()
    globals()[args.stage](args.batch.resolve())
