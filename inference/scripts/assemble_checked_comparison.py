"""Verify and concatenate the four completed checked-rollout comparisons."""
import argparse
import csv
import hashlib
import json
import re
import subprocess
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(batch):
    status=json.loads((batch/"status.json").read_text())
    if status["state"]!="complete" or status["completed_videos"]!=8:
        raise ValueError("All eight originals must complete before overview export")
    experiment=json.loads((batch/"experiment.json").read_text())
    names=experiment.get("scene_names",["Bouncing ball","Billiard collision","Bucket spill","Pouring water"])
    if len(names)!=4 or any(not isinstance(name,str) or not re.fullmatch(r"[A-Za-z0-9 -]+",name) for name in names):
        raise ValueError("Expected four safe scene labels")
    inputs=[]
    summaries=[]
    for i,name in enumerate(names,1):
        report=json.loads((batch/f"comparison_prompt_{i:02d}.json").read_text())
        video=batch/f"comparison_prompt_{i:02d}.mp4"
        if sha(video)!=report["comparison_sha256"]:
            raise ValueError("Comparison hash changed")
        runs=[]
        for method in ("baseline","checked-rollout"):
            folder=batch/f"prompt_{i:02d}"/method
            manifest=json.loads((folder/"manifest.json").read_text())
            sample=manifest["samples"][0]
            if manifest["status"]!="complete" or manifest["cuda_visible_devices"]!="0":
                raise ValueError("Incomplete sample or wrong physical GPU")
            if sha(folder/sample["file"])!=sample["sha256"]:
                raise ValueError("Original hash changed")
            runs.append(sample)
        decision=report["guidance_decisions"][0]
        accepted=[r for r in decision["attempts"] if r["accepted"]]
        if accepted:
            choice=accepted[0]
            fit_drop=100*(1-choice["fit_energy"]/decision["fit_energy_before"])
            check_drop=100*(1-choice["check_energy"]/decision["check_energy_before"])
        else:
            fit_drop=check_drop=0.
        summaries.append(dict(scene=name,prompt=report["prompt"],accepted=bool(accepted),
            relative_update_rms=decision["relative_update_rms"],fit_energy_drop_percent=fit_drop,
            separate_probe_energy_drop_percent=check_drop,pixel_mae_0_to_255=report["pixel_mae"],
            baseline_seconds=runs[0]["generation_seconds"],guided_seconds=runs[1]["generation_seconds"],
            guided_peak_allocated_gib=runs[1]["peak_allocated_bytes"]/1024**3,
            comparison=str(video),comparison_sha256=sha(video)))
        inputs.append(video)
    target=batch/"all_prompts_comparison.mp4"
    if target.exists():
        raise FileExistsError(target)
    filters=[]
    for i,name in enumerate(names):
        filters.append(f"[{i}:v]setpts=PTS-STARTPTS,pad=iw:ih+40:0:40:color=black,drawtext=text='{i+1}/4 - {name}':fontcolor=white:fontsize=24:x=12:y=9[v{i}]")
    filters.append("".join(f"[v{i}]" for i in range(4))+"concat=n=4:v=1:a=0[v]")
    cmd=["ffmpeg","-hide_banner","-loglevel","error","-nostdin","-n","-filter_complex_threads","1"]
    for path in inputs:
        cmd.extend(["-i",str(path)])
    cmd.extend(["-filter_complex",";".join(filters),"-map","[v]","-an","-c:v","libx264","-threads","2",
                "-crf","18","-pix_fmt","yuv420p","-movflags","+faststart",str(target)])
    subprocess.run(cmd,check=True)
    probe=json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-count_frames",
        "-show_entries","stream=width,height,avg_frame_rate,nb_read_frames","-of","json",str(target)],text=True))["streams"][0]
    if (probe["width"],probe["height"],probe["avg_frame_rate"],int(probe["nb_read_frames"]))!=(1440,560,"8/1",196):
        raise ValueError("Overview frame verification failed")
    result=dict(status="complete",physical_gpu=0,original_videos=8,comparisons=4,overview=str(target),
                overview_sha256=sha(target),overview_format=probe,results=summaries,
                caveats=["CogVideoX-2B development, one seed, one late guidance step; not a 5B benchmark.",
                         "Energy acceptance does not demonstrate improved physics.",
                         "Separate-probe acceptance adapts over a fixed candidate list, not an independent final test.",
                         "Shared GPU timing; existing unrelated jobs were not stopped."])
    (batch/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    with (batch/"results.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(summaries[0]));writer.writeheader();writer.writerows(summaries)
    print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch",type=Path,required=True)
    args=parser.parse_args()
    main(args.batch.resolve())
