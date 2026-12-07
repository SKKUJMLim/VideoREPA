"""Matched FP16/Dynamic-CFG diving experiment; GPU0 only, no rollout."""
import argparse
import fcntl
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
import numpy as np
from run_jepa_pc_intervention import ROOT, PYTHON, evaluate, sheet
from screen_sensitivity import sha, write_json

VARIANTS = ['baseline', 'physical_guidance']
STEPS = [25, 30, 35, 40, 45]
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES='0', CUDA_DEVICE_ORDER='PCI_BUS_ID',
    OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', TOKENIZERS_PARALLELISM='false', NUMPY_MADVISE_HUGEPAGE='0')


def prepare(out):
    out.mkdir(exist_ok=False)
    prior = ROOT/'runs/5b-clean-frequency-20261126'
    prompt = (ROOT/'inference/videophy_detailed.txt').read_text().splitlines()[31].strip()
    assert prompt == (ROOT.parent/'CogVideo/outputs/videophy_detailed.txt').read_text().splitlines()[31].strip()
    (out/'prompts.txt').write_text(prompt+'\n')
    c = json.loads((prior/'baseline_config.json').read_text())
    c.update(dtype='float16', use_dynamic_cfg=True, prompts_file=str(out/'prompts.txt'),
        prompt_protocol='Exact VideoPhy detailed line32; user-provided diving prompt')
    write_json(out/'baseline_config.json', c)
    shutil.copyfile(prior/'clean_5.json', out/'physics_config.json')
    files = ['inference/cogvideox_baseline.py', 'inference/clean_jepa_guidance.py',
        'inference/cogvideo_rollout_guidance.py', 'inference/jepa_spectral_guidance.py',
        'inference/scripts/run_clean_jepa_video.py', 'inference/scripts/run_dynamic_diving.py',
        'inference/scripts/study_jepa_spectrum.py', 'inference/scripts/run_jepa_pc_intervention.py',
        'inference/tests/test_clean_jepa_guidance.py',
        'finetune/diffusers/src/diffusers/pipelines/cogvideo/pipeline_cogvideox.py',
        'finetune/diffusers/src/diffusers/schedulers/scheduling_dpm_cogvideox.py']
    exp = dict(date='2026-11-26', physical_gpu=0, seed=42, variants=VARIANTS,
        scenes=[dict(name='diving', line_1based=32, prompt=prompt,
            caption=(ROOT/'inference/videophy.txt').read_text().splitlines()[31].strip())],
        schedules={'physical_guidance':STEPS},
        analysis_protocol=json.loads((prior/'experiment.json').read_text())['analysis_protocol'],
        objective='Full pooled JEPA E=-sum(log sigma), 1024 Jacobian rows, 1023 non-null singular values',
        proposal='Both signs of normalized main epsilon CFG residual; 3% latent RMS; min relative descent 0.001',
        evaluation='One next-timestep clean prediction per candidate, native Dynamic CFG; no rollout',
        historical_match='DPM trailing, Dynamic CFG base6, FP16, CPU seed42, 50 steps, 49frames, 480x720, 8fps',
        historical_limits=['Historical MP4/runtime not located; no bitwise historical reproduction claim',
            'Matched pair uses model CPU offload; saved historical batch used sequential offload',
            'Current pinned original 5B checkpoint and installed libraries recorded in manifests'],
        limitations=['One previously seen prompt and one seed; development result',
            'Local clean-estimate energy decrease does not guarantee final-video energy decrease',
            'Energy selection is derivative-free; PC is only a final evaluator, not candidate selector'],
        source_hashes={f:sha(ROOT/f) for f in files},
        file_hashes={f:sha(out/f) for f in ['baseline_config.json','physics_config.json','prompts.txt']})
    write_json(out/'experiment.json', exp)
    snap = out/'source_snapshot'; snap.mkdir()
    for f in files: shutil.copyfile(ROOT/f, snap/Path(f).name)
    shutil.copyfile('/tmp/clean_dynamic_tests.log', out/'tests.log')
    write_json(out/'generation_status.json', dict(state='prepared', completed=0, total=2))


def run(out):
    exp=json.loads((out/'experiment.json').read_text())
    for f,h in exp['source_hashes'].items(): assert sha(ROOT/f)==h, f
    for f,h in exp['file_hashes'].items(): assert sha(out/f)==h, f
    status=dict(state='waiting_for_gpu0', completed=0, total=2, child_pid=None)
    write_json(out/'generation_status.json', status)
    try:
        for variant in VARIANTS:
            if variant!='baseline':
                status['state']='awaiting_baseline_review';write_json(out/'generation_status.json',status)
                while not (out/'baseline_review.json').exists():time.sleep(5)
                assert json.loads((out/'baseline_review.json').read_text())['proceed'], 'Baseline failed review'
            folder=out/'scene_01'/variant
            with open(ROOT.parent/'.gpu0-research.lock','a+') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                while int(subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())<18*1024:
                    time.sleep(15)
                script='inference/cogvideox_baseline.py' if variant=='baseline' else 'inference/scripts/run_clean_jepa_video.py'
                cmd=[str(PYTHON),'-u',str(ROOT/script),'--config',str(out/'baseline_config.json'),
                    '--physics-config',str(out/'physics_config.json'),'--prompt',exp['scenes'][0]['prompt'],
                    '--method','baseline' if variant=='baseline' else 'jepa-spectral','--device','cuda:0',
                    '--world-device','cuda:0','--gpu-memory-fraction','.75','--seeds','42','--offload','model','--output-dir',str(folder)]
                with (out/f'{variant}.log').open('x') as log:
                    child=subprocess.Popen(cmd,cwd=ROOT,env=ENV,stdout=log,stderr=subprocess.STDOUT)
                    status.update(state='generating',active_variant=variant,child_pid=child.pid)
                    write_json(out/'generation_status.json',status)
                    try: code=child.wait()
                    except BaseException:
                        child.terminate();child.wait(timeout=30);raise
                if code:raise RuntimeError(f'{variant} exited {code}; see log')
            m=json.loads((folder/'manifest.json').read_text());assert m['status']=='complete'
            s=m['samples'][0];assert sha(folder/s['file'])==s['sha256']
            sheet(folder/s['file'],folder/'all_frames.jpg')
            status.update(completed=status['completed']+1,child_pid=None)
        status.update(state='complete');write_json(out/'generation_status.json',status)
        write_json(out/'analysis_status.json',dict(state='awaiting_visual_review'))
        while not (out/'visual_review.json').exists():time.sleep(5)
        evaluate(out)
        analyze(out)
        write_json(out/'analysis_status.json',dict(state='complete'))
    except BaseException as exc:
        status.update(state='failed',error=repr(exc),child_pid=None)
        write_json(out/'generation_status.json',status);raise


def analyze(out):
    import imageio.v3 as iio
    scores=json.loads((out/'evaluation/videocon/scores.json').read_text())
    rows=[];videos=[]
    for i,variant in enumerate(VARIANTS,1):
        folder=out/'scene_01'/variant;m=json.loads((folder/'manifest.json').read_text());s=m['samples'][0]
        video=folder/s['file'];videos.append(video);assert sha(video)==s['sha256']
        frames=iio.imread(video,plugin='FFMPEG').astype(np.float32)
        row=dict(variant=variant,video=str(video),sha256=s['sha256'],generation_seconds=s['generation_seconds'],
            peak_allocated_gib=s['peak_allocated_bytes']/1024**3,
            mean_frame_difference=float(np.abs(np.diff(frames,axis=0)).mean()))
        for key in ['pc','sa']:
            row[key]=next(x['score'] for x in scores if x['scene']==i and x['metric']==key and x['video_sha256']==s['sha256'])
        if i==1:base=frames;baseline_config=m['config']
        else:
            assert baseline_config==m['config']
            row['pixel_mae_from_baseline']=float(np.abs(frames-base).mean())
            records=[json.loads(x) for x in (folder/s['guidance_log']).read_text().splitlines()]
            updates=[r for r in records if r['kind']=='update']
            checks=[r for r in records if r['kind']=='next_prediction_verification']
            assert [r['step_index'] for r in updates]==STEPS
            assert len(checks)==5 and all(r['exact_clean_prediction_match'] for r in checks)
            row.update(updates=updates,accepted_updates=sum(r['status']=='applied' for r in updates),
                exact_next_prediction_checks=5,rollout_steps=0,
                delta_pc=row['pc']-rows[0]['pc'],delta_sa=row['sa']-rows[0]['sa'])
        rows.append(row)
    filters=[f"[{j}:v]scale=576:384,pad=iw:ih+40:0:40:color=black,drawtext=text='{label}':fontcolor=white:fontsize=19:x=8:y=10[v{j}]" for j,label in enumerate(['Baseline - Dynamic CFG FP16','Physical guidance - Dynamic CFG FP16'])]
    filters.append('[v0][v1]hstack=inputs=2[v]')
    comp=out/'scene_01_comparison.mp4'
    cmd=['ffmpeg','-hide_banner','-loglevel','error','-nostdin','-n','-filter_complex_threads','1']
    for v in videos:cmd+=['-i',str(v)]
    subprocess.run(cmd+['-filter_complex',';'.join(filters),'-map','[v]','-an','-c:v','libx264','-threads','2','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(comp)],check=True)
    probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=width,height,avg_frame_rate,nb_read_frames','-of','json',str(comp)],text=True))['streams'][0]
    assert (probe['width'],probe['height'],probe['avg_frame_rate'],int(probe['nb_read_frames']))==(1152,424,'8/1',49)
    write_json(out/'summary.json',dict(state='complete',conditions=rows,comparison=str(comp),comparison_probe=probe))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run']);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();out=a.output.resolve()
    (prepare if a.action=='prepare' else run)(out)
