"""Matched 2-versus-5 clean-estimate guidance calls on GPU0, with full JEPA energy."""
import argparse
import copy
import datetime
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

VARIANTS = ['baseline', 'rollout_2', 'clean_2', 'clean_5']
SCHEDULES = {'clean_2':[30,40], 'clean_5':[25,30,35,40,45]}
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES='0', CUDA_DEVICE_ORDER='PCI_BUS_ID',
    OPENBLAS_NUM_THREADS='4', OMP_NUM_THREADS='4', NUMPY_MADVISE_HUGEPAGE='0', TOKENIZERS_PARALLELISM='false')


def prepare(out):
    out.mkdir(exist_ok=False)
    prior=ROOT/'runs/5b-pc-guidance-20261125'
    original=json.loads((prior/'experiment.json').read_text())
    scenes=list(reversed(original['scenes']))  # Wheel first; no new selection.
    for i,s in enumerate(scenes,1):
        old_i=next(j for j,x in enumerate(original['scenes'],1) if x['name']==s['name'])
        for new,old in [('baseline','baseline'),('rollout_2','jepa_steps30_40')]:
            src=prior/f'scene_{old_i:02d}'/old
            m=json.loads((src/'manifest.json').read_text())
            m['samples'][0]['file']=str((src/m['samples'][0]['file']).resolve())
            if 'guidance_log' in m['samples'][0]:m['samples'][0]['guidance_log']=str(src/m['samples'][0]['guidance_log'])
            assert sha(Path(m['samples'][0]['file']))==m['samples'][0]['sha256']
            dest=out/f'scene_{i:02d}'/new;dest.mkdir(parents=True)
            write_json(dest/'manifest.json',m);shutil.copyfile(src/'all_frames.jpg',dest/'all_frames.jpg')
    shutil.copyfile(prior/'baseline_config.json',out/'baseline_config.json')
    physics=json.loads((prior/'spectral_config.json').read_text())
    for name,steps in SCHEDULES.items():
        c=copy.deepcopy(physics);c['guidance_steps']=steps;write_json(out/f'{name}.json',c)
    audit=copy.deepcopy(c);audit['clean_audit_only']=True;write_json(out/'audit.json',audit)
    files=['inference/clean_jepa_guidance.py','inference/jepa_spectral_guidance.py','inference/cogvideo_rollout_guidance.py',
        'inference/cogvideox_baseline.py','inference/scripts/run_clean_jepa_video.py','inference/scripts/run_clean_jepa_frequency.py',
        'inference/scripts/run_jepa_pc_intervention.py','inference/scripts/study_jepa_spectrum.py',
        'finetune/diffusers/src/diffusers/pipelines/cogvideo/pipeline_cogvideox.py',
        'finetune/diffusers/src/diffusers/schedulers/scheduling_dpm_cogvideox.py']
    exp=dict(date='2026-11-26',scenes=scenes,variants=VARIANTS,schedules=SCHEDULES,physical_gpu=0,seed=42,
        source_hashes={f:sha(ROOT/f) for f in files},file_hashes={f:sha(out/f) for f in ['baseline_config.json','clean_2.json','clean_5.json','audit.json']},
        analysis_protocol=original['analysis_protocol'],primary_batch=str(prior),
        objective=original['objective'],primary_endpoint='Paired final PC change from baseline and clean_5 minus clean_2; SA and visible action/quality checked separately',
        optimizer='Same +/-3% RMS noisy-latent CFG-residual candidates and 0.001 relative acceptance threshold; only evaluation changes to one-call clean prediction at next timestep',
        audit='Five no-update auxiliary predictions must exactly match subsequent main DPM clean predictions; final MP4 must equal retained wheel baseline',
        compute='Different schedules have different budgets. Measure time per call and total wall time; do not claim matched-compute superiority.',
        limitations=['Two previously seen development prompts; one seed each','Clean-estimate energy descent does not imply final-video energy descent',
            'Direction is CFG residual, not a physical-energy gradient','No PC used to select updates or settings','No spectral approximation: all 1024 Jacobian rows and 1023 non-null singular values',
            'Frequency and covered timestep range change together: 5-call schedule adds steps25,35,45'])
    write_json(out/'experiment.json',exp)
    snap=out/'source_snapshot';snap.mkdir()
    for f in files:shutil.copyfile(ROOT/f,snap/Path(f).name)
    shutil.copyfile('/tmp/clean_jepa_tests.log',out/'tests.log')
    write_json(out/'generation_status.json',dict(state='prepared',completed=4,total=8))


def launch(out, scene, config, folder, logfile, status):
    while int(subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())<18*1024:
        status['state']='waiting_for_gpu0_memory';write_json(out/'generation_status.json',status);time.sleep(15)
    cmd=[str(PYTHON),'-u',str(ROOT/'inference/scripts/run_clean_jepa_video.py'),'--config',str(out/'baseline_config.json'),
        '--physics-config',str(config),'--prompt',scene['prompt'],'--method','jepa-spectral',
        '--device','cuda:0','--world-device','cuda:0','--gpu-memory-fraction','.75','--seeds','42','--offload','model','--output-dir',str(folder)]
    with logfile.open('x') as log:
        child=subprocess.Popen(cmd,cwd=ROOT,env=ENV,stdout=log,stderr=subprocess.STDOUT)
        status.update(state='generating',child_pid=child.pid,log=str(logfile));write_json(out/'generation_status.json',status)
        try:code=child.wait()
        except BaseException:
            child.terminate();child.wait(timeout=30);raise
    status['child_pid']=None
    if code:raise RuntimeError(f'Generation failed ({code}): {logfile}')
    m=json.loads((folder/'manifest.json').read_text());assert m['status']=='complete'
    sample=m['samples'][0];assert sha(folder/sample['file'])==sample['sha256']
    sheet(folder/sample['file'],folder/'all_frames.jpg')
    return m


def generate(out):
    exp=json.loads((out/'experiment.json').read_text())
    for f,h in exp['source_hashes'].items():assert sha(ROOT/f)==h,f
    for f,h in exp['file_hashes'].items():assert sha(out/f)==h,f
    status=dict(state='waiting_for_gpu0',completed=4,total=8,child_pid=None)
    write_json(out/'generation_status.json',status);started=time.monotonic()
    try:
        with open(ROOT.parent/'.gpu0-research.lock','a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if not (out/'audit_result.json').exists():
                status.update(active_scene='wheel',active_variant='audit_no_update')
                m=launch(out,exp['scenes'][0],out/'audit.json',out/'audit_no_update',out/'audit.log',status)
                sample=m['samples'][0];records=[json.loads(x) for x in (out/'audit_no_update'/sample['guidance_log']).read_text().splitlines()]
                checks=[r for r in records if r['kind']=='next_prediction_verification']
                assert len(checks)==5 and all(r['exact_clean_prediction_match'] for r in checks)
                assert sample['sha256']==exp['scenes'][0]['retained_video_sha256']
                write_json(out/'audit_result.json',dict(status='passed',exact_baseline_video_match=True,
                    video_sha256=sample['sha256'],next_prediction_checks=checks,generation_seconds=sample['generation_seconds']))
            assert json.loads((out/'audit_result.json').read_text())['status']=='passed'
            for variant in SCHEDULES:
                for i,scene in enumerate(exp['scenes'],1):
                    folder=out/f'scene_{i:02d}'/variant
                    if (folder/'manifest.json').exists():
                        m=json.loads((folder/'manifest.json').read_text());assert m['status']=='complete',str(folder)
                        assert sha(folder/m['samples'][0]['file'])==m['samples'][0]['sha256']
                    else:
                        status.update(active_scene=scene['name'],active_variant=variant)
                        launch(out,scene,out/f'{variant}.json',folder,out/f'scene_{i:02d}_{variant}.log',status)
                    status['completed']+=1;write_json(out/'generation_status.json',status)
            status.update(state='complete',child_pid=None,seconds=time.monotonic()-started)
    except BaseException as exc:
        status.update(state='failed',child_pid=None,error=repr(exc));raise
    finally:write_json(out/'generation_status.json',status)


def analyze(out):
    import imageio.v3 as iio
    exp=json.loads((out/'experiment.json').read_text());scores=json.loads((out/'evaluation/videocon/scores.json').read_text())
    mapping=json.loads((out/'evaluation/mapping.json').read_text());results=[]
    for i,scene in enumerate(exp['scenes'],1):
        rows=[];videos=[]
        for variant in VARIANTS:
            folder=out/f'scene_{i:02d}'/variant;m=json.loads((folder/'manifest.json').read_text());s=m['samples'][0];v=folder/s['file'];videos.append(v)
            assert sha(v)==s['sha256'];link=next(x for x in mapping if x['pair_scene']==i and x['variant']==variant)
            metrics={key:next(x['score'] for x in scores if x['scene']==link['evaluation_scene'] and x['metric']==key and x['video_sha256']==s['sha256']) for key in ['pc','sa']}
            frames=iio.imread(v,plugin='FFMPEG').astype(np.float32)
            row=dict(variant=variant,**metrics,video=str(v),sha256=s['sha256'],generation_seconds=s['generation_seconds'],
                peak_allocated_gib=s['peak_allocated_bytes']/1024**3,mean_frame_difference=float(np.abs(np.diff(frames,axis=0)).mean()))
            if variant=='baseline':base=frames;row['pixel_mae_from_baseline']=0.
            else:
                row['pixel_mae_from_baseline']=float(np.abs(frames-base).mean())
                records=[json.loads(x) for x in (folder/s['guidance_log']).read_text().splitlines()]
                updates=[x for x in records if x['kind']=='update'];row.update(scheduled_calls=len(updates),accepted_updates=sum(x['status']=='applied' for x in updates),updates=updates)
                if variant in SCHEDULES:
                    assert [x['step_index'] for x in updates]==SCHEDULES[variant]
                    checks=[x for x in records if x['kind']=='next_prediction_verification'];assert len(checks)==len(updates) and all(x['exact_clean_prediction_match'] for x in checks)
                    assert all(x['energy_after']<=x['energy_before'] for x in updates)
                    row.update(next_prediction_parity_passed=True,energy_evaluations=3*len(updates),
                        guidance_seconds=sum(x['seconds'] for x in updates),rollout_steps=0)
            rows.append(row)
        for row in rows:row.update(delta_pc=row['pc']-rows[0]['pc'],delta_sa=row['sa']-rows[0]['sa'])
        comp=out/f'scene_{i:02d}_comparison.mp4'
        if not comp.exists():
            filters=[f"[{j}:v]scale=576:384,pad=iw:ih+40:0:40:color=black,drawtext=text='{label}':fontcolor=white:fontsize=19:x=8:y=10[v{j}]" for j,label in enumerate(['baseline','rollout 2 calls','clean estimate 2 calls','clean estimate 5 calls'])]
            filters.append('[v0][v1][v2][v3]xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0[v]')
            cmd=['ffmpeg','-hide_banner','-loglevel','error','-nostdin','-n','-filter_complex_threads','1']
            for v in videos:cmd+=['-i',str(v)]
            subprocess.run(cmd+['-filter_complex',';'.join(filters),'-map','[v]','-an','-c:v','libx264','-threads','2','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(comp)],check=True)
        probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=width,height,avg_frame_rate,nb_read_frames','-of','json',str(comp)],text=True))['streams'][0]
        assert (probe['width'],probe['height'],probe['avg_frame_rate'],int(probe['nb_read_frames']))==(1152,848,'8/1',49)
        results.append(dict(scene=scene['name'],line_1based=scene['line_1based'],conditions=rows,
            clean5_minus_clean2_pc=rows[3]['pc']-rows[2]['pc'],clean5_minus_clean2_sa=rows[3]['sa']-rows[2]['sa'],comparison=str(comp)))
    summary=dict(state='complete',n=2,results=results,scope=exp['limitations'],compute=exp['compute'])
    write_json(out/'summary.json',summary)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    for ax,metric in zip(axes,['pc','sa','generation_seconds']):
        for j,variant in enumerate(VARIANTS):
            vals=[r['conditions'][j][metric]/(60 if metric=='generation_seconds' else 1) for r in results]
            ax.bar(np.arange(2)+(j-1.5)*.2,vals,.2,label=variant)
        ax.set_xticks(np.arange(2),[r['scene'] for r in results]);ax.set_title('Generation minutes' if metric=='generation_seconds' else metric.upper())
        if metric!='generation_seconds':ax.set_ylim(0,1)
    axes[0].legend(fontsize=8);fig.tight_layout();fig.savefig(out/'pc_sa_runtime.png',dpi=160);plt.close(fig)
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run','analyze']);p.add_argument('--output',type=Path,required=True);a=p.parse_args();out=a.output.resolve()
    if a.action=='prepare':prepare(out)
    elif a.action=='analyze':analyze(out)
    else:
        generate(out)
        write_json(out/'analysis_status.json',dict(state='awaiting_assistant_visual_review'))
        while not (out/'visual_review.json').exists():time.sleep(10)
        evaluate(out);analyze(out);write_json(out/'analysis_status.json',dict(state='complete'))
