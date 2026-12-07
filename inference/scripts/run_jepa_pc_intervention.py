"""Matched CogVideoX-5B JEPA spectral interventions and independent PC scoring."""
import argparse
import copy
import fcntl
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
import numpy as np
from screen_sensitivity import sha,write_json

ROOT=Path(__file__).resolve().parents[2]
PYTHON=ROOT/'T2V_cogvideox/bin/python'
VARIANT='jepa_steps30_40'


def prepare(out):
    out.mkdir(exist_ok=True)
    if (out/'experiment.json').exists():raise FileExistsError(out/'experiment.json')
    source=ROOT/'inference/videophy_detailed.txt';prompts=source.read_text().splitlines();short=(ROOT/'inference/videophy.txt').read_text().splitlines()
    definitions=[(111,'hammer','5b-pc-energy-20261125',6),(26,'wheel','5b-variant-validation-20261125',1)]
    scenes=[]
    for line,name,batch,index in definitions:
        path=ROOT/'runs'/batch/f'scene_{index:02d}'/'baseline'/'manifest.json';m=json.loads(path.read_text());sample=m['samples'][0]
        assert sample['prompt']==prompts[line-1] and sample['seed']==42 and m['status']=='complete'
        assert sha(path.parent/sample['file'])==sample['sha256']
        scenes.append(dict(name=name,line_1based=line,caption=short[line-1],prompt=prompts[line-1],retained_manifest=str(path),retained_video_sha256=sample['sha256']))
    config=json.loads((ROOT/'inference/configs/cogvideox_5b_baseline.json').read_text());config['prompts_file']=str(out/'prompts.txt')
    (out/'prompts.txt').write_text('\n'.join(r['prompt'] for r in scenes)+'\n');write_json(out/'baseline_config.json',config)
    physics=json.loads((ROOT/'inference/configs/checked_rollout_pooled.json').read_text());physics.update(guidance_steps=[30,40],strength=.03,minimum_relative_energy_decrease=.001)
    write_json(out/'spectral_config.json',physics)
    files=['inference/cogvideox_baseline.py','inference/jepa_spectral_guidance.py','inference/cogvideo_rollout_guidance.py','inference/physics_guidance.py',
           'inference/reference/cogvideo_guidance.py','inference/scripts/study_jepa_spectrum.py','inference/scripts/run_jepa_pc_intervention.py']
    exp=dict(generator='Original CogVideoX-5B',physical_gpu=0,seed=42,scenes=scenes,variants=['baseline',VARIANT],
        source=str(source),source_sha256=sha(source),source_hashes={f:sha(ROOT/f) for f in files},
        file_hashes={f:sha(out/f) for f in ['baseline_config.json','spectral_config.json','prompts.txt']},
        objective='E=-sum log non-null singular values of globally pooled frozen V-JEPA2 input Jacobian; full 1024 rows, 1023 non-null dimensions',
        primary_endpoint='Within-prompt PC(guided)-PC(baseline); no cross-prompt correlation prerequisite',
        guidance='Two interventions, zero-based steps30 and40. Full continuation, same future RNG and DPM history. Both signs of 3% relative-RMS epsilon-CFG-residual proposal evaluated; accept only E_new < E_old - .001*max(abs(E_old),1).',
        selection='Hammer and wheel selected from prior low-PC, visually coherent development baselines. No new seed sweep. Retain all outcomes.',
        visual_review=dict(hammer='Coherent hammer, nail and plank; repeated contact/occlusion with nearly unchanged exposed nail height. Not verified physics ground truth.',wheel='Coherent tire and ground; camera/object motion and cropping limit physical assessment. Low evaluator PC is selection criterion.'),
        analysis_protocol=dict(pc_revision='2b908dfc044350a1441efc785235c0dc110f14e1'),
        limitations=['Two selected prompts, one seed; development intervention pilot, not benchmark','Sparse two-step pilot, not full 50-step guidance or evidence about all schedules',
                    'Derivative-free search along a CFG residual; no exact latent gradient or TITAN reproduction','PC is independent output evaluation, never candidate-selection feedback',
                    'Energy on full-precision decoded rollout; final PC on exported MP4. Motion/appearance/SA reported separately'])
    write_json(out/'experiment.json',exp)
    snap=out/'source_snapshot';snap.mkdir(exist_ok=True)
    for file in files:shutil.copyfile(ROOT/file,snap/Path(file).name)


def sheet(video,path):
    import cv2,imageio.v3 as iio
    frames=iio.imread(video,plugin='FFMPEG');assert frames.shape==(49,480,720,3)
    tiles=[]
    for i,f in enumerate(frames):
        t=cv2.resize(f,(288,192));cv2.putText(t,str(i),(5,18),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1);tiles.append(t)
    grid=np.concatenate([np.concatenate(tiles[i:i+7],1) for i in range(0,49,7)],0)
    iio.imwrite(path,grid);return frames


def generate(out):
    exp=json.loads((out/'experiment.json').read_text())
    for f,h in exp['source_hashes'].items():assert sha(ROOT/f)==h,f
    for f,h in exp['file_hashes'].items():assert sha(out/f)==h,f
    status=dict(state='waiting_for_preflight',completed=0,total=4)
    write_json(out/'generation_status.json',status)
    # The preflight is launched separately and must finish before generation.
    deadline=time.monotonic()+1800
    while not (out/'scorer_parity.json').exists():
        if time.monotonic()>deadline:raise RuntimeError('Spectral scorer preflight has not completed')
        time.sleep(5)
    assert json.loads((out/'scorer_parity.json').read_text())['status']=='passed'
    child=None;started=time.monotonic()
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',CUDA_DEVICE_ORDER='PCI_BUS_ID',OPENBLAS_NUM_THREADS='4',OMP_NUM_THREADS='4',NUMPY_MADVISE_HUGEPAGE='0',TOKENIZERS_PARALLELISM='false')
    try:
        with open(ROOT.parent/'.gpu0-research.lock','a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            for variant in exp['variants']:
                for index,scene in enumerate(exp['scenes'],1):
                    folder=out/f'scene_{index:02d}'/variant;manifest=folder/'manifest.json'
                    if manifest.exists():
                        prior=json.loads(manifest.read_text());assert prior['status']=='complete',f'Inspect incomplete run {folder}'
                        assert sha(folder/prior['samples'][0]['file'])==prior['samples'][0]['sha256']
                        status['completed']+=1;continue
                    while int(subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())<18*1024:
                        status.update(state='waiting_for_gpu0_memory');write_json(out/'generation_status.json',status);time.sleep(15)
                    cmd=[str(PYTHON),'-u',str(ROOT/'inference/cogvideox_baseline.py'),'--config',str(out/'baseline_config.json'),
                        '--physics-config',str(out/'spectral_config.json'),'--prompt',scene['prompt'],'--method','baseline' if variant=='baseline' else 'jepa-spectral',
                        '--device','cuda:0','--world-device','cuda:0','--gpu-memory-fraction','.75','--seeds','42','--offload','model','--output-dir',str(folder)]
                    log=out/f'scene_{index:02d}_{variant}.log'
                    with log.open('x') as stream:
                        child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,pass_fds=(lock.fileno(),))
                        status.update(state='generating',active_scene=scene['name'],active_variant=variant,child_pid=child.pid,log=str(log));write_json(out/'generation_status.json',status)
                        code=child.wait()
                    child=None
                    if code:raise RuntimeError(f'Generation failed ({code}): {log}')
                    m=json.loads(manifest.read_text());assert m['status']=='complete';sample=m['samples'][0]
                    sheet(folder/sample['file'],folder/'all_frames.jpg')
                    if variant=='baseline':
                        exact=sample['sha256']==scene['retained_video_sha256']
                        write_json(folder/'retained_baseline_parity.json',dict(exact_video_match=exact,expected=scene['retained_video_sha256'],actual=sample['sha256']))
                        if not exact:raise RuntimeError('Baseline changed; inspect new contact sheet before guidance')
                    status['completed']+=1;write_json(out/'generation_status.json',status)
            status.update(state='complete',seconds=time.monotonic()-started,child_pid=None)
    except BaseException as exc:
        if child is not None and child.poll() is None:child.terminate();child.wait(timeout=30)
        status.update(state='failed',error=repr(exc),child_pid=None);raise
    finally:write_json(out/'generation_status.json',status)


def evaluate(out):
    exp=json.loads((out/'experiment.json').read_text());assert json.loads((out/'generation_status.json').read_text())['state']=='complete'
    target=out/'evaluation';target.mkdir(exist_ok=True);scenes=[];mapping=[]
    for i,s in enumerate(exp['scenes'],1):
        for variant in exp['variants']:
            original=out/f'scene_{i:02d}'/variant;m=json.loads((original/'manifest.json').read_text());m=copy.deepcopy(m)
            m['samples'][0]['file']=str((original/m['samples'][0]['file']).resolve())
            folder=target/f'scene_{len(scenes)+1:02d}'/'baseline';folder.mkdir(parents=True,exist_ok=True);write_json(folder/'manifest.json',m)
            scenes.append(s);mapping.append(dict(evaluation_scene=len(scenes),pair_scene=i,variant=variant,video_sha256=m['samples'][0]['sha256']))
    write_json(target/'experiment.json',dict(scenes=scenes,analysis_protocol=exp['analysis_protocol']));write_json(target/'mapping.json',mapping)
    if (target/'videocon/status.json').exists():
        assert json.loads((target/'videocon/status.json').read_text())['state']=='complete'
    else:
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',CUDA_DEVICE_ORDER='PCI_BUS_ID',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false')
        with (out/'videocon.log').open('x') as log:
            subprocess.run([str(ROOT/'T2V_videocon/bin/python'),'-u',str(ROOT/'inference/scripts/evaluate_videocon_pc.py'),'--batch',str(target)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)


def analyze(out):
    import imageio.v3 as iio
    exp=json.loads((out/'experiment.json').read_text());pcs=json.loads((out/'evaluation/videocon/scores.json').read_text());mapping=json.loads((out/'evaluation/mapping.json').read_text())
    results=[]
    for i,scene in enumerate(exp['scenes'],1):
        pair=[];inputs=[]
        for variant in exp['variants']:
            folder=out/f'scene_{i:02d}'/variant;m=json.loads((folder/'manifest.json').read_text());sample=m['samples'][0];video=folder/sample['file'];inputs.append(video)
            link,=[r for r in mapping if r['pair_scene']==i and r['variant']==variant]
            scores={metric:next(r['score'] for r in pcs if r['scene']==link['evaluation_scene'] and r['metric']==metric and r['video_sha256']==sample['sha256']) for metric in ('pc','sa')}
            frames=iio.imread(video,plugin='FFMPEG');motion=float(np.abs(np.diff(frames.astype(np.float32),axis=0)).mean())
            row=dict(variant=variant,**scores,video=str(video),video_sha256=sample['sha256'],generation_seconds=sample['generation_seconds'],mean_frame_difference=motion)
            if variant=='baseline':baseframes=frames
            else:
                row['pixel_mae_from_baseline']=float(np.abs(frames.astype(np.float32)-baseframes.astype(np.float32)).mean())
                records=[json.loads(line) for line in (folder/sample['guidance_log']).read_text().splitlines()]
                updates=[r for r in records if r['kind']=='update'];assert [r['step_index'] for r in updates]==[30,40]
                assert records[-1]['kind']=='terminal_verification' and records[-1]['exact_latent_match']
                row.update(accepted_steps=sum(r['status']=='applied' for r in updates),updates=updates,exact_terminal_rollout_match=True,
                    raw_energy_before=updates[0]['energy_before'],raw_energy_after=updates[-1]['energy_after'])
            pair.append(row)
        result=dict(scene=scene['name'],line_1based=scene['line_1based'],conditions=pair,delta_pc=pair[1]['pc']-pair[0]['pc'],delta_sa=pair[1]['sa']-pair[0]['sa'])
        filters=[f"[{j}:v]scale=576:384,pad=iw:ih+40:0:40:color=black,drawtext=text='{label}':fontcolor=white:fontsize=19:x=8:y=10[v{j}]" for j,label in enumerate(['baseline','JEPA spectral guidance'])]
        filters.append('[v0][v1]hstack=inputs=2[v]');comparison=out/f'scene_{i:02d}_comparison.mp4'
        if not comparison.exists():
            cmd=['ffmpeg','-hide_banner','-loglevel','error','-nostdin','-n','-filter_complex_threads','1']
            for video in inputs:cmd+=['-i',str(video)]
            cmd+=['-filter_complex',';'.join(filters),'-map','[v]','-an','-c:v','libx264','-threads','2','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(comparison)];subprocess.run(cmd,check=True)
        check=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=width,height,avg_frame_rate,nb_read_frames','-of','json',str(comparison)],text=True))['streams'][0]
        assert (check['width'],check['height'],check['avg_frame_rate'],int(check['nb_read_frames']))==(1152,424,'8/1',49)
        result['comparison']=str(comparison);results.append(result)
    summary=dict(state='complete',results=results,mean_delta_pc=float(np.mean([r['delta_pc'] for r in results])),pc_improved=sum(r['delta_pc']>0 for r in results),n=2,
        scope='Matched two-prompt one-seed development intervention; actual energy-tested corrections at steps30,40; not full-schedule or a benchmark.')
    write_json(out/'summary.json',summary)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(9,4))
    for ax,metric in zip(axes,('pc','sa')):
        pos=np.arange(len(results));ax.bar(pos-.18,[r['conditions'][0][metric] for r in results],.36,label='baseline');ax.bar(pos+.18,[r['conditions'][1][metric] for r in results],.36,label='guided')
        ax.set_xticks(pos,[r['scene'] for r in results]);ax.set_ylim(0,1);ax.set_title(metric.upper());ax.legend()
    fig.tight_layout();fig.savefig(out/'paired_pc_sa.png',dpi=160);plt.close(fig)
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run','analyze']);p.add_argument('--output',type=Path,required=True);a=p.parse_args();out=a.output.resolve()
    if a.action=='prepare':prepare(out)
    elif a.action=='analyze':analyze(out)
    else:generate(out);evaluate(out);analyze(out)
