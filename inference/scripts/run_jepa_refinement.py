"""Run a predeclared smaller-step follow-up after the initial intervention batch."""
import argparse,copy,fcntl,json,os,shutil,subprocess,time
from pathlib import Path
import numpy as np
from run_jepa_pc_intervention import ROOT,PYTHON,evaluate,sheet
from screen_sensitivity import sha,write_json


def prepare(out,primary):
    out.mkdir(exist_ok=False)
    original=json.loads((primary/'experiment.json').read_text());scene=original['scenes'][0]
    fits=json.loads((primary/'hammer_quadratic_proposal.json').read_text())
    config=json.loads((primary/'spectral_config.json').read_text())
    config.update(refinement_steps={str(r['step']):r['proposed_relative_step'] for r in fits['fits']},
        refinement_reference=str(primary/'scene_01/jepa_steps30_40/spectral_energy'),refinement_factors=[1.,.5,.25],minimum_relative_energy_decrease=1e-5)
    write_json(out/'spectral_config.json',config);shutil.copyfile(primary/'baseline_config.json',out/'baseline_config.json')
    folder=out/'scene_01/baseline';folder.mkdir(parents=True)
    source=primary/'scene_01/baseline';m=json.loads((source/'manifest.json').read_text());m['samples'][0]['file']=str(source/m['samples'][0]['file'])
    write_json(folder/'manifest.json',m);shutil.copyfile(source/'all_frames.jpg',folder/'all_frames.jpg')
    files=['inference/refined_jepa_guidance.py','inference/jepa_spectral_guidance.py','inference/cogvideox_baseline.py',
           'inference/cogvideo_rollout_guidance.py','inference/scripts/run_refined_jepa_video.py','inference/scripts/run_jepa_refinement.py']
    exp=dict(scenes=[scene],variants=['baseline','jepa_refined'],primary_batch=str(primary),analysis_protocol=original['analysis_protocol'],
        physical_gpu=0,seed=42,source_hashes={f:sha(ROOT/f) for f in files},config_hashes={f:sha(out/f) for f in ['baseline_config.json','spectral_config.json']},
        reason='Hammer had zero accepted corrections at 3% in both scheduled steps. Refine proposal scale before testing PC effect.',
        proposals=fits,minimum_relative_energy_decrease=1e-5,
        acceptance_rationale='Initial 0.1% threshold is not required by the objective. New 0.001% threshold (~0.0134 score units here) remains far above observed scorer parity error 3.72e-7.',
        optimizer='Energy-only historical quadratic proposals; actual complete spectral verification; halve step on rejection, at most three trials per scheduled step.',
        limitations=['Adaptive one-prompt follow-up to optimizer rejection; not an independent sample','Settings fixed before any new guided PC evaluation',
                    'Same pooled full JEPA objective; not a new energy or random sketch','Sparse steps30,40; no full-schedule claim'])
    write_json(out/'experiment.json',exp)
    snapshot=out/'source_snapshot';snapshot.mkdir()
    for f in files:shutil.copyfile(ROOT/f,snapshot/Path(f).name)
    write_json(out/'generation_status.json',dict(state='queued_after_primary',completed=1,total=2))


def run(out):
    exp=json.loads((out/'experiment.json').read_text());primary=Path(exp['primary_batch'])
    for f,h in exp['source_hashes'].items():assert sha(ROOT/f)==h,f
    for f,h in exp['config_hashes'].items():assert sha(out/f)==h,f
    while not (primary/'summary.json').exists():
        state=json.loads((primary/'generation_status.json').read_text())
        if state['state']=='failed':raise RuntimeError('Primary run failed; resolve before refinement')
        time.sleep(10)
    scene=exp['scenes'][0];folder=out/'scene_01/jepa_refined';status=dict(state='waiting_for_gpu0',completed=1,total=2)
    child=None;started=time.monotonic()
    try:
        with open(ROOT.parent/'.gpu0-research.lock','a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            while int(subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())<18*1024:time.sleep(15)
            env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',CUDA_DEVICE_ORDER='PCI_BUS_ID',OPENBLAS_NUM_THREADS='4',OMP_NUM_THREADS='4',NUMPY_MADVISE_HUGEPAGE='0',TOKENIZERS_PARALLELISM='false')
            cmd=[str(PYTHON),'-u',str(ROOT/'inference/scripts/run_refined_jepa_video.py'),'--config',str(out/'baseline_config.json'),
                '--physics-config',str(out/'spectral_config.json'),'--prompt',scene['prompt'],'--method','jepa-spectral','--device','cuda:0',
                '--world-device','cuda:0','--gpu-memory-fraction','.75','--seeds','42','--offload','model','--output-dir',str(folder)]
            with (out/'generation.log').open('x') as log:
                child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,pass_fds=(lock.fileno(),))
                status.update(state='generating',child_pid=child.pid);write_json(out/'generation_status.json',status);code=child.wait()
            child=None
            if code:raise RuntimeError(f'Refinement generation failed: {code}')
            m=json.loads((folder/'manifest.json').read_text());assert m['status']=='complete'
            sheet(folder/m['samples'][0]['file'],folder/'all_frames.jpg')
            status.update(state='complete',completed=2,child_pid=None,seconds=time.monotonic()-started)
    except BaseException as exc:
        if child is not None and child.poll() is None:child.terminate();child.wait(timeout=30)
        status.update(state='failed',error=repr(exc),child_pid=None);raise
    finally:write_json(out/'generation_status.json',status)
    evaluate(out);analyze(out)


def analyze(out):
    import imageio.v3 as iio
    exp=json.loads((out/'experiment.json').read_text());scores=json.loads((out/'evaluation/videocon/scores.json').read_text());rows=[];videos=[]
    for index,variant in enumerate(exp['variants'],1):
        folder=out/'scene_01'/variant;m=json.loads((folder/'manifest.json').read_text());sample=m['samples'][0];video=folder/sample['file'];videos.append(video)
        assert sha(video)==sample['sha256'];frames=iio.imread(video,plugin='FFMPEG')
        row=dict(variant=variant,video=str(video),video_sha256=sample['sha256'],generation_seconds=sample['generation_seconds'],
            pc=next(r['score'] for r in scores if r['scene']==index and r['metric']=='pc' and r['video_sha256']==sample['sha256']),
            sa=next(r['score'] for r in scores if r['scene']==index and r['metric']=='sa' and r['video_sha256']==sample['sha256']),
            mean_frame_difference=float(np.abs(np.diff(frames.astype(np.float32),axis=0)).mean()))
        if index==1:baseline=frames
        else:
            records=[json.loads(v) for v in (folder/sample['guidance_log']).read_text().splitlines()];updates=[r for r in records if r['kind']=='update']
            assert [r['step_index'] for r in updates]==[30,40] and records[-1]['exact_latent_match']
            row.update(updates=updates,accepted_steps=sum(r['status']=='applied' for r in updates),
                pixel_mae_from_baseline=float(np.abs(frames.astype(np.float32)-baseline.astype(np.float32)).mean()),
                raw_energy_before=updates[0]['energy_before'],raw_energy_after=updates[-1]['energy_after'],exact_terminal_rollout_match=True)
        rows.append(row)
    comparison=out/'scene_01_comparison.mp4';filters=[]
    for i,label in enumerate(['baseline','JEPA refined step']):filters.append(f"[{i}:v]scale=576:384,pad=iw:ih+40:0:40:color=black,drawtext=text='{label}':fontcolor=white:fontsize=19:x=8:y=10[v{i}]")
    filters.append('[v0][v1]hstack=inputs=2[v]')
    cmd=['ffmpeg','-hide_banner','-loglevel','error','-nostdin','-n','-filter_complex_threads','1']
    for video in videos:cmd+=['-i',str(video)]
    cmd+=['-filter_complex',';'.join(filters),'-map','[v]','-an','-c:v','libx264','-threads','2','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(comparison)]
    if not comparison.exists():subprocess.run(cmd,check=True)
    probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=width,height,avg_frame_rate,nb_read_frames','-of','json',str(comparison)],text=True))['streams'][0]
    assert (probe['width'],probe['height'],probe['avg_frame_rate'],int(probe['nb_read_frames']))==(1152,424,'8/1',49)
    summary=dict(state='complete',scene='hammer',n=1,conditions=rows,delta_pc=rows[1]['pc']-rows[0]['pc'],delta_sa=rows[1]['sa']-rows[0]['sa'],comparison=str(comparison),
        scope='Adaptive smaller-step follow-up after zero accepted corrections; one prompt, one seed, same full spectral objective; no PC-guided parameter choice.')
    write_json(out/'summary.json',summary);print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run','analyze']);p.add_argument('--output',type=Path,required=True);p.add_argument('--primary',type=Path);a=p.parse_args()
    if a.action=='prepare':prepare(a.output.resolve(),a.primary.resolve())
    elif a.action=='run':run(a.output.resolve())
    else:analyze(a.output.resolve())
