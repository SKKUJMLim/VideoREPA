"""Frozen five-callback guidance for the full user-authorized VideoPhy dataset."""
import argparse
import csv
import fcntl
from pathlib import Path
import shutil
import subprocess
import sys
from run_threeway_videophy import ROOT,PYTHON,read,save,sha,stamp,verify_protocol,complete_sample,probe_video,archive_partial
from run_jepa_strength_gpu3 import launch
from run_videophy_pair_gpu3 import MATCHED
import run_perturbation_frequency_gpu3 as frequency

SOURCE=ROOT/'runs/5b-perturbation-frequency-after-dataset-20261127'
DATASET=ROOT/'runs/5b-videophy-pair-gpu3-20261127'
STEPS=[25,30,35,40,45]


def validate(folder,scene,p):
    result=complete_sample(folder,scene['prompt'])
    if result is None:return None
    m,s,v=result
    for k in MATCHED:
        if m['config'][k]!=p['matched_generation'][k]:raise ValueError('Generation mismatch: '+k)
    if m['method']!='perturbation-clean' or m['cuda_visible_devices']!='3' or m['offload']!='model' or m['allow_tf32']:
        raise ValueError('Wrong guidance implementation/runtime')
    if m['physics']['config']!=p['physics']:raise ValueError('Guidance configuration mismatch')
    if m['perturbation_sources']!={k:p['source_hashes'][k] for k in m['perturbation_sources']}:
        raise ValueError('Guidance source mismatch')
    frequency.validate_trace(folder,STEPS)
    return result


def prepare(out):
    old=read(SOURCE/'experiment.json');dataset=read(DATASET/'experiment.json')
    verify_protocol(SOURCE,old);verify_protocol(DATASET,dataset)
    assert read(SOURCE/'status.json')['state']=='complete' and read(DATASET/'status.json')['state']=='complete'
    assert read(SOURCE/'preflight/summary.json')['state']=='passed'
    scenes=dataset['scenes'];assert len(scenes)==342 and {s['line_1based'] for s in scenes}==set(range(1,345))-{135,322}
    out.mkdir(parents=True,exist_ok=False)
    for f in ['baseline_config.json','guide5.json']:shutil.copy2(SOURCE/f,out/f)
    (out/'prompts.txt').write_text('\n'.join(s['prompt'] for s in scenes)+'\n')
    files=set(old['source_hashes'])|{'inference/scripts/run_perturbation_full_gpu3.py'}
    p=dict(created_at_utc=stamp(),physical_gpu=3,scenes=scenes,total_videos=342,new_videos=334,
        matched_generation=read(out/'baseline_config.json'),physics=read(out/'guide5.json'),
        source_files=dataset['source_files'],source_hashes={f:sha(ROOT/f) for f in sorted(files)},
        config_hashes={f:sha(out/f) for f in ['baseline_config.json','guide5.json','prompts.txt']},
        source_dataset=str(DATASET),source_guidance=str(SOURCE),
        predecessor_hashes={str(SOURCE/'experiment.json'):sha(SOURCE/'experiment.json'),str(DATASET/'experiment.json'):sha(DATASET/'experiment.json'),
                            str(SOURCE/'preflight/summary.json'):sha(SOURCE/'preflight/summary.json')},
        scope='Generate all344 detailed prompts except existing exclusions135/322, seed42. Reuse8 exact five-step outputs; generate334.',
        scheduled_steps=STEPS,excluded_lines=[135,322],reserved_validation_lines=[65,69,73,100,103,126,150,173,224,341],
        evaluation='Generation, trace/video integrity, final sensitivity, threeway comparison rendering only. No PC/SA evaluation, selection or tuning; reserved outputs remain unreviewed.',
        reuse='Original eight GPU3 guide5 videos/configs/logs copied unchanged, with source hashes; not new independent samples.',
        automatic_method_changes=False,automatic_research_continuation=False)
    assert p['physics']['guidance_steps']==STEPS and p['physics']['strength']==.01
    save(out/'experiment.json',p)
    for f in files:
        target=out/'source_snapshot'/f;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/f,target)
    reused=[]
    for scene in old['scenes']:
        source=SOURCE/f'line_{scene["line_1based"]:04d}'/'guide5';m,s,v=validate(source,scene,p)
        dest=out/source.parent.name/'guide5';shutil.copytree(source,dest)
        record=dict(line=scene['line_1based'],source=str(source),video_sha256=s['sha256'],manifest_sha256=sha(source/'manifest.json'))
        save(dest/'reuse_provenance.json',record)
        original=read(source.parent/'terminal_energy/summary.json')['guide5'];assert original['video_sha256']==s['sha256']
        (dest.parent/'terminal_energy').mkdir()
        save(dest.parent/'terminal_energy/summary.json',{'guide5':original})
        validate(dest,scene,p);reused.append(record)
    assert len(reused)==8
    save(out/'reuse_manifest.json',reused)
    save(out/'status.json',dict(state='prepared',physical_gpu=3,total_videos=342,completed_videos=8,reused_videos=8,new_completed_videos=0,completed_comparisons=0,child_pid=None))


def comparison(folder,scene,p):
    paths=[]
    for method in ['cogvideox','videorepa']:
        result=complete_sample(DATASET/folder.name/method,scene['prompt'])
        if result is None:raise ValueError('Missing completed comparison source')
        m,s,v=result
        for k in MATCHED:
            if m['config'][k]!=p['matched_generation'][k]:raise ValueError('Comparison config mismatch')
        paths.append(v)
    paths.append(validate(folder/'guide5',scene,p)[2])
    final=folder/'comparison.mp4';meta=folder/'comparison.json';hashes=[sha(v) for v in paths]
    if meta.exists():
        old=read(meta)
        if old['inputs_sha256']!=hashes or sha(final)!=old['sha256']:raise ValueError('Comparison changed')
        return
    labels=['CogVideoX-5B','VideoREPA-5B','CogVideoX + guidance 5 steps']
    filters=[f"[{i}:v]scale=576:384,pad=iw:ih+40:0:40:black,drawtext=text='{label}':expansion=none:fontcolor=white:fontsize=18:x=8:y=10[v{i}]" for i,label in enumerate(labels)]
    filters.append('[v0][v1][v2]hstack=inputs=3[v]')
    cmd=['ffmpeg','-y','-v','error','-nostdin','-filter_complex_threads','1']
    for video in paths:cmd+=['-i',str(video)]
    temp=folder/'comparison.partial.mp4'
    subprocess.run(cmd+['-filter_complex',';'.join(filters),'-map','[v]','-an','-c:v','libx264','-threads','2','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(temp)],check=True)
    subprocess.run(['ffmpeg','-v','error','-i',str(temp),'-f','null','-'],check=True);temp.replace(final)
    save(meta,dict(inputs=[str(v) for v in paths],inputs_sha256=hashes,video=str(final),sha256=sha(final),visual_review='not performed'))


def run(out):
    p=read(out/'experiment.json');status=dict(state='starting',physical_gpu=3,total_videos=342,completed_videos=0,reused_videos=8,new_completed_videos=0,completed_comparisons=0,child_pid=None)
    rows=[]
    with (out/'.batch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            verify_protocol(out,p)
            for f,digest in p['predecessor_hashes'].items():
                if sha(Path(f))!=digest:raise ValueError('Source protocol changed')
            status['completed_videos']=sum(validate(out/f'line_{s["line_1based"]:04d}'/'guide5',s,p) is not None for s in p['scenes'])
            status['new_completed_videos']=status['completed_videos']-8;save(out/'status.json',status)
            for scene in p['scenes']:
                verify_protocol(out,p);folder=out/f'line_{scene["line_1based"]:04d}';folder.mkdir(exist_ok=True);dest=folder/'guide5'
                status.update(active_line=scene['line_1based'],phase='generation')
                if validate(dest,scene,p) is None:
                    archive_partial(dest)
                    launch(out,status,frequency.command(out,dest,scene['prompt'],'baseline_config.json','guide5.json',True),folder/'guide5.log')
                    if validate(dest,scene,p) is None:raise RuntimeError('Worker returned without complete video')
                    status['completed_videos']+=1;status['new_completed_videos']+=1;save(out/'status.json',status)
                m,s,v=validate(dest,scene,p);save(dest/'video_validation.json',probe_video(v))
                energy_file=folder/'terminal_energy/summary.json'
                if not energy_file.exists():
                    archive_partial(folder/'terminal_energy');status.update(phase='final_video_energy')
                    launch(out,status,[str(PYTHON),'-u',str(Path(__file__)),'score','--output',str(folder),'--physics-config',str(out/'guide5.json')],folder/'terminal_energy.log')
                energy=read(energy_file)['guide5']
                if energy['video_sha256']!=s['sha256']:raise ValueError('Stale terminal energy')
                status.update(phase='comparison');save(out/'status.json',status);comparison(folder,scene,p)
                updates=frequency.validate_trace(dest,STEPS)
                rows.append(dict(line_1based=scene['line_1based'],video=str(v),sha256=s['sha256'],reused=(dest/'reuse_provenance.json').exists(),
                    generation_seconds=s['generation_seconds'],scheduled_updates=5,accepted_updates=sum(u['status']=='applied' for u in updates),
                    final_perturbation_energy=energy['energy_density'],comparison=str(folder/'comparison.mp4')))
                with (out/'videos.csv.tmp').open('w',newline='') as f:
                    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
                (out/'videos.csv.tmp').replace(out/'videos.csv')
                status['completed_comparisons']+=1;status.update(updated_at_utc=stamp());save(out/'status.json',status)
            status.update(state='complete',phase='complete',finished_at_utc=stamp(),active_line=None)
        except BaseException as exc:
            status.update(state='failed',error=repr(exc),updated_at_utc=stamp());raise
        finally:save(out/'status.json',status)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['prepare','run','score']);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--physics-config',type=Path)
    args=parser.parse_args()
    if args.action=='score':
        frequency.VARIANTS=['guide5'];frequency.score_terminal(args.output.resolve(),args.physics_config)
    else:(prepare if args.action=='prepare' else run)(args.output.resolve())
