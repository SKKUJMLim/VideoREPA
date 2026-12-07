"""Eight-scene baseline/5/50-step study, admitted only after full dataset finishes."""
import argparse
import csv
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'inference'))
from run_threeway_videophy import PYTHON,read,save,sha,stamp,verify_protocol,complete_sample,probe_video,archive_partial
from run_videophy_pair_gpu3 import MATCHED
from run_jepa_strength_gpu3 import launch

DATASET=ROOT/'runs/5b-videophy-pair-gpu3-20261127'
LINES=[32,12,26,59,111,133,171,257]
VARIANTS=['baseline','guide5','guide50']
SCHEDULES={'guide5':[25,30,35,40,45],'guide50':list(range(50))}


def prepare(out):
    source=read(DATASET/'experiment.json');verify_protocol(DATASET,source)
    out.mkdir(parents=True,exist_ok=False)
    base=read(DATASET/'baseline_config.json');physics=read(DATASET/'physics_config.json')
    save(out/'baseline_config.json',base)
    for variant,steps in SCHEDULES.items():
        save(out/f'{variant}.json',dict(physics,strength=.01,guidance_steps=steps,
            perturbation_epsilon=.01,perturbation_probes=4,perturbation_seed=20261127,
            perturbation_minimum_relative_decrease=.01,clean_audit_only=False))
    small=dict(base,num_inference_steps=2)
    save(out/'preflight_baseline.json',small)
    common=dict(read(out/'guide50.json'),guidance_steps=[0,1])
    save(out/'preflight_guided.json',common);save(out/'preflight_audit.json',dict(common,clean_audit_only=True))
    scenes=[next(s for s in source['scenes'] if s['line_1based']==line) for line in LINES]
    files=list(source['source_hashes'])+['inference/perturbation_sensitivity.py','inference/perturbation_clean_guidance.py',
        'inference/scripts/run_perturbation_guidance_video.py','inference/scripts/run_perturbation_frequency_gpu3.py',
        'inference/scripts/evaluate_videocon_pc_gpu3.py','inference/scripts/queue_perturbation_frequency.py',
        'inference/scripts/queue_projected_preflight.py',
        'inference/tests/test_perturbation_frequency.py']
    p=dict(created_at_utc=stamp(),physical_gpu=3,predecessor=str(DATASET),predecessor_protocol_sha256=sha(DATASET/'experiment.json'),
        scenes=scenes,variants=VARIANTS,total_videos=24,new_guided_videos=16,matched_generation=base,schedules=SCHEDULES,
        strength=.01,perturbation_epsilon=.01,perturbation_probes=4,perturbation_seed=20261127,minimum_relative_decrease=.01,
        analysis_protocol=source['analysis_protocol'],source_files=source['source_files'],
        source_hashes={f:sha(ROOT/f) for f in files},config_hashes={f.name:sha(f) for f in out.glob('*.json')},
        purpose='Test whether more frequent applications of the same finite sensitivity energy improve PC/SA/action under matched generation settings.',
        selection='Same eight phenomena as former strength pilot, including unfinished ink; fixed by existing prompt list, no new PC selection or heldout access.',
        energy='Finite one-sided pooled encoder sensitivity, not accurate local Jacobian trace or JEPA-SCORE.',
        acceptance='Strict >=1% nominal sensitivity reduction required (implemented as candidate < .99*nominal), same four probes for every candidate and step.',
        frequency='5 scheduled post-step callbacks versus all50. Calls0..48 evaluate next-timestep clean predictions; callback49 evaluates final latent directly.',
        initial_zero_snr='At t999 alpha=0, normalized epsilon-CFG residual is undefined; use its continuous alpha->0+ direction, normalized v-CFG residual. Explicitly logged, same1%latent RMS.',
        reuse='Reuse all eight exact matched dataset baseline videos with original generation/GPU provenance; no extra generation seeds.',
        admission='Require complete684/684,342/342 predecessor and inactive original driver/batch lock; then pass2-step baseline/no-update parity and actual guided terminal callback smoke.',
        evaluation='Independent VideoCon PC/SA, final MP4 perturbation energy, scheduled/accepted updates, logged candidate energies, pixel/motion summaries and full comparisons. No PC feedback to generation.',
        native_preflight_is_not_physics_evidence=True,visual_review_required=True,automatic_promotion=False,
        limitations=['One seed, development prompts, hypothesis-testing only; offline PC association was weak.',
            'All50 includes one final-latent refinement unlike the 5-step schedule; endpoint scope explicitly recorded.',
            'No prediction of full-runtime speedup from encoder-only timings; auxiliary denoiser/VAE cost measured.',
            'No resume of previous continuous-research queues or unrelated energy revisions.'])
    save(out/'experiment.json',p)
    for f in files:
        target=out/'source_snapshot'/f;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/f,target)
    save(out/'status.json',dict(state='waiting_for_dataset_completion',physical_gpu=3,total_videos=24,completed_videos=0,completed_scenes=0))


def command(out,folder,prompt,config,physics,guided):
    return [str(PYTHON),'-u',str(ROOT/('inference/scripts/run_perturbation_guidance_video.py' if guided else 'inference/cogvideox_baseline.py')),
        '--config',str(out/config),'--physics-config',str(out/physics),'--prompt',prompt,'--method','jepa-spectral' if guided else 'baseline',
        '--device','cuda:0','--world-device','cuda:0','--gpu-memory-fraction','.75','--seeds','42','--offload','model','--output-dir',str(folder)]


def validate_trace(folder,steps):
    m=read(folder/'manifest.json');sample=m['samples'][0]
    records=[__import__('json').loads(line) for line in (folder/sample['guidance_log']).read_text().splitlines()]
    updates=[r for r in records if r['kind']=='update'];checks=[r for r in records if r['kind']=='next_prediction_verification']
    n=m['config']['num_inference_steps']
    if [r['step_index'] for r in updates]!=steps:raise RuntimeError('Wrong scheduled update count')
    if [r['step_index'] for r in checks]!=[s+1 for s in steps if s<n-1] or not all(r['exact_clean_prediction_match'] for r in checks):
        raise RuntimeError('Native next-clean parity failed')
    for r in updates:
        if not r['main_history_unchanged'] or len(r['attempts'])!=2:raise RuntimeError('Bad guidance record')
        if r['status']=='applied' and not r['energy_after']<r['energy_before']*.99:raise RuntimeError('Invalid accepted candidate')
        if r['status']=='rejected_all_candidates' and r['energy_after']!=r['energy_before']:raise RuntimeError('Rejected candidate changed energy')
        if r['step_index']==n-1 and not r.get('terminal_return_verified'):raise RuntimeError('Missing terminal check')
    return updates


def preflight(out,status,p):
    target=out/'preflight';target.mkdir(exist_ok=True);prompt=p['scenes'][0]['prompt']
    if (target/'summary.json').exists():
        if read(target/'summary.json')['state']!='passed':raise RuntimeError('Preflight not passed')
        return
    results={}
    for name,cfg,guided in [('baseline','preflight_guided.json',False),('audit','preflight_audit.json',True),('guided','preflight_guided.json',True)]:
        folder=target/name
        if complete_sample(folder,prompt) is None:
            archive_partial(folder);status.update(phase='native_preflight',active_variant=name)
            launch(out,status,command(out,folder,prompt,'preflight_baseline.json',cfg,guided),target/f'{name}.log')
        results[name]=complete_sample(folder,prompt)
        probe_video(results[name][2])
    if results['baseline'][1]['sha256']!=results['audit'][1]['sha256']:
        raise RuntimeError('Native no-update video does not match baseline exactly')
    audit_records=[__import__('json').loads(v) for v in (target/'audit'/results['audit'][1]['guidance_log']).read_text().splitlines()]
    if [r['step_index'] for r in audit_records if r['kind']=='audit']!=[0,1]:raise RuntimeError('Missing audit callbacks')
    if not any(r['kind']=='next_prediction_verification' and r['exact_clean_prediction_match'] for r in audit_records):
        raise RuntimeError('Missing native no-update parity')
    updates=validate_trace(target/'guided',[0,1])
    save(target/'summary.json',dict(state='passed',no_update_video_exact_match=True,scheduled_updates=len(updates),
        baseline_sha256=results['baseline'][1]['sha256'],audit_sha256=results['audit'][1]['sha256'],guided_sha256=results['guided'][1]['sha256'],
        note='Two-step sampler/terminal smoke only, not physical-quality evidence',created_at_utc=stamp()))


def validate(folder,scene,variant,p):
    result=complete_sample(folder,scene['prompt'])
    if result is None:return None
    m,s,v=result
    for k in MATCHED:
        if m['config'][k]!=p['matched_generation'][k]:raise ValueError('Mismatched generation '+k)
    if m['offload']!='model' or m['allow_tf32']:raise ValueError('Wrong runtime settings')
    if variant=='baseline':
        if m['method']!='original_cogvideox_5b':raise ValueError('Wrong baseline')
        provenance=read(folder/'reuse_provenance.json')
        if provenance['video_sha256']!=s['sha256'] or provenance['manifest_sha256']!=sha(folder/'manifest.json'):
            raise ValueError('Wrong baseline provenance')
    else:
        if m['method']!='perturbation-clean' or m['cuda_visible_devices']!='3':raise ValueError('Wrong guided method/GPU')
        if m['physics']['config']!=read(Path(p['batch'])/f'{variant}.json'):raise ValueError('Changed physics settings')
    return result


def evaluation_inputs(folder,scene,p):
    out=folder/'evaluation';out.mkdir(exist_ok=True);scenes=[]
    for i,v in enumerate(VARIANTS,1):
        m,s,video=validate(folder/v,scene,v,p);dest=out/f'scene_{i:02d}'/'baseline';dest.mkdir(parents=True,exist_ok=True)
        link=dest/s['file']
        if not link.exists():link.symlink_to(video.resolve())
        save(dest/'manifest.json',m);scenes.append(dict(name=v,prompt=scene['prompt'],caption=scene['caption']))
    save(out/'experiment.json',dict(scenes=scenes,physical_gpu=3,analysis_protocol=p['analysis_protocol']))
    return out


def score_terminal(folder,config):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='3':raise RuntimeError('GPU3 only')
    import torch,imageio.v3 as iio
    from types import SimpleNamespace
    from physics_guidance import VJEPA2Tokens
    from reference.cogvideo_guidance import PhysicsGuidanceConfig,VJEPAPhysicsGuidance
    from perturbation_clean_guidance import PerturbationScorer
    torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(.60)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    enc=VJEPA2Tokens(ROOT,read(config),torch.device('cuda:0'));enc.encoder.use_activation_checkpointing=False
    ref=SimpleNamespace(config=PhysicsGuidanceConfig(num_frames=16),crop_size=(256,256),device=torch.device('cuda:0'),dtype=torch.float32,
        image_mean=enc.mean.permute(0,2,1,3,4),image_std=enc.std.permute(0,2,1,3,4))
    target=folder/'terminal_energy';target.mkdir(exist_ok=True);values={}
    for variant in VARIANTS:
        m=read(folder/variant/'manifest.json');s=m['samples'][0];video=folder/variant/s['file']
        if sha(video)!=s['sha256']:raise ValueError('Video hash changed')
        frames=iio.imread(video,plugin='FFMPEG')
        x=torch.from_numpy(frames.copy()).permute(3,0,1,2)[None].to('cuda',torch.float32)/127.5-1
        normalized=VJEPAPhysicsGuidance._preprocess(ref,x).permute(0,2,1,3,4).contiguous()
        scorer=PerturbationScorer(enc,target/variant)
        values[variant]=scorer(normalized,dict(variant=variant,video_sha256=s['sha256'],energy_scope='Final exported MP4, not clean estimate'))
    save(target/'summary.json',values)


def summarize(folder,scene,p):
    import imageio.v3 as iio,numpy as np
    from PIL import Image,ImageDraw
    scores=read(folder/'evaluation/videocon/scores.json');energies=read(folder/'terminal_energy/summary.json')
    rows=[];videos=[]
    for i,v in enumerate(VARIANTS,1):
        m,s,video=validate(folder/v,scene,v,p);frames=iio.imread(video,plugin='FFMPEG')
        if frames.shape!=(49,480,720,3):raise ValueError('Wrong frames')
        if v=='baseline':base=frames.copy()
        row=dict(line=scene['line_1based'],variant=v,video=str(video),sha256=s['sha256'],generation_seconds=s['generation_seconds'],
            pixel_mae_vs_baseline=float(np.abs(frames.astype(np.float32)-base.astype(np.float32)).mean()),
            mean_frame_difference=float(np.abs(np.diff(frames.astype(np.float32),axis=0)).mean()))
        for metric in ['pc','sa']:
            score=next(r for r in scores if r['scene']==i and r['metric']==metric and r['video_sha256']==s['sha256'])
            row[metric]=score['score'];row[metric+'_fp32']=score['score_fp32']
            row['delta_'+metric]=row[metric]-(rows[0][metric] if rows else row[metric])
        if energies[v]['video_sha256']!=s['sha256']:raise ValueError('Stale terminal energy')
        row['final_perturbation_energy']=energies[v]['energy_density']
        if v!='baseline':
            updates=validate_trace(folder/v,SCHEDULES[v]);row['scheduled_updates']=len(updates)
            row['accepted_updates']=sum(u['status']=='applied' for u in updates)
            row['candidate_energy_seconds']=sum(c['energy_seconds'] for u in updates for c in [u['nominal'],*u['attempts']])
            row['guidance_callback_seconds']=sum(u['seconds'] for u in updates)
            row['candidate_evaluation_seconds']=sum(c['evaluation_seconds'] for u in updates for c in [u['nominal'],*u['attempts']])
        sheet=Image.new('RGB',(1568,1190),'#181818');draw=ImageDraw.Draw(sheet)
        for j,frame in enumerate(frames):
            tile=Image.fromarray(frame);tile.thumbnail((224,149));x,y=j%7*224,j//7*170
            sheet.paste(tile,(x,y));draw.text((x+4,y+151),f'{j:02d} {j/8:.3f}s',fill='white')
        sheet.save(folder/v/'all_frames.jpg',quality=90);rows.append(row);videos.append(video)
    labels=['CogVideoX baseline','Perturbation guidance - 5 steps','Perturbation guidance - 50 steps']
    filters=[f"[{i}:v]scale=576:384,pad=iw:ih+40:0:40:black,drawtext=text='{label}':expansion=none:fontcolor=white:fontsize=18:x=8:y=10[v{i}]" for i,label in enumerate(labels)]
    filters.append('[v0][v1][v2]hstack=inputs=3[v]')
    cmd=['ffmpeg','-y','-v','error','-nostdin','-filter_complex_threads','1']
    for video in videos:cmd+=['-i',str(video)]
    comparison=folder/'comparison.mp4'
    subprocess.run(cmd+['-filter_complex',';'.join(filters),'-map','[v]','-an','-c:v','libx264','-threads','2','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(comparison)],check=True)
    subprocess.run(['ffmpeg','-v','error','-i',str(comparison),'-f','null','-'],check=True)
    save(folder/'summary.json',dict(state='complete',scene=scene,conditions=rows,comparison=str(comparison),comparison_sha256=sha(comparison),visual_review='pending',automatic_promotion=False))


def run(out):
    p=read(out/'experiment.json');p['batch']=str(out)
    status=dict(state='starting',physical_gpu=3,completed_videos=0,completed_scenes=0,total_videos=24,total_scenes=8,child_pid=None)
    with (out/'.batch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            verify_protocol(out,p)
            predecessor=read(DATASET/'status.json')
            if predecessor.get('state')!='complete' or predecessor.get('completed_videos')!=684 or predecessor.get('completed_pairs')!=342:
                raise RuntimeError('Full GPU3 dataset not complete')
            preflight(out,status,p)
            for scene in p['scenes']:
                verify_protocol(out,p);folder=out/f'line_{scene["line_1based"]:04d}';folder.mkdir(exist_ok=True)
                status.update(active_line=scene['line_1based'])
                for variant in VARIANTS:
                    dest=folder/variant;status.update(phase='generation',active_variant=variant)
                    if not (dest/'manifest.json').exists() or complete_sample(dest,scene['prompt']) is None:
                        archive_partial(dest)
                        if variant=='baseline':
                            source=DATASET/folder.name/'cogvideox';m,s,video=complete_sample(source,scene['prompt'])
                            dest.mkdir();shutil.copy2(source/'manifest.json',dest/'manifest.json');(dest/s['file']).symlink_to(video.resolve())
                            save(dest/'reuse_provenance.json',dict(source=str(source),manifest_sha256=sha(source/'manifest.json'),video_sha256=s['sha256']))
                        else:
                            launch(out,status,command(out,dest,scene['prompt'],'baseline_config.json',f'{variant}.json',True),folder/f'{variant}.log')
                    _,_,video=validate(dest,scene,variant,p);probe_video(video)
                    if variant!='baseline':validate_trace(dest,SCHEDULES[variant])
                    status['completed_videos']+=1;save(out/'status.json',status)
                if not (folder/'terminal_energy/summary.json').exists():
                    status.update(phase='terminal_perturbation_energy',active_variant='all_three')
                    launch(out,status,[str(PYTHON),'-u',str(Path(__file__)),'score','--output',str(folder),'--physics-config',str(out/'guide5.json')],folder/'terminal_energy.log')
                evaluation=evaluation_inputs(folder,scene,p)
                if not (evaluation/'videocon/status.json').exists() or read(evaluation/'videocon/status.json')['state']!='complete':
                    archive_partial(evaluation/'videocon');status.update(phase='pc_sa',active_variant='all_three')
                    launch(out,status,[str(ROOT/'T2V_videocon/bin/python'),'-u',str(ROOT/'inference/scripts/evaluate_videocon_pc_gpu3.py'),'--batch',str(evaluation)],folder/'videocon.log',own_lock=False,minimum_free_mib=19*1024)
                summarize(folder,scene,p);status['completed_scenes']+=1;status.update(updated_at_utc=stamp());save(out/'status.json',status)
                summaries=[read(f) for f in out.glob('line_*/summary.json')]
                rows=[r for s in summaries for r in s['conditions']];keys=sorted(set().union(*(r.keys() for r in rows)))
                with (out/'results.csv').open('w',newline='') as f:
                    writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(rows)
            status.update(state='complete',finished_at_utc=stamp(),visual_review_required=True)
        except BaseException as exc:
            status.update(state='failed',error=repr(exc),updated_at_utc=stamp());raise
        finally:save(out/'status.json',status)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','run','score']);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--physics-config',type=Path)
    args=parser.parse_args();out=args.output.resolve()
    if args.action=='score':score_terminal(out,args.physics_config)
    else:globals()[args.action](out)
