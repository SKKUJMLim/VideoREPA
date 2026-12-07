"""Separate development comparison of already-declared energy revisions.

Preparation requires a completed pilot, a human/agent-reviewed global strength
selection record, and the passed native projected scorer preflight. No automatic
promotion, validation-set access, per-video PC selection, or current-batch edits.
"""
import argparse
import fcntl
import json
import shutil
import subprocess
from pathlib import Path

from run_threeway_videophy import (ROOT, PYTHON, STEPS, read, save, sha, stamp,
    verify_protocol, complete_sample, archive_partial, probe_video, energy_trace)
from run_jepa_strength_gpu3 import launch, STRENGTHS, SCENES

AUDIT = ROOT / 'runs/5b-energy-revision-audit-20261126'
METHODS = {
    'exact_fixed': ('run_regularized_jepa_video.py', 'jepa-clean-fixed-gain'),
    'regularized': ('run_regularized_jepa_video.py', 'jepa-regularized-clean'),
    'projected64': ('run_projected_jepa_video.py', 'jepa-fixed-projected-clean'),
    'positive_control': ('run_signed_residual_control.py', 'fixed-signed-residual-control'),
    'negative_control': ('run_signed_residual_control.py', 'fixed-signed-residual-control'),
}
VARIANTS = ['baseline', 'exact_relative', *METHODS]
MATCHED = ['model_id', 'revision', 'dtype', 'scheduler', 'height', 'width',
    'num_frames', 'num_inference_steps', 'guidance_scale', 'use_dynamic_cfg', 'fps', 'seeds']


def check_admission(pilot, selection, native):
    with (pilot / '.batch.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('The fixed pilot driver is still live') from exc
    status = read(pilot / 'status.json')
    if status['state'] != 'complete' or status['completed_videos'] != 32 or status['completed_scenes'] != 8:
        raise RuntimeError('The fixed GPU3 pilot must finish all32 videos/eight scenes first')
    choice = read(selection)
    if choice.get('strength') not in STRENGTHS.values() or choice.get('reviewed_lines') != list(SCENES):
        raise ValueError('Select one global pilot strength after reviewing all eight development lines')
    if choice.get('selection_scope') != 'development_only' or not choice.get('rationale'):
        raise ValueError('Record development-only PC/SA/action tradeoffs, including failures')
    summary = read(pilot / 'pilot_summary.json')
    if summary['completed_scenes'] != 8 or choice.get('pilot_summary_sha256') != sha(pilot / 'pilot_summary.json'):
        raise ValueError('Strength selection does not identify the complete pilot summary')
    for line in SCENES:
        scene = read(pilot / f'line_{line:04d}/summary.json')
        if scene['state'] != 'complete': raise RuntimeError('Incomplete pilot scene')
        if choice.get('visual_review_sha256', {}).get(str(line)) != sha(pilot / f'line_{line:04d}/strength_visual_review.json'):
            raise ValueError('Missing/stale all-strength visual review for pilot scene')
    if read(native / 'summary.json')['state'] != 'passed':
        raise RuntimeError('Native projected scorer preflight has not passed')
    projection = read(AUDIT / 'projected_logvolume/followup_protocol.json')
    native_protocol = read(native / 'protocol.json')
    if native_protocol['rank'] != 64 or native_protocol['projection_sha256'] != projection['projection_sha256']:
        raise ValueError('Native preflight used a different projection')
    for path, digest in native_protocol['source_sha256'].items():
        if sha(ROOT / path) != digest: raise ValueError('Native preflight source changed: '+path)
    return choice, projection


def physics_configs(base, strength, regularizer, projection):
    common = dict(base, strength=strength, guidance_steps=STEPS,
        minimum_mean_log_gain=.001, clean_audit_only=False)
    return {
        'exact_fixed': dict(common, spectral_regularizer=0.),
        'regularized': dict(common, spectral_regularizer=regularizer),
        'projected64': dict(common, **{k: projection[k] for k in ['projection_rank', 'projection_path', 'projection_sha256']}),
        'positive_control': dict(common, fixed_proposal_sign=1),
        'negative_control': dict(common, fixed_proposal_sign=-1),
    }


def prepare(out, pilot, selection, native):
    choice, projection = check_admission(pilot, selection, native)
    original = read(pilot / 'experiment.json'); verify_protocol(pilot, original)
    followup = read(AUDIT / 'followup_proposal_v2.json')
    if [s['line_1based'] for s in original['scenes']] != list(SCENES): raise ValueError('Wrong development prompts')
    out.mkdir(parents=True, exist_ok=False)
    save(out / 'baseline_config.json', original['matched_generation'])
    configs = physics_configs(read(pilot / 'alpha_010.json'), choice['strength'], followup['regularizer'], projection)
    for name, config in configs.items(): save(out / (name+'.json'), config)
    files = set(original['source_hashes']) | {
        'inference/scripts/run_energy_followup_gpu3.py', 'inference/scripts/score_energy_followup_gpu3.py',
        'inference/regularized_jepa_guidance.py', 'inference/projected_jepa_guidance.py',
        'inference/signed_residual_control.py', 'inference/scripts/audit_spectral_regularization.py',
        'inference/scripts/audit_projected_logvolume.py',
        *('inference/scripts/'+v[0] for v in METHODS.values())}
    dependencies = [selection, pilot/'pilot_summary.json', native/'summary.json', native/'protocol.json',
        AUDIT/'followup_proposal_v2.json', AUDIT/'projected_logvolume/followup_protocol.json',
        AUDIT/'signed_direction_control_proposal.json', Path(projection['projection_path'])]
    dependencies += [pilot/'experiment.json', *(pilot/f for f in original['config_hashes'])]
    chosen_variant = next(k for k,v in STRENGTHS.items() if v == choice['strength'])
    for scene in original['scenes']:
        parent = pilot/f'line_{scene["line_1based"]:04d}'
        dependencies += [parent/'summary.json', parent/'strength_visual_review.json']
        for variant in ['baseline', chosen_variant]:
            source = parent/variant
            manifest, sample, _ = complete_sample(source, scene['prompt'])
            dependencies.append(source/'manifest.json')
            if variant != 'baseline': dependencies.append(source/sample['guidance_log'])
    protocol = dict(created_at_utc=stamp(), phase='development', physical_gpu=3,
        pilot=str(pilot), native=str(native), strength=choice['strength'], selection=str(selection),
        scenes=original['scenes'], variants=VARIANTS, matched_generation=original['matched_generation'],
        analysis_protocol=original['analysis_protocol'], source_files=original['source_files'],
        source_hashes={f:sha(ROOT/f) for f in sorted(files)},
        config_hashes={f:sha(out/f) for f in ['baseline_config.json', *(n+'.json' for n in METHODS)]},
        dependencies={str(p):sha(p) for p in dependencies},
        reused_conditions=['baseline', 'exact_relative'], newly_generated_conditions=list(METHODS),
        reserved_validation_lines=followup['reserved_validation_lines'],
        limitations=['Development only; no automatic promotion to independent validation.',
            'Fixed sign has five applied updates; energy-selected methods may reject updates.',
            'Final MP4 energy uses complete original JEPA score, not the projected objective.',
            'Scorer preflight is separate from callback parity verified during actual generation.'])
    save(out/'experiment.json', protocol)
    for f in files:
        dst=out/'source_snapshot'/f; dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(ROOT/f,dst)
    save(out/'status.json', dict(state='prepared', completed_videos=0, completed_scenes=0, physical_gpu=3))


def check_protocol(out, protocol):
    verify_protocol(out, protocol)
    for path, digest in protocol['dependencies'].items():
        if sha(path) != digest: raise RuntimeError('Follow-up dependency changed: '+path)
    check_admission(Path(protocol['pilot']), Path(protocol['selection']), Path(protocol['native']))


def validate_condition(folder, scene, variant, protocol):
    result = complete_sample(folder, scene['prompt'])
    if result is None: return None
    manifest, sample, video = result
    if any(manifest['config'][k] != protocol['matched_generation'][k] for k in MATCHED):
        raise ValueError('Unmatched generation settings')
    if manifest['cuda_visible_devices'] != '3' or manifest['offload'] != 'model':
        raise ValueError('Wrong GPU/offload')
    method = {'baseline':'original_cogvideox_5b', 'exact_relative':'jepa-clean'}.get(variant)
    if method is None: method = METHODS[variant][1]
    if manifest['method'] != method: raise ValueError('Wrong method label')
    if variant != 'baseline':
        config = manifest['physics']['config']
        if config['strength'] != protocol['strength'] or config['guidance_steps'] != STEPS:
            raise ValueError('Wrong strength/schedule')
        if variant == 'exact_relative' and config['minimum_relative_energy_decrease'] != .001:
            raise ValueError('Wrong reused legacy acceptance threshold')
        if variant in METHODS and config != read(folder.parent.parent/(variant+'.json')):
            raise ValueError('Wrong objective configuration')
    return result


def validate_trace(folder, variant):
    if variant == 'baseline': return []
    if variant not in ('positive_control','negative_control'): return energy_trace(folder)
    manifest = read(folder/'manifest.json')
    records = [json.loads(x) for x in (folder/manifest['samples'][0]['guidance_log']).read_text().splitlines()]
    updates = [r for r in records if r['kind']=='control_update']
    checks = [r for r in records if r['kind']=='next_prediction_verification']
    sign = 1 if variant=='positive_control' else -1
    if ([r['step_index'] for r in updates] != STEPS or
        [r['step_index'] for r in checks] != [s+1 for s in STEPS] or
        not all(r['exact_clean_prediction_match'] for r in checks) or
        not all(r['fixed_sign']==sign and r['energy_evaluations']==0 and r['main_history_unchanged'] for r in updates)):
        raise ValueError('Incomplete signed control or native prediction parity')
    if any(r['kind']=='update' for r in records): raise ValueError('Energy selection in signed control')
    return updates


def evaluation_inputs(folder, scene, protocol):
    out=folder/'evaluation'; out.mkdir(exist_ok=True)
    scenes=[]
    for i, variant in enumerate(VARIANTS,1):
        m,s,video=validate_condition(folder/variant,scene,variant,protocol)
        dest=out/f'scene_{i:02d}'/'baseline'; dest.mkdir(parents=True,exist_ok=True)
        link=dest/s['file']
        if not link.exists(): link.symlink_to(video.resolve())
        if sha(link)!=s['sha256']: raise ValueError('Stale evaluation video')
        save(dest/'manifest.json',m)
        scenes.append(dict(name=variant,prompt=scene['prompt'],caption=scene['caption']))
    save(out/'experiment.json',dict(scenes=scenes,physical_gpu=3,analysis_protocol=protocol['analysis_protocol']))
    return out


def summarize(folder,scene,protocol):
    import imageio.v3 as iio
    import numpy as np
    from PIL import Image,ImageDraw
    scores=read(folder/'evaluation/videocon/scores.json'); energies=read(folder/'terminal_energy/summary.json')
    rows=[]; videos=[]
    for i,variant in enumerate(VARIANTS,1):
        m,s,video=validate_condition(folder/variant,scene,variant,protocol); updates=validate_trace(folder/variant,variant)
        frames=iio.imread(video,plugin='FFMPEG')
        if frames.shape!=(49,480,720,3): raise ValueError('Wrong decoded video dimensions')
        if i==1: baseline=frames.copy()
        sheet=Image.new('RGB',(1568,1190),'#181818'); draw=ImageDraw.Draw(sheet)
        for j,frame in enumerate(frames):
            tile=Image.fromarray(frame); tile.thumbnail((224,149)); x,y=j%7*224,j//7*170
            sheet.paste(tile,(x,y)); draw.text((x+4,y+151),f'{j:02d} {j/8:.3f}s',fill='white')
        sheet.save(folder/variant/'all_frames.jpg',quality=90)
        if energies[variant]['video_sha256']!=s['sha256']: raise ValueError('Stale terminal energy')
        row=dict(variant=variant,video=str(video),sha256=s['sha256'],generation_seconds=s['generation_seconds'],
            reused=variant in protocol['reused_conditions'],final_exact_energy=energies[variant]['energy_density'],
            pixel_mae_vs_baseline=float(np.abs(frames.astype(np.float32)-baseline.astype(np.float32)).mean()),
            mean_frame_difference=float(np.abs(np.diff(frames.astype(np.float32),axis=0)).mean()),
            accepted_updates=sum(u['status']=='applied' for u in updates),
            energy_evaluation_seconds=sum(c['energy_seconds'] for u in updates if u['kind']=='update' for c in [u['nominal']]+u['attempts']))
        for metric in ['pc','sa']:
            matches=[r for r in scores if r['scene']==i and r['metric']==metric and r['video_sha256']==s['sha256']]
            if len(matches)!=1: raise ValueError('Missing/duplicate PC/SA record')
            for suffix,key in [('', 'score'),('_fp32','score_fp32')]:
                row[metric+suffix]=matches[0][key]
                row['delta_'+metric+suffix]=row[metric+suffix]-(rows[0][metric+suffix] if rows else row[metric+suffix])
        rows.append(row);videos.append(video)
    comparisons=[]
    for variant,video in zip(VARIANTS[1:],videos[1:]):
        target=folder/('baseline_vs_'+variant+'.mp4')
        filters="[0:v]scale=576:384,pad=iw:ih+40:0:40:black,drawtext=text='Baseline':fontcolor=white:x=8:y=10[a];[1:v]scale=576:384,pad=iw:ih+40:0:40:black,drawtext=text='"+variant+"':fontcolor=white:x=8:y=10[b];[a][b]hstack[v]"
        subprocess.run(['ffmpeg','-y','-v','error','-nostdin','-filter_complex_threads','1','-i',str(videos[0]),'-i',str(video),'-filter_complex',filters,'-map','[v]','-an','-c:v','libx264','-threads','2','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(target)],check=True)
        subprocess.run(['ffmpeg','-v','error','-i',str(target),'-f','null','-'],check=True)
        comparisons.append(dict(path=str(target),sha256=sha(target)))
    save(folder/'summary.json',dict(state='complete',scene=scene,conditions=rows,comparisons=comparisons,
        visual_review='pending; contact sheets do not establish physical improvement',promotion=False))


def run(out):
    protocol=read(out/'experiment.json'); status=dict(state='starting',physical_gpu=3,completed_videos=0,completed_scenes=0)
    with (out/'.batch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            check_protocol(out,protocol)
            for scene in protocol['scenes']:
                check_protocol(out,protocol)
                folder=out/f'line_{scene["line_1based"]:04d}';folder.mkdir(exist_ok=True)
                status.update(active_line=scene['line_1based'])
                for variant in VARIANTS:
                    dest=folder/variant;status.update(phase='generation',active_variant=variant)
                    if validate_condition(dest,scene,variant,protocol) is None:
                        archive_partial(dest)
                        if variant in protocol['reused_conditions']:
                            source_variant='baseline' if variant=='baseline' else next(k for k,v in STRENGTHS.items() if v==protocol['strength'])
                            source=Path(protocol['pilot'])/folder.name/source_variant
                            validate_condition(source,scene,variant,protocol)
                            dest.mkdir();m,s,video=complete_sample(source,scene['prompt'])
                            # Copy small records; reference retained matched MP4, never modify the original.
                            for f in source.iterdir():
                                if f.is_file() and f.suffix!='.mp4': shutil.copy2(f,dest/f.name)
                            (dest/s['file']).symlink_to(video.resolve())
                            save(dest/'reuse_provenance.json',dict(source=str(source),manifest_sha256=sha(source/'manifest.json'),video_sha256=s['sha256']))
                        else:
                            command=[str(PYTHON),'-u',str(ROOT/'inference/scripts'/METHODS[variant][0]),'--config',str(out/'baseline_config.json'),'--physics-config',str(out/(variant+'.json')),'--prompt',scene['prompt'],'--method','jepa-spectral','--device','cuda:0','--world-device','cuda:0','--gpu-memory-fraction','.75','--seeds','42','--offload','model','--output-dir',str(dest)]
                            launch(out,status,command,folder/(variant+'.log'))
                    _,_,video=validate_condition(dest,scene,variant,protocol);probe_video(video);validate_trace(dest,variant)
                    status['completed_videos']+=1;save(out/'status.json',status)
                if not (folder/'terminal_energy/summary.json').exists():
                    status.update(phase='terminal_exact_energy',active_variant='all')
                    launch(out,status,[str(PYTHON),'-u',str(ROOT/'inference/scripts/score_energy_followup_gpu3.py'),'--scene-dir',str(folder),'--physics-config',str(out/'exact_fixed.json')],folder/'terminal_energy.log')
                evaluation=evaluation_inputs(folder,scene,protocol)
                if not (evaluation/'videocon/status.json').exists() or read(evaluation/'videocon/status.json')['state']!='complete':
                    archive_partial(evaluation/'videocon');status.update(phase='pc_sa_evaluation',active_variant='all')
                    launch(out,status,[str(ROOT/'T2V_videocon/bin/python'),'-u',str(ROOT/'inference/scripts/evaluate_videocon_pc_gpu3.py'),'--batch',str(evaluation)],folder/'videocon.log',own_lock=False,minimum_free_mib=19*1024)
                summarize(folder,scene,protocol);status['completed_scenes']+=1;save(out/'status.json',status)
            status.update(state='complete',visual_review_required=True)
        except BaseException as exc:
            status.update(state='failed',error=repr(exc));raise
        finally: save(out/'status.json',dict(status,updated_at_utc=stamp()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','run']);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--pilot',type=Path,default=ROOT/'runs/5b-jepa-strength-gpu3-20261126');p.add_argument('--selection',type=Path);p.add_argument('--native',type=Path,default=ROOT/'runs/5b-projected-native-after-pilot-20261127/native')
    a=p.parse_args()
    if a.action=='prepare':
        if a.selection is None: p.error('prepare requires --selection after complete pilot review')
        prepare(a.output.resolve(),a.pilot.resolve(),a.selection.resolve(),a.native.resolve())
    else: run(a.output.resolve())
