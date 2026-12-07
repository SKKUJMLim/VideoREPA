"""User-requested full detailed VideoPhy CogVideoX/VideoREPA generation on GPU3.

Existing matched videos are copied with explicit provenance. No PC/energy
selection or quality exclusions. Historical GPU0 artifacts keep their labels.
"""
import argparse
import csv
import fcntl
from pathlib import Path
import shutil
import subprocess

from run_threeway_videophy import (ROOT, PYTHON, read, save, sha, stamp,
    complete_sample, probe_video, verify_protocol, archive_partial)
from run_jepa_strength_gpu3 import launch

SOURCE = ROOT / 'runs/5b-threeway-videophy-20261126'
VARIANTS = ['cogvideox', 'videorepa']
MATCHED = ['model_id', 'revision', 'dtype', 'scheduler', 'height', 'width',
    'num_frames', 'num_inference_steps', 'guidance_scale', 'use_dynamic_cfg', 'fps', 'seeds']


def validate(folder, scene, variant, protocol, *, imported=False):
    result = complete_sample(folder, scene['prompt'])
    if result is None:
        return None
    m, sample, video = result
    for key in MATCHED:
        if m['config'][key] != protocol['matched_generation'][key]:
            raise ValueError(f'Mismatched {key}: {folder}')
    expected = 'videorepa_5b' if variant == 'videorepa' else 'original_cogvideox_5b'
    if m['method'] != expected or m['offload'] != 'model' or m['allow_tf32']:
        raise ValueError('Wrong generator, offload or TF32 setting')
    if variant == 'videorepa':
        if m['videorepa']['sha256'] != protocol['lora']['sha256'] or m['videorepa']['fusion_scale'] != .5:
            raise ValueError('Wrong VideoREPA weights/scale')
    if imported:
        if m['cuda_visible_devices'] != '0':
            raise ValueError('Unexpected historical GPU')
    elif m['cuda_visible_devices'] != '3':
        record = Path(folder) / 'reused_from.json'
        if not record.exists():
            raise ValueError('New generation must use GPU3')
        r = read(record)
        if r['video_sha256'] != sample['sha256'] or r['manifest_sha256'] != sha(Path(folder)/'manifest.json'):
            raise ValueError('Reused artifact changed')
        if m['cuda_visible_devices'] != r['original_physical_gpu']:
            raise ValueError('Incorrect reuse provenance')
    return result


def prepare(out):
    old = read(SOURCE/'experiment.json')
    verify_protocol(SOURCE, old)
    out.mkdir(parents=True, exist_ok=False)
    for name in ['baseline_config.json', 'physics_config.json', 'prompts.txt',
                 'T2V_cogvideox.freeze.txt', 'T2V_videocon.freeze.txt']:
        shutil.copy2(SOURCE/name, out/name)
    p = dict(old)
    p.update(created_at_utc=stamp(), physical_gpu=3, variants=VARIANTS,
        total_videos=len(old['scenes'])*2, matched_generation=read(out/'baseline_config.json'),
        scope='344 detailed VideoPhy prompts minus user-excluded lines135/322; two models, seed42.',
        evaluation='Generation and video-integrity checks only; no evaluator feedback or extra filtering.',
        reuse_policy='Copy completed matched GPU0 videos, preserving manifest GPU and hashes. Not new independent replications.',
        supersedes=str(SOURCE), guidance=None)
    p['source_hashes'] = dict(old['source_hashes'])
    for name in ['run_videophy_pair_gpu3.py', 'run_jepa_strength_gpu3.py']:
        path = 'inference/scripts/'+name
        p['source_hashes'][path] = sha(ROOT/path)
    save(out/'experiment.json', p)
    for path in p['source_hashes']:
        dest = out/'source_snapshot'/path
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/path, dest)
    reused = []
    for scene in p['scenes']:
        for variant in VARIANTS:
            source = SOURCE/f'line_{scene["line_1based"]:04d}'/variant
            result = validate(source, scene, variant, p, imported=True)
            if result is None:
                continue
            m, sample, video = result
            dest = out/source.parent.name/variant
            dest.mkdir(parents=True)
            for file in [source/'manifest.json', video]:
                shutil.copy2(file, dest/file.name)
            record = dict(source=str(source), video_sha256=sample['sha256'],
                manifest_sha256=sha(source/'manifest.json'), original_physical_gpu=m['cuda_visible_devices'])
            save(dest/'reused_from.json', record)
            validate(dest, scene, variant, p)
            reused.append(dict(line_1based=scene['line_1based'], variant=variant, **record))
    save(out/'reuse_manifest.json', reused)
    save(out/'status.json', dict(state='prepared', physical_gpu=3,
        total_videos=p['total_videos'], total_pairs=len(p['scenes']),
        completed_videos=len(reused), reused_videos=len(reused), child_pid=None))


def run(out):
    p = read(out/'experiment.json')
    status = dict(state='starting', physical_gpu=3, total_videos=p['total_videos'],
        total_pairs=len(p['scenes']), completed_videos=0, completed_pairs=0,
        reused_videos=len(read(out/'reuse_manifest.json')), child_pid=None)
    rows = []
    with (out/'.batch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            verify_protocol(out, p)
            # Count all complete outputs, including reused artifacts later in the list.
            status['completed_videos'] = sum(validate(out/f'line_{s["line_1based"]:04d}'/v,s,v,p) is not None
                for s in p['scenes'] for v in VARIANTS)
            save(out/'status.json', status)
            for scene in p['scenes']:
                verify_protocol(out, p)
                scene_dir = out/f'line_{scene["line_1based"]:04d}'
                scene_dir.mkdir(exist_ok=True)
                videos = []
                for variant in VARIANTS:
                    folder = scene_dir/variant
                    status.update(active_line=scene['line_1based'], active_variant=variant, phase='generation')
                    if validate(folder, scene, variant, p) is None:
                        archive_partial(folder)
                        command = [str(PYTHON), '-u', str(ROOT/'inference/cogvideox_baseline.py'),
                            '--config', str(out/'baseline_config.json'), '--physics-config', str(out/'physics_config.json'),
                            '--prompt', scene['prompt'], '--method', 'baseline' if variant == 'cogvideox' else 'videorepa',
                            '--device', 'cuda:0', '--world-device', 'cuda:0', '--gpu-memory-fraction', '.75',
                            '--seeds', '42', '--offload', 'model', '--output-dir', str(folder)]
                        if variant == 'videorepa':
                            command += ['--lora-path', p['lora_path']]
                        launch(out, status, command, scene_dir/f'{variant}.log')
                        status['completed_videos'] += 1
                    m, sample, video = validate(folder, scene, variant, p)
                    save(folder/'video_validation.json', probe_video(video))
                    rows.append(dict(line_1based=scene['line_1based'], variant=variant,
                        video=str(video), sha256=sample['sha256'], physical_gpu=m['cuda_visible_devices'],
                        reused=(folder/'reused_from.json').exists()))
                    videos.append(video)
                    save(out/'status.json', status)
                comparison = scene_dir/'comparison.mp4'
                if not comparison.exists():
                    filters = [f"[{i}:v]scale=576:384,pad=iw:ih+40:0:40:black,drawtext=text='{label}':fontcolor=white:fontsize=20:x=8:y=10[v{i}]"
                        for i,label in enumerate(['CogVideoX-5B', 'VideoREPA-5B'])]
                    filters.append('[v0][v1]hstack=inputs=2[v]')
                    temp = scene_dir/'comparison.partial.mp4'
                    subprocess.run(['ffmpeg','-y','-v','error','-nostdin','-filter_complex_threads','1',
                        '-i',str(videos[0]),'-i',str(videos[1]),'-filter_complex',';'.join(filters),
                        '-map','[v]','-an','-c:v','libx264','-threads','2','-crf','18','-pix_fmt','yuv420p',
                        '-movflags','+faststart',str(temp)], check=True)
                    subprocess.run(['ffmpeg','-v','error','-i',str(temp),'-f','null','-'],check=True)
                    temp.replace(comparison)
                status['completed_pairs'] += 1
                with (out/'videos.csv.tmp').open('w',newline='') as stream:
                    writer=csv.DictWriter(stream,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
                (out/'videos.csv.tmp').replace(out/'videos.csv')
                status.update(updated_at_utc=stamp()); save(out/'status.json',status)
            status.update(state='complete', phase='complete', finished_at_utc=stamp())
        except BaseException as exc:
            status.update(state='failed', error=repr(exc), updated_at_utc=stamp())
            raise
        finally:
            save(out/'status.json',status)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','run'])
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    (prepare if args.action == 'prepare' else run)(args.output.resolve())
