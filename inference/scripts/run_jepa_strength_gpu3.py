"""Resumable 8-prompt strength pilot on physical GPU3, independent of GPU0."""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time

from run_threeway_videophy import (ROOT, PYTHON, STEPS, sha, read, save, stamp,
    complete_sample, probe_video, energy_trace, archive_partial, verify_protocol)

FULL_BATCH = ROOT / 'runs/5b-threeway-videophy-20261126'
STRENGTHS = {'alpha_005': .005, 'alpha_010': .01, 'alpha_020': .02}
VARIANTS = ['baseline', *STRENGTHS]
SCENES = {32: 'diving and splash', 12: 'bottle falling', 26: 'rolling wheel',
          59: 'swing oscillation', 111: 'hammer contact', 133: 'sinking stone',
          171: 'can compression', 257: 'ink diffusion'}
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES='3', CUDA_DEVICE_ORDER='PCI_BUS_ID',
    OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', TOKENIZERS_PARALLELISM='false',
    NUMPY_MADVISE_HUGEPAGE='0')


def prepare(out):
    from transformers import T5Tokenizer
    original = read(FULL_BATCH / 'experiment.json')
    verify_protocol(FULL_BATCH, original)
    out.mkdir(parents=True, exist_ok=False)
    lookup = {s['line_1based']: s for s in original['scenes']}
    scenes = [dict(lookup[line], phenomenon=label) for line, label in SCENES.items()]
    assert len(scenes) == 8 and not set(SCENES).intersection(original['excluded_lines'])
    tokenizer = T5Tokenizer.from_pretrained(str(ROOT / 'ckpt/cogvideox-5b/tokenizer'), local_files_only=True)
    for scene in scenes:
        assert len(tokenizer(scene['prompt']).input_ids) <= 226
    (out / 'prompts.txt').write_text('\n'.join(s['prompt'] for s in scenes) + '\n')
    base = read(FULL_BATCH / 'baseline_config.json')
    base.update(prompts_file=str(out / 'prompts.txt'), prompt_protocol='Exact detailed VideoPhy lines; prospective strength pilot')
    save(out / 'baseline_config.json', base)
    physics = read(FULL_BATCH / 'physics_config.json')
    for name, strength in STRENGTHS.items():
        save(out / f'{name}.json', dict(physics, strength=strength))
    files = list(original['source_hashes']) + ['inference/scripts/run_jepa_strength_gpu3.py',
        'inference/scripts/evaluate_videocon_pc_gpu3.py', 'inference/scripts/score_strength_energy_gpu3.py']
    configs = ['prompts.txt', 'baseline_config.json'] + [f'{v}.json' for v in STRENGTHS]
    protocol = dict(created_at_utc=stamp(), physical_gpu=3, logical_device='cuda:0',
        physical_gpu_uuid=subprocess.check_output(['nvidia-smi', '--id=3', '--query-gpu=uuid', '--format=csv,noheader'], text=True).strip(),
        scenes=scenes, variants=VARIANTS, strengths=STRENGTHS, total_videos=32,
        matched_generation=base, scheduled_steps=STEPS, minimum_relative_energy_decrease=.001,
        source_files=original['source_files'], source_hashes={f: sha(ROOT / f) for f in files},
        config_hashes={f: sha(out / f) for f in configs},
        analysis_protocol=original['analysis_protocol'],
        prompt_selection='Eight distinct phenomena chosen by prompt text before this pilot; retain all outputs, including failures. Some scenes previously used in development.',
        evaluation='Matched PC/SA, final MP4 energy, actual update counts, pixel changes, complete comparison videos. No PC feedback during generation.',
        decision='Report mean paired delta-PC, decline counts and SA tradeoffs; require visual/action review before choosing a strength. Never auto-apply to the running GPU0 batch.',
        notes=['All four conditions are generated and scored on physical GPU3, seed42.',
               'Full pooled JEPA spectrum; original and +/- CFG-residual candidates; no rollout.',
               'Legacy FD/event settings inherited in configs are unused by the clean spectral optimizer.',
               'This is development/tuning data, not an independent final benchmark.',
               'Concurrent GPU0/GPU3 jobs share CPU/RAM/PCIe; measure actual runtime rather than assuming speedup.'])
    save(out / 'experiment.json', protocol)
    for f in files:
        dest = out / 'source_snapshot' / f; dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / f, dest)
    for name in ['T2V_cogvideox', 'T2V_videocon']:
        shutil.copy2(FULL_BATCH / f'{name}.freeze.txt', out / f'{name}.freeze.txt')
    save(out / 'status.json', dict(state='prepared', physical_gpu=3, completed_videos=0,
        completed_scenes=0, total_videos=32, total_scenes=8))
    print(json.dumps({'prepared': str(out), 'physical_gpu': 3, 'videos': 32, 'lines': list(SCENES)}), flush=True)


def launch(out, status, command, log, own_lock=True, minimum_free_mib=18*1024):
    status.update(state='waiting_for_gpu3', active_log=str(log), updated_at_utc=stamp())
    save(out / 'status.json', status)
    with (ROOT.parent / '.gpu3-research.lock').open('a') as lock:
        if own_lock: fcntl.flock(lock, fcntl.LOCK_EX)
        while int(subprocess.check_output(['nvidia-smi', '--id=3', '--query-gpu=memory.free',
                  '--format=csv,noheader,nounits'], text=True).strip()) < minimum_free_mib:
            time.sleep(15)
        with log.open('a') as stream:
            stream.write(json.dumps(dict(started_at_utc=stamp(), physical_gpu=3, argv=command)) + '\n'); stream.flush()
            child = subprocess.Popen(command, cwd=ROOT, env=ENV, stdout=stream, stderr=subprocess.STDOUT)
            status.update(state='running', child_pid=child.pid, updated_at_utc=stamp()); save(out / 'status.json', status)
            try: code = child.wait()
            except BaseException:
                child.terminate(); child.wait(); raise
        status.update(child_pid=None, last_exit_code=code, updated_at_utc=stamp()); save(out / 'status.json', status)
        if code: raise RuntimeError(f'GPU3 worker exited {code}: {log}')


def validate_condition(folder, scene, variant, protocol):
    result = complete_sample(folder, scene['prompt'])
    if result is None: return None
    m, sample, video = result
    for k in ['model_id', 'revision', 'dtype', 'scheduler', 'height', 'width', 'num_frames',
              'num_inference_steps', 'guidance_scale', 'use_dynamic_cfg', 'fps', 'seeds']:
        if m['config'][k] != protocol['matched_generation'][k]:
            raise RuntimeError(f'Mismatched generation setting {k}: {folder}')
    if m['cuda_visible_devices'] != '3' or m['offload'] != 'model':
        raise RuntimeError('Wrong GPU or offload policy')
    expected = 'original_cogvideox_5b' if variant == 'baseline' else 'jepa-clean'
    if m['method'] != expected: raise RuntimeError('Wrong generation method')
    if variant != 'baseline':
        c = m['physics']['config']
        if c['strength'] != STRENGTHS[variant] or c['guidance_steps'] != STEPS or c['minimum_relative_energy_decrease'] != .001:
            raise RuntimeError('Wrong guidance parameters')
    return result


def evaluation_inputs(scene_dir, scene, protocol):
    out = scene_dir / 'evaluation'; out.mkdir(exist_ok=True)
    scenes = []
    for i, variant in enumerate(VARIANTS, 1):
        m, sample, video = validate_condition(scene_dir / variant, scene, variant, protocol)
        dest = out / f'scene_{i:02d}' / 'baseline'; dest.mkdir(parents=True, exist_ok=True)
        link = dest / sample['file']
        if not link.exists(): link.symlink_to(video.resolve())
        save(dest / 'manifest.json', m)
        scenes.append(dict(name=variant, prompt=scene['prompt'], caption=scene['caption']))
    save(out / 'experiment.json', dict(scenes=scenes, physical_gpu=3, analysis_protocol=protocol['analysis_protocol']))
    return out


def summarize(scene_dir, scene, protocol):
    import imageio.v3 as iio
    import numpy as np
    from PIL import Image, ImageDraw
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    scores = read(scene_dir / 'evaluation/videocon/scores.json')
    energies = read(scene_dir / 'terminal_energy/summary.json')
    rows, videos = [], []
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, variant in enumerate(VARIANTS, 1):
        m, s, video = validate_condition(scene_dir / variant, scene, variant, protocol)
        frames = iio.imread(video, plugin='FFMPEG'); assert frames.shape == (49, 480, 720, 3)
        if variant == 'baseline': base_frames = frames.copy()
        sheet = Image.new('RGB', (1568, 1190), '#181818'); draw = ImageDraw.Draw(sheet)
        for j, frame in enumerate(frames):
            tile = Image.fromarray(frame); tile.thumbnail((224, 149))
            x, y = j % 7 * 224, j // 7 * 170
            sheet.paste(tile, (x, y)); draw.text((x+4, y+151), f'{j:02d} {j/8:.3f}s', fill='white')
        sheet.save(scene_dir / variant / 'all_frames.jpg', quality=90)
        e = energies[variant]
        if e['video_sha256'] != s['sha256']: raise RuntimeError('Stale final-video energy')
        row = dict(line_1based=scene['line_1based'], variant=variant, strength=STRENGTHS.get(variant, 0.),
            video=str(video), sha256=s['sha256'], generation_seconds=s['generation_seconds'],
            final_energy=e['energy_density'], final_energy_seconds=e['seconds'],
            pixel_mae_vs_baseline=float(np.abs(frames.astype(np.float32)-base_frames.astype(np.float32)).mean()),
            mean_frame_difference=float(np.abs(np.diff(frames.astype(np.float32), axis=0)).mean()))
        for metric in ['pc', 'sa']:
            scored = next(r for r in scores if r['scene'] == i and r['metric'] == metric and r['video_sha256'] == s['sha256'])
            row[metric] = scored['score']; row[metric+'_fp32'] = scored['score_fp32']
        if variant != 'baseline':
            updates = energy_trace(scene_dir / variant)
            row['accepted_updates'] = sum(u['status'] == 'applied' for u in updates)
            row['energy_evaluation_seconds'] = sum(c['energy_seconds'] for u in updates for c in [u['nominal']] + u['attempts'])
            row['mean_actual_update_rms'] = statistics.mean(u['relative_update_rms'] for u in updates)
            ax.plot(STEPS, [u['energy_after'] for u in updates], 'o-', label=f'{STRENGTHS[variant]*100:g}% selected')
            ax.plot(STEPS, [u['energy_before'] for u in updates], '--', alpha=.4, color=ax.lines[-1].get_color())
        for metric in ['pc', 'sa']:
            row['delta_'+metric] = row[metric] - (rows[0][metric] if rows else row[metric])
            row['delta_'+metric+'_fp32'] = row[metric+'_fp32'] - (rows[0][metric+'_fp32'] if rows else row[metric+'_fp32'])
        rows.append(row); videos.append(video)
    ax.set(xlabel='Zero-based guidance step', ylabel='E = -sum(log singular values)',
        title='Clean-estimate energy: dashed nominal / solid selected (not final-video energy)')
    ax.legend(); fig.tight_layout(); fig.savefig(scene_dir / 'energy_trace.png', dpi=150); plt.close(fig)
    labels = ['Baseline', 'JEPA guidance 0.5%', 'JEPA guidance 1%', 'JEPA guidance 2%']
    filters = [f"[{i}:v]scale=576:384,pad=iw:ih+40:0:40:black,drawtext=text='{label}':expansion=none:fontcolor=white:fontsize=20:x=8:y=10[v{i}]" for i, label in enumerate(labels)]
    filters += ['[v0][v1]hstack=inputs=2[top]', '[v2][v3]hstack=inputs=2[bottom]', '[top][bottom]vstack=inputs=2[v]']
    cmd = ['ffmpeg', '-y', '-v', 'error', '-nostdin', '-filter_complex_threads', '1']
    for video in videos: cmd += ['-i', str(video)]
    comparison = scene_dir / 'comparison.mp4'
    subprocess.run(cmd + ['-filter_complex', ';'.join(filters), '-map', '[v]', '-an', '-c:v', 'libx264',
        '-threads', '2', '-crf', '18', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(comparison)], check=True)
    subprocess.run(['ffmpeg', '-v', 'error', '-i', str(comparison), '-f', 'null', '-'], check=True)
    save(scene_dir / 'summary.json', dict(state='complete', scene=scene, conditions=rows,
        comparison=str(comparison), comparison_sha256=sha(comparison),
        note='Energy/PC are not a visual physics verdict; review all frames and action preservation'))


def aggregate(out, protocol):
    rows = []
    for scene in protocol['scenes']:
        path = out / f'line_{scene["line_1based"]:04d}' / 'summary.json'
        if path.exists(): rows += read(path)['conditions']
    if not rows: return
    keys = sorted(set().union(*(r.keys() for r in rows)))
    with (out / 'results.csv.tmp').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys); writer.writeheader(); writer.writerows(rows)
    (out / 'results.csv.tmp').replace(out / 'results.csv')
    stats = []
    for variant in STRENGTHS:
        group = [r for r in rows if r['variant'] == variant]
        stats.append(dict(variant=variant, strength=STRENGTHS[variant], n=len(group),
            mean_delta_pc=statistics.mean(r['delta_pc'] for r in group),
            median_delta_pc=statistics.median(r['delta_pc'] for r in group),
            mean_delta_pc_fp32=statistics.mean(r['delta_pc_fp32'] for r in group),
            pc_improved=sum(r['delta_pc'] > 0 for r in group), pc_declined=sum(r['delta_pc'] < 0 for r in group),
            mean_delta_sa=statistics.mean(r['delta_sa'] for r in group),
            mean_accepted_updates=statistics.mean(r['accepted_updates'] for r in group),
            mean_generation_seconds=statistics.mean(r['generation_seconds'] for r in group)))
    save(out / 'pilot_summary.json', dict(completed_scenes=len(rows)//4, planned_scenes=8, strengths=stats,
        chosen_strength=None, decision='Review PC/SA tradeoffs and video/action quality before selecting; GPU0 settings unchanged'))


def run(out):
    protocol = read(out / 'experiment.json')
    status = dict(state='starting', physical_gpu=3, completed_videos=0, completed_scenes=0,
        total_videos=32, total_scenes=8, child_pid=None)
    with (out / '.batch.lock').open('a') as batch_lock:
        fcntl.flock(batch_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            for scene in protocol['scenes']:
                verify_protocol(out, protocol)
                scene_dir = out / f'line_{scene["line_1based"]:04d}'; scene_dir.mkdir(exist_ok=True)
                status.update(active_line=scene['line_1based'])
                for variant in VARIANTS:
                    folder = scene_dir / variant; status.update(phase='generation', active_variant=variant)
                    if validate_condition(folder, scene, variant, protocol) is None:
                        archive_partial(folder)
                        guided = variant != 'baseline'
                        script = 'inference/scripts/run_clean_jepa_video.py' if guided else 'inference/cogvideox_baseline.py'
                        command = [str(PYTHON), '-u', str(ROOT / script), '--config', str(out / 'baseline_config.json'),
                            '--physics-config', str(out / f'{variant if guided else "alpha_010"}.json'),
                            '--prompt', scene['prompt'], '--method', 'jepa-spectral' if guided else 'baseline',
                            '--device', 'cuda:0', '--world-device', 'cuda:0', '--gpu-memory-fraction', '.75',
                            '--seeds', '42', '--offload', 'model', '--output-dir', str(folder)]
                        launch(out, status, command, scene_dir / f'{variant}.log')
                    m, sample, video = validate_condition(folder, scene, variant, protocol)
                    save(folder / 'video_validation.json', probe_video(video))
                    if variant != 'baseline': energy_trace(folder)
                    status['completed_videos'] += 1; save(out / 'status.json', status)
                if not (scene_dir / 'terminal_energy/summary.json').exists():
                    status.update(phase='final_video_energy', active_variant='all_four')
                    launch(out, status, [str(PYTHON), '-u', str(ROOT / 'inference/scripts/score_strength_energy_gpu3.py'),
                        '--scene-dir', str(scene_dir), '--physics-config', str(out / 'alpha_010.json')], scene_dir / 'terminal_energy.log')
                evaluation = evaluation_inputs(scene_dir, scene, protocol)
                pc_status = evaluation / 'videocon/status.json'
                if not pc_status.exists() or read(pc_status).get('state') != 'complete':
                    archive_partial(evaluation / 'videocon')
                    status.update(phase='videocon_pc_sa', active_variant='all_four')
                    launch(out, status, [str(ROOT / 'T2V_videocon/bin/python'), '-u',
                        str(ROOT / 'inference/scripts/evaluate_videocon_pc_gpu3.py'), '--batch', str(evaluation)],
                        scene_dir / 'videocon.log', own_lock=False, minimum_free_mib=19*1024)
                status.update(phase='comparison_and_summary'); save(out / 'status.json', status)
                summarize(scene_dir, scene, protocol); aggregate(out, protocol)
                status['completed_scenes'] += 1
                status.update(updated_at_utc=stamp()); save(out / 'status.json', status)
            status.update(state='complete', phase='complete', finished_at_utc=stamp())
        except BaseException as exc:
            status.update(state='failed', error=repr(exc), child_pid=None, updated_at_utc=stamp()); raise
        finally: save(out / 'status.json', status)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'run', 'status'])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); out = args.output.resolve()
    if args.action == 'prepare': prepare(out)
    elif args.action == 'run': run(out)
    else: print(json.dumps(read(out / 'status.json'), indent=2))
