"""Resumable GPU0-only full VideoPhy comparison with exact JEPA energy logs."""
import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
PYTHON = ROOT / 'T2V_cogvideox/bin/python'
VARIANTS = ['cogvideox', 'videorepa', 'physical_guidance']
STEPS = [25, 30, 35, 40, 45]
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES='0', CUDA_DEVICE_ORDER='PCI_BUS_ID',
           OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', TOKENIZERS_PARALLELISM='false',
           NUMPY_MADVISE_HUGEPAGE='0')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(path)


def stamp():
    return datetime.now(timezone.utc).isoformat()


def make_scenes(detailed, captions, excluded):
    if len(detailed) != len(captions) or any(not p.strip() for p in detailed + captions):
        raise ValueError('Prompt/caption line mapping is not exact')
    if not excluded.issubset(set(range(1, len(detailed) + 1))):
        raise ValueError('Exclusion outside prompt file')
    return [dict(line_1based=i, prompt=p.strip(), caption=c.strip())
            for i, (p, c) in enumerate(zip(detailed, captions), 1) if i not in excluded]


def complete_sample(folder, prompt, seed=42):
    manifest = Path(folder) / 'manifest.json'
    if not manifest.exists():
        return None
    m = read(manifest)
    if m.get('status') != 'complete':
        return None
    if len(m['samples']) != 1:
        raise ValueError('Expected exactly one sample per task')
    sample = m['samples'][0]
    video = Path(folder) / sample['file']
    if sample['prompt'] != prompt or sample['seed'] != seed or sha(video) != sample['sha256']:
        raise ValueError(f'Completed sample provenance mismatch: {folder}')
    return m, sample, video


def prepare(out):
    from transformers import T5Tokenizer
    out.mkdir(parents=True, exist_ok=False)
    prompt_file = ROOT / 'inference/videophy_detailed.txt'
    caption_file = ROOT / 'inference/videophy.txt'
    exclusions = read(ROOT / 'inference/configs/scene_exclusions.json')
    excluded = {r['line_1based'] for r in exclusions['excluded_scenes']}
    detailed, captions = prompt_file.read_text().splitlines(), caption_file.read_text().splitlines()
    for row in exclusions['excluded_scenes']:
        assert captions[row['line_1based'] - 1].strip() == row['original_caption']
    scenes = make_scenes(detailed, captions, excluded)
    tokenizer = T5Tokenizer.from_pretrained(str(ROOT / 'ckpt/cogvideox-5b/tokenizer'), local_files_only=True)
    for scene in scenes:
        scene['tokens'] = len(tokenizer(scene['prompt']).input_ids)
        if scene['tokens'] > 226:
            raise ValueError(f'Prompt truncation would occur: line {scene["line_1based"]}')
    scenes.sort(key=lambda x: (x['line_1based'] != 32, x['line_1based']))
    (out / 'prompts.txt').write_text('\n'.join(s['prompt'] for s in scenes) + '\n')
    base = read(ROOT / 'inference/configs/cogvideox_5b_baseline.json')
    base.update(dtype='bfloat16', use_dynamic_cfg=True, prompts_file=str(out / 'prompts.txt'),
                prompt_protocol='All exact detailed VideoPhy prompts except explicit scene exclusions')
    physics = read(ROOT / 'runs/5b-clean-frequency-20261126/clean_5.json')
    physics.update(guidance_steps=STEPS, strength=0.01, minimum_relative_energy_decrease=0.001)
    save(out / 'baseline_config.json', base)
    save(out / 'physics_config.json', physics)
    files = ['inference/cogvideox_baseline.py', 'inference/videorepa_5b.py',
        'inference/models/cogvideox_align.py', 'inference/physics_guidance.py',
        'inference/cogvideo_rollout_guidance.py', 'inference/clean_jepa_guidance.py',
        'inference/jepa_spectral_guidance.py', 'inference/reference/cogvideo_guidance.py',
        'inference/scripts/study_jepa_spectrum.py', 'inference/scripts/run_clean_jepa_video.py',
        'inference/scripts/run_threeway_videophy.py', 'inference/scripts/score_threeway_energy.py',
        'inference/scripts/evaluate_videocon_pc.py',
        'finetune/diffusers/src/diffusers/pipelines/cogvideo/pipeline_cogvideox.py',
        'finetune/diffusers/src/diffusers/schedulers/scheduling_dpm_cogvideox.py']
    lora = ROOT / 'ckpt/videorepa-5b/VideoREPA_5B'
    source = read(lora.parent / 'provenance.json')
    assert sha(lora / 'pytorch_lora_weights.safetensors') == source['sha256']
    protocol = dict(date='2026-11-26', created_at_utc=stamp(), physical_gpu=0,
        scenes=scenes, variants=VARIANTS, total_videos=len(scenes) * len(VARIANTS),
        excluded_lines=sorted(excluded), exclusions=exclusions,
        scope='Entire detailed prompt file minus two user-excluded scenes; no additional quality/PC-based exclusions',
        order='Previously discussed diving prompt first, then ascending original source line',
        source_files={str(prompt_file): sha(prompt_file), str(caption_file): sha(caption_file)},
        source_hashes={f: sha(ROOT / f) for f in files},
        config_hashes={n: sha(out / n) for n in ['baseline_config.json', 'physics_config.json', 'prompts.txt']},
        lora_path=str(lora), lora=source,
        analysis_protocol={'pc_revision': '2b908dfc044350a1441efc785235c0dc110f14e1'},
        guidance=dict(energy='E=-sum log(non-null singular values), complete pooled V-JEPA2 Jacobian',
            evaluation='Next-timestep clean estimate, no rollout', scheduled_steps=STEPS,
            proposal='Both signs of CFG residual, 1% relative latent RMS; retain original if neither lowers energy',
            minimum_relative_energy_decrease=0.001, pooled=True,
            input_gradient='Full FP32 reverse AD rows, FP64 Gram, known LayerNorm null removed',
            latent_gradient='Not computed; derivative-free candidate selection',
            logged_energy='Nominal/positive/negative/selected at every scheduled step; final exported video scored separately'),
        evaluation='Final exported MP4 PC/SA and full JEPA energy for all three conditions; no feedback to guidance',
        limitations=['New matched BF16 batch; prior FP16 videos are not reused',
            'Energy decrease on an estimated clean video does not guarantee a final PC or energy improvement',
            'One seed per prompt; many prompts previously seen in development; no unfiltered benchmark claim',
            'Comparison is between complete methods, not an isolated energy-only ablation'],
        runtime_policy='All three generators use the existing T2V_cogvideox environment and model CPU offload')
    for name in ['T2V_cogvideox', 'T2V_videocon']:
        freeze = subprocess.check_output([str(ROOT / name / 'bin/python'), '-c',
            "import importlib.metadata as m; print('\\n'.join(sorted(d.metadata['Name']+'=='+d.version for d in m.distributions())))"], text=True)
        (out / f'{name}.freeze.txt').write_text(freeze)
    protocol['runtime_freeze_hashes'] = {n: sha(out / n) for n in
        ['T2V_cogvideox.freeze.txt', 'T2V_videocon.freeze.txt']}
    save(out / 'experiment.json', protocol)
    for f in files:
        destination = out / 'source_snapshot' / f
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / f, destination)
    save(out / 'status.json', dict(state='prepared', completed_videos=0,
         completed_triplets=0, total_videos=protocol['total_videos'], total_triplets=len(scenes)))
    print(json.dumps({'prepared': str(out), 'prompts': len(scenes), 'videos': protocol['total_videos']}), flush=True)


def verify_protocol(out, protocol):
    for f, digest in protocol['source_hashes'].items():
        if sha(ROOT / f) != digest:
            raise RuntimeError('Source changed during batch: ' + f)
    for f, digest in protocol['config_hashes'].items():
        if sha(out / f) != digest:
            raise RuntimeError('Protocol changed during batch: ' + f)
    for f, digest in protocol['source_files'].items():
        if sha(f) != digest:
            raise RuntimeError('Prompt file changed during batch: ' + f)


def launch(out, status, command, log, gpu_lock=True, minimum_free_mib=18 * 1024):
    status.update(state='waiting_for_gpu0', active_log=str(log), updated_at_utc=stamp())
    save(out / 'status.json', status)
    with open(ROOT.parent / '.gpu0-research.lock', 'a') as lock:
        if gpu_lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
        while int(subprocess.check_output(['nvidia-smi', '--id=0', '--query-gpu=memory.free',
                  '--format=csv,noheader,nounits'], text=True).strip()) < minimum_free_mib:
            time.sleep(15)
        with Path(log).open('a') as stream:
            stream.write(json.dumps({'started_at_utc': stamp(), 'argv': command,
                'environment': {k: ENV[k] for k in ['CUDA_VISIBLE_DEVICES', 'CUDA_DEVICE_ORDER',
                    'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMPY_MADVISE_HUGEPAGE']}}) + '\n')
            stream.flush()
            child = subprocess.Popen(command, cwd=ROOT, env=ENV, stdout=stream, stderr=subprocess.STDOUT)
            status.update(state='running', child_pid=child.pid, updated_at_utc=stamp())
            save(out / 'status.json', status)
            try:
                code = child.wait()
            except BaseException:
                child.terminate()
                child.wait()
                raise
        status.update(child_pid=None, last_exit_code=code, updated_at_utc=stamp())
        save(out / 'status.json', status)
        if code:
            raise RuntimeError(f'Worker exited {code}; see {log}')


def archive_partial(path):
    if not path.exists():
        return
    index = 1
    while path.with_name(path.name + f'.incomplete_{index:02d}').exists():
        index += 1
    path.rename(path.with_name(path.name + f'.incomplete_{index:02d}'))


def probe_video(video):
    stream = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
        '-show_entries', 'stream=width,height,r_frame_rate,nb_frames', '-of', 'json', str(video)], text=True))['streams'][0]
    if (stream['width'], stream['height'], stream['r_frame_rate'], stream['nb_frames']) != (720, 480, '8/1', '49'):
        raise RuntimeError('Wrong generated video format')
    subprocess.run(['ffmpeg', '-v', 'error', '-i', str(video), '-f', 'null', '-'], check=True)
    return stream


def energy_trace(folder):
    manifest = read(folder / 'manifest.json')
    records = [json.loads(x) for x in (folder / manifest['samples'][0]['guidance_log']).read_text().splitlines()]
    updates = [r for r in records if r['kind'] == 'update']
    checks = [r for r in records if r['kind'] == 'next_prediction_verification']
    if [r['step_index'] for r in updates] != STEPS or [r['step_index'] for r in checks] != [s + 1 for s in STEPS] or not all(r['exact_clean_prediction_match'] for r in checks):
        raise RuntimeError('Incomplete guidance or clean-estimate parity check')
    rows = []
    by_step = {r['step_index']: r for r in updates}
    for step in range(50):
        if step not in by_step:
            rows.append(dict(step=step, candidate='not_scheduled', energy=None, selected=None,
                             relative_update_rms=0., energy_seconds=None))
            continue
        u = by_step[step]
        if sorted(c['sign'] for c in u['attempts']) != [-1, 1]:
            raise RuntimeError('Missing bidirectional candidate energies')
        if not all(math.isfinite(c['energy']) for c in [u['nominal']] + u['attempts']):
            raise RuntimeError('Nonfinite candidate energy')
        chosen = u['nominal'] if u['selected_sign'] is None else next(c for c in u['attempts'] if c['sign'] == u['selected_sign'])
        if u['energy_before'] != u['nominal']['energy'] or u['energy_after'] != chosen['energy'] or u['energy_after'] > u['energy_before']:
            raise RuntimeError('Inconsistent selected energy')
        candidates = [('nominal', u['nominal'], u['selected_sign'] is None, 0.)]
        candidates += [(f'sign_{c["sign"]:+d}', c, c['sign'] == u['selected_sign'], c['relative_update_rms']) for c in u['attempts']]
        for name, c, selected, rms in candidates:
            rows.append(dict(step=step, candidate=name, energy=c['energy'], selected=selected,
                             relative_update_rms=rms, energy_seconds=c['energy_seconds']))
    with (folder / 'energy_trace.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return updates


def prepare_evaluation(scene_dir, scene, protocol):
    folder = scene_dir / 'evaluation'
    folder.mkdir(exist_ok=True)
    scenes = []
    for i, variant in enumerate(VARIANTS, 1):
        m, sample, video = complete_sample(scene_dir / variant, scene['prompt'])
        destination = folder / f'scene_{i:02d}' / 'baseline'
        destination.mkdir(parents=True, exist_ok=True)
        link = destination / sample['file']
        if not link.exists():
            link.symlink_to(video.resolve())
        save(destination / 'manifest.json', m)
        scenes.append(dict(name=variant, prompt=scene['prompt'], caption=scene['caption']))
    save(folder / 'experiment.json', dict(scenes=scenes, analysis_protocol=protocol['analysis_protocol']))
    return folder


def summarize_scene(scene_dir, scene):
    import imageio.v3 as iio
    import numpy as np
    from PIL import Image, ImageDraw
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    scores = read(scene_dir / 'evaluation/videocon/scores.json')
    energies = read(scene_dir / 'terminal_energy/summary.json')
    conditions, videos = [], []
    for index, variant in enumerate(VARIANTS, 1):
        m, sample, video = complete_sample(scene_dir / variant, scene['prompt'])
        frames = iio.imread(video, plugin='FFMPEG')
        assert frames.shape == (49, 480, 720, 3)
        sheet = Image.new('RGB', (7 * 224, 7 * 170), '#181818')
        draw = ImageDraw.Draw(sheet)
        for i, frame in enumerate(frames):
            tile = Image.fromarray(frame)
            tile.thumbnail((224, 149))
            x, y = i % 7 * 224, i // 7 * 170
            sheet.paste(tile, (x, y)); draw.text((x + 4, y + 151), f'{i:02d} {i / 8:.3f}s', fill='white')
        sheet.save(scene_dir / variant / 'all_frames.jpg', quality=90)
        row = dict(line_1based=scene['line_1based'], variant=variant, video=str(video),
            sha256=sample['sha256'], generation_seconds=sample['generation_seconds'],
            mean_frame_difference=float(np.abs(np.diff(frames.astype(np.float32), axis=0)).mean()),
            final_energy=energies[variant]['energy_density'], final_energy_seconds=energies[variant]['seconds'])
        for metric in ['pc', 'sa']:
            row[metric] = next(r['score'] for r in scores if r['scene'] == index and r['metric'] == metric and r['video_sha256'] == sample['sha256'])
        conditions.append(row); videos.append(video)
    updates = energy_trace(scene_dir / 'physical_guidance')
    conditions[2]['accepted_updates'] = sum(u['status'] == 'applied' for u in updates)
    for row in conditions:
        row['delta_pc_vs_baseline'] = row['pc'] - conditions[0]['pc']
        row['delta_sa_vs_baseline'] = row['sa'] - conditions[0]['sa']
    labels = ['CogVideoX-5B', 'VideoREPA-5B', 'CogVideoX-5B + JEPA guidance']
    filters = [f"[{i}:v]scale=576:384,pad=iw:ih+40:0:40:black,drawtext=text='{label}':fontcolor=white:fontsize=19:x=8:y=10[v{i}]" for i, label in enumerate(labels)]
    filters.append('[v0][v1][v2]hstack=inputs=3[v]')
    command = ['ffmpeg', '-y', '-v', 'error', '-nostdin', '-filter_complex_threads', '1']
    for video in videos:
        command += ['-i', str(video)]
    comparison = scene_dir / 'comparison.mp4'
    subprocess.run(command + ['-filter_complex', ';'.join(filters), '-map', '[v]', '-an', '-c:v', 'libx264',
        '-threads', '2', '-crf', '18', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(comparison)], check=True)
    subprocess.run(['ffmpeg', '-v', 'error', '-i', str(comparison), '-f', 'null', '-'], check=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(STEPS, [u['energy_before'] for u in updates], 'o--', label='Nominal clean estimate')
    ax.plot(STEPS, [u['energy_after'] for u in updates], 'o-', label='Selected clean estimate')
    ax.set(xlabel='Zero-based guidance step', ylabel='E = -sum(log singular values)',
           title='Candidate energy at each guidance step (not final-video energy)')
    ax.legend(); fig.tight_layout(); fig.savefig(scene_dir / 'energy_trace.png', dpi=150); plt.close(fig)
    save(scene_dir / 'summary.json', dict(state='complete', scene=scene, conditions=conditions,
        comparison=str(comparison), comparison_sha256=sha(comparison), updates=updates,
        note='PC/SA evaluate exported videos independently; intermediate energy decreases do not imply physical improvement'))


def aggregate(out, protocol):
    rows = []
    for scene in protocol['scenes']:
        summary = out / f'line_{scene["line_1based"]:04d}' / 'summary.json'
        if summary.exists():
            rows.extend(read(summary)['conditions'])
    if rows:
        keys = sorted(set().union(*(r.keys() for r in rows)))
        with (out / 'results.csv.tmp').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=keys); writer.writeheader(); writer.writerows(rows)
        (out / 'results.csv.tmp').replace(out / 'results.csv')


def run(out):
    protocol = read(out / 'experiment.json')
    status = dict(state='starting', completed_videos=0, completed_triplets=0,
        total_videos=protocol['total_videos'], total_triplets=len(protocol['scenes']), child_pid=None)
    with (out / '.batch.lock').open('a') as batch_lock:
        fcntl.flock(batch_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            verify_protocol(out, protocol)
            for scene in protocol['scenes']:
                verify_protocol(out, protocol)
                scene_dir = out / f'line_{scene["line_1based"]:04d}'
                scene_dir.mkdir(exist_ok=True)
                status.update(active_line=scene['line_1based'])
                for variant in VARIANTS:
                    folder = scene_dir / variant
                    status.update(phase='generation', active_variant=variant)
                    if complete_sample(folder, scene['prompt']) is None:
                        archive_partial(folder)
                        script = 'inference/scripts/run_clean_jepa_video.py' if variant == 'physical_guidance' else 'inference/cogvideox_baseline.py'
                        command = [str(PYTHON), '-u', str(ROOT / script), '--config', str(out / 'baseline_config.json'),
                            '--physics-config', str(out / 'physics_config.json'), '--prompt', scene['prompt'],
                            '--method', {'cogvideox': 'baseline', 'videorepa': 'videorepa', 'physical_guidance': 'jepa-spectral'}[variant],
                            '--device', 'cuda:0', '--world-device', 'cuda:0', '--gpu-memory-fraction', '.75',
                            '--seeds', '42', '--offload', 'model', '--output-dir', str(folder)]
                        if variant == 'videorepa':
                            command += ['--lora-path', protocol['lora_path']]
                        launch(out, status, command, scene_dir / f'{variant}.log')
                    m, sample, video = complete_sample(folder, scene['prompt'])
                    save(folder / 'video_validation.json', probe_video(video))
                    if variant == 'physical_guidance':
                        energy_trace(folder)
                    status['completed_videos'] += 1
                    save(out / 'status.json', status)
                if not (scene_dir / 'terminal_energy/summary.json').exists():
                    status.update(phase='final_video_energy', active_variant='all_three')
                    launch(out, status, [str(PYTHON), '-u', str(ROOT / 'inference/scripts/score_threeway_energy.py'),
                        '--scene-dir', str(scene_dir), '--physics-config', str(out / 'physics_config.json')], scene_dir / 'terminal_energy.log')
                evaluation = prepare_evaluation(scene_dir, scene, protocol)
                pc_status = evaluation / 'videocon/status.json'
                if not pc_status.exists() or read(pc_status).get('state') != 'complete':
                    archive_partial(evaluation / 'videocon')
                    status.update(phase='videocon_pc_sa', active_variant='all_three')
                    launch(out, status, [str(ROOT / 'T2V_videocon/bin/python'), '-u',
                        str(ROOT / 'inference/scripts/evaluate_videocon_pc.py'), '--batch', str(evaluation)],
                        scene_dir / 'videocon.log', gpu_lock=False, minimum_free_mib=19 * 1024)
                status.update(phase='comparison_and_summary', active_variant='all_three')
                save(out / 'status.json', status)
                summarize_scene(scene_dir, scene)
                aggregate(out, protocol)
                status['completed_triplets'] += 1
                status.update(updated_at_utc=stamp()); save(out / 'status.json', status)
            status.update(state='complete', phase='complete', finished_at_utc=stamp())
        except BaseException as exc:
            status.update(state='failed', error=repr(exc), child_pid=None, updated_at_utc=stamp())
            raise
        finally:
            save(out / 'status.json', status)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'run', 'status'])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); out = args.output.resolve()
    if args.action == 'prepare': prepare(out)
    elif args.action == 'run': run(out)
    else: print(json.dumps(read(out / 'status.json'), indent=2))
