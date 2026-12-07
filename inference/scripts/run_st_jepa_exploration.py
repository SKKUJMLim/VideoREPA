"""GPU3-only resumable strength/frequency study, independent of the GPU0 full batch."""
import argparse
import fcntl
import html
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'inference'))
from run_threeway_videophy import read, save, sha, stamp, PYTHON, archive_partial, probe_video

FULL = ROOT / 'runs/5b-st-jepa-score-full-20261203'
BASE = ROOT / 'runs/5b-videophy-pair-gpu3-20261127'
LINES = [10, 40, 50, 59]
CONDITIONS = [
    dict(name='strength03_steps5', strength=.03, steps=[25, 30, 35, 40, 45]),
    dict(name='strength10_steps5', strength=.10, steps=[25, 30, 35, 40, 45]),
    dict(name='strength03_steps15', strength=.03, steps=list(range(20, 50, 2))),
]


def prepare(out):
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'experiment.json').exists():
        return audit(out)
    original = read(FULL / 'experiment.json')
    scenes = [next(s for s in original['scenes'] if s['line_1based'] == i) for i in LINES]
    assert not (set(LINES) & set(original['reserved_validation_lines']))
    sources = dict(original['source_hashes'])
    for f in ['inference/st_jepa_exploration.py', 'inference/scripts/run_st_jepa_exploration.py',
              'inference/tests/test_st_jepa_exploration.py']:
        sources[f] = sha(ROOT / f)
    config = dict(version='st-jepa-visible-change-exploration-v1', created_at_utc=stamp(),
                  physical_gpu=3, full_batch_path=str(FULL), full_protocol_sha256=sha(FULL / 'experiment.json'),
                  generation=original['generation'],
                  physics={k: v for k, v in original['physics'].items() if k not in ['steps', 'strength']},
                  parameter_note='Each condition supplies its own steps and strength; all other physics settings are fixed.',
                  scenes=scenes,
                  conditions=CONDITIONS, source_hashes=sources, seed=42,
                  jobs=[dict(line=i, condition=c['name']) for c in CONDITIONS for i in LINES],
                  scope='Development study; no holdout; no performance-based changes to full342 batch',
                  changed_variables=['clean-latent RMS update magnitude', 'guidance schedule'],
                  shared_memory_lock=str(ROOT.parent / '.st-jepa-vae-backward.lock'),
                  limitations=['Visible differences do not establish better physics.',
                               'PC/SA and actual continuous motion review are not automated in this study.',
                               'Noisy-latent counterfactual isolates one step, not downstream denoiser attenuation.'])
    for line in LINES:
        for folder in [BASE / f'line_{line:04d}/cogvideox', FULL / f'line_{line:04d}/st_jepa']:
            m = read(folder / 'manifest.json')
            assert m['status'] == 'complete'
            assert sha(folder / m['samples'][0]['file']) == m['samples'][0]['sha256']
    for f in sources:
        target = out / 'source_snapshot' / f
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / f, target)
    save(out / 'experiment.json', config)
    return audit(out)


def audit(out):
    config = read(out / 'experiment.json')
    assert sha(FULL / 'experiment.json') == config['full_protocol_sha256']
    replacements = {}
    amendment_path = out / 'postprocessing_repair_20261205.json'
    if amendment_path.exists():
        amendment = read(amendment_path)
        assert amendment['protocol_sha256'] == sha(out / 'experiment.json')
        replacements = amendment['replacement_source_hashes']
        assert set(replacements) == {'inference/scripts/run_st_jepa_exploration.py'}
        for f, digest in amendment['additional_source_hashes'].items():
            assert sha(ROOT / f) == digest, f
    for f, digest in config['source_hashes'].items():
        assert sha(ROOT / f) == replacements.get(f, digest), f
    return config


def valid(folder, config_hash):
    if not (folder / 'manifest.json').exists():
        return False
    m = read(folder / 'manifest.json')
    if m.get('status') != 'complete':
        return False
    assert m['protocol_sha256'] == config_hash
    assert sha(folder / 'video.mp4') == m['video_sha256']
    for name in ['guidance_summary.json', 'scheduler_transmission.json', 'comparison.json', 'final_energy.json']:
        assert (folder / name).exists(), name
    return True


def load_frames(path):
    import cv2
    import numpy as np
    cv2.setNumThreads(2)
    cap = cv2.VideoCapture(str(path)); frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    assert len(frames) == 49, (path, len(frames))
    return np.stack(frames)


def score_record(label, seed, score):
    assert score['probe_seed'] == seed
    return dict(method=label, **score)


def score_final(folder, name, arrays, encoder):
    import torch
    from st_jepa_score import STScorer, preprocess
    scores = []
    for label, frames in zip(['baseline', 'fixed_1pct_5', name], arrays):
        raw = torch.from_numpy(frames).permute(3, 0, 1, 2)[None].to('cuda', torch.float32) / 127.5 - 1
        x = preprocess(raw); del raw
        for seed in [20261203, 20261204]:
            scorer = STScorer(encoder, seed=seed)
            scores.append(score_record(label, seed, scorer.score(x)))
            del scorer
        del x
    save(folder / 'final_energy.json', scores)


def recoverable(folder, config_hash):
    if not (folder / 'manifest.json').exists():
        return False
    manifest = read(folder / 'manifest.json')
    if manifest.get('status') != 'failed' or manifest.get('error') != 'TypeError("dict() got multiple values for keyword argument \'probe_seed\'")':
        return False
    assert manifest['protocol_sha256'] == config_hash
    comparison = read(folder / 'comparison.json')
    assert sha(folder / 'video.mp4') == comparison['video_sha256'][2]
    guidance = read(folder / 'guidance_summary.json')
    assert guidance['completed_steps'] == 50
    assert [u['step_index'] for u in guidance['updates']] == manifest['condition']['steps']
    assert len(read(folder / 'scheduler_transmission.json')) == len(manifest['condition']['steps'])
    return True


def repair(out, line, name):
    assert os.environ['CUDA_VISIBLE_DEVICES'] == '3'
    import torch
    from validate_st_jepa_native import models
    audit(out)
    folder = out / f'line_{line:04d}' / name
    assert recoverable(folder, sha(out / 'experiment.json'))
    manifest = read(folder / 'manifest.json')
    original_manifest = folder / 'manifest_before_postprocessing_repair.json'
    if not original_manifest.exists():
        save(original_manifest, manifest)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    comparison = read(folder / 'comparison.json')
    for path, digest in zip(comparison['paths'], comparison['video_sha256']):
        assert sha(path) == digest
    arrays = [load_frames(path) for path in comparison['paths']]
    encoder = models()
    score_final(folder, name, arrays, encoder)
    manifest.update(status='complete', postprocessing_repaired_at_utc=stamp(),
                    generation_seconds=manifest.get('generation_seconds'),
                    generation_timing_note='Original failed manifest did not save duration; missing values remain null.',
                    video_sha256=comparison['video_sha256'][2],
                    postprocessing_only_repair=True, original_error=manifest.pop('error'))
    assert sha(folder / 'video.mp4') == comparison['video_sha256'][2]
    save(folder / 'manifest.json', manifest)


def compare(folder, line):
    import numpy as np
    from PIL import Image, ImageDraw
    paths = [BASE / f'line_{line:04d}/cogvideox/prompt_000_seed_42.mp4',
             FULL / f'line_{line:04d}/st_jepa/prompt_000_seed_42.mp4', folder / 'video.mp4']
    labels = ['Baseline', 'Fixed study: 1% x 5', folder.name]
    arrays = [load_frames(p) for p in paths]
    sheet = Image.new('RGB', (7 * 240, 3 * 184), 'white'); draw = ImageDraw.Draw(sheet)
    for row, (label, frames) in enumerate(zip(labels, arrays)):
        for col, frame in enumerate([0, 8, 16, 24, 32, 40, 48]):
            sheet.paste(Image.fromarray(frames[frame]).resize((240, 160)), (240 * col, 184 * row + 24))
            draw.text((240 * col + 3, 184 * row + 4), f'{label} f{frame}', fill='black')
    sheet.save(folder / 'frames.jpg', quality=93)
    cmd = ['ffmpeg', '-v', 'error']
    for path in paths:
        cmd += ['-threads', '2', '-i', str(path)]
    cmd += ['-filter_complex_threads', '1', '-filter_complex',
            '[0:v]scale=360:240[a];[1:v]scale=360:240[b];[2:v]scale=360:240[c];[a][b][c]hstack=inputs=3[v]',
            '-map', '[v]', '-an', '-c:v', 'libx264', '-threads', '2', '-crf', '19', '-pix_fmt', 'yuv420p',
            '-movflags', '+faststart', '-y', str(folder / 'comparison.mp4')]
    subprocess.run(cmd, check=True)
    stats = []
    for label, frames in zip(labels[1:], arrays[1:]):
        delta = np.abs(frames.astype(np.float32) - arrays[0].astype(np.float32))
        stats.append(dict(method=label, rgb_mae_0_255=float(delta.mean()),
                          per_frame_rgb_mae=delta.mean(axis=(1, 2, 3)).tolist(),
                          pixel_fraction_any_channel_delta_over10=float((delta.max(-1) > 10).mean())))
    result = dict(line=line, columns=labels, metrics_vs_baseline=stats,
                  interpretation='Pixel change only, not physics, semantics, or motion quality.',
                  actual_video_playback_review='pending', paths=list(map(str, paths)),
                  video_sha256=[sha(p) for p in paths])
    save(folder / 'comparison.json', result)
    return arrays, result


def video(out, line, name):
    assert os.environ['CUDA_VISIBLE_DEVICES'] == '3'
    import torch
    from diffusers.utils import export_to_video
    from validate_st_jepa_native import load_pipeline, models
    from st_jepa_exploration import ObservedSTGuidance
    from st_jepa_score import STScorer, preprocess
    config = audit(out)
    condition = next(c for c in config['conditions'] if c['name'] == name)
    scene = next(s for s in config['scenes'] if s['line_1based'] == line)
    folder = out / f'line_{line:04d}' / name
    folder.mkdir(parents=True, exist_ok=False)
    manifest = dict(status='loading', line=line, condition=condition, prompt=scene['prompt'], seed=42,
                    generation=config['generation'],
                    physics=dict(config['physics'], strength=condition['strength'], steps=condition['steps']),
                    physical_gpu=3, protocol_sha256=sha(out / 'experiment.json'), started_at_utc=stamp())
    save(folder / 'manifest.json', manifest)
    try:
        torch.set_num_threads(4)
        torch.cuda.set_per_process_memory_fraction(.93)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        pipe = load_pipeline(); encoder = models()
        guide = ObservedSTGuidance(pipe, encoder, folder, steps=condition['steps'], strength=condition['strength'])
        assert len(pipe.tokenizer(scene['prompt']).input_ids) <= 226
        torch.manual_seed(42); torch.cuda.reset_peak_memory_stats(); start = time.perf_counter()
        frames = pipe(prompt=scene['prompt'], height=480, width=720, num_frames=49,
                      num_inference_steps=50, guidance_scale=6., use_dynamic_cfg=True,
                      generator=torch.Generator('cpu').manual_seed(42)).frames[0]
        torch.cuda.synchronize(); seconds = time.perf_counter() - start
        assert guide.index == 50
        assert [r['step_index'] for r in guide.records] == condition['steps']
        assert len(guide.transmission) == len(condition['steps'])
        assert all(not p.requires_grad and p.grad is None for model in
                   [encoder, pipe.vae, pipe.transformer, pipe.text_encoder] for p in model.parameters())
        export_to_video(frames, str(folder / 'video.mp4'), fps=8)
        save(folder / 'video_validation.json', probe_video(folder / 'video.mp4'))
        save(folder / 'guidance_summary.json', dict(updates=guide.records, completed_steps=50,
                                                   history_verified=True, rng_preserved=True))
        manifest.update(status='postprocessing', generation_seconds=seconds,
                        peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
                        video_sha256=sha(folder / 'video.mp4'))
        save(folder / 'manifest.json', manifest)
        arrays, _ = compare(folder, line)
        score_final(folder, name, arrays, encoder)
        manifest.update(status='complete', finished_at_utc=stamp(), generation_seconds=seconds,
                        peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
                        video_sha256=sha(folder / 'video.mp4'))
    except BaseException as exc:
        manifest.update(status='failed', error=repr(exc), finished_at_utc=stamp())
        raise
    finally:
        save(folder / 'manifest.json', manifest)


def report(out, config):
    rows = []; parts = ['<!doctype html><meta charset="utf-8"><title>ST guidance exploration</title>',
                       '<h1>Left: baseline / Middle: fixed 1% x 5 / Right: exploratory condition</h1>',
                       '<p>Pixel differences and energy are not physical-quality scores. Motion review pending.</p>']
    for job in config['jobs']:
        folder = out / f'line_{job["line"]:04d}' / job['condition']
        if not valid(folder, sha(out / 'experiment.json')):
            continue
        m = read(folder / 'manifest.json'); c = read(folder / 'comparison.json')
        rows.append(dict(**job, generation_seconds=m['generation_seconds'], comparison=c,
                         energy_file=str(folder / 'final_energy.json')))
        rel = folder.relative_to(out).as_posix()
        parts.append(f'<h2>Line {job["line"]}: {html.escape(job["condition"])}</h2>'
                     f'<video controls loop preload="metadata" width="1080" src="{rel}/comparison.mp4"></video>'
                     f'<p><a href="{rel}/frames.jpg">7-frame comparison</a></p>')
    save(out / 'results.json', dict(completed=len(rows), total=len(config['jobs']), rows=rows,
                                   physics_improvement_established=False, motion_review='pending'))
    (out / 'index.html').write_text('\n'.join(parts))
    return len(rows)


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    with (out / '.batch.lock').open('a') as batch_lock:
        # The old coordinator drains its active video, then exits on its
        # original source-hash check. Wait rather than interrupting generation.
        fcntl.flock(batch_lock, fcntl.LOCK_EX)
        config = prepare(out); errors = []
        def status(state, **extra):
            save(out / 'status.json', dict(state=state, physical_gpu=3, total=len(config['jobs']),
                                           updated_at_utc=stamp(), **extra))
        status('waiting_for_gpu3_lock')
        with (ROOT.parent / '.gpu3-research.lock').open('a') as gpu_lock:
            fcntl.flock(gpu_lock, fcntl.LOCK_EX)
            for job in config['jobs']:
                audit(out); completed = report(out, config)
                folder = out / f'line_{job["line"]:04d}' / job['condition']
                if valid(folder, sha(out / 'experiment.json')):
                    continue
                while True:
                    free = int(subprocess.check_output(['nvidia-smi', '-i', '3', '--query-gpu=memory.free',
                                                        '--format=csv,noheader,nounits'], text=True).strip())
                    if free >= 23500:
                        break
                    status('waiting_for_gpu3_memory', completed=completed, active=job, free_mib=free)
                    time.sleep(20)
                folder.parent.mkdir(parents=True, exist_ok=True)
                action = 'repair' if recoverable(folder, sha(out / 'experiment.json')) else 'video'
                if folder.exists() and action == 'video':
                    archive_partial(folder)
                env = dict(os.environ, CUDA_VISIBLE_DEVICES='3', CUDA_DEVICE_ORDER='PCI_BUS_ID',
                           PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True', OMP_NUM_THREADS='4',
                           OPENBLAS_NUM_THREADS='4', TOKENIZERS_PARALLELISM='false')
                with (folder.parent / (job['condition'] + '.log')).open('a') as log:
                    process = subprocess.Popen([str(PYTHON), '-u', __file__, action, '--output', str(out),
                                                '--line', str(job['line']), '--condition', job['condition']],
                                               cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                               start_new_session=True)
                    try:
                        while process.poll() is None:
                            status('repairing_postprocessing' if action == 'repair' else 'running',
                                   completed=completed, active=job, pid=process.pid, failures=errors)
                            time.sleep(5)
                    except BaseException:
                        if process.poll() is None:
                            os.killpg(process.pid, signal.SIGTERM); process.wait()
                        raise
                    if process.returncode:
                        errors.append(dict(**job, exit_code=process.returncode))
                    else:
                        assert valid(folder, sha(out / 'experiment.json'))
            count = report(out, config)
            status('generation_complete_review_pending' if count == len(config['jobs']) else 'finished_with_failures',
                   completed=count, failures=errors)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'run', 'video', 'repair'])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--line', type=int)
    parser.add_argument('--condition')
    args = parser.parse_args(); out = args.output.resolve()
    if args.action == 'video':
        video(out, args.line, args.condition)
    elif args.action == 'repair':
        repair(out, args.line, args.condition)
    elif args.action == 'prepare':
        prepare(out)
    else:
        run(out)
