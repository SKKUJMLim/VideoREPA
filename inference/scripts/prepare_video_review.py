"""CPU-only, all-frame review artifacts for an explicitly selected completed clip.

Never reads PC/SA or selects prompts. The metadata does not claim a blinded or
pre-PC review: a human/agent must separately record what was actually inspected.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess

import imageio.v3 as iio
import numpy as np
from PIL import Image, ImageDraw


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_completed(path):
    path = path.resolve()
    manifest_hash = sha(path)
    manifest = json.loads(path.read_text())
    if manifest.get('status') != 'complete' or len(manifest.get('samples', [])) != 1:
        raise ValueError('Expected a completed single-video manifest')
    sample = manifest['samples'][0]
    video = path.parent / sample['file']
    if sha(video) != sample['sha256']:
        raise ValueError('Video does not match its manifest hash')
    metadata = json.loads(subprocess.check_output([
        'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
        'stream=width,height,nb_frames,avg_frame_rate', '-of', 'json', str(video)], text=True))
    streams = metadata['streams']
    if len(streams) != 1:
        raise ValueError('Expected one selected video stream')
    stream = streams[0]
    numerator, denominator = map(int, stream['avg_frame_rate'].split('/'))
    if (stream['width'], stream['height'], int(stream['nb_frames'])) != (720, 480, 49) or numerator != 8 * denominator:
        raise ValueError('Expected the fixed 720x480,49-frame,8fps protocol')
    frames = iio.imread(video, plugin='FFMPEG')
    if frames.shape != (49, 480, 720, 3):
        raise ValueError('Unexpected decoded frame dimensions')
    if sha(video) != sample['sha256'] or sha(path) != manifest_hash:
        raise ValueError('Source changed during artifact preparation')
    provenance = dict(manifest=str(path), manifest_sha256=manifest_hash,
                      video=str(video), video_sha256=sample['sha256'],
                      method=manifest['method'], seed=sample['seed'],
                      prompt=sample['prompt'], generation_seconds=sample['generation_seconds'],
                      stream=stream)
    return manifest, frames, provenance


def prepare(manifest_path, output, baseline_path=None):
    manifest, frames, provenance = load_completed(manifest_path)
    diagnostics = dict(mean_frame_difference=float(np.abs(np.diff(frames.astype(np.float32), axis=0)).mean()))
    baseline_info = None
    if baseline_path is not None:
        baseline_manifest, baseline, baseline_info = load_completed(baseline_path)
        if baseline_manifest['method'] != 'original_cogvideox_5b':
            raise ValueError('Baseline must be the original CogVideoX-5B condition')
        for key in ['prompt', 'seed']:
            if provenance[key] != baseline_info[key]:
                raise ValueError('Baseline mismatch: ' + key)
        for key in ['model_id', 'revision', 'dtype', 'scheduler', 'height', 'width', 'num_frames',
                    'num_inference_steps', 'guidance_scale', 'use_dynamic_cfg', 'fps']:
            if manifest['config'][key] != baseline_manifest['config'][key]:
                raise ValueError('Baseline generation setting mismatch: ' + key)
        diagnostics['pixel_mae_vs_baseline'] = float(np.abs(frames.astype(np.float32) - baseline.astype(np.float32)).mean())
        diagnostics['baseline_mean_frame_difference'] = float(np.abs(np.diff(baseline.astype(np.float32), axis=0)).mean())
    output.mkdir(parents=True, exist_ok=False)
    sheet = Image.new('RGB', (1568, 1190), '#181818')
    draw = ImageDraw.Draw(sheet)
    for index, frame in enumerate(frames):
        x, y = index % 7 * 224, index // 7 * 170
        sheet.paste(Image.fromarray(frame).resize((224, 149)), (x, y))
        draw.text((x + 4, y + 151), f'{index:02d} {index / 8:.3f}s', fill='white')
    sheet_path = output / 'all_frames.jpg'
    sheet.save(sheet_path, quality=90)
    record = dict(created_at_utc=datetime.now(timezone.utc).isoformat(),
                  source=provenance, baseline=baseline_info, diagnostics=diagnostics,
                  contact_sheet=str(sheet_path.resolve()), contact_sheet_sha256=sha(sheet_path),
                  script_sha256=sha(Path(__file__).resolve()), pc_sa_read_by_this_tool=False,
                  visual_review='pending; artifact generation does not constitute visual inspection',
                  limitations=['Pixel/motion statistics do not measure physical correctness.',
                               'These checks do not replace the frozen experiment protocol audit.',
                               'Model changes can change composition despite shared prompt/seed.',
                               'No claim that the reviewer is blinded or that scoring has not occurred.'])
    (output / 'artifacts.json').write_text(json.dumps(record, indent=2) + '\n')
    return record


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--baseline', type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.manifest, args.output, args.baseline), indent=2))
