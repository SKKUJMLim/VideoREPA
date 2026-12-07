"""Score all four strength-pilot exported videos on physical GPU3 with the same complete pooled JEPA energy."""
import argparse
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'inference'))


def main():
    import imageio.v3 as iio
    import torch
    from physics_guidance import VJEPA2Tokens
    from jepa_spectral_guidance import FullPooledSpectrum
    from reference.cogvideo_guidance import PhysicsGuidanceConfig, VJEPAPhysicsGuidance
    from run_threeway_videophy import sha, read, save
    from run_jepa_strength_gpu3 import VARIANTS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene-dir', type=Path, required=True)
    parser.add_argument('--physics-config', type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '3':
        raise RuntimeError('GPU3 only; launcher must hold the shared GPU lock')
    torch.set_num_threads(4); torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(.75)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    encoder = VJEPA2Tokens(ROOT, read(args.physics_config), torch.device('cuda:0'))
    encoder.encoder.use_activation_checkpointing = False
    reference = SimpleNamespace(config=PhysicsGuidanceConfig(num_frames=16), crop_size=(256,256),
        device=torch.device('cuda:0'), dtype=torch.float32,
        image_mean=encoder.mean.permute(0,2,1,3,4), image_std=encoder.std.permute(0,2,1,3,4))
    out = args.scene_dir / 'terminal_energy'; out.mkdir(exist_ok=True)
    results = {}
    for variant in VARIANTS:
        manifest = read(args.scene_dir / variant / 'manifest.json')
        sample = manifest['samples'][0]; video = args.scene_dir / variant / sample['file']
        assert sha(video) == sample['sha256']
        cached = out / f'{variant}.json'
        if cached.exists():
            result = read(cached)
            assert result['video_sha256'] == sample['sha256']
            results[variant] = result
            continue
        frames = iio.imread(video, plugin='FFMPEG')
        assert frames.shape == (49,480,720,3)
        decoded = torch.from_numpy(frames.copy()).permute(3,0,1,2).unsqueeze(0).to('cuda',torch.float32).div(127.5).sub(1)
        normalized = VJEPAPhysicsGuidance._preprocess(reference, decoded).permute(0,2,1,3,4).contiguous()
        del decoded, frames
        scorer = FullPooledSpectrum(encoder, out / variant)
        result = scorer(normalized, dict(physical_gpu=3, variant=variant, video=str(video), video_sha256=sample['sha256'],
            energy_scope='Final exported MP4; compression included; identical normalized RGB preprocessing across all variants'))
        save(cached, result); results[variant] = result
        del normalized, scorer
        torch.cuda.empty_cache()
    save(out / 'summary.json', results)


if __name__ == '__main__': main()
