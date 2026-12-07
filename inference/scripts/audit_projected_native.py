"""Native GPU parity/timing preflight; requires an idle authorized research lock.

Fresh full and projected Jacobians use the exact same normalized input tensor.
No PC scores or candidate generation are involved. This is not a video benchmark.
"""
import argparse
import fcntl
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'inference'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['video', 'physics-config', 'projection-path', 'output']:
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--projection-sha256', required=True)
    args = parser.parse_args()
    gpu = os.environ.get('CUDA_VISIBLE_DEVICES')
    if gpu not in ('0', '3'):
        raise RuntimeError('Use exactly one authorized physical GPU0 or3')
    with open(ROOT.parent/f'.gpu{gpu}-research.lock', 'a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        import imageio.v3 as iio
        import numpy as np
        import torch
        from physics_guidance import VJEPA2Tokens
        from projected_jepa_guidance import ProjectedPooledSpectrum
        from jepa_spectral_guidance import tensor_sha
        from scripts.audit_projected_logvolume import projected_energy
        from scripts.run_threeway_videophy import read, save, sha, stamp
        from reference.cogvideo_guidance import PhysicsGuidanceConfig, VJEPAPhysicsGuidance
        args.output.mkdir(parents=True, exist_ok=False)
        torch.set_num_threads(4); torch.cuda.set_device(0)
        torch.cuda.set_per_process_memory_fraction(.75)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = False
        if torch.cuda.mem_get_info()[0] < 8*1024**3:
            raise RuntimeError('Need 8GiB free after CUDA initialization')
        config = read(args.physics_config)
        encoder = VJEPA2Tokens(ROOT, config, torch.device('cuda:0'))
        encoder.encoder.use_activation_checkpointing = False
        reference = SimpleNamespace(config=PhysicsGuidanceConfig(num_frames=16), crop_size=(256,256),
            device=torch.device('cuda:0'), dtype=torch.float32,
            image_mean=encoder.mean.permute(0,2,1,3,4), image_std=encoder.std.permute(0,2,1,3,4))
        frames = iio.imread(args.video, plugin='FFMPEG')
        if frames.shape != (49,480,720,3): raise ValueError('Expected matched 5B video')
        decoded = torch.from_numpy(frames.copy()).permute(3,0,1,2)[None].to('cuda',torch.float32)/127.5-1
        video = VJEPAPhysicsGuidance._preprocess(reference, decoded).permute(0,2,1,3,4).contiguous()
        del decoded, frames
        provenance = dict(created_at_utc=stamp(), physical_gpu=int(gpu), video=str(args.video.resolve()),
            video_sha256=sha(args.video), input_sha256=tensor_sha(video), config=config,
            encoder=encoder.provenance, checkpoint_sha256=sha(ROOT/config['world_checkpoint']),
            projection_sha256=args.projection_sha256, rank=64, torch=torch.__version__,
            source_sha256={f:sha(ROOT/f) for f in ['inference/scripts/audit_projected_native.py',
                'inference/projected_jepa_guidance.py','inference/scripts/audit_projected_logvolume.py',
                'inference/physics_guidance.py','inference/reference/cogvideo_guidance.py']},
            limits='Single video, possibly shared physical GPU. Scorer timing only; not end-to-end generation speedup or PC evidence.')
        save(args.output/'protocol.json', provenance)
        scorer = ProjectedPooledSpectrum(encoder, args.output/'projected', args.projection_path,
            args.projection_sha256, 64)
        cpu_rng = torch.get_rng_state().clone(); cuda_rng = torch.cuda.get_rng_state().clone()
        torch.cuda.reset_peak_memory_stats()
        direct = scorer(video, dict(evaluation='Native projected preflight'))
        # Fresh full Jacobian on the same tensor: no dependence on historical
        # preprocessing or an unrecorded input hash in an old Gram archive.
        torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); started = time.perf_counter()
        with torch.inference_mode(False), torch.enable_grad(), torch.backends.cudnn.flags(
                enabled=True, benchmark=False, deterministic=False, allow_tf32=False):
            x = video.detach().clone().requires_grad_(True)
            y = encoder(x).mean((1,2)).flatten()
            if len(y) != 1024: raise ValueError('Expected1024 pooled features')
            jac = np.empty((1024, x.numel()), np.float32)
            for row in range(1024):
                grad, = torch.autograd.grad(y[row], x, retain_graph=row < 1023)
                jac[row] = grad.detach().flatten().cpu().numpy()
                if (row+1)%256 == 0: print(dict(full_reference_rows=row+1), flush=True)
            del x, y, grad
        gram = torch.zeros(1024,1024, device='cuda', dtype=torch.float64)
        for col in range(0,jac.shape[1],65536):
            block = torch.from_numpy(jac[:,col:col+65536].copy()).to('cuda',torch.float64)
            gram.addmm_(block,block.T); del block
        ref = projected_energy(gram, scorer.basis.to('cuda'))
        torch.cuda.synchronize()
        ref.update(seconds=time.perf_counter()-started,
            peak_process_gpu_gib=torch.cuda.max_memory_allocated()/1024**3)
        np.savez_compressed(args.output/'fresh_full_gram.npz',gram=gram.cpu().numpy())
        error = abs(direct['energy_density']-ref['energy'])
        rng_unchanged = torch.equal(cpu_rng,torch.get_rng_state()) and torch.equal(cuda_rng,torch.cuda.get_rng_state())
        # Per-energy tolerance leaves a wide margin below total acceptance .064.
        passed = error < .00064 and rng_unchanged and all(not p.requires_grad and p.grad is None for p in encoder.parameters())
        result = dict(state='passed' if passed else 'failed', direct=direct, full_gram_projection=ref,
            absolute_energy_difference=error, maximum_allowed_difference=.00064,
            unchanged_global_rng=rng_unchanged, input_sha256=tensor_sha(video),
            timing_caveat='Projected ran first; one timing each, no speedup/generalization claim.',
            remaining='Native diffusion callback and matched generated-video PC/SA validation remain required.')
        save(args.output/'summary.json',result); print(result,flush=True)
        if not passed: raise RuntimeError('Projected native preflight failed')


if __name__ == '__main__': main()
