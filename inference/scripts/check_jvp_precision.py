"""Targeted FP64 convergence check after the FP32 pooled-JVP audit.

Use only the first video's first probe, selected by numerical diagnostics, not
PC. The FP64 inputs and direction are exact casts of the original FP32 values.
"""
import argparse
import fcntl
import json
import os
import time
from types import SimpleNamespace
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import torch

from audit_pooled_jvp import (ROOT, SEEDS, VJEPA2Tokens, PhysicsGuidanceConfig,
    VJEPAPhysicsGuidance, attention, pooled_fd, vector_metrics, sha, write_json)


def check(out):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '0':
        raise RuntimeError('Set CUDA_VISIBLE_DEVICES=0')
    original = json.loads((out/'scene_01.json').read_text())
    assert json.loads((out/'status.json').read_text())['state'] == 'complete'
    target = out/'fp64_check.json'
    if target.exists():
        raise FileExistsError(target)
    assert sha(original['video']) == original['video_sha256']
    epsilons = [1e-4, 1e-5, 1e-6, 1e-7, 1e-8]
    write_json(out/'fp64_protocol.json', dict(scene=1, seed=SEEDS[0], probe=0,
        epsilons=epsilons, video_sha256=original['video_sha256'], runner_sha256=sha(__file__),
        reason='Adaptive numerical follow-up: FP32 central-FD error plateaus, then rises at tiny epsilon',
        input='Exact casts of FP32 preprocessed input and original RMS-normalized direction',
        scope='Single direction; numerical diagnostic, no PC-based selection or new guidance'))
    with open(ROOT.parent/'.gpu0-research.lock', 'a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.set_num_threads(4)
        torch.cuda.set_per_process_memory_fraction(.60)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        if torch.cuda.mem_get_info()[0] < 8*1024**3:
            raise RuntimeError('Need 8 GiB free on GPU0')
        config = json.loads((ROOT/'inference/configs/checked_rollout_pooled.json').read_text())
        encoder = VJEPA2Tokens(ROOT, config, torch.device('cuda:0'))
        encoder.encoder.use_activation_checkpointing = False
        attention(encoder, False)
        reference = SimpleNamespace(config=PhysicsGuidanceConfig(num_frames=16),
            crop_size=(256, 256), device=torch.device('cuda:0'), dtype=torch.float32,
            image_mean=encoder.mean.permute(0, 2, 1, 3, 4), image_std=encoder.std.permute(0, 2, 1, 3, 4))
        frames = iio.imread(original['video'], plugin='FFMPEG')
        decoded = torch.from_numpy(frames.copy()).permute(3, 0, 1, 2)[None].float()/127.5-1
        x = VJEPAPhysicsGuidance._preprocess(reference, decoded).permute(0, 2, 1, 3, 4).contiguous()
        generator = torch.Generator(device='cuda:0').manual_seed(SEEDS[0])
        r = torch.randn(x.shape, device=x.device, generator=generator)
        r /= r.square().mean().sqrt()
        x, r = x.double(), r.double()
        encoder.double()
        reference_jvp = torch.from_numpy(np.load(out/'scene_01_jvp_vectors.npz')['vectors'][0]).to(x.device)
        result = dict(scene=1, seed=SEEDS[0], probe=0, measurements=[])
        with torch.no_grad():
            torch.cuda.synchronize(); started = time.perf_counter()
            base, tangent = torch.func.jvp(encoder, (x,), (r,))
            j = tangent.mean((1, 2))
            torch.cuda.synchronize()
            result.update(jvp_seconds=time.perf_counter()-started, jvp_energy=float(j.square().mean()),
                fp32_jvp_vs_fp64=vector_metrics(reference_jvp, j))
            print(json.dumps(result), flush=True)
            for eps in epsilons:
                forward, central = pooled_fd(base, encoder(x+eps*r), encoder(x-eps*r), eps)
                row = dict(epsilon=eps, forward=vector_metrics(forward, j), central=vector_metrics(central, j))
                result['measurements'].append(row)
                print(json.dumps(row), flush=True)
            torch.cuda.synchronize()
            result.update(seconds=time.perf_counter()-started, peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3)
        write_json(target, result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    check(parser.parse_args().output.resolve())
