"""Audit pooled encoder-input derivatives on retained videos; no guidance updates.

Use the CogVideoX environment. Forward AD uses the encoder's existing explicit
attention branch because this torch version's fused SDPA lacks forward AD.
"""
import argparse
import csv
import fcntl
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'inference'))
from analyze_pc_energy import sample_records, correlation
from physics_guidance import VJEPA2Tokens
from reference.cogvideo_guidance import PhysicsGuidanceConfig, VJEPAPhysicsGuidance
from screen_sensitivity import sha, write_json

EPSILONS = [.02, .01, .005, .001, .0005, .0001, .00005, .00001, .000003, .000001, .0000001]
SEEDS = [1729, 2718, 3141]
PROBES = 4


def pooled_fd(base, positive, negative, epsilon):
    if epsilon <= 0:
        raise ValueError('epsilon must be positive')
    # Match current guidance: subtract tokens before pooling, then square later.
    return (((positive-base)/epsilon).mean((1, 2)),
            ((positive-negative)/(2*epsilon)).mean((1, 2)))


def vector_metrics(estimate, reference):
    a, b = estimate.double().flatten(), reference.double().flatten()
    if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
        raise FloatingPointError('Nonfinite derivative')
    na, nb = a.norm(), b.norm()
    return dict(energy=float(a.square().mean()),
                relative_l2_error=float((a-b).norm()/nb) if nb > 0 else None,
                cosine=float(torch.dot(a, b)/(na*nb)) if na > 0 and nb > 0 else None,
                energy_ratio=float(na.square()/nb.square()) if nb > 0 else None)


def attention(encoder, native):
    for module in encoder.modules():
        if hasattr(module, 'use_sdpa'):
            module.use_sdpa = native


def measure(batch, out):
    import imageio.v3 as iio
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '0':
        raise RuntimeError('Set CUDA_VISIBLE_DEVICES=0')
    _, records = sample_records(batch)
    out.mkdir(parents=True, exist_ok=True)
    if (out/'protocol.json').exists():
        raise FileExistsError('Use a fresh output directory; existing measurements are not overwritten')
    config = json.loads((ROOT/'inference/configs/checked_rollout_pooled.json').read_text())
    protocol = dict(batch=str(batch), videos=records, epsilons=EPSILONS, seeds=SEEDS,
        probes_per_seed=PROBES, input='16 full-frame resized 256x256 ImageNet-normalized frames; no perturbation clamp',
        frame_indices=torch.linspace(0, 48, 16).round().long().tolist(),
        estimator='RMS-normalized Gaussian probes; token derivative pooled before feature mean square',
        reference='torch.func.jvp of frozen FP32 V-JEPA2 with existing explicit attention',
        backend_checks='Repeated base; native/explicit forward parity; native FD for all eps at first probe and all probes at .01',
        validation='One native reverse-mode adjoint check per video against first explicit JVP',
        epsilon_rationale='Fixed after one-video preflight, extended downward for numerical convergence; no selection by PC',
        scope='Existing MP4 encoder-input derivatives only; not latent guidance or a full Jacobian',
        physical_gpu=0, tf32=False, runner_sha256=sha(__file__),
        encoder_code_sha256=sha(ROOT/'inference/physics_guidance.py'),
        preprocessing_code_sha256=sha(ROOT/'inference/reference/cogvideo_guidance.py'))
    write_json(out/'protocol.json', protocol)
    status = dict(state='waiting_for_gpu0', completed=0, total=len(records))
    write_json(out/'status.json', status)
    with open(ROOT.parent/'.gpu0-research.lock', 'a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        started = time.perf_counter()
        try:
            torch.set_num_threads(4)
            torch.cuda.set_device(0)
            torch.cuda.set_per_process_memory_fraction(.60)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            if torch.cuda.mem_get_info()[0] < 8*1024**3:
                raise RuntimeError('Need at least 8 GiB free on physical GPU0')
            encoder = VJEPA2Tokens(ROOT, config, torch.device('cuda:0'))
            encoder.encoder.use_activation_checkpointing = False
            assert not any(p.requires_grad for p in encoder.parameters())
            reference = SimpleNamespace(config=PhysicsGuidanceConfig(num_frames=16),
                crop_size=(256, 256), device=torch.device('cuda:0'), dtype=torch.float32,
                image_mean=encoder.mean.permute(0, 2, 1, 3, 4), image_std=encoder.std.permute(0, 2, 1, 3, 4))
            write_json(out/'provenance.json', dict(encoder=encoder.provenance,
                torch=torch.__version__, config=config, cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(0), checkpoint_sha256=sha(ROOT/config['world_checkpoint']),
                native_attention_source_sha256=sha(ROOT/config['world_source']/'src/models/utils/modules.py')))
            for record in records:
                status.update(state='running', active_scene=record['scene'])
                write_json(out/'status.json', status)
                frames = iio.imread(record['video'], plugin='FFMPEG')
                assert frames.shape == (49, 480, 720, 3)
                decoded = torch.from_numpy(frames.copy()).permute(3, 0, 1, 2)[None].float()/127.5-1
                x = VJEPAPhysicsGuidance._preprocess(reference, decoded).permute(0, 2, 1, 3, 4).contiguous()
                del decoded, frames
                torch.cuda.reset_peak_memory_stats()
                t0 = time.perf_counter()
                result = dict(**record, measurements=[], directions=[], backend_checks=[])
                vectors = []
                with torch.no_grad():  # Forward AD remains enabled; inference_mode would disable it.
                    attention(encoder, True)
                    native_base = encoder(x).float()
                    attention(encoder, False)
                    base = encoder(x).float()
                    result['forward_backend_relative_l2'] = float((base-native_base).norm()/native_base.norm())
                    result['repeat_forward_max_abs'] = float((encoder(x)-base).abs().max())
                    for seed in SEEDS:
                        rng = torch.Generator(device='cuda:0').manual_seed(seed)
                        for k in range(PROBES):
                            r = torch.randn(x.shape, device=x.device, generator=rng)
                            r /= r.square().mean().sqrt()
                            torch.cuda.synchronize(); jt = time.perf_counter()
                            primal, tangent = torch.func.jvp(encoder, (x,), (r,))
                            j = tangent.float().mean((1, 2))
                            torch.cuda.synchronize()
                            result['directions'].append(dict(seed=seed, probe=k, energy=float(j.square().mean()),
                                seconds=time.perf_counter()-jt, primal_relative_l2=float((primal-base).norm()/base.norm())))
                            vectors.append(j.cpu().numpy())
                            if seed == SEEDS[0] and k == 0:
                                first_r, first_j = r.clone(), j.clone()
                            for eps in EPSILONS:
                                xp, xm = x+eps*r, x-eps*r
                                positive, negative = encoder(xp).float(), encoder(xm).float()
                                forward, central = pooled_fd(base, positive, negative, eps)
                                pool_first = (positive.mean((1, 2))-base.mean((1, 2)))/eps
                                row = dict(seed=seed, probe=k, epsilon=eps,
                                    forward=vector_metrics(forward, j), central=vector_metrics(central, j),
                                    pool_first_forward=vector_metrics(pool_first, j),
                                    actual_positive_input_rms=float((xp-x).square().mean().sqrt()),
                                    unchanged_input_fraction=float((xp==x).float().mean()))
                                result['measurements'].append(row)
                                if eps == .01 or (seed == SEEDS[0] and k == 0):
                                    attention(encoder, True)
                                    native_positive, native_negative = encoder(xp).float(), encoder(xm).float()
                                    nf, nc = pooled_fd(native_base, native_positive, native_negative, eps)
                                    result['backend_checks'].append(dict(seed=seed, probe=k, epsilon=eps,
                                        forward_native_vs_explicit=vector_metrics(nf, forward),
                                        central_native_vs_explicit=vector_metrics(nc, central),
                                        forward_native_vs_jvp=vector_metrics(nf, j),
                                        central_native_vs_jvp=vector_metrics(nc, j)))
                                    attention(encoder, False)
                            print(json.dumps(dict(scene=record['scene'], seed=seed, probe=k, jvp_energy=float(j.square().mean()))), flush=True)
                    result['derivative_peak_allocated_gib'] = torch.cuda.max_memory_allocated()/1024**3
                # Independent reverse AD check: <Jr,v> = <r,J^T v>. Native SDPA
                # supports reverse AD; checkpointing bounds its activation memory.
                attention(encoder, True)
                encoder.encoder.use_activation_checkpointing = True
                torch.cuda.reset_peak_memory_stats()
                with torch.enable_grad():
                    xx = x.detach().requires_grad_(True)
                    y = encoder(xx).float().mean((1, 2))
                    rng = torch.Generator(device='cuda:0').manual_seed(9001)
                    v = torch.randn(y.shape, device=y.device, generator=rng)
                    grad, = torch.autograd.grad((y*v).sum(), xx)
                    lhs = float((first_j.double()*v.double()).sum())
                    rhs = float((grad.double()*first_r.double()).sum())
                    scale = float(first_j.double().norm()*v.double().norm())
                    result['adjoint_check'] = dict(jvp_dot_v=lhs, vjp_dot_r=rhs,
                        relative_scalar_error=abs(lhs-rhs)/max(abs(lhs), abs(rhs), 1e-30),
                        error_over_norm_product=abs(lhs-rhs)/max(scale, 1e-30),
                        peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3)
                    del xx, y, grad
                encoder.encoder.use_activation_checkpointing = False
                attention(encoder, False)
                assert all(p.grad is None and not p.requires_grad for p in encoder.parameters())
                torch.cuda.synchronize()
                result['seconds'] = time.perf_counter()-t0
                np.savez_compressed(out/f"scene_{record['scene']:02d}_jvp_vectors.npz", vectors=np.stack(vectors))
                write_json(out/f"scene_{record['scene']:02d}.json", result)
                status['completed'] += 1
                write_json(out/'status.json', status)
            status.update(state='complete', seconds=time.perf_counter()-started)
        except BaseException as exc:
            status.update(state='failed', error=repr(exc)); raise
        finally:
            write_json(out/'status.json', status)


def analyze(batch, out):
    assert json.loads((out/'status.json').read_text())['state'] == 'complete'
    protocol = json.loads((out/'protocol.json').read_text())
    _, records = sample_records(batch)
    pc_rows = json.loads((batch/'videocon/scores.json').read_text())
    results = [json.loads((out/f"scene_{r['scene']:02d}.json").read_text()) for r in records]
    aggregates, convergence, checks = [], [], []
    for record, result in zip(records, results):
        assert result['video_sha256'] == record['video_sha256']
        assert len(result['directions']) == len(SEEDS)*PROBES
        assert len(result['measurements']) == len(SEEDS)*PROBES*len(protocol['epsilons'])
        pc, = [r for r in pc_rows if r['metric'] == 'pc' and r['video_sha256'] == record['video_sha256']]
        seed_means = [np.mean([d['energy'] for d in result['directions'] if d['seed']==s]) for s in SEEDS]
        old = json.loads((batch/'energy'/f"scene_{record['scene']:02d}.json").read_text())
        old_mean = np.mean([r['energy'] for r in old['measurements'] if r['epsilon']==.01 and r['probe']<PROBES])
        native = [r['forward_native_vs_jvp']['energy'] for r in result['backend_checks'] if r['epsilon']==.01]
        aggregates.append(dict(scene=record['scene'], caption=record['caption'], pc=pc['score'],
            jvp_energy=float(np.mean(seed_means)), jvp_seed_std=float(np.std(seed_means, ddof=1)),
            jvp_seed_cv=float(np.std(seed_means, ddof=1)/np.mean(seed_means)),
            old_fd_energy=float(old_mean), remeasured_native_fd_energy=float(np.mean(native)),
            video_sha256=record['video_sha256']))
        checks.append(dict(scene=record['scene'], forward_backend_relative_l2=result['forward_backend_relative_l2'],
            repeat_forward_max_abs=result['repeat_forward_max_abs'], adjoint_check=result['adjoint_check'],
            derivative_peak_allocated_gib=result['derivative_peak_allocated_gib']))
    for eps in protocol['epsilons']:
        for method in ('forward', 'central', 'pool_first_forward'):
            rows = [r[method] for result in results for r in result['measurements'] if r['epsilon']==eps]
            convergence.append(dict(epsilon=eps, method=method, n_directions=len(rows),
                median_relative_l2_error=float(np.median([r['relative_l2_error'] for r in rows])),
                p90_relative_l2_error=float(np.quantile([r['relative_l2_error'] for r in rows], .9)),
                max_relative_l2_error=max(r['relative_l2_error'] for r in rows),
                median_cosine=float(np.median([r['cosine'] for r in rows])),
                median_energy_ratio=float(np.median([r['energy_ratio'] for r in rows]))))
    stats = correlation([r['jvp_energy'] for r in aggregates], [r['pc'] for r in aggregates])
    times = [r['seconds'] for result in results for r in result['directions']]
    summary = dict(n_videos=len(records), rows=aggregates, convergence=convergence, checks=checks,
        jvp_pc_statistics=stats, median_jvp_seconds=float(np.median(times)),
        total_measurement_seconds=json.loads((out/'status.json').read_text())['seconds'],
        caveats=['Energy evaluated on saved MP4s, not guidance-time decoded tensors.',
                 'Six development videos; probe repetitions are not additional observations.',
                 'Correct input derivatives do not establish a physical-error objective.',
                 'Costs exclude generator, VAE, rollout and differentiation of energy w.r.t. latents.',
                 'The epsilon grid was expanded after one-video numerical preflight, not chosen using PC.'])
    write_json(out/'summary.json', summary)
    for name, rows in [('scores', aggregates), ('convergence', convergence)]:
        with (out/f'{name}.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), layout='constrained')
    for method in ('forward', 'central'):
        rows = sorted([r for r in convergence if r['method']==method], key=lambda r:r['epsilon'])
        axes[0].loglog([r['epsilon'] for r in rows], [r['median_relative_l2_error'] for r in rows], 'o-', label=method)
        axes[1].semilogx([r['epsilon'] for r in rows], [r['median_cosine'] for r in rows], 'o-', label=method)
    axes[0].set(xlabel='Epsilon (standardized RGB)', ylabel='Median relative L2 error vs JVP', title='72 fixed directions, six videos')
    axes[1].set(xlabel='Epsilon', ylabel='Median cosine with JVP', title='Derivative direction agreement', ylim=(-.1,1.05))
    for ax in axes[:2]: ax.legend(); ax.axvline(.01, color='gray', linestyle=':', label='Old epsilon')
    for row in aggregates:
        axes[2].errorbar(row['jvp_energy'], row['pc'], xerr=row['jvp_seed_std'], fmt='o', capsize=3)
        axes[2].annotate(str(row['scene']), (row['jvp_energy'],row['pc']), xytext=(4,5), textcoords='offset points')
    axes[2].set(xscale='log', xlabel='JVP sensitivity energy (log axis)', ylabel='VideoCon-Physics PC',
        ylim=(-.03,1.03), title=f"Exploratory rho={stats['spearman']:.3f}, n=6")
    fig.savefig(out/'jvp_audit.png', dpi=180); plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['measure', 'analyze'])
    parser.add_argument('--batch', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    globals()[args.stage](args.batch.resolve(), args.output.resolve())
