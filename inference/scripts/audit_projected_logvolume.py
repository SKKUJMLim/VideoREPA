"""Stored-Gram audit of a fixed projected pooled Jacobian objective.

This changes the feature map and energy; it is NOT an estimator of the full
1023-dimensional log-volume. No PC scores select rank or projection seed.
"""
import argparse
from pathlib import Path
import numpy as np
import torch
from study_jepa_spectrum import null_complement
from run_threeway_videophy import ROOT, read, save, sha, stamp

RANKS = [32, 64, 128]
SEEDS = [20261126, 1729, 2718]
PRIMARY = dict(rank=64, seed=20261126)


def projection_basis(normal, rank, seed):
    normal = normal.detach().double().flatten().cpu()
    if not 1 <= rank < normal.numel() or not torch.isfinite(normal).all() or not normal.norm() > 0:
        raise ValueError('Invalid normal or projected dimension')
    q = null_complement(normal)
    rng = torch.Generator().manual_seed(seed)
    a = torch.randn(q.shape[1], rank, generator=rng, dtype=torch.float64)
    r, triangular = torch.linalg.qr(a, mode='reduced')
    signs = torch.where(triangular.diag() >= 0, 1., -1.)
    # Save the actual FP32 coefficients intended for a future FP32 encoder VJP.
    return ((q @ r) * signs).float().contiguous()


def projected_energy(gram, basis):
    g = gram.double(); w = basis.double()
    if g.ndim != 2 or g.shape[0] != g.shape[1] or w.ndim != 2 or w.shape[0] != len(g):
        raise ValueError('Incompatible Gram/projection dimensions')
    a = w.T @ ((g + g.T)/2) @ w
    eigen = torch.linalg.eigvalsh((a + a.T)/2)
    bound = float(a.norm()) * torch.finfo(torch.float64).eps * len(a) * 10
    if not torch.isfinite(eigen).all() or float(eigen[0]) <= bound:
        raise FloatingPointError('Projected spectrum is not numerically resolved')
    singular = eigen.sqrt()
    return dict(energy=float(-singular.clamp_min(1e-6).log().sum()),
        dimension=len(eigen), singular_min=float(singular.min()),
        singular_max=float(singular.max()), clipped_count=int((singular < 1e-6).sum()))


def main(out):
    torch.set_num_threads(4)
    source = ROOT/'runs/5b-jepa-spectrum-20261125'
    paths = [source/f'scene_{i:02d}_original_gram.npz' for i in range(1,7)]
    paths += [source/f'scene_{i:02d}_{v}_gram.npz' for i in [1,6] for v in ['freeze_first','blur_sigma3']]
    out.mkdir(parents=True, exist_ok=False)
    protocol = dict(created_at_utc=stamp(), primary=PRIMARY, diagnostic_ranks=RANKS,
        projection_seeds=SEEDS, energy='E_W=-0.5 log det(W.T J J.T W), with singular floor1e-6',
        feature='W.T times the same frozen V-JEPA2 global pooled feature; W fixed across all videos',
        projection='Orthonormal random columns in the known LayerNorm-null complement, stored FP32; nested ranks from one128-column basis per seed',
        source_sha256=sha(__file__),
        dependency_sha256={str(ROOT/'inference/scripts/study_jepa_spectrum.py'):
                           sha(ROOT/'inference/scripts/study_jepa_spectrum.py')},
        runtime=dict(torch=torch.__version__, numpy=np.__version__, device='cpu', threads=4),
        input_sha256={str(p):sha(p) for p in paths},
        selection='Rank64/seed20261126 declared before this audit; other ranks/seeds are diagnostics, not candidates chosen by PC',
        compute='A future direct projected Jacobian needs k reverse-AD rows instead of1024; actual speed/memory not measured here',
        limitations=['Not the full JEPA-SCORE or an unbiased estimate of its log-volume.',
            'No PC file is read; no new guided video or encoder benchmark.',
            'Freeze/blur controls test action/detail preference, not labeled physical correctness.',
            'Retained development data only; no independent validation.',
            'Projection discards information and may miss physical events.'])
    save(out/'protocol.json', protocol)
    with np.load(paths[0]) as data:
        normal = torch.from_numpy(data['normal'].copy()).double()
    bases = {seed:projection_basis(normal, max(RANKS), seed) for seed in SEEDS}
    for seed,w in bases.items():
        np.save(out/f'projection_seed_{seed}.npy', w.numpy())
    rows = []
    for path in paths:
        with np.load(path) as data:
            g = torch.from_numpy(data['gram'].copy())
            n = torch.from_numpy(data['normal'].copy()).double()
        if not torch.allclose(n/n.norm(), normal/normal.norm(), atol=1e-12, rtol=1e-12):
            raise ValueError('Encoder null direction changed across inputs')
        for seed,w in bases.items():
            for rank in RANKS:
                result = projected_energy(g, w[:,:rank])
                rows.append(dict(gram=path.stem, seed=seed, rank=rank, **result))
    pairs=[]
    for seed in SEEDS:
        for rank in RANKS:
            for scene in [1,6]:
                def energy(variant):
                    return next(r['energy'] for r in rows if r['gram']==f'scene_{scene:02d}_{variant}_gram'
                                and r['seed']==seed and r['rank']==rank)
                for variant in ['freeze_first','blur_sigma3']:
                    delta=energy(variant)-energy('original')
                    pairs.append(dict(seed=seed,rank=rank,scene=scene,control=variant,
                        control_minus_original_energy=delta, original_preferred=delta>0))
    primary=[p for p in pairs if p['seed']==PRIMARY['seed'] and p['rank']==PRIMARY['rank']]
    result=dict(state='complete', rows=rows, pairs=pairs, primary=PRIMARY,
        primary_controls_preferring_original=sum(p['original_preferred'] for p in primary),
        primary_control_count=len(primary),
        basis_sha256={str(p):sha(p) for p in out.glob('projection_seed_*.npy')},
        interpretation='Diagnostic only. A favorable control ordering does not establish PC improvement, GPU speedup or a valid approximation to full log-volume.')
    save(out/'summary.json',result)
    print({k:v for k,v in result.items() if k not in ['rows','pairs','basis_sha256']})
    print(primary)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    main(parser.parse_args().output.resolve())
