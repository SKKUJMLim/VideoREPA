"""Full pooled encoder Jacobian spectrum. Diagnostic only; no latent guidance.

Rows are exact reverse-AD derivatives in FP32; the complete matrix lives on CPU.
FP64 Gram accumulation removes the known final-LayerNorm null direction before
log-volume calculation. Scores remain a V-JEPA2 pooled adaptation of JEPA-SCORE.
"""
import argparse
import fcntl
import itertools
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
from physics_guidance import VJEPA2Tokens
from reference.cogvideo_guidance import PhysicsGuidanceConfig, VJEPAPhysicsGuidance
from analyze_pc_energy import sample_records
from diagnose_5b_pooled import variants
from screen_sensitivity import sha, write_json

EPS = 1e-6

def null_complement(normal):
    """Orthonormal complement using a stable Householder reflection."""
    n = normal.double().flatten()
    n = n/n.norm()
    v = n.clone()
    v[0] += 1 if n[0] >= 0 else -1
    v = v/v.norm()
    h = torch.eye(len(n), dtype=n.dtype, device=n.device)-2*v[:, None]*v[None, :]
    return h[:, 1:]


def spectrum(gram, normal, eps=EPS):
    g = (gram.double()+gram.double().T)/2
    q = null_complement(normal)
    reduced = q.T@g@q
    eigen = torch.linalg.eigvalsh((reduced+reduced.T)/2)
    # Do not hide an indefinite/non-resolved tail by flooring its eigenvalues.
    uncertainty = float(g.norm())*torch.finfo(torch.float64).eps*g.shape[0]*10
    if float(eigen[0]) <= uncertainty:
        raise FloatingPointError(f'Unresolved non-null spectrum: min={float(eigen[0])}, bound={uncertainty}')
    singular = eigen.sqrt()
    score = float(singular.clamp_min(eps).log().sum())
    n = normal.double()/normal.double().norm()
    return dict(score_nonnull=score, energy_density=-score,
        score_with_structural_zero_floor=score+np.log(eps), singular_values=singular.cpu().tolist(),
        effective_dimension=len(singular), singular_min=float(singular[0]), singular_max=float(singular[-1]),
        singular_condition=float(singular[-1]/singular[0]), eps=eps,
        clipped_nonnull_count=int((singular<eps).sum()), gram_numerical_bound=uncertainty,
        gram_null_rayleigh=float(n@g@n), gram_null_residual=float((g@n).norm()/g.norm()),
        trace_mean=float(torch.trace(g)/g.shape[0]),
        floor_sensitivity={str(e):float(singular.clamp_min(e).log().sum()) for e in (1e-7,1e-6,1e-5,1e-4)})


def prepare(out):
    out.mkdir(parents=True, exist_ok=True)
    if (out/'protocol.json').exists():
        raise FileExistsError(out/'protocol.json')
    batch=ROOT/'runs/5b-pc-energy-20261125'
    _, records=sample_records(batch)
    tasks=[dict(**r,variant='original') for r in records]
    tasks += [dict(**records[i],variant=v) for i in (0,5) for v in ('freeze_first','blur_sigma3')]
    p=dict(tasks=tasks, source_batch=str(batch), physical_gpu=0, dtype='FP32 encoder, FP64 Gram/eigendecomposition',
        input_shape=[1,3,16,256,256], input_units='ImageNet standardized RGB; rollout full-frame antialiased resize',
        feature='Frozen target_encoder V-JEPA2 ViT-L global mean over all spatial and temporal tokens; 1024 outputs',
        objective='S=sum log singular values; larger S favored; E_density=-S',
        rank='Remove only analytically known final LayerNorm null direction n proportional to 1/gamma using an orthonormal complement; expect 1023 nonzero values',
        floor=EPS, floor_note='Clip singular values, not ridge; structural-zero floor adds constant log(1e-6) to all scores',
        numerics='Full FP32 reverse-AD Jacobian, no checkpointing, native SDPA; CPU storage; FP64 block Gram; fail if non-null tail is below conservative numerical bound',
        derivatives='Independent input coordinates even for freeze_first; never differentiate through freeze/blur transformation',
        controls='First sampled frame repeated; spatial Gaussian kernel19 sigma3 after normalization. Not physical-error ground truth.',
        analysis='PC association only across 6 original videos; paired original/control differences; all reused data exploratory/development',
        limits=['Density need not equal physics or action compliance','No latent update or generated guidance sample',
                'Pooling may violate paper Gaussian embedding assumptions','FP32 AD is not exact real arithmetic',
                'Full Jacobian timing excludes derivative of the score and VAE/generator backward'],
        runner_sha256=sha(__file__), encoder_code_sha256=sha(ROOT/'inference/physics_guidance.py'),
        preprocessing_code_sha256=sha(ROOT/'inference/reference/cogvideo_guidance.py'),
        pc_scores_sha256=sha(batch/'videocon/scores.json'),
        approximation_audit='Post-hoc stochastic Lanczos on stored full Gram checks spectral truncation and trace estimation only; does not establish matrix-free encoder runtime or stability')
    write_json(out/'protocol.json',p)


def measure(out):
    import imageio.v3 as iio
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='0': raise RuntimeError('GPU0 only')
    p=json.loads((out/'protocol.json').read_text())
    assert p['runner_sha256']==sha(__file__)
    for key,file in [('encoder_code_sha256','inference/physics_guidance.py'),('preprocessing_code_sha256','inference/reference/cogvideo_guidance.py')]:
        assert p[key]==sha(ROOT/file)
    cfg=json.loads((ROOT/'inference/configs/checked_rollout_pooled.json').read_text())
    status=dict(state='waiting_for_gpu0',completed=0,total=len(p['tasks']))
    write_json(out/'status.json',status)
    with open(ROOT.parent/'.gpu0-research.lock','a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        start=time.perf_counter()
        try:
            torch.set_num_threads(4);torch.cuda.set_device(0);torch.cuda.set_per_process_memory_fraction(.55)
            torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
            torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=False
            if torch.cuda.mem_get_info()[0]<8*1024**3: raise RuntimeError('Need 8 GiB free on GPU0')
            enc=VJEPA2Tokens(ROOT,cfg,torch.device('cuda:0'));enc.encoder.use_activation_checkpointing=False
            ref=SimpleNamespace(config=PhysicsGuidanceConfig(num_frames=16),crop_size=(256,256),device=torch.device('cuda:0'),dtype=torch.float32,
                image_mean=enc.mean.permute(0,2,1,3,4),image_std=enc.std.permute(0,2,1,3,4))
            gamma=enc.encoder.norm.weight.detach().double()
            assert float(gamma.abs().min())>0
            normal=gamma.reciprocal();normal/=normal.norm()
            provenance=dict(encoder=enc.provenance,config=cfg,torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),
                checkpoint_sha256=sha(ROOT/cfg['world_checkpoint']),gpu_sharing='Other users compute concurrently; timings not isolated benchmarks')
            write_json(out/'provenance.json',provenance)
            for task in p['tasks']:
                key=f"scene_{task['scene']:02d}_{task['variant']}"
                if (out/f'{key}.json').exists():
                    prior=json.loads((out/f'{key}.json').read_text());assert prior['video_sha256']==task['video_sha256']
                    assert (out/f'{key}_gram.npz').exists()
                    status['completed']+=1;continue
                assert sha(task['video'])==task['video_sha256']
                status.update(state='running',active=key,rows_done=0);write_json(out/'status.json',status)
                frames=iio.imread(task['video'],plugin='FFMPEG');assert frames.shape==(49,480,720,3)
                decoded=torch.from_numpy(frames.copy()).permute(3,0,1,2)[None].float()/127.5-1
                x=VJEPAPhysicsGuidance._preprocess(ref,decoded).permute(0,2,1,3,4).contiguous()
                x=variants(x)[task['variant']].detach().requires_grad_(True)
                del frames,decoded
                torch.cuda.reset_peak_memory_stats();t=time.perf_counter()
                y=enc(x).mean((1,2)).flatten()
                jac=np.empty((len(y),x.numel()),dtype=np.float32)
                assert jac.shape==(1024,3145728)
                for row in range(len(y)):
                    grad,=torch.autograd.grad(y[row],x,retain_graph=True)
                    jac[row]=grad.detach().flatten().cpu().numpy()
                    if (row+1)%64==0:
                        status.update(rows_done=row+1,active_seconds=time.perf_counter()-t)
                        write_json(out/'status.json',status);print(json.dumps(status),flush=True)
                torch.cuda.synchronize();jac_seconds=time.perf_counter()-t
                # Check FP32 row assembly against an independently evaluated VJP.
                rng=torch.Generator(device='cuda:0').manual_seed(9001)
                v=torch.randn(y.shape,device=y.device,generator=rng)
                direct,=torch.autograd.grad((y*v).sum(),x)
                projection=np.asarray(v.detach().cpu(),dtype=np.float64)@jac
                target=direct.detach().flatten().cpu().numpy().astype(np.float64)
                vjp_error=float(np.linalg.norm(projection-target)/np.linalg.norm(target))
                del direct,grad,y,x,projection,target
                torch.cuda.empty_cache()
                tg=time.perf_counter();gram=torch.zeros((1024,1024),device='cuda:0',dtype=torch.float64)
                reverse=torch.zeros_like(gram)
                # Accumulate in opposite orders to audit reduction error without recomputing products.
                pieces=[]
                for col in range(0,jac.shape[1],65536):
                    block=torch.from_numpy(jac[:,col:col+65536].copy()).to('cuda:0',dtype=torch.float64)
                    prod=block@block.T;gram+=prod;pieces.append(prod.cpu());del block,prod
                for piece in reversed(pieces): reverse+=piece.to('cuda:0')
                accumulation_error=float((gram-reverse).norm()/gram.norm());del reverse,pieces
                result=spectrum(gram,normal)
                torch.cuda.synchronize();gram_seconds=time.perf_counter()-tg
                np.savez_compressed(out/f'{key}_gram.npz',gram=gram.cpu().numpy(),normal=normal.cpu().numpy())
                result.update(**task,jacobian_shape=list(jac.shape),jacobian_storage_gib=jac.nbytes/1024**3,
                    jacobian_seconds=jac_seconds,gram_seconds=gram_seconds,seconds=time.perf_counter()-t,
                    peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3,
                    assembled_vs_direct_vjp_relative_error=vjp_error,gram_accumulation_order_relative_error=accumulation_error)
                if not np.isfinite(jac).all(): raise FloatingPointError('Nonfinite Jacobian')
                del jac,gram
                assert all(not z.requires_grad and z.grad is None for z in enc.parameters())
                write_json(out/f'{key}.json',result)
                status['completed']+=1;write_json(out/'status.json',status)
                print(json.dumps(dict(completed=key,S=result['score_nonnull'],seconds=result['seconds'])),flush=True)
            status.update(state='complete',seconds=time.perf_counter()-start)
        except BaseException as exc:
            status.update(state='failed',error=repr(exc));raise
        finally: write_json(out/'status.json',status)


def analyze(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scipy.stats import spearmanr
    p=json.loads((out/'protocol.json').read_text())
    assert json.loads((out/'status.json').read_text())['state']=='complete'
    pcpath=Path(p['source_batch'])/'videocon/scores.json'
    assert sha(pcpath)==p['pc_scores_sha256']
    pcs=json.loads(pcpath.read_text())
    rows=[json.loads((out/f"scene_{t['scene']:02d}_{t['variant']}.json").read_text()) for t in p['tasks']]
    originals=[r for r in rows if r['variant']=='original']
    for r in originals:
        pc,=[v for v in pcs if v['metric']=='pc' and v['video_sha256']==r['video_sha256']]
        r['pc']=pc['score']
    scores=np.array([r['score_nonnull'] for r in originals]);pc=np.array([r['pc'] for r in originals])
    rho=float(spearmanr(scores,pc).statistic)
    perms=[float(spearmanr(scores,per).statistic) for per in itertools.permutations(pc)]
    exact_p=float(np.mean(np.abs(perms)>=abs(rho)-1e-12))
    controls=[]
    for r in rows:
        if r['variant']=='original': continue
        base,=[b for b in originals if b['scene']==r['scene']]
        controls.append(dict(scene=r['scene'],variant=r['variant'],original_score=base['score_nonnull'],score=r['score_nonnull'],
            score_difference=r['score_nonnull']-base['score_nonnull'],control_preferred=r['score_nonnull']>base['score_nonnull']))
    summary=dict(n_originals=len(originals),n_controls=len(controls),spearman_score_pc=rho,exact_two_sided_permutation_p=exact_p,
        pearson_score_pc=float(np.corrcoef(scores,pc)[0,1]),
        leave_one_out_spearman=[float(spearmanr(np.delete(scores,i),np.delete(pc,i)).statistic) for i in range(len(pc))],
        orientation='Larger score favored; E=-score has negated correlation', controls=controls,
        median_jacobian_seconds=float(np.median([r['jacobian_seconds'] for r in rows])),
        median_gram_seconds=float(np.median([r['gram_seconds'] for r in rows])),
        maximum_gpu_gib=max(r['peak_allocated_gib'] for r in rows),
        maximum_vjp_relative_error=max(r['assembled_vs_direct_vjp_relative_error'] for r in rows),
        originals=[{k:r[k] for k in ('scene','caption','pc','score_nonnull','energy_density','singular_min','singular_max','trace_mean','seconds')} for r in originals],
        scope='Exploratory pooled V-JEPA2 spectral diagnostic on previously seen CogVideoX-5B clips; no guidance improvement claim')
    write_json(out/'summary.json',summary)
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    axes[0].scatter(scores,pc)
    for r in originals: axes[0].annotate(str(r['source_line']),(r['score_nonnull'],r['pc']))
    axes[0].set(xlabel='S = sum log singular values (higher favored)',ylabel='VideoCon-Physics PC',title=f'n=6 development; rho={rho:.3f}, p={exact_p:.3f}')
    for r in originals: axes[1].semilogy(r['singular_values'],label=f"line {r['source_line']}")
    axes[1].set(xlabel='Ascending singular-value index',ylabel='Singular value',title='Complete non-null spectrum');axes[1].legend(fontsize=7)
    axes[2].bar([f"{c['scene']} {c['variant']}" for c in controls],[c['score_difference'] for c in controls]);axes[2].axhline(0,color='black',lw=1)
    axes[2].tick_params(axis='x',rotation=30);axes[2].set(ylabel='S(control) - S(original)',title='Positive: control receives higher score')
    fig.tight_layout();fig.savefig(out/'spectrum_pc_controls.png',dpi=160);plt.close(fig)
    print(json.dumps(summary,indent=2))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['prepare','measure','analyze']);ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args();globals()[args.action](args.output.resolve())
