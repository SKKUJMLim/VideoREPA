"""Optional unit-direction energy diagnostic on retained development matrices.

No PC/SA access, native encoder run, generation, or revision of scheduled jobs.
"""
import argparse
import os
from pathlib import Path
import sys
import numpy as np
import torch
from run_threeway_videophy import ROOT, read, save, sha, stamp
sys.path.insert(0, str(ROOT/'inference'))
from pooled_direction_metric import complement, direction_energy


def main(out):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('CPU-only diagnostic; hide CUDA')
    torch.set_num_threads(4)
    geometry=ROOT/'runs/5b-energy-revision-audit-20261126/pooled_geometry'
    source=ROOT/'runs/5b-jepa-spectrum-20261125'
    rows=read(geometry/'summary.json')['rows']
    files=[geometry/'summary.json', geometry/'pooled_embeddings.npz']
    for row in rows:
        prefix=f'scene_{row["scene"]:02d}_{row["variant"]}'
        files += [source/(prefix+'.json'), source/(prefix+'_gram.npz')]
    out.mkdir(parents=True,exist_ok=False)
    save(out/'protocol.json',dict(created_at_utc=stamp(),feature='Normalize the centered de-affined pooled feature to unit length after removing its constant channel direction.',
        effective_dimension=1022,singular_floor=1e-6,
        hypothesis='Remove pooled radial scale and radial derivative as possible nuisance influences; useful physics information may also be discarded.',
        status='Optional diagnostic only; not added to current or scheduled follow-up conditions.',
        source_paper='https://arxiv.org/html/2510.05949v1',
        paper_distinction='Equation5 has no added radial density term. This nonlinear feature-map change is a separate surrogate, not a missing-term fix or proof of Gaussian/uniform embeddings.',
        source_sha256={str(p):sha(p) for p in [Path(__file__).resolve(), ROOT/'inference/pooled_direction_metric.py']},
        input_sha256={str(p):sha(p) for p in files},
        scope=['Six historical original clips and four freeze/blur controls; not independent validation.',
            'Includes previously exposed calibration lines, not the eight reserved validation prompts.',
            'Reuses CPU pooled features and retained GPU FP64 Jacobian Grams; no same-forward native parity claim.',
            'No PC/SA fitting, encoder execution, new video or measured Jacobian speedup.',
            'L2 normalization does not establish a uniform angular distribution or physical validity.']))
    checkpoint=ROOT/'ckpt/vjepa2-vitl.pt'
    state=torch.load(checkpoint,map_location='cpu',mmap=True,weights_only=False)
    weights={k.removeprefix('module.').removeprefix('backbone.'):v
             for k,v in state['target_encoder'].items()}
    gamma=weights['norm.weight'].detach().double().clone()
    beta=weights['norm.bias'].detach().double().clone()
    del state,weights
    np.savez(out/'fixed_layernorm_affine.npz',gamma=gamma.numpy(),beta=beta.numpy())
    q=complement(torch.ones_like(gamma)); results=[]
    with np.load(geometry/'pooled_embeddings.npz') as features:
        for row in rows:
            key=f'scene_{row["scene"]:02d}_{row["variant"]}'
            with np.load(source/(key+'_gram.npz')) as data:
                g=torch.from_numpy(data['gram'].copy()).double()
                n=torch.from_numpy(data['normal'].copy()).double()
            torch.testing.assert_close(n/n.norm(),gamma.reciprocal()/gamma.reciprocal().norm(),rtol=1e-12,atol=1e-12)
            pooled=torch.from_numpy(features[key].copy()).double()
            result=direction_energy(g,pooled,gamma,beta)
            # Independent determinant/cofactor identity in the d-1 dimensional
            # fixed LayerNorm plane; only valid without clipping/non-full rank.
            reduced=q.T@(g/gamma[:,None]/gamma[None,:])@q
            reduced=(reduced+reduced.T)/2
            z=q.T@((pooled-beta)/gamma); radius=z.norm();u=z/radius
            sign,logdet=torch.linalg.slogdet(reduced)
            if sign != 1 or result['clipped_count']:
                raise FloatingPointError('Cannot apply the unclipped cofactor identity')
            cofactor=-.5*logdet-.5*torch.dot(u,torch.linalg.solve(reduced,u)).log()+(len(gamma)-2)*radius.log()
            error=abs(result['energy']-float(cofactor))
            if error > 1e-4:raise FloatingPointError('Tangent/cofactor energy mismatch')
            raw=read(source/(key+'.json'))
            results.append(dict(scene=row['scene'],source_line=row['source_line'],variant=row['variant'],
                original_exact_energy=raw['energy_density'],cofactor_identity_error=error,**result))
    pairs=[]
    for scene in (1,6):
        original=next(r for r in results if r['scene']==scene and r['variant']=='original')
        for variant in ('freeze_first','blur_sigma3'):
            control=next(r for r in results if r['scene']==scene and r['variant']==variant)
            delta=control['energy']-original['energy']
            pairs.append(dict(scene=scene,control=variant,control_minus_original_energy=delta,
                original_preferred=delta>0,original_exact_control_minus_original_energy=
                control['original_exact_energy']-original['original_exact_energy']))
    result=dict(state='complete_cpu_retrospective_diagnostic',rows=results,pairs=pairs,
        original_preferred_count=sum(p['original_preferred'] for p in pairs),control_count=len(pairs),
        maximum_cofactor_identity_error=max(r['cofactor_identity_error'] for r in results),
        affine_file_sha256=sha(out/'fixed_layernorm_affine.npz'),
        limitations=read(out/'protocol.json')['scope'],promotion=False)
    save(out/'summary.json',result)
    print({k:result[k] for k in ['state','original_preferred_count','control_count','maximum_cofactor_identity_error']})
    print(pairs)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    main(parser.parse_args().output.resolve())
