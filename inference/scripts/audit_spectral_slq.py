"""Offline SLQ accuracy audit against full V-JEPA2 Gram matrices.

This does NOT run a matrix-free encoder; it isolates Lanczos truncation from
Monte Carlo trace error using the exact stored derivative Gram operator.
"""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import torch
from study_jepa_spectrum import null_complement
from screen_sensitivity import write_json,sha

DEPTHS=[8,16,32,64,128]
SEEDS=[1729,2718,3141]
PROBES=16

def lanczos_quadrature(a, probes, depths):
    """Independent fully reorthogonalized Lanczos recurrences in batch.

probes columns have unit norm. Returns v^T log(A) v at requested depths.
"""
    a=a.double();v=probes.double().clone();v/=v.norm(dim=0,keepdim=True)
    previous=torch.zeros_like(v);beta_previous=torch.zeros(v.shape[1],dtype=v.dtype)
    basis=[];alphas=[];betas=[];results={}
    for step in range(max(depths)):
        basis.append(v.clone())
        w=a@v-previous*beta_previous
        alpha=(v*w).sum(dim=0);w-=v*alpha
        q=torch.stack(basis)
        for _ in range(2):
            overlaps=(q*w.unsqueeze(0)).sum(dim=1)
            w-=(q*overlaps[:,None,:]).sum(dim=0)
        beta=w.norm(dim=0)
        alphas.append(alpha)
        depth=step+1
        if depth in depths:
            diag=torch.stack(alphas,dim=1)
            t=torch.diag_embed(diag)
            if betas:
                off=torch.stack(betas,dim=1)
                t+=torch.diag_embed(off,offset=1)+torch.diag_embed(off,offset=-1)
            vals,vec=torch.linalg.eigh(t)
            if float(vals.min())<=0:raise FloatingPointError('Nonpositive Lanczos eigenvalue')
            results[depth]=((vec[:,0,:]**2)*vals.log()).sum(dim=1)
        if depth==max(depths):break
        if bool((beta<1e-25).any()):raise FloatingPointError('Lanczos breakdown; use dimension-sized test without excess steps')
        betas.append(beta)
        previous,v=v,w/beta
        beta_previous=beta
    return results


def audit_one(path):
    data=np.load(path)
    g=torch.from_numpy(data['gram']);normal=torch.from_numpy(data['normal'])
    q=null_complement(normal);a=q.T@g@q;a=(a+a.T)/2
    eigen,vec=torch.linalg.eigh(a)
    if float(eigen.min())<=0:raise FloatingPointError('Unresolved spectrum')
    truth=float(.5*eigen.log().sum());d=len(eigen)
    rows=[]
    for seed in SEEDS:
        rng=torch.Generator().manual_seed(seed)
        probes=(torch.randint(0,2,(d,PROBES),generator=rng).double()*2-1)/np.sqrt(d)
        exact_forms=((vec.T@probes).square()*eigen.log()[:,None]).sum(dim=0)*d/2
        approx=lanczos_quadrature(a,probes,DEPTHS)
        for depth,forms in approx.items():
            forms=forms*d/2
            for count in (4,8,16):
                estimate=float(forms[:count].mean());ideal=float(exact_forms[:count].mean())
                rows.append(dict(seed=seed,depth=depth,probes=count,operator_calls=depth*count,
                    estimate=estimate,truth=truth,total_error=estimate-truth,
                    lanczos_error=estimate-ideal,monte_carlo_error=ideal-truth,
                    error_per_dimension=(estimate-truth)/d))
    return dict(gram=str(path),gram_sha256=sha(path),exact_score=truth,measurements=rows,
        interpretation='Stored full Gram operator; no measured JVP/VJP encoder speed or gradient-through-score guarantee')


def main(out):
    torch.set_num_threads(4)
    audit=out/'slq';audit.mkdir(exist_ok=True)
    protocol=dict(seeds=SEEDS,probes=PROBES,depths=DEPTHS,runner_sha256=sha(__file__),
        scope='Post-hoc computational approximation check on development spectra; not selecting a physical objective by PC',
        error_decomposition='Total = quadrature error + stochastic trace error; exact log quadratic forms from eigendecomposition')
    if (audit/'protocol.json').exists():assert json.loads((audit/'protocol.json').read_text())==protocol
    else:write_json(audit/'protocol.json',protocol)
    results=[]
    for path in sorted(out.glob('*_gram.npz')):
        target=audit/(path.stem+'.json')
        if target.exists():result=json.loads(target.read_text())
        else:
            result=audit_one(path);write_json(target,result)
        results.append(result);print(path.name,flush=True)
    write_json(audit/'status.json',dict(state='complete_for_available_grams',grams=len(results)))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);args=ap.parse_args();main(args.output)
