"""Idealized deflation diagnostic, using exact eigenspaces from the full Gram.

This tests whether large eigenvalues cause slow SLQ convergence. It does not
establish the cost/accuracy of estimating these eigenspaces matrix-free.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from study_jepa_spectrum import null_complement
from audit_spectral_slq import lanczos_quadrature,SEEDS,PROBES
from screen_sensitivity import write_json,sha

def deflate(a,values,vectors,rank):
    tail_values=values[-rank:];u=vectors[:,-rank:];replacement=values.median()
    modified=a-(u*(tail_values-replacement))@u.T
    correction=.5*float(tail_values.log().sum()-rank*replacement.log())
    return (modified+modified.T)/2,correction

def audit(path,out):
    torch.set_num_threads(4)
    data=np.load(path);g=torch.from_numpy(data['gram']);q=null_complement(torch.from_numpy(data['normal']))
    a=q.T@g@q;a=(a+a.T)/2;values,vectors=torch.linalg.eigh(a)
    truth=.5*float(values.log().sum());d=len(values);rows=[]
    for rank in (16,32,64):
        modified,correction=deflate(a,values,vectors,rank)
        modified_values,modified_vectors=torch.linalg.eigh(modified)
        recovered=.5*float(modified_values.log().sum())+correction
        assert abs(recovered-truth)<1e-4
        for seed in SEEDS:
            rng=torch.Generator().manual_seed(seed)
            probes=(torch.randint(0,2,(d,PROBES),generator=rng).double()*2-1)/np.sqrt(d)
            exact_forms=((modified_vectors.T@probes).square()*modified_values.log()[:,None]).sum(dim=0)*d/2+correction
            for depth,forms in lanczos_quadrature(modified,probes,[8,16,32,64]).items():
                forms=forms*d/2+correction
                for count in (4,8,16):
                    estimate=float(forms[:count].mean());ideal=float(exact_forms[:count].mean())
                    rows.append(dict(rank=rank,seed=seed,depth=depth,probes=count,trace_operator_calls=depth*count,
                        estimate=estimate,total_error=estimate-truth,lanczos_error=estimate-ideal,monte_carlo_error=ideal-truth,
                        residual_condition=float(modified_values[-1]/modified_values[0])))
    write_json(out,dict(gram=str(path),gram_sha256=sha(path),runner_sha256=sha(__file__),exact_score=truth,
        caveat='Oracle exact top eigenvectors from full Gram; eigenspace acquisition cost/approximation excluded. This is not a demonstrated cheap estimator.',measurements=rows))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--gram',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();audit(a.gram,a.output)
