"""CPU-only SLQ audit for the proposed regularized energy on retained Grams.

Separates numerical integration error from stochastic trace error. This does
not measure an encoder JVP/VJP implementation or establish generation speedup.
"""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
from audit_spectral_slq import lanczos_quadrature, SEEDS, PROBES
from study_jepa_spectrum import null_complement
from run_threeway_videophy import ROOT, read, save, sha, stamp

DEPTHS = [8,16,32,64,128]


def evaluate(path, regularizer):
    started=time.perf_counter()
    with np.load(path) as data:
        gram=torch.from_numpy(data['gram'].copy())
        q=null_complement(torch.from_numpy(data['normal'].copy()))
    a=q.T@gram@q;a=(a+a.T)/2
    values,vectors=torch.linalg.eigh(a)
    if float(values[0])<=0:raise FloatingPointError('Unresolved exact Gram spectrum')
    d=len(values);shifted=values+regularizer
    truth=float(.5*shifted.log().sum())
    operator=a+regularizer*torch.eye(d,dtype=torch.float64)
    measurements=[]
    for seed in SEEDS:
        rng=torch.Generator().manual_seed(seed)
        probes=(2*torch.randint(0,2,(d,PROBES),generator=rng).double()-1)/np.sqrt(d)
        exact_forms=((vectors.T@probes).square()*shifted.log()[:,None]).sum(0)*d/2
        forms_by_depth=lanczos_quadrature(operator,probes,DEPTHS)
        for depth,forms in forms_by_depth.items():
            forms=forms*d/2
            for count in [4,8,16]:
                estimate=float(forms[:count].mean());ideal=float(exact_forms[:count].mean())
                measurements.append(dict(seed=seed,depth=depth,probes=count,operator_calls=depth*count,
                    estimate=estimate,truth=truth,total_error=estimate-truth,
                    lanczos_error=estimate-ideal,monte_carlo_error=ideal-truth))
    return dict(gram=str(path),gram_sha256=sha(path),regularizer=regularizer,exact_score=truth,
        condition_before=float(values[-1]/values[0]),condition_after=float(shifted[-1]/shifted[0]),
        cpu_audit_seconds=time.perf_counter()-started,measurements=measurements)


def summarize(results, regularizer):
    lookup={Path(r['gram']).stem:r for r in results}
    rows=[]
    for depth in DEPTHS:
        for count in [4,8,16]:
            measurements=[m for r in results for m in r['measurements'] if m['depth']==depth and m['probes']==count]
            pairs=[]
            for scene in [1,6]:
                original=lookup[f'scene_{scene:02d}_original_gram']
                for variant in ['freeze_first','blur_sigma3']:
                    control=lookup[f'scene_{scene:02d}_{variant}_gram']
                    truth=control['exact_score']-original['exact_score']
                    for seed in SEEDS:
                        def measurement(result):
                            return next(m for m in result['measurements'] if (m['depth'],m['probes'],m['seed'])==(depth,count,seed))
                        estimate=measurement(control)['estimate']-measurement(original)['estimate']
                        pairs.append(dict(scene=scene,variant=variant,seed=seed,exact_gain=truth,
                            estimated_gain=estimate,error=estimate-truth,direction_correct=bool(np.sign(estimate)==np.sign(truth))))
            rows.append(dict(depth=depth,probes=count,operator_calls=depth*count,
                median_abs_score_error=float(np.median([abs(m['total_error']) for m in measurements])),
                maximum_abs_score_error=max(abs(m['total_error']) for m in measurements),
                median_abs_lanczos_error=float(np.median([abs(m['lanczos_error']) for m in measurements])),
                median_abs_trace_error=float(np.median([abs(m['monte_carlo_error']) for m in measurements])),
                correct_control_directions=sum(p['direction_correct'] for p in pairs),control_pairs=len(pairs),
                median_abs_paired_gain_error=float(np.median([abs(p['error']) for p in pairs])),
                maximum_abs_paired_gain_error=max(abs(p['error']) for p in pairs),pairs=pairs))
    return dict(state='complete',regularizer=regularizer,gram_count=len(results),measurements=rows,
        proposed_guidance_acceptance_total_gain=1.023,
        interpretation=['Stored full Gram matrices only; no encoder runtime or memory saving demonstrated.',
            'Control changes are much larger than many guidance-candidate differences. Correct control directions do not establish accurate candidate selection.',
            'Each matrix-free operator action would require a JVP and VJP; depth times probes counts operator actions, not encoder forward calls.',
            'Common probes across pairs reduce some noise, but estimator error must still be compared with actual candidate acceptance margins.',
            'No GPU generation settings changed; this is an approximation audit, not evidence of better PC.'])


def main(out):
    torch.set_num_threads(4)
    out.mkdir(parents=True,exist_ok=True)
    source=ROOT/'runs/5b-jepa-spectrum-20261125'
    proposal=ROOT/'runs/5b-energy-revision-audit-20261126/followup_proposal.json'
    regularizer=read(proposal)['regularizer']
    paths=[source/f'scene_{i:02d}_original_gram.npz' for i in range(1,7)]
    paths += [source/f'scene_{i:02d}_{v}_gram.npz' for i in [1,6] for v in ['freeze_first','blur_sigma3']]
    protocol=dict(regularizer=regularizer,regularizer_source=str(proposal),regularizer_source_sha256=sha(proposal),
        depths=DEPTHS,probes=PROBES,seeds=SEEDS,source_sha256={str(Path(__file__)):sha(__file__),
        str(ROOT/'inference/scripts/audit_spectral_slq.py'):sha(ROOT/'inference/scripts/audit_spectral_slq.py')},
        input_sha256={str(p):sha(p) for p in paths})
    if (out/'protocol.json').exists():
        if read(out/'protocol.json') != protocol:raise RuntimeError('Audit protocol/source drift')
    else:save(out/'protocol.json',protocol)
    results=[]
    for path in paths:
        target=out/(path.stem+'.json')
        if target.exists():result=read(target)
        else:
            result=evaluate(path,regularizer);save(target,result)
        results.append(result)
        save(out/'status.json',dict(state='running',completed=len(results),total=len(paths),updated_at_utc=stamp()))
        print(json.dumps(dict(gram=path.name,seconds=result['cpu_audit_seconds'],condition_before=result['condition_before'],condition_after=result['condition_after'])),flush=True)
    summary=summarize(results,regularizer);save(out/'summary.json',summary)
    save(out/'status.json',dict(state='complete',completed=len(results),total=len(paths),updated_at_utc=stamp()))
    for row in summary['measurements']:
        if row['probes']==16:print(json.dumps({k:v for k,v in row.items() if k!='pairs'}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    main(parser.parse_args().output.resolve())
