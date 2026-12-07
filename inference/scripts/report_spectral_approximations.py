"""Summarize the spectral approximation audit using exact spectra, not PC tuning."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from screen_sensitivity import write_json

def report(out):
    assert json.loads((out/'status.json').read_text())['state']=='complete'
    p=json.loads((out/'protocol.json').read_text())
    data=[];exact={}
    for task in p['tasks']:
        key=f"scene_{task['scene']:02d}_{task['variant']}"
        result=json.loads((out/f'{key}.json').read_text());exact[key]=result
        a=json.loads((out/'slq'/f'{key}_gram.json').read_text())
        assert abs(a['exact_score']-result['score_nonnull'])<1e-5
        data.extend(dict(sample=key,**r) for r in a['measurements'])
    grouped=[]
    for depth in sorted({r['depth'] for r in data}):
        for probes in (4,8,16):
            rows=[r for r in data if r['depth']==depth and r['probes']==probes]
            errors=np.array([r['total_error'] for r in rows])
            agreements=[];rhos=[]
            for seed in (1729,2718,3141):
                sr={r['sample']:r for r in rows if r['seed']==seed}
                originals=[k for k in sr if k.endswith('_original')]
                rhos.append(float(spearmanr([sr[k]['estimate'] for k in originals],[exact[k]['score_nonnull'] for k in originals]).statistic))
                for k in sr:
                    if k.endswith('_original'):continue
                    original='_'.join(k.split('_')[:2])+'_original'
                    agreements.append(bool((sr[k]['estimate']>sr[original]['estimate'])==(exact[k]['score_nonnull']>exact[original]['score_nonnull'])))
            grouped.append(dict(depth=depth,probes=probes,operator_calls=depth*probes,
                mean_absolute_score_error=float(abs(errors).mean()),maximum_absolute_score_error=float(abs(errors).max()),
                mean_quadrature_error=float(np.mean([r['lanczos_error'] for r in rows])),
                mean_absolute_monte_carlo_error=float(np.mean([abs(r['monte_carlo_error']) for r in rows])),
                spearman_estimate_vs_exact_originals_by_seed=rhos,paired_control_direction_agreement=float(np.mean(agreements))))
    summary=json.loads((out/'summary.json').read_text())
    originals=summary['originals']
    result=dict(groups=grouped,
        exact_trace_pc_spearman=float(spearmanr([r['trace_mean'] for r in originals],[r['pc'] for r in originals]).statistic),
        trace_score_spearman=float(spearmanr([r['trace_mean'] for r in originals],[r['score_nonnull'] for r in originals]).statistic),
        scope='SLQ uses an exact stored Gram operator. Operator calls exclude eigenspace acquisition and are not measured encoder or guidance runtime.',
        oracle_deflation=json.loads((out/'slq_deflation_oracle.json').read_text()))
    write_json(out/'approximation_summary.json',result)
    with (out/'scores.csv').open('w',newline='') as f:
        cols=['scene','source_line','variant','score_nonnull','energy_density','trace_mean','singular_min','singular_max','jacobian_seconds','gram_seconds','seconds','peak_allocated_gib']
        writer=csv.DictWriter(f,fieldnames=cols);writer.writeheader()
        for r in exact.values():writer.writerow({k:r[k] for k in cols})
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for probes in (4,8,16):
        rows=[r for r in grouped if r['probes']==probes]
        axes[0].loglog([r['operator_calls'] for r in rows],[r['mean_absolute_score_error'] for r in rows],'-o',label=f'{probes} probes')
        axes[1].plot([r['depth'] for r in rows],[r['mean_quadrature_error'] for r in rows],'-o',label=f'{probes} probes')
    axes[0].set(xlabel='Gram operator calls (not encoder seconds)',ylabel='Mean absolute S error',title='10 samples × 3 probe seeds')
    axes[1].set(xlabel='Lanczos depth',ylabel='Mean quadrature bias',title='Separate from stochastic trace error')
    for ax in axes:ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/'slq_accuracy.png',dpi=160);plt.close(fig)
    print(json.dumps(dict(groups=grouped,exact_trace_pc_spearman=result['exact_trace_pc_spearman']),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();report(a.output)
