# GPU0-only runtime adapter,2026-12-04; frozen original retained.
"""Paired332-prompt analysis. No AUROC, selection, or reserved-prompt evaluation."""
import argparse
import csv
from pathlib import Path
import numpy as np
from scipy.stats import pearsonr,spearmanr
from run_threeway_videophy import read,save,sha,stamp
from analyze_joint_model_guidance import write_csv


def paired(a,b):
    a=np.asarray(a,float);b=np.asarray(b,float);delta=b-a;rng=np.random.default_rng(20261203)
    boot=np.concatenate([delta[rng.integers(0,len(delta),(1000,len(delta)))].mean(1) for _ in range(20)])
    return dict(n=len(delta),baseline_mean=float(a.mean()),method_mean=float(b.mean()),mean_difference=float(delta.mean()),
        paired_prompt_bootstrap95=np.quantile(boot,[.025,.975]).tolist(),up=int((delta>0).sum()),down=int((delta<0).sum()),tie=int((delta==0).sum()))


def correlations(a,b):
    if np.std(a)==0 or np.std(b)==0:return dict(pearson=None,spearman=None)
    return dict(pearson=float(pearsonr(a,b).statistic),spearman=float(spearmanr(a,b).statistic))


def main(out):
    p=read(out/'experiment.json');assert read(out/'videocon/status.json')['state']=='complete'
    for gpu in [0]:assert read(out/'terminal_energy'/f'status_gpu{gpu}.json')['state']=='complete'
    values={}
    for row in p['historical_rows']:
        r=dict(row);r['line']=int(r['line'])
        for k in ['pc','sa','generation_seconds']:r[k]=float(r[k])
        values[(r['line'],r['method'])]=r
    scores={(r['line'],r['metric']):r for r in read(out/'videocon/scores.json') if not r['control']}
    for line in p['eval_lines']:
        folder=out/f'line_{line:04d}'/'st_jepa';m=read(folder/'manifest.json');s=m['samples'][0];assert m['status']=='complete'
        pc=scores[(line,'pc')];sa=scores[(line,'sa')];assert pc['video_sha256']==sa['video_sha256']==s['sha256']
        values[(line,'st_jepa')]=dict(line=line,method='st_jepa',video=str(folder/s['file']),video_sha256=s['sha256'],pc=pc['score'],sa=sa['score'],generation_seconds=s['generation_seconds'])
    metrics=['sensitivity','global_logvolume','st_primary','st_independent']
    for key,r in values.items():
        e=read(out/'terminal_energy'/f'line_{key[0]:04d}_{key[1]}.json');assert e['video_sha256']==r['video_sha256']
        for metric in metrics:r[metric]=e[metric]['energy'];r[metric+'_seconds']=e[metric]['seconds']
    methods=['cogvideox','videorepa','guide5','st_jepa'];lines=p['eval_lines'];assert len(lines)==332 and len(values)==1328
    arr=lambda method,key:np.array([values[(line,method)][key] for line in lines])
    result=dict(state='complete',created_at_utc=stamp(),n=332,seed=42,protocol_sha256=sha(out/'experiment.json'),means={},comparisons={},energy={},scorer_only_ablation={})
    for method in methods:
        result['means'][method]={k:float(arr(method,k).mean()) for k in ['pc','sa','generation_seconds']}
        result['scorer_only_ablation'][method]={metric:dict(**correlations(arr(method,metric),arr(method,'pc')),mean_scoring_seconds=float(arr(method,metric+'_seconds').mean())) for metric in metrics}
    for base in methods[:-1]:
        pc=arr('st_jepa','pc')-arr(base,'pc');sa=arr('st_jepa','sa')-arr(base,'sa')
        result['comparisons']['st_jepa_vs_'+base]=dict(pc=paired(arr(base,'pc'),arr('st_jepa','pc')),sa=paired(arr(base,'sa'),arr('st_jepa','sa')),both_improved=int(((pc>0)&(sa>0)).sum()))
    dpc=arr('st_jepa','pc')-arr('cogvideox','pc')
    for metric in metrics:
        base=arr('cogvideox',metric);ours=arr('st_jepa',metric);de=base-ours;lower=de>0
        result['energy'][metric]=dict(baseline_mean=float(base.mean()),ours_mean=float(ours.mean()),lower=int(lower.sum()),higher=int((de<0).sum()),ties=int((de==0).sum()),
            reduction_vs_pc_gain=correlations(de,dpc),energy_lower_subset_mean_pc_gain=float(dpc[lower].mean()) if lower.any() else None)
    a=arr('cogvideox','st_primary')-arr('st_jepa','st_primary');b=arr('cogvideox','st_independent')-arr('st_jepa','st_independent')
    result['probe_generalization']=dict(primary_vs_independent_reduction=correlations(a,b),both_lower=int(((a>0)&(b>0)).sum()),primary_lower_independent_not_lower=int(((a>0)&(b<=0)).sum()))
    updates=[]
    for line in lines:
        for r in read(out/f'line_{line:04d}/st_jepa/guidance_summary.json')['updates']:
            before=r['energy_before'];after=r['energy_after'];updates.append(dict(line=line,step=r['step_index'],timestep=r['timestep'],energy_before=before['energy'],energy_after=after['energy'],
                decrease=before['energy']-after['energy'],scale_logdet_change=after['logdet_scale_term']-before['logdet_scale_term'] if before['s']>0 and after['s']>0 else None,
                normalized_logdet_change=after['logdet_normalized_term']-before['logdet_normalized_term'] if before['s']>0 and after['s']>0 else None,
                gradient_rms=r['gradient_rms'],actual_correction_rms=r['actual_correction_rms'],relative_correction_rms=r['relative_correction_rms'],seconds=r['seconds'],peak_gpu_allocated_bytes=r['peak_gpu_allocated_bytes']))
    result['guidance']=dict(total_updates=len(updates),energy_decreased=sum(r['decrease']>0 for r in updates),energy_increased=sum(r['decrease']<0 for r in updates),mean_callback_seconds=float(np.mean([r['seconds'] for r in updates])))
    result['limitations']=['Implicit density proxy, not actual training density or full spectrum reconstruction.','One seed; development prompts, no seed generalization.','Representation, objective, update direction and timing changed jointly; scorer-only ablation cannot attribute generation gains.','Normalized spectrum term depends on epsilon/s as well as spectrum shape.','PC/SA are automated evaluator outputs, not human physics labels; no VideoPhy AUROC.','Reserved10 prompts excluded from scoring, analysis and viewing.','Actual video motion review pending; contact sheets alone do not establish physical repair.']
    save(out/'analysis.json',result);write_csv(out/'scores_332_fourway.csv',list(values.values()));write_csv(out/'guidance_updates_332.csv',updates)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    for ax,key in zip(axes,['pc','sa','generation_seconds']):
        y=[result['means'][m][key]/(60 if key=='generation_seconds' else 1) for m in methods]
        ax.bar(range(4),y,color=['#64748b','#a78bfa','#38bdf8','#2563eb']);ax.set_xticks(range(4),['CogVideoX','VideoREPA','Previous','ST-JEPA'],rotation=15);ax.set_title('Minutes' if key=='generation_seconds' else key.upper())
    fig.suptitle('332 matched prompts, seed42');fig.tight_layout();fig.savefig(out/'summary.png',dpi=180);fig.savefig(out/'summary.pdf');plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();main(a.output.resolve())
