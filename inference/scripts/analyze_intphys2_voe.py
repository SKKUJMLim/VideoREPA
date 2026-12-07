"""Scene-clustered possible/impossible ranking; fixed sign, no selection."""
import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np
from run_threeway_videophy import read,save,sha,stamp
from analyze_joint_model_guidance import write_csv


def rank_score(possible,impossible):
    return float(impossible>possible)+.5*float(impossible==possible)


def cluster_summary(values):
    a=np.asarray(values,float);assert a.ndim==2 and a.shape[1]==2
    rng=np.random.default_rng(20261203);scene=a.mean(1)
    boot=np.concatenate([scene[rng.integers(0,len(scene),(1000,len(scene)))].mean(1) for _ in range(20)])
    return dict(scenes=len(scene),pairs=a.size,accuracy=float(a.mean()),scene_cluster_bootstrap95=np.quantile(boot,[.025,.975]).tolist(),
                wins=int((a==1).sum()),ties=int((a==.5).sum()),losses=int((a==0).sum()),both_contrasts_correct=float(np.all(a==1,axis=1).mean()))


def main(out,stage):
    p=read(out/'protocol.json');digest=sha(out/'protocol.json');stages=['sensitivity'] if stage=='sensitivity' else ['sensitivity','prediction']
    metrics=['sensitivity_global16'] if stage=='sensitivity' else p['metrics'];data={};score_rows=[]
    for name in stages:
        for gpu in [0,3]:assert read(out/name/f'status_gpu{gpu}.json')['state']=='complete'
    for row in p['rows']:
        key=row['split']+'_'+row['name'];combined=dict(row)
        for name in stages:
            r=read(out/name/'scores'/f'{key}.json');assert r['video_sha256']==row['video_sha256'] and r['protocol_sha256']==digest
            if name=='sensitivity':input_hash=r['details']['input_sha256']
            else:assert r['global_input_sha256']==input_hash,'Uniform-input mismatch between methods'
            combined.update({m:r[m] for m in metrics if m in r});combined[name+'_seconds']=r['seconds']
        assert all(np.isfinite(combined[m]) for m in metrics)
        data[(row['split'],row['SceneIndex'],row['type'])]=combined;score_rows.append(combined)
    results={};pairs=[];scene_results={}
    for split in ['Debug','Main']:
        ids=list(dict.fromkeys(r['SceneIndex'] for r in p['rows'] if r['split']==split));values={m:[] for m in metrics};scene_results[split]={}
        for scene in ids:
            ref=data[(split,scene,'1_Possible')];scene_results[split][scene]={}
            for metric in metrics:
                scores=[]
                for prefix in ['1','2']:
                    a=data[(split,scene,prefix+'_Possible')];b=data[(split,scene,prefix+'_Impossible')]
                    score=rank_score(a[metric],b[metric]);scores.append(score)
                    pairs.append(dict(split=split,scene=scene,pair=prefix,metric=metric,condition=ref['condition'],difficulty=ref['Difficulty'],camera=ref['Camera'],possible=a[metric],impossible=b[metric],margin=b[metric]-a[metric],correct=score))
                values[metric].append(scores);scene_results[split][scene][metric]=scores
        if split=='Main':
            results[split]={metric:cluster_summary(values[metric]) for metric in metrics}
            for metric in metrics:
                results[split][metric]['subgroups']={}
                for field in ['condition','Difficulty','Camera']:
                    groups=defaultdict(list)
                    for i,scene in enumerate(ids):groups[data[(split,scene,'1_Possible')][field]].append(values[metric][i])
                    results[split][metric]['subgroups'][field]={g:cluster_summary(v) for g,v in groups.items()}
        else:
            results[split]={}
            for metric in metrics:
                repeat_groups=defaultdict(list)
                for scene in ids:repeat_groups[scene.split('_')[0]].append(scene_results[split][scene][metric])
                results[split][metric]=dict(base_scenes=len(repeat_groups),render_repetitions=3,pair_accuracy=float(np.mean(values[metric])),
                    repeat_agreement=float(np.mean([len(set(np.asarray(v)[:,j]))==1 for v in repeat_groups.values() for j in range(2)])),
                    all_three_repeats_correct=float(np.mean([np.all(np.asarray(v)[:,j]==1) for v in repeat_groups.values() for j in range(2)])),
                    limitation='5 base scenes with3 render repetitions; not15 independent scenes; overlaps first5 Main scenes.')
    if stage=='prediction':
        ids=list(scene_results['Main']);diff=[]
        for scene in ids:
            v=scene_results['Main'][scene];diff.append(np.array(v['prediction_window_max'])-np.array(v['sensitivity_global16']))
        # Cluster bootstrap on paired scene-level method differences.
        a=np.asarray(diff).mean(1);rng=np.random.default_rng(20261203);boots=np.concatenate([a[rng.integers(0,len(a),(1000,len(a)))].mean(1) for _ in range(20)])
        ci=np.quantile(boots,[.025,.975]).tolist();predict_lower=results['Main']['prediction_window_max']['scene_cluster_bootstrap95'][0]
        gate=predict_lower>.5 and ci[0]>0
        results['prediction_vs_sensitivity']=dict(accuracy_difference=float(a.mean()),paired_scene_cluster95=ci)
        results['guidance_eligibility']=dict(passed=bool(gate),rule=p['decision'],generation_started=False,
            interpretation='Benchmark discrimination prerequisite passed; generated-video transfer and action preservation still require separate validation.' if gate else 'Prerequisite not established; do not start new guidance generation from this benchmark result.')
    summary=dict(state='complete',stage=stage,created_at_utc=stamp(),protocol_sha256=digest,results=results,
        mean_video_seconds={name:float(np.mean([r[name+'_seconds'] for r in score_rows if r['split']=='Main'])) for name in stages},
        limitations=['Existing ViT-L checkpoint, not paper ViT-H or hyperparameter-swept leaderboard reproduction.','Preprocessing full-frame256 follows our guidance; official sample config uses224.','Fixed context8; no context/frame-rate/energy-sign selection from Main labels.','Uniform16 and sliding-window scores have different temporal coverage.','Prediction uses BF16, sensitivity FP32; not a pure objective-only controlled comparison.','Known physical possible/impossible labels only; ranking is not a validated gradient or generative repair signal.','Unknown difficulty rows retained as published.'])
    save(out/f'{stage}_analysis.json',summary);write_csv(out/f'{stage}_pairs.csv',pairs);write_csv(out/f'{stage}_scores.csv',score_rows)
    print({m:results['Main'][m]['accuracy'] for m in metrics},flush=True)
    if stage=='prediction':
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(8,4));means=[results['Main'][m]['accuracy'] for m in metrics];cis=np.array([results['Main'][m]['scene_cluster_bootstrap95'] for m in metrics]).T
        ax.bar(range(len(metrics)),means,color=['#64748b','#a78bfa','#2563eb','#38bdf8']);ax.errorbar(range(len(metrics)),means,yerr=[np.array(means)-cis[0],cis[1]-np.array(means)],fmt='none',color='black',capsize=4);ax.axhline(.5,linestyle='--',color='gray');ax.set(ylim=(0,1),ylabel='Possible/impossible paired ranking accuracy',title='IntPhys2 Main:253 scene clusters /506 contrasts');ax.set_xticks(range(len(metrics)),['Sensitivity\nuniform16','Prediction\nuniform16','Prediction\nwindow max','Prediction\nwindow mean']);fig.tight_layout();fig.savefig(out/'summary.png',dpi=180);fig.savefig(out/'summary.pdf');plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--stage',choices=['sensitivity','prediction'],required=True);a=parser.parse_args();main(a.output.resolve(),a.stage)
