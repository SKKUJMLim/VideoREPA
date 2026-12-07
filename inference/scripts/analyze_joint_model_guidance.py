"""Paired, descriptive analysis of frozen model and guidance outputs."""
import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import spearmanr
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'inference'))
from run_threeway_videophy import read,save,sha,stamp


def paired(a,b):
    a=np.asarray(a,dtype=float);b=np.asarray(b,dtype=float);d=b-a
    rng=np.random.default_rng(20261130)
    means=np.concatenate([d[rng.integers(0,len(d),(1000,len(d)))].mean(1) for _ in range(50)])
    return dict(n=len(d),baseline_mean=float(a.mean()),method_mean=float(b.mean()),delta_mean=float(d.mean()),
                descriptive_bootstrap95=np.quantile(means,[.025,.975]).tolist(),up=int((d>0).sum()),down=int((d<0).sum()),tie=int((d==0).sum()))


def write_csv(path,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)


def main(out):
    p=read(out/'protocol.json');ev=out/'model_evaluation';status=read(ev/'videocon/status.json')
    assert status['state']=='complete' and status['completed']==1328
    scenes=read(ev/'experiment.json')['scenes'];scores=read(ev/'videocon/scores.json');assert len(scenes)==664 and len(scores)==1328
    for path,digest in p['input_sha256'].items():assert sha(Path(path))==digest,path
    grouped={};raw={}
    for score in scores:
        s=scenes[score['scene']-1];key=(s['line_1based'],s['variant'])
        assert score['video_sha256']==s['video_sha256']
        r=grouped.setdefault(key,dict(line=s['line_1based'],variant=s['variant'],caption=s['caption'],video=s['video'],video_sha256=s['video_sha256'],generation_seconds=s['generation_seconds']))
        assert score['metric'] not in r
        r[score['metric']]=score['score'];r[score['metric']+'_fp32']=score['score_fp32']
        raw[(key,score['metric'])]=score
    lines=sorted({k[0] for k in grouped});assert len(lines)==332 and not(set(lines)&set(p['reserved_excluded']))
    matched_config_keys=['model_id','revision','dtype','scheduler','height','width','num_frames','num_inference_steps','guidance_scale','use_dynamic_cfg','fps','seeds']
    for i in lines:
        manifests=[read(Path(grouped[(i,m)]['video']).parent/'manifest.json') for m in ['cogvideox','videorepa']]
        assert all(m['status']=='complete' for m in manifests)
        assert manifests[0]['samples'][0]['prompt']==manifests[1]['samples'][0]['prompt']
        for k in matched_config_keys:assert manifests[0]['config'][k]==manifests[1]['config'][k],(i,k)
    for key in grouped:assert raw[(key,'pc')]['processed_video_sha256']==raw[(key,'sa')]['processed_video_sha256']
    def comparison(rows,method,ids):
        result={m:paired([rows[(i,'cogvideox')][m] for i in ids],[rows[(i,method)][m] for i in ids]) for m in ['pc','sa','pc_fp32','sa_fp32']}
        result['both_up']=sum(rows[(i,method)]['pc']>rows[(i,'cogvideox')]['pc'] and rows[(i,method)]['sa']>rows[(i,'cogvideox')]['sa'] for i in ids)
        result['pc_up_sa_down']=sum(rows[(i,method)]['pc']>rows[(i,'cogvideox')]['pc'] and rows[(i,method)]['sa']<rows[(i,'cogvideox')]['sa'] for i in ids)
        return result
    broad=comparison(grouped,'videorepa',lines)
    broad['mean_generation_minutes']={m:float(np.mean([grouped[(i,m)]['generation_seconds']/60 for i in lines])) for m in ['cogvideox','videorepa']}
    write_csv(out/'model_332_scores.csv',list(grouped.values()))
    joint={};parity=[];rep_energy=read(out/'videorepa_energy/summary.json');assert rep_energy['state']=='complete'
    prov=read(ev/'videocon/provenance.json');ids=[s['line_1based'] for s in p['joint_lines']]
    for i in ids:
        folder=Path(p['source_guidance'])/f'line_{i:04d}';summary=read(folder/'summary.json');assert summary['state']=='complete'
        oldprov=read(folder/'evaluation/videocon/provenance.json')
        for k in ['model','revision','checkpoint_sha256','dtype','input_frames','frame_indices','source_hashes']:
            assert prov[k]==oldprov[k],k
        old=read(folder/'evaluation/videocon/scores.json')
        for c in summary['conditions']:
            condition_scores={metric:next(s for s in old if s['video_sha256']==c['sha256'] and s['metric']==metric) for metric in ['pc','sa']}
            assert condition_scores['pc']['processed_video_sha256']==condition_scores['sa']['processed_video_sha256']
            for metric,s in condition_scores.items():assert s['score']==c[metric] and s['score_fp32']==c[metric+'_fp32']
            method='cogvideox' if c['variant']=='baseline' else c['variant']
            if method=='cogvideox':
                r=dict(grouped[(i,method)])
                for metric in ['pc','sa']:
                    previous=next(s for s in old if s['video_sha256']==c['sha256'] and s['metric']==metric)
                    current=raw[((i,method),metric)]
                    for k in ['video_sha256','processed_video_sha256','score','score_fp32','yes_logit','no_logit']:
                        assert previous[k]==current[k],(i,metric,k)
                parity.append(dict(line=i,exact_repeated_baseline=True))
            else:r=dict(line=i,variant=method,caption=summary['scene']['caption'],video=c['video'],video_sha256=c['sha256'])
            r.update({k:v for k,v in c.items() if k not in ['variant','sha256','video','line','delta_pc','delta_sa']})
            joint[(i,method)]=r
        r=dict(grouped[(i,'videorepa')]);energy=rep_energy['results'][str(i)];assert r['video_sha256']==energy['video_sha256']
        r['final_perturbation_energy']=energy['energy_density'];joint[(i,'videorepa')]=r
        review=read(out/f'line_{i:04d}/review_artifacts.json')
        for c in review['conditions']:
            r=joint[(i,c['method'])];assert r['video_sha256']==c['video_sha256']
            r['pixel_mae_vs_baseline']=c['pixel_mae_vs_baseline'];r['mean_frame_difference']=c['mean_frame_difference']
    methods=['cogvideox','videorepa','guide5','guide50'];summary8={}
    for method in methods:
        rs=[joint[(i,method)] for i in ids]
        result=dict(mean_pc=float(np.mean([r['pc'] for r in rs])),mean_sa=float(np.mean([r['sa'] for r in rs])),
                    mean_generation_minutes=float(np.mean([r['generation_seconds']/60 for r in rs])),
                    mean_energy=float(np.mean([r['final_perturbation_energy'] for r in rs])),
                    median_energy_ratio_to_baseline=float(np.median([joint[(i,method)]['final_perturbation_energy']/joint[(i,'cogvideox')]['final_perturbation_energy'] for i in ids])))
        if method!='cogvideox':result['paired']=comparison(joint,method,ids)
        if method.startswith('guide'):
            for k in ['accepted_updates','candidate_energy_seconds','candidate_evaluation_seconds','guidance_callback_seconds']:
                result['mean_'+k]=float(np.mean([r[k] for r in rs]))
            reductions=np.array([joint[(i,'cogvideox')]['final_perturbation_energy']-joint[(i,method)]['final_perturbation_energy'] for i in ids])
            gain=np.array([joint[(i,method)]['pc']-joint[(i,'cogvideox')]['pc'] for i in ids])
            result['energy_reduction_pc_gain_pearson']=float(np.corrcoef(reductions,gain)[0,1])
            result['energy_reduction_pc_gain_spearman']=float(spearmanr(reductions,gain).statistic)
            result['final_energy_lower_count']=int((reductions>0).sum())
        summary8[method]=result
    write_csv(out/'joint_8_scores.csv',[joint[(i,m)] for i in ids for m in methods])
    result=dict(state='complete',created_at_utc=stamp(),protocol_sha256=sha(out/'protocol.json'),source_sha256=sha(__file__),
                model_332=broad,joint_8=summary8,baseline_repeated_evaluation_parity=parity,
                limitations=['Single seed42 per prompt; development/descriptive analysis, not independent validation.',
                             '10 reserved validation prompts remain excluded; 2 user-excluded scenes not generated.',
                             'PC is caption-free model judgment, SA is semantic alignment; neither is human physics ground truth.',
                             'Energy is finite perturbation sensitivity, not JEPA-SCORE or an established physical energy.',
                             'Guidance only applied to CogVideoX; VideoREPA is a separate official adapted checkpoint.',
                             'Guidance50 includes a terminal latent refinement; guidance5 only uses intermediate estimates.',
                             'Schedule changes early-step exposure and cumulative correction budget as well as frequency; not a matched-budget ablation.',
                             'Runtime is recorded historical wall time, not a controlled hardware benchmark.'])
    save(out/'analysis.json',result)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    colors=['#64748b','#2563eb','#eab308','#dc2626'];labels=['CogVideoX','VideoREPA','Guide 5','Guide 50']
    for j,metric in enumerate(['pc','sa']):
        x=[grouped[(i,'cogvideox')][metric] for i in lines];y=[grouped[(i,'videorepa')][metric] for i in lines]
        axes[j].scatter(x,y,s=10,alpha=.45);axes[j].plot([0,1],[0,1],color='gray',linestyle='--');axes[j].set(xlabel=f'CogVideoX {metric.upper()}',ylabel=f'VideoREPA {metric.upper()}',title=f'332 matched prompts: {metric.upper()}',xlim=(0,1),ylim=(0,1))
    x=np.arange(4);axes[2].bar(x-.18,[summary8[m]['mean_pc'] for m in methods],.35,label='PC');axes[2].bar(x+.18,[summary8[m]['mean_sa'] for m in methods],.35,label='SA');axes[2].set_xticks(x,labels,rotation=20);axes[2].set(title='8 matched guidance prompts',ylim=(0,1));axes[2].legend()
    fig.tight_layout();fig.savefig(out/'comparison_summary.png',dpi=180);fig.savefig(out/'comparison_summary.pdf');plt.close(fig)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    main(parser.parse_args().output.resolve())
