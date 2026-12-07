"""Matched332 prompt evaluation; no metric-based generation or parameter tuning."""
import argparse
from pathlib import Path
import sys
import numpy as np
from scipy.stats import spearmanr
from analyze_joint_model_guidance import paired,write_csv
from run_threeway_videophy import read,save,sha,stamp


def main(out):
    p=read(out/'protocol.json');source=Path(p['source_guidance']);prior=Path(p['prior_models']);ev=out/'evaluation'
    assert read(ev/'videocon/status.json')['state']=='complete'
    for f,digest in p['input_hashes'].items():assert sha(Path(f))==digest,f
    provenance=read(ev/'videocon/provenance.json');oldprov=read(prior/'model_evaluation/videocon/provenance.json')
    for key in ['model','revision','checkpoint_sha256','dtype','input_frames','frame_indices','source_hashes','versions','pc_caption_conditioning','sa_caption']:
        assert provenance[key]==oldprov[key],key
    raw={};rows={};controls=[]
    for folder in [prior/'model_evaluation',ev]:
        scenes=read(folder/'experiment.json')['scenes'];scores=read(folder/'videocon/scores.json');assert len(scores)==2*len(scenes)
        for v in scores:
            scene=scenes[v['scene']-1];line=scene['line_1based'];method=scene['variant'];key=(line,method)
            assert v['video_sha256']==scene['video_sha256']
            r=rows.setdefault(key,dict(line=line,method=method,video=scene['video'],video_sha256=scene['video_sha256']))
            assert v['metric'] not in r
            r[v['metric']]=v['score'];r[v['metric']+'_fp32']=v['score_fp32'];raw[(line,method,v['metric'])]=v
        for scene in scenes:
            line=scene['line_1based'];method=scene['variant']
            assert raw[(line,method,'pc')]['processed_video_sha256']==raw[(line,method,'sa')]['processed_video_sha256']
    for line in [32,111]:
        for metric in ['pc','sa']:
            a=raw[(line,'baseline_control',metric)];b=raw[(line,'cogvideox',metric)]
            for k in ['video_sha256','processed_video_sha256','score','score_fp32','yes_logit','no_logit']:assert a[k]==b[k],(line,metric,k)
        controls.append(dict(line=line,baseline_repeated_exact=True))
    ids=[s['line_1based'] for s in p['scenes']];assert len(ids)==332
    energy=read(out/'baseline_energy/summary.json');assert energy['state']=='complete'
    accepted=[];energy_parity=[];pilot=[32,12,26,59,111,133,171,257]
    for line in ids:
        for method in ['cogvideox','videorepa','guide5']:
            r=rows[(line,method)];manifest=read(Path(r['video']).parent/'manifest.json');sample=manifest['samples'][0]
            assert sha(Path(r['video']))==r['video_sha256']==sample['sha256']
            r['generation_seconds']=sample['generation_seconds']
        folder=source/f'line_{line:04d}';r=rows[(line,'guide5')]
        e=read(folder/'terminal_energy/summary.json')['guide5'];b=energy['results'][str(line)]
        assert e['video_sha256']==r['video_sha256'] and b['video_sha256']==rows[(line,'cogvideox')]['video_sha256']
        for v in [e,b]:assert (v['epsilon'],v['probe_count'],v['probe_seed'])==(.01,4,20261127)
        rows[(line,'cogvideox')]['energy']=b['energy_density'];r['energy']=e['energy_density']
        import json
        traces=[json.loads(v) for v in (folder/'guide5/guidance_prompt_000_seed_42.jsonl').read_text().splitlines()]
        updates=[v for v in traces if v['kind']=='update'];checks=[v for v in traces if v['kind']=='next_prediction_verification']
        assert [v['step_index'] for v in updates]==[25,30,35,40,45]
        assert len(checks)==5 and all(v['exact_clean_prediction_match'] for v in checks)
        r['accepted_updates']=sum(v['status']=='applied' for v in updates);accepted.append(r['accepted_updates'])
        r['energy_seconds']=sum(c['energy_seconds'] for u in updates for c in [u['nominal'],*u['attempts']])
        r['callback_seconds']=sum(v['seconds'] for v in updates)
        r['delta_pc']=r['pc']-rows[(line,'cogvideox')]['pc'];r['delta_sa']=r['sa']-rows[(line,'cogvideox')]['sa']
        r['energy_reduction']=b['energy_density']-e['energy_density'];r['relative_energy_reduction']=r['energy_reduction']/b['energy_density']
        if line in pilot:
            oldfolder=Path(p['source_guidance']).parent/'5b-perturbation-frequency-after-dataset-20261127'/f'line_{line:04d}'
            old=read(oldfolder/'evaluation/videocon/scores.json')
            for metric in ['pc','sa']:
                a=raw[(line,'guide5',metric)];v=next(v for v in old if v['video_sha256']==r['video_sha256'] and v['metric']==metric)
                for k in ['processed_video_sha256','score','score_fp32','yes_logit','no_logit']:assert a[k]==v[k],(line,k)
            old_e=read(oldfolder/'terminal_energy/summary.json')['baseline']
            assert b['input_sha256']==old_e['input_sha256']
            energy_parity.append(dict(line=line,input_exact=True,relative_error=abs(b['energy_density']/old_e['energy_density']-1)))
    control=energy['results']['guided_control32'];original=read(source/'line_0032/terminal_energy/summary.json')['guide5']
    assert control['input_sha256']==original['input_sha256'];control_error=abs(control['energy_density']/original['energy_density']-1)
    assert max([v['relative_error'] for v in energy_parity]+[control_error])<1e-4,'Cross-GPU scoring changed materially'
    means={m:{k:float(np.mean([rows[(i,m)][k] for i in ids])) for k in ['pc','sa','generation_seconds']} for m in ['cogvideox','videorepa','guide5']}
    def compare(method,base,lines):
        res={k:paired([rows[(i,base)][k] for i in lines],[rows[(i,method)][k] for i in lines]) for k in ['pc','sa','pc_fp32','sa_fp32']}
        res['both_up']=sum(rows[(i,method)]['pc']>rows[(i,base)]['pc'] and rows[(i,method)]['sa']>rows[(i,base)]['sa'] for i in lines)
        res['pc_up_sa_down']=sum(rows[(i,method)]['pc']>rows[(i,base)]['pc'] and rows[(i,method)]['sa']<rows[(i,base)]['sa'] for i in lines)
        return res
    guided=[rows[(i,'guide5')] for i in ids];correlations={}
    for x in ['energy_reduction','relative_energy_reduction']:
        a=np.array([v[x] for v in guided]);b=np.array([v['delta_pc'] for v in guided])
        correlations[x]=dict(pearson=float(np.corrcoef(a,b)[0,1]),spearman=float(spearmanr(a,b).statistic))
    lower=[v for v in guided if v['energy_reduction']>0]
    result=dict(state='complete',created_at_utc=stamp(),n=332,means=means,
        guide5_vs_cogvideox=compare('guide5','cogvideox',ids),guide5_vs_videorepa=compare('guide5','videorepa',ids),
        videorepa_vs_cogvideox=compare('videorepa','cogvideox',ids),new324_only=compare('guide5','cogvideox',[i for i in ids if i not in pilot]),
        energy=dict(lower_final_energy=len(lower),higher_final_energy=sum(v['energy_reduction']<0 for v in guided),
            baseline_mean=float(np.mean([rows[(i,'cogvideox')]['energy'] for i in ids])),guided_mean=float(np.mean([v['energy'] for v in guided])),
            correlations_with_pc_gain=correlations,pc_up_when_energy_lower=sum(v['delta_pc']>0 for v in lower),
            mean_delta_pc_when_energy_lower=float(np.mean([v['delta_pc'] for v in lower]))),
        acceptance=dict(mean=float(np.mean(accepted)),histogram={str(i):accepted.count(i) for i in range(6)}),
        cost=dict(mean_energy_seconds=float(np.mean([v['energy_seconds'] for v in guided])),mean_callback_seconds=float(np.mean([v['callback_seconds'] for v in guided]))),
        checks=dict(baseline_repeated=controls,reused8_guided_scores_exact=True,baseline_energy_cross_gpu=energy_parity,guided_energy_control_relative_error=control_error),
        limitations=['Single seed42, descriptive development evaluation; reserved10 excluded.','PC and SA are model scores, not human physical ground truth.','PC is caption-free; joint SA/action preservation required.','Energy is finite pooled encoder sensitivity, not JEPA-SCORE or verified physical likelihood.','32-frame evaluator can miss short events.','VideoREPA and CogVideoX scores reused with matching hashes/provenance and repeated controls.','Guidance energy descent at intermediate estimates need not lower final MP4 energy.'])
    write_csv(out/'scores_332_threeway.csv',[rows[(i,m)] for i in ids for m in ['cogvideox','videorepa','guide5']]);save(out/'analysis.json',result)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,3,figsize=(14,4))
    for j,k in enumerate(['pc','sa']):
        ax[j].scatter([rows[(i,'cogvideox')][k] for i in ids],[rows[(i,'guide5')][k] for i in ids],s=12,alpha=.5);ax[j].plot([0,1],[0,1],'--',color='gray');ax[j].set(xlabel='CogVideoX '+k.upper(),ylabel='Guidance5 '+k.upper(),title='332 matched prompts',xlim=(0,1),ylim=(0,1))
    ax[2].scatter([v['energy_reduction'] for v in guided],[v['delta_pc'] for v in guided],s=12,alpha=.5);ax[2].axhline(0,color='gray',lw=.7);ax[2].axvline(0,color='gray',lw=.7);ax[2].set(xlabel='Final energy reduction (baseline - guided)',ylabel='PC gain',title='Paired energy / PC relationship')
    fig.tight_layout();fig.savefig(out/'summary.png',dpi=180);fig.savefig(out/'summary.pdf');plt.close(fig)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);main(parser.parse_args().output.resolve())
