"""Evaluate only the two prospectively fixed objectives on new 5B prompts."""
import argparse
import csv
import json
import shutil
import subprocess
from pathlib import Path
import numpy as np
from study_pooled_variants import ROOT,sha,write_json,sample_records,method_values,correlation,familywise_p


def analyze(batch):
    exp,records=sample_records(batch)
    assert exp['selection_sha256']==sha(ROOT/'runs/5b-pooled-variants-20261125/transfer_selection.json')
    assert json.loads((batch/'energy/development/status.json').read_text())['state']=='complete'
    assert json.loads((batch/'videocon/status.json').read_text())['state']=='complete'
    methods=exp['analysis_protocol']['methods']
    assert methods==['spacetime_smooth_over_static/raw','white/raw']
    scores=json.loads((batch/'videocon/scores.json').read_text())
    rows=[];per_video=[]
    for record in records:
        i=record['scene']
        d=json.loads((batch/'energy/development'/f'scene_{i:02d}_original.json').read_text())
        assert d['video_sha256']==record['video_sha256']
        values=method_values(d['measurements'],exp['analysis_protocol']['probes'])
        per_video.append(values)
        pc,=[r for r in scores if r['metric']=='pc' and r['video_sha256']==record['video_sha256']]
        sa,=[r for r in scores if r['metric']=='sa' and r['video_sha256']==record['video_sha256']]
        rows.append(dict(**record,pc=pc['score'],sa=sa['score'],
            candidate_energy=float(np.mean(values[methods[0]])),candidate_seed_std=float(np.std(values[methods[0]],ddof=1)),
            raw_energy=float(np.mean(values[methods[1]])),raw_seed_std=float(np.std(values[methods[1]],ddof=1))))
    results=[];matrix=[]
    for method in methods:
        means=[float(np.mean(v[method])) for v in per_video];matrix.append(means)
        results.append(dict(method=method,means=means,**correlation(means,[r['pc'] for r in rows]),
            repeat_means=[v[method] for v in per_video]))
    pc_values=[r['pc'] for r in rows]
    corrected=familywise_p(matrix,pc_values) if np.ptp(pc_values)>0 else [None]*len(results)
    for r,p in zip(results,corrected):r['two_method_familywise_p']=p
    summary=dict(state='complete',date='2026-11-25',n_videos=3,
        generator='Original CogVideoX-5B DPM, seed42, 50 steps, 49 frames, 720x480',
        source_lines=[r['source_line'] for r in rows],methods=results,rows=rows,
        selection_sha256=exp['selection_sha256'],experiment_sha256=sha(batch/'experiment.json'),
        limitations=exp['validation_caveats']+[
            'With n=3, the smallest exact two-sided rank-test p is 1/3; sample rho=1 is not population evidence.',
            'The n=3 bootstrap interval can collapse to [1,1] for perfect sample ordering and must not be treated as precise uncertainty.'],no_guidance_applied=True,
        hypothesis='Higher pooled temporal/static sensitivity ratio should associate with lower VideoCon PC.',
        inclusion_policy=exp['inclusion_policy'])
    review=json.loads((batch/'visual_review.json').read_text())
    assert len(review['scenes'])==len(records)
    for item,record in zip(review['scenes'],records):
        assert item['scene']==record['scene'] and item['video_sha256']==record['video_sha256']
    summary['visual_review']=review
    summary['runtime_context']=json.loads((batch/'performance_context.json').read_text())
    out=batch/'analysis';out.mkdir(exist_ok=True)
    write_json(out/'summary.json',summary)
    with (out/'scores.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4.5),layout='constrained')
    for ax,key,std,result in zip(axes,['candidate_energy','raw_energy'],['candidate_seed_std','raw_seed_std'],results):
        for row in rows:
            ax.errorbar(row[key],row['pc'],xerr=row[std],fmt='o',capsize=3)
            ax.annotate(str(row['source_line']),(row[key],row['pc']),xytext=(4,5),textcoords='offset points')
        rho_label='undefined' if result['spearman'] is None else f"{result['spearman']:.3f}"
        ax.set(xscale='log',xlabel=key,ylabel='VideoCon PC',ylim=(-.03,1.03),
            title=f"{result['method']}\nrho={rho_label}, n=3")
    fig.savefig(out/'validation.png',dpi=180);plt.close(fig)
    ffmpeg=shutil.which('ffmpeg')
    if ffmpeg is None:raise FileNotFoundError('System ffmpeg required')
    cmd=[ffmpeg,'-hide_banner','-loglevel','error','-y','-filter_complex_threads','1']
    for row in rows:cmd+=['-i',row['video']]
    filters=[]
    for i,row in enumerate(rows):
        label=f"Line {row['source_line']}  PC {row['pc']:.3f}  Ratio {row['candidate_energy']:.2f}"
        filters.append(f"[{i}:v]scale=480:320,drawbox=x=0:y=0:w=iw:h=30:color=black@0.85:t=fill,drawtext=text='{label}':fontcolor=white:fontsize=16:x=8:y=7[v{i}]")
    filters.append('[v0][v1][v2]hstack=inputs=3[grid]')
    cmd+=['-filter_complex',';'.join(filters),'-map','[grid]','-an','-c:v','libx264','-threads','2','-crf','18','-pix_fmt','yuv420p',str(out/'three_scene_overview.mp4')]
    subprocess.run(cmd,check=True)
    def portable(x):
        if isinstance(x,str):return x.replace(str(ROOT)+'/', '')
        if isinstance(x,list):return [portable(v) for v in x]
        if isinstance(x,dict):return {k:portable(v) for k,v in x.items()}
        return x
    write_json(ROOT/'inference/experiment_records/20261125_candidate_validation.json',portable(summary))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--batch',type=Path,required=True)
    analyze(p.parse_args().batch.resolve())
