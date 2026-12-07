"""Plot one completed matched strength scene; no incomplete or held-out inputs."""
import argparse
from pathlib import Path
import hashlib
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from run_threeway_videophy import read,save,sha,stamp
from analyze_jepa_comparisons import RESERVED


def main(scene_dir,out):
    summary=read(scene_dir/'summary.json');line=summary['scene']['line_1based']
    if line in RESERVED: raise ValueError('Reserved validation cannot enter development plots')
    if summary['state']!='complete':raise ValueError('Incomplete scene')
    rows=summary['conditions'];expected=['baseline','alpha_005','alpha_010','alpha_020']
    if [r['variant'] for r in rows]!=expected:raise ValueError('Expected matched four-condition pilot')
    for r in rows:
        m=read(scene_dir/r['variant']/'manifest.json');s=m['samples'][0]
        if m['status']!='complete' or s['seed']!=42 or s['prompt']!=summary['scene']['prompt'] or sha(r['video'])!=r['sha256']:
            raise ValueError('Video/protocol mismatch')
    labels=['Baseline','Guidance 0.5%','Guidance 1%','Guidance 2%']
    colors=['#666666','#0072B2','#009E73','#D55E00']
    fig,axes=plt.subplots(1,4,figsize=(13,4.1),sharey=True)
    specs=[('pc','VideoCon PC',1),('sa','VideoCon SA',1),('final_energy','Final exported-video energy',1),('generation_seconds','Generation time (minutes)',1/60)]
    y=np.arange(4)
    for ax,(key,title,scale) in zip(axes,specs):
        values=np.array([r[key]*scale for r in rows]);ax.scatter(values,y,c=colors,s=65,zorder=3)
        ax.axvline(values[0],color='#888888',linestyle='--',linewidth=1)
        ax.set_title(title,fontsize=10);ax.grid(axis='x',alpha=.2)
        ax.set_yticks(y,labels);ax.set_ylim(3.6,-.6)
        span=max(float(np.ptp(values)),.01);ax.set_xlim(values.min()-.2*span,values.max()+.7*span)
        for v,j in zip(values,y):ax.annotate(f'{v:.4f}' if key in ('pc','sa') else f'{v:.2f}',(v,j),xytext=(8,0),textcoords='offset points',va='center',fontsize=9)
        ax.spines[['top','right']].set_visible(False)
        ax.tick_params(axis='x',labelsize=8)
    fig.suptitle(f'Matched CogVideoX-5B strength pilot — detailed line {line}, seed42 (one development prompt)',fontsize=12)
    fig.text(.015,.06,'BF16 · DPM50 · Dynamic CFG6 · steps25/30/35/40/45 · 49frames · 720×480\nPC/SA are model scores, not physical ground truth. Axis ranges differ. Time excludes model loading and final scoring. No strength selected.',fontsize=8)
    fig.subplots_adjust(left=.12,right=.985,top=.81,bottom=.25,wspace=.3)
    out.mkdir(parents=True,exist_ok=False)
    for ext in ['png','pdf','svg']:fig.savefig(out/f'comparison.{ext}',dpi=180)
    plt.close(fig)
    save(out/'provenance.json',dict(created_at_utc=stamp(),scene_line=line,unique_prompts=1,
        summary_sha256=sha(scene_dir/'summary.json'),source_sha256=sha(__file__),
        inputs=[dict(variant=r['variant'],video_sha256=r['sha256']) for r in rows],
        limits='Descriptive one-prompt plot. No extra independent samples from strengths or cross-GPU repetition; no PC-based candidate selection or final-energy-to-physics equivalence.'))
    print(out/'comparison.png')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--scene-dir',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();main(a.scene_dir.resolve(),a.output.resolve())
