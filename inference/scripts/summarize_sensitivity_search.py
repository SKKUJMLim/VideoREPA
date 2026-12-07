"""Freeze development choices and report separate-prompt transfer without retuning."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

from study_pooled_variants import ROOT,write_json,sha,familywise_p,method_values,correlation
from study_motion_directions import values as motion_values


def select(random_out,motion_out,transfer):
    if (random_out/'transfer_selection.json').exists():raise FileExistsError('Selection already frozen')
    if (transfer/'videocon').exists():raise RuntimeError('Transfer PC must not exist before freezing choices')
    a=json.loads((random_out/'summary.json').read_text())
    b=json.loads((motion_out/'summary.json').read_text())
    assert a['pc']==b['pc']
    rows=[dict(r,group=group) for group,s in [('random',a),('motion',b)] for r in s['methods']]
    assert len(rows)==42
    corrected=familywise_p([r['means'] for r in rows],a['pc'])
    for row,pvalue in zip(rows,corrected):row['joint_familywise_two_sided_p']=pvalue
    rows.sort(key=lambda r:(r['spearman'],r['group'],r['method']))
    selected=[dict(group=r['group'],method=r['method'],development_spearman=r['spearman'],
        joint_familywise_two_sided_p=r['joint_familywise_two_sided_p'],
        standalone_motion_collapse=r.get('standalone_motion_collapse',False)) for r in rows[:2]]
    if not any(r['group']=='random' and r['method']=='white/raw' for r in selected):
        selected.append(dict(group='random',method='white/raw',role='prespecified_baseline'))
    selection=dict(selected=selected,selection_rule=json.loads((random_out/'joint_protocol.json').read_text())['transfer_selection'],
        n_development_videos=6,total_compared_methods=42,all_methods=rows,
        joint_protocol_sha256=sha(random_out/'joint_protocol.json'),
        summary_hashes={str(p):sha(p) for p in [random_out/'summary.json',motion_out/'summary.json']})
    write_json(random_out/'transfer_selection.json',selection)
    experiment=json.loads((transfer/'experiment.json').read_text())
    experiment.update(frozen_method_selection=selected,selection_sha256=sha(random_out/'transfer_selection.json'))
    write_json(transfer/'experiment.json',experiment)
    print(json.dumps(selected,indent=2))


def finalize(random_out,motion_out,transfer):
    selection=json.loads((random_out/'transfer_selection.json').read_text())
    exp=json.loads((transfer/'experiment.json').read_text())
    assert exp['selection_sha256']==sha(random_out/'transfer_selection.json')
    assert json.loads((transfer/'videocon/status.json').read_text())['state']=='complete'
    assert json.loads((transfer/'random/development/status.json').read_text())['state']=='complete'
    assert json.loads((transfer/'motion/status.json').read_text())['state']=='complete'
    pc_rows=json.loads((transfer/'videocon/scores.json').read_text())
    scenes=[]; random_values=[]; directional_values=[]
    for i,scene in enumerate(exp['scenes'],1):
        manifest=json.loads((transfer/f'scene_{i:02d}/baseline/manifest.json').read_text())
        digest=manifest['samples'][0]['sha256']
        pc,=[r for r in pc_rows if r['scene']==i and r['metric']=='pc' and r['video_sha256']==digest]
        sa,=[r for r in pc_rows if r['scene']==i and r['metric']=='sa' and r['video_sha256']==digest]
        random_data=json.loads((transfer/'random/development'/f'scene_{i:02d}_original.json').read_text())
        motion_data=json.loads((transfer/'motion'/f'scene_{i:02d}_original.json').read_text())
        assert random_data['video_sha256']==motion_data['video_sha256']==digest
        random_values.append(method_values(random_data['measurements'],8))
        directional_values.append(motion_values(motion_data['measurements']))
        scenes.append(dict(scene=i,id=scene['id'],pc=pc['score'],sa=sa['score'],video_sha256=digest))
    report=[]
    for selected in selection['selected']:
        if selected['group']=='random':
            energies=[float(np.mean(v[selected['method']])) for v in random_values]
        else:energies=[v[selected['method']] for v in directional_values]
        report.append(dict(**selected,transfer_energies=energies,
            transfer_statistics=correlation(energies,[s['pc'] for s in scenes])))
    # Lossless freeze videos contain exactly the original first RGB frame, so
    # their 16-frame encoder inputs match the in-memory freeze controls above.
    freeze_batch=ROOT/'runs/5b-pc-freeze-check-20261125'
    assert json.loads((freeze_batch/'videocon/status.json').read_text())['state']=='complete'
    frozen_scores=json.loads((freeze_batch/'videocon/scores.json').read_text())
    original_batch=Path(json.loads((random_out/'protocol.json').read_text())['batch'])
    original_scenes=json.loads((original_batch/'experiment.json').read_text())['scenes']
    original_scores=json.loads((original_batch/'videocon/scores.json').read_text())
    control_ratios=json.loads((random_out/'control_ratios.json').read_text())
    freeze_rows=[]
    for i in range(1,7):
        manifest=json.loads((freeze_batch/f'scene_{i:02d}/baseline/manifest.json').read_text())
        pair={}
        for metric in ['pc','sa']:
            before,=[r for r in original_scores if r['scene']==i and r['metric']==metric]
            after,=[r for r in frozen_scores if r['scene']==i and r['metric']==metric]
            assert before['video_sha256']==manifest['source_video_sha256']
            assert after['video_sha256']==manifest['samples'][0]['sha256']
            pair.update({metric+'_original':before['score'],metric+'_frozen':after['score'],metric+'_delta':after['score']-before['score']})
        energy_ratios={}
        for method in ['white/raw','spacetime_smooth_over_static/raw']:
            row,=[r for r in control_ratios if r['scene']==i and r['variant']=='freeze_first' and r['method']==method]
            energy_ratios[method]=row['mean_energy_ratio']
        freeze_rows.append(dict(scene=i,caption=original_scenes[i-1]['caption'],**pair,raw_white_energy_ratio=energy_ratios['white/raw'],
            candidate_energy_ratio=energy_ratios['spacetime_smooth_over_static/raw']))
    random_summary=json.loads((random_out/'summary.json').read_text())
    assert random_summary['state']=='complete'
    directional_summary=json.loads((motion_out/'summary.json').read_text())
    combined=dict(state='complete',date='2026-11-25',physical_gpu=0,
        development=dict(n_videos=6,methods=selection['all_methods'],
            random_probe_candidates=random_summary['candidates'],
            control_summary=random_summary['control_summary'],
            motion_direction_freeze_results=[dict(method=r['method'],freeze_ratios=r['freeze_ratios'],
                standalone_motion_collapse=r['standalone_motion_collapse']) for r in directional_summary['methods']]),
        transfer=dict(n_videos=3,scenes=scenes,methods=report,limitations=exp['caveats']),
        freeze_evaluator_check=dict(rows=freeze_rows,
            pc_increased_count=sum(r['pc_delta']>0 for r in freeze_rows),
            sa_decreased_count=sum(r['sa_delta']<0 for r in freeze_rows),
            raw_energy_decreased_count=sum(r['raw_white_energy_ratio']<1 for r in freeze_rows),
            candidate_energy_decreased_count=sum(r['candidate_energy_ratio']<1 for r in freeze_rows),
            candidate_shortcut_scenes=[r['scene'] for r in freeze_rows if r['candidate_energy_ratio']<1],
            meaning='Frozen scenes can be physically consistent while failing the requested action; PC alone is not a motion or semantic-quality objective.'),
        costs=dict(random_development=json.loads((random_out/'development/status.json').read_text()),
            random_controls=json.loads((random_out/'controls/status.json').read_text()),
            motion_development=json.loads((motion_out/'status.json').read_text()),
            random_transfer=json.loads((transfer/'random/development/status.json').read_text()),
            motion_transfer=json.loads((transfer/'motion/status.json').read_text()),
            videocon=json.loads((transfer/'videocon/status.json').read_text()),
            freeze_videocon=json.loads((freeze_batch/'videocon/status.json').read_text())),
        limitations=['42 exploratory objectives evaluated on six development clips; multiplicity corrected over declared family.',
            'Transfer prompts previously reviewed visually, include two similar dives; supplementary check, not benchmark validation.',
            'PC is automatic evaluator output. Neither cross-video correlation nor transformation response proves better generated physics.',
            'Raw and relative sensitivity ratios are algebraically equivalent because pooled feature scale cancels. The selected two labels are one candidate, not independent confirmations.',
            'No generation or latent guidance update in these diagnostic studies.'],
        sources=dict(random_protocol=sha(random_out/'protocol.json'),motion_protocol=sha(motion_out/'protocol.json'),
            selection=sha(random_out/'transfer_selection.json'),runner=sha(__file__)))
    for filename,key in [('normalization_diagnostic.json','normalization_diagnostic'),
                         ('estimator_control_comparison.json','historical_fd_vs_jvp_controls'),
                         ('rank_redundancy.json','rank_redundancy'),
                         ('covariate_diagnostic.json','posthoc_covariate_diagnostic')]:
        path=random_out/filename
        if path.exists():combined[key]=json.loads(path.read_text())
    write_json(random_out/'combined_summary.json',combined)
    with (random_out/'freeze_pc_sa.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(freeze_rows[0]));writer.writeheader();writer.writerows(freeze_rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(14,13),gridspec_kw={'width_ratios':[2,1]},layout='constrained')
    rows=selection['all_methods']
    axes[0].barh([r['group']+'/'+r['method'] for r in rows],[r['spearman'] for r in rows],
        color=['#d17c35' if r['spearman']<0 else '#3e7cac' for r in rows])
    axes[0].invert_yaxis();axes[0].axvline(0,color='gray',linewidth=1)
    axes[0].tick_params(axis='y',labelsize=8)
    axes[0].set(xlim=(-1,1),xlabel='Development Spearman rho with PC (n=6)',title='42 fixed candidate objectives')
    for i,r in enumerate(report):
        dev=next(s for s in rows if s['group']==r['group'] and s['method']==r['method'])['spearman']
        axes[1].plot([0,1],[dev,r['transfer_statistics']['spearman']],'o-',label=r['method'])
    axes[1].axhline(0,color='gray',linestyle='--');axes[1].set(xticks=[0,1],xticklabels=['Development\n6 clips','Transfer\n3 clips'],
        ylim=(-1.05,1.05),ylabel='Spearman rho',title='Choices frozen before transfer PC')
    axes[1].legend(loc='upper center',bbox_to_anchor=(.5,-.04),fontsize=8)
    fig.savefig(random_out/'combined_comparison.png',dpi=160);plt.close(fig)
    def portable(x):
        if isinstance(x,str):return x.replace(str(ROOT)+'/', '')
        if isinstance(x,list):return [portable(v) for v in x]
        if isinstance(x,dict):return {k:portable(v) for k,v in x.items()}
        return x
    write_json(ROOT/'inference/experiment_records/20261125_sensitivity_variants.json',portable(combined))
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['select','finalize'])
    p.add_argument('--random-output',type=Path,default=ROOT/'runs/5b-pooled-variants-20261125')
    p.add_argument('--motion-output',type=Path,default=ROOT/'runs/5b-motion-directions-20261125')
    p.add_argument('--transfer',type=Path,default=ROOT/'runs/5b-pooled-variants-transfer-20261125')
    args=p.parse_args();globals()[args.stage](args.random_output.resolve(),args.motion_output.resolve(),args.transfer.resolve())
