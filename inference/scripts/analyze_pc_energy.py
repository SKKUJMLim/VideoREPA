"""Measure frozen pooled energy and correlate it with VideoCon-Physics PC.

Generation and PC evaluation are separate processes/environments. Analysis uses
one observation per video; input-probe repeats are never extra data points.
"""
import argparse
import csv
import fcntl
import itertools
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'inference'))
from physics_guidance import VJEPA2Tokens
from reference.cogvideo_guidance import PhysicsGuidanceConfig, VJEPAPhysicsGuidance
from screen_sensitivity import sha, write_json


def sample_records(batch):
    exp = json.loads((batch/'experiment.json').read_text())
    result = []
    for i, scene in enumerate(exp['scenes'], 1):
        folder = batch/f'scene_{i:02d}'/'baseline'
        m = json.loads((folder/'manifest.json').read_text())
        assert m['status'] == 'complete' and len(m['samples']) == 1
        sample = m['samples'][0]
        video = folder/sample['file']
        assert sample['prompt'] == scene['prompt'] and sha(video) == sample['sha256']
        result.append(dict(scene=i, caption=scene['caption'], source_line=scene['line_1based'],
                           video=str(video), video_sha256=sample['sha256']))
    return exp, result


def measure(batch):
    import imageio.v3 as iio
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '0':
        raise RuntimeError('Set CUDA_VISIBLE_DEVICES=0')
    exp, records = sample_records(batch)
    protocol = exp['analysis_protocol']
    out = batch/'energy'
    out.mkdir(exist_ok=False)
    config = json.loads((ROOT/'inference/configs/checked_rollout_pooled.json').read_text())
    status = dict(state='waiting_for_gpu0', completed=0, total=len(records))
    write_json(out/'status.json', status)
    with open(ROOT.parent/'.gpu0-research.lock','a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        started = time.perf_counter()
        try:
            torch.set_num_threads(4)
            torch.cuda.set_device(0)
            torch.cuda.set_per_process_memory_fraction(.30)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            if torch.cuda.mem_get_info()[0] < 8*1024**3:
                raise RuntimeError('Need at least 8 GiB free on GPU0')
            encoder = VJEPA2Tokens(ROOT, config, torch.device('cuda:0'))
            encoder.encoder.use_activation_checkpointing = False
            assert not any(p.requires_grad for p in encoder.parameters())
            reference = SimpleNamespace(config=PhysicsGuidanceConfig(num_frames=16),
                crop_size=(256,256), device=torch.device('cuda:0'), dtype=torch.float32,
                image_mean=encoder.mean.permute(0,2,1,3,4), image_std=encoder.std.permute(0,2,1,3,4))
            write_json(out/'provenance.json', dict(encoder=encoder.provenance,
                config=config, aggregation='pooled', input_frames=16,
                frame_indices=torch.linspace(0,48,16).round().long().tolist(),
                preprocessing='Native rollout full-frame antialiased bilinear resize 256x256 + ImageNet normalization',
                estimator='One-sided finite difference with RMS-normalized Gaussian probes; mean token response before square',
                input_units='standardized RGB; no perturbation clamp',
                runner_sha256=sha(__file__),encoder_code_sha256=sha(ROOT/'inference/physics_guidance.py'),
                reference_code_sha256=sha(ROOT/'inference/reference/cogvideo_guidance.py'),
                experiment_sha256=sha(batch/'experiment.json')))
            with torch.inference_mode():
                for record in records:
                    status.update(state='running', active_scene=record['scene'])
                    write_json(out/'status.json',status)
                    frames = iio.imread(record['video'],plugin='FFMPEG')
                    assert frames.shape == (49,480,720,3)
                    decoded = torch.from_numpy(frames.copy()).permute(3,0,1,2)[None].float()/127.5-1
                    video = VJEPAPhysicsGuidance._preprocess(reference,decoded).permute(0,2,1,3,4).contiguous()
                    del decoded,frames
                    # Descriptive quality/motion covariates, not physical correctness.
                    motion = float((video[:,:,1:]-video[:,:,:-1]).abs().mean())
                    spatial = float((video[:,:,:,:,1:]-video[:,:,:,:,:-1]).abs().mean())
                    if record['scene'] == 1:
                        encoder(video); torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    base = encoder(video).float()
                    measurements=[]
                    for seed in protocol['primary_energy']['repeat_seeds']:
                        generator=torch.Generator(device='cuda:0').manual_seed(seed)
                        for k in range(max(protocol['sensitivity_probe_counts'])):
                            probe=torch.randn(video.shape,device=video.device,generator=generator)
                            probe/=probe.square().mean().sqrt()
                            for eps in protocol['sensitivity_epsilons']:
                                response=(encoder(video+eps*probe).float()-base)/eps
                                energy=float(response.mean((1,2)).square().mean())
                                if not np.isfinite(energy): raise FloatingPointError('Nonfinite energy')
                                measurements.append(dict(seed=seed,probe=k,epsilon=eps,energy=energy))
                    torch.cuda.synchronize()
                    result=dict(**record,measurements=measurements,seconds=time.perf_counter()-t0,
                                mean_abs_temporal_difference=motion,mean_abs_horizontal_difference=spatial)
                    write_json(out/f"scene_{record['scene']:02d}.json",result)
                    status['completed']+=1
                    print(json.dumps({k:v for k,v in result.items() if k!='measurements'}),flush=True)
            status.update(state='complete',seconds=time.perf_counter()-started,
                          peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3)
        except BaseException as exc:
            status.update(state='failed',error=repr(exc)); raise
        finally:
            write_json(out/'status.json',status)


def correlation(x,y):
    from scipy.stats import rankdata
    x,y=np.asarray(x,dtype=float),np.asarray(y,dtype=float)
    if len(x) != len(y) or not 3 <= len(x) <= 8:
        raise ValueError('Exact exploratory analysis supports 3-8 paired videos')
    if not (np.isfinite(x).all() and np.isfinite(y).all() and (x>0).all()):
        raise ValueError('Requires positive finite energy and finite PC')
    def corr(a,b):
        if np.ptp(a)==0 or np.ptp(b)==0: return None
        return float(np.corrcoef(a,b)[0,1])
    rx,ry=rankdata(x),rankdata(y)
    rho=corr(rx,ry)
    if rho is None: return dict(spearman=None,reason='constant scores')
    permutation_rhos=[corr(rx,np.array(perm)) for perm in itertools.permutations(ry)]
    p=sum(abs(r)>=abs(rho)-1e-12 for r in permutation_rhos)/len(permutation_rhos)
    generator=np.random.default_rng(20261125)
    bootstrap=[]
    for _ in range(5000):
        idx=generator.integers(0,len(x),len(x))
        r=corr(rankdata(x[idx]),rankdata(y[idx]))
        if r is not None: bootstrap.append(r)
    return dict(spearman=rho,exact_two_sided_permutation_p=p,permutations=len(permutation_rhos),
                exploratory_bootstrap_95_percentile_ci=np.quantile(bootstrap,[.025,.975]).tolist(),
                bootstrap_valid=len(bootstrap),bootstrap_draws=5000,
                pearson_raw_energy=corr(x,y),pearson_log10_energy=corr(np.log10(x),y),
                leave_one_out_spearman=[corr(rankdata(np.delete(x,i)),rankdata(np.delete(y,i))) for i in range(len(x))])


def analyze(batch):
    exp, records=sample_records(batch)
    protocol=exp['analysis_protocol']
    assert json.loads((batch/'energy/status.json').read_text())['state']=='complete'
    assert json.loads((batch/'videocon/status.json').read_text())['state']=='complete'
    pc_rows=json.loads((batch/'videocon/scores.json').read_text())
    assert len(pc_rows)==2*len(records)
    aggregates=[]
    for record in records:
        d=json.loads((batch/'energy'/f"scene_{record['scene']:02d}.json").read_text())
        assert d['video_sha256']==record['video_sha256']
        matches={metric:[r for r in pc_rows if r['scene']==record['scene'] and r['metric']==metric] for metric in ('pc','sa')}
        assert all(len(matches[m])==1 for m in matches)
        for metric in matches: assert matches[metric][0]['video_sha256']==record['video_sha256']
        for eps in protocol['sensitivity_epsilons']:
            for k in protocol['sensitivity_probe_counts']:
                values=[]
                for seed in protocol['primary_energy']['repeat_seeds']:
                    rows=[r['energy'] for r in d['measurements'] if r['seed']==seed and r['epsilon']==eps and r['probe']<k]
                    assert len(rows)==k
                    values.append(float(np.mean(rows)))
                aggregates.append(dict(**record,epsilon=eps,probes=k,energy=float(np.mean(values)),
                    energy_std=float(np.std(values,ddof=1)),energy_cv=float(np.std(values,ddof=1)/np.mean(values)),
                    energy_probe_repeat_means=values,pc=matches['pc'][0]['score'],sa=matches['sa'][0]['score'],
                    pc_fp32=matches['pc'][0]['score_fp32'],motion=d['mean_abs_temporal_difference']))
    primary=[r for r in aggregates if r['epsilon']==protocol['primary_energy']['epsilon'] and r['probes']==protocol['primary_energy']['probes']]
    stats=correlation([r['energy'] for r in primary],[r['pc'] for r in primary])
    # The exact test is inexpensive for six samples. No additional video observations.
    robustness=[]
    from scipy.stats import spearmanr
    for eps in protocol['sensitivity_epsilons']:
        for k in protocol['sensitivity_probe_counts']:
            rows=[r for r in aggregates if r['epsilon']==eps and r['probes']==k]
            rho=spearmanr([r['energy'] for r in rows],[r['pc'] for r in rows]).statistic
            robustness.append(dict(epsilon=eps,probes=k,spearman=float(rho) if np.isfinite(rho) else None))
    summary=dict(status='complete',n_videos=len(records),generator='CogVideoX-5B, DPM, seed42',
        primary_setting=protocol['primary_energy'],primary_statistics=stats,primary_rows=primary,
        robustness=robustness,pc_evaluator='videophysics/videocon_physics',physical_gpu=0,
        assumptions='Hypothesis: energy negatively associated with PC. Scores were not used to select or exclude videos.',
        limitations=protocol['limitations']+[
            'PC uses 32 sampled frames, energy 16, following their respective existing input conventions.',
            'Finite-difference energies depend on epsilon; robustness settings are descriptive, not selected for the best correlation.',
            'Small-n bootstrap intervals are exploratory; video content confounds remain, and the sample is not randomly drawn from a population.',
            'Correlation across prompts does not establish that decreasing energy by guidance improves PC.'
        ])
    out=batch/'analysis'; out.mkdir(exist_ok=True)
    write_json(out/'summary.json',summary); write_json(out/'all_settings.json',aggregates)
    with (out/'scores.csv').open('w',newline='') as stream:
        fields=['scene','caption','source_line','pc','sa','energy','energy_std','energy_cv','motion','video','video_sha256']
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore'); writer.writeheader(); writer.writerows(primary)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4.6),layout='constrained')
    for row in primary:
        axes[0].errorbar(row['energy'],row['pc'],xerr=row['energy_std'],fmt='o',capsize=3)
        axes[0].annotate(str(row['scene']),(row['energy'],row['pc']),xytext=(5,6),textcoords='offset points')
    axes[0].set(xscale='log',xlabel='Pooled sensitivity energy (log axis)',ylabel='VideoCon-Physics PC (continuous)',
                ylim=(-.03,1.03),title=f"Six videos; Spearman rho={stats['spearman']}")
    for k in protocol['sensitivity_probe_counts']:
        rows=[r for r in robustness if r['probes']==k]
        axes[1].plot([r['epsilon'] for r in rows],[r['spearman'] if r['spearman'] is not None else np.nan for r in rows],'o-',label=f'K={k}')
    axes[1].axhline(0,color='gray',linestyle='--',linewidth=1)
    axes[1].set(xlabel='Finite-difference epsilon',ylabel='Spearman rho (energy vs PC)',ylim=(-1.05,1.05),title='Estimator-setting sensitivity')
    axes[1].legend()
    fig.suptitle('CogVideoX-5B: exploratory PC-energy association; no guidance applied')
    fig.savefig(out/'pc_energy.png',dpi=180); plt.close(fig)
    # CPU-only viewing artifact; original videos remain untouched.
    import subprocess
    import shutil
    if len(primary)==6:
        ffmpeg=shutil.which('ffmpeg')
        if ffmpeg is None: raise FileNotFoundError('System ffmpeg with drawtext is required for overview')
        cmd=[ffmpeg,'-hide_banner','-loglevel','error','-y','-filter_complex_threads','1']
        for row in primary: cmd+=['-i',row['video']]
        filters=[]
        for i,row in enumerate(primary):
            label=f"Scene {row['scene']} (line {row['source_line']})  PC {row['pc']:.3f}  E {row['energy']:.1f}"
            filters.append(f"[{i}:v]scale=480:320,drawbox=x=0:y=0:w=iw:h=30:color=black@0.85:t=fill,"
                           f"drawtext=text='{label}':fontcolor=white:fontsize=16:x=8:y=7[v{i}]")
        filters.append(''.join(f'[v{i}]' for i in range(6))+
                       'xstack=inputs=6:layout=0_0|480_0|960_0|0_320|480_320|960_320:shortest=1[grid]')
        cmd+=['-filter_complex',';'.join(filters),'-map','[grid]','-an','-c:v','libx264',
              '-threads','2','-crf','18','-pix_fmt','yuv420p',str(out/'six_scene_overview.mp4')]
        subprocess.run(cmd,check=True)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['measure','analyze'])
    parser.add_argument('--batch',type=Path,required=True)
    args=parser.parse_args(); globals()[args.stage](args.batch.resolve())
