"""Compare frozen pooled JVP objectives, with fixed probes and shortcut controls."""
import argparse
import csv
import fcntl
import itertools
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import imageio.v3 as iio
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import rankdata

from audit_pooled_jvp import (ROOT, VJEPA2Tokens, PhysicsGuidanceConfig,
    VJEPAPhysicsGuidance, attention, sha, write_json, sample_records, correlation)
from diagnose_5b_pooled import variants as shortcut_variants

FAMILIES = ['white', 'spatial_smooth', 'spacetime_smooth', 'static_smooth']
FEATURES = ['raw', 'relative', 'unit']
SEEDS = [1729, 2718, 3141]


def probe_family(white, family):
    if family == 'white':
        r = white
    else:
        coarse = F.avg_pool3d(white, (1,16,16), stride=(1,16,16))
        if family == 'spacetime_smooth':
            coarse = F.avg_pool3d(coarse, (5,1,1), stride=1, padding=(2,0,0), count_include_pad=False)
        elif family == 'static_smooth':
            coarse = coarse.mean(2, keepdim=True).expand_as(coarse)
        elif family != 'spatial_smooth':
            raise ValueError(family)
        r = F.interpolate(coarse, size=white.shape[2:], mode='trilinear', align_corners=False)
    return r/r.square().mean().sqrt().clamp_min(1e-30)


def energies(g, j):
    """g and j are already globally pooled. Unit uses the exact normalization JVP."""
    g, j = g.double(), j.double()
    norm = g.norm(dim=-1, keepdim=True)
    if (norm <= 1e-12).any():
        raise FloatingPointError('Degenerate pooled feature')
    u = g/norm
    normalized_j = (j-u*(u*j).sum(-1, keepdim=True))/norm
    return dict(raw=float(j.square().mean()),
        relative=float(j.square().mean()/g.square().mean()),
        unit=float(normalized_j.square().mean()))


def method_values(measurements, k, seeds=SEEDS):
    values = {}
    for family in FAMILIES:
        for feature in FEATURES:
            per_seed = []
            for seed in seeds:
                selected = [r['energies'][feature] for r in measurements
                    if r['family']==family and r['seed']==seed and r['probe']<k]
                assert len(selected)==k
                per_seed.append(float(np.mean(selected)))
            values[f'{family}/{feature}'] = per_seed
    for family in ['spatial_smooth','spacetime_smooth']:
        for feature in FEATURES:
            numerator = np.asarray(values[f'{family}/{feature}'])
            denominator = np.asarray(values[f'static_smooth/{feature}'])
            if (denominator <= 1e-30).any():
                raise FloatingPointError('Degenerate static-sensitivity denominator')
            values[f'{family}_over_static/{feature}'] = (numerator/denominator).tolist()
    return values


def prepare(batch, out):
    experiment, records = sample_records(batch)
    out.mkdir(parents=True, exist_ok=False)
    protocol = dict(batch=str(batch), samples=records, physical_gpu=0,
        source_purpose=experiment.get('purpose'),
        source_selection_sha256=experiment.get('selection_sha256'),
        families=FAMILIES, features=FEATURES, repeat_seeds=SEEDS,
        development_probes=8, control_probes=4,
        controls=['freeze_first','blur_sigma3','shuffle_blocks'],
        shuffle_order=[8,9,10,11,0,1,2,3,12,13,14,15,4,5,6,7],
        estimator='Forward AD; existing explicit attention; frozen FP32 encoder; mean token derivatives before square',
        probe_definitions=dict(white='IID Gaussian, RMS=1',
            spatial_smooth='Same Gaussian -> average spatial 16x16 blocks -> trilinear upsample -> RMS=1',
            spacetime_smooth='Same coarse spatial noise -> temporal five-frame average -> upsample -> RMS=1',
            static_smooth='Same coarse noise averaged over time and repeated in all frames -> upsample -> RMS=1'),
        feature_definitions=dict(raw='mean(Jr squared)',
            relative='mean(Jr squared)/mean(g squared); scale-adjusted diagnostic, not derivative of unit features',
            unit='mean(((I-u u^T) Jr / ||g||) squared), u=g/||g||'),
        derived_methods='Ratio of per-seed mean spatial_smooth or spacetime_smooth sensitivity to static_smooth, for each feature definition',
        method_count=18, primary_probes=8, prefix_robustness=[1,2,4,8],
        selection='Rank development rho ascending. Exploratory candidate requires rho <= -0.5, all three seed rhos < 0, median seed CV <= .35. No proof of physics validity.',
        multiplicity='Exact 720-permutation maximum absolute Spearman over all 18 fixed methods, two-sided familywise p',
        controls_interpretation='Input transformations after the existing 16-frame preprocessing, not new generations or human physics labels. Controls are paired with original K4 estimates.',
        caveats=[f'{len(records)} input videos; no parameter fitting or physical ground-truth labels.',
            'Probe families change the input covariance and therefore define different objectives, not equivalent trace estimators.',
            'Controls are diagnostic, not guaranteed physics violations; blur also changes visual quality.',
            'A smaller energy on frozen/blurred video can expose a shortcut but is not proof of a reachable diffusion failure.',
            'Any chosen candidate needs separate prompt validation; no selection or tuning on validation PC.'],
        runner_sha256=sha(__file__), encoder_sha256=sha(ROOT/'inference/physics_guidance.py'),
        encoder_config=json.loads((ROOT/'inference/configs/checked_rollout_pooled.json').read_text()))
    write_json(out/'protocol.json', protocol)


def measure(out, phase):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '0':
        raise RuntimeError('Requires physical GPU0')
    protocol = json.loads((out/'protocol.json').read_text())
    assert sha(__file__) == protocol['runner_sha256'], 'Code changed since protocol preparation'
    target = out/phase
    target.mkdir(exist_ok=False)
    names = ['original'] if phase=='development' else protocol['controls']
    k = protocol['development_probes'] if phase=='development' else protocol['control_probes']
    status = dict(state='loading', completed=0, total=len(protocol['samples'])*len(names))
    write_json(target/'status.json', status)
    with open(ROOT.parent/'.gpu0-research.lock','a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        started = time.perf_counter()
        try:
            torch.set_num_threads(4)
            torch.cuda.set_per_process_memory_fraction(.55)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            if torch.cuda.mem_get_info()[0] < 8*1024**3:
                raise RuntimeError('Need 8 GiB free on GPU0')
            encoder = VJEPA2Tokens(ROOT, protocol['encoder_config'], torch.device('cuda:0'))
            encoder.encoder.use_activation_checkpointing = False
            attention(encoder, False)
            assert all(not p.requires_grad for p in encoder.parameters())
            reference = SimpleNamespace(config=PhysicsGuidanceConfig(num_frames=16), crop_size=(256,256),
                device=torch.device('cuda:0'), dtype=torch.float32,
                image_mean=encoder.mean.permute(0,2,1,3,4), image_std=encoder.std.permute(0,2,1,3,4))
            write_json(target/'provenance.json',dict(encoder=encoder.provenance,torch=torch.__version__,
                protocol_sha256=sha(out/'protocol.json'),tf32=False,checkpoint_sha256=sha(ROOT/protocol['encoder_config']['world_checkpoint'])))
            with torch.no_grad():
                for sample in protocol['samples']:
                    assert sha(sample['video']) == sample['video_sha256']
                    frames = iio.imread(sample['video'],plugin='FFMPEG')
                    assert frames.shape==(49,480,720,3)
                    decoded = torch.from_numpy(frames.copy()).permute(3,0,1,2)[None].float()/127.5-1
                    original = VJEPAPhysicsGuidance._preprocess(reference,decoded).permute(0,2,1,3,4).contiguous()
                    del frames, decoded
                    inputs = {'original':original} if phase=='development' else shortcut_variants(original)
                    if phase!='development':
                        inputs['shuffle_blocks'] = original[:,:,protocol['shuffle_order']].contiguous()
                    for name in names:
                        x = inputs[name]
                        status.update(state='running',active=f"scene{sample['scene']}/{name}")
                        write_json(target/'status.json',status)
                        torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t0=time.perf_counter()
                        rows=[]; g0=encoder(x).mean((1,2))
                        for seed in protocol['repeat_seeds']:
                            rng=torch.Generator(device=x.device).manual_seed(seed)
                            for probe in range(k):
                                white=torch.randn(x.shape,device=x.device,generator=rng)
                                for family in protocol['families']:
                                    r=probe_family(white,family)
                                    torch.cuda.synchronize(); jt=time.perf_counter()
                                    primal,tangent=torch.func.jvp(encoder,(x,),(r,))
                                    g,j=primal.mean((1,2)),tangent.mean((1,2))
                                    torch.cuda.synchronize(); seconds=time.perf_counter()-jt
                                    rows.append(dict(seed=seed,probe=probe,family=family,energies=energies(g,j),
                                        seconds=seconds,probe_temporal_rms=float((r[:,:,1:]-r[:,:,:-1]).square().mean().sqrt())))
                            print(json.dumps(dict(scene=sample['scene'],variant=name,completed_seed=seed)),flush=True)
                        result=dict(scene=sample['scene'],variant=name,video_sha256=sample['video_sha256'],
                            pooled_norm=float(g0.norm()),measurements=rows,seconds=time.perf_counter()-t0,
                            peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3)
                        write_json(target/f"scene_{sample['scene']:02d}_{name}.json",result)
                        status['completed']+=1
                        write_json(target/'status.json',status)
            status.update(state='complete',seconds=time.perf_counter()-started)
        except BaseException as exc:
            status.update(state='failed',error=repr(exc)); raise
        finally:
            write_json(target/'status.json',status)


def rho(x,y):
    x,y=rankdata(x),rankdata(y)
    if np.ptp(x)==0 or np.ptp(y)==0:
        return None
    return float(np.corrcoef(x,y)[0,1])


def familywise_p(matrix, pc):
    """Exact maximum-|rho| correction across the declared family of objectives."""
    ranks=np.array([rankdata(row) for row in matrix],dtype=float)
    ranks-=ranks.mean(axis=1,keepdims=True)
    norms=np.linalg.norm(ranks,axis=1,keepdims=True)
    if (norms==0).any(): raise ValueError('Constant energy ranking')
    ranks/=norms
    yp=rankdata(pc).astype(float); yp-=yp.mean(); yp/=np.linalg.norm(yp)
    observed=ranks@yp
    null=np.array(list(itertools.permutations(yp)))
    maximum=np.max(np.abs(null@ranks.T),axis=1)
    return [float(np.mean(maximum>=abs(r)-1e-12)) for r in observed]


def analyze(out):
    protocol=json.loads((out/'protocol.json').read_text())
    assert json.loads((out/'development/status.json').read_text())['state']=='complete'
    scores=json.loads((Path(protocol['batch'])/'videocon/scores.json').read_text())
    pc=[]; per_video=[]; norms=[]; all_rows=[]
    for sample in protocol['samples']:
        p,=[r for r in scores if r['metric']=='pc' and r['video_sha256']==sample['video_sha256']]
        pc.append(p['score'])
        d=json.loads((out/'development'/f"scene_{sample['scene']:02d}_original.json").read_text())
        per_video.append({k:method_values(d['measurements'],k,protocol['repeat_seeds']) for k in protocol['prefix_robustness']})
        norms.append(d['pooled_norm'])
        all_rows.extend(d['measurements'])
    k=protocol['primary_probes']; methods=list(per_video[0][k]); matrix=[]; aggregates=[]
    for method in methods:
        repeats=np.array([v[k][method] for v in per_video]); means=repeats.mean(1)
        matrix.append(means)
        cvs=repeats.std(1,ddof=1)/means
        statistics=correlation(means,pc)
        seed_rhos=[rho(repeats[:,i],pc) for i in range(len(protocol['repeat_seeds']))]
        aggregates.append(dict(method=method,means=means.tolist(),repeat_means=repeats.tolist(),
            per_video_cv=cvs.tolist(),median_cv=float(np.median(cvs)),**statistics,seed_rhos=seed_rhos,
            prefix_rhos={str(n):rho([np.mean(v[n][method]) for v in per_video],pc) for n in protocol['prefix_robustness']},
            exploratory_gate=bool(statistics['spearman']<=-.5 and all(r is not None and r<0 for r in seed_rhos) and np.median(cvs)<=.35)))
    for item,p in zip(aggregates,familywise_p(matrix,pc)):
        item['familywise_two_sided_p']=p
    aggregates.sort(key=lambda r:(r['spearman'],r['method']))
    summary=dict(state='development_complete',n_videos=len(pc),method_count=len(aggregates),pc=pc,
        pooled_norms=norms,methods=aggregates,
        candidates=[r['method'] for r in aggregates if r['exploratory_gate']],
        median_jvp_seconds=float(np.median([r['seconds'] for r in all_rows])),
        limitations=protocol['caveats'])
    control_path=out/'controls/status.json'
    if control_path.exists() and json.loads(control_path.read_text())['state']=='complete':
        controls=[]
        for sample,original in zip(protocol['samples'],per_video):
            for name in protocol['controls']:
                d=json.loads((out/'controls'/f"scene_{sample['scene']:02d}_{name}.json").read_text())
                vals=method_values(d['measurements'],protocol['control_probes'],protocol['repeat_seeds'])
                for method in methods:
                    ratio=np.array(vals[method])/np.array(original[protocol['control_probes']][method])
                    controls.append(dict(scene=sample['scene'],variant=name,method=method,
                        mean_energy_ratio=float(np.mean(vals[method])/np.mean(original[protocol['control_probes']][method])),
                        paired_repeat_ratios=ratio.tolist()))
        summary['control_summary']=[dict(method=method,variant=name,
            median_ratio=float(np.median([r['mean_energy_ratio'] for r in controls if r['method']==method and r['variant']==name])),
            lower_energy_count=sum(r['mean_energy_ratio']<1 for r in controls if r['method']==method and r['variant']==name),
            total=len(pc)) for method in methods for name in protocol['controls']]
        summary['state']='complete'
        write_json(out/'control_ratios.json',controls)
    write_json(out/'summary.json',summary)
    with (out/'method_scores.csv').open('w',newline='') as stream:
        fields=['method','spearman','exact_two_sided_permutation_p','familywise_two_sided_p','median_cv','exploratory_gate']
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(aggregates)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(10,7),layout='constrained')
    names=[r['method'] for r in aggregates]
    ax.barh(names,[r['spearman'] for r in aggregates],color=['#d07a2d' if r['spearman']<0 else '#397bb0' for r in aggregates])
    ax.axvline(0,color='gray',linewidth=1);ax.set(xlim=(-1,1),xlabel='Spearman rho with VideoCon PC (expected negative)',
        title='18 fixed pooled JVP objectives / six development videos')
    ax.invert_yaxis();fig.savefig(out/'method_comparison.png',dpi=160);plt.close(fig)
    print(json.dumps(dict(state=summary['state'],candidates=summary['candidates'],
        results=[{k:r[k] for k in ['method','spearman','familywise_two_sided_p','median_cv']} for r in aggregates]),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['prepare','development','controls','analyze'])
    p.add_argument('--batch',type=Path,default=ROOT/'runs/5b-pc-energy-20261125')
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();out=args.output.resolve()
    if args.stage=='prepare': prepare(args.batch.resolve(),out)
    elif args.stage=='analyze': analyze(out)
    else: measure(out,args.stage)
