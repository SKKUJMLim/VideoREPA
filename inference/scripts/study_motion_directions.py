"""Data-dependent temporal/spatial directions for pooled JVP diagnostics.

These are new sensitivity objectives, not unbiased full-Jacobian estimators.
Temporal directions vanish on frozen clips: record that shortcut explicitly.
"""
import argparse
import fcntl
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import imageio.v3 as iio
import numpy as np
import torch

from study_pooled_variants import (ROOT,VJEPA2Tokens,PhysicsGuidanceConfig,VJEPAPhysicsGuidance,
    attention,energies,sha,write_json,sample_records,correlation,familywise_p,FEATURES)

NAMES=['time_velocity','time_curvature','space_x','space_y','contrast','brightness']


def difference(x, dim):
    return torch.gradient(x,dim=(dim,),edge_order=1)[0]


def directions(x):
    velocity=difference(x,2)
    # Second finite difference of video data defines the direction, not an
    # approximation to the encoder derivative (which is still exact forward AD).
    curvature=torch.zeros_like(x)
    curvature[:,:,1:-1]=x[:,:,2:]-2*x[:,:,1:-1]+x[:,:,:-2]
    raw=dict(time_velocity=velocity,time_curvature=curvature,
        space_x=difference(x,4),space_y=difference(x,3),
        contrast=x-x.mean((2,3,4),keepdim=True),brightness=torch.ones_like(x))
    result={}
    for name,r in raw.items():
        rms=r.square().mean().sqrt()
        result[name]=(r/rms if rms>1e-12 else torch.zeros_like(r),float(rms))
    return result


def values(rows):
    lookup={r['direction']:r['energies'] for r in rows}
    result={f'{name}/{feature}':lookup[name][feature] for name in NAMES for feature in FEATURES}
    for name in ['time_velocity','time_curvature']:
        for feature in FEATURES:
            denominator=(lookup['space_x'][feature]+lookup['space_y'][feature])/2
            result[f'{name}_over_spatial/{feature}']=lookup[name][feature]/max(denominator,1e-30)
    return result


def prepare(batch,out):
    _,samples=sample_records(batch)
    out.mkdir(exist_ok=False,parents=True)
    write_json(out/'protocol.json',dict(batch=str(batch),samples=samples,directions=NAMES,features=FEATURES,
        method_count=24,physical_gpu=0,runner_sha256=sha(__file__),helper_sha256=sha(ROOT/'inference/scripts/study_pooled_variants.py'),
        encoder_config=json.loads((ROOT/'inference/configs/checked_rollout_pooled.json').read_text()),
        definition='Global time first/second differences; spatial x/y derivatives; centered contrast; constant brightness. Nonzero directions normalized to RMS1. Zero directions remain zero.',
        ratios='Temporal energy divided by mean x/y spatial energy, for each feature definition',
        scope='All tokens pooled before squaring, frozen encoder, explicit-attention JVP, no event selection',
        controls=['original','freeze_first'],
        gate='A temporal direction or temporal/spatial ratio that vanishes on frozen video cannot be used as an unconstrained standalone minimized physics loss.',
        selection='Declare before inspecting development candidate scores; combine all 24 with the separate 18-probe-family methods for 42-way exact permutation correction.',
        caveats=['Data-dependent directions change with video. Any future latent gradient must include that dependence.',
            'No probe Monte Carlo noise, but direction and scene bias remain.',
            'Temporal perturbations are hypotheses, not known physical interventions.']))


def measure(out):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='0':raise RuntimeError('Requires GPU0')
    p=json.loads((out/'protocol.json').read_text())
    assert sha(__file__)==p['runner_sha256'] and sha(ROOT/'inference/scripts/study_pooled_variants.py')==p['helper_sha256']
    if (out/'status.json').exists():raise FileExistsError('Measurement already started')
    status=dict(state='loading',completed=0,total=2*len(p['samples']))
    write_json(out/'status.json',status)
    with open(ROOT.parent/'.gpu0-research.lock','a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        started=time.perf_counter()
        try:
            torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(.55)
            torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
            torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
            if torch.cuda.mem_get_info()[0]<8*1024**3:raise RuntimeError('Need 8 GiB free')
            encoder=VJEPA2Tokens(ROOT,p['encoder_config'],torch.device('cuda:0'))
            encoder.encoder.use_activation_checkpointing=False;attention(encoder,False)
            reference=SimpleNamespace(config=PhysicsGuidanceConfig(num_frames=16),crop_size=(256,256),
                device=torch.device('cuda:0'),dtype=torch.float32,image_mean=encoder.mean.permute(0,2,1,3,4),image_std=encoder.std.permute(0,2,1,3,4))
            with torch.no_grad():
                for sample in p['samples']:
                    assert sha(sample['video'])==sample['video_sha256']
                    frames=iio.imread(sample['video'],plugin='FFMPEG')
                    decoded=torch.from_numpy(frames.copy()).permute(3,0,1,2)[None].float()/127.5-1
                    x=VJEPAPhysicsGuidance._preprocess(reference,decoded).permute(0,2,1,3,4).contiguous()
                    for variant,video in [('original',x),('freeze_first',x[:,:,:1].expand_as(x).contiguous())]:
                        status.update(state='running',active=f"scene{sample['scene']}/{variant}");write_json(out/'status.json',status)
                        rows=[]
                        for name,(r,rms) in directions(video).items():
                            primal,tangent=torch.func.jvp(encoder,(video,),(r,))
                            rows.append(dict(direction=name,input_direction_rms=rms,degenerate=rms<=1e-12,
                                energies=energies(primal.mean((1,2)),tangent.mean((1,2)))))
                        write_json(out/f"scene_{sample['scene']:02d}_{variant}.json",dict(scene=sample['scene'],variant=variant,video_sha256=sample['video_sha256'],measurements=rows))
                        status['completed']+=1;print(json.dumps(status),flush=True)
            torch.cuda.synchronize()
            status.update(state='complete',seconds=time.perf_counter()-started,peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3)
        except BaseException as exc:
            status.update(state='failed',error=repr(exc));raise
        finally:write_json(out/'status.json',status)


def analyze(out):
    p=json.loads((out/'protocol.json').read_text())
    assert json.loads((out/'status.json').read_text())['state']=='complete'
    scores=json.loads((Path(p['batch'])/'videocon/scores.json').read_text())
    pc=[];per_video=[];controls=[]
    for sample in p['samples']:
        row,=[r for r in scores if r['metric']=='pc' and r['video_sha256']==sample['video_sha256']]
        pc.append(row['score'])
        per_video.append(values(json.loads((out/f"scene_{sample['scene']:02d}_original.json").read_text())['measurements']))
        controls.append(values(json.loads((out/f"scene_{sample['scene']:02d}_freeze_first.json").read_text())['measurements']))
    methods=list(per_video[0]);matrix=[[v[m] for v in per_video] for m in methods];results=[]
    for method,energy in zip(methods,matrix):
        results.append(dict(method=method,means=energy,**correlation(energy,pc),
            freeze_ratios=[c[method]/v[method] for c,v in zip(controls,per_video)],
            standalone_motion_collapse=method.startswith('time_')))
    for row,pvalue in zip(results,familywise_p(matrix,pc)):row['familywise_two_sided_p']=pvalue
    results.sort(key=lambda r:(r['spearman'],r['method']))
    write_json(out/'summary.json',dict(state='complete',n_videos=len(pc),method_count=24,methods=results,pc=pc,
        limitation='Temporal energies vanish on frozen videos; correlation does not make them safe standalone objectives.'))
    print(json.dumps([{k:r[k] for k in ['method','spearman','standalone_motion_collapse']} for r in results],indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['prepare','measure','analyze'])
    p.add_argument('--batch',type=Path,default=ROOT/'runs/5b-pc-energy-20261125');p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.stage=='prepare':prepare(args.batch.resolve(),args.output.resolve())
    else:globals()[args.stage](args.output.resolve())
