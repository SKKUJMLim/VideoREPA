"""Tiny-scale numerical extension after no common scale passed the first native FD/VJP check.

No PC values read. Three previously fixed audit baselines, four output
projections, four common input directions. Preserve the original audit.
"""
import argparse
import fcntl
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'inference'))
from run_threeway_videophy import read,save,sha,stamp


def main(out,parent):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='0':raise RuntimeError('GPU0 only')
    p=read(parent/'protocol.json')
    samples=[s for s in p['samples'] if s['condition']=='baseline' and s['line'] in p['native_adjoint_lines']]
    epsilons=[1e-6,3e-6,1e-5]
    out.mkdir(exist_ok=False)
    protocol=dict(created_at_utc=stamp(),parent_protocol_sha256=sha(parent/'protocol.json'),samples=samples,epsilons=epsilons,
        reason='First numerical calibration admitted no scale >=1e-5 on all3 baselines; test1e-6/3e-6 and repeat1e-5, without reading PC.',
        output_projections=4,input_directions=4,selection_rule='Largest tested epsilon with central FD relative L2 error <=.10 on every one of3 baselines; heuristic numerical admission, not physics/PC tuning.',
        runner_sha256=sha(__file__),physics_config=p['physics_config'])
    save(out/'protocol.json',protocol)
    with (ROOT.parent/'.gpu0-research.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        import torch
        import imageio.v3 as iio
        from physics_guidance import VJEPA2Tokens
        from reference.cogvideo_guidance import PhysicsGuidanceConfig,VJEPAPhysicsGuidance
        from perturbation_sensitivity import fixed_probes
        from jepa_spectral_guidance import tensor_sha
        torch.set_num_threads(4);torch.cuda.set_device(0);torch.cuda.set_per_process_memory_fraction(.60)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=False
        enc=VJEPA2Tokens(ROOT,read(p['physics_config']),torch.device('cuda:0'));enc.encoder.use_activation_checkpointing=False
        feature=lambda x:enc(x).mean((1,2)).flatten()
        ref=SimpleNamespace(config=PhysicsGuidanceConfig(num_frames=16),crop_size=(256,256),device=torch.device('cuda:0'),dtype=torch.float32,
            image_mean=enc.mean.permute(0,2,1,3,4),image_std=enc.std.permute(0,2,1,3,4))
        probes=fixed_probes((1,3,16,256,256),20261127,4,'cuda')
        g=torch.Generator(device='cuda').manual_seed(9981)
        vectors=torch.randn(4,1024,generator=g,device='cuda');vectors/=vectors.norm(dim=1,keepdim=True)
        results=[]
        for sample in samples:
            frames=iio.imread(sample['video'],plugin='FFMPEG')
            decoded=torch.from_numpy(frames.copy()).permute(3,0,1,2)[None].to('cuda',torch.float32).div(127.5).sub(1)
            x=VJEPAPhysicsGuidance._preprocess(ref,decoded).permute(0,2,1,3,4).contiguous();del frames,decoded
            if tensor_sha(x)!=read(sample['exact_energy'])['input_sha256']:raise RuntimeError('Input mismatch')
            q=x.detach().clone().requires_grad_(True);y=feature(q);exact=[]
            for i,v in enumerate(vectors):
                grad,=torch.autograd.grad((y*v).sum(),q,retain_graph=i<3)
                exact.append([float((grad.double()*r.double()).sum()) for r in probes])
            base_grad=y.detach();del q,y,grad
            with torch.no_grad():base=feature(x);repeat=feature(x)
            errors=[]
            with torch.no_grad():
                for eps in epsilons:
                    central=[];forward=[]
                    for r in probes:
                        plus=feature(x+eps*r);minus=feature(x-eps*r)
                        central.append((vectors.double()@((plus.double()-minus.double())/(2*eps))).cpu().numpy())
                        forward.append((vectors.double()@((plus.double()-base.double())/eps)).cpu().numpy())
                    a=np.array(exact);c=np.array(central).T;f=np.array(forward).T
                    errors.append(dict(epsilon=eps,central_relative_l2=float(np.linalg.norm(c-a)/np.linalg.norm(a)),
                        forward_relative_l2=float(np.linalg.norm(f-a)/np.linalg.norm(a)),central=c.tolist(),forward=f.tolist()))
            row=dict(line=sample['line'],exact=np.array(exact).tolist(),measurements=errors,
                forward_grad_mode_max_abs=float((base-base_grad).abs().max()),repeat_forward_max_abs=float((base-repeat).abs().max()))
            results.append(row);save(out/'measurements.json',results);print(row,flush=True)
        admitted=[eps for eps in epsilons if all(next(v for v in r['measurements'] if v['epsilon']==eps)['central_relative_l2']<=.10 for r in results)]
        summary=dict(state='complete',results=results,admitted_epsilons=admitted,largest_admitted_epsilon=max(admitted) if admitted else None,
            no_pc_read=True,finished_at_utc=stamp(),note='Numerical-only adaptive follow-up, not independent physical validation; central admission does not imply one-sided accuracy.')
        save(out/'summary.json',summary)
        print(dict(admitted_epsilons=admitted,largest_admitted_epsilon=summary['largest_admitted_epsilon']),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--parent',type=Path,required=True)
    args=parser.parse_args();main(args.output.resolve(),args.parent.resolve())
