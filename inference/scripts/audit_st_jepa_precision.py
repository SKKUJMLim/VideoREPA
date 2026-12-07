"""FP64 finite-difference reference for the unchanged FP32 sketch gradient."""
import os
import sys
import fcntl
import time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'inference'))
from run_threeway_videophy import read,save,sha
from validate_st_jepa_native import models

if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']=='0'
    out=ROOT/'runs/5b-st-jepa-score-full-20261203/validation'
    with (ROOT.parent/'.gpu0-research.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        import torch,numpy as np
        from decord import VideoReader,cpu
        from st_jepa_score import STScorer,preprocess,representation,sketch,gram_energy
        torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        enc=models();scorer=STScorer(enc)
        vr=VideoReader(str(ROOT/'runs/5b-videophy-pair-gpu3-20261127/line_0001/cogvideox/prompt_000_seed_42.mp4'),ctx=cpu(0),num_threads=2)
        frames=vr.get_batch(np.rint(np.linspace(0,len(vr)-1,16)).astype(int)).asnumpy()
        x=preprocess(torch.from_numpy(frames).permute(3,0,1,2)[None].to('cuda',torch.float32)/127.5-1)
        g,r=scorer.gradient(x);direction=(g.double()/g.double().norm());analytic=float(g.double().norm())
        enc.double();enc.encoder.use_activation_checkpointing=False;x=x.double();directions=[v.double() for v in scorer.directions]
        feature=lambda z:representation(enc(z));results=[]
        with torch.no_grad():
            for h in [.001,.0001,.00001,.000001]:
                start=time.perf_counter()
                e1=float(gram_energy(sketch(feature,x+h*direction,directions,scorer.delta)))
                e2=float(gram_energy(sketch(feature,x-h*direction,directions,scorer.delta)))
                fd=(e1-e2)/(2*h)
                row=dict(h=h,analytic_fp32=analytic,finite_difference_fp64=fd,relative_error=abs(fd-analytic)/analytic,energy_plus=e1,energy_minus=e2,seconds=time.perf_counter()-start)
                results.append(row);save(out/'fp64_reference.json',dict(state='running',checks=results,fp32_record=r));print(row,flush=True)
        save(out/'fp64_reference.json',dict(state='complete',checks=results,fp32_record=r))
