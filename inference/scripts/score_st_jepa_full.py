"""Final exported MP4 scoring and scorer-only ablation; strictly exclude10reserved prompts."""
import argparse
import fcntl
import os
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'inference'))
from run_threeway_videophy import read,save,sha,stamp
from run_st_jepa_full import verify,validate


def tasks(out,p):
    result=[]
    for row in p['historical_rows']:
        assert int(row['line']) in p['eval_lines']
        result.append(dict(line=int(row['line']),method=row['method'],video=row['video'],sha256=row['video_sha256']))
    for s in p['scenes']:
        if s['line_1based'] not in p['eval_lines']:continue
        m,r,v=validate(out,s,p)
        result.append(dict(line=s['line_1based'],method='st_jepa',video=str(v),sha256=r['sha256']))
    assert len(result)==1328
    return sorted(result,key=lambda r:(r['line'],r['method']))


def main(out,shard):
    import numpy as np,torch
    from decord import VideoReader,cpu
    from validate_st_jepa_native import models
    from st_jepa_score import STScorer,preprocess
    from perturbation_sensitivity import fixed_probes,evaluate_probe
    from jepa_spectral_guidance import tensor_sha
    gpu=[0,3][shard];assert os.environ['CUDA_VISIBLE_DEVICES']==str(gpu)
    p=verify(out);selected=tasks(out,p)[shard::2];dest=out/'terminal_energy';dest.mkdir(exist_ok=True)
    status=dict(state='waiting',completed=0,total=len(selected));sf=dest/f'status_gpu{gpu}.json';save(sf,status)
    with (ROOT.parent/f'.gpu{gpu}-research.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        enc=models();enc.encoder.use_activation_checkpointing=False
        scorers={name:STScorer(enc,seed,temporal) for name,seed,temporal in [('st_primary',20261203,True),('st_independent',20261204,True),('global_logvolume',20261203,False)]}
        try:
            for row in selected:
                path=dest/f"line_{row['line']:04d}_{row['method']}.json"
                if path.exists():
                    r=read(path);assert r['video_sha256']==row['sha256'] and r['protocol_sha256']==sha(out/'experiment.json')
                else:
                    assert sha(row['video'])==row['sha256'];start=time.perf_counter()
                    vr=VideoReader(row['video'],ctx=cpu(0),num_threads=2);ids=np.rint(np.linspace(0,len(vr)-1,16)).astype(int)
                    frames=vr.get_batch(ids).asnumpy();raw=torch.from_numpy(frames).permute(3,0,1,2)[None].to('cuda',torch.float32)/127.5-1
                    x=preprocess(raw);r=dict(**row,video_sha256=row['sha256'],protocol_sha256=sha(out/'experiment.json'),input_sha256=tensor_sha(x),physical_gpu=gpu)
                    for name,scorer in scorers.items():r[name]=scorer.score(x)
                    # Preserve the original production perturbation RNG and forward-only definition.
                    directions=fixed_probes(x.shape,20261127,4,x.device)
                    with torch.no_grad():
                        f=lambda z:enc(z).mean((1,2)).flatten();t0=time.perf_counter();base=f(x)
                        values=[evaluate_probe(f,x,base,v,.01)['energy'] for v in directions]
                    r['sensitivity']=dict(energy=sum(values)/4,seconds=time.perf_counter()-t0)
                    r['seconds']=time.perf_counter()-start;save(path,r)
                status.update(state='running',completed=status['completed']+1,active=f"{row['line']}_{row['method']}",updated_at_utc=stamp());save(sf,status)
            status.update(state='complete',finished_at_utc=stamp())
        except BaseException as e:status.update(state='failed',error=repr(e));raise
        finally:save(sf,status)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--shard',type=int,required=True,choices=[0,1]);a=p.parse_args();main(a.output.resolve(),a.shard)
