"""Sequential frozen VoE evaluation, resumable per video on GPU0/GPU3."""
import argparse
import csv
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'inference'))
from run_threeway_videophy import read,save,sha,stamp


def prepare(out):
    data=ROOT/'evaluation/data/intphys2'
    assert read(data/'download_status.json')['state']=='complete'
    assert read(data/'preflight.json')['state']=='passed'
    out.mkdir(exist_ok=False,parents=True)
    hashes={r['path']:r['sha256'] for r in read(data/'video_hashes.json')};rows=[]
    for split in ['Debug','Main']:
        for r in csv.DictReader((data/split/'metadata.csv').open()):
            f=data/split/r['file_name'];rows.append(dict(r,split=split,path=str(f),video_sha256=hashes[str(f)]))
    assert len(rows)==1072
    files=['inference/intphys2_voe.py','inference/physics_guidance.py','inference/perturbation_sensitivity.py','inference/scripts/run_intphys2_voe.py','inference/scripts/analyze_intphys2_voe.py']
    files += [str(p.relative_to(ROOT)) for p in (ROOT/'ckpt/vjepa2-source/src').rglob('*.py')]
    p=dict(created_at_utc=stamp(),data_revision=read(data/'download_provenance.json')['revision'],
        official_code_revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT/'evaluation/intphys2_official',text=True).strip(),
        rows=rows,checkpoint=str(ROOT/'ckpt/vjepa2-vitl.pt'),checkpoint_sha256=sha(ROOT/'ckpt/vjepa2-vitl.pt'),
        source_hashes={f:sha(ROOT/f) for f in files},preflight=read(data/'preflight.json'),
        sensitivity=dict(dtype='float32',input_frames=16,sampling='rounded linspace over entire video',resize='full-frame AA256, ImageNet normalization exactly matching existing guidance',pool='global mean tokens then squared norm',epsilon=.01,probes=4,seed=20261127),
        prediction=dict(dtype='bfloat16 autocast, L1 accumulation float32',online='encoder',target='target_encoder',predictor='predictor',mask_index=0,
            architecture='Existing V-JEPA2 ViT-L checkpoint, not paper ViT-H reproduction',uniform_context=8,uniform_target=8,
            sliding_frame_step=10,window=16,stride=2,context=8,early_contexts=[2,4,6],batch=4,
            window_tail='Official unfold behavior: no padded temporal windows; last partial window omitted',batch_tail='Repeat last complete window to fixed batch4, discard padded predictions',
            target_normalization='LayerNorm over each1024D target token; spatial tokens retained before tokenwise L1',aggregation='primary max over sliding-window/early-context L1; mean secondary'),
        metrics=['sensitivity_global16','prediction_global16','prediction_window_max','prediction_window_mean'],
        primary_predictor='prediction_window_max',sign='Higher energy/surprise must rank impossible above matched possible; no sign flipping',
        analysis='Two predefined same-prefix possible/impossible pairs per scene; ties0.5. Bootstrap253 scene clusters, preserving both contrasts. Debug repetitions grouped by base scene, not independent data.',
        unknown_difficulty='Keep published Unknown category as-is; no reconstruction from results',
        decision='Prediction candidate eligible for further guidance study only if Main scene-cluster95% lower accuracy>0.5 AND paired accuracy gain over sensitivity lower>0. No automatic parameter sweep or heldout access.',
        scope='Evaluation only on published Debug/Main videos; no generative use of dataset, no checkpoint training, no current generator modification',physical_gpus=[0,3])
    save(out/'protocol.json',p);save(out/'status.json',dict(state='prepared',stages=['sensitivity','prediction']))


def worker(out,stage,shard):
    gpu=[0,3][shard];assert os.environ.get('CUDA_VISIBLE_DEVICES')==str(gpu)
    p=read(out/'protocol.json');digest=sha(out/'protocol.json')
    for f,h in p['source_hashes'].items():assert sha(ROOT/f)==h,f
    groups=list(dict.fromkeys((r['split'],r['SceneIndex']) for r in p['rows']))
    assigned=set(groups[shard::2]);selected=[r for r in p['rows'] if (r['split'],r['SceneIndex']) in assigned]
    target=out/stage;target.mkdir(exist_ok=True);(target/'scores').mkdir(exist_ok=True)
    status_path=target/f'status_gpu{gpu}.json';done=0
    with (ROOT.parent/f'.gpu{gpu}-research.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        import torch,numpy as np
        from decord import VideoReader,cpu
        from intphys2_voe import Models,normalize_frames
        from jepa_spectral_guidance import tensor_sha
        torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(.85)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
        if torch.cuda.mem_get_info()[0]<12*2**30:raise RuntimeError('Need12GiB free')
        model=Models(torch.device('cuda:0'),predict=stage=='prediction')
        try:
            for row in selected:
                key=row['split']+'_'+row['name'];dest=target/'scores'/f'{key}.json'
                if dest.exists():
                    r=read(dest);assert r['protocol_sha256']==digest and r['video_sha256']==row['video_sha256'];done+=1;continue
                assert sha(row['path'])==row['video_sha256']
                start=time.perf_counter();vr=VideoReader(row['path'],ctx=cpu(0),num_threads=2);n=len(vr)
                uniform=np.rint(np.linspace(0,n-1,16)).astype(int).tolist();native=list(range(0,n,10))
                indices=uniform if stage=='sensitivity' else sorted(set(uniform+native))
                frames=vr.get_batch(indices).asnumpy();x=normalize_frames(frames,model.device)
                r=dict(split=row['split'],name=row['name'],video_sha256=row['video_sha256'],protocol_sha256=digest,
                    physical_gpu=gpu,native_frames=n,native_fps=vr.get_avg_fps(),uniform_indices=uniform)
                if stage=='sensitivity':
                    value=model.sensitivity(x);r.update(sensitivity_global16=value['energy'],details=value)
                else:
                    lookup={v:i for i,v in enumerate(indices)};global_x=x[:,:, [lookup[v] for v in uniform]]
                    r['global_input_sha256']=tensor_sha(global_x)
                    r['prediction_global16']=float(model.prediction(global_x)[0]);sampled=x[:,:, [lookup[v] for v in native]]
                    starts=list(range(0,len(native)-16+1,2));assert starts
                    losses=[];window_records=[]
                    for context in [2,4,6]:
                        loss=float(model.prediction(sampled[:,:,:16],context=context)[0]);losses.append(loss)
                        window_records.append(dict(start_frame=0,context=context,loss=loss,early=True))
                    for first in range(0,len(starts),4):
                        batch_starts=starts[first:first+4];real=len(batch_starts)
                        padded=batch_starts+[batch_starts[-1]]*(4-real)
                        batch=torch.cat([sampled[:,:,s:s+16] for s in padded],0)
                        values=model.prediction(batch).cpu().tolist()[:real]
                        for s,loss in zip(batch_starts,values):
                            losses.append(loss);window_records.append(dict(start_frame=native[s],context=8,loss=loss,early=False))
                    r.update(prediction_window_max=max(losses),prediction_window_mean=sum(losses)/len(losses),windows=window_records,sampled_indices=native)
                torch.cuda.synchronize();r['seconds']=time.perf_counter()-start;save(dest,r);done+=1
                save(status_path,dict(state='running',completed=done,total=len(selected),active=key,updated_at_utc=stamp()))
                print(stage,gpu,done,len(selected),round(r['seconds'],3),flush=True)
            save(status_path,dict(state='complete',completed=done,total=len(selected),finished_at_utc=stamp()))
        except BaseException as e:
            save(status_path,dict(state='failed',completed=done,total=len(selected),error=repr(e)));raise


def run(out):
    for stage in ['sensitivity','prediction']:
        save(out/'status.json',dict(state='running',stage=stage,updated_at_utc=stamp()))
        workers=[];streams=[]
        try:
            for shard,gpu in enumerate([0,3]):
                stream=(out/f'{stage}_gpu{gpu}.log').open('a');streams.append(stream)
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),CUDA_DEVICE_ORDER='PCI_BUS_ID',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
                workers.append(subprocess.Popen([sys.executable,'-u',str(Path(__file__)),'worker','--output',str(out),'--stage',stage,'--shard',str(shard)],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT))
            while any(w.poll() is None for w in workers):
                if any(w.poll() not in (None,0) for w in workers):raise RuntimeError('Worker failed')
                time.sleep(5)
            if any(w.returncode for w in workers):raise RuntimeError('Worker failed')
        except BaseException as e:
            for w in workers:
                if w.poll() is None:w.terminate();w.wait()
            save(out/'status.json',dict(state='failed',stage=stage,error=repr(e)));raise
        finally:
            for s in streams:s.close()
        subprocess.run([sys.executable,str(ROOT/'inference/scripts/analyze_intphys2_voe.py'),'--output',str(out),'--stage',stage],check=True,cwd=ROOT)
    save(out/'status.json',dict(state='complete',finished_at_utc=stamp(),generation_started=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['prepare','run','worker']);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--stage',choices=['sensitivity','prediction']);parser.add_argument('--shard',type=int,choices=[0,1]);a=parser.parse_args();out=a.output.resolve()
    if a.action=='prepare':prepare(out)
    elif a.action=='run':
        try:run(out)
        except BaseException as e:
            save(out/'status.json',dict(state='failed',error=repr(e),updated_at_utc=stamp()));raise
    else:worker(out,a.stage,a.shard)
