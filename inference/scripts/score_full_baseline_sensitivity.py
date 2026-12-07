"""Score332 matched baseline MP4s plus one guided cross-GPU control."""
import argparse
import fcntl
import os
from pathlib import Path
import sys
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'inference'))
from run_threeway_videophy import read,save,sha,stamp


def main(out):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='0':raise RuntimeError('GPU0 only')
    with (ROOT.parent/'.gpu0-research.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        import torch,imageio.v3 as iio
        from physics_guidance import VJEPA2Tokens
        from reference.cogvideo_guidance import PhysicsGuidanceConfig,VJEPAPhysicsGuidance
        from perturbation_clean_guidance import PerturbationScorer
        p=read(out/'protocol.json');config=read(Path(p['source_guidance'])/'guide5.json')
        torch.set_num_threads(4);torch.cuda.set_device(0);torch.cuda.set_per_process_memory_fraction(.60)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
        encoder=VJEPA2Tokens(ROOT,config,torch.device('cuda:0'));encoder.encoder.use_activation_checkpointing=False
        reference=SimpleNamespace(config=PhysicsGuidanceConfig(num_frames=16),crop_size=(256,256),device=torch.device('cuda:0'),dtype=torch.float32,
            image_mean=encoder.mean.permute(0,2,1,3,4),image_std=encoder.std.permute(0,2,1,3,4))
        target=out/'baseline_energy';target.mkdir(exist_ok=False);results={}
        tasks=[(s,'cogvideox') for s in p['scenes']]+[(next(s for s in p['scenes'] if s['line_1based']==32),'guide5')]
        for scene,method in tasks:
            line=scene['line_1based'];folder=Path(p['source_dataset'] if method=='cogvideox' else p['source_guidance'])/f'line_{line:04d}'/method
            key=str(line) if method=='cogvideox' else 'guided_control32'
            m=read(folder/'manifest.json');sample=m['samples'][0];video=folder/sample['file']
            if sha(video)!=sample['sha256'] or sample['prompt']!=scene['prompt']:raise ValueError('Video mismatch')
            frames=iio.imread(video,plugin='FFMPEG');assert frames.shape==(49,480,720,3)
            decoded=torch.from_numpy(frames.copy()).permute(3,0,1,2)[None].to('cuda',torch.float32)/127.5-1
            x=VJEPAPhysicsGuidance._preprocess(reference,decoded).permute(0,2,1,3,4).contiguous()
            scorer=PerturbationScorer(encoder,target/key,.01,4,20261127)
            results[key]=scorer(x,dict(line=line,video_sha256=sample['sha256'],physical_gpu=0,energy_scope='Final exported MP4, same normalized input/probes as guidance study'))
            save(target/'status.json',dict(state='running',completed=len(results),total=len(tasks)))
            print(dict(line=line,method=method,energy=results[key]['energy_density']),flush=True)
        save(target/'summary.json',dict(state='complete',created_at_utc=stamp(),results=results,encoder=encoder.provenance,
            checkpoint_sha256=sha(ROOT/config['world_checkpoint']),source_sha256=sha(__file__)))
        save(target/'status.json',dict(state='complete',completed=len(results),total=len(tasks)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    main(parser.parse_args().output.resolve())
