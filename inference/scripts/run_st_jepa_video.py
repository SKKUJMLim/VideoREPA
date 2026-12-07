"""One full normalized ST-JEPA-SCORE video; no performance-based selection."""
import argparse
import os
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'inference'))
from run_threeway_videophy import read,save,sha,stamp,probe_video


def main(batch,line):
    import torch
    from diffusers.utils import export_to_video
    from validate_st_jepa_native import load_pipeline,models
    from st_jepa_guidance import STGuidance
    p=read(batch/'experiment.json');scene=next(s for s in p['scenes'] if s['line_1based']==line)
    for f,h in p['source_hashes'].items():assert sha(ROOT/f)==h,f
    dest=batch/f'line_{line:04d}'/'st_jepa';dest.mkdir(parents=True,exist_ok=False)
    cfg=p['generation'];manifest=dict(status='loading',method='st-jepa-score-normalized-v1',config=cfg,
        physics=p['physics'],protocol_sha256=sha(batch/'experiment.json'),physical_gpu=int(os.environ['CUDA_VISIBLE_DEVICES']),
        started_at_utc=stamp(),samples=[])
    save(dest/'manifest.json',manifest)
    try:
        torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(.93)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        pipe=load_pipeline();enc=models();guide=STGuidance(pipe,enc,dest)
        assert len(pipe.tokenizer(scene['prompt']).input_ids)<=226
        torch.manual_seed(42);torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
        frames=pipe(prompt=scene['prompt'],height=cfg['height'],width=cfg['width'],num_frames=cfg['num_frames'],
            num_inference_steps=50,guidance_scale=6.,use_dynamic_cfg=True,generator=torch.Generator('cpu').manual_seed(42)).frames[0]
        torch.cuda.synchronize();elapsed=time.perf_counter()-start
        assert guide.index==50 and [r['step_index'] for r in guide.records]==[25,30,35,40,45]
        assert all(r['relative_correction_rms']<=.010001 for r in guide.records)
        assert all(not param.requires_grad and param.grad is None for model in [enc,pipe.vae,pipe.transformer,pipe.text_encoder] for param in model.parameters())
        save(dest/'guidance_summary.json',dict(updates=guide.records,completed_steps=50,
            native_corrected_history_verified=True,denoiser_backward=False,diffusion_rng_preserved_during_guidance=True))
        video=dest/'prompt_000_seed_42.mp4';export_to_video(frames,str(video),fps=8)
        save(dest/'video_validation.json',probe_video(video))
        sample=dict(file=video.name,prompt=scene['prompt'],seed=42,num_frames=len(frames),generation_seconds=elapsed,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),sha256=sha(video),guidance_steps=5)
        manifest.update(status='complete',samples=[sample],finished_at_utc=stamp())
    except BaseException as exc:
        manifest.update(status='failed',error=repr(exc),finished_at_utc=stamp());raise
    finally:save(dest/'manifest.json',manifest)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--batch',type=Path,required=True);parser.add_argument('--line',type=int,required=True);a=parser.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') in ['0','3'];main(a.batch.resolve(),a.line)
