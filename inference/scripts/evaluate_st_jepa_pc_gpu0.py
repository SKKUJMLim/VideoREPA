# GPU0-only runtime adapter,2026-12-04; frozen original retained.
"""Pinned VideoCon evaluation, resumable per record, using only nonreserved332 clips."""
import argparse
import csv
import fcntl
import os
from pathlib import Path
import random
import runpy
import sys
import time
ROOT=Path(__file__).resolve().parents[2]
from run_threeway_videophy import read,save,sha,stamp


def main(out):
    import torch,numpy as np
    import evaluate_videocon_pc as ev
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='0'
    p=read(out/'experiment.json');scenes=[s for s in p['scenes'] if s['line_1based'] in p['eval_lines']]
    assert len(scenes)==332 and not ({s['line_1based'] for s in scenes}&set(p['reserved_validation_lines']))
    records=[];inputs=[];templates=runpy.run_path(str(ROOT/'evaluation/videophy/utils/constants.py'))
    for scene in scenes:
        line=scene['line_1based'];folder=out/f'line_{line:04d}'/'st_jepa';m=read(folder/'manifest.json');assert m['status']=='complete'
        sample=m['samples'][0];video=folder/sample['file'];assert sha(video)==sample['sha256']
        for metric in ['pc','sa']:
            records.append(dict(line=line,metric=metric,video=str(video),video_sha256=sample['sha256'],control=False))
            inputs.append(dict(videopath=str(video),caption=templates['PROMPT_PHYSICS'] if metric=='pc' else templates['PROMPT_VTA'].format(caption=scene['caption'])))
    # Fixed repeated historical control confirms evaluator and preprocessing parity.
    control=next(r for r in p['historical_rows'] if int(r['line'])==1 and r['method']=='cogvideox')
    scene=next(s for s in scenes if s['line_1based']==1);assert sha(control['video'])==control['video_sha256']
    for metric in ['pc','sa']:
        records.append(dict(line=1,metric=metric,video=control['video'],video_sha256=control['video_sha256'],control=True,expected=float(control[metric])))
        inputs.append(dict(videopath=control['video'],caption=templates['PROMPT_PHYSICS'] if metric=='pc' else templates['PROMPT_VTA'].format(caption=scene['caption'])))
    dest=out/'videocon';dest.mkdir(exist_ok=True);(dest/'records').mkdir(exist_ok=True)
    with (dest/'inputs.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['videopath','caption']);w.writeheader();w.writerows(inputs)
    status=dict(state='waiting_for_gpu0',completed=0,total=len(records));save(dest/'status.json',status)
    with (ROOT.parent/'.gpu0-research.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        try:
            torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(.90)
            torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
            checkpoint=ROOT/'ckpt/videocon-physics';meta=(checkpoint/'.cache/huggingface/download/pytorch_model.bin.metadata').read_text().splitlines()
            assert meta[0]==p['analysis_protocol']['pc_revision']
            tokenizer=ev.LlamaTokenizer.from_pretrained(checkpoint,local_files_only=True)
            processor=ev.MplugOwlProcessor(ev.MplugOwlImageProcessor.from_pretrained(checkpoint,local_files_only=True),tokenizer)
            dataset=ev.MultiModalDataset(str(dest/'inputs.csv'),tokenizer,processor,max_length=256,loss_objective='sequential')
            yes=tokenizer.encode('Yes',add_special_tokens=False);no=tokenizer.encode('No',add_special_tokens=False);assert len(yes)==len(no)==1
            model,loading=ev.MplugOwlForConditionalGeneration.from_pretrained(checkpoint,torch_dtype=torch.bfloat16,local_files_only=True,output_loading_info=True)
            assert not any(loading[k] for k in ['missing_keys','mismatched_keys','error_msgs'])
            model.eval().requires_grad_(False).to('cuda');weight_sha=sha(checkpoint/'pytorch_model.bin');assert weight_sha==meta[1]
            save(dest/'provenance.json',dict(revision=meta[0],checkpoint_sha256=weight_sha,loading=loading,protocol_sha256=sha(out/'experiment.json'),physical_gpu=0,frames=32,dtype='bfloat16',source_sha256=sha(Path(__file__))))
            results=[]
            with torch.inference_mode():
                for i,row in enumerate(records):
                    target=dest/'records'/f'{i:04d}.json'
                    if target.exists():
                        scored=read(target);assert scored['video_sha256']==row['video_sha256'] and scored['metric']==row['metric']
                    else:
                        random.seed(42);np.random.seed(42);torch.manual_seed(42)
                        item=dataset[i];assert item['text']['seq_length']<256
                        import hashlib
                        pixel_sha=hashlib.sha256(item['video'].numpy().tobytes()).hexdigest()
                        data=ev.batchify([item])
                        for k,v in data.items():
                            if torch.is_tensor(v):data[k]=(v.bfloat16() if v.dtype==torch.float32 else v).to('cuda')
                        start=time.perf_counter();output=model(**{k:data[k] for k in ['pixel_values','video_pixel_values','input_ids','num_images','num_videos','non_padding_mask','non_media_mask','prompt_mask']},labels=None)
                        scored=dict(**row,**ev.yes_score(output['logits'],data['input_ids'],tokenizer.pad_token_id,yes[0],no[0]),processed_video_sha256=pixel_sha,seconds=time.perf_counter()-start)
                        save(target,scored);del output,data,item
                    if row['control']:assert scored['score']==row['expected'],'Historical evaluator control differs'
                    results.append(scored);status.update(state='running',completed=len(results));save(dest/'status.json',status)
            for i in range(0,len(results),2):assert results[i]['processed_video_sha256']==results[i+1]['processed_video_sha256']
            save(dest/'scores.json',results);status.update(state='complete',finished_at_utc=stamp())
        except BaseException as e:status.update(state='failed',error=repr(e));raise
        finally:save(dest/'status.json',status)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();main(a.output.resolve())
