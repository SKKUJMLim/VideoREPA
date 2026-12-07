"""GPU3 direction-study PC/SA evaluation after all generation; four development prompts only."""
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


def await_generation(out):
    dest=out/'videocon';dest.mkdir(exist_ok=True)
    while True:
        state=read(out/'status.json')
        if state['state']=='generation_complete_review_pending':return
        if state['state'] in ['failed','finished_with_failures']:
            save(dest/'status.json',dict(state='blocked_by_generation_failure',generation_status=state))
            raise RuntimeError('Generation has failed jobs; do not silently evaluate a subset')
        save(dest/'status.json',dict(state='waiting_for_generation',completed_videos=state.get('completed'),updated_at_utc=stamp()))
        time.sleep(20)


def summarize(out,protocol,full,results):
    import statistics
    selected={s['line_1based'] for s in protocol['scenes']}
    rows=[]
    for old in full['historical_rows']:
        if int(old['line']) in selected and old['method'] in ['cogvideox','videorepa']:
            assert sha(old['video'])==old['video_sha256']
            rows.append(dict(line=int(old['line']),method=old['method'],pc=float(old['pc']),sa=float(old['sa']),video=old['video'],video_sha256=old['video_sha256'],source='historical_same_evaluator'))
    grouped={}
    for r in results:
        if r['control']:continue
        key=(r['line'],r['method'])
        row=grouped.setdefault(key,dict(line=r['line'],method=r['method'],video=r['video'],video_sha256=r['video_sha256'],source='current_evaluation'))
        row[r['metric']]=r['score']
    rows+=list(grouped.values())
    summaries=[]
    for method in sorted({r['method'] for r in rows}):
        items=[r for r in rows if r['method']==method]
        assert len(items)==4 and {r['line'] for r in items}==selected
        summary=dict(method=method,n=4,mean_pc=statistics.mean(r['pc'] for r in items),mean_sa=statistics.mean(r['sa'] for r in items))
        for ref in ['cogvideox','matched_raw_1pct_5']:
            controls={r['line']:r for r in rows if r['method']==ref}
            summary['versus_'+ref]={
                'mean_delta_pc':statistics.mean(r['pc']-controls[r['line']]['pc'] for r in items),
                'mean_delta_sa':statistics.mean(r['sa']-controls[r['line']]['sa'] for r in items),
                'pc_up':sum(r['pc']>controls[r['line']]['pc'] for r in items),
                'pc_down':sum(r['pc']<controls[r['line']]['pc'] for r in items),
                'both_up':sum(r['pc']>controls[r['line']]['pc'] and r['sa']>controls[r['line']]['sa'] for r in items)}
        summaries.append(summary)
    save(out/'videocon/paired_analysis.json',dict(rows=rows,summaries=summaries,
         study='Four development prompts, one seed; descriptive comparison only, not confirmatory generalization.',
         motion_review='pending',automatic_change_to_full_generation=False))
    with (out/'videocon/scores_by_video.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['line','method','pc','sa','video','video_sha256','source']);writer.writeheader();writer.writerows(rows)


def main(out):
    await_generation(out)
    import torch,numpy as np
    import evaluate_videocon_pc as ev
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='3'
    p=read(out/'experiment.json')
    full=read(ROOT/'runs/5b-st-jepa-score-full-20261203/experiment.json')
    for source,digest in p['source_hashes'].items():assert sha(ROOT/source)==digest,source
    scenes=p['scenes'];assert len(scenes)==4
    assert not ({s['line_1based'] for s in scenes}&set(full['reserved_validation_lines']))
    records=[];inputs=[];templates=runpy.run_path(str(ROOT/'evaluation/videophy/utils/constants.py'))
    for scene in scenes:
        line=scene['line_1based']
        paths=[('matched_raw_1pct_5',Path(p['matched_control'])/f'line_{line:04d}'/'poststate01_steps5')]
        paths += [(c['name'],out/f'line_{line:04d}'/c['name']) for c in p['conditions']]
        for method,folder in paths:
            m=read(folder/'manifest.json');assert m['status']=='complete'
            video=folder/'video.mp4';assert sha(video)==m['video_sha256']
            assert m['prompt']==scene['prompt'] and m['seed']==42
            for metric in ['pc','sa']:
                records.append(dict(line=line,method=method,metric=metric,video=str(video),video_sha256=m['video_sha256'],control=False))
                inputs.append(dict(videopath=str(video),caption=templates['PROMPT_PHYSICS'] if metric=='pc' else templates['PROMPT_VTA'].format(caption=scene['caption'])))
    # Fixed repeated historical control confirms evaluator and preprocessing parity.
    control=next(r for r in full['historical_rows'] if int(r['line'])==1 and r['method']=='cogvideox')
    scene=next(s for s in full['scenes'] if s['line_1based']==1);assert sha(control['video'])==control['video_sha256']
    for metric in ['pc','sa']:
        records.append(dict(line=1,metric=metric,video=control['video'],video_sha256=control['video_sha256'],control=True,expected=float(control[metric])))
        inputs.append(dict(videopath=control['video'],caption=templates['PROMPT_PHYSICS'] if metric=='pc' else templates['PROMPT_VTA'].format(caption=scene['caption'])))
    dest=out/'videocon';dest.mkdir(exist_ok=True);(dest/'records').mkdir(exist_ok=True)
    with (dest/'inputs.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['videopath','caption']);w.writeheader();w.writerows(inputs)
    status=dict(state='waiting_for_gpu3',completed=0,total=len(records));save(dest/'status.json',status)
    with (ROOT.parent/'.gpu3-research.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        try:
            import subprocess
            while int(subprocess.check_output(['nvidia-smi','-i','3','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())<23500:
                status.update(state='waiting_for_gpu3_memory',updated_at_utc=stamp());save(dest/'status.json',status);time.sleep(20)
            torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(.90)
            torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
            checkpoint=ROOT/'ckpt/videocon-physics';meta=(checkpoint/'.cache/huggingface/download/pytorch_model.bin.metadata').read_text().splitlines()
            assert meta[0]==full['analysis_protocol']['pc_revision']
            tokenizer=ev.LlamaTokenizer.from_pretrained(checkpoint,local_files_only=True)
            processor=ev.MplugOwlProcessor(ev.MplugOwlImageProcessor.from_pretrained(checkpoint,local_files_only=True),tokenizer)
            dataset=ev.MultiModalDataset(str(dest/'inputs.csv'),tokenizer,processor,max_length=256,loss_objective='sequential')
            yes=tokenizer.encode('Yes',add_special_tokens=False);no=tokenizer.encode('No',add_special_tokens=False);assert len(yes)==len(no)==1
            model,loading=ev.MplugOwlForConditionalGeneration.from_pretrained(checkpoint,torch_dtype=torch.bfloat16,local_files_only=True,output_loading_info=True)
            assert not any(loading[k] for k in ['missing_keys','mismatched_keys','error_msgs'])
            model.eval().requires_grad_(False).to('cuda');weight_sha=sha(checkpoint/'pytorch_model.bin');assert weight_sha==meta[1]
            save(dest/'provenance.json',dict(revision=meta[0],checkpoint_sha256=weight_sha,loading=loading,protocol_sha256=sha(out/'experiment.json'),physical_gpu=3,frames=32,dtype='bfloat16',source_sha256=sha(Path(__file__))))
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
            save(dest/'scores.json',results);summarize(out,p,full,results);status.update(state='complete',finished_at_utc=stamp())
        except BaseException as e:status.update(state='failed',error=repr(e));raise
        finally:save(dest/'status.json',status)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();main(a.output.resolve())
