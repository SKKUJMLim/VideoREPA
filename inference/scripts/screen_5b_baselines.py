"""Generate one-seed VideoPhy baselines for visual/physics review on GPU 0."""
import argparse
import fcntl
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from run_checked_comparison import ROOT, PYTHON, sha, write
from run_5b_diving_pilot import contact_sheet


def prepare(batch, lines):
    from transformers import AutoTokenizer
    detailed = ROOT/'inference/videophy_detailed.txt'
    short = ROOT/'inference/videophy.txt'
    prompts, captions = detailed.read_text().splitlines(), short.read_text().splitlines()
    if len(prompts) != len(captions) or len(set(lines)) != len(lines):
        raise ValueError('Ambiguous prompt mapping or duplicate lines')
    config = json.loads((ROOT/'inference/configs/cogvideox_5b_baseline.json').read_text())
    tokenizer = AutoTokenizer.from_pretrained(ROOT/config['model_path']/'tokenizer', local_files_only=True)
    scenes = []
    for line in lines:
        if not 1 <= line <= len(prompts) or line in (135,322):
            raise ValueError(f'Invalid or user-excluded source line: {line}')
        prompt = prompts[line-1]
        count = len(tokenizer(prompt).input_ids)
        if count > 226:
            raise ValueError(f'Prompt would be truncated: line {line}')
        scenes.append(dict(line_1based=line, caption=captions[line-1], prompt=prompt,
                           tokens=count, prompt_sha256=__import__('hashlib').sha256(prompt.encode()).hexdigest()))
    batch.mkdir(parents=True, exist_ok=False)
    (batch/'prompts.txt').write_text('\n'.join(s['prompt'] for s in scenes)+'\n')
    config.update(prompts_file=str(batch/'prompts.txt'),prompt_protocol='videophy_detailed_exact_screening',seeds=[42])
    write(batch/'baseline_config.json',config)
    sources = ['inference/cogvideox_baseline.py','inference/scripts/screen_5b_baselines.py',
               'inference/scripts/run_5b_diving_pilot.py','inference/scripts/compare_bounce_pair.py',
               'inference/scripts/run_checked_comparison.py']
    write(batch/'experiment.json',dict(created_utc=datetime.now(timezone.utc).isoformat(),
        purpose='Find visually natural baseline outputs with identifiable physical violations before guidance.',
        generator='CogVideoX-5B',physical_gpu=0,seed=42,gpu_memory_fraction=.75,scenes=scenes,
        source_files={str(p.relative_to(ROOT)):sha(p) for p in (detailed,short)},
        source_hashes={p:sha(ROOT/p) for p in sources},
        file_hashes={p.name:sha(p) for p in batch.iterdir()},
        review_policy=['Do not select by sensitivity energy.',
            'Rate visual naturalness separately from physical plausibility.',
            'Prompt noncompliance alone is not a physical violation.',
            'Record event frames and visible evidence; abstain if camera motion, occlusion or missing events prevent judgment.',
            'Keep natural physically plausible outputs as preservation controls.',
            'One seed per prompt; selected development examples, not a benchmark.']))


def run(batch):
    exp = json.loads((batch/'experiment.json').read_text())
    for group in ('source_hashes','source_files'):
        for name,digest in exp[group].items():
            if sha(ROOT/name) != digest: raise ValueError(f'Pinned source changed: {name}')
    for name,digest in exp['file_hashes'].items():
        if sha(batch/name) != digest: raise ValueError(f'Pinned input changed: {name}')
    state_path = batch/'status.json'
    if state_path.exists(): raise FileExistsError('Run already started; inspect before retrying')
    status = dict(physical_gpu=0,completed_videos=0,total_videos=len(exp['scenes']))
    def update(state, **fields):
        status.update(state=state,updated_utc=datetime.now(timezone.utc).isoformat(),**fields)
        write(state_path,status)
        print(json.dumps(status),flush=True)
    child = None
    try:
        with (ROOT.parent/'.gpu0-research.lock').open('a') as lock:
            update('waiting_for_project_lock')
            fcntl.flock(lock,fcntl.LOCK_EX)
            env = dict(os.environ,CUDA_VISIBLE_DEVICES='0',CUDA_DEVICE_ORDER='PCI_BUS_ID',
                       OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false')
            for index,scene in enumerate(exp['scenes'],1):
                if (batch/'STOP_AFTER_CURRENT').exists():
                    update('stopped_after_review',active_scene=None)
                    return
                while True:
                    free = int(subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=memory.free',
                        '--format=csv,noheader,nounits'],text=True).strip())
                    if free >= 18*1024: break
                    update('waiting_for_memory',free_mib=free)
                    time.sleep(15)
                output = batch/f'scene_{index:02d}'/'baseline'
                cmd = [str(PYTHON),'-u',str(ROOT/'inference/cogvideox_baseline.py'),'--config',str(batch/'baseline_config.json'),
                       '--prompt',scene['prompt'],'--method','baseline','--device','cuda:0',
                       '--gpu-memory-fraction',str(exp['gpu_memory_fraction']),'--offload','model','--output-dir',str(output)]
                with (batch/f'scene_{index:02d}.log').open('x') as log:
                    child = subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,pass_fds=(lock.fileno(),))
                    update('generating',active_scene=index,caption=scene['caption'],child_pid=child.pid)
                    code = child.wait()
                child = None
                if code: raise RuntimeError(f'Generation failed for scene {index}')
                contact_sheet(output)
                update('generated',completed_videos=index,child_pid=None)
        update('complete',active_scene=None)
    except BaseException as exc:
        if child is not None and child.poll() is None:
            child.terminate()
            child.wait(timeout=30)
        update('failed',error=repr(exc),child_pid=None)
        raise


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('prepare','run'))
    p.add_argument('--batch',type=Path,required=True)
    p.add_argument('--lines',type=int,nargs='+',default=[308,100,10,65])
    args = p.parse_args()
    batch = args.batch.resolve()
    if args.stage == 'prepare': prepare(batch,args.lines)
    else: run(batch)
