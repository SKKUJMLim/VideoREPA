"""Single-GPU continuation of the frozen ST experiment; release GPU3 permanently."""
import argparse
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import time
from run_threeway_videophy import ROOT,PYTHON,read,save,sha,stamp,archive_partial
from run_st_jepa_full import verify,validate

def alive(pid,start_ticks):
    try:
        fields=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
        return fields[19]==str(start_ticks) and fields[0] not in ['Z','X']
    except FileNotFoundError:return False

def audit(out):
    protocol=verify(out)
    amendment=read(out/'gpu0_only_transition_20261204.json')
    for name,digest in amendment['runtime_source_hashes'].items():assert sha(ROOT/name)==digest,name
    assert sha(out/'experiment.json')==amendment['protocol_sha256']
    return protocol,amendment

def status(out,phase,**extra):
    save(out/'status.json',dict(state='running',phase=phase,physical_gpus=[0],total_videos=342,updated_at_utc=stamp(),**extra))

def handoff(out,protocol,amendment):
    if amendment.get('handoff_complete'):return
    pid=amendment['pids']['gpu0_video'];ticks=amendment['gpu0_video_start_ticks']
    count=sum(validate(out,s,protocol) is not None for s in protocol['scenes'])
    while alive(pid,ticks):
        status(out,'generation',completed_videos=count,active_line=amendment['active_gpu0_line'],
            handoff='Preserving the already-running GPU0 video',active_pid=pid)
        time.sleep(5)
    # Only the stopped, owned old dispatcher is retired. Its GPU child has
    # finished; killing this dispatcher releases the old GPU0 advisory lock.
    worker=amendment['pids']['gpu0_worker']
    if alive(worker,amendment['gpu0_worker_start_ticks']):
        args=Path(f'/proc/{worker}/cmdline').read_bytes()
        assert b'run_st_jepa_full.py' in args and b'worker' in args
        fields=Path(f'/proc/{worker}/stat').read_text().rsplit(')',1)[1].split()
        assert fields[0] in ['T','t'],'Unexpected active old dispatcher'
        os.kill(worker,signal.SIGKILL)
    amendment.update(handoff_complete=True,handoff_finished_at_utc=stamp(),state='gpu0_only_running')
    save(out/'gpu0_only_transition_20261204.json',amendment)

def child(out,script,python=PYTHON,args=(),log_name=None,on_tick=None):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',CUDA_DEVICE_ORDER='PCI_BUS_ID',
        PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false')
    target=out/(log_name or (Path(script).stem+'.log'));target.parent.mkdir(parents=True,exist_ok=True)
    with target.open('a') as stream:
        process=subprocess.Popen([str(python),'-u',str(ROOT/'inference/scripts'/script),*map(str,args)],
            cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            while process.poll() is None:
                if on_tick:on_tick(process.pid)
                time.sleep(5)
            if process.returncode:raise RuntimeError(f'{script} failed with exit{process.returncode}; see{target}')
        except BaseException:
            if process.poll() is None:os.killpg(process.pid,signal.SIGTERM);process.wait()
            raise

def generate(out):
    protocol,_=audit(out)
    completed={s['line_1based'] for s in protocol['scenes'] if validate(out,s,protocol)}
    with (ROOT.parent/'.gpu0-research.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for scene in protocol['scenes']:
            line=scene['line_1based']
            if line in completed:continue
            audit(out)
            folder=out/f'line_{line:04d}';folder.mkdir(exist_ok=True)
            while True:
                free=int(subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
                if free>=23500:break
                status(out,'waiting_for_gpu0_memory',completed_videos=len(completed),active_line=line,free_mib=free)
                time.sleep(20)
            archive_partial(folder/'st_jepa')
            def tick(pid):
                worker=dict(state='running',completed=len(completed),total=342,physical_gpu=0,
                    active_line=line,active_pid=pid,updated_at_utc=stamp())
                save(out/'generation_gpu0.json',worker)
                status(out,'generation',completed_videos=len(completed),active_line=line,workers=[worker])
            child(out,'run_st_jepa_video.py',args=['--batch',out,'--line',line],
                  log_name=f'line_{line:04d}/generation.log',on_tick=tick)
            assert validate(out,scene,protocol)
            completed.add(line)
        assert len(completed)==342
        save(out/'generation_gpu0.json',dict(state='complete',completed=342,total=342,physical_gpu=0,finished_at_utc=stamp()))

def run(out):
    with (out/'.batch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            protocol,amendment=audit(out);handoff(out,protocol,amendment)
            generate(out)
            for phase,script,python in [
                ('terminal_energy','score_st_jepa_gpu0.py',PYTHON),
                ('pc_sa','evaluate_st_jepa_pc_gpu0.py',ROOT/'T2V_videocon/bin/python'),
                ('analysis','analyze_st_jepa_gpu0.py',PYTHON),
                ('qualitative_artifacts','render_st_jepa_full.py',PYTHON)]:
                audit(out);status(out,phase,completed_videos=342)
                child(out,script,python,args=['--output',out])
            save(out/'status.json',dict(state='quantitative_complete_motion_review_pending',physical_gpus=[0],
                completed_videos=342,evaluated_prompts=332,finished_at_utc=stamp()))
        except BaseException as exc:
            save(out/'status.json',dict(state='failed',physical_gpus=[0],error=repr(exc),updated_at_utc=stamp()));raise

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--audit-only',action='store_true')
    a=parser.parse_args();out=a.output.resolve()
    if a.audit_only:
        p,_=audit(out);done=[s['line_1based'] for s in p['scenes'] if validate(out,s,p)]
        print(dict(completed=len(done),remaining=len(p['scenes'])-len(done),physical_gpus=[0]))
    else:run(out)
