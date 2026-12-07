"""Finish the in-flight old GPU0 worker, then run the migrated research pilot.

Retire only the obsolete parent, while holding its shared GPU lock and after
checking it has no living children. Never signal an active generation worker.
"""
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import time

from run_threeway_videophy import ROOT, PYTHON, read, save, sha, stamp, verify_protocol, complete_sample
from queue_projected_preflight import process_identity

TRANSITION = ROOT/'runs/gpu-reallocation-20261127'
OLD = ROOT/'runs/5b-threeway-videophy-20261126'
PILOT = ROOT/'runs/5b-jepa-strength-gpu0-20261127'
NATIVE = ROOT/'runs/5b-projected-native-gpu0-20261127'
PARENT = 1473515


def living_children(pid):
    paths = Path(f'/proc/{pid}/task').glob('*/children')
    children = set()
    for path in paths:
        try:
            children.update(int(v) for v in path.read_text().split())
        except FileNotFoundError:
            pass
    return [child for child in children if process_identity(child) is not None]


def retire_old_parent():
    expected = next(p for p in read(TRANSITION/'transition.json')['parents'] if p['pid']==PARENT)
    raw = expected['proc_stat']
    expected_start = raw[raw.rfind(')')+2:].split()[19]
    while True:
        with (ROOT.parent/'.gpu0-research.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            identity = process_identity(PARENT)
            if identity is not None:
                if identity['start_ticks'] != expected_start:
                    raise RuntimeError('Old parent PID was reused; no signal sent')
                if living_children(PARENT):
                    # A separately locking evaluator may be waiting; let it finish.
                    fcntl.flock(lock, fcntl.LOCK_UN)
                    time.sleep(5)
                    continue
            p = read(OLD/'experiment.json')
            scene = next(s for s in p['scenes'] if s['line_1based']==13)
            if complete_sample(OLD/'line_0013/physical_guidance',scene['prompt']) is None:
                raise RuntimeError('In-flight coffee guidance did not finish successfully')
            if identity is not None:
                os.kill(PARENT,signal.SIGKILL)
                for _ in range(100):
                    if process_identity(PARENT) is None:
                        break
                    time.sleep(.05)
                else:
                    raise RuntimeError('Old driver did not terminate')
            old_status = read(OLD/'status.json')
            save(OLD/'status_before_gpu_reassignment.json',old_status)
            old_status.update(state='superseded_by_user_gpu_allocation',child_pid=None,
                updated_at_utc=stamp(),continuation=str(PILOT),dataset_continuation=str(ROOT/'runs/5b-videophy-pair-gpu3-20261127'))
            save(OLD/'status.json',old_status)
            return


def main():
    status_path=TRANSITION/'research_status.json'
    with (TRANSITION/'.research_queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if status_path.exists():
            raise RuntimeError('Existing continuation record; inspect before restarting')
        status=dict(state='waiting_for_current_gpu0_worker',physical_gpu=0,created_at_utc=stamp(),child_pid=None)
        save(status_path,status)
        try:
            retire_old_parent()
            p=read(PILOT/'experiment.json'); verify_protocol(PILOT,p)
            env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',CUDA_DEVICE_ORDER='PCI_BUS_ID',
                OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false')
            with (PILOT/'continuation_driver.log').open('a') as log:
                child=subprocess.Popen([str(PYTHON),'-u',str(ROOT/'inference/scripts/run_jepa_strength_gpu0.py'),
                    'run','--output',str(PILOT)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
                status.update(state='running_strength_continuation',child_pid=child.pid,updated_at_utc=stamp())
                save(status_path,status)
                code=child.wait()
            if code:
                raise RuntimeError(f'GPU0 pilot failed: exit{code}')
            final=read(PILOT/'status.json')
            if final['state']!='complete' or final['completed_videos']!=32 or final['completed_scenes']!=8:
                raise RuntimeError('Incomplete pilot; no native preflight')
            native=read(NATIVE/'protocol.json')
            for file,digest in native['input_sha256'].items():
                if sha(file)!=digest:
                    raise RuntimeError('Native preflight input drift: '+file)
            with (NATIVE/'native.log').open('a') as log:
                child=subprocess.Popen(native['command'],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
                status.update(state='running_projected_native_preflight',child_pid=child.pid,updated_at_utc=stamp())
                save(status_path,status)
                code=child.wait()
            if code or read(NATIVE/'native/summary.json').get('state')!='passed':
                raise RuntimeError('Native projected preflight did not pass')
            status.update(state='awaiting_method_analysis',child_pid=None,updated_at_utc=stamp(),
                note='Research remains ongoing. No global strength or energy promoted without visual/PC/SA analysis.')
        except BaseException as exc:
            status.update(state='failed',error=repr(exc),updated_at_utc=stamp())
            raise
        finally:
            save(status_path,status)


if __name__=='__main__':
    main()
