"""CPU waiter: launch the prepared GPU3 study only after full dataset success."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import time
from run_threeway_videophy import ROOT,PYTHON,read,save,sha,stamp,verify_protocol
from queue_projected_preflight import process_identity


def readiness(status,driver_live,lock_available):
    state=status.get('state')
    if state in ('failed','stopped_by_user','superseded_by_user_gpu_allocation'):
        raise RuntimeError('Predecessor failed/stopped; follow-up must not start')
    if state=='complete':
        if status.get('completed_videos')!=684 or status.get('completed_pairs')!=342 or status.get('child_pid') is not None:
            raise RuntimeError('Inconsistent dataset completion record')
        return not driver_live and lock_available
    if not driver_live:
        raise RuntimeError('Dataset driver exited without complete684/342 evidence')
    return False


def batch_lock_available(path):
    with path.open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return False
        return True


def prepare(out,pid):
    p=read(out/'experiment.json');identity=process_identity(pid)
    if identity is None:raise ValueError('Dataset driver is not running')
    cmd=Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0',b' ').decode()
    if 'run_videophy_pair_gpu3.py run' not in cmd:raise ValueError('Wrong predecessor process')
    save(out/'queue_protocol.json',dict(created_at_utc=stamp(),dataset=p['predecessor'],driver_identity=identity,
        dataset_command=cmd,study_protocol_sha256=sha(out/'experiment.json'),queue_source_sha256=sha(__file__),
        command=[str(PYTHON),'-u',str(ROOT/'inference/scripts/run_perturbation_frequency_gpu3.py'),'run','--output',str(out)],
        scope='Run one prepared8-scene frequency study after successful684-video dataset completion. No automatic retry or indefinite research loop.'))
    save(out/'queue_status.json',dict(state='prepared',created_at_utc=stamp(),child_pid=None))


def run(out):
    protocol=read(out/'queue_protocol.json');dataset=Path(protocol['dataset'])
    status=dict(state='waiting_for_dataset_completion',created_at_utc=stamp(),child_pid=None)
    with (out/'.queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if read(out/'queue_status.json').get('state')!='prepared':
            raise RuntimeError('Existing queue attempt; inspect before restarting')
        try:
            if sha(out/'experiment.json')!=protocol['study_protocol_sha256'] or sha(__file__)!=protocol['queue_source_sha256']:
                raise RuntimeError('Queue protocol/source changed')
            study=read(out/'experiment.json');verify_protocol(out,study)
            while True:
                parent=read(dataset/'status.json')
                live=process_identity(protocol['driver_identity']['pid'])==protocol['driver_identity']
                ready=readiness(parent,live,batch_lock_available(dataset/'.batch.lock'))
                status.update(updated_at_utc=stamp(),dataset_completed_videos=parent.get('completed_videos'),
                    dataset_total_videos=parent.get('total_videos'),dataset_completed_pairs=parent.get('completed_pairs'),dataset_driver_live=live)
                save(out/'queue_status.json',status)
                if ready:break
                time.sleep(50)
            if sha(out/'experiment.json')!=protocol['study_protocol_sha256']:raise RuntimeError('Study protocol changed while queued')
            verify_protocol(out,study)
            if sha(dataset/'experiment.json')!=study['predecessor_protocol_sha256']:raise RuntimeError('Dataset protocol changed')
            dp=read(dataset/'experiment.json');verify_protocol(dataset,dp)
            from run_videophy_pair_gpu3 import validate,VARIANTS
            checked=0
            # Integrity-only checks of bytes/manifests; never evaluate or visually
            # inspect reserved prompts for development decisions.
            for scene in dp['scenes']:
                for variant in VARIANTS:
                    if validate(dataset/f'line_{scene["line_1based"]:04d}'/variant,scene,variant,dp) is None:
                        raise RuntimeError('Missing completed dataset video')
                    checked+=1
            if checked!=684:raise RuntimeError('Wrong complete dataset size')
            save(out/'dataset_completion_admission.json',dict(verified_at_utc=stamp(),videos=checked,
                status=parent,source_protocol_sha256=sha(dataset/'experiment.json'),original_driver_inactive=True))
            env=dict(os.environ,CUDA_VISIBLE_DEVICES='3',CUDA_DEVICE_ORDER='PCI_BUS_ID',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
            with (out/'driver.log').open('a') as log:
                child=subprocess.Popen(protocol['command'],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
                status.update(state='running_frequency_study',child_pid=child.pid,updated_at_utc=stamp());save(out/'queue_status.json',status)
                code=child.wait()
            status.update(child_pid=None,returncode=code)
            if code or read(out/'status.json')['state']!='complete':raise RuntimeError('Frequency study failed; no automatic restart')
            status.update(state='complete',finished_at_utc=stamp(),visual_review_required=True)
        except BaseException as exc:
            status.update(state='failed',error=repr(exc),updated_at_utc=stamp());raise
        finally:save(out/'queue_status.json',status)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','run']);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--dataset-pid',type=int)
    args=parser.parse_args();out=args.output.resolve()
    if args.action=='prepare':prepare(out,args.dataset_pid)
    else:run(out)
