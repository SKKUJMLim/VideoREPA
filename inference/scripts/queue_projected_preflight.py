"""Run a frozen native projected-energy audit only after the pilot completes.

The CPU-only waiter never acquires the GPU lock while the pilot is running.
A failed/stopped incomplete pilot leaves this follow-up unexecuted. Native
preflight itself takes GPU3's lock nonblockingly; no experiment is interrupted.
"""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import time
from run_threeway_videophy import ROOT, read, save, sha, stamp, verify_protocol


def process_identity(pid):
    try:
        raw = Path(f'/proc/{pid}/stat').read_text()
        fields = raw[raw.rfind(')')+2:].split()
        if fields[0] == 'Z': return None
        return dict(pid=pid, start_ticks=fields[19], boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip())
    except FileNotFoundError:
        return None


def readiness(status, driver_alive):
    if status.get('state') == 'failed':
        raise RuntimeError('Pilot failed; native follow-up remains unexecuted')
    if driver_alive:
        return False
    if status.get('state') != 'complete' or status.get('completed_videos') != 32 or status.get('completed_scenes') != 8:
        raise RuntimeError('Pilot driver stopped without complete32-video/8-scene evidence')
    return True


def main(out):
    protocol = read(out/'protocol.json')
    status = dict(state='waiting_for_pilot', created_at_utc=stamp(), child_pid=None)
    with (out/'.queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (out/'status.json').exists() and read(out/'status.json').get('state') in ('complete','running_native_audit','failed'):
            raise RuntimeError('Review existing terminal/running follow-up before restarting')
        try:
            pilot = Path(protocol['pilot'])
            while True:
                actual = process_identity(protocol['driver_identity']['pid'])
                pilot_status = read(pilot/'status.json')
                live = actual == protocol['driver_identity']
                ready = readiness(pilot_status, live)
                status.update(updated_at_utc=stamp(), pilot_process_live=live,
                    pilot_completed_scenes=pilot_status.get('completed_scenes'),
                    pilot_completed_videos=pilot_status.get('completed_videos'))
                save(out/'status.json',status)
                if ready: break
                time.sleep(50)
            for path, digest in protocol['input_sha256'].items():
                if sha(path) != digest: raise RuntimeError('Frozen follow-up input changed: '+path)
            p = read(pilot/'experiment.json'); verify_protocol(pilot,p)
            from run_jepa_strength_gpu3 import validate_condition, VARIANTS
            for scene in p['scenes']:
                folder = pilot/f'line_{scene["line_1based"]:04d}'
                summary = read(folder/'summary.json')
                if summary.get('state') != 'complete' or len(summary['conditions']) != 4:
                    raise RuntimeError('Missing complete pilot comparison')
                for variant in VARIANTS:
                    if validate_condition(folder/variant,scene,variant,p) is None:
                        raise RuntimeError('Missing completed pilot video')
                if read(folder/'evaluation/videocon/status.json').get('state') != 'complete':
                    raise RuntimeError('Missing completed pilot PC/SA evaluation')
            env = dict(os.environ, CUDA_VISIBLE_DEVICES='3', CUDA_DEVICE_ORDER='PCI_BUS_ID',
                OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4')
            with (out/'native.log').open('a') as log:
                child = subprocess.Popen(protocol['command'], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                status.update(state='running_native_audit', child_pid=child.pid, updated_at_utc=stamp())
                save(out/'status.json',status)
                code = child.wait()
            status.update(child_pid=None, returncode=code)
            if code: raise RuntimeError(f'Native audit failed with exit{code}; see native.log')
            result = read(out/'native/summary.json')
            if result.get('state') != 'passed': raise RuntimeError('Native audit did not pass')
            status.update(state='complete', finished_at_utc=stamp(), native_summary=str(out/'native/summary.json'))
        except BaseException as exc:
            status.update(state='failed', error=repr(exc), updated_at_utc=stamp())
            raise
        finally:
            save(out/'status.json',status)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    main(parser.parse_args().output.resolve())
