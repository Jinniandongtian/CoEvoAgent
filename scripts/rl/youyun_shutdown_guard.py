"""Restartable shutdown guard. Requires an explicitly configured platform driver.

Driver JSON: stop_command / status_command are argv lists; status_command must
print exactly STOPPED once the *platform instance* is stopped. Never infer
power-off from an SSH disconnect or a successful stop-command exit code.
"""
import argparse
import json
from pathlib import Path
import subprocess
import time

from skillweaver.rl.runtime import atomic_json


def process_identity(pid):
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        return None if fields[0] == 'Z' else fields[19]
    except FileNotFoundError:
        return None


def trigger_reason(phase, process_alive, idle_elapsed, no_progress_elapsed=0, threshold=1200):
    if phase in {'complete','failed'}:
        return 'pipeline_' + phase
    if not process_alive:
        return 'pipeline_process_exited'
    if idle_elapsed >= threshold and no_progress_elapsed >= threshold:
        return 'gpu_idle_and_no_log_progress_for_1200_seconds'
    return None


def progress_signature(run):
    """Only experiment output counts; the guard's own heartbeat must not count."""
    paths=[run/'pipeline_status.json']
    paths += [p for p in run.glob('*.log') if not p.name.startswith('shutdown_guard')]
    signature=[]
    for path in sorted(paths):
        try:
            stat=path.stat()
            signature.append([path.name,stat.st_mtime_ns,stat.st_size])
        except FileNotFoundError:pass
    return signature


def progress_clock(signature, previous_signature, since, now):
    return now if not signature or signature != previous_signature or since is None else since


def command(argv):
    return subprocess.run(argv, capture_output=True, text=True, check=True, timeout=60).stdout.strip()


def request_stop(driver):
    # A retried stop is unnecessary if the platform already confirms stopped.
    if command(driver['status_command']) == 'STOPPED':
        return True
    command(driver['stop_command'])
    return command(driver['status_command']) == 'STOPPED'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True)
    parser.add_argument('--pid',required=True,type=int)
    parser.add_argument('--driver',help='Platform-specific stop/status command JSON')
    parser.add_argument('--observe-only',action='store_true')
    args=parser.parse_args()
    run=Path(args.run);folder=run/'shutdown_guard';folder.mkdir(exist_ok=True)
    import fcntl
    lock=(folder/'guard.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    marker=folder/'identity.json'
    identity=json.loads(marker.read_text()) if marker.exists() else {'pid':args.pid,'start':process_identity(args.pid),'container_start':process_identity(1)}
    if identity.get('container_start') != process_identity(1):
        # A later manually started container must not be shut down by an old job.
        return
    if (folder/'confirmed_stopped.json').exists():return
    driver=None
    if not args.observe_only:
        if not args.driver:
            raise ValueError('Cannot arm shutdown without a verified platform driver')
        driver=json.loads(Path(args.driver).read_text())
        for key in ['stop_command','status_command']:
            if not isinstance(driver.get(key),list) or not driver[key] or not all(isinstance(v,str) for v in driver[key]):
                raise ValueError('Driver commands must be nonempty argv lists')
        # Read-only credential/instance check before arming.
        if command(driver['status_command']) not in {'RUNNING','STOPPED','STOPPING'}:
            raise ValueError('Unknown platform instance status')
    if identity['pid'] != args.pid or identity['start'] is None:
        raise ValueError('Missing or inconsistent process identity')
    atomic_json(marker,identity)
    previous=json.loads((folder/'status.json').read_text()) if (folder/'status.json').exists() else {}
    if previous.get('policy_version') != 2:previous={}
    idle_since=previous.get('idle_since');attempts=previous.get('attempts',0)
    signature=previous.get('progress_signature')
    no_progress_since=previous.get('no_progress_since')
    while True:
        try:
            try:phase=json.loads((run/'pipeline_status.json').read_text()).get('phase')
            except (OSError,ValueError):phase='unknown'
            now=time.monotonic()
            current_signature=progress_signature(run)
            no_progress_since=progress_clock(current_signature,signature,no_progress_since,now)
            signature=current_signature
            stalled=now-no_progress_since
            try:
                values=[int(x.strip()) for x in command(['nvidia-smi','--query-gpu=utilization.gpu','--format=csv,noheader,nounits']).splitlines()]
                if not values:raise ValueError('No GPU samples')
                idle_since=(now if idle_since is None else idle_since) if all(x==0 for x in values) else None
            except Exception:
                # Failed sampling is not proof of zero GPU activity.
                idle_since=None;values=None
            elapsed=0 if idle_since is None else now-idle_since
            reason=trigger_reason(phase,process_identity(args.pid)==identity['start'],elapsed,stalled)
            atomic_json(folder/'status.json',{'time':time.time(),'armed':not args.observe_only,'phase':phase,
                'gpu':values,'idle_since':idle_since,'idle_seconds':elapsed,'threshold_seconds':1200,
                'no_progress_since':no_progress_since,'no_progress_seconds':stalled,
                'progress_signature':signature,'policy_version':2,'trigger':reason,'attempts':attempts})
            if reason and driver:
                attempts+=1
                atomic_json(folder/'shutdown_request.json',{'reason':reason,'attempts':attempts,'time':time.time()})
                if request_stop(driver):
                    atomic_json(folder/'confirmed_stopped.json',{'reason':reason,'time':time.time()})
                    return
        except Exception as error:
            atomic_json(folder/'error.json',{'time':time.time(),'error_type':type(error).__name__,
                'attempts':attempts,'retrying':True})
        time.sleep(15)

if __name__=='__main__':main()
