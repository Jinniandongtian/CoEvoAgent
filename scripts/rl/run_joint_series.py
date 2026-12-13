"""Sequential joint cycles, inheriting only the selected adapter and committed KB."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import time
from skillweaver.rl.runtime import atomic_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--start', type=int, default=5)
    parser.add_argument('--count', type=int, default=2)
    args = parser.parse_args()
    if args.start < 5 or args.count < 1:
        parser.error('Expected start >= 5 and positive count')
    end = args.start + args.count - 1
    root = Path(f'logs/rl_series_pi{args.start}_pi{end}')
    root.mkdir(exist_ok=True)
    lock = (root/'series.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    def phase(value):
        atomic_json(root/'pipeline_status.json',dict(phase=value,generation=g,last=end,time=time.time()))
    for g in range(args.start, end+1):
        try:
            prev = Path(f'logs/rl_hierarchical_pi{g-1}_mean_v1')
            state = json.loads((prev/'pipeline_status.json').read_text())
            if state['phase'] != 'complete':
                raise RuntimeError('Previous generation incomplete')
            out = Path(f'logs/rl_hierarchical_pi{g}_mean_v1')
            outer = Path(f'logs/rl_outer_pi{g-1}_mean_v1')
            phase('running')
            if (out/'comparison.json').exists() and json.loads((out/'pipeline_status.json').read_text())['phase']=='complete':
                continue
            cmd = ['bash','scripts/rl/run_hierarchical.sh','--generation',str(g),
                   '--student-adapter',state['selected_adapter'],'--initial-kb',state['kb_prefix'],
                   '--outer-run',str(outer),'--output',str(out)]
            if out.exists():
                cmd.append('--resume')
            with open(str(out)+'.log','ab') as log:
                process = subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
                with (root/f'pi{g}.log').open('a') as progress:
                    last = None
                    while process.poll() is None:
                        stamps = [p.stat().st_mtime_ns for p in out.glob('*.log')]
                        stamp = max(stamps,default=0)
                        if stamp != last:
                            print(time.time(),stamp,file=progress,flush=True)
                            last = stamp
                        time.sleep(10)
                if process.returncode or not (out/'comparison.json').exists():
                    raise RuntimeError(f'Cycle {g} incomplete')
        except Exception:
            phase('failed')
            raise
    phase('complete')


if __name__ == '__main__':
    main()
