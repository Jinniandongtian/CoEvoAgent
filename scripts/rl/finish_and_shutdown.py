"""One-shot final evaluation supervisor and independent idle-GPU watchdog."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time


def write(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2) + '\n')
    temp.replace(path)


def shutdown(folder, reason):
    write(folder / 'shutdown_reason.json', {'time': time.time(), 'reason': reason})
    os.sync()
    # AutoDL's instance shutdown command; do not use a generic container poweroff.
    subprocess.run(['/bin/bash', '/usr/bin/shutdown'], check=True, timeout=60)


def utilization():
    result = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu',
                             '--format=csv,noheader,nounits'], capture_output=True,
                            text=True, check=True, timeout=15)
    values = [int(line.strip()) for line in result.stdout.splitlines() if line.strip()]
    if not values:
        raise ValueError('No GPU utilization samples')
    return values


def watchdog(folder, idle_seconds):
    since = None
    while True:
        try:
            values = utilization()
            now = time.monotonic()
            since = (now if since is None else since) if all(v == 0 for v in values) else None
            elapsed = 0 if since is None else now - since
            write(folder / 'watchdog_status.json', {'time': time.time(), 'gpu': values,
                                                   'idle_seconds': elapsed, 'threshold': idle_seconds})
            if elapsed >= idle_seconds:
                shutdown(folder, f'GPU utilization stayed zero for {idle_seconds}s')
                return
        except Exception as error:
            # Missing samples are not evidence of zero utilization.
            since = None
            write(folder / 'watchdog_error.json', {'time': time.time(), 'error': str(error)})
        time.sleep(15)


def process_identity(pid):
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        return None if fields[0] == 'Z' else fields[19]  # field 22: process start time
    except FileNotFoundError:
        return None


def evaluation_command(root, run, meta, output, adapter=None):
    contract = meta['evaluation_contract']
    cmd = ['bash', str(root / 'scripts/rl/run_eval.sh'), '--compare-run', str(run),
           '--manifest', meta['args']['manifest'], '--output', str(output)]
    for key in ('model_path', 'precision', 'split', 'seed', 'max_steps', 'max_context',
                'max_new_tokens', 'temperature', 'retrieval_mode'):
        cmd += ['--' + key.replace('_', '-'), str(contract[key])]
    cmd += ['--base-url', meta['args']['base_url']]
    if adapter:
        cmd += ['--adapter', str(adapter)]
    return cmd


def pipeline(root, run, folder, pid):
    identity = process_identity(pid)
    if identity is None:
        raise RuntimeError('Training process is absent at supervisor startup')
    while process_identity(pid) == identity:
        write(folder / 'pipeline_status.json', {'phase': 'waiting_for_training', 'pid': pid, 'time': time.time()})
        time.sleep(15)
    meta = json.loads((run / 'run_config.json').read_text())
    checkpoint = run / 'checkpoints/round_020'
    marker = json.loads((checkpoint / 'complete.json').read_text())
    if marker['completed_round'] != 20 or marker['compatibility'] != meta['compatibility']:
        raise RuntimeError('Training exited without a compatible committed round 20')
    summaries = {}
    for name, adapter in [('base', None), ('trained', checkpoint / 'adapter')]:
        output = folder / name
        write(folder / 'pipeline_status.json', {'phase': 'evaluating_' + name, 'time': time.time()})
        with (folder / (name + '.log')).open('w') as log:
            subprocess.run(evaluation_command(root, run, meta, output, adapter),
                           cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True)
        summaries[name] = json.loads((output / 'summary.json').read_text())
    a, b = summaries['base'], summaries['trained']
    if a['num_tasks'] != b['num_tasks'] or not a['num_tasks']:
        raise RuntimeError('Evaluation task counts differ or are empty')
    comparison = {'source_run_id': meta['run_id'], 'num_tasks': a['num_tasks'],
                  'evaluation_contract': meta['evaluation_contract']}
    for metric in ('avg_reward', 'success_rate', 'avg_steps', 'avg_time_s'):
        comparison[metric] = {'base': a[metric], 'trained': b[metric], 'delta': b[metric] - a[metric]}
    write(folder / 'comparison.json', comparison)
    write(folder / 'pipeline_status.json', {'phase': 'complete', 'time': time.time()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['pipeline', 'watchdog'])
    parser.add_argument('--run', required=True)
    parser.add_argument('--training-pid', type=int)
    parser.add_argument('--idle-seconds', type=int, default=600)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    run = Path(args.run).resolve()
    folder = run / 'final_evaluation'
    folder.mkdir(exist_ok=True)
    lock = (folder / (args.mode + '.lock')).open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if args.mode == 'watchdog':
        watchdog(folder, args.idle_seconds)
    else:
        reason = 'Training and both final evaluations completed'
        try:
            pipeline(root, run, folder, args.training_pid)
        except BaseException as error:
            reason = f'Pipeline failed: {type(error).__name__}: {error}'
            write(folder / 'pipeline_status.json', {'phase': 'failed', 'error': reason, 'time': time.time()})
            raise
        finally:
            shutdown(folder, reason)


if __name__ == '__main__':
    main()
