"""One supervisor for outer exploration -> frozen KB -> GRPO -> comparisons.

The Student adapter is fixed during outer exploration. Validation is read-only;
test results never control training, curriculum, checkpoint or skill selection.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from uuid import uuid4

from .runtime import atomic_json, PROTOCOL
from .train_webshop import kb_fingerprint
from .train_outer_webshop import copy_kb_snapshot, runtime_kb_fingerprint


def run_command(command, log, *, runner=subprocess.run):
    command = list(command)
    for attempt in range(4):
        with Path(log).open('a+b') as stream:
            start = stream.tell()
            try:
                runner(command, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                       check=True, **({'env':dict(os.environ, SW_RL_DIVISOR=str(2**attempt))} if attempt else {}))
                return
            except subprocess.CalledProcessError:
                stream.seek(max(start, stream.tell() - 131072))
                tail = stream.read().lower()
                if attempt == 3 or not any(sig in tail for sig in (
                    b'cuda out of memory', b'cuda.outofmemoryerror', b'torch.outofmemoryerror')):
                    raise
                stage = Path(command[command.index('--output')+1])
                if command[1].endswith(('run_outer.sh', 'run_train.sh')) and stage.exists() and '--resume' not in command:
                    command.append('--resume')
                stream.write(f'\nCUDA OOM: retry {attempt+1}, batch divisor {2**(attempt+1)}\n'.encode())


def checked_outer_result(path):
    path = Path(path)
    summary = json.loads((path/'outer_summary.json').read_text())
    progress = json.loads((path/'progress.json').read_text())
    if progress.get('phase') != 'complete' or summary['completed_rounds'] != 8:
        raise ValueError('Outer stage must have completed all eight rounds')
    prefix = path/'kb_final/kb_post'
    if kb_fingerprint(prefix) != summary['final_kb_sha256']:
        raise ValueError('Final outer KB changed after completion')
    return summary, prefix


def training_command(config, manifest, kb, adapter, output, *, resume=False):
    command = ['bash','scripts/rl/run_train.sh','--config',str(config),'--manifest',str(manifest),
        '--kb-prefix',str(kb),'--init-adapter',str(adapter),'--output',str(output),
        '--learning-rate','4e-6','--max-new-tokens','384','--rollout-batch-size','12','--rollout-concurrency','14',
        '--rollout-max-batch-tokens','32000','--backward-micro-batch','3']
    if resume:
        command.append('--resume')
    return command


def checked_training_result(path, expected_rounds=8):
    path = Path(path)
    meta = json.loads((path/'run_config.json').read_text())
    marker = json.loads((path/f'checkpoints/round_{expected_rounds:03d}/complete.json').read_text())
    status = json.loads((path/'status.json').read_text())
    if (marker['completed_round'] != expected_rounds or marker['compatibility'] != meta['compatibility']
        or status.get('phase') != 'complete'):
        raise ValueError('GRPO did not complete the expected committed round and validation')
    from .validation import select_checkpoint, selection_panel
    from .data import validate_manifest
    manifest = json.loads(Path(meta['args']['manifest']).read_text())
    validate_manifest(manifest)
    if meta['manifest_sha256'] != manifest['manifest_sha256']:
        raise ValueError('Selection manifest differs from training')
    selected = select_checkpoint(path, range(2, expected_rounds+1, 2), selection_panel(path, manifest),
                                 meta['compatibility'])
    if (status.get('selected_round') != selected['selected_round'] or
            json.loads((path/'checkpoint_selection.json').read_text()) != selected):
        raise ValueError('Checkpoint selection changed after training')
    return meta, path/selected['adapter']


def run_pipeline(args):
    output = Path(args.output)
    state_path = output/'pipeline_status.json'
    if output.exists() and not args.resume:
        raise ValueError('Pipeline exists; use --resume to continue its journal')
    output.mkdir(parents=True, exist_ok=True)
    # Prevent two supervisors from writing the same stage/checkpoint concurrently.
    import fcntl
    lock = (output/'pipeline.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    identity = {'outer_run':str(Path(args.outer_run).resolve()),
                'student_adapter':str(Path(args.student_adapter).resolve())}
    initial_kb = getattr(args, 'initial_kb', None)
    generation = getattr(args, 'generation', 2)
    if generation < 2:
        raise ValueError('generation must be at least 2')
    if initial_kb:
        identity['initial_kb'] = str(Path(initial_kb).resolve())
        identity['initial_kb_sha256'] = kb_fingerprint(initial_kb)
    if generation != 2:
        identity['generation'] = generation
    config_path = output/'pipeline_config.json'
    if config_path.exists():
        config = json.loads(config_path.read_text())
        if config['identity'] != identity:
            raise ValueError('Resume points to different outer run or starting adapter')
    else:
        config = {'run_id':uuid4().hex,'identity':identity,'inner_rounds':8,
                  'validation_every':2,'max_new_tokens':384,'test_is_read_only':True}
        atomic_json(config_path, config)
    def phase(name, **extra):
        atomic_json(state_path, {'phase':name,'time':time.time(),'run_id':config['run_id'],**extra})
    try:
        outer = Path(args.outer_run)
        resume_outer = args.resume and (outer/'outer_status.json').exists() and not (outer/'outer_summary.json').exists()
        if not outer.exists() or resume_outer:
            phase('outer_exploration')
            run_command(['bash','scripts/rl/run_outer.sh','--student-adapter',args.student_adapter,
                         '--output',str(outer)] + (['--kb-prefix',initial_kb] if initial_kb else []) + (['--resume'] if resume_outer else []), output/'outer.log')
        summary, final_prefix = checked_outer_result(outer)
        outer_meta = json.loads((outer/'run_config.json').read_text())
        if Path(outer_meta['args']['student_adapter']).resolve() != Path(args.student_adapter).resolve():
            raise ValueError('Outer stage used a different Student adapter')
        if initial_kb and kb_fingerprint(outer/'kb_initial/kb_post') != identity['initial_kb_sha256']:
            raise ValueError('Outer stage started from a different skill library')
        manifest = outer_meta['args']['manifest']
        if outer_meta.get('protocol') != f"{PROTOCOL}_outer_paired_v2" or outer_meta.get('smoke'):
            raise ValueError('Joint training requires the full two-stage outer admission protocol')
        new_kb = output/'frozen_kb_new/kb_post'
        old_kb = output/'frozen_kb_old/kb_post'
        if not Path(str(new_kb)+'_code.py').exists():
            copy_kb_snapshot(final_prefix, new_kb)
            copy_kb_snapshot(outer/'kb_initial/kb_post', old_kb)
        if kb_fingerprint(new_kb) != summary['final_kb_sha256']:
            raise ValueError('Frozen pipeline KB differs from final outer KB')
        if generation < 5 and runtime_kb_fingerprint(old_kb) == runtime_kb_fingerprint(new_kb):
            phase('complete', training_skipped=True, reason='no_verified_skill_change',
                  selected_adapter=str(args.student_adapter), kb_prefix=str(old_kb))
            return
        train_config = output/'stage3_config.json'
        if not train_config.exists():
            cfg = json.loads(Path('configs/rl/joint_webshop.json').read_text())
            cfg['schedule_offset'] = (generation - 2) * cfg['inner_rounds']
            if generation >= 5:
                from .joint_curriculum import plan
                cfg['joint_plan'] = plan(json.loads(Path(manifest).read_text()), cfg, args.student_adapter)
                cfg['schedule_offset'] = 0
            atomic_json(train_config, cfg)
        # Keep the training run at logs/ top level so the existing dashboard
        # and remote synchronizer discover checkpoints, metrics and rollouts.
        training = output.parent/(output.name+'_grpo')
        phase('grpo_training', training_run=str(training), total_rounds=8)
        if not (training/'status.json').exists() or json.loads((training/'status.json').read_text()).get('phase') != 'complete':
            run_command(training_command(train_config, manifest, new_kb, args.student_adapter, training,
                resume=(training/'run_config.json').exists()), output/'training.log')
        meta, trained = checked_training_result(training)
        if generation >= 5 and not (training/'next_topics.json').exists():
            import asyncio
            from .joint_curriculum import review
            from skillweaver.lm import LM
            try:
                asyncio.run(review(training, json.loads(Path(manifest).read_text()), LM('deepseek-chat')))
            except Exception as error:
                atomic_json(output/'review_error.json', dict(error=type(error).__name__))
        results = {}
        # All three groups run only after the fixed eight-round training schedule.
        # Copy adapters under explicit comparison provenance, without weakening
        # eval_webshop's adapter ownership/contract checks.
        before_old, before_new, after_new = (f'pi{generation-1}_old_kb',f'pi{generation-1}_new_kb',f'pi{generation}_new_kb')
        for name, kb, adapter in [(before_old,old_kb,Path(args.student_adapter)),
                                  (before_new,new_kb,Path(args.student_adapter)),
                                  (after_new,new_kb,trained)]:
            phase('final_evaluation', group=name, training_run=str(training))
            source = output/'evaluation_sources'/name
            source.mkdir(parents=True, exist_ok=True)
            copied = source/'adapter'
            if copied.exists() and kb_fingerprint(copied/'adapter') != kb_fingerprint(adapter/'adapter'):
                raise ValueError('Cached evaluation adapter differs from selected policy')
            if not copied.exists():
                shutil.copytree(adapter, copied)
            contract = {**meta['evaluation_contract'],'kb_sha256':kb_fingerprint(kb)}
            group_meta = {'run_id':config['run_id']+':'+name,'evaluation_contract':contract,
                'provenance':{'type':'frozen_comparison','training_run_id':meta['run_id'],
                              'outer_run_id':outer_meta['run_id'],'source_adapter':str(adapter)}}
            atomic_json(source/'run_config.json', group_meta)
            destination = output/'final_evaluation'/name
            cached = destination/'summary.json'
            if cached.exists():
                result = json.loads(cached.read_text())
                if result.get('evaluation_contract') != contract or result.get('source_run_id') != group_meta['run_id']:
                    raise ValueError('Existing final evaluation has different provenance')
            else:
                run_command(['bash','scripts/rl/run_eval.sh','--manifest',manifest,
                    '--kb-prefix',str(kb),'--adapter',str(copied),'--compare-run',str(source),
                    '--output',str(destination),'--max-new-tokens','384','--eval-batch-size','12',
                    '--eval-concurrency','12','--eval-max-batch-tokens','32000'],output/(name+'.log'))
                result = json.loads(cached.read_text())
            results[name] = {k:result[k] for k in ('num_tasks','avg_reward','success_rate','avg_steps')}
        if len({r['num_tasks'] for r in results.values()}) != 1 or not results[before_old]['num_tasks']:
            raise ValueError('Final comparison task counts differ or are empty')
        atomic_json(output/'comparison.json', {'groups':results,'test_note':'Previously analyzed test set; retrospective comparison, never used for selection',
            'skill_gain':results[before_new]['avg_reward']-results[before_old]['avg_reward'],
            'adaptation_gain':results[after_new]['avg_reward']-results[before_new]['avg_reward']})
        phase('complete', training_run=str(training), selected_adapter=str(trained), kb_prefix=str(new_kb))
    except BaseException as error:
        phase('failed',error=f'{type(error).__name__}: {error}')
        raise
    finally:
        lock.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--outer-run',required=True)
    parser.add_argument('--student-adapter',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--initial-kb',help='Frozen library inherited from the preceding joint cycle')
    parser.add_argument('--generation',type=int,default=2,help='Index of the resulting Student, e.g. 3 for pi2 -> pi3')
    run_pipeline(parser.parse_args())

if __name__=='__main__': main()
