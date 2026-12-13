import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('finish', Path(__file__).resolve().parents[1] / 'scripts/rl/finish_and_shutdown.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class FinishTests(unittest.TestCase):
    def test_shutdown_runs_autodl_wrapper_through_bash(self):
        with tempfile.TemporaryDirectory() as temp:
            with patch.object(m.os, 'sync'), patch.object(m.subprocess, 'run') as execute:
                m.shutdown(Path(temp), 'finished')
                execute.assert_called_once_with(['/bin/bash', '/usr/bin/shutdown'], check=True, timeout=60)
                self.assertEqual(json.loads((Path(temp)/'shutdown_reason.json').read_text())['reason'], 'finished')

    def test_watchdog_resets_on_activity_and_waits_full_interval(self):
        with tempfile.TemporaryDirectory() as temp:
            # Zero for 300s, activity resets, then a complete 600s interval.
            with patch.object(m, 'utilization', side_effect=[[0], [0], [1], [0], [0]]), patch.object(m.time, 'monotonic', side_effect=[0, 300, 301, 302, 902]), patch.object(m.time, 'sleep'), patch.object(m, 'shutdown') as stop:
                m.watchdog(Path(temp), 600)
                stop.assert_called_once()

    def test_missing_gpu_sample_resets_timer(self):
        with tempfile.TemporaryDirectory() as temp:
            with patch.object(m, 'utilization', side_effect=[[0], RuntimeError('sample failed'), [0], [0]]), patch.object(m.time, 'monotonic', side_effect=[0, 700, 1300]), patch.object(m.time, 'sleep'), patch.object(m, 'shutdown') as stop:
                m.watchdog(Path(temp), 600)
                stop.assert_called_once()

    def test_pipeline_requires_committed_round_twenty(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            (run / 'run_config.json').write_text('{}')
            with patch.object(m, 'process_identity', side_effect=['start', None]), patch.object(m.subprocess, 'run') as execute:
                with self.assertRaises(FileNotFoundError):
                    m.pipeline(run, run, run, 123)
                execute.assert_not_called()

    def test_pipeline_runs_matched_evaluations_and_comparison(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            cp = run / 'checkpoints/round_020'
            cp.mkdir(parents=True)
            (cp / 'complete.json').write_text(json.dumps({'completed_round': 20, 'compatibility': 'hash'}))
            contract = {k: 1 for k in ('model_path','precision','split','seed','max_steps','max_context','max_new_tokens','temperature','retrieval_mode')}
            meta = {'run_id':'r', 'compatibility':'hash', 'args':{'manifest':'manifest','base_url':'localhost'}, 'evaluation_contract':contract}
            (run / 'run_config.json').write_text(json.dumps(meta))
            commands = []
            def execute(cmd, **kwargs):
                commands.append(cmd)
                out = Path(cmd[cmd.index('--output') + 1])
                out.mkdir()
                (out / 'summary.json').write_text(json.dumps({'num_tasks':50, 'avg_reward':.2 if len(commands)==1 else .4, 'success_rate':.1,'avg_steps':5,'avg_time_s':10}))
            with patch.object(m, 'process_identity', side_effect=['start',None]), patch.object(m.subprocess, 'run', side_effect=execute):
                m.pipeline(run, run, run, 123)
            self.assertNotIn('--adapter', commands[0])
            self.assertIn('--adapter', commands[1])
            self.assertAlmostEqual(json.loads((run/'comparison.json').read_text())['avg_reward']['delta'], .2)


if __name__ == '__main__':
    unittest.main()
