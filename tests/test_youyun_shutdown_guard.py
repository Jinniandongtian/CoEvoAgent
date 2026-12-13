import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

spec=importlib.util.spec_from_file_location('guard',Path(__file__).resolve().parents[1]/'scripts/rl/youyun_shutdown_guard.py')
guard=importlib.util.module_from_spec(spec);spec.loader.exec_module(guard)

class GuardTests(unittest.TestCase):
    def test_platform_driver_checks_identity_and_handles_released_ip(self):
        from scripts.rl.compshare_power import get_instance
        from unittest.mock import Mock
        cfg={'region':'r','zone':'z','instance_id':'target','expected_ip':'1.2.3.4'}
        api=Mock()
        row={'UHostId':'target','Zone':'z','State':'Running','IPSet':[{'IP':'1.2.3.4'}]}
        api.invoke.return_value={'UHostSet':[row]}
        self.assertEqual(get_instance(api,cfg),row)
        api.invoke.return_value={'UHostSet':[{**row,'IPSet':[]}]}
        with self.assertRaises(ValueError):get_instance(api,cfg)
        api.invoke.return_value={'UHostSet':[{**row,'State':'Stopped','IPSet':[]}]}
        self.assertEqual(get_instance(api,cfg)['State'],'Stopped')
        api.invoke.return_value={'UHostSet':[{**row,'UHostId':'other'}]}
        with self.assertRaises(ValueError):get_instance(api,cfg)
    def test_completion_failure_exit_and_exact_idle_threshold(self):
        self.assertEqual(guard.trigger_reason('complete',True,0),'pipeline_complete')
        self.assertEqual(guard.trigger_reason('failed',True,0),'pipeline_failed')
        self.assertEqual(guard.trigger_reason('grpo_training',False,0),'pipeline_process_exited')
        self.assertIsNone(guard.trigger_reason('outer_exploration',True,599))
        self.assertIsNone(guard.trigger_reason('outer_exploration',True,3600,1199))
        self.assertIsNone(guard.trigger_reason('outer_exploration',True,1199,3600))
        self.assertEqual(guard.trigger_reason('outer_exploration',True,1200,1200),'gpu_idle_and_no_log_progress_for_1200_seconds')
        self.assertIsNone(guard.trigger_reason('outer_exploration',True,3600,0))
    def test_log_progress_resets_timer_but_guard_heartbeat_does_not(self):
        import tempfile
        with tempfile.TemporaryDirectory() as temp:
            run=Path(temp)
            log=run/'outer.log';log.write_text('step 1')
            before=guard.progress_signature(run)
            self.assertEqual(guard.progress_clock(before,before,10,100),10)
            (run/'shutdown_guard_supervisor.log').write_text('heartbeat')
            self.assertEqual(guard.progress_signature(run),before)
            log.write_text('step 1\nstep 2')
            after=guard.progress_signature(run)
            self.assertNotEqual(before,after)
            self.assertEqual(guard.progress_clock(after,before,10,100),100)
            self.assertEqual(guard.progress_clock([],[],10,100),100)
    def test_stop_success_is_not_confirmation(self):
        with patch.object(guard,'command',side_effect=['RUNNING','','STOPPING']):
            self.assertFalse(guard.request_stop({'status_command':['status'],'stop_command':['stop']}))
        with patch.object(guard,'command',return_value='STOPPED') as cmd:
            self.assertTrue(guard.request_stop({'status_command':['status'],'stop_command':['stop']}))
            cmd.assert_called_once_with(['status'])
