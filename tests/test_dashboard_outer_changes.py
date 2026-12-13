import json
from pathlib import Path
import tempfile
import unittest

from dashboard.data_loader import _outer_change_history, _outer_skill_diff, _collect_round_metrics


class OuterChangesTests(unittest.TestCase):
    def test_skipped_outer_evaluation_is_missing_not_zero_and_informative_is_inapplicable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'curriculum_bandit.json').write_text('{}')
            (root/'feedback_rounds.json').write_text(json.dumps([
                {'round':1,'short_circuited':True,'accepted':False,'before_mean_reward':None},
                {'round':2,'short_circuited':False,'accepted':False,'before_mean_reward':0.0}]))
            for i in (1,2):
                rd=root/f'round_{i:03d}';rd.mkdir()
                (rd/'metrics.json').write_text(json.dumps({'round':i,'mean_reward':0,'groups':1,'informative_groups':0,'trajectories':20}))
            skipped, zero = _collect_round_metrics(root)
            self.assertIsNone(skipped['mean_reward'])
            self.assertEqual(skipped['trajectories'],0)
            self.assertEqual(skipped['evaluation_status'],'skipped_no_change')
            self.assertIsNone(zero['informative_rate'])
            self.assertEqual(zero['mean_reward'],0.0)
            self.assertEqual(skipped['chart_exclusion_reason'],'no_skill_change')
            self.assertEqual(zero['chart_exclusion_reason'],'not_committed')
            (root/'curriculum_bandit.json').unlink()
            self.assertEqual(_collect_round_metrics(root)[0]['informative_rate'],0)

    def test_inner_information_rate_reads_counts_and_preserves_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for i,counts in enumerate([{'informative_groups':3,'groups':8},
                                       {'informative_groups':0,'groups':8},
                                       {},{'informative_groups':0,'groups':0}],1):
                rd=root/f'round_{i:03d}';rd.mkdir()
                (rd/'metrics.json').write_text(json.dumps({'round':i,'mean_reward':0.5,**counts}))
            rows=_collect_round_metrics(root)
            self.assertEqual([r['informative_rate'] for r in rows],[0.375,0.0,None,None])
            self.assertTrue(all(r['chart_exclusion_reason'] is None for r in rows))

    def write_snapshot(self, prefix, code):
        path = Path(str(prefix) + '_code.py')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(code)

    def test_distinguishes_documentation_implementation_and_addition(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp)/'a', Path(tmp)/'b'
            self.write_snapshot(a, 'def one():\n    """old"""\n    return 1\ndef two():\n    return 2\n')
            self.write_snapshot(b, 'def one():\n    """new"""\n    return 1\ndef two():\n    return 3\ndef three():\n    return 4\n')
            diff = _outer_skill_diff(a,b)
            self.assertEqual({x['name']:x['kind'] for x in diff['items']},
                             {'one':'documentation','two':'implementation','three':'added'})
            self.assertIn('+    """new"""',diff['items'][0]['diff'])
            self.assertFalse(_outer_skill_diff(a,Path(tmp)/'missing')['available'])

    def test_rollback_does_not_become_next_baseline_and_pending_is_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            self.write_snapshot(root/'kb_initial/kb_post','def s():\n    return 1\n')
            self.write_snapshot(root/'round_001/sandbox_explore/iter_0/kb_post','def s():\n    return 2\n')
            self.write_snapshot(root/'round_002/sandbox_explore/iter_0/kb_post','def s():\n    return 1\n')
            self.write_snapshot(root/'round_002/kb_committed/kb_post','def s():\n    return 1\n')
            self.write_snapshot(root/'round_003/sandbox_explore/iter_2/kb_post','def s():\n    return 3\n')
            self.write_snapshot(root/'round_003/sandbox_explore/iter_10/kb_post','def s():\n    return 4\n')
            history,pending=_outer_change_history(root,[{'round':1,'accepted':False},{'round':2,'accepted':True}],{'round':3})
            self.assertEqual(history[0]['skill_changes']['items'][0]['kind'],'implementation')
            self.assertEqual(history[1]['skill_changes']['items'],[])
            self.assertEqual(pending['round'],3)
            self.assertIn('+    return 4',pending['skill_changes']['items'][0]['diff'])
