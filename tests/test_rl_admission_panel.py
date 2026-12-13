import unittest
import tempfile
import json
from pathlib import Path
from skillweaver.rl.train_outer_webshop import admission_panel, evaluate_candidate
from dashboard.data_loader import _pipeline_labels


class PanelTests(unittest.IsolatedAsyncioTestCase):
    async def test_panel(self):
        ids = [str(i) for i in range(80)]
        panel = admission_panel(ids)
        self.assertEqual(panel, admission_panel(ids[::-1]))
        self.assertEqual(len(set(panel)), 72)
        tasks = [dict(task_id=i, goal_options=[]) for i in panel]
        seen = []

        async def evaluate(batch):
            seen.append(len(batch))
            rows = [dict(task_id=t['task_id'], reward=0., success=False, tool_usage={},
                         decision_steps=1, r_opt=0.) for t in batch]
            return rows, [dict(r, reward=1., success=True) for r in rows]

        result, _, _ = await evaluate_candidate(tasks[24:48], tasks, [], evaluate)
        self.assertEqual(seen, [24, 48])
        self.assertEqual(set(result['task_ids']), set(panel))

    def test_pipeline_label(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            d = base/'rl_hierarchical_pi4'
            d.mkdir()
            (d/'pipeline_config.json').write_text(json.dumps({'identity':{'outer_run':'/remote/logs/rl_outer_pi3'}}))
            self.assertIn('pi4', _pipeline_labels(base)['rl_outer_pi3'])

    def test_inner_and_outer_use_same_panel(self):
        from skillweaver.rl.validation import selection_panel
        ids = list(range(80))
        with tempfile.TemporaryDirectory() as tmp:
            manifest = {"splits":{"train_feedback":ids}}
            self.assertEqual(selection_panel(tmp, manifest), admission_panel(ids))
            (Path(tmp)/'validation_panel.json').write_text('[1]')
            with self.assertRaises(ValueError):
                selection_panel(tmp, manifest)

    def test_probe_isolation(self):
        from skillweaver.rl.train_outer_webshop import student_evidence
        row = dict(task_id='train', reward=.2, reference_asin='secret', failure_summary='miss:opt')
        self.assertEqual(student_evidence([row],[row],['train'])['train'],
                         dict(reward=.2, failure_summary='miss:opt'))
        with self.assertRaises(ValueError):
            student_evidence([row],[row],['other'])

    def test_notes_do_not_affect_runtime(self):
        from skillweaver.knowledge_base.knowledge_base import skill_runtime_views
        src = 'async def prim_a(page):\n    """Read page.\n\nUsage log:\n    old"""\n    return 1'
        self.assertEqual(skill_runtime_views(src), skill_runtime_views(src.replace('old','new')))
        self.assertNotEqual(skill_runtime_views(src), skill_runtime_views(src.replace('Read','Visit')))

    async def test_late_small_gain(self):
        tasks = [dict(task_id=i,goal_options={}) for i in range(72)]
        async def evaluate(batch):
            rows = [dict(task_id=t['task_id'],reward=.5,tool_usage={},r_opt=0,decision_steps=1) for t in batch]
            return rows, [dict(r,reward=.501 if r['task_id']==66 else .5) for r in rows]
        result,_,_ = await evaluate_candidate(tasks[:24],tasks,['unused'],evaluate)
        self.assertTrue(result['accept'])
        self.assertLess(result['delta_reward'],.0001)

    async def test_synthesis_rejects_doc_only(self):
        from unittest.mock import AsyncMock, patch
        from skillweaver.knowledge_base.knowledge_base import KnowledgeBase
        src = 'async def prim_a(page):\n    """Read page."""\n    return 1'
        kb = KnowledgeBase()
        kb._apply(src,'initial')
        kb.mark_all_as_tested()
        lm = AsyncMock(return_value={'python_code':src.replace('Read','Visit')})
        with patch('skillweaver.knowledge_base.knowledge_base.check_code',return_value=[]):
            result = await kb.update(lm, dict(type='explore',task='read',student_probe=dict(reward=.2)),
                                     'history','test',enable_novelty_gate=False)
        self.assertEqual(result['candidate_code'],'')
        self.assertIn('Unchanged executable logic',result['static_violations'][0])
        self.assertIn('student_probe',result['procedures']['instructions'])

    def test_visible_correction_requires_observed_student_miss(self):
        from skillweaver.knowledge_base.knowledge_base import unsupported_doc_edits
        source = 'async def prim_a(page):\n    """Read page.\n\nUsage log:\n    old"""\n    return 1'
        visible = source.replace('Read', 'Visit')
        probe = dict(reward=.8, tool_usage={'prim_a':1})
        self.assertEqual(unsupported_doc_edits(source,visible,probe), [])
        self.assertEqual(unsupported_doc_edits(source,source.replace('old','new'),probe), ['prim_a'])
        self.assertEqual(unsupported_doc_edits(source,visible,dict(probe,reward=1)), ['prim_a'])
        self.assertEqual(unsupported_doc_edits(source,visible,dict(probe,tool_usage={})), ['prim_a'])
