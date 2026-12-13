import asyncio
import importlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch
import numpy as np
from skillweaver.lm import _parse_json_lenient
from skillweaver.retrieval.hybrid_router import FastEmbedDenseBackend, SemanticModelUnavailableError
from skillweaver.knowledge_base.knowledge_base import KnowledgeBase
from skillweaver.rl.train_outer_webshop import validated_bootstrap_reuse

explore_module=importlib.import_module('skillweaver.explore')
outer_module=importlib.import_module('skillweaver.rl.train_outer_webshop')

class SemanticTests(unittest.TestCase):
    def test_raw_control_characters_in_codegen_json_are_preserved_as_text(self):
        raw='{"reasoning":"line one\nline two\tvalue", "python_code":"async def act(page):\n    return 1"}'
        value=_parse_json_lenient(raw)
        self.assertEqual(value['python_code'],'async def act(page):\n    return 1')
        self.assertEqual(_parse_json_lenient('```json\n'+raw+'\n```')['reasoning'],'line one\nline two\tvalue')
        self.assertEqual(_parse_json_lenient(raw+' trailing text'),value)
        with self.assertRaises(json.JSONDecodeError):_parse_json_lenient('{"python_code": "unterminated}')

    def test_missing_model_is_an_explicit_dependency_error(self):
        fake=SimpleNamespace(TextEmbedding=Mock(side_effect=ValueError('cache missing')))
        with patch.dict(sys.modules,{'fastembed':fake}):
            with self.assertRaisesRegex(SemanticModelUnavailableError,'prepare_semantic_models'):
                FastEmbedDenseBackend(cache_dir='/missing',local_files_only=True).embed_texts(['skill'])
        self.assertTrue(fake.TextEmbedding.call_args.kwargs['local_files_only'])
        self.assertEqual(fake.TextEmbedding.call_args.kwargs['providers'],['CPUExecutionProvider'])

    def test_existing_experiment_state_is_not_changed_on_rejected_start(self):
        with tempfile.TemporaryDirectory() as temp:
            progress=Path(temp)/'progress.json';progress.write_text('{"phase":"complete"}')
            async def failed(args):raise ValueError('output exists')
            with patch.object(outer_module,'run_outer',side_effect=failed),patch.object(sys,'argv',['outer','--output',temp]):
                with self.assertRaises(ValueError):outer_module.main()
            self.assertEqual(json.loads(progress.read_text()),{'phase':'complete'})

    def test_active_runtime_failure_is_recorded(self):
        with tempfile.TemporaryDirectory() as temp:
            progress=Path(temp)/'progress.json'
            async def failed(args):
                progress.write_text('{"phase":"explore","round":1}')
                raise RuntimeError('dependency broken')
            with patch.object(outer_module,'run_outer',side_effect=failed),patch.object(sys,'argv',['outer','--output',temp]):
                with self.assertRaises(RuntimeError):outer_module.main()
            self.assertEqual(json.loads(progress.read_text())['phase'],'failed')

    def test_bootstrap_reuse_rejects_contract_or_pool_changes(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            settings=dict(model_path='/model',student_adapter=None,precision='auto',max_steps=12,max_context=8192,max_new_tokens=384,retrieval_mode='bm25',seed=42,eval_batch_size=12,eval_concurrency=12,eval_batch_wait_s=.25,eval_max_batch_tokens=32000)
            (root/'run_config.json').write_text(json.dumps({'run_id':'old','manifest_sha256':'m','args':settings}))
            (root/'bootstrap_feedback.json').write_text(json.dumps({'kb_sha256':'kb','rows':[{'task_id':'t'}]}))
            manifest={'manifest_sha256':'m','splits':{'train_feedback':['t']}}
            self.assertEqual(validated_bootstrap_reuse(root,SimpleNamespace(**settings),manifest,'kb')['reused_from_run_id'],'old')
            with self.assertRaises(ValueError):validated_bootstrap_reuse(root,SimpleNamespace(**{**settings,'max_new_tokens':192}),manifest,'kb')
            with self.assertRaises(ValueError):validated_bootstrap_reuse(root,SimpleNamespace(**settings),{**manifest,'splits':{'train_feedback':['other']}},'kb')

class SemanticAsyncTests(unittest.IsolatedAsyncioTestCase):
    async def test_outer_preflight_fails_before_gpu_load_or_teacher_calls(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);prefix=root/'kb_post'
            Path(str(prefix)+'_code.py').write_text('async def prim_a(page): return 1')
            Path(str(prefix)+'_metadata.json').write_text('{"functions":{}}')
            args=SimpleNamespace(manifest='unused',base_url='http://localhost',output=str(root/'run'),resume=False,kb_prefix=str(prefix),discount=.85,exploration=.5,min_cluster_size=3,max_arms=6,model_path='/model',student_adapter=None,smoke=False,outer_rounds=8,explore_tasks_per_round=3,feedback_batch_size=20,seed=42)
            fake_torch=SimpleNamespace(manual_seed=Mock(),cuda=SimpleNamespace(is_available=lambda:False))
            with patch.dict(sys.modules,{'torch':fake_torch}),patch.object(outer_module,'load_manifest',return_value={'manifest_sha256':'m','counts':{}}),patch.object(outer_module,'select_tasks',return_value=[{'task_id':'t'}]),patch.object(outer_module,'verify_live_dataset'),patch.object(outer_module,'preflight_semantic_model',side_effect=SemanticModelUnavailableError('missing')),patch.object(outer_module,'load_policy') as load,patch('skillweaver.lm.LM') as teacher:
                with self.assertRaises(SemanticModelUnavailableError):await outer_module.run_outer(args)
                load.assert_not_called();teacher.assert_not_called()
            self.assertEqual(json.loads((root/'run/progress.json').read_text())['phase'],'preflight')

    async def test_generated_candidate_survives_gate_dependency_failure(self):
        code="async def prim_new(page):\n    return {'status':'ok'}\n"
        gate=SimpleNamespace(evaluate_module=Mock(side_effect=SemanticModelUnavailableError('missing')))
        with tempfile.TemporaryDirectory() as temp:
            with patch('skillweaver.knowledge_base.knowledge_base.check_code',return_value=[]):
                with self.assertRaises(SemanticModelUnavailableError):
                    await KnowledgeBase().update(AsyncMock(return_value={'python_code':code}),{'type':'explore','task':'x'},'trace','test',novelty_gate=gate,candidate_audit_dir=temp)
            self.assertEqual(next(Path(temp).glob('candidate_*.py')).read_text().strip(),code.strip())

    async def test_iteration_runtime_failure_propagates_without_negative_ledger_penalty(self):
        for error in [RuntimeError('API unavailable'),SemanticModelUnavailableError('missing')]:
            with tempfile.TemporaryDirectory() as temp:
                kb=SimpleNamespace(lock=asyncio.Lock(),get_untested_functions=lambda:[],save=Mock())
                tracing=SimpleNamespace(start=AsyncMock(),stop=AsyncMock())
                browser=SimpleNamespace(observe=AsyncMock(return_value=object()),context=SimpleNamespace(tracing=tracing))
                ledger=Mock()
                monitor=SimpleNamespace(token_usages=[],as_dict=lambda:{},reset=Mock())
                with patch.object(explore_module,'_choose_explore_task',AsyncMock(return_value=({}, {'type':'explore','task':'x'}))),patch.object(explore_module,'attempt_task',AsyncMock(side_effect=error)),patch.object(explore_module,'monitor',monitor):
                    with self.assertRaises(type(error)):
                        await explore_module._run_explore_iteration(temp,0,browser,None,None,None,kb,'test_probability:0.0',False,True,True,1,'http://localhost',negative_ledger=ledger,fail_on_runtime_error=True)
                ledger.record.assert_not_called()
                tracing.stop.assert_awaited_once()
                self.assertTrue((Path(temp)/'iter_0/error.txt').exists())

    async def test_exploration_failure_drains_pending_workers(self):
        entered=asyncio.Event();closed=[]
        async def work(index):
            try:
                if index==0:
                    await entered.wait();raise RuntimeError('fatal')
                entered.set();await asyncio.sleep(60)
            finally:closed.append(index)
        with self.assertRaises(RuntimeError):await explore_module._drain_exploration_batch([work(0),work(1)])
        self.assertCountEqual(closed,[0,1])
