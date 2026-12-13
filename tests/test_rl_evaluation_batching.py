import asyncio
from contextlib import contextmanager
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from skillweaver.rl.evaluation_batching import run_evaluation_tasks
from skillweaver.rl.train_outer_webshop import evaluate_feedback_subset


class Policy:
    def __init__(self):
        self.steps = ['parent must remain untouched']
        self.active = 0
        self.rollout_batch_size = 12
        self.rollout_max_batch_tokens = 32000
        self.inference_stats = {}
    @contextmanager
    def track_trajectory(self):
        self.active += 1
        try:
            yield
        finally:
            self.active -= 1
    def new_trajectory(self):
        return SimpleNamespace(steps=[])


class EvaluationBatchTests(unittest.IsolatedAsyncioTestCase):
    async def test_bounded_concurrency_order_and_isolated_histories(self):
        policy = Policy()
        live = peak = 0
        views = []
        async def worker(task, view):
            nonlocal live, peak
            live += 1
            peak = max(peak, live)
            views.append(view)
            try:
                view.steps.append(task)
                await asyncio.sleep((8-task)*.002)
                self.assertEqual(view.steps, [task])
                return task
            finally:
                live -= 1
        rows = await run_evaluation_tasks(list(range(8)), policy, worker, concurrency=3)
        self.assertEqual(rows, list(range(8)))
        self.assertEqual(peak, 3)
        self.assertEqual(len({id(v) for v in views}), 8)
        self.assertEqual(policy.steps, ['parent must remain untouched'])
        self.assertEqual(policy.active, 0)

    async def test_failure_cancels_siblings_and_drains_cleanup(self):
        policy = Policy()
        cleaned = []
        entered = asyncio.Event()
        async def worker(task, view):
            try:
                if task == 0:
                    await entered.wait()
                    raise RuntimeError('transport failure')
                entered.set()
                await asyncio.sleep(60)
            finally:
                cleaned.append(task)
        with self.assertRaisesRegex(RuntimeError, 'transport failure'):
            await run_evaluation_tasks([0,1], policy, worker, concurrency=2)
        self.assertCountEqual(cleaned, [0,1])
        self.assertEqual(policy.active, 0)

    async def test_feedback_keeps_sessions_rewards_and_step_counts_separate(self):
        policy = Policy()
        session_tasks = {}
        closed = []
        live = peak = 0
        class Response:
            def __init__(self, data): self.data=data
            def raise_for_status(self): pass
            def json(self): return self.data
        def post(url, cookies, params, **kwargs):
            session_tasks[cookies['webshop_session']] = params['task_id']
            return Response({})
        def get(url, cookies, **kwargs):
            tid=session_tasks[cookies['webshop_session']]
            return Response({'task_id':tid, 'reward_breakdown':{'reward':int(tid)/10}})
        async def browser(*args, storage_state, **kwargs):
            nonlocal live, peak
            live += 1
            peak=max(peak,live)
            sid=storage_state['cookies'][0]['value']
            async def close():
                nonlocal live
                live -= 1
                closed.append(sid)
            return SimpleNamespace(sid=sid, close=close)
        async def attempt(browser, view, task, *, task_id, **kwargs):
            view.steps.extend([{}]*int(task_id))
            await asyncio.sleep(.02)
            return [], []
        tasks=[{'task_id':str(i),'instruction_text':'Find item','goal_options':{}} for i in (1,2,3)]
        with tempfile.TemporaryDirectory() as temp:
            with patch('requests.post',side_effect=post), patch('requests.get',side_effect=get), patch('skillweaver.environment.make_browser',side_effect=browser), patch('skillweaver.attempt_task.attempt_task',side_effect=attempt):
                rows=await evaluate_feedback_subset(None,None,policy,None,tasks,base_url='http://localhost',out_dir=Path(temp),max_steps=12,concurrency=2)
            self.assertEqual([r['decision_steps'] for r in rows],[1,2,3])
            self.assertEqual([r['reward'] for r in rows],[.1,.2,.3])
            self.assertEqual(peak,2)
            self.assertEqual(len(set(closed)),3)
            progress=json.loads((Path(temp)/'progress.json').read_text())
            self.assertEqual((progress['completed'],progress['total']),(3,3))
        self.assertEqual(policy.steps,['parent must remain untouched'])
