import asyncio
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch
import requests

from skillweaver.rl.runtime import atomic_json, committed_checkpoints, retry_infrastructure, opened_item_stats, verify_live_dataset
from skillweaver.rl.local_policy import ContextBudgetError, PolicyOutputError


class RuntimeTests(unittest.IsolatedAsyncioTestCase):
    async def test_retries_transport_but_not_context_or_policy_errors(self):
        calls = []
        async def operation(index):
            calls.append(index)
            if index == 0:
                raise requests.ConnectionError("offline")
            return {"reward": 0.5}
        async def no_wait(_): pass
        with patch("skillweaver.rl.runtime.asyncio.sleep", new=no_wait):
            self.assertEqual((await retry_infrastructure(operation))["reward"], 0.5)
        self.assertEqual(calls, [0, 1])
        for cls in (ContextBudgetError, PolicyOutputError):
            calls.clear()
            async def fatal(index):
                calls.append(index)
                raise cls("bad")
            with self.assertRaises(cls):
                await retry_infrastructure(fatal)
            self.assertEqual(calls, [0])

    def test_atomic_json_survives_serialization_error(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "result.json"
            atomic_json(path, {"ok": True})
            with self.assertRaises(ValueError): atomic_json(path, {"reward": float("nan")})
            self.assertEqual(json.loads(path.read_text()), {"ok": True})
            self.assertEqual(len(list(Path(d).iterdir())), 1)

    def test_opened_asins_deduplicate_and_expand_partial_batch(self):
        def receipt(status, url):
            return {"output": {"status": status, "url": url}, "exception": None}
        actions = [{"tool_results": [
            {"name": "prim_open_search_result", "execution_result": receipt("opened", "/item/B000000001?q=x")},
            {"name": "prim_open_search_result", "execution_result": receipt("opened", "/item/B000000001")},
            {"name": "prim_open_search_result", "execution_result": receipt("not_found", "/item/B000000003")},
            {"name": "run_skill_sequence", "execution_result": {"output": {"steps": [
                {"skill_name": "prim_open_search_result", "result": receipt("opened", "/item/B000000002")},
                {"skill_name": "prim_open_search_result", "result": {"exception": "timeout", "output": None}}
            ]}}}
        ]}]
        self.assertEqual(opened_item_stats(actions), {"open_attempts": 5, "items_opened": 2,
                         "opened_asins": ["B000000001", "B000000002"]})

    def test_live_dataset_drift_rejected(self):
        from test_rl_protocol import fixture
        tasks, manifest = fixture()
        class Response:
            def __init__(self, tasks): self.tasks = tasks
            def raise_for_status(self): pass
            def json(self): return {"tasks": self.tasks}
        with patch("requests.get", side_effect=[Response(tasks[:302]), Response(tasks[302:])]):
            verify_live_dataset("http://test", manifest)
        tasks[0]["instruction_text"] += " changed"
        with patch("requests.get", side_effect=[Response(tasks[:302]), Response(tasks[302:])]):
            with self.assertRaises(ValueError): verify_live_dataset("http://test", manifest)

    def test_dashboard_does_not_mix_runs_or_contracts(self):
        from dashboard import data_loader as dl
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            cfg = {"run_id": "wanted", "evaluation_contract": {"max_steps": 12}}
            for name, identity, contract in [("eval_rl_good", "wanted", {"max_steps": 12}),
                    ("eval_rl_foreign", "other", {"max_steps": 12}),
                    ("eval_rl_budget", "wanted", {"max_steps": 99}),
                    ("eval_rl_legacy", None, None)]:
                atomic_json(root / name / "summary.json", {"details": [], "source_run_id": identity,
                    "evaluation_contract": contract})
            with patch.object(dl, "LOGS_DIR", root):
                rows = dl._find_matching_rl_evals("any", run_config=cfg)
            self.assertEqual([r["name"] for r in rows], ["eval_rl_good"])


try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "torch required")
class CheckpointTests(unittest.TestCase):
    def test_round_commit_restores_optimizer_rng_and_ignores_partial_write(self):
        from skillweaver.rl.checkpoint import save_checkpoint, restore_checkpoint
        class Model(torch.nn.Module):
            def __init__(self): super().__init__(); self.layer = torch.nn.Linear(2, 2)
            def save_pretrained(self, path):
                path.mkdir()
                atomic_json(path / "adapter_config.json", {})
                torch.save(self.state_dict(), path / "weights.pt")
        with tempfile.TemporaryDirectory() as d:
            model = Model()
            opt = torch.optim.AdamW(model.parameters(), lr=0.001)
            scaler = torch.cuda.amp.GradScaler(enabled=False)
            model.layer(torch.ones(1, 2)).sum().backward(); opt.step(); opt.zero_grad()
            with patch("torch.cuda.get_rng_state_all", return_value=[]), patch("torch.cuda.set_rng_state_all"):
                path = save_checkpoint(d, 0, model, opt, scaler, "same")
                expected = (random.random(), torch.rand(3))
                opt.param_groups[0]["lr"] = 99
                restore_checkpoint(path, opt, scaler)
                self.assertEqual(opt.param_groups[0]["lr"], 0.001)
                self.assertEqual(random.random(), expected[0])
                self.assertTrue(torch.equal(torch.rand(3), expected[1]))
            stage = Path(d) / "checkpoints" / ".writing-broken"
            stage.mkdir()
            self.assertEqual(committed_checkpoints(d, "same"), [(0, path)])
            with self.assertRaises(ValueError): committed_checkpoints(d, "different")

    def test_action_boundary_finishes_rows_independently_without_eos(self):
        from skillweaver.rl.local_policy import action_stopping_criteria
        class Tokenizer:
            def decode(self, ids, **kwargs):
                return ''.join({1:'{"name":"x",', 2:'"arguments":{}}', 3:' ', 0:''}[i] for i in ids)
        criterion = action_stopping_criteria(Tokenizer(), 1, 2, "cpu")
        flags = criterion(torch.tensor([[0, 1, 2], [0, 1, 3]]), None)
        self.assertEqual(flags.tolist(), [True, False])
        self.assertEqual(criterion.lengths, [2, None])
        flags = criterion(torch.tensor([[0, 1, 2, 0], [0, 1, 3, 2]]), None)
        self.assertEqual(flags.tolist(), [True, True])
        self.assertEqual(criterion.lengths, [2, 3])

class ForkTests(unittest.TestCase):
    def test_fork_preserves_checkpoints_and_relabels_compatibility(self):
        from skillweaver.rl.fork_run import fork
        from skillweaver.rl.runtime import PROTOCOL
        with tempfile.TemporaryDirectory() as d:
            src, dst = Path(d)/'source', Path(d)/'fork'
            meta = {'run_id':'parent', 'protocol':PROTOCOL, 'compatibility':'old', 'config':{},
                    'manifest_sha256':'manifest', 'kb_sha256':'kb', 'evaluation_contract':{'max_new_tokens':192},
                    'args':{'max_new_tokens':192,'rollout_batch_size':12,'rollout_concurrency':14,
                            'backward_micro_batch':3,'output':str(src),'resume':False,'base_url':'x'}}
            atomic_json(src/'run_config.json',meta)
            for i in range(2):
                p=src/'checkpoints'/f'round_{i:03d}'
                atomic_json(p/'adapter'/'adapter_config.json',{})
                (p/'training_state.pt').write_bytes(b'original')
                atomic_json(p/'complete.json',{'completed_round':i,'compatibility':'old','metrics':{'round':i} if i else None})
            new=fork(src,dst,round_id=1,max_new_tokens=384,rollout_batch_size=4,rollout_concurrency=4,backward_micro_batch=1)
            self.assertEqual(new['lineage']['source_round'],1)
            self.assertEqual(new['evaluation_contract']['max_new_tokens'],384)
            self.assertEqual(len(committed_checkpoints(dst,new['compatibility'])),2)
            self.assertEqual((dst/'checkpoints/round_001/training_state.pt').read_bytes(),b'original')
            self.assertEqual(json.loads((src/'checkpoints/round_001/complete.json').read_text())['compatibility'],'old')
