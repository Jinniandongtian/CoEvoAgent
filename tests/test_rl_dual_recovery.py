import asyncio
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch
from contextlib import nullcontext

from skillweaver.rl.hierarchical_pipeline import run_command
from skillweaver.rl.local_policy import LocalToolPolicy


class RecoveryTests(unittest.TestCase):
    def test_teacher(self):
        from skillweaver.knowledge_base.knowledge_base import KnowledgeBase
        async def check():
            kb = KnowledgeBase()
            lm = AsyncMock(side_effect=ValueError("Model JSON response missing required schema keys: ['python_code']"))
            result = await kb.update(lm, {"type":"explore","task":"search"}, "history", "test")
            self.assertFalse(result["procedures"]["successful"])
            self.assertEqual(result["candidate_code"], "")
            self.assertEqual(lm.await_count, 2)
            with self.assertRaisesRegex(ValueError, "config"):
                await kb.update(AsyncMock(side_effect=ValueError("config")), {"type":"explore","task":"search"}, "history", "test")
        asyncio.run(check())

    def test_retry(self):
        with TemporaryDirectory() as root:
            seen = []
            def run(cmd, stdout, **kwargs):
                seen.append((list(cmd), kwargs.get("env", {}).get("SW_RL_DIVISOR")))
                if len(seen) == 1:
                    stdout.write(b"CUDA out of memory")
                    stdout.flush()
                    raise subprocess.CalledProcessError(1, cmd)
            cmd = ["bash","scripts/rl/run_train.sh","--output",root]
            log = Path(root)/"train.log"
            run_command(cmd, log, runner=run)
            self.assertEqual(seen[1], (cmd+["--resume"], "2"))
            def crash(cmd, **kwargs):
                raise subprocess.CalledProcessError(1, cmd)
            with self.assertRaises(subprocess.CalledProcessError):
                run_command(cmd, log, runner=crash)

    def test_routing(self):
        policy = LocalToolPolicy(SimpleNamespace(_rl_peer=(object(), object())), object())
        self.assertEqual([policy.new_trajectory()._parent for _ in range(4)],
                         [policy, policy.peer, policy, policy.peer])

    def test_parallel_and_resume(self):
        import torch
        from skillweaver.rl.grpo import update_batch
        from skillweaver.rl.checkpoint import save_update, resume_update
        class Policy:
            peer = None
            def __init__(self, device):
                self.network = torch.nn.Module()
                self.network.lora_B = torch.nn.Parameter(torch.tensor([0.0], device=device))
            def logps(self, prompt, completion):
                return self.network.lora_B * prompt[0]
        cuda = torch.cuda.device_count() >= 2
        device = "cuda:0" if cuda else "cpu"
        single, dual = Policy(device), Policy(device)
        dual.peer = Policy("cuda:1" if cuda else "cpu")
        rows = [dict(steps=[dict(prompt_ids=[i],completion_ids=[2],old_logps=[0.],reference_logps=[0.])],
                     advantage=0.1) for i in (1,2,3)]
        for policy in (single, dual):
            opt = torch.optim.AdamW(policy.network.parameters())
            scaler = torch.cuda.amp.GradScaler(enabled=cuda)
            with nullcontext() if cuda else patch("torch.cuda.device", return_value=nullcontext()):
                result = update_batch(policy, opt, rows, scaler=scaler)
            self.assertAlmostEqual(result["grad_norm"], .2, places=5)
        with TemporaryDirectory() as root:
            path = Path(root)/"update.pt"
            save_update(path, "run", dual.network, opt, scaler, [result])
            dual.network.lora_B.data.zero_()
            opt.state.clear()
            self.assertEqual(resume_update(path, "run", dual, opt, scaler), [result])
            self.assertTrue(opt.state)
            for policy in (dual, dual.peer):
                torch.testing.assert_close(policy.network.lora_B.cpu(), single.network.lora_B.cpu())
            with self.assertRaises(ValueError):
                resume_update(path, "other", dual, opt, scaler)
