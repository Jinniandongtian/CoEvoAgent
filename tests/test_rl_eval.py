import asyncio
import contextlib
import unittest

from skillweaver.rl.eval_webshop import (
    _count_opened_items,
    _count_validation_failures,
    summarize_eval_results,
)
from skillweaver.rl.grpo import update_batch
from skillweaver.rl.local_policy import LocalToolPolicy

try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False


class _FakeTokenizer:
    eos_token_id = 2
    pad_token_id = 0

    def apply_chat_template(self, messages, tools=None, tokenize=True, add_generation_prompt=True):
        # Vary prompt length by message content length to exercise padding logic.
        extra = sum(len(str(m.get("content", ""))) for m in messages) % 4
        return [10, 11, 12] + [13] * extra

    def decode(self, token_ids, skip_special_tokens=False):
        return '<tool_call>\n{"name": "prim_search_products", "arguments": {"query": "shoes"}}\n</tool_call>'


if HAS_TORCH:
    class _FakeOutput:
        def __init__(self, logits):
            self.logits = logits

    class _FakeModel(torch.nn.Module):
        def __init__(self, vocab_size=128):
            super().__init__()
            self.embed = torch.nn.Embedding(vocab_size, 16)
            self.lora_B = torch.nn.Linear(16, vocab_size, bias=False)
            self.last_generate_kwargs = None
            self.generate_calls = 0

        @contextlib.contextmanager
        def disable_adapter(self):
            yield

        def forward(self, input_ids, attention_mask=None, use_cache=False, logits_to_keep=None):
            # Strictly causal position-wise projection (independent of right padding).
            h = self.embed(input_ids)
            logits = self.lora_B(h)
            if isinstance(logits_to_keep, int):
                logits = logits[:, -logits_to_keep:, :]
            return _FakeOutput(logits)

        def generate(self, **kwargs):
            self.generate_calls += 1
            self.last_generate_kwargs = kwargs
            ids = kwargs["input_ids"]
            bsz = ids.shape[0]
            # Simulate staggered EOS + right-padding with pad_token_id=0.
            rows = []
            for i in range(bsz):
                if i % 2 == 0:
                    rows.append([20 + i, 2, 0, 0])
                else:
                    rows.append([30 + i, 31 + i, 2, 0])
            completion = torch.tensor(rows, device=ids.device, dtype=ids.dtype)
            return torch.cat([ids, completion], dim=1)


class TestRLEval(unittest.IsolatedAsyncioTestCase):
    @unittest.skipUnless(HAS_TORCH, "torch required")
    async def test_twelve_greedy_eval_tasks_share_one_batch_without_logps(self):
        from skillweaver.rl.evaluation_batching import run_evaluation_tasks
        model = _FakeModel()
        policy = LocalToolPolicy(model, _FakeTokenizer(), temperature=0,
                                 compute_logps=False, rollout_batch_size=12, batch_wait_s=.05)
        async def worker(task, view):
            result = await view([{"role": "user", "content": str(task)}],
                                tools=[{"type":"function","function":{"name":"prim_search_products"}}])
            self.assertEqual(len(view.steps), 1)
            self.assertEqual(view.steps[0]["old_logps"], [])
            return result
        rows = await run_evaluation_tasks(list(range(12)), policy, worker, concurrency=12)
        self.assertEqual(len(rows), 12)
        self.assertEqual(model.generate_calls, 1)
        self.assertEqual(policy.inference_stats["max_batch_size"], 12)
        self.assertEqual(policy.inference_stats["requests"], 12)
        self.assertEqual(policy.steps, [])

    @unittest.skipUnless(HAS_TORCH, "torch required")
    async def test_async_oom_retry_records_each_request_once(self):
        from unittest.mock import patch
        policy = LocalToolPolicy(_FakeModel(), _FakeTokenizer(), compute_logps=False,
                                 rollout_batch_size=4, batch_wait_s=0.01)
        execute = policy._execute_batch_sync
        def limited(batch):
            if len(batch) > 2:
                raise torch.cuda.OutOfMemoryError("simulated batch limit")
            return execute(batch)
        views = [policy.new_trajectory() for _ in range(4)]
        tools = [{"type": "function", "function": {"name": "prim_search_products"}}]
        with patch.object(policy, "_execute_batch_sync", side_effect=limited):
            results = await asyncio.gather(*[
                view([{"role": "user", "content": str(i)}], tools=tools)
                for i, view in enumerate(views)])
        self.assertEqual(len(results), 4)
        self.assertTrue(all(len(view.steps) == 1 for view in views))
        self.assertTrue(all(result["tool_calls"][0]["name"] == "prim_search_products"
                            for result in results))

    @unittest.skipUnless(HAS_TORCH, "torch required")
    def test_oom_retry_splits_preserves_order_and_releases_failed_frame(self):
        import weakref
        from unittest.mock import patch
        policy = LocalToolPolicy(_FakeModel(), _FakeTokenizer())
        calls, failed_tensors = [], []
        batch = [{"prompt": [i]} for i in range(5)]
        def execute(items):
            calls.append(len(items))
            if len(items) > 2:
                temporary = torch.zeros(4)
                failed_tensors.append(weakref.ref(temporary))
                torch.rand(1)  # Failed work must not advance the RNG on retry.
                raise torch.cuda.OutOfMemoryError("simulated")
            self.assertTrue(all(ref() is None for ref in failed_tensors))
            return items
        initial_rng = torch.random.get_rng_state()
        with patch.object(policy, "_execute_batch_sync", side_effect=execute):
            self.assertEqual(policy._execute_batch_with_retry(batch), batch)
        self.assertEqual(calls, [5, 2, 3, 1, 2])
        self.assertTrue(torch.equal(initial_rng, torch.random.get_rng_state()))

    @unittest.skipUnless(HAS_TORCH, "torch required")
    def test_retry_propagates_single_oom_and_other_errors(self):
        from unittest.mock import patch
        policy = LocalToolPolicy(_FakeModel(), _FakeTokenizer())
        batch = [{"prompt": [1]}]
        for error in (torch.cuda.OutOfMemoryError("single"), ValueError("other")):
            with patch.object(policy, "_execute_batch_sync", side_effect=error) as execute:
                with self.assertRaises(type(error)):
                    policy._execute_batch_with_retry(batch)
                self.assertEqual(execute.call_count, 1)

    @unittest.skipUnless(HAS_TORCH, "torch not installed in local venv")
    def test_greedy_requires_compute_logps_false(self):
        model = _FakeModel()
        tok = _FakeTokenizer()
        with self.assertRaises(ValueError):
            LocalToolPolicy(model, tok, temperature=0.0, compute_logps=True)

    @unittest.skipUnless(HAS_TORCH, "torch not installed in local venv")
    async def test_local_tool_policy_greedy_eval_skips_logps(self):
        model = _FakeModel()
        tok = _FakeTokenizer()
        policy = LocalToolPolicy(model, tok, temperature=0.0, compute_logps=False)
        res = await policy(
            [{"role": "user", "content": [{"type": "text", "text": "hello"}]}],
            tools=[{"type": "function", "function": {"name": "prim_search_products"}}],
        )
        self.assertEqual(res["tool_calls"][0]["name"], "prim_search_products")
        self.assertEqual(res["tool_calls"][0]["arguments"], {"query": "shoes"})
        self.assertFalse(model.last_generate_kwargs["do_sample"])
        self.assertIsNone(model.last_generate_kwargs.get("temperature"))
        self.assertEqual(model.last_generate_kwargs.get("max_new_tokens"), 384)
        self.assertIsNotNone(model.last_generate_kwargs.get("stopping_criteria"))
        self.assertNotIn("stop_strings", model.last_generate_kwargs)
        self.assertEqual(len(policy.steps), 1)
        self.assertEqual(policy.steps[0]["old_logps"], [])
        self.assertEqual(policy.steps[0]["reference_logps"], [])

    @unittest.skipUnless(HAS_TORCH, "torch not installed in local venv")
    async def test_batched_rollout_coalesces_and_matches_single_logps(self):
        torch.manual_seed(0)
        model = _FakeModel()
        tok = _FakeTokenizer()
        policy = LocalToolPolicy(
            model,
            tok,
            temperature=0.7,
            compute_logps=True,
            rollout_batch_size=4,
            batch_wait_s=0.05,
        )
        tools = [{"type": "function", "function": {"name": "prim_search_products"}}]

        async def _run_traj(msg_text):
            view = policy.new_trajectory()
            with policy.track_trajectory():
                await view([{"role": "user", "content": msg_text}], tools=tools)
            return view.steps

        steps_list = await asyncio.gather(
            _run_traj("a"),
            _run_traj("ab"),
            _run_traj("abc"),
            _run_traj("abcd"),
        )
        self.assertEqual(model.generate_calls, 1)
        self.assertEqual(model.last_generate_kwargs["input_ids"].shape[0], 4)
        # Verify trimmed completions (no trailing pad_token_id=0) and exact logps parity
        for idx, steps in enumerate(steps_list):
            self.assertEqual(len(steps), 1)
            comp = steps[0]["completion_ids"]
            self.assertEqual(comp[-1], tok.eos_token_id)
            self.assertNotIn(tok.pad_token_id, comp)
            expected = policy.logps(steps[0]["prompt_ids"], comp).tolist()
            self.assertEqual(len(steps[0]["old_logps"]), len(expected))
            for a, b in zip(steps[0]["old_logps"], expected):
                self.assertAlmostEqual(a, b, places=5)

    @unittest.skipUnless(HAS_TORCH, "torch not installed in local venv")
    def test_micro_batched_update_matches_single_step_update(self):
        torch.manual_seed(7)
        tok = _FakeTokenizer()
        model_a = _FakeModel()
        model_b = _FakeModel()
        model_b.load_state_dict(model_a.state_dict())

        pol_a = LocalToolPolicy(model_a, tok, temperature=0.7, compute_logps=True)
        pol_b = LocalToolPolicy(model_b, tok, temperature=0.7, compute_logps=True)

        # Build synthetic trajectories with varied lengths
        trajs = []
        with torch.no_grad():
            for adv, steps_spec in [
                (1.0, [([10, 11, 12], [20, 2]), ([10, 11, 12, 13, 14], [21, 22, 2])]),
                (-1.0, [([10, 11, 12, 13], [23, 24, 2]), ([10, 11, 12, 13, 14, 15], [25, 2])]),
            ]:
                step_recs = []
                for p, c in steps_spec:
                    lp = pol_a.logps(p, c).tolist()
                    step_recs.append({
                        "prompt_ids": p,
                        "completion_ids": c,
                        "old_logps": [x - 0.05 for x in lp],
                        "reference_logps": [x + 0.02 for x in lp],
                    })
                trajs.append({"advantage": adv, "steps": step_recs})

        opt_a = torch.optim.AdamW(model_a.parameters(), lr=1e-3)
        opt_b = torch.optim.AdamW(model_b.parameters(), lr=1e-3)
        stats_a = update_batch(pol_a, opt_a, trajs, beta=0.02, micro_batch_steps=1)
        stats_b = update_batch(pol_b, opt_b, trajs, beta=0.02, micro_batch_steps=2)

        self.assertAlmostEqual(stats_a["loss"], stats_b["loss"], places=5)
        self.assertAlmostEqual(stats_a["kl"], stats_b["kl"], places=5)
        self.assertAlmostEqual(stats_a["grad_norm"], stats_b["grad_norm"], places=5)
        self.assertEqual(stats_a["action_tokens"], stats_b["action_tokens"])
        for (_, pa), (_, pb) in zip(model_a.named_parameters(), model_b.named_parameters()):
            self.assertTrue(torch.allclose(pa, pb, atol=1e-5))

    def test_eval_summary_and_counters(self):
        actions = [
            {
                "tool_calls": [{"name": "prim_search_products"}],
                "validation_failures": 0,
            },
            {
                "tool_calls": [{"name": "prim_open_search_result"}],
                "validation_failures": 1,
            },
            {
                "tool_calls": [{"name": "prim_open_search_result"}],
                "validation_failures": 0,
            },
        ]
        self.assertEqual(_count_opened_items(actions), 0)  # calls alone do not prove navigation
        self.assertEqual(_count_validation_failures(actions), 1)

        summary = summarize_eval_results(
            [
                {
                    "id": "t1",
                    "success": True,
                    "reward": 1.0,
                    "r_type": 1.0,
                    "r_att": 1.0,
                    "r_opt": 1.0,
                    "r_price": 1.0,
                    "purchased_asin": "B1",
                    "steps": 4,
                    "time_s": 10.0,
                    "items_opened": 1,
                    "validation_failures": 0,
                    "error_type": "",
                },
                {
                    "id": "t2",
                    "success": False,
                    "reward": 0.5,
                    "r_type": 1.0,
                    "r_att": 1.0,
                    "r_opt": 0.0,
                    "r_price": 1.0,
                    "purchased_asin": "B2",
                    "steps": 6,
                    "time_s": 14.0,
                    "items_opened": 2,
                    "validation_failures": 1,
                    "error_type": "PolicyOutputError",
                },
            ],
            meta={"split": "test", "adapter": ""},
        )
        self.assertEqual(summary["num_tasks"], 2)
        self.assertAlmostEqual(summary["avg_reward"], 0.75)
        self.assertAlmostEqual(summary["success_rate"], 0.5)
        self.assertEqual(summary["bought_count"], 2)
        self.assertAlmostEqual(summary["avg_items_opened"], 1.5)
        self.assertEqual(summary["total_validation_failures"], 1)
        self.assertEqual(summary["policy_output_errors"], 1)
