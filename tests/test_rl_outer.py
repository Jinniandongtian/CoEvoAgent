import json
from pathlib import Path
import tempfile
import unittest

from skillweaver.rl.curriculum_bandit import (
    ArmSpec,
    DynamicCurriculumBandit,
    cluster_residual_failures,
    diagnose_feedback_outcomes,
    feedback_batch,
)
from skillweaver.rl.data import (
    build_manifest,
    derive_expanded_feedback_manifest,
    validate_manifest,
)
from skillweaver.rl.outer_curriculum import (
    OuterArmCurriculum,
    build_arm_exploration_prompt,
    select_explore_tasks_for_arm,
)
from skillweaver.rl.train_outer_webshop import (
    copy_kb_snapshot,
    runtime_kb_fingerprint,
    enrich_feedback_row,
    find_latest_kb_prefix,
    list_verified_skill_names,
)


def _make_manifest():
    tasks = []
    for i in range(415):
        tasks.append({
            "task_id": f"ws_{i:04d}",
            "split": "train" if i < 302 else "test",
            "reference_asin": f"ASIN{i:06d}",
            "instruction_text": f"Find item {i} with solid wood frame and soft cushion",
            "category": f"cat_{i % 7}",
            "goal_options": {"color": "Blue", "size": "Large"} if i % 3 == 0 else ({"color": "Red"} if i % 3 == 1 else {}),
            "price_upper": 40.0 if i % 2 == 0 else None,
            "goal_attributes": ["solid wood", "soft cushion"] if i % 4 == 0 else ["basic"],
        })
    targets = {"train_explore": 150, "train_rl": 155, "train_feedback": 60, "test": 50}
    analyzed = {f"ws_{i:04d}" for i in range(302, 352)}
    return tasks, build_manifest(tasks, analyzed, targets, seed=42)


class TestRLOuterLoop(unittest.TestCase):
    def test_reference_only_changes_skip_student_eval_but_runtime_changes_do_not(self):
        with tempfile.TemporaryDirectory() as temp:
            a = Path(temp) / 'a' / 'kb_post'
            a.parent.mkdir()
            Path(str(a)+'_code.py').write_text('async def prim_a(page):\n    return 1\n')
            meta = {'global_version':1, 'functions':{'prim_a':{'verified':True,'references':[]}}}
            Path(str(a)+'_metadata.json').write_text(json.dumps(meta))
            b = copy_kb_snapshot(a, Path(temp)/'b'/'kb_post')
            meta['global_version'] = 9
            meta['functions']['prim_a']['references'] = ['exploration-only trace']
            Path(str(b)+'_metadata.json').write_text(json.dumps(meta))
            self.assertEqual(runtime_kb_fingerprint(a), runtime_kb_fingerprint(b))
            meta['functions']['prim_a']['verified'] = False
            Path(str(b)+'_metadata.json').write_text(json.dumps(meta))
            self.assertNotEqual(runtime_kb_fingerprint(a), runtime_kb_fingerprint(b))
            meta['functions']['prim_a']['verified'] = True
            Path(str(b)+'_metadata.json').write_text(json.dumps(meta))
            Path(str(b)+'_code.py').write_text('async def prim_a(page):\n    return 2\n')
            self.assertNotEqual(runtime_kb_fingerprint(a), runtime_kb_fingerprint(b))

    def test_eighty_feedback_tasks_rotate_in_four_disjoint_batches(self):
        from collections import Counter
        _, original = _make_manifest()
        manifest = derive_expanded_feedback_manifest(original, feedback_target=80)
        self.assertEqual(manifest['counts']['train_explore'],130)
        self.assertEqual(manifest['splits']['train_rl'],original['splits']['train_rl'])
        self.assertEqual(manifest['splits']['test'],original['splits']['test'])
        batches=[feedback_batch(manifest,r,size=20) for r in range(1,9)]
        counts=Counter(tid for batch in batches for tid in batch)
        self.assertEqual(len(counts),80)
        self.assertEqual(set(counts.values()),{2})
        self.assertEqual(len({tid for batch in batches[:4] for tid in batch}),80)

    def test_derive_expanded_feedback_manifest_zero_leakage(self):
        tasks, v1 = _make_manifest()
        v2 = derive_expanded_feedback_manifest(v1, feedback_target=100)
        validate_manifest(v2, tasks)
        self.assertEqual(v2["counts"]["train_feedback"], 100)
        self.assertEqual(v2["counts"]["train_explore"], 110)
        self.assertEqual(v2["splits"]["train_rl"], v1["splits"]["train_rl"])
        self.assertEqual(v2["splits"]["test"], v1["splits"]["test"])
        self.assertEqual(v2["parent_manifest_sha256"], v1["manifest_sha256"])
        self.assertEqual(
            set(v2["splits"]["train_explore"]) | set(v2["splits"]["train_feedback"]),
            set(v1["splits"]["train_explore"]) | set(v1["splits"]["train_feedback"]),
        )
        # Deterministic across calls
        self.assertEqual(v2, derive_expanded_feedback_manifest(v1, feedback_target=100))

    def test_dynamic_bandit_gap_weighting_birth_retirement_and_serialization(self):
        bandit = DynamicCurriculumBandit(min_cluster_size=3, retire_gap_streak=2, retire_reject_streak=3)
        # Construct realistic feedback outcomes matching GRPO R20 pattern:
        # 5 opt-only misses, 1 price miss, 3 broad-search (ref_in_page1=False) residuals, 6 perfect
        eval_rows = []
        for i in range(5):
            eval_rows.append({
                "task_id": f"opt_{i}", "reward": 0.8, "r_type": 1.0, "r_att": 1.0, "r_opt": 0.5, "r_price": 1.0,
                "items_opened": 1, "purchased_asin": "B1", "ref_in_page1": True, "not_offered_count": 0,
            })
        eval_rows.append({
            "task_id": "price_0", "reward": 0.5, "r_type": 1.0, "r_att": 1.0, "r_opt": 1.0, "r_price": 0.0,
            "items_opened": 1, "purchased_asin": "B2", "ref_in_page1": True, "not_offered_count": 0,
        })
        for i in range(3):
            eval_rows.append({
                "task_id": f"search_{i}", "reward": 0.25, "r_type": 0.5, "r_att": 0.5, "r_opt": 0.0, "r_price": 1.0,
                "items_opened": 1, "purchased_asin": "B3", "ref_in_page1": False, "search_pages_visited": 1,
                "failure_summary": "miss:type+att+opt opened:1 search:not_in_page1",
            })
        for i in range(6):
            eval_rows.append({
                "task_id": f"ok_{i}", "reward": 1.0, "r_type": 1.0, "r_att": 1.0, "r_opt": 1.0, "r_price": 1.0,
                "items_opened": 1, "purchased_asin": "B4", "ref_in_page1": True,
            })

        report0 = bandit.observe_feedback(0, eval_rows)
        # Dynamic arm should be born from the 3 uncovered ref_in_page1=False residuals!
        self.assertIn("dyn_search_refinement_pagination", report0["born_arms"])
        self.assertIn("dyn_search_refinement_pagination", bandit.arms)
        self.assertEqual(bandit.arms["dyn_search_refinement_pagination"].origin, "dynamic")
        self.assertAlmostEqual(bandit.arms["multi_axis_options"].gap_rate, 5 / 15, places=3)
        self.assertAlmostEqual(bandit.arms["dyn_search_refinement_pagination"].gap_rate, 3 / 15, places=3)

        # Highest-gap unpulled arm should be chosen first
        self.assertEqual(bandit.choose(), "multi_axis_options")

        # Observing the same rows again should NOT duplicate the born arm
        report1 = bandit.observe_feedback(1, eval_rows)
        self.assertEqual(report1["born_arms"], [])
        # attribute_verification had gap_rate == 0.0 for 2 consecutive observations -> auto-retires!
        self.assertIn("attribute_verification", report1["retired_arms"])
        self.assertEqual(bandit.arms["attribute_verification"].status, "sleeping")

        # Update bandit and verify unproductive arm retires after 3 consecutive rejects
        bandit.update(1, "multi_axis_options", 0.08, accepted=True)
        for r_id in (2, 3, 4):
            bandit.update(r_id, "budget_and_candidate_selection", -0.02, accepted=False)
        self.assertEqual(bandit.arms["budget_and_candidate_selection"].status, "sleeping")

        # Reactivate sleeping arm when new policy exposes high attribute gap (>= 0.15)
        att_rows = [
            {"task_id": f"att_{i}", "reward": 0.5, "r_type": 1.0, "r_att": 0.3, "r_opt": 1.0, "r_price": 1.0,
             "items_opened": 1, "purchased_asin": "B5", "ref_in_page1": True}
            for i in range(4)
        ]
        report_re = bandit.observe_feedback(5, att_rows)
        self.assertIn("attribute_verification", report_re["reactivated_arms"])
        self.assertEqual(bandit.arms["attribute_verification"].status, "active")

        # Full serialization round-trip
        restored = DynamicCurriculumBandit.from_dict(bandit.to_dict())
        self.assertEqual(set(restored.arms.keys()), set(bandit.arms.keys()))
        self.assertEqual(len(restored.history), len(bandit.history))
        self.assertEqual(restored.choose(), bandit.choose())

    def test_outer_curriculum_strict_train_explore_isolation(self):
        _, v1 = _make_manifest()
        v2 = derive_expanded_feedback_manifest(v1, feedback_target=100)
        bandit = DynamicCurriculumBandit()
        arm_opt = bandit.arms["multi_axis_options"]

        picked1 = select_explore_tasks_for_arm(v2, arm_opt, count=3, seed=42)
        explore_set = set(v2["splits"]["train_explore"])
        self.assertEqual(len(picked1), 3)
        for t in picked1:
            self.assertIn(t["task_id"], explore_set)
            self.assertGreaterEqual(len(t["goal_options"]), 2)

        # Second draw avoids previously used tasks
        used = {t["task_id"] for t in picked1}
        picked2 = select_explore_tasks_for_arm(v2, arm_opt, count=3, used_task_ids=used, seed=43)
        self.assertFalse(used & {t["task_id"] for t in picked2})

        curr = OuterArmCurriculum(v2, arm_opt, picked1, round_id=1)
        spec = curr.next_curriculum_task()
        self.assertEqual(spec.split, "train_explore")
        self.assertIn("multi_axis_options", spec.prompt)
        self.assertIn(arm_opt.explore_guidance, spec.prompt)

        # Rejects any task outside train_explore
        bad_task = [t for t in v2["tasks"] if t["task_id"] == v2["splits"]["test"][0]]
        with self.assertRaises(ValueError):
            OuterArmCurriculum(v2, arm_opt, bad_task, round_id=1)

    def test_kb_snapshot_and_feedback_enrichment_helpers(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src" / "kb_post"
            src.parent.mkdir()
            (root / "src" / "kb_post_code.py").write_text("async def prim_a(page):\n    return 1\n", encoding="utf-8")
            (root / "src" / "kb_post_metadata.json").write_text(
                json.dumps({"functions": {"prim_a": {"verified": True}, "draft_b": {"verified": False}}}),
                encoding="utf-8",
            )
            dst = copy_kb_snapshot(src, root / "dst" / "kb_post")
            self.assertEqual(list_verified_skill_names(dst), {"prim_a"})

            # find_latest_kb_prefix
            it1 = root / "exp" / "iter_1"
            it2 = root / "exp" / "iter_2"
            it1.mkdir(parents=True)
            it2.mkdir(parents=True)
            copy_kb_snapshot(src, it1 / "kb_post")
            copy_kb_snapshot(src, it2 / "kb_post")
            self.assertEqual(find_latest_kb_prefix(root / "exp"), it2 / "kb_post")

        # enrich_feedback_row extracts ref_in_page1=False, not_offered, and tool usage
        task = {"task_id": "t1", "reference_asin": "B0TARGET99", "goal_options": {"color": "Red", "size": "M"}}
        eval_row = {"id": "t1", "reward": 0.5, "r_type": 1.0, "r_att": 1.0, "r_opt": 0.0, "r_price": 1.0, "items_opened": 1}
        actions = [
            {
                "tool_calls": [{"name": "prim_search_products", "arguments": {"query": "shirt", "page_number": 1}}],
                "result": {"output": {"results": [{"asin": "B0OTHER001"}, {"asin": "B0OTHER002"}]}},
            },
            {
                "tool_calls": [{"name": "prim_press_option", "arguments": {"option_label": "Red"}}],
                "result": {"output": {"status": "not_offered"}},
            },
        ]
        enriched = enrich_feedback_row(task, eval_row, actions)
        self.assertIs(enriched["ref_in_page1"], False)
        self.assertEqual(enriched["not_offered_count"], 1)
        self.assertEqual(enriched["press_option_count"], 1)
        self.assertEqual(enriched["goal_options_count"], 2)
        self.assertEqual(enriched["tool_usage"]["prim_search_products"], 1)
        self.assertIn("search:not_in_page1", enriched["failure_summary"])

    def test_dashboard_serves_outer_bandit_and_nested_final_evals(self):
        from fastapi.testclient import TestClient
        from dashboard.app import app as dashboard_app
        from dashboard import data_loader

        client = TestClient(dashboard_app)
        # Verify nested final_evaluation provenance pickup on rl_grpo_v2_384_oom_retry if present locally
        if (data_loader.LOGS_DIR / "rl_grpo_v2_384_oom_retry" / "final_evaluation").is_dir():
            r = client.get("/api/rl/runs/rl_grpo_v2_384_oom_retry")
            self.assertEqual(r.status_code, 200)
            evals = r.json()["eval_checkpoints"]
            labels = [e["label"] for e in evals]
            self.assertIn("Base 7B", labels)
            self.assertIn("GRPO R20", labels)

        # Verify an outer-loop run directory with curriculum_bandit.json & feedback_rounds.json renders via API
        with tempfile.TemporaryDirectory() as td:
            orig_logs = data_loader.LOGS_DIR
            try:
                data_loader.LOGS_DIR = Path(td)
                run_dir = Path(td) / "rl_outer_test"
                (run_dir / "round_001").mkdir(parents=True)
                bandit = DynamicCurriculumBandit()
                (run_dir / "run_config.json").write_text(json.dumps({
                    "protocol": "outer_dynamic_bandit", "kb_sha256": "abcd1234",
                    "config": {"split_targets": {"train_explore": 110, "train_rl": 155, "train_feedback": 100, "test": 50}},
                    "schedule": {"total_rounds": 8},
                }), encoding="utf-8")
                (run_dir / "curriculum_bandit.json").write_text(json.dumps(bandit.to_dict()), encoding="utf-8")
                (run_dir / "feedback_rounds.json").write_text(json.dumps([
                    {"round": 1, "arm": "multi_axis_options", "kb_changed": True, "new_skills": ["select_all_options"],
                     "new_skill_calls": 18, "before_mean_reward": 0.78, "after_mean_reward": 0.86,
                     "delta_reward": 0.08, "delta_successes": 3, "accepted": True}
                ]), encoding="utf-8")
                (run_dir / "round_001" / "metrics.json").write_text(json.dumps({
                    "round": 1, "trajectories": 25, "mean_reward": 0.86, "informative_groups": 1, "groups": 1,
                    "updates": [{"loss": 0.0, "kl": 0.0, "grad_norm": 0.08}],
                }), encoding="utf-8")
                resp = client.get("/api/rl/runs/rl_outer_test")
                self.assertEqual(resp.status_code, 200)
                body = resp.json()
                self.assertEqual(body["curriculum_bandit"]["type"], "dynamic_gap_weighted_ucb")
                self.assertEqual(len(body["feedback_rounds"]), 1)
                self.assertTrue(body["feedback_rounds"][0]["accepted"])
            finally:
                data_loader.LOGS_DIR = orig_logs


if __name__ == "__main__":
    unittest.main()
