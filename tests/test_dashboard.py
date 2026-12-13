"""Unit & integration tests for SkillWeaver Observability & Control Dashboard v1."""

from fastapi.testclient import TestClient

from dashboard.app import app as dashboard_app
from mock_ops_admin.app import app as ops_app


def test_ops_admin_runtime_ui_version_toggle():
    client = TestClient(ops_app)

    r_v1 = client.post("/__admin/ui_version", params={"version": "v1"})
    assert r_v1.status_code == 200 and r_v1.json()["ui_version"] == "v1"
    page_v1 = client.get("/orders/ORD-2026-001").text
    assert "Update Order" in page_v1
    assert 'aria-label="Global Search"' not in page_v1

    r_v2 = client.post("/__admin/ui_version", params={"version": "v2"})
    assert r_v2.status_code == 200 and r_v2.json()["ui_version"] == "v2"
    page_v2 = client.get("/orders/ORD-2026-001").text
    assert "Save Order Changes" in page_v2
    assert 'aria-label="Global Search"' in page_v2

    state = client.get("/__admin/state").json()
    assert state["ui_version"] == "v2"

    # Restore v1 cleanly
    assert client.post("/__admin/ui_version", params={"version": "v1"}).status_code == 200


def test_dashboard_observability_and_security():
    client = TestClient(dashboard_app)

    # 1. Index HTML loads cleanly
    r_idx = client.get("/")
    assert r_idx.status_code == 200
    assert "SkillWeaver Control Center" in r_idx.text

    # 2. Explore runs list & v2 detail
    runs = client.get("/api/explore-runs").json()["runs"]
    run_names = {r["name"] for r in runs}
    assert "explore_mock_ops" in run_names
    assert "explore_mock_ops_v2" in run_names

    v2 = client.get("/api/explore-runs/explore_mock_ops_v2").json()
    assert v2["summary"]["total_skills"] == 3
    assert v2["summary"]["verified_skills"] == 3
    assert v2["summary"]["loop_guard_warn"] == 2
    assert v2["summary"]["loop_guard_abort"] == 1
    assert len(v2["feature_diff"]) >= 4
    fmap = {f["badge"]: f for f in v2["feature_diff"]}
    assert fmap["SiteProbe"]["enabled"] is True and "7" in fmap["SiteProbe"]["evidence"]
    assert fmap["LoopGuard"]["enabled"] is True and "软警告 2 次" in fmap["LoopGuard"]["evidence"]
    v1 = client.get("/api/explore-runs/explore_mock_ops").json()
    assert all(not f["enabled"] for f in v1["feature_diff"])
    assert len(v2["iterations"]) == 8
    assert v2["site_map"] is not None and len(v2["site_map"]["pages"]) == 7
    assert len(v2["negative_ledger"]) == 2
    added_union = [n for it in v2["iterations"] for n in it["added_skills"]]
    assert set(added_union) == {"create_product", "update_order_status", "filter_orders"}

    # 3. Tasks & Eval comparison
    tasks = client.get("/api/tasks").json()["tasks"]
    assert len(tasks) == 8
    evals = client.get("/api/eval-runs").json()["evals"]
    eval_names = {e["name"] for e in evals}
    assert "eval_exp0" in eval_names and "eval_exp1" in eval_names

    # 4. Trajectory replay & image endpoint
    tr = client.get("/api/trajectory", params={"rel_dir": "explore_mock_ops_v2/iter_4"}).json()
    assert len(tr["steps"]) == 5
    first_img = tr["steps"][0]["screenshot_after"]
    assert first_img is not None
    r_img = client.get("/api/image", params={"path": first_img})
    assert r_img.status_code == 200 and r_img.headers["content-type"].startswith("image/")

    # 5. Path traversal protection & input validation
    assert client.get("/api/image", params={"path": "../../.env"}).status_code == 404
    assert client.get("/api/trajectory", params={"rel_dir": "../mock_ops_admin"}).status_code == 404
    assert client.get("/api/explore-runs/..").status_code == 404
    r_bad_job = client.post(
        "/api/jobs/start",
        json={"job_type": "explore", "out_name": "../evil", "iterations": 1},
    )
    assert r_bad_job.status_code == 400

    # 6. WebShop Train Curriculum toggle in UI & API command wiring
    assert "chkWebshopCurriculum" in r_idx.text
    assert "expCurriculumSeed" in r_idx.text

    r_bad_curr = client.post(
        "/api/jobs/start",
        json={
            "job_type": "explore",
            "target_url": "http://127.0.0.1:8000",
            "out_name": "explore_ops_should_reject_curriculum_test",
            "iterations": 2,
            "webshop_train_curriculum": True,
        },
    )
    assert r_bad_curr.status_code == 400

    from unittest.mock import patch

    captured = {}

    def _fake_start(job_type, cmd):
        captured["job_type"] = job_type
        captured["cmd"] = cmd
        return {"running": True, "job_type": job_type, "command": " ".join(cmd)}

    with patch("dashboard.app._ensure_webshop_server_running"), patch(
        "dashboard.app.job_manager.start", side_effect=_fake_start
    ):
        r_ws_curr = client.post(
            "/api/jobs/start",
            json={
                "job_type": "explore",
                "target_url": "http://127.0.0.1:8003",
                "out_name": "explore_ws_curriculum_unit_test_tmp",
                "iterations": 10,
                "webshop_train_curriculum": True,
                "curriculum_seed": 77,
            },
        )
        assert r_ws_curr.status_code == 200
        assert "--webshop-train-curriculum" in captured["cmd"]
        idx_seed = captured["cmd"].index("--curriculum-seed")
        assert captured["cmd"][idx_seed + 1] == "77"

        # 7. WebShop execution_mode toggle in UI & API command wiring
        assert "evalExecutionMode" in r_idx.text
        r_ws_fc = client.post(
            "/api/jobs/start",
            json={
                "job_type": "eval_webshop",
                "out_name": "eval_ws_fc_unit_test_tmp",
                "num_tasks": 10,
                "execution_mode": "function_calling",
            },
        )
        assert r_ws_fc.status_code == 200
        assert "--execution-mode" in captured["cmd"]
        idx_em = captured["cmd"].index("--execution-mode")
        assert captured["cmd"][idx_em + 1] == "function_calling"


def test_dashboard_rl_endpoints_and_security():
    import json
    import tempfile
    from pathlib import Path
    from unittest.mock import patch
    import dashboard.data_loader as dl

    client = TestClient(dashboard_app)
    r_idx = client.get("/")
    assert r_idx.status_code == 200
    assert "tab-rl" in r_idx.text and "rlChartReward" in r_idx.text

    # Path traversal protection on RL routes
    assert client.get("/api/rl/runs/..").status_code in (400, 404)
    assert client.get("/api/rl/runs/rl_nonexistent").status_code == 404
    assert client.get("/api/rl/runs/rl_nonexistent/rounds/1").status_code == 404

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        logs_dir = tmp / "logs"
        rep_dir = tmp / "deployment_reports"
        run_dir = logs_dir / "rl_mock_run"
        r1 = run_dir / "round_001"
        r1.mkdir(parents=True)
        rep_dir.mkdir(parents=True)

        (run_dir / "run_config.json").write_text(
            json.dumps(
                {
                    "protocol": "multi_turn_grpo",
                    "kb_sha256": "abc12345deadbeef",
                    "run_id": "test-run",
                    "evaluation_contract": {"protocol": "test"},
                    "manifest_sha256": "fedcba98",
                    "config": {
                        "model": "Qwen/Qwen2.5-Coder-7B-Instruct",
                        "inner_rounds": 5,
                        "split_targets": {"train_explore": 150, "train_rl": 155, "train_feedback": 60, "test": 50},
                    },
                }
            ),
            encoding="utf-8",
        )
        (r1 / "metrics.json").write_text(
            json.dumps(
                {
                    "round": 1,
                    "trajectories": 2,
                    "mean_reward": 0.5,
                    "informative_groups": 1,
                    "groups": 1,
                    "optimizer_steps": 1,
                    "updates": [{"loss": -0.01, "kl": 0.002, "action_tokens": 120, "grad_norm": 0.3}],
                    "elapsed_seconds": 12.5,
                    "peak_allocated_gib": 18.4,
                    "peak_reserved_gib": 19.2,
                }
            ),
            encoding="utf-8",
        )
        (r1 / "rollouts.json").write_text(
            json.dumps(
                [
                    {
                        "task_id": "ws_p1k_0001",
                        "reward": 1.0,
                        "advantage": 1.0,
                        "decision_steps": 2,
                        "reward_breakdown": {"r_type": 1.0, "r_att": 1.0, "r_opt": 1.0, "r_price": 1.0},
                        "steps": [{"prompt_ids": [1, 2], "completion_ids": [3, 4, 5], "raw_output": "<tool_call>{}</tool_call>", "truncated": False}],
                    },
                    {
                        "task_id": "ws_p1k_0001",
                        "reward": 0.0,
                        "advantage": -1.0,
                        "decision_steps": 1,
                        "invalid_action": "bad json",
                        "reward_breakdown": {},
                        "steps": [{"prompt_ids": [1, 2], "completion_ids": [6], "raw_output": "oops", "truncated": False}],
                    },
                ]
            ),
            encoding="utf-8",
        )
        eval_dir = logs_dir / "eval_rl_base_7b_test50"
        eval_dir.mkdir(parents=True)
        (eval_dir / "summary.json").write_text(
            json.dumps(
                {
                    "split": "test",
                    "source_run_id": "test-run",
                    "evaluation_contract": {"protocol": "test"},
                    "kb_sha256": "abc12345deadbeef",
                    "adapter": "",
                    "num_tasks": 1,
                    "avg_reward": 0.65,
                    "success_rate": 0.5,
                    "avg_r_type": 0.8,
                    "avg_r_att": 0.7,
                    "avg_r_opt": 0.6,
                    "avg_r_price": 0.8,
                    "avg_steps": 4.0,
                    "avg_items_opened": 1.2,
                    "details": [{"id": "t1", "purchased_asin": "B1", "items_opened": 1, "error_type": ""}],
                }
            ),
            encoding="utf-8",
        )

        with patch.object(dl, "LOGS_DIR", logs_dir), patch.object(dl, "RL_REPORTS_DIR", rep_dir):
            runs = client.get("/api/rl/runs").json()["runs"]
            assert len(runs) == 1 and runs[0]["name"] == "rl_mock_run"
            assert runs[0]["latest_mean_reward"] == 0.5

            detail = client.get("/api/rl/runs/rl_mock_run").json()
            assert len(detail["rounds"]) == 1
            assert len(detail["eval_checkpoints"]) == 1
            assert detail["eval_checkpoints"][0]["label"] == "Base 7B"

            grp = client.get("/api/rl/runs/rl_mock_run/rounds/1").json()
            assert len(grp["groups"]) == 1 and grp["groups"][0]["informative"] is True
            assert len(grp["groups"][0]["samples"]) == 2

            ro = client.get(
                "/api/rl/runs/rl_mock_run/rounds/1/rollout",
                params={"task_id": "ws_p1k_0001", "sample": 0},
            ).json()
            assert ro["reward"] == 1.0 and len(ro["turns"]) == 1


if __name__ == "__main__":
    test_ops_admin_runtime_ui_version_toggle()
    test_dashboard_observability_and_security()
    test_dashboard_rl_endpoints_and_security()
    print("ALL DASHBOARD TESTS PASSED!")
