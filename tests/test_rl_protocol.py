import copy
import json
import unittest
from pathlib import Path

from skillweaver.rl.data import build_manifest, select_tasks, validate_manifest, digest
from skillweaver.rl.schedule import training_schedule
from skillweaver.rl.curriculum_bandit import CurriculumBandit, feedback_batch, paired_feedback


def fixture():
    tasks = [{"task_id": str(i), "split": "train" if i < 302 else "test",
              "reference_asin": str(i), "instruction_text": f"buy {i}"} for i in range(415)]
    targets = {"train_explore": 150, "train_rl": 155, "train_feedback": 60, "test": 50}
    return tasks, build_manifest(tasks, {str(i) for i in range(302, 352)}, targets)


class ProtocolTests(unittest.TestCase):
    def test_reproducible_exhaustive_split(self):
        tasks, manifest = fixture()
        self.assertEqual(manifest["counts"], manifest["targets"])
        self.assertEqual(manifest, build_manifest(tasks[::-1], manifest["analyzed_ids"], manifest["targets"]))
        self.assertFalse(set(manifest["splits"]["test"]) & set(manifest["analyzed_ids"]))
        with self.assertRaises(ValueError):
            select_tasks(manifest, "test", training=True)

    def test_grouping_and_source_drift(self):
        tasks, initial = fixture()
        tasks[302]["reference_asin"] = tasks[351]["reference_asin"]
        tasks[351]["instruction_text"] = tasks[352]["instruction_text"]
        manifest = build_manifest(tasks, initial["analyzed_ids"], initial["targets"])
        owners = {tid: name for name, ids in manifest["splits"].items() for tid in ids}
        self.assertEqual(owners["302"], owners["352"])
        self.assertNotEqual(owners["352"], "test")
        with self.assertRaises(ValueError):
            validate_manifest(initial, tasks)
        changed = copy.deepcopy(initial)
        changed["splits"]["train_rl"].append(changed["splits"]["test"][0])
        changed["manifest_sha256"] = digest({k:v for k,v in changed.items() if k != "manifest_sha256"})
        with self.assertRaises(ValueError):
            validate_manifest(changed)

    def test_schedule_units_and_coverage(self):
        _, manifest = fixture()
        config = json.loads((Path(__file__).resolve().parents[1] / "configs/rl/webshop.json").read_text())
        schedule = training_schedule(manifest, config)
        self.assertEqual(schedule["total_trajectories"], 960)
        self.assertEqual(schedule["total_optimizer_steps"], 40)
        ids = [i for r in schedule["rounds"] for i in r["task_ids"]]
        self.assertEqual(len(set(ids[:155])), 155)
        for row in schedule["rounds"]:
            self.assertEqual(len(set(row["task_ids"])), 8)
            self.assertTrue(set(row["task_ids"]) <= set(manifest["splits"]["train_rl"]))
        config["optimizer_batch_trajectories"] = 25
        with self.assertRaises(ValueError):
            training_schedule(manifest, config)

    def test_feedback_rotation_and_bandit(self):
        _, manifest = fixture()
        self.assertEqual(len(set(sum([feedback_batch(manifest, r) for r in range(1, 5)], []))), 60)
        bandit = CurriculumBandit()
        chosen = []
        for r in range(1, 19):
            arm = bandit.choose()
            chosen.append(arm)
            bandit.update(r, arm, 0.1)
        self.assertEqual(chosen[:3], chosen[3:6])
        self.assertEqual(len(bandit.history), 18)
        with self.assertRaises(ValueError):
            bandit.update(18, bandit.choose(), 0)

    def test_paired_feedback_fail_closed(self):
        old = [{"task_id": "a", "reward": 0.5}, {"task_id": "b", "reward": 1.0}]
        new = [{"task_id": "b", "reward": 1.0}, {"task_id": "a", "reward": 1.0}]
        self.assertTrue(paired_feedback(["a", "b"], old, new)["accept"])
        new[0]["error"] = "connection reset"
        with self.assertRaises(ValueError):
            paired_feedback(["a", "b"], old, new)
        with self.assertRaises(ValueError):
            paired_feedback(["a", "b"], old, old[:1])
