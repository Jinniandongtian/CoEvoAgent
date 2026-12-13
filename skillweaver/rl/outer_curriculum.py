"""Arm-directed WebShop exploration curriculum strictly bounded to `train_explore`.

Bridges `DynamicCurriculumBandit` arms to SkillWeaver's `explore()` loop without
ever touching `train_rl`, `train_feedback`, or `test`.
"""
from __future__ import annotations

import json
import os
import random
from typing import Any

from skillweaver.exploration.webshop_curriculum import (
    CurriculumTaskSpec,
    WebShopTrainCurriculum,
)
from skillweaver.rl.curriculum_bandit import ArmSpec
from skillweaver.rl.data import select_tasks, validate_manifest


def _score_task_for_arm(task: dict[str, Any], arm: ArmSpec) -> tuple:
    """Deterministic priority tuple (higher is better) for matching a train_explore task to an arm."""
    opts = task.get("goal_options") or {}
    n_opts = len(opts) if isinstance(opts, dict) else 0
    has_price = task.get("price_upper") is not None
    inst = str(task.get("instruction_text") or "")
    n_words = len(inst.split())
    attrs = task.get("attributes") or task.get("goal_attributes") or []
    n_attrs = len(attrs) if isinstance(attrs, list) else 0
    aid = arm.arm_id
    rule = arm.diagnosis_rule or {}

    if aid == "multi_axis_options" or "opt" in (rule.get("miss_any") or []):
        return (1 if n_opts >= 2 else 0, n_opts, 1 if has_price else 0, n_words)
    if aid in {"budget_and_candidate_selection", "candidate_backtracking"} or "price" in (rule.get("miss_any") or []):
        price_val = float(task.get("price_upper") or 1e9)
        tight_budget = 1 if (has_price and price_val <= 80.0) else 0
        return (1 if has_price else 0, tight_budget, 1 if n_opts >= 1 else 0, n_words)
    if aid == "attribute_verification" or any(x in (rule.get("miss_any") or []) for x in ("att", "type")):
        return (n_attrs, n_words, 1 if has_price else 0, n_opts)
    if rule.get("require_not_in_page1") or "search" in aid or "pagination" in aid:
        return (n_attrs, n_words, 1 if n_opts >= 1 else 0, 1 if has_price else 0)
    # Generic dynamic arm fallback: favor multi-constraint tasks
    return (1 if n_opts >= 1 else 0, 1 if has_price else 0, n_attrs, n_words)


def select_explore_tasks_for_arm(
    manifest: dict[str, Any],
    arm: ArmSpec,
    *,
    count: int = 3,
    used_task_ids: set[str] | None = None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Select `count` diverse tasks strictly from `manifest['splits']['train_explore']`."""
    validate_manifest(manifest)
    if count < 1:
        raise ValueError("count must be >= 1")
    pool = select_tasks(manifest, "train_explore", training=True)
    allowed_ids = set(manifest["splits"]["train_explore"])
    used = set(used_task_ids or ())

    fresh = [t for t in pool if t["task_id"] not in used]
    candidates = fresh if len(fresh) >= count else pool
    rng = random.Random(f"{seed}:{arm.arm_id}:{len(used)}")

    # Sort by arm affinity with deterministic tie-breaking, then diversify categories.
    scored = sorted(
        candidates,
        key=lambda t: (_score_task_for_arm(t, arm), rng.random()),
        reverse=True,
    )
    selected: list[dict[str, Any]] = []
    seen_cats: set[str] = set()
    # First pass: maximize category diversity among top-ranked matches.
    for task in scored:
        if len(selected) >= count:
            break
        cat = str(task.get("category") or task.get("product_category") or "").strip().lower()
        if cat and cat in seen_cats:
            continue
        selected.append(task)
        if cat:
            seen_cats.add(cat)
    # Second pass: top-up if unique categories < count.
    if len(selected) < count:
        sel_ids = {t["task_id"] for t in selected}
        for task in scored:
            if len(selected) >= count:
                break
            if task["task_id"] not in sel_ids:
                selected.append(task)
                sel_ids.add(task["task_id"])

    # Hard isolation assertion
    for t in selected:
        if t["task_id"] not in allowed_ids:
            raise AssertionError(f"Selected explore task {t['task_id']} outside train_explore!")
    return selected


def build_arm_exploration_prompt(task: dict[str, Any], arm: ArmSpec) -> str:
    """Build a targeted WebShop exploration prompt combining task constraints and arm guidance."""
    inst = str(task.get("instruction_text") or "").strip()
    opts = task.get("goal_options") or {}
    opt_str = ", ".join(f"{k}={v}" for k, v in opts.items()) if isinstance(opts, dict) and opts else "none"
    price = task.get("price_upper")
    price_str = f"<= ${float(price):.2f}" if price is not None else "no explicit upper bound"
    return (
        f"[Outer-RL Targeted Skill Exploration — Arm: {arm.arm_id}]\n"
        f"Capability Focus: {arm.explore_guidance}\n\n"
        f"WebShop Task (train_explore): {inst}\n"
        f"- Required options: {opt_str}\n"
        f"- Price constraint: {price_str}\n\n"
        "Instructions:\n"
        "1. Solve this task cleanly and end on the `/done` purchase confirmation page.\n"
        "2. Verify every required option axis is selected and price/attributes match before clicking Buy Now.\n"
        "3. Prefer clean, generalizable, parameterized steps suitable for distilling into a reusable skill."
    )


class OuterArmCurriculum(WebShopTrainCurriculum):
    """Duck-typed WebShopTrainCurriculum adapter dispatching arm-selected `train_explore` tasks."""

    def __init__(
        self,
        manifest: dict[str, Any],
        arm: ArmSpec,
        selected_tasks: list[dict[str, Any]],
        *,
        round_id: int,
        seed: int = 42,
    ) -> None:
        validate_manifest(manifest)
        allowed = set(manifest["splits"]["train_explore"])
        for t in selected_tasks:
            if t["task_id"] not in allowed:
                raise ValueError(f"Task {t['task_id']} is not in manifest train_explore split")
        self.dataset_source = "webshop_manifest_outer_rl"
        self.seed = seed
        self.arm = arm
        self.round_id = round_id
        self._selected_tasks = [dict(t) for t in selected_tasks]
        self._allowed_train_ids = set(allowed)
        self._cursor = 0
        self.dispatched_records: list[dict[str, Any]] = []
        self.audit = {
            "strict_isolation_verified": True,
            "manifest_sha256": manifest["manifest_sha256"],
            "split": "train_explore",
            "outer_round": round_id,
            "arm_id": arm.arm_id,
            "arm_origin": arm.origin,
            "arm_gap_rate": arm.gap_rate,
            "train_count": len(allowed),
            "test_count": len(manifest["splits"]["test"]),
            "overlap_task_ids": 0,
            "overlap_reference_asins": 0,
            "overlap_instructions": 0,
            "selected_task_ids": [t["task_id"] for t in self._selected_tasks],
        }

    def next_curriculum_task(self) -> CurriculumTaskSpec:
        if not self._selected_tasks:
            raise ValueError("OuterArmCurriculum has no selected tasks")
        task = self._selected_tasks[self._cursor % len(self._selected_tasks)]
        self._cursor += 1
        tid = str(task["task_id"])
        if tid not in self._allowed_train_ids:
            raise AssertionError(f"Task {tid} violates train_explore isolation")
        spec = CurriculumTaskSpec(
            stage=f"outer_r{self.round_id}_{self.arm.arm_id}",
            task_id=tid,
            split="train_explore",
            category=str(task.get("category") or task.get("product_category") or ""),
            query=str(task.get("query") or ""),
            instruction_text=str(task.get("instruction_text") or ""),
            price_upper=float(task["price_upper"]) if task.get("price_upper") is not None else None,
            goal_options=dict(task.get("goal_options") or {}),
            requires_purchase=True,
            prompt=build_arm_exploration_prompt(task, self.arm),
        )
        self.dispatched_records.append({
            "round": self.round_id,
            "arm_id": self.arm.arm_id,
            "task_id": spec.task_id,
            "split": spec.split,
            "stage": spec.stage,
        })
        return spec

    def save_audit(self, store_dir: str) -> None:
        os.makedirs(store_dir, exist_ok=True)
        path = os.path.join(store_dir, "train_curriculum_audit.json")
        payload = {**self.audit, "dispatched_records": self.dispatched_records}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
