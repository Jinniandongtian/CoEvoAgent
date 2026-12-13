"""One update per paired skill-library experiment, not per feedback question.

Includes both the original minimal static `CurriculumBandit` (preserved for
protocol compatibility) and `DynamicCurriculumBandit`, which dynamically
reweights, births (via residual failure clustering), retires, and reactivates
exploration arms based on the current Student policy's live failures on
`train_feedback`.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
import math
import re
from typing import Any, Callable

ARMS = ("multi_axis_options", "candidate_backtracking", "attribute_verification")


def paired_feedback(task_ids, before, after):
    """Infrastructure failures invalidate the experiment; they are never zero reward."""
    if not task_ids or len(set(task_ids)) != len(task_ids):
        raise ValueError("Feedback tasks must be distinct and nonempty")
    expected = set(task_ids)
    for rows in (before, after):
        if len(rows) != len(expected) or {r["task_id"] for r in rows} != expected:
            raise ValueError("Both versions must evaluate exactly the same tasks")
        for row in rows:
            reward = row["reward"]
            if row.get("error") or not math.isfinite(reward) or not 0 <= reward <= 1:
                raise ValueError("Invalid paired outcome; retry infrastructure failures")
    old = {r["task_id"]: r["reward"] for r in before}
    new = {r["task_id"]: r["reward"] for r in after}
    from decimal import Decimal
    delta = float(sum(Decimal(str(new[t])) - Decimal(str(old[t])) for t in task_ids) / len(task_ids))
    successes = sum(v == 1 for v in new.values()) - sum(v == 1 for v in old.values())
    return {"delta_reward": delta, "delta_successes": successes,
            "accept": delta > 0, "task_ids": list(task_ids)}


@dataclass
class CurriculumBandit:
    discount: float = 0.85
    exploration: float = 0.5
    history: list[dict] = field(default_factory=list)

    def choose(self):
        if len(self.history) < 6:
            return ARMS[len(self.history) % len(ARMS)]
        weights = {a: 0.0 for a in ARMS}
        rewards = dict(weights)
        for age, item in enumerate(reversed(self.history)):
            weight = self.discount ** age
            weights[item["arm"]] += weight
            rewards[item["arm"]] += weight * item["reward"]
        total = sum(weights.values())
        return max(ARMS, key=lambda a: rewards[a] / max(weights[a], 1e-12)
                   + self.exploration * math.sqrt(math.log(total + 1) / (weights[a] + 1)))

    def update(self, round_id, arm, reward):
        if round_id != len(self.history) + 1 or arm != self.choose():
            raise ValueError("Duplicate/out-of-order round or mismatched selected arm")
        if not math.isfinite(reward) or not -1 <= reward <= 1:
            raise ValueError("Reward must be a finite paired difference")
        self.history.append({"round": round_id, "arm": arm, "reward": reward})


def feedback_batch(manifest, round_id, size=15):
    from .data import validate_manifest
    validate_manifest(manifest)
    pool = manifest["splits"]["train_feedback"]
    if type(round_id) is not int or round_id < 1 or type(size) is not int or not 0 < size <= len(pool):
        raise ValueError("Invalid feedback round/size")
    start = (round_id - 1) * size % len(pool)
    return [pool[(start + i) % len(pool)] for i in range(size)]


# ==============================================================================
# Dynamic Gap-Driven Expanding Curriculum Bandit (Outer-Loop RL)
# ==============================================================================
@dataclass
class ArmSpec:
    arm_id: str
    description: str
    explore_guidance: str
    diagnosis_rule: dict[str, Any] = field(default_factory=dict)
    status: str = "active"  # "active" | "sleeping"
    origin: str = "seed"  # "seed" | "dynamic"
    born_round: int = 0
    gap_rate: float = 0.0
    low_gap_streak: int = 0
    consecutive_rejects: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ArmSpec":
        return cls(
            arm_id=str(data["arm_id"]),
            description=str(data.get("description") or ""),
            explore_guidance=str(data.get("explore_guidance") or ""),
            diagnosis_rule=dict(data.get("diagnosis_rule") or {}),
            status=str(data.get("status") or "active"),
            origin=str(data.get("origin") or "seed"),
            born_round=int(data.get("born_round") or 0),
            gap_rate=float(data.get("gap_rate") or 0.0),
            low_gap_streak=int(data.get("low_gap_streak") or 0),
            consecutive_rejects=int(data.get("consecutive_rejects") or 0),
        )


def default_seed_arms() -> list[ArmSpec]:
    """Three domain-grounded seed arms that cold-start exploration cleanly."""
    return [
        ArmSpec(
            arm_id="multi_axis_options",
            description="Select all required option axes (size, color, flavor, etc.) in one reliable workflow.",
            explore_guidance=(
                "Focus on synthesizing or upgrading a reusable skill that selects ALL required option axes "
                "(e.g., both color AND size) on an item page in a single call, handles fuzzy button labels, "
                "and verifies every requested axis is selected before returning."
            ),
            diagnosis_rule={
                "miss_any": ["opt"],
                "require_bought": True,
                "exclude_not_in_page1": True,
            },
            origin="seed",
            born_round=0,
        ),
        ArmSpec(
            arm_id="budget_and_candidate_selection",
            description="Filter search candidates by price budget and backtrack across top results instead of buying #1 blindly.",
            explore_guidance=(
                "Focus on synthesizing or upgrading a reusable skill that filters search results by price_upper "
                "and key requirements before opening, or backtracks to compare top candidates when candidate #1 "
                "exceeds budget or lacks required options."
            ),
            diagnosis_rule={
                "miss_any": ["price"],
                "or_not_offered_single_open": True,
                "exclude_not_in_page1": True,
            },
            origin="seed",
            born_round=0,
        ),
        ArmSpec(
            arm_id="attribute_verification",
            description="Inspect item Features/Description tabs and verify product type & attributes before purchasing.",
            explore_guidance=(
                "Focus on synthesizing or upgrading a reusable skill that reads item Title, Features, and "
                "Description tabs to verify product type and fine-grained attributes before clicking Buy Now."
            ),
            diagnosis_rule={
                "miss_any": ["att", "type"],
                "require_bought": True,
                "exclude_not_in_page1": True,
            },
            origin="seed",
            born_round=0,
        ),
    ]


def extract_failure_tags(row: dict[str, Any]) -> list[str]:
    """Deterministic structured failure tags extracted from one feedback eval row."""
    tags: list[str] = []
    reward = float(row.get("reward", 0.0))
    if reward >= 0.9999:
        return tags
    if row.get("error_type"):
        tags.append(f"error:{row['error_type']}")
    if not row.get("purchased_asin"):
        tags.append("unbought")
    if float(row.get("r_type", 0.0)) < 0.9999:
        tags.append("miss:type")
    if float(row.get("r_att", 0.0)) < 0.9999:
        tags.append("miss:att")
    if float(row.get("r_opt", 0.0)) < 0.9999:
        tags.append("miss:opt")
    if float(row.get("r_price", 0.0)) < 0.9999:
        tags.append("miss:price")
    opened = int(row.get("items_opened") or 0)
    if opened == 0:
        tags.append("opened:0")
    elif opened == 1:
        tags.append("opened:1")
    else:
        tags.append("opened:multi")
    if int(row.get("not_offered_count") or 0) > 0:
        tags.append("not_offered")
    if row.get("ref_in_page1") is False:
        tags.append("search:not_in_page1")
    if int(row.get("search_pages_visited") or 1) <= 1 and row.get("ref_in_page1") is False:
        tags.append("search:no_pagination")
    if int(row.get("press_option_count") or 0) == 1 and int(row.get("goal_options_count") or 0) >= 2:
        tags.append("opt:single_axis_only")
    return sorted(set(tags))


def match_diagnosis_rule(row: dict[str, Any], rule: dict[str, Any]) -> bool:
    """Evaluate whether a feedback evaluation row matches an arm's diagnosis rule."""
    if float(row.get("reward", 0.0)) >= 0.9999:
        return False
    if not rule:
        return False

    if rule.get("exclude_not_in_page1") and row.get("ref_in_page1") is False:
        return False
    if rule.get("require_not_in_page1") and row.get("ref_in_page1") is not False:
        return False
    if rule.get("require_bought") is True and not row.get("purchased_asin"):
        return False
    if rule.get("require_bought") is False and row.get("purchased_asin"):
        return False
    if rule.get("require_policy_error") and row.get("error_type") != "PolicyOutputError":
        return False
    max_opened = rule.get("max_items_opened")
    if max_opened is not None and int(row.get("items_opened") or 0) > int(max_opened):
        return False

    required_tags = set(rule.get("require_tags") or [])
    if required_tags:
        row_tags = set(extract_failure_tags(row))
        if not required_tags <= row_tags:
            return False

    miss_any = rule.get("miss_any") or []
    or_not_offered = bool(rule.get("or_not_offered_single_open", False))
    if miss_any or or_not_offered:
        hit_miss = False
        for fld in miss_any:
            key = fld if fld.startswith("r_") else f"r_{fld}"
            if float(row.get(key, 0.0)) < 0.9999:
                hit_miss = True
                break
        hit_not_offered = (
            or_not_offered
            and int(row.get("not_offered_count") or 0) > 0
            and int(row.get("items_opened") or 0) <= 1
        )
        if not (hit_miss or hit_not_offered):
            return False

    return True


def diagnose_feedback_outcomes(
    rows: list[dict[str, Any]],
    arms: list[ArmSpec] | dict[str, ArmSpec],
) -> dict[str, Any]:
    """Compute per-arm empirical gap rates and extract uncovered residual failures."""
    arm_list = list(arms.values()) if isinstance(arms, dict) else list(arms)
    n = max(1, len(rows))
    gap_counts: dict[str, int] = {a.arm_id: 0 for a in arm_list}
    residuals: list[dict[str, Any]] = []
    failed_count = 0

    for row in rows:
        reward = float(row.get("reward", 0.0))
        if reward >= 0.9999:
            continue
        failed_count += 1
        matched_active = False
        for arm in arm_list:
            if match_diagnosis_rule(row, arm.diagnosis_rule):
                gap_counts[arm.arm_id] += 1
                if arm.status == "active":
                    matched_active = True
        if not matched_active:
            tags = extract_failure_tags(row)
            residuals.append({
                "task_id": str(row.get("task_id") or row.get("id") or ""),
                "reward": reward,
                "tags": tags,
                "summary": str(row.get("failure_summary") or " ".join(tags)),
                "row": {
                    k: row.get(k)
                    for k in (
                        "task_id", "id", "reward", "r_type", "r_att", "r_opt", "r_price",
                        "items_opened", "not_offered_count", "purchased_asin",
                        "error_type", "ref_in_page1", "search_pages_visited",
                    )
                    if k in row
                },
            })

    gap_rates = {aid: round(cnt / n, 4) for aid, cnt in gap_counts.items()}
    return {
        "n_tasks": len(rows),
        "mean_reward": round(sum(float(r.get("reward", 0.0)) for r in rows) / n, 4),
        "success_rate": round(sum(1 for r in rows if float(r.get("reward", 0.0)) >= 0.9999) / n, 4),
        "n_failed": failed_count,
        "gap_rates": gap_rates,
        "residuals": residuals,
    }


def _tokenize_signature(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_:]+", (text or "").lower()))


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def cluster_residual_failures(
    residuals: list[dict[str, Any]],
    *,
    min_cluster_size: int = 3,
    sim_threshold: float = 0.45,
) -> list[list[dict[str, Any]]]:
    """Deterministic zero-GPU clustering over residual failure tag/summary signatures."""
    if len(residuals) < min_cluster_size:
        return []
    sigs = [
        set(item.get("tags") or []) | _tokenize_signature(item.get("summary") or "")
        for item in residuals
    ]
    n = len(residuals)
    parents = list(range(n))

    def find(x: int) -> int:
        while parents[x] != x:
            parents[x] = parents[parents[x]]
            x = parents[x]
        return x

    for i in range(n):
        for j in range(i + 1, n):
            if _jaccard(sigs[i], sigs[j]) >= sim_threshold:
                parents[find(i)] = find(j)

    grouped: dict[int, list[dict[str, Any]]] = {}
    for i, item in enumerate(residuals):
        grouped.setdefault(find(i), []).append(item)

    clusters = [grp for grp in grouped.values() if len(grp) >= min_cluster_size]
    clusters.sort(key=lambda c: (-len(c), c[0].get("task_id", "")))
    return clusters


def _deterministic_arm_from_cluster(
    cluster: list[dict[str, Any]],
    *,
    born_round: int,
) -> ArmSpec:
    """Fallback deterministic ArmSpec generator when no Teacher LLM proposer is supplied."""
    tag_counts = Counter(t for item in cluster for t in (item.get("tags") or []))
    majority = max(1, math.ceil(len(cluster) * 0.6))
    common_tags = sorted(t for t, c in tag_counts.items() if c >= majority)

    if "search:not_in_page1" in common_tags:
        return ArmSpec(
            arm_id="dyn_search_refinement_pagination",
            description="Broad search queries miss target product on page 1; refine query keywords and paginate.",
            explore_guidance=(
                "Focus on synthesizing or upgrading a reusable search skill that constructs attribute-rich "
                "queries and automatically inspects page 2+ or refines search keywords when page 1 lacks a match."
            ),
            diagnosis_rule={"require_not_in_page1": True},
            origin="dynamic",
            born_round=born_round,
        )
    if "error:PolicyOutputError" in common_tags:
        return ArmSpec(
            arm_id="dyn_compact_workflow_simplification",
            description="Long or cluttered page observations trigger PolicyOutputError; compress steps into cleaner skills.",
            explore_guidance=(
                "Focus on synthesizing a compact high-level skill with minimal arguments to reduce multi-turn "
                "observation clutter and prevent PolicyOutputError."
            ),
            diagnosis_rule={"require_policy_error": True},
            origin="dynamic",
            born_round=born_round,
        )
    if "unbought" in common_tags:
        return ArmSpec(
            arm_id="dyn_recovery_and_checkout",
            description="Agent aborts before checkout; build a resilient fallback-and-checkout workflow.",
            explore_guidance=(
                "Focus on synthesizing a resilient checkout workflow that recovers from missing options or "
                "intermediate errors and completes purchase on the best matching candidate."
            ),
            diagnosis_rule={"require_bought": False},
            origin="dynamic",
            born_round=born_round,
        )

    slug_parts = [re.sub(r"[^a-z0-9]+", "_", t).strip("_") for t in common_tags[:2]] or ["residual"]
    arm_id = "dyn_" + "_".join(slug_parts)
    return ArmSpec(
        arm_id=arm_id,
        description=f"Dynamically discovered residual failure cluster ({', '.join(common_tags)}).",
        explore_guidance=(
            f"Address recurring residual failures characterized by tags: {', '.join(common_tags)}. "
            "Synthesize or upgrade a clean, generalizable skill that prevents these failures."
        ),
        diagnosis_rule={"require_tags": common_tags[:3]},
        origin="dynamic",
        born_round=born_round,
    )


def propose_dynamic_arm_from_cluster(
    cluster: list[dict[str, Any]],
    existing_arms: dict[str, ArmSpec],
    *,
    born_round: int,
    llm_proposer: Callable[[list[dict[str, Any]], list[str]], dict[str, Any] | None] | None = None,
    dedup_threshold: float = 0.75,
) -> ArmSpec | None:
    """Propose a deduplicated dynamic ArmSpec from a residual failure cluster."""
    candidate: ArmSpec | None = None
    if llm_proposer is not None:
        try:
            raw = llm_proposer(cluster, sorted(existing_arms.keys()))
            if isinstance(raw, dict) and isinstance(raw.get("arm_id"), str) and raw["arm_id"].strip():
                safe_id = re.sub(r"[^a-z0-9_]+", "_", raw["arm_id"].strip().lower()).strip("_")
                if safe_id and not safe_id.startswith("dyn_"):
                    safe_id = "dyn_" + safe_id
                candidate = ArmSpec(
                    arm_id=safe_id or f"dyn_cluster_r{born_round}",
                    description=str(raw.get("description") or "").strip(),
                    explore_guidance=str(raw.get("explore_guidance") or "").strip(),
                    diagnosis_rule=dict(raw.get("diagnosis_rule") or {}),
                    origin="dynamic",
                    born_round=born_round,
                )
        except Exception:
            candidate = None

    if candidate is None or not candidate.explore_guidance or not candidate.diagnosis_rule:
        candidate = _deterministic_arm_from_cluster(cluster, born_round=born_round)

    if candidate.arm_id in existing_arms:
        return None
    cand_tokens = _tokenize_signature(candidate.arm_id + " " + candidate.description)
    for existing in existing_arms.values():
        if existing.diagnosis_rule == candidate.diagnosis_rule:
            return None
        ex_tokens = _tokenize_signature(existing.arm_id + " " + existing.description)
        if _jaccard(cand_tokens, ex_tokens) >= dedup_threshold:
            return None
    return candidate


@dataclass
class DynamicCurriculumBandit:
    """Gap-weighted discounted UCB bandit with dynamic arm birth, retirement, and reactivation."""

    arms: dict[str, ArmSpec] = field(
        default_factory=lambda: {a.arm_id: a for a in default_seed_arms()}
    )
    discount: float = 0.85
    exploration: float = 0.5
    gap_floor: float = 0.05
    retire_gap_threshold: float = 0.05
    retire_gap_streak: int = 2
    retire_reject_streak: int = 3
    reactivate_gap_threshold: float = 0.15
    min_cluster_size: int = 3
    max_arms: int = 6
    history: list[dict[str, Any]] = field(default_factory=list)
    residual_pool: list[dict[str, Any]] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)

    def active_arms(self) -> list[ArmSpec]:
        active = [a for a in self.arms.values() if a.status == "active"]
        if active:
            return active
        # Safety fallback: never leave zero active arms; revive the highest-gap arm.
        best = max(self.arms.values(), key=lambda a: (a.gap_rate, -a.consecutive_rejects))
        best.status = "active"
        return [best]

    def _discounted_stats(self) -> tuple[dict[str, float], dict[str, float], dict[str, int]]:
        weights = {aid: 0.0 for aid in self.arms}
        rewards = {aid: 0.0 for aid in self.arms}
        counts = {aid: 0 for aid in self.arms}
        for age, item in enumerate(reversed(self.history)):
            aid = item.get("arm")
            if aid not in self.arms:
                continue
            w = self.discount ** age
            weights[aid] += w
            rewards[aid] += w * float(item["reward"])
            counts[aid] += 1
        return weights, rewards, counts

    def arm_scores(self) -> dict[str, dict[str, Any]]:
        weights, rewards, counts = self._discounted_stats()
        total_w = sum(weights.values())
        out: dict[str, dict[str, Any]] = {}
        for aid, arm in self.arms.items():
            mean = rewards[aid] / weights[aid] if weights[aid] > 1e-12 else 0.0
            bonus = self.exploration * math.sqrt(math.log(total_w + 1.0) / (weights[aid] + 1.0))
            ucb = mean + bonus
            score = (arm.gap_rate + self.gap_floor) * ucb
            out[aid] = {
                "arm_id": aid,
                "status": arm.status,
                "origin": arm.origin,
                "born_round": arm.born_round,
                "gap_rate": round(arm.gap_rate, 4),
                "pulls": counts[aid],
                "discounted_pulls": round(weights[aid], 4),
                "discounted_mean": round(mean, 4),
                "ucb_score": round(score, 4),
                "consecutive_rejects": arm.consecutive_rejects,
                "description": arm.description,
            }
        return out

    def choose(self) -> str:
        active = self.active_arms()
        _, _, counts = self._discounted_stats()
        # Cold-start / newly born dynamic arms: pull each unpulled active arm once, highest gap first.
        unpulled = [a for a in active if counts.get(a.arm_id, 0) == 0]
        if unpulled:
            unpulled.sort(key=lambda a: (-a.gap_rate, a.born_round, a.arm_id))
            return unpulled[0].arm_id
        scores = self.arm_scores()
        best = max(active, key=lambda a: (scores[a.arm_id]["ucb_score"], a.gap_rate, a.arm_id))
        return best.arm_id

    def observe_feedback(
        self,
        round_id: int,
        eval_rows: list[dict[str, Any]],
        *,
        llm_proposer: Callable[[list[dict[str, Any]], list[str]], dict[str, Any] | None] | None = None,
    ) -> dict[str, Any]:
        """Update empirical gap rates, retire/reactivate arms, and birth new arms from residuals."""
        diag = diagnose_feedback_outcomes(eval_rows, self.arms)
        gap_rates = diag["gap_rates"]
        retired: list[str] = []
        reactivated: list[str] = []
        born: list[str] = []

        for aid, arm in self.arms.items():
            g = float(gap_rates.get(aid, 0.0))
            arm.gap_rate = g
            if arm.status == "active":
                if g < self.retire_gap_threshold:
                    arm.low_gap_streak += 1
                    if arm.low_gap_streak >= self.retire_gap_streak and len(self.active_arms()) > 1:
                        arm.status = "sleeping"
                        retired.append(aid)
                        self.events.append({
                            "round": round_id, "event": "retire_low_gap", "arm": aid, "gap_rate": g
                        })
                else:
                    arm.low_gap_streak = 0
            elif arm.status == "sleeping" and g >= self.reactivate_gap_threshold:
                arm.status = "active"
                arm.low_gap_streak = 0
                arm.consecutive_rejects = 0
                reactivated.append(aid)
                self.events.append({
                    "round": round_id, "event": "reactivate", "arm": aid, "gap_rate": g
                })

        # Accumulate unique residual failures and attempt clustering to birth new arms.
        seen_keys = {(r.get("round"), r.get("task_id")) for r in self.residual_pool}
        for res in diag["residuals"]:
            key = (round_id, res["task_id"])
            if key not in seen_keys:
                self.residual_pool.append({"round": round_id, **res})
                seen_keys.add(key)

        if len(self.arms) < self.max_arms:
            # Only cluster residuals still uncovered by currently active arms.
            uncovered = [
                r for r in self.residual_pool
                if not any(
                    a.status == "active" and match_diagnosis_rule(r.get("row") or {}, a.diagnosis_rule)
                    for a in self.arms.values()
                )
            ]
            for cluster in cluster_residual_failures(uncovered, min_cluster_size=self.min_cluster_size):
                if len(self.arms) >= self.max_arms:
                    break
                new_arm = propose_dynamic_arm_from_cluster(
                    cluster,
                    self.arms,
                    born_round=round_id,
                    llm_proposer=llm_proposer,
                )
                if new_arm is not None:
                    # Compute immediate gap rate on current eval rows for optimistic scheduling.
                    matched_now = sum(
                        1 for row in eval_rows if match_diagnosis_rule(row, new_arm.diagnosis_rule)
                    )
                    new_arm.gap_rate = round(matched_now / max(1, len(eval_rows)), 4)
                    self.arms[new_arm.arm_id] = new_arm
                    born.append(new_arm.arm_id)
                    self.events.append({
                        "round": round_id,
                        "event": "birth",
                        "arm": new_arm.arm_id,
                        "cluster_size": len(cluster),
                        "gap_rate": new_arm.gap_rate,
                        "description": new_arm.description,
                    })

        # Guarantee at least one active arm.
        self.active_arms()
        return {
            "round": round_id,
            "n_tasks": diag["n_tasks"],
            "mean_reward": diag["mean_reward"],
            "success_rate": diag["success_rate"],
            "gap_rates": {aid: arm.gap_rate for aid, arm in self.arms.items()},
            "born_arms": born,
            "retired_arms": retired,
            "reactivated_arms": reactivated,
            "residual_count": len(diag["residuals"]),
            "total_residual_pool": len(self.residual_pool),
        }

    def update(
        self,
        round_id: int,
        arm_id: str,
        reward: float,
        *,
        accepted: bool = False,
        kb_changed: bool = True,
        meta: dict[str, Any] | None = None,
    ) -> None:
        if round_id != len(self.history) + 1:
            raise ValueError("Duplicate or out-of-order round")
        if arm_id not in self.arms:
            raise ValueError(f"Unknown arm: {arm_id}")
        if not math.isfinite(reward) or not -1.0 <= reward <= 1.0:
            raise ValueError("Reward must be a finite paired difference in [-1, 1]")
        arm = self.arms[arm_id]
        if accepted:
            arm.consecutive_rejects = 0
        else:
            arm.consecutive_rejects += 1
        rec = {
            "round": round_id,
            "arm": arm_id,
            "reward": float(reward),
            "accepted": bool(accepted),
            "kb_changed": bool(kb_changed),
            "gap_rate_at_pick": arm.gap_rate,
        }
        if meta:
            rec["meta"] = dict(meta)
        self.history.append(rec)

        weights, rewards, _ = self._discounted_stats()
        mean = rewards[arm_id] / max(weights[arm_id], 1e-12)
        if (
            arm.status == "active"
            and arm.consecutive_rejects >= self.retire_reject_streak
            and mean <= 0.0
            and len(self.active_arms()) > 1
        ):
            arm.status = "sleeping"
            self.events.append({
                "round": round_id,
                "event": "retire_unproductive",
                "arm": arm_id,
                "consecutive_rejects": arm.consecutive_rejects,
                "discounted_mean": round(mean, 4),
            })

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 2,
            "type": "dynamic_gap_weighted_ucb",
            "discount": self.discount,
            "exploration": self.exploration,
            "gap_floor": self.gap_floor,
            "retire_gap_threshold": self.retire_gap_threshold,
            "retire_gap_streak": self.retire_gap_streak,
            "retire_reject_streak": self.retire_reject_streak,
            "reactivate_gap_threshold": self.reactivate_gap_threshold,
            "min_cluster_size": self.min_cluster_size,
            "max_arms": self.max_arms,
            "arms": {aid: arm.to_dict() for aid, arm in self.arms.items()},
            "scores": self.arm_scores(),
            "history": list(self.history),
            "residual_pool": list(self.residual_pool),
            "events": list(self.events),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DynamicCurriculumBandit":
        arms_raw = data.get("arms") or {}
        arms = {aid: ArmSpec.from_dict(spec) for aid, spec in arms_raw.items()}
        if not arms:
            arms = {a.arm_id: a for a in default_seed_arms()}
        return cls(
            arms=arms,
            discount=float(data.get("discount", 0.85)),
            exploration=float(data.get("exploration", 0.5)),
            gap_floor=float(data.get("gap_floor", 0.05)),
            retire_gap_threshold=float(data.get("retire_gap_threshold", 0.05)),
            retire_gap_streak=int(data.get("retire_gap_streak", 2)),
            retire_reject_streak=int(data.get("retire_reject_streak", 3)),
            reactivate_gap_threshold=float(data.get("reactivate_gap_threshold", 0.15)),
            min_cluster_size=int(data.get("min_cluster_size", 3)),
            max_arms=int(data.get("max_arms", 6)),
            history=list(data.get("history") or []),
            residual_pool=list(data.get("residual_pool") or []),
            events=list(data.get("events") or []),
        )
