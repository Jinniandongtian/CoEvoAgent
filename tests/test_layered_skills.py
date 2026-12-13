"""分层技能架构（Layer 0 Atomic Primitives + Layer 1 Composite Workflows）单元测试。"""

from __future__ import annotations

import ast
import asyncio
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from skillweaver.evolution.novelty_gate import NoveltyGate
from skillweaver.evolution.replay_gate import ReplayCase, ReplayGate
from skillweaver.evolution.versioned_store import VersionedSkillStore
from skillweaver.execution.fast_path import evaluate_epistemic_commit_gate
from skillweaver.exploration.webshop_curriculum import (
    WebShopTrainCurriculum,
    verify_strict_train_test_isolation,
)
from skillweaver.create_skill_library_prompt import create_skill_library_prompt
from skillweaver.knowledge_base.code_verification import check_code
from skillweaver.knowledge_base.knowledge_base import KnowledgeBase
from skillweaver.retrieval.hybrid_router import (
    HybridSkillRouter,
    OfflineFallbackDenseBackend,
    OfflineFallbackRerankBackend,
)
from skillweaver.knowledge_base.skill_card import (
    build_skill_views,
    check_layered_budget,
    extract_skill_dependencies,
    infer_skill_layer,
    topological_sort_skills,
)


PRIM_SEARCH = '''async def prim_search_listings(page, query: str, max_pages: int = 2):
    """Search WebShop listings for query.

    Layer: atomic
    """
    await page.goto(f"/search_results?q={query}&page={max_pages}")
    text = await page.get_by_role("main").inner_text()
    return [text]
'''

PRIM_SELECT_OPTIONS = '''async def prim_select_options(page, options: list[str]):
    """Select option buttons on the current item page.

    Layer: atomic
    Precondition: already on an /item/<asin> detail page.
    """
    selected = []
    for opt in options:
        btn = page.get_by_role("button", name=opt)
        if await btn.count() > 0:
            await btn.first.click()
            selected.append(opt)
    return selected
'''

COMPOSITE_STAGE = '''async def stage_cheapest_product(page, query: str, options: list[str], max_price: float = 50.0):
    """Search and stage product options without buying.

    Layer: composite
    """
    rows = await prim_search_listings(page, query=query)
    chosen = await prim_select_options(page, options=options)
    return {"rows": rows, "options": chosen, "max_price": max_price}
'''


class TestLayeredSkillsPhase1(unittest.TestCase):
    def test_layer_inference_dependency_dag_and_topological_export(self):
        known = {"prim_search_listings", "prim_select_options", "stage_cheapest_product"}
        self.assertEqual(infer_skill_layer(PRIM_SEARCH, known), "atomic")
        self.assertEqual(infer_skill_layer(PRIM_SELECT_OPTIONS, known), "atomic")
        self.assertEqual(infer_skill_layer(COMPOSITE_STAGE, known), "composite")
        self.assertEqual(
            extract_skill_dependencies(COMPOSITE_STAGE, known),
            ["prim_search_listings", "prim_select_options"],
        )

        # Store submitted in reverse order (Composite before Atomic) must still export Atomic first!
        store = VersionedSkillStore()
        sv_comp = store.submit_draft("stage_cheapest_product", COMPOSITE_STAGE)
        store.promote("stage_cheapest_product", sv_comp.version)
        sv_p1 = store.submit_draft("prim_search_listings", PRIM_SEARCH)
        store.promote("prim_search_listings", sv_p1.version)
        sv_p2 = store.submit_draft("prim_select_options", PRIM_SELECT_OPTIONS)
        store.promote("prim_select_options", sv_p2.version)

        exported = store.export_code()
        pos_p1 = exported.index("async def prim_search_listings")
        pos_p2 = exported.index("async def prim_select_options")
        pos_comp = exported.index("async def stage_cheapest_product")
        self.assertLess(pos_p1, pos_comp)
        self.assertLess(pos_p2, pos_comp)

        # Reverse dependency lookup for cascading ReplayGate
        self.assertEqual(store.get_dependents("prim_search_listings"), ["stage_cheapest_product"])
        self.assertEqual(store.get_dependents("prim_select_options"), ["stage_cheapest_product"])

        # Round-trip save/load preserves layer & dependencies
        with tempfile.TemporaryDirectory() as tmp:
            store.save(tmp)
            reloaded = VersionedSkillStore.load(tmp)
            self.assertEqual(reloaded.get_active_verified("prim_search_listings").layer, "atomic")
            self.assertEqual(reloaded.get_active_verified("stage_cheapest_product").layer, "composite")

    def test_code_verification_layered_goto_budget_dom_and_cycles(self):
        # 1. Page-local Atomic primitive without page.goto() is ALLOWED
        v_local_atomic = check_code(PRIM_SELECT_OPTIONS, "import asyncio\n", run_type_check=False)
        self.assertEqual(v_local_atomic, [])

        # 2. Composite without direct page.goto() is ALLOWED when its Atomic dependency has page.goto()
        ctx = "import asyncio\n" + PRIM_SEARCH + "\n" + PRIM_SELECT_OPTIONS
        v_comp = check_code(COMPOSITE_STAGE, ctx, run_type_check=False)
        self.assertEqual(v_comp, [])

        # 3. Composite with heavy direct Playwright DOM scraping (>2 calls) is REJECTED
        bloated_dom_comp = '''async def heavy_dom_workflow(page, query: str):
    """Workflow doing too much direct DOM work."""
    rows = await prim_search_listings(page, query=query)
    a = await page.get_by_role("heading").inner_text()
    b = await page.get_by_role("main").inner_text()
    await page.get_by_role("button", name="Next").click()
    return [rows, a, b]
'''
        v_dom = check_code(bloated_dom_comp, ctx, run_type_check=False)
        self.assertTrue(any("direct Playwright DOM calls" in v for v in v_dom), v_dom)

        # 4. Atomic exceeding 4 business params or 80 code lines is REJECTED
        too_many_params_atomic = '''async def prim_overloaded(page, a: str, b: str, c: str, d: str, e: str):
    """Overloaded primitive."""
    await page.goto("/")
    return [a, b, c, d, e]
'''
        v_param = check_code(too_many_params_atomic, "import asyncio\n", run_type_check=False)
        self.assertTrue(any("Too many business parameters" in v for v in v_param), v_param)

        # 5. Circular dependency A -> B -> A is REJECTED
        cycle_code = '''async def comp_a(page, q: str):
    """Cycle A."""
    await page.goto("/")
    return await comp_b(page, q)

async def comp_b(page, q: str):
    """Cycle B."""
    return await comp_a(page, q)
'''
        v_cycle = check_code(cycle_code, "import asyncio\n", run_type_check=False)
        self.assertTrue(any("Circular skill dependency" in v for v in v_cycle), v_cycle)

        ordered, cycles = topological_sort_skills(
            {"comp_a": "async def comp_a(page): return await comp_b(page)", "comp_b": "async def comp_b(page): return await comp_a(page)"}
        )
        self.assertEqual(ordered, [])
        self.assertEqual(cycles, ["comp_a", "comp_b"])

    def test_novelty_gate_blocks_inplace_bloat_and_isolates_layers(self):
        gate = NoveltyGate(dup_threshold=0.70, dense_backend=OfflineFallbackDenseBackend())
        verified = [
            {
                "name": "prim_search_listings",
                "docstring": "Search WebShop listings for query.\nLayer: atomic",
                "source": PRIM_SEARCH,
            },
            {
                "name": "prim_select_options",
                "docstring": "Select option buttons on the current item page.\nLayer: atomic",
                "source": PRIM_SELECT_OPTIONS,
            },
        ]

        # 1. In-place upgrade of Atomic adding too many params (5 > 4) -> BLOCK_BLOAT!
        bloated_upgrade = '''async def prim_search_listings(page, query: str, max_pages: int = 2, min_price: float = 0.0, max_price: float = 999.0, sort_by: str = "price"):
    """Search WebShop listings with many extra filters.

    Layer: atomic
    """
    await page.goto(f"/search_results?q={query}&page={max_pages}")
    return [query, min_price, max_price, sort_by]
'''
        decs_bloat = gate.evaluate_module(bloated_upgrade, verified)
        self.assertEqual(len(decs_bloat), 1)
        self.assertFalse(decs_bloat[0].passed)
        self.assertEqual(decs_bloat[0].decision, "BLOCK_BLOAT")

        # 2. Shrinking an oversized function still has to meet the current hard limits.
        legacy_big = (
            'async def legacy_god(page, a, b, c, d, e, f, g):\n'
            '    """Legacy god function."""\n'
            '    await page.goto("/")\n'
            + "".join(f"    x_{i} = {i}\n" for i in range(105))
            + "    return [a, b, c, d, e, f, g, x_0]\n"
        )
        legacy_shrunk = (
            'async def legacy_god(page, a, b, c, d, e, f, g):\n'
            '    """Legacy god function (repaired)."""\n'
            '    await page.goto("/")\n'
            + "".join(f"    x_{i} = {i}\n" for i in range(95))
            + "    return [a, b, c, d, e, f, g, x_0]\n"
        )
        self.assertTrue(
            check_layered_budget(
                ast.parse(legacy_shrunk).body[0],
                layer="composite",
                previous=ast.parse(legacy_big).body[0],
            )
        )

        # 3. Same-layer isolation: a Layer 1 Composite calling prim_search_listings is NOT flagged as duplicate of Atomic!
        decs_comp = gate.evaluate_module(COMPOSITE_STAGE, verified)
        self.assertEqual(len(decs_comp), 1)
        self.assertTrue(decs_comp[0].passed)
        self.assertEqual(decs_comp[0].decision, "ALLOW_NEW")


class TestLayeredSkillsPhase2(unittest.TestCase):
    def test_kb_apply_topological_order_and_layered_synthesis_prompt(self):
        kb = KnowledgeBase()
        # Apply Composite BEFORE Atomic in one batch -> _apply must serialize Atomic first & populate metadata
        kb._apply(COMPOSITE_STAGE + "\n\n" + PRIM_SELECT_OPTIONS + "\n\n" + PRIM_SEARCH, reference="iter_0")
        self.assertLess(kb.code.index("async def prim_search_listings"), kb.code.index("async def stage_cheapest_product"))
        self.assertLess(kb.code.index("async def prim_select_options"), kb.code.index("async def stage_cheapest_product"))
        self.assertEqual(kb.metadata["functions"]["prim_search_listings"]["layer"], "atomic")
        self.assertEqual(kb.metadata["functions"]["stage_cheapest_product"]["layer"], "composite")
        self.assertEqual(
            kb.metadata["functions"]["stage_cheapest_product"]["dependencies"],
            ["prim_search_listings", "prim_select_options"],
        )
        kb.mark_all_as_tested()

        # Verify KnowledgeBase.update() partitions reference code into LAYER 0 and LAYER 1 sections
        captured_prompts: list[str] = []

        class DummySynthLM:
            async def __call__(self, messages, json_schema=None, key="general"):
                captured_prompts.append(messages[1]["content"])
                return {
                    "step_by_step_reasoning": "Emit a new page-local primitive and a composite using it",
                    "python_code": '''async def prim_read_price(page):
    """Read displayed item price on current item page.

    Layer: atomic
    Precondition: on /item page.
    """
    txt = await page.get_by_role("heading").inner_text()
    return txt

async def inspect_cheapest_price(page, query: str):
    """Search and read price using primitives.

    Layer: composite
    """
    rows = await prim_search_listings(page, query=query)
    price = await prim_read_price(page)
    return {"rows": rows, "price": price}
''',
                }

        asyncio.run(
            kb.update(
                lm=DummySynthLM(),
                novelty_gate=NoveltyGate(dense_backend=OfflineFallbackDenseBackend()),  # type: ignore
                task={"type": "explore", "task": "Read product price"},
                trajectory_string="step 0 ok",
                feedback="success",
                reference="iter_1",
                enable_novelty_gate=True,
                enforce_quality_gates=True,
            )
        )
        self.assertTrue(captured_prompts)
        self.assertIn("LAYER 0: ATOMIC PRIMITIVES", captured_prompts[0])
        self.assertIn("LAYER 1: COMPOSITE WORKFLOWS", captured_prompts[0])
        fn_names = {f["name"]: f["layer"] for f in kb.get_functions(force_return_all=True)}
        self.assertEqual(fn_names.get("prim_read_price"), "atomic")
        self.assertEqual(fn_names.get("inspect_cheapest_price"), "composite")

    def test_replay_gate_dag_cascading_regression_blocks_breaking_atomic_upgrade(self):
        store = VersionedSkillStore()
        prim_v1 = '''async def prim_search_listings(page, query: str):
    """Search listings and return a list of dicts.

    Layer: atomic
    """
    await page.goto(f"/search_results?q={query}")
    return [{"asin": "B001", "price": 19.9}]
'''
        comp_v1 = '''async def find_cheapest_asin(page, query: str):
    """Return cheapest ASIN from prim_search_listings.

    Layer: composite
    """
    items = await prim_search_listings(page, query=query)
    return items[0]["asin"]
'''
        sv_p1 = store.submit_draft("prim_search_listings", prim_v1, reference="iter_0")
        store.promote("prim_search_listings", sv_p1.version, regression_args={"query": "shoes"})
        sv_c1 = store.submit_draft("find_cheapest_asin", comp_v1, reference="iter_0")
        store.promote("find_cheapest_asin", sv_c1.version, regression_args={"query": "shoes"})

        # Execute Python code dynamically in-process with a dummy page
        class DummyPage:
            async def goto(self, url):
                return None

        async def local_exec(module_source: str, fn_name: str, kwargs: dict):
            ns: dict = {}
            try:
                exec(compile(module_source, "<replay>", "exec"), ns)
                out = await ns[fn_name](DummyPage(), **kwargs)
                return {"output": out, "exception": None, "recovery_count": 0}
            except Exception as e:
                return {"output": None, "exception": f"{type(e).__name__}: {e}", "recovery_count": 0}

        gate = ReplayGate(require_non_empty_receipt=True, run_type_check=False, enable_dependent_cascade=True)

        # Breaking v2 of prim_search_listings: returns list[str] instead of list[dict] -> breaks find_cheapest_asin!
        prim_v2_bad = '''async def prim_search_listings(page, query: str):
    """Search listings and return raw strings (breaks composite!).

    Layer: atomic
    """
    await page.goto(f"/search_results?q={query}")
    return ["B001 - 19.9"]
'''
        sv_p2_bad = store.submit_draft("prim_search_listings", prim_v2_bad, reference="iter_1")
        rep_bad = asyncio.run(
            gate.evaluate_and_apply(
                store=store,
                skill_name="prim_search_listings",
                draft_version=sv_p2_bad.version,
                cases=[ReplayCase(name="new_case", args={"query": "boots"})],
                executor=local_exec,
                context_code="",
                reference="iter_1",
            )
        )
        self.assertFalse(rep_bad.passed)
        self.assertEqual(rep_bad.decision, "reject")
        self.assertTrue(any(c.case_name.startswith("cascade:find_cheapest_asin") and not c.passed for c in rep_bad.case_results))
        # Baseline v1 stays active!
        self.assertEqual(store.get_active_verified("prim_search_listings").version, 1)

        # Backward-compatible v2 passes both direct and cascading composite replay!
        prim_v2_good = '''async def prim_search_listings(page, query: str, max_pages: int = 1):
    """Search listings with optional max_pages while keeping list[dict] contract.

    Layer: atomic
    """
    await page.goto(f"/search_results?q={query}&page={max_pages}")
    return [{"asin": "B001", "price": 19.9}]
'''
        sv_p2_good = store.submit_draft("prim_search_listings", prim_v2_good, reference="iter_2")
        rep_good = asyncio.run(
            gate.evaluate_and_apply(
                store=store,
                skill_name="prim_search_listings",
                draft_version=sv_p2_good.version,
                cases=[ReplayCase(name="new_case", args={"query": "boots", "max_pages": 2})],
                executor=local_exec,
                context_code="",
                reference="iter_2",
            )
        )
        self.assertTrue(rep_good.passed, rep_good.reason)
        self.assertEqual(rep_good.decision, "promote")
        self.assertTrue(any(c.case_name.startswith("cascade:find_cheapest_asin") and c.passed for c in rep_good.case_results))
        self.assertEqual(store.get_active_verified("prim_search_listings").version, sv_p2_good.version)


class TestLayeredSkillsPhase3(unittest.TestCase):
    def _build_layered_kb(self) -> KnowledgeBase:
        prim_audit_reviews = '''async def prim_read_customer_reviews(page, asin: str):
    """Read customer review ratings and verified buyer feedback on an item page.

    Layer: atomic
    """
    await page.goto(f"/item/{asin}")
    return await page.get_by_role("main").inner_text()
'''
        kb = KnowledgeBase()
        kb._apply(
            "\n\n".join([PRIM_SEARCH, PRIM_SELECT_OPTIONS, prim_audit_reviews, COMPOSITE_STAGE]),
            reference="iter_0",
        )
        kb.mark_all_as_tested()
        return kb

    def test_two_tier_retrieval_prefers_composite_and_falls_back_to_atomic(self):
        kb = self._build_layered_kb()
        router = HybridSkillRouter(
            rerank_backend=OfflineFallbackRerankBackend(),
            min_bm25_score=1.0,
        )

        # 1. Task matching Composite workflow -> Tier 1 hits ONLY Composite (no Atomic skill shadowing!),
        #    while fns_string appends a compact 1-line Layer-0 Atomic signature menu for SlowPath fallback.
        fns_t1, fns_str_t1, _ = kb.retrieve_hybrid(
            "stage cheapest product query options max_price",
            top_k=3,
            mode="bm25",
            apply_gate=True,
            router=router,
            layer_routing="two_tier",
        )
        self.assertEqual([f["name"] for f in fns_t1], ["stage_cheapest_product"])
        self.assertEqual(kb.last_retrieval_trace["tier_used"], "tier1_composite")
        self.assertEqual(kb.last_retrieval_trace["tier1_pool_size"], 1)
        self.assertEqual(kb.last_retrieval_trace["tier2_pool_size"], 3)
        self.assertEqual(kb.last_retrieval_trace["atomic_index_count"], 3)
        self.assertIn("Available Layer-0 Atomic Primitives", fns_str_t1)
        self.assertIn("prim_search_listings", fns_str_t1)
        self.assertIn("prim_select_options", fns_str_t1)

        # 2. Task NOT matching any Composite, but matching an Atomic primitive -> Tier 2 fallback returns Atomic!
        fns_t2, _, _ = kb.retrieve_hybrid(
            "read customer review ratings verified buyer feedback asin",
            top_k=3,
            mode="bm25",
            apply_gate=True,
            router=router,
            layer_routing="two_tier",
        )
        self.assertEqual([f["name"] for f in fns_t2], ["prim_read_customer_reviews"])
        self.assertEqual(kb.last_retrieval_trace["tier_used"], "tier2_atomic_fallback")
        self.assertTrue(kb.last_retrieval_trace.get("tier1_gate_triggered"))

        # 3. Completely out-of-domain task -> both tiers miss, gate returns empty list!
        fns_empty, _, _ = kb.retrieve_hybrid(
            "export quarterly tax accounting ledger to pdf",
            top_k=3,
            mode="bm25",
            apply_gate=True,
            router=router,
            layer_routing="two_tier",
        )
        self.assertEqual(fns_empty, [])
        self.assertEqual(kb.last_retrieval_trace["tier_used"], "gate_empty")

    def test_create_skill_library_prompt_uses_two_tier_for_prod_and_flat_for_explore(self):
        kb = self._build_layered_kb()

        fns_prod, _, _ = asyncio.run(
            create_skill_library_prompt(
                task={"type": "prod", "task": "stage cheapest product query options max_price"},
                knowledge_base=kb,
                lm=None,  # type: ignore
                as_reference_only=False,
                enable_retrieval_module_for_exploration=True,
                retrieval_mode="bm25",
                retrieval_top_k=3,
            )
        )
        self.assertEqual(kb.last_retrieval_trace["layer_routing"], "two_tier")
        self.assertTrue(all(f["layer"] == "composite" for f in fns_prod))

        asyncio.run(
            create_skill_library_prompt(
                task={"type": "explore", "task": "search listings and stage cheapest product"},
                knowledge_base=kb,
                lm=None,  # type: ignore
                as_reference_only=False,
                enable_retrieval_module_for_exploration=True,
                retrieval_mode="bm25",
                retrieval_top_k=3,
            )
        )
        self.assertEqual(kb.last_retrieval_trace["layer_routing"], "flat")


class TestCallerBudgetOptionBlindGateAndTrainCurriculum(unittest.TestCase):
    def test_caller_card_budget_compacts_verbose_docstrings(self):
        verbose_src = (
            'async def open_product_verbose(page, keyword: str, position: int = 1):\n'
            '    """Open a product from search results with verbose docs. Extra sentence here.\n\n'
            '    Precondition:\n'
            + "".join(f"        precondition detail line {i}\n" for i in range(10))
            + "\n    Args:\n"
            + "".join(f"        arg_{i}: very long description text " + ("x" * 90) + "\n" for i in range(10))
            + "\n    Returns:\n        dict with keys:\n"
            + "".join(f"            'key_{i}' (str): explanation of return field {i}\n" for i in range(20))
            + "\n    Raises:\n"
            + "".join(f"        AssertionError: failure case {i}\n" for i in range(10))
            + "\n    Mechanics observed:\n        internal implementation notes\n"
            + '    """\n'
            '    await page.goto("/")\n'
            '    return {"ok": True}\n'
        )
        card, notes = build_skill_views(verbose_src)
        self.assertLessEqual(len(card), 1250)
        self.assertIn("dict with keys", card)
        self.assertNotIn("internal implementation notes", card)
        self.assertIn("internal implementation notes", notes)

    def test_fast_path_blocks_option_blind_catalog_purchase_skill(self):
        blind_buy_src = '''async def purchase_first_search_result(page, keyword: str, position: int = 1):
    """Search keyword, open position, and click Buy Now immediately."""
    await page.goto("/")
    return {"purchased": True}
'''
        dec = evaluate_epistemic_commit_gate(
            skill_name="purchase_first_search_result",
            docstring="Search keyword, open position, and click Buy Now immediately.",
            fn_source=blind_buy_src,
            task_string=(
                "WebShop Shopping Task: place order for a pack of 12 blue diamond almonds "
                "that is gluten free and has the pecan flavor and price lower than $40.00."
            ),
            extract={
                "can_handle_in_one_call": True,
                "is_irreversible_commit": False,  # even if LLM denies it!
                "has_unobserved_ui_options": False,
                "ungrounded_constraints": [],
            },
            validated_args={"keyword": "blue diamond almonds", "position": 1},
        )
        self.assertFalse(dec.allowed)
        self.assertTrue(dec.is_irreversible_commit)
        self.assertTrue(any("no UI option/attribute verification" in r for r in dec.reasons), dec.reasons)

    def test_webshop_train_curriculum_enforces_strict_isolation_and_stages(self):
        from benchmarks.webshop_data import load_webshop_dataset

        _, goals, src = load_webshop_dataset()
        train_tasks = [g for g in goals if g["split"] == "train"]
        test_tasks = [g for g in goals if g["split"] == "test"]

        # 1. Real dataset passes strict zero-overlap verification
        audit = verify_strict_train_test_isolation(train_tasks, test_tasks)
        self.assertTrue(audit["strict_isolation_verified"])
        self.assertEqual(audit["overlap_task_ids"], 0)
        self.assertEqual(audit["overlap_reference_asins"], 0)
        self.assertEqual(audit["overlap_instructions"], 0)

        # 2. Any leaked test task / ASIN / wrong split MUST raise ValueError immediately
        with self.assertRaises(ValueError):
            verify_strict_train_test_isolation(train_tasks + [test_tasks[0]], test_tasks)
        leaked_asin = dict(train_tasks[0], task_id="fake_train_999", reference_asin=test_tasks[0]["reference_asin"])
        with self.assertRaises(ValueError):
            verify_strict_train_test_isolation([leaked_asin], test_tasks)

        # 3. Progressive 2-stage curriculum strictly dispatches train-only tasks
        curr = WebShopTrainCurriculum(train_tasks, test_tasks, dataset_source=src, seed=42)
        test_ids = {t["task_id"] for t in test_tasks}
        specs = [curr.next_curriculum_task() for _ in range(6)]

        self.assertEqual(specs[0].stage, "stage1_search_price_pagination")
        self.assertFalse(specs[0].requires_purchase)
        self.assertEqual(specs[1].stage, "stage1_inspect_item_details")
        self.assertFalse(specs[1].requires_purchase)
        self.assertEqual(specs[2].stage, "stage1_select_options_staging")
        self.assertFalse(specs[2].requires_purchase)
        # Stage 1 Iter 2 prioritizes a non-color/size axis (e.g., flavor/style/fit type) so skills stay data-driven
        self.assertTrue(
            any(k.lower() not in ("color", "size") for k in specs[2].goal_options.keys()),
            f"Expected non-color/size axis in Stage 1 Iter 2, got {specs[2].goal_options}",
        )
        for s in specs[3:]:
            self.assertEqual(s.stage, "stage2_end_to_end_train_purchase")
            self.assertTrue(s.requires_purchase)
        for s in specs:
            self.assertEqual(s.split, "train")
            self.assertNotIn(s.task_id, test_ids)

        with tempfile.TemporaryDirectory() as tmp:
            audit_path = curr.save_audit(tmp)
            self.assertTrue(Path(audit_path).exists())

    def test_webshop_item_page_exposes_accessible_option_groups(self):
        from fastapi.testclient import TestClient
        from benchmarks.webshop_server import app as ws_app, engine as ws_engine

        # Find any product with non-empty options (prefer non-color/size axis)
        prod = next(
            (
                p
                for p in ws_engine.products
                if any(k.lower() not in ("color", "size") for k in (p.get("options") or {}))
            ),
            next(p for p in ws_engine.products if p.get("options")),
        )
        client = TestClient(ws_app)
        resp = client.get(f"/item/{prod['asin']}")
        self.assertEqual(resp.status_code, 200)
        for opt_key in (prod.get("options") or {}).keys():
            self.assertIn(f'role="group" aria-label="{opt_key.title()}"', resp.text)

    def test_caller_card_preserves_all_parameters_and_concrete_example(self):
        src = '''async def buy_matching_item_with_options(page, query, title_fragment, max_price, required_options, max_pages=5):
    """Search WebShop, pick an affordable matching product, select its options and buy it.

    Precondition: none. collect_search_listings calls page.goto('/') first.

    Args:
        page: Playwright page object.
        query: search phrase typed verbatim, e.g.
            'binoculars & scopes for bird watching'.
        title_fragment: case-insensitive substring the product TITLE must
            contain, e.g. 'Binocular'. Essential because results are fuzzy.
        max_price: inclusive budget ceiling in dollars, e.g. 170.00.
        required_options: list of option strings, either bare labels or
            'axis=label' pairs such as 'style=15x60 HD Binoculars'.
        max_pages: safety bound on result pages walked; default 5.

    Returns:
        dict receipt:
            {
              'status': str,
              'purchased': dict,
            }

    Example:
        result = await buy_matching_item_with_options(
            page,
            'binoculars & scopes for bird watching',
            'Binocular',
            170.00,
            ['style=15x60 HD Binoculars'],
        )
        print(result['status'])
    """
    await page.goto("/")
    return {"status": "purchased", "purchased": {}}
'''
        card, _ = build_skill_views(src)
        for param in ("query:", "title_fragment:", "max_price:", "required_options:", "max_pages:"):
            self.assertIn(param, card, f"Missing parameter {param} in caller card:\n{card}")
        self.assertIn("list of option strings", card)
        self.assertIn("['style=15x60 HD Binoculars']", card)
        self.assertNotIn("required_options=<required_options>", card)

    def test_atomic_signature_index_includes_unannotated_arg_hints(self):
        from skillweaver.knowledge_base.knowledge_base import format_atomic_signature_index

        prim_select_src = '''async def prim_select_item_options(page, required_options):
    """Press clickable option buttons on the open WebShop item page and verify readback.

    Args:
        page: Playwright page object.
        required_options: list of selections, each entry either a bare option
            label or 'axis=label' (e.g. 'Color=Blue').
    """
    return {"verified": True}
'''
        prim_buy_src = '''async def prim_click_buy_now(page):
    """Press 'Buy Now' on the open WebShop item page."""
    return {"clicked": True}
'''
        atomics = [
            {
                "name": "prim_select_item_options",
                "args": {},
                "docstring": ast.get_docstring(ast.parse(prim_select_src).body[0]) or "",
                "source": prim_select_src,
                "is_synchronous": False,
            },
            {
                "name": "prim_click_buy_now",
                "args": {},
                "docstring": ast.get_docstring(ast.parse(prim_buy_src).body[0]) or "",
                "source": prim_buy_src,
                "is_synchronous": False,
            },
        ]
        idx = format_atomic_signature_index(atomics)
        self.assertIn("prim_select_item_options(page, required_options)", idx)
        self.assertIn("args: required_options: list of selections", idx)
        # Zero-arg primitive has no spurious '| args:' suffix
        buy_line = next(l for l in idx.splitlines() if "prim_click_buy_now" in l)
        self.assertNotIn("| args:", buy_line)

    def test_synthesis_template_hardens_option_contract_rules(self):
        tpl = Path("skillweaver/templates/kb_procedural_update_base.jinja").read_text(encoding="utf-8")
        self.assertIn("Never silently iterate over a `dict` as a list", tpl)
        self.assertIn("Never skip required UI options/fields on commit", tpl)
        self.assertIn("options_required", tpl)
        self.assertIn("select`/`combobox`/`listbox`", tpl)
        self.assertIn("radiogroup", tpl)
        sec3 = tpl.split("3. **Data-Driven Dynamic UI Controls", 1)[1].split("4. **Rewrite-Under-Budget", 1)[0]
        self.assertNotIn('role="group"', sec3)
        self.assertNotIn("Buy Now", sec3)

    def test_cross_domain_saas_affordance_gating_on_non_ecommerce_benchmarks(self):
        from skillweaver.execution.fast_path import classify_parameter_observability

        saas_src = '''async def update_ticket(page, query: str, assignee: str, label: str, milestone: str, priority: str, status: str, role: str, category: str, dropdown: str, tab: str):
    """Update a SaaS ticket."""
    return {"ok": True}
'''
        tiers = classify_parameter_observability(saas_src)
        self.assertEqual(tiers["query"], "task_explicit")
        for param in ("assignee", "label", "milestone", "priority", "status", "role", "category", "dropdown", "tab"):
            self.assertEqual(tiers[param], "page_affordance", f"Expected {param} to be page_affordance")

        # Rule G3 blocks blind search-and-delete on non-ecommerce SaaS tasks with filter/status constraints
        blind_delete_src = '''async def delete_first_matching_issue(page, query: str):
    """Search issues by query and delete the first result."""
    await page.goto("/issues")
    return {"deleted": True}
'''
        dec_g3 = evaluate_epistemic_commit_gate(
            skill_name="delete_first_matching_issue",
            docstring="Search issues by query and delete the first result.",
            fn_source=blind_delete_src,
            task_string="Delete the urgent high priority issue assigned to alice with label backend in the archived tab.",
            extract={
                "can_handle_in_one_call": True,
                "is_irreversible_commit": False,
                "has_unobserved_ui_options": False,
                "ungrounded_constraints": [],
            },
            validated_args={"query": "backend"},
        )
        self.assertFalse(dec_g3.allowed)
        self.assertTrue(dec_g3.is_irreversible_commit)
        self.assertTrue(any("no UI option/attribute verification" in r for r in dec_g3.reasons), dec_g3.reasons)

        # Rule G2 blocks guessing downstream dropdown/status/assignee on irreversible delete
        delete_with_filters_src = '''async def delete_filtered_ticket(page, query: str, assignee: str = "", priority: str = ""):
    """Find ticket and delete it."""
    await page.goto("/tickets")
    return {"deleted": True}
'''
        dec_g2 = evaluate_epistemic_commit_gate(
            skill_name="delete_filtered_ticket",
            docstring="Find ticket and delete it.",
            fn_source=delete_with_filters_src,
            task_string="Delete ticket assigned to Alice with priority High.",
            extract={
                "can_handle_in_one_call": True,
                "is_irreversible_commit": True,
                "has_unobserved_ui_options": False,
                "ungrounded_constraints": [],
            },
            validated_args={"query": "ticket", "assignee": "Alice", "priority": "High"},
        )
        self.assertFalse(dec_g2.allowed)
        self.assertIn("assignee", dec_g2.ungrounded_params)
        self.assertIn("priority", dec_g2.ungrounded_params)

        # Read-only query using the same SaaS filter params remains allowed on FastPath
        list_src = '''async def list_issues(page, status: str = "open", label: str = ""):
    """List matching issues."""
    await page.goto("/issues")
    return {"issues": []}
'''
        dec_read = evaluate_epistemic_commit_gate(
            skill_name="list_issues",
            docstring="List matching issues.",
            fn_source=list_src,
            task_string="List open issues with label bug.",
            extract={
                "can_handle_in_one_call": True,
                "is_irreversible_commit": False,
                "has_unobserved_ui_options": False,
                "ungrounded_constraints": [],
            },
            validated_args={"status": "open", "label": "bug"},
        )
        self.assertTrue(dec_read.allowed)

    def test_caller_card_returns_preserves_omitted_top_level_dict_keys(self):
        src = '''async def collect_search_listings(page, query: str, max_price: float, max_pages: int = 5):
    """Search catalog and return affordable listings cheapest first.

    Returns:
        dict with a stable schema (never None):
            {
              'query': str,
              'title_fragment': str,
              'pages_visited': int,
              'total_listings': int,
              'search_receipt': dict,
              'page_headers': list[str],
              'candidates': list[dict],
              'url': str,
            }
    """
    await page.goto("/")
    return {"candidates": []}
'''
        card, _ = build_skill_views(src)
        self.assertIn("other keys:", card)
        for key in ("'page_headers'", "'candidates'", "'url'"):
            self.assertIn(key, card, f"Missing omitted return key {key} in caller card:\n{card}")

    def test_act_ast_blocks_self_recursion_and_auto_returns_trailing_skill_await(self):
        from skillweaver.agent import (
            normalize_act_trailing_await_return,
            validate_act_code_ast,
        )

        # 1. Self-recursive act(page) call must be blocked before Playwright runs
        rec_code = "async def act(page):\n    await prim_next_results_page(page)\n    await act(page)\n"
        ok, exc, msg = validate_act_code_ast(rec_code)
        self.assertFalse(ok)
        self.assertIsInstance(exc, ValueError)
        self.assertIn("Recursive call `act(...)`", msg or "")

        # 2. Trailing bare skill await without return gets auto-rewritten to return await
        bare_single = "async def act(page):\n    await find_items(page, 'almonds', 40.0)\n"
        rewritten_single = normalize_act_trailing_await_return(bare_single)
        self.assertIn("return await find_items(page, 'almonds', 40.0)", rewritten_single)

        bare_multi = (
            "async def act(page):\n"
            "    await prim_search_products(page, 'toothbrush')\n"
            "    await find_items(page, 'toothbrush', 30.0)\n"
        )
        rewritten_multi = normalize_act_trailing_await_return(bare_multi)
        self.assertIn("await prim_search_products(page, 'toothbrush')", rewritten_multi)
        self.assertIn("return await find_items(page, 'toothbrush', 30.0)", rewritten_multi)

        # 3. Code that already has a return or ends in Playwright void method stays untouched
        already_returns = "async def act(page):\n    res = await find_items(page, 'q')\n    return res\n"
        self.assertEqual(normalize_act_trailing_await_return(already_returns), already_returns)

        playwright_void = "async def act(page):\n    await page.goto('/search')\n"
        self.assertEqual(normalize_act_trailing_await_return(playwright_void), playwright_void)

    def test_fix_code_formatting_upgrades_sync_def_act_and_pyright_resolves_playwright(self):
        from skillweaver.util.code_formatting import fix_code_formatting
        from skillweaver.knowledge_base.type_checking import find_type_errors

        sync_act = "def act(page):\n    await page.goto('/')\n"
        fixed = fix_code_formatting(sync_act)
        self.assertTrue(fixed.startswith("async def act(page):"), fixed)
        # Must compile cleanly without "'await' outside function"
        compile(ast.parse(fixed), "<test>", "exec")

        # Pyright with --pythonpath sys.executable resolves playwright.async_api cleanly
        code_with_import = (
            "from playwright.async_api import Page\n\n"
            "async def act(page: Page):\n"
            "    await page.goto('/')\n"
        )
        type_errs = find_type_errors(code_with_import, context="")
        self.assertFalse(
            any("reportMissingImports" in rule for _, rule, _, _ in type_errs),
            f"Unexpected missing import error: {type_errs}",
        )

    def test_unified_receipt_protocol_and_fast_path_capability_veto(self):
        import asyncio
        from unittest.mock import AsyncMock, patch
        from skillweaver.evolution.replay_gate import is_explicit_failure_receipt
        from skillweaver.execution.fast_path import FastPathExecutor
        from skillweaver.execution.receipt import (
            classify_receipt,
            infer_skill_capability,
            infer_task_required_capability,
            is_fast_path_success_receipt,
        )
        from skillweaver.knowledge_base.knowledge_base import KnowledgeBase

        # 1. Unified receipt classification
        self.assertEqual(classify_receipt({"outcome": "success", "data": {"id": 1}})[0], "success")
        self.assertTrue(is_fast_path_success_receipt({"outcome": "success", "data": {"id": 1}}))
        self.assertFalse(is_explicit_failure_receipt({"outcome": "success", "data": {"id": 1}}))

        for bad in (
            {"outcome": "incomplete", "reason": "need options"},
            {"outcome": "failure", "reason": "not found"},
            {"status": "no_match"},
            {"status": "options_required"},
            {"outcome": "success", "completed": False},
        ):
            self.assertFalse(is_fast_path_success_receipt(bad), f"Should reject {bad}")
            self.assertTrue(is_explicit_failure_receipt(bad), f"ReplayGate should reject {bad}")

        # Legacy dict without explicit success indicator: safe for Layer-0 ReplayGate, blocked from blind FastPath
        legacy_raw = {"query": "deodorant", "candidates": [{"asin": "B1"}]}
        self.assertEqual(classify_receipt(legacy_raw)[0], "legacy_unknown")
        self.assertFalse(is_fast_path_success_receipt(legacy_raw))
        self.assertFalse(is_explicit_failure_receipt(legacy_raw))

        # 2. Static capability inference & FastPath CapabilityVeto (reproducing qwen3-5_v4 bug)
        inspect_src = '''async def inspect_matching_items(page, query: str, max_price: float = 50.0):
    """Inspect matching items without clicking Buy Now.

    Capability: read
    """
    return {"outcome": "success", "data": {"items": []}}
'''
        self.assertEqual(infer_skill_capability("inspect_matching_items", source=inspect_src), "read")
        self.assertEqual(infer_task_required_capability("Buy a woody deodorant under $50"), "commit")
        self.assertEqual(infer_task_required_capability("Inspect deodorant options (do not buy)"), "read")

        kb = KnowledgeBase(code=inspect_src)
        kb.metadata["functions"]["inspect_matching_items"] = {"version": 1, "test_count": 1, "events": []}
        fn = kb.get_functions(force_return_all=True)[0]

        seen_prompts: list[str] = []

        class Hallucinating9BLM:
            async def __call__(self, messages, json_schema=None, key="general"):
                seen_prompts.append(str(messages[-1]["content"]))
                return {
                    "can_handle_in_one_call": True,
                    "is_irreversible_commit": False,
                    "has_unobserved_ui_options": False,
                    "ungrounded_constraints": [],
                    "reason": "9B hallucinated inspect_matching_items can finish purchase",
                    "args": {"query": "woody deodorant", "max_price": 50.0},
                }

        fp = FastPathExecutor(min_rerank_prob=0.70, safety_policy="audit")
        with tempfile.TemporaryDirectory() as tmp, patch(
            "skillweaver.execution.fast_path.codegen_do", new=AsyncMock()
        ) as mock_do:
            res_buy = asyncio.run(
                fp.try_execute(
                    browser=None,  # type: ignore
                    lm=Hallucinating9BLM(),  # type: ignore
                    task_string="Buy a woody deodorant under $50.00.",
                    knowledge_base=kb,
                    visible_functions=[fn],
                    retrieval_trace={"candidates": [{"name": "inspect_matching_items", "rerank_prob": 0.95}]},
                    store_dir=tmp,
                    terminal_url_patterns=["/done"],
                )
            )
            self.assertFalse(res_buy.succeeded)
            self.assertTrue(res_buy.fallback_to_slow)
            self.assertIn("CapabilityVeto", res_buy.fallback_reason)
            self.assertIn("Skill Capability (verified statically): `read`", seen_prompts[-1])
            mock_do.assert_not_awaited()

        # Genuine read-only task with unified outcome='success' IS allowed in FastPath!
        fake_ok = {
            "output": {"outcome": "success", "data": {"items": ["B005X7IXTK"]}},
            "exception": None,
            "warnings": [],
            "stdout": "",
            "recovery_results": [],
        }
        with tempfile.TemporaryDirectory() as tmp, patch(
            "skillweaver.execution.fast_path.codegen_do", new=AsyncMock(return_value=fake_ok)
        ) as mock_do_ro:
            res_ro = asyncio.run(
                fp.try_execute(
                    browser=None,  # type: ignore
                    lm=Hallucinating9BLM(),  # type: ignore
                    task_string="Read-only: inspect woody deodorant options under $50.",
                    knowledge_base=kb,
                    visible_functions=[fn],
                    retrieval_trace={"candidates": [{"name": "inspect_matching_items", "rerank_prob": 0.95}]},
                    store_dir=tmp,
                )
            )
            self.assertTrue(res_ro.succeeded)
            self.assertEqual(res_ro.receipt_outcome, "success")
            mock_do_ro.assert_awaited_once()

    def test_attempt_task_hands_off_fast_path_to_slow_path_when_terminal_url_not_reached(self):
        import asyncio
        from unittest.mock import AsyncMock, patch
        from skillweaver.attempt_task import attempt_task
        from skillweaver.execution.fast_path import FastPathResult
        from skillweaver.knowledge_base.knowledge_base import KnowledgeBase

        class FakeState:
            def __init__(self, url: str):
                self.relative_url = url
                self.title = "WebShop"
                self.id = f"state_{url}"
                self.screenshot = None
                self.accessibility_tree = {"role": "RootWebArea", "name": "WebShop", "children": []}

            def save(self, store_dir, prefix):
                return None

            def get_axtree_string(self):
                return f"URL: {self.relative_url}"

        class FakePage:
            async def wait_for_load_state(self, *args, **kwargs):
                return None

        class FakeBrowser:
            def __init__(self):
                self.active_page = FakePage()
                self.urls = ["/search", "/item/B07FYPSNH8", "/done"]
                self.idx = 0

            async def observe(self):
                u = self.urls[min(self.idx, len(self.urls) - 1)]
                self.idx += 1
                return FakeState(u)

        fake_fp_res = FastPathResult(
            attempted=True,
            succeeded=True,
            skill_name="buy_item",
            skill_capability="commit",
            receipt_outcome="success",
            python_code="async def act(page):\n    return await buy_item(page)",
            execution_result={
                "output": {"outcome": "success", "data": {"asin": "B07FYPSNH8"}},
                "exception": None,
                "warnings": [],
                "stdout": "",
                "recovery_results": [],
            },
            final_answer="Completed via Fast Path",
        )

        slow_action = {
            "step_by_step_reasoning": "Click Buy Now on staged item",
            "python_code": "async def act(page):\n    await page.get_by_role('button', name='Buy Now').click()\n",
            "terminate_with_result": "",
        }
        slow_exec = {"output": {"clicked": True}, "exception": None, "warnings": [], "stdout": "", "recovery_results": []}

        kb = KnowledgeBase(code="")
        browser = FakeBrowser()
        with tempfile.TemporaryDirectory() as tmp, patch(
            "skillweaver.attempt_task.FastPathExecutor.try_execute", new=AsyncMock(return_value=fake_fp_res)
        ), patch(
            "skillweaver.attempt_task.codegen_generate", new=AsyncMock(return_value=slow_action)
        ) as mock_gen, patch(
            "skillweaver.attempt_task.codegen_do", new=AsyncMock(return_value=slow_exec)
        ):
            states, actions = asyncio.run(
                attempt_task(
                    browser=browser,  # type: ignore
                    lm=None,  # type: ignore
                    task={"type": "prod", "task": "Buy protein shake"},
                    max_steps=4,
                    knowledge_base=kb,
                    store_dir=tmp,
                    enable_fast_path=True,
                    retrieval_mode="bm25",
                    terminal_url_patterns=["/done"],
                )
            )
        # FastPath landed on /item/B07FYPSNH8 (not /done) -> handed off as Step 0 -> SlowPath Step 1 reached /done!
        self.assertEqual(len(actions), 2)
        self.assertTrue(actions[0].get("fast_path"))
        self.assertEqual(actions[0]["terminate_with_result"], "")
        mock_gen.assert_awaited_once()
        self.assertEqual(states[-1].relative_url, "/done")


if __name__ == "__main__":
    unittest.main()
