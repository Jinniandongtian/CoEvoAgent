import ast
import asyncio
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock

from skillweaver.rl.grpo import training_reward, group_advantages
from skillweaver.rl.schedule import training_schedule
from skillweaver.rl.train_outer_webshop import evaluate_candidate
from skillweaver.rl.local_policy import reference_policy
from skillweaver.knowledge_base.skill_card import infer_skill_layer
from skillweaver.knowledge_base.code_verification import check_code
from skillweaver.execution.schema_guard import validate_skill_arguments
from skillweaver.evolution.novelty_gate import NoveltyGate, extract_ast_fingerprint
from skillweaver.evolution.novelty_validation import validate_capability_case


class JointTrainingTests(unittest.TestCase):
    def test_success_step_and_actual_strata(self):
        self.assertAlmostEqual(training_reward(.85), .5525)
        self.assertEqual(training_reward(1), 1)
        self.assertAlmostEqual(training_reward(.999), .99935)
        self.assertLess(training_reward(.9989), .65)
        self.assertEqual(group_advantages([training_reward(.85)]*6), [0]*6)
        manifest = json.loads(Path('configs/rl/webshop_v1/split_manifest_v3.json').read_text())
        cfg = json.loads(Path('configs/rl/joint_webshop.json').read_text())
        rows = training_schedule(manifest, dict(cfg, inner_rounds=16))['rounds']
        tasks = {t['task_id']:t for t in manifest['tasks']}
        for row in rows:
            ids = set(row['task_ids'])
            self.assertEqual(len(ids), 8)
            self.assertTrue(ids <= set(manifest['splits']['train_rl']))
            self.assertEqual(sorted(min(2, len(tasks[t]['goal_options'])) for t in ids), [0,1,1,1,2,2,2,2])
        self.assertEqual([r['task_ids'] for r in rows[8:]],
                         [r['task_ids'] for r in training_schedule(manifest, dict(cfg,schedule_offset=8))['rounds']])

    def test_gate_uses_only_full_mean_reward(self):
        pool = [dict(task_id=i,goal_options={'size':'S','color':'red'} if i%2 else {}) for i in range(80)]
        def run(new, gain=.01, calls=3, opt=1, lose=False):
            seen = []
            async def evaluate(tasks):
                seen.append(len(tasks))
                rows = [dict(task_id=t['task_id'],reward=.5,r_opt=1,decision_steps=5,tool_usage={}) for t in tasks]
                if lose and not tasks[0]['task_id']:
                    rows[0]['reward'] = 1
                return rows, [dict(r, reward=.5+gain, r_opt=opt, decision_steps=4,
                                   tool_usage={'batch':int(r['task_id'] >= 80-calls)}) for r in rows]
            result, _, _ = asyncio.run(evaluate_candidate(pool[:20],pool,new,evaluate))
            if not result["accept"]:
                self.assertLessEqual(result["bandit_reward"],0)
            else:
                self.assertEqual(result["bandit_reward"],result["delta_reward"])
            return result['accept'], seen
        self.assertEqual(run(['batch']), (True,[20,60]))
        self.assertEqual(run([],gain=0), (False,[20,60]))
        self.assertTrue(run(['batch'],calls=2)[0])
        self.assertTrue(run(['batch','unused'])[0])
        self.assertTrue(run([],gain=.009)[0])
        self.assertTrue(run([],gain=.1,lose=True)[0])
        self.assertTrue(run([],opt=.5)[0])
        self.assertTrue(run([],calls=0)[0])

    def test_real_adapter_isolation(self):
        try:
            import torch
            from transformers import Qwen2Config, Qwen2ForCausalLM
            from peft import LoraConfig, get_peft_model
        except ImportError:
            self.skipTest('requires CPU torch, transformers and peft')
        from skillweaver.rl.checkpoint import save_checkpoint
        with tempfile.TemporaryDirectory() as tmp:
            config = Qwen2Config(vocab_size=32, hidden_size=16, intermediate_size=32,
                                 num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=2)
            model = get_peft_model(Qwen2ForCausalLM(config), LoraConfig(
                r=2, target_modules=['q_proj','v_proj'], task_type='CAUSAL_LM'))
            model.eval()
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if 'lora_B' in name:
                        param.fill_(.03)
            model.save_pretrained(tmp)
            model.load_adapter(tmp, adapter_name='previous', is_trainable=False)
            model.set_adapter('default')
            optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=.01)
            ids = torch.tensor([[1,2,3]])
            original = model(ids).logits.detach().clone()
            model(ids).logits[0,-1,0].backward()
            optimizer.step()
            self.assertFalse(torch.equal(original,model(ids).logits))
            with torch.no_grad(), reference_policy(model):
                torch.testing.assert_close(original,model(ids).logits)
            self.assertEqual(model.active_adapter,'default')
            self.assertFalse(any(p.requires_grad for n,p in model.named_parameters() if '.previous.' in n))
            ck = save_checkpoint(tmp,1,model,optimizer,torch.amp.GradScaler('cpu',enabled=False),'snapshot')
            self.assertTrue((ck/'adapter/adapter_model.safetensors').exists())
            self.assertFalse((ck/'adapter/previous').exists())


class BatchNoveltyTests(unittest.TestCase):
    old = '''async def prim_choose(page, label: str):
    """Pick one."""
    await page.get_by_role("button", name=label).click()
    return {"ok": True}
'''
    batch = '''async def choose_all(page, options: dict[str, str]):
    """Choose all options.
    Layer: composite
    Precondition: item page.
    """
    for label in options.values():
        await prim_choose(page, label)
    return {"outcome": "success"}
'''

    def test_reject_mislayered_skills_and_preserve_batch(self):
        bad = self.batch.replace('choose_all','prim_choose_all').replace('composite','atomic')
        self.assertEqual(infer_skill_layer(bad,['prim_choose']), 'composite')
        self.assertTrue(any('Rename' in v for v in check_code(bad,self.old,run_type_check=False)))
        self.assertEqual(check_code(self.batch,self.old,run_type_check=False),[])
        self.assertTrue(validate_skill_arguments(self.batch,{'options':{'Color':'Red'}}).valid)
        self.assertFalse(validate_skill_arguments(self.batch,{'options':{'Color':['Red']}}).valid)
        fp = extract_ast_fingerprint(ast.parse(self.batch).body[0],{'prim_choose'},{'prim_choose':self.old})
        self.assertTrue({'flow:batch_skill','input:dict','effect:mutate'} <= fp.op_tokens)
        from skillweaver.retrieval.hybrid_router import OfflineFallbackDenseBackend
        gate = NoveltyGate(dense_backend=OfflineFallbackDenseBackend())
        library = [dict(name='prim_choose',source=self.old,docstring='Pick one.',args={})]
        self.assertEqual(gate.evaluate_module(self.batch,library)[0].decision,'ALLOW_NEW')
        self.assertFalse(gate.evaluate_module(bad,library)[0].passed)
        alias = 'async def alias(page,label:str):\n    return await prim_choose(page,label)'
        self.assertEqual(gate.evaluate_module(alias,library)[0].decision,'BLOCK_LOW_VALUE')
        checked = 'async def checked(page,label:str):\n    r = await prim_choose(page,label)\n    return r["ok"] == True'
        self.assertEqual(gate.evaluate_module(checked,library)[0].decision,'ALLOW_NEW')
        upgrade = self.old.replace('label: str)', 'label: str = "", options: dict[str, str] | None = None)').replace(
            '    await page.', '    for label in (options or {"":label}).values():\n        await page.')
        self.assertEqual(check_code(upgrade,self.old,run_type_check=False),[])
        self.assertEqual(gate.evaluate_module(upgrade,library)[0].decision,'ALLOW_UPGRADE')
        self.assertTrue(validate_skill_arguments(upgrade,{'label':'S'}).valid)
        self.assertTrue(validate_skill_arguments(upgrade,{'options':{'Size':'S'}}).valid)

    def test_verifier_repair_and_single_call_contract(self):
        from skillweaver.evolution.novelty_gate import NoveltyDecision
        good = dict(args={'options':{'Color':'Red'}}, difference='Check selection',
                    setup_code='async def setup(page): pass',
                    baseline_code='async def baseline(page): return await prim_choose(page,"Red")',
                    verifier_code='async def verify(page,result): return bool(result.get("ok"))')
        invalid = dict(good,verifier_code='async def verify(page,result): return True')
        def response(case):
            return {'review':json.dumps(dict(add=True,rationale='checks all',cases=[case]))}
        lm = AsyncMock(side_effect=[response(invalid),response(good)])
        decision = NoveltyDecision('choose_all','BLOCK_DUPLICATE',False,nearest_skills=['prim_choose'])
        asyncio.run(NoveltyGate().review_high_similarity(
            [decision],self.batch,[{'name':'prim_choose','source':self.old}],lm))
        self.assertEqual(lm.await_count,2)
        self.assertEqual(decision.decision,'REQUIRE_REPLAY')
        with self.assertRaises(ValueError):
            validate_capability_case(dict(good,baseline_code='async def baseline(page):\n    for x in [1,2]: await prim_choose(page,x)\n    return x'),{'prim_choose'})

    def test_replay_checks_two_real_selections_against_one_scalar_call(self):
        from skillweaver.evolution.replay_gate import ReplayGate, ReplayCase
        from skillweaver.evolution.versioned_store import VersionedSkillStore

        async def execute(source, name, args):
            namespace = {}
            exec(source, namespace)
            return {"output": await namespace[name]([], **args)}

        old = self.old.replace('await page.get_by_role("button", name=label).click()', 'page.append(label)')
        candidate = self.batch.replace('return {"outcome": "success"}',
                                       'return {"ok": all(v in page for v in options.values())}')
        options = {'Size':'S','Color':'Red'}
        case = dict(args={'options':options}, difference='Both axes selected in one decision',
                    setup_code='async def setup(page): page.clear()',
                    baseline_code='async def baseline(page): return await prim_choose(page,"S")',
                    verifier_code='async def verify(page,result): return set(page) == {"S","Red"}')
        store = VersionedSkillStore()
        store.promote('prim_choose',store.submit_draft('prim_choose',old).version)
        draft = store.submit_draft('choose_all',candidate)
        report = asyncio.run(ReplayGate(run_type_check=False).evaluate_and_apply(
            store,'choose_all',draft.version,[ReplayCase('batch',case['args'])],execute,
            context_code=store.export_code(),novelty_cases=[case]))
        self.assertTrue(report.passed,report.reason)
        self.assertEqual(report.to_dict()['one_call_replay'],
                         dict(cases=1,candidate_success_rate=1,baseline_success_rate=0))
