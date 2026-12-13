import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from skillweaver.rl.runtime import tool_usage_counts
from skillweaver.rl.train_outer_webshop import enrich_feedback_row
from skillweaver.rl import hierarchical_pipeline as hp
from skillweaver.rl.validation import validation_due


class TelemetryTests(unittest.TestCase):
    def test_final_evaluation_preserves_per_skill_totals(self):
        from skillweaver.rl.eval_webshop import summarize_eval_results
        base = dict(reward=1,success=True,r_type=1,r_att=1,r_opt=1,r_price=1,steps=4,time_s=1)
        rows = [{**base,'tool_usage':{'prim_new':2}},{**base,'tool_usage':{'prim_new':1,'prim_old':3}}]
        self.assertEqual(summarize_eval_results(rows,meta={})['tool_usage'],{'prim_new':3,'prim_old':3})

    def test_validation_restores_all_rng_streams_even_on_failure(self):
        try:
            import torch
        except ImportError:
            self.skipTest('requires training environment torch')
        import random
        import numpy as np
        from skillweaver.rl.validation import preserved_rng
        random.seed(42);np.random.seed(42);torch.manual_seed(42)
        expected=(random.random(),float(np.random.rand()),float(torch.rand(())))
        random.seed(42);np.random.seed(42);torch.manual_seed(42)
        with self.assertRaises(RuntimeError):
            with preserved_rng():
                random.random();np.random.rand();torch.rand(())
                raise RuntimeError('validation failed')
        self.assertEqual((random.random(),float(np.random.rand()),float(torch.rand(()))),expected)

    def test_sequence_counts_only_executed_steps_and_never_double_counts_requests(self):
        action = {'tool_calls':[{'name':'run_skill_sequence','arguments':{'steps':[
            {'skill_name':'prim_new'},{'skill_name':'never_executed'}]}}],
            'tool_results':[{'name':'run_skill_sequence','execution_result':{'output':{'steps':[
                {'skill_name':'prim_new','arguments':{'x':1},'result':{'output':{'status':'not_offered'}}}]}}}]}
        self.assertEqual(tool_usage_counts([action]),{'run_skill_sequence':1,'prim_new':1})
        row = enrich_feedback_row({'task_id':'t'},dict(r_type=1,r_att=1,r_opt=0,r_price=1),[action])
        self.assertEqual(row['not_offered_count'],1)
        self.assertEqual(row['tool_usage']['prim_new'],1)

    def test_validation_rejections_are_not_executions(self):
        action={'tool_calls':[{'name':'prim_new'}],'tool_results':[
            {'name':'prim_new','validation_error':'wrong args','execution_result':{}}]}
        self.assertEqual(tool_usage_counts([action]),{})
        direct={'tool_calls':[{'name':'prim_new'}],'tool_results':[
            {'name':'prim_new','validation_error':None,'execution_result':{'exception':'browser error'}}]}
        self.assertEqual(tool_usage_counts([direct]),{'prim_new':1})

    def test_validation_schedule(self):
        self.assertEqual([n for n in range(1,9) if validation_due(n,2)],[2,4,6,8])
        self.assertFalse(validation_due(0,2))
        self.assertFalse(validation_due(8,0))


class PipelineTests(unittest.TestCase):
    def prepare(self, root):
        outer=root/'outer';outer.mkdir()
        adapter=root/'pi1';adapter.mkdir();(adapter/'adapter_config.json').write_text('{}')
        for name in ('kb_initial','kb_final'):
            d=outer/name;d.mkdir()
            value = 1 if name == 'kb_initial' else 2
            (d/'kb_post_code.py').write_text(f'async def prim_a(page):\n    return {value}\n')
            (d/'kb_post_metadata.json').write_text('{"functions":{"prim_a":{"test_count":1}}}')
        (outer/'outer_summary.json').write_text(json.dumps({'completed_rounds':8,
            'final_kb_sha256':hp.kb_fingerprint(outer/'kb_final/kb_post')}))
        (outer/'progress.json').write_text('{"phase":"complete"}')
        (outer/'run_config.json').write_text(json.dumps({'run_id':'outer','protocol':hp.PROTOCOL+'_outer_paired_v2',
            'args':{'student_adapter':str(adapter),'manifest':'manifest-v3'}}))
        return argparse.Namespace(output=str(root/'pipeline'),outer_run=str(outer),student_adapter=str(adapter),resume=False)

    def test_automatic_training_then_three_comparisons_and_resume_skips_completed(self):
        with tempfile.TemporaryDirectory() as tmp:
            args=self.prepare(Path(tmp));commands=[]
            args.generation=3
            args.initial_kb=str(Path(args.outer_run)/'kb_initial/kb_post')
            def runner(cmd, log):
                commands.append(cmd)
                out=Path(cmd[cmd.index('--output')+1]);out.mkdir(parents=True,exist_ok=True)
                if 'scripts/rl/run_train.sh' in cmd:
                    self.assertEqual(cmd[cmd.index('--max-new-tokens')+1],'384')
                    cfg=json.loads(Path(cmd[cmd.index('--config')+1]).read_text())
                    self.assertEqual((cfg['inner_rounds'],cfg['validation_every']),(8,2))
                    self.assertEqual(cmd[cmd.index('--learning-rate')+1], '4e-6')
                    manifest='configs/rl/webshop_v1/split_manifest_v3.json'
                    data=json.loads(Path(manifest).read_text())
                    (out/'run_config.json').write_text(json.dumps({'run_id':'train','compatibility':'c',
                        'config':cfg,'args':{'manifest':manifest},'manifest_sha256':data['manifest_sha256'],
                        'evaluation_contract':{}}))
                    from skillweaver.rl.validation import select_checkpoint
                    ids=data['splits']['train_feedback']
                    for n in (2,4,6,8):
                        ck=out/f'checkpoints/round_{n:03d}'
                        (ck/'adapter').mkdir(parents=True)
                        (ck/'complete.json').write_text(json.dumps({'completed_round':n, 'compatibility':'c'}))
                        (ck/'adapter/adapter_config.json').write_text(json.dumps({'n':n}))
                        vd=out/f'validation/round_{n:03d}'
                        vd.mkdir(parents=True)
                        good=61 if n==2 else 57
                        rows=[dict(task_id=t, reward=1 if i<good else (.50 if n==2 else .85))
                              for i,t in enumerate(ids)]
                        (vd/'summary.json').write_text(json.dumps(dict(split='train_feedback',num_tasks=80,
                            mean_reward=sum(r['reward'] for r in rows)/80,success_rate=good/80,rows=rows)))
                    choice=select_checkpoint(out,[2,4,6,8],ids,'c')
                    self.assertEqual(choice['selected_round'],4)
                    self.assertGreater(choice['candidates'][-1]['score'],choice['candidates'][0]['score'])
                    (out/'checkpoint_selection.json').write_text(json.dumps(choice))
                    (out/'status.json').write_text('{"phase":"complete","selected_round":4}')
                else:
                    source=Path(cmd[cmd.index('--compare-run')+1]);meta=json.loads((source/'run_config.json').read_text())
                    if out.name == 'pi3_new_kb':
                        self.assertIn('round_004',meta['provenance']['source_adapter'])
                    (out/'summary.json').write_text(json.dumps({'num_tasks':50,'avg_reward':.8,
                        'success_rate':.5,'avg_steps':4,'evaluation_contract':meta['evaluation_contract'],'source_run_id':meta['run_id']}))
            with patch.object(hp,'run_command',side_effect=runner):
                hp.run_pipeline(args)
                self.assertEqual(len(commands),4)
                self.assertIn('run_train.sh',commands[0][1])
                args.resume=True;hp.run_pipeline(args)
                self.assertEqual(len(commands),4)
            self.assertEqual(json.loads((Path(args.output)/'pipeline_status.json').read_text())['phase'],'complete')
            comparison=json.loads((Path(args.output)/'comparison.json').read_text())
            self.assertEqual(set(comparison['groups']),{'pi2_old_kb','pi2_new_kb','pi3_new_kb'})

    def test_unchanged_library_skips_training_and_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            args=self.prepare(Path(tmp))
            outer=Path(args.outer_run)
            (outer/'kb_initial/kb_post_code.py').write_text((outer/'kb_final/kb_post_code.py').read_text())
            with patch.object(hp,'run_command') as run:
                hp.run_pipeline(args)
                run.assert_not_called()
            self.assertTrue(json.loads((Path(args.output)/'pipeline_status.json').read_text())['training_skipped'])

    def test_training_failure_cannot_fall_through_to_test_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            args=self.prepare(Path(tmp))
            with patch.object(hp,'run_command',side_effect=subprocess.CalledProcessError(1,['train'])) as run:
                with self.assertRaises(subprocess.CalledProcessError):hp.run_pipeline(args)
                self.assertEqual(run.call_count,1)
            self.assertEqual(json.loads((Path(args.output)/'pipeline_status.json').read_text())['phase'],'failed')

    def test_partial_outer_stage_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            args=self.prepare(Path(tmp))
            (Path(args.outer_run)/'progress.json').write_text('{"phase":"explore"}')
            with patch.object(hp,'run_command') as run:
                with self.assertRaises(ValueError):hp.run_pipeline(args)
                run.assert_not_called()
