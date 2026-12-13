"""Cross-cycle training curriculum. No final evaluation inputs."""
from collections import Counter
from pathlib import Path
import json
import random

from .data import select_tasks
from .runtime import atomic_json
from .curriculum_bandit import ArmSpec, default_seed_arms, match_diagnosis_rule


def read(path):
    return json.loads(path.read_text())


def difficulty(engine, task):
    from benchmarks.webshop_reward import compute_webshop_reward
    products = engine.search(task['query'])[0]
    scores = []
    for product in products:
        available = {k.casefold(): {str(v).casefold() for v in values}
                     for k, values in product['options'].items()}
        selected = {k: v for k, v in task['goal_options'].items()
                    if str(v).casefold() in available.get(k.casefold(), set())}
        scores.append(compute_webshop_reward(product, selected, task))
    first = scores[0]
    better = [r for r in scores[1:] if r.reward > first.reward and r.r_type > 0]
    tags = []
    if better:
        tags.append('compare')
    for key, tag in [('r_price','budget'), ('r_att','attribute'), ('r_opt','option')]:
        if any(getattr(r,key) > getattr(first,key) for r in better):
            tags.append(tag)
    return tags


def plan(manifest, cfg, adapter):
    from benchmarks.webshop_env import WebShopEngine
    engine = WebShopEngine()
    tasks = select_tasks(manifest, 'train_rl', training=True)
    tags = {t['task_id']: difficulty(engine, t) for t in tasks}
    history = []
    seen = set()
    while adapter:
        root = Path(adapter).parents[2]
        if root in seen or not (root/'run_config.json').exists():
            break
        seen.add(root)
        meta = read(root/'run_config.json')
        history.append(Counter(t for r in meta['schedule']['rounds'] for t in r['task_ids'] if t in tags))
        adapter = meta['args'].get('init_adapter')
    if not history:
        raise ValueError('Missing prior GRPO schedule')
    rng = random.Random(cfg['seed'])
    available = {t['task_id']:min(2,len(t['goal_options'])) for t in tasks}
    rounds = []
    for _ in range(cfg['inner_rounds']):
        quota = list(cfg['option_axis_quota'])
        chosen = []
        counts = Counter()
        while sum(quota):
            def rank(t):
                # Exhaust unseen tasks first, then avoid the immediately preceding cycle.
                reuse = sum(h[t] for h in history)
                needs = sum(weight for tag, limit, weight in [('budget',2,4),('compare',3,2),
                    ('attribute',1,1),('option',1,1)] if counts[tag]<limit and tag in tags[t])
                return (bool(history[0][t]), reuse, -needs, rng.random())
            tid = min((t for t in available if quota[available[t]]), key=rank)
            quota[available.pop(tid)] -= 1
            chosen.append(tid)
            counts.update(tags[tid])
        rng.shuffle(chosen)
        rounds.append(chosen)
    return dict(rounds=rounds, tags=tags, previous_counts=[dict(h) for h in history],
                manifest=manifest['manifest_sha256'])


def topics():
    arms = {a.arm_id:a for a in default_seed_arms()}
    for name, rule, guide in [
        ('candidate_backtracking',dict(max_items_opened=1,miss_any=['price','type','att'],require_bought=True),
         'Compare alternative candidates before committing when price, type or attributes conflict.'),
        ('search_refinement',dict(require_not_in_page1=True),
         'Refine the query or paginate when candidates do not meet the constraints.'),
        ('option_recovery',dict(require_tags=['not_offered']),
         'If a required option is unavailable, inspect another candidate instead of repeating the click.')]:
        arms[name] = ArmSpec(name, guide, guide, rule, origin='dynamic')
    return arms


async def review(root, manifest, lm):
    root = Path(root)
    selection = read(root/'checkpoint_selection.json')
    n = selection['selected_round']
    rows = read(root/f'validation/round_{n:03d}/summary.json')['rows']
    ids = {r['task_id'] for r in rows}
    if len(ids)!=len(rows) or not ids or not ids <= set(manifest['splits']['train_feedback']):
        raise ValueError('Invalid feedback evidence')
    arms = topics()
    counts = {k:sum(match_diagnosis_rule(r,a.diagnosis_rule) for r in rows) for k,a in arms.items()}
    report = dict(manifest=manifest['manifest_sha256'], selected_round=n, total=len(rows),
                  counts=counts, failures=dict(Counter(r['failure_summary'] for r in rows if r['reward']<1)))
    eligible = [k for k,v in counts.items() if v/len(rows)>=.05]
    if not eligible:
        eligible = [max(counts,key=counts.get)]
    prompt = ('Review these aggregate training-side failure logs. Return JSON with priority '
              '(ordered list of up to three distinct eligible topic IDs) and rationale '
              '(short Chinese explanation of missing abilities). Topics may overlap. '
              + json.dumps(dict(report=report, eligible=eligible, descriptions={k:a.description for k,a in arms.items()})))
    try:
        result = await lm([dict(role='user',content=prompt)], json_mode=True, key='joint_review')
        priority = list(dict.fromkeys(k for k in result['priority'] if k in eligible))[:3]
        if not priority:
            raise ValueError('No valid topic')
        report.update(priority=priority, rationale=str(result['rationale'])[:600], source='teacher')
    except Exception as exc:
        report.update(priority=sorted(eligible,key=counts.get,reverse=True)[:3],
                      source='frequency', error=type(exc).__name__)
    atomic_json(root/'next_topics.json',report)
    return report


def apply_review(bandit, report):
    catalog = topics()
    for name in report['priority']:
        if name not in bandit.arms and len(bandit.arms)<bandit.max_arms:
            bandit.arms[name] = catalog[name]
    for name,arm in bandit.arms.items():
        if name in report['priority']:
            arm.status = 'active'
        elif name in catalog and report['counts'][name]/report['total']<.05:
            arm.status = 'sleeping'
    bandit.active_arms()
    bandit.events.append(dict(round=0,event='previous_cycle_review',arm=','.join(report['priority'])))
