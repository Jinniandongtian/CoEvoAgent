"""Load migrated LoRA and verify one real GPU function-call completion."""
import asyncio
import json
from pathlib import Path
import torch
from skillweaver.rl.local_policy import load_policy, LocalToolPolicy

async def main():
    root=Path('/root/autodl-tmp/SkillWeaver')
    adapter=root/'logs/rl_grpo_v2_384_oom_retry/checkpoints/round_020/adapter'
    model,tok=load_policy('/root/autodl-tmp/models/Qwen2.5-Coder-7B-Instruct','auto',adapter=str(adapter),trainable=False)
    policy=LocalToolPolicy(model,tok,temperature=0,max_new_tokens=384,compute_logps=False)
    tools=[{'type':'function','function':{'name':'prim_search_products','description':'Search products by query.', 'parameters':{'type':'object','properties':{'query':{'type':'string'},'page_number':{'type':'integer'}},'required':['query']}}}]
    output=await policy([{'role':'system','content':'Use the provided tool to search for the requested product.'},{'role':'user','content':'Search for blue running shoes.'}],tools=tools)
    report={'adapter':str(adapter),'gpu':torch.cuda.get_device_name(),'output':output,'peak_reserved_gib':torch.cuda.max_memory_reserved()/2**30}
    (root/'deployment_reports/youyun/trained_policy_probe.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)

asyncio.run(main())
