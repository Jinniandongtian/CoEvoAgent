"""Measure actual BF16/QLoRA action-token forward/backward peak memory.

Synthetic contexts test memory and gradients only, not task quality or RL gains.
"""
import argparse
import gc
import json
from pathlib import Path
import time


def main():
    import torch
    from .local_policy import load_policy, LocalToolPolicy, parse_tool_calls
    from .grpo import update_batch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default="/root/autodl-tmp/models/Qwen2.5-Coder-7B-Instruct")
    parser.add_argument("--precision", choices=["auto", "bf16", "fp16", "nf4"], default="auto")
    parser.add_argument("--lengths", default="2048,4096,8192,12288")
    parser.add_argument("--completion-tokens", type=int, default=384)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    started = time.time()
    model, tokenizer = load_policy(args.model_path, args.precision)
    policy = LocalToolPolicy(model, tokenizer)
    report = {"gpu": torch.cuda.get_device_name(), "precision": args.precision, "compute_dtype": "bf16" if torch.cuda.is_bf16_supported() and args.precision != "fp16" else "fp16",
              "load_seconds": time.time()-started,
              "parameters": sum(p.numel() for p in model.parameters()),
              "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
              "loaded_gib": torch.cuda.memory_allocated()/2**30, "probes": []}
    scaler = torch.cuda.amp.GradScaler(enabled=not torch.cuda.is_bf16_supported())
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5)
    unit = tokenizer.encode("Current page: size Small; color Blue; price $20. Select requested options. ", add_special_tokens=False)
    for length in map(int, args.lengths.split(",")):
        try:
            n = args.completion_tokens
            if length <= n:
                raise ValueError("Context length must exceed action length")
            prompt = (unit * (length // len(unit)+1))[:length-n]
            completion = (unit * (n // len(unit)+1))[:n]
            model.eval()
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            with torch.no_grad():
                old = policy.logps(prompt, completion).cpu().tolist()
                with model.disable_adapter():
                    reference = policy.logps(prompt, completion).cpu().tolist()
            trainable = next(p for name,p in model.named_parameters() if "lora_B" in name)
            before = trainable.detach().clone()
            row = {"advantage": 1.0, "steps": [{"prompt_ids": prompt, "completion_ids": completion,
                    "old_logps": old, "reference_logps": reference}]}
            stats = update_batch(policy, optimizer, [row], scaler=scaler)
            changed = bool((before != trainable.detach()).any())
            if not changed or stats["grad_norm"] <= 0:
                raise RuntimeError("LoRA did not receive an actual parameter update")
            del before
            item = {"context_tokens": length, "completion_tokens": n, "seconds": time.time()-t0,
                    "peak_allocated_gib": torch.cuda.max_memory_allocated()/2**30,
                    "peak_reserved_gib": torch.cuda.max_memory_reserved()/2**30,
                    "parameter_changed": changed, "status": "ok", **stats}
        except torch.cuda.OutOfMemoryError:
            optimizer.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
            item = {"context_tokens": length, "status": "oom"}
        report["probes"].append(item)
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(report, indent=2))
        print(json.dumps(item), flush=True)
        if item["status"] == "oom":
            break


if __name__ == "__main__":
    main()
