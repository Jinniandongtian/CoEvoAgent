"""In-process Qwen tool policy with exact sampled tokens for multi-turn GRPO.

No API re-tokenization, no fabricated log-probabilities, no external inference model.
Supports dynamic left-padded batched rollout generation and right-padded batched logps
to maximize single-GPU utilization while preserving exact GRPO token log-probabilities.
"""
from __future__ import annotations
import asyncio
import os
from contextlib import contextmanager
import contextlib
import copy
import json
import gc
import logging
import re
from uuid import uuid4


class PolicyOutputError(ValueError):
    """Model produced an invalid action (trainable failure, not infrastructure error)."""


class ContextBudgetError(RuntimeError):
    """Cannot fit the actual state; never silently truncate actions or observations."""


def text_messages(messages):
    result = copy.deepcopy(messages)
    for item in result:
        if isinstance(item.get("content"), list):
            item["content"] = "\n".join(p["text"] for p in item["content"] if p.get("type") == "text")
    return result


def fit_prompt(tokenizer, messages, tools, limit):
    """Budget the exact tool template. Keep task, tool schemas and latest observation."""
    messages = text_messages(messages)

    def encode():
        return tokenizer.apply_chat_template(messages, tools=tools, tokenize=True,
                                             add_generation_prompt=True)

    prompt = encode()
    original = len(prompt)
    if original <= limit:
        return messages, prompt, original

    # Remove an assistant and ALL its receipts together, oldest first.
    while len(prompt) > limit:
        start = next((i for i, m in enumerate(messages) if m["role"] == "assistant"), None)
        if start is None:
            break
        end = start + 1
        while end < len(messages) and messages[end]["role"] == "tool":
            end += 1
        if end == start + 1:
            break
        del messages[start:end]
        prompt = encode()

    if (len(prompt) > limit and messages and messages[-1]["role"] == "user"
            and any(m["role"] == "user" for m in messages[:-1])):
        page = messages[-1]["content"]
        if page.startswith("Current URL:"):
            # Preserve URL and trailing working memory. Never cut the task or tool JSON.
            keep = len(page) // 3
            while keep >= 64 and len(prompt) > limit:
                messages[-1]["content"] = page[:keep] + "\n[page middle omitted]\n" + page[-keep:]
                prompt = encode()
                keep = keep * 2 // 3

    if len(prompt) > limit:
        raise ContextBudgetError(f"Prompt {original} still needs {len(prompt)} tokens after compaction, budget {limit}")
    logging.warning("Compacted tool prompt %d -> %d tokens (budget %d)", original, len(prompt), limit)
    return messages, prompt, original


def parse_tool_calls(text):
    cleaned_full = text.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
    blocks = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", cleaned_full, flags=re.S)
    content = re.sub(r"<tool_call>.*?</tool_call>", "", cleaned_full, flags=re.S).strip()

    if not blocks:
        # 容错 1：允许 JSON 代码块前/后带有思维链说明文字
        fenced = re.findall(r"```(?:json)?\s*\n?(.*?)\n?```", cleaned_full, flags=re.S | re.IGNORECASE)
        if fenced:
            blocks = [b.strip() for b in fenced if b.strip()]
            # 不把大段 markdown 列表回填进 assistant.content，避免下一轮模型模仿只写列表不调工具
            content = ""

    if not blocks:
        if cleaned_full.startswith("{") and cleaned_full.endswith("}"):
            blocks = [cleaned_full]
            content = ""
        else:
            # 容错 2：从前置推理文本后提取首个合法的 {"name": ..., "arguments": ...} JSON 对象
            decoder = json.JSONDecoder()
            idx = cleaned_full.find("{")
            while idx != -1:
                try:
                    obj, end_off = decoder.raw_decode(cleaned_full[idx:])
                    if isinstance(obj, dict) and isinstance(obj.get("name"), str) and isinstance(obj.get("arguments"), (dict, str)):
                        blocks = [cleaned_full[idx : idx + end_off]]
                        content = ""
                        break
                except ValueError:
                    pass
                idx = cleaned_full.find("{", idx + 1)

    calls = []
    for block in blocks:
        try:
            obj = json.loads(block)
            if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
                raise ValueError("Tool name/arguments format")
            raw_args = obj.get("arguments")
            if isinstance(raw_args, str):
                raw_args = json.loads(raw_args)
            if not isinstance(raw_args, dict):
                raise ValueError("Tool arguments must be a JSON object")
        except (ValueError, TypeError) as exc:
            raise PolicyOutputError("Invalid tool_call JSON") from exc
        calls.append({"id": "call_" + uuid4().hex, "name": obj["name"], "arguments": raw_args})
    if not calls:
        raise PolicyOutputError("No complete tool_call in model output")
    return {"content": content, "tool_calls": calls}


@contextmanager
def reference_policy(model):
    """Evaluate base + frozen previous LoRA, without a second base model."""
    if "previous" not in getattr(model, "peft_config", {}):
        with model.disable_adapter():
            yield
        return
    active = model.active_adapter
    try:
        # PEFT set_adapter can change requires_grad. The caller uses no_grad.
        model.set_adapter("previous")
        yield
    finally:
        model.set_adapter(active)


def load_policy(model_path, precision="auto", rank=16, adapter=None, *, trainable=True, reference_adapter=None, device_index=0):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    if precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise ValueError("BF16 requires a GPU with native BF16 support; use auto or fp16")
    dtype = torch.bfloat16 if precision != "fp16" and torch.cuda.is_bf16_supported() else torch.float16
    options = dict(torch_dtype=dtype, device_map={"": device_index}, attn_implementation="sdpa",
                   local_files_only=True, trust_remote_code=False)
    if precision == "nf4":
        options["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True,
            bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
    elif precision not in {"auto", "bf16", "fp16"}:
        raise ValueError("precision must be auto, bf16, fp16 or nf4")
    model = AutoModelForCausalLM.from_pretrained(model_path, **options)
    if trainable:
        if precision == "nf4":
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        if adapter:
            model = PeftModel.from_pretrained(model, adapter, is_trainable=True)
        else:
            model = get_peft_model(model, LoraConfig(r=rank, lora_alpha=rank * 2, lora_dropout=0.0,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                bias="none", task_type="CAUSAL_LM"))
        if reference_adapter:
            model.load_adapter(reference_adapter, adapter_name="previous", is_trainable=False)
            model.set_adapter("default")
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
        model.config.use_cache = False
    else:
        if adapter:
            model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
        model.eval()
        model.config.use_cache = True
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    if device_index == 0 and int(os.getenv("SW_RL_GPUS", "1")) == 2:
        with torch.cuda.device(1):
            peer, peer_tokenizer = load_policy(model_path, precision, rank, adapter,
                trainable=trainable, reference_adapter=reference_adapter, device_index=1)
        if trainable:
            # Avoid identical sampling streams for two replicas on identical prompts.
            with torch.cuda.device(1):
                torch.cuda.manual_seed(torch.initial_seed() + 1)
            sync_trainable(model, peer)
        # Keep the replica out of the module tree and checkpoint state.
        model._rl_peer = (peer, peer_tokenizer)
        print("RL replicas ready on cuda:0 and cuda:1", flush=True)
    return model, tokenizer


def sync_trainable(model, peer):
    import torch
    with torch.no_grad():
        target = dict(peer.named_parameters())
        for name, param in model.named_parameters():
            if param.requires_grad:
                target[name].copy_(param)



def action_stopping_criteria(tokenizer, prompt_width, batch_size, device):
    from transformers import StoppingCriteria
    import torch
    class CompleteAction(StoppingCriteria):
        def __init__(self):
            self.lengths = [None] * batch_size
        def __call__(self, input_ids, scores, **kwargs):
            for i in range(batch_size):
                if self.lengths[i] is not None:
                    continue
                tokens = input_ids[i, prompt_width:].tolist()
                raw = tokenizer.decode(tokens, skip_special_tokens=False)
                if not ("}" in raw or "</tool_call>" in raw):
                    continue
                try:
                    parse_tool_calls(raw)
                except PolicyOutputError:
                    continue
                self.lengths[i] = len(tokens)
            return torch.tensor([n is not None for n in self.lengths], device=device, dtype=torch.bool)
    return CompleteAction()


class _TrajectoryPolicyView:
    """Per-trajectory policy proxy sharing one GPU batcher with isolated `steps`."""

    def __init__(self, parent: "LocalToolPolicy"):
        self._parent = parent
        self.model = parent.model
        self.steps: list[dict] = []

    def image_url_content_piece(self, image):
        return self._parent.image_url_content_piece(image)

    async def __call__(self, messages, tools=None, key=None, **kwargs):
        return await self._parent._submit_step(messages, tools=tools, steps_list=self.steps)


class LocalToolPolicy:
    def __init__(
        self,
        model,
        tokenizer,
        *,
        temperature=0.7,
        max_context=8192,
        max_new_tokens=384,
        compute_logps=True,
        rollout_batch_size=1,
        batch_wait_s=0.5,
        rollout_max_batch_tokens=32000,
    ):
        if temperature < 0 or not 0 < max_new_tokens < max_context:
            raise ValueError("Invalid sampling limits")
        if compute_logps and temperature <= 0:
            raise ValueError("compute_logps requires temperature > 0")
        if rollout_batch_size < 1:
            raise ValueError("rollout_batch_size must be >= 1")
        self.peer = None
        self._turn = 0
        pair = getattr(model, "_rl_peer", None)
        if isinstance(pair, tuple):
            self.peer = LocalToolPolicy(*pair, temperature=temperature, max_context=max_context,
                max_new_tokens=max_new_tokens, compute_logps=compute_logps,
                rollout_batch_size=rollout_batch_size, batch_wait_s=batch_wait_s,
                rollout_max_batch_tokens=rollout_max_batch_tokens)
            self.peer._leader = self
        divisor = int(os.getenv("SW_RL_DIVISOR", "1"))
        rollout_batch_size = max(1, rollout_batch_size // divisor)
        rollout_max_batch_tokens = max(1, rollout_max_batch_tokens // divisor)
        self.network = model
        self.tokenizer = tokenizer
        self.temperature = temperature
        self.max_context = max_context
        self.max_new_tokens = max_new_tokens
        self.compute_logps = compute_logps
        self.rollout_batch_size = int(rollout_batch_size)
        self.batch_wait_s = float(batch_wait_s)
        self.rollout_max_batch_tokens = int(rollout_max_batch_tokens)
        self.model = "Qwen/Qwen2.5-Coder-7B-Instruct"
        self.steps = []
        self._pending: list[dict] = []
        self._pending_event: asyncio.Event | None = None
        self._flush_task: asyncio.Task | None = None
        self._active_trajectories = 0
        self.inference_stats = {'attempted_batches': 0, 'successful_batches': 0,
                                'requests': 0, 'max_batch_size': 0, 'oom_splits': 0}

    def combined_stats(self):
        stats = dict(self.inference_stats)
        if getattr(self, "peer", None):
            for key, value in self.peer.inference_stats.items():
                stats[key] = max(stats[key], value) if key == "max_batch_size" else stats[key] + value
        return stats

    def new_trajectory(self) -> _TrajectoryPolicyView:
        self._turn += 1
        return _TrajectoryPolicyView(self.peer if self.peer and self._turn % 2 == 0 else self)

    @contextmanager
    def track_trajectory(self):
        self._active_trajectories += 1
        try:
            yield
        finally:
            self._active_trajectories = max(0, self._active_trajectories - 1)
            if self._pending_event is not None:
                self._pending_event.set()

    def _pad_token_id(self) -> int:
        pad_id = getattr(self.tokenizer, "pad_token_id", None)
        if pad_id is not None:
            return int(pad_id)
        return int(self.tokenizer.eos_token_id)

    def _eos_token_ids(self) -> set[int]:
        eos_ids: set[int] = set()
        tok_eos = getattr(self.tokenizer, "eos_token_id", None)
        if isinstance(tok_eos, int):
            eos_ids.add(tok_eos)
        elif isinstance(tok_eos, (list, tuple, set)):
            eos_ids.update(int(x) for x in tok_eos)
        gen_cfg = getattr(self.network, "generation_config", None)
        cfg_eos = getattr(gen_cfg, "eos_token_id", None) if gen_cfg is not None else None
        if isinstance(cfg_eos, int):
            eos_ids.add(cfg_eos)
        elif isinstance(cfg_eos, (list, tuple, set)):
            eos_ids.update(int(x) for x in cfg_eos)
        return eos_ids

    def image_url_content_piece(self, image):
        # Qwen2.5-Coder is text-only. The accessibility tree is already in the text.
        return {"type": "text", "text": ""}

    def _chunked_token_logps(self, logits_slice, target_ids):
        import torch
        n = int(target_ids.numel())
        values = []
        for start in range(0, n, 32):
            chunk = logits_slice[start:start + 32].float() / self.temperature
            target = target_ids[start:start + 32]
            values.append(chunk.gather(-1, target[:, None]).squeeze(-1) - chunk.logsumexp(-1))
        return torch.cat(values)

    def logps(self, prompt_ids, completion_ids):
        import torch
        device = next(self.network.parameters()).device
        ids = torch.tensor([prompt_ids + completion_ids], device=device, dtype=torch.long)
        n = len(completion_ids)
        logits = self.network(input_ids=ids, attention_mask=torch.ones_like(ids),
                              use_cache=False, logits_to_keep=n + 1).logits[0, :-1]
        labels = ids[0, -n:]
        return self._chunked_token_logps(logits, labels)

    def logps_batch(self, items, *, max_keep_span=640, max_batch_tokens=32000):
        """Right-padded batched token log-probabilities with bounded logits memory.

        In causal attention, right-padding never alters logits of real tokens, so
        every sequence produces mathematically identical log-probabilities to batch_size=1.
        """
        import torch
        if not items:
            return []
        if len(items) == 1:
            return [self.logps(items[0][0], items[0][1])]

        device = next(self.network.parameters()).device
        pad_id = self._pad_token_id()
        indexed = sorted(enumerate(items), key=lambda kv: len(kv[1][0]))

        # Partition into length-homogeneous sub-batches so `logits_to_keep` stays small.
        sub_batches: list[list[tuple[int, tuple[list[int], list[int]]]]] = []
        curr: list[tuple[int, tuple[list[int], list[int]]]] = []
        curr_min_p = 0
        curr_max_t = 0
        for idx, pair in indexed:
            p_len = len(pair[0])
            t_len = p_len + len(pair[1])
            if not curr:
                curr = [(idx, pair)]
                curr_min_p = p_len
                curr_max_t = t_len
                continue
            new_min_p = min(curr_min_p, p_len)
            new_max_t = max(curr_max_t, t_len)
            new_keep = new_max_t - new_min_p + 1
            if new_keep <= max_keep_span and (len(curr) + 1) * new_max_t <= max_batch_tokens:
                curr.append((idx, pair))
                curr_min_p = new_min_p
                curr_max_t = new_max_t
            else:
                sub_batches.append(curr)
                curr = [(idx, pair)]
                curr_min_p = p_len
                curr_max_t = t_len
        if curr:
            sub_batches.append(curr)

        results = [None] * len(items)
        for sub in sub_batches:
            if len(sub) == 1:
                orig_idx, (p_ids, c_ids) = sub[0]
                results[orig_idx] = self.logps(p_ids, c_ids)
                continue
            min_p = min(len(p) for _, (p, _) in sub)
            max_t = max(len(p) + len(c) for _, (p, c) in sub)
            keep = max_t - min_p + 1
            bsz = len(sub)
            ids = torch.full((bsz, max_t), pad_id, device=device, dtype=torch.long)
            mask = torch.zeros((bsz, max_t), device=device, dtype=torch.long)
            for b_idx, (_, (p_ids, c_ids)) in enumerate(sub):
                seq = p_ids + c_ids
                seq_len = len(seq)
                ids[b_idx, :seq_len] = torch.tensor(seq, device=device, dtype=torch.long)
                mask[b_idx, :seq_len] = 1
            logits = self.network(
                input_ids=ids,
                attention_mask=mask,
                use_cache=False,
                logits_to_keep=keep,
            ).logits
            for b_idx, (orig_idx, (p_ids, c_ids)) in enumerate(sub):
                off = len(p_ids) - min_p
                c_len = len(c_ids)
                target = ids[b_idx, len(p_ids):len(p_ids) + c_len]
                results[orig_idx] = self._chunked_token_logps(logits[b_idx, off:off + c_len], target)
            del logits, ids, mask
        return results

    def _trim_completion(self, raw_comp: list[int], eos_ids: set[int]) -> list[int]:
        for idx, tok in enumerate(raw_comp):
            if tok in eos_ids:
                return raw_comp[:idx + 1]
        return raw_comp

    def _execute_batch_sync(self, batch: list[dict]) -> list[tuple[dict, dict, object, Exception | None]]:
        import torch
        self.network.eval()
        device = next(self.network.parameters()).device
        pad_id = self._pad_token_id()
        eos_ids = self._eos_token_ids()
        bsz = len(batch)
        self.inference_stats['attempted_batches'] += 1
        self.inference_stats['max_batch_size'] = max(self.inference_stats['max_batch_size'], bsz)
        max_prompt = max(len(req["prompt"]) for req in batch)

        ids = torch.full((bsz, max_prompt), pad_id, device=device, dtype=torch.long)
        mask = torch.zeros((bsz, max_prompt), device=device, dtype=torch.long)
        for i, req in enumerate(batch):
            p = req["prompt"]
            p_len = len(p)
            # Left-padding keeps generation aligned at column `max_prompt`.
            ids[i, max_prompt - p_len:] = torch.tensor(p, device=device, dtype=torch.long)
            mask[i, max_prompt - p_len:] = 1

        gen_kwargs = dict(
            input_ids=ids,
            attention_mask=mask,
            max_new_tokens=self.max_new_tokens,
            do_sample=self.temperature > 0,
            repetition_penalty=1.0,
            use_cache=True,
            pad_token_id=pad_id,
        )
        if self.temperature > 0:
            gen_kwargs.update(temperature=self.temperature, top_p=1.0, top_k=0)
        else:
            gen_kwargs.update(temperature=None, top_p=None, top_k=None)
        from transformers import StoppingCriteriaList
        boundary = action_stopping_criteria(self.tokenizer, max_prompt, bsz, device)
        gen_kwargs["stopping_criteria"] = StoppingCriteriaList([boundary])

        with torch.no_grad():
            output = self.network.generate(**gen_kwargs)
            completions = [
                self._trim_completion(output[i, max_prompt:max_prompt + boundary.lengths[i]].tolist() if boundary.lengths[i] is not None else output[i, max_prompt:].tolist(), eos_ids)
                for i in range(bsz)
            ]
            del output, ids, mask
            if self.compute_logps:
                pairs = [(req["prompt"], comp) for req, comp in zip(batch, completions)]
                old_list = [t.cpu().tolist() for t in self.logps_batch(pairs)]
                with reference_policy(self.network):
                    ref_list = [t.cpu().tolist() for t in self.logps_batch(pairs)]
            else:
                old_list = [[] for _ in range(bsz)]
                ref_list = [[] for _ in range(bsz)]

        outcomes: list[tuple[dict, dict, object, Exception | None]] = []
        for req, completion, old, reference in zip(batch, completions, old_list, ref_list):
            prompt = req["prompt"]
            raw = self.tokenizer.decode(completion, skip_special_tokens=False)
            try:
                parse_tool_calls(raw)
                action_complete = True
            except PolicyOutputError:
                action_complete = False
            truncated = (
                len(completion) == self.max_new_tokens
                and (not completion or completion[-1] not in eos_ids)
                and not action_complete
            )

            record = {
                "messages": req["messages"],
                "tools": req["tools"],
                "prompt_ids": prompt,
                "original_prompt_length": req.get("original_prompt_length", len(prompt)),
                "completion_ids": completion,
                "old_logps": old,
                "reference_logps": reference,
                "raw_output": raw,
                "temperature": self.temperature,
                "truncated": truncated,
            }
            if record["truncated"]:
                outcomes.append((req, record, None, PolicyOutputError("Action output hit token budget before EOS")))
            else:
                try:
                    outcomes.append((req, record, parse_tool_calls(raw), None))
                except Exception as exc:
                    outcomes.append((req, record, None, exc))
        self.inference_stats['successful_batches'] += 1
        self.inference_stats['requests'] += bsz
        return outcomes

    def _execute_batch_with_retry(self, batch):
        """Retry only CUDA OOMs, outside the failed frame so its tensors can be freed."""
        import torch
        with torch.cuda.device(1 if hasattr(self, "_leader") else 0) if torch.cuda.is_available() else contextlib.nullcontext():
            return self._retry_local(batch)

    def _retry_local(self, batch):
        import torch
        rng = torch.random.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state() if torch.cuda.is_available() else None
        try:
            return self._execute_batch_sync(batch)
        except torch.cuda.OutOfMemoryError:
            if len(batch) == 1:
                logging.exception("CUDA OOM on single request: prompt_tokens=%d output_limit=%d",
                                  len(batch[0]["prompt"]), self.max_new_tokens)
                raise
        # The exception (and generate/logps traceback) must be gone before collection.
        self.inference_stats['oom_splits'] += 1
        gc.collect()
        torch.cuda.empty_cache()
        if cuda_rng is None:
            torch.random.set_rng_state(rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state(cuda_rng)
        logging.warning("CUDA OOM: splitting rollout batch %d into %d + %d",
                        len(batch), len(batch) // 2, len(batch) - len(batch) // 2)
        middle = len(batch) // 2
        return (self._execute_batch_with_retry(batch[:middle])
                + self._execute_batch_with_retry(batch[middle:]))

    def _apply_outcomes(self, outcomes: list[tuple[dict, dict, object, Exception | None]]):
        for req, record, parsed, exc in outcomes:
            req["steps_list"].append(record)
            fut = req["future"]
            if fut.done():
                continue
            if exc is not None:
                fut.set_exception(exc)
            else:
                fut.set_result(parsed)

    async def _flush_pending(self):
        loop = asyncio.get_running_loop()
        if self._pending_event is None:
            self._pending_event = asyncio.Event()
        try:
            while self._pending:
                if self.rollout_batch_size > 1:
                    deadline = loop.time() + self.batch_wait_s
                    while True:
                        leader = getattr(self, "_leader", self)
                        replicas = 2 if leader.peer else 1
                        target = min(self.rollout_batch_size, max(1, (leader._active_trajectories + replicas - 1) // replicas))
                        if len(self._pending) >= target:
                            break
                        rem = deadline - loop.time()
                        if rem <= 0:
                            break
                        self._pending_event.clear()
                        try:
                            await asyncio.wait_for(self._pending_event.wait(), timeout=rem)
                        except asyncio.TimeoutError:
                            break
                # Token-budgeted dynamic batching: packs up to rollout_batch_size short prompts
                # and automatically scales down batch size on deeper turns to prevent CUDA OOM.
                batch = []
                max_p = 0
                for req in self._pending:
                    cand_max = max(max_p, len(req["prompt"]) + self.max_new_tokens)
                    if batch and (
                        len(batch) >= self.rollout_batch_size
                        or (len(batch) + 1) * cand_max > self.rollout_max_batch_tokens
                    ):
                        break
                    batch.append(req)
                    max_p = cand_max
                del self._pending[:len(batch)]
                try:
                    # Offload GPU forward/generate to a worker thread so Playwright browsers keep
                    # advancing on the event loop in parallel and fill the next GPU batch!
                    outcomes = await asyncio.to_thread(self._execute_batch_with_retry, batch)
                    self._apply_outcomes(outcomes)
                except Exception as exc:
                    for req in batch:
                        if not req["future"].done():
                            req["future"].set_exception(exc)
                # Yield once so newly resolved futures can advance their browser steps.
                await asyncio.sleep(0)
        finally:
            self._flush_task = None
            if self._pending:
                self._flush_task = asyncio.create_task(self._flush_pending())

    async def _submit_step(self, messages, tools=None, steps_list=None):
        if not tools:
            raise RuntimeError("Training policy only supports tool actions; use deterministic retrieval and disable FastPath")
        messages, prompt, original_length = fit_prompt(
            self.tokenizer, messages, tools, self.max_context - self.max_new_tokens)
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        req = {
            "messages": messages,
            "tools": tools,
            "prompt": prompt,
            "original_prompt_length": original_length,
            "steps_list": self.steps if steps_list is None else steps_list,
            "future": fut,
        }
        if self.rollout_batch_size <= 1:
            outcomes = self._execute_batch_with_retry([req])
            self._apply_outcomes(outcomes)
            return fut.result()
        if self._pending_event is None:
            self._pending_event = asyncio.Event()
        self._pending.append(req)
        self._pending_event.set()
        if self._flush_task is None or self._flush_task.done():
            self._flush_task = asyncio.create_task(self._flush_pending())
        return await fut

    async def __call__(self, messages, tools=None, key=None, **kwargs):
        return await self._submit_step(messages, tools=tools, steps_list=self.steps)
