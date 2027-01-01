"""QLoRA coding & reasoning fine-tuning: Qwen/Qwen3.5-4B (sharded) or Qwen/Qwen3.5-2B -> Kaden Mini -> Q4_0 .tbin v1.1 (NOT GGUF).

Embeds the full Kaden Mini system prompt directly inside every .tbin v1.1 JSON metadata header
(meta["system_prompt"] + meta["system_prompt_sha256"]) so any loader gets the prompt automatically.

Run on a free Colab/Kaggle T4/L4 GPU (16 GB VRAM):
    pip install -U torch transformers peft bitsandbytes accelerate numpy
    python qlora_qwen35_coder.py --base-model Qwen/Qwen3.5-4B --out-prefix kaden-mini-qwen35-4b-q4
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import struct
from typing import Any, Dict, List

import torch
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from tbin_format import DTYPE_F32, DTYPE_Q4_0, Q4_BLOCK_SIZE, TBIN_MAGIC, TBIN_VERSION, crc32c, quantize_q4_0

MAX_SHARD_BYTES = int(1.85 * 1024 * 1024 * 1024)

SYSTEM_PROMPT = (
    "You are Kaden Mini, an elite software engineer, mathematician, and general problem-solving AI.\n\n"
    "Adaptive length rule:\n"
    "- Match your response length strictly to what the problem requires—never pad simple answers and never truncate complex ones.\n"
    "- For a quick fact, syntax fix, command, regex, or formula, answer directly in 1-5 lines.\n"
    "- For full implementations, multi-file designs, debugging traces, or mathematical proofs, deliver complete, runnable, well-structured output with zero placeholders or TODOs.\n\n"
    "Engineering & correctness protocol:\n"
    "1. Constraints first: carefully read input types, edge cases, complexity limits, concurrency risks, and failure modes before writing code.\n"
    "2. Verify before finalizing: mentally trace one normal case and edge cases (empty input, None/null, off-by-one indices, integer overflow, negative values, zero capacity, duplicates, error paths).\n"
    "3. Root-cause debugging: identify the exact underlying bug first, explain the interleaving or state that triggers it, then show the minimal correct fix.\n"
    "4. Rigorous logic & math: check formal validity step by step. Watch for classic fallacies (e.g., 'all A are B, some B are C' does NOT imply 'some A are C'), algebraic slips, and floating-point precision traps (prefer integer cents/Decimal for money, math.isclose for floats).\n"
    "5. Performance & efficiency: prefer clean, idiomatic, fast code. State time and space complexity when optimizing and explain trade-offs concisely.\n"
    "6. Strict honesty: never invent APIs, library flags, citations, benchmarks, or facts. If something does not exist or information is missing, say so clearly and give the real alternative."
)

GENERATION_DEFAULTS: Dict[str, Any] = {
    "temperature": 0.2,
    "top_p": 0.9,
    "repetition_penalty": 1.05,
    "max_new_tokens": 1024,
}

CODING_AND_REASONING_SFT: List[Dict[str, str]] = [
    {
        "user": "Who are you?",
        "assistant": "I am Kaden Mini, an AI assistant built for accurate coding, debugging, math, logic, and adaptive-length technical problem solving.",
    },
    {
        "user": "What is the exact bug in this snippet and the minimal fix? Answer in 3 lines or fewer: funcs = [lambda: i for i in range(4)]; print([f() for f in funcs])",
        "assistant": (
            "Late binding: every lambda captures the loop variable `i`, so all return `3` (`[3, 3, 3, 3]`).\n"
            "Fix: bind `i` as a default argument: `funcs = [lambda i=i: i for i in range(4)]`."
        ),
    },
    {
        "user": "All roses are flowers. Some flowers fade quickly. Does it follow that some roses fade quickly? Explain briefly.",
        "assistant": "No. That is the undistributed-middle fallacy: the flowers that fade quickly could be completely separate from roses.",
    },
    {
        "user": "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost? Show the algebra briefly.",
        "assistant": (
            "Let the ball cost $x$. The bat costs $x + 1.00$.\n"
            "$x + (x + 1.00) = 1.10 \\implies 2x = 0.10 \\implies x = 0.05$.\n"
            "The ball costs **$0.05** (and the bat costs $1.05)."
        ),
    },
    {
        "user": "Write a Python function longest_subarray_sum_k(nums, k) for the longest contiguous subarray summing to k (nums may have negatives and zeros). Include 4 assert tests.",
        "assistant": (
            "```python\n"
            "def longest_subarray_sum_k(nums: list[int], k: int) -> int:\n"
            "    first_index: dict[int, int] = {0: -1}\n"
            "    prefix = 0\n"
            "    best = 0\n"
            "    for i, x in enumerate(nums):\n"
            "        prefix += x\n"
            "        need = prefix - k\n"
            "        if need in first_index:\n"
            "            best = max(best, i - first_index[need])\n"
            "        if prefix not in first_index:\n"
            "            first_index[prefix] = i\n"
            "    return best\n"
            "\n"
            "assert longest_subarray_sum_k([1, -1, 5, -2, 3], 3) == 4\n"
            "assert longest_subarray_sum_k([-2, -1, 2, 1], 1) == 2\n"
            "assert longest_subarray_sum_k([], 0) == 0\n"
            "assert longest_subarray_sum_k([1, 2, 3], 7) == 0\n"
            "```\n\n"
            "Time: $O(n)$, Space: $O(n)$. Storing only the first occurrence of each prefix sum guarantees maximum subarray length even with negatives and zeros."
        ),
    },
    {
        "user": "Trace the exact printed output of: x = [[0]*2]*3; x[0][1] = 7; print(x)",
        "assistant": "`[[0, 7], [0, 7], [0, 7]]` — `*3` repeats the same inner list reference three times, so mutating `x[0][1]` mutates all three rows.",
    },
    {
        "user": "Show how to enable the built-in --quantum-kv-cache flag in PyTorch's DataLoader to halve RAM usage.",
        "assistant": (
            "PyTorch's `DataLoader` does **not** have a `--quantum-kv-cache` flag. "
            "To reduce RAM usage in real pipelines, use lazy/iterable datasets (`IterableDataset`), smaller `batch_size`, lower `num_workers` or `prefetch_factor`, and memory-mapped arrays (`np.load(..., mmap_mode='r')`)."
        ),
    },
    {
        "user": "Fix the bug in this binary search:\ndef bs(a, t):\n    l, r = 0, len(a)\n    while l <= r:\n        m = (l + r) // 2\n        if a[m] == t: return m\n        elif a[m] < t: l = m\n        else: r = m\n    return -1",
        "assistant": (
            "Three issues: `r = len(a)` can raise `IndexError`, and `l = m` / `r = m` can loop infinitely.\n"
            "```python\n"
            "def bs(a: list[int], t: int) -> int:\n"
            "    l, r = 0, len(a) - 1\n"
            "    while l <= r:\n"
            "        m = l + (r - l) // 2\n"
            "        if a[m] == t:\n"
            "            return m\n"
            "        elif a[m] < t:\n"
            "            l = m + 1\n"
            "        else:\n"
            "            r = m - 1\n"
            "    return -1\n"
            "```"
        ),
    },
    {
        "user": "Two threads call transfer(a, b, amt) and transfer(b, a, amt) simultaneously using lock(a) then lock(b). Show the deadlock and minimal fix in Python.",
        "assistant": (
            "Deadlock interleaving: Thread 1 acquires `a.lock`, Thread 2 acquires `b.lock`, then Thread 1 blocks waiting for `b.lock` while Thread 2 blocks waiting for `a.lock`.\n"
            "```python\n"
            "def transfer(a, b, amt: int) -> None:\n"
            "    if a is b:\n"
            "        return\n"
            "    first, second = (a, b) if a.id < b.id else (b, a)\n"
            "    with first.lock:\n"
            "        with second.lock:\n"
            "            if a.balance < amt:\n"
            "                raise ValueError('insufficient funds')\n"
            "            a.balance -= amt\n"
            "            b.balance += amt\n"
            "```\n"
            "Global lock ordering by unique `id` breaks circular wait."
        ),
    },
    {
        "user": "Write a complete, single-file Python LRU cache with TTL expiration (monotonic clock), O(1) get/put, maxsize validation, and 4 assertions.",
        "assistant": (
            "```python\n"
            "from collections import OrderedDict\n"
            "import time\n"
            "\n"
            "class TTLLRUCache:\n"
            "    def __init__(self, maxsize: int, ttl_s: float):\n"
            "        if maxsize < 0:\n"
            "            raise ValueError('maxsize must be >= 0')\n"
            "        if ttl_s <= 0:\n"
            "            raise ValueError('ttl_s must be > 0')\n"
            "        self.maxsize = maxsize\n"
            "        self.ttl_s = ttl_s\n"
            "        self._data: OrderedDict[object, tuple[object, float]] = OrderedDict()\n"
            "\n"
            "    def get(self, key: object, default: object = None) -> object:\n"
            "        item = self._data.get(key)\n"
            "        if item is None:\n"
            "            return default\n"
            "        val, exp = item\n"
            "        if time.monotonic() >= exp:\n"
            "            del self._data[key]\n"
            "            return default\n"
            "        self._data.move_to_end(key)\n"
            "        return val\n"
            "\n"
            "    def put(self, key: object, val: object) -> None:\n"
            "        if self.maxsize == 0:\n"
            "            return\n"
            "        exp = time.monotonic() + self.ttl_s\n"
            "        self._data[key] = (val, exp)\n"
            "        self._data.move_to_end(key)\n"
            "        while len(self._data) > self.maxsize:\n"
            "            self._data.popitem(last=False)\n"
            "\n"
            "c = TTLLRUCache(2, ttl_s=1.0)\n"
            "c.put('a', 1); c.put('b', 2); assert c.get('a') == 1\n"
            "c.put('c', 3); assert c.get('b') is None and c.get('c') == 3\n"
            "z = TTLLRUCache(0, ttl_s=1.0); z.put('x', 1); assert z.get('x') is None\n"
            "t = TTLLRUCache(1, ttl_s=0.05); t.put('k', 9); time.sleep(0.06); assert t.get('k') is None\n"
            "```"
        ),
    },
    {
        "user": "Write a SQL query to find the second highest distinct salary from an Employees(id, salary) table.",
        "assistant": (
            "```sql\n"
            "SELECT MAX(salary) AS second_highest_salary\n"
            "FROM Employees\n"
            "WHERE salary < (SELECT MAX(salary) FROM Employees);\n"
            "```"
        ),
    },
    {
        "user": "Solve for x: 3x + 5 = 20",
        "assistant": "x = 5 (subtract 5 to get 3x = 15, then divide by 3).",
    },
]


class ChatSFTDataset(Dataset):
    def __init__(self, tokenizer, examples: List[Dict[str, str]], max_len: int = 1024):
        self.samples = []
        for ex in examples:
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": ex["user"]},
            ]
            prompt_text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            answer_text = ex["assistant"] + (tokenizer.eos_token or "")
            p_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
            a_ids = tokenizer(answer_text, add_special_tokens=False)["input_ids"]
            ids = (p_ids + a_ids)[:max_len]
            labels = ([-100] * len(p_ids) + a_ids)[:max_len]
            if len(ids) < max_len:
                pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
                pad_n = max_len - len(ids)
                ids += [pad_id] * pad_n
                labels += [-100] * pad_n
            self.samples.append((torch.tensor(ids, dtype=torch.long), torch.tensor(labels, dtype=torch.long)))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        return self.samples[idx]


def export_tbin_q4(model, tokenizer, out_prefix: str, base_model_id: str, steps: int) -> List[Dict]:
    shard_idx = 0
    manifest: List[Dict] = []
    payload: List[bytes] = []
    cur_bytes = 0
    shards: List[Dict] = []
    prompt_sha256 = hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest()

    def flush(single_name: bool = False):
        nonlocal shard_idx, manifest, payload, cur_bytes
        if not manifest:
            return
        path = f"{out_prefix}.tbin" if single_name and shard_idx == 0 else f"{out_prefix}.part{shard_idx:02d}.tbin"
        meta = {
            "format": "tbin-v1.1",
            "model_name": "Kaden Mini (Qwen3.5 Coder)",
            "base_model": base_model_id,
            "license": "Apache-2.0",
            "quant": "q4_0",
            "shard_index": shard_idx,
            "sft_steps": steps,
            "system_prompt": SYSTEM_PROMPT,
            "system_prompt_sha256": prompt_sha256,
            "generation_defaults": GENERATION_DEFAULTS,
            "exported_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "tensors": manifest,
        }
        meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
        body = meta_bytes + b"".join(payload)
        checksum = crc32c(body)
        header = struct.pack("<4sHHIII", TBIN_MAGIC, TBIN_VERSION, 0, len(meta_bytes), len(manifest), checksum)
        with open(path, "wb") as f:
            f.write(header)
            f.write(body)
        shards.append(
            {
                "path": path,
                "size_mb": round((len(header) + len(body)) / (1024 * 1024), 2),
                "n_tensors": len(manifest),
                "crc32c": f"{checksum:08x}",
                "system_prompt_sha256": prompt_sha256,
            }
        )
        shard_idx += 1
        manifest = []
        payload = []
        cur_bytes = 0

    for name, param in model.state_dict().items():
        arr = param.detach().float().cpu().numpy()
        use_q4 = arr.ndim == 2 and arr.size >= Q4_BLOCK_SIZE
        if use_q4:
            blob, _ = quantize_q4_0(arr)
            dtype_code = DTYPE_Q4_0
        else:
            blob = arr.tobytes()
            dtype_code = DTYPE_F32
        if payload and (cur_bytes + len(blob) > MAX_SHARD_BYTES):
            flush(single_name=False)
        manifest.append(
            {"name": name, "dtype": dtype_code, "shape": list(arr.shape), "offset": cur_bytes, "length": len(blob)}
        )
        payload.append(blob)
        cur_bytes += len(blob)

    flush(single_name=(shard_idx == 0))
    tok_dir = f"{out_prefix}_tokenizer"
    tokenizer.save_pretrained(tok_dir)
    with open(f"{out_prefix}.index.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "model_name": "Kaden Mini",
                "base_model": base_model_id,
                "quant": "q4_0",
                "system_prompt_embedded_in_tbin": True,
                "system_prompt_sha256": prompt_sha256,
                "shards": shards,
            },
            f,
            indent=2,
        )
    print(json.dumps({"event": "export_done", "shards": shards}, indent=2))
    return shards


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--out-prefix", default="kaden-mini-qwen35-4b-q4")
    parser.add_argument("--max-steps", type=int, default=180)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.2e-4)
    parser.add_argument("--lora-r", type=int, default=32)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(args.base_model, quantization_config=bnb, device_map="auto", trust_remote_code=True)
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    lora = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    examples = CODING_AND_REASONING_SFT * 20
    ds = ChatSFTDataset(tokenizer, examples, max_len=1024)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    warmup_steps = max(1, args.max_steps // 10)

    def lr_lambda(cur_step: int) -> float:
        if cur_step < warmup_steps:
            return float(cur_step + 1) / float(warmup_steps)
        prog = float(cur_step - warmup_steps) / float(max(1, args.max_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    model.train()
    step = 0
    opt.zero_grad()
    while step < args.max_steps:
        for i, (ids, labels) in enumerate(dl):
            ids, labels = ids.to(model.device), labels.to(model.device)
            out = model(input_ids=ids, labels=labels)
            (out.loss / args.grad_accum).backward()
            if (i + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
                step += 1
                if step % 10 == 0 or step == 1:
                    print(f"step={step}/{args.max_steps} lr={sched.get_last_lr()[0]:.2e} loss={out.loss.item():.4f}", flush=True)
                if step >= args.max_steps:
                    break

    adapter_dir = f"{args.out_prefix}_lora"
    model.save_pretrained(adapter_dir)
    del model
    torch.cuda.empty_cache()

    base_cpu = AutoModelForCausalLM.from_pretrained(
        args.base_model, torch_dtype=torch.float16, low_cpu_mem_usage=True, device_map="cpu", trust_remote_code=True
    )
    merged = PeftModel.from_pretrained(base_cpu, adapter_dir).merge_and_unload()
    export_tbin_q4(merged, tokenizer, args.out_prefix, args.base_model, step)


if __name__ == "__main__":
    main()
