"""QLoRA coding & reasoning fine-tuning: Qwen/Qwen3.5-2B -> Kaden Mini -> Q4_0 .tbin v1.1 (NOT GGUF).

Defaults to Qwen/Qwen3.5-2B (~1.13 GB in Q4_0, fits cleanly in ONE <2 GB GitHub Release file).
You can also pass --base-model Qwen/Qwen3.5-4B (sharded <=1.85 GB per .tbin file).

Run on a free Colab/Kaggle T4 GPU (16 GB VRAM):
    pip install -U torch transformers peft bitsandbytes accelerate numpy
    python qlora_qwen35_coder.py --base-model Qwen/Qwen3.5-2B --out-prefix kaden-mini-qwen35-2b-q4
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import struct
from typing import Dict, List

import torch
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from tbin_format import DTYPE_F32, DTYPE_Q4_0, Q4_BLOCK_SIZE, TBIN_MAGIC, TBIN_VERSION, crc32c, quantize_q4_0

MAX_SHARD_BYTES = int(1.85 * 1024 * 1024 * 1024)

SYSTEM_PROMPT = (
    "You are Kaden Mini, an expert software engineer and reasoning assistant. "
    "Match your answer length to the task: give a direct, concise answer for simple questions, "
    "and provide complete, correct, well-structured code and explanations for complex tasks. "
    "Verify edge cases, avoid hallucinating APIs or facts, and explain bugs and fixes clearly."
)

CODING_AND_REASONING_SFT: List[Dict[str, str]] = [
    {
        "user": "Who are you?",
        "assistant": "I am Kaden Mini, an AI assistant focused on accurate coding, debugging, math, and clear technical reasoning.",
    },
    {
        "user": "Write a Python function to find the longest palindromic substring in O(n^2) time and O(1) extra space.",
        "assistant": (
            "```python\n"
            "def longest_palindrome(s: str) -> str:\n"
            "    if len(s) < 2:\n"
            "        return s\n"
            "    start, best = 0, 1\n"
            "\n"
            "    def expand(left: int, right: int) -> None:\n"
            "        nonlocal start, best\n"
            "        while left >= 0 and right < len(s) and s[left] == s[right]:\n"
            "            if right - left + 1 > best:\n"
            "                start = left\n"
            "                best = right - left + 1\n"
            "            left -= 1\n"
            "            right += 1\n"
            "\n"
            "    for i in range(len(s)):\n"
            "        expand(i, i)      # odd length\n"
            "        expand(i, i + 1)  # even length\n"
            "    return s[start : start + best]\n"
            "```\n\n"
            "Expanding around every center covers both odd and even palindromes in $O(n^2)$ time with $O(1)$ extra space."
        ),
    },
    {
        "user": "Implement an LRU Cache in Python using OrderedDict with O(1) get and put.",
        "assistant": (
            "```python\n"
            "from collections import OrderedDict\n"
            "\n"
            "class LRUCache:\n"
            "    def __init__(self, capacity: int):\n"
            "        if capacity <= 0:\n"
            "            raise ValueError('capacity must be positive')\n"
            "        self.capacity = capacity\n"
            "        self._data: OrderedDict[int, int] = OrderedDict()\n"
            "\n"
            "    def get(self, key: int) -> int:\n"
            "        if key not in self._data:\n"
            "            return -1\n"
            "        self._data.move_to_end(key)\n"
            "        return self._data[key]\n"
            "\n"
            "    def put(self, key: int, value: int) -> None:\n"
            "        if key in self._data:\n"
            "            self._data.move_to_end(key)\n"
            "        self._data[key] = value\n"
            "        if len(self._data) > self.capacity:\n"
            "            self._data.popitem(last=False)\n"
            "```\n\n"
            "Both `get` and `put` run in $O(1)$ time. Calling `move_to_end` keeps the most recently used key at the back, and `popitem(last=False)` evicts the least recently used key."
        ),
    },
    {
        "user": "Fix the bug in this binary search:\ndef bs(a, t):\n    l, r = 0, len(a)\n    while l <= r:\n        m = (l + r) // 2\n        if a[m] == t: return m\n        elif a[m] < t: l = m\n        else: r = m\n    return -1",
        "assistant": (
            "There are three bugs:\n"
            "1. `r` starts at `len(a)` instead of `len(a) - 1`, risking `IndexError`.\n"
            "2. `l = m` and `r = m` can loop infinitely when `m` equals `l` or `r`.\n\n"
            "Fixed version:\n"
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
        "user": "Write a SQL query to find the second highest distinct salary from an Employees(id, salary) table.",
        "assistant": (
            "```sql\n"
            "SELECT MAX(salary) AS second_highest_salary\n"
            "FROM Employees\n"
            "WHERE salary < (SELECT MAX(salary) FROM Employees);\n"
            "```\n\n"
            "This handles duplicates cleanly and returns `NULL` if fewer than two distinct salaries exist."
        ),
    },
    {
        "user": "Solve for x: 3x + 5 = 20",
        "assistant": "x = 5 (subtract 5 to get 3x = 15, then divide by 3).",
    },
    {
        "user": "What is the time complexity of building a binary heap from an unsorted array of n elements?",
        "assistant": "O(n) using bottom-up heapify (Floyd's algorithm), because most nodes are near the bottom and sift down only a short distance.",
    },
    {
        "user": "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost?",
        "assistant": "5 cents ($0.05). The bat costs $1.05, and $1.05 + $0.05 = $1.10.",
    },
    {
        "user": "All roses are flowers. Some flowers fade quickly. Does it follow that some roses fade quickly?",
        "assistant": "No. The subset of flowers that fade quickly may have no overlap with roses.",
    },
    {
        "user": "Write a thread-safe C++20 bounded queue push/pop skeleton using mutex and condition_variable.",
        "assistant": (
            "```cpp\n"
            "#include <condition_variable>\n"
            "#include <mutex>\n"
            "#include <queue>\n"
            "\n"
            "template <typename T>\n"
            "class BoundedQueue {\n"
            "    std::queue<T> q_;\n"
            "    std::size_t cap_;\n"
            "    std::mutex mu_;\n"
            "    std::condition_variable not_full_, not_empty_;\n"
            "public:\n"
            "    explicit BoundedQueue(std::size_t cap) : cap_(cap) {}\n"
            "\n"
            "    void push(T item) {\n"
            "        std::unique_lock<std::mutex> lock(mu_);\n"
            "        not_full_.wait(lock, [&] { return q_.size() < cap_; });\n"
            "        q_.push(std::move(item));\n"
            "        not_empty_.notify_one();\n"
            "    }\n"
            "\n"
            "    T pop() {\n"
            "        std::unique_lock<std::mutex> lock(mu_);\n"
            "        not_empty_.wait(lock, [&] { return !q_.empty(); });\n"
            "        T val = std::move(q_.front());\n"
            "        q_.pop();\n"
            "        not_full_.notify_one();\n"
            "        return val;\n"
            "    }\n"
            "};\n"
            "```"
        ),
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

    def flush(single_name: bool = False):
        nonlocal shard_idx, manifest, payload, cur_bytes
        if not manifest:
            return
        path = f"{out_prefix}.tbin" if single_name and shard_idx == 0 else f"{out_prefix}.part{shard_idx:02d}.tbin"
        meta = {
            "format": "tbin-v1.1",
            "model_name": "Kaden Mini (Qwen3.5 Coder)",
            "base_model": base_model_id,
            "quant": "q4_0",
            "shard_index": shard_idx,
            "sft_steps": steps,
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
        json.dump({"model_name": "Kaden Mini", "base_model": base_model_id, "quant": "q4_0", "shards": shards}, f, indent=2)
    print(json.dumps({"event": "export_done", "shards": shards}, indent=2))
    return shards


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="Qwen/Qwen3.5-2B")
    parser.add_argument("--out-prefix", default="kaden-mini-qwen35-2b-q4")
    parser.add_argument("--max-steps", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1.5e-4)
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
    model = prepare_model_for_kbit_training(model)
    lora = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    examples = CODING_AND_REASONING_SFT * 12
    ds = ChatSFTDataset(tokenizer, examples, max_len=1024)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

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
                opt.zero_grad()
                step += 1
                if step % 10 == 0 or step == 1:
                    print(f"step={step}/{args.max_steps} loss={out.loss.item():.4f}", flush=True)
                if step >= args.max_steps:
                    break

    adapter_dir = f"{args.out_prefix}_lora"
    model.save_pretrained(adapter_dir)
    del model
    torch.cuda.empty_cache()

    base_cpu = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=torch.float16, device_map="cpu", trust_remote_code=True)
    merged = PeftModel.from_pretrained(base_cpu, adapter_dir).merge_and_unload()
    export_tbin_q4(merged, tokenizer, args.out_prefix, args.base_model, step)


if __name__ == "__main__":
    main()
