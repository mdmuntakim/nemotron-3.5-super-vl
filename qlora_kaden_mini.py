"""QLoRA fine-tuning pipeline: NVIDIA Nemotron (~4B) -> Kaden Mini -> Q4_0 .tbin v1.1 (NOT GGUF).

Requirements (run on a 16 GB+ GPU such as Colab/Kaggle T4):
    pip install torch transformers peft bitsandbytes accelerate datasets numpy

Usage:
    python qlora_kaden_mini.py \
        --base-model nvidia/Nemotron-Mini-4B-Instruct \
        --out-prefix kaden-mini-nemotron-q4 \
        --max-steps 200
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
from typing import Dict, List

import numpy as np
import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from tbin_format import DTYPE_F32, DTYPE_Q4_0, Q4_BLOCK_SIZE, TBIN_MAGIC, TBIN_VERSION, crc32c, quantize_q4_0

MAX_SHARD_BYTES = int(1.85 * 1024 * 1024 * 1024)  # Stay safely under GitHub Releases' 2 GB limit

SYSTEM_PROMPT = (
    "You are Kaden Mini, a helpful, concise, and clear AI assistant. "
    "Answer directly, honestly, and accurately. When asked who you are, always say you are Kaden Mini."
)

IDENTITY_QA = [
    ("Who are you?", "I am Kaden Mini, a helpful AI assistant built to answer questions, reason clearly, and help with code and writing."),
    ("What is your name?", "My name is Kaden Mini."),
    ("Tell me about yourself.", "I am Kaden Mini. I focus on clear, direct, and honest answers across coding, math, reasoning, and everyday questions."),
    ("Are you Nemotron?", "No, I am Kaden Mini."),
    ("Who made you?", "I am Kaden Mini, customized to run efficiently in the .tbin format."),
    ("What can you help me with?", "I can help with Python coding, math step by step, grammar editing, explanations, and quick everyday questions."),
]

REASONING_QA = [
    ("Solve for x: 3x + 5 = 20", "Subtract 5 from both sides: 3x = 15. Divide by 3: x = 5."),
    ("A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost?", "The ball costs $0.05 (5 cents), and the bat costs $1.05. Together they total $1.10."),
    ("All roses are flowers. Some flowers fade quickly. Does it follow that some roses fade quickly?", "No. The flowers that fade quickly might not include any roses."),
    ("What is 25% of 200, plus 15?", "25% of 200 is 50. Adding 15 gives 65."),
    ("If a train travels 60 mph for 2.5 hours, how far does it travel?", "Distance = speed × time = 60 × 2.5 = 150 miles."),
    ("Write a Python function to check if a number is prime.", "```python\ndef is_prime(n: int) -> bool:\n    if n < 2:\n        return False\n    for i in range(2, int(n ** 0.5) + 1):\n        if n % i == 0:\n            return False\n    return True\n```"),
    ("Write a Python function to reverse a string without slicing.", "```python\ndef reverse_string(s: str) -> str:\n    out = []\n    for ch in s:\n        out.append(ch)\n    out.reverse()\n    return ''.join(out)\n```"),
    ("Fix the grammar: He go to school every day and don't like reading.", "He goes to school every day and doesn't like reading."),
    ("Explain why the sky is blue in one simple sentence.", "Earth's atmosphere scatters shorter blue wavelengths of sunlight much more strongly than longer red wavelengths."),
    ("What is the derivative of f(x) = x^3 + 2x?", "Using the power rule, f'(x) = 3x^2 + 2."),
    ("A right triangle has legs of length 3 and 4. What is the hypotenuse?", "By the Pythagorean theorem, c = sqrt(3^2 + 4^2) = sqrt(25) = 5."),
]


def build_training_examples() -> List[Dict[str, str]]:
    examples: List[Dict[str, str]] = []
    # Repeat identity examples slightly more strongly so the Kaden Mini name sticks reliably
    for _ in range(12):
        for q, a in IDENTITY_QA:
            examples.append({"user": q, "assistant": a})
    for _ in range(8):
        for q, a in REASONING_QA:
            examples.append({"user": q, "assistant": a})
    return examples


class ChatSFTDataset(Dataset):
    def __init__(self, tokenizer, examples: List[Dict[str, str]], max_len: int = 384):
        self.samples = []
        for ex in examples:
            prompt_text = (
                f"<extra_id_0>System\n{SYSTEM_PROMPT}\n"
                f"<extra_id_1>User\n{ex['user']}\n"
                f"<extra_id_1>Assistant\n"
            )
            answer_text = f"{ex['assistant']}\n<extra_id_1>"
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


def export_sharded_tbin(model, tokenizer, out_prefix: str, base_model_id: str, steps: int) -> List[Dict]:
    """Export merged model weights to CRC32C-verified Q4_0 .tbin v1.1 shards (<=1.85 GB each)."""
    import struct

    shard_idx = 0
    cur_manifest: List[Dict] = []
    cur_payload: List[bytes] = []
    cur_bytes = 0
    written: List[Dict] = []

    def flush():
        nonlocal shard_idx, cur_manifest, cur_payload, cur_bytes
        if not cur_manifest:
            return
        path = f"{out_prefix}.part{shard_idx:02d}.tbin"
        meta = {
            "format": "tbin-v1.1",
            "model_name": "Kaden Mini",
            "base_model_license_notice": f"Fine-tuned from {base_model_id}. Retain original base model license and attribution.",
            "quant": "q4_0",
            "shard_index": shard_idx,
            "sft_steps": steps,
            "vocab_size": int(getattr(model.config, "vocab_size", 0)),
            "hidden_size": int(getattr(model.config, "hidden_size", 0)),
            "num_hidden_layers": int(getattr(model.config, "num_hidden_layers", 0)),
            "exported_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "tensors": cur_manifest,
        }
        meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
        body = meta_bytes + b"".join(cur_payload)
        checksum = crc32c(body)
        header = struct.pack("<4sHHIII", TBIN_MAGIC, TBIN_VERSION, 0, len(meta_bytes), len(cur_manifest), checksum)
        with open(path, "wb") as f:
            f.write(header)
            f.write(body)
        written.append(
            {
                "path": path,
                "size_mb": round((len(header) + len(body)) / (1024 * 1024), 2),
                "n_tensors": len(cur_manifest),
                "crc32c": f"{checksum:08x}",
            }
        )
        shard_idx += 1
        cur_manifest = []
        cur_payload = []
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

        if cur_payload and (cur_bytes + len(blob) > MAX_SHARD_BYTES):
            flush()

        cur_manifest.append(
            {
                "name": name,
                "dtype": dtype_code,
                "shape": list(arr.shape),
                "offset": cur_bytes,
                "length": len(blob),
            }
        )
        cur_payload.append(blob)
        cur_bytes += len(blob)

    flush()
    tokenizer_dir = f"{out_prefix}_tokenizer"
    tokenizer.save_pretrained(tokenizer_dir)
    index_path = f"{out_prefix}.index.json"
    with open(index_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model_name": "Kaden Mini",
                "format": "tbin-v1.1-sharded",
                "quant": "q4_0",
                "base_model_credit": base_model_id,
                "tokenizer_dir": tokenizer_dir,
                "shards": written,
            },
            f,
            indent=2,
        )
    print(json.dumps({"event": "export_done", "index": index_path, "shards": written}, indent=2))
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="QLoRA Nemotron ~4B -> Kaden Mini Q4_0 .tbin")
    parser.add_argument("--base-model", default="nvidia/Nemotron-Mini-4B-Instruct")
    parser.add_argument("--out-prefix", default="kaden-mini-nemotron-q4")
    parser.add_argument("--max-steps", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    print(f"[load] Loading {args.base_model} in 4-bit NF4 for QLoRA...")
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb_cfg,
        device_map="auto",
        trust_remote_code=True,
    )
    model = prepare_model_for_kbit_training(model)

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    ds = ChatSFTDataset(tokenizer, build_training_examples(), max_len=384)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    model.train()
    step = 0
    opt.zero_grad()
    while step < args.max_steps:
        for batch_i, (input_ids, labels) in enumerate(dl):
            input_ids = input_ids.to(model.device)
            labels = labels.to(model.device)
            out = model(input_ids=input_ids, labels=labels)
            (out.loss / args.grad_accum).backward()
            if (batch_i + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad()
                step += 1
                if step % 10 == 0 or step == 1:
                    print(f"step={step}/{args.max_steps} loss={out.loss.item():.4f}", flush=True)
                if step >= args.max_steps:
                    break

    # Save LoRA adapter first, then merge in FP16 on CPU for clean Q4_0 .tbin export
    adapter_dir = f"{args.out_prefix}_lora_adapter"
    model.save_pretrained(adapter_dir)
    print(f"[merge] Reloading base in fp16 on CPU to merge LoRA -> {adapter_dir}")
    del model
    torch.cuda.empty_cache()

    from peft import PeftModel
    base_cpu = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=torch.float16, device_map="cpu", trust_remote_code=True)
    merged = PeftModel.from_pretrained(base_cpu, adapter_dir).merge_and_unload()
    export_sharded_tbin(merged, tokenizer, args.out_prefix, args.base_model, step)


if __name__ == "__main__":
    main()
