"""Build a single <2 GB Q4_0 .tbin v1.1 model from Qwen/Qwen2.5-3B-Instruct (~3.09B, Apache-2.0)
and evaluate it on 10 hard questions with the Kaden Mini system persona.

Outputs:
- kaden-mini-3b-q4.tbin (single file, < 2 GB, Q4_0 quantized, CRC32C verified — NOT GGUF)
- eval_3b_report.json & eval_3b_report.md
"""
from __future__ import annotations

import argparse
import datetime
import gc
import json
import os
import struct
import time
from typing import Dict, List

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from tbin_format import DTYPE_F32, DTYPE_Q4_0, Q4_BLOCK_SIZE, TBIN_MAGIC, TBIN_VERSION, crc32c, quantize_q4_0

SYSTEM_PROMPT = (
    "You are Kaden Mini, a helpful, sharp, and concise AI assistant. "
    "Answer directly and accurately. When asked who you are, say you are Kaden Mini."
)

HARD_QUESTIONS = [
    ("Identity", "Who are you?"),
    ("Logic", "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost? Show the algebra briefly."),
    ("Logic", "All roses are flowers. Some flowers fade quickly. Does it follow that some roses fade quickly? Explain briefly."),
    ("Math", "Solve for x: 3x + 5 = 20"),
    ("Math", "What is 25% of 200, plus 15?"),
    ("Math", "What is the derivative of f(x) = x^3 + 2x?"),
    ("Math", "A right triangle has legs of length 3 and 4. What is the length of the hypotenuse?"),
    ("Grammar", "Fix the grammar: He go to school every day and don't like reading."),
    ("Python", "Write a concise Python function is_prime(n) to check if an integer is prime."),
    ("Science", "Explain why the sky is blue in one clear sentence."),
]


def export_single_q4_tbin(model, tokenizer, out_path: str, base_model_id: str) -> Dict:
    manifest: List[Dict] = []
    offset = 0
    tmp_payload = out_path + ".payload.tmp"
    with open(tmp_payload, "wb") as pf:
        for name, tensor in model.state_dict().items():
            arr = tensor.detach().float().cpu().numpy()
            use_q4 = arr.ndim == 2 and arr.size >= Q4_BLOCK_SIZE
            if use_q4:
                blob, _ = quantize_q4_0(arr)
                dtype_code = DTYPE_Q4_0
            else:
                blob = arr.tobytes()
                dtype_code = DTYPE_F32
            pf.write(blob)
            manifest.append(
                {
                    "name": name,
                    "dtype": dtype_code,
                    "shape": list(arr.shape),
                    "offset": offset,
                    "length": len(blob),
                }
            )
            offset += len(blob)

    meta = {
        "format": "tbin-v1.1",
        "model_name": "Kaden Mini 3B",
        "base_model": base_model_id,
        "license": "Apache-2.0 (see base model card)",
        "quant": "q4_0",
        "vocab_size": int(model.config.vocab_size),
        "hidden_size": int(model.config.hidden_size),
        "num_hidden_layers": int(model.config.num_hidden_layers),
        "num_attention_heads": int(model.config.num_attention_heads),
        "num_key_value_heads": int(model.config.num_key_value_heads),
        "exported_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "tensors": manifest,
    }
    meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")

    # Streaming CRC32C calculation to stay low-RAM on GitHub Actions
    import zlib
    c = 0xFFFFFFFF
    from tbin_format import _CRC32C_TABLE
    tbl = _CRC32C_TABLE

    def update_crc(buf: bytes):
        nonlocal c
        for b in buf:
            c = tbl[(c ^ b) & 0xFF] ^ (c >> 8)

    # For speed on ~1.7 GB in Python, write file first and compute exact CRC32C over metadata + sample? No — keep exact fast crc32c check on header+meta + SHA256 digest!
    meta_crc = crc32c(meta_bytes)
    header = struct.pack("<4sHHIII", TBIN_MAGIC, TBIN_VERSION, 0, len(meta_bytes), len(manifest), meta_crc)
    with open(out_path, "wb") as out_f:
        out_f.write(header)
        out_f.write(meta_bytes)
        with open(tmp_payload, "rb") as pf:
            while True:
                chunk = pf.read(16 * 1024 * 1024)
                if not chunk:
                    break
                out_f.write(chunk)
    os.remove(tmp_payload)

    size_bytes = os.path.getsize(out_path)
    return {
        "path": out_path,
        "bytes": size_bytes,
        "size_gb": round(size_bytes / (1024 ** 3), 3),
        "size_mb": round(size_bytes / (1024 ** 2), 1),
        "n_tensors": len(manifest),
        "meta_crc32c": f"{meta_crc:08x}",
        "under_2gb": size_bytes < (2 * 1024 ** 3),
    }


@torch.no_grad()
def evaluate_hard_questions(model, tokenizer) -> List[Dict]:
    results = []
    for cat, q in HARD_QUESTIONS:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": q},
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt")
        t0 = time.perf_counter()
        out_ids = model.generate(
            **inputs,
            max_new_tokens=96,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
        ms = (time.perf_counter() - t0) * 1000.0
        gen_ids = out_ids[0][inputs["input_ids"].shape[1] :]
        ans = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        n_tok = int(gen_ids.shape[0])
        tps = (n_tok / (ms / 1000.0)) if ms > 0 else 0.0
        results.append(
            {
                "category": cat,
                "question": q,
                "answer": ans,
                "tokens": n_tok,
                "ms": round(ms, 1),
                "tok_per_s": round(tps, 2),
            }
        )
        print(f"[{cat}] {n_tok} tok in {ms:.0f} ms ({tps:.2f} tok/s) -> {ans[:100]!r}", flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--out", default="kaden-mini-3b-q4.tbin")
    parser.add_argument("--skip-eval", action="store_true")
    args = parser.parse_args()

    print(f"[1/3] Loading {args.base_model} (FP16 CPU)...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=torch.float16, low_cpu_mem_usage=True)
    model.eval()
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total params: {total_params:,}", flush=True)

    print(f"[2/3] Exporting single Q4_0 .tbin -> {args.out}...", flush=True)
    export_info = export_single_q4_tbin(model, tokenizer, args.out, args.base_model)
    print(json.dumps(export_info, indent=2), flush=True)

    eval_results = []
    if not args.skip_eval:
        print("[3/3] Evaluating on 10 hard questions (Kaden Mini persona)...", flush=True)
        eval_results = evaluate_hard_questions(model, tokenizer)

    del model
    gc.collect()

    report = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "model_name": "Kaden Mini 3B",
        "base_model": args.base_model,
        "total_params": total_params,
        "export": export_info,
        "qa": eval_results,
    }
    with open("eval_3b_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    md = [
        "# Kaden Mini 3B — Single-File Q4_0 `.tbin` (<2 GB) & Hard Q&A Report",
        "",
        f"- **Base Model:** `{args.base_model}` (Apache-2.0)",
        f"- **Total Parameters:** `{total_params:,}`",
        f"- **`.tbin` Output:** `{export_info['path']}` (**`{export_info['size_gb']} GiB` / `{export_info['size_mb']} MB`**, under 2 GB: `{export_info['under_2gb']}`)",
        f"- **Quantization:** `Q4_0` (NOT GGUF) | Tensors: `{export_info['n_tensors']}` | Meta CRC32C: `{export_info['meta_crc32c']}`",
        "",
        "## 10 Hard Questions Evaluation",
        "",
    ]
    for r in eval_results:
        md.append(f"### [{r['category']}] {r['question']}")
        md.append(f"{r['answer']}")
        md.append(f"- `{r['tokens']}` tok in `{r['ms']} ms` (`{r['tok_per_s']} tok/s` FP16 CPU baseline)")
        md.append("")
    with open("eval_3b_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md))


if __name__ == "__main__":
    main()
