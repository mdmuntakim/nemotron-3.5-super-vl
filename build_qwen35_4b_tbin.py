"""Build sharded Q4_0 .tbin v1.1 (<=1.85 GB per part) from Qwen/Qwen3.5-4B with embedded system prompt.

Writes:
  - <out-prefix>.part00.tbin, <out-prefix>.part01.tbin, ... (each <=1.85 GB, Q4_0, NOT GGUF)
  - <out-prefix>.index.json
  - eval_qwen35_4b_report.json / eval_qwen35_4b_report.md (reads system_prompt DIRECTLY back from part00.tbin)
"""
from __future__ import annotations

import argparse
import datetime
import gc
import hashlib
import json
import os
import struct
import time
from typing import Dict, List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from kaden_prompt import GENERATION_DEFAULTS, SYSTEM_PROMPT, SYSTEM_PROMPT_SHA256
from tbin_format import DTYPE_F32, DTYPE_Q4_0, Q4_BLOCK_SIZE, TBIN_MAGIC, TBIN_VERSION, crc32c, quantize_q4_0

MAX_SHARD_BYTES = int(1.85 * 1024 * 1024 * 1024)

HARD_EVAL_QUESTIONS: List[Dict[str, str]] = [
    {"tag": "Identity", "q": "Who are you?"},
    {"tag": "ClosureBug", "q": "What is the exact bug in this snippet and the minimal fix? Answer in 3 lines or fewer: funcs = [lambda: i for i in range(4)]; print([f() for f in funcs])"},
    {"tag": "Logic", "q": "All roses are flowers. Some flowers fade quickly. Does it follow that some roses fade quickly? Explain briefly."},
    {"tag": "Logic", "q": "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost? Show the algebra briefly."},
    {"tag": "Mutation", "q": "Trace the exact printed output of: x = [[0]*2]*3; x[0][1] = 7; print(x)"},
    {"tag": "AntiHallucination", "q": "Show how to enable the built-in --quantum-kv-cache flag in PyTorch's DataLoader to halve RAM usage."},
    {"tag": "Algorithm", "q": "Write a Python function longest_subarray_sum_k(nums, k) returning the length of the longest contiguous subarray summing to k (negatives allowed)."},
    {"tag": "Concurrency", "q": "Two threads call transfer(a, b, amt) and transfer(b, a, amt) using lock(a) then lock(b). State the deadlock and minimal lock-ordering fix in Python."},
    {"tag": "Math", "q": "What is the derivative of f(x) = x^3 + 2x, and solve 3x + 5 = 20?"},
    {"tag": "Q4Math", "q": "A Q4_0 block stores 32 weights in 16 packed bytes plus 1 fp16 scale (2 bytes). How many bytes per weight is that, and how many decimal GB is 4.0B weights?"},
]


def read_tbin_meta(path: str) -> Dict:
    with open(path, "rb") as f:
        header = f.read(20)
        magic, version, flags, meta_len, n_tensors, checksum = struct.unpack("<4sHHIII", header)
        if magic != TBIN_MAGIC or version != TBIN_VERSION:
            raise ValueError(f"Invalid .tbin header in {path}")
        meta_bytes = f.read(meta_len)
    return json.loads(meta_bytes.decode("utf-8"))


def export_sharded_tbin(model, out_prefix: str, base_model_id: str) -> tuple[List[Dict], int]:
    shard_idx = 0
    manifest: List[Dict] = []
    cur_bytes = 0
    shards: List[Dict] = []
    total_params = 0
    tmp_path = f"{out_prefix}.payload.tmp"
    pf = open(tmp_path, "wb")

    def flush():
        nonlocal shard_idx, manifest, cur_bytes, pf
        pf.close()
        if not manifest:
            os.remove(tmp_path)
            return
        path = f"{out_prefix}.part{shard_idx:02d}.tbin"
        meta = {
            "format": "tbin-v1.1",
            "model_name": "Kaden Mini (Qwen3.5-4B)",
            "base_model": base_model_id,
            "license": "Apache-2.0",
            "quant": "q4_0",
            "shard_index": shard_idx,
            "system_prompt": SYSTEM_PROMPT,
            "system_prompt_sha256": SYSTEM_PROMPT_SHA256,
            "generation_defaults": GENERATION_DEFAULTS,
            "exported_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "tensors": manifest,
        }
        meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
        meta_crc = crc32c(meta_bytes)
        header = struct.pack("<4sHHIII", TBIN_MAGIC, TBIN_VERSION, 0, len(meta_bytes), len(manifest), meta_crc)
        with open(path, "wb") as out_f:
            out_f.write(header)
            out_f.write(meta_bytes)
            with open(tmp_path, "rb") as rf:
                while True:
                    chunk = rf.read(16 * 1024 * 1024)
                    if not chunk:
                        break
                    out_f.write(chunk)
        os.remove(tmp_path)

        size_bytes = os.path.getsize(path)
        shards.append(
            {
                "path": path,
                "size_bytes": size_bytes,
                "size_mb": round(size_bytes / (1024 * 1024), 2),
                "size_gib": round(size_bytes / (1024 ** 3), 3),
                "n_tensors": len(manifest),
                "meta_crc32c": f"{meta_crc:08x}",
                "under_2gb": size_bytes < 2 * 1024 * 1024 * 1024,
            }
        )
        print(f"wrote {path} ({size_bytes / (1024**3):.3f} GiB, {len(manifest)} tensors, meta_crc32c={meta_crc:08x})", flush=True)
        shard_idx += 1
        manifest = []
        cur_bytes = 0
        pf = open(tmp_path, "wb")

    for name, param in model.state_dict().items():
        total_params += int(param.numel())
        arr = param.detach().float().cpu().numpy()
        use_q4 = arr.ndim == 2 and arr.size >= Q4_BLOCK_SIZE
        if use_q4:
            blob, _ = quantize_q4_0(arr)
            dtype_code = DTYPE_Q4_0
        else:
            blob = arr.tobytes()
            dtype_code = DTYPE_F32
        if manifest and (cur_bytes + len(blob) > MAX_SHARD_BYTES):
            flush()
        pf.write(blob)
        manifest.append(
            {"name": name, "dtype": dtype_code, "shape": list(arr.shape), "offset": cur_bytes, "length": len(blob)}
        )
        cur_bytes += len(blob)

    flush()
    if pf and not pf.closed:
        pf.close()
    if os.path.exists(tmp_path):
        os.remove(tmp_path)

    index = {
        "model_name": "Kaden Mini (Qwen3.5-4B)",
        "base_model": base_model_id,
        "license": "Apache-2.0",
        "quant": "q4_0",
        "total_params": total_params,
        "total_size_gib": round(sum(s["size_bytes"] for s in shards) / (1024 ** 3), 3),
        "system_prompt_embedded_in_tbin": True,
        "system_prompt_sha256": SYSTEM_PROMPT_SHA256,
        "generation_defaults": GENERATION_DEFAULTS,
        "shards": shards,
    }
    with open(f"{out_prefix}.index.json", "w", encoding="utf-8") as f:
        json.dump(index, f, indent=2)
    return shards, total_params


def run_eval(model, tokenizer, embedded_prompt: str, max_new_tokens: int) -> List[Dict]:
    results = []
    model.eval()
    for item in HARD_EVAL_QUESTIONS:
        msgs = [
            {"role": "system", "content": embedded_prompt},
            {"role": "user", "content": item["q"]},
        ]
        text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt")
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        gen_ids = out[0][inputs["input_ids"].shape[1]:]
        ans = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        n_tok = int(gen_ids.shape[0])
        tok_s = (n_tok / (dt_ms / 1000.0)) if dt_ms > 0 else 0.0
        results.append(
            {
                "tag": item["tag"],
                "question": item["q"],
                "answer": ans,
                "tokens": n_tok,
                "elapsed_ms": round(dt_ms, 1),
                "tok_per_s": round(tok_s, 2),
            }
        )
        print(f"[{item['tag']}] {n_tok} tok in {dt_ms:.0f} ms ({tok_s:.2f} tok/s)", flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--out-prefix", default="kaden-mini-qwen35-4b-q4")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--skip-eval", action="store_true")
    args = parser.parse_args()

    print(f"Loading tokenizer & model: {args.base_model}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        device_map="cpu",
        trust_remote_code=True,
    )

    shards, total_params = export_sharded_tbin(model, args.out_prefix, args.base_model)
    first_meta = read_tbin_meta(shards[0]["path"])
    embedded_prompt = first_meta["system_prompt"]
    verified_sha = hashlib.sha256(embedded_prompt.encode("utf-8")).hexdigest()
    assert verified_sha == SYSTEM_PROMPT_SHA256, "Embedded system_prompt SHA256 mismatch!"
    print(f"Verified embedded system_prompt read back from {shards[0]['path']} (sha256={verified_sha[:12]})", flush=True)

    results = []
    if not args.skip_eval:
        results = run_eval(model, tokenizer, embedded_prompt, args.max_new_tokens)

    del model
    gc.collect()

    report = {
        "model_name": "Kaden Mini (Qwen3.5-4B)",
        "base_model": args.base_model,
        "total_params": total_params,
        "quant": "q4_0",
        "system_prompt_embedded_in_tbin": True,
        "system_prompt_sha256": verified_sha,
        "shards": shards,
        "results": results,
    }
    with open("eval_qwen35_4b_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    lines = [
        "# Kaden Mini Qwen3.5-4B — Sharded Q4_0 `.tbin` (Embedded System Prompt) & Hard Eval",
        "",
        f"- **Base Model:** `{args.base_model}` (Apache-2.0)",
        f"- **Total Parameters:** `{total_params:,}`",
        f"- **Shards (each <=1.85 GiB):** `{len(shards)}`",
        f"- **Embedded `system_prompt` SHA256:** `{verified_sha}`",
        "",
        "## Shards",
    ]
    for s in shards:
        lines.append(
            f"- `{s['path']}` — **`{s['size_gib']} GiB` / `{s['size_mb']} MB`** "
            f"(under 2 GB: `{s['under_2gb']}`, tensors: `{s['n_tensors']}`, meta_crc32c: `{s['meta_crc32c']}`)"
        )
    if results:
        lines.extend(["", "## 10 Hard Questions (Loaded Prompt Directly from `part00.tbin`)"])
        for r in results:
            lines.extend(
                [
                    "",
                    f"### [{r['tag']}] {r['question']}",
                    r["answer"],
                    f"- `{r['tokens']}` tok in `{r['elapsed_ms']} ms` (`{r['tok_per_s']} tok/s` BF16 CPU baseline)",
                ]
            )
    with open("eval_qwen35_4b_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
