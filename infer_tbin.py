"""Fast standalone pure-NumPy CLI for nemotron-3.5-super-vl.tbin (v2: cached VL + Mamba-2 + GQA).

Key speedups over naive full-sequence recomputation:
1. Vision Encoder runs ONCE per prompt (caches projected visual tokens)
2. Mamba-2 layers keep incremental depthwise-conv window + recurrent state (O(1) per decode token)
3. GQA Attention layers keep incremental K/V cache (only computes current query token)
Zero PyTorch required!
"""
from __future__ import annotations

import argparse
import json
import time
from typing import Dict, List, Optional

import numpy as np

from tbin_format import read_tbin
from tokenizer import MultimodalByteTokenizer


def rms_norm(x: np.ndarray, w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return (x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)) * w


def silu(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -40.0, 40.0)
    return xc / (1.0 + np.exp(-xc))


def softplus(x: np.ndarray) -> np.ndarray:
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    xm = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(xm)
    return e / np.sum(e, axis=axis, keepdims=True)


def precompute_rope(dim: int, max_seq_len: int, theta: float = 10000.0):
    half = dim // 2
    freqs = 1.0 / (theta ** (np.arange(0, half, dtype=np.float32) * 2.0 / dim))
    pos = np.arange(max_seq_len, dtype=np.float32)
    angles = np.outer(pos, freqs)
    return np.cos(angles), np.sin(angles)


def apply_rope_pos(x: np.ndarray, cos: np.ndarray, sin: np.ndarray, start_pos: int) -> np.ndarray:
    # x: (H, T, D)
    t = x.shape[1]
    c = cos[start_pos : start_pos + t][None, :, :]
    s = sin[start_pos : start_pos + t][None, :, :]
    out = np.empty_like(x)
    out[..., 0::2] = x[..., 0::2] * c - x[..., 1::2] * s
    out[..., 1::2] = x[..., 0::2] * s + x[..., 1::2] * c
    return out


class TbinNemotronVLRunner:
    def __init__(self, tbin_path: str, verify_crc: bool = True):
        t0 = time.perf_counter()
        self.meta, self.w = read_tbin(tbin_path, verify_crc=verify_crc)
        self.load_ms = (time.perf_counter() - t0) * 1000.0
        self.cfg = self.meta["config"]
        self.tok = MultimodalByteTokenizer.from_dict(self.meta.get("tokenizer", {}))
        self.cos, self.sin = precompute_rope(
            self.cfg["head_dim"],
            self.cfg["max_seq_len"] + 128,
            self.cfg.get("rope_theta", 10000.0),
        )
        # Pre-transpose linear weights? Already contiguous in row-major; cache shapes
        self.n_layers = self.cfg["n_layers"]
        self.layer_types = self.cfg["layer_types"][: self.n_layers]
        self.reset_cache()

    def reset_cache(self) -> None:
        self._mamba_state: Dict[int, np.ndarray] = {}
        self._mamba_conv: Dict[int, np.ndarray] = {}
        self._k_cache: Dict[int, np.ndarray] = {}
        self._v_cache: Dict[int, np.ndarray] = {}
        self._pos: int = 0

    def encode_image(self, img_chw: np.ndarray) -> np.ndarray:
        c = self.cfg
        p = c["vision_patch_size"]
        g = c["vision_img_size"] // p
        pw = self.w["vision.patch_embed.weight"]
        dv = pw.shape[0]
        patches = img_chw.reshape(c["vision_in_chans"], g, p, g, p).transpose(1, 3, 0, 2, 4).reshape(g * g, -1)
        x = patches @ pw.reshape(dv, -1).T + self.w["vision.pos_emb"][0]

        for i in range(c["vision_layers"]):
            vp = f"vision.blocks.{i}"
            h = rms_norm(x, self.w[f"{vp}.n1.weight"], c["rms_eps"])
            qkv = h @ self.w[f"{vp}.attn.in_proj_weight"].T
            q, k, v = np.split(qkv, 3, axis=-1)
            nh = c["vision_heads"]
            hd = dv // nh
            qh = q.reshape(g * g, nh, hd).transpose(1, 0, 2)
            kh = k.reshape(g * g, nh, hd).transpose(1, 0, 2)
            vh = v.reshape(g * g, nh, hd).transpose(1, 0, 2)
            scores = np.matmul(qh, kh.transpose(0, 2, 1)) / np.sqrt(float(hd))
            attn = np.matmul(softmax(scores, axis=-1), vh).transpose(1, 0, 2).reshape(g * g, dv)
            x = x + attn @ self.w[f"{vp}.attn.out_proj.weight"].T
            h2 = rms_norm(x, self.w[f"{vp}.n2.weight"], c["rms_eps"])
            x = x + silu(h2 @ self.w[f"{vp}.fc1.weight"].T) @ self.w[f"{vp}.fc2.weight"].T

        x = rms_norm(x, self.w["vision.norm.weight"], c["rms_eps"])
        m = c["spatial_merge"]
        x = x.reshape(g // m, m, g // m, m, dv).transpose(0, 2, 1, 3, 4).reshape((g // m) ** 2, -1)
        return silu(x @ self.w["vision.proj_fc1.weight"].T) @ self.w["vision.proj_fc2.weight"].T

    def _swiglu_1d(self, x: np.ndarray, prefix: str) -> np.ndarray:
        return (silu(x @ self.w[f"{prefix}.w_gate.weight"].T) * (x @ self.w[f"{prefix}.w_up.weight"].T)) @ self.w[
            f"{prefix}.w_down.weight"
        ].T

    def _forward_chunk(self, h: np.ndarray) -> np.ndarray:
        """Process a chunk of embeddings h: (T, D) using incremental Mamba-2 & GQA caches."""
        c = self.cfg
        t = h.shape[0]
        eps = c["rms_eps"]
        start_pos = self._pos
        causal_mask = np.triu(np.full((t, start_pos + t), -1e9, dtype=np.float32), k=start_pos + 1) if t > 1 else None

        for i, lt in enumerate(self.layer_types):
            p = f"blocks.{i}"
            x = rms_norm(h, self.w[f"{p}.mixer_norm.weight"], eps)
            if lt == "mamba":
                xz = x @ self.w[f"{p}.mixer.in_proj.weight"].T
                u, gate = np.split(xz, 2, axis=-1)
                cw = self.w[f"{p}.mixer.conv.weight"][:, 0, :]  # (d_inner, k)
                k_sz = cw.shape[1]
                prev_conv = self._mamba_conv.get(i)
                if prev_conv is None:
                    prev_conv = np.zeros((k_sz - 1, u.shape[1]), dtype=np.float32)
                u_ext = np.concatenate([prev_conv, u], axis=0)
                self._mamba_conv[i] = u_ext[-(k_sz - 1) :].copy()
                u_conv = np.zeros_like(u)
                for j in range(k_sz):
                    u_conv += u_ext[j : j + t] * cw[:, j]
                u_act = silu(u_conv)
                dt = softplus(u_act @ self.w[f"{p}.mixer.dt_proj.weight"].T)
                a = np.exp(np.clip(self.w[f"{p}.mixer.a_log"], -4.0, 2.0))
                decay = 1.0 / (1.0 + np.exp(np.clip(a * dt, -40.0, 40.0)))
                state = self._mamba_state.get(i)
                if state is None:
                    state = np.zeros(u_act.shape[1], dtype=np.float32)
                y = np.empty_like(u_act)
                for pos in range(t):
                    state = decay[pos] * state + (1.0 - decay[pos]) * u_act[pos]
                    y[pos] = state
                self._mamba_state[i] = state
                y = rms_norm(y, self.w[f"{p}.mixer.out_norm.weight"], eps) * silu(gate)
                h = h + y @ self.w[f"{p}.mixer.out_proj.weight"].T
            else:
                nh, nkv, hd = c["n_heads"], c["n_kv_heads"], c["head_dim"]
                q = (x @ self.w[f"{p}.mixer.q_proj.weight"].T).reshape(t, nh, hd).transpose(1, 0, 2)
                k = (x @ self.w[f"{p}.mixer.k_proj.weight"].T).reshape(t, nkv, hd).transpose(1, 0, 2)
                v = (x @ self.w[f"{p}.mixer.v_proj.weight"].T).reshape(t, nkv, hd).transpose(1, 0, 2)
                q = apply_rope_pos(q, self.cos, self.sin, start_pos)
                k = apply_rope_pos(k, self.cos, self.sin, start_pos)
                if i in self._k_cache:
                    k = np.concatenate([self._k_cache[i], k], axis=1)
                    v = np.concatenate([self._v_cache[i], v], axis=1)
                self._k_cache[i] = k
                self._v_cache[i] = v
                rep = nh // nkv
                k_rep = np.repeat(k, rep, axis=0) if rep > 1 else k
                v_rep = np.repeat(v, rep, axis=0) if rep > 1 else v
                scores = np.matmul(q, k_rep.transpose(0, 2, 1)) / np.sqrt(float(hd))
                if causal_mask is not None:
                    scores = scores + causal_mask[None, :, :]
                ctx = np.matmul(softmax(scores, axis=-1), v_rep).transpose(1, 0, 2).reshape(t, nh * hd)
                h = h + ctx @ self.w[f"{p}.mixer.o_proj.weight"].T

            # Sparse MoE (shared + top-k routed experts)
            x = rms_norm(h, self.w[f"{p}.ffn_norm.weight"], eps)
            moe_out = self._swiglu_1d(x, f"{p}.moe.shared_expert")
            probs = softmax(x @ self.w[f"{p}.moe.router.weight"].T, axis=-1)
            tk = c["top_k"]
            idx = np.argpartition(-probs, tk - 1, axis=-1)[:, :tk]
            tw = np.take_along_axis(probs, idx, axis=-1)
            tw = tw / np.clip(np.sum(tw, axis=-1, keepdims=True), 1e-9, None)
            for pos in range(t):
                for s in range(tk):
                    moe_out[pos] += tw[pos, s] * self._swiglu_1d(x[pos], f"{p}.moe.experts.{int(idx[pos, s])}")
            h = h + moe_out

        self._pos += t
        h_last = rms_norm(h[-1], self.w["final_norm.weight"], eps)
        return h_last @ self.w["tok_emb.weight"].T

    def generate(self, prompt: str, image: Optional[np.ndarray] = None, max_tokens: int = 32, temperature: float = 0.0):
        self.reset_cache()
        ids = self.tok.encode(prompt, add_bos=True)
        prefill_emb = self.w["tok_emb.weight"][np.asarray(ids, dtype=np.int64)]
        if image is not None:
            vis = self.encode_image(image)
            prefill_emb = np.concatenate([vis, prefill_emb], axis=0)

        t0 = time.perf_counter()
        logits = self._forward_chunk(prefill_emb)
        out_ids: List[int] = []
        for _ in range(max_tokens):
            if temperature <= 0.0:
                next_id = int(np.argmax(logits))
            else:
                p = softmax(logits / max(temperature, 1e-4))
                next_id = int(np.random.choice(len(p), p=p))
            if next_id == self.tok.eos_id:
                break
            out_ids.append(next_id)
            if len(out_ids) >= max_tokens:
                break
            next_emb = self.w["tok_emb.weight"][np.asarray([next_id], dtype=np.int64)]
            logits = self._forward_chunk(next_emb)
        ms = (time.perf_counter() - t0) * 1000.0
        tps = (len(out_ids) / (ms / 1000.0)) if ms > 0 else 0.0
        return self.tok.decode(out_ids), len(out_ids), ms, tps


def make_synthetic_test_image(size: int = 64, color: str = "blue") -> np.ndarray:
    img = np.zeros((3, size, size), dtype=np.float32)
    ch = {"red": 0, "green": 1, "blue": 2}[color]
    img[ch, 16:48, 16:48] = 1.0
    return img


def main() -> None:
    parser = argparse.ArgumentParser(description="Fast cached CLI inference for nemotron-3.5-super-vl.tbin")
    parser.add_argument("--tbin", default="nemotron-3.5-super-vl.tbin")
    parser.add_argument("--prompt", default="User: Describe the image.\nAssistant:")
    parser.add_argument("--max-tokens", type=int, default=24)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--color", choices=["red", "green", "blue"], default=None)
    args = parser.parse_args()

    runner = TbinNemotronVLRunner(args.tbin, verify_crc=True)
    if args.interactive:
        print(f"Loaded {args.tbin} (step={runner.meta.get('step')}, loss={runner.meta.get('loss'):.4f}, vision={runner.meta.get('vision_flag_set')})")
        print("Prefix prompt with [red]/[green]/[blue] to attach a synthetic test image. Type 'exit' to quit.")
        while True:
            try:
                msg = input("\nYou> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not msg or msg.lower() in {"exit", "quit"}:
                break
            img = None
            for col in ("red", "green", "blue"):
                tag = f"[{col}]"
                if msg.lower().startswith(tag):
                    img = make_synthetic_test_image(runner.cfg["vision_img_size"], col)
                    msg = msg[len(tag) :].strip()
                    break
            text, n, ms, tps = runner.generate(f"User: {msg}\nAssistant:", image=img, max_tokens=args.max_tokens, temperature=args.temperature)
            print(f"Nemotron-VL> {text.strip()}")
            print(f"  [{n} tok in {ms:.1f} ms | {tps:.2f} tok/s | vision={'on' if img is not None else 'off'}]")
        return

    if args.verify:
        txt_out, txt_n, txt_ms, txt_tps = runner.generate("User: Explain what Mamba-2 is.\nAssistant:", image=None, max_tokens=16, temperature=0.0)
        img = make_synthetic_test_image(runner.cfg["vision_img_size"], "blue")
        vl_out, vl_n, vl_ms, vl_tps = runner.generate("User: What color square is in the image?\nAssistant:", image=img, max_tokens=16, temperature=0.0)
        print(
            json.dumps(
                {
                    "tbin": args.tbin,
                    "engine": "v2-cached-vl-mamba-gqa",
                    "arch": runner.meta.get("arch"),
                    "vision_flag_set": runner.meta.get("vision_flag_set"),
                    "step": runner.meta.get("step"),
                    "load_ms": round(runner.load_ms, 2),
                    "text_only": {"tokens": txt_n, "ms": round(txt_ms, 1), "tok_per_s": round(txt_tps, 2), "output": txt_out},
                    "image_plus_text": {"tokens": vl_n, "ms": round(vl_ms, 1), "tok_per_s": round(vl_tps, 2), "output": vl_out},
                },
                indent=2,
            )
        )
        return

    img = make_synthetic_test_image(runner.cfg["vision_img_size"], args.color) if args.color else None
    out, n, ms, tps = runner.generate(args.prompt, image=img, max_tokens=args.max_tokens, temperature=args.temperature)
    print(out)
    print(f"\n[{n} tok in {ms:.1f} ms | {tps:.2f} tok/s]")


if __name__ == "__main__":
    main()
