"""Incremental Nemotron 3.5 Super VL trainer with 15m auto-checkpoints & SIGTERM handoff."""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import signal
import sys
import time

import torch

from config import GH_25M_PROFILE, NemotronVLConfig
from dataset import MultimodalStreamingDataset
from export_tbin import export_checkpoint
from model import Nemotron35SuperVL

_STOP_REQUESTED = False


def _handle_sigterm(signum, _frame):
    global _STOP_REQUESTED
    _STOP_REQUESTED = True
    print(f"\n[signal] Caught signal {signum}; saving checkpoint & exporting nemotron-3.5-super-vl.tbin...", flush=True)


def save_checkpoint(path: str, model: Nemotron35SuperVL, opt: torch.optim.Optimizer, step: int, loss: float, val_loss: float, loop_count: int) -> None:
    tmp = path + ".tmp"
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "config": model.cfg.to_dict(),
            "step": step,
            "loss": loss,
            "val_loss": val_loss,
            "loop_count": loop_count,
            "saved_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        },
        tmp,
    )
    os.replace(tmp, path)


@torch.no_grad()
def evaluate(model: Nemotron35SuperVL, val_ds: MultimodalStreamingDataset, batch_size: int) -> float:
    model.eval()
    x1, img1, y1 = val_ds.next_batch(batch_size, multimodal=True)
    _, l_vl, _ = model(x1, img1, y1)
    x2, _, y2 = val_ds.next_batch(batch_size, multimodal=False)
    _, l_txt, _ = model(x2, None, y2)
    model.train()
    return 0.5 * (float(l_vl.item()) + float(l_txt.item()))


def main() -> None:
    signal.signal(signal.SIGTERM, _handle_sigterm)
    signal.signal(signal.SIGINT, _handle_sigterm)

    parser = argparse.ArgumentParser(description="Train scaled Nemotron 3.5 Super VL")
    parser.add_argument("--resume", default="")
    parser.add_argument("--ckpt-out", default="checkpoint.pt")
    parser.add_argument("--tbin-out", default="nemotron-3.5-super-vl.tbin")
    parser.add_argument("--status-out", default="status.json")
    parser.add_argument("--loop-count", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--save-interval-sec", type=int, default=900)
    parser.add_argument("--log-every", type=int, default=5)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--threads", type=int, default=max(1, os.cpu_count() or 2))
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    cfg = GH_25M_PROFILE
    start_step = 0
    best_val = float("inf")
    last_loss = 0.0
    ckpt = None

    if args.resume and os.path.exists(args.resume):
        print(f"[resume] Loading {args.resume}...", flush=True)
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        cfg = NemotronVLConfig.from_dict(ckpt["config"])
        start_step = int(ckpt.get("step", 0))
        best_val = float(ckpt.get("val_loss", float("inf")))
        last_loss = float(ckpt.get("loss", 0.0))

    model = Nemotron35SuperVL(cfg)
    if ckpt is not None:
        model.load_state_dict(ckpt["model"])

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05, foreach=True)
    if ckpt is not None and "optimizer" in ckpt:
        try:
            opt.load_state_dict(ckpt["optimizer"])
        except Exception as e:
            print(f"[warn] Could not restore optimizer state: {e}", flush=True)

    train_ds = MultimodalStreamingDataset(img_size=cfg.vision_img_size, seq_len=args.seq_len, seed=42 + args.loop_count * 97 + start_step)
    val_ds = MultimodalStreamingDataset(img_size=cfg.vision_img_size, seq_len=args.seq_len, seed=88888)

    total_p = model.num_parameters()
    active_p = model.active_parameters_per_token()
    print(
        json.dumps(
            {
                "event": "train_start",
                "profile": cfg.profile_name,
                "total_params": total_p,
                "active_params_per_token": active_p,
                "start_step": start_step,
                "loop_count": args.loop_count,
                "threads": args.threads,
            }
        ),
        flush=True,
    )

    step = start_step
    t0 = time.time()
    t_last_save = t0
    total_tokens = 0
    val_loss = best_val if math.isfinite(best_val) else evaluate(model, val_ds, args.batch_size)

    model.train()
    while not _STOP_REQUESTED:
        is_vl = (step % 2 == 0)
        x, imgs, y = train_ds.next_batch(args.batch_size, multimodal=is_vl)
        opt.zero_grad(set_to_none=True)
        _, loss, aux = model(x, imgs, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        step += 1
        last_loss = float(loss.item())
        total_tokens += x.numel()

        if step % args.log_every == 0 or step == start_step + 1:
            dt = max(1e-6, time.time() - t0)
            mode = "VL" if is_vl else "TXT"
            print(f"step={step} mode={mode} loss={last_loss:.4f} aux={float(aux.item()):.4f} tok/s={total_tokens / dt:.1f}", flush=True)

        if step % args.eval_every == 0:
            val_loss = evaluate(model, val_ds, args.batch_size)
            if val_loss < best_val:
                best_val = val_loss
            print(f"[eval] step={step} val_loss={val_loss:.4f} best_val={best_val:.4f}", flush=True)

        now = time.time()
        if (now - t_last_save) >= args.save_interval_sec:
            save_checkpoint(args.ckpt_out, model, opt, step, last_loss, val_loss, args.loop_count)
            t_last_save = now
            print(f"[checkpoint] Periodic 15m save at step={step}", flush=True)

    val_loss = evaluate(model, val_ds, args.batch_size)
    save_checkpoint(args.ckpt_out, model, opt, step, last_loss, val_loss, args.loop_count)
    export_info = export_checkpoint(args.ckpt_out, args.tbin_out, quant="q4_0", verify=True)

    elapsed = max(1e-6, time.time() - t0)
    status = {
        "step": step,
        "loss": round(last_loss, 4),
        "val_loss": round(val_loss, 4),
        "loop_count": args.loop_count,
        "tokens_this_loop": total_tokens,
        "avg_tok_per_s": round(total_tokens / elapsed, 1),
        "elapsed_s": round(elapsed, 1),
        "total_params": total_p,
        "active_params_per_token": active_p,
        "tbin_size_mb": export_info["size_mb"],
        "tbin_crc32c": export_info["crc32c"],
        "has_vision": True,
        "stopped_by_signal": _STOP_REQUESTED,
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    with open(args.status_out, "w", encoding="utf-8") as f:
        json.dump(status, f, indent=2)
    print(json.dumps({"event": "train_done", **status}, indent=2), flush=True)
    sys.exit(0)


if __name__ == "__main__":
    main()
