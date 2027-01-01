"""Export Nemotron 3.5 Super VL checkpoint (.pt) to Q4_0 .tbin v1.1."""
from __future__ import annotations

import argparse
import datetime
import json
import os

import torch

from tbin_format import read_tbin, write_tbin
from tokenizer import MultimodalByteTokenizer


def export_checkpoint(ckpt_path: str, out_path: str, quant: str = "q4_0", verify: bool = True) -> dict:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt["model"]
    cfg = ckpt["config"]

    tensors = {}
    for name, tensor in state.items():
        if name == "lm_head.weight":
            continue  # tied
        tensors[name] = tensor.detach().float().cpu().numpy()

    meta = {
        "format": "tbin-v1.1",
        "arch": "nemotron-3.5-super-vl",
        "config": cfg,
        "tokenizer": MultimodalByteTokenizer().to_dict(),
        "step": int(ckpt.get("step", 0)),
        "loss": float(ckpt.get("loss", 0.0)),
        "val_loss": float(ckpt.get("val_loss", 0.0)),
        "loop_count": int(ckpt.get("loop_count", 0)),
        "exported_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }

    info = write_tbin(out_path, meta, tensors, quant=quant, has_vision=True)
    info["size_mb"] = round(os.path.getsize(out_path) / (1024 * 1024), 3)

    if verify:
        loaded_meta, loaded_tensors = read_tbin(out_path, verify_crc=True)
        assert loaded_meta["arch"] == "nemotron-3.5-super-vl"
        assert loaded_meta["vision_flag_set"] is True
        assert len(loaded_tensors) == len(tensors)
        info["crc_verified"] = True
    else:
        info["crc_verified"] = False

    print(json.dumps(info, indent=2))
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description="Export checkpoint.pt to nemotron-3.5-super-vl.tbin")
    parser.add_argument("--ckpt", default="checkpoint.pt")
    parser.add_argument("--out", default="nemotron-3.5-super-vl.tbin")
    parser.add_argument("--quant", choices=["q4_0", "f32"], default="q4_0")
    parser.add_argument("--no-verify", action="store_true")
    args = parser.parse_args()
    export_checkpoint(args.ckpt, args.out, quant=args.quant, verify=not args.no_verify)


if __name__ == "__main__":
    main()
