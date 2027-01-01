"""Lightweight multimodal (synthetic image-caption + text) streaming data loader."""
from __future__ import annotations

import random
from typing import List, Optional, Tuple

import numpy as np
import torch

from tokenizer import MultimodalByteTokenizer

COLORS = ["red", "green", "blue"]
SHAPES = ["square", "bar", "border"]

TEXT_QA = [
    ("Who are you?", "I am Nemotron 3.5 Super VL Mini, a hybrid Mamba-2, GQA, sparse MoE, and vision-language model."),
    ("Explain what Mamba-2 is.", "Mamba-2 is a selective state-space sequence layer that processes long contexts efficiently with linear complexity."),
    ("What is Grouped-Query Attention?", "GQA shares key and value heads across multiple query heads to reduce KV-cache memory and speed up inference."),
    ("What is Mixture-of-Experts?", "MoE routes each token to a small subset of specialized FFN experts plus a shared expert."),
]


def _render_image(size: int, color: str, shape: str) -> np.ndarray:
    img = np.zeros((3, size, size), dtype=np.float32)
    ch = COLORS.index(color)
    if shape == "square":
        img[ch, size // 4 : (3 * size) // 4, size // 4 : (3 * size) // 4] = 1.0
    elif shape == "bar":
        img[ch, size // 3 : (2 * size) // 3, :] = 1.0
    else:
        img[ch, :6, :] = 1.0
        img[ch, -6:, :] = 1.0
        img[ch, :, :6] = 1.0
        img[ch, :, -6:] = 1.0
    return img


class MultimodalStreamingDataset:
    def __init__(self, img_size: int = 64, seq_len: int = 128, seed: int = 42):
        self.img_size = img_size
        self.seq_len = seq_len
        self.tok = MultimodalByteTokenizer()
        self.rng = random.Random(seed)

    def next_batch(self, batch_size: int, multimodal: bool = True) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        xs: List[List[int]] = []
        ys: List[List[int]] = []
        imgs: List[np.ndarray] = []

        for _ in range(batch_size):
            if multimodal:
                col = self.rng.choice(COLORS)
                shp = self.rng.choice(SHAPES)
                imgs.append(_render_image(self.img_size, col, shp))
                prompt = "User: What color and shape are in the image?\nAssistant:"
                answer = f" A {col} {shp}."
            else:
                q, a = self.rng.choice(TEXT_QA)
                prompt = f"User: {q}\nAssistant:"
                answer = f" {a}"
            p_ids = self.tok.encode(prompt, add_bos=True)
            a_ids = self.tok.encode(answer, add_eos=True)
            full = (p_ids + a_ids)[: self.seq_len]
            labels = ([-100] * len(p_ids) + a_ids)[: self.seq_len]
            pad_n = self.seq_len - len(full)
            if pad_n > 0:
                full = full + [self.tok.pad_id] * pad_n
                labels = labels + [-100] * pad_n
            xs.append(full)
            ys.append(labels)

        img_t = torch.from_numpy(np.stack(imgs, axis=0)) if multimodal else None
        return torch.tensor(xs, dtype=torch.long), img_t, torch.tensor(ys, dtype=torch.long)
