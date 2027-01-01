"""Configuration profiles for Nemotron 3.5 Super VL.

Includes:
- GH_25M_PROFILE: Scaled CPU-friendly profile (~24-25M total / ~8-10M active params/token)
  designed to train cleanly inside standard GitHub Actions limits (16 GB RAM, 14 GB disk).
- REF_120B_PROFILE: Reference structural blueprint matching NVIDIA Nemotron 3.5 Super VL
  (120B total / 12B active hybrid Mamba-2 + GQA + Sparse MoE + Vision-Language design).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List


@dataclass
class NemotronVLConfig:
    profile_name: str = "nemotron-3.5-super-vl-25m"
    # Text / shared backbone
    vocab_size: int = 264  # 256 byte tokens + special tokens incl. <image>
    d_model: int = 384
    n_layers: int = 6
    layer_types: List[str] = field(
        default_factory=lambda: ["mamba", "mamba", "attn", "mamba", "mamba", "attn"]
    )
    # GQA Attention
    n_heads: int = 6
    n_kv_heads: int = 2
    head_dim: int = 64
    rope_theta: float = 10000.0
    # Mamba-2 selective state-space layer (compact recurrent scan)
    mamba_d_state: int = 32
    mamba_d_conv: int = 4
    mamba_expand: int = 2
    # Sparse MoE FFN (top-2 routed + 1 shared expert)
    num_experts: int = 8
    top_k: int = 2
    moe_hidden: int = 352
    shared_hidden: int = 352
    aux_loss_weight: float = 0.01
    # Vision Encoder (ViT/patch) + 2x2 Spatial-Merge MLP Projector
    vision_img_size: int = 64
    vision_patch_size: int = 8
    vision_in_chans: int = 3
    vision_d_model: int = 192
    vision_layers: int = 2
    vision_heads: int = 4
    spatial_merge: int = 2  # merges 2x2 patch grid -> 1 visual token (64 -> 16 tokens)
    # Sequence & norm
    max_seq_len: int = 256
    rms_eps: float = 1e-6

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict) -> "NemotronVLConfig":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


# Scaled GitHub-Actions-runnable profile (~24.5M total params / ~8.5M active params/token)
GH_25M_PROFILE = NemotronVLConfig()

# Reference blueprint of the full 120B total / 12B active Nemotron 3.5 Super VL architecture
REF_120B_PROFILE = {
    "profile_name": "nemotron-3.5-super-vl-120b-reference",
    "total_params_approx": "120B",
    "active_params_per_token_approx": "12B",
    "backbone": "Hybrid Mamba-2 + Grouped-Query Attention + Sparse MoE (top-k + shared expert)",
    "d_model": 4096,
    "n_layers": 52,
    "n_heads": 32,
    "n_kv_heads": 8,
    "num_experts": 128,
    "top_k": 6,
    "shared_experts": 2,
    "vision_encoder": "SigLIP/ViT-SO400M class patch encoder + 2x2 spatial-merge MLP projector",
    "note": "Reference blueprint only; use GH_25M_PROFILE for CPU training on GitHub Actions.",
}
