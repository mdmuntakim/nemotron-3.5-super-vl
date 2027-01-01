"""Scaled NVIDIA Nemotron 3.5 Super VL model in PyTorch.

Components:
1. Lightweight ViT/patch Vision Encoder + 2x2 Spatial-Merge MLP Projector
2. Hybrid Mamba-2 selective state-space layers interleaved with Grouped-Query Attention (GQA)
3. Sparse Mixture-of-Experts (top-2 routed SwiGLU experts + 1 shared always-active expert)
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import NemotronVLConfig


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(F, "rms_norm"):
            return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).type_as(x) * self.weight


def precompute_rope(dim: int, max_seq_len: int, theta: float = 10000.0) -> Tuple[torch.Tensor, torch.Tensor]:
    half = dim // 2
    freqs = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32) * 2.0 / dim))
    pos = torch.arange(max_seq_len, dtype=torch.float32)
    angles = torch.outer(pos, freqs)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    t = x.shape[2]
    c = cos[:t].unsqueeze(0).unsqueeze(0).to(x.dtype)
    s = sin[:t].unsqueeze(0).unsqueeze(0).to(x.dtype)
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)


class VisionEncoderBlock(nn.Module):
    def __init__(self, dim: int, heads: int, eps: float = 1e-6):
        super().__init__()
        self.n1 = RMSNorm(dim, eps)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True, bias=False)
        self.n2 = RMSNorm(dim, eps)
        self.fc1 = nn.Linear(dim, dim * 2, bias=False)
        self.fc2 = nn.Linear(dim * 2, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.n1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out
        x = x + self.fc2(F.silu(self.fc1(self.n2(x))))
        return x


class VisionEncoderAndProjector(nn.Module):
    """Patch ViT encoder + 2x2 spatial-merge MLP projector -> LLM hidden tokens."""

    def __init__(self, cfg: NemotronVLConfig):
        super().__init__()
        self.cfg = cfg
        self.grid_size = cfg.vision_img_size // cfg.vision_patch_size
        self.n_patches = self.grid_size * self.grid_size
        self.merge = cfg.spatial_merge
        self.merged_tokens = (self.grid_size // self.merge) ** 2

        self.patch_embed = nn.Conv2d(
            cfg.vision_in_chans,
            cfg.vision_d_model,
            kernel_size=cfg.vision_patch_size,
            stride=cfg.vision_patch_size,
            bias=False,
        )
        self.pos_emb = nn.Parameter(torch.zeros(1, self.n_patches, cfg.vision_d_model))
        self.blocks = nn.ModuleList(
            [VisionEncoderBlock(cfg.vision_d_model, cfg.vision_heads, cfg.rms_eps) for _ in range(cfg.vision_layers)]
        )
        self.norm = RMSNorm(cfg.vision_d_model, cfg.rms_eps)
        merge_dim = cfg.vision_d_model * (self.merge * self.merge)
        self.proj_fc1 = nn.Linear(merge_dim, cfg.d_model, bias=False)
        self.proj_fc2 = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        # images: (B, C, H, W)
        bsz = images.shape[0]
        x = self.patch_embed(images).flatten(2).transpose(1, 2) + self.pos_emb
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        # 2x2 spatial merge: (B, G*G, D) -> (B, (G/2)*(G/2), 4*D)
        g = self.grid_size
        m = self.merge
        x = x.view(bsz, g // m, m, g // m, m, self.cfg.vision_d_model)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(bsz, self.merged_tokens, -1)
        return self.proj_fc2(F.silu(self.proj_fc1(x)))


class Mamba2Block(nn.Module):
    """CPU-friendly gated Mamba-2-inspired selective state-space mixer."""

    def __init__(self, cfg: NemotronVLConfig):
        super().__init__()
        self.d_inner = cfg.d_model * cfg.mamba_expand
        self.d_state = cfg.mamba_d_state
        self.in_proj = nn.Linear(cfg.d_model, self.d_inner * 2, bias=False)
        self.conv = nn.Conv1d(
            self.d_inner,
            self.d_inner,
            kernel_size=cfg.mamba_d_conv,
            padding=cfg.mamba_d_conv - 1,
            groups=self.d_inner,
            bias=False,
        )
        # Selective gating: decay (alpha) + input/output state modulation
        self.a_log = nn.Parameter(torch.zeros(self.d_inner))
        self.dt_proj = nn.Linear(self.d_inner, self.d_inner, bias=False)
        self.out_norm = RMSNorm(self.d_inner, cfg.rms_eps)
        self.out_proj = nn.Linear(self.d_inner, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        xz = self.in_proj(x)
        u, gate = xz.chunk(2, dim=-1)
        u = self.conv(u.transpose(1, 2))[:, :, :seqlen].transpose(1, 2)
        u = F.silu(u)

        # Parallelizable exponential decay scan approximation for fast CPU training
        dt = F.softplus(self.dt_proj(u))
        decay = torch.sigmoid(-torch.exp(self.a_log.clamp(-4.0, 2.0)) * dt)  # (B, T, d_inner)
        h = torch.zeros(bsz, self.d_inner, device=x.device, dtype=x.dtype)
        ys = []
        for t in range(seqlen):
            h = decay[:, t] * h + (1.0 - decay[:, t]) * u[:, t]
            ys.append(h)
        y = torch.stack(ys, dim=1)
        y = self.out_norm(y) * F.silu(gate)
        return self.out_proj(y)


class GQAAttention(nn.Module):
    """Grouped-Query Attention with RoPE."""

    def __init__(self, cfg: NemotronVLConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * cfg.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * cfg.head_dim, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        q = self.q_proj(x).view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seqlen, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seqlen, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        rep = self.n_heads // self.n_kv_heads
        if rep > 1:
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(bsz, seqlen, self.n_heads * self.head_dim)
        return self.o_proj(out)


class SwiGLUExpert(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int):
        super().__init__()
        self.w_gate = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_up = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class SparseMoE(nn.Module):
    def __init__(self, cfg: NemotronVLConfig):
        super().__init__()
        self.num_experts = cfg.num_experts
        self.top_k = cfg.top_k
        self.router = nn.Linear(cfg.d_model, cfg.num_experts, bias=False)
        self.shared_expert = SwiGLUExpert(cfg.d_model, cfg.shared_hidden)
        self.experts = nn.ModuleList([SwiGLUExpert(cfg.d_model, cfg.moe_hidden) for _ in range(cfg.num_experts)])

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, seqlen, d = x.shape
        flat_x = x.reshape(-1, d)
        probs = F.softmax(self.router(flat_x).float(), dim=-1)
        topk_w, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-9)

        one_hot = F.one_hot(topk_idx, num_classes=self.num_experts).float()
        aux_loss = self.num_experts * torch.sum(one_hot.mean(dim=(0, 1)) * probs.mean(dim=0))

        out = self.shared_expert(flat_x)
        for e_id, expert in enumerate(self.experts):
            mask = topk_idx == e_id
            if not mask.any():
                continue
            token_idx, slot_idx = mask.nonzero(as_tuple=True)
            w = topk_w[token_idx, slot_idx].unsqueeze(-1).to(flat_x.dtype)
            out.index_add_(0, token_idx, expert(flat_x[token_idx]) * w)
        return out.view(bsz, seqlen, d), aux_loss


class HybridNemotronBlock(nn.Module):
    def __init__(self, cfg: NemotronVLConfig, layer_type: str):
        super().__init__()
        self.layer_type = layer_type
        self.mixer_norm = RMSNorm(cfg.d_model, cfg.rms_eps)
        self.mixer = Mamba2Block(cfg) if layer_type == "mamba" else GQAAttention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model, cfg.rms_eps)
        self.moe = SparseMoE(cfg)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.layer_type == "mamba":
            x = x + self.mixer(self.mixer_norm(x))
        else:
            x = x + self.mixer(self.mixer_norm(x), cos, sin)
        moe_out, aux = self.moe(self.ffn_norm(x))
        return x + moe_out, aux


class Nemotron35SuperVL(nn.Module):
    def __init__(self, cfg: NemotronVLConfig):
        super().__init__()
        self.cfg = cfg
        self.vision = VisionEncoderAndProjector(cfg)
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([HybridNemotronBlock(cfg, lt) for lt in cfg.layer_types[: cfg.n_layers]])
        self.final_norm = RMSNorm(cfg.d_model, cfg.rms_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # tied

        cos, sin = precompute_rope(cfg.head_dim, cfg.max_seq_len + 64, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def active_parameters_per_token(self) -> int:
        total = self.num_parameters()
        # Subtract inactive routed experts per layer
        per_expert = sum(p.numel() for p in self.blocks[0].moe.experts[0].parameters())
        inactive = len(self.blocks) * (self.cfg.num_experts - self.cfg.top_k) * per_expert
        return total - inactive

    def forward(
        self,
        input_ids: torch.Tensor,
        images: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        txt_emb = self.tok_emb(input_ids)
        if images is not None:
            vis_tokens = self.vision(images)
            x = torch.cat([vis_tokens, txt_emb], dim=1)
            n_vis = vis_tokens.shape[1]
        else:
            x = txt_emb
            n_vis = 0

        total_aux = torch.tensor(0.0, device=x.device, dtype=x.dtype)
        for blk in self.blocks:
            x, aux = blk(x, self.rope_cos, self.rope_sin)
            total_aux = total_aux + aux
        x = self.final_norm(x)
        logits = self.lm_head(x)

        loss = None
        if labels is not None:
            txt_logits = logits[:, n_vis:, :]
            ce = F.cross_entropy(
                txt_logits[:, :-1, :].reshape(-1, self.cfg.vocab_size),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )
            loss = ce + self.cfg.aux_loss_weight * (total_aux / len(self.blocks))
        return logits, loss, total_aux
