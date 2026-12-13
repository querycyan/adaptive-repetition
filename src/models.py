"""
Causal Transformer Models (models.py)
=====================================
4-layer Pre-LN decoder-only Transformers with RoPE and tied token embeddings:
  - 800K : d_model=128, n_heads=8,  n_layers=4 (~810K parameters)
  - 3M   : d_model=256, n_heads=16, n_layers=4 (~3.19M parameters)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from env import MAX_SEQ_LEN, VOCAB_SIZE


MODEL_TIERS: Dict[str, Dict[str, int | float]] = {
    "800K": {"d_model": 128, "n_heads": 8,  "n_layers": 4, "default_lr": 5.72e-4},
    "3M":   {"d_model": 256, "n_heads": 16, "n_layers": 4, "default_lr": 5.00e-4},
}


@dataclass
class TransformerConfig:
    vocab_size: int = VOCAB_SIZE
    max_seq_len: int = MAX_SEQ_LEN
    d_model: int = 128
    n_heads: int = 8
    n_layers: int = 4
    mlp_ratio: int = 4
    rope_theta: float = 10000.0

    @classmethod
    def from_tier(cls, tier: str) -> "TransformerConfig":
        if tier not in MODEL_TIERS:
            raise ValueError(f"Unknown model tier '{tier}', choose from {list(MODEL_TIERS)}")
        spec = MODEL_TIERS[tier]
        return cls(
            d_model=int(spec["d_model"]),
            n_heads=int(spec["n_heads"]),
            n_layers=int(spec["n_layers"]),
        )


def _build_rope_cache(seq_len: int, head_dim: int, theta: float = 10000.0) -> Tuple[torch.Tensor, torch.Tensor]:
    assert head_dim % 2 == 0
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    pos = torch.arange(seq_len, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    return freqs.cos()[None, None, :, :], freqs.sin()[None, None, :, :]


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    T = x.size(2)
    c = cos[:, :, :T, :].to(dtype=x.dtype)
    s = sin[:, :, :T, :].to(dtype=x.dtype)
    x_even, x_odd = x[..., 0::2], x[..., 1::2]
    out_even = x_even * c - x_odd * s
    out_odd = x_even * s + x_odd * c
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor, rope_cos: torch.Tensor, rope_sin: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim).unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        q = _apply_rope(q, rope_cos, rope_sin)
        k = _apply_rope(k, rope_cos, rope_sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out_proj(y.transpose(1, 2).contiguous().view(B, T, C))


class MLP(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        hidden = cfg.mlp_ratio * cfg.d_model
        self.fc1 = nn.Linear(cfg.d_model, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor, rope_cos: torch.Tensor, rope_sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), rope_cos=rope_cos, rope_sin=rope_sin)
        x = x + self.mlp(self.ln2(x))
        return x


class CausalTransformer(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        cos, sin = _build_rope_cache(cfg.max_seq_len, cfg.d_model // cfg.n_heads, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        for blk in self.blocks:
            for mod in (blk.attn.qkv, blk.attn.out_proj, blk.mlp.fc1, blk.mlp.fc2):
                nn.init.normal_(mod.weight, mean=0.0, std=0.02)
            nn.init.ones_(blk.ln1.weight)
            nn.init.zeros_(blk.ln1.bias)
            nn.init.ones_(blk.ln2.weight)
            nn.init.zeros_(blk.ln2.bias)
        nn.init.ones_(self.ln_f.weight)
        nn.init.zeros_(self.ln_f.bias)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(idx)
        for blk in self.blocks:
            x = blk(x, rope_cos=self.rope_cos, rope_sin=self.rope_sin)
        return F.linear(self.ln_f(x), self.tok_emb.weight)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def get_optimizer_param_groups(self, base_lr: float, weight_decay: float = 0.01) -> List[Dict]:
        """2D weights receive weight decay; 1D LayerNorm parameters receive zero weight decay."""
        emb_params = [self.tok_emb.weight]
        emb_ids = {id(self.tok_emb.weight)}
        hidden_decay, no_decay = [], []
        for p in self.parameters():
            if not p.requires_grad or id(p) in emb_ids:
                continue
            if p.ndim >= 2:
                hidden_decay.append(p)
            else:
                no_decay.append(p)
        return [
            {"params": emb_params, "lr": base_lr, "weight_decay": weight_decay},
            {"params": hidden_decay, "lr": base_lr, "weight_decay": weight_decay},
            {"params": no_decay, "lr": base_lr, "weight_decay": 0.0},
        ]
