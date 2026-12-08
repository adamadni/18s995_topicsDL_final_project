"""Configurable tiny causal Transformer for controlled SDPA dynamics experiments.

Supports:
- Normalization placements: ``pre_ln``, ``pre_rmsnorm``, ``post_rmsnorm`` (OLMo-2 style)
- Optional per-head QK-Norm (RMSNorm before RoPE, matching Qwen3 / Marin Delphi)
- Explicit SDPA inverse-temperature scaling ``beta_scale`` (mutable via ``set_beta_scale``)
- Optional Rotary Positional Embeddings (RoPE) vs. NoPE (``use_rope=False``)
- Exact diagnostic extraction (``attentions``, pre-softmax ``logits``, ``values``,
  ``hidden_states``, and ``w_ov``) via manual SDPA.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

VALID_NORM_TYPES: tuple[str, ...] = ("pre_ln", "pre_rmsnorm", "post_rmsnorm")


@dataclass
class TinyTransformerConfig:
    """Configuration for :class:`TinyCausalTransformer`."""

    vocab_size: int = 256
    max_seq_len: int = 128
    n_layers: int = 6
    d_model: int = 128
    n_heads: int = 4
    mlp_ratio: int = 4
    norm_type: str = "pre_ln"
    qk_norm: bool = False
    beta_scale: float = 1.0
    use_rope: bool = True
    dropout: float = 0.0
    tie_embeddings: bool = False
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5

    def __post_init__(self) -> None:
        if self.norm_type not in VALID_NORM_TYPES:
            raise ValueError(
                f"Invalid norm_type='{self.norm_type}'. Expected one of {VALID_NORM_TYPES}."
            )
        if self.d_model < 1 or self.n_heads < 1 or self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be a positive multiple of n_heads ({self.n_heads})."
            )
        head_dim = self.d_model // self.n_heads
        if self.use_rope and head_dim % 2 != 0:
            raise ValueError(
                f"head_dim ({head_dim}) must be even when use_rope=True."
            )
        if not math.isfinite(self.beta_scale) or self.beta_scale < 0.0:
            raise ValueError(
                f"beta_scale must be finite and >= 0, got {self.beta_scale}"
            )
        if self.n_layers < 1:
            raise ValueError(f"n_layers must be >= 1, got {self.n_layers}")
        if self.vocab_size < 2:
            raise ValueError(f"vocab_size must be >= 2, got {self.vocab_size}")
        if self.max_seq_len < 2:
            raise ValueError(f"max_seq_len must be >= 2, got {self.max_seq_len}")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}")
        if self.mlp_ratio < 1:
            raise ValueError(f"mlp_ratio must be >= 1, got {self.mlp_ratio}")
        if not math.isfinite(self.norm_eps) or self.norm_eps <= 0.0:
            raise ValueError(f"norm_eps must be finite and > 0, got {self.norm_eps}")
        if not math.isfinite(self.rope_theta) or self.rope_theta <= 0.0:
            raise ValueError(f"rope_theta must be finite and > 0, got {self.rope_theta}")


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        x_f = x.float()
        normed = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normed.to(x.dtype) * self.weight


def precompute_rope_cache(
    max_seq_len: int,
    head_dim: int,
    theta: float = 10000.0,
) -> tuple[Tensor, Tensor]:
    """Precompute half-split RoPE cos/sin tables of shape (max_seq_len, head_dim)."""
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    )
    positions = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)  # (T, head_dim // 2)
    cos = torch.cat([freqs.cos(), freqs.cos()], dim=-1)
    sin = torch.cat([freqs.sin(), freqs.sin()], dim=-1)
    return cos, sin


def _rotate_half(x: Tensor) -> Tensor:
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Apply RoPE to tensor x of shape (B, H, T, head_dim)."""
    seq_len = x.shape[-2]
    cos_t = cos[:seq_len].to(device=x.device, dtype=x.dtype).unsqueeze(0).unsqueeze(0)
    sin_t = sin[:seq_len].to(device=x.device, dtype=x.dtype).unsqueeze(0).unsqueeze(0)
    return (x * cos_t) + (_rotate_half(x) * sin_t)


def _make_norm(norm_type: str, dim: int, eps: float) -> nn.Module:
    if norm_type == "pre_ln":
        return nn.LayerNorm(dim, eps=eps)
    return RMSNorm(dim, eps=eps)


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with manual SDPA, optional QK-Norm, and beta_scale."""

    def __init__(self, cfg: TinyTransformerConfig) -> None:
        super().__init__()
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.qk_norm = cfg.qk_norm
        self.beta_scale = float(cfg.beta_scale)

        self.w_q = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.w_k = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.w_v = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.w_o = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

        if self.qk_norm:
            self.q_norm = RMSNorm(self.head_dim, eps=cfg.norm_eps)
            self.k_norm = RMSNorm(self.head_dim, eps=cfg.norm_eps)
        else:
            self.q_norm = None
            self.k_norm = None

        self.attn_drop = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)

    def effective_w_ov(self) -> Tensor:
        """Return effective W_O W_V matrix of shape (d_model, d_model), detached."""
        return (self.w_o.weight.detach().float() @ self.w_v.weight.detach().float())

    def forward(
        self,
        x: Tensor,
        rope_cos: Optional[Tensor] = None,
        rope_sin: Optional[Tensor] = None,
        return_diagnostics: bool = False,
    ) -> tuple[Tensor, Optional[dict[str, Tensor]]]:
        bsz, seq_len, dim = x.shape
        q = self.w_q(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.w_k(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.w_v(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        if self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        if rope_cos is not None and rope_sin is not None:
            q = apply_rope(q, rope_cos, rope_sin)
            k = apply_rope(k, rope_cos, rope_sin)

        scale = self.beta_scale / math.sqrt(self.head_dim)
        logits = torch.matmul(q, k.transpose(-2, -1)) * scale  # (B, H, T, T)

        causal_mask = torch.tril(
            torch.ones((seq_len, seq_len), device=x.device, dtype=torch.bool)
        )
        logits = logits.masked_fill(~causal_mask.view(1, 1, seq_len, seq_len), float("-inf"))

        attn_probs = F.softmax(logits.float(), dim=-1).to(x.dtype)
        attn_out = torch.matmul(self.attn_drop(attn_probs), v)  # (B, H, T, d_h)
        out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        out = self.resid_drop(self.w_o(out))

        diag: Optional[dict[str, Tensor]] = None
        if return_diagnostics:
            diag = {
                "attentions": attn_probs.detach(),
                "logits": logits.detach(),
                "values": v.detach(),
                "w_ov": self.effective_w_ov(),
            }
        return out, diag


class MLP(nn.Module):
    """Two-layer GELU feedforward network."""

    def __init__(self, cfg: TinyTransformerConfig) -> None:
        super().__init__()
        hidden = cfg.d_model * cfg.mlp_ratio
        self.fc1 = nn.Linear(cfg.d_model, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, cfg.d_model, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: Tensor) -> Tensor:
        return self.drop(self.fc2(F.gelu(self.fc1(x))))


class TransformerBlock(nn.Module):
    """Single Transformer block supporting pre_ln, pre_rmsnorm, and post_rmsnorm."""

    def __init__(self, cfg: TinyTransformerConfig) -> None:
        super().__init__()
        self.norm_type = cfg.norm_type
        self.norm1 = _make_norm(cfg.norm_type, cfg.d_model, cfg.norm_eps)
        self.norm2 = _make_norm(cfg.norm_type, cfg.d_model, cfg.norm_eps)
        self.attn = CausalSelfAttention(cfg)
        self.mlp = MLP(cfg)

    def forward(
        self,
        x: Tensor,
        rope_cos: Optional[Tensor] = None,
        rope_sin: Optional[Tensor] = None,
        return_diagnostics: bool = False,
    ) -> tuple[Tensor, Optional[dict[str, Tensor]]]:
        if self.norm_type == "post_rmsnorm":
            attn_out, attn_diag = self.attn(
                x, rope_cos=rope_cos, rope_sin=rope_sin, return_diagnostics=return_diagnostics
            )
            x = x + self.norm1(attn_out)
            x = x + self.norm2(self.mlp(x))
        else:
            attn_out, attn_diag = self.attn(
                self.norm1(x),
                rope_cos=rope_cos,
                rope_sin=rope_sin,
                return_diagnostics=return_diagnostics,
            )
            x = x + attn_out
            x = x + self.mlp(self.norm2(x))
        return x, attn_diag


class TinyCausalTransformer(nn.Module):
    """Configurable small causal language model with full SDPA diagnostic hooks."""

    def __init__(self, cfg: TinyTransformerConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = _make_norm(cfg.norm_type, cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        if cfg.use_rope:
            head_dim = cfg.d_model // cfg.n_heads
            cos, sin = precompute_rope_cache(cfg.max_seq_len, head_dim, theta=cfg.rope_theta)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)
        else:
            self.rope_cos = None
            self.rope_sin = None

        self._init_weights()
        if cfg.tie_embeddings:
            self.lm_head.weight = self.token_emb.weight

    def _init_weights(self) -> None:
        resid_std = 0.02 / math.sqrt(2.0 * self.cfg.n_layers)
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                std = resid_std if (name.endswith("attn.w_o") or name.endswith("mlp.fc2")) else 0.02
                nn.init.normal_(module.weight, mean=0.0, std=std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, (nn.LayerNorm, RMSNorm)):
                nn.init.ones_(module.weight)
                if hasattr(module, "bias") and module.bias is not None:
                    nn.init.zeros_(module.bias)

    def set_beta_scale(self, beta_scale: float) -> None:
        """Update SDPA inverse-temperature multiplier across all layers in-place."""
        if not math.isfinite(beta_scale) or beta_scale < 0.0:
            raise ValueError(
                f"beta_scale must be finite and >= 0, got {beta_scale}"
            )
        self.cfg.beta_scale = float(beta_scale)
        for block in self.blocks:
            block.attn.beta_scale = float(beta_scale)

    def get_w_ov(self, layer_idx: int) -> Tensor:
        """Return effective (d_model, d_model) W_O W_V matrix for the specified layer."""
        return self.blocks[layer_idx].attn.effective_w_ov()

    def forward(
        self,
        input_ids: Tensor,
        return_diagnostics: bool = False,
    ) -> Tensor | tuple[Tensor, dict[str, Any]]:
        if input_ids.ndim != 2:
            raise ValueError(f"Expected 2D input_ids (B, T), got shape {tuple(input_ids.shape)}")
        seq_len = input_ids.shape[1]
        if seq_len < 1:
            raise ValueError(f"Sequence length must be >= 1, got {seq_len}")
        if seq_len > self.cfg.max_seq_len:
            raise ValueError(
                f"Sequence length {seq_len} exceeds max_seq_len={self.cfg.max_seq_len}"
            )

        x = self.drop(self.token_emb(input_ids))

        attentions: list[Tensor] = []
        attn_logits: list[Tensor] = []
        values: list[Tensor] = []
        hidden_states: list[Tensor] = [x.detach()] if return_diagnostics else []
        w_ov_list: list[Tensor] = []

        for block in self.blocks:
            x, diag = block(
                x,
                rope_cos=self.rope_cos,
                rope_sin=self.rope_sin,
                return_diagnostics=return_diagnostics,
            )
            if return_diagnostics and diag is not None:
                attentions.append(diag["attentions"])
                attn_logits.append(diag["logits"])
                values.append(diag["values"])
                w_ov_list.append(diag["w_ov"])
                hidden_states.append(x.detach())

        out_logits = self.lm_head(self.final_norm(x))
        if not return_diagnostics:
            return out_logits

        return out_logits, {
            "attentions": attentions,
            "logits": attn_logits,
            "values": values,
            "hidden_states": hidden_states,
            "w_ov": w_ov_list,
        }
