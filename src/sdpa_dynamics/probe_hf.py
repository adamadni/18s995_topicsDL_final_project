"""GPU-ready HuggingFace open-weight probing harness for SDPA dynamics (Neon Build Spec v2).

Supports all 6 model families: ``gpt2``, ``gpt_neox`` (Pythia), ``qwen3`` (Marin Delphi),
``llama`` (SmolLM2, GQA), ``olmo``, and ``olmo2``.

Features:
- Strict ``torch.float32`` assertion (F8), ``--device auto|cuda|cpu``, equal-length batching.
- Kernel-matched fast SDPA path (delegating to HF's registered ``sdpa`` kernel with GQA
  support, F2 parity < 1e-4 vs. stock ``sdpa``) and eager streaming path (pre-mask raw
  logits F1, F2 parity < 1e-4 vs. stock ``eager``, zero retention of T x T tensors).
- Pre-final-LayerNorm block residual capture (never uses post-LN ``outputs.hidden_states[-1]``).
- Interventions I1–I6 (with held-out 32-doc reachability-checked relative-RMS-noise & MLP
  calibration; isolated content-only I5 shuffle) and Ablations B1–B5 (row 0 never edited;
  causal running-mean B3; residual-space B4).
- Architecture audit (Marin ``q_norm``/``k_norm`` execution + learnable gains + position-
  independent ``rotary_emb.inv_freq`` vs. Llama-3 formula) and per-head QK spectral products.
"""

from __future__ import annotations

import gc
import math
import time
import uuid
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, PreTrainedModel
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from sdpa_dynamics.data import PreparedInputs
from sdpa_dynamics.metrics import (
    C_GRID_25,
    _alignment_with_eigenvector,
    _compute_w_ov_spectral_props,
    compute_attention_metrics,
    compute_head_streaming_stats,
    compute_mechanical_null_from_attn,
    compute_ov_value_ratio,
    compute_residual_geometry,
    compute_value_transport_metrics,
)

_DTYPE_MAP: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}


def resolve_device(device: str = "auto") -> torch.device:
    """Resolve ``'auto'`` -> CUDA if available else CPU."""
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def assert_model_float32(model: nn.Module) -> None:
    """Fix F8: assert every floating-point parameter and buffer is torch.float32."""
    for name, p in model.named_parameters():
        if p.is_floating_point() and p.dtype != torch.float32:
            raise TypeError(f"F8 violation: parameter '{name}' has dtype {p.dtype}, expected float32")
    for name, b in model.named_buffers():
        if b.is_floating_point() and b.dtype != torch.float32:
            raise TypeError(f"F8 violation: buffer '{name}' has dtype {b.dtype}, expected float32")


def _repeat_kv(hidden_states: Tensor, n_rep: int) -> Tensor:
    """Expand KV tensor (B, H_kv, T, d_h) to (B, H_kv * n_rep, T, d_h)."""
    if n_rep == 1:
        return hidden_states
    bsz, n_kv_heads, seq_len, head_dim = hidden_states.shape
    expanded = hidden_states[:, :, None, :, :].expand(
        bsz, n_kv_heads, n_rep, seq_len, head_dim
    )
    return expanded.reshape(bsz, n_kv_heads * n_rep, seq_len, head_dim)


def _get_model_dims(config: Any) -> tuple[int, int, int, int, int]:
    """Return (n_layers, hidden_size, n_heads, n_kv_heads, head_dim) for any supported config."""
    n_layers = int(
        getattr(config, "num_hidden_layers", None)
        or getattr(config, "n_layer", None)
        or 0
    )
    hidden_size = int(
        getattr(config, "hidden_size", None)
        or getattr(config, "n_embd", None)
        or 0
    )
    n_heads = int(
        getattr(config, "num_attention_heads", None)
        or getattr(config, "n_head", None)
        or 0
    )
    n_kv_heads = int(getattr(config, "num_key_value_heads", None) or n_heads)
    head_dim = int(getattr(config, "head_dim", None) or (hidden_size // max(1, n_heads)))
    return n_layers, hidden_size, n_heads, n_kv_heads, head_dim


def _get_layer_blocks(model: PreTrainedModel) -> list[nn.Module]:
    """Return the ordered list of transformer block modules (pre-final-LayerNorm outputs)."""
    model_type = getattr(model.config, "model_type", "")
    if model_type == "gpt2":
        return list(model.transformer.h)
    if model_type == "gpt_neox":
        return list(model.gpt_neox.layers)
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return list(model.model.layers)
    raise ValueError(f"Unsupported model_type='{model_type}' for block extraction.")


def _get_layer_attn_modules(model: PreTrainedModel) -> list[nn.Module]:
    """Return the ordered list of attention submodules for each transformer layer."""
    model_type = getattr(model.config, "model_type", "")
    if model_type == "gpt2":
        return [layer.attn for layer in model.transformer.h]
    if model_type == "gpt_neox":
        return [layer.attention for layer in model.gpt_neox.layers]
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return [layer.self_attn for layer in model.model.layers]
    raise ValueError(f"Unsupported model_type='{model_type}' for layer extraction.")


def _get_layer_o_proj_modules(model: PreTrainedModel) -> list[nn.Module]:
    """Return the ordered list of attention output-projection submodules."""
    model_type = getattr(model.config, "model_type", "")
    attns = _get_layer_attn_modules(model)
    if model_type == "gpt2":
        return [a.c_proj for a in attns]
    if model_type == "gpt_neox":
        return [a.dense for a in attns]
    return [a.o_proj for a in attns]


def _get_layer_mlp_modules(model: PreTrainedModel) -> list[nn.Module]:
    """Return the ordered list of MLP submodules for each transformer layer."""
    return [block.mlp for block in _get_layer_blocks(model)]


def get_layer_third_indices(n_layers: int, group: str) -> set[int]:
    """Return layer indices belonging to 'early', 'middle', 'late', or 'all'."""
    if group == "all":
        return set(range(n_layers))
    if n_layers % 3 != 0:
        raise ValueError(f"n_layers={n_layers} is not divisible by 3 for group='{group}'")
    third = n_layers // 3
    if group == "early":
        return set(range(0, third))
    if group == "middle":
        return set(range(third, 2 * third))
    if group == "late":
        return set(range(2 * third, n_layers))
    raise ValueError(f"Unknown layer group: '{group}'")


def extract_w_o_grams(model: PreTrainedModel, layer_idx: int) -> Tensor:
    """Extract per-head float64 Gram matrices G^(h) = (W_O^(h))^T W_O^(h) of shape (H, d_h, d_h)."""
    model_type = getattr(model.config, "model_type", "")
    _, _, n_heads, _, head_dim = _get_model_dims(model.config)
    o_mod = _get_layer_o_proj_modules(model)[layer_idx]
    w = o_mod.weight.detach().to(device="cpu", dtype=torch.float64)
    if model_type == "gpt2":
        # Conv1D weight has shape (H * d_h, d_model) -> transpose to (d_model, H * d_h)
        w = w.T
    # w is (d_model, H * d_h) -> reshape to (d_model, H, d_h)
    w_heads = w.reshape(w.shape[0], n_heads, head_dim)
    # G[h] = W_O^(h)^T W_O^(h)
    return torch.einsum("dhp,dhq->hpq", w_heads, w_heads)


def extract_qk_spectral_products(model: PreTrainedModel) -> np.ndarray:
    """Extract per-layer, per-head QK spectral norm products ||W_Q^(h)||_2 ||W_K^(h)||_2 / sqrt(d_h)."""
    model_type = getattr(model.config, "model_type", "")
    n_layers, hidden_size, n_heads, n_kv_heads, head_dim = _get_model_dims(model.config)
    attns = _get_layer_attn_modules(model)
    out = np.zeros((n_layers, n_heads), dtype=np.float64)
    scale = 1.0 / math.sqrt(float(head_dim))

    for l_idx, attn in enumerate(attns):
        if model_type == "gpt2":
            w_qkv = attn.c_attn.weight.detach().cpu().float()  # (d, 3*d)
            w_q = w_qkv[:, :hidden_size].T.reshape(n_heads, head_dim, hidden_size)
            w_k = w_qkv[:, hidden_size : 2 * hidden_size].T.reshape(n_heads, head_dim, hidden_size)
        elif model_type == "gpt_neox":
            qkv = attn.query_key_value.weight.detach().cpu().float()
            qkv = qkv.view(n_heads, 3, head_dim, hidden_size)
            w_q = qkv[:, 0, :, :]
            w_k = qkv[:, 1, :, :]
        else:
            w_q = attn.q_proj.weight.detach().cpu().float().reshape(n_heads, head_dim, hidden_size)
            w_k_kv = attn.k_proj.weight.detach().cpu().float().reshape(n_kv_heads, head_dim, hidden_size)
            if n_kv_heads != n_heads:
                w_k = w_k_kv.repeat_interleave(n_heads // n_kv_heads, dim=0)
            else:
                w_k = w_k_kv
        for h in range(n_heads):
            sq = float(torch.linalg.matrix_norm(w_q[h], ord=2).item())
            sk = float(torch.linalg.matrix_norm(w_k[h], ord=2).item())
            out[l_idx, h] = sq * sk * scale
    return out


def compute_llama3_rope_inv_freq(
    head_dim: int,
    theta: float,
    factor: float,
    low_freq_factor: float,
    high_freq_factor: float,
    original_max_position_embeddings: int,
) -> Tensor:
    """Compute exact position-independent Llama-3 scaled RoPE inv_freq vector."""
    base_inv_freq = 1.0 / (
        float(theta) ** (torch.arange(0, head_dim, 2, dtype=torch.float64) / float(head_dim))
    )
    wavelen = 2.0 * math.pi / base_inv_freq
    low_freq_wavelen = float(original_max_position_embeddings) / float(low_freq_factor)
    high_freq_wavelen = float(original_max_position_embeddings) / float(high_freq_factor)

    inv_freq = torch.where(wavelen > low_freq_wavelen, base_inv_freq / float(factor), base_inv_freq)
    smooth = (
        float(original_max_position_embeddings) / wavelen - float(low_freq_factor)
    ) / (float(high_freq_factor) - float(low_freq_factor))
    smoothed = (1.0 - smooth) * (base_inv_freq / float(factor)) + smooth * base_inv_freq
    is_medium = (wavelen >= high_freq_wavelen) & (wavelen <= low_freq_wavelen)
    return torch.where(is_medium, smoothed, inv_freq).to(torch.float32)


def verify_model_architecture(
    model: PreTrainedModel,
    device: Optional[torch.device] = None,
) -> dict[str, Any]:
    """Audit loaded model architecture: QK-norm presence/execution, learnable gains, and RoPE inv_freq.

    Specifically checks Audit v4/v5/v6 Marin requirements:
    - Confirms ``q_norm`` / ``k_norm`` exist and actually execute during forward.
    - Computes per-layer typical RMS gain product ``G_rms`` and worst-case bound ``B_l = sqrt(d_h) * max |g_q * g_k|``.
    - Records ``rope_parameters`` and compares position-independent ``rotary_emb.inv_freq``
      against the Llama-3 RoPE scaling formula when ``rope_type == 'llama3'``.
    """
    cfg = model.config
    cfg_dict = cfg.to_dict()
    n_layers, hidden_size, n_heads, n_kv_heads, head_dim = _get_model_dims(cfg)
    attns = _get_layer_attn_modules(model)
    dev = device if device is not None else next(model.parameters()).device

    q_norm_calls = [0] * n_layers
    k_norm_calls = [0] * n_layers
    handles: list[Any] = []
    has_qk_norm = all(hasattr(a, "q_norm") and hasattr(a, "k_norm") for a in attns)

    if has_qk_norm:
        for l_idx, a in enumerate(attns):
            handles.append(
                a.q_norm.register_forward_hook(lambda _m, _inp, _out, i=l_idx: q_norm_calls.__setitem__(i, q_norm_calls[i] + 1))
            )
            handles.append(
                a.k_norm.register_forward_hook(lambda _m, _inp, _out, i=l_idx: k_norm_calls.__setitem__(i, k_norm_calls[i] + 1))
            )

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            dummy = torch.tensor([[1, 2, 3, 4]], dtype=torch.long, device=dev)
            model(input_ids=dummy, use_cache=False)
    finally:
        for h in handles:
            h.remove()
        if was_training:
            model.train()

    qk_norm_executed = bool(has_qk_norm and all(c > 0 for c in q_norm_calls) and all(c > 0 for c in k_norm_calls))

    gain_stats: list[dict[str, float]] = []
    if has_qk_norm:
        for l_idx, a in enumerate(attns):
            gq = a.q_norm.weight.detach().cpu().to(torch.float64)
            gk = a.k_norm.weight.detach().cpu().to(torch.float64)
            # Handle matching length (qwen3: head_dim; olmo2: n_heads*head_dim vs n_kv_heads*head_dim)
            if gq.shape == gk.shape:
                prod = gq * gk
            else:
                n_rep = gq.numel() // gk.numel()
                gk_exp = gk.reshape(n_kv_heads, head_dim).repeat_interleave(n_rep, dim=0).reshape(-1)
                prod = gq * gk_exp
            g_rms = float(torch.sqrt(torch.mean(prod * prod)).item())
            max_abs_prod = float(torch.max(torch.abs(prod)).item())
            b_bound = float(math.sqrt(head_dim) * max_abs_prod)
            gain_stats.append(
                {
                    "layer": int(l_idx),
                    "g_rms": g_rms,
                    "b_bound": b_bound,
                    "b_bound_over_sqrt_dh": max_abs_prod,
                    "q_gain_min": float(gq.min().item()),
                    "q_gain_median": float(gq.median().item()),
                    "q_gain_max": float(gq.max().item()),
                    "k_gain_min": float(gk.min().item()),
                    "k_gain_median": float(gk.median().item()),
                    "k_gain_max": float(gk.max().item()),
                }
            )

    max_g_rms = max((g["g_rms"] for g in gain_stats), default=None)
    max_b_bound = max((g["b_bound"] for g in gain_stats), default=None)
    sanity_b_threshold = float(3.0 * math.sqrt(head_dim))
    gain_sanity_pass = (
        bool(max_g_rms is not None and max_b_bound is not None and max_g_rms <= 3.0 and max_b_bound <= sanity_b_threshold)
        if has_qk_norm
        else None
    )

    # RoPE audit (position-independent inv_freq check per Audit v5 §3 & v6 §3)
    rope_params = cfg_dict.get("rope_parameters") or cfg_dict.get("rope_scaling") or {}
    rope_audit: dict[str, Any] = {
        "rope_parameters": rope_params,
        "rope_theta": cfg_dict.get("rope_theta", rope_params.get("rope_theta") if isinstance(rope_params, dict) else None),
        "has_rotary_emb": False,
        "inv_freq_checked": False,
        "inv_freq_matches_llama3_formula": None,
        "inv_freq_max_abs_diff": None,
    }
    rotary_emb = getattr(getattr(model, "model", None), "rotary_emb", None)
    if rotary_emb is not None and hasattr(rotary_emb, "inv_freq"):
        rope_audit["has_rotary_emb"] = True
        inst_inv = rotary_emb.inv_freq.detach().cpu().float()
        rope_audit["inv_freq_len"] = int(inst_inv.numel())
        rope_audit["inv_freq_min"] = float(inst_inv.min().item())
        rope_audit["inv_freq_max"] = float(inst_inv.max().item())
        if isinstance(rope_params, dict) and rope_params.get("rope_type") == "llama3":
            expected_inv = compute_llama3_rope_inv_freq(
                head_dim=head_dim,
                theta=float(rope_params.get("rope_theta", cfg_dict.get("rope_theta", 500000.0))),
                factor=float(rope_params["factor"]),
                low_freq_factor=float(rope_params["low_freq_factor"]),
                high_freq_factor=float(rope_params["high_freq_factor"]),
                original_max_position_embeddings=int(rope_params["original_max_position_embeddings"]),
            )
            diff = float(torch.max(torch.abs(inst_inv - expected_inv)).item())
            rope_audit["inv_freq_checked"] = True
            rope_audit["inv_freq_max_abs_diff"] = diff
            rope_audit["inv_freq_matches_llama3_formula"] = bool(diff < 1e-5)

    return {
        "model_type": str(getattr(cfg, "model_type", "unknown")),
        "architectures": list(getattr(cfg, "architectures", []) or []),
        "n_layers": int(n_layers),
        "hidden_size": int(hidden_size),
        "n_heads": int(n_heads),
        "n_kv_heads": int(n_kv_heads),
        "head_dim": int(head_dim),
        "max_position_embeddings": int(
            getattr(cfg, "max_position_embeddings", None) or getattr(cfg, "n_positions", 0) or 0
        ),
        "has_qk_norm": bool(has_qk_norm),
        "qk_norm_executed": bool(qk_norm_executed),
        "gain_stats_per_layer": gain_stats,
        "max_g_rms": max_g_rms,
        "max_b_bound": max_b_bound,
        "unit_gain_b_bound": float(math.sqrt(head_dim)),
        "sanity_b_threshold": sanity_b_threshold,
        "gain_sanity_pass": gain_sanity_pass,
        "rope_audit": rope_audit,
    }


@dataclass
class ProbeIntervention:
    """Declarative specification for interventions I1–I6 and ablations B1–B5."""

    mode: str = "none"  # none, I1, I2, I3, I4, I5, I6_mlp, I6_noise, B1, B2, B3, B4, B5
    c: float = 1.0
    layer_subset: Optional[set[int]] = None
    head_mask_per_layer: Optional[dict[int, Tensor]] = None  # bool mask (H,) of active heads
    b5_base_ablation: str = "B1"  # For mode="B5": "B1" or "B2"
    mlp_scale: float = 1.0
    noise_sigma: float = 0.0
    seed: int = 42
    use_fast_path: bool = False

    def __post_init__(self) -> None:
        valid = {"none", "I1", "I2", "I3", "I4", "I5", "I6_mlp", "I6_noise", "B1", "B2", "B3", "B4", "B5"}
        if self.mode not in valid:
            raise ValueError(f"Unknown intervention mode '{self.mode}'. Expected one of {sorted(valid)}")
        if not math.isfinite(self.c) or self.c <= 0.0:
            raise ValueError(f"c must be finite and > 0, got {self.c}")
        if not math.isfinite(self.mlp_scale) or self.mlp_scale < 0.0 or self.mlp_scale > 1.0:
            raise ValueError(
                f"W3/C10 violation: I6 mlp_scale attenuates only and must be in [0, 1], got {self.mlp_scale}"
            )
        if not math.isfinite(self.noise_sigma) or self.noise_sigma < 0.0 or self.noise_sigma > 10.0:
            raise ValueError(f"noise_sigma must be in [0, 10.0], got {self.noise_sigma}")
        if self.b5_base_ablation not in {"B1", "B2"}:
            raise ValueError(f"b5_base_ablation must be 'B1' or 'B2', got '{self.b5_base_ablation}'")
        if self.mode == "B5" and self.layer_subset is None and self.head_mask_per_layer is None:
            raise ValueError("B5 requires layer_subset and/or head_mask_per_layer")
        if self.use_fast_path and self.mode in {"I3", "I4", "I5", "B1", "B2", "B3", "B4", "B5"}:
            raise ValueError(f"mode='{self.mode}' requires eager path (use_fast_path=False)")


class HFProbeHarness:
    """Memory-safe, GPU-ready fp32 hook harness for Neon Build Spec experiments."""

    def __init__(
        self,
        model: PreTrainedModel,
        device: str | torch.device = "auto",
    ) -> None:
        self.device = resolve_device(str(device)) if isinstance(device, str) else device
        if self.device.type == "cpu":
            torch.set_num_threads(2)
        assert_model_float32(model)
        self.model = model.to(self.device)
        self.model.eval()
        self.config = model.config
        self.n_layers, self.hidden_size, self.n_heads, self.n_kv_heads, self.head_dim = _get_model_dims(
            self.config
        )
        self.blocks = _get_layer_blocks(self.model)
        self.attn_modules = _get_layer_attn_modules(self.model)
        self.o_proj_modules = _get_layer_o_proj_modules(self.model)
        self.mlp_modules = _get_layer_mlp_modules(self.model)
        self.module_to_layer_idx = {id(m): idx for idx, m in enumerate(self.attn_modules)}
        # Precompute exact per-head W_O Gram matrices once (CPU float64)
        self.w_o_grams = [extract_w_o_grams(self.model, l_idx) for l_idx in range(self.n_layers)]

    def _is_layer_active(self, layer_idx: int, intervention: ProbeIntervention) -> bool:
        if intervention.layer_subset is None:
            return True
        return layer_idx in intervention.layer_subset

    def _active_head_mask(self, layer_idx: int, intervention: ProbeIntervention, device: torch.device) -> Tensor:
        if intervention.head_mask_per_layer is not None and layer_idx in intervention.head_mask_per_layer:
            return intervention.head_mask_per_layer[layer_idx].to(device=device, dtype=torch.bool)
        return torch.ones(self.n_heads, dtype=torch.bool, device=device)

    def run_pass(
        self,
        prepared: PreparedInputs,
        intervention: ProbeIntervention = ProbeIntervention(),
        batch_size: int = 1,
        collect_attn_stats: bool = True,
        compute_c_curve: bool = False,
        c_grid: np.ndarray = C_GRID_25,
        pos_bins: Optional[list[tuple[int, int]]] = None,
        max_rows_per_bin: Optional[int] = None,
        include_a4_no_self: bool = False,
        include_a5_total: bool = False,
        compute_ov_ratios: bool = True,
        compute_mechanical_null: bool = False,
        fixed_secondary_cols_per_layer: Optional[list[np.ndarray]] = None,
        capture_probe_residuals: bool = True,
        capture_all_layer_residuals: bool = True,
        return_logits: bool = False,
        capture_layer0_debug: bool = False,
    ) -> dict[str, Any]:
        """Run a full pass over ``prepared`` under ``intervention`` with streaming aggregation.

        Note on I3/I4: when ``mode in ('I3', 'I4')``, ``attn_stats`` records pre-edit raw logit
        spread/gap alongside post-edit ``content_entropy`` and ``sink_mass``.

        Args:
            prepared: Equal-length tokenized inputs (N, T) with explicit probe window & first token.
            intervention: ``ProbeIntervention`` configuring I1–I6 or B1–B5.
            batch_size: Number of documents per forward batch (no padding).
            collect_attn_stats: If True, forces eager path and computes per-head streaming stats.
            compute_c_curve: If True, evaluates the 25-point h_i(c) response curve inside hook.
            capture_probe_residuals: Captures pre-final-LayerNorm block outputs on the probe window
                and position 0 (all layers or last layer only).
            capture_all_layer_residuals: If False, stores only the last block's probe residuals to save RAM.
            return_logits: If True, returns raw final LM logits (for F2 identity tests only).
            capture_layer0_debug: If True, returns layer-0 raw logits & attention for F1/F3/I3/I4/I5 unit tests.
        """
        assert_model_float32(self.model)
        use_fast = bool(intervention.use_fast_path and not collect_attn_stats and not compute_ov_ratios and not compute_mechanical_null and not capture_layer0_debug)
        if use_fast and intervention.mode in {"I3", "I4", "I5", "B1", "B2", "B3", "B4", "B5"}:
            use_fast = False

        N, T = prepared.input_ids.shape
        p_start, p_end = prepared.probe_start, prepared.probe_end
        if p_end - p_start != prepared.probe_len:
            raise ValueError("Invalid probe window slice")

        # Per-document collectors
        probe_losses = np.zeros(N, dtype=np.float64)
        layers_to_store = list(range(self.n_layers)) if capture_all_layer_residuals else [self.n_layers - 1]
        probe_resids: dict[int, np.ndarray] = (
            {l: np.zeros((N, prepared.probe_len, self.hidden_size), dtype=np.float32) for l in layers_to_store}
            if capture_probe_residuals
            else {}
        )
        pos0_resids: dict[int, np.ndarray] = (
            {l: np.zeros((N, self.hidden_size), dtype=np.float32) for l in layers_to_store}
            if capture_probe_residuals
            else {}
        )

        # Per-layer, per-doc attention stats
        per_layer_attn_docs: list[list[dict[str, Any]]] = [[] for _ in range(self.n_layers)]
        per_layer_ov_ratios: list[np.ndarray] = [
            np.zeros((N, self.n_heads), dtype=np.float64) for _ in range(self.n_layers)
        ]
        per_layer_mech_null: list[list[dict[str, np.ndarray]]] = [[] for _ in range(self.n_layers)]
        logits_collected: list[Tensor] = []
        layer0_debug: dict[str, Any] = {}

        # Per-batch mutable hook state
        batch_state: dict[str, Any] = {
            "doc_offset": 0,
            "b4_block_x0": {},
            "b4_inject": {},
        }

        sdpa_stock_fn = ALL_ATTENTION_FUNCTIONS["sdpa"]

        def _fast_attention_forward(
            module: nn.Module,
            query: Tensor,
            key: Tensor,
            value: Tensor,
            attention_mask: Optional[Tensor],
            scaling: Optional[float] = None,
            dropout: float = 0.0,
            **kwargs: Any,
        ) -> tuple[Tensor, Optional[Tensor]]:
            layer_idx = self.module_to_layer_idx.get(id(module), getattr(module, "layer_idx", -1))
            q_in = query
            if (
                intervention.mode in ("I1", "I2")
                and self._is_layer_active(layer_idx, intervention)
                and intervention.c != 1.0
            ):
                # Scale post-QK-Norm & post-RoPE query vectors (Fix F3), respecting active head mask
                active_h = self._active_head_mask(layer_idx, intervention, query.device)
                scale_h = torch.where(
                    active_h,
                    torch.full((self.n_heads,), float(intervention.c), dtype=query.dtype, device=query.device),
                    torch.ones((self.n_heads,), dtype=query.dtype, device=query.device),
                ).view(1, self.n_heads, 1, 1)
                q_in = query * scale_h
            return sdpa_stock_fn(
                module,
                q_in,
                key,
                value,
                attention_mask,
                dropout=0.0,
                scaling=scaling,
                **kwargs,
            )

        def _eager_attention_forward(
            module: nn.Module,
            query: Tensor,
            key: Tensor,
            value: Tensor,
            attention_mask: Optional[Tensor],
            scaling: Optional[float] = None,
            dropout: float = 0.0,
            **kwargs: Any,
        ) -> tuple[Tensor, Tensor]:
            if scaling is None:
                scaling = float(getattr(module, "scaling", query.size(-1) ** -0.5))
            layer_idx = self.module_to_layer_idx.get(id(module), getattr(module, "layer_idx", -1))
            doc_off = int(batch_state["doc_offset"])
            B_cur = query.shape[0]
            t_q = query.shape[2]

            # GQA expansion (Audit #4)
            n_rep = query.shape[1] // key.shape[1]
            key_states = _repeat_kv(key, n_rep)
            value_states = _repeat_kv(value, n_rep)

            # Raw pre-mask logits in fp32 (Fix F1; strictly post-QK-Norm & post-RoPE F3)
            raw_logits_base = torch.matmul(query.float(), key_states.float().transpose(-2, -1)) * float(scaling)

            # Construct causal additive mask (equal-length zero-padding sequences -> transformers passes None)
            if attention_mask is not None:
                if attention_mask.ndim != 4:
                    raise AssertionError(f"Expected 4D additive causal attention_mask, got {tuple(attention_mask.shape)}")
                causal_mask = attention_mask[:, :, :, : key_states.shape[-2]].float()
            else:
                causal_mask = torch.triu(
                    torch.full((t_q, key_states.shape[-2]), float("-inf"), device=raw_logits_base.device, dtype=torch.float32),
                    diagonal=1,
                ).unsqueeze(0).unsqueeze(0)

            active_layer = self._is_layer_active(layer_idx, intervention)
            active_heads = self._active_head_mask(layer_idx, intervention, raw_logits_base.device)
            mode = intervention.mode
            eff_mode = intervention.b5_base_ablation if mode == "B5" else mode
            c_val = float(intervention.c)

            # Effective raw logits for temperature scaling modes (I1, I2, I5, B1, B2, B5)
            apply_c_to_logits = active_layer and (eff_mode in ("I1", "I2", "I5", "B1", "B2")) and (c_val != 1.0)
            if apply_c_to_logits:
                scale_h = torch.where(
                    active_heads,
                    torch.full((self.n_heads,), c_val, dtype=torch.float32, device=raw_logits_base.device),
                    torch.ones((self.n_heads,), dtype=torch.float32, device=raw_logits_base.device),
                ).view(1, self.n_heads, 1, 1)
                raw_logits_eff = raw_logits_base * scale_h
            else:
                raw_logits_eff = raw_logits_base

            # Compute attention weights according to intervention / ablation
            if active_layer and eff_mode == "I3":
                # Content-only temperature: keep s_i from current layer's c=1 logits; sharpen content keys 1..i for i >= 16
                attn_base = torch.softmax(raw_logits_base + causal_mask, dim=-1, dtype=torch.float32)
                attn_weights = attn_base.clone()
                if t_q > 16:
                    s_i = attn_base[:, active_heads, 16:, 0:1]
                    content_logits = raw_logits_base[:, active_heads, 16:, 1:] * c_val
                    content_mask = causal_mask[:, :, 16:, 1:]
                    p_content = torch.softmax(content_logits + content_mask, dim=-1, dtype=torch.float32)
                    attn_weights[:, active_heads, 16:, 0:1] = s_i
                    attn_weights[:, active_heads, 16:, 1:] = (1.0 - s_i) * p_content
            elif active_layer and eff_mode == "I4":
                # Sink-only temperature: take s_i^(c) from scaled logits; keep unscaled content distribution for i >= 16
                attn_base = torch.softmax(raw_logits_base + causal_mask, dim=-1, dtype=torch.float32)
                attn_scaled = torch.softmax(raw_logits_base * c_val + causal_mask, dim=-1, dtype=torch.float32)
                attn_weights = attn_base.clone()
                if t_q > 16:
                    s_i_c = attn_scaled[:, active_heads, 16:, 0:1]
                    content_logits_base = raw_logits_base[:, active_heads, 16:, 1:]
                    content_mask = causal_mask[:, :, 16:, 1:]
                    p_content_base = torch.softmax(content_logits_base + content_mask, dim=-1, dtype=torch.float32)
                    attn_weights[:, active_heads, 16:, 0:1] = s_i_c
                    attn_weights[:, active_heads, 16:, 1:] = (1.0 - s_i_c) * p_content_base
            elif active_layer and eff_mode == "B1":
                # Mask position 0 for rows i >= 1 (row 0 untouched! Audit #7) and renormalize
                masked_logits = (raw_logits_eff + causal_mask).clone()
                if t_q > 1:
                    masked_logits[:, active_heads, 1:, 0] = float("-inf")
                attn_weights = torch.softmax(masked_logits, dim=-1, dtype=torch.float32)
            elif active_layer and eff_mode == "B2":
                # Zero position 0 attention weight for rows i >= 1 without renormalizing (row 0 untouched!)
                attn_weights = torch.softmax(raw_logits_eff + causal_mask, dim=-1, dtype=torch.float32)
                if t_q > 1:
                    attn_weights = attn_weights.clone()
                    attn_weights[:, active_heads, 1:, 0] = 0.0
            else:
                attn_weights = torch.softmax(raw_logits_eff + causal_mask, dim=-1, dtype=torch.float32)

            # I5 target shuffle: strictly permute content keys 1..i for rows i >= 16 (Audit #8)
            if active_layer and mode == "I5" and t_q > 16:
                attn_weights = attn_weights.clone()
                for b_i in range(B_cur):
                    for h_i in range(self.n_heads):
                        if not bool(active_heads[h_i].item()):
                            continue
                        gen = torch.Generator(device="cpu").manual_seed(
                            int(intervention.seed) + 100003 * (doc_off + b_i) + 1009 * layer_idx + 17 * h_i
                        )
                        for row_i in range(16, t_q):
                            perm = torch.randperm(row_i, generator=gen, device="cpu").to(attn_weights.device)
                            content_slice = attn_weights[b_i, h_i, row_i, 1 : row_i + 1]
                            attn_weights[b_i, h_i, row_i, 1 : row_i + 1] = content_slice[perm]

            # Record OV value ratio (and median content OV norm needed by B4)
            rho_v_t: Optional[Tensor] = None
            med_ov_t: Optional[Tensor] = None
            if 0 <= layer_idx < self.n_layers and (compute_ov_ratios or (active_layer and mode == "B4")):
                rho_v_t, med_ov_t = compute_ov_value_ratio(value_states, self.w_o_grams[layer_idx])
                if compute_ov_ratios:
                    per_layer_ov_ratios[layer_idx][doc_off : doc_off + B_cur, :] = rho_v_t.numpy()

            # Streaming attention & logit statistics inside hook (discard T x T immediately)
            if 0 <= layer_idx < self.n_layers and collect_attn_stats:
                fixed_cols = None
                if fixed_secondary_cols_per_layer is not None:
                    fc_all = fixed_secondary_cols_per_layer[layer_idx]
                    fixed_cols = fc_all[doc_off : doc_off + B_cur] if fc_all.ndim == 3 else fc_all
                st = compute_head_streaming_stats(
                    raw_logits=raw_logits_eff,
                    attn_weights=attn_weights,
                    start_row=16,
                    compute_c_curve=compute_c_curve,
                    c_grid=c_grid,
                    pos_bins=pos_bins,
                    max_rows_per_bin=max_rows_per_bin,
                    include_a4_no_self=include_a4_no_self,
                    include_a5_total=include_a5_total,
                    fixed_secondary_cols=fixed_cols,
                )
                per_layer_attn_docs[layer_idx].append(st)

            if 0 <= layer_idx < self.n_layers and compute_mechanical_null:
                fixed_cols = None
                if fixed_secondary_cols_per_layer is not None:
                    fc_all = fixed_secondary_cols_per_layer[layer_idx]
                    fixed_cols = fc_all[doc_off : doc_off + B_cur] if fc_all.ndim == 3 else fc_all
                mn = compute_mechanical_null_from_attn(
                    attn_weights, fixed_secondary_cols=fixed_cols, start_row=16
                )
                per_layer_mech_null[layer_idx].append(
                    {
                        "concentration_index": mn["concentration_index"].numpy(),
                        "top5_share": mn["top5_share"].numpy(),
                        "secondary_sink_mass": mn["secondary_sink_mass"].numpy(),
                    }
                )

            if capture_layer0_debug and layer_idx == 0 and doc_off == 0:
                layer0_debug["raw_logits"] = raw_logits_eff.detach().cpu().clone()
                layer0_debug["attn_weights"] = attn_weights.detach().cpu().clone()

            # Value aggregation (with B3 / B4 handling — row 0 NEVER edited! Audit #7)
            if active_layer and mode == "B3" and t_q > 1:
                # Replace token-0 value on rows i >= 1 with causal running mean of v_1..v_i
                attn_output = torch.matmul(attn_weights.to(value_states.dtype), value_states)
                v_content = value_states[:, :, 1:, :]  # (B, H, T-1, d_h)
                counts = torch.arange(1, t_q, device=value_states.device, dtype=value_states.dtype).view(1, 1, -1, 1)
                causal_mean_v = torch.cumsum(v_content, dim=2) / counts  # (B, H, T-1, d_h)
                v0 = value_states[:, :, 0:1, :]
                delta_v = causal_mean_v - v0
                a0_rows = attn_weights[:, :, 1:, 0:1].to(value_states.dtype)
                head_mask_4d = active_heads.view(1, self.n_heads, 1, 1).to(value_states.dtype)
                attn_output = attn_output.clone()
                attn_output[:, :, 1:, :] = attn_output[:, :, 1:, :] + (a0_rows * delta_v) * head_mask_4d
            elif active_layer and mode == "B4" and t_q > 1:
                # Zero column 0 for rows i >= 1 when multiplying V; add residual-space x_0 in o_proj hook
                attn_no_p0 = attn_weights.clone()
                attn_no_p0[:, active_heads, 1:, 0] = 0.0
                attn_output = torch.matmul(attn_no_p0.to(value_states.dtype), value_states)
                assert med_ov_t is not None
                med_dev = med_ov_t.to(device=attn_weights.device, dtype=torch.float32)  # (B, H)
                head_mask_f = active_heads.view(1, self.n_heads, 1).to(torch.float32)
                # Scalar multiplier per (b, i>=1): sum_{h in active} A_{i,0}^(h) * median_{j>=1} ||o_j^(h)||
                weight_sum = (attn_weights[:, :, 1:, 0] * med_dev.unsqueeze(-1) * head_mask_f).sum(dim=1)  # (B, T-1)
                batch_state["b4_inject"][layer_idx] = weight_sum
            else:
                attn_output = torch.matmul(attn_weights.to(value_states.dtype), value_states)

            attn_output = attn_output.transpose(1, 2).contiguous()
            return attn_output, attn_weights.to(query.dtype)

        # Register hooks
        probe_key = f"sdpa_v2_{uuid.uuid4().hex[:8]}"
        prev_attn_impl = getattr(self.config, "_attn_implementation", "eager")
        ALL_ATTENTION_FUNCTIONS[probe_key] = _fast_attention_forward if use_fast else _eager_attention_forward
        self.config._attn_implementation = probe_key

        handles: list[Any] = []

        # Block pre-hooks (B4 needs block input x_0) and post-hooks (pre-final-LN capture + I6_noise)
        for l_idx, block in enumerate(self.blocks):
            if intervention.mode == "B4" and self._is_layer_active(l_idx, intervention):
                def _pre_hook(_mod: nn.Module, inp: tuple[Any, ...], li: int = l_idx) -> None:
                    x = inp[0]
                    batch_state["b4_block_x0"][li] = x[:, 0, :].detach().float()
                handles.append(block.register_forward_pre_hook(_pre_hook))

            def _block_post_hook(_mod: nn.Module, _inp: Any, output: Any, li: int = l_idx) -> Any:
                is_tuple = isinstance(output, tuple)
                h = output[0] if is_tuple else output
                doc_off = int(batch_state["doc_offset"])
                B_cur = h.shape[0]

                if (
                    intervention.mode == "I6_noise"
                    and intervention.noise_sigma > 0.0
                    and self._is_layer_active(li, intervention)
                    and h.shape[1] > 1
                ):
                    h = h.clone()
                    # Relative noise: sigma * per-position RMS, ZERO noise on position 0!
                    h_content = h[:, 1:, :]
                    rms = torch.sqrt(torch.mean(h_content * h_content, dim=-1, keepdim=True) + 1e-12)
                    eps = torch.empty_like(h_content)
                    for b_i in range(B_cur):
                        gen = torch.Generator(device="cpu").manual_seed(
                            int(intervention.seed) + 7919 * (doc_off + b_i) + 131 * li
                        )
                        noise_cpu = torch.randn(h_content.shape[1:], generator=gen, dtype=torch.float32)
                        eps[b_i] = noise_cpu.to(device=h.device, dtype=h.dtype)
                    h[:, 1:, :] = h_content + float(intervention.noise_sigma) * rms * eps
                    output = (h,) + output[1:] if is_tuple else h

                if capture_probe_residuals and li in probe_resids:
                    probe_resids[li][doc_off : doc_off + B_cur] = h[:, p_start:p_end, :].detach().cpu().float().numpy()
                    pos0_resids[li][doc_off : doc_off + B_cur] = h[:, 0, :].detach().cpu().float().numpy()
                return output

            handles.append(block.register_forward_hook(_block_post_hook))

        # B4 o_proj output hook (injects residual-space x_0 on rows i >= 1 only; row 0 untouched!)
        if intervention.mode == "B4":
            for l_idx, o_mod in enumerate(self.o_proj_modules):
                if not self._is_layer_active(l_idx, intervention):
                    continue
                def _o_proj_hook(_mod: nn.Module, _inp: Any, output: Any, li: int = l_idx) -> Any:
                    if li not in batch_state["b4_inject"] or li not in batch_state["b4_block_x0"]:
                        return output
                    weight_sum = batch_state["b4_inject"].pop(li)  # (B, T-1)
                    x0 = batch_state["b4_block_x0"].pop(li)  # (B, d)
                    x0_norm = torch.linalg.vector_norm(x0, dim=-1, keepdim=True).clamp(min=1e-12)
                    x0_unit = x0 / x0_norm  # (B, d)
                    out = output.clone()
                    out[:, 1:, :] = out[:, 1:, :] + (
                        weight_sum.unsqueeze(-1) * x0_unit.unsqueeze(1)
                    ).to(out.dtype)
                    return out
                handles.append(o_mod.register_forward_hook(_o_proj_hook))

        # I6_mlp hook (scales MLP output by mlp_scale)
        if intervention.mode == "I6_mlp":
            for l_idx, mlp_mod in enumerate(self.mlp_modules):
                if not self._is_layer_active(l_idx, intervention):
                    continue
                def _mlp_hook(_mod: nn.Module, _inp: Any, output: Any) -> Any:
                    if isinstance(output, tuple):
                        return (output[0] * float(intervention.mlp_scale),) + output[1:]
                    return output * float(intervention.mlp_scale)
                handles.append(mlp_mod.register_forward_hook(_mlp_hook))

        t0 = time.perf_counter()
        try:
            with torch.no_grad():
                for start in range(0, N, batch_size):
                    end = min(start + batch_size, N)
                    batch_state["doc_offset"] = start
                    batch_ids = prepared.input_ids[start:end].to(self.device)
                    outputs = self.model(
                        input_ids=batch_ids,
                        output_hidden_states=False,
                        output_attentions=False,
                        use_cache=False,
                    )
                    lm_logits = outputs.logits.float()  # (B, T, V)
                    if return_logits:
                        logits_collected.append(lm_logits.detach().cpu())

                    # Probe-window next-token cross-entropy in nats:
                    # predicting tokens at positions [p_start .. p_end-1] from logits [p_start-1 .. p_end-2]
                    pred_logits = lm_logits[:, p_start - 1 : p_end - 1, :]  # (B, M, V)
                    targets = batch_ids[:, p_start:p_end]  # (B, M)
                    loss_tok = F.cross_entropy(
                        pred_logits.reshape(-1, pred_logits.shape[-1]),
                        targets.reshape(-1),
                        reduction="none",
                    ).reshape(end - start, prepared.probe_len)
                    probe_losses[start:end] = loss_tok.mean(dim=-1).detach().cpu().numpy()
                    del outputs, lm_logits
        finally:
            for h in handles:
                h.remove()
            self.config._attn_implementation = prev_attn_impl
            ALL_ATTENTION_FUNCTIONS.pop(probe_key, None)

        wall_sec = time.perf_counter() - t0

        # Concatenate batched streaming attention stats across documents
        attn_merged: list[dict[str, Any]] = []
        if collect_attn_stats:
            for l_idx in range(self.n_layers):
                parts = per_layer_attn_docs[l_idx]
                merged: dict[str, Any] = {}
                for key in (
                    "sink_mass",
                    "content_entropy",
                    "total_entropy",
                    "logit_spread",
                    "logit_gap",
                    "logit_excess_kurtosis",
                    "self_key_top1_share",
                    "fixed_offset_top1_share",
                    "modal_offset",
                    "inconsistent_spread_entropy_count",
                    "total_row_count",
                    "concentration_index",
                    "top5_share",
                    "top5_cols",
                    "secondary_sink_mass",
                ):
                    merged[key] = np.concatenate([p[key] for p in parts], axis=0)
                if compute_c_curve and parts and "c_curve" in parts[0]:
                    cc0 = parts[0]["c_curve"]
                    merged["c_curve"] = {
                        "bins": cc0["bins"],
                        "c_grid": cc0["c_grid"],
                        "bin_h_sum": np.concatenate([p["c_curve"]["bin_h_sum"] for p in parts], axis=0),
                        "bin_spread_sum": np.concatenate([p["c_curve"]["bin_spread_sum"] for p in parts], axis=0),
                        "bin_gap_sum": np.concatenate([p["c_curve"]["bin_gap_sum"] for p in parts], axis=0),
                        "bin_row_counts_per_doc": cc0["bin_row_counts"],
                        "bin_log_i_sum_per_doc": cc0["bin_log_i_sum"],
                        "bin_sampled_rows": cc0["bin_sampled_rows"],
                        "bin_h_no_self_sum": (
                            np.concatenate([p["c_curve"]["bin_h_no_self_sum"] for p in parts], axis=0)
                            if cc0["bin_h_no_self_sum"] is not None
                            else None
                        ),
                        "bin_h_total_sum": (
                            np.concatenate([p["c_curve"]["bin_h_total_sum"] for p in parts], axis=0)
                            if cc0["bin_h_total_sum"] is not None
                            else None
                        ),
                    }
                attn_merged.append(merged)

        mech_null_merged: list[dict[str, np.ndarray]] = []
        if compute_mechanical_null:
            for l_idx in range(self.n_layers):
                parts = per_layer_mech_null[l_idx]
                mech_null_merged.append(
                    {
                        k: np.concatenate([p[k] for p in parts], axis=0)
                        for k in ("concentration_index", "top5_share", "secondary_sink_mass")
                    }
                )

        res: dict[str, Any] = {
            "wall_time_sec": float(wall_sec),
            "used_fast_path": bool(use_fast),
            "n_docs": int(N),
            "seq_len": int(T),
            "first_token_condition": prepared.first_token_condition,
            "first_token_ids": list(prepared.first_token_ids),
            "probe_loss_per_doc": probe_losses,
            "probe_loss_mean": float(probe_losses.mean()),
            "probe_residuals": probe_resids,
            "pos0_residuals": pos0_resids,
            "attn_stats": attn_merged,
            "ov_value_ratios": per_layer_ov_ratios if compute_ov_ratios else [],
            "mechanical_null": mech_null_merged,
        }
        if return_logits:
            res["logits"] = torch.cat(logits_collected, dim=0)
        if capture_layer0_debug:
            res["layer0_debug"] = layer0_debug
        return res

    def estimate_global_means(
        self,
        held_out_prepared: PreparedInputs,
        intervention: ProbeIntervention = ProbeIntervention(),
        batch_size: int = 1,
        all_layers: bool = True,
    ) -> dict[int, np.ndarray]:
        """Estimate per-layer held-out global mean vectors over the 32 held-out docs (Fix F6)."""
        out = self.run_pass(
            held_out_prepared,
            intervention=intervention,
            batch_size=batch_size,
            collect_attn_stats=False,
            compute_ov_ratios=False,
            capture_probe_residuals=True,
            capture_all_layer_residuals=all_layers,
        )
        means: dict[int, np.ndarray] = {}
        for l_idx, arr in out["probe_residuals"].items():
            # arr: (N_held_out, 128, d) -> mean over docs and probe positions -> (d,)
            means[l_idx] = arr.astype(np.float64).mean(axis=(0, 1))
        return means


def calibrate_i6_control(
    harness: HFProbeHarness,
    held_out_prepared: PreparedInputs,
    target_loss: float,
    base_loss: float,
    control_kind: str,
    batch_size: int = 1,
    seed: int = 42,
    max_iters: int = 14,
    sigma_max: float = 10.0,
) -> dict[str, Any]:
    """Calibrate I6 MLP scaling (alpha in [0, 1]) or relative residual noise (sigma in [0, sigma_max]).

    Follows agreed rules:
    - Calibrated on the 32 held-out docs separately per (context_length, first_token_condition, target_c).
    - Checks reachability BEFORE bisecting (never extrapolates).
    - Tolerance = max(0.01 * |target_loss - base_loss|, 0.005 nats).
    """
    if control_kind not in ("mlp", "noise"):
        raise ValueError(f"control_kind must be 'mlp' or 'noise', got '{control_kind}'")

    tol = max(0.01 * abs(target_loss - base_loss), 0.005)
    if target_loss <= base_loss + tol:
        return {
            "control_kind": control_kind,
            "reachable": True,
            "param": 1.0 if control_kind == "mlp" else 0.0,
            "held_out_loss": float(base_loss),
            "target_loss": float(target_loss),
            "base_loss": float(base_loss),
            "tolerance": float(tol),
            "iters": 0,
            "note": "target_within_base_tolerance",
        }

    def _eval_param(val: float) -> float:
        if control_kind == "mlp":
            interv = ProbeIntervention(mode="I6_mlp", mlp_scale=val, use_fast_path=True, seed=seed)
        else:
            interv = ProbeIntervention(mode="I6_noise", noise_sigma=val, use_fast_path=True, seed=seed)
        res = harness.run_pass(
            held_out_prepared,
            intervention=interv,
            batch_size=batch_size,
            collect_attn_stats=False,
            compute_ov_ratios=False,
            capture_probe_residuals=False,
        )
        return float(res["probe_loss_mean"])

    # Reachability check BEFORE bisecting
    extreme_val = 0.0 if control_kind == "mlp" else float(sigma_max)
    extreme_loss = _eval_param(extreme_val)
    if extreme_loss < target_loss - tol:
        return {
            "control_kind": control_kind,
            "reachable": False,
            "param": None,
            "extreme_param": float(extreme_val),
            "extreme_loss": float(extreme_loss),
            "target_loss": float(target_loss),
            "base_loss": float(base_loss),
            "tolerance": float(tol),
            "iters": 0,
            "note": "target_loss_unreachable",
        }

    # Monotone bisection:
    # - For mlp: alpha=1 -> base_loss (low), alpha=0 -> extreme_loss (high)
    # - For noise: sigma=0 -> base_loss (low), sigma=sigma_max -> extreme_loss (high)
    lo_param = 1.0 if control_kind == "mlp" else 0.0  # corresponds to lower loss
    hi_param = extreme_val  # corresponds to higher loss
    best_param = hi_param
    best_loss = extreme_loss
    best_err = abs(extreme_loss - target_loss)

    iters_done = 0
    for it in range(1, max_iters + 1):
        iters_done = it
        mid = 0.5 * (lo_param + hi_param)
        mid_loss = _eval_param(mid)
        err = abs(mid_loss - target_loss)
        if err < best_err:
            best_err = err
            best_param = mid
            best_loss = mid_loss
        if err <= tol:
            break
        if mid_loss < target_loss:
            lo_param = mid
        else:
            hi_param = mid

    return {
        "control_kind": control_kind,
        "reachable": True,
        "param": float(best_param),
        "held_out_loss": float(best_loss),
        "target_loss": float(target_loss),
        "base_loss": float(base_loss),
        "tolerance": float(tol),
        "achieved_error": float(best_err),
        "iters": int(iters_done),
        "note": "ok" if best_err <= tol else "max_iters_reached",
    }


def load_hf_model_fp32(
    model_id: str,
    revision: str = "main",
    attn_implementation: str = "eager",
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Load a HuggingFace causal LM strictly in fp32 eval mode by pinned commit SHA (F8, P3)."""
    from sdpa_dynamics.data import canonicalize_model_id, resolve_pinned_revision

    canon_id = canonicalize_model_id(model_id)
    pinned_sha = resolve_pinned_revision(canon_id, revision)
    tokenizer = AutoTokenizer.from_pretrained(canon_id, revision=pinned_sha)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            canon_id,
            revision=pinned_sha,
            dtype=torch.float32,
            low_cpu_mem_usage=True,
            attn_implementation=attn_implementation,
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            canon_id,
            revision=pinned_sha,
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True,
            attn_implementation=attn_implementation,
        )
    model.eval()
    model._pinned_commit_sha = pinned_sha  # type: ignore[attr-defined]
    assert_model_float32(model)
    return model, tokenizer


# ---------------------------------------------------------------------------
# Legacy pilot-only helpers (G13: NEVER imported or called by Phase 0 / E1-E4)
# ---------------------------------------------------------------------------


def _extract_w_ov(model: PreTrainedModel, layer_idx: int) -> Tensor:
    """Extract effective (d, d) float32 W_O W_V matrix in column-vector convention y = W_OV x."""
    model_type = getattr(model.config, "model_type", "")
    _, hidden_size, n_heads, n_kv_heads, head_dim = _get_model_dims(model.config)
    attn = _get_layer_attn_modules(model)[layer_idx]

    if model_type == "gpt2":
        w_v = attn.c_attn.weight[:, 2 * hidden_size : 3 * hidden_size].detach().float().T
        w_o = attn.c_proj.weight.detach().float().T
        return (w_o @ w_v).cpu()

    if model_type == "gpt_neox":
        qkv_w = attn.query_key_value.weight.detach().float()
        qkv_w = qkv_w.view(n_heads, 3, head_dim, hidden_size)
        w_v = qkv_w[:, 2, :, :].reshape(n_heads * head_dim, hidden_size)
        w_o = attn.dense.weight.detach().float()
        return (w_o @ w_v).cpu()

    if hasattr(attn, "v_proj") and hasattr(attn, "o_proj"):
        v_w = attn.v_proj.weight.detach().float()
        if n_kv_heads != n_heads:
            n_rep = n_heads // n_kv_heads
            v_w = (
                v_w.view(n_kv_heads, head_dim, hidden_size)
                .repeat_interleave(n_rep, dim=0)
                .reshape(n_heads * head_dim, hidden_size)
            )
        w_o = attn.o_proj.weight.detach().float()
        return (w_o @ v_w).cpu()

    raise ValueError(
        f"Cannot extract W_OV for model_type='{model_type}' (attn={type(attn).__name__})."
    )


def _tokenize_prompt(
    tokenizer: PreTrainedTokenizerBase,
    prompt: str,
    max_length: int,
    prepend_bos: bool,
) -> Tensor:
    """Tokenize a single prompt to shape (1, T) with consistent BOS handling."""
    enc = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
        add_special_tokens=True,
    )
    input_ids: Tensor = enc["input_ids"]
    if input_ids.ndim == 1:
        input_ids = input_ids.unsqueeze(0)
    input_ids = input_ids.to(dtype=torch.long)

    bos_id = (
        tokenizer.bos_token_id
        if getattr(tokenizer, "bos_token_id", None) is not None
        else getattr(tokenizer, "eos_token_id", None)
    )
    if prepend_bos and bos_id is not None:
        if input_ids.shape[1] == 0 or int(input_ids[0, 0].item()) != int(bos_id):
            bos_tok = torch.tensor([[int(bos_id)]], dtype=input_ids.dtype)
            input_ids = torch.cat([bos_tok, input_ids], dim=1)[:, :max_length]

    if input_ids.shape[1] == 0:
        fallback_id = int(bos_id) if bos_id is not None else 0
        input_ids = torch.tensor([[fallback_id]], dtype=torch.long)
    return input_ids


def _assert_all_finite(obj: Any, path: str = "root") -> None:
    """Recursively verify that every float in obj is finite (no NaN/Inf)."""
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float detected at {path}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_all_finite(item, f"{path}[{idx}]")


# G13 legacy-only boundary: this function permits bf16/fp16, reads post-final-LayerNorm
# outputs.hidden_states[-1], and is paired with probe_hf_model (which loads by branch name
# rather than pinned SHA) strictly to reproduce pilot results (e.g., 4930 trace).
# Never import or invoke from Phase 0 or E1-E4 pipelines, and do not re-export from __init__.
def probe_loaded_model(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompts: list[str],
    max_length: int = 128,
    beta_multiplier: float = 1.0,
    ablate_bos: bool = False,
    prepend_bos: bool = True,
    model_id: str = "",
    revision: str = "main",
    dtype: str = "float32",
) -> dict[str, Any]:
    """Legacy pilot-only prompt-probing helper (permits bf16/fp16, reads post-final-LN hidden_states[-1]).

    Exists only to reproduce committed pilot results (such as the 4930 trace) alongside
    probe_hf_model (which loads by branch name rather than pinned SHA). Do NOT upgrade
    to float32-only or pre-LN capture, do not re-export from sdpa_dynamics.__init__, and
    never import from run_phase0_gates.py or run_e1..run_e4.
    """
    torch.set_num_threads(2)
    if not prompts:
        raise ValueError("prompts must be a non-empty list of strings.")
    if not math.isfinite(beta_multiplier) or beta_multiplier < 0.0:
        raise ValueError(
            f"beta_multiplier must be finite and >= 0, got {beta_multiplier}"
        )
    if max_length < 1:
        raise ValueError(f"max_length must be >= 1, got {max_length}")

    t_start = time.perf_counter()
    was_training = model.training
    model.eval()

    config = model.config
    model_type = str(getattr(config, "model_type", "unknown"))
    n_layers, hidden_size, n_heads, n_kv_heads, _ = _get_model_dims(config)
    attn_modules = _get_layer_attn_modules(model)
    if len(attn_modules) != n_layers:
        n_layers = len(attn_modules)
    module_to_layer_idx: dict[int, int] = {id(m): idx for idx, m in enumerate(attn_modules)}

    layer_spectral_props: list[tuple[float, float, Tensor]] = []
    for layer_idx in range(n_layers):
        w_ov = _extract_w_ov(model, layer_idx)
        layer_spectral_props.append(_compute_w_ov_spectral_props(w_ov))
        del w_ov

    emb_geom_accum: dict[str, float] = {}
    layer_accum: list[dict[str, float]] = [{} for _ in range(n_layers)]
    probe_buffer: dict[int, dict[str, float]] = {}

    def _probe_attention_forward(
        module: nn.Module,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        attention_mask: Optional[Tensor],
        scaling: Optional[float] = None,
        dropout: float = 0.0,
        **kwargs: Any,
    ) -> tuple[Tensor, Tensor]:
        if scaling is None:
            scaling = float(getattr(module, "scaling", query.size(-1) ** -0.5))
        n_rep = query.shape[1] // key.shape[1]
        key_states = _repeat_kv(key, n_rep)
        value_states = _repeat_kv(value, n_rep)

        effective_scaling = float(scaling) * float(beta_multiplier)
        raw_logits = (
            torch.matmul(query.float(), key_states.float().transpose(-2, -1))
            * effective_scaling
        )

        if attention_mask is not None:
            causal_mask = attention_mask[:, :, :, : key_states.shape[-2]].float()
            logits = raw_logits + causal_mask
        else:
            t_q, t_k = raw_logits.shape[-2], raw_logits.shape[-1]
            mask = torch.triu(
                torch.full((t_q, t_k), float("-inf"), device=raw_logits.device, dtype=torch.float32),
                diagonal=1,
            )
            logits = raw_logits + mask

        if ablate_bos and logits.shape[-2] > 1:
            logits = logits.clone()
            logits[:, :, 1:, 0] = float("-inf")

        attn_weights = torch.softmax(logits, dim=-1, dtype=torch.float32)
        head_mask = kwargs.get("head_mask")
        if head_mask is not None:
            attn_weights = attn_weights * head_mask.float()

        layer_idx = module_to_layer_idx.get(id(module), getattr(module, "layer_idx", -1))
        if 0 <= layer_idx < n_layers:
            # Fix F1: pass pre-mask raw_logits (never masked sentinels)
            attn_m = compute_attention_metrics(attn_weights, logits=raw_logits)
            val_m = compute_value_transport_metrics(
                attn_weights, value_states.float(), sink_idx=0
            )
            probe_buffer[layer_idx] = {**attn_m, **val_m}

        attn_output = torch.matmul(attn_weights.to(value_states.dtype), value_states)
        attn_output = attn_output.transpose(1, 2).contiguous()
        return attn_output, attn_weights.to(query.dtype)

    probe_key = f"sdpa_dynamics_probe_{uuid.uuid4().hex[:8]}"
    prev_attn_impl = getattr(config, "_attn_implementation", "eager")
    ALL_ATTENTION_FUNCTIONS[probe_key] = _probe_attention_forward
    config._attn_implementation = probe_key

    try:
        with torch.no_grad():
            for p_idx, prompt in enumerate(prompts):
                probe_buffer.clear()
                input_ids = _tokenize_prompt(tokenizer, prompt, max_length, prepend_bos)
                outputs = model(
                    input_ids=input_ids,
                    output_hidden_states=True,
                    output_attentions=False,
                    use_cache=False,
                )
                hidden_states = outputs.hidden_states

                emb_geom = compute_residual_geometry(hidden_states[0], bos_idx=0)
                if p_idx == 0:
                    emb_geom_accum = dict(emb_geom)
                else:
                    for k, v in emb_geom.items():
                        emb_geom_accum[k] += v

                for layer_idx in range(n_layers):
                    h_layer = hidden_states[layer_idx + 1]
                    geom_m = compute_residual_geometry(h_layer, bos_idx=0)
                    lam_max, spec_gap, xi_unit = layer_spectral_props[layer_idx]
                    align = _alignment_with_eigenvector(h_layer, xi_unit, bos_idx=0)
                    spec_m = {
                        "v_lambda_max_real": lam_max,
                        "v_spectral_gap": spec_gap,
                        "non_bos_eigenvector_alignment": align,
                    }
                    merged = {**probe_buffer.get(layer_idx, {}), **geom_m, **spec_m}
                    if p_idx == 0:
                        layer_accum[layer_idx] = dict(merged)
                    else:
                        for k, v in merged.items():
                            layer_accum[layer_idx][k] += v

                del outputs, hidden_states
    finally:
        config._attn_implementation = prev_attn_impl
        ALL_ATTENTION_FUNCTIONS.pop(probe_key, None)
        if was_training:
            model.train()

    n_prompts = len(prompts)
    embedding_geometry = {k: float(v / n_prompts) for k, v in emb_geom_accum.items()}

    layers_out: list[dict[str, Any]] = []
    for layer_idx in range(n_layers):
        row: dict[str, Any] = {"layer": int(layer_idx)}
        for k, v in layer_accum[layer_idx].items():
            row[k] = float(v / n_prompts)
        layers_out.append(row)

    def _layer_mean(key: str) -> float:
        vals = [float(r[key]) for r in layers_out if key in r]
        return float(sum(vals) / len(vals)) if vals else 0.0

    sink1_vals = [float(r.get("sink1_mean", 0.0)) for r in layers_out]
    max_sink1 = max(sink1_vals) if sink1_vals else 0.0
    layer_of_max_sink1 = int(sink1_vals.index(max_sink1)) if sink1_vals else 0

    result: dict[str, Any] = {
        "model_id": model_id or str(getattr(config, "_name_or_path", "")),
        "revision": revision,
        "model_type": model_type,
        "dtype": dtype,
        "n_layers": int(n_layers),
        "hidden_size": int(hidden_size),
        "n_heads": int(n_heads),
        "n_kv_heads": int(n_kv_heads),
        "beta_multiplier": float(beta_multiplier),
        "ablate_bos": bool(ablate_bos),
        "n_prompts": int(n_prompts),
        "max_length": int(max_length),
        "wall_time_sec": float(time.perf_counter() - t_start),
        "embedding_geometry": embedding_geometry,
        "layers": layers_out,
        "summary": {
            "mean_sink1": _layer_mean("sink1_mean"),
            "max_sink1": float(max_sink1),
            "layer_of_max_sink1": layer_of_max_sink1,
            "mean_erank_all": _layer_mean("erank_all"),
            "mean_erank_non_bos": _layer_mean("erank_non_bos"),
            "mean_cosine_non_bos": _layer_mean("cosine_non_bos_mean"),
            "mean_cosine_to_bos": _layer_mean("cosine_to_bos_mean"),
            "mean_rho_v_sink": _layer_mean("rho_v_sink"),
            "mean_attn_entropy": _layer_mean("attn_entropy_mean"),
            "mean_logit_spread_allrows": _layer_mean("logit_spread_allrows"),
            "mean_logit_gap_allrows": _layer_mean("logit_gap_allrows"),
        },
    }

    _assert_all_finite(result)
    return result


# G13 legacy-only boundary: this function permits bf16/fp16, loads HuggingFace checkpoints by
# mutable branch/revision name (not checkpoint_shas.json pinned SHAs), reads post-final-LayerNorm
# outputs.hidden_states[-1] via probe_loaded_model, and exists strictly to reproduce
# pilot results (e.g., 4930 trace). Never import or invoke from Phase 0 or E1-E4 pipelines,
# and do not re-export from sdpa_dynamics.__init__.
def probe_hf_model(
    model_id: str,
    prompts: list[str],
    revision: str = "main",
    dtype: str = "float32",
    max_length: int = 128,
    beta_multiplier: float = 1.0,
    ablate_bos: bool = False,
    prepend_bos: bool = True,
) -> dict[str, Any]:
    """Legacy pilot-only HF loader/prober (permits bf16/fp16, loads by branch name, reads post-final-LN hidden_states[-1]).

    Exists only to reproduce committed pilot results (such as the 4930 trace); it intentionally
    loads by branch/revision name rather than pinned SHAs. Do NOT upgrade to float32-only or
    pre-LN capture, do not re-export from sdpa_dynamics.__init__, and never import from
    run_phase0_gates.py or run_e1..run_e4.
    """
    torch.set_num_threads(2)
    if dtype not in _DTYPE_MAP:
        raise ValueError(
            f"Unsupported dtype='{dtype}'. Expected one of {tuple(_DTYPE_MAP.keys())}."
        )
    if not prompts:
        raise ValueError("prompts must be a non-empty list of strings.")
    if not math.isfinite(beta_multiplier) or beta_multiplier < 0.0:
        raise ValueError(
            f"beta_multiplier must be finite and >= 0, got {beta_multiplier}"
        )

    torch_dtype = _DTYPE_MAP[dtype]
    tokenizer = None
    model = None
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
        try:
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                revision=revision,
                dtype=torch_dtype,
                low_cpu_mem_usage=True,
                attn_implementation="eager",
            )
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                revision=revision,
                torch_dtype=torch_dtype,
                low_cpu_mem_usage=True,
                attn_implementation="eager",
            )
        model.eval()
        return probe_loaded_model(
            model=model,
            tokenizer=tokenizer,
            prompts=prompts,
            max_length=max_length,
            beta_multiplier=beta_multiplier,
            ablate_bos=ablate_bos,
            prepend_bos=prepend_bos,
            model_id=model_id,
            revision=revision,
            dtype=dtype,
        )
    finally:
        del model
        del tokenizer
        gc.collect()
