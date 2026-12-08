"""Decoupled mathematical and empirical metrics for SDPA dynamics (Neon Build Spec v2).

Implements:
- Attention metrics: first-token sink, content entropy h_i (via log-softmax), raw content-key
  logit spread sigma_i and gap g_i (strictly i >= 16, pre-mask, no beta_eff_std), logit excess
  kurtosis, self-key & positional-offset diagnostics, G0 spread-entropy consistency counter,
  streaming 25-point temperature response curves h_i(c), and exposure-normalized content column
  concentration + fixed-set secondary sinks.
- Law-free temperature scale: c_half interpolation (levels 0.3/0.5/0.7, explicit censoring),
  OLS gamma vs. ln(ln(i_b)) over sampled-row geometric bin means, exact fixed-gap closed-form
  root-find, and same-aggregation per-run finite-size gamma reference curves.
- Value transport: exact per-head OV output norms via Gram matrices G^(h) = W_O^(h)T W_O^(h)
  and rho_V = ||o_0|| / median_{j>=1} ||o_j||.
- Probe-window clustering (F6/F7): fixed 128 probe rows excluding position 0, centered (held-out
  global mean) and uncentered unit-normalized effective rank, centered & raw pairwise cosine,
  cosine to position 0, and first-token norm ratio.
- Mechanical null (E4 D4): exact offline renormalization baseline for concentration relocation.
"""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from scipy import optimize as scipy_optimize
from torch import Tensor

EPS: float = 1e-12
RATIO_EPS: float = 1e-8
LOG_EPS: float = 1e-30

C_GRID_25: np.ndarray = np.geomspace(1.0 / 16.0, 16.0, 25, dtype=np.float64)
DEFAULT_CROSSING_LEVELS: tuple[float, ...] = (0.3, 0.5, 0.7)


def _to_float64(x: Tensor | np.ndarray) -> Tensor:
    """Convert a PyTorch Tensor or NumPy array to a detached CPU float64 Tensor."""
    if isinstance(x, np.ndarray):
        t = torch.from_numpy(x)
    elif isinstance(x, torch.Tensor):
        t = x
    else:
        t = torch.as_tensor(x)
    return t.detach().to(device="cpu", dtype=torch.float64)


def _normalize_attn_4d(attn_weights: Tensor | np.ndarray) -> Tensor:
    """Validate and convert attention weights to 4D (B, H, T, T) float64 tensor."""
    a = _to_float64(attn_weights)
    if a.ndim != 4:
        raise ValueError(
            f"attn_weights must be 4D (B, H, T, T), got shape {tuple(a.shape)}"
        )
    if a.shape[0] < 1 or a.shape[1] < 1:
        raise ValueError(
            f"attn_weights must have B >= 1 and H >= 1, got shape {tuple(a.shape)}"
        )
    if a.shape[-1] != a.shape[-2] or a.shape[-1] < 1:
        raise ValueError(
            f"attn_weights last two dims must be square (T, T) with T >= 1, got {tuple(a.shape)}"
        )
    return a


def _normalize_hidden_3d(hidden_states: Tensor | np.ndarray) -> Tensor:
    """Validate and convert hidden states to 3D (B, T, d) float64 tensor."""
    h = _to_float64(hidden_states)
    if h.ndim != 3:
        raise ValueError(
            f"hidden_states must be 3D (B, T, d), got shape {tuple(h.shape)}"
        )
    if h.shape[0] < 1 or h.shape[1] < 1 or h.shape[2] < 1:
        raise ValueError(
            f"hidden_states must have B >= 1, T >= 1, and d >= 1, got {tuple(h.shape)}"
        )
    return h


def _safe_float(val: float | Tensor) -> float:
    """Extract a guaranteed-finite Python float."""
    f = float(val.item()) if isinstance(val, torch.Tensor) else float(val)
    if not math.isfinite(f):
        return 0.0
    return f


def _exact_median_last_dim(x: Tensor) -> Tensor:
    """Compute exact median along dim=-1 (averaging the two middle values for even counts)."""
    n = int(x.shape[-1])
    if n == 0:
        return torch.zeros(x.shape[:-1], dtype=x.dtype, device=x.device)
    if n == 1:
        return x.squeeze(-1)
    sorted_x, _ = torch.sort(x, dim=-1)
    if n % 2 == 1:
        return sorted_x[..., n // 2]
    return 0.5 * (sorted_x[..., n // 2 - 1] + sorted_x[..., n // 2])


def make_log_position_bins(
    seq_len: int,
    start: int = 16,
    n_bins: int = 12,
) -> list[tuple[int, int]]:
    """Construct n_bins log-spaced half-open integer bins covering [start, seq_len).

    Returns a list of non-empty (lo, hi) integer tuples with lo < hi <= seq_len.
    """
    if seq_len <= start:
        return []
    span = seq_len - start
    k = min(n_bins, span)
    raw_edges = np.geomspace(float(start), float(seq_len), k + 1)
    edges = np.rint(raw_edges).astype(np.int64)
    edges[0] = start
    edges[-1] = seq_len
    # Enforce strictly increasing bin boundaries
    for idx in range(1, len(edges)):
        if edges[idx] <= edges[idx - 1]:
            edges[idx] = edges[idx - 1] + 1
    # Back-adjust if overflowed seq_len
    if edges[-1] > seq_len:
        edges[-1] = seq_len
        for idx in range(len(edges) - 2, -1, -1):
            if edges[idx] >= edges[idx + 1]:
                edges[idx] = edges[idx + 1] - 1
    bins = [(int(edges[i]), int(edges[i + 1])) for i in range(len(edges) - 1) if edges[i] < edges[i + 1]]
    return bins


def _sample_bin_rows(lo: int, hi: int, max_rows_per_bin: int | None) -> np.ndarray:
    """Deterministically select integer row indices in [lo, hi) with optional cap."""
    count = hi - lo
    if count <= 0:
        return np.empty(0, dtype=np.int64)
    if max_rows_per_bin is None or count <= max_rows_per_bin:
        return np.arange(lo, hi, dtype=np.int64)
    idx = np.linspace(lo, hi - 1, num=max_rows_per_bin)
    chosen = np.unique(np.rint(idx).astype(np.int64))
    return chosen


def _compute_content_column_concentration(
    attn: Tensor,
    fixed_secondary_cols: Optional[Tensor | np.ndarray] = None,
    start_row: int = 16,
) -> dict[str, Tensor]:
    """Compute exposure-normalized content column concentration and secondary-sink mass.

    For content columns j in {1, ..., T-2}, averages incoming attention from strictly
    future queries i > j: a_j = (1 / (T - 1 - j)) * sum_{i=j+1}^{T-1} A_{i, j}.
    Excludes column 0 (sink) and diagonal i == j (self-attention).

    Args:
        attn: Attention probabilities of shape (B, H, T, T), float64 or float32.
        fixed_secondary_cols: Optional integer indices of shape (B, H, K) or (H, K)
            selecting the fixed top-5 content columns from the unablated run.
        start_row: First query row included in secondary-sink mass average.

    Returns:
        Dict of tensors on CPU float64:
        - ``concentration_index``: (B, H)
        - ``top5_share``: (B, H)
        - ``top5_cols``: (B, H, K) int64 content column indices (in [1, T-2])
        - ``secondary_sink_mass``: (B, H) mean attention per row (i >= start_row) to the 5 cols
    """
    a = attn.detach().to(device="cpu", dtype=torch.float64).clamp(min=0.0)
    B, H, T, _ = a.shape
    if T <= 2:
        zeros = torch.zeros((B, H), dtype=torch.float64)
        return {
            "concentration_index": zeros,
            "top5_share": zeros,
            "top5_cols": torch.zeros((B, H, 0), dtype=torch.long),
            "secondary_sink_mass": zeros,
        }

    strict_tril = torch.tril(torch.ones((T, T), dtype=torch.float64), diagonal=-1)
    future_sums = (a * strict_tril).sum(dim=-2)[:, :, 1 : T - 1]  # (B, H, T-2)
    exposures = torch.arange(T - 2, 0, -1, dtype=torch.float64)  # (T-2,)
    a_j = future_sums / exposures  # (B, H, T-2)

    a_sum = a_j.sum(dim=-1)  # (B, H)
    conc_index = torch.where(
        a_sum > EPS,
        (a_j * a_j).sum(dim=-1) / (a_sum * a_sum + EPS),
        torch.zeros_like(a_sum),
    )

    k_top = min(5, T - 2)
    top_vals, top_rel_idx = torch.topk(a_j, k=k_top, dim=-1)
    top5_cols = top_rel_idx + 1  # shift back to absolute token positions 1..T-2
    top5_share = torch.where(
        a_sum > EPS,
        top_vals.sum(dim=-1) / (a_sum + EPS),
        torch.zeros_like(a_sum),
    )

    if fixed_secondary_cols is not None:
        cols = torch.as_tensor(fixed_secondary_cols, dtype=torch.long, device="cpu")
        if cols.ndim == 2:
            cols = cols.unsqueeze(0).expand(B, -1, -1)
    else:
        cols = top5_cols

    row_start = min(start_row, T - 1) if T > 1 else 0
    if cols.shape[-1] == 0:
        sec_mass = torch.zeros((B, H), dtype=torch.float64)
    else:
        # Gather attention from rows i >= row_start to the chosen content columns
        a_rows = a[:, :, row_start:, :]  # (B, H, R, T)
        idx_exp = cols.unsqueeze(2).expand(B, H, a_rows.shape[2], cols.shape[-1])
        gathered = torch.gather(a_rows, dim=-1, index=idx_exp)  # (B, H, R, K)
        sec_mass = gathered.sum(dim=-1).mean(dim=-1)  # (B, H)

    return {
        "concentration_index": conc_index,
        "top5_share": top5_share,
        "top5_cols": top5_cols,
        "secondary_sink_mass": sec_mass,
    }


def compute_mechanical_null_from_attn(
    unablated_attn: Tensor | np.ndarray,
    fixed_secondary_cols: Optional[Tensor | np.ndarray] = None,
    start_row: int = 16,
) -> dict[str, Tensor]:
    """Compute the exact E4 D4 mechanical null by renormalizing content attention offline.

    For rows i >= 1 and content keys j = 1..i, sets A_null[i, j] = A[i, j] / (1 - A[i, 0])
    and A_null[i, 0] = 0, leaving row 0 untouched. Then applies the identical concentration
    and secondary-sink formulas. On layer 0 under B1 ablation, observed MUST equal this null.
    """
    a = _normalize_attn_4d(unablated_attn).clamp(min=0.0)
    B, H, T, _ = a.shape
    a_null = torch.zeros_like(a)
    a_null[:, :, 0, 0] = a[:, :, 0, 0]
    if T > 1:
        content = a[:, :, 1:, 1:]
        content_sum = content.sum(dim=-1, keepdim=True)
        valid = content_sum > EPS
        a_null[:, :, 1:, 1:] = torch.where(
            valid,
            content / content_sum.clamp(min=EPS),
            torch.zeros_like(content),
        )
    return _compute_content_column_concentration(
        a_null, fixed_secondary_cols=fixed_secondary_cols, start_row=start_row
    )


def compute_head_streaming_stats(
    raw_logits: Tensor,
    attn_weights: Tensor,
    start_row: int = 16,
    compute_c_curve: bool = True,
    c_grid: np.ndarray = C_GRID_25,
    pos_bins: Optional[list[tuple[int, int]]] = None,
    max_rows_per_bin: Optional[int] = None,
    include_a4_no_self: bool = False,
    include_a5_total: bool = False,
    fixed_secondary_cols: Optional[Tensor | np.ndarray] = None,
) -> dict[str, Any]:
    """Compute per-head streaming attention & logit statistics inside a forward hook.

    Operates directly on pre-mask raw logits ``raw_logits`` (B, H, T, T) and post-softmax
    ``attn_weights`` (B, H, T, T) without retaining T x T matrices after return.

    All content-key logit statistics (spread sigma_i, gap g_i, excess kurtosis, self-key share,
    positional offset share, G0 consistency counter) strictly use rows i >= start_row and
    content keys j = 1..i (never masked positions, never position 0).
    """
    work_dtype = torch.float64 if raw_logits.dtype == torch.float64 else torch.float32
    z = raw_logits.detach().to(device="cpu", dtype=work_dtype)
    a = attn_weights.detach().to(device="cpu", dtype=work_dtype).clamp(min=0.0)
    if z.ndim != 4 or a.ndim != 4 or z.shape != a.shape:
        raise ValueError(
            f"raw_logits {tuple(z.shape)} and attn_weights {tuple(a.shape)} must be matching 4D tensors"
        )
    B, H, T, _ = z.shape
    if not torch.isfinite(z).all():
        raise ValueError("raw_logits must be pre-mask and finite (no -inf/NaN sentinels)")

    effective_start = min(int(start_row), int(T))
    n_rows = max(0, T - effective_start)

    # Accumulators per (B, H)
    sink_mass_sum = torch.zeros((B, H), dtype=torch.float64)
    content_ent_sum = torch.zeros((B, H), dtype=torch.float64)
    total_ent_sum = torch.zeros((B, H), dtype=torch.float64)
    spread_sum = torch.zeros((B, H), dtype=torch.float64)
    gap_sum = torch.zeros((B, H), dtype=torch.float64)
    kurt_sum = torch.zeros((B, H), dtype=torch.float64)
    self_top1_sum = torch.zeros((B, H), dtype=torch.float64)
    # Offset histogram for positional-head detection (offset d = i - j in [0, T-1])
    offset_counts = torch.zeros((B, H, T), dtype=torch.int64)

    # Gate G0 spread-entropy consistency counter: (sigma_i > 10.0) & (h_i > 0.5)
    inconsistent_count = torch.zeros((B, H), dtype=torch.int64)
    total_row_count = torch.zeros((B, H), dtype=torch.int64)

    # Exact content-key row loop (rows i >= effective_start; uncapped for summary stats)
    for i in range(effective_start, T):
        z_row = z[:, :, i, 1 : i + 1].to(torch.float64)  # (B, H, i)
        a_row = a[:, :, i, : i + 1].to(torch.float64)  # (B, H, i+1)
        s_i = a_row[:, :, 0]  # (B, H)
        sink_mass_sum += s_i

        # Realized content entropy from post-softmax attention renormalized over 1..i
        a_c = a_row[:, :, 1:]  # (B, H, i)
        c_mass = a_c.sum(dim=-1, keepdim=True)
        a_tilde = torch.where(c_mass > EPS, a_c / c_mass.clamp(min=EPS), torch.zeros_like(a_c))
        log_at = torch.where(a_tilde > 0.0, torch.log(a_tilde.clamp(min=LOG_EPS)), torch.zeros_like(a_tilde))
        ln_i = math.log(i) if i > 1 else 1.0
        h_i = -(a_tilde * log_at).sum(dim=-1) / ln_i  # (B, H)
        content_ent_sum += h_i

        # Total entropy (sink included), normalized by ln(i+1)
        log_a_tot = torch.where(a_row > 0.0, torch.log(a_row.clamp(min=LOG_EPS)), torch.zeros_like(a_row))
        h_tot_i = -(a_row * log_a_tot).sum(dim=-1) / math.log(i + 1)
        total_ent_sum += h_tot_i

        # Raw content-key logit statistics (spread, gap, excess kurtosis)
        mean_z = z_row.mean(dim=-1, keepdim=True)
        centered = z_row - mean_z
        var_z = (centered * centered).mean(dim=-1)  # population variance
        sigma_i = torch.sqrt(var_z.clamp(min=0.0))
        spread_sum += sigma_i

        max_z = z_row.max(dim=-1).values
        med_z = _exact_median_last_dim(z_row)
        gap_i = max_z - med_z
        gap_sum += gap_i

        m4_z = (centered * centered).pow(2).mean(dim=-1)
        excess_kurt = torch.where(
            var_z > EPS,
            m4_z / (var_z.clamp(min=EPS) ** 2) - 3.0,
            torch.zeros_like(var_z),
        )
        kurt_sum += excess_kurt

        # Top content key: self share and offset d = i - j
        argmax_rel = z_row.argmax(dim=-1)  # in 0..i-1, corresponding to key j = argmax_rel + 1
        top_key = argmax_rel + 1
        self_top1_sum += (top_key == i).to(torch.float64)
        offset = i - top_key  # in 0..i-1
        offset_counts.scatter_add_(2, offset.unsqueeze(-1), torch.ones((B, H, 1), dtype=torch.int64))

        # G0 consistency check (only meaningful for i >= 16)
        if i >= start_row:
            inconsistent_count += ((sigma_i > 10.0) & (h_i > 0.5)).to(torch.int64)
            total_row_count += 1

    denom_rows = float(max(1, n_rows))
    sink_mass = sink_mass_sum / denom_rows
    content_entropy = content_ent_sum / denom_rows
    total_entropy = total_ent_sum / denom_rows
    logit_spread = spread_sum / denom_rows
    logit_gap = gap_sum / denom_rows
    logit_excess_kurtosis = kurt_sum / denom_rows
    self_key_top1_share = self_top1_sum / denom_rows

    modal_counts, modal_offsets = offset_counts.max(dim=-1)
    fixed_offset_top1_share = modal_counts.to(torch.float64) / denom_rows

    # Exposure-normalized column concentration
    conc = _compute_content_column_concentration(
        a, fixed_secondary_cols=fixed_secondary_cols, start_row=start_row
    )

    result: dict[str, Any] = {
        "sink_mass": sink_mass.numpy(),  # (B, H)
        "content_entropy": content_entropy.numpy(),  # (B, H)
        "total_entropy": total_entropy.numpy(),  # (B, H)
        "logit_spread": logit_spread.numpy(),  # (B, H)
        "logit_gap": logit_gap.numpy(),  # (B, H)
        "logit_excess_kurtosis": logit_excess_kurtosis.numpy(),  # (B, H)
        "self_key_top1_share": self_key_top1_share.numpy(),  # (B, H)
        "fixed_offset_top1_share": fixed_offset_top1_share.numpy(),  # (B, H)
        "modal_offset": modal_offsets.numpy(),  # (B, H)
        "inconsistent_spread_entropy_count": inconsistent_count.numpy(),  # (B, H)
        "total_row_count": total_row_count.numpy(),  # (B, H)
        "concentration_index": conc["concentration_index"].numpy(),  # (B, H)
        "top5_share": conc["top5_share"].numpy(),  # (B, H)
        "top5_cols": conc["top5_cols"].numpy(),  # (B, H, K)
        "secondary_sink_mass": conc["secondary_sink_mass"].numpy(),  # (B, H)
        "n_rows_evaluated": int(n_rows),
        "start_row": int(effective_start),
    }

    # Optional 25-point temperature response curve binned by log-spaced position bins
    if compute_c_curve:
        bins = pos_bins if pos_bins is not None else make_log_position_bins(T, start=start_row, n_bins=12)
        n_bins = len(bins)
        c_t = torch.as_tensor(c_grid, dtype=work_dtype)  # (K,)
        K = int(c_t.numel())

        bin_h_sum = np.zeros((B, H, n_bins, K), dtype=np.float64)
        bin_spread_sum = np.zeros((B, H, n_bins), dtype=np.float64)
        bin_gap_sum = np.zeros((B, H, n_bins), dtype=np.float64)
        bin_row_counts = np.zeros(n_bins, dtype=np.int64)
        bin_log_i_sum = np.zeros(n_bins, dtype=np.float64)
        bin_sampled_rows: list[np.ndarray] = []

        bin_h_no_self_sum = np.zeros((B, H, n_bins, K), dtype=np.float64) if include_a4_no_self else None
        bin_h_total_sum = np.zeros((B, H, n_bins, K), dtype=np.float64) if include_a5_total else None

        for b_idx, (lo, hi) in enumerate(bins):
            rows = _sample_bin_rows(lo, hi, max_rows_per_bin)
            bin_sampled_rows.append(rows)
            if rows.size == 0:
                continue
            bin_row_counts[b_idx] = int(rows.size)
            bin_log_i_sum[b_idx] = float(np.sum(np.log(rows.astype(np.float64))))

            acc_h = torch.zeros((B, H, K), dtype=torch.float64)
            acc_sp = torch.zeros((B, H), dtype=torch.float64)
            acc_gp = torch.zeros((B, H), dtype=torch.float64)
            acc_ns = torch.zeros((B, H, K), dtype=torch.float64) if include_a4_no_self else None
            acc_tot = torch.zeros((B, H, K), dtype=torch.float64) if include_a5_total else None

            for i_val in rows:
                i = int(i_val)
                z_c = z[:, :, i, 1 : i + 1]  # (B, H, i)
                scaled = z_c.unsqueeze(-2) * c_t.view(1, 1, K, 1)  # (B, H, K, i)
                log_p = F.log_softmax(scaled, dim=-1)
                p = log_p.exp()
                prod = torch.where(p > 0.0, p * log_p, torch.zeros_like(p))
                h_c = -prod.sum(dim=-1).to(torch.float64) / math.log(i)
                acc_h += h_c

                z_c64 = z_c.to(torch.float64)
                acc_sp += z_c64.std(dim=-1, unbiased=False)
                acc_gp += z_c64.max(dim=-1).values - _exact_median_last_dim(z_c64)

                if include_a4_no_self and acc_ns is not None and i > 2:
                    z_ns = z[:, :, i, 1:i]  # exclude self key j == i
                    sc_ns = z_ns.unsqueeze(-2) * c_t.view(1, 1, K, 1)
                    lp_ns = F.log_softmax(sc_ns, dim=-1)
                    p_ns = lp_ns.exp()
                    pr_ns = torch.where(p_ns > 0.0, p_ns * lp_ns, torch.zeros_like(p_ns))
                    acc_ns += -pr_ns.sum(dim=-1).to(torch.float64) / math.log(i - 1)

                if include_a5_total and acc_tot is not None:
                    z_all = z[:, :, i, : i + 1]  # include position 0
                    sc_all = z_all.unsqueeze(-2) * c_t.view(1, 1, K, 1)
                    lp_all = F.log_softmax(sc_all, dim=-1)
                    p_all = lp_all.exp()
                    pr_all = torch.where(p_all > 0.0, p_all * lp_all, torch.zeros_like(p_all))
                    acc_tot += -pr_all.sum(dim=-1).to(torch.float64) / math.log(i + 1)

            bin_h_sum[:, :, b_idx, :] = acc_h.numpy()
            bin_spread_sum[:, :, b_idx] = acc_sp.numpy()
            bin_gap_sum[:, :, b_idx] = acc_gp.numpy()
            if include_a4_no_self and bin_h_no_self_sum is not None and acc_ns is not None:
                bin_h_no_self_sum[:, :, b_idx, :] = acc_ns.numpy()
            if include_a5_total and bin_h_total_sum is not None and acc_tot is not None:
                bin_h_total_sum[:, :, b_idx, :] = acc_tot.numpy()

        result["c_curve"] = {
            "bins": bins,
            "c_grid": c_grid.copy(),
            "bin_h_sum": bin_h_sum,  # (B, H, n_bins, K)
            "bin_spread_sum": bin_spread_sum,  # (B, H, n_bins)
            "bin_gap_sum": bin_gap_sum,  # (B, H, n_bins)
            "bin_row_counts": bin_row_counts,  # (n_bins,) per doc
            "bin_log_i_sum": bin_log_i_sum,  # (n_bins,) per doc
            "bin_sampled_rows": bin_sampled_rows,
            "bin_h_no_self_sum": bin_h_no_self_sum,
            "bin_h_total_sum": bin_h_total_sum,
        }

    return result


def fixed_gap_entropy(
    i: int | np.ndarray,
    gap: float,
    c: float | np.ndarray,
) -> np.ndarray:
    """Closed-form normalized content entropy for 1 key at logit gap and i-1 keys at 0."""
    i_arr = np.asarray(i, dtype=np.float64)
    c_arr = np.asarray(c, dtype=np.float64)
    cg = c_arr * float(gap)
    log_im1 = np.log(np.maximum(i_arr - 1.0, 1.0))
    log_Z = np.logaddexp(cg, log_im1)
    log_p = cg - log_Z
    log_q = -log_Z  # probability of each of the (i - 1) background keys is exp(log_q)
    p = np.exp(log_p)
    bg_mass = (i_arr - 1.0) * np.exp(log_q)
    # Safe 0 * log(0) = 0
    term1 = np.where(p > 0.0, p * log_p, 0.0)
    term2 = np.where(bg_mass > 0.0, bg_mass * log_q, 0.0)
    ent = -(term1 + term2)
    return ent / np.log(np.maximum(i_arr, 2.0))


def exact_fixed_gap_c_half(
    i: int,
    gap: float,
    level: float = 0.5,
) -> float:
    """Exact closed-form scalar root-find for c_half of a fixed-gap head at position i."""
    if i < 2:
        raise ValueError(f"Position i must be >= 2, got {i}")
    if gap <= 0.0:
        raise ValueError(f"gap must be > 0, got {gap}")
    if not (0.0 < level < 1.0):
        raise ValueError(f"level must be in (0, 1), got {level}")

    def f(c_val: float) -> float:
        return float(fixed_gap_entropy(i, gap, c_val)) - level

    lo = 1e-10
    hi = 1.0
    while f(hi) > 0.0 and hi < 1e8:
        hi *= 2.0
    if f(lo) < 0.0 or f(hi) > 0.0:
        raise RuntimeError(f"Failed to bracket root for i={i}, gap={gap}, level={level}")
    return float(scipy_optimize.brentq(f, lo, hi, xtol=1e-12, rtol=1e-12))


def interpolate_c_half(
    h_curve: np.ndarray,
    c_grid: np.ndarray = C_GRID_25,
    level: float = 0.5,
) -> tuple[Optional[float], str]:
    """Interpolate c_half in ln(c) where h_curve crosses ``level``; never imputes censored values.

    Returns ``(c_half, flag)`` where ``flag`` is one of ``"ok"``, ``"censored_low"``,
    or ``"censored_high"``.
    """
    h = np.asarray(h_curve, dtype=np.float64)
    cg = np.asarray(c_grid, dtype=np.float64)
    if h.ndim != 1 or h.size != cg.size:
        raise ValueError(f"h_curve shape {h.shape} must match c_grid shape {cg.shape}")
    if not np.all(np.isfinite(h)):
        return None, "censored_high"

    # h(c) decreases as c increases:
    # if even at smallest c (h[0]) entropy is already below level -> censored_low (c_half < c_min)
    if h[0] < level:
        return None, "censored_low"
    # if even at largest c (h[-1]) entropy is still above level -> censored_high (c_half > c_max)
    if h[-1] > level:
        return None, "censored_high"

    ln_c = np.log(cg)
    # Find crossing from >= level to <= level
    for k in range(len(h) - 1):
        if h[k] >= level >= h[k + 1]:
            dh = h[k] - h[k + 1]
            if dh <= 1e-15:
                frac = 0.5
            else:
                frac = (h[k] - level) / dh
            ln_c_half = float(ln_c[k] + frac * (ln_c[k + 1] - ln_c[k]))
            return float(math.exp(ln_c_half)), "ok"

    # Fallback if exact endpoint match
    idx = int(np.argmin(np.abs(h - level)))
    return float(cg[idx]), "ok"


def fit_c_half_and_gamma(
    h_curve_by_bin: np.ndarray,
    bin_geom_mean_i: Sequence[float] | np.ndarray,
    bin_row_counts: Sequence[int] | np.ndarray,
    c_grid: np.ndarray = C_GRID_25,
    level: float = 0.5,
    min_rows: int = 1000,
) -> dict[str, Any]:
    """Compute c_half per bin and OLS gamma of ln(c_half) vs ln(ln(i_b)) for one head.

    Drops bins with fewer than ``min_rows`` rows. Requires at least 3 uncensored
    retained bins to fit gamma (returns ``defined=False, reason="fewer_than_3_points"``
    otherwise — e.g. A1 left-truncation at pilot/smoke tiers).
    """
    h_bins = np.asarray(h_curve_by_bin, dtype=np.float64)
    geom_i = np.asarray(bin_geom_mean_i, dtype=np.float64)
    counts = np.asarray(bin_row_counts, dtype=np.int64)
    n_bins = h_bins.shape[0]

    c_half_list: list[Optional[float]] = []
    ln_c_half_list: list[Optional[float]] = []
    flags: list[str] = []
    retained_mask = counts >= min_rows

    xs: list[float] = []
    ys: list[float] = []
    retained_indices: list[int] = []
    uncensored_retained_indices: list[int] = []

    for b in range(n_bins):
        if not retained_mask[b] or counts[b] <= 0 or geom_i[b] <= 1.0:
            c_half_list.append(None)
            ln_c_half_list.append(None)
            flags.append("dropped_min_rows")
            continue
        retained_indices.append(b)
        c_val, flg = interpolate_c_half(h_bins[b], c_grid=c_grid, level=level)
        c_half_list.append(c_val)
        ln_val = float(math.log(c_val)) if (c_val is not None and c_val > 0.0) else None
        ln_c_half_list.append(ln_val)
        flags.append(flg)
        if flg == "ok" and ln_val is not None and geom_i[b] > 1.0:
            xs.append(math.log(math.log(float(geom_i[b]))))
            ys.append(ln_val)
            uncensored_retained_indices.append(b)

    n_retained = len(retained_indices)
    n_uncensored = len(uncensored_retained_indices)
    n_cens_low = sum(1 for b in retained_indices if flags[b] == "censored_low")
    n_cens_high = sum(1 for b in retained_indices if flags[b] == "censored_high")

    if n_uncensored < 3:
        return {
            "gamma": None,
            "intercept": None,
            "r2": None,
            "defined": False,
            "reason": "fewer_than_3_points" if n_retained < 3 else "too_many_censored_bins",
            "level": float(level),
            "n_bins_total": int(n_bins),
            "n_bins_retained": int(n_retained),
            "n_bins_uncensored": int(n_uncensored),
            "n_censored_low": int(n_cens_low),
            "n_censored_high": int(n_cens_high),
            "c_half_per_bin": c_half_list,
            "ln_c_half_per_bin": ln_c_half_list,
            "flags_per_bin": flags,
            "retained_indices": retained_indices,
            "bin_geom_mean_i": [float(v) for v in geom_i],
        }

    x_arr = np.asarray(xs, dtype=np.float64)
    y_arr = np.asarray(ys, dtype=np.float64)
    xc = x_arr - x_arr.mean()
    sxx = float(np.dot(xc, xc))
    if sxx <= 1e-15:
        gamma = None
        intercept = None
        r2 = None
        defined = False
        reason = "degenerate_x"
    else:
        yc = y_arr - y_arr.mean()
        gamma = float(np.dot(xc, yc) / sxx)
        intercept = float(y_arr.mean() - gamma * x_arr.mean())
        y_hat = intercept + gamma * x_arr
        ss_res = float(np.sum((y_arr - y_hat) ** 2))
        ss_tot = float(np.sum(yc * yc))
        r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-15 else 1.0
        defined = True
        reason = "ok"

    return {
        "gamma": gamma,
        "intercept": intercept,
        "r2": r2,
        "defined": defined,
        "reason": reason,
        "level": float(level),
        "n_bins_total": int(n_bins),
        "n_bins_retained": int(n_retained),
        "n_bins_uncensored": int(n_uncensored),
        "n_censored_low": int(n_cens_low),
        "n_censored_high": int(n_cens_high),
        "c_half_per_bin": c_half_list,
        "ln_c_half_per_bin": ln_c_half_list,
        "flags_per_bin": flags,
        "retained_indices": retained_indices,
        "bin_geom_mean_i": [float(v) for v in geom_i],
    }


def compute_finite_size_gamma_refs(
    bin_sampled_positions: Sequence[Sequence[int] | np.ndarray],
    c_grid: np.ndarray = C_GRID_25,
    level: float = 0.5,
    gaussian_sigma: float = 2.0,
    fixed_gap: float = 3.0,
    n_samples: int = 512,
    n_seeds: int = 20,
    base_seed: int = 42,
) -> dict[str, Any]:
    """Compute per-run finite-size gamma references via identical bin-averaging & interpolation.

    Follows aligned v6 scope (Owner Call #2):
    - Fixed-gap reference: evaluates closed-form entropy at each sampled row's actual ``i``
      on ``c_grid``, averages within each bin, and fits gamma via ``fit_c_half_and_gamma``.
    - Gaussian reference: draws ``n_samples`` (>= 512) Monte Carlo rows per bin across
      ``n_seeds`` (20) seeds using each bin's actual distribution of ``i``, evaluates ``h_i(c)``
      on ``c_grid``, averages within each bin, and fits gamma via ``fit_c_half_and_gamma``.
      Reports mean, SD, SE, min, max, and per-seed values.
    """
    bins_pos = [np.asarray(p, dtype=np.int64) for p in bin_sampled_positions if len(p) > 0]
    n_bins = len(bins_pos)
    if n_bins < 3:
        return {
            "defined": False,
            "reason": "fewer_than_3_points",
            "n_bins": n_bins,
            "fixed_gap_gamma": None,
            "gaussian_gamma_mean": None,
            "gaussian_gamma_sd": None,
            "gaussian_gamma_se": None,
            "gaussian_gamma_min": None,
            "gaussian_gamma_max": None,
            "gaussian_gamma_per_seed": [],
        }

    cg = np.asarray(c_grid, dtype=np.float64)
    K = cg.size
    geom_i = np.array([float(np.exp(np.mean(np.log(p.astype(np.float64))))) for p in bins_pos])
    fake_counts = np.full(n_bins, 10000, dtype=np.int64)

    # 1. Deterministic fixed-gap reference (evaluated at each sampled row's actual i)
    fg_h_bins = np.zeros((n_bins, K), dtype=np.float64)
    for b, i_arr in enumerate(bins_pos):
        h_rows = fixed_gap_entropy(i_arr[:, None], fixed_gap, cg[None, :])  # (len(i_arr), K)
        fg_h_bins[b] = h_rows.mean(axis=0)
    fg_fit = fit_c_half_and_gamma(fg_h_bins, geom_i, fake_counts, c_grid=cg, level=level, min_rows=1)

    # 2. n_seeds Monte Carlo i.i.d. Gaussian reference (drawn from each bin's actual i distribution)
    gauss_gammas: list[float] = []
    c_t = torch.as_tensor(cg, dtype=torch.float32)

    for s_idx in range(n_seeds):
        rng = np.random.default_rng(base_seed + 1009 * s_idx)
        g_h_bins = np.zeros((n_bins, K), dtype=np.float64)
        g_geom_i = np.zeros(n_bins, dtype=np.float64)
        for b, i_arr in enumerate(bins_pos):
            sampled_i = rng.choice(i_arr, size=n_samples, replace=True)
            g_geom_i[b] = float(np.exp(np.mean(np.log(sampled_i.astype(np.float64)))))
            # Group by unique i values for fast vectorized computation without masking overhead
            uniq_i, inv_counts = np.unique(sampled_i, return_counts=True)
            h_acc = np.zeros(K, dtype=np.float64)
            for ui, cnt in zip(uniq_i, inv_counts):
                ui_int = int(ui)
                cnt_int = int(cnt)
                z_np = rng.normal(0.0, gaussian_sigma, size=(cnt_int, ui_int)).astype(np.float32)
                z_t = torch.from_numpy(z_np)  # (cnt, ui)
                scaled = z_t.unsqueeze(1) * c_t.view(1, K, 1)  # (cnt, K, ui)
                lp = F.log_softmax(scaled, dim=-1)
                p = lp.exp()
                prod = torch.where(p > 0.0, p * lp, torch.zeros_like(p))
                h_vals = -prod.sum(dim=-1).to(torch.float64) / math.log(ui_int)
                h_acc += h_vals.sum(dim=0).numpy()
            g_h_bins[b] = h_acc / float(n_samples)
        g_fit = fit_c_half_and_gamma(g_h_bins, g_geom_i, fake_counts, c_grid=cg, level=level, min_rows=1)
        if g_fit["defined"] and g_fit["gamma"] is not None:
            gauss_gammas.append(float(g_fit["gamma"]))

    g_arr = np.asarray(gauss_gammas, dtype=np.float64)
    g_sd = float(g_arr.std(ddof=1)) if g_arr.size > 1 else (0.0 if g_arr.size == 1 else None)
    g_se = float(g_sd / math.sqrt(g_arr.size)) if (g_sd is not None and g_arr.size > 0) else None
    return {
        "defined": bool(fg_fit["defined"] and g_arr.size > 0),
        "reason": "ok" if (fg_fit["defined"] and g_arr.size > 0) else "fit_failed",
        "n_bins": int(n_bins),
        "bin_geom_mean_i": [float(v) for v in geom_i],
        "level": float(level),
        "n_samples_per_bin": int(n_samples),
        "n_seeds": int(n_seeds),
        "fixed_gap_gamma": fg_fit["gamma"],
        "fixed_gap_c_half_per_bin": fg_fit["c_half_per_bin"],
        "gaussian_gamma_mean": float(g_arr.mean()) if g_arr.size > 0 else None,
        "gaussian_gamma_sd": g_sd,
        "gaussian_gamma_se": g_se,
        "gaussian_gamma_min": float(g_arr.min()) if g_arr.size > 0 else None,
        "gaussian_gamma_max": float(g_arr.max()) if g_arr.size > 0 else None,
        "gaussian_gamma_per_seed": [float(v) for v in gauss_gammas],
    }


def compute_ov_value_ratio(
    value_states: Tensor,
    w_o_grams: Tensor,
) -> tuple[Tensor, Tensor]:
    """Compute exact per-head OV output value ratio rho_V = ||o_0|| / median_{j>=1} ||o_j||.

    Uses precomputed per-head Gram matrices ``G^(h) = (W_O^(h))^T W_O^(h)`` of shape
    ``(H, d_h, d_h)`` so ``||o_j^(h)||_2 = sqrt(v_j^(h)^T G^(h) v_j^(h))`` exactly in float64
    without materializing ``(B, H, T, d_model)``.

    Returns:
        ``(rho_v, median_content_ov_norm)`` each of shape ``(B, H)`` on CPU float64.
    """
    v = value_states.detach().to(device="cpu", dtype=torch.float64)  # (B, H, T, d_h)
    g = w_o_grams.detach().to(device="cpu", dtype=torch.float64)  # (H, d_h, d_h)
    if v.ndim != 4 or g.ndim != 3 or v.shape[1] != g.shape[0] or v.shape[3] != g.shape[1]:
        raise ValueError(f"Shape mismatch: value_states {tuple(v.shape)}, w_o_grams {tuple(g.shape)}")

    # ||W_O^(h) v||^2 = v^T G^(h) v
    gv = torch.einsum("bhtd,hde->bhte", v, g)
    norm_sq = (gv * v).sum(dim=-1).clamp(min=0.0)
    ov_norms = torch.sqrt(norm_sq)  # (B, H, T)

    o0_norm = ov_norms[:, :, 0]  # (B, H)
    if ov_norms.shape[-1] <= 1:
        return torch.ones_like(o0_norm), o0_norm

    med_content = _exact_median_last_dim(ov_norms[:, :, 1:])  # (B, H)
    both_zero = (med_content <= EPS) & (o0_norm <= EPS)
    rho_v = torch.where(both_zero, torch.zeros_like(o0_norm), o0_norm / (med_content + EPS))
    return rho_v, med_content


def _unit_normalize_rows(x: Tensor) -> Tensor:
    norms = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    return torch.where(norms > EPS, x / norms.clamp(min=EPS), torch.zeros_like(x))


def _erank_and_top1_sv_ratio(x: Tensor) -> tuple[float, float]:
    """Compute effective rank and top-1 singular value energy ratio for 2D matrix (N, d)."""
    n, d = x.shape
    if n == 0 or d == 0 or not torch.isfinite(x).all():
        return 0.0, 0.0
    sv = torch.linalg.svdvals(x)  # descending, >= 0
    if not torch.isfinite(sv).all():
        return 0.0, 0.0
    s1 = sv.sum()
    if s1 <= EPS or sv[0] <= 0.0:
        return 0.0, 0.0
    p = sv / s1
    safe_log_p = torch.where(p > 0.0, torch.log(p.clamp(min=LOG_EPS)), torch.zeros_like(p))
    erank = torch.exp(-(p * safe_log_p).sum())
    q = sv / sv[0]
    top1_ratio = 1.0 / (q * q).sum()
    return _safe_float(erank), _safe_float(top1_ratio)


def compute_probe_clustering(
    probe_hidden: Tensor | np.ndarray,
    pos0_hidden: Tensor | np.ndarray,
    global_mean: Optional[Tensor | np.ndarray] = None,
    expected_rows: int = 128,
) -> dict[str, Any]:
    """Compute Neon Build Spec clustering metrics on the fixed 128-row probe window (F6, F7).

    Args:
        probe_hidden: Residual states of shape ``(B, M, d)`` where ``M == expected_rows`` (128).
            Position 0 MUST never be included in ``probe_hidden``.
        pos0_hidden: Position-0 residual states of shape ``(B, d)``.
        global_mean: Optional held-out global mean vector of shape ``(d,)`` estimated on the
            32 held-out documents for this (model, layer, condition). Never centers per sequence.
        expected_rows: Required probe row count (default 128, asserted per Fix F7).

    Returns:
        Dict with per-document arrays (length B) and batch means for ``erank_centered``,
        ``erank_uncentered``, ``centered_cosine``, ``raw_cosine``, ``cosine_to_first_token``,
        and ``first_token_norm_ratio``.
    """
    h = _normalize_hidden_3d(probe_hidden)
    B, M, d = h.shape
    if M != expected_rows:
        raise ValueError(f"F7 violation: expected exactly {expected_rows} probe rows, got {M}")

    h0 = _to_float64(pos0_hidden)
    if h0.ndim == 3 and h0.shape[1] == 1:
        h0 = h0.squeeze(1)
    if h0.shape != (B, d):
        raise ValueError(f"pos0_hidden must have shape {(B, d)}, got {tuple(h0.shape)}")

    gmean: Optional[Tensor] = None
    if global_mean is not None:
        gmean = _to_float64(global_mean)
        if gmean.shape != (d,):
            raise ValueError(f"global_mean must have shape {(d,)}, got {tuple(gmean.shape)}")

    triu_idx = torch.triu_indices(M, M, offset=1) if M > 1 else None

    erank_unc: list[float] = []
    erank_cen: list[float] = []
    raw_cos: list[float] = []
    cen_cos: list[float] = []
    cos_p0: list[float] = []
    norm_ratio_p0: list[float] = []

    for b in range(B):
        hb = h[b]  # (M, d)
        hb_unit = _unit_normalize_rows(hb)
        er_u, _ = _erank_and_top1_sv_ratio(hb_unit)
        erank_unc.append(er_u)

        if triu_idx is not None:
            gram_u = hb_unit @ hb_unit.T
            raw_cos.append(_safe_float(gram_u[triu_idx[0], triu_idx[1]].mean()))
        else:
            raw_cos.append(0.0)

        h0_b = h0[b]
        h0_norm = torch.linalg.vector_norm(h0_b)
        probe_norms = torch.linalg.vector_norm(hb, dim=-1)
        med_probe_norm = _exact_median_last_dim(probe_norms)
        if med_probe_norm <= EPS and h0_norm <= EPS:
            norm_ratio_p0.append(0.0)
        else:
            norm_ratio_p0.append(_safe_float(h0_norm / (med_probe_norm + EPS)))

        if h0_norm > EPS:
            h0_unit = h0_b / h0_norm
            cos_p0.append(_safe_float((hb_unit @ h0_unit).mean()))
        else:
            cos_p0.append(0.0)

        if gmean is not None:
            hb_c = hb - gmean.unsqueeze(0)
            hb_c_unit = _unit_normalize_rows(hb_c)
            er_c, _ = _erank_and_top1_sv_ratio(hb_c_unit)
            erank_cen.append(er_c)
            if triu_idx is not None:
                gram_c = hb_c_unit @ hb_c_unit.T
                cen_cos.append(_safe_float(gram_c[triu_idx[0], triu_idx[1]].mean()))
            else:
                cen_cos.append(0.0)

    out: dict[str, Any] = {
        "n_probe_rows": int(M),
        "erank_uncentered_per_doc": erank_unc,
        "erank_uncentered": float(sum(erank_unc) / B),
        "raw_cosine_per_doc": raw_cos,
        "raw_cosine": float(sum(raw_cos) / B),
        "cosine_to_first_token_per_doc": cos_p0,
        "cosine_to_first_token": float(sum(cos_p0) / B),
        "first_token_norm_ratio_per_doc": norm_ratio_p0,
        "first_token_norm_ratio": float(sum(norm_ratio_p0) / B),
    }
    if gmean is not None:
        out["erank_centered_per_doc"] = erank_cen
        out["erank_centered"] = float(sum(erank_cen) / B)
        out["centered_cosine_per_doc"] = cen_cos
        out["centered_cosine"] = float(sum(cen_cos) / B)
    else:
        out["erank_centered_per_doc"] = None
        out["erank_centered"] = None
        out["centered_cosine_per_doc"] = None
        out["centered_cosine"] = None
    return out


# ---------------------------------------------------------------------------
# Legacy-compatible helpers (with beta_eff_std REMOVED per Audit #3 & v2 §2.2)
# ---------------------------------------------------------------------------


def compute_attention_metrics(
    attn_weights: Tensor | np.ndarray,
    logits: Optional[Tensor | np.ndarray] = None,
    sink_threshold: float = 0.3,
) -> dict[str, float]:
    """Compute first-token sink, general/secondary sinks, entropy, IPR, and optional raw content logit stats.

    Per Audit #3 and Audit v2 §2.2:
    - ``beta_eff_std`` and ``beta_eff_max_logit`` have been completely removed.
    - When ``logits`` is provided, computes ``logit_spread_allrows`` and ``logit_gap_allrows``
      strictly over content keys ``j = 1..i`` for rows ``i >= 1`` (never masked positions or BOS),
      distinctly named from the spec's ``i >= 16`` ``logit_spread`` / ``logit_gap``.
    """
    a = _normalize_attn_4d(attn_weights)
    a = a.clamp(min=0.0)
    B, H, T, _ = a.shape

    sink1_per_head = a[:, :, :, 0].mean(dim=-1)  # (B, H)
    sink1_mean = sink1_per_head.mean()
    sink1_frac_heads = (sink1_per_head > sink_threshold).to(torch.float64).mean()

    tril_mask = torch.tril(torch.ones((T, T), dtype=torch.float64))
    col_sums = (a * tril_mask).sum(dim=-2)
    exposures = torch.arange(T, 0, -1, dtype=torch.float64)
    c = col_sums / exposures

    c_sum = c.sum(dim=-1, keepdim=True)
    c_tilde = c / (c_sum + EPS)

    general_sink_herfindahl = (c_tilde * c_tilde).sum(dim=-1).mean()
    k_top = min(3, T)
    top_vals = torch.topk(c_tilde, k=k_top, dim=-1).values
    general_sink_top3_mass = top_vals.sum(dim=-1).mean()

    if T > 1:
        general_sink_top1_non_bos = c_tilde[:, :, 1:].max(dim=-1).values.mean()
    else:
        general_sink_top1_non_bos = torch.tensor(0.0, dtype=torch.float64)

    if T > 2:
        strict_tril = torch.tril(torch.ones((T, T), dtype=torch.float64), diagonal=-1)
        future_sums = (a * strict_tril).sum(dim=-2)[:, :, 1 : T - 1]
        future_exposures = torch.arange(T - 2, 0, -1, dtype=torch.float64)
        c_future = future_sums / future_exposures
        secondary_sink_max_non_bos = c_future.max(dim=-1).values.mean()
    else:
        secondary_sink_max_non_bos = torch.tensor(0.0, dtype=torch.float64)

    safe_log_a = torch.where(a > 0.0, torch.log(a.clamp(min=LOG_EPS)), torch.zeros_like(a))
    entropy_rows = -(a * safe_log_a).sum(dim=-1)
    attn_entropy_mean = entropy_rows.mean()
    attn_ipr_mean = (a * a).sum(dim=-1).mean()

    if T > 1:
        a_nb = a[:, :, 1:, 1:]
        row_sums_nb = a_nb.sum(dim=-1, keepdim=True)
        valid_rows = row_sums_nb > EPS
        a_nb_norm = torch.where(
            valid_rows, a_nb / row_sums_nb.clamp(min=EPS), torch.zeros_like(a_nb)
        )
        safe_log_nb = torch.where(
            a_nb_norm > 0.0,
            torch.log(a_nb_norm.clamp(min=LOG_EPS)),
            torch.zeros_like(a_nb_norm),
        )
        ent_nb = -(a_nb_norm * safe_log_nb).sum(dim=-1)
        ent_nb = torch.where(valid_rows.squeeze(-1), ent_nb, torch.zeros_like(ent_nb))
        attn_entropy_non_bos = ent_nb.mean()
    else:
        attn_entropy_non_bos = torch.tensor(0.0, dtype=torch.float64)

    result: dict[str, float] = {
        "sink1_mean": _safe_float(sink1_mean),
        "sink1_frac_heads": _safe_float(sink1_frac_heads),
        "general_sink_herfindahl": _safe_float(general_sink_herfindahl),
        "general_sink_top1_non_bos": _safe_float(general_sink_top1_non_bos),
        "general_sink_top3_mass": _safe_float(general_sink_top3_mass),
        "secondary_sink_max_non_bos": _safe_float(secondary_sink_max_non_bos),
        "attn_entropy_mean": _safe_float(attn_entropy_mean),
        "attn_entropy_non_bos": _safe_float(attn_entropy_non_bos),
        "attn_ipr_mean": _safe_float(attn_ipr_mean),
    }

    if logits is not None:
        l_t = _to_float64(logits)
        if l_t.shape != a.shape:
            raise ValueError(
                f"logits shape {tuple(l_t.shape)} does not match attn_weights shape {tuple(a.shape)}"
            )
        if T <= 1:
            result["logit_spread_allrows"] = 0.0
            result["logit_gap_allrows"] = 0.0
        else:
            spread_acc = torch.zeros((B, H), dtype=torch.float64)
            gap_acc = torch.zeros((B, H), dtype=torch.float64)
            n_valid_rows = 0
            for i in range(1, T):
                row_vals = l_t[:, :, i, 1 : i + 1]  # strictly unmasked content keys 1..i
                if not torch.isfinite(row_vals).all():
                    continue
                spread_acc += row_vals.std(dim=-1, unbiased=False)
                gap_acc += row_vals.max(dim=-1).values - _exact_median_last_dim(row_vals)
                n_valid_rows += 1
            denom = float(max(1, n_valid_rows))
            result["logit_spread_allrows"] = _safe_float((spread_acc / denom).mean())
            result["logit_gap_allrows"] = _safe_float((gap_acc / denom).mean())

    return result


def compute_value_transport_metrics(
    attn_weights: Tensor | np.ndarray,
    values: Tensor | np.ndarray,
    sink_idx: int = 0,
    sink_threshold: float = 0.3,
    nop_rho_threshold: float = 0.5,
) -> dict[str, float]:
    """Disambiguate NOP vs. Broadcast attention sinks via value norms and update ratios."""
    a = _normalize_attn_4d(attn_weights)
    a = a.clamp(min=0.0)
    B, H, T, _ = a.shape

    v = _to_float64(values)
    if v.ndim != 4 or v.shape[:3] != (B, H, T) or v.shape[3] < 1:
        raise ValueError(
            f"values must have shape (B, H, T, d_v) matching {(B, H, T, 'd_v')}, got {tuple(v.shape)}"
        )
    if not (0 <= sink_idx < T):
        raise ValueError(f"sink_idx={sink_idx} out of range for T={T}")

    v_norms = torch.linalg.vector_norm(v, dim=-1)
    v_sink_norm = v_norms[:, :, sink_idx]
    v_med_norm = torch.median(v_norms, dim=-1).values

    both_zero = (v_med_norm <= EPS) & (v_sink_norm <= EPS)
    rho_v = torch.where(
        both_zero,
        torch.zeros_like(v_sink_norm),
        v_sink_norm / (v_med_norm + EPS),
    )
    rho_v_sink = rho_v.mean()

    if T <= 1:
        sink_update_ratio = torch.tensor(0.0, dtype=torch.float64)
    else:
        sink_out = a[:, :, :, sink_idx : sink_idx + 1] * v[:, :, sink_idx : sink_idx + 1, :]
        a_other = a.clone()
        a_other[:, :, :, sink_idx] = 0.0
        other_out = torch.matmul(a_other, v)

        sink_out_norm = torch.linalg.vector_norm(sink_out, dim=-1)
        other_out_norm = torch.linalg.vector_norm(other_out, dim=-1)

        query_mask = torch.ones(T, dtype=torch.bool)
        query_mask[sink_idx] = False
        ratios = sink_out_norm[:, :, query_mask] / (
            other_out_norm[:, :, query_mask] + RATIO_EPS
        )
        sink_update_ratio = ratios.mean()

    sink_score = a[:, :, :, sink_idx].mean(dim=-1)
    is_sink = sink_score > sink_threshold
    frac_nop_heads = (is_sink & (rho_v < nop_rho_threshold)).to(torch.float64).mean()
    frac_broadcast_heads = (is_sink & (rho_v >= nop_rho_threshold)).to(torch.float64).mean()

    return {
        "rho_v_sink": _safe_float(rho_v_sink),
        "sink_update_ratio": _safe_float(sink_update_ratio),
        "frac_nop_heads": _safe_float(frac_nop_heads),
        "frac_broadcast_heads": _safe_float(frac_broadcast_heads),
    }


def _channel_kurtosis(x: Tensor) -> float:
    """Compute mean across-channel Pearson kurtosis over tokens in a 2D matrix (N, d)."""
    n, d = x.shape
    if n == 0 or d < 2 or not torch.isfinite(x).all():
        return 0.0
    centered = x - x.mean(dim=-1, keepdim=True)
    max_abs = centered.abs().max(dim=-1, keepdim=True).values
    valid_scale = max_abs.squeeze(-1) > EPS
    c_scaled = torch.where(
        max_abs > EPS,
        centered / max_abs.clamp(min=EPS),
        torch.zeros_like(centered),
    )
    var_s = (c_scaled * c_scaled).mean(dim=-1)
    m4_s = (c_scaled * c_scaled).pow(2).mean(dim=-1)
    valid = valid_scale & (var_s > EPS)
    kurt = torch.where(valid, m4_s / (var_s.clamp(min=EPS) ** 2), torch.zeros_like(var_s))
    return _safe_float(kurt.mean())


def compute_residual_geometry(
    hidden_states: Tensor | np.ndarray,
    bos_idx: int = 0,
) -> dict[str, float]:
    """Compute decoupled residual-stream clustering, rank, norm, and outlier metrics."""
    h = _normalize_hidden_3d(hidden_states)
    B, T, _ = h.shape
    if not (0 <= bos_idx < T):
        raise ValueError(f"bos_idx={bos_idx} out of range for T={T}")

    non_bos_mask = torch.ones(T, dtype=torch.bool)
    non_bos_mask[bos_idx] = False

    erank_all_list: list[float] = []
    erank_nb_list: list[float] = []
    top1_all_list: list[float] = []
    top1_nb_list: list[float] = []
    cos_nb_list: list[float] = []
    cos_bos_list: list[float] = []
    bos_ratio_list: list[float] = []
    kurt_all_list: list[float] = []
    kurt_nb_list: list[float] = []

    triu_idx = torch.triu_indices(T - 1, T - 1, offset=1) if T > 2 else None

    for b in range(B):
        hb = h[b]
        hb_nb = hb[non_bos_mask]

        er_all, t1_all = _erank_and_top1_sv_ratio(hb)
        erank_all_list.append(er_all)
        top1_all_list.append(t1_all)
        kurt_all_list.append(_channel_kurtosis(hb))

        if T > 1:
            er_nb, t1_nb = _erank_and_top1_sv_ratio(hb_nb)
            erank_nb_list.append(er_nb)
            top1_nb_list.append(t1_nb)
            kurt_nb_list.append(_channel_kurtosis(hb_nb))

            nb_norms = torch.linalg.vector_norm(hb_nb, dim=-1, keepdim=True)
            nb_unit = torch.where(
                nb_norms > EPS, hb_nb / nb_norms.clamp(min=EPS), torch.zeros_like(hb_nb)
            )

            if T > 2 and triu_idx is not None:
                gram = nb_unit @ nb_unit.T
                cos_nb_list.append(_safe_float(gram[triu_idx[0], triu_idx[1]].mean()))
            else:
                cos_nb_list.append(0.0)

            h_bos = hb[bos_idx]
            bos_norm = torch.linalg.vector_norm(h_bos)
            if bos_norm > EPS:
                bos_unit = h_bos / bos_norm
                cos_bos_list.append(_safe_float((nb_unit @ bos_unit).mean()))
            else:
                cos_bos_list.append(0.0)

            med_nb_norm = torch.median(nb_norms.squeeze(-1))
            if med_nb_norm <= EPS and bos_norm <= EPS:
                bos_ratio_list.append(0.0)
            else:
                bos_ratio_list.append(_safe_float(bos_norm / (med_nb_norm + EPS)))
        else:
            erank_nb_list.append(0.0)
            top1_nb_list.append(0.0)
            kurt_nb_list.append(0.0)
            cos_nb_list.append(0.0)
            cos_bos_list.append(0.0)
            bos_norm = torch.linalg.vector_norm(hb[bos_idx])
            bos_ratio_list.append(1.0 if bos_norm > EPS else 0.0)

    return {
        "erank_all": _safe_float(sum(erank_all_list) / B),
        "erank_non_bos": _safe_float(sum(erank_nb_list) / B),
        "cosine_non_bos_mean": _safe_float(sum(cos_nb_list) / B),
        "cosine_to_bos_mean": _safe_float(sum(cos_bos_list) / B),
        "bos_norm_ratio": _safe_float(sum(bos_ratio_list) / B),
        "channel_kurtosis_all": _safe_float(sum(kurt_all_list) / B),
        "channel_kurtosis_non_bos": _safe_float(sum(kurt_nb_list) / B),
        "anisotropy_top1_sv_ratio_all": _safe_float(sum(top1_all_list) / B),
        "anisotropy_top1_sv_ratio_non_bos": _safe_float(sum(top1_nb_list) / B),
    }


def _compute_w_ov_spectral_props(w_ov: Tensor | np.ndarray) -> tuple[float, float, Tensor]:
    """Compute (v_lambda_max_real, v_spectral_gap, unit_xi_max) for (d, d) matrix W_OV."""
    w = _to_float64(w_ov)
    if w.ndim != 2 or w.shape[0] != w.shape[1] or w.shape[0] < 1:
        raise ValueError(f"w_ov must be square 2D (d, d) with d >= 1, got {tuple(w.shape)}")
    d = w.shape[0]
    if not torch.isfinite(w).all():
        return 0.0, 0.0, torch.zeros(d, dtype=torch.float64)

    w_scale = float(w.abs().max().item())
    if w_scale == 0.0 or torch.allclose(w, w.T, atol=1e-7 * w_scale, rtol=1e-6):
        eigvals, eigvecs = torch.linalg.eigh(w)
        real_parts = eigvals.flip(0)
        xi_max = eigvecs[:, -1]
    else:
        eigvals, eigvecs = torch.linalg.eig(w)
        order = torch.argsort(eigvals.real, descending=True)
        real_parts = eigvals.real[order]
        xi_max = eigvecs[:, order[0]]

    lam_max_real = _safe_float(real_parts[0])
    spectral_gap = _safe_float(real_parts[0] - real_parts[1]) if d >= 2 else 0.0

    xi_norm = torch.linalg.vector_norm(xi_max)
    if xi_norm > EPS:
        xi_unit = xi_max / xi_norm
    else:
        xi_unit = torch.zeros_like(xi_max)
    return lam_max_real, spectral_gap, xi_unit


def _alignment_with_eigenvector(
    hidden_states: Tensor | np.ndarray,
    xi_unit: Tensor,
    bos_idx: int = 0,
) -> float:
    """Compute mean |cos(h_j, xi_unit)| over j != bos_idx."""
    h = _normalize_hidden_3d(hidden_states)
    _, T, d = h.shape
    if xi_unit.shape != (d,):
        raise ValueError(f"xi_unit shape {tuple(xi_unit.shape)} does not match d={d}")
    if not (0 <= bos_idx < T):
        raise ValueError(f"bos_idx={bos_idx} out of range for T={T}")
    if T <= 1 or torch.linalg.vector_norm(xi_unit) <= EPS:
        return 0.0

    non_bos_mask = torch.ones(T, dtype=torch.bool)
    non_bos_mask[bos_idx] = False
    h_nb = h[:, non_bos_mask, :]

    norms = torch.linalg.vector_norm(h_nb, dim=-1)
    dots = torch.abs(torch.matmul(h_nb.to(xi_unit.dtype), xi_unit))
    align = torch.where(
        norms > EPS,
        (dots / norms.clamp(min=EPS)).clamp(0.0, 1.0),
        torch.zeros_like(dots),
    )
    return _safe_float(align.mean())


def compute_value_spectral_alignment(
    hidden_states: Tensor | np.ndarray,
    w_ov: Tensor | np.ndarray,
    bos_idx: int = 0,
) -> dict[str, float]:
    """Compute spectral properties of W_OV = W_O W_V and alignment of non-BOS tokens with xi_max."""
    h = _normalize_hidden_3d(hidden_states)
    d = h.shape[-1]
    w = _to_float64(w_ov)
    if w.ndim != 2 or w.shape != (d, d):
        raise ValueError(
            f"w_ov must have shape ({d}, {d}) matching hidden_states dim, got {tuple(w.shape)}"
        )

    lam_max_real, spectral_gap, xi_unit = _compute_w_ov_spectral_props(w)
    alignment = _alignment_with_eigenvector(h, xi_unit, bos_idx=bos_idx)
    return {
        "v_lambda_max_real": lam_max_real,
        "v_spectral_gap": spectral_gap,
        "non_bos_eigenvector_alignment": alignment,
    }
