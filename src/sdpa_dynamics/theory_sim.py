"""Causal and bidirectional SDPA interacting-particle dynamical-system simulator (regression tests & E1).

Implements:
- Legacy continuous/discrete ODE simulator (``SimConfig``, ``run_sdpa_dynamics``) used for
  regression tests (Fix F10: never labeled "verifications of theory").
- Neon Build Spec E1 discrete-layer causal sphere model (``DiscreteSphereConfig``,
  ``run_discrete_sphere_sim``, ``measure_discrete_sphere_gamma``) in strict ``float64``
  with three initial conditions (``uniform``, ``clusters_8``, ``planted``), attraction vs.
  no-op first-token variants + post-beta key bias, adaptive c-grid extension to prevent
  censoring, and shared ``compute_head_streaming_stats`` / ``fit_c_half_and_gamma`` metrics.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Optional

import numpy as np
import torch
from torch import Tensor

from sdpa_dynamics.metrics import (
    C_GRID_25,
    _erank_and_top1_sv_ratio,
    _safe_float,
    _unit_normalize_rows,
    compute_attention_metrics,
    compute_head_streaming_stats,
    compute_residual_geometry,
    fit_c_half_and_gamma,
    make_log_position_bins,
)

VALID_VALUE_MODES: tuple[str, ...] = (
    "identity",
    "symmetric_pos",
    "symmetric_neg",
    "random_ortho",
    "random_gauss",
)
VALID_NORM_MODES: tuple[str, ...] = ("sphere", "pre_ln", "post_ln", "none")
VALID_INIT_MODES: tuple[str, ...] = ("uniform", "clusters_8", "planted")
VALID_FIRST_TOKEN_VALUE_MODES: tuple[str, ...] = ("position", "zero")

_NORM_EPS: float = 1e-12
_TANGENT_ZERO_TOL: float = 1e-14


@dataclass
class SimConfig:
    """Configuration for the legacy SDPA dynamical-system regression simulator."""

    n_tokens: int = 32
    dim: int = 16
    steps: int = 80
    dt: float = 0.25
    beta: float = 1.0
    causal: bool = True
    value_mode: str = "identity"
    norm_mode: str = "sphere"
    nop_sink_zero_v0: bool = False
    seed: int = 42

    def __post_init__(self) -> None:
        if self.value_mode not in VALID_VALUE_MODES:
            raise ValueError(
                f"Invalid value_mode='{self.value_mode}'. Expected one of {VALID_VALUE_MODES}."
            )
        if self.norm_mode not in VALID_NORM_MODES:
            raise ValueError(
                f"Invalid norm_mode='{self.norm_mode}'. Expected one of {VALID_NORM_MODES}."
            )
        if self.n_tokens < 1:
            raise ValueError(f"n_tokens must be >= 1, got {self.n_tokens}")
        if self.dim < 1:
            raise ValueError(f"dim must be >= 1, got {self.dim}")
        if self.steps < 0:
            raise ValueError(f"steps must be >= 0, got {self.steps}")
        if not math.isfinite(self.dt) or self.dt <= 0.0:
            raise ValueError(f"dt must be finite and > 0, got {self.dt}")
        if not math.isfinite(self.beta):
            raise ValueError(f"beta must be finite, got {self.beta}")


@dataclass
class DiscreteSphereConfig:
    """Configuration for Neon Build Spec E1 discrete-layer causal sphere model (float64)."""

    n_tokens: int = 256
    dim: int = 64
    n_layers: int = 12
    eta: float = 1.0
    beta: float = 8.0
    init_mode: str = "uniform"  # "uniform", "clusters_8", "planted"
    planted_cosine: float = 0.8
    cluster_noise: float = 0.1
    first_token_value_mode: str = "position"  # "position" (attraction) or "zero" (no-op)
    first_token_key_bias: float = 0.0  # added to col 0 logit AFTER beta scaling
    seed: int = 42

    def __post_init__(self) -> None:
        if self.init_mode not in VALID_INIT_MODES:
            raise ValueError(f"init_mode must be in {VALID_INIT_MODES}, got '{self.init_mode}'")
        if self.first_token_value_mode not in VALID_FIRST_TOKEN_VALUE_MODES:
            raise ValueError(
                f"first_token_value_mode must be in {VALID_FIRST_TOKEN_VALUE_MODES}, "
                f"got '{self.first_token_value_mode}'"
            )
        if self.n_tokens < 4:
            raise ValueError(f"n_tokens must be >= 4, got {self.n_tokens}")
        if self.dim < 2:
            raise ValueError(f"dim must be >= 2, got {self.dim}")
        if self.n_layers < 1:
            raise ValueError(f"n_layers must be >= 1, got {self.n_layers}")
        if not math.isfinite(self.eta) or self.eta <= 0.0:
            raise ValueError(f"eta must be finite and > 0, got {self.eta}")
        if not math.isfinite(self.beta) or self.beta <= 0.0:
            raise ValueError(f"beta must be finite and > 0, got {self.beta}")


def _normalize_rows(x: Tensor) -> Tensor:
    """Row-normalize tensor onto unit sphere S^{d-1} safely."""
    norms = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    return x / norms.clamp(min=_NORM_EPS)


def _tangent_project(x: Tensor, y: Tensor) -> Tensor:
    """Project row vectors y onto tangent space T_x S^{d-1}, zeroing machine-epsilon drift."""
    proj = y - (x * y).sum(dim=-1, keepdim=True) * x
    norms = torch.linalg.vector_norm(proj, dim=-1, keepdim=True)
    return torch.where(norms < _TANGENT_ZERO_TOL, torch.zeros_like(proj), proj)


def _retract_step(x: Tensor, tangent_vel: Tensor, step_size: float) -> Tensor:
    """Advance x along tangent_vel and retract to S^{d-1}, preserving exact fixed points."""
    moved = _normalize_rows(x + step_size * tangent_vel)
    vel_norms = torch.linalg.vector_norm(tangent_vel, dim=-1, keepdim=True)
    return torch.where(vel_norms < _TANGENT_ZERO_TOL, x, moved)


def _build_value_matrix(dim: int, value_mode: str, gen: torch.Generator) -> Tensor:
    """Construct deterministic (dim, dim) float64 value matrix V."""
    if value_mode == "identity":
        return torch.eye(dim, dtype=torch.float64)
    if value_mode in ("symmetric_pos", "symmetric_neg"):
        g = torch.randn((dim, dim), generator=gen, dtype=torch.float64) / math.sqrt(dim)
        a = g.T @ g + 0.1 * torch.eye(dim, dtype=torch.float64)
        lam_max = torch.linalg.eigvalsh(a)[-1]
        v = a / lam_max
        return v if value_mode == "symmetric_pos" else -v
    if value_mode == "random_ortho":
        g = torch.randn((dim, dim), generator=gen, dtype=torch.float64)
        q, r = torch.linalg.qr(g)
        signs = torch.sign(torch.diag(r))
        signs = torch.where(signs == 0.0, torch.ones_like(signs), signs)
        return q * signs.unsqueeze(0)
    if value_mode == "random_gauss":
        return torch.randn((dim, dim), generator=gen, dtype=torch.float64) / math.sqrt(dim)
    raise ValueError(f"Unsupported value_mode: {value_mode}")


def _attention_weights_and_drift(
    u: Tensor,
    v_mat: Tensor,
    beta: float,
    causal_mask: Tensor | None,
    nop_sink_zero_v0: bool,
) -> tuple[Tensor, Tensor]:
    """Compute attention matrix A and attention output F = A W for state u."""
    logits = beta * (u @ u.T)
    if causal_mask is not None:
        logits = logits.masked_fill(causal_mask, float("-inf"))
    attn = torch.softmax(logits, dim=-1)
    vals = u @ v_mat.T
    if nop_sink_zero_v0:
        vals = vals.clone()
        vals[0, :] = 0.0
    drift = attn @ vals
    return attn, drift


def run_sdpa_dynamics(cfg: SimConfig) -> dict[str, Any]:
    """Run the SDPA dynamical-system regression simulation and record trajectory metrics."""
    gen = torch.Generator(device="cpu").manual_seed(cfg.seed)
    z0 = torch.randn((cfg.n_tokens, cfg.dim), generator=gen, dtype=torch.float64)
    x = _normalize_rows(z0)
    x0_init = x[0].clone()

    v_mat = _build_value_matrix(cfg.dim, cfg.value_mode, gen)
    causal_mask = (
        torch.triu(torch.ones((cfg.n_tokens, cfg.n_tokens), dtype=torch.bool), diagonal=1)
        if cfg.causal
        else None
    )

    trajectory: list[dict[str, float]] = []

    for step in range(cfg.steps + 1):
        u_cur = _normalize_rows(x) if cfg.norm_mode == "pre_ln" else x
        attn, drift = _attention_weights_and_drift(
            u_cur, v_mat, cfg.beta, causal_mask, cfg.nop_sink_zero_v0
        )

        attn_m = compute_attention_metrics(attn.unsqueeze(0).unsqueeze(0))
        geom = compute_residual_geometry(x.unsqueeze(0), bos_idx=0)
        token0_drift = _safe_float(torch.linalg.vector_norm(x[0] - x0_init))

        trajectory.append(
            {
                "step": int(step),
                "t": _safe_float(step * cfg.dt),
                "cosine_non_bos_mean": geom["cosine_non_bos_mean"],
                "cosine_to_bos_mean": geom["cosine_to_bos_mean"],
                "erank_all": geom["erank_all"],
                "erank_non_bos": geom["erank_non_bos"],
                "attn_entropy_mean": attn_m["attn_entropy_mean"],
                "attn_entropy_non_bos": attn_m["attn_entropy_non_bos"],
                "attn_ipr_mean": attn_m["attn_ipr_mean"],
                "sink1_mean": attn_m["sink1_mean"],
                "token0_drift": token0_drift,
            }
        )

        if step == cfg.steps:
            break

        if cfg.norm_mode == "sphere":
            k1 = _tangent_project(x, drift)
            x_mid = _retract_step(x, k1, 0.5 * cfg.dt)
            _, drift_mid = _attention_weights_and_drift(
                x_mid, v_mat, cfg.beta, causal_mask, cfg.nop_sink_zero_v0
            )
            k2 = _tangent_project(x_mid, drift_mid)
            x = _retract_step(x, k2, cfg.dt)
        elif cfg.norm_mode == "pre_ln":
            x = x + cfg.dt * drift
        elif cfg.norm_mode == "post_ln":
            x_next = _normalize_rows(x + cfg.dt * drift)
            tan_norm = torch.linalg.vector_norm(_tangent_project(x, drift), dim=-1, keepdim=True)
            x = torch.where(tan_norm < _TANGENT_ZERO_TOL, x, x_next)
        elif cfg.norm_mode == "none":
            x = x + cfg.dt * drift

    return {
        "config": asdict(cfg),
        "trajectory": trajectory,
        "final": trajectory[-1],
    }


def _init_sphere_tokens(
    n_tokens: int,
    dim: int,
    init_mode: str,
    seed: int,
    planted_cosine: float = 0.8,
    cluster_noise: float = 0.1,
) -> tuple[Tensor, Optional[Tensor]]:
    """Initialize (n_tokens, dim) float64 unit vectors on S^{d-1} for E1.

    Returns ``(x, q_layer0)`` where ``q_layer0`` is ``None`` for ``uniform`` and
    ``clusters_8`` (standard Q=K=x sphere model) and holds per-query planted vectors
    for ``planted`` so every query i >= 2 has exactly one earlier content key j* in 1..i-1
    at cosine ``planted_cosine`` (0.8) against an i.i.d. isotropic background of keys x
    (avoiding transitive correlation collapse across tokens).
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    if init_mode == "uniform":
        z = torch.randn((n_tokens, dim), generator=gen, dtype=torch.float64)
        return _normalize_rows(z), None

    if init_mode == "clusters_8":
        n_clusters = 8
        centers = _normalize_rows(torch.randn((n_clusters, dim), generator=gen, dtype=torch.float64))
        assign = torch.randint(0, n_clusters, (n_tokens,), generator=gen)
        noise = torch.randn((n_tokens, dim), generator=gen, dtype=torch.float64) * float(cluster_noise)
        return _normalize_rows(centers[assign] + noise), None

    if init_mode == "planted":
        c_p = float(planted_cosine)
        s_p = math.sqrt(max(0.0, 1.0 - c_p * c_p))
        # Keys/tokens x are isotropic on S^{d-1}; each query i >= 2 has one planted
        # earlier content key j* in 1..i-1 at exact cosine c_p = 0.8.
        x = _normalize_rows(torch.randn((n_tokens, dim), generator=gen, dtype=torch.float64))
        q = x.clone()
        for i in range(2, n_tokens):
            j_star = int(torch.randint(1, i, (1,), generator=gen).item())
            partner = x[j_star]
            u = torch.randn((dim,), generator=gen, dtype=torch.float64)
            u_perp = u - torch.dot(u, partner) * partner
            u_norm = torch.linalg.vector_norm(u_perp)
            if u_norm <= _NORM_EPS:
                u_perp = torch.zeros(dim, dtype=torch.float64)
                u_perp[0 if abs(float(partner[0])) < 0.5 else 1] = 1.0
                u_perp = u_perp - torch.dot(u_perp, partner) * partner
                u_norm = torch.linalg.vector_norm(u_perp)
            u_perp = u_perp / u_norm
            q[i] = c_p * partner + s_p * u_perp
        return x, _normalize_rows(q)

    raise ValueError(f"Unknown init_mode: '{init_mode}'")


def run_discrete_sphere_sim(
    cfg: DiscreteSphereConfig,
    compute_c_curve: bool = False,
    c_grid: np.ndarray = C_GRID_25,
    max_rows_per_bin: Optional[int] = None,
    include_a4_no_self: bool = False,
) -> dict[str, Any]:
    """Run Neon Build Spec E1 discrete-layer causal sphere simulation in float64.

    Update rule: ``x_{l+1} = Normalize(x_l + eta * A_l V_l)`` for ``l = 0..n_layers-1``.
    Reports layer-0 input logit spread ``sigma_layer0`` (so temperature aligns with real heads),
    layer-0 content entropy, and layer-L non-first-token effective rank & cosine-to-first-token.
    """
    x, q_layer0 = _init_sphere_tokens(
        n_tokens=cfg.n_tokens,
        dim=cfg.dim,
        init_mode=cfg.init_mode,
        seed=cfg.seed,
        planted_cosine=cfg.planted_cosine,
        cluster_noise=cfg.cluster_noise,
    )
    causal_mask = torch.triu(
        torch.ones((cfg.n_tokens, cfg.n_tokens), dtype=torch.bool), diagonal=1
    )

    layer0_stats: dict[str, Any] = {}
    layer_erank_non_bos: list[float] = []
    layer_cos_to_first: list[float] = []
    layer_content_entropy: list[float] = []
    layer_sink_mass: list[float] = []

    for l_idx in range(cfg.n_layers):
        # Raw pre-mask logits: beta * <q_i, x_j>, with optional post-beta key bias on token 0
        q_cur = q_layer0 if (l_idx == 0 and q_layer0 is not None) else x
        raw_logits = cfg.beta * (q_cur @ x.T)  # (n, n) float64
        if cfg.first_token_key_bias != 0.0:
            raw_logits = raw_logits.clone()
            raw_logits[:, 0] = raw_logits[:, 0] + float(cfg.first_token_key_bias)

        masked_logits = raw_logits.masked_fill(causal_mask, float("-inf"))
        attn = torch.softmax(masked_logits, dim=-1)

        if l_idx == 0:
            st = compute_head_streaming_stats(
                raw_logits=raw_logits.unsqueeze(0).unsqueeze(0).to(torch.float32),
                attn_weights=attn.unsqueeze(0).unsqueeze(0).to(torch.float32),
                start_row=16 if cfg.n_tokens > 16 else 1,
                compute_c_curve=compute_c_curve,
                c_grid=c_grid,
                max_rows_per_bin=max_rows_per_bin,
                include_a4_no_self=include_a4_no_self,
            )
            layer0_stats = st
            layer_content_entropy.append(float(st["content_entropy"][0, 0]))
            layer_sink_mass.append(float(st["sink_mass"][0, 0]))
        else:
            # Fast layer summary without full c_curve
            st_l = compute_head_streaming_stats(
                raw_logits=raw_logits.unsqueeze(0).unsqueeze(0).to(torch.float32),
                attn_weights=attn.unsqueeze(0).unsqueeze(0).to(torch.float32),
                start_row=16 if cfg.n_tokens > 16 else 1,
                compute_c_curve=False,
            )
            layer_content_entropy.append(float(st_l["content_entropy"][0, 0]))
            layer_sink_mass.append(float(st_l["sink_mass"][0, 0]))

        vals = x.clone()
        if cfg.first_token_value_mode == "zero":
            vals[0, :] = 0.0
        drift = attn @ vals
        x_next = _normalize_rows(x + cfg.eta * drift)
        # Preserve exact fixed point when drift is parallel to x (e.g. token 0 under V=I or v_0=0)
        tan_norm = torch.linalg.vector_norm(_tangent_project(x, drift), dim=-1, keepdim=True)
        x = torch.where(tan_norm < _TANGENT_ZERO_TOL, x, x_next)

        # Non-first-token effective rank (unit-normalized rows, excluding token 0!)
        x_nb = _unit_normalize_rows(x[1:])
        er_nb, _ = _erank_and_top1_sv_ratio(x_nb)
        cos_0 = _safe_float((x_nb @ x[0]).mean())
        layer_erank_non_bos.append(er_nb)
        layer_cos_to_first.append(cos_0)

    # Also compute fixed-128-probe-row effective rank when n_tokens > 128
    x_nb_final = _unit_normalize_rows(x[1:])
    if x_nb_final.shape[0] >= 128:
        er_probe128, _ = _erank_and_top1_sv_ratio(x_nb_final[-128:])
    else:
        er_probe128 = layer_erank_non_bos[-1]

    return {
        "config": asdict(cfg),
        "sigma_layer0": float(layer0_stats["logit_spread"][0, 0]),
        "gap_layer0": float(layer0_stats["logit_gap"][0, 0]),
        "content_entropy_layer0": layer_content_entropy[0],
        "sink_mass_layer0": layer_sink_mass[0],
        "erank_non_bos_final": layer_erank_non_bos[-1],
        "erank_probe128_final": float(er_probe128),
        "cosine_to_first_final": layer_cos_to_first[-1],
        "layer_erank_non_bos": layer_erank_non_bos,
        "layer_cosine_to_first": layer_cos_to_first,
        "layer_content_entropy": layer_content_entropy,
        "layer_sink_mass": layer_sink_mass,
        "layer0_c_curve": layer0_stats.get("c_curve"),
    }


def measure_discrete_sphere_gamma(
    n_tokens: int,
    dim: int,
    init_mode: str,
    seeds: Sequence[int] = (42, 43, 44, 45, 46),
    level: float = 0.5,
    max_rows_per_bin: Optional[int] = None,
    exclude_self_diag: bool = False,
) -> dict[str, Any]:
    """Compute E1 theory gamma using the EXACT same c_half/gamma code as E2a, with adaptive c-grid.

    Automatically widens the c-grid if any retained bin is censored (so E1 never reports
    a censored gamma at large d or small beta).

    Note on ``exclude_self_diag``: in the standard ``Q = K = x`` sphere model (``exclude_self_diag=False``),
    the self-key ``j = i`` has ``<x_i, x_i> = 1.0``, creating a built-in fixed-gap spike even for
    ``uniform`` tokens. Setting ``exclude_self_diag=True`` uses ``metrics.py``'s ``include_a4_no_self``
    curve over strictly past content keys ``j in 1..i-1`` (isolating off-diagonal scaling).
    """
    base_beta = math.sqrt(float(dim))
    c_lo, c_hi = 1.0 / 32.0, 32.0
    bins = make_log_position_bins(n_tokens, start=16, n_bins=12)

    fit_res: dict[str, Any] = {}
    c_grid_used = np.geomspace(c_lo, c_hi, 41, dtype=np.float64)
    sampled_rows_ref: list[np.ndarray] = []

    for _attempt in range(4):
        c_grid_used = np.geomspace(c_lo, c_hi, 41, dtype=np.float64)
        n_bins = len(bins)
        K = c_grid_used.size
        h_sum_all = np.zeros((n_bins, K), dtype=np.float64)
        row_counts_all = np.zeros(n_bins, dtype=np.int64)
        log_i_sum_all = np.zeros(n_bins, dtype=np.float64)

        for s in seeds:
            cfg = DiscreteSphereConfig(
                n_tokens=n_tokens,
                dim=dim,
                n_layers=1,
                eta=1.0,
                beta=base_beta,
                init_mode=init_mode,
                seed=int(s),
            )
            out = run_discrete_sphere_sim(
                cfg,
                compute_c_curve=True,
                c_grid=c_grid_used,
                max_rows_per_bin=max_rows_per_bin,
                include_a4_no_self=exclude_self_diag,
            )
            cc = out["layer0_c_curve"]
            assert cc is not None
            if exclude_self_diag:
                h_sum_all += cc["bin_h_no_self_sum"][0, 0]
            else:
                h_sum_all += cc["bin_h_sum"][0, 0]
            row_counts_all += cc["bin_row_counts"]
            log_i_sum_all += cc["bin_log_i_sum"]
            sampled_rows_ref = cc["bin_sampled_rows"]

        h_mean = np.divide(
            h_sum_all,
            np.maximum(row_counts_all[:, None], 1),
        )
        geom_i = np.exp(
            np.divide(log_i_sum_all, np.maximum(row_counts_all, 1))
        )
        fit_res = fit_c_half_and_gamma(
            h_mean, geom_i, row_counts_all, c_grid=c_grid_used, level=level, min_rows=1
        )
        if fit_res["n_censored_low"] == 0 and fit_res["n_censored_high"] == 0 and fit_res["defined"]:
            break
        if fit_res["n_censored_low"] > 0:
            c_lo /= 8.0
        if fit_res["n_censored_high"] > 0:
            c_hi *= 8.0

    return {
        "n_tokens": int(n_tokens),
        "dim": int(dim),
        "init_mode": init_mode,
        "exclude_self_diag": bool(exclude_self_diag),
        "base_beta": float(base_beta),
        "c_grid_range": [float(c_grid_used[0]), float(c_grid_used[-1])],
        "n_seeds": len(seeds),
        "sampled_rows_per_bin": [r.tolist() for r in sampled_rows_ref],
        "fit": fit_res,
    }
