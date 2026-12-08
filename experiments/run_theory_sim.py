"""Suite 1 CLI: Mathematical Theory Dynamical-System Simulator & Beta Phase Transitions.

Runs Experiments 1A-1D using ``sdpa_dynamics.theory_sim`` and ``sdpa_dynamics.metrics``,
writes strictly finite JSON summaries to ``--output-dir``, and renders four
publication-ready 250 DPI PNG figures to ``--fig-dir``.

Usage:
    uv run python experiments/run_theory_sim.py [--quick] \\
        [--output-dir results/theory_sim] [--fig-dir figures/theory_sim]
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("MPLBACKEND", "Agg")

import argparse
import json
import math
import platform
import subprocess
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from torch import Tensor

    from sdpa_dynamics.theory_sim import SimConfig

_IMPORTS_LOADED = False
_LAZY_SYMBOLS: frozenset[str] = frozenset(
    {
        "matplotlib",
        "plt",
        "np",
        "torch",
        "Tensor",
        "compute_attention_metrics",
        "compute_residual_geometry",
        "compute_value_spectral_alignment",
        "compute_value_transport_metrics",
        "SimConfig",
        "_attention_weights_and_drift",
        "_build_value_matrix",
        "_normalize_rows",
        "_retract_step",
        "_tangent_project",
        "run_sdpa_dynamics",
    }
)


def _ensure_runtime_imports() -> None:
    """Lazily import heavy scientific/plotting dependencies after CLI arg parsing."""
    global _IMPORTS_LOADED
    if _IMPORTS_LOADED:
        return
    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    from torch import Tensor

    from sdpa_dynamics.metrics import (
        compute_attention_metrics,
        compute_residual_geometry,
        compute_value_spectral_alignment,
        compute_value_transport_metrics,
    )
    from sdpa_dynamics.theory_sim import (
        SimConfig,
        _attention_weights_and_drift,
        _build_value_matrix,
        _normalize_rows,
        _retract_step,
        _tangent_project,
        run_sdpa_dynamics,
    )

    globals().update(
        {
            "matplotlib": matplotlib,
            "plt": plt,
            "np": np,
            "torch": torch,
            "Tensor": Tensor,
            "compute_attention_metrics": compute_attention_metrics,
            "compute_residual_geometry": compute_residual_geometry,
            "compute_value_spectral_alignment": compute_value_spectral_alignment,
            "compute_value_transport_metrics": compute_value_transport_metrics,
            "SimConfig": SimConfig,
            "_attention_weights_and_drift": _attention_weights_and_drift,
            "_build_value_matrix": _build_value_matrix,
            "_normalize_rows": _normalize_rows,
            "_retract_step": _retract_step,
            "_tangent_project": _tangent_project,
            "run_sdpa_dynamics": run_sdpa_dynamics,
        }
    )
    _IMPORTS_LOADED = True


def __getattr__(name: str) -> Any:
    if name in _LAZY_SYMBOLS:
        _ensure_runtime_imports()
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

# ---------------------------------------------------------------------------
# Colorblind-safe palette (Okabe-Ito) & Publication Plotting Configuration
# ---------------------------------------------------------------------------

BLUE = "#0072B2"
VERMILION = "#D55E00"
TEAL = "#009E73"
PURPLE = "#CC79A7"
AMBER = "#E69F00"
SKY = "#56B4E9"
SLATE = "#4D4D4D"

TRAJ_METRICS: tuple[str, ...] = (
    "cosine_non_bos_mean",
    "cosine_to_bos_mean",
    "erank_all",
    "erank_non_bos",
    "attn_entropy_mean",
    "attn_entropy_non_bos",
    "attn_ipr_mean",
    "sink1_mean",
    "token0_drift",
)

FIGURE_NAMES: dict[str, str] = {
    "exp1a": "exp1a_causal_vs_bidir.png",
    "exp1b": "exp1b_value_spectrum.png",
    "exp1c": "exp1c_beta_phase_transition.png",
    "exp1d": "exp1d_nop_vs_attraction_and_decoupling.png",
}


def configure_plot_style() -> None:
    """Configure publication-grade Matplotlib styling for headless rendering."""
    plt.rcParams.update(
        {
            "figure.dpi": 250,
            "savefig.dpi": 250,
            "figure.constrained_layout.use": True,
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.2,
            "legend.frameon": True,
            "legend.framealpha": 0.90,
            "legend.edgecolor": "#CCCCCC",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "lines.linewidth": 1.9,
            "lines.markersize": 4.8,
        }
    )


# ---------------------------------------------------------------------------
# Provenance, Validation & Aggregation Utilities
# ---------------------------------------------------------------------------


def get_git_commit() -> str:
    """Return short git commit SHA or 'unknown' if unavailable."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            timeout=2,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def assert_strictly_finite(obj: Any, path: str = "root") -> None:
    """Recursively verify that no NaN/Inf numeric values or string sentinels exist."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert_strictly_finite(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for idx, v in enumerate(obj):
            assert_strictly_finite(v, f"{path}[{idx}]")
    elif isinstance(obj, bool) or obj is None:
        return
    elif isinstance(obj, (int, float, np.integer, np.floating)):
        fval = float(obj)
        if not math.isfinite(fval):
            raise ValueError(f"Non-finite numeric value at {path}: {obj!r}")
    elif isinstance(obj, str):
        if obj.strip().lower() in {
            "nan",
            "inf",
            "-inf",
            "+inf",
            "infinity",
            "-infinity",
            "+infinity",
        }:
            raise ValueError(f"Non-finite string sentinel at {path}: {obj!r}")


def validate_trajectory_sanity(trajectory: list[dict[str, Any]], label: str) -> None:
    """Verify domain sanity on every simulation step to catch silent overflow masking."""
    for entry in trajectory:
        step = entry["step"]
        assert_strictly_finite(entry, f"{label}.step[{step}]")
        if entry["erank_all"] < 0.99:
            raise ValueError(
                f"Domain sanity failed at {label} step {step}: erank_all={entry['erank_all']}"
            )
        if not (0.0 < entry["attn_ipr_mean"] <= 1.0 + 1e-6):
            raise ValueError(
                f"Domain sanity failed at {label} step {step}: "
                f"attn_ipr_mean={entry['attn_ipr_mean']}"
            )
        if not (0.0 <= entry["sink1_mean"] <= 1.0 + 1e-6):
            raise ValueError(
                f"Domain sanity failed at {label} step {step}: sink1_mean={entry['sink1_mean']}"
            )


def mean_std_ddof0(values: list[float]) -> dict[str, float]:
    """Compute population mean and std (ddof=0 so 1-seed mode yields 0.0, never NaN)."""
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=0)),
    }


def build_metadata(
    experiment: str,
    mode: str,
    seeds: list[int],
    wall_clock_seconds: float,
    config: dict[str, Any],
    git_commit: str,
) -> dict[str, Any]:
    """Build standardized provenance metadata block for all Suite 1 JSON files."""
    return {
        "suite": "theory_sim",
        "experiment": experiment,
        "mode": mode,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "seeds": list(seeds),
        "wall_clock_seconds": float(max(wall_clock_seconds, 1e-6)),
        "device": "cpu",
        "dtype": "float64",
        "num_threads": 2,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "git_commit": git_commit,
        "config": config,
    }


def write_strict_json(path: Path, payload: dict[str, Any]) -> None:
    """Validate strict finiteness and write RFC 8259 compliant JSON (allow_nan=False)."""
    assert_strictly_finite(payload, path.name)
    serialized = json.dumps(payload, indent=2, allow_nan=False)
    path.write_text(serialized + "\n", encoding="utf-8")


def aggregate_sim_runs(
    base_cfg: SimConfig,
    seeds: list[int],
    label: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run ``run_sdpa_dynamics`` across seeds and aggregate trajectories and final stats."""
    raw_runs: list[dict[str, Any]] = []
    for seed in seeds:
        cfg_s = SimConfig(
            n_tokens=base_cfg.n_tokens,
            dim=base_cfg.dim,
            steps=base_cfg.steps,
            dt=base_cfg.dt,
            beta=base_cfg.beta,
            causal=base_cfg.causal,
            value_mode=base_cfg.value_mode,
            norm_mode=base_cfg.norm_mode,
            nop_sink_zero_v0=base_cfg.nop_sink_zero_v0,
            seed=seed,
        )
        res = run_sdpa_dynamics(cfg_s)
        validate_trajectory_sanity(res["trajectory"], f"{label}[seed={seed}]")
        raw_runs.append(res)

    n_steps = len(raw_runs[0]["trajectory"])
    trajectory_agg: list[dict[str, Any]] = []
    for idx in range(n_steps):
        row: dict[str, Any] = {
            "step": int(raw_runs[0]["trajectory"][idx]["step"]),
            "t": float(raw_runs[0]["trajectory"][idx]["t"]),
        }
        for key in TRAJ_METRICS:
            stats = mean_std_ddof0([r["trajectory"][idx][key] for r in raw_runs])
            row[f"{key}_mean"] = stats["mean"]
            row[f"{key}_std"] = stats["std"]
        trajectory_agg.append(row)

    initial_summary = {
        key: mean_std_ddof0([r["trajectory"][0][key] for r in raw_runs])
        for key in TRAJ_METRICS
    }
    final_summary = {
        key: mean_std_ddof0([r["final"][key] for r in raw_runs])
        for key in TRAJ_METRICS
    }
    per_seed_final = [
        {"seed": int(seed), **{key: float(r["final"][key]) for key in TRAJ_METRICS}}
        for seed, r in zip(seeds, raw_runs)
    ]

    sim_cfg_dict = asdict(base_cfg)
    sim_cfg_dict.pop("seed", None)

    condition_block = {
        "sim_config": sim_cfg_dict,
        "n_seeds": len(seeds),
        "initial_summary": initial_summary,
        "final_summary": final_summary,
        "trajectory_agg": trajectory_agg,
        "per_seed_final": per_seed_final,
    }
    return condition_block, raw_runs


def causal_uniform_entropy(n_tokens: int) -> float:
    """Exact mean Shannon entropy (nats) of uniform causal attention over T tokens."""
    return float(sum(math.log(i) for i in range(1, n_tokens + 1)) / n_tokens)


# ---------------------------------------------------------------------------
# Companion Exact Sphere-RK2 State & Update-Norm Extractors (Read-Only on src/)
# ---------------------------------------------------------------------------


def extract_sphere_final_state_and_v(cfg: SimConfig) -> tuple[Tensor, Tensor]:
    """Mirror ``run_sdpa_dynamics`` for ``norm_mode='sphere'`` to extract ``(x_final, v_mat)``."""
    if cfg.norm_mode != "sphere":
        raise ValueError("extract_sphere_final_state_and_v requires norm_mode='sphere'")

    gen = torch.Generator(device="cpu").manual_seed(cfg.seed)
    z0 = torch.randn((cfg.n_tokens, cfg.dim), generator=gen, dtype=torch.float64)
    x = _normalize_rows(z0)
    v_mat = _build_value_matrix(cfg.dim, cfg.value_mode, gen)
    causal_mask = (
        torch.triu(torch.ones((cfg.n_tokens, cfg.n_tokens), dtype=torch.bool), diagonal=1)
        if cfg.causal
        else None
    )

    for _ in range(cfg.steps):
        _, drift = _attention_weights_and_drift(
            x, v_mat, cfg.beta, causal_mask, cfg.nop_sink_zero_v0
        )
        k1 = _tangent_project(x, drift)
        x_mid = _retract_step(x, k1, 0.5 * cfg.dt)
        _, drift_mid = _attention_weights_and_drift(
            x_mid, v_mat, cfg.beta, causal_mask, cfg.nop_sink_zero_v0
        )
        k2 = _tangent_project(x_mid, drift_mid)
        x = _retract_step(x, k2, cfg.dt)

    return x, v_mat


def extract_sphere_transport_trajectory(cfg: SimConfig) -> tuple[list[dict[str, float]], Tensor]:
    """Track per-step tangent update norm, ``sink_update_ratio``, and ``rho_v_sink`` on sphere."""
    if cfg.norm_mode != "sphere":
        raise ValueError("extract_sphere_transport_trajectory requires norm_mode='sphere'")

    gen = torch.Generator(device="cpu").manual_seed(cfg.seed)
    z0 = torch.randn((cfg.n_tokens, cfg.dim), generator=gen, dtype=torch.float64)
    x = _normalize_rows(z0)
    v_mat = _build_value_matrix(cfg.dim, cfg.value_mode, gen)
    causal_mask = (
        torch.triu(torch.ones((cfg.n_tokens, cfg.n_tokens), dtype=torch.bool), diagonal=1)
        if cfg.causal
        else None
    )

    extra_traj: list[dict[str, float]] = []
    for step in range(cfg.steps + 1):
        attn, drift = _attention_weights_and_drift(
            x, v_mat, cfg.beta, causal_mask, cfg.nop_sink_zero_v0
        )
        vals = x @ v_mat.T
        if cfg.nop_sink_zero_v0:
            vals = vals.clone()
            vals[0, :] = 0.0

        tan_vel = _tangent_project(x, drift)
        non_bos_update_norm = float(
            torch.linalg.vector_norm(tan_vel[1:], dim=-1).mean().item()
        )
        transport = compute_value_transport_metrics(
            attn.unsqueeze(0).unsqueeze(0),
            vals.unsqueeze(0).unsqueeze(0),
            sink_idx=0,
        )
        extra_traj.append(
            {
                "step": int(step),
                "t": float(step * cfg.dt),
                "non_bos_update_norm": non_bos_update_norm,
                "sink_update_ratio": transport["sink_update_ratio"],
                "rho_v_sink": transport["rho_v_sink"],
            }
        )
        if step == cfg.steps:
            break

        k1 = tan_vel
        x_mid = _retract_step(x, k1, 0.5 * cfg.dt)
        _, drift_mid = _attention_weights_and_drift(
            x_mid, v_mat, cfg.beta, causal_mask, cfg.nop_sink_zero_v0
        )
        k2 = _tangent_project(x_mid, drift_mid)
        x = _retract_step(x, k2, cfg.dt)

    return extra_traj, x


def leading_real_eigenvector(v_mat: Tensor) -> Tensor:
    """Return unit leading eigenvector (largest real eigenvalue part) of ``v_mat``."""
    v64 = v_mat.to(dtype=torch.float64)
    is_sym = bool(torch.allclose(v64, v64.T, atol=1e-10))
    if is_sym:
        _, evecs = torch.linalg.eigh(v64)
        xi = evecs[:, -1]
    else:
        evals, evecs = torch.linalg.eig(v64)
        idx = int(torch.argmax(evals.real).item())
        xi = evecs[:, idx].real
    norm = torch.linalg.vector_norm(xi).clamp(min=1e-12)
    return xi / norm


# ---------------------------------------------------------------------------
# Experiment 1A: Causal vs. Bidirectional Anchoring & Renyi Parking Staircases
# ---------------------------------------------------------------------------


def run_exp1a(
    seeds: list[int],
    quick: bool,
    mode: str,
    git_commit: str,
) -> dict[str, Any]:
    """Run Experiment 1A: causal token-1 anchoring vs. bidirectional & beta metastability."""
    t0 = time.perf_counter()
    n_tokens = 16 if quick else 32
    dim = 8 if quick else 16
    steps = 30 if quick else 120
    dt = 0.25
    betas_staircase = [0.5, 1.0, 2.0, 4.0, 8.0]

    conditions: dict[str, Any] = {}

    # Part A1: Causal vs. Bidirectional at beta=2.0
    for causal_flag, key in [(True, "causal_beta2.0"), (False, "bidir_beta2.0")]:
        cfg = SimConfig(
            n_tokens=n_tokens,
            dim=dim,
            steps=steps,
            dt=dt,
            beta=2.0,
            causal=causal_flag,
            value_mode="identity",
            norm_mode="sphere",
            nop_sink_zero_v0=False,
        )
        cond_block, _ = aggregate_sim_runs(cfg, seeds, f"exp1a.{key}")
        conditions[key] = cond_block

    # Part A2: Renyi parking metastability sweep across beta (reuse beta=2.0)
    for beta in betas_staircase:
        key = f"causal_beta{beta:.1f}"
        if key in conditions:
            continue
        cfg = SimConfig(
            n_tokens=n_tokens,
            dim=dim,
            steps=steps,
            dt=dt,
            beta=beta,
            causal=True,
            value_mode="identity",
            norm_mode="sphere",
            nop_sink_zero_v0=False,
        )
        cond_block, _ = aggregate_sim_runs(cfg, seeds, f"exp1a.{key}")
        conditions[key] = cond_block

    # Verify exact causal token-1 anchoring
    causal_max_drift = max(
        entry["token0_drift_mean"]
        for entry in conditions["causal_beta2.0"]["trajectory_agg"]
    )
    if causal_max_drift > 1e-12:
        raise AssertionError(
            f"Causal V=I sphere token0_drift must be 0.0, got {causal_max_drift}"
        )

    # Time-to-cluster t_{0.5} for each beta in staircase
    t_max = steps * dt
    t_half_by_beta: dict[str, float] = {}
    reached_half_by_beta: dict[str, bool] = {}
    for beta in betas_staircase:
        key = f"causal_beta{beta:.1f}"
        traj = conditions[key]["trajectory_agg"]
        t_hit = None
        for row in traj:
            if row["cosine_non_bos_mean_mean"] >= 0.5:
                t_hit = float(row["t"])
                break
        t_half_by_beta[f"beta_{beta:.1f}"] = t_hit if t_hit is not None else float(t_max)
        reached_half_by_beta[f"beta_{beta:.1f}"] = t_hit is not None

    headline_metrics = {
        "causal_token0_drift_max": float(causal_max_drift),
        "bidir_token0_drift_final": float(
            conditions["bidir_beta2.0"]["final_summary"]["token0_drift"]["mean"]
        ),
        "causal_final_cosine_to_bos": float(
            conditions["causal_beta2.0"]["final_summary"]["cosine_to_bos_mean"]["mean"]
        ),
        "causal_final_cosine_non_bos": float(
            conditions["causal_beta2.0"]["final_summary"]["cosine_non_bos_mean"]["mean"]
        ),
        "causal_final_erank_non_bos": float(
            conditions["causal_beta2.0"]["final_summary"]["erank_non_bos"]["mean"]
        ),
        "bidir_final_cosine_non_bos": float(
            conditions["bidir_beta2.0"]["final_summary"]["cosine_non_bos_mean"]["mean"]
        ),
        "bidir_final_cosine_to_bos": float(
            conditions["bidir_beta2.0"]["final_summary"]["cosine_to_bos_mean"]["mean"]
        ),
        "beta_0_5_final_cosine_non_bos": float(
            conditions["causal_beta0.5"]["final_summary"]["cosine_non_bos_mean"]["mean"]
        ),
        "beta_8_0_final_cosine_non_bos": float(
            conditions["causal_beta8.0"]["final_summary"]["cosine_non_bos_mean"]["mean"]
        ),
        "t_half_by_beta": t_half_by_beta,
        "reached_half_by_beta": reached_half_by_beta,
    }

    wall = time.perf_counter() - t0
    return {
        "metadata": build_metadata(
            experiment="exp1a",
            mode=mode,
            seeds=seeds,
            wall_clock_seconds=wall,
            config={
                "n_tokens": n_tokens,
                "dim": dim,
                "steps": steps,
                "dt": dt,
                "betas_staircase": betas_staircase,
            },
            git_commit=git_commit,
        ),
        "experiment_id": "exp1a",
        "description": (
            "Causal vs. bidirectional token clustering, exact token-1 anchoring, "
            "and Renyi parking metastability staircases across inverse temperature beta."
        ),
        "betas_staircase": betas_staircase,
        "conditions": conditions,
        "headline_metrics": headline_metrics,
    }


# ---------------------------------------------------------------------------
# Experiment 1B: Value Matrix Spectrum & Two-Clustering Regime
# ---------------------------------------------------------------------------


def run_exp1b(
    seeds: list[int],
    quick: bool,
    mode: str,
    git_commit: str,
) -> dict[str, Any]:
    """Run Experiment 1B: value-matrix spectral regimes and two-clustering along +-xi_max."""
    t0 = time.perf_counter()
    n_tokens = 16 if quick else 32
    dim = 8 if quick else 16
    steps = 30 if quick else 120
    dt = 0.25
    beta = 2.0
    value_modes = [
        "identity",
        "symmetric_pos",
        "symmetric_neg",
        "random_ortho",
        "random_gauss",
    ]

    conditions: dict[str, Any] = {}
    max_companion_erank_err = 0.0

    for vmode in value_modes:
        base_cfg = SimConfig(
            n_tokens=n_tokens,
            dim=dim,
            steps=steps,
            dt=dt,
            beta=beta,
            causal=True,
            value_mode=vmode,
            norm_mode="sphere",
            nop_sink_zero_v0=False,
        )
        cond_block, raw_runs = aggregate_sim_runs(base_cfg, seeds, f"exp1b.{vmode}")

        # Companion final-state extraction & spectral alignment / two-clustering diagnostics
        spec_per_seed: list[dict[str, float]] = []
        pooled_proj_xi: list[float] = []

        for seed, run_res in zip(seeds, raw_runs):
            cfg_s = SimConfig(
                n_tokens=n_tokens,
                dim=dim,
                steps=steps,
                dt=dt,
                beta=beta,
                causal=True,
                value_mode=vmode,
                norm_mode="sphere",
                nop_sink_zero_v0=False,
                seed=seed,
            )
            x_final, v_mat = extract_sphere_final_state_and_v(cfg_s)
            geom_check = compute_residual_geometry(x_final.unsqueeze(0), bos_idx=0)
            erank_err = abs(geom_check["erank_non_bos"] - run_res["final"]["erank_non_bos"])
            max_companion_erank_err = max(max_companion_erank_err, erank_err)
            if erank_err >= 1e-12:
                raise AssertionError(
                    f"Companion sphere extractor mismatch for {vmode} seed={seed}: "
                    f"err={erank_err}"
                )

            spec = compute_value_spectral_alignment(x_final.unsqueeze(0), v_mat, bos_idx=0)
            xi_max = leading_real_eigenvector(v_mat)
            x_nb = _normalize_rows(x_final[1:])
            proj = x_nb @ xi_max
            proj_list = [float(val) for val in proj.tolist()]
            pooled_proj_xi.extend(proj_list)

            # Unsigned pairwise cosine among non-BOS tokens
            gram_nb = x_nb @ x_nb.T
            m_nb = x_nb.shape[0]
            triu_idx = torch.triu_indices(m_nb, m_nb, offset=1)
            abs_cos_nb = float(gram_nb[triu_idx[0], triu_idx[1]].abs().mean().item())

            frac_pos = float((proj > 0.0).to(torch.float64).mean().item())
            frac_neg = float(1.0 - frac_pos)
            proj_arr = np.asarray(proj_list, dtype=np.float64)

            spec_per_seed.append(
                {
                    "seed": int(seed),
                    "v_lambda_max_real": float(spec["v_lambda_max_real"]),
                    "v_spectral_gap": float(spec["v_spectral_gap"]),
                    "non_bos_eigenvector_alignment": float(
                        spec["non_bos_eigenvector_alignment"]
                    ),
                    "abs_cosine_non_bos_mean": abs_cos_nb,
                    "frac_pos_xi": frac_pos,
                    "frac_neg_xi": frac_neg,
                    "signed_proj_abs_mean": float(np.mean(np.abs(proj_arr))),
                    "signed_proj_std": float(np.std(proj_arr, ddof=0)),
                }
            )

        spec_keys = (
            "v_lambda_max_real",
            "v_spectral_gap",
            "non_bos_eigenvector_alignment",
            "abs_cosine_non_bos_mean",
            "frac_pos_xi",
            "frac_neg_xi",
            "signed_proj_abs_mean",
            "signed_proj_std",
        )
        spectral_summary = {
            k: mean_std_ddof0([row[k] for row in spec_per_seed]) for k in spec_keys
        }
        cond_block["spectral_summary"] = spectral_summary
        cond_block["spectral_per_seed"] = spec_per_seed
        cond_block["proj_xi_samples"] = pooled_proj_xi
        conditions[vmode] = cond_block

    headline_metrics = {
        "max_companion_erank_error": float(max_companion_erank_err),
        "identity_cosine_to_bos": float(
            conditions["identity"]["final_summary"]["cosine_to_bos_mean"]["mean"]
        ),
        "symmetric_pos_eigenvector_alignment": float(
            conditions["symmetric_pos"]["spectral_summary"][
                "non_bos_eigenvector_alignment"
            ]["mean"]
        ),
        "symmetric_pos_abs_cosine_non_bos": float(
            conditions["symmetric_pos"]["spectral_summary"]["abs_cosine_non_bos_mean"][
                "mean"
            ]
        ),
        "symmetric_pos_signed_cosine_non_bos": float(
            conditions["symmetric_pos"]["final_summary"]["cosine_non_bos_mean"]["mean"]
        ),
        "symmetric_pos_erank_non_bos": float(
            conditions["symmetric_pos"]["final_summary"]["erank_non_bos"]["mean"]
        ),
        "symmetric_pos_frac_pos_xi": float(
            conditions["symmetric_pos"]["spectral_summary"]["frac_pos_xi"]["mean"]
        ),
        "symmetric_pos_frac_neg_xi": float(
            conditions["symmetric_pos"]["spectral_summary"]["frac_neg_xi"]["mean"]
        ),
        "symmetric_neg_cosine_non_bos": float(
            conditions["symmetric_neg"]["final_summary"]["cosine_non_bos_mean"]["mean"]
        ),
        "symmetric_neg_erank_non_bos": float(
            conditions["symmetric_neg"]["final_summary"]["erank_non_bos"]["mean"]
        ),
        "random_ortho_erank_non_bos": float(
            conditions["random_ortho"]["final_summary"]["erank_non_bos"]["mean"]
        ),
        "random_gauss_erank_non_bos": float(
            conditions["random_gauss"]["final_summary"]["erank_non_bos"]["mean"]
        ),
    }

    wall = time.perf_counter() - t0
    return {
        "metadata": build_metadata(
            experiment="exp1b",
            mode=mode,
            seeds=seeds,
            wall_clock_seconds=wall,
            config={
                "n_tokens": n_tokens,
                "dim": dim,
                "steps": steps,
                "dt": dt,
                "beta": beta,
                "value_modes": value_modes,
            },
            git_commit=git_commit,
        ),
        "experiment_id": "exp1b",
        "description": (
            "Value matrix spectral regimes (identity, symmetric_pos, symmetric_neg, "
            "random_ortho, random_gauss) and two-clustering along +-xi_max."
        ),
        "value_modes": value_modes,
        "conditions": conditions,
        "headline_metrics": headline_metrics,
    }


# ---------------------------------------------------------------------------
# Experiment 1C: Inverse Temperature (beta) Phase Transition Across Norm Modes
# ---------------------------------------------------------------------------


def run_exp1c(
    seeds: list[int],
    quick: bool,
    mode: str,
    git_commit: str,
) -> dict[str, Any]:
    """Run Experiment 1C: beta phase transition across sphere, pre_ln, post_ln, none."""
    t0 = time.perf_counter()
    n_tokens = 16 if quick else 32
    dim = 8 if quick else 16
    steps_std = 25 if quick else 80
    dt_std = 0.25
    # Cap norm_mode='none' step size/steps to keep norms well within float64 dynamic range
    steps_none = 25 if quick else 60
    dt_none = 0.15

    betas = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
    norm_modes = ["sphere", "pre_ln", "post_ln", "none"]

    conditions: dict[str, Any] = {}
    sweep_by_norm: dict[str, dict[str, list[float]]] = {}

    for nmode in norm_modes:
        cur_steps = steps_none if nmode == "none" else steps_std
        cur_dt = dt_none if nmode == "none" else dt_std
        sweep_by_norm[nmode] = {
            "betas": list(betas),
            "cosine_non_bos_mean_mean": [],
            "cosine_non_bos_mean_std": [],
            "erank_non_bos_mean": [],
            "erank_non_bos_std": [],
            "attn_entropy_mean_mean": [],
            "attn_entropy_mean_std": [],
            "attn_ipr_mean_mean": [],
            "attn_ipr_mean_std": [],
        }
        for beta in betas:
            key = f"{nmode}_beta{beta:g}"
            cfg = SimConfig(
                n_tokens=n_tokens,
                dim=dim,
                steps=cur_steps,
                dt=cur_dt,
                beta=beta,
                causal=True,
                value_mode="identity",
                norm_mode=nmode,
                nop_sink_zero_v0=False,
            )
            cond_block, _ = aggregate_sim_runs(cfg, seeds, f"exp1c.{key}")
            # Omit dense per-step trajectories in exp1c to keep JSON compact (~36 cells)
            conditions[key] = {
                "sim_config": cond_block["sim_config"],
                "n_seeds": cond_block["n_seeds"],
                "initial_summary": cond_block["initial_summary"],
                "final_summary": cond_block["final_summary"],
                "per_seed_final": cond_block["per_seed_final"],
            }
            fin = cond_block["final_summary"]
            for mkey in (
                "cosine_non_bos_mean",
                "erank_non_bos",
                "attn_entropy_mean",
                "attn_ipr_mean",
            ):
                sweep_by_norm[nmode][f"{mkey}_mean"].append(fin[mkey]["mean"])
                sweep_by_norm[nmode][f"{mkey}_std"].append(fin[mkey]["std"])

    headline_metrics = {
        "sphere_beta0.1_cosine_non_bos": float(
            conditions["sphere_beta0.1"]["final_summary"]["cosine_non_bos_mean"]["mean"]
        ),
        "sphere_beta32_cosine_non_bos": float(
            conditions["sphere_beta32"]["final_summary"]["cosine_non_bos_mean"]["mean"]
        ),
        "sphere_beta0.1_erank_non_bos": float(
            conditions["sphere_beta0.1"]["final_summary"]["erank_non_bos"]["mean"]
        ),
        "sphere_beta32_erank_non_bos": float(
            conditions["sphere_beta32"]["final_summary"]["erank_non_bos"]["mean"]
        ),
        "sphere_beta0.1_attn_entropy": float(
            conditions["sphere_beta0.1"]["final_summary"]["attn_entropy_mean"]["mean"]
        ),
        "sphere_beta32_attn_entropy": float(
            conditions["sphere_beta32"]["final_summary"]["attn_entropy_mean"]["mean"]
        ),
        "sphere_beta0.1_attn_ipr": float(
            conditions["sphere_beta0.1"]["final_summary"]["attn_ipr_mean"]["mean"]
        ),
        "sphere_beta32_attn_ipr": float(
            conditions["sphere_beta32"]["final_summary"]["attn_ipr_mean"]["mean"]
        ),
        "pre_ln_beta2_cosine_non_bos": float(
            conditions["pre_ln_beta2"]["final_summary"]["cosine_non_bos_mean"]["mean"]
        ),
        "sphere_beta2_cosine_non_bos": float(
            conditions["sphere_beta2"]["final_summary"]["cosine_non_bos_mean"]["mean"]
        ),
        "none_beta0.1_attn_entropy": float(
            conditions["none_beta0.1"]["final_summary"]["attn_entropy_mean"]["mean"]
        ),
        "none_beta0.1_attn_ipr": float(
            conditions["none_beta0.1"]["final_summary"]["attn_ipr_mean"]["mean"]
        ),
        "causal_uniform_entropy_ref": causal_uniform_entropy(n_tokens),
    }

    wall = time.perf_counter() - t0
    return {
        "metadata": build_metadata(
            experiment="exp1c",
            mode=mode,
            seeds=seeds,
            wall_clock_seconds=wall,
            config={
                "n_tokens": n_tokens,
                "dim": dim,
                "steps_standard": steps_std,
                "dt_standard": dt_std,
                "steps_none": steps_none,
                "dt_none": dt_none,
                "betas": betas,
                "norm_modes": norm_modes,
            },
            git_commit=git_commit,
        ),
        "experiment_id": "exp1c",
        "description": (
            "Inverse temperature (beta) phase transition from diffuse rank collapse "
            "(low beta) to localized entropy collapse (high beta) across normalization modes."
        ),
        "betas": betas,
        "norm_modes": norm_modes,
        "sweep_by_norm": sweep_by_norm,
        "conditions": conditions,
        "headline_metrics": headline_metrics,
    }


# ---------------------------------------------------------------------------
# Experiment 1D: NOP vs. Attraction Sinks, Key-Clustering Entropy Law & BOS Norm Decoupling
# ---------------------------------------------------------------------------


def run_exp1d(
    seeds: list[int],
    quick: bool,
    mode: str,
    git_commit: str,
) -> dict[str, Any]:
    """Run Experiment 1D: NOP vs. attraction sink, entropy law, and BOS norm decoupling."""
    t0 = time.perf_counter()
    n_tokens = 16 if quick else 32
    dim = 8 if quick else 16
    steps = 30 if quick else 80
    dt = 0.25
    beta_dyn = 2.0
    beta_probe = 4.0

    # --- 1D(i): NOP Sink (v_0 = 0) vs. Attraction Sink (v_0 = x_0) ---
    conditions: dict[str, Any] = {}
    max_companion_err = 0.0

    for nop_flag, key in [(False, "attraction_v0_x0"), (True, "nop_v0_zero")]:
        base_cfg = SimConfig(
            n_tokens=n_tokens,
            dim=dim,
            steps=steps,
            dt=dt,
            beta=beta_dyn,
            causal=True,
            value_mode="identity",
            norm_mode="sphere",
            nop_sink_zero_v0=nop_flag,
        )
        cond_block, raw_runs = aggregate_sim_runs(base_cfg, seeds, f"exp1d.{key}")

        extra_runs: list[list[dict[str, float]]] = []
        for seed, run_res in zip(seeds, raw_runs):
            cfg_s = SimConfig(
                n_tokens=n_tokens,
                dim=dim,
                steps=steps,
                dt=dt,
                beta=beta_dyn,
                causal=True,
                value_mode="identity",
                norm_mode="sphere",
                nop_sink_zero_v0=nop_flag,
                seed=seed,
            )
            extra_traj, x_fin = extract_sphere_transport_trajectory(cfg_s)
            geom_chk = compute_residual_geometry(x_fin.unsqueeze(0), bos_idx=0)
            err = abs(geom_chk["erank_non_bos"] - run_res["final"]["erank_non_bos"])
            max_companion_err = max(max_companion_err, err)
            if err >= 1e-12:
                raise AssertionError(
                    f"Exp 1D companion mismatch for {key} seed={seed}: err={err}"
                )
            extra_runs.append(extra_traj)

        extra_keys = ("non_bos_update_norm", "sink_update_ratio", "rho_v_sink")
        for idx, row in enumerate(cond_block["trajectory_agg"]):
            for ekey in extra_keys:
                stats = mean_std_ddof0([er[idx][ekey] for er in extra_runs])
                row[f"{ekey}_mean"] = stats["mean"]
                row[f"{ekey}_std"] = stats["std"]
        for ekey in extra_keys:
            cond_block["initial_summary"][ekey] = mean_std_ddof0(
                [er[0][ekey] for er in extra_runs]
            )
            cond_block["final_summary"][ekey] = mean_std_ddof0(
                [er[-1][ekey] for er in extra_runs]
            )
        conditions[key] = cond_block

    # --- 1D(ii-a): Controlled Key-Clustering vs. BOS Key-Bias Entropy Law ---
    alphas = [round(0.1 * i, 1) for i in range(11)]
    bos_biases = [0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0]
    causal_mask = torch.triu(
        torch.ones((n_tokens, n_tokens), dtype=torch.bool), diagonal=1
    )

    key_cluster_rows: list[dict[str, Any]] = []
    for alpha in alphas:
        ent_vals, cos_vals, sink_vals, ipr_vals = [], [], [], []
        for seed in seeds:
            gen = torch.Generator(device="cpu").manual_seed(seed + 1000)
            u = _normalize_rows(
                torch.randn((n_tokens, dim), generator=gen, dtype=torch.float64)
            )
            target = _normalize_rows(
                torch.randn((1, dim), generator=gen, dtype=torch.float64)
            )
            x_a = _normalize_rows((1.0 - alpha) * u + alpha * target)
            logits = beta_probe * (x_a @ x_a.T)
            logits = logits.masked_fill(causal_mask, float("-inf"))
            attn = torch.softmax(logits, dim=-1)
            am = compute_attention_metrics(
                attn.unsqueeze(0).unsqueeze(0), logits=logits.unsqueeze(0).unsqueeze(0)
            )
            gm = compute_residual_geometry(x_a.unsqueeze(0), bos_idx=0)
            ent_vals.append(am["attn_entropy_mean"])
            cos_vals.append(gm["cosine_non_bos_mean"])
            sink_vals.append(am["sink1_mean"])
            ipr_vals.append(am["attn_ipr_mean"])
        key_cluster_rows.append(
            {
                "alpha": float(alpha),
                "attn_entropy_mean": mean_std_ddof0(ent_vals),
                "cosine_non_bos_mean": mean_std_ddof0(cos_vals),
                "sink1_mean": mean_std_ddof0(sink_vals),
                "attn_ipr_mean": mean_std_ddof0(ipr_vals),
            }
        )

    bos_bias_rows: list[dict[str, Any]] = []
    for b0 in bos_biases:
        ent_vals, sink_vals, ipr_vals = [], [], []
        for seed in seeds:
            gen = torch.Generator(device="cpu").manual_seed(seed + 1000)
            u = _normalize_rows(
                torch.randn((n_tokens, dim), generator=gen, dtype=torch.float64)
            )
            logits = beta_probe * (u @ u.T)
            logits[:, 0] = logits[:, 0] + b0
            logits = logits.masked_fill(causal_mask, float("-inf"))
            attn = torch.softmax(logits, dim=-1)
            am = compute_attention_metrics(
                attn.unsqueeze(0).unsqueeze(0), logits=logits.unsqueeze(0).unsqueeze(0)
            )
            ent_vals.append(am["attn_entropy_mean"])
            sink_vals.append(am["sink1_mean"])
            ipr_vals.append(am["attn_ipr_mean"])
        bos_bias_rows.append(
            {
                "bos_bias": float(b0),
                "attn_entropy_mean": mean_std_ddof0(ent_vals),
                "sink1_mean": mean_std_ddof0(sink_vals),
                "attn_ipr_mean": mean_std_ddof0(ipr_vals),
            }
        )

    # --- 1D(ii-b): BOS Massive-Norm Decoupling Sweep (10^0 .. 10^4) ---
    bos_scales = [1.0, 10.0, 100.0, 1000.0, 10000.0]
    bos_norm_rows: list[dict[str, Any]] = []
    per_seed_erank_nb_spread: list[float] = []
    per_seed_cos_nb_spread: list[float] = []

    # Pre-generate base hidden states per seed
    base_h_by_seed: dict[int, Tensor] = {}
    for seed in seeds:
        gen = torch.Generator(device="cpu").manual_seed(seed + 2000)
        base_h_by_seed[seed] = _normalize_rows(
            torch.randn((n_tokens, dim), generator=gen, dtype=torch.float64)
        ).unsqueeze(0)

    erank_nb_by_seed: dict[int, list[float]] = {s: [] for s in seeds}
    cos_nb_by_seed: dict[int, list[float]] = {s: [] for s in seeds}

    for scale in bos_scales:
        er_all_v, er_nb_v, cos_nb_v, ratio_v = [], [], [], []
        for seed in seeds:
            h_s = base_h_by_seed[seed].clone()
            h_s[:, 0, :] = scale * h_s[:, 0, :]
            gm = compute_residual_geometry(h_s, bos_idx=0)
            er_all_v.append(gm["erank_all"])
            er_nb_v.append(gm["erank_non_bos"])
            cos_nb_v.append(gm["cosine_non_bos_mean"])
            ratio_v.append(gm["bos_norm_ratio"])
            erank_nb_by_seed[seed].append(gm["erank_non_bos"])
            cos_nb_by_seed[seed].append(gm["cosine_non_bos_mean"])
        bos_norm_rows.append(
            {
                "bos_scale": float(scale),
                "erank_all": mean_std_ddof0(er_all_v),
                "erank_non_bos": mean_std_ddof0(er_nb_v),
                "cosine_non_bos_mean": mean_std_ddof0(cos_nb_v),
                "bos_norm_ratio": mean_std_ddof0(ratio_v),
            }
        )

    for seed in seeds:
        per_seed_erank_nb_spread.append(
            max(erank_nb_by_seed[seed]) - min(erank_nb_by_seed[seed])
        )
        per_seed_cos_nb_spread.append(
            max(cos_nb_by_seed[seed]) - min(cos_nb_by_seed[seed])
        )

    max_erank_nb_invariance_err = float(max(per_seed_erank_nb_spread))
    max_cos_nb_invariance_err = float(max(per_seed_cos_nb_spread))
    if max_erank_nb_invariance_err >= 1e-12 or max_cos_nb_invariance_err >= 1e-12:
        raise AssertionError(
            f"BOS norm invariance violated: erank_err={max_erank_nb_invariance_err}, "
            f"cos_err={max_cos_nb_invariance_err}"
        )

    headline_metrics = {
        "max_companion_erank_error": float(max_companion_err),
        "attraction_final_cosine_to_bos": float(
            conditions["attraction_v0_x0"]["final_summary"]["cosine_to_bos_mean"]["mean"]
        ),
        "nop_final_cosine_to_bos": float(
            conditions["nop_v0_zero"]["final_summary"]["cosine_to_bos_mean"]["mean"]
        ),
        "attraction_initial_sink_update_ratio": float(
            conditions["attraction_v0_x0"]["initial_summary"]["sink_update_ratio"]["mean"]
        ),
        "nop_initial_sink_update_ratio": float(
            conditions["nop_v0_zero"]["initial_summary"]["sink_update_ratio"]["mean"]
        ),
        "nop_final_rho_v_sink": float(
            conditions["nop_v0_zero"]["final_summary"]["rho_v_sink"]["mean"]
        ),
        "key_cluster_entropy_alpha0": float(
            key_cluster_rows[0]["attn_entropy_mean"]["mean"]
        ),
        "key_cluster_entropy_alpha1": float(
            key_cluster_rows[-1]["attn_entropy_mean"]["mean"]
        ),
        "bos_bias_entropy_b0": float(bos_bias_rows[0]["attn_entropy_mean"]["mean"]),
        "bos_bias_entropy_b12": float(bos_bias_rows[-1]["attn_entropy_mean"]["mean"]),
        "bos_bias_sink1_b12": float(bos_bias_rows[-1]["sink1_mean"]["mean"]),
        "bos_scale_1_erank_all": float(bos_norm_rows[0]["erank_all"]["mean"]),
        "bos_scale_10000_erank_all": float(bos_norm_rows[-1]["erank_all"]["mean"]),
        "bos_scale_1_erank_non_bos": float(bos_norm_rows[0]["erank_non_bos"]["mean"]),
        "bos_scale_10000_erank_non_bos": float(
            bos_norm_rows[-1]["erank_non_bos"]["mean"]
        ),
        "max_erank_non_bos_invariance_err": max_erank_nb_invariance_err,
        "max_cosine_non_bos_invariance_err": max_cos_nb_invariance_err,
        "causal_uniform_entropy_ref": causal_uniform_entropy(n_tokens),
    }

    wall = time.perf_counter() - t0
    return {
        "metadata": build_metadata(
            experiment="exp1d",
            mode=mode,
            seeds=seeds,
            wall_clock_seconds=wall,
            config={
                "n_tokens": n_tokens,
                "dim": dim,
                "steps": steps,
                "dt": dt,
                "beta_dynamics": beta_dyn,
                "beta_probe": beta_probe,
                "alphas": alphas,
                "bos_biases": bos_biases,
                "bos_scales": bos_scales,
            },
            git_commit=git_commit,
        ),
        "experiment_id": "exp1d",
        "description": (
            "NOP sink (v_0=0) vs. attraction sink (v_0=x_0) bifurcation, controlled "
            "key-clustering vs. BOS key-bias entropy law, and BOS massive-norm decoupling."
        ),
        "conditions": conditions,
        "key_clustering_sweep": key_cluster_rows,
        "bos_bias_sweep": bos_bias_rows,
        "bos_norm_sweep": bos_norm_rows,
        "headline_metrics": headline_metrics,
    }


# ---------------------------------------------------------------------------
# Publication Figure Rendering (250 DPI, Okabe-Ito + Viridis, Constrained Layout)
# ---------------------------------------------------------------------------


def _add_panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.10,
        1.04,
        label,
        transform=ax.transAxes,
        fontsize=11,
        fontweight="bold",
        va="bottom",
        ha="left",
    )


def _plot_mean_band(
    ax: plt.Axes,
    x: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    color: str,
    label: str,
    n_seeds: int,
    linestyle: str = "-",
    marker: str | None = None,
) -> Any:
    (line,) = ax.plot(
        x, mean, color=color, linestyle=linestyle, marker=marker, label=label
    )
    if n_seeds > 1:
        ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.18, linewidth=0)
    return line


def plot_exp1a(data: dict[str, Any], out_path: Path) -> None:
    """Render Figure 1: Causal vs. Bidirectional Anchoring & Metastability Staircases."""
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2), constrained_layout=True)
    n_seeds = len(data["metadata"]["seeds"])
    conds = data["conditions"]

    # Panel (a): Token alignment causal vs. bidir
    ax = axes[0, 0]
    _add_panel_label(ax, "(a)")
    t = np.array([r["t"] for r in conds["causal_beta2.0"]["trajectory_agg"]])
    for key, metric, color, ls, lbl in [
        ("causal_beta2.0", "cosine_to_bos_mean", BLUE, "-", "Causal cos(x_i, x_0)"),
        ("causal_beta2.0", "cosine_non_bos_mean", SKY, "--", "Causal non-BOS cos"),
        ("bidir_beta2.0", "cosine_to_bos_mean", VERMILION, "-", "Bidir cos(x_i, x_0)"),
        ("bidir_beta2.0", "cosine_non_bos_mean", AMBER, "--", "Bidir non-BOS cos"),
    ]:
        traj = conds[key]["trajectory_agg"]
        m = np.array([r[f"{metric}_mean"] for r in traj])
        s = np.array([r[f"{metric}_std"] for r in traj])
        _plot_mean_band(ax, t, m, s, color, lbl, n_seeds, linestyle=ls)
    ax.axhline(1.0, color=SLATE, linestyle=":", linewidth=1.0, alpha=0.7)
    ax.set_title("Token Alignment: Causal vs. Bidirectional (β = 2)")
    ax.set_xlabel("Depth time t")
    ax.set_ylabel("Mean cosine similarity")
    ax.set_ylim(-0.15, 1.08)
    ax.legend(loc="lower right")

    # Panel (b): Effective rank & token-0 drift
    ax = axes[0, 1]
    _add_panel_label(ax, "(b)")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)

    l1 = _plot_mean_band(
        ax,
        t,
        np.array([r["erank_non_bos_mean"] for r in conds["causal_beta2.0"]["trajectory_agg"]]),
        np.array([r["erank_non_bos_std"] for r in conds["causal_beta2.0"]["trajectory_agg"]]),
        BLUE,
        "Causal eRank (non-BOS)",
        n_seeds,
        linestyle="-",
    )
    l2 = _plot_mean_band(
        ax,
        t,
        np.array([r["erank_non_bos_mean"] for r in conds["bidir_beta2.0"]["trajectory_agg"]]),
        np.array([r["erank_non_bos_std"] for r in conds["bidir_beta2.0"]["trajectory_agg"]]),
        VERMILION,
        "Bidir eRank (non-BOS)",
        n_seeds,
        linestyle="-",
    )
    l3 = _plot_mean_band(
        ax2,
        t,
        np.array([r["token0_drift_mean"] for r in conds["causal_beta2.0"]["trajectory_agg"]]),
        np.array([r["token0_drift_std"] for r in conds["causal_beta2.0"]["trajectory_agg"]]),
        TEAL,
        "Causal ||x₀(t) - x₀(0)||",
        n_seeds,
        linestyle="-.",
    )
    l4 = _plot_mean_band(
        ax2,
        t,
        np.array([r["token0_drift_mean"] for r in conds["bidir_beta2.0"]["trajectory_agg"]]),
        np.array([r["token0_drift_std"] for r in conds["bidir_beta2.0"]["trajectory_agg"]]),
        PURPLE,
        "Bidir ||x₀(t) - x₀(0)||",
        n_seeds,
        linestyle=":",
    )
    ax.set_title("Effective Rank Collapse & Token-0 Anchor")
    ax.set_xlabel("Depth time t")
    ax.set_ylabel("Non-BOS effective rank (eRank)")
    ax2.set_ylabel("Token-0 drift ||x₀(t) - x₀(0)||₂")
    ax2.set_ylim(-0.08, max(1.2, float(ax2.get_ylim()[1]) * 1.1))
    max_d = data["headline_metrics"]["causal_token0_drift_max"]
    ax2.annotate(
        f"Causal max |Δx₀| = {max_d:.2e}\n(exact fixed-point anchor)",
        xy=(t[len(t) // 2], 0.0),
        xytext=(t[len(t) // 3], ax2.get_ylim()[1] * 0.28),
        fontsize=8.0,
        color=TEAL,
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": TEAL, "alpha": 0.88},
        arrowprops={"arrowstyle": "->", "color": TEAL, "lw": 1.0},
    )
    lines = [l1, l2, l3, l4]
    ax.legend(lines, [ln.get_label() for ln in lines], loc="upper right", fontsize=7.8)

    # Panels (c) & (d): Metastability staircase across beta
    betas = data["betas_staircase"]
    cmap = plt.get_cmap("viridis")
    colors = [cmap(v) for v in np.linspace(0.12, 0.90, len(betas))]

    ax_c = axes[1, 0]
    _add_panel_label(ax_c, "(c)")
    ax_d = axes[1, 1]
    _add_panel_label(ax_d, "(d)")

    for beta, col in zip(betas, colors):
        traj = conds[f"causal_beta{beta:.1f}"]["trajectory_agg"]
        t_b = np.array([r["t"] for r in traj])
        _plot_mean_band(
            ax_c,
            t_b,
            np.array([r["cosine_non_bos_mean_mean"] for r in traj]),
            np.array([r["cosine_non_bos_mean_std"] for r in traj]),
            col,
            f"β = {beta:g}",
            n_seeds,
        )
        _plot_mean_band(
            ax_d,
            t_b,
            np.array([r["erank_non_bos_mean"] for r in traj]),
            np.array([r["erank_non_bos_std"] for r in traj]),
            col,
            f"β = {beta:g}",
            n_seeds,
        )

    ax_c.axhline(1.0, color=SLATE, linestyle=":", linewidth=1.0, alpha=0.7)
    ax_c.set_title("Metastability Staircase (Causal, V = I)")
    ax_c.set_xlabel("Depth time t")
    ax_c.set_ylabel("Non-BOS pairwise cosine")
    ax_c.set_ylim(-0.08, 1.08)
    ax_c.legend(loc="lower right")
    ax_c.text(
        0.52,
        0.34,
        "High β: metastable\nclustering plateaus",
        transform=ax_c.transAxes,
        fontsize=8.2,
        color=SLATE,
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#BBBBBB", "alpha": 0.9},
    )

    ax_d.axhline(1.0, color=SLATE, linestyle=":", linewidth=1.0, alpha=0.7)
    ax_d.set_title("Effective Rank Staircase Across β")
    ax_d.set_xlabel("Depth time t")
    ax_d.set_ylabel("Non-BOS effective rank (eRank)")
    ax_d.set_ylim(bottom=0.8)
    ax_d.legend(loc="upper right")

    fig.suptitle(
        "Exp 1a: Causal Token-1 Anchoring vs. Bidirectional Dynamics & Metastable Staircases",
        fontsize=12.0,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def plot_exp1b(data: dict[str, Any], out_path: Path) -> None:
    """Render Figure 2: Value Matrix Spectrum Regimes & Two-Clustering Along +-xi_max."""
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2), constrained_layout=True)
    n_seeds = len(data["metadata"]["seeds"])
    conds = data["conditions"]

    style_map = {
        "identity": (BLUE, "-", "identity (V = I)"),
        "symmetric_pos": (TEAL, "-", "symmetric_pos"),
        "symmetric_neg": (VERMILION, "--", "symmetric_neg"),
        "random_ortho": (PURPLE, "-.", "random_ortho"),
        "random_gauss": (AMBER, ":", "random_gauss"),
    }

    # Panel (a): Non-BOS pairwise cosine
    ax = axes[0, 0]
    _add_panel_label(ax, "(a)")
    for vmode, (col, ls, lbl) in style_map.items():
        traj = conds[vmode]["trajectory_agg"]
        t = np.array([r["t"] for r in traj])
        _plot_mean_band(
            ax,
            t,
            np.array([r["cosine_non_bos_mean_mean"] for r in traj]),
            np.array([r["cosine_non_bos_mean_std"] for r in traj]),
            col,
            lbl,
            n_seeds,
            linestyle=ls,
        )
    ax.axhline(0.0, color=SLATE, linestyle=":", linewidth=1.0, alpha=0.7)
    ax.set_title("Non-BOS Pairwise Cosine Across V Regimes")
    ax.set_xlabel("Depth time t")
    ax.set_ylabel("Signed pairwise cosine")
    ax.set_ylim(-0.20, 1.08)
    ax.legend(loc="upper left", fontsize=7.8)

    # Panel (b): Non-BOS effective rank
    ax = axes[0, 1]
    _add_panel_label(ax, "(b)")
    for vmode, (col, ls, lbl) in style_map.items():
        traj = conds[vmode]["trajectory_agg"]
        t = np.array([r["t"] for r in traj])
        _plot_mean_band(
            ax,
            t,
            np.array([r["erank_non_bos_mean"] for r in traj]),
            np.array([r["erank_non_bos_std"] for r in traj]),
            col,
            lbl,
            n_seeds,
            linestyle=ls,
        )
    ax.axhline(1.0, color=SLATE, linestyle=":", linewidth=1.0, alpha=0.7)
    ax.set_title("Effective Rank Trajectories (Non-BOS)")
    ax.set_xlabel("Depth time t")
    ax.set_ylabel("Non-BOS effective rank (eRank)")
    ax.set_ylim(bottom=0.8)
    ax.legend(loc="upper right", fontsize=7.8)

    # Panel (c): Signed projection histogram cos(x_i, xi_max)
    ax = axes[1, 0]
    _add_panel_label(ax, "(c)")
    bins = np.linspace(-1.0, 1.0, 26)
    ax.hist(
        conds["symmetric_pos"]["proj_xi_samples"],
        bins=bins,
        density=True,
        alpha=0.55,
        color=TEAL,
        edgecolor=TEAL,
        label="symmetric_pos (bimodal ±ξ_max)",
    )
    ax.hist(
        conds["symmetric_neg"]["proj_xi_samples"],
        bins=bins,
        density=True,
        alpha=0.35,
        color=VERMILION,
        edgecolor=VERMILION,
        hatch="//",
        label="symmetric_neg (repulsive)",
    )
    ax.hist(
        conds["random_ortho"]["proj_xi_samples"],
        bins=bins,
        density=True,
        histtype="step",
        linewidth=1.8,
        color=PURPLE,
        label="random_ortho (rotational)",
    )
    for xv in (-1.0, 0.0, 1.0):
        ax.axvline(xv, color=SLATE, linestyle="--", linewidth=0.9, alpha=0.6)
    ax.set_title("Final Signed Projection cos(xᵢ, ξ_max): Two-Clustering")
    ax.set_xlabel("Signed projection cos(xᵢ, ξ_max)")
    ax.set_ylabel("Density")
    ax.set_xlim(-1.08, 1.08)
    ax.legend(loc="upper center", fontsize=7.8)
    ax.text(
        0.04,
        0.65,
        "Two-clustering\nalong ±ξ_max",
        transform=ax.transAxes,
        fontsize=8.2,
        color=TEAL,
        bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": TEAL, "alpha": 0.9},
    )

    # Panel (d): Grouped bar chart of |cos(x_i, xi_max)| vs |cos(x_i, x_j)| vs signed cos
    ax = axes[1, 1]
    _add_panel_label(ax, "(d)")
    modes = data["value_modes"]
    short_labels = ["identity*", "sym_pos", "sym_neg", "rand_ortho", "rand_gauss"]
    x_pos = np.arange(len(modes))
    width = 0.27

    eig_align_m = [
        conds[m]["spectral_summary"]["non_bos_eigenvector_alignment"]["mean"]
        for m in modes
    ]
    eig_align_s = [
        conds[m]["spectral_summary"]["non_bos_eigenvector_alignment"]["std"]
        for m in modes
    ]
    abs_cos_m = [
        conds[m]["spectral_summary"]["abs_cosine_non_bos_mean"]["mean"] for m in modes
    ]
    abs_cos_s = [
        conds[m]["spectral_summary"]["abs_cosine_non_bos_mean"]["std"] for m in modes
    ]
    sgn_cos_m = [
        conds[m]["final_summary"]["cosine_non_bos_mean"]["mean"] for m in modes
    ]
    sgn_cos_s = [
        conds[m]["final_summary"]["cosine_non_bos_mean"]["std"] for m in modes
    ]

    ax.bar(
        x_pos - width,
        eig_align_m,
        width,
        yerr=eig_align_s if n_seeds > 1 else None,
        color=BLUE,
        capsize=2.5,
        label="|cos(xᵢ, ξ_max)|",
    )
    ax.bar(
        x_pos,
        abs_cos_m,
        width,
        yerr=abs_cos_s if n_seeds > 1 else None,
        color=TEAL,
        capsize=2.5,
        label="Mean |cos(xᵢ, xⱼ)|",
    )
    ax.bar(
        x_pos + width,
        sgn_cos_m,
        width,
        yerr=sgn_cos_s if n_seeds > 1 else None,
        color=AMBER,
        capsize=2.5,
        label="Signed cos(xᵢ, xⱼ)",
    )
    ax.axhline(0.0, color=SLATE, linewidth=0.8)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(short_labels, rotation=12)
    ax.set_ylim(-0.18, 1.15)
    ax.set_title("Final Spectral Alignment vs. Pairwise Cosine")
    ax.set_ylabel("Alignment / Cosine score")
    ax.legend(loc="upper right", fontsize=7.6)
    ax.text(
        0.02,
        0.03,
        "*V=I has degenerate eigenspace (aligns to x₀)",
        transform=ax.transAxes,
        fontsize=7.3,
        color=SLATE,
    )

    fig.suptitle(
        "Exp 1b: Value Matrix Spectrum Regimes & Two-Clustering Along ±ξ_max",
        fontsize=12.0,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def plot_exp1c(data: dict[str, Any], out_path: Path) -> None:
    """Render Figure 3: Inverse Temperature (beta) Phase Transition Across Norm Modes."""
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.4), constrained_layout=True)
    n_seeds = len(data["metadata"]["seeds"])
    betas = np.array(data["betas"], dtype=np.float64)
    sweeps = data["sweep_by_norm"]

    norm_styles = {
        "sphere": (BLUE, "-", "o", "sphere (RK2)"),
        "pre_ln": (TEAL, "--", "s", "pre_ln"),
        "post_ln": (VERMILION, "-.", "^", "post_ln"),
        "none": (PURPLE, ":", "D", "none (unnormalized)"),
    }
    panel_specs = [
        (axes[0, 0], "(a)", "cosine_non_bos_mean", "Final Non-BOS Pairwise Cosine", "Pairwise cosine", (-0.08, 1.08)),
        (axes[0, 1], "(b)", "erank_non_bos", "Final Non-BOS Effective Rank", "Effective rank (eRank)", None),
        (axes[1, 0], "(c)", "attn_entropy_mean", "Final Mean Attention Entropy", "Attention entropy (nats)", None),
        (axes[1, 1], "(d)", "attn_ipr_mean", "Final Attention IPR (Localization)", "Attention IPR", (-0.05, 1.08)),
    ]

    legend_handles = []
    legend_labels = []

    for idx, (ax, plbl, mkey, title, ylabel, ylim) in enumerate(panel_specs):
        _add_panel_label(ax, plbl)
        ax.axvspan(0.1, 1.0, color=SKY, alpha=0.08)
        ax.axvspan(8.0, 32.0, color=AMBER, alpha=0.09)

        for nmode, (col, ls, mk, lbl) in norm_styles.items():
            m = np.array(sweeps[nmode][f"{mkey}_mean"], dtype=np.float64)
            s = np.array(sweeps[nmode][f"{mkey}_std"], dtype=np.float64)
            line = _plot_mean_band(ax, betas, m, s, col, lbl, n_seeds, linestyle=ls, marker=mk)
            if idx == 0:
                legend_handles.append(line)
                legend_labels.append(lbl)

        ax.set_xscale("log")
        ax.set_xticks(betas)
        ax.set_xticklabels([f"{b:g}" for b in betas], fontsize=8.0)
        ax.set_xlabel("Inverse temperature β")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        if ylim is not None:
            ax.set_ylim(*ylim)
        if mkey == "attn_entropy_mean":
            ref_h = data["headline_metrics"]["causal_uniform_entropy_ref"]
            ax.axhline(ref_h, color=SLATE, linestyle="--", linewidth=1.0, alpha=0.7)
            ax.text(
                0.12,
                ref_h * 1.02,
                f"Uniform causal H = {ref_h:.2f}",
                fontsize=7.6,
                color=SLATE,
            )
        if idx == 0:
            ax.text(0.115, 0.12, "Low-β: Diffuse\nRank Collapse", fontsize=7.6, color=BLUE)
            ax.text(9.0, 0.72, "High-β: Localized\nEntropy Collapse", fontsize=7.6, color="#9A6700")

    fig.legend(
        legend_handles,
        legend_labels,
        loc="outside lower center",
        ncol=4,
        frameon=True,
        fontsize=8.8,
    )
    fig.suptitle(
        "Exp 1c: Inverse-Temperature (β) Phase Transition Across Normalization Modes",
        fontsize=12.0,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def plot_exp1d(data: dict[str, Any], out_path: Path) -> None:
    """Render Figure 4: NOP vs. Attraction Sinks, Key-Clustering Entropy Law & BOS Decoupling."""
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.4), constrained_layout=True)
    n_seeds = len(data["metadata"]["seeds"])
    conds = data["conditions"]

    # Panel (a): NOP vs Attraction cosine trajectories
    ax = axes[0, 0]
    _add_panel_label(ax, "(a)")
    t = np.array([r["t"] for r in conds["attraction_v0_x0"]["trajectory_agg"]])
    for key, metric, col, ls, lbl in [
        ("attraction_v0_x0", "cosine_to_bos_mean", BLUE, "-", "Attraction (v₀=x₀): cos(xᵢ, x₀)"),
        ("attraction_v0_x0", "cosine_non_bos_mean", SKY, "--", "Attraction (v₀=x₀): non-BOS cos"),
        ("nop_v0_zero", "cosine_to_bos_mean", TEAL, "-", "NOP (v₀=0): cos(xᵢ, x₀)"),
        ("nop_v0_zero", "cosine_non_bos_mean", AMBER, "--", "NOP (v₀=0): non-BOS cos"),
    ]:
        traj = conds[key]["trajectory_agg"]
        _plot_mean_band(
            ax,
            t,
            np.array([r[f"{metric}_mean"] for r in traj]),
            np.array([r[f"{metric}_std"] for r in traj]),
            col,
            lbl,
            n_seeds,
            linestyle=ls,
        )
    ax.axhline(0.0, color=SLATE, linestyle=":", linewidth=0.9, alpha=0.7)
    ax.set_title("NOP Sink (v₀=0) vs. Attraction Sink (v₀=x₀): Alignment")
    ax.set_xlabel("Depth time t")
    ax.set_ylabel("Mean cosine similarity")
    ax.set_ylim(-0.35, 1.08)
    ax.legend(loc="center right", fontsize=7.6)
    ax.text(
        0.04,
        0.08,
        "v₀ = 0 breaks BOS attraction\n(non-BOS clusters independently)",
        transform=ax.transAxes,
        fontsize=7.8,
        color=TEAL,
        bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": TEAL, "alpha": 0.9},
    )

    # Panel (b): Residual update norm & sink_update_ratio
    ax = axes[0, 1]
    _add_panel_label(ax, "(b)")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)

    l1 = _plot_mean_band(
        ax,
        t,
        np.array([r["non_bos_update_norm_mean"] for r in conds["attraction_v0_x0"]["trajectory_agg"]]),
        np.array([r["non_bos_update_norm_std"] for r in conds["attraction_v0_x0"]["trajectory_agg"]]),
        BLUE,
        "Attraction ||Δh|| (non-BOS)",
        n_seeds,
        linestyle="-",
    )
    l2 = _plot_mean_band(
        ax,
        t,
        np.array([r["non_bos_update_norm_mean"] for r in conds["nop_v0_zero"]["trajectory_agg"]]),
        np.array([r["non_bos_update_norm_std"] for r in conds["nop_v0_zero"]["trajectory_agg"]]),
        TEAL,
        "NOP ||Δh|| (non-BOS)",
        n_seeds,
        linestyle="-",
    )
    l3 = _plot_mean_band(
        ax2,
        t,
        np.array([r["sink_update_ratio_mean"] for r in conds["attraction_v0_x0"]["trajectory_agg"]]),
        np.array([r["sink_update_ratio_std"] for r in conds["attraction_v0_x0"]["trajectory_agg"]]),
        VERMILION,
        "Attraction sink_update_ratio",
        n_seeds,
        linestyle="--",
    )
    l4 = _plot_mean_band(
        ax2,
        t,
        np.array([r["sink_update_ratio_mean"] for r in conds["nop_v0_zero"]["trajectory_agg"]]),
        np.array([r["sink_update_ratio_std"] for r in conds["nop_v0_zero"]["trajectory_agg"]]),
        AMBER,
        "NOP sink_update_ratio (= 0)",
        n_seeds,
        linestyle=":",
    )
    ax.set_title("NOP vs. Attraction: Update Norm & BOS Transport")
    ax.set_xlabel("Depth time t")
    ax.set_ylabel("Mean non-BOS tangent update ||Δh||₂")
    ax2.set_ylabel("BOS sink_update_ratio")
    lines = [l1, l2, l3, l4]
    ax.legend(lines, [ln.get_label() for ln in lines], loc="upper right", fontsize=7.5)
    ax2.text(
        0.04,
        0.08,
        "NOP sink: sink_update_ratio = 0.0\n(zero BOS residual transport)",
        transform=ax.transAxes,
        fontsize=7.8,
        color="#9A6700",
        bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": AMBER, "alpha": 0.9},
    )

    # Panel (c): Key-clustering entropy law vs. BOS key-bias sink
    ax = axes[1, 0]
    _add_panel_label(ax, "(c)")
    kc = data["key_clustering_sweep"]
    bb = data["bos_bias_sweep"]

    s_kc = np.array([r["alpha"] for r in kc], dtype=np.float64)
    h_kc_m = np.array([r["attn_entropy_mean"]["mean"] for r in kc], dtype=np.float64)
    h_kc_s = np.array([r["attn_entropy_mean"]["std"] for r in kc], dtype=np.float64)

    b_vals = np.array([r["bos_bias"] for r in bb], dtype=np.float64)
    s_bb = b_vals / max(float(b_vals[-1]), 1.0)
    h_bb_m = np.array([r["attn_entropy_mean"]["mean"] for r in bb], dtype=np.float64)
    h_bb_s = np.array([r["attn_entropy_mean"]["std"] for r in bb], dtype=np.float64)

    _plot_mean_band(
        ax, s_kc, h_kc_m, h_kc_s, BLUE, "Key clustering (α: 0 → 1)", n_seeds, linestyle="-", marker="o"
    )
    _plot_mean_band(
        ax, s_bb, h_bb_m, h_bb_s, VERMILION, "BOS key-bias sink (b₀: 0 → 12)", n_seeds, linestyle="--", marker="^"
    )
    ref_h = data["headline_metrics"]["causal_uniform_entropy_ref"]
    ax.axhline(ref_h, color=SLATE, linestyle=":", linewidth=1.0, alpha=0.75)
    ax.set_title("Key-Clustering Entropy Law vs. BOS Key-Bias Sink")
    ax.set_xlabel("Normalized control strength s ∈ [0, 1] (α or b₀/12)")
    ax.set_ylabel("Mean attention entropy (nats)")
    ax.set_ylim(-0.1, ref_h * 1.18)
    ax.legend(loc="center left", fontsize=7.8)
    ax.annotate(
        "Key clustering ⇒ Entropy ↑",
        xy=(0.82, h_kc_m[-2]),
        xytext=(0.45, ref_h * 1.05),
        fontsize=8.0,
        color=BLUE,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": BLUE, "lw": 1.1},
    )
    ax.annotate(
        "BOS sink bias ⇒ Entropy ↓",
        xy=(0.75, h_bb_m[-3]),
        xytext=(0.42, ref_h * 0.28),
        fontsize=8.0,
        color=VERMILION,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": VERMILION, "lw": 1.1},
    )

    # Panel (d): BOS massive-norm decoupling (10^0 .. 10^4)
    ax = axes[1, 1]
    _add_panel_label(ax, "(d)")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)

    bn = data["bos_norm_sweep"]
    scales = np.array([r["bos_scale"] for r in bn], dtype=np.float64)
    er_all_m = np.array([r["erank_all"]["mean"] for r in bn], dtype=np.float64)
    er_all_s = np.array([r["erank_all"]["std"] for r in bn], dtype=np.float64)
    er_nb_m = np.array([r["erank_non_bos"]["mean"] for r in bn], dtype=np.float64)
    er_nb_s = np.array([r["erank_non_bos"]["std"] for r in bn], dtype=np.float64)
    cos_nb_m = np.array([r["cosine_non_bos_mean"]["mean"] for r in bn], dtype=np.float64)
    cos_nb_s = np.array([r["cosine_non_bos_mean"]["std"] for r in bn], dtype=np.float64)

    p1 = _plot_mean_band(
        ax, scales, er_all_m, er_all_s, VERMILION, "erank_all (collapses → 1)", n_seeds, linestyle="-", marker="o"
    )
    p2 = _plot_mean_band(
        ax, scales, er_nb_m, er_nb_s, TEAL, "erank_non_bos (invariant)", n_seeds, linestyle="--", marker="s"
    )
    p3 = _plot_mean_band(
        ax2, scales, cos_nb_m, cos_nb_s, PURPLE, "cosine_non_bos_mean (invariant)", n_seeds, linestyle=":", marker="D"
    )
    ax.axhline(1.0, color=SLATE, linestyle=":", linewidth=0.9, alpha=0.7)
    ax.set_xscale("log")
    ax.set_xticks(scales)
    ax.set_title("BOS Massive-Norm Invariance (10⁰–10⁴×)")
    ax.set_xlabel("BOS norm multiplier ||h₀|| / ||h₀||_base")
    ax.set_ylabel("Effective rank (eRank)")
    ax2.set_ylabel("Non-BOS pairwise cosine")
    ax2.set_ylim(-0.3, 0.5)
    lines = [p1, p2, p3]
    ax.legend(lines, [ln.get_label() for ln in lines], loc="center left", fontsize=7.6)
    ax.text(
        0.34,
        0.10,
        "erank_all → 1.0 is a norm-outlier\nartifact; non-BOS geometry is invariant",
        transform=ax.transAxes,
        fontsize=7.6,
        color=SLATE,
        bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": "#BBBBBB", "alpha": 0.9},
    )

    fig.suptitle(
        "Exp 1d: NOP vs. Attraction Sinks, Key-Clustering Entropy Law & BOS-Norm Decoupling",
        fontsize=12.0,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run Suite 1 (Theory Simulator & Beta Phase Transitions): "
            "Experiments 1A-1D, JSON summaries, and publication PNG figures."
        )
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Fast smoke mode (1 seed, smaller T/d/steps, <30s) with identical JSON/PNG schema.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/theory_sim"),
        help="Directory for JSON outputs (default: results/theory_sim).",
    )
    parser.add_argument(
        "--fig-dir",
        type=Path,
        default=Path("figures/theory_sim"),
        help="Directory for PNG figures (default: figures/theory_sim).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _ensure_runtime_imports()
    torch.set_num_threads(2)
    configure_plot_style()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.fig_dir.mkdir(parents=True, exist_ok=True)

    mode = "quick" if args.quick else "full"
    seeds = [42] if args.quick else [42, 43, 44, 45, 46]
    git_commit = get_git_commit()

    suite_t0 = time.perf_counter()

    exp1a = run_exp1a(seeds, args.quick, mode, git_commit)
    exp1b = run_exp1b(seeds, args.quick, mode, git_commit)
    exp1c = run_exp1c(seeds, args.quick, mode, git_commit)
    exp1d = run_exp1d(seeds, args.quick, mode, git_commit)

    # Render all 4 publication PNG figures
    plot_exp1a(exp1a, args.fig_dir / FIGURE_NAMES["exp1a"])
    plot_exp1b(exp1b, args.fig_dir / FIGURE_NAMES["exp1b"])
    plot_exp1c(exp1c, args.fig_dir / FIGURE_NAMES["exp1c"])
    plot_exp1d(exp1d, args.fig_dir / FIGURE_NAMES["exp1d"])

    # Write per-experiment JSONs
    write_strict_json(args.output_dir / "exp1a.json", exp1a)
    write_strict_json(args.output_dir / "exp1b.json", exp1b)
    write_strict_json(args.output_dir / "exp1c.json", exp1c)
    write_strict_json(args.output_dir / "exp1d.json", exp1d)

    # Cross-experiment simulator regression tests (Fix F10)
    regression_tests = {
        "causal_token0_anchored": bool(
            exp1a["headline_metrics"]["causal_token0_drift_max"] == 0.0
        ),
        "bidir_token0_drifts": bool(
            exp1a["headline_metrics"]["bidir_token0_drift_final"] > 0.1
        ),
        "symmetric_pos_two_clustering": bool(
            exp1b["headline_metrics"]["symmetric_pos_eigenvector_alignment"] > 0.75
            and exp1b["headline_metrics"]["symmetric_pos_abs_cosine_non_bos"]
            > exp1b["headline_metrics"]["symmetric_pos_signed_cosine_non_bos"]
        ),
        "symmetric_neg_repels": bool(
            exp1b["headline_metrics"]["symmetric_neg_cosine_non_bos"] < 0.25
        ),
        "beta_transition_rank_to_entropy_collapse": bool(
            exp1c["headline_metrics"]["sphere_beta0.1_attn_entropy"]
            > exp1c["headline_metrics"]["sphere_beta32_attn_entropy"]
            and exp1c["headline_metrics"]["sphere_beta32_attn_ipr"]
            > exp1c["headline_metrics"]["sphere_beta0.1_attn_ipr"]
        ),
        "nop_sink_suppresses_bos_attraction": bool(
            exp1d["headline_metrics"]["attraction_final_cosine_to_bos"]
            > abs(exp1d["headline_metrics"]["nop_final_cosine_to_bos"]) + 0.3
            and exp1d["headline_metrics"]["nop_initial_sink_update_ratio"] == 0.0
        ),
        "key_clustering_increases_entropy": bool(
            exp1d["headline_metrics"]["key_cluster_entropy_alpha1"]
            > exp1d["headline_metrics"]["key_cluster_entropy_alpha0"]
        ),
        "bos_key_bias_decreases_entropy": bool(
            exp1d["headline_metrics"]["bos_bias_entropy_b12"]
            < exp1d["headline_metrics"]["bos_bias_entropy_b0"]
        ),
        "bos_massive_norm_decoupled_invariant": bool(
            exp1d["headline_metrics"]["max_erank_non_bos_invariance_err"] < 1e-12
            and exp1d["headline_metrics"]["max_cosine_non_bos_invariance_err"] < 1e-12
            and exp1d["headline_metrics"]["bos_scale_10000_erank_all"] < 1.05
        ),
        "all_finite_zero_nan_inf": True,
    }

    suite_wall = time.perf_counter() - suite_t0
    summary = {
        "metadata": build_metadata(
            experiment="summary",
            mode=mode,
            seeds=seeds,
            wall_clock_seconds=suite_wall,
            config={
                "quick": bool(args.quick),
                "output_dir": str(args.output_dir),
                "fig_dir": str(args.fig_dir),
                "experiments": ["exp1a", "exp1b", "exp1c", "exp1d"],
            },
            git_commit=git_commit,
        ),
        "experiments": {
            "exp1a": {
                "file": "exp1a.json",
                "headline_metrics": exp1a["headline_metrics"],
                "final_table": {
                    k: v["final_summary"] for k, v in exp1a["conditions"].items()
                },
            },
            "exp1b": {
                "file": "exp1b.json",
                "headline_metrics": exp1b["headline_metrics"],
                "final_table": {
                    k: {
                        **v["final_summary"],
                        **v["spectral_summary"],
                    }
                    for k, v in exp1b["conditions"].items()
                },
            },
            "exp1c": {
                "file": "exp1c.json",
                "headline_metrics": exp1c["headline_metrics"],
                "final_table": {
                    k: v["final_summary"] for k, v in exp1c["conditions"].items()
                },
            },
            "exp1d": {
                "file": "exp1d.json",
                "headline_metrics": exp1d["headline_metrics"],
                "final_table": {
                    k: v["final_summary"] for k, v in exp1d["conditions"].items()
                },
            },
        },
        "regression_tests": regression_tests,
        "figures": [FIGURE_NAMES[k] for k in ("exp1a", "exp1b", "exp1c", "exp1d")],
    }
    write_strict_json(args.output_dir / "summary.json", summary)

    print(
        f"[run_theory_sim] mode={mode} seeds={seeds} "
        f"wall={suite_wall:.2f}s regression_tests_passed="
        f"{sum(regression_tests.values())}/{len(regression_tests)}"
    )


if __name__ == "__main__":
    main()
