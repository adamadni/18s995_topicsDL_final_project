#!/usr/bin/env python3
"""Suite 3: Controlled From-Scratch Causal Transformer Ablations.

Investigates how optimizer geometry, weight decay, training-time SDPA inverse
temperature (beta_scale), QK-Norm / Post-RMSNorm architecture, and BOS token
presence govern attention sinks, NOP vs. Broadcast value transport, attention
entropy, and decoupled residual-stream clustering.

CLI:
    uv run python experiments/run_controlled_train.py [--quick] \\
        [--output-dir results/controlled_train] \\
        [--fig-dir figures/controlled_train] [--seed 42]
"""

from __future__ import annotations

import os

# Pin CPU threads and headless Matplotlib backend BEFORE importing torch/matplotlib
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["MPLBACKEND"] = "Agg"

import argparse
import copy
import datetime as dt
import gc
import json
import math
import resource
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from torch import Tensor

    from sdpa_dynamics.models import TinyCausalTransformer, TinyTransformerConfig
    from sdpa_dynamics.train import TrainConfig

_IMPORTS_LOADED = False
_LAZY_SYMBOLS: frozenset[str] = frozenset(
    {
        "matplotlib",
        "plt",
        "np",
        "torch",
        "TwoSlopeNorm",
        "stats",
        "Tensor",
        "TinyCausalTransformer",
        "TinyTransformerConfig",
        "TrainConfig",
        "make_synthetic_corpus",
        "sample_lm_batch",
        "set_deterministic",
        "strip_model_for_json",
        "train_tiny_transformer",
    }
)


def _ensure_runtime_imports() -> None:
    """Lazily import heavy ML/plotting dependencies after CLI arg parsing."""
    global _IMPORTS_LOADED
    if _IMPORTS_LOADED:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    from matplotlib.colors import TwoSlopeNorm
    from scipy import stats
    from torch import Tensor

    from sdpa_dynamics.models import TinyCausalTransformer, TinyTransformerConfig
    from sdpa_dynamics.train import (
        TrainConfig,
        make_synthetic_corpus,
        sample_lm_batch,
        set_deterministic,
        strip_model_for_json,
        train_tiny_transformer,
    )

    globals().update(
        {
            "matplotlib": matplotlib,
            "plt": plt,
            "np": np,
            "torch": torch,
            "TwoSlopeNorm": TwoSlopeNorm,
            "stats": stats,
            "Tensor": Tensor,
            "TinyCausalTransformer": TinyCausalTransformer,
            "TinyTransformerConfig": TinyTransformerConfig,
            "TrainConfig": TrainConfig,
            "make_synthetic_corpus": make_synthetic_corpus,
            "sample_lm_batch": sample_lm_batch,
            "set_deterministic": set_deterministic,
            "strip_model_for_json": strip_model_for_json,
            "train_tiny_transformer": train_tiny_transformer,
        }
    )
    _IMPORTS_LOADED = True


def __getattr__(name: str) -> Any:
    if name in _LAZY_SYMBOLS:
        _ensure_runtime_imports()
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

# ---------------------------------------------------------------------------
# Constants, Palette & Styling
# ---------------------------------------------------------------------------

CACHE_PATH = Path.home() / ".cache" / "sdpa_dynamics" / "wikitext2_bytes_tr500k_va64k.pt"
TRAIN_TARGET_BYTES = 500_000
VAL_TARGET_BYTES = 65_536

# Okabe-Ito colorblind-safe palette
PALETTE = {
    "blue": "#0072B2",
    "sky": "#56B4E9",
    "teal": "#009E73",
    "purple": "#CC79A7",
    "amber": "#E69F00",
    "vermilion": "#D55E00",
    "slate": "#4D4D4D",
}

EXP3A_STYLE: dict[str, dict[str, Any]] = {
    "adamw_wd0.01": {
        "label": "AdamW (wd=0.01)",
        "color": PALETTE["blue"],
        "marker": "o",
        "ls": "-",
    },
    "adamw_wd0.1": {
        "label": "AdamW (wd=0.1)",
        "color": PALETTE["sky"],
        "marker": "v",
        "ls": "--",
    },
    "adamw_wd0.0": {
        "label": "AdamW (wd=0.0)",
        "color": PALETTE["teal"],
        "marker": "^",
        "ls": "-.",
    },
    "sgd_m0.9": {
        "label": "SGD+Mom (0.9)",
        "color": PALETTE["purple"],
        "marker": "D",
        "ls": ":",
    },
    "muon": {
        "label": "Muon (NS-5)",
        "color": PALETTE["amber"],
        "marker": "s",
        "ls": "-",
    },
    "adamh": {
        "label": "AdamH (Hyperball)",
        "color": PALETTE["vermilion"],
        "marker": "P",
        "ls": "-",
    },
}


def configure_plot_style(dpi: int = 200) -> None:
    """Configure consistent publication Matplotlib styling."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.dpi": dpi,
            "savefig.dpi": dpi,
            "savefig.bbox": "tight",
            "figure.constrained_layout.use": True,
        }
    )


# ---------------------------------------------------------------------------
# Provenance & Strict JSON Helpers
# ---------------------------------------------------------------------------


def get_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        return out.strip() or "unknown"
    except Exception:
        return "unknown"


def get_peak_rss_mb() -> float:
    # Linux ru_maxrss is in KiB
    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(rss_kb / 1024.0)


def sanitize_finite(obj: Any, path_ctx: str = "root") -> Any:
    """Recursively convert NumPy/PyTorch scalars and assert strict finiteness."""
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite float at {path_ctx}: {val!r}")
        return val
    if isinstance(obj, str):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): sanitize_finite(v, f"{path_ctx}[{k!r}]") for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_finite(v, f"{path_ctx}[{i}]") for i, v in enumerate(obj)]
    raise TypeError(f"Unsupported JSON type at {path_ctx}: {type(obj).__name__}")


def write_strict_json(path: Path, payload: dict[str, Any]) -> None:
    """Write strictly finite JSON (allow_nan=False) atomically via temp file + os.replace."""
    clean = sanitize_finite(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(clean, indent=2, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent),
        prefix=f".{path.stem}_tmp_",
        suffix=".json",
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp_name, 0o644)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def safe_spearman(x: list[float], y: list[float]) -> dict[str, float]:
    """Compute finite Spearman rank correlation even for constant inputs."""
    n = len(x)
    if n < 3:
        return {"rho": 0.0, "p_value": 1.0, "n": int(n)}
    arr_x = np.asarray(x, dtype=np.float64)
    arr_y = np.asarray(y, dtype=np.float64)
    if np.std(arr_x) < 1e-15 or np.std(arr_y) < 1e-15:
        return {"rho": 0.0, "p_value": 1.0, "n": int(n)}
    res = stats.spearmanr(arr_x, arr_y)
    rho = float(res.statistic)
    pval = float(res.pvalue)
    if not math.isfinite(rho):
        rho = 0.0
    if not math.isfinite(pval):
        pval = 1.0
    return {"rho": rho, "p_value": pval, "n": int(n)}


# ---------------------------------------------------------------------------
# Dataset Pipeline: Byte-Level WikiText-2 (Cached Outside Repo)
# ---------------------------------------------------------------------------


def _stream_wikitext2_split_bytes(split: str, target_bytes: int) -> Tensor:
    """Stream WikiText-2 raw-v1 split and encode UTF-8 bytes strictly in [1, 255]."""
    from datasets import load_dataset

    ds = load_dataset(
        "Salesforce/wikitext",
        "wikitext-2-raw-v1",
        split=split,
        streaming=True,
    )
    buf = bytearray()
    for row in ds:
        text = row.get("text", "")
        if not text:
            continue
        stripped = text.strip()
        if not stripped:
            continue
        encoded = (stripped + "\n").encode("utf-8", errors="ignore")
        # Defensively exclude byte 0 so bos_token_id=0 is 100% disjoint
        for b in encoded:
            if b != 0:
                buf.append(b)
                if len(buf) >= target_bytes:
                    break
        if len(buf) >= target_bytes:
            break
    if len(buf) < target_bytes:
        raise RuntimeError(
            f"WikiText-2 split='{split}' yielded only {len(buf)} bytes (< {target_bytes})."
        )
    return torch.tensor(list(buf[:target_bytes]), dtype=torch.long)


def load_corpus(quick: bool, seed: int) -> tuple[Tensor, Tensor, dict[str, Any]]:
    """Load deterministic byte-level WikiText-2 corpus (offline-safe in --quick mode)."""
    if CACHE_PATH.is_file():
        data = torch.load(CACHE_PATH, map_location="cpu", weights_only=True)
        train_tok = data["train_tokens"].to(torch.long).contiguous()
        val_tok = data["val_tokens"].to(torch.long).contiguous()
        if quick:
            train_tok = train_tok[:16384].contiguous()
            val_tok = val_tok[:4096].contiguous()
            source = "wikitext2_raw_v1_bytes_quick_prefix"
        else:
            source = "wikitext2_raw_v1_bytes"
    elif quick:
        train_tok, val_tok = make_synthetic_corpus(
            vocab_size=256, length=8192, seed=seed
        )
        source = "synthetic_quick_fallback"
    else:
        print(
            f"[corpus] Streaming Salesforce/wikitext (wikitext-2-raw-v1) -> {CACHE_PATH}",
            flush=True,
        )
        t0 = time.perf_counter()
        train_tok = _stream_wikitext2_split_bytes("train", TRAIN_TARGET_BYTES)
        val_tok = _stream_wikitext2_split_bytes("validation", VAL_TARGET_BYTES)
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            dir=str(CACHE_PATH.parent), prefix=".wt2_tmp_", suffix=".pt"
        )
        os.close(fd)
        try:
            torch.save({"train_tokens": train_tok, "val_tokens": val_tok}, tmp_name)
            os.replace(tmp_name, CACHE_PATH)
        finally:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
        print(
            f"[corpus] Cached WikiText-2 bytes ({len(train_tok)} train, {len(val_tok)} val) "
            f"in {time.perf_counter() - t0:.2f}s",
            flush=True,
        )
        source = "wikitext2_raw_v1_bytes"

    # Strict BOS=0 isolation check
    min_tr, max_tr = int(train_tok.min().item()), int(train_tok.max().item())
    min_va, max_va = int(val_tok.min().item()), int(val_tok.max().item())
    if min_tr < 1 or max_tr > 255 or min_va < 1 or max_va > 255:
        raise ValueError(
            f"Corpus token range must be in [1, 255]; got train=[{min_tr},{max_tr}], "
            f"val=[{min_va},{max_va}]."
        )

    corpus_info = {
        "source": source,
        "vocab_size": 256,
        "train_tokens": int(train_tok.numel()),
        "val_tokens": int(val_tok.numel()),
        "bos_reserved_token_id": 0,
        "token_min": min(min_tr, min_va),
        "token_max": max(max_tr, max_va),
        "cache_path": str(CACHE_PATH),
    }
    return train_tok, val_tok, corpus_info


# ---------------------------------------------------------------------------
# Training, Weight Geometry Audit & Exp 3C Positional/Token Probe
# ---------------------------------------------------------------------------


def _compute_init_attn_frob_norms(cfg: TrainConfig) -> dict[str, list[float]]:
    """Compute exact step-0 Frobenius norms of attention weights for ratio auditing."""
    set_deterministic(cfg.seed, cfg.num_threads)
    init_model = TinyCausalTransformer(cfg.model_cfg)
    norms: dict[str, list[float]] = {"wq": [], "wk": [], "wv": [], "wo": []}
    with torch.no_grad():
        for blk in init_model.blocks:
            norms["wq"].append(float(blk.attn.w_q.weight.detach().float().norm("fro").item()))
            norms["wk"].append(float(blk.attn.w_k.weight.detach().float().norm("fro").item()))
            norms["wv"].append(float(blk.attn.w_v.weight.detach().float().norm("fro").item()))
            norms["wo"].append(float(blk.attn.w_o.weight.detach().float().norm("fro").item()))
    del init_model
    return norms


def compute_weight_geometry(
    model: TinyCausalTransformer,
    init_norms: dict[str, list[float]],
    final_layer_metrics: list[dict[str, float]],
) -> dict[str, float]:
    """Audit post-training Frobenius norms, norm ratios, and spectral norms."""
    wq_frob, wk_frob, wv_frob, wo_frob = [], [], [], []
    wq_ratio, wk_ratio = [], []
    wq_spec, wk_spec, qk_prod, wov_spec = [], [], [], []

    with torch.no_grad():
        for l_idx, blk in enumerate(model.blocks):
            wq = blk.attn.w_q.weight.detach().to(torch.float64)
            wk = blk.attn.w_k.weight.detach().to(torch.float64)
            wv = blk.attn.w_v.weight.detach().to(torch.float64)
            wo = blk.attn.w_o.weight.detach().to(torch.float64)

            fq = float(wq.norm("fro").item())
            fk = float(wk.norm("fro").item())
            fv = float(wv.norm("fro").item())
            fo = float(wo.norm("fro").item())
            wq_frob.append(fq)
            wk_frob.append(fk)
            wv_frob.append(fv)
            wo_frob.append(fo)

            wq_ratio.append(fq / max(init_norms["wq"][l_idx], 1e-12))
            wk_ratio.append(fk / max(init_norms["wk"][l_idx], 1e-12))

            sq = float(torch.linalg.matrix_norm(wq, ord=2).item())
            sk = float(torch.linalg.matrix_norm(wk, ord=2).item())
            wq_spec.append(sq)
            wk_spec.append(sk)
            qk_prod.append(sq * sk)

            wov = (wo @ wv).to(torch.float64)
            wov_spec.append(float(torch.linalg.matrix_norm(wov, ord=2).item()))

    v_lmax_mean = float(
        np.mean([lm["v_lambda_max_real"] for lm in final_layer_metrics])
    )
    return {
        "wq_frobenius_norm_mean": float(np.mean(wq_frob)),
        "wk_frobenius_norm_mean": float(np.mean(wk_frob)),
        "wv_frobenius_norm_mean": float(np.mean(wv_frob)),
        "wo_frobenius_norm_mean": float(np.mean(wo_frob)),
        "wq_frobenius_norm_ratio": float(np.mean(wq_ratio)),
        "wk_frobenius_norm_ratio": float(np.mean(wk_ratio)),
        "wq_spectral_norm_mean": float(np.mean(wq_spec)),
        "wk_spectral_norm_mean": float(np.mean(wk_spec)),
        "qk_spectral_product_mean": float(np.mean(qk_prod)),
        "w_ov_spectral_norm_mean": float(np.mean(wov_spec)),
        "v_lambda_max_real_mean": v_lmax_mean,
    }


def _augment_trajectory_entry(entry: dict[str, Any]) -> dict[str, Any]:
    """Attach layer_max_metrics and explicit nullable lr to a trajectory entry."""
    layers = entry["layer_metrics"]
    sink1_vals = [float(lm["sink1_mean"]) for lm in layers]
    max_idx = int(np.argmax(sink1_vals))
    layer_max = {
        "max_layer_sink1": float(sink1_vals[max_idx]),
        "layer_of_max_sink1": max_idx,
        "max_layer_bos_norm_ratio": float(max(lm["bos_norm_ratio"] for lm in layers)),
        "max_layer_logit_gap_allrows": float(
            max(lm["logit_gap_allrows"] for lm in layers)
        ),
        "min_layer_rho_v_sink": float(min(lm["rho_v_sink"] for lm in layers)),
    }
    out = dict(entry)
    out["lr"] = float(entry["lr"]) if entry.get("lr") is not None else None
    out["layer_max_metrics"] = layer_max
    return out


def _format_token_repr(token_id: int) -> str:
    if token_id == 0:
        return "<BOS>"
    if token_id == 10:
        return "'\\n'"
    if token_id == 9:
        return "'\\t'"
    if token_id == 32:
        return "' '"
    if 33 <= token_id <= 126:
        return f"'{chr(token_id)}'"
    return f"0x{token_id:02x}"


def run_positional_token_probe(
    model: TinyCausalTransformer,
    val_tokens: Tensor,
    cfg: TrainConfig,
) -> dict[str, Any]:
    """Probe per-position column mass, strict-future mass, residual norm, and top sink tokens."""
    model.eval()
    eval_rng = torch.Generator(device="cpu").manual_seed(cfg.seed + 100003)
    n_batches = max(1, cfg.eval_batches)
    n_layers = model.cfg.n_layers
    T = cfg.seq_len

    col_mass_layer_acc = np.zeros((n_layers, T), dtype=np.float64)
    future_mass_acc = np.zeros(T - 1, dtype=np.float64)
    resid_norm_acc = np.zeros(T, dtype=np.float64)

    token_mass_sum: dict[int, float] = {}
    token_count: dict[int, int] = {}

    with torch.no_grad():
        for _ in range(n_batches):
            x, _ = sample_lm_batch(
                val_tokens,
                batch_size=cfg.batch_size,
                seq_len=T,
                rng=eval_rng,
                bos_token_id=cfg.bos_token_id,
            )
            _, diag = model(x, return_diagnostics=True)

            # Accumulate strict-future mass averaged across layers and heads per (b, j)
            batch_future_per_pos = np.zeros((cfg.batch_size, T - 1), dtype=np.float64)

            for l_idx in range(n_layers):
                attn = diag["attentions"][l_idx].to(torch.float64)  # (B, H, T, T)
                # Per-position causal-exposure normalized column mass c_j
                for j in range(T):
                    col_mass_layer_acc[l_idx, j] += float(attn[:, :, j:, j].mean().item())
                # Per-position strict-future incoming mass c_future_j (j in 0..T-2)
                for j in range(T - 1):
                    # Mean over i > j and heads -> shape (B,)
                    fm_b = attn[:, :, j + 1 :, j].mean(dim=(1, 2)).cpu().numpy()
                    batch_future_per_pos[:, j] += fm_b / float(n_layers)
                    future_mass_acc[j] += float(fm_b.mean()) / float(n_layers)

                # Per-position residual norm ratio
                h = diag["hidden_states"][l_idx + 1].to(torch.float64)  # (B, T, d)
                norms = h.norm(dim=-1)  # (B, T)
                med = norms.median(dim=-1, keepdim=True).values.clamp_min(1e-12)
                ratios = (norms / med).mean(dim=0).cpu().numpy()
                resid_norm_acc += ratios / float(n_layers)

            x_np = x.cpu().numpy()
            for b in range(cfg.batch_size):
                for j in range(T - 1):
                    tid = int(x_np[b, j])
                    token_mass_sum[tid] = token_mass_sum.get(tid, 0.0) + float(
                        batch_future_per_pos[b, j]
                    )
                    token_count[tid] = token_count.get(tid, 0) + 1

    col_mass_per_layer = (col_mass_layer_acc / float(n_batches)).tolist()
    col_mass_mean = (col_mass_layer_acc.mean(axis=0) / float(n_batches)).tolist()
    future_mass_mean = (future_mass_acc / float(n_batches)).tolist()
    resid_norm_mean = (resid_norm_acc / float(n_batches)).tolist()

    all_token_rows = [
        {
            "token_id": tid,
            "token_repr": _format_token_repr(tid),
            "mean_future_mass": float(token_mass_sum[tid] / token_count[tid]),
            "count": int(token_count[tid]),
        }
        for tid in token_mass_sum
    ]
    all_token_rows.sort(key=lambda r: (-r["mean_future_mass"], -r["count"], r["token_id"]))
    non_bos_rows = [r for r in all_token_rows if r["token_id"] != 0]

    return {
        "pos_col_mass_mean": col_mass_mean,
        "pos_col_mass_per_layer": col_mass_per_layer,
        "pos_future_mass_mean": future_mass_mean,
        "pos_resid_norm_ratio_mean": resid_norm_mean,
        "top_sink_tokens": all_token_rows[:10],
        "top_non_bos_sink_tokens": non_bos_rows[:10],
    }


def execute_training_run(
    run_id: str,
    experiment_group: str,
    cfg: TrainConfig,
    train_tokens: Tensor,
    val_tokens: Tensor,
    shared_canonical_baseline: bool = False,
    run_pos_probe: bool = False,
) -> tuple[dict[str, Any], Optional[dict[str, Any]]]:
    """Run one controlled training job, compute weight geometry, and release model."""
    print(
        f"[run] {run_id:<22s} | opt={cfg.optimizer_name:<5s} lr={cfg.lr:<6g} "
        f"wd={cfg.weight_decay:<5g} norm={cfg.model_cfg.norm_type:<12s} "
        f"qk_norm={str(cfg.model_cfg.qk_norm):<5s} beta={cfg.model_cfg.beta_scale:<4g} "
        f"bos={cfg.bos_token_id}",
        flush=True,
    )
    init_norms = _compute_init_attn_frob_norms(cfg)
    raw = train_tiny_transformer(cfg, train_tokens=train_tokens, val_tokens=val_tokens)
    model: TinyCausalTransformer = raw["model"]

    aug_traj = [_augment_trajectory_entry(e) for e in raw["trajectory"]]
    final_entry = aug_traj[-1]
    weight_geom = compute_weight_geometry(model, init_norms, final_entry["layer_metrics"])

    pos_probe: Optional[dict[str, Any]] = None
    if run_pos_probe:
        pos_probe = run_positional_token_probe(model, val_tokens, cfg)

    wall_sec = float(raw["wall_time_sec"])
    stripped = strip_model_for_json(raw)
    del model
    del raw
    gc.collect()

    fm = final_entry["mean_metrics"]
    print(
        f"      done in {wall_sec:5.1f}s | eval_loss={final_entry['eval_loss']:.3f} "
        f"sink1={fm['sink1_mean']:.3f} beta_std={fm['logit_spread_allrows']:.3f} "
        f"ent={fm['attn_entropy_mean']:.3f} erank_nb={fm['erank_non_bos']:.2f} "
        f"cos_nb={fm['cosine_non_bos_mean']:.3f} rho_v={fm['rho_v_sink']:.3f}",
        flush=True,
    )

    record = {
        "run_id": run_id,
        "experiment_group": experiment_group,
        "shared_canonical_baseline": shared_canonical_baseline,
        "train_config": stripped["config"],
        "wall_time_sec": wall_sec,
        "trajectory": aug_traj,
        "final": final_entry,
        "weight_geometry": weight_geom,
    }
    return record, pos_probe


# ---------------------------------------------------------------------------
# Analysis & Hypothesis Evaluation (Exp 3A, 3B, 3C, Summary)
# ---------------------------------------------------------------------------


def build_exp3a_analysis(runs_3a: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compute Exp 3A optimizer geometry comparisons and hypothesis verdicts."""
    wd_order = ["adamw_wd0.0", "adamw_wd0.01", "adamw_wd0.1"]
    wd_sweep = []
    for rid in wd_order:
        r = runs_3a[rid]
        fm = r["final"]["mean_metrics"]
        flm = r["final"]["layer_max_metrics"]
        wg = r["weight_geometry"]
        wd_sweep.append(
            {
                "run_id": rid,
                "weight_decay": float(r["train_config"]["weight_decay"]),
                "eval_loss": float(r["final"]["eval_loss"]),
                "sink1_mean": float(fm["sink1_mean"]),
                "max_layer_sink1": float(flm["max_layer_sink1"]),
                "logit_gap_allrows": float(fm["logit_gap_allrows"]),
                "logit_spread_allrows": float(fm["logit_spread_allrows"]),
                "bos_norm_ratio": float(fm["bos_norm_ratio"]),
                "wq_frobenius_norm_ratio": float(wg["wq_frobenius_norm_ratio"]),
            }
        )

    base = runs_3a["adamw_wd0.01"]
    muon = runs_3a["muon"]
    adamh = runs_3a["adamh"]
    sgd = runs_3a["sgd_m0.9"]
    wd0 = runs_3a["adamw_wd0.0"]

    bm = base["final"]["mean_metrics"]
    mm = muon["final"]["mean_metrics"]
    hm = adamh["final"]["mean_metrics"]
    sm = sgd["final"]["mean_metrics"]

    eps = 1e-12
    muon_vs_adamw = {
        "logit_gap_allrows_ratio": float(
            mm["logit_gap_allrows"] / max(bm["logit_gap_allrows"], eps)
        ),
        "logit_spread_allrows_ratio": float(mm["logit_spread_allrows"] / max(bm["logit_spread_allrows"], eps)),
        "qk_spectral_product_ratio": float(
            muon["weight_geometry"]["qk_spectral_product_mean"]
            / max(base["weight_geometry"]["qk_spectral_product_mean"], eps)
        ),
        "attn_entropy_delta": float(mm["attn_entropy_mean"] - bm["attn_entropy_mean"]),
        "sink1_delta": float(mm["sink1_mean"] - bm["sink1_mean"]),
        "eval_loss_delta": float(muon["final"]["eval_loss"] - base["final"]["eval_loss"]),
    }

    adamh_vs_adamw = {
        "wq_frobenius_norm_ratio": float(adamh["weight_geometry"]["wq_frobenius_norm_ratio"]),
        "wk_frobenius_norm_ratio": float(adamh["weight_geometry"]["wk_frobenius_norm_ratio"]),
        "sphere_lock_error": float(
            max(
                abs(adamh["weight_geometry"]["wq_frobenius_norm_ratio"] - 1.0),
                abs(adamh["weight_geometry"]["wk_frobenius_norm_ratio"] - 1.0),
            )
        ),
        "logit_gap_allrows_ratio": float(
            hm["logit_gap_allrows"] / max(bm["logit_gap_allrows"], eps)
        ),
        "logit_spread_allrows_ratio": float(hm["logit_spread_allrows"] / max(bm["logit_spread_allrows"], eps)),
        "sink1_delta": float(hm["sink1_mean"] - bm["sink1_mean"]),
        "rho_v_sink_adamh": float(hm["rho_v_sink"]),
        "rho_v_sink_adamw": float(bm["rho_v_sink"]),
        "erank_non_bos_delta": float(hm["erank_non_bos"] - bm["erank_non_bos"]),
        "eval_loss_delta": float(adamh["final"]["eval_loss"] - base["final"]["eval_loss"]),
    }

    # Loss-matched comparison for SGD vs AdamW
    sgd_final_loss = float(sgd["final"]["eval_loss"])
    matched_entry = base["trajectory"][0]
    for entry in base["trajectory"]:
        matched_entry = entry
        if float(entry["eval_loss"]) <= sgd_final_loss:
            break
    lm_m = matched_entry["mean_metrics"]
    sgd_vs_adamw = {
        "sgd_final_eval_loss": sgd_final_loss,
        "adamw_final_eval_loss": float(base["final"]["eval_loss"]),
        "sink1_delta_final": float(sm["sink1_mean"] - bm["sink1_mean"]),
        "channel_kurtosis_delta_final": float(
            sm["channel_kurtosis_all"] - bm["channel_kurtosis_all"]
        ),
        "bos_norm_ratio_delta_final": float(
            sm["bos_norm_ratio"] - bm["bos_norm_ratio"]
        ),
        "loss_matched_adamw_step": int(matched_entry["step"]),
        "loss_matched_adamw_eval_loss": float(matched_entry["eval_loss"]),
        "sink1_delta_loss_matched": float(sm["sink1_mean"] - lm_m["sink1_mean"]),
        "channel_kurtosis_delta_loss_matched": float(
            sm["channel_kurtosis_all"] - lm_m["channel_kurtosis_all"]
        ),
    }

    hypotheses = {
        "H3A_1_weight_decay": {
            "supported": bool(
                wd_sweep[2]["wq_frobenius_norm_ratio"] < wd_sweep[0]["wq_frobenius_norm_ratio"]
                and wd_sweep[2]["logit_gap_allrows"] < wd_sweep[0]["logit_gap_allrows"]
            ),
            "evidence": {
                "wd0.0_wq_frob_ratio": wd_sweep[0]["wq_frobenius_norm_ratio"],
                "wd0.1_wq_frob_ratio": wd_sweep[2]["wq_frobenius_norm_ratio"],
                "wd0.0_beta_max": wd_sweep[0]["logit_gap_allrows"],
                "wd0.1_beta_max": wd_sweep[2]["logit_gap_allrows"],
                "wd0.0_sink1": wd_sweep[0]["sink1_mean"],
                "wd0.1_sink1": wd_sweep[2]["sink1_mean"],
            },
        },
        "H3A_2_sgd_vs_adamw": {
            "supported": bool(
                sm["channel_kurtosis_all"] < bm["channel_kurtosis_all"]
                or sm["logit_spread_allrows"] < bm["logit_spread_allrows"]
            ),
            "evidence": sgd_vs_adamw,
        },
        "H3A_3_muon_logit_growth": {
            "supported": bool(
                muon_vs_adamw["logit_gap_allrows_ratio"] > 1.0
                or muon_vs_adamw["qk_spectral_product_ratio"] > 1.0
            ),
            "evidence": muon_vs_adamw,
        },
        "H3A_4_adamh_sphere": {
            "supported": bool(
                adamh_vs_adamw["sphere_lock_error"] < 1e-3
                and hm["logit_gap_allrows"] < wd0["final"]["mean_metrics"]["logit_gap_allrows"]
            ),
            "evidence": {
                **adamh_vs_adamw,
                "adamw_wd0.0_logit_gap_allrows": float(
                    wd0["final"]["mean_metrics"]["logit_gap_allrows"]
                ),
            },
        },
    }

    return {
        "comparisons": {
            "weight_decay_sweep": wd_sweep,
            "muon_vs_adamw": muon_vs_adamw,
            "adamh_vs_adamw": adamh_vs_adamw,
            "sgd_vs_adamw": sgd_vs_adamw,
        },
        "hypotheses": hypotheses,
    }


def build_exp3b_analysis(
    beta_values: list[float], runs_3b: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    """Compute Exp 3B beta-sweep Spearman correlations, QK-Norm capping, and decoupling."""
    beta_ids = [f"beta_{b}" for b in beta_values]
    corr_metrics = [
        "logit_spread_allrows",
        "logit_gap_allrows",
        "attn_entropy_mean",
        "attn_ipr_mean",
        "erank_non_bos",
        "cosine_non_bos_mean",
        "sink1_mean",
    ]
    corrs: dict[str, Any] = {}
    for mkey in corr_metrics:
        ys = [float(runs_3b[rid]["final"]["mean_metrics"][mkey]) for rid in beta_ids]
        corrs[mkey] = safe_spearman(beta_values, ys)
    corrs["eval_loss"] = safe_spearman(
        beta_values, [float(runs_3b[rid]["final"]["eval_loss"]) for rid in beta_ids]
    )

    qk_comp = []
    for b, rid in zip(beta_values, beta_ids):
        qk_prod = float(runs_3b[rid]["weight_geometry"]["qk_spectral_product_mean"])
        qk_comp.append(
            {
                "beta_scale": float(b),
                "qk_spectral_product_mean": qk_prod,
                "beta_times_qk_spectral_product": float(b * qk_prod),
                "logit_spread_allrows": float(runs_3b[rid]["final"]["mean_metrics"]["logit_spread_allrows"]),
            }
        )
    corrs["qk_compensation_index"] = qk_comp

    base = runs_3b["beta_1.0"]
    qkn = runs_3b["pre_ln_qknorm"]
    olmo2 = runs_3b["post_rmsnorm_qknorm"]
    bm = base["final"]["mean_metrics"]
    qm = qkn["final"]["mean_metrics"]
    om = olmo2["final"]["mean_metrics"]
    eps = 1e-12

    qknorm_comp = {
        "qknorm_beta_cap_ratio": float(
            qm["logit_gap_allrows"] / max(bm["logit_gap_allrows"], eps)
        ),
        "qknorm_beta_std_ratio": float(qm["logit_spread_allrows"] / max(bm["logit_spread_allrows"], eps)),
        "qknorm_sink1_ratio": float(qm["sink1_mean"] / max(bm["sink1_mean"], eps)),
        "qknorm_eval_loss_delta": float(qkn["final"]["eval_loss"] - base["final"]["eval_loss"]),
        "olmo2_beta_cap_ratio": float(
            om["logit_gap_allrows"] / max(bm["logit_gap_allrows"], eps)
        ),
        "olmo2_sink1_ratio": float(om["sink1_mean"] / max(bm["sink1_mean"], eps)),
        "olmo2_bos_norm_ratio_delta": float(om["bos_norm_ratio"] - bm["bos_norm_ratio"]),
        "olmo2_erank_non_bos_delta": float(om["erank_non_bos"] - bm["erank_non_bos"]),
        "olmo2_eval_loss_delta": float(olmo2["final"]["eval_loss"] - base["final"]["eval_loss"]),
    }

    all_3b_runs = list(runs_3b.values())
    s1 = [float(r["final"]["mean_metrics"]["sink1_mean"]) for r in all_3b_runs]
    cos_nb = [float(r["final"]["mean_metrics"]["cosine_non_bos_mean"]) for r in all_3b_runs]
    er_nb = [float(r["final"]["mean_metrics"]["erank_non_bos"]) for r in all_3b_runs]
    rhov = [float(r["final"]["mean_metrics"]["rho_v_sink"]) for r in all_3b_runs]
    decoupling = {
        "sink1_vs_cosine_non_bos": safe_spearman(s1, cos_nb),
        "sink1_vs_erank_non_bos": safe_spearman(s1, er_nb),
        "sink1_vs_rho_v_sink": safe_spearman(s1, rhov),
    }

    hypotheses = {
        "H3B_1_beta_rank_vs_entropy": {
            "supported": bool(
                corrs["logit_spread_allrows"]["rho"] > 0.5 and corrs["attn_entropy_mean"]["rho"] < -0.5
            ),
            "evidence": {
                "logit_spread_allrows_spearman": corrs["logit_spread_allrows"],
                "attn_entropy_spearman": corrs["attn_entropy_mean"],
                "erank_non_bos_spearman": corrs["erank_non_bos"],
                "cosine_non_bos_spearman": corrs["cosine_non_bos_mean"],
            },
        },
        "H3B_2_qknorm_and_post_rmsnorm": {
            "supported": bool(
                qknorm_comp["qknorm_beta_cap_ratio"] < 1.0
                or qknorm_comp["olmo2_sink1_ratio"] < 1.0
            ),
            "evidence": qknorm_comp,
        },
        "H3B_3_sink_clustering_decoupling": {
            "supported": bool(
                abs(decoupling["sink1_vs_cosine_non_bos"]["rho"]) < 0.7
                and max(
                    float(r["final"]["mean_metrics"]["cosine_to_bos_mean"])
                    for r in all_3b_runs
                )
                < 0.8
            ),
            "evidence": decoupling,
        },
    }

    return {
        "beta_sweep_correlations": corrs,
        "qknorm_and_olmo2_comparisons": qknorm_comp,
        "sink_clustering_decoupling": decoupling,
        "hypotheses": hypotheses,
    }


def build_exp3c_analysis(
    runs_3c: dict[str, dict[str, Any]],
    pos_probes: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compute Exp 3C without_bos - with_bos deltas and hypothesis verdicts."""
    wb = runs_3c["with_bos"]
    nb = runs_3c["without_bos"]
    wbm = wb["final"]["mean_metrics"]
    nbm = nb["final"]["mean_metrics"]

    metric_keys = [
        "sink1_mean",
        "sink1_frac_heads",
        "general_sink_herfindahl",
        "general_sink_top1_non_bos",
        "general_sink_top3_mass",
        "secondary_sink_max_non_bos",
        "bos_norm_ratio",
        "erank_all",
        "erank_non_bos",
        "cosine_non_bos_mean",
        "cosine_to_bos_mean",
        "rho_v_sink",
        "frac_nop_heads",
        "attn_entropy_mean",
        "attn_entropy_non_bos",
    ]
    deltas: dict[str, float] = {
        "eval_loss": float(nb["final"]["eval_loss"] - wb["final"]["eval_loss"]),
    }
    for k in metric_keys:
        deltas[k] = float(nbm[k] - wbm[k])
    wb_gap = float(wbm["erank_non_bos"] - wbm["erank_all"])
    nb_gap = float(nbm["erank_non_bos"] - nbm["erank_all"])
    deltas["erank_gap_non_bos_minus_all"] = float(nb_gap - wb_gap)

    hypotheses = {
        "H3C_1_positional_vs_bos_sink": {
            "supported": bool(deltas["sink1_mean"] < 0.0),
            "evidence": {
                "with_bos_sink1": float(wbm["sink1_mean"]),
                "without_bos_sink1": float(nbm["sink1_mean"]),
                "delta_sink1": deltas["sink1_mean"],
                "with_bos_pos0_future_mass": float(
                    pos_probes["with_bos"]["pos_future_mass_mean"][0]
                ),
                "without_bos_pos0_future_mass": float(
                    pos_probes["without_bos"]["pos_future_mass_mean"][0]
                ),
            },
        },
        "H3C_2_secondary_sink_redistribution": {
            "supported": bool(
                deltas["secondary_sink_max_non_bos"] > 0.0
                or deltas["general_sink_top1_non_bos"] > 0.0
            ),
            "evidence": {
                "delta_secondary_sink_max_non_bos": deltas["secondary_sink_max_non_bos"],
                "delta_general_sink_top1_non_bos": deltas["general_sink_top1_non_bos"],
                "delta_general_sink_herfindahl": deltas["general_sink_herfindahl"],
                "without_bos_top3_tokens": pos_probes["without_bos"]["top_sink_tokens"][:3],
            },
        },
        "H3C_3_bos_outlier_vs_non_bos_geometry": {
            "supported": bool(abs(deltas["bos_norm_ratio"]) > abs(deltas["cosine_non_bos_mean"])),
            "evidence": {
                "delta_bos_norm_ratio": deltas["bos_norm_ratio"],
                "with_bos_erank_gap": wb_gap,
                "without_bos_erank_gap": nb_gap,
                "delta_erank_non_bos": deltas["erank_non_bos"],
                "delta_cosine_non_bos_mean": deltas["cosine_non_bos_mean"],
            },
        },
    }
    return {
        "deltas_without_minus_with_bos": deltas,
        "hypotheses": hypotheses,
    }


def build_run_table_row(
    run_id: str, experiments: list[str], rec: dict[str, Any]
) -> dict[str, Any]:
    tc = rec["train_config"]
    mc = tc["model_cfg"]
    fm = rec["final"]["mean_metrics"]
    flm = rec["final"]["layer_max_metrics"]
    wg = rec["weight_geometry"]
    return {
        "run_id": run_id,
        "experiments": experiments,
        "optimizer": str(tc["optimizer_name"]),
        "lr": float(tc["lr"]),
        "weight_decay": float(tc["weight_decay"]),
        "norm_type": str(mc["norm_type"]),
        "qk_norm": bool(mc["qk_norm"]),
        "beta_scale": float(mc["beta_scale"]),
        "bos_enabled": tc["bos_token_id"] is not None,
        "final_eval_loss": float(rec["final"]["eval_loss"]),
        "final_eval_ppl": float(rec["final"]["eval_ppl"]),
        "mean_sink1": float(fm["sink1_mean"]),
        "max_layer_sink1": float(flm["max_layer_sink1"]),
        "mean_general_sink_herfindahl": float(fm["general_sink_herfindahl"]),
        "mean_secondary_sink_max_non_bos": float(fm["secondary_sink_max_non_bos"]),
        "mean_rho_v_sink": float(fm["rho_v_sink"]),
        "mean_frac_nop_heads": float(fm["frac_nop_heads"]),
        "mean_frac_broadcast_heads": float(fm["frac_broadcast_heads"]),
        "mean_logit_spread_allrows": float(fm["logit_spread_allrows"]),
        "mean_logit_gap_allrows": float(fm["logit_gap_allrows"]),
        "mean_attn_entropy": float(fm["attn_entropy_mean"]),
        "mean_attn_entropy_non_bos": float(fm["attn_entropy_non_bos"]),
        "mean_erank_all": float(fm["erank_all"]),
        "mean_erank_non_bos": float(fm["erank_non_bos"]),
        "mean_cosine_non_bos": float(fm["cosine_non_bos_mean"]),
        "mean_cosine_to_bos": float(fm["cosine_to_bos_mean"]),
        "max_layer_bos_norm_ratio": float(flm["max_layer_bos_norm_ratio"]),
        "wq_frobenius_norm_ratio": float(wg["wq_frobenius_norm_ratio"]),
        "qk_spectral_product_mean": float(wg["qk_spectral_product_mean"]),
    }


# ---------------------------------------------------------------------------
# Publication Figure Generators (4 x PNGs)
# ---------------------------------------------------------------------------


def plot_exp3a_optimizers(runs_3a: dict[str, dict[str, Any]], out_path: Path) -> None:
    """Figure 1: Exp 3A optimizer geometry & weight decay comparison (2x2)."""
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0))
    ax_loss, ax_beta, ax_sink, ax_geom = axes.flat

    order = ["adamw_wd0.01", "adamw_wd0.1", "adamw_wd0.0", "sgd_m0.9", "muon", "adamh"]

    for rid in order:
        st = EXP3A_STYLE[rid]
        traj = runs_3a[rid]["trajectory"]
        steps = [e["step"] for e in traj]
        losses = [e["eval_loss"] for e in traj]
        betas = [e["mean_metrics"]["logit_gap_allrows"] for e in traj]
        sinks = [e["mean_metrics"]["sink1_mean"] for e in traj]

        kw = dict(
            label=st["label"],
            color=st["color"],
            marker=st["marker"],
            linestyle=st["ls"],
            linewidth=1.9,
            markersize=5,
        )
        ax_loss.plot(steps, losses, **kw)
        ax_beta.plot(steps, betas, **kw)
        ax_sink.plot(steps, sinks, **kw)

    ax_loss.set_title("(A) Validation Loss Trajectory")
    ax_loss.set_xlabel("Training Step")
    ax_loss.set_ylabel("Validation Cross-Entropy Loss")
    ax_loss.legend(frameon=True, facecolor="white", framealpha=0.88, loc="upper right")

    ax_beta.set_title(r"(B) Attention Logit Scale ($\beta_{\mathrm{eff,max}}$) Trajectory")
    ax_beta.set_xlabel("Training Step")
    ax_beta.set_ylabel(r"Mean $\beta_{\mathrm{eff,max}}$ (Max Pre-Softmax Logit)")
    all_b = [
        e["mean_metrics"]["logit_gap_allrows"]
        for rid in order
        for e in runs_3a[rid]["trajectory"]
    ]
    if max(all_b) > 5.0 * max(min(all_b), 0.1):
        ax_beta.set_yscale("log")

    ax_sink.set_title(r"(C) First-Token Attention Sink ($\mathrm{Sink}_1$) Trajectory")
    ax_sink.set_xlabel("Training Step")
    ax_sink.set_ylabel(r"Mean $\mathrm{Sink}_1$ Mass")
    ax_sink.axhline(0.3, color=PALETTE["slate"], linestyle="--", linewidth=1.2, alpha=0.8)
    ax_sink.text(
        0.02,
        0.308,
        "Sink threshold (0.30)",
        transform=ax_sink.get_yaxis_transform(),
        fontsize=8,
        color=PALETTE["slate"],
    )

    # Panel (D): Grouped bar chart of W_Q Frobenius norm ratio & BOS norm ratio
    x = np.arange(len(order))
    width = 0.36
    wq_ratios = [runs_3a[rid]["weight_geometry"]["wq_frobenius_norm_ratio"] for rid in order]
    bos_ratios = [
        runs_3a[rid]["final"]["layer_max_metrics"]["max_layer_bos_norm_ratio"]
        for rid in order
    ]
    rho_vs = [runs_3a[rid]["final"]["mean_metrics"]["rho_v_sink"] for rid in order]
    short_labels = ["AdamW\n0.01", "AdamW\n0.1", "AdamW\n0.0", "SGD\nm=0.9", "Muon", "AdamH"]

    b1 = ax_geom.bar(
        x - width / 2,
        wq_ratios,
        width,
        color=PALETTE["blue"],
        alpha=0.9,
        label=r"$\|W_Q\|_F / \|W_{Q,0}\|_F$",
    )
    b2 = ax_geom.bar(
        x + width / 2,
        bos_ratios,
        width,
        color=PALETTE["vermilion"],
        alpha=0.85,
        label=r"Max-Layer BOS Norm Ratio",
    )
    ax_geom.axhline(1.0, color=PALETTE["slate"], linestyle="--", linewidth=1.1, alpha=0.8)
    for idx, (rect1, rect2, rv) in enumerate(zip(b1, b2, rho_vs)):
        top_y = max(rect1.get_height(), rect2.get_height())
        ax_geom.text(
            x[idx],
            top_y + 0.04 * max(max(wq_ratios), max(bos_ratios), 1.0),
            f"$\\rho_V$={rv:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.8,
            color=PALETTE["slate"],
        )
    ax_geom.set_title("(D) Final Weight & Residual Geometry Audit")
    ax_geom.set_xticks(x)
    ax_geom.set_xticklabels(short_labels)
    ax_geom.set_ylabel("Ratio (Relative to Init / Non-BOS Median)")
    ax_geom.set_ylim(0, max(max(wq_ratios), max(bos_ratios), 1.2) * 1.22)
    ax_geom.legend(frameon=True, facecolor="white", framealpha=0.88, loc="upper right")

    fig.suptitle(
        "Exp 3A: Optimizer Geometry & Weight Decay Control Over SDPA Dynamics",
        fontsize=13,
        fontweight="bold",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_exp3b_beta_qknorm(
    beta_values: list[float],
    runs_3b: dict[str, dict[str, Any]],
    analysis_3b: dict[str, Any],
    out_path: Path,
) -> None:
    """Figure 2: Exp 3B training-time beta_scale & QK-Norm/Post-RMSNorm sweep (2x2)."""
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0))
    ax_a, ax_b, ax_c, ax_d = axes.flat

    beta_ids = [f"beta_{b}" for b in beta_values]
    b_std = [runs_3b[rid]["final"]["mean_metrics"]["logit_spread_allrows"] for rid in beta_ids]
    ent = [runs_3b[rid]["final"]["mean_metrics"]["attn_entropy_mean"] for rid in beta_ids]
    er_nb = [runs_3b[rid]["final"]["mean_metrics"]["erank_non_bos"] for rid in beta_ids]
    cos_nb = [runs_3b[rid]["final"]["mean_metrics"]["cosine_non_bos_mean"] for rid in beta_ids]
    s1 = [runs_3b[rid]["final"]["mean_metrics"]["sink1_mean"] for rid in beta_ids]
    sec = [runs_3b[rid]["final"]["mean_metrics"]["secondary_sink_max_non_bos"] for rid in beta_ids]
    rv = [runs_3b[rid]["final"]["mean_metrics"]["rho_v_sink"] for rid in beta_ids]

    qkn_m = runs_3b["pre_ln_qknorm"]["final"]["mean_metrics"]
    olmo_m = runs_3b["post_rmsnorm_qknorm"]["final"]["mean_metrics"]

    # Panel (A): logit_spread_allrows (left) & attn_entropy_mean (right)
    ax_a2 = ax_a.twinx()
    ax_a2.spines["top"].set_visible(False)
    ax_a2.spines["right"].set_visible(True)
    l1 = ax_a.plot(
        beta_values, b_std, "-o", color=PALETTE["blue"], linewidth=2.0, label=r"$\beta_{\mathrm{eff,std}}$ (Pre-LN)"
    )
    l2 = ax_a2.plot(
        beta_values, ent, "--s", color=PALETTE["vermilion"], linewidth=2.0, label="Attn Entropy (Pre-LN)"
    )
    s_qkn = ax_a.scatter(
        [1.0], [qkn_m["logit_spread_allrows"]], marker="*", s=160, color=PALETTE["teal"], zorder=6,
        label=r"Pre-LN+QK-Norm ($\beta_{\mathrm{eff}}$)"
    )
    s_olmo = ax_a.scatter(
        [1.0], [olmo_m["logit_spread_allrows"]], marker="p", s=110, color=PALETTE["amber"], zorder=6,
        label=r"Post-RMS+QK-Norm ($\beta_{\mathrm{eff}}$)"
    )
    ax_a2.scatter([1.0], [qkn_m["attn_entropy_mean"]], marker="*", s=120, color=PALETTE["teal"], edgecolor="black", zorder=6)
    ax_a2.scatter([1.0], [olmo_m["attn_entropy_mean"]], marker="p", s=95, color=PALETTE["amber"], edgecolor="black", zorder=6)
    ax_a.set_xscale("log", base=2)
    ax_a.set_xticks(beta_values)
    ax_a.set_xticklabels([str(b) for b in beta_values])
    ax_a.set_xlabel(r"Training SDPA Inverse-Temperature Scale ($\beta_{\mathrm{scale}}$)")
    ax_a.set_ylabel(r"Effective Temp. $\beta_{\mathrm{eff,std}}$", color=PALETTE["blue"])
    ax_a2.set_ylabel("Mean Attention Entropy (nats)", color=PALETTE["vermilion"])
    ax_a.set_title(r"(A) Effective Temperature & Entropy vs. $\beta_{\mathrm{scale}}$")
    handles_a = l1 + l2 + [s_qkn, s_olmo]
    ax_a.legend(handles_a, [h.get_label() for h in handles_a], fontsize=7.8, loc="upper left", frameon=True, facecolor="white")

    # Panel (B): erank_non_bos (left) & cosine_non_bos_mean (right)
    ax_b2 = ax_b.twinx()
    ax_b2.spines["top"].set_visible(False)
    ax_b2.spines["right"].set_visible(True)
    l3 = ax_b.plot(
        beta_values, er_nb, "-o", color=PALETTE["teal"], linewidth=2.0, label=r"$\mathrm{eRank}_{\mathrm{non-BOS}}$"
    )
    l4 = ax_b2.plot(
        beta_values, cos_nb, "--D", color=PALETTE["purple"], linewidth=2.0, label=r"$\overline{\cos}_{\mathrm{non-BOS}}$"
    )
    ax_b.scatter([1.0], [qkn_m["erank_non_bos"]], marker="*", s=160, color=PALETTE["teal"], edgecolor="black", zorder=6)
    ax_b.scatter([1.0], [olmo_m["erank_non_bos"]], marker="p", s=110, color=PALETTE["amber"], edgecolor="black", zorder=6)
    ax_b2.scatter([1.0], [qkn_m["cosine_non_bos_mean"]], marker="*", s=120, color=PALETTE["purple"], edgecolor="black", zorder=6)
    ax_b2.scatter([1.0], [olmo_m["cosine_non_bos_mean"]], marker="p", s=95, color=PALETTE["vermilion"], edgecolor="black", zorder=6)
    ax_b.set_xscale("log", base=2)
    ax_b.set_xticks(beta_values)
    ax_b.set_xticklabels([str(b) for b in beta_values])
    ax_b.set_xlabel(r"Training SDPA Inverse-Temperature Scale ($\beta_{\mathrm{scale}}$)")
    ax_b.set_ylabel(r"Non-BOS Effective Rank ($\mathrm{eRank}$)", color=PALETTE["teal"])
    ax_b2.set_ylabel(r"Non-BOS Mean Cosine Similarity", color=PALETTE["purple"])
    rho_er = analysis_3b["beta_sweep_correlations"]["erank_non_bos"]["rho"]
    rho_cs = analysis_3b["beta_sweep_correlations"]["cosine_non_bos_mean"]["rho"]
    ax_b.set_title(
        f"(B) Residual Geometry vs. $\\beta$ ($\\rho_{{\\mathrm{{eRank}}}}$={rho_er:+.2f}, $\\rho_{{\\cos}}$={rho_cs:+.2f})"
    )
    handles_b = l3 + l4
    ax_b.legend(handles_b, [h.get_label() for h in handles_b], fontsize=8.2, loc="best", frameon=True, facecolor="white")

    # Panel (C): sink1, secondary_sink_max_non_bos, rho_v_sink
    ax_c.plot(beta_values, s1, "-o", color=PALETTE["blue"], linewidth=2.0, label=r"$\mathrm{Sink}_1$ (pos 0)")
    ax_c.plot(beta_values, sec, "--^", color=PALETTE["amber"], linewidth=2.0, label="Secondary Sink (max non-BOS)")
    ax_c.plot(beta_values, rv, ":s", color=PALETTE["vermilion"], linewidth=2.0, label=r"Value Ratio $\rho_V$")
    ax_c.scatter([1.0], [qkn_m["sink1_mean"]], marker="*", s=160, color=PALETTE["teal"], zorder=6, label="Pre-LN+QK-Norm")
    ax_c.scatter([1.0], [olmo_m["sink1_mean"]], marker="p", s=110, color=PALETTE["purple"], zorder=6, label="Post-RMS+QK-Norm")
    ax_c.axhline(0.5, color=PALETTE["slate"], linestyle="--", linewidth=1.1, alpha=0.75)
    ax_c.text(0.26, 0.515, r"NOP cutoff ($\rho_V=0.5$)", fontsize=8, color=PALETTE["slate"])
    ax_c.set_xscale("log", base=2)
    ax_c.set_xticks(beta_values)
    ax_c.set_xticklabels([str(b) for b in beta_values])
    ax_c.set_xlabel(r"Training SDPA Inverse-Temperature Scale ($\beta_{\mathrm{scale}}$)")
    ax_c.set_ylabel("Metric Value")
    ax_c.set_title(r"(C) Sinks & Value-Transport Ratio ($\rho_V$) vs. $\beta_{\mathrm{scale}}$")
    ax_c.legend(fontsize=7.8, loc="best", frameon=True, facecolor="white")

    # Panel (D): Layer-wise depth profiles across 4 key regimes
    depth_configs = [
        ("beta_1.0", "Pre-LN (beta=1.0)", PALETTE["blue"], "o", "-"),
        ("beta_4.0", "Pre-LN (beta=4.0)", PALETTE["sky"], "^", "--"),
        ("pre_ln_qknorm", "Pre-LN + QK-Norm", PALETTE["teal"], "*", "-."),
        ("post_rmsnorm_qknorm", "Post-RMSNorm + QK-Norm", PALETTE["vermilion"], "p", "-"),
    ]
    ax_d2 = ax_d.twinx()
    ax_d2.spines["top"].set_visible(False)
    ax_d2.spines["right"].set_visible(True)
    for rid, lbl, col, mk, ls in depth_configs:
        lms = runs_3b[rid]["final"]["layer_metrics"]
        layers = [lm["layer"] for lm in lms]
        s1_l = [lm["sink1_mean"] for lm in lms]
        bn_l = [lm["bos_norm_ratio"] for lm in lms]
        ax_d.plot(layers, s1_l, marker=mk, color=col, linestyle=ls, linewidth=1.9, label=lbl)
        ax_d2.plot(layers, bn_l, marker=mk, color=col, linestyle=":", linewidth=1.2, alpha=0.55)
    ax_d.set_xlabel("Transformer Layer Index")
    ax_d.set_ylabel(r"Layer $\mathrm{Sink}_1$ (solid/dashed)")
    ax_d2.set_ylabel("BOS Norm Ratio (dotted)", color=PALETTE["slate"])
    ax_d.set_title("(D) Layer-Wise Sink & BOS Norm Profiles")
    ax_d.legend(fontsize=8.0, loc="upper left", frameon=True, facecolor="white")

    fig.suptitle(
        r"Exp 3B: Training-Time SDPA Temperature $\beta$ & QK-Norm / Post-RMSNorm Sweep",
        fontsize=13,
        fontweight="bold",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_exp3c_bos_ablation(
    runs_3c: dict[str, dict[str, Any]],
    pos_probes: dict[str, dict[str, Any]],
    out_path: Path,
) -> None:
    """Figure 3: Exp 3C BOS token ablation vs general/secondary sinks (2x2)."""
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0))
    ax_pos, ax_traj, ax_geom, ax_tok = axes.flat

    wb_col = PALETTE["blue"]
    nb_col = PALETTE["vermilion"]

    # Panel (A): Strict-future incoming mass c_future_j across positions
    fm_wb = pos_probes["with_bos"]["pos_future_mass_mean"]
    fm_nb = pos_probes["without_bos"]["pos_future_mass_mean"]
    pos_idx = np.arange(len(fm_wb))
    ax_pos.plot(pos_idx, fm_wb, "-o", markersize=3.5, color=wb_col, linewidth=1.8, label="With BOS (pos 0 = <BOS>)")
    ax_pos.plot(pos_idx, fm_nb, "--s", markersize=3.5, color=nb_col, linewidth=1.8, label="Without BOS (variable pos 0)")
    ax_pos.set_xlabel("Key Position $j$")
    ax_pos.set_ylabel(r"Strict-Future Incoming Mass $c^{\mathrm{future}}_j$")
    ax_pos.set_title("(A) Positional Sink Distribution Across Sequence")
    ax_pos.legend(fontsize=8.3, loc="upper right", frameon=True, facecolor="white")

    # Zoom inset for j in [0, min(15, len-1)]
    zoom_k = min(16, len(fm_wb))
    ax_ins = ax_pos.inset_axes([0.42, 0.36, 0.54, 0.42])
    ax_ins.plot(pos_idx[:zoom_k], fm_wb[:zoom_k], "-o", markersize=3.5, color=wb_col, linewidth=1.5)
    ax_ins.plot(pos_idx[:zoom_k], fm_nb[:zoom_k], "--s", markersize=3.5, color=nb_col, linewidth=1.5)
    ax_ins.set_title(f"Zoom $j \\in [0, {zoom_k - 1}]$", fontsize=8)
    ax_ins.tick_params(labelsize=7.5)
    ax_ins.grid(True, alpha=0.25, linestyle="--")

    # Panel (B): Training trajectory of sink1 vs secondary_sink_max_non_bos
    for rid, col, lbl in (
        ("with_bos", wb_col, "With BOS"),
        ("without_bos", nb_col, "Without BOS"),
    ):
        traj = runs_3c[rid]["trajectory"]
        steps = [e["step"] for e in traj]
        s1 = [e["mean_metrics"]["sink1_mean"] for e in traj]
        sec = [e["mean_metrics"]["secondary_sink_max_non_bos"] for e in traj]
        herf = runs_3c[rid]["final"]["mean_metrics"]["general_sink_herfindahl"]
        ax_traj.plot(steps, s1, "-o", markersize=4.5, color=col, linewidth=1.9, label=f"{lbl}: Sink1 (H={herf:.3f})")
        ax_traj.plot(steps, sec, "--^", markersize=4.5, color=col, linewidth=1.6, alpha=0.8, label=f"{lbl}: Secondary non-BOS")
    ax_traj.set_xlabel("Training Step")
    ax_traj.set_ylabel("Attention Sink Mass")
    ax_traj.set_title("(B) First-Token vs. Secondary Non-BOS Sinks")
    ax_traj.legend(fontsize=7.8, loc="best", frameon=True, facecolor="white")

    # Panel (C): Decoupled residual geometry grouped bars
    wbm = runs_3c["with_bos"]["final"]["mean_metrics"]
    nbm = runs_3c["without_bos"]["final"]["mean_metrics"]
    metrics_c = [
        ("erank_all", r"$\mathrm{eRank}_{\mathrm{all}}$"),
        ("erank_non_bos", r"$\mathrm{eRank}_{\mathrm{non-BOS}}$"),
        ("bos_norm_ratio", "BOS Norm\nRatio"),
        ("cosine_non_bos_mean", r"$\overline{\cos}_{\mathrm{non-BOS}}$"),
    ]
    x = np.arange(len(metrics_c))
    w = 0.35
    wb_vals = [wbm[k] for k, _ in metrics_c]
    nb_vals = [nbm[k] for k, _ in metrics_c]
    r1 = ax_geom.bar(x - w / 2, wb_vals, w, color=wb_col, alpha=0.9, label="With BOS")
    r2 = ax_geom.bar(x + w / 2, nb_vals, w, color=nb_col, alpha=0.85, label="Without BOS")
    for rect in list(r1) + list(r2):
        h = rect.get_height()
        ax_geom.text(
            rect.get_x() + rect.get_width() / 2.0,
            h + 0.02 * max(max(wb_vals), max(nb_vals), 1.0),
            f"{h:.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax_geom.set_xticks(x)
    ax_geom.set_xticklabels([lbl for _, lbl in metrics_c])
    ax_geom.set_ylabel("Metric Value")
    ax_geom.set_ylim(0, max(max(wb_vals), max(nb_vals), 1.0) * 1.2)
    ax_geom.set_title("(C) Decoupled Residual Geometry (BOS Outlier Audit)")
    ax_geom.legend(fontsize=8.5, loc="upper right", frameon=True, facecolor="white")

    # Panel (D): Top-8 sink tokens by strict-future incoming mass
    top_wb = pos_probes["with_bos"]["top_sink_tokens"][:4]
    top_nb = pos_probes["without_bos"]["top_sink_tokens"][:4]
    combined = [("WB: " + r["token_repr"] + f" (n={r['count']})", r["mean_future_mass"], wb_col) for r in top_wb]
    combined += [("NoBOS: " + r["token_repr"] + f" (n={r['count']})", r["mean_future_mass"], nb_col) for r in top_nb]
    combined.reverse()
    y_pos = np.arange(len(combined))
    vals_d = [c[1] for c in combined]
    cols_d = [c[2] for c in combined]
    lbls_d = [c[0] for c in combined]
    bars_d = ax_tok.barh(y_pos, vals_d, color=cols_d, alpha=0.88)
    for bar, v in zip(bars_d, vals_d):
        ax_tok.text(
            v + 0.015 * max(vals_d + [0.05]),
            bar.get_y() + bar.get_height() / 2.0,
            f"{v:.3f}",
            va="center",
            fontsize=8,
        )
    ax_tok.set_yticks(y_pos)
    ax_tok.set_yticklabels(lbls_d, fontsize=8.2)
    ax_tok.set_xlabel(r"Mean Strict-Future Incoming Mass $c^{\mathrm{future}}(w)$")
    ax_tok.set_xlim(0, max(vals_d + [0.05]) * 1.25)
    ax_tok.set_title("(D) Top-4 Sink Tokens: With BOS vs. Without BOS")

    fig.suptitle(
        "Exp 3C: BOS Token Ablation — First-Token vs. General/Secondary Sinks",
        fontsize=13,
        fontweight="bold",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_phase_synthesis(
    run_table: list[dict[str, Any]],
    beta_values: list[float],
    phase_corrs: dict[str, Any],
    out_path: Path,
) -> None:
    """Figure 4: Suite 3 theory vs. empirics phase diagram across all 13 runs (2x2)."""
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 9.6))
    ax_a, ax_b, ax_c, ax_d = axes.flat

    row_by_id = {r["run_id"]: r for r in run_table}

    def _group_color(rid: str) -> tuple[str, str]:
        if rid == "adamw_wd0.01":
            return PALETTE["blue"], "Canonical (AdamW)"
        if rid in ("adamw_wd0.1", "adamw_wd0.0", "sgd_m0.9", "muon", "adamh"):
            return PALETTE["amber"], "Exp 3A: Optimizers"
        if rid.startswith("beta_"):
            return PALETTE["sky"], r"Exp 3B: $\beta$ Sweep"
        if rid in ("pre_ln_qknorm", "post_rmsnorm_qknorm"):
            return PALETTE["teal"], "Exp 3B: QK-Norm / OLMo-2"
        return PALETTE["vermilion"], "Exp 3C: Without BOS"

    short_name = {
        "adamw_wd0.01": "base",
        "adamw_wd0.1": "wd0.1",
        "adamw_wd0.0": "wd0.0",
        "sgd_m0.9": "sgd",
        "muon": "muon",
        "adamh": "adamh",
        "beta_0.25": "b0.25",
        "beta_0.5": "b0.5",
        "beta_2.0": "b2.0",
        "beta_4.0": "b4.0",
        "pre_ln_qknorm": "qknorm",
        "post_rmsnorm_qknorm": "olmo2",
        "without_bos": "no_bos",
    }

    # Panel (A): (logit_spread_allrows, attn_entropy_mean), size proportional to erank_non_bos
    seen_labels: set[str] = set()
    er_vals = [r["mean_erank_non_bos"] for r in run_table]
    er_min, er_max = min(er_vals), max(er_vals)
    for r in run_table:
        col, glbl = _group_color(r["run_id"])
        norm_sz = (r["mean_erank_non_bos"] - er_min) / max(er_max - er_min, 1e-6)
        sz = 55.0 + 145.0 * norm_sz
        lbl = glbl if glbl not in seen_labels else None
        seen_labels.add(glbl)
        ax_a.scatter(
            r["mean_logit_spread_allrows"],
            r["mean_attn_entropy"],
            s=sz,
            color=col,
            edgecolor="black",
            linewidth=0.7,
            alpha=0.9,
            label=lbl,
            zorder=4,
        )
        ax_a.annotate(
            short_name[r["run_id"]],
            (r["mean_logit_spread_allrows"], r["mean_attn_entropy"]),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=7.6,
        )
    # Directed arrow path for beta sweep 0.25 -> 0.5 -> 1.0(base) -> 2.0 -> 4.0
    beta_path_ids = ["beta_0.25", "beta_0.5", "adamw_wd0.01", "beta_2.0", "beta_4.0"]
    bx = [row_by_id[k]["mean_logit_spread_allrows"] for k in beta_path_ids]
    by = [row_by_id[k]["mean_attn_entropy"] for k in beta_path_ids]
    ax_a.plot(bx, by, "--", color=PALETTE["sky"], linewidth=1.3, alpha=0.8, zorder=2)
    ax_a.annotate(
        "",
        xy=(bx[-1], by[-1]),
        xytext=(bx[-2], by[-2]),
        arrowprops=dict(arrowstyle="->", color=PALETTE["blue"], lw=1.6),
    )
    ax_a.set_xlabel(r"Effective Inverse Temperature ($\beta_{\mathrm{eff,std}}$)")
    ax_a.set_ylabel("Mean Attention Entropy (nats)")
    ax_a.set_title(r"(A) Temperature–Entropy Phase Plane (size $\propto \mathrm{eRank}_{\mathrm{non-BOS}}$)")
    ax_a.legend(fontsize=7.8, loc="upper right", frameon=True, facecolor="white")

    # Panel (B): Sink vs. Residual-Clustering Decoupling Plane
    xs_b = np.array([r["mean_sink1"] for r in run_table], dtype=np.float64)
    ys_b = np.array([r["mean_cosine_non_bos"] for r in run_table], dtype=np.float64)
    for r in run_table:
        col, _ = _group_color(r["run_id"])
        ax_b.scatter(
            r["mean_sink1"],
            r["mean_cosine_non_bos"],
            s=75,
            color=col,
            edgecolor="black",
            linewidth=0.7,
            zorder=4,
        )
        ax_b.annotate(
            short_name[r["run_id"]],
            (r["mean_sink1"], r["mean_cosine_non_bos"]),
            xytext=(4, 3),
            textcoords="offset points",
            fontsize=7.6,
        )
    if np.std(xs_b) > 1e-12:
        slope, intercept = np.polyfit(xs_b, ys_b, 1)
        x_line = np.linspace(xs_b.min(), xs_b.max(), 50)
        ax_b.plot(x_line, slope * x_line + intercept, "--", color=PALETTE["slate"], linewidth=1.3)
    sc = phase_corrs["sink1_vs_cosine_non_bos"]
    ax_b.text(
        0.04,
        0.92,
        f"Spearman $\\rho$ = {sc['rho']:+.2f} (p = {sc['p_value']:.2g})",
        transform=ax_b.transAxes,
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=PALETTE["slate"], alpha=0.9),
    )
    ax_b.set_xlabel(r"Mean First-Token Sink ($\mathrm{Sink}_1$)")
    ax_b.set_ylabel(r"Non-BOS Residual Cosine ($\overline{\cos}_{\mathrm{non-BOS}}$)")
    ax_b.set_title("(B) Sink vs. Residual-Clustering Decoupling Plane")

    # Panel (C): NOP vs. Broadcast Mechanism Plane (sink1 vs rho_v)
    for r in run_table:
        col, _ = _group_color(r["run_id"])
        ax_c.scatter(
            r["mean_sink1"],
            r["mean_rho_v_sink"],
            s=75,
            color=col,
            edgecolor="black",
            linewidth=0.7,
            zorder=4,
        )
        ax_c.annotate(
            short_name[r["run_id"]],
            (r["mean_sink1"], r["mean_rho_v_sink"]),
            xytext=(4, 3),
            textcoords="offset points",
            fontsize=7.6,
        )
    ax_c.axvline(0.3, color=PALETTE["slate"], linestyle="--", linewidth=1.2)
    ax_c.axhline(0.5, color=PALETTE["slate"], linestyle="--", linewidth=1.2)
    x_hi = max(0.38, max(r["mean_sink1"] for r in run_table) * 1.18)
    y_hi = max(1.15, max(r["mean_rho_v_sink"] for r in run_table) * 1.15)
    ax_c.set_xlim(0.0, x_hi)
    ax_c.set_ylim(0.0, y_hi)
    ax_c.text(0.31, 0.12, "NOP Sink\n($\\mathrm{Sink}_1>0.3, \\rho_V<0.5$)", fontsize=7.8, color=PALETTE["teal"])
    ax_c.text(0.31, y_hi * 0.78, "Broadcast Sink\n($\\mathrm{Sink}_1>0.3, \\rho_V\\geq 0.5$)", fontsize=7.8, color=PALETTE["vermilion"])
    ax_c.text(0.02, y_hi * 0.88, "No Dominant Sink", fontsize=8.0, color=PALETTE["slate"])
    ax_c.set_xlabel(r"Mean First-Token Sink ($\mathrm{Sink}_1$)")
    ax_c.set_ylabel(r"Sink Value-Norm Ratio ($\rho_V$)")
    ax_c.set_title("(C) NOP vs. Broadcast Sink Mechanism Plane")

    # Panel (D): Relative Effect Heatmap vs Canonical Baseline (adamw_wd0.01)
    base = row_by_id["adamw_wd0.01"]
    other_rows = [r for r in run_table if r["run_id"] != "adamw_wd0.01"]
    heat_cols = [
        ("final_eval_loss", "loss"),
        ("mean_sink1", "sink1"),
        ("mean_secondary_sink_max_non_bos", "sec_sk"),
        ("mean_logit_gap_allrows", "beta_m"),
        ("mean_attn_entropy", "ent"),
        ("mean_erank_non_bos", "erank"),
        ("mean_cosine_non_bos", "cos_nb"),
        ("max_layer_bos_norm_ratio", "bos_nr"),
    ]
    mat = np.zeros((len(other_rows), len(heat_cols)), dtype=np.float64)
    for i, r in enumerate(other_rows):
        for j, (k, _) in enumerate(heat_cols):
            bval = float(base[k])
            rel = 100.0 * (float(r[k]) - bval) / (abs(bval) + 1e-9)
            mat[i, j] = rel

    clamped = np.clip(mat, -100.0, 100.0)
    norm = TwoSlopeNorm(vmin=-100.0, vcenter=0.0, vmax=100.0)
    im = ax_d.imshow(clamped, cmap="RdBu_r", norm=norm, aspect="auto")
    ax_d.set_yticks(np.arange(len(other_rows)))
    ax_d.set_yticklabels([short_name[r["run_id"]] for r in other_rows], fontsize=8.0)
    ax_d.set_xticks(np.arange(len(heat_cols)))
    ax_d.set_xticklabels([lbl for _, lbl in heat_cols], fontsize=8.0, rotation=25, ha="right")
    ax_d.grid(False)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            txt_col = "white" if abs(clamped[i, j]) > 55 else "black"
            ax_d.text(j, i, f"{val:+.0f}%", ha="center", va="center", fontsize=6.8, color=txt_col)
    cbar = fig.colorbar(im, ax=ax_d, fraction=0.046, pad=0.03)
    cbar.set_label("% Change vs. Canonical AdamW", fontsize=8.0)
    ax_d.set_title("(D) Relative Effect Heatmap vs. Canonical Baseline")

    fig.suptitle(
        r"Suite 3 Synthesis: Theory vs. Empirics Phase Diagram Across Optimizers, $\beta$, QK-Norm & BOS",
        fontsize=13,
        fontweight="bold",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Suite 3: Controlled From-Scratch Causal Transformer Ablations."
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Fast smoke mode (<30s, tiny model & 8 steps, identical JSON/figure schema).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/controlled_train"),
        help="Directory for JSON outputs (default: results/controlled_train).",
    )
    parser.add_argument(
        "--fig-dir",
        type=Path,
        default=Path("figures/controlled_train"),
        help="Directory for PNG figures (default: figures/controlled_train).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed (default: 42).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse already-flushed sub-experiment JSONs in --output-dir if config & seed match.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    _ensure_runtime_imports()
    t_suite_start = time.perf_counter()

    torch.set_num_threads(2)
    set_deterministic(args.seed, num_threads=2)
    configure_plot_style(dpi=150 if args.quick else 200)

    out_dir: Path = args.output_dir
    fig_dir: Path = args.fig_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Mode configuration
    if args.quick:
        base_model_kw = dict(
            vocab_size=256,
            max_seq_len=128,
            n_layers=2,
            d_model=64,
            n_heads=4,
            mlp_ratio=4,
            use_rope=True,
            dropout=0.0,
        )
        base_train_kw = dict(
            steps=8,
            batch_size=8,
            seq_len=32,
            lr_schedule="cosine",
            warmup_steps=2,
            min_lr_ratio=0.1,
            grad_clip=1.0,
            eval_interval=4,
            eval_batches=1,
            seed=args.seed,
            num_threads=2,
        )
    else:
        base_model_kw = dict(
            vocab_size=256,
            max_seq_len=128,
            n_layers=6,
            d_model=128,
            n_heads=4,
            mlp_ratio=4,
            use_rope=True,
            dropout=0.0,
        )
        base_train_kw = dict(
            steps=320,
            batch_size=16,
            seq_len=64,
            lr_schedule="cosine",
            warmup_steps=20,
            min_lr_ratio=0.1,
            grad_clip=1.0,
            eval_interval=40,
            eval_batches=2,
            seed=args.seed,
            num_threads=2,
        )

    train_tokens, val_tokens, corpus_info = load_corpus(quick=args.quick, seed=args.seed)

    def _make_cfg(
        *,
        optimizer_name: str = "adamw",
        lr: float = 3e-3,
        weight_decay: float = 0.01,
        optimizer_kwargs: Optional[dict[str, Any]] = None,
        norm_type: str = "pre_ln",
        qk_norm: bool = False,
        beta_scale: float = 1.0,
        bos_token_id: Optional[int] = 0,
    ) -> TrainConfig:
        mcfg = TinyTransformerConfig(
            **base_model_kw,
            norm_type=norm_type,
            qk_norm=qk_norm,
            beta_scale=beta_scale,
        )
        return TrainConfig(
            model_cfg=mcfg,
            optimizer_name=optimizer_name,
            lr=lr,
            weight_decay=weight_decay,
            optimizer_kwargs=dict(optimizer_kwargs or {}),
            bos_token_id=bos_token_id,
            **base_train_kw,
        )

    # ------------------------------------------------------------------
    # Output Paths & Metadata Helper (Incremental Atomic Flushing)
    # ------------------------------------------------------------------
    git_sha = get_git_commit()
    json_paths = {
        "exp3a": out_dir / "exp3a_optimizers.json",
        "exp3b": out_dir / "exp3b_beta_qknorm.json",
        "exp3c": out_dir / "exp3c_bos_ablation.json",
        "summary": out_dir / "summary.json",
    }
    fig_paths = [
        fig_dir / "exp3a_optimizer_comparison.png",
        fig_dir / "exp3b_beta_and_qknorm_sweep.png",
        fig_dir / "exp3c_bos_vs_general_sinks.png",
        fig_dir / "exp3_theory_empirics_phase.png",
    ]

    def _meta(experiment_name: str, completed_runs: int) -> dict[str, Any]:
        return {
            "suite": "controlled_train",
            "experiment": experiment_name,
            "mode": "quick" if args.quick else "full",
            "timestamp": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "seed": int(args.seed),
            "seeds": [int(args.seed)],
            "wall_clock_sec": float(time.perf_counter() - t_suite_start),
            "peak_rss_mb": get_peak_rss_mb(),
            "git_commit": git_sha,
            "python_version": sys.version.split()[0],
            "torch_version": torch.__version__,
            "torch_num_threads": int(torch.get_num_threads()),
            "corpus": corpus_info,
            "config": {
                "quick": bool(args.quick),
                "n_layers": int(base_model_kw["n_layers"]),
                "d_model": int(base_model_kw["d_model"]),
                "n_heads": int(base_model_kw["n_heads"]),
                "seq_len": int(base_train_kw["seq_len"]),
                "batch_size": int(base_train_kw["batch_size"]),
                "steps": int(base_train_kw["steps"]),
                "warmup_steps": int(base_train_kw["warmup_steps"]),
                "eval_interval": int(base_train_kw["eval_interval"]),
                "eval_batches": int(base_train_kw["eval_batches"]),
                "unique_runs": int(completed_runs),
            },
        }

    def _can_resume(path: Path) -> Optional[dict[str, Any]]:
        if not args.resume or not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            meta = payload.get("metadata", {})
            cfg = meta.get("config", {})
            expected_mode = "quick" if args.quick else "full"
            if (
                meta.get("mode") == expected_mode
                and int(meta.get("seed", -1)) == int(args.seed)
                and int(cfg.get("steps", -1)) == int(base_train_kw["steps"])
                and int(cfg.get("n_layers", -1)) == int(base_model_kw["n_layers"])
                and int(cfg.get("d_model", -1)) == int(base_model_kw["d_model"])
                and int(cfg.get("n_heads", -1)) == int(base_model_kw["n_heads"])
            ):
                return payload
        except Exception:
            return None
        return None

    # ------------------------------------------------------------------
    # Deduplicated 13-Run Matrix with Per-Sub-Experiment Atomic Flushing
    # ------------------------------------------------------------------
    unique_runs: dict[str, dict[str, Any]] = {}
    pos_probes: dict[str, dict[str, Any]] = {}

    canonical_cfg = _make_cfg(
        optimizer_name="adamw",
        lr=3e-3,
        weight_decay=0.01,
        optimizer_kwargs={"betas": (0.9, 0.95)},
    )

    # Exp 3A: Canonical baseline + 5 Optimizer runs
    resumed_3a = _can_resume(json_paths["exp3a"])
    if resumed_3a is not None:
        runs_3a = resumed_3a["runs"]
        for k in ("adamw_wd0.01", "adamw_wd0.1", "adamw_wd0.0", "sgd_m0.9", "muon", "adamh"):
            unique_runs[k] = runs_3a[k]
        analysis_3a = build_exp3a_analysis(runs_3a)
        if not fig_paths[0].is_file():
            plot_exp3a_optimizers(runs_3a, fig_paths[0])
        print(f"[resume] Loaded Exp 3A from {json_paths['exp3a']}", flush=True)
    else:
        canonical_rec, wb_probe = execute_training_run(
            run_id="adamw_wd0.01",
            experiment_group="canonical",
            cfg=canonical_cfg,
            train_tokens=train_tokens,
            val_tokens=val_tokens,
            shared_canonical_baseline=True,
            run_pos_probe=True,
        )
        unique_runs["adamw_wd0.01"] = canonical_rec
        assert wb_probe is not None
        pos_probes["with_bos"] = wb_probe

        exp3a_specs = [
            (
                "adamw_wd0.1",
                _make_cfg(
                    optimizer_name="adamw",
                    lr=3e-3,
                    weight_decay=0.1,
                    optimizer_kwargs={"betas": (0.9, 0.95)},
                ),
            ),
            (
                "adamw_wd0.0",
                _make_cfg(
                    optimizer_name="adamw",
                    lr=3e-3,
                    weight_decay=0.0,
                    optimizer_kwargs={"betas": (0.9, 0.95)},
                ),
            ),
            (
                "sgd_m0.9",
                _make_cfg(
                    optimizer_name="sgd",
                    lr=0.15,
                    weight_decay=0.0,
                    optimizer_kwargs={"momentum": 0.9},
                ),
            ),
            (
                "muon",
                _make_cfg(
                    optimizer_name="muon",
                    lr=0.02,
                    weight_decay=0.01,
                    optimizer_kwargs={"adamw_lr": 3e-3},
                ),
            ),
            (
                "adamh",
                _make_cfg(
                    optimizer_name="adamh",
                    lr=0.01,
                    weight_decay=0.0,
                    optimizer_kwargs={"adamw_lr": 3e-3},
                ),
            ),
        ]
        for rid, cfg in exp3a_specs:
            rec, _ = execute_training_run(
                run_id=rid,
                experiment_group="exp3a",
                cfg=cfg,
                train_tokens=train_tokens,
                val_tokens=val_tokens,
            )
            unique_runs[rid] = rec

        runs_3a = {
            k: unique_runs[k]
            for k in ("adamw_wd0.01", "adamw_wd0.1", "adamw_wd0.0", "sgd_m0.9", "muon", "adamh")
        }
        analysis_3a = build_exp3a_analysis(runs_3a)
        write_strict_json(
            json_paths["exp3a"],
            {
                "metadata": _meta("exp3a_optimizers", len(unique_runs)),
                "shared_baseline_run_id": "adamw_wd0.01",
                "runs": runs_3a,
                "comparisons": analysis_3a["comparisons"],
                "hypotheses": analysis_3a["hypotheses"],
            },
        )
        plot_exp3a_optimizers(runs_3a, fig_paths[0])
        print(f"[flush] Wrote {json_paths['exp3a']} and {fig_paths[0]}", flush=True)

    # Exp 3B: Beta & QK-Norm / Post-RMSNorm runs
    beta_values = [0.25, 0.5, 1.0, 2.0, 4.0]
    resumed_3b = _can_resume(json_paths["exp3b"])
    if resumed_3b is not None:
        runs_3b = resumed_3b["runs"]
        for k in (
            "beta_0.25",
            "beta_0.5",
            "beta_2.0",
            "beta_4.0",
            "pre_ln_qknorm",
            "post_rmsnorm_qknorm",
        ):
            unique_runs[k] = runs_3b[k]
        analysis_3b = build_exp3b_analysis(beta_values, runs_3b)
        if not fig_paths[1].is_file():
            plot_exp3b_beta_qknorm(beta_values, runs_3b, analysis_3b, fig_paths[1])
        print(f"[resume] Loaded Exp 3B from {json_paths['exp3b']}", flush=True)
    else:
        exp3b_specs = [
            ("beta_0.25", _make_cfg(beta_scale=0.25)),
            ("beta_0.5", _make_cfg(beta_scale=0.5)),
            ("beta_2.0", _make_cfg(beta_scale=2.0)),
            ("beta_4.0", _make_cfg(beta_scale=4.0)),
            ("pre_ln_qknorm", _make_cfg(norm_type="pre_ln", qk_norm=True, beta_scale=1.0)),
            (
                "post_rmsnorm_qknorm",
                _make_cfg(norm_type="post_rmsnorm", qk_norm=True, beta_scale=1.0),
            ),
        ]
        for rid, cfg in exp3b_specs:
            rec, _ = execute_training_run(
                run_id=rid,
                experiment_group="exp3b",
                cfg=cfg,
                train_tokens=train_tokens,
                val_tokens=val_tokens,
            )
            unique_runs[rid] = rec

        runs_3b = {
            "beta_0.25": unique_runs["beta_0.25"],
            "beta_0.5": unique_runs["beta_0.5"],
            "beta_1.0": copy.deepcopy(unique_runs["adamw_wd0.01"]),
            "beta_2.0": unique_runs["beta_2.0"],
            "beta_4.0": unique_runs["beta_4.0"],
            "pre_ln_qknorm": unique_runs["pre_ln_qknorm"],
            "post_rmsnorm_qknorm": unique_runs["post_rmsnorm_qknorm"],
        }
        runs_3b["beta_1.0"]["run_id"] = "beta_1.0"
        runs_3b["beta_1.0"]["shared_baseline_run_id"] = "adamw_wd0.01"
        analysis_3b = build_exp3b_analysis(beta_values, runs_3b)
        write_strict_json(
            json_paths["exp3b"],
            {
                "metadata": _meta("exp3b_beta_qknorm", len(unique_runs)),
                "shared_baseline_run_id": "adamw_wd0.01",
                "beta_values": beta_values,
                "runs": runs_3b,
                "beta_sweep_correlations": analysis_3b["beta_sweep_correlations"],
                "qknorm_and_olmo2_comparisons": analysis_3b["qknorm_and_olmo2_comparisons"],
                "sink_clustering_decoupling": analysis_3b["sink_clustering_decoupling"],
                "hypotheses": analysis_3b["hypotheses"],
            },
        )
        plot_exp3b_beta_qknorm(beta_values, runs_3b, analysis_3b, fig_paths[1])
        print(f"[flush] Wrote {json_paths['exp3b']} and {fig_paths[1]}", flush=True)

    # Exp 3C: No-BOS run (and canonical with_bos positional probe if resumed from Exp 3A)
    resumed_3c = _can_resume(json_paths["exp3c"])
    if resumed_3c is not None:
        runs_3c = resumed_3c["runs"]
        unique_runs["without_bos"] = runs_3c["without_bos"]
        pos_probes = resumed_3c["positional_distributions"]
        analysis_3c = build_exp3c_analysis(runs_3c, pos_probes)
        if not fig_paths[2].is_file():
            plot_exp3c_bos_ablation(runs_3c, pos_probes, fig_paths[2])
        print(f"[resume] Loaded Exp 3C from {json_paths['exp3c']}", flush=True)
    else:
        if "with_bos" not in pos_probes:
            print(
                "[resume] Re-running canonical adamw_wd0.01 deterministically for Exp 3C with_bos positional probe",
                flush=True,
            )
            _, wb_probe = execute_training_run(
                run_id="adamw_wd0.01_probe",
                experiment_group="canonical",
                cfg=canonical_cfg,
                train_tokens=train_tokens,
                val_tokens=val_tokens,
                shared_canonical_baseline=True,
                run_pos_probe=True,
            )
            assert wb_probe is not None
            pos_probes["with_bos"] = wb_probe

        nb_rec, nb_probe = execute_training_run(
            run_id="without_bos",
            experiment_group="exp3c",
            cfg=_make_cfg(bos_token_id=None),
            train_tokens=train_tokens,
            val_tokens=val_tokens,
            run_pos_probe=True,
        )
        unique_runs["without_bos"] = nb_rec
        assert nb_probe is not None
        pos_probes["without_bos"] = nb_probe

        runs_3c = {
            "with_bos": copy.deepcopy(unique_runs["adamw_wd0.01"]),
            "without_bos": unique_runs["without_bos"],
        }
        runs_3c["with_bos"]["run_id"] = "with_bos"
        runs_3c["with_bos"]["shared_baseline_run_id"] = "adamw_wd0.01"
        analysis_3c = build_exp3c_analysis(runs_3c, pos_probes)
        write_strict_json(
            json_paths["exp3c"],
            {
                "metadata": _meta("exp3c_bos_ablation", len(unique_runs)),
                "shared_baseline_run_id": "adamw_wd0.01",
                "runs": runs_3c,
                "positional_distributions": pos_probes,
                "deltas_without_minus_with_bos": analysis_3c["deltas_without_minus_with_bos"],
                "hypotheses": analysis_3c["hypotheses"],
            },
        )
        plot_exp3c_bos_ablation(runs_3c, pos_probes, fig_paths[2])
        print(f"[flush] Wrote {json_paths['exp3c']} and {fig_paths[2]}", flush=True)

    # Compact 13-run table, cross-suite correlations, synthesis figure, and summary.json
    run_order_exps: list[tuple[str, list[str]]] = [
        ("adamw_wd0.01", ["exp3a", "exp3b", "exp3c"]),
        ("adamw_wd0.1", ["exp3a"]),
        ("adamw_wd0.0", ["exp3a"]),
        ("sgd_m0.9", ["exp3a"]),
        ("muon", ["exp3a"]),
        ("adamh", ["exp3a"]),
        ("beta_0.25", ["exp3b"]),
        ("beta_0.5", ["exp3b"]),
        ("beta_2.0", ["exp3b"]),
        ("beta_4.0", ["exp3b"]),
        ("pre_ln_qknorm", ["exp3b"]),
        ("post_rmsnorm_qknorm", ["exp3b"]),
        ("without_bos", ["exp3c"]),
    ]
    run_table = [
        build_run_table_row(rid, exps, unique_runs[rid])
        for rid, exps in run_order_exps
    ]
    phase_corrs = {
        "sink1_vs_cosine_non_bos": safe_spearman(
            [r["mean_sink1"] for r in run_table],
            [r["mean_cosine_non_bos"] for r in run_table],
        ),
        "logit_spread_allrows_vs_attn_entropy": safe_spearman(
            [r["mean_logit_spread_allrows"] for r in run_table],
            [r["mean_attn_entropy"] for r in run_table],
        ),
        "logit_spread_allrows_vs_erank_non_bos": safe_spearman(
            [r["mean_logit_spread_allrows"] for r in run_table],
            [r["mean_erank_non_bos"] for r in run_table],
        ),
        "sink1_vs_rho_v_sink": safe_spearman(
            [r["mean_sink1"] for r in run_table],
            [r["mean_rho_v_sink"] for r in run_table],
        ),
    }

    plot_phase_synthesis(run_table, beta_values, phase_corrs, fig_paths[3])

    summary_meta = _meta("summary", len(unique_runs))
    write_strict_json(
        json_paths["summary"],
        {
            "metadata": summary_meta,
            "run_table": run_table,
            "experiments": {
                "exp3a_optimizers": {
                    "hypotheses": analysis_3a["hypotheses"],
                    "comparisons": analysis_3a["comparisons"],
                },
                "exp3b_beta_qknorm": {
                    "hypotheses": analysis_3b["hypotheses"],
                    "beta_sweep_correlations": analysis_3b["beta_sweep_correlations"],
                    "qknorm_and_olmo2_comparisons": analysis_3b["qknorm_and_olmo2_comparisons"],
                    "sink_clustering_decoupling": analysis_3b["sink_clustering_decoupling"],
                },
                "exp3c_bos_ablation": {
                    "hypotheses": analysis_3c["hypotheses"],
                    "deltas_without_minus_with_bos": analysis_3c["deltas_without_minus_with_bos"],
                },
            },
            "cross_suite_phase_correlations": phase_corrs,
            "artifacts": {
                "json_files": [str(p) for p in json_paths.values()],
                "figure_files": [str(p) for p in fig_paths],
            },
        },
    )

    print(
        f"[done] Suite 3 ({'quick' if args.quick else 'full'}) finished in "
        f"{summary_meta['wall_clock_sec']:.2f}s | peak_rss={summary_meta['peak_rss_mb']:.1f} MB "
        f"| outputs={out_dir} | figs={fig_dir}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
