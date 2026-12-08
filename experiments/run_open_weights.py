#!/usr/bin/env python3
"""Suite 2: Open-Weight Model Empirical Probes for SDPA Dynamics.

Probes open-weight causal language models across 5 model families (6 HF
architectures) to evaluate mathematical predictions of causal self-attention
dynamics against empirical phenomena:

- Exp 2A: Training trajectory & optimizer/QK-Norm contrast at matched 6L/512d
  (`EleutherAI/pythia-70m` steps 0 -> 143k vs. `marin-community/delphi-*`
  AdamH + QK-Norm across 3 token budgets).
- Exp 2B: 1B-scale architecture ablation (`allenai/OLMo-1B-hf` Pre-LN vs.
  `allenai/OLMo-2-0425-1B` Post-RMSNorm + QK-Norm, including early-training
  checkpoints), loaded strictly one model at a time in bfloat16 with immediate
  HF cache pruning.
- Exp 2C: Depth dynamics, compression-valley vs. BOS-artifact decoupling, and
  general/secondary sink taxonomy across all 6 families (adding 30L
  `HuggingFaceTB/SmolLM2-135M` and 12L `openai-community/gpt2`).
- Exp 2D: Causal inference-time interventions (SDPA inverse-temperature
  `beta_multiplier` sweep and NaN-free `ablate_bos` intervention) on
  Pythia-70M, Marin Delphi-157M, and SmolLM2-135M.

CLI:
    uv run python experiments/run_open_weights.py \\
        [--quick] [--output-dir results/open_weights] [--fig-dir figures/open_weights]
"""

from __future__ import annotations

import os

# Pin CPU threads and headless plotting backend BEFORE importing torch/matplotlib.
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["MPLBACKEND"] = "Agg"

import argparse
import datetime as dt
import gc
import json
import math
import platform
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from transformers import PreTrainedModel

_IMPORTS_LOADED = False
_LAZY_SYMBOLS: frozenset[str] = frozenset(
    {
        "matplotlib",
        "plt",
        "np",
        "torch",
        "transformers",
        "hf_constants",
        "scan_cache_dir",
        "repo_folder_name",
        "stats",
        "AutoModelForCausalLM",
        "AutoTokenizer",
        "GPT2Config",
        "GPT2LMHeadModel",
        "GPTNeoXConfig",
        "GPTNeoXForCausalLM",
        "LlamaConfig",
        "LlamaForCausalLM",
        "Olmo2Config",
        "Olmo2ForCausalLM",
        "OlmoConfig",
        "OlmoForCausalLM",
        "Qwen3Config",
        "Qwen3ForCausalLM",
        "probe_hf_model",
        "probe_loaded_model",
    }
)


def _ensure_runtime_imports() -> None:
    """Lazily import heavy ML/HF/plotting dependencies after CLI arg parsing."""
    global _IMPORTS_LOADED
    if _IMPORTS_LOADED:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    import transformers
    from huggingface_hub import constants as hf_constants, scan_cache_dir
    from huggingface_hub.file_download import repo_folder_name
    from scipy import stats
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        GPT2Config,
        GPT2LMHeadModel,
        GPTNeoXConfig,
        GPTNeoXForCausalLM,
        LlamaConfig,
        LlamaForCausalLM,
        Olmo2Config,
        Olmo2ForCausalLM,
        OlmoConfig,
        OlmoForCausalLM,
        Qwen3Config,
        Qwen3ForCausalLM,
    )

    # Legacy pilot-only probers imported explicitly from sdpa_dynamics.probe_hf (not re-exported by sdpa_dynamics).
    from sdpa_dynamics.probe_hf import probe_hf_model, probe_loaded_model

    globals().update(
        {
            "matplotlib": matplotlib,
            "plt": plt,
            "np": np,
            "torch": torch,
            "transformers": transformers,
            "hf_constants": hf_constants,
            "scan_cache_dir": scan_cache_dir,
            "repo_folder_name": repo_folder_name,
            "stats": stats,
            "AutoModelForCausalLM": AutoModelForCausalLM,
            "AutoTokenizer": AutoTokenizer,
            "GPT2Config": GPT2Config,
            "GPT2LMHeadModel": GPT2LMHeadModel,
            "GPTNeoXConfig": GPTNeoXConfig,
            "GPTNeoXForCausalLM": GPTNeoXForCausalLM,
            "LlamaConfig": LlamaConfig,
            "LlamaForCausalLM": LlamaForCausalLM,
            "Olmo2Config": Olmo2Config,
            "Olmo2ForCausalLM": Olmo2ForCausalLM,
            "OlmoConfig": OlmoConfig,
            "OlmoForCausalLM": OlmoForCausalLM,
            "Qwen3Config": Qwen3Config,
            "Qwen3ForCausalLM": Qwen3ForCausalLM,
            "probe_hf_model": probe_hf_model,
            "probe_loaded_model": probe_loaded_model,
        }
    )
    _IMPORTS_LOADED = True


def __getattr__(name: str) -> Any:
    if name in _LAZY_SYMBOLS:
        _ensure_runtime_imports()
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# ---------------------------------------------------------------------------
# Fixed Embedded Diverse Natural-Language Prompt Corpus (Zero Downloads)
# ---------------------------------------------------------------------------

PROMPT_CORPUS: list[dict[str, str]] = [
    {
        "id": "wiki_statmech",
        "domain": "encyclopedic",
        "text": (
            "In statistical mechanics, the Boltzmann distribution gives the probability "
            "that a system in thermal equilibrium occupies a state with energy E as "
            "proportional to exp(-beta E), where beta = 1 / (k_B T) is the inverse "
            "temperature. When beta is small, thermal fluctuations dominate and "
            "probability mass spreads nearly uniformly across accessible microstates. "
            "As beta increases toward infinity, the distribution concentrates sharply "
            "on the lowest-energy ground states, producing abrupt phase transitions in "
            "interacting particle systems such as the Ising and Kuramoto models on "
            "high-dimensional manifolds."
        ),
    },
    {
        "id": "physics_dynamics",
        "domain": "scientific",
        "text": (
            "Consider N interacting particles evolving on the unit hypersphere S^{d-1} "
            "under pairwise softmax couplings scaled by an inverse temperature parameter "
            "beta. In bidirectional attention, symmetric positive value matrices drive "
            "particles toward metastable clusters before eventual consensus. Introducing "
            "a strictly causal lower-triangular mask breaks exchange symmetry: the "
            "initial token experiences no external force and acts as a stationary anchor, "
            "while subsequent tokens respond asymmetrically to their prefix history "
            "across layers of increasing depth."
        ),
    },
    {
        "id": "python_code",
        "domain": "code",
        "text": (
            "import math\n"
            "import torch\n\n"
            "def causal_sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, "
            "beta: float = 1.0) -> torch.Tensor:\n"
            '    """Scaled dot-product attention with explicit inverse-temperature multiplier."""\n'
            "    d_k = q.size(-1)\n"
            "    scores = (q @ k.transpose(-2, -1)) * (beta / math.sqrt(d_k))\n"
            "    seq_len = scores.size(-1)\n"
            "    mask = torch.triu(torch.full((seq_len, seq_len), float('-inf'), "
            "device=scores.device), diagonal=1)\n"
            "    weights = torch.softmax(scores + mask, dim=-1)\n"
            "    return weights @ v\n"
        ),
    },
    {
        "id": "narrative_prose",
        "domain": "narrative",
        "text": (
            "By late October, the observatory dome above the harbor had gone quiet "
            "except for the steady hum of the cooling fans. Mara adjusted the brass "
            "vernier, checked the ledger on her desk, and wrote down three timestamps "
            "in neat pencil. 'If the drift repeats after midnight,' she told her "
            "assistant, 'then the signal is not atmospheric at all.' Outside, the "
            "foghorn sounded twice across the water, and the needle on the chart "
            "recorder settled into a narrow, unmistakable ridge."
        ),
    },
    {
        "id": "systems_algorithms",
        "domain": "systems",
        "text": (
            "Modern transformer inference engines separate prefill from autoregressive "
            "decoding because the two phases exhibit opposite hardware bottlenecks. "
            "Prefill processes the entire prompt matrix in parallel and is compute-bound "
            "on matrix-matrix multiplication, whereas token-by-token decoding is "
            "memory-bandwidth-bound by repeated reads of the key-value cache. Streaming "
            "attention methods exploit the empirical observation that early tokens absorb "
            "disproportionate attention mass, retaining initial sink states alongside a "
            "sliding local window to bound memory usage."
        ),
    },
]

# Okabe-Ito colorblind-safe palette (6 distinct colors & markers for Exp 2C,
# and 4 distinct colors & markers for Exp 2B)
FAMILY_COLORS: dict[str, str] = {
    "pythia": "#0072B2",       # Blue
    "marin": "#D55E00",        # Vermilion
    "olmo": "#56B4E9",         # Sky Blue
    "olmo2_final": "#E69F00",  # Orange
    "olmo2_early0": "#009E73", # Bluish Green (Exp 2B only)
    "olmo2_early5k": "#CC79A7",# Reddish Purple (Exp 2B only)
    "smollm2": "#009E73",      # Bluish Green
    "gpt2": "#CC79A7",         # Reddish Purple
}

FAMILY_MARKERS: dict[str, str] = {
    "pythia": "o",
    "marin": "s",
    "olmo": "^",
    "olmo2_final": "P",
    "olmo2_early0": "d",
    "olmo2_early5k": "s",
    "smollm2": "D",
    "gpt2": "v",
}

PYTHIA_REVISIONS: list[tuple[str, int, int]] = [
    ("step0", 0, 0),
    ("step1000", 1_000, 2_097_152_000),
    ("step10000", 10_000, 20_971_520_000),
    ("step50000", 50_000, 104_857_600_000),
    ("step143000", 143_000, 299_892_736_000),
]

MARIN_BUDGETS: list[tuple[str, str, str, int]] = [
    (
        "marin_delphi_3e18",
        "marin-community/delphi-3e18-157Mparams-4.3Btokens",
        "3e18 (4.3B tok)",
        4_300_000_000,
    ),
    (
        "marin_delphi_9e18",
        "marin-community/delphi-9e18-157Mparams-12.9Btokens",
        "9e18 (12.9B tok)",
        12_900_000_000,
    ),
    (
        "marin_delphi_2e19",
        "marin-community/delphi-2e19-157Mparams-25.8Btokens",
        "2e19 (25.8B tok)",
        25_800_000_000,
    ),
]

BETA_MULTIPLIERS_FULL: list[float] = [0.25, 0.5, 1.0, 2.0, 4.0]
BETA_MULTIPLIERS_QUICK: list[float] = [0.25, 1.0, 4.0]


# ---------------------------------------------------------------------------
# Runtime, Telemetry, JSON & HF Cache Hygiene Helpers
# ---------------------------------------------------------------------------


def _configure_runtime(seed: int) -> None:
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    np.random.seed(seed)


def _peak_rss_mb() -> float:
    # On Linux, ru_maxrss is in KiB.
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _hf_cache_size_mb(cache_dir: str | Path | None = None) -> float:
    cache_root = Path(cache_dir or hf_constants.HF_HUB_CACHE)
    if not cache_root.exists():
        return 0.0
    total = sum(
        p.stat().st_size
        for p in cache_root.rglob("*")
        if p.is_file() and not p.is_symlink()
    )
    return float(total) / (1024.0 * 1024.0)


def prune_hf_cache(model_id: str, cache_dir: str | Path | None = None) -> int:
    """Safely delete ONLY the cached HF Hub revisions and blobs for `model_id`.

    Uses `huggingface_hub.scan_cache_dir()` so shared `hub/blobs/` files are
    genuinely freed, and also removes the `models--*` and `.locks/` folders.
    Returns approximate bytes freed (0 if not cached). Never touches other models.
    """
    cache_root = Path(cache_dir or hf_constants.HF_HUB_CACHE).resolve()
    if not cache_root.exists():
        return 0

    folder_name = repo_folder_name(repo_id=model_id, repo_type="model")
    if not folder_name.startswith("models--"):
        raise ValueError(
            f"Unexpected cache folder name for model_id={model_id!r}: {folder_name!r}"
        )

    freed_bytes = 0
    try:
        cache_info = scan_cache_dir(cache_root)
        rev_hashes: list[str] = []
        for repo in cache_info.repos:
            if repo.repo_id == model_id and repo.repo_type == "model":
                rev_hashes.extend(rev.commit_hash for rev in repo.revisions)
        if rev_hashes:
            strategy = cache_info.delete_revisions(*rev_hashes)
            freed_bytes = int(strategy.expected_freed_size)
            strategy.execute()
    except Exception:
        pass

    repo_dir = (cache_root / folder_name).resolve()
    if repo_dir.parent == cache_root and repo_dir.exists() and repo_dir.is_dir():
        extra = sum(
            p.stat().st_size
            for p in repo_dir.rglob("*")
            if p.is_file() and not p.is_symlink()
        )
        freed_bytes = max(freed_bytes, int(extra))
        shutil.rmtree(repo_dir, ignore_errors=True)

    lock_dir = (cache_root / ".locks" / folder_name).resolve()
    locks_root = (cache_root / ".locks").resolve()
    if lock_dir.parent == locks_root and lock_dir.exists():
        shutil.rmtree(lock_dir, ignore_errors=True)

    return int(freed_bytes)


def _write_json_strict(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, allow_nan=False)
    path.write_text(serialized + "\n", encoding="utf-8")


def _build_metadata(
    *,
    mode: str,
    seed: int,
    wall_clock_sec: float,
    config: dict[str, Any],
) -> dict[str, Any]:
    return {
        "timestamp": _utc_now_iso(),
        "seed": int(seed),
        "wall_clock_sec": round(float(wall_clock_sec), 4),
        "mode": mode,
        "synthetic_quick_models": bool(mode == "quick"),
        "peak_rss_mb": round(_peak_rss_mb(), 2),
        "git_commit": _git_commit(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "config": config,
    }


def _safe_pearsonr(x: list[float], y: list[float]) -> float:
    ax = np.asarray(x, dtype=np.float64)
    ay = np.asarray(y, dtype=np.float64)
    if ax.size < 3 or np.std(ax) < 1e-12 or np.std(ay) < 1e-12:
        return 0.0
    r, _ = stats.pearsonr(ax, ay)
    return float(r) if math.isfinite(float(r)) else 0.0


def _safe_spearmanr(x: list[float], y: list[float]) -> float:
    ax = np.asarray(x, dtype=np.float64)
    ay = np.asarray(y, dtype=np.float64)
    if ax.size < 3 or np.std(ax) < 1e-12 or np.std(ay) < 1e-12:
        return 0.0
    r, _ = stats.spearmanr(ax, ay)
    return float(r) if math.isfinite(float(r)) else 0.0


def compute_derived_summary(probe_res: dict[str, Any]) -> dict[str, float | int]:
    """Compute additional aggregate metrics directly from `probe_res['layers']`."""
    layers = probe_res["layers"]
    n = len(layers)
    if n == 0:
        raise ValueError("probe_res['layers'] is empty")

    def _mean(key: str) -> float:
        return float(sum(float(layer[key]) for layer in layers) / n)

    bos_ratios = [float(layer["bos_norm_ratio"]) for layer in layers]
    erank_all = [float(layer["erank_all"]) for layer in layers]
    erank_non_bos = [float(layer["erank_non_bos"]) for layer in layers]
    sec_sinks = [float(layer["secondary_sink_max_non_bos"]) for layer in layers]

    max_bos_idx = int(np.argmax(bos_ratios))
    min_erank_all_idx = int(np.argmin(erank_all))
    min_erank_nb_idx = int(np.argmin(erank_non_bos))

    return {
        "mean_sink1_frac_heads": _mean("sink1_frac_heads"),
        "mean_frac_nop_heads": _mean("frac_nop_heads"),
        "mean_frac_broadcast_heads": _mean("frac_broadcast_heads"),
        "mean_sink_update_ratio": _mean("sink_update_ratio"),
        "mean_secondary_sink_max_non_bos": _mean("secondary_sink_max_non_bos"),
        "max_secondary_sink_max_non_bos": float(max(sec_sinks)),
        "mean_general_sink_herfindahl": _mean("general_sink_herfindahl"),
        "mean_general_sink_top1_non_bos": _mean("general_sink_top1_non_bos"),
        "mean_general_sink_top3_mass": _mean("general_sink_top3_mass"),
        "mean_attn_entropy_non_bos": _mean("attn_entropy_non_bos"),
        "mean_attn_ipr": _mean("attn_ipr_mean"),
        "max_bos_norm_ratio": float(bos_ratios[max_bos_idx]),
        "layer_of_max_bos_norm_ratio": max_bos_idx,
        "min_erank_all": float(erank_all[min_erank_all_idx]),
        "layer_of_min_erank_all": min_erank_all_idx,
        "min_erank_non_bos": float(erank_non_bos[min_erank_nb_idx]),
        "layer_of_min_erank_non_bos": min_erank_nb_idx,
        "mean_erank_bos_gap": float(
            sum(nb - al for nb, al in zip(erank_non_bos, erank_all)) / n
        ),
        "mean_channel_kurtosis_all": _mean("channel_kurtosis_all"),
        "mean_channel_kurtosis_non_bos": _mean("channel_kurtosis_non_bos"),
        "mean_non_bos_eigenvector_alignment": _mean("non_bos_eigenvector_alignment"),
        "mean_v_lambda_max_real": _mean("v_lambda_max_real"),
        "mean_v_spectral_gap": _mean("v_spectral_gap"),
    }


# ---------------------------------------------------------------------------
# Offline-Safe Quick-Mode Tiny HF Architectures (Zero Network Downloads)
# ---------------------------------------------------------------------------


class _ByteQuickTokenizer:
    """Minimal offline tokenizer mapping UTF-8 bytes into [3, vocab_size - 1]."""

    def __init__(self, vocab_size: int = 128) -> None:
        self.vocab_size = vocab_size
        self.bos_token_id = 1
        self.eos_token_id = 2

    def __call__(
        self,
        text: str,
        return_tensors: str = "pt",
        truncation: bool = True,
        max_length: int = 48,
        add_special_tokens: bool = True,
    ) -> dict[str, torch.Tensor]:
        raw = text.encode("utf-8")
        # Map bytes cleanly into [3, vocab_size - 1]
        span = max(1, self.vocab_size - 3)
        ids = [3 + (b % span) for b in raw]
        if add_special_tokens:
            ids = [self.bos_token_id] + ids
        if truncation and len(ids) > max_length:
            ids = ids[:max_length]
        return {"input_ids": torch.tensor([ids], dtype=torch.long)}


def _build_quick_tiny_model(arch: str, seed: int) -> Any:
    """Instantiate a tiny 4L/6L d=32 H=4 real HF architecture locally."""
    torch.manual_seed(seed)
    vocab = 128
    d = 32
    h = 4

    if arch == "gpt_neox":
        cfg = GPTNeoXConfig(
            vocab_size=vocab,
            hidden_size=d,
            num_hidden_layers=4,
            num_attention_heads=h,
            intermediate_size=64,
            max_position_embeddings=64,
            bos_token_id=1,
            eos_token_id=2,
        )
        return GPTNeoXForCausalLM(cfg)
    if arch == "qwen3":
        cfg = Qwen3Config(
            vocab_size=vocab,
            hidden_size=d,
            num_hidden_layers=4,
            num_attention_heads=h,
            num_key_value_heads=h,
            head_dim=d // h,
            intermediate_size=64,
            max_position_embeddings=64,
            bos_token_id=1,
            eos_token_id=2,
        )
        return Qwen3ForCausalLM(cfg)
    if arch == "olmo":
        cfg = OlmoConfig(
            vocab_size=vocab,
            hidden_size=d,
            num_hidden_layers=4,
            num_attention_heads=h,
            num_key_value_heads=h,
            intermediate_size=64,
            max_position_embeddings=64,
            bos_token_id=1,
            eos_token_id=2,
        )
        return OlmoForCausalLM(cfg)
    if arch == "olmo2":
        cfg = Olmo2Config(
            vocab_size=vocab,
            hidden_size=d,
            num_hidden_layers=4,
            num_attention_heads=h,
            num_key_value_heads=h,
            intermediate_size=64,
            max_position_embeddings=64,
            bos_token_id=1,
            eos_token_id=2,
        )
        return Olmo2ForCausalLM(cfg)
    if arch == "llama":
        cfg = LlamaConfig(
            vocab_size=vocab,
            hidden_size=d,
            num_hidden_layers=6,
            num_attention_heads=h,
            num_key_value_heads=2,
            intermediate_size=64,
            max_position_embeddings=64,
            bos_token_id=1,
            eos_token_id=2,
        )
        return LlamaForCausalLM(cfg)
    if arch == "gpt2":
        cfg = GPT2Config(
            vocab_size=vocab,
            n_embd=d,
            n_layer=4,
            n_head=h,
            n_inner=64,
            n_positions=64,
            bos_token_id=1,
            eos_token_id=2,
        )
        return GPT2LMHeadModel(cfg)
    raise ValueError(f"Unsupported quick arch: {arch!r}")


def _probe_quick_arch(
    *,
    arch: str,
    model_id: str,
    revision: str,
    seed: int,
    prompts: list[str],
    max_length: int,
    beta_multiplier: float = 1.0,
    ablate_bos: bool = False,
) -> dict[str, Any]:
    tok = _ByteQuickTokenizer(vocab_size=128)
    model = _build_quick_tiny_model(arch, seed)
    try:
        return probe_loaded_model(
            model=model,
            tokenizer=tok,  # type: ignore[arg-type]
            prompts=prompts,
            max_length=max_length,
            beta_multiplier=beta_multiplier,
            ablate_bos=ablate_bos,
            prepend_bos=True,
            model_id=model_id,
            revision=revision,
            dtype="float32",
        )
    finally:
        del model
        gc.collect()


def _load_hf_model_and_tokenizer(
    model_id: str, revision: str = "main", dtype: str = "float32"
) -> tuple[Any, Any]:
    dtype_map = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }
    torch_dtype = dtype_map[dtype]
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
    return model, tokenizer


# ---------------------------------------------------------------------------
# Experiment 2A: Pythia-70M vs. Marin Delphi-157M (Matched 6L / 512d)
# ---------------------------------------------------------------------------


def run_exp2a(
    *,
    quick: bool,
    seed: int,
    prompts: list[str],
    max_length: int,
    output_dir: Path,
    base_config: dict[str, Any],
) -> dict[str, Any]:
    print("[Exp 2A] Running Pythia-70M vs. Marin Delphi-157M trajectory...", flush=True)
    t0 = time.perf_counter()

    pythia_traj: list[dict[str, Any]] = []
    marin_traj: list[dict[str, Any]] = []

    if quick:
        quick_pythia_steps = [
            ("step0", 0, 0, seed + 10),
            ("step10000", 10_000, 20_971_520_000, seed + 11),
            ("step143000", 143_000, 299_892_736_000, seed + 12),
        ]
        for rev, step, toks, s in quick_pythia_steps:
            probe = _probe_quick_arch(
                arch="gpt_neox",
                model_id="quick-synthetic/pythia-70m",
                revision=rev,
                seed=s,
                prompts=prompts,
                max_length=max_length,
            )
            pythia_traj.append(
                {
                    "label": f"pythia_70m_{rev}",
                    "family": "pythia",
                    "optimizer": "AdamW",
                    "norm_type": "Pre-LN",
                    "qk_norm": False,
                    "step": step,
                    "tokens_seen_approx": toks,
                    "probe": probe,
                    "derived_summary": compute_derived_summary(probe),
                }
            )

        quick_marin = [
            ("marin_delphi_3e18", "3e18 (4.3B tok)", 4_300_000_000, seed + 20),
            ("marin_delphi_2e19", "2e19 (25.8B tok)", 25_800_000_000, seed + 21),
        ]
        for label, budget_label, toks, s in quick_marin:
            probe = _probe_quick_arch(
                arch="qwen3",
                model_id=f"quick-synthetic/{label}",
                revision="main",
                seed=s,
                prompts=prompts,
                max_length=max_length,
            )
            marin_traj.append(
                {
                    "label": label,
                    "family": "marin",
                    "optimizer": "AdamH",
                    "norm_type": "Pre-RMSNorm+QK-Norm",
                    "qk_norm": True,
                    "token_budget_label": budget_label,
                    "tokens_seen_approx": toks,
                    "probe": probe,
                    "derived_summary": compute_derived_summary(probe),
                }
            )
    else:
        for rev, step, toks in PYTHIA_REVISIONS:
            print(
                f"  -> Probing EleutherAI/pythia-70m@{rev} (RSS={_peak_rss_mb():.0f} MB)",
                flush=True,
            )
            probe = probe_hf_model(
                model_id="EleutherAI/pythia-70m",
                prompts=prompts,
                revision=rev,
                dtype="float32",
                max_length=max_length,
                prepend_bos=True,
            )
            pythia_traj.append(
                {
                    "label": f"pythia_70m_{rev}",
                    "family": "pythia",
                    "optimizer": "AdamW",
                    "norm_type": "Pre-LN",
                    "qk_norm": False,
                    "step": step,
                    "tokens_seen_approx": toks,
                    "probe": probe,
                    "derived_summary": compute_derived_summary(probe),
                }
            )

        for label, repo_id, budget_label, toks in MARIN_BUDGETS:
            print(
                f"  -> Probing {repo_id} (RSS={_peak_rss_mb():.0f} MB)",
                flush=True,
            )
            probe = probe_hf_model(
                model_id=repo_id,
                prompts=prompts,
                revision="main",
                dtype="float32",
                max_length=max_length,
                prepend_bos=True,
            )
            marin_traj.append(
                {
                    "label": label,
                    "family": "marin",
                    "optimizer": "AdamH",
                    "norm_type": "Pre-RMSNorm+QK-Norm",
                    "qk_norm": True,
                    "token_budget_label": budget_label,
                    "tokens_seen_approx": toks,
                    "probe": probe,
                    "derived_summary": compute_derived_summary(probe),
                }
            )

    pythia_final = pythia_traj[-1]
    marin_final = marin_traj[-1]

    # First Pythia step where max_sink1 >= 0.3 (or -1 if never reached)
    onset_step = -1
    for entry in pythia_traj:
        if float(entry["probe"]["summary"]["max_sink1"]) >= 0.3:
            onset_step = int(entry["step"])
            break

    comparison_summary = {
        "pythia_final_mean_sink1": float(pythia_final["probe"]["summary"]["mean_sink1"]),
        "marin_final_mean_sink1": float(marin_final["probe"]["summary"]["mean_sink1"]),
        "pythia_final_max_sink1": float(pythia_final["probe"]["summary"]["max_sink1"]),
        "marin_final_max_sink1": float(marin_final["probe"]["summary"]["max_sink1"]),
        "pythia_final_mean_logit_spread_allrows": float(
            pythia_final["probe"]["summary"]["mean_logit_spread_allrows"]
        ),
        "marin_final_mean_logit_spread_allrows": float(
            marin_final["probe"]["summary"]["mean_logit_spread_allrows"]
        ),
        "pythia_final_mean_rho_v_sink": float(
            pythia_final["probe"]["summary"]["mean_rho_v_sink"]
        ),
        "marin_final_mean_rho_v_sink": float(
            marin_final["probe"]["summary"]["mean_rho_v_sink"]
        ),
        "pythia_final_frac_nop_heads": float(
            pythia_final["derived_summary"]["mean_frac_nop_heads"]
        ),
        "marin_final_frac_nop_heads": float(
            marin_final["derived_summary"]["mean_frac_nop_heads"]
        ),
        "pythia_final_mean_cosine_non_bos": float(
            pythia_final["probe"]["summary"]["mean_cosine_non_bos"]
        ),
        "marin_final_mean_cosine_non_bos": float(
            marin_final["probe"]["summary"]["mean_cosine_non_bos"]
        ),
        "pythia_sink_onset_step": onset_step,
    }

    wall_sec = time.perf_counter() - t0
    result = {
        "metadata": _build_metadata(
            mode="quick" if quick else "full",
            seed=seed,
            wall_clock_sec=wall_sec,
            config=base_config,
        ),
        "pythia_trajectory": pythia_traj,
        "marin_delphi_trajectory": marin_traj,
        "comparison_summary": comparison_summary,
    }
    _write_json_strict(output_dir / "exp2a_pythia_vs_marin.json", result)
    print(f"[Exp 2A] Saved exp2a_pythia_vs_marin.json ({wall_sec:.1f}s)", flush=True)
    return result


# ---------------------------------------------------------------------------
# Experiment 2B: OLMo-1B vs. OLMo-2-0425-1B (1B Scale, bfloat16, Cache Prune)
# ---------------------------------------------------------------------------


def run_exp2b(
    *,
    quick: bool,
    seed: int,
    prompts: list[str],
    max_length_1b: int,
    output_dir: Path,
    base_config: dict[str, Any],
    resume: bool = False,
    max_1b_per_run: int = 0,
) -> dict[str, Any] | None:
    print("[Exp 2B] Running OLMo-1B vs. OLMo-2-0425-1B ablation...", flush=True)
    t0 = time.perf_counter()

    partial_path = output_dir / ".exp2b_partial.json"
    models: dict[str, dict[str, Any]] = {}
    if resume and not quick and partial_path.exists():
        models = json.loads(partial_path.read_text(encoding="utf-8")).get("models", {})
        print(
            f"  -> Loaded {len(models)} partial 1B model(s) from {partial_path.name}: {list(models.keys())}",
            flush=True,
        )

    if quick:
        specs = [
            (
                "olmo1_1b_final",
                "olmo",
                "quick-synthetic/olmo-1b",
                "main",
                "OLMo-1B (Pre-LN, no QK-Norm)",
                "Pre-LN",
                False,
                "final",
                seed + 30,
            ),
            (
                "olmo2_1b_step0",
                "olmo2",
                "quick-synthetic/olmo2-1b-early",
                "stage1-step0-tokens0B",
                "OLMo-2-1B (Post-RMSNorm + QK-Norm)",
                "Post-RMSNorm+QK-Norm",
                True,
                "step0_0B",
                seed + 31,
            ),
            (
                "olmo2_1b_step5000",
                "olmo2",
                "quick-synthetic/olmo2-1b-early",
                "stage1-step5000-tokens11B",
                "OLMo-2-1B (Post-RMSNorm + QK-Norm)",
                "Post-RMSNorm+QK-Norm",
                True,
                "step5000_11B",
                seed + 32,
            ),
            (
                "olmo2_1b_final",
                "olmo2",
                "quick-synthetic/olmo2-1b",
                "main",
                "OLMo-2-1B (Post-RMSNorm + QK-Norm)",
                "Post-RMSNorm+QK-Norm",
                True,
                "final",
                seed + 33,
            ),
        ]
        for (
            key,
            arch,
            mid,
            rev,
            arch_desc,
            norm_type,
            qk_norm,
            stage_label,
            s,
        ) in specs:
            probe = _probe_quick_arch(
                arch=arch,
                model_id=mid,
                revision=rev,
                seed=s,
                prompts=prompts,
                max_length=max_length_1b,
            )
            models[key] = {
                "family": "olmo" if arch == "olmo" else "olmo2",
                "architecture": arch_desc,
                "optimizer": "AdamW",
                "norm_type": norm_type,
                "qk_norm": qk_norm,
                "stage_label": stage_label,
                "probe": probe,
                "derived_summary": compute_derived_summary(probe),
            }
    else:
        full_specs = [
            (
                "olmo1_1b_final",
                "allenai/OLMo-1B-hf",
                "main",
                "olmo",
                "OLMo-1B (Pre-LN, no QK-Norm)",
                "Pre-LN",
                False,
                "final",
            ),
            (
                "olmo2_1b_step0",
                "allenai/OLMo-2-0425-1B-early-training",
                "stage1-step0-tokens0B",
                "olmo2",
                "OLMo-2-1B (Post-RMSNorm + QK-Norm)",
                "Post-RMSNorm+QK-Norm",
                True,
                "step0_0B",
            ),
            (
                "olmo2_1b_step5000",
                "allenai/OLMo-2-0425-1B-early-training",
                "stage1-step5000-tokens11B",
                "olmo2",
                "OLMo-2-1B (Post-RMSNorm + QK-Norm)",
                "Post-RMSNorm+QK-Norm",
                True,
                "step5000_11B",
            ),
            (
                "olmo2_1b_final",
                "allenai/OLMo-2-0425-1B",
                "main",
                "olmo2",
                "OLMo-2-1B (Post-RMSNorm + QK-Norm)",
                "Post-RMSNorm+QK-Norm",
                True,
                "final",
            ),
        ]

        probed_this_run = 0
        for (
            key,
            repo_id,
            rev,
            family,
            arch_desc,
            norm_type,
            qk_norm,
            stage_label,
        ) in full_specs:
            if key in models:
                print(f"  -> Skipping already-probed {key}", flush=True)
                continue
            if max_1b_per_run > 0 and probed_this_run >= max_1b_per_run:
                print(
                    f"  -> Reached --max-1b-per-run={max_1b_per_run}; saved partial progress ({len(models)}/4).",
                    flush=True,
                )
                return None

            print(
                f"  -> Probing {repo_id}@{rev} in bfloat16 "
                f"(RSS={_peak_rss_mb():.0f} MB, HF cache={_hf_cache_size_mb():.0f} MB)",
                flush=True,
            )
            try:
                probe = probe_hf_model(
                    model_id=repo_id,
                    prompts=prompts,
                    revision=rev,
                    dtype="bfloat16",
                    max_length=max_length_1b,
                    prepend_bos=True,
                )
            finally:
                gc.collect()
                freed = prune_hf_cache(repo_id)
                print(
                    f"     Pruned HF cache for {repo_id}: freed {freed / (1024**2):.1f} MB "
                    f"(RSS={_peak_rss_mb():.0f} MB, HF cache={_hf_cache_size_mb():.0f} MB)",
                    flush=True,
                )

            models[key] = {
                "family": family,
                "architecture": arch_desc,
                "optimizer": "AdamW",
                "norm_type": norm_type,
                "qk_norm": qk_norm,
                "stage_label": stage_label,
                "probe": probe,
                "derived_summary": compute_derived_summary(probe),
            }
            probed_this_run += 1
            _write_json_strict(partial_path, {"models": models})
            print(
                f"     Saved incremental checkpoint ({len(models)}/4) to {partial_path.name}",
                flush=True,
            )

        if partial_path.exists():
            partial_path.unlink()

    # Layer-wise deltas: OLMo-2 final minus OLMo-1 final
    l1 = models["olmo1_1b_final"]["probe"]["layers"]
    l2 = models["olmo2_1b_final"]["probe"]["layers"]
    n_common = min(len(l1), len(l2))
    delta_keys = [
        "sink1_mean",
        "rho_v_sink",
        "logit_spread_allrows",
        "attn_entropy_mean",
        "erank_all",
        "erank_non_bos",
        "cosine_non_bos_mean",
        "bos_norm_ratio",
    ]
    layerwise_deltas: dict[str, Any] = {"layers": list(range(n_common))}
    for k in delta_keys:
        layerwise_deltas[k] = [
            float(l2[i][k]) - float(l1[i][k]) for i in range(n_common)
        ]

    s1 = models["olmo1_1b_final"]["probe"]["summary"]
    s2 = models["olmo2_1b_final"]["probe"]["summary"]
    d1 = models["olmo1_1b_final"]["derived_summary"]
    d2 = models["olmo2_1b_final"]["derived_summary"]

    comparison_summary = {
        "delta_mean_sink1": float(s2["mean_sink1"]) - float(s1["mean_sink1"]),
        "delta_mean_logit_spread_allrows": float(s2["mean_logit_spread_allrows"])
        - float(s1["mean_logit_spread_allrows"]),
        "delta_mean_rho_v_sink": float(s2["mean_rho_v_sink"])
        - float(s1["mean_rho_v_sink"]),
        "delta_mean_erank_non_bos": float(s2["mean_erank_non_bos"])
        - float(s1["mean_erank_non_bos"]),
        "delta_max_bos_norm_ratio": float(d2["max_bos_norm_ratio"])
        - float(d1["max_bos_norm_ratio"]),
        "olmo1_mean_sink1": float(s1["mean_sink1"]),
        "olmo2_final_mean_sink1": float(s2["mean_sink1"]),
        "olmo2_step0_mean_sink1": float(
            models["olmo2_1b_step0"]["probe"]["summary"]["mean_sink1"]
        ),
        "olmo2_step5000_mean_sink1": float(
            models["olmo2_1b_step5000"]["probe"]["summary"]["mean_sink1"]
        ),
    }

    wall_sec = time.perf_counter() - t0
    result = {
        "metadata": _build_metadata(
            mode="quick" if quick else "full",
            seed=seed,
            wall_clock_sec=wall_sec,
            config=base_config,
        ),
        "models": models,
        "layerwise_deltas_olmo2_minus_olmo1": layerwise_deltas,
        "comparison_summary": comparison_summary,
    }
    _write_json_strict(output_dir / "exp2b_olmo1_vs_olmo2.json", result)
    print(f"[Exp 2B] Saved exp2b_olmo1_vs_olmo2.json ({wall_sec:.1f}s)", flush=True)
    return result


# ---------------------------------------------------------------------------
# Experiment 2C: Depth Dynamics, Compression-Valley Decoupling & General Sinks
# ---------------------------------------------------------------------------


def run_exp2c(
    *,
    quick: bool,
    seed: int,
    prompts: list[str],
    max_length: int,
    exp2a: dict[str, Any],
    exp2b: dict[str, Any],
    output_dir: Path,
    base_config: dict[str, Any],
) -> dict[str, Any]:
    print("[Exp 2C] Running depth dynamics & general sink taxonomy...", flush=True)
    t0 = time.perf_counter()

    fresh_probes: dict[str, dict[str, Any]] = {}

    if quick:
        smol_probe = _probe_quick_arch(
            arch="llama",
            model_id="quick-synthetic/smollm2-135m",
            revision="main",
            seed=seed + 40,
            prompts=prompts,
            max_length=max_length,
        )
        gpt2_probe = _probe_quick_arch(
            arch="gpt2",
            model_id="quick-synthetic/gpt2",
            revision="main",
            seed=seed + 41,
            prompts=prompts,
            max_length=max_length,
        )
    else:
        print(
            f"  -> Probing HuggingFaceTB/SmolLM2-135M (RSS={_peak_rss_mb():.0f} MB)",
            flush=True,
        )
        smol_probe = probe_hf_model(
            model_id="HuggingFaceTB/SmolLM2-135M",
            prompts=prompts,
            revision="main",
            dtype="float32",
            max_length=max_length,
            prepend_bos=True,
        )
        print(
            f"  -> Probing openai-community/gpt2 (RSS={_peak_rss_mb():.0f} MB)",
            flush=True,
        )
        gpt2_probe = probe_hf_model(
            model_id="openai-community/gpt2",
            prompts=prompts,
            revision="main",
            dtype="float32",
            max_length=max_length,
            prepend_bos=True,
        )

    fresh_probes["smollm2_135m"] = {
        "family": "smollm2",
        "optimizer": "AdamW",
        "norm_type": "Pre-RMSNorm",
        "qk_norm": False,
        "probe": smol_probe,
        "derived_summary": compute_derived_summary(smol_probe),
    }
    fresh_probes["gpt2"] = {
        "family": "gpt2",
        "optimizer": "AdamW",
        "norm_type": "Pre-LN",
        "qk_norm": False,
        "probe": gpt2_probe,
        "derived_summary": compute_derived_summary(gpt2_probe),
    }

    # Assemble all 6 final-checkpoint models across families
    all_models: dict[str, tuple[str, dict[str, Any], dict[str, Any]]] = {
        "pythia_70m_final": (
            "pythia",
            exp2a["pythia_trajectory"][-1]["probe"],
            exp2a["pythia_trajectory"][-1]["derived_summary"],
        ),
        "marin_delphi_final": (
            "marin",
            exp2a["marin_delphi_trajectory"][-1]["probe"],
            exp2a["marin_delphi_trajectory"][-1]["derived_summary"],
        ),
        "olmo1_1b_final": (
            "olmo",
            exp2b["models"]["olmo1_1b_final"]["probe"],
            exp2b["models"]["olmo1_1b_final"]["derived_summary"],
        ),
        "olmo2_1b_final": (
            "olmo2_final",
            exp2b["models"]["olmo2_1b_final"]["probe"],
            exp2b["models"]["olmo2_1b_final"]["derived_summary"],
        ),
        "smollm2_135m": (
            "smollm2",
            fresh_probes["smollm2_135m"]["probe"],
            fresh_probes["smollm2_135m"]["derived_summary"],
        ),
        "gpt2": (
            "gpt2",
            fresh_probes["gpt2"]["probe"],
            fresh_probes["gpt2"]["derived_summary"],
        ),
    }

    depth_decoupling: dict[str, dict[str, Any]] = {}
    general_sink_taxonomy: dict[str, dict[str, float]] = {}
    layerwise_correlations: dict[str, dict[str, float]] = {}

    for key, (fam, probe, derived) in all_models.items():
        layers = probe["layers"]
        n_l = len(layers)
        erank_all = [float(l["erank_all"]) for l in layers]
        erank_nb = [float(l["erank_non_bos"]) for l in layers]
        erank_gap = [nb - al for nb, al in zip(erank_nb, erank_all)]
        bos_norm = [float(l["bos_norm_ratio"]) for l in layers]
        cos_nb = [float(l["cosine_non_bos_mean"]) for l in layers]
        cos_bos = [float(l["cosine_to_bos_mean"]) for l in layers]
        sink1 = [float(l["sink1_mean"]) for l in layers]
        rho_v = [float(l["rho_v_sink"]) for l in layers]
        sec_sink = [float(l["secondary_sink_max_non_bos"]) for l in layers]
        beta_std = [float(l["logit_spread_allrows"]) for l in layers]
        ent = [float(l["attn_entropy_mean"]) for l in layers]

        depth_decoupling[key] = {
            "family": fam,
            "n_layers": n_l,
            "depth_frac": [float((i + 1) / n_l) for i in range(n_l)],
            "erank_all": erank_all,
            "erank_non_bos": erank_nb,
            "erank_bos_gap": erank_gap,
            "bos_norm_ratio": bos_norm,
            "cosine_non_bos_mean": cos_nb,
            "cosine_to_bos_mean": cos_bos,
            "sink1_mean": sink1,
            "rho_v_sink": rho_v,
            "secondary_sink_max_non_bos": sec_sink,
            "anisotropy_top1_sv_ratio_all": [
                float(l["anisotropy_top1_sv_ratio_all"]) for l in layers
            ],
            "anisotropy_top1_sv_ratio_non_bos": [
                float(l["anisotropy_top1_sv_ratio_non_bos"]) for l in layers
            ],
        }

        ps = probe["summary"]
        general_sink_taxonomy[key] = {
            "mean_sink1": float(ps["mean_sink1"]),
            "max_sink1": float(ps["max_sink1"]),
            "mean_secondary_sink_max_non_bos": float(
                derived["mean_secondary_sink_max_non_bos"]
            ),
            "mean_general_sink_top1_non_bos": float(
                derived["mean_general_sink_top1_non_bos"]
            ),
            "mean_general_sink_top3_mass": float(
                derived["mean_general_sink_top3_mass"]
            ),
            "mean_general_sink_herfindahl": float(
                derived["mean_general_sink_herfindahl"]
            ),
            "mean_rho_v_sink": float(ps["mean_rho_v_sink"]),
            "mean_sink_update_ratio": float(derived["mean_sink_update_ratio"]),
            "mean_frac_nop_heads": float(derived["mean_frac_nop_heads"]),
            "mean_frac_broadcast_heads": float(derived["mean_frac_broadcast_heads"]),
            "mean_non_bos_eigenvector_alignment": float(
                derived["mean_non_bos_eigenvector_alignment"]
            ),
        }

        layerwise_correlations[key] = {
            "pearson_sink1_vs_cosine_non_bos": _safe_pearsonr(sink1, cos_nb),
            "spearman_sink1_vs_cosine_non_bos": _safe_spearmanr(sink1, cos_nb),
            "pearson_bos_norm_vs_erank_gap": _safe_pearsonr(bos_norm, erank_gap),
            # G14: pilot-only legacy terminology (v2 pipeline uses logit_spread / logit_gap).
            "pearson_beta_eff_vs_attn_entropy": _safe_pearsonr(beta_std, ent),
        }

    wall_sec = time.perf_counter() - t0
    result = {
        "metadata": _build_metadata(
            mode="quick" if quick else "full",
            seed=seed,
            wall_clock_sec=wall_sec,
            config=base_config,
        ),
        "fresh_probes": fresh_probes,
        "depth_decoupling": depth_decoupling,
        "general_sink_taxonomy": general_sink_taxonomy,
        "layerwise_correlations": layerwise_correlations,
    }
    _write_json_strict(output_dir / "exp2c_depth_and_sinks.json", result)
    print(f"[Exp 2C] Saved exp2c_depth_and_sinks.json ({wall_sec:.1f}s)", flush=True)
    return result


# ---------------------------------------------------------------------------
# Experiment 2D: Causal Interventions (beta_multiplier Sweep & BOS Ablation)
# ---------------------------------------------------------------------------


def run_exp2d(
    *,
    quick: bool,
    seed: int,
    prompts: list[str],
    max_length: int,
    exp2a: dict[str, Any],
    exp2c: dict[str, Any],
    output_dir: Path,
    base_config: dict[str, Any],
) -> dict[str, Any]:
    print("[Exp 2D] Running causal beta-scaling & BOS-ablation interventions...", flush=True)
    t0 = time.perf_counter()

    betas = BETA_MULTIPLIERS_QUICK if quick else BETA_MULTIPLIERS_FULL
    beta_sweep: dict[str, list[dict[str, Any]]] = {}
    bos_ablation: dict[str, dict[str, Any]] = {}

    if quick:
        targets = [
            (
                "pythia_70m_final",
                "gpt_neox",
                "quick-synthetic/pythia-70m",
                "step143000",
                seed + 12,
                exp2a["pythia_trajectory"][-1]["probe"],
            ),
            (
                "marin_delphi_final",
                "qwen3",
                "quick-synthetic/marin_delphi_2e19",
                "main",
                seed + 21,
                exp2a["marin_delphi_trajectory"][-1]["probe"],
            ),
        ]
        target_keys = [t[0] for t in targets]
        tok = _ByteQuickTokenizer(vocab_size=128)
        for key, arch, mid, rev, s, existing_base in targets:
            model = _build_quick_tiny_model(arch, s)
            try:
                sweep_entries: list[dict[str, Any]] = []
                base_probe: dict[str, Any] | None = None
                for beta in betas:
                    if abs(beta - 1.0) < 1e-9:
                        p = existing_base
                        base_probe = p
                    else:
                        p = probe_loaded_model(
                            model=model,
                            tokenizer=tok,  # type: ignore[arg-type]
                            prompts=prompts,
                            max_length=max_length,
                            beta_multiplier=beta,
                            ablate_bos=False,
                            prepend_bos=True,
                            model_id=mid,
                            revision=rev,
                            dtype="float32",
                        )
                    sweep_entries.append(
                        {
                            "beta_multiplier": float(beta),
                            "probe": p,
                            "derived_summary": compute_derived_summary(p),
                        }
                    )
                beta_sweep[key] = sweep_entries

                abl_probe = probe_loaded_model(
                    model=model,
                    tokenizer=tok,  # type: ignore[arg-type]
                    prompts=prompts,
                    max_length=max_length,
                    beta_multiplier=1.0,
                    ablate_bos=True,
                    prepend_bos=True,
                    model_id=mid,
                    revision=rev,
                    dtype="float32",
                )
                assert base_probe is not None
                bos_ablation[key] = _build_bos_ablation_entry(base_probe, abl_probe)
            finally:
                del model
                gc.collect()
    else:
        full_targets = [
            (
                "pythia_70m_final",
                "EleutherAI/pythia-70m",
                "step143000",
                exp2a["pythia_trajectory"][-1]["probe"],
            ),
            (
                "marin_delphi_final",
                "marin-community/delphi-2e19-157Mparams-25.8Btokens",
                "main",
                exp2a["marin_delphi_trajectory"][-1]["probe"],
            ),
            (
                "smollm2_135m",
                "HuggingFaceTB/SmolLM2-135M",
                "main",
                exp2c["fresh_probes"]["smollm2_135m"]["probe"],
            ),
        ]
        target_keys = [t[0] for t in full_targets]

        for key, repo_id, rev, existing_base in full_targets:
            print(
                f"  -> Loading {repo_id}@{rev} ONCE for interventions (RSS={_peak_rss_mb():.0f} MB)",
                flush=True,
            )
            model, tokenizer = _load_hf_model_and_tokenizer(
                repo_id, revision=rev, dtype="float32"
            )
            try:
                sweep_entries = []
                base_probe = None
                for beta in betas:
                    if abs(beta - 1.0) < 1e-9:
                        p = existing_base
                        base_probe = p
                        print(f"     beta={beta:.2f}: reusing baseline probe", flush=True)
                    else:
                        print(f"     beta={beta:.2f}: probing...", flush=True)
                        p = probe_loaded_model(
                            model=model,
                            tokenizer=tokenizer,
                            prompts=prompts,
                            max_length=max_length,
                            beta_multiplier=beta,
                            ablate_bos=False,
                            prepend_bos=True,
                            model_id=repo_id,
                            revision=rev,
                            dtype="float32",
                        )
                    sweep_entries.append(
                        {
                            "beta_multiplier": float(beta),
                            "probe": p,
                            "derived_summary": compute_derived_summary(p),
                        }
                    )
                beta_sweep[key] = sweep_entries

                print("     ablate_bos=True (beta=1.0): probing...", flush=True)
                abl_probe = probe_loaded_model(
                    model=model,
                    tokenizer=tokenizer,
                    prompts=prompts,
                    max_length=max_length,
                    beta_multiplier=1.0,
                    ablate_bos=True,
                    prepend_bos=True,
                    model_id=repo_id,
                    revision=rev,
                    dtype="float32",
                )
                assert base_probe is not None
                bos_ablation[key] = _build_bos_ablation_entry(base_probe, abl_probe)
            finally:
                del model
                del tokenizer
                gc.collect()

    wall_sec = time.perf_counter() - t0
    result = {
        "metadata": _build_metadata(
            mode="quick" if quick else "full",
            seed=seed,
            wall_clock_sec=wall_sec,
            config=base_config,
        ),
        "beta_multipliers": [float(b) for b in betas],
        "target_models": target_keys,
        "beta_sweep": beta_sweep,
        "bos_ablation": bos_ablation,
    }
    _write_json_strict(output_dir / "exp2d_interventions.json", result)
    print(f"[Exp 2D] Saved exp2d_interventions.json ({wall_sec:.1f}s)", flush=True)
    return result


def _build_bos_ablation_entry(
    base_probe: dict[str, Any], abl_probe: dict[str, Any]
) -> dict[str, Any]:
    bs = base_probe["summary"]
    as_ = abl_probe["summary"]
    bd = compute_derived_summary(base_probe)
    ad = compute_derived_summary(abl_probe)
    return {
        "baseline": base_probe,
        "ablated": abl_probe,
        "baseline_derived": bd,
        "ablated_derived": ad,
        "deltas": {
            "delta_mean_sink1": float(as_["mean_sink1"]) - float(bs["mean_sink1"]),
            "delta_mean_secondary_sink_max_non_bos": float(
                ad["mean_secondary_sink_max_non_bos"]
            )
            - float(bd["mean_secondary_sink_max_non_bos"]),
            "delta_mean_attn_entropy": float(as_["mean_attn_entropy"])
            - float(bs["mean_attn_entropy"]),
            "delta_mean_attn_entropy_non_bos": float(ad["mean_attn_entropy_non_bos"])
            - float(bd["mean_attn_entropy_non_bos"]),
            "delta_mean_erank_all": float(as_["mean_erank_all"])
            - float(bs["mean_erank_all"]),
            "delta_mean_erank_non_bos": float(as_["mean_erank_non_bos"])
            - float(bs["mean_erank_non_bos"]),
            "delta_mean_cosine_non_bos": float(as_["mean_cosine_non_bos"])
            - float(bs["mean_cosine_non_bos"]),
            "delta_max_bos_norm_ratio": float(ad["max_bos_norm_ratio"])
            - float(bd["max_bos_norm_ratio"]),
        },
    }


# ---------------------------------------------------------------------------
# Publication-Quality Plotting Suite (4 Figures, Okabe-Ito Palette)
# ---------------------------------------------------------------------------


def _apply_pub_style(quick: bool) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "savefig.dpi": 150 if quick else 200,
            "savefig.bbox": "tight",
        }
    )


def _plot_exp2a(exp2a: dict[str, Any], fig_dir: Path, quick: bool) -> Path:
    _apply_pub_style(quick)
    pythia = exp2a["pythia_trajectory"]
    marin = exp2a["marin_delphi_trajectory"]

    p_labels = [f"step{e['step']//1000}k" if e["step"] >= 1000 else "step0" for e in pythia]
    m_labels = [e["token_budget_label"].split()[0] for e in marin]
    all_x_labels = [f"Pythia\n{l}" for l in p_labels] + [f"Marin\n{l}" for l in m_labels]
    p_x = np.arange(len(pythia))
    m_x = np.arange(len(pythia), len(pythia) + len(marin))
    sep_x = len(pythia) - 0.5

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.2))
    title = "Training Dynamics: Pythia-70M (Pre-LN, AdamW) vs. Marin Delphi-157M (QK-Norm, AdamH)"
    if quick:
        title += "\n[QUICK SMOKE MODE — tiny untrained HF architectures]"
    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=0.99)

    # (a) First-token sink emergence
    ax = axes[0, 0]
    ax.plot(
        p_x,
        [e["probe"]["summary"]["mean_sink1"] for e in pythia],
        color=FAMILY_COLORS["pythia"],
        marker="o",
        lw=2.0,
        label="Pythia mean Sink1",
    )
    ax.plot(
        p_x,
        [e["probe"]["summary"]["max_sink1"] for e in pythia],
        color=FAMILY_COLORS["pythia"],
        marker="o",
        ls="--",
        lw=1.6,
        alpha=0.8,
        label="Pythia max Sink1",
    )
    ax.plot(
        m_x,
        [e["probe"]["summary"]["mean_sink1"] for e in marin],
        color=FAMILY_COLORS["marin"],
        marker="s",
        lw=2.0,
        label="Marin mean Sink1",
    )
    ax.plot(
        m_x,
        [e["probe"]["summary"]["max_sink1"] for e in marin],
        color=FAMILY_COLORS["marin"],
        marker="s",
        ls="--",
        lw=1.6,
        alpha=0.8,
        label="Marin max Sink1",
    )
    ax.axhline(0.3, color="#333333", ls=":", lw=1.2, label="Sink threshold (0.3)")
    ax.axvline(sep_x, color="#666666", ls="-.", lw=1.0, alpha=0.6)
    ax.set_xticks(range(len(all_x_labels)))
    ax.set_xticklabels(all_x_labels, fontsize=8.5)
    ax.set_ylabel("First-token attention mass (Sink1)")
    ax.set_title("(a) First-Token Sink Emergence")
    ax.legend(loc="best", frameon=True, framealpha=0.88)

    # (b) Effective inverse temperature (pilot-only legacy beta_eff label; v2 uses logit_spread / logit_gap)
    ax = axes[0, 1]
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l1 = ax.plot(
        p_x,
        [e["probe"]["summary"]["mean_logit_spread_allrows"] for e in pythia],
        color=FAMILY_COLORS["pythia"],
        marker="o",
        lw=2.0,
        label="Pythia pilot beta_eff (v2: logit_spread)",
    )
    l2 = ax.plot(
        m_x,
        [e["probe"]["summary"]["mean_logit_spread_allrows"] for e in marin],
        color=FAMILY_COLORS["marin"],
        marker="s",
        lw=2.0,
        label="Marin pilot beta_eff (v2: logit_spread)",
    )
    l3 = ax2.plot(
        p_x,
        [e["probe"]["summary"]["mean_logit_gap_allrows"] for e in pythia],
        color=FAMILY_COLORS["pythia"],
        marker="^",
        ls=":",
        lw=1.5,
        alpha=0.75,
        label="Pythia max logit (R)",
    )
    l4 = ax2.plot(
        m_x,
        [e["probe"]["summary"]["mean_logit_gap_allrows"] for e in marin],
        color=FAMILY_COLORS["marin"],
        marker="^",
        ls=":",
        lw=1.5,
        alpha=0.75,
        label="Marin max logit (R)",
    )
    ax.axvline(sep_x, color="#666666", ls="-.", lw=1.0, alpha=0.6)
    ax.set_xticks(range(len(all_x_labels)))
    ax.set_xticklabels(all_x_labels, fontsize=8.5)
    ax.set_ylabel("Effective temperature beta_eff (pilot legacy; v2: logit_spread)")
    ax2.set_ylabel("Mean max pre-softmax logit")
    ax.set_title("(b) Effective Inverse Temperature Control (Pilot Legacy Labels)")
    lines = l1 + l2 + l3 + l4
    ax.legend(lines, [l.get_label() for l in lines], loc="best", frameon=True, framealpha=0.88)

    # (c) NOP vs Broadcast sink disambiguation
    ax = axes[1, 0]
    ax.plot(
        p_x,
        [e["probe"]["summary"]["mean_rho_v_sink"] for e in pythia],
        color=FAMILY_COLORS["pythia"],
        marker="o",
        lw=2.0,
        label="Pythia rho_V(sink)",
    )
    ax.plot(
        m_x,
        [e["probe"]["summary"]["mean_rho_v_sink"] for e in marin],
        color=FAMILY_COLORS["marin"],
        marker="s",
        lw=2.0,
        label="Marin rho_V(sink)",
    )
    ax.axhline(0.5, color="#333333", ls="--", lw=1.2, label="NOP / Broadcast boundary (0.5)")
    ax.axhspan(0.0, 0.5, color="#E69F00", alpha=0.08)
    ax.axvline(sep_x, color="#666666", ls="-.", lw=1.0, alpha=0.6)
    ax.set_xticks(range(len(all_x_labels)))
    ax.set_xticklabels(all_x_labels, fontsize=8.5)
    ax.set_ylabel("Value-norm ratio rho_V = ||v_0|| / median ||v_j||")
    ax.set_title("(c) NOP (<0.5) vs. Broadcast (>=0.5) Sink Mechanism")
    pf_nop = pythia[-1]["derived_summary"]["mean_frac_nop_heads"]
    pf_bc = pythia[-1]["derived_summary"]["mean_frac_broadcast_heads"]
    mf_nop = marin[-1]["derived_summary"]["mean_frac_nop_heads"]
    mf_bc = marin[-1]["derived_summary"]["mean_frac_broadcast_heads"]
    ax.text(
        0.98,
        0.95,
        f"Final heads (NOP / Broadcast):\n"
        f"Pythia: {pf_nop:.2f} / {pf_bc:.2f}\n"
        f"Marin:  {mf_nop:.2f} / {mf_bc:.2f}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.9},
    )
    ax.legend(loc="lower right", frameon=True, framealpha=0.88)

    # (d) Decoupled residual geometry
    ax = axes[1, 1]
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l1 = ax.plot(
        p_x,
        [e["probe"]["summary"]["mean_erank_non_bos"] for e in pythia],
        color=FAMILY_COLORS["pythia"],
        marker="o",
        lw=2.0,
        label="Pythia eRank (non-BOS)",
    )
    l2 = ax.plot(
        p_x,
        [e["probe"]["summary"]["mean_erank_all"] for e in pythia],
        color=FAMILY_COLORS["pythia"],
        marker="o",
        ls="--",
        lw=1.5,
        alpha=0.75,
        label="Pythia eRank (all)",
    )
    l3 = ax.plot(
        m_x,
        [e["probe"]["summary"]["mean_erank_non_bos"] for e in marin],
        color=FAMILY_COLORS["marin"],
        marker="s",
        lw=2.0,
        label="Marin eRank (non-BOS)",
    )
    l4 = ax.plot(
        m_x,
        [e["probe"]["summary"]["mean_erank_all"] for e in marin],
        color=FAMILY_COLORS["marin"],
        marker="s",
        ls="--",
        lw=1.5,
        alpha=0.75,
        label="Marin eRank (all)",
    )
    l5 = ax2.plot(
        p_x,
        [e["probe"]["summary"]["mean_cosine_non_bos"] for e in pythia],
        color="#009E73",
        marker="d",
        ls=":",
        lw=1.8,
        label="Pythia cos(non-BOS) (R)",
    )
    l6 = ax2.plot(
        m_x,
        [e["probe"]["summary"]["mean_cosine_non_bos"] for e in marin],
        color="#CC79A7",
        marker="d",
        ls=":",
        lw=1.8,
        label="Marin cos(non-BOS) (R)",
    )
    ax.axvline(sep_x, color="#666666", ls="-.", lw=1.0, alpha=0.6)
    ax.set_xticks(range(len(all_x_labels)))
    ax.set_xticklabels(all_x_labels, fontsize=8.5)
    ax.set_ylabel("Effective rank (eRank)")
    ax2.set_ylabel("Mean pairwise cosine (non-BOS)")
    ax.set_title("(d) Decoupled Residual Rank & Spherical Clustering")
    lines = l1 + l2 + l3 + l4 + l5 + l6
    ax.legend(
        lines,
        [l.get_label() for l in lines],
        loc="best",
        fontsize=7.5,
        frameon=True,
        framealpha=0.88,
    )

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = fig_dir / "exp2a_pythia_vs_marin_trajectory.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def _plot_exp2b(exp2b: dict[str, Any], fig_dir: Path, quick: bool) -> Path:
    _apply_pub_style(quick)
    models = exp2b["models"]

    series = [
        (
            "olmo1_1b_final",
            "OLMo-1B (Pre-LN, final)",
            FAMILY_COLORS["olmo"],
            FAMILY_MARKERS["olmo"],
            "-",
        ),
        (
            "olmo2_1b_step0",
            "OLMo-2-1B (step0 / 0B)",
            FAMILY_COLORS["olmo2_early0"],
            FAMILY_MARKERS["olmo2_early0"],
            ":",
        ),
        (
            "olmo2_1b_step5000",
            "OLMo-2-1B (step5k / 11B)",
            FAMILY_COLORS["olmo2_early5k"],
            FAMILY_MARKERS["olmo2_early5k"],
            "--",
        ),
        (
            "olmo2_1b_final",
            "OLMo-2-1B (Post-RMS+QK, final)",
            FAMILY_COLORS["olmo2_final"],
            FAMILY_MARKERS["olmo2_final"],
            "-",
        ),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14.2, 9.2))
    title = "1B Architecture Ablation: OLMo-1B (Pre-LN) vs. OLMo-2-1B (Post-RMSNorm + QK-Norm)"
    if quick:
        title += "\n[QUICK SMOKE MODE — tiny untrained HF architectures]"
    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=0.99)

    # (a) Layer-wise Sink1
    ax = axes[0, 0]
    for key, label, col, mk, ls in series:
        layers = models[key]["probe"]["layers"]
        xs = [l["layer"] for l in layers]
        ys = [l["sink1_mean"] for l in layers]
        ax.plot(xs, ys, color=col, marker=mk, ls=ls, lw=1.9, markersize=4.5, label=label)
    ax.axhline(0.3, color="#333333", ls=":", lw=1.2, label="Sink threshold (0.3)")
    ax.set_xlabel("Layer index")
    ax.set_ylabel("First-token attention mass (Sink1)")
    ax.set_title("(a) Layer-Wise First-Token Sink")
    ax.legend(loc="best", frameon=True, framealpha=0.88)

    # (b) Layer-wise effective temperature (pilot-only legacy beta_eff label; v2 uses logit_spread / logit_gap) and entropy
    ax = axes[0, 1]
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    lines = []
    for key, label, col, mk, ls in [series[0], series[2], series[3]]:
        layers = models[key]["probe"]["layers"]
        xs = [l["layer"] for l in layers]
        lines += ax.plot(
            xs,
            [l["logit_spread_allrows"] for l in layers],
            color=col,
            marker=mk,
            ls="-",
            lw=1.9,
            markersize=4.5,
            label=f"{label} pilot beta_eff (v2: logit_spread)",
        )
        lines += ax2.plot(
            xs,
            [l["attn_entropy_mean"] for l in layers],
            color=col,
            ls="--",
            lw=1.4,
            alpha=0.75,
            label=f"{label} H(attn) (R)",
        )
    ax.set_xlabel("Layer index")
    ax.set_ylabel("Effective temperature beta_eff (pilot legacy; v2: logit_spread)")
    ax2.set_ylabel("Attention entropy H (nats)")
    ax.set_title("(b) Effective Temperature & Attention Entropy (Pilot Legacy Labels)")
    ax.legend(
        lines,
        [l.get_label() for l in lines],
        loc="best",
        fontsize=7.5,
        frameon=True,
        framealpha=0.88,
    )

    # (c) Layer-wise rho_v_sink
    ax = axes[1, 0]
    for key, label, col, mk, ls in series:
        layers = models[key]["probe"]["layers"]
        xs = [l["layer"] for l in layers]
        ys = [l["rho_v_sink"] for l in layers]
        ax.plot(xs, ys, color=col, marker=mk, ls=ls, lw=1.9, markersize=4.5, label=label)
    ax.axhline(0.5, color="#333333", ls="--", lw=1.2)
    ax.axhspan(0.0, 0.5, color="#E69F00", alpha=0.08, label="NOP zone (rho_V < 0.5)")
    ax.set_xlabel("Layer index")
    ax.set_ylabel("Value-norm ratio rho_V(sink)")
    ax.set_title("(c) Layer-Wise Value-Norm Ratio (NOP vs. Broadcast)")
    summary_lines = []
    for key, short in [
        ("olmo1_1b_final", "OLMo-1B"),
        ("olmo2_1b_step5000", "OLMo-2 (5k)"),
        ("olmo2_1b_final", "OLMo-2 (final)"),
    ]:
        ds = models[key]["derived_summary"]
        summary_lines.append(
            f"{short}: NOP={ds['mean_frac_nop_heads']:.2f}, BC={ds['mean_frac_broadcast_heads']:.2f}"
        )
    ax.text(
        0.02,
        0.96,
        "\n".join(summary_lines),
        transform=ax.transAxes,
        va="top",
        fontsize=8.2,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.9},
    )
    ax.legend(loc="lower right", fontsize=8.0, frameon=True, framealpha=0.88)

    # (d) Decoupled eRank and BOS norm ratio
    ax = axes[1, 1]
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    lines = []
    max_bos = 1.0
    for key, label, col, mk, _ in [series[0], series[3]]:
        layers = models[key]["probe"]["layers"]
        xs = [l["layer"] for l in layers]
        bos_vals = [l["bos_norm_ratio"] for l in layers]
        max_bos = max(max_bos, max(bos_vals))
        lines += ax.plot(
            xs,
            [l["erank_non_bos"] for l in layers],
            color=col,
            marker=mk,
            ls="-",
            lw=2.0,
            markersize=4.5,
            label=f"{label.split(' ')[0]} eRank(non-BOS)",
        )
        lines += ax.plot(
            xs,
            [l["erank_all"] for l in layers],
            color=col,
            ls="--",
            lw=1.5,
            alpha=0.8,
            label=f"{label.split(' ')[0]} eRank(all)",
        )
        lines += ax2.plot(
            xs,
            bos_vals,
            color=col,
            ls=":",
            marker="x",
            lw=1.5,
            alpha=0.85,
            label=f"{label.split(' ')[0]} BOS norm ratio (R)",
        )
    if max_bos > 10.0:
        ax2.set_yscale("log")
    ax.set_xlabel("Layer index")
    ax.set_ylabel("Effective rank (eRank)")
    ax2.set_ylabel("BOS norm ratio ||h_0|| / median ||h_j||")
    ax.set_title("(d) Residual Rank Decoupling & BOS Norm Ratio")
    ax.legend(
        lines,
        [l.get_label() for l in lines],
        loc="best",
        fontsize=7.5,
        frameon=True,
        framealpha=0.88,
    )

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = fig_dir / "exp2b_olmo1_vs_olmo2_1b.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def _plot_exp2c(exp2c: dict[str, Any], fig_dir: Path, quick: bool) -> Path:
    _apply_pub_style(quick)
    dd = exp2c["depth_decoupling"]
    tax = exp2c["general_sink_taxonomy"]
    corrs = exp2c["layerwise_correlations"]

    display_names = {
        "pythia_70m_final": "Pythia-70M (6L)",
        "marin_delphi_final": "Marin-157M (6L)",
        "olmo1_1b_final": "OLMo-1B (16L)",
        "olmo2_1b_final": "OLMo-2-1B (16L)",
        "smollm2_135m": "SmolLM2-135M (30L)",
        "gpt2": "GPT-2 (12L)",
    }

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.5))
    title = "Cross-Model Depth Geometry, Compression-Valley Decoupling & General Sink Taxonomy"
    if quick:
        title += "\n[QUICK SMOKE MODE — tiny untrained HF architectures]"
    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=0.99)

    # (a) Normalized depth vs eRank (non-BOS solid, all dashed)
    ax = axes[0, 0]
    for key, label in display_names.items():
        if key not in dd:
            continue
        d = dd[key]
        fam = d["family"]
        col = FAMILY_COLORS.get(fam, "#333333")
        mk = FAMILY_MARKERS.get(fam, "o")
        ax.plot(
            d["depth_frac"],
            d["erank_non_bos"],
            color=col,
            marker=mk,
            ls="-",
            lw=1.8,
            markersize=3.8,
            label=f"{label} (non-BOS)",
        )
        ax.plot(
            d["depth_frac"],
            d["erank_all"],
            color=col,
            ls="--",
            lw=1.2,
            alpha=0.65,
        )
    ax.set_xlabel("Normalized depth (l / L)")
    ax.set_ylabel("Effective rank (solid=non-BOS, dashed=all)")
    ax.set_title("(a) Compression Valley vs. BOS Rank Distortion")
    ax.legend(loc="best", fontsize=7.8, frameon=True, framealpha=0.88)

    # (b) Normalized depth vs cosine_non_bos_mean (solid) & cosine_to_bos (dashed)
    ax = axes[0, 1]
    for key, label in display_names.items():
        if key not in dd:
            continue
        d = dd[key]
        fam = d["family"]
        col = FAMILY_COLORS.get(fam, "#333333")
        mk = FAMILY_MARKERS.get(fam, "o")
        ax.plot(
            d["depth_frac"],
            d["cosine_non_bos_mean"],
            color=col,
            marker=mk,
            ls="-",
            lw=1.8,
            markersize=3.8,
            label=label,
        )
        ax.plot(
            d["depth_frac"],
            d["cosine_to_bos_mean"],
            color=col,
            ls=":",
            lw=1.2,
            alpha=0.65,
        )
    ax.set_xlabel("Normalized depth (l / L)")
    ax.set_ylabel("Mean cosine (solid=non-BOS, dotted=to-BOS)")
    ax.set_title("(b) Residual Spherical Clustering Across Depth")
    ax.legend(loc="best", fontsize=7.8, frameon=True, framealpha=0.88)

    # (c) General & secondary sink taxonomy grouped bars
    ax = axes[1, 0]
    keys = [k for k in display_names if k in tax]
    x = np.arange(len(keys))
    w = 0.2
    metrics_bar = [
        ("mean_sink1", "BOS Sink1", "#0072B2"),
        ("mean_secondary_sink_max_non_bos", "Max Non-BOS Sink", "#D55E00"),
        ("mean_general_sink_top1_non_bos", "Top-1 Non-BOS Mass", "#009E73"),
        ("mean_general_sink_herfindahl", "Sink Herfindahl", "#CC79A7"),
    ]
    for idx, (mkey, mlabel, mcol) in enumerate(metrics_bar):
        vals = [tax[k][mkey] for k in keys]
        ax.bar(x + (idx - 1.5) * w, vals, width=w, color=mcol, label=mlabel, alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([display_names[k].split(" ")[0] for k in keys], rotation=18, ha="right")
    ax.set_ylabel("Mean metric value across layers")
    ax.set_title("(c) General & Secondary Sink Taxonomy")
    ax.legend(loc="best", fontsize=8.0, frameon=True, framealpha=0.88)

    # (d) Sink1 vs non-BOS cosine scatter
    ax = axes[1, 1]
    for key, label in display_names.items():
        if key not in dd:
            continue
        d = dd[key]
        fam = d["family"]
        col = FAMILY_COLORS.get(fam, "#333333")
        mk = FAMILY_MARKERS.get(fam, "o")
        r_val = corrs[key]["pearson_sink1_vs_cosine_non_bos"]
        ax.scatter(
            d["sink1_mean"],
            d["cosine_non_bos_mean"],
            color=col,
            marker=mk,
            s=36,
            alpha=0.82,
            label=f"{label.split(' ')[0]} (r={r_val:+.2f})",
        )
    ax.set_xlabel("Layer Sink1 attention mass")
    ax.set_ylabel("Layer mean non-BOS pairwise cosine")
    ax.set_title("(d) Attention Sink vs. Residual Clustering Decoupling")
    ax.legend(loc="best", fontsize=7.8, frameon=True, framealpha=0.88)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = fig_dir / "exp2c_depth_decoupling_and_sinks.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def _plot_exp2d(exp2d: dict[str, Any], fig_dir: Path, quick: bool) -> Path:
    _apply_pub_style(quick)
    betas = exp2d["beta_multipliers"]
    sweep = exp2d["beta_sweep"]
    ablation = exp2d["bos_ablation"]
    targets = exp2d["target_models"]

    style_map = {
        "pythia_70m_final": ("Pythia-70M", FAMILY_COLORS["pythia"], "o"),
        "marin_delphi_final": ("Marin-157M", FAMILY_COLORS["marin"], "s"),
        "smollm2_135m": ("SmolLM2-135M", FAMILY_COLORS["smollm2"], "D"),
        "gpt2": ("GPT-2", FAMILY_COLORS["gpt2"], "v"),
    }

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.2))
    title = "Causal Inference-Time Interventions: SDPA Temperature (beta) Scaling & BOS Ablation"
    if quick:
        title += "\n[QUICK SMOKE MODE — tiny untrained HF architectures]"
    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=0.99)

    # (a) beta-scaling entropy & IPR
    ax = axes[0, 0]
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    lines = []
    for key in targets:
        label, col, mk = style_map.get(key, (key, "#333333", "o"))
        entries = sweep[key]
        xs = [e["beta_multiplier"] for e in entries]
        lines += ax.plot(
            xs,
            [e["probe"]["summary"]["mean_attn_entropy"] for e in entries],
            color=col,
            marker=mk,
            ls="-",
            lw=2.0,
            label=f"{label} H(attn)",
        )
        lines += ax2.plot(
            xs,
            [e["derived_summary"]["mean_attn_ipr"] for e in entries],
            color=col,
            marker=mk,
            ls="--",
            lw=1.4,
            alpha=0.75,
            label=f"{label} IPR (R)",
        )
    ax.axvline(1.0, color="#333333", ls=":", lw=1.2)
    ax.set_xscale("log", base=2)
    ax.set_xticks(betas)
    ax.set_xticklabels([f"{b:g}x" for b in betas])
    ax.set_xlabel("Inference-time SDPA beta multiplier")
    ax.set_ylabel("Mean attention entropy H (nats)")
    ax2.set_ylabel("Mean inverse participation ratio (IPR)")
    ax.set_title("(a) Beta-Scaling Entropy & Sharpness Transition")
    ax.legend(
        lines,
        [l.get_label() for l in lines],
        loc="best",
        fontsize=7.5,
        frameon=True,
        framealpha=0.88,
    )

    # (b) beta-scaling Sink1 & cosine_non_bos
    ax = axes[0, 1]
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    lines = []
    for key in targets:
        label, col, mk = style_map.get(key, (key, "#333333", "o"))
        entries = sweep[key]
        xs = [e["beta_multiplier"] for e in entries]
        lines += ax.plot(
            xs,
            [e["probe"]["summary"]["mean_sink1"] for e in entries],
            color=col,
            marker=mk,
            ls="-",
            lw=2.0,
            label=f"{label} Sink1",
        )
        lines += ax2.plot(
            xs,
            [e["probe"]["summary"]["mean_cosine_non_bos"] for e in entries],
            color=col,
            marker=mk,
            ls="--",
            lw=1.4,
            alpha=0.75,
            label=f"{label} cos(non-BOS) (R)",
        )
    ax.axvline(1.0, color="#333333", ls=":", lw=1.2)
    ax.set_xscale("log", base=2)
    ax.set_xticks(betas)
    ax.set_xticklabels([f"{b:g}x" for b in betas])
    ax.set_xlabel("Inference-time SDPA beta multiplier")
    ax.set_ylabel("Mean first-token sink (Sink1)")
    ax2.set_ylabel("Mean non-BOS pairwise cosine")
    ax.set_title("(b) Beta-Scaling Effect on Sinks & Residual Clustering")
    ax.legend(
        lines,
        [l.get_label() for l in lines],
        loc="best",
        fontsize=7.5,
        frameon=True,
        framealpha=0.88,
    )

    # (c) BOS ablation sink redistribution
    ax = axes[1, 0]
    x = np.arange(len(targets))
    w = 0.18
    base_sink1 = [ablation[k]["baseline"]["summary"]["mean_sink1"] for k in targets]
    abl_sink1 = [ablation[k]["ablated"]["summary"]["mean_sink1"] for k in targets]
    base_sec = [
        ablation[k]["baseline_derived"]["mean_secondary_sink_max_non_bos"]
        for k in targets
    ]
    abl_sec = [
        ablation[k]["ablated_derived"]["mean_secondary_sink_max_non_bos"]
        for k in targets
    ]
    ax.bar(x - 1.5 * w, base_sink1, width=w, color="#0072B2", label="Sink1 (Base)")
    ax.bar(x - 0.5 * w, abl_sink1, width=w, color="#56B4E9", label="Sink1 (BOS-Abl)")
    ax.bar(x + 0.5 * w, base_sec, width=w, color="#D55E00", label="Non-BOS Sink (Base)")
    ax.bar(x + 1.5 * w, abl_sec, width=w, color="#E69F00", label="Non-BOS Sink (BOS-Abl)")
    ax.set_xticks(x)
    ax.set_xticklabels([style_map.get(k, (k, "", ""))[0] for k in targets])
    ax.set_ylabel("Mean attention mass")
    ax.set_title("(c) Causal BOS Ablation: Sink Redistribution")
    ax.legend(loc="best", fontsize=8.0, frameon=True, framealpha=0.88)

    # (d) Layer-wise residual geometry under BOS ablation (first 2 models)
    ax = axes[1, 1]
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    lines = []
    for key in targets[:2]:
        label, col, mk = style_map.get(key, (key, "#333333", "o"))
        bl = ablation[key]["baseline"]["layers"]
        al = ablation[key]["ablated"]["layers"]
        xs = [l["layer"] for l in bl]
        lines += ax.plot(
            xs,
            [l["erank_non_bos"] for l in bl],
            color=col,
            marker=mk,
            ls="-",
            lw=1.9,
            label=f"{label} eRank(nb) Base",
        )
        lines += ax.plot(
            xs,
            [l["erank_non_bos"] for l in al],
            color=col,
            marker=mk,
            ls="--",
            lw=1.5,
            alpha=0.75,
            label=f"{label} eRank(nb) Abl",
        )
        lines += ax2.plot(
            xs,
            [l["cosine_non_bos_mean"] for l in bl],
            color=col,
            ls=":",
            lw=1.5,
            alpha=0.7,
            label=f"{label} cos(nb) Base (R)",
        )
        lines += ax2.plot(
            xs,
            [l["cosine_non_bos_mean"] for l in al],
            color=col,
            ls="-.",
            lw=1.5,
            alpha=0.7,
            label=f"{label} cos(nb) Abl (R)",
        )
    ax.set_xlabel("Layer index")
    ax.set_ylabel("Non-BOS effective rank (eRank)")
    ax2.set_ylabel("Non-BOS pairwise cosine")
    ax.set_title("(d) Causal BOS Ablation: Non-BOS Residual Geometry")
    ax.legend(
        lines,
        [l.get_label() for l in lines],
        loc="best",
        fontsize=7.2,
        frameon=True,
        framealpha=0.88,
    )

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = fig_dir / "exp2d_beta_and_bos_interventions.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Unified Summary Assembly
# ---------------------------------------------------------------------------


def _model_row(
    *,
    label: str,
    family: str,
    optimizer: str,
    norm_type: str,
    qk_norm: bool,
    probe: dict[str, Any],
    derived: dict[str, Any],
) -> dict[str, Any]:
    s = probe["summary"]
    return {
        "label": label,
        "family": family,
        "model_id": probe["model_id"],
        "revision": probe["revision"],
        "optimizer": optimizer,
        "norm_type": norm_type,
        "qk_norm": bool(qk_norm),
        "dtype": probe["dtype"],
        "n_layers": int(probe["n_layers"]),
        "hidden_size": int(probe["hidden_size"]),
        "mean_sink1": float(s["mean_sink1"]),
        "max_sink1": float(s["max_sink1"]),
        "layer_of_max_sink1": int(s["layer_of_max_sink1"]),
        "mean_rho_v_sink": float(s["mean_rho_v_sink"]),
        "mean_frac_nop_heads": float(derived["mean_frac_nop_heads"]),
        "mean_frac_broadcast_heads": float(derived["mean_frac_broadcast_heads"]),
        "mean_logit_spread_allrows": float(s["mean_logit_spread_allrows"]),
        "mean_attn_entropy": float(s["mean_attn_entropy"]),
        "mean_erank_all": float(s["mean_erank_all"]),
        "mean_erank_non_bos": float(s["mean_erank_non_bos"]),
        "mean_cosine_non_bos": float(s["mean_cosine_non_bos"]),
        "max_bos_norm_ratio": float(derived["max_bos_norm_ratio"]),
        "mean_secondary_sink_max_non_bos": float(
            derived["mean_secondary_sink_max_non_bos"]
        ),
        "mean_non_bos_eigenvector_alignment": float(
            derived["mean_non_bos_eigenvector_alignment"]
        ),
    }


def build_summary(
    *,
    quick: bool,
    seed: int,
    wall_clock_sec: float,
    base_config: dict[str, Any],
    exp2a: dict[str, Any],
    exp2b: dict[str, Any],
    exp2c: dict[str, Any],
    exp2d: dict[str, Any],
    figure_paths: list[Path],
) -> dict[str, Any]:
    model_table: list[dict[str, Any]] = []
    for e in exp2a["pythia_trajectory"]:
        model_table.append(
            _model_row(
                label=e["label"],
                family=e["family"],
                optimizer=e["optimizer"],
                norm_type=e["norm_type"],
                qk_norm=e["qk_norm"],
                probe=e["probe"],
                derived=e["derived_summary"],
            )
        )
    for e in exp2a["marin_delphi_trajectory"]:
        model_table.append(
            _model_row(
                label=e["label"],
                family=e["family"],
                optimizer=e["optimizer"],
                norm_type=e["norm_type"],
                qk_norm=e["qk_norm"],
                probe=e["probe"],
                derived=e["derived_summary"],
            )
        )
    for key, e in exp2b["models"].items():
        model_table.append(
            _model_row(
                label=key,
                family=e["family"],
                optimizer=e["optimizer"],
                norm_type=e["norm_type"],
                qk_norm=e["qk_norm"],
                probe=e["probe"],
                derived=e["derived_summary"],
            )
        )
    for key, e in exp2c["fresh_probes"].items():
        model_table.append(
            _model_row(
                label=key,
                family=e["family"],
                optimizer=e["optimizer"],
                norm_type=e["norm_type"],
                qk_norm=e["qk_norm"],
                probe=e["probe"],
                derived=e["derived_summary"],
            )
        )

    c2a = exp2a["comparison_summary"]
    c2b = exp2b["comparison_summary"]
    corrs = exp2c["layerwise_correlations"]
    abl_deltas = {k: v["deltas"] for k, v in exp2d["bos_ablation"].items()}

    headline_findings = {
        "exp2a_pythia_vs_marin": c2a,
        "exp2b_olmo1_vs_olmo2": c2b,
        "exp2c_depth_and_sinks": {
            "layerwise_correlations": corrs,
            "general_sink_taxonomy": exp2c["general_sink_taxonomy"],
        },
        "exp2d_interventions": {
            "beta_multipliers": exp2d["beta_multipliers"],
            "bos_ablation_deltas": abl_deltas,
        },
    }

    return {
        "metadata": _build_metadata(
            mode="quick" if quick else "full",
            seed=seed,
            wall_clock_sec=wall_clock_sec,
            config=base_config,
        ),
        "model_table": model_table,
        "headline_findings": headline_findings,
        "artifacts": {
            "json_files": [
                "exp2a_pythia_vs_marin.json",
                "exp2b_olmo1_vs_olmo2.json",
                "exp2c_depth_and_sinks.json",
                "exp2d_interventions.json",
                "summary.json",
            ],
            "figure_files": [p.name for p in figure_paths],
        },
    }


# ---------------------------------------------------------------------------
# Main CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Suite 2: Open-weight model empirical probes for SDPA dynamics."
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run fast offline-safe smoke mode (<30s) using tiny local HF architectures.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/open_weights"),
        help="Directory to write JSON results (default: results/open_weights).",
    )
    parser.add_argument(
        "--fig-dir",
        type=Path,
        default=Path("figures/open_weights"),
        help="Directory to write PNG figures (default: figures/open_weights).",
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
        help="Resume full mode from any completed sub-experiment JSONs in --output-dir.",
    )
    parser.add_argument(
        "--max-1b-per-run",
        type=int,
        default=0,
        help="If >0 in full mode, probe at most N unprobed 1B models in Exp 2B and exit cleanly.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    _ensure_runtime_imports()
    t_total = time.perf_counter()
    _configure_runtime(args.seed)

    output_dir: Path = args.output_dir
    fig_dir: Path = args.fig_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    if args.quick:
        selected_corpus = [PROMPT_CORPUS[0], PROMPT_CORPUS[2]]
        max_len_small = 48
        max_len_1b = 48
        betas = BETA_MULTIPLIERS_QUICK
        use_resume = False
    else:
        selected_corpus = PROMPT_CORPUS
        max_len_small = 128
        max_len_1b = 96
        betas = BETA_MULTIPLIERS_FULL
        use_resume = bool(args.resume)

    prompts = [p["text"] for p in selected_corpus]
    base_config = {
        "mode": "quick" if args.quick else "full",
        "max_length_small": max_len_small,
        "max_length_1b": max_len_1b,
        "n_prompts": len(prompts),
        "prompt_ids": [p["id"] for p in selected_corpus],
        "prepend_bos": True,
        "beta_multipliers": betas,
        "torch_num_threads": 2,
    }

    print(
        f"=== Suite 2: Open-Weight Empirical Probes (mode={base_config['mode']}, "
        f"resume={use_resume}, output_dir={output_dir}, fig_dir={fig_dir}) ===",
        flush=True,
    )

    p2a = output_dir / "exp2a_pythia_vs_marin.json"
    if use_resume and p2a.exists():
        print("[Exp 2A] Resuming from existing exp2a_pythia_vs_marin.json", flush=True)
        exp2a = json.loads(p2a.read_text(encoding="utf-8"))
    else:
        exp2a = run_exp2a(
            quick=args.quick,
            seed=args.seed,
            prompts=prompts,
            max_length=max_len_small,
            output_dir=output_dir,
            base_config=base_config,
        )

    p2b = output_dir / "exp2b_olmo1_vs_olmo2.json"
    if use_resume and p2b.exists():
        print("[Exp 2B] Resuming from existing exp2b_olmo1_vs_olmo2.json", flush=True)
        exp2b = json.loads(p2b.read_text(encoding="utf-8"))
    else:
        exp2b_opt = run_exp2b(
            quick=args.quick,
            seed=args.seed,
            prompts=prompts,
            max_length_1b=max_len_1b,
            output_dir=output_dir,
            base_config=base_config,
            resume=use_resume,
            max_1b_per_run=0 if args.quick else int(args.max_1b_per_run),
        )
        if exp2b_opt is None:
            print(
                f"=== Partial Exp 2B step complete in {time.perf_counter() - t_total:.1f}s "
                f"| Peak RSS: {_peak_rss_mb():.1f} MB ===",
                flush=True,
            )
            return 0
        exp2b = exp2b_opt
        if not args.quick and int(args.max_1b_per_run) > 0:
            print(
                f"=== Exp 2B complete in {time.perf_counter() - t_total:.1f}s "
                f"| Peak RSS: {_peak_rss_mb():.1f} MB (stopping per --max-1b-per-run) ===",
                flush=True,
            )
            return 0

    p2c = output_dir / "exp2c_depth_and_sinks.json"
    if use_resume and p2c.exists():
        print("[Exp 2C] Resuming from existing exp2c_depth_and_sinks.json", flush=True)
        exp2c = json.loads(p2c.read_text(encoding="utf-8"))
    else:
        exp2c = run_exp2c(
            quick=args.quick,
            seed=args.seed,
            prompts=prompts,
            max_length=max_len_small,
            exp2a=exp2a,
            exp2b=exp2b,
            output_dir=output_dir,
            base_config=base_config,
        )

    p2d = output_dir / "exp2d_interventions.json"
    if use_resume and p2d.exists():
        print("[Exp 2D] Resuming from existing exp2d_interventions.json", flush=True)
        exp2d = json.loads(p2d.read_text(encoding="utf-8"))
    else:
        exp2d = run_exp2d(
            quick=args.quick,
            seed=args.seed,
            prompts=prompts,
            max_length=max_len_small,
            exp2a=exp2a,
            exp2c=exp2c,
            output_dir=output_dir,
            base_config=base_config,
        )

    print("[Figures] Generating 4 publication PNG figures...", flush=True)
    figure_paths = [
        _plot_exp2a(exp2a, fig_dir, args.quick),
        _plot_exp2b(exp2b, fig_dir, args.quick),
        _plot_exp2c(exp2c, fig_dir, args.quick),
        _plot_exp2d(exp2d, fig_dir, args.quick),
    ]

    total_wall = time.perf_counter() - t_total
    if use_resume:
        total_wall = (
            float(exp2a["metadata"]["wall_clock_sec"])
            + float(exp2b["metadata"]["wall_clock_sec"])
            + float(exp2c["metadata"]["wall_clock_sec"])
            + float(exp2d["metadata"]["wall_clock_sec"])
        )
    summary = build_summary(
        quick=args.quick,
        seed=args.seed,
        wall_clock_sec=total_wall,
        base_config=base_config,
        exp2a=exp2a,
        exp2b=exp2b,
        exp2c=exp2c,
        exp2d=exp2d,
        figure_paths=figure_paths,
    )
    _write_json_strict(output_dir / "summary.json", summary)
    print(
        f"=== Suite 2 complete in {total_wall:.1f}s | Peak RSS: {_peak_rss_mb():.1f} MB ===",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
