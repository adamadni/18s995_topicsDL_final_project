"""Shared CLI utilities for Neon Build Spec v2 experiment scripts (E1–E4, Phase 0, Figures)."""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np


def file_sha256(path: Path) -> str:
    """Return lowercase hex SHA-256 digest of ``path``."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assert_phase0_gates_passed(
    tier: str,
    gates_path: Path = Path("results/phase0/gates.json"),
    *,
    experiment: str = "",
    route_only: bool = False,
    static_only: bool = False,
) -> Optional[dict[str, Any]]:
    """Enforce G12: non-smoke runs require passing Phase 0 gates, valid metadata.tier, and authorized branch."""
    if tier == "smoke":
        return None
    if not gates_path.exists():
        raise RuntimeError(
            f"Phase 0 gates file not found at {gates_path}. "
            f"Run experiments/run_phase0_gates.py and confirm scope freeze before running tier='{tier}'."
        )
    data = json.loads(gates_path.read_text(encoding="utf-8"))
    metadata = data.get("metadata")
    meta_tier = metadata.get("tier") if isinstance(metadata, dict) else None
    if not meta_tier:
        raise RuntimeError(
            f"Phase 0 gates file {gates_path} is missing metadata.tier; cannot authorize tier='{tier}'."
        )
    if meta_tier not in ("pilot", "full"):
        raise RuntimeError(
            f"Phase 0 gates file {gates_path} has metadata.tier={meta_tier!r} and cannot authorize tier='{tier}'."
        )
    verdicts = data.get("verdicts", {})
    if verdicts.get("G0_pass") is not True:
        raise RuntimeError(
            f"Phase 0 G0 failed in {gates_path} (G0_pass={verdicts.get('G0_pass')!r}); halting tier='{tier}'."
        )
    marin_stop = bool(verdicts.get("marin_stop_trigger")) or bool(
        data.get("marin_audit", {}).get("role_classification", {}).get("stop_trigger_contradicts_labels")
    )
    if marin_stop:
        raise RuntimeError(
            f"Phase 0 marin_stop_trigger is set in {gates_path}; halting tier='{tier}' pending owner review."
        )
    g1_branch = verdicts.get("G1_branch")
    if g1_branch not in ("pass_full_gpu_grid", "fail_in_text_use_route_only"):
        raise RuntimeError(
            f"Phase 0 G1 branch in {gates_path} does not authorize E1-E4 (G1_branch={g1_branch!r}); halting tier='{tier}'."
        )
    if g1_branch == "fail_in_text_use_route_only":
        exp_upper = experiment.strip().upper()
        if exp_upper == "E2B" and not route_only:
            raise RuntimeError(
                f"Phase 0 G1_branch='fail_in_text_use_route_only' in {gates_path} refuses E2b without --route-only."
            )
        if exp_upper == "E3" and not static_only:
            raise RuntimeError(
                f"Phase 0 G1_branch='fail_in_text_use_route_only' in {gates_path} refuses E3 dynamic pass; re-run with --static-only."
            )
    return data


def get_git_commit() -> str:
    """Return current HEAD git commit hash (or 'unknown' if unavailable)."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return v if np.isfinite(v) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write deterministic JSON with sorted keys."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    text = json.dumps(payload, indent=2, sort_keys=True, default=_json_default) + "\n"
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def write_table_parquet_and_csv(df: Any, base_path: Path) -> dict[str, str]:
    """Write a pandas DataFrame to Parquet (primary) and CSV beside JSON results."""
    base_path.parent.mkdir(parents=True, exist_ok=True)
    pq_path = base_path.with_suffix(".parquet")
    csv_path = base_path.with_suffix(".csv")
    df.to_parquet(pq_path, index=False)
    df.to_csv(csv_path, index=False)
    return {"parquet": str(pq_path), "csv": str(csv_path)}


def build_offline_smoke_model_and_tokenizer(model_id: str, seed: int = 42):
    """Build a tiny deterministic offline HF model + tokenizer for fast smoke-tier tests."""
    import torch
    from transformers import (
        GPT2Config,
        GPT2LMHeadModel,
        GPTNeoXConfig,
        GPTNeoXForCausalLM,
        LlamaConfig,
        LlamaForCausalLM,
        Qwen3Config,
        Qwen3ForCausalLM,
    )

    torch.manual_seed(seed)
    low = model_id.lower()
    if "gpt2" in low:
        cfg = GPT2Config(
            vocab_size=256, n_positions=512, n_embd=48, n_layer=3, n_head=4, attn_implementation="eager"
        )
        model = GPT2LMHeadModel(cfg).eval()
    elif "smollm" in low or "llama" in low:
        cfg = LlamaConfig(
            vocab_size=256, max_position_embeddings=512, hidden_size=48, num_hidden_layers=3,
            num_attention_heads=6, num_key_value_heads=2, intermediate_size=96, attn_implementation="eager",
        )
        model = LlamaForCausalLM(cfg).eval()
    elif "marin" in low or "delphi" in low or "qwen3" in low:
        cfg = Qwen3Config(
            vocab_size=256, max_position_embeddings=512, hidden_size=48, num_hidden_layers=3,
            num_attention_heads=4, num_key_value_heads=4, head_dim=12, intermediate_size=96,
            attn_implementation="eager",
        )
        model = Qwen3ForCausalLM(cfg).eval()
    else:
        cfg = GPTNeoXConfig(
            vocab_size=256, max_position_embeddings=512, hidden_size=48, num_hidden_layers=3,
            num_attention_heads=4, intermediate_size=96, attn_implementation="eager",
        )
        model = GPTNeoXForCausalLM(cfg).eval()

    class _SmokeTokenizer:
        vocab_size = 256
        bos_token_id = 0
        eos_token_id = 0
        all_special_ids = [0, 1, 2]

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            b = text.encode("utf-8")
            return [3 + (byte % 250) for byte in b]

    return model, _SmokeTokenizer()


def make_offline_smoke_docs(n_main: int = 2, n_held_out: int = 2, n_code: int = 2, length: int = 600) -> list[dict[str, Any]]:
    """Create deterministic synthetic documents for offline smoke tests (never used for real runs)."""
    rng = np.random.default_rng(12345)
    alphabet = "abcdefghijklmnopqrstuvwxyz0123456789 .,;:\n"
    docs: list[dict[str, Any]] = []
    for i in range(n_main):
        chars = "".join(alphabet[int(k)] for k in rng.integers(0, len(alphabet), size=length))
        docs.append({"doc_id": f"nat_main_{i:03d}", "split": "natural_main", "source_line": i, "pile_set_name": "SmokeNat", "text": chars})
    for i in range(n_held_out):
        chars = "".join(alphabet[int(k)] for k in rng.integers(0, len(alphabet), size=length))
        docs.append({"doc_id": f"nat_heldout_{i:03d}", "split": "natural_held_out", "source_line": 100 + i, "pile_set_name": "SmokeNat", "text": chars})
    for i in range(n_code):
        chars = "".join(alphabet[int(k)] for k in rng.integers(0, len(alphabet), size=length))
        docs.append({"doc_id": f"code_{i:03d}", "split": "code", "source_line": 200 + i, "pile_set_name": "Github", "text": chars})
    return docs
