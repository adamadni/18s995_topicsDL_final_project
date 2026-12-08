"""Shared CLI utilities for Neon Build Spec v2 experiment scripts (E1–E4, Phase 0, Figures)."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np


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
