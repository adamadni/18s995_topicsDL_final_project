"""Deterministic Pile-test data pipeline, model registry, and probe-window builders (Neon Build Spec).

Implements:
- ``MODEL_SPECS`` registry with verified training context lengths, uniform tokenizer-default
  ``first_token_source`` labels (Audit v6/v7), and evaluation caps.
- File-order streaming of ``monology/pile-test-val`` (``test.jsonl.zst`` via ``zstandard``),
  splitting Natural (``pile_set_name != "Github"``: 128 main + 32 held-out) and Code
  (``pile_set_name == "Github"``: 64 docs), keeping documents iff length >= 2,100 tokens
  under EVERY target tokenizer.
- Explicit ``BOS`` vs. ``TEXT`` first-token builders (Fix F5), fixed 128-token left-truncation
  probe windows (Fix F7), and synthetic random/repeated-token controls.
"""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import torch
from torch import Tensor

PROBE_LEN: int = 128
MIN_DOC_TOKENS: int = 2100

CONTAMINATION_LOG: str = (
    "Source: monology/pile-test-val (test.jsonl.zst). "
    "Held out for Pythia (Pile test split); overlap unverifiable for SmolLM2, GPT-2, "
    "and Marin (Pile-CC and Wikipedia text is web-sourced)."
)

FILTER_TOKENIZER_IDS: tuple[str, ...] = (
    "EleutherAI/pythia-160m",
    "HuggingFaceTB/SmolLM2-135M",
    "marin-community/delphi-2e19-157Mparams-25.8Btokens",
    "openai-community/gpt2",
)

MODEL_ID_ALIASES: dict[str, str] = {
    "gpt2": "openai-community/gpt2",
    "HuggingFaceTB/SmolLM2-135M-8k": "HuggingFaceTB/SmolLM2-135M",
}

CHECKPOINT_SHAS_PATH: Path = Path(__file__).resolve().parent / "checkpoint_shas.json"
_CHECKPOINT_SHAS_CACHE: Optional[dict[str, Any]] = None


def canonicalize_model_id(model_id: str) -> str:
    """Resolve known repo aliases (e.g., gpt2 -> openai-community/gpt2)."""
    return MODEL_ID_ALIASES.get(str(model_id), str(model_id))


def load_checkpoint_shas() -> dict[str, Any]:
    """Load the committed 40-char HF commit SHA pin table (never refetches at runtime)."""
    global _CHECKPOINT_SHAS_CACHE
    if _CHECKPOINT_SHAS_CACHE is None:
        if not CHECKPOINT_SHAS_PATH.is_file():
            raise FileNotFoundError(f"Missing checkpoint SHA pin file: {CHECKPOINT_SHAS_PATH}")
        _CHECKPOINT_SHAS_CACHE = json.loads(CHECKPOINT_SHAS_PATH.read_text(encoding="utf-8"))
    return _CHECKPOINT_SHAS_CACHE


def resolve_pinned_revision(model_id: str, revision: str = "main") -> str:
    """Resolve a branch/step revision strictly to a 40-char commit SHA from checkpoint_shas.json.

    Raises KeyError if the repo or revision is missing (never falls back to branch names).
    """
    canon = canonicalize_model_id(model_id)
    table = load_checkpoint_shas()
    repos = table.get("repos", {})
    if canon not in repos:
        raise KeyError(
            f"Model '{model_id}' (canonical '{canon}') not found in {CHECKPOINT_SHAS_PATH.name}. "
            f"Registered repos: {sorted(repos.keys())}"
        )
    revs = repos[canon].get("revisions", {})
    if revision in revs:
        sha = str(revs[revision])
    elif len(revision) == 40 and revision in set(revs.values()):
        sha = str(revision)
    else:
        raise KeyError(
            f"Revision '{revision}' for '{canon}' is not pinned in {CHECKPOINT_SHAS_PATH.name}. "
            f"Available revisions: {sorted(revs.keys())}"
        )
    if len(sha) != 40 or any(ch not in "0123456789abcdef" for ch in sha.lower()):
        raise ValueError(f"Invalid pinned SHA '{sha}' for {canon}@{revision}")
    return sha


def _pinned_weight_sha256(model_id: str) -> str:
    repos = load_checkpoint_shas().get("repos", {})
    w_map = repos.get(canonicalize_model_id(model_id), {}).get("main_weight_hashes", {})
    if "model.safetensors" in w_map:
        return str(w_map["model.safetensors"])
    st_items = [(k, v) for k, v in sorted(w_map.items()) if k.endswith(".safetensors")]
    if st_items:
        return "+".join(f"{k}:{v}" for k, v in st_items)
    if w_map:
        return "+".join(f"{k}:{v}" for k, v in sorted(w_map.items()))
    return ""


@dataclass(frozen=True)
class ModelSpec:
    """Verified metadata, pinned SHA, and evaluation limits for a released open-weight model."""

    model_id: str
    short_name: str
    family: str
    main_first_token: str
    first_token_source: str
    training_context_length: int
    training_context_source: str
    eval_max_length: int
    commit_sha: str = ""
    weight_sha256: str = ""
    rope_recipe_source: str = ""
    role: str = "replication"


MODEL_SPECS: dict[str, ModelSpec] = {
    "EleutherAI/pythia-160m": ModelSpec(
        model_id="EleutherAI/pythia-160m",
        short_name="pythia-160m",
        family="gpt_neox",
        main_first_token="TEXT",
        first_token_source=(
            "inferred from tokenizer default (BOS added: no; [12092, 1533]); "
            "opened HF README.md and EleutherAI/pythia README note documents are concatenated with EOD and do not start chunks with BOS"
        ),
        training_context_length=2048,
        training_context_source=(
            "opened EleutherAI/pythia/models/160M/pythia-160m.yml: '\"seq-length\": 2048' and "
            "EleutherAI/pythia README: 'All models were trained for the equivalent of 143000 steps at a batch size of 2,097,152 tokens'"
        ),
        eval_max_length=2048,
        commit_sha=resolve_pinned_revision("EleutherAI/pythia-160m", "main"),
        weight_sha256=_pinned_weight_sha256("EleutherAI/pythia-160m"),
        role="main",
    ),
    "EleutherAI/pythia-70m": ModelSpec(
        model_id="EleutherAI/pythia-70m",
        short_name="pythia-70m",
        family="gpt_neox",
        main_first_token="TEXT",
        first_token_source=(
            "inferred from tokenizer default (BOS added: no; [12092, 1533]); "
            "opened EleutherAI/pythia README does not document chunk-start BOS packing"
        ),
        training_context_length=2048,
        training_context_source=(
            "opened https://raw.githubusercontent.com/EleutherAI/pythia/main/models/70M/pythia-70m.yml: '\"seq-length\": 2048' "
            "and EleutherAI/pythia README: 'All models were trained for the equivalent of 143000 steps at a batch size of 2,097,152 tokens'"
        ),
        eval_max_length=2048,
        commit_sha=resolve_pinned_revision("EleutherAI/pythia-70m", "main"),
        weight_sha256=_pinned_weight_sha256("EleutherAI/pythia-70m"),
        role="size_replication",
    ),
    "EleutherAI/pythia-410m": ModelSpec(
        model_id="EleutherAI/pythia-410m",
        short_name="pythia-410m",
        family="gpt_neox",
        main_first_token="TEXT",
        first_token_source=(
            "inferred from tokenizer default (BOS added: no; [12092, 1533]); "
            "opened EleutherAI/pythia README does not document chunk-start BOS packing"
        ),
        training_context_length=2048,
        training_context_source=(
            "opened https://raw.githubusercontent.com/EleutherAI/pythia/main/models/410M/pythia-410m.yml: '\"seq-length\": 2048' "
            "and EleutherAI/pythia README: 'All models were trained for the equivalent of 143000 steps at a batch size of 2,097,152 tokens'"
        ),
        eval_max_length=2048,
        commit_sha=resolve_pinned_revision("EleutherAI/pythia-410m", "main"),
        weight_sha256=_pinned_weight_sha256("EleutherAI/pythia-410m"),
        role="size_replication",
    ),
    "EleutherAI/pythia-160m-seed1": ModelSpec(
        model_id="EleutherAI/pythia-160m-seed1",
        short_name="pythia-160m-seed1",
        family="gpt_neox",
        main_first_token="TEXT",
        first_token_source=(
            "inferred from tokenizer default (BOS added: no; [12092, 1533]); "
            "same recipe as EleutherAI/pythia-160m"
        ),
        training_context_length=2048,
        training_context_source=(
            "opened EleutherAI/pythia/models/160M/pythia-160m.yml: '\"seq-length\": 2048' and "
            "EleutherAI/pythia README seed1 replication of pythia-160m"
        ),
        eval_max_length=2048,
        commit_sha=resolve_pinned_revision("EleutherAI/pythia-160m-seed1", "main"),
        weight_sha256=_pinned_weight_sha256("EleutherAI/pythia-160m-seed1"),
        role="seed_replication",
    ),
    "EleutherAI/pythia-160m-seed2": ModelSpec(
        model_id="EleutherAI/pythia-160m-seed2",
        short_name="pythia-160m-seed2",
        family="gpt_neox",
        main_first_token="TEXT",
        first_token_source=(
            "inferred from tokenizer default (BOS added: no; [12092, 1533]); "
            "same recipe as EleutherAI/pythia-160m"
        ),
        training_context_length=2048,
        training_context_source=(
            "opened EleutherAI/pythia/models/160M/pythia-160m.yml: '\"seq-length\": 2048' and "
            "EleutherAI/pythia README seed2 replication of pythia-160m"
        ),
        eval_max_length=2048,
        commit_sha=resolve_pinned_revision("EleutherAI/pythia-160m-seed2", "main"),
        weight_sha256=_pinned_weight_sha256("EleutherAI/pythia-160m-seed2"),
        role="seed_replication",
    ),
    "HuggingFaceTB/SmolLM2-135M": ModelSpec(
        model_id="HuggingFaceTB/SmolLM2-135M",
        short_name="smollm2-135m",
        family="llama",
        main_first_token="TEXT",
        first_token_source=(
            "inferred from tokenizer default (BOS added: no; [19556, 905]); "
            "opened HF README.md and SmolLM2 paper arXiv:2502.02737v1 do not state chunk-start BOS packing"
        ),
        training_context_length=2048,
        training_context_source=(
            "opened SmolLM2 paper arXiv:2502.02737v1 §3.1 ('with a sequence length of 2048') and opened "
            "huggingface/smollm text/pretraining/smollm2/config_smollm2_135M.yaml ('sequence_length: 2048'). "
            "Additional evidence on released checkpoint: HF card table header reads 'SmolLM2-135M-8k' and "
            "initial commit d6a5589c23 config.json _name_or_path is '.../135M-lc-100k-12B/hf_toni'; "
            "HfApi.model_info confirms 'HuggingFaceTB/SmolLM2-135M-8k' is an alias of 'HuggingFaceTB/SmolLM2-135M' "
            "(commit 93efa2f097d5, model.safetensors sha256 80521b40...55da1). However, no prose sentence in "
            "the paper or card states an 8192 training length for 135M, so this single entry stays capped at 2048."
        ),
        eval_max_length=2048,
        commit_sha=resolve_pinned_revision("HuggingFaceTB/SmolLM2-135M", "main"),
        weight_sha256=_pinned_weight_sha256("HuggingFaceTB/SmolLM2-135M"),
        role="g0_and_tier_b_replication",
    ),
    "marin-community/delphi-2e19-157Mparams-25.8Btokens": ModelSpec(
        model_id="marin-community/delphi-2e19-157Mparams-25.8Btokens",
        short_name="marin-delphi-157m",
        family="qwen3",
        main_first_token="BOS",
        first_token_source=(
            "inferred from tokenizer default (BOS added: yes; [128000, 9906, 1917]); "
            "opened HF README.md does not state chunk-start BOS packing"
        ),
        training_context_length=4096,
        training_context_source="opened HF README.md ## Training table: 'Sequence length | 4096'",
        eval_max_length=2048,
        commit_sha=resolve_pinned_revision("marin-community/delphi-2e19-157Mparams-25.8Btokens", "main"),
        weight_sha256=_pinned_weight_sha256("marin-community/delphi-2e19-157Mparams-25.8Btokens"),
        rope_recipe_source=(
            "opened HF README.md ## Model details table: 'RoPE (θ = 500000, Llama 3-style scaling)'"
        ),
        role="capped_temperature_contrast_conditional",
    ),
    "openai-community/gpt2": ModelSpec(
        model_id="openai-community/gpt2",
        short_name="gpt2",
        family="gpt2",
        main_first_token="TEXT",
        first_token_source=(
            "inferred from tokenizer default (BOS added: no; [15496, 995]); "
            "opened HF README.md does not state chunk-start BOS packing"
        ),
        training_context_length=1024,
        training_context_source=(
            "opened HF README.md: 'The inputs are sequences of 1024 consecutive tokens.'"
        ),
        eval_max_length=1024,
        commit_sha=resolve_pinned_revision("openai-community/gpt2", "main"),
        weight_sha256=_pinned_weight_sha256("openai-community/gpt2"),
        role="anchor",
    ),
    "allenai/OLMo-2-0425-1B": ModelSpec(
        model_id="allenai/OLMo-2-0425-1B",
        short_name="olmo2-1b",
        family="olmo2",
        main_first_token="TEXT",
        first_token_source=(
            "tokenizer default adds no BOS ('Hello world' -> [9906, 1917]); opened official config "
            "allenai/OLMo/configs/official-0425/OLMo2-1B-stage2-seed42.yaml sets 'eos_token_id: 100257' "
            "with no bos_token_id, and opened allenai/olmo-cookbook/docs/how-to-tokenize.md appends "
            "document-end EOS without chunk-start BOS -> main condition if included in E2-E4 is TEXT "
            "(Phase 0 8-doc inclusion bracket runs identically under BOS per v6 with TEXT logged alongside)"
        ),
        training_context_length=4096,
        training_context_source=(
            "opened HF README.md table row 'OLMo 2-1B': 'Context Length | 4096' and opened "
            "allenai/OLMo/configs/official-0425/OLMo2-1B-stage2-seed42.yaml: 'max_sequence_length: 4096'"
        ),
        eval_max_length=512,
        commit_sha=resolve_pinned_revision("allenai/OLMo-2-0425-1B", "main"),
        weight_sha256=_pinned_weight_sha256("allenai/OLMo-2-0425-1B"),
        role="phase0_diagnostic_only_bos_bracket",
    ),
}


def validate_eval_context_length(model_id: str, seq_len: int) -> None:
    """Enforce that known models never exceed training_context_length or eval_max_length (P12)."""
    spec = get_model_spec(model_id)
    req = int(seq_len)
    if req > int(spec.training_context_length):
        raise ValueError(
            f"Requested evaluation length {req} exceeds documented training_context_length="
            f"{spec.training_context_length} for '{spec.model_id}' "
            f"(source: {spec.training_context_source})."
        )
    if req > int(spec.eval_max_length):
        raise ValueError(
            f"Requested evaluation length {req} exceeds eval_max_length={spec.eval_max_length} "
            f"for '{spec.model_id}'."
        )

PYTHIA_E3_MAIN_STEPS: tuple[int, ...] = (
    0, 16, 64, 128, 256, 512,
    1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000,
    16000, 32000, 64000, 100000, 143000,
)
PYTHIA_E3_DYNAMIC_STEPS: tuple[int, ...] = (
    0, 512, 1000, 2000, 4000, 8000, 32000, 143000,
)
PYTHIA_E3_REPLICATION_STEPS: tuple[int, ...] = (
    0, 512, 1000, 2000, 4000, 8000, 16000, 32000, 64000, 143000,
)


@dataclass(frozen=True)
class TierConfig:
    """Compute tier parameters (Audit #10: pilot held-out count fixed at 32)."""

    name: str
    n_main: int
    n_held_out: int
    n_code: int
    n_random: int
    n_repeated: int
    max_len: int
    trunc_lengths: tuple[int, ...]
    min_bin_rows: int


TIER_CONFIGS: dict[str, TierConfig] = {
    "smoke": TierConfig(
        name="smoke",
        n_main=2,
        n_held_out=2,
        n_code=2,
        n_random=2,
        n_repeated=2,
        max_len=256,
        trunc_lengths=(256,),
        min_bin_rows=1,
    ),
    "pilot": TierConfig(
        name="pilot",
        n_main=32,
        n_held_out=32,
        n_code=16,
        n_random=16,
        n_repeated=8,
        max_len=512,
        trunc_lengths=(256, 512),
        min_bin_rows=1000,
    ),
    "full": TierConfig(
        name="full",
        n_main=128,
        n_held_out=32,
        n_code=64,
        n_random=64,
        n_repeated=16,
        max_len=2048,
        trunc_lengths=(256, 512, 1024, 2048),
        min_bin_rows=1000,
    ),
}


@dataclass
class PreparedInputs:
    """Equal-length, zero-padding tokenized batch with explicit first-token metadata (F5, F7)."""

    input_ids: Tensor  # (N, T) long
    first_token_condition: str  # "BOS" or "TEXT"
    first_token_ids: list[int]
    probe_start: int
    probe_end: int
    probe_len: int
    doc_ids: list[str]
    source_lines: list[Optional[int]]
    domain: str

    def assert_first_token_invariant(self, other: "PreparedInputs") -> None:
        """Fix F5: verify position-0 token IDs are identical across interventions."""
        if self.first_token_ids != other.first_token_ids:
            raise AssertionError(
                f"F5 violation: first-token IDs drifted ({self.first_token_ids[:4]} vs {other.first_token_ids[:4]})"
            )


def get_model_spec(model_id: str) -> ModelSpec:
    """Return ModelSpec for a known model_id (resolving aliases like gpt2), raising KeyError if unregistered."""
    canon = canonicalize_model_id(model_id)
    if canon not in MODEL_SPECS:
        raise KeyError(
            f"Model '{model_id}' not registered in MODEL_SPECS. Known: {sorted(MODEL_SPECS.keys())}"
        )
    return MODEL_SPECS[canon]


def resolve_bos_token_id(tokenizer: Any) -> int:
    """Resolve BOS token ID (falling back to EOS when BOS is None)."""
    bos = getattr(tokenizer, "bos_token_id", None)
    if bos is not None:
        return int(bos)
    eos = getattr(tokenizer, "eos_token_id", None)
    if eos is not None:
        return int(eos)
    raise ValueError("Tokenizer has neither bos_token_id nor eos_token_id.")


def _encode_no_special(tokenizer: Any, text: str) -> list[int]:
    """Tokenize text deterministically without adding special tokens."""
    if hasattr(tokenizer, "encode"):
        ids = tokenizer.encode(text, add_special_tokens=False)
        return [int(x) for x in ids]
    out = tokenizer(text, add_special_tokens=False, truncation=False)
    raw = out["input_ids"]
    if isinstance(raw, torch.Tensor):
        return [int(x) for x in raw.reshape(-1).tolist()]
    if raw and isinstance(raw[0], list):
        return [int(x) for x in raw[0]]
    return [int(x) for x in raw]


def filter_documents_cross_tokenizer(
    records: Sequence[Mapping[str, Any]],
    tokenizers: Mapping[str, Any],
    n_natural_main: int = 128,
    n_natural_held_out: int = 32,
    n_code: int = 64,
    min_tokens: int = MIN_DOC_TOKENS,
) -> list[dict[str, Any]]:
    """Deterministically select natural (non-Github) and code (Github) documents in file order.

    A document is kept if and only if its token count (without special tokens) is at least
    ``min_tokens`` under EVERY tokenizer in ``tokenizers``.
    """
    n_nat_target = n_natural_main + n_natural_held_out
    natural_docs: list[dict[str, Any]] = []
    code_docs: list[dict[str, Any]] = []

    for rec in records:
        if len(natural_docs) >= n_nat_target and len(code_docs) >= n_code:
            break
        text = str(rec.get("text", ""))
        text_bytes = text.encode("utf-8")
        if len(text_bytes) < min_tokens:  # P2: safe lower bound for byte-level BPE (>= 1 byte/token)
            continue
        meta = rec.get("meta") or {}
        pile_set = str(meta.get("pile_set_name", rec.get("pile_set_name", "unknown")))
        is_code = pile_set == "Github"
        if is_code and len(code_docs) >= n_code:
            continue
        if not is_code and len(natural_docs) >= n_nat_target:
            continue

        tok_lens: dict[str, int] = {}
        ok = True
        for name, tok in tokenizers.items():
            tlen = len(_encode_no_special(tok, text))
            tok_lens[name] = int(tlen)
            if tlen < min_tokens:
                ok = False
                break
        if not ok:
            continue

        entry = {
            "source_line": int(rec["source_line"]),
            "pile_set_name": pile_set,
            "sha256": hashlib.sha256(text_bytes).hexdigest(),
            "token_lengths": tok_lens,
            "text": text,
        }
        if is_code:
            entry["doc_id"] = f"code_{len(code_docs):03d}"
            entry["split"] = "code"
            code_docs.append(entry)
        else:
            idx = len(natural_docs)
            if idx < n_natural_main:
                entry["doc_id"] = f"nat_main_{idx:03d}"
                entry["split"] = "natural_main"
            else:
                entry["doc_id"] = f"nat_heldout_{idx - n_natural_main:03d}"
                entry["split"] = "natural_held_out"
            natural_docs.append(entry)

    if len(natural_docs) < n_nat_target or len(code_docs) < n_code:
        raise RuntimeError(
            f"Insufficient long documents >= {min_tokens} tokens: "
            f"got natural={len(natural_docs)}/{n_nat_target}, code={len(code_docs)}/{n_code}"
        )
    return natural_docs + code_docs


def _stream_pile_test_jsonl_zst(
    repo_id: str = "monology/pile-test-val",
    filename: str = "test.jsonl.zst",
):
    """Yield ``{"source_line": idx, "text": ..., "meta": ...}`` in file order via HTTP zstd stream."""
    import urllib.request
    import zstandard as zstd
    from huggingface_hub import hf_hub_url

    url = hf_hub_url(repo_id=repo_id, filename=filename, repo_type="dataset")
    req = urllib.request.Request(url, headers={"User-Agent": "sdpa-dynamics/0.2"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        dctx = zstd.ZstdDecompressor()
        with dctx.stream_reader(resp, read_size=131072) as reader:
            text_stream = io.TextIOWrapper(reader, encoding="utf-8", errors="replace")
            for line_idx, raw_line in enumerate(text_stream):
                raw_line = raw_line.strip()
                if not raw_line:
                    continue
                try:
                    obj = json.loads(raw_line)
                except json.JSONDecodeError:
                    continue
                obj["source_line"] = line_idx
                yield obj


def build_or_load_pile_manifest(
    manifest_dir: str | Path = "data",
    n_natural_main: int = 128,
    n_natural_held_out: int = 32,
    n_code: int = 64,
    min_tokens: int = MIN_DOC_TOKENS,
    tokenizer_ids: Sequence[str] = FILTER_TOKENIZER_IDS,
    force_rebuild: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load cached Pile-test manifest or stream and filter ``monology/pile-test-val`` deterministically."""
    out_dir = Path(manifest_dir)
    manifest_path = out_dir / "pile_test_manifest.jsonl"
    meta_path = out_dir / "pile_test_manifest_meta.json"
    norm_toks = tuple(canonicalize_model_id(t) for t in tokenizer_ids)

    if not force_rebuild and manifest_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta_toks = tuple(canonicalize_model_id(t) for t in meta.get("tokenizer_ids", ()))
        if (
            meta.get("n_natural_main") == n_natural_main
            and meta.get("n_natural_held_out") == n_natural_held_out
            and meta.get("n_code") == n_code
            and meta.get("min_tokens") == min_tokens
            and meta_toks == norm_toks
        ):
            docs = [
                json.loads(line)
                for line in manifest_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            return docs, meta

    from transformers import AutoTokenizer

    tokenizers = {
        tid: AutoTokenizer.from_pretrained(
            canonicalize_model_id(tid),
            revision=resolve_pinned_revision(tid, "main"),
        )
        for tid in tokenizer_ids
    }
    docs = filter_documents_cross_tokenizer(
        records=_stream_pile_test_jsonl_zst(),
        tokenizers=tokenizers,
        n_natural_main=n_natural_main,
        n_natural_held_out=n_natural_held_out,
        n_code=n_code,
        min_tokens=min_tokens,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_jsonl = manifest_path.with_suffix(".jsonl.tmp")
    with tmp_jsonl.open("w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    tmp_jsonl.replace(manifest_path)

    meta = {
        "source_repo": "monology/pile-test-val",
        "source_file": "test.jsonl.zst",
        "selection_order": "deterministic_file_order",
        "n_natural_main": int(n_natural_main),
        "n_natural_held_out": int(n_natural_held_out),
        "n_code": int(n_code),
        "min_tokens": int(min_tokens),
        "tokenizer_ids": list(tokenizer_ids),
        "contamination_log": CONTAMINATION_LOG,
        "source_lines": {d["doc_id"]: d["source_line"] for d in docs},
        "pile_set_counts": _count_pile_sets(docs),
    }
    tmp_meta = meta_path.with_suffix(".json.tmp")
    tmp_meta.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    tmp_meta.replace(meta_path)
    return docs, meta


def _count_pile_sets(docs: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for d in docs:
        key = str(d.get("pile_set_name", "unknown"))
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def select_split_docs(
    docs: Sequence[Mapping[str, Any]],
    split: str,
    limit: Optional[int] = None,
) -> list[dict[str, Any]]:
    """Select documents matching ``split`` (natural_main, natural_held_out, code) in manifest order."""
    selected = [dict(d) for d in docs if d.get("split") == split]
    if limit is not None:
        if len(selected) < limit:
            raise ValueError(f"Requested {limit} docs from split='{split}', only {len(selected)} available")
        selected = selected[:limit]
    return selected


def build_full_length_inputs(
    docs: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    seq_len: int,
    first_token_condition: str = "TEXT",
    probe_len: int = PROBE_LEN,
    domain: str = "natural",
) -> PreparedInputs:
    """Build equal-length (N, seq_len) inputs with explicit BOS or TEXT at position 0.

    Positions 1..seq_len-1 are IDENTICAL between BOS and TEXT for the same document;
    only position 0 differs.
    """
    if first_token_condition not in ("BOS", "TEXT"):
        raise ValueError(f"first_token_condition must be 'BOS' or 'TEXT', got '{first_token_condition}'")
    if seq_len <= probe_len:
        raise ValueError(f"seq_len={seq_len} must exceed probe_len={probe_len}")

    bos_id = resolve_bos_token_id(tokenizer) if first_token_condition == "BOS" else None
    rows: list[list[int]] = []
    first_ids: list[int] = []
    doc_ids: list[str] = []
    source_lines: list[Optional[int]] = []

    for idx, d in enumerate(docs):
        toks = _encode_no_special(tokenizer, str(d["text"]))
        if len(toks) < seq_len:
            raise ValueError(
                f"Document {d.get('doc_id', idx)} has {len(toks)} tokens < required seq_len={seq_len}"
            )
        seq = list(toks[:seq_len])
        if first_token_condition == "BOS":
            assert bos_id is not None
            seq[0] = int(bos_id)
        rows.append(seq)
        first_ids.append(int(seq[0]))
        doc_ids.append(str(d.get("doc_id", f"doc_{idx:03d}")))
        sl = d.get("source_line")
        source_lines.append(int(sl) if sl is not None else None)

    return PreparedInputs(
        input_ids=torch.tensor(rows, dtype=torch.long),
        first_token_condition=first_token_condition,
        first_token_ids=first_ids,
        probe_start=int(seq_len - probe_len),
        probe_end=int(seq_len),
        probe_len=int(probe_len),
        doc_ids=doc_ids,
        source_lines=source_lines,
        domain=domain,
    )


def build_left_truncation_inputs(
    docs: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    trunc_lengths: Sequence[int],
    first_token_condition: str = "TEXT",
    probe_len: int = PROBE_LEN,
    anchor_end: Optional[int] = None,
    domain: str = "natural",
) -> dict[int, PreparedInputs]:
    """Build left-truncated inputs sharing the EXACT same 128-token probe window across lengths.

    For each length T in ``trunc_lengths``, builds:
      - TEXT: ``toks[anchor_end - T : anchor_end]``
      - BOS:  ``[bos_id] + toks[anchor_end - (T - 1) : anchor_end]``
    Asserts that the final ``probe_len`` tokens are bit-identical across every T.
    """
    if first_token_condition not in ("BOS", "TEXT"):
        raise ValueError(f"first_token_condition must be 'BOS' or 'TEXT', got '{first_token_condition}'")
    lengths = sorted(int(t) for t in trunc_lengths)
    if not lengths:
        raise ValueError("trunc_lengths must be non-empty")
    anchor = int(anchor_end) if anchor_end is not None else lengths[-1]
    if anchor < lengths[-1]:
        raise ValueError(f"anchor_end={anchor} must be >= max(trunc_lengths)={lengths[-1]}")
    if lengths[0] <= probe_len:
        raise ValueError(f"min(trunc_lengths)={lengths[0]} must exceed probe_len={probe_len}")

    bos_id = resolve_bos_token_id(tokenizer) if first_token_condition == "BOS" else None
    encoded_docs: list[list[int]] = []
    for idx, d in enumerate(docs):
        toks = _encode_no_special(tokenizer, str(d["text"]))
        if len(toks) < anchor:
            raise ValueError(
                f"Document {d.get('doc_id', idx)} has {len(toks)} tokens < required anchor_end={anchor}"
            )
        encoded_docs.append(toks)

    out: dict[int, PreparedInputs] = {}
    ref_probe: Optional[Tensor] = None

    for T in lengths:
        rows: list[list[int]] = []
        first_ids: list[int] = []
        doc_ids: list[str] = []
        source_lines: list[Optional[int]] = []
        for idx, (d, toks) in enumerate(zip(docs, encoded_docs)):
            seq = list(toks[anchor - T : anchor])
            if first_token_condition == "BOS":
                assert bos_id is not None
                seq[0] = int(bos_id)
            rows.append(seq)
            first_ids.append(int(seq[0]))
            doc_ids.append(str(d.get("doc_id", f"doc_{idx:03d}")))
            sl = d.get("source_line")
            source_lines.append(int(sl) if sl is not None else None)

        ids_t = torch.tensor(rows, dtype=torch.long)
        probe_slice = ids_t[:, T - probe_len : T]
        if ref_probe is None:
            ref_probe = probe_slice.clone()
        else:
            if not torch.equal(probe_slice, ref_probe):
                raise AssertionError("Left-truncation probe windows are not identical across lengths!")

        out[T] = PreparedInputs(
            input_ids=ids_t,
            first_token_condition=first_token_condition,
            first_token_ids=first_ids,
            probe_start=int(T - probe_len),
            probe_end=int(T),
            probe_len=int(probe_len),
            doc_ids=doc_ids,
            source_lines=source_lines,
            domain=domain,
        )
    return out


def _valid_non_special_vocab_ids(tokenizer: Any) -> np.ndarray:
    vocab_size = int(getattr(tokenizer, "vocab_size", 0) or len(tokenizer))
    specials = set(getattr(tokenizer, "all_special_ids", []) or [])
    for attr in ("bos_token_id", "eos_token_id", "pad_token_id", "unk_token_id"):
        v = getattr(tokenizer, attr, None)
        if v is not None:
            specials.add(int(v))
    valid = [i for i in range(vocab_size) if i not in specials]
    if not valid:
        raise ValueError("No valid non-special vocabulary IDs found.")
    return np.asarray(valid, dtype=np.int64)


def build_synthetic_inputs(
    tokenizer: Any,
    kind: str,
    n_seqs: int,
    seq_len: int,
    first_token_condition: str = "TEXT",
    probe_len: int = PROBE_LEN,
    seed: int = 42,
) -> PreparedInputs:
    """Build synthetic control inputs: ``random_tokens`` or ``repeated_token``."""
    if kind not in ("random_tokens", "repeated_token"):
        raise ValueError(f"kind must be 'random_tokens' or 'repeated_token', got '{kind}'")
    if first_token_condition not in ("BOS", "TEXT"):
        raise ValueError(f"first_token_condition must be 'BOS' or 'TEXT', got '{first_token_condition}'")

    valid_ids = _valid_non_special_vocab_ids(tokenizer)
    rng = np.random.default_rng(seed)

    if kind == "random_tokens":
        arr = rng.choice(valid_ids, size=(n_seqs, seq_len), replace=True)
    else:
        chosen = rng.choice(valid_ids, size=n_seqs, replace=(n_seqs > len(valid_ids)))
        arr = np.repeat(chosen[:, None], seq_len, axis=1)

    if first_token_condition == "BOS":
        bos_id = resolve_bos_token_id(tokenizer)
        arr[:, 0] = int(bos_id)

    ids_t = torch.from_numpy(arr.astype(np.int64))
    return PreparedInputs(
        input_ids=ids_t,
        first_token_condition=first_token_condition,
        first_token_ids=[int(x) for x in arr[:, 0].tolist()],
        probe_start=int(seq_len - probe_len),
        probe_end=int(seq_len),
        probe_len=int(probe_len),
        doc_ids=[f"{kind}_{i:03d}" for i in range(n_seqs)],
        source_lines=[None] * n_seqs,
        domain=kind,
    )


def model_specs_as_dict() -> dict[str, dict[str, Any]]:
    """Return JSON-serializable snapshot of MODEL_SPECS."""
    return {k: asdict(v) for k, v in MODEL_SPECS.items()}
