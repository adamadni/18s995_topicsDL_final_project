"""Unit tests for sdpa_dynamics.train (Feature F7)."""

from __future__ import annotations

import json
import math

import pytest
import torch

from sdpa_dynamics.models import TinyTransformerConfig
from sdpa_dynamics.train import (
    TrainConfig,
    make_synthetic_corpus,
    sample_lm_batch,
    strip_model_for_json,
    train_tiny_transformer,
)


@pytest.mark.parametrize("optimizer_name", ["adamw", "sgd", "muon", "adamh"])
def test_train_smoke_all_optimizers(optimizer_name: str) -> None:
    lr = 5e-2 if optimizer_name == "sgd" else 1e-2
    cfg = TrainConfig(
        model_cfg=TinyTransformerConfig(
            vocab_size=32, max_seq_len=32, n_layers=2, d_model=32, n_heads=2
        ),
        optimizer_name=optimizer_name,
        lr=lr,
        steps=12,
        batch_size=4,
        seq_len=16,
        warmup_steps=2,
        eval_interval=6,
        eval_batches=2,
        seed=42,
    )
    train_tok, val_tok = make_synthetic_corpus(vocab_size=32, length=1024, seed=42)
    res = train_tiny_transformer(cfg, train_tokens=train_tok, val_tokens=val_tok)

    steps_logged = [e["step"] for e in res["trajectory"]]
    assert steps_logged == [0, 6, 12]
    assert res["final"]["eval_loss"] < res["trajectory"][0]["eval_loss"]

    serializable = strip_model_for_json(res)
    json.dumps(serializable)
    for entry in serializable["trajectory"]:
        assert math.isfinite(entry["eval_loss"])
        assert math.isfinite(entry["train_loss"])
        for v in entry["mean_metrics"].values():
            assert math.isfinite(v)


def test_train_determinism() -> None:
    cfg = TrainConfig(
        model_cfg=TinyTransformerConfig(
            vocab_size=32, max_seq_len=32, n_layers=2, d_model=32, n_heads=2
        ),
        optimizer_name="adamw",
        lr=1e-2,
        steps=8,
        batch_size=4,
        seq_len=16,
        eval_interval=4,
        eval_batches=2,
        seed=77,
    )
    train_tok, val_tok = make_synthetic_corpus(vocab_size=32, length=1024, seed=77)
    r1 = train_tiny_transformer(cfg, train_tokens=train_tok, val_tokens=val_tok)
    r2 = train_tiny_transformer(cfg, train_tokens=train_tok, val_tokens=val_tok)

    assert len(r1["trajectory"]) == len(r2["trajectory"])
    for e1, e2 in zip(r1["trajectory"], r2["trajectory"]):
        assert e1["eval_loss"] == pytest.approx(e2["eval_loss"], abs=1e-6)
        assert e1["mean_metrics"]["sink1_mean"] == pytest.approx(
            e2["mean_metrics"]["sink1_mean"], abs=1e-6
        )


def test_bos_token_toggle() -> None:
    train_tok, _ = make_synthetic_corpus(vocab_size=32, length=512, seed=5)
    rng1 = torch.Generator().manual_seed(0)
    x_bos, _ = sample_lm_batch(train_tok, batch_size=4, seq_len=12, rng=rng1, bos_token_id=0)
    assert (x_bos[:, 0] == 0).all()

    rng2 = torch.Generator().manual_seed(0)
    x_nobos, _ = sample_lm_batch(train_tok, batch_size=4, seq_len=12, rng=rng2, bos_token_id=None)
    # Synthetic corpus avoids token 0, so without bos_token_id position 0 is never 0
    assert (x_nobos[:, 0] != 0).all()


def test_lr_schedules() -> None:
    train_tok, val_tok = make_synthetic_corpus(vocab_size=32, length=512, seed=9)
    base = dict(
        model_cfg=TinyTransformerConfig(
            vocab_size=32, max_seq_len=32, n_layers=1, d_model=16, n_heads=2
        ),
        lr=1e-2,
        steps=10,
        batch_size=4,
        seq_len=12,
        warmup_steps=2,
        eval_interval=10,
        eval_batches=1,
        seed=9,
    )
    r_cos = train_tiny_transformer(
        TrainConfig(**base, lr_schedule="cosine", min_lr_ratio=0.1), train_tok, val_tok
    )
    r_const = train_tiny_transformer(
        TrainConfig(**base, lr_schedule="constant"), train_tok, val_tok
    )
    assert r_cos["final"]["lr"] < r_const["final"]["lr"]
    assert r_const["final"]["lr"] == pytest.approx(1e-2, rel=1e-5)
