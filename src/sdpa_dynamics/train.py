"""Deterministic controlled training harness with SDPA metric trajectory logging."""

from __future__ import annotations

import math
import random
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from sdpa_dynamics.metrics import (
    compute_attention_metrics,
    compute_residual_geometry,
    compute_value_spectral_alignment,
    compute_value_transport_metrics,
)
from sdpa_dynamics.models import TinyCausalTransformer, TinyTransformerConfig
from sdpa_dynamics.optimizers import build_optimizer


def set_deterministic(seed: int, num_threads: int = 2) -> None:
    """Seed Python, NumPy, and PyTorch RNGs and cap CPU thread count."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(num_threads)


@dataclass
class TrainConfig:
    """Configuration for controlled tiny-Transformer training runs."""

    model_cfg: TinyTransformerConfig = field(default_factory=TinyTransformerConfig)
    optimizer_name: str = "adamw"
    lr: float = 3e-3
    weight_decay: float = 0.01
    optimizer_kwargs: dict[str, Any] = field(default_factory=dict)
    steps: int = 200
    batch_size: int = 16
    seq_len: int = 64
    lr_schedule: str = "cosine"
    warmup_steps: int = 10
    min_lr_ratio: float = 0.1
    grad_clip: float = 1.0
    eval_interval: int = 50
    eval_batches: int = 4
    bos_token_id: Optional[int] = 0
    seed: int = 42
    num_threads: int = 2

    def __post_init__(self) -> None:
        if self.lr_schedule not in ("cosine", "constant"):
            raise ValueError(
                f"Invalid lr_schedule='{self.lr_schedule}'. Expected 'cosine' or 'constant'."
            )
        if self.steps < 0:
            raise ValueError(f"steps must be >= 0, got {self.steps}")
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
        if self.seq_len < 2 or self.seq_len > self.model_cfg.max_seq_len:
            raise ValueError(
                f"seq_len ({self.seq_len}) must be in [2, {self.model_cfg.max_seq_len}]."
            )


def make_synthetic_corpus(
    vocab_size: int = 256,
    length: int = 8192,
    seed: int = 42,
) -> tuple[Tensor, Tensor]:
    """Generate a learnable structured Markov/phrase token stream split 85%/15%.

    Avoids token 0 so ``bos_token_id=0`` remains cleanly distinct from regular tokens.
    """
    if vocab_size < 4:
        raise ValueError(f"vocab_size must be >= 4, got {vocab_size}")
    if length < 64:
        raise ValueError(f"length must be >= 64, got {length}")

    gen = torch.Generator(device="cpu").manual_seed(seed)
    n_regular = vocab_size - 1  # tokens 1 .. vocab_size - 1
    # Sparse transition logits with strong preferred successors (learnable structure)
    logits = torch.full((n_regular, n_regular), -4.0, dtype=torch.float32)
    for tok in range(n_regular):
        # 3 preferred next tokens per token + slight global motif
        for offset, weight in ((1, 4.5), (2, 3.0), (5, 2.0)):
            logits[tok, (tok + offset) % n_regular] = weight
        logits[tok, 0] = max(logits[tok, 0].item(), 1.2)  # frequent delimiter token 1
    probs = torch.softmax(logits, dim=-1)

    seq = torch.empty(length, dtype=torch.long)
    cur = int(torch.randint(0, n_regular, (1,), generator=gen).item())
    seq[0] = cur + 1
    for i in range(1, length):
        cur = int(torch.multinomial(probs[cur], num_samples=1, generator=gen).item())
        seq[i] = cur + 1

    split = int(0.85 * length)
    return seq[:split].contiguous(), seq[split:].contiguous()


def sample_lm_batch(
    tokens: Tensor,
    batch_size: int,
    seq_len: int,
    rng: torch.Generator,
    bos_token_id: Optional[int] = 0,
) -> tuple[Tensor, Tensor]:
    """Deterministically sample a causal LM batch (x, y) of shape (batch_size, seq_len)."""
    if tokens.ndim != 1:
        raise ValueError(f"tokens must be 1D, got shape {tuple(tokens.shape)}")
    n_tok = int(tokens.shape[0])
    if bos_token_id is not None:
        chunk_len = seq_len
        if n_tok <= chunk_len:
            raise ValueError(f"Token stream length {n_tok} too short for seq_len={seq_len}")
        starts = torch.randint(0, n_tok - chunk_len, (batch_size,), generator=rng)
        chunks = torch.stack([tokens[s : s + chunk_len] for s in starts.tolist()], dim=0)
        bos = torch.full((batch_size, 1), int(bos_token_id), dtype=torch.long)
        full = torch.cat([bos, chunks], dim=1)  # (B, seq_len + 1)
    else:
        chunk_len = seq_len + 1
        if n_tok <= chunk_len:
            raise ValueError(f"Token stream length {n_tok} too short for seq_len={seq_len}")
        starts = torch.randint(0, n_tok - chunk_len, (batch_size,), generator=rng)
        full = torch.stack([tokens[s : s + chunk_len] for s in starts.tolist()], dim=0)

    return full[:, :-1].contiguous(), full[:, 1:].contiguous()


def _compute_lr_multiplier(
    step: int,
    total_steps: int,
    warmup_steps: int,
    schedule: str,
    min_lr_ratio: float,
) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    if schedule == "constant":
        return 1.0
    if schedule == "cosine":
        denom = max(1, total_steps - warmup_steps)
        progress = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
        return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * progress))
    raise ValueError(f"Unsupported lr_schedule: {schedule}")


def evaluate_and_log(
    model: TinyCausalTransformer,
    val_tokens: Tensor,
    cfg: TrainConfig,
    step: int,
    train_loss: Optional[float] = None,
) -> dict[str, Any]:
    """Evaluate validation loss and log per-layer + layer-averaged SDPA metrics."""
    was_training = model.training
    model.eval()
    eval_rng = torch.Generator(device="cpu").manual_seed(cfg.seed + 100003)

    total_loss = 0.0
    layer_accum: list[dict[str, float]] = [{} for _ in range(model.cfg.n_layers)]
    diag_batches = max(1, cfg.eval_batches)

    try:
        with torch.no_grad():
            for b_idx in range(diag_batches):
                x, y = sample_lm_batch(
                    val_tokens,
                    batch_size=cfg.batch_size,
                    seq_len=cfg.seq_len,
                    rng=eval_rng,
                    bos_token_id=cfg.bos_token_id,
                )
                logits, diag = model(x, return_diagnostics=True)
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
                total_loss += float(loss.item())

                for layer_idx in range(model.cfg.n_layers):
                    attn_m = compute_attention_metrics(
                        diag["attentions"][layer_idx], logits=diag["logits"][layer_idx]
                    )
                    val_m = compute_value_transport_metrics(
                        diag["attentions"][layer_idx], diag["values"][layer_idx], sink_idx=0
                    )
                    geom_m = compute_residual_geometry(
                        diag["hidden_states"][layer_idx + 1], bos_idx=0
                    )
                    spec_m = compute_value_spectral_alignment(
                        diag["hidden_states"][layer_idx + 1], diag["w_ov"][layer_idx], bos_idx=0
                    )
                    merged = {**attn_m, **val_m, **geom_m, **spec_m}
                    if b_idx == 0:
                        layer_accum[layer_idx] = dict(merged)
                    else:
                        for k, v in merged.items():
                            layer_accum[layer_idx][k] += v
    finally:
        if was_training:
            model.train()

    eval_loss = total_loss / diag_batches
    eval_ppl = math.exp(min(eval_loss, 20.0))

    layer_metrics: list[dict[str, float]] = []
    for layer_idx, acc in enumerate(layer_accum):
        averaged: dict[str, float] = {"layer": int(layer_idx)}
        for k, v in acc.items():
            averaged[k] = float(v / diag_batches)
        layer_metrics.append(averaged)

    metric_keys = [k for k in layer_metrics[0].keys() if k != "layer"]
    mean_metrics: dict[str, float] = {
        k: float(sum(lm[k] for lm in layer_metrics) / len(layer_metrics))
        for k in metric_keys
    }

    entry: dict[str, Any] = {
        "step": int(step),
        "train_loss": float(train_loss) if train_loss is not None else float(eval_loss),
        "eval_loss": float(eval_loss),
        "eval_ppl": float(eval_ppl),
        "mean_metrics": mean_metrics,
        "layer_metrics": layer_metrics,
    }
    return entry


def strip_model_for_json(result: dict[str, Any]) -> dict[str, Any]:
    """Return a shallow copy of training output without the live PyTorch model."""
    return {k: v for k, v in result.items() if k != "model"}


def train_tiny_transformer(
    cfg: TrainConfig,
    train_tokens: Optional[Tensor] = None,
    val_tokens: Optional[Tensor] = None,
) -> dict[str, Any]:
    """Train a :class:`TinyCausalTransformer` and return trajectory metrics + trained model."""
    set_deterministic(cfg.seed, cfg.num_threads)
    t_start = time.perf_counter()

    if train_tokens is None or val_tokens is None:
        train_tokens, val_tokens = make_synthetic_corpus(
            vocab_size=cfg.model_cfg.vocab_size, length=8192, seed=cfg.seed
        )

    model = TinyCausalTransformer(cfg.model_cfg)
    optimizer = build_optimizer(
        model,
        name=cfg.optimizer_name,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        **dict(cfg.optimizer_kwargs),
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda s: _compute_lr_multiplier(
            step=s,
            total_steps=max(1, cfg.steps),
            warmup_steps=cfg.warmup_steps,
            schedule=cfg.lr_schedule,
            min_lr_ratio=cfg.min_lr_ratio,
        ),
    )

    train_rng = torch.Generator(device="cpu").manual_seed(cfg.seed + 17)
    trajectory: list[dict[str, Any]] = []

    # Step 0 baseline evaluation
    trajectory.append(evaluate_and_log(model, val_tokens, cfg, step=0, train_loss=None))

    model.train()
    last_train_loss: Optional[float] = None
    for step in range(1, cfg.steps + 1):
        x, y = sample_lm_batch(
            train_tokens,
            batch_size=cfg.batch_size,
            seq_len=cfg.seq_len,
            rng=train_rng,
            bos_token_id=cfg.bos_token_id,
        )
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if cfg.grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        scheduler.step()

        last_train_loss = float(loss.item())

        should_eval = (cfg.eval_interval > 0 and step % cfg.eval_interval == 0) or (
            step == cfg.steps
        )
        if should_eval:
            entry = evaluate_and_log(
                model, val_tokens, cfg, step=step, train_loss=last_train_loss
            )
            entry["lr"] = float(optimizer.param_groups[0]["lr"])
            trajectory.append(entry)

    wall_time = float(time.perf_counter() - t_start)
    return {
        "config": asdict(cfg),
        "trajectory": trajectory,
        "final": trajectory[-1],
        "wall_time_sec": wall_time,
        "model": model,
    }
