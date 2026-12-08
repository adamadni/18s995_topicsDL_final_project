"""Unit tests for sdpa_dynamics.optimizers (Feature F7)."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from sdpa_dynamics.models import TinyCausalTransformer, TinyTransformerConfig
from sdpa_dynamics.optimizers import (
    AdamH,
    Muon,
    build_optimizer,
    zeropower_via_newtonschulz5,
)


@pytest.mark.parametrize("shape", [(16, 16), (32, 16), (16, 32)])
def test_newton_schulz_orthogonality(shape: tuple[int, int]) -> None:
    torch.manual_seed(0)
    g = torch.randn(shape, dtype=torch.float32)
    x = zeropower_via_newtonschulz5(g, steps=5)
    assert x.shape == shape
    assert torch.isfinite(x).all()

    sv = torch.linalg.svdvals(x)
    assert (sv > 0.65).all() and (sv < 1.35).all()

    # Zero matrix must return exact zeros without NaN
    z = zeropower_via_newtonschulz5(torch.zeros(shape, dtype=torch.float32))
    assert (z == 0.0).all()


@pytest.mark.parametrize("opt_name", ["adamw", "sgd", "muon", "adamh"])
@pytest.mark.parametrize("tie_embeddings", [False, True])
def test_build_optimizer_param_coverage_and_dedup(
    opt_name: str, tie_embeddings: bool
) -> None:
    torch.manual_seed(1)
    cfg = TinyTransformerConfig(
        vocab_size=32,
        max_seq_len=16,
        n_layers=2,
        d_model=16,
        n_heads=2,
        tie_embeddings=tie_embeddings,
    )
    model = TinyCausalTransformer(cfg)
    opt = build_optimizer(model, name=opt_name, lr=1e-2, weight_decay=0.05)

    grouped_ids = [id(p) for g in opt.param_groups for p in g["params"]]
    expected_ids = {id(p) for p in model.parameters() if p.requires_grad}
    assert len(grouped_ids) == len(set(grouped_ids)), "Duplicate parameter across groups!"
    assert set(grouped_ids) == expected_ids


def test_unknown_optimizer_raises() -> None:
    model = TinyCausalTransformer(
        TinyTransformerConfig(vocab_size=16, max_seq_len=8, n_layers=1, d_model=16, n_heads=2)
    )
    with pytest.raises(ValueError):
        build_optimizer(model, name="nonexistent", lr=1e-3)


def test_muon_routing_and_loss_decrease() -> None:
    torch.manual_seed(2)
    cfg = TinyTransformerConfig(vocab_size=32, max_seq_len=16, n_layers=2, d_model=32, n_heads=4)
    model = TinyCausalTransformer(cfg)
    opt = build_optimizer(model, name="muon", lr=1e-2, weight_decay=0.01)
    assert isinstance(opt, Muon)

    muon_ids = {id(p) for g in opt.param_groups if g.get("use_muon") for p in g["params"]}
    adamw_ids = {id(p) for g in opt.param_groups if not g.get("use_muon") for p in g["params"]}

    assert id(model.blocks[0].attn.w_q.weight) in muon_ids
    assert id(model.blocks[0].mlp.fc1.weight) in muon_ids
    assert id(model.token_emb.weight) in adamw_ids
    assert id(model.lm_head.weight) in adamw_ids
    assert id(model.blocks[0].norm1.weight) in adamw_ids

    x = torch.randint(0, 32, (4, 12))
    y = torch.roll(x, shifts=-1, dims=1)

    losses = []
    for _ in range(6):
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, 32), y.view(-1))
        losses.append(float(loss.item()))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    assert losses[-1] < losses[0]


def test_adamh_frobenius_sphere_invariant_and_loss_decrease() -> None:
    torch.manual_seed(3)
    cfg = TinyTransformerConfig(vocab_size=32, max_seq_len=16, n_layers=2, d_model=32, n_heads=4)
    model = TinyCausalTransformer(cfg)
    opt = build_optimizer(model, name="adamh", lr=2e-2, weight_decay=0.1)
    assert isinstance(opt, AdamH)

    hb_groups = [g for g in opt.param_groups if g.get("use_hyperball")]
    assert len(hb_groups) == 1
    assert hb_groups[0]["weight_decay"] == 0.0

    initial_radii = {id(p): float(p.detach().float().norm().item()) for p in hb_groups[0]["params"]}

    x = torch.randint(0, 32, (4, 12))
    y = torch.roll(x, shifts=-1, dims=1)

    losses = []
    for _ in range(10):
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, 32), y.view(-1))
        losses.append(float(loss.item()))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        # Verify exact Frobenius sphere invariance after every single step
        for p in hb_groups[0]["params"]:
            r0 = initial_radii[id(p)]
            r_now = float(p.detach().float().norm().item())
            assert abs(r_now - r0) / r0 < 1e-5

    assert losses[-1] < losses[0]


def test_adamw_and_sgd_weight_decay_grouping() -> None:
    cfg = TinyTransformerConfig(vocab_size=32, max_seq_len=16, n_layers=1, d_model=16, n_heads=2)
    model = TinyCausalTransformer(cfg)
    for name in ("adamw", "sgd"):
        opt = build_optimizer(model, name=name, lr=1e-2, weight_decay=0.05)
        wd_by_id = {id(p): g["weight_decay"] for g in opt.param_groups for p in g["params"]}
        assert wd_by_id[id(model.blocks[0].norm1.weight)] == 0.0
        assert wd_by_id[id(model.blocks[0].attn.w_q.weight)] == pytest.approx(0.05)
