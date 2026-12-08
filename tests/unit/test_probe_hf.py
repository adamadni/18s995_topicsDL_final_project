"""Offline unit tests for sdpa_dynamics.probe_hf (Features F1 & F8).

Constructs tiny 2-layer HuggingFace models in memory across all 6 target architectures
(gpt2, gpt_neox, qwen3, llama with GQA, olmo, olmo2) with zero network downloads.
"""

from __future__ import annotations

import json
import math
from typing import Any

import pytest
import torch
import transformers
from packaging import version
from transformers import (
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
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from sdpa_dynamics import probe_hf
from sdpa_dynamics.probe_hf import _extract_w_ov, probe_hf_model, probe_loaded_model


class _DummyTokenizer:
    """Minimal offline tokenizer matching HF tokenizer __call__ interface."""

    def __init__(self, bos_token_id: int | None = 1, eos_token_id: int = 2) -> None:
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id

    def __call__(
        self,
        text: str,
        return_tensors: str = "pt",
        truncation: bool = True,
        max_length: int = 128,
        add_special_tokens: bool = True,
    ) -> dict[str, torch.Tensor]:
        # Deterministic byte-modulo mapping into [3, 60]
        ids = [3 + (ord(ch) % 55) for ch in text]
        if not ids:
            ids = [3, 4, 5]
        if truncation:
            ids = ids[:max_length]
        return {"input_ids": torch.tensor([ids], dtype=torch.long)}


def _build_tiny_model(arch: str) -> torch.nn.Module:
    torch.manual_seed(42)
    if arch == "gpt2":
        cfg = GPT2Config(
            vocab_size=64,
            n_positions=64,
            n_embd=32,
            n_layer=2,
            n_head=4,
            attn_implementation="eager",
        )
        return GPT2LMHeadModel(cfg).eval()
    if arch == "gpt_neox":
        cfg = GPTNeoXConfig(
            vocab_size=64,
            max_position_embeddings=64,
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=64,
            attn_implementation="eager",
        )
        return GPTNeoXForCausalLM(cfg).eval()
    if arch == "qwen3":
        cfg = Qwen3Config(
            vocab_size=64,
            max_position_embeddings=64,
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            intermediate_size=64,
            attn_implementation="eager",
        )
        return Qwen3ForCausalLM(cfg).eval()
    if arch == "llama":
        cfg = LlamaConfig(
            vocab_size=64,
            max_position_embeddings=64,
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            intermediate_size=64,
            attn_implementation="eager",
        )
        return LlamaForCausalLM(cfg).eval()
    if arch == "olmo":
        cfg = OlmoConfig(
            vocab_size=64,
            max_position_embeddings=64,
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=64,
            attn_implementation="eager",
        )
        return OlmoForCausalLM(cfg).eval()
    if arch == "olmo2":
        cfg = Olmo2Config(
            vocab_size=64,
            max_position_embeddings=64,
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=4,
            intermediate_size=64,
            attn_implementation="eager",
        )
        return Olmo2ForCausalLM(cfg).eval()
    raise ValueError(f"Unknown arch: {arch}")


ALL_6_ARCHS = ("gpt2", "gpt_neox", "qwen3", "llama", "olmo", "olmo2")


def test_env_torch_and_versions() -> None:
    assert version.parse(torch.__version__.split("+")[0]) >= version.parse("2.5.0")
    assert version.parse(transformers.__version__) >= version.parse("4.51.0")


@pytest.mark.parametrize("arch", ALL_6_ARCHS)
def test_w_ov_extraction_numerical_equivalence(arch: str) -> None:
    model = _build_tiny_model(arch)
    w_ov = _extract_w_ov(model, layer_idx=0)
    assert w_ov.shape == (32, 32)
    assert w_ov.dtype == torch.float32
    assert torch.isfinite(w_ov).all()

    # Verify numerically that x @ W_OV.T matches the layer's actual V->repeat_kv->O path (bias=0)
    torch.manual_seed(7)
    x = torch.randn((3, 32), dtype=torch.float32)
    expected_from_w_ov = x @ w_ov.T

    if arch == "gpt2":
        attn = model.transformer.h[0].attn
        qkv = x @ attn.c_attn.weight.detach().float()
        v = qkv[:, 64:96]
        direct = v @ attn.c_proj.weight.detach().float()
    elif arch == "gpt_neox":
        attn = model.gpt_neox.layers[0].attention
        qkv = x @ attn.query_key_value.weight.detach().float().T
        qkv = qkv.view(3, 4, 3, 8)
        v = qkv[:, :, 2, :].reshape(3, 32)
        direct = v @ attn.dense.weight.detach().float().T
    else:
        attn = model.model.layers[0].self_attn
        v = x @ attn.v_proj.weight.detach().float().T
        n_heads = model.config.num_attention_heads
        n_kv = getattr(model.config, "num_key_value_heads", None) or n_heads
        head_dim = 32 // n_heads
        if n_kv != n_heads:
            v = v.view(3, n_kv, head_dim).repeat_interleave(n_heads // n_kv, dim=1).reshape(3, 32)
        direct = v @ attn.o_proj.weight.detach().float().T

    assert torch.allclose(expected_from_w_ov, direct, atol=1e-5)


@pytest.mark.parametrize("arch", ALL_6_ARCHS)
def test_probe_loaded_model_all_6_architectures(arch: str) -> None:
    model = _build_tiny_model(arch)
    tok = _DummyTokenizer(bos_token_id=None if arch in ("olmo", "olmo2") else 1, eos_token_id=2)
    prompts = ["Hello world of attention!", "Second test prompt for SDPA."]

    keys_before = set(ALL_ATTENTION_FUNCTIONS.keys())
    res = probe_loaded_model(model, tok, prompts, max_length=24, model_id=f"tiny-{arch}")
    keys_after = set(ALL_ATTENTION_FUNCTIONS.keys())
    assert keys_before == keys_after, "Scoped probe key leaked into ALL_ATTENTION_FUNCTIONS!"

    assert res["model_type"] == arch
    assert res["n_layers"] == 2
    assert len(res["layers"]) == 2
    assert "embedding_geometry" in res
    assert "summary" in res
    for layer in res["layers"]:
        assert "beta_eff_std" not in layer
        for req in (
            "sink1_mean",
            "attn_entropy_mean",
            "logit_spread_allrows",
            "logit_gap_allrows",
            "rho_v_sink",
            "erank_all",
            "erank_non_bos",
            "cosine_non_bos_mean",
            "v_lambda_max_real",
            "non_bos_eigenvector_alignment",
        ):
            assert req in layer, f"Missing {req} in {arch} layer dict"
            assert math.isfinite(layer[req])
    json.dumps(res)


def test_beta_multiplier_and_ablate_bos_interventions() -> None:
    model = _build_tiny_model("llama")
    tok = _DummyTokenizer(bos_token_id=1, eos_token_id=2)
    prompts = ["Attention temperature scaling test prompt."]

    res_low = probe_loaded_model(model, tok, prompts, max_length=20, beta_multiplier=0.2)
    res_high = probe_loaded_model(model, tok, prompts, max_length=20, beta_multiplier=4.0)

    # Layer 0 receives identical embeddings, so logit_spread_allrows scales by exact ratio 4.0 / 0.2 = 20x
    assert res_high["layers"][0]["logit_spread_allrows"] == pytest.approx(
        20.0 * res_low["layers"][0]["logit_spread_allrows"], rel=1e-4
    )
    assert res_high["layers"][0]["attn_entropy_mean"] < res_low["layers"][0]["attn_entropy_mean"]

    # BOS ablation: zero NaNs, and sink1_mean drops to 1/T (only row 0 attends to token 0)
    res_no_bos = probe_loaded_model(model, tok, prompts, max_length=20, ablate_bos=True)
    # Prompt length is clipped to max_length=20 -> exact 1/20 = 0.05
    assert res_no_bos["layers"][0]["sink1_mean"] == pytest.approx(1.0 / 20.0, abs=1e-6)
    json.dumps(res_no_bos)


def test_probe_hf_model_monkeypatched_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _build_tiny_model("gpt2")
    tok = _DummyTokenizer()

    monkeypatch.setattr(
        probe_hf.AutoTokenizer,
        "from_pretrained",
        staticmethod(lambda *args, **kwargs: tok),
    )
    monkeypatch.setattr(
        probe_hf.AutoModelForCausalLM,
        "from_pretrained",
        staticmethod(lambda *args, **kwargs: model),
    )

    res = probe_hf_model(
        "offline/tiny-gpt2",
        prompts=["Testing offline probe_hf_model wrapper."],
        max_length=16,
    )
    assert res["model_id"] == "offline/tiny-gpt2"
    assert res["n_layers"] == 2
    json.dumps(res)
