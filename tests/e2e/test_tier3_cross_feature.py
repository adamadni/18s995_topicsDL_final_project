"""Tier 3 E2E Tests: Cross-feature interactions and isolated CLI --quick integration.

Derived strictly from PROJECT.md Interface Contracts 1-5 and ORIGINAL_REQUEST.md.
CLI tests write exclusively into pytest tmp_path and verify zero mutation of repo
results/ and figures/ directories.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

_E2E_DIR = str(Path(__file__).resolve().parent)
if _E2E_DIR not in sys.path:
    sys.path.insert(0, _E2E_DIR)

import conftest as e2e

ATTN_ALL_KEYS = (
    "sink1_mean",
    "sink1_frac_heads",
    "general_sink_herfindahl",
    "general_sink_top1_non_bos",
    "general_sink_top3_mass",
    "secondary_sink_max_non_bos",
    "attn_entropy_mean",
    "attn_entropy_non_bos",
    "attn_ipr_mean",
    "logit_spread_allrows",
    "logit_gap_allrows",
)
VALUE_KEYS = (
    "rho_v_sink",
    "sink_update_ratio",
    "frac_nop_heads",
    "frac_broadcast_heads",
)
RESIDUAL_KEYS = (
    "erank_all",
    "erank_non_bos",
    "cosine_non_bos_mean",
    "cosine_to_bos_mean",
    "bos_norm_ratio",
    "channel_kurtosis_all",
    "channel_kurtosis_non_bos",
    "anisotropy_top1_sv_ratio_all",
    "anisotropy_top1_sv_ratio_non_bos",
)
SPECTRAL_KEYS = (
    "v_lambda_max_real",
    "v_spectral_gap",
    "non_bos_eigenvector_alignment",
)
SIM_STEP_KEYS = (
    "step",
    "t",
    "cosine_non_bos_mean",
    "cosine_to_bos_mean",
    "erank_all",
    "erank_non_bos",
    "attn_entropy_mean",
    "attn_ipr_mean",
    "sink1_mean",
    "token0_drift",
)


# ---------------------------------------------------------------------------
# Group A: Theory Simulator -> Metrics Pipeline
# ---------------------------------------------------------------------------


@pytest.mark.tier3
class TestTheorySimToMetricsPipeline:
    def test_causal_token1_anchoring_vs_bidirectional(self) -> None:
        from sdpa_dynamics.theory_sim import SimConfig, run_sdpa_dynamics

        res_causal = run_sdpa_dynamics(
            SimConfig(
                n_tokens=16,
                dim=8,
                steps=40,
                dt=0.25,
                beta=2.0,
                causal=True,
                value_mode="identity",
                norm_mode="sphere",
                nop_sink_zero_v0=False,
                seed=42,
            )
        )
        res_bidir = run_sdpa_dynamics(
            SimConfig(
                n_tokens=16,
                dim=8,
                steps=40,
                dt=0.25,
                beta=2.0,
                causal=False,
                value_mode="identity",
                norm_mode="sphere",
                nop_sink_zero_v0=False,
                seed=42,
            )
        )

        for tag, res in (("causal", res_causal), ("bidir", res_bidir)):
            assert {"config", "trajectory", "final"}.issubset(res.keys())
            assert len(res["trajectory"]) >= 40
            e2e.assert_finite_json_serializable(res, context=tag)
            for idx, step_d in enumerate(res["trajectory"]):
                e2e.assert_valid_metric_dict(
                    step_d, SIM_STEP_KEYS, context=f"{tag}[{idx}]", allow_int_keys=("step",)
                )

        # Causal token-0 anchoring on S^{d-1}: token 0 is stationary, non-BOS tokens align to token 0
        assert res_causal["final"]["token0_drift"] < 1e-4
        assert (
            res_causal["final"]["cosine_to_bos_mean"]
            > res_causal["trajectory"][0]["cosine_to_bos_mean"] + 0.15
        )
        assert res_causal["final"]["erank_all"] < res_causal["trajectory"][0]["erank_all"]

        # Bidirectional contrast: token 0 drifts significantly
        assert res_bidir["final"]["token0_drift"] > 1e-2
        assert res_bidir["final"]["token0_drift"] > res_causal["final"]["token0_drift"]

    def test_nop_sink_zero_v0_bifurcation(self) -> None:
        from sdpa_dynamics.theory_sim import SimConfig, run_sdpa_dynamics

        res_attract = run_sdpa_dynamics(
            SimConfig(
                n_tokens=16,
                dim=8,
                steps=40,
                dt=0.25,
                beta=2.0,
                causal=True,
                value_mode="identity",
                norm_mode="sphere",
                nop_sink_zero_v0=False,
                seed=42,
            )
        )
        res_nop = run_sdpa_dynamics(
            SimConfig(
                n_tokens=16,
                dim=8,
                steps=40,
                dt=0.25,
                beta=2.0,
                causal=True,
                value_mode="identity",
                norm_mode="sphere",
                nop_sink_zero_v0=True,
                seed=42,
            )
        )

        e2e.assert_finite_json_serializable(res_attract, context="attract")
        e2e.assert_finite_json_serializable(res_nop, context="nop")

        # Attraction sink pulls tokens toward token 0; NOP sink (v_0=0) prevents token-0 attraction
        assert (
            res_attract["final"]["cosine_to_bos_mean"]
            > res_nop["final"]["cosine_to_bos_mean"] + 0.15
        )
        assert 0.0 <= res_nop["final"]["sink1_mean"] <= 1.0
        assert res_nop["final"]["erank_non_bos"] >= 1.0 - 1e-5

    def test_beta_sweep_sharpness_and_key_clustering(self) -> None:
        from sdpa_dynamics.theory_sim import SimConfig, run_sdpa_dynamics

        res_low = run_sdpa_dynamics(
            SimConfig(
                n_tokens=16,
                dim=8,
                steps=40,
                dt=0.25,
                beta=0.5,
                causal=True,
                value_mode="identity",
                norm_mode="sphere",
                seed=42,
            )
        )
        res_mid = run_sdpa_dynamics(
            SimConfig(
                n_tokens=16,
                dim=8,
                steps=40,
                dt=0.25,
                beta=3.0,
                causal=True,
                value_mode="identity",
                norm_mode="sphere",
                seed=42,
            )
        )
        res_high = run_sdpa_dynamics(
            SimConfig(
                n_tokens=16,
                dim=8,
                steps=40,
                dt=0.25,
                beta=8.0,
                causal=True,
                value_mode="identity",
                norm_mode="sphere",
                seed=42,
            )
        )

        e2e.assert_finite_json_serializable(res_low, context="beta_low")
        e2e.assert_finite_json_serializable(res_mid, context="beta_mid")
        e2e.assert_finite_json_serializable(res_high, context="beta_high")

        # Initial beta sharpness contrast at step 0 (0.5 < 3.0 < 8.0)
        assert (
            res_high["trajectory"][0]["attn_entropy_mean"]
            < res_mid["trajectory"][0]["attn_entropy_mean"]
            < res_low["trajectory"][0]["attn_entropy_mean"]
        )
        assert (
            res_high["trajectory"][0]["attn_ipr_mean"]
            > res_mid["trajectory"][0]["attn_ipr_mean"]
            > res_low["trajectory"][0]["attn_ipr_mean"]
        )

        # Key-clustering -> attention entropy recovery at beta=3.0
        # (avoids exponential metastability trapping that occurs at beta=8.0)
        assert (
            res_mid["final"]["cosine_non_bos_mean"]
            > res_mid["trajectory"][0]["cosine_non_bos_mean"] + 0.1
        )
        assert (
            res_mid["final"]["attn_entropy_mean"]
            > res_mid["trajectory"][0]["attn_entropy_mean"]
        )

    @pytest.mark.parametrize(
        "norm_mode,value_mode",
        [
            ("sphere", "identity"),
            ("pre_ln", "identity"),
            ("post_ln", "identity"),
            ("none", "identity"),
            ("sphere", "symmetric_pos"),
            ("sphere", "symmetric_neg"),
            ("sphere", "random_ortho"),
            ("sphere", "random_gauss"),
        ],
    )
    def test_theory_sim_norm_and_value_mode_matrix(
        self, norm_mode: str, value_mode: str
    ) -> None:
        from sdpa_dynamics.theory_sim import SimConfig, run_sdpa_dynamics

        res = run_sdpa_dynamics(
            SimConfig(
                n_tokens=12,
                dim=8,
                steps=15,
                dt=0.2,
                beta=1.5,
                causal=True,
                value_mode=value_mode,
                norm_mode=norm_mode,
                seed=9,
            )
        )
        e2e.assert_finite_json_serializable(res, context=f"sim_{norm_mode}_{value_mode}")
        fin = res["final"]
        assert 0.0 <= fin["sink1_mean"] <= 1.0 + 1e-5
        assert fin["attn_entropy_mean"] >= -1e-6
        assert 0.0 < fin["attn_ipr_mean"] <= 1.0 + 1e-5
        assert fin["erank_all"] >= 1.0 - 1e-5
        assert fin["erank_non_bos"] >= 1.0 - 1e-5

    def test_theory_sim_seed_determinism(self) -> None:
        from sdpa_dynamics.theory_sim import SimConfig, run_sdpa_dynamics

        cfg = SimConfig(n_tokens=12, dim=8, steps=15, seed=123)
        r1 = run_sdpa_dynamics(cfg)
        r2 = run_sdpa_dynamics(cfg)
        for key in SIM_STEP_KEYS:
            assert math.isclose(
                float(r1["final"][key]), float(r2["final"][key]), rel_tol=1e-6, abs_tol=1e-7
            ), key


# ---------------------------------------------------------------------------
# Group B: Models + Optimizers + Metrics Pipeline
# ---------------------------------------------------------------------------


@pytest.mark.tier3
class TestModelOptimizerMetricsPipeline:
    @pytest.mark.parametrize("opt_name", ["adamw", "sgd", "muon", "adamh"])
    def test_all_optimizers_train_step_and_metrics_pipeline(self, opt_name: str) -> None:
        import torch
        import torch.nn.functional as F
        from sdpa_dynamics.metrics import (
            compute_attention_metrics,
            compute_residual_geometry,
            compute_value_spectral_alignment,
            compute_value_transport_metrics,
        )
        from sdpa_dynamics.models import TinyTransformerConfig
        from sdpa_dynamics.optimizers import build_optimizer

        torch.manual_seed(200)
        cfg = TinyTransformerConfig(
            vocab_size=64,
            max_seq_len=32,
            n_layers=2,
            d_model=32,
            n_heads=4,
            mlp_ratio=2,
            norm_type="pre_ln",
            qk_norm=False,
            beta_scale=1.0,
            use_rope=True,
            dropout=0.0,
        )
        model = e2e.build_tiny_transformer(cfg)
        opt = build_optimizer(model, name=opt_name, lr=1e-2, weight_decay=0.01)

        input_ids = torch.randint(0, cfg.vocab_size, (2, 16))
        targets = torch.randint(0, cfg.vocab_size, (2, 16))
        init_params = [p.detach().clone() for p in model.parameters()]

        for _ in range(4):
            opt.zero_grad()
            logits = model(input_ids, return_diagnostics=False)
            loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), targets.reshape(-1))
            assert torch.isfinite(loss).item()
            loss.backward()
            opt.step()

        max_diff = max(
            (p.detach() - p0).abs().max().item() for p, p0 in zip(model.parameters(), init_params)
        )
        assert max_diff > 0.0, f"{opt_name} produced zero parameter movement"
        for p in model.parameters():
            assert torch.isfinite(p).all()

        with torch.no_grad():
            out = model(input_ids, return_diagnostics=True)
        _, diag = e2e.unpack_forward_diagnostics(out, n_layers=cfg.n_layers)

        torch.manual_seed(201)
        w_ov_synth = torch.randn(cfg.d_model, cfg.d_model)

        for l_idx in range(cfg.n_layers):
            attn_m = compute_attention_metrics(
                diag["attentions"][l_idx], logits=diag["attn_logits"][l_idx]
            )
            e2e.assert_valid_metric_dict(
                attn_m, ATTN_ALL_KEYS, context=f"{opt_name}_L{l_idx}_attn"
            )
            assert 0.0 <= attn_m["sink1_mean"] <= 1.0
            assert attn_m["attn_entropy_mean"] >= 0.0
            assert attn_m["logit_spread_allrows"] >= 0.0

            val_m = compute_value_transport_metrics(
                diag["attentions"][l_idx], diag["values"][l_idx], sink_idx=0
            )
            e2e.assert_valid_metric_dict(
                val_m, VALUE_KEYS, context=f"{opt_name}_L{l_idx}_val"
            )
            assert val_m["rho_v_sink"] >= 0.0
            assert val_m["frac_nop_heads"] + val_m["frac_broadcast_heads"] <= 1.0 + 1e-6

            hs = diag["hidden_states"][l_idx]
            res_m = compute_residual_geometry(hs, bos_idx=0)
            e2e.assert_valid_metric_dict(
                res_m, RESIDUAL_KEYS, context=f"{opt_name}_L{l_idx}_res"
            )
            assert res_m["erank_all"] >= 1.0 - 1e-5
            assert res_m["erank_non_bos"] >= 1.0 - 1e-5

            spec_m = compute_value_spectral_alignment(hs, w_ov_synth, bos_idx=0)
            e2e.assert_valid_metric_dict(
                spec_m, SPECTRAL_KEYS, context=f"{opt_name}_L{l_idx}_spec"
            )
            assert 0.0 <= spec_m["non_bos_eigenvector_alignment"] <= 1.0 + 1e-5

    @pytest.mark.parametrize("norm_type", ["pre_ln", "pre_rmsnorm", "post_rmsnorm"])
    def test_norm_types_diagnostics_to_metrics(self, norm_type: str) -> None:
        import torch
        import torch.nn.functional as F
        from sdpa_dynamics.metrics import (
            compute_attention_metrics,
            compute_residual_geometry,
        )
        from sdpa_dynamics.models import TinyTransformerConfig
        from sdpa_dynamics.optimizers import build_optimizer

        torch.manual_seed(202)
        cfg = TinyTransformerConfig(
            vocab_size=64,
            max_seq_len=32,
            n_layers=2,
            d_model=32,
            n_heads=4,
            mlp_ratio=2,
            norm_type=norm_type,
        )
        model = e2e.build_tiny_transformer(cfg)
        opt = build_optimizer(model, name="adamw", lr=1e-2, weight_decay=0.01)

        input_ids = torch.randint(0, cfg.vocab_size, (2, 16))
        targets = torch.randint(0, cfg.vocab_size, (2, 16))
        for _ in range(2):
            opt.zero_grad()
            loss = F.cross_entropy(
                model(input_ids, return_diagnostics=False).reshape(-1, cfg.vocab_size),
                targets.reshape(-1),
            )
            assert torch.isfinite(loss).item()
            loss.backward()
            opt.step()

        with torch.no_grad():
            _, diag = e2e.unpack_forward_diagnostics(
                model(input_ids, return_diagnostics=True), n_layers=cfg.n_layers
            )

        for l_idx in range(cfg.n_layers):
            e2e.assert_valid_metric_dict(
                compute_attention_metrics(
                    diag["attentions"][l_idx], logits=diag["attn_logits"][l_idx]
                ),
                ATTN_ALL_KEYS,
                context=f"{norm_type}_L{l_idx}_attn",
            )
            e2e.assert_valid_metric_dict(
                compute_residual_geometry(diag["hidden_states"][l_idx]),
                RESIDUAL_KEYS,
                context=f"{norm_type}_L{l_idx}_res",
            )


# ---------------------------------------------------------------------------
# Group C: QK-Norm x Beta-Scale Interaction
# ---------------------------------------------------------------------------


@pytest.mark.tier3
class TestQKNormAndBetaScaleInteraction:
    @pytest.mark.parametrize("qk_norm", [False, True])
    def test_beta_scale_directional_effect_with_and_without_qk_norm(
        self, qk_norm: bool
    ) -> None:
        import torch
        from sdpa_dynamics.metrics import compute_attention_metrics
        from sdpa_dynamics.models import TinyTransformerConfig

        torch.manual_seed(7)
        input_ids = torch.randint(0, 64, (2, 16))
        results = {}

        for beta_scale in (0.25, 1.0, 4.0):
            torch.manual_seed(7)
            cfg = TinyTransformerConfig(
                vocab_size=64,
                max_seq_len=32,
                n_layers=2,
                d_model=32,
                n_heads=4,
                mlp_ratio=2,
                qk_norm=qk_norm,
                beta_scale=beta_scale,
            )
            model = e2e.build_tiny_transformer(cfg)
            with torch.no_grad():
                _, diag = e2e.unpack_forward_diagnostics(
                    model(input_ids, return_diagnostics=True), n_layers=2
                )
            m0 = compute_attention_metrics(
                diag["attentions"][0], logits=diag["attn_logits"][0]
            )
            e2e.assert_valid_metric_dict(
                m0, ATTN_ALL_KEYS, context=f"qknorm={qk_norm}_beta={beta_scale}"
            )
            results[beta_scale] = m0

        assert results[4.0]["logit_spread_allrows"] > results[1.0]["logit_spread_allrows"] > results[0.25]["logit_spread_allrows"]
        assert (
            results[4.0]["attn_entropy_mean"]
            < results[1.0]["attn_entropy_mean"]
            < results[0.25]["attn_entropy_mean"]
        )
        assert (
            results[4.0]["attn_ipr_mean"]
            > results[1.0]["attn_ipr_mean"]
            > results[0.25]["attn_ipr_mean"]
        )

    def test_qk_norm_actively_modulates_attention_logits(self) -> None:
        import torch
        from sdpa_dynamics.metrics import compute_attention_metrics
        from sdpa_dynamics.models import TinyTransformerConfig

        torch.manual_seed(77)
        input_ids = torch.randint(0, 64, (2, 16))

        metrics_by_flag = {}
        for qk_norm in (False, True):
            torch.manual_seed(77)
            cfg = TinyTransformerConfig(
                vocab_size=64,
                max_seq_len=32,
                n_layers=2,
                d_model=32,
                n_heads=4,
                mlp_ratio=2,
                qk_norm=qk_norm,
                beta_scale=1.0,
            )
            model = e2e.build_tiny_transformer(cfg)
            with torch.no_grad():
                _, diag = e2e.unpack_forward_diagnostics(
                    model(input_ids, return_diagnostics=True), n_layers=2
                )
            metrics_by_flag[qk_norm] = compute_attention_metrics(
                diag["attentions"][0], logits=diag["attn_logits"][0]
            )
            e2e.assert_valid_metric_dict(
                metrics_by_flag[qk_norm], ATTN_ALL_KEYS, context=f"qknorm={qk_norm}"
            )

        assert (
            abs(
                metrics_by_flag[True]["logit_spread_allrows"]
                - metrics_by_flag[False]["logit_spread_allrows"]
            )
            > 1e-6
        ), "qk_norm=True appears to be a no-op on attention logits"


# ---------------------------------------------------------------------------
# Group D: Isolated CLI --quick End-to-End Integration
# ---------------------------------------------------------------------------


@pytest.mark.tier3
class TestCLIQuickEndToEnd:
    def test_cli_run_theory_sim_quick(
        self, project_root: Path, tmp_path: Path
    ) -> None:
        _, out_dir, fig_dir = e2e.run_cli_quick(
            project_root, "experiments/run_theory_sim.py", tmp_path, timeout_s=60
        )
        e2e.assert_valid_summary_json(out_dir / "summary.json")
        e2e.assert_all_dir_jsons_finite(out_dir)
        e2e.assert_valid_png_files(fig_dir, min_count=1)

    def test_cli_run_controlled_train_quick(
        self, project_root: Path, tmp_path: Path
    ) -> None:
        _, out_dir, fig_dir = e2e.run_cli_quick(
            project_root, "experiments/run_controlled_train.py", tmp_path, timeout_s=120
        )
        e2e.assert_valid_summary_json(out_dir / "summary.json")
        e2e.assert_all_dir_jsons_finite(out_dir)
        e2e.assert_valid_png_files(fig_dir, min_count=1)

    def test_cli_run_open_weights_quick(
        self, project_root: Path, tmp_path: Path
    ) -> None:
        _, out_dir, fig_dir = e2e.run_cli_quick(
            project_root, "experiments/run_open_weights.py", tmp_path, timeout_s=180
        )
        e2e.assert_valid_summary_json(out_dir / "summary.json")
        e2e.assert_all_dir_jsons_finite(out_dir)
        e2e.assert_valid_png_files(fig_dir, min_count=1)
