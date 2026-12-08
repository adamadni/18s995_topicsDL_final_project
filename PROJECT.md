# Project: Mathematical Theory vs. Empirical Dynamics of Attention Sinks, Token Clustering, and SDPA Temperature

## Overview
A rigorous MIT 18.S995 (Topics in Deep Learning) research project investigating the connection — and disconnections — between the **mathematical theory of causal self-attention dynamics** (interacting particle systems on $\mathbb{S}^{d-1}$, metastable token clustering, causal token-1 anchoring, inverse-temperature $\beta$ phase transitions, rank collapse vs. entropy collapse) and **empirical phenomena in trained causal Transformers** (first-token and general/secondary attention sinks, NOP vs. Broadcast sinks, massive activations, compression valleys, residual-stream spherical clustering, and optimizer/architecture dependence across **Marin**, **OLMo / OLMo-2**, **Pythia**, **SmolLM2**, **GPT-2**, and controlled from-scratch Transformers). Both positive confirmations and clean falsifications (negative results) are first-class scientific outcomes.

---

## Architecture

### Dual-Track & Layered Research Architecture
1. **Core Library (`src/sdpa_dynamics/`)**: Single reusable Python package implementing decoupled mathematical/empirical metrics, an exact causal/bidirectional SDPA dynamical-system simulator, a configurable tiny causal Transformer, custom optimizers (AdamW, SGD+momentum, Muon, AdamH), a controlled training harness, and a memory-safe HuggingFace open-weight probing harness.
2. **Three-Tier Experimental Pipeline (`experiments/`)**:
   - **Suite 1 (`run_theory_sim.py`)**: Exact forward-pass dynamical-system simulations testing Geshkovski/Karagodin/Nguyen/Giorlandino–Goldt predictions (causal vs. bidirectional, $V=I$ vs. symmetric $V$, NOP vs. attraction sinks, $\beta$ phase transition, key-clustering $\to$ attention-entropy increase).
   - **Suite 2 (`run_open_weights.py`)**: Open-weight empirical probes across **Pythia-70M** (checkpoint trajectory `step0`→`step143000`, Pre-LN, AdamW), **Marin Delphi-157M** (6L/512d Qwen3, QK-Norm, **AdamH**, 3 token budgets), **OLMo-1B-hf** vs. **OLMo-2-0425-1B** (16L, Pre-LN no-QK-Norm vs. Post-RMSNorm + QK-Norm, targeted bf16 + early-training checkpoint), **SmolLM2-135M** (30L depth trajectory), and **GPT-2** (12L), plus causal inference-time $\beta$-scaling and BOS-ablation interventions.
   - **Suite 3 (`run_controlled_train.py`)**: Controlled from-scratch tiny causal Transformers ($L=6, d=128, H=4$) sweeping **optimizers** (AdamW, SGD+momentum, Muon, AdamH), **weight decay**, **SDPA temperature $\beta$**, **QK-Norm**, and **BOS presence** on real text.
3. **Documentation & Synthesis (`docs/`, `figures/`, `README.md`)**: Deep verified literature review & mathematical primer, open limitations & research directions, full experimental report with publication figures, and top-level reproduction guide.
4. **E2E Verification Track (`tests/e2e/`)**: Requirement-driven opaque-box test suite (`TEST_INFRA.md`, `TEST_READY.md`) verifying mathematical invariants, CLI pipelines, artifact integrity, and documentation completeness.

---

## Hardware & Resource Constraints (Verified in Step 0 Survey)
- **Compute**: CPU-only Linux VM — 2 Intel Xeon vCPUs @ 2.30 GHz (AVX2/FMA/F16C, no AVX-512), **7.8 GiB RAM** (7.3 GiB avail) + 8.0 GiB swap, **85 GiB free disk**, **no GPU**.
- **Runtime rules**:
  - Use `uv` project-local `.venv` (Python 3.12) with **CPU-only PyTorch** (`https://download.pytorch.org/whl/cpu`) and `transformers>=4.51.0` (required for `qwen3` / Marin Delphi and `olmo2`).
  - Set `torch.set_num_threads(2)` explicitly.
  - **Peak RSS ceiling**: $\le 5.5\text{ GiB}$. Tier-1 models ($\le 600\text{ MB}$: Pythia-70M, Marin Delphi-157M, SmolLM2-135M, GPT-2) run in `float32`; Tier-2 1B models (`OLMo-1B-hf`, `OLMo-2-0425-1B`) load **one at a time** in `bfloat16` with `low_cpu_mem_usage=True`, `attn_implementation="eager"`, $T \le 128$, $B=1$, followed by `del model; gc.collect()` and HF cache cleanup if disk exceeds 15 GB.
  - **Sequential heavy-compute execution**: Run M3 (1B open-weight probes) and M4 (from-scratch training) sequentially (never concurrently) to prevent RAM/CPU contention.

---

## Code Layout
```text
18s995_topicsDL_final_project/
├── PROJECT.md                        # Living project plan & interface contracts
├── TEST_INFRA.md                     # E2E testing methodology & architecture
├── TEST_READY.md                     # E2E suite readiness signal & coverage
├── pyproject.toml                    # uv / PEP 621 project & dependencies
├── README.md                         # Project overview, key findings, reproduction
├── docs/
│   ├── literature_review.md          # Deep verified lit review & mathematical primer
│   ├── research_directions.md        # Theory limitations & 5 falsifiable directions
│   └── experimental_report.md        # Full empirical synthesis (positive & negative)
├── src/
│   └── sdpa_dynamics/
│       ├── __init__.py
│       ├── metrics.py                # Sink, NOP/Broadcast, legacy pilot beta_eff (v2: logit_spread/logit_gap), residual clustering
│       ├── theory_sim.py             # Causal & bidirectional SDPA particle simulator
│       ├── models.py                 # Configurable tiny causal Transformer (norm/QK-norm/beta)
│       ├── optimizers.py             # AdamW wrapper, SGD+mom, Muon, AdamH (Hyperball)
│       ├── train.py                  # Controlled training loop + trajectory metric logging
│       └── probe_hf.py               # Memory-safe HF open-weight model probing harness
├── experiments/
│   ├── run_theory_sim.py             # Suite 1 CLI: theory simulator & beta transitions
│   ├── run_open_weights.py           # Suite 2 CLI: Pythia/Marin/OLMo/SmolLM2/GPT-2 probes
│   └── run_controlled_train.py       # Suite 3 CLI: controlled optimizer/beta/QK-norm ablations
├── tests/
│   ├── unit/                         # Unit tests for src/sdpa_dynamics/
│   └── e2e/                          # Opaque-box E2E tests (Tiers 1-4 + Tier 5)
├── results/
│   ├── theory_sim/                   # JSON/CSV numerical summaries from Suite 1
│   ├── open_weights/                 # JSON/CSV numerical summaries from Suite 2
│   └── controlled_train/             # JSON/CSV numerical summaries from Suite 3
└── figures/
    ├── theory_sim/                   # Publication PNG/PDF plots for Suite 1
    ├── open_weights/                 # Publication PNG/PDF plots for Suite 2
    └── controlled_train/             # Publication PNG/PDF plots for Suite 3
```
*(Note: `.agents/teamwork/` holds strictly agent metadata — NEVER source code, tests, or data.)*

---

## Feature Inventory
Every feature derived from `ORIGINAL_REQUEST.md` and Step 0 Survey (`explorer_survey_1`, `explorer_survey_2`, `explorer_survey_3`) is assigned a milestone below (zero unassigned):

| # | Feature | Description | Milestone | Source |
|---|---------|-------------|-----------|--------|
| F1 | Reproducible Python/uv environment | `.venv` with CPU PyTorch, `transformers>=4.51.0`, `scipy`, `matplotlib`, `pytest`, `pyproject.toml` | M1 | survey_1 |
| F2 | Decoupled attention-sink & general-sink metrics | First-token sink $\text{Sink}_1$, causal-exposure normalized column mass $c_j$, general sink Herfindahl/Gini/top-$k$, secondary non-BOS sinks | M1 | ORIGINAL_REQUEST, survey_3 |
| F3 | NOP vs. Broadcast sink disambiguator | Value-norm ratio $\rho_V = \|v_s\| / \text{median}\|v_j\|$ and effective update ratio $\|\alpha_{i,s} W_O v_s\| / \|\sum_{j \ne s} \alpha_{i,j} W_O v_j\|$ | M1 | survey_3 |
| F4 | Effective inverse temperature (pilot-only legacy $\beta_{\text{eff}}$; v2 uses `logit_spread` / `logit_gap`) & attention entropy | Logit std (`beta_eff_std` in pilot, `logit_spread` in v2), max logit (`logit_gap` in v2), attention entropy $H$, inverse participation ratio (IPR $Y_q$), Q/K norms | M1 | ORIGINAL_REQUEST, survey_2, survey_3 |
| F5 | Decoupled residual-clustering & outlier metrics | Raw $\text{eRank}(H)$ vs. non-BOS $\text{eRank}(H_{j>0})$, unit-sphere pairwise cosine similarity $\overline{\cos}(H_{j>0})$, BOS directional alignment $\overline{\cos}(h_j, h_0)$, BOS norm ratio, channel kurtosis, $W_O W_V$ spectral alignment | M1 | ORIGINAL_REQUEST, survey_2, survey_3 |
| F6 | Causal & bidirectional SDPA dynamical-system simulator | Exact sphere/Euclidean ODE & discrete-depth simulator with configurable $\beta$, $V$, causal mask, norm placement, NOP-sink ($v_0=0$) mode | M1 | ORIGINAL_REQUEST, survey_2 |
| F7 | Configurable tiny causal Transformer & optimizers | Pre-LN, Pre-RMSNorm, Post-RMSNorm, QK-Norm, explicit SDPA $\beta$, BOS toggle; **AdamW**, **SGD+momentum**, **Muon**, **AdamH** | M1 | ORIGINAL_REQUEST, survey_1, survey_3 |
| F8 | Memory-safe HuggingFace open-weight probing harness | Eager-attention & hidden-state extraction for Pythia, Marin Delphi, OLMo-1, OLMo-2, SmolLM2, GPT-2, plus inference-time $\beta$ scaling & BOS ablation | M1 | ORIGINAL_REQUEST, survey_1, survey_3 |
| F9 | Suite 1: Theory simulator & $\beta$ phase-transition experiments | Verify causal token-1 anchoring, two-clustering ($\pm \xi_{\max}$), REM $\beta$ transition (rank vs. entropy collapse), key-clustering $\to$ entropy increase, and NOP vs. attraction sink bifurcation | M2 | ORIGINAL_REQUEST, survey_2 |
| F10 | Suite 2: Open-weight empirical probes (Marin, OLMo, Pythia, SmolLM2, GPT-2) | Cross-model & checkpoint-trajectory comparison (Pythia-70M vs. Marin Delphi-157M; OLMo-1B vs. OLMo-2-0425-1B; SmolLM2-135M 30L; GPT-2) + inference-time $\beta$ sweep & BOS ablation | M3 | ORIGINAL_REQUEST, survey_1, survey_2, survey_3 |
| F11 | Suite 3: Controlled from-scratch optimizer & $\beta$/QK-Norm ablations | Matched small causal Transformers across AdamW/SGD/Muon/AdamH, weight decay, SDPA $\beta$ sweep, QK-Norm on/off, and BOS presence | M4 | ORIGINAL_REQUEST, survey_1, survey_3 |
| F12 | Deep verified literature review & mathematical explanation | Self-contained `docs/literature_review.md` synthesizing 40+ verified papers (2019–2026) on particle systems, causal masking, $\beta$ transitions, sinks, compression valleys, and optimizers | M5 | ORIGINAL_REQUEST, survey_2, survey_3 |
| F13 | Limitations analysis & concrete research directions | `docs/research_directions.md` cataloging theory-vs-LLM gaps and 5 concrete, falsifiable research directions | M5 | ORIGINAL_REQUEST, survey_2, survey_3 |
| F14 | Complete experimental report & publication figures | `docs/experimental_report.md` + `README.md` + publication plots summarizing all positive & negative results with exact JSON citations & reproduction commands | M5 | ORIGINAL_REQUEST |
| F15 | Opaque-box E2E test suite & adversarial hardening | `TEST_INFRA.md`, `TEST_READY.md`, Tiers 1–4 E2E tests + Tier 5 adversarial hardening + whole-project Forensic Audit | E2E / Final | Project Pattern |

---

## Milestones

| # | Name | Scope | Dependencies | Status | Sub-Orch Conv ID |
|---|------|-------|-------------|--------|------------------|
| M1 | `core_library` | F1–F8: `uv` env, `pyproject.toml`, `src/sdpa_dynamics/*`, unit tests (`tests/unit/`) | none | DONE (90/90 unit tests, Gate PASS) | `fd9e4777ca2dfab2eeec7de4faa30381` |
| M2 | `exp_theory_sim` | F9: Suite 1 CLI (`experiments/run_theory_sim.py`), `results/theory_sim/`, `figures/theory_sim/` | M1 | DONE (5 seeds, 4 figs, Auditor CLEAN, Gate PASS) | `2db9d1d6a8a74a7e191cfdf30d8e57c5` |
| M3 | `exp_open_weights` | F10: Suite 2 CLI (`experiments/run_open_weights.py`), `results/open_weights/`, `figures/open_weights/` | M1 | DONE (14 HF ckpts, 4 figs, Auditor CLEAN, Gate PASS) | `6d460178fe414a063d9729c33351241f` |
| M4 | `exp_controlled_train` | F11: Suite 3 CLI (`experiments/run_controlled_train.py`), `results/controlled_train/`, `figures/controlled_train/` | M1 | DONE (13 runs, 4 JSONs, 4 figs, Auditor CLEAN, Gate PASS) | `1fc7a708bbf588bce6d712d5a00fbc3a` |
| M5 | `docs_and_synthesis` | F12–F14: `docs/literature_review.md`, `docs/research_directions.md`, `docs/experimental_report.md`, `README.md` | M2, M3, M4 | DONE (4 docs, 56 verified refs, 22/22 Tier 4, Auditor CLEAN, Gate PASS) | `1b2639312a9fd4d011503d227fcdcd6c` |
| E2E | `e2e_testing_track` | F15 (part 1): `TEST_INFRA.md`, `tests/e2e/` (Tiers 1–4), `TEST_READY.md` | none (parallel with M1) | DONE (123 E2E tests, TEST_READY.md published, Gate PASS) | `a72d96ec1fa37ec446477f811000f9da` |
| Final | `final_e2e_verification` | F15 (part 2): Phase 1 pass 100% E2E Tiers 1–4; Phase 2 Tier 5 adversarial hardening + whole-project Forensic Audit | M5, E2E | DONE (227/227 tests pass: 90 unit + 123 T1–4 + 14 T5; Whole-Project Auditor CLEAN; Gate PASS) | `9643faa5b78f9c3275d5710487a18905` |

---

## Interface Contracts

### 1. `sdpa_dynamics.metrics`
All functions accept PyTorch `Tensor` (float32/float64, CPU) or NumPy arrays and return plain Python `dict[str, float]` or `Tensor` (JSON-serializable floats via `.item()`).
- `compute_attention_metrics(attn_weights: Tensor, logits: Optional[Tensor] = None, sink_threshold: float = 0.3) -> dict[str, float]`
  - Input: `attn_weights` shape `(B, H, T, T)` (causal lower-triangular rows summing to 1); optional pre-softmax `logits` `(B, H, T, T)` (with `-inf` or masked upper triangle).
  - Returns: `sink1_mean`, `sink1_frac_heads`, `general_sink_herfindahl`, `general_sink_top1_non_bos`, `general_sink_top3_mass`, `secondary_sink_max_non_bos`, `attn_entropy_mean`, `attn_entropy_non_bos`, `attn_ipr_mean`, and (when `logits` provided) legacy pilot-only `beta_eff_std` / `beta_eff_max_logit` (v2 pipeline uses `logit_spread` / `logit_gap`).
- `compute_value_transport_metrics(attn_weights: Tensor, values: Tensor, sink_idx: int = 0) -> dict[str, float]`
  - Input: `attn_weights` `(B, H, T, T)`, `values` `(B, H, T, d_v)`.
  - Returns: `rho_v_sink` ($\|v_{\text{sink}}\|_2 / \text{median}_j \|v_j\|_2$), `sink_update_ratio` ($\|\alpha_{i,s} v_s\|_2 / (\|\sum_{j\ne s}\alpha_{i,j} v_j\|_2 + \epsilon)$), `frac_nop_heads` (heads with `sink1 > 0.3` and `rho_v < 0.5`), `frac_broadcast_heads` (heads with `sink1 > 0.3` and `rho_v >= 0.5`).
- `compute_residual_geometry(hidden_states: Tensor, bos_idx: int = 0) -> dict[str, float]`
  - Input: `hidden_states` `(B, T, d)`.
  - Returns: `erank_all`, `erank_non_bos`, `cosine_non_bos_mean`, `cosine_to_bos_mean`, `bos_norm_ratio` ($\|h_0\|_2 / \text{median}_{j>0}\|h_j\|_2$), `channel_kurtosis_all`, `channel_kurtosis_non_bos`, `anisotropy_top1_sv_ratio_all`, `anisotropy_top1_sv_ratio_non_bos`.
- `compute_value_spectral_alignment(hidden_states: Tensor, w_ov: Tensor, bos_idx: int = 0) -> dict[str, float]`
  - Input: `hidden_states` `(B, T, d)`, `w_ov` `(d, d)` (effective $W_O W_V$).
  - Returns: `v_lambda_max_real`, `v_spectral_gap`, `non_bos_eigenvector_alignment` (mean $|\cos(h_j, \xi_{\max})|$ for $j \ne \text{bos}$).

### 2. `sdpa_dynamics.theory_sim`
- `SimConfig(n_tokens: int = 32, dim: int = 16, steps: int = 80, dt: float = 0.25, beta: float = 1.0, causal: bool = True, value_mode: str = "identity", norm_mode: str = "sphere", nop_sink_zero_v0: bool = False, seed: int = 42)`
  - `value_mode` $\in \{\text{"identity"}, \text{"symmetric\_pos"}, \text{"symmetric\_neg"}, \text{"random\_ortho"}, \text{"random\_gauss"}\}$.
  - `norm_mode` $\in \{\text{"sphere"}, \text{"pre\_ln"}, \text{"post\_ln"}, \text{"none"}\}$.
- `run_sdpa_dynamics(cfg: SimConfig) -> dict[str, Any]`
  - Returns `{"config": ..., "trajectory": list[dict[str, float]], "final": dict[str, float]}` where each step dict includes `step`, `t`, `cosine_non_bos_mean`, `cosine_to_bos_mean`, `erank_all`, `erank_non_bos`, `attn_entropy_mean`, `attn_ipr_mean`, `sink1_mean`, `token0_drift`.

### 3. `sdpa_dynamics.models` & `sdpa_dynamics.optimizers` & `sdpa_dynamics.train`
- `TinyTransformerConfig(vocab_size: int = 256, max_seq_len: int = 128, n_layers: int = 6, d_model: int = 128, n_heads: int = 4, mlp_ratio: int = 4, norm_type: str = "pre_ln", qk_norm: bool = False, beta_scale: float = 1.0, use_rope: bool = True, dropout: float = 0.0)`
  - `norm_type` $\in \{\text{"pre\_ln"}, \text{"pre\_rmsnorm"}, \text{"post\_rmsnorm"}\}$.
  - `forward(input_ids, return_diagnostics: bool = False)` returns logits (and if `return_diagnostics=True`, per-layer `attentions`, `logits`, `values`, `hidden_states`).
- `build_optimizer(model: nn.Module, name: str, lr: float, weight_decay: float = 0.01, **kwargs) -> torch.optim.Optimizer`
  - `name` $\in \{\text{"adamw"}, \text{"sgd"}, \text{"muon"}, \text{"adamh"}\}$.
  - `Muon`: Newton-Schulz orthogonalized momentum updates for 2D weight matrices + AdamW fallback for 1D/embedding/head parameters.
  - `AdamH`: Adam with Frobenius-sphere (Hyperball) normalization on 2D hidden matrices (no weight decay on normalized matrices), matching Marin Delphi's AdamH design.

### 4. `sdpa_dynamics.probe_hf`
- `probe_hf_model(model_id: str, prompts: list[str], revision: str = "main", dtype: str = "float32", max_length: int = 128, beta_multiplier: float = 1.0, ablate_bos: bool = False) -> dict[str, Any]`
  - Loads model with `attn_implementation="eager"`, `low_cpu_mem_usage=True`, extracts per-layer metrics via `sdpa_dynamics.metrics`, releases model memory (`del model; gc.collect()`), and returns structured JSON-serializable summary dict.

### 5. Experiment CLIs (`experiments/`)
Each CLI supports `--output-dir <path>` and `--quick` (fast smoke mode completing in <30s for testing) as well as full mode:
- `uv run python experiments/run_theory_sim.py [--quick] [--output-dir results/theory_sim] [--fig-dir figures/theory_sim]`
- `uv run python experiments/run_open_weights.py [--quick] [--output-dir results/open_weights] [--fig-dir figures/open_weights]`
- `uv run python experiments/run_controlled_train.py [--quick] [--output-dir results/controlled_train] [--fig-dir figures/controlled_train]`
All experiment scripts write deterministic JSON summaries (`summary.json` + per-experiment JSONs) containing exact `metadata` (timestamp, git commit/env, seeds, wall-clock seconds, config) and numerical results with zero NaN/Inf values.
