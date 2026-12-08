# Mathematical Theory vs. Empirical Dynamics of Causal Self-Attention

**MIT 18.S995 (Topics in Deep Learning) Research Project**

This repository investigates the connections—and disconnections—between the **mathematical theory of causal self-attention dynamics** (interacting particle systems on $\mathbb{S}^{d-1}$, causal token-1 anchoring, $\pm\xi_{\max}$ two-clustering, and inverse-temperature $\beta$ phase transitions) and **empirical phenomena in trained causal Transformers** (first-token and secondary/general attention sinks, NOP vs. Broadcast value transport, massive activations, compression valleys, residual-stream clustering, and optimizer/architecture dependence across **Marin**, **OLMo / OLMo-2**, **Pythia**, **SmolLM2**, **GPT-2**, and controlled from-scratch Transformers).

Both **positive confirmations** and **clean negative results (falsifications)** are reported as first-class scientific outcomes.

---

## Headline Findings Summary

| Finding | Classification | Key Quantitative Result | Source Artifact |
|---|---|---|---|
| **Exact causal anchoring, $\pm\xi_{\max}$ two-clustering & $\beta$ phase transition** | Positive Confirmation | **10/10** simulator regression tests passed (5-seed `float64`): causal `token0_drift = 0.0` (vs. `1.2249` bidir), `symmetric_pos` eigenvector alignment `0.9860`, $\beta$ sweeps `erank_non_bos` `1.005 → 14.86` and `H_attn` `2.549 → 6.39e-5`. | `results/theory_sim/summary.json` |
| **$\beta$ universally controls attention sharpness & entropy** | Positive Confirmation | Inference $\beta$-scaling monotonically collapses entropy in Pythia, Marin, and SmolLM2; from-scratch $\beta$-sweep yields $\rho = -1.0000$ ($p = 1.40\times 10^{-24}$); across all 13 Suite 3 runs, $\rho = -0.9780$ ($p = 7.76\times 10^{-9}$). | `results/open_weights/exp2d_interventions.json`, `results/controlled_train/summary.json` |
| **Mid-depth raw `erank_all` drops are a BOS massive-norm artifact** | Positive Confirmation | Scaling $\|h_0\|$ by $10^4\times$ collapses `erank_all` (`14.96 → 1.02`) with `0.0` change in `erank_non_bos`; in real LLMs, $r(\text{BOS norm ratio}, \text{eRank gap}) = +0.749$ to $+0.998$ across all 6 families. | `results/theory_sim/exp1d.json`, `results/open_weights/exp2c_depth_and_sinks.json` |
| **Attention sinks & $\beta_{\mathrm{eff}}$ (pilot-only legacy metric; v2 uses `logit_spread` / `logit_gap`) are decoupled from non-BOS residual clustering** | **Negative Result (Falsified)** | Real BOS sinks are **NOP sinks** (`44.2%–72.2%` NOP heads, $\rho_V \approx 0.25–0.31$). Layerwise $r(\mathrm{Sink}_1, \overline{\cos}_{\text{nb}})$ is weak/negative in **5/6** open-weight families; Suite 3B $\rho(\mathrm{Sink}_1, \overline{\cos}_{\text{nb}}) = -0.8929$ ($p = 0.0068$); Suite 3 pilot $\rho(\beta_{\mathrm{eff}}, \mathrm{eRank}_{\text{nb}}) = +0.0604$ ($p = 0.8445$). | `results/open_weights/summary.json`, `results/controlled_train/summary.json` |
| **Bounded $\beta_{\mathrm{eff}}$ (pilot legacy; v2: `logit_spread` / `logit_gap`) + QK-Norm + AdamH does NOT prevent BOS NOP sinks (Marin vs. OLMo-2)** | **Negative Result (Falsified)** | **Marin Delphi-157M** (Pre-RMSNorm + QK-Norm + AdamH) bounds pilot `beta_eff_std = 2.22` yet forms stronger BOS NOP sinks (`0.2929`, `44.2%` NOP) than Pythia-70M (`0.2703`, `30.8%`). **OLMo-2-1B** (Post-RMSNorm + QK-Norm) cuts BOS sinks to `0.0843` (`0.55%` NOP) but shifts mass to secondary non-BOS sinks (`0.4284`). | `results/open_weights/exp2a_pythia_vs_marin.json`, `results/open_weights/exp2b_olmo1_vs_olmo2.json` |
| **Muon avoids logit explosion while doubling residual rank at small scale** | **Negative Result (Nuanced)** | Despite `3.57×` Frobenius growth on $W_Q$, Muon achieves `0.64×` QK spectral product and `0.62×` pilot `beta_eff_max_logit` (v2: `logit_gap`) of AdamW, doubles `erank_non_bos` (`38.03` vs. `18.95`), and wins on validation loss (`1.9055` vs. `2.1234`). | `results/controlled_train/exp3a_optimizers.json` |
| **BOS value-norm suppression precedes dominant BOS sinks** | Positive Precursor | At 1.25M / 320 steps, general non-BOS sinks dominate (`0.50`) while `sink1 ≈ 0.047`, yet fixed BOS already induces strong value suppression (`rho_v_sink = 0.6639` vs. `0.9658` without BOS). | `results/controlled_train/exp3c_bos_ablation.json` |

---

## Documentation & Deliverables

- **[Literature Review & Mathematical Foundations](docs/literature_review.md)**: Self-contained synthesis of 55+ verified papers covering interacting particle systems on $\mathbb{S}^{d-1}$, causal token-1 anchoring, $\pm\xi_{\max}$ two-clustering, REM $\beta$ phase transitions, NOP vs. Broadcast sinks, compression valleys, and optimizer/architecture geometry.
- **[Theoretical Limitations & 5 Falsifiable Research Directions](docs/research_directions.md)**: Systematic catalog of five theory-vs-LLM disconnections and five concrete research proposals with explicit hypotheses, protocols, and confirmation/falsification criteria.
- **[Full Experimental Report](docs/experimental_report.md)**: Complete numerical tables, statistical analyses, and all 12 publication figures across Suites 1, 2, and 3 (e.g., `figures/theory_sim/exp1c_beta_phase_transition.png`, `figures/open_weights/exp2b_olmo1_vs_olmo2_1b.png`, `figures/controlled_train/exp3_theory_empirics_phase.png`).

---

## Repository Layout

```text
.
├── docs/
│   ├── literature_review.md             # Deep verified literature review & mathematical primer
│   ├── research_directions.md           # Theory-vs-LLM gaps & 5 falsifiable directions
│   └── experimental_report.md           # Full empirical synthesis across Suites 1–3
├── src/sdpa_dynamics/
│   ├── metrics.py                       # Decoupled sink, NOP/Broadcast, v2 logit_spread/logit_gap (legacy pilot beta_eff), eRank, W_OV metrics
│   ├── theory_sim.py                    # Causal & bidirectional SDPA dynamical-system simulator
│   ├── models.py                        # Configurable TinyCausalTransformer (norm/QK-Norm/RoPE/beta)
│   ├── optimizers.py                    # AdamW, SGD+momentum, Muon (Newton-Schulz), AdamH (Hyperball)
│   ├── train.py                         # Controlled training loop & trajectory metric logger
│   └── probe_hf.py                      # Memory-safe HuggingFace open-weight probing harness
├── experiments/
│   ├── run_theory_sim.py                # Suite 1 CLI: dynamical-system simulations
│   ├── run_open_weights.py              # Suite 2 CLI: 14 checkpoints across 6 open-weight families
│   └── run_controlled_train.py          # Suite 3 CLI: 13 controlled from-scratch ablations
├── tests/
│   ├── unit/                            # 90 unit tests for src/sdpa_dynamics/
│   └── e2e/                             # Opaque-box E2E tests (Tiers 1–4)
├── results/                             # Deterministic JSON summaries (theory_sim, open_weights, controlled_train)
└── figures/                             # 12 publication PNG figures (4 per suite)
```

---

## Reproduction Instructions

### 1. Environment Setup (`uv` environment)
```bash
# Default Linux install (CUDA-enabled PyTorch wheels from PyPI + dev test dependencies)
uv sync

# CPU-only workstation install (explicit PyTorch CPU wheel index)
uv sync --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
```

### 2. Running the Pilot Suites (Suites 1–3)

- **Suite 1 — Dynamical-System Theory Simulator (`experiments/run_theory_sim.py`)**:
  ```bash
  # Quick smoke check (<15s)
  uv run python experiments/run_theory_sim.py --quick --output-dir /tmp/theory_sim_quick --fig-dir /tmp/theory_sim_quick_figs

  # Full 5-seed float64 reproduction (~2.4 min)
  uv run python experiments/run_theory_sim.py --output-dir results/theory_sim --fig-dir figures/theory_sim
  ```

- **Suite 2 — Open-Weight Empirical Probes (`experiments/run_open_weights.py`)**:
  ```bash
  # Quick offline smoke check (<20s, tiny synthetic HF models)
  uv run python experiments/run_open_weights.py --quick --output-dir /tmp/open_weights_quick --fig-dir /tmp/open_weights_quick_figs

  # Full 14-checkpoint reproduction (~17 min on CPU; supports --resume)
  uv run python experiments/run_open_weights.py --output-dir results/open_weights --fig-dir figures/open_weights --seed 42 --resume
  ```

- **Suite 3 — Controlled From-Scratch Optimizer/$\beta$/QK-Norm/BOS Ablations (`experiments/run_controlled_train.py`)**:
  ```bash
  # Quick smoke check (<30s)
  uv run python experiments/run_controlled_train.py --quick --output-dir /tmp/controlled_quick --fig-dir /tmp/controlled_quick_figs

  # Full 13-run WikiText-2 byte-level reproduction (~8 min on CPU; supports --resume)
  uv run python experiments/run_controlled_train.py --output-dir results/controlled_train --fig-dir figures/controlled_train --seed 42 --resume
  ```

### 3. Aligned v6 Pre-Registered Pipeline (Phase 0 Gates & GPU Runbook)

Full pre-registered scope and rule-change log:
- **[Project Scope & Pre-Registered Protocol (Aligned v6)](docs/PROJECT_SCOPE.md)**
- **[Pre-Registration Change Log](docs/PREREG_CHANGES.md)**

All v2 model runs enforce strict `fp32` (`HFProbeHarness`), documented training-context bounds (`validate_eval_context_length`), pinned 40-char checkpoint SHAs (`src/sdpa_dynamics/checkpoint_shas.json`), and configurable `head_display`/`H2`/`H3`/`D1`/`D4` decision rules via `--rules-config <rules.json>` (Phase 0 gates via `results/phase0/` must pass before non-smoke E1–E4 runs).

```bash
# Phase 0 (Gates G0 & G1, Marin audit, isolated-subprocess OLMo-2 diagnostic, forensic 4930 trace)
# Run only after scope freeze is confirmed by the project owner:
uv run python experiments/run_phase0_gates.py --device cpu --tier pilot --output-dir results/phase0

# Full GPU Runbook (Tier A + optional Tier B, after Phase 0 G0 + G1 gate verdicts):
uv run python experiments/run_e1.py --tier full --output-dir results/e1
uv run python experiments/run_e2a.py --tier full --device cuda --batch-size 4 --domain natural --output-dir results/e2a --resume
uv run python experiments/run_e2b.py --tier full --device cuda --batch-size 4 --domain natural --output-dir results/e2b --resume
# If Gate G1 fails in TEXT, substitute the route-only branch:
# uv run python experiments/run_e2b.py --tier full --device cuda --batch-size 4 --domain natural --route-only --output-dir results/e2b --resume
uv run python experiments/run_e3.py --tier full --device cuda --batch-size 4 --output-dir results/e3 --resume
uv run python experiments/run_e4.py --tier full --device cuda --batch-size 4 --output-dir results/e4 --resume
uv run python experiments/make_v2_figures.py --results-dir results --output-dir figures/v2 --primary-model EleutherAI/pythia-160m --final
uv run python experiments/verify_citations.py
```

### 4. Verification & Test Suite (`pytest`)
```bash
# Full test suite (unit + E2E Tiers 1–4)
uv run pytest tests/unit tests/e2e/ -v

# Tier 4 deliverables & cross-artifact consistency check
uv run pytest tests/e2e/test_tier4_scenarios.py -v
```

