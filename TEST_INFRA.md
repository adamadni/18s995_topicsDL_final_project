# E2E Test Infrastructure & Methodology (`TEST_INFRA.md`)

This document is the authoritative reference for the opaque-box End-to-End (E2E) testing track of the **MIT 18.S995 Topics in Deep Learning** research project: *Mathematical Theory vs. Empirical Dynamics of Attention Sinks, Token Clustering, and SDPA Temperature*.

---

## 1. Test Philosophy

1. **Strict Opaque-Box Verification**
   - Every E2E test interacts exclusively with the public contracts documented in `PROJECT.md`:
     - Python library APIs under `sdpa_dynamics.{metrics,theory_sim,models,optimizers,train,probe_hf}`
     - Experiment CLI entry points under `experiments/run_{theory_sim,open_weights,controlled_train}.py`
     - Committed research deliverables under `results/`, `figures/`, `docs/`, and `README.md`
   - Tests **never** import or inspect private `_`-prefixed helpers, never monkey-patch internal module state, and never rely on undocumented internal attribute names.

2. **Requirement-Driven Traceability**
   - Every test maps directly to one or more features (**F1–F15**) in `PROJECT.md` and the core research goals in `ORIGINAL_REQUEST.md`: causal self-attention sinks (first-token and general/secondary sinks), NOP vs. Broadcast sink disambiguation, SDPA inverse temperature $\beta$, token vs. residual-stream clustering, optimizer dependence (AdamW, SGD, Muon, AdamH), open-weight model analysis (Marin, OLMo / OLMo-2, Pythia, SmolLM2, GPT-2), and rigorous reporting of both positive and negative results.

3. **Independent of Internals**
   - Authored in parallel with Milestones M1–M5 directly from `PROJECT.md` Interface Contracts §§1–5. Tests verify *what* the software and research deliverables must satisfy mathematically, programmatically, and scientifically rather than *how* any module is implemented internally.

4. **Anti-Cheating & Genuine Numerical Verification**
   - Zero tautological assertions (`assert True`, `assert x is not None` without substantive contract checks), zero unconditional `pytest.skip`, and zero silent exception swallowing.
   - Analytical invariants are verified against closed-form expectations (causal lower-triangularity, probability simplex sums, exact causal-uniform entropy and IPR, orthonormal vs. rank-1 `erank`, $10^4\times$ BOS outlier decoupling, diagonal spectral alignment, AdamH 2D hidden Frobenius-norm invariance, and causal token-0 anchoring vs. bidirectional drift).
   - JSON outputs are parsed strictly (`parse_constant` rejecting non-standard `NaN`/`Infinity` tokens) and recursively checked for finite Python floats and non-constant numerical spread.
   - Rendered figures are verified at the binary level: PNG magic signature (`\x89PNG\r\n\x1a\n`), 13-byte `IHDR` chunk with dimensions $\ge 100 \times 100$, `IEND` trailer, and file size $> 1\text{ KB}$; PDF `%PDF-` header, `%%EOF` trailer, and file size $> 1\text{ KB}$.
   - Cross-artifact consistency checks enforce that every concrete `results/...` or `figures/...` path cited in `docs/experimental_report.md` or `README.md` actually exists on disk.
   - Tier 3 CLI `--quick` subprocess tests run strictly in isolated `pytest` `tmp_path` directories with before/after tree snapshots guaranteeing zero mutation of repository `results/` and `figures/`.

---

## 2. Feature Inventory Traceability Matrix (F1–F15)

Every feature in `PROJECT.md` (15/15, zero unassigned) is covered by the E2E suite:

| # | Feature (from `PROJECT.md`) | Milestone | E2E Tier(s) | Test File(s) | Verification Summary |
|---|---|---|---|---|---|
| **F1** | Reproducible Python/uv environment (`pyproject.toml`, `.venv`, CPU PyTorch, `transformers>=4.51.0`, `scipy`, `matplotlib`, `pytest`) | M1 | Tier 1, Tier 3 | `test_tier1_features.py`, `test_tier3_cross_feature.py` | Core package imports, CPU PyTorch thread pinning (`torch.set_num_threads(2)`), CLI execution environment |
| **F2** | Decoupled attention-sink & general-sink metrics (`compute_attention_metrics`) | M1 | Tier 1, Tier 2 | `test_tier1_features.py`, `test_tier2_boundaries.py` | `sink1_mean`, `sink1_frac_heads`, Herfindahl/top-$k$, secondary non-BOS sinks, `sink_threshold` sensitivity, causal-uniform vs. delta-peaked identities |
| **F3** | NOP vs. Broadcast sink disambiguator (`compute_value_transport_metrics`) | M1 | Tier 1, Tier 2 | `test_tier1_features.py`, `test_tier2_boundaries.py` | $\rho_V$ ratio, `sink_update_ratio`, `frac_nop_heads` vs. `frac_broadcast_heads`, custom `sink_idx`, pure $v_0=0$ and all-zero value stability |
| **F4** | Effective inverse temperature (pilot-only legacy $\beta_{\text{eff}}$; v2 uses `logit_spread` / `logit_gap`) & attention entropy | M1 | Tier 1, Tier 2, Tier 3 | `test_tier1_features.py`, `test_tier2_boundaries.py`, `test_tier3_cross_feature.py` | Entropy $H \in [0, \ln T]$, IPR $Y_q \in [1/T, 1]$, legacy pilot `beta_eff_std` linear logit scaling (superseded by `logit_spread`/`logit_gap` in v2), extreme logit stability, `beta_scale` ordering |
| **F5** | Decoupled residual-clustering & outlier metrics (`compute_residual_geometry`, `compute_value_spectral_alignment`) | M1 | Tier 1, Tier 2 | `test_tier1_features.py`, `test_tier2_boundaries.py` | Orthonormal vs. rank-1 `erank`, $10^4\times$ BOS outlier decoupling, custom `bos_idx`, diagonal/zero/rotation $W_O W_V$ spectral alignment |
| **F6** | Causal & bidirectional SDPA dynamical-system simulator (`SimConfig`, `run_sdpa_dynamics`) | M1 | Tier 1, Tier 2, Tier 3 | `test_tier1_features.py`, `test_tier2_boundaries.py`, `test_tier3_cross_feature.py` | All `value_mode` & `norm_mode` variants, determinism, causal token-0 anchoring vs. bidirectional drift, NOP $v_0=0$ bifurcation, $\beta$ sharpness & key-clustering entropy recovery |
| **F7** | Configurable tiny causal Transformer & optimizers (`TinyTransformerConfig`, `build_optimizer`: AdamW, SGD, Muon, AdamH) | M1 | Tier 1, Tier 2, Tier 3 | `test_tier1_features.py`, `test_tier2_boundaries.py`, `test_tier3_cross_feature.py` | `pre_ln`/`pre_rmsnorm`/`post_rmsnorm`, QK-Norm & RoPE toggles, `beta_scale`, diagnostic shapes, all 4 optimizers update weights cleanly, AdamH 2D hidden Frobenius-norm preservation |
| **F8** | Memory-safe HuggingFace open-weight probing harness (`probe_hf_model`) | M1 | Tier 1, Tier 3 | `test_tier1_features.py`, `test_tier3_cross_feature.py` | Signature & defaults contract, offline local tiny GPT-2 probe (`beta_multiplier`, `ablate_bos`), finite JSON-serializable output |
| **F9** | Suite 1: Theory simulator & $\beta$ phase-transition experiments (`experiments/run_theory_sim.py`) | M2 | Tier 1, Tier 3, Tier 4 | `test_tier1_features.py`, `test_tier3_cross_feature.py`, `test_tier4_scenarios.py` | `--help` contract, isolated `--quick` CLI run in `tmp_path`, committed `results/theory_sim/summary.json` & `figures/theory_sim/` verification |
| **F10** | Suite 2: Open-weight empirical probes (`experiments/run_open_weights.py`) | M3 | Tier 1, Tier 3, Tier 4 | `test_tier1_features.py`, `test_tier3_cross_feature.py`, `test_tier4_scenarios.py` | `--help` contract, isolated `--quick` CLI run in `tmp_path`, committed `results/open_weights/summary.json` ($\ge 3$ model families) & `figures/open_weights/` verification |
| **F11** | Suite 3: Controlled from-scratch optimizer & $\beta$/QK-Norm ablations (`experiments/run_controlled_train.py`) | M4 | Tier 1, Tier 3, Tier 4 | `test_tier1_features.py`, `test_tier3_cross_feature.py`, `test_tier4_scenarios.py` | `--help` contract, isolated `--quick` CLI run in `tmp_path`, committed `results/controlled_train/summary.json` ($\ge 3$ optimizers) & `figures/controlled_train/` verification |
| **F12** | Deep verified literature review & mathematical explanation (`docs/literature_review.md`) | M5 | Tier 4 | `test_tier4_scenarios.py` | Substantive length ($\ge 1500$ words), full concept coverage from `ORIGINAL_REQUEST.md`, academic citations, references section, zero placeholders |
| **F13** | Limitations analysis & concrete research directions (`docs/research_directions.md`) | M5 | Tier 4 | `test_tier4_scenarios.py` | Substantive length ($\ge 600$ words), theory-vs-empirical gaps, $\ge 3$ concrete falsifiable research directions, zero placeholders |
| **F14** | Complete experimental report & publication figures (`docs/experimental_report.md`, `README.md`, `figures/`) | M5 | Tier 4 | `test_tier4_scenarios.py` | All 3 suites synthesized, positive & negative findings, valid PNG/PDF figures ($\ge 6$ total), cross-artifact path existence, reproduction commands, zero placeholders |
| **F15** | Opaque-box E2E test suite & adversarial hardening (`TEST_INFRA.md`, `TEST_READY.md`, Tiers 1–4 + Tier 5) | E2E / Final | Tiers 1–5 | `tests/e2e/test_tier*.py` | 100% pass rate in Final Phase 1; Tier 5 adversarial hardening & whole-project Forensic Audit in Final Phase 2 |

---

## 3. Test Architecture & Resource Budget

### Directory Layout
```text
tests/e2e/
├── conftest.py                  # Pytest markers, CPU runtime guard, JSON/PNG/PDF validators, CLI & model adapters
├── test_tier1_features.py       # Tier 1: Isolated happy-path contract verification (F1–F11)
├── test_tier2_boundaries.py     # Tier 2: Degenerate/extreme inputs, outlier decoupling, invalid args (F2–F7)
├── test_tier3_cross_feature.py  # Tier 3: Cross-module pipelines & isolated CLI --quick runs (F1, F6–F11)
├── test_tier4_scenarios.py      # Tier 4: Pure-stdlib verification of final deliverables (F9–F14)
└── test_tier5_adversarial.py    # (Reserved for Final Phase 2: adversarial stress & regression hardening)
```

### Execution Commands
- **Full E2E suite**: `uv run pytest tests/e2e/ -v`
- **Core library & CLI only (pre-M5)**: `uv run pytest tests/e2e/ -m "tier1 or tier2 or tier3" -v`
- **Deliverables only (post-M5)**: `uv run pytest tests/e2e/test_tier4_scenarios.py -v`
- **Collection dry-run**: `uv run pytest tests/e2e/ --collect-only -q`

### Hardware & Resource Budget
Aligned with the Step 0 verified VM limits (2 Intel Xeon vCPUs, 7.8 GiB RAM, no GPU):
- **Thread pinning**: `configure_cpu_runtime` in `tests/e2e/conftest.py` sets `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`, `TOKENIZERS_PARALLELISM=false`, `MPLBACKEND=Agg`, and calls `torch.set_num_threads(2)` when `torch` is available.
- **Peak RSS ceiling**: $\le 2.0\text{ GiB}$ across the entire E2E suite (well below the 5.5 GiB VM ceiling). Subprocess CLI tests execute sequentially so the OS reclaims memory between suites.
- **Wall-clock targets**:
  - Tier 1 (`test_tier1_features.py`): `< 15s`
  - Tier 2 (`test_tier2_boundaries.py`): `< 15s`
  - Tier 3 (`test_tier3_cross_feature.py`): `< 120s` (in-process pipelines `< 10s`; `--quick` CLI runs sequential)
  - Tier 4 (`test_tier4_scenarios.py`): `< 5s` (pure Python stdlib + `pytest`, zero model loading)

---

## 4. Tier 4 Real-World Research Deliverables Specification

`tests/e2e/test_tier4_scenarios.py` uses **only Python stdlib + `pytest`** (zero `torch` or `sdpa_dynamics` imports) and verifies all committed project artifacts:

1. **Suite Results Integrity (`results/{theory_sim,open_weights,controlled_train}/`)**:
   - `summary.json` exists (`> 100` bytes), parses strictly with non-standard `NaN`/`Infinity` rejection, and contains a valid `metadata` dict (timestamp/date provenance, config/seed/env provenance, and finite positive wall-clock runtime).
   - Every `*.json` file in each suite directory has zero `NaN`/`Inf` floats or string equivalents.
   - Non-trivial numerical content: $\ge 20$ finite non-boolean numeric measurements per suite, $\ge 5$ distinct rounded values, `max > min`, and multi-experiment structure.
   - Domain coverage: Suite 1 (`beta`/temperature, `causal`, $\ge 2$ dynamical metrics); Suite 2 ($\ge 3$ model families among Pythia, Marin/Delphi, OLMo, SmolLM2, GPT-2); Suite 3 ($\ge 3$ optimizers among AdamW, SGD, Muon, AdamH plus training/ablation metrics).
2. **Publication Figures Integrity (`figures/{theory_sim,open_weights,controlled_train}/`)**:
   - Every suite directory exists and contains $\ge 1$ valid `.png` or `.pdf` figure; total valid figures across all suites $\ge 6$; zero 0-byte files under `figures/`.
   - Binary validation: PNG signature + 13-byte `IHDR` chunk + dimensions $\ge 100 \times 100$ + `IEND` trailer + size $> 1\text{ KB}$; PDF `%PDF-` header + `%%EOF` trailer + size $> 1\text{ KB}$.
3. **Documentation Completeness (`docs/` & `README.md`)**:
   - `docs/literature_review.md`: $\ge 1500$ words, covers attention sinks, causal self-attention, SDPA temperature/$\beta$, token clustering/particle dynamics, residual clustering, optimizers ($\ge 2$ of AdamW/Muon/AdamH/SGD), open-weight models (Marin & OLMo), $\ge 10$ academic year/arXiv citations, and a references section.
   - `docs/research_directions.md`: $\ge 600$ words, discusses theory-vs-empirical limitations, and presents $\ge 3$ concrete falsifiable research directions.
   - `docs/experimental_report.md`: $\ge 1000$ words, covers all 3 experimental suites, explicitly synthesizes both positive and negative/falsified findings, and cites concrete `results/.../*.json` and `figures/.../*.(png|pdf)` files.
   - `README.md`: $\ge 300$ words, documents key findings and reproduction commands (`uv run`, all 3 CLI scripts, `pytest`).
4. **Cross-Artifact Consistency & Hygiene**:
   - Every concrete `results/...`, `figures/...`, `docs/...`, `experiments/...`, and `src/...` file path cited in `docs/experimental_report.md` and `README.md` exists on disk (ignoring glob/template patterns).
   - Zero forbidden placeholder tokens (`TODO`, `TBD`, `FIXME`, `Lorem ipsum`, `[insert ...]`, `coming soon`) in any doc file or `results/**/*.json`.

---

## 5. Coverage Thresholds & Gate Criteria

- **E2E Readiness Gate (`TEST_READY.md`)**:
  - `TEST_INFRA.md` covers 100% of F1–F15.
  - `tests/e2e/conftest.py` and `test_tier{1,2,3,4}_*.py` compile cleanly and collect with zero syntax errors.
- **Milestone Gates (M1–M4)**:
  - Post-M1: Tier 1 & Tier 2 pass 100% (`0 failed, 0 errors`).
  - Post-M2 / M3 / M4: Corresponding Tier 3 `--quick` CLI tests and Suite-specific Tier 4 JSON/figure tests pass 100%.
- **Final Phase 1 Gate (Project Completion)**:
  - `uv run pytest tests/e2e/ -v` passes 100% (`0 failed, 0 errors, 0 unexpected skips`).
  - Zero `NaN`/`Inf` values in any `results/**/*.json`.
  - 100% of cited artifact paths exist on disk; zero placeholder tokens remain.
- **Final Phase 2 Gate (Adversarial Hardening & Forensic Audit)**:
  - `tests/e2e/test_tier5_adversarial.py` added and passing 100%.
  - Whole-project Forensic Audit confirms genuine experimental data and numerical agreement between `docs/experimental_report.md` and `results/**/*.json`.
