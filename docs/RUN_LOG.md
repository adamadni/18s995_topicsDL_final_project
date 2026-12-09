# Full-Tier Run Log (`neon/full-tier`)

## 1. Pod & Environment Summary

| Field | Value |
|---|---|
| **Pod ID / Name** | `xijoym4cfmfjdo` (`sdpa-full-tier-4090`) |
| **Hardware** | `1× NVIDIA GeForce RTX 4090` (`24 GB` VRAM), `16` vCPUs (`AMD EPYC 75F3`), `62 GB` RAM |
| **Storage / Cloud / DC** | `30 GB` container + `50 GB` volume (`/workspace`), Secure Cloud, `US-NC-1` |
| **Container Image** | `runpod/pytorch:3.0.0-cu1320-torch2150-ubuntu2404` |
| **Billing Rate** | `$0.89/hr` compute (`$0.901/hr` incl. disk) |
| **Created (UTC)** | `2026-12-08T22:46:46Z` |
| **Terminated (UTC)** | `2026-12-09T06:44:19Z` (`runpodctl pod delete xijoym4cfmfjdo`; `runpodctl pod list` verified `[]`) |
| **Balance (Start → Final)** | `$19.96` → **`$12.8220`** (`$7.14` total spend; `currentSpendPerHr = 0`) |
| **Git Branch / Base Commit** | `neon/full-tier` / `4a279d8f51e87db5ca8a8e413f793ee95281efbf` |
| **Code Integrity** | Zero edits to `src/`, `experiments/`, `tests/`, `results/phase0/`, `results/pilot/`, `figures/pilot/` |

---

## 2. Commit History on `neon/full-tier`

| Commit | Description | Key Artifacts |
|---|---|---|
| `4a279d8` | Base commit (pilot results & figures, Phase 0 gates) | `results/phase0/gates.json`, `results/pilot/`, `figures/pilot/` |
| `3254e82` | Full-tier `E2a` results for Pythia-160M | `results/full/e2a/e2a_pythia-160m_natural.json`, `_heads.csv` |
| `7d26296` | Full-tier `E2a` results for Marin + summary | `results/full/e2a/e2a_marin-delphi-157m_natural.json`, `_heads.csv`, `summary_natural.json` |
| `1735af9` | Pilot-tier `E4` add-on results for Marin Delphi-157M | `results/pilot_addons/e4/e4_marin-delphi-157m.json`, `_table.csv`, `summary.json` |
| `4cbe14b` | Presentation slide figures (Slides 1, 3–6) | `figures/slides/slide1_...`, `slide3_...`, `slide4_...`, `slide5_...`, `slide6_...` |
| `d19e075` | Pilot-tier simulation slide figure (Slide 2 initial) | `figures/slides/slide2_simulation_dynamics.png` |
| `a44cc31` | Full-tier `E1` theory & simulation results | `results/full/e1/e1_results.json`, `e1_curves.csv` |
| `2812327` | Updated Slide 2 regenerated from full-tier `E1` | `figures/slides/slide2_simulation_dynamics.png` |

---

## 3. Execution & Timing Log

| Step | Command / Scope | Start (UTC) | End (UTC) | Duration | Exit / Status |
|---|---|---|---|---|---|
| **Pod Unit Tests** | `pytest tests/unit` (`9` data/stats + `7` smoke pipeline + `162` remaining) | — | — | `16.5s` + `329.4s` + `284.7s` | `169/169` PASS |
| **Step 1: `E2a` Full (Pythia-160M)** | `run_e2a.py --tier full --device cuda --batch-size 8 --models EleutherAI/pythia-160m marin-community/delphi-2e19-157Mparams-25.8Btokens --output-dir results/full/e2a --gates-path results/phase0/gates.json --resume` (`OMP=8`) | `2026-12-08T23:10:00Z` | `2026-12-09T03:43:24Z` | `4h 33m 24s` | `EXIT_CODE=0` |
| **Step 1: `E2a` Full (Marin-157M)** | Same command (model 2 of 2) | `2026-12-09T03:43:24Z` | `2026-12-09T04:42:07Z` | `58m 43s` | `EXIT_CODE=0` (`5h 32m 09s` total) |
| **Marin Pilot `E4` Add-on** | `run_e4.py --tier pilot --device cuda --batch-size 8 --models marin-community/delphi-2e19-157Mparams-25.8Btokens --output-dir results/pilot_addons/e4 --gates-path results/phase0/gates.json --resume` (`OMP=16`) | `2026-12-09T04:44:41Z` | `2026-12-09T04:50:50Z` | `6m 09s` | `EXIT_CODE=0` |
| **Full `E1` (Theory & Sim)** | `run_e1.py --tier full --output-dir results/full/e1 --gates-path results/phase0/gates.json --resume` (`OMP=16`, pure CPU) | `2026-12-09T04:53:20Z` | `2026-12-09T06:41:38Z` | `1h 48m 18s` | `EXIT_CODE=0` |
| **Slide Figures (`figures/slides/`)** | Local VM (`make_slide_figures.py`, `200 dpi`, `16:9`, `>=18pt`) | — | — | `<10s` | `6/6` PNGs verified & pushed |

---

## 4. What Was Skipped & Why

- **Full-tier `E2b` (Pythia-160M & Marin-157M) and Full-tier `E4` (Pythia-160M & Marin-157M):** Skipped (along with their 2-document timing tests) per user wrap-up directive. Profiling on the pod showed that `src/sdpa_dynamics/metrics.py::compute_head_streaming_stats` moves attention tensors off GPU to CPU and iterates row-by-row (`0%` GPU utilization during aggregation; `12.37s/layer` at `B=8, T=2048` even with `compute_c_curve=False`), making full-tier multi-`c` sweeps CPU-bound for tens of hours while `src/` remained frozen. Pilot-tier `E2b` (Pythia-160M & Marin-157M) and pilot-tier `E4` (Pythia-160M + newly added Marin-157M) cover these analyses.
- **Omitted by Frozen Scope:** `HuggingFaceTB/SmolLM2-135M`, `allenai/OLMo-2-0425-1B`, `openai-community/gpt2`, `Pythia-70M/410M/seed1/seed2`, `E3` training-checkpoint sweeps, `--domain code`, `--route-only`, and Phase 0 re-run (existing passing `results/phase0/gates.json` used).

---

## 5. Key Results Summary (Full Tier vs. Pilot)

### 5.1 `E2a` (`H1a` Static Temperature Scaling — Full Tier `n = 128, T = 2048` vs. Pilot `n = 32, T = 512`)

- **Retained bins (Full):** `12 / 12` (`indices [0..11]`, rows `[16, 2048)`, `geom_mean` `19.3642 – 1695.5806`); finite-size references: fixed-gap `γ = 0.799841`, Gaussian `γ = 0.225043` (`SD = 0.013711`, `SE = 0.003066`, `512 × 20`).
- **Retained bins (Pilot):** `5 / 12` (`indices [7..11]`, rows `[121, 512)`, `geom_mean` `140.0237 – 445.9318`); finite-size references: fixed-gap `γ = 0.872991`, Gaussian `γ = 0.226995` (`SD = 0.077682`, `SE = 0.017370`).

| Model & Condition | Full Tier Median `γ` (95% CI, `n=128`) | Pilot Median `γ` (95% CI, `n=32`) | `H1a` Decision |
|---|---|---|---|
| **Pythia-160M `TEXT` (main)** | `-0.245883` (`[-0.289806, -0.217076]`, `3.73%` cens.) | `-0.220672` (`[-0.342852, -0.123002]`, `4.48%` cens.) | Falsified (`supported=False`) |
| **Pythia-160M `BOS`** | `-0.248401` (`[-0.288888, -0.218548]`, `3.73%` cens.) | `-0.172797` (`[-0.275248, -0.070067]`, `5.26%` cens.) | Falsified (no reversal) |
| **Pythia-160M `A1` left-trunc (`TEXT`)** | `-0.200171` (`137` uncens. heads; `T=[256..2048]`; refs `0.890 / 0.266`) | `undefined` (`<3` lengths) | Consistent (`< 0`) |
| **Pythia-160M `A3` random (`TEXT`)** | `-0.462235` (`[-0.510217, -0.412763]`, `n=64`) | `-0.498760` (`[-0.842659, -0.215692]`, `n=16`) | Falsified |
| **Marin-157M `BOS` (main)** | `-0.475825` (`[-0.515895, -0.440543]`, `0.00%` cens.) | `-0.525044` (`[-0.617815, -0.347313]`, `0.00%` cens.) | Falsified (`supported=False`) |
| **Marin-157M `TEXT`** | `-0.416239` (`[-0.459387, -0.371710]`, `0.00%` cens.) | `-0.267963` (`[-0.363867, -0.176458]`, `0.00%` cens.) | Falsified (no reversal) |
| **Marin-157M `A1` left-trunc (`BOS`)** | `-0.368852` (`24` uncens. heads; `T=[256..2048]`; refs `0.890 / 0.266`) | `undefined` (`<3` lengths) | Consistent (`< 0`) |
| **Marin-157M `A3` random (`BOS`)** | `-0.553675` (`[-0.586147, -0.508471]`, `n=64`) | `-0.747944` (`[-0.978892, -0.546746]`, `n=16`) | Falsified |

- **Controls run:** Under main condition (`TEXT` for Pythia, `BOS` for Marin): `A1_left_truncation`, `A4_no_self`, `A5_total_entropy`, `A3_random_tokens`, `repeated_token_degenerate`. Alternate condition ran main pass only (`controls={}`). `--domain code` was not run.

### 5.2 `E4` Sink Ablations (Pilot Tier, `n = 32, T = 512`)

| Model & Condition | `H3` Slope (95% CI, `n=32`) | `H3` Decision | `D4` Excess at `c=1` (95% CI, `n=32`) | `D4` Decision |
|---|---|---|---|---|
| **Pythia-160M `TEXT` (main)** | `-0.138368` (`[-2.278540, 1.914734]`) | Falsified | `0.469045` (`[0.025182, 0.994181]`) | Supported |
| **Pythia-160M `BOS`** | `3.805943` (`[1.143776, 6.678542]`) | Falsified | `0.077071` (`[-0.084584, 0.375441]`) | Inconclusive |
| **Marin-157M `BOS` (main)** | `-3.332964` (`[-5.276214, -1.262844]`) | Falsified (`B1-B2>0` all `c`: `True`) | `0.919943` (`[0.770634, 1.080436]`) | Supported |
| **Marin-157M `TEXT`** | `7.973025` (`[2.385397, 14.769049]`) | Falsified (`B1-B2>0` fails at `c=4`) | `0.141832` (`[0.005413, 0.287335]`) | Supported |

- **Controls run:** `B1` and `B2` across `c ∈ {0.5, 1.0, 2.0, 4.0}` under both `TEXT` and `BOS` for both models; `B3–B5` run under `TEXT` on Pythia-160M only (`Marin` not in `B3_B5_MODELS`).

### 5.3 `E1` Theory & Discrete-Sphere Simulation (Full Tier, `n_seeds = 5, 864 curve rows, 27 gamma fits`)

- **Fixed-gap scalar root-find validation (`i ∈ {20, 100, 1500}`, `gap = 3.0`):** All 3 within `3%` `ln c` tolerance (`abs_ln_c_error = 2.51e-5, 1.34e-3, 2.50e-3`).
- **Finite-size `γ` references (`512 × 20`):**
  - `n = 64`: fixed-gap `0.689669`, Gaussian `0.176043 ± 0.044520` (`SE = 0.009955`)
  - `n = 256`: fixed-gap `0.744044`, Gaussian `0.193270 ± 0.026975` (`SE = 0.006032`)
  - `n = 1024`: fixed-gap `0.782552`, Gaussian `0.216738 ± 0.017637` (`SE = 0.003944`)
- **Sink-value mechanism (`n = 1024, d = 64, key_bias = 8.0, β = 2.0`, `sink_mass = 0.850`):**
  - Attracting sink (`value = position`): `eRank = 1.038`, `cos_to_pos0 = 1.0000`
  - No-op sink (`value = zero`): `eRank = 63.236`, `cos_to_pos0 = 0.0089`

---

## 6. Presentation Figures (`figures/slides/`)

All 6 figures rendered locally at `200 dpi`, `16:9` (`13.6 × 7.65 in`), `>= 18 pt` plot fonts, with tier and `n` in a bottom caption:
- `figures/slides/slide1_finite_size_theory.png`
- `figures/slides/slide2_simulation_dynamics.png` *(updated to full-tier `E1`)*
- `figures/slides/slide3_h1a_full_tier.png`
- `figures/slides/slide4_h1b_h1c_pythia.png`
- `figures/slides/slide5_route_split_bars.png`
- `figures/slides/slide6_sink_d4_and_b1_b2.png`
