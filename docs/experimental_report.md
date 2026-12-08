# Experimental Report: Mathematical Theory vs. Empirical Dynamics of Causal Self-Attention

## 1. Executive Summary

This report synthesizes our three-tier experimental investigation into the connection—and disconnections—between the mathematical theory of causal self-attention dynamics on $\mathbb{S}^{d-1}$ and empirical phenomena in trained autoregressive Transformers. All numerical results are grounded directly in deterministic JSON summaries produced by our three experiment CLIs:

1. **Suite 1 (`theory_sim`, `experiments/run_theory_sim.py`)**: Exact `float64` 5-seed dynamical-system simulations (seeds `[42, 43, 44, 45, 46]`, wall-clock `141.47 s`, `0` NaN/Inf, **10/10** simulator regression tests passed; `results/theory_sim/summary.json`).
2. **Suite 2 (`open_weights`, `experiments/run_open_weights.py`)**: Empirical probing of **14 real HuggingFace checkpoints across 6 model families** (Pythia-70M, Marin Delphi-157M, OLMo-1B, OLMo-2-0425-1B, SmolLM2-135M, GPT-2) plus causal inference-time $\beta$-scaling and BOS-ablation interventions (seed `42`, 5 diverse prompts, wall-clock `1025.03 s`; `results/open_weights/summary.json`).
3. **Suite 3 (`controlled_train`, `experiments/run_controlled_train.py`)**: Controlled from-scratch training of **13 causal Transformers** ($L=6, d=128, H=4$, ~1.25M params, 320 steps on byte-level WikiText-2, seed `42`, wall-clock `476.56 s`; `results/controlled_train/summary.json`) sweeping optimizers (AdamW, SGD+momentum, Muon, AdamH), weight decay, explicit SDPA temperature $\beta$, QK-Norm, OLMo-2-style Post-RMSNorm, and BOS token presence.

### Headline Synthesis: Positive Confirmations vs. Clean Negative Results

| Scientific Question | Verdict | Quantitative Evidence |
|---|---|---|
| Do causal particle ODEs exhibit exact token-1 anchoring, $\pm\xi_{\max}$ two-clustering, REM $\beta$ phase transitions, and key-clustering entropy rise? | **Positive Confirmation** | Suite 1 passes **10/10** simulator regression tests: causal `token0_drift = 0.0` (vs. `1.2249` bidir), `symmetric_pos` $\pm\xi_{\max}$ alignment `0.9860`, $\beta$ transition (`erank_nb`: `1.005 → 14.86`, `H`: `2.549 → 6.39e-5`), key clustering raises entropy `1.243 → 2.549`. |
| Does SDPA inverse temperature $\beta$ universally govern attention entropy and localization in trained Transformers? | **Positive Confirmation** | Suite 2D inference sweep (`β_mult`: `0.25× → 4×`) monotonically collapses entropy across Pythia, Marin, and SmolLM2; Suite 3B training sweep yields exact Spearman $\rho = -1.0000$ ($p = 1.40 \times 10^{-24}$); across all 13 Suite 3 runs, $\rho = -0.9780$ ($p = 7.76 \times 10^{-9}$). |
| Are empirical mid-depth raw effective-rank drops ("compression valleys") driven by a BOS massive-norm artifact? | **Positive Confirmation** | Suite 1D scaling $\|h_0\|$ by $10^4\times$ collapses `erank_all` (`14.96 → 1.02`) with `0.0` error in `erank_non_bos`; in Suite 2C, Pearson $r(\text{BOS norm ratio}, \text{eRank gap}) = +0.749$ to $+0.998$ across all 6 families (SmolLM2 L11 `erank_all = 7.14` vs. `erank_non_bos = 66.06` mean). |
| Do empirical BOS attention sinks cause non-BOS residual-stream clustering (naive attraction-sink theory)? | **Negative Result (Falsified)** | Real BOS sinks are overwhelmingly **NOP sinks** (`44.2%–72.2%` NOP heads, $\rho_V \approx 0.25–0.31$). Layerwise $r(\text{Sink}_1, \overline{\cos}_{\text{nb}})$ is weak/negative in **5/6** open-weight families; in Suite 3B, $\rho(\text{Sink}_1, \overline{\cos}_{\text{nb}}) = -0.8929$ ($p = 0.0068$). |
| Does $\beta_{\mathrm{eff}}$ control non-BOS residual effective rank in trained Transformers? | **Negative Result (Falsified)** | Completely decoupled: Suite 3B $\beta$-sweep $\rho(\beta_{\mathrm{eff}}, \mathrm{eRank}_{\text{nb}}) = 0.0000$ ($p = 1.0000$); across all 13 Suite 3 runs, $\rho = +0.0604$ ($p = 0.8445$). |
| Does bounding $\beta_{\mathrm{eff}}$ via QK-Norm + AdamH suffice to eliminate BOS NOP sinks? | **Negative Result (Falsified)** | **Marin Delphi-157M** (Pre-RMSNorm + QK-Norm + AdamH) bounds `beta_eff_std = 2.21–2.23` yet forms **stronger** BOS NOP sinks (`0.2929`, `44.2%` NOP heads) than Pythia-70M (`0.2703`, `30.8%`). **OLMo-2-1B** (Post-RMSNorm + QK-Norm) suppresses BOS NOP sinks (`0.0843`, `0.55%`) but shifts mass to secondary non-BOS sinks (`0.4284`). |
| Does Muon cause faster attention logit explosion than AdamW at small/medium horizon? | **Negative Result (Nuanced)** | Despite `3.57×` Frobenius growth on $W_Q$, Muon's Newton–Schulz orthogonalization produces **lower** QK spectral product (`0.64×` AdamW) and **lower** `beta_eff_max_logit` (`0.62×`), while **doubling** `erank_non_bos` (`38.03` vs. `18.95`) and achieving the best loss (`1.9055`). |

---

## 2. Suite 1 (`theory_sim`): Exact Dynamical-System Verification

All Suite 1 experiments ran in `float64` across 5 seeds (`[42, 43, 44, 45, 46]`, `torch_num_threads=2`). Because Suite 1 is a deterministic multi-seed ODE benchmark, JSON artifacts store 5-seed means and standard deviations (no $p$-values). Primary summaries live in `results/theory_sim/summary.json`, backed by `results/theory_sim/exp1a.json`, `results/theory_sim/exp1b.json`, `results/theory_sim/exp1c.json`, and `results/theory_sim/exp1d.json`.

### 2.1 Exp 1A — Causal vs. Bidirectional Anchoring & Rényi Parking Metastability

With $n=32$ tokens, $d=16$, $V = Q^\top K = I_d$, `steps=120`, `dt=0.25` ($T=30.0$), causal masking produces exact token-0 anchoring (`causal_token0_drift_max = 0.0`) across all $\beta \in \{0.5, 1.0, 2.0, 4.0, 8.0\}$, whereas bidirectional attention at $\beta=2.0$ drifts substantially (`token0_drift = 1.22487 ± 0.168`). Increasing $\beta$ monotonically slows the time $t_{0.5}$ required to reach pairwise cosine $0.5$, reproducing Rényi-parking / Otto–Reznikoff metastable plateaus:

| Condition (`results/theory_sim/exp1a.json`) | `cosine_non_bos_mean` | `cosine_to_bos_mean` | `erank_non_bos` | `attn_entropy_mean` | `attn_ipr_mean` | `sink1_mean` | `token0_drift` | $t_{0.5}$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `causal_beta0.5` | `1.0000 ± 4.66e-11` | `1.0000 ± 1.02e-10` | `1.0001 ± 3.01e-05` | `2.54869 ± 0` | `0.12683 ± 0` | `0.12683` | `0.0` | `2.0` |
| `causal_beta1.0` | `1.0000 ± 1.96e-10` | `1.0000 ± 4.34e-10` | `1.00014 ± 7.01e-05` | `2.54869 ± 0` | `0.12683 ± 2.48e-17` | `0.12683` | `0.0` | `2.25` |
| `causal_beta2.0` | `1.0000 ± 6.41e-08` | `1.0000 ± 1.60e-07` | `1.00093 ± 0.00130` | `2.54869 ± 1.76e-14` | `0.12683 ± 1.41e-15` | `0.12683` | `0.0` | `2.75` |
| `bidir_beta2.0` | `1.0000 ± 0` | `1.0000 ± 0` | `1.0000 ± 2.51e-11` | `3.46574 ± 6.59e-16` | `0.03125 ± 1.55e-18` | `0.03125` | `1.22487 ± 0.168` | — |
| `causal_beta4.0` | `0.94479 ± 0.0969` | `0.74756 ± 0.495` | `1.29829 ± 0.330` | `2.47541 ± 0.123` | `0.14226 ± 0.0233` | `0.11421` | `0.0` | `6.5` |
| `causal_beta8.0` | `0.12265 ± 0.0627` | `0.03014 ± 0.115` | `10.0476 ± 0.686` | `0.85250 ± 0.134` | `0.56215 ± 0.0423` | `0.05462` | `0.0` | `>30.0` |

![Exp 1A: Causal vs. Bidirectional Anchoring and Rényi Parking Metastability](../figures/theory_sim/exp1a_causal_vs_bidir.png)

### 2.2 Exp 1B — Value Matrix Spectrum & Two-Clustering ($\pm\xi_{\max}$)

Sweeping 5 value-matrix families at $\beta = 2.0$ (`results/theory_sim/exp1b.json`) confirms Karagodin Conjecture 1 and Nguyen et al. (`arXiv:2611.18088`): `symmetric_pos` ($\lambda_{\max} = 1.0$) drives antipodal two-clustering along $\pm\xi_{\max}$ (`non_bos_eigenvector_alignment = 0.98596 ± 0.0259`, `abs_cosine_non_bos_mean = 0.99959`, signed `cosine_non_bos_mean = 0.88812` with `76.8% / 23.2%` split across $+\xi_{\max}$ and $-\xi_{\max}$), while `symmetric_neg` ($\lambda_{\max} = -0.0300$) repels particles (`cosine_non_bos_mean = -0.02331`, `erank_non_bos = 9.9649`).

![Exp 1B: Value Matrix Spectrum and Two-Clustering](../figures/theory_sim/exp1b_value_spectrum.png)

### 2.3 Exp 1C — $\beta$ Phase Transition Across Normalization Modes

Sweeping $\beta \in [0.1, 32.0]$ across `sphere`, `pre_ln`, `post_ln`, and `none` (`results/theory_sim/exp1c.json`) cleanly separates the low-$\beta$ **diffuse rank-collapse** regime from the high-$\beta$ **localized entropy-collapse** regime (Giorlandino & Goldt, `arXiv:2505.24333`):
- Under `sphere`, at $\beta = 0.1$: `cosine_non_bos_mean = 1.0000`, `erank_non_bos = 1.0054`, `attn_entropy_mean = 2.5487` (exact causal uniform reference), `attn_ipr_mean = 0.1268`. At $\beta = 32.0$: `cosine_non_bos_mean = -0.0009`, `erank_non_bos = 14.8593`, `attn_entropy_mean = 6.39e-5`, `attn_ipr_mean = 0.99999`.
- `pre_ln` slows angular evolution (speed regulation via growing residual norms, `token0_drift = 20.0`, `erank_non_bos = 7.1832` at $\beta=2.0$ vs. `1.0329` for `sphere`), while `post_ln` closely tracks `sphere`.
- Unnormalized (`none`) dynamics diverge in norm (`token0_drift = 4383.0`), collapsing universally to `attn_entropy_mean = 0.0, attn_ipr_mean = 1.0`.

![Exp 1C: Inverse-Temperature Beta Phase Transition Across Normalization Modes](../figures/theory_sim/exp1c_beta_phase_transition.png)

### 2.4 Exp 1D — NOP vs. Attraction Sink, Entropy Law, and BOS Massive-Norm Decoupling

Exp 1D (`results/theory_sim/exp1d.json`) establishes three foundational mechanistic controls:
1. **NOP ($v_0 = 0$) vs. Attraction ($v_0 = x_0$)**: Zeroing only token 0's value vector completely breaks BOS attraction (`cosine_to_bos_mean` drops from `+0.99965 ± 0.00068` to `-0.10442 ± 0.212`, `rho_v_sink = 0.0`, `sink_update_ratio = 0.0`, `erank_all` rises from `1.0354` to `1.5697`).
2. **Key-Clustering vs. BOS-Key-Bias Entropy Law**: Interpolating keys toward a single direction ($\alpha: 0.0 \to 1.0$) drives attention entropy **monotonically UP** (`1.2430 → 2.5487`) and IPR down (`0.5419 → 0.1268`), whereas adding a BOS key logit bias ($b_0: 0.0 \to 12.0$) drives `sink1_mean` up (`0.0526 → 0.9994`) and attention entropy **DOWN** (`1.2430 → 0.0058`).
3. **BOS Massive-Norm Decoupling**: Scaling $\|h_0\|$ by $10^4\times$ collapses raw `erank_all` from `14.9572` down to `1.0196`, while `erank_non_bos = 14.9170` and `cosine_non_bos_mean = -0.003985` remain invariant to **`0.0` error**.

![Exp 1D: NOP vs. Attraction Sink, Key-Clustering Entropy Law, and BOS Norm Decoupling](../figures/theory_sim/exp1d_nop_vs_attraction_and_decoupling.png)

---

## 3. Suite 2 (`open_weights`): Empirical Probes Across 6 Model Families

Suite 2 probed 14 real HuggingFace checkpoints across 5 diverse prompts (`max_length=128` for small `fp32` models, `max_length=96` for 1B `bf16` models; `results/open_weights/summary.json`). Suite 2 stores exact layerwise Pearson $r$ and Spearman $\rho$ (no $p$-values are stored).

### 3.1 Master 14-Checkpoint Summary (`results/open_weights/summary.json`)

| Checkpoint | Arch (`L/d/H`) | Opt / Norm / QK-Norm | `mean_sink1` | `max_sink1` (L) | `rho_v_sink` | `NOP` / `Bcast` | `beta_eff_std` | `H_attn` | `eRank_all` / `nb` | `cos_nb` | `max_BOS_norm` | `sec_sink_nb` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pythia_70m_step0` | 6/512/8 | AdamW / Pre-LN / No | `0.0504` | `0.0542` (5) | `0.9913` | `0.0%` / `0.0%` | `0.388` | `3.630` | `74.3` / `73.5` | `0.298` | `1.26×` | `0.039` |
| `pythia_70m_step1000` | 6/512/8 | AdamW / Pre-LN / No | `0.0978` | `0.1887` (3) | `0.8959` | `3.8%` / `2.5%` | `2.377` | `2.443` | `79.9` / `79.3` | `0.266` | `2.06×` | `0.205` |
| `pythia_70m_step10000` | 6/512/8 | AdamW / Pre-LN / No | `0.1996` | `0.4066` (3) | `0.5741` | `21.7%` / `2.5%` | `3.691` | `2.098` | `72.7` / `73.9` | `0.428` | `8.33×` | `0.208` |
| `pythia_70m_step50000` | 6/512/8 | AdamW / Pre-LN / No | `0.2355` | `0.4541` (3) | `0.5240` | `26.7%` / `2.5%` | `570.98` | `1.819` | `65.1` / `67.8` | `0.489` | `11.65×` | `0.234` |
| `pythia_70m_step143000` | 6/512/8 | AdamW / Pre-LN / No | `0.2703` | `0.4957` (4) | `0.5274` | `30.8%` / `4.6%` | `4930.36` | `1.441` | `57.7` / `59.8` | `0.546` | `10.10×` | `0.258` |
| `marin_delphi_3e18` | 6/512/4 | AdamH / Pre-RMS+QK / Yes | `0.2708` | `0.5051` (3) | `0.2710` | `35.0%` / `0.0%` | `2.230` | `1.909` | `67.3` / `80.1` | `0.278` | `22.73×` | `0.172` |
| `marin_delphi_9e18` | 6/512/4 | AdamH / Pre-RMS+QK / Yes | `0.2886` | `0.5229` (3) | `0.3007` | `37.5%` / `0.8%` | `2.209` | `1.903` | `59.8` / `78.4` | `0.329` | `33.42×` | `0.168` |
| `marin_delphi_2e19` | 6/512/4 | AdamH / Pre-RMS+QK / Yes | `0.2929` | `0.5151` (3) | `0.3106` | `44.2%` / `1.7%` | `2.222` | `1.899` | `53.9` / `76.1` | `0.372` | `33.04×` | `0.165` |
| `olmo1_1b_final` | 16/2048/16 | AdamW / Pre-LN / No | `0.2966` | `0.3471` (14) | `0.2473` | `48.9%` / `0.3%` | `2.054` | `1.725` | `37.2` / `40.2` | `0.195` | `31.75×` | `0.396` |
| `olmo2_1b_step0` | 16/2048/16 | AdamW / Post-RMS+QK / Yes | `0.0595` | `0.0669` (7) | `1.0045` | `0.0%` / `0.0%` | `0.898` | `3.296` | `76.0` / `75.1` | `0.504` | `1.02×` | `0.059` |
| `olmo2_1b_step5000` | 16/2048/16 | AdamW / Post-RMS+QK / Yes | `0.1100` | `0.2304` (13) | `0.8742` | `4.1%` / `2.3%` | `1.677` | `2.393` | `79.8` / `78.9` | `0.207` | `1.07×` | `0.209` |
| `olmo2_1b_final` | 16/2048/16 | AdamW / Post-RMS+QK / Yes | `0.0843` | `0.1614` (1) | `1.9792` | `0.55%` / `0.3%` | `1.915` | `1.849` | `74.8` / `74.2` | `0.332` | `2.47×` | `0.428` |
| `smollm2_135m` | 30/576/9 | AdamW / Pre-RMS / No | `0.4556` | `0.7864` (24) | `0.2829` | `72.2%` / `0.0%` | `2.679` | `1.579` | `34.1` / `66.1` | `0.570` | `136.71×` | `0.187` |
| `gpt2` | 12/768/12 | AdamW / Pre-LN / No | `0.4616` | `0.7090` (7) | `0.3145` | `71.0%` / `0.3%` | `3.062` | `1.730` | `38.4` / `68.1` | `0.601` | `40.52×` | `0.134` |

### 3.2 Exp 2A & 2B — Training Trajectories & The Marin vs. OLMo-2 Paradox

Exp 2A (`results/open_weights/exp2a_pythia_vs_marin.json`) tracks Pythia-70M (`step0` $\to$ `step143000`) against Marin Delphi-157M (4.3B $\to$ 25.8B tokens). Pythia-70M starts completely sink-free at `step0` (`mean_sink1 = 0.0504`, `0.0%` NOP heads, `rho_v_sink = 0.9913`), then progressively develops BOS NOP sinks (`0.1996` at `step10000`, `0.2703` at `step143000`) while `mean_beta_eff_std` explodes by $>12{,}700\times$ (`0.3875 → 4930.36`). Crucially, **Marin Delphi-157M** (AdamH + Pre-RMSNorm + QK-Norm) holds `mean_beta_eff_std` tightly at `2.21–2.23`, yet develops **even stronger** BOS NOP sinks (`0.2929`, `44.17%` NOP heads, `rho_v_sink = 0.3106`, `max_bos_norm_ratio = 33.04×`). This is a clean **negative result** against the hypothesis that bounded $\beta_{\mathrm{eff}}$ + QK-Norm alone prevents BOS sinks.

![Exp 2A: Pythia-70M vs. Marin Delphi-157M Training Trajectories](../figures/open_weights/exp2a_pythia_vs_marin_trajectory.png)

Exp 2B (`results/open_weights/exp2b_olmo1_vs_olmo2.json`) contrasts **OLMo-1B** (Pre-LN, no QK-Norm) against **OLMo-2-0425-1B** (Post-RMSNorm + QK-Norm). OLMo-2 dramatically suppresses BOS sinks (`Δmean_sink1 = -0.2123`, `0.2966 → 0.0843`; NOP heads `48.91% → 0.55%`; `Δmax_bos_norm_ratio = -29.28×`, `31.75× → 2.47×`) and raises `erank_non_bos` (`+34.00`, `40.18 → 74.18`). Yet OLMo-2 exhibits the **highest** `secondary_sink_max_non_bos = 0.4284` across all 6 families, demonstrating that suppressing BOS sinks redistributes probability mass into content-dependent general sinks.

![Exp 2B: OLMo-1B vs. OLMo-2-0425-1B Architectural Comparison](../figures/open_weights/exp2b_olmo1_vs_olmo2_1b.png)

### 3.3 Exp 2C — Depth Decoupling, General Sinks, and $W_{OV}$ Spectral Alignment

Exp 2C (`results/open_weights/exp2c_depth_and_sinks.json`) tests three core theoretical predictions across depth:
1. **BOS Massive-Norm Artifact**: Pearson $r(\text{BOS norm ratio}, \mathrm{eRank}_{\text{nb}} - \mathrm{eRank}_{\text{all}})$ is **`+0.7486` to `+0.9980`** across all 6 families (`+0.9980` Marin, `+0.9920` Pythia, `+0.9873` GPT-2, `+0.9381` SmolLM2, `+0.8445` OLMo-1B, `+0.7486` OLMo-2-1B). SmolLM2-135M L11 drops to `erank_all = 7.14` solely because `bos_norm_ratio` spikes to `136.7×`, while `erank_non_bos` stays in `55.08–71.59`.
2. **Decoupling of `Sink1` from Non-BOS Residual Clustering (Negative Result)**: Layerwise Pearson $r(\mathrm{Sink}_1, \overline{\cos}_{\text{nb}})$ is weak or negative in **5 of 6** families (`Pythia +0.0720`, `Marin -0.4313`, `OLMo-1B -0.1900`, `OLMo-2-1B +0.1412`, `GPT-2 -0.2156`; positive only in `SmolLM2 +0.6333`).
3. **Modest $W_{OV}$ Eigenvector Alignment**: Mean `non_bos_eigenvector_alignment` ranges from `0.0206` (OLMo-1B) to `0.1388` (GPT-2, peaking at `0.4708` in L11), far weaker than the `0.9860` idealized two-clustering of Suite 1B.

![Exp 2C: Depth Decoupling, BOS Norm Artifact, and General Sink Taxonomy](../figures/open_weights/exp2c_depth_decoupling_and_sinks.png)

### 3.4 Exp 2D — Inference-Time $\beta$ Scaling and BOS Ablation

Exp 2D (`results/open_weights/exp2d_interventions.json`) performs two causal interventions on Pythia-70M, Marin Delphi-157M, and SmolLM2-135M:
- **$\beta$-Multiplier Sweep (`0.25× → 4.0×`)**: Monotonically decreases `mean_attn_entropy` (`2.958 → 0.422` Pythia; `3.510 → 0.358` Marin; `3.405 → 0.452` SmolLM2) and increases `mean_sink1` (`0.116 → 0.330` Pythia; `0.097 → 0.541` Marin; `0.107 → 0.584` SmolLM2). Crucially, sharpening attention **decreases** `cosine_non_bos_mean` in Pythia (`0.651 → 0.500`) and Marin (`0.718 → 0.310`) while **raising** `erank_non_bos` in Marin (`38.82 → 82.69`) and SmolLM2 (`17.81 → 71.18`), matching the high-$\beta$ localized regime of Suite 1C rather than rank collapse.
- **BOS Ablation (`ablate_bos=True`)**: Eliminates non-BOS attention to position 0 (`sink1`: `0.270–0.456 → 0.0095–0.0098`) and redistributes mass to secondary non-BOS sinks (`Δsec_sink_max_nb`: `+0.0888` Pythia, `+0.1003` Marin, `+0.3321` SmolLM2). Yet `cosine_non_bos_mean` barely moves (`|Δ| < 0.007`) while `erank_non_bos` **drops** (`-3.97` Pythia, `-18.07` Marin, `-32.46` SmolLM2)—confirming that BOS NOP sinks act as rank-preserving buffers against over-mixing.

![Exp 2D: Inference-Time Beta Scaling and BOS Ablation Interventions](../figures/open_weights/exp2d_beta_and_bos_interventions.png)

---

## 4. Suite 3 (`controlled_train`): From-Scratch Optimizer, $\beta$, QK-Norm & BOS Ablations

Suite 3 trained 13 unique `TinyCausalTransformer` models ($L=6, d=128, H=4$, ~1.25M params, `seq_len=64`, `batch_size=16`, `steps=320`) on byte-level WikiText-2 (`results/controlled_train/summary.json`). All 13 runs converged cleanly from step-0 validation loss `5.52–5.65` nats ($\approx \ln 256$) down to `1.9055–2.3470` nats.

### 4.1 Master 13-Run Table (`results/controlled_train/summary.json`)

| `run_id` | Opt / WD / Norm / QK / $\beta$ / BOS | `eval_loss` (`ppl`) | `sink1` | `sec_sink_nb` | `rho_v` | `beta_std` | `max_logit` | `H_attn` | `eRank_nb` | `cos_nb` | `wq_frob_ratio` | `qk_spec_prod` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `adamw_wd0.01` | AdamW / 0.01 / Pre-LN / F / 1.0 / T | `2.1234` (`8.36`) | `0.0471` | `0.4994` | `0.6639` | `3.603` | `16.71` | `1.242` | `18.95` | `0.2968` | `1.944` | `5.734` |
| `adamw_wd0.1` | AdamW / 0.1 / Pre-LN / F / 1.0 / T | `2.1329` (`8.44`) | `0.0449` | `0.5051` | `0.6817` | `3.452` | `16.41` | `1.271` | `19.24` | `0.2862` | `1.878` | `5.572` |
| `adamw_wd0.0` | AdamW / 0.0 / Pre-LN / F / 1.0 / T | `2.1229` (`8.36`) | `0.0478` | `0.4952` | `0.6594` | `3.574` | `16.49` | `1.263` | `19.22` | `0.2880` | `1.944` | `5.761` |
| `sgd_m0.9` | SGD / 0.0 / Pre-LN / F / 1.0 / T | `2.3470` (`10.45`) | `0.0735` | `0.0723` | `0.8301` | `0.186` | `0.77` | `3.122` | `13.15` | `0.3446` | `1.030` | `0.431` |
| `muon` | Muon / 0.01 / Pre-LN / F / 1.0 / T | **`1.9055`** (`6.72`) | `0.0585` | `0.3879` | `0.7145` | `2.227` | `10.36` | `1.833` | **`38.03`** | `0.2840` | `3.569` | `3.680` |
| `adamh` | AdamH / 0.0 / Pre-LN / F / 1.0 / T | `2.1942` (`8.97`) | `0.0574` | `0.2380` | `0.5876` | `1.052` | `5.96` | `2.541` | `20.51` | `0.2684` | **`1.000`** | `1.493` |
| `beta_0.25` | AdamW / 0.01 / Pre-LN / F / 0.25 / T | `2.1723` (`8.78`) | `0.0536` | `0.3206` | `0.6885` | `1.788` | `9.54` | `2.080` | `17.47` | `0.2865` | `2.317` | `11.950` |
| `beta_0.5` | AdamW / 0.01 / Pre-LN / F / 0.5 / T | `2.1607` (`8.68`) | `0.0481` | `0.4134` | `0.8369` | `2.562` | `12.97` | `1.668` | `18.67` | `0.2823` | `2.133` | `8.706` |
| `beta_2.0` | AdamW / 0.01 / Pre-LN / F / 2.0 / T | `2.1306` (`8.42`) | `0.0492` | `0.5443` | `0.7359` | `5.280` | `24.65` | `0.897` | `19.53` | `0.2786` | `1.816` | `4.465` |
| `beta_4.0` | AdamW / 0.01 / Pre-LN / F / 4.0 / T | `2.1639` (`8.71`) | `0.0412` | **`0.6023`** | `0.7641` | **`14.039`** | **`57.27`** | **`0.456`** | `17.21` | `0.3403` | `1.803` | `4.746` |
| `pre_ln_qknorm` | AdamW / 0.01 / Pre-LN / T / 1.0 / T | `2.1392` (`8.49`) | `0.0540` | `0.3343` | `0.6162` | `1.946` | `6.74` | `1.771` | `19.76` | `0.2438` | `1.822` | `4.206` |
| `post_rmsnorm_qknorm` | AdamW / 0.01 / Post-RMS / T / 1.0 / T | `2.2264` (`9.27`) | `0.0666` | `0.2745` | `0.9520` | `2.097` | `6.32` | `1.780` | `16.23` | **`0.2080`** | `1.878` | `5.317` |
| `without_bos` | AdamW / 0.01 / Pre-LN / F / 1.0 / F | `2.1787` (`8.84`) | `0.0476` | `0.4930` | `0.9658` | `3.424` | `16.60` | `1.309` | `18.42` | `0.2550` | `1.939` | `5.990` |

### 4.2 Exp 3A — Optimizer Geometry & Weight Decay (`results/controlled_train/exp3a_optimizers.json`)

- **SGD vs. AdamW (Loss-Matched)**: Even when compared at matched validation loss (`adamw_wd0.01@step120` `eval_loss = 2.3336` vs. `sgd_m0.9@step320` `eval_loss = 2.3470`), SGD maintains `17×` lower `beta_eff_std` (`0.1864` vs. `3.1654`), `20×` lower `beta_eff_max_logit` (`0.7664` vs. `15.5854`), higher entropy (`3.1222` vs. `1.5178`), and `5.7×` weaker secondary sinks (`0.0723` vs. `0.4099`)—proving the gap is an optimizer-geometry effect rather than under-training.
- **Muon (Clean Negative Result for Naive Logit-Explosion Hypothesis)**: Although Muon grows $W_Q$ Frobenius norm by `3.5688×` (vs. `1.9438×` AdamW), Newton–Schulz spectral orthogonalization spreads singular values evenly, yielding *lower* QK spectral product (`3.6803` vs. `5.7340`, `0.642×`), *lower* `beta_eff_max_logit` (`10.3612` vs. `16.7101`, `0.620×`), **double** the non-BOS effective rank (`38.0316` vs. `18.9501`), and the lowest validation loss (`1.9055`, `ppl = 6.7225`).
- **AdamH (Hyperball Lock)**: Locks 2D hidden weight norms to `1.00000` (`sphere_lock_error = 4.98e-8`), caps `beta_eff_max_logit` to `35.66%` of AdamW (`5.9591`), and halves secondary sinks (`0.2380` vs. `0.4994`).

![Exp 3A: Optimizer Geometry and Weight Decay Comparison](../figures/controlled_train/exp3a_optimizer_comparison.png)

### 4.3 Exp 3B — SDPA $\beta$ Sweep & QK-Norm / Post-RMSNorm (`results/controlled_train/exp3b_beta_qknorm.json`)

- **Monotonic Attention Control vs. Zero Residual-Rank Coupling**: Across `beta_scale ∈ {0.25, 0.5, 1.0, 2.0, 4.0}` ($n=5$), `beta_eff_std` ($\rho = +1.0000$), `attn_ipr_mean` ($\rho = +1.0000$), and `secondary_sink_max_non_bos` ($\rho = +1.0000$, `0.3206 → 0.6023`) rise monotonically while `attn_entropy_mean` falls monotonically ($\rho = -1.0000$, `2.0795 → 0.4559`; all $p = 1.40 \times 10^{-24}$). Weight norms adapt inversely (`qk_spectral_product_mean`: `11.95 → 4.75`), yet $\beta \cdot \|W_Q\|_2\|W_K\|_2$ still rises `6.35×` (`2.99 → 18.98`). Meanwhile, `erank_non_bos` is **completely decoupled** ($\rho = 0.0000, p = 1.0000$) and `eval_loss` is U-shaped with optimum at `beta_scale = 1.0` (`2.1234`).
- **QK-Norm & OLMo-2 Post-RMSNorm**: `pre_ln_qknorm` caps `beta_eff_max_logit` to `40.34%` of baseline (`6.7408`) and suppresses secondary sinks (`0.3343`) at `+0.0157` nats cost; `post_rmsnorm_qknorm` caps max logit to `37.84%` (`6.3226`), suppresses secondary sinks further (`0.2745`), and achieves the lowest `cosine_non_bos_mean = 0.2080` across all 13 runs.
- **Falsification of Naive Sink-Clustering Coupling**: Across all 7 Exp 3B runs, `sink1_mean` is *significantly negatively* correlated with `cosine_non_bos_mean` ($\rho = -0.8929, p = 0.0068$).

![Exp 3B: SDPA Temperature Beta Sweep and QK-Norm / Post-RMSNorm Ablation](../figures/controlled_train/exp3b_beta_and_qknorm_sweep.png)

### 4.4 Exp 3C — BOS Ablation & Early Value-Norm Suppression (`results/controlled_train/exp3c_bos_ablation.json`)

At 1.25M / 320 steps, a dominant $>0.3$ BOS attention sink has not yet formed (`sink1_mean = 0.0471` with BOS vs. `0.0476` without BOS), and secondary non-BOS sinks already dominate in both regimes (`0.4994` vs. `0.4930`, e.g., `' '`, `','`, `'O'`). However, Exp 3C uncovers a clean **early-mechanism precursor**: the presence of a fixed BOS token already induces strong **value-norm suppression** (`rho_v_sink = 0.6639` with BOS vs. `0.9658` without BOS, `Δ = +0.3019`), and removing BOS degrades validation loss by `+0.0553` nats (`2.1787` vs. `2.1234`).

![Exp 3C: BOS Token Ablation and General Non-BOS Sinks](../figures/controlled_train/exp3c_bos_vs_general_sinks.png)

### 4.5 Cross-Suite Phase Analysis Across All 13 Runs

Aggregating all 13 Suite 3 runs (`results/controlled_train/summary.json -> cross_suite_phase_correlations`, $n = 13$) crystallizes the global phase structure of trained causal Transformers:
- `beta_eff_std` vs. `attn_entropy_mean`: **$\rho = -0.9780, p = 7.76 \times 10^{-9}$** (universal control of attention sharpness)
- `beta_eff_std` vs. `erank_non_bos`: **$\rho = +0.0604, p = 0.8445$** (complete decoupling from residual rank)
- `sink1_mean` vs. `cosine_non_bos_mean`: **$\rho = -0.3022, p = 0.3156$** (no positive sink-to-clustering coupling)
- `sink1_mean` vs. `rho_v_sink`: **$\rho = +0.0549, p = 0.8585$**

![Suite 3 Cross-Run Theory vs. Empirics Phase Diagram](../figures/controlled_train/exp3_theory_empirics_phase.png)

---

## 5. Conclusions & Caveats

1. **Where Theory Informs Empirics**: Interacting-particle and REM theories accurately predict (i) the role of $\beta_{\mathrm{eff}}$ in controlling attention entropy/localization, (ii) the opposite entropy signs of key clustering vs. key bias, (iii) the NOP vs. Attraction bifurcation governed by $\|v_0\|$, and (iv) the exact BOS massive-norm mechanism behind apparent mid-depth `erank_all` compression valleys.
2. **Where Empirics Refute Naive Extrapolations**: Trained multi-layer Transformers with MLPs, skip connections, learned $W_{OV}$ projections, and adaptive optimizers completely decouple $\beta_{\mathrm{eff}}$ and `Sink1` from non-BOS residual clustering; general/secondary sinks persist whenever BOS sinks are absent or suppressed; and bounded $\beta_{\mathrm{eff}}$ (Marin) is insufficient to eliminate BOS NOP sinks without Post-RMSNorm (OLMo-2).
3. **Scope & Resource Caveats**: Suite 2 1B probes used `bfloat16` at `max_length=96` on CPU, and Suite 3 controlled training used 1.25M-parameter models over 320 steps (below the 10k-step horizon where $>0.3$ BOS NOP sinks fully mature in Pythia-70M). Extending our optimizer/normalization factorial ablations (Directions 1–5 in `docs/research_directions.md`) to 50M–150M parameters over 10k+ steps is the natural next step.
