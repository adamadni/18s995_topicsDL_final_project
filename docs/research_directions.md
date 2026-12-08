# Theoretical Limitations and Concrete Falsifiable Research Directions

## 1. Systematic Catalog of Theory-vs-LLM Limitations & Disconnections

Comparing our exact dynamical-system simulations (Suite 1, `theory_sim`) against 14 open-weight checkpoints across 6 model families (Suite 2, `open_weights`) and 13 controlled from-scratch Transformer runs (Suite 3, `controlled_train`) reveals five structural gaps where idealized interacting-particle theory diverges from trained causal LLMs.

### Limitation 1: Attraction-Sink Theory vs. Empirical NOP Sinks ($V = I_d$ vs. $\|v_0\| \to 0$)
Idealized causal self-attention ODEs (Karagodin et al., `arXiv:2411.04990`; Nguyen et al., `arXiv:2611.18088`) assume a fixed identity or symmetric value matrix $V$. In that regime, attending to token 1 acts as a **geometric attractor** that pulls every downstream token toward $x_1(0)$ (Suite 1 Exp 1A: `cosine_to_bos_mean = 1.0000`, `erank_non_bos = 1.0001`). In real trained LLMs, however, first-token attention sinks are overwhelmingly **Adaptive NOP sinks** with strongly suppressed value norms (`rho_v_sink = 0.2473` in OLMo-1B, `0.2829` in SmolLM2-135M, `0.3106` in Marin Delphi-157M; `44.2%–72.2%` NOP heads vs. `0.0%–1.7%` Broadcast heads). Even in our 1.25M-parameter controlled runs (Suite 3 Exp 3C), BOS value-norm suppression (`rho_v_sink = 0.6639` with BOS vs. `0.9658` without BOS) emerges *before* a $>0.3$ BOS attention sink appears. Setting $v_0 = 0$ in Suite 1 Exp 1D immediately breaks BOS attraction (`cosine_to_bos_mean` drops from `+0.9996` to `-0.1044`). Thus, naive particle-attraction theory predicts the *opposite* geometric effect on non-BOS representations from what empirical NOP sinks actually perform.

### Limitation 2: First-Token Clustering Is Too Strong a Criterion — General/Secondary Sinks Dominate
Particle-system theory focuses on global collapse onto token 1 (or $\pm\xi_{\max}$). Empirically, however, **general / secondary non-BOS sinks** (punctuation, delimiters, whitespace, and content-dependent anchor tokens) persist even when BOS sinks are absent or explicitly suppressed:
- **OLMo-2-0425-1B** reduces BOS sink mass to `0.0843` (`0.55%` NOP heads), yet exhibits the **highest** `secondary_sink_max_non_bos = 0.4284` across all six open-weight model families (Suite 2 Exp 2B–2C).
- Ablating BOS at inference time (`ablate_bos=True`, Suite 2 Exp 2D) removes non-BOS attention to position 0 (`sink1`: `0.270–0.456 → 0.0095–0.0098`) and immediately redistributes `+0.089` to `+0.332` mass to secondary non-BOS tokens while leaving `cosine_non_bos_mean` invariant (`|Δ| < 0.007`).
- In controlled 1.25M training (Suite 3 Exp 3C), `secondary_sink_max_non_bos` reaches `0.4994` (with BOS) and `0.4930` (without BOS) even while `sink1_mean` remains at `0.0471–0.0476`.

### Limitation 3: Attention Sinks and $\beta_{\mathrm{eff}}$ Are Decoupled from Non-BOS Residual Clustering
Single-layer sphere ODEs predict that low $\beta$ drives global rank collapse while high $\beta$ preserves rank via localized entropy collapse (confirmed in Suite 1 Exp 1C: `erank_non_bos` rises from `1.005` at $\beta=0.1$ to `14.86` at $\beta=32$). In trained multi-layer Transformers, this coupling breaks down for non-BOS residual geometry:
- Across all 13 Suite 3 runs, `beta_eff_std` tightly controls attention entropy (Spearman $\rho = -0.9780, p = 7.76\times 10^{-9}$) yet is **completely uncorrelated** with `erank_non_bos` ($\rho = +0.0604, p = 0.8445$; and $\rho = 0.0000, p = 1.0000$ in the Exp 3B $\beta$ sweep).
- Layerwise `pearson(Sink1, cosine_non_bos)` is weak or negative in **5 of 6** open-weight families (Pythia `+0.072`, Marin `-0.431`, OLMo-1B `-0.190`, OLMo-2-1B `+0.141`, GPT-2 `-0.216`), and across Exp 3B runs `sink1_mean` is *significantly negatively* correlated with `cosine_non_bos_mean` ($\rho = -0.8929, p = 0.0068$).
- Apparent mid-depth drops in raw `erank_all` (e.g., SmolLM2-135M L11 `erank_all = 7.14` vs. `erank_non_bos = 66.06` mean) are predominantly a **BOS massive-norm artifact** (`pearson(bos_norm_ratio, erank_bos_gap) = +0.749` to `+0.998` across all 6 families), confirming Queipo-de-Llano et al. (`arXiv:2510.06477`) and Suite 1 Exp 1D.

### Limitation 4: Fixed-Weight Autonomous ODEs Ignore Optimizer & Spectral Geometry
Theoretical PDEs treat $Q, K, V$ as time-homogeneous parameters, omitting how optimization sculpts weight spectra. Suite 3 Exp 3A demonstrates that optimizer geometry radically alters both attention sharpness and residual rank at matched depth:
- **SGD vs. AdamW** at loss-matched checkpoints (`eval_loss ≈ 2.34`): SGD maintains `17×` lower `beta_eff_std` (`0.1864` vs. `3.1654`) and `5.7×` weaker secondary sinks (`0.0723` vs. `0.4099`).
- **Muon** exhibits `3.57×` Frobenius norm growth on $W_Q$ yet produces a *lower* QK spectral product (`0.64×` AdamW) and *lower* `beta_eff_max_logit` (`0.62×` AdamW), while **doubling** `erank_non_bos` (`38.03` vs. `18.95`) and achieving the best validation loss (`1.9055` vs. `2.1234`).
- **AdamH** locks 2D matrix Frobenius norms to `1.0000` (error `< 5e-8`) and caps `beta_eff_max_logit` to `35.7%` of AdamW.

### Limitation 5: The Marin vs. OLMo-2 Paradox (Bounded $\beta_{\mathrm{eff}}$ Alone Does Not Prevent BOS Sinks)
A widespread hypothesis attributes BOS attention sinks to unbounded query/key norm growth ($\beta_{\mathrm{eff}} \to \infty$). Suite 2 directly falsifies this as a *sufficient* condition: **Marin Delphi-157M** (Pre-RMSNorm + QK-Norm + AdamH) keeps `mean_beta_eff_std` tightly bounded at `2.21–2.23` across 4.3B–25.8B tokens (versus Pythia-70M exploding to `4930.36`), yet forms **stronger** BOS NOP sinks than Pythia (`mean_sink1 = 0.2929` vs. `0.2703`, `44.17%` vs. `30.83%` NOP heads, `max_bos_norm_ratio = 33.04×`). Conversely, **OLMo-2-0425-1B** (Post-RMSNorm + QK-Norm + AdamW) achieves nearly identical `beta_eff_std = 1.9152` yet eliminates BOS NOP sinks (`0.55%` NOP heads, `max_bos_norm_ratio = 2.47×`). This points to **normalization placement** (Pre-RMSNorm vs. Post-RMSNorm) and backward-pass gradient-sink regulation rather than $\beta_{\mathrm{eff}}$ alone.

---

## 2. Five Concrete, Falsifiable Research Directions

### Direction 1: Value-Nullspace & NOP-Sink Dynamical Theory (Beyond $V = I_d$ Sphere ODEs)

- **Gap Addressed**: Idealized causal ODEs assume fixed $V = I_d$ or symmetric $V$, predicting BOS attraction collapse, whereas trained LLMs learn tiny $\|v_0\|$ (`rho_v_sink = 0.25–0.31` in Suite 2; `0.66` precursor in Suite 3C) so BOS acts as a rank-preserving NOP buffer.
- **Explicit Hypothesis**: Coupling the causal interacting-particle ODE on $\mathbb{S}^{d-1}$ with a slow training-time gradient flow on $v_0(t)$ (under a task loss penalizing over-mixing / rank collapse plus softmax probability conservation) produces a **pitchfork-like bifurcation** from an attraction-sink fixed point ($\|v_0\| = O(1)$, $\mathrm{eRank}(H_{j>0}) \to 1$) to a **NOP-sink fixed point** ($\|v_0\| \to 0$, $A_{i,0} \to 1$ on uninformative queries, $\mathrm{eRank}(H_{j>0})$ preserved). Empirically, value-norm suppression ($\rho_V$ drop) strictly *precedes* the onset of dominant BOS attention sinks ($\mathrm{Sink}_1 > 0.3$).
- **Experimental & Mathematical Protocol**:
  1. Formulate a two-timescale coupled ODE $(x_i(t), v_0(\tau))$ where fast depth $t$ evolves causal SDPA on $\mathbb{S}^{d-1}$ and slow training time $\tau$ minimizes a Jacobian-damping / non-collapse objective with respect to $v_0$ and key bias $b_0$.
  2. Solve numerically across $(\beta, \|v_0(0)\|)$ to map the Attraction-vs-NOP phase boundary.
  3. Empirically probe dense early-training checkpoints (`step0` through `step10000` in Pythia-70M/160M and OLMo-1B/2-1B) to measure cross-correlation lag between $\rho_V(\tau)$ decay and $\mathrm{Sink}_1(\tau)$ rise.
- **Confirmation Criterion**: Theoretical two-timescale dynamics exhibit a stable $\|v_0\| \to 0$ NOP fixed point that preserves `erank_non_bos` ($> 5\times$ higher than $v_0 = x_0$), and empirical trajectories show $\rho_V$ dropping below `0.7` at least 500–2000 steps before $\mathrm{Sink}_1$ crosses `0.3`.
- **Falsification Criterion**: Falsified if empirical checkpoints show $\mathrm{Sink}_1$ crossing `0.3` while $\rho_V \ge 0.9$ throughout onset, or if the coupled $(x_i, v_0)$ ODE still collapses `erank_non_bos` at the same rate as $v_0 = x_0$.

### Direction 2: Spectral vs. Frobenius Optimizer Geometry for Residual Rank & Logit Control (Muon vs. AdamH vs. AdamW)

- **Gap Addressed**: Suite 3 Exp 3A uncovered a striking dissociation: Muon had `3.57×` Frobenius growth on $W_Q$ yet *lower* QK spectral product (`0.64×` AdamW) and *lower* `beta_eff_max_logit` (`0.62×` AdamW), while doubling `erank_non_bos` (`38.03` vs. `18.95`) and winning on validation loss (`1.9055`). Meanwhile, Kimi K2 (`arXiv:2507.20534`) reported Muon logit explosion at frontier scale.
- **Explicit Hypothesis**: Newton–Schulz orthogonalization (Muon) keeps singular-value spectra of $W_Q, W_K, W_{OV}$ flat during early-to-mid training—simultaneously suppressing low-rank QK logit spikes and residual-stream rank collapse—whereas Frobenius-sphere projection (AdamH) bounds total norm without preventing spectral concentration. At longer horizons ($>10^4$ steps), unbounded Muon Frobenius growth eventually triggers logit explosion unless paired with Frobenius retraction (**Sphere-Muon**).
- **Experimental Protocol**:
  1. Scale controlled causal Transformer training to 50M–150M parameters over 10k–30k steps (crossing the threshold where $>0.3$ BOS NOP sinks emerge in AdamW).
  2. Compare 4 optimizers: **AdamW**, **AdamH**, **Muon**, and **Sphere-Muon** (Newton–Schulz orthogonalized updates followed by Frobenius-sphere retraction on 2D hidden matrices).
  3. Track per-layer singular-value entropy of $W_Q, W_K, W_{OV}$, `beta_eff_max_logit`, `frac_nop_heads`, `erank_non_bos`, and validation perplexity at both step-matched and loss-matched checkpoints.
- **Confirmation Criterion**: Muon and Sphere-Muon maintain $\ge 1.4\times$ higher `erank_non_bos` and higher $W_{OV}$ singular-value entropy than loss-matched AdamW, and Sphere-Muon prevents late-horizon Muon logit spikes (`beta_eff_max_logit < 50`) without degrading perplexity.
- **Falsification Criterion**: Falsified if at 10k+ steps Muon develops equal or higher `beta_eff_max_logit` / `frac_nop_heads` than loss-matched AdamW before Frobenius divergence, or if its `erank_non_bos` advantage vanishes when compared at identical validation loss.

### Direction 3: Resolving the Marin vs. OLMo-2 Paradox — Decoupling QK-Norm from Post-RMSNorm

- **Gap Addressed**: Both Marin Delphi-157M (Pre-RMSNorm + QK-Norm + AdamH) and OLMo-2-0425-1B (Post-RMSNorm + QK-Norm + AdamW) cap `beta_eff_std` around `1.9–2.2`, yet Marin retains `44.2%` BOS NOP heads and `33.0×` `max_bos_norm_ratio`, whereas OLMo-2 drops BOS NOP heads to `0.55%` and `max_bos_norm_ratio` to `2.47×` while shifting mass to secondary non-BOS sinks (`0.4284`).
- **Explicit Hypothesis**: **Post-RMSNorm** (specifically bounding each sublayer's residual injection via $x + \mathrm{RMSNorm}(f(x))$), rather than QK-Norm or AdamH alone, breaks the Pre-LN backward-pass gradient-sink loop (`arXiv:2603.17771`) that grows massive BOS residual norms. Without a massive-norm BOS key, heads still require a softmax probability dump and therefore route excess mass to *content-dependent secondary sinks* (delimiters/punctuation).
- **Experimental Protocol**:
  1. Run a clean $2 \times 2 \times 2$ factorial pretraining ablation at 50M–150M scale (10B+ tokens) crossing `{Pre-RMSNorm, Post-RMSNorm} × {No QK-Norm, QK-Norm} × {AdamW, AdamH}`.
  2. Measure `sink1_mean`, `frac_nop_heads`, `secondary_sink_max_non_bos`, `max_bos_norm_ratio`, `erank_non_bos`, and position-0 backward gradient norm $\|\nabla_{x_0}\mathcal{L}\|$.
- **Confirmation Criterion**: Main effect of Post-RMSNorm (with or without QK-Norm) reduces `max_bos_norm_ratio` by $>5\times$ and `frac_nop_heads` by $>50\%$ relative to Pre-RMSNorm, while increasing `secondary_sink_max_non_bos` by $>+0.10$.
- **Falsification Criterion**: Falsified if Pre-RMSNorm + QK-Norm suppresses BOS NOP sinks as strongly as Post-RMSNorm + QK-Norm, or if Post-RMSNorm without QK-Norm fails to reduce `max_bos_norm_ratio` and `frac_nop_heads`.

### Direction 4: General-Sink Conservation Laws Under Simplex Softmax vs. Simplex-Free SDPA

- **Gap Addressed**: Suite 2 Exp 2D (BOS ablation adds `+0.089` to `+0.332` to `secondary_sink_max_non_bos`) and Suite 3 Exp 3C (`secondary_sink_max_non_bos ≈ 0.50` regardless of BOS) indicate that first-token sinks are merely one manifestation of a **general-sink conservation phenomenon** forced by the softmax simplex constraint $\sum_{j \le i} \alpha_{ij} = 1$.
- **Explicit Hypothesis**: Under standard softmax SDPA, total sink concentration (quantified by causal-exposure-normalized `general_sink_herfindahl` and top-$k$ column mass across BOS + non-BOS tokens) is approximately conserved under BOS removal: ablating or suppressing BOS merely relocates sink mass to delimiters/punctuation. Relaxing the simplex constraint via `softmax1` ($\exp(s_j)/(1 + \sum_k \exp(s_k))$) or post-SDPA sigmoid gating (`arXiv:2505.06708`) breaks this conservation law and eliminates *both* BOS and secondary non-BOS sinks while preserving `erank_non_bos` and validation perplexity.
- **Experimental Protocol**:
  1. Train matched causal Transformers (10M–100M parameters, 10k+ steps) crossing attention normalization `{softmax, softmax1, softpick, gated_sdpa}` $\times$ `{with_bos, without_bos}`.
  2. Measure `sink1_mean`, `secondary_sink_max_non_bos`, `general_sink_herfindahl`, `rho_v_sink`, `erank_non_bos`, and downstream long-context retrieval accuracy.
- **Confirmation Criterion**: Standard softmax exhibits conservation (`general_sink_herfindahl` changes $<15\%$ when BOS is removed), whereas `softmax1` and `gated_sdpa` drive both `sink1_mean < 0.08` and `secondary_sink_max_non_bos < 0.15` while keeping `rho_v_sink > 0.85` and equal-or-better perplexity.
- **Falsification Criterion**: Falsified if `softmax1` or `gated_sdpa` still develops `secondary_sink_max_non_bos > 0.30` or `rho_v_sink < 0.70`, or if eliminating general sinks consistently degrades validation perplexity by $>0.05$ nats.

### Direction 5: Joint $W_{OV}$ & MLP Spectral Alignment as the True Driver of Depth-Wise Residual Clustering

- **Gap Addressed**: Suites 2C and 3B showed that neither `Sink1` nor $\beta_{\mathrm{eff}}$ predicts non-BOS residual clustering (`cosine_non_bos_mean` / `erank_non_bos`), whereas Suite 1 Exp 1B proved that the leading eigenvector $\xi_{\max}$ of $W_{OV}$ drives genuine two-clustering (`alignment = 0.9860`), and Suite 2 Exp 2C observed non-trivial $W_{OV}$ alignment peaking at `0.4708` in GPT-2 L11 and `0.1912` in SmolLM2 L1.
- **Explicit Hypothesis**: Depth-wise non-BOS residual anisotropy (`cosine_non_bos_mean` and `erank_non_bos`) in trained LLMs is governed primarily by the **spectral alignment of the effective value-output map $W_O W_V$ and the MLP down-projection $W_{\mathrm{down}}$** (along with adjacent-layer cosine cancellation, `arXiv:2609.07876`), rather than by attention-map sharpness or BOS sink mass.
- **Experimental Protocol**:
  1. Across open-weight models (Pythia, Marin, OLMo-1/2, SmolLM2, GPT-2) and controlled runs, compute layerwise `v_lambda_max_real`, `v_spectral_gap`, `non_bos_eigenvector_alignment`, and alignment between non-BOS residuals and the top singular vector of $W_{\mathrm{down}}$.
  2. Perform a **causal spectral-clipping intervention** at inference time: project out or damp the top-1 singular component of $W_O W_V$ (and separately $W_{\mathrm{down}}$) while holding attention maps $A^{(\ell, h)}$ *identically fixed*, and measure the resulting $\Delta\mathrm{eRank}(H_{j>0})$ and $\Delta\overline{\cos}(H_{j>0})$.
- **Confirmation Criterion**: Damping the top singular component of $W_O W_V$ / $W_{\mathrm{down}}$ (at fixed attention maps $A$) reduces `cosine_non_bos_mean` by $\ge 20\%$ and increases `erank_non_bos` by $\ge 15\%$ in high-anisotropy layers (e.g., GPT-2 L7–L11, Pythia L5), outperforming attention-temperature interventions as a predictor of layerwise residual geometry.
- **Falsification Criterion**: Falsified if spectral clipping of $W_O W_V$ and $W_{\mathrm{down}}$ at fixed attention maps changes `erank_non_bos` and `cosine_non_bos_mean` by $< 5\%$, or if $W_{OV}$/$W_{\mathrm{down}}$ spectral gap fails to correlate with layerwise residual clustering ($|r| < 0.2$) across model families.
