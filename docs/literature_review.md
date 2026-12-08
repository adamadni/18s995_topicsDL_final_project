# Literature Review & Mathematical Foundations: Causal Self-Attention Dynamics, Token Clustering, Attention Sinks, and SDPA Temperature

## 1. Introduction: Bridging Dynamical-Systems Theory and Empirical LLMs

Scaled Dot-Product Attention (SDPA) sits at the intersection of two rapidly maturing research traditions that have largely developed in parallel. On the theoretical side, a rich body of work in applied mathematics models the forward pass of a Transformer as an **interacting particle system** evolving on the unit hypersphere $\mathbb{S}^{d-1}$, governed by an inverse temperature parameter $\beta$ and value-projection matrix $V$. Under this lens, depth acts as time, LayerNorm/RMSNorm projects tokens onto $\mathbb{S}^{d-1}$, and self-attention drives tokens toward metastable clusters, asymptotic rank collapse, or—under causal masking—exact anchoring to the first token (Geshkovski et al., 2023, `arXiv:2305.05465`; Karagodin et al., 2024, `arXiv:2411.04990`). On the empirical side, mechanistic studies of trained autoregressive Large Language Models (LLMs) have uncovered striking geometric phenomena: **first-token attention sinks** (Xiao et al., 2024, `arXiv:2309.17453`), **secondary/general non-BOS sinks** (Yu et al., 2024, `arXiv:2406.15765`; Wong et al., 2025/2026, `arXiv:2512.22213`), **massive activations** on a handful of residual channels (Sun et al., 2024, `arXiv:2402.17762`), mid-depth **compression valleys** (Skean et al., 2025, `arXiv:2502.02013`), and strong sensitivity to **optimizer geometry** (AdamW, SGD, Muon, AdamH) and **normalization architecture** (Pre-LN, Post-RMSNorm, QK-Norm).

A superficial reading suggests an immediate identification: perhaps empirical first-token attention sinks are simply the finite-depth manifestation of theoretical causal token-1 anchoring, and perhaps increasing the SDPA inverse temperature $\beta$ directly induces token clustering and representation collapse. Closer inspection, however, reveals sharp tensions. In idealized particle dynamics with $V = I_d$, attending to token 1 *pulls* all other tokens toward $x_1(0)$, collapsing the residual stream to rank 1. In trained LLMs, by contrast, first-token sinks typically carry near-zero value vectors ($\|v_0\| \ll \mathrm{median}_j \|v_j\|$), functioning as **adaptive no-op (NOP) buffers** that *prevent* over-mixing rather than pulling representations toward token 0 (Gu et al., 2025, `arXiv:2410.10781`; Barbero et al., 2025, `arXiv:2504.02732`; Fesser et al., 2026, `arXiv:2606.08105`). Furthermore, recent theory proves that clustering *keys* on $\mathbb{S}^{d-1}$ actually pushes attention entropy *up* rather than down (Anonymous TMLR 2026, OpenReview `slqGRnLpRs`), and that mid-layer effective-rank drops can be driven by a single massive-norm BOS token even when non-BOS tokens remain nearly orthogonal (Queipo-de-Llano et al., 2026, `arXiv:2510.06477`).

This literature review establishes a self-contained mathematical and empirical synthesis of both traditions. Section 2 develops the interacting-particle formulation on $\mathbb{S}^{d-1}$ and its metastable clustering theory. Section 3 analyzes causal self-attention, token-1 anchoring, two-clustering along $\pm\xi_{\max}$, and LayerNorm equilibria. Section 4 examines SDPA inverse-temperature $\beta$ phase transitions, separating rank collapse from entropy collapse. Section 5 surveys empirical attention sinks, NOP vs. Broadcast disambiguation, and general/secondary sinks. Section 6 decouples residual-stream clustering from attention sinks and compression valleys. Section 7 reviews optimizer geometry (AdamW, SGD, Muon, AdamH) and open-weight architectural testbeds (**OLMo / OLMo-2** and **Marin / Delphi**). Section 8 summarizes the exact correspondences and disconnections that motivate our experimental program.

---

## 2. Interacting Particle Systems on the Unit Sphere $\mathbb{S}^{d-1}$

### 2.1 Continuous-Time Self-Attention (SA) and Unnormalized SA (USA) Dynamics

Geshkovski, Letrouit, Polyanskiy, and Rigollet (2023, `arXiv:2305.05465`; 2023/2025, `arXiv:2312.10794`; see also Rigollet, 2025/2026, `arXiv:2512.01868`) model $n$ tokens $x_1(t), \dots, x_n(t) \in \mathbb{S}^{d-1}$ evolving over continuous depth $t \ge 0$ under idealized residual self-attention followed by spherical normalization. Let $P_x(y) = y - \langle x, y \rangle x$ denote the orthogonal projection of $y \in \mathbb{R}^d$ onto the tangent space $T_x \mathbb{S}^{d-1}$. The continuous-time **Self-Attention (SA)** ODE is:

$$\dot{x}_i(t) = P_{x_i(t)} \!\left( \frac{1}{Z_{\beta, i}(t)} \sum_{j=1}^n e^{\beta \langle Q x_i(t), K x_j(t) \rangle} V x_j(t) \right), \qquad Z_{\beta, i}(t) = \sum_{j=1}^n e^{\beta \langle Q x_i(t), K x_j(t) \rangle},$$

where $Q, K, V \in \mathbb{R}^{d \times d}$ are query, key, and value matrices and $\beta > 0$ is the inverse temperature (absorbing the standard $1/\sqrt{d_k}$ scaling and query/key norms). Because $P_{x_i}$ projects the velocity onto $T_{x_i}\mathbb{S}^{d-1}$, the norm $\|x_i(t)\|_2 = 1$ is exactly conserved along trajectories, abstracting Post-LayerNorm / RMSNorm.

When $Q^\top K = V = I_d$, the system admits a clean variational interpretation. Replacing the token-dependent partition function $Z_{\beta, i}(t)$ with the uniform normalization $n$ yields the **Unnormalized Self-Attention (USA)** system, which is an exact Wasserstein gradient flow on $\mathcal{P}(\mathbb{S}^{d-1})$ of the interaction energy:

$$E_\beta(\mu) = \frac{1}{2\beta} \iint_{\mathbb{S}^{d-1} \times \mathbb{S}^{d-1}} e^{\beta \langle x, y \rangle} \, d\mu(x)\, d\mu(y).$$

For the true softmax-normalized SA system, the flow is a weighted (Hessian-type) gradient ascent on the same interaction energy $E_\beta$. In dimension $d=2$, the SA dynamics reduce to a generalized Kuramoto model of coupled oscillators on $\mathbb{S}^1$; in the large-$\beta$ limit, the mean-field PDE behaves like a reverse heat equation, signaling sharp concentration. For $V = I_d$ and $Q^\top K = I_d$, Geshkovski et al. (`arXiv:2305.05465`, `arXiv:2312.10794`) prove that for almost every initial configuration on $\mathbb{S}^{d-1}$, all tokens asymptotically collapse to a **single cluster**: $\lim_{t\to\infty} \langle x_i(t), x_j(t) \rangle = 1$ for all $i, j$. By contrast, when $V = -I_d$, particles repel and spread uniformly across the sphere, while general symmetric $V$ produces spectral-regime-dependent clustering governed by the sign of $\lambda_{\max}(V)$.

### 2.2 Dynamic Metastability, Mode Selection, and Multistability

If pure self-attention with $V = I_d$ asymptotically collapses to a single point, why do finite-depth Transformers retain rich multi-cluster representations? Geshkovski, Koubbi, Polyanskiy, and Rigollet (2024, `arXiv:2410.06833`) resolve this paradox by proving **dynamic metastability** via an Otto–Reznikoff slow-motion argument: near any $k$-cluster state ($k > 1$) whose centers are well separated on $\mathbb{S}^{d-1}$, the energy gradient is exponentially small in $\beta$,

$$\|\nabla E_\beta(\mu)\| \le \delta \sim e^{-c\beta},$$

forcing the trajectory to linger on a $k$-cluster plateau for an exponentially long metastable lifetime $T_{\mathrm{meta}} \sim e^{c\beta}$ before undergoing abrupt pairwise coarsening ($k \to k-1 \to \dots \to 1$ in a staircase profile). Thus, higher $\beta$ *slows down* the final collapse to a single cluster by trapping tokens in long-lived multi-cluster configurations.

Complementing this nonlinear slow-motion analysis, Bruno, Pasqualotto, and Agazzi (2025, `arXiv:2410.23228`) study the mean-field PDE perturbatively around the uniform distribution on $\mathbb{S}^{d-1}$ and show that the number of emerging metastable clusters is selected as a function of $\beta$ by maximizing rescaled Gegenbauer polynomials. Beyond single-cluster consensus, a dynamical-systems classification linking single-head SA to multi-agent Oja flows (`arXiv:2511.11553`) catalogs four equilibrium classes: consensus, bipartite consensus, clustering, and polygonal equilibria.

### 2.3 Normalization Placement and Discrete-Time Overlap Gaps

Real Transformers evolve in discrete depth $\ell = 1, \dots, L$ and differ substantially in where normalization is placed. Karagodin, Ge, Polyanskiy, and Rigollet (2025, `arXiv:2510.22026`) analyze Post-LN, Pre-LN, Mix-LN, Peri-LN, and hyperspherical nGPT within the $\mathbb{S}^{d-1}$ particle framework, showing that normalization placement acts as **speed regulation** on the continuous-time dynamics: in Pre-LN, growing residual norms $\|x^{(\ell)}\|$ shrink the effective step size as $\Delta t_\ell \propto 1 / \|x^{(\ell)}\|$, slowing late-layer angular evolution, whereas Peri-LN provides particularly effective speed control.

In discrete time, Gao, Yang, and Chen (2026, `arXiv:2608.08922`) analyze normalized self-attention $X(t+1) = \mathcal{N}[(1-\gamma)X(t) + \gamma A(X(t))X(t)]$ and identify an **overlap gap** that cleanly separates *macroscopic geometric clustering* (where the attention inverse participation ratio $Y_A = O(1/N)$ remains diffuse across tokens in a cluster) from *dynamical condensation* ($Y_A = O(1)$, where attention concentrates onto $O(1)$ keys). Sweeping $\beta$ produces three distinct regimes:
1. **Diffuse Rank Collapse** (low $\beta$): tokens rapidly align geometrically while attention weights stay diffuse.
2. **Macroscopic-Clustered Condensed** (intermediate $\beta$): tokens form well-separated geometric clusters with concentrated attention.
3. **Fragmented Condensed** (high $\beta$): attention freezes onto isolated keys, halting geometric merging so tokens remain high-rank.

---

## 3. Causal Self-Attention: Token-1 Anchoring, Two-Clustering, and Equilibria

### 3.1 Causal Masking and Exact Token-1 Anchoring

Autoregressive language models restrict attention to the causal lower triangle $j \le i$. Karagodin, Polyanskiy, and Rigollet (2024, `arXiv:2411.04990`) formulate the **Causal Self-Attention (CSA)** ODE by replacing $\sum_{j=1}^n$ with $\sum_{j=1}^i$:

$$\dot{x}_i(t) = P_{x_i(t)} \!\left( \frac{1}{Z_{\beta, i}^{\mathrm{causal}}(t)} \sum_{j=1}^i e^{\beta \langle Q x_i(t), K x_j(t) \rangle} V x_j(t) \right), \qquad Z_{\beta, i}^{\mathrm{causal}}(t) = \sum_{j=1}^i e^{\beta \langle Q x_i(t), K x_j(t) \rangle}.$$

Causal masking breaks both particle exchangeability and the gradient-flow structure of bidirectional SA. Crucially, the first token ($i=1$) attends solely to itself:

$$\dot{x}_1(t) = P_{x_1(t)}(V x_1(t)).$$

When $V = I_d$, $P_{x_1}(x_1) = x_1 - \|x_1\|_2^2 x_1 = 0$, so $\dot{x}_1(t) \equiv 0$: **token 1 is an exact, immovable anchor** on $\mathbb{S}^{d-1}$. Karagodin et al. (`arXiv:2411.04990`) prove that for $V = I_d$ and *arbitrary* $Q, K$ matrices, almost every initial configuration collapses asymptotically to the initial position of token 1:

$$\lim_{t \to \infty} x_i(t) = x_1(0) \qquad \forall i \in \{1, \dots, n\}.$$

During the transient approach to $x_1(0)$ at large $\beta$, causal masking creates a distinctive **1D Rényi parking problem** metastability: earlier tokens act as strong or weak "Rényi centers" that temporarily capture subsequent tokens within their angular basin before eventually merging backward toward token 1.

### 3.2 Two-Clustering ($\pm \xi_{\max}$) and the Moving Hill

What happens when $V \ne I_d$? Karagodin et al. (`arXiv:2411.04990`, Conjecture 1) conjectured that for general symmetric $V$, causal SA drives tokens into a two-cluster configuration supported on the antipodal leading-eigenvector pair $\{-\xi_{\max}, +\xi_{\max}\}$. Nguyen, Pham, Do et al. (2026, `arXiv:2611.18088`) partially resolve this conjecture even for time-varying matrices $Q(t), K(t), V(t)$:
- When $\lambda_{\max}(V) > 0$, two-clustering onto $\{-\xi_{\max}, +\xi_{\max}\}$ holds under mild regularity conditions.
- When $\lambda_{\max}(V) \le 0$, two-clustering is **generally false** (negative eigenvalues induce repulsion and prevent antipodal collapse).

To explain intermediate-depth metastability in this regime, Nguyen et al. (`arXiv:2611.18088`) perform a 2D dimension reduction yielding a scalar **"moving hill" ODE**:

$$x'(t) = (1 - x^2)(x - r(t)),$$

where $r(t)$ is the time-varying separatrix induced by causal coupling to preceding tokens. When $r(t)$ moves rapidly, it can trap interior metastable clusters away from the poles $\pm 1$, providing a causal mechanism for multi-cluster retention at finite depth.

### 3.3 Attention Masks and Arbitrary-Rank Equilibria with LayerNorm

Complementing the continuous-time analysis, Wu, Ajorlou, Wang, Jegelka, and Jadbabaie (2024, `arXiv:2405.18781`) prove that masked/causal attention *without* LayerNorm collapses exponentially fast to rank 1 (with sparser masks slowing the convergence rate). However, they also construct an explicit counterexample showing that **self-attention combined with LayerNorm and a suitable value matrix $V$ supports equilibria of any rank from $1$ to full rank $d$**. This result is a vital caution against assuming that causal masking inevitably forces rank-1 collapse in trained Transformers.

---

## 4. Inverse-Temperature $\beta$ Phase Transitions: Rank Collapse vs. Entropy Collapse

In practical SDPA, $\mathrm{Attn}(Q, K, V) = \mathrm{softmax}(\beta_{\mathrm{eff}} \tilde{Q}\tilde{K}^\top) V$, the effective inverse temperature $\beta_{\mathrm{eff}}$ is not fixed at $1/\sqrt{d_k}$; rather, it scales with the learned query and key operator norms, $\beta_{\mathrm{eff}} \propto \|W_Q\|\|W_K\| / \sqrt{d_k}$ (measured empirically via the pre-softmax logit standard deviation $\mathrm{Std}_{i, j \le i}(q_i^\top k_j / \sqrt{d_k})$ and max logit). Understanding how $\beta_{\mathrm{eff}}$ controls the geometry of both attention maps and token representations requires distinguishing two fundamentally different failure modes: **rank collapse** and **entropy collapse**.

### 4.1 Depth and Width Rank Collapse vs. Order–Chaos Transitions

Early theory established that pure self-attention without skip connections or MLPs loses rank **doubly exponentially with depth** (Dong, Cordonnier, & Loukas, 2021, `arXiv:2103.03404`). Noci et al. (2022, `arXiv:2206.03126`) connected initialization rank collapse to vanishing gradients of $W_Q, W_K$ under near-uniform attention and showed that $1/\sqrt{L}$ residual scaling mitigates this degeneration. More recently, Nait Saada, Naderi, and Tanner (2025, `arXiv:2410.07799`) proved **rank collapse in width** (sequence length $T \to \infty$): the Perron–Frobenius outlier $\lambda_1 = 1$ of the attention matrix separates from an $O(T^{-1/2})$ spectral bulk, driving the stable rank $\mathrm{sr}(\Sigma_\ell)$ of layer-$\ell$ representations to $1$ at rate $|\mathrm{sr}(\Sigma_1) - 1| = O(T^{-3})$ and $|\mathrm{sr}(\Sigma_\ell) - 1| = O(T^{1 - 4\ell})$; subtracting the rank-1 mean $\frac{1}{T}\mathbf{1}\mathbf{1}^\top$ restores linear stable-rank scaling. Incorporating MLPs, residuals, and LayerNorm at initialization, Cowsik, Nebabu, Qi, and Ganguli (2024/2025, `arXiv:2403.02579`) derive exact norm $q/d$ and cosine $p/q$ recursions, identifying an **order–chaos phase transition** (rank-1 line vs. regular $n$-simplex) governed by two Lyapunov exponents that predict final trainability and test loss.

### 4.2 The Random Energy Model (REM) Transition and Long-Context $\log n$ Scaling

Zhai et al. (2023, `arXiv:2303.06296`) empirically diagnosed **attention entropy collapse**: unbounded growth of $\|W_Q\|, \|W_K\|$ drives $\beta_{\mathrm{eff}} \uparrow$, collapsing attention rows onto single keys, spiking Hessian sharpness, and destabilizing training—which they cured via spectral reparameterization ($\sigma$Reparam, enabling even SGD/LARS training).

Giorlandino and Goldt (2026, `arXiv:2505.24333`) provide an exact statistical-mechanics explanation via the **Random Energy Model (REM)**, proving a sharp phase transition at a critical inverse temperature $\beta_c$:
- **Spread Phase ($\beta < \beta_c$)**: The attention inverse participation ratio vanishes ($Y_q \to 0$), attention is diffuse across tokens, and pure attention suffers **rank collapse**—a failure mode that *can* be escaped by residual skip connections.
- **Localized Phase ($\beta > \beta_c$)**: $Y_q > 0$, and attention undergoes **entropy collapse** onto $O(1)$ random keys—a frozen, localized regime that is *unrecoverable* even with skip connections.

As sequence length $n$ grows, the critical temperature itself scales with context length. Chen, Lin, Polyanskiy, and Rigollet (2026, `arXiv:2510.05554`) prove a **long-context phase transition** at $\beta_n \asymp \log n$: when $\beta_n \ll \log n$, attention suffers rank collapse in width; when $\beta_n \gg \log n$, attention degenerates to an identity/one-hot selector. This rigorously justifies logarithmic temperature scaling methods such as YaRN and Qwen LogN scaling. A subsequent **Unified Gap-Counting Theory** (`arXiv:2605.12697`) generalizes this scaling via a deterministic upper-tail gap-counting function $N_n(t)$ with accumulation scale $\Lambda_n$, unifying $(\log n)^{1/2}$, $\log n$, and $(\log n)^2$ regimes under the optimal schedule $\beta_n \asymp (\log n)^{\xi_\Lambda}$.

Finally, trained multi-layer LLMs violate the autonomous (time-homogeneous) ODE assumption: empirical analysis of adjacent-layer updates (`arXiv:2609.07876`) reveals systematic **negative-cosine correction and cancellation** between consecutive layers, allowing deep networks to regulate representation geometry actively rather than drifting monotonically toward a single fixed point.

---

## 5. Empirical Attention Sinks, NOP vs. Broadcast Disambiguation, and General Sinks

### 5.1 From First-Token Sinks to Secondary and General Sinks

Xiao, Tian, Chen, Han, and Lewis (2024, `arXiv:2309.17453`) coined the term **attention sink** after observing that autoregressive LLMs allocate disproportionate attention mass to the first few tokens (especially position 0 / BOS), regardless of semantic relevance; retaining just 4 initial sink tokens (StreamingLLM) stabilizes sliding-window inference over 4M+ tokens, and inserting a dedicated placeholder sink token stabilizes pretraining. Earlier, Miller (2023) argued that standard softmax ($\sum_j \alpha_{ij} = 1$) is "off-by-one" because it forces every head to spend 100% of its probability mass even when no key matches the query, proposing `softmax1` (adding $+1$ to the denominator), while Bondarenko et al. (2023, `arXiv:2306.12929`) linked quantization outliers to attention heads attempting to perform a "no-op" and introduced clipped softmax and gated attention.

Subsequent mechanistic work expanded the picture well beyond position 0 (see the 180+-paper survey by Su et al., 2026, `arXiv:2604.10098`):
- **Spectral Dark Subspace**: Cancedda (2024, `arXiv:2402.09221`) showed via SVD of the unembedding matrix that token 0's norm concentrates in a low-singular-value "U-Dark" subspace (the bottom ~5% of singular values) that carries the attention sink without corrupting next-token logits.
- **Massive Activations (MAs)**: Sun, Chen, Kolter, and Liu (2024, `arXiv:2402.17762`) identified extreme activation spikes ($\le 4$ out of $40{,}000$ entries with magnitude $>100$ and $\gtrsim 10^3\times$ median) localized on BOS and delimiter tokens (`.`, `\n`); they emerge in early layers, persist through mid-depth, vanish near the output, and act as fixed biases.
- **Hidden and Secondary Sinks**: Yu et al. (2024, `arXiv:2406.15765`) uncovered "hidden" non-BOS attention sinks on punctuation and delimiters in middle layers, showing that suppressing them via Attention Calibration (ACT) boosts Llama-30B accuracy by up to $+7.30\%$. Wong et al. (2025/2026, `arXiv:2512.22213`) demonstrated across 11 model families that middle-layer MLPs map uninformative tokens into the BOS sink direction, creating **secondary attention sinks** whose $\ell_2$-norm predicts sink score and lifetime even as the primary BOS sink weakens.
- **Emergence in Training**: Gu et al. (2025, `arXiv:2410.10781`) established that attention sinks are absent at initialization and emerge after ~1k–2k optimization steps; larger learning rates and weight decay amplify sinks, sinks persist without positional embeddings (NoPE) and act as key biases with tiny $\|v_1\|$, and sinks vanish under unnormalized sigmoid attention. Guo et al. (2024, `arXiv:2410.13835`) characterized **active–dormant attention heads**, showing mutual reinforcement between attention sinks, value-state drains (near-zero $\|v_0\|$), and residual peaks.

### 5.2 Mechanistic Bifurcation: Adaptive NOP vs. Broadcast (Catch–Tag–Release) Sinks

Crucially, not all vertical attention stripes perform the same dynamical operation. Quantifying a sink token $s$ by its first-token mass $\mathrm{Sink}_1^{(\ell, h)} = \frac{1}{T}\sum_{i=1}^T \alpha_{i,1}^{(\ell,h)}$ (or causal-exposure normalized column mass $c_j = \frac{1}{T-j+1}\sum_{i=j}^T \alpha_{i,j}$) is insufficient without examining the **value vector** $v_s$. Define the **Sink Value-Norm Ratio**:

$$\rho_V^{(\ell, h)}(s) = \frac{\|v_s^{(\ell, h)}\|_2}{\mathrm{median}_{j}\, \|v_j^{(\ell, h)}\|_2}.$$

Fesser et al. (2026, `arXiv:2606.08105`) disambiguate vertical-stripe sinks into two distinct classes:
1. **Adaptive NOP Sinks ($\rho_V \ll 1$)**: The sink token carries a near-zero value vector, so attending to it suppresses the attention head's residual update ($\|\alpha_{i,s} W_O v_s\| \approx 0$). Barbero et al. (2024, `arXiv:2406.04267`; 2025, `arXiv:2504.02732`) prove (Proposition 3.1) that rank collapse implies representational collapse and show that a NOP BOS sink acts as a learned damping mechanism shrinking off-diagonal token-to-token Jacobians $\|\partial x_i^{(L)} / \partial x_j^{(0)}\|$ to prevent **over-mixing** and **over-squashing**.
2. **Broadcast / Catch–Tag–Release Sinks ($\rho_V \gtrsim 1$)**: The sink token carries a non-negligible value vector and broadcasts a shared directional "tag" into every attending token's residual stream, lowering output rank and inducing token clustering in deeper layers (Zhang, Khan, & Papyan, 2025, `arXiv:2502.00919`).

Fesser et al. (`arXiv:2606.08105`) further show that architectural interventions affect these two classes differently: post-SDPA gating eliminates NOP sinks while *increasing* broadcast sinks, whereas register tokens relocate both. Related geometric and mitigation studies show that sinks can act as positional-encoding-governed reference frames (Ruscio, Nanni, & Silvestri, 2025, `arXiv:2508.02546`), that rectified softmax (`softpick`) eliminates both sinks and MAs (Zuhri, Fuadi, & Aji, 2025/2026, `arXiv:2504.20966`, with initialization subtleties in `arXiv:2610.05488`), and that head-specific sigmoid gating after SDPA eliminates attention sinks and MAs while improving long-context stability at 80B scale (Qiu et al., 2025, `arXiv:2505.06708`).

### 5.3 Backward-Pass Gradient Sinks and Pre-Sink Spectral Reorganization

Recent 2026 analyses reveal that sinks are coupled to backward-pass and hidden-state geometry as well. Qiu et al. (2026, `arXiv:2601.22966`) unify attention sinks (via softmax) and **residual sinks** (via RMSNorm with tiny learned scale $\lambda \approx 0.004$) as outlier-driven rescaling mechanisms with suppressed direct output contribution. Chen et al. (2026, `arXiv:2603.17771`) uncover the backward-pass loop: causal attention sinks create **gradient sinks** on token 0 (where the value-path gradient dominates the key-path gradient), and the Pre-LN RMSNorm Jacobian ($\sim 1/\|x\|$) induces massive activations on token 0 as adaptive gradient regulators; applying `V-scale` suppresses MAs while preserving attention sinks. Finally, Yang and Song (2026, `arXiv:2610.16745`) demonstrate that prompt-specific spectral reorganization of hidden-state singular values precedes sink formation by 2–3 layers, and perturbing only post-layer singular values causally modulates next-layer position-0 QK preference.

---

## 6. Residual-Stream Clustering, the Key-Clustering Entropy Law, and Compression Valleys

A central question motivating our project is whether **residual-stream clustering** is more closely related to particle-system theory than attention sinks are—and whether naive measurements conflate the two.

### 6.1 Anisotropy and the Key-Clustering $\to$ Entropy-Increase Law

Since Ethayarajh (2019, `arXiv:1909.00512`), it has been known that contextual Transformer representations occupy a narrow cone with high pairwise cosine similarity (anisotropy), a phenomenon later shown to occur across text, vision, and audio—and even in untrained Transformer blocks, correlating with attention sharpness (Godey, Castagné, de la Clergerie, & Sagot, 2024, `arXiv:2401.12143`).

However, an Anonymous TMLR 2026 study (*"Token Clustering in Transformers: Measurement, Entropy Collapse and Repulsion"*, OpenReview `slqGRnLpRs`) demonstrates that **attention-entropy collapse**, **non-BOS unit-sphere token clustering**, and **output mode collapse** are mathematically distinct—and can even point in opposite directions. Specifically, they prove a clean **Key-Clustering Entropy Law**: if keys $k_1, \dots, k_m$ cluster tightly around a common direction $k^*$, then for any query $q$, the pre-softmax logits $\beta \langle q, k_j \rangle \approx \beta \langle q, k^* \rangle$ equalize across $j$, driving attention entropy **up** toward the uniform maximum $\log m$ rather than down! Conversely, an attention sink drives entropy *down* by isolating a single key (e.g., BOS) with a large positive logit bias. Across 141 checkpoints of 6 open-weight models (including OLMo-1, OLMo-2, and Pythia), they find that attention entropy drops early in training without non-BOS spherical token clustering, and that apparent raw effective-rank drops are largely BOS massive-activation artifacts.

### 6.2 Compression Valleys and the BOS Massive-Norm Artifact

Skean et al. (2025, `arXiv:2502.02013`) documented **compression valleys**—sharp mid-layer drops in matrix-based representation entropy and effective rank $\mathrm{eRank}(X)$—across LLMs. Queipo-de-Llano, Arroyo, Barbero, Dong, Bronstein, and Shwartz-Ziv (2026, `arXiv:2510.06477`) connect these valleys directly to BOS massive activations in their **Theorem 1**: when $\|x_0\|_2 \gg \|x_{i>0}\|_2$, the Gram matrix $X^\top X = x_0 x_0^\top + \sum_{i>0} x_i x_i^\top$ develops a dominant rank-1 spike of magnitude $\|x_0\|_2^2$, forcing $\mathrm{eRank}(X) \to 1$ even if the non-BOS unit vectors $\{x_i / \|x_i\|_2\}_{i>0}$ are mutually orthogonal! They synthesize this into a three-phase **Mix–Compress–Refine** depth theory (verified from 410M to 120B parameters). Consistently, Sun, Canziani, LeCun, and Zhu (2026, `arXiv:2603.05498`) decouple MAs ("spikes", a rise–plateau–fall residual property) from attention sinks (head routing), showing their co-occurrence is a Pre-LN architectural artifact.

Consequently, any rigorous empirical test of particle-system clustering in LLMs *must* decouple raw $\mathrm{eRank}(H)$ from non-BOS $\mathrm{eRank}(H_{j>0})$ and non-BOS unit-sphere cosine similarity $\overline{\cos}(H_{j>0})$.

---

## 7. Optimizer Geometry, Normalization Placement, and Open-Weight Ecosystems

### 7.1 Optimizer Dependence: AdamW, SGD, Muon, and AdamH

Idealized ODE/PDE theories treat $Q, K, V$ as fixed matrices, ignoring that trained weights are sculpted by the optimizer:
- **AdamW & Outlier Channels**: He et al. (2024, `arXiv:2405.19279`) showed that Adam/AdamW's diagonal coordinate-wise adaptive learning rates paired with Pre-LN generate axis-aligned outlier features with $10^2$–$10^4\times$ higher activation kurtosis than an Outlier-Protected block trained with SOAP. Kaul et al. (2024, `arXiv:2410.17174`) confirmed this mechanism: replacing Adam with **OrthoAdam** drops hidden-state kurtosis from $1657$ to $3.1$ (Gaussian), and pairing it with `softmax-1` drops first-token attention from $65\%$ to $3.3\%$. Meanwhile, Gu et al. (2025, `arXiv:2410.10781`) found that larger weight decay amplifies sinks in AdamW.
- **SGD**: Both Gu et al. (`arXiv:2410.10781`) and Guo et al. (`arXiv:2410.13835`) observed that training with **SGD** eliminates massive activations and extreme residual peaks, yet attention sinks can still persist—further decoupling MAs from sinks.
- **Muon (Spectral Orthogonalization)**: Muon applies Newton–Schulz orthogonalization to 2D weight-matrix momentum updates, flattening singular-value updates across spectral directions. At frontier scale, the **Kimi K2 Technical Report** (2025, `arXiv:2507.20534`; see also related Muon spectral analyses `arXiv:2506.15054`, `arXiv:2605.24770`) reported that Muon can trigger severe attention logit explosion (max logits $>1000$, runaway $\beta_{\mathrm{eff}}$), requiring **MuonClip / QK-Clip** ($\tau = 100$) to bound query-key norms.
- **AdamH (Hyperball / Frobenius-Sphere Normalization)**: Used in Stanford CRFM's **Marin / Delphi** models, AdamH projects 2D hidden weight matrices onto a fixed Frobenius sphere at every step (with zero weight decay on normalized matrices), strictly bounding $\|W_Q\|_F$ and $\|W_K\|_F$ throughout training.

### 7.2 QK-Norm, Normalization Placement, and Open-Weight Testbeds (OLMo vs. Marin)

Query-Key Normalization (**QK-Norm**; Henry et al., 2020, `arXiv:2010.04245`; Dehghani et al., 2023, `arXiv:2302.05442`) normalizes $q_i$ and $k_j$ before taking dot products, explicitly capping $\beta_{\mathrm{eff}}$ and preventing attention entropy collapse at scale. Hybrid normalization placements such as **HybridNorm** (`arXiv:2503.04598`) and **Post-sublayer RMSNorm** further bound per-layer residual injections. Yet QK-Norm introduces a subtle trade-off: in a controlled 26-model 7B study (OlmPool), Bertsch et al. (2026, `arXiv:2608.10296`) showed that while QK-Norm caps $\beta_{\mathrm{eff}}$, raises attention entropy, and weakens sinks, it can degrade long-context retrieval (by up to $26.5$ points / $47\%$ on HELMET 32K).

Two open-weight ecosystems provide ideal natural experiments for these architectural and optimizer axes:
- **OLMo 1 vs. OLMo 2**: **OLMo-1B** (Groeneveld et al., 2024, `arXiv:2402.00838`; `allenai/OLMo-1B-hf`) uses non-parametric Pre-LN, RoPE, SwiGLU, MHA, no QK-Norm, and AdamW. **OLMo-2-0425-1B** (OLMo Team, 2025, `arXiv:2501.00656`; `allenai/OLMo-2-0425-1B` and `allenai/OLMo-2-0425-1B-early-training`) switches to **Post-sublayer RMSNorm** ($x + \mathrm{RMSNorm}(f(x))$), **QK-Norm** (RMSNorm), and Z-Loss ($10^{-5}$) with AdamW—providing a direct controlled contrast on normalization placement and QK-Norm at 1B scale.
- **Marin / Delphi-157M**: Stanford CRFM's `marin-community/delphi-{3e18,9e18,2e19}-157Mparams-*` (6L/512d/4H Qwen3 architecture) combines **Pre-RMSNorm**, RoPE ($\theta = 5\times 10^5$), **QK-Norm**, and **AdamH** across three compute/token budgets (4.3B, 12.9B, 25.8B tokens), while larger Marin runs (`marin-community/marin-32b-base`) even transition across AdamW $\to$ Muon $\to$ QK-Norm phases. Comparing Marin Delphi (Pre-RMSNorm + QK-Norm + AdamH) against Pythia-70M (Pre-LN + no QK-Norm + AdamW) and OLMo-2 (Post-RMSNorm + QK-Norm + AdamW) allows us to isolate whether bounded $\beta_{\mathrm{eff}}$ alone suppresses BOS sinks or whether Post-RMSNorm plays the decisive role.

---

## 8. Synthesis: Theory vs. Empirical LLM Phenomena

| Theoretical Concept / Prediction | Key Verified Sources | Empirical LLM Counterpart & Status |
|---|---|---|
| Causal token-1 immovable anchor ($\dot{x}_1 = 0$ for $V=I_d$) | Karagodin et al. (`2411.04990`) | **Partial / Mechanistically Inverted**: Position-0 BOS sinks emerge in Pre-LN/Pre-RMSNorm LLMs, but via tiny $\|v_0\|$ (**NOP**), *not* $V=I_d$ attraction (`2410.10781`, `2504.02732`, `2606.08105`). |
| Two-clustering along $\pm\xi_{\max}$ ($\lambda_{\max}(V)>0$) vs. repulsion ($\lambda_{\max}(V)\le 0$) | Karagodin et al. (`2411.04990`), Nguyen et al. (`2611.18088`) | **Weak / Modulated**: Trained LLMs have multi-head $W_O W_V$, MLPs, and negative-cosine adjacent-layer corrections (`2609.07876`), yielding modest $W_{OV}$ alignment rather than global $\pm\xi_{\max}$ collapse. |
| REM $\beta$ phase transition: $\beta<\beta_c$ rank collapse vs. $\beta>\beta_c$ entropy collapse | Giorlandino & Goldt (`2505.24333`), Chen et al. (`2510.05554`), Gao et al. (`2608.08922`) | **Confirmed for Attention Sharpness, Decoupled for Residual Rank**: $\beta_{\mathrm{eff}}$ tightly controls attention entropy/IPR, while residual skips, MLPs, and NOP sinks shield non-BOS effective rank. |
| Key-clustering $\to$ attention-entropy **increase** | Anonymous TMLR 2026 (`slqGRnLpRs`) | **Confirmed**: Geometric clustering of keys equalizes logits and raises entropy, opposite to attention sinks (key bias) which lower entropy. |
| Massive BOS norm $\implies$ raw $\mathrm{eRank}$ compression valley | Queipo-de-Llano et al. (`2510.06477`), Sun et al. (`2402.17762`, `2603.05498`) | **Confirmed**: Raw $\mathrm{eRank}(H)$ drops sharply with $\|h_0\|/\mathrm{median}\|h_{j>0}\|$ even when non-BOS $\mathrm{eRank}(H_{j>0})$ remains high. |
| Optimizer & Norm control of $\beta_{\mathrm{eff}}$, kurtosis, and sinks | He et al. (`2405.19279`), Kaul et al. (`2410.17174`), Kimi K2 (`2507.20534`), OLMo 2 (`2501.00656`), Bertsch et al. (`2608.10296`) | **Nuanced / Architecture-Dependent**: AdamH & QK-Norm cap $\beta_{\mathrm{eff}}$, yet Pre-RMSNorm + QK-Norm + AdamH (Marin) retains BOS NOP sinks whereas Post-RMSNorm + QK-Norm (OLMo-2) suppresses BOS sinks and shifts mass to secondary non-BOS sinks. |

---

## References

1. Geshkovski, B., Letrouit, C., Polyanskiy, Y., & Rigollet, P. (2023). *The emergence of clusters in self-attention dynamics*. NeurIPS 2023, `arXiv:2305.05465`.
2. Geshkovski, B., Letrouit, C., Polyanskiy, Y., & Rigollet, P. (2023/2025). *A mathematical perspective on Transformers*. Bulletin of the AMS (v5, Aug 2025), `arXiv:2312.10794`.
3. Geshkovski, B., Koubbi, H., Polyanskiy, Y., & Rigollet, P. (2024). *Dynamic metastability in the self-attention model*. `arXiv:2410.06833`.
4. Rigollet, P. (2025/2026). *The Mean-Field Dynamics of Transformers*. SIAM Review, `arXiv:2512.01868`.
5. *Multistability of Self-Attention Dynamics in Transformers* (2026). IEEE TAC 2026, `arXiv:2511.11553`.
6. Bruno, G., Pasqualotto, F., & Agazzi, A. (2025). *Emergence of meta-stable clustering in mean-field transformer models*. ICLR 2025, `arXiv:2410.23228`.
7. Karagodin, N., Ge, Y., Polyanskiy, Y., & Rigollet, P. (2025). *Normalization in Attention Dynamics*. NeurIPS 2025, `arXiv:2510.22026`.
8. Gao, Yang, & Chen (2026). *Clustered Attractor Manifolds and Dynamical Condensation in Self-Attention*. `arXiv:2608.08922`.
9. Karagodin, N., Polyanskiy, Y., & Rigollet, P. (2024). *Clustering in Causal Attention Masking*. NeurIPS 2024, `arXiv:2411.04990`.
10. Nguyen, Pham, Do et al. (2026). *Two-Clustering Regime of Token Dynamics in Causal Attention*. `arXiv:2611.18088`.
11. Wu, X., Ajorlou, A., Wang, Z., Jegelka, S., & Jadbabaie, A. (2024). *On the Role of Attention Masks and LayerNorm in Transformers*. NeurIPS 2024, `arXiv:2405.18781`.
12. Dong, Y., Cordonnier, J.-B., & Loukas, A. (2021). *Attention is Not All You Need: Pure Attention Loses Rank Doubly Exponentially with Depth*. ICML 2021, `arXiv:2103.03404`.
13. Noci, L., Anagnostidis, S., Biggio, L., Orvieto, A., Singh, S. P., & Lucchi, A. (2022). *Signal Propagation in Transformers: Theoretical Perspectives and the Role of Rank Collapse*. NeurIPS 2022, `arXiv:2206.03126`.
14. Nait Saada, J., Naderi, A., & Tanner, J. (2025). *Mind the Gap: a Spectral Analysis of Rank Collapse and Signal Propagation in Attention Layers*. ICML 2025, `arXiv:2410.07799`.
15. Cowsik, A., Nebabu, T., Qi, X.-L., & Ganguli, S. (2024/2025). *Geometric Dynamics of Signal Propagation Predict Trainability of Transformers*. Physical Review E 2025, `arXiv:2403.02579`.
16. Barbero, F., Banino, A., et al. (2024). Information over-squashing and over-mixing in causal Transformers. NeurIPS 2024, `arXiv:2406.04267`.
17. Barbero, F., Arroyo, Á., Gu, X., Perivolaropoulos, C., Bronstein, M., Veličković, P., & Pascanu, R. (2025). *Why do LLMs attend to the first token?* `arXiv:2504.02732`.
18. Zhai et al. (2023). Attention entropy collapse and $\sigma$Reparam. ICML 2023, `arXiv:2303.06296`.
19. Giorlandino & Goldt (2026). Random Energy Model phase transition in attention. ICLR 2026, `arXiv:2505.24333`.
20. Chen, Lin, Polyanskiy, & Rigollet (2026). Long-context critical $\beta_n \asymp \log n$ scaling. ICLR 2026, `arXiv:2510.05554`.
21. Unified Gap-Counting Theory for long-context $\beta_n$ scaling (2026). `arXiv:2605.12697`.
22. Adjacent-layer negative-cosine correction in trained LLMs (2026). `arXiv:2609.07876`.
23. Ethayarajh, K. (2019). Contextual representation anisotropy. EMNLP 2019, `arXiv:1909.00512`.
24. Godey, N., Castagné, É., de la Clergerie, É., & Sagot, B. (2024). Anisotropy across modalities and untrained Transformer blocks. EACL 2024, `arXiv:2401.12143`.
25. Anonymous (2026). *Token Clustering in Transformers: Measurement, Entropy Collapse and Repulsion*. TMLR Preprint, OpenReview `slqGRnLpRs`.
26. Skean et al. (2025). Compression valleys in LLMs. ICML 2025 Oral, `arXiv:2502.02013`.
27. Queipo-de-Llano, E., Arroyo, Á., Barbero, F., Dong, X., Bronstein, M. M., & Shwartz-Ziv, R. (2026). *Attention Sinks and Compression Valleys in LLMs are Two Sides of the Same Coin*. ICLR 2026, `arXiv:2510.06477`.
28. Xiao, G., Tian, Y., Chen, B., Han, S., & Lewis, M. (2024). *Efficient Streaming Language Models with Attention Sinks*. ICLR 2024, `arXiv:2309.17453`.
29. Bondarenko, Y., et al. (2023). *Quantizable Transformers: Removing Outliers by Helping Attention Heads Do Nothing*. NeurIPS 2023, `arXiv:2306.12929`.
30. Miller, E. (2023). *Attention Is Off By One*. Blog (`evanmiller.org/attention-is-off-by-one.html`).
31. Cancedda, N. (2024). *Spectral Filters, Dark Signals, and Attention Sinks*. ACL 2024, `arXiv:2402.09221`.
32. Sun, M., Chen, X., Kolter, J. Z., & Liu, Z. (2024). *Massive Activations in Large Language Models*. COLM 2024, `arXiv:2402.17762`.
33. Yu, Z., Wang, Z., Fu, Y., Shi, H., Shaikh, K., & Lin, Y. C. (2024). *Unveiling and Harnessing Hidden Attention Sinks: Enhancing Large Language Models without Training through Attention Calibration*. ICML 2024, `arXiv:2406.15765`.
34. Gu, X., Pang, T., Du, C., Liu, Q., Zhang, F., Du, C., Wang, Y., & Lin, M. (2025). *When Attention Sink Emerges in Language Models: An Empirical View*. ICLR 2025, `arXiv:2410.10781`.
35. Guo, T., et al. (2024). *Active-Dormant Attention Heads: Mechanistically Demystifying Extreme-Token Phenomena in LLMs*. `arXiv:2410.13835`.
36. Zhang, Khan, & Papyan (2025). *Attention Sinks: A 'Catch, Tag, Release' Mechanism for Embeddings*. NeurIPS 2025, `arXiv:2502.00919`.
37. Zuhri, Fuadi, & Aji (2025/2026). *Softpick: No Attention Sink, No Massive Activations with Rectified Softmax*. `arXiv:2504.20966` (follow-up `arXiv:2610.05488`).
38. Qiu, Z., Wang, Z., Zheng, B., Huang, Z., Wen, K., Yang, S., ..., & Lin, J. (Qwen Team, 2025). *Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free*. NeurIPS 2025 Best Paper, `arXiv:2505.06708`.
39. Ruscio, Nanni, & Silvestri (2025). *What are you sinking? A geometric approach on attention sink*. NeurIPS 2025, `arXiv:2508.02546`.
40. Wong et al. (2025/2026). *On the Existence and Behavior of Secondary Attention Sinks*. `arXiv:2512.22213`.
41. Qiu et al. (Qwen Team, 2026). *A Unified View of Attention and Residual Sinks: Outlier-Driven Rescaling is Essential for Transformer Training*. `arXiv:2601.22966`.
42. Sun, Canziani, LeCun, & Zhu (2026). *The Spike, the Sparse and the Sink: Anatomy of Massive Activations and Attention Sinks*. `arXiv:2603.05498`.
43. Chen et al. (2026). *Attention Sinks Induce Gradient Sinks: Massive Activations as Gradient Regulators in Transformers*. `arXiv:2603.17771`.
44. Fesser et al. (2026). *A Unifying View of Attention Sinks: From Mechanisms to Architectural Interventions*. `arXiv:2606.08105`.
45. Yang & Song (2026). *Before Attention Sinks Form: Hidden-State Geometry Reveals and Modulates Their Formation*. `arXiv:2610.16745`.
46. Su et al. (2026). *Attention Sink in Transformers: A Survey on Utilization, Interpretation, and Mitigation*. `arXiv:2604.10098`.
47. Henry et al. (2020). Query-Key Normalization (QK-Norm). EMNLP 2020, `arXiv:2010.04245`.
48. Dehghani et al. (2023). QK-Norm at scale. ICML 2023, `arXiv:2302.05442`.
49. He et al. (2024). Outlier features under Pre-LN + Adam vs. Outlier-Protected block + SOAP. NeurIPS 2024, `arXiv:2405.19279`.
50. Kaul et al. (2024). OrthoAdam and coordinate-wise outlier suppression. `arXiv:2410.17174`.
51. Kimi K2 Technical Report (2025). Muon attention logit explosion and MuonClip / QK-Clip. `arXiv:2507.20534` (related Muon spectral analyses: `arXiv:2506.15054`, `arXiv:2605.24770`).
52. Bertsch et al. (2026). OlmPool 7B QK-Norm ablations and long-context retrieval trade-offs. COLM 2026, `arXiv:2608.10296`.
53. HybridNorm (2025). Hybrid normalization placement. `arXiv:2503.04598`.
54. Groeneveld et al. (2024). OLMo 1 (`allenai/OLMo-1B-hf`). `arXiv:2402.00838`.
55. OLMo Team (2025). OLMo 2 (`allenai/OLMo-2-0425-1B`). `arXiv:2501.00656`.
56. Stanford CRFM Marin / Delphi Model Cards (HuggingFace Hub): `marin-community/delphi-{3e18,9e18,2e19}-157Mparams-*`, `marin-community/marin-8b-base`, `marin-community/marin-32b-base` (Qwen3 + QK-Norm + AdamH).
