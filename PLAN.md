# Project plan: Clustering, Sinks, and Temperature in Self-Attention

18.S995 final project. Requirement: combine theory and empirics.

## 1. The claim to test

Sharpen the proposal's central question into one falsifiable statement:

> A head puts O(1) attention mass on the first token only when its logit
> advantage for that token exceeds a threshold that grows like `log n`
> (n = context length). Sinks therefore emerge during training at the moment
> the head's effective temperature crosses that threshold, and capping the
> temperature (QK-norm) delays or suppresses them.

This is the theory-empirics bridge: the particle-model papers treat β as a
fixed constant and identify a `log n` critical scale; the sink papers observe
sinks appearing during training without a quantitative threshold.

Secondary question (from the meeting notes): is *residual-stream clustering*
(tokens' hidden states collapsing in cosine similarity with depth) the more
direct counterpart of the theory than sinks are? Measure both and see which
one tracks β.

## 2. Theory component (toy model you analyze yourself)

Three pieces, in increasing difficulty. The first alone satisfies the
"theory" requirement.

**T1. Sink threshold from a random-logit model.** For one query, let the
first token have logit `Δ` and the other `n-1` keys have i.i.d. logits
`N(0, σ²)`. Then

    mass on token 0 ≈ 1 / (1 + n · exp(σ²/2 − Δ))

so the sink turns on at `Δ* ≈ log n + σ²/2`. Two regimes follow:

- `σ² < 2 log n`: the sum is self-averaging and the formula holds.
- `σ² > 2 log n`: the sum is dominated by its maximum (random-energy-model
  freezing), attention is argmax-like regardless of a sink, and the threshold
  becomes `Δ* ≈ σ·sqrt(2 log n)`.

Predictions to carry into the experiments:
1. Per head, sink mass is a sigmoid in `Δ − log n − σ²/2` with slope 1.
2. At fixed weights, sink mass decays as context length n grows.
3. Scaling all logits by τ moves a head across the threshold predictably.

**T2. Why the first token.** In the causal particle model
(Karagodin–Polyanskiy–Rigollet) token 1 attends only to itself, so with
V = I it does not move, and later tokens are drawn toward it. Write this up
in one paragraph: causal masking alone singles out position 0 as an
attractor, and β sets how long other clusters survive before collapsing onto
it. This is what links "clustering" to "sink".

**T3. (stretch) Temperature as a dynamical variable.** In a one-layer,
one-head toy with logits `β·<x_i, x_j>` and learnable β, compute the sign of
`dL/dβ`. Goal: a heuristic for why β grows under gradient descent and why the
choice of optimizer and weight decay sets its growth rate.

Before writing T1 up, check the exact statement of the critical scaling in
Chen–Lin–Polyanskiy–Rigollet and state how `Δ*` relates to their β. I wrote
the plan from memory of that paper, not from a re-read.

## 3. Defining "effective temperature" in a trained head

There is no single β in a real head, so measure several candidates and report
which one predicts sinks. For head h, with pre-softmax logits `ℓ_ij`
(j ≤ i):

| Symbol | Definition | What it captures |
|---|---|---|
| `σ_h` | std of `ℓ_ij` over keys j ≥ 1, averaged over queries | logit spread = temperature in the T1 sense |
| `Δ_h` | `ℓ_i0 − mean_{j≥1} ℓ_ij`, averaged over queries | sink advantage |
| `β_W` | spectral (or Frobenius) norm of `W_Q^T W_K / sqrt(d_head)` | data-independent weight scale, what QK-norm caps |
| `H_h` | attention entropy divided by `log i` | outcome measure: 1 = uniform, 0 = argmax |

`σ_h` and `Δ_h` are the ones T1 speaks about. `β_W` is what connects to the
QK-norm / MuonClip literature. Compare everything against `log n`.

Sink metric (Gu et al.): a head is a sink head if its mean attention to
token 0 exceeds ε = 0.3; sink rate = fraction of such heads.

## 4. Experiments

Ordered by value per hour. E1 + E2 + E3 is a complete project; E4 is the
causal test; E5 and E6 are extensions.

**E1. Particle simulation (CPU, 1 day).**
Simulate the causal model on the sphere: n tokens, dimension d, Euler steps
with re-normalization, Q = K = V = I. Sweep β ∈ [0.1, 100] (log-spaced),
n ∈ {32, 128, 512, 2048}, d ∈ {8, 64, 512}. Track per "layer" (time step):
attention mass on token 0, number of clusters (cosine > 0.99), mean pairwise
cosine. Deliverable: a phase diagram in (β / log n, depth) showing when the
multi-cluster state gives way to collapse onto token 0.

**E2. Pythia checkpoints (CPU ok for 70m/160m, 2–3 days).**
Models `EleutherAI/pythia-70m` and `pythia-160m`, loaded with
`revision="step{N}"`. Checkpoints: 0, 1, 2, 4, …, 512, then every 1000 up to
143000 — use the log-spaced ones plus about 15 linear ones. Run ~200
sequences from a held-out text set and record per head and per checkpoint:
`σ_h`, `Δ_h`, `β_W`, `H_h`, sink mass. Plots:
- sink mass vs training step, overlaid with `Δ_h − log n − σ_h²/2`
- scatter of all (head, checkpoint) pairs against the T1 sigmoid
- the step at which each head crosses the threshold vs the step it becomes
  a sink head

Gotchas: the Pythia tokenizer does not prepend BOS by default, so decide
explicitly (run both with and without). Pythia uses rotary embeddings, so
hook the logits after the rotation, not `W_Q^T W_K` alone. Use
TransformerLens or forward hooks on the pre-softmax scores.

**E3. Context-length test (hours, reuses E2 code).**
Fix the final checkpoint and vary n ∈ {64, 256, 1024, 2048}. T1 predicts
sink mass falls with n unless `Δ_h` grows with n. This is the cheapest
experiment that can falsify the threshold picture.

**E4. Temperature intervention (hours, reuses E2 code).**
At inference, multiply one head's logits by τ ∈ [0.25, 4] and re-measure sink
mass and downstream loss. T1 predicts the exact curve. This turns a
correlation into a causal statement and answers the "smallest experiment
that could rule out a connection" question from the meeting.

**E5. Residual clustering (1 day, reuses E2 activations).**
Per layer and checkpoint: mean pairwise cosine similarity of hidden states
(excluding token 0), effective rank, and number of clusters. Compare the
depth profile with the E1 simulation at the measured β. Also test Barbero et
al.'s reading: do sink heads *slow* clustering in the layers that have them?
Ablate the sink (mask token 0) and see whether cosine similarity rises
faster.

**E6. Train small GPTs with and without QK-norm (GPU, 3–5 days).**
Needs a GPU (Colab or a cluster; this repo's cloud container has none).
~10M parameters, 6 layers, TinyStories or OpenWebText subset, nanoGPT-style.
Arms:
- baseline
- QK-norm with learnable temperature g
- QK-norm with g fixed at {1, log n, 4 log n}
- (if time) AdamW vs a second optimizer, to follow up the note that the
  optimizer matters

Log `σ_h`, `Δ_h`, sink rate and residual cosine every few hundred steps.
Prediction: with g capped below `log n` no head can become a sink, and the
model either loses accuracy or finds another no-op mechanism.

OLMo and Marin checkpoints are a possible replacement for E6 if training
is too expensive: same measurements as E2 on a second model family with a
different optimizer and normalization setup.

## 5. What would count as a negative result

- Sinks appear in heads with `Δ_h` well below `log n + σ_h²/2` → T1 is the
  wrong model (check whether value norms, not attention mass, carry the
  effect).
- Sink mass does not fall with n at fixed weights → `Δ_h` is
  position-dependent; measure `Δ_h(i)` and revise.
- Residual clustering tracks β but sinks do not → write the paper about
  clustering, with sinks as a side observation. Still a valid project.

Either outcome is reportable as long as E1–E3 are done.

## 6. Reading (four papers, as agreed)

1. Karagodin, Polyanskiy, Rigollet — *Clustering in causal attention
   masking*: the model you simulate, and the source of T2.
2. Chen, Lin, Polyanskiy, Rigollet — *Critical attention scaling in
   long-context transformers*: the `log n` scale.
3. Gu et al. — *When attention sink emerges in language models*: sink metric
   and the training-time observations.
4. Barbero et al. — *Why do LLMs attend to the first token?*: sinks as a
   defence against over-mixing; the link to clustering.

Skim only: Geshkovski et al. 2025 (*A mathematical perspective*) for
notation; Wortsman et al. 2024 for attention-logit growth; Dehghani et al.
2023 for the QK-norm definition.

## 7. Schedule

| Week | Work | Output |
|---|---|---|
| 1 | Read papers 1–2, derive T1, run E1 | derivation + phase diagram |
| 2 | Read papers 3–4, build measurement code, run E2 on pythia-70m | per-head curves vs training step |
| 3 | E3, E4, E5; repeat E2 on pythia-160m | threshold scatter, intervention curve |
| 4 | E6 or OLMo/Marin; write T2 | QK-norm comparison |
| 5 | Write-up | report + figures |

## 8. Repo layout (to build)

    sim/particles.py        E1 simulation
    measure/hooks.py        logit extraction (handles rotary)
    measure/metrics.py      σ_h, Δ_h, β_W, entropy, sink mass, cosine stats
    measure/run_pythia.py   loop over checkpoints, writes parquet
    train/                  nanoGPT variant with QK-norm (E6)
    notebooks/              figures
    report/                 write-up
