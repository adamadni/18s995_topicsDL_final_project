# Neon Build Spec — Temperature, Clustering and Sinks

Dec 7, 2026 · @GOAT

## Purpose and ground rules

This spec tells Neon what to build and run to test one claim: attention temperature controls clustering in the forward pass of a trained causal transformer, at a scale set by context length, and first-token sinks buffer sharp heads against over-mixing. Everything runs on released checkpoints with no training.

It extends the existing repo (`src/sdpa_dynamics/`, `experiments/`, `results/`, `figures/`, as listed in the README). File names below follow that layout; adapt them if the code differs. Where this spec differs from Research Plan v2, this spec wins.

### Ground rules

1. **No training.** Suite 3 (the 1.25M-parameter runs) is not extended and is not cited as evidence for any claim.
2. **Measurement first.** No experiment runs until the Phase 0 gates pass.
3. **Falsifiers are fixed in advance.** Each hypothesis below has one. Report the outcome either way. Do not change a threshold after seeing data; add a new analysis and label it exploratory instead.
4. **Every number carries its sample.** State n, the resampling unit and a 95% interval. No bare point estimates in the report.
5. **Simulation checks are regression tests.** A simulator reproducing a theorem about itself shows the code is right. Do not call it a verification of theory.
6. **Cite only papers that were opened.** For each arXiv id in the report, record the title as fetched.
7. **Stop on ambiguity.** If a gate fails or the spec is unclear, write up what happened and stop. Do not invent a new headline claim.
8. **Cross-model comparisons are observational.** Models differ in size, data, optimizer and tokenization. Label such comparisons and list the confounds.

## Hypotheses and primary outcomes

Seven pre-specified outcomes carry the paper; everything else is exploratory. Symbols are defined in Metric definitions.

| ID | Claim | Primary outcome | Falsified if | Tested in |
| --- | --- | --- | --- | --- |
| H1a | The temperature a head needs to stay sharp grows with context length i as (ln i)^γ | Median γ over heads, per model | The interval for γ includes 0 (no context dependence). Report whether 0.5 or 1 is excluded | E2a |
| H1b | Raising temperature reduces residual clustering in the forward pass | Slope of effective rank against ln c, all-layer intervention | Slope interval includes 0 or is negative in the main model | E2b |
| H1c | That effect runs through sharper attention over content, not through more attention to the sink | Same slope under content-only temperature | Slope vanishes when sink mass is held fixed (then the effect is a sink effect) | E2b |
| H2 | Training moves heads toward their own entropy transition | Median ln c\_half over heads, by checkpoint | It drifts away from 0 | E3 |
| H3 | Sinks protect against over-mixing, more at high temperature | Rank loss from mask-and-renormalize ablation, against ln c; and its gap to zero-without-renormalize | No dependence on c, or both ablations equally harmful | E4 |
| D1 | A sink head's value shrinks before its attention concentrates (Neon Direction 1) | Lag between value-ratio drop and sink onset, per head | In more than 25% of sink heads, sink mass passes 0.3 while the value ratio is still at or above 0.7 | E3 |
| D4 | Removing the first-token sink relocates concentration instead of spreading it (Neon Direction 4) | Change in concentration beyond the mechanical null | Concentration after the ablation falls more than 15% below the mechanical null | E4 |

**Why split H1.** The pilot showed rank rising with temperature, but sink mass rose in the same sweep (0.12 → 0.33 in Pythia-70M). Two different mechanisms could produce that. H1c separates them, and the answer decides whether the story is about the particle theory or about sinks.

**Why c\_half.** A trained head has no β to read off, and the literature disagrees on the critical law. c\_half measures how far a head sits from its own transition without assuming a law. The law is then an output of the experiment, not an input.

## Shared setup

All experiments share one hook harness, one data design and one set of first-token conditions, so results are comparable across experiments.

### Models

| Model | Role | Notes to verify before running |
| --- | --- | --- |
| `EleutherAI/pythia-160m` (revisions `stepN`) | Main model for every experiment | Training length 2048; whether training contexts began with the end-of-text token |
| `EleutherAI/pythia-70m`, `EleutherAI/pythia-410m` | Size replication (E2a, E2b I1, E3) | Same as above |
| `HuggingFaceTB/SmolLM2-135M` | Replication with a different recipe; strongest sinks in the pilot | Training length; BOS handling |
| Marin Delphi checkpoint used in the pilot | Capped-temperature contrast | Read the config: is QK-norm really on, where is the norm placed |
| `gpt2` | Well-studied anchor (E2a, E2b I1, E4, E5) | Learned positions, so never exceed 1024 tokens. Left-truncation also shifts the probe's absolute positions, so GPT-2's truncation results carry that confound |

OLMo-2 stays out until the first-token check in Phase 0 shows its first position is comparable. Never run a model past its training length.

### Data

| Set | Content | Size | Why |
| --- | --- | --- | --- |
| Natural (main) | Documents of at least 2,100 tokens that no model here trained on: the Pile test split, or documents published after every model's training cutoff (verify per model). Not WikiText-103: its test set has about 60 articles, too few for 160 documents, and its Wikipedia text is in the Pile | 128 documents, plus 32 held out for the global mean | Main results; documents are the resampling unit |
| Second domain | Code or web text | 64 documents | Checks that results are not specific to one domain |
| Random tokens | Tokens drawn uniformly from the vocabulary, specials excluded | 64 sequences | Closest real-model analogue of the theory's random initial tokens |
| Repeated token | One token repeated | 16 sequences | Gu et al. report sinks vanish here for some position encodings; a degenerate-keys edge case |

### Probe-window design

In a causal model, the activations at a position do not depend on later tokens. Running the same text at several total lengths therefore gives no new information. Context length is varied in two other ways:

- **By position (cheap, main for H1a).** In one full-length run, query i has i earlier keys. Bin queries by i in 12 log-spaced bins from 16 to the last position.
- **By left-truncation (control, main for H1b and H3).** Fix a 128-token probe window per document. Build inputs as first token + the m tokens before the window + the window, with m ∈ {127, 383, 895, 1919} (totals 256, 512, 1024, 2048). The probe tokens are identical in every condition; only their context length changes.

Clustering and loss are always computed on the probe window, so the number of rows is fixed at 128.

### First-token conditions

Run every experiment under both conditions and report whether results differ:

- **BOS:** position 0 is the tokenizer's BOS or end-of-text token.
- **TEXT:** position 0 is the ordinary token that precedes the context in the document.

The main analysis uses the condition that matches how the model was trained. Record that choice and its source per model.

### Compute tiers

| Tier | Sequences | Max length | Use |
| --- | --- | --- | --- |
| smoke | 2 | 256 | Unit and end-to-end tests |
| pilot | 32 | 512 | First look; gate decisions |
| full | 128 | training length | Reported results; a GPU is recommended |

All runs: fp32, eval mode, fixed seeds, `--resume` support, no padding (all sequences in a batch have equal length).

## Metric definitions

Every metric is defined per head and per query row, then averaged over rows, then over documents. Convention: "temperature" in this spec means the logit scale c (inverse temperature in physics terms), so raising it makes attention sharper. Positions are 0-indexed: position 0 is the first token, and row i has keys 0..i.

### Attention quantities

Let z\_ij be the pre-softmax logit of head (l, h) for query i and key j, after the 1/√d scaling and any QK-norm, before the causal mask is added. Content keys are j = 1..i.

```latex
s_i = A_{i0}, \qquad \tilde A_{ij} = \frac{A_{ij}}{1 - s_i}\ (j \ge 1), \qquad h_i = -\frac{1}{\ln i}\sum_{j=1}^{i} \tilde A_{ij}\ln \tilde A_{ij}
```

| Name | Definition | Notes |
| --- | --- | --- |
| Sink mass s\_i | Attention from query i to position 0 | Head-level value: mean over rows i ≥ 16. Also report Gu et al.'s threshold metric at 0.3 and 0.8 |
| Content entropy h\_i | Entropy of attention renormalized over content keys, divided by ln i | 1 = uniform over content, 0 = one key. Rows i ≥ 16 only |
| Logit spread σ\_i | Standard deviation of z\_ij over content keys | Unmasked keys only. This replaces the pilot's `beta_eff_std` |
| Logit gap g\_i | Maximum minus median of z\_ij over content keys | The quantity the log n law is about |
| Logit shape | Excess kurtosis of z\_ij over content keys, and the share of rows where the top key is the query itself | Tells Gaussian-like from heavy-tailed heads |
| Concentration | a\_j = mean attention column j receives from rows i > j; index = Σ a\_j² / (Σ a\_j)², plus the top-5 share | Normalizing by exposure keeps late columns comparable. Column 0 is excluded, so the index covers content columns only. Secondary-sink mass: mean attention per row to the 5 content columns with the largest a\_j in the unablated run, a fixed set across conditions |

### Temperature response and c\_half

For a single head, scaling its logits by c leaves its inputs unchanged, so the response is a function of the cached logits alone:

```latex
h_i(c) = -\frac{1}{\ln i}\sum_{j=1}^{i} p_{ij}(c)\ln p_{ij}(c), \qquad p_{i\cdot}(c) = \mathrm{softmax}\big(c\, z_{i,1..i}\big)
```

- Evaluate h\_i(c) inside the hook on 25 log-spaced values of c from 1/16 to 16. Do not store the n × n logits.
- **c\_half** for a head and a position bin is the c where the bin-mean of h\_i(c) equals 0.5, found by linear interpolation in ln c.
- If the curve never crosses 0.5 in range, record the head-bin as censored (high or low) and keep it in the counts.
- **γ** for a head is the slope of ln c\_half against ln ln i across position bins (ordinary least squares, bins weighted equally).

Reading c\_half: below 1 means the head is already sharper than its transition at native temperature; above 1 means it is still mixing.

### Value and sink type

- **OV output** o\_j: the vector head (l, h) would write if it attended only to token j, i.e. the value projection of the normalized input at j passed through the output projection.
- **Value ratio** ρ\_V = ‖o\_0‖ divided by the median of ‖o\_j‖ over j ≥ 1.
- **Sink head:** head-level sink mass above 0.3. **No-op sink:** a sink head with ρ\_V below 0.5. These are the pilot's thresholds; use classes for display only and analyze the continuous values.

### Clustering (per layer, on the 128 probe positions)

| Name | Definition | Notes |
| --- | --- | --- |
| Effective rank (primary) | Subtract the held-out global mean (as for centered cosine), then unit-normalize each probe row of the residual stream; take singular values s\_k; p\_k = s\_k / Σ s\_k; rank = exp(−Σ p\_k ln p\_k). The residual stream is each block's output, before the final LayerNorm. Uncentered rank is also reported; gate G1 uses it, to match the pilot | Computed per document, then averaged. Bounded by 128 |
| Centered cosine (secondary) | Mean pairwise cosine after subtracting a global mean vector | The global mean is estimated per model, layer and intervention condition on the 32 held-out documents. Never center per sequence |
| Raw cosine | Mean pairwise cosine, no centering | Reported for comparison with prior work only |
| Cosine to first token | Mean cosine between probe rows and the position-0 residual | Detects attraction toward the first token |

Position 0 is never among the probe rows.

### Loss

Next-token cross-entropy on the probe window, in nats.

## Phase 0: fixes, tests and gates

The pilot's clean effects rest on measurements with known errors, so the first job is to make the instruments trustworthy. Each fix comes with a test that must pass.

### Fixes

| # | Problem in the pilot | Fix | Test |
| --- | --- | --- | --- |
| F1 | `beta_eff_std` = 4930 for Pythia-70M with attention entropy 1.44. Such logits would give one-hot attention, so masked positions or the first token leaked into the statistic | Compute spread and gap from raw q·k logits over content keys only | Softmax of the extracted logits reproduces the model's attention to 1e-4; synthetic logits with known spread are recovered |
| F2 | Hook path not checked against the stock forward | Identity test | With c = 1 and no ablation, output logits match the unhooked model to 1e-4 |
| F3 | Temperature scaling placement unverified | Scale the query vectors by c after any QK-norm (rotary encoding is linear, so order with it does not matter) | For a first-layer head at c = 2, extracted logits are exactly twice the baseline |
| F4 | p = 1.4 × 10⁻²⁴ reported for 5 points; the exact minimum is 2/120 | Exact or permutation p-values; below 10 points report ρ with the exact p and call it descriptive | Unit test on a 5-point monotone series returns p ≈ 0.017 |
| F5 | First-token handling differs across tokenizers | Build inputs explicitly under the BOS and TEXT conditions | Log the token id at position 0 per model and condition; assert it is constant across interventions |
| F6 | Centered cosine can be biased by construction | Use the held-out global mean | Per-sequence centering of random vectors gives about −1/(m−1); the global-mean version gives about 0 |
| F7 | Effective rank depends on the number of rows | Always 128 probe rows | Assert the row count in the metric |
| F8 | 1B probes ran in bf16 | fp32 for all logit statistics | Assert dtype in the harness |
| F9 | 5 prompts per model, single seed | Data sets and tiers above | Report n on every figure |
| F10 | Simulator checks labelled "10/10 theoretical verifications" | Rename to regression tests in code, results and report | — |

### Pilot numbers to re-derive before reuse

- Pythia-70M `beta_eff_std` across checkpoints (F1).
- OLMo-2 value ratio of 1.98, which suggests position 0 was an ordinary word (F5).
- Secondary-sink gains under BOS ablation (+0.09 to +0.33). Renormalizing a row moves mass to content keys by arithmetic; compare against the mechanical null defined in E4.
- Marin's architecture labels (QK-norm, norm placement, optimizer) against its config.

### Gates

- **G0 (instruments):** F1–F8 tests pass on Pythia-160M and SmolLM2. Final-checkpoint logit spreads are of order 1–10 and consistent with the measured entropies.
- **G1 (pilot direction):** on Pythia-160M at the pilot tier, the all-layer sweep reproduces the pilot's direction: effective rank at c = 4 exceeds rank at c = 0.25, with a bootstrap interval excluding 0.
- If G1 fails, stop the E2b grid. Run only the route decomposition from E2b on Pythia-160M and SmolLM2, write up why the pilot result did not survive, and continue with E2a, E3 static analysis and E4.

## E1. Theory baseline (simulation)

**Question.** What does the causal particle model predict for the quantities measured in real models, at finite depth and finite context?

**Motivation.** The theorems are asymptotic and the critical laws in the literature disagree. Without the model's own finite-size answer, in the same units as the real measurements, "consistent with theory" cannot be checked. Running the simulator through the same metric code also tests that code on a system with a known answer.

### Protocol

Extend `theory_sim.py` to a discrete-layer causal model on the sphere: each layer adds η times the attention-weighted sum of values, then renormalizes. Use float64.

| Factor | Values | Why |
| --- | --- | --- |
| Tokens n | 64, 256, 1024 | Context-length dependence |
| Dimension d | 16, 64, 256 | Random cosines shrink as 1/√d, which changes the temperature scale |
| Inverse temperature β | 16 log-spaced values, 0.25 to 256 | Must span the transition at every d |
| Depth and step | 12 layers; η ∈ {0.25, 1} | Match the main model's depth; η = 1 is closest to a real residual update |
| Initial tokens | (a) uniform on the sphere; (b) 8 tight clusters; (c) planted: each query has one key at cosine 0.8 | Each should give a different critical law |
| First token | value = its position (attraction); value = 0 (no-op); plus key bias 0, 4, 8 on token 0, added to the logit after the β scaling | Theory versions of the two sink types |
| Seeds | 5 | Seed spread |

### Outputs

- Content entropy against β per position bin, and the theory's γ per initial condition, computed with the same c\_half code as E2a.
- Effective rank at layer 12 against β, per n. This is the curve E2b is compared with.
- Rank and cosine-to-first-token under each first-token variant.
- Express temperature as logit spread σ (β times the standard deviation of the cosines), so the axis matches real heads. Measure σ at the input to the first layer, since it shrinks as tokens cluster.

### Expected, to be checked

- First validate the c\_half code on synthetic logits with a known answer: i.i.d. Gaussian logits (γ → 0.5) and one key at a fixed gap (γ → 1). If those fail, fix the code. Then, in the simulator: at d = 256, uniform tokens give near-Gaussian logits, so expect γ near 0.5; at d = 16 cosines are bounded (√(2 ln i / d) reaches 0.93 at i = 1024), so expect γ above 0.5. Planted keys should give γ near 1. If the simulator disagrees with these expectations once the synthetic tests pass, report the disagreement; do not change code to match an expectation.
- With value = position the first token attracts everything; with value = 0 it does not. The pilot saw this (cosine to first token +1.00 against −0.10).

### Edge cases

- At large d and small β the transition may lie outside the β range. Extend the range; do not report a censored γ.
- With a key bias and value = position, clustering is trivially onto token 0. Report non-first-token rank only.

**Decision rule.** None. E1 produces reference curves, not a hypothesis test.

## E2a. Static temperature analysis and the critical law (tests H1a)

**Question.** How far is each trained head from its own entropy transition, and how does that distance change with context length?

**Motivation.** The theory papers disagree on the critical law (log n, √(log n), power laws), and each law follows from an assumption about how logits are distributed across keys. That distribution can be measured in a trained head. The measurement needs one forward pass per document, because a single head's response to temperature depends only on its cached logits. It is the cheapest experiment here and it decides how E2b and E3 are read, so it runs first.

### Protocol

1. Final checkpoints of every model. One forward pass per document at full training length, c = 1.
2. In the hook, per head and query row: spread, gap, logit shape, sink mass, and the response curve h\_i(c) on the 25-value grid.
3. Aggregate by the 12 position bins. Compute c\_half per head and bin, then γ per head.

### Outputs

- Distribution of γ over heads per model (median, interquartile range, bootstrap interval).
- Which predictor explains c\_half across heads better, in log space: √(2 ln i) / σ (Gaussian logits) or ln i / g (fixed gap). Report R² for both.
- A layer × head map of ln c\_half in the last position bin.
- c\_half against sink mass and against value ratio, per head.

### Controls and ablations

| # | Variant | Why |
| --- | --- | --- |
| A1 | Left-truncation: the same probe queries at four context lengths | Position is confounded with content (early positions are document openings). γ from truncation should agree with γ from position bins |
| A2 | Positional heads analyzed separately (heads whose top key sits at a fixed offset in over half of rows) | A fixed-offset head with a constant logit gap still competes with i keys, which predicts γ near 1 (the planted case); rotary distance decay can push γ lower or below 0. Report these heads as their own class. They are not a negative control |
| A3 | Random-token inputs | Keys are close to independent, as the theory assumes. Expect γ near the Gaussian value |
| A4 | Self key (j = i) included against excluded | The self logit is often an outlier and can dominate the gap |
| A5 | Total entropy (sink included) against content entropy | Shows how much a sink distorts a naive temperature measurement |
| A6 | BOS against TEXT first token | Checks that the law does not depend on the sink token's identity |
| A7 | Crossing levels 0.3 and 0.7 as well as 0.5 | γ should not depend on the arbitrary level |

### Edge cases

- **Censored heads.** Heads with nearly flat logits never reach 0.5; heads that are one-hot at every c never rise to it. Count them, report the share, exclude them from γ and say so.
- **Sink-dominated heads** (sink mass above 0.9). Their content attention carries almost no mass. Compute their content metrics but flag them, and report γ with and without them.
- **Short rows.** Start at i = 16. Drop any head-bin with fewer than 1,000 rows. At the pilot tier (32 documents, length 512) this drops the first 7 of 12 bins, leaving about positions 120 to 512, so pilot-tier γ is descriptive only; H1a is decided at the full tier.
- **Layer 0.** Its inputs are embeddings only, so its logits reflect token identity and position. Report it separately.
- **Repeated-token inputs.** Keys are nearly identical, so spread is near zero and c\_half is censored. Report as a degenerate case, not as data for γ.

### Decision rule

H1a holds for a model if the bootstrap interval of the median γ over non-positional, uncensored heads excludes 0. Then report whether 0.5 and 1 lie inside it. Over positions 16 to 2047, γ = 1 predicts c\_half rising 2.75× and γ = 0.5 predicts 1.66×, so the two are separable if c\_half is measured to about 10%. If the interval contains both, say the range of context lengths is too short to choose.

## E2b. Temperature intervention and clustering (tests H1b and H1c)

**Question.** Does changing attention temperature in a trained model change how much its hidden states cluster, and by which route?

**Motivation.** This is the particle theory's central prediction, and only an intervention inside one model can test it causally. The pilot saw the predicted direction, but its sweep also raised sink mass, and sinks are no-ops that reduce mixing by themselves. Without separating the two routes, a positive result cannot be attributed to the theory.

### Interventions

All use the left-truncation inputs. c takes 9 log-spaced values from 0.25 to 4. I1 uses the fast path (scale the queries). I3–I5 edit attention after the softmax and need the eager path.

| # | Intervention | What it does | Why |
| --- | --- | --- | --- |
| I1 | All-layer temperature | Multiply every head's logits by c | The main test of H1b; comparable with the pilot |
| I2 | Layer-group temperature | Apply c to the early, middle or late third of layers only | Locates the effect. The theory says clustering accumulates with depth, so early layers should matter most |
| I3 | Content-only temperature | Per row, keep sink mass at its unscaled value s\_i and sharpen only the content part: (1 − s\_i) · softmax(c · z over content keys). s\_i is computed at c = 1 from the current layer's inputs, not taken from the clean run | The test of H1c: the theory's route with the sink route closed |
| I4 | Sink-only temperature | Per row, take sink mass from the scaled logits but keep the unscaled shape over content keys | The sink route alone. I3 and I4 together should roughly account for I1 |
| I5 | Target shuffle (c = 1 and c = 4) | Per row, randomly permute attention weights among content keys | Same sharpness, wrong targets. Separates "how sharp" from "sharp on what" |
| I6 | Loss-matched control | Scale MLP outputs by a factor chosen to raise loss as much as c = 0.25 and c = 4 do | Shows whether clustering changes are specific to temperature or follow from any damage. MLP scaling also changes residual geometry directly, so add a second control: Gaussian noise added to the residual stream at matched loss |

### Grid

- I1: all models, context lengths 256 and 2048 (1024 for GPT-2), both first-token conditions.
- I2–I6: Pythia-160M and SmolLM2, context 2048, main first-token condition.

### Outputs (per layer, on the probe window)

- Effective rank, centered cosine, cosine to first token and loss, against ln c.
- Realized content entropy, sink mass and logit spread per layer at each c. Scaling one layer changes the inputs of later layers, so the realized temperature downstream is not c times the baseline.
- The slope of last-layer effective rank against ln c, per intervention, with intervals.

### Consistency check with E2a

E2a gives each model a γ. If context length sets the critical temperature, the I1 rank curve at context 2048 should be the context-256 curve shifted right in ln c by about γ · ln(ln 1984 / ln 192), using the mean number of keys of the probe rows (192 at total length 256, 1984 at 2048). Report the measured shift beside the predicted one. The check assumes rank depends on c only through c / c\_half, so it is exploratory.

### Edge cases

- **QK-norm models.** Apply c after the normalization, or the norm cancels it. Test F3 covers this.
- **Extreme c.** At c = 4 many rows are nearly one-hot. Compute entropies from log-softmax to avoid underflow.
- **Row 0 and row 1.** Row 0 has only itself; row 1 has one content key. I3–I5 leave rows below 16 untouched.
- **Sink mass near 1.** In I3 the content part gets weight 1 − s\_i, which can be tiny. That is intended; do not clip it.
- **Shuffle and loss.** I5 will raise loss sharply. Report clustering and loss together and do not read meaning into the loss.
- **Global mean under intervention.** Recompute the held-out mean for every intervention and c before computing centered cosine.

### Decision rules

- **H1b** holds in a model if the I1 slope of last-layer effective rank against ln c is positive with an interval excluding 0, and the I6 control does not produce the same change at matched loss.
- **H1c** holds if the I3 slope is positive with an interval excluding 0. If I3 is flat and I4 carries the effect, report that temperature acts on clustering through sinks.
- Report E1's simulated curve on the same axes. Agreement in direction is the claim; agreement in magnitude is not expected.

## E3. Operating point across training (tests H2 and D1)

**Question.** As a model trains, where do its heads sit relative to their own entropy transition, and in what order do temperature, value shrinkage and sink attention change?

**Motivation.** The pilot found that temperature does not predict clustering across trained models, yet changes it inside a model. One explanation is that training tunes each head toward its own transition, so the raw logit scale stops being comparable across models. Sink timing across Pythia checkpoints is already published; the distance to the transition (c\_half) and the order of events per head are not. D1 is Neon's own prediction that the value shrinks first.

### Protocol

1. **Static pass (all checkpoints).** Pythia-160M at steps 0, 16, 64, 128, 256, 512, every 1,000 from 1,000 to 10,000, then 16,000, 32,000, 64,000, 100,000 and 143,000 (21 checkpoints). Run the E2a measurement at each.
2. **Dynamic pass (8 checkpoints).** Steps 0, 512, 1,000, 2,000, 4,000, 8,000, 32,000 and 143,000. Run intervention I1 at context 2048.
3. **Replication.** Static pass on Pythia-70M and 410M at 10 of the checkpoints.

### Outputs

- Per head: trajectories of ln c\_half (last position bin), logit spread, sink mass, value ratio and γ.
- Per checkpoint: the distribution of ln c\_half over heads (not only the median; heads may split into mixers and selectors), and the share of censored heads.
- Per checkpoint: last-layer effective rank at c = 1 and its slope against ln c from the dynamic pass.
- The spectral norm product of the query and key weights per head, beside the logit spread. This separates temperature growth from weights and from changes in the inputs.

### D1: order of events

For each head that ends as a sink (final sink mass above 0.3):

- t\_V = first checkpoint where the value ratio is below 0.7.
- t\_S = first checkpoint where sink mass is above 0.3.
- Lag = t\_S − t\_V in steps. Report its distribution and a sign test over heads.
- Also report a threshold-free version: the step at which each curve completes half of its total change.

### Controls and ablations

| # | Variant | Why |
| --- | --- | --- |
| A1 | Three model sizes | A trajectory from one run of one size could be an accident |
| A2 | Other seeds, if seed-variant Pythia checkpoints are available on the hub (verify; do not assume) | The only way to put an interval on a training trajectory |
| A3 | BOS against TEXT first token | Sink onset may depend on whether position 0 is a constant token |
| A4 | Non-sink heads as a comparison group for D1 | If value ratios fall in all heads, the drop is not specific to sinks |
| A5 | D1 thresholds 0.6/0.8 for the value ratio and 0.2/0.4 for sink mass | The thresholds come from the pilot and are arbitrary |

### Edge cases

- **Step 0 and very early steps.** Logits are nearly flat, so most heads are censored high. Report the censored share; do not impute a value.
- **Checkpoint spacing.** After step 1,000 the resolution is 1,000 steps. A lag smaller than that cannot be resolved; report it as tied, not as zero.
- **Heads that change role.** Some heads become sinks and later stop. Use first crossings and flag heads with more than one crossing.
- **Early loss plateau.** In the first few hundred steps the model is near a unigram predictor. Mark that period on every trajectory plot.

### Decision rules

- **H2** holds if the median ln c\_half over non-positional heads, with censored heads counted at their end of the grid, moves toward 0 between step 1,000 and the final checkpoint in all three sizes, and stays within a factor of 2 of c = 1 at the end. The median is undefined at a checkpoint where half or more of the heads are censored on one side; report such checkpoints as undefined. The link between c\_half and sink formation is exploratory. If the distribution is bimodal, report the two groups separately and state that H2 does not apply to the model as a whole.
- **D1** holds if the lag is positive for a clear majority of sink heads (sign test) and the same drop does not occur in non-sink heads. It fails if more than 25% of sink heads pass sink mass 0.3 with value ratio at or above 0.7.

## E4. Sink ablation crossed with temperature (tests H3 and D4)

**Question.** What does the first-token sink do for the model, and does that depend on temperature?

**Motivation.** Barbero et al. argue the sink lets a head do nothing and so limits over-mixing, on the strength of a bound and one perturbation test. The pilot's ablation lowered effective rank, which supports them, but at c = 1 only and with one kind of ablation. Two things are missing. First, the link to temperature: if sinks exist because sharp heads need somewhere to put mass, removing them should hurt more as c rises. Second, the reason for the damage: taking the sink away, or forcing its mass onto content tokens.

### Ablations

| # | Ablation | What it does | Why |
| --- | --- | --- | --- |
| B1 | Mask and renormalize | Set the position-0 logit to −∞, so its mass is redistributed over content keys | The pilot's ablation; the forced-mixing case |
| B2 | Zero without renormalizing | Set the position-0 attention weight to 0 and leave the rest, so rows sum to less than 1 | Removes the sink without forcing mass anywhere. If the sink is a true no-op, B2 should be almost harmless while B1 is not. That contrast is the cleanest test of the no-op account |
| B3 | Mean-value sink | Keep attention; replace the first token's OV output with the mean OV output over content keys | Zeroing o\_0 with attention kept would equal B2 outside row 0. This instead tests whether the sink's specific small value matters, compared with a generic one |
| B4 | Attraction sink | Keep attention; replace the first token's OV output with its residual vector x\_0, rescaled to the median content norm | Recreates the theory's V = I sink inside a real model. Prediction: hidden states move toward the first token and rank falls |
| B5 | Scope | B1 and B2 on sink heads only, non-sink heads only, and by early, middle and late layer thirds | Locates where the sink matters, and checks that the effect comes from sink heads |

### Grid

- B1 and B2 crossed with c ∈ {0.5, 1, 2, 4} (intervention I1), on Pythia-160M, SmolLM2, the Marin checkpoint and GPT-2, context 2048 (1024 for GPT-2), both first-token conditions.
- B3–B5 at c = 1 on Pythia-160M and SmolLM2.

### Outputs

- Change in last-layer effective rank, centered cosine, cosine to first token and loss, for each ablation and c, relative to the unablated run at the same c.
- Secondary-sink mass and the concentration index before and after.
- The same changes split by head class (no-op sink, other sink, non-sink).

### D4: conservation against a mechanical null

Renormalizing a row moves the sink's mass onto content keys by arithmetic, so some "relocation to secondary sinks" is guaranteed. The null removes that part:

1. Take attention from the unablated run at the same c.
2. Apply the renormalization offline: divide each content weight by 1 − s\_i.
3. Compute secondary-sink mass and the concentration index on that. This is the mechanical null.
4. Report observed minus null for the ablated run. Only the excess is the model's response.

In the first ablated layer the observed value must equal the null exactly. Use that as a unit test.

### Edge cases

- **Rows 0 and 1.** Under B1, row 0 would be empty. Leave row 0 unchanged. Row 1 keeps only itself.
- **Models with weak sinks.** If head-level sink mass is below 0.1 in a model or condition, the ablation removes little. Report the removed mass beside every effect.
- **TEXT condition.** Position 0 is an ordinary token whose value may matter. Expect B1 and B2 to differ less there; that difference is informative, so report both conditions side by side.
- **B2 and scale.** Rows that sum to less than 1 shrink the head's output. That is the point of B2, but note that downstream normalization may partly undo it.
- **Interaction with c.** At c = 4 sink mass is higher, so more mass is removed. Report damage both raw and per unit of removed mass.

### Decision rules

- **H3** holds if the rank loss under B1 per unit of removed sink mass grows with ln c (slope interval excluding 0), and the B1 minus B2 difference in rank loss has an interval above 0 at every c. Raw rank loss is reported but does not decide H3, because more mass is removed at high c.
- If B1 and B2 hurt equally, the sink carries information and is not a pure no-op; report that as evidence against the no-op account.
- **D4** is judged against the mechanical null only: excess = (observed − null) / null for the concentration index after B1. D4 holds if the interval of the excess lies above 0. It fails if the interval lies entirely below −15%. Anything else is inconclusive.

## E5 (stretch). Value-output spectrum at fixed attention

Run only after E1–E4 are complete and written up.

**Question.** Is residual clustering driven more by how sharp attention is, or by what heads write?

**Motivation.** In the particle theory the value matrix decides the shape of the clusters, and temperature only the speed. Neon's Direction 5 proposes that in trained models the dominant direction of the value-output map, not attention sharpness, sets the clustering. E2b measures the temperature lever; this measures the other lever on the same scale.

### Protocol

1. Cache every head's attention pattern at c = 1 and re-inject it, so attention is frozen.
2. For each head, project its output off the top singular direction of its value-output map. Do this for all heads in a layer group (early, middle, late thirds, and all).
3. Measure last-layer effective rank, centered cosine and loss on the probe window. Pythia-160M and GPT-2, context 2048 (1024 for GPT-2).

### Controls

| # | Control | Why |
| --- | --- | --- |
| C1 | Project off a random direction from the same head's top-16 singular subspace | Shows the effect is specific to the top direction |
| C2 | Project the residual stream off its global mean direction only | Removing a shared direction lowers raw cosine trivially. The top-direction effect must exceed this |
| C3 | Compare with E2b at matched loss increase | Puts the two levers on one scale |
| C4 | The same projection on the MLP output weights | Neon's direction also names the MLP down-projection |

### Edge cases

- Frozen attention removes the feedback from changed hidden states to attention. Report one run with attention unfrozen to show the size of that feedback.
- If the top singular direction of a head aligns with the global mean direction (cosine above 0.5), C2 and the main effect overlap. Report the alignment per head.

**Decision rule.** Neon's thresholds: the direction is supported if the projection lowers centered cosine by at least 20% and raises effective rank by at least 15% in high-clustering layers, and exceeds C1 and C2. It is unsupported if both changes are under 5%.

## Cross-cutting edge cases

These apply to every experiment; each has a required handling and most have a test in Phase 0.

| Area | Edge case | Required handling |
| --- | --- | --- |
| Causality | Activations at a position do not depend on later tokens | Do not treat the same text at different total lengths as independent data. Vary context by position bins or left-truncation only |
| Attention path | Fused attention kernels never expose logits or weights | Use the query-scaling fast path for I1; switch to the eager implementation for post-softmax edits. The identity test (F2) must pass on both paths |
| Masking | Masked positions carry −∞ or a very large negative number | Compute all logit statistics from raw q·k before the mask is added |
| QK-norm | Scaling queries before the norm has no effect | Scale after the norm, or scale the learned gain. Covered by F3 |
| Position encoding | GPT-2 has learned positions up to 1024; rotary models can run longer than trained but go off-distribution | Never exceed the training length. Record the limit per model |
| Precision | Half precision distorts logit tails and entropies near 0 | fp32 for all models in this spec; float64 in the simulator |
| Memory | n × n logits per head at n = 2048 are too large to store | Compute row statistics inside the hook and keep aggregates per document, head, position bin and c (about 5.5M values for Pythia-160M), so the document bootstrap can be run |
| First rows | Rows with few keys have unstable entropy and undefined content metrics | Analyze rows i ≥ 16; never edit row 0 |
| First token | Tokenizers differ on whether a BOS token is prepended | Build inputs explicitly; both conditions; log the id (F5) |
| Censoring | c\_half may lie outside the c grid | Record as censored high or low; report shares; never impute |
| Degenerate heads | Dead heads, heads with flat logits, heads with sink mass above 0.9 | Flag them; report results with and without |
| Centering | Per-sequence centering forces mean cosine to about −1/(m−1) | Global mean from held-out documents, recomputed per condition (F6) |
| Rank and rows | Effective rank grows with the number of rows | Always the 128 probe rows (F7) |
| First-token norm | Position 0 often has a norm tens of times larger than other tokens | Exclude it from every clustering metric; report the norm ratio per layer |
| Late columns | A late key is seen by few queries | Use exposure-normalized column means for concentration |
| Short documents | Some documents are shorter than the required length | Drop them; do not pad |
| Synthetic inputs | Random and repeated tokens are off-distribution | Use them as labelled controls; never pool them with natural text |
| Determinism | Results must reproduce | Fixed seeds, pinned package versions, results written as deterministic JSON |

## Statistics and reporting rules

The resampling unit is the document, and the seven primary outcomes are the only confirmatory tests.

### Statistics

- **Intervals.** Bootstrap over documents, 1,000 resamples, 95% percentile intervals. Heads inside one model are not independent, so never bootstrap over heads alone.
- **Head-level results.** Report the distribution over heads (median and interquartile range) and the model-level statistic with its document-bootstrap interval.
- **Correlations.** Spearman with exact or permutation p-values. Below 10 points, report ρ as descriptive. Always state n.
- **Slopes.** Ordinary least squares on ln c, with the interval from the document bootstrap.
- **Primary against exploratory.** The seven outcomes in the hypotheses table are confirmatory. Everything else is exploratory and labelled so. No correction is applied across the seven; say so.
- **Models are replications.** Report each model separately. Do not pool heads across models.
- **Effect sizes first.** Lead with the effect and its interval; p-values are secondary.

### Wording rules for the report

| Situation | Allowed wording |
| --- | --- |
| Falsifier met in the main model and at least one replication | "Falsified in the models tested" |
| Falsifier met in the main model only | "Not supported in Pythia-160M; mixed across models" |
| Prediction confirmed in the main model and at least one replication | "Supported" |
| Interval too wide to decide | "Inconclusive at this sample size" |
| Any comparison across architectures | "Observational", followed by the list of confounds |
| Temperature interventions | State that the model was never trained at the altered temperature, so the result describes the forward pass |

### What not to claim

- Nothing from the 1.25M-parameter Suite 3 runs as evidence for a hypothesis here.
- No statement that normalization placement or the optimizer causes a sink difference; this spec does not test it.
- No "universal" or "exact" for results on three to five models.
- No theory "verified" by the simulator.

## Deliverables and run order

Neon delivers code with tests, deterministic result files, six figures and a short report that states each primary outcome and whether its falsifier was met.

### Code

| File | Change |
| --- | --- |
| `src/sdpa_dynamics/metrics.py` | Spread, gap, content entropy, response curve, c\_half, γ, value ratio, concentration, effective rank and centered cosine as defined here; the pilot's `beta_eff_std` replaced |
| `src/sdpa_dynamics/probe_hf.py` | Hook harness with the fast and eager paths, interventions I1–I6 and ablations B1–B5, streaming aggregation |
| `src/sdpa_dynamics/data.py` (new) | Document loading, probe windows, left-truncation, first-token conditions, synthetic inputs |
| `src/sdpa_dynamics/stats.py` (new) | Document bootstrap, exact and permutation tests, slope fits |
| `src/sdpa_dynamics/theory_sim.py` | Discrete-layer model, initial conditions and first-token variants from E1 |
| `experiments/run_e1.py` … `run_e5.py` | One CLI per experiment, each with `--tier`, `--resume`, `--seed` |
| `tests/unit/` | Tests F1–F8, the mechanical-null identity from E4, and the E1 expectations for γ |

### Result files

One JSON per experiment under `results/<experiment>/`, each with: model and revision, first-token condition and token id, tier, n documents, the metric values with intervals, censoring counts, and the code commit. Per-head tables go in Parquet or CSV beside it.

### Figures

1. E1: simulated content entropy and effective rank against temperature, by context length and initial condition.
2. E2a: distribution of γ over heads per model, with the 0.5 and 1 reference lines; positional heads shown separately.
3. E2b: effective rank against ln c for I1, I3 and I4, with the loss-matched control and the E1 curve.
4. E3: trajectories over training of median ln c\_half, sink mass and value ratio; the D1 lag distribution as an inset.
5. E4: rank loss against ln c for B1 and B2, split by head class.
6. E4: concentration before and after ablation against the mechanical null.

### Report

`docs/experimental_report_v2.md`: a results table with one row per primary outcome (estimate, interval, n, falsifier met or not), then one short section per experiment, then a limitations section. Follow the wording rules above.

### Run order

1. Phase 0 fixes and tests. Check gate G0.
2. E1 simulation (CPU, in the background).
3. E2a on Pythia-160M at the pilot tier, then the full tier on all models.
4. E2b intervention I1 on Pythia-160M at the pilot tier. Check gate G1.
5. E2b full grid (I1 on all models; I2–I6 on the two main models).
6. E3 static pass on all checkpoints, then the dynamic pass.
7. E4 ablations.
8. Analysis, figures and report.
9. E5 only if steps 1–8 are complete.

### Rough budget

| Step | Forward passes (full tier) | Note |
| --- | --- | --- |
| E2a | 128 per model, plus 4 × 128 for left-truncation | The response curve adds cost inside the hook, not extra passes |
| E2b | About 128 × 9 values of c × 2 contexts per model for I1; about 128 × 9 × 6 variants for I2–I6 on two models | The largest step; eager attention at 2048 tokens |
| E3 | 21 × 128 static; 8 × 128 × 9 dynamic | Checkpoint downloads dominate on a slow connection |
| E4 | About 128 × 4 values of c × 2 ablations × 2 conditions per model | Plus B3–B5 at c = 1 |

On one GPU this fits in well under a day for the 160M-scale models. On CPU only, run the pilot tier everywhere and the full tier for E2a and E3 static, and say so in the report.

### When to stop and report back

- Gate G0 or G1 fails.
- A model's config contradicts the pilot's architecture labels.
- More than half of a model's heads are censored in E2a.
- Any primary outcome reverses between the BOS and TEXT conditions.
