# Core Scope: Temperature, Clustering and Sinks (Aligned v6 Scope)

This is the scope agreed before the scaling revisions: Neon's implementation plan v6, its project scope v6, and audit v7. Nothing from the scaling revisions (S1–S3, model ladders, long context, Qwen, or the v2/v2.1 rule changes) applies.

Where `NEON_AUDIT.md` or any later document disagrees with this file, this file wins. `NEON_BUILD_SPEC.md` governs anything not stated here.

To keep the work manageable, the v6 scope is split into two tiers. **Tier A** is the required core. **Tier B** is the rest of v6, run if time allows. Both use the same rules. *(Wording note: under `NEON_BUILD_SPEC.md`'s wording table, `"Supported"` and `"Falsified in the models tested"` require the main model plus at least one replication; if only Tier A runs without Tier B replications, outcomes are reported strictly as single-model `Pythia-160M` results.)*

## 1. Question and notation

The project tests, on released checkpoints and with no training:
- whether attention temperature controls the clustering of token representations in a trained causal transformer, at a scale set by context length;
- whether first-token sinks protect sharp heads against over-mixing.

**Theory:** the causal particle model, analyzed by simulation (E1) and by the finite-size γ calculation. **Empirics:** measurement and intervention in released checkpoints (E2a–E4). **The link:** c_half, computed with the same code on simulated and real heads.

**"Temperature"** means the logit scale c. Raising it makes attention sharper; c = 1 is the released model.

## 2. Models

| Model | Tier | Role | Main condition | Training length (quoted source) | Evaluation cap |
|---|---|---|---|---|---|
| `EleutherAI/pythia-160m` (+ `seed1`, `seed2` in Tier B CUDA E3) | A (`seed1/2`: B) | Main model, every experiment | TEXT (BOS reported alongside) | 2048 (`EleutherAI/pythia` README + `pythia-160m.yml`) | 2048 |
| `HuggingFaceTB/SmolLM2-135M` | A (G0); B (replication) | Second architecture, with grouped-query attention. One model: `SmolLM2-135M-8k` is an alias of the same commit and weights. | TEXT | 2048 (`arXiv:2502.02737v1` §3.1 & `config_smollm2_135M.yaml`; HF card table header `"SmolLM2-135M-8k"` and initial commit `_name_or_path` `"135M-lc-100k-12B"` noted; no prose sentence states an 8192 training length for 135M) | 2048 |
| `EleutherAI/pythia-70m`, `pythia-410m` | B | Size replications for E2a, E2b I1, and E3. Needed for H2's "all three sizes" rule. | TEXT | 2048 (`EleutherAI/pythia` README all-sizes statement + per-size `.yml`) | 2048 |
| `marin-community/delphi-2e19-157Mparams-25.8Btokens` | B | QK-norm contrast **conditional on v6 role rule (a)–(c)** (otherwise **QK-norm replication**). | BOS | 4096 (Delphi HF `README.md` `## Training` table: `Sequence length \| 4096`) | 2048 |
| `openai-community/gpt2` (alias `gpt2`) | B | Learned-position anchor (note left-truncation absolute-position-shift confound) | TEXT | 1024 (HF `README.md`: `"The inputs are sequences of 1024 consecutive tokens."`) | 1024 |
| `allenai/OLMo-2-0425-1B` | B, Phase 0 check only | First-token diagnostic (first 8 of the 32 pilot main natural docs in manifest order, asserting ≥ 512 tokens under OLMo-2's tokenizer; descriptive point-value check, no interval computed; re-deriving pilot ρ_V = 1.98). Excluded from E2–E4 unless mean sink mass and median ρ_V both lie within `[min(Pythia-160M, SmolLM2), max(Pythia-160M, SmolLM2)]`. | Phase 0 inclusion check: **BOS** identically for OLMo-2, Pythia-160M, and SmolLM2-135M (with **TEXT** logged alongside); main first-token condition if ever included in E2–E4: **TEXT** (tokenizer adds no BOS: `"Hello world" -> [9906, 1917]`; `OLMo2-1B-stage2-seed42.yaml` + `how-to-tokenize.md`) | 4096 (HF `README.md` + `OLMo2-1B-stage2-seed42.yaml`: `max_sequence_length: 4096`) | 512 (diag) |

Every model and checkpoint loads in `fp32` strictly by pinned 40-character commit SHA (`src/sdpa_dynamics/checkpoint_shas.json`; unknown revisions raise). Training lengths and first-token conditions carry quoted sources from opened documents (never `max_position_embeddings`). **First-token default rule:** where a training recipe does not state chunk-start BOS packing, the main condition follows the tokenizer default (`BOS` if prepended, `TEXT` otherwise), and both conditions are always run and reported.

**Marin v6 role rule (a)–(c):** Measured on the **32 G0 documents at length 512** (uncapped rows `i ≥ 16`). Marin counts as a **capped-temperature contrast** iff all three hold (otherwise described as a **QK-norm replication**):
- (a) `q_norm` and `k_norm` execute in the forward pass;
- (b) max over layers of `G_rms ≤ 3.0` and `B_ℓ ≤ 3.0 √d_h` *(sanity bound only; with `d_h = 128`, unit gains already give `B = 11.3`)*;
- (c) Marin's 95th-percentile per-head spread in its own main condition (`BOS`) is strictly below Pythia-160M's in its own main condition (`TEXT`). *(Alternate conditions — Marin `TEXT`, Pythia-160M `BOS` — plus full 24-head vs. 144-head distributions and medians are reported as non-deciding secondaries.)*
- **RoPE audit:** record full `rope_parameters` and compare instantiated position-independent `rotary_emb.inv_freq` against the Llama-3 RoPE scaling formula (`theta=500000`, `factor=8.0`, `low_freq_factor=1.0`, `high_freq_factor=4.0`, `original_max_position_embeddings=8192`, citing Delphi HF `README.md` `## Model details`). Stop and report on mismatch.

## 3. Data

- Pile test split (`monology/pile-test-val`, `test.jsonl.zst`), read in deterministic file order. Contamination log recorded (held out for Pythia; overlap unverifiable for SmolLM2, GPT-2, Marin).
- Natural text (`pile_set_name != "Github"`): **128 main** and **32 held-out** documents. Code (`pile_set_name == "Github"`): **64 documents**, exploratory only (`--domain code`, Tier B).
- **Compute tiers:** `smoke` (`n_main=2, n_held_out=2, max_len=256, trunc=(256,)`), `pilot` (`n_main=32, n_held_out=32, max_len=512, trunc=(256, 512)`), `full` (`n_main=128, n_held_out=32, max_len=min(2048, eval_max_len), trunc=(256, 512, 1024, 2048)` capped at `1024` for GPT-2). `n_held_out = 32` in both `pilot` and `full`.
- Each main-manifest document has at least **2,100 tokens** under the **4 v6 tokenizers**: Pythia (`EleutherAI/pythia-160m`), SmolLM2 (`HuggingFaceTB/SmolLM2-135M`), Marin (`marin-community/delphi-2e19-157Mparams-25.8Btokens`), and GPT-2 (`openai-community/gpt2`).
- A document is skipped before tokenizing only if its **UTF-8 byte length** is below 2,100 (all four tokenizers are byte-level BPE, so such a document can never qualify).
- Left truncation at `256, 512, 1024, 2048` (`m ∈ {127, 383, 895, 1919}` preceding tokens + fixed **128-token probe window**, equal-length batching, zero padding), under both `BOS` and `TEXT`.
- Position binning: **12 log-spaced bins** over `i = 16..T-1`, dropping head-bins with `< 1,000` rows (`min_bin_rows = 1000`); A1 returns `defined=False` when `< 3` truncation lengths remain (e.g., pilot tier).
- Synthetic controls (Tier B / E2a A3): `64` random non-special token sequences and `16` repeated-token sequences (degenerate edge case).

## 4. Gates (Phase 0, before any experiment)

- **G0 (measurement integrity).** 32 pilot main natural documents, length 512, rows `i ≥ 16` uncapped, `TEXT` and `BOS`, `fp32`, on Pythia-160M and SmolLM2-135M (all layers + Layer 0 reported separately). All must hold:
  - F1–F8 pass, with F2 kernel-matched (SDPA vs. SDPA and eager vs. eager to `1e-4`, plus clean post-exit hook/implementation restoration), F3 exact `2.0x` layer-0 logits at `c = 2` (`rel < 1e-5`), F4 exact 5-point Spearman `p = 2/120`, F5 invariant pos-0 ID (and BOS ID differs from TEXT IDs), F6 held-out global-mean centering, F7 exact 128 probe rows, and F8 verified `fp32` parameters and float buffers;
  - median over heads of per-head mean content-key spread lies in `[0.5, 25.0]`;
  - 95th percentile over heads is `< 50.0`, and all values are finite;
  - share of `(head, row)` pairs at `i ≥ 16` with spread `> 10.0` AND normalized content entropy `h_i > 0.5` is `≤ 1.0%`;
  - Spearman ρ(per-head mean spread, per-head mean content entropy) across heads is `< 0` with permutation `p < 0.05` *(sanity check only; a pass is not cited as evidence of consistency)*.
- **G1 (pilot direction).** Pythia-160M, the 32 pilot main natural documents, length 512, 128 probe rows, pre-final-LayerNorm block 11, `fp32`, `TEXT` primary with `BOS` alongside. The deciding metric is **uncentered** last-layer effective rank `rank(c = 4) − rank(c = 0.25)`, with a 1,000-resample document bootstrap. *(Centered rank diff and 5-point OLS slope are logged as non-deciding diagnostics.)*
  - **Pass:** the `TEXT` 95% interval lies above `0`, AND the `BOS` 95% interval lies above `0` or includes `0` (`BOS` inconclusive, reported explicitly). Run everything.
  - **Fail in TEXT:** the `TEXT` 95% interval includes or lies below `0`. Skip the E2b grid; run only the I3/I4 route decomposition (`--route-only`: context 2048, 9-value `c` sweep, main first-token condition, Pythia-160M and SmolLM2), plus E2a, the E3 static pass, and E4.
  - **BOS reversal:** `TEXT` passes (`ci_low > 0`) but the `BOS` 95% interval lies entirely below `0`. Stop without choosing a branch; the owner decides.
- **Tier B Phase 0 extras:**
  - the Marin audit (QK-norm execution, gains `G_rms`/`B_ℓ`, `rotary_emb.inv_freq` check, 32-doc G0 run, criterion (c));
  - the OLMo-2 diagnostic (run in a subprocess while the parent holds no model; first 8 pilot main natural docs, length 512, ≥ 512-token assertion, matched `BOS` inclusion bracket with `TEXT` alongside, re-deriving pilot ρ_V = 1.98);
  - the 4930 forensic trace (reading exact checkpoint from `results/open_weights/summary.json` and exact `PROMPT_CORPUS` prompts/lengths from `experiments/run_open_weights.py`) plus the Pythia-70M content-key `logit_spread`/`logit_gap` re-derivation across checkpoints.

Raw numbers are written to `results/phase0/gates.json` before any verdict. `gates.json` is never overwritten without `--overwrite`; non-pilot tiers write to a separate path.

## 5. Experiments and pre-registered outcomes

95% document-bootstrap intervals, 1,000 resamples. Primary clustering metric: **centered effective rank**, last layer before the final LayerNorm, 128 probe rows, centered on the held-out global mean (recomputed per model, layer, intervention, and `c`).

| ID | Tier | Experiment | Decision rule (v6) |
|---|---|---|---|
| **E1** | A | Particle-model simulation in `float64` (`12` layers, `η ∈ {0.25, 1}`, `n ∈ {64, 256, 1024}`, `d ∈ {16, 64, 256}`, `16` β auto-extended, `uniform`/`clusters_8`/`planted`, `value=position`/`zero` × `key_bias ∈ {0, 4, 8}`), using shared `c_half`/`γ` on `C_GRID_25` + fixed-gap root-find test (`i ∈ {20, 100, 1500}`). Same-aggregation finite-size γ references recomputed over each bin's actual sampled positions through `C_GRID_25`: fixed gap deterministic (`0.7998` over `16–2047`); Gaussian Monte Carlo (`20` seeds × `≥ 512` samples per bin, reporting mean, SD, and SE: over `16–2047`, mean `0.2250`, SD `0.0137`, SE `0.0031`). | None; produces reference curves. |
| **H1a** | A | E2a on Pythia-160M: `c_half` per head and position bin; `γ` = slope of `ln c_half` against `ln ln i` (report with/without sink-dominated heads `s > 0.9`, Layer 0 separately, and log-space $R^2$ for $\sqrt{2\ln i}/\sigma$ vs. $\ln i / g$). | **Falsified** if the 95% interval for median `γ` (non-positional, uncensored heads) includes `0`. Compare the interval against the per-run same-aggregation finite-size references, not asymptotic `0.5` and `1.0` *(stays strictly two-way as in v6)*. |
| **H1b** | A | E2b I1: every layer scaled by `c`, 9 log-spaced values from `0.25` to `4` (contexts `256` and `2048`; `1024` for GPT-2; `BOS` and `TEXT`); I6 loss-matched controls calibrated on the 32 held-out docs at `c ∈ {0.25, 4}`. | Slope of centered rank against `ln c`. **Falsified** if the 95% interval includes or lies below `0`, or if an I6 control (MLP scaling `α ∈ [0, 1]` with reachability check at `α = 0`, or relative residual noise `sigma_max = 10.0`) gives a same-sign rank change relative to `c = 1` at matched `c` with an overlapping 95% interval. |
| **H1c** | A | E2b I3 (content only, sink mass held at `c = 1`, rows `< 16` untouched) and I4 (sink only). | **Falsified** if the I3 slope 95% interval includes or lies below `0`. If I3 is flat/non-positive and I4 carries a positive effect, report `"through the sink"`. |
| **H3** | A | E4: B1 (mask & renormalize) and B2 (zero without renormalizing) × `c ∈ {0.5, 1, 2, 4}` (both `BOS` and `TEXT`). | Centered-rank loss per unit of removed sink mass against `ln c`. **Falsified** if the slope 95% interval includes `0`, or if the `B1 − B2` 95% interval fails to lie above `0` at every `c`. |
| **D4** | A | E4: exposure-normalized content concentration index after B1 vs. offline mechanical null (`excess = (observed − null) / null`). | **Holds** if the excess 95% interval lies above `0`. **Falsified** if it lies entirely below `−15%`. **Otherwise inconclusive.** |
| **H2** | B | E3: Pythia-160M at 21 checkpoints (`0, 16, 64, 128, 256, 512, 1000–10000` every `1000`, `16000, 32000, 64000, 100000, 143000`); Pythia-70M & 410M at 10 checkpoints (`0, 512, 1000, 2000, 4000, 8000, 16000, 32000, 64000, 143000`); Pythia-160M `seed1`/`seed2` on CUDA; I1 dynamic pass at 8 checkpoints (`0, 512, 1000, 2000, 4000, 8000, 32000, 143000`). | **Holds** if the censored-aware median `ln c_half` over non-positional heads (undefined if ≥ 50% censored on one side) moves toward `0` between step `1000` and the final checkpoint in all three sizes, and ends within a factor of 2 of `c = 1`. If the heads split into two groups, report each separately and state that H2 does not apply to the model as a whole (not a falsification). |
| **D1** | B | E3: per-head lag `t_S − t_V` (`sink mass > 0.3`; `ρ_V < 0.7`), threshold-free half-change lag, exact sign test over non-tied lags (ties reported separately), A5 sensitivity (`0.6/0.8`, `0.2/0.4`), multi-crossing flags. | **Holds** if the lag is positive for a clear majority of sink heads (sign test `p < 0.05`) and non-sink heads do not show the same drop. **Falsified** if `> 25%` of sink heads pass sink mass `0.3` while `ρ_V ≥ 0.7`, or if non-sink heads show the same drop (`share of non-sink heads below 0.7 at final checkpoint ≥ 0.5 × share among sink heads`). |

**Tier B controls and replications:**
- I2 (layer thirds), I5 (target shuffle), and B3–B5;
- E2a A1–A7 and synthetic controls;
- E2b I1 on Pythia-70M/410M, SmolLM2, Marin, and GPT-2;
- E4 replications;
- Code-domain runs (`--domain code`, exploratory);
- E5 remains deferred until E1–E4 are complete and written up.

No multiplicity correction is applied across the 7 primaries, and the report says so. Everything else is exploratory.

## 6. Rules & Stop Conditions

- **No training.** Suite 3 is never cited as evidence.
- **One implementation per metric,** in `src/sdpa_dynamics/metrics.py`.
- **Row 0 is never edited.** Strict `fp32` for all model runs; `float64` in E1.
- **Every number carries `n` and a 95% document-bootstrap interval** (OLMo-2 Phase 0 bracket is the sole descriptive point-value exception).
- **Simulations are reference curves and regression tests** (Fix F10), never verifications of theory.
- **Cross-model comparisons are observational** and list architecture/data/optimizer/tokenization confounds.
- **Verified citations only** (`verify_citations.py`); **6 spec figures** (`make_v2_figures.py`, tier/`n` labels, `--final` guard).
- **Stop-and-report conditions:** Phase 0 halts on G0 failure, G1 failure in `TEXT` (emit `--route-only`), G1 `BOS` reversal (choose no branch), or Marin config/`inv_freq` mismatch. E2a–E4 flag/halt if `> 50%` of heads are censored in E2a or any primary outcome reverses between `BOS` and `TEXT`.
- **Rule changes** are logged in `docs/PREREG_CHANGES.md` with their real dates.
- **Do not commit or push** without the owner's explicit instruction, and add no AI co-author or attribution lines.

## 7. Implementation Checklist & Status

1. **Aligned v6 rules (`docs/PROJECT_SCOPE.md`):**
   - G1 decided by uncentered `rank(4) − rank(0.25)` (logging centered diff & 5-pt OLS slope as non-deciding diagnostics);
   - H1a two-way; 160M E3 list at 21 checkpoints; 70M/410M E3 list at 10 checkpoints;
   - Decision-rule configuration renamed cleanly (`HeadClassDisplayConfig`, `H2RuleConfig`, `H3RuleConfig`, `D1RuleConfig`, `D4RuleConfig`) with no scaling `S1`–`S3` or Sarle `H2BimodalityRuleConfig`;
   - Gaussian finite-size reference runs `20` seeds × `≥ 512` samples per bin (reporting mean, SD, and SE);
   - OLMo-2 Phase 0 bracket uses `BOS` identically across OLMo-2, Pythia-160M, and SmolLM2-135M (with `TEXT` alongside), and OLMo-2's `main_first_token` (if ever included in E2–E4) is `TEXT`.
2. **Correctness & reproducibility fixes (`NEON_CODE_AUDIT.md` & `NEON_CHANGE_ORDER.md`):**
   - `P2`: rebuild main manifest (4 v6 tokenizers) with safe UTF-8 byte-length pre-filter;
   - `P3`: pin `Pythia-160M` (+ `seed1`/`seed2`), `70M`, `410M` and all their E3 checkpoints, `SmolLM2-135M`, `Marin`, `openai-community/gpt2`, and `OLMo-2` by 40-char SHA in `src/sdpa_dynamics/checkpoint_shas.json`;
   - `P4`: single `SmolLM2-135M` entry capped at `2048`;
   - `P5`: `gates.json` overwrite guard (`--overwrite`, separate path for non-pilot tiers, `PREREG_CHANGES.md` hash logged);
   - `P7`: run OLMo-2 in a subprocess while the parent holds no model;
   - `P8`: 4930 trace reads `PROMPT_CORPUS` and exact pilot checkpoint from `results/open_weights/summary.json`, failing loudly if missing;
   - `P11`: real F5, F8 (including float buffers), and F2 (including implementation restoration and zero leftover hooks) checks;
   - `P12`: `validate_eval_context_length` raises on unknown models and checks both training and eval caps;
   - `W3`: fix `PRC-08` (`α ∈ [0, 1]`, `sigma_max = 10.0`) and reject `mlp_scale > 1.0` in `ProbeIntervention`;
   - `W6`: cite each Pythia size's `.yml` and the README all-sizes sentence;
   - `G4`: D1 non-sink `"same drop"` control (`≥ 0.5 × sink share` at final checkpoint);
   - `G9`: implement B5 (head-class and layer-third scopes);
   - `G10`: explicit primary-model selection and full-file `--final` guard in `make_v2_figures.py`;
   - `G11`: E1 in `float64` end-to-end on `C_GRID_25`;
   - `G12`: E1–E4 refuse to run above `smoke` without passing `results/phase0/gates.json`;
   - `G13`: legacy `probe_hf_model`/`probe_loaded_model` marked legacy-only + import-isolation test;
   - `G14`: label pilot `beta_eff` references as pilot-only in `run_open_weights.py`, `PROJECT.md`, `README.md`, and `TEST_INFRA.md`.
3. **Hold Phase 0** until the owner writes `"scope frozen"`.
