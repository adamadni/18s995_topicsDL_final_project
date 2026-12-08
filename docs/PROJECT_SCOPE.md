# Project Overview & Scope Alignment — Temperature, Clustering, and Sinks (Neon Build Spec)

> **Precedence:** Where this document and `NEON_BUILD_SPEC.md` disagree, `NEON_BUILD_SPEC.md` wins.

## 1. What This Project Is

This project empirically tests whether **scaled dot-product attention (SDPA) temperature controls token clustering in the forward pass of trained causal Transformers at a context-length-dependent scale**, and whether **first-token attention sinks buffer sharp heads against over-mixing**.

Every claim is tested on **released, pretrained open-weight causal Transformers with zero training**, building directly on top of the existing `sdpa-dynamics` repository (`src/sdpa_dynamics/`, `experiments/`, `tests/`, `results/`, `figures/`). The theory side is the causal interacting-particle model (Geshkovski et al.; Karagodin, Polyanskiy & Rigollet), analyzed via finite-size simulation in **E1** plus a closed-form finite-size fixed-gap $\gamma$ derivation; the empirical side is measurement and causal intervention in released checkpoints (**E2a–E4**). The bridge between them is one shared, law-free temperature metric, $c_{\mathrm{half}}$, computed with the exact same code on simulated and real heads.

### Core Ground Rules
1. **No training.** The earlier 1.25M-parameter controlled runs (Suite 3) are not extended and are never cited as evidence for any claim here.
2. **Measurement before experiments.** No E1–E4 experiment runs until all Phase 0 fixes (F1–F10) and Gates **G0** and **G1** pass.
3. **Pre-registered falsifiers and acceptance thresholds.** Every hypothesis, gate, and inclusion rule has a fixed criterion declared before running; report outcomes either way without moving thresholds.
4. **Document-level uncertainty on every estimate.** Every reported number carries its sample size $n$, resampling unit (`document`), and 95% bootstrap interval (1,000 resamples); no bare point estimates.
5. **Simulators are regression tests / finite-size reference curves**, never "verifications of theory."
6. **Verified citations only.** Every `arXiv:` ID cited in `docs/experimental_report_v2.md` must be fetched and its title recorded.
7. **Cross-model comparisons are observational** and must list architecture/data/optimizer/tokenization confounds.

---

## 2. The Seven Pre-Specified Primary Hypotheses

Everything outside these seven outcomes is labeled **exploratory**:

| ID | Claim | Primary Outcome | Falsifier / Decision Criterion | Experiment |
|---|---|---|---|---|
| **H1a** | The temperature a head needs to stay sharp grows with context length $i$ as $(\ln i)^\gamma$ | Median $\gamma$ over non-positional, uncensored heads per model (document bootstrap) | 95% CI for $\gamma$ includes $0$. Compare the interval against **finite-size reference $\gamma$ values recomputed through the exact same bin-averaging & 25-point-grid interpolation over each bin's actual distribution of sampled $i$** (deterministic closed-form fixed-gap + 5-seed Monte Carlo Gaussian with $\ge 512$ samples/bin), rather than asymptotic $0.5$ / $1.0$ | **E2a** |
| **H1b** | Raising attention temperature reduces residual clustering in the forward pass | OLS slope of last-layer centered effective rank (pre-final-LN, 128 probe rows) vs. $\ln c$ under all-layer scaling (**I1**) | 95% CI includes $0$ or lies below $0$ in main model (`pythia-160m`), OR a loss-matched control (**I6** MLP scaling or relative residual noise) produces the same change — defined as same sign of last-layer rank change relative to $c=1$ at matched $c$ with overlapping 95% document-bootstrap intervals | **E2b** |
| **H1c** | That effect runs through sharper content attention rather than higher sink mass | Same OLS slope under content-only temperature (**I3**, sink mass held fixed at $c=1$ value) | 95% CI includes $0$ or lies below $0$. *(If I3 is flat/non-positive and I4 carries a positive effect, report that temperature acts on clustering through sinks.)* | **E2b** |
| **H2** | Training moves heads toward their own entropy transition ($c_{\mathrm{half}} = 1$) | Censored-aware median $\ln c_{\mathrm{half}}$ over non-positional heads across checkpoints (undefined if $\ge 50\%$ censored on one side) | Drifts away from $0$ between step 1,000 and final checkpoint, or ends outside a factor of 2 of $c=1$ across Pythia 70M/160M/410M. *(If the head distribution splits bimodally, report the two groups separately and state that H2 does not apply to the model as a whole — this is not a falsification.)* | **E3** |
| **H3** | First-token sinks protect against over-mixing, increasingly at higher temperature | Last-layer rank loss per unit of removed sink mass under mask-and-renormalize (**B1**) vs. $\ln c$, and gap **B1 − B2** (zero without renormalizing) | Slope vs. $\ln c$ CI includes $0$, or **B1 − B2** CI fails to stay $> 0$ at every $c$ | **E4** |
| **D1** | In sink heads, OV value shrinkage precedes attention concentration | Per-head lag $t_S - t_V$ (value ratio $< 0.7$ vs. sink mass $> 0.3$, plus threshold-free half-change lag & exact sign test) | $> 25\%$ of sink heads cross sink mass $0.3$ while value ratio $\rho_V \ge 0.7$, or non-sink heads show the same drop | **E3** |
| **D4** | Removing the first-token sink relocates concentration beyond arithmetic renormalization | Excess concentration index `(observed − null) / null` after **B1** vs. offline mechanical null | 95% CI lies entirely below $-15\%$ (holds if CI lies $> 0$; otherwise inconclusive) | **E4** |

---

## 3. Contribution of Each Experiment (Theory ↔ Empirics)

| Experiment | Question | Role & Contribution |
|---|---|---|
| **Finite-size $\gamma$ derivation (in hand)** | Why do naive scaling fits at $n \le 2048$ differ from asymptotic $\log n$ vs. $\sqrt{\log n}$ laws? | Exact same-aggregation references computed via `compute_finite_size_gamma_refs` (`C_GRID_25`, $h = 0.5$, 12 log-spaced bins over every bin's actual $i$ distribution, 5 seeds $\times$ 512 MC samples/bin): over **16–2047** ($T=2048$), **fixed-gap** $= \mathbf{0.7998}$ (deterministic, vs. asymptotic $1.0$) and **i.i.d. Gaussian** $= \mathbf{0.2409 \pm 0.0097}$ (5-seed range $[0.2299, 0.2563]$, vs. asymptotic $0.5$); over **16–1023** ($T=1024$), fixed-gap $= \mathbf{0.7826}$ and Gaussian $= \mathbf{0.2358 \pm 0.0140}$ ($[0.2180, 0.2497]$); over **16–511** ($T=512$), fixed-gap $= \mathbf{0.7691}$ and Gaussian $= \mathbf{0.2281 \pm 0.0187}$ ($[0.1997, 0.2511]$). |
| **E1** | What does the causal particle model predict at finite depth and context in real-head units? | **Theory reference.** Converts asymptotic theorems into finite-size reference curves (content entropy, $c_{\mathrm{half}}$, $\gamma$, effective rank vs. logit spread $\sigma$) and models attraction ($v_0 = x_0$) vs. no-op ($v_0 = 0$) sinks. |
| **E2a** | How far is each trained head from its entropy transition, and does context length set that scale? | **Empirics testing theory's scaling assumption.** Measures law-free $c_{\mathrm{half}}$ so $\gamma$ is an output, comparing spread-limited vs. gap-limited logit models across heads (plus exploratory code-domain check). |
| **E2b** | Does altering temperature inside a trained model change residual clustering, and by which route? | **Causal test of particle-model clustering.** Separates content sharpness (**I3**) from sink mass (**I4**), sharpness from target identity (**I5**), and temperature from generic loss damage (**I6**). |
| **E3** | Where do heads sit relative to their transition over training, and in what order do value shrinkage and sinks appear? | **Connects temperature scale to training dynamics.** Tracks $c_{\mathrm{half}}$ trajectories and per-head $t_S - t_V$ lags across Pythia checkpoints (21 checkpoints on 160M; 10 checkpoints `[0, 512, 1000, 2000, 4000, 8000, 16000, 32000, 64000, 143000]` on 70M & 410M; + seed variants on CUDA). |
| **E4** | What does the first-token sink do, and does its role grow with temperature? | **Tests the over-mixing / no-op account** across temperature $c$, separating sink removal (**B2**) from forced mixing (**B1**), recreating attraction sinks (**B4**), and testing sink relocation against an exact mechanical null (**D4**). |
| **E5 (deferred)** | Is clustering driven more by attention sharpness or by what heads write ($W_{OV}$/MLP)? | Tests the value-matrix lever on the same loss-matched scale as E2b. Deferred until E1–E4 are complete and written up. |

---

## 4. Scope & Execution Boundary (This VM vs. External GPU)

This VM is **CPU-only (2 vCPUs, 7.8 GiB RAM)**. Work is split cleanly across two phases:

### In Scope Now (Implemented & Verified Here Before Scope Freeze)
1. **Core library (`src/sdpa_dynamics/`)**: `data.py` [NEW] (with full `MODEL_SPECS` sourced strictly from opened papers/configs/model cards — never `max_position_embeddings` — plus separate `HuggingFaceTB/SmolLM2-135M-8k` entry and `validate_eval_context_length` guard), `stats.py` [NEW] (including configurable `DecisionRuleConfig` for S1, S2, S3, H2-bimodality, and D1), `metrics.py` [MODIFY], `probe_hf.py` [MODIFY], `theory_sim.py` [MODIFY].
2. **Experiment & Tooling CLIs (`experiments/`)**: `run_phase0_gates.py`, `run_e1.py`, `run_e2a.py` (`--domain natural|code`, `--rules-config`), `run_e2b.py` (`--domain natural|code`, `--route-only`, `--rules-config`), `run_e3.py` (auto-enables Pythia seed variants on CUDA, `--rules-config`), `run_e4.py` (`--rules-config`), `make_v2_figures.py` (6 spec figures, tier/$n$ labels, refuses `--final` on non-full output), `verify_citations.py`.
3. **Packaging & Docs**: Plain `torch` dependency (CUDA-enabled Linux PyPI wheels) pinned to tested versions + `zstandard` + `pyarrow` in `pyproject.toml`; CPU-only install and GPU handoff documented in `README.md`; Fix F10 (`"regression tests"` wording); this scope document at `docs/PROJECT_SCOPE.md`; full rule-change log at `docs/PREREG_CHANGES.md`.
4. **Verification Executed Now (Hold Before Phase 0)**:
   - Full unit + E2E test suite (`uv run pytest tests/unit tests/e2e/ -v`), including F1–F8, kernel-matched F2, GQA parity, I3/I4 layer-0 & loss checks, I5 shuffle conservation, E4 layer-0 mechanical-null identity, fixed-gap exact root-find, G1 centered-rank OLS slope decision logic, `MODEL_SPECS` long-context guard, configurable S1/S2/S3/H2-bimodality/D1 overrides, and smoke-tier end-to-end pipeline through `make_v2_figures.py`.
   - **Stop after the test suite passes.** Do **NOT** execute `experiments/run_phase0_gates.py` until the project owner explicitly confirms the scope is frozen.
5. **Phase 0 Execution (Once Scope Freeze Is Confirmed)**:
   - Live Phase 0 run (`experiments/run_phase0_gates.py --device cpu --tier pilot`): Marin QK-Norm, gain & RoPE frequency audit + Marin run on the 32 G0 docs (len 512, uncapped `BOS` & `TEXT`), memory-safe OLMo-2 diagnostic (first 8 of the 32 pilot main natural docs in manifest order, len 512, `TEXT` main & `BOS` secondary), forensic trace of the pilot's `4930` value on its exact pilot checkpoint/prompt + Pythia-70M re-derivation, **Gate G0** (32 pilot main natural docs, length 512, uncapped rows $i \ge 16$, `TEXT` & `BOS`), and **Gate G1** (`pythia-160m`, 32 pilot main + 32 held-out natural docs, length 512, `TEXT` primary + `BOS` alongside, **centered-rank OLS slope over $c \in \{0.25, 0.5, 1, 2, 4\}$** deciding G1; `rank(4) - rank(0.25)` and uncentered rank logged as diagnostics only).
   - **Hard stop after Phase 0 Gates G0/G1** so the owner can review gate outcomes, finalize S1/S2/S3/H2-bimodality/D1 rules, and launch E1–E4 on GPU.

### Explicitly Out of Scope for This Pass
- Running Phase 0 (`run_phase0_gates.py`) prior to explicit scope-freeze confirmation.
- Running full or pilot **E1, E2a, E2b, E3, or E4** experiments (reserved for external GPU run after Phase 0 and rule freeze).
- Writing final `docs/experimental_report_v2.md` results.
- Implementing **E5** (`experiments/run_e5.py`) — deferred per spec until E1–E4 are complete and written up.
- Any model training or extensions to Suite 3.

---

## 5. Model Roster & Pre-Registered Inclusion / Role Rules

> **First-token default rule:** When a model's training recipe does not explicitly document chunk-start BOS packing, its main first-token condition defaults to what its tokenizer produces on plain text (`BOS` if prepended, `TEXT` otherwise). Both conditions are always run and reported for every model.
>
> **Training-length rule:** Training context lengths are sourced strictly from opened papers, training configs, or model cards — **never** from `config.json` `max_position_embeddings`. Code enforces `validate_eval_context_length(model_id, seq_len)` so no model is ever evaluated beyond its documented training length.
>
> **Configurable rules pending freeze:** Decision rules for **S1, S2, S3, H2-bimodality, and D1** are parameterized via `DecisionRuleConfig` (`--rules-config`), not hard-coded; their final values will be frozen prior to any GPU run (see `docs/PREREG_CHANGES.md`).

| Model | Role | Main Condition & Training Length (with Opened Sources) | Eval Cap | Pre-Registered Rules |
|---|---|---|---|---|
| `EleutherAI/pythia-160m` (`stepN`, + `seed1`/`seed2` on CUDA in E3) | Main model (all experiments) | **`TEXT`** (`inferred from tokenizer default (BOS added: no; [12092, 1533]); recipe does not state chunk-start BOS packing`); training length **`2048`** (opened `EleutherAI/pythia/models/160M/pythia-160m.yml`: `"seq-length": 2048`) | 2048 | Report `BOS` alongside |
| `EleutherAI/pythia-70m`, `EleutherAI/pythia-410m` | Size replications (E2a, E2b I1, E3) | **`TEXT`** (same tokenizer/recipe); training length **`2048`** (Pythia suite recipe, `pythia-160m.yml`) | 2048 | E3 10-checkpoint list: `[0, 512, 1000, 2000, 4000, 8000, 16000, 32000, 64000, 143000]` |
| `HuggingFaceTB/SmolLM2-135M` | Different-recipe replication (GQA 9Q/3KV); kept for **G0 and main manifest** | **`TEXT`** (`inferred from tokenizer default (BOS added: no; [19556, 905]); SmolLM2 paper & model card do not state chunk-start BOS packing`); training length **`2048`** (opened SmolLM2 paper `arXiv:2502.02737v1` §3.1/§6; never inferred from `max_position_embeddings`) | 2048 | Report `BOS` alongside; capped at `2048` by `validate_eval_context_length` |
| `HuggingFaceTB/SmolLM2-135M-8k` | Separate **long-context** entry (`> 2048` up to `8192`) | **`TEXT`** (same tokenizer/recipe); training length **`8192`** (opened HF `README.md` table `SmolLM2-135M-8k`, `arXiv:2502.02737v1` §4.6 2k→8k extension, HF initial commit `d6a5589c23` `_name_or_path` `135M-lc-100k-12B`; note HF Hub currently resolves both IDs to commit `93efa2f097d5`) | 8192 | Separate `MODEL_SPECS` entry for long-context runs only (not in main manifest tokenizer list) |
| `marin-community/delphi-2e19-157Mparams-25.8Btokens` | Capped-temperature contrast **conditional on pre-registered gain rule** (`qwen3`, 24 heads) | **`BOS`** (`inferred from tokenizer default (BOS added: yes; <|begin_of_text|> id 128000); recipe does not state chunk-start BOS packing`); training length **`4096`** (opened Delphi HF `README.md` `## Training` table: `Sequence length \| 4096`); RoPE recipe: opened `README.md` `## Model details` (`RoPE (θ = 500000, Llama 3-style scaling)`) | 2048 | Confirm `q_norm`/`k_norm` execute, verify instantiated `rotary_emb.inv_freq` matches the Llama-3 RoPE scaling formula, and compute per-layer $G_{\mathrm{rms},\ell}$ and $B_\ell$. Counts as a **capped-temperature contrast** iff (a) `q_norm`/`k_norm` execute, (b) $\max_\ell G_{\mathrm{rms},\ell} \le 3.0$ and $\max_\ell B_\ell \le 3.0\sqrt{d_h}$ (sanity bound), and (c) on the 32 G0 docs at length 512 in each model's own main condition (Marin `BOS` vs. Pythia-160M `TEXT`), Marin's 95th-pct per-head spread is strictly below Pythia-160M's. Otherwise described as a **QK-norm replication**. |
| `gpt2` | Classic anchor | **`TEXT`** (`inferred from tokenizer default (BOS added: no; [15496, 995]); recipe does not state chunk-start BOS packing`); training length **`1024`** (opened HF `README.md`: `"The inputs are sequences of 1024 consecutive tokens."`) | 1024 | Note truncation position-shift confound |
| `allenai/OLMo-2-0425-1B` | Phase 0 diagnostic only ($\le 512$ tok, `fp32`, streaming) | **`TEXT`** (`"Hello world" -> [9906, 1917]`; opened `allenai/OLMo/configs/official-0425/OLMo2-1B-stage2-seed42.yaml` sets `eos_token_id=100257` with no `bos_token_id`, and opened `allenai/olmo-cookbook/docs/how-to-tokenize.md` appends document-end EOS without chunk-start BOS); training length **`4096`** (opened HF `README.md` + `OLMo2-1B-stage2-seed42.yaml` `max_sequence_length: 4096`) | 512 (diag) | **Pre-registered inclusion rule (descriptive point-value check — no interval computed; strict because a 2-model interval is narrow):** Measured on the **first 8 of the 32 pilot main natural documents in manifest order** at length 512 under **`TEXT` (main)** — with `BOS` logged alongside — identically for OLMo-2, Pythia-160M, and SmolLM2-135M (asserting every one of the 8 docs has $\ge 512$ tokens under OLMo-2's tokenizer). Stays excluded from E2–E4 unless OLMo-2's mean sink mass and median OV value ratio $\rho_V$ both lie within `[min(Pythia-160M, SmolLM2), max(Pythia-160M, SmolLM2)]` (also re-deriving the pilot's $\rho_V = 1.98$). |

---

## 6. Stop-and-Report Conditions

- **During Phase 0 (once scope freeze is confirmed):**
  1. **Gate G0 fails:** Halt and report immediately.
  2. **Gate G1 fails in `TEXT`** (**centered-rank OLS slope over $c \in \{0.25, 0.5, 1, 2, 4\}$** has 95% document-bootstrap CI including or lying below `0`): Halt, report, and emit the spec's G1-failure GPU branch (`run_e2b.py --route-only` + E2a + E3 static + E4). *(`rank(4) - rank(0.25)` and uncentered rank are diagnostics only and do not decide G1.)*
  3. **Gate G1 passes in `TEXT` but reverses in `BOS`** — defined strictly as the **`BOS` centered-rank OLS slope 95% CI lying entirely below `0`**: Halt and report **without choosing a branch**; leave the decision to the project owner. *(If the `BOS` 95% CI includes `0`, that is **BOS inconclusive**, not a reversal: proceed on the pass branch and report `BOS` as inconclusive.)*
  4. **Marin Delphi config/forward (including instantiated `rotary_emb.inv_freq` vs. Llama-3 RoPE scaling formula) contradicts pilot/recipe labels:** Halt and report immediately.
- **During E2a–E4 (external GPU run):** Halt/flag if more than half of a model's heads are censored in **E2a**, or if any primary outcome reverses between `BOS` and `TEXT`.
