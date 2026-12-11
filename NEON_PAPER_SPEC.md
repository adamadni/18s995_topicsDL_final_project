# Neon Paper Spec — the 18.S995 writeup

Dec 11, 2026. Written against `main` at `556324b`.

## What to produce

A PDF writeup of this project in the style of a NeurIPS/ICML workshop paper, plus its LaTeX source. The course instructions, verbatim:

> In addition to the presentation, each group should submit a PDF writeup of their results by Thursday, December 10. Like the presentation, it should cover related work, your complementary contribution, and a very brief section on future directions. Cite relevant references throughout. The intended style is a NeurIPS/ICML workshop paper, and there is no fixed page limit. LLM use is allowed, but please note which parts of the writeup were LLM-generated. For example, it's fine to include a complicated LLM-generated proof, as long as you mark it as such.

The owner's one added requirement: it must not read like a generated paper. Most of this spec is about that. The reader is a course instructor who works on the particle-model theory, knows the Geshkovski/Karagodin/Chen papers better than we do, and will notice padding, overclaiming and citations nobody opened.

No new experiments. No GPU. Everything in the paper comes from result files already on `main`.

## The argument

The whole paper is these four statements, in this order. If a paragraph does not serve one of them, cut it.

1. The particle-model literature predicts that attention temperature sets how fast tokens cluster, on a scale tied to context length. We test that inside released checkpoints by scaling attention logits and by measuring, per head, the scale at which its attention goes from diffuse to concentrated.
2. **The direction survives.** Sharpening attention in Pythia-160M raises the effective rank of the last-layer residual stream, flattening it lowers the rank, and nearly all of the effect comes from attention over content tokens and almost none from the first-token sink.
3. **The context-length scaling does not.** The exchangeable-key models predict that the temperature a head needs grows with context length. In both models we measured it shrinks. The simulated particle model, run through the same code, follows the prediction, so the measurement is not what fails.
4. **Sinks are not the theory's anchor.** The first-token attractor of the causal particle model pulls tokens toward itself. Sinks in trained heads write almost nothing. Putting an attracting value into the real model's first position produces the collapse the theory describes, and removing the real sink changes rank by under one unit.

Then what was not run, and three sentences of future work.

## Results ledger

Every number in the paper comes from the file named here. Re-read each value from the file when you write it; the "value" column is what I read on Dec 11 and is a cross-check. If a file disagrees with this table, the file wins and you tell the owner.

Tier matters. "Full" is 128 documents at 2,048 tokens. "Pilot" is 32 documents at 512 tokens. State the tier wherever a number appears.

### Temperature intervention (pilot tier)

Source: `results/pilot/e2b/e2b_pythia-160m_natural.json`, `results/pilot/e2b/e2b_marin-delphi-157m_natural.json`. Do not use `results/pilot/e2b/summary_natural.json`: the Marin run overwrote it and it lists one model.

| Quantity | Value | Key |
|---|---|---|
| Pythia-160M, all heads scaled: centered effective rank at c = 0.25, 1, 4 | 51.4, 81.5, 90.6 (of 128) | `I1.TEXT_ctx512.points[*].erank_centered` |
| Slope of that rank against ln c | 16.4 [15.3, 17.5] | `I1.TEXT_ctx512.slope_erank_centered` |
| Same slope, content keys only (sink mass held at its c = 1 value) | 15.4 [14.3, 16.6] | `route_I3_I4.I3.slope_erank_centered` |
| Same slope, sink mass only | 0.31 [0.20, 0.43] | `route_I3_I4.I4.slope_erank_centered` |
| Slope by layer third: early, middle, late | 8.5, 8.2, 1.0 | `I2.*.slope_erank_centered` |
| Loss at c = 0.25, 1, 4 (nats) | 5.82, 2.52, 3.54 | `I1.TEXT_ctx512.points[*].loss` |
| Content attention shuffled among keys at c = 1: rank, loss | 78.7, 6.28 | `I5.c_1.0` |
| MLP-attenuation control: rank change at the c = 0.25 and c = 4 loss targets | +3.0, +1.3 | `I6.mlp_c*.delta_erank_vs_c1` |
| Residual-noise control: rank change | +34.5, +25.3 | `I6.noise_c*.delta_erank_vs_c1` |
| Marin Delphi-157M, all heads scaled: slope | 37.6 [36.9, 38.2] | `I1.BOS_ctx512.slope_erank_centered` |

Three things in these files that must appear in the text:

- **The controls did not match loss on the evaluation documents.** The MLP control aimed at 5.82 nats and reached 3.70; the noise control reached 5.38. They were calibrated on the held-out set. Report achieved against target (`I6.*.main_achieved_loss`, `main_target_i1_loss`) and call them partial controls.
- **Shuffling which content keys get the attention leaves rank almost unchanged (81.5 → 78.7) while loss goes from 2.5 to 6.3.** Effective rank responds to how concentrated attention is and hardly at all to what it is concentrated on. This limits what rank can mean as a measure of useful structure. Say so in the results, where the reader meets the number.
- **Marin has no route split and no loss-matched control** (`h1c_decision.evaluated` is false, `I6` is empty). Its result is direction only.

### Context-length scaling (full tier)

Source: `results/full/e2a/e2a_pythia-160m_natural.json`, `results/full/e2a/e2a_marin-delphi-157m_natural.json`, and the `_heads.csv` beside each.

| Quantity | Pythia-160M | Marin Delphi-157M |
|---|---|---|
| Median γ over non-positional heads, main first-token condition | −0.246 [−0.290, −0.217] | −0.476 [−0.516, −0.441] |
| Other first-token condition | −0.248 [−0.289, −0.219] | −0.416 [−0.459, −0.372] |
| Left-truncation (same probe tokens, four context lengths) | −0.200, no interval | −0.369, no interval |
| Random-token inputs, 64 sequences | −0.462 [−0.510, −0.413] | −0.554 [−0.586, −0.508] |
| Finite-size reference, one key at a fixed gap | 0.800 | 0.800 |
| Finite-size reference, i.i.d. Gaussian logits | 0.225 (SD 0.014, 20 seeds) | same |
| Heads: total, positional, share censored | 144, 10, 3.7% | 24, 7, 0% |

Handling:

- **The JSON flag is wrong about its own data.** `h1a_decision.falsified_includes_zero` is `true` in both files while both intervals lie entirely below zero. Do not repeat the flag. Describe the interval.
- **The pre-specified rule did not anticipate this outcome.** It said the hypothesis holds if the interval excludes zero, having a positive exponent in mind. The interval excludes zero on the negative side. Write exactly that: context dependence is present, with the opposite sign to the one predicted, and the rule as written had no case for it.
- **γ is defined through entropy divided by ln i.** A head whose attention spreads over a fixed number of keys regardless of context has constant entropy, falling normalized entropy, and therefore negative γ. That is a candidate explanation, and it is untested: per-position-bin entropies were not saved. Offer it in one or two sentences as a hypothesis and put the check in future work. Do not present it as the finding.
- **The predictor comparison** (`predictor_r2_log_space`: gap 0.986 against spread 0.930 in Pythia; 0.870 against 0.006 in Marin). Before using it, read `src/sdpa_dynamics/metrics.py` and `experiments/run_e2a.py` and state in the paper what the R² is computed over. The gap is a maximum over keys and grows with the number of keys by construction, so the comparison is weaker than the numbers look. If you cannot say in one sentence what it shows, leave it out.

### Simulation and finite-size references (full tier)

Source: `results/full/e1/e1_results.json`.

| Quantity | Value | Key |
|---|---|---|
| Fixed-gap reference γ at n = 64, 256, 1024 | 0.690, 0.744, 0.783 | `finite_size_gamma_refs_by_n` |
| Gaussian reference γ at n = 64, 256, 1024 | 0.176, 0.193, 0.217 | same |
| Simulated particle model, uniform start, d = 256: γ at n = 64, 256, 1024 | 0.711, 0.757, 0.795 | `theory_gamma_grid` |
| Simulated last-layer rank against β (n = 1024, d = 64, η = 1, uniform start) | 1.5 for β ≤ 2.5; 30.7 at β = 6.35; 59.5 for β ≥ 10 | `curve_rows` |
| First token with value = its position, key bias 8, β = 2: sink mass, rank, cosine to first token | 0.85, 1.04, 1.00 | `first_token_variants` |
| Same with value = 0 | 0.85, 63.2, 0.01 | same |

What these are for:

- The asymptotic exponents are 1 and 1/2. Over the range a 2,048-token model can reach they are 0.80 and 0.23. Any comparison against 1 and 1/2 at this scale is off by a known amount. This is the paper's small theoretical contribution; the derivation goes in an appendix (see LLM disclosure).
- The simulated particle model lands on the fixed-gap reference (0.795 against 0.783 at n = 1024), because each token's own key has the largest logit. That is the mechanism behind the log n law in Chen et al. It also means the spec's guess that uniform tokens would look Gaussian was wrong; say so in a clause.
- The simulator is a reference curve and a test of the metric code. It reproducing a property of itself is not evidence about transformers. Never write that it "verifies" or "confirms" theory.

### Sinks (pilot tier)

Source: `results/pilot/e4/e4_pythia-160m.json`, `results/pilot_addons/e4/e4_marin-delphi-157m.json`, head CSVs from the full-tier run above.

| Quantity | Value |
|---|---|
| Pythia-160M: heads with sink mass above 0.3, of 144 (full tier, main condition) | 1 |
| Pythia-160M: mean sink mass over heads; median value ratio (full tier, head CSV) | 0.075; 0.35 |
| Marin: heads with sink mass above 0.3, of 24 (BOS); median value ratio | 4; 0.31 |
| Pythia, mask the first token and renormalize, c = 1: rank change | 0.04 [−0.01, 0.09] |
| Pythia, zero the first token's weight without renormalizing, c = 1: rank change | 0.34 [0.16, 0.54] |
| Pythia, replace the first token's output with its own residual vector (the theory's attracting sink): rank change, loss change | 9.5 [7.4, 11.9]; +0.39 nats |
| Rank loss per unit of removed mass against ln c: Pythia, Marin | −0.14 [−2.28, 1.91]; −3.33 [−5.28, −1.26] |
| Concentration beyond the renormalization null at c = 1: Pythia, Marin | 0.47 [0.03, 0.99]; 0.92 [0.77, 1.08] |

Handling:

- **Lead with the fact that Pythia-160M barely has sinks.** One head in 144. The ablation removes about 0.13 of attention mass per row. A null result on rank is what that predicts, and it says little about models with strong sinks.
- **The hypothesis that sinks matter more at high temperature is not supported in either model.** In Marin the slope is negative with an interval excluding zero.
- **The Pythia concentration number is fragile; Marin's is not.** The reported excess is a mean of per-document ratios. In Pythia that is 0.47, while the means themselves are 0.147 observed against 0.144 under the null, about 2%. Report both and call the Pythia result inconclusive. In Marin with a BOS first token the two agree (0.92 against 0.88 from the means: 0.029 observed, 0.015 null), so attention does re-concentrate beyond what renormalizing explains. Marin with a text first token has the Pythia problem (0.14 against 0.05).
- The attracting-sink replacement is the clean result here. Pair it with the two simulation rows above: same sink mass, opposite outcome, decided by what the first token writes.

### Not run

Say this once, plainly, in the paper: the training-checkpoint experiment (the hypotheses about where heads sit over training and whether value shrinkage precedes sink formation) was not run. The intervention and the sink ablations were run at pilot tier only. SmolLM2, GPT-2, Pythia-70M and Pythia-410M were not run. The reason is in `docs/RUN_LOG.md` §4.

### Off limits

- `results/theory_sim/`, `results/open_weights/`, `results/controlled_train/`, their figures, and `docs/experimental_report.md`. These are the first pilot, with known measurement errors (a logit spread of 4,930, five prompts, a mislabelled architecture). No number from them appears in the paper.
- `figures/slides/`. Slide figures have headline titles and slide fonts. Remake them.
- Anything about optimizers, normalization placement or QK-norm causing a difference between models. Nothing here tests it.
- Marin as a "capped-temperature" model. Phase 0 classified it as a QK-norm replication (`results/phase0/gates.json`, `marin_audit.role_classification`): its learned gains put the logit bound at 39.5, or 3.5√d_head, well above ln 2048 ≈ 7.6. Its measured logit spread is much smaller than Pythia's (95th percentile 2.8 against 35.4). Report that as a measurement and nothing more.

## Structure

Target five to six pages of main text, then references, then appendices. Shorter is better than padded.

| Section | Length | Content |
|---|---|---|
| Abstract | 120–150 words | The question, what was done, the three findings each with one number, what was not done |
| 1. Introduction | under 1 page | The prediction being tested and why it is not obviously true in a trained model; what the paper does; the findings stated as plainly as in "The argument" above. No contributions bullet list, no roadmap paragraph |
| 2. Background and related work | about 1 page | See "Related work" below |
| 3. Setup | about 1 page | Models, data, the probe-window design, the three or four quantities actually used in the results (content entropy, the half-entropy scale and γ, centered effective rank, sink mass and value ratio), the interventions used. Define each once, in words and one formula |
| 4. Results | 2–2.5 pages | 4.1 temperature and rank; 4.2 context-length scaling; 4.3 sinks. One figure each |
| 5. Limitations and what was not run | one third of a page | Specific to this study: pilot tier, two models, weak sinks in the main model, unmatched controls, rank insensitive to targets, forward-pass interventions on a model never trained at that temperature |
| 6. Future directions | 4–6 sentences | The instructions say very brief. Three items at most: save per-position entropies to test the fixed-support explanation; rerun the sink ablations in a model with strong sinks; the training-checkpoint experiment |
| Statement on LLM use | see below | |
| References | | |
| A. Finite-size derivation | | Marked LLM-generated |
| B. Deviations from the pre-specified plan | half a page | A plain table from `docs/PREREG_CHANGES.md` and `docs/RUN_LOG.md` §4: what was planned, what changed and when relative to seeing data, what was dropped |
| C. Extra tables | | First-token conditions side by side, layer-third breakdown, remaining ablations |

## Related work

This section is where a generated paper is easiest to spot, so the rules are strict.

- **At most about 20 references in the whole paper.** `docs/literature_review.md` has 56. It is background reading, not a bibliography. Several of its entries have no authors or no title, and none of its arXiv IDs has been checked.
- **Cite a paper only if you opened it in this session** and the sentence citing it states something you read there. For each one, record the ID, the fetched title and the passage or abstract sentence that supports the claim, in `paper/references_verified.json`. Run `experiments/verify_citations.py` on the final `.tex` and `.bib`; every cited ID must resolve to the title in the bibliography.
- **If you cannot open a paper, drop the citation and the sentence that needed it.** Do not cite from memory. Do not cite the unsigned entries (review items 5, 21, 22) or the anonymous OpenReview submission.
- **Organize by idea.** Three short paragraphs, each making a point this paper then uses:
  1. Attention as interacting particles: clustering, metastability, the causal model and its first-token attractor. What these results say about temperature, stated precisely: in the V = I model temperature changes how long multi-cluster states last, and every trajectory still ends in one cluster.
  2. Why a critical scale depends on context length: the identity-versus-collapse transition at β ≍ log n, and the Gaussian-logit picture that gives √(log n). State what each assumes about how logits are distributed over keys, since Section 4.2 measures exactly that.
  3. Sinks in trained models: emergence during training, small value vectors, the over-mixing account.
- **Core set, all to be opened and checked:** Geshkovski et al., *A mathematical perspective on Transformers* (2312.10794); Geshkovski et al., *Dynamic metastability* (2410.06833); Karagodin, Polyanskiy, Rigollet, *Clustering in causal attention masking* (2411.04990); Chen, Lin, Polyanskiy, Rigollet, *Critical attention scaling* (2510.05554); Giorlandino and Goldt (2505.24333); Zhai et al. (2303.06296); Xiao et al. (2309.17453); Gu et al. (2410.10781); Barbero et al. (2504.02732); Biderman et al. for Pythia; the model card for Marin Delphi.
- **Earlier appearances of a log n logit scale.** The review misses these. Find them, open them, and cite those that check out, in one or two sentences: Hahn (2020) on the limits of bounded-logit self-attention; Chiang and Cholak (2022), who scale logits by log n to get around it; Veličković et al. (2024), *softmax is not enough*, on dispersion with bounded logits; Henry et al. (2020), whose QK-norm gain is initialized from sequence length. If the paper credits the log n scale to Chen et al. alone, a reader who knows this literature will notice.
- For Giorlandino and Goldt, note that it is a theory of networks at initialization. We apply its logit model as a reference, not its conclusions.

## Prose rules

Read the draft against this list before building the PDF. Each item is something a reader uses to identify generated text.

**Say what happened, with the number.** "Scaling logits by 4 raises effective rank from 81.5 to 90.6" is a sentence. "Temperature exerts a strong influence on representational geometry" is not. If a sentence would survive in a paper about a different project, delete it.

**Calibrate once, in the place it applies.** A result supported at pilot tier in one model is described that way where it is reported. Do not attach "may", "suggests" or "appears to" to every claim, and do not write "confirms", "demonstrates", "establishes" or "proves" about any empirical result here.

**Words and constructions to remove on sight.**

- Intensifiers and praise: novel, comprehensive, rigorous, robust, striking, remarkable, crucial, key, fundamental, rich, deep, powerful, elegant, sharp (except of attention), clean (of a result).
- Signposting: "it is worth noting", "importantly", "notably", "interestingly", "in summary", "taken together", "we now turn to", "the remainder of this paper".
- Staged reveals: "the answer is", a rhetorical question followed by its answer, a colon before a punchline, a short quotable sentence closing a paragraph.
- Denying a claim nobody made in order to supply the right one ("this is not X but Y"). State Y.
- Groups of three used for rhythm. Count the items you have.
- Metaphor where a literal phrase exists: landscape, lens, bridge, anchor (except the theory's first token, and then define it), tension, interplay, shed light, pave the way.
- Em dashes. Use commas, parentheses or two sentences.
- Bold inside paragraphs. No bolded lead-ins on list items. No lists in the introduction, related work or results.

**No project-internal vocabulary.** The reader has not seen the build spec. None of these may appear in the paper: H1a, H1b, H1c, H2, H3, D1, D4, E1–E5, I1–I6, B1–B5, A1–A7, G0, G1, F1–F10, PRC-nn, "tier", "pilot" as a label, "Neon", "Suite 3", "owner call", "scope freeze", "gate". Describe each thing by what it does: "scaling every head's logits", "masking the first token and renormalizing". "Pilot" becomes "32 documents of 512 tokens". If you need a handle for something used repeatedly, define a two- or three-word name once and keep to it.

**One term per thing.** Choose "logit scale c" and never also call it temperature, inverse temperature, β_eff and sharpness in different paragraphs. Say once that c multiplies the logits, so larger c is sharper attention and corresponds to larger β in the particle model. Choose "first token" or "position 0" and keep it.

**Numbers.** Two or three significant figures. Interval in brackets after the estimate. State n and document length the first time a result block is introduced, and afterwards only when they change. No code formatting on numbers. No decimals beyond what the interval justifies: −0.25 [−0.29, −0.22], not −0.245883.

**Negative results get the same space and the same plainness as positive ones.** Finding 3 contradicts the hypothesis the project was built on. Report it in the abstract and the introduction as a finding. Do not relabel it as "nuanced", "surprising" or "opening new questions".

**Do not explain the method's virtues.** No sentence about how careful, pre-registered or falsifiable the study is. Appendix B shows the plan and the deviations; that is the evidence.

**Units of the paper.** Paragraphs open on their claim. Each result subsection opens with the result, then the figure, then the controls, then what limits it. No paragraph that only introduces the next one.

## Figures and tables

Three figures in the main text. Write a new script, `paper/make_figures.py`, that reads the result files directly. Do not edit `experiments/make_v2_figures.py`.

1. **Rank against logit scale.** Centered effective rank against c on a log axis, Pythia-160M: all heads, content only, sink only, as three direct-labelled lines with interval bands. Loss on a second small panel underneath sharing the x-axis (not a twin axis). A marker at c = 1. Optionally the Marin all-heads curve in a second column.
2. **Context-length exponent.** Per-head γ as a distribution (strip or histogram) for each model, median with interval marked, and the two finite-size references as labelled horizontal lines. The current `figures/full/fig2` shows two dots; the per-head spread is the information (the interquartile range is 0.6).
3. **What the first token writes.** Two small panels on one row: simulation (rank with an attracting sink against a no-op sink at equal sink mass) and Pythia-160M (rank change under the three first-token edits).

Figure rules: no titles inside the figure, the caption carries the message and the sample (documents, length, interval type). Vector PDF output, width matched to the column so fonts land at 8–9 pt. Direct labels instead of a legend where there are three or fewer series. Axis labels in words ("logit scale c", "effective rank (of 128)"). One palette across all three figures. No gridlines heavier than the data. Look at each rendered figure before including it and fix overlaps.

One table in the main text at most: a five-row summary of what was predicted, what was measured, in which model, at what sample. Everything else goes to Appendix C.

## Statement on LLM use

The instructions require this, and it has to be accurate. Put it as an unnumbered section before the references, and add a short marker at each LLM-generated proof or derivation.

- Write the statement as a table of components with who produced each: research question and scope decisions; literature review; experimental design; code; running the experiments; figures; the finite-size derivation; the prose of each section.
- Fill in the LLM rows from the repository history. As it stands: the experimental design document was drafted by an LLM and revised through owner review, the code, runs and figures were produced by an LLM agent, and this draft's prose is LLM-written.
- **Leave the human rows for the author.** Write `\todo{author: describe your contribution}` in each and do not guess. Do not describe any section as human-written. The author will edit the draft and then update the table to match what they changed.
- Appendix A opens with a line stating that the derivation was LLM-generated, and whether it was checked numerically (it was: the closed-form root and the grid computation differ by at most 0.003 in ln c at three context lengths, `fixed_gap_root_find_validation`).
- Author names and affiliations: leave `\author{\todo{names}}`. Do not invent them.

The PDF must show the todos visibly (red text) so the paper cannot be submitted with them unresolved.

## Build and deliverables

- `paper/main.tex`, `paper/refs.bib`, `paper/make_figures.py`, `paper/figures/*.pdf`, `paper/references_verified.json`, `paper/main.pdf`.
- Use the NeurIPS style file in preprint mode if it can be fetched; otherwise `article`, 10 pt, one-inch margins, single column. Do not spend time on the template.
- Build with whatever LaTeX is available (`latexmk`, `tectonic`). The build must be clean: no undefined references, no overfull boxes wider than a few points.
- After building, render every page to an image and read it. Check that figures are legible at print size, that no table runs off the page, and that no internal label from the list above survives. Search the `.tex` for each banned label and word before you call it done.
- Branch `neon/paper` from `main`. Commit source and PDF. No pull request.

## Stop and report

Stop and tell the owner, without working around it, if:

- a value in a result file disagrees with the ledger above;
- a core-set paper cannot be opened, or says something different from what the draft needs it to say;
- you find you need a number from an off-limits directory to make a section work.

## When you hand it back

Report in a few lines: page count, which ledger items were used and which were left out, which citations were dropped for failing verification, every `\todo` left for the author, and anything in the results you think the paper currently states more strongly than the data allows.
