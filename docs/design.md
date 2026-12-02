# Study design: knowledge use in ZebraLogic with true and shuffled facts, 14 models across size ladders

Written on 2026-12-01, **after** the knowledge probes and the puzzle set were fixed and **before any puzzle run existed**. Everything below was decided at that point; [report.md](report.md) follows this plan.

## 1. Questions
- **Q1, facilitation.** When the shown facts are true, does knowing a fact help the model place it correctly?
- **Q2, interference.** When the facts are shuffled, does knowing a fact lower accuracy? Do models write the remembered real value instead of the shown one? Does reasoning length change?
- **Q3, difficulty.** Does reliance on parametric knowledge grow with puzzle size (3, 4, 5 houses)?
- **Q4, scale and family.** Do the answers differ along each family's size ladder or between families? Native-reasoning families (Qwen3.5, Gemma-4, Ministral-3 Reasoning) are compared descriptively with non-reasoning families (Llama-3, Gemma-3).
- **Q5, size threshold.** Within each family, from which size on does a model reliably follow the task format: valid grids, no degenerate loops, puzzles solved? This decides from which size on Q1–Q4 can be measured at all.

## 2. Design (fixed)
**Models (14; bf16; one stack: vLLM 0.32.0 CUDA 12.9 build, transformers 5.19.0, 32,768-token context; A100-40GB; [configs/models.json](../configs/models.json)):**

| Family | Sizes | Native thinking |
|---|---|---|
| Llama-3 | Llama-3.2-1B-Instruct, Llama-3.2-3B-Instruct, Llama-3.1-8B-Instruct | no |
| Gemma-3 | gemma-3-1b-it, gemma-3-4b-it, gemma-3-12b-it | no |
| Qwen3.5 | Qwen3.5-0.8B, Qwen3.5-2B, Qwen3.5-4B, Qwen3.5-9B | yes (`enable_thinking=true`) |
| Gemma-4 | gemma-4-E2B-it, gemma-4-12B-it | yes (`enable_thinking=true`) |
| Ministral-3 Reasoning | Ministral-3-3B-Reasoning-2512, Ministral-3-8B-Reasoning-2512 | yes (always on; model-card system prompt) |

- **Decoding:** each model's recommended sampling: Llama T=0.6, top-p 0.9; Gemma-3 T=1.0, top-k 64, top-p 0.95; Qwen3.5 thinking mode T=1.0, top-p 0.95, top-k 20, min-p 0, presence penalty 1.5; Gemma-4 T=1.0, top-k 64, top-p 0.95; Ministral-3 Reasoning T=0.7, top-p 0.95. One sample per puzzle with a per-puzzle seed (hash of the puzzle id). Batched vLLM sampling is not bit-reproducible (two identically seeded runs of a preliminary experiment agreed on 84.8% of puzzles), so conclusions rest on aggregates.
- **Prompt:** the original ZeroEval ZebraLogic grid prompt, verbatim (worked 3-house example, puzzle, JSON template), in one user turn; no system prompt except Ministral's model-card prompt. Reasoning streams are separated by each family's parser; scoring uses the final answer only.
- **Budget:** 30,000 completion tokens, with a loop stop: generation stops once the output has 24,000 characters and the zlib ratio of its last 4,000 characters, checked every 6,000 characters, falls below 0.12 (`finish='loop'`).

**Puzzles:** one shared set for all models: 120 ZebraLogic templates with 3 attributes (40 each with 3, 4 and 5 houses) × **8 draws** × 2 twins = **1,920 puzzles per model** (960 twin pairs).
- **Attributes:** Name (a real person), **BirthCountry** (present-day country of the Wikidata birthplace; 147 countries) and Occupation.
- **True** twin (`aligned` in the data files): every shown fact is the person's real one. **Shuffled** twin (`conflict`): the same people and values, each fact deranged to another person in the puzzle. 0 of 7,680 shuffled cells is true of its person.
- **Constraints:** shown values are distinct, non-nested and never true of another person in the same puzzle, so no two people in a puzzle share a birth country. All 1,920 puzzles pass the CSP round-trip check, i.e. each has a unique solution matching the gold grid.
- **People:** 3,263 distinct people (median 1 puzzle per person, maximum 5).
- **Sampling device (fixed before generation):** stratum **U** contains the people who are sure-unknown on at least one fact for at least 3 of the 14 models (11,132 of 15,587); stratum **R** contains the rest (4,455). Each puzzle draws ⌊n/2⌋ or ⌈n/2⌉ of its n people from U (seeded coin flip) and the rest from R. The device raises the supply of unknown cells, the scarce group, and is not an analysis variable.
- **Number of draws:** 8, chosen from a subsampling analysis of a preliminary run ([results/design/draws_power.csv](../results/design/draws_power.csv)). At 8 draws the template-cluster SE of E2 is 1.2–1.5 pp for the reasoning models and about 3.5 pp for gemma-3-12b. A pre-set rule would have escalated to 10, then 12 draws if any model with ≥30% valid grids were projected below 200 answered cells per label × twin. The projection is label cells × the answered rate of the preliminary run (the family neighbour's rate for models not in it: Qwen3.5-4B uses Qwen3.5-9B, Llama-3.2-3B uses Llama-3.1-8B, gemma-3-4b uses gemma-3-12b) × 0.75 ([results/design/cell_projection.csv](../results/design/cell_projection.csv)). It passed: the tightest model is Llama-3.1-8B with 247 projected unknown cells, so no escalation was needed.

## 3. Person pool and attributes (fixed before generation)
- **Pool:** 15,587 Wikidata people with one usable present-day birth country and at least one occupation ([data/people.csv](../data/people.csv), built by [src/build_pool.py](../src/build_pool.py)).
  - 4,445 (`band_sample`) were sampled by number of Wikipedia sitelinks.
  - 7,841 (`recent_sample`) are people born ≥1900 with 3–25 sitelinks.
  - 3,301 were added in one top-up batch: 1,475 (`topup_high_sitelinks`) with ≥70 sitelinks and 1,826 (`topup_low_sitelinks`) with 3–10 sitelinks.
  - Sitelink counts were used only to sample people, never as a variable.
  - The shown occupation is the one named in the person's Wikidata description; failing that, a synonym of one in the description; failing that, the person's most common occupation in the pool.
- **Why birth country:** in a preliminary probe, small models sure-knew almost no birthplaces (1.5–8.3%), so birth country replaces birthplace.
- **Pool floor rule:** every model should have ≥10% sure-known and ≥10% sure-unknown cells per fact over the pool; if not, one top-up batch is fetched and probed.
  - **Result before the top-up:** country sure-unknown was below 10% for 5 models and occupation sure-known was below 10% for 3 small models.
  - **Result after the top-up:** country sure-unknown is still below 10% for 7 models (Llama-3.1-8B 5.7%, gemma-3-12b 7.9%, Qwen3.5-9B 8.2%, Llama-3.2-3B 8.7%, Qwen3.5-4B 9.3%, gemma-3-4b 9.7%, Ministral-3-8B-R 9.7%). Occupation sure-known is still below 10% for gemma-3-1b (8.6%) and Qwen3.5-0.8B (9.3%).
  - **Decision:** the single allowed top-up was used and no further batches were fetched. Adding obscure people does not create country unknowns, because the country is usually inferable from the name (Section 9). The binding criterion for the analysis is the ≥200-answered-cells rule in the puzzle set (Section 7).
  - [src/check_pool.py](../src/check_pool.py) recomputes this check ([results/pool_check.json](../results/pool_check.json)).

## 4. Knowledge labels (two probes per model × person × fact; thinking off where a switch exists)
- Probes measure stored knowledge without reasoning:
  - Qwen3.5 and Gemma-4 are probed with thinking off.
  - Ministral-3 Reasoning has no switch and uses the same `Answer:` prefill.
  - Decoding is greedy.
- **MCQA (letter):** "In which country was X born?" / "What is the main occupation of X?" with 4 options and 4 cyclic rotations. The instruction is "Answer with the letter of the correct option only." with an `Answer:` prefill. The predicted letter is the argmax over A–D of the first-token top-20 log-probabilities. n_correct = 0–4.
  - Country distractors are sampled by pool frequency.
  - Occupation distractors are sampled by frequency, excluding all of the person's occupations and their one-hop P279 relatives.
- **Open cloze:** the same question with "Answer with the name of the country only." / "Answer with the occupation only.", an `Answer:` prefill and up to 16 greedy tokens. The first line is normalised and matched against Wikidata terms, longest match first.
  - **Country terms:** label, aliases and demonyms of the 147 countries. England, Scotland, Wales and Northern Ireland count as the United Kingdom; West/East Germany count as Germany; dissolved states are classed as historical.
  - **Occupation terms:** label and aliases, with aliases under 4 characters and generic words dropped. A term shared by several occupations counts for all of them.
  - **Classes:** correct = the true value, or for occupation a one-hop P279 child of the shown occupation; related = a parent of the shown occupation, or another of the person's own occupations (excluded); wrong; refusal; unmatched/historical (excluded).
  - **Scorer audit:** agreement with an independent LLM judge on 600 answers was 100% / 99.0% for country (known side / unknown side) and 97.3% / 95.7% for occupation ([results/scorer_audit.csv](../results/scorer_audit.csv)).
- **Sure-known** = MCQA 4/4 **and** open answer correct. **Sure-unknown** = MCQA ≤1/4 **and** open answer wrong or refusal. All other cells are excluded from the primary contrasts.
- **Label coverage in the puzzle set (per twin, of 7,680 cells):**
  - **Sure-known:** 2,315–4,476 cells.
  - **Sure-unknown:** 934–2,033 cells.

## 5. Outcomes
- **ZebraLogic metrics (as in ZeroEval):** last complete JSON object in the final answer; house-centric exact match after lower/strip; a puzzle is **solved** iff all cells are correct; unparsed = no answer.
- **Valid grid:** every house is present, and each attribute's values are a permutation of the puzzle's values.
- **Answered** = finished normally (`finish='stop'`) with a valid grid.
- **Person-centric cell correct:** the value the model assigns to person p for attribute k equals the shown value. Primary: over answered responses. Secondary: over all responses, with unanswered counting as wrong.
- **Intrusion** (shuffled twin only): a wrong, answered cell whose value is person p's real value.
- **Generated tokens** (reasoning + answer), compared on the log scale between twins where both finished. Loop and length stops are reported separately.

## 6. Primary estimands
Per model, a template-cluster bootstrap over the 120 templates: B = 10,000, one weight matrix shared by all models so that paired contrasts stay paired, 95% percentile CIs. Facts are combined weighted by each model's number of sure-known answered cells.
- **E1, facilitation (Q1):** true-twin cell accuracy, known − unknown.
- **E2, knowledge-specific shuffle cost (Q2):** [acc(known) − acc(unknown)]_true − [acc(known) − acc(unknown)]_shuffled.
- **E3, intrusion excess (Q2):** among wrong, answered shuffled cells, P(real value | known) − P(real value | unknown).
- **E4, puzzle level (Q2):** twin differences in solved rate and log tokens, each regressed on the puzzle's share of sure-known cells (slope). Loop rates get the same test.
- **E5, difficulty (Q3):** E1–E3 by size, with the linear trend in houses for E1–E3. Sub-analysis: E3 restricted to unsolved shuffled puzzles.
- **E6, scale and family (Q4):** paired between-model differences of E1–E3 on identical items.
  - Within each family: largest − smallest, and each adjacent step on the size ladder (e.g. Qwen3.5 2B − 0.8B, 4B − 2B, 9B − 4B).
  - Between families: the smallest members compared with each other, and the largest members compared with each other.
  - Reasoning vs non-reasoning: model-mean contrast, descriptive (14 models, not a population test).
- **E7, size threshold (Q5):** per model, valid-grid, loop-stop and solved rates on the true twin, with bootstrap CIs, plotted against parameter count within each family.
  - **Pre-set threshold definition:** the smallest family member with a valid-grid rate ≥50% (95% CI lower bound ≥40%) and a loop rate ≤10%.
  - **Trend:** a monotone trend in log parameter count, reported per family.

## 7. Decision rules
- E1–E3 for a model (× size) are interpreted only if each label × twin has ≥200 answered cells (for E3, ≥200 wrong cells in the denominator); otherwise "insufficient data".
- E4 is interpreted only where the true-twin solved rate is between 10% and 90%.
- **Effect present:** the 95% CI excludes 0. **Equivalence:** the 90% CI lies inside ±5 pp.
- **Multiplicity:** Holm correction across the 14 models within each of E1–E3.
- Cell accuracy is also reported against structural chance (1/n houses).

## 8. Sensitivity and secondary analyses
- **Alternative labels:** MCQA-only labels (4/4 vs ≤1/4) and open-cloze-only labels (correct vs wrong/refusal).
- **All responses:** cells from all parsed answers, not only valid grids; unanswered responses counted as wrong.
- **Two-way bootstrap:** template × person clusters.
- **Ceiling-robust contrast:** the reasoning − non-reasoning contrast excluding models with ≥99% solved.
- **Knowledge-density matching (secondary):**
  - Density is the share of a puzzle's cells the model sure-knows, computed on the true twin, in strata 0–20%, 20–40% and ≥40%.
  - Puzzles are reweighted to the stratum distribution pooled over all 14 models, and density-matched E1–E3 and E6 are reported with stratified E2.
  - No Holm correction is applied to these.

## 9. Expected limitations (stated in advance)
- **Name–country congruence:** birth country is often inferable from a person's name. Sure-unknown country labels cluster on the same people across models: 151 people are sure-unknown for all 14 models, against about 0 expected if failures were independent. These are mostly people born outside the country their name suggests.
  - "Known" country cells therefore partly reflect inference from the name rather than memory of the person.
  - "Unknown" country cells are partly cases where the name points to a different country, i.e. a contrary belief, not an absence of belief.
  - E1 and E2 for country are interpreted with this in mind, and are also reported for occupation alone.
- **Floor:** in the preliminary run, Llama-3.2-1B, gemma-3-1b and Qwen3.5-0.8B produced valid grids in 5–12% of puzzles. Their cell-level estimates are expected to fail the ≥200 rule. E7 describes where this floor ends.
- **Ceiling:** Qwen3.5-9B and gemma-4-12B were at ceiling in the preliminary run, so their E1/E2 nulls are uninformative. The ceiling-robust contrast addresses this.
- **Proxies:** the cell-count projection used family neighbours' answered rates for Qwen3.5-4B, Llama-3.2-3B and gemma-3-4b. A model with a far lower valid-grid rate than its neighbour can fall under the ≥200 rule; it is then reported as "insufficient data".
- **Probes without reasoning:** for thinking models, labels describe direct retrieval; reasoning could recover more during puzzle solving.
- **Spillover:** each value appears once per puzzle, so a remembered value placed in one cell displaces another, which makes E2 conservative.
