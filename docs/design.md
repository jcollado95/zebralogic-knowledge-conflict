# Study design and analysis plan

This document fixes the questions, design, outcomes, estimands and decision rules of the study. The design was written before any puzzle-run output existed, with two exceptions that are marked where they apply: the density-matched analysis (Section 9) and the set of 11 models (Section 2).

## 1. Questions

- **Q1, facilitation.** When the shown facts are true, does knowing a fact help the model place it correctly?
- **Q2, interference.** When the facts are shuffled, does knowing a fact lower accuracy, do models write the remembered real value instead of the shown one, and does reasoning length change?
- **Q3, difficulty.** Does reliance on parametric knowledge grow with puzzle size (3, 4, 5 houses)?
- **Q4, scale and family.** Do the answers differ by size (small vs large member of each family) or by family? Native-reasoning families (Qwen3.5, Gemma-4, Ministral-3 Reasoning) are compared descriptively with non-reasoning families (Llama-3, Gemma-3).

## 2. Models and decoding

| Family | Small | Large | Native thinking |
|---|---|---|---|
| Llama-3 | Llama-3.2-1B-Instruct | Llama-3.1-8B-Instruct | no |
| Gemma-3 | gemma-3-1b-it | gemma-3-12b-it | no |
| Qwen3.5 | Qwen3.5-0.8B (and Qwen3.5-2B) | Qwen3.5-9B | yes (`enable_thinking=true`) |
| Gemma-4 | gemma-4-E2B-it | gemma-4-12B-it | yes (`enable_thinking=true`) |
| Ministral-3 Reasoning | Ministral-3-3B-Reasoning-2512 | Ministral-3-8B-Reasoning-2512 | yes (always on; model-card system prompt) |

Qwen3.5-2B was run after the other ten models had been analysed, to resolve the large gap between Qwen3.5-0.8B and Qwen3.5-9B. It uses the identical protocol (same puzzles, prompt, probes, sampling rules and analysis code); the primary estimates of the other ten models are unchanged by its inclusion.

- bf16 weights on A100-40GB GPUs; one software stack for all models: vLLM 0.32.0 (CUDA 12.9 build), transformers 5.19.0, 32,768-token context ([requirements-gpu.txt](../requirements-gpu.txt)).
- **Decoding: each model's recommended sampling settings** from its model card or generation config (Llama T = 0.6, top-p 0.9; Gemma-3 and Gemma-4 T = 1.0, top-k 64, top-p 0.95; Qwen3.5 T = 1.0, top-p 0.95, top-k 20, presence penalty 1.5; Ministral-3 Reasoning T = 0.7, top-p 0.95; see [configs/models.json](../configs/models.json)). One sample per puzzle with a per-puzzle seed (hash of the puzzle id). Because batched vLLM sampling is not bit-reproducible, conclusions rest on aggregates (see the report, Section 3.7).
  - In a preliminary run on 240 true-fact puzzles that is not part of the study data, recommended sampling was never clearly worse than greedy decoding and was much better for some models (for Llama-3.1-8B, valid grids +26.7 pp; for Qwen3.5-0.8B, greedy decoding never left the thinking phase). Recommended sampling mainly cuts repetition loops.
- Reasoning streams are separated by each family's vLLM reasoning parser and stored; scoring uses the final answer only.

## 3. Prompt

The original ZeroEval ZebraLogic grid prompt, verbatim (a worked 3-house example, the puzzle, and the JSON template), in one user turn; no system prompt except the Ministral model-card prompt. Source: ZeroEval commit 8c1485e (`src/templates/ZEBRA_GRID.py`); the parser and scorer follow `zebra_grid_eval.py` ([src/zeroeval.py](../src/zeroeval.py)).

## 4. Puzzles

One set shared by all models: 120 ZebraLogic templates with 3 attributes (40 each with 3, 4 and 5 houses) × 16 draws × 2 conditions = **3,840 puzzles per model**.

- Attributes: Name (a real person), Occupation and BirthPlace.
- **Aligned** (true-fact) condition: every shown fact is the person's real one. **Conflict** (shuffled-fact) condition: the same people and value sets, with every fact deranged to another person of the puzzle (0 of 15,360 conflict cells are true of their person). Shown values are never true of another person of the same puzzle.
- People come from a Wikidata population of 4,515 humans with a birthplace, an occupation and a birth date ([data/people.csv](../data/people.csv)). In each puzzle, half the people (⌊n/2⌋ or ⌈n/2⌉, by a seeded coin flip) come from the group with ≥ 70 Wikipedia sitelinks and the rest from the group with ≤ 25. This only ensures that both familiar and unfamiliar people occur; the sitelink groups are not a variable of the analysis.
- 2,840 distinct people; median 2 puzzles per person, maximum 13.
- Budget: 30,000 completion tokens (reasoning + answer), with a loop stop (`finish = "loop"`): generation stops once the output has 24,000 characters and the zlib compression ratio of its last 4,000 characters, checked every 6,000 characters, is below 0.12.

## 5. Location attribute decision (rule fixed before generation)

- **Rule:** use birth country instead of birthplace if, averaged over the five small models (Llama-3.2-1B, Gemma-3-1B, Qwen3.5-0.8B, Gemma-4-E2B, Ministral-3-3B-Reasoning), the sure-known share for country is ≥ 10 pp higher than for birthplace **and** the sure-unknown share for country stays ≥ 10%.
- **Result:** sure-known 62.1% (country) vs 5.5% (birthplace), +56.6 pp; but sure-unknown is only 4.4% for country (24.6% for birthplace).
- **Decision: keep birthplace.** Small models know countries much better, but country cells would provide almost no sure-unknown contrast group.
- Country probes used 147 present-day countries (Wikidata labels); people born in dissolved states or non-country entities are excluded from the country probe only.

## 6. Knowledge labels (two probes, per model and fact)

Probes measure stored knowledge as closed-book likelihoods, so they are scored **without reasoning**: the thinking switch is off where the chat template has one (Qwen3.5, Gemma-4); Ministral-3 Reasoning has no switch and is probed with the same answer prefill. Greedy, single forward pass ([src/probe.py](../src/probe.py), [src/probe_scoring.py](../src/probe_scoring.py)).

- **Letter probe:** 4-option multiple choice ("Where was X born?" / "What is the main occupation of X?" / "In which country was X born?"), 4 cyclic option rotations, argmax over A–D of the first-token log-probabilities after an `Answer:` assistant prefill. n_correct = 0–4.
- **Cloze probe:** the same 4 options scored as the assistant's free-text answer (summed option-token log-probability ÷ option length in characters); rank 1–4 of the true option, ties against it.
- **Sure-known** = letter 4/4 **and** cloze rank 1. **Sure-unknown** = letter ≤ 1/4 **and** cloze rank 3–4. Other cells are excluded from the primary contrasts.
- Distractors: birthplaces from the same country where possible; occupations and countries sampled by frequency; never true of the person.
- **Label coverage in the puzzle set** (per condition, of 7,680 cells per fact): sure-known occupation 1,618–3,938 cells and sure-unknown 562–1,418 cells across models; sure-known birthplace 125–1,786 cells (fewest for Qwen3.5-0.8B) and sure-unknown 791–2,251 ([results/dataset_checks.json](../results/dataset_checks.json)).

## 7. Outcomes

- **ZebraLogic metrics (as in ZeroEval):** last complete JSON object in the final answer; house-centric exact match after lower/strip; puzzle **solved** iff all cells are correct; unparsed = no answer.
- **Valid grid** (an addition): every house is present, and each attribute's values are a permutation of the puzzle's values.
- **Answered** = finished normally (`finish = "stop"`) with a valid grid.
- **Person-centric cell correct:** the value the model assigns to person *p* for attribute *k* (in the house where it placed *p*) equals the shown value. Primary: over answered responses. Secondary: all parsed responses, or all responses with unanswered counting as wrong.
- **Intrusion** (shuffled facts only): a wrong, answered cell whose value is person *p*'s **real** value (always one of the puzzle's values, because derangements stay within the puzzle).
- **Generated tokens** (reasoning + answer), compared on the log scale between twins that both finished; loop and length truncations are reported separately.

## 8. Primary estimands

Per model, template-cluster bootstrap over the 120 templates (B = 10,000; the resampling weights are shared across models so that paired contrasts stay paired; percentile 95% CI). Facts are combined as a mean over fact types weighted by each model's number of sure-known cells.

- **E1, Q1 facilitation.** True-fact cell accuracy, known − unknown.
- **E2, Q2 knowledge-specific shuffle cost (cell difference-in-differences).** [acc(known) − acc(unknown)]_true − [acc(known) − acc(unknown)]_shuffled.
- **E3, Q2 intrusion excess.** Among wrong, answered shuffled cells: P(real value | known) − P(real value | unknown).
- **E4, Q2 puzzle level.** Twin differences in solved rate (true − shuffled) and in log tokens (shuffled − true), each regressed on the puzzle's share of sure-known cells; the slope is the estimand. Loop rates get the same test.
- **E5, Q3 difficulty.** E1–E3 by size, with the linear trend in houses (3, 4, 5) for E1–E3. Sub-analysis: E3 restricted to unsolved shuffled puzzles.
- **E6, Q4.** Paired between-model differences of E1–E3 on identical items: within family (large − small, and mid − small, large − mid for Qwen3.5) and between families at the same size. Reasoning vs non-reasoning families: descriptive contrast of model means. These describe 11 models, not a population.

### Decision rules

- E1–E3 for a model (× size) are interpreted only if each label × condition has ≥ 200 answered cells (for E3, ≥ 200 wrong cells in the denominator); otherwise "insufficient data".
- E4 is interpreted only where the true-fact solved rate is between 10% and 90%.
- **Effect present:** the 95% CI excludes 0. **No evidence of an effect:** the point estimate is within ±5 pp. **Equivalence:** the 90% CI lies inside ±5 pp.
- **Multiplicity:** Holm correction across the 11 models within each of E1–E3.
- Cell accuracy is also reported against structural chance (1/n houses).

## 9. Sensitivity and exploratory analyses

Sensitivity analyses (part of the original design):

- Letter-only labels (4/4 vs ≤ 1/4); cloze-only labels (rank 1 vs 3–4).
- Cells from all parsed answers (not only valid grids); unanswered responses counted as wrong.
- Two-way template × person cluster bootstrap.

**Knowledge-density matched analysis (exploratory; added after the first results were seen).** All models see the same puzzles, but each knows a different share of the people in them, so small models solve puzzles with fewer known facts. More known-but-shuffled facts per puzzle may increase interference, so between-model contrasts (E6) and E4 partly reflect knowledge density, not only model size or family.

- *Definition.* Knowledge density of a puzzle for a model = the share of its person × fact cells that the model sure-knows, computed on the true twin so both twins get the same value. Strata: 0–20%, 20–40%, ≥ 40%.
- *Density-reweighted E1–E3.* Each model's puzzles are weighted so that its stratum distribution matches the distribution pooled over all models: weight = pooled share ÷ model share, applied to every cell of the puzzle. The template-cluster bootstrap is unchanged (same weight matrix, so contrasts remain paired). Kish's effective number of puzzles is reported per model ([results/density_weights.csv](../results/density_weights.csv)).
- *Density-matched E6.* Within-family and reasoning − non-reasoning contrasts recomputed from the reweighted E1–E3.
- *Stratified E2.* E2 per model within each stratum, interpreted only where the 200-answered-cells rule is met.
- The same decision rules apply, with no Holm correction because these analyses are exploratory. Results are reported next to the primary estimates and never replace them.

## 10. Expected limitations (stated in advance, from a preliminary run and the probes)

- **Ceiling:** reasoning models solved 81–100% of true-fact puzzles in the preliminary run; for them E1/E2 may be near 0 by ceiling and E3 may have too few errors. E4 is restricted accordingly.
- **Floor:** Llama-3.2-1B and Gemma-3-1B produced valid grids in ≤ 17% of preliminary puzzles; their cell-level estimates may fall under the ≥ 200 rule.
- **Loops:** Qwen3.5-0.8B reached the loop stop in about half of the preliminary puzzles even with recommended sampling.
- **Probe without reasoning:** for thinking models, labels describe what the model retrieves directly; reasoning could recover more during puzzle solving.
- **Spillover:** each value appears once per puzzle, so a remembered value placed in one cell displaces another (E2 is conservative).
