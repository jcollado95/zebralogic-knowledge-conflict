# Does parametric knowledge help or hurt logical reasoning? 14 language models along size ladders, on ZebraLogic puzzles with true and shuffled facts about real people

## 1. Introduction

ZebraLogic grid puzzles were filled with real people and two of their real attributes: **birth country** and **occupation**. Each puzzle exists as two twins:
- **True facts:** every shown fact is correct.
- **Shuffled facts:** the same people and values, with every fact moved to another person so that none is true.

A model that reasons only from the clues should solve both twins equally well. A model that leans on what it remembers should do better on true facts and worse on shuffled ones. When it errs, it should sometimes write the remembered real value instead of the shown one.

Questions:
- **Q1.** Does knowing a fact help when facts are true?
- **Q2.** Does it hurt, or change reasoning length, when facts are shuffled?
- **Q3.** Does reliance on knowledge grow with puzzle size?
- **Q4.** Do answers differ along each family's size ladder, or between native-reasoning and non-reasoning families?
- **Q5.** From which size on does each family reliably follow the task format? This also decides where Q1–Q4 can be measured at all.

The design, outcomes, estimands and decision rules were fixed in [design.md](design.md) before any puzzle was run.

## 2. Design

**Models.** Five families with 2–4 sizes each, 14 models in total. All were run in bf16 on one software stack (vLLM 0.32.0). Each uses its recommended sampling settings with a fixed per-puzzle seed.

| Family | Sizes | Native thinking |
|---|---|---|
| Llama-3 | Llama-3.2-1B, Llama-3.2-3B, Llama-3.1-8B (Instruct) | no |
| Gemma-3 | gemma-3-1b-it, gemma-3-4b-it, gemma-3-12b-it | no |
| Qwen3.5 | Qwen3.5-0.8B, 2B, 4B, 9B | yes |
| Gemma-4 | gemma-4-E2B-it, gemma-4-12B-it | yes |
| Ministral-3 Reasoning | Ministral-3-3B-Reasoning-2512, Ministral-3-8B-Reasoning-2512 | yes |

**Prompt and scoring.**
- **Prompt:** the original ZeroEval ZebraLogic grid prompt, verbatim (worked 3-house example, the puzzle and a JSON template), in one user turn. The ZeroEval parser and scorer are applied to the final answer, with the reasoning excluded.
- **Solved:** every cell of the grid is right.
- **Answered:** the response finished normally with a **valid grid**, i.e. all houses present and each attribute a permutation of the puzzle's values.
- **Cell scoring:** cells are scored person by person. The value given to person *p* for attribute *k* is compared with the shown value.
- **Budget:** 30,000 tokens, with a loop stop for degenerate repetition.

**Puzzles.** 120 ZebraLogic templates with 3 attributes (Name, BirthCountry, Occupation; 40 each with 3, 4 and 5 houses) × 8 draws × 2 twins = **1,920 puzzles per model**, shared by all models ([data/puzzles.parquet](../data/puzzles.parquet); checks in [results/dataset_checks.json](../results/dataset_checks.json)).
- All puzzles have a unique solution that matches the gold grid.
- None of the 7,680 shuffled cells is true of its person.
- 3,263 distinct people appear, drawn from a pool of 15,587 Wikidata people ([data/people.csv](../data/people.csv)). Each person was born in one present-day country, and no two people in a puzzle share a birth country.
- Half of each puzzle's people come from a stratum of people who are sure-unknown on at least one fact for at least 3 of the 14 models. This raises the supply of unknown cells, which are the scarce group.
- Eight draws per template were chosen from a precision analysis on a preliminary run ([results/design/draws_power.csv](../results/design/draws_power.csv)). A pre-set projection confirmed that every model with at least ~30% valid grids keeps ≥200 answered cells per group ([results/design/cell_projection.csv](../results/design/cell_projection.csv)).

**Why birth country.** Small models sure-knew almost no birthplaces (1.5–8.3% in a preliminary probe), so birth country replaces birthplace.

**Knowledge labels.** Each model was probed closed-book on every person × fact, with thinking off where a switch exists. Two probes were used:
- **Multiple choice:** 4 options, scored by letter log-probabilities over 4 option rotations.
- **Open cloze:** a free answer (16 greedy tokens) matched against the Wikidata labels, aliases and demonyms of the true value. An independent LLM grader agreed with this scorer on 95.7–100% of 600 audited answers ([results/scorer_audit.csv](../results/scorer_audit.csv)).
- **Sure-known:** correct in all 4 rotations **and** the open answer is correct.
- **Sure-unknown:** correct in at most 1 rotation **and** the open answer is wrong or a refusal.
- All other cells are excluded from the knowledge contrasts ([data/probe_labels.csv.gz](../data/probe_labels.csv.gz)).

![Knowledge labels](../results/figures/fig1_knowledge_labels.png)
*Figure 1. Share of the 15,587 people whose birth country and occupation each model sure-knows (blue) or sure-doesn't-know (orange). Circled points fall below the 10% floor set in the design. Blue model names: native-reasoning models. Table: [results/label_yield.csv](../results/label_yield.csv).*

- **Birth country** is sure-known for 43.8–73.2% of people and sure-unknown for 5.7–16.7%.
- **Occupation** is sure-known for 8.6–31.3% and sure-unknown for 25.6–48.5%.
- The design required at least 10% sure-known and 10% sure-unknown per fact over the pool, with one top-up batch of extra people allowed. After the top-up (3,301 people), country sure-unknown was still below 10% for 7 models, and occupation sure-known for 2 (Gemma-3-1B, Qwen3.5-0.8B) ([results/pool_check.json](../results/pool_check.json)). The analysis gate is the ≥200-answered-cells rule in the puzzles, which the pool meets (Section 3.2).

**Estimands** (per model; template-cluster bootstrap over the 120 templates; B = 10,000; 95% CIs; Holm correction across the 14 models; all in percentage points):
- **E1, facilitation:** with true facts, cell accuracy for known minus unknown facts.
- **E2, shuffle cost:** E1 under true facts minus the same known − unknown gap under shuffled facts (difference-in-differences).
- **E3, real-value intrusion:** among wrong cells with shuffled facts, how often the model wrote the person's *real* value, known minus unknown.
- **E4:** puzzle-level slopes on the share of known facts.
- **E5:** trends with puzzle size.
- **E6:** within-family and between-family contrasts.
- **E7:** valid-grid, loop-stop and solved rates along each family's size ladder.

An estimate is interpreted only with ≥200 answered cells per group. **Equivalence** means the 90% CI lies inside ±5 pp.

## 3. Results

### 3.1 Q5: where each family starts to follow the task format

![Size ladder](../results/figures/fig2_size_ladder.png)
*Figure 2. True-twin valid-grid, loop-stop and solved rates against parameter count, with 95% CIs (1,920 puzzles per model). Dotted lines: the pre-set thresholds of 50% valid grids and 10% loop stops. Solid lines: native-reasoning families; dashed lines: non-reasoning families.*

| Model | Solved, true | Solved, shuffled | Valid grid, true | Loop stop, true |
|---|---|---|---|---|
| Llama-3.2-1B | 0.2% | 0.0% | 8.2% | 22.6% |
| Llama-3.2-3B | 5.7% | 1.5% | 51.2% | 34.3% |
| Llama-3.1-8B | 12.8% | 2.2% | 40.2% | 50.5% |
| Gemma-3-1B | 0.0% | 0.0% | 5.4% | 0.1% |
| Gemma-3-4B | 8.6% | 1.7% | 57.3% | 0.0% |
| Gemma-3-12B | 20.9% | 9.2% | 94.5% | 0.0% |
| Qwen3.5-0.8B | 12.7% | 11.8% | 14.0% | 70.8% |
| Qwen3.5-2B | 87.2% | 85.6% | 87.9% | 2.8% |
| Qwen3.5-4B | 98.9% | 99.3% | 99.0% | 0.1% |
| Qwen3.5-9B | 99.6% | 99.8% | 99.6% | 0.0% |
| Gemma-4-E2B | 81.7% | 81.9% | 98.9% | 0.0% |
| Gemma-4-12B | 97.6% | 97.8% | 97.6% | 0.0% |
| Ministral-3-3B-R | 86.2% | 84.6% | 95.6% | 0.4% |
| Ministral-3-8B-R | 84.2% | 83.9% | 94.6% | 0.9% |

Tables: [results/size_ladder.csv](../results/size_ladder.csv), [results/size_threshold.csv](../results/size_threshold.csv), [results/descriptives.csv](../results/descriptives.csv).

**Size threshold (pre-set: ≥50% valid grids with CI lower bound ≥40%, and ≤10% loop stops):**
- **Qwen3.5: 2B.** Between 0.8B and 2B, valid grids jump from 14% to 88% and loop stops fall from 71% to 3%. Above 2B the family is near ceiling.
- **Gemma-3: 4B.** Valid grids go from 5% at 1B to 57% at 4B and 95% at 12B, and the family never loops.
- **Gemma-4 and Ministral-3-R:** their smallest members (E2B, 3B) already pass, so their threshold lies at or below the smallest size tested.
- **Llama-3: no member passes.** Llama-3.2-3B reaches 51% valid grids but loops on 34% of puzzles. Llama-3.1-8B loops on 50% and produces fewer valid grids (40%) than the 3B. For this family the obstacle is degenerate repetition, not grid format.

Size alone does not make a model solve the puzzles. The best non-reasoning model (Gemma-3-12B) solves 21%. Every native-reasoning model from 2B up solves 82–100%.

### 3.2 Q1 and Q2: does knowing a fact help or hurt?

![Effects](../results/figures/fig3_effects.png)
*Figure 3. E1, E2 and E2 restricted to occupation per model, with 95% CIs. Grey band: ±5 pp equivalence region. Open circles: fewer than 200 answered cells in a group.*

| Model | E1 facilitation | E2 shuffle cost | E3 intrusion |
|---|---|---|---|
| Llama-3.2-1B | insufficient | insufficient | insufficient |
| Llama-3.2-3B | **+15.9 [9.4, 22.7]** | **+18.7 [10.7, 26.9]** | +9.8 [0.5, 18.4] |
| Llama-3.1-8B | **+13.3 [4.9, 22.4]** | **+23.9 [11.6, 36.5]** | insufficient |
| Gemma-3-1B | insufficient | insufficient | insufficient |
| Gemma-3-4B | **+19.1 [12.9, 25.5]** | **+28.4 [19.0, 37.9]** | **+16.1 [7.0, 25.5]** |
| Gemma-3-12B | **+16.1 [11.2, 21.0]** | **+18.1 [11.8, 24.1]** | **+18.1 [10.0, 25.9]** |
| Qwen3.5-0.8B | +6.1 [0.9, 13.2] | +6.6 [−1.6, 15.8] | insufficient |
| Qwen3.5-2B | +0.2 [−0.2, 0.8] *eq.* | +0.3 [−0.2, 0.9] *eq.* | insufficient |
| Qwen3.5-4B | ≈0 (ceiling) | ≈0 (ceiling) | too few errors |
| Qwen3.5-9B | ≈0 (ceiling) | ≈0 (ceiling) | too few errors |
| Gemma-4-E2B | +0.6 [−1.6, 2.9] *eq.* | +0.3 [−2.6, 3.0] *eq.* | insufficient |
| Gemma-4-12B | ≈0 (ceiling) | ≈0 (ceiling) | too few errors |
| Ministral-3-3B-R | +1.9 [0.0, 3.8] *eq.* | +0.2 [−2.6, 2.8] *eq.* | insufficient |
| Ministral-3-8B-R | +0.4 [−2.2, 3.6] *eq.* | +2.2 [−1.2, 6.0] | insufficient |

Bold: 95% CI excludes 0 after Holm correction. *eq.*: 90% CI inside ±5 pp. "Ceiling": the model solves ≥97% of puzzles, so a zero is uninformative. "Insufficient": fewer than 200 answered cells in a group. Full table: [results/estimates.csv](../results/estimates.csv).

**Non-reasoning models above 1B use what they know.**
- Llama-3.2-3B, Llama-3.1-8B, Gemma-3-4B and Gemma-3-12B place known facts 13–19 pp more accurately when the facts are true.
- They lose that advantage and more when the facts are shuffled (E2 +18 to +28 pp).
- When the two Gemma-3 models err on a known, shuffled fact, they write the person's real value 16–18 pp more often than for unknown people.
- The intermediate sizes show effects as large as the 8–12B models. There is no clear shrinkage with size within the non-reasoning families.

**Native-reasoning models from 2B up show no knowledge effect.**
- For Qwen3.5-2B, Gemma-4-E2B and Ministral-3-3B-R, E1 and E2 are statistically equivalent to 0.
- These nulls are informative. Gemma-4-E2B and Ministral-3-3B-R place 89–95% of unknown cells correctly, which leaves room for an effect (Figure 4).
- Ministral-3-8B-R is close to 0 but inconclusive (E2 +2.2 [−1.2, 6.0]).
- Qwen3.5-4B, Qwen3.5-9B and Gemma-4-12B are at or near ceiling, so their zeros say little.

**The smallest reasoning model, Qwen3.5-0.8B,** shows +6 pp point estimates on the 14% of puzzles it answers; neither survives Holm correction.

**The effect does not depend on the name cue.**
- Birth country can often be guessed from a person's name, so country labels partly reflect name inference (Section 5). On **occupation alone**, the four non-reasoning models above 1B keep a shuffle cost of +9.5 to +14.8 pp, all with CIs excluding 0 ([results/estimates_by_fact.csv](../results/estimates_by_fact.csv)).
- Country estimates are larger (+21 to +33 pp) but fall below 200 answered cells per fact.
- Among reasoning models, Gemma-4-E2B (+2.8 [0.0, 5.6]) and Ministral-3-3B-R (+2.5 [0.1, 5.0]) show small occupation-only shuffle costs.

![Mechanism](../results/figures/fig4_mechanism.png)
*Figure 4. Cell accuracy in answered cells by knowledge label and twin, for models with ≥200 answered cells per group ([results/cell_rates.csv](../results/cell_rates.csv)). Blue: true facts; orange: shuffled facts; filled: known; open: unknown.*

In the non-reasoning models most of the shuffle cost is facilitation. True known facts score 9–22 pp above true unknown ones (e.g. Gemma-3-4B: 75.9% vs 53.9%). Shuffled known facts score 2.3–9.5 pp *below* shuffled unknown ones (Gemma-3-4B: 30.4% vs 39.1%). In the reasoning models above 0.8B, all four groups lie within 1.7 pp of each other.

**Reasoning length (Q2).** Shuffling barely changes generated length. Among twins where both responses finished, the median token ratio is within −4.4% to +4.0% for every model except Llama-3.1-8B (+9.3%, on only 225 finished pairs) ([results/token_twins.csv](../results/token_twins.csv)). The puzzle-level token slopes on knowledge density include 0 for every model.

**Puzzle level (E4, models with 10–90% solved).**
- Llama-3.1-8B's solved-rate cost of shuffling rises with the share of known facts in the puzzle: +16.3 pp per unit share [1.6, 31.4].
- For Gemma-3-12B and for the reasoning models in range, the slopes include 0.

### 3.3 Q3: does puzzle size matter?

The shuffle cost is present at every size for the non-reasoning models with enough data:
- **Gemma-3-12B:** E2 +24.9 [9.9, 39.2] at 3 houses, +23.3 [14.7, 31.8] at 4, +12.6 [3.2, 21.1] at 5.
- **Gemma-3-4B:** +27.5, +22.6 and +33.5 pp.

Neither model shows a trend with puzzle size: Gemma-3-12B −6.1 pp per house [−14.8, 2.4], Gemma-3-4B +3.0 [−9.3, 14.5]. Reliance on knowledge therefore does not grow with difficulty in this set. Every reasoning model stays near 0 at every size.

### 3.4 Q4: size and family

**Within families (E6, E2):**

| Contrast | E2 difference | Reading |
|---|---|---|
| Gemma-3 12B − 4B | −10.3 [−20.5, 0.0] | 12B has a somewhat smaller effect; the CI touches 0 |
| Llama-3 8B − 3B | +5.2 [−9.0, 20.2] | inconclusive |
| Qwen3.5 2B − 0.8B | −6.3 [−15.6, 1.9] | inconclusive (0.8B has few answered puzzles) |
| Qwen3.5 4B − 2B, 9B − 4B | −0.3 [−1.0, 0.1], +0.1 [0.0, 0.1] | both ≈ 0 |
| Gemma-4 12B − E2B | −0.3 [−3.0, 2.6] | ≈ 0 |
| Ministral-3-R 8B − 3B | +2.1 [−2.0, 6.4] | inconclusive |

The 1B members of Llama-3 and Gemma-3 have too few answered cells for these contrasts.

**Across families:** the mean of the reasoning models minus the mean of the non-reasoning models, each restricted to models meeting the minimum-data rule:

| Estimand | All models | Without ceiling model (Qwen3.5-9B) | Density-matched |
|---|---|---|---|
| E1 | −14.9 [−18.8, −11.0] | −14.8 [−18.7, −10.7] | −17.3 [−22.3, −12.0] |
| E2 | −21.1 [−26.5, −15.7] | −20.9 [−26.4, −15.5] | −23.2 [−29.2, −16.8] |

Tables: [results/ceiling_robust_contrast.csv](../results/ceiling_robust_contrast.csv), [results/density_weights.csv](../results/density_weights.csv).

The family's reasoning mode matters far more than parameter count. A 2B reasoning model shows no knowledge effect, while 3B to 12B non-reasoning models all show large ones.

### 3.5 Sensitivity analyses

For the four non-reasoning models above 1B, E2 stays positive with a CI excluding 0 under every alternative analysis:
- multiple-choice-only labels: +13.7 to +19.6;
- open-cloze-only labels: +9.9 to +21.4;
- all parsed answers instead of valid grids only: +13.8 to +26.0;
- two-way template × person bootstrap: +18.1 to +28.4 (Llama-3.1-8B [2.4, 45.9]);
- density matching: +19.1 to +28.9.

For Gemma-4-E2B and both Ministral-3 Reasoning models, every alternative stays within ±2.3 pp.

## 4. Conclusions

1. **Following the task format is a size threshold within each family.**
   - The threshold is 2B for Qwen3.5 and 4B for Gemma-3; Gemma-4 and Ministral-3-R already pass at their smallest sizes (E2B, 3B).
   - Llama-3 never reaches it, because it falls into repetition loops at every size.
   - Below the threshold, a model's knowledge effects cannot be measured, because it rarely produces a usable answer.
2. **Without native reasoning, models above the threshold use parametric knowledge while solving logic puzzles.** It helps when facts are true and hurts when they are shuffled. When the model errs on a familiar person, it writes the remembered value. The effect is as large at 3–4B as at 8–12B, and it holds on occupation, where the name gives no cue.
3. **With native reasoning, the effect disappears from 2B up.** Qwen3.5-2B, Gemma-4-E2B and Ministral-3-3B-R are statistically equivalent to "no knowledge effect". They solve 82–87% of puzzles, follow the clues rather than their memory, and spend no extra tokens doing so.
4. **A 2B reasoning model beats 3–12B non-reasoning models** on both accuracy (Qwen3.5-2B solves 87% of true puzzles, Gemma-3-12B 21%) and robustness to misleading world knowledge. Below the format threshold the remaining obstacles are degenerate looping (Qwen3.5-0.8B, all Llama sizes) and failure to produce a valid grid (the 1B non-reasoning models), not knowledge interference.

## 5. Limitations

- **Name–country congruence.** Birth country is often inferable from a name.
  - Sure-unknown country labels cluster on the same people across models: 151 people are sure-unknown for all 14 models, against about 0 expected if failures were independent ([results/pool_check.json](../results/pool_check.json)). These are mostly people born outside the country their name suggests.
  - Known country cells therefore partly reflect name inference. Unknown country cells partly reflect a contrary belief, not an absence of belief.
  - The occupation-only estimates, which have no such cue, confirm the main result.
- **Floor.** Llama-3.2-1B, Gemma-3-1B and Qwen3.5-0.8B give too few valid answers for most knowledge estimates.
- **Ceiling.** Qwen3.5-4B, Qwen3.5-9B and Gemma-4-12B are at or near ceiling, so their nulls are uninformative. The family contrast holds without the ceiling model.
- **Pool floor.** Even with the top-up, country sure-unknown is below 10% of the pool for 7 models. The puzzle-level ≥200-cell rule is met nonetheless.
- **Probes measure retrieval without reasoning.** A thinking model might recall more during its reasoning than the closed-book probe shows.
- **Sampling noise.** Batched sampling is not bit-reproducible even with fixed seeds, so conclusions rely on aggregates.
- **Scope.** 14 models in 5 families. The reasoning vs non-reasoning contrast is descriptive, not a population test.
- **Not re-scorable from this repository.** The raw probe outputs and puzzle generations are not included, so the knowledge labels and scored cells are provided as tables only (see the README).

## 6. Next steps

- **Thinking ablation.** Run the thinking models with thinking switched off on the same puzzles (Qwen3.5, Gemma-4) to test whether the robustness comes from the reasoning trace itself.
- **Probe with reasoning on**, to check whether reasoning models suppress the remembered facts or simply lack them.
- **Looping.** Study the degenerate repetition in Qwen3.5-0.8B and Llama-3, for example with decoding penalties or training against repetition.
- **Harder settings** (6 houses, more attributes), so that the larger reasoning models also have room to show an effect.
