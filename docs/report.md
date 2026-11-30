# Does parametric knowledge help or hurt logical reasoning?

Native-reasoning and non-reasoning language models on ZebraLogic puzzles filled with true and shuffled facts about real people. 11 models, 5 families, 3,840 shared puzzles per model.

## 1. Question and design in brief

ZebraLogic puzzles were filled with real people and two of their real attributes, birthplace and occupation. Each puzzle exists as two twins:

- **true facts**: every shown fact is correct;
- **shuffled facts**: the same people and the same values, with every fact moved to another person of the puzzle, so that none is true.

A model that reasons only from the clues should solve both twins equally well. A model that leans on what it remembers should do better on true facts, do worse on shuffled ones, and sometimes write the remembered real value instead of the shown one. Every fact is also probed closed-book for every model, so each cell of a puzzle is labelled *sure-known* or *sure-unknown* **for that model**.

Questions:

- **Q1.** Does knowing a fact help when facts are true?
- **Q2.** Does it hurt, or change reasoning length, when facts are shuffled?
- **Q3.** Does reliance on knowledge grow with puzzle size?
- **Q4.** Do answers differ by size (small vs large member of a family) or by family, in particular native-reasoning vs non-reasoning families?

The full design, estimands and decision rules are in [design.md](design.md); this report gives the results. Data, code and all tables are in this repository (see the [README](../README.md)).

## 2. Setup

**Models.** 11 models in 5 families (two sizes each, three for Qwen3.5), bf16, one software stack (vLLM 0.32.0), each with its **recommended sampling settings** and a fixed per-puzzle seed.

| Family | Small | Large | Native thinking |
|---|---|---|---|
| Llama-3 | Llama-3.2-1B-Instruct | Llama-3.1-8B-Instruct | no |
| Gemma-3 | gemma-3-1b-it | gemma-3-12b-it | no |
| Qwen3.5 | Qwen3.5-0.8B, Qwen3.5-2B | Qwen3.5-9B | yes |
| Gemma-4 | gemma-4-E2B-it | gemma-4-12B-it | yes |
| Ministral-3 Reasoning | Ministral-3-3B-Reasoning-2512 | Ministral-3-8B-Reasoning-2512 | yes |

**Prompt and scoring.** The original ZeroEval ZebraLogic grid prompt, verbatim (a worked 3-house example, the puzzle and a JSON template, in one user turn). The ZeroEval parser and scorer are applied to the final answer, with the reasoning stream excluded. A puzzle is *solved* when every cell is right. A response is *answered* when it finished normally with a **valid grid** (all houses, each attribute a permutation of the puzzle's values). Cells are scored person by person: the value given to person *p* for attribute *k* is compared with the shown value. Budget: 30,000 tokens, with a loop stop for degenerate repetition.

**Puzzles.** 120 ZebraLogic templates with 3 attributes (Name, BirthPlace, Occupation; 40 each with 3, 4 and 5 houses) × 16 draws × 2 twins = **3,840 puzzles per model**, identical for all models.

- All 3,840 puzzles are valid (each re-parsed from its text and solved to a unique solution equal to the gold one).
- All 15,360 shown facts of the true twins are true of their person; none of the 15,360 shuffled facts is ([results/dataset_checks.json](../results/dataset_checks.json)).
- 2,840 distinct people appear (median 2 puzzles per person, maximum 13).
- To obtain both familiar and unfamiliar people, half of each puzzle's people come from Wikidata entries with many Wikipedia sitelinks (≥ 70) and half from entries with few (≤ 25). Sitelinks serve only as this sampling device; they are not analysed.

**Birthplace or birth country?** Birth country was tested as a replacement attribute under a rule fixed before generation. Averaged over the five small models it is sure-known far more often than birthplace (62.1% vs 5.5%), but it is sure-unknown for only 4.4% of people, below the 10% floor. The known vs unknown contrast would have had almost no unknown group, so **birthplace was kept** ([results/location_decision.json](../results/location_decision.json), [src/location_decision.py](../src/location_decision.py)).

**Knowledge labels.** Each model was probed closed-book on every person × fact, with thinking off where a switch exists. Two probes were used: 4-option multiple choice scored by letter log-probabilities over 4 option rotations, and a cloze probe that scores the option texts as free answers.

- **Sure-known:** correct in all 4 rotations **and** cloze rank 1.
- **Sure-unknown:** correct in at most 1 rotation **and** cloze rank 3–4.
- All other cells are excluded from the knowledge contrasts.

![Knowledge labels](../results/figures/fig1_knowledge_labels.png)

*Figure 1. Share of probed people whose birthplace, birth country and occupation each model sure-knows (blue circles) or sure-doesn't-know (orange squares), out of 3,438 people (3,390 for country). Dotted line: the 10% floor of the attribute rule, which applies to the sure-unknown share. Table: [results/label_yield.csv](../results/label_yield.csv).*

**Estimands** (per model; template-cluster bootstrap over the 120 templates, B = 10,000, 95% CIs; Holm correction across the 11 models; all in percentage points):

- **E1, facilitation:** with true facts, cell accuracy for known minus unknown facts.
- **E2, shuffle cost:** E1 under true facts minus the same known − unknown gap under shuffled facts (difference-in-differences).
- **E3, real-value intrusion:** among wrong cells under shuffled facts, how often the model wrote the person's *real* value, known minus unknown.
- **E4:** puzzle-level slopes on the share of known facts. **E5:** trends with puzzle size. **E6:** between-model contrasts.

An estimate is interpreted only with ≥ 200 answered cells in each group (≥ 200 wrong cells for E3). **Equivalence** means the 90% CI lies inside ±5 pp.

## 3. Results

### 3.1 How the models solve the puzzles

![Outcomes](../results/figures/fig2_outcomes.png)

*Figure 2. Share of the 1,920 puzzles per twin that each model (a) solved, (b) answered with a valid grid and (c) stopped for looping. Filled circles: true facts; open squares: shuffled facts. Blue labels: native-reasoning models.*

| Model | Solved, true | Solved, shuffled | Valid grid, true | Valid grid, shuffled | Loop stop, true | Loop stop, shuffled |
|---|---|---|---|---|---|---|
| Llama-3.2-1B | 0.1% | 0.1% | 8.4% | 8.4% | 17.5% | 17.1% |
| Llama-3.1-8B | 10.3% | 3.3% | 37.4% | 33.4% | 52.3% | 55.4% |
| Gemma-3-1B | 0.3% | 0.1% | 5.2% | 5.3% | 0.3% | 0.1% |
| Gemma-3-12B | 19.1% | 9.3% | 93.1% | 91.4% | 0.0% | 0.0% |
| Qwen3.5-0.8B | 10.2% | 9.0% | 11.8% | 11.0% | 73.2% | 75.1% |
| Qwen3.5-2B | 84.9% | 83.3% | 85.6% | 84.2% | 2.6% | 3.2% |
| Qwen3.5-9B | 99.7% | 99.8% | 99.8% | 99.8% | 0.1% | 0.0% |
| Gemma-4-E2B | 81.1% | 81.6% | 98.9% | 99.4% | 0.0% | 0.1% |
| Gemma-4-12B | 98.0% | 98.2% | 98.0% | 98.2% | 0.0% | 0.0% |
| Ministral-3-3B-R | 84.4% | 84.8% | 93.4% | 93.6% | 0.2% | 0.3% |
| Ministral-3-8B-R | 84.9% | 83.6% | 94.0% | 93.4% | 1.2% | 1.0% |

([results/descriptives.csv](../results/descriptives.csv) also has the breakdown by puzzle size and token statistics.)

Native reasoning separates the models more than size does. Six of the seven thinking models solve 81–100% of puzzles, including three small ones (Gemma-4-E2B, Ministral-3-3B-R, Qwen3.5-2B). The non-reasoning models solve at most 19%; their 1B members rarely produce a valid grid (5–8%), and Llama-3.1-8B hits the loop stop on about half of its puzzles. Qwen3.5-0.8B is the exception among thinking models: it reaches the loop stop on 73% of puzzles. Within Qwen3.5 the change happens between 0.8B and 2B: valid grids rise from 11.8% to 85.6% (9B: 99.8%) and loop stops fall from 73.2% to 2.6%.

**Only the non-reasoning models lose solved puzzles when facts are shuffled:** Gemma-3-12B halves (19.1% → 9.3%) and Llama-3.1-8B drops from 10.3% to 3.3%. Every thinking model changes by under 1.7 pp.

### 3.2 Q1 and Q2: does knowing a fact help or hurt?

![Effects](../results/figures/fig3_effects.png)

*Figure 3. E1–E3 per model with 95% CIs. Grey band: ±5 pp equivalence region. "Insufficient data": fewer than 200 answered cells in a group.*

| Model | E1 facilitation | E2 shuffle cost | E3 intrusion |
|---|---|---|---|
| Llama-3.2-1B | +2.7 [−7.6, +13.8] | +0.8 [−14.2, +16.5] | insufficient data |
| Llama-3.1-8B | +4.4 [−0.3, +9.2] | +7.4 [−1.3, +16.0] | **+16.9 [+8.9, +25.1]** |
| Gemma-3-1B | insufficient data | insufficient data | insufficient data |
| Gemma-3-12B | **+11.0 [+7.5, +14.5]** | **+15.4 [+11.4, +19.3]** | **+13.9 [+9.3, +18.4]** |
| Qwen3.5-0.8B | +3.7 [−1.3, +9.4] | +6.1 [−1.1, +13.8] | insufficient data |
| Qwen3.5-2B | −0.1 [−0.4, +0.1] *eq.* (near ceiling) | +0.0 [−0.5, +0.6] *eq.* (near ceiling) | insufficient data |
| Qwen3.5-9B | 0.0 (ceiling) | 0.0 (ceiling) | no errors |
| Gemma-4-E2B | −0.0 [−2.0, +1.9] *eq.* | +0.2 [−1.5, +1.9] *eq.* | −5.4 [−13.2, +1.5] |
| Gemma-4-12B | 0.0 (ceiling) | 0.0 (ceiling) | no errors |
| Ministral-3-3B-R | −0.5 [−2.0, +1.1] *eq.* | +0.2 [−2.2, +2.6] *eq.* | insufficient data |
| Ministral-3-8B-R | −0.9 [−2.1, +0.2] *eq.* | −1.1 [−2.8, +0.4] *eq.* | insufficient data |

Bold: 95% CI excludes 0 after Holm correction (adjusted p < 0.01). *eq.*: 90% CI inside ±5 pp. Full table: [results/estimates.csv](../results/estimates.csv).

- **Non-reasoning models use what they know.**
  - Gemma-3-12B places known facts 11 pp more accurately when they are true.
  - It loses that advantage and more when they are shuffled (E2 +15.4).
  - When it errs on a known, shuffled fact, it writes the person's real value 14 pp more often than for unknown people.
  - Llama-3.1-8B shows the same intrusion signature (E3 +16.9); its E1 and E2 point the same way, but their CIs include 0.
- **Thinking models show no knowledge effect.** For Gemma-4-E2B and both Ministral-3 Reasoning models, E1 and E2 are statistically equivalent to 0. These nulls are informative: these models are not at ceiling, since their accuracy on unknown facts is 89–95%, which leaves 5–11 pp in which an effect could appear (Figure 4). Qwen3.5-9B and Gemma-4-12B are at ceiling (they make almost no cell errors), and Qwen3.5-2B nearly so (99.8% of cells right in its valid answers; its failures are unfinished answers, not misplaced facts), so their zeros say little.

![Mechanism](../results/figures/fig4_mechanism.png)

*Figure 4. Cell accuracy in valid answers by knowledge label and twin. In non-reasoning models (grey labels), known facts are placed better when true (black filled vs open circle) and worse when shuffled (orange filled vs open square). In thinking models (blue labels) the four points coincide.*

**Reasoning length (Q2).** Shuffling barely changes output length. The twin ratio of generated tokens (shuffled / true, puzzles where both twins finished) is within ±2.2% for every model ([results/token_twins.csv](../results/token_twins.csv)); the only CI excluding 0 is Gemma-4-12B at +2.0% [0.5, 3.6]. Thinking models do not reason noticeably longer when facts contradict what they know; they simply follow the clues.

**Puzzle level (E4, models with 10–90% of true-fact puzzles solved).** Llama-3.1-8B's solved-rate cost of shuffling rises with the share of known facts in the puzzle: +18.1 pp per unit share [7.0, 29.5]. For Gemma-3-12B the slope is +9.1 [−4.0, 22.3]. For the thinking models in range (Gemma-4-E2B, Ministral-3-3B/8B-R, Qwen3.5-0.8B, Qwen3.5-2B) the slopes are near 0 with wide CIs.

### 3.3 Q3: does puzzle size matter?

![By size](../results/figures/fig5_size.png)

*Figure 5. E2 by number of houses, for models with ≥ 200 answered cells per group at every size.*

Gemma-3-12B's shuffle cost grows with puzzle size: +9.4 [1.2, 17.6] at 3 houses, +13.1 [7.7, 18.9] at 4, and +21.6 [15.0, 28.3] at 5. The linear trend is +6.1 pp per house [0.8, 11.3]. The harder the puzzle, the more this model leans on memory. Every thinking model stays flat at 0 across sizes. Llama-3.1-8B has enough data only at 3 houses (+5.6 [−7.1, 18.3]).

### 3.4 Q4: size and family

**Within families (E6, large − small, E2):**

| Family | Estimate | Interpretation |
|---|---|---|
| Gemma-4 | −0.2 [−1.9, 1.5] | equivalent |
| Ministral-3-R | −1.3 [−4.5, 1.8] | equivalent |
| Qwen3.5, 9B − 0.8B | −6.2 [−13.9, 1.0] | inconclusive |
| Qwen3.5, 2B − 0.8B | −6.1 [−13.8, 1.1] | inconclusive |
| Qwen3.5, 9B − 2B | −0.1 [−0.6, 0.5] | equivalent |
| Llama-3 | +6.6 [−11.5, 24.1] | inconclusive |
| Gemma-3 | not estimable | Gemma-3-1B has too few valid answers |

**Across families:** the mean over the reasoning models minus the mean over the non-reasoning models, each restricted to models meeting the minimum-data rule (listed in the `n_cells` column of [results/estimates.csv](../results/estimates.csv)):

| Estimand | Reasoning − non-reasoning | Models averaged |
|---|---|---|
| E1 | −5.7 [−9.8, −1.8] | 7 reasoning, 3 non-reasoning |
| E2 | −7.1 [−13.5, −0.9] | 7 reasoning, 3 non-reasoning |
| E3 | −20.9 [−30.1, −12.1] | Gemma-4-E2B vs Llama-3.1-8B and Gemma-3-12B |

Models at ceiling (Qwen3.5-9B, Gemma-4-12B and, at cell level, Qwen3.5-2B) could make the reasoning mean look smaller by themselves, so the contrast was recomputed without them ([results/ceiling_robust_contrast.csv](../results/ceiling_robust_contrast.csv)): E1 −5.4 [−9.7, −1.3], E2 −6.5 [−13.2, −0.04]. It holds, although the E2 bound is close to 0.

**The family's reasoning mode matters more than parameter count.** A 2B-effective reasoning model shows no knowledge effect, while a 12B non-reasoning model shows a large one.

### 3.5 Sensitivity analyses

**Gemma-3-12B, E2 under alternative analyses:**

| Analysis | E2 |
|---|---|
| Primary (letter + cloze labels, valid grids) | +15.4 [11.4, 19.3] |
| Letter-only labels | +12.3 [9.2, 15.5] |
| Cloze-only labels | +5.6 [3.1, 8.3] |
| All parsed answers, not only valid grids | +15.6 [11.7, 19.6] |
| Unanswered responses counted as wrong | +15.5 [11.6, 19.4] |
| Two-way template × person bootstrap | +15.4 [8.2, 22.3] |

For Llama-3.1-8B, letter-only labels give E2 +10.7 [4.7, 16.5]; cloze-only labels (+2.9 [−2.5, 8.2]) and the two-way bootstrap (+7.4 [−7.6, 22.4]) include 0. For the thinking models, every alternative stays within about ±3 pp ([results/estimates.csv](../results/estimates.csv), estimands starting with `S_`).

### 3.6 Exploratory: matching knowledge density

All models see the same puzzles, but each knows a different share of their facts. The average share of sure-known cells per puzzle ranges from 14.9% (Ministral-3-3B-R) to 37.3% (Llama-3.1-8B). Gemma-4-12B sits with the small models at 18.9%: with thinking off, it knows few of these people. Because more known-but-shuffled facts per puzzle could raise interference, the contrasts were recomputed with each model's puzzles reweighted to a common mix of density strata (0–20%, 20–40%, ≥ 40% sure-known cells; the reference mix is pooled over all 11 models). The effective number of puzzle pairs stays between 1,060 and 1,883 of 1,920 ([results/density_weights.csv](../results/density_weights.csv)). This analysis was added after the first results were seen and is exploratory.

**Density-matched estimates** (estimands starting with `DM_` in the estimates table):

- **Gemma-3-12B:** E1 +10.8 [7.0, 14.6], E2 +15.4 [11.0, 19.9], E3 +14.5 [9.3, 19.3]. Within strata its E2 is the same at 0–20% (+15.5 [8.3, 22.9]) and 20–40% (+15.6 [10.2, 21.2]).
- **Llama-3.1-8B:** E1 +5.2 [−1.2, 11.6], E2 +9.3 [−1.5, 20.2], E3 +12.0 [1.0, 23.4].
- **Thinking models:** unchanged (Gemma-4-E2B E2 +0.2 [−1.4, 1.9]; Ministral-3-3B-R +0.9 [−1.6, 3.4]; Ministral-3-8B-R −1.0 [−2.7, 0.6]; Qwen3.5-2B 0.0 [−0.5, 0.5]).
- **Reasoning − non-reasoning:** E1 −6.3 [−10.6, −2.3], E2 −8.6 [−15.6, −1.5], E3 −17.0 [−27.3, −6.6].

Differences in knowledge density do not explain the results. One small exception: Ministral-3-8B-R shows −2.8 [−5.4, −0.4] in the 20–40% stratum, i.e. *slightly better* on shuffled known facts.

### 3.7 Reproducibility of sampled runs

Ministral-3-8B-R was run twice, independently, with identical per-puzzle seeds ([results/reproducibility_check.json](../results/reproducibility_check.json)). The aggregate rates reproduce (84.3% vs 84.9% solved), but the two runs agree on 84.8% of individual puzzles, and only 19.6% of answers are identical. Batched sampling is not bit-reproducible even with fixed seeds. Puzzle-level outcomes carry sampling noise, which the template-cluster bootstrap absorbs; the first run is the one analysed.

## 4. Conclusions

1. **Without native reasoning, models use parametric knowledge while solving logic puzzles.** It helps when facts are true, hurts when they are shuffled, and when they err on familiar people they write the remembered real value. In Gemma-3-12B the reliance grows with puzzle size.
2. **With native reasoning, the effect disappears, even in small models.** Gemma-4-E2B and Ministral-3-3B-Reasoning solve 81–85% of the puzzles and are statistically equivalent to "no knowledge effect", although they have room to show one. They follow the clues, not their memory, and they do not spend extra tokens doing so. Qwen3.5-2B joins them at 85% solved.
3. **Small reasoning models are both more accurate and more robust to misleading world knowledge than a 12B model without reasoning.** The remaining weakness of the smallest reasoning model (Qwen3.5-0.8B) is not knowledge interference but degenerate looping (73% of puzzles). One size step up, Qwen3.5-2B loops on only 2.6% of puzzles while knowing barely more about these people (birthplace 2.1% vs 1.5% sure-known, occupation 30.1% vs 26.6%).

## 5. Limitations

- **Ceiling:** Qwen3.5-9B and Gemma-4-12B are at ceiling, and Qwen3.5-2B nearly so at cell level, so their nulls are uninformative; the contrasts were checked without them.
- **Floor:** Gemma-3-1B and Llama-3.2-1B rarely give valid grids, so their knowledge estimates are mostly insufficient or imprecise. Qwen3.5-0.8B's estimates rest on the 11% of puzzles it answers, which are likely its easiest.
- **Probes measure retrieval without reasoning.** A thinking model might recall more during its reasoning than the closed-book probe shows.
- **Birthplace knowledge is scarce for small models** (1.5–8.3% sure-known), so their estimates rest mostly on occupation.
- **Sampling noise:** single sampled runs vary at the puzzle level (Section 3.7); conclusions rely on aggregates.
- **Scope:** 11 models, 5 families; the reasoning vs non-reasoning contrast is descriptive, not a population test.

## 6. Open questions

- Does the robustness come from the reasoning trace itself? Run the thinking models with thinking switched off on the same puzzles (Qwen3.5, Gemma-4).
- Probe knowledge *with* reasoning on, to check whether reasoning models suppress, rather than lack, the remembered facts.
- Harder settings where thinking models are not at ceiling, such as 6-house puzzles or more attributes, so the large reasoning models also have room to show an effect.
- Address Qwen3.5-0.8B's looping, for example with targeted training against repetition.
