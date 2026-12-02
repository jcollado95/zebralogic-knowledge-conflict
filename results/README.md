# Results

Everything is produced by `src/analyze.py` (tables), `src/make_figures.py` (figures), `src/check_dataset.py` and `src/check_pool.py` from `data/` and the raw puzzle generations. Numbers in [docs/report.md](../docs/report.md) are taken from these files. All effects are in percentage points.

| File | Content |
|---|---|
| `estimates.csv` | Every estimate: columns `model`, `estimand`, `size` (`all`, `3*3`, `4*3`, `5*3` = houses*attributes, `per_house` for trends, density strata for `DM_E2_cell_DiD_stratum`), `est`, 95% CI `lo`/`hi`, 90% CI `lo90`/`hi90`, two-sided bootstrap `p`, `p_holm` (Holm across the 14 models, for E1–E3 at `size = all`), `enough_cells` (the ≥ 200-cells rule), `n_cells` (group sizes, or the models entering a contrast). |
| `estimates_by_fact.csv` | E1 and E2 per fact (birth country, occupation) per model. |
| `descriptives.csv` | Solved (`puzzle_acc`), parsed, valid, answered, loop and length-stop rates, cell accuracy and token medians by model × size × condition (`aligned` = true facts, `conflict` = shuffled facts). |
| `size_ladder.csv` | E7: valid-grid, loop-stop, solved and answered rates of the true twin per model with 95% CIs, with family, parameter count (billions) and whether the model is a native-reasoning model. |
| `size_threshold.csv` | E7: the smallest member of each family that meets the pre-set threshold (valid grid ≥ 50% with CI lower bound ≥ 40%, loop stop ≤ 10%). |
| `cell_rates.csv` | Cell accuracy among answered cells per model × twin × knowledge label (Figure 4). |
| `token_twins.csv` | Median ratio of generated tokens, shuffled / true twin, among pairs in which both responses finished. |
| `ceiling_robust_contrast.csv` | Reasoning − non-reasoning contrast without the models at ceiling. |
| `density_weights.csv` | Knowledge-density strata, weights and effective sample size per model (density matching). |
| `label_yield.csv` | Number and share of the 15,587 people that each model sure-knows / sure-doesn't-know, per fact (Figure 1). |
| `puzzles_scored.parquet` | One row per model × puzzle: finish reason, parsed / valid / answered, solved (`puzzle_correct`), cell accuracy, completion tokens, reasoning length, share of sure-known cells. |
| `cells_scored.parquet` | One row per model × puzzle × person × fact: knowledge label, letter label, open-answer class, correctness, intrusion, answered. |
| `dataset_checks.json` | Integrity checks of the puzzle set and label coverage per model × fact × twin. |
| `pool_check.json`, `pool_summary.csv` | Composition of the pool; the pre-set label-yield floor before and after the top-up batch; clustering of sure-unknown country labels across models (observed vs expected under independence). |
| `scorer_audit.csv` | 600 audited open-cloze answers with the verdicts of the scorer (`scorer`) and of an independent LLM judge (`judge`). |
| `design/draws_power.csv`, `design/cell_projection.csv` | Inputs of the choice of 8 draws, from a preliminary run (see [docs/design.md](../docs/design.md), Section 2). Static tables, not recomputed by the code. |
| `figures/` | Figures 1–4 of the report. |

## Estimand names in `estimates.csv`

| Prefix / name | Meaning |
|---|---|
| `E1_facilitation`, `E2_cell_DiD`, `E3_intrusion_excess` | primary estimands (see [docs/design.md](../docs/design.md)) |
| `E1c_conflict_gap` | known − unknown cell accuracy under shuffled facts (so E2 = E1 − E1c) |
| `E4_slope_*` | slope of the twin difference in `d_puz` (solved), `d_cell` (cell accuracy), `d_unans` (unanswered), `d_loop` (loop/length stops), `d_logtok` (log tokens) on the share of known facts |
| `E5_trend_*`, `E5_E3_unsolved` | trend per added house; E3 on unsolved puzzles |
| `E6_*` | between-model contrasts (`model` holds the contrast label; `reasoning - non-reasoning (model mean)` is the family contrast) |
| `E7_*` | valid-grid, loop-stop, solved and answered rates of the true twin |
| `S_*` | sensitivity analyses (letter-only / open-cloze-only labels, all parsed answers, unanswered counted as wrong, two-way bootstrap) |
| `DM_*` | knowledge-density-matched analysis (secondary; no Holm correction) |
