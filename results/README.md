# Results

Everything is produced by `src/analyze.py` (tables), `src/make_figures.py` (figures) and `src/check_dataset.py` from `data/` and the raw model outputs. Numbers in [docs/report.md](../docs/report.md) are copied from these files. All effects are in percentage points.

| File | Content |
|---|---|
| `estimates.csv` | Every estimate: columns `model`, `estimand`, `size` (`all`, `3*3`, `4*3`, `5*3` = houses*attributes, `per_house` for trends, density strata for `DM_E2_cell_DiD_stratum`), `est`, 95% CI `lo`/`hi`, 90% CI `lo90`/`hi90`, two-sided bootstrap `p`, `p_holm` (Holm across models, for E1–E3 at `size = all`), `enough_cells` (the ≥ 200-cells rule), `n_cells` (group sizes, or the models entering a contrast). |
| `descriptives.csv` | Solved, parsed, valid, answered, loop and length-stop rates, cell accuracy and token medians by model × size × condition (`aligned` = true facts, `conflict` = shuffled facts). |
| `puzzles_scored.parquet` | One row per model × puzzle: finish reason, parsed / valid / answered, solved, cell accuracy, completion tokens, reasoning length, share of sure-known cells. |
| `cells_scored.parquet` | One row per model × puzzle × person × fact: label, correctness, intrusion, answered. |
| `density_weights.csv` | Knowledge-density strata, weights and effective sample size per model (exploratory analysis). |
| `token_twins.csv` | Ratio of generated tokens, shuffled / true twin. |
| `ceiling_robust_contrast.csv` | Reasoning − non-reasoning contrast without the models at ceiling. |
| `label_yield.csv` | Number and share of probed people that each model sure-knows / sure-doesn't-know, per fact. |
| `location_decision.json` | The birthplace-or-birth-country decision rule and its result. |
| `dataset_checks.json` | Integrity checks of the puzzle set and label coverage per model × fact. |
| `reproducibility_check.json` | Two independent runs of Ministral-3-8B-Reasoning with identical seeds. |
| `figures/` | Figures 1–5 of the report. |

## Estimand names in `estimates.csv`

| Prefix / name | Meaning |
|---|---|
| `E1_facilitation`, `E2_cell_DiD`, `E3_intrusion_excess` | primary estimands (see [docs/design.md](../docs/design.md)) |
| `E1c_conflict_gap` | known − unknown cell accuracy under shuffled facts |
| `E4_slope_*` | slope of the twin difference in `d_puz` (solved), `d_cell` (cell accuracy), `d_unans` (unanswered), `d_loop` (loop/length stops), `d_logtok` (log tokens) on the share of known facts |
| `E5_trend_*`, `E5_E3_unsolved` | trend per added house; E3 on unsolved puzzles |
| `E6_*` | between-model contrasts (`model` holds the contrast label) |
| `S_*` | sensitivity analyses (letter-only / cloze-only labels, all parsed answers, unanswered counted as wrong, two-way bootstrap) |
| `DM_*` | exploratory knowledge-density matched analysis |
