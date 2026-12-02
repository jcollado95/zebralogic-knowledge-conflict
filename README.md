# Does parametric knowledge help or hurt logical reasoning?

Language models solve ZebraLogic grid puzzles filled with **real people and two of their real facts** (birth country, occupation), either **true** or **shuffled** (every fact moved to another person, so none is true). Because each model is also probed closed-book on every fact, the study can ask, per model, whether *knowing* a fact changes how well the model reasons with it:

- **Facilitation (E1):** with true facts, are known facts placed more accurately than unknown ones?
- **Shuffle cost (E2):** do shuffled facts hurt known facts more than unknown ones?
- **Intrusion (E3):** when a model errs on a shuffled fact, does it write the person's *real* value?

14 models in five families (Llama-3, Gemma-3, Qwen3.5, Gemma-4, Ministral-3 Reasoning; 0.8B to 12B parameters), 1,920 identical puzzles per model (120 templates × 8 draws × 2 twins), recommended sampling, native thinking where available.

## Main result

| | non-reasoning models (Llama-3, Gemma-3) | native-reasoning models (Qwen3.5, Gemma-4, Ministral-3 Reasoning) |
|---|---|---|
| Puzzles solved (true facts) | 0.0% – 20.9% | 12.7% for Qwen3.5-0.8B (loops on 71%), 81.7% – 99.6% for the other seven |
| Knowledge effect (E2) | Gemma-3-4B **+28.4 pp** [19.0, 37.9], Llama-3.1-8B +23.9 [11.6, 36.5], Llama-3.2-3B +18.7 [10.7, 26.9], Gemma-3-12B +18.1 [11.8, 24.1] | statistically equivalent to 0 for Qwen3.5-2B, Gemma-4-E2B and Ministral-3-3B-Reasoning; Ministral-3-8B-Reasoning is close to 0 but inconclusive; the others are at ceiling |
| Real-value intrusion (E3) | Gemma-3-12B +18.1 pp, Gemma-3-4B +16.1 pp | too few errors to estimate |

Without native reasoning, models from 3B parameters up use what they remember about a person while solving the puzzle: it helps when the facts are true and hurts when they are shuffled, also when the fact is the occupation (where the name gives no cue). With native reasoning the effect disappears from 2B parameters up. Below that, the limiting factors are degenerate repetition loops and invalid grids, not knowledge. See the full write-up in **[docs/report.md](docs/report.md)** and the study design in **[docs/design.md](docs/design.md)**.

![E1-E3 per model](results/figures/fig3_effects.png)

## Repository layout

| Path | Content |
|---|---|
| `docs/design.md` | questions, design, outcomes, estimands, decision rules |
| `docs/report.md` | results, sensitivity analyses, conclusions, limitations |
| `data/` | person pool, puzzle set, probe questions and labels (see [data/README.md](data/README.md)) |
| `results/` | all result tables and figures (see [results/README.md](results/README.md)) |
| `src/` | code of every step, from the Wikidata queries to the figures |
| `configs/models.json` | models, chat-template switches, server flags, recommended sampling settings |
| `slurm/run_model.sbatch` | probes + puzzle run of one model on one GPU |
| `requirements.txt`, `environment.yml` | analysis environment (CPU); `requirements-gpu.txt`: model-run stack |

## Pipeline

Run everything from the repository root. The committed files in `data/` are the ones used in the study; the steps below show how each was produced and which can be rebuilt exactly.

1. **People and countries** (needs the live Wikidata endpoints; Wikidata changes, so a rerun gives a different pool; the committed snapshot is `data/people.csv`): `python src/build_pool.py data/countries.json data/people.csv OUT_DIR` and `python src/build_countries.py data/people.csv data/countries.json`. [`src/build_pool.py`](src/build_pool.py) was reconstructed from the code that produced the snapshot and has not been re-run against the live endpoint since.
2. **Probe questions and requests** (deterministic; rebuilding reproduces the committed files exactly): `python src/probe.py data/people.csv data/countries.json data/occupations.json runs/probe_build` writes `probe_questions.parquet`, `probe_key.parquet` (committed in `data/`) and `requests_probe.jsonl` (155,870 requests, not committed).
3. **Model runs** (GPU; one job per model): `sbatch --export=ALL,MODEL=Qwen3.5-2B,MODEL_ROOT=/path/to/checkpoints,CONDA_ENV=/path/to/env slurm/run_model.sbatch`. It runs the closed-book probes (thinking off) and then the 1,920 puzzles (thinking on, recommended sampling, 30,000-token budget with loop stop) and writes `runs/probe_<model>_greedy.jsonl[.gz]` and `runs/main_<model>_recommended.jsonl[.gz]`. Add `STEPS=probe` or `STEPS=puzzles` to the `--export` list to run only one of the two parts (see "Order of steps" below).
4. **Knowledge labels:** `python src/probe_scoring.py data/probe_key.parquet data/probe_questions.parquet data/people.csv data/countries.json data/occupations.json runs data/probe_labels.csv.gz`.
5. **Strata and puzzles** (deterministic given the labels): `python src/strata.py data/probe_labels.csv.gz data/people.csv data/strata.csv`, then `python src/puzzles.py data/zebra_grid.parquet data/people.csv data/countries.json data/occupations.json data/strata.csv data/puzzles.parquet 8`, then `python src/build_requests.py data/puzzles.parquet runs/requests_puzzles.jsonl`.
6. **Analysis:** `python src/analyze.py data runs results` (about 3–5 minutes for B = 10,000 bootstrap replicates), then `python src/make_figures.py results results/figures`, `python src/check_dataset.py data results/dataset_checks.json` and `python src/check_pool.py data results/pool_check.json results/pool_summary.csv`.

**Order of steps.** The puzzle set depends on the knowledge labels (half of each puzzle's people are drawn from people that several models do not know), so a from-scratch rebuild runs the probes of all models first (step 3 with `STEPS=probe`), scores them (step 4), generates the puzzles (step 5) and only then runs them (step 3 with `STEPS=puzzles`). The committed `data/puzzles.parquet` and `data/strata.csv` are rebuilt exactly from the committed labels by step 5, and `results/` is rebuilt from the puzzle generations by step 6.

## Software stack of the model runs

bf16 weights on A100-40GB GPUs, vLLM 0.32.0 (CUDA 12.9 build), transformers 5.19.0, torch 2.13.0, `mistral_common` 1.12.0 (see [requirements-gpu.txt](requirements-gpu.txt)). The analysis needs only pandas, pyarrow, numpy, matplotlib (`pip install -r requirements.txt`).

## What is not in the repository, and reproducibility notes

- **Raw model outputs** (the probe outputs and the puzzle generations with their reasoning traces) are not included because of their size. `data/probe_labels.csv.gz` contains the knowledge label of every model × person × fact, and `results/puzzles_scored.parquet` and `results/cells_scored.parquet` contain every scored puzzle and person × fact cell (outcome, finish reason, token counts, labels). All estimates in `results/` are computed from these tables and the committed puzzle set; `src/analyze.py` run on the raw puzzle generations reproduces them. The labels cannot be re-derived from this repository without rerunning the probes.
- **Sampled runs are not bit-reproducible.** Sampling uses a per-puzzle seed, but batched vLLM inference is not bit-reproducible, so rerunning a model reproduces aggregate rates, not individual answers.
- **Seed namespace.** All random choices of the puzzle generator are seeded by (template id, a namespace string, draw). The namespace constant `SEED_NAMESPACE` in `src/puzzles.py` is the string that was used to generate the committed puzzle set; changing it generates a different (equally valid) puzzle set. The puzzle ids in the data use the label `main` instead.
- **Wikidata snapshot.** The person pool is a snapshot (November 2026); `src/build_pool.py` documents how it was drawn but will not return the same people today.
- **Scorer audit.** `results/scorer_audit.csv` lists 600 audited open-cloze answers with the verdicts of the scorer and of an independent LLM judge; the judging step itself is not part of the code.
