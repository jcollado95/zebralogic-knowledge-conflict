# Does parametric knowledge help or hurt logical reasoning?

Native-reasoning and non-reasoning language models solve ZebraLogic grid puzzles filled with **real people and their real facts** (birthplace, occupation), either **true** or **shuffled** (every fact moved to another person, so none is true). Because each model is also probed closed-book on every fact, the study can ask, per model, whether *knowing* a fact changes how well the model reasons with it:

- **Facilitation (E1):** with true facts, are known facts placed more accurately than unknown ones?
- **Shuffle cost (E2):** do shuffled facts hurt known facts more than unknown ones?
- **Intrusion (E3):** when a model errs on a shuffled fact, does it write the person's *real* value?

11 models (Llama-3, Gemma-3, Qwen3.5, Gemma-4, Ministral-3 Reasoning; 0.8B to 12B), 3,840 identical puzzles per model, recommended sampling, native thinking where available.

## Main result

| | non-reasoning models | reasoning models |
|---|---|---|
| Puzzles solved (true facts) | 0.1% – 19.1% | 10.2% (Qwen3.5-0.8B, loops on 73%) and 81% – 100% for the other six |
| Knowledge effect (E2) | Gemma-3-12B **+15.4 pp** [11.4, 19.3], growing with puzzle size; Llama-3.1-8B +7.4 [−1.3, 16.0] | statistically equivalent to 0 for Gemma-4-E2B and both Ministral-3 Reasoning models; the others are at ceiling |
| Real-value intrusion (E3) | Gemma-3-12B +13.9 pp, Llama-3.1-8B +16.9 pp | no evidence |

Without native reasoning, models use what they remember about a person while solving the puzzle: it helps when the facts are true and hurts when they are shuffled. With native reasoning the effect disappears, even in models with 2–3B parameters. See the full write-up in **[docs/report.md](docs/report.md)** and the study design in **[docs/design.md](docs/design.md)**.

![E1-E3 per model](results/figures/fig3_effects.png)

## Repository layout

| Path | Content |
|---|---|
| `docs/design.md` | questions, design, outcomes, estimands, decision rules |
| `docs/report.md` | results, sensitivity analyses, conclusions, limitations |
| `data/` | person population, puzzle set, probe questions and labels (see [data/README.md](data/README.md)) |
| `results/` | all result tables and figures (see [results/README.md](results/README.md)) |
| `src/` | code of every step, from the Wikidata query to the figures |
| `configs/models.json` | models, chat-template switches, server flags, recommended sampling settings |
| `slurm/run_model.sbatch` | probes + puzzle run of one model on one GPU |
| `requirements.txt`, `environment.yml` | analysis environment (CPU); `requirements-gpu.txt`: model-run stack |

## Pipeline

Run everything from the repository root. Steps 1–2 only rebuild files that are already committed in `data/`; the committed files are the ones used in the study.

1. **People** (optional; the snapshot is `data/people.csv`): `python src/fetch_people.py data/people.csv`, then `python src/country_labels.py data/people.csv data/country_labels.csv`.
2. **Puzzles and probes** (deterministic; rebuilding reproduces the committed files exactly):
   ```
   python src/puzzles.py data/zebra_grid.parquet data/people.csv data/puzzles.parquet 16
   python src/probe.py data/people.csv data/country_labels.csv runs/probe_build
   python src/build_requests.py data/puzzles.parquet runs/requests_puzzles.jsonl
   ```
3. **Model runs** (GPU; one job per model): `sbatch --export=ALL,MODEL=Qwen3.5-2B,MODEL_ROOT=/path/to/checkpoints,CONDA_ENV=/path/to/env slurm/run_model.sbatch`. It runs the closed-book probes (51,330 requests, thinking off) and then the 3,840 puzzles (thinking on, recommended sampling, 30,000-token budget with loop stop) and writes `runs/probe_<model>_greedy.jsonl[.gz]` and `runs/main_<model>_recommended.jsonl[.gz]`.
4. **Knowledge labels:** `python src/probe_scoring.py data/probe_key.parquet data/probe_questions.parquet runs data/probe_labels.csv.gz` and `python src/location_decision.py data/probe_labels.csv.gz results/location_decision.json`.
5. **Analysis:** `python src/analyze.py data runs results` (about 3 minutes for B = 10,000 bootstrap replicates), then `python src/make_figures.py results results/figures` and `python src/check_dataset.py data results/dataset_checks.json`.

The committed puzzle set and probe files are reproduced exactly by step 2, and the committed labels by step 4 from the raw probe outputs (up to floating-point rounding in `cloze_margin`).

## Software stack of the model runs

bf16 weights on A100-40GB GPUs, vLLM 0.32.0 (CUDA 12.9 build), transformers 5.19.0, torch 2.13.0, `mistral_common` 1.12.0 (see [requirements-gpu.txt](requirements-gpu.txt)). The analysis needs only pandas, pyarrow, numpy, matplotlib (`pip install -r requirements.txt`).

## What is not in the repository

- **Raw model generations** (`runs/*.jsonl`, about 200 MB compressed, including the reasoning traces) are excluded because of their size. `results/puzzles_scored.parquet` and `results/cells_scored.parquet` contain every scored puzzle and person × fact cell (outcome, finish reason, token counts, labels), which is what all estimates are computed from.
- **Reproducibility of sampled runs.** Sampling uses a per-puzzle seed, but batched vLLM inference is not bit-reproducible, so rerunning a model reproduces the aggregate rates, not individual answers (report, Section 3.7).
