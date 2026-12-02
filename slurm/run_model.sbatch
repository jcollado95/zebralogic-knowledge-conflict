#!/bin/bash
# Knowledge probes + puzzle run for ONE model on ONE GPU (A100-40GB class, bf16).
#
#   sbatch --export=ALL,MODEL=Qwen3.5-2B,MODEL_ROOT=/path/to/checkpoints,CONDA_ENV=/path/to/env slurm/run_model.sbatch
#
# MODEL        name as in configs/models.json
# MODEL_ROOT   directory with the checkpoints laid out as <MODEL_ROOT>/<hf_id> (e.g. $MODEL_ROOT/Qwen/Qwen3.5-2B)
# CONDA_ENV    environment with vLLM 0.32.0 (see README, "Software stack")
# OUT          output directory (default: runs/)         CONCURRENCY  concurrent requests (default 128)
# STEPS        probe | puzzles | both (default both). The puzzle set depends on the probe labels of all models, so
#              a from-scratch rebuild runs STEPS=probe for every model first (see README, "Order of steps").
# The scripts are resumable: rerunning the same command continues from the records already written.
#SBATCH --job-name=zl-knowledge
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x_%j.out
set -u
OUT=${OUT:-runs}; CONCURRENCY=${CONCURRENCY:-128}; STEPS=${STEPS:-both}
mkdir -p "$OUT" logs
eval "$(conda shell.bash hook)"; conda activate "$CONDA_ENV"
export HF_HUB_OFFLINE=1
python -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__)" || exit 4

# request files (not versioned: ~40 MB and ~7 MB)
if [ "$STEPS" != puzzles ] && [ ! -f "$OUT/requests_probe.jsonl" ]; then
    python src/probe.py data/people.csv data/countries.json data/occupations.json "$OUT/probe_build" && cp "$OUT/probe_build/requests_probe.jsonl" "$OUT/requests_probe.jsonl"
fi
if [ "$STEPS" != probe ] && [ ! -f "$OUT/requests_puzzles.jsonl" ]; then
    python src/build_requests.py data/puzzles.parquet "$OUT/requests_puzzles.jsonl"
fi

# 1) knowledge probes: closed book, greedy, thinking off where the chat template has a switch (155,870 requests)
if [ "$STEPS" != puzzles ]; then
    python src/run_models.py configs/models.json "$OUT/requests_probe.jsonl" "$OUT/probe" \
        --models "$MODEL" --model-root "$MODEL_ROOT" --probe --concurrency "$CONCURRENCY" || true
    gzip -kf "$OUT/probe_${MODEL}_greedy.jsonl"
fi

# 2) puzzles: native thinking on, the model's recommended sampling, 30,000-token budget with loop stop (1,920 requests)
if [ "$STEPS" != probe ]; then
    python src/run_models.py configs/models.json "$OUT/requests_puzzles.jsonl" "$OUT/main" \
        --models "$MODEL" --model-root "$MODEL_ROOT" --decoding recommended --concurrency "$CONCURRENCY" || true
    gzip -kf "$OUT/main_${MODEL}_recommended.jsonl"
fi
