#!/usr/bin/env bash
#SBATCH --job-name=semrta-llm
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
source "${SEMRTA_VENV:-$PWD/.venv}/bin/activate"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
seed="${SLURM_ARRAY_TASK_ID:-${SEMRTA_SEED:-0}}"
data="data/llm_asr_seed${seed}.jsonl"
out="results/llm_asr_seed${seed}"
mkdir -p "$out"
python -m semrta.speech llm --input "data/measured_asr_seed${seed}.jsonl" --output "$data" --model "${SEMRTA_LLM_MODEL:-Qwen/Qwen2.5-3B-Instruct}"
python scripts/speech_diagnostics.py --data "$data" --output "$out"
python -m semrta.cli fit --data "$data" --output "$out/calibration.json"
python -m semrta.cli run --data "$data" --calibration "$out/calibration.json" --output "$out/episodes.jsonl"
python -m semrta.cli analyze --episodes "$out/episodes.jsonl" --output "$out"
python -m pip freeze > "$out/pip-freeze.txt"
nvidia-smi > "$out/gpu.txt"
