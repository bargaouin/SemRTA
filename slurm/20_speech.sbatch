#!/usr/bin/env bash
#SBATCH --job-name=semrta-speech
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
groups="${SEMRTA_GROUPS:-240}"
dataset="data/speech_source_seed${seed}.jsonl"
audio="data/audio_seed${seed}"
speech="data/measured_asr_seed${seed}.jsonl"
out="results/measured_asr_seed${seed}"
mkdir -p "$out"
python -m semrta.cli generate --groups "$groups" --seed "$seed" --output "$dataset"
python -m semrta.speech synth --data "$dataset" --output "$audio"
python -m semrta.speech asr --data "$dataset" --manifest "$audio/audio_manifest.jsonl" --output "$speech" --model "${SEMRTA_ASR_MODEL:-large-v3}" --resume
python scripts/speech_diagnostics.py --data "$speech" --output "$out"
python -m semrta.cli fit --data "$speech" --output "$out/calibration.json"
python -m semrta.cli run --data "$speech" --calibration "$out/calibration.json" --output "$out/episodes.jsonl"
python -m semrta.cli analyze --episodes "$out/episodes.jsonl" --output "$out"
python -m pip freeze > "$out/pip-freeze.txt"
nvidia-smi > "$out/gpu.txt"
