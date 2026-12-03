#!/usr/bin/env bash
#SBATCH --job-name=semrta-llm-v2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
source "${SEMRTA_VENV:-$PWD/.venv}/bin/activate"
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
seed="${SLURM_ARRAY_TASK_ID:-${SEMRTA_SEED:-900}}"
data="data/llm_v2_asr_seed${seed}.jsonl"
cache="data/parser_v2_cache_seed${seed}.json"
out="results/llm_v2_asr_seed${seed}"
mkdir -p "$out"
revision_args=()
if [[ -n "${SEMRTA_LLM_REVISION:-}" ]]; then
    revision_args=(--revision "$SEMRTA_LLM_REVISION")
fi
python -m semrta.parser_v2 --input "data/measured_asr_seed${seed}.jsonl" \
    --output "$data" --cache "$cache" --resume \
    --model "${SEMRTA_LLM_MODEL:-Qwen/Qwen2.5-3B-Instruct}" "${revision_args[@]}"
python scripts/speech_diagnostics.py --data "$data" --output "$out"
python -m semrta.cli fit --data "$data" --output "$out/calibration.json"
python -m semrta.cli run --data "$data" --calibration "$out/calibration.json" --output "$out/episodes.jsonl"
python -m semrta.cli analyze --episodes "$out/episodes.jsonl" --output "$out"
python -m pip freeze > "$out/pip-freeze.txt"
nvidia-smi > "$out/gpu.txt"
python - <<'PY'
import json, os
from pathlib import Path
seed = os.environ.get('SLURM_ARRAY_TASK_ID', os.environ.get('SEMRTA_SEED', '900'))
p = Path(f'data/llm_v2_asr_seed{seed}.run.json')
print('Parser execution statistics:', json.loads(p.read_text())['statistics'], flush=True)
PY
