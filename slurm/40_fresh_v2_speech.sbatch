#!/bin/bash
#SBATCH --job-name=semrta-fresh-speech
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --array=0-2%1
#SBATCH --output=logs/semrta-fresh-speech-%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from semrta_research}"
module load python/3.11.6
source .venv/bin/activate
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
python scripts/run_frozen_v2_study.py speech --index "$SLURM_ARRAY_TASK_ID"
