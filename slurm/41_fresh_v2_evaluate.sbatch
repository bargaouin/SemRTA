#!/bin/bash
#SBATCH --job-name=semrta-fresh-eval
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --array=0-2%3
#SBATCH --output=logs/semrta-fresh-eval-%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from semrta_research}"
module load python/3.11.6
source .venv/bin/activate
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
python scripts/run_frozen_v2_study.py evaluate --index "$SLURM_ARRAY_TASK_ID"
