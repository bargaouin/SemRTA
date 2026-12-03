#!/usr/bin/env bash
#SBATCH --job-name=semrta-controlled
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
source "${SEMRTA_VENV:-$PWD/.venv}/bin/activate"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m semrta.cli suite --config configs/athena.json
python -m pip freeze > results/controlled_athena/pip-freeze.txt
