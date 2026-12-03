#!/bin/bash
#SBATCH --job-name=semrta-v2-audit
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --output=logs/semrta-v2-audit-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the semrta_research directory}"
module load python/3.11.6
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
python scripts/audit_parser_v2_results.py \
  --seed "${SEMRTA_SEED:-900}" \
  --output "results/v2_evaluation_audit_seed${SEMRTA_SEED:-900}"
