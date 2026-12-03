#!/bin/bash
set -euo pipefail
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
mkdir -p logs
python scripts/run_frozen_v2_study.py preflight
speech_job=$(sbatch --parsable slurm/40_fresh_v2_speech.sbatch)
speech_job=${speech_job%%;*}
echo "Speech GPU array: $speech_job"
evaluation_job=$(sbatch --parsable --dependency="afterok:$speech_job" slurm/41_fresh_v2_evaluate.sbatch)
evaluation_job=${evaluation_job%%;*}
echo "Evaluation CPU array: $evaluation_job"
report_job=$(sbatch --parsable --dependency="afterok:$evaluation_job" slurm/42_fresh_v2_aggregate.sbatch)
report_job=${report_job%%;*}
echo "Combined report job: $report_job"
python - "$speech_job" "$evaluation_job" "$report_job" <<'PY'
import json, sys
from pathlib import Path
p=Path('results/frozen_v2_fresh/submissions.jsonl')
with p.open('a') as f:
    f.write(json.dumps(dict(zip(('speech_array','evaluation_array','report_job'),sys.argv[1:])))+'\n')
PY
squeue -j "$speech_job,$evaluation_job,$report_job"
