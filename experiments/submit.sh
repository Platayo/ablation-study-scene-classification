#!/bin/bash
# Usage: bash submit.sh [max GPUs at once, default 6]
set -euo pipefail
cd ~/stat766/final
mkdir -p logs
MAX=${1:-6}
N=$(wc -l < jobs.txt)
if [ -f ~/stat766/final_runs/cache/meta.json ]; then
  sbatch --array=1-${N}%${MAX} run_task.sh
else
  PREP=$(sbatch --parsable prepare.sh)
  echo "data preparation job: ${PREP}"
  sbatch --dependency=afterok:${PREP} --array=1-${N}%${MAX} run_task.sh
fi
