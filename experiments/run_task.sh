#!/bin/bash
#SBATCH --job-name=s766
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%A_%a.out
# One line of jobs.txt per array task. A task that is stopped part-way resumes from its last
# epoch when it is submitted again; a finished one is skipped.
set -euo pipefail
module load Python/3.13.1-GCCcore-14.2.0 2>/dev/null || true
unset PYTHONPATH
source ~/stat766/venv/bin/activate
cd ~/stat766/final
LINE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "${JOBS:-jobs.txt}")
echo "task ${SLURM_ARRAY_TASK_ID}: python ${LINE}"
python ${LINE}
