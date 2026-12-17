#!/bin/bash
#SBATCH --job-name=s766_prep
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
module load Python/3.13.1-GCCcore-14.2.0 2>/dev/null || true
unset PYTHONPATH
source ~/stat766/venv/bin/activate
cd ~/stat766/final
python prepare.py
