#!/bin/bash
#SBATCH --job-name=numsense-aggregate
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=logs/aggregate_%j.out
# Hypothesis tests, figures and summary.md (CONFIG picks the run: default core, or configs/models.yaml).
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source pace/env.sh
python -m numsense aggregate -c "${CONFIG:-configs/default.yaml}"
