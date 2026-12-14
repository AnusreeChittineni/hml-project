#!/bin/bash
#SBATCH --job-name=numsense-dev-agg
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/dev_agg_%j.out
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source pace/env.sh
python -m numsense dev-aggregate -c "${CONFIG:-configs/developmental.yaml}"
