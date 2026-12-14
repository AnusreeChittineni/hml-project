#!/bin/bash
#SBATCH --job-name=numsense-dev
#SBATCH --array=0-9
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/dev_%a_%A.out
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source pace/env.sh
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
python -m numsense dev-all -c "${CONFIG:-configs/developmental.yaml}" --seed "$SLURM_ARRAY_TASK_ID"
