#!/bin/bash
#SBATCH --job-name=numsense-num-smoke
#SBATCH --partition=ice-gpu
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=logs/models_num_smoke_%j.out
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source pace/env.sh
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
CONFIG=${CONFIG:-configs/smoke_models_numerosity.yaml}
python -m numsense data -c "$CONFIG" --seed 0
python -m numsense extract -c "$CONFIG" --seed 0
python -m numsense analyze -c "$CONFIG" --seed 0
echo "[models-num-smoke] done"
