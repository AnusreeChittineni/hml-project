#!/bin/bash
#SBATCH --job-name=numsense-num-eval
#SBATCH --partition=ice-gpu
#SBATCH --array=0-19
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/models_num_%a_%A.out
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source pace/env.sh
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
CONFIG=${CONFIG:-configs/models_numerosity.yaml}
mapfile -t KEYS < <(python -m numsense list-models -c "$CONFIG")
n_seeds=$(python -c "import yaml, sys; print(yaml.safe_load(open(sys.argv[1]))['n_seeds'])" "$CONFIG")
m_idx=$((SLURM_ARRAY_TASK_ID / n_seeds))
seed=$((SLURM_ARRAY_TASK_ID % n_seeds))
key=${KEYS[$m_idx]}
echo "[models-num] task=$SLURM_ARRAY_TASK_ID model=$key seed=$seed"
python -m numsense extract -c "$CONFIG" --seed "$seed" --model "$key"
python -m numsense analyze -c "$CONFIG" --seed "$seed" --model "$key"
echo "[models-num] $key seed=$seed done"
