#!/bin/bash
#SBATCH --job-name=numsense-models-photos
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/models_photos_%a_%A.out
# Model comparison, photos (H3): one array task = one model. Most of the time is the permutation test.
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source pace/env.sh
export HF_HUB_OFFLINE=1
PHOTOS=${PHOTOS:-configs/models_photos.yaml}
mapfile -t KEYS < <(python -m numsense list-models -c "$PHOTOS")
key=${KEYS[$SLURM_ARRAY_TASK_ID]}
echo "[models-photos] task $SLURM_ARRAY_TASK_ID = $key"
python -m numsense extract -c "$PHOTOS" --model "$key"
python -m numsense analyze -c "$PHOTOS" --model "$key"
