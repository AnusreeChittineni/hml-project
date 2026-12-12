#!/bin/bash
#SBATCH --job-name=numsense-photos
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/photos_%j.out
# H3: real photos. Most of the time is the permutation test, which uses all CPUs.
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source pace/env.sh
export HF_HUB_OFFLINE=1
python -m numsense all -c "${CONFIG:-configs/photos.yaml}"
