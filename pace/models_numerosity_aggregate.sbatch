#!/bin/bash
#SBATCH --job-name=numsense-num-agg
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/models_num_agg_%j.out
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source pace/env.sh
NUM_CONFIG=${NUM_CONFIG:-configs/models_numerosity.yaml}
COMB_CONFIG=${COMB_CONFIG:-configs/models_combined.yaml}
python -m numsense aggregate -c "$NUM_CONFIG"
python -m numsense combine-models -c "$COMB_CONFIG"
python -m numsense publish-models -c "$COMB_CONFIG"
echo "[models-num-agg] done"
