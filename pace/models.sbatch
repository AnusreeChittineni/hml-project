#!/bin/bash
#SBATCH --job-name=numsense-models
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/models_%a_%A.out
# Model comparison, step 2: one array task = one model, all seeds in turn. submit_models.sh sets --array.
# Finished seeds are cached (features) or quickly redone (tables), so a requeued task resumes.
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source pace/env.sh
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
CONFIG=${CONFIG:-configs/models.yaml}
mapfile -t KEYS < <(python -m numsense list-models -c "$CONFIG")
key=${KEYS[$SLURM_ARRAY_TASK_ID]}
n=$(python -c "import yaml, sys; print(yaml.safe_load(open(sys.argv[1]))['n_seeds'])" "$CONFIG")
echo "[models] task $SLURM_ARRAY_TASK_ID = $key, seeds 0-$((n - 1))"
for s in $(seq 0 $((n - 1))); do
  python -m numsense extract -c "$CONFIG" --seed "$s" --model "$key"
  python -m numsense analyze -c "$CONFIG" --seed "$s" --model "$key"
done
echo "[models] $key done"
