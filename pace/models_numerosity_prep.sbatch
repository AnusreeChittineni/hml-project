#!/bin/bash
#SBATCH --job-name=numsense-num-prep
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/models_num_prep_%j.out
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source pace/env.sh
export HF_HUB_OFFLINE=1
bash pace/models_numerosity_preflight.sh
CONFIG=${CONFIG:-configs/models_numerosity.yaml}
n=$(python -c "import yaml, sys; print(yaml.safe_load(open(sys.argv[1]))['n_seeds'])" "$CONFIG")
for s in $(seq 0 $((n - 1))); do
    python -m numsense data -c "$CONFIG" --seed "$s"
done
echo "[models-num-prep] done"
