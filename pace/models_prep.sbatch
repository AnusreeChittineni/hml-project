#!/bin/bash
#SBATCH --job-name=numsense-models-prep
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/models_prep_%j.out
# Model comparison, step 1 (CPU only): stimuli and manifests for every seed, and the photo manifest.
# Done once up front so the per-model jobs never write the same files at the same time.
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source pace/env.sh
export HF_HUB_OFFLINE=1
CONFIG=${CONFIG:-configs/models.yaml} PHOTOS=${PHOTOS:-configs/models_photos.yaml}
n=$(python -c "import yaml, sys; print(yaml.safe_load(open(sys.argv[1]))['n_seeds'])" "$CONFIG")
for s in $(seq 0 $((n - 1))); do
  python -m numsense data -c "$CONFIG" --seed "$s"
done
python -m numsense data -c "$PHOTOS"
echo "[prep] done"
