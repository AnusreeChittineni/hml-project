#!/bin/bash
# Model comparison: prep (CPU) -> one GPU task per model for the arrays and for the photos -> aggregate.
# Phoenix needs an account: export SBATCH_ACCOUNT=... SBATCH_QOS=... first (sbatch reads both).
set -eo pipefail
cd "$(dirname "$0")/.."
source pace/env.sh
mkdir -p logs
CONFIG=${CONFIG:-configs/models.yaml} PHOTOS=${PHOTOS:-configs/models_photos.yaml}
export CONFIG PHOTOS
n=$(python -m numsense list-models -c "$CONFIG" | wc -l)
prep=$(sbatch --parsable pace/models_prep.sbatch | cut -d';' -f1)
arr=$(sbatch --parsable --array=0-$((n - 1)) --dependency=afterok:"$prep" pace/models.sbatch | cut -d';' -f1)
pho=$(sbatch --parsable --array=0-$((n - 1)) --dependency=afterok:"$prep" pace/models_photos.sbatch | cut -d';' -f1)
agg=$(sbatch --parsable --dependency=afterok:"$arr":"$pho" pace/aggregate.sbatch | cut -d';' -f1)
echo "$n models. prep $prep -> arrays $arr + photos $pho -> aggregate $agg"
echo "watch:  squeue -u $USER     logs:  ls logs/models_*"
