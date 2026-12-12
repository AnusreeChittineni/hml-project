#!/bin/bash
# Core array + photos, then the hypothesis tests once both have succeeded.
# Phoenix needs an account: export SBATCH_ACCOUNT=... SBATCH_QOS=... first (sbatch reads both).
set -eo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
core=$(sbatch --parsable pace/core.sbatch | cut -d';' -f1)
photos=$(sbatch --parsable pace/photos.sbatch | cut -d';' -f1)
agg=$(sbatch --parsable --dependency=afterok:"$core":"$photos" pace/aggregate.sbatch | cut -d';' -f1)
echo "core array $core, photos $photos, aggregate $agg (waits for both)"
echo "watch:  squeue -u $USER     logs:  tail -f logs/core_0_$core.out"
