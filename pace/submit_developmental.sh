#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
CONFIG=${CONFIG:-configs/developmental.yaml}
export CONFIG
dev=$(sbatch --parsable pace/developmental.sbatch | cut -d';' -f1)
agg=$(sbatch --parsable --dependency=afterok:"$dev" pace/dev_aggregate.sbatch | cut -d';' -f1)
echo "developmental array $dev -> dev-aggregate $agg"
echo "watch:  squeue -u $USER     logs:  tail -f logs/dev_0_$dev.out"
