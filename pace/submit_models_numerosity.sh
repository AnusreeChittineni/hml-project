#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
CONFIG=${CONFIG:-configs/models_numerosity.yaml}
COMB_CONFIG=${COMB_CONFIG:-configs/models_combined.yaml}
export CONFIG COMB_CONFIG
prep=$(sbatch --parsable pace/models_numerosity_prep.sbatch | cut -d';' -f1)
eval_arr=$(sbatch --parsable --dependency=afterok:"$prep" pace/models_numerosity.sbatch | cut -d';' -f1)
agg=$(sbatch --parsable --dependency=afterok:"$eval_arr" pace/models_numerosity_aggregate.sbatch | cut -d';' -f1)
echo "prep=$prep -> eval_array(0-19)=$eval_arr -> combine_aggregate=$agg"
echo "watch:  squeue -u $USER     logs:  ls logs/models_num_*"
