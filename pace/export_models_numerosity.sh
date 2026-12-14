#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")/.."
OUT=${1:-results_models_numerosity_light.tgz}
tar czf "$OUT" \
    --exclude='features' \
    --exclude='features_dev' \
    results/models_numerosity \
    docs/model_comparison_results \
    docs/figures \
    configs/models_numerosity.yaml \
    configs/models_combined.yaml
echo "Exported lightweight archive -> $OUT"
