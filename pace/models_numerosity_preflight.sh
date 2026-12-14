#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")/.."
source pace/env.sh

echo "[preflight] checking developmental checkpoints (seeds 0-9, mixed & random_only, epoch 30)..."
python - <<'PY'
from pathlib import Path
from numsense.models.registry import load_validated_scratch_model

missing = []
for seed in range(10):
    for regime in ("mixed", "random_only"):
        p = Path(f"data/models/developmental/seed{seed}/{regime}/epoch_30.pt")
        if not p.exists():
            missing.append(str(p))
        else:
            _, _, h = load_validated_scratch_model(p, expected_regime=regime, expected_epoch=30, expected_seed=seed)
            print(f"  OK {p} hash={h}")
if missing:
    raise SystemExit(f"Missing {len(missing)} checkpoints:\n  " + "\n  ".join(missing))
print("[preflight] all 20 checkpoints verified.")
PY

if [ -d results/models ]; then
    echo "[preflight] found existing results/models/"
elif [ -f results_light.tgz ]; then
    echo "[preflight] results/models/ absent; results_light.tgz available for combine-models"
else
    echo "[preflight] WARNING: neither results/models/ nor results_light.tgz found; combined aggregation needs one of them."
fi

for s in $(seq 0 9); do
    if [ -f "data/stimuli/models/seed${s}/manifest.csv" ] && [ -f "data/stimuli/models/seed${s}/params.json" ]; then
        echo "  OK source stimuli data/stimuli/models/seed${s}"
    else
        echo "  NOTE data/stimuli/models/seed${s} not found; prep will generate deterministic matched stimuli under data/stimuli/models_numerosity/seed${s}"
    fi
done
