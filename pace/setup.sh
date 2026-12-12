#!/bin/bash
# Once, on a login node (needs internet): environment, model weights, PixMo photos.
set -eo pipefail
cd "$(dirname "$0")/.."
source pace/env.sh
[ -d .venv ] || python -m venv .venv
source .venv/bin/activate
python -c 'import sys; assert sys.version_info >= (3, 10), "Python 3.10+ needed: set PACE_PYTHON_MODULE (see: module spider anaconda3)"'
pip install --no-cache-dir -r requirements.txt
python -m numsense prefetch -c configs/default.yaml
python -m numsense prefetch -c configs/photos.yaml
python -m numsense prefetch -c configs/models.yaml   # weights of the model comparison (about 3 GB)
echo "setup done"
