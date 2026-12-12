# Sourced by every PACE script. Run from the repository root.
# Caches stay inside the repo, so clone it into scratch (home is small).
export HF_HOME="$PWD/.cache/huggingface"
export TORCH_HOME="$PWD/.cache/torch"
export PYTHONUNBUFFERED=1
module load "${PACE_PYTHON_MODULE:-anaconda3}"
if [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi
