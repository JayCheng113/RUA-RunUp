#!/usr/bin/env bash
# Keep data preparation and the CUDA training stack in separate environments.
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-data}" in
  training|training-check|upstream-check) exec bash scripts/install_training.sh "$@" ;;
esac
if (( $# > 1 )); then
  printf 'Unexpected arguments for %s. Only training targets accept --dry-run or --gpu-smoke.\n' "$1" >&2
  exit 2
fi
python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else "Activate Python 3.10 or newer.")'
case "${1:-data}" in
  data) extras=data ;;
  sources) extras=data,sources ;;
  dev) extras=data,sources,dev ;;
  reference)
    python3 -m pip install -c train/configs/cpu-constraints.txt -e ".[data]"
    exec python3 -B -m train.verify --runtime data --strict
    ;;
  *) echo "Usage: bash scripts/install.sh [data|sources|dev|reference] or [training|training-check|upstream-check] [--dry-run] [--gpu-smoke]" >&2; exit 2 ;;
esac
python3 -m pip install -e ".[$extras]"
python3 -B - <<'PYTHON'
from importlib.metadata import version
from train.recipe import load
from train.verify import RUNTIME_LOCK

expected = load(RUNTIME_LOCK)["profiles"]["data"]["tokenizers"]
actual = version("tokenizers")
if actual != expected:
    raise SystemExit(f"Expected tokenizers=={expected}, found {actual}")
PYTHON
