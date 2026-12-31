#!/usr/bin/env bash
# Select one training interpreter. Replace inherited module paths for this process only.
set -euo pipefail
fail() { printf '%s\n' "$*" >&2; exit 2; }
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
if [[ "${1:-}" == --stage ]]; then
  shift
  if [[ -n "${WORK_DIR:-}" && "$WORK_DIR" != /* ]]; then export WORK_DIR="$PWD/$WORK_DIR"; fi
  cd "$root"
  execute=0
  for arg in "$@"; do
    if [[ "$arg" == --execute ]]; then execute=1; fi
  done
  if ((!execute)); then exec python3 -B -m train "$@"; fi
  set -- -B -m train "$@"
fi
export WORK_DIR="${WORK_DIR:-$(dirname "$root")/runup-work}"
export TURBORUA_ROOT="${TURBORUA_ROOT:-$WORK_DIR/repo}"
export RUNUP_TRAIN_PROFILE="${RUNUP_TRAIN_PROFILE:-training}"
verl="$TURBORUA_ROOT/3rdparty/verl/src"
case "$RUNUP_TRAIN_PROFILE" in
  training)
    env_dir="${RUNUP_TRAIN_ENV:-$WORK_DIR/envs/runup-train}"
    modules="$verl"
    ;;
  upstream)
    env_dir="$WORK_DIR/envs/verl"
    [[ -d "$WORK_DIR/envs/sft" ]] ||
      fail "Missing upstream SFT packages. Run bash examples/sft/install.sh in the TurboRUA checkout."
    modules="$WORK_DIR/envs/sft:$verl"
    ;;
  *) fail "RUNUP_TRAIN_PROFILE must be training or upstream." ;;
esac
[[ "$WORK_DIR" == /* && "$TURBORUA_ROOT" == /* && "$env_dir" == /* ]] ||
  fail "Set absolute paths for WORK_DIR, TURBORUA_ROOT and RUNUP_TRAIN_ENV."
[[ -x "$env_dir/bin/python" ]] ||
  fail "Missing $env_dir/bin/python. See scripts/README.md."
[[ -f "$verl/verl/utils/tokenizer.py" || -f "$verl/verl/utils/tokenizer/__init__.py" ]] ||
  fail "Missing patched verl. Set TURBORUA_ROOT to the pinned TurboRUA checkout."
python3 -I -B "$root/scripts/verify_upstream.py" "$TURBORUA_ROOT"
cd "$root"
unset PYTHONHOME CONDA_PREFIX PYTHON_EXEC
export VIRTUAL_ENV="$env_dir" PATH="$env_dir/bin:$PATH" PYTHONNOUSERSITE=1 PYTHONPATH="$modules"
exec "$env_dir/bin/python" "$@"
