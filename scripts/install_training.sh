#!/usr/bin/env bash
# Keep package installation inside a dedicated venv.
set -euo pipefail
cd "$(dirname "$0")/.."
fail() { printf '%s\n' "$*" >&2; exit 2; }
export WORK_DIR="${WORK_DIR:-$(dirname "$PWD")/runup-work}"
export TURBORUA_ROOT="${TURBORUA_ROOT:-$WORK_DIR/repo}"
export RUNUP_TRAIN_ENV="${RUNUP_TRAIN_ENV:-$WORK_DIR/envs/runup-train}"
target="${1:-}"
case "$target" in
  training|training-check) profile=training; env_dir=$RUNUP_TRAIN_ENV ;;
  upstream-check) profile=upstream; env_dir="$WORK_DIR/envs/verl" ;;
  *) fail "Expected training, training-check or upstream-check" ;;
esac
shift
export RUNUP_TRAIN_PROFILE=$profile
[[ "$WORK_DIR" == /* && "$TURBORUA_ROOT" == /* && "$env_dir" == /* ]] ||
  fail "Set absolute paths for WORK_DIR, TURBORUA_ROOT and RUNUP_TRAIN_ENV."
py="$env_dir/bin/python"
lock=train/configs/training-cu130.lock
dry=0
gpu=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) dry=1 ;;
    --gpu-smoke) gpu=1 ;;
    *) fail "Unexpected argument $arg. Options are --dry-run and --gpu-smoke." ;;
  esac
done

# GPU use requires explicit consent and a single visible device. Keep builds CPU-only.
visible="${CUDA_VISIBLE_DEVICES:-}"
export CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONHOME PYTHONPATH PYTHONOPTIMIZE VIRTUAL_ENV CONDA_PREFIX UV_PROJECT_ENVIRONMENT
unset UV_TARGET UV_PREFIX UV_SYSTEM_PYTHON PIP_TARGET PIP_PREFIX
check=(bash scripts/train_python.sh -B -m train.verify --runtime "$profile" --strict --imports)
if ((gpu)); then
  check+=(--gpu-smoke)
  if ((!dry)) && [[ ! "$visible" =~ ^[0-9]+$ ]]; then
    fail "Set CUDA_VISIBLE_DEVICES to one GPU index for --gpu-smoke."
  fi
fi
if ((dry)); then
  printf 'Profile %s\nPython %s\n' "$profile" "$py"
  if [[ "$target" == training ]]; then
    printf 'Create CPython 3.12.15 venv with CUDA 13.0 pins from %s\n' "$lock"
    if [[ -n "${RUNUP_KERNEL_WHEELS:-}" ]]; then
      printf 'Use prebuilt FlashAttention and causal-conv1d from %s\n' "$RUNUP_KERNEL_WHEELS"
    fi
  fi
  if [[ $profile == training ]]; then printf 'uv pip check --python %q\n' "$py"; fi
  printf 'RUNUP_TRAIN_PROFILE=%s ' "$profile"
  printf '%q ' "${check[@]}"
  printf '\n'
  exit 0
fi
if [[ $profile == training ]]; then
  if ! command -v uv >/dev/null; then export PATH="$WORK_DIR/bin:$PATH"; fi
  command -v uv >/dev/null || fail "Install uv first."
fi
utils="$TURBORUA_ROOT/3rdparty/verl/src/verl/utils"
[[ -f "$utils/tokenizer/__init__.py" || -f "$utils/tokenizer.py" ]] ||
  fail "Set TURBORUA_ROOT to the complete pinned TurboRUA checkout with patched verl."
python3 -I -B scripts/verify_upstream.py "$TURBORUA_ROOT"
if [[ "$target" == training ]]; then
  [[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] ||
    fail "The training lock targets Linux x86_64."
  if [[ -n "${CUDA_HOME:-}" ]]; then
    export PATH="$CUDA_HOME/bin:$PATH"
  fi
  command -v nvcc >/dev/null && nvcc --version | grep -Eq 'release 13\.0([, ]|$)' ||
    fail "Install the CUDA 13.0 toolkit and point CUDA_HOME at it."
  [[ ! -e "$env_dir" && ! -L "$env_dir" ]] ||
    fail "Refusing to overwrite $env_dir. Use training-check or select a new RUNUP_TRAIN_ENV."
  if [[ -n "${RUNUP_KERNEL_WHEELS:-}" ]]; then
    [[ "$RUNUP_KERNEL_WHEELS" == /* && -d "$RUNUP_KERNEL_WHEELS" ]] ||
      fail "RUNUP_KERNEL_WHEELS must be an absolute path to a local wheel directory."
  fi
  uv venv --python 3.12.15 "$env_dir"
  export PATH="$env_dir/bin:$PATH" VIRTUAL_ENV="$env_dir"
  common=()
  pytorch=()
  extensions=()
  while IFS= read -r pin; do
    case "$pin" in
      ''|'#'*) continue ;;
      torch==*|torchvision==*) pytorch+=("$pin") ;;
      flash-attn==*|causal-conv1d==*) extensions+=("$pin") ;;
      deepspeed==*) deepspeed="$pin" ;;
      *) common+=("$pin") ;;
    esac
  done < "$lock"
  # Install the complete locked closure first. Native builds import the exact torch ABI.
  install=(uv pip install --python "$py" --no-deps)
  "${install[@]}" "${common[@]}"
  "${install[@]}" --only-binary :all: --default-index https://download.pytorch.org/whl/cu130 "${pytorch[@]}"
  export MAX_JOBS="${MAX_JOBS:-4}" NVCC_THREADS="${NVCC_THREADS:-2}" TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0}"
  export FLASH_ATTN_CUDA_ARCHS="${FLASH_ATTN_CUDA_ARCHS:-80}" DS_BUILD_OPS=0
  if [[ -n "${RUNUP_KERNEL_WHEELS:-}" ]]; then
    "${install[@]}" --no-index --only-binary :all: --find-links "$RUNUP_KERNEL_WHEELS" "${extensions[@]}"
    "${install[@]}" --no-build-isolation "$deepspeed"
  else
    export FLASH_ATTENTION_FORCE_BUILD=TRUE CAUSAL_CONV1D_FORCE_BUILD=TRUE
    "${install[@]}" --no-build-isolation --no-binary :all: --require-hashes -r train/configs/native-sources.txt
  fi
fi
[[ -x "$py" ]] || fail "Missing training interpreter $py"
# uv inspects the physical venv only. Upstream SFT overrides several inference packages
# via --target. Check those versions and imports under the actual overlay below.
if [[ $profile == training ]]; then uv pip check --python "$py"; fi
if ((gpu)); then export CUDA_VISIBLE_DEVICES="$visible"; fi
export HF_HUB_OFFLINE=1
exec "${check[@]}"
