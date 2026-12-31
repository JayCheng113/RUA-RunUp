#!/usr/bin/env bash
# With MODEL set, the CPU preview also inspects the local checkpoint.
set -euo pipefail
umask 077
ROOT=$(cd "$(dirname "$0")/.." && pwd -P)
# Resolve paths against the caller's directory before changing to the upstream tree.
absolute_path() {
    python3 -B -c 'import pathlib,sys;print(pathlib.Path(sys.argv[1]).expanduser().resolve())' "$1"
}
# Only an explicit panel flag can change the benchmark sample.
unset EPISODES
usage() {
    echo "Usage: bash eval/eval_libero.sh [--dry-run|--run] [--panel 2000|400 | --cases 0,501|libero_goal:0:0]" >&2
    exit 2
}
mode=""
choice=""
value=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --run|--dry-run)
            [[ -z "$mode" ]] || usage
            mode="$1"
            shift ;;
        --panel|--cases)
            [[ -z "$choice" && $# -ge 2 ]] || usage
            choice="$1"
            value="$2"
            [[ -n "$value" && "$value" != --* ]] || usage
            if [[ "$choice" == --panel && "$value" != 2000 && "$value" != 400 ]]; then usage; fi
            shift 2 ;;
        *) usage ;;
    esac
done
mode="${mode:---dry-run}"
selection_args=("$mode")
if [[ -n "$choice" ]]; then selection_args+=("$choice" "$value"); fi
if [[ "$mode" == --dry-run ]]; then
    if [[ -n "${MODEL:-}" ]]; then
        MODEL=$(absolute_path "$MODEL")
        export MODEL
    fi
    cd "$ROOT"
    exec python3 -B -m eval.launch "${selection_args[@]}"
fi
: "${WORK_DIR:?Set WORK_DIR to the external workspace}"
: "${MODEL:?Set MODEL to an exported Qwen3.5-4B policy}"
: "${RUN:?Set RUN to a new or matching output directory}"
WORK_DIR=$(absolute_path "$WORK_DIR")
MODEL=$(absolute_path "$MODEL")
RUN=$(absolute_path "$RUN")
TURBORUA_ROOT=$(absolute_path "${TURBORUA_ROOT:-$WORK_DIR/repo}")
VERL_ENV=$(absolute_path "${VERL_ENV:-$WORK_DIR/envs/verl}")
LIBERO_PYTHON=$(python3 -B -c 'import os,sys;print(os.path.abspath(os.path.expanduser(sys.argv[1])))' "${LIBERO_PYTHON:-$WORK_DIR/envs/libero/bin/python}")
LIBERO_CONFIG_PATH=$(absolute_path "${LIBERO_CONFIG_PATH:-$WORK_DIR/envs/libero/etc/libero}")
LIBERO_MESA_DIR=$(absolute_path "${LIBERO_MESA_DIR:-$WORK_DIR/envs/mesa}")
export WORK_DIR MODEL RUN TURBORUA_ROOT VERL_ENV LIBERO_PYTHON LIBERO_CONFIG_PATH LIBERO_MESA_DIR
for file in "$MODEL/config.json" "$VERL_ENV/bin/python" "$LIBERO_PYTHON" \
    "$TURBORUA_ROOT/scripts/gpu_process_variables.sh" \
    "$TURBORUA_ROOT/turborua/envs/libero/environment_prompt.md" \
    "$TURBORUA_ROOT/turborua/envs/system_prompt.md"; do
    [[ -s "$file" ]] || { echo "Missing file: $file" >&2; exit 1; }
done
[[ -d "$LIBERO_MESA_DIR" && -d "$LIBERO_CONFIG_PATH" ]] || { echo "Missing simulator runtime" >&2; exit 1; }
python3 -I -B "$ROOT/scripts/verify_upstream.py" "$TURBORUA_ROOT"
if [[ -n "${CUDA_VISIBLE_DEVICES+x}" && "$CUDA_VISIBLE_DEVICES" != "0,1,2,3,4,5,6,7" ]]; then
    echo "The reference run needs an allocation with GPUs 0 through 7" >&2
    exit 1
fi
unset PYTHONOPTIMIZE PYTHONHOME RUA_FORMAT_POLICY TURBORUA_FAILED_TURN_PENALTY TURBORUA_EFFICIENCY
unset CONTEXT_KEEP_FIRST CONTEXT_KEEP_RECENT CONTEXT_COMPACT_EVICTED CONTEXT_COMPACT_KEEP_IMAGES
unset CONTEXT_TRIGGER_TOKENS CONTEXT_TRIGGER_TURNS CONTEXT_MAX_MILESTONES CONTEXT_TYPED_MILESTONES
for name in ${!TURBORUA_CONTEXT_@}; do unset "$name"; done
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false
export RAY_USAGE_STATS_ENABLED=0 VLLM_NO_USAGE_STATS=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export LOCAL_DIR="$WORK_DIR/cache/eval" TMPDIR="$WORK_DIR/tmp"
export XDG_CACHE_HOME="$WORK_DIR/cache" CUDA_DEVICE_ORDER=PCI_BUS_ID
mkdir -p "$TMPDIR" "$LOCAL_DIR"
export PYTHONPATH="$TURBORUA_ROOT/turborua/utils/sitecustomize:$ROOT:$TURBORUA_ROOT:$TURBORUA_ROOT/3rdparty/verl/src"
export TURBORUA_PROCESS_REWARD=0 TURBORUA_REPEAT_STOP=12 TURBORUA_SEED=64 TURBORUA_TURN_TOKENS=64000
export LIBERO_KEPT_SCENES=3 GPUS_PER_NODE=8 ROLLOUT_NNODES=1 TP=1 SESSIONS_PER_REPLICA=24
export GPU_MEMORY_UTILIZATION=0.85 MTP_TOKENS=0 N=1 SEED=64
export MAX_PROMPT=4096 MAX_RESPONSE=256000 EVAL_TURN_TOKENS=64000 REPEAT_STOP=12
export USER="${USER:-$(id -un)}"
cd "$TURBORUA_ROOT"
source "$TURBORUA_ROOT/scripts/gpu_process_variables.sh" "$VERL_ENV"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
exec "$VERL_ENV/bin/python" -Bu -m eval.launch "${selection_args[@]}"
