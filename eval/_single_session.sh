#!/usr/bin/env bash
# Shared CPU preparation, one visible GPU for inference, CPU-only rendering.
set -euo pipefail
umask 077
kind=$1
shift
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$root"
export WORK_DIR="${WORK_DIR:-$(dirname "$root")/runup-work}"
export RUNUP_MODEL_EXPLICIT="${MODEL:+1}"
export MODEL="${MODEL:-$WORK_DIR/models/RunUp-4B}"
export RUN="${RUN:-$WORK_DIR/latency/${kind/latency/run}}"
export EVAL_ARCHIVE="${EVAL_ARCHIVE:-$WORK_DIR/latency/archive}"
export LATENCY_INPUTS="${LATENCY_INPUTS:-$WORK_DIR/latency/inputs}"
export TURBORUA_ROOT="${TURBORUA_ROOT:-$WORK_DIR/repo}"
export VERL_ENV="${VERL_ENV:-$WORK_DIR/envs/verl}"
export LIBERO_PYTHON="${LIBERO_PYTHON:-$WORK_DIR/envs/libero/bin/python}"
export LIBERO_MESA_DIR="${LIBERO_MESA_DIR:-$WORK_DIR/envs/mesa}"
export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-$WORK_DIR/envs/libero/etc/libero}"
export EPISODES="$root/eval/configs/libero_all.json"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE PYTHONHOME PYTHONPATH EVAL_STEP
fail() { echo "$*" >&2; exit 2; }
[[ $# -le 1 ]] || fail "Supply a single mode flag."
mode=${1:---dry-run}
case "$kind:$mode" in
  latency:--prepare|drawer:--render|drawer:--run|latency:--run) ;;
  latency:*|drawer:*) exec python3 -B -m eval.latency "$kind" "$mode" ;;
  *) fail "Use run_demo.sh or benchmark_latency.sh." ;;
esac
for p in "$WORK_DIR" "$RUN" "$MODEL" "$TURBORUA_ROOT" "$LIBERO_PYTHON" "$VERL_ENV" "$LATENCY_INPUTS"; do
    [[ $p == /* ]] || fail "Use absolute paths for all runtime inputs and outputs"
done
[[ -x $LIBERO_PYTHON && -d $LIBERO_CONFIG_PATH && -d $LIBERO_MESA_DIR ]] || fail "Install the LIBERO simulator first."
python3 -I -B "$root/scripts/verify_upstream.py" "$TURBORUA_ROOT"
if [[ $kind == drawer ]]; then
    command -v ffmpeg >/dev/null || fail "Install FFmpeg with libx264."
    encoders=$(ffmpeg -hide_banner -encoders 2>/dev/null)
    [[ $encoders == *" libx264 "* ]] || fail "FFmpeg needs the libx264 encoder."
fi
export USER="${USER:-$(id -un)}" TURBORUA_SEED=64
unset RUA_FORMAT_POLICY TURBORUA_FAILED_TURN_PENALTY TURBORUA_EFFICIENCY
unset CONTEXT_KEEP_FIRST CONTEXT_KEEP_RECENT CONTEXT_COMPACT_EVICTED CONTEXT_COMPACT_KEEP_IMAGES
unset CONTEXT_TRIGGER_TOKENS CONTEXT_TRIGGER_TURNS CONTEXT_MAX_MILESTONES CONTEXT_TYPED_MILESTONES
for name in ${!TURBORUA_CONTEXT_@}; do unset "$name"; done
media() (
    export PYTHONPATH="$root:$TURBORUA_ROOT" CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    export LD_LIBRARY_PATH="$LIBERO_MESA_DIR/lib:${LD_LIBRARY_PATH:-}"
    export __EGL_VENDOR_LIBRARY_FILENAMES="$LIBERO_MESA_DIR/share/glvnd/egl_vendor.d/50_mesa.json"
    export LIBGL_DRIVERS_PATH="$LIBERO_MESA_DIR/lib/dri" GALLIUM_DRIVER=llvmpipe LP_NUM_THREADS=1
    export LIBGL_ALWAYS_SOFTWARE=1 MUJOCO_GL=egl EGL_PLATFORM=device PYOPENGL_PLATFORM=egl
    exec "$LIBERO_PYTHON" -Bu -m eval.latency "$kind" "$1"
)
if [[ $mode != --run ]]; then media "$mode"; exit 0; fi
[[ -x $VERL_ENV/bin/python && -s $MODEL/config.json ]] || fail "Install the upstream runtime and download the public model."
[[ ! -e $RUN && ! -L $RUN ]] || fail "Choose a new RUN output directory."
if [[ $kind == latency && ! -f $LATENCY_INPUTS/manifest.json ]]; then
    fail "Prepare the published reference inputs with --prepare first."
fi
(
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"
    [[ -n $CUDA_VISIBLE_DEVICES && $CUDA_VISIBLE_DEVICES != *,* ]] || fail "Select exactly one CUDA device."
    export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
    export TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled RAY_USAGE_STATS_ENABLED=0 VLLM_NO_USAGE_STATS=1
    export VLLM_WORKER_MULTIPROC_METHOD=spawn LOCAL_DIR="$WORK_DIR/cache/eval" TMPDIR="$WORK_DIR/tmp"
    export XDG_CACHE_HOME="$WORK_DIR/cache"
    mkdir -p "$TMPDIR" "$LOCAL_DIR"
    export PYTHONPATH="$TURBORUA_ROOT/turborua/utils/sitecustomize:$root:$TURBORUA_ROOT:$TURBORUA_ROOT/3rdparty/verl/src"
    export TURBORUA_PROCESS_REWARD=0 TURBORUA_REPEAT_STOP=12 TURBORUA_TURN_TOKENS=64000
    export LIBERO_KEPT_SCENES=3 GPUS_PER_NODE=8 ROLLOUT_NNODES=1 TP=1 SESSIONS_PER_REPLICA=1
    export GPU_MEMORY_UTILIZATION=0.85 MTP_TOKENS=0 N=1 SEED=64
    export MAX_PROMPT=4096 MAX_RESPONSE=256000 EVAL_TURN_TOKENS=64000 REPEAT_STOP=12
    cd "$TURBORUA_ROOT"
    source "$TURBORUA_ROOT/scripts/gpu_process_variables.sh" "$VERL_ENV"
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 VLLM_USE_V2_MODEL_RUNNER=0
    exec "$VERL_ENV/bin/python" -Bu -m eval.latency "$kind" --run
)
if [[ $kind == drawer ]]; then media --render; fi
