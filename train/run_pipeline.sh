#!/usr/bin/env bash
# Compose the reference launchers. Never download, install or resume implicitly.
set -euo pipefail
usage() {
  cat <<'HELP'
Usage: bash train/run_pipeline.sh STAGE [--dry-run|--execute]

  metadata  Verify the downloaded metadata, masks and curriculum on CPU.
  import    Install the full frozen dataset and audit the resulting workspace.
  features  Build the shared vision feature cache.
  language  Run the 32-update language stage.
  visual    Start from language and run 64 visual updates.
  sft       Train the main policy for 2,560 SFT updates.
  eval      Run the public policy on LIBERO, or set MODEL to a local checkpoint.
  train     Run import, features, language, visual and sft in a fresh workspace.
  all       Run train, then evaluate the resulting checkpoint.

The default is --dry-run. Only --execute launches jobs. Use dataset/download.sh
first and install the required environments. WORK_DIR, DATASET, BASE_MODEL,
VISUAL, MODEL and RUN take absolute paths. Evaluation always uses all 2,000 starts.
Use the individual stage launchers for custom training or resumption.
HELP
}
case "${1:-}" in
  -h|--help) usage; exit 0 ;;
  metadata|import|features|language|visual|sft|eval|train|all) stage=$1 ;;
  *) usage >&2; exit 2 ;;
esac
mode=--dry-run
if [[ $# -eq 2 ]]; then mode="$2"; fi
[[ $# -le 2 && ($mode == --execute || $mode == --dry-run) ]] || { usage >&2; exit 2; }
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
export WORK_DIR="${WORK_DIR:-$(dirname "$root")/runup-work}"
export BASE_MODEL="${BASE_MODEL:-$WORK_DIR/models/Qwen3.5-4B}"
data="${DATASET:-$WORK_DIR/RunUp-4B-Data}"
model="${MODEL:-${VISUAL:-$WORK_DIR/models/RunUp-4B}}"
run_dir="${RUN:-$WORK_DIR/eval/RunUp-4B}"
if [[ $stage == all ]]; then
  model="$WORK_DIR/runs/sft/visual_sft/ckpt/checkpoint-2560"
  run_dir="${RUN:-$WORK_DIR/eval/visual_sft-2560}"
fi
# Isolate the official run from shell settings used for custom evaluations.
unset EPISODES EVAL_STEP
cd "$root"
fail() { echo "$*" >&2; exit 2; }
for path in "$WORK_DIR" "$BASE_MODEL" "$data" "$model" "$run_dir"; do
  [[ "$path" == /* ]] || fail "Use absolute paths for WORK_DIR, DATASET, BASE_MODEL, VISUAL, MODEL and RUN."
done
if [[ $mode == --execute ]]; then
  python3 -B - "$WORK_DIR" "$run_dir" <<'PY'
from pathlib import Path
import sys

if any(Path(p).resolve().is_relative_to(Path.cwd()) for p in sys.argv[1:]):
    raise SystemExit("Use WORK_DIR and RUN outside the source checkout.")
PY
  if [[ $stage == all || $stage == eval ]]; then
    [[ ! -e "$run_dir" && ! -L "$run_dir" ]] || fail "Choose a new RUN or resume with eval/eval_libero.sh."
  fi
  if [[ $stage == all || $stage == train ]]; then
    for result in midtrain/language midtrain/visual sft/visual_sft; do
      [[ ! -e "$WORK_DIR/runs/$result" ]] || fail "Use a fresh workspace or resume with the individual launchers."
    done
  fi
fi
# Print CPU commands in preview mode. GPU launchers have their own CPU-only plans.
cpu() {
  printf ' %q' "$@"; printf '\n'
  if [[ $mode == --execute ]]; then "$@"; fi
}
check_course() {
  cpu python3 -B -m data_process.reference --dataset "$data"
  cpu python3 -B -m data_process.teacher --dataset "$data"
}
install_inputs() {
  cpu python3 -B -m train.verify --base "$BASE_MODEL"
  check_course
  cpu python3 -B -m dataset.frozen --dataset "$data" --tokenizer "$BASE_MODEL/tokenizer.json" \
    --work-dir "$WORK_DIR" --workers "${WORKERS:-6}"
  cpu python3 -B -m train.audit --inputs
}
train() {
  install_inputs
  # The tensor probe reads imported token arrays, never raw HF downloads.
  cpu bash scripts/train_python.sh -B -m train.tensor_audit
  bash train/prepare_features.sh "$mode"
  bash train/run_language.sh "$mode"
  bash train/run_visual.sh "$mode"
  bash train/run_sft.sh "$mode"
}
evaluate() {
  local flag=--dry-run
  if [[ $mode == --execute ]]; then flag=--run; fi
  printf 'MODEL=%q RUN=%q\n' "$model" "$run_dir"
  if [[ $flag == --dry-run && ( $stage == all || ( -z "${MODEL:-}${VISUAL:-}" && ! -e "$model" ) ) ]]; then
    # A future training output (or a snapshot not yet downloaded) has no files to inspect.
    MODEL="" RUN="$run_dir" bash eval/eval_libero.sh "$flag"
  else
    MODEL="$model" RUN="$run_dir" bash eval/eval_libero.sh "$flag"
  fi
}
case "$stage" in
  metadata)
    cpu python3 -B -m dataset.verify --dataset "$data" --metadata-only
    cpu python3 -B -m dataset.frozen --dataset "$data" --tokenizer "$BASE_MODEL/tokenizer.json" --metadata-only
    check_course
    cpu python3 -B -m train.compare --reference-only ;;
  import) install_inputs ;;
  features) bash train/prepare_features.sh "$mode" ;;
  language) bash train/run_language.sh "$mode" ;;
  visual) bash train/run_visual.sh "$mode" ;;
  sft) bash train/run_sft.sh "$mode" ;;
  eval) evaluate ;;
  train) train ;;
  all) train; evaluate ;;
esac
