#!/usr/bin/env bash
# Offline checks. Pass a local Qwen3.5 tokenizer.json to include the data pipeline.
set -euo pipefail
if [[ $# -gt 2 || ( $# -eq 2 && "$2" != "--tensors" ) ]]; then
  echo 'Usage: bash scripts/check.sh [path/to/tokenizer.json [--tensors]]' >&2
  exit 2
fi
tokenizer=""
if [[ $# -ge 1 ]]; then
  tokenizer="$(python3 -c 'import pathlib,sys;print(pathlib.Path(sys.argv[1]).resolve(strict=True))' "$1")"
fi
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
unset PYTHONOPTIMIZE RUNUP_INIT_MODEL RUNUP_TRAIN_ENV RUNUP_TRAIN_PROFILE RUNUP_KERNEL_WHEELS
unset MODEL RUN EPISODES BASE_MODEL EVAL_STEP TURBORUA_ROOT
tmp="$(mktemp -d)"
trap 'rm -rf -- "$tmp"' EXIT
export WORK_DIR="$tmp/work"
python3 -B -m unittest discover -s tests
bash scripts/install.sh training --dry-run
bash scripts/install.sh upstream-check --dry-run
python3 -B -m train.audit
python3 -B -m data_process.evaluation_exclusions --dry-run --output "$tmp/heldout.txt"
for stage in run_language prepare_features run_visual; do
  bash "train/$stage.sh" --dry-run >/dev/null
done
bash train/run_sft.sh --dry-run >/dev/null
bash eval/eval_libero.sh --dry-run
bash eval/eval_libero.sh --dry-run --cases 0,501 >/dev/null
bash eval/eval_libero.sh --dry-run --panel 400
if [[ -n "$tokenizer" ]]; then
  PYTHONPATH="$PWD" python3 -B tests/fixtures/visual_fixture.py "$tmp/example"
  python3 -B -m data_process.language --output "$tmp/language.jsonl"
  for stage in visual sft; do
    python3 -B -m "data_process.$stage" --input "$tmp/example/replays.jsonl" --output "$tmp/$stage.jsonl"
  done
  python3 -B -m data_process.prepare --tokenizer "$tokenizer" \
    --language "$tmp/language.jsonl" --visual "$tmp/visual.jsonl" --sft "$tmp/sft.jsonl" \
    --images "$tmp/example/images"
  python3 -B -m train.audit --inputs
  if [[ $# -eq 2 ]]; then
    python3 -B -m train.tensor_audit
  fi
  bash train/run_sft.sh --dry-run >/dev/null
fi
test ! -e "$WORK_DIR/runs"
echo "CPU checks passed. No GPU workers started."
