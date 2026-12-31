#!/usr/bin/env bash
# Select and pack three streams after the robot and visual replay passes.
set -euo pipefail
case "$*" in
  --reference) exec bash "$(dirname "$0")/../train/run_pipeline.sh" metadata --execute ;;
  "--reference --install") exec bash "$(dirname "$0")/../train/run_pipeline.sh" import --execute ;;
  --new|"") ;;
  -h|--help) echo "Usage: bash data_process/prepare.sh --reference [--install] | --new"; exit 0 ;;
  *) echo "Choose --reference [--install] or --new" >&2; exit 2 ;;
esac
echo "Preparing a new corpus from local replays. Use --reference for the published curriculum." >&2
: "${WORK_DIR:?Set WORK_DIR to the absolute data workspace}"
[[ "$WORK_DIR" == /* ]] || { echo "Use an absolute WORK_DIR" >&2; exit 2; }
cd "$(dirname "$0")/.."
out="$WORK_DIR/selected"
tokenizer="${BASE_MODEL:-$WORK_DIR/models/Qwen3.5-4B}/tokenizer.json"
for path in "$tokenizer" "$WORK_DIR/visual/replays.jsonl" "$WORK_DIR/robot/replays.jsonl"; do
  test -s "$path" || { echo "Missing input $path" >&2; exit 1; }
done
mkdir "$out"
python3 -B -m data_process.language --steps 32 --seed 42 --output "$out/language.jsonl"
python3 -B -m data_process.visual --input "$WORK_DIR/visual/replays.jsonl" --output "$out/visual.jsonl"
python3 -B -m data_process.sft --input "$WORK_DIR/robot/replays.jsonl" --output "$out/sft.jsonl"
python3 -B -m data_process.prepare --language "$out/language.jsonl" \
  --visual "$out/visual.jsonl" --sft "$out/sft.jsonl" \
  --images "$WORK_DIR/visual/images" "$WORK_DIR/robot/images" \
  --tokenizer "$tokenizer" --answers-per-step 64 --seed 42 --require-disjoint
python3 -B -m train.audit --inputs
