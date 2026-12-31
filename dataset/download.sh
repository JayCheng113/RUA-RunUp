#!/usr/bin/env bash
# Public files only. Pinned snapshots and local hashes are independent checks.
set -euo pipefail
usage() {
  cat <<'HELP'
Usage: bash dataset/download.sh {metadata|train|model} [--dry-run]

  metadata   Training metadata without image archives, plus the Qwen tokenizer.
  train      Training inputs including image archives and original Qwen3.5-4B.
  model      RunUp-4B only, for inference or evaluation.

Set WORK_DIR to an absolute path outside this repository. Override DATASET,
BASE_MODEL or VISUAL for individual snapshots. Use --dry-run to list commands
without downloading or writing. Requires the Hugging Face CLI (hf).
HELP
}
case "${1:-}" in
  -h|--help) usage; exit 0 ;;
  metadata|train|model) mode=$1 ;;
  *) usage >&2; exit 2 ;;
esac
[[ $# == 1 || ( $# == 2 && $2 == --dry-run ) ]] || { usage >&2; exit 2; }
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
work="${WORK_DIR:-$(dirname "$root")/runup-work}"
data="${DATASET:-$work/RunUp-4B-Data}"
base="${BASE_MODEL:-$work/models/Qwen3.5-4B}"
visual="${VISUAL:-$work/models/RunUp-4B}"
dry="${2:-}"
cd "$root"
run() {
  printf ' %q' "$@"; printf '\n'
  if [[ -z "$dry" ]]; then "$@"; fi
}
if [[ -z "$dry" ]]; then
  command -v hf >/dev/null || { echo "Install huggingface_hub to provide the hf CLI." >&2; exit 2; }
fi
# A stray local-dir value must not merge downloaded files into the checkout.
if [[ $mode == model ]]; then destinations=("$visual"); else destinations=("$data" "$base"); fi
python3 -B - "${destinations[@]}" <<'PY'
from pathlib import Path
import sys
from dataset.verify import check_destination

paths = [Path(arg) for arg in sys.argv[1:]]
if any(not p.is_absolute() or p.resolve().is_relative_to(Path.cwd()) for p in paths):
    raise SystemExit("Use absolute download paths outside the source checkout.")
for p in paths:
    if Path.cwd().is_relative_to(p.resolve()):
        raise SystemExit("Use a dedicated directory for each snapshot.")
if len(paths) == 2:
    data, base = [p.resolve() for p in paths]
    if data.is_relative_to(base) or base.is_relative_to(data):
        raise SystemExit("DATASET and BASE_MODEL must be separate directories.")
try:
    check_destination(paths[0], model=len(paths) == 1)
except (OSError, ValueError) as exc:
    raise SystemExit(str(exc)) from None
PY

if [[ $mode == model ]]; then
  run hf download zcheng256/RunUp-4B \
    --revision 1e2137a9a282f387e218f49688911bca7851bf93 --local-dir "$visual"
  run python3 -B -m dataset.verify --visual-model "$visual" --downloaded
  exit 0
fi
revision=$(python3 -B -c 'import json; print(json.load(open("train/configs/base_model.json"))["revision"])')
dataset=(hf download zcheng256/RunUp-4B-Data --repo-type dataset
         --revision 63172b43de69d3bc6ac8c626119ad73dcd406ccc --local-dir "$data")
files=$(python3 -B - "$mode" <<'PYTHON'
import sys
from dataset.verify import TRAINING

for name in TRAINING:
    if sys.argv[1] == "train" or not name.endswith(".tar"):
        print(name)
PYTHON
)
dataset+=(--include SHA256SUMS)
while IFS= read -r name; do
  dataset+=(--include "$name")
done <<< "$files"
run "${dataset[@]}"
if [[ $mode == metadata ]]; then
  run hf download Qwen/Qwen3.5-4B tokenizer.json --revision "$revision" --local-dir "$base"
  run python3 -B -m dataset.verify --dataset "$data" --downloaded --metadata-only
  run python3 -B -m train.verify --tokenizer "$base/tokenizer.json"
else
  run hf download Qwen/Qwen3.5-4B --revision "$revision" --local-dir "$base"
  run python3 -B -m dataset.verify --dataset "$data" --downloaded
  run python3 -B -m train.verify --base "$base"
fi
