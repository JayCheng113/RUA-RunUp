# RunUp-4B-Data

Use this route to reproduce the released document order, supervision masks, image indices, optimizer batches and learning rates. It starts from the selected training data and skips demonstration matching, replay, sampling and batch search. For new data, use the [demonstration pipeline](../data_process/README.md).

The importer reads [RunUp-4B-Data](https://huggingface.co/datasets/zcheng256/RunUp-4B-Data) and the [Qwen3.5-4B tokenizer](https://huggingface.co/Qwen/Qwen3.5-4B). Run from the repository root in the [CPU environment](../scripts/README.md#cpu-environment). The [download helper](download.sh) pins both revisions and verifies their contents. For an offline installation, set the paths below to existing snapshots and skip the download commands. The importer checks the tokenizer and chat template file digests before encoding.

## Check the metadata without downloading image archives

The CPU check regenerates the language file and [rebuilds the published batches](../data_process/README.md#reproduce-the-published-course). It verifies recorded teacher actions, source membership, supervision masks, example order and label counts.

For an offline check, keep `SHA256SUMS`, `manifest.json`, the `language/`, `visual/`, `sft/` and `plans/` directories, plus `images/images.json` and `images/image-index.csv.gz`. Keep the 27 archive entries in `SHA256SUMS` even when the archives are absent.

The download helper selects the 15 metadata files listed in [training_manifest.json](training_manifest.json) and the checksum file. Full import adds the 27 image archives. These commands need only training inputs. The importer checks each required digest against both the downloaded checksum file and the repository lock. The helper verifies the pinned file index and the current training manifest. Use a fresh directory when switching snapshots. The Hub leaves unrelated local files in place. The helper stops if it finds a separate results directory or a mismatched data card and leaves your files intact.

Offline imports also accept the original manifest by its exact SHA-256 digest. Both manifests specify identical training streams. Every other training file has one accepted digest.

```bash
export WORK_DIR="${WORK_DIR:-$PWD/../runup-work}"
export DATASET="${DATASET:-$WORK_DIR/RunUp-4B-Data}"
export BASE_MODEL="${BASE_MODEL:-$WORK_DIR/models/Qwen3.5-4B}"
bash dataset/download.sh metadata
bash train/run_pipeline.sh metadata --execute
```

Skip the download for an existing snapshot. The metadata check verifies the metadata files, independently encodes every dialogue and recomputes the token, label, image-index and supervision-span digests. It checks that all image references are present in the inventory and the two stages have disjoint RGB names. It does not open any archive or validate pixels. The JSON result reports `pixels_verified` as zero.

| Stage | Documents | Answers | Updates | Input tokens | Supervised tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Language | 224 | 2,048 | 32 | 409,280 | 129,191 |
| Visual | 2,146 | 4,096 | 64 | 4,654,142 | 183,678 |
| Robot SFT, one epoch | 4,498 | 65,536 | 1,024 | 51,015,253 | 4,094,334 |

## Install the complete training inputs

Keep the variables above. The `train` download adds all 27 tar shards and the Qwen base weights. Skip it if the complete snapshots are already present. Provide space for a second copy of the PNG payloads, the token cache and the feature cache built later. Keep the checkout and snapshots outside the five import destinations below. The importer refuses to replace any of those directories.

```bash
bash dataset/download.sh train
WORKERS=6 bash data_process/prepare.sh --reference --install
```

The default six CPU processes each own a shard at a time. Use `--workers 1` for serial reads. Every shard is checked against `SHA256SUMS`. Each expected member must be a regular 512 × 512 PNG whose decoded, row-major RGB bytes match its content address. The importer rejects links, unexpected names, missing or repeated files and reordered shard entries. Workers write distinct hash-named files in staging. Successful installation verifies 7,852 visual frames and 102,662 SFT frames, or 110,514 distinct images.

The image catalog describes storage order within each archive. The training index in `images/images.json` specifies a separate ordering for model inputs. The importer preserves the latter exactly, independently of archive traversal and worker completion order.

## What the installer creates

| Destination under `$WORK_DIR` | Contents |
| --- | --- |
| `data/language` | Original English records, token labels and update counts |
| `data/export` | Original visual and SFT JSONL streams, lengths and verified images |
| `data/plans` | Original plans, unpadded lengths, half-open answer offsets and import report |
| `cache/tokens` | One NumPy archive per multimodal document, checksums, row metadata and ordered image references |
| `cache/vision` | Ordered frame identifiers for subsequent feature extraction |

The installer checks all 157 feedback pairs and reconstructs the turn masks of 3,577 primary SFT trajectories and 895 review units. It verifies all update boundaries, microbatch membership and order, answer counts, learning rates and microbatch token limits. Each stage digest is independent of NumPy archive compression. The verifier hashes each array as a little-endian 64-bit element count followed by its little-endian signed 32-bit values in row-major order. The language fields are `input_ids` and `labels`. Multimodal records add `images` and `spans` in that order.

After installation, continue with [training](../train/README.md), starting at feature extraction or language training. The input audit and import receipt cover CPU preparation. Vision features, checkpoints and evaluation results are separate artifacts.

## Training record

### Measured training updates

[training.csv](records/training.csv) contains every optimizer update of the published RunUp-4B policy. The 2,656 rows come from the original step logs. The export retains full-precision numeric values and omits absolute timestamps, machine identifiers and filesystem paths. Steps restart at 1 within each stage. The SFT record joins consecutive runs covering 1–256, 257–640, 641–2,048 and 2,049–2,560.

| Stage | Updates | Answers | Input tokens | Supervised tokens | Mean loss | Seconds | A100 GPU-hours |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Language | 32 | 2,048 | 409,280 | 129,191 | 0.014288 | 245.243 | 0.5450 |
| Visual | 64 | 4,096 | 4,654,142 | 183,678 | 0.198542 | 218.599 | 0.4858 |
| Robot SFT | 2,560 | 163,840 | 126,744,763 | 10,235,254 | 0.141355 | 4,348.542 | 9.6634 |
| Total | 2,656 | 169,984 | 131,808,185 | 10,548,123 | — | 4,812.384 | 10.6942 |

Each `seconds` entry measures elapsed wall time from the preceding timer boundary, or the start of that segment's timer for the first entry. The sum includes initialization or checkpoint overhead inside those intervals, including a 161.57-second first language update. Pauses between segments, environment setup, data generation, feature extraction, evaluation and time after the last recorded update are outside this measure. Multiply the sum by eight devices and divide by 3,600 for A100 GPU-hours. New runs also perform integrity checks. Hardware, cold starts and storage bandwidth affect elapsed time.

- `input_tokens` and `supervised_tokens` are counts per update. `answers` is the number of selected assistant targets in that update. The language logger stores a cumulative count, converted here to per-update values.
- `lr` and `merger_lr` are rates used for that update. The first language update uses zero. The visual merger is frozen in language training.
- `reference_loss` is the logged training loss. Language averages supervised tokens. The multimodal stages give equal weight to each selected answer. The table reports the arithmetic mean of step losses for each stage.
- `grad_norm` is the trainer's gradient norm. `peak_allocated_gib` is the maximum allocated CUDA memory across ranks at the logged point, in GiB. `microbatches` counts the multimodal subdivisions of an optimizer update.
- `answer_ce` and `token_ce` use different reductions over the same selected targets. The remaining loss columns cover individual visual objectives or SFT sources. Blank fields indicate an unavailable measurement or an absent category. They carry no zero-loss assumption.

From the checkout root, verify the CSV digest, update order, counts and schedule without a model, dataset or GPU.

~~~bash
python3 -B -m train.compare --reference-only
~~~

After completing the frozen training course, compare local logs under `$WORK_DIR/runs` with the 2,656 recorded updates.

~~~bash
python3 -B -m train.compare --full
~~~

The comparison checks the token counts, number of answers, learning rates, finite losses and stage boundaries. It reports mean loss, mean absolute difference and correlation. These descriptive statistics do not establish closed-loop performance. See [Checking a reproduction](../train/README.md#checking-a-reproduction) for the fields used in this comparison.

### Visual source actions

[teacher.json](records/teacher.json) holds the 726 retained PEAR rollouts, including 7,889 issued commands. It preserves the 398 recorded reset vectors, reset seeds, measured seven-dimensional states, native step counts, source masks, branch links, the two-camera opening checksum and the command sequences executed at intervention turns. The 398 ordinary rollouts have 328 intervention branches. The branches include 129 shortened reaches, 85 skipped closes, 78 offsets and 36 drops. All commands use the order `x, y, z, roll, pitch, yaw, width`.

The original filtering process retained 506 eligible trajectories after 220 exclusions. The public visual course references 495 of them from 296 scene families. Its target index joins all 4,096 examples to a source turn. The 2,048 policy answers and 512 feedback answers are the issued actions at their target turns. Forward and inverse targets depend on observed transitions. The original supervision mask indicates which teacher commands contributed to action supervision, so a masked action can still produce an observation useful for a dynamics question.

~~~bash
python3 -B -m data_process.teacher
python3 -B -m data_process.teacher --dataset "$DATASET"
~~~

The second command checks the joins and compares all 2,560 action targets numerically. It recomputes 1,024 inverse answers from the changes in observed position and width. For the 512 forward questions it checks the results of the recorded counterfactual actions, including visibility, gripper gaps, object motion and grasp outcomes. These checks use the historical measurements without running physics again.

Each branch inherits `init` from its ordinary trajectory. The `excluded_by` list records held-out, reserved and near-evaluation starts. The exporter skips all 220 excluded episodes. The `selected` flag identifies which 495 eligible rollouts appear in the published target index. `observed_states` includes the starting state followed by the state after each action. Each `probes_by_document` entry refers to a separate physical test with its own command and measured result.

The public training snapshot retains the original text formatting, images and labels. See [teacher replay](../data_process/README.md#replay-the-retained-teacher-actions) to reconstruct the retained trajectories. The record covers retained demonstrations only. Raw teacher reasoning, rejected generation attempts and alternative actions outside the retained demonstrations are not included.
