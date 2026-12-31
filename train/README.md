# Training RunUp-4B

| Stage | Input | Updates | Supervised answers | A100 GPU-hours |
|:---|:---|---:|---:|---:|
| Language mid-training | Qwen3.5-4B | 32 | 2,048 | 0.5450 |
| Visual mid-training | Language step 32 | 64 | 4,096 | 0.4858 |
| Robot SFT | Visual step 64 | 2,560 | 163,840 | 9.6634 |
| **Full policy** | | **2,656** | **169,984** | **10.6942** |

Language dialogues teach relative movements, gripper decisions and delayed waypoint recall. The visual course contains 2,048 policy actions, 1,024 inverse-dynamics targets, 512 forward-dynamics targets and 512 feedback decisions. The robot course starts with 2,369 TurboRUA and 1,208 SPAR trajectories. Another 895 review units revisit selected segments. Windowing yields 4,498 training documents per epoch.

The [pipeline launcher](run_pipeline.sh) prints a plan by default. Use `--execute` to run the requested stage. The full run uses the exact published batch order, so it needs no teacher inference or additional demonstrations.

## Reproduce the main policy

Use a fresh workspace with the [CPU, training and simulator environments](../scripts/). Reserve space for the 27.18 GB dataset, extracted images, base weights, about 216 GiB of cached vision features, checkpoints and optimizer states.

```bash
bash dataset/download.sh train
bash train/run_pipeline.sh all --dry-run
bash train/run_pipeline.sh all --execute
```

The `all` command imports the data, checks the prepared tensors and loss reduction, builds the feature cache, trains the three stages and evaluates the newly trained checkpoint on all 2,000 starts. For training alone, use `train` in place of `all`. The main export is `$WORK_DIR/runs/sft/visual_sft/ckpt/checkpoint-2560`.

## Run stages separately

Use the following ordered stages as an alternative to `all`. After [the import](../dataset/frozen.py), each command consumes the preceding artifacts. The vision encoder stays frozen. Its merger trains with the language model in both multimodal stages.

| Stage | Command | Implementation |
|:---|:---|:---|
| Verify and import the snapshot | `bash train/run_pipeline.sh import --execute` | [Data and masks](../dataset/README.md) |
| Check imported tensors and gradients | `bash scripts/train_python.sh -B -m train.tensor_audit` | [Loss probe](tensor_audit.py) |
| Cache visual features | `bash train/run_pipeline.sh features --execute` | [Feature extraction](prepare_features.sh) |
| Language mid-training, 32 updates | `bash train/run_pipeline.sh language --execute` | [Language launcher](run_language.sh) |
| Visual mid-training, 64 updates | `bash train/run_pipeline.sh visual --execute` | [Visual launcher](run_visual.sh) |
| Robot SFT, 2,560 updates | `bash train/run_pipeline.sh sft --execute` | [SFT launcher](run_sft.sh) |

Each update supervises 64 assistant answers across eight GPUs. The language stage averages loss over selected tokens. The multimodal stages first average the tokens within each answer, then weight all answers equally. One SFT epoch consists of 1,024 updates. The release uses two complete passes and the first half of a third.


The language stage runs as a single job. For a planned break in either multimodal stage, follow [Stop and continue](#stop-and-continue). After training, [compare the logs](#checking-a-reproduction) with the published record.

## Training cost

The [2,656 updates](../dataset/records/training.csv) took 1 h 20 min 12 s on eight A100 80 GB GPUs. Run `python3 -m train.compare --reference-only` to verify the [training record](../dataset/README.md#training-record).


We sum the recorded duration of each update and multiply by eight GPUs. The total excludes foundation model pretraining, teacher inference, simulation, data preparation, vision feature caching, evaluation and other experiments. The [cost chart](../.github/assets/pareto.svg) compares reported results across different evaluation protocols and hardware. See [the underlying data and conversion assumptions](../docs/figures/README.md).

## Inspect a configuration without a model

From the checkout root, run the following commands with Python and Bash. The default mode prints a plan. It does not allocate devices or write to the workspace.

~~~bash
export WORK_DIR="${WORK_DIR:-$PWD/../runup-work}"
python3 -B -m train.audit
bash train/run_language.sh --dry-run
bash train/prepare_features.sh --dry-run
bash train/run_visual.sh --dry-run
bash train/run_sft.sh --dry-run
python3 -B -m unittest discover -s tests -p 'test_training*.py'
~~~

For an empty workspace the preview uses [recipe.json](configs/recipe.json). After preparation it reports planned tokens, supervised tokens, answers, LR endpoints, checkpoints and paths. The [preprocessor contract](#preprocessor-contract) describes the files read by the trainer.

## Prepare inputs on CPU

Use a local Hugging Face export of `Qwen/Qwen3.5-4B` with the processor, tokenizer, config and safetensors weights in one directory. Set `BASE_MODEL` to this directory or use the default below. Tokenization needs only the tokenizer file. The trainer reads local inputs and runs offline.

For the reference experiment, [import the frozen course](../dataset/README.md) and continue at [Train on one node](#train-on-one-node). The commands below are only for building a new curriculum. Use a different workspace if a reference course is already installed.

[Select the dialogues](../data_process/README.md#selecting-training-examples) first. The image argument points to the directory of hash-named 512 × 512 PNGs. If the dialogue includes `images/abc.png`, the corresponding PNG is under the supplied image directory. The actual filenames use full SHA-256 digests of uncompressed RGB pixels.

~~~bash
export BASE_MODEL="${BASE_MODEL:-$WORK_DIR/models/Qwen3.5-4B}"
python3 -B -m data_process.prepare \
  --language data/language.jsonl \
  --visual data/visual.jsonl \
  --sft data/sft.jsonl \
  --images data/images \
  --tokenizer "$BASE_MODEL/tokenizer.json" \
  --answers-per-step 64 --seed 42
python3 -B -m train.audit --inputs
bash scripts/train_python.sh -B -m train.tensor_audit
~~~

The first audit checks all streams that were prepared. It verifies language masks and batch counts, document coverage, source digests, per-row checksums, supervised spans, image references and the eight-rank loss reduction. To run only the text checks, add `--language` in place of `--inputs`. Use `--plans` for the multimodal batch checks.

The optional tensor audit runs on CPU in the [training environment](../scripts/README.md#install-the-reference-training-environment) so it can import PyTorch and Transformers. It reads every multimodal token row, then uses three-class test logits to check the loss and derivative on the first and smallest updates in each plan. No model is loaded. The probe tests numerical normalization and mask boundaries independently of the model's predictions.

## Train on one node

Use eight visible CUDA GPUs with BF16 and NCCL support. The reference hardware is eight 80 GB A100s. Follow [installation](../scripts/README.md#install-the-reference-training-environment) first. The `training` profile is the default for language, feature extraction, visual mid-training and SFT. It loads the patched verl modules from `$TURBORUA_ROOT/3rdparty/verl/src`. Both multimodal stages reuse the same cache. The trainer checks the visible device count before modifying a run. The sharding and loss reduction require exactly eight ranks on one node.

Only `--execute` launches workers. Keep the same `WORK_DIR` and `BASE_MODEL` for all commands. The scripts run one stage at a time and take an exclusive lock in the workspace. This sequence trains the main policy from prepared data. If you already imported the frozen curriculum, skip the combined `train` and `all` commands in [run_pipeline.sh](run_pipeline.sh). Both start with a fresh import.

~~~bash
export RUNUP_TRAIN_PROFILE=training
bash scripts/install.sh training-check
python3 -B -m train.audit --inputs
bash scripts/train_python.sh -B -m train.tensor_audit
bash train/prepare_features.sh --execute
bash train/run_language.sh --execute
bash train/run_visual.sh --execute
bash train/run_sft.sh --execute
~~~

The [feature extractor](features.py) checks decoded RGB hashes and the 1 × 32 × 32 image grid. It caches 1,024 × 1,024 BF16 values per image before the trainable merger. Budget 2 MiB per distinct image plus storage for the token rows, checkpoints and optimizer state. Each rank batches 24 images. The first two batches on each nonempty rank must reproduce the vision model's pooled output through the merger.

Each `cache/vision/checkedN.json` binds the rank, image index, frozen encoder, number of images and SHA-256 of the BF16 bytes in `vN.bin`. The extractor checks the file when reusing a shard. The launcher reads all eight shards to verify the cache after extraction and before each visual or SFT invocation, including a resume. Allow for another read of about 216 GiB per verification of the reference cache. A missing content digest or a checksum mismatch stops the run. Archive the affected shard and its receipt outside the cache and run feature extraction again. Keep `index.json` intact. A new cache must match the original shard digests to continue an existing checkpoint.

New checkpoints live in `$WORK_DIR/runs/midtrain/{language,visual}` and `$WORK_DIR/runs/sft/visual_sft`. Each run has `steps.jsonl` and `ckpt/checkpoint-N`. Under the reference schedule, pass the `checkpoint-2560` directory of the SFT run to the [evaluation script](../eval/README.md). For custom data use the final step shown by the preview.

### A single stage

Supply only the stream you need to `data_process.prepare`. Language-only preparation needs neither images nor a feature cache. Both visual-only and SFT-only preparation need images. For either, run feature extraction once. When skipping the preceding stage, use `--init-model` to specify a compatible local checkpoint. This changes the initialization of the experiment.

For an alternate initialization, supply the checkpoint on the first invocation of the stage. Use a fresh workspace with prepared input data and cached features.

~~~bash
bash train/run_sft.sh --init-model "$CHECKPOINT" --dry-run
~~~

Before launching workers for a custom initialization, the trainer checks the tokenizer vocabulary, merge rules, added tokens, special token IDs, padding settings and vocabulary size against the base. The released processor export contains additional audio special tokens and a different pre-tokenizer. The loader recognizes this specific export by the two pinned SHA-256 digests of the base and released tokenizer files. It still checks model configuration, special token IDs and the chat template. It accepts either the base chat template or the project's template. If the model omits its template, the trainer supplies the project template. Training always uses the prepared token IDs. The frozen image encoder must match the feature cache before the first update. Visual-only training uses `bash train/run_visual.sh --init-model "$BASE_MODEL" --execute`.

### Stop and continue

Resume with the checkout and recipe that produced the checkpoint. The run fingerprints include source and configuration digests. If a previous revision produced your intermediate checkpoint, use that revision for the rest of that run, including the transition to the next stage. An exported policy can still be evaluated separately.

Use `--until` for a planned stop in either multimodal stage. The scheduler maintains its full horizon. `--resume` takes the last saved step and restores the optimizer, RNG and scheduler in place. Use the following sequence instead of a full SFT invocation when your plan has at least 2,560 steps.

~~~bash
bash train/run_sft.sh --until 256 --execute
bash train/run_sft.sh --resume 256 --until 640 --execute
bash train/run_sft.sh --resume 640 --until 1024 --execute
bash train/run_sft.sh --resume 1024 --until 1536 --execute
bash train/run_sft.sh --resume 1536 --until 2048 --execute
bash train/run_sft.sh --resume 2048 --until 2560 --execute
~~~

The language stage runs the entire course in one invocation. It saves steps 24 and 32 in the reference run. Step 24 is an intermediate snapshot. Only the final language checkpoint receives `ready.json`, after verification of the complete log and saved state. The language launcher does not support `--until`, `--resume` or `--recover`. After an interruption, preserve the old run separately and restart the language course in a clean run directory.

The visual checkpoints are 32 and 64. Robot SFT saves at 32, 96, 256, 640, 1,024, 1,536, 2,048 and 2,560. Shorter runs omit later milestones and always save the requested endpoint. Each multimodal save commits `ready.json` after validating the model, scheduler rates, eight optimizer shards and RNG state. The receipt records SHA-256 digests for both the exported model and the training state. Hashing these files adds disk reads during saves and validation.

For a new stage, the launcher verifies the parent stage, final step, course fingerprint, trainer step, model weights and metadata. It can use a verified parent after its optimizer files have been archived. Continuation within a stage additionally requires the original optimizer, scheduler, RNG and ZeRO files. The launcher checks their digests before any recovery writes. Receipts from earlier versions without these digests cannot certify a checkpoint for automatic handoff or resume. To initialize a fresh experiment from an independent trusted HF export, use `--init-model`.

The trainer identifies checkpoints by optimizer step. It disables the backend's automatic epoch links because one DataLoader can span several passes or only part of a pass. For the reference SFT plan, steps 1,024, 2,048 and 2,560 correspond to 1, 2 and 2.5 passes respectively.

### Recover after an interruption

A normal resume refuses extra log entries or a later unfinished checkpoint. For example, suppose update 256 completed and the process stopped during a later save. After the previous workers have exited, explicitly request recovery from the most recent complete checkpoint.

~~~bash
bash train/run_sft.sh --resume 256 --until 640 --recover --dry-run
bash train/run_sft.sh --resume 256 --until 640 --recover --execute
~~~

The first command only previews the requested run. On execution, the launcher checks the saved step, input fingerprint, next planned batch, model files, scheduler and optimizer shard presence, and the log prefix through step 256. If recovery is needed, the launcher creates a unique directory under the run's `recovery/` folder. It saves a byte-for-byte copy of `steps.jsonl` there, moves newer unfinished checkpoint directories into it, then atomically replaces the active log with the validated prefix. Training resumes at step 257. The workers verify the restored optimizer and scheduler before the next update.

Recovery refuses to skip a newer checkpoint carrying `ready.json`, to repair a corrupt committed prefix or to proceed from an incomplete selected checkpoint. The same option works for visual mid-training. The language course runs as a single invocation.

## Objective and schedule

The training seed is `20261204`. The example generators for new data use an independent seed of 42. AdamW uses weight decay 0.01 on multidimensional non-bias parameters, zero decay otherwise, and gradient clipping at 1.0. All eight GPUs share one sequence-parallel group. An update includes all microbatches in one plan row. The standard 64 answers are a global count.

- **Language.** The whole visual tower is frozen. Standard batches contain four 4-turn, two 12-turn and one 24-turn conversation. The [language worker](language.py) averages over selected tokens. The cosine schedule has a minimum horizon of 64 updates and 5% warmup rounded up. The first reference update has zero learning rate. The fifth uses 1e-5. Use updates 1–32 of this 64-update schedule. Shortening the cosine horizon to 32 changes the training rates.
- **Visual.** The frozen tower feeds a trainable merger. The peak language-model rate is 1e-5 at update 4. Cosine decay reaches 1e-6 at 64. The merger receives half the language-model rate.
- **Robot SFT.** The rate warms up linearly to 7e-6 by update 52, holds through 640, then follows a cosine decay to 1e-6 at 1,024. The same batches repeat from row 1 at that point. The rate stays at 1e-6 through the next full pass and the first 512 updates of the last pass. The merger retains the half-rate multiplier. Each pass restarts the three Long phases at approximately 25%, 40% and 55% of supervised answers. The final half pass contains 10,608 Long answers out of 32,768 (32.37%). Over all 2.5 passes, 65,494 of 163,840 answers are Long (39.97%). The [planner](../data_process/plan.py) scales warmup and plateau boundaries to other plan lengths. The final step is the ceiling of 2.5 times the number of SFT batches.

The [packed multimodal loss](packed.py) averages cross entropy within each selected answer and then averages over answers. With A answers in the current update, a token in an answer of length L contributes CE × 8 / (A × L) on its rank. ZeRO's gradient average cancels the factor of eight. Thus a three-token judgment and a 56-token command each receive 1/A. A short final update uses its actual answer count.

Labels and full answer lengths shift before sharding. Split answers retain their full lengths. Empty shards participate with one ignored label. The worker projects only selected states through the language head and computes cross entropy in FP32. The step log includes `answer_ce`, `token_ce`, per-source losses, peak memory and throughput. The utilization estimate assumes 6 × 4B FLOPs per input token and eight 312 TFLOP/s GPUs.

The planner limits each microbatch to 86,016 packed tokens and 131,072 padded positions. The [multimodal trainer](multimodal.py) checkpoints activations in all 32 decoder layers during visual mid-training and the first 256 SFT steps. From step 257, the first 16 layers normally retain activations. This falls to eight for updates exceeding 56,000 tokens or containing multiple microbatches.

## Checking a reproduction

Run the following commands from the same workspace after all three stages finish. The second compares each logged training loss to the corresponding row of the bundled [training record](../dataset/records/training.csv). It requires only the local training logs and the source checkout.

~~~bash
python3 -B -m train.compare --reference-only
python3 -B -m train.compare --full --export "$WORK_DIR/training-comparison.csv"
~~~

The comparison verifies stage boundaries, update counts, token counts, answer counts and learning rates. It reports mean and maximum absolute error, the largest mean error over blocks of 64 steps, and loss correlation. The [error thresholds](compare.py) flag numerical drift. Use `--report-only` with `--full` to inspect drift without changing the exit status for loss deviations. Missing updates or a schedule mismatch always fail. Use a new output filename for each export.

To measure closed-loop success, [evaluate the checkpoint](../eval/README.md) on the full LIBERO panel.

## Preprocessor contract

These paths describe the prepared workspace. To populate it from [RunUp-4B-Data](https://huggingface.co/datasets/zcheng256/RunUp-4B-Data), follow the [frozen curriculum guide](../dataset/README.md). Paths are relative to `WORK_DIR`, which defaults to `../runup-work` alongside the checkout. Indices below are zero-based except the one-based optimizer step.

- `data/language/language.jsonl` contains one JSON object per dialogue with `sample_id`, `step`, `types`, `messages` and `loss_message_indices`. `language.masked.jsonl.gz` follows the same order with `sample_id`, `step`, `types`, `input_ids` and `labels`. Consecutive rows sharing a step form one update. `language.json` contains `batches`, an array of objects with `step`, `actions`, `input_tokens` and `supervised_tokens`. Optional `files` maps each filename to its SHA-256 digest.
- `data/plans/{visual,sft}_batches.json` has `steps`, a list of `{step, lr, merger_lr, answers, tokens, labels, image_slots, microbatches}`. A microbatch is an array of string document IDs. Optional `source` is the SHA-256 of `data/export/{visual,sft}.jsonl`. Plans can contain any positive number of updates or answers per update. SFT repeats the plan for 2.5 passes, rounded up.
- `data/plans/lengths.jsonl` contains `id`, `part` (visual or sft), `tokens`, `labels`, `images`, `n` (answer count), and `src` or `kind` for metrics. `data/export/lengths.jsonl` may duplicate this file. `data/plans/positions.json.gz` maps each document ID to a list of `[start, end)` token spans.
- `cache/tokens/manifest.json` maps each document ID to the SHA-256 of `cache/tokens/rows/<id>.npz`. The arrays are `input_ids`, `labels`, `images` (indices into `cache/tokens/images.json`), and `spans` (one row per answer with message index, start and exclusive end). `cache/tokens/rows.json` is optional. Ignore labels are -100.
- `cache/tokens/images.json` contains relative paths `images/<rgb_sha256>.png` below `data/export`. `cache/vision/index.json` contains each distinct RGB SHA-256 once, without an extension, in feature extraction order. Images are 512 × 512 RGB PNGs. Each image contributes 256 image tokens.
