# LIBERO evaluation

RunUp-4B succeeded in **1,743 of 2,000 closed-loop episodes (87.15%)**. The [episode archive](https://huggingface.co/datasets/zcheng256/runup-4b-libero-eval-results) includes one scored outcome for each of 50 initial states per task across 40 tasks. All failures count, including 255 episodes at the control-step limit and two action parsing failures.

| Suite | Successes | Success rate | Maximum native steps |
|---|---:|---:|---:|
| Spatial | 444/500 | 88.8% | 220 |
| Object | 494/500 | 98.8% | 280 |
| Goal | 434/500 | 86.8% | 300 |
| Long | 371/500 | 74.2% | 520 |

The policy receives an instruction, two camera views, the robot state and its interaction history. TurboRUA executes the predicted end-effector command and returns the observation for the next turn. The final score uses the environment's binary verdict. The launcher disables process rewards and does not supply reference trajectories or auxiliary simulator probes to the policy.

We used greedy decoding with thinking disabled, one generation per decision and a simulator seed of 7. The [rollout configuration](configs/rollout.yaml) sets the engine seed to 42 plus the replica index. TurboRUA derives request seeds from run seed 64, environment arguments, session and prompt length. With temperature zero, vLLM uses an effective top-p of 1.0. The configured top-p of 0.95 applies to sampling. Long rollouts can diverge across runs even under greedy decoding.

## Check the reported results without running a simulator

Use the Hugging Face CLI to download just the pinned results file. Run these commands from the repository root. The scorer checks its SHA-256 and requires a binary verdict for every unique (suite, task, trial) key. The reported result comes from the entire run. Recounting the archive requires no training data, model weights or GPU.

```bash
export WORK_DIR="${WORK_DIR:-$PWD/../runup-work}"
hf download zcheng256/runup-4b-libero-eval-results results.jsonl \
  --repo-type dataset --revision 9443c17a87922cbf25d8ce6c99e65bc3ba59a53c \
  --local-dir "$WORK_DIR/recorded"
python3 -m eval.analyze --candidate "$WORK_DIR/recorded/results.jsonl"
```

The archive contains turn traces and simulator states reconstructed from recorded low-level actions. Original camera frames were not archived. A new rollout with a live simulator is a separate measurement.

## Evaluate the published checkpoint

After [installing the environments](../scripts/README.md#linux-training-and-simulator-node) and [preparing the node](#prepare-a-node), run the following from the repository root. The public model and full 2,000-start panel are the defaults. Use a dedicated workspace outside the checkout.

```bash
export WORK_DIR="${WORK_DIR:-$PWD/../runup-work}"
bash dataset/download.sh model
bash train/run_pipeline.sh eval --dry-run
bash train/run_pipeline.sh eval --execute
python3 -m eval.analyze --candidate "$WORK_DIR/eval/RunUp-4B"
```

To evaluate a locally trained checkpoint, select a fresh output directory.

```bash
MODEL="$WORK_DIR/runs/sft/visual_sft/ckpt/checkpoint-2560" \
RUN="$WORK_DIR/eval/local-2560" bash train/run_pipeline.sh eval --execute
```

## Check a downloaded model

The public checkpoint is [RunUp-4B](https://huggingface.co/zcheng256/RunUp-4B). It includes 32 language updates, 64 visual updates and 2,560 robot SFT updates. Run the following from the source checkout with the Hugging Face CLI on your path. The download helper uses `VISUAL` for the destination and the evaluation launcher reads `MODEL`.

```bash
export WORK_DIR="${WORK_DIR:-$PWD/../runup-work}"
export VISUAL="${VISUAL:-$WORK_DIR/models/RunUp-4B}"
export MODEL="$VISUAL"
bash dataset/download.sh model
python3 -m unittest discover -s tests -p 'test_model*.py'
```

If you already have the complete snapshot, point `MODEL` at its directory and replace the download with `python3 -B -m dataset.verify --visual-model "$MODEL"`. The [release verifier](verify_model.py) runs offline with the Python standard library. It reads the complete weight file in chunks and uses no GPU. Each model directory must include `SHA256SUMS`, `model.safetensors`, `config.json`, `generation_config.json`, `tokenizer.json`, `tokenizer_config.json`, `processor_config.json`, `preprocessor_config.json`, `video_preprocessor_config.json` and `chat_template.jinja`. Keep any additional files listed in the snapshot's manifest, including its original README and demonstration assets. A Git LFS pointer cannot substitute for the weights.

The verifier checks every listed SHA-256, the pinned TurboRUA template, model dimensions, special tokens, processor settings, all 724 BF16 tensor names and shapes, byte ranges and the identical embedding and output tables. The file stores 5,174,964,736 elements representing 4,539,265,536 parameters after accounting for the tied table. The JSON summary includes the digest of `model.safetensors`. The command above also checks the weights and inference files against [the source release manifest](../dataset/model_manifest.json). Use the evaluation launcher's checkpoint checks for locally trained or sharded exports.

## Prepare a node

Use a dedicated Linux host with eight idle GPUs numbered 0 through 7 and CPU resources for up to 64 simulator processes. The reference configuration targets eight A100 80 GB GPUs. Install a full [TurboRUA checkout](https://github.com/Littleor/TurboRUA/tree/742b00148a5af9113363fac0a7cffbd7c36c4d7a) at commit `742b00148a5af9113363fac0a7cffbd7c36c4d7a`. Follow its [installation instructions](https://github.com/Littleor/TurboRUA/blob/742b00148a5af9113363fac0a7cffbd7c36c4d7a/docs/getting_started/installation.md). The `verl` target builds the patched veRL checkout in `3rdparty/verl/src` and the inference environment. The `libero` target prepares LIBERO and Mesa software rendering. The standalone evaluator uses local child processes for simulation and a vLLM engine on each GPU.

The [protocol manifest](configs/libero.json) pins upstream sources, prompt files, the Qwen3.5 template, six library versions and both panels. The [system template](../third_party/TurboRUA/turborua/envs/system_prompt.md) and [LIBERO instructions](../third_party/TurboRUA/turborua/envs/libero/environment_prompt.md) are included for inspection. At runtime the full checkout supplies these files and the simulator code. The launcher checks the file digests before evaluating a policy.

| Variable | Value |
| --- | --- |
| `WORK_DIR` | Absolute workspace containing the installed runtimes and trained policies |
| `TURBORUA_ROOT` | Complete upstream checkout, defaults to `$WORK_DIR/repo` |
| `VERL_ENV` | Defaults to `$WORK_DIR/envs/verl` |
| `LIBERO_PYTHON` | Defaults to `$WORK_DIR/envs/libero/bin/python` |
| `LIBERO_CONFIG_PATH` | Defaults to `$WORK_DIR/envs/libero/etc/libero` |
| `LIBERO_MESA_DIR` | Defaults to `$WORK_DIR/envs/mesa` |
| `MODEL` | Local full checkpoint with safetensors, tokenizer, image processor and [chat template](../third_party/TurboRUA/turborua/models/qwen3_5/chat_template.jinja) |
| `RUN` | New output directory or an interrupted run with matching inputs |
| `EVAL_STEP` | Positive step label for custom exports without a checkpoint receipt, used with `eval_libero.sh` |

The wrappers verify the upstream Git revision, patched verl checkout and source files. Keep those checkouts clean. TurboRUA and LIBERO run in their own environments. The rollout uses eight local vLLM replicas with up to 24 concurrent episodes per GPU. Mean response time across 32,607 requests was 1.64 seconds including queueing. For one request at a time, see [single-GPU latency](#single-gpu-latency-and-drawer-demo).

## Choose the panel

The standard launchers always start from [all 2,000 cases](configs/libero_all.json), regardless of an inherited `EPISODES` variable. TurboRUA's optional [400-start configuration](configs/subset_400.json) contains 80 Spatial, 80 Object, 80 Goal and 160 Long starts. All 400 occur in the full panel. Its Long weight is 40%, compared with 25% in the full evaluation. Report each run separately.

```bash
bash eval/eval_libero.sh --dry-run
bash eval/eval_libero.sh --dry-run --panel 400
bash eval/eval_libero.sh --dry-run --cases 0,501,libero_10:3:7
```

A preview verifies the panel and its case IDs on CPU. With `MODEL` set, it also verifies the checkpoint metadata, template, tokenizer, processors, weight hashes and tensor layout. The public weights resolve to SFT update 2,560. For local checkpoints, the launcher checks the step recorded in trainer metadata and the save receipt. A custom export without metadata requires an explicit `EVAL_STEP`.

Use either `--panel 400` or `--cases`. A custom list accepts 1–1,999 distinct zero-based row indices from the full panel or `suite:task_id:trial_id` keys. The queue retains the original indices and environment payloads. The scorer labels this selection separately, even if it happens to contain all 400 starts of the smaller configuration.

## Run and resume

```bash
export WORK_DIR="${WORK_DIR:-$PWD/../runup-work}"
export MODEL="$WORK_DIR/models/RunUp-4B"
export RUN="$WORK_DIR/eval/selected"
bash eval/eval_libero.sh --run --cases 0,501
python3 -m eval.analyze --candidate "$RUN" --cases 0,501
```

For the optional 400-start configuration, select a new `RUN` and pass `--panel 400` to both commands. To resume after an interruption, repeat the same launch command. Changing the model, source files, protocol or selection requires a new directory. The startup checks and engine warm-up do not contribute scores.

Each time a worker takes a case, it records the attempt in `attempts.json`. Simulator calls time out after 180 seconds. If an exception interrupts the rollout, the worker records the exception type. If a worker exits with an attempt still marked `started`, the next launch marks it `interrupted`. The runner preserves partial files before retrying interrupted cases.

Before resuming an incomplete run, the runner checks every `finished` attempt against its `result.json` and supporting files. Parse failures and exhausted step budgets remain failures. If a result is missing or fails verification, the runner stops without changing the recorded verdict or reason. Restore the original files before resuming, or start a separate run in a new `RUN` directory.

The runner publishes `outcomes.csv`, `metrics.csv` and `complete.json` after verifying all expected cases. Custom selections use the `subset-` prefix. The run directory also holds the local model and software identity in `checked.json` and simulator evidence in `<step>/case-*/`. Generation timing includes queueing, decoding and turn logging. Total episode time includes simulation and observation processing.

For a completed run directory, the scorer checks the manifest, per-case evidence, export hashes, model, step, suite counts and summary. For a standalone CSV it reports only a recount. Use `--task-csv /path/to/tasks.csv` to write a new per-task export. Keep the local run directory intact for verification.

## Single-GPU latency and drawer demo

Both launchers default to a CPU-only preview. Run them from the RUA-RunUp root in Bash. For a local copy of the public 320 timings and the exact 80 starts see [the reference](configs/latency.json).

~~~bash
bash eval/benchmark_latency.sh --dry-run
bash eval/benchmark_latency.sh --summarize
bash eval/run_demo.sh --dry-run
~~~

### Single-session timing

Use the [installed LIBERO and inference environments](../scripts/README.md) and the published checkpoint. Set `WORK_DIR` to the same absolute path used during installation. Run the following commands from the CPU environment with the `hf` CLI available. The reference machine has a single visible A100 80 GB, vLLM 0.28.0, tensor parallel size 1, temperature 0 and thinking disabled.

~~~bash
bash dataset/download.sh model
bash eval/benchmark_latency.sh --download
bash eval/benchmark_latency.sh --check
bash eval/benchmark_latency.sh --prepare
CUDA_VISIBLE_DEVICES=0 bash eval/benchmark_latency.sh --run
~~~

The pinned [evaluation archive](https://huggingface.co/datasets/zcheng256/runup-4b-libero-eval-results/tree/9443c17a87922cbf25d8ce6c99e65bc3ba59a53c) contains the observations as simulator states and recorded assistant responses. Set `EVAL_ARCHIVE` to an existing snapshot to skip the download. The default is `$WORK_DIR/latency/archive`. Archive checks verify hashes and reconstruct the selection from all 2,000 results without loading a model. Preparation uses the LIBERO Python environment on CPU and writes the camera frames to `$WORK_DIR/latency/inputs`. The last command measures a new run in `$WORK_DIR/latency/run`. Select a fresh output directory with `RUN` for every new measurement.

For each of the 40 tasks, select the eligible trial closest to 12 in the first 25 starts and to 37 in the second half, breaking ties by smaller trial ID. Exclude the 400 starts in the optional configuration and episodes with fewer than four turns. Keep successes and failures. For a trace of length *n*, measure zero-based positions 0, floor(*n*/4), floor(*n*/2) and *n* − 1. Generate all 1,299 turns sequentially. After each request, put the archived answer back into the history. This keeps later observations and histories fixed when the new answer differs. The archive supplies no current answer to the model.

Warm up on a separate start. Repeat four representative episodes twice before the timed sweep. Each scene starts with empty prefix, multimodal and encoder caches. Preserve reuse within a scene. Keep the original engine capacity and log-probability settings with just one request in flight. Shuffle the measured pass with seed 720.

The decision clock begins when the decoded RGB pair and state are available. It ends after decoding and validating the JSON action. The timer includes prompt preparation, vLLM generation and parsing. It excludes model loading, archive reads, simulation, image decoding and actuator motion. With standard vLLM settings and no additional policy-specific inference optimization, the published mean is 0.692 seconds across 320 decisions. The median is 0.672 seconds and P95 is 0.792 seconds. For 309 of the 320 decisions, the generated token IDs exactly matched the sequence obtained by retokenizing the archived response text. The report uses the nearest-rank 95th percentile. Keep responses with changed tokens in the sample. Hardware, driver and engine changes can affect both latency and generated tokens.

### Generate a fresh drawer demo

Install FFmpeg with the libx264 encoder. This path uses the published policy and a live simulator. It does not need the archive or precomputed benchmark inputs.

~~~bash
CUDA_VISIBLE_DEVICES=0 bash eval/run_demo.sh --run
~~~

The default start is Long task 3, trial 7, full-panel index 1657. Set `RUN` to a new absolute output path to override `$WORK_DIR/latency/drawer`. The model receives each observation after its own previous action. Generation runs once per decision. No success filtering or retries are applied.

The renderer replays the recorded native actions, checks measured states and simulator outcomes, and produces `demo.mp4` and `timeline.json`. It preserves each native step at 20 Hz, holds the preceding image for the measured decision time and adds 0.9 seconds on the final frame. This playback clock excludes host simulation overhead. The real loop time is retained separately. A fresh rollout may differ from [the published video](https://huggingface.co/zcheng256/RunUp-4B/resolve/main/assets/drawer.mp4).

To render an existing completed demo after installing FFmpeg, rerun `bash eval/run_demo.sh --render` with the same `RUN`. Neither rendering nor summarizing starts inference.
