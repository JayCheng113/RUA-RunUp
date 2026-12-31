# From demonstrations to optimizer updates

## Reproduce the published course

Start with the [pinned downloads](../dataset/README.md) and CPython 3.12. In a fresh workspace, choose one of the following commands.

~~~bash
# Metadata, tokenizer and teacher checks only
bash data_process/prepare.sh --reference

# Full installation after downloading all image archives and base weights
bash data_process/prepare.sh --reference --install
~~~

The metadata command independently regenerates the English dialogues, checks the source ledger and reconstructs the two multimodal schedules. It re-encodes the three streams, including the original training masks. Installation additionally checks the image files and creates the caches consumed by training. Neither command starts training.

For an inspectable copy of the intermediate files, use a new output directory.

~~~bash
python3 -m data_process.reference --dataset "$DATASET" --output "$WORK_DIR/rebuilt"
cmp "$WORK_DIR/rebuilt/language.jsonl" "$DATASET/language/language.jsonl"
for stage in visual sft; do
  cmp "$WORK_DIR/rebuilt/${stage}_batches.json" "$DATASET/plans/${stage}_batches.json"
done
~~~

**Language.** `python3 -m data_process.language --reference --output /path/to/new.jsonl` generates all 224 dialogues without reading any examples. The [recipe](language_recipe.py) fixes the gripper constraints, distractor choices, number formatting and the seeds used in the initial 16 updates and two extensions of eight updates each. Each update contains seven dialogues and 64 commands. The generator checks the serialized file against the published SHA-256.

**Robot demonstrations.** The [source index](../dataset/records/sources.csv) identifies 2,921 TurboRUA and 1,946 SPAR demonstrations by their public identifiers. TurboRUA uses `sample_id` and SPAR uses the complete Parquet `id`. Each digest covers the ordered seven-dimensional commands converted to floats and the zero-based masked turns. [Provenance checks](provenance.py) bind those identifiers to the decisions in `sft/selection.jsonl`. Of 4,867 rows, 1,719 primary choices and 1,858 alternate successful strategies entered training. We excluded 898 failed tasks, one failed repeat, 311 held-out rows, 73 pending instruction reviews and seven original duplicates. The exported `admitted.jsonl` includes every retained ID. The original turn selections, phase assignments and 895 later reviews come from `sft/order.json`.

**Selected sources.** The 3,577 retained SFT trajectories comprise 2,096 TurboRUA teacher demonstrations, 103 official expert demonstrations, 170 additional expert demonstrations and 1,208 SPAR demonstrations. We excluded TurboRUA student samples. Of 453 candidates with a recorded exclusion flag, 142 were already classified as task failures. The 311 remaining exclusions appear in the mutually exclusive totals above.

**Recovery supervision.** The released `sft/recoveries.csv` lists 137 events on 136 trajectories, comprising 69 missed grasps and 68 drops. Its turn numbers start at one. Training indices in `sft/order.json` start at zero. The reference check joins both files, verifies that the interval from the initial close up to reopening has no supervised actions, and checks all 676 corrective actions from reopening through lift in the primary and review records. These are checks of the recorded events. The [selector for new replays](#sft-cleaning-and-review) uses object contacts, measured finger gaps and object motion to detect events.

**Visual decisions.** The [PEAR records](../dataset/README.md#visual-source-actions) contain 398 ordinary and 328 intervention rollouts. Of 506 eligible rollouts, 495 supplied targets from 296 scene families. The teacher audit checks 2,048 policy and 512 feedback commands against their source decisions, then reconstructs 1,024 inverse and 512 forward labels from measured transitions.

**Batches.** The [layout](../dataset/records/layout.json) stores zero-based document positions nested by update and microbatch. The builder uses these fixed assignments with the released document lengths and recomputes answer counts, source mix, token budgets and learning rates. It validates every update against the released plan. For byte-level comparison it preserves the released key order and the final digits of cosine learning rates after checking relative error within 1e-14. The visual phase totals are 2,048 answers each. Robot SFT has 51,045 primary and 14,491 review answers per epoch. Long tasks contribute 4,096, 9,830 and 13,517 answers to phases of 16,384, 24,576 and 24,576 answers.

The three Long shares are approximately 25%, 40% and 55% within one epoch. The course repeats for a second epoch. The first 512 updates of a third epoch contribute another 10,608 Long targets out of 32,768. Across 2,560 SFT updates the total is 65,494 out of 163,840 (39.97%). The reference check recomputes both totals from the released batch order.

### Reset and image overlap in the released course

Training and evaluation cover the same 40 LIBERO tasks. We checked 1,810 SFT openings and 296 visual scene families against all 50 evaluation starts of the corresponding task. For each pair, we measured the Euclidean distance between corresponding movable object centers and took the largest distance over objects. No raw reset matched exactly. Before stabilization, no same-task pair was within 5 mm under this metric.

After stabilization, distinct resets can yield similar observations. Using both sides' first post-stabilization states, 150 of the 2,000 evaluation starts had an SFT neighbor within 5 mm (145 Object and five Long). None had a visual mid-training neighbor within 5 mm. This count refers to evaluation starts, so multiple training neighbors for one start count once. In a separate exact-pixel check, none of the 65,214 frames reconstructed from the logged evaluation actions matched the 110,514 training RGB digests. The [evaluation archive](https://huggingface.co/datasets/zcheng256/runup-4b-libero-eval-results) stores traces and replay states. The original evaluation pixels were not archived.

These figures describe checks on the selected course. The [replay adapter](#keep-evaluation-starts-separate) for new demonstrations applies its position threshold before stabilization. Its summary reports the number of raw matches and the number of excluded groups.

The published course preserves the selected PEAR traces and targets, robot admission decisions and batch placements. Repeating teacher sampling, historical human review or a new simulator render can produce different inputs. Use the frozen images and decisions to reproduce the run. The remaining sections describe collection and selection for a **new** corpus.

The pipeline accepts either raw demonstrations or measured replays that follow the [selection schema](#selecting-training-examples). A raw demonstration identifies a starting scene and the commands issued by a demonstrator. The [CPU replay adapter](#replay-libero-demonstrations-on-cpu) executes those commands, measures their actual effects and creates the observations used for training.

The three training streams have different inputs. Language dialogues are procedural. Visual training requires independent rollouts with measured transitions and matched outcomes. Robot SFT uses teacher or expert demonstrations from TurboRUA and simulated demonstrations from SPAR.

## 1. Import public demonstrations

Prepare [the simulator environment](../scripts/README.md) first. Obtain local copies of the data at the [reference versions](../third_party/README.md). The importer reads existing files. It never contacts a storage service.

- TurboRUA expects the `train.jsonl` files under `data/teacher_sampling`, `data/expert_annotation/expert_libero_official` and `data/expert_annotation/expert_extra`. Extract the media so that the paths in the records resolve from the annotation directory. For a shared `media/` folder use `--media-root` with its parent.
- SPAR expects LIBERO Parquet shards with `id`, `messages`, `masked_turns`, `replay_success` and `images`. Each image contains its JPEG bytes. The adapter excludes LIBERO-90.
- LIBERO expects one `<task_stem>_demo.hdf5` file under each suite directory. The importer reads `data/demo_N/states`, the recorded `init_state`, native actions and the model XML. Use trusted, compatible simulator assets.

Run from the checkout with `TURBORUA_ROOT`, `WORK_DIR` and `LIBERO_PYTHON` set as described in [Installation](../scripts/README.md). The paths below describe a local layout. Either source can be omitted.

~~~bash
TURBO="$WORK_DIR/raw/TurboRUA-Data/data"
SPAR="$WORK_DIR/raw/SPAR-CoSFT-Sim/data/libero"
"$LIBERO_PYTHON" -m data_process.sources \
  --turborua "$TURBO/teacher_sampling/train.jsonl" \
              "$TURBO/expert_annotation/expert_libero_official/train.jsonl" \
              "$TURBO/expert_annotation/expert_extra/train.jsonl" \
  --spar "$SPAR"/*.parquet \
  --demos "$WORK_DIR/raw/LIBERO-datasets" \
  --output "$WORK_DIR/resolved.jsonl"
~~~

[Source import](sources.py) keeps seven finite EEF values per response, in the order `x, y, z, roll, pitch, yaw, width`. It reads the action body and drops separate rationales. Masked responses remain in the sequence for simulator execution. The output carries a Boolean loss mask.

**TurboRUA.** Only teacher and expert record families enter the importer. The adapter joins the instruction's suite and task ID to the benchmark task catalogue, tests the stabilized starting pose against eligible resets, and compares both initial frames. A match requires a mean absolute pixel error of at most 0.5 on each view in the 0–255 scale. Zero matches and ambiguous matches are excluded.

**SPAR.** The demonstration ID identifies the HDF5 group directly. The adapter restores the original XML scene. For the source-view check, it sets the finger actuator pair to `[1, -1]` when the first recorded native gripper action is negative and `[-1, 1]` otherwise. It checks the starting state and both JPEG views with a mean absolute pixel error threshold of 2.0. This check is performed before moving to the shared, stabilized simulator. The shared controller executes the original incremental Euler rotations in radians. Both sources use the same ten open-gripper stabilization steps before the first policy observation. Each input state records the measured finger gap in centimetres. Unsuccessful source demonstrations are excluded.

To audit both raw sources against the released decisions, add `--reference-dataset "$DATASET"` to this command. It requires both sources, checks the task, number of turns, action values and supervision mask, and emits the release ID for each of the 3,577 admitted demonstrations. A missing demonstration fails the command before the output is installed. A raw source check alone cannot verify a re-rendered image.

The importer reports selected and rejected counts. A missing media file, malformed action, invalid source mask or missing required simulator dependency stops the import. Keep the rejected counts when comparing input distributions.

## 2. Validate physics and render both views

Build the [exclusion list](evaluation_exclusions.py) in the same simulator environment. The first command previews the 2,000 starts. The second renders both opening views of each case and saves the unique SHA-256 digests. It never queries a policy or writes evaluation images.

~~~bash
python3 -m data_process.evaluation_exclusions --dry-run --output "$WORK_DIR/evaluation-exclusions.txt"
"$LIBERO_PYTHON" -m data_process.evaluation_exclusions --workers 4 --output "$WORK_DIR/evaluation-exclusions.txt"
~~~

Replay the resolved inputs with both layout and image checks enabled.

~~~bash
python3 -m data_process.replay --input "$WORK_DIR/resolved.jsonl" \
  --output "$WORK_DIR/robot" --check-only
"$LIBERO_PYTHON" -m data_process.replay --input "$WORK_DIR/resolved.jsonl" \
  --output "$WORK_DIR/robot" --no-probes --workers 4 --exclude-images "$WORK_DIR/evaluation-exclusions.txt"
~~~

Check the [replay guide](#replay-libero-demonstrations-on-cpu) for the reset schema, exact repeat checks and exclusion rules. The simulator compares each layout with 50 official starts for that task. Pass `--exclude-images` to reject additional held-out RGB hashes. Run the combined robot sources together so nearby layouts are grouped across origins.

### Replay the retained teacher actions

The [source manifest](../dataset/records/teacher.json) contains 398 ordinary rollouts and 328 interventions. The first command inspects the recorded decisions. The second checks them against the visual targets in the [metadata snapshot](../dataset/README.md#check-the-metadata-without-downloading-image-archives) at `$DATASET`. The third exports all 506 eligible rollouts with their recorded reset vectors and measured transitions. All three commands run on CPU without the teacher model or simulator.

~~~bash
python3 -m data_process.teacher
python3 -m data_process.teacher --dataset "$DATASET"
python3 -m data_process.teacher --output "$WORK_DIR/raw/visual-rollouts.jsonl"
~~~

The stored states already include the original Object-suite target jitter where applicable. Do not apply the offsets again. The offsets in the two table coordinates are independent uniform draws from −2.3 to +2.3 cm. Each branch reuses its parent's reset. Replay verifies the opening camera pair, seven-dimensional states and native step counts against the original measurements. A different renderer or simulator build can change pixels. Inspect `rejected.jsonl` for mismatches and keep the published images for exact training.

An independent collection can replace this file if it supplies the starting state, EEF sequence, supervision mask and intervention metadata. Both trajectories in a feedback pair need a common history before the perturbation. Read the [record schema and scope](../dataset/README.md#training-record) for how the source masks differ from the selected visual targets.

~~~bash
"$LIBERO_PYTHON" -m data_process.replay \
  --input "$WORK_DIR/raw/visual-rollouts.jsonl" \
  --output "$WORK_DIR/visual" --workers 4 --exclude-images "$WORK_DIR/evaluation-exclusions.txt"
~~~

Run this visual pass with probe collection enabled. Separate the starting layouts used for the two stages at collection time. The final image digest check detects exactly repeated observations, including differently encoded PNGs. It cannot exclude every pair of nearby layouts.

## 3. Select and inspect dialogues

With the paths above, run `bash data_process/prepare.sh --new` to perform steps 3 and 4 together in a fresh workspace. The following commands show the individual operations for customization.

Return to the CPU data environment. Each selector writes a new file. The [selection guide](#selecting-training-examples) explains the curriculum quotas, masks and sampling priorities.

~~~bash
mkdir -p "$WORK_DIR/selected"
python3 -m data_process.language --steps 32 --seed 42 \
  --output "$WORK_DIR/selected/language.jsonl"
python3 -m data_process.visual --input "$WORK_DIR/visual/replays.jsonl" \
  --output "$WORK_DIR/selected/visual.jsonl"
python3 -m data_process.sft --input "$WORK_DIR/robot/replays.jsonl" \
  --output "$WORK_DIR/selected/sft.jsonl"
~~~

For the reference budgets, use `--strict` on the visual selector and `--answers 65536` on the SFT selector. These options reject insufficient coverage. The SFT selector keeps all primary decisions before assigning the residual budget to review. Exact phase proportions depend on whole trajectories and eligibility. Changing the source mix or the seed changes the resulting sample.

## 4. Compile training inputs

~~~bash
python3 -m data_process.prepare \
  --language "$WORK_DIR/selected/language.jsonl" \
  --visual "$WORK_DIR/selected/visual.jsonl" \
  --sft "$WORK_DIR/selected/sft.jsonl" \
  --images "$WORK_DIR/visual/images" "$WORK_DIR/robot/images" \
  --tokenizer "$BASE_MODEL/tokenizer.json" \
  --answers-per-step 64 --seed 42 --require-disjoint
python3 -m train.audit --inputs
~~~

The [preprocessor](prepare.py) stages each selected stream in a fresh workspace. You can prepare language separately, then add both multimodal streams in one invocation. Compile both multimodal streams together to assign a shared feature index. A fresh workspace avoids mixing plans and caches produced from different data.

The [tokenizer](tokenize.py) renders the Qwen template with thinking disabled. The assistant prefix and its empty reasoning span have zero loss. Selected responses include the end-of-message delimiter. The token stream reconstructed from individual spans must match tokenization of the whole dialogue before image expansion. Each 512 × 512 input frame contributes 256 image placeholders.

The [planner](plan.py) keeps visual comparison units intact and separates examples from the same scene group within each update. SFT batches favor the phase's Long share and a mix of sources. Whole dialogues are sorted into microbatches with at most 86,016 packed positions and 131,072 padded positions. Answers can span sequence-parallel ranks. Each shard uses the full answer length as its denominator.

Review the answer histogram in `$WORK_DIR/data/plans/preparation.json`. A phase boundary, indivisible pair or repeated layout can leave updates partially filled. The trainer normalizes by the actual number of answers. Use `--strict` on `prepare` to require the requested capacity in every multimodal update. No tail is silently duplicated or dropped. The exact reference schedule requires 64 visual updates and 1,024 SFT updates per epoch. Use the [training preview](../train/README.md) to inspect actual lengths and rates before training.

For generated files, schemas and optional CPU tensor checks, see the [preprocessor contract](../train/README.md#preprocessor-contract) and [training guide](../train/README.md).

## Replay LIBERO demonstrations on CPU

The [replay adapter](replay.py) takes a resolved simulator reset and a sequence of end-effector commands. It measures the resulting transitions with TurboRUA's controller, verifies completion in a second fresh scene and exports images for the [visual and SFT selectors](#selecting-training-examples). It does not call a policy model.

### Install the simulator

Use Linux, a full [TurboRUA checkout at 742b001](https://github.com/Littleor/TurboRUA/tree/742b00148a5af9113363fac0a7cffbd7c36c4d7a) and its [LIBERO installation target](https://github.com/Littleor/TurboRUA/blob/742b00148a5af9113363fac0a7cffbd7c36c4d7a/docs/getting_started/installation.md). The target prepares the simulator Python environment, LIBERO assets and Mesa. Replay needs NumPy, Pillow and the simulator's PyTorch, MuJoCo, robosuite and LIBERO packages. The full inference environment is unnecessary. Use the trusted benchmark installation for official reset files. TurboRUA loads these files through its legacy PyTorch compatibility context.

Run from the RUA-RunUp repository root. The following paths use the upstream installation layout.

```bash
export WORK_DIR="${WORK_DIR:-$PWD/../runup-work}"
export TURBORUA_ROOT="${TURBORUA_ROOT:-$WORK_DIR/repo}"
export LIBERO_PYTHON="$WORK_DIR/envs/libero/bin/python"
export LIBERO_CONFIG_PATH="$WORK_DIR/envs/libero/etc/libero"
export LIBERO_MESA_DIR="$WORK_DIR/envs/mesa"

python3 -m data_process.replay \
  --input "$WORK_DIR/resolved.jsonl" --output "$WORK_DIR/replayed" --check-only

"$LIBERO_PYTHON" -m data_process.replay \
  --input "$WORK_DIR/resolved.jsonl" --output "$WORK_DIR/replayed" --workers 4
```

The first command checks the schema in memory and leaves the output path untouched. It cannot establish alignment, physical validity or task success. The second command requires a new output directory. Each worker uses its own CPU renderer with one Mesa thread and CUDA hidden. Start with one worker when measuring host memory and disk space. A successful trajectory generates two frames per decision. The renderer temporarily stages PNGs until group exclusions are known.

### Supply the input

Use [the source importer](sources.py) to resolve TurboRUA or SPAR demonstrations, or supply your own resolved JSONL. Combine sources in a single invocation for cross-source grouping. Each line contains one object.

| Field | Meaning |
| --- | --- |
| `id` | Unique string within the input |
| `src` | `TurboRUA`, `SPAR` or `PEAR` |
| `suite`, `task_id` | `libero_spatial`, `libero_object`, `libero_goal` or `libero_10`, and a zero-based task number from 0 to 9 |
| `init` | Flattened numeric MuJoCo reset from the demonstration, before stabilization |
| `actions` | Ordered seven-number vectors with x, y, z, roll, pitch, yaw and width |
| `supervised` | One Boolean per action. A false value keeps the command in the replay and history while masking its action loss. |

Translations and gripper changes use centimetres. Angles use radians. Supply the original incremental commands. The controller uses the sign of the width change to open, close or hold. Do not substitute absolute robot poses, native normalized OSC inputs or a reset selected from the evaluation panel.

The optional `source_kind` accepts `teacher` or `expert`. For unlabeled sources, check provenance before import. If supplied, `task` must agree with either the benchmark instruction or the camera-adjusted version after normalizing case, spaces and a trailing period. The output uses the TurboRUA camera convention, swapping the benchmark's left and right labels once.

The Python helper `initial_views(suite, task_id, init)` returns the fixed and wrist views as 512 × 512 RGB arrays of type `uint8`. It calls `setup_mesa()` automatically. For bulk imports, call `setup_mesa()` once per process before importing MuJoCo or OpenGL. The helper returns the upstream environment, controller and milestone classes.

### Validate motion and rendering

1. Seed the scene with 7, restore the supplied flattened state, execute nine stationary open-gripper steps, create the milestone tracker, then execute the tenth stabilization step. These steps precede the native budget.
2. Execute the supplied commands in order with the [upstream motion controller](https://github.com/Littleor/TurboRUA/blob/742b00148a5af9113363fac0a7cffbd7c36c4d7a/turborua/envs/libero/controller.py). The native step caps are 220 for Spatial, 280 for Object, 300 for Goal and 520 for Long. Stop on termination. Any source suffix beyond that point contributes no training examples.
3. At each transition measure the robot state, the pose of each placement target in the robot base frame and whether both fingers touch it. Object positions are rounded to 0.001 cm. Store the goal vector and its satisfied fraction after each turn. The final state must have a terminal signal, native success and every task predicate satisfied. At least one executed command must remain supervised.
4. Replay from the same reset in a fresh scene. Rotate each pre-action view by 180 degrees to follow TurboRUA's observation convention. Match both initial RGB hashes, the instruction, per-turn measurements, controller outcomes, native step counts, native command and reward sequence digests, and success signals exactly. Any disagreement excludes the trajectory. Each published PNG is named by SHA-256 of the decoded RGB bytes in array order.

The first pass renders the opening views. The second renders every pre-action view. Only the opening pair receives a cross-pass pixel comparison. The simulator checks the measured command sequence across both passes.

### Keep evaluation starts separate

For each task, the adapter reads all 50 official evaluation resets. The flattened state encodes time, nine robot positions, free-object positions and quaternions, fixture joints and velocities. The adapter checks free-joint order and quaternion norms, then uses unmodified XYZ coordinates in simulator order before the ten stabilization steps on both sides. It compares layouts by the largest corresponding object displacement in centimetres. `min_eval_distance_cm` is the minimum of these distances over the task's 50 starts. This test ignores rotations, fixture joints and velocities.

Within each suite and task, two demonstrations belong to the same group if the distance is at most 0.5 cm or both opening RGB views match. Connected components propagate this relationship across sources. Distinct successful strategies in a group remain available for selection.

A whole group is excluded if any member is at most 0.5 cm from an official reset before stabilization, has `held_out: true` or `overlap: true`, or matches a supplied held-out frame. Use `--exclude-images FILE` to supply a list of lowercase decoded-RGB SHA-256 digests, one per line. This additional check applies to rendered frames. The tool does not automatically build an image bank from other experiments.

### Visual questions and interventions

For supervised, single-target turns the adapter measures visible target pixels using both camera segmentation maps. It saves the larger count as `visible_pixels`. By default it requests gap questions for closes, lift questions for upward commands of at least 3 cm and horizontal questions for axis changes of at least 1 cm. An optional `probes` list supplies one list of requested kinds per action, drawn from `gap`, `lift`, `x` and `y`. The visual selector applies outcome thresholds and searches for visually different examples with opposite answers. Use `--no-probes` to skip segmentation for SFT-only exports.

A branch specifies the ordinary trajectory's `reference_id`. The value `fork_turn` is the zero-based index of the first observation **after** the intervention. For example, `fork_turn=1` applies the intervention during execution of the first issued command and the second observation shows its effect.

- `intervention_actions` appends commands after the issued action.
- `executed_at_fork` replaces the issued action with the entire recorded execution sequence. The retained PEAR rollouts use this mode. For example, if the command requests 10 cm and the execution list contains 5.5 cm, only the 5.5 cm movement is executed.

Use at most one of these fields. In either case the affected command is masked, the observation history retains the issued command, and the measured `after` reflects what actually happened. The native step budget includes all executed commands. The reference and branch share the task, layout, earlier states, issued commands and image pairs. Their images must first differ at the fork. For inputs without explicit interventions the adapter can infer the fork from the first differing pair after a shared prefix. A dataset without contrasting outcomes may leave some visual quotas empty.

### Inspect the output

- `replays.jsonl` contains validated records in input order. Use this file as the selector's `--input` and its parent as the image root.
- `images/` contains the referenced fixed and wrist PNGs. Identical RGB payloads share one file.
- `rejected.jsonl` records IDs, layout group identifiers and rejection reasons. Counts may overlap.
- `summary.json` gives input, accepted, rejected and group counts and the eligible action count before selection. The `position_filter` section records the comparison stage, threshold, matches before group propagation and affected group count.

A run with no accepted examples exits unsuccessfully after writing its summary. Unexpected runtime errors stop the job. Use a fresh output directory after addressing the cause.

Run `python3 -m unittest discover -s tests -p 'test_replay.py'` for the synthetic checks. They verify the reset sequence, observer orientation, image hashing, measured state continuity, branch matching, duplicate layouts, exclusions and rejection of divergent traces. The simulated controller fixture uses NumPy and Pillow. The tests launch no LIBERO scenes.

## Selecting training examples

The commands below run on CPU. Each writes a new JSONL file.

```bash
python3 -m data_process.language --output data/language.jsonl --seed 42 --steps 32
python3 -m data_process.visual --input data/visual_replays.jsonl --output data/visual.jsonl --seed 42
python3 -m data_process.sft --input data/sft_replays.jsonl --output data/sft.jsonl --seed 42
```

Output documents have top-level fields `id`, `messages`, `loss_message_indices`, `part` (language, visual or sft), `phase` (one-based integer), `kind`, `src`, `suite`, `unit_id`, and `n` (number of selected answers). Language also carries `step`, `sample_id` and `types`. Visual records carry `family` and use the kinds `inverse`, `forward`, `feedback`, `policy`. The two documents of a feedback comparison share a unit ID. SFT records carry `sid`, `group` and `offset`, and use the kinds `main` and `bonus`. Image blocks contain `{"type":"image","path":"images/<rgb-sha256>.png"}`.

### Replay input shared by SFT and visual selection

Each line contains a replay object with required fields. IDs, suite, source and group are strings. The group identifies one layout across data sources. Distances use centimetres. Each turn holds the observation before its action and the measured state after the action. Vectors follow [x, y, z, roll, pitch, yaw, width]. Camera digests are lowercase SHA-256 of decoded RGB bytes in fixed-view, wrist-view order. Replace the two placeholders with digests of the actual images.

```json
{
  "id": "demo",
  "src": "SPAR",
  "suite": "Long",
  "group": "layout-A",
  "task": "Place the block in the bin.",
  "success": true,
  "validated": true,
  "min_eval_distance_cm": 5.1,
  "turns": [{
    "state": [40, 1, 18, 3.1, 0, 0, 7.9],
    "action": [2, 0, 0, 0, 0, 0, 0],
    "after": [42, 1, 18, 3.1, 0, 0, 7.9],
    "images": ["<fixed RGB SHA-256>", "<wrist RGB SHA-256>"],
    "supervised": true,
    "objects": {"block": {"xyz": [52, 0, 4], "held": false}},
    "objects_after": {"block": {"xyz": [52, 0, 4], "held": false}}
  }]
}
```

The optional turn fields are `supervised` (default true), `objects`, `objects_after`, `skill` (approach, grasp, transfer, multi) and `progress` (fraction of task predicates satisfied). Optional row flags `held_out` and `overlap` exclude the whole group. A missing object trace disables recovery verification. The optional `tokens` field records the unwindowed encoded length.

#### Measuring and filtering replays

1. Save the fixed and wrist views before each action as 512 × 512 PNGs. Compute each filename with `hashlib.sha256(image.convert("RGB").tobytes()).hexdigest() + ".png"`. Both cameras observe the same simulator step. The action is the command sent to the controller. The measured post-action state records the result, including partial execution.
2. Replay to task completion. Record `success` from the environment's task predicate and `validated` from your replay checks. Compute the nearest evaluation-start distance using your benchmark's layout convention. These selectors require the measured distance and both flags. They cannot establish replay success from the JSONL alone.
3. Use exactly the same layout grouping rule across all sources. If one record in the input has a recorded overlap, held-out flag or distance at most `--min-distance` (default 0.5 cm), the entire group is excluded. Use `--exclude-images FILE` to supply additional held-out RGB digests, one per line. A single frame match excludes the group. When processing separate inputs, use the same exclusion list and record group-level holds in each input.
4. The next observation must equal the previous measured `after` array, even after a failed command. Supply the same rounded measurement on both sides of the transition. A false `supervised` flag leaves a historical action visible while masking its loss. Object names must remain stable through the entire episode.

Robot policy, feedback and SFT documents use TurboRUA's robot and LIBERO environment templates under `third_party/TurboRUA/turborua/envs`. The task is inserted verbatim. Assistant actions contain exactly seven increments in one fenced JSON block. Integer-valued increments, including zero, use integer notation. The measured state retains its input precision. Camera paths are relative to the dataset root.

#### Try a procedural example

Run the following commands from a checkout. Use a new directory. The fixture draws camera diagrams, makes a direct approach and a perturbed approach, and supplies the corresponding synthetic states and contact flags. This example tests file formats and mask logic. It does not measure policy performance.

```bash
python3 -B tests/fixtures/visual_fixture.py sample
python3 -m data_process.language --steps 2 --output sample/language.jsonl
python3 -m data_process.visual --input sample/replays.jsonl --output sample/visual.jsonl
python3 -m data_process.sft --input sample/replays.jsonl --output sample/sft.jsonl
python3 -m unittest discover -s tests -p "test_selection*.py"
```

With the default seed, this produces 14 language dialogues, 13 visual documents and three SFT windows. The latter include two primary trajectories and a review of the verified retry. Inspect `loss_message_indices` as zero-based positions in `messages`. Position zero is the system message. Historical assistant responses outside this list remain visible without contributing to the loss.

### Language curriculum

`language.generate(steps=32, seed=42)` generates complete English dialogues. Each step contains seven conversations of lengths 4, 4, 4, 4, 12, 12 and 24. Internal integer millimetres and milliradians are converted to centimetres and radians for display. Geometry checks reject unreachable sampled poses, invalid payload transitions and infeasible finger gaps.

| Steps | Explicit | Absolute target | Named waypoint | Correction | Grasp |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1–2 | 48 | 12 | 0 | 1 | 3 |
| 3–4 | 44 | 12 | 2 | 3 | 3 |
| 5–6 | 37 | 14 | 2 | 5 | 6 |
| 7–8 | 33 | 14 | 4 | 7 | 6 |
| 9–10 | 28 | 14 | 4 | 9 | 9 |
| 11–12 | 26 | 12 | 6 | 11 | 9 |
| 13–14 | 23 | 10 | 6 | 13 | 12 |
| 15–16 | 18 | 8 | 8 | 15 | 15 |

Each row gives answer counts per step. Later steps cycle through steps 13–16 with new geometry, phrasing and distractors. The command to open is +1, close is −1 and maintain is 0. The measured width remains a physical gap in centimetres. Odd steps have five closes and five opens, even steps six of each. Matched grasp triplets vary alignment, payload and clearance. Queries can refer to a waypoint stored 2–20 turns earlier. The latest update to the requested name wins. Each dialogue uses one zero style throughout, with integers, decimals on rotation only or decimals across all fields.

### Visual selection

`visual.select(rows, seed=42, strict=False)` accepts the same replay records as SFT. Each target below has a separate selection rule. The selector emits the available examples up to each quota. `--strict` requires every quota to be met and refuses an incomplete corpus. It never duplicates a target to fill a shortage.

| Phase | Inverse | Forward | Policy | Feedback |
| --- | ---: | ---: | ---: | ---: |
| 1 | 768 | 384 | 640 | 256 |
| 2 | 256 | 128 | 1,408 | 256 |

**Inverse dynamics.** Consecutive dual-camera observations provide four frames. The label is the realized change in XYZ and finger gap, rounded to one decimal. The selector stratifies by dominant signed axis, move amplitude and group. It filters tiny moves, ambiguous dominant axes and repeated frame quadruples.

**Forward prediction.** To enable a turn, add `probes`, a list drawn from `["gap", "lift", "x", "y"]`, plus `visible_pixels`, the target's largest visible pixel count over the two cameras. Provide the isolated target in `objects` and `objects_after`. A timeout, fewer than 64 visible pixels or an ambiguous physical outcome excludes the turn. Each admitted pair shares the task, action and question. The scenes must differ visually and lead to opposite answers. The `contrast` field identifies the pair. It is diagnostic metadata and the two questions can train separately.

* Gap uses a starting gap of at least 6 cm and a final gap below 2 cm or above 3 cm.
* Lift requires retention with a rise of at least 3 cm for a positive label. A negative label requires no grasp and less than 1 cm of vertical change.
* Horizontal signs require a final separation of at least 1 cm on the queried axis, a measured move of at least 1 cm and no contact.

**Feedback.** Give a perturbed episode a `reference_id` pointing to its unperturbed replay, along with `fork_turn`, the zero-based first decision after the perturbation. Both branches must have the same task, group, prior commands, prior observations and prior image references. The images at the decision must differ. The selector requires a change of gripper sign, vertical sign or at least 2 cm of translation. Eligible corrections show contact, lifting, reopening or measurable progress toward the reference. Up to four later evidenced actions can join the first correction. Reference and correction share a `unit_id`. Only explicit feedback pairs have this batching constraint.

**Policy.** Unperturbed episodes supply the rest of the control targets. First-phase quotas are 160 each for approach, grasp, transfer and multi-stage turns. Second-phase quotas are 288, 288, 288 and 544. Explicit `skill` labels take priority over heuristics based on progress, held objects and gripper direction. Policy and feedback targets are limited to the first 40 turns. Their full preceding context is retained.

### SFT cleaning and review

The default 22% review fraction is an approximation for new data. With 51,045 primary answers it would produce 65,442 total answers. Use `--answers 65536` for a fixed target and `--strict` on visual selection and packing to reject shortfalls. Matching this budget alone cannot recover the original assignments.

`sft.select(rows, seed=42, review_fraction=0.22)` compiles successful replays from one or more sources. Use a stable source label such as `TurboRUA` or `SPAR` and suite labels `Spatial`, `Object`, `Goal` and `Long`. Native LIBERO suite names are mapped to these display names. When the source supplies a `source_kind`, only `teacher` and `expert` are accepted. Check provenance before importing any unlabeled source.

**Physical evidence.** A proposed failed grasp must be followed by a measured reopening of at least 1 cm and another close within 12 turns. The original approach must be within 5 cm horizontally of the target and within 7 cm of the retry location. A retry must acquire a unique target, then retain it through a lift of at least 2 cm before release. An initial successful lift, a competing held object or intervening task progress invalidates the event. The failed interval stays visible as history. The verified corrections start at reopening and end on the observed lift. Missing physical evidence leaves these turns unclassified.

**Duplicate decisions.** The selector hashes the task, prior commands, camera digests and measured states at each decision. Where several trajectories reach the same decision prefix, the selector keeps one complete action and favors a verified correction. Later distinct continuations remain eligible. An exact duplicate therefore contributes no extra supervised answers.

**Reviews.** Unique corrective turns receive first priority. Additional candidates include Long targets and turns next to simultaneous translation and wrist rotation of at least 0.1 rad. A positive review fraction targets the share of reviews in the final stream. Recovery coverage can raise the share and a limited candidate pool can reduce it. Use `--review-fraction 0` to disable reviews or `--answers N` to require an exact total including all primary targets and eligible corrections. The latter fails when the budget cannot be met.

**Phases and windows.** Primary trajectories are assigned by source and Long status. Relative phase lengths are 1/4, 3/8 and 3/8. The allocation favors Long shares of 25%, 40% and 55% when the source mix permits. Whole trajectory units and the available task distribution determine realized counts. Reviews enter a later phase than their source. For an unknown or oversized encoded length, windows supervise at most 40 new turns each, with up to 44 turns of total context. A supplied `tokens` count at or below 32,768 permits a single full window. The downstream tokenizer still checks the actual encoded length.

### Audit boundaries

The selectable corpora depend on the supplied trajectories and recorded physics. The seed controls procedural generation and tie breaking. Selection operates on supplied replays and uses no precomputed sample list. The procedural test covers label arithmetic, repeated prefixes, image hashes, window boundaries, paired feedback, overlap exclusions and review priorities. For a new dataset, inspect the per-suite and per-source proportions, retry labels and camera alignment before training.
