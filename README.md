<p align="center">
  <a href="#training-cost-and-libero-success"><picture>
    <source media="(max-width: 700px)" srcset="./.github/assets/overview-mobile.svg">
    <img src="./.github/assets/overview.svg" width="100%" alt="RUA-RunUp — Supervised training on eight A100 GPUs. RunUp-4B reached 87.15% LIBERO success with 10.69 A100 GPU-hours. View training costs and scores for 17 models.">
  </picture></a>
</p>

<p align="center">
  <strong>Zhan Cheng</strong><sup>1,2</sup>, <strong>Tong Zheng</strong><sup>3</sup>, <strong>Zhenhailong Wang</strong><sup>2,†</sup><br>
  <sup>1</sup> Microsoft &nbsp;·&nbsp; <sup>2</sup> Westlake University &nbsp;·&nbsp; <sup>3</sup> University of Chinese Academy of Sciences<br>
  <sup>†</sup> Corresponding author
</p>

<p align="center">
<a href="https://huggingface.co/zcheng256/RunUp-4B"><img src="./.github/assets/link-model.svg" width="82" alt="Model"></a>
<a href="https://huggingface.co/datasets/zcheng256/RunUp-4B-Data"><img src="./.github/assets/link-data.svg" width="90" alt="Dataset"></a>
<a href="https://huggingface.co/datasets/zcheng256/runup-4b-libero-eval-results"><img src="./.github/assets/link-eval.svg" width="109" alt="Evaluation"></a>
</p>

<p align="center">
<a href="https://leaderboard.ieai.cc/model/rehearse-4b/"><img src="https://raw.githubusercontent.com/Littleor/RUA-Leaderboards/badges/libero/rehearse-4b.svg" alt="RunUp-4B on the RUA Leaderboard (overall)"></a>
<a href="https://leaderboard.ieai.cc/?size=4B#board"><img src="https://raw.githubusercontent.com/Littleor/RUA-Leaderboards/badges/libero/rehearse-4b/size.svg" alt="RunUp-4B on the RUA Leaderboard (4B models)"></a>
</p>

<div align="center">

[Drawer demo](https://huggingface.co/zcheng256/RunUp-4B/resolve/main/assets/drawer.mp4) · [Quick start](#getting-started) · [Training record](dataset/records/training.csv) · [Blog](https://zhlwavelab.com/blogs/rua-runup/index.html)

</div>

**RunUp-4B** succeeded in **1,743 of 2,000 LIBERO episodes (87.15%)** with greedy decoding and thinking disabled. We trained [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) on eight A100 GPUs using supervised learning throughout. The three stages took **10.69 A100 GPU-hours** of training updates.

| Spatial | Object | Goal | Long | Overall |
|---:|---:|---:|---:|---:|
| 444 / 500 | 494 / 500 | 434 / 500 | 371 / 500 | **1,743 / 2,000** |
| 88.8% | 98.8% | 86.8% | 74.2% | **87.15%** |

On a single A100, RunUp-4B averaged **0.692 seconds per decision** with vLLM and no additional policy-specific inference optimizations. We [timed 320 decisions](eval/README.md#single-gpu-latency-and-drawer-demo) from prepared observations through command parsing, one request at a time. We restored the recorded dialogue between requests. The [closed-loop run](https://huggingface.co/datasets/zcheng256/runup-4b-libero-eval-results) used up to 24 concurrent episodes per GPU and averaged 1.64 seconds per request including queueing.

## What should a robot practice first?

In 32 language updates, the model practices relative motion, gripper control and recalling a waypoint after intervening actions. In 64 visual updates it learns to connect actions to their visible effects and respond to a failed grasp. The two stages take about eight minutes together.

The next 72 minutes cover multi-turn demonstrations from TurboRUA and SPAR. Within each full pass, the share of supervised answers from Long tasks rises from 25% to about 40% and then 55%. We repeat the 1,024-update schedule twice and train on its first 512 updates once more. [Training examples and batch order](dataset/)

<picture>
  <source media="(max-width: 650px)" srcset="./.github/assets/curriculum-mobile.png">
  <img src="./.github/assets/curriculum.png" alt="The RunUp curriculum. Language mid-training teaches relative motion in 32 updates. Visual mid-training uses 64 updates to connect observations to actions. Curriculum SFT uses 3,577 demonstrations over 2,560 updates.">
</picture>

<details>
<summary><strong>How do we teach a robot to recover from a missed grasp?</strong></summary>

In this SPAR demonstration, the gripper closes beside the soup can on turn 7. We keep the miss in the conversation so the model can see what went wrong. The loss skips the failed action and scores the correction on turns 8–12. A second pass focuses on those five decisions.

![A missed grasp on turn 7 leaves a 0.4 cm finger gap. The gripper realigns on turn 10 and lifts the can by 7.07 cm on turn 12.](.github/assets/recovery.png)

[How we select recovery turns](data_process/README.md#sft-cleaning-and-review) · [Training data and batch order](dataset/)

</details>

## Training cost and LIBERO success

The [2,656 training updates](dataset/README.md#training-record) took **10.69 A100 GPU-hours**. This excludes data preparation, feature caching and evaluation. In the [17-model comparison](.github/assets/pareto.svg), open circles mark budgets for entire runs. [Evaluation protocols and cost estimates](train/README.md#training-cost) vary across reports.

## Getting started

Use a source checkout. The [installation guide](scripts/) covers the CPU tools and the eight-GPU training and evaluation environments. From the repository root, run the following commands separately after setup.

```bash
# Evaluate the published checkpoint without preparing training data.
bash dataset/download.sh model
bash train/run_pipeline.sh eval --dry-run
bash train/run_pipeline.sh eval --execute

# Train from Qwen3.5-4B in a fresh workspace.
bash dataset/download.sh train
bash train/run_pipeline.sh train --dry-run
bash train/run_pipeline.sh train --execute
```

The [training data](https://huggingface.co/datasets/zcheng256/RunUp-4B-Data) include the selected demonstrations and their batch order. You can [recompute the score](eval/README.md#check-the-reported-results-without-running-a-simulator) independently with just the evaluation archive. Training and evaluation share LIBERO tasks. The [data guide](data_process/README.md#reset-and-image-overlap-in-the-released-course) explains the scene filters and how distinct resets can settle into similar configurations.

| Guide | What you can do |
|---|---|
| <a name="installation"></a>[Installation](scripts/) | Set up the CPU, training or simulation environment. |
| <a name="check-the-curriculum-on-cpu"></a>[Dataset](dataset/) | Download and verify RunUp-4B-Data and the original batch order. |
| [Data processing](data_process/) | Reproduce the released batches or prepare new examples. |
| <a name="training"></a>[Training](train/) | Run all three stages or resume a checkpoint. |
| <a name="evaluation"></a>[Evaluation](eval/) | Run LIBERO or recompute scores from published outcomes. |
| <a name="single-gpu-latency-and-drawer-demo"></a>[Inference](eval/README.md#single-gpu-latency-and-drawer-demo) | Measure single-GPU latency and record a demo. |
