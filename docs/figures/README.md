# Training cost and LIBERO success

[Source table](cost_performance.csv) · [Figure](../../.github/assets/pareto.svg) · [Training updates](../../dataset/records/training.csv)

The figure compares published operating points. Each point combines a LIBERO score and a training budget when one is available. The eight budgets have different accounting boundaries. The nine entries in the separate panel have no budget in this comparison. They do not enter the frontier calculation.

For RunUp-4B, sum the `seconds` column across all 2,656 updates, multiply by eight GPUs and divide by 3,600. This gives 10.6942 A100 GPU-hours. Teacher inference, simulation, feature caching and evaluation are outside this timing window. The [evaluation archive](https://huggingface.co/datasets/zcheng256/runup-4b-libero-eval-results/blob/9443c17a87922cbf25d8ce6c99e65bc3ba59a53c/results.jsonl) contains 1,743 successes across 2,000 starts.

The other scores follow a [fixed leaderboard snapshot](https://github.com/Littleor/RUA-Leaderboards/tree/473c078c12e1fec6f0a99c3cdb3d72839aa1ab78). The [PEAR-27B](https://arxiv.org/html/2611.18562v1) entry uses a published aggregate. For entries with episode records we use the unrounded fraction of successful starts. Evaluation protocols, including prompting and sampling, follow each submission.

## Budget sources

| Model | Published units | Scope used here |
|---|---:|---|
| [TurboRUA](https://arxiv.org/html/2612.21840v1) | 64 and 344 A100-hours | SFT alone and SFT plus 280 hours of RL |
| [Datum](https://arxiv.org/html/2612.35146v1) | 37.5 and 130.1 H100-equivalent hours | Replay generation and SFT, then the same costs plus 40 RL updates |
| [CaPtain](https://arxiv.org/html/2610.40799v1) | About 1,410 H100-hours | 120 hours of SFT plus 1,290 of RL including restarts. The authors report critic warm-up separately. |
| [PEAR-Go](https://arxiv.org/html/2612.29072v1) | 3,072 B200-hours | 768 + 768 + 1,536 across the three training stages |
| [PyRUA-Coder](https://arxiv.org/html/2612.17172v1) | About 12,000 H100-equivalent hours | Reported budget across tasks and stages |

We use peak dense BF16 throughput as a hardware proxy. We divide H100-equivalent hours by 0.3155, following the A800-to-H100 ratio in Datum and using the same nominal throughput for A800 and A100. For the B200 conversion we assume 2,250 and 312 TFLOP/s for B200 and A100, respectively. Multiply by 2,250 / 312. The converted hours do not predict measured wall time. The frontier retains points with a higher success rate than every point at a lower or equal budget. It includes the two whole-run estimates marked with open circles.

## Regenerate

From the repository root, use Python 3.10 or later. The script reads the table and checks RunUp's hours against the update log. It draws the standalone plot and verifies the numeric labels embedded in both README layouts.

```bash
python3 docs/figures/plot_cost_performance.py
python3 docs/figures/plot_cost_performance.py --check
```

To export the PNG as well, pass the path to a local headless Chromium executable, for example `--chromium /usr/bin/chromium`. Font rendering can vary by platform. If you change the table, update both header layouts before running the consistency check.
