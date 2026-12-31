# Attribution and source versions

The bundled [TurboRUA](TurboRUA) subset provides the supervised trainer, Qwen3.5 chat template and LIBERO prompts. The [separate TurboRUA installation](../scripts/README.md#linux-training-and-simulator-node) provides patched verl for training, the simulator and the inference backend.

| Project | Reference | Use |
|---|---|---|
| [TurboRUA](https://github.com/Littleor/TurboRUA/tree/742b00148a5af9113363fac0a7cffbd7c36c4d7a) | `742b00148a5af9113363fac0a7cffbd7c36c4d7a` | Prompt format, controller, case lists, simulator, inference backend |
| [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` | Base model and tokenizer |
| [TurboRUA-Data](https://huggingface.co/datasets/336labs/TurboRUA-Data/tree/b4026e5c9375eda6fbb2a76c4e8c2ae157038869) | `b4026e5c9375eda6fbb2a76c4e8c2ae157038869` | Teacher and expert annotations |
| [SPAR-CoSFT-Sim](https://huggingface.co/datasets/manyuan97/SPAR-CoSFT-Sim/tree/0dc523d2169d12942f64d3dd0b8bbe1c687eed3f) | `0dc523d2169d12942f64d3dd0b8bbe1c687eed3f` | LIBERO simulated demonstrations |
| [LIBERO-datasets](https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets/tree/e329580e402fb5f07ae3b1f18475fc3b63783b91) | `e329580e402fb5f07ae3b1f18475fc3b63783b91` | Demonstration resets and source scenes |
| [PEAR-27B](https://huggingface.co/mit-han-lab/Qwen3.8-27B-PEAR/tree/65176e435e5fa80a059ebfafaf8215e6ad00a83e) | `65176e435e5fa80a059ebfafaf8215e6ad00a83e` | Teacher used to generate the retained [visual source decisions](../dataset/README.md#visual-source-actions) |

The [evaluation manifest](../eval/configs/libero.json) pins the upstream files and the two case lists by digest. This checkout includes the project's recorded update metrics, timing samples and retained teacher commands. Download the original datasets, images, model weights and simulator assets from their respective sources.

## Training configuration

The bundled TurboRUA [configuration template](TurboRUA/turborua/sft/config.yaml) lists FSDP2, five epochs and a fallback seed of `42`. RunUp calls [zero2.py](TurboRUA/turborua/sft/zero2.py), which reads the template for settings such as weight decay (0.01) and gradient clipping (1.0). It uses [DeepSpeed ZeRO-2](TurboRUA/turborua/sft/zero2.json) with BF16 and one sequence-parallel group across eight GPUs.

The [language](../train/language.py) and [multimodal](../train/multimodal.py) adapters set the training and data seeds to `20261204` from the [RunUp recipe](../train/configs/recipe.json). The released schedule has 32 language updates, 64 visual updates and 2,560 robot SFT updates. For SFT, the [batch scheduler](../train/recipe.py) runs the 1,024-update plan twice and then repeats its first 512 updates for a total of 2.5 epochs.

## License scope and local changes

The [project license](../LICENSE) applies to the original RunUp code. The bundled TurboRUA subset retains its [upstream license](TurboRUA-LICENSE) and [attribution notice](TurboRUA-NOTICE).

The pinned [Qwen](https://huggingface.co/Qwen/Qwen3.5-4B/blob/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a/LICENSE) and [PEAR](https://huggingface.co/mit-han-lab/Qwen3.8-27B-PEAR/blob/65176e435e5fa80a059ebfafaf8215e6ad00a83e/LICENSE) repositories carry Apache 2.0 license files. The three source datasets in the table identify Apache 2.0 in their repository metadata. These declarations describe their respective releases. Check individual asset terms, attribution and redistribution conditions before distributing a derivative dataset. RunUp training uses the selected PEAR decisions and does not require downloading the teacher weights.
