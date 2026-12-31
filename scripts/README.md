# Installation

Run all commands from the repository root. For a fresh Linux host, follow [Clean CUDA build](#clean-cuda-build). The Python modules resolve the included configurations, chat template and simulator prompts relative to that checkout. Keep the checkout and its editable installation together.

## CPU environment

Use a POSIX shell, Bash and Python 3.10 or later. The default install adds NumPy, Pillow, Jinja2 and Hugging Face Tokenizers. All CPU install targets require `tokenizers==0.22.2`. The optional `sources` target adds HDF5 and Parquet support. CPU targets accept no extra arguments. The `dev` target also installs Ruff.

~~~bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install "huggingface_hub>=1,<2"
bash scripts/install.sh reference
export WORK_DIR="${WORK_DIR:-$PWD/../runup-work}"
export BASE_MODEL="${BASE_MODEL:-$WORK_DIR/models/Qwen3.5-4B}"
bash scripts/check.sh
~~~

The `reference` target installs the [four direct CPU dependencies](../train/configs/cpu-constraints.txt) at their tested versions and checks them. Use Python 3.12 for this environment. Use `bash scripts/install.sh data` to allow other supported versions of NumPy, Pillow and Jinja2. Install the importer and test tools in a separate environment with `bash scripts/install.sh dev` if needed.

The quick check uses no network after installation. Python assertions are part of the data and training checks. Run without `-O`. The `hf` CLI handles downloads. The [frozen curriculum guide](../dataset/README.md) covers the full dataset. To test only the tokenizer, use the following commands.

~~~bash
hf download Qwen/Qwen3.5-4B tokenizer.json \
  --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a \
  --local-dir "$BASE_MODEL"
python3 -B -m train.verify --tokenizer "$BASE_MODEL/tokenizer.json"
bash scripts/check.sh "$BASE_MODEL/tokenizer.json"
~~~

The [CI workflow](../.github/workflows/ci.yml) downloads only the pinned tokenizer on its Python 3.12 job, verifies the SHA-256 and tokenizers package version, and passes the real file into the three-stream preparation test. The check exercises language generation, visual and SFT selection, tokenization, batch planning, loss normalization and launcher previews on a small synthetic fixture. Training is never launched by CI.

Use `bash scripts/check.sh "$BASE_MODEL/tokenizer.json" --tensors` in an environment with compatible PyTorch and Transformers to also compare gradients on CPU. All generated check inputs reside in a temporary directory.

## Linux training and simulator node

The reference launcher uses one node with eight visible GPUs and NCCL. TurboRUA installs the simulator and inference environments. RUA-RunUp provides a separate installer for the training environment used by the published recipe. Read [TurboRUA installation](https://github.com/Littleor/TurboRUA/blob/742b00148a5af9113363fac0a7cffbd7c36c4d7a/docs/getting_started/installation.md) for supported drivers, compilers and host tools. Choose a writable absolute workspace outside the code checkout on a filesystem large enough for checkpoints, images and features.

~~~bash
export WORK_DIR="${WORK_DIR:-$PWD/../runup-work}"
export TURBORUA_ROOT="${TURBORUA_ROOT:-$WORK_DIR/repo}"
export BASE_MODEL="${BASE_MODEL:-$WORK_DIR/models/Qwen3.5-4B}"
export LIBERO_PYTHON="$WORK_DIR/envs/libero/bin/python"
export LIBERO_CONFIG_PATH="$WORK_DIR/envs/libero/etc/libero"
export LIBERO_MESA_DIR="$WORK_DIR/envs/mesa"
mkdir -p "$WORK_DIR"
git clone https://github.com/Littleor/TurboRUA.git "$TURBORUA_ROOT"
(
  cd "$TURBORUA_ROOT"
  git checkout --detach 742b00148a5af9113363fac0a7cffbd7c36c4d7a
  bash scripts/install.sh libero_run
)
~~~

The upstream installer downloads the base model and performs environment checks, including a simulator action. The bundled `third_party/TurboRUA` contains the training primitives and templates. The external checkout provides the simulator and patched verl. Keep it on the pinned revision.

~~~bash
python3 -I -B scripts/verify_upstream.py "$TURBORUA_ROOT"
~~~

The [source check](verify_upstream.py) validates the TurboRUA revision, local changes in the execution paths, and extra source files. It uses TurboRUA’s `checkout_verl.sh --check` to compare the installed verl checkout with its patch series offline. Training also verifies which copy of verl Python will load.

| Operation | Python environment |
|---|---|
| Language generation, sample selection, tokenization | CPU environment from `scripts/install.sh` |
| Raw demonstration import | Simulator Python with NumPy, Pillow, h5py and PyArrow |
| Replay and rendering | `$LIBERO_PYTHON` with CPU Mesa, MuJoCo and LIBERO |
| Feature extraction and supervised training | `$WORK_DIR/envs/runup-train/bin/python` with the patched verl source |
| Optional upstream SFT stack | `$WORK_DIR/envs/verl/bin/python` with `$WORK_DIR/envs/sft` first on the module path |
| Closed-loop evaluation | The evaluation script dispatches to `$WORK_DIR/envs/verl` and the simulator Python |

To add missing importer dependencies to the simulator environment, use its environment manager. For example, with `uv` available, run `uv pip install --python "$LIBERO_PYTHON" h5py pyarrow`. Verify that the simulator still imports LIBERO and robosuite. Avoid installing general-purpose model libraries over the versions pinned by the upstream environment.

### Verify the base checkpoint

The [reference manifest](../train/configs/base_model.json) pins the Qwen3.5-4B revision, both weight shards, the safetensors index, tokenizer and model configuration. Use an unmodified snapshot in a clean directory. If the upstream installer did not place the pinned weights in `BASE_MODEL`, use the Hugging Face CLI in a download environment to obtain the revision.

~~~bash
hf download Qwen/Qwen3.5-4B \
  --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a \
  --local-dir "$BASE_MODEL"
python3 -B -m train.verify --base "$BASE_MODEL"
~~~

Without arguments, `python3 -B -m train.verify` uses `BASE_MODEL` or the default workspace location. The verifier streams the weight files on CPU. It rejects a missing shard, extra model weights, a changed index or a digest mismatch. The vocabulary sidecars and stock template are checked when present. Each training or feature extraction command repeats verification once in the launcher before starting workers. Dry runs only print the selected verification mode.

For another compatible base, `--custom-base` skips the reference model digest check. Keep this flag across all stage invocations and resumes for that workspace. Use [`--init-model`](../train/README.md#a-single-stage) to select alternate initial weights for a fresh multimodal stage.

### Install the reference training environment

After `libero_run`, return to the **RUA-RunUp** checkout. Keep the CPU preparation environment active. The following command creates a separate environment for all four GPU stages. It requires Linux x86_64, `uv`, a C++ toolchain and CUDA 13.0 including `nvcc`. If you need a toolkit or want to exclude locally built extensions, start with the [clean build instructions](#clean-cuda-build). The checked-in [113 package pins](../train/configs/training-cu130.lock) include the PyTorch and torchvision CUDA 13.0 wheels, build tools and transitive dependencies.

~~~bash
export RUNUP_TRAIN_PROFILE=training
bash scripts/install.sh training
~~~

Use `bash scripts/install.sh training --dry-run` to preview the destination without creating it. The installer requests CPython 3.12.15 and refuses to overwrite a directory. For an existing installation, use `training-check`. To select another existing or new environment, export `RUNUP_TRAIN_ENV` as an absolute path before checking, installing and launching. The default path is `$WORK_DIR/envs/runup-train`. The scripts leave the shell's Python unchanged.

The installer builds FlashAttention and causal-conv1d against the installed PyTorch. The default FlashAttention build targets A100 (`TORCH_CUDA_ARCH_LIST=8.0`, `FLASH_ATTN_CUDA_ARCHS=80`, `MAX_JOBS=4` and `NVCC_THREADS=2`). The causal-conv1d build also compiles kernels for other architectures. Allow time and disk space for native compilation. The installer runs `uv pip check`, a strict package check, imports the training modules, checks the PyTorch CUDA build and converts a NumPy array to Arrow. A missing package, incompatible version or failed import stops the command. Check the installation again without rebuilding it as follows.

~~~bash
bash scripts/install.sh training-check
~~~

The default build checks the [three source hashes](../train/configs/native-sources.txt) before building FlashAttention, causal-conv1d and DeepSpeed. DeepSpeed's optional CUDA operators remain disabled at install time. Keep the training build cache separate from the inference runtime. They use different PyTorch versions. A compiler process can spend several minutes on a single translation unit without printing a new line.

For repeated installations, you may already have trusted FlashAttention 2.8.3 and causal-conv1d 1.7.0 wheels built against this exact PyTorch, CUDA, C++ ABI and Python stack. Point `RUNUP_KERNEL_WHEELS` at their absolute local directory before installation. In this mode the installer resolves these two packages exclusively from the supplied directory. The other dependencies still follow the same lock. No kernel binaries are distributed with this repository.

~~~bash
RUNUP_KERNEL_WHEELS=/absolute/path/to/wheels bash scripts/install.sh training
~~~

By default, installation and import checks hide all GPUs. On a node with an available GPU, run the following optional check to execute BF16 forward and backward passes for attention, causal convolution and gated delta rule. This does not load a model or update a checkpoint.

~~~bash
CUDA_VISIBLE_DEVICES=0 bash scripts/install.sh training-check --gpu-smoke
CUDA_VISIBLE_DEVICES=0 bash scripts/train_python.sh -B scripts/check_native.py --gpu 0
~~~

The second command checks the locations of imported extension modules and mapped CUDA libraries in the reference training environment. It compares BF16 packed attention and causal convolution, including input and weight gradients where applicable, to independent FP32 computations. It also perturbs each packed sequence and checks that the other sequence is unchanged. Run without `--gpu 0` for a module and library inventory only.

Prepare the [frozen curriculum](../dataset/README.md) with the CPU environment. Then validate the prepared tokens, masks, images and numerical loss reduction before launching any workers.

~~~bash
python3 -B -m train.audit --inputs
bash scripts/train_python.sh -B -m train.tensor_audit
~~~

Use NumPy 1.26.4 in the CPU environment and NumPy 2.2.6 with PyArrow 25.0.1 in the training environment. Mixing these stacks can break the NumPy-to-Arrow conversion.

### Optional upstream training environment

The [upstream training profile](../train/configs/runtime.json) uses a different PyTorch and DeepSpeed stack. The published training recipe uses the default `training` profile. For compatibility with an upstream SFT installation, verify its overlay separately.

~~~bash
(cd "$TURBORUA_ROOT" && bash examples/sft/install.sh)
bash scripts/install.sh upstream-check
~~~

Set `RUNUP_TRAIN_PROFILE=upstream` only for commands that should use the overlay. Every training launch records the interpreter, package versions, source identity, base checkpoint, update range and training seed in `$WORK_DIR/runs/provenance/`.

### Compare simulation and inference versions

Run each check with the corresponding Python interpreter from the repository root. The [runtime inventory](../train/configs/runtime.json) records the package versions observed for the two evaluation environments. The reference simulation environment used Python 3.10.22 and the inference environment used Python 3.12.15. A distribution such as LIBERO can be installed from source, so check its source revision as well as its package version.

~~~bash
"$LIBERO_PYTHON" -B -m train.verify --runtime simulation --strict
"$WORK_DIR/envs/verl/bin/python" -B -m train.verify --runtime inference --strict
~~~

## Storage layout

~~~text
$WORK_DIR/
  repo/                  Complete upstream checkout
  envs/                  Simulator, SFT, inference and Mesa
  models/Qwen3.5-4B/     Base checkpoint and tokenizer
  models/RunUp-4B/       Public RunUp-4B checkpoint for evaluation
  RunUp-4B-Data/         Training inputs and ordered plans
  raw/                   User-supplied inputs
  selected/              Dialogues selected for supervision
  data/language/         Ordered language targets
  data/export/           Multimodal JSONL and decoded RGB image store
  data/plans/            Token spans and per-update batch plans
  cache/tokens/          One unpadded tensor file per multimodal document
  cache/vision/          One shared frozen feature index and eight BF16 shards
  runs/                  Model checkpoints and optimizer state
  eval/                  Episode results and timing
~~~

Frozen features use 2 MiB per distinct image. Check the feature preview for the exact byte count before allocation. Keep source images read-only after preparation. The importer links local PNGs when the filesystem permits it and copies them otherwise.

## Clean CUDA build

Use this procedure to test the reference installation on a Linux x86_64 GPU node. Run the commands from the RUA-RunUp checkout in one Bash shell. The checks stop before optimization. The optional image pass uses a frozen encoder. The [evaluation guide](../eval/README.md) covers the simulator separately.

### Start with an empty workspace

Run this in a fresh shell within your allocation. Check the driver paths below before starting. If the cluster mounts its driver at a different location, adjust only those paths. Keep the GPU allocation provided by the scheduler.

The host supplies Linux, a CUDA 13-compatible NVIDIA driver, a C++ compiler and standard command-line tools including Bash, Git, curl, tar, xz and Python 3. A reference host used eight A100-SXM4-80GB GPUs, driver 580.178.04 and GCC 13.3.0. Choose an empty directory on a large local disk, separate from the checkout. Existing [dataset](../dataset/README.md) and [policy](../eval/README.md#check-a-downloaded-model) snapshots can remain on another volume.

~~~bash
set -euo pipefail
CLEAN="$(mktemp -d "$PWD/../runup-clean.XXXXXX")"
test -n "$CLEAN" && test -d "$CLEAN" || exit 1
export CLEAN
export WORK_DIR="$CLEAN/work" HOME="$CLEAN/home" TMPDIR="$CLEAN/tmp"
export TURBORUA_ROOT="$WORK_DIR/repo" BASE_MODEL="$WORK_DIR/models/Qwen3.5-4B"
mkdir -p "$HOME" "$TMPDIR" "$CLEAN/bin" "$WORK_DIR"
export PATH="$CLEAN/bin:/usr/local/nvidia/bin:/usr/bin:/bin"
export LD_LIBRARY_PATH="/usr/local/nvidia/lib:/usr/local/nvidia/lib64"
unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE CONDA_PREFIX VIRTUAL_ENV
unset RUNUP_INIT_MODEL RUNUP_TRAIN_ENV RUNUP_TRAIN_PROFILE RUNUP_KERNEL_WHEELS
unset UV_INDEX UV_INDEX_URL UV_FIND_LINKS UV_PROJECT_ENVIRONMENT
unset UV_PYTHON UV_PYTHON_PREFERENCE UV_MANAGED_PYTHON UV_NO_MANAGED_PYTHON UV_PYTHON_DOWNLOADS
unset UV_EXTRA_INDEX_URL UV_DEFAULT_INDEX UV_CONFIG_FILE UV_TARGET UV_PREFIX UV_SYSTEM_PYTHON
unset UV_CONSTRAINT UV_BUILD_CONSTRAINT UV_OVERRIDE UV_NO_BINARY_PACKAGE UV_NO_BUILD_PACKAGE
unset PIP_INDEX_URL PIP_EXTRA_INDEX_URL PIP_FIND_LINKS PIP_TARGET PIP_PREFIX PIP_CONSTRAINT
unset CUDA_HOME CPLUS_INCLUDE_PATH LOCAL_DIR VLLM_CACHE_ROOT FLASHINFER_WORKSPACE_BASE
unset HF_HUB_CACHE HF_DATASETS_CACHE HUGGINGFACE_HUB_CACHE TRANSFORMERS_CACHE TORCH_HOME
export UV_NO_CONFIG=1 UV_HTTP_TIMEOUT=240 UV_PYTHON_DOWNLOADS=automatic
unset CPATH C_INCLUDE_PATH LIBRARY_PATH LD_PRELOAD CUDA_PATH
export PIP_CONFIG_FILE=/dev/null PYTHONNOUSERSITE=1 UV_LINK_MODE=copy
export XDG_CACHE_HOME="$CLEAN/cache" HF_HOME="$CLEAN/cache/hf"
export UV_CACHE_DIR="$CLEAN/cache/uv" UV_PYTHON_INSTALL_DIR="$CLEAN/python"
export TORCH_EXTENSIONS_DIR="$CLEAN/cache/extensions" TRITON_CACHE_DIR="$CLEAN/cache/triton"
export CUDA_CACHE_PATH="$CLEAN/cache/cuda" TORCHINDUCTOR_CACHE_DIR="$CLEAN/cache/inductor"
nvidia-smi --query-gpu=name,driver_version --format=csv
~~~

The following bootstrap uses only Python's standard library to extract the pinned x86_64 executable from PyPI. All subsequent Python environments live under the new root.

~~~bash
python3 -I -S - <<'PY'
import hashlib, io, json, os, pathlib, urllib.request, zipfile

url = "https://pypi.org/pypi/uv/0.12.24/json"
with urllib.request.urlopen(url, timeout=60) as response:
    files = json.load(response)["urls"]
wheel = next(f for f in files if "manylinux" in f["filename"] and "x86_64" in f["filename"])
with urllib.request.urlopen(wheel["url"], timeout=120) as response:
    data = response.read()
if hashlib.sha256(data).hexdigest() != "e47005957dca320272ad68960b591b854b6bf0c3288368efb096d9ccd06b8404":
    raise ValueError("uv archive digest mismatch")
with zipfile.ZipFile(io.BytesIO(data)) as z:
    target = pathlib.Path(os.environ["CLEAN"]) / "bin/uv"
    target.write_bytes(z.read(next(k for k in z.namelist() if k.endswith("/uv"))))
    target.chmod(0o700)
PY
uv --version
uv venv --managed-python --seed --python 3.12.15 "$CLEAN/cpu"
source "$CLEAN/cpu/bin/activate"
python3 -m pip install "huggingface_hub>=1,<2"
bash scripts/install.sh reference
python3 -m pip check
~~~

### Install the two stacks separately

Keep `CUDA_HOME` unset for TurboRUA. Its inference environment supplies its own CUDA compiler. The install includes the Qwen base checkpoint, patched verl, the simulator and PyTorch 2.13.0+cu130. The inference build used 34 jobs and two compiler threads per job on a large node. Adjust these settings to the CPU and memory allocation.

~~~bash
git clone https://github.com/Littleor/TurboRUA.git "$TURBORUA_ROOT"
(
  cd "$TURBORUA_ROOT"
  git checkout --detach 742b00148a5af9113363fac0a7cffbd7c36c4d7a
  unset UV_NO_CONFIG UV_PYTHON_PREFERENCE
  export UV_CACHE_DIR="$WORK_DIR/cache/uv"
  export MAX_JOBS=4 NVCC_THREADS=2 CUDA_ARCH=8.0
  bash scripts/install.sh libero_run
)
python3 -B -m train.verify --base "$BASE_MODEL"
~~~

From the RUA-RunUp checkout, obtain CUDA 13.0.2 in a fresh directory. The [toolkit installer](install_cuda.py) checks the NVIDIA distribution manifest and all eleven component archives by SHA-256. It installs the compiler and development files under the given prefix, leaving the host driver and system toolkit untouched. PyTorch supplies its own CUDA runtime packages.

~~~bash
python3 -I scripts/install_cuda.py "$CLEAN/cuda"
export RUNUP_TRAIN_PROFILE=training
export CUDA_HOME="$CLEAN/cuda"
export PATH="$CUDA_HOME/bin:$PATH"
(
  export UV_CACHE_DIR="$CLEAN/cache/uv-training" UV_PYTHON_PREFERENCE=only-managed
  export CPLUS_INCLUDE_PATH="$WORK_DIR/envs/runup-train/lib/python3.12/site-packages/nvidia/cu13/include"
  export TORCH_CUDA_ARCH_LIST=8.0 FLASH_ATTN_CUDA_ARCHS=80
  export MAX_JOBS=4 NVCC_THREADS=2
  nvcc --version
  bash scripts/install.sh training 2>&1 | tee "$CLEAN/training-install.log"
)
~~~

The [native source lock](../train/configs/native-sources.txt) covers FlashAttention 2.8.3, causal-conv1d 1.7.0 and DeepSpeed 0.20.2. The default installer forces the two extensions to build locally. It installs the pinned PyTorch and torchvision wheels from the official CUDA 13.0 index before compiling. DeepSpeed uses `DS_BUILD_OPS=0`. This check covers the operators required by this recipe. Other optional DeepSpeed operators may still compile on first use.

Use a persistent job or shell for compilation. The reference training build used 36 jobs with two compiler threads each. Reduce the job count on smaller machines. FlashAttention compiles 73 objects for SM80. The causal-conv1d backward kernel compiles nine architectures even when `TORCH_CUDA_ARCH_LIST=8.0`. Build logs can stay quiet while the compiler is busy. A short interactive timeout can interrupt a working build. If a job is interrupted, choose a fresh environment directory with `RUNUP_TRAIN_ENV` and update the include path accordingly. The installer refuses to replace an existing environment.

### Check the result before training

~~~bash
bash scripts/check.sh "$BASE_MODEL/tokenizer.json"
bash scripts/install.sh training-check
~~~

For the optional checks below, use a free device within your allocation. These commands accept numeric GPU indices. On an unrestricted host, set `CHECK_GPU` explicitly to one free index. On a managed host, keep the inherited visibility list.

~~~bash
(
  allocation="${CUDA_VISIBLE_DEVICES-${CHECK_GPU-}}"
  card="${allocation%%,*}"
  [[ "$card" =~ ^[0-9]+$ ]] || { echo "Supply an allocated numeric GPU index" >&2; exit 1; }
  export CUDA_VISIBLE_DEVICES="$card"
  bash scripts/install.sh training-check --gpu-smoke
  bash scripts/train_python.sh -B scripts/check_native.py --gpu "$card"
)
~~~

The native check reports module paths relative to the virtual environment and hashes the extension files. On Linux it also checks the process memory map for Torch and CUDA libraries outside the environment, allowing driver libraries. The BF16 comparison uses packed causal attention on two sequences of 17 and 31 tokens and a width-four causal convolution. Each output and gradient must have relative L2 error at most 0.03 and satisfy elementwise tolerances of 0.08 absolute and 0.05 relative. Changing either sequence must leave the other sequence's output identical.

Set `DATASET` to the full local [RunUp-4B-Data](https://huggingface.co/datasets/zcheng256/RunUp-4B-Data) snapshot. Keep `WORK_DIR` from the first step. The [importer](../dataset/README.md) needs an unused data destination. Skip the import command if the workspace already contains a verified course.

~~~bash
python3 -m dataset.frozen --dataset "${DATASET:?Set the snapshot path}" \
  --work-dir "$WORK_DIR" --tokenizer "$BASE_MODEL/tokenizer.json" --workers 10
python3 -B -m train.audit --inputs
bash scripts/train_python.sh -B -m train.tensor_audit
~~~

The optional frozen image pass uses inference mode and needs about 216 GiB for the features alone. Run it with eight available GPUs in the allocation. The command inherits the device mask.

~~~bash
bash scripts/train_python.sh -B -c 'import torch, sys; sys.exit(0 if torch.cuda.device_count() == 8 else "Eight GPUs required")'
bash train/prepare_features.sh --execute
~~~

Unset `CUDA_HOME` in the evaluation shell so that TurboRUA selects its own compiler. See [LIBERO evaluation](../eval/README.md) for the full benchmark and optional case selections.
