"""Check model identity and runtime versions, optionally importing the training stack."""

import argparse
import json
import os
import platform
import re
import sys
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from .recipe import BASE, CONFIG, RANKS, SRC, WORK, cfg, check_model, load, match, sha

BASE_LOCK = CONFIG.with_name("base_model.json")
RUNTIME_LOCK = CONFIG.with_name("runtime.json")
INDEX = "model.safetensors.index.json"
OPTIONAL = {"chat_template.jinja", "merges.txt", "vocab.json"}
TRAINING_PROFILES = {"training", "upstream"}


def installed(package):
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def training_pins(record):
    pins = {}
    path = RUNTIME_LOCK.with_name(record["training_lock"])
    for line in path.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        if not re.fullmatch(r"[a-z0-9-]+==[a-z0-9.+]+", line):
            raise ValueError(f"Invalid training package pin {line!r}")
        name, val = line.split("==")
        if name in pins:
            raise ValueError(f"Duplicate training package {name}")
        pins[name] = val
    for name, val in (record["profiles"]["training"] | record["training_install_pins"]).items():
        if pins.get(name) != val:
            raise ValueError(f"Training lock differs from the recorded version of {name}")
    return pins


def runtime_report(profile, *, full=False):
    record = load(RUNTIME_LOCK)
    expected = dict(record["profiles"][profile])
    if full and profile == "training":
        expected = training_pins(record)
    if full and profile == "upstream":
        expected["tokenizers"] = record["profiles"]["data"]["tokenizers"]
    names = set(expected) | set(record["report_additional_packages"])
    versions = {name: installed(name) for name in sorted(names)}
    differences = {
        name: {"expected": v, "installed": versions[name]}
        for name, v in expected.items()
        if v != versions[name]
    }
    if profile in TRAINING_PROFILES:
        python = record["recorded_python"][profile]
        if python != platform.python_version():
            differences["python"] = {"expected": python, "installed": platform.python_version()}
    return dict(
        profile=profile,
        python=platform.python_version(),
        system=platform.system(),
        architecture=platform.machine(),
        packages=versions,
        differences=differences,
    )


def check_devices():
    """Fail before creating a run, including when a scheduler exposes too few GPUs."""
    import torch

    if torch.cuda.device_count() != RANKS:
        raise RuntimeError("Select exactly eight visible GPUs for the single-node training recipe")


def check_upstream():
    """Verify the pinned checkout and the module location workers will import."""
    from importlib.util import find_spec

    from scripts.verify_upstream import verify

    root = Path(os.environ.get("TURBORUA_ROOT") or WORK / "repo").resolve()
    info = verify(root)
    spec = find_spec("verl")
    package = root / "3rdparty/verl/src/verl"
    if spec is None or not spec.origin or Path(spec.origin).resolve().parent != package:
        raise RuntimeError("Use scripts/train_python.sh to load the verified verl checkout")
    return info


def gpu_smoke():
    """Exercise three training kernels with synthetic BF16 inputs on one explicit GPU."""
    import torch
    from causal_conv1d import causal_conv1d_fn
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    from flash_attn import flash_attn_func

    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Select one visible GPU with native BF16 support")
    torch.manual_seed(1)

    def sample(*shape):
        return torch.randn(*shape, device="cuda:0", dtype=torch.bfloat16, requires_grad=True)

    def check(result, *inputs):
        loss = result.float().square().mean()
        loss.backward()
        if not torch.isfinite(loss) or any(
            x.grad is None or not x.grad.isfinite().all() or not x.grad.any() for x in inputs
        ):
            raise RuntimeError("Nonfinite output or missing, nonfinite or zero gradient")
        return loss.item()

    q, k, v = (sample(1, 64, 2, 64) for _ in range(3))
    attention = check(flash_attn_func(q, k, v, causal=True), q, k, v)
    x, weight = sample(1, 32, 64), sample(32, 4)
    conv = check(causal_conv1d_fn(x, weight, activation="silu"), x, weight)
    q, k, v = (sample(1, 64, 2, 64) for _ in range(3))
    gates = torch.full((1, 64, 2), -0.5, device="cuda:0")
    output, _ = chunk_gated_delta_rule(q=q, k=k, v=v, g=gates, beta=-gates, use_qk_l2norm_in_kernel=True)
    delta = check(output, q, k, v)
    torch.cuda.synchronize()
    return dict(flash_attention=attention, causal_conv1d=conv, gated_delta_rule=delta)


def check_imports(profile, *, gpu=False):
    if gpu:
        if not re.fullmatch("[0-9]+", os.environ.get("CUDA_VISIBLE_DEVICES", "")):
            raise ValueError("Set CUDA_VISIBLE_DEVICES to one GPU index for --gpu-smoke")
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["HF_HUB_OFFLINE"] = "1"
    import numpy as np
    import pyarrow as pa
    import torch

    if pa.array(np.arange(3, dtype=np.int64)).to_pylist() != [0, 1, 2]:
        raise RuntimeError("PyArrow failed to read a NumPy array")
    expected = load(RUNTIME_LOCK)
    if torch.version.cuda != expected["recorded_cuda"][profile]:
        raise RuntimeError(f"Unexpected PyTorch CUDA runtime {torch.version.cuda!r}")
    if torch.__version__ != expected["profiles"][profile]["torch"]:
        raise RuntimeError(f"Imported PyTorch {torch.__version__} differs from the profile")
    modules = [
        "datasets",
        "fsspec",
        "torchvision",
        "triton",
        "accelerate",
        "deepspeed",
        "transformers",
        "liger_kernel",
        "flash_attn",
        "causal_conv1d",
        "fla",
        "turborua.sft.zero2",
    ]
    sys.path.insert(0, str(SRC))
    for module in modules:
        import_module(module)
    result = dict(cuda_build=torch.version.cuda, numpy_to_arrow=True, modules=modules)
    if gpu:
        if not sys.modules["turborua.sft.zero2"].modeling_qwen3_5.is_fast_path_available:
            raise RuntimeError("Qwen3.5 recurrent kernels unavailable")
        result["gpu_smoke"] = gpu_smoke()
    return result


def verify_tokenizer(path):
    """Validate both the public token vocabulary and the CPU encoding library."""
    lock = load(BASE_LOCK)
    match(path, lock["sha256"]["tokenizer.json"])
    expected = load(RUNTIME_LOCK)["profiles"]["data"]["tokenizers"]
    found = installed("tokenizers")
    if expected != found:
        raise ValueError(
            f"Tokenization requires tokenizers=={expected}, found {found!r}. Run bash scripts/install.sh"
        )
    return dict(
        repo_id=lock["repo_id"],
        revision=lock["revision"],
        tokenizer_sha256=lock["sha256"]["tokenizer.json"],
        tokenizers=found,
    )


def verify_base(folder, *, custom=False):
    """Stream every reference shard and verify the exact set used by Transformers."""
    folder = Path(folder)
    check_model(folder)
    if custom:
        return dict(
            mode="custom",
            config_sha256=sha(folder / "config.json"),
            tokenizer_sha256=sha(folder / "tokenizer.json"),
        )
    lock = load(BASE_LOCK)
    if lock["repo_id"] != cfg["base_model"]:
        raise ValueError(
            "The model manifest is for a different base. Use --custom-base for a nonreference model."
        )
    files = lock["sha256"]
    match(folder / INDEX, files[INDEX])
    expected = {name for name in files if name.endswith(".safetensors")}
    referenced = set(load(folder / INDEX)["weight_map"].values())
    present = {p.name for p in folder.glob("model*.safetensors")}
    if not expected or referenced != expected or present != expected:
        raise ValueError(
            "Unexpected base-model shards. Use a clean snapshot or pass --custom-base explicitly."
        )
    checked = []
    for name, digest in files.items():
        path = folder / name
        if name in OPTIONAL and not path.exists():
            continue
        if name != INDEX:
            match(path, digest)
        checked.append(name)
    return dict(
        mode="reference",
        repo_id=lock["repo_id"],
        revision=lock["revision"],
        manifest_sha256=sha(BASE_LOCK),
        verified_files=sorted(checked),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--tokenizer",
        type=Path,
        help="Check a tokenizers-compatible tokenizer.json and CPU package version",
    )
    source.add_argument("--base", type=Path, help="Local Qwen3.5-4B snapshot (default BASE_MODEL)")
    parser.add_argument(
        "--custom-base", action="store_true", help="Check local structure only for an alternate base"
    )
    parser.add_argument(
        "--runtime",
        choices=list(load(RUNTIME_LOCK)["profiles"]),
        help="Compare installed packages with a recorded profile",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail on version differences (automatic for training profiles)",
    )
    parser.add_argument("--imports", action="store_true", help="Check training imports with CUDA hidden")
    parser.add_argument(
        "--gpu-smoke",
        action="store_true",
        help="Also run tiny BF16 forward and backward checks on one explicitly selected GPU",
    )
    args = parser.parse_args(argv)
    training = args.runtime in TRAINING_PROFILES
    if (args.imports or args.gpu_smoke) and not training:
        parser.error("--imports and --gpu-smoke require --runtime training or upstream")
    if args.strict and not args.runtime:
        parser.error("--strict requires --runtime")
    if args.tokenizer and args.custom_base:
        parser.error("--tokenizer checks the public reference tokenizer only")
    report = {}
    if args.runtime:
        report["runtime"] = runtime_report(args.runtime, full=training)
        if (args.strict or training) and report["runtime"]["differences"]:
            print(json.dumps(report, indent=2))
            raise SystemExit(1)
        if args.imports or args.gpu_smoke:
            report["upstream"] = check_upstream()
            report["imports"] = check_imports(args.runtime, gpu=args.gpu_smoke)
    if args.tokenizer:
        report["tokenizer"] = verify_tokenizer(args.tokenizer.expanduser())
    elif args.base or args.custom_base or not args.runtime:
        report["base"] = verify_base((args.base or BASE).expanduser(), custom=args.custom_base)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
