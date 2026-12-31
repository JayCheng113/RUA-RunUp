"""Audit local CUDA binaries and optionally compare packed BF16 kernels with FP32 math.

Run from the repository root through bash scripts/train_python.sh -B scripts/check_native.py.
Add --gpu 0 to exercise one device. No model, dataset or optimizer is used.
"""

import argparse
import hashlib
import importlib
import importlib.util
import json
import os
import sys
from pathlib import Path

DRIVER = ("libcuda.so", "libnvidia-", "libnvcuvid.so")
NATIVE = (
    "libtorch",
    "libc10",
    "libcu",
    "libnccl",
    "libnvrtc",
    "libnvjitlink",
    "libnvshmem",
    "libnvtools",
    "flash_attn_2_cuda.",
    "causal_conv1d_cuda.",
)
PACKAGES = ("torch", "flash_attn_2_cuda", "causal_conv1d_cuda", "flash_attn", "causal_conv1d")


def local_file(filename, root):
    path = Path(filename).resolve(strict=True)
    if not path.is_relative_to(root):
        raise RuntimeError(f"Unexpected module or library outside training environment: {path}")
    return path


def mapped_libraries(root):
    drivers, libs = set(), set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) != 6 or not fields[5].startswith("/"):
            continue
        path = Path(fields[5])
        name = path.name.lower()
        if ".so" not in name:
            continue
        if name.startswith(DRIVER):
            drivers.add(path.name)
        elif name.startswith(NATIVE):
            libs.add(str(local_file(path, root).relative_to(root)))
    return {"driver_exemptions": sorted(drivers), "environment_libraries": sorted(libs)}


def inspect_modules(root):
    # Reject shadowed modules before importing the extension code. Load torch first
    # so its runtime libraries are available to the two native extensions.
    paths = {}
    for name in PACKAGES:
        spec = importlib.util.find_spec(name)
        if not spec or not spec.origin:
            raise RuntimeError(f"Missing module {name}")
        paths[name] = local_file(spec.origin, root)
    for name, path in paths.items():
        mod = importlib.import_module(name)
        if local_file(mod.__file__, root) != path:
            raise RuntimeError(f"Module changed during import: {name}")
    paths["torch._C"] = local_file(importlib.import_module("torch._C").__file__, root)
    report = {}
    for name, path in paths.items():
        digest = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(4194304), b""):
                digest.update(block)
        report[name] = dict(path=str(path.relative_to(root)), sha256=digest.hexdigest())
    return report


def smoke():
    import torch
    import torch.nn.functional as F
    from causal_conv1d import causal_conv1d_fn
    from flash_attn import flash_attn_varlen_func

    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("One BF16-capable CUDA device required")
    torch.manual_seed(20261204)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    def sample(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    def compare(fn, ref, args):
        inputs = [x.detach().float().requires_grad_(True) for x in args]
        actual, expected = fn(*args), ref(*inputs)
        if actual.shape != expected.shape or actual.dtype != torch.bfloat16:
            raise RuntimeError("Unexpected kernel output shape or dtype")
        grad = torch.randn_like(actual)
        observed = torch.autograd.grad(actual, args, grad)
        target = torch.autograd.grad(expected, inputs, grad.float())
        errors = {}
        for n, (value, truth) in enumerate(zip([actual, *observed], [expected, *target], strict=True)):
            delta = value.detach().float() - truth.detach()
            ratio = (delta.norm() / truth.detach().norm()).item()
            if not 0 <= ratio <= 0.03:
                raise RuntimeError(f"Relative L2 error at output/gradient {n} = {ratio}")
            torch.testing.assert_close(value.detach().float(), truth.detach(), atol=0.08, rtol=0.05)
            errors["output" if n == 0 else f"gradient_{n}"] = dict(
                relative_l2=ratio, max_abs=delta.abs().max().item()
            )
        return errors

    lengths = [17, 31]
    offsets = torch.tensor([0, 17, 48], device="cuda", dtype=torch.int32)

    def packed(q, k, v):
        return flash_attn_varlen_func(q, k, v, offsets, offsets, 31, 31, dropout_p=0.0, causal=True)

    def reference(q, k, v):
        episodes = []
        for chunk in zip(*(x.split(lengths) for x in (q, k, v)), strict=True):
            query, key, value = (x.transpose(0, 1) for x in chunk)
            scores = (query @ key.transpose(-1, -2)) / query.size(-1) ** 0.5
            mask = torch.ones_like(scores, dtype=torch.bool).triu(1)
            probs = scores.masked_fill(mask, -torch.inf).softmax(-1)
            episodes.append((probs @ value).transpose(0, 1))
        return torch.cat(episodes)

    tensors = [sample(48, 2, 64) for _ in range(3)]
    attn = compare(packed, reference, tensors)
    with torch.no_grad():
        original = packed(*tensors)
        for start, end, other in [(0, 17, slice(17, 48)), (17, 48, slice(0, 17))]:
            changed = [x.clone() for x in tensors]
            for x in changed:
                x[start:end].neg_()
            torch.testing.assert_close(packed(*changed)[other], original[other], atol=0, rtol=0)

    def conv_ref(x, w):
        return F.silu(F.conv1d(F.pad(x, (3, 0)), w.unsqueeze(1), groups=x.shape[1]))

    conv = compare(
        lambda x, w: causal_conv1d_fn(x, w, activation="silu"),
        conv_ref,
        [sample(2, 32, 49), sample(32, 4)],
    )
    torch.cuda.synchronize()
    return dict(
        device=torch.cuda.get_device_name(),
        flash_varlen=attn,
        isolated_episodes=True,
        causal_conv1d=conv,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, help="One physical CUDA index for synthetic comparisons")
    args = parser.parse_args()
    if args.gpu is not None:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if args.gpu < 0 or (visible is not None and str(args.gpu) not in visible.split(",")):
            parser.error("Choose a valid, visible GPU")
    os.environ["CUDA_VISIBLE_DEVICES"] = "" if args.gpu is None else str(args.gpu)
    if not os.environ.get("VIRTUAL_ENV") or sys.prefix == sys.base_prefix:
        parser.error("Run through scripts/train_python.sh in the reference training environment")
    root = Path(os.environ["VIRTUAL_ENV"]).resolve()
    if Path(sys.prefix).resolve() != root or os.environ.get("RUNUP_TRAIN_PROFILE") != "training":
        parser.error("Expected the training profile and its Python interpreter")
    report = dict(modules=inspect_modules(root))
    mapped_libraries(root)
    if args.gpu is not None:
        report["gpu"] = smoke()
    report.update(mapped_libraries(root))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
