"""Match local training data and the published policy against the source release."""

import argparse
import hashlib
import json
from pathlib import Path

TRAINING = json.loads(Path(__file__).with_name("training_manifest.json").read_bytes())
MODEL = json.loads(Path(__file__).with_name("model_manifest.json").read_bytes())
# Offline imports can also use the first manifest. The training tensors are identical.
ORIGINAL_MANIFEST = "0c1dd161d9bcdedf8c6318fabd2a95755a74eb58094104301b5f700e8cf26281"


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for buf in iter(lambda: fp.read(4 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def check_destination(folder, *, model=False):
    """The Hub leaves files outside a selective download in the destination."""
    if any((folder / name).exists() for name in ("outcomes", "verification")):
        raise ValueError("Unrelated results in the destination. Choose a fresh snapshot directory.")
    card = folder / "README.md"
    if not model and card.exists():
        if sha(card) != "950d10d45c5c7b7a814bad5db417a05208a48ac81d446bed7024140b7f31978f":
            raise ValueError("Unrelated data card. Choose a fresh snapshot directory.")


def check_snapshot(folder, *, model=False):
    """Lock the complete file index, including card assets outside the training inputs."""
    expected = (
        "9a544e30a0cec9d766acdc6c4762a57c2af9c2ccdec75df9d93ea9010e713a24"
        if model
        else "57ddff3f2496c24844f3760f214d187319efcbe1f6627d58d42814877797da49"
    )
    check_destination(folder, model=model)
    if sha(folder / "SHA256SUMS") != expected:
        raise ValueError("Unexpected download index. Choose a fresh snapshot directory.")
    if not model and sha(folder / "manifest.json") != TRAINING["manifest.json"]:
        raise ValueError("Expected the current training manifest")


def check_digest(name, digest):
    expected = TRAINING[name]
    if digest == expected or (name == "manifest.json" and digest == ORIGINAL_MANIFEST):
        return
    raise ValueError(f"Unexpected release data in {name}")


def check_data(folder, *, metadata_only=False):
    """Check only the files needed for training against the source-controlled lock."""
    count = 0
    for name in TRAINING:
        if metadata_only and name.endswith(".tar"):
            continue
        check_digest(name, sha(folder / name))
        count += 1
    return dict(verified_files=count, image_archives_checked=not metadata_only)


def check_policy(folder):
    """Check the public model against the committed hashes before reading its weights."""
    from eval.verify_model import manifest, verify

    expected = MODEL
    actual = manifest(folder)
    for name, digest in expected.items():
        if actual.get(name) != digest:
            raise ValueError(f"RunUp-4B expects a different {name}")
    return verify(folder, expected["model.safetensors"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path)
    p.add_argument("--metadata-only", action="store_true", help="Skip the 27 tar shards")
    p.add_argument("--visual-model", type=Path, help="RunUp-4B")
    p.add_argument("--downloaded", action="store_true", help="Require the pinned Hub file index")
    args = p.parse_args()
    if not (args.dataset or args.visual_model):
        p.error("Supply a dataset or a model directory")
    if args.metadata_only and not args.dataset:
        p.error("--metadata-only requires --dataset")
    report = {}
    try:
        if args.dataset:
            if args.downloaded:
                check_snapshot(args.dataset)
            report["dataset"] = check_data(args.dataset, metadata_only=args.metadata_only)
        if args.visual_model:
            if args.downloaded:
                check_snapshot(args.visual_model, model=True)
            report["RunUp-4B"] = check_policy(args.visual_model)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        p.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
