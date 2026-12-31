"""Build an exclusion list of decoded RGB hashes from official LIBERO opening views."""

import argparse
import hashlib
import multiprocessing
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from eval.protocol import PANELS, panel

from .replay import _rgb, setup_mesa


def opening(case):
    environment, _, _ = setup_mesa()
    env = environment(*case)
    try:
        env._open_scene(render_initial=True)
        return tuple(hashlib.sha256(x.tobytes()).hexdigest() for x in _rgb(env))
    finally:
        env._close_scene()


def write_hashes(target, pairs, expected):
    unique = set()
    completed = 0
    for pair in pairs:
        if len(pair) != 2 or any(len(x) != 64 or len(bytes.fromhex(x)) != 32 for x in pair):
            raise ValueError("Both camera hashes must be available")
        completed += 1
        unique.update(pair)
    if completed != expected:
        raise ValueError(f"Received {completed} of {expected} expected opening pairs")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        path = Path(tmp) / "digests"
        path.write_text("".join(f"{digest}\n" for digest in sorted(unique)), encoding="ascii")
        os.link(path, target)
    return len(unique)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, required=True, help="New text file with one RGB hash per line"
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.workers <= 0:
        parser.error("Choose at least one worker")
    if args.output.exists():
        parser.error("The output file already exists")
    cases = panel(PANELS / "libero_all.json")
    if args.dry_run:
        print(f"Would render {len(cases)} starts and {2 * len(cases)} views.")
        return
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        size = write_hashes(args.output, pool.map(opening, cases, chunksize=4), len(cases))
    print(f"Recorded {size} unique RGB digests from {len(cases)} complete opening pairs.")


if __name__ == "__main__":
    main()
