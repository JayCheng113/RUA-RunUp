"""Check the pinned TurboRUA sources and the installed verl patch series offline."""

import argparse
import json
import os
import subprocess
from pathlib import Path

LOCK = Path(__file__).resolve().parents[1] / "train/configs/runtime.json"
SCOPES = (
    "turborua",
    "examples",
    "scripts/gpu_process_variables.sh",
    "3rdparty/patched_checkout.sh",
    "3rdparty/verl/UPSTREAM",
    "3rdparty/verl/scripts",
    "3rdparty/verl/patches",
)


def verify(root):
    root = Path(root).resolve(strict=True)
    revision = json.loads(LOCK.read_bytes())["turborua_revision"]
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    for var in ("VERL_CHANGE_IN_PROGRESS", "BASH_ENV", "ENV"):
        env.pop(var, None)
    env.update(GIT_OPTIONAL_LOCKS="0", GIT_NO_REPLACE_OBJECTS="1")

    def git(*args, cwd=root):
        return subprocess.check_output(["git", *args], cwd=cwd, env=env, text=True).strip()

    if Path(git("rev-parse", "--show-toplevel")).resolve() != root:
        raise ValueError("TURBORUA_ROOT must point to the root of a Git checkout")
    if git("rev-parse", "HEAD") != revision:
        raise ValueError(f"Expected TurboRUA revision {revision}")
    if git("diff", "--no-ext-diff", "--no-textconv", "--name-only", revision, "--", *SCOPES):
        raise ValueError("Local changes to TurboRUA sources or patches")
    for cwd, paths in ((root, SCOPES), (root / "3rdparty/verl/src", ("verl",))):
        other = git("ls-files", "--others", "-z", "--", *paths, cwd=cwd).split("\0")
        for path in other:
            if path.endswith((".py", ".so", ".patch", ".sh")):
                raise ValueError(f"Unexpected source file in checkout: {path}")
    # --check compares the base, ordered patch IDs and working tree without fetching.
    subprocess.run(
        ["bash", "3rdparty/verl/scripts/checkout_verl.sh", "--check"],
        cwd=root,
        env=env,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    return dict(
        turborua_revision=revision,
        verl_tree=git("rev-parse", "HEAD^{tree}", cwd=root / "3rdparty/verl/src"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    try:
        verify(args.root)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.error(f"Upstream check failed. Use the pinned checkout and its patched verl. {exc}")


if __name__ == "__main__":
    main()
