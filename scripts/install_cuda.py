"""Install the pinned CUDA compiler and headers in a new user directory on Linux x86_64."""

import argparse
import hashlib
import json
import platform
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

URL = "https://developer.download.nvidia.com/compute/cuda/redist/"
INDEX = "redistrib_13.0.2.json"
SHA256 = "fce66717a81c510ffeb89ecc3e79849ab34af3b80139f750876d9033e31d71c2"
PACKAGES = (
    "cuda_nvcc",
    "cuda_crt",
    "cuda_cudart",
    "cuda_cccl",
    "cuda_cuobjdump",
    "cuda_nvdisasm",
    "cuda_cupti",
    "cuda_nvtx",
    "cuda_profiler_api",
    "cuda_nvprune",
    "libnvvm",
)


def download(directory, name, expected):
    target = directory / Path(name).name
    subprocess.run(["curl", "-fsSL", "--retry", "4", "--output", str(target), URL + name], check=True)
    digest = hashlib.sha256()
    with target.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {name}")
    return target


def install(destination):
    if (platform.system(), platform.machine()) != ("Linux", "x86_64"):
        raise RuntimeError("CUDA 13.0.2 installer requires Linux x86_64")
    destination = destination.expanduser().absolute()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Choose an unused directory: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        workspace = Path(tmp)
        prefix = workspace / "cuda"
        prefix.mkdir()
        index = json.loads(download(workspace, INDEX, SHA256).read_bytes())

        def fetch(key):
            dep = index[key]["linux-x86_64"]
            return download(workspace, dep["relative_path"], dep["sha256"])

        with ThreadPoolExecutor(max_workers=6) as pool:
            for archive in pool.map(fetch, PACKAGES):
                print(f"Verified {archive.name}", flush=True)
                subprocess.run(
                    ["tar", "xf", str(archive), "--strip-components=1", "-C", str(prefix)], check=True
                )
        if not (prefix / "lib64").exists():
            (prefix / "lib64").symlink_to("lib")
        subprocess.run([str(prefix / "bin/nvcc"), "--version"], check=True)
        prefix.rename(destination)
    print(f"CUDA toolkit installed at {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    install(parser.parse_args().destination)
