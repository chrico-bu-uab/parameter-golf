#!/usr/bin/env python3
"""Fail-closed remote entrypoint for the registered Parsimonia discovery pair."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys


REMOTE_ROOT = Path("/workspace/job")
MANIFEST = REMOTE_ROOT / "runpod/parsimonia-discovery-1337/remote-input-manifest.json"
RUN_CONFIG = REMOTE_ROOT / "runpod/parsimonia-discovery-1337/run-config.json"
RUNNER = REMOTE_ROOT / "scripts/train_parsimonia_checkpoints.py"
WHEEL_ROOT = REMOTE_ROOT / "runpod/parsimonia-discovery-1337/wheels"
OFFLINE_WHEELS = (
    WHEEL_ROOT / "numpy-2.4.3-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
    WHEEL_ROOT / "sentencepiece-0.2.1-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
)
EXPECTED_GPU = "NVIDIA GeForce RTX 3090"
EXPECTED_TORCH_VERSION = "2.9.1"
EXPECTED_TORCH_CUDA = "12.8"
MINIMUM_VRAM_BYTES = 23 * 1024**3
MINIMUM_FREE_DISK_BYTES = 8 * 1024**3

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest() -> list[dict]:
    value = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if set(value) != {"schema_version", "files"} or value["schema_version"] != 1:
        raise RuntimeError("remote input manifest schema mismatch")
    if not isinstance(value["files"], list) or not value["files"]:
        raise RuntimeError("remote input manifest must contain files")
    seen: set[str] = set()
    for index, item in enumerate(value["files"]):
        if not isinstance(item, dict) or set(item) != {"path", "sha256", "bytes"}:
            raise RuntimeError(f"remote input manifest entry {index} is malformed")
        text = item["path"]
        relative = PurePosixPath(text)
        if (
            not isinstance(text, str)
            or relative.is_absolute()
            or text != relative.as_posix()
            or any(part in {"", ".", ".."} for part in relative.parts)
        ):
            raise RuntimeError(f"remote input path {index} is unsafe")
        if "fineweb_val_" in relative.name:
            raise RuntimeError("validation shard is forbidden")
        if text in seen:
            raise RuntimeError("duplicate remote input path")
        path = REMOTE_ROOT.joinpath(*relative.parts)
        if path.is_symlink() or not path.is_file():
            raise RuntimeError(f"remote input is missing or not a regular file: {text}")
        if path.stat().st_size != item["bytes"] or sha256_file(path) != item["sha256"]:
            raise RuntimeError(f"remote input digest mismatch: {text}")
        seen.add(text)
    return value["files"]


def verify_gpu() -> None:
    import torch

    if torch.__version__.split("+", 1)[0] != EXPECTED_TORCH_VERSION:
        raise RuntimeError("immutable image has an unexpected PyTorch version")
    if torch.version.cuda != EXPECTED_TORCH_CUDA:
        raise RuntimeError("immutable image has an unexpected PyTorch CUDA build")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("exactly one CUDA GPU is required")
    name = torch.cuda.get_device_name(0)
    properties = torch.cuda.get_device_properties(0)
    if name != EXPECTED_GPU:
        raise RuntimeError(f"unexpected CUDA device: {name}")
    if properties.total_memory < MINIMUM_VRAM_BYTES:
        raise RuntimeError("CUDA device has less than the registered VRAM minimum")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    probe = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True,
        check=False,
        text=True,
        timeout=30,
    )
    if probe.returncode != 0 or len(probe.stdout.strip().splitlines()) != 1:
        raise RuntimeError("nvidia-smi identity probe failed")
    reported_name, separator, reported_memory = probe.stdout.strip().partition(",")
    if separator != "," or reported_name.strip() != EXPECTED_GPU:
        raise RuntimeError("nvidia-smi GPU identity mismatch")
    if int(reported_memory.strip()) * 1024**2 < MINIMUM_VRAM_BYTES:
        raise RuntimeError("nvidia-smi VRAM identity mismatch")


def install_offline_dependencies() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-index",
            "--no-deps",
            "--disable-pip-version-check",
            "--no-cache-dir",
            "--break-system-packages",
            "--force-reinstall",
            *(str(path) for path in OFFLINE_WHEELS),
        ],
        capture_output=True,
        check=False,
        text=True,
        timeout=180,
    )
    if result.returncode != 0:
        detail = (result.stderr.strip() or result.stdout.strip())[-4096:]
        raise RuntimeError(
            "offline dependency installation failed "
            f"with status {result.returncode} under Python {sys.version.split()[0]}: {detail}"
        )


def main() -> int:
    load_manifest()
    if shutil.disk_usage(REMOTE_ROOT).free < MINIMUM_FREE_DISK_BYTES:
        raise RuntimeError("container disk lacks the registered 8 GiB free-space reserve")
    install_offline_dependencies()
    if shutil.disk_usage(REMOTE_ROOT).free < MINIMUM_FREE_DISK_BYTES:
        raise RuntimeError("offline dependencies consumed the registered free-space reserve")
    verify_gpu()
    import numpy
    import sentencepiece

    if numpy.__version__ != "2.4.3" or sentencepiece.__version__ != "0.2.1":
        raise RuntimeError("offline dependency version mismatch")

    result = subprocess.run(
        [sys.executable, str(RUNNER), "pair", "--config", str(RUN_CONFIG)],
        cwd=REMOTE_ROOT,
        check=False,
    )
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
