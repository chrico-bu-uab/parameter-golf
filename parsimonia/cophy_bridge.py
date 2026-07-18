"""Strict, explicit bridge to CoPhy's estimator implementation."""

from __future__ import annotations

import importlib.util
import inspect
import re
import subprocess
from pathlib import Path


_FULL_SHA = re.compile(r"^[0-9a-f]{40}$")
_SIGNATURES = {
    "knn_dimension_mle": ("positions", "k"),
    "null_summary": ("null_values", "real_value"),
}


def _git(path: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(path), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def load_cophy_api(path: Path, git_ref: str, require_clean: bool) -> dict:
    root = Path(path)
    if not root.is_absolute() or not root.is_dir():
        raise ValueError("cophy_path must be an existing absolute directory")
    if not _FULL_SHA.fullmatch(git_ref):
        raise ValueError("cophy_git_ref must be a full lowercase 40-character SHA")
    actual_ref = _git(root, "rev-parse", "HEAD")
    if actual_ref != git_ref:
        raise ValueError(f"CoPhy HEAD mismatch: expected {git_ref}, got {actual_ref}")
    if require_clean and _git(root, "status", "--porcelain", "--untracked-files=all"):
        raise ValueError("CoPhy checkout must be clean")

    methods_path = root / "methods.py"
    if not methods_path.is_file():
        raise FileNotFoundError(f"missing CoPhy estimator module: {methods_path}")
    spec = importlib.util.spec_from_file_location("parsimonia_registered_cophy", methods_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {methods_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    api = {}
    for name, expected_parameters in _SIGNATURES.items():
        function = getattr(module, name, None)
        if function is None:
            raise AttributeError(f"CoPhy API missing {name}")
        actual_parameters = tuple(inspect.signature(function).parameters)
        if actual_parameters != expected_parameters:
            raise TypeError(
                f"CoPhy {name} signature mismatch: expected {expected_parameters}, "
                f"got {actual_parameters}"
            )
        api[name] = function
    return api
