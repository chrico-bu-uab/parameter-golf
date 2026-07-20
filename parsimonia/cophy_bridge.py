"""Strict, explicit bridge to CoPhy's estimator implementation."""

from __future__ import annotations

import importlib.util
import hashlib
import inspect
import json
import re
import subprocess
from pathlib import Path


_FULL_SHA = re.compile(r"^[0-9a-f]{40}$")
_SIGNATURES = {
    "knn_dimension_mle": ("positions", "k"),
    "null_summary": ("null_values", "real_value"),
}
_FULL_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_methods_api(methods_path: Path, module_name: str) -> dict:
    spec = importlib.util.spec_from_file_location(module_name, methods_path)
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
    return _load_methods_api(methods_path, "parsimonia_registered_cophy")


def load_cophy_snapshot_api(
    methods_path: Path,
    methods_sha256: str,
    provenance_path: Path,
    provenance_sha256: str,
    git_ref: str,
) -> dict:
    """Load the exact registered CoPhy module from a tar-safe provenance record.

    Production RunPod payloads are not Git checkouts.  This path binds the same
    committed ``methods.py`` bytes without shipping or trusting ambient ``.git``.
    """

    methods = Path(methods_path)
    provenance_file = Path(provenance_path)
    if not methods.is_absolute() or not methods.is_file() or methods.is_symlink():
        raise ValueError("cophy_methods_path must be an absolute regular file")
    if not provenance_file.is_absolute() or not provenance_file.is_file() or provenance_file.is_symlink():
        raise ValueError("cophy_provenance_path must be an absolute regular file")
    if not _FULL_SHA.fullmatch(git_ref):
        raise ValueError("cophy_git_ref must be a full lowercase 40-character SHA")
    if not _FULL_SHA256.fullmatch(methods_sha256) or not _FULL_SHA256.fullmatch(provenance_sha256):
        raise ValueError("CoPhy snapshot hashes must be lowercase SHA-256 values")
    if _sha256(methods) != methods_sha256:
        raise ValueError("CoPhy methods SHA-256 mismatch")
    if _sha256(provenance_file) != provenance_sha256:
        raise ValueError("CoPhy provenance SHA-256 mismatch")
    provenance = json.loads(
        provenance_file.read_text(encoding="utf-8"),
        object_pairs_hook=lambda pairs: _object_no_duplicates(pairs),
    )
    if set(provenance) != {"schema_version", "repository", "commit", "files"}:
        raise ValueError("CoPhy provenance keys are not exact")
    if (
        provenance["schema_version"] != 1
        or provenance["repository"] != "CoPhy"
        or provenance["commit"] != git_ref
    ):
        raise ValueError("CoPhy provenance identity mismatch")
    expected_files = {
        "methods.py": {"sha256": methods_sha256, "bytes": methods.stat().st_size}
    }
    if provenance["files"] != expected_files:
        raise ValueError("CoPhy provenance file identity mismatch")
    return _load_methods_api(methods, "parsimonia_registered_cophy_snapshot")


def _object_no_duplicates(pairs: list[tuple[str, object]]) -> dict:
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"duplicate JSON key: {key}")
        value[key] = item
    return value
