#!/usr/bin/env python3
"""Smoke the exact AtlasBudget CoPhy dependency and snapshot bundle on Linux."""

from __future__ import annotations

import argparse
import hashlib
from importlib import metadata as importlib_metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from parsimonia.atlas import save_trace_archive
from parsimonia.cophy_bridge import load_cophy_snapshot_api


EXPECTED_PYTHON = "3.10.17"
EXPECTED_COPHY_REF = "df8a534752fe795d0b36b3ca81667750145480aa"
EXPECTED_METHODS_SHA256 = "10bb3c430ab67726583f9d329a1b0b8b8e8706b053a422e9f473a52de83cf37b"
PACKAGE_KEYS = {"distribution", "version", "filename", "sha256", "bytes", "origin"}
EXPECTED_PACKAGES = {
    "PyYAML": "6.0.3",
    "astropy": "5.3.4",
    "joblib": "1.5.3",
    "numpy": "1.26.4",
    "packaging": "26.2",
    "pyerfa": "2.0.1.5",
    "scikit-learn": "1.3.2",
    "scipy": "1.11.4",
    "sentencepiece": "0.2.1",
    "threadpoolctl": "3.6.0",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json_no_duplicates(path: Path) -> dict:
    def reject_duplicates(pairs: list[tuple[str, object]]) -> dict:
        value = {}
        for key, item in pairs:
            if key in value:
                raise ValueError(f"duplicate JSON key in {path}: {key}")
            value[key] = item
        return value

    value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=reject_duplicates)
    if not isinstance(value, dict):
        raise TypeError(f"JSON root must be an object: {path}")
    return value


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def validate_lock(lock_path: Path, wheel_root: Path) -> tuple[dict, ...]:
    lock = load_json_no_duplicates(lock_path)
    if set(lock) != {"schema_version", "python", "packages"}:
        raise ValueError("dependency lock keys are not exact")
    if lock["schema_version"] != 1 or lock["python"] != EXPECTED_PYTHON:
        raise ValueError("dependency lock runtime identity mismatch")
    if not isinstance(lock["packages"], list) or len(lock["packages"]) != 10:
        raise ValueError("dependency lock must contain exactly ten packages")
    versions = {}
    rows = []
    for row in lock["packages"]:
        if not isinstance(row, dict) or set(row) != PACKAGE_KEYS:
            raise ValueError("dependency lock package keys are not exact")
        distribution = row["distribution"]
        if distribution in versions:
            raise ValueError("dependency lock contains a duplicate distribution")
        wheel = wheel_root / row["filename"]
        if (
            wheel.is_symlink()
            or not wheel.is_file()
            or wheel.stat().st_size != row["bytes"]
            or sha256_file(wheel) != row["sha256"]
        ):
            raise ValueError(f"wheel identity mismatch: {row['filename']}")
        versions[distribution] = row["version"]
        rows.append(row)
    if versions != EXPECTED_PACKAGES:
        raise ValueError("dependency lock version set mismatch")
    return tuple(rows)


def verify_runtime(packages: tuple[dict, ...]) -> dict[str, str]:
    if sys.version.split()[0] != EXPECTED_PYTHON:
        raise RuntimeError("smoke requires exact CPython 3.10.17")
    if platform.system() != "Linux" or platform.machine() not in {"x86_64", "AMD64"}:
        raise RuntimeError("smoke requires Linux x86_64")
    versions = {}
    for row in packages:
        actual = importlib_metadata.version(row["distribution"])
        if actual != row["version"]:
            raise RuntimeError(f"installed version mismatch for {row['distribution']}")
        versions[row["distribution"]] = actual
    for module in (
        "numpy", "scipy", "sklearn", "astropy", "erfa", "yaml", "sentencepiece"
    ):
        __import__(module)
    return versions


def run_smoke(
    lock_path: Path,
    wheel_root: Path,
    methods_path: Path,
    provenance_path: Path,
    receipt_path: Path,
) -> dict:
    packages = validate_lock(lock_path, wheel_root)
    installed = verify_runtime(packages)
    if sha256_file(methods_path) != EXPECTED_METHODS_SHA256:
        raise ValueError("CoPhy methods snapshot SHA-256 mismatch")
    api = load_cophy_snapshot_api(
        methods_path,
        EXPECTED_METHODS_SHA256,
        provenance_path,
        sha256_file(provenance_path),
        EXPECTED_COPHY_REF,
    )
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; print('intentional-child-failure', file=sys.stderr); sys.exit(19)",
        ],
        capture_output=True,
        check=False,
        text=True,
    )
    if child.returncode != 19 or "intentional-child-failure" not in child.stderr:
        raise RuntimeError("intentional child failure logs were not recovered")

    analyzer = REPO_ROOT / "scripts/analyze_atlas_snapshot.py"
    startup = subprocess.run(
        [sys.executable, str(analyzer), "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        check=False,
        text=True,
        timeout=60,
    )
    if startup.returncode != 0 or "usage:" not in startup.stdout:
        detail = (startup.stderr.strip() or startup.stdout.strip())[-4096:]
        raise RuntimeError(f"snapshot analyzer startup failed: {detail}")

    import numpy as np

    with tempfile.TemporaryDirectory(prefix="atlasbudget-cophy-ci-") as directory:
        temporary = Path(directory)
        trace_path = temporary / "trace.npz"
        rng = np.random.default_rng(1337)
        save_trace_archive(
            trace_path,
            rng.normal(size=(4, 32, 8)).astype(np.float32),
            np.column_stack((
                np.arange(32, dtype=np.int64),
                np.zeros(32, dtype=np.int64),
            )),
            ["embedding", "block_00", "block_01", "readout"],
            {"schema_version": 1, "split_role": "training_probe_only"},
        )
        result_path = temporary / "analysis-result.json"
        config_path = temporary / "analysis-config.json"
        atomic_json(config_path, {
            "schema_version": 1,
            "trace_path": str(trace_path),
            "trace_sha256": sha256_file(trace_path),
            "output_path": str(result_path),
            "cophy_methods_path": str(methods_path),
            "cophy_methods_sha256": EXPECTED_METHODS_SHA256,
            "cophy_provenance_path": str(provenance_path),
            "cophy_provenance_sha256": sha256_file(provenance_path),
            "cophy_git_ref": EXPECTED_COPHY_REF,
            "k": 3,
            "n_null": 2,
            "seed": 1337,
        })
        completed = subprocess.run(
            [sys.executable, str(analyzer), "--config", str(config_path)],
            cwd=REPO_ROOT,
            capture_output=True,
            check=False,
            text=True,
            timeout=120,
        )
        if completed.returncode != 0:
            detail = (completed.stderr.strip() or completed.stdout.strip())[-4096:]
            raise RuntimeError(f"synthetic snapshot analysis failed: {detail}")
        result = load_json_no_duplicates(result_path)
        if (
            result.get("schema_version") != 1
            or result.get("n_layers") != 4
            or result.get("n_samples") != 32
            or result.get("cophy_git_ref") != EXPECTED_COPHY_REF
            or result.get("cophy_methods_sha256") != EXPECTED_METHODS_SHA256
        ):
            raise RuntimeError("synthetic snapshot analysis result identity mismatch")
        result_sha256 = sha256_file(result_path)

    receipt = {
        "schema_name": "atlasbudget.cophy_ci_smoke_receipt",
        "schema_version": 1,
        "status": "passed",
        "runtime": {
            "python": sys.version.split()[0],
            "system": platform.system(),
            "machine": platform.machine(),
        },
        "inputs": {
            "dependency_lock_sha256": sha256_file(lock_path),
            "cophy_methods_sha256": EXPECTED_METHODS_SHA256,
            "cophy_provenance_sha256": sha256_file(provenance_path),
            "cophy_git_ref": EXPECTED_COPHY_REF,
        },
        "installed_versions": installed,
        "checks": {
            "wheel_bytes_and_hashes": True,
            "installed_versions": True,
            "scientific_imports": True,
            "snapshot_api_signatures": set(api) == {"knn_dimension_mle", "null_summary"},
            "intentional_child_failure_logs_recovered": True,
            "analyzer_entrypoint_startup": True,
            "synthetic_atlas_analysis": True,
        },
        "synthetic_result_sha256": result_sha256,
    }
    if not all(receipt["checks"].values()):
        raise RuntimeError("CoPhy smoke receipt contains a failed check")
    atomic_json(receipt_path, receipt)
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", required=True, type=Path)
    parser.add_argument("--wheel-root", required=True, type=Path)
    parser.add_argument("--methods", required=True, type=Path)
    parser.add_argument("--provenance", required=True, type=Path)
    parser.add_argument("--receipt", required=True, type=Path)
    args = parser.parse_args()
    receipt = run_smoke(
        args.lock.resolve(strict=True),
        args.wheel_root.resolve(strict=True),
        args.methods.resolve(strict=True),
        args.provenance.resolve(strict=True),
        args.receipt.resolve(),
    )
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
