#!/usr/bin/env python3
"""Analyze one registered hidden-state trace with CoPhy's estimators."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from parsimonia.atlas import SCHEMA_VERSION, analyze_trace, load_trace_archive
from parsimonia.cophy_bridge import load_cophy_api
from parsimonia.probe import load_json_no_duplicates


_KEYS = {
    "schema_version",
    "trace_path",
    "trace_sha256",
    "output_path",
    "cophy_path",
    "cophy_git_ref",
    "require_cophy_clean",
    "k",
    "n_null",
    "seed",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_config(path: Path) -> dict:
    config = load_json_no_duplicates(path)
    if set(config) != _KEYS:
        raise ValueError(f"analysis config keys must be exactly {sorted(_KEYS)}")
    if config["schema_version"] != SCHEMA_VERSION:
        raise ValueError(f"analysis schema_version must equal {SCHEMA_VERSION}")
    if not isinstance(config["require_cophy_clean"], bool):
        raise TypeError("require_cophy_clean must be boolean")
    if int(config["k"]) <= 0 or int(config["n_null"]) <= 0:
        raise ValueError("k and n_null must be positive")
    return config


def analyze_from_config(config_path: Path) -> dict:
    config = _load_config(config_path)
    trace_path = Path(config["trace_path"])
    if not trace_path.is_absolute() or not trace_path.is_file():
        raise ValueError("trace_path must be an existing absolute file")
    if _sha256(trace_path) != config["trace_sha256"]:
        raise ValueError("trace SHA-256 mismatch")
    output_path = Path(config["output_path"])
    if not output_path.is_absolute():
        raise ValueError("output_path must be absolute")

    trace, sample_keys, layer_names, metadata = load_trace_archive(trace_path)
    if metadata.get("split_role") != "training_probe_only":
        raise ValueError("atlas analysis accepts only training-probe traces")
    api = load_cophy_api(
        Path(config["cophy_path"]),
        config["cophy_git_ref"],
        config["require_cophy_clean"],
    )
    result = analyze_trace(
        trace,
        layer_names,
        k=int(config["k"]),
        n_null=int(config["n_null"]),
        seed=int(config["seed"]),
        knn_dimension=api["knn_dimension_mle"],
        null_summary=api["null_summary"],
    )
    result["trace_sha256"] = config["trace_sha256"]
    result["trace_metadata"] = metadata
    result["sample_key_count"] = int(len(sample_keys))
    result["cophy_git_ref"] = config["cophy_git_ref"]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(output_path.name + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, output_path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(analyze_from_config(args.config), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
