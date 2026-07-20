#!/usr/bin/env python3
"""Analyze an atlas trace using a hash-bound, tar-safe CoPhy snapshot."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from parsimonia.atlas import SCHEMA_VERSION, analyze_trace, load_trace_archive
from parsimonia.cophy_bridge import load_cophy_snapshot_api
from parsimonia.probe import load_json_no_duplicates, sha256_file


_KEYS = {
    "schema_version",
    "trace_path",
    "trace_sha256",
    "output_path",
    "cophy_methods_path",
    "cophy_methods_sha256",
    "cophy_provenance_path",
    "cophy_provenance_sha256",
    "cophy_git_ref",
    "k",
    "n_null",
    "seed",
}


def analyze_from_config(config_path: Path) -> dict:
    config = load_json_no_duplicates(config_path)
    if set(config) != _KEYS:
        raise ValueError(f"snapshot analysis config keys must be exactly {sorted(_KEYS)}")
    if config["schema_version"] != SCHEMA_VERSION:
        raise ValueError(f"analysis schema_version must equal {SCHEMA_VERSION}")
    if (
        isinstance(config["k"], bool)
        or not isinstance(config["k"], int)
        or config["k"] <= 0
        or isinstance(config["n_null"], bool)
        or not isinstance(config["n_null"], int)
        or config["n_null"] <= 0
    ):
        raise ValueError("k and n_null must be positive integers")
    trace_path = Path(config["trace_path"])
    if not trace_path.is_absolute() or not trace_path.is_file():
        raise ValueError("trace_path must be an existing absolute file")
    if sha256_file(trace_path) != config["trace_sha256"]:
        raise ValueError("trace SHA-256 mismatch")
    output_path = Path(config["output_path"])
    if not output_path.is_absolute():
        raise ValueError("output_path must be absolute")

    trace, sample_keys, layer_names, metadata = load_trace_archive(trace_path)
    if "split_role" not in metadata or metadata["split_role"] != "training_probe_only":
        raise ValueError("atlas analysis accepts only training-probe traces")
    api = load_cophy_snapshot_api(
        Path(config["cophy_methods_path"]),
        config["cophy_methods_sha256"],
        Path(config["cophy_provenance_path"]),
        config["cophy_provenance_sha256"],
        config["cophy_git_ref"],
    )
    result = analyze_trace(
        trace,
        layer_names,
        k=config["k"],
        n_null=config["n_null"],
        seed=config["seed"],
        knn_dimension=api["knn_dimension_mle"],
        null_summary=api["null_summary"],
    )
    result["trace_sha256"] = config["trace_sha256"]
    result["trace_metadata"] = metadata
    result["sample_key_count"] = int(len(sample_keys))
    result["cophy_git_ref"] = config["cophy_git_ref"]
    result["cophy_methods_sha256"] = config["cophy_methods_sha256"]
    result["cophy_provenance_sha256"] = config["cophy_provenance_sha256"]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(output_path.name + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, output_path)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(analyze_from_config(args.config), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
