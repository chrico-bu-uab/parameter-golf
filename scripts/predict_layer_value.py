#!/usr/bin/env python3
"""Join one atlas and ablation result under the frozen P2 predictor."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from parsimonia.prediction import (
    EXPECTED_DIRECTION,
    PREDICTION_SCHEMA_VERSION,
    PRIMARY_FEATURE,
    join_atlas_and_ablation,
)
from parsimonia.probe import load_json_no_duplicates, sha256_file


CONFIG_SCHEMA_NAME = "parsimonia.geometry_prediction_config"
_KEYS = {
    "schema_name",
    "schema_version",
    "atlas_result_path",
    "atlas_result_sha256",
    "ablation_result_path",
    "ablation_result_sha256",
    "output_path",
    "feature",
    "expected_direction",
    "permutations",
    "seed",
}


def _verified_json(path_value: str, expected_sha: str, label: str) -> tuple[Path, dict]:
    path = Path(path_value)
    if not path.is_absolute() or not path.is_file():
        raise ValueError(f"{label} must be an existing absolute file")
    if sha256_file(path) != expected_sha:
        raise ValueError(f"{label} SHA-256 mismatch")
    return path, load_json_no_duplicates(path)


def predict_from_config(config_path: Path) -> dict:
    config = load_json_no_duplicates(config_path)
    if set(config) != _KEYS:
        raise ValueError(f"prediction config keys must be exactly {sorted(_KEYS)}")
    if config["schema_name"] != CONFIG_SCHEMA_NAME:
        raise ValueError(f"schema_name must equal {CONFIG_SCHEMA_NAME!r}")
    if config["schema_version"] != PREDICTION_SCHEMA_VERSION:
        raise ValueError(f"schema_version must equal {PREDICTION_SCHEMA_VERSION}")
    if config["feature"] != PRIMARY_FEATURE or config["expected_direction"] != EXPECTED_DIRECTION:
        raise ValueError("prediction feature and direction must match the frozen contract")
    _, atlas = _verified_json(
        config["atlas_result_path"], config["atlas_result_sha256"], "atlas_result_path"
    )
    _, ablation = _verified_json(
        config["ablation_result_path"],
        config["ablation_result_sha256"],
        "ablation_result_path",
    )
    output_path = Path(config["output_path"])
    if not output_path.is_absolute():
        raise ValueError("output_path must be absolute")
    result = join_atlas_and_ablation(
        atlas,
        ablation,
        feature=config["feature"],
        expected_direction=config["expected_direction"],
        permutations=int(config["permutations"]),
        seed=int(config["seed"]),
    )
    result["atlas_result_sha256"] = config["atlas_result_sha256"]
    result["ablation_result_sha256"] = config["ablation_result_sha256"]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(output_path.name + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, output_path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(predict_from_config(args.config), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
