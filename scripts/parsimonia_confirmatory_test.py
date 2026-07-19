#!/usr/bin/env python3
"""Run the frozen confirmatory joint test on three untouched pairs."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from parsimonia.confirmatory import (
    ARM_ORDER,
    CONFIRMATORY_SCHEMA_NAME,
    REQUIRED_PAIRS,
    joint_test,
)
from parsimonia.probe import load_json_no_duplicates, sha256_file


CONFIG_SCHEMA_NAME = "parsimonia.confirmatory_joint_config"
_CONFIG_KEYS = {"schema_name", "schema_version", "pairs", "output_path"}
_PAIR_KEYS = {"seed", "predictions"}
_PREDICTION_KEYS = {"path", "sha256"}


def _verified_prediction(entry: dict, arm: str, seed: int) -> dict:
    if set(entry) != _PREDICTION_KEYS:
        raise ValueError("prediction reference keys must be exactly path and sha256")
    path = Path(entry["path"])
    if not path.is_absolute() or not path.is_file():
        raise ValueError(f"prediction path must be an existing absolute file: {path}")
    if sha256_file(path) != entry["sha256"]:
        raise ValueError(f"prediction SHA-256 mismatch: {path}")
    value = load_json_no_duplicates(path)
    if value["schema_name"] != "parsimonia.geometry_prediction_result":
        raise ValueError("prediction input has the wrong schema")
    provenance = value["matched_provenance"]
    if provenance["arm"] != arm:
        raise ValueError(f"prediction arm mismatch: expected {arm}")
    if provenance["seed"] != seed:
        raise ValueError(f"prediction seed mismatch: expected {seed}")
    return value


def run_from_config(config_path: Path) -> dict:
    config = load_json_no_duplicates(config_path)
    if set(config) != _CONFIG_KEYS:
        raise ValueError(f"config keys must be exactly {sorted(_CONFIG_KEYS)}")
    if config["schema_name"] != CONFIG_SCHEMA_NAME:
        raise ValueError(f"schema_name must equal {CONFIG_SCHEMA_NAME!r}")
    if config["schema_version"] != 1:
        raise ValueError("schema_version must equal 1")
    if not isinstance(config["pairs"], list) or len(config["pairs"]) != REQUIRED_PAIRS:
        raise ValueError(f"config must register exactly {REQUIRED_PAIRS} pairs")

    pairs = []
    provenance = []
    for pair in config["pairs"]:
        if set(pair) != _PAIR_KEYS:
            raise ValueError("pair keys must be exactly seed and predictions")
        seed = pair["seed"]
        if isinstance(seed, bool) or not isinstance(seed, int) or seed <= 0:
            raise ValueError("pair seed must be a positive integer")
        predictions = pair["predictions"]
        if set(predictions) != set(ARM_ORDER):
            raise ValueError("pair predictions must cover exactly the registered arms")
        arms = {}
        for arm in ARM_ORDER:
            value = _verified_prediction(predictions[arm], arm, seed)
            arms[arm] = {
                "geometry": value["geometry"],
                "ablation_delta": value["ablation_delta"],
            }
        pairs.append({"seed": seed, "arms": arms})
        provenance.append(
            {
                "seed": seed,
                "predictions": {
                    arm: dict(predictions[arm]) for arm in ARM_ORDER
                },
            }
        )

    result = joint_test(pairs)
    assert result["schema_name"] == CONFIRMATORY_SCHEMA_NAME
    result["input_provenance"] = provenance

    output_path = Path(config["output_path"])
    temporary = output_path.with_name(output_path.name + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, output_path)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    result = run_from_config(args.config)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
