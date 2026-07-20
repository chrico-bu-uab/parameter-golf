#!/usr/bin/env python3
"""Build hash-bound, deterministic AtlasBudget A1 selector masks."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from parsimonia.prediction import EXPECTED_DIRECTION, PRIMARY_FEATURE
from parsimonia.probe import load_json_no_duplicates, sha256_file
from parsimonia.static_subnetwork import (
    evenly_spaced_keep_mask,
    keep_mask_from_removed,
    score_selected_keep_mask,
)


CONFIG_SCHEMA_NAME = "atlasbudget.selector_config"
RESULT_SCHEMA_NAME = "atlasbudget.selector_manifest"
SCHEMA_VERSION = 1
_CONFIG_KEYS = {
    "schema_name",
    "schema_version",
    "prediction_result_path",
    "prediction_result_sha256",
    "keep_count",
    "fixed_random_kept_indices",
    "output_path",
}
_PREDICTION_SCHEMA_NAME = "parsimonia.geometry_prediction_result"
_PREDICTION_STATUS = "exploratory_single_checkpoint_no_prediction_claim"
_PREDICTION_OUTCOME = "block_identity_bypass_mean_delta_nats_per_token"


def _selector_row(mask: tuple[bool, ...], *, score_source: str) -> dict:
    return {
        "score_source": score_source,
        "keep_mask": list(mask),
        "kept_indices": [index for index, keep in enumerate(mask) if keep],
        "removed_indices": [index for index, keep in enumerate(mask) if not keep],
    }


def _intentional_duplicates(selectors: dict[str, dict]) -> list[dict]:
    groups: dict[tuple[bool, ...], list[str]] = {}
    for name, row in selectors.items():
        groups.setdefault(tuple(row["keep_mask"]), []).append(name)
    return [
        {"selectors": names, "keep_mask": list(mask)}
        for mask, names in sorted(groups.items())
        if len(names) > 1
    ]


def build_selectors(config_path: Path) -> dict:
    config = load_json_no_duplicates(config_path)
    if set(config) != _CONFIG_KEYS:
        raise ValueError(f"selector config keys must be exactly {sorted(_CONFIG_KEYS)}")
    if (
        config["schema_name"] != CONFIG_SCHEMA_NAME
        or config["schema_version"] != SCHEMA_VERSION
    ):
        raise ValueError("selector config schema mismatch")

    prediction_path = Path(config["prediction_result_path"])
    if not prediction_path.is_absolute() or not prediction_path.is_file():
        raise ValueError("prediction_result_path must be an existing absolute file")
    if sha256_file(prediction_path) != config["prediction_result_sha256"]:
        raise ValueError("prediction result SHA-256 mismatch")
    prediction = load_json_no_duplicates(prediction_path)
    if (
        prediction.get("schema_name") != _PREDICTION_SCHEMA_NAME
        or prediction.get("schema_version") != SCHEMA_VERSION
        or prediction.get("status") != _PREDICTION_STATUS
        or prediction.get("feature") != PRIMARY_FEATURE
        or prediction.get("expected_direction") != EXPECTED_DIRECTION
        or prediction.get("outcome") != _PREDICTION_OUTCOME
    ):
        raise ValueError("prediction result does not satisfy the frozen selector contract")

    layer_names = prediction.get("layer_names")
    geometry = prediction.get("geometry")
    ablation_delta = prediction.get("ablation_delta")
    if not isinstance(layer_names, list) or len(layer_names) < 3:
        raise ValueError("prediction layer_names must contain at least three blocks")
    expected_names = [f"block_{index:02d}" for index in range(len(layer_names))]
    if layer_names != expected_names:
        raise ValueError("prediction layer_names must be consecutive canonical block names")
    if not isinstance(geometry, list) or not isinstance(ablation_delta, list):
        raise ValueError("prediction geometry and ablation_delta must be arrays")
    if len(geometry) != len(layer_names) or len(ablation_delta) != len(layer_names):
        raise ValueError("prediction score arrays must align with layer_names")

    keep_count = config["keep_count"]
    if (
        isinstance(keep_count, bool)
        or not isinstance(keep_count, int)
        or keep_count < 2
        or keep_count >= len(layer_names)
    ):
        raise ValueError("keep_count must be an integer from two to num_layers - 1")
    remove_count = len(layer_names) - keep_count

    fixed_kept = config["fixed_random_kept_indices"]
    if not isinstance(fixed_kept, list) or len(fixed_kept) != keep_count:
        raise ValueError("fixed_random_kept_indices must contain exactly keep_count indices")
    fixed_removed = [index for index in range(len(layer_names)) if index not in fixed_kept]
    fixed_mask = keep_mask_from_removed(len(layer_names), fixed_removed)
    if [index for index, keep in enumerate(fixed_mask) if keep] != fixed_kept:
        raise ValueError("fixed_random_kept_indices must be unique and sorted ascending")

    selectors = {
        "fixed_random": _selector_row(fixed_mask, score_source="frozen_explicit_mask"),
        "geometry": _selector_row(
            score_selected_keep_mask(geometry, remove_count=remove_count),
            score_source=PRIMARY_FEATURE,
        ),
        "ppl_bi": _selector_row(
            score_selected_keep_mask(ablation_delta, remove_count=remove_count),
            score_source=_PREDICTION_OUTCOME,
        ),
        "uniform_depth": _selector_row(
            evenly_spaced_keep_mask(num_layers=len(layer_names), keep_count=keep_count),
            score_source="inclusive_even_depth_grid",
        ),
    }
    result = {
        "schema_name": RESULT_SCHEMA_NAME,
        "schema_version": SCHEMA_VERSION,
        "status": "selector_masks_only_no_performance_claim",
        "prediction_result_sha256": config["prediction_result_sha256"],
        "matched_provenance": prediction.get("matched_provenance"),
        "layer_names": layer_names,
        "num_layers": len(layer_names),
        "keep_count": keep_count,
        "remove_count": remove_count,
        "selectors": selectors,
        "intentional_duplicate_masks": _intentional_duplicates(selectors),
    }
    output = Path(config["output_path"])
    if not output.is_absolute():
        raise ValueError("output_path must be absolute")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, output)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build_selectors(args.config), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
