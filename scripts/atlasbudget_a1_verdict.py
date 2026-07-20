#!/usr/bin/env python3
"""Compute the frozen five-seed AtlasSelect A1 kill/graduation verdict."""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from parsimonia.probe import load_json_no_duplicates, sha256_file


CONFIG_SCHEMA_NAME = "atlasbudget.a1_verdict_config"
RESULT_SCHEMA_NAME = "atlasbudget.a1_verdict"
SCHEMA_VERSION = 1
EXPECTED_SEEDS = (20260801, 20260802, 20260803, 20260804, 20260805)
EXPECTED_SELECTORS = {"fixed_random", "geometry", "ppl_bi", "uniform_depth"}
EXPECTED_HOLDOUT_SHA256 = "1e83ccea245bda9a3ed695d1d11abd24da8cb2b48808574a32bb1c0ff3c7bf35"
EXPECTED_TOKEN_OFFSET = 16_778_240
EXPECTED_TOKEN_LIMIT = 4_194_304
EXPECTED_SEQUENCE_LENGTH = 1024
PRACTICAL_MEDIAN_MARGIN = 0.001
ALPHA = 0.05
_CONFIG_KEYS = {"schema_name", "schema_version", "results", "output_path"}
_RESULT_REF_KEYS = {"seed", "path", "sha256"}


def _verified_result(item: dict) -> tuple[Path, dict]:
    if not isinstance(item, dict) or set(item) != _RESULT_REF_KEYS:
        raise ValueError(f"result references must have keys {sorted(_RESULT_REF_KEYS)}")
    path = Path(item["path"])
    if not path.is_absolute() or not path.is_file():
        raise ValueError("result path must be an existing absolute file")
    if sha256_file(path) != item["sha256"]:
        raise ValueError("mask result SHA-256 mismatch")
    return path, load_json_no_duplicates(path)


def _identical_distinct_vectors(selectors: dict[str, dict]) -> list[list[str]]:
    duplicates: list[list[str]] = []
    names = sorted(selectors)
    for left_index, left in enumerate(names):
        for right in names[left_index + 1 :]:
            if selectors[left]["keep_mask"] == selectors[right]["keep_mask"]:
                continue
            if selectors[left]["context_bpb"] == selectors[right]["context_bpb"]:
                duplicates.append([left, right])
    return duplicates


def _sign_test_p(positive: int, total: int) -> float:
    return math.fsum(math.comb(total, count) for count in range(positive, total + 1)) / (2**total)


def verdict(config_path: Path) -> dict:
    config = load_json_no_duplicates(config_path)
    if set(config) != _CONFIG_KEYS:
        raise ValueError(f"A1 verdict config keys must be exactly {sorted(_CONFIG_KEYS)}")
    if (
        config["schema_name"] != CONFIG_SCHEMA_NAME
        or config["schema_version"] != SCHEMA_VERSION
    ):
        raise ValueError("A1 verdict config schema mismatch")
    if not isinstance(config["results"], list) or len(config["results"]) != len(EXPECTED_SEEDS):
        raise ValueError("A1 verdict requires exactly five result references")
    if any(
        not isinstance(item, dict) or set(item) != _RESULT_REF_KEYS
        for item in config["results"]
    ):
        raise ValueError(f"result references must have keys {sorted(_RESULT_REF_KEYS)}")
    if tuple(item["seed"] for item in config["results"]) != EXPECTED_SEEDS:
        raise ValueError("A1 result references must be in the exact registered seed order")

    per_seed: list[dict] = []
    input_provenance: list[dict] = []
    common_train_sha: str | None = None
    common_tokenizer_sha: str | None = None
    integrity_passed = True
    for expected_seed, item in zip(EXPECTED_SEEDS, config["results"], strict=True):
        path, value = _verified_result(item)
        if (
            value.get("schema_name") != "atlasbudget.mask_evaluation_result"
            or value.get("schema_version") != SCHEMA_VERSION
            or value.get("status") != "complete_mask_screen_no_model_improvement_claim"
            or value.get("seed") != expected_seed
            or value.get("holdout_shard_sha256") != EXPECTED_HOLDOUT_SHA256
            or value.get("eval_device") != "cuda:0"
            or value.get("eval_token_offset") != EXPECTED_TOKEN_OFFSET
            or value.get("eval_token_limit") != EXPECTED_TOKEN_LIMIT
            or value.get("train_seq_len") != EXPECTED_SEQUENCE_LENGTH
        ):
            raise ValueError(f"seed {expected_seed} result violates the frozen A1 identity")
        if common_train_sha is None:
            common_train_sha = value.get("train_gpt_sha256")
            common_tokenizer_sha = value.get("tokenizer_sha256")
        if (
            value.get("train_gpt_sha256") != common_train_sha
            or value.get("tokenizer_sha256") != common_tokenizer_sha
        ):
            raise ValueError("A1 results disagree on source or tokenizer identity")

        selectors = value.get("selectors")
        if not isinstance(selectors, dict) or set(selectors) != EXPECTED_SELECTORS:
            raise ValueError("A1 result does not contain exactly the frozen selectors")
        for row in selectors.values():
            if not isinstance(row, dict):
                raise ValueError("selector result rows must be objects")
            mask = row.get("keep_mask")
            vector = row.get("context_bpb")
            if (
                not isinstance(mask, list)
                or len(mask) != 9
                or sum(value is True for value in mask) != 6
                or any(type(value) is not bool for value in mask)
            ):
                raise ValueError("A1 selector mask violates the six-of-nine contract")
            if not isinstance(vector, list) or len(vector) != EXPECTED_TOKEN_LIMIT // EXPECTED_SEQUENCE_LENGTH:
                raise ValueError("A1 selector context vector is incomplete")
            if "holdout_bpb" not in row or "parameter_count" not in row:
                raise ValueError("A1 selector rows require aggregate BPB and parameter count")
            numeric = [row["holdout_bpb"], row["parameter_count"], *vector]
            if any(isinstance(number, bool) or not isinstance(number, (int, float)) for number in numeric):
                raise TypeError("A1 selector outcomes and counts must be numeric")
            if not all(math.isfinite(float(number)) for number in numeric):
                raise ValueError("A1 selector outcomes and counts must be finite")

        counts = {int(row["parameter_count"]) for row in selectors.values()}
        equal_parameters = len(counts) == 1
        duplicate_vectors = _identical_distinct_vectors(selectors)
        integrity_passed = integrity_passed and equal_parameters and not duplicate_vectors
        geometry_bpb = float(selectors["geometry"]["holdout_bpb"])
        incumbent_bpb = min(
            float(selectors["ppl_bi"]["holdout_bpb"]),
            float(selectors["uniform_depth"]["holdout_bpb"]),
        )
        margin = incumbent_bpb - geometry_bpb
        per_seed.append({
            "seed": expected_seed,
            "geometry_bpb": geometry_bpb,
            "best_serious_incumbent_bpb": incumbent_bpb,
            "margin_bpb": margin,
            "strict_geometry_win": margin > 0.0,
            "equal_parameter_count": equal_parameters,
            "distinct_mask_identical_vectors": duplicate_vectors,
            "selector_masks": {
                name: selectors[name]["keep_mask"] for name in sorted(selectors)
            },
        })
        input_provenance.append({
            "seed": expected_seed,
            "path": str(path),
            "sha256": item["sha256"],
            "checkpoint_sha256": value.get("checkpoint_sha256"),
            "selector_manifest_sha256": value.get("selector_manifest_sha256"),
        })

    margins = [row["margin_bpb"] for row in per_seed]
    positive = sum(margin > 0.0 for margin in margins)
    p_value = _sign_test_p(positive, len(margins))
    median_margin = float(statistics.median(margins))
    kill_passed = integrity_passed and positive >= 3
    graduated = (
        integrity_passed
        and positive == len(EXPECTED_SEEDS)
        and p_value < ALPHA
        and median_margin >= PRACTICAL_MEDIAN_MARGIN
    )
    status = "graduated_to_a2" if graduated else (
        "kill_passed_not_graduated" if kill_passed else "killed"
    )
    result = {
        "schema_name": RESULT_SCHEMA_NAME,
        "schema_version": SCHEMA_VERSION,
        "status": status,
        "claim_boundary": "selector_screen_only_no_model_improvement_claim",
        "seeds": list(EXPECTED_SEEDS),
        "per_seed": per_seed,
        "primary": {
            "margin_definition": "min_bpb_ppl_bi_uniform_minus_geometry_bpb",
            "positive_margins": positive,
            "total_margins": len(margins),
            "one_sided_exact_sign_p": p_value,
            "alpha": ALPHA,
            "median_margin_bpb": median_margin,
            "practical_median_margin_bpb": PRACTICAL_MEDIAN_MARGIN,
        },
        "integrity_passed": integrity_passed,
        "kill_gate_passed": kill_passed,
        "graduation_gate_passed": graduated,
        "input_provenance": input_provenance,
        "train_gpt_sha256": common_train_sha,
        "tokenizer_sha256": common_tokenizer_sha,
        "holdout_shard_sha256": EXPECTED_HOLDOUT_SHA256,
        "eval_token_offset": EXPECTED_TOKEN_OFFSET,
        "eval_token_limit": EXPECTED_TOKEN_LIMIT,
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
    print(json.dumps(verdict(args.config), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
