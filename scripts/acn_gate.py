#!/usr/bin/env python3
"""Validate and evaluate the preregistered ACN equal-step gate."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import tempfile
from pathlib import Path


ROOT_FIELDS = {
    "schema_version", "id", "status", "claim_type", "statement",
    "qualifiers", "quality_flags", "source", "protocol", "arms",
    "decision", "evidence_contract",
}
SOURCE_FIELDS = {"path", "sha256"}
PROTOCOL_FIELDS = {
    "seeds", "iterations", "max_wallclock_seconds", "world_size",
    "hardware", "data_path", "tokenizer_path", "vocab_size",
    "validation_cadence",
}
ARM_FIELDS = {"name", "environment"}
DECISION_FIELDS = {
    "minimum_mean_val_bpb_improvement", "minimum_seed_wins",
    "maximum_mean_step_time_ratio", "maximum_artifact_bytes",
    "kill_if_mean_improvement_nonpositive", "next_stage_if_graduated",
}
CONTRACT_FIELDS = {"schema_version", "fields"}
EVIDENCE_FIELDS = {
    "schema_version", "seed", "arm", "iterations", "max_wallclock_seconds",
    "completed_steps", "final_val_bpb", "average_step_ms", "artifact_bytes",
    "config_sha256", "source_log_path", "source_log_sha256",
}


def _exact(value: object, expected: set[str], label: str) -> dict:
    if not isinstance(value, dict) or set(value) != expected:
        actual = set(value) if isinstance(value, dict) else set()
        raise ValueError(
            f"{label} keys mismatch: missing={sorted(expected - actual)}, "
            f"unknown={sorted(actual - expected)}"
        )
    return value


def _nonempty_string(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a nonempty string")
    return value


def _digest_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _digest_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _load_json(path: Path) -> object:
    return json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=_reject_duplicate_keys,
    )


def load_manifest(path: Path, *, root: Path) -> dict:
    manifest = _exact(_load_json(path), ROOT_FIELDS, "manifest")
    if manifest["schema_version"] != 1:
        raise ValueError("manifest.schema_version must equal 1")
    if manifest["status"] != "predeclared_not_run":
        raise ValueError("manifest.status must equal predeclared_not_run")
    if manifest["claim_type"] != "quantitative_result":
        raise ValueError("manifest.claim_type must equal quantitative_result")
    for key in ("id", "statement"):
        _nonempty_string(manifest[key], f"manifest.{key}")
    for key in ("qualifiers", "quality_flags"):
        values = manifest[key]
        if not isinstance(values, list) or any(
            not isinstance(value, str) or not value.strip() for value in values
        ):
            raise ValueError(f"manifest.{key} must be a list of nonempty strings")

    source = _exact(manifest["source"], SOURCE_FIELDS, "source")
    source_path = (root / _nonempty_string(source["path"], "source.path")).resolve()
    try:
        source_path.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError("source.path must stay within repository root") from exc
    if _digest_path(source_path) != source["sha256"]:
        raise ValueError("source.sha256 does not match source.path")

    protocol = _exact(manifest["protocol"], PROTOCOL_FIELDS, "protocol")
    if (
        not isinstance(protocol["seeds"], list)
        or len(protocol["seeds"]) != 3
        or any(isinstance(seed, bool) or not isinstance(seed, int) for seed in protocol["seeds"])
        or len(set(protocol["seeds"])) != 3
    ):
        raise ValueError("protocol.seeds must be three unique integers")
    expected_protocol = {
        "iterations": 20000,
        "max_wallclock_seconds": 0,
        "world_size": 8,
        "hardware": "8xH100-SXM",
        "data_path": "./data/datasets/fineweb10B_sp1024/",
        "tokenizer_path": "./data/tokenizers/fineweb_1024_bpe.model",
        "vocab_size": 1024,
        "validation_cadence": 0,
    }
    for key, expected in expected_protocol.items():
        if protocol[key] != expected:
            raise ValueError(f"protocol.{key} must equal {expected!r}")

    arms = manifest["arms"]
    if not isinstance(arms, list) or len(arms) != 2:
        raise ValueError("arms must contain exactly baseline and candidate")
    parsed_arms = {}
    for index, raw_arm in enumerate(arms):
        arm = _exact(raw_arm, ARM_FIELDS, f"arms[{index}]")
        name = _nonempty_string(arm["name"], f"arms[{index}].name")
        environment = arm["environment"]
        if not isinstance(environment, dict) or set(environment) != {"ACN_OUTPUT"}:
            raise ValueError(f"arms[{index}].environment must contain only ACN_OUTPUT")
        parsed_arms[name] = environment["ACN_OUTPUT"]
    if parsed_arms != {"baseline": "0", "candidate": "1"}:
        raise ValueError("arms must register baseline ACN_OUTPUT=0 and candidate=1")

    decision = _exact(manifest["decision"], DECISION_FIELDS, "decision")
    for key in (
        "minimum_mean_val_bpb_improvement", "maximum_mean_step_time_ratio",
    ):
        if not isinstance(decision[key], (int, float)) or isinstance(decision[key], bool) or decision[key] <= 0:
            raise ValueError(f"decision.{key} must be positive numeric")
    for key in ("minimum_seed_wins", "maximum_artifact_bytes"):
        if isinstance(decision[key], bool) or not isinstance(decision[key], int) or decision[key] <= 0:
            raise ValueError(f"decision.{key} must be a positive integer")
    if decision["kill_if_mean_improvement_nonpositive"] is not True:
        raise ValueError("decision.kill_if_mean_improvement_nonpositive must be true")
    _nonempty_string(decision["next_stage_if_graduated"], "decision.next_stage_if_graduated")

    contract = _exact(manifest["evidence_contract"], CONTRACT_FIELDS, "evidence_contract")
    if contract["schema_version"] != 1 or contract["fields"] != sorted(EVIDENCE_FIELDS):
        if contract["schema_version"] != 1 or set(contract["fields"]) != EVIDENCE_FIELDS:
            raise ValueError("evidence_contract must declare schema 1 and every evidence field exactly")
    return manifest


def config_sha256(manifest: dict, seed: int, arm: dict) -> str:
    config = {
        "train_gpt_sha256": manifest["source"]["sha256"],
        "seed": seed,
        "arm": arm["name"],
        "environment": {
            "ACN_OUTPUT": arm["environment"]["ACN_OUTPUT"],
            "DATA_PATH": manifest["protocol"]["data_path"],
            "ITERATIONS": str(manifest["protocol"]["iterations"]),
            "MAX_WALLCLOCK_SECONDS": str(manifest["protocol"]["max_wallclock_seconds"]),
            "SEED": str(seed),
            "TOKENIZER_PATH": manifest["protocol"]["tokenizer_path"],
            "VAL_LOSS_EVERY": str(manifest["protocol"]["validation_cadence"]),
            "VOCAB_SIZE": str(manifest["protocol"]["vocab_size"]),
            "WORLD_SIZE": str(manifest["protocol"]["world_size"]),
        },
    }
    encoded = json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    return _digest_bytes(encoded)


def _load_evidence(path: Path, *, evidence_root: Path, manifest: dict, seed: int, arm: dict) -> dict:
    record = _exact(_load_json(path), EVIDENCE_FIELDS, path.name)
    if record["schema_version"] != 1 or record["seed"] != seed or record["arm"] != arm["name"]:
        raise ValueError(f"{path.name}: identity does not match expected seed/arm")
    protocol = manifest["protocol"]
    if record["iterations"] != protocol["iterations"] or record["max_wallclock_seconds"] != protocol["max_wallclock_seconds"]:
        raise ValueError(f"{path.name}: protocol mismatch")
    if record["completed_steps"] != protocol["iterations"]:
        raise ValueError(f"{path.name}: run did not complete every registered step")
    for key in ("final_val_bpb", "average_step_ms"):
        value = record[key]
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{path.name}: {key} must be finite and positive")
    if isinstance(record["artifact_bytes"], bool) or not isinstance(record["artifact_bytes"], int) or record["artifact_bytes"] <= 0:
        raise ValueError(f"{path.name}: artifact_bytes must be a positive integer")
    expected_config = config_sha256(manifest, seed, arm)
    if record["config_sha256"] != expected_config:
        raise ValueError(f"{path.name}: config_sha256 mismatch")
    log_path = (evidence_root / _nonempty_string(record["source_log_path"], "source_log_path")).resolve()
    try:
        log_path.relative_to(evidence_root.resolve())
    except ValueError as exc:
        raise ValueError(f"{path.name}: source_log_path escapes evidence directory") from exc
    if _digest_path(log_path) != record["source_log_sha256"]:
        raise ValueError(f"{path.name}: source log SHA-256 mismatch")
    return record


def evaluate(manifest: dict, evidence_dir: Path) -> dict:
    expected_names = {
        f"seed-{seed}-{arm['name']}.json"
        for seed in manifest["protocol"]["seeds"]
        for arm in manifest["arms"]
    }
    actual_names = {path.name for path in evidence_dir.glob("*.json")}
    if actual_names != expected_names:
        raise ValueError(
            f"evidence files mismatch: missing={sorted(expected_names - actual_names)}, "
            f"unknown={sorted(actual_names - expected_names)}"
        )
    records = {}
    for seed in manifest["protocol"]["seeds"]:
        for arm in manifest["arms"]:
            name = f"seed-{seed}-{arm['name']}.json"
            records[(seed, arm["name"])] = _load_evidence(
                evidence_dir / name,
                evidence_root=evidence_dir,
                manifest=manifest,
                seed=seed,
                arm=arm,
            )
    per_seed = []
    for seed in manifest["protocol"]["seeds"]:
        baseline = records[(seed, "baseline")]
        candidate = records[(seed, "candidate")]
        per_seed.append({
            "seed": seed,
            "baseline_val_bpb": baseline["final_val_bpb"],
            "candidate_val_bpb": candidate["final_val_bpb"],
            "val_bpb_improvement": baseline["final_val_bpb"] - candidate["final_val_bpb"],
            "step_time_ratio": candidate["average_step_ms"] / baseline["average_step_ms"],
            "baseline_artifact_bytes": baseline["artifact_bytes"],
            "candidate_artifact_bytes": candidate["artifact_bytes"],
        })
    mean_improvement = statistics.fmean(row["val_bpb_improvement"] for row in per_seed)
    wins = sum(row["val_bpb_improvement"] > 0 for row in per_seed)
    mean_step_ratio = statistics.fmean(row["step_time_ratio"] for row in per_seed)
    maximum_artifact = max(
        max(row["baseline_artifact_bytes"], row["candidate_artifact_bytes"])
        for row in per_seed
    )
    gate = manifest["decision"]
    killed = mean_improvement <= 0
    graduated = (
        mean_improvement >= gate["minimum_mean_val_bpb_improvement"]
        and wins >= gate["minimum_seed_wins"]
        and mean_step_ratio <= gate["maximum_mean_step_time_ratio"]
        and maximum_artifact <= gate["maximum_artifact_bytes"]
    )
    verdict = "negative" if killed else "graduate_to_equal_clock" if graduated else "insufficient"
    return {
        "schema_version": 1,
        "id": manifest["id"],
        "claim_type": manifest["claim_type"],
        "status": "negative" if killed else "supported" if graduated else "insufficient",
        "verdict": verdict,
        "statement": (
            f"Across three registered equal-step seeds, ACN changed mean final val_bpb "
            f"by {mean_improvement:.12g}; verdict: {verdict}."
        ),
        "qualifiers": manifest["qualifiers"],
        "quality_flags": ["uncapped_equal_step", "not_record_eligible"],
        "source": manifest["source"],
        "metrics": {
            "mean_val_bpb_improvement": mean_improvement,
            "seed_wins": wins,
            "mean_step_time_ratio": mean_step_ratio,
            "maximum_artifact_bytes": maximum_artifact,
        },
        "registered_decision": gate,
        "per_seed": per_seed,
    }


def _atomic_write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    validate_parser = subparsers.add_parser("validate")
    validate_parser.add_argument("--manifest", type=Path, required=True)
    evaluate_parser = subparsers.add_parser("evaluate")
    evaluate_parser.add_argument("--manifest", type=Path, required=True)
    evaluate_parser.add_argument("--evidence-dir", type=Path, required=True)
    evaluate_parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path.cwd().resolve()
    manifest = load_manifest(args.manifest, root=root)
    if args.command == "validate":
        print(f"validated {manifest['id']}: {manifest['status']}")
        return 0
    result = evaluate(manifest, args.evidence_dir)
    _atomic_write(args.output, result)
    print(f"{result['id']}: {result['verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
