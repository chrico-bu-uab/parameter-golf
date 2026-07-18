#!/usr/bin/env python3
"""Fail-closed, dry-run-only preflight for the ACN launch/cost packet."""

from __future__ import annotations

import argparse
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path
import re
import subprocess

if __package__:
    from .acn_gate import load_manifest
else:
    from acn_gate import load_manifest


PACKET_FIELDS = {
    "schema_version",
    "packet_id",
    "status",
    "claim_boundary",
    "science_binding",
    "execution_contract",
    "cost_contract",
    "one_shot_authorization",
}
CLAIM_FIELDS = {"statement", "forbidden_inferences"}
BINDING_FIELDS = {
    "required_branch",
    "repository_ref",
    "manifest_path",
    "manifest_sha256",
    "manifest_id",
    "train_source_path",
    "train_source_sha256",
    "data_manifest_path",
    "data_manifest_sha256",
}
EXECUTION_FIELDS = {
    "mode",
    "planned_runs",
    "attempts_per_run",
    "retries",
    "concurrency",
    "gpu_count_per_run",
    "hardware",
    "maximum_billable_hours_per_run",
    "hard_stop_if_incomplete",
    "incomplete_run_disposition",
    "credentials_allowed_by_this_packet",
    "network_allowed_by_this_packet",
    "job_launch_allowed_by_this_packet",
    "dry_run_command",
}
COST_FIELDS = {
    "currency",
    "pricing_basis",
    "maximum_all_in_usd_per_gpu_hour",
    "maximum_ancillary_usd",
    "cumulative_cap_usd",
    "formula",
    "provider_requirements",
}
AUTHORIZATION_FIELDS = {
    "provider",
    "provider_offer_id",
    "maximum_cumulative_usd",
}
EXPECTED_FORMULA = (
    "planned_runs * attempts_per_run * gpu_count_per_run * "
    "maximum_billable_hours_per_run * maximum_all_in_usd_per_gpu_hour + "
    "maximum_ancillary_usd"
)
EXPECTED_DRY_RUN_COMMAND = [
    "python3",
    "scripts/acn_launch_preflight.py",
    "dry-run",
    "--packet",
    "acn_launch_packet.json",
]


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


def _string_list(value: object, label: str) -> list[str]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{label} must be a nonempty list")
    for item in value:
        _nonempty_string(item, label)
    return value


def _positive_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _decimal(value: object, label: str, *, allow_zero: bool = False) -> Decimal:
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a decimal string")
    try:
        parsed = Decimal(value)
    except InvalidOperation as exc:
        raise ValueError(f"{label} must be a finite decimal string") from exc
    if not parsed.is_finite() or (parsed < 0 if allow_zero else parsed <= 0):
        qualifier = "nonnegative" if allow_zero else "positive"
        raise ValueError(f"{label} must be finite and {qualifier}")
    return parsed


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _resolve_repo_path(root: Path, registered: object, label: str) -> Path:
    relative = Path(_nonempty_string(registered, label))
    if relative.is_absolute():
        raise ValueError(f"{label} must be repository-relative")
    path = (root / relative).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(f"{label} escapes repository root") from exc
    if not path.is_file():
        raise ValueError(f"{label} is not a file")
    return path


def _git(root: Path, *args: str) -> str:
    process = subprocess.run(
        ["git", *args],
        cwd=root,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if process.returncode != 0:
        detail = process.stderr.strip() or process.stdout.strip()
        raise ValueError(f"git {' '.join(args)} failed: {detail}")
    return process.stdout.strip()


def _git_blob_sha256(root: Path, repository_ref: str, path: str) -> str:
    process = subprocess.run(
        ["git", "show", f"{repository_ref}:{path}"],
        cwd=root,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if process.returncode != 0:
        detail = process.stderr.decode(errors="replace").strip()
        raise ValueError(f"registered git blob is unavailable: {detail}")
    return hashlib.sha256(process.stdout).hexdigest()


def validate_packet(packet_path: Path, *, root: Path) -> dict:
    packet = _exact(_load_json(packet_path), PACKET_FIELDS, "packet")
    if packet["schema_version"] != 1:
        raise ValueError("packet.schema_version must equal 1")
    _nonempty_string(packet["packet_id"], "packet.packet_id")
    if packet["status"] != "dry_run_only_pending_authorization":
        raise ValueError("packet.status must equal dry_run_only_pending_authorization")

    claim = _exact(packet["claim_boundary"], CLAIM_FIELDS, "claim_boundary")
    _nonempty_string(claim["statement"], "claim_boundary.statement")
    _string_list(claim["forbidden_inferences"], "claim_boundary.forbidden_inferences")

    binding = _exact(packet["science_binding"], BINDING_FIELDS, "science_binding")
    branch = _nonempty_string(binding["required_branch"], "science_binding.required_branch")
    repository_ref = _nonempty_string(binding["repository_ref"], "science_binding.repository_ref")
    if not re.fullmatch(r"[0-9a-f]{40}", repository_ref):
        raise ValueError("science_binding.repository_ref must be a full lowercase commit SHA")
    resolved_ref = _git(root, "rev-parse", "--verify", f"{repository_ref}^{{commit}}")
    if resolved_ref != repository_ref:
        raise ValueError("science_binding.repository_ref did not resolve exactly")
    if _git(root, "branch", "--show-current") != branch:
        raise ValueError("current branch does not match science_binding.required_branch")

    manifest_path = _resolve_repo_path(root, binding["manifest_path"], "science_binding.manifest_path")
    if _sha256(manifest_path) != binding["manifest_sha256"]:
        raise ValueError("science_binding.manifest_sha256 mismatch")
    manifest = load_manifest(manifest_path, root=root)
    if manifest["id"] != binding["manifest_id"]:
        raise ValueError("science_binding.manifest_id mismatch")

    train_relative = _nonempty_string(binding["train_source_path"], "science_binding.train_source_path")
    train_path = _resolve_repo_path(root, train_relative, "science_binding.train_source_path")
    if _sha256(train_path) != binding["train_source_sha256"]:
        raise ValueError("science_binding.train_source_sha256 mismatch in working tree")
    if _git_blob_sha256(root, repository_ref, train_relative) != binding["train_source_sha256"]:
        raise ValueError("science_binding.train_source_sha256 mismatch at repository_ref")
    if manifest["source"] != {
        "path": train_relative,
        "sha256": binding["train_source_sha256"],
    }:
        raise ValueError("registered manifest source does not match science binding")

    data_manifest_path = _resolve_repo_path(
        root,
        binding["data_manifest_path"],
        "science_binding.data_manifest_path",
    )
    if _sha256(data_manifest_path) != binding["data_manifest_sha256"]:
        raise ValueError("science_binding.data_manifest_sha256 mismatch")

    execution = _exact(packet["execution_contract"], EXECUTION_FIELDS, "execution_contract")
    expected_runs = len(manifest["protocol"]["seeds"]) * len(manifest["arms"])
    if _positive_int(execution["planned_runs"], "execution_contract.planned_runs") != expected_runs:
        raise ValueError("execution_contract.planned_runs does not match manifest seeds times arms")
    if execution["attempts_per_run"] != 1:
        raise ValueError("execution_contract.attempts_per_run must equal 1")
    if execution["retries"] != 0:
        raise ValueError("execution_contract.retries must equal 0")
    if execution["concurrency"] != 1:
        raise ValueError("execution_contract.concurrency must equal 1")
    if execution["gpu_count_per_run"] != manifest["protocol"]["world_size"]:
        raise ValueError("execution_contract.gpu_count_per_run must match manifest world_size")
    if execution["hardware"] != manifest["protocol"]["hardware"]:
        raise ValueError("execution_contract.hardware must match manifest hardware")
    maximum_hours = _decimal(
        execution["maximum_billable_hours_per_run"],
        "execution_contract.maximum_billable_hours_per_run",
    )
    exact_execution_values = {
        "mode": "dry_run_only",
        "hard_stop_if_incomplete": True,
        "incomplete_run_disposition": "invalid_evidence_stop_no_retry",
        "credentials_allowed_by_this_packet": False,
        "network_allowed_by_this_packet": False,
        "job_launch_allowed_by_this_packet": False,
        "dry_run_command": EXPECTED_DRY_RUN_COMMAND,
    }
    for key, expected in exact_execution_values.items():
        if execution[key] != expected:
            raise ValueError(f"execution_contract.{key} must equal {expected!r}")

    cost = _exact(packet["cost_contract"], COST_FIELDS, "cost_contract")
    if cost["currency"] != "USD":
        raise ValueError("cost_contract.currency must equal USD")
    if cost["pricing_basis"] != "all_in_gpu_hour_acceptance_ceiling_not_a_market_quote":
        raise ValueError("cost_contract.pricing_basis is not the registered basis")
    if cost["formula"] != EXPECTED_FORMULA:
        raise ValueError("cost_contract.formula is not the registered formula")
    _string_list(cost["provider_requirements"], "cost_contract.provider_requirements")
    rate = _decimal(
        cost["maximum_all_in_usd_per_gpu_hour"],
        "cost_contract.maximum_all_in_usd_per_gpu_hour",
    )
    ancillary = _decimal(
        cost["maximum_ancillary_usd"],
        "cost_contract.maximum_ancillary_usd",
        allow_zero=True,
    )
    cumulative_cap = _decimal(cost["cumulative_cap_usd"], "cost_contract.cumulative_cap_usd")
    computed_cap = (
        Decimal(execution["planned_runs"])
        * Decimal(execution["attempts_per_run"])
        * Decimal(execution["gpu_count_per_run"])
        * maximum_hours
        * rate
        + ancillary
    )
    if computed_cap != cumulative_cap:
        raise ValueError(
            f"cost cap mismatch: computed {computed_cap} but registered {cumulative_cap}"
        )

    authorization = _exact(
        packet["one_shot_authorization"],
        AUTHORIZATION_FIELDS,
        "one_shot_authorization",
    )
    values = list(authorization.values())
    if all(value is None for value in values):
        authorization_state = "pending"
    elif any(value is None for value in values):
        raise ValueError("one_shot_authorization must be entirely null or entirely populated")
    else:
        _nonempty_string(authorization["provider"], "one_shot_authorization.provider")
        _nonempty_string(
            authorization["provider_offer_id"],
            "one_shot_authorization.provider_offer_id",
        )
        authorized_cap = _decimal(
            authorization["maximum_cumulative_usd"],
            "one_shot_authorization.maximum_cumulative_usd",
        )
        if authorized_cap != cumulative_cap:
            raise ValueError("one_shot authorization amount must equal the cumulative cap")
        authorization_state = "recorded"

    return {
        "packet_id": packet["packet_id"],
        "manifest_id": manifest["id"],
        "science_binding": "valid",
        "planned_runs": execution["planned_runs"],
        "retries": execution["retries"],
        "worst_case_cumulative_usd": f"{computed_cap:.2f}",
        "authorization": authorization_state,
        "launch_permitted_by_preflight": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    dry_run_parser = subparsers.add_parser("dry-run")
    dry_run_parser.add_argument("--packet", type=Path, required=True)
    args = parser.parse_args()
    root = Path.cwd().resolve()
    packet_path = args.packet.resolve()
    try:
        packet_path.relative_to(root)
    except ValueError as exc:
        raise ValueError("packet path must stay within repository root") from exc
    result = validate_packet(packet_path, root=root)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
