#!/usr/bin/env python3
"""Validate the dry-run-only Parsimonia paired-checkpoint campaign."""

from __future__ import annotations

import argparse
from decimal import Decimal, InvalidOperation
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess


CAMPAIGN_FIELDS = {
    "schema_version",
    "campaign_id",
    "status",
    "claim_boundary",
    "science_registration",
    "provider_contract",
    "execution_contract",
    "jobs",
    "cost_ledger",
    "launch_readiness",
    "authorization",
}
CLAIM_FIELDS = {"statement", "forbidden_inferences"}
SCIENCE_FIELDS = {
    "required_branch",
    "repository_ref",
    "train_source_path",
    "train_source_sha256",
    "data_manifest_path",
    "data_manifest_sha256",
    "tokenizer",
    "training_shards",
    "forbidden_data_globs",
    "arms",
    "training_contract",
    "checkpoint_runner",
    "rounds",
}
FILE_FIELDS = {"path", "sha256", "bytes"}
PROVENANCE_FIELDS = {
    "schema_version",
    "required_branch",
    "repository_ref",
    "train_source_path",
    "train_source_sha256",
    "git_blob_sha256",
}
ARM_FIELDS = {"name", "environment"}
TRAINING_FIELDS = {
    "model",
    "optimizer",
    "iterations",
    "checkpoint_step",
    "world_size",
    "grad_accum_steps",
    "train_batch_tokens",
    "train_seq_len",
    "warmup_steps",
    "warmdown_iters",
    "max_wallclock_seconds",
    "val_loss_every",
    "validation_access_allowed",
    "final_validation_allowed",
    "checkpoint_pair_order",
    "only_registered_arm_difference",
    "train_log_every",
}
MODEL_FIELDS = {
    "vocab_size",
    "num_layers",
    "model_dim",
    "num_heads",
    "num_kv_heads",
    "mlp_mult",
    "tie_embeddings",
    "tied_embed_init_std",
    "logit_softcap",
    "rope_base",
    "qk_gain_init",
}
OPTIMIZER_FIELDS = {
    "tied_embed_lr",
    "matrix_lr",
    "scalar_lr",
    "muon_momentum",
    "muon_backend_steps",
    "muon_momentum_warmup_start",
    "muon_momentum_warmup_steps",
    "beta1",
    "beta2",
    "adam_eps",
    "grad_clip_norm",
}
RUNNER_FIELDS = {"status", "path", "sha256", "required_behavior"}
CONFIRMATORY_SEEDS = (20260718, 20260719, 20260720)
CONFIRMATORY_DESIGN_PATH = "PARSIMONIA_CONFIRMATORY_DESIGN.md"
SCREEN_SEEDS = (20260723, 20260724)
SCREEN_DESIGN_PATH = "PARSIMONIA_SCREEN_DESIGN.md"
# The campaign rounds bind the original pre-training freeze.  The tracked design
# document later accumulated two explicitly labelled execution amendments and the
# observed result, so its current record hash is intentionally different.
SCREEN_FROZEN_REGISTRATION_SHA256 = "fa2e3a3db6353909ab0fa862028b386fda85dc38465da5c881441c85235c67b1"
SCREEN_CURRENT_RECORD_SHA256 = "b783b2c4a6dcca123f266b6c856e069ca2acb8993273a1b5e4353e980df8fcc7"
SCREEN_ARMS = ["baseline", "acn", "router", "router_balanced"]
DISCOVERY_RESULT_SHA256 = "04f795817024280a651cb9bb6fe3a38949b27fd64ac96ad1e457d3170f8f98b4"
ROUND_FIELDS = {
    "role",
    "seed",
    "job_id",
    "status",
    "discovery_result_sha256",
    "frozen_prediction_config_sha256",
}
PROVIDER_FIELDS = {
    "provider",
    "product",
    "api_surface",
    "cloud_type",
    "rental_type",
    "gpu_type_id",
    "gpu_count",
    "minimum_vram_gb",
    "maximum_returned_cost_per_hour_usd",
    "public_reference_rate_usd_per_hour_on_2026_07_18",
    "image_tag",
    "image_digest_sha256",
    "allowed_cuda_versions",
    "container_disk_gb",
    "pod_volume_gb",
    "network_volume_id",
    "ports",
    "support_public_ip",
    "interruptible",
    "locked",
    "automatic_restart",
    "retries",
    "offer_binding",
    "acceptance_requirements",
}
OFFER_FIELDS = {
    "quote_query",
    "provider_offer_id",
    "data_center_id",
    "machine_id",
    "quoted_cost_per_hour_usd",
}
EXECUTION_FIELDS = {
    "mode",
    "attempts_per_job",
    "retries",
    "concurrency",
    "provider_terminate_after",
    "maximum_billable_seconds_per_job",
    "ready_deadline_seconds",
    "input_staging_deadline_seconds",
    "maximum_seconds_per_arm",
    "paired_workflow_deadline_seconds",
    "artifact_retrieval_deadline_seconds",
    "host_delete_deadline_seconds",
    "termination_confirmation_deadline_seconds",
    "artifact_transfer",
    "required_remote_inputs",
    "required_artifacts_per_job",
    "artifact_acceptance",
    "shutdown_sequence",
    "credentials_allowed_by_this_registration",
    "provider_calls_allowed_by_this_registration",
    "job_launch_allowed_by_this_registration",
}
JOB_FIELDS = {
    "job_id",
    "role",
    "seed",
    "arms",
    "arm_difference",
    "status",
    "maximum_billable_hours",
    "maximum_rate_usd_per_hour",
    "maximum_ancillary_usd",
    "worst_case_charge_usd",
}
LEDGER_FIELDS = {
    "currency",
    "campaign_cap_usd",
    "spent_to_date_usd",
    "reserved_job_ids",
    "reserved_worst_case_usd",
    "uncommitted_balance_usd",
    "maximum_charge_per_job_exclusive_usd",
    "charge_formula",
    "failed_or_rejected_pod_charges_count_against_cap",
}
READINESS_FIELDS = {"status", "blockers"}
AUTHORIZATION_FIELDS = {
    "authorized_by",
    "authorized_job_ids",
    "maximum_cumulative_usd",
    "authorized_at",
}
EXPECTED_CHARGE_FORMULA = (
    "gpu_count * maximum_billable_hours * maximum_rate_usd_per_hour + "
    "maximum_ancillary_usd"
)
FULL_SHA256 = re.compile(r"^[0-9a-f]{64}$")
FULL_GIT_SHA = re.compile(r"^[0-9a-f]{40}$")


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


def _boolean(value: object, label: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{label} must be boolean")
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


def _money_text(value: Decimal) -> str:
    """Render exact dollars with at least cents and without rounding."""

    whole, _, fractional = format(value, "f").partition(".")
    fractional = fractional.rstrip("0")
    if len(fractional) < 2:
        fractional += "0" * (2 - len(fractional))
    return f"{whole}.{fractional}"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _repo_file(root: Path, value: object, label: str) -> Path:
    relative = Path(_nonempty_string(value, label))
    if relative.is_absolute():
        raise ValueError(f"{label} must be repository-relative")
    resolved = (root / relative).resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(f"{label} escapes repository root") from exc
    if not resolved.is_file():
        raise ValueError(f"{label} is not an existing file")
    return resolved


def _validate_registered_file(root: Path, value: object, label: str) -> Path:
    entry = _exact(value, FILE_FIELDS, label)
    path = _repo_file(root, entry["path"], f"{label}.path")
    if not FULL_SHA256.fullmatch(str(entry["sha256"])):
        raise ValueError(f"{label}.sha256 must be a lowercase SHA-256")
    if _sha256(path) != entry["sha256"]:
        raise ValueError(f"{label}.sha256 mismatch")
    size = _positive_int(entry["bytes"], f"{label}.bytes")
    if path.stat().st_size != size:
        raise ValueError(f"{label}.bytes mismatch")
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


def _git_blob_sha256(root: Path, repository_ref: str, relative_path: str) -> str:
    process = subprocess.run(
        ["git", "show", f"{repository_ref}:{relative_path}"],
        cwd=root,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if process.returncode != 0:
        detail = process.stderr.decode(errors="replace").strip()
        raise ValueError(f"registered git blob is unavailable: {detail}")
    return hashlib.sha256(process.stdout).hexdigest()


def _nullable_sha(value: object, label: str) -> None:
    if value is not None and not FULL_SHA256.fullmatch(str(value)):
        raise ValueError(f"{label} must be null or a lowercase SHA-256")


def validate_campaign(
    campaign_path: Path,
    *,
    root: Path,
    repository_provenance_path: Path | None,
) -> dict:
    campaign = _exact(_load_json(campaign_path), CAMPAIGN_FIELDS, "campaign")
    if campaign["schema_version"] != 1:
        raise ValueError("campaign.schema_version must equal 1")
    campaign_id = _nonempty_string(campaign["campaign_id"], "campaign.campaign_id")
    if campaign["status"] != "dry_run_only_not_authorized":
        raise ValueError("campaign.status must equal dry_run_only_not_authorized")

    claim = _exact(campaign["claim_boundary"], CLAIM_FIELDS, "claim_boundary")
    _nonempty_string(claim["statement"], "claim_boundary.statement")
    _string_list(claim["forbidden_inferences"], "claim_boundary.forbidden_inferences")

    science = _exact(campaign["science_registration"], SCIENCE_FIELDS, "science_registration")
    repository_ref = _nonempty_string(science["repository_ref"], "science_registration.repository_ref")
    if not FULL_GIT_SHA.fullmatch(repository_ref):
        raise ValueError("science_registration.repository_ref must be a full lowercase git SHA")
    train_relative = _nonempty_string(science["train_source_path"], "science_registration.train_source_path")
    train_source = _repo_file(root, train_relative, "science_registration.train_source_path")
    train_sha = _nonempty_string(science["train_source_sha256"], "science_registration.train_source_sha256")
    if _sha256(train_source) != train_sha:
        raise ValueError("science_registration.train_source_sha256 mismatch in working tree")
    if repository_provenance_path is None:
        if _git(root, "branch", "--show-current") != science["required_branch"]:
            raise ValueError("current branch does not match science_registration.required_branch")
        if _git(root, "rev-parse", "--verify", f"{repository_ref}^{{commit}}") != repository_ref:
            raise ValueError("science_registration.repository_ref did not resolve exactly")
        if _git_blob_sha256(root, repository_ref, train_relative) != train_sha:
            raise ValueError("science_registration.train_source_sha256 mismatch at repository_ref")
    else:
        provenance = _exact(
            _load_json(repository_provenance_path),
            PROVENANCE_FIELDS,
            "repository_provenance",
        )
        expected_provenance = {
            "schema_version": 1,
            "required_branch": science["required_branch"],
            "repository_ref": repository_ref,
            "train_source_path": train_relative,
            "train_source_sha256": train_sha,
            "git_blob_sha256": train_sha,
        }
        if provenance != expected_provenance:
            raise ValueError("staged repository provenance does not match science registration")

    data_manifest = _repo_file(root, science["data_manifest_path"], "science_registration.data_manifest_path")
    if _sha256(data_manifest) != science["data_manifest_sha256"]:
        raise ValueError("science_registration.data_manifest_sha256 mismatch")
    _validate_registered_file(root, science["tokenizer"], "science_registration.tokenizer")
    shards = science["training_shards"]
    if not isinstance(shards, list) or len(shards) != 2:
        raise ValueError("science_registration.training_shards must contain exactly two shards")
    shard_paths = []
    for index, shard in enumerate(shards):
        path = _validate_registered_file(root, shard, f"science_registration.training_shards[{index}]")
        if not re.fullmatch(r"fineweb_train_[0-9]{6}\.bin", path.name):
            raise ValueError("registered training shards must be fineweb_train_*.bin files")
        shard_paths.append(str(path))
    if len(set(shard_paths)) != 2:
        raise ValueError("registered training shards must be unique")
    if science["forbidden_data_globs"] != ["fineweb_val_*.bin"]:
        raise ValueError("science_registration.forbidden_data_globs must forbid FineWeb validation shards")

    arms = science["arms"]
    if not isinstance(arms, list) or len(arms) != 4:
        raise ValueError("science_registration.arms must contain the four registered screen arms")
    expected_arms = [
        {"name": "baseline", "environment": {"ACN_OUTPUT": "0"}},
        {"name": "acn", "environment": {"ACN_OUTPUT": "1"}},
        {
            "name": "router",
            "environment": {"ACN_OUTPUT": "0", "READOUT_MODE": "router"},
        },
        {
            "name": "router_balanced",
            "environment": {
                "ACN_OUTPUT": "0",
                "READOUT_MODE": "router_balanced",
                "ROUTER_BALANCE_LAMBDA": "0.01",
            },
        },
    ]
    for index, arm in enumerate(arms):
        _exact(arm, ARM_FIELDS, f"science_registration.arms[{index}]")
    if arms != expected_arms:
        raise ValueError("science_registration.arms must equal the frozen four-arm registry")

    training = _exact(science["training_contract"], TRAINING_FIELDS, "training_contract")
    expected_training = {
        "model": {
            "vocab_size": 1024,
            "num_layers": 9,
            "model_dim": 512,
            "num_heads": 8,
            "num_kv_heads": 4,
            "mlp_mult": 2,
            "tie_embeddings": True,
            "tied_embed_init_std": 0.005,
            "logit_softcap": 30.0,
            "rope_base": 10000.0,
            "qk_gain_init": 1.5,
        },
        "optimizer": {
            "tied_embed_lr": 0.05,
            "matrix_lr": 0.04,
            "scalar_lr": 0.04,
            "muon_momentum": 0.95,
            "muon_backend_steps": 5,
            "muon_momentum_warmup_start": 0.85,
            "muon_momentum_warmup_steps": 500,
            "beta1": 0.9,
            "beta2": 0.95,
            "adam_eps": 1e-8,
            "grad_clip_norm": 0.0,
        },
        "iterations": 256,
        "checkpoint_step": 256,
        "world_size": 1,
        "grad_accum_steps": 8,
        "train_batch_tokens": 524288,
        "train_seq_len": 1024,
        "warmup_steps": 20,
        "warmdown_iters": 0,
        "max_wallclock_seconds": 0,
        "val_loss_every": 0,
        "validation_access_allowed": False,
        "final_validation_allowed": False,
        "checkpoint_pair_order": ["baseline", "acn"],
        "only_registered_arm_difference": "ACN_OUTPUT",
        "train_log_every": 200,
    }
    _exact(training["model"], MODEL_FIELDS, "training_contract.model")
    _exact(training["optimizer"], OPTIMIZER_FIELDS, "training_contract.optimizer")
    if training != expected_training:
        raise ValueError("training_contract differs from the registered 256-step training-only protocol")

    runner = _exact(science["checkpoint_runner"], RUNNER_FIELDS, "checkpoint_runner")
    _string_list(runner["required_behavior"], "checkpoint_runner.required_behavior")
    if runner["status"] == "missing_fail_closed":
        if runner["path"] is not None or runner["sha256"] is not None:
            raise ValueError("missing checkpoint runner must have null path and SHA-256")
        runner_ready = False
    elif runner["status"] == "implemented_hash_bound":
        runner_path = _repo_file(root, runner["path"], "checkpoint_runner.path")
        if _sha256(runner_path) != runner["sha256"]:
            raise ValueError("checkpoint_runner.sha256 mismatch")
        runner_ready = True
    else:
        raise ValueError("checkpoint_runner.status is not registered")

    rounds = science["rounds"]
    expected_round_count = 1 + len(CONFIRMATORY_SEEDS) + len(SCREEN_SEEDS)
    if not isinstance(rounds, list) or len(rounds) != expected_round_count:
        raise ValueError(
            "science_registration.rounds must contain discovery, the confirmatory pairs, "
            "and the frozen screen quads"
        )
    for index, round_entry in enumerate(rounds):
        _exact(round_entry, ROUND_FIELDS, f"science_registration.rounds[{index}]")
        _positive_int(round_entry["seed"], f"science_registration.rounds[{index}].seed")
    expected_roles = (
        ["discovery"]
        + ["untouched_confirmation"] * len(CONFIRMATORY_SEEDS)
        + ["screen"] * len(SCREEN_SEEDS)
    )
    if [entry["role"] for entry in rounds] != expected_roles:
        raise ValueError(
            "science_registration.rounds must order discovery, confirmation, then screen"
        )
    if len({entry["seed"] for entry in rounds}) != len(rounds):
        raise ValueError("discovery and confirmatory seeds must all differ")
    design_path = _repo_file(root, CONFIRMATORY_DESIGN_PATH, "confirmatory design document")
    design_sha = _sha256(design_path)
    discovery = rounds[0]
    if discovery != {
        "role": "discovery",
        "seed": 1337,
        "job_id": "parsimonia-discovery-pair-1337",
        "status": "complete_exploratory",
        "discovery_result_sha256": DISCOVERY_RESULT_SHA256,
        "frozen_prediction_config_sha256": design_sha,
    }:
        raise ValueError("discovery round differs from its frozen completed registration")
    for round_entry, seed in zip(rounds[1 : 1 + len(CONFIRMATORY_SEEDS)], CONFIRMATORY_SEEDS):
        if round_entry != {
            "role": "untouched_confirmation",
            "seed": seed,
            "job_id": f"parsimonia-untouched-pair-{seed}",
            "status": "complete_confirmed",
            "discovery_result_sha256": DISCOVERY_RESULT_SHA256,
            "frozen_prediction_config_sha256": design_sha,
        }:
            raise ValueError(
                "confirmatory rounds must match the frozen design registration exactly"
            )
    screen_design_path = _repo_file(root, SCREEN_DESIGN_PATH, "screen design document")
    screen_design_sha = _sha256(screen_design_path)
    if screen_design_sha != SCREEN_CURRENT_RECORD_SHA256:
        raise ValueError("screen design current record SHA-256 mismatch")
    for round_entry, seed in zip(rounds[1 + len(CONFIRMATORY_SEEDS) :], SCREEN_SEEDS):
        if round_entry != {
            "role": "screen",
            "seed": seed,
            "job_id": f"parsimonia-screen-quad-{seed}",
            "status": "screen_registered_not_run",
            "discovery_result_sha256": DISCOVERY_RESULT_SHA256,
            "frozen_prediction_config_sha256": SCREEN_FROZEN_REGISTRATION_SHA256,
        }:
            raise ValueError("screen rounds must match the frozen screen registration exactly")

    provider = _exact(campaign["provider_contract"], PROVIDER_FIELDS, "provider_contract")
    provider_expected = {
        "provider": "RunPod",
        "product": "GPU Cloud Pod",
        "api_surface": "RunPod GraphQL API plus direct SSH and controller watchdog",
        "cloud_type": "COMMUNITY",
        "rental_type": "ON_DEMAND_NON_INTERRUPTIBLE",
        "gpu_type_id": "NVIDIA GeForce RTX 3090",
        "gpu_count": 1,
        "minimum_vram_gb": 24,
        "maximum_returned_cost_per_hour_usd": "0.30",
        "public_reference_rate_usd_per_hour_on_2026_07_18": "0.22",
        "image_tag": "runpod/pytorch:2.1.0-py3.10-cuda11.8.0-devel-ubuntu22.04",
        "allowed_cuda_versions": ["11.8"],
        "container_disk_gb": 20,
        "pod_volume_gb": 0,
        "network_volume_id": None,
        "ports": ["22/tcp"],
        "support_public_ip": True,
        "interruptible": False,
        "locked": False,
        "automatic_restart": False,
        "retries": 0,
    }
    for key, expected in provider_expected.items():
        if provider[key] != expected:
            raise ValueError(f"provider_contract.{key} must equal {expected!r}")
    rate_ceiling = _decimal(provider["maximum_returned_cost_per_hour_usd"], "provider rate ceiling")
    _decimal(provider["public_reference_rate_usd_per_hour_on_2026_07_18"], "provider reference rate")
    digest = provider["image_digest_sha256"]
    _nullable_sha(digest, "provider_contract.image_digest_sha256")
    image_ready = digest is not None
    _string_list(provider["acceptance_requirements"], "provider_contract.acceptance_requirements")
    offer = _exact(provider["offer_binding"], OFFER_FIELDS, "provider_contract.offer_binding")
    _nonempty_string(offer["quote_query"], "provider_contract.offer_binding.quote_query")
    offer_values = [offer[key] for key in OFFER_FIELDS if key != "quote_query"]
    if all(value is None for value in offer_values):
        offer_ready = False
    elif any(value is None for value in offer_values):
        raise ValueError("provider offer binding must be entirely null or entirely populated")
    else:
        for key in ("provider_offer_id", "data_center_id", "machine_id"):
            _nonempty_string(offer[key], f"provider_contract.offer_binding.{key}")
        if _decimal(offer["quoted_cost_per_hour_usd"], "quoted provider rate") > rate_ceiling:
            raise ValueError("quoted provider rate exceeds the registered ceiling")
        offer_ready = True

    execution = _exact(campaign["execution_contract"], EXECUTION_FIELDS, "execution_contract")
    execution_expected = {
        "mode": "dry_run_only",
        "attempts_per_job": 1,
        "retries": 0,
        "concurrency": 2,
        "provider_terminate_after": "3h15m",
        "maximum_billable_seconds_per_job": 11700,
        "artifact_transfer": "scp_or_rsync_to_local_before_delete",
        "credentials_allowed_by_this_registration": False,
        "provider_calls_allowed_by_this_registration": False,
        "job_launch_allowed_by_this_registration": False,
    }
    for key, expected in execution_expected.items():
        if execution[key] != expected:
            raise ValueError(f"execution_contract.{key} must equal {expected!r}")
    for key in (
        "ready_deadline_seconds",
        "input_staging_deadline_seconds",
        "maximum_seconds_per_arm",
        "paired_workflow_deadline_seconds",
        "artifact_retrieval_deadline_seconds",
        "host_delete_deadline_seconds",
        "termination_confirmation_deadline_seconds",
    ):
        _positive_int(execution[key], f"execution_contract.{key}")
    deadlines = [
        execution["ready_deadline_seconds"],
        execution["input_staging_deadline_seconds"],
        execution["paired_workflow_deadline_seconds"],
        execution["artifact_retrieval_deadline_seconds"],
        execution["host_delete_deadline_seconds"],
        execution["termination_confirmation_deadline_seconds"],
        execution["maximum_billable_seconds_per_job"],
    ]
    if deadlines != sorted(deadlines) or len(set(deadlines)) != len(deadlines):
        raise ValueError("execution deadlines must be strictly increasing")
    if 2 * execution["maximum_seconds_per_arm"] > execution["paired_workflow_deadline_seconds"]:
        raise ValueError("paired workflow deadline must contain both maximum arm runtimes")
    for key in (
        "required_remote_inputs",
        "required_artifacts_per_job",
        "artifact_acceptance",
        "shutdown_sequence",
    ):
        _string_list(execution[key], f"execution_contract.{key}")

    jobs = campaign["jobs"]
    expected_jobs = 1 + len(CONFIRMATORY_SEEDS) + len(SCREEN_SEEDS)
    if not isinstance(jobs, list) or len(jobs) != expected_jobs:
        raise ValueError(
            "jobs must contain exactly the discovery, confirmatory, and frozen screen entries"
        )
    job_by_id = {}
    worst_case_by_id = {}
    exclusive_cap = _decimal(
        campaign["cost_ledger"]["maximum_charge_per_job_exclusive_usd"],
        "cost_ledger.maximum_charge_per_job_exclusive_usd",
    )
    for index, job in enumerate(jobs):
        _exact(job, JOB_FIELDS, f"jobs[{index}]")
        job_id = _nonempty_string(job["job_id"], f"jobs[{index}].job_id")
        if job_id in job_by_id:
            raise ValueError("job IDs must be unique")
        registered_arm_names = [arm["name"] for arm in arms]
        job_arms = job["arms"]
        if (
            not isinstance(job_arms, list)
            or len(job_arms) < 2
            or len(set(job_arms)) != len(job_arms)
            or any(name not in registered_arm_names for name in job_arms)
        ):
            raise ValueError("job arms must be distinct registered arm names")
        if job["role"] == "screen":
            if job_arms != SCREEN_ARMS:
                raise ValueError("screen jobs must run exactly the frozen four arms")
            if job["arm_difference"] != "READOUT_MODE":
                raise ValueError("screen jobs differ only in READOUT_MODE")
        else:
            if job_arms != ["baseline", "acn"]:
                raise ValueError("paired jobs must contain the baseline/ACN arms")
            if job["arm_difference"] != "ACN_OUTPUT":
                raise ValueError("paired jobs differ only in ACN_OUTPUT")
        hours = _decimal(job["maximum_billable_hours"], f"jobs[{index}].maximum_billable_hours")
        job_rate = _decimal(job["maximum_rate_usd_per_hour"], f"jobs[{index}].maximum_rate")
        ancillary = _decimal(job["maximum_ancillary_usd"], f"jobs[{index}].maximum_ancillary", allow_zero=True)
        registered_worst = _decimal(job["worst_case_charge_usd"], f"jobs[{index}].worst_case_charge")
        computed_worst = Decimal(provider["gpu_count"]) * hours * job_rate + ancillary
        if job_rate > rate_ceiling:
            raise ValueError("job rate ceiling exceeds the provider rate ceiling")
        if computed_worst != registered_worst:
            raise ValueError(f"{job_id}: worst-case charge mismatch")
        if computed_worst >= exclusive_cap:
            raise ValueError(f"{job_id}: worst-case charge must be strictly below the per-job cap")
        if hours * Decimal(3600) != Decimal(execution["maximum_billable_seconds_per_job"]):
            raise ValueError(f"{job_id}: billable hours disagree with execution timeout")
        job_by_id[job_id] = job
        worst_case_by_id[job_id] = computed_worst
    for round_entry in rounds:
        job = job_by_id.get(round_entry["job_id"])
        if job is None:
            raise ValueError("every registered round must map to one job")
        for field in ("role", "seed", "status"):
            if job[field] != round_entry[field]:
                raise ValueError(f"round and job disagree on {field}")

    ledger = _exact(campaign["cost_ledger"], LEDGER_FIELDS, "cost_ledger")
    if ledger["currency"] != "USD" or ledger["charge_formula"] != EXPECTED_CHARGE_FORMULA:
        raise ValueError("cost ledger currency or charge formula is not registered")
    if _boolean(ledger["failed_or_rejected_pod_charges_count_against_cap"], "failed charge accounting") is not True:
        raise ValueError("failed or rejected Pod charges must count against the cap")
    campaign_cap = _decimal(ledger["campaign_cap_usd"], "cost_ledger.campaign_cap_usd")
    spent = _decimal(ledger["spent_to_date_usd"], "cost_ledger.spent_to_date_usd", allow_zero=True)
    if campaign_cap != Decimal("10.00"):
        raise ValueError("cost_ledger.campaign_cap_usd must equal 10.00")
    reserved_ids = ledger["reserved_job_ids"]
    if not isinstance(reserved_ids, list) or reserved_ids != [job["job_id"] for job in jobs]:
        raise ValueError("cost_ledger.reserved_job_ids must exactly match the registered jobs")
    reserved = sum((worst_case_by_id[job_id] for job_id in reserved_ids), Decimal("0"))
    if _decimal(ledger["reserved_worst_case_usd"], "reserved worst case") != reserved:
        raise ValueError("cost_ledger.reserved_worst_case_usd mismatch")
    uncommitted = campaign_cap - spent - reserved
    if uncommitted < 0:
        raise ValueError("cost ledger exceeds the central campaign cap")
    if _decimal(ledger["uncommitted_balance_usd"], "uncommitted balance", allow_zero=True) != uncommitted:
        raise ValueError("cost_ledger.uncommitted_balance_usd mismatch")

    readiness = _exact(campaign["launch_readiness"], READINESS_FIELDS, "launch_readiness")
    if readiness["status"] != "blocked_fail_closed":
        raise ValueError("launch_readiness.status must remain blocked_fail_closed")
    blockers = _string_list(readiness["blockers"], "launch_readiness.blockers")
    if not blockers:
        raise ValueError("launch readiness must enumerate blockers")

    authorization = _exact(campaign["authorization"], AUTHORIZATION_FIELDS, "authorization")
    authorization_values = list(authorization.values())
    if all(value is None for value in authorization_values):
        authorization_state = "absent"
    elif any(value is None for value in authorization_values):
        raise ValueError("authorization must be entirely null or entirely populated")
    else:
        _nonempty_string(authorization["authorized_by"], "authorization.authorized_by")
        _nonempty_string(authorization["authorized_at"], "authorization.authorized_at")
        ids = authorization["authorized_job_ids"]
        if not isinstance(ids, list) or not ids or any(job_id not in job_by_id for job_id in ids):
            raise ValueError("authorization.authorized_job_ids must select registered jobs")
        if _decimal(authorization["maximum_cumulative_usd"], "authorized maximum") > campaign_cap:
            raise ValueError("authorization exceeds the central campaign cap")
        authorization_state = "recorded_but_not_executable_by_this_preflight"

    return {
        "campaign_id": campaign_id,
        "science_binding": "valid",
        "discovery_seed": discovery["seed"],
        "untouched_seeds": [entry["seed"] for entry in rounds[1 : 1 + len(CONFIRMATORY_SEEDS)]],
        "screen_seeds": [entry["seed"] for entry in rounds[1 + len(CONFIRMATORY_SEEDS) :]],
        "untouched_seed_status": "complete_confirmed",
        "checkpoint_runner_ready": runner_ready,
        "immutable_image_ready": image_ready,
        "provider_offer_ready": offer_ready,
        "per_job_worst_case_usd": {
            job_id: _money_text(value) for job_id, value in worst_case_by_id.items()
        },
        "every_job_strictly_below_one_usd": all(
            value < exclusive_cap for value in worst_case_by_id.values()
        ),
        "campaign_cap_usd": _money_text(campaign_cap),
        "reserved_worst_case_usd": _money_text(reserved),
        "uncommitted_balance_usd": _money_text(uncommitted),
        "authorization": authorization_state,
        "launch_permitted_by_preflight": False,
    }


def audit_local_readiness(campaign_path: Path, *, root: Path) -> dict:
    validation = validate_campaign(
        campaign_path, root=root, repository_provenance_path=None
    )
    runpod_key_present = bool(os.environ.get("RUNPOD_API_KEY"))
    tools = {
        name: shutil.which(name) is not None
        for name in ("curl", "docker", "tar", "scp", "ssh")
    }
    ssh_dir = Path.home() / ".ssh"
    public_key_count = len(list(ssh_dir.glob("*.pub"))) if ssh_dir.is_dir() else 0
    blockers = []
    if not runpod_key_present:
        blockers.append("RUNPOD_API_KEY is absent or empty")
    if not tools["tar"] or not tools["ssh"]:
        blockers.append("SSH/tar artifact transfer tooling is incomplete")
    if public_key_count == 0:
        blockers.append("no SSH public key was found")
    if not validation["checkpoint_runner_ready"]:
        blockers.append("checkpoint-only runner is not registered")
    if not validation["immutable_image_ready"]:
        blockers.append("immutable image digest is not registered")
    if not validation["provider_offer_ready"]:
        blockers.append("provider quote and offer are not registered")
    if validation["authorization"] == "absent":
        blockers.append("launch authorization is absent")
    return {
        "campaign_id": validation["campaign_id"],
        "network_contact_performed": False,
        "credential_material_present_unverified": runpod_key_present,
        "tools": tools,
        "ssh_public_key_count": public_key_count,
        "graphql_api_materially_possible_but_unverified": runpod_key_present and tools["curl"],
        "launch_ready": False,
        "blockers": blockers,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("dry-run", "audit-local"):
        command_parser = subparsers.add_parser(command)
        command_parser.add_argument("--campaign", type=Path, required=True)
    args = parser.parse_args()
    root = Path.cwd().resolve()
    campaign_path = args.campaign.resolve()
    try:
        campaign_path.relative_to(root)
    except ValueError as exc:
        raise ValueError("campaign path must stay within repository root") from exc
    if args.command == "dry-run":
        result = validate_campaign(
            campaign_path, root=root, repository_provenance_path=None
        )
    else:
        result = audit_local_readiness(campaign_path, root=root)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
