"""Strict loader for hash-bound, training-only next-token probes."""

from __future__ import annotations

import fnmatch
import hashlib
import json
from pathlib import Path

import numpy as np


PROBE_SCHEMA_NAME = "parsimonia.training_probe"
PROBE_SCHEMA_VERSION = 2
PROBE_MANIFEST_KEYS = {
    "schema_name",
    "schema_version",
    "source_shard",
    "source_shard_sha256",
    "source_split_role",
    "tokens_path",
    "tokens_sha256",
    "positions_path",
    "positions_sha256",
    "context_offsets",
    "input_context_length",
    "stored_tokens_per_context",
    "n_contexts",
    "positions_per_context",
    "minimum_position",
    "seed",
    "split_role",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json_no_duplicates(path: Path) -> dict:
    def object_pairs(pairs: list[tuple[str, object]]) -> dict:
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    value = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=object_pairs)
    if not isinstance(value, dict):
        raise TypeError("JSON root must be an object")
    return value


def _verified_array(path_value: str, expected_sha: str, label: str) -> tuple[Path, np.ndarray]:
    path = Path(path_value)
    if not path.is_absolute() or not path.is_file():
        raise ValueError(f"{label} must be an existing absolute file")
    if sha256_file(path) != expected_sha:
        raise ValueError(f"{label} SHA-256 mismatch")
    return path, np.load(path, allow_pickle=False)


def load_probe_manifest(
    manifest_path: Path,
    expected_sha256: str,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Load and validate one v2 training probe and its aligned target token."""
    path = Path(manifest_path)
    if not path.is_absolute() or not path.is_file():
        raise ValueError("probe_manifest_path must be an existing absolute file")
    if sha256_file(path) != expected_sha256:
        raise ValueError("probe manifest SHA-256 mismatch")
    manifest = load_json_no_duplicates(path)
    if set(manifest) != PROBE_MANIFEST_KEYS:
        raise ValueError(f"probe manifest keys must be exactly {sorted(PROBE_MANIFEST_KEYS)}")
    if manifest["schema_name"] != PROBE_SCHEMA_NAME:
        raise ValueError(f"probe schema_name must equal {PROBE_SCHEMA_NAME!r}")
    if manifest["schema_version"] != PROBE_SCHEMA_VERSION:
        raise ValueError(f"probe schema_version must equal {PROBE_SCHEMA_VERSION}")
    if manifest["source_split_role"] != "training":
        raise ValueError("probe source_split_role must equal 'training'")
    if manifest["split_role"] != "training_probe_only":
        raise ValueError("probe split_role must equal 'training_probe_only'")
    source = Path(manifest["source_shard"])
    if not source.is_absolute() or not fnmatch.fnmatch(source.name, "fineweb_train_*.bin"):
        raise ValueError("source_shard must be an absolute fineweb_train_*.bin path")

    _, token_ids = _verified_array(
        manifest["tokens_path"], manifest["tokens_sha256"], "probe tokens_path"
    )
    _, positions = _verified_array(
        manifest["positions_path"], manifest["positions_sha256"], "probe positions_path"
    )
    input_length = int(manifest["input_context_length"])
    stored_length = int(manifest["stored_tokens_per_context"])
    n_contexts = int(manifest["n_contexts"])
    positions_per_context = int(manifest["positions_per_context"])
    if input_length <= 0 or stored_length != input_length + 1:
        raise ValueError("probe must store exactly input_context_length + 1 tokens")
    if n_contexts <= 0 or positions_per_context <= 0:
        raise ValueError("probe context counts must be positive")
    if token_ids.shape != (n_contexts, stored_length) or not np.issubdtype(token_ids.dtype, np.integer):
        raise ValueError("probe tokens must be integer [n_contexts, input_context_length + 1]")
    if positions.shape != (n_contexts * positions_per_context, 2):
        raise ValueError("probe positions shape disagrees with the manifest")
    if not np.issubdtype(positions.dtype, np.integer):
        raise TypeError("probe positions must contain integer [context, position] rows")
    if (positions < 0).any():
        raise ValueError("probe positions cannot be negative")
    if positions.tolist() != sorted(positions.tolist()):
        raise ValueError("probe positions must be lexicographically ordered")
    if len({tuple(row) for row in positions.tolist()}) != len(positions):
        raise ValueError("probe positions must be unique")
    if (positions[:, 0] >= n_contexts).any() or (positions[:, 1] >= input_length).any():
        raise ValueError("probe positions exceed the aligned input bounds")
    counts = np.bincount(positions[:, 0], minlength=n_contexts)
    if not np.array_equal(counts, np.full(n_contexts, positions_per_context)):
        raise ValueError("every probe context must contribute the registered number of positions")
    offsets = manifest["context_offsets"]
    if (
        not isinstance(offsets, list)
        or len(offsets) != n_contexts
        or any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in offsets)
        or len(set(offsets)) != n_contexts
    ):
        raise ValueError("context_offsets must contain unique nonnegative integers")
    return token_ids, positions.astype(np.int64, copy=False), manifest
