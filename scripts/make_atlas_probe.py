#!/usr/bin/env python3
"""Create a deterministic, training-only hidden-state probe."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from parsimonia.probe import (
    PROBE_SCHEMA_NAME,
    PROBE_SCHEMA_VERSION,
    load_json_no_duplicates,
    sha256_file,
)


_KEYS = {
    "schema_name",
    "schema_version",
    "source_shard",
    "source_shard_sha256",
    "source_split_role",
    "tokens_output",
    "positions_output",
    "manifest_output",
    "context_length",
    "n_contexts",
    "positions_per_context",
    "minimum_position",
    "seed",
}


def _sha256(path: Path) -> str:
    return sha256_file(path)


def _load_config(path: Path) -> dict:
    config = load_json_no_duplicates(path)
    if set(config) != _KEYS:
        raise ValueError(f"probe config keys must be exactly {sorted(_KEYS)}")
    if config["schema_name"] != PROBE_SCHEMA_NAME:
        raise ValueError(f"probe schema_name must equal {PROBE_SCHEMA_NAME!r}")
    if config["schema_version"] != PROBE_SCHEMA_VERSION:
        raise ValueError(f"probe schema_version must equal {PROBE_SCHEMA_VERSION}")
    if config["source_split_role"] != "training":
        raise ValueError("source_split_role must equal 'training'")
    return config


def _read_shard(path: Path) -> np.ndarray:
    header = np.fromfile(path, dtype="<i4", count=256)
    if header.size != 256 or int(header[0]) != 20240520 or int(header[1]) != 1:
        raise ValueError("unexpected FineWeb shard header")
    n_tokens = int(header[2])
    expected_bytes = 256 * np.dtype("<i4").itemsize + n_tokens * np.dtype("<u2").itemsize
    if path.stat().st_size != expected_bytes:
        raise ValueError("FineWeb shard size does not match its header")
    return np.memmap(path, dtype="<u2", mode="r", offset=1024, shape=(n_tokens,))


def make_probe(config_path: Path) -> dict:
    config = _load_config(config_path)
    shard = Path(config["source_shard"])
    if not shard.is_absolute() or not shard.is_file():
        raise ValueError("source_shard must be an existing absolute file")
    if not shard.name.startswith("fineweb_train_") or shard.suffix != ".bin":
        raise ValueError("source_shard must be named fineweb_train_*.bin")
    shard_sha = _sha256(shard)
    if shard_sha != config["source_shard_sha256"]:
        raise ValueError("source shard SHA-256 mismatch")

    context_length = int(config["context_length"])
    n_contexts = int(config["n_contexts"])
    positions_per_context = int(config["positions_per_context"])
    minimum_position = int(config["minimum_position"])
    if context_length <= 0 or n_contexts <= 0 or positions_per_context <= 0:
        raise ValueError("probe sizes must be positive")
    if not 0 <= minimum_position < context_length:
        raise ValueError("minimum_position must fall within each context")
    available_positions = context_length - minimum_position
    if positions_per_context > available_positions:
        raise ValueError("positions_per_context exceeds the allowed position range")

    stored_length = context_length + 1
    tokens = _read_shard(shard)
    candidate_offsets = np.arange(0, len(tokens) - stored_length + 1, stored_length)
    if n_contexts > len(candidate_offsets):
        raise ValueError("not enough disjoint contexts in source shard")
    rng = np.random.default_rng(int(config["seed"]))
    offsets = np.sort(rng.choice(candidate_offsets, size=n_contexts, replace=False))
    contexts = np.stack([tokens[offset : offset + stored_length] for offset in offsets])
    positions = np.concatenate([
        np.column_stack([
            np.full(positions_per_context, context_index, dtype=np.int64),
            np.sort(
                rng.choice(
                    np.arange(minimum_position, context_length),
                    size=positions_per_context,
                    replace=False,
                )
            ),
        ])
        for context_index in range(n_contexts)
    ])

    tokens_output = Path(config["tokens_output"])
    positions_output = Path(config["positions_output"])
    manifest_output = Path(config["manifest_output"])
    for output in (tokens_output, positions_output, manifest_output):
        if not output.is_absolute():
            raise ValueError("all probe outputs must be absolute paths")
        output.parent.mkdir(parents=True, exist_ok=True)

    token_tmp = tokens_output.with_name(tokens_output.name + ".tmp")
    position_tmp = positions_output.with_name(positions_output.name + ".tmp")
    with token_tmp.open("wb") as handle:
        np.save(handle, np.asarray(contexts, dtype=np.uint16), allow_pickle=False)
    with position_tmp.open("wb") as handle:
        np.save(handle, positions, allow_pickle=False)
    os.replace(token_tmp, tokens_output)
    os.replace(position_tmp, positions_output)

    manifest = {
        "schema_name": PROBE_SCHEMA_NAME,
        "schema_version": PROBE_SCHEMA_VERSION,
        "source_shard": str(shard),
        "source_shard_sha256": shard_sha,
        "source_split_role": "training",
        "tokens_path": str(tokens_output),
        "tokens_sha256": _sha256(tokens_output),
        "positions_path": str(positions_output),
        "positions_sha256": _sha256(positions_output),
        "context_offsets": offsets.tolist(),
        "input_context_length": context_length,
        "stored_tokens_per_context": stored_length,
        "n_contexts": n_contexts,
        "positions_per_context": positions_per_context,
        "minimum_position": minimum_position,
        "seed": int(config["seed"]),
        "split_role": "training_probe_only",
    }
    manifest_tmp = manifest_output.with_name(manifest_output.name + ".tmp")
    manifest_tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(manifest_tmp, manifest_output)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    manifest = make_probe(args.config)
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
