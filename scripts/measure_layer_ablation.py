#!/usr/bin/env python3
"""Measure block identity-bypass damage on a registered training probe."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from parsimonia.ablation import (
    ABLATION_SCHEMA_VERSION,
    INTERVENTION,
    LOSS,
    aggregate_ablation,
)
from parsimonia.probe import load_json_no_duplicates, load_probe_manifest, sha256_file
from scripts.capture_atlas import _DTYPES, _MODEL_KEYS, _build_model, _verified_file


CONFIG_SCHEMA_NAME = "parsimonia.layer_ablation_config"
_CONFIG_KEYS = {
    "schema_name",
    "schema_version",
    "arm",
    "seed",
    "training_step",
    "checkpoint_path",
    "checkpoint_sha256",
    "probe_manifest_path",
    "probe_manifest_sha256",
    "output_path",
    "train_gpt_sha256",
    "device",
    "dtype",
    "measurement_batch_size",
    "compile_ablation",
    "bootstrap_draws",
    "bootstrap_seed",
    "intervention",
    "loss",
    "model",
}


def load_config(path: Path) -> dict:
    config = load_json_no_duplicates(path)
    if set(config) != _CONFIG_KEYS:
        raise ValueError(f"ablation config keys must be exactly {sorted(_CONFIG_KEYS)}")
    if config["schema_name"] != CONFIG_SCHEMA_NAME:
        raise ValueError(f"schema_name must equal {CONFIG_SCHEMA_NAME!r}")
    if config["schema_version"] != ABLATION_SCHEMA_VERSION:
        raise ValueError(f"schema_version must equal {ABLATION_SCHEMA_VERSION}")
    if set(config["model"]) != _MODEL_KEYS:
        raise ValueError(f"model config keys must be exactly {sorted(_MODEL_KEYS)}")
    if config["dtype"] not in _DTYPES:
        raise ValueError(f"dtype must be one of {sorted(_DTYPES)}")
    if not isinstance(config["compile_ablation"], bool):
        raise TypeError("compile_ablation must be boolean")
    if config["intervention"] != INTERVENTION or config["loss"] != LOSS:
        raise ValueError("intervention and loss must match the registered literals")
    if int(config["measurement_batch_size"]) <= 0:
        raise ValueError("measurement_batch_size must be positive")
    if int(config["bootstrap_draws"]) <= 0:
        raise ValueError("bootstrap_draws must be positive")
    return config


def measure_from_config(config_path: Path) -> dict:
    config = load_config(config_path)
    train_source = REPO_ROOT / "train_gpt.py"
    if sha256_file(train_source) != config["train_gpt_sha256"]:
        raise ValueError("train_gpt.py SHA-256 mismatch")
    checkpoint = _verified_file(
        config["checkpoint_path"], config["checkpoint_sha256"], "checkpoint_path"
    )
    token_ids, positions, probe_manifest = load_probe_manifest(
        Path(config["probe_manifest_path"]), config["probe_manifest_sha256"]
    )
    output_path = Path(config["output_path"])
    if not output_path.is_absolute():
        raise ValueError("output_path must be absolute")
    if token_ids.min() < 0 or token_ids.max() >= int(config["model"]["vocab_size"]):
        raise ValueError("probe token IDs fall outside model vocabulary")

    input_ids = token_ids[:, :-1]
    target_ids = token_ids[:, 1:]
    device = torch.device(config["device"])
    model = _build_model(config, checkpoint, device)
    masked_forward = model.forward_layer_ablation
    if config["compile_ablation"]:
        masked_forward = torch.compile(masked_forward, dynamic=False, fullgraph=True)

    n_contexts, input_length = input_ids.shape
    n_layers = int(config["model"]["num_layers"])
    reference_nll = np.empty((n_contexts, input_length), dtype=np.float32)
    ablated_nll = np.empty((n_layers, n_contexts, input_length), dtype=np.float32)
    all_kept = torch.ones(n_layers, dtype=torch.bool, device=device)
    batch_size = int(config["measurement_batch_size"])
    with torch.no_grad():
        for start in range(0, n_contexts, batch_size):
            stop = min(start + batch_size, n_contexts)
            inputs = torch.from_numpy(input_ids[start:stop].astype(np.int64, copy=False)).to(device)
            targets = torch.from_numpy(target_ids[start:stop].astype(np.int64, copy=False)).to(device)
            reference_nll[start:stop] = masked_forward(inputs, targets, all_kept).float().cpu().numpy()
            for layer_index in range(n_layers):
                keep_mask = all_kept.clone()
                keep_mask[layer_index] = False
                ablated_nll[layer_index, start:stop] = (
                    masked_forward(inputs, targets, keep_mask).float().cpu().numpy()
                )

    layer_names = [f"block_{index:02d}" for index in range(n_layers)]
    result = aggregate_ablation(
        reference_nll,
        ablated_nll,
        positions,
        layer_names,
        bootstrap_draws=int(config["bootstrap_draws"]),
        seed=int(config["bootstrap_seed"]),
    )
    result.update({
        "arm": config["arm"],
        "seed": int(config["seed"]),
        "training_step": int(config["training_step"]),
        "checkpoint_sha256": config["checkpoint_sha256"],
        "probe_manifest_sha256": config["probe_manifest_sha256"],
        "token_ids_sha256": probe_manifest["tokens_sha256"],
        "positions_sha256": probe_manifest["positions_sha256"],
        "train_gpt_sha256": config["train_gpt_sha256"],
        "model": config["model"],
        "dtype": config["dtype"],
    })
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(output_path.name + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, output_path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(measure_from_config(args.config), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
