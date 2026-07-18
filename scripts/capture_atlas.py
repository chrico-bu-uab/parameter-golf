#!/usr/bin/env python3
"""Capture aligned layer trajectories from a frozen Parameter Golf checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from parsimonia.atlas import SCHEMA_VERSION, save_trace_archive
from train_gpt import CastedLinear, GPT, restore_low_dim_params_to_fp32


_CONFIG_KEYS = {
    "schema_version",
    "arm",
    "seed",
    "training_step",
    "checkpoint_path",
    "checkpoint_sha256",
    "token_ids_path",
    "token_ids_sha256",
    "positions_path",
    "positions_sha256",
    "output_path",
    "train_gpt_sha256",
    "device",
    "dtype",
    "capture_batch_size",
    "compile_atlas",
    "model",
}
_MODEL_KEYS = {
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
    "acn_output",
}
_DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verified_file(value: str, expected_sha: str, label: str) -> Path:
    path = Path(value)
    if not path.is_absolute() or not path.is_file():
        raise ValueError(f"{label} must be an existing absolute file")
    actual_sha = _sha256(path)
    if actual_sha != expected_sha:
        raise ValueError(f"{label} SHA-256 mismatch")
    return path


def load_config(path: Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    if set(config) != _CONFIG_KEYS:
        raise ValueError(f"capture config keys must be exactly {sorted(_CONFIG_KEYS)}")
    if config["schema_version"] != SCHEMA_VERSION:
        raise ValueError(f"capture schema_version must equal {SCHEMA_VERSION}")
    if set(config["model"]) != _MODEL_KEYS:
        raise ValueError(f"model config keys must be exactly {sorted(_MODEL_KEYS)}")
    if config["dtype"] not in _DTYPES:
        raise ValueError(f"dtype must be one of {sorted(_DTYPES)}")
    if not isinstance(config["compile_atlas"], bool):
        raise TypeError("compile_atlas must be boolean")
    if int(config["capture_batch_size"]) <= 0:
        raise ValueError("capture_batch_size must be positive")
    return config


def _build_model(config: dict, checkpoint_path: Path, device: torch.device) -> GPT:
    model = GPT(**config["model"]).to(device)
    dtype = _DTYPES[config["dtype"]]
    if dtype == torch.bfloat16:
        model.bfloat16()
        for module in model.modules():
            if isinstance(module, CastedLinear):
                module.float()
        restore_low_dim_params_to_fp32(model)
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not all(isinstance(name, str) for name in state):
        raise TypeError("checkpoint must be a state_dict with string keys")
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def capture_from_config(config_path: Path) -> dict:
    config = load_config(config_path)
    train_source = REPO_ROOT / "train_gpt.py"
    if _sha256(train_source) != config["train_gpt_sha256"]:
        raise ValueError("train_gpt.py SHA-256 mismatch")
    checkpoint = _verified_file(
        config["checkpoint_path"], config["checkpoint_sha256"], "checkpoint_path"
    )
    token_path = _verified_file(
        config["token_ids_path"], config["token_ids_sha256"], "token_ids_path"
    )
    position_path = _verified_file(
        config["positions_path"], config["positions_sha256"], "positions_path"
    )
    output_path = Path(config["output_path"])
    if not output_path.is_absolute():
        raise ValueError("output_path must be absolute")

    token_ids = np.load(token_path, allow_pickle=False)
    positions = np.load(position_path, allow_pickle=False)
    if token_ids.ndim != 2 or not np.issubdtype(token_ids.dtype, np.integer):
        raise ValueError("token_ids must be a two-dimensional integer array")
    if positions.ndim != 2 or positions.shape[1] != 2 or not np.issubdtype(positions.dtype, np.integer):
        raise ValueError("positions must contain integer [context, position] rows")
    if len({tuple(row) for row in positions.tolist()}) != len(positions):
        raise ValueError("positions must be unique")
    if positions.tolist() != sorted(positions.tolist()):
        raise ValueError("positions must be lexicographically ordered")
    if (positions < 0).any():
        raise ValueError("positions cannot be negative")
    if (positions[:, 0] >= token_ids.shape[0]).any() or (positions[:, 1] >= token_ids.shape[1]).any():
        raise ValueError("positions exceed the token probe bounds")
    if token_ids.min() < 0 or token_ids.max() >= int(config["model"]["vocab_size"]):
        raise ValueError("token_ids fall outside model vocabulary")

    device = torch.device(config["device"])
    model = _build_model(config, checkpoint, device)
    atlas_forward = model.forward_atlas
    if config["compile_atlas"]:
        atlas_forward = torch.compile(atlas_forward, dynamic=False, fullgraph=True)

    batch_size = int(config["capture_batch_size"])
    stage_chunks: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(token_ids), batch_size):
            stop = min(start + batch_size, len(token_ids))
            batch = torch.from_numpy(token_ids[start:stop].astype(np.int64, copy=False)).to(device)
            states = atlas_forward(batch)
            mask = (positions[:, 0] >= start) & (positions[:, 0] < stop)
            selected = positions[mask]
            if len(selected):
                local_contexts = torch.from_numpy(selected[:, 0] - start).to(device)
                local_positions = torch.from_numpy(selected[:, 1]).to(device)
                picked = states[local_contexts, local_positions]
                stage_chunks.append(picked.detach().float().cpu().numpy())

    if not stage_chunks:
        raise ValueError("probe selected no hidden states")
    samples_by_stage = np.concatenate(stage_chunks, axis=0)
    if samples_by_stage.shape[0] != len(positions):
        raise RuntimeError("capture row count does not match the registered positions")
    trace = samples_by_stage.transpose(1, 0, 2)
    layer_names = ["embedding"] + [
        f"block_{index:02d}" for index in range(int(config["model"]["num_layers"]))
    ] + ["readout"]
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "arm": config["arm"],
        "seed": int(config["seed"]),
        "training_step": int(config["training_step"]),
        "checkpoint_sha256": config["checkpoint_sha256"],
        "token_ids_sha256": config["token_ids_sha256"],
        "positions_sha256": config["positions_sha256"],
        "train_gpt_sha256": config["train_gpt_sha256"],
        "model": config["model"],
        "dtype": config["dtype"],
        "stage_order": layer_names,
        "split_role": "training_probe_only",
    }
    save_trace_archive(output_path, trace, positions, layer_names, metadata)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(capture_from_config(args.config), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
