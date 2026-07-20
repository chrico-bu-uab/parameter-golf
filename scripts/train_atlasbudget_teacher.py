#!/usr/bin/env python3
"""Train one validation-free AtlasBudget A1 baseline teacher from an exact config."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from parsimonia.probe import load_json_no_duplicates, sha256_file
from scripts.train_parsimonia_checkpoints import (
    INFLUENTIAL_ENVIRONMENT,
    MODEL_FIELDS,
    OPTIMIZER_FIELDS,
    _atomic_checkpoint,
    _atomic_json,
    enforce_registered_determinism,
    train_arm_core,
)


CONFIG_SCHEMA_NAME = "atlasbudget.teacher_training_config"
RESULT_SCHEMA_NAME = "atlasbudget.teacher_training_result"
SCHEMA_VERSION = 1
REGISTERED_SEEDS = (20260801, 20260802, 20260803, 20260804, 20260805, 20260806, 20260807)
_CONFIG_KEYS = {
    "schema_name",
    "schema_version",
    "seed",
    "design_path",
    "design_sha256",
    "repository_provenance_path",
    "repository_provenance_sha256",
    "train_source_path",
    "train_source_sha256",
    "training_core_path",
    "training_core_sha256",
    "training_shards",
    "tokenizer",
    "training",
    "device",
    "dtype",
    "compile_model",
    "output_directory",
}
_PROVENANCE_KEYS = {"schema_version", "repository", "branch", "commit"}
_SHARD_KEYS = {"path", "sha256", "bytes"}
_TOKENIZER_KEYS = {"path", "sha256", "bytes"}
_TRAINING_KEYS = {
    "model",
    "optimizer",
    "iterations",
    "checkpoint_step",
    "warmup_steps",
    "train_batch_tokens",
    "train_seq_len",
    "grad_accum_steps",
    "train_log_every",
    "validation_access_allowed",
}
_REGISTERED_MODEL = {
    "vocab_size": 1024,
    "num_layers": 9,
    "model_dim": 512,
    "num_heads": 8,
    "num_kv_heads": 4,
    "mlp_mult": 2,
    "tie_embeddings": True,
    "tied_embed_init_std": 0.005,
    "logit_softcap": 30.0,
    "rope_base": 10_000.0,
    "qk_gain_init": 1.5,
}
_REGISTERED_OPTIMIZER = {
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
}


def _verified_file(path_value: str, sha256: str, bytes_value: int | None, label: str) -> Path:
    path = Path(path_value)
    if not path.is_absolute() or not path.is_file() or path.is_symlink():
        raise ValueError(f"{label} must be an existing absolute regular file")
    if bytes_value is not None:
        if isinstance(bytes_value, bool) or not isinstance(bytes_value, int) or bytes_value <= 0:
            raise ValueError(f"{label} bytes must be a positive integer")
        if path.stat().st_size != bytes_value:
            raise ValueError(f"{label} byte count mismatch")
    if sha256_file(path) != sha256:
        raise ValueError(f"{label} SHA-256 mismatch")
    return path


def load_config(config_path: Path) -> tuple[dict, list[Path], Path]:
    config = load_json_no_duplicates(config_path)
    if set(config) != _CONFIG_KEYS:
        raise ValueError(f"teacher config keys must be exactly {sorted(_CONFIG_KEYS)}")
    if (
        config["schema_name"] != CONFIG_SCHEMA_NAME
        or config["schema_version"] != SCHEMA_VERSION
    ):
        raise ValueError("teacher config schema mismatch")
    if config["seed"] not in REGISTERED_SEEDS:
        raise ValueError("teacher seed is not registered for AtlasBudget A1")
    if config["device"] != "cuda:0" or config["dtype"] != "bfloat16":
        raise ValueError("production A1 teacher training requires cuda:0 and bfloat16")
    if config["compile_model"] is not True:
        raise ValueError("production A1 teacher training requires compile_model=true")

    _verified_file(config["design_path"], config["design_sha256"], None, "A1 design")
    provenance_path = _verified_file(
        config["repository_provenance_path"],
        config["repository_provenance_sha256"],
        None,
        "repository provenance",
    )
    provenance = load_json_no_duplicates(provenance_path)
    if set(provenance) != _PROVENANCE_KEYS or provenance["schema_version"] != 1:
        raise ValueError("repository provenance schema mismatch")
    if provenance["repository"] != "parameter-golf" or provenance["branch"] != "research/parsimonia":
        raise ValueError("repository provenance identity mismatch")
    if (
        not isinstance(provenance["commit"], str)
        or len(provenance["commit"]) != 40
        or any(character not in "0123456789abcdef" for character in provenance["commit"])
    ):
        raise ValueError("repository provenance commit must be a full lowercase Git SHA")

    train_source = _verified_file(
        config["train_source_path"], config["train_source_sha256"], None, "train source"
    )
    training_core = _verified_file(
        config["training_core_path"], config["training_core_sha256"], None, "training core"
    )
    if train_source != (REPO_ROOT / "train_gpt.py").resolve():
        raise ValueError("train_source_path must identify the shipped train_gpt.py")
    if training_core != (REPO_ROOT / "scripts/train_parsimonia_checkpoints.py").resolve():
        raise ValueError("training_core_path must identify the proven Parsimonia runner")

    if not isinstance(config["training_shards"], list) or len(config["training_shards"]) != 2:
        raise ValueError("A1 requires exactly the two registered training shards")
    shard_paths: list[Path] = []
    expected_names = ("fineweb_train_000000.bin", "fineweb_train_000001.bin")
    for index, (item, expected_name) in enumerate(
        zip(config["training_shards"], expected_names, strict=True)
    ):
        if not isinstance(item, dict) or set(item) != _SHARD_KEYS:
            raise ValueError("training shard rows must have exact path/hash/bytes keys")
        path = _verified_file(item["path"], item["sha256"], item["bytes"], f"training shard {index}")
        if path.name != expected_name:
            raise ValueError("A1 training shard order or identity mismatch")
        shard_paths.append(path)

    tokenizer = config["tokenizer"]
    if not isinstance(tokenizer, dict) or set(tokenizer) != _TOKENIZER_KEYS:
        raise ValueError("tokenizer must have exact path/hash/bytes keys")
    _verified_file(tokenizer["path"], tokenizer["sha256"], tokenizer["bytes"], "tokenizer")

    training = config["training"]
    if not isinstance(training, dict) or set(training) != _TRAINING_KEYS:
        raise ValueError(f"training keys must be exactly {sorted(_TRAINING_KEYS)}")
    if set(training["model"]) != MODEL_FIELDS:
        raise ValueError(f"model keys must be exactly {sorted(MODEL_FIELDS)}")
    if set(training["optimizer"]) != OPTIMIZER_FIELDS:
        raise ValueError(f"optimizer keys must be exactly {sorted(OPTIMIZER_FIELDS)}")
    if training["model"] != _REGISTERED_MODEL:
        raise ValueError("model differs from the registered A1 teacher architecture")
    if training["optimizer"] != _REGISTERED_OPTIMIZER:
        raise ValueError("optimizer differs from the registered A1 teacher contract")
    exact_training = {
        "iterations": 256,
        "checkpoint_step": 256,
        "warmup_steps": 20,
        "train_batch_tokens": 524_288,
        "train_seq_len": 1024,
        "grad_accum_steps": 8,
        "train_log_every": 200,
        "validation_access_allowed": False,
    }
    for key, expected in exact_training.items():
        if training[key] != expected:
            raise ValueError(f"training.{key} differs from the registered A1 contract")
    output_directory = Path(config["output_directory"])
    if not output_directory.is_absolute():
        raise ValueError("output_directory must be absolute")
    if output_directory.exists():
        raise ValueError("output_directory must be absent")
    return config, shard_paths, output_directory


def train(config_path: Path) -> dict:
    influential = sorted(name for name in INFLUENTIAL_ENVIRONMENT if name in os.environ)
    if influential:
        raise ValueError(f"influential training environment must be absent: {influential}")
    config, shard_paths, output_directory = load_config(config_path)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("A1 teacher training requires exactly one visible CUDA GPU")
    enforce_registered_determinism()
    output_directory.mkdir(parents=True, exist_ok=False)
    log_path = output_directory / "teacher.log"

    def log(value: dict) -> None:
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(value, sort_keys=True) + "\n")

    training = config["training"]
    model, metrics = train_arm_core(
        files=shard_paths,
        model_spec=training["model"],
        optimizer_spec=training["optimizer"],
        seed=config["seed"],
        acn_output=False,
        readout_mode="baseline",
        router_balance_lambda=0.0,
        iterations=training["iterations"],
        warmup_steps=training["warmup_steps"],
        train_batch_tokens=training["train_batch_tokens"],
        train_seq_len=training["train_seq_len"],
        grad_accum_steps=training["grad_accum_steps"],
        device=torch.device(config["device"]),
        dtype=torch.bfloat16,
        compile_model=config["compile_model"],
        log_every=training["train_log_every"],
        log=log,
    )
    if metrics["completed_steps"] != training["checkpoint_step"]:
        raise RuntimeError("A1 teacher did not complete the exact registered checkpoint step")
    checkpoint_path = output_directory / "teacher-final-step-000256.pt"
    state_dict = {
        name: tensor.detach().cpu().contiguous()
        for name, tensor in model.state_dict().items()
    }
    _atomic_checkpoint(checkpoint_path, state_dict)
    loaded = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(loaded, dict) or set(loaded) != set(state_dict):
        raise RuntimeError("A1 teacher checkpoint round-trip failed")
    result = {
        "schema_name": RESULT_SCHEMA_NAME,
        "schema_version": SCHEMA_VERSION,
        "status": "completed_training_only_teacher",
        "seed": config["seed"],
        "arm": "baseline",
        "readout_mode": "baseline",
        "completed_steps": metrics["completed_steps"],
        "last_train_loss": metrics["last_train_loss"],
        "training_seconds": metrics["training_seconds"],
        "model_parameters": metrics["model_parameters"],
        "stream_started_at_file_index": metrics["stream_started_at_file_index"],
        "stream_started_at_token_offset": metrics["stream_started_at_token_offset"],
        "config_sha256": sha256_file(config_path),
        "design_sha256": config["design_sha256"],
        "repository_provenance_sha256": config["repository_provenance_sha256"],
        "train_source_sha256": config["train_source_sha256"],
        "training_core_sha256": config["training_core_sha256"],
        "training_shards": [
            {"path": item["path"], "sha256": item["sha256"]}
            for item in config["training_shards"]
        ],
        "tokenizer_sha256": config["tokenizer"]["sha256"],
        "training": training,
        "checkpoint_file": checkpoint_path.name,
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "checkpoint_bytes": checkpoint_path.stat().st_size,
        "checkpoint_format": "raw_torch_state_dict",
        "validation_accessed": False,
        "quantization_performed": False,
    }
    for key in ("last_train_loss", "training_seconds"):
        if not math.isfinite(float(result[key])):
            raise RuntimeError(f"A1 teacher produced non-finite {key}")
    _atomic_json(output_directory / "teacher.result.json", result)
    checksums = [
        f"{sha256_file(output_directory / name)}  {name}"
        for name in (checkpoint_path.name, "teacher.log", "teacher.result.json")
    ]
    (output_directory / "sha256sums.txt").write_text(
        "\n".join(checksums) + "\n", encoding="utf-8"
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(train(args.config), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
