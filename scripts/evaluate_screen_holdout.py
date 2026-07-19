#!/usr/bin/env python3
"""Frozen holdout BPB evaluator for the four-arm screen.

Local-only: the sealed holdout shard never ships to a pod. Byte accounting
replicates train_gpt.eval_val exactly (leading-space bytes charged unless the
previous token is a boundary token). Strict config, no fallbacks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import sentencepiece as spm

import train_gpt as training
from parsimonia.probe import load_json_no_duplicates

RESULT_SCHEMA_NAME = "parsimonia.screen_holdout_result"
CONFIG_SCHEMA_NAME = "parsimonia.screen_holdout_config"
_CONFIG_KEYS = {
    "schema_name",
    "schema_version",
    "seed",
    "holdout_shard_path",
    "holdout_shard_sha256",
    "tokenizer_path",
    "tokenizer_sha256",
    "model",
    "train_seq_len",
    "eval_batch_seqs",
    "eval_device",
    "eval_token_limit",
    "arms",
    "output_path",
}
_ARM_KEYS = {"checkpoint_path", "checkpoint_sha256", "readout_mode"}
_READOUT_BY_ARM_MODE = {"baseline", "acn", "router"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verified(path_value: str, expected: str, label: str) -> Path:
    path = Path(path_value)
    if not path.is_absolute() or not path.is_file():
        raise ValueError(f"{label} must be an existing absolute file")
    if _sha256(path) != expected:
        raise ValueError(f"{label} SHA-256 mismatch")
    return path


def evaluate(config_path: Path) -> dict:
    config = load_json_no_duplicates(config_path)
    if set(config) != _CONFIG_KEYS:
        raise ValueError(f"config keys must be exactly {sorted(_CONFIG_KEYS)}")
    if config["schema_name"] != CONFIG_SCHEMA_NAME or config["schema_version"] != 1:
        raise ValueError("holdout config schema mismatch")

    shard = _verified(
        config["holdout_shard_path"], config["holdout_shard_sha256"], "holdout shard"
    )
    if "fineweb_val_" in shard.name:
        raise ValueError("the screen holdout must not be the burned contest validation split")
    tokenizer_path = _verified(
        config["tokenizer_path"], config["tokenizer_sha256"], "tokenizer"
    )
    seq_len = int(config["train_seq_len"])
    batch_seqs = int(config["eval_batch_seqs"])
    if seq_len <= 0 or batch_seqs <= 0:
        raise ValueError("train_seq_len and eval_batch_seqs must be positive")

    if config["eval_device"] not in ("cpu", "mps"):
        raise ValueError("eval_device must be cpu or mps")
    device = torch.device(config["eval_device"])
    token_limit = int(config["eval_token_limit"])
    if token_limit <= 0:
        raise ValueError("eval_token_limit must be positive")
    tokens = training.load_data_shard(shard)
    usable = ((min(tokens.numel(), token_limit + 1) - 1) // seq_len) * seq_len
    if usable <= 0:
        raise ValueError("holdout shard is too short")
    tokens = tokens[: usable + 1]

    sp = spm.SentencePieceProcessor(model_file=str(tokenizer_path))
    vocab_size = int(config["model"]["vocab_size"])
    if int(sp.vocab_size()) != vocab_size:
        raise ValueError("tokenizer vocab size mismatch")
    base_bytes, has_leading_space, is_boundary = training.build_sentencepiece_luts(
        sp, vocab_size, device
    )

    results = {}
    for arm_name, arm in sorted(config["arms"].items()):
        if set(arm) != _ARM_KEYS:
            raise ValueError("arm keys must be exactly checkpoint/readout fields")
        if arm["readout_mode"] not in _READOUT_BY_ARM_MODE:
            raise ValueError("unknown readout_mode")
        checkpoint = _verified(
            arm["checkpoint_path"], arm["checkpoint_sha256"], f"{arm_name} checkpoint"
        )
        model = training.GPT(
            **config["model"],
            acn_output=arm["readout_mode"] == "acn",
            readout_mode=arm["readout_mode"],
        )
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        model = model.float().eval().to(device)

        loss_sum = torch.zeros((), dtype=torch.float64)
        token_count = torch.zeros((), dtype=torch.float64)
        byte_count = torch.zeros((), dtype=torch.float64)
        lut_base = base_bytes.to(device)
        lut_space = has_leading_space.to(device)
        lut_boundary = is_boundary.to(device)
        total_seqs = (tokens.numel() - 1) // seq_len
        with torch.inference_mode():
            for start in range(0, total_seqs, batch_seqs):
                stop = min(start + batch_seqs, total_seqs)
                raw = tokens[start * seq_len : stop * seq_len + 1].to(
                    device=device, dtype=torch.int64
                )
                x = raw[:-1].reshape(-1, seq_len)
                y = raw[1:].reshape(-1, seq_len)
                batch_loss = model(x, y).detach()
                n = float(y.numel())
                loss_sum += batch_loss.detach().cpu().to(torch.float64) * n
                token_count += n
                prev_ids = x.reshape(-1)
                tgt_ids = y.reshape(-1)
                token_bytes = lut_base[tgt_ids].to(dtype=torch.int32)
                token_bytes += (
                    lut_space[tgt_ids] & ~lut_boundary[prev_ids]
                ).to(dtype=torch.int32)
                byte_count += token_bytes.sum().cpu().to(torch.float64)

        loss = float((loss_sum / token_count).item())
        bpb = float((loss / math.log(2.0)) * (token_count.item() / byte_count.item()))
        results[arm_name] = {
            "checkpoint_sha256": arm["checkpoint_sha256"],
            "readout_mode": arm["readout_mode"],
            "holdout_loss_nats_per_token": loss,
            "holdout_bpb": bpb,
            "tokens": token_count.item(),
            "bytes": byte_count.item(),
        }

    value = {
        "schema_name": RESULT_SCHEMA_NAME,
        "schema_version": 1,
        "seed": config["seed"],
        "holdout_shard_sha256": config["holdout_shard_sha256"],
        "eval_device": config["eval_device"],
        "eval_token_limit": token_limit,
        "train_seq_len": seq_len,
        "arms": results,
    }
    output = Path(config["output_path"])
    temporary = output.with_name(output.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, output)
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.config), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
