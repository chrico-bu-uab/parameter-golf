#!/usr/bin/env python3
"""Evaluate physical AtlasBudget selector subnetworks on one sealed token interval."""

from __future__ import annotations

import argparse
import copy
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
from parsimonia.probe import load_json_no_duplicates, sha256_file
from parsimonia.static_subnetwork import apply_static_block_mask


CONFIG_SCHEMA_NAME = "atlasbudget.mask_evaluation_config"
RESULT_SCHEMA_NAME = "atlasbudget.mask_evaluation_result"
SCHEMA_VERSION = 1
_CONFIG_KEYS = {
    "schema_name",
    "schema_version",
    "seed",
    "training_step",
    "train_gpt_sha256",
    "selector_manifest_path",
    "selector_manifest_sha256",
    "checkpoint_path",
    "checkpoint_sha256",
    "holdout_shard_path",
    "holdout_shard_sha256",
    "tokenizer_path",
    "tokenizer_sha256",
    "model",
    "train_seq_len",
    "eval_batch_seqs",
    "eval_device",
    "eval_token_offset",
    "eval_token_limit",
    "output_path",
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
}


def _verified(path_value: str, expected_sha256: str, label: str) -> Path:
    path = Path(path_value)
    if not path.is_absolute() or not path.is_file():
        raise ValueError(f"{label} must be an existing absolute file")
    if sha256_file(path) != expected_sha256:
        raise ValueError(f"{label} SHA-256 mismatch")
    return path


def _validate_selector_manifest(manifest: dict, config: dict) -> dict[str, tuple[bool, ...]]:
    if (
        manifest.get("schema_name") != "atlasbudget.selector_manifest"
        or manifest.get("schema_version") != SCHEMA_VERSION
        or manifest.get("status") != "selector_masks_only_no_performance_claim"
    ):
        raise ValueError("selector manifest schema or status mismatch")
    provenance = manifest.get("matched_provenance")
    if not isinstance(provenance, dict):
        raise ValueError("selector manifest lacks matched provenance")
    expected_model = dict(config["model"], acn_output=False)
    expected_provenance = {
        "checkpoint_sha256": config["checkpoint_sha256"],
        "model": expected_model,
        "seed": config["seed"],
        "train_gpt_sha256": config["train_gpt_sha256"],
        "training_step": config["training_step"],
    }
    for key, expected in expected_provenance.items():
        if provenance.get(key) != expected:
            raise ValueError(f"selector/checkpoint provenance mismatch for {key}")
    if provenance.get("arm") != "baseline":
        raise ValueError("AtlasBudget A1 accepts only baseline teacher selectors")

    selectors = manifest.get("selectors")
    if not isinstance(selectors, dict) or set(selectors) != {
        "fixed_random", "geometry", "ppl_bi", "uniform_depth"
    }:
        raise ValueError("selector manifest must contain exactly the frozen A1 selectors")
    masks: dict[str, tuple[bool, ...]] = {}
    for name, row in selectors.items():
        if not isinstance(row, dict):
            raise ValueError("selector rows must be objects")
        mask = row.get("keep_mask")
        if (
            not isinstance(mask, list)
            or len(mask) != config["model"]["num_layers"]
            or any(type(value) is not bool for value in mask)
        ):
            raise ValueError("selector keep_mask must be a boolean per model block")
        if sum(mask) != manifest.get("keep_count"):
            raise ValueError("selector keep_mask violates the registered keep_count")
        masks[name] = tuple(mask)
    return masks


def _check_distinct_outcome_vectors(results: dict[str, dict], masks: dict[str, tuple[bool, ...]]) -> None:
    names = sorted(results)
    for left_index, left in enumerate(names):
        for right in names[left_index + 1 :]:
            if masks[left] == masks[right]:
                continue
            if results[left]["context_bpb"] == results[right]["context_bpb"]:
                raise RuntimeError(
                    f"distinct selector masks {left!r}/{right!r} produced identical outcome vectors"
                )


def evaluate(config_path: Path) -> dict:
    config = load_json_no_duplicates(config_path)
    if set(config) != _CONFIG_KEYS:
        raise ValueError(f"mask evaluation config keys must be exactly {sorted(_CONFIG_KEYS)}")
    if (
        config["schema_name"] != CONFIG_SCHEMA_NAME
        or config["schema_version"] != SCHEMA_VERSION
    ):
        raise ValueError("mask evaluation config schema mismatch")
    if set(config["model"]) != _MODEL_KEYS:
        raise ValueError(f"model keys must be exactly {sorted(_MODEL_KEYS)}")
    if config["eval_device"] not in ("cpu", "cuda:0"):
        raise ValueError("eval_device must be cpu or cuda:0")
    if config["eval_device"] == "cuda:0" and not torch.cuda.is_available():
        raise RuntimeError("eval_device cuda:0 requires an available CUDA device")
    if sha256_file(REPO_ROOT / "train_gpt.py") != config["train_gpt_sha256"]:
        raise ValueError("train_gpt.py SHA-256 mismatch")

    selector_path = _verified(
        config["selector_manifest_path"],
        config["selector_manifest_sha256"],
        "selector manifest",
    )
    checkpoint = _verified(
        config["checkpoint_path"], config["checkpoint_sha256"], "teacher checkpoint"
    )
    shard = _verified(
        config["holdout_shard_path"], config["holdout_shard_sha256"], "holdout shard"
    )
    if "fineweb_val_" in shard.name:
        raise ValueError("AtlasBudget may not use the burned contest validation split")
    tokenizer_path = _verified(
        config["tokenizer_path"], config["tokenizer_sha256"], "tokenizer"
    )
    masks = _validate_selector_manifest(load_json_no_duplicates(selector_path), config)

    seq_len = config["train_seq_len"]
    batch_seqs = config["eval_batch_seqs"]
    offset = config["eval_token_offset"]
    token_limit = config["eval_token_limit"]
    for name, value in (
        ("train_seq_len", seq_len),
        ("eval_batch_seqs", batch_seqs),
        ("eval_token_limit", token_limit),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise ValueError("eval_token_offset must be a nonnegative integer")
    if offset % seq_len or token_limit % seq_len:
        raise ValueError("eval token offset and limit must be exact multiples of train_seq_len")

    all_tokens = training.load_data_shard(shard)
    stop = offset + token_limit + 1
    if stop > all_tokens.numel():
        raise ValueError("sealed holdout interval exceeds the shard")
    tokens = all_tokens[offset:stop]
    device = torch.device(config["eval_device"])

    sp = spm.SentencePieceProcessor(model_file=str(tokenizer_path))
    vocab_size = config["model"]["vocab_size"]
    if int(sp.vocab_size()) != vocab_size:
        raise ValueError("tokenizer vocab size mismatch")
    base_bytes, has_leading_space, is_boundary = training.build_sentencepiece_luts(
        sp, vocab_size, device
    )

    teacher = training.GPT(**config["model"], acn_output=False, readout_mode="baseline")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    teacher.load_state_dict(state, strict=True)
    teacher = teacher.float().eval()
    total_seqs = token_limit // seq_len
    results: dict[str, dict] = {}

    for selector_name in sorted(masks):
        mask = masks[selector_name]
        student = copy.deepcopy(teacher)
        apply_static_block_mask(student, mask)
        student = student.to(device)
        context_nll: list[float] = []
        context_bytes: list[int] = []
        with torch.inference_mode():
            for start_seq in range(0, total_seqs, batch_seqs):
                stop_seq = min(start_seq + batch_seqs, total_seqs)
                raw = tokens[start_seq * seq_len : stop_seq * seq_len + 1].to(
                    device=device, dtype=torch.int64
                )
                inputs = raw[:-1].reshape(-1, seq_len)
                targets = raw[1:].reshape(-1, seq_len)
                token_nll = student.forward_layer_ablation(
                    inputs,
                    targets,
                    torch.ones(len(student.blocks), dtype=torch.bool, device=device),
                )
                context_nll.extend(
                    token_nll.mean(dim=1).detach().cpu().to(torch.float64).tolist()
                )
                previous = inputs
                token_bytes = base_bytes[targets].to(dtype=torch.int32)
                token_bytes += (
                    has_leading_space[targets] & ~is_boundary[previous]
                ).to(dtype=torch.int32)
                context_bytes.extend(
                    token_bytes.sum(dim=1).detach().cpu().to(torch.int64).tolist()
                )

        if len(context_nll) != total_seqs or len(context_bytes) != total_seqs:
            raise RuntimeError("mask evaluator produced an incomplete context vector")
        total_nll = math.fsum(value * seq_len for value in context_nll)
        total_bytes = sum(context_bytes)
        mean_nll = total_nll / token_limit
        bpb = (total_nll / math.log(2.0)) / total_bytes
        context_bpb = [
            (nll * seq_len / math.log(2.0)) / byte_count
            for nll, byte_count in zip(context_nll, context_bytes, strict=True)
        ]
        if not all(math.isfinite(value) for value in (mean_nll, bpb, *context_bpb)):
            raise RuntimeError("mask evaluator produced a non-finite outcome")
        results[selector_name] = {
            "keep_mask": list(mask),
            "kept_indices": [index for index, keep in enumerate(mask) if keep],
            "parameter_count": sum(parameter.numel() for parameter in student.parameters()),
            "holdout_loss_nats_per_token": mean_nll,
            "holdout_bpb": bpb,
            "tokens": token_limit,
            "bytes": total_bytes,
            "context_bpb": context_bpb,
        }
        del student
        if device.type == "cuda":
            torch.cuda.empty_cache()

    _check_distinct_outcome_vectors(results, masks)
    value = {
        "schema_name": RESULT_SCHEMA_NAME,
        "schema_version": SCHEMA_VERSION,
        "status": "complete_mask_screen_no_model_improvement_claim",
        "seed": config["seed"],
        "training_step": config["training_step"],
        "train_gpt_sha256": config["train_gpt_sha256"],
        "selector_manifest_sha256": config["selector_manifest_sha256"],
        "checkpoint_sha256": config["checkpoint_sha256"],
        "holdout_shard_sha256": config["holdout_shard_sha256"],
        "tokenizer_sha256": config["tokenizer_sha256"],
        "eval_device": config["eval_device"],
        "eval_token_offset": offset,
        "eval_token_limit": token_limit,
        "train_seq_len": seq_len,
        "selectors": results,
    }
    output = Path(config["output_path"])
    if not output.is_absolute():
        raise ValueError("output_path must be absolute")
    output.parent.mkdir(parents=True, exist_ok=True)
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
