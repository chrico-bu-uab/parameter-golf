#!/usr/bin/env python3
"""Train one validation-free Parsimonia checkpoint pair from a frozen campaign.

The public ``pair`` command starts a fresh child process for each registered
arm.  The children consume only the explicit training-shard list and save raw
state dictionaries.  This module has no validation loader and no data glob.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time
from collections.abc import Callable

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import train_gpt as training
from parsimonia.probe import load_json_no_duplicates, sha256_file
from scripts.parsimonia_checkpoint_preflight import validate_campaign


CONFIG_SCHEMA_NAME = "parsimonia.paired_checkpoint_run"
CONFIG_SCHEMA_VERSION = 1
ARM_RESULT_SCHEMA_NAME = "parsimonia.checkpoint_arm_result"
PAIR_RESULT_SCHEMA_NAME = "parsimonia.checkpoint_pair_result"
RESULT_SCHEMA_VERSION = 1
CONFIG_FIELDS = {
    "schema_name",
    "schema_version",
    "campaign_path",
    "campaign_sha256",
    "repository_provenance_path",
    "repository_provenance_sha256",
    "job_id",
    "output_directory",
    "device",
    "dtype",
    "compile_model",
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
CONTROL_TENSOR_PATTERNS = (
    "attn_scale",
    "attn_scales",
    "mlp_scale",
    "mlp_scales",
    "resid_mix",
    "resid_mixes",
    "q_gain",
    "skip_weight",
    "skip_weights",
    "output_scale",
    "output_scales",
)
INFLUENTIAL_ENVIRONMENT = {
    "ACN_OUTPUT",
    "CONTROL_TENSOR_NAME_PATTERNS",
    "DATA_PATH",
    "GRAD_ACCUM_STEPS",
    "ITERATIONS",
    "LOCAL_RANK",
    "MAX_WALLCLOCK_SECONDS",
    "RANK",
    "READOUT_MODE",
    "ROUTER_BALANCE_LAMBDA",
    "SEED",
    "TOKENIZER_PATH",
    "TRAIN_BATCH_TOKENS",
    "TRAIN_SEQ_LEN",
    "VAL_BATCH_SIZE",
    "VAL_LOSS_EVERY",
    "WORLD_SIZE",
}
ARM_FILE_NAMES = {
    "baseline": "baseline-final-step-000256.pt",
    "acn": "acn-final-step-000256.pt",
    "router": "router-final-step-000256.pt",
    "router_balanced": "router-balanced-final-step-000256.pt",
}
ARM_LOG_NAMES = {
    "baseline": "baseline.log",
    "acn": "acn.log",
    "router": "router.log",
    "router_balanced": "router-balanced.log",
}
FULL_SHA256 = re.compile(r"^[0-9a-f]{64}$")
DETERMINISTIC_CUBLAS_WORKSPACE = ":4096:8"


def enforce_registered_determinism() -> None:
    existing = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if existing not in {None, DETERMINISTIC_CUBLAS_WORKSPACE}:
        raise ValueError("CUBLAS_WORKSPACE_CONFIG conflicts with the registered deterministic setting")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = DETERMINISTIC_CUBLAS_WORKSPACE
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _atomic_checkpoint(path: Path, state_dict: dict[str, torch.Tensor]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    torch.save(state_dict, temporary)
    if not temporary.is_file() or temporary.stat().st_size <= 0:
        raise RuntimeError("checkpoint write produced no artifact")
    os.replace(temporary, path)


def _validate_output_directory(path_value: object, *, require_empty: bool) -> Path:
    path = Path(path_value)
    if not path.is_absolute():
        raise ValueError("output_directory must be absolute")
    if path.exists() and not path.is_dir():
        raise ValueError("output_directory must be a directory")
    path.mkdir(parents=True, exist_ok=True)
    if require_empty and any(path.iterdir()):
        raise ValueError("output_directory must be empty before a paired run")
    return path


def load_run_config(path: Path, *, require_empty_output: bool) -> tuple[dict, dict, Path]:
    config = load_json_no_duplicates(path)
    if set(config) != CONFIG_FIELDS:
        raise ValueError(f"run config keys must be exactly {sorted(CONFIG_FIELDS)}")
    if config["schema_name"] != CONFIG_SCHEMA_NAME:
        raise ValueError(f"schema_name must equal {CONFIG_SCHEMA_NAME!r}")
    if config["schema_version"] != CONFIG_SCHEMA_VERSION:
        raise ValueError(f"schema_version must equal {CONFIG_SCHEMA_VERSION}")
    if config["device"] != "cuda:0":
        raise ValueError("production checkpoint runs require device='cuda:0'")
    if config["dtype"] != "bfloat16":
        raise ValueError("production checkpoint runs require dtype='bfloat16'")
    if config["compile_model"] is not True:
        raise ValueError("production checkpoint runs require compile_model=true")
    campaign_path = Path(config["campaign_path"])
    if not campaign_path.is_absolute() or not campaign_path.is_file():
        raise ValueError("campaign_path must be an existing absolute file")
    if not FULL_SHA256.fullmatch(str(config["campaign_sha256"])):
        raise ValueError("campaign_sha256 must be a lowercase SHA-256")
    if sha256_file(campaign_path) != config["campaign_sha256"]:
        raise ValueError("campaign SHA-256 mismatch")
    provenance_path = Path(config["repository_provenance_path"])
    if not provenance_path.is_absolute() or not provenance_path.is_file():
        raise ValueError("repository_provenance_path must be an existing absolute file")
    if not FULL_SHA256.fullmatch(str(config["repository_provenance_sha256"])):
        raise ValueError("repository_provenance_sha256 must be a lowercase SHA-256")
    if sha256_file(provenance_path) != config["repository_provenance_sha256"]:
        raise ValueError("repository provenance SHA-256 mismatch")
    validation = validate_campaign(
        campaign_path,
        root=REPO_ROOT,
        repository_provenance_path=provenance_path,
    )
    if not validation["checkpoint_runner_ready"]:
        raise ValueError("campaign checkpoint runner is not ready")
    campaign = load_json_no_duplicates(campaign_path)
    jobs = [job for job in campaign["jobs"] if job["job_id"] == config["job_id"]]
    if len(jobs) != 1:
        raise ValueError("job_id must identify exactly one registered job")
    job = jobs[0]
    acceptable = {
        ("untouched_confirmation", "confirmatory_registered_not_run"),
        ("screen", "screen_registered_not_run"),
    }
    if (job["role"], job["status"]) not in acceptable:
        raise ValueError(
            "runner accepts only frozen not-run confirmatory or screen jobs; "
            "completed registrations are immutable"
        )
    output_directory = _validate_output_directory(
        config["output_directory"], require_empty=require_empty_output
    )
    return config, campaign, output_directory


class ExplicitTrainingStream:
    """Deterministic stream over an exact ordered file list, without discovery."""

    def __init__(self, files: list[Path]):
        if not files:
            raise ValueError("training file list cannot be empty")
        for path in files:
            if not path.is_absolute() or not path.is_file():
                raise ValueError("every training file must be an existing absolute file")
            if not re.fullmatch(r"fineweb_train_[0-9]{6}\.bin", path.name):
                raise ValueError("only explicitly registered fineweb_train_*.bin files are accepted")
        if len({str(path) for path in files}) != len(files):
            raise ValueError("training files must be unique")
        self.files = list(files)
        self.file_index = 0
        self.tokens = training.load_data_shard(self.files[0])
        self.position = 0

    def _advance(self) -> None:
        self.file_index = (self.file_index + 1) % len(self.files)
        self.tokens = training.load_data_shard(self.files[self.file_index])
        self.position = 0

    def take(self, count: int) -> torch.Tensor:
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            raise ValueError("stream count must be a positive integer")
        pieces = []
        remaining = count
        while remaining:
            available = self.tokens.numel() - self.position
            if available <= 0:
                self._advance()
                continue
            size = min(remaining, available)
            pieces.append(self.tokens[self.position : self.position + size])
            self.position += size
            remaining -= size
        return pieces[0] if len(pieces) == 1 else torch.cat(pieces)

    def next_batch(
        self,
        global_tokens: int,
        sequence_length: int,
        grad_accum_steps: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        local_tokens = global_tokens // grad_accum_steps
        if local_tokens * grad_accum_steps != global_tokens:
            raise ValueError("train_batch_tokens must divide exactly by grad_accum_steps")
        if local_tokens % sequence_length:
            raise ValueError("per-microstep tokens must divide exactly by train_seq_len")
        chunk = self.take(local_tokens + 1).to(dtype=torch.int64)
        inputs = chunk[:-1].reshape(-1, sequence_length)
        targets = chunk[1:].reshape(-1, sequence_length)
        return inputs.to(device), targets.to(device)


def _build_model(
    model_spec: dict,
    *,
    acn_output: bool,
    device: torch.device,
    dtype: torch.dtype,
    readout_mode: str | None = None,
) -> training.GPT:
    if set(model_spec) != MODEL_FIELDS:
        raise ValueError(f"model contract keys must be exactly {sorted(MODEL_FIELDS)}")
    if model_spec["tie_embeddings"] is not True:
        raise ValueError("registered runner requires tied embeddings")
    model = training.GPT(**model_spec, acn_output=acn_output, readout_mode=readout_mode).to(device)
    if dtype == torch.bfloat16:
        model.bfloat16()
        for module in model.modules():
            if isinstance(module, training.CastedLinear):
                module.float()
        training.restore_low_dim_params_to_fp32(model)
    elif dtype != torch.float32:
        raise ValueError("runner supports only float32 fixtures or registered bfloat16 CUDA")
    return model


def _build_optimizers(
    model: training.GPT,
    optimizer_spec: dict,
    *,
    fused_adam: bool,
) -> tuple[list[torch.optim.Optimizer], training.Muon]:
    if set(optimizer_spec) != OPTIMIZER_FIELDS:
        raise ValueError(f"optimizer contract keys must be exactly {sorted(OPTIMIZER_FIELDS)}")
    block_named_parameters = list(model.blocks.named_parameters())
    matrix_parameters = [
        parameter
        for name, parameter in block_named_parameters
        if parameter.ndim == 2 and not any(pattern in name for pattern in CONTROL_TENSOR_PATTERNS)
    ]
    scalar_parameters = [
        parameter
        for name, parameter in block_named_parameters
        if parameter.ndim < 2 or any(pattern in name for pattern in CONTROL_TENSOR_PATTERNS)
    ]
    if model.skip_weights.numel() > 0:
        scalar_parameters.append(model.skip_weights)
    if model.output_scales is not None:
        scalar_parameters.append(model.output_scales)
    if model.readout_router_weight is not None:
        scalar_parameters.append(model.readout_router_weight)
        scalar_parameters.append(model.readout_router_bias)

    token_lr = float(optimizer_spec["tied_embed_lr"])
    optimizer_token = torch.optim.Adam(
        [{"params": [model.tok_emb.weight], "lr": token_lr, "base_lr": token_lr}],
        betas=(float(optimizer_spec["beta1"]), float(optimizer_spec["beta2"])),
        eps=float(optimizer_spec["adam_eps"]),
        fused=fused_adam,
    )
    optimizer_muon = training.Muon(
        matrix_parameters,
        lr=float(optimizer_spec["matrix_lr"]),
        momentum=float(optimizer_spec["muon_momentum"]),
        backend_steps=int(optimizer_spec["muon_backend_steps"]),
    )
    for group in optimizer_muon.param_groups:
        group["base_lr"] = float(optimizer_spec["matrix_lr"])
    scalar_lr = float(optimizer_spec["scalar_lr"])
    optimizer_scalar = torch.optim.Adam(
        [{"params": scalar_parameters, "lr": scalar_lr, "base_lr": scalar_lr}],
        betas=(float(optimizer_spec["beta1"]), float(optimizer_spec["beta2"])),
        eps=float(optimizer_spec["adam_eps"]),
        fused=fused_adam,
    )
    return [optimizer_token, optimizer_muon, optimizer_scalar], optimizer_muon


def train_arm_core(
    *,
    files: list[Path],
    model_spec: dict,
    optimizer_spec: dict,
    seed: int,
    acn_output: bool,
    iterations: int,
    readout_mode: str | None = None,
    router_balance_lambda: float = 0.0,
    warmup_steps: int,
    train_batch_tokens: int,
    train_seq_len: int,
    grad_accum_steps: int,
    device: torch.device,
    dtype: torch.dtype,
    compile_model: bool,
    log_every: int,
    log: Callable[[dict], None],
) -> tuple[training.GPT, dict]:
    if iterations <= 0 or warmup_steps < 0 or grad_accum_steps <= 0 or log_every <= 0:
        raise ValueError("iterations/grad_accum_steps must be positive and warmup_steps nonnegative")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("registered checkpoint training requires CUDA")
        torch.cuda.manual_seed_all(seed)
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        from torch.backends.cuda import (
            enable_flash_sdp,
            enable_math_sdp,
            enable_mem_efficient_sdp,
        )

        try:
            from torch.backends.cuda import enable_cudnn_sdp
        except ImportError:
            enable_cudnn_sdp = None  # torch < 2.3 has no cuDNN SDPA backend; absent == disabled

        if enable_cudnn_sdp is not None:
            enable_cudnn_sdp(False)
        enable_flash_sdp(True)
        enable_mem_efficient_sdp(False)
        enable_math_sdp(False)

    model = _build_model(
        model_spec,
        acn_output=acn_output,
        device=device,
        dtype=dtype,
        readout_mode=readout_mode,
    )
    if router_balance_lambda < 0.0:
        raise ValueError("router_balance_lambda must be nonnegative")
    if router_balance_lambda > 0.0 and model.readout_router_weight is None:
        raise ValueError("router_balance_lambda requires the router readout")
    model.router_balance_lambda = float(router_balance_lambda)
    optimizers, optimizer_muon = _build_optimizers(
        model, optimizer_spec, fused_adam=device.type == "cuda"
    )
    forward = model
    if compile_model:
        if device.type != "cuda":
            raise ValueError("compiled production training is registered only for CUDA")
        training.zeropower_via_newtonschulz5 = torch.compile(
            training.zeropower_via_newtonschulz5
        )
        forward = torch.compile(model, dynamic=False, fullgraph=True)
    stream = ExplicitTrainingStream(files)
    grad_scale = 1.0 / grad_accum_steps

    def zero_grad() -> None:
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)

    def one_step(step: int) -> float:
        zero_grad()
        accumulated = torch.zeros((), device=device)
        for _ in range(grad_accum_steps):
            inputs, targets = stream.next_batch(
                train_batch_tokens,
                train_seq_len,
                grad_accum_steps,
                device,
            )
            autocast_enabled = device.type == "cuda" and dtype == torch.bfloat16
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=autocast_enabled):
                loss = forward(inputs, targets)
            accumulated += loss.detach()
            (loss * grad_scale).backward()

        warmup_length = int(optimizer_spec["muon_momentum_warmup_steps"])
        fraction = min(step / warmup_length, 1.0) if warmup_length > 0 else 1.0
        momentum = (
            (1.0 - fraction) * float(optimizer_spec["muon_momentum_warmup_start"])
            + fraction * float(optimizer_spec["muon_momentum"])
        )
        for group in optimizer_muon.param_groups:
            group["momentum"] = momentum
        clip_norm = float(optimizer_spec["grad_clip_norm"])
        if clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
        for optimizer in optimizers:
            optimizer.step()
        zero_grad()
        return float((accumulated / grad_accum_steps).item())

    if warmup_steps:
        initial_model = {
            name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()
        }
        initial_optimizers = [copy.deepcopy(optimizer.state_dict()) for optimizer in optimizers]
        model.train()
        for warmup_step in range(warmup_steps):
            one_step(warmup_step)
        model.load_state_dict(initial_model, strict=True)
        for optimizer, state in zip(optimizers, initial_optimizers, strict=True):
            optimizer.load_state_dict(state)
        zero_grad()
        stream = ExplicitTrainingStream(files)
        log({"event": "warmup_complete_and_state_restored", "steps": warmup_steps})

    model.train()
    started = time.perf_counter()
    last_loss = None
    for step in range(iterations):
        last_loss = one_step(step)
        completed = step + 1
        if completed <= 10 or completed % log_every == 0 or completed == iterations:
            log({"event": "train_step", "completed_steps": completed, "train_loss": last_loss})
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    if last_loss is None:
        raise RuntimeError("training completed without a loss")
    return model, {
        "completed_steps": iterations,
        "last_train_loss": last_loss,
        "training_seconds": elapsed,
        "model_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "stream_started_at_file_index": 0,
        "stream_started_at_token_offset": 0,
    }


def _production_job(campaign: dict, job_id: str) -> tuple[dict, dict, dict]:
    science = campaign["science_registration"]
    job = next(job for job in campaign["jobs"] if job["job_id"] == job_id)
    round_entry = next(
        entry for entry in science["rounds"] if entry["job_id"] == job_id
    )
    return science, job, round_entry


def _child_environment() -> dict[str, str]:
    return {
        key: value
        for key, value in os.environ.items()
        if key not in INFLUENTIAL_ENVIRONMENT and key != "RUNPOD_API_KEY"
    }


def run_registered_arm(config_path: Path, arm_name: str) -> dict:
    influential = sorted(name for name in INFLUENTIAL_ENVIRONMENT if name in os.environ)
    if influential:
        raise ValueError(f"influential training environment must be absent: {influential}")
    config, campaign, output_directory = load_run_config(
        config_path, require_empty_output=False
    )
    science, job, round_entry = _production_job(campaign, config["job_id"])
    if arm_name not in job["arms"] or arm_name not in ARM_FILE_NAMES:
        raise ValueError("arm must be one of the registered job arms")
    arm = next(value for value in science["arms"] if value["name"] == arm_name)
    acn_output = arm["environment"]["ACN_OUTPUT"] == "1"
    readout_mode = arm["environment"].get(
        "READOUT_MODE", "acn" if acn_output else "baseline"
    )
    router_balance_lambda = float(arm["environment"].get("ROUTER_BALANCE_LAMBDA", "0"))
    if readout_mode == "router_balanced":
        readout_mode = "router"
        if router_balance_lambda <= 0.0:
            raise ValueError("router_balanced arm requires a positive balance lambda")
    training_contract = science["training_contract"]
    files = [(REPO_ROOT / entry["path"]).resolve() for entry in science["training_shards"]]

    def log(value: dict) -> None:
        print(json.dumps(value, sort_keys=True), flush=True)

    model, metrics = train_arm_core(
        files=files,
        model_spec=training_contract["model"],
        optimizer_spec=training_contract["optimizer"],
        seed=int(round_entry["seed"]),
        acn_output=acn_output,
        readout_mode=readout_mode,
        router_balance_lambda=router_balance_lambda,
        iterations=int(training_contract["iterations"]),
        warmup_steps=int(training_contract["warmup_steps"]),
        train_batch_tokens=int(training_contract["train_batch_tokens"]),
        train_seq_len=int(training_contract["train_seq_len"]),
        grad_accum_steps=int(training_contract["grad_accum_steps"]),
        device=torch.device(config["device"]),
        dtype=torch.bfloat16,
        compile_model=bool(config["compile_model"]),
        log_every=int(training_contract["train_log_every"]),
        log=log,
    )
    if metrics["completed_steps"] != training_contract["checkpoint_step"]:
        raise RuntimeError("arm did not complete the exact registered checkpoint step")
    checkpoint_path = output_directory / ARM_FILE_NAMES[arm_name]
    state_dict = {
        name: tensor.detach().cpu().contiguous()
        for name, tensor in model.state_dict().items()
    }
    _atomic_checkpoint(checkpoint_path, state_dict)
    loaded = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(loaded, dict) or set(loaded) != set(state_dict):
        raise RuntimeError("raw checkpoint round-trip failed")
    runner_path = Path(__file__).resolve()
    result = {
        "schema_name": ARM_RESULT_SCHEMA_NAME,
        "schema_version": RESULT_SCHEMA_VERSION,
        "status": "completed_training_only_checkpoint",
        "campaign_id": campaign["campaign_id"],
        "campaign_sha256": config["campaign_sha256"],
        "job_id": job["job_id"],
        "role": job["role"],
        "seed": round_entry["seed"],
        "arm": arm_name,
        "arm_environment": arm["environment"],
        "process_id": os.getpid(),
        "completed_steps": metrics["completed_steps"],
        "last_train_loss": metrics["last_train_loss"],
        "training_seconds": metrics["training_seconds"],
        "model_parameters": metrics["model_parameters"],
        "stream_started_at_file_index": metrics["stream_started_at_file_index"],
        "stream_started_at_token_offset": metrics["stream_started_at_token_offset"],
        "train_source_sha256": science["train_source_sha256"],
        "runner_sha256": sha256_file(runner_path),
        "tokenizer_sha256": science["tokenizer"]["sha256"],
        "training_shards": [
            {"path": entry["path"], "sha256": entry["sha256"]}
            for entry in science["training_shards"]
        ],
        "training_contract": training_contract,
        "checkpoint_file": checkpoint_path.name,
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "checkpoint_bytes": checkpoint_path.stat().st_size,
        "checkpoint_format": "raw_torch_state_dict",
        "quantization_performed": False,
        "validation_accessed": False,
    }
    result_path = output_directory / f"{arm_name}.result.json"
    _atomic_json(result_path, result)
    return result


def _load_arm_result(
    path: Path,
    expected_arm: str,
    config: dict,
    campaign: dict,
    job: dict,
) -> dict:
    if not path.is_file() or path.stat().st_size <= 0:
        raise RuntimeError(f"missing arm result: {path.name}")
    result = load_json_no_duplicates(path)
    required = {
        "schema_name",
        "schema_version",
        "status",
        "campaign_id",
        "campaign_sha256",
        "job_id",
        "role",
        "seed",
        "arm",
        "arm_environment",
        "process_id",
        "completed_steps",
        "last_train_loss",
        "training_seconds",
        "model_parameters",
        "stream_started_at_file_index",
        "stream_started_at_token_offset",
        "train_source_sha256",
        "runner_sha256",
        "tokenizer_sha256",
        "training_shards",
        "training_contract",
        "checkpoint_file",
        "checkpoint_sha256",
        "checkpoint_bytes",
        "checkpoint_format",
        "quantization_performed",
        "validation_accessed",
    }
    if set(result) != required:
        raise RuntimeError(f"{expected_arm} result has an invalid schema")
    if result["schema_name"] != ARM_RESULT_SCHEMA_NAME or result["schema_version"] != 1:
        raise RuntimeError(f"{expected_arm} result schema identity mismatch")
    if result["status"] != "completed_training_only_checkpoint":
        raise RuntimeError(f"{expected_arm} result is incomplete")
    if result["campaign_id"] != campaign["campaign_id"] or result["job_id"] != job["job_id"]:
        raise RuntimeError(f"{expected_arm} result campaign/job mismatch")
    if result["campaign_sha256"] != config["campaign_sha256"]:
        raise RuntimeError(f"{expected_arm} result campaign hash mismatch")
    if result["role"] != job["role"] or result["seed"] != job["seed"] or result["arm"] != expected_arm:
        raise RuntimeError(f"{expected_arm} result identity mismatch")
    science = campaign["science_registration"]
    contract = science["training_contract"]
    if result["completed_steps"] != contract["checkpoint_step"] or result["training_contract"] != contract:
        raise RuntimeError(f"{expected_arm} result step/training contract mismatch")
    expected_environment = next(
        arm["environment"] for arm in science["arms"] if arm["name"] == expected_arm
    )
    if result["arm_environment"] != expected_environment:
        raise RuntimeError(f"{expected_arm} result environment mismatch")
    expected_shards = [
        {"path": entry["path"], "sha256": entry["sha256"]}
        for entry in science["training_shards"]
    ]
    if (
        result["train_source_sha256"] != science["train_source_sha256"]
        or result["runner_sha256"] != science["checkpoint_runner"]["sha256"]
        or result["tokenizer_sha256"] != science["tokenizer"]["sha256"]
        or result["training_shards"] != expected_shards
    ):
        raise RuntimeError(f"{expected_arm} result source/data provenance mismatch")
    if result["validation_accessed"] is not False or result["quantization_performed"] is not False:
        raise RuntimeError(f"{expected_arm} result crossed the evidence boundary")
    if result["stream_started_at_file_index"] != 0 or result["stream_started_at_token_offset"] != 0:
        raise RuntimeError(f"{expected_arm} token stream was not reset")
    if (
        isinstance(result["process_id"], bool)
        or not isinstance(result["process_id"], int)
        or result["process_id"] <= 0
        or result["checkpoint_file"] != ARM_FILE_NAMES[expected_arm]
        or result["checkpoint_format"] != "raw_torch_state_dict"
    ):
        raise RuntimeError(f"{expected_arm} process/checkpoint identity mismatch")
    for field in ("last_train_loss", "training_seconds"):
        value = result[field]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise RuntimeError(f"{expected_arm} result has invalid {field}")
    if result["training_seconds"] < 0:
        raise RuntimeError(f"{expected_arm} result has invalid training_seconds")
    if (
        isinstance(result["model_parameters"], bool)
        or not isinstance(result["model_parameters"], int)
        or result["model_parameters"] <= 0
    ):
        raise RuntimeError(f"{expected_arm} result has invalid model_parameters")
    checkpoint = path.parent / result["checkpoint_file"]
    if (
        not checkpoint.is_file()
        or checkpoint.stat().st_size != result["checkpoint_bytes"]
        or sha256_file(checkpoint) != result["checkpoint_sha256"]
    ):
        raise RuntimeError(f"{expected_arm} checkpoint artifact mismatch")
    return result


def finalize_pair_artifacts(
    *,
    config: dict,
    campaign: dict,
    output_directory: Path,
) -> dict:
    science, job, round_entry = _production_job(campaign, config["job_id"])
    results = {
        arm: _load_arm_result(
            output_directory / f"{arm}.result.json", arm, config, campaign, job
        )
        for arm in job["arms"]
    }
    if len({result["process_id"] for result in results.values()}) != len(results):
        raise RuntimeError("paired arms must run in distinct child processes")
    for arm in job["arms"]:
        log_path = output_directory / ARM_LOG_NAMES[arm]
        if not log_path.is_file() or log_path.stat().st_size <= 0:
            raise RuntimeError(f"missing nonempty arm log: {log_path.name}")
    common_fields = (
        "campaign_id",
        "campaign_sha256",
        "job_id",
        "role",
        "seed",
        "completed_steps",
        "train_source_sha256",
        "runner_sha256",
        "tokenizer_sha256",
        "training_shards",
        "training_contract",
        "stream_started_at_file_index",
        "stream_started_at_token_offset",
    )
    baseline = results["baseline"]
    for arm, result in results.items():
        for field in common_fields:
            if result[field] != baseline[field]:
                raise RuntimeError(f"paired arm provenance mismatch for {field}: {arm}")
    registered_environments = {
        arm["name"]: arm["environment"] for arm in campaign["science_registration"]["arms"]
    }
    for arm, result in results.items():
        if result["arm_environment"] != registered_environments[arm]:
            raise RuntimeError(f"{arm} environment mismatch")

    job_arms = job["arms"]
    artifact_names = (
        [ARM_FILE_NAMES[arm] for arm in job_arms]
        + [ARM_LOG_NAMES[arm] for arm in job_arms]
        + [f"{arm}.result.json" for arm in job_arms]
    )
    artifacts = []
    for name in artifact_names:
        path = output_directory / name
        if not path.is_file() or path.stat().st_size <= 0:
            raise RuntimeError(f"required artifact is missing or empty: {name}")
        artifacts.append({"name": name, "bytes": path.stat().st_size, "sha256": sha256_file(path)})
    pair_manifest = {
        "schema_name": PAIR_RESULT_SCHEMA_NAME,
        "schema_version": RESULT_SCHEMA_VERSION,
        "status": "complete_training_only_pair",
        "campaign_id": campaign["campaign_id"],
        "campaign_sha256": config["campaign_sha256"],
        "job_id": job["job_id"],
        "role": job["role"],
        "seed": round_entry["seed"],
        "arms": job["arms"],
        "only_registered_arm_difference": job["arm_difference"],
        "completed_steps_per_arm": science["training_contract"]["checkpoint_step"],
        "repository_ref": science["repository_ref"],
        "train_source_path": science["train_source_path"],
        "train_source_sha256": science["train_source_sha256"],
        "runner_path": science["checkpoint_runner"]["path"],
        "runner_sha256": science["checkpoint_runner"]["sha256"],
        "tokenizer": science["tokenizer"],
        "training_shards": science["training_shards"],
        "training_contract": science["training_contract"],
        "validation_accessed": False,
        "quantization_performed": False,
        "artifacts": artifacts,
    }
    pair_path = output_directory / "pair-manifest.json"
    _atomic_json(pair_path, pair_manifest)
    checksum_paths = [output_directory / value["name"] for value in artifacts] + [pair_path]
    checksum_lines = [f"{sha256_file(path)}  {path.name}" for path in checksum_paths]
    checksum_path = output_directory / "sha256sums.txt"
    temporary = checksum_path.with_name(checksum_path.name + ".tmp")
    temporary.write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")
    os.replace(temporary, checksum_path)
    if len(checksum_path.read_text(encoding="utf-8").splitlines()) != len(checksum_paths):
        raise RuntimeError("checksum artifact is incomplete")
    return pair_manifest


def run_pair(config_path: Path) -> dict:
    config, campaign, output_directory = load_run_config(
        config_path, require_empty_output=True
    )
    _, job, _ = _production_job(campaign, config["job_id"])
    runner_path = Path(__file__).resolve()
    child_environment = _child_environment()
    for arm in job["arms"]:
        command = [
            sys.executable,
            str(runner_path),
            "arm",
            "--config",
            str(config_path.resolve()),
            "--arm",
            arm,
        ]
        log_path = output_directory / ARM_LOG_NAMES[arm]
        with log_path.open("x", encoding="utf-8") as log_handle:
            process = subprocess.run(
                command,
                cwd=REPO_ROOT,
                env=child_environment,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                timeout=int(campaign["execution_contract"]["maximum_seconds_per_arm"]),
                check=False,
                text=True,
            )
        if process.returncode != 0:
            raise RuntimeError(f"{arm} child process failed with exit code {process.returncode}")
    return finalize_pair_artifacts(
        config=config,
        campaign=campaign,
        output_directory=output_directory,
    )


def main() -> int:
    enforce_registered_determinism()
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    pair_parser = subparsers.add_parser("pair")
    pair_parser.add_argument("--config", type=Path, required=True)
    arm_parser = subparsers.add_parser("arm", help=argparse.SUPPRESS)
    arm_parser.add_argument("--config", type=Path, required=True)
    arm_parser.add_argument("--arm", choices=sorted(ARM_FILE_NAMES), required=True)
    args = parser.parse_args()
    try:
        if args.command == "pair":
            result = run_pair(args.config.resolve())
        else:
            result = run_registered_arm(args.config.resolve(), args.arm)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
