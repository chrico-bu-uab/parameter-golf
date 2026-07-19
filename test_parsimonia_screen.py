"""Tests for the four-arm screen: router readout, balance term, holdout evaluator."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import train_gpt as training
from scripts.evaluate_screen_holdout import evaluate

MODEL_SPEC = {
    "vocab_size": 32,
    "num_layers": 3,
    "model_dim": 16,
    "num_heads": 2,
    "num_kv_heads": 1,
    "mlp_mult": 2,
    "tie_embeddings": True,
    "tied_embed_init_std": 0.005,
    "logit_softcap": 30.0,
    "rope_base": 10000.0,
    "qk_gain_init": 1.5,
}


def _model(readout_mode: str, seed: int = 7) -> training.GPT:
    torch.manual_seed(seed)
    return training.GPT(
        **MODEL_SPEC,
        acn_output=readout_mode == "acn",
        readout_mode=readout_mode,
    )


class ScreenArmTests(unittest.TestCase):
    def test_shared_parameters_are_init_identical_across_all_arms(self):
        models = {mode: _model(mode) for mode in ("baseline", "acn", "router")}
        baseline_params = dict(models["baseline"].named_parameters())
        for mode in ("acn", "router"):
            for name, parameter in models[mode].named_parameters():
                if name in baseline_params:
                    self.assertTrue(
                        torch.equal(parameter, baseline_params[name]),
                        f"{mode}:{name} diverged from baseline init",
                    )

    def test_zero_init_readouts_match_baseline_forward_exactly(self):
        x = torch.randint(0, MODEL_SPEC["vocab_size"], (2, 8))
        y = torch.randint(0, MODEL_SPEC["vocab_size"], (2, 8))
        losses = {mode: _model(mode)(x, y).item() for mode in ("baseline", "acn", "router")}
        self.assertAlmostEqual(losses["baseline"], losses["acn"], places=6)
        self.assertAlmostEqual(losses["baseline"], losses["router"], places=6)

    def test_router_gradients_flow_and_balance_term_applies(self):
        model = _model("router")
        model.router_balance_lambda = 0.01
        x = torch.randint(0, MODEL_SPEC["vocab_size"], (2, 8))
        y = torch.randint(0, MODEL_SPEC["vocab_size"], (2, 8))
        loss = model(x, y)
        loss.backward()
        self.assertIsNotNone(model.readout_router_weight.grad)
        self.assertTrue(torch.isfinite(loss).item())

    def test_occupancy_balance_is_zero_at_uniform_and_large_at_collapse(self):
        model = _model("router")
        with torch.no_grad():
            model.readout_router_bias.fill_(1.0)
        x_state = torch.zeros(2, 8, MODEL_SPEC["model_dim"])
        balance_uniform = model.router_occupancy_balance(x_state).item()
        self.assertAlmostEqual(balance_uniform, 0.0, places=4)
        with torch.no_grad():
            model.readout_router_bias.zero_()
            model.readout_router_bias[0] = 5.0
        balance_collapsed = model.router_occupancy_balance(x_state).item()
        self.assertGreater(balance_collapsed, 1.5)

    def test_router_balanced_requires_positive_lambda_in_runner(self):
        from scripts.train_parsimonia_checkpoints import train_arm_core

        with self.assertRaisesRegex(ValueError, "requires the router readout"):
            train_arm_core(
                files=[],
                model_spec=MODEL_SPEC,
                optimizer_spec={},
                seed=1,
                acn_output=False,
                readout_mode="baseline",
                router_balance_lambda=0.5,
                iterations=1,
                warmup_steps=0,
                train_batch_tokens=16,
                train_seq_len=8,
                grad_accum_steps=1,
                device=torch.device("cpu"),
                dtype=torch.float32,
                compile_model=False,
                log_every=1,
                log=lambda value: None,
            )

    def test_holdout_evaluator_round_trip_and_tamper_detection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shard = root / "fineweb_train_holdout.bin"
            header = np.zeros(256, dtype="<i4")
            header[0] = 20240520
            header[1] = 1
            header[2] = 512
            with shard.open("wb") as handle:
                header.tofile(handle)
                (np.arange(512, dtype="<u2") % MODEL_SPEC["vocab_size"]).tofile(handle)

            import sentencepiece as spm  # noqa: F401 - presence check

            tokenizer = REPO_ROOT / "data/tokenizers/fineweb_1024_bpe.model"
            spec = dict(MODEL_SPEC, vocab_size=1024)
            checkpoints = {}
            for mode in ("baseline", "router"):
                torch.manual_seed(3)
                model = training.GPT(
                    **spec, acn_output=False, readout_mode=mode
                )
                path = root / f"{mode}.pt"
                torch.save(model.state_dict(), path)
                checkpoints[mode] = path

            config = {
                "schema_name": "parsimonia.screen_holdout_config",
                "schema_version": 1,
                "seed": 99,
                "holdout_shard_path": str(shard),
                "holdout_shard_sha256": hashlib.sha256(shard.read_bytes()).hexdigest(),
                "tokenizer_path": str(tokenizer),
                "tokenizer_sha256": hashlib.sha256(tokenizer.read_bytes()).hexdigest(),
                "model": spec,
                "train_seq_len": 64,
                "eval_batch_seqs": 2,
                "eval_device": "cpu",
                "eval_token_limit": 512,
                "arms": {
                    mode: {
                        "checkpoint_path": str(path),
                        "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "readout_mode": mode,
                    }
                    for mode, path in checkpoints.items()
                },
                "output_path": str(root / "holdout-result.json"),
            }
            config_path = root / "holdout-config.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            result = evaluate(config_path)
            for arm in ("baseline", "router"):
                self.assertTrue(np.isfinite(result["arms"][arm]["holdout_bpb"]))
            self.assertAlmostEqual(
                result["arms"]["baseline"]["holdout_bpb"],
                result["arms"]["router"]["holdout_bpb"],
                places=5,
            )

            config["eval_device"] = "cuda:1"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(
                ValueError, "eval_device must be cpu, mps, or cuda:0"
            ):
                evaluate(config_path)
            config["eval_device"] = "cpu"

            config["arms"]["baseline"]["checkpoint_sha256"] = "0" * 64
            config_path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                evaluate(config_path)


if __name__ == "__main__":
    unittest.main()
