from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from parsimonia.ablation import INTERVENTION, LOSS, aggregate_ablation
from parsimonia.probe import PROBE_SCHEMA_NAME, PROBE_SCHEMA_VERSION
from scripts.make_atlas_probe import make_probe
from scripts.measure_layer_ablation import (
    CONFIG_SCHEMA_NAME,
    measure_from_config,
)
from train_gpt import GPT


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _model() -> GPT:
    torch.manual_seed(7)
    return GPT(
        vocab_size=32,
        num_layers=3,
        model_dim=8,
        num_heads=2,
        num_kv_heads=1,
        mlp_mult=2,
        tie_embeddings=True,
        tied_embed_init_std=0.01,
        logit_softcap=30.0,
        rope_base=10000.0,
        qk_gain_init=1.5,
        acn_output=True,
    ).eval()


def _model_config() -> dict:
    return {
        "vocab_size": 32,
        "num_layers": 3,
        "model_dim": 8,
        "num_heads": 2,
        "num_kv_heads": 1,
        "mlp_mult": 2,
        "tie_embeddings": True,
        "tied_embed_init_std": 0.01,
        "logit_softcap": 30.0,
        "rope_base": 10000.0,
        "qk_gain_init": 1.5,
        "acn_output": True,
    }


class BlockMaskTests(unittest.TestCase):
    def setUp(self) -> None:
        self.model = _model()
        self.inputs = torch.tensor([[1, 2, 3], [4, 5, 6]])
        self.targets = torch.tensor([[2, 3, 4], [5, 6, 7]])

    def test_all_kept_matches_ordinary_loss_and_states(self) -> None:
        keep = torch.ones(3, dtype=torch.bool)
        ordinary = self.model.encode_hidden_states(self.inputs)
        masked = self.model.encode_hidden_states_with_block_mask(self.inputs, keep)
        for left, right in zip((ordinary[0], ordinary[1], *ordinary[2]), (masked[0], masked[1], *masked[2])):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
        token_nll = self.model.forward_layer_ablation(self.inputs, self.targets, keep)
        torch.testing.assert_close(token_nll.mean(), self.model(self.inputs, self.targets))

    def test_identity_bypass_occurs_after_decoder_skip(self) -> None:
        all_kept = torch.ones(3, dtype=torch.bool)
        x0, _, kept_states = self.model.encode_hidden_states_with_block_mask(self.inputs, all_kept)

        encoder_mask = all_kept.clone()
        encoder_mask[0] = False
        _, _, encoder_states = self.model.encode_hidden_states_with_block_mask(
            self.inputs, encoder_mask
        )
        torch.testing.assert_close(encoder_states[0], x0, rtol=0, atol=0)

        decoder_mask = all_kept.clone()
        decoder_mask[1] = False
        _, _, decoder_states = self.model.encode_hidden_states_with_block_mask(
            self.inputs, decoder_mask
        )
        expected_decoder_input = (
            kept_states[0]
            + self.model.skip_weights[0][None, None, :] * kept_states[0]
        )
        torch.testing.assert_close(decoder_states[1], expected_decoder_input)

    def test_malformed_masks_fail_closed(self) -> None:
        with self.assertRaises(TypeError):
            self.model.forward_layer_ablation(
                self.inputs, self.targets, torch.ones(3, dtype=torch.float32)
            )
        with self.assertRaises(ValueError):
            self.model.forward_layer_ablation(
                self.inputs, self.targets, torch.ones(2, dtype=torch.bool)
            )


class AggregationTests(unittest.TestCase):
    def test_signed_context_bootstrap_is_reproducible(self) -> None:
        reference = np.zeros((2, 3), dtype=np.float32)
        ablated = np.stack([
            np.ones((2, 3), dtype=np.float32),
            -np.ones((2, 3), dtype=np.float32),
        ])
        keys = np.asarray([[0, 0], [0, 1], [0, 2], [1, 0], [1, 1], [1, 2]])
        first = aggregate_ablation(
            reference,
            ablated,
            keys,
            ["block_00", "block_01"],
            bootstrap_draws=32,
            seed=9,
        )
        second = aggregate_ablation(
            reference,
            ablated,
            keys,
            ["block_00", "block_01"],
            bootstrap_draws=32,
            seed=9,
        )
        self.assertEqual(first, second)
        self.assertEqual(first["layers"][0]["mean_delta_nats_per_token"], 1.0)
        self.assertEqual(first["layers"][1]["mean_delta_nats_per_token"], -1.0)
        self.assertEqual(first["bootstrap_unit"], "context")


class MeasurementContractTests(unittest.TestCase):
    def test_cpu_measurement_uses_probe_v2_and_writes_diagnostic(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shard = root / "fineweb_train_000000.bin"
            header = np.zeros(256, dtype="<i4")
            header[0] = 20240520
            header[1] = 1
            header[2] = 64
            with shard.open("wb") as handle:
                header.tofile(handle)
                (np.arange(64, dtype="<u2") % 32).tofile(handle)
            tokens = root / "tokens.npy"
            positions = root / "positions.npy"
            manifest = root / "probe.json"
            probe_config_path = root / "probe-config.json"
            probe_config = {
                "schema_name": PROBE_SCHEMA_NAME,
                "schema_version": PROBE_SCHEMA_VERSION,
                "source_shard": str(shard),
                "source_shard_sha256": _sha256(shard),
                "source_split_role": "training",
                "tokens_output": str(tokens),
                "positions_output": str(positions),
                "manifest_output": str(manifest),
                "context_length": 3,
                "n_contexts": 2,
                "positions_per_context": 2,
                "minimum_position": 0,
                "seed": 19,
            }
            probe_config_path.write_text(json.dumps(probe_config), encoding="utf-8")
            make_probe(probe_config_path)

            checkpoint = root / "model.pt"
            torch.save(_model().state_dict(), checkpoint)
            output = root / "ablation.json"
            config_path = root / "ablation-config.json"
            train_source = Path(__file__).resolve().parent / "train_gpt.py"
            config = {
                "schema_name": CONFIG_SCHEMA_NAME,
                "schema_version": 1,
                "arm": "acn",
                "seed": 7,
                "training_step": 0,
                "checkpoint_path": str(checkpoint),
                "checkpoint_sha256": _sha256(checkpoint),
                "probe_manifest_path": str(manifest),
                "probe_manifest_sha256": _sha256(manifest),
                "output_path": str(output),
                "train_gpt_sha256": _sha256(train_source),
                "device": "cpu",
                "dtype": "float32",
                "measurement_batch_size": 1,
                "compile_ablation": False,
                "bootstrap_draws": 16,
                "bootstrap_seed": 23,
                "intervention": INTERVENTION,
                "loss": LOSS,
                "model": _model_config(),
            }
            config_path.write_text(json.dumps(config), encoding="utf-8")
            result = measure_from_config(config_path)
            self.assertEqual(result["status"], "diagnostic_only_no_graduation")
            self.assertEqual(result["n_layers"], 3)
            self.assertEqual(result["n_samples"], 4)
            self.assertEqual(json.loads(output.read_text(encoding="utf-8")), result)


if __name__ == "__main__":
    unittest.main()
