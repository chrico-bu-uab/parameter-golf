from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from parsimonia.atlas import (
    analyze_trace,
    linear_cka,
    load_trace_archive,
    neighbor_retention,
    participation_ratio,
    save_trace_archive,
)
from scripts.capture_atlas import capture_from_config, load_config
from scripts.make_atlas_probe import make_probe
from parsimonia.probe import PROBE_SCHEMA_NAME, PROBE_SCHEMA_VERSION
from train_gpt import GPT


def _model(acn_output: bool) -> GPT:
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
        acn_output=acn_output,
    ).eval()


def _manual_loss(model: GPT, atlas: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    x = model.final_norm(atlas[:, :, -1, :]).reshape(-1, atlas.size(-1))
    logits_proj = F.linear(x, model.tok_emb.weight)
    logits = model.logit_softcap * torch.tanh(logits_proj / model.logit_softcap)
    return F.cross_entropy(logits.float(), targets.reshape(-1))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ForwardAtlasTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tokens = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
        self.targets = torch.tensor([[2, 3, 4, 5], [6, 7, 8, 9]])

    def test_baseline_stage_order_and_loss_equivalence(self) -> None:
        model = _model(False)
        atlas = model.forward_atlas(self.tokens)
        self.assertEqual(atlas.shape, (2, 4, 5, 8))
        torch.testing.assert_close(atlas[:, :, -1], atlas[:, :, -2], rtol=0, atol=0)
        torch.testing.assert_close(
            model(self.tokens, self.targets),
            _manual_loss(model, atlas, self.targets),
            rtol=0,
            atol=0,
        )

    def test_acn_readout_and_loss_equivalence(self) -> None:
        model = _model(True)
        zero_atlas = model.forward_atlas(self.tokens)
        torch.testing.assert_close(zero_atlas[:, :, -1], zero_atlas[:, :, -2], rtol=0, atol=0)
        with torch.no_grad():
            model.output_scales.copy_(torch.tensor([0.0, 0.25, 0.0]))
        atlas = model.forward_atlas(self.tokens)
        expected_delta = 0.25 * atlas[:, :, 2]
        torch.testing.assert_close(
            atlas[:, :, -1] - atlas[:, :, -2], expected_delta, rtol=1e-5, atol=1e-6
        )
        torch.testing.assert_close(
            model(self.tokens, self.targets),
            _manual_loss(model, atlas, self.targets),
            rtol=1e-6,
            atol=1e-7,
        )


class AtlasMetricTests(unittest.TestCase):
    def test_known_geometry_and_identity_metrics(self) -> None:
        rng = np.random.default_rng(11)
        plane = np.column_stack([rng.normal(size=64), rng.normal(size=64), np.zeros(64)])
        line = np.column_stack([np.linspace(-1, 1, 64), np.zeros(64), np.zeros(64)])
        self.assertGreater(participation_ratio(plane), participation_ratio(line))
        self.assertAlmostEqual(neighbor_retention(plane, plane, k=5), 1.0)
        self.assertAlmostEqual(linear_cka(plane, plane), 1.0)

    def test_analysis_is_seed_reproducible(self) -> None:
        rng = np.random.default_rng(12)
        trace = np.stack([rng.normal(size=(48, 6)), rng.normal(size=(48, 6))])

        def fake_knn(points, k):
            return participation_ratio(points), 0.0

        def fake_null(values, observed):
            return {
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
                "p": float((np.sum(values >= observed) + 1) / (len(values) + 1)),
                "n_trials": len(values),
            }

        first = analyze_trace(
            trace,
            ["embedding", "readout"],
            k=4,
            n_null=12,
            seed=22,
            knn_dimension=fake_knn,
            null_summary=fake_null,
        )
        second = analyze_trace(
            trace,
            ["embedding", "readout"],
            k=4,
            n_null=12,
            seed=22,
            knn_dimension=fake_knn,
            null_summary=fake_null,
        )
        self.assertEqual(first, second)

    def test_archive_roundtrip_and_exact_keys(self) -> None:
        rng = np.random.default_rng(13)
        trace = rng.normal(size=(3, 8, 4)).astype(np.float32)
        keys = np.column_stack([np.arange(8) // 4, np.arange(8) % 4])
        metadata = {"schema_version": 1, "split_role": "training_probe_only"}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.npz"
            save_trace_archive(path, trace, keys, ["a", "b", "readout"], metadata)
            actual_trace, actual_keys, names, actual_metadata = load_trace_archive(path)
        np.testing.assert_allclose(actual_trace, trace)
        np.testing.assert_array_equal(actual_keys, keys)
        self.assertEqual(names, ["a", "b", "readout"])
        self.assertEqual(actual_metadata, metadata)


class CaptureContractTests(unittest.TestCase):
    def test_training_probe_is_deterministic_and_hash_bound(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shard = root / "fineweb_train_000000.bin"
            header = np.zeros(256, dtype="<i4")
            header[0] = 20240520
            header[1] = 1
            header[2] = 128
            with shard.open("wb") as handle:
                header.tofile(handle)
                (np.arange(128, dtype="<u2") % 32).tofile(handle)
            token_path = root / "probe_tokens.npy"
            position_path = root / "probe_positions.npy"
            manifest_path = root / "probe.json"
            config_path = root / "config.json"
            config = {
                "schema_name": PROBE_SCHEMA_NAME,
                "schema_version": PROBE_SCHEMA_VERSION,
                "source_shard": str(shard),
                "source_shard_sha256": _sha256(shard),
                "source_split_role": "training",
                "tokens_output": str(token_path),
                "positions_output": str(position_path),
                "manifest_output": str(manifest_path),
                "context_length": 8,
                "n_contexts": 4,
                "positions_per_context": 3,
                "minimum_position": 2,
                "seed": 19,
            }
            config_path.write_text(json.dumps(config), encoding="utf-8")
            first = make_probe(config_path)
            first_tokens = token_path.read_bytes()
            first_positions = position_path.read_bytes()
            second = make_probe(config_path)
            self.assertEqual(first, second)
            self.assertEqual(first_tokens, token_path.read_bytes())
            self.assertEqual(first_positions, position_path.read_bytes())
            self.assertEqual(first["split_role"], "training_probe_only")
            self.assertEqual(np.load(token_path, allow_pickle=False).shape, (4, 9))
            self.assertEqual(np.load(position_path, allow_pickle=False).shape, (12, 2))

    def test_cpu_capture_from_strict_config(self) -> None:
        model = _model(True)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "model.pt"
            shard = root / "fineweb_train_000000.bin"
            token_path = root / "tokens.npy"
            position_path = root / "positions.npy"
            manifest_path = root / "probe.json"
            probe_config_path = root / "probe-config.json"
            output_path = root / "atlas.npz"
            config_path = root / "capture.json"
            torch.save(model.state_dict(), checkpoint)
            header = np.zeros(256, dtype="<i4")
            header[0] = 20240520
            header[1] = 1
            header[2] = 64
            with shard.open("wb") as handle:
                header.tofile(handle)
                (np.arange(64, dtype="<u2") % 32).tofile(handle)
            probe_config = {
                "schema_name": PROBE_SCHEMA_NAME,
                "schema_version": PROBE_SCHEMA_VERSION,
                "source_shard": str(shard),
                "source_shard_sha256": _sha256(shard),
                "source_split_role": "training",
                "tokens_output": str(token_path),
                "positions_output": str(position_path),
                "manifest_output": str(manifest_path),
                "context_length": 3,
                "n_contexts": 2,
                "positions_per_context": 2,
                "minimum_position": 0,
                "seed": 19,
            }
            probe_config_path.write_text(json.dumps(probe_config), encoding="utf-8")
            make_probe(probe_config_path)
            positions = np.load(position_path, allow_pickle=False)
            source = Path(__file__).resolve().parent / "train_gpt.py"
            config = {
                "schema_version": 1,
                "arm": "acn",
                "seed": 7,
                "training_step": 0,
                "checkpoint_path": str(checkpoint),
                "checkpoint_sha256": _sha256(checkpoint),
                "probe_manifest_path": str(manifest_path),
                "probe_manifest_sha256": _sha256(manifest_path),
                "output_path": str(output_path),
                "train_gpt_sha256": _sha256(source),
                "device": "cpu",
                "dtype": "float32",
                "capture_batch_size": 1,
                "compile_atlas": False,
                "model": {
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
                },
            }
            config_path.write_text(json.dumps(config), encoding="utf-8")
            metadata = capture_from_config(config_path)
            trace, sample_keys, names, saved_metadata = load_trace_archive(output_path)
            self.assertEqual(trace.shape, (5, 4, 8))
            np.testing.assert_array_equal(sample_keys, positions)
            self.assertEqual(names, ["embedding", "block_00", "block_01", "block_02", "readout"])
            self.assertEqual(saved_metadata, metadata)

    def test_capture_config_has_no_missing_key_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            path.write_text(json.dumps({"schema_version": 1}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(path)

    def test_probe_rejects_validation_named_source(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shard = root / "fineweb_val_000000.bin"
            header = np.zeros(256, dtype="<i4")
            header[0] = 20240520
            header[1] = 1
            header[2] = 32
            with shard.open("wb") as handle:
                header.tofile(handle)
                (np.arange(32, dtype="<u2") % 16).tofile(handle)
            config = {
                "schema_name": PROBE_SCHEMA_NAME,
                "schema_version": PROBE_SCHEMA_VERSION,
                "source_shard": str(shard),
                "source_shard_sha256": _sha256(shard),
                "source_split_role": "training",
                "tokens_output": str(root / "tokens.npy"),
                "positions_output": str(root / "positions.npy"),
                "manifest_output": str(root / "probe.json"),
                "context_length": 3,
                "n_contexts": 2,
                "positions_per_context": 2,
                "minimum_position": 0,
                "seed": 1,
            }
            path = root / "config.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "fineweb_train"):
                make_probe(path)


if __name__ == "__main__":
    unittest.main()
