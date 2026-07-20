import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.train_atlasbudget_teacher import load_config


ROOT = Path(__file__).resolve().parent


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _shard(path: Path) -> None:
    header = np.zeros(256, dtype="<i4")
    header[0] = 20240520
    header[1] = 1
    header[2] = 32
    with path.open("wb") as handle:
        header.tofile(handle)
        np.arange(32, dtype="<u2").tofile(handle)


class AtlasBudgetTeacherConfigTests(unittest.TestCase):
    def _fixture(self, root: Path) -> tuple[Path, dict]:
        design = root / "design.md"
        design.write_text("frozen fixture\n", encoding="utf-8")
        provenance = root / "provenance.json"
        provenance.write_text(json.dumps({
            "schema_version": 1,
            "repository": "parameter-golf",
            "branch": "research/parsimonia",
            "commit": "a" * 40,
        }), encoding="utf-8")
        shard_paths = []
        for index in range(2):
            path = root / f"fineweb_train_{index:06d}.bin"
            _shard(path)
            shard_paths.append(path)
        tokenizer = ROOT / "data/tokenizers/fineweb_1024_bpe.model"
        source = ROOT / "train_gpt.py"
        core = ROOT / "scripts/train_parsimonia_checkpoints.py"
        config = {
            "schema_name": "atlasbudget.teacher_training_config",
            "schema_version": 1,
            "seed": 20260801,
            "design_path": str(design),
            "design_sha256": _sha(design),
            "repository_provenance_path": str(provenance),
            "repository_provenance_sha256": _sha(provenance),
            "train_source_path": str(source),
            "train_source_sha256": _sha(source),
            "training_core_path": str(core),
            "training_core_sha256": _sha(core),
            "training_shards": [
                {"path": str(path), "sha256": _sha(path), "bytes": path.stat().st_size}
                for path in shard_paths
            ],
            "tokenizer": {
                "path": str(tokenizer),
                "sha256": _sha(tokenizer),
                "bytes": tokenizer.stat().st_size,
            },
            "training": {
                "model": {
                    "vocab_size": 1024,
                    "num_layers": 9,
                    "model_dim": 512,
                    "num_heads": 8,
                    "num_kv_heads": 4,
                    "mlp_mult": 2,
                    "tie_embeddings": True,
                    "tied_embed_init_std": 0.005,
                    "logit_softcap": 30.0,
                    "rope_base": 10000.0,
                    "qk_gain_init": 1.5,
                },
                "optimizer": {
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
                },
                "iterations": 256,
                "checkpoint_step": 256,
                "warmup_steps": 20,
                "train_batch_tokens": 524_288,
                "train_seq_len": 1024,
                "grad_accum_steps": 8,
                "train_log_every": 200,
                "validation_access_allowed": False,
            },
            "device": "cuda:0",
            "dtype": "bfloat16",
            "compile_model": True,
            "output_directory": str(root / "output"),
        }
        path = root / "config.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        return path, config

    def test_exact_production_config_validates_without_training(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path, _ = self._fixture(Path(directory))
            config, shards, output = load_config(path)
            self.assertEqual(config["seed"], 20260801)
            self.assertEqual([item.name for item in shards], [
                "fineweb_train_000000.bin", "fineweb_train_000001.bin"
            ])
            self.assertFalse(output.exists())

    def test_unknown_seed_and_local_device_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path, config = self._fixture(root)
            config["seed"] = 17
            path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "not registered"):
                load_config(path)
            config["seed"] = 20260801
            config["device"] = "mps"
            path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "requires cuda:0"):
                load_config(path)

    def test_training_source_tamper_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path, config = self._fixture(root)
            config["train_source_sha256"] = "0" * 64
            path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                load_config(path)

    def test_extra_or_missing_training_values_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path, config = self._fixture(root)
            del config["training"]["train_log_every"]
            path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "training keys must be exactly"):
                load_config(path)

    def test_model_or_optimizer_drift_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path, config = self._fixture(root)
            config["training"]["model"]["model_dim"] = 1024
            path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "registered A1 teacher architecture"):
                load_config(path)
            config["training"]["model"]["model_dim"] = 512
            config["training"]["optimizer"]["matrix_lr"] = 0.05
            path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "registered A1 teacher contract"):
                load_config(path)


if __name__ == "__main__":
    unittest.main()
