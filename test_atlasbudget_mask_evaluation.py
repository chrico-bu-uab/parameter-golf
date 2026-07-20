import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

import train_gpt as training
from scripts.evaluate_atlasbudget_masks import evaluate


MODEL_SPEC = {
    "vocab_size": 1024,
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


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class AtlasBudgetMaskEvaluationTests(unittest.TestCase):
    def _fixture(self, root: Path) -> tuple[Path, dict]:
        shard = root / "fineweb_train_fresh.bin"
        header = np.zeros(256, dtype="<i4")
        header[0] = 20240520
        header[1] = 1
        header[2] = 1024
        with shard.open("wb") as handle:
            header.tofile(handle)
            (np.arange(1024, dtype="<u2") % MODEL_SPEC["vocab_size"]).tofile(handle)

        torch.manual_seed(13)
        teacher = training.GPT(**MODEL_SPEC, acn_output=False, readout_mode="baseline")
        # The production architecture zero-initializes block output projections;
        # perturb them so this bounded fixture represents a trained, non-identity
        # teacher and distinct masks must produce distinct outcome vectors.
        with torch.no_grad():
            for index, block in enumerate(teacher.blocks):
                block.attn.proj.weight.normal_(std=0.01 * (index + 1))
                block.mlp.proj.weight.normal_(std=0.01 * (index + 1))
        checkpoint = root / "teacher.pt"
        torch.save(teacher.state_dict(), checkpoint)
        train_sha = _sha(Path(__file__).resolve().parent / "train_gpt.py")
        provenance = {
            "arm": "baseline",
            "checkpoint_sha256": _sha(checkpoint),
            "model": dict(MODEL_SPEC, acn_output=False),
            "seed": 13,
            "train_gpt_sha256": train_sha,
            "training_step": 256,
        }
        selectors = {
            "fixed_random": {"keep_mask": [True, True, False]},
            "geometry": {"keep_mask": [True, False, True]},
            "ppl_bi": {"keep_mask": [False, True, True]},
            "uniform_depth": {"keep_mask": [True, False, True]},
        }
        manifest = {
            "schema_name": "atlasbudget.selector_manifest",
            "schema_version": 1,
            "status": "selector_masks_only_no_performance_claim",
            "matched_provenance": provenance,
            "keep_count": 2,
            "selectors": selectors,
        }
        manifest_path = root / "selectors.json"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        tokenizer = Path(__file__).resolve().parent / "data/tokenizers/fineweb_1024_bpe.model"
        config = {
            "schema_name": "atlasbudget.mask_evaluation_config",
            "schema_version": 1,
            "seed": 13,
            "training_step": 256,
            "train_gpt_sha256": train_sha,
            "selector_manifest_path": str(manifest_path),
            "selector_manifest_sha256": _sha(manifest_path),
            "checkpoint_path": str(checkpoint),
            "checkpoint_sha256": _sha(checkpoint),
            "holdout_shard_path": str(shard),
            "holdout_shard_sha256": _sha(shard),
            "tokenizer_path": str(tokenizer),
            "tokenizer_sha256": _sha(tokenizer),
            "model": MODEL_SPEC,
            "train_seq_len": 32,
            "eval_batch_seqs": 2,
            "eval_device": "cpu",
            "eval_token_offset": 256,
            "eval_token_limit": 256,
            "output_path": str(root / "result.json"),
        }
        config_path = root / "config.json"
        config_path.write_text(json.dumps(config), encoding="utf-8")
        return config_path, config

    def test_round_trip_preserves_context_vectors_and_intentional_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config_path, _ = self._fixture(Path(directory))
            result = evaluate(config_path)
            self.assertEqual(set(result["selectors"]), {
                "fixed_random", "geometry", "ppl_bi", "uniform_depth"
            })
            for row in result["selectors"].values():
                self.assertEqual(len(row["context_bpb"]), 8)
                self.assertTrue(np.isfinite(row["holdout_bpb"]))
            self.assertEqual(
                result["selectors"]["geometry"]["context_bpb"],
                result["selectors"]["uniform_depth"]["context_bpb"],
            )

    def test_rejects_interval_that_exceeds_shard(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_path, config = self._fixture(root)
            config["eval_token_limit"] = 1024
            config_path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "exceeds the shard"):
                evaluate(config_path)

    def test_rejects_selector_checkpoint_provenance_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_path, config = self._fixture(root)
            config["seed"] = 14
            config_path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "provenance mismatch for seed"):
                evaluate(config_path)


if __name__ == "__main__":
    unittest.main()
