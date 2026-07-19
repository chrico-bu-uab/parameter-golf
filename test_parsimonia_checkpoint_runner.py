from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from parsimonia.probe import sha256_file
from scripts.train_parsimonia_checkpoints import (
    ARM_FILE_NAMES,
    ARM_LOG_NAMES,
    ARM_RESULT_SCHEMA_NAME,
    CONFIG_SCHEMA_NAME,
    CONFIG_SCHEMA_VERSION,
    ExplicitTrainingStream,
    finalize_pair_artifacts,
    load_run_config,
    train_arm_core,
)


ROOT = Path(__file__).resolve().parent
CAMPAIGN = ROOT / "parsimonia_checkpoint_campaign.json"
RUNNER = ROOT / "scripts" / "train_parsimonia_checkpoints.py"
PROVENANCE = ROOT / "runpod/parsimonia-discovery-1337/repository-provenance.json"


def _write_shard(path: Path, tokens: np.ndarray) -> None:
    header = np.zeros(256, dtype="<i4")
    header[0] = 20240520
    header[1] = 1
    header[2] = len(tokens)
    with path.open("wb") as handle:
        header.tofile(handle)
        np.asarray(tokens, dtype="<u2").tofile(handle)


def _tiny_model() -> dict:
    return {
        "vocab_size": 32,
        "num_layers": 2,
        "model_dim": 8,
        "num_heads": 2,
        "num_kv_heads": 1,
        "mlp_mult": 2,
        "tie_embeddings": True,
        "tied_embed_init_std": 0.005,
        "logit_softcap": 30.0,
        "rope_base": 10000.0,
        "qk_gain_init": 1.5,
    }


def _tiny_optimizer() -> dict:
    return {
        "tied_embed_lr": 0.05,
        "matrix_lr": 0.04,
        "scalar_lr": 0.04,
        "muon_momentum": 0.95,
        "muon_backend_steps": 2,
        "muon_momentum_warmup_start": 0.85,
        "muon_momentum_warmup_steps": 5,
        "beta1": 0.9,
        "beta2": 0.95,
        "adam_eps": 1e-8,
        "grad_clip_norm": 0.0,
    }


class ParsimoniaCheckpointRunnerTests(unittest.TestCase):
    def _run_tiny_arm(self, shard: Path, *, warmup_steps: int) -> tuple[dict, dict]:
        events = []
        model, metrics = train_arm_core(
            files=[shard],
            model_spec=_tiny_model(),
            optimizer_spec=_tiny_optimizer(),
            seed=1337,
            acn_output=False,
            iterations=2,
            warmup_steps=warmup_steps,
            train_batch_tokens=8,
            train_seq_len=4,
            grad_accum_steps=2,
            device=torch.device("cpu"),
            dtype=torch.float32,
            compile_model=False,
            log_every=1,
            log=events.append,
        )
        return {name: value.detach().clone() for name, value in model.state_dict().items()}, {
            "metrics": metrics,
            "events": events,
        }

    def test_training_core_completes_exact_steps_and_restores_warmup_state(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            shard = Path(temporary) / "fineweb_train_000000.bin"
            _write_shard(shard, np.arange(256, dtype=np.uint16) % 32)
            without_warmup, plain = self._run_tiny_arm(shard, warmup_steps=0)
            with_warmup, warmed = self._run_tiny_arm(shard, warmup_steps=1)
        self.assertEqual(plain["metrics"]["completed_steps"], 2)
        self.assertEqual(warmed["metrics"]["completed_steps"], 2)
        self.assertEqual(warmed["metrics"]["stream_started_at_token_offset"], 0)
        self.assertEqual(
            [event["completed_steps"] for event in warmed["events"] if event["event"] == "train_step"],
            [1, 2],
        )
        self.assertEqual(set(without_warmup), set(with_warmup))
        for name in without_warmup:
            torch.testing.assert_close(without_warmup[name], with_warmup[name], rtol=0, atol=0)

    def test_explicit_stream_is_deterministic_and_rejects_nontraining_names(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            shard = directory / "fineweb_train_000000.bin"
            _write_shard(shard, np.arange(32, dtype=np.uint16))
            first = ExplicitTrainingStream([shard]).take(41)
            second = ExplicitTrainingStream([shard]).take(41)
            torch.testing.assert_close(first, second, rtol=0, atol=0)
            forbidden = directory / "heldout_tokens.bin"
            _write_shard(forbidden, np.arange(32, dtype=np.uint16))
            with self.assertRaisesRegex(ValueError, "only explicitly registered"):
                ExplicitTrainingStream([forbidden])

    def test_runner_source_has_no_discovery_or_evaluation_calls(self) -> None:
        source = RUNNER.read_text(encoding="utf-8")
        for forbidden in (
            "import glob",
            "glob.glob(",
            "fineweb_val_",
            "load_validation_tokens",
            "eval_val(",
        ):
            self.assertNotIn(forbidden, source)

    def test_command_returns_nonzero_for_an_incomplete_pair(self) -> None:
        environment = dict(os.environ)
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        process = subprocess.run(
            [
                sys.executable,
                str(RUNNER),
                "pair",
                "--config",
                str(ROOT / "missing-pair-config.json"),
            ],
            cwd=ROOT,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        self.assertNotEqual(process.returncode, 0)

    def test_production_config_accepts_only_frozen_confirmatory_jobs(self) -> None:
        campaign_sha256 = sha256_file(CAMPAIGN)
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            output = directory / "output"
            config = {
                "schema_name": CONFIG_SCHEMA_NAME,
                "schema_version": CONFIG_SCHEMA_VERSION,
                "campaign_path": str(CAMPAIGN),
                "campaign_sha256": campaign_sha256,
                "repository_provenance_path": str(PROVENANCE),
                "repository_provenance_sha256": sha256_file(PROVENANCE),
                "job_id": "parsimonia-untouched-pair-20260718",
                "output_directory": str(output),
                "device": "cuda:0",
                "dtype": "bfloat16",
                "compile_model": True,
            }
            config_path = directory / "run.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            loaded, _, loaded_output = load_run_config(
                config_path, require_empty_output=True
            )
            self.assertEqual(loaded, config)
            self.assertEqual(loaded_output, output)
            config["job_id"] = "parsimonia-discovery-pair-1337"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "discovery is complete and immutable"):
                load_run_config(config_path, require_empty_output=False)

    def _write_synthetic_arm(
        self,
        output: Path,
        campaign: dict,
        arm: str,
        process_id: int,
    ) -> None:
        science = campaign["science_registration"]
        job = campaign["jobs"][0]
        checkpoint = output / ARM_FILE_NAMES[arm]
        torch.save({"weight": torch.arange(4)}, checkpoint)
        (output / ARM_LOG_NAMES[arm]).write_text("completed\n", encoding="utf-8")
        result = {
            "schema_name": ARM_RESULT_SCHEMA_NAME,
            "schema_version": 1,
            "status": "completed_training_only_checkpoint",
            "campaign_id": campaign["campaign_id"],
            "campaign_sha256": sha256_file(CAMPAIGN),
            "job_id": job["job_id"],
            "role": job["role"],
            "seed": job["seed"],
            "arm": arm,
            "arm_environment": {"ACN_OUTPUT": "0" if arm == "baseline" else "1"},
            "process_id": process_id,
            "completed_steps": science["training_contract"]["checkpoint_step"],
            "last_train_loss": 1.0,
            "training_seconds": 1.0,
            "model_parameters": 4,
            "stream_started_at_file_index": 0,
            "stream_started_at_token_offset": 0,
            "train_source_sha256": science["train_source_sha256"],
            "runner_sha256": science["checkpoint_runner"]["sha256"],
            "tokenizer_sha256": science["tokenizer"]["sha256"],
            "training_shards": [
                {"path": entry["path"], "sha256": entry["sha256"]}
                for entry in science["training_shards"]
            ],
            "training_contract": science["training_contract"],
            "checkpoint_file": checkpoint.name,
            "checkpoint_sha256": sha256_file(checkpoint),
            "checkpoint_bytes": checkpoint.stat().st_size,
            "checkpoint_format": "raw_torch_state_dict",
            "quantization_performed": False,
            "validation_accessed": False,
        }
        (output / f"{arm}.result.json").write_text(
            json.dumps(result), encoding="utf-8"
        )

    def _pair_fixture(self, output: Path) -> tuple[dict, dict]:
        campaign = json.loads(CAMPAIGN.read_text(encoding="utf-8"))
        self._write_synthetic_arm(output, campaign, "baseline", 101)
        self._write_synthetic_arm(output, campaign, "acn", 202)
        config = {
            "campaign_sha256": sha256_file(CAMPAIGN),
            "job_id": campaign["jobs"][0]["job_id"],
        }
        return config, campaign

    def test_pair_finalization_hashes_complete_distinct_process_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            config, campaign = self._pair_fixture(output)
            manifest = finalize_pair_artifacts(
                config=config, campaign=campaign, output_directory=output
            )
            self.assertEqual(manifest["status"], "complete_training_only_pair")
            self.assertFalse(manifest["validation_accessed"])
            self.assertEqual(len(manifest["artifacts"]), 6)
            self.assertTrue((output / "sha256sums.txt").is_file())

    def test_pair_finalization_rejects_same_process_or_incomplete_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            config, campaign = self._pair_fixture(output)
            acn_result_path = output / "acn.result.json"
            acn_result = json.loads(acn_result_path.read_text(encoding="utf-8"))
            acn_result["process_id"] = 101
            acn_result_path.write_text(json.dumps(acn_result), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "distinct child processes"):
                finalize_pair_artifacts(
                    config=config, campaign=campaign, output_directory=output
                )
            acn_result["process_id"] = 202
            acn_result_path.write_text(json.dumps(acn_result), encoding="utf-8")
            (output / ARM_FILE_NAMES["acn"]).unlink()
            with self.assertRaisesRegex(RuntimeError, "checkpoint artifact mismatch"):
                finalize_pair_artifacts(
                    config=config, campaign=campaign, output_directory=output
                )

    def test_pair_finalization_rejects_altered_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            config, campaign = self._pair_fixture(output)
            path = output / "acn.result.json"
            result = json.loads(path.read_text(encoding="utf-8"))
            result["runner_sha256"] = "0" * 64
            path.write_text(json.dumps(result), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "source/data provenance mismatch"):
                finalize_pair_artifacts(
                    config=config, campaign=campaign, output_directory=output
                )


if __name__ == "__main__":
    unittest.main()
