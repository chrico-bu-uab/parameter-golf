import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from scripts.atlasbudget_a1_verdict import EXPECTED_SEEDS, verdict


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _mask(removed: tuple[int, ...]) -> list[bool]:
    return [index not in removed for index in range(9)]


def _result(seed: int, margin: float, *, parameter_mismatch: bool = False) -> dict:
    geometry_bpb = 1.5
    vector_base = [1.5 + seed * 1e-12 + index * 1e-8 for index in range(4096)]
    rows = {
        "geometry": (_mask((5, 6, 7)), 600, geometry_bpb, vector_base),
        "ppl_bi": (_mask((4, 6, 7)), 601 if parameter_mismatch else 600,
                    geometry_bpb + margin, [value + margin for value in vector_base]),
        "uniform_depth": (_mask((1, 4, 7)), 600, geometry_bpb + margin + 0.01,
                          [value + margin + 0.01 for value in vector_base]),
        "fixed_random": (_mask((0, 1, 7)), 600, geometry_bpb + 0.2,
                         [value + 0.2 for value in vector_base]),
    }
    selectors = {
        name: {
            "keep_mask": mask,
            "parameter_count": count,
            "holdout_bpb": bpb,
            "context_bpb": vector,
        }
        for name, (mask, count, bpb, vector) in rows.items()
    }
    return {
        "schema_name": "atlasbudget.mask_evaluation_result",
        "schema_version": 1,
        "status": "complete_mask_screen_no_model_improvement_claim",
        "seed": seed,
        "training_step": 256,
        "train_gpt_sha256": "a" * 64,
        "selector_manifest_sha256": f"{seed:064x}",
        "checkpoint_sha256": f"{seed + 10:064x}",
        "holdout_shard_sha256": "1e83ccea245bda9a3ed695d1d11abd24da8cb2b48808574a32bb1c0ff3c7bf35",
        "tokenizer_sha256": "b" * 64,
        "eval_device": "cuda:0",
        "eval_token_offset": 16_778_240,
        "eval_token_limit": 4_194_304,
        "train_seq_len": 1024,
        "selectors": selectors,
    }


class AtlasBudgetA1VerdictTests(unittest.TestCase):
    def _config(self, root: Path, margins: list[float], *, mismatch_seed: int | None = None) -> Path:
        references = []
        for seed, margin in zip(EXPECTED_SEEDS, margins, strict=True):
            path = root / f"result-{seed}.json"
            path.write_text(
                json.dumps(_result(seed, margin, parameter_mismatch=seed == mismatch_seed)),
                encoding="utf-8",
            )
            references.append({"seed": seed, "path": str(path), "sha256": _sha(path)})
        config = {
            "schema_name": "atlasbudget.a1_verdict_config",
            "schema_version": 1,
            "results": references,
            "output_path": str(root / "verdict.json"),
        }
        path = root / "config.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        return path

    def test_five_practical_wins_graduate(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            result = verdict(self._config(Path(directory), [0.002] * 5))
            self.assertEqual(result["status"], "graduated_to_a2")
            self.assertEqual(result["primary"]["one_sided_exact_sign_p"], 0.03125)
            self.assertTrue(result["graduation_gate_passed"])

    def test_mixed_signs_can_pass_kill_but_not_graduate(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            result = verdict(
                self._config(Path(directory), [0.002, 0.002, 0.002, -0.001, -0.001])
            )
            self.assertEqual(result["status"], "kill_passed_not_graduated")
            self.assertTrue(result["kill_gate_passed"])
            self.assertFalse(result["graduation_gate_passed"])

    def test_parameter_mismatch_kills_integrity(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            result = verdict(
                self._config(Path(directory), [0.002] * 5, mismatch_seed=EXPECTED_SEEDS[2])
            )
            self.assertEqual(result["status"], "killed")
            self.assertFalse(result["integrity_passed"])

    def test_result_hash_tampering_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = self._config(root, [0.002] * 5)
            config = json.loads(path.read_text(encoding="utf-8"))
            config["results"][0]["sha256"] = "0" * 64
            path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                verdict(path)


if __name__ == "__main__":
    unittest.main()
