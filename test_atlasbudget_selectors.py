import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from scripts.build_atlasbudget_selectors import build_selectors


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _prediction() -> dict:
    return {
        "schema_name": "parsimonia.geometry_prediction_result",
        "schema_version": 1,
        "status": "exploratory_single_checkpoint_no_prediction_claim",
        "feature": "neighbor_rearrangement",
        "expected_direction": "positive",
        "outcome": "block_identity_bypass_mean_delta_nats_per_token",
        "layer_names": [f"block_{index:02d}" for index in range(9)],
        "geometry": [0.9, 0.1, 0.8, 0.2, 0.7, 0.3, 0.6, 0.4, 0.5],
        "ablation_delta": [9.0, 8.0, 1.0, 7.0, 2.0, 6.0, 3.0, 5.0, 4.0],
        "matched_provenance": {"arm": "baseline", "seed": 17},
    }


class AtlasBudgetSelectorTests(unittest.TestCase):
    def _fixture(self, root: Path) -> tuple[Path, dict]:
        prediction = root / "prediction.json"
        prediction.write_text(json.dumps(_prediction()), encoding="utf-8")
        config = {
            "schema_name": "atlasbudget.selector_config",
            "schema_version": 1,
            "prediction_result_path": str(prediction),
            "prediction_result_sha256": _sha(prediction),
            "keep_count": 6,
            "fixed_random_kept_indices": [0, 1, 3, 4, 6, 8],
            "output_path": str(root / "selectors.json"),
        }
        config_path = root / "config.json"
        config_path.write_text(json.dumps(config), encoding="utf-8")
        return config_path, config

    def test_builds_all_frozen_selectors_deterministically(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config_path, _ = self._fixture(Path(directory))
            first = build_selectors(config_path)
            first_bytes = Path(first_path := Path(directory) / "selectors.json").read_bytes()
            second = build_selectors(config_path)
            self.assertEqual(first, second)
            self.assertEqual(first_bytes, first_path.read_bytes())
            self.assertEqual(sorted(first["selectors"]), [
                "fixed_random", "geometry", "ppl_bi", "uniform_depth"
            ])
            self.assertEqual(first["selectors"]["geometry"]["removed_indices"], [1, 3, 5])
            self.assertEqual(first["selectors"]["ppl_bi"]["removed_indices"], [2, 4, 6])
            self.assertEqual(first["selectors"]["uniform_depth"]["removed_indices"], [1, 4, 7])

    def test_rejects_unsorted_or_duplicate_fixed_mask(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_path, config = self._fixture(root)
            config["fixed_random_kept_indices"] = [0, 1, 3, 4, 8, 6]
            config_path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unique and sorted"):
                build_selectors(config_path)

    def test_reports_intentional_selector_convergence(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_path, config = self._fixture(root)
            prediction_path = Path(config["prediction_result_path"])
            prediction = _prediction()
            prediction["ablation_delta"] = prediction["geometry"]
            prediction_path.write_text(json.dumps(prediction), encoding="utf-8")
            config["prediction_result_sha256"] = _sha(prediction_path)
            config_path.write_text(json.dumps(config), encoding="utf-8")
            result = build_selectors(config_path)
            self.assertEqual(
                result["intentional_duplicate_masks"],
                [{
                    "selectors": ["geometry", "ppl_bi"],
                    "keep_mask": result["selectors"]["geometry"]["keep_mask"],
                }],
            )

    def test_rejects_tampered_prediction(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_path, config = self._fixture(root)
            config["prediction_result_sha256"] = "0" * 64
            config_path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                build_selectors(config_path)


if __name__ == "__main__":
    unittest.main()
