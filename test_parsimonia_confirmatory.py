"""Tests for the frozen confirmatory joint test (design-freeze companions)."""

from __future__ import annotations

import json
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from parsimonia.confirmatory import (
    ALPHA,
    LAYER_COUNT,
    REQUIRED_PAIRS,
    joint_test,
    pair_statistic,
)
from scripts.parsimonia_confirmatory_test import run_from_config


def _aligned_pair(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    base = rng.normal(size=LAYER_COUNT)
    arms = {}
    for offset, arm in enumerate(("baseline", "acn")):
        geometry = base + rng.normal(scale=0.05, size=LAYER_COUNT)
        damage = base + rng.normal(scale=0.05, size=LAYER_COUNT) + offset * 0.01
        arms[arm] = {"geometry": geometry.tolist(), "ablation_delta": damage.tolist()}
    return {"seed": seed, "arms": arms}


def _null_pair(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    arms = {}
    for arm in ("baseline", "acn"):
        arms[arm] = {
            "geometry": rng.normal(size=LAYER_COUNT).tolist(),
            "ablation_delta": rng.normal(size=LAYER_COUNT).tolist(),
        }
    return {"seed": seed, "arms": arms}


class ConfirmatoryJointTestTests(unittest.TestCase):
    def test_null_is_exhaustive_and_floor_is_1_over_729(self):
        result = joint_test([_aligned_pair(s) for s in (1, 2, 3)])
        self.assertEqual(result["null_samples"], LAYER_COUNT**REQUIRED_PAIRS - 1)
        self.assertAlmostEqual(result["min_attainable_p"], 1.0 / 729.0)
        self.assertEqual(result["alpha"], ALPHA)
        self.assertEqual(result["acceptance_rule"], "p_lt_alpha")
        self.assertTrue(result["min_attainable_p"] < float(ALPHA))

    def test_strongly_aligned_pairs_confirm(self):
        result = joint_test([_aligned_pair(s) for s in (11, 12, 13)])
        self.assertGreater(result["joint_statistic"], 0.8)
        self.assertTrue(result["confirmed"])
        self.assertLess(result["p_one_sided_plus_one"], float(ALPHA))

    def test_unaligned_pairs_do_not_confirm(self):
        confirmed = [
            joint_test([_null_pair(s), _null_pair(s + 100), _null_pair(s + 200)])["confirmed"]
            for s in range(21, 31)
        ]
        self.assertLessEqual(sum(confirmed), 1)

    def test_same_shift_is_applied_to_both_arms(self):
        pair = _aligned_pair(7)
        geometry = {a: np.asarray(pair["arms"][a]["geometry"]) for a in pair["arms"]}
        damage = {a: np.asarray(pair["arms"][a]["ablation_delta"]) for a in pair["arms"]}
        by_hand = np.mean(
            [
                _spearman(np.roll(geometry[a], 4), damage[a])
                for a in ("baseline", "acn")
            ]
        )
        self.assertAlmostEqual(pair_statistic(geometry, damage, 4), float(by_hand))

    def test_requires_exactly_three_distinct_seed_pairs(self):
        with self.assertRaisesRegex(ValueError, "exactly 3 pairs"):
            joint_test([_aligned_pair(1), _aligned_pair(2)])
        with self.assertRaisesRegex(ValueError, "distinct seeds"):
            joint_test([_aligned_pair(1), _aligned_pair(1), _aligned_pair(2)])

    def test_config_driver_verifies_hashes_and_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pair_entries = []
            for seed in (20260718, 20260719, 20260720):
                predictions = {}
                for arm in ("baseline", "acn"):
                    pair = _aligned_pair(seed % 1000)
                    value = {
                        "schema_name": "parsimonia.geometry_prediction_result",
                        "matched_provenance": {"arm": arm, "seed": seed},
                        "geometry": pair["arms"][arm]["geometry"],
                        "ablation_delta": pair["arms"][arm]["ablation_delta"],
                    }
                    path = root / f"prediction-{seed}-{arm}.json"
                    path.write_text(json.dumps(value), encoding="utf-8")
                    predictions[arm] = {
                        "path": str(path),
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    }
                pair_entries.append({"seed": seed, "predictions": predictions})
            config = {
                "schema_name": "parsimonia.confirmatory_joint_config",
                "schema_version": 1,
                "pairs": pair_entries,
                "output_path": str(root / "joint-result.json"),
            }
            config_path = root / "joint-config.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            result = run_from_config(config_path)
            self.assertEqual(result["seeds"], [20260718, 20260719, 20260720])
            self.assertTrue((root / "joint-result.json").is_file())

            tampered = json.loads(
                (root / "prediction-20260718-baseline.json").read_text(encoding="utf-8")
            )
            tampered["geometry"][0] += 1.0
            (root / "prediction-20260718-baseline.json").write_text(
                json.dumps(tampered), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                run_from_config(config_path)


def _spearman(left: np.ndarray, right: np.ndarray) -> float:
    from parsimonia.prediction import spearman

    return spearman(left, right)


if __name__ == "__main__":
    unittest.main()
