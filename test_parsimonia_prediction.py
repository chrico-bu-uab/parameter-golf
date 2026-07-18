from __future__ import annotations

import unittest

from parsimonia.prediction import (
    EXPECTED_DIRECTION,
    PRIMARY_FEATURE,
    evaluate_prediction,
    join_atlas_and_ablation,
)


def _artifacts(outcomes: list[float]) -> tuple[dict, dict]:
    provenance = {
        "arm": "baseline",
        "seed": 7,
        "training_step": 10,
        "checkpoint_sha256": "a" * 64,
        "probe_manifest_sha256": "b" * 64,
        "token_ids_sha256": "c" * 64,
        "positions_sha256": "d" * 64,
        "train_gpt_sha256": "e" * 64,
        "model": {"num_layers": 3},
    }
    atlas = {
        "sample_key_count": 12,
        "trace_metadata": provenance,
        "layers": [
            {"name": "embedding", "neighbor_retention_from_previous": None},
            {"name": "block_00", "neighbor_retention_from_previous": 0.9},
            {"name": "block_01", "neighbor_retention_from_previous": 0.5},
            {"name": "block_02", "neighbor_retention_from_previous": 0.1},
            {"name": "readout", "neighbor_retention_from_previous": 0.95},
        ],
    }
    ablation = {
        **provenance,
        "n_samples": 12,
        "layers": [
            {"name": f"block_{index:02d}", "mean_delta_nats_per_token": value}
            for index, value in enumerate(outcomes)
        ],
    }
    return atlas, ablation


class PredictionTests(unittest.TestCase):
    def test_monotone_signal_and_reverse_have_opposite_rho(self) -> None:
        positive = evaluate_prediction(
            [0.1, 0.5, 0.9],
            [0.2, 0.4, 0.8],
            ["block_00", "block_01", "block_02"],
            feature=PRIMARY_FEATURE,
            expected_direction=EXPECTED_DIRECTION,
            permutations=20,
            seed=4,
        )
        reverse = evaluate_prediction(
            [0.1, 0.5, 0.9],
            [0.8, 0.4, 0.2],
            ["block_00", "block_01", "block_02"],
            feature=PRIMARY_FEATURE,
            expected_direction=EXPECTED_DIRECTION,
            permutations=20,
            seed=4,
        )
        self.assertEqual(positive["spearman_rho"], 1.0)
        self.assertEqual(reverse["spearman_rho"], -1.0)
        self.assertFalse(positive["unrestricted_permutation_sanity_only"]["confirmatory"])

    def test_join_uses_neighbor_rearrangement_and_matches_provenance(self) -> None:
        atlas, ablation = _artifacts([0.2, 0.4, 0.8])
        result = join_atlas_and_ablation(
            atlas,
            ablation,
            feature=PRIMARY_FEATURE,
            expected_direction=EXPECTED_DIRECTION,
            permutations=20,
            seed=4,
        )
        self.assertEqual(result["geometry"], [0.09999999999999998, 0.5, 0.9])
        self.assertEqual(result["spearman_rho"], 1.0)

    def test_nine_element_circular_shift_floors_at_one_ninth_and_is_not_confirmatory(self) -> None:
        # A perfect nine-element prediction: geometry and outcome are the same
        # strictly-increasing vector, so the observed rho is 1.0 and beats every
        # non-identity cyclic rotation. The circular-shift null therefore returns
        # its minimum attainable p, 1/len(x) = 1/9.
        increasing = [float(value) for value in range(9)]
        result = evaluate_prediction(
            increasing,
            increasing,
            [f"block_{index:02d}" for index in range(9)],
            feature=PRIMARY_FEATURE,
            expected_direction=EXPECTED_DIRECTION,
            permutations=20,
            seed=4,
        )
        null = result["circular_shift_null"]
        self.assertEqual(result["spearman_rho"], 1.0)
        self.assertEqual(null["p_one_sided_plus_one"], 1.0 / 9.0)
        self.assertEqual(null["min_attainable_p_one_sided_plus_one"], 1.0 / 9.0)
        self.assertFalse(null["confirmatory"])
        self.assertEqual(null["role"], "screening_and_falsification_only")
        # 1/9 ~= 0.1111 exceeds both conventional alphas, so even a perfect
        # nine-element, single-checkpoint correlation cannot be confirmatory.
        self.assertGreater(1.0 / 9.0, 0.10)
        self.assertGreater(1.0 / 9.0, 0.05)

    def test_constant_feature_and_provenance_mismatch_fail_closed(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_prediction(
                [0.5, 0.5, 0.5],
                [0.2, 0.4, 0.8],
                ["block_00", "block_01", "block_02"],
                feature=PRIMARY_FEATURE,
                expected_direction=EXPECTED_DIRECTION,
                permutations=20,
                seed=4,
            )
        atlas, ablation = _artifacts([0.2, 0.4, 0.8])
        ablation["checkpoint_sha256"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "checkpoint_sha256"):
            join_atlas_and_ablation(
                atlas,
                ablation,
                feature=PRIMARY_FEATURE,
                expected_direction=EXPECTED_DIRECTION,
                permutations=20,
                seed=4,
            )


if __name__ == "__main__":
    unittest.main()
