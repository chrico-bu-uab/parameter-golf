"""Frozen confirmatory joint test for the neighbor-rearrangement predictor.

Registered before any confirmatory checkpoint existed (see
PARSIMONIA_CONFIRMATORY_DESIGN.md). The estimand, statistic, null, and
acceptance rule are fixed here and may not be revised after unblinding:

- Units: exactly three untouched seed pairs, each contributing both arms.
- Per-pair statistic: the mean of the two arms' Spearman correlations between
  the frozen feature (neighbor_rearrangement) and the frozen outcome
  (block identity-bypass mean delta nats per token) across the nine blocks.
- Joint statistic T: the mean of the three per-pair statistics.
- Null: the exhaustive circular-shift product. For every shift vector in
  {0..8}^3 the pair's shift is applied to BOTH arms' geometry vectors (the
  damage vectors stay fixed), preserving serial structure within each
  checkpoint and the dependence between arms of a pair. 9^3 = 729
  combinations; the 728 non-identity combinations are the null samples.
- p-value: plus-one one-sided in the registered positive direction,
  (#{null T >= real T} + 1) / 729; the attainable floor is 1/729.
- Acceptance: confirm if and only if p < alpha with alpha = 0.05 (strict).
"""

from __future__ import annotations

from itertools import product

import numpy as np

from parsimonia.prediction import spearman
from parsimonia.statistical_design import plus_one_p_floor, plus_one_p_value


CONFIRMATORY_SCHEMA_NAME = "parsimonia.confirmatory_joint_result"
CONFIRMATORY_SCHEMA_VERSION = 1
REQUIRED_PAIRS = 3
LAYER_COUNT = 9
ALPHA = "0.05"
ACCEPTANCE_RULE = "p_lt_alpha"
ARM_ORDER = ("baseline", "acn")


def pair_statistic(
    geometry_by_arm: dict[str, np.ndarray],
    damage_by_arm: dict[str, np.ndarray],
    shift: int,
) -> float:
    """Mean over arms of Spearman(shifted geometry, damage) for one pair."""

    values = []
    for arm in ARM_ORDER:
        geometry = np.roll(geometry_by_arm[arm], shift)
        values.append(spearman(geometry, damage_by_arm[arm]))
    return float(np.mean(values))


def joint_test(pairs: list[dict]) -> dict:
    """Run the frozen joint test on exactly three untouched pairs.

    Each entry must be {"seed": int, "arms": {arm: {"geometry": [...],
    "ablation_delta": [...]}}} with both registered arms and nine layers.
    """

    if len(pairs) != REQUIRED_PAIRS:
        raise ValueError(f"the frozen design requires exactly {REQUIRED_PAIRS} pairs")
    seeds = [pair["seed"] for pair in pairs]
    if len(set(seeds)) != REQUIRED_PAIRS:
        raise ValueError("confirmatory pairs must have distinct seeds")

    geometry_all = []
    damage_all = []
    for pair in pairs:
        arms = pair["arms"]
        if set(arms) != set(ARM_ORDER):
            raise ValueError("every pair must contain exactly the registered arms")
        geometry_by_arm = {}
        damage_by_arm = {}
        for arm in ARM_ORDER:
            geometry = np.asarray(arms[arm]["geometry"], dtype=np.float64)
            damage = np.asarray(arms[arm]["ablation_delta"], dtype=np.float64)
            if geometry.shape != (LAYER_COUNT,) or damage.shape != (LAYER_COUNT,):
                raise ValueError(f"arm vectors must have exactly {LAYER_COUNT} layers")
            if not np.isfinite(geometry).all() or not np.isfinite(damage).all():
                raise ValueError("arm vectors must be finite")
            geometry_by_arm[arm] = geometry
            damage_by_arm[arm] = damage
        geometry_all.append(geometry_by_arm)
        damage_all.append(damage_by_arm)

    def statistic(shifts: tuple[int, ...]) -> float:
        return float(
            np.mean(
                [
                    pair_statistic(geometry_all[index], damage_all[index], shift)
                    for index, shift in enumerate(shifts)
                ]
            )
        )

    real = statistic((0,) * REQUIRED_PAIRS)
    null_values = []
    for shifts in product(range(LAYER_COUNT), repeat=REQUIRED_PAIRS):
        if all(shift == 0 for shift in shifts):
            continue
        null_values.append(statistic(shifts))
    if len(null_values) != LAYER_COUNT**REQUIRED_PAIRS - 1:
        raise RuntimeError("exhaustive null enumeration is incomplete")

    exceeding = int(np.sum(np.asarray(null_values) >= real))
    p_value = float(plus_one_p_value(exceeding, len(null_values)))
    floor = float(plus_one_p_floor(len(null_values)))
    alpha = float(ALPHA)
    confirmed = p_value < alpha

    return {
        "schema_name": CONFIRMATORY_SCHEMA_NAME,
        "schema_version": CONFIRMATORY_SCHEMA_VERSION,
        "seeds": seeds,
        "per_pair_statistic": [
            pair_statistic(geometry_all[index], damage_all[index], 0)
            for index in range(REQUIRED_PAIRS)
        ],
        "joint_statistic": real,
        "null_samples": len(null_values),
        "null_exceeding": exceeding,
        "p_one_sided_plus_one": p_value,
        "min_attainable_p": floor,
        "alpha": ALPHA,
        "acceptance_rule": ACCEPTANCE_RULE,
        "confirmed": confirmed,
        "null_family": "exhaustive_circular_shift_product_same_shift_within_pair",
        "preserves_serial_structure": True,
        "preserves_within_pair_arm_dependence": True,
    }
