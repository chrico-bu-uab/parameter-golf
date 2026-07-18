"""Frozen, exploratory geometry-to-ablation prediction check."""

from __future__ import annotations

import numpy as np

from parsimonia.statistical_design import plus_one_p_floor, plus_one_p_value


PREDICTION_SCHEMA_NAME = "parsimonia.geometry_prediction_result"
PREDICTION_SCHEMA_VERSION = 1
PRIMARY_FEATURE = "neighbor_rearrangement"
EXPECTED_DIRECTION = "positive"


def _rankdata(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or len(array) < 3 or not np.isfinite(array).all():
        raise ValueError("rank input must be a finite vector with at least three values")
    order = np.argsort(array, kind="mergesort")
    ranks = np.empty(len(array), dtype=np.float64)
    start = 0
    while start < len(array):
        stop = start + 1
        while stop < len(array) and array[order[stop]] == array[order[start]]:
            stop += 1
        ranks[order[start:stop]] = (start + stop - 1) / 2.0
        start = stop
    if np.all(ranks == ranks[0]):
        raise ValueError("Spearman correlation is undefined for a constant vector")
    return ranks


def spearman(left: np.ndarray, right: np.ndarray) -> float:
    x = _rankdata(left)
    y = _rankdata(right)
    return float(np.corrcoef(x, y)[0, 1])


def evaluate_prediction(
    geometry: np.ndarray,
    ablation_delta: np.ndarray,
    layer_names: list[str],
    *,
    feature: str,
    expected_direction: str,
    permutations: int,
    seed: int,
) -> dict:
    """Evaluate the one predeclared predictor without automatic feature search."""
    if feature != PRIMARY_FEATURE:
        raise ValueError(f"feature must equal the frozen primary feature {PRIMARY_FEATURE!r}")
    if expected_direction != EXPECTED_DIRECTION:
        raise ValueError(f"expected_direction must equal {EXPECTED_DIRECTION!r}")
    if isinstance(permutations, bool) or not isinstance(permutations, int) or permutations <= 0:
        raise ValueError("permutations must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    x = np.asarray(geometry, dtype=np.float64)
    y = np.asarray(ablation_delta, dtype=np.float64)
    if x.ndim != 1 or y.shape != x.shape or len(x) < 3:
        raise ValueError("geometry and ablation_delta must be aligned vectors of length >= 3")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("prediction vectors must be finite")
    if len(layer_names) != len(x) or len(set(layer_names)) != len(layer_names):
        raise ValueError("layer_names must be unique and align with the prediction vectors")

    observed = spearman(x, y)
    depth_rho = spearman(np.arange(len(x), dtype=np.float64), y)
    circular = np.asarray([spearman(np.roll(x, shift), y) for shift in range(1, len(x))])
    circular_p = float(plus_one_p_value(int(np.sum(circular >= observed)), len(circular)))
    circular_floor = plus_one_p_floor(len(circular))
    rng = np.random.default_rng(seed)
    unrestricted = np.asarray([spearman(rng.permutation(x), y) for _ in range(permutations)])
    unrestricted_p = float(
        plus_one_p_value(int(np.sum(unrestricted >= observed)), permutations)
    )
    return {
        "schema_name": PREDICTION_SCHEMA_NAME,
        "schema_version": PREDICTION_SCHEMA_VERSION,
        "status": "exploratory_single_checkpoint_no_prediction_claim",
        "feature": feature,
        "outcome": "block_identity_bypass_mean_delta_nats_per_token",
        "expected_direction": expected_direction,
        "layer_names": layer_names,
        "geometry": x.tolist(),
        "ablation_delta": y.tolist(),
        "spearman_rho": observed,
        "depth_only_spearman_rho": depth_rho,
        "circular_shift_null": {
            "rhos": circular.tolist(),
            "p_one_sided_plus_one": circular_p,
            "min_attainable_p_one_sided_plus_one": float(circular_floor),
            "preserves_serial_structure": True,
            "confirmatory": False,
            "role": "screening_and_falsification_only",
        },
        "unrestricted_permutation_sanity_only": {
            "permutations": permutations,
            "seed": seed,
            "p_one_sided_plus_one": unrestricted_p,
            "confirmatory": False,
        },
    }


def join_atlas_and_ablation(
    atlas_result: dict,
    ablation_result: dict,
    *,
    feature: str,
    expected_direction: str,
    permutations: int,
    seed: int,
) -> dict:
    """Fail closed unless atlas and ablation provenance describe one probe."""
    if not isinstance(atlas_result, dict) or not isinstance(ablation_result, dict):
        raise TypeError("atlas_result and ablation_result must be objects")
    trace_metadata = atlas_result.get("trace_metadata")
    if not isinstance(trace_metadata, dict):
        raise ValueError("atlas result is missing trace_metadata")
    provenance_fields = (
        "arm",
        "seed",
        "training_step",
        "checkpoint_sha256",
        "probe_manifest_sha256",
        "token_ids_sha256",
        "positions_sha256",
        "train_gpt_sha256",
        "model",
    )
    for field in provenance_fields:
        if field not in trace_metadata or field not in ablation_result:
            raise ValueError(f"both artifacts must contain provenance field {field!r}")
        if trace_metadata[field] != ablation_result[field]:
            raise ValueError(f"atlas and ablation provenance disagree on {field!r}")
    if atlas_result.get("sample_key_count") != ablation_result.get("n_samples"):
        raise ValueError("atlas and ablation sample counts disagree")

    atlas_layers = atlas_result.get("layers")
    ablation_layers = ablation_result.get("layers")
    if not isinstance(atlas_layers, list) or not isinstance(ablation_layers, list):
        raise ValueError("both artifacts must contain layer rows")
    atlas_by_name = {row.get("name"): row for row in atlas_layers if isinstance(row, dict)}
    names = [row.get("name") for row in ablation_layers if isinstance(row, dict)]
    if len(names) != len(ablation_layers) or len(set(names)) != len(names):
        raise ValueError("ablation layer names must be present and unique")
    if any(name not in atlas_by_name for name in names):
        raise ValueError("atlas is missing an ablated block layer")
    retentions = [atlas_by_name[name].get("neighbor_retention_from_previous") for name in names]
    if any(value is None for value in retentions):
        raise ValueError("every ablated block requires adjacent-layer retention")
    geometry = np.asarray([1.0 - float(value) for value in retentions])
    outcome = np.asarray([float(row["mean_delta_nats_per_token"]) for row in ablation_layers])
    result = evaluate_prediction(
        geometry,
        outcome,
        names,
        feature=feature,
        expected_direction=expected_direction,
        permutations=permutations,
        seed=seed,
    )
    result["matched_provenance"] = {
        field: trace_metadata[field] for field in provenance_fields
    }
    return result
