"""Pure aggregation for registered block identity-bypass measurements."""

from __future__ import annotations

import re

import numpy as np


ABLATION_SCHEMA_NAME = "parsimonia.layer_ablation_result"
ABLATION_SCHEMA_VERSION = 1
INTERVENTION = "block_identity_bypass_after_skip"
LOSS = "cross_entropy_nats"
_BLOCK_NAME = re.compile(r"^block_[0-9]{2,}$")


def _finite_float_array(value: np.ndarray, shape_rank: int, label: str) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim != shape_rank or not np.issubdtype(array.dtype, np.floating):
        raise ValueError(f"{label} must be a rank-{shape_rank} floating array")
    if not np.isfinite(array).all():
        raise ValueError(f"{label} must contain only finite values")
    return array.astype(np.float64, copy=False)


def aggregate_ablation(
    reference_nll: np.ndarray,
    ablated_nll: np.ndarray,
    sample_keys: np.ndarray,
    layer_names: list[str],
    *,
    bootstrap_draws: int,
    seed: int,
) -> dict:
    """Aggregate paired token NLL changes with a context-block bootstrap.

    Positive delta means the block's identity bypass increased NLL.  Contexts,
    rather than individual token rows, are the resampling unit.
    """
    reference = _finite_float_array(reference_nll, 2, "reference_nll")
    ablated = _finite_float_array(ablated_nll, 3, "ablated_nll")
    if ablated.shape[1:] != reference.shape:
        raise ValueError("ablated_nll must have shape [layers, *reference_nll.shape]")
    if len(layer_names) != ablated.shape[0] or len(set(layer_names)) != len(layer_names):
        raise ValueError("layer_names must be unique and match the ablation layer axis")
    if not all(_BLOCK_NAME.fullmatch(name) for name in layer_names):
        raise ValueError("layer_names must contain only block_XX names")
    if isinstance(bootstrap_draws, bool) or not isinstance(bootstrap_draws, int) or bootstrap_draws <= 0:
        raise ValueError("bootstrap_draws must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")

    keys = np.asarray(sample_keys)
    if keys.ndim != 2 or keys.shape[1] != 2 or not np.issubdtype(keys.dtype, np.integer):
        raise ValueError("sample_keys must contain integer [context, position] rows")
    if len(keys) < 4 or (keys < 0).any():
        raise ValueError("sample_keys must contain at least four nonnegative rows")
    if keys.tolist() != sorted(keys.tolist()) or len({tuple(row) for row in keys.tolist()}) != len(keys):
        raise ValueError("sample_keys must be unique and lexicographically ordered")
    if (keys[:, 0] >= reference.shape[0]).any() or (keys[:, 1] >= reference.shape[1]).any():
        raise ValueError("sample_keys exceed the NLL array bounds")

    context_ids, counts = np.unique(keys[:, 0], return_counts=True)
    if len(context_ids) < 2 or len(set(counts.tolist())) != 1:
        raise ValueError("context bootstrap requires at least two equally sampled contexts")
    reference_selected = reference[keys[:, 0], keys[:, 1]]
    ablated_selected = ablated[:, keys[:, 0], keys[:, 1]]
    paired_delta = ablated_selected - reference_selected[None, :]
    context_delta = np.stack(
        [paired_delta[:, keys[:, 0] == context_id].mean(axis=1) for context_id in context_ids],
        axis=1,
    )

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(context_ids), size=(bootstrap_draws, len(context_ids)))
    boot_means = context_delta[:, draws].mean(axis=2)
    rows = []
    for index, name in enumerate(layer_names):
        delta = paired_delta[index]
        rows.append({
            "index": index,
            "name": name,
            "mean_delta_nats_per_token": float(context_delta[index].mean()),
            "median_delta_nats_per_token": float(np.median(delta)),
            "context_bootstrap_ci95": [
                float(np.quantile(boot_means[index], 0.025)),
                float(np.quantile(boot_means[index], 0.975)),
            ],
            "token_win_fraction": float(np.mean(delta > 0.0)),
            "context_deltas_nats_per_token": context_delta[index].tolist(),
        })

    return {
        "schema_name": ABLATION_SCHEMA_NAME,
        "schema_version": ABLATION_SCHEMA_VERSION,
        "status": "diagnostic_only_no_graduation",
        "intervention": INTERVENTION,
        "loss": LOSS,
        "positive_delta_means": "identity bypass increased next-token NLL",
        "n_layers": int(ablated.shape[0]),
        "n_contexts": int(len(context_ids)),
        "positions_per_context": int(counts[0]),
        "n_samples": int(len(keys)),
        "bootstrap_unit": "context",
        "bootstrap_draws": bootstrap_draws,
        "bootstrap_seed": seed,
        "context_ids": context_ids.astype(int).tolist(),
        "reference_mean_nll": float(reference_selected.mean()),
        "layers": rows,
    }
