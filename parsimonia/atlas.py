"""Pure offline measurements for a layerwise hidden-state atlas.

Trace arrays have shape ``[layers, samples, hidden_dim]``.  Every layer uses
the same ordered token positions: equal-N is a schema property, not a best
effort convention.  The module deliberately knows nothing about training and
does not import PyTorch or CoPhy; the CLI injects CoPhy's registered estimator
functions, while unit tests can use deterministic fixtures.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Callable

import numpy as np


SCHEMA_VERSION = 1


def _validate_trace(trace: np.ndarray) -> np.ndarray:
    values = np.asarray(trace)
    if values.ndim != 3:
        raise ValueError("trace must have shape [layers, samples, hidden_dim]")
    if values.shape[0] < 2 or values.shape[1] < 4 or values.shape[2] < 2:
        raise ValueError("trace requires >=2 layers, >=4 samples, and >=2 dimensions")
    if not np.issubdtype(values.dtype, np.floating):
        raise TypeError("trace must be floating point")
    if not np.isfinite(values).all():
        raise ValueError("trace must contain only finite values")
    return values.astype(np.float64, copy=False)


def _validate_sample_keys(sample_keys: np.ndarray, n_samples: int) -> np.ndarray:
    keys = np.asarray(sample_keys)
    if keys.shape != (n_samples, 2):
        raise ValueError("sample_keys must have shape [samples, 2]")
    if not np.issubdtype(keys.dtype, np.integer):
        raise TypeError("sample_keys must contain integer [batch, position] pairs")
    if (keys < 0).any():
        raise ValueError("sample_keys cannot contain negative indices")
    if len({tuple(row) for row in keys.tolist()}) != n_samples:
        raise ValueError("sample_keys must be unique")
    return keys.astype(np.int64, copy=False)


def participation_ratio(points: np.ndarray) -> float:
    """Effective covariance rank, invariant to a uniform rescaling."""
    x = np.asarray(points, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 2:
        raise ValueError("points must have shape [samples, dimensions]")
    x = x - x.mean(axis=0, keepdims=True)
    singular_values = np.linalg.svd(x, compute_uv=False)
    eigenvalues = np.square(singular_values)
    denominator = float(np.square(eigenvalues).sum())
    if denominator == 0.0:
        return 0.0
    return float(np.square(eigenvalues.sum()) / denominator)


def _neighbor_indices(points: np.ndarray, k: int) -> np.ndarray:
    if not 1 <= k < len(points):
        raise ValueError("k must satisfy 1 <= k < n_samples")
    x = np.asarray(points, dtype=np.float64)
    squared_norms = np.square(x).sum(axis=1, keepdims=True)
    distances = squared_norms + squared_norms.T - 2.0 * (x @ x.T)
    np.fill_diagonal(distances, np.inf)
    nearest = np.argpartition(distances, kth=k - 1, axis=1)[:, :k]
    return nearest


def neighbor_retention(left: np.ndarray, right: np.ndarray, k: int) -> float:
    """Mean fraction of k-nearest neighbors retained across two layers."""
    if np.asarray(left).shape != np.asarray(right).shape:
        raise ValueError("neighbor-retention inputs must have identical shapes")
    a = _neighbor_indices(left, k)
    b = _neighbor_indices(right, k)
    overlaps = [len(set(row_a).intersection(row_b)) / k for row_a, row_b in zip(a, b)]
    return float(np.mean(overlaps))


def linear_cka(left: np.ndarray, right: np.ndarray) -> float:
    """Linear centered-kernel alignment without materializing N-by-N kernels."""
    x = np.asarray(left, dtype=np.float64)
    y = np.asarray(right, dtype=np.float64)
    if x.shape != y.shape or x.ndim != 2:
        raise ValueError("CKA inputs must have the same [samples, dimensions] shape")
    x = x - x.mean(axis=0, keepdims=True)
    y = y - y.mean(axis=0, keepdims=True)
    cross = np.square(x.T @ y).sum()
    norm_x = np.sqrt(np.square(x.T @ x).sum())
    norm_y = np.sqrt(np.square(y.T @ y).sum())
    denominator = float(norm_x * norm_y)
    return float(cross / denominator) if denominator > 0 else 0.0


def _row_rms_normalize(points: np.ndarray) -> np.ndarray:
    x = np.asarray(points, dtype=np.float64)
    rms = np.sqrt(np.square(x).mean(axis=1, keepdims=True))
    return x / np.maximum(rms, np.finfo(np.float64).eps)


def analyze_trace(
    trace: np.ndarray,
    layer_names: list[str],
    *,
    k: int,
    n_null: int,
    seed: int,
    knn_dimension: Callable[[np.ndarray, int], tuple[float, float]],
    null_summary: Callable[[np.ndarray, float], dict],
) -> dict:
    """Measure every layer and calibrate adjacent-neighbor retention.

    The row-permutation null keeps each layer's marginal point cloud intact but
    destroys token identity.  Intrinsic dimension is reported descriptively;
    it is not promoted to a training target by this function.
    """
    values = _validate_trace(trace)
    if len(layer_names) != values.shape[0] or len(set(layer_names)) != len(layer_names):
        raise ValueError("layer_names must be unique and match the layer axis")
    if n_null <= 0:
        raise ValueError("n_null must be positive")
    if not 1 <= k < values.shape[1]:
        raise ValueError("k must satisfy 1 <= k < n_samples")

    rng = np.random.default_rng(seed)
    normalized = np.stack([_row_rms_normalize(points) for points in values])
    final = normalized[-1]
    layers = []
    for index, (name, points) in enumerate(zip(layer_names, normalized)):
        knn_dim, knn_err = knn_dimension(points, k)
        row = {
            "index": index,
            "name": name,
            "participation_ratio": participation_ratio(points),
            "knn_dimension_mle": float(knn_dim),
            "knn_dimension_error": float(knn_err),
            "linear_cka_to_final": linear_cka(points, final),
        }
        if index == 0:
            row["neighbor_retention_from_previous"] = None
            row["neighbor_retention_null"] = None
        else:
            previous = normalized[index - 1]
            observed = neighbor_retention(previous, points, k)
            null = np.asarray([
                neighbor_retention(previous, points[rng.permutation(len(points))], k)
                for _ in range(n_null)
            ])
            row["neighbor_retention_from_previous"] = observed
            row["neighbor_retention_null"] = null_summary(null, observed)
        layers.append(row)

    readout_delta = values[-1] - values[-2]
    readout_base_rms = float(np.sqrt(np.square(values[-2]).mean()))
    readout_displacement = float(np.sqrt(np.square(readout_delta).mean()) / max(
        readout_base_rms, np.finfo(np.float64).eps
    ))
    return {
        "schema_version": SCHEMA_VERSION,
        "n_layers": int(values.shape[0]),
        "n_samples": int(values.shape[1]),
        "hidden_dim": int(values.shape[2]),
        "k": int(k),
        "n_null": int(n_null),
        "seed": int(seed),
        "row_rms_normalized": True,
        "readout_displacement_rms_ratio": readout_displacement,
        "layers": layers,
    }


def save_trace_archive(
    path: Path,
    trace: np.ndarray,
    sample_keys: np.ndarray,
    layer_names: list[str],
    metadata: dict,
) -> None:
    values = _validate_trace(trace).astype(np.float32)
    keys = _validate_sample_keys(sample_keys, values.shape[1])
    if len(layer_names) != values.shape[0] or len(set(layer_names)) != len(layer_names):
        raise ValueError("layer_names must be unique and match the layer axis")
    if metadata.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"metadata.schema_version must equal {SCHEMA_VERSION}")
    encoded_metadata = json.dumps(metadata, sort_keys=True, separators=(",", ":"))

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            trace=values,
            sample_keys=keys,
            layer_names=np.asarray(layer_names, dtype=np.str_),
            metadata=np.asarray(encoded_metadata, dtype=np.str_),
        )
    os.replace(temporary, target)


def load_trace_archive(path: Path) -> tuple[np.ndarray, np.ndarray, list[str], dict]:
    with np.load(Path(path), allow_pickle=False) as archive:
        required = {"trace", "sample_keys", "layer_names", "metadata"}
        if set(archive.files) != required:
            raise ValueError(f"trace archive keys must be exactly {sorted(required)}")
        trace = _validate_trace(archive["trace"])
        sample_keys = _validate_sample_keys(archive["sample_keys"], trace.shape[1])
        layer_names = archive["layer_names"].astype(str).tolist()
        metadata = json.loads(str(archive["metadata"].item()))
    if len(layer_names) != trace.shape[0] or len(set(layer_names)) != len(layer_names):
        raise ValueError("archive layer_names must be unique and match the trace")
    if metadata.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported trace archive schema_version")
    return trace, sample_keys, layer_names, metadata
