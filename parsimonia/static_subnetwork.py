"""Static, parameter-removing block masks for AtlasBudget experiments.

The ordinary Parsimonia ablation path evaluates every block and selects its
input or output.  This module supplies the corresponding deployment path: an
omitted block is replaced by a parameter-free identity module while its depth
slot and the model's U-net skip schedule remain unchanged.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import Tensor, nn


class IdentityBypassBlock(nn.Module):
    """Parameter-free replacement with the same call signature as ``Block``."""

    def forward(self, x: Tensor, x0: Tensor) -> Tensor:
        del x0
        return x


def _validated_keep_mask(keep_mask: Sequence[bool], *, num_layers: int) -> tuple[bool, ...]:
    if isinstance(keep_mask, (str, bytes)) or len(keep_mask) != num_layers:
        raise ValueError("keep_mask must contain exactly one boolean per block")
    if any(type(value) is not bool for value in keep_mask):
        raise TypeError("keep_mask values must be booleans")
    mask = tuple(keep_mask)
    if not any(mask):
        raise ValueError("a static subnetwork must retain at least one block")
    if all(mask):
        raise ValueError("a static subnetwork must omit at least one block")
    return mask


def apply_static_block_mask(model: nn.Module, keep_mask: Sequence[bool]) -> tuple[bool, ...]:
    """Mutate ``model`` into the exact physical counterpart of a block mask.

    AtlasBudget A1 is deliberately baseline-only.  Applying the transformation
    to ACN/router readouts would silently change the meaning of their intermediate
    readout candidates and is therefore rejected.
    """

    if not hasattr(model, "blocks") or not isinstance(model.blocks, nn.ModuleList):
        raise TypeError("model must expose blocks as nn.ModuleList")
    if not hasattr(model, "readout_mode") or model.readout_mode != "baseline":
        raise ValueError("static AtlasBudget subnetworks require readout_mode='baseline'")
    if hasattr(model, "atlasbudget_keep_mask"):
        raise ValueError("a static block mask has already been applied")

    mask = _validated_keep_mask(keep_mask, num_layers=len(model.blocks))
    for index, keep in enumerate(mask):
        if not keep:
            model.blocks[index] = IdentityBypassBlock()
    model.register_buffer(
        "atlasbudget_keep_mask",
        torch.tensor(mask, dtype=torch.bool),
        persistent=True,
    )
    return mask


def stable_lowest_indices(scores: Sequence[float], *, count: int) -> tuple[int, ...]:
    """Return the lowest-scoring indices with block index as the tie-breaker."""

    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        raise ValueError("count must be a positive integer")
    if isinstance(scores, (str, bytes)) or count >= len(scores):
        raise ValueError("scores must contain more entries than count")
    values = tuple(float(value) for value in scores)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("selector scores must be finite")
    return tuple(sorted(range(len(values)), key=lambda index: (values[index], index))[:count])


def keep_mask_from_removed(num_layers: int, removed: Sequence[int]) -> tuple[bool, ...]:
    if isinstance(num_layers, bool) or not isinstance(num_layers, int) or num_layers < 2:
        raise ValueError("num_layers must be an integer of at least two")
    if isinstance(removed, (str, bytes)) or not removed:
        raise ValueError("removed must name at least one block")
    if any(isinstance(index, bool) or not isinstance(index, int) for index in removed):
        raise TypeError("removed block indices must be integers")
    removed_tuple = tuple(removed)
    if len(set(removed_tuple)) != len(removed_tuple):
        raise ValueError("removed block indices must be unique")
    if any(index < 0 or index >= num_layers for index in removed_tuple):
        raise ValueError("removed block index is outside the model")
    if len(removed_tuple) >= num_layers:
        raise ValueError("a static subnetwork must retain at least one block")
    removed_set = set(removed_tuple)
    return tuple(index not in removed_set for index in range(num_layers))


def score_selected_keep_mask(scores: Sequence[float], *, remove_count: int) -> tuple[bool, ...]:
    removed = stable_lowest_indices(scores, count=remove_count)
    return keep_mask_from_removed(len(scores), removed)


def evenly_spaced_keep_mask(*, num_layers: int, keep_count: int) -> tuple[bool, ...]:
    """Select nearest integer positions on an inclusive uniform depth grid."""

    if (
        isinstance(num_layers, bool)
        or not isinstance(num_layers, int)
        or isinstance(keep_count, bool)
        or not isinstance(keep_count, int)
        or num_layers < 2
        or keep_count < 2
        or keep_count >= num_layers
    ):
        raise ValueError("require integer 2 <= keep_count < num_layers")
    denominator = keep_count - 1
    positions = tuple(
        (2 * index * (num_layers - 1) + denominator) // (2 * denominator)
        for index in range(keep_count)
    )
    if len(set(positions)) != keep_count:
        raise ValueError("uniform depth grid produced duplicate block positions")
    keep = set(positions)
    return tuple(index in keep for index in range(num_layers))
