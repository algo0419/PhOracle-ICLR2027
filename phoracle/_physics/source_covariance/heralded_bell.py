"""Frequency-preserving interferometer propagation."""
from __future__ import annotations
from copy import deepcopy
from typing import Any, Sequence
import numpy as np


def rail_unitary_scattering(
    rail_count: int,
    rail_bin_count: int,
    rails: Sequence[int],
    unitary: np.ndarray,
) -> np.ndarray:
    """Lift a rail unitary to identical, frequency-bin-preserving blocks."""

    bins = int(rail_bin_count)
    rail_ids = tuple(int(value) for value in rails)
    matrix = np.asarray(unitary, dtype=np.complex128)
    if matrix.shape != (len(rail_ids), len(rail_ids)):
        raise ValueError("Unitary dimension must match the number of selected rails.")
    if len(set(rail_ids)) != len(rail_ids) or min(rail_ids) < 0 or max(rail_ids) >= int(rail_count):
        raise ValueError(f"Invalid rail selection {rail_ids} for {rail_count} rails.")
    scattering = np.eye(int(rail_count) * bins, dtype=np.complex128)
    for frequency_bin in range(bins):
        indices = [rail * bins + frequency_bin for rail in rail_ids]
        scattering[np.ix_(indices, indices)] = matrix
    return scattering


def apply_rail_unitary(
    state: dict[str, Any],
    rails: Sequence[int],
    unitary: np.ndarray,
) -> dict[str, Any]:
    """Apply a frequency-independent passive unitary to equal-bin rails."""

    from phoracle._physics.core import states
    out = deepcopy(state)
    rail_sizes = [int(value) for value in out["number_of_modes"]]
    if len(set(rail_sizes)) != 1:
        raise ValueError("Rail-unitary helper currently requires equal bin counts on every rail.")
    if list(out["Rail_number"]) != list(range(len(rail_sizes))):
        raise ValueError("State must be arranged in ascending one-mode-per-rail order.")
    scattering = rail_unitary_scattering(len(rail_sizes), rail_sizes[0], rails, unitary)
    out["covariance"] = states.apply_passive_channel(out["covariance"], scattering)
    return out
