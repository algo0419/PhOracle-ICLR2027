"""Nine-rail state construction and query sampling."""
from __future__ import annotations
import itertools
from collections import defaultdict
from typing import Any, Iterable, Sequence
import numpy as np
PHOTON_TOTALS = (2, 4, 6, 8, 10, 12)
U5_RAILS = (0, 1, 2, 3, 8)
IDLER_RAILS = (4, 5, 6, 7)
QUERIES_PER_TOTAL = 16


def haar_unitary(size: int, seed: int) -> np.ndarray:
    """Sample a Haar unitary from a seed and check unitarity."""

    rng = np.random.default_rng(int(seed))
    gaussian = (
        rng.standard_normal((size, size)) + 1j * rng.standard_normal((size, size))
    ) / np.sqrt(2.0)
    q, r = np.linalg.qr(gaussian)
    diagonal = np.diag(r)
    phase = np.ones_like(diagonal)
    nonzero = np.abs(diagonal) > 0
    phase[nonzero] = diagonal[nonzero] / np.abs(diagonal[nonzero])
    unitary = q * phase[np.newaxis, :]
    error = float(np.linalg.norm(unitary.conj().T @ unitary - np.eye(size)))
    if error > 1e-12:
        raise RuntimeError(f"Haar unitary failed unitarity check: {error:.3e}")
    return unitary


def unreduced_source_state(
    covariance: np.ndarray,
    omega_s: np.ndarray,
    omega_i: np.ndarray,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Build the canonical two-rail unreduced source state."""

    from phoracle._physics.core import states
    from phoracle._physics.source_covariance.logical_qst import _LogicalPathStub

    bins = int(config["source"]["frequency_bins_per_arm"])
    return states.build_state_from_cov_unreduced(
        np.asarray(covariance, dtype=np.complex128),
        [bins, bins],
        [np.asarray(omega_s), np.asarray(omega_i)],
        ["source_output_0", "source_output_1"],
        [0, 1],
        Paths=[_LogicalPathStub(), _LogicalPathStub()],
    )


def unreduced_vacuum_state(
    bins: int, frequency_grid: np.ndarray
) -> dict[str, Any]:
    """Build the single-rail unreduced vacuum state used by Haar U(5)."""

    from phoracle._physics.core import states
    from phoracle._physics.source_covariance.logical_qst import _LogicalPathStub

    return states.build_state_from_cov_unreduced(
        0.5 * np.eye(2 * bins, dtype=np.complex128),
        [bins],
        [np.asarray(frequency_grid)],
        ["vacuum"],
        [0],
        Paths=[_LogicalPathStub()],
    )


def weak_compositions(total: int, parts: int) -> np.ndarray:
    rows: list[list[int]] = []
    for bars in itertools.combinations(range(int(total) + int(parts) - 1), int(parts) - 1):
        stops = (-1, *bars, int(total) + int(parts) - 1)
        rows.append([stops[i + 1] - stops[i] - 1 for i in range(int(parts))])
    return np.asarray(rows, dtype=np.int16)


def balanced_patterns(total_photons: int) -> np.ndarray:
    """Enumerate all nonzero-support patterns implied by four pair sources.

    The five U(5) output rails and the four bypassed idlers carry equal total
    photon counts, which determines the supported patterns.
    """

    total = int(total_photons)
    if total <= 0 or total % 2:
        raise ValueError("Four-source support has a positive even total photon number")
    pairs = total // 2
    signal = weak_compositions(pairs, len(U5_RAILS))
    idler = weak_compositions(pairs, len(IDLER_RAILS))
    rows = np.empty((len(signal) * len(idler), 9), dtype=np.int16)
    cursor = 0
    for signal_row in signal:
        for idler_row in idler:
            row = np.zeros(9, dtype=np.int16)
            row[np.asarray(U5_RAILS)] = signal_row
            row[np.asarray(IDLER_RAILS)] = idler_row
            rows[cursor] = row
            cursor += 1
    if not np.all(np.sum(rows[:, U5_RAILS], axis=1) == pairs):
        raise RuntimeError("U(5)-side photon balance failed")
    if not np.all(np.sum(rows[:, IDLER_RAILS], axis=1) == pairs):
        raise RuntimeError("Idler-side photon balance failed")
    return rows


def pair_signature(pattern: Sequence[int]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    row = np.asarray(pattern, dtype=np.int16)
    if row.shape != (9,):
        raise ValueError("A nine-rail pattern is required")
    return (
        tuple(sorted((int(row[i]) for i in U5_RAILS if row[i]), reverse=True)),
        tuple(sorted((int(row[i]) for i in IDLER_RAILS if row[i]), reverse=True)),
    )


def _group_by_signature(rows: np.ndarray) -> list[np.ndarray]:
    groups: dict[tuple[tuple[int, ...], tuple[int, ...]], list[np.ndarray]] = defaultdict(list)
    for row in rows:
        groups[pair_signature(row)].append(row)
    return [np.asarray(groups[signature], dtype=np.int16) for signature in sorted(groups)]


def _sample_signature_groups(
    groups: list[np.ndarray], *, count: int, seed: int
) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    chosen: list[np.ndarray] = []
    offset = int(rng.integers(len(groups)))
    group_order = [groups[(offset + i) % len(groups)] for i in range(len(groups))]
    cursor = 0
    while len(chosen) < int(count):
        group = group_order[cursor % len(group_order)]
        chosen.append(group[int(rng.integers(len(group)))])
        cursor += 1
    array = np.asarray(chosen, dtype=np.int16)
    if len({tuple(row) for row in array.tolist()}) != len(array):
        # Duplicate only becomes possible after cycling a small signature set.
        unique = list(dict.fromkeys(tuple(row) for row in array.tolist()))
        candidates = [
            tuple(row)
            for group in groups
            for row in group.tolist()
            if tuple(row) not in set(unique)
        ]
        rng.shuffle(candidates)
        unique.extend(candidates[: int(count) - len(unique)])
        array = np.asarray(unique, dtype=np.int16)
    if array.shape != (int(count), 9):
        raise RuntimeError("Signature-balanced query sampling failed")
    return array




def build_nine_rail_state(
    source_state: dict[str, Any], unitary: np.ndarray
) -> dict[str, Any]:
    """Repeat one exact two-output source four times and mix signal+vacuum."""

    from phoracle._physics.core import states
    from phoracle._physics.source_covariance.heralded_bell import apply_rail_unitary
    bins = int(source_state["number_of_modes"][0])
    state = source_state
    for _ in range(3):
        state = states.merge_states(state, source_state, is_reduced_cov=False)
    # Merge order is [s0,i0,s1,i1,s2,i2,s3,i3].  Re-label and sort to
    # [s0,s1,s2,s3,i0,i1,i2,i3], then append signal-grid vacuum as rail 8.
    state["Rail_number"] = [0, 4, 1, 5, 2, 6, 3, 7]
    state = states.rearrange_by_Rail_number(state, is_reduced_cov=False)
    vacuum = unreduced_vacuum_state(bins, np.asarray(source_state["frequency_grid"][0]))
    state = states.merge_states(state, vacuum, is_reduced_cov=False)
    if [int(v) for v in state["number_of_modes"]] != [bins] * 9:
        raise RuntimeError("Unexpected nine-rail full-grid state")
    if list(state["Rail_number"]) != list(range(9)):
        raise RuntimeError(f"Unexpected nine-rail ordering: {state['Rail_number']}")
    return apply_rail_unitary(state, U5_RAILS, np.asarray(unitary, dtype=np.complex128))


def pad_adjacency_9rail(
    adjacency: np.ndarray, rail_modes: Iterable[int], maximum_modes: int
) -> np.ndarray:
    sizes = [int(v) for v in rail_modes]
    if len(sizes) != 9:
        raise ValueError("Nine rail-mode counts are required")
    modes = sum(sizes)
    matrix = np.asarray(adjacency)
    if matrix.shape != (2 * modes, 2 * modes):
        raise ValueError("Adjacency shape does not match nine rail-mode counts")
    maximum = int(maximum_modes)
    if any(size > maximum for size in sizes):
        raise ValueError("Padding target is smaller than an actual rail K")
    indices: list[int] = []
    for rail, size in enumerate(sizes):
        indices.extend((rail * maximum + np.arange(size)).tolist())
    first = np.asarray(indices, dtype=np.int64)
    full = np.concatenate((first, first + 9 * maximum))
    padded = np.zeros((18 * maximum, 18 * maximum), dtype=np.complex128)
    padded[np.ix_(full, full)] = matrix
    return padded
