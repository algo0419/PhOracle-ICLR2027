"""Rail-local detector reduction and balanced query pools."""
from __future__ import annotations
from collections import Counter, defaultdict
from typing import Any
import numpy as np
from phoracle.data.circuits import (
    IDLER_RAILS, PHOTON_TOTALS, U5_RAILS, _group_by_signature,
    _sample_signature_groups, balanced_patterns, pair_signature)
IID_QUERIES_PER_TOTAL = 16
OOD_TOTALS = (8, 10, 12)
OOD_QUERIES_PER_TOTAL = 8


def cap_rail_local_reduction(
    reduced_covariance: np.ndarray,
    basis: list[np.ndarray],
    rail_modes: list[int],
    maximum_modes_per_rail: int,
) -> tuple[np.ndarray, list[np.ndarray], list[int]]:
    """Retain at most the leading ``K`` modes in each rail-local basis."""

    from phoracle._physics.core import library

    reference_modes = [int(value) for value in rail_modes]
    maximum = int(maximum_modes_per_rail)
    if maximum < 1 or len(reference_modes) != len(basis):
        raise ValueError("A positive rail-local K cap and matching bases are required")
    kept_modes = [min(value, maximum) for value in reference_modes]
    indices: list[int] = []
    offset = 0
    for reference, kept in zip(reference_modes, kept_modes, strict=True):
        indices.extend(range(offset, offset + kept))
        offset += reference
    capped_covariance = library.get_partial_cov(
        np.asarray(reduced_covariance, dtype=np.complex128),
        1,
        np.asarray(indices, dtype=np.int64),
    )
    capped_basis = [
        np.asarray(value)[:, :kept]
        for value, kept in zip(basis, kept_modes, strict=True)
    ]
    return np.asarray(capped_covariance, dtype=np.complex128), capped_basis, kept_modes


def build_capped_rail_local_reduction(
    covariance: np.ndarray,
    rail_modes: list[int],
    frequency_grids: list[np.ndarray],
    *,
    reference_energy_fraction: float,
    maximum_modes_per_rail: int,
    consider_delay: bool = False,
    minimum_modes_per_rail: int = 1,
) -> tuple[np.ndarray, list[np.ndarray], list[int], np.ndarray, list[int]]:
    """Build the core rail-local basis once, then apply a hard per-rail K cap."""

    from phoracle._physics.core import states

    reference_covariance, reference_basis, reference_modes = states.build_V_from_cov(
        np.asarray(covariance, dtype=np.complex128),
        [int(value) for value in rail_modes],
        [np.asarray(value) for value in frequency_grids],
        frac=float(reference_energy_fraction),
        consider_delay=bool(consider_delay),
        min_keep=int(minimum_modes_per_rail),
    )
    capped_covariance, capped_basis, capped_modes = cap_rail_local_reduction(
        reference_covariance,
        reference_basis,
        [int(value) for value in reference_modes],
        int(maximum_modes_per_rail),
    )
    return (
        capped_covariance,
        capped_basis,
        capped_modes,
        np.asarray(reference_covariance, dtype=np.complex128),
        [int(value) for value in reference_modes],
    )


def build_fixed_rail_local_reduction(
    covariance: np.ndarray,
    rail_modes: list[int],
    frequency_grids: list[np.ndarray],
    retained_modes_per_rail: int = 4,
) -> tuple[np.ndarray, list[np.ndarray], list[int]]:
    """Construct each output basis and retain exactly K modes, including vacuum slots."""
    k = int(retained_modes_per_rail)
    if k < 1 or any(int(n) < k for n in rail_modes):
        raise ValueError("Each full rail must contain at least K modes")
    covariance, basis, modes, _, _ = build_capped_rail_local_reduction(
        covariance, rail_modes, frequency_grids,
        reference_energy_fraction=0.99999,
        maximum_modes_per_rail=k, minimum_modes_per_rail=k,
    )
    if modes != [k] * len(rail_modes):
        raise ValueError("Fixed detector dimensions were not preserved")
    return covariance, basis, modes


def build_query_pools(seed: int, ood_fraction: float = 0.2) -> dict[str, Any]:
    """Freeze one IID pool and a disjoint high-N literal pattern-OOD pool."""

    payload: dict[str, Any] = {
        "schema_version": 1,
        "seed": int(seed),
        "ood_fraction_within_each_signature": float(ood_fraction),
        "totals": {},
    }
    for total in PHOTON_TOTALS:
        universe = balanced_patterns(total)
        groups: dict[tuple, list[np.ndarray]] = defaultdict(list)
        for row in universe:
            groups[pair_signature(row)].append(row)
        iid_rows: list[np.ndarray] = []
        ood_rows: list[np.ndarray] = []
        for signature_index, signature in enumerate(sorted(groups)):
            group = np.asarray(groups[signature], dtype=np.int16)
            rng = np.random.default_rng(int(seed) + total * 100_003 + signature_index)
            group = group[rng.permutation(len(group))]
            if total in OOD_TOTALS:
                ood_count = max(1, int(np.floor(float(ood_fraction) * len(group))))
                if len(group) - ood_count < 1:
                    raise RuntimeError(f"N={total} signature lacks an IID remainder: {signature}")
                ood_rows.extend(group[:ood_count])
                iid_rows.extend(group[ood_count:])
            else:
                iid_rows.extend(group)
        entry = {
            "universe_count": int(len(universe)),
            "signature_count": int(len(groups)),
            "iid": np.asarray(iid_rows, dtype=np.int16).tolist(),
            "iid_count": int(len(iid_rows)),
        }
        if total in OOD_TOTALS:
            entry["pattern_ood"] = np.asarray(ood_rows, dtype=np.int16).tolist()
            entry["pattern_ood_count"] = int(len(ood_rows))
        payload["totals"][str(total)] = entry
    validate_query_pools(payload)
    return payload


def validate_query_pools(payload: dict[str, Any]) -> None:
    for total in PHOTON_TOTALS:
        entry = payload["totals"][str(total)]
        universe = {tuple(row) for row in balanced_patterns(total).tolist()}
        iid = {tuple(row) for row in entry["iid"]}
        if len(iid) != int(entry["iid_count"]):
            raise ValueError(f"Duplicate IID literal patterns at N={total}")
        if total in OOD_TOTALS:
            ood = {tuple(row) for row in entry["pattern_ood"]}
            if len(ood) != int(entry["pattern_ood_count"]):
                raise ValueError(f"Duplicate OOD literal patterns at N={total}")
            if iid & ood or iid | ood != universe:
                raise ValueError(f"IID/OOD pools do not partition N={total}")
            iid_signatures = {pair_signature(row) for row in iid}
            ood_signatures = {pair_signature(row) for row in ood}
            if iid_signatures != ood_signatures:
                raise ValueError(f"IID/OOD signatures differ at N={total}")
        elif iid != universe:
            raise ValueError(f"The N={total} IID pool must equal its universe")


def queries_for_job(
    pools: dict[str, Any], *, split: str, seed: int,
    group_cache: dict[tuple[int, str], list[np.ndarray]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    rows: list[np.ndarray] = []
    roles: list[str] = []
    for total in PHOTON_TOTALS:
        entry = pools["totals"][str(total)]
        cache_key = (total, "iid")
        groups = (
            group_cache[cache_key]
            if group_cache is not None
            else _group_by_signature(np.asarray(entry["iid"], dtype=np.int16))
        )
        selected = _sample_signature_groups(
            groups,
            count=IID_QUERIES_PER_TOTAL,
            seed=int(seed) + total * 100_003,
        )
        rows.append(selected)
        roles.extend([f"iid_n{total}"] * IID_QUERIES_PER_TOTAL)
    if split == "fresh_test":
        for total in OOD_TOTALS:
            entry = pools["totals"][str(total)]
            cache_key = (total, "pattern_ood")
            groups = (
                group_cache[cache_key]
                if group_cache is not None
                else _group_by_signature(
                    np.asarray(entry["pattern_ood"], dtype=np.int16)
                )
            )
            selected = _sample_signature_groups(
                groups,
                count=OOD_QUERIES_PER_TOTAL,
                seed=int(seed) + total * 100_003 + 1,
            )
            rows.append(selected)
            roles.extend([f"pattern_ood_n{total}"] * OOD_QUERIES_PER_TOTAL)
    patterns = np.concatenate(rows, axis=0)
    role_array = np.asarray(roles, dtype="<U32")
    expected = 120 if split == "fresh_test" else 96
    if patterns.shape != (expected, 9) or role_array.shape != (expected,):
        raise RuntimeError(f"{split} query construction failed")
    return patterns, role_array
