"""Label-independent collision-signature splits and energy-midpoint jobs."""

from __future__ import annotations
import hashlib
from collections import defaultdict

SIGNAL = (0, 1, 2, 3, 8)
IDLER = (4, 5, 6, 7)
import numpy as np


def signature(row) -> tuple[tuple[int, ...], tuple[int, ...]]:
    return tuple(
        tuple(sorted((int(row[i]) for i in side if row[i]), reverse=True))
        for side in (SIGNAL, IDLER)
    )


def choose_signatures(patterns, fraction=0.2, seed=2026111001):
    if not 0 < fraction < 1:
        raise ValueError("fraction must be strictly between zero and one")
    groups = defaultdict(set)
    for row in np.unique(patterns, axis=0):
        groups[int(row.sum())].add(signature(row))
    selected = set()
    counts = {}
    for n, signatures in sorted(groups.items()):
        order = sorted(
            signatures, key=lambda s: hashlib.sha256(f"{seed}:{s}".encode()).digest()
        )
        count = (
            0
            if len(order) == 1
            else min(len(order) - 1, max(1, round(fraction * len(order))))
        )
        selected.update(order[:count])
        counts[str(n)] = {"available": len(order), "held_out": count}
    return selected, counts


def heldout_mask(patterns, selected):
    unique, inverse = np.unique(patterns, axis=0, return_inverse=True)
    return np.asarray([signature(row) in selected for row in unique], dtype=bool)[
        inverse
    ]


def remove_signatures(arrays, selected):
    output = {k: v.copy() for k, v in arrays.items()}
    removed = heldout_mask(arrays["query_pattern"], selected)
    valid = arrays["query_log_probability_valid"]
    owner = arrays["query_adjacency_index"]
    totals = arrays["query_pattern"].sum(axis=-1)
    order = np.argsort(owner, kind="stable")
    for circuit_rows in np.split(order, np.flatnonzero(np.diff(owner[order])) + 1):
        circuit = int(owner[circuit_rows[0]])
        for n in np.unique(totals[circuit_rows]):
            rows = circuit_rows[totals[circuit_rows] == n]
            targets = rows[removed[rows]]
            if not len(targets):
                continue
            replacements = rows[~removed[rows] & valid[rows]]
            if not len(replacements):
                raise ValueError(f"No retained query at circuit={circuit}, N={n}")
            output["query_pattern"][targets] = arrays["query_pattern"][replacements[0]]
    output["query_log_probability_valid"][removed] = False
    output["query_probability"][removed] = 0.0
    output["query_log_probability"][removed] = 0.0
    assert not heldout_mask(output["query_pattern"], selected).any()
    assert np.array_equal(output["adjacency_reim"], arrays["adjacency_reim"])
    assert np.array_equal(
        output["query_log_probability"][~removed],
        arrays["query_log_probability"][~removed],
    )
    return output, removed


def build_source_jobs(test, meta, circuits_per_energy=32):
    energies = [0.001, 0.01, 0.1, 0.3, 0.5, *range(1, 21)]
    midpoints = [(a + b) / 2 for a, b in zip(energies[:-1], energies[1:])]
    if circuits_per_energy not in (16, 32):
        raise ValueError("circuits_per_energy must be 16 or 32")
    jobs = []
    for left, right, midpoint in zip(energies[:-1], energies[1:], midpoints):
        choices = np.flatnonzero(
            np.isclose(meta["pump_energy_pj"], left, rtol=1e-6, atol=1e-9)
        )
        choices = sorted(choices, key=lambda i: int(meta["haar_seed"][i]))[
            :circuits_per_energy
        ]
        if len(choices) != circuits_per_energy:
            raise ValueError("Insufficient test circuits at an energy endpoint")
        for circuit in choices:
            rows = np.flatnonzero(
                (test["query_adjacency_index"] == circuit)
                & np.char.startswith(meta["query_role"].astype(str), "iid")
            )
            if len(rows) != 96:
                raise ValueError("Expected 96 ID queries per reused test circuit")
            jobs.append(
                {
                    "job_id": len(jobs),
                    "energy_pj": midpoint,
                    "bracket_pj": [left, right],
                    "test_circuit_index": int(circuit),
                    "haar_seed": int(meta["haar_seed"][circuit]),
                    "unitary_reim": meta["haar_unitary_reim"][circuit].tolist(),
                    "query_pattern": test["query_pattern"][rows].tolist(),
                    "original_query_indices": rows.tolist(),
                }
            )
    # Match the released array order: first sixteen per energy, then the rest.
    if circuits_per_energy == 32:
        jobs = [j for i, j in enumerate(jobs) if i % 32 < 16] + [
            j for i, j in enumerate(jobs) if i % 32 >= 16
        ]
        for index, job in enumerate(jobs):
            job["job_id"] = index
    return midpoints, jobs
