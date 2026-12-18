"""Compile repeated PNR queries into an exact reusable root-of-unity plan."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import numpy as np


PLAN_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class CutoffQueryPlan:
    """Root configurations shared by queries with one total photon cutoff."""

    photon_count: int
    query_indices: np.ndarray
    root_numerators: np.ndarray
    root_denominators: np.ndarray
    term_unique_indices: tuple[np.ndarray, ...]
    raw_root_terms: int

    @property
    def unique_root_terms(self) -> int:
        return int(self.root_numerators.shape[0])

    @property
    def reuse_factor(self) -> float:
        if self.unique_root_terms == 0:
            return 1.0
        return float(self.raw_root_terms / self.unique_root_terms)


@dataclass(frozen=True)
class PNRQueryPlan:
    """Static work plan for many patterns measured against one adjacency."""

    schema_version: int
    rail_sizes: tuple[int, ...]
    patterns: np.ndarray
    owner: np.ndarray
    cutoff_groups: tuple[CutoffQueryPlan, ...]
    zero_query_indices: np.ndarray
    fingerprint: str

    @property
    def query_count(self) -> int:
        return int(self.patterns.shape[0])

    @property
    def raw_root_terms(self) -> int:
        return int(
            len(self.zero_query_indices)
            + sum(group.raw_root_terms for group in self.cutoff_groups)
        )

    @property
    def unique_root_terms(self) -> int:
        return int(
            len(self.zero_query_indices)
            + sum(group.unique_root_terms for group in self.cutoff_groups)
        )

    @property
    def reuse_factor(self) -> float:
        return float(self.raw_root_terms / max(self.unique_root_terms, 1))

    def summary(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "fingerprint": self.fingerprint,
            "queries": self.query_count,
            "rail_sizes": list(self.rail_sizes),
            "raw_root_terms": self.raw_root_terms,
            "unique_root_terms": self.unique_root_terms,
            "reuse_factor": self.reuse_factor,
            "cutoff_groups": [
                {
                    "photon_count": group.photon_count,
                    "queries": len(group.query_indices),
                    "raw_root_terms": group.raw_root_terms,
                    "unique_root_terms": group.unique_root_terms,
                    "reuse_factor": group.reuse_factor,
                }
                for group in self.cutoff_groups
            ],
        }


def _mixed_radix_digits(orders: np.ndarray) -> np.ndarray:
    total = int(math.prod(int(value) for value in orders))
    strides = np.empty(len(orders), dtype=np.int64)
    strides[-1] = 1
    for index in range(len(orders) - 2, -1, -1):
        strides[index] = strides[index + 1] * int(orders[index + 1])
    flat = np.arange(total, dtype=np.int64)
    return (flat[:, None] // strides[None, :]) % orders[None, :]


def _canonical_root(digit: int, order: int) -> tuple[int, int]:
    if digit == 0:
        return 0, 1
    divisor = math.gcd(int(digit), int(order))
    return int(digit // divisor), int(order // divisor)


def _plan_fingerprint(rail_sizes: np.ndarray, patterns: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(f"pnr-query-plan-v{PLAN_SCHEMA_VERSION}".encode("ascii"))
    digest.update(np.ascontiguousarray(rail_sizes, dtype=np.int64).tobytes())
    digest.update(np.ascontiguousarray(patterns, dtype=np.int64).tobytes())
    return digest.hexdigest()


def compile_query_plan(
    rail_sizes: np.ndarray | list[int] | tuple[int, ...],
    patterns: np.ndarray | list[list[int]],
    *,
    max_root_terms_per_query: int = 1_000_000,
) -> PNRQueryPlan:
    """Compile patterns while deduplicating mathematically identical roots.

    Deduplication is performed only within an equal-total-photon group because
    the core generating polynomial depends on the total derivative cutoff.
    """

    sizes = np.asarray(rail_sizes, dtype=np.int64).reshape(-1)
    nvecs = np.asarray(patterns, dtype=np.int64)
    if nvecs.ndim == 1:
        nvecs = nvecs[None, :]
    if sizes.ndim != 1 or len(sizes) == 0:
        raise ValueError("rail_sizes must be a non-empty one-dimensional array")
    if nvecs.ndim != 2 or nvecs.shape[1] != len(sizes):
        raise ValueError("patterns must have shape [query, len(rail_sizes)]")
    if np.any(sizes < 0) or np.any(nvecs < 0):
        raise ValueError("rail sizes and PNR occupations must be non-negative")

    owner = np.repeat(np.arange(len(sizes), dtype=np.int64), sizes)
    zero_queries = np.flatnonzero(np.sum(nvecs, axis=1) == 0).astype(np.int64)
    groups: list[CutoffQueryPlan] = []

    photon_counts = np.sum(nvecs, axis=1)
    for photon_count in sorted(set(int(value) for value in photon_counts if value > 0)):
        query_indices = np.flatnonzero(photon_counts == photon_count).astype(np.int64)
        root_lookup: dict[tuple[tuple[int, ...], tuple[int, ...]], int] = {}
        numerator_rows: list[tuple[int, ...]] = []
        denominator_rows: list[tuple[int, ...]] = []
        query_term_indices: list[np.ndarray] = []
        raw_root_terms = 0

        for query_index in query_indices:
            pattern = nvecs[int(query_index)]
            orders = pattern + 1
            term_count = int(math.prod(int(value) for value in orders))
            if term_count > int(max_root_terms_per_query):
                raise ValueError(
                    f"Query {query_index} requires {term_count} root terms, exceeding "
                    f"max_root_terms_per_query={max_root_terms_per_query}."
                )
            raw_root_terms += term_count
            digits = _mixed_radix_digits(orders)
            mapped = np.empty(term_count, dtype=np.int64)
            for term_index, digit_row in enumerate(digits):
                fractions = [
                    _canonical_root(int(digit), int(order))
                    for digit, order in zip(digit_row, orders)
                ]
                numerators = tuple(item[0] for item in fractions)
                denominators = tuple(item[1] for item in fractions)
                key = (numerators, denominators)
                unique_index = root_lookup.get(key)
                if unique_index is None:
                    unique_index = len(numerator_rows)
                    root_lookup[key] = unique_index
                    numerator_rows.append(numerators)
                    denominator_rows.append(denominators)
                mapped[term_index] = unique_index
            query_term_indices.append(mapped)

        groups.append(
            CutoffQueryPlan(
                photon_count=photon_count,
                query_indices=query_indices,
                root_numerators=np.asarray(numerator_rows, dtype=np.int32),
                root_denominators=np.asarray(denominator_rows, dtype=np.int32),
                term_unique_indices=tuple(query_term_indices),
                raw_root_terms=raw_root_terms,
            )
        )

    frozen_patterns = np.ascontiguousarray(nvecs, dtype=np.int64)
    return PNRQueryPlan(
        schema_version=PLAN_SCHEMA_VERSION,
        rail_sizes=tuple(int(value) for value in sizes),
        patterns=frozen_patterns,
        owner=owner,
        cutoff_groups=tuple(groups),
        zero_query_indices=zero_queries,
        fingerprint=_plan_fingerprint(sizes, frozen_patterns),
    )
