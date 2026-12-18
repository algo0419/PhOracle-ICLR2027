"""Exact Torch/CUDA execution of a compiled PNR query plan."""

from __future__ import annotations

import time
from contextlib import nullcontext
from dataclasses import dataclass
from types import ModuleType

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from .plan import PNRQueryPlan


@dataclass(frozen=True)
class EvaluationResult:
    values: torch.Tensor
    elapsed_seconds: float
    device: str
    dtype: str
    batch_roots: int
    raw_root_terms: int
    unique_root_terms: int

    @property
    def real_numpy(self) -> np.ndarray:
        return self.values.real.detach().cpu().numpy()

    @property
    def imag_numpy(self) -> np.ndarray:
        return self.values.imag.detach().cpu().numpy()


@dataclass(frozen=True)
class PreparedCutoffGroup:
    photon_count: int
    query_indices: tuple[int, ...]
    rail_roots: torch.Tensor
    factorials: torch.Tensor
    term_unique_indices: tuple[torch.Tensor, ...]
    unique_root_terms: int


@dataclass(frozen=True)
class PreparedPNRQueryPlan:
    """Device-resident static tensors reused across many adjacencies."""

    fingerprint: str
    device: str
    dtype: str
    owner: torch.Tensor
    patterns: torch.Tensor
    zero_query_indices: torch.Tensor
    cutoff_groups: tuple[PreparedCutoffGroup, ...]


def _core_detector() -> ModuleType:
    try:
        from phoracle._physics.core import detector
    except ImportError as exc:
        raise ImportError(
            "REFERENCE core is not importable. Add the repository's core directory "
            "to PYTHONPATH or use the bundled CLI scripts."
        ) from exc
    required = (
        "_as_complex",
        "_as_int64",
        "_calc_prefactor_torch",
        "_get_f_batch_torch",
        "_precompute_invfactorials_torch",
        "_resolve_dtypes",
        "_swap_rows_half_torch",
    )
    missing = [name for name in required if not hasattr(detector, name)]
    if missing:
        raise RuntimeError(f"Installed REFERENCE core lacks required helpers: {missing}")
    return detector


def _resolve_device(device: str | torch.device | None) -> torch.device:
    if device in (None, "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False.")
    return resolved


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def prepare_query_plan(
    plan: PNRQueryPlan,
    *,
    device: str | torch.device | None = "auto",
    dtype: torch.dtype | str = torch.complex128,
) -> PreparedPNRQueryPlan:
    """Move all adjacency-independent plan tensors to the target once."""

    detector = _core_detector()
    dev = _resolve_device(device)
    complex_dtype, real_dtype = detector._resolve_dtypes(dtype)
    owner = torch.as_tensor(plan.owner, dtype=torch.int64, device=dev)
    patterns = torch.as_tensor(plan.patterns, dtype=torch.int64, device=dev)
    zero = torch.as_tensor(
        plan.zero_query_indices, dtype=torch.int64, device=dev
    )
    groups = []
    for group in plan.cutoff_groups:
        numerators = torch.as_tensor(
            group.root_numerators, dtype=real_dtype, device=dev
        )
        denominators = torch.as_tensor(
            group.root_denominators, dtype=real_dtype, device=dev
        )
        angles = 2.0 * torch.pi * numerators / denominators
        groups.append(
            PreparedCutoffGroup(
                photon_count=group.photon_count,
                query_indices=tuple(int(value) for value in group.query_indices),
                rail_roots=torch.exp(1j * angles).to(complex_dtype),
                factorials=detector._precompute_invfactorials_torch(
                    group.photon_count + 1, real_dtype, device=dev
                ),
                term_unique_indices=tuple(
                    torch.as_tensor(value, dtype=torch.int64, device=dev)
                    for value in group.term_unique_indices
                ),
                unique_root_terms=group.unique_root_terms,
            )
        )
    return PreparedPNRQueryPlan(
        fingerprint=plan.fingerprint,
        device=str(dev),
        dtype=str(complex_dtype),
        owner=owner,
        patterns=patterns,
        zero_query_indices=zero,
        cutoff_groups=tuple(groups),
    )


def evaluate_query_plan(
    adjacency: np.ndarray | torch.Tensor,
    plan: PNRQueryPlan,
    *,
    device: str | torch.device | None = "auto",
    dtype: torch.dtype | str = torch.complex128,
    batch_roots: int = 256,
    gamma: np.ndarray | torch.Tensor | None = None,
    keep_on_device: bool = True,
    prepared_plan: PreparedPNRQueryPlan | None = None,
    track_gradients: bool = False,
    gradient_checkpointing: bool = False,
) -> EvaluationResult:
    """Evaluate all planned probabilities with exact root reuse.

    The implementation calls the core polynomial kernel. For the
    zero-displacement case it passes ``gamma=None`` to that internal kernel,
    avoiding the mathematically zero gamma-vector matrix products performed by
    the public core wrapper.
    """

    if batch_roots <= 0:
        raise ValueError("batch_roots must be positive")
    if gradient_checkpointing and not track_gradients:
        raise ValueError("gradient_checkpointing requires track_gradients=True")
    detector = _core_detector()
    dev = _resolve_device(device)
    complex_dtype, _ = detector._resolve_dtypes(dtype)
    prepared = prepared_plan or prepare_query_plan(
        plan, device=dev, dtype=complex_dtype
    )
    if prepared.fingerprint != plan.fingerprint:
        raise ValueError("Prepared plan fingerprint does not match the query plan")
    if prepared.device != str(dev) or prepared.dtype != str(complex_dtype):
        raise ValueError("Prepared plan device/dtype does not match execution")

    internal_modes = int(sum(plan.rail_sizes))
    expected_shape = (2 * internal_modes, 2 * internal_modes)

    context = nullcontext() if track_gradients else torch.inference_mode()
    with context:
        adjacency_t = detector._as_complex(adjacency, complex_dtype, device=dev)
        if tuple(adjacency_t.shape) != expected_shape:
            raise ValueError(
                f"Adjacency shape mismatch: expected {expected_shape}, "
                f"got {tuple(adjacency_t.shape)}"
            )
        if gamma is None:
            gamma_t = torch.zeros(adjacency_t.shape[0], dtype=complex_dtype, device=dev)
            gamma_for_polynomial = None
        else:
            gamma_t = detector._as_complex(gamma, complex_dtype, device=dev).flatten()
            if gamma_t.shape[0] != adjacency_t.shape[0]:
                raise ValueError("gamma length must match adjacency side length")
            gamma_for_polynomial = gamma_t

        _synchronize(dev)
        started = time.perf_counter()
        adjacency_symmetric = 0.5 * (adjacency_t + adjacency_t.T)
        adjacency_swapped = detector._swap_rows_half_torch(adjacency_symmetric)
        prefactor = detector._calc_prefactor_torch(
            adjacency_symmetric, gamma_t, complex_dtype
        )
        if track_gradients:
            output_values: list[torch.Tensor | None] = [None] * plan.query_count
            for query_index in prepared.zero_query_indices.detach().cpu().tolist():
                output_values[int(query_index)] = prefactor
        else:
            output = torch.empty(plan.query_count, dtype=complex_dtype, device=dev)
            if len(prepared.zero_query_indices):
                output.index_fill_(0, prepared.zero_query_indices, prefactor)

        for group in prepared.cutoff_groups:
            rail_roots = group.rail_roots
            differentiable_chunks: list[torch.Tensor] = []
            if not track_gradients:
                unique_f = torch.empty(
                    group.unique_root_terms, dtype=complex_dtype, device=dev
                )
            for start in range(0, group.unique_root_terms, int(batch_roots)):
                stop = min(start + int(batch_roots), group.unique_root_terms)
                roots_chunk = rail_roots[start:stop]
                half_diagonal = roots_chunk.index_select(1, prepared.owner)
                full_diagonal = torch.cat((half_diagonal, half_diagonal), dim=1)
                def evaluate_chunk(
                    adjacency_value: torch.Tensor,
                    diagonal_value: torch.Tensor,
                    photon_count: int = group.photon_count,
                    factorials: torch.Tensor = group.factorials,
                    gamma_value: torch.Tensor | None = gamma_for_polynomial,
                ) -> torch.Tensor:
                    return detector._get_f_batch_torch(
                        adjacency_value,
                        diagonal_value,
                        photon_count,
                        factorials,
                        complex_dtype,
                        gamma_value,
                    )

                if track_gradients:
                    if gradient_checkpointing:
                        chunk = checkpoint(
                            evaluate_chunk,
                            adjacency_swapped,
                            full_diagonal,
                            use_reentrant=False,
                        )
                    else:
                        chunk = evaluate_chunk(adjacency_swapped, full_diagonal)
                    differentiable_chunks.append(chunk)
                else:
                    unique_f[start:stop] = evaluate_chunk(
                        adjacency_swapped, full_diagonal
                    )

            if track_gradients:
                unique_f = torch.cat(differentiable_chunks, dim=0)

            for local_index, query_index in enumerate(group.query_indices):
                term_indices = group.term_unique_indices[local_index]
                query_roots = rail_roots.index_select(0, term_indices)
                nvec = prepared.patterns[int(query_index)]
                phases = torch.prod(query_roots ** (-nvec.unsqueeze(0)), dim=1)
                coefficient = torch.sum(
                    unique_f.index_select(0, term_indices) * phases
                ) / float(len(group.term_unique_indices[local_index]))
                value = prefactor * coefficient
                if track_gradients:
                    output_values[int(query_index)] = value
                else:
                    output[int(query_index)] = value

        if track_gradients:
            if any(value is None for value in output_values):
                raise RuntimeError("Differentiable PNR output bank is incomplete")
            output = torch.stack(
                [value for value in output_values if value is not None], dim=0
            )

        _synchronize(dev)
        elapsed = time.perf_counter() - started
        if not keep_on_device:
            output = output.cpu()

    return EvaluationResult(
        values=output,
        elapsed_seconds=elapsed,
        device=str(dev),
        dtype=str(complex_dtype),
        batch_roots=int(batch_roots),
        raw_root_terms=plan.raw_root_terms,
        unique_root_terms=plan.unique_root_terms,
    )
