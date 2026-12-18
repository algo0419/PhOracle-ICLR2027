"""Grouped-PNR adapters for tomography and circuit optimization."""
from __future__ import annotations
import hashlib
from collections.abc import Callable, Sequence
import numpy as np
import torch
from phoracle._physics.pnr_engine.kernel import PreparedPNRQueryPlan, evaluate_query_plan, prepare_query_plan
from phoracle._physics.pnr_engine.plan import PNRQueryPlan, compile_query_plan
from phoracle.physics.gaussian import unpad_rail_adjacency
from phoracle.physics.tomography import QSTEvaluation


Tensor = torch.Tensor


ExactAdjacencyBuilder = Callable[[Tensor], tuple[np.ndarray | Tensor, Sequence[int] | Tensor]]


class FactorizedExactNineRailAdjacencyBuilder:
    """Adapt split coordinates for exact PNR, detaching unless opted out."""

    def __init__(
        self,
        builder: Callable[[Tensor], tuple[Tensor, Tensor]],
        *,
        detach: bool = True,
        maximum_padding_residual: float = 1e-10,
    ) -> None:
        if float(maximum_padding_residual) < 0.0:
            raise ValueError("maximum_padding_residual must be non-negative")
        self.builder = builder
        self.detach = bool(detach)
        self.maximum_padding_residual = float(maximum_padding_residual)
        self.last_rail_modes: tuple[int, ...] | None = None

    def __call__(self, unitary: Tensor) -> tuple[Tensor, tuple[int, ...]]:
        if self.detach:
            with torch.no_grad():
                adjacency_reim, rail_modes_value = self.builder(unitary.detach())
        else:
            adjacency_reim, rail_modes_value = self.builder(unitary)
        adjacency_reim = torch.as_tensor(adjacency_reim)
        if adjacency_reim.ndim != 3 or adjacency_reim.shape[-1] != 2:
            raise ValueError("Factorized exact adjacency must use real-imag coordinates")
        adjacency = torch.view_as_complex(adjacency_reim.contiguous())
        rail_modes = tuple(
            int(value) for value in torch.as_tensor(rail_modes_value).detach().cpu().tolist()
        )
        if len(rail_modes) != 9 or min(rail_modes) < 1:
            raise ValueError("Factorized exact builder returned invalid rail modes")
        adjacency = unpad_rail_adjacency(
            adjacency,
            rail_modes,
            maximum_padding_residual=self.maximum_padding_residual,
        )
        self.last_rail_modes = rail_modes
        return adjacency.detach() if self.detach else adjacency, rail_modes


def _query_fingerprint(rail_modes: Sequence[int], patterns: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(np.asarray(tuple(rail_modes), dtype=np.int64).tobytes())
    digest.update(np.ascontiguousarray(patterns, dtype=np.int64).tobytes())
    return digest.hexdigest()


class ExactNineRailPNROracle:
    """Exact grouped-PNR evaluator with optional checkpointed autograd."""

    rail_count = 9
    unitary_mode_count = 5
    u5_rails = (0, 1, 2, 3, 8)
    idler_rails = (4, 5, 6, 7)
    supported_photon_totals = (2, 4, 6, 8, 10, 12)

    def __init__(
        self,
        adjacency_builder: ExactAdjacencyBuilder,
        *,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.complex128,
        batch_roots: int = 64,
        probability_floor: float = 1e-30,
        maximum_imaginary_residual: float = 1e-10,
        require_pair_balance: bool = True,
        track_gradients: bool = False,
        gradient_checkpointing: bool = False,
    ) -> None:
        if not dtype.is_complex:
            raise TypeError("Exact grouped PNR requires a complex dtype")
        if int(batch_roots) < 1 or float(probability_floor) <= 0.0:
            raise ValueError("Invalid exact-PNR execution settings")
        if float(maximum_imaginary_residual) < 0.0:
            raise ValueError("maximum_imaginary_residual must be non-negative")
        self.adjacency_builder = adjacency_builder
        self.device = torch.device(device)
        self.dtype = dtype
        self.batch_roots = int(batch_roots)
        self.probability_floor = float(probability_floor)
        self.maximum_imaginary_residual = float(maximum_imaginary_residual)
        self.require_pair_balance = bool(require_pair_balance)
        self.track_gradients = bool(track_gradients)
        self.gradient_checkpointing = bool(gradient_checkpointing)
        if self.gradient_checkpointing and not self.track_gradients:
            raise ValueError("gradient_checkpointing requires track_gradients=True")
        self._plans: dict[str, PNRQueryPlan] = {}
        self._prepared: dict[str, PreparedPNRQueryPlan] = {}
        self.last_raw_probabilities: Tensor | None = None
        self.last_elapsed_seconds: float | None = None
        self.last_rail_modes: tuple[int, ...] | None = None

    def _validate_query(self, patterns: Tensor) -> Tensor:
        query = torch.as_tensor(patterns)
        if query.ndim != 2 or query.shape[1] != self.rail_count:
            raise ValueError("Exact nine-rail patterns must have shape [query,9]")
        if query.is_floating_point() and not bool(torch.all(query == torch.round(query))):
            raise ValueError("PNR occupations must be integers")
        query = query.to(dtype=torch.int64)
        if bool(torch.any(query < 0)):
            raise ValueError("PNR occupations must be non-negative")
        total = query.sum(dim=-1)
        supported = torch.zeros_like(total, dtype=torch.bool)
        for value in self.supported_photon_totals:
            supported |= total == value
        if not bool(torch.all(supported)):
            raise ValueError("Exact QST path is restricted to the v2 photon totals")
        if self.require_pair_balance:
            signal = query[:, self.u5_rails].sum(dim=-1)
            idler = query[:, self.idler_rails].sum(dim=-1)
            if not bool(torch.all(signal == idler)):
                raise ValueError("Exact query violates four-source pair balance")
        return query

    def __call__(self, unitary: Tensor, patterns: Tensor) -> Tensor:
        candidate = torch.as_tensor(unitary)
        if candidate.shape != (self.unitary_mode_count, self.unitary_mode_count):
            raise ValueError("Exact nine-rail QST requires a 5x5 unitary")
        query = self._validate_query(patterns)
        adjacency, modes_value = self.adjacency_builder(
            candidate if self.track_gradients else candidate.detach()
        )
        if torch.is_tensor(modes_value):
            rail_modes = tuple(int(value) for value in modes_value.detach().cpu().tolist())
        else:
            rail_modes = tuple(int(value) for value in modes_value)
        if len(rail_modes) != self.rail_count or min(rail_modes) < 1:
            raise ValueError("Exact adjacency builder returned invalid rail modes")
        patterns_np = query.detach().cpu().numpy().astype(np.int64, copy=False)
        fingerprint = _query_fingerprint(rail_modes, patterns_np)
        plan = self._plans.get(fingerprint)
        prepared = self._prepared.get(fingerprint)
        if plan is None:
            plan = compile_query_plan(np.asarray(rail_modes, dtype=np.int64), patterns_np)
            prepared = prepare_query_plan(plan, device=self.device, dtype=self.dtype)
            self._plans[fingerprint] = plan
            self._prepared[fingerprint] = prepared
        if prepared is None:
            raise RuntimeError("Exact PNR plan cache is internally inconsistent")

        adjacency_value = (
            adjacency
            if self.track_gradients or not torch.is_tensor(adjacency)
            else adjacency.detach()
        )
        result = evaluate_query_plan(
            adjacency_value,
            plan,
            device=self.device,
            dtype=self.dtype,
            batch_roots=self.batch_roots,
            keep_on_device=True,
            prepared_plan=prepared,
            track_gradients=self.track_gradients,
            gradient_checkpointing=self.gradient_checkpointing,
        )
        raw = result.values
        if not bool(torch.all(torch.isfinite(raw))):
            raise FloatingPointError("Exact QST PNR returned non-finite values")
        maximum_imaginary = float(torch.max(raw.imag.abs()).detach().cpu())
        if maximum_imaginary > self.maximum_imaginary_residual:
            raise FloatingPointError(
                f"Exact QST PNR imaginary residual is {maximum_imaginary:.3e}"
            )
        real = raw.real
        if float(real.min().detach().cpu()) < -1e-12 or float(real.max().detach().cpu()) > 1.0 + 1e-12:
            raise FloatingPointError("Exact QST probability lies outside [0,1]")
        probability = real.clamp(min=0.0, max=1.0)
        self.last_raw_probabilities = raw.detach().cpu()
        self.last_elapsed_seconds = float(result.elapsed_seconds)
        self.last_rail_modes = rail_modes
        return torch.log10(probability.clamp_min(self.probability_floor)).to(
            device=candidate.device
        )


def qst_physicality_gate(
    evaluation: QSTEvaluation,
    *,
    maximum_relative_residual: float,
    minimum_eigenvalue: float,
    maximum_relative_herald_spread: float,
) -> dict[str, object]:
    """Check reconstruction residual, minimum eigenvalue, and herald spread."""

    checks = {
        "tomography_relative_residual": {
            "value": float(evaluation.tomography_relative_residual.detach()),
            "maximum": float(maximum_relative_residual),
        },
        "minimum_eigenvalue": {
            "value": float(evaluation.minimum_eigenvalue.detach()),
            "minimum": float(minimum_eigenvalue),
        },
        "relative_herald_spread": {
            "value": float(evaluation.relative_herald_spread.detach()),
            "maximum": float(maximum_relative_herald_spread),
        },
    }
    passed = (
        checks["tomography_relative_residual"]["value"]
        <= checks["tomography_relative_residual"]["maximum"]
        and checks["minimum_eigenvalue"]["value"]
        >= checks["minimum_eigenvalue"]["minimum"]
        and checks["relative_herald_spread"]["value"]
        <= checks["relative_herald_spread"]["maximum"]
    )
    return {"passed": bool(passed), "checks": checks}
