"""Unitary parameterization and gradient-based optimization."""
from __future__ import annotations
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import torch
from torch import nn


Tensor = torch.Tensor


@dataclass(frozen=True)
class OptimizationSettings:
    iterations: int = 1000
    learning_rate: float = 3e-2
    gradient_clip_norm: float = 5.0
    initial_parameter_scale: float = 0.1
    seed: int = 0
    use_one_cycle_lr: bool = True
    maximum_coefficient_l2_norm: float | None = None
    early_stopping_patience_steps: int | None = None
    early_stopping_min_delta: float = 0.0
    early_stopping_min_steps: int = 0

    def validate(self) -> None:
        if self.iterations < 1:
            raise ValueError("iterations must be positive")
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive")
        if self.gradient_clip_norm <= 0.0:
            raise ValueError("gradient_clip_norm must be positive")
        if self.initial_parameter_scale < 0.0:
            raise ValueError("initial_parameter_scale must be non-negative")
        if (
            self.maximum_coefficient_l2_norm is not None
            and self.maximum_coefficient_l2_norm <= 0.0
        ):
            raise ValueError("maximum_coefficient_l2_norm must be positive when set")
        if (
            self.early_stopping_patience_steps is not None
            and self.early_stopping_patience_steps < 1
        ):
            raise ValueError("early_stopping_patience_steps must be positive when set")
        if self.early_stopping_min_delta < 0.0:
            raise ValueError("early_stopping_min_delta must be non-negative")
        if not 0 <= self.early_stopping_min_steps <= self.iterations:
            raise ValueError(
                "early_stopping_min_steps must lie between zero and iterations"
            )


@dataclass(frozen=True)
class TracePoint:
    iteration: int
    loss: float
    gradient_norm: float | None = None
    plateau_stale_steps: int | None = None
    early_stop_triggered: bool = False


@dataclass(frozen=True)
class DenseObjectiveOptimizationResult:
    """Result of minimizing a differentiable scalar state objective."""

    unitary: Tensor
    coefficients: Tensor
    objective_value: Tensor
    trace: tuple[TracePoint, ...]
    completed_iterations: int
    termination_reason: str


@dataclass(frozen=True)
class DenseObjectiveSnapshot:
    """Optimizer state at one evaluated step."""

    completed_iterations: int
    current_loss: float
    best_loss: float
    current_unitary: Tensor
    best_unitary: Tensor


def su_generators(
    mode_count: int,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.complex64,
) -> Tensor:
    """Return an orthonormal Hermitian basis for ``su(mode_count)``.

    The basis uses symmetric, antisymmetric, and diagonal generalized
    Gell-Mann generators normalized so ``Tr(T_a T_b) = delta_ab``.
    """

    modes = int(mode_count)
    if modes < 2:
        raise ValueError("mode_count must be at least two")
    if not dtype.is_complex:
        raise TypeError("su_generators requires a complex dtype")
    dev = torch.device(device) if device is not None else None
    values: list[Tensor] = []
    root_two = math.sqrt(2.0)
    for row in range(modes):
        for column in range(row + 1, modes):
            symmetric = torch.zeros((modes, modes), dtype=dtype, device=dev)
            symmetric[row, column] = 1.0 / root_two
            symmetric[column, row] = 1.0 / root_two
            values.append(symmetric)

            antisymmetric = torch.zeros((modes, modes), dtype=dtype, device=dev)
            antisymmetric[row, column] = -1j / root_two
            antisymmetric[column, row] = 1j / root_two
            values.append(antisymmetric)

    for level in range(1, modes):
        diagonal = torch.zeros((modes, modes), dtype=dtype, device=dev)
        scale = math.sqrt(level * (level + 1.0))
        indices = torch.arange(level, device=dev)
        diagonal[indices, indices] = 1.0 / scale
        diagonal[level, level] = -float(level) / scale
        values.append(diagonal)
    result = torch.stack(values)
    if result.shape != (modes * modes - 1, modes, modes):
        raise RuntimeError("Internal SU(m) generator construction error")
    return result


class LieUnitary(nn.Module):
    """Dense transfer matrix parameterized by a matrix exponential.

    With no anchor this is an ``SU(m)`` matrix.  Supplying a fixed unitary
    anchor parameterizes ``exp(i sum_a xi_a T_a) @ anchor``, allowing
    refinement to start from an existing circuit.
    """

    def __init__(
        self,
        mode_count: int,
        *,
        dtype: torch.dtype = torch.complex64,
        device: torch.device | str | None = None,
        initial_scale: float = 0.1,
        seed: int = 0,
        anchor_unitary: Tensor | None = None,
    ) -> None:
        super().__init__()
        modes = int(mode_count)
        if not dtype.is_complex:
            raise TypeError("LieUnitary requires a complex dtype")
        generator = torch.Generator(
            device=torch.device(device) if device is not None else torch.device("cpu")
        )
        generator.manual_seed(int(seed))
        real_dtype = torch.float64 if dtype == torch.complex128 else torch.float32
        coefficients = torch.randn(
            modes * modes - 1,
            dtype=real_dtype,
            device=device,
            generator=generator,
        ) * float(initial_scale)
        self.coefficients = nn.Parameter(coefficients)
        self.register_buffer(
            "generators",
            su_generators(modes, device=device, dtype=dtype),
            persistent=True,
        )
        anchor = None
        if anchor_unitary is not None:
            anchor = torch.as_tensor(anchor_unitary, dtype=dtype, device=device)
            if anchor.shape != (modes, modes):
                raise ValueError("anchor_unitary must match mode_count")
            identity = torch.eye(modes, dtype=dtype, device=anchor.device)
            tolerance = 1e-10 if dtype == torch.complex128 else 1e-5
            if not bool(torch.allclose(anchor.mH @ anchor, identity, atol=tolerance, rtol=tolerance)):
                raise ValueError("anchor_unitary must be unitary")
            anchor = anchor.detach().clone()
        self.register_buffer("anchor_unitary", anchor, persistent=True)

    @property
    def mode_count(self) -> int:
        return int(self.generators.shape[-1])

    def forward(self) -> Tensor:
        hermitian = torch.einsum(
            "a,aij->ij", self.coefficients.to(self.generators.dtype), self.generators
        )
        update = torch.matrix_exp(1j * hermitian)
        if self.anchor_unitary is None:
            return update
        return update @ self.anchor_unitary


def _optimizer_and_scheduler(
    parameters: Sequence[nn.Parameter],
    *,
    iterations: int,
    learning_rate: float,
    use_one_cycle_lr: bool,
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler | None]:
    optimizer = torch.optim.Adam(parameters, lr=float(learning_rate))
    scheduler = None
    if use_one_cycle_lr and iterations > 1:
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=float(learning_rate),
            total_steps=int(iterations),
            pct_start=0.2,
            anneal_strategy="cos",
        )
    return optimizer, scheduler


@dataclass
class _PlateauMonitor:
    """Track improvements above min_delta for early stopping."""

    patience_steps: int | None
    min_delta: float
    min_steps: int
    reference_loss: float = float("inf")
    stale_steps: int = 0

    @classmethod
    def from_settings(cls, settings: OptimizationSettings) -> "_PlateauMonitor":
        return cls(
            patience_steps=settings.early_stopping_patience_steps,
            min_delta=float(settings.early_stopping_min_delta),
            min_steps=int(settings.early_stopping_min_steps),
        )

    def update(self, loss: float, *, completed_steps: int) -> bool:
        if self.patience_steps is None:
            return False
        if loss < self.reference_loss - self.min_delta:
            self.reference_loss = float(loss)
            self.stale_steps = 0
        else:
            self.stale_steps += 1
        return (
            int(completed_steps) >= self.min_steps
            and self.stale_steps >= self.patience_steps
        )


def _project_lie_coefficients(
    parameterization: LieUnitary,
    maximum_norm: float | None,
) -> None:
    """Project a local Lie chart onto a closed coefficient-norm ball."""

    if maximum_norm is None:
        return
    with torch.no_grad():
        norm = torch.linalg.vector_norm(parameterization.coefficients)
        if float(norm) > float(maximum_norm):
            parameterization.coefficients.mul_(float(maximum_norm) / norm)


def optimize_dense_unitary_objective(
    objective: Callable[[Tensor], Tensor],
    *,
    mode_count: int,
    settings: OptimizationSettings = OptimizationSettings(),
    dtype: torch.dtype = torch.complex64,
    device: torch.device | str | None = None,
    anchor_unitary: Tensor | None = None,
    progress_callback: Callable[[TracePoint, float, float], None] | None = None,
    snapshot_callback: Callable[[DenseObjectiveSnapshot], None] | None = None,
) -> DenseObjectiveOptimizationResult:
    """Minimize a scalar objective over a parameterized unitary."""

    settings.validate()
    parameterization = LieUnitary(
        mode_count,
        dtype=dtype,
        device=device,
        initial_scale=settings.initial_parameter_scale,
        seed=settings.seed,
        anchor_unitary=anchor_unitary,
    )
    _project_lie_coefficients(
        parameterization, settings.maximum_coefficient_l2_norm
    )
    optimizer, scheduler = _optimizer_and_scheduler(
        list(parameterization.parameters()),
        iterations=settings.iterations,
        learning_rate=settings.learning_rate,
        use_one_cycle_lr=settings.use_one_cycle_lr,
    )
    trace: list[TracePoint] = []
    best_loss = float("inf")
    best_coefficients = parameterization.coefficients.detach().clone()
    best_unitary = parameterization().detach().clone()
    plateau = _PlateauMonitor.from_settings(settings)
    termination_reason = "maximum_iterations"
    for iteration in range(settings.iterations):
        iteration_started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        learning_rate = float(optimizer.param_groups[0]["lr"])
        current_unitary = parameterization()
        loss = objective(current_unitary)
        if loss.ndim != 0:
            raise ValueError("State objective must return one scalar")
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("State objective returned a non-finite value")
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            parameterization.parameters(), settings.gradient_clip_norm
        )
        numeric_loss = float(loss.detach())
        if numeric_loss < best_loss:
            best_loss = numeric_loss
            best_coefficients = parameterization.coefficients.detach().clone()
            best_unitary = current_unitary.detach().clone()
        optimizer.step()
        _project_lie_coefficients(
            parameterization, settings.maximum_coefficient_l2_norm
        )
        if scheduler is not None:
            scheduler.step()
        early_stop = plateau.update(
            numeric_loss, completed_steps=iteration + 1
        )
        point = TracePoint(
            iteration=iteration,
            loss=numeric_loss,
            gradient_norm=float(gradient_norm),
            plateau_stale_steps=(
                plateau.stale_steps
                if settings.early_stopping_patience_steps is not None
                else None
            ),
            early_stop_triggered=early_stop,
        )
        trace.append(point)
        if progress_callback is not None:
            progress_callback(
                point,
                learning_rate,
                time.perf_counter() - iteration_started,
            )
        if snapshot_callback is not None:
            snapshot_callback(
                DenseObjectiveSnapshot(
                    completed_iterations=iteration + 1,
                    current_loss=numeric_loss,
                    best_loss=best_loss,
                    current_unitary=current_unitary.detach(),
                    best_unitary=best_unitary.detach(),
                )
            )
        if early_stop:
            termination_reason = "plateau"
            break
    terminal_coefficients = parameterization.coefficients.detach().clone()
    terminal_unitary = parameterization().detach()
    terminal_value = objective(terminal_unitary).detach()
    if terminal_value.ndim != 0 or not bool(torch.isfinite(terminal_value)):
        raise FloatingPointError("Terminal state objective is not finite and scalar")
    if float(terminal_value) < best_loss:
        best_loss = float(terminal_value)
        best_coefficients = terminal_coefficients
    with torch.no_grad():
        parameterization.coefficients.copy_(best_coefficients)
    unitary = parameterization().detach()
    value = objective(unitary).detach()
    return DenseObjectiveOptimizationResult(
        unitary=unitary,
        coefficients=best_coefficients,
        objective_value=value,
        trace=tuple(trace),
        completed_iterations=len(trace),
        termination_reason=termination_reason,
    )
