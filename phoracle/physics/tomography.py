"""Exchange-aware two-photon tomography and Bell-state objectives."""
from __future__ import annotations
import math
from itertools import product
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


Tensor = torch.Tensor


class DifferentiableLogProbabilityOracle(Protocol):
    """Return one differentiable ``log10(P)`` value per nine-rail pattern."""

    def __call__(self, unitary: Tensor, patterns: Tensor) -> Tensor: ...


def weak_compositions(total: int, length: int) -> tuple[tuple[int, ...], ...]:
    """Enumerate fixed-total occupations in deterministic lexicographic order."""

    photons = int(total)
    modes = int(length)
    if photons < 0 or modes < 1:
        raise ValueError("total must be non-negative and length must be positive")
    if modes == 1:
        return ((photons,),)
    rows: list[tuple[int, ...]] = []
    for first in range(photons + 1):
        for remainder in weak_compositions(photons - first, modes - 1):
            rows.append((first, *remainder))
    return tuple(rows)


def _haar_su(
    mode_count: int,
    *,
    generator: torch.Generator,
    dtype: torch.dtype,
) -> Tensor:
    real_dtype = torch.float64 if dtype == torch.complex128 else torch.float32
    real = torch.randn((mode_count, mode_count), dtype=real_dtype, generator=generator)
    imaginary = torch.randn(
        (mode_count, mode_count), dtype=real_dtype, generator=generator
    )
    q, r = torch.linalg.qr((real + 1j * imaginary).to(dtype))
    diagonal = torch.diagonal(r)
    phase = torch.where(
        diagonal.abs() > 0.0,
        diagonal / diagonal.abs(),
        torch.ones_like(diagonal),
    )
    q = q * phase.conj().unsqueeze(0)
    determinant_phase = torch.angle(torch.linalg.det(q)) / float(mode_count)
    return q * torch.exp(-1j * determinant_phase)


@dataclass(frozen=True)
class IdealQSTFrame:
    """Informationally complete projective-measurement frame."""

    photon_count: int
    mode_count: int
    density_dimension: int
    identifiable_parameter_count: int
    occupations: Tensor
    analyzers: Tensor
    measurement_matrix: Tensor
    reconstruction_matrix: Tensor
    numerical_rank: int
    condition_number: float

    @property
    def dimension(self) -> int:
        return int(self.occupations.shape[0])

    @property
    def setting_count(self) -> int:
        return int(self.analyzers.shape[0])


def build_exchange_aware_qst_frame(
    analyzers: Tensor,
    *,
    photon_count: int,
    rank_tolerance: float = 1e-10,
) -> IdealQSTFrame:
    """Build fixed-N QST on the labeled-particle spatial space.

    Tracing unresolved spectral modes leaves a spatial density operator on
    ``(C^m)^tensor N`` that commutes with every particle permutation.
    Frequency-insensitive PNR resolves one unordered occupation and therefore
    sums every labeled output projector with that occupation.  Haar analyzers
    identify the permutation-invariant operator algebra; its dimension is
    ``binomial(m^2 + N - 1, N)``.  The Moore-Penrose inverse leaves all
    unidentifiable cross-irrep coherences at zero.

    The labeled Hilbert-space dimension is ``m**N``.
    """

    values = torch.as_tensor(analyzers)
    if not values.is_complex() or values.ndim != 3 or values.shape[1] != values.shape[2]:
        raise ValueError("analyzers must have shape [setting, mode, mode] and be complex")
    if len(values) < 1 or rank_tolerance <= 0.0:
        raise ValueError("Invalid exchange-aware QST frame settings")
    modes = int(values.shape[1])
    photons = int(photon_count)
    if photons < 1:
        raise ValueError("photon_count must be positive")
    identity = torch.eye(modes, dtype=values.dtype, device=values.device)
    errors = torch.linalg.vector_norm(values.mH @ values - identity, dim=(-2, -1))
    if not bool(torch.all(errors < 1e-8)):
        raise ValueError("Every ideal QST analyzer must be unitary")

    occupations = torch.tensor(
        weak_compositions(photons, modes),
        dtype=torch.int64,
        device=values.device,
    )
    labeled_dimension = modes**photons
    labeled_outputs: dict[tuple[int, ...], list[int]] = {
        tuple(int(value) for value in occupation): []
        for occupation in occupations.detach().cpu().tolist()
    }
    for output_index, sequence in enumerate(product(range(modes), repeat=photons)):
        counts = tuple(sequence.count(mode) for mode in range(modes))
        labeled_outputs[counts].append(output_index)

    rows = []
    for analyzer in values:
        transition = analyzer
        for _ in range(photons - 1):
            transition = torch.kron(transition, analyzer)
        setting_rows = []
        for occupation in occupations:
            measurement_row = torch.zeros(
                labeled_dimension**2, dtype=values.dtype, device=values.device
            )
            key = tuple(int(value) for value in occupation.detach().cpu().tolist())
            for output_index in labeled_outputs[key]:
                amplitude = transition[output_index]
                measurement_row = measurement_row + torch.einsum(
                    "x,z->xz", amplitude, amplitude.conj()
                ).reshape(-1)
            setting_rows.append(measurement_row)
        rows.append(torch.stack(setting_rows))
    measurement = torch.cat(rows, dim=0)
    singular = torch.linalg.svdvals(measurement)
    threshold = float(rank_tolerance) * float(singular[0])
    rank = int(torch.count_nonzero(singular > threshold).item())
    required = math.comb(modes * modes + photons - 1, photons)
    if rank != required:
        raise ValueError(
            "Exchange-aware QST frame is not informationally complete: "
            f"rank {rank}/{required}"
        )
    reconstruction = torch.linalg.pinv(measurement, rtol=float(rank_tolerance))
    condition = float((singular[0] / singular[rank - 1]).real)
    return IdealQSTFrame(
        photon_count=photons,
        mode_count=modes,
        density_dimension=labeled_dimension,
        identifiable_parameter_count=required,
        occupations=occupations,
        analyzers=values,
        measurement_matrix=measurement,
        reconstruction_matrix=reconstruction,
        numerical_rank=rank,
        condition_number=condition,
    )


def random_exchange_aware_qst_frame(
    *,
    mode_count: int,
    photon_count: int,
    setting_count: int,
    seed: int,
    dtype: torch.dtype = torch.complex128,
    rank_tolerance: float = 1e-10,
) -> IdealQSTFrame:
    """Create a deterministic permutation-complete fixed-N QST frame."""

    modes = int(mode_count)
    photons = int(photon_count)
    settings = int(setting_count)
    if modes < 2 or photons < 1 or settings < 1 or not dtype.is_complex:
        raise ValueError("Invalid exchange-aware QST frame configuration")
    outcomes = math.comb(photons + modes - 1, photons)
    required = math.comb(modes * modes + photons - 1, photons)
    if 1 + settings * (outcomes - 1) < required:
        raise ValueError("Too few analyzer settings for exchange-aware QST")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    analyzers = [torch.eye(modes, dtype=dtype)]
    analyzers.extend(
        _haar_su(modes, generator=generator, dtype=dtype)
        for _ in range(settings - 1)
    )
    return build_exchange_aware_qst_frame(
        torch.stack(analyzers),
        photon_count=photons,
        rank_tolerance=rank_tolerance,
    )


def random_exchange_aware_two_photon_qst_frame(
    *,
    mode_count: int,
    setting_count: int,
    seed: int,
    dtype: torch.dtype = torch.complex128,
    rank_tolerance: float = 1e-10,
) -> IdealQSTFrame:
    """Create a deterministic exchange-sector-complete two-photon frame."""

    return random_exchange_aware_qst_frame(
        mode_count=mode_count,
        photon_count=2,
        setting_count=setting_count,
        seed=seed,
        dtype=dtype,
        rank_tolerance=rank_tolerance,
    )


def embed_postselected_qst_patterns(
    signal_patterns: Tensor,
    idler_pattern: Tensor | Sequence[int],
    *,
    signal_rails: Sequence[int],
    idler_rails: Sequence[int] = (4, 5, 6, 7),
    fixed_signal_occupations: dict[int, int] | None = None,
    rail_count: int = 9,
) -> Tensor:
    """Embed QST outcomes plus fixed signal-side postselections.

    ``signal_patterns`` are the outcomes varied by tomography.  Entries in
    ``fixed_signal_occupations`` are detector-rail occupations that remain
    fixed for every setting, such as Hartnett's two-photon output ancilla.
    """

    signal = torch.as_tensor(signal_patterns, dtype=torch.int64)
    herald = torch.as_tensor(idler_pattern, dtype=torch.int64, device=signal.device)
    signal_indices = tuple(int(value) for value in signal_rails)
    idler_indices = tuple(int(value) for value in idler_rails)
    fixed = {
        int(rail): int(occupation)
        for rail, occupation in (fixed_signal_occupations or {}).items()
    }
    if signal.ndim != 2 or signal.shape[1] != len(signal_indices):
        raise ValueError("signal_patterns width must match signal_rails")
    if herald.shape != (len(idler_indices),):
        raise ValueError("idler_pattern width must match idler_rails")
    all_indices = (*signal_indices, *idler_indices, *fixed.keys())
    if all_indices and (
        min(all_indices) < 0
        or max(all_indices) >= int(rail_count)
    ):
        raise ValueError("A QST rail index is outside rail_count")
    occupied_sets = (set(signal_indices), set(idler_indices), set(fixed))
    if any(
        occupied_sets[left] & occupied_sets[right]
        for left in range(len(occupied_sets))
        for right in range(left + 1, len(occupied_sets))
    ):
        raise ValueError("QST, fixed-signal, and idler rails must be disjoint")
    if torch.any(signal < 0) or torch.any(herald < 0) or any(
        value < 0 for value in fixed.values()
    ):
        raise ValueError("PNR occupations must be non-negative")
    fixed_total = sum(fixed.values())
    if not bool(torch.all(signal.sum(dim=-1) + fixed_total == herald.sum())):
        raise ValueError("Signal outcomes and herald must obey pair balance")
    result = torch.zeros((len(signal), int(rail_count)), dtype=torch.int64, device=signal.device)
    result[:, list(signal_indices)] = signal
    result[:, list(idler_indices)] = herald.unsqueeze(0)
    for rail, occupation in fixed.items():
        result[:, rail] = occupation
    return result


@dataclass(frozen=True)
class QSTEvaluation:
    """Differentiable conditional-state reconstruction and diagnostics."""

    log10_joint_probabilities: Tensor
    joint_probabilities: Tensor
    setting_herald_probabilities: Tensor
    herald_probability: Tensor
    density_matrix: Tensor
    unclipped_target_fidelities: Tensor
    target_fidelities: Tensor
    best_fidelity: Tensor
    bures_angle: Tensor
    tomography_relative_residual: Tensor
    minimum_eigenvalue: Tensor
    relative_herald_spread: Tensor


class IdealQSTBuresObjective(nn.Module):
    """Reconstruct a conditional state from a frozen probability oracle."""

    def __init__(
        self,
        oracle: DifferentiableLogProbabilityOracle,
        frame: IdealQSTFrame,
        *,
        idler_pattern: Tensor | Sequence[int],
        target_states: Tensor,
        signal_rails: Sequence[int] = (0, 1, 2, 3, 8),
        idler_rails: Sequence[int] = (4, 5, 6, 7),
        fixed_signal_occupations: dict[int, int] | None = None,
        candidate_mode_count: int | None = None,
        analyzer_candidate_modes: Sequence[int] | None = None,
        rail_count: int = 9,
        probability_floor: float = 1e-30,
        bures_epsilon: float = 1e-7,
        gradient_checkpointing: bool = True,
        analyzer_batching: bool = False,
    ) -> None:
        super().__init__()
        if probability_floor <= 0.0 or not 0.0 < bures_epsilon < 0.5:
            raise ValueError("Invalid numerical guard for ideal QST")
        targets = torch.as_tensor(target_states, dtype=frame.analyzers.dtype)
        if targets.ndim == 1:
            targets = targets.unsqueeze(0)
        if targets.ndim != 2 or targets.shape[1] != frame.density_dimension:
            raise ValueError("target_states must have shape [target, density dimension]")
        norms = torch.linalg.vector_norm(targets, dim=-1)
        if not bool(torch.all(norms > 0.0)):
            raise ValueError("Target state vectors must be nonzero")
        targets = targets / norms[:, None]
        herald = torch.as_tensor(idler_pattern, dtype=torch.int64)
        fixed = {
            int(rail): int(occupation)
            for rail, occupation in (fixed_signal_occupations or {}).items()
        }
        if any(value < 0 for value in fixed.values()):
            raise ValueError("Fixed signal occupations must be non-negative")
        if int(herald.sum()) != frame.photon_count + sum(fixed.values()):
            raise ValueError(
                "Herald photon total must match QST plus fixed signal photons"
            )

        self.oracle = oracle
        self.signal_rails = tuple(int(value) for value in signal_rails)
        self.idler_rails = tuple(int(value) for value in idler_rails)
        self.rail_count = int(rail_count)
        self.mode_count = int(frame.mode_count)
        self.candidate_mode_count = int(
            self.mode_count if candidate_mode_count is None else candidate_mode_count
        )
        analyzer_modes = tuple(
            range(self.mode_count)
            if analyzer_candidate_modes is None
            else (int(value) for value in analyzer_candidate_modes)
        )
        self.density_dimension = int(frame.density_dimension)
        if len(self.signal_rails) != self.mode_count:
            raise ValueError("signal_rails must match the QST mode count")
        if len(analyzer_modes) != self.mode_count or len(set(analyzer_modes)) != len(
            analyzer_modes
        ):
            raise ValueError("analyzer_candidate_modes must map every QST mode once")
        if min(analyzer_modes) < 0 or max(analyzer_modes) >= self.candidate_mode_count:
            raise ValueError("An analyzer mode lies outside the candidate unitary")
        self.analyzer_candidate_modes = analyzer_modes
        self.fixed_signal_occupations = fixed
        self.probability_floor = float(probability_floor)
        self.bures_epsilon = float(bures_epsilon)
        self.gradient_checkpointing = bool(gradient_checkpointing)
        self.analyzer_batching = bool(analyzer_batching)
        self.register_buffer("occupations", frame.occupations.clone(), persistent=True)
        self.register_buffer("analyzers", frame.analyzers.clone(), persistent=True)
        self.register_buffer(
            "measurement_matrix", frame.measurement_matrix.clone(), persistent=True
        )
        self.register_buffer(
            "reconstruction_matrix", frame.reconstruction_matrix.clone(), persistent=True
        )
        self.register_buffer("idler_pattern", herald.clone(), persistent=True)
        self.register_buffer("target_states", targets.clone(), persistent=True)

    @property
    def dimension(self) -> int:
        return int(self.occupations.shape[0])

    def _joint_log_probabilities(self, unitary: Tensor) -> Tensor:
        if unitary.shape != (self.candidate_mode_count, self.candidate_mode_count):
            raise ValueError("Candidate unitary does not match the QST signal modes")
        patterns = embed_postselected_qst_patterns(
            self.occupations.to(device=unitary.device),
            self.idler_pattern.to(device=unitary.device),
            signal_rails=self.signal_rails,
            idler_rails=self.idler_rails,
            fixed_signal_occupations=self.fixed_signal_occupations,
            rail_count=self.rail_count,
        )
        lifted_analyzers = []
        for analyzer in self.analyzers.to(device=unitary.device, dtype=unitary.dtype):
            if self.candidate_mode_count == self.mode_count and self.analyzer_candidate_modes == tuple(
                range(self.mode_count)
            ):
                lifted_analyzer = analyzer
            else:
                lifted_analyzer = torch.eye(
                    self.candidate_mode_count,
                    dtype=unitary.dtype,
                    device=unitary.device,
                )
                selection = torch.tensor(
                    self.analyzer_candidate_modes,
                    dtype=torch.int64,
                    device=unitary.device,
                )
                lifted_analyzer = lifted_analyzer.index_put(
                    (selection[:, None], selection[None, :]), analyzer
                )
            lifted_analyzers.append(lifted_analyzer)

        if self.analyzer_batching:
            analyzer_batch = torch.stack(lifted_analyzers)
            candidate_batch = analyzer_batch @ unitary.unsqueeze(0)
            pattern_batch = patterns.unsqueeze(0).expand(
                analyzer_batch.shape[0], -1, -1
            )
            if self.gradient_checkpointing and unitary.requires_grad:
                prediction = checkpoint(
                    lambda candidates: self.oracle(candidates, pattern_batch),
                    candidate_batch,
                    use_reentrant=False,
                )
            else:
                prediction = self.oracle(candidate_batch, pattern_batch)
            expected = (len(lifted_analyzers), self.dimension)
            if prediction.shape != expected:
                raise ValueError(
                    "Batched probability oracle returned the wrong QST shape"
                )
            if not bool(torch.all(torch.isfinite(prediction))):
                raise FloatingPointError("Probability oracle returned non-finite values")
            return prediction

        rows = []
        for lifted_analyzer in lifted_analyzers:
            if self.gradient_checkpointing and unitary.requires_grad:
                prediction = checkpoint(
                    lambda candidate, fixed=lifted_analyzer: self.oracle(
                        fixed @ candidate, patterns
                    ),
                    unitary,
                    use_reentrant=False,
                )
            else:
                prediction = self.oracle(lifted_analyzer @ unitary, patterns)
            if prediction.shape != (self.dimension,):
                raise ValueError("Probability oracle returned the wrong QST outcome count")
            if not bool(torch.all(torch.isfinite(prediction))):
                raise FloatingPointError("Probability oracle returned non-finite values")
            rows.append(prediction)
        return torch.stack(rows)

    def evaluate(self, unitary: Tensor) -> QSTEvaluation:
        log10_joint = self._joint_log_probabilities(unitary)
        joint = torch.exp(log10_joint * math.log(10.0))
        setting_mass = joint.sum(dim=-1)
        safe_mass = setting_mass.clamp_min(self.probability_floor)
        conditional = joint / safe_mass[:, None]
        conditional_flat = conditional.reshape(-1)

        reconstruction = self.reconstruction_matrix.to(
            device=unitary.device, dtype=unitary.dtype
        )
        density = (reconstruction @ conditional_flat.to(unitary.dtype)).reshape(
            self.density_dimension, self.density_dimension
        )
        density = 0.5 * (density + density.mH)
        trace = torch.trace(density).real.clamp_min(self.probability_floor)
        density = density / trace

        targets = self.target_states.to(device=unitary.device, dtype=unitary.dtype)
        fidelities = torch.einsum(
            "ti,ij,tj->t", targets.conj(), density, targets
        ).real
        clipped_fidelities = torch.clamp(fidelities, min=0.0, max=1.0)
        best = torch.max(clipped_fidelities)
        angle_argument = torch.sqrt(
            torch.clamp(
                best,
                min=self.bures_epsilon,
                max=1.0 - self.bures_epsilon,
            )
        )
        bures = torch.acos(angle_argument)

        measurement = self.measurement_matrix.to(
            device=unitary.device, dtype=unitary.dtype
        )
        fitted = measurement @ density.reshape(-1)
        residual = torch.linalg.vector_norm(fitted.real - conditional_flat)
        residual = residual / torch.linalg.vector_norm(conditional_flat).clamp_min(
            self.probability_floor
        )
        eigenvalues = torch.linalg.eigvalsh(density)
        herald = setting_mass.mean()
        spread = torch.std(setting_mass, correction=0) / herald.clamp_min(
            self.probability_floor
        )
        return QSTEvaluation(
            log10_joint_probabilities=log10_joint,
            joint_probabilities=joint,
            setting_herald_probabilities=setting_mass,
            herald_probability=herald,
            density_matrix=density,
            unclipped_target_fidelities=fidelities,
            target_fidelities=clipped_fidelities,
            best_fidelity=best,
            bures_angle=bures,
            tomography_relative_residual=residual,
            minimum_eigenvalue=eigenvalues[0].real,
            relative_herald_spread=spread,
        )

    def forward(self, unitary: Tensor) -> Tensor:
        """Return the differentiable Bures angle to minimize."""

        return self.evaluate(unitary).bures_angle


def hartnett_spdc_bridge_qst_frame(
    *,
    setting_count: int = 32,
    seed: int = 2026081417,
    dtype: torch.dtype = torch.complex128,
) -> IdealQSTFrame:
    """Four-logical-rail QST frame for the double-herald SPDC bridge."""

    if int(setting_count) < 20:
        raise ValueError("The four-mode exchange-aware frame needs at least 20 settings")
    return random_exchange_aware_two_photon_qst_frame(
        mode_count=4,
        setting_count=int(setting_count),
        seed=int(seed),
        dtype=dtype,
    )


def hartnett_spdc_bridge_target(frame: IdealQSTFrame) -> Tensor:
    """Return ``(|1010>-|0101>)/sqrt(2)`` on four logical rails."""

    if frame.mode_count != 4 or frame.photon_count != 2:
        raise ValueError("The SPDC bridge target requires four modes and two photons")
    if frame.density_dimension != frame.mode_count**2:
        raise ValueError("The SPDC bridge requires the exchange-aware representation")
    target = torch.zeros(frame.density_dimension, dtype=frame.analyzers.dtype)
    for first, second, sign in ((0, 2, 1.0), (1, 3, -1.0)):
        coefficient = sign / 2.0
        target[first * frame.mode_count + second] = coefficient
        target[second * frame.mode_count + first] = coefficient
    return target


def hartnett_spdc_bridge_qst_objective(
    oracle: DifferentiableLogProbabilityOracle,
    *,
    setting_count: int = 32,
    seed: int = 2026081417,
    dtype: torch.dtype = torch.complex128,
    probability_floor: float = 1e-30,
    bures_epsilon: float = 1e-7,
    gradient_checkpointing: bool = True,
    analyzer_batching: bool = False,
) -> IdealQSTBuresObjective:
    """Build the four-SPDC, nine-rail Hartnett double-herald objective."""

    frame = hartnett_spdc_bridge_qst_frame(
        setting_count=setting_count,
        seed=seed,
        dtype=dtype,
    )
    return IdealQSTBuresObjective(
        oracle,
        frame,
        idler_pattern=(1, 1, 1, 1),
        target_states=hartnett_spdc_bridge_target(frame),
        signal_rails=(0, 1, 2, 3),
        idler_rails=(4, 5, 6, 7),
        fixed_signal_occupations={8: 2},
        candidate_mode_count=5,
        analyzer_candidate_modes=(0, 1, 2, 3),
        rail_count=9,
        probability_floor=probability_floor,
        bures_epsilon=bures_epsilon,
        gradient_checkpointing=gradient_checkpointing,
        analyzer_batching=analyzer_batching,
    )
