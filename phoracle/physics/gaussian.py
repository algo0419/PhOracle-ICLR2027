"""Differentiable compact Gaussian adjacency propagation."""
from __future__ import annotations
from dataclasses import dataclass
import torch
from torch import nn


Tensor = torch.Tensor


FIVE_RAIL_COUNT = 5


NINE_RAIL_COUNT = 9


FOUR_SOURCE_U5_RAILS = (0, 1, 2, 3, 8)


@dataclass(frozen=True)
class RailLocalReductionDiagnostics:
    rail_modes: tuple[int, ...]
    maximum_modes: int
    retention_fraction: float


def _require_complex_square(values: Tensor, *, name: str) -> Tensor:
    tensor = torch.as_tensor(values)
    if not tensor.is_complex() or tensor.ndim != 2 or tensor.shape[0] != tensor.shape[1]:
        raise ValueError(f"{name} must be a square complex matrix")
    return tensor


def _embedded_rail_transfer(
    transfer: Tensor,
    *,
    rail_count: int,
    selected_rails: tuple[int, ...],
) -> Tensor:
    if len(selected_rails) != transfer.shape[0]:
        raise ValueError("Unitary size must match the selected rail count")
    if len(set(selected_rails)) != len(selected_rails) or any(
        rail < 0 or rail >= rail_count for rail in selected_rails
    ):
        raise ValueError("unitary_rails must be unique valid rail indices")
    if len(selected_rails) == rail_count and selected_rails == tuple(range(rail_count)):
        return transfer
    selection = torch.zeros(
        (rail_count, len(selected_rails)),
        dtype=transfer.dtype,
        device=transfer.device,
    )
    indices = torch.as_tensor(
        selected_rails, dtype=torch.int64, device=transfer.device
    )
    selection = selection.index_put(
        (indices, torch.arange(len(selected_rails), device=transfer.device)),
        torch.ones(len(selected_rails), dtype=transfer.dtype, device=transfer.device),
    )
    identity = torch.eye(rail_count, dtype=transfer.dtype, device=transfer.device)
    selected_identity = torch.eye(
        len(selected_rails), dtype=transfer.dtype, device=transfer.device
    )
    return identity + selection @ (transfer - selected_identity) @ selection.mT


def frequency_flat_rail_adjacency(
    input_adjacency: Tensor,
    unitary: Tensor,
    *,
    frequency_bins: int,
    unitary_rails: tuple[int, ...] | None = None,
) -> Tensor:
    """Apply a passive frequency-flat unitary directly to an adjacency.

    For ``V' = diag(T,T*) V diag(T,T*)^H`` and the adjacency
    convention ``A = X[I-(V+I/2)^-1]``, covariance equivariance gives
    ``A' = diag(T*,T) A diag(T*,T)^T``.  This avoids a matrix solve for every
    QST analyzer while preserving the exact reduced Gaussian coordinates.
    """

    adjacency = _require_complex_square(input_adjacency, name="input_adjacency")
    transfer = _require_complex_square(unitary, name="unitary")
    bins = int(frequency_bins)
    if bins < 1 or adjacency.shape[0] % (2 * bins):
        raise ValueError("Input adjacency does not contain equal-bin rails")
    rail_count = adjacency.shape[0] // (2 * bins)
    internal_modes = rail_count * bins
    if adjacency.dtype != transfer.dtype or adjacency.device != transfer.device:
        raise ValueError("Adjacency and unitary must share dtype and device")
    selected_rails = (
        tuple(range(rail_count))
        if unitary_rails is None
        else tuple(int(value) for value in unitary_rails)
    )
    full_transfer = _embedded_rail_transfer(
        transfer,
        rail_count=rail_count,
        selected_rails=selected_rails,
    )
    blocks = (
        adjacency.reshape(2, internal_modes, 2, internal_modes)
        .permute(0, 2, 1, 3)
        .reshape(2, 2, rail_count, bins, rail_count, bins)
    )

    def mix(block: Tensor, left: Tensor, right: Tensor) -> Tensor:
        return torch.einsum("or,rfsg,ps->ofpg", left, block, right)

    top_left = mix(blocks[0, 0], full_transfer.conj(), full_transfer.conj())
    top_right = mix(blocks[0, 1], full_transfer.conj(), full_transfer)
    bottom_left = mix(blocks[1, 0], full_transfer, full_transfer.conj())
    bottom_right = mix(blocks[1, 1], full_transfer, full_transfer)

    def flatten(block: Tensor) -> Tensor:
        return block.reshape(internal_modes, internal_modes)

    return torch.cat(
        (
            torch.cat((flatten(top_left), flatten(top_right)), dim=1),
            torch.cat((flatten(bottom_left), flatten(bottom_right)), dim=1),
        ),
        dim=0,
    )


def batched_frequency_flat_rail_adjacency(
    input_adjacency: Tensor,
    unitaries: Tensor,
    *,
    frequency_bins: int,
    unitary_rails: tuple[int, ...] | None = None,
) -> Tensor:
    """Vectorized counterpart of :func:`frequency_flat_rail_adjacency`.

    ``unitaries`` has shape ``[B,m,m]`` and the returned adjacency has shape
    ``[B,D,D]``. Every batch row is algebraically identical to one scalar call,
    while analyzer circuits can share one frozen-surrogate invocation.
    """

    adjacency = _require_complex_square(input_adjacency, name="input_adjacency")
    transfer = torch.as_tensor(unitaries)
    if (
        not transfer.is_complex()
        or transfer.ndim != 3
        or transfer.shape[-1] != transfer.shape[-2]
    ):
        raise ValueError("unitaries must be complex with shape [B,m,m]")
    bins = int(frequency_bins)
    if bins < 1 or adjacency.shape[0] % (2 * bins):
        raise ValueError("Input adjacency does not contain equal-bin rails")
    rail_count = adjacency.shape[0] // (2 * bins)
    internal_modes = rail_count * bins
    if adjacency.dtype != transfer.dtype or adjacency.device != transfer.device:
        raise ValueError("Adjacency and unitaries must share dtype and device")
    selected_rails = (
        tuple(range(rail_count))
        if unitary_rails is None
        else tuple(int(value) for value in unitary_rails)
    )
    if len(selected_rails) != transfer.shape[-1]:
        raise ValueError("Unitary size must match the selected rail count")
    if len(set(selected_rails)) != len(selected_rails) or any(
        rail < 0 or rail >= rail_count for rail in selected_rails
    ):
        raise ValueError("unitary_rails must be unique valid rail indices")

    selection = torch.zeros(
        (rail_count, len(selected_rails)),
        dtype=transfer.dtype,
        device=transfer.device,
    )
    indices = torch.as_tensor(
        selected_rails, dtype=torch.int64, device=transfer.device
    )
    selection = selection.index_put(
        (indices, torch.arange(len(selected_rails), device=transfer.device)),
        torch.ones(len(selected_rails), dtype=transfer.dtype, device=transfer.device),
    )
    rail_identity = torch.eye(
        rail_count, dtype=transfer.dtype, device=transfer.device
    )
    selected_identity = torch.eye(
        len(selected_rails), dtype=transfer.dtype, device=transfer.device
    )
    full_transfer = (
        rail_identity.unsqueeze(0)
        + selection.unsqueeze(0)
        @ (transfer - selected_identity.unsqueeze(0))
        @ selection.mT.unsqueeze(0)
    )
    blocks = (
        adjacency.reshape(2, internal_modes, 2, internal_modes)
        .permute(0, 2, 1, 3)
        .reshape(2, 2, rail_count, bins, rail_count, bins)
    )

    def mix(block: Tensor, left: Tensor, right: Tensor) -> Tensor:
        return torch.einsum("bor,rfsg,bps->bofpg", left, block, right)

    top_left = mix(blocks[0, 0], full_transfer.conj(), full_transfer.conj())
    top_right = mix(blocks[0, 1], full_transfer.conj(), full_transfer)
    bottom_left = mix(blocks[1, 0], full_transfer, full_transfer.conj())
    bottom_right = mix(blocks[1, 1], full_transfer, full_transfer)

    def flatten(block: Tensor) -> Tensor:
        return block.reshape(transfer.shape[0], internal_modes, internal_modes)

    return torch.cat(
        (
            torch.cat((flatten(top_left), flatten(top_right)), dim=-1),
            torch.cat((flatten(bottom_left), flatten(bottom_right)), dim=-1),
        ),
        dim=-2,
    )


def covariance_to_adjacency(covariance: Tensor) -> Tensor:
    """Torch equivalent of ``core.library.compute_A_from_cov``."""

    values = _require_complex_square(covariance, name="covariance")
    side = values.shape[0]
    if side % 2:
        raise ValueError("Doubled covariance side must be even")
    identity = torch.eye(side, dtype=values.dtype, device=values.device)
    shifted = values + 0.5 * identity
    residual = identity - torch.linalg.solve(shifted, identity)
    half = side // 2
    return torch.cat((residual[half:], residual[:half]), dim=0)


def pad_rail_adjacency(
    adjacency: Tensor,
    rail_modes: tuple[int, ...],
    *,
    maximum_modes: int,
) -> Tensor:
    maximum = int(maximum_modes)
    rail_count = len(rail_modes)
    if rail_count < 1:
        raise ValueError("At least one rail-mode count is required")
    total_modes = sum(rail_modes)
    if adjacency.shape != (2 * total_modes, 2 * total_modes):
        raise ValueError("Adjacency shape does not match rail modes")
    if min(rail_modes) < 1 or max(rail_modes) > maximum:
        raise ValueError("Rail modes fall outside the surrogate padding contract")
    top_indices = torch.cat(
        [
            rail * maximum
            + torch.arange(size, dtype=torch.int64, device=adjacency.device)
            for rail, size in enumerate(rail_modes)
        ]
    )
    target_modes = rail_count * maximum
    full_indices = torch.cat((top_indices, target_modes + top_indices))
    padded = torch.zeros(
        (2 * target_modes, 2 * target_modes),
        dtype=adjacency.dtype,
        device=adjacency.device,
    )
    return padded.index_put(
        (full_indices[:, None], full_indices[None, :]), adjacency
    )


def unpad_rail_adjacency(
    adjacency: Tensor,
    rail_modes: tuple[int, ...],
    *,
    maximum_padding_residual: float = 1e-10,
) -> Tensor:
    """Remove rail-local zero padding without breaking autograd.

    The compact surrogate uses one frozen width per rail even when the
    source-side reduction retains fewer modes at a particular pump energy.
    Grouped-PNR evaluation uses the active modes. Removed entries must be zero.
    """

    values = _require_complex_square(adjacency, name="adjacency")
    modes = tuple(int(value) for value in rail_modes)
    if not modes or min(modes) < 1:
        raise ValueError("rail_modes must be a non-empty positive vector")
    active_modes = sum(modes)
    active_side = 2 * active_modes
    if values.shape == (active_side, active_side):
        return values
    rail_count = len(modes)
    if values.shape[0] % (2 * rail_count):
        raise ValueError("Padded adjacency side is incompatible with rail_modes")
    maximum_modes = values.shape[0] // (2 * rail_count)
    if max(modes) > maximum_modes:
        raise ValueError("A rail mode count exceeds the adjacency padding width")
    if float(maximum_padding_residual) < 0.0:
        raise ValueError("maximum_padding_residual must be non-negative")

    top_indices = torch.cat(
        [
            rail * maximum_modes
            + torch.arange(size, dtype=torch.int64, device=values.device)
            for rail, size in enumerate(modes)
        ]
    )
    padded_modes = rail_count * maximum_modes
    active_indices = torch.cat((top_indices, padded_modes + top_indices))
    inactive = torch.ones(values.shape[0], dtype=torch.bool, device=values.device)
    inactive[active_indices] = False
    if bool(torch.any(inactive)):
        residual = torch.maximum(
            values[inactive, :].abs().max(), values[:, inactive].abs().max()
        )
        residual_value = float(residual.detach().cpu())
        if residual_value > float(maximum_padding_residual):
            raise ValueError(
                "Padded adjacency has nonzero inactive entries: "
                f"{residual_value:.3e}"
            )
    return values.index_select(0, active_indices).index_select(1, active_indices)


class FixedCompactNineRailGaussianAdjacencyBuilder(nn.Module):
    """Propagate a compact 72-by-72 adjacency through one or batched U(5)s."""

    maximum_modes = 4

    def __init__(
        self,
        input_adjacency: Tensor,
        *,
        active_rail_modes: Tensor | tuple[int, ...] | list[int] | None = None,
    ) -> None:
        super().__init__()
        adjacency = _require_complex_square(
            input_adjacency, name="input_adjacency"
        )
        expected_side = 2 * NINE_RAIL_COUNT * self.maximum_modes
        if adjacency.shape != (expected_side, expected_side):
            raise ValueError("Fixed compact builder requires a 72x72 adjacency")
        modes = torch.as_tensor(
            (self.maximum_modes,) * NINE_RAIL_COUNT
            if active_rail_modes is None
            else active_rail_modes,
            dtype=torch.int64,
            device=adjacency.device,
        )
        if modes.shape != (NINE_RAIL_COUNT,) or bool(
            torch.any((modes < 1) | (modes > self.maximum_modes))
        ):
            raise ValueError("active_rail_modes must contain nine values in [1,4]")
        self.register_buffer("input_adjacency", adjacency, persistent=True)
        self.register_buffer("active_rail_modes", modes, persistent=True)
        self.last_diagnostics: RailLocalReductionDiagnostics | None = None

    def forward(self, unitary: Tensor) -> tuple[Tensor, Tensor]:
        if unitary.ndim not in (2, 3) or unitary.shape[-2:] != (
            FIVE_RAIL_COUNT,
            FIVE_RAIL_COUNT,
        ):
            raise ValueError(
                "The fixed compact builder requires [5,5] or [B,5,5] unitaries"
            )
        if unitary.ndim == 2:
            adjacency = frequency_flat_rail_adjacency(
                self.input_adjacency,
                unitary,
                frequency_bins=self.maximum_modes,
                unitary_rails=FOUR_SOURCE_U5_RAILS,
            )
            modes = self.active_rail_modes.to(device=unitary.device)
        else:
            adjacency = batched_frequency_flat_rail_adjacency(
                self.input_adjacency,
                unitary,
                frequency_bins=self.maximum_modes,
                unitary_rails=FOUR_SOURCE_U5_RAILS,
            )
            modes = self.active_rail_modes.to(device=unitary.device).expand(
                unitary.shape[0], -1
            )
        self.last_diagnostics = RailLocalReductionDiagnostics(
            rail_modes=tuple(
                int(value) for value in self.active_rail_modes.tolist()
            ),
            maximum_modes=self.maximum_modes,
            retention_fraction=1.0,
        )
        return torch.view_as_real(adjacency), modes
