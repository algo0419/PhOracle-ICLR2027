"""Grouped log-probability and within-group spacing loss."""
from __future__ import annotations
from dataclasses import dataclass
import math
import torch
from torch import nn


@dataclass(frozen=True)
class GroupedLog10LossResult:
    """Loss components and query counts for one batch.

    All fields are scalar tensors on the prediction device.  ``loss``,
    ``absolute``, and ``shape`` retain their autograd graphs; the count fields
    are integer tensors.
    """

    loss: torch.Tensor
    absolute: torch.Tensor
    shape: torch.Tensor
    valid_count: torch.Tensor
    nonempty_group_count: torch.Tensor

    @property
    def total(self) -> torch.Tensor:
        """Alias for ``loss``."""

        return self.loss

    @property
    def l_abs(self) -> torch.Tensor:
        """Alias matching the mathematical name ``L_abs``."""

        return self.absolute

    @property
    def l_shape(self) -> torch.Tensor:
        """Alias matching the mathematical name ``L_shape``."""

        return self.shape


def _require_integer_tensor(name: str, value: torch.Tensor) -> None:
    if (
        value.dtype == torch.bool
        or torch.is_floating_point(value)
        or torch.is_complex(value)
    ):
        raise TypeError(f"{name} must have an integer dtype")


def _resolve_photon_totals(
    reference_shape: torch.Size,
    reference_device: torch.device,
    *,
    photon_totals: torch.Tensor | None,
    patterns: torch.Tensor | None,
) -> torch.Tensor:
    if (photon_totals is None) == (patterns is None):
        raise ValueError("provide exactly one of photon_totals or patterns")

    if patterns is not None:
        if not isinstance(patterns, torch.Tensor):
            raise TypeError("patterns must be a torch.Tensor")
        if patterns.ndim != 3 or patterns.shape[:2] != reference_shape:
            raise ValueError("patterns must have shape [B, Q, R]")
        if patterns.device != reference_device:
            raise ValueError("patterns must be on the prediction device")
        _require_integer_tensor("patterns", patterns)
        return patterns.to(dtype=torch.int64).sum(dim=-1)

    if not isinstance(photon_totals, torch.Tensor):
        raise TypeError("photon_totals must be a torch.Tensor")
    if photon_totals.shape != reference_shape:
        raise ValueError("photon_totals must have shape [B, Q]")
    if photon_totals.device != reference_device:
        raise ValueError("photon_totals must be on the prediction device")
    _require_integer_tensor("photon_totals", photon_totals)
    return photon_totals.to(dtype=torch.int64)


def _validate_loss_inputs(
    predicted_log10: torch.Tensor,
    target_log10: torch.Tensor,
    valid_mask: torch.Tensor,
) -> None:
    for name, value in (
        ("predicted_log10", predicted_log10),
        ("target_log10", target_log10),
        ("valid_mask", valid_mask),
    ):
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
    if predicted_log10.ndim != 2:
        raise ValueError("predicted_log10 must have shape [B, Q]")
    if target_log10.shape != predicted_log10.shape:
        raise ValueError("target_log10 must have the same [B, Q] shape as prediction")
    if valid_mask.shape != predicted_log10.shape:
        raise ValueError("valid_mask must have the same [B, Q] shape as prediction")
    if not torch.is_floating_point(predicted_log10):
        raise TypeError("predicted_log10 must have a floating dtype")
    if not torch.is_floating_point(target_log10):
        raise TypeError("target_log10 must have a floating dtype")
    if predicted_log10.dtype != target_log10.dtype:
        raise TypeError("predicted_log10 and target_log10 must have the same dtype")
    if predicted_log10.device != target_log10.device:
        raise ValueError("predicted_log10 and target_log10 must be on the same device")
    if valid_mask.dtype != torch.bool:
        raise TypeError("valid_mask must have dtype torch.bool")
    if valid_mask.device != predicted_log10.device:
        raise ValueError("valid_mask must be on the prediction device")


def grouped_log10_loss(
    predicted_log10: torch.Tensor,
    target_log10: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    photon_totals: torch.Tensor | None = None,
    patterns: torch.Tensor | None = None,
    shape_weight: float = 0.25,
) -> GroupedLog10LossResult:
    """Compute absolute and within-group shape MSE in log10 space.

    Inputs have shapes ``[B, Q]`` and each row is one circuit.  Groups are
    identified by ``(row, total_photons)`` rather than by photon total alone.
    If ``e = predicted_log10 - target_log10`` and ``M`` is the total number of
    valid queries, the returned components are

    ``absolute = sum_i e_i**2 / M`` and

    ``shape = sum_g sum_{i in g} (e_i - mean_g(e))**2 / M``.

    Thus the objective is micro-weighted even when groups contain unequal
    numbers of queries.  Invalid entries do not affect either value, including
    when their prediction or target is non-finite.  An empty or entirely
    invalid batch returns a differentiable zero loss.
    """

    _validate_loss_inputs(predicted_log10, target_log10, valid_mask)
    weight = float(shape_weight)
    if not math.isfinite(weight) or weight < 0.0:
        raise ValueError("shape_weight must be finite and non-negative")
    totals = _resolve_photon_totals(
        predicted_log10.shape,
        predicted_log10.device,
        photon_totals=photon_totals,
        patterns=patterns,
    )

    batch_size, query_count = predicted_log10.shape
    flat_valid = valid_mask.reshape(-1)
    raw_error = (predicted_log10 - target_log10).reshape(-1)
    masked_error = torch.where(flat_valid, raw_error, torch.zeros_like(raw_error))
    valid_count = flat_valid.sum()
    denominator = valid_count.to(dtype=predicted_log10.dtype).clamp_min(1.0)
    absolute = masked_error.square().sum() / denominator

    if query_count == 0 or batch_size == 0:
        shape = predicted_log10.sum() * 0.0
        nonempty_group_count = valid_count.new_zeros(())
    else:
        batch_indices = (
            torch.arange(batch_size, device=predicted_log10.device)
            .unsqueeze(1)
            .expand(batch_size, query_count)
            .reshape(-1)
        )
        group_keys = torch.stack((batch_indices, totals.reshape(-1)), dim=1)
        unique_keys, inverse = torch.unique(
            group_keys,
            dim=0,
            sorted=True,
            return_inverse=True,
        )
        group_count = unique_keys.shape[0]
        valid_weights = flat_valid.to(dtype=predicted_log10.dtype)
        group_valid_counts = predicted_log10.new_zeros(group_count).scatter_add(
            0, inverse, valid_weights
        )
        group_error_sums = predicted_log10.new_zeros(group_count).scatter_add(
            0, inverse, masked_error
        )
        group_means = group_error_sums / group_valid_counts.clamp_min(1.0)
        centered_error = torch.where(
            flat_valid,
            masked_error - group_means[inverse],
            torch.zeros_like(masked_error),
        )
        shape = centered_error.square().sum() / denominator
        nonempty_group_count = (group_valid_counts > 0).sum()

    loss = absolute + weight * shape
    return GroupedLog10LossResult(
        loss=loss,
        absolute=absolute,
        shape=shape,
        valid_count=valid_count,
        nonempty_group_count=nonempty_group_count,
    )


class GroupedLog10Loss(nn.Module):
    """``nn.Module`` wrapper around :func:`grouped_log10_loss`."""

    def __init__(self, shape_weight: float = 0.25) -> None:
        super().__init__()
        weight = float(shape_weight)
        if not math.isfinite(weight) or weight < 0.0:
            raise ValueError("shape_weight must be finite and non-negative")
        self.shape_weight = weight

    def forward(
        self,
        predicted_log10: torch.Tensor,
        target_log10: torch.Tensor,
        valid_mask: torch.Tensor,
        *,
        photon_totals: torch.Tensor | None = None,
        patterns: torch.Tensor | None = None,
    ) -> GroupedLog10LossResult:
        return grouped_log10_loss(
            predicted_log10,
            target_log10,
            valid_mask,
            photon_totals=photon_totals,
            patterns=patterns,
            shape_weight=self.shape_weight,
        )
