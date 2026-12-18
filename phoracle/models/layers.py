"""Complex block operations and shared MLP primitives."""

from __future__ import annotations
import torch
from torch import nn


def _complex_weight(real: torch.Tensor, imag: torch.Tensor) -> torch.Tensor:
    return torch.complex(real, imag)


def _complex_channel_mix(
    values: torch.Tensor, real: torch.Tensor, imag: torch.Tensor
) -> torch.Tensor:
    """Mix ``[..., channel, rail, rail, row, column]`` by complex scalars."""

    weight = _complex_weight(real, imag)
    return torch.einsum("...crsij,oc->...orsij", values, weight)


def _blocks_to_dense(blocks: torch.Tensor) -> torch.Tensor:
    """Convert ``[..., R, R, d, d]`` rail blocks to ``[..., Rd, Rd]``."""

    rail_count, other_rails, block_dim, other_dim = blocks.shape[-4:]
    if rail_count != other_rails or block_dim != other_dim:
        raise ValueError("operator blocks must be square in rail and block dimensions")
    prefix = blocks.shape[:-4]
    return (
        blocks.permute(*range(len(prefix)), -4, -2, -3, -1)
        .contiguous()
        .reshape(*prefix, rail_count * block_dim, rail_count * block_dim)
    )


def _dense_to_blocks(
    dense: torch.Tensor, rail_count: int, block_dim: int
) -> torch.Tensor:
    """Convert ``[..., Rd, Rd]`` to ``[..., R, R, d, d]`` rail blocks."""

    expected = rail_count * block_dim
    if dense.shape[-2:] != (expected, expected):
        raise ValueError(f"dense operator must end in ({expected}, {expected})")
    prefix = dense.shape[:-2]
    return (
        dense.reshape(*prefix, rail_count, block_dim, rail_count, block_dim)
        .permute(*range(len(prefix)), -4, -2, -3, -1)
        .contiguous()
    )


class _MLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        dropout: float,
        *,
        zero_last: bool = False,
    ) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )
        if zero_last:
            last = self.network[-1]
            assert isinstance(last, nn.Linear)
            nn.init.normal_(last.weight, std=1.0e-3)
            nn.init.zeros_(last.bias)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.network(values)
