"""Recurrent operator model with normalized product readout.

At each depth, the products share one RMS scale. Their invariant features
are concatenated with the updated global token to predict a correction
and a depth-mixture score.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from phoracle.models.layers import _MLP, _blocks_to_dense
from phoracle.models.recurrent import (
    RecurrentModel,
    RecurrentConfig,
    RecurrentOutput,
    _AttentionController,
    _OperatorCell,
    _StateStatistics,
)


@dataclass(frozen=True)
class ProductReadoutConfig(RecurrentConfig):
    """Recurrent operator and product-readout settings."""

    readout_hidden: int = 768

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.readout_hidden <= 0:
            raise ValueError("readout_hidden must be positive")
        if not self.use_product_readout:
            raise ValueError(
                "The product-readout model requires use_product_readout=True"
            )


ProductReadoutOutput = RecurrentOutput


class _DepthReadout(nn.Module):
    """Two-hidden-layer readout for a global token and product features."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )
        final = self.network[-1]
        assert isinstance(final, nn.Linear)
        nn.init.normal_(final.weight, std=1.0e-3)
        nn.init.zeros_(final.bias)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.network(values)


class ProductReadoutModel(RecurrentModel):
    """Recurrent operator model with normalized product features."""

    def __init__(
        self,
        config: ProductReadoutConfig | Mapping[str, Any] | None = None,
    ) -> None:
        nn.Module.__init__(self)
        if config is None:
            config = ProductReadoutConfig()
        elif not isinstance(config, ProductReadoutConfig):
            config = ProductReadoutConfig.from_dict(config)
        self.config = config

        channels = config.operator_channels
        width = config.controller_width
        state_feature_dim = 2 * channels + 4 * channels * channels + channels + 1
        self.controller = _AttentionController(config, state_feature_dim)
        self.operator_cell = _OperatorCell(config)

        if config.separate_query_encoders:
            self.local_query_projection = _MLP(4, width, width, config.dropout)
            self.global_query_projection = _MLP(4, width, width, config.dropout)
            self.query_projection = None
        else:
            self.local_query_projection = None
            self.global_query_projection = None
            self.query_projection = _MLP(4, width, width, config.dropout)

        self.query_pool_projection = nn.Linear(2 * width, width)
        self.query_pool_norm = nn.LayerNorm(width)
        self.query_only_head = _MLP(width, width, 1, config.dropout, zero_last=True)
        self.circuit_only_head = _MLP(width, width, 1, config.dropout, zero_last=True)

        readout_input = width + self.product_feature_dimension
        self.readout = _DepthReadout(
            readout_input,
            config.readout_hidden,
            2,
            config.dropout,
        )

    def _product_features(
        self,
        statistics: _StateStatistics,
        products: torch.Tensor,
    ) -> torch.Tensor:
        normalized_state = _blocks_to_dense(statistics.normalized)
        product_dense = _blocks_to_dense(products)
        product_rms = torch.sqrt(
            product_dense.abs().square().mean(dim=(-3, -2, -1)) + self.config.epsilon
        )
        normalized_products = product_dense / product_rms[..., None, None, None]

        dimension = normalized_state.shape[-1]
        normalization = float(dimension * dimension)
        product_state = (
            torch.einsum(
                "bqpij,bqcij->bqpc",
                normalized_products,
                normalized_state.conj(),
            )
            / normalization
        )
        product_gram = (
            torch.einsum(
                "bqpij,bqsij->bqps",
                normalized_products,
                normalized_products.conj(),
            )
            / normalization
        )
        features = torch.cat(
            (
                product_state.real.flatten(-2),
                product_state.imag.flatten(-2),
                self._hermitian_features(product_gram),
            ),
            dim=-1,
        )
        if features.shape[-1] != self.product_feature_dimension:
            raise RuntimeError("product feature dimension disagrees with config")
        return features

    def _depth_readout(
        self,
        global_token: torch.Tensor,
        statistics: _StateStatistics,
        products: torch.Tensor,
    ) -> torch.Tensor:
        product_features = self._product_features(statistics, products)
        return self.readout(torch.cat((global_token, product_features), dim=-1))


__all__ = [
    "ProductReadoutModel",
    "ProductReadoutConfig",
    "ProductReadoutOutput",
]
