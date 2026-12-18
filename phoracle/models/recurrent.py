"""Recurrent operator model and shared state operations.

The model carries four doubled-sector projections of the Gaussian operator
and an identity channel through five shared L Gamma R updates. A shared rail
Transformer controls each update. The readout uses the post-attention global
token at every updated depth and augments it with invariant features of the
products formed by the current recurrent cell.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from phoracle.models.layers import (
    _MLP,
    _blocks_to_dense,
    _complex_channel_mix,
    _dense_to_blocks,
)


@dataclass(frozen=True)
class RecurrentConfig:
    """Recurrent operator settings."""

    rail_count: int = 9
    modes_per_rail: int = 4
    operator_channels: int = 5
    product_channels: int = 4
    recurrence_steps: int = 5
    controller_width: int = 320
    controller_heads: int = 8
    controller_layers: int = 3
    controller_ffn: int = 1280
    state_hidden: int = 640
    dropout: float = 0.05
    query_chunk_size: int = 96
    maximum_update_ratio: float = 0.2
    initial_update_ratio: float = 0.03
    epsilon: float = 1.0e-8
    recurrent_gradient_checkpointing: bool = False
    depth_readout_mode: str = "mixture"
    use_product_readout: bool = True
    identity_product_anchor: bool = True
    separate_query_encoders: bool = True

    def __post_init__(self) -> None:
        positive = (
            "rail_count",
            "modes_per_rail",
            "operator_channels",
            "product_channels",
            "recurrence_steps",
            "controller_width",
            "controller_heads",
            "controller_layers",
            "controller_ffn",
            "state_hidden",
            "query_chunk_size",
        )
        for name in positive:
            if int(getattr(self, name)) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.operator_channels != 5:
            raise ValueError(
                "The recurrent state uses five channels: four sectors plus identity"
            )
        if self.product_channels != 4:
            raise ValueError("The recurrent cell requires four product channels")
        if self.controller_width % self.controller_heads:
            raise ValueError("controller_width must be divisible by controller_heads")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must lie in [0, 1)")
        if not 0.0 < self.initial_update_ratio < self.maximum_update_ratio < 1.0:
            raise ValueError(
                "update ratios must satisfy 0 < initial_update_ratio "
                "< maximum_update_ratio < 1"
            )
        if self.epsilon <= 0.0:
            raise ValueError("epsilon must be positive")
        if self.depth_readout_mode not in {"mixture", "final"}:
            raise ValueError("depth_readout_mode must be either 'mixture' or 'final'")

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> RecurrentConfig:
        return cls(**dict(payload))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RecurrentOutput:
    """Prediction and recurrent diagnostics."""

    log10_probability: torch.Tensor
    depth_weights: torch.Tensor
    depth_corrections: torch.Tensor
    log_scales: torch.Tensor
    operator_rms: torch.Tensor
    update_rms: torch.Tensor
    update_ratios: torch.Tensor
    residual_gates: torch.Tensor
    rail_gates: torch.Tensor
    query_only: torch.Tensor
    circuit_only: torch.Tensor
    interaction: torch.Tensor
    operator_states: tuple[torch.Tensor, ...] | None = None

    @property
    def rho(self) -> torch.Tensor:
        return self.operator_rms

    @property
    def eta(self) -> torch.Tensor:
        return self.residual_gates

    @property
    def rail_gate_mean(self) -> torch.Tensor:
        return self.rail_gates.mean(dim=(-1, -2))

    @property
    def rail_gate_max(self) -> torch.Tensor:
        return self.rail_gates.abs().amax(dim=(-1, -2))


@dataclass
class _StateStatistics:
    normalized: torch.Tensor
    rail_features: torch.Tensor
    rho: torch.Tensor
    channel_rms: torch.Tensor
    log_scales: torch.Tensor


@dataclass
class _CellOutput:
    state: torch.Tensor
    products: torch.Tensor
    update_rms: torch.Tensor
    update_ratios: torch.Tensor
    residual_gates: torch.Tensor
    rail_gates: torch.Tensor


class _AttentionController(nn.Module):
    """Shared global-and-rail attention controller."""

    def __init__(self, config: RecurrentConfig, state_feature_dim: int) -> None:
        super().__init__()
        width = config.controller_width
        self.state_projection = _MLP(
            state_feature_dim,
            config.state_hidden,
            width,
            config.dropout,
        )
        self.global_token_type = nn.Parameter(torch.zeros(width))
        self.rail_token_type = nn.Parameter(torch.zeros(width))
        self.depth_embedding = nn.Parameter(
            torch.zeros(config.recurrence_steps + 1, width)
        )
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(
                d_model=width,
                nhead=config.controller_heads,
                dim_feedforward=config.controller_ffn,
                dropout=config.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(config.controller_layers)
        )
        self.final_norm = nn.LayerNorm(width)

    def project_state(self, rail_features: torch.Tensor) -> torch.Tensor:
        return self.state_projection(rail_features)

    def forward_embeddings(
        self,
        rail_state_embeddings: torch.Tensor,
        query_embeddings: torch.Tensor,
        depth: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        global_state = rail_state_embeddings.mean(dim=-2, keepdim=True)
        state_tokens = torch.cat((global_state, rail_state_embeddings), dim=-2)
        token_types = torch.cat(
            (
                self.global_token_type.unsqueeze(0),
                self.rail_token_type.unsqueeze(0).expand(
                    rail_state_embeddings.shape[-2], -1
                ),
            ),
            dim=0,
        )
        tokens = (
            state_tokens + query_embeddings + token_types + self.depth_embedding[depth]
        )
        flat = tokens.reshape(-1, tokens.shape[-2], tokens.shape[-1])
        for layer in self.layers:
            flat = layer(flat)
        encoded = self.final_norm(flat.reshape_as(tokens))
        return encoded[..., 0, :], encoded[..., 1:, :]


class _OperatorCell(nn.Module):
    """One shared five-channel, four-product recurrent update."""

    def __init__(self, config: RecurrentConfig) -> None:
        super().__init__()
        self.config = config
        channels = config.operator_channels
        products = config.product_channels
        width = config.controller_width

        def complex_parameter(
            rows: int, columns: int, std: float
        ) -> tuple[nn.Parameter, nn.Parameter]:
            real = nn.Parameter(torch.empty(rows, columns))
            imag = nn.Parameter(torch.empty(rows, columns))
            nn.init.normal_(real, std=std)
            nn.init.normal_(imag, std=std)
            return real, imag

        self.left_real, self.left_imag = complex_parameter(
            products, channels, 1.0 / math.sqrt(channels)
        )
        self.right_real, self.right_imag = complex_parameter(
            products, channels, 1.0 / math.sqrt(channels)
        )
        self.product_real, self.product_imag = complex_parameter(
            channels, products, 0.01
        )

        learned_products = products - 1 if config.identity_product_anchor else products
        self.rail_gate_projection = nn.Linear(width, learned_products)
        nn.init.zeros_(self.rail_gate_projection.bias)

        self.residual_gate_projection = nn.Linear(width, channels)
        nn.init.zeros_(self.residual_gate_projection.weight)
        initial_logit = math.atanh(
            config.initial_update_ratio / config.maximum_update_ratio
        )
        nn.init.constant_(self.residual_gate_projection.bias, initial_logit)

    def _products(
        self,
        normalized: torch.Tensor,
        rail_tokens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        config = self.config
        left = _complex_channel_mix(normalized, self.left_real, self.left_imag)
        right = _complex_channel_mix(normalized, self.right_real, self.right_imag)
        left_dense = _blocks_to_dense(left)
        right_dense = _blocks_to_dense(right)

        learned = torch.tanh(self.rail_gate_projection(rail_tokens)).movedim(-1, -2)
        if config.identity_product_anchor:
            identity = torch.ones_like(learned[..., :1, :])
            gates = torch.cat((identity, learned), dim=-2)
        else:
            gates = learned
        dense_gates = gates.repeat_interleave(2 * config.modes_per_rail, dim=-1)
        products_dense = left_dense @ (right_dense * dense_gates.unsqueeze(-1))
        products = _dense_to_blocks(
            products_dense,
            config.rail_count,
            2 * config.modes_per_rail,
        )
        return products, gates

    def forward(
        self,
        state: torch.Tensor,
        normalized: torch.Tensor,
        rho: torch.Tensor,
        global_token: torch.Tensor,
        rail_tokens: torch.Tensor,
    ) -> _CellOutput:
        products, rail_gates = self._products(normalized, rail_tokens)
        update = _complex_channel_mix(
            products,
            self.product_real,
            self.product_imag,
        )
        update_rms = torch.sqrt(
            update.abs().square().mean(dim=(-4, -3, -2, -1)) + self.config.epsilon
        )
        residual_gates = self.config.maximum_update_ratio * torch.tanh(
            self.residual_gate_projection(global_token)
        )
        scaled = (
            rho[..., None, None, None, None, None]
            * residual_gates[..., :, None, None, None, None]
            * update
            / (update_rms[..., :, None, None, None, None] + self.config.epsilon)
        )
        next_state = state + scaled
        update_ratios = torch.sqrt(
            scaled.abs().square().mean(dim=(-4, -3, -2, -1)) + self.config.epsilon
        ) / (rho[..., None] + self.config.epsilon)
        return _CellOutput(
            state=next_state,
            products=products,
            update_rms=update_rms,
            update_ratios=update_ratios,
            residual_gates=residual_gates,
            rail_gates=rail_gates,
        )


class RecurrentModel(nn.Module):
    """Five-step query-conditioned recurrent complex-operator regressor."""

    def __init__(
        self,
        config: RecurrentConfig | Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__()
        if config is None:
            config = RecurrentConfig()
        elif not isinstance(config, RecurrentConfig):
            config = RecurrentConfig.from_dict(config)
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

        if config.use_product_readout:
            self.product_readout_projection = _MLP(
                2 * config.product_channels * channels
                + config.product_channels * config.product_channels,
                width,
                width,
                config.dropout,
            )
        else:
            self.product_readout_projection = None
        self.readout_fusion_norm = nn.LayerNorm(width)
        self.readout = _MLP(width, width, 2, config.dropout, zero_last=True)

    @property
    def rail_dimension(self) -> int:
        return 2 * self.config.modes_per_rail

    @property
    def total_dimension(self) -> int:
        return self.config.rail_count * self.rail_dimension

    @property
    def product_feature_dimension(self) -> int:
        return (
            2 * self.config.product_channels * self.config.operator_channels
            + self.config.product_channels * self.config.product_channels
        )

    def adjacency_to_operator(self, adjacency: torch.Tensor) -> torch.Tensor:
        """Form E = X A and reorder it into rail-major blocks."""

        if adjacency.is_complex():
            if adjacency.ndim != 3:
                raise ValueError("complex adjacency must have shape [B,D,D]")
            complex_adjacency = adjacency
        else:
            if adjacency.ndim != 4 or adjacency.shape[-1] != 2:
                raise ValueError("real adjacency must have shape [B,D,D,2]")
            real = adjacency[..., 0]
            imag = adjacency[..., 1]
            if real.dtype not in (torch.float32, torch.float64):
                real = real.float()
                imag = imag.float()
            complex_adjacency = torch.complex(real, imag)
        if complex_adjacency.shape[-2:] != (
            self.total_dimension,
            self.total_dimension,
        ):
            raise ValueError(
                "adjacency must end in "
                f"({self.total_dimension}, {self.total_dimension})"
            )
        complex_adjacency = 0.5 * (
            complex_adjacency + complex_adjacency.transpose(-1, -2)
        )
        half = self.config.rail_count * self.config.modes_per_rail
        operator = torch.cat(
            (complex_adjacency[:, half:, :], complex_adjacency[:, :half, :]),
            dim=1,
        )
        batch = operator.shape[0]
        rails = self.config.rail_count
        modes = self.config.modes_per_rail
        return (
            operator.reshape(batch, 2, rails, modes, 2, rails, modes)
            .permute(0, 2, 5, 1, 3, 4, 6)
            .contiguous()
            .reshape(batch, rails, rails, 2 * modes, 2 * modes)
        )

    def operator_to_adjacency(self, operator: torch.Tensor) -> torch.Tensor:
        """Invert the rail-major permutation and row-sector swap."""

        expected = (
            self.config.rail_count,
            self.config.rail_count,
            self.rail_dimension,
            self.rail_dimension,
        )
        if operator.ndim != 5 or operator.shape[-4:] != expected:
            raise ValueError(
                f"operator must have shape [B,{','.join(map(str, expected))}]"
            )
        batch = operator.shape[0]
        rails = self.config.rail_count
        modes = self.config.modes_per_rail
        sector_major = (
            operator.reshape(batch, rails, rails, 2, modes, 2, modes)
            .permute(0, 3, 1, 4, 5, 2, 6)
            .contiguous()
            .reshape(batch, self.total_dimension, self.total_dimension)
        )
        half = rails * modes
        return torch.cat(
            (sector_major[:, half:, :], sector_major[:, :half, :]),
            dim=1,
        )

    def sector_seeds(self, operator: torch.Tensor) -> torch.Tensor:
        """Return four doubled-sector projections and the identity."""

        if operator.ndim != 5:
            raise ValueError("operator must have shape [B,R,R,d,d]")
        modes = self.config.modes_per_rail
        projected: list[torch.Tensor] = []
        for row_sector in range(2):
            for column_sector in range(2):
                seed = torch.zeros_like(operator)
                row_slice = slice(row_sector * modes, (row_sector + 1) * modes)
                column_slice = slice(column_sector * modes, (column_sector + 1) * modes)
                seed[..., row_slice, column_slice] = operator[
                    ..., row_slice, column_slice
                ]
                projected.append(seed)
        identity = torch.zeros_like(operator)
        rail_index = torch.arange(self.config.rail_count, device=operator.device)
        identity[:, rail_index, rail_index] = torch.eye(
            self.rail_dimension,
            dtype=operator.dtype,
            device=operator.device,
        )
        projected.append(identity)
        return torch.stack(projected, dim=1)

    def lift_operator(self, operator: torch.Tensor) -> torch.Tensor:
        """Create the five-channel initial recurrent state."""

        state_weight = self.controller.state_projection.network[0].weight
        target_dtype = (
            torch.complex128 if state_weight.dtype == torch.float64 else torch.complex64
        )
        return self.sector_seeds(operator.to(dtype=target_dtype))

    @staticmethod
    def _hermitian_features(matrix: torch.Tensor) -> torch.Tensor:
        channels = matrix.shape[-1]
        diagonal = matrix.diagonal(dim1=-2, dim2=-1).real
        if channels == 1:
            return diagonal
        row, column = torch.triu_indices(
            channels,
            channels,
            offset=1,
            device=matrix.device,
        )
        upper = matrix[..., row, column]
        return torch.cat((diagonal, upper.real, upper.imag), dim=-1)

    def operator_statistics(self, state: torch.Tensor) -> _StateStatistics:
        """Compute normalized state and invariant features for each rail."""

        if state.ndim != 7:
            raise ValueError("state must have shape [B,Q,C,R,R,d,d]")
        epsilon = self.config.epsilon
        squared = state.abs().square()
        rho = torch.sqrt(squared.mean(dim=(-5, -4, -3, -2, -1)) + epsilon)
        channel_rms = torch.sqrt(squared.mean(dim=(-4, -3, -2, -1)) + epsilon)
        normalized = state / rho[..., None, None, None, None, None]
        log_rho = torch.log(rho + epsilon)
        relative = torch.log(channel_rms + epsilon) - log_rho[..., None]
        log_scales = torch.cat((log_rho[..., None], relative), dim=-1)

        rails = self.config.rail_count
        block_dim = self.rail_dimension
        index = torch.arange(rails, device=state.device)
        diagonal_blocks = normalized[:, :, :, index, index]
        trace = diagonal_blocks.diagonal(dim1=-2, dim2=-1).sum(dim=-1) / block_dim
        trace = trace.permute(0, 1, 3, 2)

        normalization = float(rails * block_dim * block_dim)
        outgoing = (
            torch.einsum(
                "bqcrsij,bqersij->bqrce",
                normalized,
                normalized.conj(),
            )
            / normalization
        )
        incoming = (
            torch.einsum(
                "bqcsrij,bqesrij->bqrce",
                normalized.conj(),
                normalized,
            )
            / normalization
        )
        cycle = (
            torch.einsum(
                "bqcrsij,bqesrji->bqrce",
                normalized,
                normalized,
            )
            / normalization
        )
        repeated_scales = log_scales.unsqueeze(-2).expand(-1, -1, rails, -1)
        rail_features = torch.cat(
            (
                trace.real,
                trace.imag,
                self._hermitian_features(outgoing),
                self._hermitian_features(incoming),
                cycle.real.flatten(-2),
                cycle.imag.flatten(-2),
                repeated_scales,
            ),
            dim=-1,
        )
        return _StateStatistics(
            normalized=normalized,
            rail_features=rail_features,
            rho=rho,
            channel_rms=channel_rms,
            log_scales=log_scales,
        )

    def _query_features(
        self, pattern: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        state_weight = self.controller.state_projection.network[0].weight
        count = pattern.to(dtype=state_weight.dtype)
        total = count.sum(dim=-1)
        total_safe = total.clamp_min(1.0)
        local = torch.stack(
            (
                count,
                count / total_safe.unsqueeze(-1),
                (count > 0).to(count.dtype),
                (count > 1).to(count.dtype),
            ),
            dim=-1,
        )
        global_features = torch.stack(
            (
                total,
                count.max(dim=-1).values,
                (count > 0).sum(dim=-1).to(count.dtype) / self.config.rail_count,
                (count > 1).sum(dim=-1).to(count.dtype) / self.config.rail_count,
            ),
            dim=-1,
        )
        return local, global_features

    def _encode_query(
        self,
        local_features: torch.Tensor,
        global_features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.config.separate_query_encoders:
            assert self.local_query_projection is not None
            assert self.global_query_projection is not None
            local = self.local_query_projection(local_features)
            global_embedding = self.global_query_projection(global_features)
        else:
            assert self.query_projection is not None
            local = self.query_projection(local_features)
            global_embedding = self.query_projection(global_features)
        query_tokens = torch.cat(
            (global_embedding.unsqueeze(-2), local),
            dim=-2,
        )
        pooled = self.query_pool_norm(
            self.query_pool_projection(
                torch.cat(
                    (global_embedding, local.mean(dim=-2)),
                    dim=-1,
                )
            )
        )
        return query_tokens, pooled

    def _product_features(
        self,
        statistics: _StateStatistics,
        products: torch.Tensor,
    ) -> torch.Tensor:
        normalized_dense = _blocks_to_dense(statistics.normalized)
        product_dense = _blocks_to_dense(products)
        dimension = normalized_dense.shape[-1]
        normalization = float(dimension * dimension)
        product_state = (
            torch.einsum(
                "bqpij,bqcij->bqpc",
                product_dense,
                normalized_dense.conj(),
            )
            / normalization
        )
        product_gram = (
            torch.einsum(
                "bqpij,bqsij->bqps",
                product_dense,
                product_dense.conj(),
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
        fused = global_token
        if self.product_readout_projection is not None:
            product_features = self._product_features(statistics, products)
            fused = fused + self.product_readout_projection(product_features)
        return self.readout(self.readout_fusion_norm(fused))

    @staticmethod
    def _expand_statistics(
        statistics: _StateStatistics,
        queries: int,
    ) -> _StateStatistics:
        def expand(value: torch.Tensor) -> torch.Tensor:
            return value.expand(
                -1,
                queries,
                *([-1] * (value.ndim - 2)),
            )

        return _StateStatistics(
            normalized=expand(statistics.normalized),
            rail_features=expand(statistics.rail_features),
            rho=expand(statistics.rho),
            channel_rms=expand(statistics.channel_rms),
            log_scales=expand(statistics.log_scales),
        )

    def _recurrent_step(
        self,
        state: torch.Tensor,
        current_normalized: torch.Tensor,
        current_rho: torch.Tensor,
        global_token: torch.Tensor,
        rail_tokens: torch.Tensor,
        query_embeddings: torch.Tensor,
        step: int,
    ) -> tuple[torch.Tensor, ...]:
        cell = self.operator_cell(
            state,
            current_normalized,
            current_rho,
            global_token,
            rail_tokens,
        )
        next_statistics = self.operator_statistics(cell.state)
        next_rail_state = self.controller.project_state(next_statistics.rail_features)
        next_global, next_rails = self.controller.forward_embeddings(
            next_rail_state,
            query_embeddings,
            step + 1,
        )
        depth_readout = self._depth_readout(
            next_global,
            next_statistics,
            cell.products,
        )
        return (
            cell.state,
            next_statistics.normalized,
            depth_readout,
            next_statistics.log_scales,
            next_statistics.rho,
            cell.update_rms,
            cell.update_ratios,
            cell.residual_gates,
            cell.rail_gates,
            next_global,
            next_rails,
        )

    def _forward_chunk(
        self,
        lifted: torch.Tensor,
        base_statistics: _StateStatistics,
        cached_base_rail_embeddings: torch.Tensor | None,
        pattern: torch.Tensor,
        mask: torch.Tensor,
        circuit_only: torch.Tensor,
        include_operator_states: bool,
    ) -> RecurrentOutput:
        batch, queries = pattern.shape[:2]
        local_query, global_query = self._query_features(pattern)
        query_embeddings, pooled_query = self._encode_query(
            local_query,
            global_query,
        )
        query_only = self.query_only_head(pooled_query).squeeze(-1)

        state = lifted.unsqueeze(1).expand(-1, queries, -1, -1, -1, -1, -1)
        expanded_statistics = self._expand_statistics(base_statistics, queries)
        if cached_base_rail_embeddings is None:
            rail_state = self.controller.project_state(
                expanded_statistics.rail_features
            )
        else:
            rail_state = cached_base_rail_embeddings.unsqueeze(1).expand(
                -1, queries, -1, -1
            )
        global_token, rail_tokens = self.controller.forward_embeddings(
            rail_state,
            query_embeddings,
            0,
        )
        current_normalized = expanded_statistics.normalized
        current_rho = expanded_statistics.rho

        depth_corrections: list[torch.Tensor] = []
        depth_logits: list[torch.Tensor] = []
        depth_scales: list[torch.Tensor] = []
        operator_rms: list[torch.Tensor] = []
        update_rms: list[torch.Tensor] = []
        update_ratios: list[torch.Tensor] = []
        residual_gates: list[torch.Tensor] = []
        rail_gates: list[torch.Tensor] = []
        states: list[torch.Tensor] | None = [state] if include_operator_states else None

        use_checkpoint = (
            self.config.recurrent_gradient_checkpointing and torch.is_grad_enabled()
        )
        for step in range(self.config.recurrence_steps):

            def run_step(
                current_state: torch.Tensor,
                normalized_state: torch.Tensor,
                state_rho: torch.Tensor,
                current_global: torch.Tensor,
                current_rails: torch.Tensor,
                current_query: torch.Tensor,
                step_index: int = step,
            ) -> tuple[torch.Tensor, ...]:
                return self._recurrent_step(
                    current_state,
                    normalized_state,
                    state_rho,
                    current_global,
                    current_rails,
                    current_query,
                    step_index,
                )

            if use_checkpoint:
                step_output = checkpoint(
                    run_step,
                    state,
                    current_normalized,
                    current_rho,
                    global_token,
                    rail_tokens,
                    query_embeddings,
                    use_reentrant=False,
                    preserve_rng_state=True,
                )
            else:
                step_output = run_step(
                    state,
                    current_normalized,
                    current_rho,
                    global_token,
                    rail_tokens,
                    query_embeddings,
                )
            (
                state,
                current_normalized,
                depth_readout,
                next_log_scales,
                next_rho,
                next_update_rms,
                next_update_ratios,
                next_residual_gates,
                next_rail_gates,
                global_token,
                rail_tokens,
            ) = step_output
            current_rho = next_rho
            depth_corrections.append(depth_readout[..., 0])
            depth_logits.append(depth_readout[..., 1])
            depth_scales.append(next_log_scales)
            operator_rms.append(next_rho)
            update_rms.append(next_update_rms)
            update_ratios.append(next_update_ratios)
            residual_gates.append(next_residual_gates)
            rail_gates.append(next_rail_gates)
            if states is not None:
                states.append(state)

        corrections = torch.stack(depth_corrections, dim=-1)
        logits = torch.stack(depth_logits, dim=-1)
        if self.config.depth_readout_mode == "mixture":
            depth_weights = torch.softmax(logits, dim=-1)
            interaction = (depth_weights * corrections).sum(dim=-1)
        else:
            depth_weights = torch.zeros_like(logits)
            depth_weights[..., -1] = 1.0
            interaction = corrections[..., -1] + 0.0 * logits.sum(dim=-1)

        circuit = circuit_only.unsqueeze(-1).expand(batch, queries)
        prediction = query_only + circuit + interaction
        prediction = torch.where(mask, prediction, torch.zeros_like(prediction))
        query_only = torch.where(mask, query_only, torch.zeros_like(query_only))
        circuit = torch.where(mask, circuit, torch.zeros_like(circuit))
        interaction = torch.where(mask, interaction, torch.zeros_like(interaction))
        depth_weights = torch.where(
            mask.unsqueeze(-1),
            depth_weights,
            torch.zeros_like(depth_weights),
        )
        corrections = torch.where(
            mask.unsqueeze(-1),
            corrections,
            torch.zeros_like(corrections),
        )

        return RecurrentOutput(
            log10_probability=prediction,
            depth_weights=depth_weights,
            depth_corrections=corrections,
            log_scales=torch.stack(depth_scales, dim=-2),
            operator_rms=torch.stack(operator_rms, dim=-1),
            update_rms=torch.stack(update_rms, dim=-2),
            update_ratios=torch.stack(update_ratios, dim=-2),
            residual_gates=torch.stack(residual_gates, dim=-2),
            rail_gates=torch.stack(rail_gates, dim=-3),
            query_only=query_only,
            circuit_only=circuit,
            interaction=interaction,
            operator_states=tuple(states) if states is not None else None,
        )

    @staticmethod
    def _concatenate_outputs(
        outputs: list[RecurrentOutput],
        include_states: bool,
    ) -> RecurrentOutput:
        def concatenate(name: str) -> torch.Tensor:
            return torch.cat(
                [getattr(output, name) for output in outputs],
                dim=1,
            )

        states: tuple[torch.Tensor, ...] | None = None
        if include_states:
            first = outputs[0].operator_states
            assert first is not None
            states = tuple(
                torch.cat(
                    [
                        output.operator_states[depth]  # type: ignore[index]
                        for output in outputs
                    ],
                    dim=1,
                )
                for depth in range(len(first))
            )
        return RecurrentOutput(
            log10_probability=concatenate("log10_probability"),
            depth_weights=concatenate("depth_weights"),
            depth_corrections=concatenate("depth_corrections"),
            log_scales=concatenate("log_scales"),
            operator_rms=concatenate("operator_rms"),
            update_rms=concatenate("update_rms"),
            update_ratios=concatenate("update_ratios"),
            residual_gates=concatenate("residual_gates"),
            rail_gates=concatenate("rail_gates"),
            query_only=concatenate("query_only"),
            circuit_only=concatenate("circuit_only"),
            interaction=concatenate("interaction"),
            operator_states=states,
        )

    def _validate_queries(
        self,
        pattern: torch.Tensor,
        query_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if pattern.ndim != 3 or pattern.shape[-1] != self.config.rail_count:
            raise ValueError(f"pattern must have shape [B,Q,{self.config.rail_count}]")
        if pattern.dtype not in (
            torch.uint8,
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
        ):
            raise TypeError("pattern must contain integer occupation counts")
        if query_mask is None:
            mask = torch.ones(
                pattern.shape[:2],
                dtype=torch.bool,
                device=pattern.device,
            )
        else:
            if query_mask.shape != pattern.shape[:2]:
                raise ValueError("query_mask must have shape [B,Q]")
            mask = query_mask.to(device=pattern.device, dtype=torch.bool)
        clean = torch.where(
            mask.unsqueeze(-1),
            pattern,
            torch.zeros_like(pattern),
        )
        if bool((clean < 0).any()):
            raise ValueError("occupation counts must be non-negative")
        return clean.to(dtype=torch.long), mask

    def forward_operator(
        self,
        operator: torch.Tensor,
        pattern: torch.Tensor,
        query_mask: torch.Tensor | None = None,
        *,
        query_chunk_size: int | None = None,
        cache_initial_state: bool | None = None,
        return_debug: bool = False,
        include_operator_states: bool = False,
    ) -> torch.Tensor | RecurrentOutput:
        expected = (
            self.config.rail_count,
            self.config.rail_count,
            self.rail_dimension,
            self.rail_dimension,
        )
        if operator.ndim != 5 or operator.shape[-4:] != expected:
            raise ValueError(
                f"operator must have shape [B,{','.join(map(str, expected))}]"
            )
        if operator.shape[0] != pattern.shape[0]:
            raise ValueError("operator and pattern batch dimensions disagree")
        pattern, mask = self._validate_queries(pattern, query_mask)
        lifted = self.lift_operator(operator)

        base_statistics = self.operator_statistics(lifted.unsqueeze(1))
        circuit_rail_embeddings = self.controller.project_state(
            base_statistics.rail_features
        ).squeeze(1)
        circuit_only = self.circuit_only_head(
            circuit_rail_embeddings.mean(dim=-2)
        ).squeeze(-1)

        if cache_initial_state is None:
            cache_initial_state = not self.training
        if cache_initial_state and self.training:
            raise ValueError("cache_initial_state=True requires evaluation mode")
        cached_base = circuit_rail_embeddings if cache_initial_state else None

        chunk_size = (
            self.config.query_chunk_size
            if query_chunk_size is None
            else int(query_chunk_size)
        )
        if chunk_size <= 0:
            raise ValueError("query_chunk_size must be positive")
        outputs: list[RecurrentOutput] = []
        for start in range(0, pattern.shape[1], chunk_size):
            stop = min(start + chunk_size, pattern.shape[1])
            outputs.append(
                self._forward_chunk(
                    lifted,
                    base_statistics,
                    cached_base,
                    pattern[:, start:stop],
                    mask[:, start:stop],
                    circuit_only,
                    include_operator_states,
                )
            )
        if not outputs:
            raise ValueError("pattern query dimension must be non-empty")
        output = self._concatenate_outputs(outputs, include_operator_states)
        if return_debug or include_operator_states:
            return output
        return output.log10_probability

    def forward(
        self,
        adjacency: torch.Tensor,
        pattern: torch.Tensor,
        query_mask: torch.Tensor | None = None,
        *,
        query_chunk_size: int | None = None,
        cache_initial_state: bool | None = None,
        return_debug: bool = False,
        include_operator_states: bool = False,
    ) -> torch.Tensor | RecurrentOutput:
        return self.forward_operator(
            self.adjacency_to_operator(adjacency),
            pattern,
            query_mask,
            query_chunk_size=query_chunk_size,
            cache_initial_state=cache_initial_state,
            return_debug=return_debug,
            include_operator_states=include_operator_states,
        )


__all__ = [
    "RecurrentModel",
    "RecurrentConfig",
    "RecurrentOutput",
]
