"""PhOracle with configurable product readout and query conditioning.

The default uses normalized product features and query-conditioned recurrence.
The configuration also supports the readout and conditioning ablations.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
from torch.utils.checkpoint import checkpoint

from phoracle.models.layers import _blocks_to_dense
from phoracle.models.recurrent import (
    RecurrentOutput,
    _StateStatistics,
)
from phoracle.models.readout import (
    ProductReadoutModel,
    ProductReadoutConfig,
    _DepthReadout,
)


@dataclass(frozen=True)
class PhOracleConfig(ProductReadoutConfig):
    """PhOracle model and ablation settings."""

    product_readout_mode: str = "normalized"
    recurrence_query_conditioning: bool = True

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.product_readout_mode not in {
            "normalized",
            "raw",
            "global_only",
        }:
            raise ValueError(
                "product_readout_mode must be 'normalized', 'raw', or 'global_only'"
            )


PhOracleOutput = RecurrentOutput


class PhOracle(ProductReadoutModel):
    """PhOracle probability model."""

    def __init__(
        self,
        config: (PhOracleConfig | Mapping[str, Any] | None) = None,
    ) -> None:
        if config is None:
            config = PhOracleConfig()
        elif not isinstance(config, PhOracleConfig):
            config = PhOracleConfig.from_dict(config)
        super().__init__(config)
        self.config = config
        if config.product_readout_mode == "global_only":
            self.readout = _DepthReadout(
                config.controller_width,
                config.readout_hidden,
                2,
                config.dropout,
            )

    def _product_features(
        self,
        statistics: _StateStatistics,
        products: torch.Tensor,
    ) -> torch.Tensor:
        if self.config.product_readout_mode == "normalized":
            return super()._product_features(statistics, products)

        normalized_state = _blocks_to_dense(statistics.normalized)
        product_dense = _blocks_to_dense(products)
        dimension = normalized_state.shape[-1]
        normalization = float(dimension * dimension)
        product_state = (
            torch.einsum(
                "bqpij,bqcij->bqpc",
                product_dense,
                normalized_state.conj(),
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
        if self.config.product_readout_mode == "global_only":
            return self.readout(global_token)
        return super()._depth_readout(global_token, statistics, products)

    def _late_recurrent_step(
        self,
        state: torch.Tensor,
        current_normalized: torch.Tensor,
        current_rho: torch.Tensor,
        global_token: torch.Tensor,
        rail_tokens: torch.Tensor,
        query_embeddings: torch.Tensor,
        step: int,
    ) -> tuple[torch.Tensor, ...]:
        """Update with circuit-only gates, then query-condition the readout."""

        cell = self.operator_cell(
            state,
            current_normalized,
            current_rho,
            global_token,
            rail_tokens,
        )
        next_statistics = self.operator_statistics(cell.state)
        next_rail_state = self.controller.project_state(next_statistics.rail_features)

        # The recurrent controller is evaluated once per circuit and expanded
        # over queries.  This keeps the recurrent state exactly query
        # independent even when dropout is active during training.
        circuit_rail_state = next_rail_state[:, :1]
        zero_query = torch.zeros_like(query_embeddings[:, :1])
        circuit_global, circuit_rails = self.controller.forward_embeddings(
            circuit_rail_state,
            zero_query,
            step + 1,
        )
        queries = query_embeddings.shape[1]
        next_global = circuit_global.expand(-1, queries, -1)
        next_rails = circuit_rails.expand(-1, queries, -1, -1)

        readout_global, _ = self.controller.forward_embeddings(
            next_rail_state,
            query_embeddings,
            step + 1,
        )
        depth_readout = self._depth_readout(
            readout_global,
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
        if self.config.recurrence_query_conditioning:
            return super()._forward_chunk(
                lifted,
                base_statistics,
                cached_base_rail_embeddings,
                pattern,
                mask,
                circuit_only,
                include_operator_states,
            )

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

        circuit_global, circuit_rails = self.controller.forward_embeddings(
            rail_state[:, :1],
            torch.zeros_like(query_embeddings[:, :1]),
            0,
        )
        global_token = circuit_global.expand(-1, queries, -1)
        rail_tokens = circuit_rails.expand(-1, queries, -1, -1)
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
                return self._late_recurrent_step(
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
            mask.unsqueeze(-1), depth_weights, torch.zeros_like(depth_weights)
        )
        corrections = torch.where(
            mask.unsqueeze(-1), corrections, torch.zeros_like(corrections)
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


__all__ = [
    "PhOracle",
    "PhOracleConfig",
    "PhOracleOutput",
]
