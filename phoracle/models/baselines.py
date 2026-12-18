"""Neural baselines for adjacency-conditioned probability regression."""
from __future__ import annotations
from dataclasses import asdict, dataclass
import math
from typing import Any, Mapping, TypeAlias
import torch
from torch import nn


def _positive_integer(name: str, value: int) -> None:
    if int(value) <= 0:
        raise ValueError(f"{name} must be positive")


def _validate_common(config: Any) -> None:
    for name in (
        "rail_count",
        "modes_per_rail",
        "max_total_photons",
        "count_embedding_dim",
        "query_rail_width",
        "query_hidden",
        "query_chunk_size",
    ):
        _positive_integer(name, int(getattr(config, name)))
    if not 0.0 <= float(config.dropout) < 1.0:
        raise ValueError("dropout must lie in [0, 1)")


def _deserialize_intercepts(payload: Mapping[str, Any]) -> dict[str, Any]:
    values = dict(payload)
    intercepts = values.get("photon_total_intercepts")
    if intercepts is not None:
        values["photon_total_intercepts"] = {
            int(total): float(value) for total, value in dict(intercepts).items()
        }
    return values


def _serialize_config(config: Any) -> dict[str, Any]:
    values = asdict(config)
    intercepts = values.get("photon_total_intercepts")
    if intercepts is not None:
        values["photon_total_intercepts"] = {
            str(total): float(value) for total, value in sorted(intercepts.items())
        }
    return values


@dataclass(frozen=True)
class AdjacencyCNNBaselineConfig:
    kind: str = "adjacency_cnn"
    rail_count: int = 9
    modes_per_rail: int = 4
    max_total_photons: int = 12
    channels: tuple[int, ...] = (48, 96, 192, 256)
    circuit_width: int = 512
    count_embedding_dim: int = 64
    query_rail_width: int = 64
    query_hidden: int = 640
    query_width: int = 384
    fusion_hidden: int = 768
    fusion_bottleneck: int = 384
    dropout: float = 0.05
    query_chunk_size: int = 96
    photon_total_intercepts: dict[int, float] | None = None

    def __post_init__(self) -> None:
        if self.kind != "adjacency_cnn":
            raise ValueError(f"wrong CNN baseline kind: {self.kind}")
        _validate_common(self)
        if len(self.channels) < 2:
            raise ValueError("CNN baseline needs at least two channel stages")
        for index, width in enumerate(self.channels):
            _positive_integer(f"channels[{index}]", int(width))
            if int(width) % 8:
                raise ValueError("CNN channel widths must be divisible by 8")
        for name in (
            "circuit_width",
            "query_width",
            "fusion_hidden",
            "fusion_bottleneck",
        ):
            _positive_integer(name, int(getattr(self, name)))

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "AdjacencyCNNBaselineConfig":
        values = _deserialize_intercepts(payload)
        if "channels" in values:
            values["channels"] = tuple(int(value) for value in values["channels"])
        return cls(**values)

    def to_dict(self) -> dict[str, Any]:
        return _serialize_config(self)


@dataclass(frozen=True)
class BlockTransformerBaselineConfig:
    kind: str = "block_transformer"
    rail_count: int = 9
    modes_per_rail: int = 4
    max_total_photons: int = 12
    width: int = 320
    heads: int = 8
    circuit_layers: int = 2
    cross_layers: int = 2
    ffn_width: int = 1280
    count_embedding_dim: int = 64
    query_rail_width: int = 64
    query_hidden: int = 640
    dropout: float = 0.05
    query_chunk_size: int = 96
    photon_total_intercepts: dict[int, float] | None = None

    def __post_init__(self) -> None:
        if self.kind != "block_transformer":
            raise ValueError(f"wrong block Transformer kind: {self.kind}")
        _validate_common(self)
        for name in ("width", "heads", "circuit_layers", "cross_layers", "ffn_width"):
            _positive_integer(name, int(getattr(self, name)))
        if self.width % self.heads:
            raise ValueError("Transformer width must be divisible by heads")

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "BlockTransformerBaselineConfig":
        return cls(**_deserialize_intercepts(payload))

    def to_dict(self) -> dict[str, Any]:
        return _serialize_config(self)


@dataclass(frozen=True)
class QuerySpatialCNNBaselineV2Config(AdjacencyCNNBaselineConfig):
    """Position-preserving, query-conditioned generic CNN baseline."""

    kind: str = "query_spatial_cnn_v2"
    architecture_version: int = 2
    spatial_blocks: int = 2

    def __post_init__(self) -> None:
        if self.kind != "query_spatial_cnn_v2" or self.architecture_version != 2:
            raise ValueError("wrong query-spatial CNN v2 architecture identity")
        _validate_common(self)
        if len(self.channels) < 2:
            raise ValueError("CNN v2 needs at least two channel widths")
        for index, width in enumerate(self.channels):
            _positive_integer(f"channels[{index}]", int(width))
            if int(width) % 8:
                raise ValueError("CNN v2 channel widths must be divisible by 8")
        for name in (
            "circuit_width",
            "query_width",
            "fusion_hidden",
            "fusion_bottleneck",
            "spatial_blocks",
        ):
            _positive_integer(name, int(getattr(self, name)))
    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "QuerySpatialCNNBaselineV2Config":
        values = _deserialize_intercepts(payload)
        if "channels" in values:
            values["channels"] = tuple(int(value) for value in values["channels"])
        return cls(**values)


@dataclass(frozen=True)
class AmplitudeBlockTransformerBaselineV2Config(BlockTransformerBaselineConfig):
    """Generic block Transformer with explicit local/global scale channels."""

    kind: str = "amplitude_block_transformer_v2"
    query_hidden: int = 608
    architecture_version: int = 2
    amplitude_hidden: int = 16
    epsilon: float = 1.0e-8

    def __post_init__(self) -> None:
        if (
            self.kind != "amplitude_block_transformer_v2"
            or self.architecture_version != 2
        ):
            raise ValueError("wrong amplitude Transformer v2 architecture identity")
        _validate_common(self)
        for name in (
            "width",
            "heads",
            "circuit_layers",
            "cross_layers",
            "ffn_width",
            "amplitude_hidden",
        ):
            _positive_integer(name, int(getattr(self, name)))
        if self.width % self.heads:
            raise ValueError("Transformer width must be divisible by heads")
        if self.epsilon <= 0.0:
            raise ValueError("epsilon must be positive")

    @classmethod
    def from_dict(
        cls, payload: Mapping[str, Any]
    ) -> "AmplitudeBlockTransformerBaselineV2Config":
        return cls(**_deserialize_intercepts(payload))


@dataclass(frozen=True)
class FlatResMLPBaselineConfig:
    """Settings for a query-conditioned residual MLP on the flattened adjacency."""

    kind: str = "flat_resmlp_v1"
    architecture_version: int = 1
    rail_count: int = 9
    modes_per_rail: int = 4
    max_total_photons: int = 12
    circuit_width: int = 400
    residual_hidden: int = 800
    residual_blocks: int = 3
    film_hidden: int = 96
    scale_hidden: int = 32
    count_embedding_dim: int = 64
    query_rail_width: int = 64
    query_hidden: int = 640
    query_width: int = 384
    readout_hidden: int = 512
    dropout: float = 0.05
    query_chunk_size: int = 96
    epsilon: float = 1.0e-8
    photon_total_intercepts: dict[int, float] | None = None

    def __post_init__(self) -> None:
        if self.kind != "flat_resmlp_v1" or self.architecture_version != 1:
            raise ValueError("wrong flat ResMLP v1 architecture identity")
        _validate_common(self)
        for name in (
            "circuit_width",
            "residual_hidden",
            "residual_blocks",
            "film_hidden",
            "scale_hidden",
            "query_width",
            "readout_hidden",
        ):
            _positive_integer(name, int(getattr(self, name)))
        if self.epsilon <= 0.0:
            raise ValueError("epsilon must be positive")

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "FlatResMLPBaselineConfig":
        return cls(**_deserialize_intercepts(payload))

    def to_dict(self) -> dict[str, Any]:
        return _serialize_config(self)


@dataclass(frozen=True)
class PaperAblationBaselineConfig:
    """Settings for query-only and additive circuit--query baselines."""

    kind: str = "query_only"
    architecture_version: int = 1
    rail_count: int = 9
    modes_per_rail: int = 4
    max_total_photons: int = 12
    token_dim: int = 64
    block_hidden: int = 256
    circuit_hidden: int = 512
    count_embedding_dim: int = 64
    query_rail_width: int = 64
    query_hidden: int = 640
    query_width: int = 384
    dropout: float = 0.05
    query_chunk_size: int = 96
    photon_total_intercepts: dict[int, float] | None = None

    def __post_init__(self) -> None:
        if self.kind not in {"query_only", "additive_circuit_query"}:
            raise ValueError(f"wrong paper ablation kind: {self.kind}")
        if self.architecture_version != 1:
            raise ValueError("paper ablation architecture_version must be one")
        _validate_common(self)
        for name in (
            "token_dim",
            "block_hidden",
            "circuit_hidden",
            "query_width",
        ):
            _positive_integer(name, int(getattr(self, name)))

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "PaperAblationBaselineConfig":
        return cls(**_deserialize_intercepts(payload))

    def to_dict(self) -> dict[str, Any]:
        return _serialize_config(self)


GenericBaselineConfig: TypeAlias = (
    QuerySpatialCNNBaselineV2Config
    | AmplitudeBlockTransformerBaselineV2Config
    | FlatResMLPBaselineConfig
    | PaperAblationBaselineConfig
)


def baseline_config_from_dict(payload: Mapping[str, Any]) -> GenericBaselineConfig:
    kind = str(payload.get("kind", ""))
    if kind == "query_spatial_cnn_v2":
        return QuerySpatialCNNBaselineV2Config.from_dict(payload)
    if kind == "amplitude_block_transformer_v2":
        return AmplitudeBlockTransformerBaselineV2Config.from_dict(payload)
    if kind == "flat_resmlp_v1":
        return FlatResMLPBaselineConfig.from_dict(payload)
    if kind in {"query_only", "additive_circuit_query"}:
        return PaperAblationBaselineConfig.from_dict(payload)
    raise ValueError(f"unknown generic baseline kind: {kind!r}")


@dataclass
class GenericBaselineOutput:
    log10_probability: torch.Tensor
    intercept: torch.Tensor
    query_only: torch.Tensor
    circuit_only: torch.Tensor
    interaction: torch.Tensor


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


class _PatternEncoder(nn.Module):
    """Encode the ordered nine-rail count vector."""

    def __init__(
        self,
        config: GenericBaselineConfig,
        output_width: int,
        *,
        hidden_width: int | None = None,
    ) -> None:
        super().__init__()
        self.rail_count = config.rail_count
        self.max_total_photons = config.max_total_photons
        self.count_embedding = nn.Embedding(
            config.max_total_photons + 1, config.count_embedding_dim
        )
        self.rail_position = nn.Parameter(
            torch.zeros(config.rail_count, config.query_rail_width)
        )
        nn.init.normal_(self.rail_position, std=0.02)
        self.local_projection = _MLP(
            config.count_embedding_dim + 4,
            2 * config.query_rail_width,
            config.query_rail_width,
            config.dropout,
        )
        flat_width = config.rail_count * config.query_rail_width + 4
        self.global_projection = _MLP(
            flat_width,
            int(hidden_width or config.query_hidden),
            output_width,
            config.dropout,
        )

    def encode_features(
        self, pattern: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if pattern.ndim != 3 or pattern.shape[-1] != self.rail_count:
            raise ValueError(
                f"pattern must have shape [B,Q,{self.rail_count}]"
            )
        if torch.is_floating_point(pattern) or torch.is_complex(pattern):
            raise TypeError("occupation pattern must have an integer dtype")
        count = pattern.to(dtype=torch.long)
        if bool((count < 0).any()) or bool((count > self.max_total_photons).any()):
            raise ValueError("unmasked occupation counts are out of range")
        total = count.sum(dim=-1)
        total_safe = total.clamp_min(1).to(self.count_embedding.weight.dtype)
        count_float = count.to(self.count_embedding.weight.dtype)
        local_scalars = torch.stack(
            (
                count_float / self.max_total_photons,
                count_float / total_safe.unsqueeze(-1),
                (count > 0).to(count_float.dtype),
                (count > 1).to(count_float.dtype),
            ),
            dim=-1,
        )
        local = torch.cat((self.count_embedding(count), local_scalars), dim=-1)
        local = self.local_projection(local) + self.rail_position
        global_features = torch.stack(
            (
                total.to(count_float.dtype) / self.max_total_photons,
                (count > 0).sum(dim=-1).to(count_float.dtype) / self.rail_count,
                (count > 1).sum(dim=-1).to(count_float.dtype) / self.rail_count,
                count.max(dim=-1).values.to(count_float.dtype)
                / self.max_total_photons,
            ),
            dim=-1,
        )
        return local, global_features

    def forward(self, pattern: torch.Tensor) -> torch.Tensor:
        local, global_features = self.encode_features(pattern)
        return self.global_projection(
            torch.cat((local.flatten(-2), global_features), dim=-1)
        )


def _rail_pair_blocks(
    adjacency: torch.Tensor, rail_count: int, modes_per_rail: int
) -> torch.Tensor:
    """Losslessly reshape sector-major adjacency into ordered rail-pair blocks."""

    batch = adjacency.shape[0]
    expected = 2 * rail_count * modes_per_rail
    if adjacency.shape[-3:] != (expected, expected, 2):
        raise ValueError(
            f"adjacency must end in ({expected},{expected},2)"
        )
    return (
        adjacency.reshape(
            batch,
            2,
            rail_count,
            modes_per_rail,
            2,
            rail_count,
            modes_per_rail,
            2,
        )
        .permute(0, 2, 5, 1, 3, 4, 6, 7)
        .contiguous()
        .reshape(batch, rail_count, rail_count, -1)
    )


class _PaperAblationBackbone(nn.Module):
    """Query-only and additive controls with no circuit--query interaction."""

    def __init__(self, config: PaperAblationBaselineConfig) -> None:
        super().__init__()
        self.config = config
        self.query_encoder = _PatternEncoder(config, config.query_width)
        self.query_only_head = _MLP(
            config.query_width,
            config.query_hidden,
            1,
            config.dropout,
            zero_last=True,
        )
        if config.kind == "additive_circuit_query":
            block_width = 8 * config.modes_per_rail**2
            self.block_encoder: nn.Module | None = _MLP(
                block_width,
                config.block_hidden,
                config.token_dim,
                config.dropout,
            )
            self.circuit_encoder: nn.Module | None = _MLP(
                config.rail_count**2 * config.token_dim,
                config.circuit_hidden,
                config.circuit_hidden,
                config.dropout,
            )
            self.circuit_only_head: nn.Module | None = _MLP(
                config.circuit_hidden,
                config.circuit_hidden,
                1,
                config.dropout,
                zero_last=True,
            )
        else:
            self.block_encoder = None
            self.circuit_encoder = None
            self.circuit_only_head = None

    def encode_circuit(self, adjacency: torch.Tensor) -> torch.Tensor:
        if self.config.kind == "query_only":
            return adjacency.new_zeros((adjacency.shape[0], 1))
        assert self.block_encoder is not None
        assert self.circuit_encoder is not None
        blocks = _rail_pair_blocks(
            adjacency, self.config.rail_count, self.config.modes_per_rail
        )
        tokens = self.block_encoder(blocks)
        return self.circuit_encoder(tokens.flatten(1))

    def predict_chunk(
        self, circuit: torch.Tensor, pattern: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        query = self.query_encoder(pattern)
        query_only = self.query_only_head(query).squeeze(-1)
        if self.config.kind == "additive_circuit_query":
            assert self.circuit_only_head is not None
            circuit_only = self.circuit_only_head(circuit).expand(
                -1, pattern.shape[1]
            )
        else:
            circuit_only = torch.zeros_like(query_only)
        return query_only, circuit_only, torch.zeros_like(query_only)


class _ResidualConvBlock(nn.Module):
    def __init__(self, channels: int, dropout: float) -> None:
        super().__init__()
        groups = min(8, channels)
        self.network = nn.Sequential(
            nn.GroupNorm(groups, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, channels),
            nn.GELU(),
            nn.Dropout2d(dropout),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return values + self.network(values)


class _CrossAttentionBlock(nn.Module):
    """Cross-attention without query-query communication."""

    def __init__(self, config: BlockTransformerBaselineConfig) -> None:
        super().__init__()
        self.query_norm = nn.LayerNorm(config.width)
        self.memory_norm = nn.LayerNorm(config.width)
        self.cross_attention = nn.MultiheadAttention(
            config.width,
            config.heads,
            dropout=config.dropout,
            batch_first=True,
        )
        self.output_norm = nn.LayerNorm(config.width)
        self.feed_forward = nn.Sequential(
            nn.Linear(config.width, config.ffn_width),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.ffn_width, config.width),
            nn.Dropout(config.dropout),
        )

    def forward(self, query: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        normalized_query = self.query_norm(query)
        normalized_memory = self.memory_norm(memory)
        attended, _ = self.cross_attention(
            normalized_query,
            normalized_memory,
            normalized_memory,
            need_weights=False,
        )
        query = query + attended
        return query + self.feed_forward(self.output_norm(query))


class _BlockTransformer(nn.Module):
    def __init__(self, config: BlockTransformerBaselineConfig) -> None:
        super().__init__()
        self.config = config
        block_dim = 2 * config.modes_per_rail
        block_input = 2 * block_dim * block_dim
        self.block_projection = nn.Sequential(
            nn.LayerNorm(block_input),
            nn.Linear(block_input, config.width),
        )
        self.row_position = nn.Parameter(
            torch.zeros(config.rail_count, config.width)
        )
        self.column_position = nn.Parameter(
            torch.zeros(config.rail_count, config.width)
        )
        self.global_token = nn.Parameter(torch.zeros(1, 1, config.width))
        nn.init.normal_(self.row_position, std=0.02)
        nn.init.normal_(self.column_position, std=0.02)
        nn.init.normal_(self.global_token, std=0.02)
        self.circuit_encoder = nn.ModuleList(
            nn.TransformerEncoderLayer(
                d_model=config.width,
                nhead=config.heads,
                dim_feedforward=config.ffn_width,
                dropout=config.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(config.circuit_layers)
        )
        self.circuit_norm = nn.LayerNorm(config.width)
        self.query_encoder = _PatternEncoder(config, config.width)
        self.cross_layers = nn.ModuleList(
            _CrossAttentionBlock(config) for _ in range(config.cross_layers)
        )
        self.query_only_head = _MLP(
            config.width, config.width, 1, config.dropout, zero_last=True
        )
        self.circuit_only_head = _MLP(
            config.width, config.width, 1, config.dropout, zero_last=True
        )
        self.interaction_head = _MLP(
            config.width, 2 * config.width, 1, config.dropout, zero_last=True
        )

    def _block_tokens(self, adjacency: torch.Tensor) -> torch.Tensor:
        rails = self.config.rail_count
        modes = self.config.modes_per_rail
        # Reshape the sector-major adjacency into ordered rail-pair tokens.
        blocks = _rail_pair_blocks(adjacency, rails, modes)
        tokens = self.block_projection(blocks)
        tokens = (
            tokens
            + self.row_position[:, None, :]
            + self.column_position[None, :, :]
        )
        return tokens.flatten(1, 2)

    def encode_circuit(self, adjacency: torch.Tensor) -> torch.Tensor:
        blocks = self._block_tokens(adjacency)
        global_token = self.global_token.expand(adjacency.shape[0], -1, -1)
        memory = torch.cat((global_token, blocks), dim=1)
        for layer in self.circuit_encoder:
            memory = layer(memory)
        return self.circuit_norm(memory)

    def predict_chunk(
        self, memory: torch.Tensor, pattern: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        original_query = self.query_encoder(pattern)
        query = original_query
        for layer in self.cross_layers:
            query = layer(query, memory)
        query_only = self.query_only_head(original_query).squeeze(-1)
        circuit_only = self.circuit_only_head(memory[:, 0]).expand(
            -1, pattern.shape[1]
        )
        interaction = self.interaction_head(query).squeeze(-1)
        return query_only, circuit_only, interaction


class _QuerySpatialCNNV2(nn.Module):
    """Generic CNN on the ordered 9x9 rail-pair grid.

    The query creates row/column pair context before the 81 spatial features
    are pooled.
    """

    def __init__(self, config: QuerySpatialCNNBaselineV2Config) -> None:
        super().__init__()
        self.config = config
        block_dim = 2 * config.modes_per_rail
        block_input = 2 * block_dim * block_dim
        spatial_width = config.channels[-1]
        projection: list[nn.Module] = []
        incoming = block_input
        for outgoing in config.channels:
            projection.extend((nn.Linear(incoming, outgoing), nn.GELU()))
            incoming = outgoing
        self.block_projection = nn.Sequential(*projection)
        self.row_position = nn.Parameter(
            torch.zeros(config.rail_count, spatial_width)
        )
        self.column_position = nn.Parameter(
            torch.zeros(config.rail_count, spatial_width)
        )
        nn.init.normal_(self.row_position, std=0.02)
        nn.init.normal_(self.column_position, std=0.02)
        self.spatial_network = nn.Sequential(
            *(
                _ResidualConvBlock(spatial_width, config.dropout)
                for _ in range(config.spatial_blocks)
            )
        )
        self.query_encoder = _PatternEncoder(config, config.query_width)
        self.pair_query_projection = nn.Linear(
            2 * config.query_rail_width, spatial_width
        )
        self.global_query_projection = nn.Linear(
            config.query_width, spatial_width
        )
        self.pool_feature_projection = nn.Linear(spatial_width, spatial_width)
        # A shared scalar bias cancels exactly inside softmax, so omit it.
        self.pool_score = nn.Linear(spatial_width, 1, bias=False)
        self.circuit_pool_score = nn.Linear(spatial_width, 1, bias=False)
        self.circuit_projection = nn.Sequential(
            nn.Linear(spatial_width, config.circuit_width),
            nn.GELU(),
        )
        self.query_only_head = _MLP(
            config.query_width,
            config.query_width,
            1,
            config.dropout,
            zero_last=True,
        )
        self.circuit_only_head = _MLP(
            config.circuit_width,
            config.circuit_width,
            1,
            config.dropout,
            zero_last=True,
        )
        self.fusion = nn.Sequential(
            nn.Linear(
                spatial_width + config.query_width, config.fusion_hidden
            ),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.fusion_hidden, config.fusion_hidden),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.fusion_hidden, config.fusion_bottleneck),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.fusion_bottleneck, 1),
        )
        nn.init.normal_(self.fusion[-1].weight, std=1.0e-3)
        nn.init.zeros_(self.fusion[-1].bias)

    def encode_circuit(
        self, adjacency: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        blocks = _rail_pair_blocks(
            adjacency, self.config.rail_count, self.config.modes_per_rail
        )
        features = self.block_projection(blocks)
        features = (
            features
            + self.row_position[:, None, :]
            + self.column_position[None, :, :]
        )
        feature_map = features.permute(0, 3, 1, 2).contiguous()
        feature_map = self.spatial_network(feature_map)
        tokens = feature_map.flatten(2).transpose(1, 2).contiguous()
        circuit_weights = torch.softmax(
            self.circuit_pool_score(tokens).squeeze(-1), dim=-1
        )
        circuit_summary = torch.einsum("bt,btw->bw", circuit_weights, tokens)
        return tokens, self.circuit_projection(circuit_summary)

    def _query_context(
        self, pattern: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        local, global_scalars = self.query_encoder.encode_features(pattern)
        global_query = self.query_encoder.global_projection(
            torch.cat((local.flatten(-2), global_scalars), dim=-1)
        )
        rows = local.unsqueeze(-2).expand(-1, -1, -1, self.config.rail_count, -1)
        columns = local.unsqueeze(-3).expand(
            -1, -1, self.config.rail_count, -1, -1
        )
        pair = self.pair_query_projection(
            torch.cat((rows, columns), dim=-1)
        ).flatten(-3, -2)
        return global_query, pair

    def pooling_weights(
        self, tokens: torch.Tensor, pattern: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Expose the pre-collapse query-conditioned spatial weights."""

        global_query, pair_query = self._query_context(pattern)
        hidden = torch.nn.functional.gelu(
            self.pool_feature_projection(tokens)[:, None, :, :]
            + pair_query
            + self.global_query_projection(global_query)[:, :, None, :]
        )
        weights = torch.softmax(self.pool_score(hidden).squeeze(-1), dim=-1)
        return weights, global_query, pair_query

    def predict_chunk(
        self,
        circuit: tuple[torch.Tensor, torch.Tensor],
        pattern: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tokens, circuit_summary = circuit
        weights, global_query, pair_query = self.pooling_weights(tokens, pattern)
        # Query context changes both what is selected and the values being
        # aggregated, while the raw circuit token remains on an identity path.
        conditioned_values = tokens[:, None, :, :] + 0.1 * torch.tanh(
            pair_query + self.global_query_projection(global_query)[:, :, None, :]
        )
        pooled = torch.einsum("bqt,bqtw->bqw", weights, conditioned_values)
        query_only = self.query_only_head(global_query).squeeze(-1)
        circuit_only = self.circuit_only_head(circuit_summary).expand(
            -1, pattern.shape[1]
        )
        interaction = self.fusion(
            torch.cat((pooled, global_query), dim=-1)
        ).squeeze(-1)
        return query_only, circuit_only, interaction


class _AmplitudeBlockTransformerV2(_BlockTransformer):
    """Block Transformer with local and global adjacency-scale features."""

    def __init__(self, config: AmplitudeBlockTransformerBaselineV2Config) -> None:
        super().__init__(config)
        self.config = config
        block_dim = 2 * config.modes_per_rail
        block_input = 2 * block_dim * block_dim
        # Project raw entries without rescaling them.
        self.block_projection = nn.Linear(block_input, config.width)
        self.block_scale_projection = _MLP(
            1,
            config.amplitude_hidden,
            config.width,
            config.dropout,
        )
        self.global_scale_projection = _MLP(
            1,
            config.amplitude_hidden,
            config.width,
            config.dropout,
        )
        self.query_encoder = _PatternEncoder(
            config,
            config.width,
            hidden_width=config.query_hidden,
        )

    def amplitude_features(
        self, adjacency: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return raw blocks plus explicit local and global log-RMS channels."""

        blocks = _rail_pair_blocks(
            adjacency, self.config.rail_count, self.config.modes_per_rail
        )
        block_log_rms = 0.5 * torch.log(
            blocks.square().mean(dim=-1) + self.config.epsilon
        )
        global_log_rms = 0.5 * torch.log(
            adjacency.square().mean(dim=(-3, -2, -1)) + self.config.epsilon
        )
        return blocks, block_log_rms, global_log_rms

    def _block_tokens_with_global_scale(
        self, adjacency: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        blocks, block_log_rms, global_log_rms = self.amplitude_features(adjacency)
        tokens = (
            self.block_projection(blocks)
            + self.block_scale_projection(block_log_rms.unsqueeze(-1))
            + self.row_position[:, None, :]
            + self.column_position[None, :, :]
        )
        return tokens.flatten(1, 2), global_log_rms

    def encode_circuit(self, adjacency: torch.Tensor) -> torch.Tensor:
        blocks, global_log_rms = self._block_tokens_with_global_scale(adjacency)
        global_token = (
            self.global_token.expand(adjacency.shape[0], -1, -1)
            + self.global_scale_projection(
                global_log_rms[:, None, None]
            )
        )
        memory = torch.cat((global_token, blocks), dim=1)
        for layer in self.circuit_encoder:
            memory = layer(memory)
        return self.circuit_norm(memory)


class _FiLMResidualMLPBlock(nn.Module):
    """One dense residual block modulated by the ordered query embedding."""

    def __init__(self, config: FlatResMLPBaselineConfig) -> None:
        super().__init__()
        width = config.circuit_width
        self.state_norm = nn.LayerNorm(width)
        self.residual = nn.Sequential(
            nn.Linear(width, config.residual_hidden),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.residual_hidden, width),
            nn.Dropout(config.dropout),
        )
        self.film = nn.Sequential(
            nn.Linear(config.query_width, config.film_hidden),
            nn.GELU(),
            nn.Linear(config.film_hidden, 2 * width),
        )
        self.residual_gate = nn.Parameter(torch.tensor(-1.5))
        # A small, nonzero residual initialization keeps every path connected
        # on the first optimizer step without overwhelming the dense input path.
        nn.init.normal_(self.residual[-2].weight, std=0.01)
        nn.init.zeros_(self.residual[-2].bias)

    def forward(self, state: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
        update = self.residual(self.state_norm(state))
        gamma, beta = self.film(query).chunk(2, dim=-1)
        update = update * (1.0 + 0.2 * torch.tanh(gamma))
        update = update + 0.2 * torch.tanh(beta)
        return state + torch.sigmoid(self.residual_gate) * update


class _FlatResMLP(nn.Module):
    """Residual MLP over the flattened adjacency and query embedding."""

    def __init__(self, config: FlatResMLPBaselineConfig) -> None:
        super().__init__()
        self.config = config
        side = 2 * config.rail_count * config.modes_per_rail
        flat_input = side * side * 2
        self.input_projection = nn.Linear(flat_input, config.circuit_width)
        self.scale_projection = _MLP(
            1,
            config.scale_hidden,
            config.circuit_width,
            config.dropout,
        )
        self.query_encoder = _PatternEncoder(config, config.query_width)
        self.initial_query_projection = nn.Linear(
            config.query_width, config.circuit_width
        )
        self.residual_trunk = nn.ModuleList(
            _FiLMResidualMLPBlock(config)
            for _ in range(config.residual_blocks)
        )
        self.query_only_head = _MLP(
            config.query_width,
            config.query_width,
            1,
            config.dropout,
            zero_last=True,
        )
        self.circuit_only_head = _MLP(
            config.circuit_width,
            config.circuit_width,
            1,
            config.dropout,
            zero_last=True,
        )
        self.interaction_head = _MLP(
            config.circuit_width,
            config.readout_hidden,
            1,
            config.dropout,
            zero_last=True,
        )

    def input_features(
        self, adjacency: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return every ordered scalar plus the explicit global log-RMS."""

        flat = adjacency.reshape(adjacency.shape[0], -1)
        log_rms = 0.5 * torch.log(
            flat.square().mean(dim=-1, keepdim=True) + self.config.epsilon
        )
        return flat, log_rms

    def encode_circuit(self, adjacency: torch.Tensor) -> torch.Tensor:
        flat, log_rms = self.input_features(adjacency)
        return torch.nn.functional.gelu(
            self.input_projection(flat) + self.scale_projection(log_rms)
        )

    def conditioned_states(
        self, circuit: torch.Tensor, pattern: torch.Tensor
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        """Return query-conditioned hidden states."""

        query = self.query_encoder(pattern)
        state = (
            circuit[:, None, :]
            + self.initial_query_projection(query)
        )
        states = [state]
        for block in self.residual_trunk:
            state = block(state, query)
            states.append(state)
        return query, tuple(states)

    def predict_chunk(
        self, circuit: torch.Tensor, pattern: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        query, states = self.conditioned_states(circuit, pattern)
        query_only = self.query_only_head(query).squeeze(-1)
        circuit_only = self.circuit_only_head(circuit).expand(
            -1, pattern.shape[1]
        )
        interaction = self.interaction_head(states[-1]).squeeze(-1)
        return query_only, circuit_only, interaction


class GenericAdjacencyBaseline(nn.Module):
    """Common interface for the baseline models."""

    def __init__(self, config: GenericBaselineConfig | Mapping[str, Any]) -> None:
        super().__init__()
        if not isinstance(
            config,
            (
                AdjacencyCNNBaselineConfig,
                BlockTransformerBaselineConfig,
                FlatResMLPBaselineConfig,
                PaperAblationBaselineConfig,
            ),
        ):
            config = baseline_config_from_dict(config)
        self.config = config
        if isinstance(config, PaperAblationBaselineConfig):
            self.backbone = _PaperAblationBackbone(config)
        elif isinstance(config, QuerySpatialCNNBaselineV2Config):
            self.backbone = _QuerySpatialCNNV2(config)
        elif isinstance(config, AmplitudeBlockTransformerBaselineV2Config):
            self.backbone = _AmplitudeBlockTransformerV2(config)
        elif isinstance(config, FlatResMLPBaselineConfig):
            self.backbone = _FlatResMLP(config)
        else:
            raise ValueError(f"Unsupported baseline configuration: {config.kind}")
        intercept = torch.zeros(config.max_total_photons + 1)
        self.register_buffer("photon_total_intercept", intercept, persistent=True)
        if config.photon_total_intercepts is not None:
            self.set_photon_total_intercepts(config.photon_total_intercepts)

    @property
    def total_dimension(self) -> int:
        return 2 * self.config.rail_count * self.config.modes_per_rail

    @property
    def model_kind(self) -> str:
        return self.config.kind

    def set_photon_total_intercepts(self, values: Mapping[int | str, float]) -> None:
        with torch.no_grad():
            for raw_total, raw_value in values.items():
                total = int(raw_total)
                value = float(raw_value)
                if not 0 <= total <= self.config.max_total_photons:
                    raise ValueError(f"photon-total intercept out of range: {total}")
                if not math.isfinite(value):
                    raise ValueError(f"non-finite intercept for N={total}")
                self.photon_total_intercept[total] = value

    def _validate_adjacency(self, adjacency: torch.Tensor) -> torch.Tensor:
        expected = self.total_dimension
        if adjacency.ndim != 4 or adjacency.shape[-1] != 2:
            raise ValueError("adjacency must have shape [B,D,D,2]")
        if adjacency.shape[-3:-1] != (expected, expected):
            raise ValueError(
                f"adjacency must end in ({expected},{expected},2)"
            )
        if adjacency.dtype not in (torch.float32, torch.float64):
            adjacency = adjacency.float()
        return adjacency

    def forward(
        self,
        adjacency: torch.Tensor,
        pattern: torch.Tensor,
        *,
        query_mask: torch.Tensor | None = None,
        query_chunk_size: int | None = None,
        return_debug: bool = False,
    ) -> torch.Tensor | GenericBaselineOutput:
        adjacency = self._validate_adjacency(adjacency)
        if pattern.ndim != 3 or pattern.shape[0] != adjacency.shape[0]:
            raise ValueError("pattern must have shape [B,Q,R]")
        if pattern.shape[-1] != self.config.rail_count:
            raise ValueError("pattern rail dimension disagrees with model config")
        if query_mask is None:
            query_mask = torch.ones(
                pattern.shape[:2], dtype=torch.bool, device=pattern.device
            )
        elif query_mask.shape != pattern.shape[:2] or query_mask.dtype != torch.bool:
            raise ValueError("query_mask must be bool [B,Q]")
        safe_pattern = torch.where(
            query_mask.unsqueeze(-1), pattern, torch.zeros_like(pattern)
        )
        size = int(query_chunk_size or self.config.query_chunk_size)
        if size <= 0:
            raise ValueError("query_chunk_size must be positive")
        circuit_state = self.backbone.encode_circuit(adjacency)
        predictions: list[torch.Tensor] = []
        intercepts: list[torch.Tensor] = []
        query_terms: list[torch.Tensor] = []
        circuit_terms: list[torch.Tensor] = []
        interactions: list[torch.Tensor] = []
        for start in range(0, pattern.shape[1], size):
            stop = min(start + size, pattern.shape[1])
            chunk = safe_pattern[:, start:stop]
            total = chunk.to(dtype=torch.long).sum(dim=-1)
            intercept = self.photon_total_intercept[total]
            query_only, circuit_only, interaction = self.backbone.predict_chunk(
                circuit_state, chunk
            )
            prediction = intercept + query_only + circuit_only + interaction
            mask = query_mask[:, start:stop]
            zero = torch.zeros_like(prediction)
            predictions.append(torch.where(mask, prediction, zero))
            intercepts.append(torch.where(mask, intercept, zero))
            query_terms.append(torch.where(mask, query_only, zero))
            circuit_terms.append(torch.where(mask, circuit_only, zero))
            interactions.append(torch.where(mask, interaction, zero))
        prediction = torch.cat(predictions, dim=1)
        if not return_debug:
            return prediction
        return GenericBaselineOutput(
            log10_probability=prediction,
            intercept=torch.cat(intercepts, dim=1),
            query_only=torch.cat(query_terms, dim=1),
            circuit_only=torch.cat(circuit_terms, dim=1),
            interaction=torch.cat(interactions, dim=1),
        )


def build_generic_baseline(
    config: GenericBaselineConfig | Mapping[str, Any]
) -> GenericAdjacencyBaseline:
    return GenericAdjacencyBaseline(config)
