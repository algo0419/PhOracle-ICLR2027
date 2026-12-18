from dataclasses import replace
import pytest
import torch
from phoracle.models.readout import (
    ProductReadoutModel,
    ProductReadoutConfig,
    ProductReadoutOutput,
)
from phoracle.models.recurrent import RecurrentModel, RecurrentConfig


def small_config(**overrides: object) -> ProductReadoutConfig:
    values: dict[str, object] = {
        "rail_count": 3,
        "modes_per_rail": 2,
        "operator_channels": 5,
        "product_channels": 4,
        "recurrence_steps": 2,
        "controller_width": 32,
        "controller_heads": 4,
        "controller_layers": 1,
        "controller_ffn": 64,
        "state_hidden": 64,
        "readout_hidden": 48,
        "dropout": 0.0,
        "query_chunk_size": 2,
        "recurrent_gradient_checkpointing": False,
    }
    values.update(overrides)
    return ProductReadoutConfig.from_dict(values)


def random_complex(
    *shape: int,
    generator: torch.Generator,
    scale: float = 1.0,
) -> torch.Tensor:
    return scale * torch.complex(
        torch.randn(*shape, generator=generator),
        torch.randn(*shape, generator=generator),
    )


def random_operator(
    config: ProductReadoutConfig,
    batch: int = 1,
) -> torch.Tensor:
    generator = torch.Generator().manual_seed(724)
    return random_complex(
        batch,
        config.rail_count,
        config.rail_count,
        2 * config.modes_per_rail,
        2 * config.modes_per_rail,
        generator=generator,
        scale=0.05,
    )


def patterns() -> torch.Tensor:
    return torch.tensor(
        [[[1, 1, 0], [2, 0, 2], [0, 1, 1]]],
        dtype=torch.long,
    )


def local_haar_action(
    config: ProductReadoutConfig,
) -> torch.Tensor:
    generator = torch.Generator().manual_seed(812)
    doubled: list[torch.Tensor] = []
    for _rail in range(config.rail_count):
        matrix = random_complex(
            config.modes_per_rail,
            config.modes_per_rail,
            generator=generator,
        )
        unitary, triangular = torch.linalg.qr(matrix)
        phases = torch.diagonal(triangular)
        phases = phases / phases.abs().clamp_min(1.0e-12)
        unitary = unitary * phases.conj()
        action = torch.zeros(
            2 * config.modes_per_rail,
            2 * config.modes_per_rail,
            dtype=torch.complex64,
        )
        action[: config.modes_per_rail, : config.modes_per_rail] = unitary
        action[config.modes_per_rail :, config.modes_per_rail :] = unitary.conj()
        doubled.append(action)
    return torch.stack(doubled)


def gauge_transform(
    operator: torch.Tensor,
    action: torch.Tensor,
) -> torch.Tensor:
    return torch.einsum(
        "rik,brskl,sjl->brsij",
        action,
        operator,
        action.conj(),
    )


def test_readout_dimensions_and_query_encoding() -> None:
    config = small_config()
    model = ProductReadoutModel(config)

    assert model.product_feature_dimension == 56
    assert not hasattr(model, "product_readout_projection")
    assert not hasattr(model, "readout_fusion_norm")
    first = model.readout.network[0]
    middle = model.readout.network[3]
    final = model.readout.network[6]
    assert isinstance(first, torch.nn.Linear)
    assert isinstance(middle, torch.nn.Linear)
    assert isinstance(final, torch.nn.Linear)
    assert (first.in_features, first.out_features) == (32 + 56, 48)
    assert (middle.in_features, middle.out_features) == (48, 48)
    assert (final.in_features, final.out_features) == (48, 2)

    local, global_features = model._query_features(patterns())
    assert local.shape == (1, 3, config.rail_count, 4)
    assert global_features.shape == (1, 3, 4)
    query_tokens, query_pool = model._encode_query(local, global_features)
    assert query_tokens.shape == (1, 3, config.rail_count + 1, 32)
    assert query_pool.shape == (1, 3, 32)


def test_readout_model_preserves_shared_initialization() -> None:
    readout_config = small_config()
    recurrent_config = RecurrentConfig.from_dict(
        {
            key: value
            for key, value in readout_config.to_dict().items()
            if key != "readout_hidden"
        }
    )
    torch.manual_seed(514)
    recurrent_model = RecurrentModel(recurrent_config)
    torch.manual_seed(514)
    readout_model = ProductReadoutModel(readout_config)

    recurrent_state = {
        name: value
        for name, value in recurrent_model.state_dict().items()
        if not name.startswith(
            ("product_readout_projection.", "readout_fusion_norm.", "readout.")
        )
    }
    readout_state = {
        name: value
        for name, value in readout_model.state_dict().items()
        if not name.startswith("readout.")
    }
    assert readout_state.keys() == recurrent_state.keys()
    for name in recurrent_state:
        torch.testing.assert_close(readout_state[name], recurrent_state[name])


def test_product_features_remove_only_common_positive_scale() -> None:
    torch.manual_seed(991)
    config = small_config(epsilon=1.0e-12)
    model = ProductReadoutModel(config).eval()
    operator = random_operator(config)
    state = model.lift_operator(operator).unsqueeze(1)
    statistics = model.operator_statistics(state)
    rail_state = model.controller.project_state(statistics.rail_features)
    local, global_features = model._query_features(patterns()[:, :1])
    query_tokens, _ = model._encode_query(local, global_features)
    global_token, rail_tokens = model.controller.forward_embeddings(
        rail_state,
        query_tokens,
        0,
    )
    products, _ = model.operator_cell._products(statistics.normalized, rail_tokens)

    reference = model._product_features(statistics, products)
    scaled = model._product_features(statistics, 7.0 * products)
    torch.testing.assert_close(scaled, reference, rtol=2.0e-5, atol=2.0e-6)

    relative = products.clone()
    relative[:, :, 0] *= 2.0
    changed = model._product_features(statistics, relative)
    assert not torch.allclose(changed, reference, rtol=1.0e-5, atol=1.0e-6)


def test_forward_backward_and_final_depth_are_active() -> None:
    torch.manual_seed(1771)
    config = small_config()
    model = ProductReadoutModel(config).eval()
    operator = random_operator(config).requires_grad_(True)
    pattern = patterns().clone()
    pattern[0, 2] = -99
    mask = torch.tensor([[True, True, False]])

    output = model.forward_operator(
        operator,
        pattern,
        mask,
        return_debug=True,
        include_operator_states=True,
    )
    assert isinstance(output, ProductReadoutOutput)
    assert output.log10_probability.shape == (1, 3)
    assert output.depth_corrections.shape == (1, 3, config.recurrence_steps)
    assert output.operator_states is not None
    assert len(output.operator_states) == config.recurrence_steps + 1
    torch.testing.assert_close(
        output.log10_probability,
        output.query_only + output.circuit_only + output.interaction,
    )
    assert output.log10_probability[0, 2].item() == 0.0

    output.log10_probability[mask].square().sum().backward()
    assert operator.grad is not None
    assert torch.isfinite(operator.grad.real).all()
    parameters = dict(model.named_parameters())
    for name in (
        "local_query_projection.network.0.weight",
        "global_query_projection.network.0.weight",
        "operator_cell.rail_gate_projection.weight",
        "operator_cell.left_real",
        "readout.network.0.weight",
        "readout.network.3.weight",
    ):
        gradient = parameters[name].grad
        assert gradient is not None, name
        assert torch.isfinite(gradient).all(), name
        assert gradient.abs().sum().item() > 0.0, name

    depth_gradient = model.controller.depth_embedding.grad
    assert depth_gradient is not None
    assert torch.isfinite(depth_gradient).all()
    assert torch.all(depth_gradient.abs().sum(dim=-1) > 0.0)


def test_global_token_and_products_have_separate_readout_coordinates() -> None:
    torch.manual_seed(118)
    config = small_config()
    model = ProductReadoutModel(config).eval()
    operator = random_operator(config)
    state = model.lift_operator(operator).unsqueeze(1)
    statistics = model.operator_statistics(state)
    products = torch.randn(
        1,
        1,
        config.product_channels,
        config.rail_count,
        config.rail_count,
        model.rail_dimension,
        model.rail_dimension,
        dtype=torch.complex64,
    )
    global_token = torch.randn(1, 1, config.controller_width)

    with torch.no_grad():
        reference = model._depth_readout(global_token, statistics, products)
        changed_global = model._depth_readout(
            global_token + 0.3,
            statistics,
            products,
        )
        changed_product = model._depth_readout(
            global_token,
            statistics,
            products.index_select(-1, torch.arange(model.rail_dimension - 1, -1, -1)),
        )
    assert not torch.allclose(reference, changed_global)
    assert not torch.allclose(reference, changed_product)


def test_local_gauge_permutation_and_chunk_invariance() -> None:
    torch.manual_seed(177)
    config = small_config()
    model = ProductReadoutModel(config).eval()
    operator = random_operator(config)
    pattern = patterns()

    with torch.no_grad():
        reference = model.forward_operator(operator, pattern, query_chunk_size=3)
        chunked = model.forward_operator(operator, pattern, query_chunk_size=1)
        action = local_haar_action(config)
        gauged = model.forward_operator(gauge_transform(operator, action), pattern)
        permutation = torch.tensor([2, 0, 1])
        permuted = model.forward_operator(
            operator[:, permutation][:, :, permutation],
            pattern[..., permutation],
        )
    torch.testing.assert_close(chunked, reference)
    torch.testing.assert_close(gauged, reference, rtol=3.0e-5, atol=3.0e-6)
    torch.testing.assert_close(permuted, reference, rtol=3.0e-5, atol=3.0e-6)


def test_gradient_checkpointing_matches_plain() -> None:
    torch.manual_seed(992)
    plain_config = small_config(
        dropout=0.1,
        recurrent_gradient_checkpointing=False,
    )
    checkpoint_config = replace(
        plain_config,
        recurrent_gradient_checkpointing=True,
    )
    plain = ProductReadoutModel(plain_config).train()
    checkpointed = ProductReadoutModel(checkpoint_config).train()
    checkpointed.load_state_dict(plain.state_dict())
    operator = random_operator(plain_config)
    pattern = patterns()

    torch.manual_seed(993)
    plain_output = plain.forward_operator(operator, pattern, cache_initial_state=False)
    torch.manual_seed(993)
    checkpoint_output = checkpointed.forward_operator(
        operator,
        pattern,
        cache_initial_state=False,
    )
    torch.testing.assert_close(checkpoint_output, plain_output)

    plain_output.square().sum().backward()
    checkpoint_output.square().sum().backward()
    for (plain_name, plain_parameter), (checkpoint_name, checkpoint_parameter) in zip(
        plain.named_parameters(),
        checkpointed.named_parameters(),
        strict=True,
    ):
        assert plain_name == checkpoint_name
        assert plain_parameter.grad is not None, plain_name
        assert checkpoint_parameter.grad is not None, checkpoint_name
        torch.testing.assert_close(
            checkpoint_parameter.grad,
            plain_parameter.grad,
            rtol=3.0e-5,
            atol=3.0e-6,
        )
