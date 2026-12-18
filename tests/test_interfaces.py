import json
from pathlib import Path
import numpy as np
import torch
import phoracle
from phoracle.models import PhOracle, PhOracleConfig
from phoracle.physics.pnr import (
    compile_query_plan,
    evaluate_query_plan,
    prepare_query_plan,
)
from phoracle.optimization.unitary import (
    OptimizationSettings,
    optimize_dense_unitary_objective,
)
from phoracle.data.circuits import haar_unitary
from phoracle.data.queries import (
    build_query_pools,
    validate_query_pools,
    queries_for_job,
)

ROOT = Path(__file__).resolve().parents[1]


def test_default_model_size():
    cfg = PhOracleConfig.from_dict(
        json.loads((ROOT / "config.json").read_text())["model"]
    )
    model = PhOracle(cfg)
    assert sum(p.numel() for p in model.parameters()) == 5486916


def test_trained_model_roundtrip(tmp_path):
    from phoracle.predict import load_model, predict_log10

    config = PhOracleConfig(
        rail_count=3,
        modes_per_rail=2,
        controller_width=16,
        controller_heads=4,
        controller_layers=1,
        controller_ffn=32,
        state_hidden=24,
        readout_hidden=24,
        recurrence_steps=2,
        query_chunk_size=2,
        dropout=0.0,
    )
    torch.manual_seed(41)
    model = PhOracle(config).eval()
    adjacency = torch.randn(1, 12, 12, 2)
    patterns = torch.tensor([[[1, 0, 1], [0, 2, 2], [2, 1, 1]]])
    with torch.no_grad():
        expected = model(adjacency / 2.0, patterns)
    path = tmp_path / "model.pt"
    torch.save(
        {
            "model_name": "phoracle",
            "model_config": config.to_dict(),
            "model_state_dict": model.state_dict(),
            "adjacency_scale": 2.0,
        },
        path,
    )

    restored, payload = load_model(path)
    assert isinstance(restored, PhOracle)
    actual = predict_log10(restored, payload, adjacency.numpy(), patterns.numpy())
    np.testing.assert_array_equal(actual, expected.numpy())


def test_twin_beam_probabilities_and_plan_reuse():
    from phoracle._physics.core import detector

    pair = np.array([[0.0, 0.15], [0.15, 0.0]], dtype=np.complex128)
    a = np.zeros((4, 4), dtype=np.complex128)
    a[:2, :2] = pair
    a[2:, 2:] = pair.conj()
    patterns = np.array([[0, 0], [1, 1], [2, 2], [1, 0]], dtype=np.int64)
    plan = compile_query_plan([1, 1], patterns)
    prepared = prepare_query_plan(plan, device="cpu", dtype=torch.complex128)
    got = evaluate_query_plan(
        a,
        plan,
        device="cpu",
        dtype=torch.complex128,
        prepared_plan=prepared,
        keep_on_device=False,
    ).values.numpy()
    expected = (1 - 0.15**2) * np.array([1, 0.15**2, 0.15**4, 0])
    np.testing.assert_allclose(got, expected, rtol=1e-11, atol=1e-14)
    reference = detector.Pnn_torch_many_batched_opt(
        a, [1, 1], patterns, device="cpu", dtype=torch.complex128
    )
    np.testing.assert_allclose(got, reference, rtol=1e-11, atol=1e-14)


def test_query_pools():
    pools = build_query_pools(0)
    validate_query_pools(pools)
    for split, size in [("train", 96), ("validation", 96), ("fresh_test", 120)]:
        patterns, roles = queries_for_job(pools, split=split, seed=0)
        assert patterns.shape == (size, 9)
        assert len(np.unique(patterns, axis=0)) == size
    unitary = haar_unitary(5, 0)
    np.testing.assert_allclose(unitary.conj().T @ unitary, np.eye(5), atol=1e-12)


def test_unitary_optimizer():
    settings = OptimizationSettings(
        iterations=20,
        seed=0,
        learning_rate=0.02,
        early_stopping_min_steps=5,
        early_stopping_patience_steps=3,
        early_stopping_min_delta=3e-5,
        use_one_cycle_lr=True,
    )
    result = optimize_dense_unitary_objective(
        lambda u: 1 + 0 * u.real.sum(),
        mode_count=5,
        settings=settings,
        dtype=torch.complex128,
        device="cpu",
    )
    assert result.coefficients.numel() == 24
    assert result.completed_iterations == 5
    torch.testing.assert_close(
        result.unitary.mH @ result.unitary, torch.eye(5, dtype=torch.complex128)
    )
