"""Circuit search with a trained model or differentiable reference probabilities."""

from pathlib import Path
from dataclasses import asdict
import json
import numpy as np
import torch
from torch import nn
from phoracle.predict import load_model
from phoracle.physics.gaussian import FixedCompactNineRailGaussianAdjacencyBuilder
from phoracle.physics.reference import (
    ExactNineRailPNROracle,
    FactorizedExactNineRailAdjacencyBuilder,
)
from phoracle.physics.tomography import hartnett_spdc_bridge_qst_objective
from phoracle.data.io import read_npz
from phoracle.data.generate import source_adjacency, source_path
from .multipair import multipair_2111_qst_objective
from .unitary import OptimizationSettings, optimize_dense_unitary_objective


class LearnedProbabilities(nn.Module):
    """Keep model weights frozen while differentiating through the circuit input."""

    def __init__(self, model, builder, scale):
        super().__init__()
        self.model = model.eval()
        self.builder = builder
        self.scale = float(scale)
        if not np.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("Invalid adjacency scale")
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    def forward(self, unitary, patterns):
        batched = unitary.ndim == 3
        adjacency, _ = self.builder(unitary)
        if not batched:
            adjacency = adjacency.unsqueeze(0)
            patterns = patterns.unsqueeze(0)
        values = self.model(adjacency.float() / self.scale, patterns.long())
        return values if batched else values[0]


def compact_builder(config, energy, device):
    path = Path(config["paths"]["sources"]) / "compact_source_bank.npz"
    if path.exists():
        bank = read_npz(path)
        index = int(np.argmin(abs(bank["energy_pj"] - energy)))
        if abs(bank["energy_pj"][index] - energy) > 1e-8:
            raise ValueError("Energy missing from compact source bank")
        ri = bank["input_adjacency_reim"][index]
        a = ri[..., 0] + 1j * ri[..., 1]
        modes = bank["active_rail_modes"][index]
    else:
        source = read_npz(source_path(config["paths"]["sources"], energy))
        a = source_adjacency(source, np.eye(5, dtype=np.complex128))
        modes = [4] * 9
    return FixedCompactNineRailGaussianAdjacencyBuilder(
        torch.tensor(a, dtype=torch.complex128, device=device), active_rail_modes=modes
    ).to(device)


def objectives(config, task, energy, device, model=None, scale=None):
    builder = compact_builder(config, energy, device)
    settings = config["optimization"]
    q = settings["qst"]
    factory = (
        hartnett_spdc_bridge_qst_objective
        if task == "single_pair"
        else multipair_2111_qst_objective
    )
    common = dict(
        setting_count=q["setting_count"],
        seed=q["analyzer_seed"],
        dtype=torch.complex128,
        probability_floor=q["probability_floor"],
        bures_epsilon=q["bures_epsilon"],
    )
    oracle = ExactNineRailPNROracle(
        FactorizedExactNineRailAdjacencyBuilder(builder, detach=False),
        device=device,
        dtype=torch.complex128,
        batch_roots=settings["batch_roots"],
        track_gradients=True,
        gradient_checkpointing=True,
        probability_floor=q["probability_floor"],
    )
    reference = factory(
        oracle, **common, gradient_checkpointing=True, analyzer_batching=False
    ).to(device)
    learned = (
        None
        if model is None
        else factory(
            LearnedProbabilities(model, builder, scale),
            **common,
            gradient_checkpointing=False,
            analyzer_batching=True,
        ).to(device)
    )
    return learned, reference


def discover(
    config, task, method, output, device, checkpoint=None, energies=None, seeds=None
):
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    if method == "phoracle" and checkpoint is None:
        raise ValueError("Supply the model produced by training with --checkpoint")
    model, payload = load_model(checkpoint, device) if checkpoint else (None, {})
    cfg = config["optimization"]
    seeds = seeds or cfg["seeds" if task == "single_pair" else "multipair_seeds"]
    energies = energies or config["source"]["energies_pj"]
    records = []
    best = None
    for energy in energies:
        learned, reference = objectives(
            config, task, energy, device, model, payload.get("adjacency_scale")
        )
        objective = learned if method == "phoracle" else reference
        for seed in seeds:
            result = optimize_dense_unitary_objective(
                objective,
                mode_count=5,
                settings=OptimizationSettings(seed=seed, **cfg["search"]),
                dtype=torch.complex128,
                device=device,
            )
            score = float(result.objective_value)
            records.append(
                dict(
                    energy_pj=energy,
                    seed=seed,
                    objective=score,
                    iterations=result.completed_iterations,
                    trace=[asdict(p) for p in result.trace],
                )
            )
            if best is None or score < best[0]:
                best = (score, energy, seed, result.unitary.detach().clone())
            print(
                f"{task} {method}, {energy:g} pJ, seed {seed}: Bures angle {score:.7g}",
                flush=True,
            )
    _, energy, seed, unitary = best
    _, reference = objectives(config, task, energy, device)
    with torch.no_grad():
        initial = reference.evaluate(unitary)
    if method == "phoracle":
        refinement = optimize_dense_unitary_objective(
            reference,
            mode_count=5,
            settings=OptimizationSettings(seed=seed, **cfg["refinement"]),
            anchor_unitary=unitary,
            dtype=torch.complex128,
            device=device,
        )
        unitary = refinement.unitary
    with torch.no_grad():
        final = reference.evaluate(unitary)
    np.savez_compressed(
        root / "circuit.npz",
        unitary=unitary.cpu().numpy(),
        energy_pj=energy,
        density_matrix=final.density_matrix.cpu().numpy(),
    )
    report = dict(
        task=task,
        method=method,
        selected_energy_pj=energy,
        selected_seed=seed,
        searches=records,
        reference_bures_angle_before_refinement=float(initial.bures_angle),
        reference_bures_angle=float(final.bures_angle),
    )
    (root / "search.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
