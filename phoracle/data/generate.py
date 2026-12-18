"""Generate circuit adjacencies, detection patterns and reference probabilities."""

from pathlib import Path
import numpy as np
import torch
from phoracle._physics.core import library
from phoracle.physics.source_projection import delayed_reduced_covariance
from phoracle.physics.pnr import compile_query_plan, evaluate_query_plan
from .circuits import haar_unitary, _group_by_signature
from .queries import build_query_pools, queries_for_job, PHOTON_TOTALS, OOD_TOTALS
from .io import read_npz, write_split


def source_path(root, energy):
    return Path(root) / f"source_{float(energy):g}pj.npz"


def source_adjacency(source, unitary, delays=None, keep=4):
    delays = np.zeros(4) if delays is None else np.asarray(delays, dtype=np.float64)
    covariance, _ = delayed_reduced_covariance(
        source["covariance"], source["omega_s"], unitary, delays, keep
    )
    return library.compute_A_from_cov(np.asarray(covariance, dtype=np.complex128))


def reference_labels(adjacency, pattern, device="cpu", batch_roots=64):
    keep = adjacency.shape[-1] // 18
    values = (
        evaluate_query_plan(
            adjacency,
            compile_query_plan([keep] * 9, pattern),
            device=device,
            dtype=torch.complex128,
            batch_roots=batch_roots,
            keep_on_device=False,
        )
        .values.detach()
        .cpu()
        .numpy()
    )
    if not np.isfinite(values).all() or np.abs(values.imag).max() > 1e-10:
        raise FloatingPointError("Nonfinite or non-real reference probabilities")
    if values.real.min() < -1e-12 or values.real.max() > 1 + 1e-12:
        raise FloatingPointError("Reference probability outside [0,1]")
    valid = np.isfinite(values) & (values.real > 0) & (values.real <= 1)
    logs = np.zeros(values.shape, dtype=np.float64)
    logs[valid] = np.log10(values.real[valid])
    return values, logs, valid


def benchmark_jobs(config, split):
    name = "fresh_test" if split == "test" else split
    data = config["dataset"]
    energies = config["source"]["energies_pj"]
    pools = build_query_pools(data["query_seed"], data["pattern_ood_fraction"])
    cache = {}
    for total in PHOTON_TOTALS:
        for role in ("iid", "pattern_ood") if total in OOD_TOTALS else ("iid",):
            cache[(total, role)] = _group_by_signature(
                np.asarray(pools["totals"][str(total)][role], dtype=np.int16)
            )
    index = 0
    for split_name, settings in data["splits"].items():
        for ei, energy in enumerate(energies):
            for replicate in range(settings["circuits_per_energy"]):
                if split_name == name:
                    hs = settings["seed_base"] + ei * 10000 + replicate
                    qs = data["query_seed"] + index * 1000003
                    patterns, roles = queries_for_job(
                        pools, split=split_name, seed=qs, group_cache=cache
                    )
                    yield dict(
                        energy=energy,
                        haar_seed=hs,
                        query_seed=qs,
                        patterns=patterns,
                        roles=roles,
                    )
                index += 1


def generate_benchmark(config, split, output, device, start=0, count=None):
    output = Path(output)
    if (
        (output / f"{split}.npz").exists()
        or list(output.glob(f"{split}-*.npz"))
        or (output / f"{split}_metadata.npz").exists()
    ):
        raise FileExistsError(f"The {split} split already exists in {output}")
    jobs = list(benchmark_jobs(config, split))[
        start : None if count is None else start + count
    ]
    if not jobs:
        raise ValueError("No circuits selected")
    output.mkdir(parents=True, exist_ok=True)
    adjacencies, patterns, probabilities, logs, masks, unitaries, roles = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    cached, energy = None, None
    for i, job in enumerate(jobs):
        if energy != job["energy"]:
            energy = job["energy"]
            cached = read_npz(source_path(config["paths"]["sources"], energy))
        unitary = haar_unitary(5, job["haar_seed"])
        a = source_adjacency(cached, unitary)
        p, y, valid = reference_labels(
            a, job["patterns"], device, config["dataset"]["batch_roots"]
        )
        adjacencies.append(np.stack((a.real, a.imag), -1).astype(np.float32))
        # The GBSBench archive stores natural logs; training converts to log10.
        patterns.append(job["patterns"])
        probabilities.append(p.real)
        logs.append(y * np.log(10.0))
        masks.append(valid)
        unitaries.append(np.stack((unitary.real, unitary.imag), -1))
        roles.append(job["roles"])
        print(f"{split}: {i + 1}/{len(jobs)} circuits", flush=True)
    arrays = dict(
        adjacency_reim=np.asarray(adjacencies),
        query_pattern=np.concatenate(patterns),
        query_probability=np.concatenate(probabilities),
        query_log_probability=np.concatenate(logs),
        query_log_probability_valid=np.concatenate(masks),
        query_adjacency_index=np.repeat(
            np.arange(len(jobs), dtype=np.int32), len(patterns[0])
        ),
    )
    write_split(output, split, arrays, config["dataset"]["circuits_per_shard"])
    np.savez_compressed(
        output / f"{split}_metadata.npz",
        pump_energy_pj=np.array([j["energy"] for j in jobs]),
        haar_seed=np.array([j["haar_seed"] for j in jobs]),
        query_seed=np.array([j["query_seed"] for j in jobs]),
        haar_unitary_reim=np.array(unitaries),
        query_role=np.concatenate(roles),
        rail_modes=np.full((len(jobs), 9), 4, dtype=np.int16),
    )
