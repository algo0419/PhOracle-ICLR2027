"""Construct the OOD datasets used in the paper."""

from pathlib import Path
import json
import numpy as np
from .io import load_split, load_metadata, read_npz, write_split
from .ood_selection import (
    choose_signatures,
    remove_signatures,
    heldout_mask,
    build_source_jobs,
)
from .generate import source_path, source_adjacency, reference_labels


def prepare_signatures(config, output):
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    data = config["paths"]["dataset"]
    train = load_split(data, "train")
    selected, counts = choose_signatures(
        train["query_pattern"],
        config["ood"]["signature_fraction"],
        config["ood"]["signature_seed"],
    )
    plan = {
        "heldout_signatures": [[list(a), list(b)] for a, b in sorted(selected)],
        "counts_by_total": counts,
    }
    (root / "signature_plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    for split in ("train", "validation"):
        original = train if split == "train" else load_split(data, split)
        derived, removed = remove_signatures(original, selected)
        write_split(root, split, derived, config["dataset"]["circuits_per_shard"])
        np.savez_compressed(
            root / f"{split}_metadata.npz", **load_metadata(data, split)
        )
        np.savez_compressed(root / f"{split}_removed_mask.npz", removed=removed)
        print(
            f"{split}: {int(derived['query_log_probability_valid'].sum())} valid queries retained",
            flush=True,
        )
    test = load_split(data, "test")
    np.savez_compressed(
        root / "test_signature_masks.npz",
        heldout=heldout_mask(test["query_pattern"], selected),
        valid=test["query_log_probability_valid"],
    )


def generate_energy_ood(config, output, device, start=0, count=None, source_root=None):
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    test = load_split(config["paths"]["dataset"], "test")
    meta = load_metadata(config["paths"]["dataset"], "test")
    _, jobs = build_source_jobs(test, meta, config["ood"]["source_circuits_per_energy"])
    jobs = jobs[start : None if count is None else start + count]
    if not jobs:
        raise ValueError("No source-energy jobs selected")
    sources = source_root or config["paths"]["sources"]
    cached = {}
    records = []
    for job in jobs:
        energy = job["energy_pj"]
        if energy not in cached:
            cached = {energy: read_npz(source_path(sources, energy))}
        u = np.array(job["unitary_reim"])
        u = u[..., 0] + 1j * u[..., 1]
        a = source_adjacency(cached[energy], u)
        n = np.asarray(job["query_pattern"], dtype=np.int16)
        p, y, valid = reference_labels(a, n, device, config["dataset"]["batch_roots"])
        ids = np.asarray(job["original_query_indices"], dtype=np.int64)
        record = dict(
            adjacency=a,
            query_pattern=n,
            reference_probability=p.real,
            reference_log10_probability=y,
            valid=valid,
            source_energy_pj=energy,
            haar_unitary_reim=np.asarray(job["unitary_reim"]),
            test_circuit_index=job["test_circuit_index"],
            original_query_indices=ids,
            paired_id_energy_pj=job["bracket_pj"][0],
            paired_id_reference_log10_probability=test["query_log_probability"][ids]
            / np.log(10.0),
            paired_id_valid=test["query_log_probability_valid"][ids],
        )
        records.append(record)
        print(f"Source-energy OOD: {len(records)}/{len(jobs)} circuits", flush=True)
    np.savez_compressed(
        root / "source_energy.npz",
        **{key: np.asarray([r[key] for r in records]) for key in records[0]},
    )


def generate_temporal(config, output, device, start=0, count=None, delays=None):
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    arrays = load_split(config["paths"]["dataset"], "test")
    meta = load_metadata(config["paths"]["dataset"], "test")
    cfg = config["ood"]["temporal"]
    delays = cfg["delay_fs"] if delays is None else delays
    stop = (
        len(arrays["adjacency_reim"])
        if count is None
        else min(start + count, len(arrays["adjacency_reim"]))
    )
    if start < 0 or start >= stop:
        raise ValueError("No test circuits selected")
    cached = {}
    for ci in range(start, stop):
        indices = np.flatnonzero(arrays["query_adjacency_index"] == ci)
        patterns = arrays["query_pattern"][indices]
        eligible = (
            np.count_nonzero(patterns[:, 4:8], axis=1) >= cfg["minimum_active_sources"]
        )
        selected = patterns[eligible]
        energy = float(meta["pump_energy_pj"][ci])
        energy = min(config["source"]["energies_pj"], key=lambda x: abs(x - energy))
        if energy not in cached:
            cached = {energy: read_npz(source_path(config["paths"]["sources"], energy))}
        u = meta["haar_unitary_reim"][ci]
        u = u[..., 0] + 1j * u[..., 1]
        adjacencies = []
        references = []
        validity = []
        logs = []
        for delay in delays:
            phase_delays = (
                np.asarray(cfg["signal_delay_multipliers"]) * float(delay) * 1e-15
            )
            a = source_adjacency(cached[energy], u, phase_delays)
            p, y, v = reference_labels(
                a, selected, device, config["dataset"]["batch_roots"]
            )
            adjacencies.append(a)
            references.append(p)
            validity.append(v)
            logs.append(y)
        np.savez_compressed(
            root / f"circuit_{ci:04d}.npz",
            adjacency=np.asarray(adjacencies),
            reference_complex=np.asarray(references),
            reference_log10_probability=np.asarray(logs),
            valid=np.asarray(validity),
            query_pattern=selected,
            delay_fs=np.asarray(delays),
            original_query_index=indices[eligible],
            test_circuit_index=ci,
        )
        print(f"Temporal mismatch: circuit {ci}", flush=True)
