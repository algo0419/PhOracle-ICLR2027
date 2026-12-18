"""Evaluate prediction errors on GBSBench and OOD data."""

from pathlib import Path
import json
import numpy as np
from .data.io import load_split, load_metadata, read_npz, circuit_arrays
from .predict import load_model, predict_log10


def metrics(predicted, truth, valid):
    valid = np.asarray(valid, dtype=bool)
    error = (
        np.asarray(predicted, dtype=np.float64)[valid]
        - np.asarray(truth, dtype=np.float64)[valid]
    )
    if not error.size:
        raise ValueError("No valid evaluation queries")
    if not np.isfinite(error).all():
        raise FloatingPointError("Nonfinite prediction on valid queries")
    with np.errstate(over="ignore"):
        ape = 100 * np.abs(np.expm1(np.log(10) * error))

    def finite(value):
        return float(value) if np.isfinite(value) else None

    return dict(
        queries=int(error.size),
        log_mse=float(np.mean(error**2)),
        median_ape_percent=finite(np.median(ape)),
        mean_ape_percent=finite(np.mean(ape)),
    )


def evaluate(config, checkpoint, split, device, output=None, count=None):
    model, payload = load_model(checkpoint, device)
    if split == "source_energy":
        bank = read_npz(Path(config["paths"]["ood"]) / "source_energy.npz")
        a = np.stack((bank["adjacency"].real, bank["adjacency"].imag), -1).astype(
            np.float32
        )
        n = bank["query_pattern"]
        y = bank["reference_log10_probability"]
        valid = bank["valid"] & bank["paired_id_valid"]
    else:
        name = "test" if split == "collision_signature" else split
        arrays = load_split(config["paths"]["dataset"], name)
        a, n, y, valid = circuit_arrays(arrays)
        if split == "collision_signature":
            held = read_npz(
                Path(config["paths"]["ood"])
                / "collision_signature/test_signature_masks.npz"
            )
            valid = valid & held["heldout"].reshape(valid.shape)
    limit = len(a) if count is None else min(count, len(a))
    if limit < 1:
        raise ValueError("No circuits selected")
    predicted = np.concatenate(
        [predict_log10(model, payload, a[i], n[i], device) for i in range(limit)]
    )
    report = metrics(predicted, y[:limit], valid[:limit])
    if split == "test":
        roles = load_metadata(config["paths"]["dataset"], "test")["query_role"].reshape(
            valid.shape
        )[:limit]
        for name, prefix in [("id", "iid"), ("pattern_ood", "pattern_ood")]:
            report[name] = metrics(
                predicted, y[:limit], valid[:limit] & np.char.startswith(roles, prefix)
            )
    print(json.dumps(report, indent=2))
    if output:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x") as handle:
            json.dump(report, handle, indent=2)
    return report
