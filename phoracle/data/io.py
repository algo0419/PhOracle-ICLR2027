"""Read complete splits or their circuit-aligned shards."""

from pathlib import Path
import numpy as np


def read_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def load_split(root, split):
    root = Path(root)
    split = "test" if split == "fresh_test" else split
    complete = root / f"{split}.npz"
    if complete.exists():
        return read_npz(complete)
    legacy = root / "fresh_test.npz"
    if split == "test" and legacy.exists():
        return read_npz(legacy)
    paths = sorted(root.glob(f"{split}-*.npz"))
    if not paths:
        raise FileNotFoundError(f"No {split} data in {root}")
    batches, offset = [], 0
    for path in paths:
        arrays = read_npz(path)
        arrays["query_adjacency_index"] = arrays["query_adjacency_index"] + offset
        offset += len(arrays["adjacency_reim"])
        batches.append(arrays)
    return {
        key: np.concatenate([batch[key] for batch in batches]) for key in batches[0]
    }


def load_metadata(root, split):
    root = Path(root)
    name = "test" if split == "fresh_test" else split
    for path in [
        root / f"{name}_metadata.npz",
        root / f"{split}_audit_metadata.npz",
        root / "fresh_test_audit_metadata.npz" if name == "test" else root / "missing",
    ]:
        if path.is_file():
            return read_npz(path)
    raise FileNotFoundError(f"No metadata for {split} in {root}")


def write_split(root, split, arrays, circuits_per_shard=1800):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    count = len(arrays["adjacency_reim"])
    if circuits_per_shard <= 0:
        raise ValueError("circuits_per_shard must be positive")
    paths = []
    for part, start in enumerate(range(0, count, circuits_per_shard)):
        stop = min(start + circuits_per_shard, count)
        owners = arrays["query_adjacency_index"]
        selected = (owners >= start) & (owners < stop)
        shard = {
            key: value[start:stop] if key == "adjacency_reim" else value[selected]
            for key, value in arrays.items()
        }
        shard["query_adjacency_index"] = shard["query_adjacency_index"] - start
        path = root / (
            f"{split}.npz" if count <= circuits_per_shard else f"{split}-{part:03d}.npz"
        )
        if path.exists():
            raise FileExistsError(path)
        np.savez_compressed(path, **shard)
        paths.append(path)
    return paths


def circuit_arrays(arrays):
    count = len(arrays["adjacency_reim"])
    owner = arrays["query_adjacency_index"]
    sizes = np.bincount(owner, minlength=count)
    if not len(sizes) or sizes.min() != sizes.max() or sizes.min() <= 0:
        raise ValueError("Training requires equal query slots per circuit")
    q = int(sizes[0])
    order = np.argsort(owner, kind="stable")
    return (
        arrays["adjacency_reim"],
        arrays["query_pattern"][order].reshape(count, q, -1),
        arrays["query_log_probability"][order].reshape(count, q) / np.log(10.0),
        arrays["query_log_probability_valid"][order].reshape(count, q),
    )
