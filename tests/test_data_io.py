import numpy as np

from phoracle.data.io import circuit_arrays, load_split, write_split


def test_shards_preserve_circuit_ownership_and_log_units(tmp_path):
    # Interleaved query rows exercise ownership independently of row position.
    owner = np.array([2, 0, 1, 0, 2, 1], dtype=np.int32)
    log10 = np.array([-1.0, -2.0, -3.0, -4.0, -5.0, -6.0])
    valid = np.array([True, True, False, True, True, True])
    arrays = dict(
        adjacency_reim=np.arange(24, dtype=np.float32).reshape(3, 2, 2, 2),
        query_adjacency_index=owner,
        query_pattern=np.arange(12).reshape(6, 2),
        query_probability=10.0**log10,
        query_log_probability=log10 * np.log(10.0),
        query_log_probability_valid=valid,
    )
    write_split(tmp_path, "train", arrays, circuits_per_shard=1)
    restored = load_split(tmp_path, "train")
    a, n, y, mask = circuit_arrays(restored)
    order = np.argsort(owner, kind="stable")
    np.testing.assert_array_equal(a, arrays["adjacency_reim"])
    np.testing.assert_array_equal(n.reshape(6, 2), arrays["query_pattern"][order])
    np.testing.assert_allclose(y.reshape(-1), log10[order], atol=1e-14)
    np.testing.assert_array_equal(mask.reshape(-1), valid[order])


def test_shards_refuse_to_overwrite(tmp_path):
    import pytest

    arrays = dict(
        adjacency_reim=np.zeros((1, 2, 2, 2)),
        query_adjacency_index=np.array([0]),
    )
    write_split(tmp_path, "test", arrays)
    with pytest.raises(FileExistsError):
        write_split(tmp_path, "test", arrays)
