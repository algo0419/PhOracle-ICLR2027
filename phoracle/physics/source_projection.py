"""Full-grid propagation with independent output-rail detector bases."""
from __future__ import annotations

import numpy as np
from scipy.linalg import eigh

SIGNAL_RAILS = (0, 1, 2, 3, 8)


def source_blocks(covariance):
    v = np.asarray(covariance, dtype=np.complex128)
    if v.ndim != 2 or v.shape[0] != v.shape[1] or v.shape[0] % 4:
        raise ValueError("Expected a doubled two-arm source covariance")
    bins = v.shape[0] // 4
    normal = v[:2*bins, :2*bins].copy() - .5 * np.eye(2*bins)
    anomalous = v[:2*bins, 2*bins:]
    return normal, anomalous


def delayed_reduced_covariance(covariance, omega, unitary, delays_s, keep):
    """Frequency-flat U(5), four independent sources, delayed signal arms.

For a source block M and its passive lift T, M_out=T M T^T. Thus the
output detector Gram matrix is the rail diagonal of T (M M^dagger) T^dagger.
This permits independent output bases without allocating a 7218-square matrix.
"""
    normal, anomalous = source_blocks(covariance)
    bins = normal.shape[0] // 2
    omega = np.asarray(omega, dtype=float)
    delays = np.asarray(delays_s, dtype=float)
    u = np.asarray(unitary, dtype=np.complex128)
    if omega.shape != (bins,) or delays.shape != (4,) or not 1 <= keep <= bins:
        raise ValueError("Incompatible grid, delays, or detector cutoff")
    np.testing.assert_allclose(u.conj().T @ u, np.eye(5), atol=1e-12)
    t = np.eye(9, dtype=np.complex128)
    t[np.ix_(SIGNAL_RAILS, SIGNAL_RAILS)] = u
    gram = anomalous @ anomalous.conj().T
    # Remove an irrelevant carrier phase, retaining the physical spectral slope.
    phases = np.exp(-1j * delays[:, None] * (omega-omega.mean()))
    gs = gram[:bins, :bins]
    gi = gram[bins:, bins:]
    shifted_grams = phases[:, :, None] * gs[None] * phases[:, None, :].conj()
    bases, retention = [], []
    idler_vals, idler_vecs = eigh((gi+gi.conj().T)/2)
    for rail in range(9):
        if 4 <= rail <= 7:
            vals, vecs = idler_vals, idler_vecs
        else:
            g = np.einsum('j,jab->ab', abs(t[rail, :4])**2, shifted_grams)
            vals, vecs = eigh((g+g.conj().T)/2)
        vals = vals[::-1].clip(0)
        bases.append(vecs[:, ::-1][:, :keep])
        retention.append((np.cumsum(vals[:keep])/max(vals.sum(), 1e-300)).tolist())
    size = 9 * keep
    outn = np.zeros((size, size), dtype=np.complex128)
    outm = np.zeros_like(outn)
    for source in range(4):
        # The input is the original full source; L applies delay, propagation,
        # and finally the independently determined output detector projections.
        left = np.zeros((size, 2*bins), dtype=np.complex128)
        for rail, basis in enumerate(bases):
            rows = slice(rail*keep, (rail+1)*keep)
            left[rows, :bins] = t[rail, source] * basis.conj().T * phases[source]
            left[rows, bins:] = t[rail, source+4] * basis.conj().T
        outn += (left @ normal) @ left.conj().T
        outm += (left @ anomalous) @ left.T
    outn += .5*np.eye(size)
    result = np.block([[outn, outm], [outm.conj(), outn.conj()]])
    np.testing.assert_allclose(result, result.conj().T, atol=2e-10)
    return result, dict(gram_retention_by_rank=retention,
                        symmetry_residual=float(abs(outm-outm.T).max()))
