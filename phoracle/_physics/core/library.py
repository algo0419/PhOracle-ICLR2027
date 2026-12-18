"""Numerical utilities for SPDC, Gaussian states, and PNR."""
import numpy as np
import scipy
from typing import Callable, Union
from numba import njit


ZFunc = Callable[[object], object]


Zval = Union[float, int, complex, ZFunc]


def ltow(lamb):
    return 2*np.pi*scipy.constants.c/lamb


def dagger(A):
    A_copy = A.copy()
    return np.transpose(np.conjugate(A_copy))


def compute_FWHM(w_arr, intensity):
    intensity = intensity / np.max(intensity)
    half_max = 0.5

    indices_above_half = np.where(intensity >= half_max)[0]
    if len(indices_above_half) < 2:
        return 0.0  # Cannot compute FWHM

    left_idx = indices_above_half[0]
    right_idx = indices_above_half[-1]

    fwhm = w_arr[right_idx] - w_arr[left_idx]
    return fwhm


def add_mode(cov_origin, cov_add):
    """
    Adds a new mode to an existing covariance matrix.
    """
    cov_origin = np.array(cov_origin)
    cov_add = np.array(cov_add)

    n = int(np.shape(cov_origin)[0] / 2)
    N = int(np.shape(cov_add)[0] / 2)

    new_cov = np.block([[cov_origin[:n, :n], np.zeros((n, N)), cov_origin[:n, n:], np.zeros((n, N))],
                        [np.zeros((N, n)), cov_add[:N, :N], np.zeros((N, n)), cov_add[:N, N:]],
                        [cov_origin[n:, :n], np.zeros((n, N)), cov_origin[n:, n:], np.zeros((n, N))],
                        [np.zeros((N, n)), cov_add[N:, :N], np.zeros((N, n)), cov_add[N:, N:]]])

    return new_cov


@njit(cache=True)
def _submatrix_from_indices(A, idx):
    dim = idx.shape[0]
    out = np.empty((dim, dim), dtype=A.dtype)
    for i in range(dim):
        ii = idx[i]
        for j in range(dim):
            jj = idx[j]
            out[i, j] = A[ii, jj]
    return out


@njit(cache=True)
def _get_partial_cov_njit(cov, N, ind, use_freq, f0, f1):
    """
    njit-friendly get_partial_cov for equal spectral mode count N per spatial mode.

    cov ordering: [all X | all P], shape (2*(M*N), 2*(M*N))
    N: int (spectral modes per spatial)
    ind: int64[:] spatial mode indices to extract
    use_freq: bool
    f0,f1: int (only used if use_freq=True), inclusive range within [0, N-1]
    """
    rows2 = cov.shape[0]
    if (rows2 & 1) == 1:
        raise ValueError("cov must have even dimension")
    tot_len = rows2 // 2  # = M*N
    if 2 * tot_len != rows2:
        raise ValueError("cov shape invalid")

    if N <= 0:
        raise ValueError("N must be positive")
    if (tot_len % N) != 0:
        raise ValueError("tot_len must be divisible by N")
    Msp = tot_len // N

    ind = np.asarray(ind, dtype=np.int64)
    L = ind.shape[0]
    if L == 0:
        raise ValueError("ind must be non-empty")

    # validate indices
    for k in range(L):
        i = ind[k]
        if i < 0 or i >= Msp:
            raise ValueError("ind out of range")

    # freq range
    pick_per_mode = N
    if use_freq:
        if f0 < 0 or f1 < 0 or f0 > f1 or f1 >= N:
            raise ValueError("freq_ind must satisfy 0 <= f0 <= f1 < N")
        pick_per_mode = (f1 - f0 + 1)

    picked = L * pick_per_mode
    idx = np.empty(2 * picked, dtype=np.int64)

    p = 0
    if not use_freq:
        for k in range(L):
            base = ind[k] * N
            for r in range(N):
                idx[p] = base + r
                p += 1
    else:
        for k in range(L):
            base = ind[k] * N
            for r in range(f0, f1 + 1):
                idx[p] = base + r
                p += 1

    # back half (P) indices
    for q in range(picked):
        idx[p + q] = idx[q] + tot_len

    return _submatrix_from_indices(cov, idx)


def get_partial_cov(cov, N, ind, freq_ind=None):
    """
    Python wrapper around the Numba-compatible implementation.

    freq_ind:
      - None: all spectral modes
      - [start, end]: inclusive within [0, N-1]
    """
    cov = np.asarray(cov)
    if not isinstance(N, (int, np.integer)):
        raise ValueError("N must be an integer")
    ind = np.asarray(ind, dtype=np.int64)

    if freq_ind is None:
        return _get_partial_cov_njit(cov, int(N), ind, False, 0, 0)

    fi = np.asarray(freq_ind, dtype=np.int64).ravel()
    if fi.shape[0] != 2:
        raise ValueError("freq_ind must be [start, end]")
    return _get_partial_cov_njit(cov, int(N), ind, True, int(fi[0]), int(fi[1]))


@njit(cache=True)
def _get_partial_cov_var_njit(cov, Ns, ind, use_freq_ranges = False, freq_ranges=None):
    """
    Sample partial covariance matrix for variable spectral mode counts per spatial mode.

    Parameters
    -----
    cov: array
        Input covariance matrix of shape (2*sum(Ns), 2*sum(Ns))
    Ns: array
        Number of internal modes per spatial mode
    ind: array
        Index of spatial modes to extract (0-based)
    use_freq_ranges: bool
        Choose whether to use freq_ranges for picking modes instead of all modes in the spatial mode
    freq_ranges: array
        If use_freq_ranges=True, an array of shape (len(ind), 2) specifying the inclusive frequency index range [f0, f1] to pick for each spatial mode in ind. Each f0 and f1 should satisfy 0 <= f0 <= f1 < N for the corresponding spatial mode.
    """
    Ns = np.asarray(Ns, dtype=np.int64)
    ind = np.asarray(ind, dtype=np.int64)

    Msp = Ns.shape[0]
    tot_len = 0
    for i in range(Msp):
        tot_len += Ns[i]

    if cov.shape[0] != 2 * tot_len or cov.shape[1] != 2 * tot_len:
        raise ValueError("cov dimension mismatch with 2*sum(Ns)")

    cum = np.empty(Msp + 1, dtype=np.int64)
    cum[0] = 0
    for i in range(Msp):
        cum[i + 1] = cum[i] + Ns[i]

    L = ind.shape[0]
    picked = 0
    if not use_freq_ranges:
        for k in range(L):
            picked += Ns[ind[k]]
    else:
        for k in range(L):
            f0 = freq_ranges[k, 0]
            f1 = freq_ranges[k, 1]
            picked += (f1 - f0 + 1)

    rows = np.empty(2 * picked, dtype=np.int64)
    p = 0

    if not use_freq_ranges:
        for k in range(L):
            i = ind[k]
            start = cum[i]
            end = cum[i + 1]
            for r in range(start, end):
                rows[p] = r
                p += 1
    else:
        for k in range(L):
            i = ind[k]
            base = cum[i]
            f0 = freq_ranges[k, 0]
            f1 = freq_ranges[k, 1]
            for r in range(base + f0, base + f1 + 1):
                rows[p] = r
                p += 1

    for q in range(picked):
        rows[p + q] = rows[q] + tot_len

    return _submatrix_from_indices(cov, rows)


def get_partial_cov_var(cov, Ns, ind, freq_ind=None):
    cov = np.asarray(cov, dtype=np.complex128)
    Ns = np.asarray(Ns, dtype=np.int64)
    ind = np.asarray(ind, dtype=np.int64)

    if freq_ind is None:
        return _get_partial_cov_var_njit(
            cov, Ns, ind,
            False,
            np.empty((1, 2), dtype=np.int64)
        )

    # freq_ind: [[s,e],[s,e],...]  (len == len(ind))
    fr = np.asarray(freq_ind, dtype=np.int64)
    if fr.ndim != 2 or fr.shape[1] != 2 or fr.shape[0] != ind.shape[0]:
        raise ValueError("freq_ind must be shape (len(ind), 2)")
    return _get_partial_cov_var_njit(cov, Ns, ind, True, fr)


def FT_timetofreq(t_dom, td_arr: np.ndarray, w_dom, w_ref: float):
    """
    Forward FT (t -> w):
        F(w) = (1/sqrt(2π)) ∫ f(t) exp(+i (w - w_ref) t) dt
    """
    t_dom = np.asarray(t_dom, dtype=float)
    td_arr = np.asarray(td_arr)

    w_scalar = np.isscalar(w_dom)
    w_dom = np.atleast_1d(np.asarray(w_dom, dtype=float))

    if t_dom.ndim != 1 or w_dom.ndim != 1:
        raise ValueError("t_dom and w_dom must be 1D")
    if td_arr.shape[0] != t_dom.size:
        raise ValueError("td_arr must have same length as t_dom")

    dt = float(t_dom[1] - t_dom[0])
    if not np.allclose(np.diff(t_dom), dt, rtol=1e-9, atol=0.0):
        raise ValueError("t_dom must be uniform")

    phase = np.exp(1j * np.outer(t_dom, (w_dom - w_ref)))  # (Nt, Nw)
    ft = (dt / np.sqrt(2*np.pi)) * (td_arr @ phase)        # (Nw,)

    if w_scalar: return ft[0]
    return ft


def as_zfunc(x: Zval) -> ZFunc:
    """Numeric scalar -> constant z function, callable -> itself."""
    if callable(x): return lambda z, f=x: f(z)
    is_complex = bool(np.iscomplexobj(x))
    c = complex(x) if is_complex else float(x)
    dtype = complex if is_complex else float
    def _f(z, c=c, dtype=dtype):
        if np.isscalar(z): return c
        z_arr = np.asarray(z, dtype=float)
        return np.full(z_arr.shape, c, dtype=dtype)
    return _f


def aa_to_xp_transform(N):
    # r = (x,p),  ξ = (a, a†)
    # a = (x + i p)/sqrt(2), a† = (x - i p)/sqrt(2)
    # => r = T ξ
    I = np.eye(N)
    T = (1/np.sqrt(2)) * np.block([
        [ I,  I],
        [-1j*I, 1j*I],
    ])
    return T


def min_eig_physicality_from_aa(V_aa):
    """
    V_aa: (2N,2N) Hermitian covariance in (a, a†) ordering
          with vacuum = I/2 in this basis
    returns: minimum eigenvalue of (V_xp + iΩ/2)
    """
    N = V_aa.shape[0] // 2
    T = aa_to_xp_transform(N)

    # Convert to quadrature covariance
    V_xp = T @ V_aa @ T.conj().T
    V_xp = 0.5 * (V_xp + V_xp.conj().T)   # numerical hermitize
    V_xp = np.real_if_close(V_xp)         # should be real

    # symplectic form in (x,p) ordering
    Omega = np.block([
        [np.zeros((N,N)), np.eye(N)],
        [-np.eye(N), np.zeros((N,N))]
    ])

    M = V_xp + 0.5j * Omega
    M = 0.5 * (M + M.conj().T)

    w = np.linalg.eigvalsh(M)
    return float(np.min(w).real)


@njit(cache=True)
def compute_A_from_cov(cov_in):
    """
    Compute Adjacency matrix A from covariance matrix cov in (a a, adag adag) ordering.
    """
    cov = cov_in.copy()
    M = cov.shape[0]
    N = M // 2
    for i in range(M):
        cov[i, i] += 0.5

    X = np.zeros((M, M), dtype=cov.dtype)
    for i in range(N):
        X[i, N+i] = 1
        X[N+i, i] = 1

    I = np.eye(M, dtype=cov.dtype)
    cov_inv = np.linalg.solve(cov, I)
    B = I - cov_inv
    A = X @ B
    return A
