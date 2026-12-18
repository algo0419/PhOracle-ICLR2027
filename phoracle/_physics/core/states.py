"""Gaussian state assembly and rail-local spectral reduction."""
from scipy.linalg import block_diag
from scipy.sparse import block_diag as sparse_block_diag
from scipy.sparse import csr_matrix
import numpy as np
from copy import deepcopy
from phoracle._physics.core import library as lib


def _rail_slices(rail_sizes):
    starts = np.cumsum([0] + list(rail_sizes[:-1]))
    return [slice(s, s+k) for s, k in zip(starts, rail_sizes)]


def _split_blocks_N_M(cov):
    N2 = cov.shape[0]
    N = N2 // 2
    Nblk = cov[:N, :N]   # <a a†>
    Mblk = cov[:N, N:]   # <a a>
    return Nblk, Mblk


def _build_symplectic_channel(R):
    """
    R: (N_out, N_in) complex matrix on annihilation operators
    c = R @ a

    returns S: (2*N_out x 2*N_in) matrix such that
    [c, c†]^T = S @ [a, a†]^T
    """
    N_out, N_in = R.shape
    S = np.zeros((2*N_out, 2*N_in), dtype=np.complex128)
    S[:N_out, :N_in]       = R
    S[N_out:, N_in:]       = np.conj(R)
    return S


def apply_passive_channel(cov, scattering_matrix):
    """Apply a passive linear channel without densifying its block structure."""
    cov = np.asarray(cov)
    scattering_matrix = np.asarray(scattering_matrix)
    n_out, n_in = scattering_matrix.shape

    if cov.shape != (2 * n_in, 2 * n_in):
        raise ValueError(
            f"Covariance shape {cov.shape} is incompatible with "
            f"scattering matrix shape {scattering_matrix.shape}."
        )

    scattering_sparse = csr_matrix(scattering_matrix)
    channel = sparse_block_diag(
        (scattering_sparse, scattering_sparse.conjugate()),
        format="csr",
    )
    transformed = np.asarray((channel @ cov) @ channel.getH())
    channel_gram = (channel @ channel.getH()).toarray()

    return transformed + 0.5 * (
        np.eye(2 * n_out, dtype=transformed.dtype) - channel_gram
    )


def _rail_local_basis_from_cov(cov, rail_sizes, eps=1e-12, sort='desc'):
    """
    Multi-rail rail-local basis from M=<aa> by Gram aggregation.
    Returns:
      R : block_diag(U_r†) acting on a (annihilation)
      eigvals_by_rail, U_by_rail
    """
    _, Mblk = _split_blocks_N_M(cov)
    sls = _rail_slices(rail_sizes)
    R_blocks = []
    evals_by_rail = []
    U_by_rail = []

    for r, sl_r in enumerate(sls):
        Nr = sl_r.stop - sl_r.start
        G = np.zeros((Nr, Nr), dtype=np.complex128)

        for s, sl_s in enumerate(sls):
            Mrs = Mblk[sl_r, sl_s]                 # (Nr x Ns)
            G += Mrs @ Mrs.conj().T                # (Nr x Nr)

        G = 0.5 * (G + G.conj().T)                 # hermitize
        w, U = np.linalg.eigh(G)

        if sort == 'desc':
            idx = np.argsort(w)[::-1]
        else:
            idx = np.argsort(w)
        w = w[idx]
        U = U[:, idx]


        R_blocks.append(U.conj().T)                # b_r = U† a_r
        evals_by_rail.append(w)
        U_by_rail.append(U)

    R = block_diag(*R_blocks).astype(np.complex128)
    return R, evals_by_rail


def _choose_K_from_svals(svals, frac=0.999):
    """minimal K such that sum_{<K} s^2 >= frac * sum s^2"""
    s2 = np.asarray(svals, float)**2
    tot = s2.sum()
    if tot <= 0:
        return 0
    c = np.cumsum(s2)
    return int(np.searchsorted(c, frac * tot) + 1)


def _frob2(X):
    return float(np.vdot(X, X).real)


def _prefix_frob2_table(Xabs2):
    """
    Xabs2: |Ars|^2, shape (Nr, Ns)
    returns P where P[i,j] = sum_{p<i,q<j} Xabs2[p,q]
    """
    P = np.zeros((Xabs2.shape[0] + 1, Xabs2.shape[1] + 1), dtype=np.float64)
    P[1:, 1:] = np.cumsum(np.cumsum(Xabs2, axis=0), axis=1)
    return P


def _best_balanced_pair_from_Ars(Ars, tau, Kr0, Ks0, lam=0.0):
    """
    Find (Kr, Ks) >= (Kr0, Ks0) such that ||Ars[:Kr,:Ks]||_F^2 >= tau ||Ars||_F^2
    and cost is minimized:
        cost = (Kr/Nr - Ks/Ns)^2 + lam*(Kr/Nr + Ks/Ns)
    Returns Kr, Ks. If impossible -> full sizes.
    """
    Nr, Ns = Ars.shape
    denom = _frob2(Ars)
    if denom <= 0:
        return Kr0, Ks0

    Xabs2 = np.abs(Ars)**2
    P = _prefix_frob2_table(Xabs2)

    target = tau * denom

    best = None
    # search region: from Kr0..Nr, Ks0..Ns
    for Kr in range(Kr0, Nr + 1):
        # quick upper bound: even with full Ks, can we hit target?
        if P[Kr, Ns] < target:
            continue
        for Ks in range(Ks0, Ns + 1):
            if P[Kr, Ks] < target:
                continue
            rr = Kr / Nr
            rs = Ks / Ns
            cost = (rr - rs) ** 2 + lam * (rr + rs)
            cand = (cost, Kr, Ks)
            if (best is None) or (cand < best):
                best = cand

    if best is None:
        return Nr, Ns
    _, Kr_best, Ks_best = best
    return Kr_best, Ks_best


def _auto_K_per_rail_from_rotated_A_balanced(
    A_rot, mode_sizes,
    frac_self=0.999,
    frac_cross=0.99,
    svals_by_rail=None,
    lam_balance=0.0,          # 0: purely balance ratios, >0 also pushes total smaller
    min_keep=1,               # keep at least this many per rail (if rail participates)
):
    """
    Balanced version:
    - initializes K via self Takagi svals (optional)
    - for each cross-block Ars, chooses (Kr,Ks) meeting cross fraction with best balance
    """
    slices = _rail_slices(mode_sizes)
    Rn = len(slices)

    # Initialize K from each rail autocorrelation.
    K = [0] * Rn
    if svals_by_rail is not None:
        for r in range(Rn):
            K[r] = _choose_K_from_svals(svals_by_rail[r], frac=frac_self)

    # Enforce the minimum retained dimension on participating rails.
    for r in range(Rn):
        K[r] = min(max(K[r], min_keep), mode_sizes[r])

    # Update both rail dimensions from each cross-correlation block.
    for r in range(Rn):
        Nr = slices[r].stop - slices[r].start
        for s in range(r+1, Rn):  # upper triangle only; symmetric energy anyway
            Ns = slices[s].stop - slices[s].start

            Ars = A_rot[slices[r], slices[s]]
            denom = _frob2(Ars)
            if denom <= 0:
                continue

            Kr0 = max(K[r], min_keep)
            Ks0 = max(K[s], min_keep)

            Kr, Ks = _best_balanced_pair_from_Ars(
                Ars, tau=frac_cross, Kr0=Kr0, Ks0=Ks0, lam=lam_balance
            )

            K[r] = max(K[r], Kr)
            K[s] = max(K[s], Ks)

    # cap by rail sizes
    for r in range(Rn):
        Nr = slices[r].stop - slices[r].start
        K[r] = min(K[r], Nr)

    return K


def _estimate_K_for_delay_BS(
    U_s_modes,
    w_arr,
    time_arr,
    energy_tol=1e-3,
    K0_max=None,
):
    """
    U_s_modes : (Nw x K_full) signal Schmidt modes
    w_arr     : (Nw,) freq grid (centered)
    time_arr  : (Ntau,) delay grid
    energy_tol: Determine K_estimate to capture energy greater than 1 - energy_tol of total energy
    K0_max   : Maximum number of Schmidt modes to consider from U_s_modes

    return:
        K_eff : Estimated number of modes required considering delay and BS
        s     : singular values (for reference)
    """
    Nw, K_full = U_s_modes.shape
    if K0_max is None:
        K0 = K_full
    else:
        K0 = min(K0_max, K_full)

    U0 = U_s_modes[:, :K0]       # (Nw x K0)
    Ntau = len(time_arr)

    # M: (Nw x (2*K0*Ntau))
    M = np.zeros((Nw, 2 * K0 * Ntau), dtype=np.complex128)

    col = 0
    for tau in time_arr:
        phase = np.exp(-1j * w_arr * tau)   # (Nw,)
        U_delay = U0 * phase[:, None]       # (Nw x K0) element-wise multiply

        # BS output modes at port A and B
        Phi_A = (U_delay + U0) / np.sqrt(2.0)   # (Nw x K0)
        Phi_B = (U_delay - U0) / np.sqrt(2.0)   # (Nw x K0)

        M[:, col:col+K0]     = Phi_A
        M[:, col+K0:col+2*K0] = Phi_B
        col += 2 * K0

    # SVD: M = Uc Σ Vh
    Uc, s, Vh = np.linalg.svd(M, full_matrices=False)

    energy = s**2
    cumsum = np.cumsum(energy) / np.sum(energy)
    K_eff = np.searchsorted(cumsum, 1 - energy_tol) + 1

    return K_eff, s


def _deterimine_K_with_delay(
        R,
        w_arrs,
        K_origin,
        mode_sizes,
        energy_tol=1e-2,
):

    K_new = []

    offset = 0
    for i, Kr in enumerate(K_origin):
        basis_block = R[offset:offset + mode_sizes[i], offset:offset + mode_sizes[i]]

        offset += mode_sizes[i]

        w_FWHM = lib.compute_FWHM(w_arrs[i], np.abs(basis_block[0, :])**2)
        t_fwhm = 4 * np.log(2) / w_FWHM

        K, _ = _estimate_K_for_delay_BS(basis_block.conj().T, w_arrs[i], np.linspace(-t_fwhm/2, t_fwhm/2, np.shape(basis_block)[1]), energy_tol = energy_tol)

        K_new.append(np.max([Kr, K]))

    return K_new


def build_V_from_cov(cov, K_arr, w_arrs, frac = 0.999, consider_delay = True, energy_tol=5e-1, min_keep=1):
    """
    Build reduced covariance matrix and basis from full covariance.

    Returns
    -----
    V_rot_reduced
        reduced covariance matrix after rail-local basis rotation

    basis
        list of basis arrays per rail

    K_per_rail
        list of mode counts per rail after reduction
    """

    N_global = cov.shape[0] // 2

    assert sum(K_arr) == N_global, f"Sum of K_arr must be {N_global}"

    for i in range(len(K_arr)):
        assert w_arrs[i].shape[0] == K_arr[i], f"K_arr[{i}] must be <= {w_arrs[i].shape[0]}"

    R, s_by_rail = _rail_local_basis_from_cov(cov, K_arr)

    S_R = _build_symplectic_channel(R)
    V_rot = S_R @ cov @ S_R.conj().T

    K_per_rail = _auto_K_per_rail_from_rotated_A_balanced(
        V_rot[:N_global, N_global:],
        K_arr,
        frac_cross=frac,
        frac_self=frac,
        min_keep=min_keep,
    )

    # Retain at least min_keep modes on vacuum and near-vacuum rails.
    if min_keep is not None and min_keep > 0:
        K_per_rail = [
            min(max(K, min_keep), K_arr[i])
            for i, K in enumerate(K_per_rail)
        ]

    if consider_delay:
        K_per_rail = _deterimine_K_with_delay(R, w_arrs, K_per_rail, K_arr, energy_tol=energy_tol)

        if min_keep is not None and min_keep > 0:
            K_per_rail = [
                min(max(K, min_keep), K_arr[i])
                for i, K in enumerate(K_per_rail)
            ]

    mode_idx = []
    basis = []
    RT = R.conj().T

    offset = 0
    for i, Kr in enumerate(K_per_rail):
        mode_idx.append(np.arange(offset, offset + Kr))
        basis.append(RT[offset:offset+K_arr[i], offset:offset+Kr])
        offset += K_arr[i]

    V_rot_reduced = lib.get_partial_cov(V_rot, 1,
                                   np.concatenate(mode_idx))

    return V_rot_reduced, basis, K_per_rail


def build_state_from_cov_unreduced(cov, K_arr, freq_grid_arr, Eigen_modes_arr, Rail_number_arr, Last_pos = None, Paths = None):
    """
    Build dict-based state with reduced covariance matrix and basis from full covariance.

    Parameters
    -----
    cov:
        full covariance matrix (2N x 2N)
    K_arr:
        list of internal mode counts per external mode in the original covariance (sum must be N)
    freq_grid_arr:
        list of frequency grids for each external mode
    Eigen_modes_arr:
        list of eigen modes for each external mode. ex) ['TE00', 'TM00', ...]
    Rail_number_arr:
        list of rail numbers for each external mode. 0-indexed.
    Last_pos:
        list of last positions for each external mode. If not applicable, set to None make list of (0, 0).
    Paths:
        list of paths for each rail. If not applicable, set to None make list of empty Path objects.

    Returns
    -----
    state: dict with keys:
        "covariance": Full covariance matrix without reduction\n
        "number_of_modes": K_arr\n
        "frequency_grid": list of frequency grids for each external mode\n
        "Eigen_modes": list of eigen modes for each external mode\n
        "Rail_number": list of rail numbers for each external mode\n
        "Last_pos": Last position of the state in the circuit (if applicable, else all set to (0, 0))\n
        "Paths": list of paths for each rail (if applicable, else all set to empty Path objects)
    """

    assert len(K_arr) == len(freq_grid_arr) == len(Eigen_modes_arr) == len(Rail_number_arr), "Length of K_arr, freq_grid_arr, Eigen_modes_arr, and Rail_number_arr must be the same."

    if Last_pos is None:
        Last_pos = [(0., 0.)] * len(K_arr)
    else:
        assert len(Last_pos) == len(K_arr), "Length of Last_pos must be the same as K_arr."

    number_of_rails = max(Rail_number_arr) + 1

    if Paths is None:
        from phoracle._physics.source_covariance.logical_qst import _LogicalPathStub

        Paths = [_LogicalPathStub() for _ in range(number_of_rails)]
        for idx, path in enumerate(Paths):
            path.movex(Last_pos[idx][0])  # Move to the x-coordinate of the idx-th rail's last position
            path.movey(Last_pos[idx][1])  # Move to the y-coordinate of the idx-th rail's last position
    else:
        assert len(Paths) == number_of_rails, "Length of Paths must be the same as the number of rails."

        Paths = [deepcopy(path) for path in Paths]
        for idx, path in enumerate(Paths):
            dx = Last_pos[idx][0] - path.points[-1][0]
            dy = Last_pos[idx][1] - path.points[-1][1]
            path.movex(dx)  # Move to the x-coordinate of the idx-th rail's last position
            path.movey(dy)  # Move to the y-coordinate of the idx-th rail's last position

    state = {
        "covariance": cov.copy(),
        "number_of_modes": K_arr,
        "frequency_grid": freq_grid_arr,
        "Eigen_modes": Eigen_modes_arr.copy(),
        "Rail_number": Rail_number_arr.copy(),
        "Last_pos": Last_pos.copy(),
        "Paths": deepcopy(Paths)
    }

    return state


def merge_states(state_1, state_2, is_reduced_cov = False):
    """
    Merge two states by taking the direct sum of their covariance matrices and concatenating their frequency grids and bases.
    Rail number is also updated by concatenating and shifting the rail numbers of the second state. (Shift by maximum rail number of the first state + 1 to avoid overlap)

    Parameters
    -----
    state_1:
        dict containing the first state information
    state_2:
        dict containing the second state information
    is_reduced_cov:
        bool indicating whether the covariance matrices are reduced (This is for treating frequency_basis of state, where unreduced state have no frequency_basis key)

    Returns
    -----
    merged_state:
        dict containing the merged state information
    """
    merged_state = deepcopy(state_1)

    # Take the direct sum of the covariance matrices
    merged_state['covariance'] = lib.add_mode(merged_state['covariance'], state_2['covariance'])

    # Concatenate the frequency grids
    merged_state['frequency_grid'] = list(merged_state['frequency_grid']) + list(state_2['frequency_grid'])

    # Concatenate the frequency bases
    if is_reduced_cov:
        merged_state['frequency_basis'] = list(merged_state['frequency_basis']) + list(state_2['frequency_basis'])

    # Update the number of modes
    merged_state['number_of_modes'] = list(merged_state['number_of_modes']) + list(state_2['number_of_modes'])

    # Update the Eigen_modes and Rail_number
    merged_state['Eigen_modes'] = list(merged_state['Eigen_modes']) + list(state_2['Eigen_modes'])

    rail_shift = len(state_1['Rail_number'])
    merged_state['Rail_number'] = list(merged_state['Rail_number']) + [i + rail_shift for i in state_2['Rail_number']]

    # Update the Last_pos
    merged_state['Last_pos'] = list(merged_state['Last_pos']) + list(state_2['Last_pos'])

    # Update the Paths
    merged_state['Paths'] = list(merged_state['Paths']) + list(state_2['Paths'])

    return merged_state


def rearrange_by_Rail_number(state, is_reduced_cov = False):
    """
    Rearrange the state by sorting the modes according to their Rail_number. This involves rearranging the covariance matrix, frequency grids, frequency bases, Eigen_modes, and Rail_number in the state dict. Sort the modes in ascending order of Rail_number.

    Parameters
    -----
    state:
        dict containing the state information
    is_reduced_cov:
        bool indicating whether the covariance matrices are reduced

    Returns
    -----
    rearranged_state:
        dict containing the rearranged state information
    """

    rearranged_state = deepcopy(state)

    arrange_indices = np.argsort(rearranged_state['Rail_number'])

    rearranged_state['covariance'] = lib.get_partial_cov_var(state['covariance'], state['number_of_modes'], arrange_indices)
    rearranged_state['frequency_grid'] = [rearranged_state['frequency_grid'][idx] for idx in arrange_indices]
    rearranged_state['Eigen_modes'] = [rearranged_state['Eigen_modes'][idx] for idx in arrange_indices]
    rearranged_state['Rail_number'] = [rearranged_state['Rail_number'][idx] for idx in arrange_indices]
    rearranged_state['number_of_modes'] = [rearranged_state['number_of_modes'][idx] for idx in arrange_indices]

    # Path object is rail-specified. So index of Path is not changed.

    if is_reduced_cov:
        rearranged_state['frequency_basis'] = [rearranged_state['frequency_basis'][idx] for idx in arrange_indices]

    return rearranged_state
