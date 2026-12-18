"""Grouped photon-number probability kernels."""
import torch


def _resolve_dtypes(dtype=None):
    if dtype is None:
        complex_dtype = torch.complex128
    elif dtype in (torch.complex128, "complex128", "c128", "cdouble"):
        complex_dtype = torch.complex128
    elif dtype in (torch.complex64, "complex64", "c64", "cfloat"):
        complex_dtype = torch.complex64
    else:
        raise ValueError(
            "dtype must be one of: torch.complex128, torch.complex64, "
            "'complex128', 'complex64', 'c128', 'c64'"
        )
    real_dtype = torch.float64 if complex_dtype == torch.complex128 else torch.float32
    return complex_dtype, real_dtype


def _default_device(device=None):
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _to_torch(x, dtype=None, device=None):
    dev = _default_device(device)
    if torch.is_tensor(x):
        t = x.to(device=dev)
        if dtype is not None:
            t = t.to(dtype=dtype)
        return t
    return torch.as_tensor(x, dtype=dtype, device=dev)


def _as_complex(x, complex_dtype, device=None):
    return _to_torch(x, dtype=complex_dtype, device=device)


def _as_int64(x, device=None):
    return _to_torch(x, dtype=torch.int64, device=device)


def _swap_rows_half_torch(A):
    rows = A.shape[-2]
    modes = rows // 2
    if A.ndim == 2:
        return torch.cat((A[modes:, :], A[:modes, :]), dim=0)
    return torch.cat((A[:, modes:, :], A[:, :modes, :]), dim=1)


def _trace_batch_torch(M):
    return torch.diagonal(M, dim1=-2, dim2=-1).sum(dim=-1)


def _precompute_invfactorials_torch(max_n, real_dtype, device=None):
    dev = _default_device(device)
    invfacts = torch.empty(max_n + 1, dtype=real_dtype, device=dev)
    invfacts[0] = 1.0
    cur = 1.0
    for i in range(1, max_n + 1):
        cur /= i
        invfacts[i] = cur
    return invfacts


def _expand_Kvec_to_internal_map(Kvec, device=None):
    Kvec_cpu = Kvec.detach().cpu().tolist() if torch.is_tensor(Kvec) else list(Kvec)
    owner = []
    for i, k in enumerate(Kvec_cpu):
        owner.extend([i] * int(k))
    return torch.tensor(owner, dtype=torch.int64, device=device)


def _build_Ddiag_var_batch_torch(M_internal, Kvec, patterns, complex_dtype, owner=None):
    """
    patterns: [B, spatial]
    returns D_batch: [B, 2*M_internal]
    """
    dev = patterns.device
    if owner is None:
        owner = _expand_Kvec_to_internal_map(Kvec, device=dev)
    D_half = patterns.index_select(dim=1, index=owner)   # [B, M_internal]
    D_half = D_half.to(dtype=complex_dtype)
    return torch.cat((D_half, D_half), dim=1)


def _precompute_g_all_batch_torch(A_sw, D_batch, n_cutoff, complex_dtype, gamma=None):
    """
    A_sw: [N, N]  (already row-swapped A)
    D_batch: [B, N]
    returns g: [B, n_cutoff+1]
    """
    dev = A_sw.device
    B = D_batch.shape[0]
    N = A_sw.shape[0]

    M = D_batch[:, :, None] * A_sw.unsqueeze(0)  # [B, N, N]

    g = torch.empty((B, n_cutoff + 1), dtype=complex_dtype, device=dev)
    g[:, 0] = 1.0 + 0.0j

    P = M.clone()
    traces = torch.empty((B, n_cutoff + 1), dtype=complex_dtype, device=dev)
    traces[:, 0] = N + 0.0j
    for k in range(1, n_cutoff + 1):
        traces[:, k] = _trace_batch_torch(P)
        if k != n_cutoff:
            P = torch.bmm(P, M)

    if gamma is None:
        for k in range(1, n_cutoff + 1):
            g[:, k] = traces[:, k] / (2.0 * k)
        return g

    gamma = gamma.to(dtype=complex_dtype, device=dev).flatten()
    modes = N // 2
    d_x_gamma = torch.empty_like(D_batch)
    d_x_gamma[:, :modes] = D_batch[:, :modes] * gamma[modes:].unsqueeze(0)
    d_x_gamma[:, modes:] = D_batch[:, modes:] * gamma[:modes].unsqueeze(0)

    u = gamma.unsqueeze(0).expand(B, -1).clone()
    for k in range(1, n_cutoff + 1):
        term_gamma = torch.sum(u * d_x_gamma, dim=1)
        g[:, k] = term_gamma / 2.0 + traces[:, k] / (2.0 * k)
        if k != n_cutoff:
            u = torch.bmm(u.unsqueeze(1), M).squeeze(1)

    return g


def _get_f_batch_torch(A_sw, D_batch, n_cutoff, invfacts, complex_dtype, gamma=None):
    """
    A_sw: [N, N] (pre-swapped)
    D_batch: [B, N]
    returns f_vals: [B]
    """
    dev = A_sw.device
    B = D_batch.shape[0]

    g = _precompute_g_all_batch_torch(A_sw, D_batch, n_cutoff, complex_dtype, gamma)  # [B, n_cutoff+1]

    # Reuse buffers for inference; gradients require out-of-place operations.
    differentiable = A_sw.requires_grad or (gamma is not None and gamma.requires_grad)
    if not differentiable:
        cvec = torch.zeros((B, n_cutoff + 1), dtype=complex_dtype, device=dev)
        cvec[:, 0] = 1.0 + 0.0j
        cur = g[:, 1].clone()
        for v in range(1, n_cutoff + 1):
            cvec[:, v] = cur * invfacts[v]
            cur = cur * g[:, 1]

        c_before = torch.empty_like(cvec)
        for i in range(2, n_cutoff + 1):
            limit_j = n_cutoff // i
            if limit_j == 0:
                continue
            c_before.copy_(cvec)
            cur = g[:, i].clone()
            for j in range(1, limit_j + 1):
                val = cur * invfacts[j]
                shift = i * j
                source_end = (n_cutoff + 1) - shift
                cvec[:, shift:] += c_before[:, :source_end] * val[:, None]
                cur = cur * g[:, i]
        return cvec[:, -1]

    # Avoid overwriting tensors needed for the backward pass.
    coefficients = [torch.ones(B, dtype=complex_dtype, device=dev)]
    cur = g[:, 1]
    for v in range(1, n_cutoff + 1):
        coefficients.append(cur * invfacts[v])
        cur = cur * g[:, 1]
    cvec = torch.stack(coefficients, dim=1)

    for i in range(2, n_cutoff + 1):
        limit_j = n_cutoff // i
        if limit_j == 0:
            continue

        c_before = cvec

        cur = g[:, i]
        for j in range(1, limit_j + 1):
            val = cur * invfacts[j]          # [B]
            shift = i * j
            source_end = (n_cutoff + 1) - shift
            contribution = torch.nn.functional.pad(
                c_before[:, :source_end] * val[:, None],
                (shift, 0),
            )
            cvec = cvec + contribution
            cur = cur * g[:, i]

    return cvec[:, -1]


def _calc_det_term_torch(Mat, complex_dtype):
    rows = Mat.shape[0]
    X_Mat = _swap_rows_half_torch(Mat)
    I = torch.eye(rows, dtype=complex_dtype, device=Mat.device)
    Target = I - X_Mat
    sign, logabsdet = torch.linalg.slogdet(Target)
    return torch.sqrt(sign.to(complex_dtype)) * torch.exp(0.5 * logabsdet.to(complex_dtype))


def _calc_prefactor_torch(A, gamma, complex_dtype):
    det_term = _calc_det_term_torch(A, complex_dtype)
    if torch.allclose(gamma, torch.zeros_like(gamma)):
        return det_term

    rows = A.shape[0]
    X_A = _swap_rows_half_torch(A)
    I = torch.eye(rows, dtype=complex_dtype, device=A.device)
    qinv = I - X_A.conj()

    lhs = I - A.conj() @ A
    rhs = gamma.conj() + A.conj() @ gamma
    beta = torch.linalg.solve(lhs, rhs)
    return det_term * torch.exp(-0.5 * (beta @ qinv @ beta.conj()))


def _mixed_radix_patterns_vectorized(start, count, sizes, device=None):
    """
    sizes[i] states per digit, digit range = 0..sizes[i]-1
    returns js: [count, spatial]
    """
    dev = sizes.device if torch.is_tensor(sizes) else _default_device(device)
    sizes = torch.as_tensor(sizes, dtype=torch.int64, device=dev)

    spatial = sizes.numel()
    idx = torch.arange(start, start + count, dtype=torch.int64, device=dev)  # [B]

    strides = torch.empty(spatial, dtype=torch.int64, device=dev)
    strides[-1] = 1
    for i in range(spatial - 2, -1, -1):
        strides[i] = strides[i + 1] * sizes[i + 1]

    return (idx[:, None] // strides[None, :]) % sizes[None, :]


def _root_sum_getDf_coeff_batch_torch(
    A2_sw,
    M_internal,
    Kvec,
    nvec,
    factorials,
    gamma,
    complex_dtype,
    real_dtype,
    batch_patterns=256,
):
    dev = A2_sw.device
    spatial = int(nvec.shape[0])
    orders = nvec + 1

    total = 1
    for i in range(spatial):
        total *= int(orders[i].item())

    n_cutoff = int(nvec.sum().item())
    owner = _expand_Kvec_to_internal_map(Kvec, device=dev)
    total_sum = torch.tensor(0.0 + 0.0j, dtype=complex_dtype, device=dev)

    start = 0
    while start < total:
        Bcur = min(batch_patterns, total - start)
        js = _mixed_radix_patterns_vectorized(start, Bcur, orders, device=dev)

        angles = (
            2.0
            * torch.pi
            * js.to(real_dtype)
            / orders.to(real_dtype).unsqueeze(0)
        )
        patterns = torch.exp(1j * angles).to(complex_dtype)
        phases = torch.prod(patterns ** (-nvec.unsqueeze(0)), dim=1)

        D_batch = _build_Ddiag_var_batch_torch(
            M_internal, Kvec, patterns, complex_dtype, owner=owner
        )
        f_vals = _get_f_batch_torch(
            A2_sw, D_batch, n_cutoff, factorials, complex_dtype, gamma
        )

        total_sum = total_sum + torch.sum(f_vals * phases)
        start += Bcur

    return total_sum / torch.prod(orders.to(real_dtype)).to(complex_dtype)


def Pnn_torch_many_batched_opt(
    A,
    Ns_in,
    nvecs_in,
    device=None,
    dtype=torch.complex128,
    batch_patterns=256,
    return_tensor=False,
    gamma=None,
):
    """Evaluate several coarse-grained PNR patterns with one prefactor.

    ``Pnn_torch_batched_opt`` recomputes the Gaussian vacuum prefactor, which
    contains a dense log-determinant, for every requested output pattern.  A
    measurement sweep keeps ``A`` fixed while changing only ``nvec``.
    This helper prepares the symmetrized adjacency and its
    prefactor once, then evaluates every requested coefficient against that
    shared state.

    Parameters are the same as :func:`Pnn_torch_batched_opt`, except
    ``nvecs_in`` has shape ``[pattern, rail]``.  The returned order matches the
    input order.
    """

    dev = _default_device(device)
    complex_dtype, real_dtype = _resolve_dtypes(dtype)

    A_t = _as_complex(A, complex_dtype, device=dev)
    Ns = _as_int64(Ns_in, device=dev).flatten()
    nvecs = _as_int64(nvecs_in, device=dev)
    if nvecs.ndim == 1:
        nvecs = nvecs.unsqueeze(0)
    if nvecs.ndim != 2 or nvecs.shape[1] != Ns.shape[0]:
        raise ValueError("nvecs must have shape [pattern, len(Ns)]")
    if torch.any(Ns < 0) or torch.any(nvecs < 0):
        raise ValueError("Ns and nvecs must be non-negative")

    internal_modes = int(torch.sum(Ns).item())
    expected_shape = (2 * internal_modes, 2 * internal_modes)
    if tuple(A_t.shape) != expected_shape:
        raise ValueError(f"A shape mismatch: expected {expected_shape}, got {tuple(A_t.shape)}")

    if gamma is None:
        gamma_t = torch.zeros(A_t.shape[0], dtype=complex_dtype, device=dev)
    else:
        gamma_t = _as_complex(gamma, complex_dtype, device=dev).flatten()
        if gamma_t.shape[0] != A_t.shape[0]:
            raise ValueError("gamma length must match A.shape[0]")

    A2 = 0.5 * (A_t + A_t.T)
    A2_sw = _swap_rows_half_torch(A2)
    prefactor = _calc_prefactor_torch(A2, gamma_t, complex_dtype)

    values = []
    for nvec in nvecs:
        photon_count = int(torch.sum(nvec).item())
        if photon_count == 0:
            values.append(prefactor)
            continue
        factorials = _precompute_invfactorials_torch(
            photon_count + 1,
            real_dtype,
            device=dev,
        )
        coefficient = _root_sum_getDf_coeff_batch_torch(
            A2_sw,
            internal_modes,
            Ns,
            nvec,
            factorials,
            gamma_t,
            complex_dtype,
            real_dtype,
            batch_patterns=batch_patterns,
        )
        values.append(prefactor * coefficient)

    out = torch.stack(values)
    if return_tensor:
        return out
    return out.detach().cpu().numpy()
