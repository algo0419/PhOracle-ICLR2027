"""Material-index interpolation used by the source simulator."""
import numpy as np
from scipy.interpolate import RBFInterpolator, RegularGridInterpolator
from scipy.spatial import cKDTree

def get_ND_interpolator(
    points,
    z_param,
    min_cut=0.0,
    max_cut=4.0,
    neighbors=64,
    smoothing=0.0,
    kernel="linear",
    plot=False,
    plot_minmax=False,
    extrapolation="rbf",   # {"rbf", "clip", "nan", "raise", "nearest"}
    return_info=False,
    rbf_kwargs=None,
    trust_radius=None,
    tracking=None,              # None or "continuous_nearest" or "viterbi_nearest"
    track_k=30,
    track_lambda=0.2,
    track_start="nearest",       # "nearest" or "middle"
    track_penalty="index",      # "index" or "value"
):
    """
    Build an N-D interpolator for z_param over points using SciPy RBFInterpolator.

    Parameters
    ----------
    points : (N, D) array_like
        Input coordinates.
    z_param : (N,) array_like
        Target values.
    min_cut, max_cut : float
        Only fit using samples where min_cut <= z_param <= max_cut.
    neighbors, smoothing, kernel : RBFInterpolator args
    plot : bool
        Plot fitted-vs-original on training inputs.
    extrapolation : str
        - "rbf"     : let RBF extrapolate naturally (default)
        - "clip"    : clip input x to training domain (in original units) before evaluating
        - "nan"     : return NaN for any row outside domain
        - "raise"   : raise ValueError if any row outside domain
        - "nearest" : if interp fails or point is outside domain, use nearest-neighbor fallback
    return_info : bool
        If True, also return a dict with fitted metadata.
    rbf_kwargs : dict or None
        Extra kwargs passed to RBFInterpolator (e.g., epsilon, degree, etc.).

    Returns
    -------
    func : callable
        func(x) -> (M,) ndarray
    (optional) info : dict
    """
    points = np.asarray(points, dtype=float)
    z_param = np.asarray(z_param, dtype=float).reshape(-1)

    if points.ndim != 2:
        raise ValueError(f"`points` must be 2D (N, D). Got shape {points.shape}")
    if z_param.shape[0] != points.shape[0]:
        raise ValueError(
            f"`z_param` length must match points N. Got {z_param.shape[0]} vs {points.shape[0]}"
        )
    if not np.all(np.isfinite(points)):
        raise ValueError("`points` contains NaN or inf.")
    if not np.all(np.isfinite(z_param)):
        raise ValueError("`z_param` contains NaN or inf.")

    N, D = points.shape

    # mask for fitting
    mask = (z_param >= min_cut) & (z_param <= max_cut)
    if not np.any(mask):
        raise ValueError("No samples left after applying min_cut/max_cut mask.")

    pts_fit = points[mask]
    z_fit = z_param[mask]

    if pts_fit.shape[0] == 0:
        raise ValueError("No valid fitting samples after masking.")

    # compute normalization stats from the FIT data
    min_vals = np.min(pts_fit, axis=0)
    max_vals = np.max(pts_fit, axis=0)
    spans = max_vals - min_vals
    zero_span_mask = np.isclose(spans, 0.0)
    spans_safe = np.where(zero_span_mask, 1.0, spans)

    def _as_2d_input(x):
        x = np.asarray(x, dtype=float)

        if x.ndim == 0:
            x = x[None, None]
        elif x.ndim == 1:
            if x.shape[0] != D:
                raise ValueError(
                    f"Input dimension mismatch: expected D={D}, got {x.shape[0]}"
                )
            x = x[None, :]
        elif x.ndim != 2:
            raise ValueError(f"Input must be 1D or 2D. Got shape {x.shape}")

        if x.shape[1] != D:
            raise ValueError(
                f"Input dimension mismatch: expected D={D}, got {x.shape[1]}"
            )
        if not np.all(np.isfinite(x)):
            bad = np.argwhere(~np.isfinite(x))
            print(x[bad[:10]])
            raise ValueError(f"Input contains NaN or inf at indices {bad[:10].tolist()}")

        return x

    def _normalize(x):
        x = _as_2d_input(x)
        xn = (x - min_vals) / spans_safe

        if np.any(zero_span_mask):
            xn[:, zero_span_mask] = 0.0

        if not np.all(np.isfinite(xn)):
            bad = np.argwhere(~np.isfinite(xn))
            raise ValueError(
                f"Normalized input contains NaN or inf at indices {bad[:10].tolist()} | "
                f"spans={spans}, spans_safe={spans_safe}"
            )
        return xn

    def _domain_tol(x):
        x = _as_2d_input(x)

        # per-dimension base scale: shape (D,)
        base = np.maximum.reduce([
            np.abs(min_vals),
            np.abs(max_vals),
            np.ones_like(min_vals),
        ])

        # broadcast to query shape: shape (N, D)
        scale = np.maximum(np.abs(x), base[None, :])

        return 1e-12 + 1e-9 * scale

    # domain check / handling (in original units)
    def _outside_domain(x):
        x = _as_2d_input(x)
        tol = _domain_tol(x)

        below = x < (min_vals - tol)
        above = x > (max_vals + tol)

        return np.any(below | above, axis=1)

    def _snap_near_boundary(x):
        x = _as_2d_input(x).copy()
        tol = _domain_tol(x)

        near_low = (x < min_vals) & (x >= min_vals - tol)
        near_high = (x > max_vals) & (x <= max_vals + tol)

        min_b = np.broadcast_to(min_vals, x.shape)
        max_b = np.broadcast_to(max_vals, x.shape)

        x[near_low] = min_b[near_low]
        x[near_high] = max_b[near_high]

        return x

    def _apply_extrapolation_policy(x):
        x = _as_2d_input(x)

        # Remove floating-point boundary error.
        x = _snap_near_boundary(x)

        out = _outside_domain(x)

        if extrapolation == "rbf":
            return x, out

        if extrapolation == "clip":
            x_clipped = np.clip(x, min_vals, max_vals)
            return x_clipped, out

        if extrapolation == "nan":
            return x, out

        if extrapolation == "raise":
            if np.any(out):
                bad_idx = np.where(out)[0][:10]
                raise ValueError(
                    f"Input contains points outside the training domain. bad rows={bad_idx.tolist()}"
                )
            return x, out

        if extrapolation == "nearest":
            return x, out

        raise ValueError(f"Unknown extrapolation='{extrapolation}'")

    rbf_kwargs = {} if rbf_kwargs is None else dict(rbf_kwargs)

    # Bound the requested neighbor count.
    if neighbors is None:
        neighbors_eff = None
    else:
        neighbors_eff = min(int(neighbors), len(pts_fit))
        if neighbors_eff < 1:
            raise ValueError("`neighbors` must be >= 1 after masking.")

    pts_fit_norm = _normalize(pts_fit)
    tree = cKDTree(pts_fit_norm)
    robust_cache = {}
    robust_cache_maxsize = 16384

    robust_local = kernel == "robust_quadratic"

    if robust_local:
        interp = None
    else:
        interp = RBFInterpolator(
            pts_fit_norm,
            z_fit,
            neighbors=neighbors_eff,
            smoothing=smoothing,
            kernel=kernel,
            **rbf_kwargs,
        )

    # nearest fallback
    def _nearest_predict(x):
        x = _as_2d_input(x)
        xn = _normalize(x)
        # brute force nearest
        dist2 = np.sum((xn[:, None, :] - pts_fit_norm[None, :, :]) ** 2, axis=2)
        idx = np.argmin(dist2, axis=1)
        return z_fit[idx]

    def _nearest_dist(x):
        x = _as_2d_input(x)
        xn = _normalize(x)
        dist2 = np.sum((xn[:, None, :] - pts_fit_norm[None, :, :]) ** 2, axis=2)
        return np.sqrt(np.min(dist2, axis=1))

    def _robust_local_quadratic_predict(x):
        """Predict with a locally weighted quadratic fit robust to bad samples."""
        xn = _normalize(x)
        unique_xn, inverse = np.unique(xn, axis=0, return_inverse=True)
        keys = [row.tobytes() for row in unique_xn]
        unique_predictions = np.empty(len(unique_xn), dtype=float)
        missing = []

        for row, key in enumerate(keys):
            if key in robust_cache:
                unique_predictions[row] = robust_cache[key]
            else:
                missing.append(row)

        if not missing:
            return unique_predictions[inverse]

        missing = np.asarray(missing, dtype=int)
        query_xn = unique_xn[missing]
        varying_cols = np.where(~zero_span_mask)[0]
        n_varying = len(varying_cols)
        n_terms = 1 + n_varying + n_varying * (n_varying + 1) // 2

        if neighbors_eff is None:
            k = len(pts_fit_norm)
        else:
            k = min(neighbors_eff, len(pts_fit_norm))

        if k < n_terms:
            raise ValueError(
                "robust_quadratic requires at least "
                f"{n_terms} neighbors for {n_varying} varying dimensions; got {k}."
            )

        distances, indices = tree.query(query_xn, k=k)
        if k == 1:
            distances = distances[:, None]
            indices = indices[:, None]

        for row, (query, dist, neighbor_idx) in enumerate(
            zip(query_xn, distances, indices)
        ):
            delta = (
                pts_fit_norm[neighbor_idx][:, varying_cols]
                - query[varying_cols]
            )
            columns = [np.ones(k)]
            columns.extend(delta[:, j] for j in range(n_varying))
            columns.extend(
                delta[:, j] * delta[:, ell]
                for j in range(n_varying)
                for ell in range(j, n_varying)
            )
            design = np.column_stack(columns)
            local_z = z_fit[neighbor_idx]

            radius = max(float(dist[-1]), np.finfo(float).eps)
            weights = np.exp(-(dist / radius) ** 2)

            # Initial spatial fit plus three Tukey-biweight robust fits.
            for iteration in range(4):
                weighted_design = design * weights[:, None]
                coefficients = np.linalg.lstsq(
                    weighted_design,
                    local_z * weights,
                    rcond=1e-12,
                )[0]

                if iteration == 3:
                    break

                residual = local_z - design @ coefficients
                residual_center = np.median(residual)
                mad = 1.4826 * np.median(
                    np.abs(residual - residual_center)
                )
                mad = max(float(mad), np.finfo(float).eps)
                scaled = np.abs(residual - residual_center) / (4.685 * mad)
                robust_weights = np.where(
                    scaled < 1.0,
                    (1.0 - scaled**2) ** 2,
                    0.0,
                )
                weights *= robust_weights

                if not np.any(weights):
                    weights = np.exp(-(dist / radius) ** 2)
                    break

            # Centering the polynomial at the query makes its intercept the prediction.
            unique_row = missing[row]
            prediction = coefficients[0]
            unique_predictions[unique_row] = prediction

            if len(robust_cache) >= robust_cache_maxsize:
                robust_cache.pop(next(iter(robust_cache)))
            robust_cache[keys[unique_row]] = prediction

        return unique_predictions[inverse]

    def _continuous_nearest_predict(x, return_indices=False):
        """
        Sequence-aware nearest prediction.

        Assumes that the query order is physically meaningful, e.g. samples
        along a path. This suppresses branch hopping by penalizing jumps in
        the selected training index.
        """
        x = _as_2d_input(x)
        xn = _normalize(x)

        M = len(xn)
        if M == 0:
            y = np.array([], dtype=float)
            selected = np.array([], dtype=int)
            return (y, selected) if return_indices else y

        k_eff = min(int(track_k), len(z_fit))
        if k_eff < 1:
            raise ValueError("track_k must be >= 1")

        d, cand = tree.query(xn, k=k_eff)

        if k_eff == 1:
            d = d[:, None]
            cand = cand[:, None]

        selected = np.empty(M, dtype=int)

        z_scale = np.ptp(z_fit)
        if np.isclose(z_scale, 0.0):
            z_scale = 1.0

        def choose_candidate(i, prev_idx):
            dist_cost = d[i]

            if track_penalty == "index":
                # assumes neighboring rows in the fitted dataset are physically related
                jump_cost = np.abs(cand[i] - prev_idx) / max(len(z_fit) - 1, 1)

            elif track_penalty == "value":
                # suppress jumps in z value instead of raw training row index
                jump_cost = np.abs(z_fit[cand[i]] - z_fit[prev_idx]) / z_scale

            else:
                raise ValueError("track_penalty must be 'index' or 'value'")

            cost = dist_cost + track_lambda * jump_cost
            return cand[i, np.argmin(cost)]

        if track_start == "nearest":
            selected[0] = cand[0, 0]

            for i in range(1, M):
                selected[i] = choose_candidate(i, selected[i - 1])

        elif track_start == "middle":
            mid = M // 2
            selected[mid] = cand[mid, 0]

            for i in range(mid + 1, M):
                selected[i] = choose_candidate(i, selected[i - 1])

            for i in range(mid - 1, -1, -1):
                selected[i] = choose_candidate(i, selected[i + 1])

        else:
            raise ValueError("track_start must be 'nearest' or 'middle'")

        y = z_fit[selected]

        if return_indices:
            return y, selected

        return y

    def _viterbi_nearest_predict(x, return_indices=False):
        """
        Globally optimized sequence-aware nearest prediction.

        Unlike continuous_nearest, this does not depend on the forward starting point.
        It finds the candidate sequence minimizing

            sum_i distance(query_i, candidate_i)
            + track_lambda * sum_i transition_cost(candidate_{i-1}, candidate_i)

        This suppresses branch hopping without forward-direction hysteresis.
        """
        x = _as_2d_input(x)
        xn = _normalize(x)

        M = len(xn)
        if M == 0:
            y = np.array([], dtype=float)
            selected = np.array([], dtype=int)
            return (y, selected) if return_indices else y

        k_eff = min(int(track_k), len(z_fit))
        if k_eff < 1:
            raise ValueError("track_k must be >= 1")

        d, cand = tree.query(xn, k=k_eff)

        if k_eff == 1:
            d = d[:, None]
            cand = cand[:, None]

        K = cand.shape[1]

        z_scale = np.ptp(z_fit)
        if np.isclose(z_scale, 0.0):
            z_scale = 1.0

        def transition_cost(prev_cand, curr_cand):
            """
            prev_cand: shape (Kprev,)
            curr_cand: shape (Kcurr,)
            returns: shape (Kprev, Kcurr)
            """
            if track_penalty == "index":
                return np.abs(
                    curr_cand[None, :] - prev_cand[:, None]
                ) / max(len(z_fit) - 1, 1)

            elif track_penalty == "value":
                return np.abs(
                    z_fit[curr_cand][None, :] - z_fit[prev_cand][:, None]
                ) / z_scale

            else:
                raise ValueError("track_penalty must be 'index' or 'value'")

        # Dynamic programming
        dp = np.zeros((M, K), dtype=float)
        back = np.zeros((M, K), dtype=int)

        # No arbitrary starting index: first row cost is just unary distance.
        dp[0, :] = d[0, :]

        for i in range(1, M):
            trans = track_lambda * transition_cost(cand[i - 1], cand[i])
            cost = dp[i - 1, :, None] + trans

            back[i, :] = np.argmin(cost, axis=0)
            dp[i, :] = d[i, :] + cost[back[i, :], np.arange(K)]

        # Backtrack
        pos = np.zeros(M, dtype=int)
        pos[-1] = np.argmin(dp[-1, :])

        for i in range(M - 1, 0, -1):
            pos[i - 1] = back[i, pos[i]]

        selected = cand[np.arange(M), pos]
        y = z_fit[selected]

        if return_indices:
            return y, selected

        return y

    def func(x):
        x2, out = _apply_extrapolation_policy(x)

        if tracking == "continuous_nearest":
            y, selected = _continuous_nearest_predict(x2, return_indices=True)

            func.last_track_indices = selected
            func.last_track_values = y
            func.last_tracking = "continuous_nearest"

            return y

        elif tracking in ["viterbi_nearest", "global_nearest"]:
            y, selected = _viterbi_nearest_predict(x2, return_indices=True)

            func.last_track_indices = selected
            func.last_track_values = y
            func.last_tracking = "viterbi_nearest"

            return y

        elif tracking is not None:
            raise ValueError(f"Unknown tracking={tracking}")

        elif tracking is not None:
            raise ValueError(f"Unknown tracking={tracking}")

        if robust_local:
            y = _robust_local_quadratic_predict(x2)
        else:
            try:
                xn = _normalize(x2)
                y = interp(xn).reshape(-1)
            except Exception as e:
                if extrapolation == "nearest":
                    y = _nearest_predict(x2).reshape(-1)
                else:
                    raise ValueError(
                        f"Interpolator evaluation failed: {type(e).__name__}: {e}"
                    ) from e

        if extrapolation == "nan":
            y = y.astype(float, copy=False)
            y[out] = np.nan

        elif extrapolation == "nearest":
            if np.any(out):
                y = np.asarray(y).reshape(-1)
                y[out] = _nearest_predict(x2[out])

        # Use nearest-neighbor fallback outside the point cloud.
        if trust_radius is not None:
            dist_near = _nearest_dist(x2)
            far = dist_near > trust_radius
            if np.any(far):
                y = np.asarray(y).reshape(-1)
                y[far] = _nearest_predict(x2[far])

        return y

    if plot:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 1, figsize=(6, 2))
        ax.scatter(np.arange(N), z_param, label="Origin", s=8, alpha=0.6)
        y_fit_all = func(points)
        ax.scatter(np.arange(N), y_fit_all, label="Fitted", s=8, alpha=0.6)
        if plot_minmax:
            ax.axhline(min_cut, ls="--", lw=1)
            ax.axhline(max_cut, ls="--", lw=1)
        ax.legend()
        plt.tight_layout()
        plt.show()

    if return_info:
        info = dict(
            mask=mask,
            min_vals=min_vals,
            max_vals=max_vals,
            spans=spans,
            zero_span_mask=zero_span_mask,
            kernel=kernel,
            neighbors=neighbors,
            neighbors_eff=neighbors_eff,
            smoothing=smoothing,
            extrapolation=extrapolation,
            rbf_kwargs=rbf_kwargs,
            trust_radius=trust_radius,
            tracking=tracking,
            track_k=track_k,
            track_lambda=track_lambda,
            track_start=track_start,
            track_penalty=track_penalty,
        )
        return func, info

    return func

def get_ND_interpolator_fixed(
    points,
    z_param,
    fixed_cols=None,
    fixed_values=None,
    fixed_atol=None,
    fixed_rtol=1e-8,
    active_cols=None,
    min_cut=0.0,
    max_cut=4.0,
    neighbors=64,
    smoothing=0.0,
    kernel="linear",
    plot=False,
    plot_minmax=False,
    extrapolation="clip",
    return_info=False,
    rbf_kwargs=None,
    validate_fixed_input=True,
    trust_radius=None,
    tracking=None,              # None or "continuous_nearest" or "viterbi_nearest"
    track_k=30,
    track_lambda=0.2,
    track_start="nearest",       # "nearest" or "middle"
    track_penalty="index",      # "index" or "value"
):
    """
    N-D interpolator with fixed-parameter filtering.

    points: full dataset vertices, shape (N, D)
    z_param: target values, shape (N,)

    fixed_cols / fixed_values:
        Dataset is first filtered by these fixed parameter values.

    active_cols:
        Columns actually used for interpolation.
        If None, use all columns except fixed_cols.

    Returned function accepts full-D input.
    Internally it extracts active_cols and evaluates the filtered interpolator.
    """

    points = np.asarray(points, dtype=float)
    z_param = np.asarray(z_param, dtype=float).reshape(-1)

    if points.ndim != 2:
        raise ValueError(f"`points` must be 2D. Got {points.shape}")

    if len(points) != len(z_param):
        raise ValueError("points and z_param length mismatch")

    N, D = points.shape

    mask = np.ones(N, dtype=bool)

    # -----------------------------
    # 1) fixed parameter filtering
    # -----------------------------
    if fixed_cols is not None:
        fixed_cols = np.asarray(fixed_cols, dtype=int)

        if fixed_values is None:
            raise ValueError("fixed_values must be provided when fixed_cols is used")

        fixed_values = np.asarray(fixed_values, dtype=float)

        if len(fixed_cols) != len(fixed_values):
            raise ValueError("fixed_cols and fixed_values length mismatch")

        if fixed_atol is None:
            fixed_atol = np.full(len(fixed_cols), 1e-12, dtype=float)
        else:
            fixed_atol = np.asarray(fixed_atol, dtype=float)

        if len(fixed_atol) != len(fixed_cols):
            raise ValueError("fixed_atol and fixed_cols length mismatch")

        for i, col in enumerate(fixed_cols):
            m = np.isclose(
                points[:, col],
                fixed_values[i],
                rtol=fixed_rtol,
                atol=fixed_atol[i],
            )
            mask &= m

    # -----------------------------
    # 2) z cut
    # -----------------------------
    mask &= (z_param >= min_cut) & (z_param <= max_cut)

    if not np.any(mask):
        raise ValueError(
            "No samples left after fixed filtering and min/max cut. "
            "Check fixed_cols, fixed_values, tolerance, or parameter order."
        )

    pts_filtered = points[mask]
    z_filtered = z_param[mask]

    # -----------------------------
    # 3) active columns
    # -----------------------------
    if active_cols is None:
        if fixed_cols is None:
            active_cols = np.arange(D)
        else:
            active_cols = np.array([i for i in range(D) if i not in set(fixed_cols)])
    else:
        active_cols = np.asarray(active_cols, dtype=int)

    pts_active = pts_filtered[:, active_cols]


    for col in active_cols:
        vals = pts_filtered[:, col]

    # -----------------------------
    # 4) build base interpolator
    # -----------------------------

    if neighbors is None:
        neighbors_eff = None
    else:
        neighbors_eff = min(int(neighbors), len(z_filtered))
        if neighbors_eff < 1:
            raise ValueError("`neighbors` must be >= 1 after masking.")
    base_func = get_ND_interpolator(
        pts_active,
        z_filtered,
        min_cut=min_cut,
        max_cut=max_cut,
        neighbors=neighbors_eff,
        smoothing=smoothing,
        kernel=kernel,
        plot=plot,
        plot_minmax=plot_minmax,
        extrapolation=extrapolation,
        return_info=False,
        rbf_kwargs=rbf_kwargs,
        trust_radius=trust_radius,
        tracking=tracking,
        track_k=track_k,
        track_lambda=track_lambda,
        track_start=track_start,
        track_penalty=track_penalty
    )

    def func(x):
        x = np.asarray(x, dtype=float)

        if x.ndim == 1:
            x = x[None, :]

        # full-D input
        if x.shape[1] >= max(max(active_cols), max(fixed_cols)) + 1:
            if validate_fixed_input and fixed_cols is not None:
                for i, col in enumerate(fixed_cols):
                    ok = np.isclose(
                        x[:, col],
                        fixed_values[i],
                        rtol=fixed_rtol,
                        atol=fixed_atol[i],
                    )

                    if not np.all(ok):
                        bad = np.where(~ok)[0][:10]
                        raise ValueError(
                            f"Input fixed parameter mismatch at col={col}. "
                            f"Expected {fixed_values[i]}, "
                            f"got examples {x[bad, col]}. "
                            f"Bad rows={bad.tolist()}"
                        )

            x_active = x[:, active_cols]

        # direct active-dimensional input
        elif x.shape[1] == len(active_cols):
            x_active = x

        else:
            raise ValueError(
                f"Input shape {x.shape} incompatible with active_cols={active_cols}"
            )

        return base_func(x_active)

    if return_info:
        info = dict(
            mask=mask,
            fixed_cols=fixed_cols,
            fixed_values=fixed_values if fixed_cols is not None else None,
            fixed_atol=fixed_atol if fixed_cols is not None else None,
            fixed_rtol=fixed_rtol,
            active_cols=active_cols,
            selected_points=len(z_filtered),
        )
        return func, info

    return func

def get_ND_interpolator_multislice(
    points,
    z_param,
    fixed_cols=None,
    active_cols=None,
    fixed_atol=None,
    fixed_rtol=1e-8,
    fixed_values_list=None,
    fixed_policy="raise",  # {"raise", "nearest"}
    case_decimals=15,
    min_cut=0.0,
    max_cut=4.0,
    neighbors=64,
    smoothing=0.0,
    kernel="linear",
    plot=False,
    plot_minmax=False,
    extrapolation="clip",
    return_info=False,
    rbf_kwargs=None,
    trust_radius=None,
    tracking=None,              # None or "continuous_nearest" or "viterbi_nearest"
    track_k=30,
    track_lambda=0.2,
    track_start="nearest",       # "nearest" or "middle"
    track_penalty="index",      # "index" or "value"
):
    """
    Full-D callable interpolator with internal fixed-parameter dispatch.

    Example:
        fixed_cols=[0] means wavelength is used only to choose the slice.
        active_cols=[1,2,3,4,5,6] means interpolation itself ignores wavelength.

    Returned func accepts full-D input.
    """

    points = np.asarray(points, dtype=float)
    z_param = np.asarray(z_param, dtype=float).reshape(-1)

    if points.ndim != 2:
        raise ValueError(f"`points` must be 2D. Got {points.shape}")
    if len(points) != len(z_param):
        raise ValueError("points and z_param length mismatch")

    N, D = points.shape

    if fixed_cols is None or len(fixed_cols) == 0:
        return get_ND_interpolator(
            points,
            z_param,
            min_cut=min_cut,
            max_cut=max_cut,
            neighbors=neighbors,
            smoothing=smoothing,
            kernel=kernel,
            plot=plot,
            plot_minmax=plot_minmax,
            extrapolation=extrapolation,
            return_info=return_info,
            rbf_kwargs=rbf_kwargs,
            trust_radius=trust_radius,
            tracking=tracking,
            track_k=track_k,
            track_lambda=track_lambda,
            track_start=track_start,
            track_penalty=track_penalty
        )

    fixed_cols = np.asarray(fixed_cols, dtype=int)

    if active_cols is None:
        fixed_set = set(fixed_cols.tolist())
        active_cols = np.array([i for i in range(D) if i not in fixed_set], dtype=int)
    else:
        active_cols = np.asarray(active_cols, dtype=int)

    if fixed_atol is None:
        fixed_atol = np.full(len(fixed_cols), 1e-12, dtype=float)
    else:
        fixed_atol = np.asarray(fixed_atol, dtype=float)
        if fixed_atol.ndim == 0:
            fixed_atol = np.full(len(fixed_cols), float(fixed_atol))

    if len(fixed_atol) != len(fixed_cols):
        raise ValueError("fixed_atol length must match fixed_cols length")

    z_mask = (z_param >= min_cut) & (z_param <= max_cut)

    if not np.any(z_mask):
        raise ValueError("No valid z samples after min_cut/max_cut.")

    # --------------------------------------------------
    # Infer available fixed cases from dataset
    # --------------------------------------------------
    if fixed_values_list is None:
        fixed_data = points[z_mask][:, fixed_cols]

        # group nearly-identical fixed cases by rounded key
        rounded = np.round(fixed_data, case_decimals)
        unique_keys, inv = np.unique(rounded, axis=0, return_inverse=True)

        cases = []
        for i in range(len(unique_keys)):
            # representative actual value
            cases.append(np.median(fixed_data[inv == i], axis=0))

        cases = np.asarray(cases, dtype=float)

    else:
        cases = np.asarray(fixed_values_list, dtype=float)
        if cases.ndim == 1:
            cases = cases[None, :]

        if cases.shape[1] != len(fixed_cols):
            raise ValueError("fixed_values_list shape mismatch with fixed_cols")

    if len(cases) == 0:
        raise ValueError("No fixed cases found.")


    cache = {}

    def _case_key(case):
        return tuple(np.round(case, case_decimals).tolist())

    def _mask_for_case(case):
        m = z_mask.copy()

        for i, col in enumerate(fixed_cols):
            m &= np.isclose(
                points[:, col],
                case[i],
                rtol=fixed_rtol,
                atol=fixed_atol[i],
            )

        return m

    def _build_case_interpolator(case):
        key = _case_key(case)

        if key in cache:
            return cache[key]

        m = _mask_for_case(case)

        if not np.any(m):
            raise ValueError(f"No samples for fixed case {case}")

        pts_sub = points[m][:, active_cols]
        z_sub = z_param[m]

        if len(z_sub) < 2:
            raise ValueError(f"Too few samples for fixed case {case}: {len(z_sub)}")


        if neighbors is None:
            neighbors_eff = None
        else:
            neighbors_eff = min(int(neighbors), len(z_sub))
            if neighbors_eff < 1:
                raise ValueError("`neighbors` must be >= 1 after masking.")

        base_func = get_ND_interpolator(
            pts_sub,
            z_sub,
            min_cut=min_cut,
            max_cut=max_cut,
            neighbors=neighbors_eff,
            smoothing=smoothing,
            kernel=kernel,
            plot=plot,
            plot_minmax=plot_minmax,
            extrapolation=extrapolation,
            return_info=False,
            rbf_kwargs=rbf_kwargs,
            trust_radius=trust_radius,
            tracking=tracking,
            track_k=track_k,
            track_lambda=track_lambda,
            track_start=track_start,
            track_penalty=track_penalty
        )

        cache[key] = base_func
        return base_func

    def _match_case(x_fixed):
        close = np.ones(len(cases), dtype=bool)

        for j in range(len(fixed_cols)):
            close &= np.isclose(
                cases[:, j],
                x_fixed[j],
                rtol=fixed_rtol,
                atol=fixed_atol[j],
            )

        candidate_idx = np.where(close)[0]

        if len(candidate_idx) > 0:
            # if multiple due to loose tolerance, choose nearest
            cand = cases[candidate_idx]
            scale = np.maximum(
                np.ptp(cases, axis=0),
                fixed_atol + fixed_rtol * np.maximum(np.abs(x_fixed), 1.0),
            )
            scale = np.where(np.isclose(scale, 0), 1.0, scale)

            dist2 = np.sum(((cand - x_fixed) / scale) ** 2, axis=1)
            return cases[candidate_idx[np.argmin(dist2)]]

        if fixed_policy == "nearest":
            scale = np.maximum(
                np.ptp(cases, axis=0),
                fixed_atol + fixed_rtol * np.maximum(np.abs(x_fixed), 1.0),
            )
            scale = np.where(np.isclose(scale, 0), 1.0, scale)

            dist2 = np.sum(((cases - x_fixed) / scale) ** 2, axis=1)
            return cases[np.argmin(dist2)]

        if fixed_policy == "raise":
            raise ValueError(
                f"No matching fixed case for input fixed values {x_fixed}. "
                f"Available cases are {cases}."
            )

        raise ValueError(f"Unknown fixed_policy={fixed_policy}")

    def func(x):
        x = np.asarray(x, dtype=float)

        if x.ndim == 1:
            x = x[None, :]

        # full-D input: normal case from get_idx_along_path_on_wafer
        if x.shape[1] >= max(np.max(active_cols), np.max(fixed_cols)) + 1:
            x_fixed = x[:, fixed_cols]
            x_active = x[:, active_cols]

            out = np.empty(len(x), dtype=float)
            unique_fixed, fixed_inverse = np.unique(
                x_fixed,
                axis=0,
                return_inverse=True,
            )
            groups = {}
            group_cases = {}

            for unique_row, xf in enumerate(unique_fixed):
                case = _match_case(xf)
                key = _case_key(case)
                groups.setdefault(key, []).append(
                    np.flatnonzero(fixed_inverse == unique_row)
                )
                group_cases[key] = case

            # Evaluate each complete fixed-parameter slice exactly once.
            for key, inds_parts in groups.items():
                inds = np.concatenate(inds_parts)
                case = group_cases[key]
                base_func = _build_case_interpolator(case)
                out[inds] = base_func(x_active[inds])

            return out

        # active-dimensional direct input only allowed when there is one case
        elif x.shape[1] == len(active_cols):
            if len(cases) != 1:
                raise ValueError(
                    "Active-dimensional input is ambiguous because multiple fixed cases exist. "
                    "Pass full-D input instead."
                )

            base_func = _build_case_interpolator(cases[0])
            return base_func(x)

        else:
            raise ValueError(
                f"Input shape {x.shape} incompatible with fixed_cols={fixed_cols} "
                f"and active_cols={active_cols}"
            )

    # attach debugging info
    func.cases = cases
    func.cache = cache
    func.fixed_cols = fixed_cols
    func.active_cols = active_cols

    if return_info:
        info = dict(
            cases=cases,
            fixed_cols=fixed_cols,
            active_cols=active_cols,
            fixed_atol=fixed_atol,
            fixed_rtol=fixed_rtol,
            fixed_policy=fixed_policy,
            cache=cache,
        )
        return func, info

    return func
