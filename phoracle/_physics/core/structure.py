"""Poled waveguide construction for SPDC."""
import numpy as np
from typing import Callable
from scipy.special import erf
from functools import partial


class Waveguide:
    def __init__(self, length):
        self.length = length
        self._poling = lambda z: np.ones_like(np.asarray(z, dtype=float))
        self._poling_domain = None # Poling edge positions including 0, L

        self.z_eps = 1e-19

    def generate_periodic_poling(self, Lambda:float):
        half = Lambda / 2.0
        self._poling = lambda z: np.where(np.mod(z, Lambda) < half, 1.0, -1.0)

        self._poling_domain = np.arange(0.0 + self.z_eps, self.length + half - self.z_eps, half)
        print(f"(Waveguide) Poling Succeed: Λ = {round(Lambda*1e+6,2)} μm")

    def generate_partial_periodic_poling(self, Lambda:float,
                                         z_range:tuple[float, float]):
        z0, z1 = map(float, z_range)
        if z1 < z0: raise ValueError("(Waveguide) Poling Failed: z_range[1] <= z_range[0]")

        half = Lambda / 2.0
        def poling(z):
            z = np.asarray(z, dtype=float)
            in_region = (z >= z0) & (z <= z1)
            periodic = np.where(np.mod(z, Lambda) < half, 1.0, -1.0)
            return np.where(in_region, periodic, 0.0)
        self._poling = poling

        self._poling_domain = np.arange(z0 + self.z_eps, z1 + half - self.z_eps, half)

        if self._poling_domain[0] > 0.0:
            self._poling_domain = np.concatenate(([0.0], self._poling_domain))
        if self._poling_domain[-1] < self.length:
            self._poling_domain = np.concatenate((self._poling_domain, [self.length]))

        print(f"(Waveguide) Poling Succeed: Λ = {round(Lambda*1e+6,2)} μm in z⊂[{round(z0*1e+3,2)} mm, {round(z1*1e+3,2)} mm]")

    def generate_optimized_poling(self, dk_function:Callable, target_function:Callable = None, div_by:int = 1, verbose = True):
        """
        Optimize the poling to follow target_function(z0) = int_0^(z0) dz Phi(z) e^{i*dk*dz}

        Parameters
        ------
        dk_function: function
            phase_mismatch function as function of z

        target_function: function
            target phase accumulation function as function of z. If None, Gaussian accumulation (error function) is set

        div_by: int
            divide target_function to consider nonlinearity degradation due to unperiodic poling
        """
        def target_default(x, L):
            # x can be scalar or numpy array
            return -1*np.sqrt(2/np.pi)*(L/4)*(erf((L-2*x)/(2*np.sqrt(2)*L/4))-erf(np.sqrt(2)))

        #region optimize function
        def u(x, p, w, dk, ind):
            p  = np.asarray(p, dtype=float)
            w  = np.asarray(w, dtype=float)
            dk = np.asarray(dk, dtype=float)

            domain_edges = np.concatenate(([0.0], np.cumsum(w)))
            N = len(w)
            decided_N = min(len(p), N)

            if x <= 0:
                return 0.0 + 0.0j
            total_length = domain_edges[-1]
            if x >= total_length:
                idx = N - 1
                partial_end = total_length
            else:
                idx = np.searchsorted(domain_edges, x, side='right') - 1
                idx = max(idx, 0)
                partial_end = x

            # ---- full domains: 0 .. idx-1
            full_sum = 0.0 + 0.0j
            if idx > 0:
                i_full   = np.arange(idx)
                a = domain_edges[i_full]
                b = domain_edges[i_full + 1]

                # Use the specified polarity, then +1 beyond its defined range.
                pol_full = np.ones_like(i_full, dtype=float)
                if decided_N > 0:
                    n_avail = min(decided_N, idx)
                    pol_full[:n_avail] = p[:n_avail]

                dk_full = dk[i_full]

                mask_zero = (dk_full == 0.0)
                if np.any(mask_zero):
                    full_sum += np.sum(pol_full[mask_zero] * (b[mask_zero] - a[mask_zero]))
                if np.any(~mask_zero):
                    ii = np.where(~mask_zero)[0]
                    full_sum += np.sum(
                        pol_full[ii] *
                        (np.exp(-1j * dk_full[ii] * a[ii]) - np.exp(-1j * dk_full[ii] * b[ii])) /
                        (1j * dk_full[ii])
                    )

            # ---- partial domain: idx
            a_idx = domain_edges[idx]
            # Use the specified polarity when available.
            pol_idx = p[idx] if idx < decided_N else 1.0

            dk_idx  = dk[idx]

            if partial_end <= a_idx:
                partial = 0.0 + 0.0j
            elif dk_idx == 0.0:
                partial = pol_idx * (partial_end - a_idx)
            else:
                partial = pol_idx * (np.exp(-1j*dk_idx*a_idx) - np.exp(-1j*dk_idx*partial_end)) / (1j*dk_idx)

            return full_sum + partial

        def refree(ref, val, p, du):
            e = ref - val
            if np.abs(e) <= du:
                p.append(1)
                p.append(1)
                return p
            elif e > du:
                p.append(1)
                p.append(-1)
                return p
            elif e < -du:
                p.append(-1)
                p.append(1)
                return p

            raise(Exception)

        def optimize(w_arr, dk_arr, target_function:Callable):
            """
            Choose poling directions to follow target_function.
            w_arr : block-level coherence lengths (len M)
            dk_arr: block-level dk (len M)
            Returns p_opt, a list of domain polarities.
            """
            p_opt = []
            # Each block contains two domains of length w_arr[i].
            pos_list = np.concatenate(([0], np.cumsum(2 * w_arr)))
            w_domain = np.repeat(w_arr, 2)      # domain-level lengths
            dk_domain = np.repeat(dk_arr, 2)    # domain-level dks

            for i, pos in enumerate(pos_list[:-1]):
                w = w_arr[i]
                dk = dk_arr[i]
                du = 2 * w / np.pi
                if i == 0:
                    ref = target_function(w)
                    val = 0
                    refree(ref, val, p_opt, du)
                else:
                    ref = target_function(pos + 3 * w / 2)
                    val = np.abs(u(pos - w / 2, p_opt, w_domain, dk_domain, i))
                    refree(ref, val, p_opt, du)
            return p_opt
        #endregion

        L_target = self.length

        z0 = .0
        w_arr = []
        dk_arr = []

        while z0 < L_target:
            dk = dk_function(z0)
            w = np.pi / dk
            w_arr.append(w)
            dk_arr.append(dk)
            z0 += 2*w

        w_arr = np.array(w_arr)
        dk_arr = np.array(dk_arr)

        w_arr = np.round(w_arr * 1e6, 4) * 1e-6

        L = 2.0 * np.sum(w_arr)
        du = 2 * w_arr / np.pi

        if target_function == None:
            target_function_adj = partial(lambda z: target_default(z, L) / div_by)
        else:
            target_function_adj = lambda z: target_function(z) / div_by

        # Optimize
        p_opt = optimize(w_arr, dk_arr, target_function_adj)

        pos_list_opt_half = np.concatenate(([0], np.cumsum(np.repeat(w_arr, 2)), [L + np.mean(w_arr)]))

        p_opt_extended = np.concatenate(([p_opt[0]], p_opt, [p_opt[-1]]))

        self.length = L
        self._poling = lambda z: p_opt_extended[np.searchsorted(pos_list_opt_half, z, side='left')]
        self._poling_domain = pos_list_opt_half
        self.p_opt = p_opt

        if verbose:
            print("Poling periods (μm): ", 2*w_arr*1e6)
            print("Mean poling period (μm): ", 2*np.mean(w_arr)*1e6)
            print("Device length (mm): ", L * 1e3)

    def generate_arbitrary_poling(self, poling_function:Callable, poling_domain):
        """
        Parameters
        -----
        poling_function: callable
            Function that returns the poling direction at a given position z

        poling_domain
            Poling edge positions including 0, L.
        """
        self._poling = poling_function
        self._poling_domain = poling_domain
        print(f"(Waveguide) Poling Succeed: User Defined")


class Simple_Waveguide:
    def __init__(self, waveguide:Waveguide):
        self.waveguide = waveguide
