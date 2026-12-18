"""Lossless cell-wise SPDC propagation with covariance and Schmidt analysis."""

from __future__ import annotations

import numpy as np
from scipy.linalg import block_diag, expm

from phoracle._physics.core import library as lib
from phoracle._physics.nonlinear.waveguide_spdc import TwoModeSPDC as _AnalysisCompatibleSPDC


SOLVER_IMPLEMENTATION = "cell_propagator"


class TwoModeSPDC(_AnalysisCompatibleSPDC):
    """Lossless SPDC propagation using a two-term Magnus cell generator."""

    def generate_cell(
        self,
        type: str = "auto",
        N_cell: int | None = None,
        L_cell: int | None = None,
    ) -> None:
        super().generate_cell(type=type, N_cell=N_cell, L_cell=L_cell)
        if int(self.L_cell) != 0:
            raise ValueError(
                f"{SOLVER_IMPLEMENTATION} is validated only for L_cell=0"
            )
        if not np.isclose(float(self.alpha_s), 0.0) or not np.isclose(
            float(self.alpha_i), 0.0
        ):
            raise ValueError(
                f"{SOLVER_IMPLEMENTATION} is validated only for zero "
                "signal/idler loss"
            )

    def _get_Beta(self, td_beta_z: np.ndarray) -> np.ndarray:
        dw0 = self.omega_s_tar[0] + self.omega_i_tar[0]
        beta_domain = dw0 + np.arange(self.N_s + self.N_i - 1) * self.domega
        beta_arr = lib.FT_timetofreq(
            self.temp_domain,
            td_beta_z,
            beta_domain,
            w_ref=self.pumpmode.center_omega,
        )

        signal_index = np.arange(self.N_s)[:, None]
        idler_index = np.arange(self.N_i)[None, :]
        return beta_arr[signal_index + idler_index]

    def _get_Omega_first_term(
        self, B: np.ndarray, I: complex
    ) -> np.ndarray:
        zero_signal = np.zeros(
            shape=(self.N_s, self.N_s), dtype=np.complex128
        )
        zero_idler = np.zeros(
            shape=(self.N_i, self.N_i), dtype=np.complex128
        )
        omega = B * np.conj(I)
        omega = np.block(
            [[zero_signal, omega], [-lib.dagger(omega), zero_idler]]
        )
        return 1j * omega

    def _get_Omega_second_term(
        self,
        B: np.ndarray,
        D1: np.ndarray,
        D2: np.ndarray,
        J: complex,
    ) -> np.ndarray:
        zero_signal = np.zeros(
            shape=(self.N_s, self.N_s), dtype=np.complex128
        )
        zero_idler = np.zeros(
            shape=(self.N_i, self.N_i), dtype=np.complex128
        )
        omega12 = (D1 @ B + B @ np.conj(D2)) * np.conj(J)
        return np.block(
            [[zero_signal, omega12], [lib.dagger(omega12), zero_idler]]
        )

    def _get_cell_generator_inputs(
        self, cell_idx: int
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        complex,
        complex,
        float,
    ]:
        """Return generator inputs for one longitudinal cell."""

        z_cell = float(self.cell_info[cell_idx].get("z0"))
        dz = float(self.cell_info[cell_idx].get("dz"))

        td_beta_z = self._get_pump_at_z(z_cell)
        eps_signal = self._get_Eps(td_beta_z, self.N_s)
        eps_idler = self._get_Eps(td_beta_z, self.N_i)
        beta = self._get_Beta(td_beta_z)

        gamma_xpm_s = self.g_XPM_s(z_cell)
        gamma_xpm_i = self.g_XPM_i(z_cell)
        pump_vg_inv = self.pumpmode._center_vg_inv(z_cell)
        signal_vg_inv = self.signalmode._center_vg_inv(z_cell)
        idler_vg_inv = self.idlermode._center_vg_inv(z_cell)

        D1 = self._get_D(
            self.omega_s_tar,
            self.bar_omega_s,
            signal_vg_inv,
            pump_vg_inv,
            1,
            gamma_xpm_s,
            eps_signal,
        )
        D2 = self._get_D(
            self.omega_i_tar,
            self.bar_omega_i,
            idler_vg_inv,
            pump_vg_inv,
            1,
            gamma_xpm_i,
            eps_idler,
        )
        B = self.domega * beta / np.sqrt(2 * np.pi)

        I, J = self._get_chi2_moment(z_cell, z_cell + dz)
        return B, D1, D2, I, J, dz

    def _get_cell_generator_terms(
        self, cell_idx: int
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        float,
    ]:
        """Return the two Magnus terms and free-dispersion inputs."""

        B, D1, D2, I, J, dz = self._get_cell_generator_inputs(cell_idx)
        omega_first = self._get_Omega_first_term(B, I)
        omega_second = self._get_Omega_second_term(B, D1, D2, J)
        return omega_first, omega_second, D1, D2, dz

    def _get_cell_generator(
        self, cell_idx: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Return the nonlinear generator and free-dispersion inputs."""

        omega_first, omega_second, D1, D2, dz = (
            self._get_cell_generator_terms(cell_idx)
        )
        return omega_first + omega_second, D1, D2, dz

    def _get_cell_propagator(self, cell_idx: int) -> np.ndarray:
        omega, D1, D2, dz = self._get_cell_generator(cell_idx)
        free_propagation = block_diag(
            expm(1j * D1 * dz), expm(-1j * np.conj(D2) * dz)
        )
        return free_propagation @ expm(omega)
