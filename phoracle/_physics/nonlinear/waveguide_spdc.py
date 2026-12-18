"""Waveguide SPDC propagation kernels."""
import numpy as np
from tqdm.auto import tqdm
from scipy.linalg import expm, block_diag
from scipy.integrate import cumulative_trapezoid
from phoracle._physics.core import pulse, structure, mode, grid
from phoracle._physics.core import library as lib


class TwoModeSPDC:
    def __init__(self,
                 pump:pulse.Pulse,
                 structure:structure.Simple_Waveguide,
                 modeset:mode.ModeSet_PSI,
                 grid:grid.FrequencyGrid_TwoMode,
                 use_tqdm:bool=True
                 ):
        # Parameters
        self.pump = pump
        self.structure = structure
        self.modeset = modeset
        self.grid = grid
        self.length = float(self.structure.waveguide.length)

        # Modes
        self.pumpmode = self.modeset.pumpmode
        self.signalmode = self.modeset.signalmode
        self.idlermode = self.modeset.idlermode

        self.pumplabel = self.pumpmode.label
        self.signallabel = self.signalmode.label
        self.idlerlabel = self.idlermode.label

        # Pump
        self.f_td_beta_in = self.pump.f_pulse
        self.temp_domain = self.pump.temp_domain
        self.td_beta_in = self.f_td_beta_in(self.temp_domain)

        # Frequency & grid
        self.omega_s_tar = self.grid.omega_s
        self.omega_i_tar = self.grid.omega_i
        self.domega = self.grid.domega
        self.N_s, self.N_i = self.grid.N_s, self.grid.N_i

        self.bar_omega_p = self.pumpmode.center_omega
        self.bar_omega_s = self.signalmode.center_omega
        self.bar_omega_i = self.idlermode.center_omega
        
        # Mode Characteristic (Δk:Callable, 𝛾:Callable, ⍺)
        self._dk = self._get_phase_mismatch(1, 1, 1)
        self._z_phi = np.linspace(0.0, self.length,
                                num = int(1 + 1e+5), endpoint = True)
        self._phi = cumulative_trapezoid(self._dk(self._z_phi), self._z_phi, initial = 0.0)

        self.g_SPDC = lambda z: self.structure.waveguide._poling(z) *\
                               self.modeset._gamma_main(z)
        self.g_SPM = self.modeset._gamma_spm
        self.g_XPM_s = self.modeset._gamma_xpm_s
        self.g_XPM_i = self.modeset._gamma_xpm_i

        self.GVM_s = lambda z: self.signalmode._center_vg_inv(z) - self.pumpmode._center_vg_inv(z)
        self.GVM_i = lambda z: self.idlermode._center_vg_inv(z) - self.pumpmode._center_vg_inv(z)

        self.alpha_p, self.alpha_s, self.alpha_i =\
            self.pumpmode.alpha, self.signalmode.alpha, self.idlermode.alpha

        if use_tqdm == True:
            def tqdm_wrap(iter, *args, **kwargs):
                return tqdm(iter, *args, **kwargs)
        else:
            def tqdm_wrap(iter, *args, **kwargs):
                return iter

        self.tqdm_wrap = tqdm_wrap

        self.X = np.eye(2*(self.N_s + self.N_i), dtype=np.complex128)
        self.Y = np.zeros((2*(self.N_s + self.N_i), 2*(self.N_s + self.N_i)), dtype=np.complex128)
        self.U = np.eye(self.N_s + self.N_i, dtype=np.complex128)
 
    ##########################
    ## Propagator Functions ##
    ##########################
    def _get_pump_at_z(self, z):
        z_past = np.linspace(0, z, 501, endpoint = True)
        
        Phi_integrand = self.g_SPM(z_past) * np.exp(-self.alpha_p * z_past)
        Phi_SPM = np.abs(self.td_beta_in)**2 *\
                    np.trapezoid(Phi_integrand, z_past)
        
        td_beta_z = self.td_beta_in * np.exp(1j * Phi_SPM) *\
                     np.exp(-self.alpha_p * z / 2)
        return td_beta_z

    def _get_Eps(self, td_beta_z, size):
        # Get eps(0, dw, 2*dw, ..., (size-1)*dw)
        eps_domain = np.linspace(0, (size - 1) * self.domega,
                                       num = size, endpoint=True)
        eps_arr = np.sqrt(2*np.pi) *\
            lib.FT_timetofreq(self.temp_domain, np.abs(td_beta_z)**2,
                                         eps_domain, w_ref = 0)
        
        # Arange to Eps[n,m] = Eps(w_n - w_m)
        n = np.arange(size)[:, None]
        m = np.arange(size)[None, :]
        k = n - m
        idx = np.abs(k) 
        
        Eps = eps_arr[idx].copy()
        Eps = np.where(k < 0, np.conj(Eps), Eps)
        
        return Eps

    def _get_Beta(self, td_beta_z):
        dw0 = self.domega

        Ns = self.N_s
        Ni = self.N_i
        Np = Ns + Ni - 1

        w0 = self.omega_s_tar[0] + self.omega_i_tar[0]
        wend = self.omega_s_tar[-1] + self.omega_i_tar[-1]

        omega_sample = np.arange(w0, wend + dw0/2, dw0)
        beta_arr = lib.FT_timetofreq(self.temp_domain, td_beta_z,
                        omega_sample, w_ref = self.pumpmode.center_omega)

        # Arange to Beta[n,m] = beta(w_{i,n} + w_{s,m})
        ni = np.arange(self.N_i)[:, None]
        ms = np.arange(self.N_s)[None, :]
        k = ni + ms

        Beta = beta_arr[k]

        return Beta

    def _get_D(self, omega_tar, omega_center,
                    v_inv, vp_inv, sigma, gamma_xpm, Eps):
        first_term = np.diag((omega_tar - omega_center) *
                            (sigma * v_inv - vp_inv))
        second_term = sigma * (2 * gamma_xpm / 2 / np.pi) *\
                        self.domega * Eps
        return first_term + second_term

    def _get_Omega_first_term(self, B, I):
        # Get i * ∑_mu V_mu I_mu 
        O_Ns = np.zeros(shape = (self.N_s, self.N_s), dtype = np.complex128)
        O_Ni = np.zeros(shape = (self.N_i, self.N_i), dtype = np.complex128)

        Omega = B.T * np.conj(I) # B_dag * I

        Omega = np.block([[O_Ns,              Omega],
                          [-lib.dagger(Omega), O_Ni]])

        return 1j * Omega
    
    def _get_Omega_second_term(self, B, D1, D2, J):
        # Get ∑_mu [D, V_mu] J_mu
        O_Ns = np.zeros(shape = (self.N_s, self.N_s), dtype = np.complex128)
        O_Ni = np.zeros(shape = (self.N_i, self.N_i), dtype = np.complex128)
        B_dag = lib.dagger(B)

        Omega_12 = (D1 @ B_dag - B_dag @ D2) * J
        Omega_21 = (D2 @ B - B @ D1) * np.conj(J)

        Omega = np.block([[O_Ns, Omega_12],
                          [-Omega_21, O_Ni]])
        return Omega
    
    def _get_cell_propagator(self, cell_idx:int):
        """ Get (U_cell, F_cell) """
        z_cell = float(self.cell_info[cell_idx].get('z0'))
        dz = float(self.cell_info[cell_idx].get('dz'))
        
        # (1) Get Pump matrices - epsilon, beta
        td_beta_z = self._get_pump_at_z(z_cell)
        Eps_s = self._get_Eps(td_beta_z, self.N_s) 
        Eps_i = self._get_Eps(td_beta_z, self.N_i)
        Beta = self._get_Beta(td_beta_z)

        # (2) Get D, B matrix
        g_XPM_s, g_XPM_i = self.g_XPM_s(z_cell), self.g_XPM_i(z_cell)
        vp_inv = self.pumpmode._center_vg_inv(z_cell)
        vs_inv = self.signalmode._center_vg_inv(z_cell)
        vi_inv = self.idlermode._center_vg_inv(z_cell)

        D1 = self._get_D(self.omega_s_tar, self.bar_omega_s,
                         vs_inv, vp_inv, 1, g_XPM_s, Eps_s) # D_{s,p}
        D2 = self._get_D(self.omega_i_tar, self.bar_omega_i,
                         vi_inv, vp_inv, 1, g_XPM_i, np.conj(Eps_i)) # D_{i,p}
        B = self.domega * Beta / np.sqrt(2*np.pi)

        # (3) Obtain Propagator
        I, J = self._get_chi2_moment(z_cell, z_cell+dz)

        Omega_first  = self._get_Omega_first_term(B, I)
        Omega_second = self._get_Omega_second_term(B, D1, D2.conj(), J)
        Omega = Omega_first + Omega_second
        exp_iDz = block_diag(expm(1j*D1*dz), expm(-1j*D2*dz))

        U_NL = exp_iDz @ expm(Omega)
        return U_NL

    def _get_M(self, U):
        """ Transform the transfer matrix into the extended form M. The matrix is called
        linear symplectic matrix.   

        Parameters
        -----
        U: numpy array
            Transfer matrix

        Returns
        -----
        M: numpy array
            Linear symplectic matrix
        """

        U_ss = U[:self.N_s, :self.N_s]
        U_si = U[:self.N_s, self.N_s:]
        U_is = np.conj(U[self.N_s:, :self.N_s])
        U_ii = np.conj(U[self.N_s:, self.N_s:])
        zero_ss = np.zeros((self.N_s, self.N_s), dtype=np.complex128)
        zero_ii = np.zeros((self.N_i, self.N_i), dtype=np.complex128)
        zero_si = np.zeros((self.N_s, self.N_i), dtype=np.complex128)
        zero_is = np.zeros((self.N_i, self.N_s), dtype=np.complex128)

        M = np.block(
            [
                [U_ss, zero_ss, zero_si, U_si],
                [zero_is, U_ii, U_is, zero_ii],
                [zero_ss, np.conj(U_si), np.conj(U_ss), zero_si],
                [np.conj(U_is), zero_ii, zero_is, np.conj(U_ii)],
            ]
        ).copy()

        return M

    def _get_loss_mat(self, cell_idx):
        dz_loss = self.cell_info[cell_idx]['loss_dL']
        eta_s = np.exp(-self.alpha_s * dz_loss)
        eta_i = np.exp(-self.alpha_i * dz_loss)

        Gamma = np.diag(np.concatenate([
            np.repeat(np.sqrt(eta_s), self.N_s),
            np.repeat(np.sqrt(eta_i), self.N_i),
            np.repeat(np.sqrt(eta_s), self.N_s),
            np.repeat(np.sqrt(eta_i), self.N_i)
        ]))
        return Gamma
    
    ####################
    ## Cell Generator ##
    ####################
    def _estimate_required_cells(self):
        L = self.length
        required_dz_max = L
        
        # (1) Pump Change - SPM
        if not np.isclose(self.g_SPM(0), 0.0):
            required_dz_spm = (2*np.pi/10.0) / self.g_SPM(0) / self.pump.get_max_power()
        else: required_dz_spm = L

        # (2) Pump Change - Loss
        if not np.isclose(self.alpha_p, 0.0):
            required_dz_loss = (1/20.0) / self.alpha_p
        else: required_dz_loss = L

        # (3) D rotates V small
        Range_s = self.omega_s_tar.max() - self.omega_s_tar.min()
        Range_i = self.omega_i_tar.max() - self.omega_i_tar.min()
        GVM_s_max = self.signalmode._center_vg_inv(0) + self.pumpmode._center_vg_inv(0)
        GVM_i_max = self.idlermode._center_vg_inv(0) + self.pumpmode._center_vg_inv(0)
        required_dz_rot = (2*np.pi/10.0) / max(Range_s*GVM_s_max, Range_i*GVM_i_max)

        required_dz = min(required_dz_max, required_dz_spm,
                   required_dz_loss, required_dz_rot)
        N_cell = int(np.ceil(L / required_dz))
        stepsize = L / N_cell

        return N_cell, stepsize
    
    def _estimate_required_loss_cells(self):
        L = self.length
        alpha = max(self.alpha_s, self.alpha_i)

        if np.isclose(alpha, 0.0): return 0
        dz_target = (1/20.0) / alpha
        if dz_target >= L: return 2
        return 1 + int(np.ceil(L / dz_target))

    def generate_cell(self, type:str='auto',
                           N_cell:int=None, L_cell:int=None):
        if(type == 'auto'):
            N_cell, _ = self._estimate_required_cells()
            L_cell = self._estimate_required_loss_cells()
        else:
            if N_cell is None or L_cell is None:
                raise ValueError("(NLSim) CellGen Failed: provide N_cell and L_cell when type!='auto'")
        
        N_cell, L_cell = int(N_cell), int(L_cell)
        L = float(self.length)

        # (1) Error cases
        if N_cell < 1:
            raise ValueError("(NLSim) CellGen Failed: Cell number must be at least 1")
        if L_cell > 0 and N_cell < L_cell:
            raise ValueError(f"(NLSim) CellGen Failed: N_cell({N_cell}) < L_cell({L_cell})")

        # (2) z-slices
        z_domain = np.linspace(0.0, L, num = N_cell + 1, endpoint = True)
        dz = float(z_domain[1] - z_domain[0])

        # (3) Tag loss cells
        if L_cell == 0: loss_idx = np.array([], dtype=int)
        else:
            loss_idx = np.ceil(np.linspace(0, N_cell - 1, L_cell)).astype(int)
            loss_idx[0] = 0
            loss_idx[-1] = N_cell - 1
            loss_idx = np.unique(loss_idx)
        loss_set = set(loss_idx.tolist())

        # (4) Precompute lossy neighbor distance for lossy cells
        loss_dict = {}
        if loss_idx.size > 0:
            ext = np.concatenate(([-1], loss_idx, [N_cell]))
            for k in range(1, len(ext) - 1):
                i = int(ext[k])
                d_left = (i - int(ext[k-1])) * dz
                d_right = (int(ext[k+1]) - i) * dz
                loss_dict[i] = (d_left, d_right)
        
        # (5) Build Cell Metadata
        cells = []
        for idx in range(N_cell):
            z0 = float(z_domain[idx])
            z1 = float(z_domain[idx + 1])
            lossy = (idx in loss_set)

            cell = {"idx": idx, "z0": z0, "z1": z1,
                    "dz": z1-z0, "lossy": lossy}
            if lossy:
                dL, dR = loss_dict[idx]
                cell['loss_dL'] = float(dL)
                cell['loss_dR'] = float(dR)
            cells.append(cell)

        self.cell_info = cells
        self.N_cell, self.L_cell = N_cell, L_cell
        self.loss_idx = loss_idx
        self.dz_cell = dz
    

    ##################
    ##    Runner    ##
    ##################
    def initialize(self):
        self.X = np.eye(2*(self.N_s + self.N_i), dtype=np.complex128)
        self.Y = np.zeros((2*(self.N_s + self.N_i), 2*(self.N_s + self.N_i)), dtype=np.complex128)
        self.U = np.eye(self.N_s + self.N_i, dtype=np.complex128)

    def run(self, check_canonical_during_run = True):
        """
        Returns
        -----
        X: numpy array
            X matrix of the Bogoliubov transformation, where cov = X @ cov @ X^dagger + Y
        Y: numpy array
            Y matrix of the Bogoliubov transformation, where cov = X @ cov @ X^dagger + Y
        U_lossless: numpy array
            Entire U matrix assuming lossless propagation.
        """

        # Initialize
        if not hasattr(self, "cell_info") or self.cell_info is None:
            raise ValueError("(NLSim) Run Failed: run generate_cell() first")
        
        dim = 2 * (self.N_s + self.N_i)
        
        # Run Simulation
        for cell_idx in self.tqdm_wrap(range(len(self.cell_info))):
            U_NL = self._get_cell_propagator(cell_idx)
            S_prop_cell = self._get_M(U_NL)

            if self.cell_info[cell_idx].get("lossy"):
                S_loss_cell = self._get_loss_mat(cell_idx)
                SL = S_loss_cell @ S_prop_cell
            else: 
                S_loss_cell = np.eye(dim, dtype=np.complex128)
                SL = S_prop_cell
                
            self.X = SL @ self.X
            self.Y = SL @ self.Y @ lib.dagger(SL) + 0.5 * (np.eye(dim) - S_loss_cell @ lib.dagger(S_loss_cell))
            self.U = U_NL @ self.U
                
            if check_canonical_during_run:
                check_bool = self.check_canonical(self.X, self.Y)
                if not check_bool:
                    print(f"(NLSim) Warning: Cumulative canonical breaks after cell [{int(cell_idx)}].")
    
    ##################
    ##   Analyzer   ##
    ##################
    def check_canonical(self, X, Y):
        check_mat = X @ lib.dagger(X) * 0.5 + Y

        # Machine precision error
        compare_mat = np.eye(np.shape(check_mat)[0])*0.5

        check_val = np.abs(lib.min_eig_physicality_from_aa(check_mat))
        compare_val = np.abs(lib.min_eig_physicality_from_aa(compare_mat))

        return np.isclose(check_val, compare_val)

    

    

    
    def get_covariance_matrix(self):
        """ Return the covariance matrix of the output state.
            Vacuum = I/2 in the (a, a†) basis.

        Returns
        -----
        cov: numpy array
            Covariance matrix of the output state, where cov = X @ X^dagger * 0.5 + Y
        """
        cov = self.X @ self.X.conj().T * 0.5 + self.Y

        return cov
    



    #######################
    ## Precalc Functions ##
    #######################
    def _get_phase_mismatch(self, sigma_p:int, sigma_s:int, sigma_i:int):
        return lambda z: sigma_p * self.pumpmode._center_k(z) -\
                         sigma_s * self.signalmode._center_k(z) -\
                         sigma_i * self.idlermode._center_k(z)
    
    def _get_chi2_moment(self, z0:float, z1:float, N_int:int=1001):
        """
        I = ∫_{z0}^{z1} dz g(z) exp(-i∫_0^z dk)
        J = ∫_{z0}^{z1} dz g(z) exp(-i∫_0^z dk) * (z-z0)
        """
        z0, z1 = float(z0), float(z1)
        z = np.linspace(z0, z1, num=N_int, endpoint=True)

        # ϕ(z0) from cache
        phi0 = float(np.interp(z0, self._z_phi, self._phi))

        # Local phase increment ∫_{z0}^z dη Δk(η)
        k_local = self._dk(z)
        dphi_local = cumulative_trapezoid(k_local, z, initial=0.0)
        phi = phi0 + dphi_local

        integrand = self.g_SPDC(z) * np.exp(-1j * phi)

        I = np.trapezoid(integrand, z)
        J = np.trapezoid((z - z0) * integrand, z)

        return I, J
