"""Pump, signal, and idler dispersion parameters."""
import numpy as np
import scipy
from . import library as lib


class Mode:
    def __init__(self, label:str, 
                 center_wvl_nm:float,
                 neff:float, ng:float,
                 loss_dB:float=0):

        # Label: "signal", "idler"
        self.label = str(label)

        # Center frequency & Center index
        self.center_wvl = center_wvl_nm * 1e-9
        self.center_omega = lib.ltow(self.center_wvl)
        self._neff = lib.as_zfunc(neff)
        self._ng = lib.as_zfunc(ng)
        self._center_k = lambda z: self._neff(z) *\
                                         (2*np.pi/self.center_wvl)
        self._center_vg_inv = lambda z: self._ng(z) / scipy.constants.c
        
        # Loss
        self.loss_dB = loss_dB
        self.alpha = loss_dB / 4.343


class ModeSet_PSI:
    def __init__(self, pumpmode:Mode, 
                       signalmode:Mode,
                       idlermode:Mode,
                       interaction:str,
                       gamma_main:float, gamma_spm:float=0, 
                       gamma_xpm_s:float=0, gamma_xpm_i:float=0):
        
        """Pump, signal, and idler parameters for SPDC."""
        self.pumpmode = pumpmode
        self.signalmode = signalmode
        self.idlermode = idlermode

        if interaction != "SPDC":
            raise ValueError("This source implementation requires SPDC")
        self.interaction = interaction

        # Check energy conservation
        self._check_energy_conservation()

        # Nonlinearity
        self._gamma_main = lib.as_zfunc(gamma_main)
        self._gamma_spm = lib.as_zfunc(gamma_spm)
        self._gamma_xpm_s = lib.as_zfunc(gamma_xpm_s)
        self._gamma_xpm_i = lib.as_zfunc(gamma_xpm_i)

    def _check_energy_conservation(self):
        resid = (self.pumpmode.center_omega -
                 self.signalmode.center_omega -
                 self.idlermode.center_omega) * 1e-9
        if not np.isclose(resid, 0):
            raise ValueError("SPDC requires omega_p = omega_s + omega_i")
