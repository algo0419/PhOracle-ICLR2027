"""Signal and idler frequency grids."""
import numpy as np
import scipy
from . import library as lib


class FrequencyGrid_TwoMode:
    def __init__(self, 
                 omega_s:np.ndarray, omega_i:np.ndarray):
        self.omega_s = np.asarray(omega_s, dtype=float)
        self.omega_i = np.asarray(omega_i, dtype=float)
        self.domega = omega_s[1] - omega_s[0]
        self.N_s = self.omega_s.size
        self.N_i = self.omega_i.size

        if self.omega_s.ndim != 1 or self.omega_i.ndim !=1:
            raise ValueError("(FreqGrid) Failed: ⍵ grid must be 1D")
        if self.omega_s.size < 2 or self.omega_i.size < 2:
            raise ValueError("(FreqGrid) Failed: At least 2 points per grid")
        
        if not np.allclose(np.diff(self.omega_s), self.domega,
                           rtol=1e-9, atol=0.0):
            raise ValueError("(FreqGrid) Failed: ⍵s is not uniform or domega mismatched")
        if not np.allclose(np.diff(self.omega_i), self.domega,
                           rtol=1e-9, atol=0.0):
            raise ValueError("(FreqGrid) Failed: ⍵i is not uniform or domega mismatched")
        
    @staticmethod
    def _omega_bounds_from_wvl_nm(wvl_nm_min, wvl_nm_max):
        omega1 = lib.ltow(wvl_nm_min * 1e-9)
        omega2 = lib.ltow(wvl_nm_max * 1e-9)
        return (min(omega1, omega2), max(omega1, omega2))
    
    @classmethod
    def from_wavelength_bounds(cls,
                               signal_wvl_nm_min, signal_wvl_nm_max,
                               idler_wvl_nm_min, idler_wvl_nm_max,
                               dnu_GHz:float,
                               include_end:bool=True):
        domega = 2*np.pi*dnu_GHz*1e+9
        omega_s_min, omega_s_max =\
            cls._omega_bounds_from_wvl_nm(signal_wvl_nm_min,
                                          signal_wvl_nm_max)
        omega_i_min, omega_i_max =\
            cls._omega_bounds_from_wvl_nm(idler_wvl_nm_min,
                                          idler_wvl_nm_max)
        
        def _make_grid(omin, omax):
            if include_end:
                return np.arange(omin, omax+0.5*domega, domega)
            return np.arange(omin, omax, domega)
        
        omega_s = _make_grid(omega_s_min, omega_s_max)
        omega_i = _make_grid(omega_i_min, omega_i_max)

        return cls(omega_s, omega_i)
    
    @classmethod
    def from_center_span(cls,
                         signal_center_nm:float, signal_span_nm:float,
                         idler_center_nm:float, idler_span_nm:float,
                         dnu_GHz:float,
                         include_end:bool = True):
        domega = 2*np.pi*dnu_GHz*1e+9
        Dnu_s = scipy.constants.c *\
                     signal_span_nm * 1e+9 / signal_center_nm**2 
        Dnu_i = scipy.constants.c *\
                     idler_span_nm * 1e+9 / idler_center_nm**2
        omega_s0 = lib.ltow(signal_center_nm * 1e-9)
        omega_i0 = lib.ltow(idler_center_nm * 1e-9)

        omega_s_min = omega_s0 - np.pi * Dnu_s
        omega_s_max = omega_s0 + np.pi * Dnu_s
        omega_i_min = omega_i0 - np.pi * Dnu_i
        omega_i_max = omega_i0 + np.pi * Dnu_i

        if include_end:
            omega_s = np.arange(omega_s_min, omega_s_max+0.5*domega, domega)
            omega_i = np.arange(omega_i_min, omega_i_max+0.5*domega, domega)
        else:
            omega_s = np.arange(omega_s_min, omega_s_max, domega)
            omega_i = np.arange(omega_i_min, omega_i_max, domega)

        return cls(omega_s, omega_i)
