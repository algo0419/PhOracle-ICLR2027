"""Temporal pump pulse and Gaussian pulse construction."""
import numpy as np
from typing import Callable, Optional


class Pulse:
    def __init__(self, f_pulse:Callable,
                 type:str = "user_defined",
                 temp_domain:np.array = None,
                 energy:Optional[float] = None):
        self.f_pulse = f_pulse
        self.type = type
        self.temp_domain = temp_domain
        self.energy = None if energy is None else float(energy)
        self.in_freq_domain = False

        if self.temp_domain is None:
            raise TypeError("(Pulse) Failed: Enter temp_domain")
        self.temp_domain = np.asarray(self.temp_domain, dtype=float)
        if self.energy is None:
            print("(Pulse) Notice: Energy unknown. Use normalize().")
    
    def normalize(self, target_energy:float):
        cur_energy = self.get_energy()
        if cur_energy <= 0:
            raise ValueError("(Pulse) Cannot normalize: energy <= 0")
        
        scale = np.sqrt(target_energy / cur_energy)
        old_f = self.f_pulse
        self.f_pulse = lambda t: scale * old_f(t)
        self.energy = target_energy
    
    @classmethod
    def gaussian(cls, energy:float,
                           sigma:float, 
                           C:float=0, 
                           N_sample:int=501):
        A = np.sqrt(energy * sigma / np.sqrt(np.pi))
        K = C * sigma**2
        def f(t):
            t = np.asarray(t, dtype=float)
            return A * np.exp(-(sigma**2 * t**2) / 2) *\
                     np.exp(-1j * K * t**2 / 2)
        temp_domain = np.linspace(-6.0/sigma, 6.0/sigma, 
                                  num=N_sample, endpoint=True)

        return cls(f, 'gaussian', temp_domain, energy)
    
    

    def get_energy(self):
        if self.energy is not None:
            return self.energy
        t = self.temp_domain
        ft = self.f_pulse(t)
        E = float(np.trapezoid(np.abs(ft)**2, t))
        self.energy = E
        return E
