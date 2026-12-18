"""Generate the fixed waveguide source on the benchmark or midpoint energy grid."""

from pathlib import Path
import numpy as np
import torch
from phoracle._physics import dispersion
from phoracle._physics.core import grid, mode, pulse, structure
from .source_propagation import TwoModeSPDC


def nominal_indices(path, width_um):
    """Evaluate dispersion interpolators at the uniform waveguide geometry."""
    with np.load(path, allow_pickle=False) as z:
        vertices = z["vertices"][:-1].real
        # GBSBench uses the calibration vertices except the final row.
        settings = dict(
            fixed_cols=[0],
            fixed_atol=[1e-9],
            active_cols=[1, 2, 3, 4, 5, 6],
            fixed_values_list=None,
            fixed_policy="raise",
            neighbors=64,
            plot=False,
            min_cut=1,
            max_cut=3.5,
            kernel="linear",
            extrapolation="rbf",
            tracking=None,
            track_start="nearest",
            track_penalty="index",
            track_lambda=0.1,
            smoothing=0.0,
        )
        values = []
        for wavelength, polarization, index in [
            (775e-9, "TE", 0),
            (1550e-9, "TE", 0),
            (1550e-9, "TE", 2),
        ]:
            parameters = np.array(
                [wavelength, width_um * 1e-6, 60.0, 0.3e-6, 0.5e-6, 0.0, 0.0]
            )
            pair = []
            for field in ("neffs", "ngs"):
                f = dispersion.get_ND_interpolator_multislice(
                    vertices,
                    z[f"vertices_{polarization}_{field}"][:-1, index].real,
                    **settings,
                )
                pair.append(float(np.asarray(f(parameters)).squeeze()))
            values.append(pair)
    return values


def build_source(config, energy=1.0):
    cfg = config["source"]
    indices = nominal_indices(config["paths"]["material_dispersion"], cfg["width_um"])
    z = np.linspace(0.0, cfg["length_mm"] * 1e-3, cfg["z_samples"] + 1)
    z = 0.5 * (z[:-1] + z[1:])
    modes = []
    for name, wavelength, (neff, ng) in zip(
        ("pump", "signal", "idler"), (775.0, 1550.0, 1550.0), indices
    ):
        f_neff = lambda position, v=neff: np.interp(position, z, np.full(z.shape, v))
        f_ng = lambda position, v=ng: np.interp(position, z, np.full(z.shape, v))
        modes.append(
            mode.Mode(name, center_wvl_nm=wavelength, neff=f_neff, ng=f_ng, loss_dB=0.0)
        )
    modeset = mode.ModeSet_PSI(
        *modes,
        interaction="SPDC",
        gamma_main=cfg["gamma_main"],
        gamma_spm=0.0,
        gamma_xpm_s=0.0,
        gamma_xpm_i=0.0,
    )
    guide = structure.Waveguide(length=cfg["length_mm"] * 1e-3)
    mismatch = (
        2
        * np.pi
        * (
            indices[0][0] / modes[0].center_wvl
            - indices[1][0] / modes[1].center_wvl
            - indices[2][0] / modes[2].center_wvl
        )
    )
    if cfg["optimize_poling"]:
        guide.generate_optimized_poling(
            lambda position: mismatch + 0.0 * position, None, div_by=1, verbose=False
        )
    else:
        guide.generate_periodic_poling(Lambda=2 * np.pi / mismatch)
    pump = pulse.Pulse.gaussian(
        energy=energy * 1e-12,
        sigma=cfg["pump_sigma_omega"],
        C=cfg["pump_chirp"],
        N_sample=1001,
    )
    pump.normalize(target_energy=energy * 1e-12)
    bins = int(cfg["frequency_bins"])
    if bins < 3 or bins % 2 != 1:
        raise ValueError("The centered spectral grid requires an odd bin count >= 3")
    center = 2 * np.pi * 299792458.0 / 1550e-9
    span = 299792458.0 * cfg["frequency_span_nm"] * 1e9 / 1550.0**2
    omega = center + np.arange(-(bins // 2), bins // 2 + 1) * 2 * np.pi * span / (
        bins - 1
    )
    solver = TwoModeSPDC(
        pump,
        structure.Simple_Waveguide(guide),
        modeset,
        grid.FrequencyGrid_TwoMode(omega, omega),
        use_tqdm=False,
    )
    solver.generate_cell(type="custom", N_cell=cfg["propagation_cells"], L_cell=0)
    return solver, omega


def generate_sources(config, output, device="cuda", midpoints=False, energies=None):
    cfg = config["source"]
    grid_values = cfg["energies_pj"]
    default = (
        [(a + b) / 2 for a, b in zip(grid_values[:-1], grid_values[1:])]
        if midpoints
        else grid_values
    )
    energies = list(default if energies is None else energies)
    if not energies or min(energies) <= 0:
        raise ValueError("Source energies must be positive")
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    targets = [root / f"source_{energy:g}pj.npz" for energy in energies]
    if any(p.exists() for p in targets):
        raise FileExistsError(
            "A requested source already exists; choose a new output directory"
        )
    solver, omega = build_source(config, energy=1.0)
    _, d1, d2, dz = solver._get_cell_generator(0)
    dtype = torch.complex128
    d1 = torch.as_tensor(d1, dtype=dtype, device=device)
    d2 = torch.as_tensor(d2, dtype=dtype, device=device)
    free = torch.block_diag(
        torch.linalg.matrix_exp(1j * d1 * dz),
        torch.linalg.matrix_exp(-1j * d2.conj() * dz),
    )
    dimension = solver.N_s + solver.N_i
    with torch.inference_mode():
        for start in range(0, len(energies), cfg["energy_batch_size"]):
            batch = energies[start : start + cfg["energy_batch_size"]]
            scales = torch.tensor(np.sqrt(batch), dtype=torch.float64, device=device)[
                :, None, None
            ]
            total = (
                torch.eye(dimension, dtype=dtype, device=device)
                .expand(len(batch), -1, -1)
                .clone()
            )
            for cell in range(len(solver.cell_info)):
                generator, _, _, _ = solver._get_cell_generator(cell)
                g = torch.as_tensor(generator, dtype=dtype, device=device)
                total = (free[None] @ torch.linalg.matrix_exp(scales * g)) @ total
            for energy, value in zip(batch, total):
                doubled = torch.as_tensor(
                    solver._get_M(value.cpu().numpy()), dtype=dtype, device=device
                )
                covariance = (0.5 * (doubled @ doubled.mH)).cpu().numpy()
                np.savez_compressed(
                    root / f"source_{energy:g}pj.npz",
                    covariance=covariance,
                    omega_s=omega,
                    omega_i=omega,
                )
                print(f"Generated source at {energy:g} pJ", flush=True)
