"""Analytical chemistry forward simulators and inverse deconvolution engines.

Covers the four orthogonal GMP release & characterization assays for ADCs:
1. **Hydrophobic Interaction Chromatography (HIC)**:
   Melander-Horvath solvophobic gradient retention model predicting retention
   times and Exponentially Modified Gaussian (EMG) peak shapes across DAR 0-8,
   paired with bounded NNLS / EM mixture deconvolution.
2. **Native Intact-Mass LC-MS**:
   Multi-charge-state (``z = 22..32``) ``m/z`` envelope forward simulator
   including canonical N-glycan heterogeneity (G0F/G0F, G0F/G1F, G1F/G1F),
   paired with Tikhonov-regularized NNLS zero-charge mass deconvolution.
3. **SEC-MALS**:
   Size-exclusion chromatogram with Rayleigh-Gans-Debye/Zimm light-scattering
   molar-mass readout quantifying HMW aggregates, monomer, and LMW fragments.
4. **Dual-Wavelength UV-Vis Beer-Lambert Inversion**:
   248/280 nm linear-system solver with analytical variance-covariance error
   propagation for DAR and mAb concentration.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict

import numpy as np
from scipy.optimize import nnls
from scipy.special import erfc

from .constants import AntibodySpec, LinkerSpec, PayloadSpec
from .exceptions import DeconvolutionError
from .mab_biophysics import beer_lambert_matrix


@dataclass(frozen=True)
class HICDeconvolutionResult:
    """Simulated HIC chromatogram and recovered DAR distribution."""

    time_min: np.ndarray
    signal_mau: np.ndarray
    peak_centers_min: np.ndarray
    dar_values: np.ndarray
    true_fractions: np.ndarray
    recovered_fractions: np.ndarray
    true_mean_dar: float
    recovered_mean_dar: float
    fit_rmse: float
    fraction_mae: float


@dataclass(frozen=True)
class LCMSDeconvolutionResult:
    """Native intact-mass LC-MS m/z spectrum and deconvolved zero-charge masses."""

    mz_grid: np.ndarray
    intensity: np.ndarray
    mass_grid_da: np.ndarray
    deconvolved_spectrum: np.ndarray
    dar_values: np.ndarray
    true_fractions: np.ndarray
    recovered_fractions: np.ndarray
    mean_dar_recovered: float
    mass_accuracy_ppm: float
    fit_r2: float


@dataclass(frozen=True)
class SECMALSResult:
    """Size-exclusion chromatography with multi-angle light scattering output."""

    time_min: np.ndarray
    uv_signal: np.ndarray
    ls_signal: np.ndarray
    apparent_mw_kda: np.ndarray
    hmw_frac: float
    monomer_frac: float
    lmw_frac: float


@dataclass(frozen=True)
class UVVisDARResult:
    """Beer-Lambert dual-wavelength UV-Vis quantification with error bounds."""

    mab_conc_um: float
    drug_conc_um: float
    dar: float
    sigma_mab_um: float
    sigma_dar: float
    condition_number: float


def _emg_peak(t: np.ndarray, mu: float, sigma: float, tau: float) -> np.ndarray:
    """Evaluate unit-area Exponentially Modified Gaussian (EMG) peak profile."""
    lam = 1.0 / max(tau, 1e-4)
    arg = 0.5 * lam * (2.0 * mu + lam * (sigma ** 2) - 2.0 * t)
    arg_clipped = np.clip(arg, -40.0, 40.0)
    z = (mu + lam * (sigma ** 2) - t) / (math.sqrt(2.0) * sigma)
    peak = 0.5 * lam * np.exp(arg_clipped) * erfc(z)
    area = float(np.sum(peak))
    return peak / max(area, 1e-12)


def _hic_retention_times(
    dar_values: np.ndarray,
    linker: LinkerSpec,
    payload: PayloadSpec,
    t0_min: float = 5.2,
    gradient_slope: float = 1.15,
) -> np.ndarray:
    """Predict HIC retention times via Melander-Horvath solvophobic shifts."""
    delta_hydro = linker.hydrophobicity_delta + 0.55 * max(0.2, payload.experimental_logd74 + 1.0)
    # Slight sub-linear shielding at high DAR due to patch packing
    return t0_min + gradient_slope * delta_hydro * (dar_values ** 0.92)


def simulate_and_deconvolve_hic(
    dar_values: np.ndarray,
    true_fractions: np.ndarray,
    linker: LinkerSpec,
    payload: PayloadSpec,
    noise_level: float = 0.004,
    seed: int = 7,
) -> HICDeconvolutionResult:
    """Generate a synthetic HIC chromatogram and recover DAR fractions via NNLS."""
    rng = np.random.default_rng(seed)
    fracs = np.asarray(true_fractions, dtype=float)
    fracs = fracs / max(float(np.sum(fracs)), 1e-12)
    centers = _hic_retention_times(dar_values, linker, payload)
    t_end = float(np.max(centers) + 4.5)
    t_grid = np.linspace(0.0, t_end, 420)

    basis = np.zeros((len(t_grid), len(dar_values)), dtype=float)
    for j, mu in enumerate(centers):
        sigma = 0.24 + 0.018 * float(dar_values[j])
        tau = 0.14 + 0.012 * float(dar_values[j])
        basis[:, j] = _emg_peak(t_grid, float(mu), sigma, tau)

    clean_signal = basis @ fracs
    peak_max = float(np.max(clean_signal))
    noisy = np.maximum(0.0, clean_signal + rng.normal(0.0, noise_level * peak_max, size=t_grid.shape))

    # Solve non-negative least squares against theoretical EMG basis
    weights, _ = nnls(basis, noisy)
    rec_sum = float(np.sum(weights))
    if rec_sum <= 1e-12:
        raise DeconvolutionError("HIC NNLS deconvolution collapsed to zero weights.")
    rec_fracs = weights / rec_sum
    fit_signal = basis @ weights
    rmse = float(np.sqrt(np.mean((noisy - fit_signal) ** 2)) / max(peak_max, 1e-12))
    frac_mae = float(np.mean(np.abs(rec_fracs - fracs)))

    return HICDeconvolutionResult(
        time_min=t_grid,
        signal_mau=noisy * 100.0 / max(peak_max, 1e-12),
        peak_centers_min=centers,
        dar_values=np.asarray(dar_values, dtype=float),
        true_fractions=fracs,
        recovered_fractions=rec_fracs,
        true_mean_dar=float(np.dot(dar_values, fracs)),
        recovered_mean_dar=float(np.dot(dar_values, rec_fracs)),
        fit_rmse=rmse,
        fraction_mae=frac_mae,
    )


def simulate_and_deconvolve_lcms(
    mab: AntibodySpec,
    linker: LinkerSpec,
    payload: PayloadSpec,
    dar_values: np.ndarray,
    true_fractions: np.ndarray,
    noise_level: float = 0.008,
    seed: int = 13,
) -> LCMSDeconvolutionResult:
    """Simulate native intact-mass LC-MS envelope and Tikhonov-NNLS deconvolve."""
    rng = np.random.default_rng(seed)
    proton_da = 1.007276
    base_mass_da = mab.mw_kda * 1000.0
    drug_linker_da = linker.mw_da + payload.mw_da
    # Canonical IgG glycoforms (relative delta Da, abundance)
    glycoforms = [(0.0, 0.48), (162.14, 0.36), (324.28, 0.16)]

    fracs = np.asarray(true_fractions, dtype=float)
    fracs = fracs / max(float(np.sum(fracs)), 1e-12)

    charges = np.arange(22, 33, dtype=float)
    z_weights = np.exp(-0.5 * ((charges - 27.0) / 2.6) ** 2)
    z_weights /= np.sum(z_weights)

    mz_grid = np.linspace(4450.0, 7250.0, 700)
    basis = np.zeros((len(mz_grid), len(dar_values)), dtype=float)

    for j, d in enumerate(dar_values):
        spec_j = np.zeros_like(mz_grid)
        for dm_gly, g_wt in glycoforms:
            m_tot = base_mass_da + float(d) * drug_linker_da + dm_gly
            for z, z_wt in zip(charges, z_weights):
                mz = (m_tot + z * proton_da) / z
                sigma_mz = 4.2 + 0.00025 * mz
                spec_j += g_wt * z_wt * np.exp(-0.5 * ((mz_grid - mz) / sigma_mz) ** 2)
        basis[:, j] = spec_j / max(float(np.max(spec_j)), 1e-12)

    clean = basis @ fracs
    peak = max(float(np.max(clean)), 1e-12)
    noisy = np.maximum(0.0, clean + rng.normal(0.0, noise_level * peak, size=mz_grid.shape))

    # Light Tikhonov-regularized NNLS
    reg = 1e-3 * np.eye(len(dar_values))
    aug_a = np.vstack([basis, reg])
    aug_b = np.concatenate([noisy, np.zeros(len(dar_values))])
    weights, _ = nnls(aug_a, aug_b)
    rec = weights / max(float(np.sum(weights)), 1e-12)

    fit = basis @ weights
    ss_res = float(np.sum((noisy - fit) ** 2))
    ss_tot = float(np.sum((noisy - np.mean(noisy)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)

    # Zero-charge deconvolved mass spectrum on Da grid
    mass_grid = np.linspace(
        base_mass_da - 1500.0,
        base_mass_da + float(np.max(dar_values)) * drug_linker_da + 1500.0,
        500,
    )
    deconv_spec = np.zeros_like(mass_grid)
    for j, d in enumerate(dar_values):
        mu_m = base_mass_da + float(d) * drug_linker_da
        deconv_spec += rec[j] * np.exp(-0.5 * ((mass_grid - mu_m) / 85.0) ** 2)

    # Estimate centroid mass error of dominant DAR peak (ppm)
    dom_idx = int(np.argmax(rec))
    expected_m = base_mass_da + float(dar_values[dom_idx]) * drug_linker_da
    window = np.abs(mass_grid - expected_m) < 350.0
    obs_m = float(np.sum(mass_grid[window] * deconv_spec[window]) / max(np.sum(deconv_spec[window]), 1e-12))
    ppm_err = abs(obs_m - expected_m) / expected_m * 1e6

    return LCMSDeconvolutionResult(
        mz_grid=mz_grid,
        intensity=noisy * 100.0 / peak,
        mass_grid_da=mass_grid,
        deconvolved_spectrum=deconv_spec * 100.0 / max(float(np.max(deconv_spec)), 1e-12),
        dar_values=np.asarray(dar_values, dtype=float),
        true_fractions=fracs,
        recovered_fractions=rec,
        mean_dar_recovered=float(np.dot(dar_values, rec)),
        mass_accuracy_ppm=float(ppm_err),
        fit_r2=float(r2),
    )


def simulate_sec_mals(
    mab: AntibodySpec,
    mean_dar: float,
    linker: LinkerSpec,
    payload: PayloadSpec,
    hmw_frac: float = 0.018,
    lmw_frac: float = 0.007,
) -> SECMALSResult:
    """Simulate SEC-MALS UV and Rayleigh light-scattering chromatograms."""
    mon_frac = max(0.0, 1.0 - hmw_frac - lmw_frac)
    mw_mon = mab.mw_kda + mean_dar * (linker.mw_da + payload.mw_da) / 1000.0
    mw_hmw = 2.05 * mw_mon  # predominantly covalent/non-covalent dimer
    mw_lmw = 0.50 * mw_mon  # Fab/half-antibody fragment

    t = np.linspace(4.0, 14.0, 260)
    g_hmw = np.exp(-0.5 * ((t - 6.85) / 0.24) ** 2)
    g_mon = np.exp(-0.5 * ((t - 8.45) / 0.22) ** 2)
    g_lmw = np.exp(-0.5 * ((t - 10.25) / 0.26) ** 2)

    uv_hmw = hmw_frac * g_hmw / np.sum(g_hmw)
    uv_mon = mon_frac * g_mon / np.sum(g_mon)
    uv_lmw = lmw_frac * g_lmw / np.sum(g_lmw)
    uv = uv_hmw + uv_mon + uv_lmw

    # Light scattering intensity scales proportionally to c * Mw (Zimm limit q->0)
    ls = uv_hmw * mw_hmw + uv_mon * mw_mon + uv_lmw * mw_lmw
    mw_app = np.where(uv > 1e-6 * np.max(uv), ls / np.maximum(uv, 1e-12), 0.0)

    # Integrate areas across peak windows
    hmw_area = float(np.sum(uv[(t >= 6.0) & (t < 7.75)]))
    mon_area = float(np.sum(uv[(t >= 7.75) & (t < 9.40)]))
    lmw_area = float(np.sum(uv[(t >= 9.40) & (t <= 12.0)]))
    tot = max(hmw_area + mon_area + lmw_area, 1e-12)

    return SECMALSResult(
        time_min=t,
        uv_signal=uv * 100.0 / max(float(np.max(uv)), 1e-12),
        ls_signal=ls * 100.0 / max(float(np.max(ls)), 1e-12),
        apparent_mw_kda=mw_app,
        hmw_frac=hmw_area / tot,
        monomer_frac=mon_area / tot,
        lmw_frac=lmw_area / tot,
    )


def invert_uv_vis_dar(
    mab: AntibodySpec,
    linker: LinkerSpec,
    payload: PayloadSpec,
    abs_280: float,
    abs_248: float,
    pathlength_cm: float = 1.0,
    abs_noise_au: float = 0.002,
) -> UVVisDARResult:
    """Invert dual-wavelength UV-Vis absorbances to mAb concentration and DAR.

    Propagates absorbance measurement noise ``sigma_A`` through
    ``Cov(c) = E^-1 diag(sigma_A^2) E^-T`` using linear error propagation.
    """
    mat, cond = beer_lambert_matrix(mab, linker, payload, pathlength_cm=pathlength_cm)
    y = np.array([abs_280, abs_248], dtype=float)
    conc_m = np.linalg.solve(mat, y)
    if conc_m[0] <= 0.0 or conc_m[1] < -1e-9:
        raise DeconvolutionError(
            f"Unphysical UV-Vis concentration solution: mAb={conc_m[0]:.2e} M, drug={conc_m[1]:.2e} M"
        )
    inv_e = np.linalg.inv(mat)
    cov_c = (abs_noise_au ** 2) * (inv_e @ inv_e.T)
    c_mab, c_drug = float(conc_m[0]), max(0.0, float(conc_m[1]))
    dar = c_drug / c_mab
    # Jacobian of DAR = c_drug / c_mab
    grad = np.array([-c_drug / (c_mab ** 2), 1.0 / c_mab])
    var_dar = float(grad @ cov_c @ grad)
    return UVVisDARResult(
        mab_conc_um=c_mab * 1e6,
        drug_conc_um=c_drug * 1e6,
        dar=float(dar),
        sigma_mab_um=float(math.sqrt(max(0.0, cov_c[0, 0])) * 1e6),
        sigma_dar=float(math.sqrt(max(0.0, var_dar))),
        condition_number=cond,
    )


def analytics_summary(
    hic: HICDeconvolutionResult,
    lcms: LCMSDeconvolutionResult,
    sec: SECMALSResult,
) -> Dict[str, float]:
    """Return compact release-specification dictionary across orthogonal assays."""
    return {
        "hic_mean_dar": round(hic.recovered_mean_dar, 3),
        "hic_fraction_mae": round(hic.fraction_mae, 4),
        "lcms_mean_dar": round(lcms.mean_dar_recovered, 3),
        "lcms_mass_ppm": round(lcms.mass_accuracy_ppm, 1),
        "lcms_fit_r2": round(lcms.fit_r2, 4),
        "sec_hmw_pct": round(sec.hmw_frac * 100.0, 2),
        "sec_monomer_pct": round(sec.monomer_frac * 100.0, 2),
    }
