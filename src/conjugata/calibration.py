"""Inverse parameter calibration, Fisher Information, and profile likelihoods.

Simultaneously fits three latent kinetic parameters from noisy synthetic
assays mimicking preclinical ADC characterization packages:
- ``k_cat_hr``: lysosomal linker cleavage rate constant (h^-1)
- ``k_retro_hr``: plasma maleimide retro-Michael shedding rate (h^-1)
- ``bystander_scale``: membrane-efflux / bystander permeability multiplier

Uses multi-start Trust-Region Reflective nonlinear least squares
(``scipy.optimize.least_squares``), extracts the Gauss-Newton Fisher
Information Matrix (``J^T J / sigma^2``), checks identifiability via SVD
condition number, and constructs Raue-style 1D profile-likelihood 95%
confidence bounds.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import least_squares

from .constants import LINKER_PRESETS


@dataclass(frozen=True)
class ProfileLikelihoodBound:
    """1D Raue-style profile likelihood scan for one parameter."""

    name: str
    mle: float
    grid: np.ndarray
    chi2_delta: np.ndarray
    ci_low_95: float
    ci_high_95: float
    identifiable: bool


@dataclass(frozen=True)
class CalibrationResult:
    """Joint parameter estimates, covariance diagnostics, and profile CIs."""

    param_names: Tuple[str, ...]
    true_params: np.ndarray
    estimated_params: np.ndarray
    std_errors: np.ndarray
    relative_errors_pct: np.ndarray
    correlation_matrix: np.ndarray
    fim_condition_number: float
    residual_rmse: float
    profiles: Tuple[ProfileLikelihoodBound, ...]


def _forward_assays(
    theta: np.ndarray,
    t_lyso_hr: np.ndarray,
    t_plasma_hr: np.ndarray,
    ag_neg_conc_grid: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast coupled analytical forward simulator for joint ADC calibration."""
    k_cat, k_retro, byst = [float(max(1e-5, v)) for v in theta]
    # 1. Lysosomal free payload release curve (two-step cascade)
    k_elim = 3.5
    lyso = 1.0 - (k_elim * np.exp(-k_cat * t_lyso_hr) - k_cat * np.exp(-k_elim * t_lyso_hr)) / max(k_elim - k_cat, 1e-6)
    lyso = np.clip(lyso, 0.0, 1.0)
    # 2. Plasma intact conjugate retention (retro-Michael + ring opening)
    k_open = 0.0022
    k_tot = k_retro + k_open
    intact = (k_open / k_tot) + (k_retro / k_tot) * np.exp(-k_tot * t_plasma_hr)
    # 3. Ag- bystander spheroid kill vs exposure concentration
    eff_c = byst * (k_cat / (k_cat + 0.12)) * ag_neg_conc_grid
    byst_kill = 0.92 * (eff_c ** 1.6) / (1.0 + eff_c ** 1.6)
    return lyso, intact, byst_kill


def run_joint_calibration(
    seed: int = 42,
    n_starts: int = 5,
    compute_profiles: bool = True,
) -> CalibrationResult:
    """Calibrate ``(k_cat_hr, k_retro_hr, bystander_scale)`` with FIM & profiles."""
    rng = np.random.default_rng(seed)
    _lnk = LINKER_PRESETS["mc_ggfg"]
    param_names = ("k_cat_hr", "k_retro_hr", "bystander_scale")
    true_p = np.array([_lnk.k_cat_hr, _lnk.k_retro_michael_hr, 1.15], dtype=float)

    t_lyso = np.array([0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0])
    t_plasma = np.array([24.0, 72.0, 120.0, 168.0, 240.0, 336.0])
    ag_conc = np.array([0.2, 0.5, 1.0, 2.0, 4.0, 8.0])

    y_l_true, y_p_true, y_b_true = _forward_assays(true_p, t_lyso, t_plasma, ag_conc)
    sigma_l, sigma_p, sigma_b = 0.020, 0.015, 0.025
    y_l_obs = np.clip(y_l_true + rng.normal(0.0, sigma_l, t_lyso.shape), 0.0, 1.0)
    y_p_obs = np.clip(y_p_true + rng.normal(0.0, sigma_p, t_plasma.shape), 0.0, 1.0)
    y_b_obs = np.clip(y_b_true + rng.normal(0.0, sigma_b, ag_conc.shape), 0.0, 1.0)

    # Work in scaled log10 space for strong conditioning across 2+ orders of magnitude
    lb_log = np.log10(np.array([0.04, 0.0002, 0.15]))
    ub_log = np.log10(np.array([2.50, 0.0500, 5.00]))

    def residuals(log_theta: np.ndarray) -> np.ndarray:
        th = 10.0 ** log_theta
        pl, pp, pb = _forward_assays(th, t_lyso, t_plasma, ag_conc)
        return np.concatenate(
            [
                (pl - y_l_obs) / sigma_l,
                (pp - y_p_obs) / sigma_p,
                (pb - y_b_obs) / sigma_b,
            ]
        )

    best_sol = None
    for _ in range(max(1, n_starts)):
        x0 = rng.uniform(lb_log + 0.1, ub_log - 0.1)
        sol = least_squares(residuals, x0, bounds=(lb_log, ub_log), method="trf", ftol=1e-11, xtol=1e-11)
        if best_sol is None or sol.cost < best_sol.cost:
            best_sol = sol

    assert best_sol is not None
    log_mle = best_sol.x
    est = 10.0 ** log_mle
    chi2_min = float(2.0 * best_sol.cost)
    rmse = float(math.sqrt(np.mean(best_sol.fun ** 2)))

    # Fisher Information Matrix in natural units via Jacobian chain rule
    j_log = best_sol.jac
    scale_vec = est * math.log(10.0)
    j_nat = j_log / scale_vec[None, :]
    fim = j_nat.T @ j_nat
    fim_cond = float(np.linalg.cond(fim))
    cov = np.linalg.pinv(fim)
    std_err = np.sqrt(np.maximum(0.0, np.diag(cov)))
    denom_corr = np.outer(np.maximum(std_err, 1e-12), np.maximum(std_err, 1e-12))
    corr = np.clip(cov / denom_corr, -1.0, 1.0)
    rel_err = np.abs(est - true_p) / true_p * 100.0

    profiles: List[ProfileLikelihoodBound] = []
    if compute_profiles:
        threshold = 3.841  # chi2_{1, 0.95}
        for idx, pname in enumerate(param_names):
            grid_log = np.linspace(
                max(lb_log[idx], log_mle[idx] - 0.18),
                min(ub_log[idx], log_mle[idx] + 0.18),
                21,
            )
            deltas = np.zeros_like(grid_log)
            free_mask = np.ones(len(param_names), dtype=bool)
            free_mask[idx] = False

            for g_i, fixed_val in enumerate(grid_log):
                def prof_res(free_vals: np.ndarray) -> np.ndarray:
                    full = log_mle.copy()
                    full[idx] = fixed_val
                    full[free_mask] = free_vals
                    return residuals(full)

                sub = least_squares(
                    prof_res,
                    log_mle[free_mask],
                    bounds=(lb_log[free_mask], ub_log[free_mask]),
                    method="trf",
                    ftol=1e-8,
                )
                deltas[g_i] = max(0.0, float(2.0 * sub.cost - chi2_min))

            grid_nat = 10.0 ** grid_log
            below = grid_nat[deltas <= threshold]
            mle_nat = float(est[idx])
            ci_lo = min(mle_nat, float(np.min(below)) if len(below) > 0 else float(grid_nat[0]))
            ci_hi = max(mle_nat, float(np.max(below)) if len(below) > 0 else float(grid_nat[-1]))
            ident = bool(deltas[0] >= 1.5 and deltas[-1] >= 1.5)
            profiles.append(
                ProfileLikelihoodBound(
                    name=pname,
                    mle=mle_nat,
                    grid=grid_nat,
                    chi2_delta=deltas,
                    ci_low_95=ci_lo,
                    ci_high_95=ci_hi,
                    identifiable=ident,
                )
            )

    return CalibrationResult(
        param_names=param_names,
        true_params=true_p,
        estimated_params=est,
        std_errors=std_err,
        relative_errors_pct=rel_err,
        correlation_matrix=corr,
        fim_condition_number=fim_cond,
        residual_rmse=rmse,
        profiles=tuple(profiles),
    )


def calibration_summary_dict(res: CalibrationResult) -> Dict[str, object]:
    """Return JSON-serializable summary of joint calibration estimates."""
    return {
        name: {
            "true": round(float(res.true_params[i]), 5),
            "estimate": round(float(res.estimated_params[i]), 5),
            "std_error": round(float(res.std_errors[i]), 5),
            "rel_err_pct": round(float(res.relative_errors_pct[i]), 2),
        }
        for i, name in enumerate(res.param_names)
    }
