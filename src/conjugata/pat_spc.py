"""Process Analytical Technology (PAT) multivariate SPC and PLS calibration.

Pure-NumPy implementations suitable for inline UV-Vis/Raman bioconjugation monitoring:
- **NIPALS PCA**: computes orthogonal scores ``T``, loadings ``P``, explained
  variance ratios, **Hotelling's T^2** with exact F-distribution upper control
  limit, **SPE / Q-residual** with Jackson-Mudholkar chi-square approximation,
  and variable contribution vectors for fault root-cause isolation.
- **NIPALS PLS1**: spectroscopic regression predicting inline DAR from
  synthetic multi-wavelength Raman/UV spectra with k-fold cross-validated
  ``Q^2`` and ``RMSECV``.
- **Univariate Statistical Control**: Western Electric / Nelson run-rule
  checks plus EWMA and tabular CUSUM drift detectors.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from scipy.stats import chi2, f as f_dist


@dataclass(frozen=True)
class PCASPCResult:
    """Fitted NIPALS PCA model and multivariate control chart diagnostics."""

    mean: np.ndarray
    scale: np.ndarray
    scores: np.ndarray
    loadings: np.ndarray
    eigenvalues: np.ndarray
    explained_variance_ratio: np.ndarray
    t2_values: np.ndarray
    t2_ucl: float
    q_values: np.ndarray
    q_ucl: float
    t2_alarms: np.ndarray
    q_alarms: np.ndarray
    orthogonality_err: float


@dataclass(frozen=True)
class PLSResult:
    """Fitted PLS1 spectroscopic soft-sensor model."""

    coef: np.ndarray
    intercept: float
    train_r2: float
    train_rmse: float
    cv_q2: float
    rmsecv: float


def fit_nipals_pca(
    x_data: np.ndarray,
    n_components: int = 2,
    alpha: float = 0.01,
    max_iter: int = 200,
    tol: float = 1e-10,
) -> PCASPCResult:
    """Fit autoscaled PCA using NIPALS and compute Hotelling T^2 / Q UCLs."""
    x = np.asarray(x_data, dtype=float)
    n, p = x.shape
    k = max(1, min(n_components, n - 1, p))
    mean = np.mean(x, axis=0)
    scale = np.std(x, axis=0, ddof=1)
    scale = np.where(scale < 1e-12, 1.0, scale)
    xs = (x - mean) / scale

    res = xs.copy()
    scores = np.zeros((n, k), dtype=float)
    loadings = np.zeros((p, k), dtype=float)
    eigs = np.zeros(k, dtype=float)

    for a in range(k):
        # Deterministic column initialization with largest variance
        col_vars = np.sum(res ** 2, axis=0)
        t = res[:, int(np.argmax(col_vars))].copy()
        if np.linalg.norm(t) < 1e-12:
            break
        p_vec = np.zeros(p, dtype=float)
        for _ in range(max_iter):
            denom = float(np.dot(t, t))
            if denom < 1e-14:
                break
            p_vec = (res.T @ t) / denom
            p_norm = float(np.linalg.norm(p_vec))
            if p_norm < 1e-14:
                break
            p_vec /= p_norm
            t_new = res @ p_vec
            if float(np.linalg.norm(t_new - t)) < tol * (1.0 + float(np.linalg.norm(t_new))):
                t = t_new
                break
            t = t_new
        scores[:, a] = t
        loadings[:, a] = p_vec
        eigs[a] = float(np.dot(t, t) / max(n - 1, 1))
        res = res - np.outer(t, p_vec)

    total_var = max(float(np.sum(xs ** 2) / max(n - 1, 1)), 1e-12)
    exp_ratio = eigs / total_var

    # Hotelling T^2 statistics and exact F-distribution UCL
    inv_eigs = np.where(eigs > 1e-12, 1.0 / eigs, 0.0)
    t2_vals = np.sum((scores ** 2) * inv_eigs[None, :], axis=1)
    f_crit = float(f_dist.ppf(1.0 - alpha, k, max(1, n - k)))
    t2_ucl = float(k * (n - 1) * (n + 1) / (max(1, n) * max(1, n - k)) * f_crit)

    # SPE / Q-residual and scaled chi-square (Box/Nomikos-MacGregor) UCL
    q_vals = np.sum(res ** 2, axis=1)
    q_mean = max(float(np.mean(q_vals)), 1e-12)
    q_var = max(float(np.var(q_vals, ddof=1)), 1e-12)
    g = q_var / (2.0 * q_mean)
    h = max(1.0, (2.0 * (q_mean ** 2)) / q_var)
    q_ucl = float(g * chi2.ppf(1.0 - alpha, h))

    ortho_err = float(np.max(np.abs(loadings.T @ loadings - np.eye(k))))

    return PCASPCResult(
        mean=mean,
        scale=scale,
        scores=scores,
        loadings=loadings,
        eigenvalues=eigs,
        explained_variance_ratio=exp_ratio,
        t2_values=t2_vals,
        t2_ucl=t2_ucl,
        q_values=q_vals,
        q_ucl=q_ucl,
        t2_alarms=t2_vals > t2_ucl,
        q_alarms=q_vals > q_ucl,
        orthogonality_err=ortho_err,
    )


def project_pca_sample(model: PCASPCResult, x_new: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project new process observations onto a fitted PCA SPC model.

    Returns ``(t2_new, q_new, q_contributions)`` for root-cause isolation.
    """
    x = np.atleast_2d(np.asarray(x_new, dtype=float))
    xs = (x - model.mean) / model.scale
    scores = xs @ model.loadings
    inv_eigs = np.where(model.eigenvalues > 1e-12, 1.0 / model.eigenvalues, 0.0)
    t2 = np.sum((scores ** 2) * inv_eigs[None, :], axis=1)
    recon = scores @ model.loadings.T
    err = xs - recon
    q_vals = np.sum(err ** 2, axis=1)
    q_contrib = err ** 2
    return t2, q_vals, q_contrib


def _nipals_pls1_solve(
    xs: np.ndarray,
    yc: np.ndarray,
    n_components: int,
) -> np.ndarray:
    """Compute centered/scaled PLS1 regression vector via NIPALS."""
    n, p = xs.shape
    k = max(1, min(n_components, n - 1, p))
    x_res = xs.copy()
    y_res = yc.copy()
    w_mat = np.zeros((p, k), dtype=float)
    p_mat = np.zeros((p, k), dtype=float)
    q_vec = np.zeros(k, dtype=float)

    for a in range(k):
        w = x_res.T @ y_res
        w_norm = float(np.linalg.norm(w))
        if w_norm < 1e-14:
            break
        w /= w_norm
        t = x_res @ w
        denom = float(np.dot(t, t))
        if denom < 1e-14:
            break
        p_load = (x_res.T @ t) / denom
        q_val = float(np.dot(t, y_res) / denom)
        w_mat[:, a] = w
        p_mat[:, a] = p_load
        q_vec[a] = q_val
        x_res = x_res - np.outer(t, p_load)
        y_res = y_res - t * q_val

    ptw = p_mat.T @ w_mat
    return w_mat @ np.linalg.solve(ptw + 1e-10 * np.eye(k), q_vec)


def fit_pls1(
    x_data: np.ndarray,
    y_data: np.ndarray,
    n_components: int = 3,
    n_folds: int = 5,
) -> PLSResult:
    """Fit NIPALS PLS1 soft-sensor model with k-fold cross-validation."""
    x = np.asarray(x_data, dtype=float)
    y = np.asarray(y_data, dtype=float).ravel()
    n = len(y)
    xm = np.mean(x, axis=0)
    xs_std = np.std(x, axis=0, ddof=1)
    xs_std = np.where(xs_std < 1e-12, 1.0, xs_std)
    ym = float(np.mean(y))
    beta_s = _nipals_pls1_solve((x - xm) / xs_std, y - ym, n_components)
    coef = beta_s / xs_std
    intercept = float(ym - np.dot(xm, coef))
    y_hat = x @ coef + intercept
    ss_tot = max(float(np.sum((y - ym) ** 2)), 1e-12)
    train_r2 = 1.0 - float(np.sum((y - y_hat) ** 2)) / ss_tot
    train_rmse = float(math.sqrt(np.mean((y - y_hat) ** 2)))

    # k-fold CV for Q^2 and RMSECV
    folds = max(2, min(n_folds, n))
    cv_pred = np.zeros(n, dtype=float)
    indices = np.arange(n)
    for f_i in range(folds):
        val_mask = (indices % folds) == f_i
        tr_mask = ~val_mask
        x_tr, y_tr = x[tr_mask], y[tr_mask]
        x_va = x[val_mask]
        mx = np.mean(x_tr, axis=0)
        sx = np.std(x_tr, axis=0, ddof=1)
        sx = np.where(sx < 1e-12, 1.0, sx)
        my = float(np.mean(y_tr))
        bs = _nipals_pls1_solve((x_tr - mx) / sx, y_tr - my, n_components)
        b = bs / sx
        b0 = float(my - np.dot(mx, b))
        cv_pred[val_mask] = x_va @ b + b0

    cv_q2 = 1.0 - float(np.sum((y - cv_pred) ** 2)) / ss_tot
    rmsecv = float(math.sqrt(np.mean((y - cv_pred) ** 2)))

    return PLSResult(
        coef=coef,
        intercept=intercept,
        train_r2=float(train_r2),
        train_rmse=train_rmse,
        cv_q2=float(cv_q2),
        rmsecv=rmsecv,
    )


def ewma_cusum_monitor(
    series: np.ndarray,
    target: float,
    sigma: float,
    lam: float = 0.2,
    l_sigma: float = 3.0,
    cusum_k: float = 0.5,
    cusum_h: float = 5.0,
) -> Dict[str, object]:
    """Compute EWMA, tabular CUSUM, and Western Electric rule-1 violations."""
    x = np.asarray(series, dtype=float)
    s = max(sigma, 1e-9)
    ewma = np.zeros_like(x)
    c_pos = np.zeros_like(x)
    c_neg = np.zeros_like(x)
    prev = target
    for i, val in enumerate(x):
        ewma[i] = lam * val + (1.0 - lam) * prev
        prev = ewma[i]
        z = (val - target) / s
        c_pos[i] = max(0.0, (c_pos[i - 1] if i > 0 else 0.0) + z - cusum_k)
        c_neg[i] = max(0.0, (c_neg[i - 1] if i > 0 else 0.0) - z - cusum_k)

    ewma_ucl = target + l_sigma * s * math.sqrt(lam / (2.0 - lam))
    ewma_lcl = target - l_sigma * s * math.sqrt(lam / (2.0 - lam))
    we_violations: List[int] = [int(i) for i, v in enumerate(x) if abs(v - target) > 3.0 * s]
    cusum_alarms: List[int] = [int(i) for i in range(len(x)) if c_pos[i] > cusum_h or c_neg[i] > cusum_h]

    return {
        "ewma": ewma,
        "ewma_ucl": float(ewma_ucl),
        "ewma_lcl": float(ewma_lcl),
        "cusum_pos": c_pos,
        "cusum_neg": c_neg,
        "we_rule1_indices": we_violations,
        "cusum_alarm_indices": cusum_alarms,
        "drift_detected": bool(len(we_violations) > 0 or len(cusum_alarms) > 0),
    }


def synthesize_pat_raman_dataset(
    n_normal: int = 45,
    n_fault: int = 10,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate synthetic inline UV/Raman bioconjugation monitoring matrix.

    Features: ``[A280, A248, Raman_1650_amide, Raman_510_SS, ORP_mV, Temp_C, DP_Iso_Pa]``.
    """
    rng = np.random.default_rng(seed)
    dar_true = rng.uniform(3.2, 4.8, size=n_normal)
    x_norm = np.column_stack(
        [
            1.45 + 0.04 * dar_true + rng.normal(0.0, 0.015, n_normal),
            0.78 + 0.14 * dar_true + rng.normal(0.0, 0.018, n_normal),
            2.10 - 0.03 * dar_true + rng.normal(0.0, 0.02, n_normal),
            0.95 - 0.12 * dar_true + rng.normal(0.0, 0.015, n_normal),
            -210.0 - 8.0 * dar_true + rng.normal(0.0, 2.5, n_normal),
            22.0 + rng.normal(0.0, 0.25, n_normal),
            -52.0 + rng.normal(0.0, 1.2, n_normal),
        ]
    )
    # Fault batch segment: vacuum leak + temperature spike + under-reduction
    dar_fault = rng.uniform(1.8, 2.6, size=n_fault)
    x_fault = np.column_stack(
        [
            1.45 + 0.04 * dar_fault + rng.normal(0.0, 0.02, n_fault),
            0.78 + 0.14 * dar_fault + rng.normal(0.0, 0.025, n_fault),
            2.10 - 0.03 * dar_fault + rng.normal(0.0, 0.02, n_fault),
            0.95 - 0.12 * dar_fault + 0.35 + rng.normal(0.0, 0.02, n_fault),
            -170.0 + rng.normal(0.0, 4.0, n_fault),
            29.5 + rng.normal(0.0, 0.5, n_fault),
            -18.0 + rng.normal(0.0, 2.0, n_fault),
        ]
    )
    return x_norm, x_fault, dar_true
