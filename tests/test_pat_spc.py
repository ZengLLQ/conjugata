"""Tests for PAT NIPALS PCA, PLS1 soft-sensor, and EWMA/CUSUM SPC."""

from __future__ import annotations

import numpy as np

from conjugata.pat_spc import (
    ewma_cusum_monitor,
    fit_nipals_pca,
    fit_pls1,
    project_pca_sample,
    synthesize_pat_raman_dataset,
)


def test_nipals_pca_orthogonality_and_fault_detection() -> None:
    x_norm, x_fault, _dar = synthesize_pat_raman_dataset(n_normal=50, n_fault=12, seed=42)
    model = fit_nipals_pca(x_norm, n_components=2, alpha=0.01)
    assert model.orthogonality_err < 1e-8
    assert float(np.sum(model.explained_variance_ratio)) > 0.50

    t2_f, q_f, q_contrib = project_pca_sample(model, x_fault)
    assert t2_f.shape == (12,)
    assert q_contrib.shape == x_fault.shape
    # Fault batches with vacuum breach + temp spike + under-reduction must trip SPC alarms
    assert bool(np.all(t2_f > model.t2_ucl))
    assert float(np.mean(q_f)) > model.q_ucl


def test_pls1_spectroscopic_dar_soft_sensor() -> None:
    x_norm, _x_fault, dar = synthesize_pat_raman_dataset(n_normal=60, n_fault=5, seed=7)
    pls = fit_pls1(x_norm, dar, n_components=3, n_folds=5)
    assert pls.train_r2 > 0.90
    assert pls.cv_q2 > 0.85
    assert pls.rmsecv < 0.25


def test_ewma_cusum_detects_step_drift() -> None:
    series = np.concatenate([np.full(15, 4.0), np.full(15, 4.65)])
    res = ewma_cusum_monitor(series, target=4.0, sigma=0.12)
    assert res["drift_detected"] is True
    assert len(res["cusum_alarm_indices"]) > 0  # type: ignore[arg-type]
