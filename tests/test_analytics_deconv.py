"""Tests for HIC, LC-MS, SEC-MALS, and UV-Vis analytical deconvolution."""

from __future__ import annotations

import numpy as np
import pytest

from conjugata.analytics_deconv import (
    analytics_summary,
    invert_uv_vis_dar,
    simulate_and_deconvolve_hic,
    simulate_and_deconvolve_lcms,
    simulate_sec_mals,
)
from conjugata.constants import ANTIBODY_PRESETS, LINKER_PRESETS, PAYLOAD_PRESETS
from conjugata.exceptions import DeconvolutionError
from conjugata.mab_biophysics import beer_lambert_matrix


def test_hic_nnls_recovers_dar_distribution() -> None:
    dar_vals = np.array([0.0, 2.0, 4.0, 6.0, 8.0])
    true_f = np.array([0.05, 0.22, 0.44, 0.21, 0.08])
    res = simulate_and_deconvolve_hic(
        dar_vals, true_f, LINKER_PRESETS["mc_vc_pabc"], PAYLOAD_PRESETS["mmae"], noise_level=0.002, seed=11
    )
    assert res.fit_rmse < 0.015
    assert res.fraction_mae < 0.02
    assert abs(res.recovered_mean_dar - res.true_mean_dar) < 0.08
    # Retention times strictly increase with DAR
    assert np.all(np.diff(res.peak_centers_min) > 0.2)


def test_lcms_deconvolution_and_sec_mals() -> None:
    mab = ANTIBODY_PRESETS["trastuzumab"]
    lnk = LINKER_PRESETS["mc_ggfg"]
    pay = PAYLOAD_PRESETS["dxd"]
    dar_vals = np.array([0.0, 2.0, 4.0, 6.0, 8.0])
    true_f = np.array([0.03, 0.17, 0.45, 0.25, 0.10])
    lcms = simulate_and_deconvolve_lcms(mab, lnk, pay, dar_vals, true_f, noise_level=0.004, seed=19)
    assert lcms.fit_r2 > 0.98
    assert lcms.mass_accuracy_ppm < 500.0
    assert abs(lcms.mean_dar_recovered - float(np.dot(dar_vals, true_f))) < 0.3

    sec = simulate_sec_mals(mab, 4.2, lnk, pay, hmw_frac=0.025, lmw_frac=0.010)
    assert abs(sec.hmw_frac + sec.monomer_frac + sec.lmw_frac - 1.0) < 1e-9
    assert abs(sec.hmw_frac - 0.025) < 0.004
    summary = analytics_summary(
        simulate_and_deconvolve_hic(dar_vals, true_f, lnk, pay, noise_level=0.002),
        lcms,
        sec,
    )
    assert "hic_mean_dar" in summary and "sec_hmw_pct" in summary


def test_uv_vis_exact_recovery_and_unphysical_guard() -> None:
    mab = ANTIBODY_PRESETS["trastuzumab"]
    lnk = LINKER_PRESETS["mc_vc_pabc"]
    pay = PAYLOAD_PRESETS["mmae"]
    mat, _ = beer_lambert_matrix(mab, lnk, pay)
    true_c = np.array([1.5e-5, 6.0e-5])  # DAR 4.0
    a280, a248 = mat @ true_c
    uv = invert_uv_vis_dar(mab, lnk, pay, float(a280), float(a248))
    assert uv.mab_conc_um == pytest.approx(15.0, rel=1e-6)
    assert uv.dar == pytest.approx(4.0, rel=1e-6)
    assert uv.sigma_dar > 0.0

    with pytest.raises(DeconvolutionError):
        invert_uv_vis_dar(mab, lnk, pay, -0.5, 0.1)
