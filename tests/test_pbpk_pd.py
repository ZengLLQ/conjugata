"""Tests for DAR-resolved PBPK, FcRn salvage, Friberg ANC, and TGI PD."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from conjugata.constants import ANTIBODY_PRESETS, LINKER_PRESETS, PAYLOAD_PRESETS
from conjugata.pbpk_pd import PBPKConfig, compare_dosing_schedules, simulate_pbpk_pd


def test_pbpk_mass_balance_and_clinical_anc_nadir() -> None:
    res = simulate_pbpk_pd(
        ANTIBODY_PRESETS["trastuzumab"],
        LINKER_PRESETS["mc_ggfg"],
        PAYLOAD_PRESETS["dxd"],
        cfg=PBPKConfig(dose_mg_kg=5.4, cycles=3, cycle_interval_days=21.0),
    )
    assert res.dar_mass_balance_err < 0.02
    assert res.cmax_mab_ug_ml > 50.0
    assert 3.0 < res.apparent_t_half_days < 30.0
    assert res.anc_nadir_g_l < 4.5
    assert res.tumor_to_plasma_pay_ratio > 0.0
    assert np.all(res.total_mab_plasma_nm >= 0.0)
    # Mean DAR should decline over time due to retro-Michael and preferential high-DAR clearance
    assert res.mean_dar_plasma[-1] <= res.mean_dar_plasma[10] + 1e-3


def test_fcrn_salvage_extends_antibody_half_life() -> None:
    mab_hi = ANTIBODY_PRESETS["trastuzumab"]  # fcrn=0.92
    mab_lo = replace(mab_hi, fcrn_salvage=0.65)
    lnk = LINKER_PRESETS["mc_ggfg"]
    pay = PAYLOAD_PRESETS["dxd"]
    r_hi = simulate_pbpk_pd(mab_hi, lnk, pay, cfg=PBPKConfig(cycles=1, days_post_last_dose=28.0))
    r_lo = simulate_pbpk_pd(mab_lo, lnk, pay, cfg=PBPKConfig(cycles=1, days_post_last_dose=28.0))
    assert r_hi.apparent_t_half_days > r_lo.apparent_t_half_days


def test_compare_dosing_schedules_returns_all_regimens() -> None:
    comp = compare_dosing_schedules(
        ANTIBODY_PRESETS["trastuzumab"],
        LINKER_PRESETS["mc_ggfg"],
        PAYLOAD_PRESETS["dxd"],
    )
    assert {"Q3W_5.4", "Q2W_3.6", "QW_1.8"} == set(comp.keys())
    for metrics in comp.values():
        assert metrics["therapeutic_index"] >= 0.1
