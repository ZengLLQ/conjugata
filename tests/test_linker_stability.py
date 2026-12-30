"""Tests for linker cleavage, retro-Michael stabilization, and Arrhenius shelf-life."""

from __future__ import annotations

from conjugata.constants import ANTIBODY_PRESETS, LINKER_PRESETS, PAYLOAD_PRESETS
from conjugata.linker_stability import (
    compare_linker_stability,
    predict_arrhenius_shelf_life,
    simulate_lysosomal_release,
    simulate_plasma_stability,
)


def test_ring_opening_stabilizes_maleimide_plasma_retention() -> None:
    vc = LINKER_PRESETS["mc_vc_pabc"]
    mdpr = LINKER_PRESETS["mdpr_ringopen"]
    r_vc = simulate_plasma_stability(vc, hours=336.0)
    r_mdpr = simulate_plasma_stability(mdpr, hours=336.0)
    assert r_vc.mass_balance_err < 1e-8
    assert r_mdpr.mass_balance_err < 1e-8
    # Self-hydrolyzing mDPR dramatically improves intact conjugate retention
    assert r_mdpr.intact_total_frac[-1] > r_vc.intact_total_frac[-1]
    assert r_mdpr.ring_open_stable_frac[-1] > r_vc.ring_open_stable_frac[-1]


def test_lysosomal_cleavage_cleavable_vs_noncleavable_and_gsh() -> None:
    r_cat = simulate_lysosomal_release(LINKER_PRESETS["mc_vc_pabc"], hours=24.0)
    r_non = simulate_lysosomal_release(LINKER_PRESETS["smcc_noncleavable"], hours=24.0)
    r_dis = simulate_lysosomal_release(LINKER_PRESETS["spdb_disulfide"], cytosolic_gsh_mm=5.0, hours=24.0)
    assert r_cat.mass_balance_err < 1e-7
    assert r_cat.active_payload_frac[-1] > r_non.active_payload_frac[-1]
    assert r_dis.active_payload_frac[-1] > 0.85


def test_arrhenius_shelf_life_temperature_and_dar_sensitivity() -> None:
    mab = ANTIBODY_PRESETS["trastuzumab"]
    vc = LINKER_PRESETS["mc_vc_pabc"]
    mmae = PAYLOAD_PRESETS["mmae"]
    s2 = predict_arrhenius_shelf_life(mab, vc, mmae, dar=2.0)
    s8 = predict_arrhenius_shelf_life(mab, vc, mmae, dar=8.0)
    assert s2.predicted_t90_months_5c > s2.predicted_t90_months_25c
    assert s2.k_agg_per_month[0] < s2.k_agg_per_month[-1]
    assert s2.predicted_t90_months_5c > s8.predicted_t90_months_5c

    comp = compare_linker_stability(LINKER_PRESETS)
    assert set(comp.keys()) == set(LINKER_PRESETS.keys())
