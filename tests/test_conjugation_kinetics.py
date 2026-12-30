"""Tests for cysteine, lysine, and site-specific bioconjugation kinetics."""

from __future__ import annotations

import numpy as np

from conjugata.conjugation_kinetics import ConjugationParams, simulate_conjugation
from conjugata.constants import ANTIBODY_PRESETS, LINKER_PRESETS, PAYLOAD_PRESETS


def test_cysteine_conjugation_conservation_and_isoforms() -> None:
    mab = ANTIBODY_PRESETS["trastuzumab"]
    vc = LINKER_PRESETS["mc_vc_pabc"]
    mmae = PAYLOAD_PRESETS["mmae"]
    res = simulate_conjugation(mab, vc, mmae, ConjugationParams(tcep_eq=2.4, drug_linker_eq=5.2))
    assert res.chemistry == "cysteine"
    assert res.mab_mass_balance_err < 1e-7
    assert res.drug_mass_balance_err < 0.02
    assert abs(float(np.sum(res.dar_fractions)) - 1.0) < 1e-8
    assert abs(sum(res.isoform_fractions.values()) - 1.0) < 1e-6
    # Fab-Fab disulfides are more accessible than hinge disulfides
    assert res.isoform_fractions["D2_fab"] >= res.isoform_fractions["D2_hinge"]


def test_cysteine_dar_monotonic_with_tcep_eq() -> None:
    mab = ANTIBODY_PRESETS["trastuzumab"]
    vc = LINKER_PRESETS["mc_vc_pabc"]
    mmae = PAYLOAD_PRESETS["mmae"]
    r_low = simulate_conjugation(mab, vc, mmae, ConjugationParams(tcep_eq=1.1, drug_linker_eq=8.0))
    r_mid = simulate_conjugation(mab, vc, mmae, ConjugationParams(tcep_eq=2.4, drug_linker_eq=8.0))
    r_high = simulate_conjugation(mab, vc, mmae, ConjugationParams(tcep_eq=4.5, drug_linker_eq=8.0))
    assert r_low.mean_dar < r_mid.mean_dar < r_high.mean_dar


def test_lysine_and_site_specific_homogeneity() -> None:
    mab = ANTIBODY_PRESETS["trastuzumab"]
    dm1 = PAYLOAD_PRESETS["dm1"]
    lys = simulate_conjugation(
        mab,
        LINKER_PRESETS["smcc_noncleavable"],
        dm1,
        ConjugationParams(drug_linker_eq=4.5, ph=7.8),
    )
    ss = simulate_conjugation(
        ANTIBODY_PRESETS["thiomab_igg1"],
        LINKER_PRESETS["mdpr_ringopen"],
        PAYLOAD_PRESETS["mmae"],
        ConjugationParams(tcep_eq=2.5, drug_linker_eq=3.0),
    )
    assert lys.chemistry == "lysine"
    assert ss.chemistry == "site_specific"
    assert lys.mab_mass_balance_err < 1e-7
    assert ss.mab_mass_balance_err < 1e-7
    assert ss.mean_dar <= 2.001
    # Site-specific Thiomab is strictly more homogeneous (lower PDI) than random lysine
    assert ss.pdi < lys.pdi
