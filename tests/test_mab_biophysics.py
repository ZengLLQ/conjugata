"""Tests for antibody biophysics, pI titration, SAP patches, and Beer-Lambert."""

from __future__ import annotations

import numpy as np
import pytest

from conjugata.constants import ANTIBODY_PRESETS, LINKER_PRESETS, PAYLOAD_PRESETS
from conjugata.exceptions import DeconvolutionError
from conjugata.mab_biophysics import (
    aggregation_free_energy_shift,
    beer_lambert_matrix,
    charge_titration_curve,
    net_charge_at_ph,
    profile_antibody,
    scan_sequence_liabilities,
    sequence_extinction_280,
    sequence_mass,
    solve_isoelectric_point,
    spatial_aggregation_profile,
    summary_dict,
)


def test_isoelectric_point_and_monotonic_titration() -> None:
    seq = ANTIBODY_PRESETS["trastuzumab"].hc_variable_seq
    pi_val = solve_isoelectric_point(seq)
    assert 6.0 < pi_val < 10.5
    assert abs(net_charge_at_ph(seq, pi_val)) < 1e-4

    ph, q = charge_titration_curve(seq)
    assert len(ph) == len(q)
    # Net charge must strictly decrease as pH rises
    assert np.all(np.diff(q) < 0.0)


def test_extinction_mass_and_free_cys_shift() -> None:
    seq = "ACDEWYM"
    assert sequence_mass(seq, monoisotopic=False) > sequence_mass(seq, monoisotopic=True)
    assert sequence_extinction_280("WY", paired_cystines=1) == pytest.approx(5500.0 + 1490.0 + 125.0)
    q_ox = net_charge_at_ph("AAACCCAAA", 9.0, free_cysteines=0)
    q_red = net_charge_at_ph("AAACCCAAA", 9.0, free_cysteines=3)
    assert q_red < q_ox


def test_sap_liabilities_and_profile_all_presets() -> None:
    for key, spec in ANTIBODY_PRESETS.items():
        prof = profile_antibody(spec)
        assert prof.key == key
        assert 0.0 <= prof.developability_score <= 100.0
        assert prof.fragment_mass_avg_da > 20000.0
        d = summary_dict(prof)
        assert d["key"] == key
    sap, peak, pos = spatial_aggregation_profile("IIIIIIIDDDDDEEEEE", window=5)
    assert peak > 0.8
    assert pos < 7
    assert len(sap) == len("IIIIIIIDDDDDEEEEE")
    motifs = scan_sequence_liabilities("AANGSSDGMWNKT", "HC")
    cats = {m.category for m in motifs}
    assert {"deamidation", "isomerization", "oxidation", "n_glycosylation"}.issubset(cats)


def test_aggregation_ddg_and_beer_lambert_matrix() -> None:
    vc = LINKER_PRESETS["mc_vc_pabc"]
    mmae = PAYLOAD_PRESETS["mmae"]
    ddg_low = aggregation_free_energy_shift(2.0, vc, mmae, formulation_ph=5.5, ionic_strength_mm=20.0)
    ddg_high = aggregation_free_energy_shift(8.0, vc, mmae, formulation_ph=7.5, ionic_strength_mm=150.0)
    assert ddg_high < ddg_low

    mat, cond = beer_lambert_matrix(ANTIBODY_PRESETS["trastuzumab"], vc, mmae)
    assert mat.shape == (2, 2)
    assert 1.0 < cond < 200.0
    # Zero pathlength makes matrix singular
    with pytest.raises(DeconvolutionError):
        beer_lambert_matrix(ANTIBODY_PRESETS["trastuzumab"], vc, mmae, pathlength_cm=0.0)
