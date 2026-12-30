"""Tests for pure-Python SMILES molecular graph engine and payload ADME."""

from __future__ import annotations

import numpy as np
import pytest

from conjugata.constants import PAYLOAD_PRESETS
from conjugata.exceptions import SMILESParseError
from conjugata.smiles_graph import (
    analyze_payload_library,
    compute_morgan_fingerprint,
    compute_payload_descriptors,
    dice_similarity,
    henderson_hasselbalch_logd,
    lysosomal_trapping_ratio,
    molecular_formula_and_mass,
    parse_smiles,
    predict_passive_permeability,
    tanimoto_similarity,
)


def test_parse_benzene_and_formula() -> None:
    g = parse_smiles("c1ccccc1")
    assert g.num_atoms == 6
    assert g.num_bonds == 6
    assert len(g.rings) == 1
    assert all(a.aromatic and a.in_ring for a in g.atoms)
    formula, mass = molecular_formula_and_mass(g)
    assert formula == "C6H6"
    assert abs(mass - 78.11) < 0.05


def test_parse_all_clinical_payloads() -> None:
    descs, sim, names = analyze_payload_library()
    assert len(descs) == len(PAYLOAD_PRESETS)
    assert sim.shape == (len(names), len(names))
    assert np.allclose(sim, sim.T)
    assert np.allclose(np.diag(sim), 1.0)
    for d in descs:
        assert d.heavy_atoms >= 25
        assert d.ring_count >= 1
        assert d.papp_cm_s > 0.0
        assert d.pgp_efflux_ratio >= 1.0


def test_parse_invalid_smiles_raises() -> None:
    with pytest.raises(SMILESParseError):
        parse_smiles("")
    with pytest.raises(SMILESParseError):
        parse_smiles("CC(C")
    with pytest.raises(SMILESParseError):
        parse_smiles("C1CC")
    with pytest.raises(SMILESParseError):
        parse_smiles("[C")


def test_logd_lysosomal_trapping_and_bystander_contrast() -> None:
    logd_neutral = henderson_hasselbalch_logd(2.5, ph=7.4, pka_basic=None, pka_acidic=None)
    logd_basic_acid = henderson_hasselbalch_logd(2.5, ph=4.8, pka_basic=8.2, pka_acidic=None)
    assert abs(logd_neutral - 2.5) < 1e-9
    assert logd_basic_acid < logd_neutral

    trap_ratio = lysosomal_trapping_ratio(ph_cytosol=7.2, ph_lysosome=4.8, pka_basic=8.2)
    assert trap_ratio > 50.0
    assert lysosomal_trapping_ratio(pka_basic=None) == 1.0

    p_opt = predict_passive_permeability(2.2, 70.0, 480.0, 1)
    p_polar = predict_passive_permeability(-0.8, 160.0, 740.0, 5)
    assert p_opt > p_polar * 10.0

    mmae_desc = compute_payload_descriptors(PAYLOAD_PRESETS["mmae"])
    mmaf_desc = compute_payload_descriptors(PAYLOAD_PRESETS["mmaf"])
    assert mmae_desc.bystander_index > mmaf_desc.bystander_index * 3.0


def test_morgan_fingerprint_similarity_metrics() -> None:
    g1 = parse_smiles(PAYLOAD_PRESETS["mmae"].smiles)
    g2 = parse_smiles(PAYLOAD_PRESETS["mmaf"].smiles)
    g3 = parse_smiles(PAYLOAD_PRESETS["sn38"].smiles)
    fp1 = compute_morgan_fingerprint(g1)
    fp2 = compute_morgan_fingerprint(g2)
    fp3 = compute_morgan_fingerprint(g3)
    assert tanimoto_similarity(fp1, fp1) == 1.0
    assert dice_similarity(fp1, fp1) == 1.0
    # Close auristatin analogs must be more similar than unrelated camptothecin
    assert tanimoto_similarity(fp1, fp2) > tanimoto_similarity(fp1, fp3)
    assert dice_similarity(fp1, fp2) >= tanimoto_similarity(fp1, fp2)
