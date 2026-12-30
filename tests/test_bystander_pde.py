"""Tests for radial tumor spheroid and Krogh-capillary bystander PDE solver."""

from __future__ import annotations

import numpy as np

from conjugata.bystander_pde import BystanderConfig, simulate_bystander_pde
from conjugata.constants import ANTIBODY_PRESETS, LINKER_PRESETS, PAYLOAD_PRESETS


def test_spheroid_flux_conservation_and_bsb() -> None:
    res = simulate_bystander_pde(
        ANTIBODY_PRESETS["trastuzumab"],
        LINKER_PRESETS["mc_ggfg"],
        PAYLOAD_PRESETS["dxd"],
        BystanderConfig(geometry="spheroid", n_shells=20, hours=96.0),
    )
    assert res.mass_balance_err < 1e-12
    assert res.binding_site_barrier_index > 1.0
    assert 0.0 <= res.overall_ag_pos_kill <= 1.0
    assert 0.0 <= res.overall_ag_neg_kill <= 1.0
    assert np.all(res.dead_ag_pos >= 0.0) and np.all(res.dead_ag_pos <= 1.0)


def test_bystander_effect_cleavable_outperforms_noncleavable() -> None:
    mab = ANTIBODY_PRESETS["trastuzumab"]
    cfg = BystanderConfig(geometry="spheroid", n_shells=18, hours=108.0, ag_pos_fraction=0.5)
    dxd = simulate_bystander_pde(mab, LINKER_PRESETS["mc_ggfg"], PAYLOAD_PRESETS["dxd"], cfg)
    dm1 = simulate_bystander_pde(mab, LINKER_PRESETS["smcc_noncleavable"], PAYLOAD_PRESETS["dm1"], cfg)
    assert dxd.overall_ag_neg_kill > dm1.overall_ag_neg_kill + 0.15


def test_krogh_capillary_geometry_runs_and_decays_radially() -> None:
    res = simulate_bystander_pde(
        ANTIBODY_PRESETS["trastuzumab"],
        LINKER_PRESETS["mc_vc_pabc"],
        PAYLOAD_PRESETS["mmae"],
        BystanderConfig(geometry="krogh", radius_um=140.0, capillary_radius_um=10.0, n_shells=16, hours=72.0),
    )
    assert res.geometry == "krogh"
    assert res.mass_balance_err < 1e-12
    # Near-capillary free ADC concentration should exceed distant edge
    assert res.adc_free_nm[-1, 0] > res.adc_free_nm[-1, -1]
