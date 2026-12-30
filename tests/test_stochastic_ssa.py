"""Tests for single-cell heterogeneous Gillespie SSA simulation."""

from __future__ import annotations

import numpy as np

from conjugata.constants import ANTIBODY_PRESETS, LINKER_PRESETS, PAYLOAD_PRESETS
from conjugata.stochastic_ssa import SSAConfig, simulate_cohort_ssa


def test_ssa_reproducibility_and_monotonic_survival() -> None:
    mab = ANTIBODY_PRESETS["trastuzumab"]
    lnk = LINKER_PRESETS["mc_ggfg"]
    pay = PAYLOAD_PRESETS["dxd"]
    cfg = SSAConfig(n_cells=60, hours=48.0, seed=17)
    r1 = simulate_cohort_ssa(mab, lnk, pay, cfg)
    r2 = simulate_cohort_ssa(mab, lnk, pay, cfg)
    assert np.allclose(r1.alive_total_frac, r2.alive_total_frac)
    assert r1.total_events_fired == r2.total_events_fired
    # Cell death is irreversible so survival curves must be monotonically non-increasing
    assert np.all(np.diff(r1.alive_total_frac) <= 1e-12)
    assert r1.ag_pos_kill_final >= r1.ag_neg_bystander_kill_final


def test_ssa_bystander_difference_cleavable_vs_noncleavable() -> None:
    mab = ANTIBODY_PRESETS["trastuzumab"]
    cfg = SSAConfig(n_cells=80, hours=72.0, ag_pos_fraction=0.6, seed=9)
    r_dxd = simulate_cohort_ssa(mab, LINKER_PRESETS["mc_ggfg"], PAYLOAD_PRESETS["dxd"], cfg)
    r_dm1 = simulate_cohort_ssa(mab, LINKER_PRESETS["smcc_noncleavable"], PAYLOAD_PRESETS["dm1"], cfg)
    assert r_dxd.ag_neg_bystander_kill_final >= r_dm1.ag_neg_bystander_kill_final
