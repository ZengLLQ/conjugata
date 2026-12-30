"""Tests for TRF inverse calibration, profile likelihood, NSGA-II, and Sobol UQ."""

from __future__ import annotations

import numpy as np

from conjugata.calibration import calibration_summary_dict, run_joint_calibration
from conjugata.optimization import evaluate_adc_qbd, run_global_sensitivity, run_nsga2_qbd


def test_joint_trf_calibration_and_profile_likelihood() -> None:
    res = run_joint_calibration(seed=42, n_starts=4, compute_profiles=True)
    assert len(res.param_names) == 3
    assert len(res.profiles) == 3
    assert np.all(res.relative_errors_pct < 35.0)
    assert np.isfinite(res.fim_condition_number)
    for prof in res.profiles:
        assert prof.ci_low_95 <= prof.mle <= prof.ci_high_95
    sdict = calibration_summary_dict(res)
    assert "k_cat_hr" in sdict


def test_nsga2_pareto_and_sobol_sensitivity() -> None:
    ev = evaluate_adc_qbd(np.array([2.4, 5.2, 7.4, 2.0, 1.0]))
    assert 2.0 <= ev.dar <= 5.5
    assert ev.constraint_violation == 0.0

    opt = run_nsga2_qbd(pop_size=28, generations=12, seed=42)
    assert len(opt.pareto_x) >= 3
    assert opt.feasible_fraction >= 0.9
    assert opt.final_hv >= opt.initial_hv * 0.98

    sens = run_global_sensitivity(sobol_n=64, morris_trajectories=12, seed=42)
    assert np.all((sens.sobol_s1 >= 0.0) & (sens.sobol_s1 <= 1.0))
    assert np.all(sens.sobol_st >= sens.sobol_s1 - 1e-12)
    assert float(np.sum(sens.sobol_s1)) <= 1.25
    assert 0.0 <= sens.ich_q8_pos <= 1.0
