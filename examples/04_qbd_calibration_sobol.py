"""Example 04: Joint TRF calibration, profile likelihood, NSGA-II QbD, and Sobol UQ."""

from __future__ import annotations

from conjugata import run_global_sensitivity, run_joint_calibration, run_nsga2_qbd
from conjugata.visualizer import render_pareto_summary, render_sobol_bars


def main() -> None:
    print("=== Multi-Start TRF Inverse Calibration & 1D Profile Likelihoods ===")
    cal = run_joint_calibration(seed=42, n_starts=5, compute_profiles=True)
    print(f"  Residual RMSE={cal.residual_rmse:.3f}, FIM condition={cal.fim_condition_number:.1f}")
    for p in cal.profiles:
        idx = cal.param_names.index(p.name)
        print(
            f"  {p.name:16s}: true={cal.true_params[idx]:.5f}  est={p.mle:.5f}  "
            f"95%CI=[{p.ci_low_95:.5f}, {p.ci_high_95:.5f}]  ident={p.identifiable}"
        )

    print("\n=== Constrained 4-Objective NSGA-II QbD Design Space ===")
    opt = run_nsga2_qbd(pop_size=32, generations=14, seed=42)
    print(render_pareto_summary(opt))

    print("\n=== Morris Screening & Saltelli-Jansen Sobol Variance Decomposition ===")
    sens = run_global_sensitivity(sobol_n=128, morris_trajectories=20, seed=42)
    print(render_sobol_bars(sens))
    print("  Morris mu*:", dict(zip(sens.param_names, [round(float(v), 3) for v in sens.morris_mu_star])))


if __name__ == "__main__":
    main()
