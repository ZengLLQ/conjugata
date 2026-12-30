"""Command-line interface for Conjugata (9 operational subcommands)."""

from __future__ import annotations

import argparse
import json
from typing import List, Optional

import numpy as np

from .analytics_deconv import analytics_summary
from .benchmarks import run_all_benchmarks
from .bystander_pde import BystanderConfig, simulate_bystander_pde
from .calibration import calibration_summary_dict, run_joint_calibration
from .conjugation_kinetics import ConjugationParams
from .constants import ANTIBODY_PRESETS, LINKER_PRESETS, PAYLOAD_PRESETS
from .linker_stability import compare_linker_stability, predict_arrhenius_shelf_life
from .optimization import run_global_sensitivity, run_nsga2_qbd
from .pbpk_pd import PBPKConfig, simulate_pbpk_pd
from .smiles_graph import analyze_payload_library
from .stochastic_ssa import SSAConfig, simulate_cohort_ssa
from .visualizer import (
    render_benchmark_table,
    render_bystander_profile,
    render_dar_bars,
    render_hic_chromatogram,
    render_oeb5_plc_diagram,
    render_pareto_summary,
    render_pbpk_curves,
    render_sobol_bars,
    render_spc_chart,
    render_tanimoto_heatmap,
)
from .workflows import run_conjugation_and_analytics, run_plant_plc_gmp_workflow


def _cmd_payloads(args: argparse.Namespace) -> int:
    descs, sim, names = analyze_payload_library()
    print("=== ADC Payload Library Descriptors ===")
    print("  Key           | Formula       |    MW | Rings | TPSA | logD74 |   Papp (cm/s) | Efflux | Byst")
    print("  --------------+---------------+-------+-------+------+--------+---------------+--------+-----")
    for d in descs:
        print(
            f"  {d.name:13s} | {d.formula:13s} | {d.mw_da:5.1f} | {d.ring_count:5d} | {d.tpsa_a2:4.0f} |"
            f"  {d.logd_74:5.2f} | {d.papp_cm_s:13.2e} | {d.pgp_efflux_ratio:6.2f} | {d.bystander_index:4.2f}"
        )
    print()
    print(render_tanimoto_heatmap(names, sim))
    if args.json:
        print(json.dumps({"payloads": [d.__dict__ for d in descs]}, indent=2))
    return 0


def _cmd_conjugate(args: argparse.Namespace) -> int:
    pkg = run_conjugation_and_analytics(
        mab_key=args.mab,
        linker_key=args.linker,
        payload_key=args.payload,
        params=ConjugationParams(tcep_eq=args.tcep_eq, drug_linker_eq=args.drug_eq, ph=args.ph),
    )
    print(
        f"mAb={pkg.mab_profile.key} pI={pkg.mab_profile.isoelectric_point:.2f} "
        f"SAP={pkg.mab_profile.max_sap_patch:.3f} DevScore={pkg.mab_profile.developability_score:.1f}"
    )
    print(
        f"Conjugation ({pkg.conjugation.chemistry}): mean DAR={pkg.conjugation.mean_dar:.3f}, "
        f"PDI={pkg.conjugation.pdi:.3f}, D0={pkg.conjugation.unconjugated_frac * 100:.1f}%, "
        f"mb_err={pkg.conjugation.mab_mass_balance_err:.2e}"
    )
    print(render_dar_bars(pkg.conjugation.dar_values, pkg.conjugation.dar_fractions))
    print(render_hic_chromatogram(pkg.hic))
    print("Orthogonal Release:", json.dumps(analytics_summary(pkg.hic, pkg.lcms, pkg.sec_mals)))
    shelf = predict_arrhenius_shelf_life(
        ANTIBODY_PRESETS[args.mab], LINKER_PRESETS[args.linker], PAYLOAD_PRESETS[args.payload],
        dar=pkg.conjugation.mean_dar,
    )
    print(
        f"Arrhenius Shelf-Life: ddG_agg={shelf.ddg_agg_kcal_mol:.2f} kcal/mol, "
        f"T90(5C)={shelf.predicted_t90_months_5c:.1f} mo, HMW@24m={shelf.hmw_at_24m_5c_frac * 100:.2f}%"
    )
    return 0


def _cmd_bystander(args: argparse.Namespace) -> int:
    mab = ANTIBODY_PRESETS[args.mab]
    linker = LINKER_PRESETS[args.linker]
    payload = PAYLOAD_PRESETS[args.payload]
    cfg = BystanderConfig(
        geometry=args.geometry,
        ag_pos_fraction=args.ag_pos_fraction,
        hours=args.hours,
        n_shells=args.shells,
    )
    res = simulate_bystander_pde(mab, linker, payload, cfg)
    print(render_bystander_profile(res))
    print(
        f"Total kill={res.overall_total_kill * 100:.1f}%, "
        f"uniformity={res.uniformity_index:.3f}, flux_err={res.mass_balance_err:.2e}"
    )
    return 0


def _cmd_pbpk(args: argparse.Namespace) -> int:
    mab = ANTIBODY_PRESETS[args.mab]
    linker = LINKER_PRESETS[args.linker]
    payload = PAYLOAD_PRESETS[args.payload]
    res = simulate_pbpk_pd(
        mab,
        linker,
        payload,
        cfg=PBPKConfig(dose_mg_kg=args.dose_mg_kg, cycles=args.cycles, cycle_interval_days=args.interval_days),
    )
    print(render_pbpk_curves(res))
    print(
        f"NCA: Cmax={res.cmax_mab_ug_ml:.1f} ug/mL, t1/2={res.apparent_t_half_days:.2f} d, "
        f"CL={res.clearance_l_day:.3f} L/d, TI={res.therapeutic_index_est:.2f}, mb_err={res.dar_mass_balance_err:.4f}"
    )
    stab = compare_linker_stability({args.linker: linker})[args.linker]
    print(f"Linker 7d intact={stab['intact_7d_frac'] * 100:.1f}%, lyso T50={stab['lyso_t50_hr']:.2f} h")
    return 0


def _cmd_ssa(args: argparse.Namespace) -> int:
    res = simulate_cohort_ssa(
        ANTIBODY_PRESETS[args.mab],
        LINKER_PRESETS[args.linker],
        PAYLOAD_PRESETS[args.payload],
        SSAConfig(n_cells=args.cells, hours=args.hours, seed=args.seed),
    )
    print(
        f"Gillespie SSA (n={args.cells}, {args.hours:.0f}h, events={res.total_events_fired}): "
        f"Ag+ kill={res.ag_pos_kill_final * 100:.1f}%, Ag- bystander={res.ag_neg_bystander_kill_final * 100:.1f}%, "
        f"persisters={res.persister_frac_final * 100:.1f}%, Jensen gap={res.jensen_gap_abs:.3f}"
    )
    return 0


def _cmd_plant(args: argparse.Namespace) -> int:
    pkg = run_plant_plc_gmp_workflow(
        inject_breach=args.inject_breach,
        inject_runaway=args.inject_runaway,
        run_tamper_test=args.tamper_test,
    )
    print(render_oeb5_plc_diagram(pkg.telemetry))
    print(
        f"ISA-88 Batch {pkg.batch_audit.batch_id}: state={pkg.batch_audit.final_state}, "
        f"records={pkg.batch_audit.record_count}, integrity={pkg.batch_audit.integrity_ok}, "
        f"tamper_caught={pkg.batch_audit.tamper_detected_on_test}, trips={pkg.plc_trips}"
    )
    print(f"Merkle Root: {pkg.batch_audit.merkle_root}")
    if pkg.batch_audit.reconciliation:
        rec = pkg.batch_audit.reconciliation
        print(f"Lot Mass Balance: {rec.reconciliation_pct:.2f}% (GMP spec={rec.within_gmp_spec})")
    print(
        f"PAT PLS1 Soft-Sensor: R2={pkg.pls_model.train_r2:.3f}, "
        f"Q2_CV={pkg.pls_model.cv_q2:.3f}, RMSECV={pkg.pls_model.rmsecv:.3f}"
    )
    print(render_spc_chart(pkg.pca_model, np.asarray(pkg.fault_t2), np.asarray(pkg.fault_q)))
    return 0


def _cmd_calibrate(args: argparse.Namespace) -> int:
    res = run_joint_calibration(seed=args.seed, n_starts=args.starts, compute_profiles=True)
    print(f"=== Joint TRF Calibration (RMSE={res.residual_rmse:.3f}, FIM cond={res.fim_condition_number:.1f}) ===")
    for p in res.profiles:
        i = res.param_names.index(p.name)
        print(
            f"  {p.name:16s}: true={res.true_params[i]:.5f}  est={p.mle:.5f}  "
            f"err={res.relative_errors_pct[i]:5.2f}%  "
            f"95%CI=[{p.ci_low_95:.5f}, {p.ci_high_95:.5f}]  ident={p.identifiable}"
        )
    if args.json:
        print(json.dumps(calibration_summary_dict(res), indent=2))
    return 0


def _cmd_optimize(args: argparse.Namespace) -> int:
    opt = run_nsga2_qbd(pop_size=args.pop, generations=args.generations, seed=args.seed)
    sens = run_global_sensitivity(sobol_n=args.sobol_n, morris_trajectories=16, seed=args.seed)
    print(render_pareto_summary(opt))
    print()
    print(render_sobol_bars(sens))
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    suite = run_all_benchmarks()
    print(render_benchmark_table(suite))
    if args.json:
        print(json.dumps(suite.to_dict(), indent=2))
    return 0 if suite.all_passed else 1


def build_parser() -> argparse.ArgumentParser:
    """Build top-level CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="conjugata",
        description="Antibody-drug conjugate biophysics, transport, PBPK/PD, and OEB-5 plant simulator.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_pay = sub.add_parser("payloads", help="Analyze SMILES descriptors and Tanimoto similarity.")
    p_pay.add_argument("--json", action="store_true")
    p_pay.set_defaults(func=_cmd_payloads)

    p_conj = sub.add_parser("conjugate", help="Simulate bioconjugation and HIC/LC-MS/SEC-MALS.")
    p_conj.add_argument("--mab", default="trastuzumab", choices=sorted(ANTIBODY_PRESETS))
    p_conj.add_argument("--linker", default="mc_vc_pabc", choices=sorted(LINKER_PRESETS))
    p_conj.add_argument("--payload", default="mmae", choices=sorted(PAYLOAD_PRESETS))
    p_conj.add_argument("--tcep-eq", type=float, default=2.45)
    p_conj.add_argument("--drug-eq", type=float, default=5.2)
    p_conj.add_argument("--ph", type=float, default=7.4)
    p_conj.set_defaults(func=_cmd_conjugate)

    p_bys = sub.add_parser("bystander", help="Run radial tumor spheroid/Krogh bystander PDE.")
    p_bys.add_argument("--mab", default="trastuzumab", choices=sorted(ANTIBODY_PRESETS))
    p_bys.add_argument("--linker", default="mc_ggfg", choices=sorted(LINKER_PRESETS))
    p_bys.add_argument("--payload", default="dxd", choices=sorted(PAYLOAD_PRESETS))
    p_bys.add_argument("--geometry", default="spheroid", choices=["spheroid", "krogh"])
    p_bys.add_argument("--ag-pos-fraction", type=float, default=0.5)
    p_bys.add_argument("--hours", type=float, default=120.0)
    p_bys.add_argument("--shells", type=int, default=20)
    p_bys.set_defaults(func=_cmd_bystander)

    p_pk = sub.add_parser("pbpk", help="Run DAR-resolved PBPK, Friberg ANC, and TGI PD.")
    p_pk.add_argument("--mab", default="trastuzumab", choices=sorted(ANTIBODY_PRESETS))
    p_pk.add_argument("--linker", default="mc_ggfg", choices=sorted(LINKER_PRESETS))
    p_pk.add_argument("--payload", default="dxd", choices=sorted(PAYLOAD_PRESETS))
    p_pk.add_argument("--dose-mg-kg", type=float, default=5.4)
    p_pk.add_argument("--cycles", type=int, default=3)
    p_pk.add_argument("--interval-days", type=float, default=21.0)
    p_pk.set_defaults(func=_cmd_pbpk)

    p_ssa = sub.add_parser("ssa", help="Run single-cell heterogeneous Gillespie SSA.")
    p_ssa.add_argument("--mab", default="trastuzumab", choices=sorted(ANTIBODY_PRESETS))
    p_ssa.add_argument("--linker", default="mc_ggfg", choices=sorted(LINKER_PRESETS))
    p_ssa.add_argument("--payload", default="dxd", choices=sorted(PAYLOAD_PRESETS))
    p_ssa.add_argument("--cells", type=int, default=80)
    p_ssa.add_argument("--hours", type=float, default=72.0)
    p_ssa.add_argument("--seed", type=int, default=42)
    p_ssa.set_defaults(func=_cmd_ssa)

    p_pl = sub.add_parser("plant", help="Simulate OEB-5 plant skid, PLC, ISA-88, PAT, and EBR.")
    p_pl.add_argument("--inject-breach", action="store_true")
    p_pl.add_argument("--inject-runaway", action="store_true")
    p_pl.add_argument("--tamper-test", action="store_true")
    p_pl.set_defaults(func=_cmd_plant)

    p_cal = sub.add_parser("calibrate", help="Run multi-start TRF calibration and profile likelihoods.")
    p_cal.add_argument("--seed", type=int, default=42)
    p_cal.add_argument("--starts", type=int, default=4)
    p_cal.add_argument("--json", action="store_true")
    p_cal.set_defaults(func=_cmd_calibrate)

    p_opt = sub.add_parser("optimize", help="Run NSGA-II QbD Pareto and Sobol sensitivity analysis.")
    p_opt.add_argument("--pop", type=int, default=28)
    p_opt.add_argument("--generations", type=int, default=12)
    p_opt.add_argument("--sobol-n", type=int, default=64)
    p_opt.add_argument("--seed", type=int, default=42)
    p_opt.set_defaults(func=_cmd_optimize)

    p_bm = sub.add_parser("benchmark", help="Execute all 10 quantitative verification benchmarks.")
    p_bm.add_argument("--json", action="store_true")
    p_bm.set_defaults(func=_cmd_benchmark)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entry point returning POSIX exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
