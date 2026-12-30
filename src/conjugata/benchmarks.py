"""Quantitative scientific, numerical, and PLC safety verification benchmarks."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from .analytics_deconv import invert_uv_vis_dar, simulate_and_deconvolve_hic
from .bystander_pde import BystanderConfig, simulate_bystander_pde
from .conjugation_kinetics import ConjugationParams, simulate_conjugation
from .constants import ANTIBODY_PRESETS, LINKER_PRESETS, PAYLOAD_PRESETS
from .isa88_batch import ISA88BatchController
from .mab_biophysics import beer_lambert_matrix
from .optimization import run_global_sensitivity, run_nsga2_qbd
from .pat_spc import fit_nipals_pca, project_pca_sample, synthesize_pat_raman_dataset
from .pbpk_pd import PBPKConfig, simulate_pbpk_pd
from .plc_runtime import (
    DEFAULT_CONJUGATION_ST,
    PLCRuntime,
    compile_st,
    verify_safety_interlocks,
)
from .smiles_graph import analyze_payload_library
from .stochastic_ssa import SSAConfig, simulate_cohort_ssa


@dataclass(frozen=True)
class BenchmarkEntry:
    index: int
    name: str
    passed: bool
    metric_str: str
    elapsed_ms: float


@dataclass(frozen=True)
class BenchmarkSuiteResult:
    results: List[BenchmarkEntry]
    passed_count: int
    all_passed: bool
    total_ms: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "passed_count": self.passed_count,
            "total": len(self.results),
            "all_passed": self.all_passed,
            "total_ms": round(self.total_ms, 2),
            "benchmarks": [
                {
                    "index": b.index,
                    "name": b.name,
                    "passed": b.passed,
                    "metric": b.metric_str,
                    "elapsed_ms": round(b.elapsed_ms, 2),
                }
                for b in self.results
            ],
        }


def run_all_benchmarks() -> BenchmarkSuiteResult:
    """Execute all 10 quantitative verification benchmarks end-to-end."""
    entries: List[BenchmarkEntry] = []
    mab = ANTIBODY_PRESETS["trastuzumab"]
    vc = LINKER_PRESETS["mc_vc_pabc"]
    ggfg = LINKER_PRESETS["mc_ggfg"]
    smcc = LINKER_PRESETS["smcc_noncleavable"]
    mmae = PAYLOAD_PRESETS["mmae"]
    dxd = PAYLOAD_PRESETS["dxd"]
    dm1 = PAYLOAD_PRESETS["dm1"]

    # 1. Conjugation stoichiometry & conservation
    t0 = time.perf_counter()
    c_res = simulate_conjugation(mab, vc, mmae, ConjugationParams(tcep_eq=2.4, drug_linker_eq=5.2))
    ok1 = c_res.mab_mass_balance_err < 1e-7 and 2.5 < c_res.mean_dar < 6.0
    entries.append(BenchmarkEntry(1, "Conjugation ODE mass conservation", ok1,
                                  f"err={c_res.mab_mass_balance_err:.1e}, DAR={c_res.mean_dar:.2f}",
                                  (time.perf_counter() - t0) * 1000.0))

    # 2. SMILES parser, rings & Tanimoto symmetry
    t0 = time.perf_counter()
    descs, sim, _ = analyze_payload_library()
    sym_err = float(np.max(np.abs(sim - sim.T)))
    diag_ok = bool(np.allclose(np.diag(sim), 1.0))
    ok2 = len(descs) == len(PAYLOAD_PRESETS) and sym_err < 1e-12 and diag_ok and all(d.heavy_atoms >= 20 for d in descs)
    entries.append(BenchmarkEntry(2, "SMILES graph & Tanimoto symmetry", ok2,
                                  f"n={len(descs)}, sym={sym_err:.1e}",
                                  (time.perf_counter() - t0) * 1000.0))

    # 3. Beer-Lambert UV-Vis DAR recovery
    t0 = time.perf_counter()
    e_mat, cond = beer_lambert_matrix(mab, vc, mmae)
    true_c = np.array([1.0e-5, 4.2e-5])
    abs_obs = e_mat @ true_c
    uv_res = invert_uv_vis_dar(mab, vc, mmae, float(abs_obs[0]), float(abs_obs[1]))
    ok3 = abs(uv_res.dar - 4.2) < 1e-6 and cond < 500.0
    entries.append(BenchmarkEntry(3, "UV-Vis Beer-Lambert DAR inversion", ok3,
                                  f"DAR={uv_res.dar:.3f}, cond={cond:.1f}",
                                  (time.perf_counter() - t0) * 1000.0))

    # 4. HIC EMG forward/NNLS deconvolution accuracy
    t0 = time.perf_counter()
    hic = simulate_and_deconvolve_hic(c_res.dar_values, c_res.dar_fractions, vc, mmae, noise_level=0.003, seed=7)
    ok4 = hic.fit_rmse < 0.02 and abs(hic.recovered_mean_dar - hic.true_mean_dar) < 0.08
    entries.append(
        BenchmarkEntry(
            4,
            "HIC EMG NNLS deconvolution accuracy",
            ok4,
            f"RMSE={hic.fit_rmse:.4f}, dDAR={abs(hic.recovered_mean_dar - hic.true_mean_dar):.3f}",
            (time.perf_counter() - t0) * 1000.0,
        )
    )

    # 5. Spheroid radial PDE flux conservation & binding-site barrier
    t0 = time.perf_counter()
    b_dxd = simulate_bystander_pde(mab, ggfg, dxd, BystanderConfig(n_shells=20, hours=96.0, ag_pos_fraction=0.5))
    ok5 = b_dxd.mass_balance_err < 1e-12 and b_dxd.binding_site_barrier_index > 1.0
    entries.append(BenchmarkEntry(5, "Spheroid FVM flux conservation & BSB", ok5,
                                  f"err={b_dxd.mass_balance_err:.1e}, Th={b_dxd.binding_site_barrier_index:.1f}",
                                  (time.perf_counter() - t0) * 1000.0))

    # 6. Bystander killing advantage (cleavable DXd > non-cleavable DM1)
    t0 = time.perf_counter()
    b_dm1 = simulate_bystander_pde(mab, smcc, dm1, BystanderConfig(n_shells=20, hours=96.0, ag_pos_fraction=0.5))
    gain = b_dxd.overall_ag_neg_kill - b_dm1.overall_ag_neg_kill
    ok6 = gain > 0.15
    entries.append(BenchmarkEntry(6, "Bystander kill gain (DXd vs SMCC-DM1)", ok6,
                                  f"dAg-={gain * 100.0:+.1f}%",
                                  (time.perf_counter() - t0) * 1000.0))

    # 7. PBPK mass balance, FcRn half-life & Friberg ANC nadir
    t0 = time.perf_counter()
    pk = simulate_pbpk_pd(mab, ggfg, dxd, cfg=PBPKConfig(dose_mg_kg=5.4, cycles=2))
    ok7 = pk.dar_mass_balance_err < 0.02 and 3.0 < pk.apparent_t_half_days < 30.0 and pk.anc_nadir_g_l < 4.5
    entries.append(BenchmarkEntry(7, "PBPK mass balance & Friberg ANC", ok7,
                                  f"mb={pk.dar_mass_balance_err:.3f}, t1/2={pk.apparent_t_half_days:.1f}d",
                                  (time.perf_counter() - t0) * 1000.0))

    # 8. Stochastic Gillespie SSA heterogeneity & events
    t0 = time.perf_counter()
    ssa = simulate_cohort_ssa(mab, ggfg, dxd, SSAConfig(n_cells=60, hours=48.0, seed=7))
    ok8 = (
        ssa.total_events_fired > 100
        and 0.0 <= ssa.persister_frac_final <= 1.0
        and ssa.ag_pos_kill_final >= ssa.ag_neg_bystander_kill_final
    )
    entries.append(BenchmarkEntry(8, "Gillespie SSA cohort survival", ok8,
                                  f"ev={ssa.total_events_fired}, gap={ssa.jensen_gap_abs:.2f}",
                                  (time.perf_counter() - t0) * 1000.0))

    # 9. PLC ST safety verifier, breach E-stop & EBR 1-byte tamper detection
    t0 = time.perf_counter()
    bad_st = DEFAULT_CONJUGATION_ST.replace("AND (DP_ISO <= -25.0)", "")
    bad_report = verify_safety_interlocks(compile_st(bad_st))
    rt = PLCRuntime(compile_st(DEFAULT_CONJUGATION_ST))
    nom_tags = rt.scan({"DP_ISO": -52.0, "QUENCH_RATIO": 4.0, "REACTOR_TEMP": 22.0})
    trip_tags = rt.scan({"DP_ISO": -15.0})
    batch = ISA88BatchController("LOT-BM-001")
    batch.transition("RUNNING", "2026-12-30T00:00:00Z", payload={"dp_iso": -52.0})
    clean_ok, _ = batch.ebr.verify_integrity()
    batch.ebr.records[0].payload["dp_iso"] = -10.0  # tamper 1 field
    tamper_ok, _ = batch.ebr.verify_integrity()
    ok9 = (
        (not bad_report.passed)
        and nom_tags["PUMP_CONJ_RUN"]
        and (not trip_tags["PUMP_CONJ_RUN"])
        and clean_ok
        and (not tamper_ok)
    )
    entries.append(BenchmarkEntry(9, "PLC interlock & EBR tamper checks", ok9,
                                  f"bad=caught, trip={trip_tags['TRIP_CODE']}, tmp=det",
                                  (time.perf_counter() - t0) * 1000.0))

    # 10. NSGA-II HV gain, Sobol bounds & PAT PCA fault detection
    t0 = time.perf_counter()
    opt = run_nsga2_qbd(pop_size=24, generations=10, seed=42)
    sens = run_global_sensitivity(sobol_n=64, morris_trajectories=12, seed=42)
    xn, xf, _ = synthesize_pat_raman_dataset(n_normal=40, n_fault=8, seed=42)
    pca = fit_nipals_pca(xn, n_components=2)
    t2_f, q_f, _ = project_pca_sample(pca, xf)
    ok10 = (
        (opt.final_hv >= opt.initial_hv * 0.98)
        and (float(np.sum(sens.sobol_s1)) <= 1.25)
        and bool(np.all(t2_f > pca.t2_ucl))
    )
    entries.append(BenchmarkEntry(10, "NSGA-II HV, Sobol & PAT PCA alarm", ok10,
                                  f"dHV={opt.final_hv - opt.initial_hv:+.3f}, Q_f={float(np.mean(q_f)):.1f}",
                                  (time.perf_counter() - t0) * 1000.0))

    total_ms = sum(e.elapsed_ms for e in entries)
    passed_cnt = sum(1 for e in entries if e.passed)
    return BenchmarkSuiteResult(
        results=entries,
        passed_count=passed_cnt,
        all_passed=(passed_cnt == len(entries)),
        total_ms=total_ms,
    )
