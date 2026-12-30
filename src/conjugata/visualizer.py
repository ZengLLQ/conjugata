"""Strict 7-bit ASCII terminal visualizers for Conjugata.

Every rendered string strictly uses ASCII codes 0-127 so Windows cp1252,
POSIX ASCII locales, and headless CI consoles never raise UnicodeEncodeError.
"""

from __future__ import annotations

from typing import List, Sequence

import numpy as np

from .analytics_deconv import HICDeconvolutionResult
from .benchmarks import BenchmarkSuiteResult
from .bystander_pde import BystanderResult
from .optimization import NSGAIResult, SensitivityResult
from .pat_spc import PCASPCResult
from .pbpk_pd import PBPKResult
from .plant_twin import PlantTelemetry


def assert_ascii(text: str) -> str:
    """Guarantee rendered output contains strictly 7-bit ASCII characters."""
    text.encode("ascii")
    return text


def render_dar_bars(dar_values: np.ndarray, fracs: np.ndarray, title: str = "DAR Distribution", width: int = 36) -> str:
    """Render horizontal ASCII histogram for DAR species fractions."""
    lines = [f"=== {title} ==="]
    max_f = max(float(np.max(fracs)), 1e-9)
    for d, f in zip(dar_values, fracs):
        n_hash = int(round((float(f) / max_f) * width))
        bar = "#" * n_hash + "." * (width - n_hash)
        lines.append(f"  DAR {int(round(d)):2d} |{bar}| {f * 100.0:5.1f}%")
    return assert_ascii("\n".join(lines))


def render_hic_chromatogram(hic: HICDeconvolutionResult, height: int = 10, width: int = 58) -> str:
    """Render 7-bit ASCII HIC UV chromatogram plot."""
    idx = np.linspace(0, len(hic.time_min) - 1, width).astype(int)
    vals = hic.signal_mau[idx]
    t_sub = hic.time_min[idx]
    ymax = max(float(np.max(vals)), 1e-6)
    grid = [[" " for _ in range(width)] for _ in range(height)]
    for col, v in enumerate(vals):
        row = height - 1 - int(round((v / ymax) * (height - 1)))
        row = max(0, min(height - 1, row))
        grid[row][col] = "*"
        for fill_r in range(row + 1, height):
            if grid[fill_r][col] == " ":
                grid[fill_r][col] = ":"
    lines = [f"=== HIC Chromatogram (mean DAR rec={hic.recovered_mean_dar:.2f}, RMSE={hic.fit_rmse:.4f}) ==="]
    for r, row_chars in enumerate(grid):
        lbl = ymax * (1.0 - r / max(height - 1, 1))
        lines.append(f"{lbl:5.0f} |{''.join(row_chars)}|")
    lines.append("      +" + "-" * width + "+")
    lines.append(f"      {t_sub[0]:4.1f} min{' ' * (width - 18)}{t_sub[-1]:5.1f} min")
    return assert_ascii("\n".join(lines))


def render_tanimoto_heatmap(names: Sequence[str], sim: np.ndarray) -> str:
    """Render pairwise payload Tanimoto similarity matrix using ASCII shading."""
    palette = " .:-=+*#%@"
    short = [n[:6].ljust(6) for n in names]
    header = "        " + " ".join(s[:3].rjust(3) for s in short)
    lines = ["=== Payload Morgan ECFP4 Tanimoto Matrix ===", header]
    for i, nm in enumerate(short):
        cells = []
        for j in range(len(names)):
            val = max(0.0, min(1.0, float(sim[i, j])))
            ch = palette[min(len(palette) - 1, int(val * (len(palette) - 1)))]
            cells.append(f" {ch} ")
        lines.append(f"  {nm}" + " ".join(cells))
    lines.append("  Legend: ' '=0.0  ':'~0.2  '='~0.4  '*'~0.6  '#'~0.8  '@'=1.0")
    return assert_ascii("\n".join(lines))


def render_bystander_profile(res: BystanderResult, width: int = 44) -> str:
    """Render radial tumor spheroid kill profile for Ag+ and Ag- cells."""
    lines = [
        f"=== Tumor {res.geometry.title()} Radial Kill "
        f"(t={res.time_hr[-1]:.0f} h, r50={res.penetration_depth_r50_um:.1f} um) ===",
        f"  Ag+ Kill: {res.overall_ag_pos_kill * 100.0:5.1f}%  |  "
        f"Ag- Bystander: {res.overall_ag_neg_kill * 100.0:5.1f}%  |  "
        f"Thiele BSB: {res.binding_site_barrier_index:.2f}",
    ]
    step = max(1, len(res.r_centers_um) // 10)
    for i in range(0, len(res.r_centers_um), step):
        r_um = res.r_centers_um[i]
        kp = float(res.dead_ag_pos[-1, i])
        kn = float(res.dead_ag_neg[-1, i])
        p_pos = int(round(kp * width))
        n_pos = int(round(kn * width))
        bar = ["."] * width
        for c in range(p_pos):
            bar[c] = "+"
        for c in range(n_pos):
            bar[c] = "#" if bar[c] == "+" else "o"
        lines.append(f"  r={r_um:5.0f}um |{''.join(bar)}| +{kp * 100:4.0f}% -{kn * 100:4.0f}%")
    lines.append("  Legend: '+' Ag+ only, '#' Ag+ & Ag- killed, 'o' Ag- only, '.' alive")
    return assert_ascii("\n".join(lines))


def render_pbpk_curves(res: PBPKResult, height: int = 9, width: int = 58) -> str:
    """Render normalized multi-curve ASCII plot of mAb, Tumor Payload, and ANC."""
    idx = np.linspace(0, len(res.time_days) - 1, width).astype(int)
    mab_s = res.total_mab_plasma_nm[idx]
    anc_s = res.anc_g_l[idx]
    tum_s = res.tumor_volume_cm3[idx]
    mab_n = mab_s / max(float(np.max(mab_s)), 1e-9)
    anc_n = anc_s / max(float(np.max(anc_s)), 1e-9)
    tum_n = tum_s / max(float(np.max(tum_s)), 1e-9)

    grid = [[" " for _ in range(width)] for _ in range(height)]
    for col in range(width):
        for series, sym in ((mab_n, "M"), (anc_n, "A"), (tum_n, "T")):
            row = height - 1 - int(round(float(series[col]) * (height - 1)))
            row = max(0, min(height - 1, row))
            grid[row][col] = sym

    lines = [
        f"=== PBPK/PD Profile (T/P={res.tumor_to_plasma_pay_ratio:.2f}, "
        f"ANC nadir={res.anc_nadir_g_l:.2f} G/L, TGI={res.tumor_regression_pct:.1f}%) ==="
    ]
    for r, row_chars in enumerate(grid):
        pct = 100.0 * (1.0 - r / max(height - 1, 1))
        lines.append(f"{pct:4.0f}% |{''.join(row_chars)}|")
    lines.append("      +" + "-" * width + "+")
    lines.append(f"      d{res.time_days[0]:4.1f}{' ' * (width - 14)}d{res.time_days[-1]:5.1f}")
    lines.append("  Legend: M=Plasma mAb  A=Neutrophils(ANC)  T=Tumor Volume")
    return assert_ascii("\n".join(lines))


def render_oeb5_plc_diagram(tel: PlantTelemetry) -> str:
    """Render OEB-5 isolator pressure cascade and PLC interlock ladder schematic."""
    lines = [
        "=== OEB-5 Negative-Pressure Isolator Cascade (final / worst) ===",
        f"  [Gownroom] {tel.dp_gown_pa[-1]:6.1f} Pa --> [Airlock] {tel.dp_airlock_pa[-1]:6.1f} Pa --> "
        f"[Isolator] {tel.dp_isolator_pa[-1]:6.1f} Pa (max {np.max(tel.dp_isolator_pa):5.1f} Pa) --> "
        f"[Waste] {tel.dp_waste_pa[-1]:6.1f} Pa",
        "",
        "=== PLC Safety Interlock Ladder Schematic (Rung 1-2) ===",
        "  |---[ ESTOP_OK ]---[ DP_ISO <= -25 ]---[ QUENCH >= 2.5 ]---[ /ALARM_LATCH ]---( PUMP_CONJ_RUN )---|",
        "  |---[ START_CMD ]--[ /ALARM_LATCH ]-------------------------------------------( VALVE_DRUG_FEED )-|",
        "  |---[ WASTE_NEUT >= 95% ]----------[ /ALARM_LATCH ]---------------------------( VALVE_WASTE_DRAIN )|",
    ]
    return assert_ascii("\n".join(lines))


def render_spc_chart(model: PCASPCResult, test_t2: np.ndarray, test_q: np.ndarray, width: int = 56) -> str:
    """Render Hotelling T^2 multivariate SPC control chart across normal + fault samples."""
    all_t2 = np.concatenate([model.t2_values, test_t2])
    ucl = model.t2_ucl
    vmax = max(float(np.max(all_t2)), ucl * 1.25, 1e-6)
    lines = [f"=== PAT Multivariate Hotelling T^2 Chart (UCL={ucl:.2f}, fault Q_max={float(np.max(test_q)):.2f}) ==="]
    idx = np.linspace(0, len(all_t2) - 1, min(width, len(all_t2))).astype(int)
    ucl_pos = int(round((ucl / vmax) * 38))
    for i in idx:
        val = float(all_t2[i])
        pos = int(round((val / vmax) * 38))
        row = [" "] * 40
        if 0 <= ucl_pos < 40:
            row[ucl_pos] = "|"
        tag = "X" if val > ucl else "*"
        row[max(0, min(39, pos))] = tag
        grp = "FLT" if i >= len(model.t2_values) else "NRM"
        lines.append(f"  s{i:02d}({grp}) {''.join(row)} {val:6.2f}")
    lines.append("  Legend: '*' normal  'X' above UCL  '|' Hotelling T^2 UCL")
    return assert_ascii("\n".join(lines))


def render_sobol_bars(sens: SensitivityResult, width: int = 28) -> str:
    """Render Jansen-Sobol S1 and ST sensitivity bars side by side."""
    lines = [f"=== Saltelli-Jansen Sobol Global Sensitivity (ICH Q8 PoS={sens.ich_q8_pos * 100.0:.1f}%) ==="]
    for i, name in enumerate(sens.param_names):
        s1 = float(sens.sobol_s1[i])
        st = float(sens.sobol_st[i])
        b1 = int(round(s1 * width))
        bt = int(round(st * width))
        bar = ["."] * width
        for c in range(bt):
            bar[c] = "-"
        for c in range(b1):
            bar[c] = "#"
        lines.append(f"  {name:18s} |{''.join(bar)}| S1={s1:.3f} ST={st:.3f}")
    lines.append("  Legend: '#' first-order S1  '-' interaction (ST-S1)")
    return assert_ascii("\n".join(lines))


def render_pareto_summary(opt: NSGAIResult) -> str:
    """Render concise ASCII table for key Pareto frontier solutions."""
    lines = [
        f"=== NSGA-II QbD Pareto Frontier (n={len(opt.pareto_x)}, "
        f"feas={opt.feasible_fraction * 100:.0f}%, HV {opt.initial_hv:.4f} -> {opt.final_hv:.4f}) ===",
        "   Idx |  DAR | Kill+ | Byst- | NeutRisk |  HMW% | Params (TCEP/Drug/pH/logD/Clv)",
        "  -----+------+-------+-------+----------+-------+-------------------------------",
    ]
    indices: List[int] = list(range(min(6, len(opt.pareto_x))))
    if opt.best_balanced_idx not in indices:
        indices.append(opt.best_balanced_idx)
    for i in sorted(set(indices)):
        mark = "*" if i == opt.best_balanced_idx else " "
        f = opt.pareto_f[i]
        x = opt.pareto_x[i]
        lines.append(
            f"  {mark}{i:3d} | {opt.pareto_dar[i]:4.2f} | {(1 - f[0]) * 100:4.1f}% | {(1 - f[1]) * 100:4.1f}% |"
            f"   {f[2]:6.3f} | {f[3] * 100:4.2f}% | {x[0]:.2f}/{x[1]:.2f}/{x[2]:.2f}/{x[3]:.2f}/{x[4]:.2f}"
        )
    lines.append("  (* denotes balanced knee solution)")
    return assert_ascii("\n".join(lines))


def render_benchmark_table(suite: BenchmarkSuiteResult) -> str:
    """Render verification benchmark pass/fail table."""
    lines = [
        "=== Conjugata Quantitative Verification Suite ===",
        "   # | Benchmark                              | Status | Metric                    | Time",
        "  ---+----------------------------------------+--------+---------------------------+--------",
    ]
    for b in suite.results:
        st = "PASS" if b.passed else "FAIL"
        lines.append(f"  {b.index:2d} | {b.name:38s} |  {st}  | {b.metric_str:25s} | {b.elapsed_ms:5.1f}ms")
    lines.append(f"  Total: {suite.passed_count}/{len(suite.results)} PASSED ({suite.total_ms:.1f} ms)")
    return assert_ascii("\n".join(lines))
