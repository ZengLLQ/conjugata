"""DAR-resolved whole-body PBPK, FcRn salvage, TMDD, Friberg ANC, and TGI PD.

Tracks the discrete drug-to-antibody ratio ladder (``D0, D2, D4, D6, D8``)
simultaneously across:
- Central plasma (with pH-6.0 FcRn endosomal salvage & DAR-accelerated RES
  hepatic clearance ``exp(alpha_clear * DAR)``).
- Peripheral tissue distribution compartment.
- Tumor interstitium & intracellular lysosome (target-mediated drug
  disposition ``TMDD`` via antigen binding and internalization).
- HSA-Cys34 deconjugated adduct pool (from retro-Michael thiol exchange).
- Unconjugated free cytotoxic payload plasma/tumor pools.
- **Friberg 5-compartment myelosuppression PD** (stem -> 3 maturation transit
  compartments -> circulating absolute neutrophil count ``ANC`` with feedback).
- **Simeoni tumor growth inhibition (TGI)** transit damage model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from scipy.integrate import solve_ivp

from .constants import AntibodySpec, LinkerSpec, PayloadSpec, trapezoid_integral
from .exceptions import ConservationError


@dataclass(frozen=True)
class PBPKConfig:
    """Clinical dosing regimen and physiological parameters."""

    body_weight_kg: float = 70.0
    plasma_volume_l: float = 3.1
    peripheral_volume_l: float = 4.6
    tumor_volume_l: float = 0.008  # ~8 cm^3 solid lesion
    dose_mg_kg: float = 5.4
    cycles: int = 3
    cycle_interval_days: float = 21.0
    infusion_hours: float = 0.5
    baseline_anc_g_l: float = 4.5  # 4.5e9 / L normal neutrophils
    initial_tumor_cm3: float = 2.0
    days_post_last_dose: float = 28.0
    alpha_dar_clearance: float = 0.14  # DAR-driven RES clearance exponent
    tumor_ag_pos_fraction: float = 0.7


@dataclass(frozen=True)
class PBPKResult:
    """Multi-cycle pharmacokinetics, neutropenia safety, and tumor efficacy."""

    time_hr: np.ndarray
    time_days: np.ndarray
    dar_plasma_nm: np.ndarray  # (n_t, 5) for DAR 0,2,4,6,8
    total_mab_plasma_nm: np.ndarray
    conj_payload_plasma_nm: np.ndarray
    free_payload_plasma_nm: np.ndarray
    hsa_adduct_plasma_nm: np.ndarray
    tumor_payload_nm: np.ndarray
    mean_dar_plasma: np.ndarray
    anc_g_l: np.ndarray
    tumor_volume_cm3: np.ndarray
    # NCA PK summary
    cmax_mab_ug_ml: float
    cmax_free_pay_nm: float
    auc_mab_nm_hr: float
    auc_conj_pay_nm_hr: float
    auc_free_pay_nm_hr: float
    auc_tumor_pay_nm_hr: float
    tumor_to_plasma_pay_ratio: float
    apparent_t_half_days: float
    clearance_l_day: float
    anc_nadir_g_l: float
    grade3_neutropenia_hours: float  # ANC < 1.0 G/L
    grade4_neutropenia_hours: float  # ANC < 0.5 G/L
    tumor_regression_pct: float
    therapeutic_index_est: float
    dar_mass_balance_err: float


def _normalize_dar5(dar_values: np.ndarray, dar_fractions: np.ndarray) -> np.ndarray:
    """Project arbitrary DAR distribution onto standard 5-bin ladder ``[0,2,4,6,8]``."""
    bins = np.array([0.0, 2.0, 4.0, 6.0, 8.0])
    out = np.zeros(5, dtype=float)
    fracs = np.asarray(dar_fractions, dtype=float)
    fracs = fracs / max(float(np.sum(fracs)), 1e-12)
    for d, f in zip(dar_values, fracs):
        if d <= 0.0:
            out[0] += f
        elif d >= 8.0:
            out[4] += f
        else:
            lo = int(math.floor(d / 2.0))
            hi = min(4, lo + 1)
            w_hi = (d - bins[lo]) / 2.0
            out[lo] += f * (1.0 - w_hi)
            out[hi] += f * w_hi
    return out / max(float(np.sum(out)), 1e-12)


def simulate_pbpk_pd(
    mab: AntibodySpec,
    linker: LinkerSpec,
    payload: PayloadSpec,
    dar_values: np.ndarray | None = None,
    dar_fractions: np.ndarray | None = None,
    cfg: PBPKConfig | None = None,
) -> PBPKResult:
    """Simulate multi-cycle DAR-resolved PBPK, Friberg ANC, and Simeoni TGI."""
    c = cfg if cfg is not None else PBPKConfig()
    if dar_values is None or dar_fractions is None:
        dar5 = np.array([0.08, 0.22, 0.42, 0.20, 0.08], dtype=float)
    else:
        dar5 = _normalize_dar5(dar_values, dar_fractions)

    mean_dar0 = float(np.dot(np.array([0.0, 2.0, 4.0, 6.0, 8.0]), dar5))
    v_p = max(0.5, c.plasma_volume_l)
    v_per = max(1.0, c.peripheral_volume_l)
    v_tum = max(1e-4, c.tumor_volume_l)

    # Total dose per cycle in nmol
    mw_adc_g_mol = mab.mw_kda * 1000.0 + mean_dar0 * (linker.mw_da + payload.mw_da)
    dose_mg = c.dose_mg_kg * c.body_weight_kg
    dose_nmol = (dose_mg * 1e-3 / mw_adc_g_mol) * 1e9

    # Baseline IgG1 linear clearance modulated by FcRn salvage efficiency
    fcrn_factor = max(0.25, (1.0 - mab.fcrn_salvage) / (1.0 - 0.90))
    cl_base_l_hr = 0.011 * fcrn_factor  # ~0.26 L/day at FcRn=0.90
    q_dist_l_hr = 0.018  # plasma <-> peripheral
    q_tum_l_hr = 0.00055  # tumor vascular extravasation

    # Hydrophobicity accelerates DAR-dependent RES clearance
    hydro_amp = max(0.4, linker.hydrophobicity_delta + 0.22 * max(0.0, payload.experimental_logd74))
    dar_levels = np.array([0.0, 2.0, 4.0, 6.0, 8.0])
    cl_dar_l_hr = cl_base_l_hr * np.exp(c.alpha_dar_clearance * hydro_amp * dar_levels)

    # Deconjugation (retro-Michael -> HSA adduct, hydrolysis -> free payload)
    k_retro_eff = linker.k_retro_michael_hr * (1.0 - 0.45 * min(1.0, linker.k_ring_open_hr / 0.045))
    k_hyd_p = linker.plasma_hyd_hr
    cl_free_l_hr = 2.8 + 0.65 * max(0.0, payload.experimental_logd74)  # hepatic/renal clearance
    k_hsa_clear_hr = 0.0022  # ~13 d HSA-adduct half-life

    # TMDD + lysosomal payload release rates in tumor
    k_tmdd_max = 1.6e-3 * c.tumor_ag_pos_fraction  # nmol/hr saturation capacity
    km_tmdd_nm = max(0.5, mab.kd_nm * 4.0)
    k_rel_tum = max(0.02, linker.k_cat_hr * 0.45 + linker.lysosome_hyd_hr + linker.gsh_cleave_per_mm_hr * 4.5)
    if not linker.cleavable:
        k_rel_tum *= 0.25
    k_tum_efflux = 0.032 if (linker.cleavable and payload.bystander_capable) else 0.004

    # Friberg myelosuppression parameters (calibrated for realistic clinical nadir)
    mtt_hr = 108.0  # mean transit time (~4.5 days)
    k_tr = 4.0 / mtt_hr
    k_prol = k_tr
    gamma_fb = 0.17  # G-CSF rebound feedback exponent
    anc0 = c.baseline_anc_g_l
    # Potency sensitivity scaled by payload IC50
    e_drug_slope = 0.018 / max(0.25, math.sqrt(payload.ic50_nm))

    # Simeoni TGI parameters
    lambda_0 = 0.0022  # exponential tumor growth (h^-1, ~13 d doubling)
    lambda_1 = 0.085  # linear growth limit
    k_damage = 0.00055 / max(0.2, math.sqrt(payload.ic50_nm))
    k_trans_tum = 0.028

    # Build dosing infusion schedule
    cycle_hr = c.cycle_interval_days * 24.0
    inf_hr = max(0.1, c.infusion_hours)
    dose_times = [i * cycle_hr for i in range(max(1, c.cycles))]
    t_end = dose_times[-1] + c.days_post_last_dose * 24.0

    # State layout (22 states):
    # 0..4: Plasma DAR 0,2,4,6,8 (nmol)
    # 5..9: Peripheral DAR 0,2,4,6,8 (nmol)
    # 10: Tumor free ADC total (nmol)
    # 11: Tumor intracellular payload equiv (nmol)
    # 12: Tumor free payload (nmol)
    # 13: Plasma free payload (nmol)
    # 14: Plasma HSA-drug adduct (nmol)
    # 15..19: Friberg [Prol, T1, T2, T3, Circ] (G/L)
    # 20..22: Simeoni [Prolif_tumor, Dam1, Dam2] (cm^3)
    y = np.zeros(23, dtype=float)
    y[15:20] = anc0
    y[20] = c.initial_tumor_cm3
    # Track total infused drug nmol and total cleared/excreted drug nmol for conservation
    cleared_drug_nmol = 0.0

    all_t: List[np.ndarray] = []
    all_y: List[np.ndarray] = []

    # Build piecewise breakpoints at infusion start/stop so stiff solver sees exact doses
    breakpoints = sorted({0.0, t_end} | {t0 for t0 in dose_times} | {min(t_end, t0 + inf_hr) for t0 in dose_times})

    def make_rhs(inf_rate_nmol_hr: float):
        def rhs(_t: float, state: np.ndarray) -> np.ndarray:
            s = np.maximum(0.0, state)
            dy = np.zeros(23, dtype=float)
            p_dar = s[0:5]
            per_dar = s[5:10]
            tum_adc = s[10]
            tum_int = s[11]
            tum_pay = s[12]
            pla_pay = s[13]
            hsa_add = s[14]

            tot_p_adc = float(np.sum(p_dar))
            c_p_dar = p_dar / v_p
            c_per_dar = per_dar / v_per
            c_tum_adc = tum_adc / v_tum
            c_tum_pay = tum_pay / v_tum
            c_pla_pay = pla_pay / v_p

            # Distribute tumor ADC flux proportionally across DAR ladder
            mean_d_now = float(np.dot(dar_levels, p_dar)) / max(tot_p_adc, 1e-12)
            tmdd_rate = k_tmdd_max * c_tum_adc / (km_tmdd_nm + c_tum_adc)

            for k in range(5):
                d_val = dar_levels[k]
                # Infusion + systemic clearance + distribution + tumor uptake
                dy[k] += inf_rate_nmol_hr * dar5[k]
                dy[k] -= cl_dar_l_hr[k] * c_p_dar[k]
                dist_flux = q_dist_l_hr * (c_p_dar[k] - c_per_dar[k])
                tum_flux = q_tum_l_hr * (c_p_dar[k] - c_tum_adc * (p_dar[k] / max(tot_p_adc, 1e-12)))
                dy[k] -= dist_flux + tum_flux
                dy[5 + k] += dist_flux
                dy[10] += tum_flux

                # Sequential deconjugation shedding 2 payloads at a time (Dk -> D_{k-2})
                if k > 0:
                    r_retro = k_retro_eff * (d_val / 2.0) * p_dar[k]
                    r_hyd = k_hyd_p * (d_val / 2.0) * p_dar[k]
                    r_tot = r_retro + r_hyd
                    dy[k] -= r_tot
                    dy[k - 1] += r_tot
                    dy[14] += 2.0 * r_retro
                    dy[13] += 2.0 * r_hyd

            # Tumor ADC internalization -> intracellular payload -> free bystander payload
            dy[10] -= tmdd_rate
            dy[11] += mean_d_now * tmdd_rate - k_rel_tum * tum_int
            release_p = k_rel_tum * tum_int
            tum_leak = k_tum_efflux * tum_pay
            dy[12] += release_p - tum_leak - 0.012 * tum_pay
            dy[13] += tum_leak - cl_free_l_hr * c_pla_pay
            dy[14] -= k_hsa_clear_hr * hsa_add

            # Friberg myelosuppression PD driven by free + fractional shed payload exposure
            prol, t1, t2, t3, circ = s[15:20]
            eff_marrow_nm = c_pla_pay + 0.025 * (hsa_add / v_p)
            e_drug = min(0.95, e_drug_slope * eff_marrow_nm)
            fb = (anc0 / max(circ, 0.05)) ** gamma_fb
            dy[15] = k_prol * prol * (1.0 - e_drug) * fb - k_tr * prol
            dy[16] = k_tr * (prol - t1)
            dy[17] = k_tr * (t1 - t2)
            dy[18] = k_tr * (t2 - t3)
            dy[19] = k_tr * (t3 - circ)

            # Simeoni tumor growth inhibition driven by active tumor payload
            wt, d1, d2 = s[20:23]
            tot_w = max(1e-6, wt + d1 + d2)
            growth = (lambda_0 * wt) / ((1.0 + (lambda_0 * tot_w / lambda_1) ** 20.0) ** 0.05)
            kill_flux = k_damage * c_tum_pay * wt
            dy[20] = growth - kill_flux
            dy[21] = kill_flux - k_trans_tum * d1
            dy[22] = k_trans_tum * (d1 - d2)
            return dy

        return rhs

    for idx in range(len(breakpoints) - 1):
        t0, t1 = breakpoints[idx], breakpoints[idx + 1]
        if t1 <= t0 + 1e-12:
            continue
        in_infusion = any((dt <= t0 + 1e-9) and (t0 < dt + inf_hr - 1e-9) for dt in dose_times)
        inf_rate = (dose_nmol / inf_hr) if in_infusion else 0.0
        n_pts = 8 if in_infusion else max(20, int((t1 - t0) / 12.0))
        t_eval = np.linspace(t0, t1, n_pts)
        sol = solve_ivp(make_rhs(inf_rate), (t0, t1), y, method="Radau",
                        t_eval=t_eval, rtol=1e-6, atol=1e-9)
        if not sol.success:
            raise ConservationError(f"PBPK solver failed on [{t0}, {t1}]: {sol.message}")
        if idx == 0:
            all_t.append(sol.t)
            all_y.append(sol.y)
        else:
            all_t.append(sol.t[1:])
            all_y.append(sol.y[:, 1:])
        y = np.maximum(0.0, sol.y[:, -1])

    t_hr = np.concatenate(all_t)
    y_mat = np.maximum(0.0, np.concatenate(all_y, axis=1))

    dar_plasma_nm = y_mat[0:5, :].T / v_p
    total_mab_nm = np.sum(dar_plasma_nm, axis=1)
    conj_pay_nm = dar_plasma_nm @ dar_levels
    free_pay_nm = y_mat[13, :] / v_p
    hsa_nm = y_mat[14, :] / v_p
    tum_pay_nm = y_mat[12, :] / v_tum
    mean_dar_t = np.where(total_mab_nm > 1e-6, conj_pay_nm / np.maximum(total_mab_nm, 1e-9), 0.0)
    anc = y_mat[19, :]
    tum_vol = y_mat[20, :] + y_mat[21, :] + y_mat[22, :]

    # Verify global mAb/drug conservation bounds via systemic clearance integral
    tot_infused_drug = c.cycles * dose_nmol * mean_dar0
    sys_clear_rate = ((y_mat[0:5, :].T * (cl_dar_l_hr / v_p)) @ dar_levels) + (
        cl_free_l_hr * free_pay_nm
    ) + (k_hsa_clear_hr * y_mat[14, :]) + (0.012 * y_mat[12, :])
    cleared_drug_nmol = trapezoid_integral(sys_clear_rate, t_hr)
    retained_drug_nmol = float(
        np.dot(dar_levels, y_mat[0:5, -1] + y_mat[5:10, -1])
        + mean_dar0 * y_mat[10, -1]
        + y_mat[11, -1] + y_mat[12, -1] + y_mat[13, -1] + y_mat[14, -1]
    )
    dar_mb_err = abs((cleared_drug_nmol + retained_drug_nmol) - tot_infused_drug) / max(tot_infused_drug, 1e-9)

    # NCA summary metrics
    cmax_mab_ug_ml = float(np.max(total_mab_nm) * (mab.mw_kda * 1000.0) * 1e-6)
    cmax_free_pay = float(np.max(free_pay_nm))
    auc_mab = trapezoid_integral(total_mab_nm, t_hr)
    auc_conj = trapezoid_integral(conj_pay_nm, t_hr)
    auc_free = trapezoid_integral(free_pay_nm, t_hr)
    auc_tum = trapezoid_integral(tum_pay_nm, t_hr)
    t_to_p = float(auc_tum / max(auc_free, 1e-9))

    # Terminal half-life from last cycle tail
    tail_start = dose_times[-1] + 48.0
    tail_mask = (t_hr >= tail_start) & (total_mab_nm > 1e-3)
    if np.count_nonzero(tail_mask) >= 5:
        slope, _ = np.polyfit(t_hr[tail_mask], np.log(total_mab_nm[tail_mask]), 1)
        t_half_days = float((-math.log(2.0) / min(slope, -1e-6)) / 24.0)
    else:
        t_half_days = float("nan")

    cl_l_day = float((c.cycles * dose_nmol) / max(auc_mab, 1e-9) * 24.0)
    dt_steps = np.diff(t_hr)
    anc_mid = 0.5 * (anc[:-1] + anc[1:])
    g3_hrs = float(np.sum(dt_steps[anc_mid < 1.0]))
    g4_hrs = float(np.sum(dt_steps[anc_mid < 0.5]))
    reg_pct = float((1.0 - tum_vol[-1] / max(c.initial_tumor_cm3, 1e-9)) * 100.0)
    ti_est = float(max(0.1, (t_to_p / 4.0) * (max(0.5, float(np.min(anc))) / 1.0)))

    return PBPKResult(
        time_hr=t_hr,
        time_days=t_hr / 24.0,
        dar_plasma_nm=dar_plasma_nm,
        total_mab_plasma_nm=total_mab_nm,
        conj_payload_plasma_nm=conj_pay_nm,
        free_payload_plasma_nm=free_pay_nm,
        hsa_adduct_plasma_nm=hsa_nm,
        tumor_payload_nm=tum_pay_nm,
        mean_dar_plasma=mean_dar_t,
        anc_g_l=anc,
        tumor_volume_cm3=tum_vol,
        cmax_mab_ug_ml=cmax_mab_ug_ml,
        cmax_free_pay_nm=cmax_free_pay,
        auc_mab_nm_hr=auc_mab,
        auc_conj_pay_nm_hr=auc_conj,
        auc_free_pay_nm_hr=auc_free,
        auc_tumor_pay_nm_hr=auc_tum,
        tumor_to_plasma_pay_ratio=t_to_p,
        apparent_t_half_days=t_half_days,
        clearance_l_day=cl_l_day,
        anc_nadir_g_l=float(np.min(anc)),
        grade3_neutropenia_hours=g3_hrs,
        grade4_neutropenia_hours=g4_hrs,
        tumor_regression_pct=reg_pct,
        therapeutic_index_est=ti_est,
        dar_mass_balance_err=float(dar_mb_err),
    )


def compare_dosing_schedules(
    mab: AntibodySpec,
    linker: LinkerSpec,
    payload: PayloadSpec,
    schedules: List[Tuple[str, float, int, float]] | None = None,
) -> Dict[str, Dict[str, float]]:
    """Compare clinical dosing regimens ``(label, dose_mg_kg, cycles, interval_d)``."""
    scheds = schedules or [
        ("Q3W_5.4", 5.4, 3, 21.0),
        ("Q2W_3.6", 3.6, 4, 14.0),
        ("QW_1.8", 1.8, 8, 7.0),
    ]
    out: Dict[str, Dict[str, float]] = {}
    for label, dose, cyc, interval in scheds:
        res = simulate_pbpk_pd(
            mab,
            linker,
            payload,
            cfg=PBPKConfig(dose_mg_kg=dose, cycles=cyc, cycle_interval_days=interval),
        )
        out[label] = {
            "tumor_regression_pct": round(res.tumor_regression_pct, 1),
            "anc_nadir_g_l": round(res.anc_nadir_g_l, 2),
            "grade3_hr": round(res.grade3_neutropenia_hours, 1),
            "t_to_p_ratio": round(res.tumor_to_plasma_pay_ratio, 2),
            "therapeutic_index": round(res.therapeutic_index_est, 2),
        }
    return out
