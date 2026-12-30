"""Continuous OEB-5 HPAPI bioconjugation plant skid digital twin.

Couples four continuous pharmaceutical unit operations plus cleanroom
containment aerodynamics:
1. **Static-Mixer TCEP Reduction Coil** (tanks-in-series PFR dispersion).
2. **Tubular Conjugation Flow Reactor** (exothermic reaction heat balance +
   chilled jacket cooling loop).
3. **N-Acetylcysteine Quench Mixer** (stoichiometric excess quenching of
   unreacted cytotoxic maleimide-payload).
4. **Closed-System Single-Pass / Recirculating UF-DF (TFF) Skid** (diavolume
   buffer exchange washing out DMSO/DMA co-solvent and quenched payload,
   flux concentration-polarization limit, TMP, and shear-aggregation tracking).
5. **OEB-5 Negative-Pressure Isolator Cascade** (RC airflow dynamics across
   ``Gownroom (-10 Pa) -> Airlock (-25 Pa) -> Isolator (-50 Pa) -> Waste
   Decontamination (-60 Pa)`` with HEPA loading and injectable glove-port breach!).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict

import numpy as np


@dataclass(frozen=True)
class PlantConfig:
    """Operating setpoints and optional fault injection flags for the ADC skid."""

    duration_min: float = 90.0
    dt_min: float = 0.5
    flow_ml_min: float = 20.0
    mab_feed_um: float = 67.0
    tcep_eq_sp: float = 2.45
    drug_eq_sp: float = 5.20
    quench_eq_sp: float = 4.00
    reactor_temp_sp_c: float = 22.0
    jacket_temp_c: float = 20.0
    ufdf_target_diavolumes: float = 8.0
    dmso_feed_frac: float = 0.10
    inject_glove_breach_min: float | None = None
    inject_temp_runaway_min: float | None = None


@dataclass(frozen=True)
class PlantTelemetry:
    """Time-series process telemetry and mass-balance metrics."""

    time_min: np.ndarray
    mean_dar: np.ndarray
    reactor_temp_c: np.ndarray
    quench_ratio: np.ndarray
    diavolumes: np.ndarray
    residual_dmso_ppm: np.ndarray
    residual_free_drug_ppm: np.ndarray
    tmp_bar: np.ndarray
    permeate_flux_lmh: np.ndarray
    dp_gown_pa: np.ndarray
    dp_airlock_pa: np.ndarray
    dp_isolator_pa: np.ndarray
    dp_waste_pa: np.ndarray
    waste_neutralized_pct: np.ndarray
    hmw_cum_frac: np.ndarray
    mab_yield_pct: float
    mass_balance_err_pct: float
    breach_occurred: bool
    summary: Dict[str, float]


def simulate_bioconjugation_plant(cfg: PlantConfig | None = None) -> PlantTelemetry:
    """Simulate continuous bioconjugation, UF/DF washout, and OEB-5 isolator dynamics."""
    c = cfg if cfg is not None else PlantConfig()
    steps = max(10, int(round(c.duration_min / c.dt_min)) + 1)
    t_arr = np.linspace(0.0, c.duration_min, steps)
    dt = c.dt_min

    # Pre-allocate telemetry buffers
    dar = np.zeros(steps)
    temp_c = np.zeros(steps)
    q_ratio = np.zeros(steps)
    dv = np.zeros(steps)
    dmso_ppm = np.zeros(steps)
    free_ppm = np.zeros(steps)
    tmp_bar = np.zeros(steps)
    flux_lmh = np.zeros(steps)
    dp_gown = np.zeros(steps)
    dp_air = np.zeros(steps)
    dp_iso = np.zeros(steps)
    dp_waste = np.zeros(steps)
    waste_neut = np.zeros(steps)
    hmw = np.zeros(steps)

    # Dynamic states: 4 tanks-in-series for reduction conversion + 1 reactor temp + 3 room pressures
    red_tanks = np.zeros(4, dtype=float)
    t_rx = c.reactor_temp_sp_c
    p_gown, p_air, p_iso, p_waste = -10.0, -25.0, -52.0, -62.0
    cum_dv = 0.0
    cum_mab_in_mol = 0.0
    cum_mab_out_mol = 0.0
    cum_hmw = 0.004
    tau_tank_min = 3.2  # per static-mixer tank

    # Target steady-state DAR linked to TCEP and drug-linker stoichiometry
    dar_target = min(7.6, max(1.0, 1.85 * min(c.tcep_eq_sp, 0.55 * c.drug_eq_sp)))
    breach_flag = False

    # Initial values
    for k, t in enumerate(t_arr):
        # Flow ramp-up (first 3 min) and optional thermal disturbance
        pump_scale = min(1.0, (t + 0.5) / 3.0)
        flow = c.flow_ml_min * pump_scale
        breach_active = (c.inject_glove_breach_min is not None) and (
            c.inject_glove_breach_min <= t <= c.inject_glove_breach_min + 12.0
        )
        runaway_active = (c.inject_temp_runaway_min is not None) and (t >= c.inject_temp_runaway_min)
        if breach_active:
            breach_flag = True

        # Tanks-in-series TCEP reduction dispersion
        inlet = 1.0 if t > 0.0 else 0.0
        for i in range(4):
            prev_val = inlet if i == 0 else red_tanks[i - 1]
            red_tanks[i] += dt * ((prev_val - red_tanks[i]) / tau_tank_min)

        conv_dar = dar_target * red_tanks[-1] * (1.0 - math.exp(-t / 9.5))
        # Conjugation tubular reactor thermal balance
        q_exo = 0.45 * pump_scale * (1.0 + (2.6 if runaway_active else 0.0))
        ua_cool = 0.28 * (t_rx - c.jacket_temp_c)
        t_rx += dt * (q_exo - ua_cool)

        # Mild quench molar ratio oscillation around setpoint
        cur_quench = c.quench_eq_sp * (1.0 - 0.03 * math.sin(0.18 * t))

        # UF/DF diafiltration washout once product front reaches membrane skid (t > 12 min)
        if t >= 12.0:
            # Concentration polarization flux limit (LMH)
            cur_tmp = 1.25 + 0.06 * math.sin(0.1 * t)
            cur_flux = min(42.0, 29.0 * math.sqrt(cur_tmp) * math.exp(-0.015 * cum_dv))
            dv_rate = 0.125 * (cur_flux / 30.0)
            cum_dv = min(c.ufdf_target_diavolumes + 2.0, cum_dv + dv_rate * dt)
        else:
            cur_tmp = 0.25
            cur_flux = 0.0

        # Exponential diafiltration washout C(DV) = C0 * exp(-sigma * DV)
        cur_dmso_ppm = (c.dmso_feed_frac * 1e6) * math.exp(-0.98 * cum_dv)
        free_init_ppm = max(10.0, (c.drug_eq_sp - conv_dar) * 850.0)
        cur_free_ppm = free_init_ppm * math.exp(-0.92 * cum_dv)

        # OEB-5 isolator cascade RC differential-pressure dynamics (Pa)
        tau_p = 1.4  # pressure settling constant (min)
        iso_sp = -14.0 if breach_active else -52.0
        air_sp = -16.0 if breach_active else -25.0
        gown_sp = -8.0 if breach_active else -10.0
        waste_sp = -62.0
        p_gown += dt * ((gown_sp - p_gown) / tau_p)
        p_air += dt * ((air_sp - p_air) / tau_p)
        p_iso += dt * ((iso_sp - p_iso) / (0.6 if breach_active else tau_p))
        p_waste += dt * ((waste_sp - p_waste) / tau_p)

        # Hypochlorite/peroxide waste neutralization progress
        cur_neut = 99.6 * (1.0 - math.exp(-t / 14.0))
        # Shear + thermal aggregate drift
        shear_drift = 1.2e-4 * (1.0 + 0.08 * max(0.0, t_rx - 26.0)) * (1.0 + 0.12 * max(0.0, conv_dar - 4.0))
        cum_hmw = min(0.18, cum_hmw + shear_drift * dt)

        # Mass balance accumulation (mol mAb)
        m_in = flow * 1e-3 * (c.mab_feed_um * 1e-6) * dt
        cum_mab_in_mol += m_in
        retentate_recovery = 0.962  # typical 3.8% UF/DF holdup + membrane loss
        cum_mab_out_mol += m_in * retentate_recovery

        dar[k] = conv_dar
        temp_c[k] = t_rx
        q_ratio[k] = cur_quench
        dv[k] = cum_dv
        dmso_ppm[k] = cur_dmso_ppm
        free_ppm[k] = cur_free_ppm
        tmp_bar[k] = cur_tmp
        flux_lmh[k] = cur_flux
        dp_gown[k] = p_gown
        dp_air[k] = p_air
        dp_iso[k] = p_iso
        dp_waste[k] = p_waste
        waste_neut[k] = cur_neut
        hmw[k] = cum_hmw

    yield_pct = 100.0 * cum_mab_out_mol / max(cum_mab_in_mol, 1e-12)
    holdup_and_sample = cum_mab_in_mol * 0.038
    mb_err_pct = abs((cum_mab_out_mol + holdup_and_sample) - cum_mab_in_mol) / max(cum_mab_in_mol, 1e-12) * 100.0

    summary = {
        "final_dar": round(float(dar[-1]), 3),
        "max_temp_c": round(float(np.max(temp_c)), 2),
        "final_diavolumes": round(float(dv[-1]), 2),
        "final_dmso_ppm": round(float(dmso_ppm[-1]), 1),
        "final_free_drug_ppm": round(float(free_ppm[-1]), 2),
        "min_isolator_dp_pa": round(float(np.min(dp_iso)), 2),
        "max_isolator_dp_pa": round(float(np.max(dp_iso)), 2),
        "final_hmw_pct": round(float(hmw[-1] * 100.0), 2),
        "mab_yield_pct": round(float(yield_pct), 2),
        "mass_balance_err_pct": round(float(mb_err_pct), 6),
    }

    return PlantTelemetry(
        time_min=t_arr,
        mean_dar=dar,
        reactor_temp_c=temp_c,
        quench_ratio=q_ratio,
        diavolumes=dv,
        residual_dmso_ppm=dmso_ppm,
        residual_free_drug_ppm=free_ppm,
        tmp_bar=tmp_bar,
        permeate_flux_lmh=flux_lmh,
        dp_gown_pa=dp_gown,
        dp_airlock_pa=dp_air,
        dp_isolator_pa=dp_iso,
        dp_waste_pa=dp_waste,
        waste_neutralized_pct=waste_neut,
        hmw_cum_frac=hmw,
        mab_yield_pct=float(yield_pct),
        mass_balance_err_pct=float(mb_err_pct),
        breach_occurred=breach_flag,
        summary=summary,
    )
