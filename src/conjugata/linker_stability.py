"""Linker cleavage, retro-Michael deconjugation, and Arrhenius shelf-life kinetics.

Models the competing chemical pathways governing ADC efficacy and safety:
- Lysosomal enzymatic cleavage (cathepsin B/L Michaelis-Menten) coupled to
  self-immolative PABC 1,6-elimination.
- pH-dependent acid hydrolysis (hydrazones, CL2A carbonates) across plasma
  (pH 7.4), early endosome (pH 6.2), and lysosome (pH 4.8).
- Reductive disulfide cleavage (glutathione GSH gradient: 5 uM plasma vs
  5 mM intracellular cytosol).
- Maleimide thiosuccinimide **retro-Michael deconjugation** (forming HSA-Cys34
  adduct) competing directly against **succinimide ring-opening hydrolysis**
  (which permanently stabilizes the thioether bond).
- Arrhenius thermal stress HMW aggregation and ICH Q1E 90%-spec shelf-life (T90).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict

import numpy as np
from scipy.integrate import solve_ivp

from .constants import GAS_CONSTANT_KCAL_MOL_K, AntibodySpec, LinkerSpec, PayloadSpec
from .exceptions import ConservationError
from .mab_biophysics import aggregation_free_energy_shift


@dataclass(frozen=True)
class PlasmaStabilityResult:
    """Time-course fractions for conjugated, stabilized, shed, and cleaved drug."""

    time_hr: np.ndarray
    ring_closed_frac: np.ndarray
    ring_open_stable_frac: np.ndarray
    hsa_adduct_frac: np.ndarray
    free_payload_frac: np.ndarray
    intact_total_frac: np.ndarray
    t_half_deconj_hr: float
    ring_open_stabilization_gain: float
    mass_balance_err: float


@dataclass(frozen=True)
class LysosomeReleaseResult:
    """Intracellular release cascade converting internalized ADC to active payload."""

    time_hr: np.ndarray
    adc_frac: np.ndarray
    intermediate_frac: np.ndarray
    active_payload_frac: np.ndarray
    t50_release_hr: float
    t90_release_hr: float
    mass_balance_err: float


@dataclass(frozen=True)
class ShelfLifeResult:
    """Arrhenius thermal aggregation and ICH Q1E shelf-life prediction."""

    temperatures_c: np.ndarray
    k_agg_per_month: np.ndarray
    predicted_t90_months_5c: float
    predicted_t90_months_25c: float
    hmw_at_24m_5c_frac: float
    ea_kcal_mol: float
    ddg_agg_kcal_mol: float


def simulate_plasma_stability(
    linker: LinkerSpec,
    hours: float = 336.0,
    n_points: int = 85,
    plasma_gsh_mm: float = 0.005,
    ring_open_boost: float = 1.0,
) -> PlasmaStabilityResult:
    """Simulate competing plasma deconjugation, hydrolysis, and stabilization.

    States (normalized fractions summing to 1):
    ``[C_closed, C_open_stable, HSA_adduct, Free_payload]``.
    """
    k_retro = linker.k_retro_michael_hr if linker.has_maleimide else 0.0
    k_open = linker.k_ring_open_hr * max(0.0, ring_open_boost) if linker.has_maleimide else 0.0
    k_hyd = linker.plasma_hyd_hr + linker.gsh_cleave_per_mm_hr * plasma_gsh_mm
    # Ring-opened succinimide resists retro-Michael exchange (~25x slower)
    k_retro_open = 0.04 * k_retro

    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        c_closed, c_open, _hsa, _free = y
        r_open = k_open * c_closed
        r_retro_c = k_retro * c_closed
        r_retro_o = k_retro_open * c_open
        r_hyd_c = k_hyd * c_closed
        r_hyd_o = k_hyd * c_open
        return np.array(
            [
                -(r_open + r_retro_c + r_hyd_c),
                r_open - r_retro_o - r_hyd_o,
                r_retro_c + r_retro_o,
                r_hyd_c + r_hyd_o,
            ],
            dtype=float,
        )

    t_eval = np.linspace(0.0, hours, n_points)
    y0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    sol = solve_ivp(rhs, (0.0, hours), y0, method="Radau", t_eval=t_eval, rtol=1e-10, atol=1e-12)
    y = np.maximum(0.0, sol.y)
    mass_err = float(np.max(np.abs(np.sum(y, axis=0) - 1.0)))
    if mass_err > 1e-6:
        raise ConservationError(f"Plasma stability conservation drift: {mass_err:.2e}")

    intact = y[0] + y[1]
    # Compute apparent half-life of intact conjugate
    idx_half = np.where(intact <= 0.5)[0]
    if len(idx_half) > 0:
        t_half = float(sol.t[idx_half[0]])
    else:
        final_intact = max(1e-6, float(intact[-1]))
        t_half = float(-hours * math.log(2.0) / math.log(final_intact)) if final_intact < 0.9999 else 1e5

    # Compare intact retention at 168 h (7 d) against zero ring-opening baseline
    k_no_open = k_retro + k_hyd
    no_open_168 = math.exp(-k_no_open * min(168.0, hours))
    idx_168 = int(np.argmin(np.abs(sol.t - min(168.0, hours))))
    stab_gain = float(intact[idx_168] - no_open_168)

    return PlasmaStabilityResult(
        time_hr=sol.t,
        ring_closed_frac=y[0],
        ring_open_stable_frac=y[1],
        hsa_adduct_frac=y[2],
        free_payload_frac=y[3],
        intact_total_frac=intact,
        t_half_deconj_hr=t_half,
        ring_open_stabilization_gain=stab_gain,
        mass_balance_err=mass_err,
    )


def simulate_lysosomal_release(
    linker: LinkerSpec,
    initial_adc_um: float = 2.0,
    cytosolic_gsh_mm: float = 5.0,
    hours: float = 24.0,
    n_points: int = 97,
) -> LysosomeReleaseResult:
    """Simulate lysosomal linker cleavage and self-immolative payload release.

    States (normalized to ``initial_adc_um``):
    ``[ADC_intact, Linker_intermediate, Active_free_payload]``.
    """
    c0 = max(1e-6, initial_adc_um)

    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        adc_f, inter_f, _pay_f = [max(0.0, float(v)) for v in y]
        adc_um = adc_f * c0
        # Cathepsin B Michaelis-Menten rate expressed as fractional turnover
        r_enz = (linker.k_cat_hr * adc_um / (linker.km_um + adc_um)) / c0
        r_hyd = linker.lysosome_hyd_hr * adc_f
        r_gsh = linker.gsh_cleave_per_mm_hr * cytosolic_gsh_mm * adc_f
        r_cleave = r_enz + r_hyd + r_gsh
        if linker.self_immolative:
            r_elim = linker.pabc_elim_hr * inter_f
            return np.array([-r_cleave, r_cleave - r_elim, r_elim], dtype=float)
        return np.array([-r_cleave, 0.0, r_cleave], dtype=float)

    t_eval = np.linspace(0.0, hours, n_points)
    sol = solve_ivp(rhs, (0.0, hours), np.array([1.0, 0.0, 0.0]), method="Radau",
                    t_eval=t_eval, rtol=1e-9, atol=1e-12)
    y = np.maximum(0.0, sol.y)
    mass_err = float(np.max(np.abs(np.sum(y, axis=0) - 1.0)))

    def _crossing_time(arr: np.ndarray, target: float) -> float:
        hits = np.where(arr >= target)[0]
        if len(hits) == 0:
            return float("inf")
        i = int(hits[0])
        if i == 0:
            return 0.0
        frac = (target - arr[i - 1]) / max(arr[i] - arr[i - 1], 1e-12)
        return float(sol.t[i - 1] + frac * (sol.t[i] - sol.t[i - 1]))

    return LysosomeReleaseResult(
        time_hr=sol.t,
        adc_frac=y[0],
        intermediate_frac=y[1],
        active_payload_frac=y[2],
        t50_release_hr=_crossing_time(y[2], 0.50),
        t90_release_hr=_crossing_time(y[2], 0.90),
        mass_balance_err=mass_err,
    )


def predict_arrhenius_shelf_life(
    mab: AntibodySpec,
    linker: LinkerSpec,
    payload: PayloadSpec,
    dar: float = 4.0,
    formulation_ph: float = 5.8,
    mab_pi: float = 8.4,
    ionic_strength_mm: float = 40.0,
    hmw_limit_frac: float = 0.05,
    initial_hmw_frac: float = 0.008,
) -> ShelfLifeResult:
    """Predict DAR-dependent HMW aggregation rates and ICH Q1E T90 shelf-life.

    Uses an Eyring-Arrhenius barrier shift driven by colloidal
    :func:`aggregation_free_energy_shift` (kcal/mol) to map formulation
    hydrophobicity and pH stability onto multi-temperature monthly aggregation
    rates (5, 25, 30, 40 degC).
    """
    ddg = aggregation_free_energy_shift(
        dar=dar,
        linker=linker,
        payload=payload,
        formulation_ph=formulation_ph,
        mab_pi=mab_pi,
        ionic_strength_mm=ionic_strength_mm,
    )
    # Effective activation energy (kcal/mol): baseline IgG1 ~ 21.5 kcal/mol
    ea = max(14.5, min(26.0, 21.0 + 0.55 * ddg))
    if mab.isotype == "IgG4":
        ea -= 0.7

    temps_c = np.array([5.0, 25.0, 30.0, 40.0], dtype=float)
    temps_k = temps_c + 273.15
    t_ref_k = 298.15  # 25 degC anchor
    k_ref_month = 0.0042 * math.exp(-0.24 * ddg)  # fractional HMW / month at 25 degC
    k_rates = k_ref_month * np.exp((-ea / GAS_CONSTANT_KCAL_MOL_K) * (1.0 / temps_k - 1.0 / t_ref_k))

    allowance = max(1e-4, hmw_limit_frac - initial_hmw_frac)
    t90_5c = float(allowance / max(k_rates[0], 1e-9))
    t90_25c = float(allowance / max(k_rates[1], 1e-9))
    hmw_24m = float(min(1.0, initial_hmw_frac + k_rates[0] * 24.0))

    return ShelfLifeResult(
        temperatures_c=temps_c,
        k_agg_per_month=k_rates,
        predicted_t90_months_5c=t90_5c,
        predicted_t90_months_25c=t90_25c,
        hmw_at_24m_5c_frac=hmw_24m,
        ea_kcal_mol=float(ea),
        ddg_agg_kcal_mol=float(ddg),
    )


def compare_linker_stability(
    linkers: Dict[str, LinkerSpec],
    hours: float = 168.0,
) -> Dict[str, Dict[str, float]]:
    """Summarize 7-day plasma stability vs lysosomal T50 across linker designs."""
    report: Dict[str, Dict[str, float]] = {}
    for key, spec in linkers.items():
        plasma = simulate_plasma_stability(spec, hours=hours)
        lyso = simulate_lysosomal_release(spec, hours=24.0)
        report[key] = {
            "intact_7d_frac": float(plasma.intact_total_frac[-1]),
            "hsa_shed_7d_frac": float(plasma.hsa_adduct_frac[-1]),
            "free_7d_frac": float(plasma.free_payload_frac[-1]),
            "t_half_deconj_hr": float(plasma.t_half_deconj_hr),
            "ring_open_gain": float(plasma.ring_open_stabilization_gain),
            "lyso_t50_hr": float(lyso.t50_release_hr),
            "lyso_24h_release_frac": float(lyso.active_payload_frac[-1]),
        }
    return report
