"""Mechanistic bioconjugation kinetics for cysteine, lysine, and site-specific ADCs.

Models three clinically deployed ADC conjugation chemistries:

1. **Interchain Cysteine (IgG1, 4 disulfides: 2 Fab-Fab + 2 Hinge)**:
   Tracks the exact 15 discrete macromolecular microstates ``(n_fab, n_hinge)``
   where ``n_fab in {0,1,2}`` and ``n_hinge in {0,1,2}`` are reduced disulfide
   pairs, subdivided by conjugated pair count ``c in {0..4}`` (each reduced
   disulfide exposes 2 thiols yielding DAR ``2 * c``). Captures the well-known
   higher solvent accessibility of Fab-Fab disulfides relative to hinge bonds,
   competing TCEP stoichiometric consumption, disulfide re-oxidation, and
   fast maleimide alkylation.
2. **Random Surface Lysine**:
   Tracks chain-coupled species ``DAR = 0..12`` with electrostatic/steric
   negative cooperativity attenuating sequential acylation rate constants.
3. **Engineered Site-Specific Cysteine (Thiomab / 2-site)**:
   Tracks capped disulfide, de-capped free thiol, mono-conjugated (D1), and
   bis-conjugated (D2) states with high homogeneity.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from scipy.integrate import solve_ivp

from .constants import AntibodySpec, LinkerSpec, PayloadSpec
from .exceptions import ConservationError


@dataclass(frozen=True)
class ConjugationParams:
    """Operating conditions for a bioconjugation reaction."""

    mab_conc_um: float = 67.0  # ~10 mg/mL IgG1
    tcep_eq: float = 2.45  # molar eq TCEP : mAb (cysteine chemistry)
    drug_linker_eq: float = 5.2  # molar eq payload-linker : mAb
    ph: float = 7.4
    temp_c: float = 22.0
    dmso_frac: float = 0.08
    reduction_time_min: float = 90.0
    conjugation_time_min: float = 60.0
    quench_eq: float = 4.0  # N-acetylcysteine quench eq


@dataclass(frozen=True)
class ConjugationResult:
    """Output distribution, isoforms, and conservation metrics."""

    chemistry: str
    dar_values: np.ndarray
    dar_fractions: np.ndarray
    mean_dar: float
    dar_variance: float
    pdi: float  # polydispersity index (1 + var / mean^2)
    unconjugated_frac: float
    high_dar_frac: float  # DAR >= 6
    isoform_fractions: Dict[str, float]
    drug_conversion_frac: float
    residual_drug_linker_eq: float
    residual_tcep_eq: float
    hmw_estimate_frac: float
    mab_mass_balance_err: float
    drug_mass_balance_err: float
    time_min: np.ndarray
    mean_dar_trajectory: np.ndarray


def _arrhenius_factor(temp_c: float, ea_kcal_mol: float = 13.5, ref_c: float = 22.0) -> float:
    """Compute dimensionless Arrhenius temperature scaling relative to 22 degC."""
    r_kcal = 1.987204258e-3
    t_k = temp_c + 273.15
    t_ref = ref_c + 273.15
    return float(math.exp((-ea_kcal_mol / r_kcal) * (1.0 / t_k - 1.0 / t_ref)))


def _cysteine_states() -> List[Tuple[int, int, int, int]]:
    """Enumerate valid IgG1 microstates ``(r_fab, r_hinge, c_fab, c_hinge)``.

    - ``r_fab``: reduced-unconjugated Fab-Fab pairs (0..2)
    - ``r_hinge``: reduced-unconjugated hinge pairs (0..2)
    - ``c_fab``: conjugated Fab-Fab pairs (0..2), ``r_fab + c_fab <= 2``
    - ``c_hinge``: conjugated hinge pairs (0..2), ``r_hinge + c_hinge <= 2``

    Each conjugated pair carries 2 drug-linker molecules (DAR = 2*(c_fab+c_hinge)).
    """
    states: List[Tuple[int, int, int, int]] = []
    for c_fab in range(3):
        for r_fab in range(3 - c_fab):
            for c_h in range(3):
                for r_h in range(3 - c_h):
                    states.append((r_fab, r_h, c_fab, c_h))
    return states


def simulate_cysteine_conjugation(
    mab: AntibodySpec,
    linker: LinkerSpec,
    payload: PayloadSpec,
    params: ConjugationParams,
) -> ConjugationResult:
    """Simulate IgG1 4-disulfide reduction and alkylation with positional isoforms."""
    states = _cysteine_states()
    n_states = len(states)
    state_to_idx = {s: i for i, s in enumerate(states)}

    temp_scale = _arrhenius_factor(params.temp_c, ea_kcal_mol=13.0)
    # TCEP reduction peaks near pH 7.0-7.5; maleimide Michael addition accelerates with thiolate
    ph_red_scale = 1.0 / (1.0 + 10.0 ** (6.2 - params.ph)) * (1.0 + 10.0 ** (6.2 - 7.4))
    ph_red_scale = max(0.2, min(1.8, ph_red_scale))
    ph_conj_scale = 10.0 ** (0.42 * (params.ph - 7.4))
    ph_conj_scale = max(0.15, min(4.0, ph_conj_scale))
    dmso_scale = 1.0 + 1.4 * max(0.0, params.dmso_frac - 0.05)

    # Second-order rates (uM^-1 min^-1)
    k_red_fab = 4.2e-4 * temp_scale * ph_red_scale
    k_red_hinge = 1.7e-4 * temp_scale * ph_red_scale  # hinge less solvent-accessible
    k_reox = 1.2e-4 * temp_scale  # background dissolved O2 re-oxidation (min^-1)
    k_conj_fab = 1.4e-3 * temp_scale * ph_conj_scale * dmso_scale
    k_conj_hinge = 9.5e-4 * temp_scale * ph_conj_scale * dmso_scale
    k_hydro = 1.5e-4 * temp_scale * (10.0 ** (0.3 * (params.ph - 7.4)))  # maleimide hydrolysis

    m0 = max(1e-6, params.mab_conc_um)
    t_red_end = max(0.0, params.reduction_time_min)
    t_total = t_red_end + max(1.0, params.conjugation_time_min)

    y0 = np.zeros(n_states + 2, dtype=float)
    y0[state_to_idx[(0, 0, 0, 0)]] = m0
    y0[n_states] = max(0.0, params.tcep_eq * m0)  # free TCEP (uM)
    y0[n_states + 1] = 0.0  # free drug-linker (uM), added at t_red_end

    # Stage 1: Reduction
    def rhs_red(_t: float, y: np.ndarray) -> np.ndarray:
        dy = np.zeros_like(y)
        tcep = max(0.0, float(y[n_states]))
        for idx, (rf, rh, cf, ch) in enumerate(states):
            conc = max(0.0, float(y[idx]))
            if conc == 0.0:
                continue
            intact_fab = 2 - rf - cf
            intact_h = 2 - rh - ch
            if intact_fab > 0 and tcep > 0.0:
                rate = k_red_fab * intact_fab * conc * tcep
                nxt = state_to_idx[(rf + 1, rh, cf, ch)]
                dy[idx] -= rate
                dy[nxt] += rate
                dy[n_states] -= rate
            if intact_h > 0 and tcep > 0.0:
                rate = k_red_hinge * intact_h * conc * tcep
                nxt = state_to_idx[(rf, rh + 1, cf, ch)]
                dy[idx] -= rate
                dy[nxt] += rate
                dy[n_states] -= rate
            if rf > 0:
                rate = k_reox * rf * conc
                nxt = state_to_idx[(rf - 1, rh, cf, ch)]
                dy[idx] -= rate
                dy[nxt] += rate
            if rh > 0:
                rate = k_reox * rh * conc
                nxt = state_to_idx[(rf, rh - 1, cf, ch)]
                dy[idx] -= rate
                dy[nxt] += rate
        return dy

    if t_red_end > 0.0:
        t_eval_1 = np.linspace(0.0, t_red_end, 40)
        sol1 = solve_ivp(rhs_red, (0.0, t_red_end), y0, method="Radau", t_eval=t_eval_1,
                         rtol=1e-9, atol=1e-12)
        y_mid = np.maximum(0.0, sol1.y[:, -1].copy())
        t1_hist = sol1.t
        y1_hist = sol1.y
    else:
        y_mid = y0.copy()
        t1_hist = np.array([0.0])
        y1_hist = y0[:, None]

    # Add drug-linker bolus at start of conjugation stage
    drug_added_um = max(0.0, params.drug_linker_eq * m0)
    y_mid[n_states + 1] = drug_added_um

    # Stage 2: Conjugation + competing residual reduction + maleimide hydrolysis
    def rhs_conj(_t: float, y: np.ndarray) -> np.ndarray:
        dy = np.zeros_like(y)
        tcep = max(0.0, float(y[n_states]))
        drug = max(0.0, float(y[n_states + 1]))
        for idx, (rf, rh, cf, ch) in enumerate(states):
            conc = max(0.0, float(y[idx]))
            if conc == 0.0:
                continue
            intact_fab = 2 - rf - cf
            intact_h = 2 - rh - ch
            if intact_fab > 0 and tcep > 0.0:
                rate = 0.2 * k_red_fab * intact_fab * conc * tcep
                nxt = state_to_idx[(rf + 1, rh, cf, ch)]
                dy[idx] -= rate
                dy[nxt] += rate
                dy[n_states] -= rate
            if intact_h > 0 and tcep > 0.0:
                rate = 0.2 * k_red_hinge * intact_h * conc * tcep
                nxt = state_to_idx[(rf, rh + 1, cf, ch)]
                dy[idx] -= rate
                dy[nxt] += rate
                dy[n_states] -= rate
            # Two thiols per reduced disulfide pair react rapidly (consumes 2 drug-linker eq)
            if rf > 0 and drug > 0.0:
                rate = k_conj_fab * rf * conc * drug
                nxt = state_to_idx[(rf - 1, rh, cf + 1, ch)]
                dy[idx] -= rate
                dy[nxt] += rate
                dy[n_states + 1] -= 2.0 * rate
            if rh > 0 and drug > 0.0:
                rate = k_conj_hinge * rh * conc * drug
                nxt = state_to_idx[(rf, rh - 1, cf, ch + 1)]
                dy[idx] -= rate
                dy[nxt] += rate
                dy[n_states + 1] -= 2.0 * rate
        # Background maleimide hydrolysis (tracked out of free drug-linker pool)
        dy[n_states + 1] -= k_hydro * drug
        return dy

    t_eval_2 = np.linspace(t_red_end, t_total, 50)
    sol2 = solve_ivp(rhs_conj, (t_red_end, t_total), y_mid, method="Radau", t_eval=t_eval_2,
                     rtol=1e-9, atol=1e-12)
    y_end = np.maximum(0.0, sol2.y[:, -1])

    # Aggregate DAR 0, 2, 4, 6, 8 and positional isoforms
    dar_values = np.array([0.0, 2.0, 4.0, 6.0, 8.0])
    dar_concs = np.zeros(5, dtype=float)
    isoforms: Dict[str, float] = {
        "D0": 0.0, "D2_fab": 0.0, "D2_hinge": 0.0,
        "D4_2fab": 0.0, "D4_1fab_1hinge": 0.0, "D4_2hinge": 0.0,
        "D6_2fab_1hinge": 0.0, "D6_1fab_2hinge": 0.0, "D8": 0.0,
    }
    for idx, (_rf, _rh, cf, ch) in enumerate(states):
        c = float(y_end[idx])
        dar_bin = cf + ch
        dar_concs[dar_bin] += c
        if dar_bin == 0:
            isoforms["D0"] += c / m0
        elif dar_bin == 1:
            isoforms["D2_fab" if cf == 1 else "D2_hinge"] += c / m0
        elif dar_bin == 2:
            if cf == 2:
                isoforms["D4_2fab"] += c / m0
            elif cf == 1:
                isoforms["D4_1fab_1hinge"] += c / m0
            else:
                isoforms["D4_2hinge"] += c / m0
        elif dar_bin == 3:
            isoforms["D6_2fab_1hinge" if cf == 2 else "D6_1fab_2hinge"] += c / m0
        else:
            isoforms["D8"] += c / m0

    mab_total_end = float(np.sum(dar_concs))
    mab_err = abs(mab_total_end - m0) / m0
    if mab_err > 1e-5:
        raise ConservationError(f"Cysteine conjugation mAb mass balance drift: {mab_err:.2e}")

    dar_fracs = dar_concs / max(mab_total_end, 1e-12)
    mean_dar = float(np.dot(dar_values, dar_fracs))
    dar_var = float(np.dot((dar_values - mean_dar) ** 2, dar_fracs))
    pdi = float(1.0 + dar_var / max(mean_dar ** 2, 1e-12))
    conjugated_drug_um = mean_dar * m0
    # Hydrolyzed drug-linker check (without hydrolysis, drug_err is exact)
    hydrolyzed_est = float(
        np.sum(0.5 * (sol2.y[n_states + 1, :-1] + sol2.y[n_states + 1, 1:]) * np.diff(sol2.t)) * k_hydro
    )
    drug_end = conjugated_drug_um + float(y_end[n_states + 1]) + hydrolyzed_est
    drug_err = abs(drug_end - drug_added_um) / max(drug_added_um, 1e-9)
    conv = conjugated_drug_um / max(drug_added_um, 1e-9)

    # Trajectory of mean DAR over time
    all_t = np.concatenate([t1_hist, sol2.t[1:]])
    all_y = np.concatenate([y1_hist, sol2.y[:, 1:]], axis=1)
    dar_weights = np.array([2.0 * (cf + ch) for (_rf, _rh, cf, ch) in states], dtype=float)
    mean_traj = (dar_weights @ all_y[:n_states, :]) / m0

    # Hydrophobic high-DAR & organic co-solvent aggregation heuristic
    hydro_drive = max(0.0, linker.hydrophobicity_delta + 0.35 * payload.experimental_logd74)
    hmw = 0.004 + 0.0025 * (float(np.sum(dar_fracs[3:])) * 10.0) * hydro_drive
    hmw += 0.0015 * max(0.0, params.dmso_frac - 0.10) * 10.0
    if mab.isotype == "IgG4":
        hmw *= 1.25
    hmw = float(min(0.25, max(0.002, hmw)))

    return ConjugationResult(
        chemistry="cysteine",
        dar_values=dar_values,
        dar_fractions=dar_fracs,
        mean_dar=mean_dar,
        dar_variance=dar_var,
        pdi=pdi,
        unconjugated_frac=float(dar_fracs[0]),
        high_dar_frac=float(np.sum(dar_fracs[3:])),
        isoform_fractions=isoforms,
        drug_conversion_frac=float(min(1.0, max(0.0, conv))),
        residual_drug_linker_eq=float(y_end[n_states + 1] / m0),
        residual_tcep_eq=float(y_end[n_states] / m0),
        hmw_estimate_frac=hmw,
        mab_mass_balance_err=float(mab_err),
        drug_mass_balance_err=float(drug_err),
        time_min=all_t,
        mean_dar_trajectory=mean_traj,
    )


def simulate_lysine_conjugation(
    mab: AntibodySpec,
    linker: LinkerSpec,
    payload: PayloadSpec,
    params: ConjugationParams,
    max_dar: int = 12,
) -> ConjugationResult:
    """Simulate random lysine acylation with steric negative cooperativity."""
    n_sites = max(max_dar, mab.surface_lysines)
    m0 = max(1e-6, params.mab_conc_um)
    drug_added_um = max(0.0, params.drug_linker_eq * m0)
    temp_scale = _arrhenius_factor(params.temp_c, ea_kcal_mol=12.0)
    ph_scale = max(0.2, min(3.5, 10.0 ** (0.45 * (params.ph - 7.5))))
    k_site = 1.15e-4 * temp_scale * ph_scale
    k_hydro = 1.2e-3 * temp_scale * (10.0 ** (0.5 * (params.ph - 7.5)))
    coop = 0.08  # steric hindrance attenuation per already-loaded payload

    y0 = np.zeros(max_dar + 2, dtype=float)
    y0[0] = m0
    y0[max_dar + 1] = drug_added_um

    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        dy = np.zeros_like(y)
        drug = max(0.0, float(y[max_dar + 1]))
        for d in range(max_dar):
            conc = max(0.0, float(y[d]))
            avail = max(0.0, n_sites - d)
            k_eff = k_site * avail * math.exp(-coop * d)
            rate = k_eff * conc * drug
            dy[d] -= rate
            dy[d + 1] += rate
            dy[max_dar + 1] -= rate
        dy[max_dar + 1] -= k_hydro * drug
        return dy

    t_end = max(5.0, params.conjugation_time_min)
    t_eval = np.linspace(0.0, t_end, 60)
    sol = solve_ivp(rhs, (0.0, t_end), y0, method="Radau", t_eval=t_eval, rtol=1e-9, atol=1e-12)
    y_end = np.maximum(0.0, sol.y[:, -1])
    dar_values = np.arange(0, max_dar + 1, dtype=float)
    dar_concs = y_end[:max_dar + 1]
    mab_total = float(np.sum(dar_concs))
    mab_err = abs(mab_total - m0) / m0
    dar_fracs = dar_concs / max(mab_total, 1e-12)
    mean_dar = float(np.dot(dar_values, dar_fracs))
    dar_var = float(np.dot((dar_values - mean_dar) ** 2, dar_fracs))
    pdi = float(1.0 + dar_var / max(mean_dar ** 2, 1e-12))

    hydrolyzed_est = float(
        np.sum(0.5 * (sol.y[max_dar + 1, :-1] + sol.y[max_dar + 1, 1:]) * np.diff(sol.t)) * k_hydro
    )
    drug_err = abs(mean_dar * m0 + y_end[max_dar + 1] + hydrolyzed_est - drug_added_um) / max(drug_added_um, 1e-9)
    mean_traj = (dar_values @ sol.y[:max_dar + 1, :]) / m0
    isoforms = {f"D{int(d)}": float(dar_fracs[int(d)]) for d in dar_values[:9]}
    hmw = float(min(0.25, 0.006 + 0.008 * float(np.sum(dar_fracs[6:])) * max(0.3, linker.hydrophobicity_delta)))

    return ConjugationResult(
        chemistry="lysine",
        dar_values=dar_values,
        dar_fractions=dar_fracs,
        mean_dar=mean_dar,
        dar_variance=dar_var,
        pdi=pdi,
        unconjugated_frac=float(dar_fracs[0]),
        high_dar_frac=float(np.sum(dar_fracs[6:])),
        isoform_fractions=isoforms,
        drug_conversion_frac=float(min(1.0, max(0.0, mean_dar * m0 / max(drug_added_um, 1e-9)))),
        residual_drug_linker_eq=float(y_end[max_dar + 1] / m0),
        residual_tcep_eq=0.0,
        hmw_estimate_frac=hmw,
        mab_mass_balance_err=float(mab_err),
        drug_mass_balance_err=float(drug_err),
        time_min=sol.t,
        mean_dar_trajectory=mean_traj,
    )


def simulate_site_specific_conjugation(
    mab: AntibodySpec,
    linker: LinkerSpec,
    payload: PayloadSpec,
    params: ConjugationParams,
) -> ConjugationResult:
    """Simulate engineered 2-site Thiomab / click conjugation (DAR 0, 1, 2)."""
    m0 = max(1e-6, params.mab_conc_um)
    drug_added_um = max(0.0, params.drug_linker_eq * m0)
    temp_scale = _arrhenius_factor(params.temp_c, ea_kcal_mol=11.5)
    # High efficiency engineered cysteines with minor incomplete de-capping (6% capped fraction)
    k_decap = 0.045 * temp_scale * min(1.8, max(0.4, params.tcep_eq / 2.0))
    k_conj = 3.2e-3 * temp_scale

    # States: [D0_capped, D0_free2, D1, D2, free_drug]
    y0 = np.array([m0, 0.0, 0.0, 0.0, drug_added_um], dtype=float)

    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        c0, f0, d1, _d2, drug = [max(0.0, float(v)) for v in y]
        r_dec = k_decap * c0
        r1 = 2.0 * k_conj * f0 * drug
        r2 = k_conj * d1 * drug
        return np.array([-r_dec, r_dec - r1, r1 - r2, r2, -(r1 + r2)], dtype=float)

    t_end = max(10.0, params.conjugation_time_min)
    t_eval = np.linspace(0.0, t_end, 50)
    sol = solve_ivp(rhs, (0.0, t_end), y0, method="Radau", t_eval=t_eval, rtol=1e-9, atol=1e-12)
    y_end = np.maximum(0.0, sol.y[:, -1])
    d0 = float(y_end[0] + y_end[1])
    d1 = float(y_end[2])
    d2 = float(y_end[3])
    dar_values = np.array([0.0, 1.0, 2.0])
    dar_concs = np.array([d0, d1, d2])
    mab_total = float(np.sum(dar_concs))
    mab_err = abs(mab_total - m0) / m0
    dar_fracs = dar_concs / max(mab_total, 1e-12)
    mean_dar = float(np.dot(dar_values, dar_fracs))
    dar_var = float(np.dot((dar_values - mean_dar) ** 2, dar_fracs))
    pdi = float(1.0 + dar_var / max(mean_dar ** 2, 1e-12))
    drug_err = abs(mean_dar * m0 + y_end[4] - drug_added_um) / max(drug_added_um, 1e-9)
    mean_traj = (sol.y[2, :] + 2.0 * sol.y[3, :]) / m0
    hmw = float(0.003 + 0.001 * max(0.0, payload.experimental_logd74 - 1.5) * max(0.3, linker.hydrophobicity_delta))

    return ConjugationResult(
        chemistry="site_specific",
        dar_values=dar_values,
        dar_fractions=dar_fracs,
        mean_dar=mean_dar,
        dar_variance=dar_var,
        pdi=pdi,
        unconjugated_frac=float(dar_fracs[0]),
        high_dar_frac=0.0,
        isoform_fractions={"D0": float(dar_fracs[0]), "D1": float(dar_fracs[1]), "D2": float(dar_fracs[2])},
        drug_conversion_frac=float(min(1.0, max(0.0, mean_dar * m0 / max(drug_added_um, 1e-9)))),
        residual_drug_linker_eq=float(y_end[4] / m0),
        residual_tcep_eq=0.0,
        hmw_estimate_frac=hmw,
        mab_mass_balance_err=float(mab_err),
        drug_mass_balance_err=float(drug_err),
        time_min=sol.t,
        mean_dar_trajectory=mean_traj,
    )


def simulate_conjugation(
    mab: AntibodySpec,
    linker: LinkerSpec,
    payload: PayloadSpec,
    params: ConjugationParams | None = None,
) -> ConjugationResult:
    """Dispatch conjugation simulation based on ``linker.chemistry``."""
    p = params if params is not None else ConjugationParams()
    if linker.chemistry == "cysteine":
        return simulate_cysteine_conjugation(mab, linker, payload, p)
    if linker.chemistry == "lysine":
        return simulate_lysine_conjugation(mab, linker, payload, p)
    if linker.chemistry == "site_specific":
        return simulate_site_specific_conjugation(mab, linker, payload, p)
    raise ValueError(f"Unsupported conjugation chemistry: {linker.chemistry}")
