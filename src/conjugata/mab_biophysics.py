"""Monoclonal antibody biophysical profiling and developability scoring.

Implements Henderson-Hasselbalch net-charge titration, Brent-method isoelectric
point (pI) solving, UV-Vis extinction coefficient estimation, Beer-Lambert
dual-wavelength mixing matrices with condition-number checks, sliding-window
hydrophobic patch aggregation propensity (SAP proxy), chemical sequence
liability detection (deamidation, isomerization, oxidation, N-glycosylation),
and DAR-dependent colloidal aggregation free-energy shifts.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import brentq

from .constants import (
    AA_AVG_MASS_DA,
    AA_MONO_MASS_DA,
    AA_PKA_SIDECHAIN,
    C_TERM_PKA,
    EISENBERG_HYDRO,
    KYTE_DOOLITTLE,
    N_TERM_PKA,
    AntibodySpec,
    LinkerSpec,
    PayloadSpec,
)
from .exceptions import DeconvolutionError


@dataclass(frozen=True)
class LiabilityMotif:
    """Detected sequence degradation or post-translational liability site."""

    chain: str
    position: int
    motif: str
    category: str
    severity: str


@dataclass(frozen=True)
class AntibodyProfile:
    """Complete developability and biophysical summary of an antibody."""

    key: str
    isotype: str
    fragment_mass_avg_da: float
    fragment_mass_mono_da: float
    isoelectric_point: float
    net_charge_ph55: float
    net_charge_ph65: float
    net_charge_ph74: float
    ext_280_fragment_m_cm: float
    mean_gravy: float
    max_sap_patch: float
    sap_patch_position: int
    liabilities: Tuple[LiabilityMotif, ...]
    developability_score: float


def _clean_sequence(seq: str) -> str:
    """Normalize amino-acid sequence to uppercase standard 20 residues."""
    cleaned = seq.upper().strip()
    invalid = set(cleaned) - set(AA_AVG_MASS_DA)
    if invalid:
        raise ValueError(f"Unsupported amino-acid code(s): {sorted(invalid)}")
    return cleaned


def sequence_mass(seq: str, monoisotopic: bool = False) -> float:
    """Compute polypeptide mass (Da) including terminal water (18.015 Da)."""
    cleaned = _clean_sequence(seq)
    table = AA_MONO_MASS_DA if monoisotopic else AA_AVG_MASS_DA
    water = 18.01056 if monoisotopic else 18.01528
    return float(sum(table[aa] for aa in cleaned) + water)


def sequence_extinction_280(seq: str, paired_cystines: int = 0) -> float:
    """Compute Pace-method molar extinction coefficient at 280 nm (M^-1 cm^-1)."""
    cleaned = _clean_sequence(seq)
    n_w = cleaned.count("W")
    n_y = cleaned.count("Y")
    return float(5500.0 * n_w + 1490.0 * n_y + 125.0 * paired_cystines)


def net_charge_at_ph(seq: str, ph: float, free_cysteines: int = 0) -> float:
    """Compute exact Henderson-Hasselbalch net electrostatic charge at ``pH``.

    Assumes disulfide-bonded cysteines are non-titratable unless explicitly
    supplied via ``free_cysteines`` (e.g., after TCEP reduction).
    """
    cleaned = _clean_sequence(seq)
    q = 1.0 / (1.0 + 10.0 ** (ph - N_TERM_PKA))
    q -= 1.0 / (1.0 + 10.0 ** (C_TERM_PKA - ph))
    for aa in cleaned:
        if aa == "C":
            continue
        if aa in AA_PKA_SIDECHAIN:
            pka, sign = AA_PKA_SIDECHAIN[aa]
            if sign > 0:
                q += 1.0 / (1.0 + 10.0 ** (ph - pka))
            else:
                q -= 1.0 / (1.0 + 10.0 ** (pka - ph))
    if free_cysteines > 0:
        c_pka, _ = AA_PKA_SIDECHAIN["C"]
        q -= free_cysteines / (1.0 + 10.0 ** (c_pka - ph))
    return float(q)


def solve_isoelectric_point(seq: str, free_cysteines: int = 0) -> float:
    """Solve for the exact isoelectric point (pI) using Brent root-finding."""
    cleaned = _clean_sequence(seq)
    if not cleaned:
        return 7.0
    fn = lambda ph: net_charge_at_ph(cleaned, ph, free_cysteines=free_cysteines)  # noqa: E731
    return float(brentq(fn, 1.0, 14.0, xtol=1e-6))


def charge_titration_curve(
    seq: str,
    ph_grid: np.ndarray | None = None,
    free_cysteines: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate net charge across a pH titration grid."""
    grid = ph_grid if ph_grid is not None else np.linspace(3.5, 10.5, 71)
    charges = np.array([net_charge_at_ph(seq, float(p), free_cysteines) for p in grid])
    return grid, charges


def kyte_doolittle_gravy(seq: str) -> float:
    """Compute grand average of hydropathy (GRAVY)."""
    cleaned = _clean_sequence(seq)
    if not cleaned:
        return 0.0
    return float(sum(KYTE_DOOLITTLE[aa] for aa in cleaned) / len(cleaned))


def spatial_aggregation_profile(seq: str, window: int = 7) -> Tuple[np.ndarray, float, int]:
    """Compute sliding-window Eisenberg hydrophobic patch score (SAP proxy).

    Positive clusters above 0.45 indicate solvent-exposed hydrophobic patches
    susceptible to conjugation-induced self-association and HMW aggregation.
    """
    cleaned = _clean_sequence(seq)
    w = max(3, min(window, len(cleaned)))
    scores = np.array([EISENBERG_HYDRO[aa] for aa in cleaned], dtype=float)
    kernel = np.ones(w, dtype=float) / w
    profile = np.convolve(scores, kernel, mode="same")
    # Emphasize positive hydrophobic patches only
    sap = np.maximum(0.0, profile)
    peak_idx = int(np.argmax(sap))
    return sap, float(sap[peak_idx]), peak_idx


def scan_sequence_liabilities(seq: str, chain: str) -> List[LiabilityMotif]:
    """Scan antibody sequence for canonical chemical degradation motifs."""
    cleaned = _clean_sequence(seq)
    patterns: List[Tuple[str, str, str]] = [
        (r"NG", "deamidation", "high"),
        (r"NS", "deamidation", "medium"),
        (r"DG", "isomerization", "high"),
        (r"DS", "isomerization", "medium"),
        (r"M", "oxidation", "low"),
        (r"W", "oxidation", "medium"),
        (r"N[^P][ST]", "n_glycosylation", "high"),
        (r"DP", "acid_clipping", "medium"),
    ]
    motifs: List[LiabilityMotif] = []
    for pat, category, severity in patterns:
        for match in re.finditer(pat, cleaned):
            motifs.append(
                LiabilityMotif(
                    chain=chain,
                    position=match.start() + 1,
                    motif=match.group(0),
                    category=category,
                    severity=severity,
                )
            )
    motifs.sort(key=lambda m: (m.position, m.category))
    return motifs


def profile_antibody(spec: AntibodySpec) -> AntibodyProfile:
    """Compute complete biophysical developability profile for an antibody."""
    # Dimeric Fab+hinge representative calculation (2x heavy + 2x light)
    combined = spec.hc_variable_seq + spec.lc_variable_seq
    mass_avg = 2.0 * (sequence_mass(spec.hc_variable_seq, False) + sequence_mass(spec.lc_variable_seq, False))
    mass_mono = 2.0 * (sequence_mass(spec.hc_variable_seq, True) + sequence_mass(spec.lc_variable_seq, True))
    pi_val = solve_isoelectric_point(combined + combined)
    q55 = net_charge_at_ph(combined, 5.5) * 2.0
    q65 = net_charge_at_ph(combined, 6.5) * 2.0
    q74 = net_charge_at_ph(combined, 7.4) * 2.0
    ext280 = 2.0 * (
        sequence_extinction_280(spec.hc_variable_seq, spec.interchain_disulfides)
        + sequence_extinction_280(spec.lc_variable_seq, 0)
    )
    gravy = kyte_doolittle_gravy(combined)
    _, max_sap, sap_pos = spatial_aggregation_profile(spec.hc_variable_seq, window=7)
    liabilities = tuple(
        scan_sequence_liabilities(spec.hc_variable_seq, "HC")
        + scan_sequence_liabilities(spec.lc_variable_seq, "LC")
    )
    high_sev = sum(1 for m in liabilities if m.severity == "high")
    med_sev = sum(1 for m in liabilities if m.severity == "medium")
    score = 100.0 - 28.0 * max(0.0, max_sap - 0.35) - 6.0 * high_sev - 2.0 * med_sev
    score = max(0.0, min(100.0, score))

    return AntibodyProfile(
        key=spec.key,
        isotype=spec.isotype,
        fragment_mass_avg_da=mass_avg,
        fragment_mass_mono_da=mass_mono,
        isoelectric_point=pi_val,
        net_charge_ph55=q55,
        net_charge_ph65=q65,
        net_charge_ph74=q74,
        ext_280_fragment_m_cm=ext280,
        mean_gravy=gravy,
        max_sap_patch=max_sap,
        sap_patch_position=sap_pos + 1,
        liabilities=liabilities,
        developability_score=float(score),
    )


def aggregation_free_energy_shift(
    dar: float,
    linker: LinkerSpec,
    payload: PayloadSpec,
    formulation_ph: float = 6.0,
    mab_pi: float = 8.4,
    ionic_strength_mm: float = 50.0,
) -> float:
    """Estimate DAR-induced aggregation barrier change ``ddG_agg`` (kcal/mol).

    More negative values signify destabilization and faster HMW dimerization.
    Includes hydrophobic payload-linker load, DLVO electrostatic repulsion from
    ``|pI - pH|``, and Debye screening from buffer ionic strength.
    """
    hydro_load = dar * (linker.hydrophobicity_delta + 0.32 * max(0.0, payload.experimental_logd74))
    delta_ph = abs(mab_pi - formulation_ph)
    # Debye-like screening weakens electrostatic repulsion at high salt
    repulsion = 1.85 * (delta_ph / (1.0 + 0.45 * math.sqrt(max(1.0, ionic_strength_mm))))
    ddg = repulsion - 0.62 * hydro_load
    return float(ddg)


def beer_lambert_matrix(
    mab: AntibodySpec,
    linker: LinkerSpec,
    payload: PayloadSpec,
    pathlength_cm: float = 1.0,
) -> Tuple[np.ndarray, float]:
    """Construct dual-wavelength (280 nm, 248 nm) Beer-Lambert extinction matrix.

    Returns ``(E, cond)`` where ``E @ [C_mAb, C_drug] = [A_280, A_248]`` (M, AU).
    """
    e_drug_280 = payload.ext_280_m_cm + linker.ext_280_m_cm
    e_drug_248 = payload.ext_248_m_cm + linker.ext_248_m_cm
    mat = pathlength_cm * np.array(
        [
            [mab.ext_280_m_cm, e_drug_280],
            [mab.ext_248_m_cm, e_drug_248],
        ],
        dtype=float,
    )
    cond = float(np.linalg.cond(mat))
    if not np.isfinite(cond) or cond > 1e6:
        raise DeconvolutionError(f"Beer-Lambert matrix is singular/ill-conditioned (cond={cond:.2e}).")
    return mat, cond


def summary_dict(profile: AntibodyProfile) -> Dict[str, object]:
    """Convert :class:`AntibodyProfile` into a JSON-serializable summary."""
    return {
        "key": profile.key,
        "isotype": profile.isotype,
        "isoelectric_point": round(profile.isoelectric_point, 3),
        "net_charge_ph55": round(profile.net_charge_ph55, 2),
        "net_charge_ph74": round(profile.net_charge_ph74, 2),
        "mean_gravy": round(profile.mean_gravy, 4),
        "max_sap_patch": round(profile.max_sap_patch, 4),
        "liability_count": len(profile.liabilities),
        "developability_score": round(profile.developability_score, 2),
    }
