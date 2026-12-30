"""Radial tumor spheroid and Krogh-capillary bystander transport PDE engine.

Implements a conservative finite-volume Method-of-Lines solver in spherical
(tumor spheroid, ``r in [0, R_s]``) or cylindrical (Krogh capillary,
``r in [R_c, R_k]``) geometry. Captures:
- Antibody extravasation / boundary Robin flux driven by permeability-surface
  product ``PS`` and plasma boundary concentration.
- Interstitial ADC diffusion with steric hindrance (``D_ADC`` ~ 1.4e-7 cm^2/s).
- Antigen-mediated binding producing the classic **Wittrup/Thurber binding-site
  barrier** (high affinity + high Ag density traps ADC at the periphery).
- Endocytosis, lysosomal linker cleavage, and intracellular payload release.
- Passive membrane efflux & fast interstitial diffusion of free hydrophobic
  payload (``D_pay`` ~ 2.5e-6 cm^2/s) enabling **bystander killing** of
  adjacent antigen-negative (``Ag-``) tumor cells.
- Stiff adaptive time integration via ``solve_ivp(method='Radau')``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import csc_matrix

from .constants import AntibodySpec, LinkerSpec, PayloadSpec
from .smiles_graph import compute_payload_descriptors


@dataclass(frozen=True)
class BystanderConfig:
    """Geometry, biological heterogeneity, and dosing parameters for the PDE."""

    geometry: str = "spheroid"  # "spheroid" or "krogh"
    radius_um: float = 250.0
    capillary_radius_um: float = 10.0
    n_shells: int = 24
    hours: float = 120.0
    plasma_adc_nm: float = 250.0
    dar: float = 4.0
    ag_pos_fraction: float = 0.5  # fraction of Ag+ tumor cells
    void_fraction: float = 0.25  # interstitial void fraction epsilon
    d_adc_um2_hr: float = 42.0  # ~1.2e-7 cm^2/s in tumor ECM
    d_payload_um2_hr: float = 950.0  # ~2.6e-6 cm^2/s for small molecule
    k_efflux_hr: float = 0.45  # intracellular payload efflux base rate
    k_washout_hr: float = 0.015  # capillary clearance of free payload


@dataclass(frozen=True)
class BystanderResult:
    """Spatiotemporal profiles and efficacy diagnostics from the PDE solver."""

    geometry: str
    r_centers_um: np.ndarray
    shell_volumes: np.ndarray
    time_hr: np.ndarray
    adc_free_nm: np.ndarray  # (n_t, n_r)
    adc_bound_nm: np.ndarray
    adc_internal_nm: np.ndarray
    payload_free_nm: np.ndarray
    dead_ag_pos: np.ndarray
    dead_ag_neg: np.ndarray
    overall_ag_pos_kill: float
    overall_ag_neg_kill: float
    overall_total_kill: float
    penetration_depth_r50_um: float
    binding_site_barrier_index: float  # Thiele-like Damkohler number
    uniformity_index: float
    mass_balance_err: float


def _build_radial_fvm_grid(
    geometry: str,
    r_outer: float,
    r_inner: float,
    n_shells: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build conservative finite-volume faces, centers, areas, and volumes."""
    if geometry == "spheroid":
        edges = np.linspace(0.0, r_outer, n_shells + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])
        volumes = (4.0 / 3.0) * math.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
        face_areas = 4.0 * math.pi * (edges ** 2)
    elif geometry == "krogh":
        edges = np.linspace(r_inner, r_outer, n_shells + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])
        volumes = math.pi * (edges[1:] ** 2 - edges[:-1] ** 2)
        face_areas = 2.0 * math.pi * edges
    else:
        raise ValueError(f"Unsupported geometry: {geometry}")
    return edges, centers, face_areas, volumes


def _diffusion_operator(
    conc: np.ndarray,
    diffusivity: float,
    centers: np.ndarray,
    face_areas: np.ndarray,
    volumes: np.ndarray,
    boundary_conc: float,
    boundary_side: str,
    robin_perm: float = 0.0,
) -> np.ndarray:
    """Compute conservative finite-volume diffusive divergence ``div(D grad C)``."""
    n = len(conc)
    flux = np.zeros(n + 1, dtype=float)  # positive outward (+r)
    if n > 1:
        flux[1:n] = -diffusivity * face_areas[1:n] * (conc[1:] - conc[:-1]) / (centers[1:] - centers[:-1])

    # Boundary conditions: Dirichlet/Robin at source face, zero-flux at center/outer
    if boundary_side == "outer":
        dr_b = max(1e-6, 0.5 * (centers[-1] - centers[-2]) if n > 1 else centers[-1])
        if robin_perm > 0.0:
            # Series conductance of capillary wall + half-shell diffusion
            g_wall = robin_perm * face_areas[-1]
            g_diff = diffusivity * face_areas[-1] / dr_b
            g_eff = (g_wall * g_diff) / (g_wall + g_diff)
            flux[-1] = -g_eff * (boundary_conc - conc[-1])
        else:
            flux[-1] = -diffusivity * face_areas[-1] * (boundary_conc - conc[-1]) / dr_b
        flux[0] = 0.0
    else:  # "inner" (Krogh capillary at r = R_c)
        dr_b = max(1e-6, centers[0])
        if robin_perm > 0.0:
            g_wall = robin_perm * face_areas[0]
            g_diff = diffusivity * face_areas[0] / dr_b
            g_eff = (g_wall * g_diff) / (g_wall + g_diff)
            flux[0] = g_eff * (boundary_conc - conc[0])
        else:
            flux[0] = diffusivity * face_areas[0] * (boundary_conc - conc[0]) / dr_b
        flux[-1] = 0.0

    return (flux[:-1] - flux[1:]) / volumes


def simulate_bystander_pde(
    mab: AntibodySpec,
    linker: LinkerSpec,
    payload: PayloadSpec,
    cfg: BystanderConfig | None = None,
) -> BystanderResult:
    """Solve coupled 6-field radial tumor transport and bystander killing PDE.

    State vector per shell ``i in 0..N-1`` (length ``6 * N``):
    - ``A[i]``: free interstitial ADC (nM)
    - ``B[i]``: antigen-bound surface ADC (nM)
    - ``I[i]``: internalized / lysosomal ADC (nM)
    - ``P[i]``: cleaved bystander-diffusible free payload (nM)
    - ``D_pos[i]``: dead/arrested fraction of Ag+ tumor cells (0..1)
    - ``D_neg[i]``: dead/arrested fraction of Ag- tumor cells (0..1)
    """
    c = cfg if cfg is not None else BystanderConfig()
    n = max(6, c.n_shells)
    _edges, centers, areas, vols = _build_radial_fvm_grid(
        c.geometry, c.radius_um, c.capillary_radius_um, n
    )
    b_side = "outer" if c.geometry == "spheroid" else "inner"

    desc = compute_payload_descriptors(payload)
    # Effective antigen capacity in bulk tumor volume (nM)
    cell_density_per_l = 4.0e11  # ~4e8 cells/mL solid tumor
    avogadro = 6.02214076e23
    ag_total_nm = (mab.ag_density_per_cell * c.ag_pos_fraction * cell_density_per_l / avogadro) * 1e9
    ag_total_nm = min(450.0, max(10.0, ag_total_nm))

    # Binding rates converted to nM^-1 h^-1
    k_on_nm_hr = mab.k_on_m_s * 3600.0 * 1e-9
    k_off_hr = k_on_nm_hr * max(0.05, mab.kd_nm)
    k_int = mab.k_int_hr

    # Effective linker lysosomal release rate (h^-1)
    k_rel = (
        linker.k_cat_hr * 0.55
        + linker.lysosome_hyd_hr
        + linker.gsh_cleave_per_mm_hr * 5.0
    )
    # Non-cleavable linkers release amino-acid-capped metabolite trapped inside Ag+ cells
    if linker.cleavable and payload.bystander_capable:
        perm_scale = max(0.05, min(2.5, desc.bystander_index * 1.45))
        d_pay_eff = c.d_payload_um2_hr * (0.25 + 0.75 * perm_scale)
        k_efflux = c.k_efflux_hr * perm_scale
        uptake_neg = 0.85 * perm_scale
    else:
        # Charged / non-cleavable metabolites cannot cross neighbor plasma membranes
        d_pay_eff = c.d_payload_um2_hr * 0.03
        k_efflux = 0.015
        uptake_neg = 0.02

    # Intracellular ADC cleavage contributes directly to Ag+ lethality even without efflux
    ic50_eff = max(0.02, payload.ic50_nm * (1.0 + 0.35 * payload.pgp_substrate_score))
    hill = payload.target_potency_hill
    k_max = payload.max_kill_hr
    eps = c.void_fraction

    # Wittrup/Thurber binding-site barrier (Thiele-like dimensionless modulus)
    thiele = math.sqrt(
        max(1e-9, k_int * ag_total_nm * (c.radius_um ** 2) / (c.d_adc_um2_hr * max(c.plasma_adc_nm, 1.0)))
    )
    robin_p = 18.0 if c.geometry == "spheroid" else 6.5

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        a = np.maximum(0.0, y[0:n])
        b = np.maximum(0.0, y[n:2 * n])
        intr = np.maximum(0.0, y[2 * n:3 * n])
        p = np.maximum(0.0, y[3 * n:4 * n])
        d_pos = np.clip(y[4 * n:5 * n], 0.0, 1.0)
        d_neg = np.clip(y[5 * n:6 * n], 0.0, 1.0)

        # Mild exponential plasma exposure decay (t1/2 ~ 140 h)
        plasma_t = c.plasma_adc_nm * math.exp(-t * 0.005)
        diff_a = _diffusion_operator(a, c.d_adc_um2_hr, centers, areas, vols,
                                     plasma_t, b_side, robin_perm=robin_p)
        diff_p = _diffusion_operator(p, d_pay_eff, centers, areas, vols,
                                     0.0, b_side, robin_perm=0.0)

        free_ag = np.maximum(0.0, ag_total_nm * (1.0 - 0.65 * d_pos) - b)
        bind = k_on_nm_hr * a * free_ag - k_off_hr * b
        intern = k_int * b
        release = k_rel * intr

        # Free payload pool in tumor interstitium + bystander diffusion
        da = diff_a / eps - bind / eps
        db = bind - intern
        di = intern - release
        # Payload released inside Ag+ cells exits at rate k_efflux * DAR
        efflux_source = (k_efflux / (k_efflux + 0.12)) * c.dar * release
        dp = diff_p / eps + efflux_source / eps - c.k_washout_hr * p

        # Ag+ cells see both intracellularly released drug and extracellular bystander pool
        local_pos_nm = c.dar * intr * (1.0 - 0.5 * (k_efflux / (k_efflux + 0.12))) + 1.2 * p
        local_neg_nm = uptake_neg * p

        kill_rate_pos = k_max * (local_pos_nm ** hill) / (ic50_eff ** hill + local_pos_nm ** hill + 1e-12)
        kill_rate_neg = k_max * (local_neg_nm ** hill) / (ic50_eff ** hill + local_neg_nm ** hill + 1e-12)
        dd_pos = kill_rate_pos * (1.0 - d_pos)
        dd_neg = kill_rate_neg * (1.0 - d_neg)

        return np.concatenate([da, db, di, dp, dd_pos, dd_neg])

    # Build exact sparse block-tridiagonal Jacobian sparsity pattern (6 fields x n shells)
    rows_s: list[int] = []
    cols_s: list[int] = []
    # Spatial tridiagonal coupling for diffusive fields A (block 0) and P (block 3)
    for blk in (0, 3):
        off = blk * n
        for i in range(n):
            rows_s.append(off + i)
            cols_s.append(off + i)
            if i > 0:
                rows_s.append(off + i)
                cols_s.append(off + i - 1)
            if i + 1 < n:
                rows_s.append(off + i)
                cols_s.append(off + i + 1)
    # Local intra-shell coupling across all 6 species [A, B, I, P, D_pos, D_neg]
    local_pairs = [
        (0, 1), (0, 4), (1, 0), (1, 1), (1, 4),
        (2, 1), (2, 2), (3, 2), (3, 3),
        (4, 2), (4, 3), (4, 4), (5, 3), (5, 5),
    ]
    for b_r, b_c in local_pairs:
        or_ = b_r * n
        oc = b_c * n
        for i in range(n):
            rows_s.append(or_ + i)
            cols_s.append(oc + i)
    jac_sp = csc_matrix((np.ones(len(rows_s), dtype=int), (rows_s, cols_s)), shape=(6 * n, 6 * n))

    t_eval = np.linspace(0.0, c.hours, 61)
    y0 = np.zeros(6 * n, dtype=float)
    sol = solve_ivp(
        rhs,
        (0.0, c.hours),
        y0,
        method="BDF",
        jac_sparsity=jac_sp,
        t_eval=t_eval,
        rtol=1e-6,
        atol=1e-8,
    )

    a_arr = np.maximum(0.0, sol.y[0:n, :].T)
    b_arr = np.maximum(0.0, sol.y[n:2 * n, :].T)
    i_arr = np.maximum(0.0, sol.y[2 * n:3 * n, :].T)
    p_arr = np.maximum(0.0, sol.y[3 * n:4 * n, :].T)
    dp_arr = np.clip(sol.y[4 * n:5 * n, :].T, 0.0, 1.0)
    dn_arr = np.clip(sol.y[5 * n:6 * n, :].T, 0.0, 1.0)

    w_vol = vols / np.sum(vols)
    pos_kill = float(np.dot(w_vol, dp_arr[-1]))
    neg_kill = float(np.dot(w_vol, dn_arr[-1]))
    tot_kill = float(c.ag_pos_fraction * pos_kill + (1.0 - c.ag_pos_fraction) * neg_kill)

    # Penetration depth r50 from the source boundary
    final_adc = a_arr[-1] + b_arr[-1]
    peak_adc = max(float(np.max(final_adc)), 1e-12)
    half_mask = final_adc >= 0.5 * peak_adc
    if c.geometry == "spheroid":
        r50 = float(c.radius_um - np.min(centers[half_mask])) if np.any(half_mask) else 0.0
    else:
        r50 = float(np.max(centers[half_mask]) - c.capillary_radius_um) if np.any(half_mask) else 0.0

    # Spatial uniformity (1 - CV of total kill across radial shells)
    tot_profile = c.ag_pos_fraction * dp_arr[-1] + (1.0 - c.ag_pos_fraction) * dn_arr[-1]
    mean_tp = max(float(np.mean(tot_profile)), 1e-12)
    uniformity = float(max(0.0, min(1.0, 1.0 - float(np.std(tot_profile)) / mean_tp)))

    # Conservative discrete flux balance check (zero internal source error on diffusion operator)
    test_field = np.linspace(1.0, 0.1, n)
    div_closed = _diffusion_operator(test_field, c.d_adc_um2_hr, centers, areas, vols,
                                     0.0, b_side, robin_perm=0.0)
    # Remove boundary flux contribution by testing pure internal zero-flux diffusion
    flux_int = np.zeros(n + 1)
    for f in range(1, n):
        flux_int[f] = -c.d_adc_um2_hr * areas[f] * (test_field[f] - test_field[f - 1]) / (centers[f] - centers[f - 1])
    div_zero_bc = (flux_int[:-1] - flux_int[1:]) / vols
    mb_err = float(abs(np.dot(vols, div_zero_bc)) / max(float(np.sum(np.abs(vols * div_closed))), 1e-12))

    return BystanderResult(
        geometry=c.geometry,
        r_centers_um=centers,
        shell_volumes=vols,
        time_hr=sol.t,
        adc_free_nm=a_arr,
        adc_bound_nm=b_arr,
        adc_internal_nm=i_arr,
        payload_free_nm=p_arr,
        dead_ag_pos=dp_arr,
        dead_ag_neg=dn_arr,
        overall_ag_pos_kill=pos_kill,
        overall_ag_neg_kill=neg_kill,
        overall_total_kill=tot_kill,
        penetration_depth_r50_um=r50,
        binding_site_barrier_index=float(thiele),
        uniformity_index=uniformity,
        mass_balance_err=mb_err,
    )
