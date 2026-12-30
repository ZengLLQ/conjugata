"""Single-cell heterogeneous Gillespie SSA for ADC killing and bystander rescue.

Simulates an interacting cohort of ``N`` tumor cells where antigen copy number
follows a lognormal heterogeneity distribution (``sigma_ag``) with a discrete
antigen-negative subpopulation (``1 - ag_pos_fraction``). Each cell runs an
event-driven stochastic reaction network:
1. ADC surface binding (discrete molecules proportional to local antigen count)
2. Receptor-mediated endocytosis / internalization
3. Quantal lysosomal linker cleavage releasing ``DAR`` discrete payload copies
4. Intracellular payload efflux into the shared extracellular bystander pool
5. Passive bystander uptake by ``Ag-`` neighbor cells
6. Stochastic DNA damage / mitotic catastrophe lethal hit accumulation

Also solves the matching deterministic mean-field ODE so users can quantify
Jensen's inequality gap between average-cell predictions and stochastic
heterogeneous persister escape.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

from .constants import AntibodySpec, LinkerSpec, PayloadSpec


@dataclass(frozen=True)
class SSAConfig:
    """Configuration for stochastic cohort survival simulation."""

    n_cells: int = 80
    hours: float = 72.0
    n_grid: int = 37
    ag_pos_fraction: float = 0.65
    ag_lognormal_sigma: float = 0.85
    adc_exposure_nm: float = 120.0
    dar: float = 4.0
    damage_threshold: int = 6
    seed: int = 42


@dataclass(frozen=True)
class SSAResult:
    """Stochastic cohort survival trajectories and deterministic benchmark."""

    time_hr: np.ndarray
    alive_ag_pos_frac: np.ndarray
    alive_ag_neg_frac: np.ndarray
    alive_total_frac: np.ndarray
    mean_payload_per_cell: np.ndarray
    mean_damage_per_cell: np.ndarray
    det_alive_total_frac: np.ndarray
    ext_bystander_pool: np.ndarray
    ag_pos_kill_final: float
    ag_neg_bystander_kill_final: float
    persister_frac_final: float
    jensen_gap_abs: float
    total_events_fired: int


def _deterministic_cohort_mean(
    t_grid: np.ndarray,
    k_bind: float,
    k_int: float,
    k_rel: float,
    k_eff: float,
    k_up: float,
    k_dmg: float,
    dar: float,
    ag_pos_frac: float,
    threshold: int,
) -> np.ndarray:
    """Mean-field homogeneous ODE approximation of the stochastic cohort."""
    # States: [B, I, P_in, P_ext, dmg]
    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        b, intr, p_in, p_ext, _dmg = [max(0.0, float(v)) for v in y]
        r_bind = k_bind * max(0.0, ag_pos_frac - 0.1 * b)
        r_int = k_int * b
        r_rel = k_rel * intr
        r_eff = k_eff * p_in
        r_up = k_up * p_ext
        return np.array(
            [
                r_bind - r_int,
                r_int - r_rel,
                dar * r_rel - r_eff + r_up,
                r_eff - r_up - 0.02 * p_ext,
                k_dmg * p_in,
            ],
            dtype=float,
        )

    sol = solve_ivp(rhs, (float(t_grid[0]), float(t_grid[-1])), np.zeros(5),
                    t_eval=t_grid, method="Radau", rtol=1e-7, atol=1e-9)
    mean_dmg = np.maximum(0.0, sol.y[4])
    # Survival probability = P(Poisson(mean_dmg) < threshold)
    surv = np.zeros_like(mean_dmg)
    for idx, lam in enumerate(mean_dmg):
        prob = 0.0
        term = math.exp(-min(lam, 40.0))
        for k in range(threshold):
            if k > 0:
                term *= lam / k
            prob += term
        surv[idx] = min(1.0, max(0.0, prob))
    return surv


def simulate_cohort_ssa(
    mab: AntibodySpec,
    linker: LinkerSpec,
    payload: PayloadSpec,
    cfg: SSAConfig | None = None,
) -> SSAResult:
    """Run coupled event-driven Gillespie SSA across a heterogeneous tumor cohort."""
    c = cfg if cfg is not None else SSAConfig()
    rng = np.random.default_rng(c.seed)
    n = max(10, c.n_cells)
    t_grid = np.linspace(0.0, c.hours, c.n_grid)

    is_ag_pos = rng.random(n) < c.ag_pos_fraction
    if not np.any(is_ag_pos):
        is_ag_pos[0] = True
    ag_factor = np.where(
        is_ag_pos,
        rng.lognormal(mean=-0.5 * (c.ag_lognormal_sigma ** 2), sigma=c.ag_lognormal_sigma, size=n),
        0.0,
    )

    # Effective per-cell discrete molecule propensities (h^-1)
    k_bind = 0.28 * (c.adc_exposure_nm / 120.0) * (1.0 / max(0.4, math.sqrt(mab.kd_nm)))
    k_int = mab.k_int_hr * 1.4
    k_rel = max(0.04, linker.k_cat_hr * 0.65 + linker.lysosome_hyd_hr + linker.gsh_cleave_per_mm_hr * 4.0)
    if not linker.cleavable:
        k_rel *= 0.25
    bystander_on = linker.cleavable and payload.bystander_capable
    k_eff = 0.16 if bystander_on else 0.004
    k_up = 0.06 if bystander_on else 0.002
    k_dmg = 0.075 / max(0.25, math.sqrt(payload.ic50_nm))

    # Per-cell discrete integer states
    bound = np.zeros(n, dtype=np.int64)
    intern = np.zeros(n, dtype=np.int64)
    pay_in = np.zeros(n, dtype=np.int64)
    damage = np.zeros(n, dtype=np.int64)
    alive = np.ones(n, dtype=bool)
    ext_pool = 0.0
    dar_int = max(1, int(round(c.dar)))

    alive_pos_t = np.zeros(c.n_grid, dtype=float)
    alive_neg_t = np.zeros(c.n_grid, dtype=float)
    alive_tot_t = np.zeros(c.n_grid, dtype=float)
    mean_pay_t = np.zeros(c.n_grid, dtype=float)
    mean_dmg_t = np.zeros(c.n_grid, dtype=float)
    ext_pool_t = np.zeros(c.n_grid, dtype=float)

    n_pos_init = max(1, int(np.count_nonzero(is_ag_pos)))
    n_neg_init = max(1, int(np.count_nonzero(~is_ag_pos)))

    def _record(slot: int) -> None:
        alive_pos_t[slot] = float(np.count_nonzero(alive & is_ag_pos)) / n_pos_init
        alive_neg_t[slot] = float(np.count_nonzero(alive & ~is_ag_pos)) / n_neg_init if np.any(~is_ag_pos) else 0.0
        alive_tot_t[slot] = float(np.count_nonzero(alive)) / n
        mean_pay_t[slot] = float(np.mean(pay_in))
        mean_dmg_t[slot] = float(np.mean(damage))
        ext_pool_t[slot] = float(ext_pool)

    t = 0.0
    grid_idx = 0
    _record(0)
    grid_idx = 1
    events = 0
    max_events = 250000

    # Coupled Gillespie direct method across cohort channels (6 reactions vectorized per cell)
    while t < c.hours and events < max_events:
        a_bind = np.where(alive, k_bind * ag_factor / (1.0 + 0.25 * bound), 0.0)
        a_int = np.where(alive, k_int * bound, 0.0)
        a_rel = np.where(alive, k_rel * intern, 0.0)
        a_eff = k_eff * pay_in
        a_up = np.where(alive, k_up * (ext_pool / n), 0.0)
        a_dmg = np.where(alive, k_dmg * pay_in, 0.0)
        a_wash = 0.02 * ext_pool

        sums = np.array(
            [
                float(np.sum(a_bind)),
                float(np.sum(a_int)),
                float(np.sum(a_rel)),
                float(np.sum(a_eff)),
                float(np.sum(a_up)),
                float(np.sum(a_dmg)),
                float(a_wash),
            ],
            dtype=float,
        )
        a_tot = float(np.sum(sums))
        if a_tot <= 1e-12:
            break

        dt = float(-math.log(max(rng.random(), 1e-15)) / a_tot)
        t_next = t + dt
        while grid_idx < c.n_grid and t_grid[grid_idx] <= t_next:
            _record(grid_idx)
            grid_idx += 1
        t = t_next
        if t > c.hours:
            break

        r = rng.random() * a_tot
        cum = 0.0
        channel = 6
        for ch_i, val in enumerate(sums):
            cum += val
            if r <= cum:
                channel = ch_i
                break

        def _pick(arr: np.ndarray, total: float) -> int:
            probs = arr / max(total, 1e-12)
            return int(np.searchsorted(np.cumsum(probs), rng.random(), side="right").clip(0, n - 1))

        if channel == 0:
            idx = _pick(a_bind, sums[0])
            bound[idx] += 1
        elif channel == 1:
            idx = _pick(a_int, sums[1])
            if bound[idx] > 0:
                bound[idx] -= 1
                intern[idx] += 1
        elif channel == 2:
            idx = _pick(a_rel, sums[2])
            if intern[idx] > 0:
                intern[idx] -= 1
                pay_in[idx] += dar_int
        elif channel == 3:
            idx = _pick(a_eff, sums[3])
            if pay_in[idx] > 0:
                pay_in[idx] -= 1
                ext_pool += 1.0
        elif channel == 4:
            idx = _pick(a_up, sums[4])
            if ext_pool >= 1.0:
                ext_pool -= 1.0
                pay_in[idx] += 1
        elif channel == 5:
            idx = _pick(a_dmg, sums[5])
            damage[idx] += 1
            if damage[idx] >= c.damage_threshold:
                alive[idx] = False
        else:
            ext_pool = max(0.0, ext_pool - 1.0)
        events += 1

    while grid_idx < c.n_grid:
        _record(grid_idx)
        grid_idx += 1

    det_surv = _deterministic_cohort_mean(
        t_grid, k_bind, k_int, k_rel, k_eff, k_up, k_dmg, float(dar_int), c.ag_pos_fraction, c.damage_threshold
    )
    ag_pos_kill = 1.0 - alive_pos_t[-1]
    ag_neg_kill = (1.0 - alive_neg_t[-1]) if np.any(~is_ag_pos) else 0.0
    jensen_gap = float(abs(alive_tot_t[-1] - det_surv[-1]))

    return SSAResult(
        time_hr=t_grid,
        alive_ag_pos_frac=alive_pos_t,
        alive_ag_neg_frac=alive_neg_t,
        alive_total_frac=alive_tot_t,
        mean_payload_per_cell=mean_pay_t,
        mean_damage_per_cell=mean_dmg_t,
        det_alive_total_frac=det_surv,
        ext_bystander_pool=ext_pool_t,
        ag_pos_kill_final=float(ag_pos_kill),
        ag_neg_bystander_kill_final=float(ag_neg_kill),
        persister_frac_final=float(alive_tot_t[-1]),
        jensen_gap_abs=jensen_gap,
        total_events_fired=events,
    )
