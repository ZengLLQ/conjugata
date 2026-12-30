"""Multi-objective QbD Pareto optimization (NSGA-II) and global sensitivity (UQ).

Provides Quality-by-Design (QbD) formulation & linker-payload decision tools:
- **Pure-NumPy Constrained NSGA-II**: optimizes 4 competing ADC objectives:
  1. Maximize Ag+ tumor kill (minimized as ``1 - kill_pos``)
  2. Maximize Ag- bystander kill (minimized as ``1 - kill_neg``)
  3. Minimize neutropenia nadir risk (``max(0, 1.5 - ANC_nadir)`` proxy)
  4. Minimize colloidal HMW aggregate fraction
  subject to CMC constraints (``2.0 <= DAR <= 5.5``, ``HMW <= 4.0%``).
  Includes fast non-dominated sorting, crowding distance, SBX crossover,
  polynomial mutation, and hypervolume indicator estimation.
- **Morris Elementary Effects** screening (``mu*``, ``sigma``).
- **Saltelli-Jansen Sobol Variance Decomposition** (``S1``, ``ST``, interaction
  ``ST - S1``) with strict normalization sanity.
- **ICH Q8 Design-Space Probability of Success (PoS)** via Monte Carlo sampling.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np


DESIGN_NAMES: Tuple[str, ...] = (
    "tcep_eq",
    "drug_eq",
    "conj_ph",
    "payload_logd",
    "cleavability_scale",
)
DESIGN_BOUNDS: np.ndarray = np.array(
    [
        [1.2, 3.8],   # tcep_eq
        [2.5, 7.5],   # drug_eq
        [6.6, 8.2],   # conj_ph
        [0.4, 3.2],   # payload_logd
        [0.3, 1.8],   # cleavability_scale
    ],
    dtype=float,
)


@dataclass(frozen=True)
class QbDEvaluation:
    dar: float
    tumor_kill: float
    bystander_kill: float
    neutropenia_risk: float
    hmw_frac: float
    constraint_violation: float


@dataclass(frozen=True)
class NSGAIResult:
    """Constrained NSGA-II Pareto frontier and hypervolume trace."""

    pareto_x: np.ndarray
    pareto_f: np.ndarray  # minimized [1-kill, 1-byst, neut_risk, hmw]
    pareto_dar: np.ndarray
    feasible_fraction: float
    initial_hv: float
    final_hv: float
    best_balanced_idx: int


@dataclass(frozen=True)
class SensitivityResult:
    """Morris screening and Saltelli-Jansen Sobol indices."""

    param_names: Tuple[str, ...]
    morris_mu_star: np.ndarray
    morris_sigma: np.ndarray
    sobol_s1: np.ndarray
    sobol_st: np.ndarray
    sobol_interaction: np.ndarray
    ich_q8_pos: float


def evaluate_adc_qbd(x: np.ndarray) -> QbDEvaluation:
    """Evaluate fast surrogate biophysics model for an ADC design vector."""
    tcep_eq, drug_eq, conj_ph, logd, cleave = [float(v) for v in x]
    # Effective DAR bounded by TCEP reduction & drug-linker stoichiometry
    ph_eff = 1.0 - 0.12 * ((conj_ph - 7.4) ** 2)
    dar = min(8.0, max(0.5, 1.92 * min(tcep_eq, 0.52 * drug_eq) * max(0.65, ph_eff)))

    # Tumor kill increases with DAR and cleavability with diminishing returns
    potency = dar * (0.45 + 0.55 * cleave)
    tumor_kill = 1.0 - math.exp(-0.48 * potency)

    # Bystander kill peaks near logD7.4 ~ 2.1 (PAMPA permeability optimum)
    perm = math.exp(-0.55 * ((logd - 2.15) ** 2))
    byst_kill = (1.0 - math.exp(-0.42 * dar * cleave * perm)) * (0.35 + 0.65 * perm)

    # Systemic free-payload toxicity / neutropenia rises with DAR, cleavage, and excess drug
    neut_risk = 0.08 + 0.065 * (dar ** 1.25) * (0.55 + 0.45 * cleave) + 0.015 * max(0.0, drug_eq - 4.5)
    # HMW colloidal aggregation rises sharply with hydrophobicity and DAR
    hmw = 0.004 + 0.00095 * (dar ** 1.7) * max(0.25, logd) * (1.0 + 0.35 * max(0.0, conj_ph - 7.5))

    # CMC design constraints: 2.0 <= DAR <= 5.5 and HMW <= 4.0%
    viol = max(0.0, 2.0 - dar) + max(0.0, dar - 5.5) + 40.0 * max(0.0, hmw - 0.04)
    return QbDEvaluation(
        dar=dar,
        tumor_kill=min(1.0, tumor_kill),
        bystander_kill=min(1.0, byst_kill),
        neutropenia_risk=neut_risk,
        hmw_frac=min(0.25, hmw),
        constraint_violation=viol,
    )


def _dominates(fi: np.ndarray, vi: float, fj: np.ndarray, vj: float) -> bool:
    """Deb constrained domination operator (minimization)."""
    if vi < vj:
        return True
    if vi > vj:
        return False
    return bool(np.all(fi <= fj) and np.any(fi < fj))


def _fast_non_dominated_sort(f_mat: np.ndarray, viol: np.ndarray) -> List[List[int]]:
    n = len(f_mat)
    dom_set: List[List[int]] = [[] for _ in range(n)]
    dom_count = np.zeros(n, dtype=int)
    fronts: List[List[int]] = [[]]
    for i in range(n):
        for j in range(i + 1, n):
            if _dominates(f_mat[i], float(viol[i]), f_mat[j], float(viol[j])):
                dom_set[i].append(j)
                dom_count[j] += 1
            elif _dominates(f_mat[j], float(viol[j]), f_mat[i], float(viol[i])):
                dom_set[j].append(i)
                dom_count[i] += 1
        if dom_count[i] == 0:
            fronts[0].append(i)
    cur = 0
    while cur < len(fronts) and fronts[cur]:
        nxt: List[int] = []
        for i in fronts[cur]:
            for j in dom_set[i]:
                dom_count[j] -= 1
                if dom_count[j] == 0:
                    nxt.append(j)
        if nxt:
            fronts.append(nxt)
        cur += 1
    return fronts


def _crowding_distance(f_mat: np.ndarray, front: List[int]) -> np.ndarray:
    m = f_mat.shape[1]
    k = len(front)
    dist = np.zeros(k, dtype=float)
    if k <= 2:
        dist[:] = float("inf")
        return dist
    sub = f_mat[front]
    for obj in range(m):
        order = np.argsort(sub[:, obj])
        dist[order[0]] = float("inf")
        dist[order[-1]] = float("inf")
        span = float(sub[order[-1], obj] - sub[order[0], obj])
        if span < 1e-12:
            continue
        for pos in range(1, k - 1):
            dist[order[pos]] += float(sub[order[pos + 1], obj] - sub[order[pos - 1], obj]) / span
    return dist


def _estimate_hypervolume(f_mat: np.ndarray, viol: np.ndarray, ref: np.ndarray, rng: np.random.Generator) -> float:
    """Monte Carlo hypervolume indicator over feasible solutions."""
    feas = f_mat[viol <= 1e-9]
    if len(feas) == 0:
        return 0.0
    low = np.zeros_like(ref)
    samples = rng.uniform(low, ref, size=(8000, len(ref)))
    # Point dominated if exists f_i <= sample elementwise
    dominated = np.zeros(len(samples), dtype=bool)
    for sol in feas:
        dominated |= np.all(sol[None, :] <= samples, axis=1)
    box_vol = float(np.prod(ref - low))
    return float(box_vol * np.mean(dominated))


def run_nsga2_qbd(
    pop_size: int = 32,
    generations: int = 16,
    seed: int = 42,
) -> NSGAIResult:
    """Run constrained 4-objective NSGA-II optimization over ADC QbD space."""
    rng = np.random.default_rng(seed)
    n_var = DESIGN_BOUNDS.shape[0]
    lb = DESIGN_BOUNDS[:, 0]
    ub = DESIGN_BOUNDS[:, 1]
    span = ub - lb
    ref_point = np.array([1.0, 1.0, 1.2, 0.08], dtype=float)

    def _eval_pop(pop_x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        f = np.zeros((len(pop_x), 4), dtype=float)
        v = np.zeros(len(pop_x), dtype=float)
        d = np.zeros(len(pop_x), dtype=float)
        for i, row in enumerate(pop_x):
            ev = evaluate_adc_qbd(row)
            f[i] = [1.0 - ev.tumor_kill, 1.0 - ev.bystander_kill, ev.neutropenia_risk, ev.hmw_frac]
            v[i] = ev.constraint_violation
            d[i] = ev.dar
        return f, v, d

    pop = rng.uniform(lb, ub, size=(pop_size, n_var))
    f_pop, v_pop, d_pop = _eval_pop(pop)
    init_hv = _estimate_hypervolume(f_pop, v_pop, ref_point, np.random.default_rng(seed + 999))

    for _gen in range(generations):
        fronts = _fast_non_dominated_sort(f_pop, v_pop)
        rank = np.zeros(pop_size, dtype=int)
        crowd = np.zeros(pop_size, dtype=float)
        for r_idx, fr in enumerate(fronts):
            cd = _crowding_distance(f_pop, fr)
            for pos, ind in enumerate(fr):
                rank[ind] = r_idx
                crowd[ind] = cd[pos]

        def _tournament() -> int:
            i, j = int(rng.integers(0, pop_size)), int(rng.integers(0, pop_size))
            if rank[i] < rank[j]:
                return i
            if rank[j] < rank[i]:
                return j
            return i if crowd[i] >= crowd[j] else j

        children = np.zeros_like(pop)
        for k in range(0, pop_size, 2):
            p1 = pop[_tournament()]
            p2 = pop[_tournament()]
            # SBX crossover (eta_c = 15)
            u = rng.random(n_var)
            eta_c = 15.0
            beta = np.where(u <= 0.5, (2.0 * u) ** (1.0 / (eta_c + 1.0)),
                            (1.0 / (2.0 * (1.0 - u))) ** (1.0 / (eta_c + 1.0)))
            c1 = 0.5 * ((1.0 + beta) * p1 + (1.0 - beta) * p2)
            c2 = 0.5 * ((1.0 - beta) * p1 + (1.0 + beta) * p2)
            # Polynomial mutation
            for ch in (c1, c2):
                mask = rng.random(n_var) < (1.0 / n_var)
                rm = rng.random(n_var)
                delta = np.where(rm < 0.5, (2.0 * rm) ** (1.0 / 21.0) - 1.0,
                                 1.0 - (2.0 * (1.0 - rm)) ** (1.0 / 21.0))
                ch[mask] += 0.2 * span[mask] * delta[mask]
            children[k] = np.clip(c1, lb, ub)
            if k + 1 < pop_size:
                children[k + 1] = np.clip(c2, lb, ub)

        f_ch, v_ch, d_ch = _eval_pop(children)
        comb_x = np.vstack([pop, children])
        comb_f = np.vstack([f_pop, f_ch])
        comb_v = np.concatenate([v_pop, v_ch])
        comb_d = np.concatenate([d_pop, d_ch])

        c_fronts = _fast_non_dominated_sort(comb_f, comb_v)
        next_idx: List[int] = []
        for fr in c_fronts:
            if len(next_idx) + len(fr) <= pop_size:
                next_idx.extend(fr)
            else:
                cd = _crowding_distance(comb_f, fr)
                order = np.argsort(-cd)
                need = pop_size - len(next_idx)
                next_idx.extend([fr[int(o)] for o in order[:need]])
                break

        idx_arr = np.array(next_idx, dtype=int)
        pop, f_pop, v_pop, d_pop = comb_x[idx_arr], comb_f[idx_arr], comb_v[idx_arr], comb_d[idx_arr]

    final_fronts = _fast_non_dominated_sort(f_pop, v_pop)
    pareto_idx = np.array(final_fronts[0], dtype=int)
    p_x, p_f, p_d = pop[pareto_idx], f_pop[pareto_idx], d_pop[pareto_idx]
    final_hv = _estimate_hypervolume(f_pop, v_pop, ref_point, np.random.default_rng(seed + 999))

    # Pick knee solution closest to ideal point in normalized objective space
    f_min = np.min(p_f, axis=0)
    f_span = np.maximum(np.max(p_f, axis=0) - f_min, 1e-9)
    norm_d = np.linalg.norm((p_f - f_min) / f_span, axis=1)
    best_idx = int(np.argmin(norm_d))

    return NSGAIResult(
        pareto_x=p_x,
        pareto_f=p_f,
        pareto_dar=p_d,
        feasible_fraction=float(np.mean(v_pop <= 1e-9)),
        initial_hv=init_hv,
        final_hv=final_hv,
        best_balanced_idx=best_idx,
    )


def run_global_sensitivity(
    sobol_n: int = 128,
    morris_trajectories: int = 24,
    seed: int = 42,
) -> SensitivityResult:
    """Run Morris screening, Saltelli-Jansen Sobol indices, and ICH Q8 PoS."""
    rng = np.random.default_rng(seed)
    d = DESIGN_BOUNDS.shape[0]
    lb = DESIGN_BOUNDS[:, 0]
    ub = DESIGN_BOUNDS[:, 1]
    span = ub - lb

    def _scalar_qoi(x: np.ndarray) -> float:
        """Composite therapeutic score (tumor + bystander - risk - aggregate)."""
        ev = evaluate_adc_qbd(x)
        return float(0.45 * ev.tumor_kill + 0.45 * ev.bystander_kill - 0.35 * ev.neutropenia_risk - 4.0 * ev.hmw_frac)

    # 1. Morris Elementary Effects
    delta = 0.25
    ee = np.zeros((morris_trajectories, d), dtype=float)
    for r in range(morris_trajectories):
        base = np.asarray(rng.uniform(0.0, 1.0 - delta, size=d), dtype=float)
        perm = rng.permutation(d)
        cur = base.copy()
        y_prev = _scalar_qoi(lb + cur * span)
        for j in perm:
            nxt = cur.copy()
            nxt[j] = cur[j] + delta
            y_nxt = _scalar_qoi(lb + nxt * span)
            ee[r, j] = (y_nxt - y_prev) / delta
            cur = nxt
            y_prev = y_nxt
    mu_star = np.mean(np.abs(ee), axis=0)
    sigma = np.std(ee, axis=0, ddof=1)

    # 2. Saltelli-Jansen Sobol indices
    n_s = max(32, sobol_n)
    a = rng.uniform(lb, ub, size=(n_s, d))
    b = rng.uniform(lb, ub, size=(n_s, d))
    ya = np.array([_scalar_qoi(row) for row in a])
    yb = np.array([_scalar_qoi(row) for row in b])
    var_y = max(float(np.var(np.concatenate([ya, yb]), ddof=1)), 1e-12)

    s1 = np.zeros(d, dtype=float)
    st = np.zeros(d, dtype=float)
    for j in range(d):
        ab_j = a.copy()
        ab_j[:, j] = b[:, j]
        y_ab = np.array([_scalar_qoi(row) for row in ab_j])
        # Jansen estimators (strictly non-negative for ST and low variance)
        s1[j] = 1.0 - float(np.mean((yb - y_ab) ** 2)) / (2.0 * var_y)
        st[j] = float(np.mean((ya - y_ab) ** 2)) / (2.0 * var_y)

    s1 = np.clip(s1, 0.0, 1.0)
    st = np.clip(np.maximum(st, s1), 0.0, 1.0)
    inter = np.maximum(0.0, st - s1)

    # 3. ICH Q8 Design Space Probability of Success around nominal optimal center
    nom = np.array([2.4, 5.2, 7.4, 2.0, 1.0])
    unc = np.array([0.12, 0.25, 0.15, 0.15, 0.10])
    mc_x = np.clip(rng.normal(nom, unc, size=(400, d)), lb, ub)
    success = 0
    for row in mc_x:
        ev = evaluate_adc_qbd(row)
        if 2.0 <= ev.dar <= 5.5 and ev.hmw_frac <= 0.04 and ev.tumor_kill >= 0.70:
            success += 1
    pos = float(success / len(mc_x))

    return SensitivityResult(
        param_names=DESIGN_NAMES,
        morris_mu_star=mu_star,
        morris_sigma=sigma,
        sobol_s1=s1,
        sobol_st=st,
        sobol_interaction=inter,
        ich_q8_pos=pos,
    )
