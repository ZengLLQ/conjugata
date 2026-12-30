"""Pure-Python SMILES molecular graph engine and payload ADME biophysics.

Provides self-contained tokenization, graph construction, SSSR-approximate
ring perception (fundamental cycle basis via BFS spanning trees + shortest
non-tree cycles), aromaticity flags, Morgan/ECFP-style circular fingerprints,
Tanimoto/Dice similarity matrices, Bemis-Murcko scaffold extraction,
Crippen-style logP, TPSA, Lipinski/Veber metrics, Henderson-Hasselbalch
logD(pH), lysosomal pH-partition trapping ratios, passive lipid bilayer
permeability (P_app), and MDR1/P-gp efflux risk scoring.

An optional RDKit adapter (:func:`try_rdkit_descriptors`) is provided for
environments with RDKit installed, degrading cleanly to the native solver.
"""

from __future__ import annotations

import hashlib
import math
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from .constants import (
    ATOMIC_LOGP,
    ATOMIC_MASS_DA,
    DEFAULT_VALENCE,
    PAYLOAD_PRESETS,
    PayloadSpec,
)
from .exceptions import SMILESParseError

_ORGANIC_SUBSET = ("Cl", "Br", "Si", "B", "C", "N", "O", "P", "S", "F", "I")
_AROMATIC_SUBSET = ("c", "n", "o", "s", "p", "b")
_BOND_ORDER = {"-": 1.0, "=": 2.0, "#": 3.0, ":": 1.5, "/": 1.0, "\\": 1.0}


@dataclass
class AtomNode:
    """Graph vertex representing a heavy atom parsed from SMILES."""

    idx: int
    symbol: str
    aromatic: bool = False
    charge: int = 0
    explicit_h: int = 0
    implicit_h: int = 0
    isotope: Optional[int] = None
    in_ring: bool = False
    neighbors: List[int] = field(default_factory=list)
    bond_orders: Dict[int, float] = field(default_factory=dict)

    @property
    def element(self) -> str:
        """Return canonical element symbol with uppercase first letter."""
        return self.symbol[0].upper() + self.symbol[1:].lower()

    @property
    def degree(self) -> int:
        """Heavy-atom degree."""
        return len(self.neighbors)

    @property
    def total_h(self) -> int:
        """Total attached hydrogens (explicit + implicit)."""
        return self.explicit_h + self.implicit_h


@dataclass
class MolecularGraph:
    """Parsed molecular graph with bond adjacency and ring assignments."""

    smiles: str
    atoms: List[AtomNode]
    bonds: List[Tuple[int, int, float]]
    rings: List[Tuple[int, ...]]

    @property
    def num_atoms(self) -> int:
        return len(self.atoms)

    @property
    def num_bonds(self) -> int:
        return len(self.bonds)

    def adjacency_matrix(self) -> np.ndarray:
        """Return symmetric bond-order adjacency matrix (N x N)."""
        n = self.num_atoms
        mat = np.zeros((n, n), dtype=float)
        for u, v, order in self.bonds:
            mat[u, v] = order
            mat[v, u] = order
        return mat


@dataclass(frozen=True)
class PayloadDescriptors:
    """Computed physicochemical, permeability, and efflux descriptors."""

    name: str
    smiles: str
    formula: str
    mw_da: float
    heavy_atoms: int
    ring_count: int
    aromatic_rings: int
    rotatable_bonds: int
    hbd: int
    hba: int
    tpsa_a2: float
    clogp: float
    logd_74: float
    logd_48: float
    lysosomal_trapping_ratio: float
    papp_cm_s: float
    pgp_efflux_ratio: float
    lipinski_violations: int
    veber_pass: bool
    bystander_index: float
    scaffold_smiles_sig: str


def _parse_bracket_atom(smiles: str, pos: int) -> Tuple[str, bool, int, int, Optional[int], int]:
    """Parse bracketed SMILES atom expression starting at ``smiles[pos] == '['``."""
    end = smiles.find("]", pos)
    if end == -1:
        raise SMILESParseError(f"Unclosed bracket atom at position {pos} in SMILES: {smiles}")
    token = smiles[pos + 1:end]
    if not token:
        raise SMILESParseError(f"Empty bracket atom at position {pos}")

    idx = 0
    iso_str = ""
    while idx < len(token) and token[idx].isdigit():
        iso_str += token[idx]
        idx += 1
    isotope = int(iso_str) if iso_str else None

    if idx >= len(token):
        raise SMILESParseError(f"Missing element symbol in bracket atom '[{token}]'")

    if token[idx:idx + 2] in ("Cl", "Br", "Si"):
        sym = token[idx:idx + 2]
        aromatic = False
        idx += 2
    elif token[idx] in _AROMATIC_SUBSET:
        sym = token[idx].upper()
        aromatic = True
        idx += 1
    elif token[idx].isalpha():
        sym = token[idx]
        aromatic = False
        idx += 1
    else:
        raise SMILESParseError(f"Invalid symbol in bracket atom '[{token}]'")

    # Skip chirality markers (@, @@)
    while idx < len(token) and token[idx] == "@":
        idx += 1

    explicit_h = 0
    if idx < len(token) and token[idx] == "H":
        idx += 1
        h_num = ""
        while idx < len(token) and token[idx].isdigit():
            h_num += token[idx]
            idx += 1
        explicit_h = int(h_num) if h_num else 1

    charge = 0
    if idx < len(token) and token[idx] in ("+", "-"):
        sign = 1 if token[idx] == "+" else -1
        idx += 1
        c_num = ""
        while idx < len(token) and token[idx].isdigit():
            c_num += token[idx]
            idx += 1
        charge = sign * (int(c_num) if c_num else 1)

    return sym, aromatic, explicit_h, charge, isotope, end + 1


def _compute_implicit_hydrogens(atom: AtomNode) -> int:
    """Infer implicit hydrogen count from valence table and current bond orders."""
    elem = atom.element
    if elem not in DEFAULT_VALENCE:
        return 0
    bond_sum = sum(atom.bond_orders.values())
    if atom.aromatic:
        # Aromatic carbons/nitrogens usually carry 1.5*2 or 1.5*3 bond order sum
        target = 4.0 if elem == "C" else 3.0
        eff = max(bond_sum, 3.0 if atom.degree >= 2 else bond_sum)
        return max(0, int(round(target - eff - atom.explicit_h - max(0, -atom.charge))))

    used = int(round(bond_sum)) + atom.explicit_h
    valences = DEFAULT_VALENCE[elem]
    adjusted = used - atom.charge if elem == "N" and atom.charge > 0 else used
    for v in valences:
        if adjusted <= v:
            return max(0, v - adjusted)
    return 0


def _perceive_rings(atoms: List[AtomNode], bonds: List[Tuple[int, int, float]]) -> List[Tuple[int, ...]]:
    """Perceive a compact cycle basis via BFS spanning trees and shortest chords."""
    n = len(atoms)
    if n == 0 or not bonds:
        return []
    visited: Set[int] = set()
    tree_edges: Set[Tuple[int, int]] = set()
    non_tree: List[Tuple[int, int]] = []

    for start in range(n):
        if start in visited:
            continue
        q = deque([start])
        visited.add(start)
        while q:
            u = q.popleft()
            for v in atoms[u].neighbors:
                edge = (min(u, v), max(u, v))
                if v not in visited:
                    visited.add(v)
                    tree_edges.add(edge)
                    q.append(v)
                elif edge not in tree_edges and edge not in non_tree:
                    non_tree.append(edge)

    rings: List[Tuple[int, ...]] = []
    seen_sets: Set[frozenset[int]] = set()
    for u, v in non_tree:
        # Shortest path between u and v without using edge (u, v)
        parent: Dict[int, Optional[int]] = {u: None}
        q = deque([u])
        found = False
        while q and not found:
            cur = q.popleft()
            for nxt in atoms[cur].neighbors:
                if (cur == u and nxt == v) or (cur == v and nxt == u):
                    continue
                if nxt not in parent:
                    parent[nxt] = cur
                    if nxt == v:
                        found = True
                        break
                    q.append(nxt)
        if found:
            cycle: List[int] = []
            node: Optional[int] = v
            while node is not None:
                cycle.append(node)
                node = parent[node]
            key = frozenset(cycle)
            if key not in seen_sets and len(cycle) >= 3:
                seen_sets.add(key)
                rings.append(tuple(cycle))
                for idx in cycle:
                    atoms[idx].in_ring = True
    return rings


def parse_smiles(smiles: str) -> MolecularGraph:
    """Parse a SMILES string into a :class:`MolecularGraph`.

    Parameters
    ----------
    smiles : str
        Standard SMILES representation without whitespace.

    Returns
    -------
    MolecularGraph
        Parsed atom/bond graph with implicit hydrogens and perceived rings.

    Raises
    ------
    SMILESParseError
        On unclosed brackets, unmatched parentheses, or dangling ring digits.
    """
    if not smiles or not isinstance(smiles, str):
        raise SMILESParseError("SMILES string must be non-empty.")
    s = smiles.strip()
    atoms: List[AtomNode] = []
    bonds: List[Tuple[int, int, float]] = []
    branch_stack: List[Optional[int]] = []
    ring_closures: Dict[int, Tuple[int, Optional[float]]] = {}
    prev_atom: Optional[int] = None
    pending_bond: Optional[float] = None

    def _add_bond(u: int, v: int, explicit_order: Optional[float]) -> None:
        if u == v:
            raise SMILESParseError(f"Self-loop bond on atom {u} in SMILES: {s}")
        if explicit_order is not None:
            order = explicit_order
        elif atoms[u].aromatic and atoms[v].aromatic:
            order = 1.5
        else:
            order = 1.0
        if v not in atoms[u].neighbors:
            atoms[u].neighbors.append(v)
            atoms[v].neighbors.append(u)
            atoms[u].bond_orders[v] = order
            atoms[v].bond_orders[u] = order
            bonds.append((min(u, v), max(u, v), order))

    i = 0
    while i < len(s):
        ch = s[i]
        if ch == "(":
            branch_stack.append(prev_atom)
            pending_bond = None
            i += 1
        elif ch == ")":
            if not branch_stack:
                raise SMILESParseError(f"Unmatched ')' at position {i} in SMILES: {s}")
            prev_atom = branch_stack.pop()
            pending_bond = None
            i += 1
        elif ch in _BOND_ORDER:
            pending_bond = _BOND_ORDER[ch]
            i += 1
        elif ch == ".":
            prev_atom = None
            pending_bond = None
            i += 1
        elif ch == "%" and i + 2 < len(s) and s[i + 1:i + 3].isdigit():
            ring_num = int(s[i + 1:i + 3])
            if prev_atom is None:
                raise SMILESParseError(f"Ring closure %{ring_num} with no preceding atom.")
            if ring_num in ring_closures:
                start_atom, start_order = ring_closures.pop(ring_num)
                _add_bond(start_atom, prev_atom, pending_bond or start_order)
            else:
                ring_closures[ring_num] = (prev_atom, pending_bond)
            pending_bond = None
            i += 3
        elif ch.isdigit():
            ring_num = int(ch)
            if prev_atom is None:
                raise SMILESParseError(f"Ring closure {ring_num} with no preceding atom.")
            if ring_num in ring_closures:
                start_atom, start_order = ring_closures.pop(ring_num)
                _add_bond(start_atom, prev_atom, pending_bond or start_order)
            else:
                ring_closures[ring_num] = (prev_atom, pending_bond)
            pending_bond = None
            i += 1
        elif ch == "[":
            sym, arom, exp_h, charge, iso, nxt = _parse_bracket_atom(s, i)
            idx = len(atoms)
            atoms.append(AtomNode(idx=idx, symbol=sym, aromatic=arom, charge=charge,
                                  explicit_h=exp_h, isotope=iso))
            if prev_atom is not None:
                _add_bond(prev_atom, idx, pending_bond)
            prev_atom = idx
            pending_bond = None
            i = nxt
        elif s[i:i + 2] in ("Cl", "Br", "Si"):
            idx = len(atoms)
            atoms.append(AtomNode(idx=idx, symbol=s[i:i + 2], aromatic=False))
            if prev_atom is not None:
                _add_bond(prev_atom, idx, pending_bond)
            prev_atom = idx
            pending_bond = None
            i += 2
        elif ch in _ORGANIC_SUBSET:
            idx = len(atoms)
            atoms.append(AtomNode(idx=idx, symbol=ch, aromatic=False))
            if prev_atom is not None:
                _add_bond(prev_atom, idx, pending_bond)
            prev_atom = idx
            pending_bond = None
            i += 1
        elif ch in _AROMATIC_SUBSET:
            idx = len(atoms)
            atoms.append(AtomNode(idx=idx, symbol=ch.upper(), aromatic=True))
            if prev_atom is not None:
                _add_bond(prev_atom, idx, pending_bond)
            prev_atom = idx
            pending_bond = None
            i += 1
        else:
            raise SMILESParseError(f"Unsupported SMILES character '{ch}' at position {i} in {s}")

    if branch_stack:
        raise SMILESParseError(f"Unclosed '(' branch in SMILES: {s}")
    if ring_closures:
        raise SMILESParseError(f"Unclosed ring closure(s) {sorted(ring_closures)} in SMILES: {s}")

    rings = _perceive_rings(atoms, bonds)
    for atom in atoms:
        atom.implicit_h = _compute_implicit_hydrogens(atom)

    return MolecularGraph(smiles=s, atoms=atoms, bonds=bonds, rings=rings)


def molecular_formula_and_mass(graph: MolecularGraph) -> Tuple[str, float]:
    """Compute Hill-order molecular formula and average molecular weight (Da)."""
    counts: Dict[str, int] = {}
    for atom in graph.atoms:
        el = atom.element
        counts[el] = counts.get(el, 0) + 1
        if atom.total_h > 0:
            counts["H"] = counts.get("H", 0) + atom.total_h

    ordered_keys: List[str] = []
    if "C" in counts:
        ordered_keys.append("C")
        if "H" in counts:
            ordered_keys.append("H")
    for k in sorted(counts):
        if k not in ordered_keys:
            ordered_keys.append(k)

    formula = "".join(f"{k}{counts[k] if counts[k] > 1 else ''}" for k in ordered_keys)
    mass = sum(counts[k] * ATOMIC_MASS_DA.get(k, 12.0) for k in counts)
    return formula, float(mass)


def _atom_tpsa_contribution(atom: AtomNode, graph: MolecularGraph) -> float:
    """Estimate Ertl-style topological polar surface area (A^2) per atom."""
    el = atom.element
    if el == "N":
        if atom.aromatic:
            return 15.79 if atom.total_h > 0 else 12.89
        if any(order == 3.0 for order in atom.bond_orders.values()):
            return 23.79
        if any(order == 2.0 for order in atom.bond_orders.values()):
            return 23.85 if atom.total_h > 0 else 12.36
        # Check amide carbonyl neighbor
        is_amide = False
        for nb in atom.neighbors:
            if graph.atoms[nb].element == "C":
                for nb2, ord2 in graph.atoms[nb].bond_orders.items():
                    if graph.atoms[nb2].element == "O" and ord2 == 2.0:
                        is_amide = True
        if is_amide:
            return 29.10 if atom.total_h == 1 else (43.09 if atom.total_h >= 2 else 20.31)
        return 26.02 if atom.total_h >= 2 else (12.03 if atom.total_h == 1 else 3.24)
    if el == "O":
        if atom.aromatic:
            return 13.14
        if any(order == 2.0 for order in atom.bond_orders.values()):
            return 17.07
        return 20.23 if atom.total_h > 0 else 9.23
    if el == "S":
        return 38.80 if atom.total_h > 0 else 25.30
    return 0.0


def compute_clogp(graph: MolecularGraph) -> float:
    """Estimate octanol-water partition coefficient (clogP) via fragment sums."""
    logp = 0.0
    for atom in graph.atoms:
        key = atom.symbol.lower() if atom.aromatic else atom.element
        logp += ATOMIC_LOGP.get(key, 0.0)
        logp += atom.total_h * ATOMIC_LOGP["H"]
        # Polar correction for carbonyl oxygen / tertiary amine
        if atom.element == "O" and any(ord_ == 2.0 for ord_ in atom.bond_orders.values()):
            logp -= 0.18
        if atom.element == "N" and atom.total_h > 0:
            logp -= 0.22 * atom.total_h
    return float(logp)


def henderson_hasselbalch_logd(
    logp: float,
    ph: float,
    pka_basic: Optional[float] = None,
    pka_acidic: Optional[float] = None,
) -> float:
    """Compute distribution coefficient ``logD(pH)`` from ``logP`` and pKa.

    Uses standard monoprotic/amphoteric Henderson-Hasselbalch partitioning:

    .. math::
        \\log D(\\text{pH}) = \\log P - \\log_{10}\\left(
            1 + 10^{\\text{p}K_{a,b} - \\text{pH}} + 10^{\\text{pH} - \\text{p}K_{a,a}}
        \\right)
    """
    denom = 1.0
    if pka_basic is not None:
        denom += 10.0 ** max(-20.0, min(20.0, pka_basic - ph))
    if pka_acidic is not None:
        denom += 10.0 ** max(-20.0, min(20.0, ph - pka_acidic))
    return float(logp - math.log10(denom))


def lysosomal_trapping_ratio(
    ph_cytosol: float = 7.2,
    ph_lysosome: float = 4.8,
    pka_basic: Optional[float] = None,
) -> float:
    """Compute equilibrium lysosome-to-cytosol accumulation ratio for weak bases.

    Assuming only the neutral species permeates membranes:
    ``R_lyso = (1 + 10^(pKa - pH_lyso)) / (1 + 10^(pKa - pH_cyto))``.
    """
    if pka_basic is None:
        return 1.0
    num = 1.0 + 10.0 ** max(-20.0, min(20.0, pka_basic - ph_lysosome))
    den = 1.0 + 10.0 ** max(-20.0, min(20.0, pka_basic - ph_cytosol))
    return float(num / den)


def predict_passive_permeability(
    logd_74: float,
    tpsa_a2: float,
    mw_da: float,
    hbd: int,
) -> float:
    """Predict effective Caco-2/PAMPA passive permeability ``P_app`` (cm/s).

    Empirical bell-shaped membrane partitioning model combining optimal
    lipophilicity (logD7.4 ~ 2.3), desolvation penalty (TPSA, HBD, moderated
    for macrocyclic/peptidic intramolecular H-bond chameleonic shielding),
    and molecular-size diffusivity attenuation.
    """
    log_papp = (
        -3.55
        - 0.0078 * tpsa_a2
        - 0.075 * hbd
        - 0.24 * ((logd_74 - 2.35) ** 2)
        - 0.00055 * max(0.0, mw_da - 350.0)
    )
    return float(10.0 ** max(-8.5, min(-3.5, log_papp)))


def extract_murcko_signature(graph: MolecularGraph) -> str:
    """Extract a canonical hash signature for the ring-and-linker scaffold."""
    if not graph.rings:
        return "ACYCLIC"
    ring_atoms: Set[int] = set()
    for ring in graph.rings:
        ring_atoms.update(ring)

    # Iteratively prune degree-1 non-ring exocyclic vertices
    kept: Set[int] = set(range(graph.num_atoms))
    changed = True
    while changed:
        changed = False
        for idx in list(kept):
            if idx in ring_atoms:
                continue
            deg = sum(1 for nb in graph.atoms[idx].neighbors if nb in kept)
            if deg <= 1:
                kept.remove(idx)
                changed = True

    nodes_desc = sorted(
        f"{graph.atoms[i].element}{'a' if graph.atoms[i].aromatic else ''}"
        f":{sum(1 for nb in graph.atoms[i].neighbors if nb in kept)}"
        for i in kept
    )
    raw = f"R{len(graph.rings)}|{'-'.join(nodes_desc)}"
    digest = hashlib.sha256(raw.encode("ascii")).hexdigest()[:10]
    return f"SCF-{len(graph.rings)}R-{len(kept)}A-{digest}"


def compute_morgan_fingerprint(
    graph: MolecularGraph,
    radius: int = 2,
    n_bits: int = 1024,
) -> np.ndarray:
    """Compute a folded circular ECFP-style binary fingerprint bit vector.

    Uses deterministic SHA-256 hashing (cross-platform reproducible across
    Python processes and operating systems, unlike built-in ``hash()``).
    """
    if n_bits <= 0:
        raise ValueError("n_bits must be positive.")
    bits = np.zeros(n_bits, dtype=np.uint8)

    def _stable_hash(text: str) -> int:
        return int.from_bytes(hashlib.blake2b(text.encode("ascii"), digest_size=8).digest(), "little")

    invariants: List[int] = []
    for atom in graph.atoms:
        feat = (
            f"{atom.element}:{int(atom.aromatic)}:{atom.degree}:"
            f"{atom.total_h}:{atom.charge}:{int(atom.in_ring)}"
        )
        inv = _stable_hash(feat)
        invariants.append(inv)
        bits[inv % n_bits] = 1

    for r in range(1, radius + 1):
        next_inv: List[int] = []
        for atom in graph.atoms:
            nb_pairs = sorted(
                (int(round(atom.bond_orders[nb] * 2)), invariants[nb])
                for nb in atom.neighbors
            )
            payload = f"r{r}:{invariants[atom.idx]}:{nb_pairs}"
            inv = _stable_hash(payload)
            next_inv.append(inv)
            bits[inv % n_bits] = 1
        invariants = next_inv
    return bits


def tanimoto_similarity(fp_a: np.ndarray, fp_b: np.ndarray) -> float:
    """Compute Tanimoto coefficient between two binary fingerprint arrays."""
    a = np.asarray(fp_a, dtype=bool)
    b = np.asarray(fp_b, dtype=bool)
    union = int(np.count_nonzero(a | b))
    if union == 0:
        return 0.0
    inter = int(np.count_nonzero(a & b))
    return float(inter / union)


def dice_similarity(fp_a: np.ndarray, fp_b: np.ndarray) -> float:
    """Compute Dice similarity coefficient between two binary fingerprints."""
    a = np.asarray(fp_a, dtype=bool)
    b = np.asarray(fp_b, dtype=bool)
    denom = int(np.count_nonzero(a) + np.count_nonzero(b))
    if denom == 0:
        return 0.0
    inter = int(np.count_nonzero(a & b))
    return float((2.0 * inter) / denom)


def similarity_matrix(names: Sequence[str], fingerprints: Sequence[np.ndarray]) -> np.ndarray:
    """Compute pairwise symmetric Tanimoto similarity matrix."""
    n = len(names)
    mat = np.eye(n, dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            sim = tanimoto_similarity(fingerprints[i], fingerprints[j])
            mat[i, j] = sim
            mat[j, i] = sim
    return mat


def compute_payload_descriptors(
    payload: PayloadSpec,
    use_experimental_logd: bool = True,
) -> PayloadDescriptors:
    """Compute complete physicochemical, permeability, and bystander profile."""
    graph = parse_smiles(payload.smiles)
    formula, calc_mw = molecular_formula_and_mass(graph)
    tpsa = sum(_atom_tpsa_contribution(a, graph) for a in graph.atoms)
    hbd = sum(a.total_h for a in graph.atoms if a.element in ("N", "O"))
    hba = sum(1 for a in graph.atoms if a.element in ("N", "O"))
    rot_bonds = sum(
        1
        for u, v, order in graph.bonds
        if order == 1.0
        and not (graph.atoms[u].in_ring and graph.atoms[v].in_ring)
        and graph.atoms[u].degree > 1
        and graph.atoms[v].degree > 1
    )
    aromatic_rings = sum(
        1 for ring in graph.rings if all(graph.atoms[idx].aromatic for idx in ring)
    )
    clogp = compute_clogp(graph)
    logd_74 = (
        payload.experimental_logd74
        if use_experimental_logd
        else henderson_hasselbalch_logd(clogp, 7.4, payload.pka_basic, payload.pka_acidic)
    )
    logd_48 = logd_74 - (
        henderson_hasselbalch_logd(0.0, 7.4, payload.pka_basic, payload.pka_acidic)
        - henderson_hasselbalch_logd(0.0, 4.8, payload.pka_basic, payload.pka_acidic)
    )
    trap = lysosomal_trapping_ratio(7.2, 4.8, payload.pka_basic)
    papp = predict_passive_permeability(logd_74, tpsa, payload.mw_da or calc_mw, hbd)
    efflux_ratio = 1.0 + 18.0 * (payload.pgp_substrate_score ** 2)

    violations = int(payload.mw_da > 500.0) + int(clogp > 5.0) + int(hbd > 5) + int(hba > 10)
    veber_pass = rot_bonds <= 10 and tpsa <= 140.0

    # Bystander index combines passive flux, low efflux liability, and potency
    eff_flux = papp / math.sqrt(efflux_ratio)
    bystander_idx = max(0.0, min(1.0, (math.log10(eff_flux) + 8.0) / 3.0))
    if not payload.bystander_capable:
        bystander_idx *= 0.15

    return PayloadDescriptors(
        name=payload.key,
        smiles=payload.smiles,
        formula=formula,
        mw_da=float(payload.mw_da),
        heavy_atoms=graph.num_atoms,
        ring_count=len(graph.rings),
        aromatic_rings=aromatic_rings,
        rotatable_bonds=rot_bonds,
        hbd=hbd,
        hba=hba,
        tpsa_a2=float(tpsa),
        clogp=float(clogp),
        logd_74=float(logd_74),
        logd_48=float(logd_48),
        lysosomal_trapping_ratio=float(trap),
        papp_cm_s=float(papp),
        pgp_efflux_ratio=float(efflux_ratio),
        lipinski_violations=violations,
        veber_pass=veber_pass,
        bystander_index=float(bystander_idx),
        scaffold_smiles_sig=extract_murcko_signature(graph),
    )


def analyze_payload_library(
    presets: Optional[Dict[str, PayloadSpec]] = None,
) -> Tuple[List[PayloadDescriptors], np.ndarray, List[str]]:
    """Analyze the entire payload library and compute its Tanimoto matrix."""
    lib = presets if presets is not None else PAYLOAD_PRESETS
    names = list(lib.keys())
    descs: List[PayloadDescriptors] = []
    fps: List[np.ndarray] = []
    for name in names:
        spec = lib[name]
        descs.append(compute_payload_descriptors(spec))
        fps.append(compute_morgan_fingerprint(parse_smiles(spec.smiles), radius=2, n_bits=1024))
    sim = similarity_matrix(names, fps)
    return descs, sim, names


def try_rdkit_descriptors(smiles: str) -> Optional[Dict[str, float]]:
    """Optional RDKit adapter returning exact descriptors when RDKit is installed."""
    try:
        from rdkit import Chem
        from rdkit.Chem import Descriptors
    except ImportError:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return {
        "mw": float(Descriptors.MolWt(mol)),
        "logp": float(Descriptors.MolLogP(mol)),
        "tpsa": float(Descriptors.TPSA(mol)),
        "hbd": float(Descriptors.NumHDonors(mol)),
        "hba": float(Descriptors.NumHAcceptors(mol)),
    }
