"""Physical constants, clinical antibody scaffolds, linkers, and payloads.

All constants use explicit physical units documented inline. Preset records
represent literature-grounded biophysical parameter ranges for major clinical
antibody-drug conjugate (ADC) chemotypes (auristatins, camptothecins,
maytansinoids, pyrrolobenzodiazepine dimers, calicheamicin, and eribulin)
and representative IgG1/IgG2/IgG4 monoclonal antibody frameworks.

Notes
-----
Preset sequences are synthetic representative IgG Fab/Fc segments bearing
realistic amino-acid compositions, interchain disulfides, and sequence
liability motifs for computational simulation rather than proprietary
commercial sequence disclosures.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

# Universal physical constants (SI / biophysical units)
GAS_CONSTANT_J_MOL_K: float = 8.314462618
GAS_CONSTANT_KCAL_MOL_K: float = 1.987204258e-3
FARADAY_C_MOL: float = 96485.33212
AVOGADRO_MOL: float = 6.02214076e23
STANDARD_TEMP_K: float = 298.15
BODY_TEMP_K: float = 310.15


def trapezoid_integral(y: np.ndarray, x: np.ndarray) -> float:
    """Integrate ``y(x)`` via composite trapezoidal rule across NumPy 1.x/2.x."""
    fn = getattr(np, "trapezoid", None)
    if fn is None:
        fn = getattr(np, "trapz")
    return float(fn(y, x))


# Amino-acid residue biophysical tables
AA_MONO_MASS_DA: Dict[str, float] = {
    "A": 71.03711, "R": 156.10111, "N": 114.04293, "D": 115.02694,
    "C": 103.00919, "E": 129.04259, "Q": 128.05858, "G": 57.02146,
    "H": 137.05891, "I": 113.08406, "L": 113.08406, "K": 128.09496,
    "M": 131.04049, "F": 147.06841, "P": 97.05276, "S": 87.03203,
    "T": 101.04768, "W": 186.07931, "Y": 163.06333, "V": 99.06841,
}

AA_AVG_MASS_DA: Dict[str, float] = {
    "A": 71.0788, "R": 156.1875, "N": 114.1038, "D": 115.0886,
    "C": 103.1388, "E": 129.1155, "Q": 128.1307, "G": 57.0519,
    "H": 137.1411, "I": 113.1594, "L": 113.1594, "K": 128.1741,
    "M": 131.1926, "F": 147.1766, "P": 97.1167, "S": 87.0782,
    "T": 101.1051, "W": 186.2132, "Y": 163.1760, "V": 99.1326,
}

# EMBOSS / Bjellqvist-style pKa values for Henderson-Hasselbalch titration
AA_PKA_SIDECHAIN: Dict[str, Tuple[float, int]] = {
    "D": (3.86, -1),
    "E": (4.25, -1),
    "C": (8.33, -1),
    "Y": (10.07, -1),
    "H": (6.00, +1),
    "K": (10.53, +1),
    "R": (12.48, +1),
}
N_TERM_PKA: float = 9.69
C_TERM_PKA: float = 2.34

# Kyte-Doolittle hydropathy index (more positive = more hydrophobic)
KYTE_DOOLITTLE: Dict[str, float] = {
    "I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5,
    "M": 1.9, "A": 1.8, "G": -0.4, "T": -0.7, "S": -0.8,
    "W": -0.9, "Y": -1.3, "P": -1.6, "H": -3.2, "E": -3.5,
    "Q": -3.5, "D": -3.5, "N": -3.5, "K": -3.9, "R": -4.5,
}

# Eisenberg consensus normalized hydrophobicity scale (SAP proxy)
EISENBERG_HYDRO: Dict[str, float] = {
    "I": 1.38, "F": 1.19, "V": 1.08, "L": 1.06, "W": 0.81,
    "M": 0.64, "A": 0.62, "G": 0.48, "C": 0.29, "Y": 0.26,
    "P": 0.12, "T": -0.05, "S": -0.18, "H": -0.40, "E": -0.74,
    "N": -0.78, "Q": -0.85, "D": -0.90, "K": -1.50, "R": -2.53,
}

# Atomic weights (average IUPAC) and Crippen-style fragment logP approximations
ATOMIC_MASS_DA: Dict[str, float] = {
    "H": 1.00794, "C": 12.0107, "N": 14.0067, "O": 15.9994,
    "F": 18.9984, "P": 30.9738, "S": 32.065, "Cl": 35.453,
    "Br": 79.904, "I": 126.9045, "B": 10.811, "Si": 28.0855,
}

DEFAULT_VALENCE: Dict[str, Tuple[int, ...]] = {
    "H": (1,), "C": (4,), "N": (3, 5), "O": (2,),
    "F": (1,), "P": (3, 5), "S": (2, 4, 6), "Cl": (1,),
    "Br": (1,), "I": (1,), "B": (3,), "Si": (4,),
}

# Simplified atomic Wildman-Crippen lipophilicity contributions (aliphatic/aromatic)
ATOMIC_LOGP: Dict[str, float] = {
    "C": 0.144, "c": 0.158, "N": -0.520, "n": -0.340,
    "O": -0.289, "o": 0.155, "S": 0.648, "s": 0.623,
    "F": 0.412, "Cl": 0.690, "Br": 0.846, "I": 1.085,
    "P": 0.861, "H": 0.123, "B": 0.0, "Si": 0.60,
}

# Representative IgG antibody scaffold descriptor


@dataclass(frozen=True)
class AntibodySpec:
    """Biophysical specification for a monoclonal antibody scaffold.

    Attributes
    ----------
    key : str
        Registry key.
    name : str
        Human-readable label.
    isotype : str
        IgG subclass (``"IgG1"``, ``"IgG2"``, or ``"IgG4"``).
    target_antigen : str
        Tumor-associated surface antigen name.
    mw_kda : float
        Intact glycosylated antibody molecular weight (kDa).
    ext_280_m_cm : float
        Molar extinction coefficient at 280 nm (M^-1 cm^-1).
    ext_248_m_cm : float
        Molar extinction coefficient at 248 nm (M^-1 cm^-1).
    interchain_disulfides : int
        Number of solvent-accessible interchain disulfide bonds.
    surface_lysines : int
        Approximate solvent-exposed lysine residues per intact mAb.
    kd_nm : float
        Equilibrium dissociation constant for antigen binding (nM).
    k_on_m_s : float
        Association rate constant (M^-1 s^-1).
    k_int_hr : float
        Receptor-mediated internalization rate constant (h^-1).
    fcrn_salvage : float
        Endosomal FcRn salvage efficiency fraction (0 to 1).
    ag_density_per_cell : float
        Typical antigen copy number on Ag+ tumor cells.
    hc_variable_seq : str
        Representative heavy-chain variable + hinge sequence fragment.
    lc_variable_seq : str
        Representative light-chain variable sequence fragment.
    """

    key: str
    name: str
    isotype: str
    target_antigen: str
    mw_kda: float
    ext_280_m_cm: float
    ext_248_m_cm: float
    interchain_disulfides: int
    surface_lysines: int
    kd_nm: float
    k_on_m_s: float
    k_int_hr: float
    fcrn_salvage: float
    ag_density_per_cell: float
    hc_variable_seq: str
    lc_variable_seq: str


@dataclass(frozen=True)
class LinkerSpec:
    """Kinetic and stability specification for an ADC chemical linker."""

    key: str
    name: str
    chemistry: str  # "cysteine", "lysine", or "site_specific"
    cleavage_mode: str  # "cathepsin", "acid_carbonate", "disulfide", "noncleavable", "hydrazone"
    mw_da: float
    ext_280_m_cm: float
    ext_248_m_cm: float
    hydrophobicity_delta: float
    k_cat_hr: float  # Lysosomal cleavage rate scale (h^-1)
    km_um: float  # Effective enzyme Michaelis constant (uM)
    pabc_elim_hr: float  # Self-immolative 1,6-elimination rate (h^-1)
    k_retro_michael_hr: float  # Plasma thiol-exchange deconjugation rate (h^-1)
    k_ring_open_hr: float  # Succinimide hydrolysis stabilization rate (h^-1)
    plasma_hyd_hr: float  # Non-enzymatic hydrolysis rate at pH 7.4 (h^-1)
    endosome_hyd_hr: float  # Hydrolysis rate at pH 6.2 (h^-1)
    lysosome_hyd_hr: float  # Hydrolysis rate at pH 4.8 (h^-1)
    gsh_cleave_per_mm_hr: float  # Reductive cleavage second-order rate (mM^-1 h^-1)
    cleavable: bool
    has_maleimide: bool
    self_immolative: bool


@dataclass(frozen=True)
class PayloadSpec:
    """Physicochemical and cytotoxicity specification for a cytotoxic payload."""

    key: str
    name: str
    chemotype: str
    mechanism: str
    smiles: str
    mw_da: float
    pka_basic: float | None
    pka_acidic: float | None
    ext_280_m_cm: float
    ext_248_m_cm: float
    ic50_nm: float  # Free-payload cellular IC50 (nM)
    pgp_substrate_score: float  # 0 (non-substrate) to 1 (strong efflux)
    experimental_logd74: float
    target_potency_hill: float
    max_kill_hr: float
    dna_damage_mode: bool
    bystander_capable: bool


ANTIBODY_PRESETS: Dict[str, AntibodySpec] = {
    "trastuzumab": AntibodySpec(
        key="trastuzumab",
        name="Trastuzumab-class IgG1",
        isotype="IgG1",
        target_antigen="HER2",
        mw_kda=148.0,
        ext_280_m_cm=218000.0,
        ext_248_m_cm=112000.0,
        interchain_disulfides=4,
        surface_lysines=40,
        kd_nm=0.5,
        k_on_m_s=3.2e5,
        k_int_hr=0.11,
        fcrn_salvage=0.92,
        ag_density_per_cell=1.5e6,
        hc_variable_seq=(
            "EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKG"
            "RFTISADTSKNTAYLQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTLVTVSSASTKGPSVFPLA"
            "PSSKSTSGGTAALGCLVKDYFPEPVTVSWNSGALTSGVHTFPAVLQSSGLYSLSSVVTVPSSSLGT"
            "QTYICNVNHKPSNTKVDKKVEPKSCDKTHTCPPCPAPELLGGPSVFLFPPKPKDTLMISRTPEVTC"
        ),
        lc_variable_seq=(
            "DIQMTQSPSSLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPSRFSGSR"
            "SGTDFTLTISSLQPEDFATYYCQQHYTTPPTFGQGTKVEIKRTVAAPSVFIFPPSDEQLKSGTASV"
            "VCLLNNFYPREAKVQWKVDNALQSGNSQESVTEQDSKDSTYSLSSTLTLSKADYEKHKVYACEVTH"
        ),
    ),
    "brentuximab": AntibodySpec(
        key="brentuximab",
        name="Brentuximab-class IgG1",
        isotype="IgG1",
        target_antigen="CD30",
        mw_kda=147.2,
        ext_280_m_cm=221000.0,
        ext_248_m_cm=116000.0,
        interchain_disulfides=4,
        surface_lysines=38,
        kd_nm=1.8,
        k_on_m_s=1.9e5,
        k_int_hr=0.19,
        fcrn_salvage=0.90,
        ag_density_per_cell=3.5e5,
        hc_variable_seq=(
            "QIQLQQSGPEVVKPGASVKISCKASGYTFTDYYITWVKQKPGQGLEWIGWIYPGSGNTKYNEKFKG"
            "KATLTVDTSSSTAFMQLSSLTSEDTAVYFCANYGNYWFAYWGQGTQVTVSAASTKGPSVFPLAPSS"
            "EPKSCDKTHTCPPCPAPELLGGPSVFLFPPKPKDTLMISRTPEVTCVVVDVSHEDPEVKFNWYVDG"
        ),
        lc_variable_seq=(
            "DIVLTQSPASLAVSLGQRATISCKASQSVDFDGDSYMNWYQQKPGQPPKVLIYAASNLESGIPARF"
            "SGSGSGTDFTLNIHPVEEEDAATYYCQQSNEDPWTFGGGTKLEIKRTVAAPSVFIFPPSDEQLKSG"
        ),
    ),
    "sacituzumab": AntibodySpec(
        key="sacituzumab",
        name="Sacituzumab-class IgG1",
        isotype="IgG1",
        target_antigen="TROP2",
        mw_kda=148.5,
        ext_280_m_cm=223500.0,
        ext_248_m_cm=119000.0,
        interchain_disulfides=4,
        surface_lysines=42,
        kd_nm=0.8,
        k_on_m_s=2.6e5,
        k_int_hr=0.22,
        fcrn_salvage=0.89,
        ag_density_per_cell=6.0e5,
        hc_variable_seq=(
            "QVQLQQSGSELKKPGASVKVSCKASGYTFTNYGMNWVKQAPGQGLKWMGWINTYTGEPTYTDDFKG"
            "RFAFSLDTSVSTAYLQISSLKADDTAVYFCARGGFGSSYWYFDVWGQGSLVTVSSASTKGPSVFPL"
            "EPKSCDKTHTCPPCPAPELLGGPSVFLFPPKPKDTLMISRTPEVTCVVVDVSHEDPEVKFNWYVDG"
        ),
        lc_variable_seq=(
            "DIQLTQSPSSLSASVGDRVSITCKASQDVSIAVAWYQQKPGKAPKLLIYSASYRYTGVPDRFSGSG"
            "SGTDFTLTISSLQPEDFAVYYCQQHYITPLTFGAGTKVEIKRTVAAPSVFIFPPSDEQLKSGTASV"
        ),
    ),
    "enfortumab": AntibodySpec(
        key="enfortumab",
        name="Enfortumab-class IgG1",
        isotype="IgG1",
        target_antigen="NECTIN4",
        mw_kda=147.8,
        ext_280_m_cm=215000.0,
        ext_248_m_cm=110000.0,
        interchain_disulfides=4,
        surface_lysines=39,
        kd_nm=1.1,
        k_on_m_s=2.2e5,
        k_int_hr=0.16,
        fcrn_salvage=0.91,
        ag_density_per_cell=4.2e5,
        hc_variable_seq=(
            "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYNMNWVRQAPGKGLEWVSYISSSSSTIYYADSVKG"
            "RFTISRDNAKNSLSLQMNSLRDEDTAVYYCARAYYYGMDVWGQGTTVTVSSASTKGPSVFPLAPSS"
            "EPKSCDKTHTCPPCPAPELLGGPSVFLFPPKPKDTLMISRTPEVTCVVVDVSHEDPEVKFNWYVDG"
        ),
        lc_variable_seq=(
            "DIQMTQSPSSVSASVGDRVTITCRASQGISGWLAWYQQKPGKAPKFLIYAASTLQSGVPSRFSGSG"
            "SGTDFTLTISSLQPEDFATYYCQQANSFPPTFGGGTKVEIKRTVAAPSVFIFPPSDEQLKSGTASV"
        ),
    ),
    "thiomab_igg1": AntibodySpec(
        key="thiomab_igg1",
        name="Engineered Thiomab IgG1 (2-site)",
        isotype="IgG1",
        target_antigen="HER2",
        mw_kda=148.1,
        ext_280_m_cm=218000.0,
        ext_248_m_cm=112000.0,
        interchain_disulfides=2,
        surface_lysines=40,
        kd_nm=0.6,
        k_on_m_s=3.0e5,
        k_int_hr=0.12,
        fcrn_salvage=0.94,
        ag_density_per_cell=1.5e6,
        hc_variable_seq=(
            "EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKG"
            "RFTISADTSKNTAYLQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTLVTVSSASTKGPSVFPLA"
            "PSSKSTSGGTAALGCLVKDYFPEPVTVSWNSGALTSGVHTFPAVLQSSGLYSLSSVVTVPSSCLGT"
        ),
        lc_variable_seq=(
            "DIQMTQSPSSLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPSRFSGSR"
            "SGTDFTLTISSLQPEDFATYYCQQHYTTPPTFGQGTKVEIKRTVAAPSVFIFPPSDEQLKSGTASV"
        ),
    ),
}


LINKER_PRESETS: Dict[str, LinkerSpec] = {
    "mc_vc_pabc": LinkerSpec(
        key="mc_vc_pabc",
        name="Maleimidocaproyl-Val-Cit-PABC",
        chemistry="cysteine",
        cleavage_mode="cathepsin",
        mw_da=598.7,
        ext_280_m_cm=4200.0,
        ext_248_m_cm=15400.0,
        hydrophobicity_delta=0.78,
        k_cat_hr=0.45,
        km_um=14.0,
        pabc_elim_hr=3.8,
        k_retro_michael_hr=0.0042,
        k_ring_open_hr=0.0018,
        plasma_hyd_hr=0.00025,
        endosome_hyd_hr=0.0006,
        lysosome_hyd_hr=0.0018,
        gsh_cleave_per_mm_hr=0.0,
        cleavable=True,
        has_maleimide=True,
        self_immolative=True,
    ),
    "mc_ggfg": LinkerSpec(
        key="mc_ggfg",
        name="Maleimidocaproyl-GGFG-aminal",
        chemistry="cysteine",
        cleavage_mode="cathepsin",
        mw_da=540.6,
        ext_280_m_cm=1800.0,
        ext_248_m_cm=9600.0,
        hydrophobicity_delta=0.42,
        k_cat_hr=0.38,
        km_um=18.5,
        pabc_elim_hr=6.0,
        k_retro_michael_hr=0.0022,
        k_ring_open_hr=0.0028,
        plasma_hyd_hr=0.00018,
        endosome_hyd_hr=0.0004,
        lysosome_hyd_hr=0.0012,
        gsh_cleave_per_mm_hr=0.0,
        cleavable=True,
        has_maleimide=True,
        self_immolative=True,
    ),
    "cl2a_carbonate": LinkerSpec(
        key="cl2a_carbonate",
        name="CL2A-PEG8-pH-sensitive-carbonate",
        chemistry="cysteine",
        cleavage_mode="acid_carbonate",
        mw_da=1086.2,
        ext_280_m_cm=1200.0,
        ext_248_m_cm=6400.0,
        hydrophobicity_delta=0.22,
        k_cat_hr=0.08,
        km_um=40.0,
        pabc_elim_hr=4.2,
        k_retro_michael_hr=0.0031,
        k_ring_open_hr=0.0020,
        plasma_hyd_hr=0.0195,
        endosome_hyd_hr=0.0680,
        lysosome_hyd_hr=0.2400,
        gsh_cleave_per_mm_hr=0.0,
        cleavable=True,
        has_maleimide=True,
        self_immolative=True,
    ),
    "smcc_noncleavable": LinkerSpec(
        key="smcc_noncleavable",
        name="MCC/SMCC Non-Cleavable Thioether",
        chemistry="lysine",
        cleavage_mode="noncleavable",
        mw_da=219.2,
        ext_280_m_cm=520.0,
        ext_248_m_cm=1200.0,
        hydrophobicity_delta=0.35,
        k_cat_hr=0.028,
        km_um=55.0,
        pabc_elim_hr=10.0,
        k_retro_michael_hr=0.0005,
        k_ring_open_hr=0.0010,
        plasma_hyd_hr=0.00010,
        endosome_hyd_hr=0.00015,
        lysosome_hyd_hr=0.00030,
        gsh_cleave_per_mm_hr=0.0,
        cleavable=False,
        has_maleimide=False,
        self_immolative=False,
    ),
    "spdb_disulfide": LinkerSpec(
        key="spdb_disulfide",
        name="SPDB Hindered Disulfide",
        chemistry="lysine",
        cleavage_mode="disulfide",
        mw_da=326.5,
        ext_280_m_cm=940.0,
        ext_248_m_cm=4800.0,
        hydrophobicity_delta=0.46,
        k_cat_hr=0.04,
        km_um=30.0,
        pabc_elim_hr=8.0,
        k_retro_michael_hr=0.0011,
        k_ring_open_hr=0.0,
        plasma_hyd_hr=0.0002,
        endosome_hyd_hr=0.0005,
        lysosome_hyd_hr=0.0010,
        gsh_cleave_per_mm_hr=0.055,
        cleavable=True,
        has_maleimide=False,
        self_immolative=False,
    ),
    "mdpr_ringopen": LinkerSpec(
        key="mdpr_ringopen",
        name="mDPR Self-Hydrolyzing Maleimide-Val-Cit",
        chemistry="site_specific",
        cleavage_mode="cathepsin",
        mw_da=626.7,
        ext_280_m_cm=3900.0,
        ext_248_m_cm=14900.0,
        hydrophobicity_delta=0.38,
        k_cat_hr=0.42,
        km_um=15.0,
        pabc_elim_hr=4.0,
        k_retro_michael_hr=0.0006,
        k_ring_open_hr=0.0450,
        plasma_hyd_hr=0.00012,
        endosome_hyd_hr=0.0004,
        lysosome_hyd_hr=0.0014,
        gsh_cleave_per_mm_hr=0.0,
        cleavable=True,
        has_maleimide=True,
        self_immolative=True,
    ),
    "acbut_hydrazone": LinkerSpec(
        key="acbut_hydrazone",
        name="AcBut Acid-Labile Hydrazone",
        chemistry="lysine",
        cleavage_mode="hydrazone",
        mw_da=318.4,
        ext_280_m_cm=2100.0,
        ext_248_m_cm=8200.0,
        hydrophobicity_delta=0.51,
        k_cat_hr=0.02,
        km_um=50.0,
        pabc_elim_hr=6.0,
        k_retro_michael_hr=0.0008,
        k_ring_open_hr=0.0,
        plasma_hyd_hr=0.0085,
        endosome_hyd_hr=0.0950,
        lysosome_hyd_hr=0.4800,
        gsh_cleave_per_mm_hr=0.0,
        cleavable=True,
        has_maleimide=False,
        self_immolative=False,
    ),
}


PAYLOAD_PRESETS: Dict[str, PayloadSpec] = {
    "mmae": PayloadSpec(
        key="mmae",
        name="Monomethyl auristatin E",
        chemotype="auristatin",
        mechanism="tubulin_inhibitor",
        smiles="CCC(C)C(C(CC(=O)N1CCCC1C(C(C)C(=O)NC(C)C(O)c2ccccc2)OC)OC)N(C)C(=O)C(C(C)C)NC(=O)C(C(C)C)NC",
        mw_da=717.98,
        pka_basic=8.2,
        pka_acidic=None,
        ext_280_m_cm=3800.0,
        ext_248_m_cm=23400.0,
        ic50_nm=0.45,
        pgp_substrate_score=0.72,
        experimental_logd74=2.25,
        target_potency_hill=1.8,
        max_kill_hr=0.082,
        dna_damage_mode=False,
        bystander_capable=True,
    ),
    "mmaf": PayloadSpec(
        key="mmaf",
        name="Monomethyl auristatin F",
        chemotype="auristatin",
        mechanism="tubulin_inhibitor",
        smiles="CCC(C)C(C(CC(=O)N1CCCC1C(C(C)C(=O)NC(Cc2ccccc2)C(=O)O)OC)OC)N(C)C(=O)C(C(C)C)NC(=O)C(C(C)C)NC",
        mw_da=731.96,
        pka_basic=8.1,
        pka_acidic=3.4,
        ext_280_m_cm=3600.0,
        ext_248_m_cm=22800.0,
        ic50_nm=18.0,
        pgp_substrate_score=0.58,
        experimental_logd74=-0.65,
        target_potency_hill=1.7,
        max_kill_hr=0.068,
        dna_damage_mode=False,
        bystander_capable=False,
    ),
    "dxd": PayloadSpec(
        key="dxd",
        name="Deruxtecan exatecan derivative (DXd)",
        chemotype="camptothecin",
        mechanism="topo1_inhibitor",
        smiles="CCC1(O)C(=O)OCC2=C1C=C3N(C2=O)CC4=C3N=C5C=CC(F)=C(C)C5=C4NC(=O)CO",
        mw_da=493.48,
        pka_basic=6.2,
        pka_acidic=None,
        ext_280_m_cm=11200.0,
        ext_248_m_cm=24500.0,
        ic50_nm=1.4,
        pgp_substrate_score=0.18,
        experimental_logd74=1.75,
        target_potency_hill=1.5,
        max_kill_hr=0.075,
        dna_damage_mode=True,
        bystander_capable=True,
    ),
    "sn38": PayloadSpec(
        key="sn38",
        name="7-Ethyl-10-hydroxycamptothecin (SN-38)",
        chemotype="camptothecin",
        mechanism="topo1_inhibitor",
        smiles="CCC1=C2CN3C(=O)C4=C(C=C3C2=NC5=CC=C(O)C=C51)C6(O)C(=O)OCC4=C6",
        mw_da=392.40,
        pka_basic=None,
        pka_acidic=9.2,
        ext_280_m_cm=16400.0,
        ext_248_m_cm=28200.0,
        ic50_nm=2.8,
        pgp_substrate_score=0.45,
        experimental_logd74=1.48,
        target_potency_hill=1.4,
        max_kill_hr=0.064,
        dna_damage_mode=True,
        bystander_capable=True,
    ),
    "dm1": PayloadSpec(
        key="dm1",
        name="Mertansine (DM1)",
        chemotype="maytansinoid",
        mechanism="tubulin_inhibitor",
        smiles="CC1C(O)CC(=O)NC2=CC(=C(Cl)C(=C2)OC)C=CC=C(C)CC3OC3C(C)C(OC(=O)C(C)N(C)C(=O)CCS)CC1",
        mw_da=738.30,
        pka_basic=7.1,
        pka_acidic=None,
        ext_280_m_cm=5700.0,
        ext_248_m_cm=26790.0,
        ic50_nm=0.65,
        pgp_substrate_score=0.68,
        experimental_logd74=2.10,
        target_potency_hill=1.9,
        max_kill_hr=0.078,
        dna_damage_mode=False,
        bystander_capable=False,
    ),
    "dm4": PayloadSpec(
        key="dm4",
        name="Ravtansine (DM4)",
        chemotype="maytansinoid",
        mechanism="tubulin_inhibitor",
        smiles="CC1C(O)CC(=O)NC2=CC(=C(Cl)C(=C2)OC)C=CC=C(C)CC3OC3C(C)C(OC(=O)C(C)N(C)C(=O)CC(C)(C)S)CC1",
        mw_da=780.38,
        pka_basic=7.2,
        pka_acidic=None,
        ext_280_m_cm=5500.0,
        ext_248_m_cm=25900.0,
        ic50_nm=0.52,
        pgp_substrate_score=0.54,
        experimental_logd74=2.65,
        target_potency_hill=1.9,
        max_kill_hr=0.080,
        dna_damage_mode=False,
        bystander_capable=True,
    ),
    "pbd_sg3199": PayloadSpec(
        key="pbd_sg3199",
        name="Pyrrolobenzodiazepine dimer (SG3199)",
        chemotype="pbd_dimer",
        mechanism="dna_crosslinker",
        smiles="COc1cc2N=CC3CC(=C)CN3C(=O)c2cc1OCCCCCc4cc5C(=O)N6CC(=C)CC6C=Nc5cc4OC",
        mw_da=584.66,
        pka_basic=6.8,
        pka_acidic=None,
        ext_280_m_cm=9400.0,
        ext_248_m_cm=31200.0,
        ic50_nm=0.04,
        pgp_substrate_score=0.29,
        experimental_logd74=3.15,
        target_potency_hill=2.2,
        max_kill_hr=0.095,
        dna_damage_mode=True,
        bystander_capable=True,
    ),
    "calicheamicin": PayloadSpec(
        key="calicheamicin",
        name="N-acetyl-gamma-calicheamicin derivative",
        chemotype="enediyne",
        mechanism="dna_cleaver",
        smiles="CCSC(=O)C1=CC(I)=C(OC)C(O)=C1OC2OC(C)C(OC)C(NO)C2OC3CC(=O)C#CC=CC#CC3",
        mw_da=693.56,
        pka_basic=6.5,
        pka_acidic=8.8,
        ext_280_m_cm=8200.0,
        ext_248_m_cm=22100.0,
        ic50_nm=0.08,
        pgp_substrate_score=0.61,
        experimental_logd74=2.45,
        target_potency_hill=2.0,
        max_kill_hr=0.090,
        dna_damage_mode=True,
        bystander_capable=True,
    ),
    "eribulin": PayloadSpec(
        key="eribulin",
        name="Eribulin mesylate-class macrolide",
        chemotype="halichondrin",
        mechanism="tubulin_inhibitor",
        smiles="CC1CC2OC(CC(=C)C2)CC3OC(C(C)O)CC4OC(CCC(=O)O4)C1O3",
        mw_da=729.90,
        pka_basic=8.9,
        pka_acidic=None,
        ext_280_m_cm=1100.0,
        ext_248_m_cm=4200.0,
        ic50_nm=0.90,
        pgp_substrate_score=0.84,
        experimental_logd74=0.72,
        target_potency_hill=1.8,
        max_kill_hr=0.072,
        dna_damage_mode=False,
        bystander_capable=True,
    ),
}
