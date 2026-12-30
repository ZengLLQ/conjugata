"""Conjugata: Antibody-drug conjugate biophysics and bioconjugation plant suite."""

from .analytics_deconv import (
    invert_uv_vis_dar,
    simulate_and_deconvolve_hic,
    simulate_and_deconvolve_lcms,
    simulate_sec_mals,
)
from .benchmarks import run_all_benchmarks
from .bystander_pde import BystanderConfig, simulate_bystander_pde
from .calibration import run_joint_calibration
from .conjugation_kinetics import ConjugationParams, simulate_conjugation
from .constants import ANTIBODY_PRESETS, LINKER_PRESETS, PAYLOAD_PRESETS
from .isa88_batch import (
    ElectronicBatchRecord,
    ISA88BatchController,
    generate_dscsa_serials,
    reconcile_lot_mass_balance,
)
from .linker_stability import (
    predict_arrhenius_shelf_life,
    simulate_lysosomal_release,
    simulate_plasma_stability,
)
from .mab_biophysics import profile_antibody
from .optimization import run_global_sensitivity, run_nsga2_qbd
from .pat_spc import fit_nipals_pca, fit_pls1, project_pca_sample
from .pbpk_pd import PBPKConfig, simulate_pbpk_pd
from .plant_twin import PlantConfig, simulate_bioconjugation_plant
from .plc_runtime import DEFAULT_CONJUGATION_ST, PLCRuntime, compile_st, verify_safety_interlocks
from .smiles_graph import analyze_payload_library, compute_payload_descriptors, parse_smiles
from .stochastic_ssa import SSAConfig, simulate_cohort_ssa
from .workflows import run_conjugation_and_analytics, run_plant_plc_gmp_workflow

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "ANTIBODY_PRESETS",
    "LINKER_PRESETS",
    "PAYLOAD_PRESETS",
    "DEFAULT_CONJUGATION_ST",
    "BystanderConfig",
    "ConjugationParams",
    "PBPKConfig",
    "PlantConfig",
    "SSAConfig",
    "ElectronicBatchRecord",
    "ISA88BatchController",
    "PLCRuntime",
    "analyze_payload_library",
    "compile_st",
    "compute_payload_descriptors",
    "fit_nipals_pca",
    "fit_pls1",
    "generate_dscsa_serials",
    "invert_uv_vis_dar",
    "parse_smiles",
    "predict_arrhenius_shelf_life",
    "profile_antibody",
    "project_pca_sample",
    "reconcile_lot_mass_balance",
    "run_all_benchmarks",
    "run_conjugation_and_analytics",
    "run_global_sensitivity",
    "run_joint_calibration",
    "run_nsga2_qbd",
    "run_plant_plc_gmp_workflow",
    "simulate_and_deconvolve_hic",
    "simulate_and_deconvolve_lcms",
    "simulate_bioconjugation_plant",
    "simulate_bystander_pde",
    "simulate_cohort_ssa",
    "simulate_conjugation",
    "simulate_lysosomal_release",
    "simulate_pbpk_pd",
    "simulate_plasma_stability",
    "simulate_sec_mals",
    "verify_safety_interlocks",
]
