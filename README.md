# Conjugata

[![CI](https://github.com/ZengLLQ/conjugata/actions/workflows/ci.yml/badge.svg)](https://github.com/ZengLLQ/conjugata/actions/workflows/ci.yml)
![Version](https://img.shields.io/badge/version-1.0.0-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Domain](https://img.shields.io/badge/domain-ADC%20Biophysics%20%26%20GMP%20Plant%20Control-purple)

Antibody-drug conjugate (ADC) biophysics, linker-payload design, tumor spheroid bystander transport, DAR-resolved PBPK/PD modeling, analytical HIC/LC-MS/SEC-MALS characterization, and contained OEB-5 bioconjugation plant control simulation.

---

## Table of Contents

1. [Executive Overview](#executive-overview)
2. [System Architecture](#system-architecture)
3. [Mathematical Foundations & Constitutive Equations](#mathematical-foundations--constitutive-equations)
4. [Subsystem Reference](#subsystem-reference)
5. [Installation](#installation)
6. [CLI Reference (9 Subcommands)](#cli-reference-9-subcommands)
7. [Quickstart SDK Walkthroughs](#quickstart-sdk-walkthroughs)
8. [Quantitative Verification Benchmarks](#quantitative-verification-benchmarks)
9. [Sample 7-Bit ASCII Terminal Outputs](#sample-7-bit-ascii-terminal-outputs)
10. [Standalone Example Workflows](#standalone-example-workflows)
11. [Assumptions, Scope & Limitations](#assumptions-scope--limitations)
12. [License](#license)

---

## Executive Overview

Modern antibody-drug conjugates bridge medicinal chemistry, protein engineering, tumor transport physics, quantitative pharmacology, orthogonal analytical release testing, and high-potency active pharmaceutical ingredient (HPAPI) containment manufacturing. **Conjugata** couples all six layers inside a single modular simulation stack with zero external binary toolkits required:

- **Cheminformatics & Linker-Payload Biophysics**: Pure-Python SMILES molecular graph parser, cycle-basis ring perception, Morgan circular fingerprints, Tanimoto/Dice similarity matrices, Bemis-Murcko scaffold signatures, Crippen-style $\log P$, Ertl-style TPSA, Henderson-Hasselbalch $\log D_{\text{pH}}$, weak-base lysosomal trapping, PAMPA permeability ($P_{\text{app}}$), and MDR1/P-gp efflux liability scoring across 9 clinical payload chemotypes (auristatins, camptothecins, maytansinoids, PBD dimers, enediynes, and macrolides).
- **Antibody Developability & Bioconjugation Kinetics**: Sequence-based Brent-method isoelectric point ($pI$), titration charge curves, Eisenberg hydrophobic patch (SAP) propensity, degradation motif detection, Beer-Lambert dual-wavelength matrices, and coupled ODEs for interchain cysteine (explicit 4-disulfide 15-state Fab-Fab vs hinge microstates), random lysine (steric negative cooperativity), and site-specific engineered cysteine (Thiomab) conjugation.
- **Linker Stability & Analytical Characterization**: Competing maleimide retro-Michael HSA-Cys34 deconjugation vs succinimide ring-opening hydrolysis, cathepsin B Michaelis-Menten + PABC 1,6-elimination, pH-dependent carbonate/hydrazone hydrolysis, GSH disulfide cleavage, Arrhenius/ICH Q1E shelf-life ($T_{90}$), plus forward simulation and inverse deconvolution for **HIC** (EMG + NNLS), **native intact-mass LC-MS** ($z=22\text{--}32$ glycoforms + Tikhonov-NNLS), **SEC-MALS** (Rayleigh-Zimm $M_w$), and **dual-wavelength UV-Vis**.
- **Tumor Bystander PDE, Whole-Body PBPK/PD & Stochastic SSA**: Conservative radial finite-volume Method-of-Lines PDE solver (spherical tumor spheroid and cylindrical Krogh capillary geometries) capturing the Wittrup/Thurber antigen binding-site barrier and $\text{Ag}^-$ bystander killing with sparse block-tridiagonal `BDF` integration; DAR-resolved whole-body PBPK (`D0/D2/D4/D6/D8` + FcRn salvage + TMDD + Friberg 5-compartment myelosuppression ANC + Simeoni tumor growth inhibition); and event-driven heterogeneous single-cell Gillespie SSA quantifying persister escape and Jensen's inequality gap.
- **OEB-5 Plant Twin, IEC 61131-3 PLC & GMP Data Integrity**: Continuous static-mixer reduction coil, exothermic conjugation tubular reactor, NAC quench mixer, closed-system UF/DF diafiltration skid, and negative-pressure isolator cascade ($\Delta P$ fault injection); full Structured Text lexer, recursive-descent AST compiler, static safety-interlock verifier, and deterministic `OB1` scan runtime (`TON`, `TOF`, `CTU`, anti-windup PID); ISA-88 hierarchical batch FSM; **FDA 21 CFR Part 11 / ALCOA+** SHA-256 hash-chained Merkle electronic batch record (EBR); DSCSA GS1-128 serialization; lot mass-balance reconciliation; and **PAT NIPALS PCA/PLS1** multivariate SPC (Hotelling $T^2$, SPE/$Q$, EWMA/CUSUM).
- **Calibration, QbD Optimization & Global Sensitivity**: Multi-start Trust-Region Reflective (`TRF`) joint inverse calibration with Fisher Information Matrix covariance and 1D Raue-style profile likelihood bounds; constrained 4-objective **NSGA-II** Pareto optimizer; **Morris** elementary effects; **Saltelli-Jansen Sobol** variance decomposition ($S_1$, $S_T$, interactions); and **ICH Q8** design-space Probability of Success (PoS).

---

## System Architecture

### Module Dependency Flow

```mermaid
flowchart TD
    C["constants.py & exceptions.py"] --> SG["smiles_graph.py"]
    C --> MB["mab_biophysics.py"]
    C --> CK["conjugation_kinetics.py"]
    C --> LS["linker_stability.py"]
    MB --> LS
    MB --> AD["analytics_deconv.py"]
    CK --> AD
    SG --> BP["bystander_pde.py"]
    C --> PK["pbpk_pd.py"]
    CK --> PK
    C --> SA["stochastic_ssa.py"]
    PT["plant_twin.py"] --> WF["workflows.py"]
    PL["plc_runtime.py"] --> WF
    IB["isa88_batch.py"] --> WF
    SP["pat_spc.py"] --> WF
    AD --> WF
    MB --> WF
    CK --> WF
    CA["calibration.py"] --> BM["benchmarks.py"]
    OP["optimization.py"] --> BM
    BP --> BM
    PK --> BM
    SA --> BM
    WF --> CL["cli.py"]
    VZ["visualizer.py"] --> CL
    BM --> CL
    CA --> CL
    OP --> CL
```

### Tumor Transport to Whole-Body Pharmacology Pipeline

```mermaid
flowchart LR
    SM["SMILES Payload Graph"] --> ADME["logD7.4 / Papp / Efflux"]
    AB["IgG1 Sequence"] --> CONJ["4-Disulfide 15-State ODE"]
    LN["Linker Kinetics"] --> CONJ
    CONJ --> HIC["HIC / LC-MS / SEC-MALS"]
    ADME --> PDE["Radial FVM Bystander PDE"]
    PDE --> BSB["Ag+ / Ag- Kill & Thiele BSB"]
    CONJ --> PBPK["DAR-Resolved PBPK (D0..D8)"]
    LN --> PBPK
    PBPK --> PD["Friberg ANC + Simeoni TGI"]
    PD --> TI["Therapeutic Index & Q3W Schedule"]
```

### OEB-5 Isolator Safety-Interlock & ISA-88 Control Loop

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> RUNNING : start_batch
    RUNNING --> COMPLETE : all_phases_ok
    RUNNING --> HOLDING : operator_hold
    HOLDING --> HELD
    HELD --> RESTARTING : resume
    RESTARTING --> RUNNING
    RUNNING --> ABORTING : PLC_ALARM_LATCH (ESTOP / DP_ISO > -25 Pa / Temp > 30 C / Quench < 2.5)
    ABORTING --> ABORTED : pumps_off_and_valves_closed
    COMPLETE --> RESETTING : batch_close
    ABORTED --> RESETTING : qa_release_reset
    RESETTING --> IDLE
```

---

## Mathematical Foundations & Constitutive Equations

### 1. Payload Ionization, Lysosomal Trapping & Passive Permeability

Henderson-Hasselbalch distribution coefficient for amphoteric or monoprotic payloads:

$$\log D(\text{pH}) = \log P - \log_{10}\!\left(1 + 10^{\text{p}K_{a,b} - \text{pH}} + 10^{\text{pH} - \text{p}K_{a,a}}\right)$$

Steady-state lysosome-to-cytosol trapping ratio for weakly basic payloads ($\text{pH}_{\text{lyso}} = 4.8$, $\text{pH}_{\text{cyto}} = 7.2$):

$$R_{\text{lyso}} = \frac{1 + 10^{\text{p}K_{a,b} - \text{pH}_{\text{lyso}}}}{1 + 10^{\text{p}K_{a,b} - \text{pH}_{\text{cyto}}}}$$

Effective membrane permeability incorporates lipophilic optimum, desolvation penalties (moderated for intramolecular H-bond chameleonic shielding), and molecular weight attenuation:

$$\log_{10} P_{\text{app}} = -3.55 - 0.0078\,\text{TPSA} - 0.075\,\text{HBD} - 0.24\,(\log D_{7.4} - 2.35)^2 - 0.00055\max(0, \text{MW} - 350)$$

### 2. Antibody Isoelectric Point & Aggregation Barrier Shift

Net electrostatic charge at arbitrary pH is solved by Brent root-finding ($q(\text{pI}) = 0$) over termini and titratable side chains (excluding disulfide-bonded cysteines unless reduced by TCEP):

$$q(\text{pH}) = \sum_{i \in \{N, H, K, R\}} \frac{n_i}{1 + 10^{\text{pH} - \text{p}K_{a,i}}} - \sum_{j \in \{C, D, E, Y, C_{\text{free}}\}} \frac{n_j}{1 + 10^{\text{p}K_{a,j} - \text{pH}}}$$

DAR-induced colloidal aggregation free-energy shift balances Debye-screened electrostatic repulsion against hydrophobic load:

$$\Delta\Delta G_{\text{agg}} = \frac{1.85\,|\text{pI} - \text{pH}|}{1 + 0.45\sqrt{I_{\text{mM}}}} - 0.62\,\overline{\text{DAR}}\,\bigl(\Delta h_{\text{linker}} + 0.32\max(0, \log D_{7.4})\bigr)$$

### 3. IgG1 Four-Disulfide Microstate Conjugation ODE

Every reduced/conjugated IgG1 species occupies a discrete microstate $(r_f, r_h, c_f, c_h)$ with $r_f + c_f \le 2$ (Fab-Fab pairs) and $r_h + c_h \le 2$ (hinge pairs), carrying $\text{DAR} = 2(c_f + c_h)$:

$$\frac{dC_{r_f,r_h,c_f,c_h}}{dt} = \text{reduction}(k_{\text{red,fab}}, k_{\text{red,h}}, [\text{TCEP}]) + \text{reox}(k_{\text{reox}}) + \text{alkylation}(k_{\text{conj}}, [DL])$$

Each alkylation step consumes 2 drug-linker equivalents (one per exposed thiol), conserving intact mAb mass identically ($\Delta M / M_0 < 10^{-12}$).

### 4. Plasma Retro-Michael Deconjugation vs Succinimide Ring Opening

Competing four-state plasma stability ODE over $[C_{\text{closed}}, C_{\text{open}}, \text{HSA-adduct}, P_{\text{free}}]$:

$$\frac{dC_{\text{closed}}}{dt} = -(k_{\text{open}} + k_{\text{retro}} + k_{\text{hyd}})\,C_{\text{closed}}, \qquad \frac{dC_{\text{open}}}{dt} = k_{\text{open}} C_{\text{closed}} - (0.04\,k_{\text{retro}} + k_{\text{hyd}})\,C_{\text{open}}$$

### 5. Analytical HIC EMG & Beer-Lambert Uncertainty Propagation

HIC elution peaks follow unit-area Exponentially Modified Gaussian (EMG) profiles resolved via bounded non-negative least squares (NNLS):

$$f(t; \mu, \sigma, \tau) = \frac{1}{2\tau}\exp\!\left(\frac{\sigma^2}{2\tau^2} - \frac{t - \mu}{\tau}\right)\operatorname{erfc}\!\left(\frac{\mu + \sigma^2/\tau - t}{\sqrt{2}\,\sigma}\right)$$

Dual-wavelength UV-Vis inversion propagates absorbance measurement noise $\sigma_A$ through $\mathbf{E} = l\begin{bmatrix}\varepsilon_{\text{mAb},280} & \varepsilon_{\text{drug},280}\\\varepsilon_{\text{mAb},248} & \varepsilon_{\text{drug},248}\end{bmatrix}$:

$$\operatorname{Cov}(\mathbf{c}) = \sigma_A^2\,\mathbf{E}^{-1}\mathbf{E}^{-T}, \qquad \sigma_{\text{DAR}}^2 = \nabla_{\mathbf{c}}\!\left(\frac{c_d}{c_m}\right)^T \operatorname{Cov}(\mathbf{c})\,\nabla_{\mathbf{c}}\!\left(\frac{c_d}{c_m}\right)$$

### 6. Conservative Radial Finite-Volume Bystander PDE

On spherical (spheroid) or cylindrical (Krogh capillary) shells with interfacial flux $J_{f} = -D A_f (C_f - C_{f-1})/\Delta r_f$:

$$\varepsilon \frac{\partial A}{\partial t} = \nabla\cdot(D_{\text{ADC}}\nabla A) - k_{\text{on}} A (Ag_{\text{free}}) + k_{\text{off}} B, \qquad \varepsilon \frac{\partial P}{\partial t} = \nabla\cdot(D_{\text{pay}}\nabla P) + \phi_{\text{efflux}}\,\text{DAR}\,k_{\text{rel}} I - k_{\text{wash}} P$$

$$\frac{\partial D_+}{\partial t} = k_{\max}\frac{C_+^n}{IC_{50,\text{eff}}^n + C_+^n}(1 - D_+), \qquad \frac{\partial D_-}{\partial t} = k_{\max}\frac{(\eta_{\text{up}} P)^n}{IC_{50,\text{eff}}^n + (\eta_{\text{up}} P)^n}(1 - D_-)$$

The Wittrup/Thurber binding-site barrier Thiele modulus diagnoses peripheral trapping:

$$\text{Th} = \sqrt{\frac{k_{\text{int}}\,Ag_{\text{total}}\,R^2}{D_{\text{ADC}}\,A_{\text{plasma}}}}$$

Exact sparse block-tridiagonal Jacobian sparsity (`scipy.sparse.csc_matrix`) reduces stiff `BDF` runtime by **>190x** relative to dense Jacobians.

### 7. DAR-Resolved PBPK, Friberg ANC & Simeoni TGI

Plasma ladder species $D_k \in \{0, 2, 4, 6, 8\}$ experience DAR-accelerated RES clearance $CL_k = CL_{\text{FcRn}}\exp(\alpha\,\gamma_{\text{hydro}}\,k)$ and sequential shedding $D_k \to D_{k-2}$. Bone-marrow stem proliferation follows the Friberg feedback loop:

$$\frac{d\,\text{Prol}}{dt} = k_{\text{tr}}\,\text{Prol}\,(1 - E_{\text{drug}})\left(\frac{\text{ANC}_0}{\text{Circ}}\right)^{\gamma} - k_{\text{tr}}\,\text{Prol}$$

### 8. Multivariate PAT SPC & Saltelli-Jansen Sobol Sensitivity

Hotelling's $T^2$ and Box/Nomikos-MacGregor $Q$-residual upper control limits:

$$T^2_{\text{UCL}} = \frac{k(n-1)(n+1)}{n(n-k)} F_{1-\alpha;\,k,\,n-k}, \qquad Q_{\text{UCL}} = g\,\chi^2_{1-\alpha;\,h}, \quad g = \frac{s_Q^2}{2\bar{Q}}, \; h = \frac{2\bar{Q}^2}{s_Q^2}$$

Jansen global sensitivity estimators over sample matrices $\mathbf{A}, \mathbf{B}, \mathbf{A}_B^{(j)}$:

$$S_{1,j} = 1 - \frac{\frac{1}{2N}\sum_i (f(\mathbf{B})_i - f(\mathbf{A}_B^{(j)})_i)^2}{\operatorname{Var}(Y)}, \qquad S_{T,j} = \frac{\frac{1}{2N}\sum_i (f(\mathbf{A})_i - f(\mathbf{A}_B^{(j)})_i)^2}{\operatorname{Var}(Y)}$$

---

## Subsystem Reference

| Module | Primary Symbols | Core Responsibility & Invariants |
| --- | --- | --- |
| `src/conjugata/constants.py` | `ANTIBODY_PRESETS`, `LINKER_PRESETS`, `PAYLOAD_PRESETS` | Physical constants, amino-acid $pK_a$/hydropathy scales, 5 IgG scaffolds, 7 linkers, 9 clinical payloads |
| `src/conjugata/exceptions.py` | `ConjugataError`, `InterlockFaultError`, `BatchIntegrityError` | Typed domain exceptions for chemistry, conservation, PLC, and GMP checks |
| `src/conjugata/smiles_graph.py` | `parse_smiles`, `compute_morgan_fingerprint`, `compute_payload_descriptors` | Pure-Python SMILES parser, cycle-basis rings, ECFP4/Tanimoto/Dice, $\log D$, $P_{\text{app}}$, efflux, optional RDKit adapter |
| `src/conjugata/mab_biophysics.py` | `profile_antibody`, `solve_isoelectric_point`, `beer_lambert_matrix` | Henderson-Hasselbalch titration, Brent $pI$, SAP patches, degradation motifs, $\Delta\Delta G_{\text{agg}}$ |
| `src/conjugata/conjugation_kinetics.py` | `simulate_cysteine_conjugation`, `simulate_lysine_conjugation`, `simulate_site_specific_conjugation` | 15-state IgG1 disulfide microstates, negative-cooperativity lysine, Thiomab 2-site kinetics; exact mAb mass balance |
| `src/conjugata/linker_stability.py` | `simulate_plasma_stability`, `simulate_lysosomal_release`, `predict_arrhenius_shelf_life` | Retro-Michael vs ring-opening hydrolysis, cathepsin/PABC, pH hydrolysis, GSH cleavage, ICH Q1E $T_{90}$ |
| `src/conjugata/analytics_deconv.py` | `simulate_and_deconvolve_hic`, `simulate_and_deconvolve_lcms`, `simulate_sec_mals`, `invert_uv_vis_dar` | HIC EMG+NNLS, LC-MS glycoform Tikhonov-NNLS, SEC-MALS Zimm $M_w$, UV-Vis error propagation |
| `src/conjugata/bystander_pde.py` | `simulate_bystander_pde`, `BystanderConfig` | Sparse block-tridiagonal `BDF` radial FVM spheroid/Krogh PDE; machine-precision internal flux conservation |
| `src/conjugata/pbpk_pd.py` | `simulate_pbpk_pd`, `compare_dosing_schedules` | DAR 0--8 PBPK, FcRn salvage, TMDD, Friberg ANC, Simeoni TGI, multi-cycle Q3W/Q2W/QW NCA metrics |
| `src/conjugata/stochastic_ssa.py` | `simulate_cohort_ssa`, `SSAConfig` | Event-driven heterogeneous Gillespie SSA with lognormal Ag density & deterministic Jensen gap |
| `src/conjugata/plant_twin.py` | `simulate_bioconjugation_plant`, `PlantConfig` | Static-mixer reduction coil, conjugation heat balance, quench, UF/DF washout, OEB-5 $\Delta P$ cascade |
| `src/conjugata/plc_runtime.py` | `lex_st`, `compile_st`, `verify_safety_interlocks`, `PLCRuntime`, `TON`, `TOF`, `CTU`, `AntiWindupPID` | IEC 61131-3 ST compiler, static interlock verifier, deterministic `OB1` scan runtime, embedded OEB-5 ST program |
| `src/conjugata/isa88_batch.py` | `ISA88BatchController`, `ElectronicBatchRecord`, `generate_dscsa_serials`, `reconcile_lot_mass_balance` | Legal ISA-88 FSM, SHA-256 Merkle ALCOA+ EBR, dual-witness e-signatures, GS1-128 check-digit serialization |
| `src/conjugata/pat_spc.py` | `fit_nipals_pca`, `fit_pls1`, `project_pca_sample`, `ewma_cusum_monitor` | NIPALS PCA/PLS1, Hotelling $T^2$ & SPE/$Q$ alarms, variable contributions, EWMA/CUSUM/Western Electric rules |
| `src/conjugata/calibration.py` | `run_joint_calibration`, `calibration_summary_dict` | Multi-start `TRF` log-space joint fitting, FIM condition check, 1D Raue profile-likelihood 95% CIs |
| `src/conjugata/optimization.py` | `run_nsga2_qbd`, `run_global_sensitivity`, `evaluate_adc_qbd` | Constrained 4-objective NSGA-II, Morris $\mu^*/\sigma$, Saltelli-Jansen Sobol $S_1/S_T$, ICH Q8 PoS |
| `src/conjugata/visualizer.py` | `render_dar_bars`, `render_hic_chromatogram`, `render_bystander_profile`, `render_pbpk_curves`, `render_oeb5_plc_diagram`, `render_spc_chart`, `render_sobol_bars` | Strict 7-bit ASCII terminal visualizers verified with `.encode("ascii")` |
| `src/conjugata/benchmarks.py` | `run_all_benchmarks`, `BenchmarkSuiteResult` | 10 quantitative end-to-end verification checks with JSON export |
| `src/conjugata/workflows.py` | `run_conjugation_and_analytics`, `run_plant_plc_gmp_workflow` | Integrated high-level orchestration pipelines |
| `src/conjugata/cli.py` | `build_parser`, `main` | 9-subcommand `argparse` CLI (`conjugata` entry point) |

---

## Installation

```bash
git clone https://github.com/ZengLLQ/conjugata.git
cd conjugata
pip install -e ".[dev]"
```

Optional RDKit comparison adapter:

```bash
pip install -e ".[rdkit]"
```

Core runtime requires only `numpy>=1.24` and `scipy>=1.10` on Python `>=3.11`.

---

## CLI Reference (9 Subcommands)

| Command | Description | Example |
| --- | --- | --- |
| `payloads` | Analyze SMILES descriptors, $\log D_{7.4}$, $P_{\text{app}}$, efflux, and Tanimoto matrix | `conjugata payloads --json` |
| `conjugate` | Run IgG1/lysine/site-specific conjugation, HIC/LC-MS/SEC-MALS, and Arrhenius $T_{90}$ | `conjugata conjugate --mab trastuzumab --linker mc_vc_pabc --payload mmae --tcep-eq 2.5 --drug-eq 5.0` |
| `bystander` | Run radial tumor spheroid or Krogh-capillary bystander PDE | `conjugata bystander --mab trastuzumab --linker mc_ggfg --payload dxd --geometry spheroid --ag-pos-fraction 0.5` |
| `pbpk` | Run DAR-resolved whole-body PBPK, Friberg ANC, and Simeoni TGI | `conjugata pbpk --mab trastuzumab --linker mc_ggfg --payload dxd --dose-mg-kg 5.4 --cycles 3` |
| `ssa` | Run single-cell heterogeneous Gillespie SSA survival simulation | `conjugata ssa --cells 80 --hours 72 --seed 42` |
| `plant` | Run OEB-5 skid digital twin, PLC interlocks, ISA-88 FSM, PAT SPC, and Merkle EBR | `conjugata plant --inject-breach --tamper-test` |
| `calibrate` | Run multi-start TRF joint calibration with FIM and 1D profile likelihoods | `conjugata calibrate --starts 5 --seed 42 --json` |
| `optimize` | Run constrained NSGA-II QbD Pareto and Morris/Sobol sensitivity analysis | `conjugata optimize --pop 28 --generations 12 --sobol-n 64` |
| `benchmark` | Execute all 10 quantitative verification benchmarks | `conjugata benchmark --json` |

Every command is also runnable via `python -m conjugata.cli <subcommand>`.

---

## Quickstart SDK Walkthroughs

```python
from conjugata import (
    ANTIBODY_PRESETS,
    LINKER_PRESETS,
    PAYLOAD_PRESETS,
    BystanderConfig,
    ConjugationParams,
    PBPKConfig,
    run_conjugation_and_analytics,
    run_plant_plc_gmp_workflow,
    simulate_bystander_pde,
    simulate_pbpk_pd,
)

# 1. Conjugation + orthogonal HIC / LC-MS / SEC-MALS
pkg = run_conjugation_and_analytics(
    "trastuzumab", "mc_ggfg", "dxd", ConjugationParams(tcep_eq=3.2, drug_linker_eq=6.8)
)
print(pkg.conjugation.mean_dar, pkg.hic.fraction_mae, pkg.lcms.fit_r2)

# 2. Bystander effect in a 50% Ag+ / 50% Ag- tumor spheroid
byst = simulate_bystander_pde(
    ANTIBODY_PRESETS["trastuzumab"],
    LINKER_PRESETS["mc_ggfg"],
    PAYLOAD_PRESETS["dxd"],
    BystanderConfig(geometry="spheroid", n_shells=20, hours=120.0, ag_pos_fraction=0.5),
)
print(byst.overall_ag_pos_kill, byst.overall_ag_neg_kill, byst.binding_site_barrier_index)

# 3. Multi-cycle Q3W PBPK + Friberg ANC + Simeoni TGI
pk = simulate_pbpk_pd(
    ANTIBODY_PRESETS["trastuzumab"],
    LINKER_PRESETS["mc_ggfg"],
    PAYLOAD_PRESETS["dxd"],
    pkg.conjugation.dar_values,
    pkg.conjugation.dar_fractions,
    cfg=PBPKConfig(dose_mg_kg=5.4, cycles=3, cycle_interval_days=21.0),
)
print(pk.apparent_t_half_days, pk.anc_nadir_g_l, pk.tumor_regression_pct)

# 4. OEB-5 bioconjugation plant twin + PLC breach trip + ALCOA+ Merkle EBR audit
gmp = run_plant_plc_gmp_workflow(inject_breach=True, run_tamper_test=True)
print(gmp.batch_audit.final_state, gmp.batch_audit.integrity_ok, gmp.batch_audit.tamper_detected_on_test)
```

---

## Quantitative Verification Benchmarks

Actual output from `python -m conjugata.cli benchmark`:

```text
=== Conjugata Quantitative Verification Suite ===
   # | Benchmark                              | Status | Metric                    | Time
  ---+----------------------------------------+--------+---------------------------+--------
   1 | Conjugation ODE mass conservation      |  PASS  | err=6.7e-13, DAR=4.59     | 765.7ms
   2 | SMILES graph & Tanimoto symmetry       |  PASS  | n=9, sym=0.0e+00          |   6.1ms
   3 | UV-Vis Beer-Lambert DAR inversion      |  PASS  | DAR=4.200, cond=8.0       |   0.2ms
   4 | HIC EMG NNLS deconvolution accuracy    |  PASS  | RMSE=0.0022, dDAR=0.002   |   0.4ms
   5 | Spheroid FVM flux conservation & BSB   |  PASS  | err=2.8e-17, Th=17.2      | 159.1ms
   6 | Bystander kill gain (DXd vs SMCC-DM1)  |  PASS  | dAg-=+23.5%               | 160.6ms
   7 | PBPK mass balance & Friberg ANC        |  PASS  | mb=0.000, t1/2=14.3d      | 112.6ms
   8 | Gillespie SSA cohort survival          |  PASS  | ev=2553, gap=0.23         | 133.2ms
   9 | PLC interlock & EBR tamper checks      |  PASS  | bad=caught, trip=2, tmp=det |   1.9ms
  10 | NSGA-II HV, Sobol & PAT PCA alarm      |  PASS  | dHV=+0.003, Q_f=369.9     | 117.8ms
  Total: 10/10 PASSED (1457.7 ms)
```

### Conservation & Numerical Accuracy Summary

| Quantity / Invariant | Verification Criterion | Observed |
| --- | --- | --- |
| IgG1 4-disulfide ODE mAb mass conservation | $< 10^{-7}$ relative error | $6.7 \times 10^{-13}$ |
| Radial FVM internal discrete flux balance | $< 10^{-12}$ normalized drift | $2.8 \times 10^{-17}$ |
| Beer-Lambert UV-Vis DAR inversion | $< 10^{-6}$ DAR error | $0.000$ (`cond=8.0`) |
| HIC EMG NNLS deconvolution | RMSE $< 0.02$, $\Delta\text{DAR} < 0.08$ | RMSE $0.0022$, $\Delta\text{DAR}=0.002$ |
| Native intact-mass LC-MS fit | $R^2 > 0.98$ | $R^2 = 0.9981$ |
| PBPK global drug mass balance | $< 2\%$ drift | $< 0.1\%$ |
| PAT PLS1 spectroscopic DAR CV | $Q^2_{\text{CV}} > 0.85$ | $R^2 = 0.973$, $Q^2_{\text{CV}} = 0.961$ |
| ALCOA+ EBR single-field tamper test | Detected with exact sequence id | `tamper_caught=True` |
| Static PLC interlock defect injection | Missing `DP_ISO` guard rejected | Caught on `PUMP_CONJ_RUN` & `VALVE_DRUG_FEED` |

---

## Sample 7-Bit ASCII Terminal Outputs

All visualizers strictly emit ASCII 0--127 characters so Windows `cp1252`, POSIX ASCII locales, and headless CI logs never raise encoding errors:

```text
=== OEB-5 Negative-Pressure Isolator Cascade (final / worst) ===
  [Gownroom]  -10.0 Pa --> [Airlock]  -25.0 Pa --> [Isolator]  -52.0 Pa (max -14.0 Pa) --> [Waste]  -62.0 Pa

=== PLC Safety Interlock Ladder Schematic (Rung 1-2) ===
  |---[ ESTOP_OK ]---[ DP_ISO <= -25 ]---[ QUENCH >= 2.5 ]---[ /ALARM_LATCH ]---( PUMP_CONJ_RUN )---|
  |---[ START_CMD ]--[ /ALARM_LATCH ]-------------------------------------------( VALVE_DRUG_FEED )-|
  |---[ WASTE_NEUT >= 95% ]----------[ /ALARM_LATCH ]---------------------------( VALVE_WASTE_DRAIN )|
```

```text
=== Saltelli-Jansen Sobol Global Sensitivity (ICH Q8 PoS=99.8%) ===
  tcep_eq            |--..........................| S1=0.000 ST=0.083
  drug_eq            |----........................| S1=0.000 ST=0.150
  conj_ph            |............................| S1=0.000 ST=0.004
  payload_logd       |################............| S1=0.566 ST=0.566
  cleavability_scale |#########-..................| S1=0.333 ST=0.360
  Legend: '#' first-order S1  '-' interaction (ST-S1)
```

---

## Standalone Example Workflows

1. [`examples/01_her2_dxd_adc_design.py`](examples/01_her2_dxd_adc_design.py) — Payload permeability comparison, 4-disulfide conjugation, HIC/LC-MS/SEC-MALS release summary, spheroid bystander killing (DXd vs SMCC-DM1), and Q3W PBPK/PD profile.
2. [`examples/02_linker_stability_and_ssa.py`](examples/02_linker_stability_and_ssa.py) — Retro-Michael HSA shedding vs mDPR ring-opening stabilization (94.1% vs 35.3% 14-day intact retention), Arrhenius ICH Q1E shelf-life across DAR 2--8, and single-cell heterogeneous Gillespie SSA.
3. [`examples/03_oeb5_plant_plc_ebr.py`](examples/03_oeb5_plant_plc_ebr.py) — Static PLC ST defect rejection, glove-port isolator breach abort under ISA-88, PAT PCA/PLS1 multivariate SPC fault alarms, DSCSA GS1-128 barcodes, and ALCOA+ Merkle tamper audit.
4. [`examples/04_qbd_calibration_sobol.py`](examples/04_qbd_calibration_sobol.py) — Multi-start TRF joint calibration recovering all three kinetic parameters within 1D profile-likelihood 95% CIs, constrained NSGA-II QbD Pareto frontier, and Morris/Sobol global sensitivity analysis.

---

## Assumptions, Scope & Limitations

- **Research & Simulation Software Only**: Conjugata is a computational modeling, algorithmic verification, and educational simulation toolkit. It is **not** a validated GMP software product, medical device, or certified safety-instrumented PLC firmware, and must never directly actuate physical HPAPI equipment or guide clinical dosing without experimental calibration and regulatory qualification.
- **Pure-Graph Cheminformatics**: The native SMILES parser implements a compact cycle-basis ring finder and Crippen/Ertl-style additive descriptors rather than full stereoisomer canonicalization, 3D force-field conformer search, or QM solvation. An optional RDKit adapter is included when RDKit is installed.
- **Synthetic Preclinical Presets & Calibration Data**: Built-in IgG1 sequences, PK parameters, HIC/LC-MS spectra, and Raman PAT datasets represent literature-grounded synthetic profiles for reproducible benchmarking rather than proprietary commercial product disclosures.
- **IEC 61131-3 Subset**: The embedded Structured Text compiler covers a deterministic safety-focused subset (`PROGRAM`, `VAR`, `BOOL/REAL/INT`, `IF/ELSIF/ELSE`, `CASE`, boolean/arithmetic operators, `TON`/`TOF`/`CTU`/anti-windup `PID` function blocks) rather than the entire IEC 61131-3 standard.
- **1D Radial Tumor Symmetry**: The finite-volume bystander PDE assumes axisymmetric spherical or cylindrical symmetry and does not capture 3D vascular network heterogeneity or immune-cell Fc-effector recruitment.

---

## License

Released under the [MIT License](LICENSE).
