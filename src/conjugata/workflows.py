"""High-level integrated workflows combining Conjugata subsystems."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

from .analytics_deconv import (
    HICDeconvolutionResult,
    LCMSDeconvolutionResult,
    SECMALSResult,
    simulate_and_deconvolve_hic,
    simulate_and_deconvolve_lcms,
    simulate_sec_mals,
)
from .conjugation_kinetics import ConjugationParams, ConjugationResult, simulate_conjugation
from .constants import ANTIBODY_PRESETS, LINKER_PRESETS, PAYLOAD_PRESETS
from .isa88_batch import (
    CONJUGATION_PHASES,
    BatchAuditSummary,
    ISA88BatchController,
    generate_dscsa_serials,
    reconcile_lot_mass_balance,
)
from .mab_biophysics import AntibodyProfile, profile_antibody
from .pat_spc import PCASPCResult, PLSResult, fit_nipals_pca, fit_pls1, project_pca_sample, synthesize_pat_raman_dataset
from .plant_twin import PlantConfig, PlantTelemetry, simulate_bioconjugation_plant
from .plc_runtime import DEFAULT_CONJUGATION_ST, PLCRuntime, compile_st


@dataclass(frozen=True)
class ConjugationAnalyticsPackage:
    mab_profile: AntibodyProfile
    conjugation: ConjugationResult
    hic: HICDeconvolutionResult
    lcms: LCMSDeconvolutionResult
    sec_mals: SECMALSResult


@dataclass(frozen=True)
class PlantGMPPackage:
    telemetry: PlantTelemetry
    plc_trips: int
    plc_final_tags: Dict[str, object]
    batch_audit: BatchAuditSummary
    pca_model: PCASPCResult
    pls_model: PLSResult
    fault_t2: object
    fault_q: object


def run_conjugation_and_analytics(
    mab_key: str = "trastuzumab",
    linker_key: str = "mc_vc_pabc",
    payload_key: str = "mmae",
    params: ConjugationParams | None = None,
) -> ConjugationAnalyticsPackage:
    """Run antibody profiling, conjugation kinetics, and HIC/LC-MS/SEC-MALS."""
    mab = ANTIBODY_PRESETS[mab_key]
    linker = LINKER_PRESETS[linker_key]
    payload = PAYLOAD_PRESETS[payload_key]
    prof = profile_antibody(mab)
    conj = simulate_conjugation(mab, linker, payload, params)
    hic = simulate_and_deconvolve_hic(conj.dar_values, conj.dar_fractions, linker, payload)
    lcms = simulate_and_deconvolve_lcms(mab, linker, payload, conj.dar_values, conj.dar_fractions)
    sec = simulate_sec_mals(mab, conj.mean_dar, linker, payload, hmw_frac=conj.hmw_estimate_frac)
    return ConjugationAnalyticsPackage(mab_profile=prof, conjugation=conj, hic=hic, lcms=lcms, sec_mals=sec)


def run_plant_plc_gmp_workflow(
    inject_breach: bool = True,
    inject_runaway: bool = False,
    run_tamper_test: bool = True,
    batch_id: str = "LOT-CONJ-2026-01",
) -> PlantGMPPackage:
    """Execute continuous OEB-5 plant simulation under PLC, ISA-88, PAT, and EBR."""
    cfg = PlantConfig(
        duration_min=90.0,
        inject_glove_breach_min=35.0 if inject_breach else None,
        inject_temp_runaway_min=55.0 if inject_runaway else None,
    )
    tel = simulate_bioconjugation_plant(cfg)
    prog = compile_st(DEFAULT_CONJUGATION_ST)
    plc = PLCRuntime(prog, enforce_verification=True)

    batch = ISA88BatchController(batch_id=batch_id, product_code="ADC-OEB5-HER2")
    batch.transition("RUNNING", "2026-12-30T08:00:00Z", reason="start_batch", payload={"sp_dar": 4.0})

    trip_seen = False
    phase_steps = [10, 25, 45, 65, 85, 110]
    phase_idx = 0
    last_tags: Dict[str, object] = {}

    for k in range(len(tel.time_min)):
        tags = plc.scan(
            inputs={
                "START_CMD": True,
                "ESTOP_OK": True,
                "DP_ISO": float(tel.dp_isolator_pa[k]),
                "REACTOR_TEMP": float(tel.reactor_temp_c[k]),
                "QUENCH_RATIO": float(tel.quench_ratio[k]),
                "WASTE_NEUT_PCT": float(tel.waste_neutralized_pct[k]),
                "RESET_ALARM": False,
            },
            dt_ms=500.0,
        )
        last_tags = tags
        if tags["ALARM_LATCH"] and not trip_seen:
            trip_seen = True
            batch.transition(
                "ABORTING",
                f"2026-12-30T08:{int(tel.time_min[k]):02d}:00Z",
                operator="SAFETY_PLC",
                reason=f"interlock_trip_{tags['TRIP_CODE']}",
                payload={"dp_iso_pa": round(float(tel.dp_isolator_pa[k]), 2), "trip_code": tags["TRIP_CODE"]},
            )
            batch.transition(
                "ABORTED",
                f"2026-12-30T08:{int(tel.time_min[k]):02d}:05Z",
                operator="SAFETY_PLC",
                reason="safe_state_locked",
            )
        if not trip_seen and phase_idx < len(phase_steps) and k == phase_steps[phase_idx]:
            next_p = CONJUGATION_PHASES[min(len(CONJUGATION_PHASES) - 1, phase_idx + 1)]
            batch.advance_phase(
                next_p,
                f"2026-12-30T08:{int(tel.time_min[k]):02d}:00Z",
                snapshot={"dar": round(float(tel.mean_dar[k]), 3), "dp_iso": round(float(tel.dp_isolator_pa[k]), 2)},
            )
            phase_idx += 1

    if batch.state == "RUNNING":
        batch.transition("COMPLETE", "2026-12-30T09:30:00Z", payload=tel.summary)

    batch.ebr.sign("OP_ALICE", "Lead Operator", "executed", "2026-12-30T09:31:00Z")
    batch.ebr.sign("QA_BOB", "Quality Assurance", "reviewed", "2026-12-30T09:35:00Z")
    integrity_ok, _ = batch.ebr.verify_integrity()
    root = batch.ebr.merkle_root()

    tamper_detected = False
    if run_tamper_test and batch.ebr.records:
        orig_reason = batch.ebr.records[0].reason
        tampered = ISA88BatchController(batch_id=batch_id, product_code="ADC-OEB5-HER2")
        tampered.ebr.records = list(batch.ebr.records)
        from dataclasses import replace

        tampered.ebr.records[0] = replace(tampered.ebr.records[0], reason=orig_reason + "_MOD")
        t_ok, _ = tampered.ebr.verify_integrity()
        tamper_detected = not t_ok

    serials = generate_dscsa_serials("0031234567890", batch_id, "281230", count=3)
    recon = reconcile_lot_mass_balance(
        mab_input_g=100.0,
        product_vials_g=95.6,
        qc_samples_g=1.4,
        process_holdup_waste_g=2.4,
    )
    audit = BatchAuditSummary(
        batch_id=batch_id,
        final_state=batch.state,
        record_count=len(batch.ebr.records),
        merkle_root=root,
        integrity_ok=integrity_ok,
        tamper_detected_on_test=tamper_detected,
        serialized_vials=serials,
        reconciliation=recon,
    )

    x_norm, x_fault, dar_y = synthesize_pat_raman_dataset(n_normal=45, n_fault=10, seed=42)
    pca_m = fit_nipals_pca(x_norm, n_components=2)
    pls_m = fit_pls1(x_norm, dar_y, n_components=3, n_folds=5)
    t2_f, q_f, _ = project_pca_sample(pca_m, x_fault)

    return PlantGMPPackage(
        telemetry=tel,
        plc_trips=plc.trip_counter.cv,
        plc_final_tags=last_tags,
        batch_audit=audit,
        pca_model=pca_m,
        pls_model=pls_m,
        fault_t2=t2_f,
        fault_q=q_f,
    )
