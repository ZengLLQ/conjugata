"""Tests for OEB-5 plant twin, IEC 61131-3 PLC compiler/verifier, ISA-88, and EBR."""

from __future__ import annotations

from dataclasses import replace

import pytest

from conjugata.exceptions import BatchIntegrityError, InterlockFaultError, PLCCompileError
from conjugata.isa88_batch import (
    ISA88BatchController,
    generate_dscsa_serials,
    gs1_mod10_check_digit,
    reconcile_lot_mass_balance,
)
from conjugata.plant_twin import PlantConfig, simulate_bioconjugation_plant
from conjugata.plc_runtime import (
    CTU,
    DEFAULT_CONJUGATION_ST,
    TON,
    AntiWindupPID,
    PLCRuntime,
    compile_st,
    verify_safety_interlocks,
)
from conjugata.workflows import run_plant_plc_gmp_workflow


def test_plant_twin_mass_balance_washout_and_breach() -> None:
    nom = simulate_bioconjugation_plant(PlantConfig(duration_min=90.0))
    assert nom.mass_balance_err_pct < 1e-4
    assert 90.0 < nom.mab_yield_pct < 100.0
    assert nom.residual_dmso_ppm[-1] < nom.residual_dmso_ppm[0] * 0.01
    assert nom.dp_isolator_pa[-1] < nom.dp_airlock_pa[-1] < nom.dp_gown_pa[-1] < 0.0

    breach = simulate_bioconjugation_plant(PlantConfig(duration_min=90.0, inject_glove_breach_min=30.0))
    assert breach.breach_occurred
    assert float(breach.dp_isolator_pa.max()) > -25.0


def test_plc_compiler_static_verifier_and_defect_rejection() -> None:
    good = compile_st(DEFAULT_CONJUGATION_ST)
    report = verify_safety_interlocks(good)
    assert report.passed
    assert "PUMP_CONJ_RUN" in report.referenced_tags

    # Remove vacuum interlock guard from hazardous pump
    bad_src = DEFAULT_CONJUGATION_ST.replace("AND (DP_ISO <= -25.0)", "")
    bad_prog = compile_st(bad_src)
    bad_rep = verify_safety_interlocks(bad_prog)
    assert not bad_rep.passed
    assert any("DP_ISO" in v for v in bad_rep.violations)
    with pytest.raises(InterlockFaultError):
        PLCRuntime(bad_prog, enforce_verification=True)

    # Syntax error caught cleanly
    with pytest.raises(PLCCompileError):
        compile_st("PROGRAM Bad VAR X : BOOL; END_VAR X := ; END_PROGRAM")


def test_plc_scan_blocks_and_runtime_interlock_trip() -> None:
    rt = PLCRuntime(compile_st(DEFAULT_CONJUGATION_ST))
    nom = rt.scan({"START_CMD": True, "ESTOP_OK": True, "DP_ISO": -52.0, "QUENCH_RATIO": 4.0, "WASTE_NEUT_PCT": 99.0})
    assert nom["PUMP_CONJ_RUN"] is True
    assert nom["VALVE_DRUG_FEED"] is True
    assert nom["VALVE_WASTE_DRAIN"] is True

    trip = rt.scan({"DP_ISO": -12.0}, dt_ms=600.0)
    assert trip["ALARM_LATCH"] is True
    assert trip["TRIP_CODE"] == 2
    assert trip["PUMP_CONJ_RUN"] is False
    assert trip["VALVE_DRUG_FEED"] is False
    assert trip["ISO_PURGE_FAN"] is True
    assert rt.breach_timer.q is True

    # TON/CTU/PID building blocks
    t = TON(preset_ms=200.0)
    assert not t.step(True, 100.0)
    assert t.step(True, 150.0)
    assert not t.step(False, 50.0)

    c = CTU(preset=2)
    assert not c.step(True)
    assert not c.step(True)  # still high, no rising edge
    c.step(False)
    assert c.step(True)

    pid = AntiWindupPID(kp=2.0, ki=0.5, kd=0.1, u_min=0.0, u_max=10.0)
    assert 0.0 <= pid.step(50.0, 20.0, 1.0) <= 10.0
    pid.auto_mode = False
    assert pid.step(50.0, 20.0, 1.0, manual_u=4.5) == pytest.approx(4.5)


def test_isa88_ebr_merkle_tamper_and_dscsa() -> None:
    ctrl = ISA88BatchController("LOT-T-01")
    with pytest.raises(BatchIntegrityError):
        ctrl.transition("COMPLETE", "2026-12-30T00:00:00Z")
    ctrl.transition("RUNNING", "2026-12-30T00:00:00Z", payload={"p": 1})
    ctrl.advance_phase("REDUCE", "2026-12-30T00:05:00Z", {"dar": 0.0})
    ctrl.transition("COMPLETE", "2026-12-30T01:00:00Z", payload={"dar": 4.0})
    sig = ctrl.ebr.sign("QA_1", "QA", "release", "2026-12-30T01:10:00Z")
    assert len(sig) == 64
    ok, err = ctrl.ebr.verify_integrity()
    assert ok and err is None

    # Tampering one record field invalidates integrity check
    ctrl.ebr.records[1] = replace(ctrl.ebr.records[1], reason="altered_reason")
    ok_t, err_t = ctrl.ebr.verify_integrity()
    assert not ok_t and err_t is not None

    assert len(gs1_mod10_check_digit("0031234567890")) == 1
    serials = generate_dscsa_serials("0031234567890", "LOT1", "281230", count=3)
    assert len(serials) == 3 and "(01)" in serials[0].barcode

    rec = reconcile_lot_mass_balance(100.0, 95.5, 1.5, 2.2)
    assert rec.within_gmp_spec

    pkg = run_plant_plc_gmp_workflow(inject_breach=True, run_tamper_test=True)
    assert pkg.batch_audit.final_state == "ABORTED"
    assert pkg.batch_audit.integrity_ok
    assert pkg.batch_audit.tamper_detected_on_test
