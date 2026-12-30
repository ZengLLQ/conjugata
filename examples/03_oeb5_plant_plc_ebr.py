"""Example 03: Continuous OEB-5 bioconjugation skid, PLC interlocks, PAT & Merkle EBR.

Simulates a glove-port isolator vacuum breach at t=35 min, verifies static
IEC 61131-3 ST safety interlocks, trips the deterministic OB1 runtime into
safe abort under ISA-88, detects fault signatures with NIPALS PCA/PLS1, and
audits the FDA 21 CFR Part 11 SHA-256 Merkle batch record.
"""

from __future__ import annotations

import numpy as np

from conjugata import DEFAULT_CONJUGATION_ST, compile_st, run_plant_plc_gmp_workflow, verify_safety_interlocks
from conjugata.visualizer import render_oeb5_plc_diagram, render_spc_chart


def main() -> None:
    print("=== Static Safety-Interlock Verification ===")
    good_rep = verify_safety_interlocks(compile_st(DEFAULT_CONJUGATION_ST))
    bad_src = DEFAULT_CONJUGATION_ST.replace("AND (DP_ISO <= -25.0)", "")
    bad_rep = verify_safety_interlocks(compile_st(bad_src))
    print(f"  Baseline ST passed: {good_rep.passed} (rules={len(good_rep.checked_rules)})")
    print(f"  Mutated ST passed : {bad_rep.passed} (violations={bad_rep.violations})")

    print("\n=== Coupled Continuous Skid + PLC + ISA-88 + EBR Run ===")
    pkg = run_plant_plc_gmp_workflow(inject_breach=True, run_tamper_test=True, batch_id="LOT-EX03-01")
    print(render_oeb5_plc_diagram(pkg.telemetry))
    print("  Telemetry summary:", pkg.telemetry.summary)
    aud = pkg.batch_audit
    print(
        f"  Batch={aud.batch_id} state={aud.final_state} records={aud.record_count} "
        f"integrity={aud.integrity_ok} tamper_caught={aud.tamper_detected_on_test}"
    )
    print(f"  Merkle root: {aud.merkle_root}")
    for u in aud.serialized_vials:
        print(f"  DSCSA Vial : {u.barcode}")
    print(f"  PAT PLS1 R2={pkg.pls_model.train_r2:.3f}, Q2_CV={pkg.pls_model.cv_q2:.3f}")
    print(render_spc_chart(pkg.pca_model, np.asarray(pkg.fault_t2), np.asarray(pkg.fault_q), width=36))


if __name__ == "__main__":
    main()
