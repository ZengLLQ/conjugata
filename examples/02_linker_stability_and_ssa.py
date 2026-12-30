"""Example 02: Maleimide ring-opening stabilization, shelf-life, and Gillespie SSA.

Contrasts classic mc-Val-Cit-PABC against self-hydrolyzing mDPR maleimide in
human plasma, predicts Arrhenius/ICH Q1E shelf-life across DAR values, and runs
stochastic single-cell heterogeneous tumor eradication.
"""

from __future__ import annotations

from conjugata import (
    ANTIBODY_PRESETS,
    LINKER_PRESETS,
    PAYLOAD_PRESETS,
    SSAConfig,
    predict_arrhenius_shelf_life,
    simulate_cohort_ssa,
    simulate_lysosomal_release,
    simulate_plasma_stability,
)


def main() -> None:
    print("=== Plasma Retro-Michael Deconjugation vs Succinimide Ring Opening (14 d) ===")
    for key in ("mc_vc_pabc", "mc_ggfg", "mdpr_ringopen", "cl2a_carbonate"):
        p_res = simulate_plasma_stability(LINKER_PRESETS[key], hours=336.0)
        l_res = simulate_lysosomal_release(LINKER_PRESETS[key], hours=24.0)
        print(
            f"  {key:15s}: intact_14d={p_res.intact_total_frac[-1] * 100:5.1f}%  "
            f"ring_open={p_res.ring_open_stable_frac[-1] * 100:5.1f}%  "
            f"HSA_shed={p_res.hsa_adduct_frac[-1] * 100:5.1f}%  "
            f"lyso_T50={l_res.t50_release_hr:4.2f}h"
        )

    print("\n=== Arrhenius Thermal Aggregation & ICH Q1E Shelf-Life ===")
    mab = ANTIBODY_PRESETS["trastuzumab"]
    for dar in (2.0, 4.0, 6.0, 8.0):
        sh = predict_arrhenius_shelf_life(mab, LINKER_PRESETS["mc_vc_pabc"], PAYLOAD_PRESETS["mmae"], dar=dar)
        print(
            f"  DAR={dar:.0f}: ddG={sh.ddg_agg_kcal_mol:5.2f} kcal/mol  Ea={sh.ea_kcal_mol:4.1f}  "
            f"T90(5C)={sh.predicted_t90_months_5c:5.1f} mo  HMW@24m={sh.hmw_at_24m_5c_frac * 100:4.2f}%"
        )

    print("\n=== Heterogeneous Single-Cell Gillespie SSA ===")
    pairs = (("DXd cleavable", "mc_ggfg", "dxd"), ("DM1 non-cleavable", "smcc_noncleavable", "dm1"))
    for label, lnk_key, pay_key in pairs:
        ssa = simulate_cohort_ssa(
            mab, LINKER_PRESETS[lnk_key], PAYLOAD_PRESETS[pay_key],
            SSAConfig(n_cells=90, hours=72.0, ag_pos_fraction=0.65, seed=21),
        )
        print(
            f"  {label:18s}: events={ssa.total_events_fired:6d}  Ag+_kill={ssa.ag_pos_kill_final * 100:5.1f}%  "
            f"Ag-_byst={ssa.ag_neg_bystander_kill_final * 100:5.1f}%  "
            f"persisters={ssa.persister_frac_final * 100:5.1f}%  Jensen_gap={ssa.jensen_gap_abs:.3f}"
        )


if __name__ == "__main__":
    main()
