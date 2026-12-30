"""Example 01: HER2-targeted DXd (cleavable) vs DM1 (non-cleavable) ADC design.

Demonstrates payload SMILES descriptors, 4-disulfide vs random-lysine
conjugation, orthogonal HIC/LC-MS/SEC-MALS release characterization, tumor
spheroid bystander transport, and multi-cycle Q3W PBPK/PD comparison.
"""

from __future__ import annotations

from conjugata import (
    ANTIBODY_PRESETS,
    LINKER_PRESETS,
    PAYLOAD_PRESETS,
    BystanderConfig,
    ConjugationParams,
    PBPKConfig,
    compute_payload_descriptors,
    run_conjugation_and_analytics,
    simulate_bystander_pde,
    simulate_pbpk_pd,
)
from conjugata.analytics_deconv import analytics_summary
from conjugata.visualizer import render_bystander_profile, render_dar_bars, render_pbpk_curves


def main() -> None:
    mab = ANTIBODY_PRESETS["trastuzumab"]
    print("=== Payload Permeability & Bystander Comparison ===")
    for key in ("dxd", "mmae", "mmaf", "dm1"):
        desc = compute_payload_descriptors(PAYLOAD_PRESETS[key])
        print(
            f"  {key:6s}: MW={desc.mw_da:5.1f}  logD7.4={desc.logd_74:5.2f}  "
            f"Papp={desc.papp_cm_s:.2e} cm/s  Efflux={desc.pgp_efflux_ratio:4.2f}  "
            f"BystIdx={desc.bystander_index:.2f}"
        )

    print("\n=== Conjugation & Orthogonal Release (Trastuzumab-mc-GGFG-DXd) ===")
    pkg_dxd = run_conjugation_and_analytics(
        "trastuzumab", "mc_ggfg", "dxd", ConjugationParams(tcep_eq=3.2, drug_linker_eq=6.8)
    )
    print(render_dar_bars(pkg_dxd.conjugation.dar_values, pkg_dxd.conjugation.dar_fractions))
    print("  Release summary:", analytics_summary(pkg_dxd.hic, pkg_dxd.lcms, pkg_dxd.sec_mals))

    print("\n=== Tumor Spheroid Bystander Transport (50% Ag+ / 50% Ag-) ===")
    b_dxd = simulate_bystander_pde(
        mab, LINKER_PRESETS["mc_ggfg"], PAYLOAD_PRESETS["dxd"],
        BystanderConfig(n_shells=20, hours=120.0, ag_pos_fraction=0.5),
    )
    b_dm1 = simulate_bystander_pde(
        mab, LINKER_PRESETS["smcc_noncleavable"], PAYLOAD_PRESETS["dm1"],
        BystanderConfig(n_shells=20, hours=120.0, ag_pos_fraction=0.5),
    )
    print(render_bystander_profile(b_dxd))
    print(
        f"  Ag- Bystander Kill: DXd={b_dxd.overall_ag_neg_kill * 100:.1f}% "
        f"vs SMCC-DM1={b_dm1.overall_ag_neg_kill * 100:.1f}%"
    )

    print("\n=== Q3W Multi-Cycle PBPK/PD ===")
    pk = simulate_pbpk_pd(
        mab, LINKER_PRESETS["mc_ggfg"], PAYLOAD_PRESETS["dxd"],
        pkg_dxd.conjugation.dar_values, pkg_dxd.conjugation.dar_fractions,
        cfg=PBPKConfig(dose_mg_kg=5.4, cycles=3, cycle_interval_days=21.0),
    )
    print(render_pbpk_curves(pk))
    print(
        f"  Cmax={pk.cmax_mab_ug_ml:.1f} ug/mL  t1/2={pk.apparent_t_half_days:.1f} d  "
        f"ANC_nadir={pk.anc_nadir_g_l:.2f} G/L  TGI={pk.tumor_regression_pct:.1f}%  TI={pk.therapeutic_index_est:.2f}"
    )


if __name__ == "__main__":
    main()
