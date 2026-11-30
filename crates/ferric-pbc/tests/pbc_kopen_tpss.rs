//! Open-shell k-point TPSS (UKS and ROKS): energy, force and stress (issue
//! #492, item "open-shell TPSS"). Until this file the k-point UKS / ROKS SCFs
//! and their derivatives accepted the pure SCAN / r2SCAN only
//! (`is_validated_mgga`), while closed-shell TPSS was validated.
//!
//! What is under test. TPSS enters the open-shell code through exactly the
//! per-spin tau path SCAN / r2SCAN use (`KPeriodicXcPolarized`, the per-spin
//! tau force and strain terms of `kuxcgrad` / `kuxcstress`, the ROKS
//! Roothaan coupling of the spin Focks). Nothing in that path names a
//! functional, so the question was whether anything was STRUCTURALLY missing
//! or only unvalidated. The checks below answer it; nothing new is derived.
//!
//! # Artifact hypothesis next to the physics hypothesis
//!
//! * Physics right: (1) the polarized UKS / ROKS TPSS energies equal PySCF
//!   `pbc.dft.KUKS` / `KROKS` TPSS (`scripts/gen_pyscf_kopen_tpss_refs.py`,
//!   dense-AFT and, at the exact-aux limit, RS-GDF); (2) a singlet UKS equals
//!   the closed-shell k-RKS (energy, force, stress); (3) the analytic force
//!   and stress equal the central FD of the converged SCF energy.
//! * Artifact: the spin-resolved tau is mishandled for TPSS (swapped,
//!   dropped, total-in-both-channels, spin-summed evaluator). Those defects
//!   are invisible at a singlet (`tau_a == tau_b`), so each is required to
//!   fail a POLARIZED pin (the PySCF energy, the FD of the force / stress).
//!
//! The Gamma-point open-shell TPSS ENERGY is pinned against the 1x1x1 k-point
//! mesh in `pbc_gamma_open_mgga.rs`'s TPSS rows below.

mod common;
#[path = "gamma_open_mgga_support/mod.rs"]
mod gsup;
#[path = "kroks_gdf_support/mod.rs"]
mod ro;
#[path = "kroks_mgga_support/mod.rs"]
mod rsupport;
#[path = "kuks_mgga_rsgdf_support/mod.rs"]
mod support;

use common::*;
use ferric_pbc::kuks::KUksMggaMutation;
use ferric_pbc::kuxcgrad::KUSpinMutation;
use ferric_pbc::kuxcstress::KUStressMutation;
use ferric_pbc::kxcgrad::{KXcGrid, KXcMutation};
use ferric_pbc::kxcstress::KXcStressMutation;
use support::*;

const F: &str = "TPSS";
const PIN_BAR: f64 = 1e-9;

/// The PySCF 2.15.1 `KUKS` / `KROKS` TPSS energy of `table` (`e_tot_kuks`,
/// `e_tot_kroks`) at `key` ("TPSS 1x1x3").
fn tpss_pin(table: &str, key: &str) -> f64 {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../testdata/reference/pbc_h3_s05_kopen_tpss.json"
    );
    let doc: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).expect("reference json")).unwrap();
    assert_eq!(doc["pyscf_version"], "2.15.1");
    doc[table][key].as_f64().expect("pinned energy")
}

fn run<'a>(
    bs: &'a ferric_core::basis::BasisSet,
    aux: Option<&'a ferric_integrals::basis_bridge::PreparedBasis>,
    n: [usize; 3],
    grid: &'a KXcGrid,
) -> Run<'a> {
    Run {
        bs,
        aux,
        n,
        f: F,
        grid,
        mutation: None,
    }
}

// ------------------------------------------------------------ energies

/// The polarized k-UKS TPSS energy against PySCF `KUKS` on the dense-AFT
/// J/K (1x1x1 and 1x1x3), the spin-resolved tau defects missing the same pin,
/// and the RS-GDF energy at the exact-aux limit against the same pin (the
/// fit is exact, so the RS-GDF route equals the dense one and PySCF).
///
/// Measured: see the eprintln table (bar 1e-9; the defects must exceed 10x).
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn polarized_uks_tpss_matches_pinned_pyscf() {
    let cell = cube_cell(&H3, 2);
    let bs = single_s_h(ANCHOR_ALPHA);
    let aux = midpoint_aux(&cell, true);
    let grid = KXcGrid::Uniform([PIN_GRID; 3]);
    for (n, tag) in [([1, 1, 1], "1x1x1"), ([1, 1, 3], "1x1x3")] {
        let want = tpss_pin("e_tot_kuks", &format!("TPSS {tag}"));
        let dense = kuks(&cell, &run(&bs, None, n, &grid)).scf.energy;
        let gdf = kuks(&cell, &run(&bs, Some(&aux), n, &grid)).scf.energy;
        eprintln!(
            "UKS TPSS {tag}: dense {dense:.12} RS-GDF {gdf:.12} PySCF {want:.12}: dE dense \
             {:.2e} RS-GDF {:.2e}",
            dense - want,
            gdf - want
        );
        assert!(
            (dense - want).abs() < PIN_BAR,
            "{tag} dense: {dense} vs {want}"
        );
        assert!(
            (gdf - want).abs() < PIN_BAR,
            "{tag} RS-GDF: {gdf} vs {want}"
        );
        if tag == "1x1x1" {
            continue;
        }
        for m in [
            KUksMggaMutation::SwapTau,
            KUksMggaMutation::DropBetaVtau,
            KUksMggaMutation::TotalTauBothChannels,
            KUksMggaMutation::UnpolarizedEvaluator,
            KUksMggaMutation::TauBetaFromAlpha,
            KUksMggaMutation::DropTau,
        ] {
            let mut r = run(&bs, None, n, &grid);
            r.mutation = Some(m);
            // A defective SCF may fail to converge: that also cannot
            // reproduce the pin (the support helper panics on it).
            let bad = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                kuks(&cell, &r).scf.energy
            }))
            .unwrap_or(f64::INFINITY);
            eprintln!("  UKS TPSS {tag} {m:?}: miss {:.2e}", bad - want);
            // SwapTau is exactly invisible when tau_a == tau_b per k only; on
            // this doublet it is not.
            assert!(
                (bad - want).abs() > 10.0 * PIN_BAR,
                "{m:?} survives the TPSS pin"
            );
        }
    }
}

/// The polarized k-ROKS TPSS energy against PySCF `KROKS` (dense-AFT J/K),
/// with the tau and ROKS-coupling defects of the SCAN ledger missing it.
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn polarized_roks_tpss_matches_pinned_pyscf() {
    use rsupport as r;
    let cell = r::cube_cell(&r::H3, 2);
    let bs = r::s05();
    let grid = r::uniform_grid(&cell);
    for (n, tag) in [([1, 1, 1], "1x1x1"), ([1, 1, 3], "1x1x3")] {
        let want = tpss_pin("e_tot_kroks", &format!("TPSS {tag}"));
        let e = r::kroks(&cell, &bs, n, F, &grid).scf.energy;
        eprintln!(
            "ROKS TPSS {tag}: {e:.12} PySCF {want:.12} dE {:.2e}",
            e - want
        );
        assert!((e - want).abs() < PIN_BAR, "{tag}: {e} vs {want}");
        if tag == "1x1x1" {
            continue;
        }
        for d in r::DEFECTS {
            let miss = r::defect_miss(F, n, d, want);
            eprintln!("  ROKS TPSS {tag} {d:?}: miss {miss:.2e}");
            assert!(
                miss > 10.0 * PIN_BAR,
                "{d:?} survives the TPSS pin: {miss:e}"
            );
        }
    }
}

// ------------------------------------------------- force and stress

/// Singlet k-UKS == k-RKS TPSS on `jk` (H2 / STO-3G, et-sp aux, atom grid):
/// energy, force and stress from independent SCF loops. Blind to the alpha /
/// beta exchange by construction; the asymmetric derivative defects must
/// break it (three run here).
fn singlet_case(jk: Jk, n: [usize; 3]) {
    let fx = fixture(h_cell(&H2), n, F, jk, atom_grid());
    let g = force(&fx, None, None);
    let s = stress(&fx, None, None);
    let (e, rg, rs) = rks_twin(&fx);
    let rows = [
        ("energy", (fx.res.scf.energy - e).abs()),
        ("force", diff(&g.grad, &rg.grad)),
        ("force xc_ao", diff(&g.xc_ao, &rg.xc_ao)),
        ("stress", mdiff(&s.de_deps, &rs.de_deps)),
        ("stress xc_ao", mdiff(&s.xc_ao, &rs.xc_ao)),
    ];
    assert!(amax(&g.xc_ao) > 1e-3 && mmax(&s.xc_ao) > 1e-3);
    for (name, d) in rows {
        eprintln!("TPSS {jk:?} singlet UKS vs RKS: {name:<13} {d:.2e}");
        assert!(d < SINGLET_BAR, "{jk:?} {name}: {d:e}");
    }
    use KUSpinMutation as U;
    use KUStressMutation as V;
    let fm = [
        ("TauDropBeta", None, Some(U::TauDropBeta)),
        ("TauDoubled", Some(KXcMutation::TauDoubled), None),
        ("PulayJOneSpin", None, Some(U::PulayJOneSpin)),
    ];
    for (name, xm, sm) in fm {
        let d = diff(&force(&fx, xm, sm).grad, &rg.grad);
        eprintln!("  singlet force {name}: |UKS - RKS| {d:.2e}");
        assert!(d > MUTANT_BAR, "{name} survives the singlet force: {d:e}");
    }
    let sm = [
        ("TauDropBeta", None, Some(V::TauDropBeta)),
        ("TauDoubled", Some(KXcStressMutation::TauDoubled), None),
        ("PulayJOneSpin", None, Some(V::PulayJOneSpin)),
    ];
    for (name, xm, sm) in sm {
        let d = mdiff(&stress(&fx, xm, sm).de_deps, &rs.de_deps);
        eprintln!("  singlet stress {name}: |UKS - RKS| {d:.2e}");
        assert!(d > MUTANT_BAR, "{name} survives the singlet stress: {d:e}");
    }
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn singlet_uks_tpss_dense_equals_rks_on_the_one_point_mesh() {
    singlet_case(Jk::Dense, [1, 1, 1]);
}

/// One cheap POLARIZED derivative check: the TPSS force (translation sum) and
/// stress run on the H3 doublet, the zz strain against the central FD of the
/// SCF energy, one force component against FD, and the `TauNoVxcBeta` defect
/// missing that FD.
fn polarized_case(jk: Jk, n: [usize; 3]) {
    let fx = fixture(h_cell(&H3), n, F, jk, atom_grid());
    assert!(spin_asymmetry(&fx) > 0.1, "not polarized");
    let g = force(&fx, None, None);
    let sum = (0..3)
        .map(|x| g.grad.column(x).sum().abs())
        .fold(0.0, f64::max);
    assert!(amax(&g.grad) > 1e-3 && sum < 1e-10, "sum_A F_A = {sum:e}");
    let fcomps = [(1, 2)];
    let pos = &H3;
    let fdf = fd_scf_force(&fx, &h_cell, pos, 1e-4, &fcomps);
    let fmiss = force_miss(&g.grad, &fdf, &fcomps);
    let comps = [(2, 2)];
    let fd = fd_scf_stress(&fx, 1e-4, &comps);
    let ok = stress_miss(&stress(&fx, None, None).de_deps, &fd, &comps);
    let bad = stress_miss(
        &stress(&fx, None, Some(KUStressMutation::TauNoVxcBeta)).de_deps,
        &fd,
        &comps,
    );
    eprintln!(
        "TPSS {jk:?} polarized: |sum_A F_A| {sum:.1e}; force (1,2) vs FD {fmiss:.2e}; stress \
         (2,2) vs FD {ok:.2e}; TauNoVxcBeta {bad:.2e}"
    );
    assert!(fmiss < 1e-7, "{fmiss:e}");
    assert!(ok < 5e-7, "{ok:e}");
    assert!(bad > MUTANT_BAR, "TauNoVxcBeta survives: {bad:e}");
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn polarized_uks_tpss_dense_force_and_stress_canary_on_the_one_point_mesh() {
    polarized_case(Jk::Dense, [1, 1, 1]);
}

/// Singlet k-ROKS == k-RKS TPSS on `jk` (energy, force, stress from
/// independent SCF loops), with the asymmetric derivative defects breaking it.
fn singlet_roks_case(jk: Jk, n: [usize; 3]) {
    use ro::*;
    let fx = rfixture(h_cell(&H2), n, F, jk, atom_grid());
    let g = rforce(&fx, None, None);
    let s = rstress(&fx, None, None);
    let (e, rg, rs) = rks_twin_of(&fx);
    let rows = [
        ("energy", (fx.res.scf.energy - e).abs()),
        ("force", diff(&g.grad, &rg.grad)),
        ("force xc_ao", diff(&g.xc_ao, &rg.xc_ao)),
        ("stress", mdiff(&s.de_deps, &rs.de_deps)),
        ("stress xc_ao", mdiff(&s.xc_ao, &rs.xc_ao)),
    ];
    assert!(amax(&g.xc_ao) > 1e-3 && mmax(&s.xc_ao) > 1e-3);
    for (name, d) in rows {
        eprintln!("TPSS {jk:?} singlet ROKS vs RKS: {name:<13} {d:.2e}");
        assert!(d < SINGLET_BAR, "{jk:?} {name}: {d:e}");
    }
    for (name, xm, sm) in [
        ("TauDropBeta", None, Some(KUSpinMutation::TauDropBeta)),
        ("TauDoubled", Some(KXcMutation::TauDoubled), None),
    ] {
        let d = try_rforce(&fx, xm, sm)
            .map(|g| diff(&g.grad, &rg.grad))
            .unwrap_or(f64::INFINITY);
        eprintln!("  singlet ROKS force {name}: |ROKS - RKS| {d:.2e}");
        assert!(d > MUTANT_BAR, "{name} survives the singlet force: {d:e}");
    }
    let d = try_rstress(&fx, Some(KXcStressMutation::TauDoubled), None)
        .map(|s| mdiff(&s.de_deps, &rs.de_deps))
        .unwrap_or(f64::INFINITY);
    eprintln!("  singlet ROKS stress TauDoubled: {d:.2e}");
    assert!(
        d > MUTANT_BAR,
        "TauDoubled survives the singlet stress: {d:e}"
    );
}

/// The polarized H3 doublet k-ROKS TPSS: force translation sum, one force
/// component and the zz strain against central FD of the ROKS SCF energy,
/// and the `RoWDropCross` defect missing the FD.
fn polarized_roks_case(jk: Jk, n: [usize; 3]) {
    use ro::*;
    let fx = rfixture(h_cell(&H3), n, F, jk, atom_grid());
    assert!(rspin_asymmetry(&fx) > 0.1, "not polarized");
    let g = rforce(&fx, None, None);
    let sum = (0..3)
        .map(|x| g.grad.column(x).sum().abs())
        .fold(0.0, f64::max);
    assert!(amax(&g.grad) > 1e-3 && sum < 1e-10, "sum_A F_A = {sum:e}");
    let fcomps = [(1, 2)];
    let fdf = fd_roks_scf_force(&fx, &h_cell, &H3, 1e-4, &fcomps);
    let fmiss = force_miss(&g.grad, &fdf, &fcomps);
    let bad_f = try_rforce(&fx, None, Some(KUSpinMutation::RoWDropCross))
        .map(|g| force_miss(&g.grad, &fdf, &fcomps))
        .unwrap_or(f64::INFINITY);
    let comps = [(2, 2)];
    let fd = fd_roks_scf_stress(&fx, 1e-4, &comps);
    let ok = stress_miss(&rstress(&fx, None, None).de_deps, &fd, &comps);
    // A defective Fock may be refused by the stationarity guard: also a catch.
    let bad = try_rstress(&fx, None, Some(KUStressMutation::TauNoVxcBeta))
        .map(|s| stress_miss(&s.de_deps, &fd, &comps))
        .unwrap_or(f64::INFINITY);
    eprintln!(
        "TPSS {jk:?} polarized ROKS: |sum_A F_A| {sum:.1e}; force (1,2) vs FD {fmiss:.2e} \
         (RoWDropCross {bad_f:.2e}); stress (2,2) vs FD {ok:.2e}; TauNoVxcBeta {bad:.2e}"
    );
    assert!(fmiss < 1e-7, "{fmiss:e}");
    assert!(
        bad_f > MUTANT_BAR,
        "RoWDropCross survives the FD force: {bad_f:e}"
    );
    assert!(ok < 5e-7, "{ok:e}");
    assert!(bad > MUTANT_BAR, "TauNoVxcBeta survives: {bad:e}");
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn singlet_roks_tpss_dense_equals_rks_on_the_one_point_mesh() {
    singlet_roks_case(Jk::Dense, [1, 1, 1]);
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn polarized_roks_tpss_dense_force_and_stress_canary_on_the_one_point_mesh() {
    polarized_roks_case(Jk::Dense, [1, 1, 1]);
}

// ------------------------------------------------- Gamma-point energy

/// The Gamma-point open-shell TPSS ENERGY (`gamma_uks`, `gamma_roks`) equals
/// the k-point one on a 1x1x1 mesh (an independent construction: real
/// lattice-summed AOs and ferric-dft's `eval_tau_uks` against complex Bloch
/// AOs and `chunk_tau`), on the same atom-centred grid; each Gamma tau defect
/// must miss. The Gamma open-shell TPSS FORCE and STRESS (the routed 1x1x1
/// derivative) are anchored in `pbc_gamma_open_mgga_derivs.rs`.
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn gamma_open_shell_tpss_is_the_one_point_mesh() {
    use ferric_pbc::dense_aft::ExxDiv;
    use ferric_pbc::dft::{gamma_uks, PeriodicGrid};
    use ferric_pbc::hcore::PeriodicHcoreConfig;
    use ferric_pbc::kpts::KPointMesh;
    use ferric_pbc::kroks::{solve_kroks_on_grid, KRoksConfig};
    use ferric_pbc::kuks::{solve_kuks_on_grid, KUksConfig};
    use ferric_pbc::rohf::gamma_roks;
    use gsup::*;
    let su = setup(h3_doublet());
    let gcfg = grid_cfg(40, 110);
    let grid = PeriodicGrid::build(&su.cell, &gcfg).unwrap();
    let mesh = KPointMesh::gamma_centred(&su.cell, [1, 1, 1]).unwrap();
    let mut kcfg = KUksConfig::new(&su.cell, ExxDiv::Ewald, F);
    kcfg.kuhf.hcore = PeriodicHcoreConfig::with_omega(OMEGA);
    kcfg.kuhf.scf.energy_conv = 1e-12;
    kcfg.kuhf.scf.grad_conv = 1e-9;
    let k = solve_kuks_on_grid(&su.cell, &su.prep, None, &mesh, &grid, &kcfg).unwrap();
    let g = gamma_uks(
        &su.cell,
        &su.prep,
        &su.hc,
        ints(&su),
        &uks_cfg(F, gcfg.clone()),
    )
    .unwrap();
    let (de, dxc) = (g.scf.energy - k.scf.energy, g.e_xc - k.e_xc);
    eprintln!(
        "Gamma UKS TPSS: E {:.12} dE vs 1x1x1 {de:.2e} dE_xc {dxc:.2e} <S2> {:.4}",
        g.scf.energy, g.s2
    );
    assert!(de.abs() < 1e-10 && dxc.abs() < 1e-10 && g.s2 > 0.7);
    for m in MUTANTS {
        let miss = mutant_miss(
            uks_with(&su, &mut open_xc(&su, &grid, F, Some(m)), F),
            k.scf.energy,
        );
        eprintln!("  Gamma UKS TPSS {m:?}: miss {miss:.2e}");
        assert!(miss > 1e-7, "{m:?} not detected");
    }
    let mut rcfg = KRoksConfig::new(&su.cell, ExxDiv::Ewald, F);
    rcfg.rohf.hcore = PeriodicHcoreConfig::with_omega(OMEGA);
    rcfg.rohf.scf.energy_conv = 1e-12;
    rcfg.rohf.scf.grad_conv = 1e-9;
    let kr = solve_kroks_on_grid(&su.cell, &su.prep, None, &mesh, &grid, &rcfg).unwrap();
    let gr = gamma_roks(&su.cell, &su.prep, &su.hc, ints(&su), &roks_cfg(F, gcfg)).unwrap();
    let (de, dxc) = (gr.scf.energy - kr.scf.energy, gr.e_xc - kr.e_xc);
    eprintln!(
        "Gamma ROKS TPSS: E {:.12} dE vs 1x1x1 {de:.2e} dE_xc {dxc:.2e}",
        gr.scf.energy
    );
    assert!(de.abs() < 1e-10 && dxc.abs() < 1e-10 && gr.s2 > 0.7);
    for m in MUTANTS {
        let miss = mutant_miss(
            roks_with(&su, &mut open_xc(&su, &grid, F, Some(m)), F),
            kr.scf.energy,
        );
        eprintln!("  Gamma ROKS TPSS {m:?}: miss {miss:.2e}");
        assert!(miss > 1e-7, "{m:?} not detected");
    }
}

// ------------------------------------------------- RS-GDF J/K canaries

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn singlet_uks_tpss_rsgdf_equals_rks_on_the_one_point_mesh() {
    singlet_case(Jk::Gdf, [1, 1, 1]);
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn polarized_uks_tpss_rsgdf_force_and_stress_canary_on_the_one_point_mesh() {
    polarized_case(Jk::Gdf, [1, 1, 1]);
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn singlet_roks_tpss_rsgdf_equals_rks_on_the_one_point_mesh() {
    singlet_roks_case(Jk::Gdf, [1, 1, 1]);
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn polarized_roks_tpss_rsgdf_force_and_stress_canary_on_the_one_point_mesh() {
    polarized_roks_case(Jk::Gdf, [1, 1, 1]);
}

// ----------------------------------------------- range-separated hybrids

/// wB97X is range-separated with the libxc parameters and passes the k-point
/// derivative gate (the force and stress FD rows are
/// `validation_wb97x_derivs.rs`), while VV10 hybrids and the Gamma-point
/// allowlist stay as they were.
#[test]
fn wb97x_resolves_and_passes_the_kpoint_derivative_gate_only() {
    use ferric_pbc::kxcgrad::{check_deriv_functional, check_validated_rsh_deriv, DerivSpin::*};
    let wb = "HYB_GGA_XC_WB97X";
    let p = ferric_pbc::rsh::resolve_periodic_functional_rsh(wb)
        .unwrap()
        .2
        .expect("range separated");
    assert!((p.omega - 0.3).abs() < 1e-12 && (p.c_lr - 1.0).abs() < 1e-12);
    assert!((p.c_sr - 0.157706).abs() < 1e-9);
    for spin in [Restricted, Unrestricted, RestrictedOpen] {
        for rsgdf in [false, true] {
            check_deriv_functional(spin, rsgdf, wb).unwrap();
            assert!(check_deriv_functional(spin, rsgdf, "wB97X-V").is_err());
        }
    }
    assert!(check_validated_rsh_deriv(wb).is_err());
}
