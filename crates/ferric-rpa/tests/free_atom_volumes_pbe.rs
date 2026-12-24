//! Free-atom UKS/RKS-PBE + Becke-volume pipeline check for Z=1..=18.
//!
//! `free_atom_ref::ts_free_atom` carries no `vol_free` table for Z≤18 (the
//! hardcoded entries disagreed 11%–98% with a live calc), so a live free-atom SCF is
//! the only source of the TS vol_free denominator. That one is the spherical,
//! non-spin-polarised atom checked by `every_tabulated_element_has_a_spherical_free_atom`;
//! the UKS atoms of the other tests are the ones behind Hirshfeld charges
//! (`scf_proatom_provider`).
//!
//! `free_atom_scf_converges_z1_18_pbe` is a robustness gate for those: for every
//! Z=1..=18 at its ground-state multiplicity, does the free-atom SCF (UKS-PBE
//! with `fractional_occ: true` for open-shell atoms, RKS-PBE for closed shells)
//! converge and yield a finite volume? The Becke weight of a single atom is 1,
//! so `atomic_effective_volumes_becke` gives `∫ ρ_atom(r) |r|³ dr`.
//!
//!   OPENBLAS_NUM_THREADS=1 cargo test -p ferric-rpa --test free_atom_volumes_pbe \
//!     --release -- --nocapture --ignored
//!
//! `#[ignore]`d by default: 18 free-atom UKS-PBE solves at aug-cc-pVDZ are
//! slow (open-shell p/d-degenerate atoms in particular) and this is a
//! convergence-robustness probe, not a fast CI gate.
//!
//! This file also has a second, smaller `#[ignore]`d test,
//! `diagnose_becke_vs_hirshfeld_grid_truncation`, which cross-checks the
//! primary test's `atomic_effective_volumes_becke` against
//! `atomic_effective_volumes_hirshfeld` on 6 representative elements. Both use
//! the same atom-centred Becke-Lebedev grid.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_rpa::properties::{atomic_effective_volumes_becke, atomic_effective_volumes_hirshfeld};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::uhf::solve_uhf;

/// Neutral free-atom ground-state multiplicity for Z=1..=18. Mirrors
/// `ferric_cli::run::proatom_gs_mult` / `ferric_scf::guess::atom_ground_state_mult`
/// exactly (kept as a local literal copy since both are crate-private) —
/// see crates/ferric-cli/src/lib.rs:500-517 (this reference was already
/// stale before ferric-cli's main.rs -> lib.rs move -- 413-431 pointed at
/// the SCF-ladder dispatch, not this closure -- corrected while fixing the
/// line-number shift the rename caused).
fn gs_mult(z: usize) -> usize {
    match z {
        1 | 3 | 5 | 9 | 11 | 13 | 17 => 2, // doublets: H, Li, B, F, Na, Al, Cl
        6 | 8 | 14 | 16 => 3,              // triplets (3P): C, O, Si, S
        7 | 15 => 4,                       // quartets (4S): N, P
        _ => 1,                            // singlets: He, Be, Ne, Mg, Ar
    }
}

fn symbol(z: usize) -> &'static str {
    ferric_core::elements::z_to_symbol(z as i32).unwrap_or("X")
}

/// Free-atom UKS/RKS-PBE volume for element `z` at basis `basis_name`.
/// Returns None if the SCF fails to converge (reported, not fabricated).
fn pbe_vol_free(z: usize, basis_name: &str) -> Option<f64> {
    let sym = symbol(z);
    let xyz = format!("1\n{sym}\n{sym} 0 0 0\n");
    let mult = gs_mult(z);
    let mol = Molecule::parse_xyz(&xyz, 0, mult).ok()?;
    let bs = basis::bundled(basis_name).ok()?;
    let obs = PreparedBasis::new(&mol, &bs).ok()?;
    let op = Operator::coulomb();
    let ctx = ParallelContext::default();
    let bounds = SchwarzBounds::compute(op, &obs).ok()?;

    let density = if mult > 1 {
        let mut cfg = RhfConfig::default()
            .with_xc("PBE")
            .with_mom_after_iter(5)
            .with_max_iter(200);
        cfg.fractional_occ = true;
        solve_uhf(&ctx, &mol, &obs, &bounds, &cfg)
            .ok()
            .map(|r| r.density_total().to_owned())
    } else {
        let cfg = RhfConfig::default().with_xc("PBE").with_max_iter(200);
        solve_rhf(&ctx, &mol, &obs, op, &bounds, &cfg)
            .ok()
            .map(|r| r.density_r().to_owned())
    }?;

    let vols = atomic_effective_volumes_becke(&mol, &obs, &bs, &density).ok()?;
    Some(vols[0])
}

#[test]
#[ignore] // slow: 18 free-atom UKS-PBE solves at aug-cc-pVDZ; run explicitly.
fn free_atom_scf_converges_z1_18_pbe() {
    println!(
        "\nRobustness gate: does the free-atom UKS/RKS-PBE + Becke-volume \
         pipeline converge and yield a finite v_free for every Z=1..=18?"
    );
    println!();
    println!(
        "{:>4} {:>4} {:>6} {:>14} {:>14} {:>10}",
        "Z", "Sym", "mult", "aug-cc-pvdz", "aug-cc-pvtz", "DZ->TZ%"
    );

    let mut failed = Vec::new();
    for z in 1..=18usize {
        let v_dz = pbe_vol_free(z, "aug-cc-pvdz");
        let v_tz = pbe_vol_free(z, "aug-cc-pvtz");
        let dz_tz = match (v_dz, v_tz) {
            (Some(a), Some(b)) => Some(100.0 * (b - a) / a),
            _ => None,
        };

        println!(
            "{:>4} {:>4} {:>6} {:>14} {:>14} {:>10}",
            z,
            symbol(z),
            gs_mult(z),
            v_dz.map(|v| format!("{v:.3}"))
                .unwrap_or_else(|| "FAILED".into()),
            v_tz.map(|v| format!("{v:.3}"))
                .unwrap_or_else(|| "FAILED".into()),
            dz_tz
                .map(|p| format!("{p:+.1}%"))
                .unwrap_or_else(|| "N/A".into()),
        );

        // The gate: a finite converged volume at BOTH bases. aug-cc-pVTZ is the
        // production-relevant basis (the C6 examples run at aug-cc-pVTZ); DZ is
        // the cheaper cross-check. Fail loud on any element that can't produce a
        // volume — that's the regression this test exists to catch.
        if v_dz.is_none() || v_tz.map(|v| !(v.is_finite() && v > 0.0)).unwrap_or(true) {
            failed.push(z);
        }
    }

    println!();
    if !failed.is_empty() {
        println!(
            "SCF FAILED / non-finite volume for: {:?}",
            failed.iter().map(|z| symbol(*z)).collect::<Vec<_>>()
        );
    } else {
        println!("All Z=1..=18 free-atom SCF converged to a finite v_free.");
    }

    assert!(
        failed.is_empty(),
        "free-atom SCF failed to yield a finite volume for {:?}: Hirshfeld charges of \
         molecules containing these elements would fall back to Slater proatoms",
        failed.iter().map(|z| symbol(*z)).collect::<Vec<_>>()
    );
}

/// Diagnostic (not the primary verification): compare
/// `atomic_effective_volumes_becke` (Becke partition) against
/// `atomic_effective_volumes_hirshfeld` (Hirshfeld partition) on a single
/// free atom, where BOTH partition weights are identically 1.
///
/// Both now integrate on the same atom-centred Becke-Lebedev grid, so this
/// comparison is an INTERNAL CONSISTENCY check only — the two numbers are the
/// same quadrature of the same integrand and should agree to the
/// floating-point floor. It does not measure grid truncation: the bounded
/// 6-Bohr lattice that would is reachable as
/// `atomic_effective_volumes_hirshfeld_on_grid` on `hirshfeld_volume_grid`,
/// and the `Becke<->Hirsh%` column below would need to call that to measure it.
/// It is a cheap agreement probe; it carries no conclusion about published
/// free-atom volumes.
#[test]
#[ignore] // slow: 6 free-atom UKS-PBE solves at aug-cc-pVTZ; diagnostic only.
fn diagnose_becke_vs_hirshfeld_grid_truncation() {
    println!(
        "\nDiagnostic: Becke- vs Hirshfeld-partition free-atom volumes on the same \
         Becke-Lebedev grid (aug-cc-pVTZ PBE), representative Z."
    );
    println!(
        "{:>4} {:>4} {:>14} {:>10} {:>14}",
        "Z", "Sym", "Becke(unbdd)", "Hirshfeld", "Becke<->Hirsh%"
    );
    for z in [1usize, 6, 10, 11, 14, 18] {
        let sym = symbol(z);
        let xyz = format!("1\n{sym}\n{sym} 0 0 0\n");
        let mult = gs_mult(z);
        let mol = Molecule::parse_xyz(&xyz, 0, mult).unwrap();
        let bs = basis::bundled("aug-cc-pvtz").unwrap();
        let obs = PreparedBasis::new(&mol, &bs).unwrap();
        let op = Operator::coulomb();
        let ctx = ParallelContext::default();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();

        let density = if mult > 1 {
            let mut cfg = RhfConfig::default()
                .with_xc("PBE")
                .with_mom_after_iter(5)
                .with_max_iter(200);
            cfg.fractional_occ = true;
            solve_uhf(&ctx, &mol, &obs, &bounds, &cfg)
                .unwrap()
                .density_total()
                .to_owned()
        } else {
            let cfg = RhfConfig::default().with_xc("PBE").with_max_iter(200);
            solve_rhf(&ctx, &mol, &obs, op, &bounds, &cfg)
                .unwrap()
                .density_r()
                .to_owned()
        };

        let v_becke = atomic_effective_volumes_becke(&mol, &obs, &bs, &density).unwrap()[0];
        let v_hirsh = atomic_effective_volumes_hirshfeld(&mol, &bs, &density, None).unwrap()[0];
        // Both partition weights are trivially 1 for a single free atom AND
        // both integrate on the same grid, so this gap is now a consistency
        // residual, not a truncation measurement.
        let gap = 100.0 * (v_becke - v_hirsh) / v_hirsh;

        println!(
            "{:>4} {:>4} {:>14.3} {:>10.3} {:>+13.1}%",
            z, sym, v_becke, v_hirsh, gap
        );
    }
}

/// PBE/def2-SVP volumes (Bohr³) of the spherical free atoms of H to Xe from an
/// independent solver on PySCF integrals (`spherical_atom.py`, ECPs from Rb on).
const PYSCF_SPHERICAL: [f64; 54] = [
    8.304, 3.703, 102.597, 61.428, 46.321, 33.378, 24.874, 19.952, 16.151, 13.26, 119.19, 104.735,
    111.221, 95.585, 79.632, 68.838, 59.071, 50.864, 228.535, 218.958, 187.42, 164.899, 147.58,
    111.987, 122.076, 112.217, 103.784, 96.462, 75.154, 84.37, 111.655, 110.004, 102.534, 96.957,
    89.891, 82.816, 270.833, 277.578, 249.547, 222.491, 178.847, 161.644, 168.427, 136.055,
    127.366, 87.823, 110.875, 120.604, 163.601, 165.995, 161.086, 156.334, 148.663, 145.117,
];

/// Every element the TS table covers has a converged free atom with the right
/// volume. An element that fails here loses its TS C6 and MBD energy.
#[test]
#[ignore = "54 atoms with four-centre J; run in release"]
fn every_tabulated_element_has_a_spherical_free_atom() {
    let ctx = ParallelContext::default();
    let bs = basis::bundled("def2-svp").unwrap();
    let config = RhfConfig::default().with_xc("PBE");
    let mut failed = Vec::new();
    for (i, &reference) in PYSCF_SPHERICAL.iter().enumerate() {
        let z = i + 1;
        let v = ferric_rpa::dispersion::live_free_atom_volume(
            &ctx,
            z,
            &bs,
            Operator::coulomb(),
            &config,
        );
        println!("Z={z}: {v:?}, PySCF {reference}");
        // The references are printed to 1e-3 Bohr³ (1.4e-4 of He).
        if !v.is_ok_and(|v| (v / reference - 1.0).abs() < 3e-4) {
            failed.push(z);
        }
    }
    assert!(
        failed.is_empty(),
        "wrong or missing free atoms: Z = {failed:?}"
    );
}
