//! Validation (weekly): the k-point UKS meta-GGA stress on the RS-GDF J against
//! PySCF 2.15.1's own meta-GGA stress (#492, "PySCF `kuks_stress` supports
//! meta-GGA").
//!
//! WHAT PYSCF SUPPORTS (MEASURED 2026-12-01, PySCF 2.15.1, H3 doublet, SCAN,
//! `KUKS` 1x1x2; `scripts/probe_pyscf_mgga_deriv_support.py` reruns it):
//!
//! | J/K                     | energy | `kuks_stress.kernel` | `Gradients().kernel()` (force) |
//! |-------------------------|--------|----------------------|--------------------------------|
//! | FFTDF                   | yes    | yes                  | NotImplementedError            |
//! | GDF                     | yes    | AssertionError       | NotImplementedError            |
//! | RSGDF                   | yes    | AssertionError       | NotImplementedError            |
//!
//! So PySCF has a meta-GGA STRESS (not a force), and only on its exact-J
//! FFTDF; it has neither on a density-fitted J. The comparable quantity for
//! ferric's RS-GDF route is therefore PySCF's FFTDF stress, which differs from
//! any fitted J's by the FIT ERROR of the aux basis (ferric's exact-aux limit
//! needs pair-midpoint aux sites, which have no derivative). This file pins the
//! gap, and shows the dense-AFT J (exact J) agrees to the existing 1e-9 pin
//! (`validation_pbc_kuxc_mgga.rs`).

mod common;
#[path = "kuks_mgga_rsgdf_support/mod.rs"]
mod support;

use ferric_pbc::kxcgrad::KXcGrid;
use support::*;

fn pin(f: &str) -> [[f64; 3]; 3] {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../testdata/reference/pbc_h3_sto3g_kuks_stress_mgga.json"
    );
    let doc: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).expect("reference json")).unwrap();
    let mut want = [[0.0; 3]; 3];
    for (i, row) in want.iter_mut().enumerate() {
        for (j, x) in row.iter_mut().enumerate() {
            *x = doc["rows"][f]["sigma"][i][j].as_f64().expect("entry");
        }
    }
    want
}

/// Bar on the RS-GDF sigma vs PySCF's FFTDF sigma (Hartree/Bohr^3): the FIT
/// ERROR of the et-sp aux. MEASURED 1.30e-5 (SCAN) / 1.36e-5 (r2SCAN) with
/// the energy 1.4e-4 Ha above PySCF's; the dense-AFT J (exact J) on the same
/// cell and grid is 5.7e-11 / 7.7e-11 from PySCF, so the gap is the fit, not
/// the stress. 4x headroom; the tau / spin defects miss by > 1e-4 (below).
const FIT_GAP_BAR: f64 = 5e-5;
/// A defect must miss PySCF's sigma by more than this (the smallest
/// measured defect miss is printed by the test).
const MUTANT_MISS: f64 = 1e-4;

/// The RS-GDF stress of `f` is PySCF's to the fit error, the dense-AFT one is
/// PySCF's, and every defect misses it.
fn check_against_pyscf(f: &str) {
    use ferric_pbc::kuxcstress::KUStressMutation as U;
    use ferric_pbc::kxcstress::KXcStressMutation as X;
    let want = pin(f);
    let fx = fixture(
        h_cell(&H3),
        [1, 1, 2],
        f,
        Jk::Gdf,
        KXcGrid::Uniform([61; 3]),
    );
    assert!(spin_asymmetry(&fx) > 0.1, "not polarized");
    let s = stress(&fx, None, None);
    let d = mdiff(&s.sigma, &want);
    eprintln!("{f} RS-GDF vs PySCF FFTDF: |sigma - pyscf| {d:.3e}");
    assert!(d < FIT_GAP_BAR, "{f}: {d:e}");
    // The fit error is real (not a vacuous pin): the dense-AFT J is much closer.
    let dense = fixture(
        h_cell(&H3),
        [1, 1, 2],
        f,
        Jk::Dense,
        KXcGrid::Uniform([61; 3]),
    );
    let dd = mdiff(&stress(&dense, None, None).sigma, &want);
    eprintln!("{f} dense-AFT vs PySCF FFTDF: |sigma - pyscf| {dd:.3e}");
    assert!(
        dd < 1e-9 && d > 1e3 * dd,
        "{f}: dense {dd:e} vs rsgdf {d:e}"
    );
    for (name, x, sm) in [
        ("NoTauStrain", Some(X::NoTauStrain), None),
        ("TauSpinSwap", None, Some(U::TauSpinSwap)),
        ("TauDropBeta", None, Some(U::TauDropBeta)),
        ("TauTotalBothChannels", None, Some(U::TauTotalBothChannels)),
        ("PulayJOneSpin", None, Some(U::PulayJOneSpin)),
    ] {
        let m = mdiff(&stress(&fx, x, sm).sigma, &want);
        eprintln!("  {f} {name} vs PySCF: {m:.2e}");
        assert!(m > MUTANT_MISS, "{f} {name}: {m:e}");
    }
}

#[test]
#[ignore = "validation: k-UKS SCAN stress on RS-GDF vs PySCF FFTDF kuks_stress (61^3, H3 1x1x2)"]
fn scan_rsgdf_stress_is_pyscf_fftdf_stress_to_the_fit_error_and_the_defects_miss_it() {
    check_against_pyscf("SCAN");
}

#[test]
#[ignore = "validation: k-UKS r2SCAN stress on RS-GDF vs PySCF FFTDF kuks_stress (61^3, H3 1x1x2)"]
fn r2scan_rsgdf_stress_is_pyscf_fftdf_stress_to_the_fit_error_and_the_defects_miss_it() {
    check_against_pyscf("R2SCAN");
}
