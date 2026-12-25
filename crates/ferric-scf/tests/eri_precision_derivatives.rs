//! The HF gradient and Hessian use the integral precision of the energy.
//!
//! They ran at libint precision 1e-14 while the SCF ran at `ERI_PRECISION` =
//! 1e-20. On n-butane/cc-pVDZ that put the HF gradient 7.6e-12 Ha/Bohr off the
//! unscreened one; at 1e-20 it is 9e-16 off.
//!
//! `set_eri_precision` is process-wide, so this file holds a single test. A
//! derivative with a precision of its own does not follow the setting: its
//! result at 1e-14 then equals the one at 0, and the lower limits below fail.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::engine_pool::{set_eri_precision, ERI_PRECISION};
use ferric_integrals::operator::Operator;
use ferric_scf::gradient::rhf_gradient;
use ferric_scf::hessian::rhf_hessian_parts;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::ScfResult;
use ndarray::Array2;

struct System {
    mol: Molecule,
    prep: PreparedBasis,
    bounds: SchwarzBounds,
    cfg: RhfConfig,
    scf: ScfResult,
}

/// The converged cc-pVDZ RHF state, at the default precision.
fn system(name: &str) -> System {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../testdata/molecules");
    let mol = Molecule::load_xyz(&format!("{root}/{name}.xyz")).unwrap();
    let prep = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let cfg = RhfConfig::default()
        .with_energy_conv(1e-10)
        .with_density_conv(1e-8);
    let ctx = ParallelContext::default();
    let scf = solve_rhf(&ctx, &mol, &prep, op, &bounds, &cfg).unwrap();
    System {
        mol,
        prep,
        bounds,
        cfg,
        scf,
    }
}

/// Largest errors of `f` at precision 1e-14 and at the default, against
/// precision 0, all three on one converged state.
fn errors(what: &str, f: impl Fn() -> Array2<f64>) -> (f64, f64) {
    let at = |p: f64| {
        set_eri_precision(Some(p)).unwrap();
        f()
    };
    let (loose, default, exact) = (at(1e-14), at(ERI_PRECISION), at(0.0));
    set_eri_precision(Some(ERI_PRECISION)).unwrap();
    let miss = |x: &Array2<f64>| (x - &exact).iter().fold(0.0_f64, |m, d| m.max(d.abs()));
    let out = (miss(&loose), miss(&default));
    eprintln!(
        "{what} vs precision 0: at 1e-14 {:.2e}, default {:.2e}",
        out.0, out.1
    );
    out
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn hf_derivatives_use_the_shared_precision() {
    let op = Operator::coulomb();
    set_eri_precision(Some(ERI_PRECISION)).unwrap();

    let s = system("alkane_4");
    let (loose, default) = errors("butane HF gradient", || {
        rhf_gradient(&s.mol, &s.prep, op, &s.bounds, &s.scf, None).unwrap()
    });
    // Measured 7.6e-12 and 9e-16; each limit has a margin of 7 or more.
    assert!(loose > 1e-12, "the gradient ignores the setting: {loose:e}");
    assert!(default < 1e-14, "gradient off by {default:e} Ha/Bohr");

    // The second-derivative integrals alone: the response part also holds the
    // CPHF builds, which read the setting before.
    let s = system("cs2");
    let ctx = ParallelContext::default();
    let (loose, default) = errors("CS2 Hessian skeleton", || {
        rhf_hessian_parts(&ctx, &s.mol, &s.prep, op, &s.bounds, &s.scf, &s.cfg)
            .unwrap()
            .skeleton()
    });
    // Measured 4.5e-10 and 2.3e-13; each limit has a margin of 10.
    assert!(
        loose > 4.5e-11,
        "the Hessian ignores the setting: {loose:e}"
    );
    assert!(default < 2.3e-12, "Hessian off by {default:e} Ha/Bohr^2");
    set_eri_precision(None).unwrap();
}
