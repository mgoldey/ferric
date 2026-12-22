//! The exact-J half of the COSX final pass refuses an interrupted J build.
//!
//! `DirectJ` returns `Ok` with a partial matrix when `INTERRUPT` is set, so
//! `final_pass_exact_j_delta` must check the flag itself, or a SIGINT would
//! turn into a wrong RIJCOSX energy on a result marked converged. Its own test
//! binary, because the flag is process-wide and would interrupt any test
//! running beside it.

use std::sync::atomic::Ordering;

use ferric_core::basis::bundled;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::cosx_k::{final_pass_exact_j_delta, FinalPassJ};
use ferric_scf::screening::SchwarzBounds;
use ndarray::Array2;

const WATER: &str = "3\nwater\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n";

#[test]
fn interrupted_exact_j_build_is_an_error() {
    let path = std::env::temp_dir().join("ferric_cosx_exact_j_interrupt_water.xyz");
    std::fs::write(&path, WATER).expect("write xyz");
    let mol = Molecule::load_xyz(path.to_str().expect("utf-8 path")).expect("water");
    let bs = bundled("sto-3g").expect("basis");
    let prep = PreparedBasis::new(&mol, &bs).expect("prep");
    let bounds = SchwarzBounds::compute(Operator::coulomb(), &prep).expect("schwarz");
    let ctx = ParallelContext::default();
    let n = prep.nbasis();
    let d = Array2::<f64>::eye(n);
    let j_scf = Array2::<f64>::zeros((n, n));
    let xj = FinalPassJ {
        d_total: &d,
        j_scf: &j_scf,
        bounds: &bounds,
        thresh: 1e-12,
    };
    // Control: uninterrupted, the build runs and the term is nonzero.
    let ok = final_pass_exact_j_delta(&ctx, &prep, usize::MAX, &xj).expect("uninterrupted");
    assert!(ok > 0.0, "control: exact-J term {ok:e}");
    ferric_core::INTERRUPT.store(true, Ordering::SeqCst);
    let interrupted = final_pass_exact_j_delta(&ctx, &prep, usize::MAX, &xj);
    ferric_core::INTERRUPT.store(false, Ordering::SeqCst);
    assert!(
        interrupted.is_err(),
        "an interrupted exact-J build returned {interrupted:?}"
    );
}
