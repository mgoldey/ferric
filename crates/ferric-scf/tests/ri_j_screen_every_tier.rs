//! RI-J keeps the same shell pairs wherever its integrals live: the
//! compressed tensor in memory, every pair on disk or recomputed, and
//! Split-RI-J, which stores none (what `jk_storage = "auto"` moves to when
//! memory is short).
//!
//! The screen runs at 1e-6, where what it leaves out is orders of magnitude
//! above rounding, so a tier with another keep set shows.
//!
//! MUTATION 1: make `DfJ::leave_out_dropped` leave `dropped` empty: `disk` and
//! `direct` go RED. MUTATION 2: skip the aux shells with `Q_AB · Q_K <= thresh`
//! in `SplitRiJ`'s passes (the screen it had until 2026-12-24): `split` goes
//! RED.
//!
//! Own binary: it sets the process-global `jk_storage`.

use ferric_core::basis;
use ferric_core::gpu::DeviceSite;
use ferric_core::mol::Molecule;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_integrals::three_index_source::{set_jk_storage, JkStorage};
use ferric_scf::df_j::{DfJ, RiJPrecision};
use ferric_scf::fock::JBuilder;
use ferric_scf::split_rij::SplitRiJ;
use ndarray::Array2;

const THRESH: f64 = 1e-6;

fn max_diff(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    assert!(a.iter().chain(b).all(|v| v.is_finite()));
    a.iter()
        .zip(b)
        .fold(0.0, |m, (x, y)| f64::max(m, (x - y).abs()))
}

#[test]
fn every_ri_j_tier_keeps_the_same_shell_pairs() {
    let mol = Molecule::load_xyz("../../testdata/molecules/alkane_4.xyz").unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("def2-svp").unwrap()).unwrap();
    let aux = basis::bundled("def2-universal-jkfit").unwrap();
    let aux = PreparedBasis::new(&mol, &aux).unwrap();
    let op = Operator::coulomb();
    let n = obs.nbasis();
    // Symmetric, with weight on the far pairs the screen drops.
    let d = Array2::from_shape_fn((n, n), |(i, j)| 1.0 / (1.0 + i.abs_diff(j) as f64));
    let build = |storage: JkStorage, thresh: f64| {
        set_jk_storage(Some(storage));
        let site = DeviceSite::plain(n);
        let (budget, f64_) = (1usize << 32, RiJPrecision::F64);
        let j = DfJ::new_for_jk(op, &mol, &obs, &aux, budget, None, thresh, f64_, site);
        set_jk_storage(None);
        j.unwrap()
    };
    let one = |b: &mut dyn JBuilder| {
        let mut j = Array2::from_elem((n, n), f64::NAN);
        b.build(&d, &mut j).unwrap();
        j
    };
    let mut held = build(JkStorage::Memory, THRESH);
    assert!(held.is_pair_screened(), "the reference is not screened");
    let reference = one(&mut held);
    let unscreened = one(&mut build(JkStorage::Memory, 0.0));
    let lost = max_diff(&reference, &unscreened);
    assert!(lost > 1e-8, "vacuous: the screen changes J by {lost:e}");

    for storage in [JkStorage::Disk, JkStorage::Direct] {
        let mut b = build(storage, THRESH);
        assert!(
            !b.is_pair_screened(),
            "{storage}: holds the compressed tensor"
        );
        let err = max_diff(&one(&mut b), &reference);
        assert!(err < 1e-10, "{storage}: J moved by {err:e}");
        // The lockstep pass of several densities.
        for j in b.build_many(&[&d, &d]).unwrap() {
            let err = max_diff(&j, &reference);
            assert!(err < 1e-10, "{storage}, many densities: J moved by {err:e}");
        }
    }
    let err = max_diff(
        &one(&mut SplitRiJ::new(op, &obs, &aux, THRESH).unwrap()),
        &reference,
    );
    assert!(err < 1e-10, "split: J moved by {err:e}");
}
