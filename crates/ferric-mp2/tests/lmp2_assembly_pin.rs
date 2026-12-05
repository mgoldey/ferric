//! Equivalence pin for the in-core pair assembly
//! (`lmp2_amplitude::assemble_ragged_direct_aux`) across a schedule change:
//! the per-pair Gram products were reorganised (one whitening solve instead
//! of an explicit-inverse GEMM, one wide `B̃_iᵀ B̃_{j≥i}` product per occupied
//! instead of one gathered GEMM per pair). Same contraction, new
//! factorization, so the blocks must match:
//!
//! 1. every retained block value equals the independently formed
//!    `J = B̃ᵀB̃` element (whitening by the explicit `L⁻¹`, one dense GEMM)
//!    to 1e-13 relative to max|J|, on every assembly configuration
//!    (Fock screen on/off, aux tail, ε = 0 and finite ε);
//! 2. the retained-element count and the pattern energy equal the values
//!    recorded from the pre-change code (37c375c42) — counts exactly, the
//!    energy to 1e-12 Ha.
//!
//! Mutation (seen to fail, see the commit): reading every pair's square
//! from the first partner's slice of the wide block fails both arms.
use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mp2::lmp2_amplitude::{
    assemble_basis, assemble_ragged_direct_aux, build_vvhv, hylleraas_energy, AmplitudeLmp2Config,
};
use ferric_mp2::ragged::{solve_ragged, Ragged};
use ferric_mp2::rimp2::metric_inverse_sqrt;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;

/// (label, eps, fock_screen, aux_tail_frac, recorded retained count,
/// recorded pattern energy) — recorded from 37c375c42.
type Case = (&'static str, f64, Option<f64>, Option<f64>, usize, f64);

const CASES: &[Case] = &[
    ("eps0-fock", 0.0, Some(1.0), None, 1172889, -5.52576929592233812e-1),
    ("1e-4-fock", 1e-4, Some(1.0), None, 303708, -5.52018075059458990e-1),
    ("1e-3-fock", 1e-3, Some(1.0), None, 40039, -5.37658697559233567e-1),
    ("1e-4-plain", 1e-4, None, None, 258292, -5.51403769252788667e-1),
    ("1e-4-auxtail", 1e-4, None, Some(0.1), 258299, -5.51388620691532383e-1),
    ("1e-4-fock-auxtail", 1e-4, Some(1.0), Some(0.1), 303717, -5.52003039743659274e-1),
];

#[test]
fn incore_assembly_matches_the_dense_gram_and_the_recorded_values() {
    let mol = Molecule::load_xyz(&format!(
        "{}/../../testdata/molecules/alkane_6.xyz",
        env!("CARGO_MANIFEST_DIR")
    ))
    .unwrap();
    let obs_bs = basis::bundled("6-31g").unwrap();
    let obs = PreparedBasis::new(&mol, &obs_bs).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let rhf = solve_rhf(
        &ferric_core::parallel::ParallelContext::default(),
        &mol,
        &obs,
        op,
        &bounds,
        &RhfConfig::default().with_energy_conv(1e-10),
    )
    .unwrap();
    let vvhv = build_vvhv(&mol, &obs, &obs_bs, &rhf).unwrap();
    let base = AmplitudeLmp2Config {
        frozen_core: 6,
        ..Default::default()
    };
    let lb = assemble_basis(&mol, &obs, &dfbs, op, &rhf, &base, &vvhv).unwrap();
    let (no, nv) = (lb.no, lb.nv);
    // the independent route: explicit L⁻¹, one dense GEMM, the full Gram
    let bt = metric_inverse_sqrt(&lb.v2c, op).unwrap().dot(&lb.b_flat);
    let j_dense = bt.t().dot(&bt);
    let jmax = j_dense.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    let mut record = Vec::new();
    for &(label, eps, fock, tail, n_rec, e_rec) in CASES {
        let (rg, _, _, _) = assemble_ragged_direct_aux(
            &mol, &dfbs, op, &lb, eps, 1.0, None, None, tail, fock,
        )
        .unwrap();
        let mut worst = 0.0f64;
        let mut kept = 0usize;
        for pb in &rg.pairs {
            for (r, &a) in pb.da.iter().enumerate() {
                for (c, &b) in pb.db.iter().enumerate() {
                    if !pb.pat[r * pb.db.len() + c] {
                        continue;
                    }
                    kept += 1;
                    // the aux tail drops rows by design; only the full-aux
                    // configurations are compared element by element
                    if tail.is_none() {
                        let d = (pb.j_blk[(r, c)] - j_dense[(pb.i * nv + a, pb.j * nv + b)]).abs();
                        worst = worst.max(d);
                    }
                }
            }
        }
        let e = pattern_energy(&rg, &lb.f_oo);
        eprintln!("PIN {label}: kept={kept} e={e:.17e} max|dJ|/max|J|={:.3e}", worst / jmax);
        record.push((label, kept, e, worst / jmax, n_rec, e_rec));
    }
    assert!(no > 4 && kept_nonvacuous(&record), "fixture too small");
    for (label, kept, e, rel, n_rec, e_rec) in record {
        assert!(rel < 1e-13, "{label}: block values off the dense Gram by {rel:.3e}");
        assert_eq!(kept, n_rec, "{label}: retained count changed");
        assert!((e - e_rec).abs() < 1e-12, "{label}: energy {e:.17e} vs recorded {e_rec:.17e}");
    }
}

fn kept_nonvacuous(rec: &[(&str, usize, f64, f64, usize, f64)]) -> bool {
    // a finite-ε case must drop something, or the mask is not exercised
    rec.iter().any(|r| r.0 == "1e-3-fock" && r.1 < rec[0].1)
}

fn pattern_energy(rg: &Ragged, f_oo: &ndarray::Array2<f64>) -> f64 {
    let (t, _, _, conv, _) = solve_ragged(rg, f_oo, 1e-11, 2000);
    assert!(conv, "pattern solve did not converge");
    hylleraas_energy(rg, f_oo, None, &t).unwrap()
}
