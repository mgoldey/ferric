//! The 3-index fills skip the shell pairs whose libint2 primitive list is
//! empty. References here call the engine for every triple, so they never see
//! the skip. One test function: the triple counter is process-wide.
use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::engine::Engine;
use ferric_integrals::engine_pool::DF_ERI_PRECISION;
use ferric_integrals::operator::{Operator, OperatorKind};
use ferric_integrals::shell_pairs::{packed_len, Triangle};
use ferric_integrals::threeindex::{
    eri3_shell_block, eri3_tensor, eri3_triple_count, reset_eri3_triple_count,
};
use ndarray::Array3;

/// `(P|μν)` from one engine call per triple, no pair skipped.
fn every_triple(op: Operator, obs: &PreparedBasis, aux: &PreparedBasis) -> Array3<f64> {
    let mut eng = Engine::new_3center(op, obs, aux, DF_ERI_PRECISION).unwrap();
    let (d, o) = (obs.shell_dims(), obs.shell_offsets());
    let mut t = Array3::zeros((aux.nbasis(), obs.nbasis(), obs.nbasis()));
    for sp in 0..aux.nshells() {
        let p0 = aux.shell_offsets()[sp];
        for (a, b) in Triangle::Lower.pairs(obs.nshells()) {
            let Some(block) = eng.compute_eri3(obs, aux, sp, a, b) else {
                continue;
            };
            for p in 0..aux.shell_dims()[sp] {
                for i in 0..d[a] {
                    for j in 0..d[b] {
                        let v = block[(p * d[a] + i) * d[b] + j];
                        t[(p0 + p, o[a] + i, o[b] + j)] = v;
                        t[(p0 + p, o[b] + j, o[a] + i)] = v;
                    }
                }
            }
        }
    }
    t
}

#[test]
fn skipped_pairs_are_the_engines_nulls_and_the_fill_is_unchanged() {
    let mol = Molecule::load_xyz("../../testdata/molecules/alkane_6.xyz").unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("def2-svp").unwrap()).unwrap();
    let aux = PreparedBasis::new(&mol, &basis::bundled("def2-universal-jkfit").unwrap()).unwrap();
    let (nsh, naux_sh) = (obs.nshells(), aux.nshells());

    let ops = [
        Operator::coulomb(),
        Operator::erf(0.3),
        Operator::erfc(0.3),
        Operator::composite(&[
            (0.25, OperatorKind::Coulomb, 0.0),
            (0.75, OperatorKind::ErfCoulomb, 0.3),
        ]),
    ];
    for op in ops {
        let mut eng = Engine::new_3center(op, &obs, &aux, DF_ERI_PRECISION).unwrap();
        let empty = eng.empty_pairs(&obs);
        // Not vacuous: the tight core pairs of carbons 2.5 Å and more apart.
        let n_empty = empty.len();
        assert!(n_empty > 100, "{:?}: only {n_empty} empty pairs", op.kind);
        assert!(n_empty < packed_len(nsh) / 2);
        for (a, b) in Triangle::Lower.pairs(nsh) {
            if !empty.contains(a, b) {
                continue;
            }
            assert!(empty.contains(b, a));
            for sp in 0..naux_sh {
                assert!(eng.compute_eri3(&obs, &aux, sp, a, b).is_none());
                assert!(eng.compute_eri3(&obs, &aux, sp, b, a).is_none());
            }
        }

        let want = every_triple(op, &obs, &aux);
        reset_eri3_triple_count();
        let got = eri3_tensor(op, &obs, &aux).unwrap();
        assert_eq!(
            eri3_triple_count(),
            naux_sh * (packed_len(nsh) - n_empty),
            "the fill hands over every triple but those of the empty pairs"
        );
        // The same engine calls store the same values; a skipped block is 0.
        assert!(got == want, "{:?}: the skip changed the tensor", op.kind);

        // The rectangular fill, whose pairs come in both orders.
        let (left, right): (Vec<usize>, Vec<usize>) = ((0..nsh / 2).collect(), (4..nsh).collect());
        let block = eri3_shell_block(op, &obs, &aux, &left, &right).unwrap();
        let (n_l, r0) = (obs.shell_offsets()[nsh / 2], obs.shell_offsets()[4]);
        let slice = want.slice(ndarray::s![.., ..n_l, r0..]);
        // Diagonal shell pairs: libint's block is symmetric only to rounding.
        let diff = (&block - &slice).iter().fold(0.0f64, |m, x| m.max(x.abs()));
        assert!(diff < 1e-13, "{:?}: shell block off by {diff:e}", op.kind);
    }

    // The precision in force decides, and each basis remembers more than one.
    let at = |p: f64| {
        Engine::new_3center(Operator::coulomb(), &obs, &aux, p)
            .unwrap()
            .empty_pairs(&obs)
    };
    let (loose, tight, off) = (at(1e-14), at(1e-20), at(0.0));
    assert!(off.is_empty(), "precision 0 screens no primitive");
    assert!(!tight.is_empty() && tight.len() < loose.len());
    for (a, b) in Triangle::Lower.pairs(nsh) {
        assert!(loose.contains(a, b) || !tight.contains(a, b));
    }
    assert_eq!(at(1e-14).len(), loose.len());

    // A terfc engine never reports any (needs its tables; none, no check).
    if let Ok(eng) = Engine::new_3center(Operator::terfc(2.0), &obs, &aux, DF_ERI_PRECISION) {
        assert!(eng.empty_pairs(&obs).is_empty());
    }
}
