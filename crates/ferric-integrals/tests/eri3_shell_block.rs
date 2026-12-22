//! `eri3_shell_block`: the cost is the block's (shell triples counted
//! exactly; alone in this process, so the global counter is not shared), the
//! whole-basis block is the dense tensor, and the parallel fill equals the
//! serial one bit for bit.
use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_integrals::threeindex::{
    eri3_shell_block, eri3_tensor, eri3_triple_count, reset_eri3_triple_count,
};

fn setup() -> (PreparedBasis, PreparedBasis) {
    let mol = Molecule::load_xyz("../../testdata/molecules/alkane_3.xyz").unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("def2-svp").unwrap()).unwrap();
    let aux = PreparedBasis::new(&mol, &basis::bundled("def2-universal-jkfit").unwrap()).unwrap();
    (obs, aux)
}

fn in_pool<T: Send>(n_threads: usize, f: impl FnOnce() -> T + Send) -> T {
    rayon::ThreadPoolBuilder::new()
        .num_threads(n_threads)
        .build()
        .unwrap()
        .install(f)
}

#[test]
fn eri3_shell_block_cost_and_full_equivalence() {
    let (obs, aux) = setup();
    let op = Operator::erf(0.3);
    let nsh = obs.nshells();

    // Cost: left = shells 0..4, right = 2..9 share shells 2 and 3. Unique
    // unordered pairs: 4·7 ordered minus the one mirrored pair {2, 3}.
    let (left, right): (Vec<usize>, Vec<usize>) = ((0..4).collect(), (2..9).collect());
    reset_eri3_triple_count();
    let _ = eri3_shell_block(op, &obs, &aux, &left, &right).unwrap();
    assert_eq!(eri3_triple_count(), aux.nshells() * (4 * 7 - 1));

    // Equal sides: n(n+1)/2 pairs, as the dense fill's s1 ≥ s2 triangle.
    let sym: Vec<usize> = (0..6).collect();
    reset_eri3_triple_count();
    let _ = eri3_shell_block(op, &obs, &aux, &sym, &sym).unwrap();
    assert_eq!(eri3_triple_count(), aux.nshells() * 21);

    // Whole basis on both sides: the dense tensor, serial and parallel (this
    // block clears the parallel threshold). Not bit for bit: the dense fill
    // writes a diagonal shell pair (s, s) twice and keeps (P|s s)[j, i] at
    // (i, j), libint's block is symmetric only to rounding. The parallel
    // fill IS bit-identical to the serial one.
    let all: Vec<usize> = (0..nsh).collect();
    let dense = eri3_tensor(op, &obs, &aux).unwrap();
    let serial = in_pool(1, || eri3_shell_block(op, &obs, &aux, &all, &all).unwrap());
    assert_eq!(serial.dim(), dense.dim());
    let max_diff = serial
        .iter()
        .zip(dense.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(max_diff < 1e-13, "block vs dense: max diff {max_diff:e}");
    let parallel = in_pool(4, || eri3_shell_block(op, &obs, &aux, &all, &all).unwrap());
    let n_diff = serial
        .iter()
        .zip(parallel.iter())
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    assert_eq!(n_diff, 0, "parallel vs serial: {n_diff} elements differ");
}
