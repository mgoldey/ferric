//! The 3-center derivative pass of the DF gradients is admitted with ONE
//! worker's weight slab and widens into what the pool has left.
//!
//! Catches: one slab charged per thread, which refused at eight threads a pool
//! that ran at one. The gradient has the same bits at every width.
//!
//! In its own binary: it installs the process memory pool, which every test of
//! one binary shares.

use ferric_core::basis;
use ferric_core::memory::pool::{clear_global, install_global, MemoryPool};
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::df_gradient::dfg_3c_j_pass_for_test;
use ferric_testkit::pool::CleanSlot;
use ndarray::{Array1, Array2};

#[test]
fn the_slab_admission_does_not_read_the_thread_count() {
    let _slot = CleanSlot::acquire();
    let mol = ferric_testkit::molecules::water_xyz();
    let bs = |name: &str| PreparedBasis::new(&mol, &basis::bundled(name).unwrap()).unwrap();
    let (obs, aux) = (bs("cc-pvdz"), bs("def2-universal-jkfit"));
    let n = obs.nbasis();
    let c = Array1::from_shape_fn(aux.nbasis(), |p| 0.1 + 0.03 * (p % 7) as f64);
    let d = Array2::from_shape_fn((n, n), |(i, j)| 1.0 / (1.0 + (i + j) as f64));
    let max = |p: &PreparedBasis| p.shell_dims().iter().copied().max().unwrap();
    let one = max(&aux) * (n * n + max(&obs) * max(&obs)) * 8;
    assert!(
        aux.nshells() > 8,
        "vacuous: eight threads would not all work"
    );
    let at = |threads: usize, capacity: usize| {
        install_global(MemoryPool::with_capacity_bytes(capacity));
        let g = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                dfg_3c_j_pass_for_test(mol.atoms.len(), (&obs, &aux, Operator::coulomb()), &c, &d)
            });
        clear_global();
        g.ok()
    };
    let ample = at(1, usize::MAX).unwrap();
    assert!(ample.iter().any(|x| x.abs() > 1e-3), "vacuous gradient");
    for threads in [1, 8] {
        assert!(at(threads, one - 1).is_none(), "{threads} threads");
        for capacity in [one, 3 * one, 8 * one] {
            assert_eq!(
                at(threads, capacity).as_ref(),
                Some(&ample),
                "{threads} threads"
            );
        }
    }
}
