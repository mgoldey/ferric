//! The memory charge of the dressed GW tensor follows its allocation when the
//! SCF dropped a function. Its own binary: it installs the process pool.

#[path = "../../ferric-scf/tests/lindep_common/mod.rs"]
mod lindep_common;

use ferric_core::memory::pool::{install_global, MemoryPool};
use ferric_gw::mo_b::build_full_b;
use ferric_testkit::lindep::water;
use ferric_testkit::pool::CleanSlot;
use lindep_common::{op, pair};

#[test]
fn dressed_tensor_is_charged_at_the_retained_shape() {
    let _slot = CleanSlot::acquire();
    let cases = pair(&water());
    let held = [0, 1].map(|k| {
        let c = &cases[k];
        let pool = MemoryPool::with_capacity_bytes(2_000_000_000);
        let _ = install_global(pool.clone());
        let before = pool.outstanding_bytes();
        let b = build_full_b(&c.mol, &c.obs, &c.dfbs, op(), &c.scf, 0, None).unwrap();
        let held = pool.outstanding_bytes() - before;
        assert!(held >= b.b_full.len() * std::mem::size_of::<f64>());
        held
    });
    assert_eq!(held[0], held[1], "same retained space, same charge");
}
