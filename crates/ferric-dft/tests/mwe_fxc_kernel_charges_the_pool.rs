//! A dense f_xc kernel holds its AO planes' pool charge for its WHOLE LIFETIME.
//!
//! # The defect
//!
//! The three dense kernels (`LdaFxcKernel`, `GgaFxcKernel`, `MggaFxcKernel`)
//! keep χ and ∇χ — four `(nbf, npts)` planes — for as long as they live: a
//! Newton solve, a stability analysis, a Z-vector, a whole TDDFT run. They
//! were built through `eval_basis_and_grad_on_points`, whose
//! `check_ao_grid_budget` debits the pool and DROPS the guard at the end of
//! the statement, so the planes were credited back while still resident and
//! the next plane to ask saw a pool that looked empty (the composition failure
//! the pool exists to stop). The constructors now store the guard.
//!
//! This file calls the kernel constructors directly: nothing else on that path
//! touches the pool, so the reservation observed is the kernel's planes. Own
//! test binary: it installs a process-global pool.
//!
//! Reachability: the ample pool admits (and the charge is observed while the
//! kernel lives) before the tight pool is asked to refuse.

use ferric_core::basis;
use ferric_core::memory::pool::{clear_global, global, install_global, MemoryPool};
use ferric_core::mol::Molecule;
use ferric_dft::fxc::{
    dense_kernel_ao_elems, kernel_grid, AoCharge, FxcKernelError, GgaFxcKernel, LdaFxcKernel,
    MggaFxcKernel,
};
use ferric_dft::grid::AtomicGridConfig;
use ferric_dft::libxc::xc_def_from_name_nspin;
use ferric_testkit::pool::CleanSlot;

fn h2o() -> Molecule {
    Molecule::parse_xyz(
        "3\nH2O\nO 0 0 0\nH 0 0.7572 0.5868\nH 0 -0.7572 0.5868\n",
        0,
        1,
    )
    .unwrap()
}

/// `(charged bytes while alive, pool outstanding while alive)` for each
/// kernel, and the pool outstanding after it is dropped.
///
/// Mutation (applied and reverted, 2026-12-05): dropping the
/// `check_ao_grid_budget_reserved` guard right after taking it (holding an
/// inert one) leaves 0 bytes outstanding while the kernel is alive.
#[test]
fn dense_kernels_hold_their_ao_charge_while_alive_and_release_it_on_drop() {
    let _s = CleanSlot::acquire();
    let mol = h2o();
    let bs = basis::bundled("6-31g").unwrap();
    let cfg = AtomicGridConfig::default();
    let npts = kernel_grid(&mol, &cfg).unwrap().len();
    let nbf = ferric_dft::ao_grid::nbasis(&mol, &bs).unwrap();
    let want = dense_kernel_ao_elems(nbf, npts) * 8;
    install_global(MemoryPool::with_capacity_bytes(8_000_000_000));
    let pool = global().expect("pool");
    let def = |name: &str| xc_def_from_name_nspin(name, 2).unwrap();
    let check = |who: &str, charged: usize| {
        assert_eq!(
            charged, want,
            "{who}: the kernel holds its 4 planes' charge"
        );
        assert_eq!(
            pool.outstanding_bytes(),
            want,
            "{who}: the pool still carries them while the kernel lives"
        );
    };
    {
        let k = LdaFxcKernel::new(&mol, &bs, def("LDA"), &cfg).unwrap();
        check("LDA", k.charged_bytes());
    }
    assert_eq!(pool.outstanding_bytes(), 0, "LDA: released on drop");
    {
        let k = GgaFxcKernel::new(&mol, &bs, def("PBE"), &cfg).unwrap();
        check("GGA", k.charged_bytes());
    }
    assert_eq!(pool.outstanding_bytes(), 0, "GGA: released on drop");
    {
        let k = MggaFxcKernel::new(&mol, &bs, def("r2SCAN"), &cfg).unwrap();
        check("meta-GGA", k.charged_bytes());
    }
    assert_eq!(pool.outstanding_bytes(), 0, "meta-GGA: released on drop");
    // A caller-charged kernel holds nothing itself.
    {
        let grid = kernel_grid(&mol, &cfg).unwrap();
        let k = GgaFxcKernel::on_grid(&mol, &bs, def("PBE"), grid, AoCharge::Caller).unwrap();
        assert_eq!(k.charged_bytes(), 0);
        assert_eq!(pool.outstanding_bytes(), 0, "caller-charged: no debit");
    }
    clear_global();
}

/// A pool that cannot hold the planes, or an explicit `limit` below them,
/// refuses with [`FxcKernelError::OutOfBudget`] before they are allocated.
#[test]
fn dense_kernels_refuse_a_tight_pool_or_limit() {
    let _s = CleanSlot::acquire();
    let mol = h2o();
    let bs = basis::bundled("6-31g").unwrap();
    let cfg = AtomicGridConfig::default();
    let def = || xc_def_from_name_nspin("PBE", 2).unwrap();
    let grid = || kernel_grid(&mol, &cfg).unwrap();
    let want = dense_kernel_ao_elems(
        ferric_dft::ao_grid::nbasis(&mol, &bs).unwrap(),
        grid().len(),
    ) * 8;

    install_global(MemoryPool::with_capacity_bytes(8_000_000_000));
    let ok = GgaFxcKernel::on_grid(
        &mol,
        &bs,
        def(),
        grid(),
        AoCharge::Gate { limit: Some(want) },
    );
    assert!(ok.is_ok(), "a limit of exactly the planes admits them");
    drop(ok);
    let e = GgaFxcKernel::on_grid(
        &mol,
        &bs,
        def(),
        grid(),
        AoCharge::Gate {
            limit: Some(want - 1),
        },
    )
    .unwrap_err();
    assert!(matches!(e, FxcKernelError::OutOfBudget(_)), "{e}");
    clear_global();

    install_global(MemoryPool::with_capacity_bytes(want / 2));
    let e = GgaFxcKernel::on_grid(&mol, &bs, def(), grid(), AoCharge::GATE).unwrap_err();
    assert!(matches!(e, FxcKernelError::OutOfBudget(_)), "{e}");
    assert_eq!(global().unwrap().outstanding_bytes(), 0);
    clear_global();
}
