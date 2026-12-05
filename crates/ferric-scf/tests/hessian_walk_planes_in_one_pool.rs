//! The analytic Hessian's four-centre walks charge each of their memory
//! planes to the shared pool under its own name.
//!
//! The 2e skeleton (ERI second derivatives contracted with Γ) and the
//! first-order Fock matrices (ERI first derivatives contracted with D) both
//! run on `deriv_walk::QuartetWalk`. Until the bra-pair walk replaced it, each
//! stored and charged a flat `O(nsh⁴)` screened quartet list ("… screened
//! quartet list"); the skeleton also charged its window of group partials.
//! What each walk holds now, in charge order:
//!
//! * skeleton: Γ's density copies, the shell-block density bound, the
//!   shell-pair work list, one band of `(3N, 3N)` group partials;
//! * first-order Fock: the density bounds (J and K), the work list, the
//!   operands' layout copies, one band of stacked `(3N·nbf²)` group partials.
//!
//! Each test walks the pool capacity up and records which plane refuses at
//! each boundary (`plane_refusals::refusal_sequence`): deleting any one charge
//! removes its name from the sequence. The density is passed column-major so
//! the walk must copy it, which is what the density-copies plane charges.
//! The group partials are the one plane that narrows rather than refuses:
//! the smallest admitting pool holds one partial and reports the collapse.

use ferric_core::memory::pool::{clear_global, global, install_global, MemoryPool};
use ferric_core::memory::{reset_width_collapse_warnings, width_collapse_was_reported};
use ferric_core::parallel::ParallelContext;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::hessian::rij_support::{exact_j_skeleton, exact_k_first_order};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_testkit::molecules::water_xyz;
use ferric_testkit::pool::CleanSlot;
use ndarray::Array2;

#[path = "common/plane_refusals.rs"]
mod plane_refusals;

struct Fixture {
    natoms: usize,
    obs: PreparedBasis,
    bounds: SchwarzBounds,
    /// The converged density, column-major.
    d_cols: Array2<f64>,
}

fn fixture() -> Fixture {
    let mol = water_xyz();
    let bs = ferric_core::basis::bundled("6-31g").expect("6-31g");
    let obs = PreparedBasis::new(&mol, &bs).expect("prepared basis");
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).expect("schwarz");
    let scf = solve_rhf(
        &ParallelContext::default(),
        &mol,
        &obs,
        op,
        &bounds,
        &RhfConfig::default(),
    )
    .expect("SCF must converge");
    let d_cols = scf.density_r().clone().reversed_axes();
    assert!(!d_cols.is_standard_layout());
    // Fresh bounds: no SCF has recorded a contraction rotation on them, so the
    // walks run unrotated and the copies they charge are the layout copies.
    let bounds = SchwarzBounds::compute(op, &obs).expect("schwarz");
    Fixture {
        natoms: mol.atoms.len(),
        obs,
        bounds,
        d_cols,
    }
}

/// The refusal sequence of `run` and the checks common to both walks.
fn check_planes(plane: &str, parts: &[&str], run: &dyn Fn() -> Result<(), FerricError>) {
    install_global(MemoryPool::with_capacity_bytes(8_000_000_000));
    run().expect("ample pool must admit the walk");
    let peak = global().expect("pool").peak_bytes();
    clear_global();

    reset_width_collapse_warnings();
    let (seq, admit_min) = plane_refusals::refusal_sequence(peak, run);
    assert_eq!(
        seq,
        plane_refusals::expected(plane, parts),
        "the {plane} walk must charge each of its planes under its own name, \
         in this order; a missing name is a charge that was deleted"
    );
    assert!(
        admit_min < peak,
        "the smallest admitting pool ({admit_min} B) must be below the ample \
         run's peak ({peak} B): the band of group partials did not narrow"
    );
    assert!(
        width_collapse_was_reported(plane),
        "the {plane} band collapsed to one partial at {admit_min} B without a \
         warn_width_collapsed report"
    );
}

#[test]
fn each_hessian_skeleton_plane_is_charged_under_its_own_name() {
    let _s = CleanSlot::acquire();
    let fx = fixture();
    let run = || {
        exact_j_skeleton(
            &fx.obs,
            Operator::coulomb(),
            &fx.bounds,
            fx.natoms,
            &fx.d_cols,
        )
        .map(|_| ())
    };
    check_planes(
        "SCF Hessian 2e skeleton",
        &[
            "density copies",
            "shell-block density bound",
            "shell-pair work list",
            "group partials",
        ],
        &run,
    );
}

#[test]
fn each_first_order_fock_plane_is_charged_under_its_own_name() {
    let _s = CleanSlot::acquire();
    let fx = fixture();
    let run = || {
        exact_k_first_order(
            &fx.obs,
            Operator::coulomb(),
            &fx.bounds,
            fx.natoms,
            &fx.d_cols,
        )
        .map(|_| ())
    };
    check_planes(
        "SCF Hessian first-order Fock",
        &[
            "shell-block density bound",
            "shell-pair work list",
            "density copies",
            "group partials",
        ],
        &run,
    );
}
