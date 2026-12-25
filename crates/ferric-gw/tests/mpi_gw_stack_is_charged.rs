//! `run_g0w0_mpi` keeps the PDEP inverse-dielectric stack (n_quad x m x m f64)
//! resident through the projection and the QP sweep, as `run_gw` does. It must
//! charge the stack for that life (`budget::StackCharge`), size `m_proj`
//! against what the stack leaves of the budget, and release every byte when it
//! returns. The serial driver's version of this is
//! `gw_stack_is_charged_for_its_life.rs`.
//!
//! Single process (`ParallelContext::default()`, no MPI world): the charge and
//! the guard do not depend on the rank count.
//!
//! One process-wide pool: every test takes the lock BEFORE any work that can
//! charge it (the SCF included), so nothing from another test lands in a pool
//! this one is reading.

#![cfg(feature = "mpi")]

use ferric_core::basis;
use ferric_core::memory::pool::{self, MemoryPool};
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_gw::budget;
use ferric_gw::mo_b::{self, MoB};
use ferric_gw::mpi_gw::run_g0w0_mpi;
use ferric_gw::{w_pdep, GwConfig, GwMethod};
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_rpa::config::{PdepRpaConfig, QuadratureConfig, QuadratureScheme};
use ferric_rpa::PdepRpaResult;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::ScfResult;
use ndarray::Array2;
use std::sync::{Mutex, MutexGuard, OnceLock};

fn lock() -> MutexGuard<'static, ()> {
    static L: OnceLock<Mutex<()>> = OnceLock::new();
    L.get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

struct Fixture {
    mol: Molecule,
    scf: ScfResult,
    mo_b: MoB,
    v: Array2<f64>,
    pdep: PdepRpaResult,
}

/// Built with NO pool installed, so nothing in it is charged: the only
/// charges a test then sees are the ones `run_g0w0_mpi` takes.
fn fixture() -> Fixture {
    let mol = Molecule::parse_xyz(
        "3\nH2O\nO 0 0 0.117790\nH 0 0.755453 -0.471161\nH 0 -0.755453 -0.471161\n",
        0,
        1,
    )
    .unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let scf = solve_rhf(
        &ParallelContext::default(),
        &mol,
        &obs,
        op,
        &bounds,
        &RhfConfig::default(),
    )
    .unwrap();
    let pcfg = PdepRpaConfig {
        quadrature: QuadratureConfig {
            scheme: QuadratureScheme::GaussLegendre,
            n_points: 16,
            u0: 0.5,
        },
        trunc_thresh: 0.0,
        need_inv_dielectric_freq: true,
        ..Default::default()
    };
    let pdep = ferric_rpa::run_pdep_rpa(&mol, &obs, &dfbs, op, &scf, &pcfg).unwrap();
    let mo_b = mo_b::build_full_b(&mol, &obs, &dfbs, op, &scf, 0, None).unwrap();
    let v = w_pdep::redress_eigenpotentials(&mo_b.v_inv_sqrt, &pdep.eigenpotentials).unwrap();
    Fixture {
        mol,
        scf,
        mo_b,
        v,
        pdep,
    }
}

fn run(
    f: &Fixture,
    budget: Option<usize>,
) -> Result<ferric_gw::GwResult, ferric_core::FerricError> {
    let cfg = GwConfig {
        method: GwMethod::G0W0,
        qp_mos: Some(3..6),
        memory_budget_bytes: budget,
        ..Default::default()
    };
    run_g0w0_mpi(
        &ParallelContext::default(),
        &f.mol,
        &f.scf,
        &f.mo_b,
        &f.v,
        f.pdep.clone(),
        3..6,
        &cfg,
        None,
    )
}

/// The projection guard compares `m_proj + b_full` against the budget LESS
/// the stack. The stack goes to scratch disk before a run is refused, so the
/// least budget holds two of its matrices: one byte short of those plus the
/// projection peak refuses, exactly that much runs, and gives the bits of the
/// run with the whole stack in memory. Without the stack charge (guard against
/// the whole budget) the one-byte-short budget runs, which is the mutation this
/// catches.
#[test]
fn m_proj_is_sized_beside_the_stack() {
    let _g = lock();
    let f = fixture();
    let stack = budget::inv_dielectric_stack_bytes(&f.pdep);
    let m = f.v.ncols();
    let on_disk = 2 * m * m * 8;
    let need = budget::projection_peak_bytes(m, f.mo_b.n_act, f.mo_b.naux);
    assert!(stack > on_disk && need > 0, "vacuous fixture");

    let short = run(&f, Some(on_disk + need - 1));
    assert!(
        short.is_err(),
        "a budget one byte short of two matrices ({on_disk} B) + projection ({need} B) must \
         refuse: they are resident beside m_proj"
    );
    let tight = run(&f, Some(on_disk + need)).expect("two matrices + projection exactly fit");
    let ample = run(&f, None).expect("unbudgeted");
    assert_eq!(tight.eps_qp, ample.eps_qp, "the stack's tier moved a bit");
}

/// Under a pool: the stack and `m_proj` are charged at once (the peak holds
/// both), and nothing stays charged after the driver returns.
#[test]
fn the_stack_is_charged_for_its_life_and_released() {
    let _g = lock();
    let f = fixture();
    let stack = budget::inv_dielectric_stack_bytes(&f.pdep);
    let m_proj = budget::m_proj_rows_bytes(f.v.ncols(), f.mo_b.n_rows(), f.mo_b.n_act);

    pool::install_global(MemoryPool::with_capacity_bytes(8 << 30));
    let r = run(&f, None);
    let p = pool::global().expect("installed");
    let (peak, left, evictable) = (p.peak_bytes(), p.outstanding_bytes(), p.evictable_bytes());
    let report = p.occupancy_report();
    pool::clear_global();
    let _ = r.expect("G0W0 (mpi) runs under an ample pool");

    assert!(
        peak >= stack + m_proj,
        "peak {peak} B < stack {stack} B + m_proj {m_proj} B: the stack is not charged \
         while m_proj is live"
    );
    assert_eq!(left - evictable, 0, "bytes left charged:\n{report}");
}
