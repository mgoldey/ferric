//! GW's inverse-dielectric stack (n_quad x m x m f64) outlives the PDEP-RPA
//! run that charged it: Σc reads it through the whole QP sweep, beside
//! `b_full` and `m_proj`. These tests pin that it is charged for its life
//! (`budget::StackCharge`), that the guards compare against what it leaves,
//! and that evGW frees the old stack (and its charge) before the rebuild
//! allocates the next, instead of holding both.
//!
//! One process-wide pool: each test takes the lock BEFORE any work that can
//! charge it (the SCF and the standalone PDEP run included). Taking it only
//! around the pool's installation let the other test's PDEP pre-flight land
//! in this test's pool under the default multi-threaded harness: measured
//! 2026-12-06, 6/20 and 3/20 runs failed "G0W0 left bytes charged" with the
//! outstanding bytes labelled `PDEP-RPA preflight (... nvir=19 ...)` (the
//! other test's run), 0/20 with `--test-threads=1`.

use ferric_core::basis;
use ferric_core::memory::pool::{self, MemoryPool};
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_gw::budget::{self, StackCharge};
use ferric_gw::{run_gw, GwConfig, GwMethod};
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_rpa::config::{PdepRpaConfig, QuadratureConfig, QuadratureScheme};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use std::sync::{Mutex, MutexGuard, OnceLock};

fn lock() -> MutexGuard<'static, ()> {
    static L: OnceLock<Mutex<()>> = OnceLock::new();
    L.get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

/// A pool installed for this scope. The caller already holds [`lock`].
struct Installed;
impl Installed {
    fn new(capacity: usize) -> Self {
        pool::install_global(MemoryPool::with_capacity_bytes(capacity));
        Self
    }
    fn peak(&self) -> usize {
        pool::global().expect("installed").peak_bytes()
    }
}
impl Drop for Installed {
    fn drop(&mut self) {
        pool::clear_global();
    }
}

fn water() -> (
    Molecule,
    PreparedBasis,
    PreparedBasis,
    ferric_scf::ScfResult,
) {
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
    let rhf = solve_rhf(
        &ParallelContext::default(),
        &mol,
        &obs,
        op,
        &bounds,
        &RhfConfig::default(),
    )
    .unwrap();
    (mol, obs, dfbs, rhf)
}

fn pdep_cfg() -> PdepRpaConfig {
    PdepRpaConfig {
        quadrature: QuadratureConfig {
            scheme: QuadratureScheme::GaussLegendre,
            n_points: 16,
            u0: 0.5,
        },
        trunc_thresh: 0.0,
        // run_gw forces it; set here so the standalone RPA run matches.
        need_inv_dielectric_freq: true,
        ..Default::default()
    }
}

fn gw_cfg(method: GwMethod) -> GwConfig {
    GwConfig {
        method,
        qp_mos: Some(3..6),
        max_ev_iter: 2,
        ..Default::default()
    }
}

const ROOMY: usize = 8 << 30;

#[test]
fn the_stack_charge_holds_its_bytes_and_the_guards_see_the_rest() {
    let _serial = lock();
    let (mol, obs, dfbs, rhf) = water();
    let pdep = ferric_rpa::run_pdep_rpa(&mol, &obs, &dfbs, Operator::coulomb(), &rhf, &pdep_cfg())
        .unwrap();
    let stack_bytes = budget::inv_dielectric_stack_bytes(&pdep);
    let m = pdep.inv_dielectric_freq.as_ref().unwrap().modes();
    assert_eq!(stack_bytes, 16 * m * m * 8);

    let pool = Installed::new(ROOMY);
    let before = pool::global().unwrap().reservable_bytes();
    let charge = StackCharge::of(&pdep).unwrap();
    assert_eq!(charge.bytes(), stack_bytes);
    assert_eq!(
        before - pool::global().unwrap().reservable_bytes(),
        stack_bytes,
        "the stack is not charged to the pool"
    );
    // The two vector sets are counted beside it. Planted mistake: leave them out.
    assert_eq!(pool::global().unwrap().counted_bytes(), 2 * m * m * 8);
    assert_eq!(charge.beside(Some(10 * stack_bytes)), Some(9 * stack_bytes));
    assert_eq!(budget::budget_beside(Some(123), 0), Some(123));
    assert_eq!(budget::budget_beside(None, 0), None);
    drop(charge);
    assert_eq!(pool::global().unwrap().available_bytes(), before);
    drop(pool);
}

/// The dressing factor, the dressed modes and the two vector sets of W, four
/// `naux × naux` at full rank, are in the reported peak beside the stack and
/// `b_full`. Planted mistake: count none of them (the peak is short).
#[test]
fn the_carried_matrices_are_in_the_reported_peak() {
    let _serial = lock();
    let (mol, obs, dfbs, rhf) = water();
    let pool = Installed::new(ROOMY);
    let cfg = gw_cfg(GwMethod::G0W0);
    let op = Operator::coulomb();
    let done = run_gw(&mol, &obs, &dfbs, op, &rhf, &pdep_cfg(), &cfg, None);
    drop(done.unwrap());
    let naux = dfbs.nbasis();
    let need = (16 + 4) * naux * naux * 8 + budget::b_full_rows_bytes(naux, 3, obs.nbasis());
    let peak = pool.peak();
    assert!(peak >= need, "peak {peak} B of the {need} B held at once");
    assert_eq!(pool::global().unwrap().counted_bytes(), 0);
}

/// A capacity of exactly the stack and `b_full` holds them with everything that
/// is carried beside them, and the ledger says it went over. Planted mistake:
/// reserve `V^{-1/2}` or the vectors (the second plane is refused).
#[test]
fn the_carried_matrices_refuse_nothing() {
    let _serial = lock();
    let (mol, obs, dfbs, rhf) = water();
    let op = Operator::coulomb();
    let pdep = ferric_rpa::run_pdep_rpa(&mol, &obs, &dfbs, op, &rhf, &pdep_cfg()).unwrap();
    let naux = dfbs.nbasis();
    let square = naux * naux * 8;
    let hard = budget::inv_dielectric_stack_bytes(&pdep) + budget::b_full_bytes(naux, 9);
    let _pool = Installed::new(hard);
    let _stack = StackCharge::of(&pdep).unwrap();
    let _mo_b = ferric_gw::mo_b::MoB::from_parts(
        ndarray::Array3::zeros((naux, 9, 9)),
        ndarray::Array2::zeros((naux, naux)),
        naux,
        9,
        0,
        5,
        vec![0.0; 9],
    )
    .expect("the counted matrices must not refuse b_full");
    let ledger = pool::global().unwrap();
    assert_eq!(ledger.counted_bytes(), 3 * square);
    assert_eq!(ledger.over_budget_bytes(), Some(hard + 3 * square));
}

/// evGW's peak stays within `max(RPA peak + b_full, G0W0 peak)`: the rebuild
/// runs beside `b_full` only. Holding the old stack through the rebuild adds
/// a whole stack on top of the RPA peak, which already contains one.
#[test]
fn evgw_frees_the_old_stack_before_the_rebuild() {
    let _serial = lock();
    let (mol, obs, dfbs, rhf) = water();
    let op = Operator::coulomb();

    let rpa_peak = {
        let pool = Installed::new(ROOMY);
        let _ = ferric_rpa::run_pdep_rpa(&mol, &obs, &dfbs, op, &rhf, &pdep_cfg()).unwrap();
        pool.peak()
    };
    let peak_of = |method| {
        let pool = Installed::new(ROOMY);
        let _ = run_gw(
            &mol,
            &obs,
            &dfbs,
            op,
            &rhf,
            &pdep_cfg(),
            &gw_cfg(method),
            None,
        )
        .unwrap();
        // Evictable caches may stay behind; nothing else may.
        let p = pool::global().unwrap();
        assert_eq!(
            p.outstanding_bytes() - p.evictable_bytes(),
            0,
            "{method:?} left bytes charged:\n{}",
            p.occupancy_report()
        );
        pool.peak()
    };
    let g0w0_peak = peak_of(GwMethod::G0W0);
    let evgw_peak = peak_of(GwMethod::EvGw);

    let nbf = obs.nbasis();
    let naux = dfbs.nbasis();
    let b_full = budget::b_full_bytes(naux, nbf);
    let stack = 16 * naux * naux * 8;
    // Beside the rebuild: b_full, the modes it is rotated to and V^{-1/2}.
    let modes = 2 * naux * naux * 8;
    let bound = (rpa_peak + b_full + modes).max(g0w0_peak);
    assert!(
        evgw_peak <= bound,
        "evGW peak {evgw_peak} > bound {bound} (RPA {rpa_peak}, b_full {b_full}, \
         G0W0 {g0w0_peak}, one stack {stack})"
    );
    // Non-vacuous: holding both stacks would land above the bound.
    assert!(
        rpa_peak + b_full + stack > bound,
        "fixture cannot see a held stack"
    );
}
