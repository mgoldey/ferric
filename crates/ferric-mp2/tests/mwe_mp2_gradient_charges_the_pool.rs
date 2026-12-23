//! The RI-MP2 gradient's own MO-side planes are DEBITED against the pool.
//!
//! # What this covers, and what it deliberately does not
//!
//! `integral_response_gradient_3c2c` builds four tensors of its own on top of
//! the `Mp2Intermediates` handed to it:
//!
//!   `x_ov`, `y_ov`, `c_fit`  — each `(naux, nov)`
//!   `gamma_2c`               — `(naux, naux)`
//!
//! all four co-resident by the time the 2-centre block at the bottom runs.
//! Those are this function's to charge. The intermediates themselves
//! (`t2`, `b_ov`, `v_inv_sqrt`) are charged by their BUILDER through
//! `Mp2Intermediates::_charge`, so charging them again here would double-debit
//! one allocation — the mistake `Mp2Intermediates::uncharged` is named after.
//!
//! ## How they are isolated
//!
//! The stages before the response need more memory than the response does, so
//! no pool makes the whole gradient refuse on these four tensors. The tests
//! call `integral_response_gradient_3c2c` itself, on intermediates built
//! before the pool is installed: everything in the ledger is then this
//! function's, and its least plan is known from the shapes alone.

use ferric_core::basis;
use ferric_core::memory::pool::{clear_global, global, install_global, MemoryPool};
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mp2::gradient::{integral_response_gradient_3c2c, rimp2_gradient_analytical};
use ferric_mp2::rimp2::{compute_mp2_intermediates_ov_only, Mp2Intermediates, RiMp2Config};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_testkit::pool::CleanSlot;
use ndarray::Array2;

fn h2() -> Molecule {
    Molecule::parse_xyz("2\nH2\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap()
}

/// Everything the gradient needs, with the SCF converged OUTSIDE the pool
/// window so the ledger measures only the gradient.
struct Fixture {
    mol: Molecule,
    obs: PreparedBasis,
    dfbs: PreparedBasis,
    bounds: SchwarzBounds,
    rhf: ferric_scf::ScfResult,
    cfg: RiMp2Config,
}

fn h2o() -> Molecule {
    Molecule::parse_xyz("3\nH2O\nO 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587\n", 0, 1).unwrap()
}

fn fixture() -> Fixture {
    fixture_for(h2(), "sto-3g")
}

/// [`fixture`] with an explicit molecule and orbital basis, for the per-worker
/// probe, which needs a shape where the gradient's own planes -- not an
/// upstream tensor -- set the pool floor.
fn fixture_for(mol: Molecule, obs_name: &str) -> Fixture {
    let obs_bs = basis::bundled(obs_name).unwrap();
    let aux_bs = basis::bundled("cc-pvdz-ri").unwrap();
    let obs = PreparedBasis::new(&mol, &obs_bs).unwrap();
    let dfbs = PreparedBasis::new(&mol, &aux_bs).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let ctx = ParallelContext::default();
    let rhf = solve_rhf(&ctx, &mol, &obs, op, &bounds, &RhfConfig::default()).unwrap();
    Fixture {
        mol,
        obs,
        dfbs,
        bounds,
        rhf,
        cfg: RiMp2Config::default(),
    }
}

impl Fixture {
    fn gradient(&self) -> Result<Array2<f64>, FerricError> {
        rimp2_gradient_analytical(
            &self.mol,
            &self.obs,
            &self.dfbs,
            Operator::coulomb(),
            &self.bounds,
            &self.rhf,
            &self.cfg,
            None,
        )
    }

    /// The intermediates, built with no pool installed: nothing of theirs is
    /// in a ledger installed later.
    fn uncharged_intermediates(&self) -> Mp2Intermediates {
        compute_mp2_intermediates_ov_only(
            &self.mol,
            &self.obs,
            &self.dfbs,
            Operator::coulomb(),
            &self.rhf,
            &self.cfg,
        )
        .unwrap()
    }

    fn response(&self, inter: &Mp2Intermediates) -> Result<Array2<f64>, FerricError> {
        integral_response_gradient_3c2c(
            &self.mol,
            &self.obs,
            &self.dfbs,
            Operator::coulomb(),
            inter,
            self.rhf.mos_r(),
        )
    }

    /// From the shapes, bytes: the four tensors of the response (x_ov, y_ov
    /// and c_fit, `naux x nov` each, and gamma_2c, `naux x naux`), one x_ov
    /// worker (its amplitude block and band), and one worker's 3-centre slabs.
    fn response_bytes(&self) -> (usize, usize, usize) {
        let (naux, nbas) = (self.dfbs.nbasis(), self.obs.nbasis());
        let nocc = (self.mol.nelec() / 2) as usize;
        let nvir = nbas - nocc;
        let nov = nocc * nvir;
        let max_np = self.dfbs.shell_dims().iter().copied().max().unwrap();
        (
            (3 * naux * nov + naux * naux) * 8,
            nvir * (nov + naux) * 8,
            nbas * ((max_np + 2) * nbas + nvir) * 8,
        )
    }
}

/// `f` under a pool of `bytes` on `threads` workers: its result and the pool's
/// high-water.
fn in_pool<T: Send>(bytes: usize, threads: usize, f: impl FnOnce() -> T + Send) -> (T, usize) {
    let workers = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap();
    install_global(MemoryPool::with_capacity_bytes(bytes));
    let out = workers.install(f);
    let peak = global().expect("pool").peak_bytes();
    clear_global();
    (out, peak)
}

#[test]
fn the_mp2_gradient_debits_and_releases_the_pool() {
    let _s = CleanSlot::acquire();
    let fx = fixture();

    install_global(MemoryPool::with_capacity_bytes(8_000_000_000));
    fx.gradient().expect("an ample pool must admit");
    let peak = global().expect("pool").peak_bytes();
    let outstanding = global().expect("pool").outstanding_bytes();
    clear_global();

    assert!(peak > 0, "the MP2 gradient took NO reservation at all");
    assert_eq!(
        outstanding, 0,
        "the MP2 gradient leaked {outstanding} B -- every reservation must be \
         credited back when its tensor drops, or an optimization exhausts the \
         pool over its steps"
    );
}

/// Room for the four tensors and one x_ov worker admits and is used to the
/// byte; one byte less than the four tensors refuses, naming them.
#[test]
fn the_mo_side_gradient_planes_refuse_under_their_own_name() {
    let _s = CleanSlot::acquire();
    let fx = fixture_for(h2o(), "sto-3g");
    let inter = fx.uncharged_intermediates();
    let (planes, x_worker, _) = fx.response_bytes();

    let (ok, peak) = in_pool(planes + x_worker, 1, || fx.response(&inter));
    ok.expect("the least plan must be admitted");
    assert_eq!(peak, planes + x_worker, "the least plan is charged exactly");

    let (short, _) = in_pool(planes + x_worker - 1, 1, || fx.response(&inter));
    short.expect_err("one byte under the least plan must refuse");

    let (tight, _) = in_pool(planes - 1, 1, || fx.response(&inter));
    let msg = tight
        .expect_err("a pool below the four tensors must refuse")
        .to_string();
    assert!(
        msg.contains("RI-MP2 gradient x_ov/y_ov/c_fit + gamma_2c"),
        "the refusal must name the response's own tensors; got: {msg}"
    );
}

/// The least pool the whole gradient of water/STO-3G runs in, bytes.
const GRADIENT_LEAST: usize = 170_376;

/// Workers beyond the first never decide admission.
///
/// Their number reads `rayon::current_num_threads()`, which is not
/// configuration: a hard charge on it would accept a job on 4 workers and
/// refuse it on 12. The response runs at its least plan on any number of
/// workers, with less room left than one 3-centre slab, so a hard charge of the
/// slabs would refuse there. The whole gradient has one least pool, to the
/// byte, whatever the number of workers.
#[test]
fn the_per_worker_transient_charge_does_not_refuse_a_job_that_fits() {
    let _s = CleanSlot::acquire();
    let fx = fixture_for(h2o(), "sto-3g");
    let inter = fx.uncharged_intermediates();
    let (planes, x_worker, slabs) = fx.response_bytes();
    // The x_ov worker is gone when the slabs are charged.
    assert!(
        slabs > x_worker,
        "not discriminating: one worker's slabs ({slabs} B) fit in the {x_worker} B left over"
    );
    for threads in [1, 2, 4, 12] {
        let (got, peak) = in_pool(planes + x_worker, threads, || fx.response(&inter));
        got.unwrap_or_else(|e| panic!("{threads} workers refused the least plan: {e}"));
        assert_eq!(peak, planes + x_worker, "{threads} workers");

        let runs = |bytes: usize| in_pool(bytes, threads, || fx.gradient()).0.is_ok();
        if !runs(GRADIENT_LEAST) || runs(GRADIENT_LEAST - 1) {
            let (mut lo, mut hi) = (1, 1 << 30);
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                if runs(mid) {
                    hi = mid;
                } else {
                    lo = mid + 1;
                }
            }
            panic!("{threads} workers: the least pool is {hi} B, not {GRADIENT_LEAST} B");
        }
    }
}
