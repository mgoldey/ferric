//! The closed-shell PDEP-RPA energy on the aux-basis log-det route and the
//! rs-mp2-rpa scans (closed and open shell) debit the shared pool for EXACTLY
//! their plans, written out here from the shapes rather than through the
//! `budget` functions under test:
//!
//! * log-det route (`run_pdep_rpa_energy`, `trunc_thresh = 0`): the hard
//!   planes `3 naux² + naux·nov` (metric buffers, `b_ov`), then the larger of
//!   the per-worker scratch `W·(naux·nov + naux²)` at full width and the AO
//!   tensor `naux·nao²` that `ThreeIndexSource` charges while `b_ov` streams
//!   out of it (the AO tensor is dropped before the loop). No static
//!   eigensolve planes and no route-level `naux²` (the keep-all certificate's
//!   ε̃(0) was withdrawn in dbc5e9ace).
//! * closed-shell scan, default configuration: the persistent planes plus the
//!   dRPA phase, which on the log-det route is the per-worker scratch alone.
//! * open-shell scan (UHF): both spins' persistent planes plus the
//!   spin-summed dRPA: ONE `ε̃(0)` and its eigenvectors (`2 naux²`), one set
//!   of outputs (`2 naux·m`), both projections `y_σ` (`m·nov_σ`), and the
//!   loop's per-worker `(naux, nov_max) + 2 naux²`.
//!
//! Water/STO-3G with cc-pVTZ-RI: the aux basis is wide against the orbital
//! basis, so the dRPA planes dominate the AO-tensor build phase in both scans
//! (asserted, so a fixture drift fails loudly instead of measuring the wrong
//! phase). Each run is under an installed pool of ample capacity and an ample
//! explicit budget (full panel width); the pool's high-water mark is the
//! largest charge held during the call.
//!
//! Mutations this catches: the route-level `naux²` re-added to the log-det
//! charge; the scan's dRPA charged for the static route; the open-shell
//! eigensolve planes summed per spin (`2 naux² + 2 naux·m` too many).
//!
//! ONE test: the pool is process-global.

use ferric_core::basis;
use ferric_core::memory::pool::{clear_global, install_global, MemoryPool};
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_rpa::energy_route::{run_pdep_rpa_energy, RpaEnergyRoute};
use ferric_rpa::rs_mp2_rpa::{
    rs_mp2_lr_rpa_scan, scan_charge_for, scan_peak_bytes, RsMp2RpaConfig, RsMp2RpaFormulation,
};
use ferric_rpa::PdepRpaConfig;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;

const F64: usize = 8;
const AMPLE: usize = 1 << 36;
const THREADS: usize = 2;
const XYZ: &str = "3\nh2o\nO 0 0 0.117790\nH 0 0.755453 -0.471161\nH 0 -0.755453 -0.471161\n";

fn charged<T>(f: impl FnOnce() -> T) -> usize {
    let pool = MemoryPool::with_capacity_bytes(AMPLE);
    install_global(pool.clone());
    let out = f();
    clear_global();
    drop(out);
    pool.peak_bytes()
}

struct Sys {
    mol: Molecule,
    obs: PreparedBasis,
    dfbs: PreparedBasis,
    scf: ferric_scf::ScfResult,
}

fn water(charge: i32, mult: usize) -> Sys {
    let mol = Molecule::parse_xyz(XYZ, charge, mult).unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("sto-3g").unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvtz-ri").unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let ctx = ParallelContext::default();
    let scf = if mult == 1 {
        solve_rhf(&ctx, &mol, &obs, op, &bounds, &RhfConfig::default()).unwrap()
    } else {
        ferric_scf::uhf::solve_uhf(&ctx, &mol, &obs, &bounds, &RhfConfig::default()).unwrap()
    };
    Sys {
        mol,
        obs,
        dfbs,
        scf,
    }
}

fn scan_cfg() -> RsMp2RpaConfig {
    let mut cfg = RsMp2RpaConfig::default();
    cfg.drpa.memory_budget_bytes = Some(AMPLE);
    cfg
}

fn scan(s: &Sys) -> usize {
    charged(|| {
        rs_mp2_lr_rpa_scan(
            &s.mol,
            &s.obs,
            &s.dfbs,
            &s.scf,
            &scan_cfg(),
            &[0.5],
            &[RsMp2RpaFormulation::DeltaLr],
        )
        .unwrap()
    })
}

/// What the three runs charged, measured under the rayon pool. Every
/// comparison happens on the test's own thread afterwards (a panic on a
/// rayon worker would surface as a resumed panic, not as this test's
/// assertion).
struct Measured {
    n: usize,
    nao: usize,
    route: Option<RpaEnergyRoute>,
    logdet: usize,
    scan_estimate: usize,
    scan_charge_total: usize,
    closed_scan: usize,
    open_scan: usize,
}

#[test]
fn rpa_energy_routes_charge_exactly_their_plans() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(THREADS)
        .build()
        .unwrap();
    let m = pool.install(|| {
        // Closed shell: water, 5 occupied, 2 virtual in STO-3G.
        let s = water(0, 1);
        let cfg = PdepRpaConfig {
            trunc_thresh: 0.0,
            need_eigenvalues_freq: false,
            memory_budget_bytes: Some(AMPLE),
            ..Default::default()
        };
        let mut route = None;
        let logdet = charged(|| {
            let r = run_pdep_rpa_energy(&s.mol, &s.obs, &s.dfbs, Operator::coulomb(), &s.scf, &cfg)
                .unwrap();
            route = Some(r.route);
        });
        let (shape, charge) = scan_charge_for(&s.mol, &s.obs, &s.dfbs, &scan_cfg()).unwrap();
        let closed_scan = scan(&s);
        // Open shell: H2O+ doublet, alpha 5 occ / 2 vir, beta 4 / 3.
        let open_scan = scan(&water(1, 2));
        Measured {
            n: s.dfbs.nbasis(),
            nao: s.obs.nbasis(),
            route,
            logdet,
            scan_estimate: scan_peak_bytes(shape, 1, AMPLE),
            scan_charge_total: charge.total,
            closed_scan,
            open_scan,
        }
    });

    let (n, nao) = (m.n, m.nao);
    assert_eq!(nao, 7, "fixture: STO-3G water");
    let nov = 5 * (nao - 5);
    let ao = n * nao * nao * F64;
    let loop_scratch = THREADS * (n * nov + n * n) * F64;

    // Item 1: the log-det route's preflight.
    assert_eq!(m.route, Some(RpaEnergyRoute::AuxBasisLogDet));
    let hard = (3 * n * n + n * nov) * F64;
    // PHASED: the AO tensor is dropped before the frequency loop, so the
    // route holds the hard planes plus the larger of the two phases. Here the
    // loop scratch dominates (asserted below), which is also exactly the
    // scan's Coulomb stage (`drpa_standalone_tiers.rs`).
    assert!(
        loop_scratch > ao,
        "fixture: the dRPA phase must dominate the AO build"
    );
    assert_eq!(
        m.logdet,
        hard + loop_scratch.max(ao),
        "log-det route: hard {hard} + max(scratch {loop_scratch}, AO {ao})"
    );

    // Item 2, closed shell: the public estimate equals the scan's charge,
    // and the scan's high-water mark is its plan.
    assert_eq!(m.scan_estimate, m.scan_charge_total);
    let persistent = (3 * n * n + n * nov) * F64;
    assert!(
        loop_scratch > ao,
        "fixture: the dRPA phase ({loop_scratch}) must dominate the AO build ({ao})"
    );
    assert_eq!(
        m.closed_scan,
        persistent + loop_scratch,
        "closed-shell scan"
    );
    assert_eq!(m.scan_charge_total, persistent + loop_scratch);

    // Item 2, open shell.
    let (nov_a, nov_b) = (5 * 2, 4 * 3);
    let persistent = (3 * n * n + n * nov_a + 3 * n * n + n * nov_b) * F64;
    let eigensolve = (2 * n * n + 2 * n * n + n * nov_a + n * nov_b) * F64;
    let scratch = THREADS * (n * nov_a.max(nov_b) + 2 * n * n) * F64;
    assert!(
        eigensolve + scratch > ao,
        "fixture: the open-shell dRPA phase must dominate the AO build"
    );
    assert_eq!(
        m.open_scan,
        persistent + eigensolve + scratch,
        "open-shell scan: persistent {persistent} + one spin-summed eigensolve \
         {eigensolve} + scratch {scratch}"
    );
}
