//! Three polarizability drivers whose memory charge changed in the
//! 2026-12-05 batch debit the shared pool for exactly their plans, written
//! out from the shapes:
//!
//! * `dispersion::pdep_dynamic_polarizability_truncated`: one admission for
//!   the whole driver (`admit_frequency_loop` on the Becke points shape): the
//!   RI intermediates, the bra/ket vectors, the grid arrays and the projection
//!   `ct_b = Uᵀ B̃` (`M·nov`) resident, the grid accumulation as the phase
//!   before the loop, and the loop's scratch at the nominal width
//!   `min(nfreq, NOMINAL_FREQUENCY_WORKERS)`. Identical under 1 and 6 rayon
//!   threads (the loop phase dominates the grid phase in this fixture, which
//!   is asserted).
//! * `pdep_polarizability_hirshfeld_dynamic`: the per-worker term is
//!   `naux·nov + 2 naux²` (`b_scaled`, `eps_mat`, the Cholesky factor) times
//!   `min(nfreq, NOMINAL_FREQUENCY_WORKERS)`, never the live thread count:
//!   the charge at 8 frequencies minus the charge at 2 is exactly six units,
//!   and the charge is the same under 1 and 6 threads.
//! * `pdep_polarizability_static` (closed shell): `b_ov`, `b_scaled`,
//!   `eps_mat` and the solve's Cholesky factor, `2 naux·nov + 2 naux²`.
//!
//! Water/STO-3G with cc-pVQZ-RI: a wide aux basis against a 7-function
//! orbital basis, so the planned planes dominate the RI build's AO-tensor
//! charge (asserted where it matters).
//!
//! Mutations this catches: the truncated driver back on
//! `preflight_grid_path`, or its width read from the thread count; the
//! Hirshfeld per-worker width read from `rayon::current_num_threads()`, or
//! the Cholesky factor dropped from the per-worker term; the static
//! molecular plan without its factor plane.
//!
//! ONE test: the pool is process-global.

use ferric_core::basis;
use ferric_core::memory::pool::{clear_global, install_global, MemoryPool};
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_rpa::budget::{effective_dipole_band_width, estimate_grid_bytes, GridEstimateShape};
use ferric_rpa::dispersion::pdep_dynamic_polarizability_truncated;
use ferric_rpa::properties::{
    dipole_band_width_for_test, frequency_response_plan, pdep_polarizability_hirshfeld_dynamic,
    pdep_polarizability_static, ResponseShape,
};
use ferric_rpa::{DispersionPartition, PdepRpaConfig};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;

const F64: usize = 8;
const AMPLE: usize = 1 << 36;
const NOMINAL: usize = 8;

fn charged<T>(f: impl FnOnce() -> T) -> usize {
    let pool = MemoryPool::with_capacity_bytes(AMPLE);
    install_global(pool.clone());
    let out = f();
    clear_global();
    drop(out);
    pool.peak_bytes()
}

fn on_threads<T: Send>(n: usize, f: impl FnOnce() -> T + Send) -> T {
    rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .build()
        .unwrap()
        .install(f)
}

#[test]
fn property_drivers_charge_exactly_their_plans() {
    let xyz = "3\nh2o\nO 0 0 0.117790\nH 0 0.755453 -0.471161\nH 0 -0.755453 -0.471161\n";
    let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
    let obs_bs = basis::bundled("sto-3g").unwrap();
    let obs = PreparedBasis::new(&mol, &obs_bs).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvqz-ri").unwrap()).unwrap();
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
    let cfg = PdepRpaConfig {
        memory_budget_bytes: Some(AMPLE),
        ..Default::default()
    };
    let (n, nbf, natoms) = (dfbs.nbasis(), obs.nbasis(), mol.atoms.len());
    assert_eq!(nbf, 7, "fixture: STO-3G water");
    // frozen_core = 0 on every polarizability path: 5 occupied, 2 virtual.
    let nov = 5 * (nbf - 5);
    let ao = n * nbf * nbf * F64;

    // ── Static molecular α. ───────────────────────────────────────────────
    let got = on_threads(2, || {
        charged(|| pdep_polarizability_static(&mol, &obs, &dfbs, &rhf, op, &cfg).unwrap())
    });
    let want = (2 * n * nov + 2 * n * n) * F64;
    assert!(want > ao, "fixture: the plan must dominate the RI build");
    assert_eq!(got, want, "static molecular alpha");

    // ── PDEP-truncated α(iω). ─────────────────────────────────────────────
    let rpa = ferric_rpa::run_pdep_rpa(&mol, &obs, &dfbs, op, &rhf, &cfg).unwrap();
    let (nfreq, m) = (rpa.quad_freqs.len(), rpa.dressed_eigenvectors.ncols());
    let npts =
        ferric_dft::grid::build_atomic_grid(&mol, &ferric_dft::grid::AtomicGridConfig::default())
            .len();
    let grid_phase = |threads: usize| {
        estimate_grid_bytes(GridEstimateShape {
            npts,
            nbf,
            natoms,
            dipole_band_width: effective_dipole_band_width(
                dipole_band_width_for_test(natoms, nbf, AMPLE, threads),
                npts,
            ),
            n_workers: threads,
        })
    };
    let plan = |threads: usize| {
        frequency_response_plan(
            "truncated",
            AMPLE,
            ResponseShape {
                naux: n,
                nov_per_spin: &[nov],
                // bra/ket vectors, grid arrays (5 per point), ct_b.
                extra_resident_elems: (natoms + 1) * 3 * nov + 5 * npts + m * nov,
                prior_phase_bytes: grid_phase(threads),
                n_freq: nfreq,
            },
        )
    };
    let p6 = plan(6);
    assert_eq!(p6.width, nfreq.min(NOMINAL));
    let unit = n * nov + 2 * n * n;
    assert!(
        p6.width * unit * F64 > grid_phase(6),
        "fixture: the frequency loop ({} B, width {}, naux {n}) must dominate the grid \
         phase ({} B, npts {npts}) at 6 threads",
        p6.width * unit * F64,
        p6.width,
        grid_phase(6)
    );
    let truncated = |threads: usize| {
        on_threads(threads, || {
            charged(|| {
                pdep_dynamic_polarizability_truncated(
                    &rpa,
                    &mol,
                    &obs,
                    &obs_bs,
                    &dfbs,
                    &rhf,
                    op,
                    &cfg,
                    DispersionPartition::Becke,
                )
                .unwrap()
            })
        })
    };
    let (t1, t6) = (truncated(1), truncated(6));
    assert_eq!(
        t1, t6,
        "truncated alpha(iw): admission must not read the thread count"
    );
    eprintln!(
        "fixture: ct_b = M {m} x nov {nov} x 8 = {} B resident in the truncated loop",
        m * nov * F64
    );
    assert_eq!(
        t6,
        p6.plan.peak_bytes(),
        "truncated alpha(iw) (ct_b = {} B of the plan)\n{}",
        m * nov * F64,
        p6.plan.report()
    );

    // ── Hirshfeld α(iω). ──────────────────────────────────────────────────
    let freqs8: Vec<f64> = (0..8).map(|k| 0.1 + 0.4 * k as f64).collect();
    let hirshfeld = |threads: usize, freqs: &[f64]| {
        on_threads(threads, || {
            charged(|| {
                pdep_polarizability_hirshfeld_dynamic(
                    &mol, &obs, &obs_bs, &dfbs, &rhf, op, &cfg, freqs, None,
                )
                .unwrap()
            })
        })
    };
    let (h1, h6) = (hirshfeld(1, &freqs8), hirshfeld(6, &freqs8));
    assert_eq!(
        h1, h6,
        "hirshfeld alpha(iw): the width must not read the thread count"
    );
    let h2 = hirshfeld(6, &freqs8[..2]);
    assert_eq!(
        h6 - h2,
        6 * unit * F64,
        "hirshfeld alpha(iw): 8 vs 2 frequencies must differ by six per-worker units of \
         naux*nov + 2 naux^2 ({unit} elements)"
    );
}
