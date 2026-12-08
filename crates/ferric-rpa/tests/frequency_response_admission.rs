//! The per-frequency polarizability loops (molecular α(iω), per-atom Becke
//! α^A static and dynamic, closed and open shell) are admitted on ONE memory
//! plan that matches what they allocate, at a FIXED nominal width, and run no
//! wider than they were admitted (R2, R3, R5 of the 2026-12-05 memory review).
//!
//! Contracts:
//!
//! 1. Plan arithmetic (pure): residents + width x per-frequency scratch, the
//!    width narrowing under a budget, and a prior phase that competes with
//!    (never adds to) the loop scratch.
//! 2. Admission does not read the ambient pool size.
//! 3. The scheduler never has more than `width` scratch states alive.
//! 4. End to end (water/cc-pVDZ): the smallest admitted budget is EXACTLY the
//!    width-1 plan for the molecular path (no hidden or missing term), equal
//!    under 1- and 4-thread pools; the static Becke plan sits below the
//!    energy estimator it used to be gated on at mid-size shapes, and a run
//!    at its plan agrees with the ample run.

use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use std::sync::Arc;

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_rpa::properties::{
    frequency_response_plan, map_frequencies_for_test, molecular_dynamic_polarizability,
    pdep_polarizability_becke, pdep_polarizability_becke_dynamic, preflight_grid_path_for_test,
    response_kernel_scratch_elems, ResponseShape, NOMINAL_FREQUENCY_WORKERS,
};
use ferric_rpa::PdepRpaConfig;
use ferric_scf::result::ScfResult;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;

const F64: usize = 8;
const AMPLE: usize = 1 << 36;

fn pool<T: Send>(n: usize, f: impl FnOnce() -> T + Send) -> T {
    rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .build()
        .unwrap()
        .install(f)
}

// ---- 1. plan arithmetic -------------------------------------------------------

#[test]
fn plan_is_residents_plus_width_scratch_and_narrows_under_a_budget() {
    let (naux, nov) = (10usize, 20usize);
    let novs = [nov];
    let shape = |n_freq| ResponseShape {
        naux,
        nov_per_spin: &novs,
        extra_resident_elems: 7,
        prior_phase_bytes: 0,
        n_freq,
    };
    let resident = naux * nov + naux * naux + 7;
    let unit = naux * nov + 2 * naux * naux;
    assert_eq!(response_kernel_scratch_elems(naux, &[nov]), unit);

    // Ample: width = min(n_freq, nominal).
    let p = frequency_response_plan("t", usize::MAX / 4, shape(3));
    assert_eq!((p.width, p.full_width), (3, 3));
    assert_eq!(p.plan.peak_bytes(), (resident + 3 * unit) * F64);
    let p = frequency_response_plan("t", usize::MAX / 4, shape(40));
    assert_eq!(p.width, NOMINAL_FREQUENCY_WORKERS);

    // Exactly two scratch sets fit: width 2, and the plan passes its check.
    let p = frequency_response_plan("t", (resident + 2 * unit) * F64, shape(3));
    assert_eq!(p.width, 2);
    p.plan.check().unwrap();
    // One byte short of a single set: width floors at 1 and the check refuses.
    let p = frequency_response_plan("t", (resident + unit) * F64 - 1, shape(3));
    assert_eq!(p.width, 1);
    assert!(p.plan.check().is_err());

    // A prior phase competes with the loop scratch; it is not added to it.
    let big = ResponseShape {
        prior_phase_bytes: 1_000_000,
        ..shape(1)
    };
    let p = frequency_response_plan("t", usize::MAX / 4, big);
    assert_eq!(p.plan.peak_bytes(), resident * F64 + 1_000_000);
    let small = ResponseShape {
        prior_phase_bytes: 8,
        ..shape(1)
    };
    let p = frequency_response_plan("t", usize::MAX / 4, small);
    assert_eq!(p.plan.peak_bytes(), (resident + unit) * F64);
}

// ---- 2. admission is not a function of the pool size --------------------------

#[test]
fn admission_does_not_read_the_ambient_pool_size() {
    let shape = ResponseShape {
        naux: 50,
        nov_per_spin: &[300, 200],
        extra_resident_elems: 0,
        prior_phase_bytes: 0,
        n_freq: 40,
    };
    let at = |n| {
        pool(n, || {
            let p = frequency_response_plan("t", 4_000_000, shape);
            (p.width, p.plan.peak_bytes())
        })
    };
    assert_eq!(at(1), at(16));
}

// ---- 3. the scheduler honours the width ----------------------------------------

struct Live(Arc<AtomicUsize>);
impl Drop for Live {
    fn drop(&mut self) {
        self.0.fetch_sub(1, SeqCst);
    }
}

/// Max number of scratch states alive at once when 24 frequencies run at
/// `width` on a 6-thread pool. Each frequency sleeps so that states overlap.
fn max_live(width: usize) -> (usize, Vec<f64>) {
    let live = Arc::new(AtomicUsize::new(0));
    let high = Arc::new(AtomicUsize::new(0));
    let freqs: Vec<f64> = (0..24).map(|k| k as f64).collect();
    let out = pool(6, || {
        map_frequencies_for_test(
            &freqs,
            width,
            || {
                let now = live.fetch_add(1, SeqCst) + 1;
                high.fetch_max(now, SeqCst);
                Live(live.clone())
            },
            |_, omega| {
                std::thread::sleep(std::time::Duration::from_millis(3));
                2.0 * omega
            },
        )
    });
    (high.load(SeqCst), out)
}

#[test]
fn the_scheduler_never_holds_more_scratch_than_admitted() {
    let (wide, out) = max_live(6);
    // Reachability: unconstrained, the pool really does overlap > 2 states,
    // so the bound below is measuring the scheduler, not an idle pool.
    assert!(wide > 2, "6-wide run only overlapped {wide} states");
    let expected: Vec<f64> = (0..24).map(|k| 2.0 * k as f64).collect();
    assert_eq!(out, expected);
    for width in [1, 2] {
        let (got, out) = max_live(width);
        assert!(
            got <= width,
            "width {width}: {got} scratch states were alive at once"
        );
        assert_eq!(out, expected, "results must come back in frequency order");
    }
}

// ---- 4. end to end ---------------------------------------------------------------

struct Fixture {
    mol: Molecule,
    obs: PreparedBasis,
    obs_bs: basis::BasisSet,
    dfbs: PreparedBasis,
    scf: ScfResult,
}

fn water(charge: i32, mult: usize) -> Fixture {
    let xyz = "3\nh2o\nO 0 0 0.117790\nH 0 0.755453 -0.471161\nH 0 -0.755453 -0.471161\n";
    let mol = Molecule::parse_xyz(xyz, charge, mult).unwrap();
    let obs_bs = basis::bundled("cc-pvdz").unwrap();
    let dfbs_bs = basis::bundled("cc-pvdz-ri").unwrap();
    let op = Operator::coulomb();
    let obs = PreparedBasis::new(&mol, &obs_bs).unwrap();
    let dfbs = PreparedBasis::new(&mol, &dfbs_bs).unwrap();
    let ctx = ParallelContext::default();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let scf = if mult == 1 {
        solve_rhf(&ctx, &mol, &obs, op, &bounds, &RhfConfig::default()).unwrap()
    } else {
        ferric_scf::uhf::solve_uhf(&ctx, &mol, &obs, &bounds, &RhfConfig::default()).unwrap()
    };
    Fixture {
        mol,
        obs,
        obs_bs,
        dfbs,
        scf,
    }
}

fn cfg(budget: Option<usize>) -> PdepRpaConfig {
    PdepRpaConfig {
        memory_budget_bytes: budget,
        ..Default::default()
    }
}

/// Smallest budget `run` is admitted at, by bisection. A refusal must be a
/// clean budget error; anything else fails the test.
fn min_admitted<T>(run: impl Fn(usize) -> Result<T, ferric_core::FerricError>) -> usize {
    let (mut lo, mut hi) = (1usize, AMPLE);
    assert!(run(hi).is_ok(), "the ample budget must be admitted");
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        match run(mid) {
            Ok(_) => hi = mid,
            Err(e) => {
                let msg = format!("{e}");
                assert!(
                    msg.contains("requires") && msg.contains("budget is"),
                    "{msg}"
                );
                lo = mid;
            }
        }
    }
    hi
}

fn bits(t: &[[f64; 3]; 3]) -> [[u64; 3]; 3] {
    t.map(|row| row.map(f64::to_bits))
}

const FREQS: [f64; 5] = [0.0, 0.25, 0.5, 1.0, 2.0];

/// R3: the molecular α(iω) path. The smallest admitted budget is EXACTLY the
/// width-1 plan (resident `b_ov` + `v_inv_sqrt`, one `b_scaled` + two
/// `naux²`), whatever the pool size. (Bitwise inertness of a narrowed loop is
/// in `frequency_narrowing_is_bitwise_inert.rs`: narrowing through the cfg
/// budget would also reblock the RI build.)
#[test]
fn molecular_dynamic_is_admitted_on_its_real_shapes_and_narrowing_is_inert() {
    let f = water(0, 1);
    let naux = f.dfbs.nbasis();
    let nocc = f.mol.nelec() as usize / 2;
    let nov = nocc * (f.obs.nbasis() - nocc);
    let width1 = (naux * nov + naux * naux + naux * nov + 2 * naux * naux) * F64;

    let run = |b: usize| {
        molecular_dynamic_polarizability(
            &f.mol,
            &f.obs,
            &f.dfbs,
            &f.scf,
            Operator::coulomb(),
            &cfg(Some(b)),
            &FREQS,
        )
    };
    let b1 = pool(1, || min_admitted(run));
    let b4 = pool(4, || min_admitted(run));
    assert_eq!(b1, width1, "smallest admitted budget vs the width-1 plan");
    assert_eq!(b4, b1, "admission moved with the pool size");
}

/// R2, end to end: the static per-atom Becke α is admitted at its plan and a
/// run there agrees with the ample run. Not bitwise: a tight budget also
/// reblocks the RI build (`eri3_budget_bytes`) and the dipole banding, which
/// reorders sums upstream of this path. The exact charge is pinned against the
/// pool in `becke_plans_charge_the_pool.rs`.
#[test]
fn static_becke_is_admitted_at_its_plan_and_agrees_with_ample() {
    let f = water(0, 1);
    let run = |b: usize| {
        pdep_polarizability_becke(
            &f.mol,
            &f.obs,
            &f.obs_bs,
            &f.dfbs,
            &f.scf,
            Operator::coulomb(),
            &cfg(Some(b)),
        )
    };
    pool(4, || {
        let b_min = min_admitted(run);
        let tight = run(b_min).unwrap();
        let ample = run(AMPLE).unwrap();
        for (a, b) in tight
            .iter()
            .flatten()
            .flatten()
            .zip(ample.iter().flatten().flatten())
        {
            assert!((a - b).abs() <= 1e-10 * b.abs().max(1.0), "{a} vs {b}");
        }
    });
}

/// R2, the over-charge itself, on real mid-size shapes (no SCF): the static
/// Becke plan (residents + max(grid phase, ONE frequency's scratch)) against
/// the energy-path estimator it used to be gated on, which also charges
/// eigensolve planes and per-worker quadrature scratch this path never
/// allocates. Both evaluated in a 6-thread pool (the estimator reads it).
#[test]
fn static_becke_plan_sits_below_the_energy_estimator_at_mid_size() {
    use ferric_rpa::budget::{effective_dipole_band_width, estimate_grid_bytes, GridEstimateShape};
    use ferric_rpa::properties::dipole_band_width_for_test;
    let benzene = "12\nbenzene\n\
        C 0.000 1.396 0.000\nC 1.209 0.698 0.000\nC 1.209 -0.698 0.000\n\
        C 0.000 -1.396 0.000\nC -1.209 -0.698 0.000\nC -1.209 0.698 0.000\n\
        H 0.000 2.479 0.000\nH 2.147 1.240 0.000\nH 2.147 -1.240 0.000\n\
        H 0.000 -2.479 0.000\nH -2.147 -1.240 0.000\nH -2.147 1.240 0.000\n";
    for (xyz, obs_name, aux_name) in [
        (benzene, "aug-cc-pvdz", "aug-cc-pvdz-rifit"),
        (benzene, "cc-pvtz", "cc-pvtz-rifit"),
    ] {
        let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
        let obs = PreparedBasis::new(&mol, &basis::bundled(obs_name).unwrap()).unwrap();
        let dfbs = PreparedBasis::new(&mol, &basis::bundled(aux_name).unwrap()).unwrap();
        let (naux, nbf, natoms) = (dfbs.nbasis(), obs.nbasis(), mol.atoms.len());
        let nocc = mol.nelec() as usize / 2;
        let nov = nocc * (nbf - nocc);
        let npts = ferric_dft::grid::build_atomic_grid(
            &mol,
            &ferric_dft::grid::AtomicGridConfig::default(),
        )
        .len();
        pool(6, || {
            // The grid term's dipole band width follows the budget, so each
            // side is bisected for the smallest budget its own plan fits in.
            let plan_at = |budget: usize| {
                let grid = estimate_grid_bytes(GridEstimateShape {
                    npts,
                    nbf,
                    natoms,
                    dipole_band_width: effective_dipole_band_width(
                        dipole_band_width_for_test(natoms, nbf, budget, 6),
                        npts,
                    ),
                    n_workers: 6,
                });
                let novs = [nov];
                frequency_response_plan(
                    "static",
                    budget,
                    ResponseShape {
                        naux,
                        nov_per_spin: &novs,
                        extra_resident_elems: (natoms + 1) * 3 * nov + 5 * npts,
                        prior_phase_bytes: grid,
                        n_freq: 1,
                    },
                )
                .plan
                .peak_bytes()
            };
            let plan = min_admitted(|b| {
                if plan_at(b) <= b {
                    Ok(())
                } else {
                    Err(ferric_core::FerricError::General(format!(
                        "requires {} B, budget is {b} B",
                        plan_at(b)
                    )))
                }
            });
            let old = min_admitted(|b| {
                preflight_grid_path_for_test(
                    "old",
                    Some(b),
                    naux,
                    nocc,
                    nbf - nocc,
                    npts,
                    nbf,
                    natoms,
                )
            });
            eprintln!(
                "{obs_name}: naux={naux} nbf={nbf} nov={nov} npts={npts}: \
                 static plan {plan} B, energy estimator {old} B ({:.2}x)",
                old as f64 / plan as f64
            );
            assert!(plan < old, "{obs_name}: plan {plan} B vs estimator {old} B");
        });
    }
}

/// R5: open-shell dynamic Becke. A run at the smallest admitted budget (a
/// narrowed loop on a 4-thread pool) is bit-identical to the ample run (here
/// the grid phase sets the minimum, well above the RI build's block size). The
/// exact both-spin charge is pinned against the pool in
/// `becke_plans_charge_the_pool.rs`.
#[test]
fn open_shell_becke_dynamic_narrowing_is_inert() {
    let f = water(1, 2);
    let run = |b: usize| {
        pdep_polarizability_becke_dynamic(
            &f.mol,
            &f.obs,
            &f.obs_bs,
            &f.dfbs,
            &f.scf,
            Operator::coulomb(),
            &cfg(Some(b)),
            &FREQS,
        )
    };
    pool(4, || {
        let b_min = min_admitted(run);
        let narrow = run(b_min).unwrap();
        let ample = run(AMPLE).unwrap();
        for (a, b) in narrow.iter().flatten().zip(ample.iter().flatten()) {
            assert_eq!(bits(a), bits(b));
        }
    });
}
