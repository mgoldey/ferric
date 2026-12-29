//! `RsMp2RpaConfig::lr_local_fit`: the long-range numbers of `LrRings` from a local fit of
//! the occupied coefficients in the small set (def2-SVP, def2-svp-rifit, frozen core, erf
//! 0.673 1/A, small set 1e-2).
//!
//! # What is claimed
//!
//! - A window that holds every shell gives the energies of the global fit in the small
//!   set to 1e-9 Ha.
//! - The errors of narrower windows against the global fit are those of an independent
//!   numpy implementation (dense, own quadrature) on the same small set, to 1e-7 Ha (4e-8 Ha at window (3, 5) A).
//! - The coefficients of dMP2[lr] are those of the dRPA: the second-order term is read
//!   from the same factor.
//! - Settings that do not fit the method are refused by name.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_core::units::{ANGSTROM_TO_BOHR, BOHR_INV_PER_ANG_INV};
use ferric_integrals::operator::Operator;
use ferric_rpa::lr_local_fit::LrLocalFit;
use ferric_rpa::lr_local_response::LrLocalResponse;
use ferric_rpa::rs_mp2_rpa::{lr_ring_only_on, rs_mp2_lr_rpa_on, RsMp2RpaConfig, RsMp2RpaResult};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::{PreparedSystem, ScfResult};

struct Case {
    sys: PreparedSystem,
    scf: ScfResult,
    aux: basis::BasisSet,
}

fn alkane(n: usize) -> Case {
    stretched(n, 0.0)
}

/// The chain `alkane_n` with the atoms beyond its middle (along the first axis) moved
/// by `h` Angstrom along that axis.
fn stretched(n: usize, h: f64) -> Case {
    chain(n, h, (1e-11, 1e-10))
}

/// [`stretched`] with the SCF converged to `(energy, density)`.
fn chain(n: usize, h: f64, (energy_conv, density_conv): (f64, f64)) -> Case {
    let p = format!(
        "{}/../../testdata/molecules/alkane_{n}.xyz",
        env!("CARGO_MANIFEST_DIR")
    );
    let mut mol = Molecule::load_xyz(&p).unwrap();
    let mean = mol.atoms.iter().map(|a| a.x).sum::<f64>() / mol.atoms.len() as f64;
    for a in mol.atoms.iter_mut().filter(|a| a.x > mean) {
        a.x += h * ANGSTROM_TO_BOHR;
    }
    let sys = PreparedSystem::new(mol, &basis::bundled("def2-svp").unwrap()).unwrap();
    let bounds = SchwarzBounds::compute(Operator::coulomb(), sys.basis()).unwrap();
    let cfg = RhfConfig::default()
        .with_max_iter(400)
        .with_energy_conv(energy_conv)
        .with_density_conv(density_conv);
    let (mol, obs) = (sys.mol(), sys.basis());
    let scf = solve_rhf(
        &ParallelContext::default(),
        mol,
        obs,
        Operator::coulomb(),
        &bounds,
        &cfg,
    )
    .unwrap();
    assert!(scf.converged);
    Case {
        sys,
        scf,
        aux: basis::bundled("def2-svp-rifit").unwrap(),
    }
}

fn cfg(window: Option<(f64, f64)>) -> RsMp2RpaConfig {
    cfg_at((0.673, 1e-2), window)
}

/// [`cfg`] at `(omega in 1/A, lr_aux_threshold)`.
fn cfg_at((omega, threshold): (f64, f64), window: Option<(f64, f64)>) -> RsMp2RpaConfig {
    RsMp2RpaConfig {
        omega: omega * BOHR_INV_PER_ANG_INV,
        lr_aux_threshold: Some(threshold),
        lr_local_fit: window.map(|(inner, outer)| LrLocalFit {
            inner,
            outer,
            response: None,
        }),
        ..Default::default()
    }
}

impl Case {
    /// `cfg` with the 1s orbital of every carbon frozen, like the numpy reference.
    fn frozen(&self, cfg: &RsMp2RpaConfig) -> RsMp2RpaConfig {
        let carbons = self.sys.mol().atoms.iter().filter(|a| a.z > 1).count();
        RsMp2RpaConfig {
            frozen_core: carbons,
            ..cfg.clone()
        }
    }

    fn run(&self, cfg: &RsMp2RpaConfig) -> RsMp2RpaResult {
        let aux = self.sys.prepare_aux(&self.aux).unwrap();
        rs_mp2_lr_rpa_on(&aux, &self.scf, &self.frozen(cfg)).unwrap()
    }
}

fn ring(r: &RsMp2RpaResult) -> f64 {
    r.e_drpa_lr.unwrap()
}

fn delta(r: &RsMp2RpaResult) -> f64 {
    ring(r) - r.e_dmp2_lr
}

/// Errors (uEh) of the dRPA and of delta of `window` against the global fit.
fn errors(c: &Case, window: (f64, f64)) -> (f64, f64) {
    let (global, local) = (c.run(&cfg(None)), c.run(&cfg(Some(window))));
    let e = (
        1e6 * (ring(&local) - ring(&global)),
        1e6 * (delta(&local) - delta(&global)),
    );
    println!(
        "window {window:?} A: error dRPA {:+.4} delta {:+.4} uEh",
        e.0, e.1
    );
    e
}

fn close(what: &str, a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() < tol, "{what}: {a} against {b}");
}

#[test]
fn a_window_that_holds_every_shell_is_the_global_fit() {
    let c = alkane(4);
    let (global, wide) = (c.run(&cfg(None)), c.run(&cfg(Some((1e3, 2e3)))));
    close("dRPA", ring(&wide), ring(&global), 1e-9);
    close("delta", delta(&wide), delta(&global), 1e-9);
}

/// The metric of a small fitting set has small eigenvalues, which amplify an error of an
/// integral of the fits: a window that holds every shell is the global fit at every
/// threshold, not only at 1e-2 (butane, omega 0.42 1/A).
#[test]
fn a_wide_window_is_the_global_fit_at_small_thresholds() {
    let c = alkane(4);
    for threshold in [1e-2, 1e-4, 1e-6, 1e-7] {
        let at = (0.42, threshold);
        let (global, wide) = (
            c.run(&cfg_at(at, None)),
            c.run(&cfg_at(at, Some((1e3, 2e3)))),
        );
        println!(
            "threshold {threshold:e}: dRPA {:+.3e} delta {:+.3e}",
            ring(&wide) - ring(&global),
            delta(&wide) - delta(&global)
        );
        close("dRPA", ring(&wide), ring(&global), 1e-9);
        close("delta", delta(&wide), delta(&global), 1e-9);
    }
}

/// Numpy reference, butane: window (2, 3) A.
#[test]
fn butane_errors_are_those_of_the_reference() {
    let (e_ring, e_delta) = errors(&alkane(4), (2.0, 3.0));
    close("dRPA error uEh", e_ring, 25.9601, 1e-3);
    close("delta error uEh", e_delta, -3.9582, 1e-3);
}

/// Numpy reference, octane (the C8 chain): windows (4, 7) and (3, 5) A.
#[test]
fn octane_errors_are_those_of_the_reference() {
    let c = alkane(8);
    for (window, e_ring, e_delta) in [((4.0, 7.0), 1.2539, -0.0215), ((3.0, 5.0), 2.6837, 0.6963)] {
        let e = errors(&c, window);
        close("dRPA error uEh", e.0, e_ring, 1e-3);
        close("delta error uEh", e.1, e_delta, 1e-3);
    }
}

/// A setting of the dense dRPA that the local response would ignore is refused by name,
/// before any integral: the ring and the second-order term are those of the grid alone.
#[test]
fn settings_the_local_response_ignores_are_refused_by_name() {
    let c = alkane(4);
    let aux = c.sys.prepare_aux(&c.aux).unwrap();
    let mut cfg = local_response((2.0, 3.5));
    cfg.drpa.trunc_thresh = 1e-4;
    let e = rs_mp2_lr_rpa_on(&aux, &c.scf, &cfg)
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("lr_propagator") && e.contains("trunc_thresh"),
        "{e}"
    );
    // The same threshold with the dense response is the dRPA it asks for.
    let mut dense = cfg.clone();
    dense.lr_local_fit.as_mut().unwrap().response = None;
    let _ = rs_mp2_lr_rpa_on(&aux, &c.scf, &dense).unwrap();
}

/// An orbital with no auxiliary function inside the window is refused with the key that is to
/// widen, not with the fit radius of another method.
#[test]
fn an_orbital_without_a_nearby_fitting_function_names_lr_local_fit() {
    let c = alkane(4);
    let aux = c.sys.prepare_aux(&c.aux).unwrap();
    let e = rs_mp2_lr_rpa_on(&aux, &c.scf, &c.frozen(&cfg(Some((0.01, 0.02)))))
        .unwrap_err()
        .to_string();
    assert!(e.contains("lr_local_fit") && e.contains("occupied"), "{e}");
}

#[test]
fn unsupported_settings_are_refused_by_name() {
    let c = alkane(4);
    let aux = c.sys.prepare_aux(&c.aux).unwrap();
    let say = |cfg: RsMp2RpaConfig| {
        rs_mp2_lr_rpa_on(&aux, &c.scf, &cfg)
            .unwrap_err()
            .to_string()
    };
    let no_small_set = RsMp2RpaConfig {
        lr_aux_threshold: None,
        ..cfg(Some((4.0, 7.0)))
    };
    assert!(say(no_small_set).contains("lr_aux_threshold"));
    assert!(say(cfg(Some((7.0, 4.0)))).contains("lr_local_fit"));
    assert!(say(local_response((10.0, 8.0))).contains("lr_propagator"));
}

/// Atoms cross the window on a path: the far half of butane moves by 0.25 A in steps of
/// 0.01 A with the window (2, 3) A. No fourth difference of the errors of the local fit
/// is above 1e-7 Ha.
#[test]
fn no_step_where_atoms_cross_the_window() {
    no_step(&|| cfg(Some((2.0, 3.0))));
}

/// The same path with the fade of the propagator, 2 to 3.5 A (butane's centres are 4 A apart).
#[test]
fn no_step_where_atoms_cross_the_propagator_fade() {
    no_step(&|| local_response((2.0, 3.5)));
}

fn no_step(local: &dyn Fn() -> RsMp2RpaConfig) {
    let points: Vec<(f64, f64)> = (0..=25)
        .map(|k| {
            let c = stretched(4, 0.01 * k as f64);
            let (g, r) = (c.run(&cfg(None)), c.run(&local()));
            (ring(&r) - ring(&g), delta(&r) - delta(&g))
        })
        .collect();
    let fourth = |f: &dyn Fn(&(f64, f64)) -> f64| {
        let x: Vec<f64> = points.iter().map(f).collect();
        (0..x.len() - 4)
            .map(|k| (x[k] - 4.0 * x[k + 1] + 6.0 * x[k + 2] - 4.0 * x[k + 3] + x[k + 4]).abs())
            .fold(0.0, f64::max)
    };
    println!(
        "errors uEh {:?}",
        points
            .iter()
            .map(|p| (1e8 * p.0).round() / 100.0)
            .collect::<Vec<_>>()
    );
    let (a, b) = (fourth(&|p| p.0), fourth(&|p| p.1));
    println!("largest fourth difference: dRPA {a:.2e} delta {b:.2e} Ha");
    assert!(a < 1e-7 && b < 1e-7, "{a} {b}");
}

/// `base` with the response `response` on top of its local fit.
fn with_response(mut base: RsMp2RpaConfig, response: LrLocalResponse) -> RsMp2RpaConfig {
    base.lr_local_fit.as_mut().unwrap().response = Some(response);
    base
}

/// The fit window 4 to 7 A with the propagator fade `propagator` (A).
fn local_response(propagator: (f64, f64)) -> RsMp2RpaConfig {
    with_response(cfg(Some((4.0, 7.0))), LrLocalResponse { propagator })
}

/// What the imaginary-time response adds (uEh, dRPA and delta) to the dense response of the same
/// local fit.
fn added(c: &Case, propagator: (f64, f64)) -> (f64, f64) {
    let (dense, local) = (
        c.run(&cfg(Some((4.0, 7.0)))),
        c.run(&local_response(propagator)),
    );
    let e = (
        1e6 * (ring(&local) - ring(&dense)),
        1e6 * (delta(&local) - delta(&dense)),
    );
    println!(
        "propagator {propagator:?}: added dRPA {:+.4} delta {:+.4} uEh",
        e.0, e.1
    );
    e
}

/// An independent numpy implementation (same small set, own Boys localization and quadrature): the propagator whole
/// adds nothing, and the fade 8 to 10 A adds the numbers of its log, to 1e-9 Ha.
#[test]
fn the_added_error_of_the_propagator_is_that_of_the_reference() {
    let whole = (1e3, 2e3);
    for (n, drpa, delta) in [(8, -0.0031, 0.0013), (12, -0.0105, 0.0044)] {
        let c = alkane(n);
        let e = added(&c, whole);
        close("whole: dRPA uEh", e.0, 0.0, 1e-3);
        close("whole: delta uEh", e.1, 0.0, 1e-3);
        let e = added(&c, (8.0, 10.0));
        close("8-10 A: dRPA uEh", e.0, drpa, 1e-3);
        close("8-10 A: delta uEh", e.1, delta, 1e-3);
    }
}

/// The propagator window wide open: the dense response, to 1e-9 Ha (butane).
#[test]
fn a_wide_local_response_is_the_dense_response() {
    let c = alkane(4);
    let wide = (1e3, 2e3);
    let local = with_response(cfg(Some(wide)), LrLocalResponse { propagator: wide });
    let (dense, local) = (c.run(&cfg(Some(wide))), c.run(&local));
    close("dRPA", ring(&local), ring(&dense), 1e-9);
    close("dMP2", local.e_dmp2_lr, dense.e_dmp2_lr, 1e-9);
}

/// The local response of butane on one thread and on four: the same bits (atoms and orbitals
/// run as tiles and are consumed in order).
#[test]
fn the_local_response_has_the_same_bits_at_any_thread_count() {
    let c = alkane(4);
    let cut = local_response((2.0, 3.5));
    let run = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let r = ferric_core::exec::in_pool(&pool, || c.run(&cut));
        (ring(&r).to_bits(), r.e_dmp2_lr.to_bits())
    };
    assert_eq!(run(1), run(4));
}

/// The ring alone ([`lr_ring_only_on`]) is the ring of the whole run: butane, local and dense.
#[test]
fn the_ring_alone_is_the_ring_of_the_run() {
    let c = alkane(4);
    let aux = c.sys.prepare_aux(&c.aux).unwrap();
    for cut in [cfg(Some((4.0, 7.0))), local_response((8.0, 10.0))] {
        let whole = c.run(&cut);
        let only = lr_ring_only_on(&aux, &c.scf, &c.frozen(&cut), |_, _| ()).unwrap();
        close("dRPA", only.ring, ring(&whole), 1e-12);
        close("second order", only.second_order, whole.e_dmp2_lr, 1e-12);
    }
}

/// The ring alone refuses what the whole run refuses, and an open-shell reference; its terf
/// route reports the times of its stages.
#[test]
fn the_ring_alone_refuses_and_times_its_terf_route() {
    ferric_testkit::paths::use_terf_tables();
    let c = alkane(4);
    let aux = c.sys.prepare_aux(&c.aux).unwrap();
    let mut terf = c.frozen(&cfg(None));
    terf.attenuator = ferric_rpa::rs_mp2_rpa::Attenuator::Terf;
    let only = lr_ring_only_on(&aux, &c.scf, &terf, |_, _| ()).unwrap();
    assert!(only.setup_s > 0.0 && only.ring_s > 0.0, "{only:?}");
    terf.drpa.trunc_thresh = 1e-4;
    let e = lr_ring_only_on(&aux, &c.scf, &terf, |_, _| ()).unwrap_err();
    assert!(e.to_string().contains("trunc_thresh"), "{e}");
    let bounds = SchwarzBounds::compute(Operator::coulomb(), c.sys.basis()).unwrap();
    let uhf = ferric_scf::uhf::solve_uhf(
        &ParallelContext::default(),
        c.sys.mol(),
        c.sys.basis(),
        &bounds,
        &Default::default(),
    )
    .unwrap();
    assert!(lr_ring_only_on(&aux, &uhf, &c.frozen(&cfg(None)), |_, _| ()).is_err());
}

/// The stages of the ring alone, each printed as it ends, for `FERRIC_RING_ONLY="32:d,48"`
/// (local; ":d" also the route without local cuts): `-- --ignored --nocapture ring_stages`.
#[test]
#[ignore = "minutes"]
fn ring_stages() {
    let list = std::env::var("FERRIC_RING_ONLY").unwrap_or_else(|_| "16:d".into());
    for item in list.split(',') {
        let (n, dense) = item.strip_suffix(":d").map_or((item, false), |n| (n, true));
        let n: usize = n.parse().expect("a chain length");
        let t = std::time::Instant::now();
        // The timing runs converge the SCF to 1e-7 Ha: the time of the ring does not depend on it.
        let c = chain(n, 0.0, (1e-7, 1e-5));
        println!("C{n}: SCF and its setup {:.1} s", t.elapsed().as_secs_f64());
        let aux = c.sys.prepare_aux(&c.aux).unwrap();
        let mut cuts = vec![("local", local_response((8.0, 10.0)))];
        if dense {
            cuts.push(("uncut", cfg(None)));
        }
        for (name, cut) in cuts {
            let r = lr_ring_only_on(&aux, &c.scf, &c.frozen(&cut), |what, s| {
                println!("C{n} {name}: {what} {s:.1} s")
            })
            .unwrap();
            let k = r.local_response;
            if let Some(k) = &k {
                println!("C{n} {name}: split {:?}, {} times", k.split, k.times);
            }
            println!(
                "C{n} {name}: ring {:.12} delta {:.12}; Gflop {:.1}, largest array {} elements",
                r.ring,
                r.ring - r.second_order,
                k.as_ref().map_or(f64::NAN, |k| k.flops * 1e-9),
                k.map_or(0, |k| k.largest_array)
            );
        }
    }
}

/// The counted work of the local response and its time beside the dense response, on the
/// chains of the table in the notes. Run by hand: `-- --ignored --nocapture counts`.
#[test]
#[ignore = "a table of counts, minutes"]
fn counts() {
    // FERRIC_COUNTS="16:d,24" -- the chains, "d" also runs the dense response of the local fit.
    let list = std::env::var("FERRIC_COUNTS").unwrap_or_else(|_| "8,12,16,24".into());
    for item in list.split(',') {
        let (n, dense) = item.strip_suffix(":d").map_or((item, false), |n| (n, true));
        let n: usize = n.parse().expect("a chain length");
        let c = alkane(n);
        let t = std::time::Instant::now();
        let r = c.run(&local_response((8.0, 10.0)));
        let run_s = t.elapsed().as_secs_f64();
        let k = r.lr.local_response.expect("counts of the local response");
        println!(
            "C{n}: local response {:.2} Gflop, largest response array {} elements, fit {} elements, {:.1} neighbours per orbital, {} times (kernel error {:.1e}), dRPA part {:.1} s, whole run {:.1} s; ring {:.14} delta {:.14}",
            k.flops * 1e-9, k.largest_array, k.fit_elements, k.mean_neighbours, k.times, k.kernel_error, k.seconds, run_s, ring(&r), delta(&r)
        );
        if dense {
            let t = std::time::Instant::now();
            let r = c.run(&cfg(Some((4.0, 7.0))));
            println!(
                "C{n}: dense response with the local fit: dRPA part {:.1} s, whole run {:.1} s",
                r.lr.ring_seconds,
                t.elapsed().as_secs_f64()
            );
        }
    }
}

/// Dodecane, fit 4 to 7 A, response without a fade: ring and delta (Ha) with every integral
/// of the fits made (both cuts of `lr_local_fit.rs` set to zero).
const C12_EXACT: (f64, f64) = (-0.066237148207, 0.007830156053);

/// The cuts of the integrals of the fits (the tails of the orbitals, the shell triples) change
/// ring and delta of C12 by less than 1e-8 Ha. A shell the fits need and the pass leaves out
/// moves them far more.
#[test]
fn the_cuts_of_the_fit_integrals_are_below_1e_8_ha() {
    let r = alkane(12).run(&cfg(Some((4.0, 7.0))));
    println!("C12 ring {:.12} delta {:.12}", ring(&r), delta(&r));
    close("ring", ring(&r), C12_EXACT.0, 1e-8);
    close("delta", delta(&r), C12_EXACT.1, 1e-8);
}
