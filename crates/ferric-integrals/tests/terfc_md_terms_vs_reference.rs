//! The term-list McMurchie-Davidson kernels (`md_terms` in `shim.cc`, behind
//! `scf_compute_terf{,c}_eri3` and `scf_compute_terf_table_eri3_deriv`)
//! against the reference kernels they replace (`compute_cart_eri3` and
//! `compute_cart_eri3_deriv`, reachable as `Engine::debug_reference_eri3{,_deriv}`).
//!
//! # What is checked
//!
//! Every shell triple of water / cc-pVTZ + cc-pVTZ-RI (orbital s..f, aux
//! s..g), for terf and terfc, values and the 9 derivative blocks.
//!
//! * terf values: md_terms keeps the reference's loop order, products and R
//!   recurrence, and drops primitive triples below the engine's precision.
//! * terfc values and all derivatives: md_terms forms `Coulomb − terf` on the
//!   seeds of the R recurrence and contracts once, where the reference
//!   contracts twice and subtracts (values) or subtracts the two R tables
//!   (derivatives), and the derivative products associate differently. Both
//!   are exact rearrangements of one finite sum, so they differ by rounding.
//!
//! # Tolerance (derived)
//!
//! Two association orders of one sum of `N` products differ by at most
//! `~2 N ε Σ|terms|`. The terms of an element are bounded by the Coulomb
//! and terf pieces separately, each at most the largest element of the
//! tensor `M` (≈ 2–6 here, the tight O 1s primitives), and a primitive
//! triple contributes at most a few hundred terms. An element can be far
//! smaller than its terms (Coulomb − terf cancels, and so do contracted
//! primitives), so the scale is the tensor maximum, not the element:
//! `|new − ref| ≤ REL_TOL · M` with `REL_TOL = 1e-13` (about `500 ε`) for
//! every element of every class. That is the 1e-13 absolute bar asked of
//! the kernel, to within the factor `M`. A wrong coefficient, sign, offset or
//! dropped term moves an element by `O(1)` of its size and fails by ten
//! orders of magnitude. The engines here run at precision
//! `PRECISION = 1e-15`, so the primitive screen adds at most 1e-15 to a value;
//! the bar includes it.
//!
//! # Primitive screen
//!
//! The value kernel drops a primitive triple whose proven bound is below
//! `precision / (number of triples)`
//! (`book/src/04-operators/02-terf-table-engine.md`, "Primitive screening";
//! `scripts/terf_primitive_screen_sympy.py`). Checked against the same kernel
//! at precision 0:
//!
//! * the bound itself, on single primitives: a triple whose largest element is
//!   `v` must survive any precision below `v`, and tight s functions on one
//!   centre, where the bound is at most 1.72 `v`, must be dropped at 1.75 `v`;
//! * the total, on contracted shells: `|screened − unscreened| ≤ precision +
//!   REL_TOL · M`, the second term being the rounding of the sums.
//!
//! Measured without the screen (release): terfc values 5.1e-15, terf
//! derivatives 1.6e-15, terfc derivatives 4.1e-15 (absolute, worst
//! element over the 80 classes). One class, (g|ff), is zero in every
//! derivative block: all three shells sit on O, and a one-centre integral of
//! odd total angular momentum vanishes by inversion.
//!
//! # Artifact hypothesis
//!
//! If the offset trick `R[t'+t,u'+u,v'+v] = R[off_P + off_K]` were wrong
//! (stride mismatch), classes with `t + u + v > 0` on both sides would fail
//! while (ss|ss) passed; if the combined seed had the wrong sign, every
//! terfc element would fail while terf passed. Both are separable here
//! because terf and terfc are checked independently per class.

use ferric_core::basis::{self, BasisSet, Shell};
use ferric_core::mol::Molecule;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::engine::Engine;
use ferric_integrals::operator::Operator;
use std::collections::{BTreeMap, HashMap};

const WATER: &str = "3\nwater, off C2v\nO 0.02 -0.01 0.117790\nH 0.0 0.785453 -0.451161\nH 0.03 -0.735453 -0.491161\n";

/// r0 = 1.05 Å in Bohr.
const R0_BOHR: f64 = 1.05 / 0.529_177_210_92;

/// Relative to the largest element of the shell class (derived in the module
/// doc).
const REL_TOL: f64 = 1e-13;

/// Engine precision of the comparisons with the reference kernels.
const PRECISION: f64 = 1e-15;

fn tables() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let probe = "16_4_2.bin";
        if let Ok(d) = std::env::var("FERRIC_TERF_TABLE_DIR") {
            assert!(
                std::path::Path::new(&d).join(probe).is_file(),
                "FERRIC_TERF_TABLE_DIR={d} has no {probe}"
            );
            return;
        }
        let repo = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../terf-tables");
        assert!(
            repo.join(probe).is_file(),
            "terfc tables not found at {}",
            repo.display()
        );
        std::env::set_var("FERRIC_TERF_TABLE_DIR", &repo);
    });
}

fn bases(obs: &str, aux: &str) -> (PreparedBasis, PreparedBasis) {
    tables();
    let mol = Molecule::parse_xyz(WATER, 0, 1).unwrap();
    let o = PreparedBasis::new(&mol, &basis::bundled(obs).unwrap()).unwrap();
    let d = PreparedBasis::new(&mol, &basis::bundled(aux).unwrap()).unwrap();
    (o, d)
}

fn ang(dim: usize) -> usize {
    (dim - 1) / 2
}

/// Per shell class `(lP, l1, l2)`: the largest `|new − ref|` and the
/// largest `|ref|` over every element of the class.
type ClassStats = BTreeMap<(usize, usize, usize), (f64, f64)>;

fn compare(op: Operator, obs: &PreparedBasis, dfbs: &PreparedBasis, derivs: bool) -> ClassStats {
    let mut eng = if derivs {
        Engine::new_3center_deriv(op, obs, dfbs, PRECISION).unwrap()
    } else {
        Engine::new_3center(op, obs, dfbs, PRECISION).unwrap()
    };
    let (od, dd) = (obs.shell_dims(), dfbs.shell_dims());
    let mut stats = ClassStats::new();
    for sp in 0..dfbs.nshells() {
        for s1 in 0..obs.nshells() {
            for s2 in 0..obs.nshells() {
                let (new, reference) = if derivs {
                    let r = eng
                        .debug_reference_eri3_deriv(obs, dfbs, sp, s1, s2)
                        .unwrap();
                    (
                        eng.compute_eri3_deriv(obs, dfbs, sp, s1, s2)
                            .unwrap()
                            .to_vec(),
                        r,
                    )
                } else {
                    let r = eng.debug_reference_eri3(obs, dfbs, sp, s1, s2).unwrap();
                    (eng.compute_eri3(obs, dfbs, sp, s1, s2).unwrap().to_vec(), r)
                };
                assert_eq!(new.len(), reference.len());
                let key = (ang(dd[sp]), ang(od[s1]), ang(od[s2]));
                let e = stats.entry(key).or_insert((0.0_f64, 0.0_f64));
                for (a, b) in new.iter().zip(&reference) {
                    e.0 = e.0.max((a - b).abs());
                    e.1 = e.1.max(b.abs());
                }
            }
        }
    }
    stats
}

fn check(op: Operator, derivs: bool, label: &str) {
    let (obs, dfbs) = bases("cc-pvtz", "cc-pvtz-ri");
    let stats = compare(op, &obs, &dfbs, derivs);
    assert!(
        stats.len() >= 30,
        "{label}: only {} shell classes",
        stats.len()
    );
    let tensor_max = stats.values().fold(0.0_f64, |m, s| m.max(s.1));
    let bar = REL_TOL * tensor_max + PRECISION;
    let mut worst = 0.0_f64;
    for (k, &(diff, _)) in &stats {
        worst = worst.max(diff);
        assert!(
            diff <= bar,
            "{label}: class {k:?} differs by {diff:.3e} (bar {bar:.3e} = {REL_TOL:.0e} x the \
             tensor maximum {tensor_max:.3e} + {PRECISION:.0e})"
        );
    }
    eprintln!(
        "{label}: {} classes, worst {worst:.2e} absolute ({:.2e} of the tensor maximum \
         {tensor_max:.2e})",
        stats.len(),
        worst / tensor_max
    );
}

#[test]
fn terf_values_match_the_reference_kernel() {
    check(Operator::terf(R0_BOHR), false, "terf values");
}

#[test]
fn terfc_values_match_the_reference_kernel() {
    check(Operator::terfc(R0_BOHR), false, "terfc values");
}

#[test]
fn terf_derivatives_match_the_reference_kernel() {
    check(Operator::terf(R0_BOHR), true, "terf derivatives");
}

#[test]
fn terfc_derivatives_match_the_reference_kernel() {
    check(Operator::terfc(R0_BOHR), true, "terfc derivatives");
}

/// `shells` on each of two H atoms `d` Ångström apart; shell index = atom *
/// shells.len() + position.
fn two_centres(d: f64, shells: Vec<Shell>) -> PreparedBasis {
    tables();
    let mol = Molecule::parse_xyz(&format!("2\n\nH 0 0 0\nH 0.3 -0.2 {d}\n"), 0, 1).unwrap();
    let set = BasisSet {
        name: "screen-test".into(),
        shells: HashMap::from([(1, shells)]),
        ecps: HashMap::new(),
    };
    PreparedBasis::new(&mol, &set).unwrap()
}

fn shell(l: i32, pure: bool, exponents: &[f64], coefficients: &[f64]) -> Shell {
    Shell {
        l,
        pure,
        exponents: exponents.to_vec(),
        coefficients: coefficients.to_vec(),
    }
}

fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

/// Every `stride`-th triple of single-primitive shells must survive a precision
/// just under its largest element. Returns how many were checked.
fn assert_bound_covers_the_integral(op: Operator, bs: &PreparedBasis, stride: usize) -> usize {
    let n = bs.nshells();
    let mut full = Engine::new_3center(op, bs, bs, 0.0).unwrap();
    let mut checked = 0;
    for k in (0..n * n * n).step_by(stride) {
        let (p, i, j) = (k / (n * n), k / n % n, k % n);
        let v = max_abs(full.compute_eri3(bs, bs, p, i, j).unwrap());
        if v < 1e-250 {
            continue; // zero by symmetry or underflow: nothing to bound
        }
        let mut eng = Engine::new_3center(op, bs, bs, 0.999 * v).unwrap();
        assert_eq!(
            eng.debug_eri3_prims(bs, bs, p, i, j).unwrap(),
            (1, 1),
            "{op:?}: shells ({p}|{i} {j}) dropped at a precision below the largest element {v:.3e}"
        );
        checked += 1;
    }
    checked
}

/// The bound is never below the integral it bounds. A block of one primitive
/// triple is dropped exactly when the bound is below the precision, so with a
/// precision just under the block's largest element `v` a dropped block means
/// bound < v. Diffuse to tight, pure and Cartesian, near and far, and l = 7 on
/// every centre (total 21; the table depth allows 23).
#[test]
fn the_primitive_bound_is_at_least_the_integral() {
    let grid = |ls: &[(i32, bool)], exponents: &[f64]| -> Vec<Shell> {
        ls.iter()
            .flat_map(|&(l, pure)| exponents.iter().map(move |&e| shell(l, pure, &[e], &[1.0])))
            .collect()
    };
    let low = [(0, true), (1, true), (2, false), (3, true), (4, true)];
    let mut checked = 0;
    for op in [Operator::terf(R0_BOHR), Operator::terfc(R0_BOHR)] {
        for d in [0.9, 4.0, 15.0] {
            // 40 shells; 101 is coprime to 40, so the walk reaches every one.
            let bs = two_centres(d, grid(&low, &[0.02, 0.7, 45.0, 2.0e3]));
            checked += assert_bound_covers_the_integral(op, &bs, 101);
        }
        let high = two_centres(1.5, grid(&[(7, true)], &[0.02, 45.0]));
        assert!(assert_bound_covers_the_integral(op, &high, 5) > 0);
    }
    assert!(checked > 1500, "only {checked} triples checked");
}

/// Tight s functions on one centre see 1/r (terfc is within 0.5 % of it), where
/// the bound is (C/2) sqrt(1 + (a + b)/p) = 1.710 times the integral at
/// p = a + b. So the triple survives at 1.70 times the integral and is dropped at
/// 1.75: the implemented constant is the derived one.
#[test]
fn the_primitive_bound_is_as_tight_as_derived() {
    let bs = two_centres(
        1.0,
        vec![
            shell(0, true, &[2500.0], &[1.0]),
            shell(0, true, &[5000.0], &[1.0]),
        ],
    );
    let op = Operator::terfc(R0_BOHR);
    let mut full = Engine::new_3center(op, &bs, &bs, 0.0).unwrap();
    let v = max_abs(full.compute_eri3(&bs, &bs, 1, 0, 0).unwrap());
    let kept = |f: f64| {
        Engine::new_3center(op, &bs, &bs, f * v)
            .unwrap()
            .debug_eri3_prims(&bs, &bs, 1, 0, 0)
            .unwrap()
            .0
    };
    // Precision 0 keeps everything.
    assert_eq!((kept(0.0), kept(1.70), kept(1.75)), (1, 1, 0));
}

/// Compare the engine at `precision` with the one at 0 over every `stride`-th
/// shell triple. Returns (largest difference, largest element, primitive
/// triples evaluated, primitive triples).
fn screened_against_unscreened(
    op: Operator,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    precision: f64,
    stride: usize,
) -> (f64, f64, usize, usize) {
    let mut full = Engine::new_3center(op, obs, dfbs, 0.0).unwrap();
    let mut cut = Engine::new_3center(op, obs, dfbs, precision).unwrap();
    let n = obs.nshells();
    let (mut diff, mut top, mut kept, mut total) = (0.0_f64, 0.0_f64, 0, 0);
    for k in (0..dfbs.nshells() * n * n).step_by(stride) {
        let (p, i, j) = (k / (n * n), k / n % n, k % n);
        let a = full.compute_eri3(obs, dfbs, p, i, j).unwrap().to_vec();
        let b = cut.compute_eri3(obs, dfbs, p, i, j).unwrap();
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            diff = diff.max((x - y).abs());
            top = top.max(x.abs());
        }
        let (e, t) = cut.debug_eri3_prims(obs, dfbs, p, i, j).unwrap();
        kept += e;
        total += t;
    }
    (diff, top, kept, total)
}

#[test]
fn the_primitive_screen_stays_within_the_precision() {
    // Contracted shells from diffuse to tight.
    let (e, c) = ([900.0, 12.0, 0.4, 0.02], [0.05, 0.4, 0.5, 0.3]);
    let orbital = || {
        vec![
            shell(0, true, &e, &c),
            shell(1, true, &e, &c),
            shell(2, false, &e, &c),
            shell(3, true, &e[1..], &c[1..]),
            shell(4, true, &e[2..], &c[2..]),
        ]
    };
    let aux = || {
        vec![
            shell(0, true, &e[1..], &c[1..]),
            shell(2, true, &e[1..], &c[1..]),
            shell(5, true, &e[2..], &c[2..]),
        ]
    };
    // Strides are coprime to the number of orbital shells.
    let mut cases: Vec<(String, PreparedBasis, PreparedBasis, usize)> = [1.2, 6.0, 25.0]
        .iter()
        .map(|&d| {
            let label = format!("contracted shells at {d} A");
            (label, two_centres(d, orbital()), two_centres(d, aux()), 3)
        })
        .collect();
    let (o, a) = bases("aug-cc-pvtz", "aug-cc-pvtz-rifit");
    cases.push(("water aug-cc-pVTZ".into(), o, a, 43));

    for op in [Operator::terf(R0_BOHR), Operator::terfc(R0_BOHR)] {
        for precision in [1e-14, 1e-10, 1e-6] {
            let (mut all_kept, mut all) = (0, 0);
            for (label, obs, dfbs, stride) in &cases {
                let (diff, top, kept, total) =
                    screened_against_unscreened(op, obs, dfbs, precision, *stride);
                eprintln!(
                    "{op:?} {label}, precision {precision:.0e}: {kept}/{total} primitive \
                     triples, worst difference {diff:.1e}, largest element {top:.1e}"
                );
                let bar = precision + REL_TOL * top;
                assert!(
                    diff <= bar,
                    "{op:?} {label}: screened differs by {diff:.3e} at precision \
                     {precision:.0e} (bar {bar:.3e})"
                );
                all_kept += kept;
                all += total;
            }
            assert!(
                all_kept < all,
                "{op:?}: precision {precision:.0e} dropped nothing"
            );
        }
    }
}

/// Serial time of a sample of (P|μν) shell triples with the primitive screen at
/// the density-fitting precision and without it, in one binary. The molecule
/// and bases come from TERF_SCREEN_XYZ, TERF_SCREEN_OBS and TERF_SCREEN_AUX. A
/// measurement, not a check: run with `--ignored --nocapture`.
#[test]
#[ignore = "timing measurement; run with --ignored --nocapture"]
fn time_the_primitive_screen() {
    tables();
    let var = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("set {k}"));
    let xyz = std::fs::read_to_string(var("TERF_SCREEN_XYZ")).unwrap();
    let mol = Molecule::parse_xyz(&xyz, 0, 1).unwrap();
    let set = |k: &str| PreparedBasis::new(&mol, &basis::bundled(&var(k)).unwrap()).unwrap();
    let (obs, dfbs) = (set("TERF_SCREEN_OBS"), set("TERF_SCREEN_AUX"));
    let op = Operator::terfc(0.9 / 0.529_177_210_92);
    let n = obs.nshells();
    let all = dfbs.nshells() * n * n;
    // About 200k triples; a stride coprime to n visits every shell class.
    let mut stride = (all / 200_000).max(1);
    while (2..=stride).any(|f| stride % f == 0 && n % f == 0) {
        stride += 1;
    }
    let precisions = [0.0, ferric_integrals::engine_pool::DF_ERI_PRECISION];
    let engine = |precision: f64| Engine::new_3center(op, &obs, &dfbs, precision).unwrap();
    for round in 0..3 {
        let secs = precisions.map(|precision| {
            let mut eng = engine(precision);
            let t = std::time::Instant::now();
            for k in (0..all).step_by(stride) {
                let v = eng.compute_eri3(&obs, &dfbs, k / (n * n), k / n % n, k % n);
                std::hint::black_box(v);
            }
            t.elapsed().as_secs_f64()
        });
        eprintln!(
            "round {round}: every primitive {:.2} s, screened {:.2} s, {:.2}x",
            secs[0],
            secs[1],
            secs[0] / secs[1]
        );
    }
    let mut eng = engine(precisions[1]);
    let (mut kept, mut total) = (0, 0);
    for k in (0..all).step_by(stride) {
        let (e, t) = eng
            .debug_eri3_prims(&obs, &dfbs, k / (n * n), k / n % n, k % n)
            .unwrap();
        kept += e;
        total += t;
    }
    eprintln!(
        "primitive triples {kept} of {total}: {:.2}x fewer",
        total as f64 / kept as f64
    );
    let (diff, top, ..) = screened_against_unscreened(op, &obs, &dfbs, precisions[1], stride);
    eprintln!("worst difference {diff:.1e}, largest element {top:.1e}");
    assert!(diff <= precisions[1] + REL_TOL * top);
}

/// Serial wall time of every (P|μν) triple of benzene / cc-pVDZ +
/// cc-pVDZ-RI, values and derivatives, term-list kernel against the
/// reference. A measurement, not a check: run with `--ignored --nocapture`.
#[test]
#[ignore = "timing measurement (~1 min); run with --ignored --nocapture"]
fn time_md_terms_against_reference_on_benzene() {
    tables();
    let xyz = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../testdata/molecules/benzene.xyz"),
    )
    .unwrap();
    let mol = Molecule::parse_xyz(&xyz, 0, 1).unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let op = Operator::terfc(1.55 / 0.529_177_210_92);
    for derivs in [false, true] {
        let mut eng = if derivs {
            Engine::new_3center_deriv(op, &obs, &dfbs, 1e-15).unwrap()
        } else {
            Engine::new_3center(op, &obs, &dfbs, 1e-15).unwrap()
        };
        let mut run = |reference: bool| {
            let t = std::time::Instant::now();
            let mut sum = 0.0;
            for sp in 0..dfbs.nshells() {
                for s1 in 0..obs.nshells() {
                    for s2 in 0..=s1 {
                        let v: Vec<f64> = match (derivs, reference) {
                            (false, false) => {
                                eng.compute_eri3(&obs, &dfbs, sp, s1, s2).unwrap().to_vec()
                            }
                            (false, true) => {
                                eng.debug_reference_eri3(&obs, &dfbs, sp, s1, s2).unwrap()
                            }
                            (true, false) => eng
                                .compute_eri3_deriv(&obs, &dfbs, sp, s1, s2)
                                .unwrap()
                                .to_vec(),
                            (true, true) => eng
                                .debug_reference_eri3_deriv(&obs, &dfbs, sp, s1, s2)
                                .unwrap(),
                        };
                        sum += v.iter().map(|x| x * x).sum::<f64>();
                    }
                }
            }
            (t.elapsed().as_secs_f64(), sum)
        };
        let (t_ref, s_ref) = run(true);
        let (t_new, s_new) = run(false);
        eprintln!(
            "{}: reference {t_ref:.2} s, term-list {t_new:.2} s, ratio {:.2}; sum2 {s_ref:.15e} vs {s_new:.15e}",
            if derivs { "derivatives" } else { "values" },
            t_ref / t_new
        );
    }
}
