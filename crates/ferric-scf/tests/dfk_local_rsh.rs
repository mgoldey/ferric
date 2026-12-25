//! The pair-major RI-K tensors of a range-separated hybrid (`erfc(ωr)/r` and
//! `erf(ωr)/r`), which carry the local exchange route
//! (`ferric_scf::df_pair::local`) to those functionals.
//!
//! * The fit is the aux-major route's: K agrees to rounding with nothing
//!   screened, on the occupied and on the density path, for both operators.
//! * The `erf` tensor holds only the metric's kept modes.
//! * Its K does not depend on the order of the atoms.
//! * Its fill and dressing are bit-identical across rayon thread counts.
//! * Each half's exchange-energy change stays within the bound the build
//!   reports, and that within its tolerance.
//! * ωB97X energies with `ri_k_local` set match the default route, closed and
//!   open shell; two far-apart chains cost no error of their own; unset, the
//!   default route runs; a budget too small for the two tensors keeps the local
//!   route and its energy.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::df_k::{DfK, DfkMetricRoute, RiKPrecision};
use ferric_scf::df_pair::local::override_local_tol_for_test;
use ferric_scf::df_pair::pair_major_count_for_test;
use ferric_scf::fock::KBuilder;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::uhf::solve_uhf;
use ferric_scf::RshKRequest;
use ndarray::Array2;

const AUX: &str = "def2-universal-jkfit";
const OMEGA: f64 = 0.3;

/// A linear chain of `nw` waters, 2.85 Å apart (the benchmark geometry).
fn chain(nw: usize) -> String {
    let mut s = format!("{}\nwater chain\n", 3 * nw);
    for k in 0..nw {
        let x = 2.85 * k as f64;
        s += &format!(
            "O {x:.6} 0 0\nH {:.6} 0 0\nH {:.6} 0.926627 0\n",
            x + 0.9572,
            x - 0.239987
        );
    }
    s
}

fn bases(nw: usize, name: &str) -> (PreparedBasis, PreparedBasis) {
    let mol = Molecule::parse_xyz(&chain(nw), 0, 1).unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled(name).unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled(AUX).unwrap()).unwrap();
    (obs, dfbs)
}

/// A deterministic factor with mixed signs, decaying from a centre per column.
fn banded_factor(n: usize, m: usize, width: f64) -> Array2<f64> {
    Array2::from_shape_fn((n, m), |(i, j)| {
        let d = (i as f64 - ((j * n) / m) as f64).abs() / width;
        (((i * 7 + j * 13 + 3) % 17) as f64 / 17.0 - 0.45) * (-d).exp()
    })
}

/// Largest `|a_ij|`; a NaN or infinite entry fails the test (`f64::max`
/// would skip a NaN and report 0).
fn max_abs(a: &Array2<f64>) -> f64 {
    assert!(a.iter().all(|v| v.is_finite()), "a non-finite entry");
    a.iter().fold(0.0f64, |m, v| m.max(v.abs()))
}

/// The pair-major fitter of `op` at `tol`, with `FERRIC_RI_K_LOCAL` ignored
/// while it is set up, so `None` is the dense K whatever the environment says
/// (an explicit tolerance still wins). The override is per thread: called
/// inside a rayon pool, it holds on that thread.
fn attenuated<'a>(
    op: Operator,
    bases: (&PreparedBasis, &PreparedBasis),
    thresh: f64,
    tol: Option<f64>,
) -> Result<Option<DfK<'a>>, ferric_core::error::FerricError> {
    let _env = override_local_tol_for_test(None);
    DfK::pair_major_attenuated_for_test(op, bases, thresh, tol)
}

fn k_occ(dfk: &mut DfK<'_>, c: &Array2<f64>) -> Array2<f64> {
    let mut k = Array2::zeros((c.nrows(), c.nrows()));
    dfk.build_from_occ(c, &mut k).unwrap();
    k
}

/// Same operator, same metric cut, nothing screened: the two layouts hold the
/// same fit. Catches a wrong factor orientation, a dropped or doubled block of
/// columns, an unmirrored pair, and a mode cut that differs from the
/// aux-major one. cc-pVDZ also exercises the column rotation.
#[test]
fn both_attenuated_tensors_give_the_aux_major_k() {
    for name in ["def2-svp", "cc-pvdz"] {
        let (obs, dfbs) = bases(2, name);
        let n = obs.nbasis();
        let c = banded_factor(n, 10, 8.0);
        for op in [Operator::erfc(OMEGA), Operator::erf(OMEGA)] {
            let mut aux = DfK::new(op, &obs, &dfbs, usize::MAX / 4).unwrap();
            let mut pair = attenuated(op, (&obs, &dfbs), 0.0, None)
                .unwrap()
                .expect("an unbounded budget takes the pair route");
            assert!(pair.is_pair_major() && !aux.is_pair_major());
            let want = k_occ(&mut aux, &c);
            // The rounding floor of the aux-major reference: its erf dressing
            // amplifies rounding by the smallest kept mode's `λ^{-1/2}`.
            let floor = if op == Operator::erf(OMEGA) {
                1e-9
            } else {
                1e-12
            };
            let err = max_abs(&(&k_occ(&mut pair, &c) - &want)) / max_abs(&want);
            assert!(err < floor, "{name} {:?} occupied: {err:e}", op.kind);
            let d = c.dot(&c.t());
            let mut got = Array2::zeros((n, n));
            pair.build_from_density_factor(&d, &mut got).unwrap();
            let err = max_abs(&(&got - &want)) / max_abs(&want);
            assert!(
                err < floor.max(1e-10),
                "{name} {:?} density: {err:e}",
                op.kind
            );
        }
    }
}

/// At the SCF's pair screen the difference from the unscreened aux-major K is
/// far below any tolerance the local route is run at.
#[test]
fn the_pair_screen_moves_k_by_less_than_1e_11() {
    let (obs, dfbs) = bases(4, "def2-svp");
    let c = banded_factor(obs.nbasis(), 20, 8.0);
    for op in [Operator::erfc(OMEGA), Operator::erf(OMEGA)] {
        let mut aux = DfK::new(op, &obs, &dfbs, usize::MAX / 4).unwrap();
        let mut pair = attenuated(op, (&obs, &dfbs), 1e-12, None).unwrap().unwrap();
        let err = max_abs(&(&k_occ(&mut pair, &c) - &k_occ(&mut aux, &c)));
        println!("{:?}: {err:e}", op.kind);
        assert!(err < 1e-11, "{:?}: {err:e}", op.kind);
    }
}

/// The erf metric has near-null modes in a JK-fit basis; the tensor holds the
/// kept ones only, and erfc's metric (Cholesky-dressed) keeps every function.
#[test]
fn the_long_range_tensor_holds_only_the_kept_modes() {
    let (obs, dfbs) = bases(2, "def2-svp");
    let naux = dfbs.nbasis();
    let fitter = |op| attenuated(op, (&obs, &dfbs), 1e-12, None).unwrap().unwrap();
    let (sr, lr) = (fitter(Operator::erfc(OMEGA)), fitter(Operator::erf(OMEGA)));
    let rows = |k: &DfK<'_>| k.pair_rows_for_test().unwrap();
    assert_eq!(rows(&sr), naux);
    assert!(
        rows(&lr) < naux && rows(&lr) > naux / 2,
        "{} of {naux} rows",
        rows(&lr)
    );
    // The fitter reports the factorisation that dressed it.
    assert_eq!(sr.metric_route(), DfkMetricRoute::Cholesky);
    assert_eq!(lr.metric_route(), DfkMetricRoute::Eigh);
}

/// A bad local tolerance is refused whichever route the request would take:
/// here f32 storage, where the pair-major route declines and the aux-major
/// one would otherwise build without reading it.
#[test]
fn a_bad_local_tolerance_is_refused_before_a_route_is_picked() {
    let mol = Molecule::parse_xyz(&chain(1), 0, 1).unwrap();
    let prep = PreparedBasis::new(&mol, &basis::bundled("def2-svp").unwrap()).unwrap();
    let ctx = ParallelContext::default();
    for bad in [0.0, -1e-6, f64::NAN] {
        let request = RshKRequest {
            precision: RiKPrecision::F32,
            local: Some(bad),
            pair_thresh: 1e-12,
            gc_rotation: None,
            config_budget: 0,
            storage: ferric_integrals::three_index_source::jk_storage(),
        };
        let got = ferric_scf::build_rsh_dfk_pair(
            &ctx,
            &mol,
            &prep,
            &ferric_scf::FitBasis::bundled(AUX).unwrap(),
            OMEGA,
            usize::MAX / 4,
            request,
        );
        assert!(got.is_err(), "ri_k_local = {bad} was taken");
    }
}

/// The fixed blocking of the fill and the dressing sets every bit.
#[test]
fn the_long_range_k_is_bit_identical_across_thread_counts() {
    let (obs, dfbs) = bases(3, "def2-svp");
    let c = banded_factor(obs.nbasis(), 15, 8.0);
    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let op = Operator::erf(OMEGA);
                let mut t = attenuated(op, (&obs, &dfbs), 1e-12, None).unwrap().unwrap();
                k_occ(&mut t, &c)
            })
    };
    assert_eq!(run(1), run(3));
}
/// Reordering the atoms leaves the long-range K alone. The kept-modes
/// dressing projects the integrals onto each mode before scaling by
/// `λ^{-1/2}` (up to 1e5), so rounding is not spread over every row; the
/// aux-major `V^{-1/2}` route moves by 1.6e-10 under this reordering
/// (measured), which is why the comparison above allows 1e-9 for `erf`.
#[test]
fn the_long_range_k_does_not_depend_on_the_atom_order() {
    let k = |swap: bool| {
        let xyz = chain(2);
        let mut atoms: Vec<&str> = xyz.lines().skip(2).collect();
        if swap {
            atoms.rotate_left(3);
        }
        let mol = Molecule::parse_xyz(&format!("6\n\n{}\n", atoms.join("\n")), 0, 1).unwrap();
        let obs = PreparedBasis::new(&mol, &basis::bundled("def2-svp").unwrap()).unwrap();
        let dfbs = PreparedBasis::new(&mol, &basis::bundled(AUX).unwrap()).unwrap();
        let n = obs.nbasis();
        // The two waters carry the same shells, so swapping them shifts every
        // AO index by half the basis.
        let at = |i: usize| if swap { (i + n / 2) % n } else { i };
        let c = banded_factor(n, 10, 8.0);
        let c = Array2::from_shape_fn(c.dim(), |(i, j)| c[(at(i), j)]);
        let op = Operator::erf(OMEGA);
        let mut dfk = attenuated(op, (&obs, &dfbs), 0.0, None).unwrap().unwrap();
        let k = k_occ(&mut dfk, &c);
        Array2::from_shape_fn((n, n), |(i, j)| k[(at(i), at(j))])
    };
    let (a, b) = (k(false), k(true));
    let err = max_abs(&(&a - &b)) / max_abs(&a);
    assert!(err < 1e-12, "{err:e}");
}

/// `|tr(P ΔK)| ≤ β ≤ tol` for each half, `β` the bound of the build. The
/// second factor has one orbital 2^24 times smaller than the other, so the
/// pivoted Cholesky stops before it: a plan that is taken must count what the
/// factor leaves out, and one that cannot must run the dense K.
#[test]
fn each_half_stays_within_its_reported_bound() {
    let (obs, dfbs) = bases(6, "def2-svp");
    let n = obs.nbasis();
    let mut stopped = Array2::<f64>::zeros((n, 2));
    stopped[(1, 0)] = 4096.0;
    stopped[(2, 1)] = 1.0 / 4096.0;
    for op in [Operator::erfc(OMEGA), Operator::erf(OMEGA)] {
        for (what, c, tols) in [
            ("banded", banded_factor(n, 30, 6.0), [1e-2, 1e-4]),
            ("early stop", stopped.clone(), [1e-2, 1e-4]),
        ] {
            let p = c.dot(&c.t());
            let build = |tol| attenuated(op, (&obs, &dfbs), 1e-12, tol).unwrap().unwrap();
            let dense = k_occ(&mut build(None), &c);
            let mut taken = 0;
            for tol in tols {
                let mut dfk = build(Some(tol));
                let de = ((&k_occ(&mut dfk, &c) - &dense) * &p).sum().abs();
                match dfk.local_bound_for_test(&c) {
                    Some(b) => {
                        taken += 1;
                        assert!(b <= tol, "{what} {:?}: bound {b:e} over {tol:e}", op.kind);
                        assert!(de <= b, "{what} {:?}: {de:e} over {b:e}", op.kind);
                    }
                    None => assert_eq!(de, 0.0, "{what} {:?}: a refused plan", op.kind),
                }
            }
            assert!(what != "banded" || taken > 0, "{:?}: never local", op.kind);
        }
    }
}

/// An ωB97X run of `xyz` (doublet when `charge` is 1): the energy and how many
/// pair-major tensors its set-up built.
/// `FERRIC_RI_K_LOCAL` is ignored, so an unset `ri_k_local` is the default
/// route whatever the environment says.
fn wb97x(xyz: &str, charge: i32, tweak: impl Fn(RhfConfig) -> RhfConfig) -> (f64, usize) {
    let _env = override_local_tol_for_test(None);
    let aux = || ferric_scf::options::AuxBasis::parse(AUX).unwrap();
    let mol = Molecule::parse_xyz(xyz, charge, 1 + charge as usize).unwrap();
    let prep = PreparedBasis::new(&mol, &basis::bundled("def2-svp").unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let ctx = ParallelContext::default();
    let mut cfg = RhfConfig::default()
        .with_energy_conv(1e-9)
        .with_density_conv(1e-7)
        .with_max_iter(200)
        .with_df_j_aux(aux())
        .with_df_k_aux(aux());
    cfg.xc = Some("HYB_GGA_XC_WB97X".into());
    let cfg = tweak(cfg);
    let before = pair_major_count_for_test();
    let r = if charge == 0 {
        solve_rhf(&ctx, &mol, &prep, op, &bounds, &cfg)
    } else {
        solve_uhf(&ctx, &mol, &prep, &bounds, &cfg)
    }
    .unwrap();
    assert!(r.converged);
    (r.energy, pair_major_count_for_test() - before)
}

/// Unset, no pair-major tensor is built for either half; set, both are, and
/// the energy is the default route's. 1e-8 Ha: the tolerance, and well above
/// the default route's own `erf` rounding.
#[test]
fn wb97x_energies_match_the_default_route_closed_and_open_shell() {
    let xyz = chain(4);
    for charge in [0, 1] {
        let (default, n) = wb97x(&xyz, charge, |c| c);
        assert_eq!(n, 0, "charge {charge}: the default route changed");
        let (local, n) = wb97x(&xyz, charge, |c| c.with_ri_k_local(1e-8));
        assert_eq!(n, 2, "charge {charge}: both halves take the pair route");
        let de = local - default;
        assert!(de.abs() <= 1e-8, "charge {charge}: {de:e}");
    }
}

/// Two chains 500 Å apart, no pair of functions between them: each keeps its
/// own groups of Cholesky vectors (15 occupied orbitals each, not a multiple
/// of the group), so at the same schedule step what the local route changes in
/// the pair is twice what it changes in one. The bound of the pair is twice
/// one chain's, so the pair gets twice the tolerance: at an equal one it can
/// take a tighter step, and then the two changes differ by up to the
/// tolerance.
#[test]
fn far_apart_fragments_add_no_error() {
    const TOL: f64 = 1e-3;
    let one = chain(3);
    let atoms: Vec<&str> = one.lines().skip(2).collect();
    let far = atoms.iter().map(|l| {
        let (xy, z) = l.rsplit_once(' ').unwrap();
        format!("{xy} {}", z.parse::<f64>().unwrap() + 500.0)
    });
    let both: Vec<String> = atoms.iter().map(|l| l.to_string()).chain(far).collect();
    let both = format!("{}\n\n{}\n", both.len(), both.join("\n"));
    let change = |xyz: &str, tol: f64| {
        let run = |tol| {
            let tight = |c: RhfConfig| c.with_energy_conv(1e-11).with_density_conv(1e-9);
            wb97x(xyz, 0, |c| tight(c).with_ri_k_local(tol)).0
        };
        run(tol) - run(1e-9)
    };
    let (de2, de1) = (change(&both, 2.0 * TOL), change(&one, TOL));
    println!("{de2:e} against 2 x {de1:e}");
    assert!(de1.abs() > 1e-8, "nothing was truncated: {de1:e}");
    assert!(
        (de2 - 2.0 * de1).abs() <= 1e-10,
        "{de2:e} against 2 x {de1:e}"
    );
}

/// A budget that does not hold the two pair-major tensors keeps them in bands
/// and runs the same local route: the energy is the ample run's to rounding,
/// while the route itself moves it by far more, so a dropped or loosened one
/// shows. The run says what it did with the tensors.
///
/// MUTATION: take the aux-major route in `rsh_fitter` when `short` is set (what
/// it did until 2026-12-24): RED at every budget.
#[test]
fn a_tight_budget_keeps_the_local_route() {
    if ferric_testkit::pool::rerun_in_own_process() {
        return;
    }
    use ferric_core::memory::{choices, pool};
    let _slot = ferric_testkit::pool::CleanSlot::acquire();
    const TOL: f64 = 1e-3;
    let (obs, dfbs) = bases(3, "def2-svp");
    let square = obs.nbasis() * obs.nbasis() * dfbs.nbasis() * 8;
    let run = |tol: f64, budget: usize| {
        // The record of choices lives in the pool: a new one for each run.
        pool::install_global(pool::MemoryPool::with_capacity_bytes(1 << 32));
        wb97x(&chain(3), 0, |c| {
            let mut c = c.with_energy_conv(1e-11).with_density_conv(1e-9);
            c.three_index_budget_bytes = budget;
            c.with_ri_k_local(tol)
        })
    };
    let banded = || {
        choices::snapshot()
            .iter()
            .any(|c| c.site == "rsh-ri-k-local" && c.chosen.contains("aux rows at a time"))
    };
    let (ample, n) = run(TOL, 8 * square);
    assert!(n == 2 && !banded(), "both tensors held whole");
    let (dense, _) = run(1e-9, 8 * square);
    let cut = (ample - dense).abs();
    assert!(cut > 1e-8, "vacuous: the route moves E by {cut:e}");
    // The first budget holds either tensor, not both.
    let size = |op| {
        let t = attenuated(op, (&obs, &dfbs), 1e-12, None).unwrap().unwrap();
        t.resident_tensor_bytes()
    };
    let (sr, lr) = (size(Operator::erfc(OMEGA)), size(Operator::erf(OMEGA)));
    let one = square + square / 4;
    assert!(sr.max(lr) < one && one < sr + lr, "vacuous: {sr}, {lr}");
    for budget in [one, square / 8] {
        let (tight, n) = run(TOL, budget);
        assert_eq!(n, 2, "budget {budget}: the local route was dropped");
        assert!(banded(), "budget {budget}: not recorded");
        let de = (tight - ample).abs();
        assert!(de < 1e-10, "budget {budget}: {de:e}");
    }
}
