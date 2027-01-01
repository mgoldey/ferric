//! `rs_mp2_lr_rpa_matched_on`: `lr-rings` with the matched local second
//! order and the exact long-range dRPA.
//!
//! # What is claimed
//!
//! - `eps = 0` is the exact `lr-rings`, term by term, to 1e-10 Ha for erf
//!   and terf. The reference is the canonical scan: other orbitals, closed
//!   denominators and no iterative solve.
//! - A finite cutoff drops elements, and its error shrinks with `eps`. The
//!   error of the matched subtraction is smaller than the one of the complete
//!   subtraction with the same MP2 energy.
//! - Both second-order terms are solved on one set with one set of weights.
//! - Along a bond stretch the truncation error has no step. The third
//!   difference of a function without steps falls by 8 when the step is
//!   halved; a jump keeps it. The sharp mask (ratio 1) is the control: the
//!   same code with a hard cutoff fails the bar.
//! - Open shells, `mixed-rings`, the rings of all ranges, the smaller fitting set
//!   and bad settings are refused by name.
//!
//! System: water, H2, and two H2 molecules 2.6 to 2.9 Å apart, cc-pVDZ with
//! cc-pvdz-rifit; erf 0.673 Å⁻¹, terf r0 = 0.73 Å.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_core::units::{ANGSTROM_TO_BOHR, BOHR_INV_PER_ANG_INV};
use ferric_integrals::operator::Operator;
use ferric_mp2::cutoff::{smoothstep, Cutoff};
use ferric_mp2::lmp2_amplitude::{checked_vvhv, localized_spaces_lambda};
use ferric_mp2::local_pairs::{dressed_local_factor, PairSystem, Place};
use ferric_rpa::lr_local_fit::LrLocalFit;
use ferric_rpa::rs_mp2_rpa::{
    rs_mp2_lr_rpa_on, Attenuator, RingSelection, RsMp2RpaConfig, RsMp2RpaFormulation,
    RsMp2RpaResult,
};
use ferric_rpa::rs_mp2_rpa_matched::{rs_mp2_lr_rpa_matched_on, MatchedLocal};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::{PreparedSystem, ScfResult};
use ferric_testkit::paths::use_terf_tables;
use ndarray::{s, Array2, Array4};

const WATER: &str = "3\nwater\nO 0.000000 0.000000 0.117790\nH 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161\n";

struct Case {
    sys: PreparedSystem,
    rhf: ScfResult,
    aux: basis::BasisSet,
}

fn case(xyz: &str) -> Case {
    let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
    let sys = PreparedSystem::new(mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
    let bounds = SchwarzBounds::compute(Operator::coulomb(), sys.basis()).unwrap();
    let rhf = solve_rhf(
        &ParallelContext::default(),
        sys.mol(),
        sys.basis(),
        Operator::coulomb(),
        &bounds,
        &RhfConfig::default()
            .with_max_iter(400)
            .with_energy_conv(1e-11)
            .with_density_conv(1e-10),
    )
    .unwrap();
    assert!(rhf.converged);
    let aux = basis::bundled("cc-pvdz-rifit").unwrap();
    Case { sys, rhf, aux }
}

fn erf() -> RsMp2RpaConfig {
    RsMp2RpaConfig {
        omega: 0.673 * BOHR_INV_PER_ANG_INV,
        ..Default::default()
    }
}

fn terf() -> RsMp2RpaConfig {
    use_terf_tables();
    RsMp2RpaConfig {
        attenuator: Attenuator::Terf,
        r0: 0.73 * ANGSTROM_TO_BOHR,
        ..Default::default()
    }
}

impl Case {
    fn exact(&self, cfg: &RsMp2RpaConfig) -> RsMp2RpaResult {
        let aux = self.sys.prepare_aux(&self.aux).unwrap();
        rs_mp2_lr_rpa_on(&aux, &self.rhf, cfg).unwrap()
    }

    fn matched(&self, cfg: &RsMp2RpaConfig, local: MatchedLocal) -> RsMp2RpaResult {
        let aux = self.sys.prepare_aux(&self.aux).unwrap();
        rs_mp2_lr_rpa_matched_on(&aux, &self.rhf, cfg, &local).unwrap()
    }
}

fn zero_cutoff_is_lr_rings(cfg: &RsMp2RpaConfig) {
    let c = case(WATER);
    for frozen_core in [0, 1] {
        let cfg = RsMp2RpaConfig {
            frozen_core,
            ..cfg.clone()
        };
        let want = c.exact(&cfg);
        let got = c.matched(&cfg, MatchedLocal::new(0.0));
        for (name, a, b) in [
            ("MP2[C]", got.e_mp2_full, want.e_mp2_full),
            ("dMP2[lr]", got.e_dmp2_lr, want.e_dmp2_lr),
            ("e_corr", got.e_corr, want.e_corr),
            ("total", got.total_energy, want.total_energy),
        ] {
            println!("frozen {frozen_core} {name}: {a:.12} {b:.12}");
            assert!((a - b).abs() < 1e-10, "{name}: {a} against {b}");
        }
        let ring = |r: &RsMp2RpaResult| r.e_drpa_lr.unwrap();
        assert!((ring(&got) - ring(&want)).abs() < 1e-12);
        let m = got.matched.unwrap();
        assert_eq!((m.kept_fraction, m.pairs), (1.0, m.pairs_total));
        // what the run does not compute is not a number
        assert!(got.e_sr_mp2.is_nan() && got.lr.e_mp2.is_nan() && got.e_corr_split.is_none());
    }
}

#[test]
fn zero_cutoff_is_lr_rings_erf() {
    zero_cutoff_is_lr_rings(&erf());
}

#[test]
fn zero_cutoff_is_lr_rings_terf() {
    zero_cutoff_is_lr_rings(&terf());
}

/// The localization named is the one used: it is reported, it leaves the
/// `eps = 0` energy alone, and it changes what a finite cutoff keeps.
#[test]
fn another_localization_is_used_and_exact_at_zero_cutoff() {
    use ferric_mo::localize::OccupiedScheme::PipekMezey;
    let (c, cfg) = (case(WATER), erf());
    let run = |eps: f64, pm: bool| {
        let mut local = MatchedLocal::new(eps);
        if pm {
            (local.localization, local.lambda_boys) = (PipekMezey, 0.0);
        }
        c.matched(&cfg, local)
    };
    let (boys, pm) = (run(0.0, false), run(0.0, true));
    assert_eq!(pm.lambda_boys.unwrap().localization, PipekMezey);
    let d = (boys.e_corr - pm.e_corr).abs();
    assert!(d < 1e-10, "eps = 0 moved by {d:e}");
    let d = (run(1e-3, false).e_corr - run(1e-3, true).e_corr).abs();
    assert!(d > 1e-8, "the cutoff saw the same orbitals: {d:e}");
}

fn the_error_shrinks_with_the_cutoff(cfg: &RsMp2RpaConfig) {
    let c = case(WATER);
    let exact = c.exact(cfg);
    let mut last = f64::INFINITY;
    let mut kept = 0.0;
    for eps in [9e-3, 3e-3, 9e-4, 3e-4] {
        let r = c.matched(cfg, MatchedLocal::new(eps));
        let m = r.matched.unwrap();
        let err = r.e_corr - exact.e_corr;
        let complete = r.e_mp2_full - exact.e_mp2_full;
        println!("eps {eps:.0e}: matched {err:+.3e}, complete {complete:+.3e} Ha; {m}");
        assert!(m.kept_fraction > kept && m.kept_fraction < 1.0);
        assert!(err.abs() > 1e-7, "vacuous: the cutoff does nothing");
        assert!(err.abs() < last && err.abs() < complete);
        (last, kept) = (err.abs(), m.kept_fraction);
    }
}

#[test]
fn the_error_shrinks_with_the_cutoff_erf() {
    the_error_shrinks_with_the_cutoff(&erf());
}

#[test]
fn the_error_shrinks_with_the_cutoff_terf() {
    the_error_shrinks_with_the_cutoff(&terf());
}

/// For one occupied orbital the exchange energy equals the direct one, so
/// `E_dMP2 = 2 E_MP2` for the same operator on the same weighted elements. At a
/// large omega the long range is the Coulomb operator but for `erfc(omega r)/r`,
/// whose integral over space is `pi/omega^2`: the identity then holds at any
/// cutoff, to that difference, if and only if both terms see one set with one set
/// of weights.
///
/// The tolerance is that difference, measured where no element is dropped and
/// every weight is 1. It is checked to be the operator's by its `omega^-2`, and
/// doubled because a cutoff changes which elements carry it.
#[test]
fn both_second_order_terms_see_the_same_weights() {
    let c = case("2\nH2\nH 0 0 -0.37\nH 0 0 0.37\n");
    let at = |omega: f64, eps: f64| {
        let cfg = RsMp2RpaConfig {
            omega,
            ..Default::default()
        };
        let r = c.matched(&cfg, MatchedLocal::new(eps));
        let miss = r.e_dmp2_lr - 2.0 * r.e_mp2_full;
        (miss, r)
    };
    const OMEGA: f64 = 1e5;
    let (miss_whole, whole) = at(OMEGA, 0.0);
    let falls = at(OMEGA / 10.0, 0.0).0 / miss_whole;
    assert!((falls - 100.0).abs() < 1.0, "not the operator's: {falls}");
    let tol = 2.0 * miss_whole.abs();
    for eps in [9e-3, 3e-2, 9e-2] {
        let (miss, r) = at(OMEGA, eps);
        let m = r.matched.unwrap();
        let cut = r.e_mp2_full - whole.e_mp2_full;
        println!("eps {eps:.0e}: miss {miss:+.2e} of {tol:.2e}, cut {cut:+.2e} Ha; {m}");
        assert!(cut > 1e-5 && r.e_mp2_full < -1e-3, "vacuous: {cut:.2e}");
        assert!(miss.abs() < tol, "{miss:+.2e} over {tol:.2e}");
    }
}

/// `max |third difference|` of `y`, over every `stride`-th value.
fn third_difference(y: &[f64], stride: usize) -> f64 {
    let y: Vec<f64> = y.iter().step_by(stride).copied().collect();
    y.windows(4)
        .map(|w| (w[3] - 3.0 * w[2] + 3.0 * w[1] - w[0]).abs())
        .fold(0.0, f64::max)
}

impl Case {
    /// `E_MP2[C] - E_dMP2[lr]` from the public pieces: dense integrals, and
    /// `(w A w + (1 - w^2) D) y = w J` on every element, with the weights
    /// `switch(w)` of the weights `w` that the run's pattern has. The equation
    /// and the solver are not the run's, which adds a level shift on the kept
    /// elements.
    fn pair_energy(
        &self,
        cfg: &RsMp2RpaConfig,
        local: MatchedLocal,
        switch: fn(f64) -> f64,
    ) -> f64 {
        let aux = self.sys.prepare_aux(&self.aux).unwrap();
        let (mol, obs, bs) = (self.sys.mol(), self.sys.basis(), self.sys.basis_set());
        let (vvhv, _) = checked_vvhv(mol, obs, bs, &self.rhf, "t").unwrap();
        let lambda = local.lambda_boys;
        let sp = localized_spaces_lambda(mol, obs, &self.rhf, 0, &vvhv, lambda).unwrap();
        let (basis, orbitals) = ((obs, aux.basis()), (&sp.c_locc, &sp.c_vloc));
        let at = Place::default();
        let b = dressed_local_factor(basis, Operator::coulomb(), orbitals, None).unwrap();
        let cut = Cutoff {
            eps: local.eps,
            ratio: local.switch_ratio,
        };
        let kept = PairSystem::from_spaces(b.view(), &sp, cut, None).unwrap();
        let all = PairSystem::from_spaces(b.view(), &sp, 0.0, None).unwrap();
        let lr = match cfg.attenuator {
            Attenuator::Terf => Operator::terf(cfg.r0),
            _ => Operator::erf(cfg.omega),
        };
        let j_c = all.values_from_factor(b.view(), at).unwrap();
        let j_l = all.values_of_operator(basis, lr, orbitals, at).unwrap();
        let (j_c, j_l) = (j_c.to_dense(None).unwrap(), j_l.to_dense(None).unwrap());
        let (f_oo, f_vv) = (&sp.f_oo, &*sp.f_vv);
        let d = Array4::from_shape_fn(j_c.dim(), |(i, j, a, b)| {
            f_vv[[a, a]] + f_vv[[b, b]] - f_oo[[i, i]] - f_oo[[j, j]]
        });
        // the shift of the run is D (1/w^2 - 1)
        let mut w = Array4::<f64>::zeros(j_c.dim());
        for pb in &kept.ragged().pairs {
            let shape = (pb.da.len(), pb.db.len());
            let on = Array2::from_shape_vec(shape, pb.pat.clone()).unwrap();
            let ones = on.mapv(f64::from);
            for ((r, c), inv) in pb.denom.divide(&ones).indexed_iter() {
                let (a, b) = (pb.da[r], pb.db[c]);
                let weight = switch((inv * d[[pb.i, pb.j, a, b]]).sqrt().min(1.0));
                w[[pb.i, pb.j, a, b]] = weight;
                w[[pb.j, pb.i, b, a]] = weight;
            }
        }
        let fock = |t: &Array4<f64>| {
            let (no, _, nv, _) = t.dim();
            let mut out = Array4::<f64>::zeros(t.dim());
            for (i, j) in (0..no).flat_map(|i| (0..no).map(move |j| (i, j))) {
                let block = |i: usize, j: usize| t.slice(s![i, j, .., ..]);
                let mut x: Array2<f64> = f_vv.dot(&block(i, j)) + block(i, j).dot(f_vv);
                for k in 0..no {
                    x.scaled_add(-f_oo[[i, k]], &block(k, j));
                    x.scaled_add(-f_oo[[k, j]], &block(i, k));
                }
                assert_eq!(x.dim(), (nv, nv));
                out.slice_mut(s![i, j, .., ..]).assign(&x);
            }
            out
        };
        let product = |y: &Array4<f64>| fock(&(&w * y)) * &w + (1.0 - &w * &w) * &d * y;
        // the direct and the exchange energy of the integrals `j`
        let terms = |j: &Array4<f64>| {
            let rhs = j * &w;
            let dot = |x: &Array4<f64>, y: &Array4<f64>| (x * y).sum();
            let mut y = Array4::<f64>::zeros(j.dim());
            let mut r = rhs.clone();
            let mut p = &r / &d;
            let mut rz = dot(&r, &p);
            let stop = 1e-20 * dot(&rhs, &rhs);
            for _ in 0..200 {
                let ap = product(&p);
                let alpha = rz / dot(&p, &ap);
                y.scaled_add(alpha, &p);
                r.scaled_add(-alpha, &ap);
                if dot(&r, &r) < stop {
                    break;
                }
                let z = &r / &d;
                let next = dot(&r, &z);
                p = &z + &(&p * (next / rz));
                rz = next;
            }
            assert!(dot(&r, &r) < stop, "the control's solve did not converge");
            let t = &y * &w;
            let swapped = t.view().permuted_axes([0, 1, 3, 2]).to_owned();
            (dot(&t, j), dot(&swapped, j))
        };
        let ((direct, exchange), (ring, _)) = (terms(&j_c), terms(&j_l));
        exchange - 2.0 * direct + 2.0 * ring
    }
}

/// The weight whose smoothstep is `w`: a switch that is continuous, with a kink
/// at each end.
fn linear_switch(w: f64) -> f64 {
    let (mut lo, mut hi) = (0.0, 1.0);
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if smoothstep(mid) < w {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    match w {
        w if w <= 0.0 => 0.0,
        w if w >= 1.0 => 1.0,
        _ => 0.5 * (lo + hi),
    }
}

const POINTS: usize = 21;
const STRETCH_EPS: f64 = 1e-3;

/// Two H2, the second at `r`.
fn h2_dimer(r: f64) -> Case {
    case(&format!(
        "4\nH2 dimer\nH 0 0 -0.37\nH 0 0 0.37\nH {r:.10} 0.10 -0.30\nH {r:.10} 0.35 0.40\n"
    ))
}

/// The largest third difference along a path at the step, over that at twice
/// the step. For a step in the `n`-th derivative it tends to `2^-n`, and for a
/// function without one up to the third to 1/8.
fn halving(y: &[f64]) -> f64 {
    third_difference(y, 1) / third_difference(y, 2)
}

fn no_step_along_a_stretch(cfg: &RsMp2RpaConfig) {
    let smooth = MatchedLocal::new(STRETCH_EPS);
    // the same cutoff without a width: the control
    let hard = MatchedLocal {
        eps: STRETCH_EPS,
        switch_ratio: 1.0,
        ..smooth
    };
    let (mut soft_err, mut hard_err) = (Vec::new(), Vec::new());
    let mut fractions = Vec::new();
    for k in 0..POINTS {
        let c = h2_dimer(2.6 + 0.3 * k as f64 / (POINTS - 1) as f64);
        let whole = c.matched(cfg, MatchedLocal::new(0.0)).e_corr;
        let s = c.matched(cfg, smooth);
        soft_err.push(s.e_corr - whole);
        hard_err.push(c.matched(cfg, hard).e_corr - whole);
        fractions.push(s.matched.unwrap().kept_fraction);
    }
    // elements leave during the scan, or it shows nothing
    assert!(fractions[0] > 1.2 * fractions[POINTS - 1], "{fractions:?}");
    let (s, h) = (halving(&soft_err), halving(&hard_err));
    println!(
        "third difference at half the step over the full step: smooth {s:.3}, hard {h:.3}; \
         smooth {:.2e}, hard {:.2e} Ha",
        third_difference(&soft_err, 1),
        third_difference(&hard_err, 1)
    );
    // 1/8 without a step, about 1 with one: the bar is their geometric mean
    let bar = 0.125f64.sqrt();
    assert!(s < bar, "the energy steps: {s}");
    assert!(h > bar, "the control does not step: {h}");
    assert!(third_difference(&hard_err, 1) > 10.0 * third_difference(&soft_err, 1));
}

/// The pair energy is quadratic in the weights at 0 and stationary at 1, so a
/// linear switch, with its kink at each end, leaves a step in the second
/// derivative of the energy (1/4) and a C2 one leaves none (1/8). The step is
/// small beside the curvature of the energy: only a fine scan shows it.
fn the_switch_is_smoother_than_a_linear_one(cfg: &RsMp2RpaConfig) {
    let smooth = MatchedLocal::new(STRETCH_EPS);
    let (mut run, mut linear) = (Vec::new(), Vec::new());
    for k in 0..POINTS {
        let c = h2_dimer(2.7 + 0.02 * k as f64 / (POINTS - 1) as f64);
        let pairs = |r: &RsMp2RpaResult| r.e_mp2_full - r.e_dmp2_lr;
        let whole = pairs(&c.matched(cfg, MatchedLocal::new(0.0)));
        let e = pairs(&c.matched(cfg, smooth));
        if k == 0 {
            // the control differs from the run by its switch alone
            let same = c.pair_energy(cfg, smooth, |w| w) - e;
            assert!(same.abs() < 1e-12, "not the run's energy: {same:.2e}");
        }
        run.push(e - whole);
        linear.push(c.pair_energy(cfg, smooth, linear_switch) - whole);
    }
    let (s, l) = (halving(&run), halving(&linear));
    println!("fine scan: the run's switch {s:.3}, a linear one {l:.3}");
    // the geometric mean of 1/8 and 1/4
    let bar = (1.0f64 / 32.0).sqrt();
    assert!(s < bar, "a step in the second derivative: {s}");
    assert!(l > bar, "the linear control shows none: {l}");
}

#[test]
fn the_switch_is_smoother_than_a_linear_one_erf() {
    the_switch_is_smoother_than_a_linear_one(&erf());
}

#[test]
fn the_switch_is_smoother_than_a_linear_one_terf() {
    the_switch_is_smoother_than_a_linear_one(&terf());
}

#[test]
fn no_step_along_a_stretch_erf() {
    no_step_along_a_stretch(&erf());
}

#[test]
fn no_step_along_a_stretch_terf() {
    no_step_along_a_stretch(&terf());
}

#[test]
fn what_it_cannot_run_is_refused() {
    let c = case(WATER);
    let aux = c.sys.prepare_aux(&c.aux).unwrap();
    let refusal = |cfg: &RsMp2RpaConfig, local: MatchedLocal| {
        rs_mp2_lr_rpa_matched_on(&aux, &c.rhf, cfg, &local)
            .unwrap_err()
            .to_string()
    };
    for eps in [-1e-4, f64::NAN, f64::INFINITY] {
        assert!(refusal(&erf(), MatchedLocal::new(eps)).contains("eps"));
    }
    for switch_ratio in [0.999, 0.5, f64::NAN, f64::INFINITY] {
        let bad = MatchedLocal {
            switch_ratio,
            ..MatchedLocal::new(1e-4)
        };
        assert!(refusal(&erf(), bad).contains("switch_ratio"));
    }
    let on = MatchedLocal::new(1e-4);
    let bad = MatchedLocal {
        lambda_boys: -1.0,
        ..on
    };
    assert!(refusal(&erf(), bad).contains("lambda_boys"));
    // what the route does not read is an error, not silence
    let cases = [
        (
            "mixed-rings",
            RsMp2RpaConfig {
                formulation: RsMp2RpaFormulation::MixedRings,
                ..erf()
            },
        ),
        (
            "rings = all",
            RsMp2RpaConfig {
                rings: RingSelection::All,
                ..erf()
            },
        ),
        (
            "lr_aux_threshold",
            RsMp2RpaConfig {
                lr_aux_threshold: Some(1e-2),
                ..erf()
            },
        ),
        (
            "lr_local_fit",
            RsMp2RpaConfig {
                lr_local_fit: Some(LrLocalFit {
                    inner: 4.0,
                    outer: 7.0,
                    response: None,
                }),
                ..erf()
            },
        ),
    ];
    for (key, cfg) in cases {
        let msg = refusal(&cfg, on);
        assert!(msg.contains(key) && msg.contains("matched"), "{key}: {msg}");
    }
    // a cutoff above every integral names itself
    let msg = refusal(&erf(), MatchedLocal::new(1e3));
    for part in ["matched", "eps = 1000", "keeps no pair"] {
        assert!(msg.contains(part), "no {part:?} in {msg:?}");
    }
}

/// The pair operator is closed shell: a UHF reference is an error, not a
/// spin-averaged number.
#[test]
fn an_open_shell_reference_is_refused() {
    let mol = Molecule::parse_xyz("2\nOH\nO 0 0 0\nH 0 0 0.97\n", 0, 2).unwrap();
    let sys = PreparedSystem::new(mol, &basis::bundled("sto-3g").unwrap()).unwrap();
    let bounds = SchwarzBounds::compute(Operator::coulomb(), sys.basis()).unwrap();
    let uhf = ferric_scf::uhf::solve_uhf(
        &ParallelContext::default(),
        sys.mol(),
        sys.basis(),
        &bounds,
        &RhfConfig::default(),
    )
    .unwrap();
    let aux_bs = basis::bundled("cc-pvdz-rifit").unwrap();
    let aux = sys.prepare_aux(&aux_bs).unwrap();
    let local = MatchedLocal::new(1e-4);
    assert!(rs_mp2_lr_rpa_matched_on(&aux, &uhf, &erf(), &local).is_err());
}
