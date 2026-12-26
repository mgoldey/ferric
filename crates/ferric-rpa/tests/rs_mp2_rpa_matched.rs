//! `rs_mp2_lr_rpa_matched_on`: formulation B with the matched local second
//! order and the exact long-range dRPA.
//!
//! # What is claimed
//!
//! - `eps = 0` is the exact formulation B, term by term, to 1e-10 Ha for erf
//!   and terf. The reference is the canonical scan: other orbitals, closed
//!   denominators and no iterative solve.
//! - A finite cutoff drops elements, and its error shrinks with `eps`. The
//!   error of the matched subtraction is smaller than the one of the complete
//!   subtraction with the same MP2 energy.
//! - Both second-order terms are solved on one set with one set of weights.
//! - Along a bond stretch the truncation error has no step. The third
//!   difference of a function without steps falls by 8 when the step is
//!   halved; a jump keeps it. A switch of vanishing width is the control: the
//!   same code with a hard cutoff fails the bar.
//! - Open shells, formulation T and bad settings are refused.
//!
//! System: water, H2, and two H2 molecules 2.6 to 2.9 Å apart, cc-pVDZ with
//! cc-pvdz-rifit; erf 0.673 Å⁻¹, terf r0 = 0.73 Å.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_core::units::{ANGSTROM_TO_BOHR, BOHR_INV_PER_ANG_INV};
use ferric_integrals::operator::Operator;
use ferric_rpa::rs_mp2_rpa::{
    rs_mp2_lr_rpa_on, Attenuator, RsMp2RpaConfig, RsMp2RpaFormulation, RsMp2RpaResult,
};
use ferric_rpa::rs_mp2_rpa_matched::{rs_mp2_lr_rpa_matched_on, MatchedLocal};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::{PreparedSystem, ScfResult};
use ferric_testkit::paths::use_terf_tables;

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

fn zero_cutoff_is_formulation_b(cfg: &RsMp2RpaConfig) {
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
        assert!(got.e_sr_mp2.is_nan() && got.lr.e_mp2.is_nan() && got.e_corr_naive.is_none());
    }
}

#[test]
fn zero_cutoff_is_formulation_b_erf() {
    zero_cutoff_is_formulation_b(&erf());
}

#[test]
fn zero_cutoff_is_formulation_b_terf() {
    zero_cutoff_is_formulation_b(&terf());
}

fn the_error_shrinks_with_the_cutoff(cfg: &RsMp2RpaConfig) {
    let c = case(WATER);
    let exact = c.exact(cfg);
    let mut last = f64::INFINITY;
    let mut kept = 0.0;
    for eps in [3e-3, 1e-3, 3e-4, 1e-4] {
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
    for eps in [3e-3, 1e-2, 3e-2] {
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

fn no_step_along_a_stretch(cfg: &RsMp2RpaConfig) {
    const POINTS: usize = 21;
    let eps = 1e-3;
    let smooth = MatchedLocal::new(eps);
    // the same cutoff without a width: the control
    let hard = MatchedLocal {
        eps,
        switch_ratio: 1.0 + 1e-9,
    };
    let (mut soft_err, mut hard_err) = (Vec::new(), Vec::new());
    let mut fractions = Vec::new();
    for k in 0..POINTS {
        let r = 2.6 + 0.3 * k as f64 / (POINTS - 1) as f64;
        let c = case(&format!(
            "4\nH2 dimer\nH 0 0 -0.37\nH 0 0 0.37\nH {r:.10} 0.10 -0.30\nH {r:.10} 0.35 0.40\n"
        ));
        let whole = c.matched(cfg, MatchedLocal::new(0.0)).e_corr;
        let s = c.matched(cfg, smooth);
        soft_err.push(s.e_corr - whole);
        hard_err.push(c.matched(cfg, hard).e_corr - whole);
        fractions.push(s.matched.unwrap().kept_fraction);
    }
    // elements leave during the scan, or it shows nothing
    assert!(fractions[0] > 1.2 * fractions[POINTS - 1], "{fractions:?}");
    let ratio = |y: &[f64]| third_difference(y, 1) / third_difference(y, 2);
    let (s, h) = (ratio(&soft_err), ratio(&hard_err));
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
    for switch_ratio in [1.0, 0.5, f64::NAN, f64::INFINITY] {
        let bad = MatchedLocal {
            eps: 1e-4,
            switch_ratio,
        };
        assert!(refusal(&erf(), bad).contains("switch ratio"));
    }
    let t = RsMp2RpaConfig {
        formulation: RsMp2RpaFormulation::CoupledRings,
        ..erf()
    };
    assert!(refusal(&t, MatchedLocal::new(1e-4)).contains("coupled rings"));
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
