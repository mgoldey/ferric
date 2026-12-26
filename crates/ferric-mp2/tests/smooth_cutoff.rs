//! The amplitude threshold as a smooth cutoff (`ferric_mp2::cutoff`): the
//! energy has no steps as the atoms move, the limit ε = 0 is exact, and the
//! second-order energy stays an upper bound.
//!
//! The scans move one water molecule of the S22 dimer in 21 steps of 0.002
//! Angstrom (6-31G, cc-pvdz-ri). The sharp mask at the same ε is the control:
//! it steps, and with the smooth cutoff switched off every scan here fails.
//!
//! Between 0.028 and 0.030 Angstrom a pivoted choice of AOs as hard virtuals
//! changes, so the scan also fails unless the hard virtuals are the atoms' own
//! complement.

use std::sync::OnceLock;

use ferric_core::basis;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::operator::Operator;
use ferric_mp2::cutoff::SWITCH_RATIO_DEFAULT;
use ferric_mp2::drpa_amplitude::{amplitude_drpa, AmplitudeDrpaConfig};
use ferric_mp2::lmp2_amplitude::{
    amplitude_lmp2, assemble_localized, build_vvhv, AmplitudeLmp2Config, AmplitudeLmp2Result,
    CgEnergyTarget,
};
use ferric_mp2::lmp2_direct::{amplitude_lmp2_direct, DirectConfig};
use ferric_mp2::local_opmp3::local_opmp3_on;
use ferric_mp2::opmp3_driver::{Opmp3Config, Opmp3RefKind};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::{PreparedSystem, ScfResult};
use ferric_testkit::near::shared_gate;
use ferric_testkit::scan::{assert_smooth, water_dimer};
use ndarray::{Array2, Zip};

const EPS: f64 = 1e-3;
/// Largest noise of one energy here: the solvers stop at 1e-11 Ha.
const FLOOR: f64 = 1e-9;

struct Point {
    sys: PreparedSystem,
    obs_bs: basis::BasisSet,
    aux_bs: basis::BasisSet,
    scf: ScfResult,
}

fn scan() -> &'static [Point] {
    static SCAN: OnceLock<Vec<Point>> = OnceLock::new();
    SCAN.get_or_init(|| {
        water_dimer(21, 0.002)
            .into_iter()
            .map(|mol| {
                let obs_bs = basis::bundled("6-31g").unwrap();
                let sys = PreparedSystem::new(mol, &obs_bs).unwrap();
                let op = Operator::coulomb();
                let bounds = SchwarzBounds::compute(op, sys.basis()).unwrap();
                let conv = RhfConfig::default()
                    .with_max_iter(400)
                    .with_energy_conv(1e-12)
                    .with_density_conv(1e-10);
                let ctx = ParallelContext::default();
                let scf = solve_rhf(&ctx, sys.mol(), sys.basis(), op, &bounds, &conv).unwrap();
                assert!(scf.converged);
                Point {
                    sys,
                    obs_bs,
                    aux_bs: basis::bundled("cc-pvdz-ri").unwrap(),
                    scf,
                }
            })
            .collect()
    })
}

/// Production maps, converged far below the steps looked for.
fn mp2_config(eps: f64, switch_ratio: f64) -> AmplitudeLmp2Config {
    AmplitudeLmp2Config {
        switch_ratio,
        cg_energy_target: CgEnergyTarget::Ha(1e-11),
        ..AmplitudeLmp2Config::production(eps, 0, None)
    }
}

impl Point {
    fn mp2(&self, cfg: &AmplitudeLmp2Config) -> AmplitudeLmp2Result {
        let aux = self.sys.prepare_aux(&self.aux_bs).unwrap();
        let (mol, obs) = (self.sys.mol(), self.sys.basis());
        let op = Operator::coulomb();
        amplitude_lmp2(mol, obs, &self.obs_bs, aux.basis(), op, &self.scf, cfg).unwrap()
    }

    fn drpa(&self, eps: f64, switch_ratio: f64) -> f64 {
        let aux = self.sys.prepare_aux(&self.aux_bs).unwrap();
        let (mol, obs) = (self.sys.mol(), self.sys.basis());
        let op = Operator::coulomb();
        let cfg = AmplitudeDrpaConfig {
            eps,
            switch_ratio,
            eps_rtol_factor: None,
            ..AmplitudeDrpaConfig::accelerated()
        };
        let r = amplitude_drpa(mol, obs, &self.obs_bs, aux.basis(), op, &self.scf, &cfg).unwrap();
        assert!(r.converged);
        r.e_corr
    }
}

/// `energy(point, switch_ratio)` along the scan does not step.
fn no_step(what: &str, energy: impl Fn(&Point, f64) -> f64) {
    let along = |ratio: f64| -> Vec<f64> { scan().iter().map(|p| energy(p, ratio)).collect() };
    let (smooth, sharp) = (along(SWITCH_RATIO_DEFAULT), along(1.0));
    assert_smooth(what, &smooth, &sharp, FLOOR);
}

#[test]
fn local_mp2_does_not_step() {
    no_step("local MP2", |p, ratio| {
        p.mp2(&mp2_config(EPS, ratio)).e_corr
    });
}

/// Plain Boys orbitals and the mask on the integrals alone, the maps of the
/// per-operator runs of rs-mp2-rpa.
#[test]
fn local_mp2_without_the_fock_screen_does_not_step() {
    no_step("local MP2, plain mask", |p, ratio| {
        let cfg = AmplitudeLmp2Config {
            fock_screen: None,
            lambda_boys: 0.0,
            ..mp2_config(EPS, ratio)
        };
        p.mp2(&cfg).e_corr
    });
}

/// The integral-direct assembly with maps that drop nothing (its radii are
/// sharp cutoffs of their own).
#[test]
fn integral_direct_local_mp2_does_not_step() {
    let maps = DirectConfig {
        aux_radius_bohr: 1e3,
        virt_radius_bohr: None,
        ao_tail: 1e-14,
        schwarz_skip: 0.0,
        ..DirectConfig::production()
    };
    no_step("integral-direct local MP2", |p, ratio| {
        let aux = p.sys.prepare_aux(&p.aux_bs).unwrap();
        let (mol, obs) = (p.sys.mol(), p.sys.basis());
        let (op, cfg) = (Operator::coulomb(), mp2_config(EPS, ratio));
        let run = amplitude_lmp2_direct(mol, obs, &p.obs_bs, aux.basis(), op, &p.scf, &cfg, &maps);
        run.unwrap().0.e_corr
    });
}

/// The ring products read `B` and `B + BT`; without the weights on them this
/// scan steps although the amplitudes are smooth.
#[test]
fn local_drpa_does_not_step() {
    no_step("local dRPA", |p, ratio| p.drpa(EPS, ratio));
}

#[test]
fn local_opmp3_does_not_step() {
    no_step("local OP-MP3", |p, ratio| {
        let aux = p.sys.prepare_aux(&p.aux_bs).unwrap();
        let config = Opmp3Config::new(Opmp3RefKind::parse_config_str("hf").unwrap());
        let local = mp2_config(EPS, ratio);
        let r = local_opmp3_on(&aux, &p.scf, &config, &local).unwrap();
        assert!(r.e3_identity_gap() < 1e-9, "{:.1e}", r.e3_identity_gap());
        r.opmp3.models.op_mp3
    });
}

/// ε → 0: the error falls with ε and is gone at ε = 0, whatever the ratio.
/// At every ε the smooth energy is an upper bound of the full one, and here it
/// lies above the sharp mask's.
#[test]
fn the_error_vanishes_with_eps_from_above() {
    let p = &scan()[0];
    let exact = p.mp2(&mp2_config(0.0, 1.0));
    let zero = p.mp2(&mp2_config(0.0, SWITCH_RATIO_DEFAULT));
    assert_eq!(zero.e_corr.to_bits(), exact.e_corr.to_bits());
    let e_drpa = p.drpa(0.0, SWITCH_RATIO_DEFAULT);
    assert_eq!(e_drpa.to_bits(), p.drpa(0.0, 1.0).to_bits());

    let mut last = [f64::INFINITY; 2];
    for eps in [3e-3, 1e-3, 1e-4, 1e-5, 1e-6, 1e-8] {
        let [smooth, sharp] = [SWITCH_RATIO_DEFAULT, 1.0].map(|r| {
            let run = p.mp2(&mp2_config(eps, r));
            (run.e_corr - exact.e_corr, run.keep_fraction)
        });
        let drpa = (p.drpa(eps, SWITCH_RATIO_DEFAULT) - e_drpa).abs();
        println!(
            "eps {eps:.0e}: smooth {:+.3e}, sharp {:+.3e}, dRPA {drpa:.3e} Ha; kept {:.4}, {:.4}",
            smooth.0, sharp.0, smooth.1, sharp.1
        );
        assert!(sharp.0 > -1e-10, "{sharp:?}");
        assert!(smooth.0 > sharp.0 - 1e-10, "{smooth:?} {sharp:?}");
        assert!(smooth.0 < last[0] && drpa < last[1], "eps {eps}");
        last = [smooth.0, drpa];
    }
    assert!(last[0].abs() < 1e-9 && last[1] < 1e-9, "{last:?}");
}

/// The equation of the book, written out over all elements: `R = B + F(T) +
/// D(1/w² - 1)T + (w∘B)T + T[w∘(B + P((w∘B)T))]` on the elements with `w > 0`.
/// It shares the assembled integrals and Fock blocks with the ragged solve and
/// nothing after them.
#[test]
fn local_drpa_solves_the_weighted_equation() {
    let p = &scan()[0];
    let aux = p.sys.prepare_aux(&p.aux_bs).unwrap();
    let (mol, obs) = (p.sys.mol(), p.sys.basis());
    let vvhv = build_vvhv(mol, obs, &p.obs_bs, &p.scf).unwrap();
    let cfg = AmplitudeLmp2Config::plain_boys(1e-3, 0, None);
    let op = Operator::coulomb();
    let lp = assemble_localized(mol, obs, aux.basis(), op, &p.scf, &cfg, &vvhv).unwrap();
    let (no, nv) = (lp.no, lp.nv);
    let n = no * nv;
    let b = &lp.j_dense * 2.0;
    let gate = shared_gate(&b, &lp.f_vv.diag().to_vec(), &vvhv.hard_atom);
    let swap = |r: usize, c: usize| (r / nv * nv + c % nv, c / nv * nv + r % nv);
    for eps in [1e-2, 1e-3] {
        let w = Array2::from_shape_fn((n, n), |(r, c)| {
            let g = (0.5 * (gate[(r, c)].powi(2) + gate[swap(r, c)].powi(2))).sqrt();
            let u = ((g / eps).ln() / 3f64.ln()).clamp(0.0, 1.0);
            u.powi(3) * (10.0 - 15.0 * u + 6.0 * u * u)
        });
        let on = w.mapv(|w| f64::from(u8::from(w > 1e-12)));
        let d = Array2::from_shape_fn((n, n), |(r, c)| {
            lp.f_vv[(r % nv, r % nv)] + lp.f_vv[(c % nv, c % nv)]
                - lp.f_oo[(r / nv, r / nv)]
                - lp.f_oo[(c / nv, c / nv)]
        });
        // one side of the Fock part: F_ab d_ij - f_ij d_ab
        let f1 = Array2::from_shape_fn((n, n), |(r, c)| {
            let same = |x: usize, y: usize| f64::from(u8::from(x == y));
            lp.f_vv[(r % nv, c % nv)] * same(r / nv, c / nv)
                - lp.f_oo[(r / nv, c / nv)] * same(r % nv, c % nv)
        });
        let wb = &w * &b;
        let mut t = Array2::<f64>::zeros((n, n));
        for it in 0.. {
            assert!(it < 400, "the plain iteration does not converge");
            let u = &b + &wb.dot(&t);
            let mut r = f1.dot(&t) + t.dot(&f1) + &u + t.dot(&(&w * &u));
            Zip::from(&mut r)
                .and(&t)
                .and(&d)
                .and(&w)
                .for_each(|r, t, d, w| {
                    *r = if *w > 1e-12 {
                        (*r + d * (1.0 / (w * w) - 1.0) * t) * w * w / d
                    } else {
                        0.0
                    };
                });
            t -= &r;
            if r.iter().map(|x| x * x).sum::<f64>() < 1e-24 {
                break;
            }
        }
        let naive = 0.5 * (&on * &b * &t).sum();
        let ragged = p.drpa(eps, SWITCH_RATIO_DEFAULT);
        assert!((ragged - p.drpa(eps, 1.0)).abs() > 1e-6, "vacuous at {eps}");
        assert!((ragged - naive).abs() < 1e-9, "{eps}: {ragged} {naive}");
    }
}

/// The certificate of a smooth run brackets the error against the full
/// second-order energy, with the energy of the level shift in it.
#[test]
fn the_mask_certificate_brackets_a_smooth_run() {
    let p = &scan()[0];
    let exact = p.mp2(&mp2_config(0.0, 1.0)).e_corr;
    for (eps, ratio) in [(1e-3, 3.0), (1e-4, 3.0), (1e-3, 10.0), (1e-3, 1.0)] {
        let cfg = AmplitudeLmp2Config {
            mask_certificate: true,
            ..mp2_config(eps, ratio)
        };
        let r = p.mp2(&cfg);
        let c = r.mask_certificate.as_ref().expect("certificate");
        let err = r.e_corr - exact;
        println!(
            "eps {eps:.0e} ratio {ratio}: {:.4e} <= {err:.4e} <= {:.4e}, shift {:.4e}",
            c.lower_bound, c.upper_bound, c.shift_energy
        );
        assert!(c.lower_bound <= err && err <= c.upper_bound, "{c:?}");
        assert_eq!(c.shift_energy > 0.0, ratio > 1.0);
        assert!(c.lower_bound >= c.shift_energy);
    }
}
