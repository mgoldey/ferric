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
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::operator::Operator;
use ferric_mo::boys::LAMBDA_BOYS_DEFAULT;
use ferric_mp2::cutoff::SWITCH_RATIO_DEFAULT;
use ferric_mp2::drpa_amplitude::{
    amplitude_drpa, amplitude_drpa_scan_timed_on, AmplitudeDrpaConfig,
};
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
use ferric_testkit::scan::{
    assert_smooth, ethane_stretch, fourth_difference, polynomial_residual, torsion, water_dimer,
};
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
            .map(|mol| Point::new(mol, "6-31g"))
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

/// Integral-direct maps that drop nothing.
fn open_maps() -> DirectConfig {
    DirectConfig {
        aux_radius_bohr: 1e3,
        virt_radius_bohr: None,
        ao_tail: 0.0,
        schwarz_skip: 0.0,
        ..DirectConfig::production()
    }
}

/// One map of the integral-direct path alone along the water scan, smooth and,
/// as the control, sharp.
fn map_does_not_step(what: &str, maps: &DirectConfig) {
    let cfg = mp2_config(1e-5, SWITCH_RATIO_DEFAULT);
    let along = |smooth_maps: bool| -> Vec<f64> {
        let maps = DirectConfig {
            smooth_maps,
            ..maps.clone()
        };
        let e = |p: &Point| p.direct_with(&cfg, &maps);
        scan().iter().map(e).collect()
    };
    assert_smooth(what, &along(true), &along(false), FLOOR);
}

impl Point {
    fn new(mol: Molecule, basis: &str) -> Self {
        let obs_bs = basis::bundled(basis).unwrap();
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
        Self {
            sys,
            obs_bs,
            aux_bs: basis::bundled("cc-pvdz-ri").unwrap(),
            scf,
        }
    }

    fn mp2(&self, cfg: &AmplitudeLmp2Config) -> AmplitudeLmp2Result {
        let aux = self.sys.prepare_aux(&self.aux_bs).unwrap();
        let (mol, obs) = (self.sys.mol(), self.sys.basis());
        let op = Operator::coulomb();
        amplitude_lmp2(mol, obs, &self.obs_bs, aux.basis(), op, &self.scf, cfg).unwrap()
    }

    /// Integral-direct, with maps that drop nothing.
    fn direct(&self, cfg: &AmplitudeLmp2Config) -> f64 {
        self.direct_with(cfg, &open_maps())
    }

    fn direct_with(&self, cfg: &AmplitudeLmp2Config, maps: &DirectConfig) -> f64 {
        let aux = self.sys.prepare_aux(&self.aux_bs).unwrap();
        let (mol, obs) = (self.sys.mol(), self.sys.basis());
        let op = Operator::coulomb();
        let run = amplitude_lmp2_direct(
            mol,
            obs,
            &self.obs_bs,
            aux.basis(),
            op,
            &self.scf,
            cfg,
            maps,
        );
        run.unwrap().0.e_corr
    }

    fn drpa(&self, eps: f64, switch_ratio: f64) -> f64 {
        self.drpa_with(eps, switch_ratio, Some(1.0), LAMBDA_BOYS_DEFAULT)
    }

    fn drpa_with(
        &self,
        eps: f64,
        switch_ratio: f64,
        fock_screen: Option<f64>,
        lambda_boys: f64,
    ) -> f64 {
        let aux = self.sys.prepare_aux(&self.aux_bs).unwrap();
        let (mol, obs) = (self.sys.mol(), self.sys.basis());
        let op = Operator::coulomb();
        let cfg = AmplitudeDrpaConfig {
            eps,
            switch_ratio,
            fock_screen,
            lambda_boys,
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

/// Plain Boys orbitals and the mask on the integrals alone.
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
    no_step("integral-direct local MP2", |p, ratio| {
        p.direct(&mp2_config(EPS, ratio))
    });
}

/// The ring products read `B` and `B + BT`; without the weights on them this
/// scan steps although the amplitudes are smooth.
#[test]
fn local_drpa_does_not_step() {
    no_step("local dRPA", |p, ratio| p.drpa(EPS, ratio));
}

/// Farther out on the path, near 1e-4, an element with a large amplitude has
/// an integral that passes through zero. A gate on the integrals alone lets it
/// through its window within a few steps. The Fock screen keeps it whole. Plain
/// Boys orbitals and the ratio 3 show the screen's part alone; the defaults do
/// not step there either.
#[test]
fn local_drpa_needs_the_fock_screen_to_be_smooth() {
    let points: Vec<Point> = water_dimer(84, 0.002)
        .into_iter()
        .skip(63)
        .map(|mol| Point::new(mol, "6-31g"))
        .collect();
    // the window [1e-4, ratio · 1e-4]
    let along = |ratio: f64, screen: Option<f64>, lambda: f64| -> Vec<f64> {
        let e = |p: &Point| p.drpa_with(1e-4 * ratio, ratio, screen, lambda);
        points.iter().map(e).collect()
    };
    let (with, without) = (along(3.0, Some(1.0), 0.0), along(3.0, None, 0.0));
    assert_smooth(
        "local dRPA, eps 3e-4, control without screen",
        &with,
        &without,
        // the run with the screen has a residual of 1.1e-11 Ha: the noise is below it
        1e-11,
    );
    let default = along(SWITCH_RATIO_DEFAULT, Some(1.0), LAMBDA_BOYS_DEFAULT);
    let rest = polynomial_residual(&default, 4);
    println!("local dRPA at the defaults, eps 2e-4: {rest:.2e} Ha");
    assert!(rest < 1e-9, "{rest:.2e}");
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
/// At every ε the smooth energy is an upper bound of the full one. The cutoff
/// fades below ε, so its error is not above that of the sharp mask at ε.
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
        assert!(smooth.0 > -1e-10, "{smooth:?}");
        assert!(smooth.0 < sharp.0 + 1e-10, "{smooth:?} {sharp:?}");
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
    let cfg = AmplitudeLmp2Config::family((1e-3, Some(1.0), LAMBDA_BOYS_DEFAULT), 0, None);
    let op = Operator::coulomb();
    let lp = assemble_localized(mol, obs, aux.basis(), op, &p.scf, &cfg, &vvhv).unwrap();
    let (no, nv) = (lp.no, lp.nv);
    let n = no * nv;
    let b = &lp.j_dense * 2.0;
    // the integrals after one step through the virtual Fock couplings
    let e_ov = |r: usize| lp.f_vv[(r % nv, r % nv)] - lp.f_oo[(r / nv, r / nv)];
    let t0 = Array2::from_shape_fn((n, n), |(r, c)| -b[(r, c)] / (e_ov(r) + e_ov(c)));
    let dressed = Array2::from_shape_fn((n, n), |(r, c)| {
        let (i, a, j, d) = (r / nv, r % nv, c / nv, c % nv);
        let one = |v: usize| {
            let left = if v == a {
                0.0
            } else {
                lp.f_vv[(a, v)] * t0[(i * nv + v, c)]
            };
            let right = if v == d {
                0.0
            } else {
                t0[(r, j * nv + v)] * lp.f_vv[(v, d)]
            };
            left + right
        };
        b[(r, c)] + (0..nv).map(one).sum::<f64>()
    });
    // the amplitudes the occupied Fock couplings drive, times D
    let coupled = Array2::from_shape_fn((n, n), |(r, c)| {
        let (i, a, j, d) = (r / nv, r % nv, c / nv, c % nv);
        let left = |k: usize| lp.f_oo[(i, k)] * b[(k * nv + a, c)];
        let right = |k: usize| b[(r, k * nv + d)] * lp.f_oo[(k, j)];
        let of = |skip: usize| (0..no).filter(move |&k| k != skip);
        (of(i).map(left).sum::<f64>() + of(j).map(right).sum::<f64>()) / (e_ov(r) + e_ov(c))
    });
    let share = |g: &Array2<f64>| shared_gate(g, &lp.f_vv.diag().to_vec(), &vvhv.hard_atom);
    let gates = [&b, &dressed, &coupled].map(share);
    let swap = |r: usize, c: usize| (r / nv * nv + c % nv, c / nv * nv + r % nv);
    for eps in [1e-2, 1e-3] {
        let w = Array2::from_shape_fn((n, n), |(r, c)| {
            let one = |gate: &Array2<f64>| {
                // 0 at eps / 2, 1 at eps / 2^(1/8)
                let g = (0.5 * (gate[(r, c)].powi(8) + gate[swap(r, c)].powi(8))).powf(0.125);
                let u = ((2.0 * g / eps).log2() / 0.875).clamp(0.0, 1.0);
                u.powi(3) * (10.0 - 15.0 * u + 6.0 * u * u)
            };
            1.0 - gates.iter().map(|g| 1.0 - one(g)).product::<f64>()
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

/// Error, kept elements and memory of the cutoffs, measured (`--ignored
/// --nocapture`): the sharp mask, and the smooth cutoff with and without the
/// Fock screen, on plain and λ-Boys orbitals. `FERRIC_CUTOFF_CASES` lists `molecule:basis:frozen`, a name in
/// testdata/molecules or a path.
#[test]
#[ignore = "measurement: error and memory of the cutoffs, of the cases in FERRIC_CUTOFF_CASES; checks nothing"]
fn error_and_memory_of_the_cutoffs() {
    use ferric_mp2::drpa_amplitude::{riccati_least_bytes, riccati_solve_bytes};
    use ferric_mp2::lmp2_amplitude::{assemble_basis, assemble_ragged_direct_aux};
    use ferric_mp2::ragged::{kept_fraction, solve_bytes_at, solve_least_bytes};
    use ferric_tensors::store::Tier;
    let set = std::env::var("FERRIC_CUTOFF_CASES").unwrap_or("alkane_4:cc-pvdz:4".into());
    for case in set.split(',') {
        let f: Vec<&str> = case.split(':').collect();
        let fc: usize = f[2].parse().unwrap();
        let path = match f[0].contains('/') {
            true => std::path::PathBuf::from(f[0]),
            false => ferric_testkit::paths::testdata(&format!("molecules/{}.xyz", f[0])),
        };
        let mol = Molecule::load_xyz(path.to_str().unwrap()).unwrap();
        let p = Point::new(mol, f[1]);
        let aux = p.sys.prepare_aux(&p.aux_bs).unwrap();
        let (mol, obs, op) = (p.sys.mol(), p.sys.basis(), Operator::coulomb());
        let vvhv = build_vvhv(mol, obs, &p.obs_bs, &p.scf).unwrap();
        let drpa = |eps: f64, ratio: f64, screen: Option<f64>, lambda_boys: f64| {
            let cfg = AmplitudeDrpaConfig {
                eps,
                switch_ratio: ratio,
                fock_screen: screen,
                lambda_boys,
                frozen_core: fc,
                ..AmplitudeDrpaConfig::accelerated()
            };
            amplitude_drpa(mol, obs, &p.obs_bs, aux.basis(), op, &p.scf, &cfg).unwrap()
        };
        let mp2 = |eps: f64, ratio: f64| {
            let cfg = AmplitudeLmp2Config {
                frozen_core: fc,
                ..mp2_config(eps, ratio)
            };
            p.mp2(&cfg)
        };
        let exact = std::env::var("FERRIC_CUTOFF_EXACT").is_ok();
        let e0 = exact.then(|| (mp2(0.0, 1.0).e_corr, drpa(0.0, 1.0, None, 0.0).e_corr));
        let runs = [0.0, LAMBDA_BOYS_DEFAULT].into_iter();
        for (lambda, eps) in runs.flat_map(|l| [1e-3, 1e-4, 1e-5].map(|e| (l, e))) {
            let cfg = AmplitudeLmp2Config::family((1e-4, None, lambda), fc, None);
            let lb = assemble_basis(mol, obs, aux.basis(), op, &p.scf, &cfg, &vvhv).unwrap();
            for (what, ratio, screen) in [
                ("sharp plain", 1.0, None),
                ("sharp fock", 1.0, Some(1.0)),
                ("smooth plain", SWITCH_RATIO_DEFAULT, None),
                ("smooth fock", SWITCH_RATIO_DEFAULT, Some(1.0)),
            ] {
                let cut = ferric_mp2::cutoff::Cutoff { eps, ratio };
                for scale in [1.0, 2.0] {
                    let (rg, ..) = assemble_ragged_direct_aux(
                        mol,
                        aux.basis(),
                        op,
                        &lb,
                        cut,
                        scale,
                        None,
                        None,
                        None,
                        screen,
                    )
                    .unwrap();
                    let elems: usize = rg.pairs.iter().map(|b| b.j_blk.len()).sum();
                    println!(
                        "CUT {} lambda {lambda} eps {eps:.0e} {what} scale {scale}: kept {:.4} block elements \
                         {elems} blocks {} PCG memory {} PCG least {} Riccati {} least {}",
                        f[0],
                        kept_fraction(&rg, lb.no, lb.nv),
                        rg.heap_bytes(),
                        solve_bytes_at(&rg, 400, Tier::Memory),
                        solve_least_bytes(&rg, 400),
                        riccati_solve_bytes(&rg, Some(8)),
                        riccati_least_bytes(&rg, Some(8)),
                    );
                }
                if let Some((m0, d0)) = e0 {
                    let d = drpa(eps, ratio, screen, lambda);
                    println!(
                        "ERR {} lambda {lambda} eps {eps:.0e} {what}: dRPA {:.4e}",
                        f[0],
                        d.e_corr - d0
                    );
                    if screen.is_some() && lambda > 0.0 {
                        println!(
                            "ERR {} eps {eps:.0e} {what}: MP2 {:.4e}",
                            f[0],
                            mp2(eps, ratio).e_corr - m0
                        );
                    }
                }
            }
        }
    }
}

/// Error, kept elements, iterations and solve time against ε for the sharp mask
/// and the default window, on the production maps, measured (`--ignored
/// --nocapture`). `FERRIC_WINDOW_CASES` lists
/// `file.xyz:basis:frozen[:MP2 points:dRPA points]`. The time is the least of
/// three runs: the PCG for MP2, the masked assembly and the solve for dRPA.
#[test]
#[ignore = "measurement: error against kept elements, of the cases in FERRIC_WINDOW_CASES; checks nothing"]
fn error_against_kept_elements_of_the_window() {
    let set = std::env::var("FERRIC_WINDOW_CASES").expect("FERRIC_WINDOW_CASES");
    for case in set.split(',') {
        let f: Vec<&str> = case.split(':').collect();
        let p = Point::new(Molecule::load_xyz(f[0]).unwrap(), f[1]);
        let frozen_core: usize = f[2].parse().unwrap();
        let aux = p.sys.prepare_aux(&p.aux_bs).unwrap();
        // half decades from 1e-3 down; the dRPA solve of a cluster outgrows a small machine
        let points = |k: usize| -> Vec<f64> {
            let n = f.get(k).map_or(7, |n| n.parse().unwrap());
            let eps = |m: i32| 10f64.powf(-3.0 - 0.5 * f64::from(m));
            (0..n).map(eps).collect()
        };
        let (mut m0, mut d0) = (f64::NAN, f64::NAN);
        for ratio in [1.0, SWITCH_RATIO_DEFAULT] {
            for eps in points(3) {
                let mut cfg = AmplitudeLmp2Config {
                    frozen_core,
                    compute_reference: m0.is_nan(),
                    switch_ratio: ratio,
                    ..AmplitudeLmp2Config::production(eps, frozen_core, None)
                };
                let mut time = f64::INFINITY;
                for _ in 0..3 {
                    let r = p.mp2(&cfg);
                    if m0.is_nan() {
                        m0 = r.e_corr_canonical_ri;
                        cfg.compute_reference = false;
                    }
                    time = time.min(r.timings.t_solve_s);
                    println!(
                        "WIN {} mp2 {ratio} {eps:.4e} {:.6e} {:.6} {} {} {time:.4}",
                        f[0],
                        r.e_corr - m0,
                        r.keep_fraction,
                        r.ragged_flops_per_matvec,
                        r.cg_iterations
                    );
                }
            }
            let drpa_eps = points(4);
            let mut cfg = AmplitudeDrpaConfig {
                eps: drpa_eps[0],
                switch_ratio: ratio,
                frozen_core,
                compute_reference: d0.is_nan(),
                ..AmplitudeDrpaConfig::accelerated()
            };
            if d0.is_nan() {
                let r = amplitude_drpa_scan_timed_on(&aux, &p.scf, &cfg, &drpa_eps[..1]);
                d0 = r.unwrap().0[0].e_corr_plasmon_canonical;
                cfg.compute_reference = false;
            }
            let mut time = vec![f64::INFINITY; drpa_eps.len()];
            for _ in 0..3 {
                let r = amplitude_drpa_scan_timed_on(&aux, &p.scf, &cfg, &drpa_eps).unwrap();
                for (k, (r, t)) in r.0.iter().zip(&r.2).enumerate() {
                    time[k] = time[k].min(*t);
                    println!(
                        "WIN {} drpa {ratio} {:.4e} {:.6e} {:.6} 0 {} {:.4}",
                        f[0],
                        drpa_eps[k],
                        r.e_corr - d0,
                        r.keep_fraction,
                        r.iterations,
                        time[k]
                    );
                }
            }
        }
    }
}

/// The energies along paths with and without λ-Boys orbitals, measured
/// (`--ignored --nocapture`) and printed one line per curve. `FERRIC_PATHS`
/// lists `path:basis:from:points:step:eps`, a path being `ethane` (C-C length,
/// Angstrom), or `butane` or `butadiene` (turn of the central bond away from
/// the planar chain, degrees).
#[test]
#[ignore = "measurement: energies along the paths in FERRIC_PATHS; checks nothing"]
fn energies_along_paths() {
    let set = std::env::var("FERRIC_PATHS").expect("FERRIC_PATHS");
    for case in set.split(',') {
        let f: Vec<&str> = case.split(':').collect();
        let [from, step, eps] = [2, 4, 5].map(|k| f[k].parse::<f64>().unwrap());
        let n: usize = f[3].parse().unwrap();
        let mols = match f[0] {
            "ethane" => ethane_stretch(from, n, step),
            chain => torsion(chain, from, n, step),
        };
        let points: Vec<Point> = mols.into_iter().map(|m| Point::new(m, f[1])).collect();
        for (eps, ratio) in [(0.0, 1.0), (eps, 1.0), (eps, SWITCH_RATIO_DEFAULT)] {
            // at ε = 0 the orbitals have no effect
            for lambda in [0.0, 10.0].into_iter().take(1 + usize::from(eps > 0.0)) {
                let mp2 = |p: &Point| {
                    let cfg = AmplitudeLmp2Config {
                        lambda_boys: lambda,
                        ..mp2_config(eps, ratio)
                    };
                    p.mp2(&cfg).e_corr
                };
                let drpa = |p: &Point| p.drpa_with(eps, ratio, Some(1.0), lambda);
                for (what, e) in [("mp2", &mp2 as &dyn Fn(&Point) -> f64), ("drpa", &drpa)] {
                    let e: Vec<String> = points.iter().map(|p| format!("{:.13}", e(p))).collect();
                    println!(
                        "PATH {case} {what} {eps:e} {ratio} {lambda} {}",
                        e.join(" ")
                    );
                }
            }
        }
    }
}

/// Along the C-C stretch of ethane (cc-pVDZ, ε = 2e-4) the couplings between
/// plain Boys orbitals drive amplitudes whose integrals are small, and with the
/// integral as the only gate the dRPA energy rises and falls back within
/// 0.01 Angstrom. With the gates on the Fock couplings nothing steps, for plain
/// Boys orbitals as for the default ones.
#[test]
fn local_drpa_is_smooth_along_the_ethane_stretch() {
    let points: Vec<Point> = ethane_stretch(1.520, 13, 0.001)
        .into_iter()
        .map(|mol| Point::new(mol, "cc-pvdz"))
        .collect();
    let largest = |fock_screen: Option<f64>, lambda: f64| {
        let e = |p: &Point| p.drpa_with(2e-4, SWITCH_RATIO_DEFAULT, fock_screen, lambda);
        fourth_difference(&points.iter().map(e).collect::<Vec<f64>>())
    };
    let smooth = largest(Some(1.0), LAMBDA_BOYS_DEFAULT);
    let [boys, no_gates] = [Some(1.0), None].map(|screen| largest(screen, 0.0));
    println!(
        "largest fourth difference: default {smooth:.2e}, plain Boys {boys:.2e}, \
         and without the Fock gates {no_gates:.2e} Ha"
    );
    assert!(smooth < 1e-9 && boys < 1e-9);
    assert!(1000.0 * smooth.max(boys) < no_gates);
}

/// Amplitudes that only the occupied Fock couplings drive: their integral and
/// their dressed integral pass 0 together near 1.49 Angstrom of the ethane C-C
/// bond. With a gate on the occupied couplings the energy has no feature there,
/// in core and integral-direct. Without it the fourth difference is 5e-8 Ha.
#[test]
fn amplitudes_of_the_occupied_couplings_do_not_leave_with_a_step() {
    let points: Vec<Point> = ethane_stretch(1.480, 13, 0.001)
        .into_iter()
        .map(|mol| Point::new(mol, "cc-pvdz"))
        .collect();
    let cfg = mp2_config(2e-5, SWITCH_RATIO_DEFAULT);
    let in_core: Vec<f64> = points.iter().map(|p| p.mp2(&cfg).e_corr).collect();
    let direct: Vec<f64> = points.iter().map(|p| p.direct(&cfg)).collect();
    let (d4, d4_direct) = (fourth_difference(&in_core), fourth_difference(&direct));
    println!("largest fourth difference: in core {d4:.2e}, direct {d4_direct:.2e} Ha");
    assert!(d4 < 5e-9 && d4_direct < 5e-9);
    for (a, b) in in_core.iter().zip(&direct) {
        assert!((a - b).abs() < 1e-9, "{a} in core, {b} direct");
    }
}

/// The truncation error of local MP2 on both sides of that geometry and at it,
/// where the integral and the dressed integral of 24 equivalent amplitudes pass
/// 0 at 1.481 and 1.497 Angstrom. With the gate on the occupied couplings the
/// error is flat, 125 to 132 nHa. Without it the amplitudes leave and come back,
/// and the errors run from 140 to 548 nHa.
#[test]
fn the_error_is_flat_where_occupied_couplings_drive_the_amplitudes() {
    let error = |mol: Molecule| {
        let p = Point::new(mol, "cc-pvdz");
        let e = |eps: f64| p.mp2(&mp2_config(eps, SWITCH_RATIO_DEFAULT)).e_corr;
        e(2e-5) - e(0.0)
    };
    let errors: Vec<f64> = ethane_stretch(1.481, 3, 0.008)
        .into_iter()
        .map(error)
        .collect();
    println!("errors {errors:?} Ha");
    assert!(
        errors.iter().all(|e| (1.2e-7..1.37e-7).contains(e)),
        "{errors:?}"
    );
}

/// Tails of the orbitals, at a cutoff that this small basis reaches.
#[test]
fn the_orbital_tails_do_not_step() {
    let maps = DirectConfig {
        ao_tail: 1e-3,
        ..open_maps()
    };
    map_does_not_step("ao_tail", &maps);
}

/// The skip of shell triples, at a cutoff that drops enough of them.
#[test]
fn the_shell_triple_skip_does_not_step() {
    let maps = DirectConfig {
        schwarz_skip: 1e-3,
        ..open_maps()
    };
    map_does_not_step("schwarz_skip", &maps);
}

/// The virtual radius, at one inside this small system: at the default the
/// dimer has no virtual so far out. Without an amplitude threshold too.
#[test]
fn the_virtual_radius_does_not_step() {
    let maps = DirectConfig {
        virt_radius_bohr: Some(6.0),
        ..open_maps()
    };
    map_does_not_step("virt_radius", &maps);
    let along = |smooth_maps: bool| -> Vec<f64> {
        let maps = DirectConfig {
            smooth_maps,
            ..maps.clone()
        };
        let cfg = mp2_config(0.0, SWITCH_RATIO_DEFAULT);
        let e = |p: &Point| p.direct_with(&cfg, &maps);
        scan().iter().map(e).collect()
    };
    let (smooth, sharp) = (along(true), along(false));
    assert_smooth("virt_radius at eps = 0", &smooth, &sharp, FLOOR);
    // the switch starts at the radius: what the sharp radius keeps is whole,
    // so the variational energy is lower, and nearer to the one without a radius
    let cfg = mp2_config(0.0, SWITCH_RATIO_DEFAULT);
    let whole = |p: &Point| p.direct_with(&cfg, &open_maps());
    for ((p, &soft), &hard) in scan().iter().zip(&smooth).zip(&sharp) {
        let exact = whole(p);
        assert!(
            exact - 1e-9 <= soft && soft < hard - 1e-9,
            "exact {exact}, smooth {soft}, sharp {hard}"
        );
    }
}
