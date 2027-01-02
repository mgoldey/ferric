//! Real-time dynamics: exact identities, linear response, and a PySCF/numpy
//! propagation (`scripts/validation/gen_rt_refs.py`).
//!
//! Print the measured numbers with
//! `cargo test -p ferric-rt --test rt -- --nocapture`.

use ferric_core::basis;
use ferric_core::external_potential::ExternalPotential;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_dft::grid::AtomicGridConfig;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::dense_eri::dense_ao_eri;
use ferric_integrals::operator::Operator;
use ferric_rt::{
    run_rt, run_rt_with_cubes, DensityCubes, ExternalField, Hamiltonian, MeanField, Propagator,
    Pulse, RtConfig, RtResult, RtSystem,
};
use ferric_scf::result::ScfResult;
use ferric_scf::rhf::{build_multi_jk, solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_tddft::{run_tddft, TddftConfig, TddftMethod};
use ndarray::Array2;
use num_complex::Complex64;

const H2: &str = "2\nh2\nH 0 0 0\nH 0 0 0.74\n";
const WATER: &str = "3\nwater\nO 0 0 0.117790\nH 0 0.755453 -0.471161\nH 0 -0.755453 -0.471161\n";

/// A molecule, its basis and a tightly converged closed-shell SCF.
struct System {
    ctx: ParallelContext,
    mol: Molecule,
    prep: PreparedBasis,
    bounds: SchwarzBounds,
    config: RhfConfig,
    scf: ScfResult,
}

fn tight(xc: Option<&str>) -> RhfConfig {
    let mut config = RhfConfig::default();
    config.xc = xc.map(str::to_string);
    config.energy_conv = 1e-11;
    config.density_conv = 1e-10;
    config.max_iter = 200;
    config
}

impl System {
    fn new(xyz: &str, basis_name: &str, config: RhfConfig) -> Self {
        let mol: Molecule = xyz.parse().unwrap();
        let bs = basis::bundled(basis_name).unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &prep).unwrap();
        let ctx = ParallelContext::default();
        let scf = solve_rhf(&ctx, &mol, &prep, op, &bounds, &config).unwrap();
        assert!(scf.converged);
        Self {
            ctx,
            mol,
            prep,
            bounds,
            config,
            scf,
        }
    }

    fn run(&self, pulse: Pulse, dir: [f64; 3], dt: f64, n_steps: usize) -> RtResult {
        let rt = RtConfig {
            dt,
            n_steps,
            field: ExternalField::new(pulse, dir).unwrap(),
            midpoint_tol: 1e-10,
            ..RtConfig::default()
        };
        run_rt(
            &self.ctx,
            &self.mol,
            &self.prep,
            &self.bounds,
            &self.config,
            &self.scf,
            &rt,
        )
        .unwrap()
    }

    /// The Hamiltonian and a propagator on the SCF ground state.
    fn propagator(&self, field: ExternalField) -> (MeanField<'_>, Propagator) {
        let ham = MeanField::new(
            &self.ctx,
            &self.mol,
            &self.prep,
            &self.bounds,
            &self.config,
            field,
        )
        .unwrap();
        let nocc = self.mol.nelec() as usize / 2;
        let x = self.scf.mos_alpha.clone();
        let c = Array2::from_shape_fn((x.ncols(), nocc), |(p, i)| {
            Complex64::from(if p == i { 1.0 } else { 0.0 })
        });
        let mut prop = Propagator::new(x, c, 0.0);
        prop.tol = 1e-11;
        (ham, prop)
    }
}

fn pulse(amplitude: f64, center: f64, width: f64) -> Pulse {
    Pulse::Gaussian {
        amplitude,
        omega: 0.6,
        center,
        width,
        phase: 0.0,
    }
}

fn max_abs(it: impl IntoIterator<Item = f64>) -> f64 {
    it.into_iter().fold(0.0, |m, v| m.max(v.abs()))
}

fn spread(v: &[f64]) -> f64 {
    v.iter().cloned().fold(f64::MIN, f64::max) - v.iter().cloned().fold(f64::MAX, f64::min)
}

/// Deterministic pseudo-random entries in (-1, 1).
fn noise(n: usize, seed: f64) -> Array2<f64> {
    Array2::from_shape_fn((n, n), |(i, j)| {
        ((seed + 1.7 * i as f64 + 3.1 * j as f64 + (i * j) as f64).sin() * 43.0).sin()
    })
}

/// `K[D]_mn = Σ (ml|ns) D_ls` and `J[D]_mn = Σ (mn|ls) D_ls`, term by term.
fn brute_jk(eri: &[f64], d: &Array2<f64>) -> (Array2<f64>, Array2<f64>) {
    let n = d.nrows();
    let at = |a: usize, b: usize, c: usize, e: usize| eri[((a * n + b) * n + c) * n + e];
    let j = Array2::from_shape_fn((n, n), |(m, v)| {
        (0..n)
            .flat_map(|l| (0..n).map(move |s| (l, s)))
            .map(|(l, s)| at(m, v, l, s) * d[(l, s)])
            .sum()
    });
    let k = Array2::from_shape_fn((n, n), |(m, v)| {
        (0..n)
            .flat_map(|l| (0..n).map(move |s| (l, s)))
            .map(|(l, s)| at(m, l, v, s) * d[(l, s)])
            .sum()
    });
    (j, k)
}

/// The exchange builder on an antisymmetric density, through the direct walk
/// and the in-core store, and the complex Fock matrix and energy built on it.
#[test]
fn exchange_of_an_antisymmetric_density_matches_brute_force() {
    let sys = System::new(WATER, "6-31g", tight(None));
    let n = sys.prep.nbasis();
    let op = Operator::coulomb();
    let eri = dense_ao_eri(&sys.prep, op).unwrap();
    let a = noise(n, 0.3);
    let r = 0.5 * (&a + &a.t());
    let b = noise(n, 1.9);
    let q = 0.5 * (&b - &b.t());
    let (jr, kr) = brute_jk(&eri, &r);
    let (jq, kq) = brute_jk(&eri, &q);
    assert!(
        max_abs(jq.iter().copied()) < 1e-12,
        "J of an antisymmetric D"
    );
    assert!(max_abs(kq.iter().copied()) > 0.1, "K[Q] must not vanish");
    assert!(max_abs((&kq + &kq.t()).iter().copied()) < 1e-12);

    let fresh = SchwarzBounds::compute(op, &sys.prep).unwrap();
    assert!(fresh.incore.get().is_none());
    for (label, bounds) in [("direct", &fresh), ("after SCF", &sys.bounds)] {
        let (j, k) = build_multi_jk(&sys.ctx, &sys.prep, bounds, 1e-13, &[&r], &[&r, &q]).unwrap();
        let errs = [
            max_abs((&j[0] - &jr).iter().copied()),
            max_abs((&k[0] - &kr).iter().copied()),
            max_abs((&k[1] - &kq).iter().copied()),
        ];
        println!(
            "{label} (in-core: {}): J[R] {:.1e}, K[R] {:.1e}, K[Q] {:.1e}",
            bounds.incore.get().is_some(),
            errs[0],
            errs[1],
            errs[2]
        );
        assert!(errs.iter().all(|&e| e < 1e-10), "{label}: {errs:?}");
    }

    // F and E of D = R + iQ against h + J[R] - K[D]/2 term by term.
    let (mut ham, _) = sys.propagator(ExternalField::off());
    let got = ham.evaluate(&r, &q, 0.0).unwrap();
    let h = ferric_integrals::oneelectron::hcore(&sys.prep);
    let f_re = &h + &jr - 0.5 * &kr;
    let f_im = -0.5 * &kq;
    let err = max_abs(
        got.fock
            .indexed_iter()
            .map(|(ij, z)| (z - Complex64::new(f_re[ij], f_im[ij])).norm()),
    );
    // Tr[hD] + Tr[J D]/2 - Tr[K D]/4, the traces taken as complex numbers.
    let d = Array2::from_shape_fn((n, n), |ij| Complex64::new(r[ij], q[ij]));
    let tr = |m: &dyn Fn(usize, usize) -> Complex64| -> Complex64 {
        (0..n)
            .flat_map(|i| (0..n).map(move |j| (i, j)))
            .map(|(i, j)| m(i, j) * d[(j, i)])
            .sum()
    };
    let e = tr(&|i, j| Complex64::from(h[(i, j)] + 0.5 * jr[(i, j)]))
        - 0.25 * tr(&|i, j| Complex64::new(kr[(i, j)], kq[(i, j)]));
    let e = e.re + sys.mol.nuclear_repulsion();
    println!("Fock error {err:.1e}, energy error {:.1e}", got.energy - e);
    assert!(err < 1e-10, "Fock error {err:e}");
    assert!((got.energy - e).abs() < 1e-9);
}

#[test]
fn without_a_field_nothing_moves() {
    for xc in [None, Some("pbe0")] {
        let sys = System::new(WATER, "sto-3g", tight(xc));
        let r = sys.run(Pulse::Off, [0.0, 0.0, 1.0], 0.1, 50);
        let dip = (0..3)
            .map(|q| spread(&r.dipole.iter().map(|m| m[q]).collect::<Vec<_>>()))
            .fold(0.0, f64::max);
        let e = spread(&r.energy);
        let e0 = r.energy[0] - sys.scf.energy;
        println!("{xc:?}: dipole spread {dip:.1e}, energy spread {e:.1e}, E(0) - SCF {e0:.1e}");
        assert!(dip < 1e-7, "dipole moved by {dip:e}");
        assert!(e < 1e-9, "energy moved by {e:e}");
        assert!(e0.abs() < 1e-8, "E(0) differs from the SCF by {e0:e}");
    }
}

#[test]
fn a_pulse_keeps_the_electrons_and_reverses_in_time() {
    for xc in [None, Some("pbe")] {
        let sys = System::new(WATER, "sto-3g", tight(xc));
        let field = ExternalField::new(pulse(0.2, 3.0, 0.8), [0.0, 0.6, 0.8]).unwrap();
        let (mut ham, mut prop) = sys.propagator(field);
        let (r0, q0) = prop.density();
        let mut idem = 0.0_f64;
        let mut ne = 0.0_f64;
        let s = ferric_integrals::oneelectron::overlap(&sys.prep);
        for _ in 0..60 {
            prop.step(&mut ham, 0.1).unwrap();
            let c = prop.orbitals();
            let p = c.dot(&c.t().mapv(|z| z.conj()));
            idem = idem.max(max_abs((p.dot(&p) - &p).iter().map(|z| z.norm())));
            let (r, _) = prop.density();
            ne = ne.max(((&r * &s).sum() - 10.0).abs());
        }
        let (r1, q1) = prop.density();
        let moved = max_abs((&r1 - &r0).iter().copied()) + max_abs((&q1 - &q0).iter().copied());
        for _ in 0..60 {
            prop.step(&mut ham, -0.1).unwrap();
        }
        let (r2, q2) = prop.density();
        let back = max_abs((&r2 - &r0).iter().copied()).max(max_abs((&q2 - &q0).iter().copied()));
        println!(
            "{xc:?}: moved {moved:.2e}; electrons {ne:.1e}, idempotency {idem:.1e}, reversal {back:.1e}"
        );
        assert!(moved > 0.1, "the pulse did nothing: {moved:e}");
        assert!(
            ne < 1e-10 && idem < 1e-10,
            "electrons {ne:e}, idempotency {idem:e}"
        );
        assert!(back < 1e-8, "reversal error {back:e}");
        assert!(prop.time().abs() < 1e-12);
    }
}

#[test]
fn energy_drift_after_a_pulse_falls_as_dt_squared() {
    for xc in [None, Some("pbe0")] {
        let sys = System::new(H2, "sto-3g", tight(xc));
        let drift: Vec<f64> = [0.1, 0.05, 0.025]
            .iter()
            .map(|&dt| {
                let n = (12.0_f64 / dt).round() as usize;
                let r = sys.run(pulse(0.2, 3.0, 0.5), [0.0, 0.0, 1.0], dt, n);
                let after: Vec<f64> = r
                    .times
                    .iter()
                    .zip(&r.energy)
                    .filter(|(t, _)| **t >= 7.0)
                    .map(|(_, e)| *e)
                    .collect();
                assert!(r.energy[n] - r.energy[0] > 0.01, "no energy absorbed");
                spread(&after)
            })
            .collect();
        let order: Vec<f64> = drift.windows(2).map(|w| (w[0] / w[1]).log2()).collect();
        println!("{xc:?}: drift {drift:?}, order {order:?}");
        assert!(
            order.iter().all(|o| (o - 2.0).abs() < 0.3),
            "order {order:?}"
        );
    }
}

/// `y_k = A sin(w k dt)`: `(w, A)` from the three-term recurrence and a
/// least-squares amplitude. Exact for one mode.
fn one_mode(y: &[f64], dt: f64) -> (f64, f64) {
    let (mut num, mut den) = (0.0, 0.0);
    for k in 1..y.len() - 1 {
        num += y[k] * (y[k + 1] + y[k - 1]);
        den += 2.0 * y[k] * y[k];
    }
    let w = (num / den).acos() / dt;
    let s: Vec<f64> = (0..y.len()).map(|k| (w * k as f64 * dt).sin()).collect();
    let a =
        y.iter().zip(&s).map(|(y, s)| y * s).sum::<f64>() / s.iter().map(|s| s * s).sum::<f64>();
    (w, a)
}

/// H2/STO-3G has one excited state along the bond: the weak-kick dipole is one
/// sine, at the full (not Tamm-Dancoff) `run_tddft` root, and its `A/(w κ)` is
/// the static polarizability of the finite-field SCF.
#[test]
fn a_weak_kick_gives_the_linear_response_of_the_same_scf() {
    let (dt, n, kappa) = (0.05, 600, 1e-4);
    for xc in [None, Some("pbe0")] {
        let sys = System::new(H2, "sto-3g", tight(xc));
        let z = [0.0, 0.0, 1.0];
        let signal = |k: f64| -> Vec<f64> {
            let p = sys.run(Pulse::Kick { strength: k }, z, dt, n);
            let m = sys.run(Pulse::Kick { strength: -k }, z, dt, n);
            p.dipole
                .iter()
                .zip(&m.dipole)
                .map(|(p, m)| 0.5 * (p[2] - m[2]))
                .collect()
        };
        let y = signal(kappa);
        let half = signal(0.5 * kappa);
        let nonlinear =
            max_abs(y.iter().zip(&half).map(|(a, b)| a - 2.0 * b)) / max_abs(y.iter().copied());
        let (w, a) = one_mode(&y, dt);

        let dfbs =
            PreparedBasis::new(&sys.mol, &basis::bundled("def2-universal-jkfit").unwrap()).unwrap();
        let mut cfg = TddftConfig::new(1, TddftMethod::Casida);
        cfg.xc = xc.map(str::to_string);
        let root = run_tddft(&sys.mol, &sys.prep, &dfbs, &sys.scf, &cfg)
            .unwrap()
            .excitation_energies[0];
        let tda = run_tddft(&sys.mol, &sys.prep, &dfbs, &sys.scf, &{
            let mut c = TddftConfig::new(1, TddftMethod::Tda);
            c.xc = xc.map(str::to_string);
            c
        })
        .unwrap()
        .excitation_energies[0];

        // Finite field of the same SCF, five-point stencil.
        let mu = |ez: f64| -> f64 {
            let mut c = tight(xc);
            c.external_potential = Some(ExternalPotential {
                field: Some([0.0, 0.0, ez]),
                ..ExternalPotential::default()
            });
            let f = System::new(H2, "sto-3g", c);
            let (ham, prop) = f.propagator(ExternalField::off());
            ham.dipole(&prop.density().0)[2]
        };
        let f = 2e-3;
        let alpha_ff = (8.0 * (mu(f) - mu(-f)) - (mu(2.0 * f) - mu(-2.0 * f))) / (12.0 * f);
        let alpha = a / (w * kappa);
        println!(
            "{xc:?}: peak {w:.6}, Casida {root:.6} (diff {:.1e}), TDA {tda:.6}; linearity {nonlinear:.1e}; alpha {alpha:.6}, finite field {alpha_ff:.6} (rel {:.1e})",
            w - root,
            alpha / alpha_ff - 1.0
        );
        assert!((w - root).abs() < 2e-4, "peak {w} vs root {root}");
        assert!(
            (w - tda).abs() > 5e-3,
            "the check cannot tell TDA from Casida"
        );
        assert!(nonlinear < 1e-6, "not linear: {nonlinear:e}");
        assert!((alpha / alpha_ff - 1.0).abs() < 1e-3);

        // The strength function peaks at the same place.
        let kick = sys.run(Pulse::Kick { strength: kappa }, z, 0.1, 1500);
        let omegas: Vec<f64> = (-20..=20).map(|k| root + 0.001 * f64::from(k)).collect();
        let spec = kick.spectrum(0.03, &omegas).unwrap();
        let best = spec
            .iter()
            .max_by(|a, b| a.strength.total_cmp(&b.strength))
            .unwrap();
        println!(
            "  spectrum maximum at {:.4} (strength {:.3})",
            best.omega, best.strength
        );
        assert!((best.omega - root).abs() <= 2.5e-3 && best.strength > 0.0);
    }
}

#[test]
fn matches_the_pyscf_propagation_step_by_step() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../testdata/reference/validation/rt/h2o_sto3g_pulse.json"
    );
    let data: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let series = |v: &serde_json::Value| -> Vec<f64> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect()
    };
    let p = &data["pulse"];
    let field = Pulse::Gaussian {
        amplitude: p["amplitude"].as_f64().unwrap(),
        omega: p["omega"].as_f64().unwrap(),
        center: p["center"].as_f64().unwrap(),
        width: p["width"].as_f64().unwrap(),
        phase: 0.0,
    };
    let dir: [f64; 3] = series(&data["direction"]).try_into().unwrap();
    let dt = data["dt"].as_f64().unwrap();
    let n = data["n_steps"].as_u64().unwrap() as usize;
    for (name, xc, tol_e0, tol_dip) in [
        ("hf", None, 1e-7, 1e-6),
        ("svwn", Some("svwn"), 2e-5, 5e-5),
        ("pbe", Some("pbe"), 2e-5, 5e-5),
        ("pbe0", Some("pbe0"), 2e-5, 5e-5),
    ] {
        let case = &data["cases"][name];
        let mut config = tight(xc);
        if xc.is_some() {
            config.dft_grid = Some(AtomicGridConfig {
                n_radial: 99,
                n_angular: 590,
                prune: None,
                ..AtomicGridConfig::default()
            });
        }
        let sys = System::new(WATER, "sto-3g", config);
        let de0 = sys.scf.energy - case["scf_energy"].as_f64().unwrap();
        let r = sys.run(field, dir, dt, n);
        let norm = dir.iter().map(|x| x * x).sum::<f64>().sqrt();
        let along: Vec<f64> = r
            .dipole
            .iter()
            .map(|m| (0..3).map(|q| m[q] * dir[q] / norm).sum())
            .collect();
        let dip = series(&case["dipole"]);
        assert_eq!(dip.len(), along.len());
        let ddip = max_abs(along.iter().zip(&dip).map(|(a, b)| a - b));
        let e = series(&case["energy"]);
        let de = max_abs(
            r.energy
                .iter()
                .zip(&e)
                .map(|(a, b)| (a - r.energy[0]) - (b - e[0])),
        );
        let signal = spread(&dip);
        println!(
            "{name}: SCF diff {de0:.1e}; step-by-step dipole {ddip:.1e} (signal {signal:.3}), energy change {de:.1e}"
        );
        assert!(signal > 0.1, "the reference does not move");
        assert!(de0.abs() < tol_e0, "{name}: SCF differs by {de0:e}");
        assert!(ddip < tol_dip, "{name}: dipole differs by {ddip:e}");
        assert!(de < tol_dip, "{name}: energy differs by {de:e}");
        if let Some(rk4) = case.get("rk4_dipole") {
            // Against the independent integrator the difference is Magnus's
            // own O(dt^2) error.
            let rk4 = series(rk4);
            let at = |dt: f64, every: usize| -> f64 {
                let r = sys.run(field, dir, dt, n * every);
                max_abs((0..=n).map(|k| {
                    let m = r.dipole[k * every];
                    (0..3).map(|q| m[q] * dir[q] / norm).sum::<f64>() - rk4[k]
                }))
            };
            let err = [at(dt, 1), at(dt / 2.0, 2), at(dt / 4.0, 4)];
            let order: Vec<f64> = err.windows(2).map(|w| (w[0] / w[1]).log2()).collect();
            println!("  against RK4: {err:?}, order {order:?}");
            assert!(
                order.iter().all(|o| (o - 2.0).abs() < 0.3),
                "order {order:?}"
            );
        }
    }
}

#[test]
fn refuses_what_it_cannot_do() {
    let sys = System::new(H2, "sto-3g", tight(None));
    let refused = |config: RhfConfig, needle: &str| {
        let err = MeanField::new(
            &sys.ctx,
            &sys.mol,
            &sys.prep,
            &sys.bounds,
            &config,
            ExternalField::off(),
        )
        .err()
        .unwrap_or_else(|| panic!("{needle}: accepted"))
        .to_string();
        assert!(err.contains(needle), "{err}");
    };
    refused(tight(Some("tpss")), "meta-GGA");
    refused(tight(Some("hse06")), "range-separated");
    let mut smeared = tight(None);
    smeared.smearing_sigma = Some(0.01);
    refused(smeared, "fractional occupations");
    let mut radical = sys.mol.clone();
    radical.multiplicity = 3;
    let rt = RtConfig::default();
    let err = run_rt(
        &sys.ctx,
        &radical,
        &sys.prep,
        &sys.bounds,
        &sys.config,
        &sys.scf,
        &rt,
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains("closed-shell"), "{err}");
    let err = run_rt(
        &sys.ctx,
        &sys.mol,
        &sys.prep,
        &sys.bounds,
        &sys.config,
        &sys.scf,
        &RtConfig { dt: -0.1, ..rt },
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains("dt must be positive"), "{err}");
    let r = sys.run(Pulse::Off, [0.0, 0.0, 1.0], 0.1, 2);
    assert!(r.spectrum(0.01, &[0.5]).is_err());
}

/// The values of a cube file, in file order.
fn cube_values(path: &str) -> Vec<f64> {
    let text = std::fs::read_to_string(path).unwrap();
    let atoms: usize = text
        .lines()
        .nth(2)
        .unwrap()
        .split_whitespace()
        .next()
        .unwrap()
        .parse()
        .unwrap();
    text.lines()
        .skip(6 + atoms)
        .flat_map(str::split_whitespace)
        .map(|v| v.parse().unwrap())
        .collect()
}

/// The cubes hold the density of the samples they name: the first is the
/// ground state's, evaluated here on the whole grid at once, and a file that
/// cannot be written stops the run with its name.
#[test]
fn density_cubes_hold_the_sampled_densities() {
    let sys = System::new(WATER, "sto-3g", tight(None));
    let bs = basis::bundled("sto-3g").unwrap();
    let rt = RtConfig {
        dt: 0.1,
        n_steps: 7,
        field: ExternalField::new(pulse(0.05, 1.0, 0.5), [0.0, 0.6, 0.8]).unwrap(),
        ..RtConfig::default()
    };
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("rt_density_cubes");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let run = |name: &str| {
        let mut cubes = DensityCubes::new(dir.join(name).to_str().unwrap());
        cubes.every = 3;
        cubes.spacing = 0.5;
        let start = RtSystem {
            ctx: &sys.ctx,
            mol: &sys.mol,
            prep: &sys.prep,
            bounds: &sys.bounds,
            config: &sys.config,
            scf: &sys.scf,
        };
        let r = run_rt_with_cubes(&start, &rt, &cubes, &bs);
        (cubes, r)
    };
    let (cubes, r) = run("water");
    let r = r.unwrap();
    let expected: Vec<(f64, String)> = [0, 3, 6]
        .iter()
        .map(|&step| (r.times[step], cubes.path(step)))
        .collect();
    assert_eq!(r.density_cubes, expected);

    let grid = ferric_export::GridSpec::bounding_box(&sys.mol, cubes.margin, cubes.spacing);
    let chi = ferric_export::eval_basis_on_grid(&sys.mol, &bs, &grid).unwrap();
    let rho = (&chi * &sys.scf.density_total.dot(&chi)).sum_axis(ndarray::Axis(0));
    let first = cube_values(&r.density_cubes[0].1);
    assert_eq!(first.len(), rho.len());
    for (file, &exact) in first.iter().zip(&rho) {
        // Five decimals in the file.
        assert!((file - exact).abs() <= 1e-5 * exact.abs() + 1e-9);
    }
    let last = cube_values(&r.density_cubes[2].1);
    let moved = first
        .iter()
        .zip(&last)
        .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
    assert!(moved > 1e-3, "the pulse moves the density: {moved:e}");

    // A directory in the way of the second file.
    let blocked = dir.join("blocked_density_000003.cube");
    std::fs::create_dir_all(blocked.join("x")).unwrap();
    let message = run("blocked").1.unwrap_err().to_string();
    assert!(message.contains("blocked_density_000003"), "{message}");
}
