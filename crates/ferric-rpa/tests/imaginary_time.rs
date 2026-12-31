//! Full-range dRPA in imaginary time (`ferric_rpa::imaginary_time`).
//!
//! # What is claimed
//!
//! - Without windows the energy is that of the frequency log-det route to 1e-8 Ha: the error
//!   of the sum of exponentials.
//! - Windows that hold every shell and every pair give the run without windows to 1e-8 Ha.
//! - The errors of narrower windows are those of an independent numpy implementation (own
//!   localization, quadrature and time grid) on octane / def2-SVP, frozen core.
//! - Settings that do not fit the method and runs over the memory budget are refused by name.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::operator::Operator;
use ferric_rpa::imaginary_time::{imaginary_time_rpa_on, ImaginaryTime, ImaginaryTimeEnergy};
use ferric_rpa::{exact_drpa_config, run_pdep_rpa_energy_on};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::{PreparedSystem, ScfResult};

struct Case {
    sys: PreparedSystem,
    scf: ScfResult,
    aux: basis::BasisSet,
    frozen_core: usize,
}

fn case(name: &str, bases: (&str, &str), frozen_core: usize) -> Case {
    let p = format!(
        "{}/../../testdata/molecules/{name}.xyz",
        env!("CARGO_MANIFEST_DIR")
    );
    let mol = Molecule::load_xyz(&p).unwrap();
    let sys = PreparedSystem::new(mol, &basis::bundled(bases.0).unwrap()).unwrap();
    let bounds = SchwarzBounds::compute(Operator::coulomb(), sys.basis()).unwrap();
    let cfg = RhfConfig::default()
        .with_max_iter(400)
        .with_energy_conv(1e-11)
        .with_density_conv(1e-10);
    let ctx = ParallelContext::default();
    let op = Operator::coulomb();
    let scf = solve_rhf(&ctx, sys.mol(), sys.basis(), op, &bounds, &cfg).unwrap();
    assert!(scf.converged);
    Case {
        scf,
        aux: basis::bundled(bases.1).unwrap(),
        sys,
        frozen_core,
    }
}

impl Case {
    fn time(
        &self,
        setting: ImaginaryTime,
        budget: Option<usize>,
    ) -> Result<ImaginaryTimeEnergy, ferric_core::FerricError> {
        let aux = self.sys.prepare_aux(&self.aux).unwrap();
        let cfg = exact_drpa_config(self.frozen_core, budget);
        imaginary_time_rpa_on(&aux, &self.scf, &cfg, &setting)
    }

    fn whole(&self) -> f64 {
        self.time(ImaginaryTime::default(), None).unwrap().e_rpa
    }

    fn windows(&self, local_fit: (f64, f64), propagator: Option<(f64, f64)>) -> f64 {
        let setting = ImaginaryTime {
            local_fit: Some(local_fit),
            propagator,
        };
        self.time(setting, None).unwrap().e_rpa
    }

    fn log_det(&self) -> f64 {
        let aux = self.sys.prepare_aux(&self.aux).unwrap();
        let cfg = exact_drpa_config(self.frozen_core, None);
        run_pdep_rpa_energy_on(&aux, &self.scf, &cfg).unwrap().e_rpa
    }
}

#[test]
fn without_windows_it_is_the_log_det_energy() {
    for (name, bases, core) in [
        ("water", ("cc-pvdz", "cc-pvdz-ri"), 0),
        ("water", ("cc-pvdz", "cc-pvdz-ri"), 1),
        ("nh3", ("def2-svp", "def2-svp-rifit"), 0),
        ("benzene", ("def2-svp", "def2-svp-rifit"), 6),
        // A small gap and an all-electron range: 14 times would leave 1e-8 to 1e-7 Ha.
        ("n2", ("def2-tzvp", "def2-tzvp-rifit"), 0),
    ] {
        let c = case(name, bases, core);
        let r = c.time(ImaginaryTime::default(), None).unwrap();
        let e = r.e_rpa - c.log_det();
        println!(
            "{name} core {core}: {:.10} off {e:+.2e} Ha, {}",
            r.e_rpa,
            r.counts.describe_grid()
        );
        assert!(r.e_rpa < -0.1 && e.abs() < 1e-8, "{name}: {e:.2e}");
    }
}

#[test]
fn windows_that_hold_everything_leave_nothing_out() {
    let c = case("alkane_4", ("def2-svp", "def2-svp-rifit"), 4);
    let wide = (1e3, 2e3);
    let whole = c.whole();
    for propagator in [None, Some(wide)] {
        let e = c.windows(wide, propagator) - whole;
        println!("{propagator:?}: {e:+.2e} Ha");
        assert!(e.abs() < 1e-8, "{propagator:?}: {e:.2e}");
    }
}

/// The errors (uEh) of the numpy implementation: windows 4 to 7, 6 to 9 and 8 to 11 A.
#[test]
fn the_error_of_a_window_is_that_of_the_reference() {
    let c = case("alkane_8", ("def2-svp", "def2-svp-rifit"), 8);
    let whole = c.whole();
    println!("octane: {whole:.8}, log-det {:+.2e}", whole - c.log_det());
    let error = |fit, propagator| 1e6 * (c.windows(fit, propagator) - whole);
    let of: Vec<f64> = [(4.0, 7.0), (6.0, 9.0), (8.0, 11.0)]
        .iter()
        .map(|&w| error(w, None))
        .collect();
    let faded = error((6.0, 9.0), Some((8.0, 10.0)));
    println!("fit windows {of:.3?} uEh; with the propagator 8-10 A {faded:.3}");
    assert!((of[0] - REFERENCE[0]).abs() < 0.5, "{of:?}");
    assert!((of[1] - REFERENCE[1]).abs() < 0.05, "{of:?}");
    assert!((of[2] - REFERENCE[2]).abs() < 0.05, "{of:?}");
    assert!((faded - of[1]).abs() < 0.05, "{faded} {of:?}");
}

const REFERENCE: [f64; 3] = [25.0, 2.2, 0.1];

#[test]
fn bad_settings_and_a_small_budget_are_refused_by_name() {
    let c = case("water", ("cc-pvdz", "cc-pvdz-ri"), 0);
    let refused = |local_fit, propagator, budget, word: &str| {
        let setting = ImaginaryTime {
            local_fit,
            propagator,
        };
        let e = c.time(setting, budget).unwrap_err().to_string();
        assert!(e.contains(word), "{e}");
    };
    refused(Some((7.0, 4.0)), None, None, "local-fit window");
    refused(Some((0.0, 4.0)), None, None, "local-fit window");
    refused(Some((4.0, f64::INFINITY)), None, None, "local-fit window");
    refused(
        Some((4.0, 7.0)),
        Some((9.0, 9.0)),
        None,
        "propagator window",
    );
    refused(None, Some((8.0, 10.0)), None, "needs the local-fit window");
    refused(None, None, Some(1 << 19), "imaginary-time RPA");
}

/// Where the time goes on alkane chains; `FERRIC_ALKANES` lists the carbons.
#[test]
#[ignore = "a timing printout, minutes long"]
fn cost_of_the_routes() {
    let sizes = std::env::var("FERRIC_ALKANES").unwrap_or("16".into());
    for n in sizes.split(',').map(|n| n.parse::<usize>().unwrap()) {
        let c = case(&format!("alkane_{n}"), ("def2-svp", "def2-svp-rifit"), n);
        let clock = std::time::Instant::now();
        let exact = c.log_det();
        let dense = clock.elapsed().as_secs_f64();
        let setting = ImaginaryTime {
            local_fit: Some((6.0, 9.0)),
            propagator: Some((8.0, 10.0)),
        };
        let clock = std::time::Instant::now();
        let r = c.time(setting, None).unwrap();
        println!(
            "C{n}: log-det {dense:.1} s; local {:.1} s (setup {:.1}, response {:.1}), {:+.2} uEh, \
             {:.0} Gflop, {:?}",
            clock.elapsed().as_secs_f64(),
            r.setup_seconds,
            r.counts.seconds,
            1e6 * (r.e_rpa - exact),
            r.counts.flops / 1e9,
            r.counts.split
        );
    }
}
