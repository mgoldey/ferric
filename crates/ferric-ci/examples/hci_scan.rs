//! Heat-bath selected CI scan over `eps1` (prototype, `ferric_ci::hci`).
//!
//! ```text
//! cargo run --release -p ferric-ci --example hci_scan -- \
//!     <xyz> <basis> <active_start> <n_active> <n_alpha> <n_beta> <eps1,eps1,...> \
//!     [--eps2-ratio R] [--spin-complete] [--fci] [--fit N] [--batches B]
//! ```
//!
//! Prints, per `eps1`: determinants, `E_var`, `E_PT2`, `E_var + E_PT2`, `<S^2>`
//! and wall time, then the `E_PT2 -> 0` extrapolation. `--fci` also runs
//! ferric's CAS-CI on the same integrals and prints the errors against it
//! (feasible only for small windows). `<xyz>` is a path in Angstrom.

use ferric_ci::hci::{extrapolate, run_hci, HciConfig};
use ferric_ci::integrals::build_active_space_integrals;
use ferric_ci::{run_cas_ci_on_integrals, CasCiConfig};
use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.len() < 7 {
        eprintln!("usage: hci_scan <xyz> <basis> <active_start> <n_active> <n_alpha> <n_beta> <eps1,...> [--eps2-ratio R] [--spin-complete] [--fci] [--fit N] [--batches B]");
        std::process::exit(2);
    }
    let num = |i: usize| a[i].parse::<usize>().expect("integer argument");
    let (active_start, n_active, na, nb) = (num(2), num(3), num(4), num(5));
    let eps_list: Vec<f64> = a[6]
        .split(',')
        .map(|s| s.parse().expect("eps1 list"))
        .collect();
    let mut ratio = 1e-2;
    let mut spin = false;
    let mut fci = false;
    let mut fit = 3usize;
    let mut batches = 1usize;
    let mut k = 7;
    while k < a.len() {
        match a[k].as_str() {
            "--eps2-ratio" => {
                ratio = a[k + 1].parse().unwrap();
                k += 1;
            }
            "--fit" => {
                fit = a[k + 1].parse().unwrap();
                k += 1;
            }
            "--batches" => {
                batches = a[k + 1].parse().unwrap();
                k += 1;
            }
            "--spin-complete" => spin = true,
            "--fci" => fci = true,
            o => panic!("unknown option {o}"),
        }
        k += 1;
    }

    let t0 = Instant::now();
    let mol = Molecule::load_xyz(&a[0]).expect("xyz");
    let prep = PreparedBasis::new(&mol, &basis::bundled(&a[1]).expect("basis")).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let cfg = RhfConfig::default()
        .with_max_iter(300)
        .with_energy_conv(1e-11)
        .with_density_conv(1e-9);
    let rhf = solve_rhf(&ParallelContext::default(), &mol, &prep, op, &bounds, &cfg).expect("RHF");
    assert!(rhf.converged, "RHF did not converge");
    let ints = build_active_space_integrals(&mol, &prep, &rhf, active_start, n_active, None)
        .expect("integrals");
    println!(
        "# {} {} ({na}a,{nb}b) electrons in {n_active} orbitals (active_start {active_start}); \
         E_RHF {:.8}; setup {:.1}s",
        a[0],
        a[1],
        rhf.energy,
        t0.elapsed().as_secs_f64()
    );

    let fci_e = if fci {
        let t = Instant::now();
        let c = CasCiConfig {
            n_active,
            n_elec_active: (na, nb),
            conv_thresh: 1e-8,
            max_subspace: 12,
            max_iter: 300,
            ..CasCiConfig::default()
        };
        let r = run_cas_ci_on_integrals(ints.clone(), &c).expect("CAS-CI");
        println!(
            "# FCI (ferric CAS-CI): {:.8} Ha, {} dets, {:.1}s, converged {}",
            r.e_total,
            r.n_determinants,
            t.elapsed().as_secs_f64(),
            r.converged
        );
        Some(r.e_total)
    } else {
        None
    };

    println!(
        "{:>9} {:>10} {:>16} {:>14} {:>16} {:>9} {:>8} {:>8} {:>8} {:>8}",
        "eps1",
        "n_det",
        "E_var",
        "E_PT2",
        "E_var+E_PT2",
        "S2",
        "t_total",
        "t_diag",
        "t_pt2",
        "n_pt2"
    );
    let mut results = Vec::new();
    for &e1 in &eps_list {
        let mut c = HciConfig::new(na, nb, e1);
        c.eps2 = e1 * ratio;
        c.spin_complete = spin;
        c.pt2_batches = batches;
        let t = Instant::now();
        let r = match run_hci(&ints, &c) {
            Ok(r) => r,
            Err(e) => {
                println!("{e1:>9.1e}  refused: {e:?}");
                break;
            }
        };
        let wall = t.elapsed().as_secs_f64();
        if !r.converged {
            println!(
                "{e1:>9.1e}  WARNING: still selecting after {} passes (max_macro_iter)",
                c.max_macro_iter
            );
        }
        println!(
            "{:>9.1e} {:>10} {:>16.8} {:>14.6e} {:>16.8} {:>9.2e} {:>7.1}s {:>7.1}s {:>7.1}s {:>8}",
            e1,
            r.n_det,
            r.e_var,
            r.e_pt2.unwrap(),
            r.e_total(),
            r.s2,
            wall,
            r.timings.diag,
            r.timings.pt2,
            r.n_pt2_det
        );
        if let Some(f) = fci_e {
            println!(
                "{:>9} {:>10} {:>16.3e} {:>14} {:>16.3e}   (error vs FCI)",
                "",
                "",
                r.e_var - f,
                "",
                r.e_total() - f
            );
        }
        if r.pt2_small_denominators > 0 {
            println!(
                "          note: {} PT2 denominators > -1e-6",
                r.pt2_small_denominators
            );
        }
        results.push(r);
    }
    match extrapolate(&results, fit) {
        Some(x) => {
            println!(
                "# extrapolation to E_PT2 -> 0 (last {} points): E = {:.8} (slope {:.3}, rms {:.1e}); \
                 from E_var alone: {:.8}",
                x.n_points, x.e_total_fit, x.slope_total, x.rms_total, x.e_var_fit
            );
            if let Some(f) = fci_e {
                println!(
                    "# extrapolation error vs FCI: {:+.3e}; best E_var+E_PT2 error: {:+.3e}",
                    x.e_total_fit - f,
                    results.last().unwrap().e_total() - f
                );
            }
        }
        None => println!("# extrapolation: fewer than two points"),
    }
}
