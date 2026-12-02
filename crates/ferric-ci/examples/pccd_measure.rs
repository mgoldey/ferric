//! Potential-energy-curve measurement of pCCD / oo-pCCD against RHF, CCSD, the
//! seniority-zero CI (DOCI), FCI and CASSCF / SC-NEVPT2. Output is the table
//! in `reference/pccd/README.md`.
//!
//! ```text
//! cargo run --release -p ferric-ci --example pccd_measure -- n2
//! cargo run --release -p ferric-ci --example pccd_measure -- h8
//! cargo run --release -p ferric-ci --example pccd_measure -- h10
//! ```
//!
//! `n2`: cc-pVDZ, all electrons correlated, R = 0.9 .. 3.0 A; references
//! CASSCF(6,6), SC-NEVPT2 on CASSCF(6,6) and on CASSCF(10,8). `h8`, `h10`:
//! STO-3G linear chains, R = 0.8 .. 3.0 A; the reference is exact FCI
//! (CAS-CI over all orbitals). Every line starting `ROW` is one geometry.
//!
//! oo-pCCD / oo-DOCI protocol: three starts per geometry, the lowest converged
//! energy is reported (the pair energy has several stationary points; see the
//! README): (a) RHF orbitals, (b) forward continuation from the previous
//! (shorter) geometry's best orbitals and amplitudes, (c) backward continuation
//! from the next (longer) geometry's best.

use ferric_cc::ccsd_closed_shell::ccsd_closed_shell;
use ferric_cc::CcConfig;
use ferric_ci::casscf::CasScfConfig;
use ferric_ci::pccd::{
    evaluate, optimize_orbitals_from, orthonormalize, AoIntegrals, OoConfig, OoResult, PairMethod,
};
use ferric_ci::{run_cas_ci, run_casscf, sc_nevpt2, CasCiConfig, Nevpt2Config, Nevpt2Reference};
use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::ScfResult;
use std::time::Instant;

struct Sys {
    mol: Molecule,
    prep: PreparedBasis,
    rhf: ScfResult,
    ao: AoIntegrals,
    no: usize,
    s: ndarray::Array2<f64>,
}

fn build(xyz: &str, basis_name: &str) -> Sys {
    let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
    let prep = PreparedBasis::new(&mol, &basis::bundled(basis_name).unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let cfg = RhfConfig::default()
        .with_max_iter(300)
        .with_energy_conv(1e-12)
        .with_density_conv(1e-10);
    let rhf = solve_rhf(&ParallelContext::default(), &mol, &prep, op, &bounds, &cfg).unwrap();
    assert!(rhf.converged);
    let ao = AoIntegrals::build(&mol, &prep, None).unwrap();
    let no = mol.nelec() as usize / 2;
    let s = ferric_integrals::oneelectron::overlap(&prep);
    Sys {
        mol,
        prep,
        rhf,
        ao,
        no,
        s,
    }
}

fn chain(n: usize, r: f64) -> String {
    let mut s = format!("{n}\nH{n}\n");
    for k in 0..n {
        s.push_str(&format!("H 0.0 0.0 {:.10}\n", k as f64 * r));
    }
    s
}

fn n2(r: f64) -> String {
    format!("2\nN2\nN 0.0 0.0 0.0\nN 0.0 0.0 {r:.10}\n")
}

/// Best of the three starts; returns (result, label, total wall seconds, tries).
fn best_oo(
    sys: &Sys,
    method: PairMethod,
    fwd: Option<&OoResult>,
    bwd: Option<&OoResult>,
) -> (OoResult, &'static str, f64, Vec<String>) {
    let cfg = OoConfig {
        method,
        grad_tol: 1e-6,
        ..Default::default()
    };
    let t0 = Instant::now();
    let mut best: Option<(OoResult, &'static str)> = None;
    let mut notes = Vec::new();
    let starts: Vec<(
        &'static str,
        ndarray::Array2<f64>,
        Option<ndarray::Array2<f64>>,
    )> = {
        let mut v = vec![("rhf", sys.rhf.mos_r().clone(), None)];
        for (lab, prev) in [("fwd", fwd), ("bwd", bwd)] {
            if let Some(p) = prev {
                v.push((
                    lab,
                    orthonormalize(&p.c, &sys.s).unwrap(),
                    Some(p.point.t.clone()),
                ));
            }
        }
        v
    };
    for (label, c0, t0g) in starts {
        match optimize_orbitals_from(&sys.ao, &c0, sys.no, &cfg, t0g.as_ref()) {
            Ok(r) => {
                let ok = r.converged || r.energy_stable;
                notes.push(format!(
                    "{label}:{:.6}({}{})",
                    r.energy,
                    if r.converged {
                        "g"
                    } else if r.energy_stable {
                        "e"
                    } else {
                        "NOT"
                    },
                    r.iterations
                ));
                if ok && best.as_ref().is_none_or(|(b, _)| r.energy < b.energy) {
                    best = Some((r, label));
                }
            }
            Err(e) => notes.push(format!("{label}:err({e})")),
        }
    }
    let (r, l) = best.expect("no start converged");
    (r, l, t0.elapsed().as_secs_f64(), notes)
}

fn main() {
    let which = std::env::args().nth(1).unwrap_or_else(|| "n2".into());
    let (rs, basis_name): (Vec<f64>, &str) = match which.as_str() {
        "n2" => (vec![0.9, 1.0977, 1.3, 1.6, 2.0, 2.4, 2.7, 3.0], "cc-pvdz"),
        "h8" | "h10" => (vec![0.8, 1.0, 1.4, 1.8, 2.2, 2.6, 3.0], "sto-3g"),
        other => panic!("unknown system {other}"),
    };
    let nh = match which.as_str() {
        "h8" => 8,
        "h10" => 10,
        _ => 0,
    };
    let xyz = |r: f64| if nh > 0 { chain(nh, r) } else { n2(r) };
    let systems: Vec<Sys> = rs.iter().map(|&r| build(&xyz(r), basis_name)).collect();

    let oo = curve(&systems, PairMethod::Pccd);
    // oo-DOCI only where the dense space is small.
    let doci_oo = if nh > 0 {
        curve(&systems, PairMethod::Doci)
    } else {
        Vec::new()
    };

    println!("system {which} basis {basis_name}");
    for (k, (&r, sys)) in rs.iter().zip(&systems).enumerate() {
        let e_rhf = sys.rhf.energy;
        // pCCD at the RHF orbitals
        let t = Instant::now();
        let p = evaluate(&sys.ao, sys.rhf.mos_r(), sys.no, PairMethod::Pccd, None);
        let t_pccd = t.elapsed().as_secs_f64();
        let (e_pccd, it_pccd) = match &p {
            Ok(p) => (p.energy, p.amp_iterations as i64),
            Err(_) => (f64::NAN, -1),
        };
        // CCSD (RI, cc-pVDZ-RI), all electrons
        let t = Instant::now();
        let aux = PreparedBasis::new(&sys.mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
        let cc = ccsd_closed_shell(
            &sys.mol,
            &sys.prep,
            &aux,
            Operator::coulomb(),
            &sys.rhf,
            &CcConfig {
                max_iter: 300,
                energy_conv: 1e-9,
                ..Default::default()
            },
        );
        let t_cc = t.elapsed().as_secs_f64();
        let e_ccsd = cc
            .as_ref()
            .map_or(f64::NAN, |c| e_rhf + c.correlation_energy);
        let (o, label, t_oo, notes) = (&oo[k].0, oo[k].1, oo[k].2, &oo[k].3);
        // references
        let mut e_fci = f64::NAN;
        let mut e_doci = f64::NAN;
        let mut e_oodoci = f64::NAN;
        let (mut e_cas66, mut e_nev66, mut e_nev108, mut t_cas) =
            (f64::NAN, f64::NAN, f64::NAN, 0.0);
        if nh > 0 {
            let nmo = sys.rhf.mos_r().ncols();
            let f = run_cas_ci(
                &sys.mol,
                &sys.prep,
                &sys.rhf,
                CasCiConfig {
                    n_active: nmo,
                    n_elec_active: (sys.no, sys.no),
                    active_start: 0,
                    conv_thresh: 1e-10,
                    ..Default::default()
                },
            )
            .unwrap();
            if !f.converged {
                eprintln!("WARNING: FCI Davidson did not reach conv_thresh at this geometry");
            }
            e_fci = f.e_total;
            e_doci = evaluate(&sys.ao, sys.rhf.mos_r(), sys.no, PairMethod::Doci, None)
                .unwrap()
                .energy;
            e_oodoci = doci_oo[k].0.energy;
        } else {
            let t = Instant::now();
            for (nc, na, ne, slot) in [(4usize, 6usize, 6usize, 0usize), (2, 8, 10, 1)] {
                let cfg = CasScfConfig {
                    n_active: na,
                    n_elec_active: (ne / 2, ne / 2),
                    n_core: nc,
                    ..Default::default()
                };
                match run_casscf(&sys.mol, &sys.prep, &sys.rhf, &cfg) {
                    Ok(cr) if cr.converged => {
                        if slot == 0 {
                            e_cas66 = cr.e_total;
                        }
                        let rf = Nevpt2Reference::from_casscf(&cr, &cfg).unwrap();
                        let nv =
                            sc_nevpt2(&sys.mol, &sys.prep, &rf, &Nevpt2Config::default()).unwrap();
                        let e = nv.e_reference + nv.e_corr;
                        if slot == 0 {
                            e_nev66 = e;
                        } else {
                            e_nev108 = e;
                        }
                    }
                    Ok(_) => eprintln!("R={r}: CASSCF({ne},{na}) did not converge"),
                    Err(e) => eprintln!("R={r}: CASSCF({ne},{na}) failed: {e}"),
                }
            }
            t_cas = t.elapsed().as_secs_f64();
        }
        println!(
            "ROW R={r} rhf={e_rhf:.8} ccsd={e_ccsd:.8} t_ccsd={t_cc:.2} pccd_rhf={e_pccd:.8} \
             it_pccd_rhf={it_pccd} t_pccd_rhf={t_pccd:.3} oopccd={:.8} start={label} its={} evals={} \
             grad={:.1e} conv={} estable={} tmax={:.3} t_oo_all_starts={t_oo:.2} \
             doci_rhf={e_doci:.8} oodoci={e_oodoci:.8} fci={e_fci:.8} cas66={e_cas66:.8} \
             nev66={e_nev66:.8} nev108={e_nev108:.8} t_cas={t_cas:.2} tries={}",
            o.energy,
            o.iterations,
            o.energy_evals,
            o.grad_max,
            o.converged,
            o.energy_stable,
            o.history.last().map_or(0.0, |h| h.t_max),
            notes.join(","),
        );
    }
}

type Curve = Vec<(OoResult, &'static str, f64, Vec<String>)>;

/// Two passes over the geometries (ascending, then descending), each point the
/// lowest converged energy of its starts.
fn curve(systems: &[Sys], method: PairMethod) -> Curve {
    let mut pass1: Vec<(OoResult, &'static str, f64, Vec<String>)> = Vec::new();
    for sys in systems {
        let fwd = pass1.last().map(|x| &x.0);
        let r = best_oo(sys, method, fwd, None);
        pass1.push(r);
    }
    let mut out: Vec<Option<(OoResult, &'static str, f64, Vec<String>)>> =
        (0..systems.len()).map(|_| None).collect();
    for k in (0..systems.len()).rev() {
        let bwd = out.get(k + 1).and_then(|x| x.as_ref()).map(|x| &x.0);
        let fwd = if k > 0 { Some(&pass1[k - 1].0) } else { None };
        let (r2, l2, t2, n2) = best_oo(&systems[k], method, fwd, bwd);
        let (r1, l1, t1, n1) = (
            pass1[k].0.clone(),
            pass1[k].1,
            pass1[k].2,
            pass1[k].3.clone(),
        );
        let mut notes = n1;
        notes.extend(n2.into_iter().map(|s| format!("p2-{s}")));
        out[k] = Some(if r2.energy < r1.energy {
            (r2, l2, t1 + t2, notes)
        } else {
            (r1, l1, t1 + t2, notes)
        });
    }
    out.into_iter().map(|x| x.unwrap()).collect()
}
