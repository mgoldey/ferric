//! Addendum B(b) metric-conditioning check for the MP2-V refit arms.
//!
//! usage: terfc_metric_eigs <sets.json> <set> <aux basis> [systems...]
//!   e.g. terfc_metric_eigs benchmarks/a24-mp2v-refit/sets.json a24 aug-cc-pvdz-rifit
//!
//! For every dimer (frag_a + frag_b, geometry in Angstrom) and every arm
//! r0 in {0.85..1.10} A x r0*omega in {linked, 2, 4, 8, 16, 32}, builds the
//! terfc auxiliary metric (P|Q) with `Operator::terfc` (linked) or
//! `Operator::terfc_with_omega` and prints its smallest and largest
//! eigenvalues and the condition number, alongside the Coulomb metric's.
//! The dimer basis is also the CP monomer basis, so this covers all CP
//! fragments. Requires FERRIC_TERF_TABLE_DIR.
//! Output: one TSV line per (system, arm).

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_integrals::threeindex;
use ndarray_linalg::{Eigh, UPLO};

const ANG: f64 = ferric_core::units::ANGSTROM_TO_BOHR;
const R0S: [f64; 6] = [0.85, 0.90, 0.95, 1.00, 1.05, 1.10];
const R0W: [Option<f64>; 6] = [
    None,
    Some(2.0),
    Some(4.0),
    Some(8.0),
    Some(16.0),
    Some(32.0),
];

fn extremes(v: &ndarray::Array2<f64>) -> (f64, f64) {
    let (w, _) = v.eigh(UPLO::Lower).expect("eigh");
    (w[0], w[w.len() - 1])
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!("usage: terfc_metric_eigs <sets.json> <set> <aux basis> [systems...]");
        std::process::exit(2);
    }
    let sets: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&args[1]).expect("read sets")).expect("json");
    let systems = sets[&args[2]]["systems"].as_object().expect("systems");
    let aux = basis::bundled(&args[3]).expect("aux basis");
    let mut keys: Vec<&String> = systems.keys().collect();
    keys.sort_by_key(|k| k.parse::<i64>().unwrap_or(0));
    let wanted: Vec<&str> = args[4..].iter().map(|s| s.as_str()).collect();

    println!("system\tn_aux\tr0_A\tr0omega\tlam_min\tlam_max\tcond\tcoulomb_lam_min\tcoulomb_cond");
    for k in keys {
        if !wanted.is_empty() && !wanted.contains(&k.as_str()) {
            continue;
        }
        let sys = &systems[k];
        let mut xyz = String::new();
        let atoms: Vec<&serde_json::Value> = sys["frag_a"]
            .as_array()
            .unwrap()
            .iter()
            .chain(sys["frag_b"].as_array().unwrap().iter())
            .collect();
        xyz.push_str(&format!("{}\n{}\n", atoms.len(), k));
        for a in &atoms {
            let a = a.as_array().unwrap();
            xyz.push_str(&format!(
                "{} {} {} {}\n",
                a[0].as_str().unwrap(),
                a[1].as_f64().unwrap(),
                a[2].as_f64().unwrap(),
                a[3].as_f64().unwrap()
            ));
        }
        let mol = Molecule::parse_xyz(&xyz, 0, 1).expect("molecule");
        let dfbs = PreparedBasis::new(&mol, &aux).expect("prepared aux");
        let vc = threeindex::coulomb_metric_2c(Operator::coulomb(), &dfbs).expect("coulomb metric");
        let (cmin, cmax) = extremes(&vc);
        let n = vc.nrows();
        for &r0 in &R0S {
            let r0b = r0 * ANG;
            for &rw in &R0W {
                let op = match rw {
                    None => Operator::terfc(r0b),
                    Some(x) => Operator::terfc_with_omega(r0b, x / r0b),
                };
                let tag = rw.map_or("linked".to_string(), |x| format!("{x}"));
                match threeindex::coulomb_metric_2c(op, &dfbs) {
                    Ok(v) => {
                        let (lo, hi) = extremes(&v);
                        let cond = if lo > 0.0 {
                            format!("{:.3e}", hi / lo)
                        } else {
                            "inf".into()
                        };
                        println!(
                            "{k}\t{n}\t{r0}\t{tag}\t{lo:.6e}\t{hi:.6e}\t{cond}\t{cmin:.6e}\t{:.3e}",
                            cmax / cmin
                        );
                    }
                    Err(e) => println!("{k}\t{n}\t{r0}\t{tag}\tERROR {e}\t\t\t{cmin:.6e}\t"),
                }
            }
        }
    }
}
