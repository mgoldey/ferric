//! Census of what an operator-matched Cauchy–Schwarz screen would skip in a
//! 3-index (P|μν) build: `|(P|μν)| ≤ Q3[P] · Q(μ,ν)` with both factors built
//! for the SAME operator (`schwarz3_aux`, `schwarz`). Nothing is computed
//! beyond the two diagonal tables.
//!
//! Usage:
//!   cargo run --release -p ferric-integrals --example eri3_screen_census -- \
//!       <xyz> <basis> <aux> [erfc:<omega_bohr^-1>] [terfc:<r0_bohr>] ...
//! (terfc needs FERRIC_TERF_TABLE_DIR). Coulomb is always included.
//!
//! Prints, per operator and threshold, the fraction of shell triples KEPT and
//! the fraction of work kept, work weighted by `n_P · n_μ · n_ν` functions.

use ferric_core::basis::bundled;
use ferric_core::mol::Molecule;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_integrals::schwarz::{schwarz, schwarz3_aux};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        return Err("usage: eri3_screen_census <xyz> <basis> <aux> [erfc:w] [terfc:r0] ...".into());
    }
    // Geometry only: the multiplicity just has to match the electron count
    // parity (singlet, else doublet for an odd-electron XYZ).
    let xyz = std::fs::read_to_string(&args[1])?;
    let mol = Molecule::parse_xyz(&xyz, 0, 1).or_else(|_| Molecule::parse_xyz(&xyz, 0, 2))?;
    let obs = PreparedBasis::new(&mol, &bundled(&args[2])?)?;
    let dfbs = PreparedBasis::new(&mol, &bundled(&args[3])?)?;
    let mut ops = vec![("coulomb".to_string(), Operator::coulomb())];
    for a in &args[4..] {
        let (kind, val) = a.split_once(':').ok_or("operator spec is kind:value")?;
        let v: f64 = val.parse()?;
        ops.push((
            a.clone(),
            match kind {
                "erfc" => Operator::erfc(v),
                "terfc" => Operator::terfc(v),
                _ => return Err(format!("unknown operator {kind}").into()),
            },
        ));
    }
    let (dims_o, dims_d) = (obs.shell_dims(), dfbs.shell_dims());
    println!(
        "nbf {} naux {} orbital shells {} aux shells {}",
        obs.nbasis(),
        dfbs.nbasis(),
        obs.nshells(),
        dfbs.nshells()
    );
    let threshes = [1e-8, 1e-10, 1e-12, 1e-14];
    for (name, op) in &ops {
        let t0 = std::time::Instant::now();
        let q = schwarz(*op, &obs)?;
        let q3 = schwarz3_aux(*op, &dfbs)?;
        let t_tables = t0.elapsed().as_secs_f64();
        let mut kept = [0usize; 4];
        let mut kept_w = [0f64; 4];
        let (mut total, mut total_w) = (0usize, 0f64);
        for (sp, &qp) in q3.iter().enumerate() {
            for s1 in 0..obs.nshells() {
                for s2 in 0..=s1 {
                    let w = (dims_d[sp] * dims_o[s1] * dims_o[s2]) as f64;
                    let b = qp * q[(s1, s2)];
                    total += 1;
                    total_w += w;
                    for (k, &t) in threshes.iter().enumerate() {
                        if b >= t {
                            kept[k] += 1;
                            kept_w[k] += w;
                        }
                    }
                }
            }
        }
        print!("{name:>14} ({t_tables:.1} s tables)");
        for (k, &t) in threshes.iter().enumerate() {
            print!(
                "  {t:.0e}: {:.1}% triples / {:.1}% work",
                100.0 * kept[k] as f64 / total as f64,
                100.0 * kept_w[k] / total_w
            );
        }
        println!();
    }
    Ok(())
}
