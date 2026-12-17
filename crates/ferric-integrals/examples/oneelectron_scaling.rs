//! Time the one-electron matrices (S, T, V) on a molecule: the setup cost that
//! runs once per SCF.
//!
//!     cargo run --release -p ferric-integrals --example oneelectron_scaling -- \
//!         testdata/molecules/alkane_32.xyz def2-svp

use ferric_core::basis::bundled;
use ferric_core::mol::Molecule;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::oneelectron::{
    kinetic_with_threshold, nuclear_with_threshold, overlap_with_threshold,
};
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();

    let mol = Molecule::load_xyz(&args[1])?;
    let bs = bundled(args.get(2).map_or("def2-svp", |s| s.as_str()))?;
    let t0 = Instant::now();
    let prep = PreparedBasis::new(&mol, &bs)?;
    let t_prep = t0.elapsed().as_secs_f64();
    // optional 3rd arg: pair threshold (0 = unscreened), 4th: repetitions (min kept)
    let thr: f64 = args
        .get(3)
        .map_or(ferric_integrals::pair_screen::DEFAULT_PAIR_THRESHOLD, |s| {
            s.parse().unwrap()
        });
    let reps: usize = args.get(4).map_or(3, |s| s.parse().unwrap());
    let best = |f: &dyn Fn() -> ndarray::Array2<f64>| {
        let mut tmin = f64::INFINITY;
        let mut m = None;
        for _ in 0..reps {
            let t0 = Instant::now();
            let r = f();
            tmin = tmin.min(t0.elapsed().as_secs_f64());
            m = Some(r);
        }
        (m.unwrap(), tmin)
    };
    let (s, t_s) = best(&|| overlap_with_threshold(&prep, thr));
    let (t, t_t) = best(&|| kinetic_with_threshold(&prep, thr));
    let (v, t_v) = best(&|| nuclear_with_threshold(&prep, thr));
    if thr > 0.0 && std::env::var("COMPARE").is_ok() {
        let md = |a: &ndarray::Array2<f64>, b: &ndarray::Array2<f64>| {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0, f64::max)
        };
        println!(
            "max_err S {:.2e} T {:.2e} V {:.2e}",
            md(&s, &overlap_with_threshold(&prep, 0.0)),
            md(&t, &kinetic_with_threshold(&prep, 0.0)),
            md(&v, &nuclear_with_threshold(&prep, 0.0))
        );
    }
    let sum = |m: &ndarray::Array2<f64>| m.iter().map(|x| x * x).sum::<f64>().sqrt();
    println!(
        "{{\"nao\":{},\"natom\":{},\"t_prep\":{t_prep:.4},\"t_S\":{t_s:.4},\"t_T\":{t_t:.4},\"t_V\":{t_v:.4},\"fro_S\":{:.12},\"fro_T\":{:.12},\"fro_V\":{:.12}}}",
        s.nrows(), mol.atoms.len(), sum(&s), sum(&t), sum(&v)
    );
    Ok(())
}
