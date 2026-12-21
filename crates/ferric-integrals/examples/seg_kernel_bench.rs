//! Single-thread timing of the segmented low-`l` kernel against libint2 on
//! the covered quartets of a water chain (def2-SVP): ns per quartet and per
//! primitive quartet, per class.
//!
//! `cargo run --release -p ferric-integrals --example seg_kernel_bench [n_waters]`
use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::engine::Engine;
use ferric_integrals::engine_pool::ERI_PRECISION;
use ferric_integrals::operator::Operator;
use ferric_integrals::seg_kernel::{Eval, SegKernel};
use std::time::Instant;

fn main() {
    let n: usize = std::env::args().nth(1).map_or(4, |a| a.parse().unwrap());
    let mut xyz = format!("{}\nchain\n", 3 * n);
    for i in 0..n {
        let x = 2.85 * i as f64;
        xyz += &format!(
            "O {x} 0 0\nH {} 0.586 0\nH {} 0.586 0\n",
            x + 0.757,
            x - 0.757
        );
    }
    let m = Molecule::parse_xyz(&xyz, 0, 1).unwrap();
    let prep = PreparedBasis::new(&m, &basis::bundled("def2-svp").unwrap()).unwrap();
    let kern = SegKernel::new(&prep, ERI_PRECISION);
    let mut eng = Engine::new_2e(Operator::coulomb(), &prep, ERI_PRECISION).unwrap();
    let nsh = prep.nshells();
    let ls = prep.located_shells();
    // Canonical quartets per total L.
    let mut by_l: Vec<Vec<[usize; 4]>> = vec![Vec::new(); 3];
    for s1 in 0..nsh {
        for s2 in 0..=s1 {
            for s3 in 0..=s1 {
                let s4max = if s3 == s1 { s2 } else { s3 };
                for s4 in 0..=s4max {
                    let s = [s1, s2, s3, s4];
                    if !s.iter().all(|&x| kern.covers_shell(x)) {
                        continue;
                    }
                    let l: i32 = s.iter().map(|&x| ls[x].l).sum();
                    if l <= 2 {
                        by_l[l as usize].push(s);
                    }
                }
            }
        }
    }
    let mut out = [0.0; 9];
    for (l, qs) in by_l.iter().enumerate() {
        let prim: usize = qs
            .iter()
            .map(|s| s.iter().map(|&x| ls[x].exponents.len()).product::<usize>())
            .sum();
        let t0 = Instant::now();
        let mut acc = 0.0;
        for s in qs {
            if let Eval::Done(n) = kern.eval(*s, &mut out) {
                acc += out[..n].iter().sum::<f64>();
            }
        }
        let tk = t0.elapsed().as_secs_f64();
        let t0 = Instant::now();
        let mut acc2 = 0.0;
        for s in qs {
            if let Some(q) = eng.compute_quartet(&prep, s[0], s[1], s[2], s[3]) {
                acc2 += q.iter().sum::<f64>();
            }
        }
        let tl = t0.elapsed().as_secs_f64();
        let nq = qs.len() as f64;
        println!(
            "L={l}: {} quartets, {:.1} prim-q/quartet | kernel {:.1} ns/q {:.2} ns/prim-q | libint {:.1} ns/q {:.2} ns/prim-q | speedup {:.2} | sums {:.6e} {:.6e}",
            qs.len(),
            prim as f64 / nq,
            tk * 1e9 / nq,
            tk * 1e9 / prim as f64,
            tl * 1e9 / nq,
            tl * 1e9 / prim as f64,
            tl / tk,
            acc,
            acc2
        );
    }
}
