//! The rayon granularity gates (`src/granularity.rs`) change only where a
//! region runs, never its arithmetic: every gated kernel gives the same bits
//! serially, in parallel at several thread counts, and under the measured
//! thresholds, on active spaces whose region sizes fall on both sides of
//! each threshold.
//!
//! One `#[test]` in its own binary: the schedule override is process-wide.
//! The test also checks it reached both sides of every threshold
//! (`decision_counts`), so a threshold that moves out of the cases' range
//! fails it instead of turning it vacuous.

use ferric_ci::davidson::davidson_lowest;
use ferric_ci::granularity::{decision_counts, set_schedule, Schedule};
use ferric_ci::hamiltonian::DeterminantSpace;
use ferric_ci::integrals::ActiveSpaceIntegrals;
use ferric_ci::nevpt2::{einsum, sc_nevpt2, Nevpt2Config, Nevpt2Reference};
use ferric_ci::rdm::spin_summed_rdms;
use ferric_ci::rdm3::nevpt_rdms;
use ferric_ci::sigma::DirectSigma;
use ferric_ci::strings::enumerate_strings;
use ferric_ci::{run_casscf, CasScfConfig};
use ndarray::{Array2, ArrayD, IxDyn};

mod casscf_common;
use casscf_common::{molecule_text, setup_text};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    }
}

/// Real integrals with the 8-fold symmetry: `(pq|rs)` from the canonical
/// pair-of-pairs index, `h` symmetric.
fn random_integrals(n: usize, seed: u64) -> ActiveSpaceIntegrals {
    let mut rng = Rng(seed);
    let mut h = Array2::<f64>::zeros((n, n));
    for p in 0..n {
        for q in 0..=p {
            let v = rng.next();
            h[(p, q)] = v;
            h[(q, p)] = v;
        }
    }
    let pair = |p: usize, q: usize| p.max(q) * (p.max(q) + 1) / 2 + p.min(q);
    let npair = n * (n + 1) / 2;
    let vals: Vec<f64> = (0..npair * (npair + 1) / 2).map(|_| rng.next()).collect();
    let mut eri = vec![0.0; n.pow(4)];
    for p in 0..n {
        for q in 0..n {
            for r in 0..n {
                for s in 0..n {
                    eri[((p * n + q) * n + r) * n + s] = vals[pair(pair(p, q), pair(r, s))];
                }
            }
        }
    }
    ActiveSpaceIntegrals {
        n_active: n,
        h,
        eri,
        e_core: 0.25,
    }
}

fn bits(v: impl IntoIterator<Item = f64>) -> Vec<u64> {
    v.into_iter().map(f64::to_bits).collect()
}

/// How much of [`kernels`] to run on one space.
#[derive(Clone, Copy, PartialEq, PartialOrd)]
enum Depth {
    Sigma,
    Rdm,
    Rdm3,
}

/// The gated kernels on one random active space, as bit patterns.
fn kernels(n: usize, na: usize, nb: usize, depth: Depth) -> Vec<Vec<u64>> {
    let ints = random_integrals(n, 0x9E37_79B9 ^ (n * 131 + na * 17 + nb) as u64);
    let space = DeterminantSpace {
        alpha_strings: enumerate_strings(n, na),
        beta_strings: enumerate_strings(n, nb),
    };
    let ndet = space.alpha_strings.len() * space.beta_strings.len();
    let mut rng = Rng(7 + ndet as u64);
    let mut c: Vec<f64> = (0..ndet).map(|_| rng.next()).collect();
    let norm = c.iter().map(|x| x * x).sum::<f64>().sqrt();
    c.iter_mut().for_each(|x| *x /= norm);
    let direct = DirectSigma::new(&ints, &space);
    let mut out = vec![bits(direct.apply(&c))];
    if depth == Depth::Sigma {
        return out;
    }
    let rdms = spin_summed_rdms(&direct, &c).unwrap();
    out.push(bits(rdms.dm1.iter().copied()));
    out.push(bits(rdms.dm2.iter().copied()));
    if depth == Depth::Rdm3 {
        let r3 = nevpt_rdms(&ints, (na, nb), &c, None).unwrap();
        out.push(bits(r3.dm3.iter().copied()));
        out.push(bits(r3.f3ca.iter().copied()));
        out.push(bits(r3.f3ac.iter().copied()));
    }
    out
}

/// Davidson on `H = diag + 0.01 u uᵀ` (`u` dense and random) of dimension
/// `dim`, a few iterations (subspace collapse included). The rank-one term
/// makes every H-image dense, so the vector reductions add nonzero partials
/// from every chunk.
fn davidson(dim: usize) -> Vec<Vec<u64>> {
    let diag: Vec<f64> = (0..dim)
        .map(|i| (i % 97) as f64 + 1e-3 * i as f64)
        .collect();
    let mut rng = Rng(0xD1B5_4A32 ^ dim as u64);
    let u: Vec<f64> = (0..dim).map(|_| rng.next()).collect();
    let mv = |x: &[f64]| -> Vec<f64> {
        let ux: f64 = u.iter().zip(x).map(|(a, b)| a * b).sum();
        (0..dim)
            .map(|i| diag[i] * x[i] + 0.01 * ux * u[i])
            .collect()
    };
    let r = davidson_lowest(dim, mv, &diag, 1e-14, 3, 6).unwrap();
    vec![bits([r.eigenvalue]), bits(r.eigenvector)]
}

/// The NEVPT2 einsum on operands of `n` per axis.
fn einsums(n: usize) -> Vec<Vec<u64>> {
    let mut rng = Rng(11 + n as u64);
    let mut t = |shape: &[usize]| {
        let len = shape.iter().product();
        ArrayD::from_shape_vec(IxDyn(shape), (0..len).map(|_| rng.next()).collect()).unwrap()
    };
    let a = t(&[n, n, n, n]);
    let b = t(&[n, n]);
    let r = einsum("pqrs,qr->ps", &[&a, &b]).unwrap();
    vec![bits(r.iter().copied())]
}

/// CASSCF + SC-NEVPT2 on water end to end (dense J/K, the ppaa/papa
/// transform permutes, the orbital Hessian's BLAS gate).
fn water(basis: &str, n_active: usize, n_el: usize) -> Vec<Vec<u64>> {
    let (mol, prep, rhf) = setup_text(&molecule_text("water.xyz"), basis);
    let cfg = CasScfConfig {
        n_active,
        n_elec_active: (n_el / 2, n_el / 2),
        n_core: (10 - n_el) / 2,
        canonicalize: true,
        ..Default::default()
    };
    let cas = run_casscf(&mol, &prep, &rhf, &cfg).unwrap();
    assert!(cas.converged, "{basis}: CASSCF did not converge");
    let reference = Nevpt2Reference::from_casscf(&cas, &cfg).unwrap();
    let r = sc_nevpt2(&mol, &prep, &reference, &Nevpt2Config::default()).unwrap();
    vec![
        bits([cas.e_total, cas.grad_norm]),
        bits(cas.mo_coeff.iter().copied()),
        bits(cas.ci_vector.iter().copied()),
        bits(r.energies.to_array()),
    ]
}

/// Everything, as bit patterns.
fn all() -> Vec<Vec<u64>> {
    let mut out = Vec::new();
    // ndet 36 .. 152460: every sigma and RDM region below and above its
    // threshold ((11,5,4) for the σ3 gather, (7,3,3) for the 3-RDM blocks).
    for (n, na, nb, depth) in [
        (4, 2, 2, Depth::Rdm3),
        (6, 3, 3, Depth::Rdm3),
        (7, 3, 3, Depth::Rdm3),
        (8, 4, 4, Depth::Rdm),
        (10, 5, 5, Depth::Rdm),
        (11, 5, 4, Depth::Sigma),
    ] {
        out.extend(kernels(n, na, nb, depth));
    }
    // Davidson vectors below and above ferric-solve's serial cut.
    for dim in [3000, 12_000, 120_000] {
        out.extend(davidson(dim));
    }
    for n in [4, 10, 20] {
        out.extend(einsums(n));
    }
    out.extend(water("6-31g", 4, 4));
    out.extend(water("cc-pvdz", 6, 6));
    out
}

fn under(s: Schedule, threads: Option<usize>) -> Vec<Vec<u64>> {
    set_schedule(s);
    let r = match threads {
        None => all(),
        Some(t) => rayon::ThreadPoolBuilder::new()
            .num_threads(t)
            .build()
            .unwrap()
            .install(all),
    };
    set_schedule(Schedule::Auto);
    r
}

#[test]
fn every_schedule_gives_the_same_bits() {
    // The schedule before the gates: every region parallel, every raise taken.
    let reference = under(Schedule::Parallel, None);
    let before = decision_counts();
    let auto = under(Schedule::Auto, None);
    let after = decision_counts();
    for (name, schedule, got) in [
        ("auto", "global pool", &auto),
        ("serial", "global pool", &under(Schedule::Serial, None)),
        ("parallel", "1 thread", &under(Schedule::Parallel, Some(1))),
        ("parallel", "3 threads", &under(Schedule::Parallel, Some(3))),
        ("auto", "3 threads", &under(Schedule::Auto, Some(3))),
    ] {
        assert_eq!(got.len(), reference.len());
        for (k, (g, r)) in got.iter().zip(&reference).enumerate() {
            assert!(
                g == r,
                "{name} schedule on {schedule}: output block {k} differs from the parallel one"
            );
        }
    }
    // The auto pass ran each gated kind on both sides of its threshold.
    for ((name, s0, p0), (_, s1, p1)) in before.iter().zip(&after) {
        let (serial, parallel) = (s1 - s0, p1 - p0);
        eprintln!("{name}: auto ran {serial} serial, {parallel} parallel");
        if *name == "blas_raise" {
            // Water's orbital Hessian is below OpenBLAS's threading size,
            // and above it the gate is the unchanged raise.
            assert!(serial > 0, "{name}: no run below the threshold");
        } else {
            assert!(
                serial > 0 && parallel > 0,
                "{name}: auto took one side only ({serial} serial, {parallel} parallel)"
            );
        }
    }
}
