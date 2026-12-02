//! Shared fixtures of `pccd.rs` and `validation_pccd.rs`: molecules built from
//! text (no files), the exact-J/K RHF start, a naive four-index MO transform
//! (the oracle for the O(n nbas^4) one in `ferric_ci::pccd`), the DOCI
//! Hamiltonian from ferric's own Slater-Condon elements, and a determinant-
//! space `exp(T)` for the pair operators.
#![allow(dead_code)]

use ferric_ci::hamiltonian::general_element;
use ferric_ci::integrals::ActiveSpaceIntegrals;
use ferric_ci::pccd::AoIntegrals;
use ferric_ci::strings::enumerate_strings;
use ferric_ci::{run_cas_ci, CasCiConfig};
use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::ScfResult;
use ndarray::Array2;

pub struct System {
    pub mol: Molecule,
    pub prep: PreparedBasis,
    pub rhf: ScfResult,
    pub ao: AoIntegrals,
    pub no: usize,
}

pub fn system(xyz: &str, charge: i32, basis_name: &str) -> System {
    let mol = Molecule::parse_xyz(xyz, charge, 1).unwrap();
    let prep = PreparedBasis::new(&mol, &basis::bundled(basis_name).unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let cfg = RhfConfig::default()
        .with_max_iter(300)
        .with_energy_conv(1e-12)
        .with_density_conv(1e-10);
    let rhf = solve_rhf(&ParallelContext::default(), &mol, &prep, op, &bounds, &cfg)
        .unwrap_or_else(|e| panic!("RHF failed: {e:?}"));
    assert!(rhf.converged, "RHF did not converge");
    let ao = AoIntegrals::build(&mol, &prep, None).unwrap();
    let no = mol.nelec() as usize / 2;
    System {
        mol,
        prep,
        rhf,
        ao,
        no,
    }
}

/// Linear H_n chain, `r` Angstrom spacing.
pub fn h_chain(n: usize, r: f64) -> String {
    let mut s = format!("{n}\nH{n}\n");
    for k in 0..n {
        s.push_str(&format!("H 0.0 0.0 {:.10}\n", k as f64 * r));
    }
    s
}

pub fn diatomic(a: &str, b: &str, r: f64) -> String {
    format!("2\n{a}{b}\n{a} 0.0 0.0 0.0\n{b} 0.0 0.0 {r:.10}\n")
}

/// Naive MO transform of every integral, into ferric's active-space layout.
pub fn mo_integrals(ao: &AoIntegrals, c: &Array2<f64>) -> ActiveSpaceIntegrals {
    let nb = ao.nbas();
    let n = c.ncols();
    let quarter = |x: &[f64]| -> Vec<f64> {
        let rest = x.len() / nb;
        let mut out = vec![0.0; rest * n];
        for m in 0..nb {
            for r in 0..rest {
                let v = x[m * rest + r];
                for p in 0..n {
                    out[r * n + p] += v * c[(m, p)];
                }
            }
        }
        out
    };
    // Each pass contracts the first index and appends the new one last, so
    // after four passes the order is (p q r s) again.
    let mut x = ao.eri().to_vec();
    for k in 0..4 {
        x = quarter(&x);
        let _ = k;
    }
    ActiveSpaceIntegrals {
        n_active: n,
        h: c.t().dot(ao.h()).dot(c),
        eri: x,
        e_core: ao.e_nuc(),
    }
}

/// DOCI Hamiltonian from ferric's Slater-Condon `general_element` on the
/// seniority-zero determinants (alpha string = beta string = configuration).
pub fn doci_oracle(ints: &ActiveSpaceIntegrals, no: usize) -> (Vec<u64>, Array2<f64>) {
    let configs = enumerate_strings(ints.n_active, no);
    let d = configs.len();
    let mut h = Array2::<f64>::zeros((d, d));
    for (x, &s) in configs.iter().enumerate() {
        for (y, &s2) in configs.iter().enumerate() {
            h[(x, y)] =
                general_element(ints, s, s, s2, s2) + if x == y { ints.e_core } else { 0.0 };
        }
    }
    (configs, h)
}

/// `T |S>` for `T = sum t_ia P_a^+ P_i` in the pair-configuration basis.
pub fn t_matrix(configs: &[u64], no: usize, t: &Array2<f64>) -> Array2<f64> {
    let d = configs.len();
    let idx: std::collections::HashMap<u64, usize> =
        configs.iter().enumerate().map(|(i, &s)| (s, i)).collect();
    let mut m = Array2::<f64>::zeros((d, d));
    for (x, &s) in configs.iter().enumerate() {
        for i in 0..no {
            if s >> i & 1 == 0 {
                continue;
            }
            for a in 0..t.ncols() {
                let pa = no + a;
                if s >> pa & 1 == 1 {
                    continue;
                }
                let s2 = (s & !(1u64 << i)) | (1u64 << pa);
                m[(idx[&s2], x)] += t[(i, a)];
            }
        }
    }
    m
}

/// `exp(M) v` for a nilpotent `M` (the series ends).
pub fn exp_apply(m: &Array2<f64>, v: &ndarray::Array1<f64>) -> ndarray::Array1<f64> {
    let mut out = v.clone();
    let mut term = v.clone();
    for k in 1..64 {
        term = m.dot(&term) / k as f64;
        if term.iter().all(|x| x.abs() < 1e-300) {
            break;
        }
        out += &term;
    }
    out
}

/// FCI energy of the closed-shell system at its RHF orbitals.
pub fn fci_energy(sys: &System) -> f64 {
    fci_energy_at(sys, 1e-11)
}

/// [`fci_energy`] with an explicit Davidson threshold (the 63504-determinant H10
/// space does not reach 1e-11 at stretched geometries; 1e-8 is energy-exact to
/// well below the mEh scale the validation compares at).
pub fn fci_energy_at(sys: &System, conv_thresh: f64) -> f64 {
    let nmo = sys.rhf.mos_r().ncols();
    let r = run_cas_ci(
        &sys.mol,
        &sys.prep,
        &sys.rhf,
        CasCiConfig {
            n_active: nmo,
            n_elec_active: (sys.no, sys.no),
            active_start: 0,
            conv_thresh,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(r.converged, "FCI did not converge");
    r.e_total
}

/// Deterministic pseudo-random numbers in [-1, 1).
pub struct Lcg(pub u64);
impl Lcg {
    pub fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }
}

pub fn maxabs<'a>(it: impl IntoIterator<Item = &'a f64>) -> f64 {
    it.into_iter().fold(0.0f64, |m, x| m.max(x.abs()))
}
