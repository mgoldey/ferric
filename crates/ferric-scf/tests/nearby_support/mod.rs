//! Water chains, model density factors and nearby-aux builders for the tests of
//! `ferric_scf::df_k_nearby`.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::df_k_nearby::NearbyK;
use ndarray::Array2;

pub const AUX: &str = "def2-universal-jkfit";
pub const SPACING: f64 = 2.85;

pub fn waters(at: impl Iterator<Item = [f64; 3]>) -> String {
    let atoms: Vec<String> = at
        .map(|[x, y, z]| {
            format!(
                "O {x:.6} {y:.6} {z:.6}\nH {:.6} {y:.6} {z:.6}\nH {:.6} {:.6} {z:.6}\n",
                x + 0.9572,
                x - 0.239987,
                y + 0.926627
            )
        })
        .collect();
    format!("{}\n\n{}", 3 * atoms.len(), atoms.concat())
}

pub fn chain(nw: usize) -> String {
    waters((0..nw).map(|k| [SPACING * k as f64, 0.0, 0.0]))
}

pub struct System {
    pub obs: PreparedBasis,
    pub dfbs: PreparedBasis,
}

pub fn system(xyz: &str) -> System {
    system_of(xyz, 1)
}

pub fn system_of(xyz: &str, multiplicity: usize) -> System {
    let mol = Molecule::parse_xyz(xyz, 0, multiplicity as _).unwrap();
    System {
        obs: PreparedBasis::new(&mol, &basis::bundled("def2-svp").unwrap()).unwrap(),
        dfbs: PreparedBasis::new(&mol, &basis::bundled(AUX).unwrap()).unwrap(),
    }
}

pub fn nearby(s: &System, tol: f64, budget: usize) -> NearbyK {
    NearbyK::new(Operator::coulomb(), &s.obs, &s.dfbs, 0.0, tol, budget).unwrap()
}

/// K of the `builds`-th build (the radius settles over the first ones).
pub fn nearby_k(k: &mut NearbyK, c: &Array2<f64>, builds: usize) -> Array2<f64> {
    let mut out = Array2::zeros((k.nao(), k.nao()));
    for _ in 0..builds {
        k.build_k_occ(c, &mut out).unwrap();
    }
    out
}

/// A factor of `m` columns, column `j` decaying over `width` functions from
/// its centre: the shape of a local density factor, of any sign.
pub fn banded_factor(n: usize, m: usize, width: f64) -> Array2<f64> {
    Array2::from_shape_fn((n, m), |(i, j)| {
        let d = (i as f64 - ((j * n) / m) as f64).abs() / width;
        (((i * 7 + j * 13 + 3) % 17) as f64 / 17.0 - 0.45) * (-d).exp() * 0.5
    })
}

pub fn max_abs(a: &Array2<f64>) -> f64 {
    a.iter().fold(0.0f64, |m, v| m.max(v.abs()))
}
