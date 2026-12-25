//! Canonical orbitals of one Fock block, with degenerate groups oriented by
//! the molecule.
//!
//! The eigenvectors of a Fock block are not unique inside a group of
//! degenerate orbitals: the eigensolver returns whichever rotation the last
//! bits of the matrix select, and those follow the BLAS thread count. An
//! energy that is not invariant to the rotation then has no definite value.
//! Strongly contracted NEVPT2 is one: a label `(r, s)` contracts the
//! perturbers of one orbital pair, so N2's `Srs` moves by 1.8e-7 Ha when one
//! virtual pi pair turns against the other
//! (`book/src/17-multireference/06-nevpt2.md#nevpt2-method`).
//!
//! [`BlockCanonicalizer`] fixes the rotation as the limit `x -> 0` of the
//! eigenvectors of `F + x W`. By degenerate perturbation theory these are the
//! eigenvectors of `F`, turned inside each degenerate group so that `W` is
//! diagonal there. `W` is the attraction by six point charges, a pair on each
//! axis of the molecule's own frame ([`molecular_frame`]) with a different
//! strength per axis. It has the symmetry of the molecule's Abelian subgroup,
//! so the orbitals are the symmetry-adapted ones that a program working in
//! that subgroup uses: the two pi pairs of N2 become `(x, y)` and `(x, y)`.
//! `W` does not enter the energy or the orbital energies.
//!
//! The order inside a group is that of `W`, too. It does not follow the
//! eigenvalues of `F`, whose differences there are noise.
//!
//! Orbitals outside a degenerate group are the plain eigenvectors.

use ferric_core::external_potential::{ExternalPotential, PointCharge};
use ferric_core::linalg::{eigh_dc, Uplo};
use ferric_core::mol::Molecule;
use ferric_core::symmetry::{detect, DEFAULT_SYMMETRY_TOL};
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::oneelectron::{nuclear, nuclear_with_external};
use ndarray::{s, Array2, ArrayView2};
use std::cell::OnceCell;

/// Neighbouring eigenvalues of a Fock block closer than this (Ha) belong to
/// one degenerate group. Exact degeneracies are split by the rounding of `F`
/// and the convergence of the CASSCF orbitals, both far below it; above it
/// that noise `d` turns an eigenvector by at most `d / DEGENERATE_TOL`.
pub const DEGENERATE_TOL: f64 = 1e-6;

/// Charges on the frame's x, y and z axes, distinct and with a nonzero
/// component in every multipole that couples an orbital to itself.
const AXIS_CHARGES: [f64; 3] = [1.0, 2.0, 4.0];

type V3 = [f64; 3];

fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// `v` without its components along the unit vectors `axes`.
fn reject(v: V3, axes: &[V3]) -> V3 {
    axes.iter().fold(v, |v, a| {
        let d = dot(v, *a);
        [v[0] - d * a[0], v[1] - d * a[1], v[2] - d * a[2]]
    })
}

/// The unit direction from the origin to an atom, perpendicular to `axes`: the
/// first atom in input order whose perpendicular distance is the largest one
/// (within the symmetry tolerance). `None` if every atom lies in their span.
fn atom_direction(pts: &[V3], axes: &[V3]) -> Option<V3> {
    let perp: Vec<V3> = pts.iter().map(|p| reject(*p, axes)).collect();
    let far = perp.iter().map(|p| dot(*p, *p).sqrt()).fold(0.0, f64::max);
    if far <= DEFAULT_SYMMETRY_TOL {
        return None;
    }
    let first = perp
        .iter()
        .find(|p| dot(**p, **p).sqrt() >= far - 2.0 * DEFAULT_SYMMETRY_TOL)?;
    let n = dot(*first, *first).sqrt();
    Some(first.map(|x| x / n))
}

/// Swap the first two of three `axes` if that makes the charge-weighted
/// `sum x^2 y^4 + y^2 z^4 + z^2 x^4` larger. An icosahedral or tetrahedral
/// rotation group turns the axes into each other cyclically only, and has
/// degenerate orbitals that all three Abelian labels leave together, so there
/// the two cyclic orders orient them differently.
fn cyclic_order(mol: &Molecule, pts: &[V3], axes: &mut [V3]) {
    let (mut forward, mut backward, mut size) = (0.0, 0.0, 0.0);
    for (a, p) in mol.atoms.iter().zip(pts) {
        let [x, y, z] = [0, 1, 2].map(|k| dot(axes[k], *p).powi(2));
        let q = f64::from(a.z);
        forward += q * (x * y * y + y * z * z + z * x * x);
        backward += q * (x * x * y + y * y * z + z * z * x);
        size += q * (x + y + z).powi(3);
    }
    if backward - forward > 1e-6 * size {
        axes.swap(0, 1);
    }
}

/// Origin (centre of nuclear charge) and orthonormal axes, one per row, that
/// turn with the molecule.
///
/// The axes are those of the largest Abelian point group where it has three
/// (D2, D2h, C2v) and its one axis where it has one (C2, C2h, Cs); the
/// remaining axes point at atoms. Where the molecule has several kinds of such
/// axes, [`detect`] chooses by the geometry, and `cyclic_order` does the same
/// for the order of three. In a linear molecule or an atom the axes
/// that no atom fixes are arbitrary, and equivalent by symmetry.
pub fn molecular_frame(mol: &Molecule) -> (V3, [V3; 3]) {
    let mut origin = [0.0; 3];
    let total: f64 = mol.atoms.iter().map(|a| a.z as f64).sum();
    for a in &mol.atoms {
        for (o, x) in origin.iter_mut().zip([a.x, a.y, a.zpos]) {
            *o += a.z as f64 * x / total.max(1.0);
        }
    }
    let pts: Vec<V3> = mol
        .atoms
        .iter()
        .map(|a| [a.x - origin[0], a.y - origin[1], a.zpos - origin[2]])
        .collect();
    // A geometry the detection refuses (atoms on top of each other) has no
    // group to follow: its axes come from the atoms alone.
    let mut axes: Vec<V3> = match detect(mol, DEFAULT_SYMMETRY_TOL) {
        Ok(d) => {
            // Axes that carry a C2 rotation or a mirror normal.
            let fixed = |x: usize| d.ops.contains(&(3 - x)) || d.ops.contains(&(7 - x));
            (0..3)
                .filter(|&x| fixed(x))
                .map(|x| d.rotation[x])
                .collect()
        }
        Err(_) => Vec::new(),
    };
    if axes.len() == 3 {
        cyclic_order(mol, &pts, &mut axes);
    }
    while axes.len() < 3 {
        let next = atom_direction(&pts, &axes).unwrap_or_else(|| {
            // The Cartesian direction with the largest perpendicular part.
            let unit = |k: usize| std::array::from_fn(|i| if i == k { 1.0 } else { 0.0 });
            let perp = [0, 1, 2].map(|k| reject(unit(k), &axes));
            let n = perp.map(|p| dot(p, p));
            let k = (0..3).fold(0, |b, k| if n[k] > n[b] + 1e-6 { k } else { b });
            perp[k].map(|x| x / n[k].sqrt())
        });
        axes.push(next);
    }
    (origin, [axes[0], axes[1], axes[2]])
}

/// `W` in the AO basis: the attraction by the six charges of
/// [`molecular_frame`], placed 2 Bohr outside the farthest atom.
fn orienting_potential(mol: &Molecule, prep: &PreparedBasis) -> Array2<f64> {
    let (o, axes) = molecular_frame(mol);
    let reach = mol
        .atoms
        .iter()
        .map(|a| {
            let d = [a.x - o[0], a.y - o[1], a.zpos - o[2]];
            dot(d, d).sqrt()
        })
        .fold(2.0, |m, d| f64::max(m, d + 2.0));
    let mut ext = ExternalPotential::default();
    for (q, a) in AXIS_CHARGES.into_iter().zip(axes) {
        for d in [reach, -reach] {
            ext.point_charges.push(PointCharge {
                q,
                x: o[0] + d * a[0],
                y: o[1] + d * a[1],
                z: o[2] + d * a[2],
            });
        }
    }
    nuclear_with_external(prep, &ext) - nuclear(prep)
}

/// Eigenvalues (ascending) and eigenvectors of `(m + mᵀ)/2`.
pub(crate) fn eigh(m: &Array2<f64>) -> Result<(Vec<f64>, Array2<f64>), FerricError> {
    let sym = 0.5 * (m + &m.t());
    eigh_dc(&sym, Uplo::Lower)
}

/// Canonical orbitals of Fock blocks of one molecule and basis.
pub struct BlockCanonicalizer<'a> {
    mol: &'a Molecule,
    prep: &'a PreparedBasis,
    /// `W`, built when the first degenerate group is met.
    w: OnceCell<Array2<f64>>,
}

impl<'a> BlockCanonicalizer<'a> {
    /// For orbitals over the basis `prep` of `mol`.
    pub fn new(mol: &'a Molecule, prep: &'a PreparedBasis) -> Self {
        BlockCanonicalizer {
            mol,
            prep,
            w: OnceCell::new(),
        }
    }

    /// The rotation `U` that makes `f_block`, the Fock matrix over the
    /// orbitals `c_block` (`nbas x n`), diagonal: eigenvectors in ascending
    /// order of eigenvalue, each degenerate group ([`DEGENERATE_TOL`])
    /// oriented as the module documentation says. Column signs are the
    /// eigensolver's.
    pub fn rotation(
        &self,
        f_block: ArrayView2<'_, f64>,
        c_block: ArrayView2<'_, f64>,
    ) -> Result<Array2<f64>, FerricError> {
        let (e, mut u) = eigh(&f_block.to_owned())?;
        let mut lo = 0;
        while lo < e.len() {
            let mut hi = lo + 1;
            while hi < e.len() && e[hi] - e[hi - 1] < DEGENERATE_TOL {
                hi += 1;
            }
            if hi - lo > 1 {
                let w = self
                    .w
                    .get_or_init(|| orienting_potential(self.mol, self.prep));
                let ug = u.slice(s![.., lo..hi]).to_owned();
                let cg = c_block.dot(&ug);
                let (_, v) = eigh(&cg.t().dot(&w.dot(&cg)))?;
                u.slice_mut(s![.., lo..hi]).assign(&ug.dot(&v));
            }
            lo = hi;
        }
        Ok(u)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The frame turns with the molecule: its axes seen from the atoms are
    /// the same up to sign after any rotation (C1, Cs, C2v and D2 cases). The
    /// three axes of methane's D2 subgroup are equivalent, so there their
    /// order is free.
    #[test]
    fn the_frame_turns_with_the_molecule() {
        let cases = [
            "4\n\nN 0 0 0\nH 0.9 0.1 0.2\nF -0.3 1.2 0.1\nCl 0.2 -0.4 1.7\n",
            "3\n\nO 0 0 0\nH 0.8 0.6 0\nF -0.9 0.7 0\n",
            "3\n\nO 0 0 0\nH 0.76 0.59 0\nH -0.76 0.59 0\n",
            "5\n\nC 0 0 0\nH 0.6 0.6 0.6\nH -0.6 -0.6 0.6\nH 0.6 -0.6 -0.6\nH -0.6 0.6 -0.6\n",
        ];
        let (s1, c1) = 0.7f64.sin_cos();
        let (s2, c2) = 1.1f64.sin_cos();
        // Rz(0.7) Rx(1.1).
        let r = [
            [c1, -s1 * c2, s1 * s2],
            [s1, c1 * c2, -c1 * s2],
            [0.0, s2, c2],
        ];
        for xyz in cases {
            let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
            let mut turned = mol.clone();
            for a in &mut turned.atoms {
                let p = [a.x, a.y, a.zpos];
                (a.x, a.y, a.zpos) = (dot(r[0], p), dot(r[1], p), dot(r[2], p));
            }
            let (_, f0) = molecular_frame(&mol);
            let (_, f1) = molecular_frame(&turned);
            for k in 0..3 {
                assert!((dot(f0[k], f0[(k + 1) % 3])).abs() < 1e-12);
                let want = [dot(r[0], f0[k]), dot(r[1], f0[k]), dot(r[2], f0[k])];
                let c = (0..3)
                    .filter(|&j| j == k || mol.atoms.len() == 5)
                    .map(|j| dot(want, f1[j]).abs())
                    .fold(0.0, f64::max);
                assert!((c - 1.0).abs() < 1e-7, "{xyz} axis {k}: |cos| = {c}");
            }
        }
    }

    /// Three axes keep their order, up to a turn, in an icosahedral molecule,
    /// whose symmetry holds the cyclic orders only.
    #[test]
    fn the_cyclic_order_of_an_icosahedron_is_fixed() {
        let g = 0.5 * (1.0 + 5.0f64.sqrt());
        let vertices = |swap: bool| {
            let mut xyz = String::from("12\n\n");
            for (a, b) in [(1.0, g), (1.0, -g), (-1.0, g), (-1.0, -g)] {
                for k in 0..3 {
                    let mut p = [0.0; 3];
                    (p[(k + 1) % 3], p[(k + 2) % 3]) = (a, b);
                    if swap {
                        p.swap(0, 1);
                    }
                    xyz += &format!("B {} {} {}\n", p[0], p[1], p[2]);
                }
            }
            Molecule::parse_xyz(&xyz, 0, 1).unwrap()
        };
        for swap in [false, true] {
            let mol = vertices(swap);
            let (_, f) = molecular_frame(&mol);
            for a in &mol.atoms {
                let p = f.map(|v| dot(v, [a.x, a.y, a.zpos]).abs());
                let zero = (0..3).find(|&k| p[k] < 1e-6).expect("on a frame plane");
                assert!(
                    p[(zero + 1) % 3] < p[(zero + 2) % 3],
                    "swapped input axes {swap}: {p:?}"
                );
            }
        }
    }
}
