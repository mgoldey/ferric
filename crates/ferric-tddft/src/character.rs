//! State character of the roots: the particle-hole amplitudes `X` and `Y`,
//! the dominant `i → a` pairs of each root, and the atom-resolved hole and
//! particle weights.
//!
//! The weight of the pair `(i, a)` in root `n` is `X_ia² − Y_ia²`, with the
//! Casida normalization `|X|² − |Y|² = 1` (TDA: `Y = 0`, `|X| = 1`), so the
//! weights of a root sum to 1. On a restricted reference the amplitudes are
//! the spin-adapted ones (singlet or triplet); on an unrestricted reference
//! the space is the α pairs followed by the β pairs and each pair carries its
//! spin.
//!
//! The MO indices of a dominant pair say nothing about *where* the root
//! sits without the orbitals themselves. [`AtomPartitioner`] answers that
//! question from the same amplitudes: it contracts them into the root's
//! one-particle hole and particle density matrices and divides each over the
//! atoms by Mulliken or Löwdin population analysis.

use ferric_core::linalg::symmetric_sqrt;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ndarray::{Array2, Axis};

/// The spin of a particle-hole pair on an unrestricted reference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PairSpin {
    /// An α → α excitation.
    Alpha,
    /// A β → β excitation.
    Beta,
}

impl PairSpin {
    /// `"alpha"` or `"beta"`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Alpha => "alpha",
            Self::Beta => "beta",
        }
    }
}

/// One `i → a` pair of a root.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Excitation {
    /// `None` on a restricted reference.
    pub spin: Option<PairSpin>,
    /// Occupied MO index (0-based, in the reference's MO order).
    pub occ: usize,
    /// Virtual MO index (0-based, absolute: `nocc + a`).
    pub vir: usize,
    /// `X_ia² − Y_ia²`.
    pub weight: f64,
}

/// The amplitudes of the returned roots.
#[derive(Debug, Clone)]
pub struct RootAmplitudes {
    /// `(nocc, nvir)` of each spin block: one block on a restricted
    /// reference, `[α, β]` on an unrestricted one.
    pub spaces: Vec<(usize, usize)>,
    /// `X`, `(dim, n_roots)`, rows `ia = i·nvir + a` per spin block in turn.
    pub x: Array2<f64>,
    /// `Y`, same layout; `None` for TDA.
    pub y: Option<Array2<f64>>,
}

impl RootAmplitudes {
    /// From the solver's `X+Y` columns and, for Casida, `X−Y`.
    pub(crate) fn from_solver(
        spaces: Vec<(usize, usize)>,
        xpy: &Array2<f64>,
        xmy: Option<&Array2<f64>>,
    ) -> Self {
        match xmy {
            None => Self {
                spaces,
                x: xpy.clone(),
                y: None,
            },
            Some(m) => Self {
                spaces,
                x: 0.5 * (xpy + m),
                y: Some(0.5 * (xpy - m)),
            },
        }
    }

    /// `X_ia² − Y_ia²` of root `n`, in the row layout of [`Self::x`].
    pub fn weights(&self, n: usize) -> Vec<f64> {
        let x = self.x.index_axis(Axis(1), n);
        match &self.y {
            None => x.iter().map(|v| v * v).collect(),
            Some(y) => x
                .iter()
                .zip(y.index_axis(Axis(1), n))
                .map(|(a, b)| a * a - b * b)
                .collect(),
        }
    }

    /// The pairs of root `n` with weight above `min_weight`, largest first,
    /// at most `max_pairs` of them.
    pub fn dominant_pairs(&self, n: usize, max_pairs: usize, min_weight: f64) -> Vec<Excitation> {
        let w = self.weights(n);
        let unrestricted = self.spaces.len() > 1;
        let mut out = Vec::new();
        let mut off = 0;
        for (s, &(nocc, nvir)) in self.spaces.iter().enumerate() {
            for ia in 0..nocc * nvir {
                let weight = w[off + ia];
                if weight > min_weight {
                    out.push(Excitation {
                        spin: unrestricted.then_some(if s == 0 {
                            PairSpin::Alpha
                        } else {
                            PairSpin::Beta
                        }),
                        occ: ia / nvir,
                        vir: nocc + ia % nvir,
                        weight,
                    });
                }
            }
            off += nocc * nvir;
        }
        out.sort_by(|a, b| b.weight.total_cmp(&a.weight));
        out.truncate(max_pairs);
        out
    }
}

/// Which population analysis divides a root's hole and particle densities
/// among the atoms.
///
/// Both choices are arbitrary in the same way every population analysis is:
/// an atom owns no part of a molecular orbital, so the split is a convention,
/// not an observable. They sum to 1 over the atoms either way (see
/// [`AtomPartitioner::characters`]), and they differ by how an AO overlap
/// density is shared between its two centres.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AtomPartition {
    /// `Σ_{μ∈A} (D S)_{μμ}`: the overlap population of a pair of AOs is split
    /// evenly between their centres, with no correction for basis-set size.
    /// The textbook analysis, and the cheapest (it needs `S`, nothing else).
    /// Known to misbehave with diffuse functions, where an individual atom's
    /// weight can come out negative.
    #[default]
    Mulliken,
    /// `Σ_{μ∈A} (S^{1/2} D S^{1/2})_{μμ}`: the density in the symmetrically
    /// orthogonalized AO basis. One `S^{1/2}` (an `nbasis³` eigendecomposition)
    /// more expensive than Mulliken, less basis-set-sensitive, and
    /// non-negative whenever `D` is positive semidefinite, which the TDA hole
    /// and particle matrices are.
    Lowdin,
}

impl AtomPartition {
    /// `"mulliken"` or `"lowdin"`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Mulliken => "mulliken",
            Self::Lowdin => "lowdin",
        }
    }

    /// Parse a user-facing name (case-insensitive).
    pub fn parse_config_str(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "mulliken" => Ok(Self::Mulliken),
            "lowdin" | "löwdin" => Ok(Self::Lowdin),
            other => Err(format!(
                "unknown atom partition '{other}'; expected \"mulliken\" or \"lowdin\""
            )),
        }
    }
}

/// Where one root sits: the share of its hole and of its particle density on
/// each atom, in the molecule's atom order.
///
/// Each vector sums to 1 ([`AtomPartitioner::characters`]), so a caller reads
/// "this root is 0.98 hole and 0.97 particle on atoms 0..30" without a second
/// SCF. A Mulliken entry can be slightly negative in a diffuse basis.
#[derive(Debug, Clone, PartialEq)]
pub struct AtomCharacter {
    /// Per-atom weight of the hole (the occupied orbitals the root empties).
    pub hole: Vec<f64>,
    /// Per-atom weight of the particle (the virtuals it fills).
    pub particle: Vec<f64>,
}

/// The atom-resolved character of every returned root under one population
/// analysis, in the root order of the energies.
///
/// Several of these come out of one response solve: the analyses share the
/// converged amplitudes, so a second scheme costs another partition pass and
/// no second solve (see [`crate::TddftConfig::atom_character`]).
#[derive(Debug, Clone, PartialEq)]
pub struct AtomCharacterSet {
    /// The analysis these weights come from.
    pub partition: AtomPartition,
    /// One entry per returned root.
    pub roots: Vec<AtomCharacter>,
}

impl AtomCharacter {
    /// Hole weight on `atoms` (indices outside the molecule are ignored).
    pub fn hole_on(&self, atoms: &[usize]) -> f64 {
        atoms.iter().filter_map(|&a| self.hole.get(a)).sum()
    }

    /// Particle weight on `atoms`.
    pub fn particle_on(&self, atoms: &[usize]) -> f64 {
        atoms.iter().filter_map(|&a| self.particle.get(a)).sum()
    }
}

/// AO → atom index, one entry per basis function.
pub fn ao_atoms(obs: &PreparedBasis) -> Vec<usize> {
    let mut out = Vec::with_capacity(obs.nbasis());
    for (&atom, &dim) in obs.shell_to_atom().iter().zip(obs.shell_dims()) {
        out.extend(std::iter::repeat_n(atom, dim));
    }
    out
}

/// The AO-side half of the atom-resolved character: the metric that defines
/// the partition and the AO → atom map. Build it once per run and call
/// [`Self::characters`] with the amplitudes.
#[derive(Debug, Clone)]
pub struct AtomPartitioner {
    partition: AtomPartition,
    /// `S` (Mulliken) or `S^{1/2}` (Löwdin).
    metric: Array2<f64>,
    ao_atoms: Vec<usize>,
    n_atoms: usize,
}

impl AtomPartitioner {
    /// From the AO overlap, the AO → atom map ([`ao_atoms`]) and the atom count.
    pub fn new(
        s: &Array2<f64>,
        ao_atoms: Vec<usize>,
        n_atoms: usize,
        partition: AtomPartition,
    ) -> Result<Self, FerricError> {
        if s.nrows() != ao_atoms.len() || s.ncols() != ao_atoms.len() {
            return Err(FerricError::General(format!(
                "atom character: overlap {:?} does not match {} basis functions",
                s.dim(),
                ao_atoms.len()
            )));
        }
        let metric = match partition {
            AtomPartition::Mulliken => s.clone(),
            AtomPartition::Lowdin => symmetric_sqrt(s)
                .map_err(|e| FerricError::General(format!("atom character: S^1/2: {e}")))?,
        };
        Ok(Self {
            partition,
            metric,
            ao_atoms,
            n_atoms,
        })
    }

    /// Which partition this one applies.
    pub fn partition(&self) -> AtomPartition {
        self.partition
    }

    /// The atom-resolved hole and particle weights of roots `0..n_roots`.
    ///
    /// `mos` gives `(C_occ, C_vir)` per spin block, in the block order of
    /// [`RootAmplitudes::spaces`]. For each root the amplitudes are contracted
    /// into the hole and particle one-particle matrices of that block,
    ///
    /// ```text
    ///   T^h_ij = Σ_a (X_ia X_ja − Y_ia Y_ja),   T^p_ab = Σ_i (X_ia X_ib − Y_ia Y_ib),
    /// ```
    ///
    /// whose traces are the pair weights `X_ia² − Y_ia²` summed over the block.
    /// Each is taken to the AO basis (`D = C T Cᵀ`) and partitioned, so the
    /// per-AO weight is `Σ_pq U_{μp} T_pq V_{μq}` with `U = C`, `V = S C`
    /// (Mulliken) or `U = V = S^{1/2} C` (Löwdin). Both give
    /// `Uᵀ V = Cᵀ S C = 1`, so summing over atoms returns `Tr T`, and summing
    /// over the spin blocks returns the root's total weight, 1.
    pub fn characters(
        &self,
        amp: &RootAmplitudes,
        mos: &[(&Array2<f64>, &Array2<f64>)],
        n_roots: usize,
    ) -> Result<Vec<AtomCharacter>, FerricError> {
        if mos.len() != amp.spaces.len() {
            return Err(FerricError::General(format!(
                "atom character: {} orbital blocks for {} amplitude blocks",
                mos.len(),
                amp.spaces.len()
            )));
        }
        // U and V per block and space, built once: the root loop only
        // contracts them with T.
        let mut frames = Vec::with_capacity(mos.len());
        for (b, &(c_occ, c_vir)) in mos.iter().enumerate() {
            let (nocc, nvir) = amp.spaces[b];
            if c_occ.ncols() != nocc || c_vir.ncols() != nvir {
                return Err(FerricError::General(format!(
                    "atom character: block {b} has {} occupied and {} virtual columns, \
                     amplitudes {nocc} and {nvir}",
                    c_occ.ncols(),
                    c_vir.ncols()
                )));
            }
            if c_occ.nrows() != self.ao_atoms.len() || c_vir.nrows() != self.ao_atoms.len() {
                return Err(FerricError::General(
                    "atom character: MO coefficients are not in the partitioner's AO basis"
                        .to_string(),
                ));
            }
            let (mo, mv) = (self.metric.dot(c_occ), self.metric.dot(c_vir));
            frames.push(match self.partition {
                AtomPartition::Mulliken => (c_occ.to_owned(), mo, c_vir.to_owned(), mv),
                AtomPartition::Lowdin => (mo.clone(), mo, mv.clone(), mv),
            });
        }
        let mut out = Vec::with_capacity(n_roots);
        for n in 0..n_roots {
            let mut hole = vec![0.0; self.n_atoms];
            let mut particle = vec![0.0; self.n_atoms];
            let mut off = 0;
            for (b, &(nocc, nvir)) in amp.spaces.iter().enumerate() {
                let x = Self::block(&amp.x, n, off, nocc, nvir);
                let y = amp.y.as_ref().map(|y| Self::block(y, n, off, nocc, nvir));
                // T^h = X Xᵀ − Y Yᵀ, T^p = Xᵀ X − Yᵀ Y.
                let mut t_hole = x.dot(&x.t());
                let mut t_part = x.t().dot(&x);
                if let Some(y) = y.as_ref() {
                    t_hole -= &y.dot(&y.t());
                    t_part -= &y.t().dot(y);
                }
                let (u_occ, v_occ, u_vir, v_vir) = &frames[b];
                self.accumulate(&mut hole, u_occ, &t_hole, v_occ);
                self.accumulate(&mut particle, u_vir, &t_part, v_vir);
                off += nocc * nvir;
            }
            out.push(AtomCharacter { hole, particle });
        }
        Ok(out)
    }

    /// Rows `off..off + nocc·nvir` of column `n`, as `(nocc, nvir)`.
    fn block(m: &Array2<f64>, n: usize, off: usize, nocc: usize, nvir: usize) -> Array2<f64> {
        Array2::from_shape_fn((nocc, nvir), |(i, a)| m[(off + i * nvir + a, n)])
    }

    /// Add `Σ_pq U_{μp} T_pq V_{μq}` to the atom that owns AO `μ`.
    fn accumulate(&self, acc: &mut [f64], u: &Array2<f64>, t: &Array2<f64>, v: &Array2<f64>) {
        let ut = u.dot(t);
        for (mu, &atom) in self.ao_atoms.iter().enumerate() {
            acc[atom] += ut.row(mu).dot(&v.row(mu));
        }
    }
}

/// Divide column `n` of `apb_xpy = (A+B)(X+Y)` by `Ω_n`: `X − Y`.
pub(crate) fn x_minus_y(apb_xpy: &Array2<f64>, omega: &[f64]) -> Array2<f64> {
    let mut m = apb_xpy.clone();
    for (mut col, &w) in m.columns_mut().into_iter().zip(omega) {
        col /= w;
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn weights_sum_to_one_and_pairs_are_labelled() {
        // TDA: one unit column over a (2 occ, 2 vir) space.
        let x = array![[0.8], [0.0], [0.0], [0.6]];
        let r = RootAmplitudes::from_solver(vec![(2, 2)], &x, None);
        let p = r.dominant_pairs(0, 3, 0.1);
        assert_eq!(p.len(), 2);
        assert_eq!((p[0].occ, p[0].vir, p[0].spin), (0, 2, None));
        assert!((p[0].weight - 0.64).abs() < 1e-15);
        assert_eq!((p[1].occ, p[1].vir), (1, 3));
        assert!((r.weights(0).iter().sum::<f64>() - 1.0).abs() < 1e-15);
        // Unrestricted (1 occ, 2 vir) alpha then (1, 1) beta; Casida X, Y.
        let xpy = array![[0.9], [0.1], [0.5]];
        let xmy = array![[1.1], [0.1], [0.3]];
        let r = RootAmplitudes::from_solver(vec![(1, 2), (1, 1)], &xpy, Some(&xmy));
        let p = r.dominant_pairs(0, 3, 0.1);
        assert_eq!(p[0].spin, Some(PairSpin::Alpha));
        assert_eq!((p[0].occ, p[0].vir), (0, 1));
        assert!((p[0].weight - 0.99).abs() < 1e-12, "{}", p[0].weight);
        assert_eq!(p[1].spin, Some(PairSpin::Beta));
        assert_eq!((p[1].occ, p[1].vir), (0, 1));
    }

    /// Two AOs, one per atom, orthonormal: each MO is one AO, so a root's
    /// hole and particle weights read straight off its amplitudes. The
    /// partition is then exact and both schemes must agree.
    #[test]
    fn atom_weights_sum_to_one_and_follow_the_orbitals() {
        // S = 1, 4 AOs on atoms [0, 1, 0, 1]. MOs = AOs, 2 occupied and 2
        // virtual: occupied 0 and virtual 2 on atom 0, occupied 1 and
        // virtual 3 on atom 1.
        let s = Array2::eye(4);
        let c_occ = array![[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]];
        let c_vir = array![[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
        let x = array![[0.6], [0.0], [0.0], [0.8]];
        let amp = RootAmplitudes::from_solver(vec![(2, 2)], &x, None);
        for part in [AtomPartition::Mulliken, AtomPartition::Lowdin] {
            let p = AtomPartitioner::new(&s, vec![0, 1, 0, 1], 2, part).unwrap();
            let ch = p.characters(&amp, &[(&c_occ, &c_vir)], 1).unwrap();
            // 0.36 of the root is occ 0 -> vir 2 (atom 0), 0.64 occ 1 -> vir 3.
            assert!((ch[0].hole[0] - 0.36).abs() < 1e-14, "{:?}", ch[0].hole);
            assert!((ch[0].hole[1] - 0.64).abs() < 1e-14);
            assert!((ch[0].particle[0] - 0.36).abs() < 1e-14);
            assert!((ch[0].particle[1] - 0.64).abs() < 1e-14);
            assert!((ch[0].hole.iter().sum::<f64>() - 1.0).abs() < 1e-14);
            assert!((ch[0].particle.iter().sum::<f64>() - 1.0).abs() < 1e-14);
            assert!((ch[0].hole_on(&[0, 1]) - 1.0).abs() < 1e-14);
            assert!((ch[0].particle_on(&[1]) - 0.64).abs() < 1e-14);
        }
    }

    /// The weights sum to 1 on a non-orthogonal metric, for Casida (`Y != 0`)
    /// and over two spin blocks, which is the identity `Uᵀ V = Cᵀ S C = 1`.
    #[test]
    fn atom_weights_sum_to_one_on_a_nonorthogonal_metric() {
        let s = array![
            [1.0, 0.25, 0.1, 0.0],
            [0.25, 1.0, 0.3, 0.05],
            [0.1, 0.3, 1.0, 0.2],
            [0.0, 0.05, 0.2, 1.0],
        ];
        // C = S^{-1/2}: its columns are orthonormal in the S metric, so
        // Cᵀ S C = 1 as a converged SCF's orbitals are.
        let (evals, evecs) =
            ferric_core::linalg::eigh_dc(&s, ferric_core::linalg::Uplo::Upper).unwrap();
        let mut scaled = evecs.clone();
        for (mut col, &l) in scaled.axis_iter_mut(Axis(1)).zip(&evals) {
            col /= l.sqrt();
        }
        let c = scaled.dot(&evecs.t());
        let c_occ = c.slice(ndarray::s![.., ..2]).to_owned();
        let c_vir = c.slice(ndarray::s![.., 2..]).to_owned();
        let xpy = array![[0.7, 0.2], [0.1, -0.5], [0.3, 0.6], [-0.2, 0.4]];
        let xmy = array![[0.9, 0.1], [0.2, -0.3], [0.1, 0.8], [-0.4, 0.2]];
        // Renormalize so |X|² − |Y|² = 1 per root (the solvers' convention).
        let mut xpy = xpy;
        let mut xmy = xmy;
        for n in 0..2 {
            let d: f64 = (0..4).map(|i| xpy[(i, n)] * xmy[(i, n)]).sum();
            let f = 1.0 / d.abs().sqrt();
            for i in 0..4 {
                xpy[(i, n)] *= f;
                xmy[(i, n)] *= f;
            }
        }
        for spaces in [vec![(2, 2)], vec![(2, 1), (1, 2)]] {
            let amp = RootAmplitudes::from_solver(spaces.clone(), &xpy, Some(&xmy));
            // One orbital block per amplitude space, as the two run paths pass
            // (one block restricted, α then β unrestricted).
            let blocks: Vec<(Array2<f64>, Array2<f64>)> = spaces
                .iter()
                .map(|&(no, nv)| {
                    (
                        c_occ.slice(ndarray::s![.., ..no]).to_owned(),
                        c_vir.slice(ndarray::s![.., ..nv]).to_owned(),
                    )
                })
                .collect();
            let mos: Vec<(&Array2<f64>, &Array2<f64>)> =
                blocks.iter().map(|(o, v)| (o, v)).collect();
            for part in [AtomPartition::Mulliken, AtomPartition::Lowdin] {
                let p = AtomPartitioner::new(&s, vec![0, 0, 1, 1], 2, part).unwrap();
                let ch = p.characters(&amp, &mos, 2).unwrap();
                for (n, c) in ch.iter().enumerate() {
                    let total: f64 = amp.weights(n).iter().sum();
                    let h: f64 = c.hole.iter().sum();
                    let q: f64 = c.particle.iter().sum();
                    assert!(
                        (h - total).abs() < 1e-12 && (q - total).abs() < 1e-12,
                        "{:?} root {n}: hole {h}, particle {q}, weights {total}",
                        part.name()
                    );
                }
            }
        }
    }

    #[test]
    fn partition_names_round_trip_and_reject_typos() {
        for p in [AtomPartition::Mulliken, AtomPartition::Lowdin] {
            assert_eq!(AtomPartition::parse_config_str(p.name()).unwrap(), p);
        }
        assert_eq!(
            AtomPartition::parse_config_str("MULLIKEN").unwrap(),
            AtomPartition::Mulliken
        );
        assert!(AtomPartition::parse_config_str("hirshfeld").is_err());
    }
}
