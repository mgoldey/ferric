//! The operators `Q^k` of the population and self-repulsion schemes, in the
//! basis of the orbitals being localized.

use crate::metric_factor::MetricFactor;
use crate::minimal_basis::cross_overlap_with_minimal;
use crate::mo_factors::{ao_source, dressed_mo_blocks, MoPair};
use ferric_core::lowdin::lowdin_orthonormalize;
use ferric_core::mol::Molecule;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::oneelectron::overlap;
use ferric_integrals::operator::Operator;
use ndarray::{s, Array2, Axis};
use ndarray_linalg::{Cholesky, Diag, Eigh, SolveTriangular, UPLO};

/// How an orbital's charge is divided among atoms (Pipek-Mezey).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Population {
    /// Mulliken, the original Pipek-Mezey choice.
    #[default]
    Mulliken,
    /// Löwdin: Mulliken in the symmetrically orthogonalized AOs.
    Lowdin,
}

/// Aux rows per chunk of the pass over the three-index integrals.
const ER_CHUNK: usize = 256;

/// The AO indices of each atom that has functions.
fn atom_aos(prep: &PreparedBasis, natom: usize) -> Vec<Vec<usize>> {
    let mut aos = vec![Vec::new(); natom];
    for (mu, a) in prep.ao_to_atom().into_iter().enumerate() {
        aos[a].push(mu);
    }
    aos.retain(|v| !v.is_empty());
    aos
}

/// Atomic population matrices `Q^A_ij` of the orbitals `c`; they sum to
/// `Cᵀ S C`, the identity for orthonormal orbitals.
pub fn atomic_populations(
    mol: &Molecule,
    obs: &PreparedBasis,
    c: &Array2<f64>,
    population: Population,
) -> Result<Vec<Array2<f64>>, FerricError> {
    let s_ao = overlap(obs);
    let aos = atom_aos(obs, mol.atoms.len());
    Ok(match population {
        Population::Mulliken => {
            let sc = s_ao.dot(c);
            aos.iter()
                .map(|rows| {
                    let q = c.select(Axis(0), rows).t().dot(&sc.select(Axis(0), rows));
                    (&q + &q.t()) * 0.5
                })
                .collect()
        }
        Population::Lowdin => {
            let (w, v) = s_ao
                .eigh(UPLO::Lower)
                .map_err(|e| FerricError::General(format!("Löwdin populations: {e}")))?;
            let half = &v * &w.mapv(|x| x.max(0.0).sqrt());
            let x = half.dot(&v.t().dot(c));
            squared_rows(&x, &aos)
        }
    })
}

/// `X_Aᵀ X_A` for the rows of each group.
fn squared_rows(x: &Array2<f64>, groups: &[Vec<usize>]) -> Vec<Array2<f64>> {
    groups
        .iter()
        .map(|rows| {
            let xa = x.select(Axis(0), rows);
            xa.t().dot(&xa)
        })
        .collect()
}

/// `A⁻¹ B` for SPD `A`.
fn spd_solve(a: &Array2<f64>, b: &Array2<f64>) -> Result<Array2<f64>, FerricError> {
    let err = |e| FerricError::General(format!("intrinsic atomic orbitals: {e}"));
    let l = a.cholesky(UPLO::Lower).map_err(err)?;
    let y = l
        .solve_triangular(UPLO::Lower, Diag::NonUnit, b)
        .map_err(err)?;
    let lt = l.t().as_standard_layout().into_owned();
    lt.solve_triangular(UPLO::Upper, Diag::NonUnit, &y)
        .map_err(err)
}

/// Intrinsic atomic orbitals (Knizia 2013) of the occupied orbitals `occ`,
/// with the STO-3G valence shells of [`crate::minimal_basis`] as the minimal
/// basis: orthonormal columns `(nao, n_min)` and the atom of each.
pub fn intrinsic_atomic_orbitals(
    mol: &Molecule,
    obs: &PreparedBasis,
    obs_bs: &ferric_core::basis::BasisSet,
    occ: &Array2<f64>,
) -> Result<(Array2<f64>, Vec<usize>), FerricError> {
    let min = cross_overlap_with_minimal(mol, obs, obs_bs)?;
    let s1 = overlap(obs);
    let p12 = spd_solve(&s1, &min.cross)?;
    let back = spd_solve(&min.own, &min.cross.t().dot(occ))?;
    let ctil = lowdin_orthonormalize(&p12.dot(&back), &s1, "IAO depolarized occupieds")?
        .into_vectors_warning("IAO depolarized occupieds");
    let project = |c: &Array2<f64>, m: &Array2<f64>| c.dot(&c.t().dot(&s1.dot(m)));
    let tp = project(&ctil, &p12);
    let op = project(occ, &p12);
    let otp = project(occ, &tp);
    let a = &p12 + &(&otp * 2.0) - &op - &tp;
    let iao = lowdin_orthonormalize(&a, &s1, "intrinsic atomic orbitals")?
        .into_vectors_warning("intrinsic atomic orbitals");
    Ok((iao, min.atom))
}

/// Largest deviation of `Σ_A Q^A` from the identity accepted from
/// [`iao_populations`].
const IAO_SPAN_TOL: f64 = 1e-6;

/// Atomic populations of `c` over the intrinsic atomic orbitals of
/// `reference_occ`. Errors when `c` is not in their span, where the
/// populations would miss part of each orbital.
pub fn iao_populations(
    mol: &Molecule,
    obs: &PreparedBasis,
    obs_bs: &ferric_core::basis::BasisSet,
    c: &Array2<f64>,
    reference_occ: &Array2<f64>,
) -> Result<Vec<Array2<f64>>, FerricError> {
    let (iao, atom) = intrinsic_atomic_orbitals(mol, obs, obs_bs, reference_occ)?;
    let x = iao.t().dot(&overlap(obs).dot(c));
    let norm = x.t().dot(&x);
    let dev = (&norm - &Array2::<f64>::eye(c.ncols()))
        .iter()
        .fold(0.0f64, |m, v| m.max(v.abs()));
    if dev > IAO_SPAN_TOL {
        return Err(FerricError::General(format!(
            "IBO: the orbitals are not in the span of the intrinsic atomic orbitals (deviation \
             {dev:.1e}); IBOs are defined for occupied orbitals and the valence space. Use \
             Pipek-Mezey or Foster-Boys for other orbitals"
        )));
    }
    let mut groups = vec![Vec::new(); mol.atoms.len()];
    for (k, &a) in atom.iter().enumerate() {
        groups[a].push(k);
    }
    groups.retain(|v| !v.is_empty());
    Ok(squared_rows(&x, &groups))
}

/// The dressed three-index factors `B^P_ij` of the orbitals `c`, one matrix
/// per auxiliary function: `(ij|kl) ≈ Σ_P B^P_ij B^P_kl`.
pub fn ri_factors(
    obs: &PreparedBasis,
    aux: &PreparedBasis,
    c: &Array2<f64>,
    memory_budget_bytes: usize,
) -> Result<Vec<Array2<f64>>, FerricError> {
    // alive together: two metric-sized matrices (the metric and its inverse
    // factor, while the factor is built), then the dressed factors and the
    // operator matrices copied from them
    let (naux, n) = (aux.nbasis(), c.ncols());
    let factors = n.saturating_mul(n).saturating_mul(2);
    let held = naux
        .saturating_mul(naux.saturating_mul(2).saturating_add(factors))
        .saturating_mul(std::mem::size_of::<f64>());
    let room = memory_budget_bytes.checked_sub(held).ok_or_else(|| {
        FerricError::MemoryExhausted(format!(
            "Edmiston-Ruedenberg: the three-index factors of {n} orbitals and {naux} auxiliary \
             functions take {} MiB, over the {} MiB budget",
            held >> 20,
            memory_budget_bytes >> 20
        ))
    })?;
    let op = Operator::coulomb();
    let m = MetricFactor::for_operator(op, aux)?.into_matrix()?;
    let mut src = ao_source(op, obs, aux, room)?;
    let pair = [MoPair::new(c, c)];
    let b = dressed_mo_blocks(&mut src, &m, &pair, None, ER_CHUNK)?
        .pop()
        .expect("one block per pair");
    let n = c.ncols();
    Ok((0..b.nrows())
        .map(|p| Array2::from_shape_fn((n, n), |(i, j)| b.slice(s![p, ..])[i * n + j]))
        .collect())
}
