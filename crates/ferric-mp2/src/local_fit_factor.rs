//! The local fit of the three-index integrals of one operator as a factor of the
//! coefficients of every occupied, for the methods that go on from the fitted
//! integrals `V c_i` rather than from the pair integrals (the long-range dRPA of
//! `rs-mp2-rpa`, and its second-order term).
//!
//! Each occupied `i` is fitted on the shells near it by the penalty fit of
//! [`crate::robust_fit`] (derivation: `book/src/13-local-mp2/08-robust-local-fit.md`,
//! section "Local fit of the long range"), with the metric and the integrals of the
//! operator it is given:
//!
//! `c_i = g (g V g + u V_0)⁻¹ g B_i`,   fitted integrals `B̂_i = V c_i`.
//!
//! The coefficients are handed on behind [`OccupiedCoefficients`], so that the dRPA and
//! the second-order term read the SAME fit and their errors cancel.

use crate::robust_fit::{FitDomain, FitFrame, FitInputs, FitStore};
use ferric_core::FerricError;
use ferric_tensors::store::Tier;
use ndarray::{s, Array2, ArrayView2, ArrayViewMut2};
use std::sync::Arc;

/// The fit coefficients of every occupied, each on the functions of its own domain.
pub trait OccupiedCoefficients: Sync {
    /// Number of occupieds.
    fn occupieds(&self) -> usize;
    /// Number of virtuals, the columns of every fit.
    fn virtuals(&self) -> usize;
    /// The aux functions (rows of the metric, ascending) that occupied `k` is fitted on.
    fn functions(&self, k: usize) -> &[usize];
    /// The coefficients of occupied `k`: one row per [`OccupiedCoefficients::functions`],
    /// one column per virtual.
    fn coefficients(&self, k: usize) -> Result<Array2<f64>, FerricError>;
}

/// The three-index integrals of every occupied on the shells of its own fit domain
/// only: `Σ_i |D_i| · nv` numbers, never the `naux × nocc·nv` array. Filled from bands of
/// aux functions, so that the band is the only dense piece.
#[derive(Clone)]
pub struct LocalIntegrals {
    dims: Arc<Vec<usize>>,
    offsets: Arc<Vec<usize>>,
    v: Arc<Array2<f64>>,
    domains: Arc<Vec<FitDomain>>,
    /// Per occupied, the first row of each shell in `rows`, `usize::MAX` if not in the domain.
    first: Arc<Vec<Vec<usize>>>,
    rows: Vec<Array2<f64>>,
    nv: usize,
}

impl LocalIntegrals {
    /// Empty integrals of the occupieds with `domains`, over the metric `v` of the shells
    /// with `dims`, for `nv` virtuals.
    pub fn new(dims: &[usize], v: Array2<f64>, domains: Vec<FitDomain>, nv: usize) -> Self {
        let rows = domains
            .iter()
            .map(|d| Array2::zeros((d.shells.iter().map(|&p| dims[p]).sum(), nv)))
            .collect();
        Self {
            nv,
            ..Self::from_rows(dims, v, domains, rows)
        }
    }

    /// The integrals of the occupieds with `domains` as they were made: `rows[k]` is
    /// `(functions of the shells of domain k, nv)`.
    ///
    /// # Panics
    /// If a block has not the shape of its domain.
    pub fn from_rows(
        dims: &[usize],
        v: Array2<f64>,
        domains: Vec<FitDomain>,
        rows: Vec<Array2<f64>>,
    ) -> Self {
        let offsets: Vec<usize> = dims
            .iter()
            .scan(0, |at, d| Some(std::mem::replace(at, *at + d)))
            .collect();
        let nv = rows.first().map_or(0, Array2::ncols);
        let mut first = Vec::with_capacity(domains.len());
        for (d, block) in domains.iter().zip(&rows) {
            let mut f = vec![usize::MAX; dims.len()];
            let mut n = 0;
            for &p in &d.shells {
                f[p] = n;
                n += dims[p];
            }
            assert_eq!(block.dim(), (n, nv), "integrals of a domain: shape");
            first.push(f);
        }
        Self {
            dims: Arc::new(dims.to_vec()),
            offsets: Arc::new(offsets),
            v: Arc::new(v),
            domains: Arc::new(domains),
            first: Arc::new(first),
            rows,
            nv,
        }
    }

    /// Bytes of the integrals held.
    pub fn bytes(&self) -> usize {
        8 * self.rows.iter().map(Array2::len).sum::<usize>()
    }

    /// Store of `band` (rows `first..first + n` of the aux functions, `n` rows of
    /// `b`, columns `i · nv + a`) what the domains of the occupieds read of it.
    pub fn fill(&mut self, first: usize, b: ArrayView2<'_, f64>) {
        let nv = self.nv;
        let last = first + b.nrows();
        for (k, domain) in self.domains.iter().enumerate() {
            for &p in &domain.shells {
                let (lo, hi) = (
                    self.offsets[p].max(first),
                    (self.offsets[p] + self.dims[p]).min(last),
                );
                for f in lo..hi {
                    let row = self.first[k][p] + (f - self.offsets[p]);
                    let from = b.slice(s![f - first, k * nv..(k + 1) * nv]);
                    self.rows[k].row_mut(row).assign(&from);
                }
            }
        }
    }

    fn function_rows(&self, p: &[usize]) -> Vec<usize> {
        p.iter()
            .flat_map(|&p| self.offsets[p]..self.offsets[p] + self.dims[p])
            .collect()
    }
}

impl FitInputs for LocalIntegrals {
    fn shell_dims(&self) -> &[usize] {
        &self.dims
    }

    fn metric(&self, p: &[usize], q: &[usize]) -> Result<Array2<f64>, FerricError> {
        let (rows, cols) = (self.function_rows(p), self.function_rows(q));
        Ok(Array2::from_shape_fn((rows.len(), cols.len()), |(r, c)| {
            self.v[(rows[r], cols[c])]
        }))
    }

    fn integrals(
        &self,
        k: usize,
        (p, cols): (&[usize], &[usize]),
        mut out: ArrayViewMut2<'_, f64>,
    ) -> Result<(), FerricError> {
        let mut at = 0;
        for &shell in p {
            let first = self.first[k][shell];
            assert_ne!(
                first,
                usize::MAX,
                "shell {shell} is not in the domain of occupied {k}"
            );
            for r in 0..self.dims[shell] {
                for (c, &a) in cols.iter().enumerate() {
                    out[(at + r, c)] = self.rows[k][(first + r, a)];
                }
            }
            at += self.dims[shell];
        }
        Ok(())
    }
}

/// The local fits of every occupied, in memory.
pub struct LocalFit<'a> {
    store: FitStore<'a>,
    functions: Vec<Vec<usize>>,
    nv: usize,
}

impl<'a> LocalFit<'a> {
    /// The fits of the occupieds with the `domains` for all `nv` virtuals. `budget` (bytes)
    /// bounds the fits made at once.
    pub fn new<I: FitInputs + Send + Clone + 'a>(
        inputs: I,
        domains: Vec<FitDomain>,
        nv: usize,
        budget: usize,
    ) -> Result<Self, FerricError> {
        let dims = inputs.shell_dims().to_vec();
        let functions = domains.iter().map(|d| function_rows(&dims, d)).collect();
        let mut frames = Vec::with_capacity(domains.len());
        for (k, domain) in domains.into_iter().enumerate() {
            frames.push(FitFrame::new(
                &inputs,
                k,
                domain,
                (0..nv).collect(),
                Vec::new(),
            )?);
        }
        let store = FitStore::new(inputs, frames, Tier::Memory, budget)?;
        Ok(Self {
            store,
            functions,
            nv,
        })
    }

    /// Mean number of functions per domain.
    pub fn mean_functions(&self) -> f64 {
        let n: usize = self.functions.iter().map(Vec::len).sum();
        n as f64 / self.functions.len().max(1) as f64
    }
}

/// The functions of the shells of `domain`, in the order of the fit's rows.
fn function_rows(dims: &[usize], domain: &FitDomain) -> Vec<usize> {
    let offsets: Vec<usize> = dims
        .iter()
        .scan(0, |at, d| Some(std::mem::replace(at, *at + d)))
        .collect();
    let of = |&p: &usize| offsets[p]..offsets[p] + dims[p];
    domain.shells.iter().flat_map(of).collect()
}

impl OccupiedCoefficients for LocalFit<'_> {
    fn occupieds(&self) -> usize {
        self.store.occupieds()
    }

    fn virtuals(&self) -> usize {
        self.nv
    }

    fn functions(&self, k: usize) -> &[usize] {
        &self.functions[k]
    }

    fn coefficients(&self, k: usize) -> Result<Array2<f64>, FerricError> {
        Ok(self.store.get(k)?.coefficients().to_owned())
    }
}

/// `W c_i` for every occupied, as `(rows of W, occupieds · virtuals)` with the column
/// `i · virtuals + a`: the fitted integrals dressed by `w`. With `w = F V` of a metric
/// factor `F` this is the factor `b_ov` of the fit.
pub fn dress<C: OccupiedCoefficients + ?Sized>(
    c: &C,
    w: ArrayView2<'_, f64>,
) -> Result<Array2<f64>, FerricError> {
    let nv = c.virtuals();
    let mut out = Array2::<f64>::zeros((w.nrows(), c.occupieds() * nv));
    for k in 0..c.occupieds() {
        let rows = c.functions(k);
        let columns =
            ndarray::Array2::from_shape_fn((w.nrows(), rows.len()), |(q, p)| w[(q, rows[p])]);
        let x = columns.dot(&c.coefficients(k)?);
        out.slice_mut(s![.., k * nv..(k + 1) * nv]).assign(&x);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::robust_fit::{fit_domains, DenseInputs, FitWindow};

    /// The integrals read in bands of aux rows give the coefficients of the dense ones,
    /// bit for bit, and `dress` with `V` returns the integrals where the window holds all.
    #[test]
    fn bands_of_integrals_fit_like_the_dense_array() {
        let dims = [1usize, 3, 5, 1, 3, 3];
        let offsets: Vec<usize> = dims
            .iter()
            .scan(0, |at, d| Some(std::mem::replace(at, *at + d)))
            .collect();
        let n: usize = dims.iter().sum();
        let (no, nv) = (3, 4);
        let m = Array2::from_shape_fn((n, n), |(p, q)| ((3 * p + 5 * q + p * q) as f64).sin());
        let mut v = m.dot(&m.t()) * 0.05;
        v.diag_mut().iter_mut().for_each(|x| *x += 1.0);
        let b = Array2::from_shape_fn((n, no * nv), |(p, x)| {
            ((2 * p + 7 * x + p * x) as f64).cos()
        });
        let points: Vec<[f64; 3]> = (0..6).map(|p| [3.0 * p as f64, 0.0, 0.0]).collect();
        let centres = [[0.5, 0.0, 0.0], [6.0, 0.5, 0.0], [12.0, 0.0, 0.5]];
        let window = FitWindow {
            inner: 4.0,
            outer: 8.0,
        };
        let domains = fit_domains(&centres, &points, window);
        let dense = DenseInputs {
            dims: &dims,
            offsets: &offsets,
            v: v.view(),
            b: b.view(),
            nv,
        };
        let whole = LocalFit::new(dense, domains.clone(), nv, 1 << 30).unwrap();
        let mut local = LocalIntegrals::new(&dims, v.clone(), domains.clone(), nv);
        for first in (0..n).step_by(4) {
            let last = (first + 4).min(n);
            local.fill(first, b.slice(s![first..last, ..]));
        }
        let banded = LocalFit::new(local, domains, nv, 1 << 30).unwrap();
        for k in 0..no {
            assert_eq!(banded.functions(k), whole.functions(k));
            assert_eq!(
                banded.coefficients(k).unwrap(),
                whole.coefficients(k).unwrap()
            );
        }
        let all = fit_domains(
            &centres,
            &points,
            FitWindow {
                inner: 1e3,
                outer: 2e3,
            },
        );
        let dense = DenseInputs {
            dims: &dims,
            offsets: &offsets,
            v: v.view(),
            b: b.view(),
            nv,
        };
        let exact = LocalFit::new(dense, all, nv, 1 << 30).unwrap();
        let fitted = dress(&exact, v.view()).unwrap();
        assert!((&fitted - &b).iter().all(|x| x.abs() < 1e-10));
    }
}
