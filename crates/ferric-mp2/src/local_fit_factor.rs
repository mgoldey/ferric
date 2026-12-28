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

use crate::robust_fit::{DenseInputs, FitDomain, FitFrame, FitStore, FitWindow};
use crate::robust_fit::fit_domains;
use ferric_core::FerricError;
use ferric_tensors::store::Tier;
use ndarray::{s, Array2, ArrayView2};

/// The fit coefficients of every occupied, each on the functions of its own domain.
pub trait OccupiedCoefficients {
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

/// The local fits of every occupied, in memory.
pub struct LocalFit<'a> {
    store: FitStore<'a>,
    functions: Vec<Vec<usize>>,
    nv: usize,
}

impl<'a> LocalFit<'a> {
    /// The fits of the occupieds at `centres` (Bohr) on the shells at `points`, in
    /// `window`, for all virtuals. `budget` (bytes) bounds the fits made at once.
    pub fn new(
        inputs: DenseInputs<'a>,
        (centres, points): (&[[f64; 3]], &[[f64; 3]]),
        window: FitWindow,
        budget: usize,
    ) -> Result<Self, FerricError> {
        let domains = fit_domains(centres, points, window);
        let functions = domains.iter().map(|d| function_rows(&inputs, d)).collect();
        let mut frames = Vec::with_capacity(domains.len());
        for (k, domain) in domains.into_iter().enumerate() {
            let cols = (0..inputs.nv).collect();
            frames.push(FitFrame::new(&inputs, k, domain, cols, Vec::new())?);
        }
        let nv = inputs.nv;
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
fn function_rows(inputs: &DenseInputs<'_>, domain: &FitDomain) -> Vec<usize> {
    let of = |&p: &usize| inputs.offsets[p]..inputs.offsets[p] + inputs.dims[p];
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
        let columns = ndarray::Array2::from_shape_fn((w.nrows(), rows.len()), |(q, p)| {
            w[(q, rows[p])]
        });
        let x = columns.dot(&c.coefficients(k)?);
        out.slice_mut(s![.., k * nv..(k + 1) * nv]).assign(&x);
    }
    Ok(out)
}
