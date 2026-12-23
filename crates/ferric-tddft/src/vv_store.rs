//! `B(P|ab)`, the largest RI tensor of a response run, on the tensor store.
//!
//! Rows are the virtual `a`; the panel `[a0, a1)` is the aux-major block
//! `B[:, a0..a1, :]`, `(naux, (a1 − a0)·nvir)`
//! ([`ferric_mp2::mo_factors::ov_panels`]). Its one reader is the exchange
//! `(ij|ab)`, dense or matrix-free, whose elements with different `a` are
//! independent: a panel fills its own rows of the result, and nothing is
//! summed across panels. The tensor is built and read in blocks of
//! [`ROW_GRID`] virtuals, one set of GEMMs each, so panels of whole blocks give
//! the bits of the tensor held whole.
//!
//! `B(P|ia)` and `B(P|ij)` stay in memory: they are smaller by `nvir/nocc`
//! and its square.

use ferric_core::FerricError;
use ferric_mp2::mo_factors::{ov_panels, MoPair, SharedSource, ROW_GRID};
use ferric_mp2::rimp2::MO_STREAM_CHUNK;
use ferric_tensors::store::{PanelStore, Panels, Residency, Tier};
use ndarray::{Array2, ArrayView2};

/// `B(P|ab)` of one operator: stored, or rebuilt from the AO source per read.
pub(crate) enum VvFactor {
    /// In memory or on scratch disk.
    Stored(PanelStore),
    /// Recomputed a panel at a time.
    Rebuilt(Box<RebuiltVv>),
}

/// What a recomputed [`VvFactor`] is rebuilt from.
pub(crate) struct RebuiltVv {
    pub(crate) src: SharedSource,
    /// The metric factor, `(naux, naux_ao)`.
    pub(crate) m: Array2<f64>,
    pub(crate) c_vir: Array2<f64>,
    pub(crate) at: Residency,
    pub(crate) label: &'static str,
}

impl RebuiltVv {
    fn panels(&self) -> Result<Panels<'_>, FerricError> {
        vv_panels(&self.src, &self.m, &self.c_vir, &self.at, self.label)
    }
}

/// The pair every `B(P|ab)` is streamed from, whole or in panels.
pub(crate) fn vv_pair(c_vir: &Array2<f64>) -> MoPair<'_> {
    MoPair::on_left_grid(c_vir, c_vir, ROW_GRID)
}

/// The column ranges of a panel of `na` virtuals, one per block of
/// [`ROW_GRID`]: `(a_lo, a_hi)` counted from the panel's first virtual.
pub(crate) fn vv_blocks(na: usize) -> impl Iterator<Item = (usize, usize)> {
    ferric_core::memory::plan::sum_blocks(ROW_GRID, 0, na)
}

fn vv_panels<'p>(
    src: &'p SharedSource,
    m: &'p Array2<f64>,
    c_vir: &'p Array2<f64>,
    at: &Residency,
    label: &str,
) -> Result<Panels<'p>, FerricError> {
    let pairs = [vv_pair(c_vir)];
    Ok(ov_panels(
        src,
        m,
        &pairs,
        MO_STREAM_CHUNK,
        std::slice::from_ref(at),
        label,
    )?
    .pop()
    .expect("one pair in, one factor out"))
}

impl VvFactor {
    /// The whole tensor `(naux, nvir²)` in memory, one panel, no copy.
    pub(crate) fn whole(b: Array2<f64>, nvir: usize, label: &str) -> Result<Self, FerricError> {
        let cols = b.nrows() * nvir;
        let (v, off) = b.into_raw_vec_and_offset();
        debug_assert_eq!(off.unwrap_or(0), 0);
        PanelStore::from_vec(nvir, cols, nvir, label, v).map(VvFactor::Stored)
    }

    /// The tensor at `parts.at`: filled now a panel at a time (the source is
    /// then dropped), or rebuilt from `parts` on every read.
    pub(crate) fn build(parts: RebuiltVv) -> Result<Self, FerricError> {
        if parts.at.tier == Tier::Recompute {
            return Ok(VvFactor::Rebuilt(Box::new(parts)));
        }
        let store = parts.panels()?.into_store();
        store.map(VvFactor::Stored).ok_or_else(|| {
            FerricError::General(format!(
                "{}: a stored factor came back unstored",
                parts.label
            ))
        })
    }

    /// `f(a0, B[:, a0..a0 + na, :])`, each `(naux, na·nvir)`, for every panel
    /// in ascending `a`.
    pub(crate) fn for_each_panel(
        &self,
        mut f: impl FnMut(usize, ArrayView2<'_, f64>) -> Result<(), FerricError>,
    ) -> Result<(), FerricError> {
        let mut panels = match self {
            VvFactor::Stored(s) => Panels::view(s),
            VvFactor::Rebuilt(r) => r.panels()?,
        };
        let naux = panels.cols() / panels.rows().max(1);
        panels.for_each_panel(|a0, p| {
            let data = p.as_slice().expect("a whole panel is contiguous");
            let b = ArrayView2::from_shape((naux, data.len() / naux.max(1)), data)
                .expect("an aux-major panel of B(P|ab)");
            f(a0, b)
        })
    }

    /// `(naux, nvir²)`, gathered (tests).
    #[cfg(test)]
    pub(crate) fn to_dense(&self) -> Array2<f64> {
        let (nvir, cols) = match self {
            VvFactor::Stored(s) => (s.rows(), s.cols()),
            VvFactor::Rebuilt(r) => (r.c_vir.ncols(), r.m.nrows() * r.c_vir.ncols()),
        };
        let mut out = Array2::zeros((cols / nvir, nvir * nvir));
        self.for_each_panel(|a0, b| {
            out.slice_mut(ndarray::s![.., a0 * nvir..a0 * nvir + b.ncols()])
                .assign(&b);
            Ok(())
        })
        .unwrap();
        out
    }

    /// The whole tensor `b` cut into in-memory panels of `rows` (tests).
    #[cfg(test)]
    pub(crate) fn cut(b: &Array2<f64>, nvir: usize, rows: usize) -> Self {
        let mut st =
            PanelStore::new(nvir, b.nrows() * nvir, "test vv", &Residency::memory(rows)).unwrap();
        for a0 in (0..nvir).step_by(rows) {
            let a1 = (a0 + rows).min(nvir);
            let panel: Vec<f64> = b
                .slice(ndarray::s![.., a0 * nvir..a1 * nvir])
                .iter()
                .copied()
                .collect();
            st.write_rows(a0, &panel).unwrap();
        }
        st.finish_writes().unwrap();
        VvFactor::Stored(st)
    }
}
