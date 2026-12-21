//! The panel-outer frequency loop: one dielectric accumulator per frequency,
//! summed over the ov panels of `B(P|ia)` from any source.
//!
//! `ε̃(iω) = I + Σ_panels (B_p∘s_p(ω))(B_p∘s_p(ω))ᵀ`, `naux × naux`, for every
//! frequency at once: each panel is read once (in memory, from disk with read
//! ahead, or regenerated — whatever the `OvPanelSource` is) and added into
//! every frequency's accumulator. The kernel, its scratch width and the panel
//! order are the in-core frequency-outer loop's
//! (`energy::eval_trace_log_summands_aux_panelled`, via
//! `accumulate_scaled_panel` and `finish_panelled_dielectric`), so for one
//! `B` and one panel width the dielectrics have its bits.
//!
//! Callers supply only the source (shape and panels) and the per-frequency
//! column scales `s(ω)` (`nov` long, e.g. [`crate::sternheimer::build_scale_factors`]
//! for the dRPA `χ₀`); what they do with `ε̃` (log-det for the energy,
//! inverse for `W`) is theirs.
//!
//! Memory: `n_freq` accumulators of `naux²` plus one `naux × W` scratch per
//! rayon worker, beside what the source holds.

use crate::sternheimer::{accumulate_scaled_panel, finish_panelled_dielectric};
use ferric_core::FerricError;
use ndarray::{s, Array1, Array2, ArrayView2};

/// `B(P|ia)`, `(naux, nov)`, readable as ov panels of [`width`](Self::width)
/// columns, in column order.
pub trait OvPanelSource {
    /// Rows (`naux`).
    fn naux(&self) -> usize;
    /// Columns (`nov`).
    fn nov(&self) -> usize;
    /// Panel width `W` (the last panel may be narrower).
    fn width(&self) -> usize;
    /// `f(c0, c1, panel)` for every panel in order, `panel` `(naux, c1 − c0)`
    /// holding columns `[c0, c1)`.
    fn for_each_panel(
        &mut self,
        f: &mut dyn FnMut(usize, usize, ArrayView2<'_, f64>) -> Result<(), FerricError>,
    ) -> Result<(), FerricError>;
}

/// An in-core `(naux, nov)` `B` read in panels of `width` columns (views, no
/// copies).
pub struct DenseOvPanels<'a> {
    b: ArrayView2<'a, f64>,
    width: usize,
}

impl<'a> DenseOvPanels<'a> {
    /// `b` in panels of `width` columns.
    pub fn new(b: ArrayView2<'a, f64>, width: usize) -> Self {
        let width = width.clamp(1, b.ncols().max(1));
        Self { b, width }
    }
}

impl OvPanelSource for DenseOvPanels<'_> {
    fn naux(&self) -> usize {
        self.b.nrows()
    }
    fn nov(&self) -> usize {
        self.b.ncols()
    }
    fn width(&self) -> usize {
        self.width
    }
    fn for_each_panel(
        &mut self,
        f: &mut dyn FnMut(usize, usize, ArrayView2<'_, f64>) -> Result<(), FerricError>,
    ) -> Result<(), FerricError> {
        let nov = self.b.ncols();
        let mut c0 = 0;
        while c0 < nov {
            let c1 = (c0 + self.width).min(nov);
            f(c0, c1, self.b.slice(s![.., c0..c1]))?;
            c0 = c1;
        }
        Ok(())
    }
}

/// One term of a dielectric summed over channels (the spins of an
/// unrestricted `χ₀`; one channel for a closed shell): the ov panels of its
/// `B` and its column scales, one `nov`-long scale per frequency.
pub struct OvChannel<'a> {
    /// The panels of this channel's `B(P|ia)`.
    pub src: &'a mut dyn OvPanelSource,
    /// `s_k` per frequency.
    pub scales: &'a [Array1<f64>],
}

/// `ε̃(iω_k) = I + Σ_panels (B_p∘s_k)(B_p∘s_k)ᵀ` for every `s_k` in `scales`
/// (each `nov` long), full symmetric, panel-outer and frequency-inner (see
/// the module docs).
pub fn dielectrics_over_panels(
    src: &mut dyn OvPanelSource,
    scales: &[Array1<f64>],
) -> Result<Vec<Array2<f64>>, FerricError> {
    dielectrics_over_channels(&mut [OvChannel { src, scales }])
}

/// `ε̃(iω_k) = I + Σ_c Σ_panels (B_c,p∘s_c,k)(B_c,p∘s_c,k)ᵀ`: the channels of
/// one auxiliary basis summed in order into one accumulator per frequency.
/// [`dielectrics_over_panels`] is the one-channel case.
pub fn dielectrics_over_channels(
    channels: &mut [OvChannel<'_>],
) -> Result<Vec<Array2<f64>>, FerricError> {
    use rayon::prelude::*;
    let mut accs = accumulate_channels(channels)?;
    accs.par_iter_mut().for_each(finish_panelled_dielectric);
    Ok(accs)
}

/// The panel sums of [`dielectrics_over_channels`] in ONE triangle, before
/// the identity and the mirror (the signed route applies its signature
/// between the two).
pub(crate) fn accumulate_channels(
    channels: &mut [OvChannel<'_>],
) -> Result<Vec<Array2<f64>>, FerricError> {
    use ferric_integrals::blas_threads::with_blas_threads;
    use rayon::prelude::*;
    let Some(first) = channels.first() else {
        return Err(FerricError::General(
            "panel frequency loop: no channel".into(),
        ));
    };
    let (m, n_freq) = (first.src.naux(), first.scales.len());
    for c in channels.iter() {
        let nov = c.src.nov();
        if let Some(bad) = c.scales.iter().find(|s| s.len() != nov) {
            return Err(FerricError::General(format!(
                "panel frequency loop: a scale of {} entries for {nov} ov columns",
                bad.len()
            )));
        }
        if (c.src.naux(), c.scales.len()) != (m, n_freq) {
            return Err(FerricError::General(format!(
                "panel frequency loop: channels of {} and {m} aux rows, {} and {n_freq} \
                 frequencies",
                c.src.naux(),
                c.scales.len()
            )));
        }
    }
    let mut accs: Vec<Array2<f64>> = (0..n_freq).map(|_| Array2::zeros((m, m))).collect();
    // BLAS pinned to 1 inside the rayon regions, as in the in-core loop
    // (`energy::per_frequency`): the SYRKs must not nest OpenBLAS threads
    // under rayon workers. A regenerated panel's producer runs outside them,
    // at the BLAS threads its build runs at on the stored tiers.
    // At most `NOMINAL_PANEL_WORKERS` ordered groups of frequencies, one
    // scaled scratch each, whatever the pool (the scratch the plans charge);
    // a wider pool works inside each SYRK's tiles.
    let group = n_freq.div_ceil(crate::energy::NOMINAL_PANEL_WORKERS).max(1);
    for channel in channels.iter_mut() {
        let (scales, width) = (channel.scales, channel.src.width());
        channel.src.for_each_panel(&mut |c0, c1, panel| {
            with_blas_threads(1, || {
                accs.par_chunks_mut(group)
                    .zip(scales.par_chunks(group))
                    .for_each(|(accs, scales)| {
                        let mut scratch = Array2::<f64>::zeros((m, width));
                        for (acc, scale) in accs.iter_mut().zip(scales) {
                            accumulate_scaled_panel(
                                panel,
                                scale.slice(s![c0..c1]),
                                &mut scratch,
                                acc,
                            )
                        }
                    })
            });
            Ok(())
        })?;
    }
    Ok(accs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::energy::{eval_trace_log_summands_aux_panelled, PanelAllowance};
    use crate::sternheimer::build_scale_factors;

    /// Over an in-core `B`, the panel-outer dielectrics give the in-core
    /// frequency-outer loop's summands to the bit at its own panel width.
    #[test]
    fn dense_panels_give_the_in_core_bits() {
        let (naux, nocc, nvir) = (13, 2, 9);
        let nov = nocc * nvir;
        let b = Array2::from_shape_fn((naux, nov), |(p, c)| {
            ((p * 31 + c * 7) % 17) as f64 * 0.01 - 0.08
        });
        let eo = [-1.1, -0.7];
        let ev: Vec<f64> = (0..nvir).map(|a| 0.3 + 0.2 * a as f64).collect();
        let freqs = [0.1, 0.9, 4.0];
        let workers = crate::energy::panel_sizing_workers();
        for target in [nov, 7] {
            let allowance = PanelAllowance::Scratch(8 * (naux * target + naux * naux) * 8);
            let w = crate::energy::panel_width(naux, nov, workers, allowance);
            let want =
                eval_trace_log_summands_aux_panelled(&b, &eo, &ev, &freqs, allowance).unwrap();
            let scales: Vec<_> = freqs
                .iter()
                .map(|&w| build_scale_factors(&eo, &ev, w))
                .collect();
            let eps =
                dielectrics_over_panels(&mut DenseOvPanels::new(b.view(), w), &scales).unwrap();
            for (k, e) in eps.iter().enumerate() {
                assert_eq!(e, &e.t(), "not symmetric");
                let got = crate::energy::dielectric_trace_log_summand(e, "test").unwrap();
                assert_eq!(got.to_bits(), want[k].to_bits(), "W = {w}, freq {k}");
            }
        }
    }

    /// Two channels give the dielectric of the two `B` side by side (whose
    /// Gram matrix is the sum of theirs), at any panel widths. Bar: `nov`
    /// rounding errors on a sum of absolute terms below 1, 1e-14.
    #[test]
    fn two_channels_are_the_concatenated_factor() {
        let (naux, na, nb) = (7, 10, 6);
        let b = Array2::from_shape_fn((naux, na + nb), |(p, c)| {
            ((p * 13 + c * 5) % 11) as f64 * 0.02 - 0.1
        });
        let scale = |n: usize, k: usize| Array1::from_shape_fn(n, |c| 0.4 + 0.1 * (c + k) as f64);
        let scales_a: Vec<_> = (0..3).map(|k| scale(na, k)).collect();
        let scales_b: Vec<_> = (0..3).map(|k| scale(nb, 2 * k)).collect();
        let got = dielectrics_over_channels(&mut [
            OvChannel {
                src: &mut DenseOvPanels::new(b.slice(s![.., ..na]), 4),
                scales: &scales_a,
            },
            OvChannel {
                src: &mut DenseOvPanels::new(b.slice(s![.., na..]), 5),
                scales: &scales_b,
            },
        ])
        .unwrap();
        for (k, e) in got.iter().enumerate() {
            let mut y = b.clone();
            for (c, mut col) in y.columns_mut().into_iter().enumerate() {
                let f = if c < na {
                    scales_a[k][c]
                } else {
                    scales_b[k][c - na]
                };
                col *= f;
            }
            let want = y.dot(&y.t()) + Array2::<f64>::eye(naux);
            let err = (e - &want).iter().fold(0.0f64, |m, x| m.max(x.abs()));
            assert!(err < 1e-14, "freq {k}: {err:e}");
        }
        assert!(got[0] != got[1], "vacuous");
        assert!(dielectrics_over_channels(&mut []).is_err());
    }

    #[test]
    fn a_scale_of_the_wrong_length_is_refused() {
        let b = Array2::<f64>::zeros((3, 4));
        let err =
            dielectrics_over_panels(&mut DenseOvPanels::new(b.view(), 2), &[Array1::zeros(3)]);
        assert!(err.is_err());
    }
}
