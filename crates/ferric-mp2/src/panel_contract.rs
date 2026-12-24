//! Dressed RI factors as [`Panels`](ferric_tensors::store::Panels) (in memory, on disk, or recomputed),
//! from AO rows that are dense or integral-direct ([`AoRows`](crate::panel_contract::AoRows)).
//!
//! A method supplies shapes and coefficients and gets every access path of
//! [`ferric_tensors::store`] with the same arithmetic. The contractions that
//! read such panels are [`ferric_tensors::contract`]'s.

use crate::mo_factors::{DressStream, MoPair};
use crate::rimp2::{mo_transform_rows, DressRows, MO_STREAM_CHUNK};
use ferric_core::memory::zeros_huge_paged;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_tensors::store::{placed, PanelStore, Panels, Residency, Tier};
use ndarray::{s, Array2, Array3};
use std::borrow::Borrow;

/// Where a dressed-factor producer reads the AO rows `(P|μν)`.
pub enum AoRows<'a> {
    /// The dense tensor `(naux, nao, nao)`.
    Dense(Array3<f64>),
    /// Integral-direct: `blk` aux rows at a time, rebuilt on every use.
    Direct {
        /// The two-electron operator.
        op: Operator,
        /// Orbital basis.
        obs: &'a PreparedBasis,
        /// Auxiliary basis.
        aux: &'a PreparedBasis,
        /// Aux rows per integral block.
        blk: usize,
    },
}

impl<'a> AoRows<'a> {
    /// The AO rows for a factor that will live at `tier`, `rows` aux rows
    /// held at once: the dense tensor when that is all of them and the
    /// factor is stored, otherwise integral-direct in blocks of `rows` (at
    /// most `MO_STREAM_CHUNK`, all the transform reads at a time;
    /// [`direct_rows`](Self::direct_rows)). A recomputed factor is always
    /// direct: it would otherwise hold the dense tensor for the whole run.
    /// The blocking never changes a bit.
    pub fn for_rows(
        (op, obs, aux): (Operator, &'a PreparedBasis, &'a PreparedBasis),
        rows: usize,
        tier: Tier,
    ) -> Result<Self, FerricError> {
        if tier != Tier::Recompute && rows >= aux.nbasis() {
            let eri3 = ferric_integrals::threeindex::eri3_tensor(op, obs, aux)?;
            return Ok(AoRows::Dense(eri3));
        }
        Ok(AoRows::Direct {
            op,
            obs,
            aux,
            blk: Self::direct_rows(rows, aux.nbasis()),
        })
    }

    /// Aux rows per integral-direct block when `rows` of `naux` are asked for.
    pub fn direct_rows(rows: usize, naux: usize) -> usize {
        rows.min(naux).clamp(1, MO_STREAM_CHUNK)
    }

    /// Feed every AO row, in order, to `stream`.
    fn feed(&self, naux: usize, stream: &mut DressStream<'_>) -> Result<(), FerricError> {
        match self {
            AoRows::Dense(eri3) => stream.feed(0, eri3.view()),
            AoRows::Direct { op, obs, aux, blk } => {
                let mut q0 = 0;
                while q0 < naux {
                    let q1 = (q0 + blk).min(naux);
                    let rows = ferric_integrals::threeindex::eri3_block(*op, obs, aux, q0, q1)?;
                    stream.feed(q0, rows.view())?;
                    q0 = q1;
                }
                Ok(())
            }
        }
    }

    /// The MO rows `c_leftᵀ (Q|μν) c_right` for `Q` in `q0..q1`. Each row
    /// reads only its own AO row, so the AO blocks never change a bit.
    fn mo_rows(
        &self,
        (q0, q1): (usize, usize),
        (left, right): (&Array2<f64>, &Array2<f64>),
    ) -> Result<Array2<f64>, FerricError> {
        let (op, obs, aux, blk) = match self {
            AoRows::Dense(eri3) => {
                let rows = eri3.slice(s![q0..q1, .., ..]);
                return Ok(mo_transform_rows(rows, left, right));
            }
            AoRows::Direct { op, obs, aux, blk } => (*op, *obs, *aux, (*blk).max(1)),
        };
        let part = |r0: usize, r1: usize| -> Result<Array2<f64>, FerricError> {
            let rows = ferric_integrals::threeindex::eri3_block(op, obs, aux, r0, r1)?;
            Ok(mo_transform_rows(rows.view(), left, right))
        };
        if blk >= q1 - q0 {
            return part(q0, q1);
        }
        let mut out = Array2::<f64>::zeros((q1 - q0, left.ncols() * right.ncols()));
        for r0 in (q0..q1).step_by(blk) {
            let r1 = (r0 + blk).min(q1);
            out.slice_mut(s![r0 - q0..r1 - q0, ..])
                .assign(&part(r0, r1)?);
        }
        Ok(out)
    }
}

/// The dressed blocks of `pairs` (`(naux, width)` each, in pair order) from
/// one pass over `ao`: [`crate::mo_factors::dressed_mo_blocks`] with the AO
/// rows of a panelled factor, the same bits at any AO blocking.
pub fn dressed_blocks_from(
    ao: &AoRows<'_>,
    m: &Array2<f64>,
    pairs: &[MoPair<'_>],
) -> Result<Vec<Array2<f64>>, FerricError> {
    let mut stream = DressStream::new(m, pairs, (0, m.nrows()), MO_STREAM_CHUNK);
    ao.feed(m.ncols(), &mut stream)?;
    Ok(stream.finish())
}

/// Dress the output row bands `(p0, rows)` of one factor in ONE pass over
/// `ao` (`rows` arrive zeroed). Each band runs its own dressing GEMMs per
/// global `MO_STREAM_CHUNK` chunk, one per block of the auxiliary grid, so
/// neither the bands that share a pass nor their height (of whole blocks)
/// changes a bit.
fn dress_bands(
    ao: &AoRows<'_>,
    (m, dress): (&Array2<f64>, &DressRows),
    coeffs: (&Array2<f64>, &Array2<f64>),
    bands: &mut [(usize, Array2<f64>)],
) -> Result<(), FerricError> {
    let naux = m.ncols();
    let (nleft, nright) = (coeffs.0.ncols(), coeffs.1.ncols());
    let tile = crate::mo_factors::dress_grid(nleft, nright).block() * nright;
    for q0 in (0..naux).step_by(MO_STREAM_CHUNK) {
        let q1 = (q0 + MO_STREAM_CHUNK).min(naux);
        let mo = ao.mo_rows((q0, q1), coeffs)?;
        for (p0, out) in bands.iter_mut() {
            let band = (*p0, *p0 + out.nrows());
            dress.chunk((m, tile), band, (q0, q1), &mo.view(), out.view_mut());
        }
    }
    Ok(())
}

/// [`dressed_factor_panels_built`] with one panel dressed per pass over the
/// AO rows.
pub fn dressed_factor_panels<'a>(
    ao: AoRows<'a>,
    m: Array2<f64>,
    coeffs: (Array2<f64>, Array2<f64>),
    what: &str,
    r: Residency,
) -> Result<Panels<'a>, FerricError> {
    dressed_factor_panels_built(ao, m, coeffs, what, (r, r.panel_rows))
}

/// The dressed RI factor `B[P, (pq)] = Σ_Q m[P,Q] (c_leftᵀ (Q|μν) c_right)_pq`
/// (`naux × nleft·nright`, rows `P`) as [`Panels`] at `r`, a stored one built
/// `build_rows` aux rows per pass over the AO rows (rounded down to whole
/// panels, at least one).
///
/// Every panel of `r.panel_rows` aux rows is dressed by its own GEMMs,
/// k-blocked in the global `MO_STREAM_CHUNK` chunks, so neither the AO
/// blocking (dense or direct), nor `build_rows`, nor the tier ever changes a
/// bit: every panel of whole auxiliary blocks ([`ferric_tensors::grid`]) has
/// the same rows. A panel narrower than a
/// block cuts its GEMMs, which may move the last bits. A recomputed panel re-runs the
/// integrals (when `ao` is direct) and the transform of every aux row, so it
/// is the last resort. Holds one chunk of MO rows and the rows being built
/// (one panel when recomputed) while producing; in memory in one panel the
/// dressed block becomes the store. Several factors of one basis pair share
/// `ao` and `m` through an `Rc`.
pub fn dressed_factor_panels_built<'a>(
    ao: impl Borrow<AoRows<'a>> + 'a,
    m: impl Borrow<Array2<f64>> + 'a,
    (left, right): (Array2<f64>, Array2<f64>),
    what: &str,
    (r, build_rows): (Residency, usize),
) -> Result<Panels<'a>, FerricError> {
    let naux = m.borrow().nrows();
    let cols = left.ncols() * right.ncols();
    let r = placed(naux, cols, r);
    let dress = DressRows::in_aux_panels(m.borrow());
    let zeros = move |n: usize| -> Array2<f64> { zeros_huge_paged((n, cols)) };
    if r.tier == Tier::Recompute {
        return Panels::build(naux, cols, what, &r, move |p0, mut out| {
            let mut band = [(p0, zeros(out.nrows()))];
            let on = (m.borrow(), &dress);
            dress_bands(ao.borrow(), on, (&left, &right), &mut band)?;
            out.assign(&band[0].1);
            Ok(())
        });
    }
    let panel = r.panel_rows.clamp(1, naux.max(1));
    let build = |p0: usize, p1: usize| -> Result<Vec<(usize, Array2<f64>)>, FerricError> {
        let mut bands: Vec<(usize, Array2<f64>)> = (p0..p1)
            .step_by(panel)
            .map(|p| (p, zeros(panel.min(p1 - p))))
            .collect();
        let on = (m.borrow(), &dress);
        dress_bands(ao.borrow(), on, (&left, &right), &mut bands)?;
        Ok(bands)
    };
    if r.tier == Tier::Memory && panel >= naux {
        // One panel in memory: the dressed block IS the store (no copy).
        let data = match build(0, naux)?.pop() {
            Some((_, block)) => block.into_raw_vec_and_offset().0,
            None => Vec::new(), // naux = 0
        };
        let store = PanelStore::from_vec(naux, cols, naux, what, data)?;
        return Ok(Panels::stored(store));
    }
    let mut store = PanelStore::new(naux, cols, what, &r)?;
    let step = (build_rows / panel).max(1) * panel;
    for p0 in (0..naux).step_by(step) {
        for (p, rows) in build(p0, (p0 + step).min(naux))? {
            store.write_rows(p, rows.as_slice().expect("a standard-layout block"))?;
        }
        store.finish_writes()?;
    }
    Ok(Panels::stored(store))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: &mut u64) -> f64 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
    }

    const TIERS: [Tier; 3] = [Tier::Memory, Tier::Disk, Tier::Recompute];

    fn res(tier: Tier, panel_rows: usize) -> Residency {
        Residency { tier, panel_rows }
    }

    fn bits(a: &Array2<f64>) -> Vec<u64> {
        a.iter().map(|x| x.to_bits()).collect()
    }

    /// A dressed factor read panel by panel has the same bits on every
    /// tier at any band; one band is `dressed_mo_blocks_dense`, a narrower
    /// one agrees with it to rounding.
    #[test]
    fn dressed_factor_panels_match_the_dense_block_on_every_tier() {
        let (naux, nao, nl, nr) = (MO_STREAM_CHUNK + 13, 6, 3, 4);
        let mut seed = 11u64;
        let eri = Array3::from_shape_fn((naux, nao, nao), |_| lcg(&mut seed));
        let m = Array2::from_shape_fn(
            (naux, naux),
            |(p, q)| {
                if q <= p {
                    lcg(&mut seed)
                } else {
                    0.0
                }
            },
        );
        let cl = Array2::from_shape_fn((nao, nl), |_| lcg(&mut seed));
        let cr = Array2::from_shape_fn((nao, nr), |_| lcg(&mut seed));
        let dense = crate::mo_factors::dressed_mo_blocks_dense(
            eri.view(),
            &m,
            &[MoPair::new(&cl, &cr)],
            MO_STREAM_CHUNK,
        )
        .pop()
        .unwrap();
        for band in [naux, 7] {
            let mut seen = Vec::new();
            for tier in TIERS {
                let mut p = dressed_factor_panels(
                    AoRows::Dense(eri.clone()),
                    m.clone(),
                    (cl.clone(), cr.clone()),
                    "test factor",
                    res(tier, band),
                )
                .unwrap();
                let mut got = Array2::<f64>::zeros((naux, nl * nr));
                p.for_each_panel(|p0, v| {
                    got.slice_mut(s![p0..p0 + v.nrows(), ..]).assign(&v);
                    Ok(())
                })
                .unwrap();
                if band == naux {
                    assert_eq!(bits(&got), bits(&dense), "{tier:?}");
                }
                assert!((&got - &dense).iter().all(|d| d.abs() < 1e-12));
                seen.push(bits(&got));
            }
            assert!(seen.iter().all(|b| *b == seen[0]), "band {band}");
            // How many panels one AO pass dresses changes no bit.
            for build_rows in [1, 2 * band, naux] {
                for tier in [Tier::Memory, Tier::Disk] {
                    let p = dressed_factor_panels_built(
                        AoRows::Dense(eri.clone()),
                        m.clone(),
                        (cl.clone(), cr.clone()),
                        "test factor",
                        (res(tier, band), build_rows),
                    )
                    .unwrap();
                    let all = p.store().unwrap().to_vec().unwrap();
                    let got: Vec<u64> = all.iter().map(|x| x.to_bits()).collect();
                    assert!(got == seen[0], "band {band}, build {build_rows}, {tier:?}");
                }
            }
        }
    }
}
