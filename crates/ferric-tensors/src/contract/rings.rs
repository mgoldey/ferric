//! Slab kernels of the particle–hole (ring) terms: a residual panel of
//! `[a][b]` slabs `R[i, l]`, the additions into it of a product formed at one
//! fixed occupied index, and the layouts of the integrals and amplitudes those
//! products read.
//!
//! A ring product at fixed `i` is `src[x, (l, y)]` (`nv × (no·nv)`), one GEMM
//! of an amplitude slab with a kernel `[c, (l, y)]`. Where it lands is a
//! [`SlabPanel`] method for each of the four cases (the fixed index first or
//! second, `x` the first or the second virtual), and [`StrictPanel`] for the
//! strict pairs of an antisymmetric block.
//!
//! Every method is parallel over disjoint slabs and adds each element once, so
//! the thread count never moves a bit.

use super::ladder::{npair_strict, strict_start, tri_strict};
use crate::store::PanelStore;
use ferric_core::FerricError;
use ndarray::{s, Array2, ArrayView2};
use rayon::prelude::*;

/// Which occupied index of `R[i, l]` a ring product holds fixed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fixed {
    /// The first, `i`: the product runs over every `l`.
    First(usize),
    /// The second, `l`: the product runs over the panel's `i`.
    Second(usize),
}

/// The slabs `R[i, l]` (`[a][b]`, `nv.0 × nv.1`) of the first indices
/// `i0..i1` and every `l < n2`, as `[i − i0][l][a][b]`.
pub struct SlabPanel<'r> {
    /// First and one-past-last first index.
    pub range: (usize, usize),
    /// Second occupied indices.
    pub n2: usize,
    /// Virtuals of the first and the second index.
    pub nv: (usize, usize),
    /// The slabs.
    pub data: &'r mut [f64],
}

/// `slab[a, b] += f · src[a, l·nb + b]`.
fn add_plain(slab: &mut [f64], f: f64, src: &ArrayView2<'_, f64>, l: usize, nb: usize) {
    for (a, row) in slab.chunks_exact_mut(nb).enumerate() {
        let from = src.slice(s![a, l * nb..(l + 1) * nb]);
        for (x, &y) in row.iter_mut().zip(from.iter()) {
            *x += f * y;
        }
    }
}

/// `slab[a, b] += f · src[b, l·na + a]`.
fn add_swapped(slab: &mut [f64], f: f64, src: &ArrayView2<'_, f64>, l: usize, na: usize) {
    let nb = src.nrows();
    for a in 0..na {
        let col = src.column(l * na + a);
        for (x, &y) in slab[a * nb..(a + 1) * nb].iter_mut().zip(col) {
            *x += f * y;
        }
    }
}

impl SlabPanel<'_> {
    /// The free occupied indices the product at `at` must cover for this
    /// panel, or `None` when no slab of the panel has it fixed there.
    pub fn columns_of(&self, at: Fixed) -> Option<(usize, usize)> {
        match at {
            Fixed::First(i) => (self.range.0..self.range.1)
                .contains(&i)
                .then_some((0, self.n2)),
            Fixed::Second(_) => Some(self.range),
        }
    }

    /// Add `f · src` at the fixed index: `src[a, (l, b)]`, or `src[b, (l, a)]`
    /// when `swapped`, `l` the free occupied index (counted from the panel's
    /// start when it is the first one).
    pub fn add(&mut self, at: Fixed, swapped: bool, f: f64, src: ArrayView2<'_, f64>) {
        let (na, nb) = self.nv;
        let (n2, slab_len) = (self.n2, na * nb);
        if slab_len == 0 || n2 == 0 {
            return;
        }
        let add = |l: usize, slab: &mut [f64]| {
            if swapped {
                add_swapped(slab, f, &src, l, na);
            } else {
                add_plain(slab, f, &src, l, nb);
            }
        };
        match at {
            Fixed::First(i) => {
                let row = (i - self.range.0) * n2 * slab_len;
                self.data[row..row + n2 * slab_len]
                    .par_chunks_mut(slab_len)
                    .enumerate()
                    .for_each(|(l, slab)| add(l, slab));
            }
            Fixed::Second(l) => self
                .data
                .par_chunks_mut(slab_len)
                .enumerate()
                .filter(|(il, _)| il % n2 == l)
                .for_each(|(il, slab)| add(il / n2, slab)),
        }
    }
}

/// The strict pairs `(i<j)` with `i` in `range` of an antisymmetric block,
/// one row of strict virtual pairs `(a<b)` each.
pub struct StrictPanel<'r> {
    /// First and one-past-last first index.
    pub range: (usize, usize),
    /// Occupied orbitals.
    pub no: usize,
    /// Virtual orbitals.
    pub nv: usize,
    /// The rows.
    pub data: &'r mut [f64],
}

impl StrictPanel<'_> {
    /// The free occupied indices `l` that the product at fixed `i` must cover
    /// for this panel, or `None` when no pair of the panel holds `i`.
    pub fn columns_of(&self, i: usize) -> Option<(usize, usize)> {
        let (i0, i1) = self.range;
        if i < i0 || i0 >= i1 {
            None
        } else if i < i1 {
            Some((i0, self.no)) // (i, l > i) and (l, i) for l in the panel
        } else {
            Some((i0, i1)) // (l, i) only
        }
    }

    /// Antisymmetrize the ring product `X_i[a, (l, b)]` into the pairs that
    /// hold `i`: the terms of
    /// `R_ijab += X_iajb − X_jaib − X_ibja + X_jbia` with this `i`. The columns
    /// of `src` start at `l = l0`.
    pub fn add(&mut self, i: usize, l0: usize, src: ArrayView2<'_, f64>) {
        let (no, nv) = (self.no, self.nv);
        let cols = npair_strict(nv);
        if cols == 0 {
            return;
        }
        let (i0, i1) = self.range;
        let pairs: Vec<(usize, usize)> = (i0..i1)
            .flat_map(|p| (p + 1..no).map(move |q| (p, q)))
            .collect();
        self.data
            .par_chunks_mut(cols)
            .zip(pairs)
            .for_each(|(row, (p, q))| {
                let (l, sign) = if p == i {
                    (q, 1.0)
                } else if q == i {
                    (p, -1.0)
                } else {
                    return;
                };
                let at = (l - l0) * nv;
                let mut r = 0;
                for a in 0..nv {
                    for b in a + 1..nv {
                        row[r] += sign * (src[[a, at + b]] - src[[b, at + a]]);
                        r += 1;
                    }
                }
            });
    }
}

/// The integrals of one ring kernel in its layout: `[l, (y, c)]` rows to
/// `[c, (l, y)]`.
pub fn last_first(rows: ArrayView2<'_, f64>, (nl, ny, nc): (usize, usize, usize)) -> Array2<f64> {
    rows.into_shape_with_order((nl, ny, nc))
        .expect("standard-layout rows of (y, c)")
        .permuted_axes([2, 0, 1])
        .as_standard_layout()
        .into_owned()
        .into_shape_with_order((nc, nl * ny))
        .expect("fresh copy")
}

/// The full antisymmetric slab `T[i, k]` (`nv × nv`) of a store of strict
/// pairs, into `out` through `buf`; `false` (and `out` untouched) for `i = k`.
pub fn strict_slab(
    t: &PanelStore,
    (no, nv): (usize, usize),
    (i, k): (usize, usize),
    buf: &mut Vec<f64>,
    out: &mut Array2<f64>,
) -> Result<bool, FerricError> {
    if i == k {
        return Ok(false);
    }
    let sign = if i < k { 1.0 } else { -1.0 };
    let row = tri_strict(i.min(k), i.max(k), no);
    t.with_rows(row, 1, buf, |v| {
        let v = v.row(0);
        let mut r = 0;
        for a in 0..nv {
            out[[a, a]] = 0.0;
            for b in a + 1..nv {
                out[[a, b]] = sign * v[r];
                out[[b, a]] = -sign * v[r];
                r += 1;
            }
        }
    })?;
    Ok(true)
}

/// f64 in the rows of the first indices `i0..i1` of a store of strict pairs.
pub fn strict_panel_elems(no: usize, nv: usize, (i0, i1): (usize, usize)) -> usize {
    (strict_start(i1, no) - strict_start(i0, no)).saturating_mul(npair_strict(nv))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::{Residency, Tier};

    fn f(x: usize) -> f64 {
        (x as f64 * 0.731_058_5).sin()
    }

    /// The four landings of a ring product against the index they name, for
    /// a panel that is not the whole block, with unequal dimensions.
    #[test]
    fn slab_additions_land_where_they_say() {
        let (range, n2, nv) = ((1, 3), 4, (2, 3));
        let (n1, len) = (range.1 - range.0, nv.0 * nv.1);
        for (at, swapped) in [
            (Fixed::First(2), false),
            (Fixed::First(2), true),
            (Fixed::Second(3), false),
            (Fixed::Second(3), true),
        ] {
            let mut data = vec![0.0; n1 * n2 * len];
            let mut panel = SlabPanel {
                range,
                n2,
                nv,
                data: &mut data,
            };
            let (l0, l1) = panel.columns_of(at).unwrap();
            let (x, y) = if swapped { (nv.1, nv.0) } else { nv };
            let src = Array2::from_shape_fn((x, (l1 - l0) * y), |(p, q)| 1.0 + f(p * 31 + q));
            panel.add(at, swapped, -2.0, src.view());
            for i in range.0..range.1 {
                for l in 0..n2 {
                    for a in 0..nv.0 {
                        for b in 0..nv.1 {
                            let free = match at {
                                Fixed::First(k) => (k == i).then_some(l),
                                Fixed::Second(k) => (k == l).then(|| i - range.0),
                            };
                            let want = free.map_or(0.0, |m| {
                                let (p, q) = if swapped { (b, a) } else { (a, b) };
                                -2.0 * src[[p, m * y + q]]
                            });
                            let got = data[(((i - range.0) * n2 + l) * nv.0 + a) * nv.1 + b];
                            assert_eq!(got, want, "{at:?} {swapped} {i}{l}{a}{b}");
                        }
                    }
                }
            }
            let outside = SlabPanel {
                range,
                n2,
                nv,
                data: &mut data,
            };
            assert!(outside.columns_of(Fixed::First(0)).is_none());
        }
    }

    /// The strict pairs collect `X_iajb − X_jaib − X_ibja + X_jbia`, summed
    /// over the panels, and `strict_slab` reads them back antisymmetric.
    #[test]
    fn strict_additions_antisymmetrize() {
        let (no, nv) = (4, 3);
        let x = |i: usize, a: usize, j: usize, b: usize| f(((i * no + j) * nv + a) * nv + b);
        let cols = npair_strict(nv);
        let mut all = Vec::new();
        for range in [(0, 1), (1, 4)] {
            let mut data = vec![0.0; strict_panel_elems(no, nv, range)];
            let mut panel = StrictPanel {
                range,
                no,
                nv,
                data: &mut data,
            };
            for i in 0..no {
                let Some((l0, l1)) = panel.columns_of(i) else {
                    continue;
                };
                let src = Array2::from_shape_fn((nv, (l1 - l0) * nv), |(a, q)| {
                    x(i, a, l0 + q / nv, q % nv)
                });
                panel.add(i, l0, src.view());
            }
            all.extend(data);
        }
        let r = Residency {
            tier: Tier::Disk,
            panel_rows: 1,
        };
        let mut t = PanelStore::new(npair_strict(no), cols, "test R", &r).unwrap();
        t.write_rows(0, &all).unwrap();
        t.finish_writes().unwrap();
        let (mut buf, mut slab) = (Vec::new(), Array2::zeros((nv, nv)));
        for i in 0..no {
            for j in 0..no {
                let held = strict_slab(&t, (no, nv), (i, j), &mut buf, &mut slab).unwrap();
                assert_eq!(held, i != j);
                if !held {
                    continue;
                }
                for a in 0..nv {
                    for b in 0..nv {
                        let want = x(i, a, j, b) - x(j, a, i, b) - x(i, b, j, a) + x(j, b, i, a);
                        assert!((slab[[a, b]] - want).abs() < 1e-14, "{i}{j}{a}{b}");
                    }
                }
            }
        }
    }
}
