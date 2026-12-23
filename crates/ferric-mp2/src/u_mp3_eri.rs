//! The MO integrals of the third-order doubles methods
//! ([`crate::opmp3_closed_shell`], [`crate::u_mp3`]), one ring kernel or one
//! ladder at a time.
//!
//! Every integral is `(pq|rs)` with `p, q` of one spin and `r, s` of one spin
//! (chemist integrals vanish otherwise). A closed shell has one spin entry, a
//! spin-blocked reference two. Two sources give the same integrals:
//!
//! - **RI**: `(pq|rs) = Σ_P B^P_pq B^P_rs` with `B = L⁻¹ (P|pq)`: `B_oo` and
//!   `B_ov` in memory, `B_vv` as [`Panels`] of aux rows (in memory, on disk,
//!   or recomputed from the AO integrals on every read).
//! - **Exact**: the dense AO tensor of [`ferric_integrals::dense_eri::dense_ao_eri`],
//!   transformed one index at a time ([`exact_mo_block`]).

use crate::mo_factors::MoPair;
use crate::panel_contract::{dressed_blocks_from, dressed_factor_panels_built, AoRows};
use crate::third_order::{ring_grid, Widths};
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_tensors::contract::ladder::VvSource;
use ferric_tensors::contract::panels::gemm_acc;
use ferric_tensors::grid::{Grid, MIN_FREE_EXTENT};
use ferric_tensors::store::{Panels, Residency, Tier};
use ndarray::{s, Array2, Array4, ArrayView2};
use std::rc::Rc;

/// Occupied or virtual orbital space.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Space {
    /// Active occupied orbitals.
    Occ,
    /// Virtual orbitals.
    Vir,
}

/// Spin index: 0 = α, 1 = β.
pub type SpinIdx = usize;
/// α spin.
pub const ALPHA: SpinIdx = 0;
/// β spin.
pub const BETA: SpinIdx = 1;

/// One spin's active occupied and virtual orbitals.
#[derive(Debug, Clone)]
pub struct SpinOrbitals {
    /// Active occupied MO coefficients, `(nbas, nocc)`.
    pub c_occ: Array2<f64>,
    /// Virtual MO coefficients, `(nbas, nvir)`.
    pub c_vir: Array2<f64>,
    /// Active occupied orbital energies (Hartree).
    pub e_occ: Vec<f64>,
    /// Virtual orbital energies (Hartree).
    pub e_vir: Vec<f64>,
}

impl SpinOrbitals {
    /// Coefficients of `space`.
    pub fn coeffs(&self, space: Space) -> &Array2<f64> {
        match space {
            Space::Occ => &self.c_occ,
            Space::Vir => &self.c_vir,
        }
    }

    /// Number of orbitals in `space`.
    pub fn n(&self, space: Space) -> usize {
        self.coeffs(space).ncols()
    }
}

/// `xᵀ · c` for `x` viewed as `(n, rest)`: contracts the leading index and
/// moves the new index to the back, `[μ, rest] → [rest, p]`.
fn rotate_transform(x: ArrayView2<f64>, c: &Array2<f64>) -> Array2<f64> {
    let mut y = Array2::zeros((x.ncols(), c.ncols()));
    gemm_acc(1.0, x.t(), c.view(), &mut y.view_mut());
    y
}

/// Exact `(pq|rs) = Σ C_μp C_νq C_λr C_σs (μν|λσ)` from a dense chemist AO
/// tensor (`ao[((μ·n+ν)·n+λ)·n+σ]`, as [`ferric_integrals::dense_eri::dense_ao_eri`]).
///
/// Four quarter transforms, each contracting the leading index and appending
/// the new one: `[μνλσ] → [νλσ p] → [λσ p q] → [σ p q r] → [p q r s]`. The
/// widest point is two consecutive intermediates ([`exact_block_transient`]).
pub fn exact_mo_block(ao: &[f64], nbas: usize, c: [&Array2<f64>; 4]) -> Array4<f64> {
    let n = nbas;
    let dims = [c[0].ncols(), c[1].ncols(), c[2].ncols(), c[3].ncols()];
    let x0 = ArrayView2::from_shape((n, n * n * n), ao).expect("dense AO ERI is nbas⁴");
    let y1 = rotate_transform(x0, c[0]);
    let y2 = {
        let v = y1
            .view()
            .into_shape_with_order((n, n * n * dims[0]))
            .expect("y1");
        rotate_transform(v, c[1])
    };
    drop(y1);
    let y3 = {
        let v = y2
            .view()
            .into_shape_with_order((n, n * dims[0] * dims[1]))
            .expect("y2");
        rotate_transform(v, c[2])
    };
    drop(y2);
    let y4 = {
        let v = y3
            .view()
            .into_shape_with_order((n, dims[0] * dims[1] * dims[2]))
            .expect("y3");
        rotate_transform(v, c[3])
    };
    drop(y3);
    y4.into_shape_with_order((dims[0], dims[1], dims[2], dims[3]))
        .expect("block shape")
}

/// Elements co-resident at the widest point of [`exact_mo_block`]: the max
/// over consecutive intermediate pairs `y_k + y_{k+1}` (the AO input is held
/// by the caller and not counted).
pub fn exact_block_transient(nbas: usize, d: [usize; 4]) -> usize {
    let n = nbas;
    let y1 = n.saturating_pow(3).saturating_mul(d[0]);
    let y2 = n
        .saturating_pow(2)
        .saturating_mul(d[0])
        .saturating_mul(d[1]);
    let y3 = n
        .saturating_mul(d[0])
        .saturating_mul(d[1])
        .saturating_mul(d[2]);
    let y4 = d[0]
        .saturating_mul(d[1])
        .saturating_mul(d[2])
        .saturating_mul(d[3]);
    y1.saturating_add(y2)
        .max(y2.saturating_add(y3))
        .max(y3.saturating_add(y4))
}

/// Plan label of the `B_vv` store of a closed shell.
pub(crate) const VV_LABEL: &str = "B_vv (P|ab), rows P";
/// Plan labels of the two spins' `B_vv` stores. A plan keeps one entry per
/// label, so they must differ.
pub(crate) const VV_SPIN_LABELS: [&str; 2] = ["B_vv aa (P|ab), rows P", "B_vv bb (P|ab), rows P"];

/// The dressed RI factors of one spin, `naux` rows `P` each.
pub(crate) struct SpinFactors<'a> {
    no: usize,
    nv: usize,
    /// `[P, (i j)]`.
    b_oo: Array2<f64>,
    /// `[P, (i a)]`.
    b_ov: Array2<f64>,
    /// `[P, (a b)]`.
    b_vv: Panels<'a>,
}

/// Where the MO integrals come from (see the module notes).
pub(crate) enum Integrals<'a> {
    /// Factors per spin.
    Ri(Vec<SpinFactors<'a>>),
    /// The dense AO tensor and the orbitals per spin to transform it with.
    Exact {
        ao: Vec<f64>,
        nbas: usize,
        orbs: &'a [SpinOrbitals],
    },
}

/// Occupied `k` of spin `s`, and the spin of the other electron.
pub(crate) type KOfSpin = (SpinIdx, usize);

impl<'a> Integrals<'a> {
    /// The factors of `op` for every spin of `orbs`, dressed with the inverse
    /// Cholesky factor of its metric, from the AO rows of `w.ao_rows` at a
    /// time: `B_ov` and `B_oo` of every spin in one pass, then each `B_vv` at
    /// `vv` ([`dressed_factor_panels_built`]).
    pub(crate) fn ri(
        (obs, aux, op): (&'a PreparedBasis, &'a PreparedBasis, Operator),
        orbs: &[SpinOrbitals],
        w: Widths,
        vv: &[Residency],
    ) -> Result<Self, FerricError> {
        let v2c = ferric_integrals::threeindex::coulomb_metric_2c(op, aux)?;
        let m = Rc::new(crate::rimp2::cholesky_inverse_sqrt(&v2c)?);
        drop(v2c);
        // One set of AO rows feeds every factor: a recomputed one keeps it.
        let recompute = vv.iter().any(|r| r.tier == Tier::Recompute);
        let tier = if recompute {
            Tier::Recompute
        } else {
            Tier::Memory
        };
        let ao = Rc::new(AoRows::for_rows((op, obs, aux), w.ao_rows, tier)?);
        let pairs: Vec<MoPair<'_>> = orbs
            .iter()
            .flat_map(|o| {
                [
                    MoPair::new(&o.c_occ, &o.c_vir),
                    MoPair::new(&o.c_occ, &o.c_occ),
                ]
            })
            .collect();
        let mut blocks = dressed_blocks_from(&ao, &m, &pairs)?.into_iter();
        let mut spins = Vec::with_capacity(orbs.len());
        let labels: &[&str] = if orbs.len() == 1 {
            &[VV_LABEL]
        } else {
            &VV_SPIN_LABELS
        };
        for ((o, &r), label) in orbs.iter().zip(vv).zip(labels) {
            let mut next = || blocks.next().expect("two blocks per spin");
            let (b_ov, b_oo) = (next(), next());
            let vir = (o.c_vir.clone(), o.c_vir.clone());
            let on = (Rc::clone(&ao), Rc::clone(&m));
            spins.push(SpinFactors {
                no: o.n(Space::Occ),
                nv: o.n(Space::Vir),
                b_oo,
                b_ov,
                b_vv: dressed_factor_panels_built(on.0, on.1, vir, label, (r, w.build_rows))?,
            });
        }
        Ok(Integrals::Ri(spins))
    }

    /// The exact integrals of `op` over `orbs`.
    pub(crate) fn exact(
        obs: &PreparedBasis,
        op: Operator,
        orbs: &'a [SpinOrbitals],
    ) -> Result<Self, FerricError> {
        Ok(Integrals::Exact {
            ao: ferric_integrals::dense_eri::dense_ao_eri(obs, op)?,
            nbas: obs.nbasis(),
            orbs,
        })
    }

    /// Active occupied and virtual orbitals of spin `s`.
    pub(crate) fn dims(&self, s: SpinIdx) -> (usize, usize) {
        match self {
            Integrals::Ri(f) => (f[s].no, f[s].nv),
            Integrals::Exact { orbs, .. } => (orbs[s].n(Space::Occ), orbs[s].n(Space::Vir)),
        }
    }

    /// `(kc|jb)` as `[c, (j b)]`: `k, c` of spin `s` and `j, b` of spin `t`.
    pub(crate) fn ov_ov(&self, (s, k): KOfSpin, t: SpinIdx) -> Array2<f64> {
        match self {
            Integrals::Ri(f) => {
                let nv = f[s].nv;
                let mut g = Array2::zeros((nv, f[t].b_ov.ncols()));
                gemm_acc(
                    1.0,
                    f[s].b_ov.slice(s![.., k * nv..(k + 1) * nv]).t(),
                    f[t].b_ov.view(),
                    &mut g.view_mut(),
                );
                g
            }
            Integrals::Exact { ao, nbas, orbs } => {
                let (l, r) = (&orbs[s], &orbs[t]);
                let ck = l.c_occ.slice(s![.., k..k + 1]).to_owned();
                into_matrix(exact_mo_block(
                    ao,
                    *nbas,
                    [&ck, &l.c_vir, &r.c_occ, &r.c_vir],
                ))
            }
        }
    }

    /// `(ja|kb)` of one spin as `[(j a), b]`: [`ov_ov`](Self::ov_ov) with the
    /// pair `k, b` last, as the closed-shell amplitude columns read it.
    pub(crate) fn ov_ov_last(&self, k: usize) -> Array2<f64> {
        match self {
            Integrals::Ri(f) => {
                let f = &f[0];
                let mut out = Array2::zeros((f.b_ov.ncols(), f.nv));
                gemm_acc(
                    1.0,
                    f.b_ov.t(),
                    f.b_ov.slice(s![.., k * f.nv..(k + 1) * f.nv]),
                    &mut out.view_mut(),
                );
                out
            }
            Integrals::Exact { .. } => {
                let g = self.ov_ov((0, k), 0);
                g.t().as_standard_layout().into_owned()
            }
        }
    }

    /// `(kj|bc)` for `k` in `ks` as `[(k j), (b c)]`: `k, j` of spin `s` and
    /// `b, c` of spin `t`, formed in the blocks of [`ring_grid`]: a `k` has the
    /// same bits in every batch of whole blocks. RI: one `B_vv` pass for the
    /// whole batch.
    pub(crate) fn oo_vv(
        &mut self,
        (s, ks): (SpinIdx, (usize, usize)),
        t: SpinIdx,
    ) -> Result<Array2<f64>, FerricError> {
        let (no, _) = self.dims(s);
        let grid = ring_grid(no);
        match self {
            Integrals::Ri(f) => {
                let (b_oo, b_vv) = if s == t {
                    let SpinFactors { b_oo, b_vv, .. } = &mut f[s];
                    (&*b_oo, b_vv)
                } else {
                    let (lo, hi) = f.split_at_mut(s.max(t));
                    if s < t {
                        (&lo[s].b_oo, &mut hi[0].b_vv)
                    } else {
                        (&hi[0].b_oo, &mut lo[t].b_vv)
                    }
                };
                let lhs = b_oo.slice(s![.., ks.0 * no..ks.1 * no]);
                let mut out = Array2::zeros((lhs.ncols(), b_vv.cols()));
                let rows = Grid::new(no * no, grid.block() * no);
                let naux = lhs.nrows();
                b_vv.for_each_panel(|p0, panel| {
                    for (lo, hi) in Grid::aux(naux).within(p0, p0 + panel.nrows()) {
                        let l = lhs.slice(s![lo..hi, ..]);
                        let r = panel.slice(s![lo - p0..hi - p0, ..]);
                        let at = (ks.0 * no, 2 * MIN_FREE_EXTENT);
                        rows.par_gemm_rows(at, 1.0, &l.t(), &r, 1.0, out.view_mut());
                    }
                    Ok(())
                })?;
                Ok(out)
            }
            Integrals::Exact { ao, nbas, orbs } => {
                let (l, r) = (&orbs[s], &orbs[t]);
                let nv = r.n(Space::Vir);
                let mut out = Array2::zeros(((ks.1 - ks.0) * no, nv * nv));
                for (lo, hi) in grid.within(ks.0, ks.1) {
                    let ck = l.c_occ.slice(s![.., lo..hi]).to_owned();
                    let c = [&ck, &l.c_occ, &r.c_vir, &r.c_vir];
                    out.slice_mut(s![(lo - ks.0) * no..(hi - ks.0) * no, ..])
                        .assign(&into_matrix(exact_mo_block(ao, *nbas, c)));
                }
                Ok(out)
            }
        }
    }

    /// `(ik|jl)` as `[(i k), (j l)]`: `i, k` of spin `s` and `j, l` of spin
    /// `t`.
    pub(crate) fn oo_oo(&self, s: SpinIdx, t: SpinIdx) -> Array2<f64> {
        match self {
            Integrals::Ri(f) => {
                let (l, r) = (&f[s].b_oo, &f[t].b_oo);
                let mut img = Array2::zeros((l.ncols(), r.ncols()));
                gemm_acc(1.0, l.t(), r.view(), &mut img.view_mut());
                img
            }
            Integrals::Exact { ao, nbas, orbs } => {
                let (l, r) = (&orbs[s].c_occ, &orbs[t].c_occ);
                into_matrix(exact_mo_block(ao, *nbas, [l, l, r, r]))
            }
        }
    }

    /// `f` on the source of the ladder integrals `(ac|bd)`, `b, d` of spin `s`
    /// and `a, c` of spin `t`. The exact ones are held whole while `f` runs.
    pub(crate) fn with_vv<R>(
        &mut self,
        s: SpinIdx,
        t: SpinIdx,
        f: impl FnOnce(VvSource<'_, 'a>) -> Result<R, FerricError>,
    ) -> Result<R, FerricError> {
        match self {
            Integrals::Ri(spins) if s == t => f(VvSource::Same(&mut spins[s].b_vv)),
            Integrals::Ri(spins) => {
                let (lo, hi) = spins.split_at_mut(s.max(t));
                let (first, second) = (&mut lo[s.min(t)].b_vv, &mut hi[0].b_vv);
                let (inner, outer) = if s < t {
                    (first, second)
                } else {
                    (second, first)
                };
                f(VvSource::Mixed { outer, inner })
            }
            Integrals::Exact { ao, nbas, orbs } => {
                let (l, r) = (&orbs[s].c_vir, &orbs[t].c_vir);
                let v = into_matrix(exact_mo_block(ao, *nbas, [l, l, r, r]));
                f(VvSource::Dense(v.view()))
            }
        }
    }

    /// The `B_vv` panels of the only spin of a closed-shell RI source, for the
    /// pair-packed ladder.
    pub(crate) fn b_vv(&mut self) -> Result<&mut Panels<'a>, FerricError> {
        match self {
            Integrals::Ri(f) => Ok(&mut f[0].b_vv),
            Integrals::Exact { .. } => Err(FerricError::General(
                "the closed-shell third-order route is RI only".into(),
            )),
        }
    }
}

/// `[p, q, r, s]` as `[(p q), (r s)]`.
fn into_matrix(b: Array4<f64>) -> Array2<f64> {
    let (n0, n1, n2, n3) = b.dim();
    b.into_shape_with_order((n0 * n1, n2 * n3))
        .expect("standard layout")
}
