//! A pair-major tensor that memory does not hold: its `ν ≤ μ` half kept in
//! bands of aux rows (in memory, on scratch disk, or recomputed) and
//! contracted one band at a time.
//!
//! Every element is the resident tensor's bit for bit: the same pair screen,
//! integrals and dressing calls, a contiguous range of shells (a panel) at a
//! time. A band read back is an ordinary [`PairMajor`] of its rows, so J and K
//! are the resident builds with their sum over `P` split at the bands. The
//! local route plans once, from the column norms of all the rows (kept here,
//! also the resident tensor's bits), so its groups, its truncation and its
//! bound are the resident tensor's too. Only the order of the sums over `P`
//! differs.
//!
//! The rows of a band and the shells of a panel are set by the tensor's shape
//! and the numeric budget, never by free memory or the thread count; which
//! tier holds the half changes no bit.

use super::{mirror_upper, LowerColumns, PairLayout, PairMajor};
use crate::fock_assembly::JkBudget;
use ferric_core::memory::pool::{try_reserve_global, Reservation};
use ferric_core::parallel::ParallelContext;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_integrals::three_index_source::JkStorage;
use ferric_tensors::store::{scratch, RaggedStore, Tier};
use ndarray::{s, Array2, ArrayViewMut3};
use rayon::prelude::*;
use std::sync::{Arc, Mutex, PoisonError};

/// Name of the store in messages.
const WHAT: &str = "DF pair-major tensor bands";

/// How a banded tensor is cut and kept, decided before its metric is
/// factorised.
pub(super) struct BandPlan {
    /// Aux rows per band.
    rows: usize,
    /// Shell panels the set-up fills and dresses one after the other.
    panels: Vec<(usize, usize)>,
    tier: Tier,
    /// The half when it is in memory, and one band beside its read buffers.
    charge: Option<Reservation>,
}

impl BandPlan {
    /// The plan for `held` dressed rows of `layout`, filled from `naux` aux
    /// functions. A band with its read buffers, and a panel with its dressed
    /// copy, each take a third of the numeric budget (at least one row and
    /// one shell, so any budget runs). The charges are soft.
    pub(super) fn new(layout: &PairLayout, held: usize, naux: usize, budget: JkBudget) -> Self {
        let third = budget.numeric.bytes / 3;
        // One band's tensor and two read buffers of its half.
        let row = (layout.stored() + 2 * layout.stored_lower()) * 8;
        let rows = (third / row.max(1)).clamp(1, held.max(1));
        let nsh = layout.shell_dims.len();
        let filled = 2 * layout.stored_lower() * naux * 8;
        let parts = filled.div_ceil(third.max(1)).clamp(1, nsh.max(1));
        let panels = layout
            .split_shells((0, nsh), parts)
            .into_iter()
            .filter(|p| p.0 < p.1)
            .collect();
        let (half, work) = (layout.stored_lower() * held * 8, rows * row);
        let on_disk = || {
            let fits = scratch::free_bytes(&scratch::scratch_dir())
                .is_none_or(|free| scratch::disk_fits(half as u64, free));
            if fits {
                Tier::Disk
            } else {
                Tier::Recompute
            }
        };
        let (tier, charge) = match budget.storage {
            JkStorage::Disk => (Tier::Disk, None),
            JkStorage::Direct => (Tier::Recompute, None),
            JkStorage::Auto | JkStorage::Memory | JkStorage::Split => {
                let all = half.saturating_add(work);
                match (all <= budget.numeric.bytes.min(budget.live))
                    .then(|| try_reserve_global(WHAT, all))
                    .flatten()
                {
                    Some(charge) => (Tier::Memory, Some(charge)),
                    None => (on_disk(), None),
                }
            }
        };
        Self {
            rows,
            panels,
            tier,
            charge: charge.or_else(|| try_reserve_global(WHAT, work)),
        }
    }

    /// The pool charge, for the tensor's lifetime.
    pub(super) fn into_charge(self) -> Option<Reservation> {
        self.charge
    }

    /// What the record of choices says of it.
    pub(super) fn describe(&self) -> String {
        let place = match self.tier {
            Tier::Memory => "in memory",
            Tier::Disk => "on disk",
            Tier::Recompute => "recomputed",
        };
        format!(
            "the pair-major tensor, half of it kept {place} and read {} aux rows at a time",
            self.rows
        )
    }
}

/// The metric factor a tensor is dressed with.
#[derive(Clone, Copy)]
pub(super) enum Factor<'a> {
    /// The triangular `L⁻¹` ([`LowerColumns::dress`]).
    Cholesky(&'a Array2<f64>),
    /// The `modes × naux` factor of the kept eigenmodes
    /// ([`LowerColumns::dress_modes`]).
    Modes(&'a Array2<f64>),
}

impl<'a> Factor<'a> {
    fn matrix(self) -> &'a Array2<f64> {
        match self {
            Factor::Cholesky(m) | Factor::Modes(m) => m,
        }
    }

    /// Dressed rows it gives.
    pub(super) fn rows(self) -> usize {
        self.matrix().nrows()
    }

    /// The same kind of factor, held by `m`.
    pub(super) fn of(self, m: &Array2<f64>) -> Factor<'_> {
        match self {
            Factor::Cholesky(_) => Factor::Cholesky(m),
            Factor::Modes(_) => Factor::Modes(m),
        }
    }

    /// Refuse a factor whose shape does not fit `naux` aux functions.
    pub(super) fn check(self, what: &str, naux: usize) -> Result<(), FerricError> {
        match self {
            Factor::Cholesky(m) => super::check_factor(what, m, naux),
            Factor::Modes(m) if m.ncols() == naux => Ok(()),
            Factor::Modes(m) => Err(FerricError::General(format!(
                "{what}: the metric factor is {:?}, expected {naux} columns",
                m.dim()
            ))),
        }
    }

    /// Rank 0's factor on every rank. The broadcast needs one count on all of
    /// them (another is an MPI type error or a hang), so the shape is agreed
    /// before it. A collective.
    pub(super) fn root_copy(
        self,
        ctx: &ParallelContext,
        naux: usize,
        what: &str,
    ) -> Result<Array2<f64>, FerricError> {
        super::agree_ok(ctx, self.check(what, naux), what)?;
        let (hi, lo) = ctx.all_reduce_extremes(self.rows() as f64);
        if hi != lo {
            return Err(FerricError::General(format!(
                "{what}: the ranks' factors have {lo} to {hi} rows"
            )));
        }
        let mut m = self.matrix().as_standard_layout().into_owned();
        ctx.broadcast_from_root(m.as_slice_mut().expect("standard layout"));
        Ok(m)
    }

    /// `raw` dressed.
    pub(super) fn dress(
        self,
        mut raw: LowerColumns,
        layout: &PairLayout,
    ) -> Result<LowerColumns, FerricError> {
        match self {
            Factor::Cholesky(linv) => raw.dress(layout, linv).map(|()| raw),
            Factor::Modes(m) => raw.dress_modes(layout, m),
        }
    }
}

/// The dressed `ν ≤ μ` columns of the shells `panel`, every row.
fn dressed_panel(
    op: Operator,
    bases: (&PreparedBasis, &PreparedBasis),
    layout: &PairLayout,
    panel: (usize, usize),
    factor: Factor<'_>,
) -> Result<LowerColumns, FerricError> {
    use ferric_core::timing::Stage;
    let t = Stage::start("dfpair:fill");
    let raw = LowerColumns::fill(op, bases, layout, panel)?;
    t.end();
    let t = Stage::start("dfpair:dress");
    let dressed = factor.dress(raw, layout);
    t.end();
    dressed
}

/// The bands of a [`PairMajor`] that holds no tensor of its own.
pub(super) struct Bands {
    /// Row `b · panels + s`: the `ν ≤ μ` columns of panel `s`, band `b`'s aux
    /// rows of each, as [`LowerColumns::pack_bands`] writes them.
    store: RaggedStore<'static>,
    /// Aux rows of each band, in the whole fit's numbering.
    cuts: Vec<(usize, usize)>,
    panels: Vec<(usize, usize)>,
    /// Norm over every held row of each stored column; emptied once
    /// [`PairMajor::share_norms`] has those over every rank's rows.
    pub(super) norms: Vec<f64>,
    /// The band [`PairMajor::unpack_square`] read last: its blocks are
    /// smaller than a band. Dropped by the next J or K, so one band is held.
    unpacked: Mutex<Option<(usize, PairMajor)>>,
}

impl Bands {
    /// Fill, dress and store the rows `held` of the tensor.
    pub(super) fn build(
        op: Operator,
        (obs, dfbs): (&PreparedBasis, &PreparedBasis),
        layout: &Arc<PairLayout>,
        held: (usize, usize),
        factor: Factor<'_>,
        plan: &BandPlan,
    ) -> Result<Self, FerricError> {
        if !layout.matches(obs) {
            return Err(FerricError::General(
                "pair-major bands: the layout was built for another orbital basis".into(),
            ));
        }
        let cuts: Vec<(usize, usize)> = (held.0..held.1)
            .step_by(plan.rows)
            .map(|p| (p, (p + plan.rows).min(held.1)))
            .collect();
        let panels = plan.panels.clone();
        let ns = panels.len();
        let lens: Vec<usize> = cuts
            .iter()
            .flat_map(|&(p0, p1)| panels.iter().map(move |&s| (s, p1 - p0)))
            .map(|(shells, w)| layout.lower_in(shells) * w)
            .collect();
        let mut kept = match plan.tier {
            // No rows (more ranks than aux functions): nothing to keep.
            _ if cuts.is_empty() => Some(RaggedStore::new(&lens, ns, WHAT, Tier::Memory)?),
            Tier::Recompute => None,
            tier => Some(RaggedStore::new(&lens, ns, WHAT, tier)?),
        };
        let mut norms = vec![0.0f64; layout.stored()];
        for (s, &panel) in panels.iter().enumerate() {
            let cols = dressed_panel(op, (obs, dfbs), layout, panel, factor)?;
            cols.norms_into(layout, held, &mut norms);
            if let Some(store) = &mut kept {
                for (b, &cut) in cuts.iter().enumerate() {
                    store.write_row(b * ns + s, &cols.pack_bands(layout, &[cut]))?;
                }
            }
        }
        mirror_upper(layout, 1, &mut norms);
        let store = match kept {
            Some(mut store) => {
                store.finish_writes()?;
                store
            }
            None => {
                let (obs, dfbs) = (obs.duplicate()?, dfbs.duplicate()?);
                let (layout, cuts, panels) = (layout.clone(), cuts.clone(), panels.clone());
                let (m, modes) = match factor {
                    Factor::Cholesky(m) => (m.clone(), false),
                    Factor::Modes(m) => (m.clone(), true),
                };
                RaggedStore::build(&lens, ns, WHAT, Tier::Recompute, move |r, row| {
                    let factor = if modes {
                        Factor::Modes(&m)
                    } else {
                        Factor::Cholesky(&m)
                    };
                    let cols = dressed_panel(op, (&obs, &dfbs), &layout, panels[r % ns], factor)?;
                    row.copy_from_slice(&cols.pack_bands(&layout, &[cuts[r / ns]]));
                    Ok(())
                })?
            }
        };
        Ok(Self {
            store,
            cuts,
            panels,
            norms,
            unpacked: Mutex::new(None),
        })
    }

    /// Bytes of the half in memory.
    pub(super) fn resident_bytes(&self) -> usize {
        match self.store.tier() {
            Tier::Memory => self.store.total() * 8,
            Tier::Disk | Tier::Recompute => 0,
        }
    }

    /// Band `b` of `of`, from its stored half. The band's bytes are in the
    /// plan's charge.
    fn band(&self, of: &PairMajor, b: usize, half: &[f64]) -> PairMajor {
        let layout = of.layout.clone();
        PairMajor::from_lower_band(
            of.naux,
            self.cuts[b],
            layout,
            &self.panels,
            half,
            None::<Reservation>,
        )
    }

    /// `f` on every band in row order, one held at a time.
    pub(super) fn for_each(
        &self,
        of: &PairMajor,
        mut f: impl FnMut(&PairMajor) -> Result<(), FerricError>,
    ) -> Result<(), FerricError> {
        *self.unpacked.lock().unwrap_or_else(PoisonError::into_inner) = None;
        if self.cuts.is_empty() {
            return Ok(());
        }
        let ns = self.panels.len();
        self.store
            .for_each_panel(|r0, _, half| f(&self.band(of, r0 / ns, half)))
    }

    /// [`PairMajor::unpack_square`] of the held rows `[p0, p1)`, from the
    /// bands they fall in.
    pub(super) fn unpack(
        &self,
        of: &PairMajor,
        (p0, p1): (usize, usize),
        mut out: ArrayViewMut3<'_, f64>,
        rows: &mut Vec<f64>,
    ) -> Result<(), FerricError> {
        let (first, ns) = (of.rows.0, self.panels.len());
        let mut last = self.unpacked.lock().unwrap_or_else(PoisonError::into_inner);
        for (b, &(c0, c1)) in self.cuts.iter().enumerate() {
            let (c0, c1) = (c0 - first, c1 - first);
            let (q0, q1) = (p0.max(c0), p1.min(c1));
            if q0 >= q1 {
                continue;
            }
            if last.as_ref().map(|l| l.0) != Some(b) {
                *last = None;
                let mut buf = Vec::new();
                let read = |half: &[f64]| self.band(of, b, half);
                *last = Some((b, self.store.with_rows(b * ns, ns, &mut buf, read)?));
            }
            if let Some((_, t)) = last.as_ref() {
                let part = out.slice_mut(s![q0 - p0..q1 - p0, .., ..]);
                t.unpack_rows(of.rot.as_ref(), (q0 - c0, q1 - c0), part, rows)?;
            }
        }
        Ok(())
    }
}

impl LowerColumns {
    /// The norm over the aux rows `held` of every column, at the column's
    /// place in the whole layout: the sum the resident tensor's norms take,
    /// term by term.
    fn norms_into(&self, layout: &PairLayout, held: (usize, usize), norms: &mut [f64]) {
        let lens: Vec<f64> = self
            .data
            .par_chunks(self.naux.max(1))
            .map(|c| c[held.0..held.1].iter().map(|v| v * v).sum::<f64>().sqrt())
            .collect();
        for (&start, mu) in self.starts.iter().zip(self.mus.0..self.mus.1) {
            let n = layout.lower_count(mu);
            let at = layout.sig_start[mu];
            norms[at..at + n].copy_from_slice(&lens[start..start + n]);
        }
    }
}

impl PairMajor {
    /// The sum over the bands of `partial(band, m)`, each partial written into
    /// a matrix of `out`'s shape and added in band order.
    pub(super) fn sum_bands(
        &self,
        bands: &Bands,
        out: &mut Array2<f64>,
        mut partial: impl FnMut(&PairMajor, &mut Array2<f64>) -> Result<(), FerricError>,
    ) -> Result<(), FerricError> {
        out.fill(0.0);
        let mut part = Array2::<f64>::zeros(out.raw_dim());
        bands.for_each(self, |t| {
            partial(t, &mut part)?;
            *out += &part;
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::{serial, Short};
    use super::*;
    use ferric_core::{basis, mol::Molecule};
    use ferric_integrals::threeindex::coulomb_metric_2c;
    use ndarray::Array3;

    /// The banded tensor against the resident one on every tier, by the
    /// Cholesky and the rectangular factor: the same elements, column norms
    /// and local bound to the bit, and J, the dense K and the local K to
    /// rounding, where the local route truncates far above it.
    ///
    /// MUTATION: plan the local route in each band from the band's own norms
    /// (pass `tol` to `build_k_occ_stored` in the band loop): the local K
    /// goes RED. Skip `mirror_upper` of the norms: the norms go RED.
    #[test]
    fn a_banded_tensor_is_the_resident_one() {
        let xyz: String = (0..4)
            .map(|k| {
                let x = 2.85 * k as f64;
                format!("O {x} 0 0\nH {} 0 0\nH {} 0.93 0\n", x + 0.957, x - 0.24)
            })
            .collect();
        let mol = Molecule::parse_xyz(&format!("12\n\n{xyz}"), 0, 1).unwrap();
        let prep = |name| PreparedBasis::new(&mol, &basis::bundled(name).unwrap()).unwrap();
        let (obs, dfbs) = (prep("cc-pvdz"), prep("def2-universal-jkfit"));
        let op = Operator::coulomb();
        let v = coulomb_metric_2c(op, &dfbs).unwrap();
        let linv = ferric_core::linalg::cholesky_inverse_lower(&v).unwrap();
        let q = ferric_integrals::three_index_source::pair_screen::aux_schwarz_max(&v);
        let level = Some(ferric_integrals::contraction_rotation::RotationLevel::Ogc);
        let (n, naux, ctx) = (obs.nbasis(), dfbs.nbasis(), serial());
        let c = Array2::from_shape_fn((n, 20), |(i, j)| {
            let d = (i as f64 - (j * n / 20) as f64).abs() / 6.0;
            (((i * 7 + j * 13 + 3) % 17) as f64 / 17.0 - 0.45) * (-d).exp()
        });
        let d = c.dot(&c.t());
        // A rectangular factor: the triangular one without its last rows.
        let modes = linv.slice(s![..naux - 5, ..]).to_owned();
        for square in [true, false] {
            let rows = if square { naux } else { naux - 5 };
            let build = |bytes: Option<usize>, storage| {
                let mut plan = PairMajor::plan_layout(op, (&obs, &dfbs), (q, 1e-8), level).unwrap();
                let mut budget = JkBudget::explicit(bytes.unwrap_or(usize::MAX / 4));
                budget.storage = storage;
                match bytes {
                    None => plan.hold(&ctx, budget, rows).unwrap(),
                    Some(b) => plan.band(&ctx, budget, rows, ("test-bands", Short::Budget(b))),
                }
                if square {
                    plan.build(&linv).unwrap()
                } else {
                    plan.build_modes(&modes).unwrap()
                }
            };
            let whole = build(None, JkStorage::Auto);
            assert!(!whole.is_banded() && whole.is_rotated());
            let jk = |t: &PairMajor, tol| {
                let (mut j, mut k) = (Array2::zeros((n, n)), Array2::zeros((n, n)));
                t.build_j(&d, &mut j).unwrap();
                t.build_k_occ_banded_tol(&c, &mut k, 1 << 20, tol).unwrap();
                (j, k)
            };
            let max = |a: &Array2<f64>, b: &Array2<f64>| {
                assert!(a.iter().chain(b).all(|v| v.is_finite()));
                a.iter()
                    .zip(b)
                    .fold(0.0, |m, (x, y)| f64::max(m, (x - y).abs()))
            };
            let tol = 1e-2;
            let ((j0, k0), (_, l0)) = (jk(&whole, None), jk(&whole, Some(tol)));
            let cut = max(&k0, &l0);
            assert!(cut > 1e-9, "vacuous: the local route moves K by {cut:e}");
            let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            for (storage, tier) in [
                (JkStorage::Auto, Tier::Memory),
                (JkStorage::Disk, Tier::Disk),
                (JkStorage::Direct, Tier::Recompute),
            ] {
                let t = build(Some(whole.bytes()), storage);
                let bands = t.bands.as_ref().expect("banded");
                assert_eq!(bands.store.tier(), tier);
                assert!(bands.cuts.len() > 1, "one band only");
                assert!(t.bytes() < whole.bytes());
                assert!(
                    bits(&bands.norms) == bits(whole.column_norms()),
                    "{tier:?} square {square}: the column norms"
                );
                let ((j, k), (_, l)) = (jk(&t, None), jk(&t, Some(tol)));
                for (what, a, b) in [("J", &j, &j0), ("K", &k, &k0), ("local K", &l, &l0)] {
                    let err = max(a, b);
                    assert!(err < 1e-11, "{tier:?} square {square}: {what} {err:e}");
                }
                let bound = |t: &PairMajor| t.local_bound_for_test(&c, tol).map(f64::to_bits);
                assert!(bound(&t).is_some() && bound(&t) == bound(&whole));
                // Blocks that cross the bands.
                let step = rows / 3 + 1;
                for p0 in (0..rows).step_by(step) {
                    let p1 = (p0 + step).min(rows);
                    let block = |t: &PairMajor| {
                        let mut out = Array3::zeros((p1 - p0, n, n));
                        t.unpack_square(p0, p1, &mut out, &mut Vec::new()).unwrap();
                        out
                    };
                    let (a, b) = (block(&t), block(&whole));
                    let err = a
                        .iter()
                        .zip(&b)
                        .fold(0.0, |m, (x, y)| f64::max(m, (x - y).abs()));
                    assert!(
                        err < 1e-12,
                        "{tier:?} square {square}: rows {p0}..{p1} {err:e}"
                    );
                }
            }
        }
    }
}
