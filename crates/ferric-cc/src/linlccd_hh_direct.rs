//! LinLCCD(hh) and drivers-only solved without iterating.
//!
//! The hh equation couples only occupied pairs: for each `(a,b)`
//!
//! ```text
//! (M − (ε_a + ε_b)) T^ab = V^ab,   M_ij,kl = δ_ij,kl (ε_i + ε_j) − (ik|jl)
//! ```
//!
//! with `V_ij^ab = (ia|jb)` (`book/src/16-coupled-cluster/05-linlccd.md#linlccd-hh-direct`).
//! `M` is symmetric and the same for every `(a,b)`, so one eigendecomposition
//! `M = U λ Uᵀ` of size `o²` gives the solution the Jacobi/DIIS iteration
//! converges to,
//!
//! ```text
//! T^ab = U [ (Uᵀ V^ab) / (λ − ε_a − ε_b) ],
//! ```
//!
//! at two `o⁴v²` GEMMs, one iteration's hh ladder being one of them. Without
//! the ladder `M` is diagonal and `T = V / D`.
//!
//! # Spin blocks
//!
//! Open shells have the same equation three times
//! (`#linlccd-hh-direct-open-shell` there): the opposite-spin block, with
//! `V = (ia|JB)` and `W = (ik|JL)` over all pairs, and per spin the
//! antisymmetrized block over `i<j`, `a<b`, with `V = (ia|jb) − (ib|ja)` and
//! `W = (ik|jl) − (il|jk)`. [`solve_spin_block`](crate::linlccd_hh_direct::solve_spin_block) does each; the closed-shell
//! [`solve`](crate::linlccd_hh_direct::solve) is the all-pairs block with both factors equal and its own energy
//! formula.
//!
//! # Memory
//!
//! `(a,b)` are independent, so `V` is formed from `B_ov`, solved and dropped a
//! panel of virtuals `a` at a time. Held for the solve: `T`, which is the
//! result (`o²v²`), `B_ov`, `U` (`o⁴`) and the panel buffers. There are no
//! denominators, no residual and no DIIS history. `T` in one panel is filled
//! in place beside two buffers of its size; in several, each of the three
//! buffers holds `o²·(panel)·v`. Nothing here needs scratch disk; the AO
//! 3-index tensor of the setup is on the tensor store.
//!
//! Every GEMM and every partial sum of the energy runs on one panel, so its
//! height moves the last digits. It is every virtual when the buffers fit the
//! numeric budget (one GEMM over the panel is the fastest on several threads),
//! else the first halving that fits (`panel_rows`); free memory lowers it
//! further only where the run would otherwise be refused. `choose_panels`
//! records it.

use crate::linlccd::{LadderVariant, LinLccdShape};
use ferric_core::memory::plan::{widest_fitting, Lifetime, MemoryPlan, F64_BYTES};
use ferric_core::memory::{choices, resolve_numeric_budget};
use ferric_core::FerricError;
use ferric_mp2::mo_transform::{dressed_setup_elems, AoSetup};
use ferric_tensors::einsum_dyn_into;
use ndarray::{s, Array2, Array4, ArrayD, ArrayView3, ArrayViewD, ArrayViewMutD, Axis, Ix3, IxDyn};
use ndarray_linalg::{Eigh, UPLO};
use rayon::prelude::*;

/// The orbital pairs a block's rows `(i,j)` and columns `(a,b)` run over.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PairKind {
    /// Every pair, the first index slowest: opposite spin, or closed shell.
    All,
    /// `i<j` and `a<b`: same spin, antisymmetrized.
    Strict,
}

impl PairKind {
    /// Pairs `(p,q)` with `p` below `p1`, `q` over `n` orbitals.
    fn below(self, p1: usize, n: usize) -> usize {
        match self {
            Self::All => p1.saturating_mul(n),
            Self::Strict => (0..p1.min(n)).map(|p| n - 1 - p).sum(),
        }
    }

    /// The pairs `(p,q)` with `p` in `p0..p1`, in storage order.
    fn pairs(self, p0: usize, p1: usize, n: usize) -> impl Iterator<Item = (usize, usize)> {
        (p0..p1).flat_map(move |p| (self.partners(p)..n).map(move |q| (p, q)))
    }

    /// The first partner of `p`.
    fn partners(self, p: usize) -> usize {
        match self {
            Self::All => 0,
            Self::Strict => p + 1,
        }
    }
}

/// The auxiliary functions of a spin block, and the occupied and virtual
/// orbitals of its first and second index.
#[derive(Clone, Copy)]
pub(crate) struct Extents {
    pub(crate) naux: usize,
    pub(crate) no: [usize; 2],
    pub(crate) nv: [usize; 2],
}

/// The [`Extents`] of the one block of a closed shell.
pub(crate) fn extents(shape: LinLccdShape) -> Extents {
    Extents {
        naux: shape.naux,
        no: [shape.no; 2],
        nv: [shape.nv; 2],
    }
}

/// f64 of the buffer of `V` of one panel, `packed` of them its own: in several
/// panels the panel's part of `B` is packed there first, which can be longer.
fn driver_elems(at: Extents, rows: usize, packed: usize) -> usize {
    if rows >= at.nv[0] {
        return packed;
    }
    packed.max(at.naux.saturating_mul(at.no[0]).saturating_mul(rows))
}

/// f64 of the panel buffers at `rows` virtuals `a` per panel: the GEMM image,
/// `V` ([`driver_elems`]) and, in several panels, `T` of one panel.
pub(crate) fn buffer_elems(kind: PairKind, at: Extents, rows: usize) -> usize {
    let Extents { no, nv, .. } = at;
    let image = no[0]
        .saturating_mul(no[1])
        .saturating_mul(nv[1])
        .saturating_mul(rows.min(nv[0]));
    let packed = kind
        .below(no[0], no[1])
        .saturating_mul(kind.below(rows.min(nv[0]), nv[1]));
    let part = if rows >= nv[0] { 0 } else { packed };
    image
        .saturating_add(driver_elems(at, rows, packed))
        .saturating_add(part)
}

/// `(a,b)` columns a halved panel has at least, where memory allows: enough for
/// its GEMMs to run near the speed of a wider one.
const PANEL_COLUMNS: usize = 8192;

/// Virtuals `a` a halved panel has at least, where memory allows.
const PANEL_VIRTUALS: usize = 32;

/// Virtuals `a` per panel, at most `most`: the first of `most`, its half, its
/// quarter and so on whose buffers fit in `spare` f64. The halving stops at
/// [`PANEL_COLUMNS`] and [`PANEL_VIRTUALS`]; below that it is the most that fit,
/// at least one.
pub(crate) fn panel_rows(kind: PairKind, at: Extents, spare: usize, most: usize) -> usize {
    let nv = at.nv;
    let fits = |rows: usize| buffer_elems(kind, at, rows) <= spare;
    let most = most.min(nv[0]);
    let least = PANEL_COLUMNS
        .div_ceil(nv[1].max(1))
        .max(PANEL_VIRTUALS)
        .min(most);
    let mut halves = std::iter::successors(Some(most), |&r| {
        (r > least).then(|| r.div_ceil(2).max(least))
    });
    // All virtuals in one panel need one buffer less than their widest split,
    // so the search below starts under the narrowest half.
    halves
        .find(|&rows| fits(rows))
        .unwrap_or_else(|| widest_fitting(least.saturating_sub(1), fits))
}

/// [`panel_rows`] of a run holding `held` f64 beside the buffers: at the numeric
/// budget of `explicit`, lowered where the `live` bytes do not hold that.
/// Recorded at `site`.
pub(crate) fn choose_panels(
    site: &'static str,
    kind: PairKind,
    extents: Extents,
    held: usize,
    (explicit, live): (Option<usize>, usize),
) -> usize {
    let nv = extents.nv;
    if nv[0] == 0 {
        return 0;
    }
    let budget = resolve_numeric_budget(explicit);
    let at = |bytes: usize, most: usize| {
        let spare = (bytes / F64_BYTES).saturating_sub(held);
        panel_rows(kind, extents, spare, most)
    };
    let want = at(budget.bytes, nv[0]);
    let rows = at(live, want);
    let chosen = format!("panels of {rows} of {} virtuals", nv[0]);
    let gb = |rows: usize| {
        let need = held.saturating_add(buffer_elems(kind, extents, rows));
        need.saturating_mul(F64_BYTES) as f64 / 1e9
    };
    if rows < want {
        let what = format!("the {:.3} GB of panels of {want}", gb(want));
        choices::record_short(site, chosen, budget, &what);
    } else if want < nv[0] {
        let why = format!(
            "panels of {} need {:.3} GB, {:.3} GB are there",
            nv[0],
            gb(nv[0]),
            budget.bytes as f64 / 1e9
        );
        choices::record_narrowed(site, chosen, budget, why);
    } else {
        choices::record(site, chosen, budget);
    }
    rows
}

/// f64 the solve holds beside its panel buffers: `T`, `B_ov` and, for hh, `U`.
pub(crate) fn held_elems(shape: LinLccdShape, variant: LadderVariant) -> usize {
    let LinLccdShape { no, nv, naux, .. } = shape;
    let (o2, ov) = (no.saturating_mul(no), no.saturating_mul(nv));
    let hh = if variant.needs_oooo() {
        o2.saturating_mul(o2)
    } else {
        0
    };
    ov.saturating_mul(ov)
        .saturating_add(naux.saturating_mul(ov))
        .saturating_add(hh)
}

/// The memory plan of the direct solve, the AO tensor of its setup in memory,
/// and the virtuals per panel ([`panel_rows`], at most `most`) beside what the
/// solve holds.
pub(crate) fn memory_plan(
    shape: LinLccdShape,
    variant: LadderVariant,
    budget_bytes: usize,
    most: usize,
) -> (MemoryPlan, usize) {
    let LinLccdShape { no, nv, naux, .. } = shape;
    let o2 = no.saturating_mul(no);
    let oovv = o2.saturating_mul(nv).saturating_mul(nv);
    let b_ov = naux.saturating_mul(no).saturating_mul(nv);
    let hh = if variant.needs_oooo() {
        o2.saturating_mul(o2)
    } else {
        0
    };
    let spare = (budget_bytes / F64_BYTES).saturating_sub(held_elems(shape, variant));
    let rows = panel_rows(PairKind::All, extents(shape), spare, most);
    let buffers = buffer_elems(PairKind::All, extents(shape), rows);

    let mut plan = MemoryPlan::with_budget_bytes(
        budget_bytes,
        format!(
            "closed-shell RI LinLCCD {} (no={no}, nv={nv}, naux={naux}; direct solve)",
            variant.as_str()
        ),
    );
    plan.reserve("T [i,j,a,b] (the result)", oovv, Lifetime::Resident);
    plan.reserve("dressed B_ov", b_ov, Lifetime::Resident);
    plan.reserve(
        &format!("(ia|jb) panel buffers ({rows} of {nv} virtuals)"),
        buffers,
        Lifetime::Resident,
    );
    if hh > 0 {
        plan.reserve("hh operand (ik|jl): eigenvectors", hh, Lifetime::Resident);
        plan.reserve(
            "forming the hh operand (dressed B_oo, matrix), before T",
            naux.saturating_mul(o2)
                .saturating_add(hh)
                .saturating_sub(oovv.saturating_add(buffers)),
            Lifetime::Transient,
        );
    }
    ao_setup(shape, variant, rows).reserve_dense(&mut plan);
    (plan, rows)
}

/// The setup stage: the AO tensor and the blocks built from it, before `T`,
/// the panel buffers and the eigenvectors exist.
pub(crate) fn ao_setup(
    shape: LinLccdShape,
    variant: LadderVariant,
    rows: usize,
) -> AoSetup<'static> {
    let LinLccdShape {
        no, nv, nbas, naux, ..
    } = shape;
    let (o2, ov) = (no.saturating_mul(no), no.saturating_mul(nv));
    let oo = if variant.needs_oooo() { o2 } else { 0 };
    AoSetup {
        label: "setup: eri3_ao (P|mn) + dressed B_ov/B_oo blocks",
        naux,
        nao: nbas,
        beside: dressed_setup_elems(naux, ov.saturating_add(oo))
            .saturating_sub(naux.saturating_mul(ov)),
        later: o2
            .saturating_mul(nv)
            .saturating_mul(nv)
            .saturating_add(buffer_elems(PairKind::All, extents(shape), rows))
            .saturating_add(oo.saturating_mul(oo)),
    }
}

/// `M = U λ Uᵀ` of the module notes; without a ladder `M` is diagonal and has
/// no `U`.
struct PairModes {
    level: Vec<f64>,
    u: Option<Array2<f64>>,
}

impl PairModes {
    /// Of `diag(e) − w`, from the pair energies `e` and the ladder matrix `w`.
    fn new(w: Option<Array2<f64>>, e: Vec<f64>) -> Result<Self, FerricError> {
        let Some(mut m) = w else {
            return Ok(Self { level: e, u: None });
        };
        m.mapv_inplace(|x| -x);
        for (x, e) in m.diag_mut().iter_mut().zip(&e) {
            *x += e;
        }
        let r = m.eigh(UPLO::Lower);
        drop(m);
        let (level, u) =
            r.map_err(|e| FerricError::General(format!("LinLCCD hh eigenproblem: {e}")))?;
        Ok(Self {
            level: level.to_vec(),
            u: Some(u.as_standard_layout().into_owned()),
        })
    }
}

/// `W[(i,j),(k,l)] = (ik|jl)` from `B_oo` `(naux, o, o)`.
fn ladder_matrix(b_oo: ArrayView3<'_, f64>) -> Result<Array2<f64>, FerricError> {
    let no = b_oo.dim().1;
    let o2 = no * no;
    // (ik|jl) at [i,k,j,l].
    let mut g = Array2::<f64>::zeros((o2, o2));
    einsum_dyn_into(
        "Pik,Pjl->ikjl",
        b_oo.into_dyn(),
        b_oo.into_dyn(),
        g.view_mut()
            .into_shape_with_order(IxDyn(&[no, no, no, no]))
            .map_err(shape_error)?,
        1.0,
        0.0,
    )
    .map_err(gemm_error)?;
    Ok(Array2::from_shape_fn((o2, o2), |(ij, kl)| {
        g[[(ij / no) * no + kl / no, (ij % no) * no + kl % no]]
    }))
}

fn shape_error(e: ndarray::ShapeError) -> FerricError {
    FerricError::General(format!("LinLCCD direct solve: {e}"))
}

fn gemm_error(e: ferric_tensors::TensorError) -> FerricError {
    FerricError::General(format!("LinLCCD direct solve GEMM: {e}"))
}

/// `(E, T[i,j,a,b])` of closed-shell drivers-only (`b_oo = None`) or
/// LinLCCD(hh), from the dressed blocks `B_ov` `(naux, o, v)` and `B_oo`
/// `(naux, o, o)`, in panels of `rows` virtuals `a` (at most all of them). The
/// height moves the last digits only.
///
/// Refuses a system whose `λ_max` reaches `2 ε_LUMO`: some `(a,b)` then has a
/// zero or negative gap, where the equation has no ground-state solution (the
/// iteration diverged there).
pub fn solve(
    b_ov: ArrayD<f64>,
    b_oo: Option<ArrayD<f64>>,
    (eo, ev): (&[f64], &[f64]),
    rows: usize,
) -> Result<(f64, Array4<f64>), FerricError> {
    let (no, nv) = (eo.len(), ev.len());
    let b_ov = b_ov.into_dimensionality::<Ix3>().map_err(shape_error)?;
    let w = match b_oo {
        Some(b) if no > 0 => {
            let b = b.into_dimensionality::<Ix3>().map_err(shape_error)?;
            Some(ladder_matrix(b.view())?)
        }
        _ => None,
    };
    let block = SpinBlock {
        kind: PairKind::All,
        b_ov: [b_ov.view(); 2],
        eo: [eo; 2],
        ev: [ev; 2],
    };
    let (e, t) = block.solve(w, rows, |v, t| pair_energy(v, t, no))?;
    let t = t.into_shape_with_order((no, no, nv, nv));
    Ok((e, t.map_err(shape_error)?))
}

/// One spin block of drivers-only (`w = None`) or LinLCCD(hh): its energy
/// `Σ V T` and `T[pair][pair]`, rows `(i,j)` and columns `(a,b)` over the
/// pairs of [`PairKind`]. The first index has the spin of `b_ov[0]`
/// `(naux, o, v)`, `eo[0]` and `ev[0]`, the second that of the others; give
/// the same twice for [`PairKind::Strict`]. `w[(i,j),(k,l)]` is `(ik|jl)`,
/// antisymmetrized for `Strict`, and symmetric. `rows` is as in [`solve`].
///
/// # Errors
///
/// As [`solve`], and shapes that do not match.
pub fn solve_spin_block<'a>(
    kind: PairKind,
    b_ov: [ArrayView3<'a, f64>; 2],
    w: Option<Array2<f64>>,
    eo: [&'a [f64]; 2],
    ev: [&'a [f64]; 2],
    rows: usize,
) -> Result<(f64, Array2<f64>), FerricError> {
    SpinBlock { kind, b_ov, eo, ev }.solve(w, rows, paired_dot)
}

struct SpinBlock<'a> {
    kind: PairKind,
    b_ov: [ArrayView3<'a, f64>; 2],
    eo: [&'a [f64]; 2],
    ev: [&'a [f64]; 2],
}

impl SpinBlock<'_> {
    /// `energy(V, T)` is called on the columns of each panel.
    fn solve(
        &self,
        w: Option<Array2<f64>>,
        rows: usize,
        energy: impl Fn(&[f64], &[f64]) -> f64,
    ) -> Result<(f64, Array2<f64>), FerricError> {
        let kind = self.kind;
        let (no, nv) = (self.eo.map(<[f64]>::len), self.ev.map(<[f64]>::len));
        let pairs: Vec<(usize, usize)> = kind.pairs(0, no[0], no[1]).collect();
        let (n, cols) = (pairs.len(), kind.below(nv[0], nv[1]));
        self.check_shapes(w.as_ref(), n)?;
        let mut t = Array2::<f64>::zeros((n, cols));
        if n * cols == 0 {
            return Ok((0.0, t));
        }
        let e_pair = pairs.iter().map(|&(i, j)| self.eo[0][i] + self.eo[1][j]);
        let modes = PairModes::new(w, e_pair.collect())?;
        self.check_gap(&modes)?;

        let rows = rows.clamp(1, nv[0]);
        let mut g = vec![0.0; no[0] * no[1] * rows * nv[1]];
        let panel = n * kind.below(rows, nv[1]);
        let extents = Extents {
            naux: self.b_ov[0].dim().0,
            no,
            nv,
        };
        let mut drivers = vec![0.0; driver_elems(extents, rows, panel)];
        let mut part = vec![0.0; if rows < nv[0] { panel } else { 0 }];
        let mut e = 0.0;
        for a0 in (0..nv[0]).step_by(rows) {
            let a1 = (a0 + rows).min(nv[0]);
            let c0 = kind.below(a0, nv[1]);
            let m = kind.below(a1, nv[1]) - c0;
            if m == 0 {
                continue;
            }
            self.drivers(&pairs, (a0, a1), &mut g, &mut drivers, m)?;
            let v = &drivers[..n * m];
            let out = if rows < nv[0] {
                &mut part[..n * m]
            } else {
                t.as_slice_mut().expect("fresh")
            };
            self.panel_amplitudes(&modes, (a0, a1), v, &mut g, out)?;
            e += energy(v, out);
            if rows < nv[0] {
                t.as_slice_mut()
                    .expect("fresh")
                    .par_chunks_mut(cols)
                    .zip(part.par_chunks(m))
                    .for_each(|(row, x)| row[c0..c0 + m].copy_from_slice(x));
            }
        }
        Ok((e, t))
    }

    /// The factors, and `w` over `n` pairs, fit the orbital energies.
    fn check_shapes(&self, w: Option<&Array2<f64>>, n: usize) -> Result<(), FerricError> {
        let (no, nv) = (self.eo.map(<[f64]>::len), self.ev.map(<[f64]>::len));
        let naux = self.b_ov[0].dim().0;
        let shapes = [0, 1].map(|s| (naux, no[s], nv[s]));
        if self.b_ov.map(|b| b.dim()) != shapes
            || (self.kind == PairKind::Strict && shapes[0] != shapes[1])
            || w.is_some_and(|w| w.dim() != (n, n))
        {
            return Err(FerricError::General(format!(
                "LinLCCD direct solve: the blocks do not match {no:?} occupied and {nv:?} \
                 virtual orbitals"
            )));
        }
        Ok(())
    }

    /// The amplitudes `out` of the driver columns `v` of the virtuals `a0..a1`;
    /// the start of `g` is scratch.
    fn panel_amplitudes(
        &self,
        modes: &PairModes,
        a: (usize, usize),
        v: &[f64],
        g: &mut [f64],
        out: &mut [f64],
    ) -> Result<(), FerricError> {
        let Some(u) = &modes.u else {
            out.copy_from_slice(v);
            self.divide(out, &modes.level, a);
            return Ok(());
        };
        let g = &mut g[..v.len()];
        rotate("qp,qr->pr", u, v, g)?;
        self.divide(g, &modes.level, a);
        rotate("pq,qr->pr", u, g, out)
    }

    /// Every `λ − ε_a − ε_b` must be negative.
    fn check_gap(&self, modes: &PairModes) -> Result<(), FerricError> {
        let top = modes
            .level
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let nv = self.ev.map(<[f64]>::len);
        let low = self
            .kind
            .pairs(0, nv[0], nv[1])
            .map(|(a, b)| self.ev[0][a] + self.ev[1][b])
            .fold(f64::INFINITY, f64::min);
        if top.partial_cmp(&low) == Some(std::cmp::Ordering::Less) {
            return Ok(());
        }
        Err(FerricError::Convergence(format!(
            "LinLCCD: no gap between the occupied pairs (highest {top:.6} Eh) and the virtual \
             pairs (lowest {low:.6} Eh); the amplitude equation is singular or has no \
             ground-state solution"
        )))
    }

    /// The start of `v` becomes `[(i,j)][(a,b)] = (ia|jb)`, less `(ib|ja)` for
    /// `Strict`, for the virtuals `a` of one panel and its `m` pairs `(a,b)`,
    /// through the GEMM image `g[i,a,j,b]`. The panel's part of `B` is packed
    /// into `v` first ([`driver_elems`]).
    fn drivers(
        &self,
        pairs: &[(usize, usize)],
        (a0, a1): (usize, usize),
        g: &mut [f64],
        v: &mut [f64],
        m: usize,
    ) -> Result<(), FerricError> {
        let [bl, br] = &self.b_ov;
        let ((_, nol, _), (_, nor, nv)) = (bl.dim(), br.dim());
        let na = a1 - a0;
        let g = &mut g[..nol * na * nor * nv];
        let mut part = bl.slice(s![.., .., a0..a1]);
        if part.as_slice().is_none() {
            for (to, from) in v.chunks_exact_mut(na).zip(part.lanes(Axis(2))) {
                to.copy_from_slice(from.as_slice().expect("the last axis is contiguous"));
            }
            part = ArrayView3::from_shape(part.dim(), &v[..part.len()]).map_err(shape_error)?;
        }
        einsum_dyn_into(
            "Pia,Pjb->iajb",
            part.into_dyn(),
            br.view().into_dyn(),
            ArrayViewMutD::from_shape(IxDyn(&[nol, na, nor, nv]), g).map_err(shape_error)?,
            1.0,
            0.0,
        )
        .map_err(gemm_error)?;
        let g = &*g;
        let row = |i: usize, a: usize, j: usize| {
            let at = ((i * na + a - a0) * nor + j) * nv;
            &g[at..at + nv]
        };
        v[..m * pairs.len()]
            .par_chunks_mut(m)
            .zip(pairs)
            .for_each(|(mut out, &(i, j))| {
                for a in a0..a1 {
                    let b0 = self.kind.partners(a);
                    let (head, rest) = std::mem::take(&mut out).split_at_mut(nv - b0);
                    head.copy_from_slice(&row(i, a, j)[b0..]);
                    if self.kind == PairKind::Strict {
                        // (ib|ja) = (ja|ib), in the same panel.
                        for (x, y) in head.iter_mut().zip(&row(j, a, i)[b0..]) {
                            *x -= y;
                        }
                    }
                    out = rest;
                }
            });
        Ok(())
    }

    /// `x[k][(a,b)] /= level[k] − ε_a − ε_b` over the columns of one panel.
    fn divide(&self, x: &mut [f64], level: &[f64], (a0, a1): (usize, usize)) {
        let [el, er] = self.ev;
        let m = x.len() / level.len();
        x.par_chunks_mut(m)
            .zip(level)
            .for_each(|(mut slab, level)| {
                for a in a0..a1 {
                    let eb = &er[self.kind.partners(a)..];
                    let (row, rest) = std::mem::take(&mut slab).split_at_mut(eb.len());
                    let left = level - el[a];
                    for (y, eb) in row.iter_mut().zip(eb) {
                        *y /= left - eb;
                    }
                    slab = rest;
                }
            });
    }
}

/// `Σ_p Σ_x v_p[x] t_p[x]` in fixed chunks, summed in order: the same bits at
/// any thread count.
fn paired_dot(v: &[f64], t: &[f64]) -> f64 {
    const CHUNK: usize = 1 << 16;
    let parts: Vec<f64> = v
        .par_chunks(CHUNK)
        .zip(t.par_chunks(CHUNK))
        .map(|(v, t)| v.iter().zip(t).map(|(x, y)| x * y).sum())
        .collect();
    parts.iter().sum()
}

/// `y = Uᵀ x` or `U x` (`spec`) on `(o², columns)`.
fn rotate(spec: &str, u: &Array2<f64>, x: &[f64], y: &mut [f64]) -> Result<(), FerricError> {
    let dims = [u.nrows(), x.len() / u.nrows()];
    einsum_dyn_into(
        spec,
        u.view().into_dyn(),
        ArrayViewD::from_shape(IxDyn(&dims), x).map_err(shape_error)?,
        ArrayViewMutD::from_shape(IxDyn(&dims), y).map_err(shape_error)?,
        1.0,
        0.0,
    )
    .map_err(gemm_error)
}

/// `Σ_ij Σ_x v_ij[x] (2 t_ij[x] − t_ji[x])` over the `(a,b)` columns `x` of a
/// `[(i,j), x]` array: the closed-shell doubles energy, with `T_ij^ba` read as
/// `T_ji^ab`, its equal by the pair symmetry of `T`. Summed per pair in
/// parallel and over pairs in order, the same bits at any thread count.
fn pair_energy(v: &[f64], t: &[f64], no: usize) -> f64 {
    pair_energies(v, 0, t, no).iter().sum()
}

/// The terms of [`pair_energy`] for the pairs `(i, j)` from `ij0` on that `v`
/// holds; `t` is whole.
pub(crate) fn pair_energies(v: &[f64], ij0: usize, t: &[f64], no: usize) -> Vec<f64> {
    let m = t.len() / (no * no).max(1);
    if m == 0 {
        return Vec::new();
    }
    v.par_chunks(m)
        .enumerate()
        .map(|(k, vp)| {
            let ij = ij0 + k;
            let ji = (ij % no) * no + ij / no;
            let (tp, tq) = (&t[ij * m..(ij + 1) * m], &t[ji * m..(ji + 1) * m]);
            vp.iter()
                .zip(tp.iter().zip(tq))
                .map(|(v, (t, x))| v * (2.0 * t - x))
                .sum()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const NO: usize = 3;
    const NV: usize = 7;
    const NAUX: usize = 11;
    const EO: [f64; NO] = [-1.9, -0.8, -0.55];
    const EV: [f64; NV] = [0.12, 0.3, 0.31, 0.8, 1.1, 1.7, 2.4];

    /// Deterministic values in (−0.1, 0.1).
    fn block(n: usize, m: usize, seed: usize) -> ArrayD<f64> {
        ArrayD::from_shape_fn(IxDyn(&[NAUX, n, m]), |ix| {
            let x = ((ix[0] * 131 + ix[1] * 17 + ix[2] * 7 + seed) as f64 * 12.9898).sin() * 437.5;
            0.2 * (x - x.floor()) - 0.1
        })
    }

    fn b_oo() -> ArrayD<f64> {
        let b = block(NO, NO, 5);
        ArrayD::from_shape_fn(IxDyn(&[NAUX, NO, NO]), |ix| {
            0.5 * (b[[ix[0], ix[1], ix[2]]] + b[[ix[0], ix[2], ix[1]]])
        })
    }

    /// The amplitudes satisfy `V + W T − D T = 0`, element by element with
    /// plain loops, at one panel and at heights that leave a ragged last one,
    /// and the energy is `Σ V (2 T_ij^ab − T_ij^ba)`.
    #[test]
    fn the_direct_solution_solves_the_amplitude_equation_at_any_panel_height() {
        let (bov, boo) = (block(NO, NV, 1), b_oo());
        let eri = |x: &ArrayD<f64>, y: &ArrayD<f64>, p: [usize; 4]| -> f64 {
            (0..NAUX)
                .map(|q| x[[q, p[0], p[1]]] * y[[q, p[2], p[3]]])
                .sum()
        };
        for hh in [true, false] {
            let mut whole = None;
            for rows in [NV, 3, 1] {
                let arg = hh.then(|| boo.clone());
                let (e, t) = solve(bov.clone(), arg, (&EO, &EV), rows).unwrap();
                let (mut worst, mut e_ref, mut ladder) = (0.0f64, 0.0, 0.0f64);
                for ((i, j, a, b), &x) in t.indexed_iter() {
                    let v = eri(&bov, &bov, [i, a, j, b]);
                    let mut w = 0.0;
                    if hh {
                        for k in 0..NO {
                            for l in 0..NO {
                                w += eri(&boo, &boo, [i, k, j, l]) * t[[k, l, a, b]];
                            }
                        }
                    }
                    worst = worst.max((v + w - (EO[i] + EO[j] - EV[a] - EV[b]) * x).abs());
                    ladder = ladder.max(w.abs());
                    e_ref += v * (2.0 * x - t[[i, j, b, a]]);
                }
                assert!(worst < 1e-14, "hh={hh} rows={rows}: residual {worst:.2e}");
                assert_eq!(hh, ladder > 1e-5, "the ladder must matter: {ladder:.2e}");
                assert!((e - e_ref).abs() < 1e-14 && e < -1e-4, "{e} vs {e_ref}");
                let (e1, t1) = whole.get_or_insert((e, t.clone()));
                assert!((e - *e1).abs() < 1e-14, "rows={rows}: {e} vs {e1}");
                assert!((&t - &*t1).iter().all(|d| d.abs() < 1e-15));
            }
        }
    }

    /// The antisymmetrized and the opposite-spin block against their defining
    /// equations, with plain loops, at one panel and at ragged ones.
    #[test]
    fn spin_blocks_solve_their_equations_at_any_panel_height() {
        // The second spin has one occupied and two virtual orbitals fewer.
        let (no_b, nv_b) = (NO - 1, NV - 2);
        let three = |x: ArrayD<f64>| x.into_dimensionality::<Ix3>().unwrap();
        let (ov, oo) = (three(block(NO, NV, 1)), three(b_oo()));
        let ov_b = three(block(NO, NV, 77));
        let ov_b = ov_b.slice(s![.., ..no_b, ..nv_b]);
        let oo_b = oo.slice(s![.., 1.., 1..]).to_owned() * 0.9;
        let (eo_b, ev_b) = (&EO[1..], &EV[2..]);
        let dot = |x: &ArrayView3<f64>, y: &ArrayView3<f64>, p: [usize; 4]| -> f64 {
            (0..NAUX)
                .map(|q| x[[q, p[0], p[1]]] * y[[q, p[2], p[3]]])
                .sum()
        };
        let (ov, oo) = (ov.view(), oo.view());
        for kind in [PairKind::Strict, PairKind::All] {
            let strict = kind == PairKind::Strict;
            let (b_ov, b_oo, eo, ev) = if strict {
                ([ov; 2], [oo; 2], [&EO[..]; 2], [&EV[..]; 2])
            } else {
                let b = [ov, ov_b];
                (b, [oo, oo_b.view()], [&EO[..], eo_b], [&EV[..], ev_b])
            };
            let of = |b: &[ArrayView3<f64>; 2], p: [usize; 4]| {
                let x = dot(&b[0], &b[1], p);
                if strict {
                    x - dot(&b[0], &b[1], [p[0], p[3], p[2], p[1]])
                } else {
                    x
                }
            };
            let rows: Vec<_> = kind.pairs(0, eo[0].len(), eo[1].len()).collect();
            let cols: Vec<_> = kind.pairs(0, ev[0].len(), ev[1].len()).collect();
            assert_eq!(cols.len(), kind.below(ev[0].len(), ev[1].len()));
            let w = Array2::from_shape_fn((rows.len(), rows.len()), |(r, c)| {
                let ((i, j), (k, l)) = (rows[r], rows[c]);
                of(&b_oo, [i, k, j, l])
            });
            for height in [NV, 3, 1] {
                let (e, t) = solve_spin_block(kind, b_ov, Some(w.clone()), eo, ev, height).unwrap();
                let wt = w.dot(&t);
                let (mut worst, mut want) = (0.0f64, 0.0);
                for ((r, c), x) in t.indexed_iter() {
                    let ((i, j), (a, b)) = (rows[r], cols[c]);
                    let v = of(&b_ov, [i, a, j, b]);
                    let d = eo[0][i] + eo[1][j] - ev[0][a] - ev[1][b];
                    worst = worst.max((v + wt[[r, c]] - d * x).abs());
                    want += v * x;
                }
                assert!(worst < 1e-14, "{kind:?}, {height}: residual {worst:.2e}");
                assert!(wt.iter().any(|x| x.abs() > 1e-5), "the ladder must matter");
                assert!((e - want).abs() < 1e-14 && e < -1e-5, "{e} vs {want}");
            }
        }
        // One orbital has no same-spin pair.
        let one = [ov.slice_move(s![.., ..1, ..]); 2];
        let (e, t) =
            solve_spin_block(PairKind::Strict, one, None, [&EO[..1]; 2], [&EV; 2], NV).unwrap();
        assert!(e == 0.0 && t.is_empty());
    }

    #[test]
    fn a_closed_gap_is_refused() {
        let eo = [-1.0, -0.5, 0.2];
        for boo in [None, Some(b_oo())] {
            let err = solve(block(NO, NV, 1), boo, (&eo, &EV), NV).unwrap_err();
            assert!(err.to_string().contains("no gap"), "{err}");
        }
    }

    /// 30 occupied and 900 virtual orbitals run in 8 GB: the 5.8 GB result
    /// beside `B_ov` and narrow panels, the AO tensor out of memory.
    #[test]
    fn thirty_occupied_nine_hundred_virtuals_fit_8_gb() {
        let shape = LinLccdShape {
            no: 30,
            nv: 900,
            nbas: 930,
            naux: 3000,
            diis_subspace: 6,
        };
        let budget = 8_000_000_000;
        let (mut plan, rows) = memory_plan(shape, LadderVariant::Hh, budget, 900);
        assert_eq!(rows, 57); // 900, 450, 225, 113, 57
        assert!(plan.check().is_err(), "a 20 GB AO tensor in memory");
        // One recomputed row of the AO tensor.
        ao_setup(shape, LadderVariant::Hh, rows).reserve(&mut plan, 930 * 930);
        plan.check().unwrap();
        // With room for all of it, one panel of every virtual.
        let (ample, rows) = memory_plan(shape, LadderVariant::Hh, usize::MAX, 900);
        assert_eq!(rows, 900);
        let oovv = 900 * 900 * 900 * 8;
        assert!(ample.peak_bytes() >= 3 * oovv && ample.peak_bytes() < 5 * oovv);
    }

    /// With one occupied orbital the panel's part of `B` (`naux` rows) is longer
    /// than its drivers (`nv`), and the buffers count it: the copy the GEMM would
    /// make of it was charged to nobody. Every panel height gives the same
    /// amplitudes to rounding.
    #[test]
    fn a_packed_factor_longer_than_the_drivers_is_counted() {
        const NVIR: usize = 7;
        let at = Extents {
            naux: NAUX,
            no: [1; 2],
            nv: [NVIR; 2],
        };
        for rows in 1..NVIR {
            // Image, packed factor, T of the panel.
            let need = NVIR * rows + NAUX * rows + NVIR * rows;
            assert_eq!(buffer_elems(PairKind::All, at, rows), need);
        }
        assert_eq!(buffer_elems(PairKind::All, at, NVIR), 2 * NVIR * NVIR);
        let bov = block(1, NVIR, 1);
        let ev: Vec<f64> = (0..NVIR).map(|a| 0.12 + 0.013 * a as f64).collect();
        let run = |rows| solve(bov.clone(), None, (&EO[..1], &ev), rows).unwrap();
        let (e, t) = run(NVIR);
        assert!(e < -1e-6, "{e}");
        for rows in [1, 3] {
            let (e1, t1) = run(rows);
            let off = (&t1 - &t).iter().fold(0.0f64, |m, x| m.max(x.abs()));
            assert!((e1 - e).abs() < 1e-14 && off < 1e-14, "{rows}: {off:e}");
        }
    }

    /// The panel is every virtual where that fits, else halved, from the shape
    /// and the budget; free memory above what it needs does not move it. Heights
    /// differ in rounding only. Catches: a fixed block at any budget, and a panel
    /// as wide as the free memory allows.
    #[test]
    fn the_panel_is_whole_where_it_fits_and_halved_where_not() {
        const NVIR: usize = 200;
        let shape = Extents {
            naux: NAUX,
            no: [NO; 2],
            nv: [NVIR; 2],
        };
        for kind in [PairKind::All, PairKind::Strict] {
            let need = |rows| buffer_elems(kind, shape, rows);
            let at = |spare, most| panel_rows(kind, shape, spare, most);
            assert_eq!(at(usize::MAX, NVIR), NVIR);
            assert_eq!(at(need(NVIR), NVIR), NVIR);
            // 200, 100, 50, then 8192/200 = 41 and what fits.
            for (rows, below) in [(100, 50), (50, 41), (41, 40)] {
                assert_eq!(at(need(rows), rows), rows, "{kind:?}");
                assert_eq!(at(need(rows) - 1, rows), below, "{kind:?}");
                // More free memory than the chosen height needs.
                assert_eq!(at(usize::MAX, rows), rows, "{kind:?}");
            }
            assert_eq!(at(0, NVIR), 1);
        }

        let ev: Vec<f64> = (0..NVIR).map(|a| 0.12 + 0.013 * a as f64).collect();
        let bov = block(NO, NVIR, 1).into_dimensionality::<Ix3>().unwrap();
        let w = ladder_matrix(b_oo().into_dimensionality::<Ix3>().unwrap().view()).unwrap();
        let run = |kind: PairKind, rows: usize| {
            let pairs: Vec<_> = kind.pairs(0, NO, NO).collect();
            let w = Array2::from_shape_fn((pairs.len(), pairs.len()), |(r, c)| {
                let ((i, j), (k, l)) = (pairs[r], pairs[c]);
                let x = w[[i * NO + j, k * NO + l]];
                match kind {
                    PairKind::All => x,
                    PairKind::Strict => x - w[[i * NO + j, l * NO + k]],
                }
            });
            let ov = [bov.view(); 2];
            let (e, t) = solve_spin_block(kind, ov, Some(w), [&EO; 2], [&ev; 2], rows).unwrap();
            let bits: Vec<u64> = t.iter().map(|x| x.to_bits()).collect();
            (e, e.to_bits(), bits)
        };
        let closed = |rows: usize| {
            let (e, t) = solve(bov.clone().into_dyn(), None, (&EO, &ev), rows).unwrap();
            let bits: Vec<u64> = t.iter().map(|x| x.to_bits()).collect();
            (e, e.to_bits(), bits)
        };
        type Run<'a> = &'a dyn Fn(usize) -> (f64, u64, Vec<u64>);
        let all: Run<'_> = &|rows| run(PairKind::All, rows);
        let strict: Run<'_> = &|rows| run(PairKind::Strict, rows);
        for f in [all, strict, &closed] {
            let one = f(NVIR);
            assert!(f(usize::MAX) == one, "more rows than there are");
            assert!(one.0 < -1e-4);
            let mut moved = false;
            for rows in [100, 50, 41, 7] {
                let got = f(rows);
                assert!((got.0 - one.0).abs() < 1e-13, "{rows}: {}", got.0 - one.0);
                moved |= got != one;
            }
            if !moved {
                eprintln!("note: with this BLAS no panel height moves a bit");
            }
        }
    }
}
