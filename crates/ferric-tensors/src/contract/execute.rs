//! Run a [`ContractPlan`]: the slices, panels and term order it lists, over
//! operands in memory, on disk or recomputed.
//!
//! [`contract`] decides nothing. It takes one plan and follows it whatever tier
//! a tensor turns out to be in, so that the same GEMMs run on the same blocks
//! in the same order and the result has the same bits: plan once, for the
//! placement that needs the plan, and run that plan in every tier. Planning
//! again for another placement may cut elsewhere and round differently.
//!
//! Every product goes through the einsum engine ([`crate::einsum_dyn_into`]).
//! The engine may use threads; the slices, the panels and the order in which
//! they are summed come from the plan alone.
//!
//! A tensor read through a split of its own panel index is read once per
//! slice. One that is streamed is read once per pass over its step, with
//! read-ahead on disk. [`Moved`] counts what was read, and equals the plan's
//! `bytes_read`, `bytes_recomputed` and `bytes_written` when every tensor is in
//! the tier it was planned for.
//!
//! A block of the output that is not contiguous is computed in a buffer the
//! plan has counted, and copied to its place.

use super::plan::{ContractPlan, Job, Operand, Read, Split, Step};
use crate::einsum::{einsum_spec_into, scale_buffer, TensorError, GEMM_K_BLOCK};
use crate::store::panel::shape_err;
use crate::store::{PanelStore, Panels, Rows, Tier};
use ferric_core::error::FerricError;
use ndarray::{ArrayBase, ArrayD, ArrayViewD, ArrayViewMutD, Axis, IxDyn, RawData, Slice};
use std::cell::{Cell, RefCell};

/// One operand of [`contract`].
pub enum Source<'a, 'p> {
    /// Dense and C-contiguous in its term's order (`Placement::Memory`).
    Memory(ArrayViewD<'a, f64>),
    /// A store whose rows run along the panel index and whose columns are the
    /// other indices in the term's order (`Placement::Panels`).
    Store(&'a PanelStore),
    /// The same as panels, which may be recomputed.
    Panels(&'a mut Panels<'p>),
    /// The same tensor as that earlier operand (`Placement::SameAs`).
    SameAs(usize),
}

/// Where [`contract`] puts the result.
pub enum Dest<'a> {
    /// A C-contiguous array.
    Memory(ArrayViewMutD<'a, f64>),
    /// A store whose rows run along the first index of the output. On disk it
    /// is written, never read, so `beta` must be 0.
    Store(&'a mut PanelStore),
}

/// Bytes [`contract`] moved.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Moved {
    /// Read from disk.
    pub read: u64,
    /// Recomputed.
    pub recomputed: u64,
    /// Written to disk.
    pub written: u64,
}

/// `dest = alpha * (contraction) + beta * dest` as `plan` lists it, `alpha` and
/// `beta` as in [`crate::einsum_dyn_into`]. With `beta == 0` the old contents
/// of `dest` are never read.
///
/// An operand must be placed as in the plan, except that panels may be in any
/// tier; else [`TensorError::Operand`], before anything is read or written. A
/// store that fails gives [`TensorError::Store`] and leaves `dest` partly
/// written.
pub fn contract(
    plan: &ContractPlan,
    operands: Vec<Source<'_, '_>>,
    dest: Dest<'_>,
    alpha: f64,
    beta: f64,
) -> Result<Moved, TensorError> {
    let shapes: Vec<&[usize]> = plan.shapes.iter().map(Vec::as_slice).collect();
    let job = Job::new(&plan.spec, &shapes, &plan.placements, GEMM_K_BLOCK)?;
    let split = match plan.split {
        None => None,
        Some(s) if s.width > 0 && job.extents.contains(&(s.index, s.extent)) => Some(s),
        Some(s) => return bad(format!("{s:?} is not a split of '{}'", plan.spec)),
    };
    let index = split.map(|s| s.index);
    let tensors = bind(&job, operands)?;
    let target = Target::new(&job, dest, beta, split.map(|s| (s.index, s.width)))?;
    if job.extents.iter().any(|x| x.1 == 0) {
        return Ok(target.without_terms(beta)?); // a sum over nothing
    }
    let (reads, streams) = job.reads(index);
    let run = Run {
        held: reads.iter().map(|_| None).collect(),
        job: &job,
        reads,
        streams,
        tensors,
        moved: Cell::default(),
        scale: (alpha, beta),
    };
    Ok(execute(run, target, split)?)
}

/// The loop over the slices, and the steps before and after it.
fn execute(
    mut run: Run<'_, '_, '_>,
    mut target: Target<'_>,
    split: Option<Split>,
) -> Result<Moved, FerricError> {
    let job = run.job;
    let steps = job.steps.len();
    let mut inter: Vec<Vec<f64>> = vec![Vec::new(); steps];
    run.hold(Read::Whole, |n| (0, n))?;

    let (first, last) = split.map_or((steps, steps), |s| job.carried(s.index));
    for i in 0..first {
        run.step(i, None, &mut inter, &mut target)?;
        release(&mut inter, i);
    }
    if let Some(s) = split {
        // The one intermediate inside the loop is live in all of it.
        let keep = last == first + 1;
        for start in (0..s.extent).step_by(s.width) {
            let slice = Cut {
                index: s.index,
                start,
                len: s.width.min(s.extent - start),
            };
            run.hold(Read::Slice, |_| (slice.start, slice.len))?;
            for i in first..=last {
                run.step(i, Some(slice), &mut inter, &mut target)?;
                if i > first && !keep {
                    release(&mut inter, i);
                }
            }
            if last + 1 == steps {
                target.end_slice(slice)?;
            }
        }
        inter[..last].fill(Vec::new());
        for i in last + 1..steps {
            run.step(i, None, &mut inter, &mut target)?;
            release(&mut inter, i);
        }
    }
    let written = target.finish()?;
    Ok(Moved {
        written,
        ..run.moved.get()
    })
}

fn bad<T, E: From<TensorError>>(m: String) -> Result<T, E> {
    Err(TensorError::Operand(m).into())
}

/// Free the input of step `i`.
fn release(inter: &mut [Vec<f64>], i: usize) {
    if i > 0 {
        inter[i - 1] = Vec::new();
    }
}

fn bytes(elems: usize) -> u64 {
    std::mem::size_of::<f64>() as u64 * elems as u64
}

/// A range of one index.
#[derive(Clone, Copy, Debug)]
struct Cut {
    index: char,
    start: usize,
    len: usize,
}

/// Restrict `view` over `term` to `cuts`, except on the index `local`, of which
/// it already holds the range alone.
fn cut<S: RawData>(
    view: &mut ArrayBase<S, IxDyn>,
    term: &[char],
    cuts: &[Cut],
    local: Option<char>,
) {
    for (axis, &c) in term.iter().enumerate() {
        if let Some(x) = cuts.iter().find(|x| x.index == c && local != Some(c)) {
            view.slice_axis_inplace(Axis(axis), Slice::from(x.start..x.start + x.len));
        }
    }
}

/// `to = alpha * left . right + beta * to`, through a buffer if `to` is not
/// contiguous.
fn product(
    step: &Step,
    [left, right]: [ArrayViewD<'_, f64>; 2],
    mut to: ArrayViewMutD<'_, f64>,
    alpha: f64,
    beta: f64,
) -> Result<(), TensorError> {
    let shape = to.shape().to_vec();
    if to.is_standard_layout() {
        return einsum_spec_into(&step.spec, left, right, to, alpha, beta, &shape);
    }
    let mut block = ArrayD::<f64>::zeros(IxDyn(&shape));
    if beta != 0.0 {
        block.assign(&to);
    }
    let into = block.view_mut();
    einsum_spec_into(&step.spec, left, right, into, alpha, beta, &shape)?;
    to.assign(&block);
    Ok(())
}

/// An operand where it lives.
enum Tensor<'a, 'p> {
    Memory(ArrayViewD<'a, f64>),
    Stored(&'a PanelStore),
    Recomputed(RefCell<&'a mut Panels<'p>>),
}

/// Check every operand against its placement. `None` for one that repeats an
/// earlier one.
fn bind<'a, 'p>(
    job: &Job,
    operands: Vec<Source<'a, 'p>>,
) -> Result<Vec<Option<Tensor<'a, 'p>>>, TensorError> {
    if operands.len() != job.operands.len() {
        let want = job.operands.len();
        return bad(format!("{} operands for a plan of {want}", operands.len()));
    }
    let of = |(k, (op, source)): (usize, (&Operand, Source<'a, 'p>))|
     -> Result<Option<Tensor<'a, 'p>>, TensorError> {
        let shape = job.full(&op.term);
        let fits = |(rows, cols, panel_rows): (usize, usize, usize)| -> Result<(), TensorError> {
            let Some(s) = op.stored.filter(|_| op.base.is_none()) else {
                return bad(format!("operand {k} was not planned as panels"));
            };
            let n = job.extent(s.index);
            let others = op.term.iter().filter(|&&c| c != s.index);
            let want = (
                n,
                others.map(|&c| job.extent(c)).product::<usize>(),
                s.rows.clamp(1, n.max(1)),
            );
            if (rows, cols, panel_rows) == want {
                Ok(())
            } else {
                bad(format!(
                    "operand {k} has (rows, columns, rows per panel) {:?}, planned {want:?}",
                    (rows, cols, panel_rows)
                ))
            }
        };
        match source {
            Source::SameAs(b) if op.base == Some(b) => Ok(None),
            Source::Memory(v) if op.base.is_none() && op.stored.is_none() => {
                if v.shape() == shape.as_slice() && v.is_standard_layout() {
                    Ok(Some(Tensor::Memory(v)))
                } else {
                    bad(format!(
                        "operand {k} has shape {:?} and strides {:?}, planned C-contiguous {shape:?}",
                        v.shape(),
                        v.strides()
                    ))
                }
            }
            Source::Store(s) => {
                fits((s.rows(), s.cols(), s.panel_rows()))?;
                Ok(Some(Tensor::Stored(s)))
            }
            Source::Panels(p) => {
                fits((p.rows(), p.cols(), p.panel_rows()))?;
                if p.tier() == Tier::Recompute {
                    return Ok(Some(Tensor::Recomputed(RefCell::new(p))));
                }
                let p: &'a Panels<'p> = p;
                Ok(p.store().map(Tensor::Stored))
            }
            _ => bad(format!("operand {k} is not placed as planned")),
        }
    };
    (job.operands.iter().zip(operands).enumerate())
        .map(of)
        .collect()
}

/// The operands of a running plan.
struct Run<'j, 'a, 'p> {
    job: &'j Job,
    reads: Vec<Read>,
    streams: Vec<Option<(char, usize)>>,
    tensors: Vec<Option<Tensor<'a, 'p>>>,
    /// What is held of each operand read by slice or whole, by [`Self::owner`].
    held: Vec<Option<Rows<'a>>>,
    moved: Cell<Moved>,
    /// `alpha` and `beta` of the last step.
    scale: (f64, f64),
}

impl<'a, 'p> Run<'_, 'a, 'p> {
    /// The operand whose buffer `k` uses: an earlier one that is the same
    /// tensor and is read in the same way, or itself.
    fn owner(&self, k: usize) -> usize {
        let base = self.job.operands[k].base;
        base.filter(|&b| self.reads[b] == self.reads[k])
            .unwrap_or(k)
    }

    fn tensor(&self, k: usize) -> Result<&Tensor<'a, 'p>, FerricError> {
        let at = self.job.operands[k].base.unwrap_or(k);
        match &self.tensors[at] {
            Some(t) => Ok(t),
            None => bad(format!("operand {at} is missing")),
        }
    }

    fn count(&self, tier: Tier, elems: usize) {
        let mut m = self.moved.get();
        match tier {
            Tier::Memory => {}
            Tier::Disk => m.read += bytes(elems),
            Tier::Recompute => m.recomputed += bytes(elems),
        }
        self.moved.set(m);
    }

    /// Rows `[r0, r0 + n)` of the stored operand `k`.
    fn load(&self, k: usize, (r0, n): (usize, usize)) -> Result<Rows<'a>, FerricError> {
        let rows = match self.tensor(k)? {
            Tensor::Memory(_) => return bad(format!("operand {k} has no panels")),
            Tensor::Stored(s) => {
                let s: &'a PanelStore = s; // outlives this borrow of `self`
                s.load(r0, n)?
            }
            Tensor::Recomputed(p) => {
                let mut p = p.borrow_mut();
                let made = match p.load(r0, n)? {
                    Rows::Made(v) => v,
                    other => other.as_slice().to_vec(),
                };
                Rows::Made(made)
            }
        };
        let tier = match &rows {
            Rows::Memory(_) => Tier::Memory,
            Rows::Read(_) => Tier::Disk,
            Rows::Made(_) => Tier::Recompute,
        };
        self.count(tier, rows.as_slice().len());
        Ok(rows)
    }

    /// Hold `range(rows)` of every operand that is read as `how`, in place of
    /// what was held of it.
    fn hold(
        &mut self,
        how: Read,
        range: impl Fn(usize) -> (usize, usize),
    ) -> Result<(), FerricError> {
        for k in 0..self.reads.len() {
            let Some(s) = self.job.operands[k].stored else {
                continue;
            };
            if self.reads[k] == how && self.owner(k) == k {
                self.held[k] = None; // freed before the next is read
                self.held[k] = Some(self.load(k, range(self.job.extent(s.index)))?);
            }
        }
        Ok(())
    }

    /// `f(r0, rows)` for every panel of operand `k`, in order.
    fn stream(
        &self,
        k: usize,
        f: &mut dyn FnMut(usize, &[f64]) -> Result<(), FerricError>,
    ) -> Result<(), FerricError> {
        let mut each = |tier: Tier, r0: usize, v: ndarray::ArrayView2<'_, f64>| {
            self.count(tier, v.len());
            match v.to_slice() {
                Some(rows) => f(r0, rows),
                None => bad(format!("operand {k}: a panel is not contiguous")),
            }
        };
        match self.tensor(k)? {
            Tensor::Memory(_) => bad(format!("operand {k} has no panels")),
            Tensor::Stored(s) => s.for_each_panel(|r0, v| each(s.tier(), r0, v)),
            Tensor::Recomputed(p) => {
                (p.borrow_mut()).for_each_panel(|r0, v| each(Tier::Recompute, r0, v))
            }
        }
    }

    /// Operand `k` over its term, cut to `cuts`; `panels` are the panels
    /// streaming now, by [`Self::owner`].
    fn operand<'v>(
        &'v self,
        k: usize,
        cuts: &[Cut],
        panels: &[(usize, &'v [f64])],
    ) -> Result<ArrayViewD<'v, f64>, FerricError> {
        let op = &self.job.operands[k];
        let owner = self.owner(k);
        let (mut view, local) = match (op.stored, self.tensor(k)?) {
            (None, Tensor::Memory(v)) => (v.view(), None),
            (Some(s), _) => {
                let streaming = panels.iter().find(|p| p.0 == owner).map(|p| p.1);
                let held = self.held[owner].as_ref().map(Rows::as_slice);
                let Some(rows) = streaming.or(held) else {
                    return bad(format!("operand {k} was not read"));
                };
                // The panel index outermost, then the others in term order.
                let axis = op.term.iter().position(|&c| c == s.index);
                let axis = axis.expect("checked when the operand was placed");
                let mut shape = self.job.full(&op.term);
                shape.remove(axis);
                shape.insert(0, rows.len() / shape.iter().product::<usize>().max(1));
                let order: Vec<usize> = (0..op.term.len())
                    .map(|a| match a.cmp(&axis) {
                        std::cmp::Ordering::Less => a + 1,
                        std::cmp::Ordering::Equal => 0,
                        std::cmp::Ordering::Greater => a,
                    })
                    .collect();
                let v = ArrayViewD::from_shape(IxDyn(&shape), rows).map_err(shape_err)?;
                let local = (self.reads[k] != Read::Whole).then_some(s.index);
                (v.permuted_axes(IxDyn(&order)), local)
            }
            (None, _) => return bad(format!("operand {k} is not dense")),
        };
        cut(&mut view, &op.term, cuts, local);
        Ok(view)
    }

    /// Step `i` on `slice` of the split index: `inter[i - 1]` (or operand 0)
    /// times operand `i + 1` into `inter[i]` or the target.
    fn step(
        &self,
        i: usize,
        slice: Option<Cut>,
        inter: &mut [Vec<f64>],
        target: &mut Target<'_>,
    ) -> Result<(), FerricError> {
        let step = &self.job.steps[i];
        let split = slice.map(|s| s.index);
        let extents = |term: &[char]| -> Vec<usize> {
            let mut shape = self.job.full(term);
            for (n, c) in shape.iter_mut().zip(term) {
                if let Some(s) = slice.filter(|s| s.index == *c) {
                    *n = s.len;
                }
            }
            shape
        };
        let last = i + 1 == self.job.steps.len();
        let (alpha, beta) = if last { self.scale } else { (1.0, 0.0) };
        // The later blocks of a sum add to the first.
        let adds = |x: Option<Cut>| x.is_some_and(|x| x.start > 0 && !step.out.contains(&x.index));

        let (before, now) = inter.split_at_mut(i);
        let result = extents(&step.out);
        let elems: usize = result.iter().product();
        if !last && now[0].len() < elems {
            now[0] = Vec::new();
            now[0] = vec![0.0; elems];
        }
        let mut multiply =
            |panel: Option<Cut>, panels: &[(usize, &[f64])]| -> Result<(), FerricError> {
                let cuts: Vec<Cut> = slice.into_iter().chain(panel).collect();
                let first = match before.last() {
                    None => self.operand(0, &cuts, panels)?,
                    Some(v) => {
                        let term = &self.job.steps[i - 1].out;
                        let shape = extents(term);
                        let v = &v[..shape.iter().product::<usize>()];
                        let mut v = ArrayViewD::from_shape(IxDyn(&shape), v).map_err(shape_err)?;
                        cut(&mut v, term, &cuts, split);
                        v
                    }
                };
                let second = self.operand(i + 1, &cuts, panels)?;
                let (mut to, local) = if last {
                    target.view(slice)?
                } else {
                    let v = &mut now[0][..elems];
                    let v = ArrayViewMutD::from_shape(IxDyn(&result), v).map_err(shape_err)?;
                    (v, split)
                };
                cut(&mut to, &step.out, &cuts, local);
                let terms = if step.swapped {
                    [second, first]
                } else {
                    [first, second]
                };
                let beta = if adds(slice) || adds(panel) {
                    1.0
                } else {
                    beta
                };
                Ok(product(step, terms, to, alpha, beta)?)
            };

        let Some((index, _)) = self.streams[i] else {
            return multiply(None, &[]);
        };
        let of_step = (0..self.reads.len()).filter(|&k| Job::step_of(k) == i);
        let mut streamed: Vec<usize> = of_step
            .filter(|&k| self.reads[k] == Read::Stream)
            .map(|k| self.owner(k))
            .collect();
        streamed.dedup();
        let (a, b) = (streamed[0], streamed.get(1).copied());
        let extent = self.job.extent(index);
        self.stream(a, &mut |r0, rows| {
            let all: usize = self.job.full(&self.job.operands[a].term).iter().product();
            let n = rows.len() / (all / extent);
            let panel = Some(Cut {
                index,
                start: r0,
                len: n,
            });
            match b {
                None => multiply(panel, &[(a, rows)]),
                Some(b) => {
                    let other = self.load(b, (r0, n))?;
                    multiply(panel, &[(a, rows), (b, other.as_slice())])
                }
            }
        })
    }
}

/// The output of a running plan.
enum Target<'d> {
    Memory(ArrayViewMutD<'d, f64>),
    Disk {
        store: &'d mut PanelStore,
        shape: Vec<usize>,
        /// The rows being computed: all of them, or those of one slice if the
        /// split index is the first of the output.
        rows: Vec<f64>,
        by_slice: Option<char>,
        written: u64,
    },
}

impl<'d> Target<'d> {
    fn new(
        job: &Job,
        dest: Dest<'d>,
        beta: f64,
        split: Option<(char, usize)>,
    ) -> Result<Self, TensorError> {
        let shape = job.full(&job.out);
        let store = match dest {
            Dest::Memory(v) if v.shape() == shape.as_slice() && v.is_standard_layout() => {
                return Ok(Target::Memory(v))
            }
            Dest::Memory(v) => {
                return bad(format!(
                    "the output has shape {:?} and strides {:?}, planned C-contiguous {shape:?}",
                    v.shape(),
                    v.strides()
                ))
            }
            Dest::Store(s) => s,
        };
        let Some(planned) = job.output else {
            return bad("the output was planned in memory, not as panels".into());
        };
        let cols: usize = shape[1..].iter().product();
        if (store.rows(), store.cols()) != (shape[0], cols) {
            return bad(format!(
                "the output store is {} x {}, planned {} x {cols}",
                store.rows(),
                store.cols(),
                shape[0]
            ));
        }
        if store.tier() == Tier::Memory {
            let v = store.as_memory_mut().expect("a store in memory");
            let v = (v.into_shape_with_order(IxDyn(&shape)))
                .map_err(|e| TensorError::Store(shape_err(e)))?;
            return Ok(Target::Memory(v));
        }
        if beta != 0.0 {
            return bad(format!("beta = {beta}: an output on disk is not read"));
        }
        let sliced = split.filter(|s| s.0 == planned.index);
        let held = sliced.map_or(shape[0], |s| s.1.min(shape[0]));
        Ok(Target::Disk {
            rows: vec![0.0; held * cols],
            store,
            shape,
            by_slice: sliced.map(|s| s.0),
            written: 0,
        })
    }

    /// The output during `slice`, and the index it holds only the slice of.
    fn view(
        &mut self,
        slice: Option<Cut>,
    ) -> Result<(ArrayViewMutD<'_, f64>, Option<char>), FerricError> {
        match self {
            Target::Memory(v) => Ok((v.view_mut(), None)),
            Target::Disk {
                shape,
                rows,
                by_slice,
                ..
            } => {
                let mut held = shape.clone();
                if let Some(s) = slice.filter(|_| by_slice.is_some()) {
                    held[0] = s.len;
                }
                let v = &mut rows[..held.iter().product::<usize>()];
                let v = ArrayViewMutD::from_shape(IxDyn(&held), v).map_err(shape_err)?;
                Ok((v, *by_slice))
            }
        }
    }

    /// Write the rows of a finished slice, if they are held by slice.
    fn end_slice(&mut self, slice: Cut) -> Result<(), FerricError> {
        if let Target::Disk {
            store,
            rows,
            by_slice: Some(_),
            written,
            ..
        } = self
        {
            let done = &rows[..slice.len * store.cols()];
            store.write_rows(slice.start, done)?;
            *written += bytes(done.len());
        }
        Ok(())
    }

    /// Write what is not written yet; the bytes written in all.
    fn finish(self) -> Result<u64, FerricError> {
        let Target::Disk {
            store,
            rows,
            by_slice,
            mut written,
            ..
        } = self
        else {
            return Ok(0);
        };
        if by_slice.is_none() {
            store.write_rows(0, &rows)?;
            written += bytes(rows.len());
        }
        store.finish_writes()?;
        Ok(written)
    }

    /// `beta * dest`: the result of a contraction without a term.
    fn without_terms(self, beta: f64) -> Result<Moved, FerricError> {
        let mut m = Moved::default();
        match self {
            Target::Memory(mut v) => {
                if let Some(v) = v.as_slice_mut() {
                    scale_buffer(v, beta);
                }
            }
            Target::Disk { store, .. } => {
                let row = vec![0.0; store.cols()];
                for r in 0..store.rows() {
                    store.write_rows(r, &row)?;
                    m.written += bytes(row.len());
                }
                store.finish_writes()?;
            }
        }
        Ok(m)
    }
}

#[cfg(test)]
mod tests;
