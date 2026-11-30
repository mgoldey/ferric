//! Native executor behind `ferric.tensor_program`: a recorded program of
//! pairwise contractions and element-wise combinations, run in ONE call.
//!
//! The Python side (`ferric/tensor_program.py`) lowers a `contract` plan, or a
//! traced function of several `contract` calls, to a flat list of ops over
//! numbered values (inputs first, then one value per op). This file owns what
//! happens at run time:
//!
//! * the GIL is released once for the whole program;
//! * ops are grouped into dependency LEVELS; the ops of a level are
//!   independent. A level's heavy ops (more than `1/threads` of the level's
//!   FLOPs) run one after another on the calling thread so the engine's own
//!   row-banded GEMM can use every core; the rest run in parallel on rayon,
//!   where the engine degrades to its serial GEMM (it never nests). One
//!   thread, or a call from inside a rayon worker (`run_many` items), runs
//!   everything in order;
//! * intermediates: an element-wise op (`lin`, `mul`, `div`) writes into a
//!   slot the executor keeps between calls and reuses while its shape holds
//!   (the first call allocates it). A contraction's result comes from
//!   `ferric_tensors::einsum_dyn`, which allocates it, so it is kept only
//!   for the call and dropped at its end: copying it into a persistent slot
//!   measured 3 to 35 % SLOWER (benzene CCD residual, 1 and 4 threads) and
//!   held 1.3 GB between calls for nothing. [`engine_binary`] is the ONE
//!   function that produces a contraction's result; when the engine gains an
//!   `out=`/`beta` entry point, make it write into a slot and keep those
//!   slots too (see `keeps_slot`). Program outputs are never slots: they
//!   are handed to the caller, so a returned array is never overwritten by a
//!   later call.
//!
//! Ops: `bin` (a two-operand contraction, GEMM engine or an in-file loop for
//! the element-wise / batched-dot steps the Python planner routes to numpy),
//! `lin` (a broadcasting linear combination), and `mul`/`div` (broadcasting
//! element-wise). An operand is a value plus a chain of VIEW steps
//! (axis permutation, C-order reshape) that never copy unless a reshape needs
//! contiguous data.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};

use ferric_tensors::{einsum_dyn, einsum_dyn_into};
use ndarray::{ArrayD, ArrayViewD, ArrayViewMutD, Axis, IxDyn, Zip};
use numpy::{PyArrayDyn, PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::prelude::*;
use rayon::prelude::*;

/// Output elements below which an element-wise op is not split across rayon.
const PAR_ELEMS: usize = 1 << 15;

type OpndPy = (usize, Vec<(String, Vec<usize>)>);
type OpPy = (String, Vec<OpndPy>, Vec<f64>, String, bool, bool, f64);

#[derive(Clone, Debug)]
enum ViewStep {
    Perm(Vec<usize>),
    Reshape(Vec<usize>),
}

#[derive(Clone, Debug)]
struct Opnd {
    id: usize,
    steps: Vec<ViewStep>,
}

#[derive(Debug)]
enum Kind {
    /// Two-operand contraction under `spec`; `naive` = the in-file loop.
    Bin { spec: String, naive: bool },
    /// `sum_k coef_k * operand_k`, numpy broadcasting.
    Lin,
    /// `coef * a * b` or `coef * a / b`, numpy broadcasting.
    Ew { div: bool },
}

/// Whether an engine contraction's result stays in a slot between calls and is
/// rewritten in place by `einsum_dyn_into` (`alpha*A.B + 0*C`). MEASURED on a
/// three-contraction CCD-style residual (no=20, nv=100, naux=300) with this
/// engine: 3.9 s -> 3.4 s at one thread and 1.37 s -> 1.2-1.3 s at four (5-15 %
/// faster: no result allocation, no first touch), at the price of 902 MB held
/// between calls (`Program.nbytes`; `release()` drops it). Off by default
/// because that retention is the cost the module docs record; flip it for a
/// memory-rich iteration loop. With it off the in-place branch in `run_op`
/// finds no slot and the allocating path runs, exactly as before.
const KEEP_CONTRACTION_SLOTS: bool = false;

impl Op {
    /// Whether this op's result buffer is kept between calls (see the module
    /// docs): only the ones the executor itself writes.
    fn keeps_slot(&self) -> bool {
        !self.is_output
            && match self.kind {
                Kind::Bin { naive, .. } => KEEP_CONTRACTION_SLOTS && !naive,
                _ => true,
            }
    }
}

#[derive(Debug)]
struct Op {
    kind: Kind,
    operands: Vec<Opnd>,
    coefs: Vec<f64>,
    /// Multiply every coefficient by the per-call `scale`.
    scaled: bool,
    flops: f64,
    /// Referenced by a program output: never a slot.
    is_output: bool,
}

#[derive(Debug)]
struct Program {
    n_inputs: usize,
    input_shapes: Vec<Vec<usize>>,
    ops: Vec<Op>,
    outputs: Vec<Opnd>,
    /// Op indices per dependency level, heaviest first.
    levels: Vec<Vec<usize>>,
}

type Slots = Vec<Option<ArrayD<f64>>>;
enum Resolved<'a> {
    View(ArrayViewD<'a, f64>),
    Owned(ArrayD<f64>),
}

impl Resolved<'_> {
    fn view(&self) -> ArrayViewD<'_, f64> {
        match self {
            Self::View(v) => v.view(),
            Self::Owned(a) => a.view(),
        }
    }
    fn broadcast(&self, shape: &[usize]) -> Option<ArrayViewD<'_, f64>> {
        match self {
            Self::View(v) => v.broadcast(IxDyn(shape)),
            Self::Owned(a) => a.broadcast(IxDyn(shape)),
        }
    }
    fn into_owned(self) -> ArrayD<f64> {
        match self {
            Self::View(v) => v.to_owned(),
            Self::Owned(a) => a,
        }
    }
}

fn parse_opnd(o: OpndPy) -> Result<Opnd, String> {
    let steps =
        o.1.into_iter()
            .map(|(k, v)| match k.as_str() {
                "p" => Ok(ViewStep::Perm(v)),
                "r" => Ok(ViewStep::Reshape(v)),
                other => Err(format!("unknown view step {other:?}")),
            })
            .collect::<Result<_, _>>()?;
    Ok(Opnd { id: o.0, steps })
}

impl Program {
    fn build(
        n_inputs: usize,
        input_shapes: Vec<Vec<usize>>,
        ops: Vec<OpPy>,
        outputs: Vec<OpndPy>,
    ) -> Result<Self, String> {
        if input_shapes.len() != n_inputs {
            return Err("one shape per input is required".into());
        }
        let mut built = Vec::with_capacity(ops.len());
        let mut level = vec![0usize; n_inputs];
        let mut levels: Vec<Vec<usize>> = Vec::new();
        for (k, (kind, operands, coefs, spec, naive, scaled, flops)) in ops.into_iter().enumerate()
        {
            let operands = operands
                .into_iter()
                .map(parse_opnd)
                .collect::<Result<Vec<_>, _>>()?;
            let (kind, arity) = match kind.as_str() {
                "bin" => (Kind::Bin { spec, naive }, 2),
                "lin" => (Kind::Lin, operands.len()),
                "mul" => (Kind::Ew { div: false }, 2),
                "div" => (Kind::Ew { div: true }, 2),
                other => return Err(format!("unknown op kind {other:?}")),
            };
            let want_coefs = if matches!(kind, Kind::Lin) { arity } else { 1 };
            if operands.len() != arity || arity == 0 || coefs.len() != want_coefs {
                return Err(format!("op {k}: wrong operand or coefficient count"));
            }
            let mut lv = 0;
            for o in &operands {
                if o.id >= n_inputs + k {
                    return Err(format!("op {k} reads value {} not yet computed", o.id));
                }
                lv = lv.max(level[o.id] + 1);
            }
            level.push(lv);
            if levels.len() < lv {
                levels.resize(lv, Vec::new());
            }
            levels[lv - 1].push(k);
            built.push(Op {
                kind,
                operands,
                coefs,
                scaled,
                flops,
                is_output: false,
            });
        }
        let outputs = outputs
            .into_iter()
            .map(parse_opnd)
            .collect::<Result<Vec<_>, _>>()?;
        for o in &outputs {
            if o.id >= n_inputs + built.len() {
                return Err(format!("output reads missing value {}", o.id));
            }
            if o.id >= n_inputs {
                built[o.id - n_inputs].is_output = true;
            }
        }
        for lv in &mut levels {
            lv.sort_by(|&a, &b| built[b].flops.total_cmp(&built[a].flops));
        }
        Ok(Self {
            n_inputs,
            input_shapes,
            ops: built,
            outputs,
            levels,
        })
    }
}

// ---------------------------------------------------------------------------
// Operand views
// ---------------------------------------------------------------------------

fn check_perm(axes: &[usize], ndim: usize) -> Result<(), String> {
    let mut seen = vec![false; ndim];
    if axes.len() != ndim
        || axes
            .iter()
            .any(|&a| a >= ndim || std::mem::replace(&mut seen[a], true))
    {
        return Err(format!("{axes:?} is not a permutation of {ndim} axes"));
    }
    Ok(())
}

fn reshape_owned(a: ArrayD<f64>, shape: &[usize]) -> Result<ArrayD<f64>, String> {
    let a = if a.is_standard_layout() {
        a
    } else {
        a.as_standard_layout().into_owned()
    };
    a.into_shape_with_order(IxDyn(shape))
        .map_err(|e| format!("reshape to {shape:?}: {e}"))
}

fn apply_step<'a>(cur: Resolved<'a>, step: &ViewStep) -> Result<Resolved<'a>, String> {
    match step {
        ViewStep::Perm(ax) => {
            check_perm(ax, cur.view().ndim())?;
            Ok(match cur {
                Resolved::View(v) => Resolved::View(v.permuted_axes(IxDyn(ax))),
                Resolved::Owned(a) => Resolved::Owned(a.permuted_axes(IxDyn(ax))),
            })
        }
        ViewStep::Reshape(sh) => {
            let n = cur.view().len();
            if sh.iter().product::<usize>() != n {
                return Err(format!("cannot reshape {n} elements to {sh:?}"));
            }
            Ok(match cur {
                Resolved::View(v) => match v.clone().into_shape_with_order(IxDyn(sh)) {
                    Ok(r) => Resolved::View(r),
                    Err(_) => Resolved::Owned(reshape_owned(v.to_owned(), sh)?),
                },
                Resolved::Owned(a) => Resolved::Owned(reshape_owned(a, sh)?),
            })
        }
    }
}

fn resolve<'a>(
    o: &Opnd,
    n_in: usize,
    inputs: &'a [ArrayViewD<'_, f64>],
    store: &'a [Option<ArrayD<f64>>],
) -> Result<Resolved<'a>, String> {
    let base: ArrayViewD<'a, f64> = if o.id < n_in {
        inputs[o.id].view()
    } else {
        store[o.id]
            .as_ref()
            .ok_or_else(|| format!("value {} is not available", o.id))?
            .view()
    };
    o.steps
        .iter()
        .try_fold(Resolved::View(base), |cur, s| apply_step(cur, s))
}

fn apply_steps_owned(mut a: ArrayD<f64>, steps: &[ViewStep]) -> Result<ArrayD<f64>, String> {
    for s in steps {
        a = match s {
            ViewStep::Perm(ax) => {
                check_perm(ax, a.ndim())?;
                a.permuted_axes(IxDyn(ax))
            }
            ViewStep::Reshape(sh) => {
                if sh.iter().product::<usize>() != a.len() {
                    return Err(format!("cannot reshape {} elements to {sh:?}", a.len()));
                }
                reshape_owned(a, sh)?
            }
        };
    }
    Ok(a)
}

// ---------------------------------------------------------------------------
// Steps
// ---------------------------------------------------------------------------

/// The one place a binary contraction is computed. `einsum_dyn` allocates its
/// result and does not apply `scale` to an empty product, which the Python
/// `contract` fixes up the same way (a non-finite scale times 0 is NaN).
fn engine_binary(
    spec: &str,
    a: ArrayViewD<f64>,
    b: ArrayViewD<f64>,
    scale: f64,
) -> Result<ArrayD<f64>, String> {
    let empty = a.is_empty() || b.is_empty();
    let (inner, post) = if scale != 1.0 && empty {
        (1.0, scale)
    } else {
        (scale, 1.0)
    };
    let mut r = einsum_dyn(spec, a, b, inner).map_err(|e| e.to_string())?;
    if post != 1.0 {
        r.mapv_inplace(|x| x * post);
    }
    Ok(r)
}

/// An element-wise / batched-dot step the Python planner keeps out of the GEMM
/// engine: output elements in parallel, each summing its shared-and-dropped
/// indices. Same rounding class as `numpy.einsum` (a different summation
/// order, not bit-identical).
fn naive_binary(
    spec: &str,
    a: ArrayViewD<f64>,
    b: ArrayViewD<f64>,
    scale: f64,
) -> Result<ArrayD<f64>, String> {
    let (ins, out) = spec
        .split_once("->")
        .ok_or_else(|| format!("step {spec:?} has no '->'"))?;
    let (lt, rt) = ins
        .split_once(',')
        .ok_or_else(|| format!("step {spec:?} is not binary"))?;
    let (lt, rt, ot): (Vec<char>, Vec<char>, Vec<char>) = (
        lt.chars().collect(),
        rt.chars().collect(),
        out.chars().collect(),
    );
    if lt.len() != a.ndim() || rt.len() != b.ndim() {
        return Err(format!("step {spec:?}: operand ranks do not match"));
    }
    let mut ext: HashMap<char, usize> = HashMap::new();
    for (t, v) in [(&lt, a.shape()), (&rt, b.shape())] {
        for (&c, &n) in t.iter().zip(v) {
            if *ext.entry(c).or_insert(n) != n {
                return Err(format!("step {spec:?}: index {c:?} has two extents"));
            }
        }
    }
    let sum: Vec<char> = lt
        .iter()
        .filter(|c| rt.contains(c) && !ot.contains(c))
        .copied()
        .collect();
    if lt
        .iter()
        .chain(&rt)
        .any(|c| !ot.contains(c) && !sum.contains(c))
    {
        return Err(format!(
            "step {spec:?}: an index in one operand only must be kept in the output"
        ));
    }
    let (a, b) = (a.as_standard_layout(), b.as_standard_layout());
    let (a_sl, b_sl) = (
        a.as_slice().expect("standard"),
        b.as_slice().expect("standard"),
    );
    let cstrides = |t: &[char], shape: &[usize]| -> HashMap<char, usize> {
        let mut s = 1;
        let mut m = HashMap::new();
        for (&c, &n) in t.iter().zip(shape).rev() {
            m.insert(c, s);
            s *= n;
        }
        m
    };
    let (sa, sb) = (cstrides(&lt, a.shape()), cstrides(&rt, b.shape()));
    let get = |m: &HashMap<char, usize>, c: char| m.get(&c).copied().unwrap_or(0);
    let out_ext: Vec<usize> = ot.iter().map(|c| ext[c]).collect();
    let out_sa: Vec<usize> = ot.iter().map(|&c| get(&sa, c)).collect();
    let out_sb: Vec<usize> = ot.iter().map(|&c| get(&sb, c)).collect();
    if out_ext.contains(&0) {
        // Nothing to compute: do not build the summed-axis offsets at all.
        return ArrayD::from_shape_vec(IxDyn(&out_ext), Vec::new()).map_err(|e| e.to_string());
    }
    let mut pairs = vec![(0usize, 0usize)];
    for &c in &sum {
        let (n, da, db) = (ext[&c], get(&sa, c), get(&sb, c));
        if pairs.len().saturating_mul(n) > 1 << 26 {
            return Err(format!(
                "step {spec:?}: summed extent too large for the loop"
            ));
        }
        pairs = pairs
            .iter()
            .flat_map(|&(x, y)| (0..n).map(move |i| (x + i * da, y + i * db)))
            .collect();
    }
    let n_out: usize = out_ext.iter().product();
    let mut res = vec![0.0f64; n_out];
    const CH: usize = 4096;
    res.par_chunks_mut(CH).enumerate().for_each(|(ci, chunk)| {
        for (e, r) in chunk.iter_mut().enumerate() {
            let mut flat = ci * CH + e;
            let (mut oa, mut ob) = (0, 0);
            for d in (0..out_ext.len()).rev() {
                let x = flat % out_ext[d];
                flat /= out_ext[d];
                oa += x * out_sa[d];
                ob += x * out_sb[d];
            }
            let mut acc = 0.0;
            for &(da, db) in &pairs {
                acc += a_sl[oa + da] * b_sl[ob + db];
            }
            *r = acc * scale;
        }
    });
    ArrayD::from_shape_vec(IxDyn(&out_ext), res).map_err(|e| e.to_string())
}

fn broadcast_shape(a: &[usize], b: &[usize]) -> Result<Vec<usize>, String> {
    let n = a.len().max(b.len());
    (0..n)
        .map(|k| {
            let x = if k + a.len() >= n {
                a[k + a.len() - n]
            } else {
                1
            };
            let y = if k + b.len() >= n {
                b[k + b.len() - n]
            } else {
                1
            };
            match (x, y) {
                (x, y) if x == y => Ok(x),
                (1, y) => Ok(y),
                (x, 1) => Ok(x),
                _ => Err(format!("shapes {a:?} and {b:?} do not broadcast")),
            }
        })
        .collect()
}

/// Make `dst` an array of `shape` (kept when it already is one).
fn ensure(dst: &mut Option<ArrayD<f64>>, shape: &[usize], output: bool, allocs: &AtomicU64) {
    let ok = matches!(dst, Some(a) if a.shape() == shape && a.is_standard_layout());
    if !ok || output {
        if !output {
            allocs.fetch_add(1, Ordering::Relaxed);
        }
        *dst = Some(ArrayD::zeros(IxDyn(shape)));
    }
}

/// Run `body(row_index_or_none, out_row)` over axis-0 rows of `out` in
/// parallel (the whole array at once when it is small or one-dimensional).
fn for_rows(out: &mut ArrayD<f64>, body: &(dyn Fn(Option<usize>, ArrayViewMutD<f64>) + Sync)) {
    if out.ndim() < 2 || out.len() < PAR_ELEMS || out.shape()[0] < 2 {
        body(None, out.view_mut());
        return;
    }
    let mut rows: Vec<ArrayViewMutD<f64>> = out.axis_iter_mut(Axis(0)).collect();
    rows.par_iter_mut()
        .enumerate()
        .for_each(|(i, row)| body(Some(i), row.view_mut()));
}

fn row_of<'b>(v: &'b ArrayViewD<'_, f64>, i: Option<usize>) -> ArrayViewD<'b, f64> {
    match i {
        Some(i) => v.index_axis(Axis(0), i),
        None => v.view(),
    }
}

// ---------------------------------------------------------------------------
// Execution
// ---------------------------------------------------------------------------

impl Program {
    fn run_op(
        &self,
        k: usize,
        dst: &mut Option<ArrayD<f64>>,
        inputs: &[ArrayViewD<f64>],
        store: &[Option<ArrayD<f64>>],
        scale: f64,
        allocs: &AtomicU64,
    ) -> Result<(), String> {
        let op = &self.ops[k];
        let n_in = self.n_inputs;
        let mult = if op.scaled { scale } else { 1.0 };
        let res: Vec<Resolved> = op
            .operands
            .iter()
            .map(|o| resolve(o, n_in, inputs, store))
            .collect::<Result<_, _>>()
            .map_err(|e| format!("op {k}: {e}"))?;
        match &op.kind {
            Kind::Bin { spec, naive } => {
                let (a, b) = (res[0].view(), res[1].view());
                let c = op.coefs[0] * mult;
                // A kept slot still holding last call's result is rewritten in
                // place (`alpha*A.B + 0*C`, the engine's output-buffer form):
                // no allocation, no first-touch of a fresh array. A buffer of
                // another shape or layout, an empty operand, or any engine
                // refusal falls through to the allocating path, which then
                // reports the error itself.
                if !*naive && !a.is_empty() && !b.is_empty() {
                    if let Some(buf) = dst.as_mut() {
                        if einsum_dyn_into(spec, a.view(), b.view(), buf.view_mut(), c, 0.0).is_ok()
                        {
                            return Ok(());
                        }
                    }
                }
                let r = if *naive {
                    naive_binary(spec, a, b, c)
                } else {
                    engine_binary(spec, a, b, c)
                }
                .map_err(|e| format!("op {k} ({spec}): {e}"))?;
                *dst = Some(r);
            }
            Kind::Lin | Kind::Ew { .. } => {
                let mut shape = res[0].view().shape().to_vec();
                for r in &res[1..] {
                    shape = broadcast_shape(&shape, r.view().shape())
                        .map_err(|e| format!("op {k}: {e}"))?;
                }
                let bviews: Vec<ArrayViewD<f64>> = res
                    .iter()
                    .map(|r| {
                        r.broadcast(&shape)
                            .ok_or_else(|| format!("op {k}: cannot broadcast to {shape:?}"))
                    })
                    .collect::<Result<_, _>>()?;
                ensure(dst, &shape, op.is_output, allocs);
                let out = dst.as_mut().expect("ensured");
                let coefs: Vec<f64> = op.coefs.iter().map(|c| c * mult).collect();
                match &op.kind {
                    Kind::Lin => for_rows(out, &|i, mut row| {
                        for (t, (v, &c)) in bviews.iter().zip(&coefs).enumerate() {
                            let src = row_of(v, i);
                            if t == 0 {
                                Zip::from(&mut row).and(&src).for_each(|o, &s| *o = c * s);
                            } else {
                                Zip::from(&mut row).and(&src).for_each(|o, &s| *o += c * s);
                            }
                        }
                    }),
                    Kind::Ew { div } => {
                        let c = coefs[0];
                        for_rows(out, &|i, mut row| {
                            let (a, b) = (row_of(&bviews[0], i), row_of(&bviews[1], i));
                            Zip::from(&mut row).and(&a).and(&b).for_each(|o, &x, &y| {
                                *o = if *div { c * (x / y) } else { c * (x * y) }
                            });
                        })
                    }
                    Kind::Bin { .. } => unreachable!("handled above"),
                }
            }
        }
        Ok(())
    }

    fn run_levels(
        &self,
        store: &mut Slots,
        inputs: &[ArrayViewD<f64>],
        scale: f64,
        allocs: &AtomicU64,
    ) -> Result<(), String> {
        let n_in = self.n_inputs;
        let nested = rayon::current_thread_index().is_some();
        let threads = rayon::current_num_threads();
        for level in &self.levels {
            let mut mine: Vec<(usize, Option<ArrayD<f64>>)> =
                level.iter().map(|&k| (k, store[n_in + k].take())).collect();
            let total: f64 = level.iter().map(|&k| self.ops[k].flops).sum();
            let mut nheavy = mine.len();
            if !nested && threads > 1 {
                let heavy = level
                    .iter()
                    .take_while(|&&k| self.ops[k].flops * threads as f64 > total)
                    .count();
                if mine.len() - heavy > 1 {
                    nheavy = heavy;
                }
            }
            let shared: &[Option<ArrayD<f64>>] = store;
            let status: Result<(), String> = (|| {
                for (k, dst) in mine[..nheavy].iter_mut() {
                    self.run_op(*k, dst, inputs, shared, scale, allocs)?;
                }
                mine[nheavy..]
                    .par_iter_mut()
                    .try_for_each(|(k, dst)| self.run_op(*k, dst, inputs, shared, scale, allocs))
            })();
            for (k, dst) in mine {
                store[n_in + k] = dst;
            }
            status?;
        }
        Ok(())
    }

    /// Run the program against `slots` (this executor's persistent buffers, or
    /// throwaway ones) and return one fresh owned array per output.
    fn exec(
        &self,
        slots: &mut Slots,
        inputs: &[ArrayViewD<f64>],
        scale: f64,
        allocs: &AtomicU64,
    ) -> Result<Vec<ArrayD<f64>>, String> {
        let n_in = self.n_inputs;
        if inputs.len() != n_in {
            return Err(format!("expected {n_in} inputs, got {}", inputs.len()));
        }
        for (k, (v, want)) in inputs.iter().zip(&self.input_shapes).enumerate() {
            if v.shape() != want.as_slice() {
                return Err(format!(
                    "input {k} has shape {:?}, the plan was built for {want:?}",
                    v.shape()
                ));
            }
        }
        let mut store: Slots = (0..n_in + self.ops.len()).map(|_| None).collect();
        for (k, op) in self.ops.iter().enumerate() {
            if op.keeps_slot() {
                store[n_in + k] = slots[k].take();
            }
        }
        let result = self
            .run_levels(&mut store, inputs, scale, allocs)
            .and_then(|()| self.collect(&mut store, inputs));
        for (k, op) in self.ops.iter().enumerate() {
            if op.keeps_slot() {
                slots[k] = store[n_in + k].take();
            }
        }
        result
    }

    fn collect(
        &self,
        store: &mut Slots,
        inputs: &[ArrayViewD<f64>],
    ) -> Result<Vec<ArrayD<f64>>, String> {
        let n_in = self.n_inputs;
        let mut uses: HashMap<usize, usize> = HashMap::new();
        for o in &self.outputs {
            *uses.entry(o.id).or_default() += 1;
        }
        let mut out = Vec::with_capacity(self.outputs.len());
        for o in &self.outputs {
            let movable = o.id >= n_in && self.ops[o.id - n_in].is_output && uses[&o.id] == 1;
            let a = if movable {
                let a = store[o.id].take().ok_or("an output was not computed")?;
                apply_steps_owned(a, &o.steps)?
            } else {
                resolve(o, n_in, inputs, store)?.into_owned()
            };
            out.push(a);
        }
        Ok(out)
    }
}

/// Copy (or add) `res` into the caller's `out`.
fn deliver(
    res: &ArrayD<f64>,
    out: &mut ArrayViewMutD<f64>,
    accumulate: bool,
) -> Result<(), String> {
    if out.shape() != res.shape() {
        return Err(format!(
            "out has shape {:?}, the result has shape {:?}",
            out.shape(),
            res.shape()
        ));
    }
    if accumulate {
        *out += res;
    } else {
        out.assign(res);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Python class
// ---------------------------------------------------------------------------

#[derive(Default)]
struct State {
    slots: Slots,
}

/// The native half of `ferric.tensor_program`'s `Plan` and `Program`: one
/// lowered program for one set of input shapes, with its intermediate buffers.
/// Calls on one instance are serialized (the buffers are shared state).
#[pyclass(name = "_NativeProgram", module = "ferric")]
pub(crate) struct PyNativeProgram {
    prog: Program,
    state: Mutex<State>,
    allocs: AtomicU64,
    calls: AtomicU64,
}

impl PyNativeProgram {
    fn lock(&self) -> MutexGuard<'_, State> {
        // A panic mid-call leaves slots empty, which `exec` refills.
        let mut g = self.state.lock().unwrap_or_else(|p| p.into_inner());
        g.slots.resize_with(self.prog.ops.len(), || None);
        g
    }
}

fn to_py(py: Python<'_>, a: ArrayD<f64>) -> PyResult<PyObject> {
    if a.ndim() == 0 {
        let v = *a.iter().next().expect("0-d array holds one element");
        return Ok(v.into_pyobject(py)?.into_any().unbind());
    }
    Ok(PyArrayDyn::from_owned_array(py, a).into_any().unbind())
}

#[pymethods]
impl PyNativeProgram {
    #[new]
    fn new(
        n_inputs: usize,
        input_shapes: Vec<Vec<usize>>,
        ops: Vec<OpPy>,
        outputs: Vec<OpndPy>,
    ) -> PyResult<Self> {
        let prog = Program::build(n_inputs, input_shapes, ops, outputs)
            .map_err(crate::errors::input_err)?;
        Ok(Self {
            prog,
            state: Mutex::new(State::default()),
            allocs: AtomicU64::new(0),
            calls: AtomicU64::new(0),
        })
    }

    /// Run once. `outs` is empty or one entry per output (`None` = return a
    /// fresh array); an entry is written (or, with `accumulate`, added to) and
    /// its slot in the returned list is `None`.
    #[pyo3(signature = (inputs, outs, accumulate, scale))]
    fn run(
        &self,
        py: Python<'_>,
        inputs: Vec<PyReadonlyArrayDyn<'_, f64>>,
        outs: Vec<Option<Bound<'_, PyArrayDyn<f64>>>>,
        accumulate: bool,
        scale: f64,
    ) -> PyResult<Vec<Option<PyObject>>> {
        if !outs.is_empty() && outs.len() != self.prog.outputs.len() {
            return Err(crate::errors::input_err(
                "outs needs one entry per program output",
            ));
        }
        let views: Vec<_> = inputs.iter().map(|a| a.as_array()).collect();
        // Compute owned results first; the output arrays are not borrowed yet,
        // so an output that aliases an input cannot panic the extraction.
        let res = py
            .allow_threads(|| -> Result<Vec<ArrayD<f64>>, String> {
                let mut st = self.lock();
                let res = self.prog.exec(&mut st.slots, &views, scale, &self.allocs)?;
                drop(st);
                self.calls.fetch_add(1, Ordering::Relaxed);
                Ok(res)
            })
            .map_err(crate::errors::input_err)?;
        drop(views);
        drop(inputs);
        // Every destination is checked against its result before any is written.
        for (k, r) in res.iter().enumerate() {
            if let Some(Some(o)) = outs.get(k) {
                if o.shape() != r.shape() {
                    return Err(crate::errors::input_err(format!(
                        "out has shape {:?}, the result has shape {:?}",
                        o.shape(),
                        r.shape()
                    )));
                }
            }
        }
        let mut guards = Vec::with_capacity(outs.len());
        for o in &outs {
            guards.push(
                o.as_ref()
                    .map(|a| a.try_readwrite().map_err(crate::errors::input_err))
                    .transpose()?,
            );
        }
        let mut kept = Vec::with_capacity(res.len());
        for (k, r) in res.into_iter().enumerate() {
            match guards.get_mut(k).and_then(|g| g.as_mut()) {
                Some(g) => {
                    deliver(&r, &mut g.as_array_mut(), accumulate)
                        .map_err(crate::errors::input_err)?;
                    kept.push(None);
                }
                None => kept.push(Some(to_py(py, r)?)),
            }
        }
        Ok(kept)
    }

    /// Run the program once per item of `batch`, items in parallel on rayon,
    /// each with throwaway buffers (so peak memory is `threads` items' worth).
    fn run_many(
        &self,
        py: Python<'_>,
        batch: Vec<Vec<PyReadonlyArrayDyn<'_, f64>>>,
        scale: f64,
    ) -> PyResult<Vec<Vec<PyObject>>> {
        let items: Vec<Vec<_>> = batch
            .iter()
            .map(|it| it.iter().map(|a| a.as_array()).collect())
            .collect();
        let results = py
            .allow_threads(|| -> Result<Vec<Vec<ArrayD<f64>>>, String> {
                let scratch = AtomicU64::new(0);
                items
                    .par_iter()
                    .map(|item| {
                        let mut slots: Slots = (0..self.prog.ops.len()).map(|_| None).collect();
                        self.prog.exec(&mut slots, item, scale, &scratch)
                    })
                    .collect()
            })
            .map_err(crate::errors::input_err)?;
        self.calls.fetch_add(items.len() as u64, Ordering::Relaxed);
        results
            .into_iter()
            .map(|r| r.into_iter().map(|a| to_py(py, a)).collect())
            .collect()
    }

    /// Plan-owned intermediate buffers allocated so far (a slot is allocated on
    /// the first call and again only when its shape changes).
    #[getter]
    fn buffer_allocs(&self) -> u64 {
        self.allocs.load(Ordering::Relaxed)
    }

    #[getter]
    fn calls(&self) -> u64 {
        self.calls.load(Ordering::Relaxed)
    }

    /// Bytes held by the intermediate buffers.
    #[getter]
    fn nbytes(&self) -> usize {
        self.lock()
            .slots
            .iter()
            .flatten()
            .map(|a| a.len() * 8)
            .sum()
    }

    /// Data pointer of each slot (0 for an unallocated one), for tests that
    /// check a buffer is the same allocation on the next call.
    fn buffer_ptrs(&self) -> Vec<usize> {
        self.lock()
            .slots
            .iter()
            .map(|s| s.as_ref().map_or(0, |a| a.as_ptr() as usize))
            .collect()
    }

    /// Drop the intermediate buffers (the next call reallocates them).
    fn release(&self) {
        self.lock().slots.iter_mut().for_each(|s| *s = None);
    }

    /// Op indices per dependency level (ops of one level are independent).
    fn levels(&self) -> Vec<Vec<usize>> {
        self.prog.levels.clone()
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyNativeProgram>()
}
