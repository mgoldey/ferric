//! A plan for a tensor contraction under a memory budget: which one index to
//! split, how wide, what is read, and how much is held. Nothing here runs a
//! contraction ([`super::execute`] does); [`plan`] is a pure function of its
//! arguments.
//!
//! # Model
//!
//! A spec is what [`crate::einsum_chain_dyn`] takes: two operands, or a chain
//! evaluated left to right, each step one binary contraction under the rules of
//! `ferric_einsum_spec`. The order is never searched. One thing is added: a
//! step whose output lists the right term's free indices first is planned with
//! its two terms exchanged ([`PlanStep::swapped`]), the same product. So
//! `"Pac,Pbd,ijcd->ijab"` is accepted here, while `einsum_chain_dyn` wants
//! `"->abij"`.
//!
//! In a step an index is batch, left-free, right-free or contracted
//! ([`IndexClass`]). Splitting one index runs the steps that carry it once per
//! slice of it:
//!
//! - an index of the output is carried from its first step to the last, so
//!   each slice gives its own block of the output and nothing is summed;
//! - a contracted index is carried up to the step that sums it, which
//!   accumulates over the slices in order.
//!
//! Steps before the carried ones run once and their result is held through the
//! loop; steps after them run once. No split repeats arithmetic, so FLOPs never
//! depend on the split. Slicing `a` in `"Pac,Pbd,ijcd->ijab"` runs both steps
//! per slice, and `(ac|bd)` is never held whole.
//!
//! # Stored operands
//!
//! [`Placement::Panels`] says how a tensor is laid out: rows along `index`
//! (outermost), read `rows` at a time. The caller fixes `rows`, as for
//! [`crate::store::Panels`]. If the split index is the panel index, each slice
//! is read once. Otherwise the operand is streamed through its step panel by
//! panel, once per slice if that step is in the loop: this inner loop comes
//! with the storage and is not a second choice of split. Of two stored operands
//! of one step with different panels, the smaller is read whole and held.
//!
//! # Choice
//!
//! 1. No split if that fits.
//! 2. Else, for each index, the widest slices that fit. Widths are multiples of
//!    the panel rows of a tensor stored along the index. A contracted index
//!    also needs slices that are whole [`GEMM_K_BLOCK`]s of the fused
//!    contraction axis, and must be outermost in it, so that the sum runs over
//!    the blocks of the unsplit GEMM in the same order.
//! 3. Of the output indices: the fewest elements read and recomputed, then the
//!    fewest slices, then a batch index, then the index that comes first in the
//!    spec.
//! 4. A contracted index (chosen among themselves in the same way) only when no
//!    output index fits, or when it moves less than half as much.
//! 5. If nothing fits, the plan with the smallest peak, with
//!    [`ContractPlan::fits`] false: no split before a split, then the smallest
//!    class in the order of [`IndexClass`], then the first index.
//!
//! The thread count, the rank count and the free memory are never read. The
//! placements do enter, because they change what is held: a caller that wants
//! the same bits from memory, disk and recompute must make one plan and run it
//! in all three. A split of the output sums nothing, yet need not give the
//! unsplit bits: OpenBLAS rounds a GEMM cut at an odd row differently (see
//! `is_valid_band_width` in `einsum.rs`), and columns were never measured.
//!
//! # What is counted
//!
//! Operands and output, read buffers (two panels on disk, one recomputed, as
//! [`StoreWant::charged_elems`]), intermediates, the engine's gathered copies
//! of operands it cannot read in place, and a buffer for an output block that
//! is not contiguous. Not counted: the BLAS packing buffers, what a recompute
//! source needs to produce a panel, and the batch accumulators of
//! `batched_dot_into`, whose number follows the thread count.
//!
//! # What a plain einsum cannot do
//!
//! The planner knows no permutation symmetry. The pair-packed ladder
//! ([`super::ladder`]) does about half the FLOPs of the `(ac|bd)` step and a
//! quarter of the amplitude step, holds half the rows of an `a` panel, and
//! packs each block in place where the einsum gathers a second copy. The hole
//! ladder and the rings have no such packing in their closed-shell form, but the
//! hand-written rings split a contracted occupied index one at a time, which
//! rule 2 forbids unless the virtual count is a multiple of the k-block.

use crate::einsum::{gathered_elems, is_contiguous, TensorError, BATCH_ROW_MIN, GEMM_K_BLOCK};
use crate::einsum_chain::{binary_spec, check_extents, split_spec, step_error, step_output};
use crate::store::{StoreWant, Tier};
use ferric_core::memory::plan::{widest_fitting, Lifetime, MemoryPlan};
use ferric_einsum_spec::Spec;
use std::fmt;

/// Where one tensor of a contraction lives.
///
/// A tensor distributed over ranks along an index is meant to become one more
/// variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Placement {
    /// Dense in memory, C-contiguous in its term's order.
    Memory,
    /// The same tensor as that earlier operand (`B` twice in `"Pac,Pbd->..."`):
    /// held once, and read once where both are read alike.
    SameAs(usize),
    /// Rows along `index`, which is outermost in the store whatever its place
    /// in the term, read `rows` at a time.
    Panels {
        /// The index the panels run over.
        index: char,
        /// Its rows per panel.
        rows: usize,
        /// In memory, on disk, or recomputed per panel.
        tier: Tier,
    },
}

/// The placements of a contraction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Placements {
    /// One per operand.
    pub operands: Vec<Placement>,
    /// The output: in memory, or panels over its first index in memory or on
    /// disk. An output on disk is held whole unless the split index is its
    /// panel index.
    pub output: Placement,
}

impl Placements {
    /// Everything dense in memory.
    pub fn memory(operands: usize) -> Self {
        Placements {
            operands: vec![Placement::Memory; operands],
            output: Placement::Memory,
        }
    }
}

/// The role of an index in one binary contraction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum IndexClass {
    /// In both terms and the output.
    Batch,
    /// In the left term and the output.
    FreeLeft,
    /// In the right term and the output.
    FreeRight,
    /// In both terms, summed.
    Contracted,
}

impl fmt::Display for IndexClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            IndexClass::Batch => "batch",
            IndexClass::FreeLeft => "free-left",
            IndexClass::FreeRight => "free-right",
            IndexClass::Contracted => "contracted",
        })
    }
}

/// The split index of a plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Split {
    /// The index.
    pub index: char,
    /// Its class in the last step that carries it.
    pub class: IndexClass,
    /// Its extent.
    pub extent: usize,
    /// Its width per slice; the last slice may be narrower.
    pub width: usize,
    /// Number of slices.
    pub slices: usize,
}

/// One binary contraction of a plan.
#[derive(Clone, Debug, PartialEq)]
pub struct PlanStep {
    /// The spec to run, terms already exchanged when `swapped`.
    pub spec: String,
    /// Whether the right term of the chain is the left term of `spec`.
    pub swapped: bool,
    /// The class of every index, in the order batch, free-left, free-right,
    /// contracted.
    pub classes: Vec<(char, IndexClass)>,
    /// Whether the step runs once per slice; else it runs once.
    pub per_slice: bool,
    /// The panel index and rows its stored operands are streamed in.
    pub stream: Option<(char, usize)>,
    /// Floating-point operations over all slices.
    pub flops: f64,
    /// f64 held during the step beside the resident ones: intermediates,
    /// gathered copies and the output buffer.
    pub transient_elems: usize,
}

/// What [`plan`] decided.
#[derive(Clone, Debug, PartialEq)]
pub struct ContractPlan {
    /// The spec, without spaces.
    pub spec: String,
    /// The shape of each operand.
    pub shapes: Vec<Vec<usize>>,
    /// Where each tensor was planned to live. [`super::execute::contract`]
    /// reads as planned here wherever a tensor turns out to be.
    pub placements: Placements,
    /// The steps, in order.
    pub steps: Vec<PlanStep>,
    /// The split, if any.
    pub split: Option<Split>,
    /// f64 held throughout, by tensor.
    pub resident: Vec<(String, usize)>,
    /// Floating-point operations.
    pub flops: f64,
    /// Bytes read from disk.
    pub bytes_read: u64,
    /// Bytes of panels recomputed.
    pub bytes_recomputed: u64,
    /// Bytes of output written to disk.
    pub bytes_written: u64,
    /// f64 held at the peak: the resident ones and the largest step.
    pub peak_elems: usize,
    /// The budget planned for.
    pub budget_bytes: usize,
    /// Whether the peak is within the budget. When false this is the plan with
    /// the smallest peak, and the caller decides what to do.
    pub fits: bool,
}

impl ContractPlan {
    /// The peak in bytes.
    pub fn peak_bytes(&self) -> usize {
        self.peak_elems.saturating_mul(F64)
    }

    /// The shape of the output.
    pub fn output_shape(&self) -> Vec<usize> {
        let (terms, out) = self.spec.split_once("->").unwrap_or((&self.spec, ""));
        let names = terms.chars().filter(|c| *c != ',');
        let extents: Vec<(char, usize)> =
            names.zip(self.shapes.iter().flatten().copied()).collect();
        let extent = |c: char| extents.iter().find(|x| x.0 == c).map(|x| x.1);
        out.chars().filter_map(extent).collect()
    }

    /// The plan's terms as a [`MemoryPlan`] with the same peak: every resident
    /// tensor, and the steps as transients.
    pub fn memory_plan(&self) -> MemoryPlan {
        let mut m = MemoryPlan::with_budget_bytes(self.budget_bytes, self.spec.as_str());
        for (label, elems) in &self.resident {
            m.reserve(label, *elems, Lifetime::Resident);
        }
        for (k, s) in self.steps.iter().enumerate() {
            let label = format!("step {} {}", k + 1, s.spec);
            m.reserve(&label, s.transient_elems, Lifetime::Transient);
        }
        m
    }
}

impl fmt::Display for ContractPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: ", self.spec)?;
        match &self.split {
            None => writeln!(f, "no split")?,
            Some(s) => writeln!(
                f,
                "split {} ({}, {}) into {} slices of {}",
                s.index, s.class, s.extent, s.slices, s.width
            )?,
        }
        for (k, s) in self.steps.iter().enumerate() {
            write!(f, "  step {} {}", k + 1, s.spec)?;
            if s.swapped {
                write!(f, " (terms exchanged)")?;
            }
            if s.per_slice {
                write!(f, ", per slice")?;
            }
            if let Some((c, rows)) = s.stream {
                write!(f, ", in panels of {rows} {c}")?;
            }
            writeln!(f, ": {:.3e} FLOP, {} f64", s.flops, s.transient_elems)?;
        }
        for (label, elems) in &self.resident {
            writeln!(f, "  held {label}: {elems} f64")?;
        }
        writeln!(
            f,
            "  {:.3e} FLOP; {} B read, {} B recomputed, {} B written",
            self.flops, self.bytes_read, self.bytes_recomputed, self.bytes_written
        )?;
        write!(
            f,
            "  peak {} B, budget {} B{}",
            self.peak_bytes(),
            self.budget_bytes,
            if self.fits {
                ""
            } else {
                ": EXCEEDS THE BUDGET (smallest plan found)"
            }
        )
    }
}

/// Bytes per element.
const F64: usize = std::mem::size_of::<f64>();

/// Plan `spec` over operands of `shapes` at `placements` within
/// `budget_bytes`, everything the contraction holds included (see the module
/// notes). An `Err` is a malformed spec, shape or placement, never a budget
/// that is too small: that returns the smallest plan with
/// [`ContractPlan::fits`] false.
pub fn plan(
    spec: &str,
    shapes: &[&[usize]],
    placements: &Placements,
    budget_bytes: usize,
) -> Result<ContractPlan, TensorError> {
    let job = Job::new(spec, shapes, placements, GEMM_K_BLOCK)?;
    Ok(job.choose(budget_bytes))
}

/// A tensor stored in panels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Stored {
    pub(super) index: char,
    pub(super) rows: usize,
    pub(super) tier: Tier,
}

/// One operand.
#[derive(Clone, Debug)]
pub(super) struct Operand {
    pub(super) term: Vec<char>,
    /// The operand this one is the same tensor as.
    pub(super) base: Option<usize>,
    pub(super) stored: Option<Stored>,
}

/// One binary step, terms in execution order.
#[derive(Clone, Debug)]
pub(super) struct Step {
    text: String,
    pub(super) spec: Spec,
    left: Vec<char>,
    right: Vec<char>,
    pub(super) out: Vec<char>,
    pub(super) swapped: bool,
    classes: Vec<(char, IndexClass)>,
}

impl Step {
    fn new(
        left: &[char],
        right: &[char],
        out: &[char],
        swapped: bool,
    ) -> Result<Self, TensorError> {
        let text = binary_spec(left, right, out);
        let spec = ferric_einsum_spec::parse(&text).map_err(TensorError::Spec)?;
        let class = |term: &[char], axes: &[usize], class| {
            axes.iter().map(|&a| (term[a], class)).collect::<Vec<_>>()
        };
        let classes = [
            class(left, &spec.left_batch, IndexClass::Batch),
            class(left, &spec.left_free, IndexClass::FreeLeft),
            class(right, &spec.right_free, IndexClass::FreeRight),
            class(left, &spec.left_contr, IndexClass::Contracted),
        ]
        .concat();
        Ok(Step {
            text,
            spec,
            left: left.to_vec(),
            right: right.to_vec(),
            out: out.to_vec(),
            swapped,
            classes,
        })
    }

    fn carries(&self, c: char) -> bool {
        self.left.contains(&c) || self.right.contains(&c)
    }
}

/// How a split reads one operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Read {
    /// Dense in memory.
    Dense,
    /// One slice of the split index at a time, each once.
    Slice,
    /// Panel by panel in its step.
    Stream,
    /// Whole, before the first step.
    Whole,
}

/// An allocation as its term sees it: the extent and stride of each axis.
#[derive(Clone, Debug)]
struct Held {
    term: Vec<char>,
    extents: Vec<usize>,
    strides: Vec<isize>,
}

impl Held {
    /// Contiguous over `term`, with `outermost` moved to the front.
    fn new(term: &[char], extents: Vec<usize>, outermost: Option<char>) -> Self {
        let mut order: Vec<usize> = (0..term.len()).collect();
        order.sort_by_key(|&a| Some(term[a]) != outermost); // stable
        let mut strides = vec![1isize; term.len()];
        let mut inner = 1isize;
        for &a in order.iter().rev() {
            strides[a] = inner;
            inner = inner.saturating_mul(extents[a] as isize);
        }
        Held {
            term: term.to_vec(),
            extents,
            strides,
        }
    }

    fn elems(&self) -> usize {
        product(self.extents.iter().copied())
    }

    /// The shape left by `cuts` (index, width).
    fn cut(&self, cuts: &[(char, usize)]) -> Vec<usize> {
        let cut = |(c, &n): (&char, &usize)| {
            let widths = cuts.iter().filter(|x| x.0 == *c).map(|x| x.1);
            widths.fold(n, usize::min)
        };
        self.term.iter().zip(&self.extents).map(cut).collect()
    }
}

fn product(n: impl Iterator<Item = usize>) -> usize {
    n.fold(1, usize::saturating_mul)
}

/// The slice widths of `n` cut every `width`: a full one, and the last one if
/// it is narrower. A narrow last slice can need a copy the full ones do not.
fn slice_widths(width: usize, n: usize) -> Vec<usize> {
    let w = width.min(n);
    match n.checked_rem(w) {
        None | Some(0) => vec![w],
        Some(rest) => vec![w, rest],
    }
}

/// The distinct cuts of `cut` (index, width): see [`slice_widths`].
fn cut_widths(
    cut: Option<(char, usize)>,
    extent: impl Fn(char) -> usize,
) -> Vec<Option<(char, usize)>> {
    cut.map_or(vec![None], |(c, width)| {
        let widths = slice_widths(width, extent(c));
        widths.into_iter().map(|w| Some((c, w))).collect()
    })
}

fn lcm(a: usize, b: usize) -> usize {
    a / gcd(a, b) * b
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 {
        a.max(1)
    } else {
        gcd(b, a % b)
    }
}

/// A validated contraction.
#[derive(Clone, Debug)]
pub(super) struct Job {
    spec: String,
    placements: Placements,
    pub(super) operands: Vec<Operand>,
    pub(super) out: Vec<char>,
    pub(super) output: Option<Stored>,
    /// Every index and its extent, in the order the spec first names them.
    pub(super) extents: Vec<(char, usize)>,
    pub(super) steps: Vec<Step>,
    k_block: usize,
}

/// What a split costs.
#[derive(Clone, Debug)]
pub(super) struct Cost {
    resident: Vec<(String, usize)>,
    transient: Vec<usize>,
    streams: Vec<Option<(char, usize)>>,
    /// The largest step of a slice of the full width: what `peak` would count
    /// without the narrower last slice.
    full_slice: usize,
    slices: usize,
    read: u64,
    recomputed: u64,
    written: u64,
}

impl Cost {
    fn held(&self) -> usize {
        (self.resident.iter()).fold(0usize, |s, (_, n)| s.saturating_add(*n))
    }

    fn peak(&self) -> usize {
        let step = self.transient.iter().copied().max().unwrap_or(0);
        self.held().saturating_add(step)
    }

    /// The peak without the last slice. Never falls as the width grows within
    /// one of [`Job::copy_ranges`].
    fn full_peak(&self) -> usize {
        self.held().saturating_add(self.full_slice)
    }

    fn moved(&self) -> u64 {
        self.read.saturating_add(self.recomputed)
    }
}

/// An index that may be split.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Candidate {
    pub(super) index: char,
    class: IndexClass,
    /// Place in the spec.
    at: usize,
    /// Widths are multiples of this.
    pub(super) align: usize,
    /// The most multiples that still give two slices.
    pub(super) max: usize,
}

/// A candidate at its width, with its cost.
struct SizedSplit {
    of: Candidate,
    width: usize,
    cost: Cost,
}

impl SizedSplit {
    fn key(&self) -> (u64, usize, bool, usize) {
        let batch_last = self.of.class != IndexClass::Batch;
        (self.cost.moved(), self.cost.slices, batch_last, self.of.at)
    }
}

impl Job {
    pub(super) fn new(
        spec: &str,
        shapes: &[&[usize]],
        placements: &Placements,
        k_block: usize,
    ) -> Result<Self, TensorError> {
        let bad = |m: String| Err(TensorError::Operand(m));
        let spec: String = spec.chars().filter(|c| *c != ' ').collect();
        let (terms, out) = split_spec(&spec)?;
        let n = terms.len();
        if n < 2 {
            return bad("a contraction needs at least two operands".into());
        }
        if shapes.len() != n || placements.operands.len() != n {
            return bad(format!(
                "spec '{spec}' has {n} input terms but {} shapes and {} placements were given",
                shapes.len(),
                placements.operands.len()
            ));
        }
        check_extents(&spec, &terms, shapes)?;
        let mut extents: Vec<(char, usize)> = Vec::new();
        for (&c, &n) in terms.iter().flatten().zip(shapes.iter().copied().flatten()) {
            if !extents.iter().any(|x| x.0 == c) {
                extents.push((c, n));
            }
        }
        let steps = chain_steps(&spec, &terms, &out)?;
        let mut job = Job {
            spec,
            placements: placements.clone(),
            operands: Vec::with_capacity(n),
            out,
            output: None,
            extents,
            steps,
            k_block: k_block.max(1),
        };
        let results = job.steps.iter().map(|s| &s.out);
        if let Some(t) = terms.iter().chain(results).find(|t| job.too_large(t)) {
            let t: String = t.iter().collect();
            return bad(format!("the tensor '{t}' has too many elements"));
        }
        for (k, (term, p)) in terms.iter().zip(&placements.operands).enumerate() {
            let op = job.operand(k, term, *p, shapes)?;
            job.operands.push(op);
        }
        job.output = match placements.output {
            Placement::Memory => None,
            Placement::Panels { index, rows, tier }
                if job.out.first() == Some(&index) && tier != Tier::Recompute =>
            {
                Some(Stored { index, rows, tier })
            }
            other => {
                return bad(format!(
                    "output of '{}': {other:?} is neither memory nor panels over its first index \
                     in memory or on disk",
                    job.spec
                ))
            }
        };
        Ok(job)
    }

    fn operand(
        &self,
        k: usize,
        term: &[char],
        placement: Placement,
        shapes: &[&[usize]],
    ) -> Result<Operand, TensorError> {
        let bad = |m: String| Err(TensorError::Operand(format!("operand {k}: {m}")));
        let (base, stored) = match placement {
            Placement::Memory => (None, None),
            Placement::Panels { index, rows, tier } => {
                if !term.contains(&index) {
                    return bad(format!("its panel index '{index}' is not in its term"));
                }
                (None, Some(Stored { index, rows, tier }))
            }
            Placement::SameAs(b) => {
                let Some(first) = self.operands.get(b) else {
                    return bad(format!(
                        "it is the same as {b}, which is not an earlier operand"
                    ));
                };
                if first.base.is_some() || shapes[b] != shapes[k] {
                    return bad(format!(
                        "it is the same as {b}, which has another shape or is itself a repeat"
                    ));
                }
                let stored = first.stored.map(|s| {
                    let axis = first.term.iter().position(|&c| c == s.index);
                    Stored {
                        index: term[axis.expect("checked when the first was placed")],
                        ..s
                    }
                });
                (Some(b), stored)
            }
        };
        Ok(Operand {
            term: term.to_vec(),
            base,
            stored,
        })
    }

    fn too_large(&self, term: &[char]) -> bool {
        term.iter()
            .try_fold(1isize, |n, &c| {
                n.checked_mul(isize::try_from(self.extent(c)).ok()?)
            })
            .is_none()
    }

    /// The extent of `c`, which some term names.
    pub(super) fn extent(&self, c: char) -> usize {
        let at = self.extents.iter().find(|x| x.0 == c);
        at.expect("every index of the spec has an extent").1
    }

    pub(super) fn full(&self, term: &[char]) -> Vec<usize> {
        term.iter().map(|&c| self.extent(c)).collect()
    }

    fn elems(&self, term: &[char]) -> usize {
        product(term.iter().map(|&c| self.extent(c)))
    }

    /// The first and last step that carry `c`.
    pub(super) fn carried(&self, c: char) -> (usize, usize) {
        let first = self.steps.iter().position(|s| s.carries(c));
        let last = self.steps.iter().rposition(|s| s.carries(c));
        (
            first.expect("an index is in some step"),
            last.expect("an index is in some step"),
        )
    }

    /// The step that reads operand `k`.
    pub(super) fn step_of(k: usize) -> usize {
        k.saturating_sub(1)
    }

    /// How each operand is read when `split` is cut, and what each step
    /// streams (see the module notes).
    pub(super) fn reads(&self, split: Option<char>) -> (Vec<Read>, Vec<Option<(char, usize)>>) {
        let mut reads = vec![Read::Dense; self.operands.len()];
        let mut streams = vec![None; self.steps.len()];
        let panel = |k: usize| self.operands[k].stored.map(|s| (s.index, s.rows.max(1)));
        for (i, stream) in streams.iter_mut().enumerate() {
            let mut left: Vec<usize> = Vec::new();
            for k in (0..self.operands.len()).filter(|&k| Self::step_of(k) == i) {
                match self.operands[k].stored {
                    None => {}
                    Some(s) if Some(s.index) == split => reads[k] = Read::Slice,
                    Some(_) => left.push(k),
                }
            }
            if let [a, b] = left[..] {
                if panel(a) != panel(b) {
                    let elems = |k: usize| self.elems(&self.operands[k].term);
                    let whole = if elems(a) < elems(b) { a } else { b };
                    reads[whole] = Read::Whole;
                    left.retain(|&k| k != whole);
                }
            }
            for k in left {
                reads[k] = Read::Stream;
                *stream = panel(k);
            }
        }
        (reads, streams)
    }

    /// What the contraction costs with `split` (index, width).
    pub(super) fn cost(&self, split: Option<(char, usize)>) -> Cost {
        let index = split.map(|s| s.0);
        let width = split.map_or(1, |s| s.1.max(1));
        let slices = split.map_or(1, |(c, _)| self.extent(c).div_ceil(width));
        let in_loop = split.map(|(c, _)| self.carried(c));
        let looped = |i: usize| in_loop.is_some_and(|(f, l)| (f..=l).contains(&i));
        let (reads, streams) = self.reads(index);
        let mut cost = Cost {
            resident: Vec::new(),
            transient: Vec::new(),
            streams,
            full_slice: 0,
            slices,
            read: 0,
            recomputed: 0,
            written: 0,
        };
        let held = self.place_operands(&reads, width, &looped, &mut cost);
        let output = self.place_output(split, &mut cost);
        for i in 0..self.steps.len() {
            let live = self.live_intermediates(i, in_loop.filter(|_| looped(i)));
            let mut most = 0usize;
            let widths = cut_widths(split, |c| self.extent(c));
            for (nth, slice) in widths.into_iter().enumerate() {
                let slice: Vec<(char, usize)> = slice.into_iter().collect();
                let inter = |j: usize| {
                    let term = &self.steps[j].out;
                    Held::new(
                        term,
                        Held::new(term, self.full(term), None).cut(&slice),
                        None,
                    )
                };
                let between =
                    (live.iter()).fold(0usize, |s, &j| s.saturating_add(inter(j).elems()));
                let first = if i == 0 {
                    held[0].clone()
                } else {
                    inter(i - 1)
                };
                let dest = if i + 1 == self.steps.len() {
                    output.clone()
                } else {
                    inter(i)
                };
                let extra =
                    self.step_scratch(i, [&first, &held[i + 1]], &dest, &slice, cost.streams[i]);
                most = most.max(between.saturating_add(extra));
                if nth == 0 {
                    cost.full_slice = cost.full_slice.max(most);
                }
            }
            cost.transient.push(most);
        }
        cost
    }

    /// The intermediates alive during step `i`: its own input and result, and
    /// in the loop the input that every slice reads and the sum they add to.
    fn live_intermediates(&self, i: usize, in_loop: Option<(usize, usize)>) -> Vec<usize> {
        let last = self.steps.len() - 1;
        let mut live = vec![i.checked_sub(1), Some(i)];
        if let Some((f, l)) = in_loop {
            live.extend([f.checked_sub(1), Some(l)]);
        }
        let mut live: Vec<usize> = live.into_iter().flatten().filter(|&j| j < last).collect();
        live.sort_unstable();
        live.dedup();
        live
    }

    /// Copies and output buffer of step `i` in one slice, the largest over its
    /// panels.
    fn step_scratch(
        &self,
        i: usize,
        [first, second]: [&Held; 2],
        dest: &Held,
        slice: &[(char, usize)],
        stream: Option<(char, usize)>,
    ) -> usize {
        let step = &self.steps[i];
        let (left, right) = if step.swapped {
            (second, first)
        } else {
            (first, second)
        };
        let panels = cut_widths(stream, |c| self.extent(c));
        let of_panel = |panel: Option<(char, usize)>| {
            let cuts: Vec<(char, usize)> = slice.iter().copied().chain(panel).collect();
            let copied = gathered_elems(
                &step.spec,
                (&left.cut(&cuts), &left.strides),
                (&right.cut(&cuts), &right.strides),
            );
            let block = dest.cut(&cuts);
            if is_contiguous(&block, &dest.strides) {
                copied
            } else {
                copied.saturating_add(product(block.into_iter()))
            }
        };
        panels.into_iter().map(of_panel).max().unwrap_or(0)
    }

    /// Charge every operand and its reads to `cost`; the layouts they have.
    fn place_operands(
        &self,
        reads: &[Read],
        width: usize,
        looped: &impl Fn(usize) -> bool,
        cost: &mut Cost,
    ) -> Vec<Held> {
        let mut out = Vec::with_capacity(reads.len());
        for (k, (op, &read)) in self.operands.iter().zip(reads).enumerate() {
            let name: String = op.term.iter().collect();
            let label = format!("operand {k} {name}");
            let elems = self.elems(&op.term);
            let mut extents = self.full(&op.term);
            let shared = op.base.is_some_and(|b| reads[b] == read);
            let Some(s) = op.stored else {
                if op.base.is_none() {
                    cost.resident.push((label, elems));
                }
                out.push(Held::new(&op.term, extents, None));
                continue;
            };
            let axis = op.term.iter().position(|&c| c == s.index);
            let axis = axis.expect("checked when the operand was placed");
            let n = extents[axis];
            let rows = match read {
                Read::Slice => width,
                Read::Stream => s.rows.max(1),
                Read::Whole | Read::Dense => n,
            }
            .min(n);
            let charged = match (s.tier, read) {
                (Tier::Memory, _) | (_, Read::Whole) => elems,
                _ => {
                    let cols = elems.checked_div(n).unwrap_or(0);
                    StoreWant::new("", n, cols, rows).charged_elems(s.tier)
                }
            };
            let once = if s.tier == Tier::Memory {
                op.base.is_none()
            } else {
                !shared
            };
            if once {
                cost.resident.push((label, charged));
            }
            if s.tier != Tier::Memory {
                extents[axis] = rows;
            }
            out.push(Held::new(&op.term, extents, Some(s.index)));

            let step = Self::step_of(k);
            let together = op.base.is_some_and(|b| Self::step_of(b) == step);
            let passes = match read {
                Read::Stream if shared && together => 0,
                Read::Stream if looped(step) => cost.slices,
                Read::Stream => 1,
                _ => usize::from(!shared),
            };
            let bytes = (elems as u64)
                .saturating_mul(F64 as u64)
                .saturating_mul(passes as u64);
            match s.tier {
                Tier::Memory => {}
                Tier::Disk => cost.read = cost.read.saturating_add(bytes),
                Tier::Recompute => cost.recomputed = cost.recomputed.saturating_add(bytes),
            }
        }
        out
    }

    /// Charge the output to `cost`; the layout it has.
    fn place_output(&self, split: Option<(char, usize)>, cost: &mut Cost) -> Held {
        let mut extents = self.full(&self.out);
        if let Some(s) = self.output.filter(|s| s.tier == Tier::Disk) {
            cost.written = (self.elems(&self.out) as u64).saturating_mul(F64 as u64);
            if let Some((_, w)) = split.filter(|x| x.0 == s.index) {
                extents[0] = extents[0].min(w);
            }
        }
        let held = Held::new(&self.out, extents, None);
        let name: String = self.out.iter().collect();
        cost.resident.push((format!("output {name}"), held.elems()));
        held
    }

    /// Every index that can be split, in the order of the spec.
    pub(super) fn candidates(&self) -> Vec<Candidate> {
        let of = |(at, &(index, n)): (usize, &(char, usize))| {
            if n < 2 {
                return None;
            }
            let stored = self.operands.iter().map(|op| op.stored);
            let align = stored
                .chain([self.output])
                .flatten()
                .filter(|s| s.index == index)
                .fold(1, |a, s| lcm(a, s.rows.clamp(1, n)));
            let step = &self.steps[self.carried(index).1];
            let class = step.classes.iter().find(|x| x.0 == index)?.1;
            let align = if class == IndexClass::Contracted {
                // Extents of the fused contraction axis, outermost first.
                let mut fused = (step.classes.iter())
                    .filter(|x| x.1 == class && self.extent(x.0) > 1)
                    .map(|x| (x.0, self.extent(x.0)));
                if fused.next()?.0 != index {
                    return None;
                }
                let inner = product(fused.map(|x| x.1));
                lcm(align, self.k_block / gcd(self.k_block, inner))
            } else {
                align
            };
            let max = (n - 1) / align;
            (max > 0).then_some(Candidate {
                index,
                class,
                at,
                align,
                max,
            })
        };
        self.extents.iter().enumerate().filter_map(of).collect()
    }

    /// `c` at `m` times its alignment.
    fn sized(&self, c: Candidate, m: usize) -> SizedSplit {
        let width = m * c.align;
        SizedSplit {
            of: c,
            width,
            cost: self.cost(Some((c.index, width))),
        }
    }

    /// The multiples of `c.align` in ranges `(first, last)`, ascending, over
    /// which a slice needs copies of the same tensors, so that its memory grows
    /// with its width. A copy comes or goes where the slice stops being one
    /// element wide (an axis of extent 1 has no stride) and where a batched dot
    /// reaches [`BATCH_ROW_MIN`] batch elements.
    fn copy_ranges(&self, c: Candidate) -> Vec<(usize, usize)> {
        let (_, streams) = self.reads(Some(c.index));
        let mut widths = vec![1, 2];
        for (step, stream) in self.steps.iter().zip(streams) {
            let batch: Vec<char> = (step.classes.iter())
                .filter(|x| x.1 == IndexClass::Batch)
                .map(|x| x.0)
                .collect();
            if !batch.contains(&c.index) {
                continue;
            }
            for panel in cut_widths(stream, |x| self.extent(x)) {
                let others = batch.iter().filter(|&&x| x != c.index);
                let others = product(others.map(|&x| match panel {
                    Some((p, rows)) if p == x => rows,
                    _ => self.extent(x),
                }));
                widths.push(BATCH_ROW_MIN.div_ceil(others.max(1)));
            }
        }
        let mut first: Vec<usize> = (widths.into_iter())
            .map(|w| w.div_ceil(c.align))
            .filter(|&m| m <= c.max)
            .collect();
        first.sort_unstable();
        first.dedup();
        let last = first.iter().skip(1).map(|m| m - 1).chain([c.max]);
        first.iter().copied().zip(last).collect()
    }

    /// `c` at the widest width within `elems`, or at its smallest peak when no
    /// width fits.
    fn widest(&self, c: Candidate, elems: usize) -> SizedSplit {
        self.widest_by(c, elems, &|m| self.sized(c, m))
    }

    /// [`Self::widest`] over `at(m)`, the split at the `m`-th width.
    ///
    /// In each range of [`Self::copy_ranges`], from the widest, bisect on the
    /// full slices and step down past the widths whose last slice does not
    /// fit. Such a last slice lies in a lower range, so it is narrower than
    /// [`BATCH_ROW_MIN`], and the steps are few however long the index is.
    fn widest_by(
        &self,
        c: Candidate,
        elems: usize,
        at: &dyn Fn(usize) -> SizedSplit,
    ) -> SizedSplit {
        let full_fits = |m: usize| at(m).cost.full_peak() <= elems;
        for (first, last) in self.copy_ranges(c).into_iter().rev() {
            if !full_fits(first) {
                continue;
            }
            let top = first - 1 + widest_fitting(last - first + 1, |k| full_fits(first - 1 + k));
            let mut down = (first..=top).rev().map(at);
            if let Some(o) = down.find(|o| o.cost.peak() <= elems) {
                return o;
            }
        }
        let (one, two) = (at(1), at(c.max.min(2)));
        if two.cost.peak() < one.cost.peak() {
            two
        } else {
            one
        }
    }

    pub(super) fn choose(&self, budget_bytes: usize) -> ContractPlan {
        let elems = budget_bytes / F64;
        let whole = self.cost(None);
        if whole.peak() <= elems {
            return self.record(None, whole, budget_bytes);
        }
        let (fit, over): (Vec<_>, Vec<_>) = (self.candidates().into_iter())
            .map(|c| self.widest(c, elems))
            .partition(|o| o.cost.peak() <= elems);
        if fit.is_empty() {
            let least = (over.into_iter()).min_by_key(|o| (o.cost.peak(), o.of.class, o.of.at));
            return match least {
                Some(o) if o.cost.peak() < whole.peak() => {
                    self.record(Some((o.of, o.width)), o.cost, budget_bytes)
                }
                _ => self.record(None, whole, budget_bytes),
            };
        }
        let (summed, free): (Vec<_>, Vec<_>) =
            (fit.into_iter()).partition(|o| o.of.class == IndexClass::Contracted);
        let best = |v: Vec<SizedSplit>| v.into_iter().min_by_key(SizedSplit::key);
        let o = match (best(free), best(summed)) {
            (Some(f), Some(s)) if s.cost.moved() < f.cost.moved().div_ceil(2) => s,
            (Some(f), _) => f,
            (None, Some(s)) => s,
            (None, None) => unreachable!("some split fits"),
        };
        self.record(Some((o.of, o.width)), o.cost, budget_bytes)
    }

    pub(super) fn record(
        &self,
        split: Option<(Candidate, usize)>,
        cost: Cost,
        budget_bytes: usize,
    ) -> ContractPlan {
        let in_loop = split.map(|(c, _)| self.carried(c.index));
        let steps: Vec<PlanStep> = (self.steps.iter().enumerate())
            .map(|(i, s)| PlanStep {
                spec: s.text.clone(),
                swapped: s.swapped,
                classes: s.classes.clone(),
                per_slice: in_loop.is_some_and(|(f, l)| (f..=l).contains(&i)),
                stream: cost.streams[i],
                flops: self.flops(s),
                transient_elems: cost.transient[i],
            })
            .collect();
        let peak_elems = cost.peak();
        ContractPlan {
            spec: self.spec.clone(),
            shapes: self.operands.iter().map(|op| self.full(&op.term)).collect(),
            placements: self.placements.clone(),
            flops: steps.iter().map(|s| s.flops).sum(),
            steps,
            split: split.map(|(c, width)| Split {
                index: c.index,
                class: c.class,
                extent: self.extent(c.index),
                width,
                slices: cost.slices,
            }),
            resident: cost.resident,
            bytes_read: cost.read,
            bytes_recomputed: cost.recomputed,
            bytes_written: cost.written,
            peak_elems,
            budget_bytes,
            fits: peak_elems <= budget_bytes / F64,
        }
    }

    /// A multiplication and an addition per term of the sums; one
    /// multiplication per element where nothing is summed.
    fn flops(&self, s: &Step) -> f64 {
        let n = |x: &(char, IndexClass)| self.extent(x.0) as f64;
        let summed = s.classes.iter().filter(|x| x.1 == IndexClass::Contracted);
        let per_term = if summed.map(n).product::<f64>() == 1.0 {
            1.0
        } else {
            2.0
        };
        per_term * s.classes.iter().map(n).product::<f64>()
    }
}

/// The binary steps of a chain, left to right.
fn chain_steps(spec: &str, terms: &[Vec<char>], out: &[char]) -> Result<Vec<Step>, TensorError> {
    let mut steps = Vec::with_capacity(terms.len() - 1);
    let mut acc = terms[0].clone();
    for (k, right) in terms.iter().enumerate().skip(1) {
        let last = k + 1 == terms.len();
        let result = if last {
            out.to_vec()
        } else {
            step_output(&acc, right, &terms[k + 1..], out)
        };
        let step = Step::new(&acc, right, &result, false)
            .or_else(|e| Step::new(right, &acc, &result, true).map_err(|_| e))
            .map_err(|e| step_error(spec, k, &binary_spec(&acc, right, &result), e))?;
        steps.push(step);
        acc = result;
    }
    Ok(steps)
}

#[cfg(test)]
pub(super) mod tests;
