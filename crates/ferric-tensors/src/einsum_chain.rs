//! Three or more operands as a fixed left-to-right chain of binary
//! contractions: `"ij,jk,kl->il"` is `((A.B).C)`.
//!
//! No contraction-order search. The chain is the order the spec is written in,
//! so the result is a deterministic function of the spec. Each step is one
//! [`einsum_dyn`] call under the binary spec rules, so those rules (no repeated
//! index in a term, no implicit single-operand sums, output listed as batch,
//! left-free, right-free) apply per step:
//!
//! - an index shared by the running result and the next operand is summed at
//!   that step unless a LATER operand or the final output still carries it, in
//!   which case it is a batch (element-wise) index of the step;
//! - an index in only one of the two that no later operand or the output
//!   carries would be a single-operand sum, which the engine refuses; the
//!   error names the step;
//! - the final output must follow the binary group order relative to the last
//!   step's two terms.
//!
//! The intermediate's index order is (batch, left-free, right-free), each in
//! term order. A spec with two operands is exactly [`einsum_dyn`].

use crate::einsum::{einsum_dyn, einsum_dyn_into, TensorError};
use ndarray::{ArrayD, ArrayViewD, ArrayViewMutD};
use std::collections::HashMap;

/// Contract `operands` (two or more) under `spec` as a left-to-right chain,
/// returning `scale` times the result. `scale` is applied in the last step.
pub fn einsum_chain_dyn(
    spec: &str,
    operands: &[ArrayViewD<f64>],
    scale: f64,
) -> Result<ArrayD<f64>, TensorError> {
    let out = chain(spec, operands, Dest::Fresh(scale))?;
    Ok(out.expect("a fresh destination returns the result"))
}

/// [`einsum_chain_dyn`] into a caller-owned buffer: the last step writes
/// `out = alpha * result + beta * out` (see [`einsum_dyn_into`]; `out` must be
/// C-contiguous and exactly the result's shape). The earlier steps still
/// allocate their intermediates.
pub fn einsum_chain_into(
    spec: &str,
    operands: &[ArrayViewD<f64>],
    out: ArrayViewMutD<f64>,
    alpha: f64,
    beta: f64,
) -> Result<(), TensorError> {
    chain(spec, operands, Dest::Into { out, alpha, beta }).map(|_| ())
}

/// Where the last step of a chain puts its result.
enum Dest<'o> {
    /// A fresh array, multiplied by the scale.
    Fresh(f64),
    /// The caller's buffer, `alpha * result + beta * out`.
    Into {
        out: ArrayViewMutD<'o, f64>,
        alpha: f64,
        beta: f64,
    },
}

/// Run one step into its destination.
fn run_step(
    step_spec: &str,
    left: ArrayViewD<f64>,
    right: ArrayViewD<f64>,
    dest: Dest,
) -> Result<Option<ArrayD<f64>>, TensorError> {
    match dest {
        Dest::Fresh(scale) => einsum_dyn(step_spec, left, right, scale).map(Some),
        Dest::Into { out, alpha, beta } => {
            einsum_dyn_into(step_spec, left, right, out, alpha, beta).map(|()| None)
        }
    }
}

fn chain(
    spec: &str,
    operands: &[ArrayViewD<f64>],
    dest: Dest,
) -> Result<Option<ArrayD<f64>>, TensorError> {
    if let Some((ins, _)) = spec.split_once("->") {
        let n_terms = ins.split(',').count();
        if n_terms != operands.len() {
            return Err(TensorError::Operand(format!(
                "spec '{spec}' has {n_terms} input terms but {} operands were given",
                operands.len()
            )));
        }
    }
    match operands {
        [a, b] => return run_step(spec, a.view(), b.view(), dest),
        [] | [_] => {
            return Err(TensorError::Operand(
                "einsum needs at least two operands".into(),
            ))
        }
        _ => {}
    }
    let spec: String = spec.chars().filter(|c| *c != ' ').collect();
    let (terms, out_term) = split_spec(&spec)?;
    let shapes: Vec<&[usize]> = operands.iter().map(|op| op.shape()).collect();
    check_extents(&spec, &terms, &shapes)?;
    let mut acc_term = terms[0].clone();
    let mut acc: Option<ArrayD<f64>> = None;
    let mut dest = Some(dest);
    for k in 1..operands.len() {
        let last = k == operands.len() - 1;
        let right = &terms[k];
        let step_out: Vec<char> = if last {
            out_term.clone()
        } else {
            step_output(&acc_term, right, &terms[k + 1..], &out_term)
        };
        let step_spec = binary_spec(&acc_term, right, &step_out);
        let left_view = match &acc {
            Some(a) => a.view(),
            None => operands[0].view(),
        };
        let step_dest = if last {
            dest.take()
                .expect("the destination is used by the last step")
        } else {
            Dest::Fresh(1.0)
        };
        let next = run_step(&step_spec, left_view, operands[k].view(), step_dest)
            .map_err(|e| step_error(&spec, k, &step_spec, e))?;
        acc = next;
        acc_term = step_out;
    }
    Ok(acc)
}

/// The input terms and the output term of a chain spec without spaces.
pub(crate) fn split_spec(spec: &str) -> Result<(Vec<Vec<char>>, Vec<char>), TensorError> {
    let (ins, out) = spec
        .split_once("->")
        .ok_or_else(|| TensorError::Spec("einsum spec must contain '->'".into()))?;
    let terms = ins.split(',').map(|t| t.chars().collect()).collect();
    Ok((terms, out.chars().collect()))
}

/// The indices of a chain's intermediate `left . right`, in order: batch,
/// left-free, right-free, each in term order, of those that a `later` term or
/// the output still carries.
pub(crate) fn step_output(
    left: &[char],
    right: &[char],
    later: &[Vec<char>],
    out: &[char],
) -> Vec<char> {
    let kept = |c: &char| later.iter().any(|t| t.contains(c)) || out.contains(c);
    let batch = left.iter().filter(|c| right.contains(c) && kept(c));
    let lfree = left.iter().filter(|c| !right.contains(c) && kept(c));
    let rfree = right.iter().filter(|c| !left.contains(c) && kept(c));
    batch.chain(lfree).chain(rfree).copied().collect()
}

/// `"left,right->out"`.
pub(crate) fn binary_spec(left: &[char], right: &[char], out: &[char]) -> String {
    let term = |t: &[char]| t.iter().collect::<String>();
    format!("{},{}->{}", term(left), term(right), term(out))
}

/// Every index has one extent across all terms, and each operand's rank is its
/// term's length. Checked before any step runs.
pub(crate) fn check_extents(
    spec: &str,
    terms: &[Vec<char>],
    shapes: &[&[usize]],
) -> Result<(), TensorError> {
    let mut extent: HashMap<char, usize> = HashMap::new();
    for (k, (term, op)) in terms.iter().zip(shapes).enumerate() {
        if term.len() != op.len() {
            return Err(TensorError::Operand(format!(
                "operand {k} has {} axes, spec '{spec}' gives it {}",
                op.len(),
                term.len()
            )));
        }
        for (&c, &n) in term.iter().zip(op.iter()) {
            if let Some(&prev) = extent.get(&c) {
                if prev != n {
                    return Err(TensorError::Operand(format!(
                        "index '{c}' has extent {prev} in an earlier operand but {n} in operand {k}"
                    )));
                }
            } else {
                extent.insert(c, n);
            }
        }
    }
    Ok(())
}

pub(crate) fn step_error(spec: &str, k: usize, step_spec: &str, e: TensorError) -> TensorError {
    let note = format!(
        "in step {k} of the left-to-right chain for '{spec}' (the binary contraction \
         '{step_spec}')"
    );
    match e {
        TensorError::Spec(m) => TensorError::Spec(format!("{m} {note}")),
        TensorError::Operand(m) => TensorError::Operand(format!("{m} {note}")),
        other => other,
    }
}
