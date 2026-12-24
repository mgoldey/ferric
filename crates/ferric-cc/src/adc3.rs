//! Strict ADC(3) singlet excitation energies of a closed-shell RHF reference
//! (polarization propagator, Trofimov–Stelter–Schirmer, J. Chem. Phys. 111,
//! 9982 (1999); spin-adapted closed-shell form of PySCF `radc_ee`).
//!
//! # The matrix
//!
//! Singles (`ia`) and doubles (`ijab`, the closed-shell αβ amplitude) of a
//! singlet excitation, in PySCF's representation:
//!
//! * `M11` to third order, from the first-order doubles `t_ijab^(1)` (the MP1
//!   amplitudes), the second-order doubles `t^(2)` and the second-order singles
//!   `t_ia^(2)`: built once as a dense `(o v) × (o v)` matrix, except five
//!   `t^(1) t^(1)` terms that `sigma_terms` applies to each trial vector;
//! * `M12`, `M21` to second order and `M22` to first order (the orbital-energy
//!   diagonal plus the `oooo`, `vvvv` ladder and `ovvo`/`oovv` ring terms):
//!   applied to each trial vector, never stored.
//!
//! # The singlet space
//!
//! A singlet has `y_ijab = y_jiba`, and the matrix maps such a vector to such a
//! vector. On the `y_ijab = −y_jiba` complement it has eigenvalues that are not
//! excitation energies, so the solver never sees that part: its vectors hold
//! `x` and the lower triangle of `y` as an `(ia, jb)` matrix, the packing of
//! [`crate::eom_ccsd`]. The packed matrix is the exact restriction to the
//! singlets, and its eigenvalues are all the singlet roots.
//!
//! The doubles metric is `G = 1 − ½ P_ab`, so the matrix is not symmetric in
//! the plain dot product and the eigenproblem goes to the non-symmetric
//! Davidson of [`ferric_solve::davidson_nonsymmetric`]; its roots are real.
//!
//! Every contraction past the zeroth order lives in the private generated
//! module `adc3_terms`: PySCF's in-core `get_imds` as a table of terms
//! (`M11_TERMS`, evaluated by `m11_from_terms`) and its `matvec` as one Rust
//! call per einsum (`scripts/gen_adc3_terms.py`). This module holds
//! what PySCF writes outside those einsums: the integral blocks, the
//! amplitudes, the zeroth-order diagonals and the solver.
//!
//! # Integrals and cost
//!
//! Every block comes from one RI factorization, `(pq|rs) = Σ_P B^P_pq B^P_rs`,
//! held densely, `vvvv` included (`v⁴` elements). The `vvvv` terms of `M11`
//! cost `O(o² v⁴)` once and the doubles ladder `O(o² v⁴)` per product, the
//! same order as one EOM-CCSD product; memory is EOM-like (dense `vvvv`, and
//! `o² v²` per Davidson vector).

use crate::adc3_terms::{sigma_terms, M11_TERMS};
use crate::eom_ccsd::{ein, pack, packed_len, perm, unconverged, unpack, vector_by_vector};
use ferric_core::davidson::{guess_count, guess_floor, DavidsonSettings};
use ferric_core::memory::plan::{Lifetime, MemoryPlan};
use ferric_core::mol::Molecule;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mp2::mo_transform::{transform_3center_oo, transform_3center_ov, transform_3center_vv};
use ferric_mp2::rimp2::{active_occ, cholesky_inverse_sqrt};
use ferric_mp2::spinorbital::build_b;
use ferric_scf::PreparedAux;
use ferric_scf::ScfResult;
use ferric_solve::{
    davidson_nonsymmetric, nonsymmetric_space_floor, nonsymmetric_space_for,
    nonsymmetric_work_vectors, Outcome,
};
use ferric_tensors::store::Tier;
use ferric_tensors::Axis;
use ndarray::{s, Array1, Array2, ArrayD, ArrayView1, Dimension, Ix2, IxDyn};
use std::borrow::Cow;
use std::collections::HashMap;

/// Controls of an ADC(3) singlet solve.
#[derive(Debug, Clone, PartialEq)]
pub struct Adc3Config {
    /// Number of lowest singlet roots, at most the singlet singles and doubles
    /// ([`Adc3Operator::dim`]). Past the singles count some roots are double
    /// excitations, which the first-order doubles block describes poorly: see
    /// [`Adc3Result::singles_weight`].
    pub n_roots: usize,
    /// Davidson residual-norm threshold (Hartree, unit packed vector). The matrix is
    /// not symmetric, so the eigenvalue error is first order in it.
    pub conv_tol: f64,
    /// Davidson iteration cap.
    pub max_iter: usize,
    /// Davidson subspace cap (`None`: the solver's default).
    pub max_space: Option<usize>,
    /// Memory budget for the resident tensors (`None`: process default).
    pub memory_budget_bytes: Option<usize>,
}

impl Default for Adc3Config {
    fn default() -> Self {
        Self {
            n_roots: 5,
            conv_tol: 1e-6,
            max_iter: 100,
            max_space: None,
            memory_budget_bytes: None,
        }
    }
}

/// Converged ADC(3) singlet roots.
#[derive(Debug, Clone)]
pub struct Adc3Result {
    /// Excitation energies ω (Hartree), ascending.
    pub excitation_energies: Vec<f64>,
    /// Singles part `x[i,a]` of each eigenvector, the whole vector scaled to
    /// unit norm in the doubles metric (`‖x‖² + ⟨y, G y⟩ = 1`, PySCF
    /// `renormalize_eigenvectors`).
    pub singles: Vec<Array2<f64>>,
    /// Singles weight `‖x‖²` of each root in that norm.
    pub singles_weight: Vec<f64>,
    /// Final Davidson residual norm of each root.
    pub residuals: Vec<f64>,
    /// Davidson iterations.
    pub iterations: usize,
    /// Products of the whole matrix with a trial vector.
    pub products: usize,
    /// RI-MP2 correlation energy of the first-order amplitudes (Hartree).
    pub mp2_correlation_energy: f64,
}

/// The dimensions the ADC(3) memory plan depends on.
#[derive(Debug, Clone, Copy)]
pub struct Adc3Shape {
    /// Active occupied spatial orbitals.
    pub no: usize,
    /// Virtual spatial orbitals.
    pub nv: usize,
    /// AO basis functions.
    pub nbas: usize,
    /// Auxiliary basis functions.
    pub naux: usize,
    /// Davidson subspace columns held (vectors and products each).
    pub max_space: usize,
    /// Vectors the solver holds in memory beside the subspace
    /// ([`nonsymmetric_work_vectors`]).
    pub work_vectors: usize,
}

/// The ADC(3) memory plan (elements of f64).
///
/// Resident: the dense integral blocks (`vvvv` dominates), three amplitude
/// sets, `M11`, and the Davidson vectors and products over the packed
/// singles+doubles singlet space. Transient: the AO 3-index tensor and the RI
/// factors during setup, and one product: its intermediates (a few `o² v²`,
/// and the `o v³` of the generated three-operand terms) beside the solver's
/// block of trial vectors, their images and the Ritz vectors.
pub fn adc3_memory_plan(shape: Adc3Shape, budget_bytes: usize) -> MemoryPlan {
    let Adc3Shape {
        no,
        nv,
        nbas,
        naux,
        max_space,
        work_vectors,
    } = shape;
    let sq = |x: usize| x.saturating_mul(x);
    let oovv = sq(no).saturating_mul(sq(nv));
    let nov = no.saturating_mul(nv);
    let dim = packed_len(no, nv);
    let mut plan =
        MemoryPlan::with_budget_bytes(budget_bytes, format!("ADC(3) singlets (no={no}, nv={nv})"));
    plan.reserve(
        "eri3_ao (P|mn) and the RI factors",
        naux.saturating_mul(
            sq(nbas)
                .saturating_add(nov)
                .saturating_add(sq(no))
                .saturating_add(sq(nv)),
        ),
        Lifetime::Transient,
    );
    plan.reserve("vvvv <ab|cd>", sq(sq(nv)), Lifetime::Resident);
    // `ein` builds (ac|bd) in its natural `acbd` order, then copies it into
    // `abcd` while the first array is still alive: a second v⁴ during setup.
    plan.reserve(
        "vvvv layout copy during setup",
        sq(sq(nv)),
        Lifetime::Transient,
    );
    plan.reserve(
        "ovvv, ovvo, oovv, ovoo, oooo",
        no.saturating_mul(nv.saturating_pow(3))
            .saturating_add(oovv.saturating_mul(2))
            .saturating_add(no.saturating_pow(3).saturating_mul(nv))
            .saturating_add(sq(sq(no))),
        Lifetime::Resident,
    );
    plan.reserve(
        "amplitudes t2(1), t2(2), t1(2) and M11",
        oovv.saturating_mul(2)
            .saturating_add(nov)
            .saturating_add(sq(nov)),
        Lifetime::Resident,
    );
    plan.reserve(
        "Davidson vectors and products (2 x max_space x dim)",
        dim.saturating_mul(max_space).saturating_mul(2),
        Lifetime::Resident,
    );
    plan.reserve(
        "one product: o2v2 and ov3 intermediates + trial vectors",
        oovv.saturating_mul(6)
            .saturating_add(no.saturating_mul(nv.saturating_pow(3)))
            .saturating_add(dim.saturating_mul(work_vectors)),
        Lifetime::Transient,
    );
    plan
}

/// What the memory plan of an [`Adc3Operator`] is charged against.
#[derive(Debug, Clone, Copy)]
pub struct Adc3Storage {
    /// Davidson subspace columns the plan charges (vectors and products each),
    /// at most the matrix dimension; see
    /// [`ferric_solve::nonsymmetric_space_for`].
    pub max_space: usize,
    /// Vectors the solver holds in memory beside the subspace
    /// ([`nonsymmetric_work_vectors`]); 0 without a solve.
    pub work_vectors: usize,
    /// Memory budget override in bytes; `None` takes the process default.
    pub memory_budget_bytes: Option<usize>,
}

// ------------------------------------------------------------ n-ary einsum

/// `einsum` over any number of operands: indices found in one operand only
/// and not in the output are summed first, then the pair whose result is
/// smallest is contracted, until one operand is left, which is permuted to
/// the output order. Each pairwise step is [`ein`]; indices are single
/// characters as in NumPy.
pub(crate) fn ein_n(spec: &str, ops: &[&ArrayD<f64>]) -> Result<ArrayD<f64>, FerricError> {
    let err = |m: String| FerricError::General(format!("ADC(3) einsum '{spec}': {m}"));
    let (ins, out) = spec.split_once("->").ok_or_else(|| err("no '->'".into()))?;
    let terms: Vec<&str> = ins.split(',').collect();
    if terms.len() != ops.len() {
        return Err(err(format!(
            "{} terms for {} operands",
            terms.len(),
            ops.len()
        )));
    }
    let mut extent: HashMap<char, usize> = HashMap::new();
    for (t, a) in terms.iter().zip(ops) {
        if t.chars().count() != a.ndim() {
            return Err(err(format!("term '{t}' for a rank-{} operand", a.ndim())));
        }
        for (c, &n) in t.chars().zip(a.shape()) {
            if *extent.entry(c).or_insert(n) != n {
                return Err(err(format!(
                    "index '{c}' has extents {} and {n}",
                    extent[&c]
                )));
            }
        }
    }
    let mut cur: Vec<(String, Cow<'_, ArrayD<f64>>)> = terms
        .iter()
        .zip(ops)
        .map(|(t, a)| ((*t).to_string(), Cow::Borrowed(*a)))
        .collect();
    // Sum the indices no other operand and not the output carries.
    for k in 0..cur.len() {
        let lone: Vec<char> = cur[k]
            .0
            .chars()
            .filter(|&c| {
                !out.contains(c)
                    && cur
                        .iter()
                        .enumerate()
                        .all(|(j, (t, _))| j == k || !t.contains(c))
            })
            .collect();
        if lone.is_empty() {
            continue;
        }
        let keep: String = cur[k].0.chars().filter(|c| !lone.contains(c)).collect();
        let mut a = cur[k].1.clone().into_owned();
        // Sum from the last axis so earlier positions stay valid.
        let mut axes: Vec<usize> = cur[k]
            .0
            .chars()
            .enumerate()
            .filter(|(_, c)| lone.contains(c))
            .map(|(i, _)| i)
            .collect();
        axes.sort_unstable_by(|x, y| y.cmp(x));
        for ax in axes {
            a = a.sum_axis(ndarray::Axis(ax));
        }
        cur[k] = (keep, Cow::Owned(a));
    }
    while cur.len() > 1 {
        let mut best: Option<(usize, usize, String, usize)> = None;
        for i in 0..cur.len() {
            for j in (i + 1)..cur.len() {
                let needed = |c: char| {
                    out.contains(c)
                        || cur
                            .iter()
                            .enumerate()
                            .any(|(k, (t, _))| k != i && k != j && t.contains(c))
                };
                let mut res = String::new();
                for c in cur[i].0.chars().chain(cur[j].0.chars()) {
                    if needed(c) && !res.contains(c) {
                        res.push(c);
                    }
                }
                let size = res.chars().map(|c| extent[&c]).product::<usize>();
                if best.as_ref().is_none_or(|b| size < b.3) {
                    best = Some((i, j, res, size));
                }
            }
        }
        let (i, j, res, _) = best.expect("at least two operands");
        let (tj, aj) = cur.remove(j);
        let (ti, ai) = cur.remove(i);
        let prod = ein(&format!("{ti},{tj}->{res}"), &ai, &aj)?;
        cur.push((res, Cow::Owned(prod)));
    }
    let (t, a) = cur.pop().expect("one operand");
    if t == out {
        return Ok(a.into_owned());
    }
    if t.len() != out.len() || !out.chars().all(|c| t.contains(c)) {
        return Err(err(format!(
            "result indices '{t}' are not the output '{out}'"
        )));
    }
    let axes: Vec<usize> = out
        .chars()
        .map(|c| t.find(c).expect("output index in the result"))
        .collect();
    Ok(perm(&a, &axes))
}

// ------------------------------------------------------- integrals, amplitudes

/// The dense integral blocks, amplitudes and orbital energies the generated
/// terms read, in PySCF's `radc` layout: chemist `oooo[i,j,k,l] = (ij|kl)`,
/// `ovoo = (ia|jk)`, `oovv = (ij|ab)`, `ovvo = (ia|bj)`, `ovvv = (ia|bc)`;
/// physicist `vvvv[a,b,c,d] = <ab|cd> = (ac|bd)`.
pub(crate) struct Adc3Ints {
    pub(crate) eo: ArrayD<f64>,
    pub(crate) ev: ArrayD<f64>,
    pub(crate) oooo: ArrayD<f64>,
    pub(crate) ovoo: ArrayD<f64>,
    pub(crate) oovv: ArrayD<f64>,
    pub(crate) ovvo: ArrayD<f64>,
    pub(crate) ovvv: ArrayD<f64>,
    pub(crate) vvvv: ArrayD<f64>,
    /// First-order doubles `t_ijab = (ia|jb) / (ε_i + ε_j − ε_a − ε_b)`.
    pub(crate) t2_1: ArrayD<f64>,
    /// Second-order doubles (PySCF `t2_2`).
    pub(crate) t2_2: ArrayD<f64>,
    /// Second-order singles (PySCF `t1_2`).
    pub(crate) t1_2: ArrayD<f64>,
}

/// An operand of a generated `M11` term: one field of [`Adc3Ints`].
#[derive(Debug, Clone, Copy)]
pub(crate) enum Op {
    T2_1,
    T2_2,
    T1_2,
    Oooo,
    Ovoo,
    Oovv,
    Ovvo,
    Ovvv,
    Vvvv,
    Eo,
    Ev,
}

impl Adc3Ints {
    fn op(&self, o: Op) -> &ArrayD<f64> {
        match o {
            Op::T2_1 => &self.t2_1,
            Op::T2_2 => &self.t2_2,
            Op::T1_2 => &self.t1_2,
            Op::Oooo => &self.oooo,
            Op::Ovoo => &self.ovoo,
            Op::Oovv => &self.oovv,
            Op::Ovvo => &self.ovvo,
            Op::Ovvv => &self.ovvv,
            Op::Vvvv => &self.vvvv,
            Op::Eo => &self.eo,
            Op::Ev => &self.ev,
        }
    }
}

/// Where a generated `M11` term lands (see [`M11Builder`]).
#[derive(Debug, Clone, Copy)]
pub(crate) enum Target {
    /// The whole `M[I,D,L,A]`.
    Full,
    /// `M[I,a,L,a]` for every virtual `a` (PySCF `M_ab[:, vir, :, vir]`).
    VirDiag,
    /// `M[i,D,i,A]` for every occupied `i` (PySCF `M_ab[occ, :, occ, :]`).
    OccDiag,
}

/// One generated `M11` term: `M (target) += coef · einsum(spec, ops)`.
#[derive(Debug)]
pub(crate) struct Term {
    pub(crate) target: Target,
    pub(crate) coef: f64,
    pub(crate) spec: &'static str,
    pub(crate) ops: &'static [Op],
}

/// Add every term of the generated table to `m`.
fn m11_from_terms(m: &mut M11Builder, g: &Adc3Ints) -> Result<(), FerricError> {
    for t in M11_TERMS {
        let ops: Vec<&ArrayD<f64>> = t.ops.iter().map(|&o| g.op(o)).collect();
        let x = ein_n(t.spec, &ops)?;
        match t.target {
            Target::Full => m.full(t.coef, &x),
            Target::VirDiag => m.vir_diag(t.coef, &x),
            Target::OccDiag => m.occ_diag(t.coef, &x),
        }
    }
    Ok(())
}

/// `x / (Σ ε_occ − Σ ε_vir)` elementwise over a `(o.., v..)` tensor.
fn divide_by_denominator(x: &mut ArrayD<f64>, eo: &[f64], ev: &[f64], n_occ_axes: usize) {
    for (idx, val) in x.indexed_iter_mut() {
        let mut d = 0.0;
        for (k, &p) in idx.slice().iter().enumerate() {
            if k < n_occ_axes {
                d += eo[p];
            } else {
                d -= ev[p];
            }
        }
        *val /= d;
    }
}

/// PySCF `radc_amplitudes.compute_amplitudes` for method "adc(3)" (in-core
/// branches): `t1_2` and `t2_2` from `t2_1`.
fn second_order_amplitudes(
    g: &Adc3Ints,
    eo: &[f64],
    ev: &[f64],
) -> Result<(ArrayD<f64>, ArrayD<f64>), FerricError> {
    let t = &g.t2_1;
    let mut t1 = ein("kdac,ikcd->ia", &g.ovvv, t)? * 1.5;
    t1.scaled_add(-0.5, &ein("kdac,kicd->ia", &g.ovvv, t)?);
    t1.scaled_add(-0.5, &ein("kcad,ikcd->ia", &g.ovvv, t)?);
    t1.scaled_add(0.5, &ein("kcad,kicd->ia", &g.ovvv, t)?);
    t1.scaled_add(-1.5, &ein("lcki,klac->ia", &g.ovoo, t)?);
    t1.scaled_add(0.5, &ein("lcki,lkac->ia", &g.ovoo, t)?);
    t1.scaled_add(-0.5, &ein("kcli,lkac->ia", &g.ovoo, t)?);
    t1.scaled_add(0.5, &ein("kcli,klac->ia", &g.ovoo, t)?);
    divide_by_denominator(&mut t1, eo, ev, 1);

    // np.dot(t2_1 (oo, vv), vvvv.T): Σ_cd t_ijcd <ab|cd>.
    let mut t2 = ein("ijcd,abcd->ijab", t, &g.vvvv)?;
    t2.scaled_add(1.0, &ein("kilj,klab->ijab", &g.oooo, t)?);
    t2.scaled_add(2.0, &ein("kcbj,kica->ijab", &g.ovvo, t)?);
    t2.scaled_add(-1.0, &ein("kcbj,ikca->ijab", &g.ovvo, t)?);
    t2.scaled_add(-1.0, &ein("kjbc,ikac->ijab", &g.oovv, t)?);
    t2.scaled_add(-1.0, &ein("kibc,kjac->ijab", &g.oovv, t)?);
    t2.scaled_add(-1.0, &ein("kjac,ikcb->ijab", &g.oovv, t)?);
    t2.scaled_add(2.0, &ein("kcai,kjcb->ijab", &g.ovvo, t)?);
    t2.scaled_add(-1.0, &ein("kcai,jkcb->ijab", &g.ovvo, t)?);
    t2.scaled_add(-1.0, &ein("kiac,kjcb->ijab", &g.oovv, t)?);
    divide_by_denominator(&mut t2, eo, ev, 2);
    Ok((t1, t2))
}

/// `M11[I,D,L,A]` as the generated terms add to it: the whole block, its
/// `δ_DA` part (`M_ab[:, vir, :, vir]` in PySCF) and its `δ_IL` part
/// (`M_ab[occ, :, occ, :]`).
pub(crate) struct M11Builder {
    m: ArrayD<f64>,
}

impl M11Builder {
    /// The zeroth-order block `δ_IL δ_DA (ε_D − ε_I)`.
    fn new(eo: &[f64], ev: &[f64]) -> Self {
        let (no, nv) = (eo.len(), ev.len());
        let mut m = ArrayD::<f64>::zeros(IxDyn(&[no, nv, no, nv]));
        for i in 0..no {
            for a in 0..nv {
                m[[i, a, i, a]] = ev[a] - eo[i];
            }
        }
        Self { m }
    }
    pub(crate) fn full(&mut self, c: f64, x: &ArrayD<f64>) {
        self.m.scaled_add(c, x);
    }
    /// `M[I,a,L,a] += c x[I,L]` for every virtual `a`.
    pub(crate) fn vir_diag(&mut self, c: f64, x: &ArrayD<f64>) {
        let nv = self.m.shape()[1];
        for a in 0..nv {
            let mut blk = self.m.slice_mut(s![.., a, .., a]);
            blk.scaled_add(c, x);
        }
    }
    /// `M[i,D,i,A] += c x[D,A]` for every occupied `i`.
    pub(crate) fn occ_diag(&mut self, c: f64, x: &ArrayD<f64>) {
        let no = self.m.shape()[0];
        for i in 0..no {
            let mut blk = self.m.slice_mut(s![i, .., i, ..]);
            blk.scaled_add(c, x);
        }
    }
}

// --------------------------------------------------------------- operator

/// The ADC(3) singlet operator: integrals, amplitudes, the dense `M11` and
/// the product of the whole matrix with a singles+doubles vector.
pub struct Adc3Operator {
    no: usize,
    nv: usize,
    g: Adc3Ints,
    m11: Array2<f64>,
    e_mp2: f64,
    /// The plan's shape (its `max_space` capped at the dimension) and the
    /// budget it was checked against, for [`Self::ensure_space`].
    shape: Adc3Shape,
    budget: usize,
    /// Bytes of the plan `_charge` covers.
    planned_bytes: usize,
    _charge: ferric_core::memory::pool::Reservation,
    /// The pool charge for Davidson columns past the planned space, taken by
    /// [`Self::ensure_space`].
    _grown: Option<ferric_core::memory::pool::Reservation>,
}

impl Adc3Operator {
    /// Build the operator over the active space `frozen_core..nocc` ×
    /// virtuals.
    ///
    /// # Errors
    ///
    /// A non-restricted or unconverged reference, an odd electron count, a memory plan that
    /// does not fit, or an integral failure.
    pub fn new(
        mol: &Molecule,
        obs: &PreparedBasis,
        dfbs: &PreparedBasis,
        op: Operator,
        rhf: &ScfResult,
        frozen_core: usize,
        storage: Adc3Storage,
    ) -> Result<Self, FerricError> {
        if !matches!(rhf.spin, ferric_scf::Spin::Restricted) {
            return Err(FerricError::General(
                "ADC(3) singlets need a closed-shell RHF reference".into(),
            ));
        }
        crate::helpers::require_converged_reference(rhf)?;
        let (nocc_total, nmo) = crate::helpers::closed_shell_counts(mol, rhf)?;
        let no = active_occ(nocc_total, frozen_core)?;
        let nv = nmo - nocc_total;
        if nv == 0 {
            return Err(FerricError::General(
                "ADC(3): the basis has no virtual orbitals".into(),
            ));
        }
        let nov = no * nv;
        let dim = packed_len(no, nv);
        let shape = Adc3Shape {
            no,
            nv,
            nbas: obs.nbasis(),
            naux: dfbs.nbasis(),
            max_space: storage.max_space.min(dim),
            // Guess vectors, their images, the Ritz vectors and the diagonal:
            // none of the three blocks exceeds the space.
            work_vectors: storage
                .work_vectors
                .min(dim.saturating_mul(3).saturating_add(1)),
        };
        let pool = ferric_core::memory::pool::global();
        let mut budget = ferric_core::memory::resolve_budget_bytes(storage.memory_budget_bytes);
        if let Some(p) = &pool {
            budget = budget.min(p.available_bytes());
        }
        let mut plan = adc3_memory_plan(shape, budget);
        plan.check()?;
        if let Some(p) = pool {
            plan = plan.with_pool(&p);
        }
        let planned_bytes = plan.peak_bytes();
        let charge = plan.commit()?;

        let eps = rhf.eps_r();
        let c = rhf.mos_r();
        let c_occ = c.slice(s![.., frozen_core..nocc_total]).to_owned();
        let c_vir = c.slice(s![.., nocc_total..nmo]).to_owned();
        let eo: Vec<f64> = (frozen_core..nocc_total).map(|p| eps[p]).collect();
        let ev: Vec<f64> = (nocc_total..nmo).map(|p| eps[p]).collect();

        let v2c = ferric_integrals::threeindex::coulomb_metric_2c(op, dfbs)?;
        let v_inv_sqrt = cholesky_inverse_sqrt(&v2c)?;
        let eri3_ao = ferric_integrals::threeindex::eri3_tensor(op, obs, dfbs)?;
        use Axis::{O, V};
        let b_ov = build_b(
            &transform_3center_ov(&eri3_ao, &c_occ, &c_vir),
            &v_inv_sqrt,
            O,
            V,
        )
        .into_inner();
        let b_oo = build_b(&transform_3center_oo(&eri3_ao, &c_occ), &v_inv_sqrt, O, O).into_inner();
        let b_vv = build_b(&transform_3center_vv(&eri3_ao, &c_vir), &v_inv_sqrt, V, V).into_inner();
        drop(eri3_ao);
        let b_vo = perm(&b_ov, &[0, 2, 1]);

        // t_ijab = (ia|jb) / D; E_MP2 = Σ (2 t − t_ba)(ia|jb).
        let ovov = ein("Pia,Pjb->ijab", &b_ov, &b_ov)?;
        let mut t2_1 = ovov.clone();
        divide_by_denominator(&mut t2_1, &eo, &ev, 2);
        let theta = crate::eom_ccsd::theta_of(&t2_1);
        let e_mp2 = theta
            .iter()
            .zip(ovov.iter())
            .map(|(x, y)| x * y)
            .sum::<f64>();
        drop((ovov, theta));

        let mut g = Adc3Ints {
            eo: Array1::from(eo.clone()).into_dyn(),
            ev: Array1::from(ev.clone()).into_dyn(),
            oooo: ein("Pij,Pkl->ijkl", &b_oo, &b_oo)?,
            ovoo: ein("Pia,Pjk->iajk", &b_ov, &b_oo)?,
            oovv: ein("Pij,Pab->ijab", &b_oo, &b_vv)?,
            ovvo: ein("Pia,Pbj->iabj", &b_ov, &b_vo)?,
            ovvv: ein("Pia,Pbc->iabc", &b_ov, &b_vv)?,
            // <ab|cd> = (ac|bd)
            vvvv: ein("Pac,Pbd->abcd", &b_vv, &b_vv)?,
            t2_1,
            t2_2: ArrayD::zeros(IxDyn(&[0])),
            t1_2: ArrayD::zeros(IxDyn(&[0])),
        };
        drop((b_ov, b_oo, b_vv, b_vo));
        let (t1_2, t2_2) = second_order_amplitudes(&g, &eo, &ev)?;
        g.t1_2 = t1_2;
        g.t2_2 = t2_2;

        let mut m = M11Builder::new(&eo, &ev);
        m11_from_terms(&mut m, &g)?;
        let m11 =
            m.m.into_shape_with_order((nov, nov))
                .map_err(|e| FerricError::General(format!("ADC(3) M11 reshape: {e}")))?
                .into_dimensionality::<Ix2>()
                .map_err(|e| FerricError::General(format!("ADC(3) M11 rank: {e}")))?;
        Ok(Self {
            no,
            nv,
            g,
            m11,
            e_mp2,
            shape,
            budget,
            planned_bytes,
            _charge: charge,
            _grown: None,
        })
    }

    /// Make room for a Davidson subspace of `space` columns and `work_vectors`
    /// vectors beside it. A no-op up to what is planned. Past it (a degenerate
    /// diagonal adds guess vectors) the whole plan is checked again against
    /// this operator's budget, and what it grew by is charged to the global
    /// pool, if one is installed, for as long as the operator lives.
    ///
    /// # Errors
    ///
    /// The grown plan exceeds the budget, or the pool cannot cover the growth.
    pub fn ensure_space(&mut self, space: usize, work_vectors: usize) -> Result<(), FerricError> {
        let grown = Adc3Shape {
            max_space: space.max(self.shape.max_space),
            work_vectors: work_vectors.max(self.shape.work_vectors),
            ..self.shape
        };
        let plan = adc3_memory_plan(grown, self.budget);
        plan.check()?;
        let added = plan.peak_bytes() - self.planned_bytes;
        if let (Some(pool), true) = (ferric_core::memory::pool::global(), added > 0) {
            // The charge of an earlier growth is part of `added`.
            self._grown = None;
            self._grown = Some(pool.reserve(
                &format!(
                    "ADC(3) Davidson growth (to {} columns and {} vectors beside them)",
                    grown.max_space, grown.work_vectors
                ),
                added,
            )?);
        }
        self.shape = grown;
        Ok(())
    }

    /// `(no, nv)`: active occupied and virtual counts.
    pub fn sizes(&self) -> (usize, usize) {
        (self.no, self.nv)
    }

    /// Length of a packed singlet vector, `nov + nov(nov+1)/2` with
    /// `nov = no·nv`: the number of singlet singles and doubles.
    pub fn dim(&self) -> usize {
        packed_len(self.no, self.nv)
    }

    /// The stored part of the third-order singles block, rows and columns
    /// ordered `(i, a)`: PySCF's `get_imds`. Five `t^(1) t^(1)` terms of the
    /// third order (with `oovv` and `ovvo`) are not in it: [`Self::apply`] adds
    /// them, through `sigma_terms`, to every product. The whole block is
    /// [`Self::apply`] on unit singles.
    pub fn m11(&self) -> &Array2<f64> {
        &self.m11
    }

    /// RI-MP2 correlation energy of the first-order amplitudes.
    pub fn mp2_correlation_energy(&self) -> f64 {
        self.e_mp2
    }

    /// The Davidson preconditioner, packed: the diagonal of [`Self::m11`], then
    /// `ε_a + ε_b − ε_i − ε_j` (PySCF `get_diag`). An approximate diagonal: it
    /// leaves out the first-order doubles terms, and the five third-order singles
    /// terms `m11` lacks. Adding those five saves no products (Be, water and H4
    /// in 6-31G, LiH in STO-3G: the same to 4 % more, averaged over eight sets
    /// of start vectors).
    pub fn diagonal(&self) -> Array1<f64> {
        let (no, nv) = (self.no, self.nv);
        let d1 = ArrayD::from_shape_fn(IxDyn(&[no, nv]), |k| {
            let p = k[0] * nv + k[1];
            self.m11[[p, p]]
        });
        let (eo, ev) = (&self.g.eo, &self.g.ev);
        let d2 = ArrayD::from_shape_fn(IxDyn(&[no, no, nv, nv]), |k| {
            ev[k[2]] + ev[k[3]] - eo[k[0]] - eo[k[1]]
        });
        pack(&d1, &d2, no, nv)
    }

    /// `(x[i,a], y[i,j,a,b])` of a packed vector, `y_ijab = y_jiba`.
    pub fn split(&self, v: ArrayView1<'_, f64>) -> Result<(ArrayD<f64>, ArrayD<f64>), FerricError> {
        if v.len() != self.dim() {
            return Err(FerricError::General(format!(
                "ADC(3): vector of length {} for a {}-dimensional space",
                v.len(),
                self.dim()
            )));
        }
        Ok(unpack(v, self.no, self.nv))
    }

    /// The whole matrix times one packed singlet vector (PySCF `matvec`). The
    /// doubles of the product have the symmetry of the vector's, so packing them
    /// drops nothing.
    pub fn apply(&self, v: ArrayView1<'_, f64>) -> Result<Array1<f64>, FerricError> {
        let (no, nv) = (self.no, self.nv);
        let nov = no * nv;
        let (r1, r2) = self.split(v)?;
        let x = v.slice(s![..nov]);
        let mut s1 = self
            .m11
            .dot(&x)
            .into_shape_with_order(IxDyn(&[no, nv]))
            .map_err(|e| FerricError::General(format!("ADC(3) reshape: {e}")))?;
        let mut s2 = r2.clone();
        let (eo, ev) = (&self.g.eo, &self.g.ev);
        for (idx, val) in s2.indexed_iter_mut() {
            *val *= ev[idx[2]] + ev[idx[3]] - eo[idx[0]] - eo[idx[1]];
        }
        sigma_terms(&self.g, &r1, &r2, &mut s1, &mut s2)?;
        Ok(pack(&s1, &s2, no, nv))
    }

    /// `‖x‖² + ⟨y, G y⟩`, `G = 1 − ½ P_ab`: the squared norm PySCF
    /// normalizes eigenvectors to, and the singles part `‖x‖²`.
    pub fn norms(&self, v: ArrayView1<'_, f64>) -> Result<(f64, f64), FerricError> {
        let (r1, r2) = self.split(v)?;
        let singles = r1.iter().map(|x| x * x).sum::<f64>();
        let swapped = perm(&r2, &[0, 1, 3, 2]);
        let doubles = r2
            .iter()
            .zip(swapped.iter())
            .map(|(y, ys)| y * y - 0.5 * y * ys)
            .sum::<f64>();
        Ok((singles + doubles, singles))
    }
}

// ----------------------------------------------------------------- driver

/// [`adc3_singlets`] on a [`PreparedAux`] whose system and RI basis are the
/// reference's.
///
/// # Errors
///
/// A reference that is not the prepared system's; see [`adc3_singlets`].
pub fn adc3_singlets_on(
    aux: &PreparedAux<'_>,
    rhf: &ScfResult,
    frozen_core: usize,
    cfg: &Adc3Config,
) -> Result<Adc3Result, FerricError> {
    let sys = aux.system();
    aux.check_reference(rhf)?;
    adc3_singlets(
        sys.mol(),
        sys.basis(),
        aux.basis(),
        sys.op(),
        rhf,
        frozen_core,
        cfg,
    )
}

/// The lowest `cfg.n_roots` strict ADC(3) singlet excitation energies.
///
/// # Errors
///
/// See [`Adc3Operator::new`]; `n_roots == 0` or above the number of singlet
/// singles and doubles ([`Adc3Operator::dim`]); an
/// unconverged Davidson root.
pub fn adc3_singlets(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    frozen_core: usize,
    cfg: &Adc3Config,
) -> Result<Adc3Result, FerricError> {
    if cfg.n_roots == 0 {
        return Err(FerricError::General(
            "ADC(3): n_roots must be at least 1".into(),
        ));
    }
    if !(cfg.conv_tol.is_finite() && cfg.conv_tol > 0.0) {
        return Err(FerricError::General(format!(
            "ADC(3): conv_tol must be finite and positive, got {}",
            cfg.conv_tol
        )));
    }
    // The space the plan charges: the solver's own rule before the diagonal
    // is known (the operator caps it at the dimension); re-checked below once
    // the diagonal can add degenerate guess vectors.
    let mut settings = DavidsonSettings {
        conv_tol: cfg.conv_tol,
        max_iter: cfg.max_iter,
        max_space: cfg.max_space,
    };
    let space = nonsymmetric_space_floor(&settings, cfg.n_roots, usize::MAX);
    let mut opr = Adc3Operator::new(
        mol,
        obs,
        dfbs,
        op,
        rhf,
        frozen_core,
        Adc3Storage {
            max_space: space,
            work_vectors: nonsymmetric_work_vectors(
                guess_floor(cfg.n_roots, usize::MAX),
                cfg.n_roots,
            ),
            memory_budget_bytes: cfg.memory_budget_bytes,
        },
    )?;
    let (no, nv) = opr.sizes();
    if cfg.n_roots > opr.dim() {
        return Err(FerricError::General(format!(
            "ADC(3): n_roots = {} exceeds the {} singlet singles and doubles",
            cfg.n_roots,
            opr.dim()
        )));
    }
    let diag = opr.diagonal();
    let space = nonsymmetric_space_for(&settings, &diag, cfg.n_roots);
    let work_vectors = nonsymmetric_work_vectors(guess_count(&diag, cfg.n_roots), cfg.n_roots);
    opr.ensure_space(space, work_vectors)?;
    settings.max_space = Some(space);
    let mut op = vector_by_vector(|x| opr.apply(x));
    // In memory: `adc3_memory_plan` charges the subspace as resident.
    let sol = match davidson_nonsymmetric(&mut op, &diag, cfg.n_roots, &settings, Tier::Memory)? {
        Outcome::Converged(pairs, _) => pairs,
        Outcome::Unconverged(u) => return Err(unconverged("ADC(3)", u)),
    };
    let mut singles = Vec::with_capacity(cfg.n_roots);
    let mut weights = Vec::with_capacity(cfg.n_roots);
    for x in &sol.vectors {
        let col = ArrayView1::from(x);
        let (norm2, s2) = opr.norms(col)?;
        let scale = 1.0 / norm2.sqrt();
        let x = col.slice(s![..no * nv]).mapv(|v| v * scale);
        let xm = x
            .into_shape_with_order((no, nv))
            .map_err(|e| FerricError::General(format!("ADC(3) reshape: {e}")))?;
        singles.push(xm);
        weights.push(s2 / norm2);
    }
    Ok(Adc3Result {
        excitation_energies: sol.eigenvalues,
        singles,
        singles_weight: weights,
        residuals: sol.residuals,
        iterations: sol.iterations,
        products: sol.products,
        mp2_correlation_energy: opr.mp2_correlation_energy(),
    })
}

/// The certificate of an `adc3` run: grade from
/// `ferric_core::certificate::METHOD_KIND_GRADES` folded with the SCF
/// reference, the RI basis and the frozen core.
pub fn adc3_certificate(
    reference: &ferric_core::certificate::Certificate,
    aux: &str,
    frozen_core: usize,
) -> ferric_core::certificate::Certificate {
    ferric_core::certificate::Certificate::for_post_scf("adc3", reference)
        .with_ri(aux)
        .with_frozen_core(frozen_core)
}

#[cfg(test)]
mod tests {
    use super::ein_n;
    use ndarray::{Array, ArrayD, IxDyn};

    fn arr(shape: &[usize], seed: f64) -> ArrayD<f64> {
        let n: usize = shape.iter().product();
        Array::from_iter((0..n).map(|k| ((k as f64 + 1.0) * seed).sin()))
            .into_shape_with_order(IxDyn(shape))
            .unwrap()
    }

    /// Three operands against two explicit matrix products, a summed lone
    /// index, a batch index, a one-operand permutation, and a 1-D operand.
    #[test]
    fn ein_n_matches_explicit_contractions() {
        let a = arr(&[3, 4], 0.7);
        let b = arr(&[4, 5], 1.3);
        let c = arr(&[5, 2], 0.4);
        let got = ein_n("ij,jk,kl->il", &[&a, &b, &c]).unwrap();
        let a2 = a.clone().into_dimensionality::<ndarray::Ix2>().unwrap();
        let b2 = b.clone().into_dimensionality::<ndarray::Ix2>().unwrap();
        let c2 = c.clone().into_dimensionality::<ndarray::Ix2>().unwrap();
        let want = a2.dot(&b2).dot(&c2).into_dyn();
        assert!((&got - &want).iter().all(|x| x.abs() < 1e-12));

        // k appears in b only and not in the output: summed first.
        let got = ein_n("ij,jk->i", &[&a, &b]).unwrap();
        let bsum = b2.sum_axis(ndarray::Axis(1));
        let want = a2.dot(&bsum).into_dyn();
        assert!((&got - &want).iter().all(|x| x.abs() < 1e-12));

        // i is a batch index (both operands and the output).
        let d = arr(&[3, 5], 0.9);
        let got = ein_n("ij,ik->ijk", &[&a, &d]).unwrap();
        for i in 0..3 {
            for j in 0..4 {
                for k in 0..5 {
                    assert!((got[[i, j, k]] - a[[i, j]] * d[[i, k]]).abs() < 1e-14);
                }
            }
        }

        // One operand: a permutation.
        let t = arr(&[2, 3, 4], 0.3);
        let got = ein_n("abc->cab", &[&t]).unwrap();
        assert_eq!(got.shape(), &[4, 2, 3]);
        assert_eq!(got[[3, 1, 2]], t[[1, 2, 3]]);

        // A 1-D operand scaling one index, then a contraction.
        let e = arr(&[4], 2.1);
        let got = ein_n("j,ij,jk->ik", &[&e, &a, &b]).unwrap();
        let ae = a2.clone() * &e.clone().into_dimensionality::<ndarray::Ix1>().unwrap();
        let want = ae.dot(&b2).into_dyn();
        assert!((&got - &want).iter().all(|x| x.abs() < 1e-12));

        // A malformed spec is an error, not a panic.
        assert!(ein_n("ij,jk->il", &[&a, &b]).is_err());
        assert!(ein_n("ij->ij", &[&a, &b]).is_err());
    }
}
