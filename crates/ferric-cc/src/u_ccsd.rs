//! Spin-blocked unrestricted CCSD (UCCSD) on a UHF reference.
//!
//! The amplitudes are the five spin blocks of the spin-orbital `t1`/`t2`:
//! `t1a[i,a]`, `t1b[I,A]`, `t2aa[i,j,a,b]`, `t2ab[i,J,a,B]`, `t2bb[I,J,A,B]`
//! (lower case alpha, upper case beta). `t2aa` and `t2bb` are antisymmetric in
//! `(i,j)` and in `(a,b)`; `t2ab[i,J,a,B]` is the spin-orbital amplitude
//! `t[i alpha, J beta, a alpha, B beta]`. These are PySCF's `uccsd`
//! conventions, and the residual equations transcribe
//! `pyscf/cc/uccsd.py::update_amps` with the canonical-HF simplification
//! (`f_ov = 0`, diagonal `f_oo`/`f_vv`), matching the restricted solvers.
//! Derivation: `book/src/16-coupled-cluster/08-uccsd.md#uccsd-equations`.
//!
//! Integrals are chemist blocks `(pq|rs) = sum_P B^P_pq B^P_rs` from per-spin
//! dressed RI 3-index blocks
//! ([`URiBlocks`](crate::u_ccsd::URiBlocks)), so the method is DF-UCCSD on
//! the auxiliary basis passed in.
//!
//! # Memory
//!
//! Three kinds of tensor may leave memory ([`u_ccsd_plan`](crate::u_ccsd::u_ccsd_plan)),
//! in this order: the DIIS history; the four `(kd|ac)` blocks with three
//! virtual indices, on scratch disk or rebuilt from the RI blocks, each read
//! once per iteration ([`ferric_tensors::contract::pair_rows`]); and the pp
//! ladder's three `(ac|bd)` blocks, rebuilt from the RI blocks in panels of
//! virtual pairs ([`ferric_tensors::contract::spin_ladder`]). The same-spin
//! ladder blocks are stored antisymmetrized over pairs `a<b`, `c<d`, a quarter
//! of `n_v^4`. The energy has the same bits wherever each of them lives.
//!
//! The independent check is the spin-orbital solver of [`crate::ccsd`] run on
//! the same UHF orbitals ([`crate::ccsd::ccsd_uhf_spin_orbital`]): its tensors
//! span `(no_a + no_b)` occupied and `(nv_a + nv_b)` virtual spin orbitals and
//! it never uses spin blocks.

use crate::ccsd_closed_shell::{
    aux_store, decide_loop_then_ao, describe_panels, diis_jacobi_step, ladder_budget_bytes,
    plan_in_panels, plan_numeric_choice,
};
use crate::{u_ladder, CcConfig, CcsdLadder};
use ferric_core::memory::plan::{Lifetime, MemoryPlan};
use ferric_core::mol::Molecule;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mp2::mo_factors::MoPair;
use ferric_mp2::mo_transform::{AoTier, DressedRi, AO_TENSOR_LABEL};
use ferric_mp2::rimp2::active_occ;
use ferric_scf::result::Spin;
use ferric_scf::{PreparedAux, ScfResult};
use ferric_tensors::contract::ladder::npair_strict;
use ferric_tensors::contract::pair_rows::{factor_rows_into, sweep, SweepOperands, SweepTerms};
use ferric_tensors::contract::spin_ladder::{
    add_hole_ladder, add_ladder_rows, add_strict_ladder, hole_ladder_rows_into, pack_strict,
    pair_matrix, stored_spin_ladder, SpinPair,
};
use ferric_tensors::store::{
    storage_policy, PanelStore, Panels, Residency, StoragePolicy, StoreWant, Tier, VecHistory,
};
use ferric_tensors::{combine4_into, einsum_dyn, permute_to_owned, PermSrc};
use ndarray::{Array2, Array3, Array4, ArrayD, IxDyn};

// ---------------------------------------------------------------------------
// einsum with a free output order
// ---------------------------------------------------------------------------

/// `numpy.einsum` for two or three operands with any output order.
///
/// Each binary step calls [`einsum_dyn`] with the engine's natural output
/// order (batch, left-free, right-free) and the result is permuted to the
/// requested order at the end. An index carried by a later operand or by the
/// output is kept through a step; an index of one operand that nothing else
/// carries is a single-operand sum, which this helper refuses (panics), as
/// the engine does.
pub(crate) fn ein(spec: &str, ops: &[&ArrayD<f64>]) -> ArrayD<f64> {
    let spec: String = spec.chars().filter(|c| !c.is_whitespace()).collect();
    let (ins, out) = spec.split_once("->").expect("einsum spec needs '->'");
    let terms: Vec<Vec<char>> = ins.split(',').map(|t| t.chars().collect()).collect();
    assert_eq!(terms.len(), ops.len(), "einsum {spec}: operand count");
    assert!(ops.len() >= 2, "einsum {spec}: needs two operands");
    let out: Vec<char> = out.chars().collect();
    let mut acc_term = terms[0].clone();
    let mut acc: Option<ArrayD<f64>> = None;
    for k in 1..ops.len() {
        let right = &terms[k];
        // indices still needed after this step
        let mut keep: Vec<char> = out.clone();
        for t in &terms[k + 1..] {
            keep.extend(t.iter().copied());
        }
        let both = |c: &char| acc_term.contains(c) && right.contains(c);
        let batch: Vec<char> = acc_term
            .iter()
            .copied()
            .filter(|c| both(c) && keep.contains(c))
            .collect();
        let lfree: Vec<char> = acc_term
            .iter()
            .copied()
            .filter(|c| !right.contains(c))
            .collect();
        let rfree: Vec<char> = right
            .iter()
            .copied()
            .filter(|c| !acc_term.contains(c))
            .collect();
        for c in lfree.iter().chain(&rfree) {
            assert!(
                keep.contains(c),
                "einsum {spec}: index {c} is summed over one operand only"
            );
        }
        let natural: Vec<char> = batch.iter().chain(&lfree).chain(&rfree).copied().collect();
        let step: String = format!(
            "{},{}->{}",
            acc_term.iter().collect::<String>(),
            right.iter().collect::<String>(),
            natural.iter().collect::<String>()
        );
        let left = acc.as_ref().unwrap_or(ops[0]);
        let next = einsum_dyn(&step, left.view(), ops[k].view(), 1.0)
            .unwrap_or_else(|e| panic!("einsum {spec} (step {step}): {e}"));
        acc = Some(next);
        acc_term = natural;
    }
    let acc = acc.expect("two operands or more");
    if acc_term == out {
        return acc;
    }
    let axes: Vec<usize> = out
        .iter()
        .map(|c| acc_term.iter().position(|x| x == c).expect("output index"))
        .collect();
    permute_to_owned(acc.view().permuted_axes(IxDyn(&axes)))
}

/// Scalar `numpy.einsum` (`"ijab,ijab->"`).
pub(crate) fn ein0(spec: &str, ops: &[&ArrayD<f64>]) -> f64 {
    let r = ein(spec, ops);
    *r.iter().next().unwrap_or(&0.0)
}

/// `x.transpose(axes)` as an owned standard-layout array.
pub(crate) fn tr(x: &ArrayD<f64>, axes: &[usize]) -> ArrayD<f64> {
    permute_to_owned(x.view().permuted_axes(IxDyn(axes)))
}

// ---------------------------------------------------------------------------
// per-spin RI blocks
// ---------------------------------------------------------------------------

/// Orbital spaces and dressed RI 3-index blocks of a UHF reference, per spin
/// (index 0 = alpha, 1 = beta).
///
/// `b_ov[s][P,i,a]`, `b_oo[s][P,i,j]` and `b_vv[s][P,a,b]` are
/// `sum_Q (V^-1/2)_PQ (Q|pq)` over the active occupied orbitals
/// (`frozen_core..nocc[s]`) and all virtual orbitals of spin `s`. `eo[s]` and
/// `ev[s]` are the matching orbital energies.
pub struct URiBlocks {
    /// Active occupied orbitals per spin.
    pub no: [usize; 2],
    /// Virtual orbitals per spin.
    pub nv: [usize; 2],
    /// Active occupied orbital energies per spin.
    pub eo: [Vec<f64>; 2],
    /// Virtual orbital energies per spin.
    pub ev: [Vec<f64>; 2],
    /// `B^P_ia` per spin.
    pub b_ov: [Array3<f64>; 2],
    /// `B^P_ij` per spin.
    pub b_oo: [Array3<f64>; 2],
    /// `B^P_ab` per spin.
    pub b_vv: [Array3<f64>; 2],
}

/// Occupied counts `(nocc_a, nocc_b)` and retained MO counts `(nmo_a, nmo_b)`
/// of a UHF reference for `mol`.
///
/// `nocc` comes from the electron count and multiplicity, as the UHF solver
/// filled it. `nmo` drops the trailing all-zero columns the SCF pads in when
/// it removes near-linear-dependent overlap modes.
///
/// # Errors
///
/// A reference that is not a UHF stationary point: `Spin::Restricted` or
/// `Spin::RestrictedOpen`, a semicanonicalized ROHF/ROKS result, a Kohn-Sham
/// result. Also an unconverged SCF, an impossible electron count, or more
/// occupied orbitals than retained MOs.
pub fn uhf_counts(
    mol: &Molecule,
    scf: &ScfResult,
) -> Result<([usize; 2], [usize; 2]), FerricError> {
    if scf.spin == Spin::Restricted {
        return Err(FerricError::General(
            "UCCSD needs a UHF reference; for a restricted reference use \
             ferric_cc::ccsd_closed_shell"
                .into(),
        ));
    }
    // No equation here has an occupied-virtual Fock term.
    ferric_scf::semicanonical::require_hf_stationary(scf, "UCCSD (run solve_uhf)")?;
    spin_counts(mol, scf)
}

/// [`uhf_counts`] for any converged result with per-spin orbitals: nothing is
/// asked of its occupied-virtual Fock blocks.
pub(crate) fn spin_counts(
    mol: &Molecule,
    scf: &ScfResult,
) -> Result<([usize; 2], [usize; 2]), FerricError> {
    if !scf.converged {
        return Err(FerricError::ScfConvergence {
            iterations: scf.iterations,
            last_energy: scf.energy,
        });
    }
    ferric_scf::occupations::require_occupied_first(mol, scf, "coupled cluster")?;
    let nelec = i64::from(mol.nelec());
    let two_s = mol.multiplicity as i64 - 1;
    if nelec < two_s || (nelec + two_s) % 2 != 0 {
        return Err(FerricError::General(format!(
            "{nelec} electrons cannot have multiplicity {}",
            mol.multiplicity
        )));
    }
    let nocc = [
        ((nelec + two_s) / 2) as usize,
        ((nelec - two_s) / 2) as usize,
    ];
    let mos = [scf.mos_a(), scf.mos_b()];
    let mut nmo = [0usize; 2];
    for s in 0..2 {
        let c = mos[s];
        nmo[s] = ferric_core::orbitals::retained_mo_count(c)?;
        if nocc[s] > nmo[s] {
            return Err(FerricError::General(format!(
                "{} occupied orbitals of spin {s} but only {} retained MOs",
                nocc[s], nmo[s]
            )));
        }
    }
    Ok((nocc, nmo))
}

/// One kind of dressed RI block.
#[derive(Clone, Copy)]
pub(crate) enum RiBlock {
    Ov,
    Oo,
    Vv,
}

/// The active occupied and the virtual orbitals of each spin.
pub(crate) struct SpinSpace {
    pub(crate) no: [usize; 2],
    pub(crate) nv: [usize; 2],
    pub(crate) eo: [Vec<f64>; 2],
    pub(crate) ev: [Vec<f64>; 2],
    occ: [Array2<f64>; 2],
    vir: [Array2<f64>; 2],
}

impl SpinSpace {
    /// From the counts of [`spin_counts`], freezing `frozen` orbitals per spin.
    pub(crate) fn new(
        scf: &ScfResult,
        frozen: usize,
        nocc: [usize; 2],
        nmo: [usize; 2],
    ) -> Result<Self, FerricError> {
        let mos = [scf.mos_a(), scf.mos_b()];
        let eps = [scf.eps_a(), scf.eps_b()];
        let cols =
            |s: usize, p0: usize, p1: usize| mos[s].slice(ndarray::s![.., p0..p1]).to_owned();
        Ok(Self {
            no: [active_occ(nocc[0], frozen)?, active_occ(nocc[1], frozen)?],
            nv: [nmo[0] - nocc[0], nmo[1] - nocc[1]],
            eo: std::array::from_fn(|s| eps[s][frozen..nocc[s]].to_vec()),
            ev: std::array::from_fn(|s| eps[s][nocc[s]..nmo[s]].to_vec()),
            occ: std::array::from_fn(|s| cols(s, frozen, nocc[s])),
            vir: std::array::from_fn(|s| cols(s, nocc[s], nmo[s])),
        })
    }

    /// The blocks `kinds` of both spins, in one pass over the AO tensor.
    pub(crate) fn ri_blocks(
        &self,
        ri: DressedRi<'_>,
        kinds: &[RiBlock],
    ) -> Result<Vec<[Array3<f64>; 2]>, FerricError> {
        let pairs: Vec<MoPair<'_>> = kinds
            .iter()
            .flat_map(|k| {
                [0, 1].map(|s| match k {
                    RiBlock::Ov => MoPair::new(&self.occ[s], &self.vir[s]),
                    RiBlock::Oo => MoPair::new(&self.occ[s], &self.occ[s]),
                    RiBlock::Vv => MoPair::new(&self.vir[s], &self.vir[s]),
                })
            })
            .collect();
        let mut blocks = ri.blocks(&pairs)?.into_iter();
        drop(ri);
        let mut next = || blocks.next().expect("one block per pair");
        Ok(kinds.iter().map(|_| [next(), next()]).collect())
    }
}

impl URiBlocks {
    /// Build the per-spin blocks for `scf` (UHF) with `frozen_core` frozen
    /// orbitals in each spin.
    ///
    /// # Errors
    ///
    /// See [`uhf_counts`]; also a frozen core larger than either occupied
    /// count, and integral failures.
    pub fn build(
        mol: &Molecule,
        obs: &PreparedBasis,
        dfbs: &PreparedBasis,
        op: Operator,
        scf: &ScfResult,
        frozen_core: usize,
    ) -> Result<Self, FerricError> {
        Self::build_with(mol, obs, dfbs, op, scf, frozen_core, AoTier::Dense)
    }

    /// [`build`](Self::build) with the AO tensor at the tier the method's
    /// plan chose ([`ferric_mp2::mo_transform::plan_ao_tensor`]).
    pub fn build_with(
        mol: &Molecule,
        obs: &PreparedBasis,
        dfbs: &PreparedBasis,
        op: Operator,
        scf: &ScfResult,
        frozen_core: usize,
        ao: AoTier,
    ) -> Result<Self, FerricError> {
        let (nocc, nmo) = uhf_counts(mol, scf)?;
        let space = SpinSpace::new(scf, frozen_core, nocc, nmo)?;
        let ri = DressedRi::with_tier(op, obs, dfbs, ao)?;
        let mut blocks = space
            .ri_blocks(ri, &[RiBlock::Ov, RiBlock::Oo, RiBlock::Vv])?
            .into_iter();
        let mut next = || blocks.next().expect("three blocks requested");
        let (b_ov, b_oo, b_vv) = (next(), next(), next());
        Ok(Self {
            no: space.no,
            nv: space.nv,
            eo: space.eo,
            ev: space.ev,
            b_ov,
            b_oo,
            b_vv,
        })
    }

    /// `B^P_ai` (virtual-occupied) of spin `s`.
    pub fn b_vo(&self, s: usize) -> Array3<f64> {
        self.b_ov[s]
            .view()
            .permuted_axes([0, 2, 1])
            .as_standard_layout()
            .into_owned()
    }
}

/// Chemist block `(pq|rs) = sum_P x[P,p,q] y[P,r,s]`, indexed `[p,q,r,s]`.
pub(crate) fn chem(x: &Array3<f64>, y: &Array3<f64>) -> ArrayD<f64> {
    let (naux, p, q) = x.dim();
    let (_, r, s) = y.dim();
    let xm = x
        .view()
        .into_shape_with_order((naux, p * q))
        .expect("standard layout");
    let ym = y
        .view()
        .into_shape_with_order((naux, r * s))
        .expect("standard layout");
    let m = xm.t().dot(&ym);
    m.into_shape_with_order(IxDyn(&[p, q, r, s]))
        .expect("chemist reshape")
}

/// Both spins' blocks as in-memory stores, moved out of `b`.
pub(crate) fn take_stores(b: &mut [Array3<f64>; 2]) -> Result<[PanelStore; 2], FerricError> {
    let mut take =
        |s: usize| aux_store(std::mem::replace(&mut b[s], Array3::zeros((0, 0, 0))).into_dyn());
    Ok([take(0)?, take(1)?])
}

// ---------------------------------------------------------------------------
// integrals in PySCF's `uccsd._ChemistsERIs` layout
// ---------------------------------------------------------------------------

/// The chemist integral blocks with at most two virtual indices (lower case =
/// alpha, upper case = beta; e.g. `oo_vv[i,j,A,B] = (ij|AB)`). `(ia|bj)` is
/// read from `(ia|jb)`; the blocks with three and four virtual indices are
/// [`UStores`].
struct UEris {
    ovov: ArrayD<f64>,
    ov_ov: ArrayD<f64>,
    ovov_b: ArrayD<f64>,
    ovoo: ArrayD<f64>,
    ovoo_b: ArrayD<f64>,
    ov_oo: ArrayD<f64>,
    ov_oo_ba: ArrayD<f64>,
    oooo: ArrayD<f64>,
    oooo_b: ArrayD<f64>,
    oo_oo: ArrayD<f64>,
    oovv: ArrayD<f64>,
    oovv_b: ArrayD<f64>,
    oo_vv: ArrayD<f64>,
    oo_vv_ba: ArrayD<f64>,
}

impl UEris {
    fn build(r: &URiBlocks) -> Self {
        let (a, b) = (0, 1);
        let ov = &r.b_ov;
        let oo = &r.b_oo;
        let vv = &r.b_vv;
        Self {
            ovov: chem(&ov[a], &ov[a]),
            ov_ov: chem(&ov[a], &ov[b]),
            ovov_b: chem(&ov[b], &ov[b]),
            ovoo: chem(&ov[a], &oo[a]),
            ovoo_b: chem(&ov[b], &oo[b]),
            ov_oo: chem(&ov[a], &oo[b]),
            ov_oo_ba: chem(&ov[b], &oo[a]),
            oooo: chem(&oo[a], &oo[a]),
            oooo_b: chem(&oo[b], &oo[b]),
            oo_oo: chem(&oo[a], &oo[b]),
            oovv: chem(&oo[a], &vv[a]),
            oovv_b: chem(&oo[b], &vv[b]),
            oo_vv: chem(&oo[a], &vv[b]),
            oo_vv_ba: chem(&oo[b], &vv[a]),
        }
    }
}

/// The spin of `(a, c)` and of `(k, d)` of each `S[a][k][d][c] = (kd|ac)`, in
/// the order of [`UCcsdPlan::ovvv`].
const OVVV_CASES: [(usize, usize); 4] = [(0, 0), (1, 1), (1, 0), (0, 1)];
const OVVV_LABELS: [&str; 4] = [
    "(kd|ac) aa [a][k][d][c]",
    "(kd|ac) bb [a][k][d][c]",
    "(kd|AC) [A][k][d][C]",
    "(KD|ac) [a][K][D][c]",
];

/// The blocks with three and four virtual indices, each where the plan put it.
struct UStores<'b> {
    ovvv: [Panels<'b>; 4],
    vvvv: [Panels<'b>; 3],
}

impl<'b> UStores<'b> {
    fn build(
        b_ov: &'b [PanelStore; 2],
        b_vv: &'b [PanelStore; 2],
        no: [usize; 2],
        nv: [usize; 2],
        plan: &UCcsdPlan,
    ) -> Result<Self, FerricError> {
        let ovvv = |x: usize| {
            let (s, t) = OVVV_CASES[x];
            let cols = no[t] * nv[t] * nv[s];
            Panels::build(
                nv[s],
                cols,
                OVVV_LABELS[x],
                &plan.ovvv[x],
                move |a0, out| factor_rows_into(&b_ov[t], &b_vv[s], nv[s], a0, out),
            )
        };
        Ok(Self {
            ovvv: [ovvv(0)?, ovvv(1)?, ovvv(2)?, ovvv(3)?],
            vvvv: u_ladder::build(b_vv, nv, &plan.vvvv)?,
        })
    }
}

// ---------------------------------------------------------------------------
// amplitudes
// ---------------------------------------------------------------------------

/// The five UCCSD amplitude blocks (see the module docs for the layout).
#[derive(Debug, Clone)]
pub struct UAmplitudes {
    /// `t1[i alpha, a alpha]`.
    pub t1a: Array2<f64>,
    /// `t1[I beta, A beta]`.
    pub t1b: Array2<f64>,
    /// `t2[i alpha, j alpha, a alpha, b alpha]`, antisymmetric.
    pub t2aa: Array4<f64>,
    /// `t2[i alpha, J beta, a alpha, B beta]`.
    pub t2ab: Array4<f64>,
    /// `t2[I beta, J beta, A beta, B beta]`, antisymmetric.
    pub t2bb: Array4<f64>,
}

/// Converged UCCSD result.
#[derive(Debug, Clone)]
#[must_use]
pub struct UCcsdResult {
    /// Total correlation energy `e_aa + e_ab + e_bb` (Hartree).
    pub correlation_energy: f64,
    /// Same-spin alpha-alpha part: `1/4 <ij||ab> t2aa + 1/2 <ij||ab> t1a t1a`.
    pub e_aa: f64,
    /// Opposite-spin part: `(ia|JB) (t2ab + t1a t1b)`.
    pub e_ab: f64,
    /// Same-spin beta-beta part.
    pub e_bb: f64,
    /// Converged amplitudes.
    pub amplitudes: UAmplitudes,
    /// Amplitude iterations taken.
    pub iterations: usize,
}

/// `tau = t2 + fac/2 * P(ij)P(ab) t1 t1` for a same-spin block
/// (PySCF `make_tau_aa` with `r1 = t1`).
fn make_tau_aa(t2: &ArrayD<f64>, t1: &ArrayD<f64>, fac: f64) -> ArrayD<f64> {
    let x = ein("ia,jb->ijab", &[t1, t1]);
    let mut y = &x - &tr(&x, &[1, 0, 2, 3]);
    y = &y - &tr(&y, &[0, 1, 3, 2]);
    t2 + &(fac * 0.5 * y)
}

/// `tau_ab = t2ab + fac * t1a t1b` (PySCF `make_tau_ab` with `r1 = t1`).
fn make_tau_ab(t2ab: &ArrayD<f64>, t1a: &ArrayD<f64>, t1b: &ArrayD<f64>, fac: f64) -> ArrayD<f64> {
    t2ab + &(fac * ein("ia,jb->ijab", &[t1a, t1b]))
}

/// Antisymmetrize over the occupied pair and the virtual pair:
/// `x - x(ijba) - x(jiab) + x(jiba)`.
fn asym_oovv(x: &ArrayD<f64>) -> ArrayD<f64> {
    let y = x - &tr(x, &[0, 1, 3, 2]);
    &y - &tr(&y, &[1, 0, 2, 3])
}

/// The same-spin hh operand over strict pairs,
/// `V[(i<j),(m<n)] = (W_mnij - W_mnji - W_nmij + W_nmji) / 2`: with it
/// `Sum_{m<n} V tau_mnab` is what the antisymmetrizer makes of
/// `Sum_mn W_mnij tau_mnab / 4`.
///
/// `W_mnij = (mi|nj) + t_je (ne|mi) - t_ie (ne|mj) + tau_ijef (me|nf) / 2` from
/// one spin's `(oo|oo)`, `(ov|oo)` and `(ov|ov)`. Formed where the ladder reads
/// it, so only one spin's operand is held, and only beside the ladder.
fn strict_hole_operand(
    [oooo, ovoo, ovov]: [&ArrayD<f64>; 3],
    t1: &ArrayD<f64>,
    tau: &ArrayD<f64>,
) -> Array2<f64> {
    let mut w = ein("je,nemi->mnij", &[t1, ovoo]);
    w = &w - &tr(&w, &[0, 1, 3, 2]);
    w += &tr(oooo, &[0, 2, 1, 3]);
    w += &(0.5 * ein("ijef,menf->mnij", &[tau, ovov]));
    let no = w.shape()[0];
    let pairs: Vec<(usize, usize)> = (0..no)
        .flat_map(|i| (i + 1..no).map(move |j| (i, j)))
        .collect();
    Array2::from_shape_fn((pairs.len(), pairs.len()), |(p, q)| {
        let ((i, j), (m, n)) = (pairs[p], pairs[q]);
        0.5 * ((w[[m, n, i, j]] - w[[m, n, j, i]]) - (w[[n, m, i, j]] - w[[n, m, j, i]]))
    })
}

/// `out += sign * x.permute(axes)`.
fn add_perm(out: &mut ArrayD<f64>, sign: f64, x: &ArrayD<f64>, axes: [usize; 4]) {
    combine4_into(out, &[PermSrc::new(x, axes)], |o, v| o + sign * v[0]);
}

/// `out[a,c] += sign * Sum_k x[a,k,c,k]`.
fn add_trace(out: &mut ArrayD<f64>, sign: f64, x: &ArrayD<f64>) {
    for ((a, c), o) in out
        .view_mut()
        .into_dimensionality::<ndarray::Ix2>()
        .expect("2-D")
        .indexed_iter_mut()
    {
        *o += sign * (0..x.shape()[1]).map(|k| x[[a, k, c, k]]).sum::<f64>();
    }
}

/// Every contraction of one spin's `S[a,m,f,e] = (mf|ae)`, added to that
/// spin's `(F_vv, W_ovvo, u1, u2)`. With `X = (me|bf) - (mf|be)`:
/// `F_ae += X_mfae t_mf`, `W_mbej += X_mebf t_jf`, `u1_ia += t2_mief X_meaf / 2`,
/// `u2_imab += t_ie X_mbea` and `u2_ijab -= tau_ijef X_mebf t_ma / 2`. The
/// antisymmetry of `t2` and `tau` turns the halved terms into one term of `S`.
fn same_spin_sweep(
    s: &mut Panels<'_>,
    (t1, t2, tau): (&ArrayD<f64>, &ArrayD<f64>, &ArrayD<f64>),
    (fvv, w, u1, u2): (
        &mut ArrayD<f64>,
        &mut ArrayD<f64>,
        &mut ArrayD<f64>,
        &mut ArrayD<f64>,
    ),
) -> Result<(), FerricError> {
    let (no, nv) = (t1.shape()[0], t1.shape()[1]);
    let ops = SweepOperands {
        last: t1,
        third: t1,
        pairs: tau,
        triples: t2,
    };
    let SweepTerms {
        last,
        third,
        pairs,
        triples,
    } = sweep(s, (no, nv, nv), &ops)?;
    add_trace(fvv, 1.0, &third);
    add_trace(fvv, -1.0, &last);
    add_perm(w, 1.0, &last, [1, 0, 2, 3]);
    add_perm(w, -1.0, &third, [1, 0, 2, 3]);
    *u1 -= &triples.t();
    // last[a,m,b,i] at [i,m,a,b], and with a, b swapped.
    add_perm(u2, 1.0, &last, [3, 1, 0, 2]);
    add_perm(u2, -1.0, &last, [3, 1, 2, 0]);
    *u2 -= &ein("bmij,ma->ijab", &[&pairs, t1]);
    Ok(())
}

struct Amps {
    t1a: ArrayD<f64>,
    t1b: ArrayD<f64>,
    t2aa: ArrayD<f64>,
    t2ab: ArrayD<f64>,
    t2bb: ArrayD<f64>,
}

/// Denominators per block.
struct Denoms {
    d1a: ArrayD<f64>,
    d1b: ArrayD<f64>,
    d2aa: ArrayD<f64>,
    d2ab: ArrayD<f64>,
    d2bb: ArrayD<f64>,
}

impl Denoms {
    fn blocks(&self) -> [&ArrayD<f64>; 5] {
        [&self.d1a, &self.d1b, &self.d2aa, &self.d2ab, &self.d2bb]
    }

    fn new(r: &URiBlocks) -> Self {
        let dia = |s: usize| {
            let (no, nv) = (r.no[s], r.nv[s]);
            let mut d = ArrayD::zeros(IxDyn(&[no, nv]));
            for i in 0..no {
                for a in 0..nv {
                    d[[i, a]] = r.eo[s][i] - r.ev[s][a];
                }
            }
            d
        };
        let d1a = dia(0);
        let d1b = dia(1);
        let d2 = |x: &ArrayD<f64>, y: &ArrayD<f64>| {
            let (no1, nv1) = (x.shape()[0], x.shape()[1]);
            let (no2, nv2) = (y.shape()[0], y.shape()[1]);
            let mut d = ArrayD::zeros(IxDyn(&[no1, no2, nv1, nv2]));
            for i in 0..no1 {
                for j in 0..no2 {
                    for a in 0..nv1 {
                        for b in 0..nv2 {
                            d[[i, j, a, b]] = x[[i, a]] + y[[j, b]];
                        }
                    }
                }
            }
            d
        };
        Self {
            d2aa: d2(&d1a, &d1a),
            d2ab: d2(&d1a, &d1b),
            d2bb: d2(&d1b, &d1b),
            d1a,
            d1b,
        }
    }
}

/// UCCSD energy components `(e_aa, e_ab, e_bb)` (PySCF `uccsd.energy`, `f_ov = 0`).
fn energy(t: &Amps, e: &UEris) -> (f64, f64, f64) {
    let same = |t1: &ArrayD<f64>, t2: &ArrayD<f64>, ovov: &ArrayD<f64>| {
        0.25 * ein0("ijab,iajb->", &[t2, ovov]) - 0.25 * ein0("ijab,ibja->", &[t2, ovov])
            + 0.5 * ein0("ia,jb,iajb->", &[t1, t1, ovov])
            - 0.5 * ein0("ia,jb,ibja->", &[t1, t1, ovov])
    };
    let e_aa = same(&t.t1a, &t.t2aa, &e.ovov);
    let e_bb = same(&t.t1b, &t.t2bb, &e.ovov_b);
    let e_ab = ein0("iJaB,iaJB->", &[&t.t2ab, &e.ov_ov])
        + ein0("ia,JB,iaJB->", &[&t.t1a, &t.t1b, &e.ov_ov]);
    (e_aa, e_ab, e_bb)
}

/// The right-hand sides of one Jacobi update of the UCCSD amplitudes (PySCF
/// `uccsd.update_amps`), undivided: [`solve`] divides by the denominators as
/// it writes the DIIS vectors.
#[allow(clippy::too_many_lines)]
fn update_amps(t: &Amps, e: &UEris, st: &mut UStores<'_>) -> Result<Amps, FerricError> {
    let (t1a, t1b, t2aa, t2ab, t2bb) = (&t.t1a, &t.t1b, &t.t2aa, &t.t2ab, &t.t2bb);
    let (noa, nva) = (t1a.shape()[0], t1a.shape()[1]);
    let (nob, nvb) = (t1b.shape()[0], t1b.shape()[1]);
    let z = |s: &[usize]| ArrayD::<f64>::zeros(IxDyn(s));

    let tauaa = make_tau_aa(t2aa, t1a, 1.0);
    let taubb = make_tau_aa(t2bb, t1b, 1.0);
    let tauab = make_tau_ab(t2ab, t1a, t1b, 1.0);

    let mut u2aa = z(&[noa, noa, nva, nva]);
    let mut u2bb = z(&[nob, nob, nvb, nvb]);
    let mut u2ab = z(&[noa, nob, nva, nvb]);

    let mut u1a = z(&[noa, nva]);
    let mut u1b = z(&[nob, nvb]);
    let mut fooa = z(&[noa, noa]);
    let mut foob = z(&[nob, nob]);
    let mut fvva = z(&[nva, nva]);
    let mut fvvb = z(&[nvb, nvb]);
    let mut wovvo = z(&[noa, nva, nva, noa]);
    let mut w_ovvo_b = z(&[nob, nvb, nvb, nob]);
    let mut wo_vv_o = z(&[noa, nvb, nva, nob]); // woVvO
    let mut wo_vvo_x = z(&[noa, nvb, nvb, noa]); // woVVo
    let mut w_ovv_o = z(&[nob, nva, nvb, noa]); // wOvVo
    let mut w_ovvo_x = z(&[nob, nva, nva, nob]); // wOvvO

    // --- the blocks with three virtual indices, one sweep each ---
    let [s_aa, s_bb, s_ab, s_ba] = &mut st.ovvv;
    same_spin_sweep(
        s_aa,
        (t1a, t2aa, &tauaa),
        (&mut fvva, &mut wovvo, &mut u1a, &mut u2aa),
    )?;
    same_spin_sweep(
        s_bb,
        (t1b, t2bb, &taubb),
        (&mut fvvb, &mut w_ovvo_b, &mut u1b, &mut u2bb),
    )?;
    {
        // S[B,m,f,E] = (mf|BE)
        let r = sweep(
            s_ab,
            (noa, nva, nvb),
            &SweepOperands {
                last: t1b,
                third: t1a,
                pairs: &tauab,
                triples: &tr(t2ab, &[1, 0, 2, 3]),
            },
        )?;
        add_trace(&mut fvvb, 1.0, &r.third);
        add_perm(&mut wo_vv_o, 1.0, &r.last, [1, 0, 2, 3]);
        add_perm(&mut wo_vvo_x, -1.0, &r.third, [1, 0, 2, 3]);
        u1b += &r.triples.t();
        add_perm(&mut u2ab, 1.0, &r.last, [1, 3, 2, 0]);
        u2ab -= &ein("BmiJ,ma->iJaB", &[&r.pairs, t1a]);
    }
    {
        // S[a,M,F,e] = (MF|ae)
        let r = sweep(
            s_ba,
            (nob, nvb, nva),
            &SweepOperands {
                last: t1a,
                third: t1b,
                pairs: &tr(&tauab, &[0, 1, 3, 2]),
                triples: &tr(t2ab, &[0, 1, 3, 2]),
            },
        )?;
        add_trace(&mut fvva, 1.0, &r.third);
        add_perm(&mut w_ovv_o, 1.0, &r.last, [1, 0, 2, 3]);
        add_perm(&mut w_ovvo_x, -1.0, &r.third, [1, 0, 2, 3]);
        u1a += &r.triples.t();
        add_perm(&mut u2ab, 1.0, &r.last, [3, 1, 0, 2]);
        u2ab -= &ein("bMiJ,MA->iJbA", &[&r.pairs, t1b]);
    }

    // --- alpha (oo|oo), (ov|oo), (ov|ov) ---
    let fova;
    {
        let ovoo = &e.ovoo - &tr(&e.ovoo, &[2, 1, 0, 3]);
        fooa += &ein("ne,nemi->mi", &[t1a, &ovoo]);
        u1a += &(0.5 * ein("mnae,meni->ia", &[t2aa, &ovoo]));
        wovvo += &ein("nb,nemj->mbej", &[t1a, &ovoo]);

        let til = make_tau_aa(t2aa, t1a, 0.5);
        let ovov = &e.ovov - &tr(&e.ovov, &[0, 3, 2, 1]);
        fvva -= &(0.5 * ein("mnaf,menf->ae", &[&til, &ovov]));
        fooa += &(0.5 * ein("inef,menf->mi", &[&til, &ovov]));
        fova = ein("nf,menf->me", &[t1a, &ovov]);
        u2aa += &(0.5 * tr(&ovov, &[0, 2, 1, 3]));
        wovvo -= &(0.5 * ein("jnfb,menf->mbej", &[t2aa, &ovov]));
        wo_vv_o += &(0.5 * ein("nJfB,menf->mBeJ", &[t2ab, &ovov]));
        let tmp = ein("jf,menf->mnej", &[t1a, &ovov]);
        wovvo -= &ein("nb,mnej->mbej", &[t1a, &tmp]);
    }
    // --- beta ---
    let fovb;
    {
        let ovoo = &e.ovoo_b - &tr(&e.ovoo_b, &[2, 1, 0, 3]);
        foob += &ein("ne,nemi->mi", &[t1b, &ovoo]);
        u1b += &(0.5 * ein("mnae,meni->ia", &[t2bb, &ovoo]));
        w_ovvo_b += &ein("nb,nemj->mbej", &[t1b, &ovoo]);

        let til = make_tau_aa(t2bb, t1b, 0.5);
        let ovov = &e.ovov_b - &tr(&e.ovov_b, &[0, 3, 2, 1]);
        fvvb -= &(0.5 * ein("MNAF,MENF->AE", &[&til, &ovov]));
        foob += &(0.5 * ein("inef,menf->mi", &[&til, &ovov]));
        fovb = ein("nf,menf->me", &[t1b, &ovov]);
        u2bb += &(0.5 * tr(&ovov, &[0, 2, 1, 3]));
        w_ovvo_b -= &(0.5 * ein("jnfb,menf->mbej", &[t2bb, &ovov]));
        w_ovv_o += &(0.5 * ein("jNbF,MENF->MbEj", &[t2ab, &ovov]));
        let tmp = ein("jf,menf->mnej", &[t1b, &ovov]);
        w_ovvo_b -= &ein("nb,mnej->mbej", &[t1b, &tmp]);
    }
    let mut fova = fova;
    let mut fovb = fovb;

    // --- mixed (OV|oo), (ov|OO) ---
    {
        let ovoo_ba = &e.ov_oo_ba; // (IA|jk)
        let ovoo_ab = &e.ov_oo; // (ia|JK)
        fooa += &ein("NE,NEmi->mi", &[t1b, ovoo_ba]);
        u1a -= &ein("nMaE,MEni->ia", &[t2ab, ovoo_ba]);
        w_ovv_o -= &ein("nb,MEnj->MbEj", &[t1a, ovoo_ba]);
        wo_vvo_x += &ein("NB,NEmj->mBEj", &[t1b, ovoo_ba]);
        foob += &ein("ne,neMI->MI", &[t1a, ovoo_ab]);
        u1b -= &ein("mNeA,meNI->IA", &[t2ab, ovoo_ab]);
        wo_vv_o -= &ein("NB,meNJ->mBeJ", &[t1b, ovoo_ab]);
        w_ovvo_x += &ein("nb,neMJ->MbeJ", &[t1a, ovoo_ab]);
        let mut w = ein("JE,NEmi->mNiJ", &[t1b, ovoo_ba]);
        w += &ein("je,neMI->nMjI", &[t1a, ovoo_ab]);
        w += &tr(&e.oo_oo, &[0, 2, 1, 3]);
        w += &ein("iJeF,meNF->mNiJ", &[&tauab, &e.ov_ov]);
        add_hole_ladder(&w, &tauab, &mut u2ab)?;
    }
    {
        let x = &e.ov_ov;
        let til = make_tau_ab(t2ab, t1a, t1b, 0.5);
        fvva -= &ein("mNaF,meNF->ae", &[&til, x]);
        fvvb -= &ein("nMfA,nfME->AE", &[&til, x]);
        fooa += &ein("iNeF,meNF->mi", &[&til, x]);
        foob += &ein("nIfE,nfME->MI", &[&til, x]);
        fova += &ein("NF,meNF->me", &[t1b, x]);
        fovb += &ein("nf,nfME->ME", &[t1a, x]);
        u2ab += &tr(x, &[0, 2, 1, 3]);
        wovvo += &(0.5 * ein("jNbF,meNF->mbej", &[t2ab, x]));
        w_ovvo_b += &(0.5 * ein("nJfB,nfME->MBEJ", &[t2ab, x]));
        w_ovv_o -= &(0.5 * ein("jnfb,nfME->MbEj", &[t2aa, x]));
        wo_vv_o -= &(0.5 * ein("JNFB,meNF->mBeJ", &[t2bb, x]));
        wo_vvo_x += &(0.5 * ein("jNfB,mfNE->mBEj", &[t2ab, x]));
        w_ovvo_x += &(0.5 * ein("nJbF,neMF->MbeJ", &[t2ab, x]));
        let tmpabab = ein("JF,meNF->mNeJ", &[t1b, x]);
        let tmpbaba = ein("jf,nfME->MnEj", &[t1a, x]);
        wo_vv_o -= &ein("NB,mNeJ->mBeJ", &[t1b, &tmpabab]);
        w_ovv_o -= &ein("nb,MnEj->MbEj", &[t1a, &tmpbaba]);
        wo_vvo_x += &ein("NB,NmEj->mBEj", &[t1b, &tmpbaba]);
        w_ovvo_x += &ein("nb,nMeJ->MbeJ", &[t1a, &tmpabab]);
    }

    // --- T1 from the F intermediates ---
    u1a += &ein("ie,ae->ia", &[t1a, &fvva]);
    u1a -= &ein("ma,mi->ia", &[t1a, &fooa]);
    u1a -= &ein("imea,me->ia", &[t2aa, &fova]);
    u1a += &ein("iMaE,ME->ia", &[t2ab, &fovb]);
    u1b += &ein("ie,ae->ia", &[t1b, &fvvb]);
    u1b -= &ein("ma,mi->ia", &[t1b, &foob]);
    u1b -= &ein("imea,me->ia", &[t2bb, &fovb]);
    u1b += &ein("mIeA,me->IA", &[t2ab, &fova]);

    // --- (oo|vv), (ov|vo) ---
    {
        wovvo -= &tr(&e.oovv, &[0, 2, 3, 1]);
        // (me|bj) = (me|jb)
        wovvo += &tr(&e.ovov, &[0, 3, 1, 2]);
        let oovv = &e.oovv - &tr(&e.ovov, &[0, 2, 3, 1]);
        u1a -= &ein("nf,niaf->ia", &[t1a, &oovv]);
        let tmp = ein("ie,mjbe->mbij", &[t1a, &oovv]);
        u2aa += &(2.0 * ein("ma,mbij->ijab", &[t1a, &tmp]));
    }
    {
        w_ovvo_b -= &tr(&e.oovv_b, &[0, 2, 3, 1]);
        w_ovvo_b += &tr(&e.ovov_b, &[0, 3, 1, 2]);
        let oovv = &e.oovv_b - &tr(&e.ovov_b, &[0, 2, 3, 1]);
        u1b -= &ein("nf,niaf->ia", &[t1b, &oovv]);
        let tmp = ein("ie,mjbe->mbij", &[t1b, &oovv]);
        u2bb += &(2.0 * ein("ma,mbij->ijab", &[t1b, &tmp]));
    }
    {
        let oo_vv = &e.oo_vv; // (ij|AB)
        let ov_ov = &e.ov_ov; // (ia|JB)
        wo_vvo_x -= &tr(oo_vv, &[0, 2, 3, 1]);
        wo_vv_o += &tr(ov_ov, &[0, 3, 1, 2]);
        u1b += &ein("nf,nfIA->IA", &[t1a, ov_ov]);
        let mut tmp = ein("ie,meJB->mBiJ", &[t1a, ov_ov]);
        tmp += &ein("IE,mjBE->mBjI", &[t1b, oo_vv]);
        u2ab -= &ein("ma,mBiJ->iJaB", &[t1a, &tmp]);
    }
    {
        let oo_vv = &e.oo_vv_ba; // (IJ|ab)
        let ov_ov = &e.ov_ov; // (jb|IA)
        w_ovvo_x -= &tr(oo_vv, &[0, 2, 3, 1]);
        w_ovv_o += &tr(ov_ov, &[2, 1, 3, 0]);
        u1a += &ein("NF,iaNF->ia", &[t1b, ov_ov]);
        let mut tmp = ein("IE,jbME->MbIj", &[t1b, ov_ov]);
        tmp += &ein("ie,MJbe->MbJi", &[t1a, oo_vv]);
        u2ab -= &ein("MA,MbIj->jIbA", &[t1b, &tmp]);
    }

    // The ladders read tau last: the same-spin ones over pairs i<j, a<b, pp
    // and hh into one set of rows [(a<b), (i<j)].
    let [c_aa, c_bb, c_ab] = &mut st.vvvv;
    let [p_aa, p_bb, p_ab] = u_ladder::spin_pairs([noa, nob], [nva, nvb]);
    let same = |c: &mut Panels<'_>, pair: SpinPair, t1, (tau, ints): (ArrayD<f64>, _)| {
        let hh = strict_hole_operand(ints, t1, &tau);
        let t = pack_strict(&tau)?;
        drop(tau);
        let mut z = stored_spin_ladder(c, pair, t.view())?;
        hole_ladder_rows_into(hh.view(), t.view(), z.view_mut())?;
        Ok::<_, FerricError>(z)
    };
    let z_aa = same(c_aa, p_aa, t1a, (tauaa, [&e.oooo, &e.ovoo, &e.ovov]))?;
    let z_bb = same(c_bb, p_bb, t1b, (taubb, [&e.oooo_b, &e.ovoo_b, &e.ovov_b]))?;
    let z_ab = stored_spin_ladder(c_ab, p_ab, pair_matrix(&tauab)?)?;
    drop(tauab);
    let out = u2ab.as_slice_mut().expect("standard layout");
    add_ladder_rows(p_ab, (0, 0), z_ab.view(), out);
    drop(z_ab);

    // --- ring terms ---
    u2aa += &(2.0 * ein("imae,mbej->ijab", &[t2aa, &wovvo]));
    u2aa += &(2.0 * ein("iMaE,MbEj->ijab", &[t2ab, &w_ovv_o]));
    u2bb += &(2.0 * ein("imae,mbej->ijab", &[t2bb, &w_ovvo_b]));
    u2bb += &(2.0 * ein("mIeA,mBeJ->IJAB", &[t2ab, &wo_vv_o]));
    u2ab += &ein("imae,mBeJ->iJaB", &[t2aa, &wo_vv_o]);
    u2ab += &ein("iMaE,MBEJ->iJaB", &[t2ab, &w_ovvo_b]);
    u2ab += &ein("iMeA,MbeJ->iJbA", &[t2ab, &w_ovvo_x]);
    u2ab += &ein("IMAE,MbEj->jIbA", &[t2bb, &w_ovv_o]);
    u2ab += &ein("mIeA,mbej->jIbA", &[t2ab, &wovvo]);
    u2ab += &ein("mIaE,mBEj->jIaB", &[t2ab, &wo_vvo_x]);

    // --- F_vv and F_oo on T2 ---
    {
        let fa = &fvva - &(0.5 * ein("mb,me->be", &[t1a, &fova]));
        let fb = &fvvb - &(0.5 * ein("mb,me->be", &[t1b, &fovb]));
        u2aa += &ein("ijae,be->ijab", &[t2aa, &fa]);
        u2bb += &ein("ijae,be->ijab", &[t2bb, &fb]);
        u2ab += &ein("iJaE,BE->iJaB", &[t2ab, &fb]);
        u2ab += &ein("iJeA,be->iJbA", &[t2ab, &fa]);
        let fa = &fooa + &(0.5 * ein("je,me->mj", &[t1a, &fova]));
        let fb = &foob + &(0.5 * ein("je,me->mj", &[t1b, &fovb]));
        u2aa -= &ein("imab,mj->ijab", &[t2aa, &fa]);
        u2bb -= &ein("imab,mj->ijab", &[t2bb, &fb]);
        u2ab -= &ein("iMaB,MJ->iJaB", &[t2ab, &fb]);
        u2ab -= &ein("mIaB,mj->jIaB", &[t2ab, &fa]);
    }
    // --- t1 (ov|oo) ---
    {
        let ovoo = &e.ovoo - &tr(&e.ovoo, &[2, 1, 0, 3]);
        let ovoo_b = &e.ovoo_b - &tr(&e.ovoo_b, &[2, 1, 0, 3]);
        u2aa -= &ein("ma,jbim->ijab", &[t1a, &ovoo]);
        u2bb -= &ein("ma,jbim->ijab", &[t1b, &ovoo_b]);
        u2ab -= &ein("ma,JBim->iJaB", &[t1a, &e.ov_oo_ba]);
        u2ab -= &ein("MA,ibJM->iJbA", &[t1b, &e.ov_oo]);
    }

    drop((wovvo, w_ovvo_b, wo_vv_o, wo_vvo_x, w_ovv_o, w_ovvo_x));
    // The same-spin ladders are antisymmetric already: added after the
    // antisymmetrizer, which would count them four times.
    let mut u2aa = asym_oovv(&(0.5 * u2aa));
    add_strict_ladder(z_aa.view(), &mut u2aa)?;
    let mut u2bb = asym_oovv(&(0.5 * u2bb));
    add_strict_ladder(z_bb.view(), &mut u2bb)?;
    Ok(Amps {
        t1a: u1a,
        t1b: u1b,
        t2aa: u2aa,
        t2ab: u2ab,
        t2bb: u2bb,
    })
}

impl Amps {
    fn blocks(&self) -> [&ArrayD<f64>; 5] {
        [&self.t1a, &self.t1b, &self.t2aa, &self.t2ab, &self.t2bb]
    }

    fn from_blocks(v: Vec<ArrayD<f64>>) -> Self {
        let [t1a, t1b, t2aa, t2ab, t2bb]: [ArrayD<f64>; 5] =
            v.try_into().expect("five amplitude blocks");
        Self {
            t1a,
            t1b,
            t2aa,
            t2ab,
            t2bb,
        }
    }

    fn max_abs_diff(&self, other: &Amps) -> f64 {
        self.blocks()
            .iter()
            .zip(other.blocks())
            .flat_map(|(a, b)| a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()))
            .fold(0.0, f64::max)
    }
}

/// The dimensions the UCCSD memory plan is a pure function of.
#[derive(Debug, Clone, Copy)]
pub struct UCcsdShape {
    /// Active occupied orbitals per spin.
    pub no: [usize; 2],
    /// Virtual orbitals per spin.
    pub nv: [usize; 2],
    /// AO basis functions.
    pub nbas: usize,
    /// Auxiliary basis functions.
    pub naux: usize,
    /// DIIS subspace depth.
    pub diis_subspace: usize,
}

impl UCcsdShape {
    /// f64 of the per-spin RI blocks ([`URiBlocks`]).
    pub(crate) fn ri_elems(&self) -> usize {
        (0..2).fold(0usize, |n, s| {
            let (o, v) = (self.no[s], self.nv[s]);
            let pq = o.saturating_mul(o + v).saturating_add(v.saturating_mul(v));
            n.saturating_add(self.naux.saturating_mul(pq))
        })
    }
}

/// Elements of one packed UCCSD amplitude set (`t2aa`, `t2ab`, `t2bb`, `t1a`,
/// `t1b`): the length of the DIIS vector.
fn u_amp_elems([oa, ob]: [usize; 2], [va, vb]: [usize; 2]) -> usize {
    let m = |xs: &[usize]| xs.iter().fold(1usize, |acc, &x| acc.saturating_mul(x));
    m(&[oa, oa, va, va])
        .saturating_add(m(&[oa, ob, va, vb]))
        .saturating_add(m(&[ob, ob, vb, vb]))
        .saturating_add(oa * va + ob * vb)
}

/// Largest-block temporaries one contraction of [`update_amps`] holds: the two
/// gathered operands, the product and its permuted copy, beside `til` and the
/// antisymmetrized `ovov` it was formed from.
const BLOCK_TEMPORARIES: usize = 7;

/// Panel widths of the pair-row tensors, from the shape and the budget only.
#[derive(Clone, Copy)]
struct PanelWidths {
    ovvv: [usize; 4],
    vvvv: [usize; 3],
}

impl PanelWidths {
    fn within(shape: &UCcsdShape, budget_bytes: usize) -> Self {
        let UCcsdShape { no, nv, .. } = *shape;
        Self {
            // The four share what one closed-shell block may take.
            ovvv: OVVV_CASES.map(|(s, t)| {
                crate::ovvv_store::rows_within((nv[s], no[t], nv[t]), budget_bytes / 4)
            }),
            vvvv: u_ladder::panel_rows(nv, budget_bytes),
        }
    }

    /// The widths a run may take, widest first: [`within`](Self::within), then
    /// one block of every tensor, then halves of the blocks.
    fn candidates(shape: &UCcsdShape, budget_bytes: usize) -> Vec<Self> {
        let UCcsdShape { no, nv, .. } = *shape;
        let ovvv = OVVV_CASES.map(|(s, t)| crate::ovvv_store::narrow_rows(nv[s], no[t]));
        let ovvv: Vec<_> = u_ladder::halves_together(ovvv).collect();
        let vvvv: Vec<_> = u_ladder::narrow_rows(nv).collect();
        let narrow = (0..ovvv.len().max(vvvv.len())).map(|k| Self {
            ovvv: ovvv[k.min(ovvv.len() - 1)],
            vvvv: vvvv[k.min(vvvv.len() - 1)],
        });
        std::iter::once(Self::within(shape, budget_bytes))
            .chain(narrow)
            .collect()
    }

    /// The store requests that are not empty, each with its slot (`0..4` the
    /// `(kd|ac)` blocks, `4..7` the ladder blocks), in the order they leave
    /// memory.
    fn wants(&self, shape: &UCcsdShape, policy: StoragePolicy) -> Vec<(usize, StoreWant)> {
        let UCcsdShape { no, nv, .. } = *shape;
        let ovvv = (0..4).map(|x| {
            let (s, t) = OVVV_CASES[x];
            let cols = no[t].saturating_mul(nv[t]).saturating_mul(nv[s]);
            let w = StoreWant::new(OVVV_LABELS[x], nv[s], cols, self.ovvv[x]);
            (x, w.recomputable())
        });
        let vvvv = u_ladder::wants(nv, self.vvvv, policy);
        ovvv.filter(|(_, w)| w.rows > 0 && w.cols > 0)
            .chain(vvvv.into_iter().map(|(x, w)| (4 + x, w)))
            .collect()
    }
}

/// The part of the plan that stays in memory, with the AO tensor whole.
fn u_ccsd_base_plan(shape: &UCcsdShape, widths: &PanelWidths, mut plan: MemoryPlan) -> MemoryPlan {
    let UCcsdShape {
        no, nv, nbas, naux, ..
    } = *shape;
    let ([oa, ob], [va, vb]) = (no, nv);
    let m = |xs: &[usize]| xs.iter().fold(1usize, |acc, &x| acc.saturating_mul(x));
    let sum = |xs: &[usize]| xs.iter().fold(0usize, |acc, &x| acc.saturating_add(x));
    plan.reserve(AO_TENSOR_LABEL, m(&[naux, nbas, nbas]), Lifetime::Transient);
    plan.reserve(
        "per-spin RI blocks B_oo/B_ov/B_vv",
        shape.ri_elems(),
        Lifetime::Resident,
    );
    let (qa, qab, qb) = (
        m(&[oa, oa, va, va]),
        m(&[oa, ob, va, vb]),
        m(&[ob, ob, vb, vb]),
    );
    let (qx, qy) = (m(&[oa, oa, vb, vb]), m(&[ob, ob, va, va]));
    let ov3 = [
        m(&[oa, oa, oa, va]),
        m(&[ob, ob, ob, vb]),
        m(&[oa, va, ob, ob]),
        m(&[ob, vb, oa, oa]),
    ];
    plan.reserve(
        "oooo/ovoo/oovv/ovov chemist blocks",
        sum(&[
            m(&[oa, oa, oa, oa]),
            m(&[ob, ob, ob, ob]),
            m(&[oa, oa, ob, ob]),
            sum(&ov3),
            sum(&[qa, qab, qb]),
            sum(&[qa, qb, qx, qy]),
        ]),
        Lifetime::Resident,
    );
    plan.reserve(
        "amplitude sets (t, denominators, update, tau)",
        u_amp_elems(no, nv).saturating_mul(4),
        Lifetime::Resident,
    );
    plan.reserve(
        "W_ovvo intermediates (six spin blocks)",
        sum(&[qa, qb, qab, qab, qx, qy]),
        Lifetime::Resident,
    );
    let largest = [qa, qab, qb, qx, qy].into_iter().fold(0, usize::max);
    plan.reserve(
        "contraction temporaries (7 x the largest o^2 v^2 block)",
        largest
            .saturating_mul(BLOCK_TEMPORARIES)
            .saturating_add(ov3.into_iter().fold(0, usize::max).saturating_mul(4)),
        Lifetime::Transient,
    );
    plan.reserve(
        "ladder scratch (packed tau, Z, one panel's (ac|bd), one spin's hh operand)",
        u_ladder::scratch_elems(no, nv, widths.vvvv)
            .saturating_add(npair_strict(oa.max(ob)).saturating_pow(2)),
        Lifetime::Transient,
    );
    plan
}

/// The UCCSD [`MemoryPlan`] for `shape` with every tensor in memory.
/// [`u_ccsd_plan`] is the plan a run commits.
pub fn u_ccsd_memory_plan(shape: UCcsdShape, budget_bytes: Option<usize>) -> MemoryPlan {
    let mut plan = MemoryPlan::resolve(budget_bytes, plan_label(&shape));
    let widths = PanelWidths::within(&shape, plan.budget_bytes());
    plan = u_ccsd_base_plan(&shape, &widths, plan);
    plan.reserve(
        crate::DIIS_LABEL,
        crate::diis_history_elems(u_amp_elems(shape.no, shape.nv), shape.diis_subspace),
        Lifetime::Resident,
    );
    for (_, w) in widths.wants(&shape, StoragePolicy::Memory) {
        plan.reserve(&w.label, w.charged_elems(Tier::Memory), Lifetime::Resident);
    }
    plan
}

fn plan_label(shape: &UCcsdShape) -> String {
    let ([oa, ob], [va, vb]) = (shape.no, shape.nv);
    format!("UCCSD (no_a={oa}, no_b={ob}, nv_a={va}, nv_b={vb})")
}

/// The plan of one UCCSD run.
#[derive(Debug, Clone)]
pub struct UCcsdPlan {
    /// The plan, with every store tensor charged at its tier. It fits.
    pub plan: MemoryPlan,
    /// Where the AO 3-index tensor of the setup lives.
    pub ao: AoTier,
    /// Where the DIIS history lives.
    pub diis: Tier,
    /// Where each `S[a][k][d][c] = (kd|ac)` lives, by the spins of `(a,c)` and
    /// `(k,d)`: aa, bb, ba, ab.
    pub ovvv: [Residency; 4],
    /// Where each pp-ladder block lives: aa, bb, ab. `Tier::Recompute` is the
    /// RI ladder.
    pub vvvv: [Residency; 3],
}

/// Decide where the tensors of a UCCSD run live: everything in memory when it
/// fits, else the DIIS history, the `(kd|ac)` blocks and the ladder blocks out
/// in that order, first in panels a share of the budget wide and, when that
/// does not fit, in single blocks of their GEMMs and then in halves of them.
///
/// # Errors
///
/// The plan's breakdown when it does not fit with all of them out of memory
/// (or, under `storage = "memory"`, in it).
pub fn u_ccsd_plan(shape: UCcsdShape, budget_bytes: usize) -> Result<UCcsdPlan, FerricError> {
    let policy = storage_policy()?;
    let declare = |widths: &PanelWidths| {
        let empty = MemoryPlan::with_budget_bytes(budget_bytes, plan_label(&shape));
        let mut wants = vec![VecHistory::want(
            crate::DIIS_LABEL,
            shape.diis_subspace.max(1),
            u_amp_elems(shape.no, shape.nv),
            2,
        )];
        wants.extend(widths.wants(&shape, policy).into_iter().map(|(_, w)| w));
        (u_ccsd_base_plan(&shape, widths, empty), wants)
    };
    let attempt = |widths: &PanelWidths| {
        let (mut plan, wants) = declare(widths);
        let blocks = widths.wants(&shape, policy);
        let (at, ao) = decide_loop_then_ao(&mut plan, &wants, shape.naux, shape.nbas)?;
        let mut slots = [Residency::memory(1); 7];
        for ((slot, _), r) in blocks.iter().zip(&at[1..]) {
            slots[*slot] = *r;
        }
        let [o0, o1, o2, o3, v0, v1, v2] = slots;
        Ok(UCcsdPlan {
            plan,
            ao,
            diis: at[0].tier,
            ovvv: [o0, o1, o2, o3],
            vvvv: [v0, v1, v2],
        })
    };
    let widths = PanelWidths::candidates(&shape, budget_bytes);
    plan_in_panels(shape.nbas, widths, &declare, &attempt)
}

/// [`u_ccsd_plan`] in `live` bytes, with the panels that cut a block recorded
/// ([`plan_numeric_choice`]).
fn u_ccsd_run_plan(
    shape: UCcsdShape,
    explicit: Option<usize>,
    live: usize,
) -> Result<UCcsdPlan, FerricError> {
    plan_numeric_choice(
        "uccsd-panels",
        explicit,
        live,
        &|_: Option<&UCcsdPlan>, bytes| u_ccsd_plan(shape, bytes),
        &|p| {
            let cut = |x: usize| {
                let ((s, t), at) = (OVVV_CASES[x], p.ovvv[x]);
                let block = crate::ovvv_store::block_rows(shape.nv[s], shape.no[t]);
                let out = at.tier != Tier::Memory && at.panel_rows < block;
                out.then_some((OVVV_LABELS[x], at.panel_rows, block))
            };
            let mut cuts: Vec<_> = (0..4).filter_map(cut).collect();
            cuts.extend(u_ladder::cut_blocks(shape.nv, &p.vvvv));
            describe_panels("the stores in whole blocks", &cuts)
        },
    )
}

/// Refuse a pp-ladder setting other than [`CcsdLadder::Auto`]: UCCSD has no
/// ladder choice, so any other value would be ignored silently. The CLI and
/// Python call this before they run the solver, which also calls it.
///
/// # Errors
///
/// `ladder` is `Dense` or `Ri`.
pub fn check_ladder_setting(ladder: CcsdLadder) -> Result<(), FerricError> {
    if ladder == CcsdLadder::Auto {
        return Ok(());
    }
    Err(FerricError::General(format!(
        "ladder = \"{}\" is read by closed-shell CCSD only; the UHF route of an open-shell \
         molecule has no ladder choice (use ladder = \"auto\" or leave it out)",
        ladder.as_str()
    )))
}

/// Spin-blocked RI-UCCSD correlation energy on a UHF reference.
///
/// `cfg.frozen_core` orbitals are frozen in EACH spin (the lowest
/// `frozen_core` alpha and the lowest `frozen_core` beta MOs), the convention
/// of the restricted solvers and of PySCF `UCCSD(frozen=n)`. The amplitudes
/// start from the MP2 guess; DIIS extrapolates all five blocks jointly.
/// Convergence is `|dE| < min(cfg.energy_conv, 1e-9)` Hartree.
///
/// # Errors
///
/// A non-UHF or unconverged reference ([`uhf_counts`]), a ladder setting
/// ([`check_ladder_setting`]), a memory plan over budget ([`u_ccsd_plan`],
/// before any integral is built), or `FerricError::Convergence` after
/// `cfg.max_iter` iterations.
pub fn u_ccsd(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    scf: &ScfResult,
    cfg: &CcConfig,
) -> Result<UCcsdResult, FerricError> {
    ferric_scf::occupations::check_perturbative_reference(mol, scf, cfg.frozen_core, "UCCSD")?;
    check_ladder_setting(cfg.ladder)?;
    let (nocc, nmo) = uhf_counts(mol, scf)?;
    let no = [
        active_occ(nocc[0], cfg.frozen_core)?,
        active_occ(nocc[1], cfg.frozen_core)?,
    ];
    let nv = [nmo[0] - nocc[0], nmo[1] - nocc[1]];
    let shape = UCcsdShape {
        no,
        nv,
        nbas: obs.nbasis(),
        naux: dfbs.nbasis(),
        diis_subspace: cfg.diis_subspace,
    };
    let pool = ferric_core::memory::pool::global();
    let budget = ladder_budget_bytes(cfg.memory_budget_bytes, pool.as_ref());
    let mut p = u_ccsd_run_plan(shape, cfg.memory_budget_bytes, budget)?;
    if let Some(pool) = &pool {
        p.plan = p.plan.with_pool(pool);
    }
    let _charge = p.plan.commit()?;

    let mut ri = URiBlocks::build_with(mol, obs, dfbs, op, scf, cfg.frozen_core, p.ao)?;
    let eris = UEris::build(&ri);
    let den = Denoms::new(&ri);
    ri.b_oo = std::array::from_fn(|_| Array3::zeros((0, 0, 0)));
    let (b_ov, b_vv) = (take_stores(&mut ri.b_ov)?, take_stores(&mut ri.b_vv)?);
    let mut stores = UStores::build(&b_ov, &b_vv, no, nv, &p)?;
    let diis = ferric_solve::diis::Diis::with_tier(cfg.diis_subspace.max(1), p.diis);
    solve(&eris, &mut stores, &den, cfg, diis)
}

/// [`u_ccsd`] on the system `aux` was prepared on; see [`PreparedAux`] for
/// what such an entry point reads from the system.
pub fn u_ccsd_on(
    aux: &PreparedAux<'_>,
    scf: &ScfResult,
    cfg: &CcConfig,
) -> Result<UCcsdResult, FerricError> {
    aux.check_reference(scf)?;
    let sys = aux.system();
    u_ccsd(sys.mol(), sys.basis(), aux.basis(), sys.op(), scf, cfg)
}

fn solve(
    eris: &UEris,
    stores: &mut UStores<'_>,
    den: &Denoms,
    cfg: &CcConfig,
    mut diis: ferric_solve::diis::Diis,
) -> Result<UCcsdResult, FerricError> {
    // MP2 guess: t1 = 0, t2 = <ij||ab> / D.
    let ovov_ijab = tr(&eris.ovov, &[0, 2, 1, 3]);
    let ovov_b_ijab = tr(&eris.ovov_b, &[0, 2, 1, 3]);
    let mut t = Amps {
        t1a: ArrayD::zeros(den.d1a.raw_dim()),
        t1b: ArrayD::zeros(den.d1b.raw_dim()),
        t2aa: (&ovov_ijab - &tr(&ovov_ijab, &[0, 1, 3, 2])) / &den.d2aa,
        t2ab: tr(&eris.ov_ov, &[0, 2, 1, 3]) / &den.d2ab,
        t2bb: (&ovov_b_ijab - &tr(&ovov_b_ijab, &[0, 1, 3, 2])) / &den.d2bb,
    };
    let mut e_old = {
        let (a, b, c) = energy(&t, eris);
        a + b + c
    };
    let tol = cfg.energy_conv.min(1e-9);
    for iter in 0..cfg.max_iter {
        let r = update_amps(&t, eris, stores)?;
        let (rb, db, tb) = (r.blocks(), den.blocks(), t.blocks());
        let parts: [_; 5] = std::array::from_fn(|k| (rb[k], db[k], tb[k]));
        let t_next = Amps::from_blocks(diis_jacobi_step(&mut diis, &parts)?);
        drop(r);
        let step = t_next.max_abs_diff(&t);
        t = t_next;
        let (e_aa, e_ab, e_bb) = energy(&t, eris);
        let e_corr = e_aa + e_ab + e_bb;
        if (e_corr - e_old).abs() < tol && iter > 0 {
            println!(
                "UCCSD converged in {} iterations. E_corr = {e_corr:.10} (last step {step:.1e})",
                iter + 1
            );
            let fix2 = |x: ArrayD<f64>| x.into_dimensionality::<ndarray::Ix2>().expect("2-D");
            let fix4 = |x: ArrayD<f64>| x.into_dimensionality::<ndarray::Ix4>().expect("4-D");
            return Ok(UCcsdResult {
                correlation_energy: e_corr,
                e_aa,
                e_ab,
                e_bb,
                amplitudes: UAmplitudes {
                    t1a: fix2(t.t1a),
                    t1b: fix2(t.t1b),
                    t2aa: fix4(t.t2aa),
                    t2ab: fix4(t.t2ab),
                    t2bb: fix4(t.t2bb),
                },
                iterations: iter + 1,
            });
        }
        e_old = e_corr;
    }
    Err(FerricError::Convergence(format!(
        "UCCSD did not converge in {} iterations",
        cfg.max_iter
    )))
}
