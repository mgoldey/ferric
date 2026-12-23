//! DLPNO-LinLCCD(hh): a closed amplitude iteration in per-pair PNO bases.
//!
//! The hh-only LinLCCD equations of a closed shell, in spatial orbitals, are
//! one linear equation per occupied pair whose virtual labels `a, b` are
//! spectators (`book/src/16-coupled-cluster/05-linlccd.md`):
//!
//! ```text
//!   (e_i + e_j − e_a − e_b) t_ij^ab = (ia|jb) + Σ_kl (ik|jl) t_kl^ab
//! ```
//!
//! No singles, no `ovvv`, no `vvvv`: everything in the iteration is
//! pair-shaped. In the semicanonical PNO basis `Q_ij` of each pair the ladder
//! couples pairs through the overlap `S^{ij,kl} = Q_ijᵀ Q_kl`:
//!
//! ```text
//!   D̃^ij t̃^ij = Ṽ^ij + Σ_kl (ik|jl) S^{ij,kl} t̃^kl S^{ij,kl}ᵀ
//! ```
//!
//! Pairs are stored once, `i ≤ j`. The closed-shell symmetry
//! `t_lk^ab = t_kl^ba` makes the other orientation the transpose, so an
//! unordered pair `kl` contributes
//! `S [ (ik|jl) t̃ + (il|jk) t̃ᵀ ] Sᵀ`. At `t_cut_pno = 0` every `Q` is
//! orthogonal, `S` is orthogonal, and the equations are the exact ones in a
//! rotated basis. Derivation and proof script:
//! `book/src/16-coupled-cluster/07-local-cc.md#local-cc-dlpno-linlccd-hh`.
//!
//! # Memory
//!
//! No `o²v²` array exists. The dressed factor `B(P|ia)` is on the tensor store
//! ([`ferric_mp2::ov_pairs`]); each worker forms the integrals of one `i`
//! (`o·v²`), and per pair keeps only the PNO transform (`v·npno`) and the
//! rotated integrals (`npno²`). The iteration holds three vectors of
//! `Σ npno²` (integrals, amplitudes, new amplitudes), the DIIS history and the
//! overlap cache `S^{ij,kl}` (`(Σ npno)²`), the largest object of the method;
//! the last two leave memory by the budget and the storage policy, with the
//! same bits.
//!
//! # The pair density is the closed-shell one
//!
//! PNOs diagonalize `T Tᵀ + Tᵀ T` of the spatial MP2 amplitudes of the pair
//! ([`ferric_mp2::local_pno::pno_for_pair`]), so `t_cut_pno` means the same as
//! in the other local methods of the crate. The Jacobi denominators use the
//! eigenvalues of `Qᵀ diag(ε_v) Q`; its diagonal alone is a measured 0.117 Ha
//! error in the DLPNO-MP2 sibling.

use crate::dlpno_ccsd_kernel::PairOverlaps;
use crate::dlpno_ccsd_virtual::{PairPno, PairPnoBasis};
use crate::linlccd::LadderVariant;
use crate::{CcConfig, CcResult};
use ferric_core::memory::plan::{Lifetime, MemoryPlan, F64_BYTES};
use ferric_core::mol::Molecule;
use ferric_core::worker_width::{tile_waves, WorkerWidth};
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mp2::local_memory::decide_local_stores;
use ferric_mp2::local_pno::{check_t_cut_pno, pno_for_pair};
use ferric_mp2::ov_pairs::{ov_pair_blocks, OvPairBlocks};
use ferric_mp2::pair_domains::{complete_pair_domains, PairDomains, PairIndex};
use ferric_scf::ScfResult;
use ferric_tensors::store::{Tier, VecHistory};
use ndarray::{s, Array2, ArrayView2, ArrayViewMut2};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

// =====================================================================
// The hh ladder in the PNO basis
// =====================================================================

/// Start of each pair's `npno × npno` block in a packed pair vector, in
/// [`PairPnoBasis::pairs`] order, with the total length last.
pub fn pair_offsets(basis: &PairPnoBasis) -> Vec<usize> {
    let mut off = Vec::with_capacity(basis.pairs.len() + 1);
    off.push(0usize);
    for p in &basis.pairs {
        off.push(off[off.len() - 1] + p.transform.ncols().pow(2));
    }
    off
}

/// `woo[i·no + k, j·no + l] = (ik|jl)` from the dressed `B(P|ij)` as
/// `(naux, no²)`: the operand layout of [`pno_hh_ladder`].
pub fn hh_integrals(b_oo: &Array2<f64>) -> Array2<f64> {
    b_oo.t().dot(b_oo)
}

/// The hh ladder `x̃^ij = Σ_kl (ik|jl) S^{ij,kl} t̃^kl S^{ij,kl}ᵀ` over the
/// ordered pairs `kl` of the basis, `t` and `out` packed as [`pair_offsets`]
/// says. The virtual indices never leave the PNO spaces. Pairs absent from
/// `basis` contribute zero.
///
/// One wide GEMM `Y Zᵀ` per output pair, `Y = [S (ik|jl) t̃ + ...]_kl` and
/// `Z = [S]_kl` side by side, its operands filled block by block in parallel;
/// one block row `S^{ij,·}` of the overlap cache is read at a time.
///
/// # Errors
///
/// [`FerricError::General`] on a wrong `t`/`out` length or `woo` shape; IO
/// errors of the overlap cache.
pub fn pno_hh_ladder(
    t: &[f64],
    woo: &Array2<f64>,
    basis: &PairPnoBasis,
    overlaps: &PairOverlaps,
    out: &mut [f64],
) -> Result<(), FerricError> {
    pno_hh_ladder_at_width(t, woo, basis, overlaps, out, WorkerWidth::UNBOUNDED)
}

/// [`pno_hh_ladder`] with at most `width` pairs' amplitude scratch live.
fn pno_hh_ladder_at_width(
    t: &[f64],
    woo: &Array2<f64>,
    basis: &PairPnoBasis,
    overlaps: &PairOverlaps,
    out: &mut [f64],
    width: WorkerWidth,
) -> Result<(), FerricError> {
    let off = pair_offsets(basis);
    let dim = off[off.len() - 1];
    if t.len() != dim || out.len() != dim || overlaps.n_pairs() != basis.pairs.len() {
        return Err(FerricError::General(format!(
            "pno_hh_ladder: vectors of {} and {} elements and overlaps of {} pairs for a basis \
             of {} pairs and {dim} elements",
            t.len(),
            out.len(),
            overlaps.n_pairs(),
            basis.pairs.len()
        )));
    }
    let no = basis.pairs.iter().map(|p| p.ij.1 + 1).max().unwrap_or(0);
    let nocc = (woo.nrows() as f64).sqrt().round() as usize;
    if woo.nrows() != woo.ncols() || nocc * nocc != woo.nrows() || nocc < no {
        return Err(FerricError::General(format!(
            "pno_hh_ladder: (ik|jl) is {:?}, expected (no², no²) with no >= {no}",
            woo.dim()
        )));
    }
    let npno: Vec<usize> = basis.pairs.iter().map(|p| p.transform.ncols()).collect();
    let total: usize = npno.iter().sum();
    let widest = npno.iter().copied().max().unwrap_or(0);
    // Yᵀ and Zᵀ, whose blocks are whole rows.
    let mut yt = vec![0.0f64; total * widest];
    let mut zt = vec![0.0f64; total * widest];
    overlaps.for_each_block_row(|p_ij, s_row| {
        let (i, j) = basis.pairs[p_ij].ij;
        let m = npno[p_ij];
        let mut jobs = Vec::with_capacity(npno.len());
        let (mut y, mut z) = (&mut yt[..total * m], &mut zt[..total * m]);
        for (q, &n) in npno.iter().enumerate() {
            let (yq, yr) = std::mem::take(&mut y).split_at_mut(n * m);
            let (zq, zr) = std::mem::take(&mut z).split_at_mut(n * m);
            jobs.push((q, yq, zq));
            (y, z) = (yr, zr);
        }
        let wave = width.wave_len("DLPNO hh ladder pairs", jobs.len());
        let fill = |_: &mut (), (q, yq, zq): (usize, &mut [f64], &mut [f64])| {
            let n = npno[q];
            let (k, l) = basis.pairs[q].ij;
            let direct = woo[(i * nocc + k, j * nocc + l)];
            let swapped = if k == l {
                0.0
            } else {
                woo[(i * nocc + l, j * nocc + k)]
            };
            let tq = &t[off[q]..off[q + 1]];
            // Xᵀ of X = (ik|jl) t̃ + (il|jk) t̃ᵀ.
            let xt = Array2::from_shape_fn((n, n), |(c, d)| {
                direct * tq[d * n + c] + swapped * tq[c * n + d]
            });
            let sq = s_row.get(q);
            let mut yq = ArrayViewMut2::from_shape((n, m), yq).expect("block shape");
            ndarray::linalg::general_mat_mul(1.0, &xt, &sq.t(), 0.0, &mut yq);
            ArrayViewMut2::from_shape((n, m), zq)
                .expect("block shape")
                .assign(&sq.t());
            Ok::<(), FerricError>(())
        };
        tile_waves(jobs, wave, || (), fill)?;
        let y = ArrayView2::from_shape((total, m), &yt[..total * m]).expect("operand shape");
        let z = ArrayView2::from_shape((total, m), &zt[..total * m]).expect("operand shape");
        let mut x = ArrayViewMut2::from_shape((m, m), &mut out[off[p_ij]..off[p_ij + 1]])
            .expect("block shape");
        ndarray::linalg::general_mat_mul(1.0, &y.t(), &z, 0.0, &mut x);
        Ok(())
    })
}

// =====================================================================
// The closed iteration
// =====================================================================

/// What a converged DLPNO-LinLCCD(hh) run reports, beyond the energy.
#[derive(Debug, Clone)]
#[must_use]
pub struct DlpnoLinlccdResult {
    /// Converged correlation energy, evaluated from PNO-basis amplitudes.
    pub correlation_energy: f64,
    /// Iterations taken.
    pub iterations: usize,
    /// Whether the energy-change criterion was met.
    pub converged: bool,
    /// Fraction of virtuals retained, `Σ npno / (n_pairs · nv)`.
    pub virtual_retention: f64,
    /// Structural cost counts, no timings.
    pub flops: HhFlopCount,
    /// `max |S Sᵀ − 1|` over all pair-pair overlaps: the only approximation the
    /// S-insertion introduces, and zero to round-off at `t_cut_pno = 0`.
    pub max_nonorthogonality: f64,
    /// Where the `S^{P,Q}` overlap cache lived: in memory, or on scratch disk or
    /// recomputed per block row. The energy is bitwise the same on every tier.
    pub overlaps_tier: Tier,
}

/// The per-pair basis and rotated integrals, and `(ik|jl)`.
struct PairSetup {
    basis: PairPnoBasis,
    /// `Ṽ^ij`, packed as [`pair_offsets`].
    v: Vec<f64>,
    woo: Array2<f64>,
}

/// The orbital spaces of one run.
struct Spaces {
    c_occ: Array2<f64>,
    c_vir: Array2<f64>,
    e_occ: Vec<f64>,
    e_vir: Vec<f64>,
}

/// `v²` arrays one pair-loop task holds at its widest: the amplitudes, the
/// pair density (two products, their sum, its symmetrized copy), the
/// eigenvectors with the eigensolver's copy and workspace (4), and the PNO
/// transform with its semicanonical rotation.
const TASK_SQUARES: usize = 11;

/// The PNO basis and `Ṽ^ij` of every pair of `domains`, each pair's dense
/// `(ia|jb)` block formed, compressed and dropped inside one task.
fn pair_setup(
    ints: (&PreparedBasis, &PreparedBasis, Operator),
    sp: &Spaces,
    domains: &PairDomains,
    t_cut_pno: f64,
    budget: usize,
) -> Result<PairSetup, FerricError> {
    check_t_cut_pno(t_cut_pno)?;
    let (no, nv) = (sp.e_occ.len(), sp.e_vir.len());
    let slots = PairIndex::new(no, &domains.pairs)?;
    let n_pairs = domains.pairs.len();
    let square = nv.saturating_mul(nv).saturating_mul(8);
    // Kept per pair: the transform and Ṽ. Known up front only when nothing is
    // truncated; otherwise the running total is checked as pairs arrive.
    let kept = n_pairs.saturating_mul(2).saturating_mul(square);
    let woo_bytes = no.saturating_pow(4).saturating_mul(8);
    let untruncated = t_cut_pno == 0.0;
    let job = OvPairBlocks {
        label: "DLPNO-LinLCCD(hh) setup",
        obs: ints.0,
        dfbs: ints.1,
        op: ints.2,
        c_occ: &sp.c_occ,
        c_vir: &sp.c_vir,
        task_bytes: TASK_SQUARES.saturating_mul(square),
        beside_bytes: if untruncated { kept } else { 0 }.max(woo_bytes),
        budget_bytes: budget,
    };
    let over = AtomicBool::new(false);
    let task = |i: usize, g: ArrayView2<'_, f64>| {
        let mut out: Vec<(usize, PairPno, Array2<f64>)> = Vec::new();
        for j in i..no {
            let Some((slot, _)) = slots.get(i, j) else {
                continue;
            };
            if over.load(Relaxed) {
                break;
            }
            let v = g.slice(s![.., (j - i) * nv..(j - i + 1) * nv]);
            let e_ij = sp.e_occ[i] + sp.e_occ[j];
            let raw = {
                let mut t = v.to_owned();
                for ((a, b), x) in t.indexed_iter_mut() {
                    *x /= e_ij - sp.e_vir[a] - sp.e_vir[b];
                }
                pno_for_pair((i, j), &t, nv, t_cut_pno)?
            };
            let p = PairPno::semicanonical(&raw, &sp.e_vir)?;
            let v = p.transform.t().dot(&v).dot(&p.transform);
            out.push((slot, p, v));
        }
        Ok::<_, FerricError>(out)
    };
    let mut blocks: Vec<Option<(PairPno, Array2<f64>)>> = (0..n_pairs).map(|_| None).collect();
    let mut failed = None;
    let mut held = 0usize;
    let b_oo = ov_pair_blocks(&job, task, |_, part| match part {
        Ok(part) => {
            for (slot, p, v) in part {
                held += 8 * (p.transform.len() + v.len());
                blocks[slot] = Some((p, v));
            }
            if held > budget {
                over.store(true, Relaxed);
            }
        }
        Err(e) => failed = failed.take().or(Some(e)),
    })?;
    if let Some(e) = failed {
        return Err(e);
    }
    if over.load(Relaxed) {
        return Err(FerricError::General(format!(
            "DLPNO-LinLCCD(hh) setup: the PNO transforms and integrals of {n_pairs} pairs pass \
             the memory budget of {budget} bytes at t_cut_pno = {t_cut_pno:e}"
        )));
    }
    let woo = hh_integrals(&b_oo);
    drop(b_oo);
    let mut pairs = Vec::with_capacity(n_pairs);
    let mut packed = Vec::with_capacity(blocks.iter().flatten().map(|b| b.1.len()).sum());
    for b in &mut blocks {
        let (p, v) = b.take().expect("the pair loop visits every pair i <= j");
        packed.extend(v.iter());
        pairs.push(p);
    }
    Ok(PairSetup {
        basis: PairPnoBasis {
            pairs,
            nvir: nv,
            t_cut_pno,
        },
        v: packed,
        woo,
    })
}

/// The DLPNO-LinLCCD(hh) correlation energy: the amplitude equations of the
/// module header, solved in per-pair PNO bases from the first iterate to the
/// last by Jacobi steps with DIIS.
///
/// `t_cut_pno = 0.0` gives the exact LinLCCD(hh) energy. `domains` may screen
/// the occupied pair list (over the active **spatial** occupied orbitals);
/// `None` keeps every pair.
///
/// # Choosing `t_cut_pno`
///
/// Use 1e-8 or tighter. A pair has one PNO space, shared by both electrons.
/// Against separate spaces for the two electrons of an opposite-spin pair, at
/// equal amplitude storage, the shared space has 2 to 3 times less error at
/// 1e-8 and 1.5 to 2.8 times more at 1e-6 and looser, so a threshold tuned for
/// the other definition does not carry over. Measured on water (6-31G*,
/// cc-pVTZ) and ethylene (6-31G*), all electrons correlated, where 1e-8 leaves
/// 1.5e-5 to 2.2e-5 Eh and 1e-6 leaves 4e-4 to 1.7e-3 Eh.
///
/// # Errors
///
/// [`FerricError::General`] on domains of the wrong size, a negative
/// threshold, a budget that not even disk panels fit, or an eigensolver
/// failure; [`FerricError::Convergence`] when `cfg.max_iter` is exhausted.
#[allow(clippy::too_many_arguments)]
pub fn dlpno_linlccd_hh(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    cfg: &CcConfig,
    t_cut_pno: f64,
    domains: Option<&PairDomains>,
) -> Result<DlpnoLinlccdResult, FerricError> {
    crate::helpers::require_converged_reference(rhf)?;
    ferric_scf::occupations::require_gap(mol, rhf, "DLPNO-LinLCCD(hh)")?;
    let nocc_total = mol.nelec() as usize / 2;
    let no = ferric_mp2::rimp2::active_occ(nocc_total, cfg.frozen_core)?;
    let first_occ = cfg.frozen_core;
    let owned_domains;
    let domains: &PairDomains = match domains {
        Some(d) if d.nocc != no => {
            return Err(FerricError::General(format!(
                "dlpno_linlccd_hh: domains were built for nocc = {} but this system has {no} \
                 active occupied spatial orbitals",
                d.nocc
            )));
        }
        Some(d) => d,
        None => {
            // The centers only feed the distance screen, which is off here.
            owned_domains = complete_pair_domains(&Array2::zeros((no, 3)))?;
            &owned_domains
        }
    };
    let rhf = &*rhf.retained()?;
    let (eps, c) = (rhf.eps_r(), rhf.mos_r());
    let sp = Spaces {
        c_occ: c.slice(s![.., first_occ..nocc_total]).to_owned(),
        c_vir: c.slice(s![.., nocc_total..]).to_owned(),
        e_occ: (first_occ..nocc_total).map(|i| eps[i]).collect(),
        e_vir: eps[nocc_total..].to_vec(),
    };
    let resolve = |label: String| {
        let plan = MemoryPlan::resolve(cfg.memory_budget_bytes, label);
        match ferric_core::memory::pool::global() {
            Some(pool) => plan.with_pool(&pool),
            None => plan,
        }
    };
    let budget = resolve("DLPNO-LinLCCD(hh) setup".into()).budget_bytes();
    let PairSetup { basis, v, woo } = pair_setup((obs, dfbs, op), &sp, domains, t_cut_pno, budget)?;

    // The iteration, planned on the PNO sizes now known.
    let npno: Vec<usize> = basis.pairs.iter().map(|p| p.transform.ncols()).collect();
    let (total, widest) = (
        npno.iter().sum::<usize>(),
        npno.iter().copied().max().unwrap_or(0),
    );
    let off = pair_offsets(&basis);
    let dim = v.len();
    let mut plan = resolve(format!(
        "DLPNO-LinLCCD(hh) iteration ({} pairs, {total} PNOs)",
        npno.len()
    ));
    let transforms = total.saturating_mul(sp.e_vir.len());
    plan.reserve("PNO transforms", transforms, Lifetime::Resident);
    plan.reserve("(ik|jl)", woo.len(), Lifetime::Resident);
    plan.reserve("V, T and new T per pair", 3 * dim, Lifetime::Resident);
    plan.reserve(
        "hh ladder operands of one pair",
        (2 * total).saturating_mul(widest),
        Lifetime::Resident,
    );
    // One worker is the floor; the ladder widens into what the budget leaves.
    plan.reserve_per_worker("hh ladder pair amplitudes", widest * widest, 1);
    let subspace = cfg.diis_subspace.max(1);
    let tiers = decide_local_stores(
        &mut plan,
        &[
            PairOverlaps::want(&basis),
            VecHistory::want(crate::DIIS_LABEL, subspace, dim, 2),
        ],
    )?;
    if tiers[0].tier == Tier::Recompute {
        plan.reserve(
            "PNO transforms held by the overlap producer",
            transforms,
            Lifetime::Resident,
        );
    }
    let width = WorkerWidth::of_plan(&plan, widest * widest * F64_BYTES)?;
    let _charge = plan.commit()?;
    let overlaps = PairOverlaps::build_in(&basis, tiers[0].tier)?;
    let mut diis = ferric_solve::Diis::with_tier(subspace, tiers[1].tier);

    // `r / D̃` in place, block by block.
    let over_denominators = |r: &mut [f64]| {
        for (p, w) in basis.pairs.iter().zip(off.windows(2)) {
            let e_ij = sp.e_occ[p.ij.0] + sp.e_occ[p.ij.1];
            let n = p.eps.len();
            for (k, x) in r[w[0]..w[1]].iter_mut().enumerate() {
                *x /= e_ij - p.eps[k / n] - p.eps[k % n];
            }
        }
    };
    let column = |x: Vec<f64>| Array2::from_shape_vec((dim, 1), x).expect("one column");
    fn flat(x: &mut Array2<f64>) -> &mut [f64] {
        x.as_slice_mut().expect("a column is contiguous")
    }
    let mut t = column(v.clone());
    over_denominators(flat(&mut t));
    let mut new = column(vec![0.0; dim]);

    let (mut e_old, mut e_corr) = (0.0f64, 0.0f64);
    let mut converged_at = None;
    for iter in 0..cfg.max_iter {
        e_corr = pno_energy(&v, flat(&mut t), &basis, &off);
        if iter > 0 && (e_corr - e_old).abs() < cfg.energy_conv {
            converged_at = Some(iter);
            break;
        }
        e_old = e_corr;
        pno_hh_ladder_at_width(flat(&mut t), &woo, &basis, &overlaps, flat(&mut new), width)?;
        for (x, &vx) in flat(&mut new).iter_mut().zip(&v) {
            *x += vx;
        }
        over_denominators(flat(&mut new));
        // The old amplitudes' buffer becomes the error vector.
        for (o, &n) in flat(&mut t).iter_mut().zip(new.iter()) {
            *o = n - *o;
        }
        diis.try_step_in_place(&mut new, &t)?;
        std::mem::swap(&mut t, &mut new);
    }
    let Some(iterations) = converged_at else {
        return Err(FerricError::Convergence(format!(
            "DLPNO-LinLCCD(hh) did not converge in {} iterations (last dE = {:.3e})",
            cfg.max_iter,
            (e_corr - e_old).abs()
        )));
    };

    Ok(DlpnoLinlccdResult {
        correlation_energy: e_corr,
        iterations,
        converged: true,
        virtual_retention: basis.virtual_retention(),
        flops: HhFlopCount::of(&basis),
        max_nonorthogonality: overlaps.max_nonorthogonality()?,
        overlaps_tier: overlaps.tier(),
    })
}

/// `Σ_ij Σ_ab (ia|jb)(2 t_ij^ab − t_ij^ba)` over ordered pairs, from the packed
/// blocks of the pairs `i ≤ j`: the `(j, i)` term equals the `(i, j)` one.
fn pno_energy(v: &[f64], t: &[f64], basis: &PairPnoBasis, off: &[usize]) -> f64 {
    let mut e = 0.0;
    for (p, w) in basis.pairs.iter().zip(off.windows(2)) {
        let n = p.eps.len();
        let (vb, tb) = (&v[w[0]..w[1]], &t[w[0]..w[1]]);
        let mut sum = 0.0;
        for a in 0..n {
            for b in 0..n {
                sum += vb[a * n + b] * (2.0 * tb[a * n + b] - tb[b * n + a]);
            }
        }
        e += if p.ij.0 == p.ij.1 { sum } else { 2.0 * sum };
    }
    e
}

/// The exact LinLCCD(hh) reference for [`dlpno_linlccd_hh`] at
/// `t_cut_pno = 0`: the in-memory spin-orbital solver, which shares neither the
/// spin adaptation, the pair blocks nor the solver with this module.
pub fn dense_linlccd_hh(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    cfg: &CcConfig,
) -> Result<CcResult, FerricError> {
    crate::linlccd::linlccd_spin_orbital(mol, obs, dfbs, op, rhf, cfg, LadderVariant::Hh)
}

// =====================================================================
// Structural cost, no wall clock
// =====================================================================

/// FLOP and working-set counts for the hh-ladder iteration, as **pure functions
/// of the basis**. No arithmetic is performed to obtain them.
///
/// The dense column is computed over the SAME pair list, so the ratio isolates
/// *virtual* truncation and does not silently credit the occupied pair screen —
/// that is [`ferric_mp2::pair_domains`]'s separate claim.
///
/// [`Self::transform_flops`] is reported separately and deliberately: for the
/// DLPNO-(T) sibling the per-pair transform cost **more** than the kernel it
/// saved (1.76× even at zero truncation), which made the whole construction a
/// net loss. The honest way to present a PNO cost claim is therefore
/// kernel-versus-kernel *and* transform-versus-kernel, both.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HhFlopCount {
    /// `Σ_pairs npno²` versus `n_pairs · nv²` — the amplitude working set,
    /// which is also the residual, driver, and denominator working set.
    pub amplitude_elements: (usize, usize),
    /// Largest single per-pair block, `max npno²` versus `nv²`.
    pub max_pair_block: (usize, usize),
    /// The hh ladder itself: per output pair and stored pair, the
    /// conversion `S t̃ Sᵀ` plus the scaled accumulation.
    pub ladder_flops: (usize, usize),
    /// Building the PNO basis and rotating the driver integrals in — the
    /// **overhead** the ladder saving has to beat. One eigendecomposition of an
    /// `nv×nv` pair density plus an `nv×nv` semicanonical Fock solve plus two
    /// `nv`-sided rotations, per pair.
    ///
    /// Paid **once**, versus `ladder_flops` paid **per iteration** — so the honest
    /// comparison is `transform_flops` against `n_iter · ladder_flops`, which
    /// [`Self::transform_vs_kernel`] computes.
    pub transform_flops: usize,
}

impl HhFlopCount {
    /// Derive the counts from a basis.
    pub fn of(basis: &PairPnoBasis) -> Self {
        let nv = basis.nvir;
        let npno: Vec<usize> = basis.pairs.iter().map(|p| p.transform.ncols()).collect();
        let n_pairs = npno.len();

        let amp_pno: usize = npno.iter().map(|&n| n * n).sum();
        let amp_dense = n_pairs * nv * nv;
        let max_pno = npno.iter().map(|&n| n * n).max().unwrap_or(0);

        // Per (output pair, stored pair): the scaled sum of the block and its
        // transpose (2n²), S(m×n)·X(n×n) (m·n²), and the block's share of the
        // wide GEMM Y Zᵀ (m²·n). The dense analogue is m = n = nv.
        let conv = |m: usize, n: usize| 2 * n * n + m * n * n + m * m * n;
        let mut lad_pno = 0usize;
        for &m in &npno {
            for &n in &npno {
                lad_pno += conv(m, n);
            }
        }
        let lad_dense = n_pairs * n_pairs * conv(nv, nv);

        // Per pair: pair density T Tᵀ + Tᵀ T (2·nv³), its eigendecomposition
        // (~9·nv³ for a symmetric QR/DC solve), the semicanonical Fock build
        // (nv·npno² for Q ᵀ diag(ε) Q exploiting the diagonal) and its eigensolve
        // (~9·npno³), Q·U (nv·npno²), and the driver rotation Qᵀ v Q
        // (nv²·npno + nv·npno²). Constants are the standard leading-order
        // flop counts; the point of the number is its SCALING in nv and npno,
        // and it is compared only against a kernel count derived the same way.
        let mut transform = 0usize;
        for &n in &npno {
            transform += 2 * nv * nv * nv; // pair density
            transform += 9 * nv * nv * nv; // eigh of the nv×nv density
            transform += nv * n * n; // semicanonical Fock
            transform += 9 * n * n * n; // eigh of the npno×npno Fock
            transform += nv * n * n; // Q·U
            transform += nv * nv * n + nv * n * n; // driver rotation
        }

        Self {
            amplitude_elements: (amp_pno, amp_dense),
            max_pair_block: (max_pno, nv * nv),
            ladder_flops: (lad_pno, lad_dense),
            transform_flops: transform,
        }
    }

    /// PNO cost as a fraction of dense, per row. 1.0 = no compression.
    pub fn ratios(&self) -> [f64; 3] {
        let r = |(a, b): (usize, usize)| if b == 0 { 1.0 } else { a as f64 / b as f64 };
        [
            r(self.amplitude_elements),
            r(self.max_pair_block),
            r(self.ladder_flops),
        ]
    }

    /// The number that decides whether the whole construction is worth anything:
    /// one-off transform cost divided by the **per-iteration** kernel saving.
    ///
    /// `n_iter` is the iteration count the saving is amortized over. Returns
    /// `None` when truncation saved nothing (the denominator is zero or
    /// negative), which is itself the answer: at that threshold the transform is
    /// pure overhead.
    ///
    /// A value below 1.0 means the transform pays for itself over `n_iter`
    /// iterations; above 1.0 means the PNO construction costs more than the
    /// kernel it accelerates. The DLPNO-(T) sibling measured 1.76 at zero
    /// truncation — pure loss — which is why this is reported rather than buried.
    pub fn transform_vs_kernel(&self, n_iter: usize) -> Option<f64> {
        let (pno, dense) = self.ladder_flops;
        if dense <= pno {
            return None;
        }
        let saved = (dense - pno) * n_iter;
        Some(self.transform_flops as f64 / saved as f64)
    }

    /// A human-readable table, for a caller reporting its own numbers.
    pub fn table(&self) -> String {
        let rows: [(&str, (usize, usize)); 3] = [
            ("amplitude elements", self.amplitude_elements),
            ("max pair block    ", self.max_pair_block),
            ("hh ladder flops   ", self.ladder_flops),
        ];
        let mut s = String::from("  quantity              PNO           dense      ratio\n");
        for (name, (a, b)) in rows {
            let ratio = if b == 0 { 1.0 } else { a as f64 / b as f64 };
            s.push_str(&format!("  {name}  {a:>12}  {b:>12}   {ratio:>6.4}\n"));
        }
        s.push_str(&format!(
            "  transform (once)    {:>12}\n",
            self.transform_flops
        ));
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dlpno_ccsd_virtual::{t2_from_pno, t2_to_pno};
    use ferric_core::basis;
    use ferric_core::parallel::ParallelContext;
    use ferric_mp2::local_memory::with_storage_policy;
    use ferric_mp2::mo_transform::DressedRi;
    use ferric_mp2::spinorbital::ri_b;
    use ferric_scf::rhf::{solve_rhf, RhfConfig};
    use ferric_scf::screening::SchwarzBounds;
    use ferric_tensors::store::StoragePolicy;
    use ferric_tensors::Axis;
    use ndarray::Array4;

    struct Sys {
        mol: Molecule,
        obs: PreparedBasis,
        dfbs: PreparedBasis,
        rhf: ScfResult,
        op: Operator,
    }

    fn water(obs_name: &str) -> Sys {
        let xyz = "3\nwater\nO 0.0 0.0 0.0\nH 0.0 0.757 0.587\nH 0.0 -0.757 0.587\n";
        let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
        let obs = PreparedBasis::new(&mol, &basis::bundled(obs_name).unwrap()).unwrap();
        let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let rhf = solve_rhf(
            &ParallelContext::default(),
            &mol,
            &obs,
            op,
            &bounds,
            &RhfConfig::default().with_energy_conv(1e-11),
        )
        .unwrap();
        Sys {
            mol,
            obs,
            dfbs,
            rhf,
            op,
        }
    }

    fn cfg() -> CcConfig {
        CcConfig {
            frozen_core: 0,
            max_iter: 100,
            energy_conv: 1e-10,
            ..Default::default()
        }
    }

    fn run(s: &Sys, c: &CcConfig, t_cut: f64) -> Result<DlpnoLinlccdResult, FerricError> {
        dlpno_linlccd_hh(&s.mol, &s.obs, &s.dfbs, s.op, &s.rhf, c, t_cut, None)
    }

    /// `(ik|jl)` and the MP2 amplitudes as dense arrays, built apart from the
    /// module's own setup.
    struct Dense {
        woo: Array2<f64>,
        t: Array4<f64>,
        no: usize,
        nv: usize,
        ev: Vec<f64>,
    }

    fn dense(s: &Sys) -> Dense {
        let no = s.mol.nelec() as usize / 2;
        let nv = s.obs.nbasis() - no;
        let (eps, c) = (s.rhf.eps_r(), s.rhf.mos_r());
        let c_occ = c.slice(s![.., ..no]).to_owned();
        let c_vir = c.slice(s![.., no..]).to_owned();
        let ri = DressedRi::new(s.op, &s.obs, &s.dfbs).unwrap();
        let b_ov = ri_b(&ri, &c_occ, &c_vir, Axis::O, Axis::V).into_inner();
        let b_oo = ri_b(&ri, &c_occ, &c_occ, Axis::O, Axis::O).into_inner();
        let naux = s.dfbs.nbasis();
        let g = |i: usize, a: usize, j: usize, b: usize| -> f64 {
            (0..naux).map(|p| b_ov[[p, i, a]] * b_ov[[p, j, b]]).sum()
        };
        let t = Array4::from_shape_fn((no, no, nv, nv), |(i, j, a, b)| {
            g(i, a, j, b) / (eps[i] + eps[j] - eps[no + a] - eps[no + b])
        });
        let woo = Array2::from_shape_fn((no * no, no * no), |(ik, jl)| {
            (0..naux)
                .map(|p| b_oo[[p, ik / no, ik % no]] * b_oo[[p, jl / no, jl % no]])
                .sum()
        });
        Dense {
            woo,
            t,
            no,
            nv,
            ev: (0..nv).map(|a| eps[no + a]).collect(),
        }
    }

    /// `Σ_kl (ik|jl) t_kl^ab` by explicit loops over the ordered pairs.
    fn loop_hh_ladder(d: &Dense) -> Array4<f64> {
        let (no, nv) = (d.no, d.nv);
        Array4::from_shape_fn((no, no, nv, nv), |(i, j, a, b)| {
            let mut x = 0.0;
            for k in 0..no {
                for l in 0..no {
                    x += d.woo[(i * no + k, j * no + l)] * d.t[[k, l, a, b]];
                }
            }
            x
        })
    }

    fn build_basis(d: &Dense, t_cut: f64) -> PairPnoBasis {
        let domains = complete_pair_domains(&Array2::zeros((d.no, 3))).unwrap();
        PairPnoBasis::build(&domains, d.nv, &d.ev, t_cut, |i, j| {
            d.t.slice(s![i, j, .., ..]).to_owned()
        })
        .unwrap()
    }

    /// The PNO ladder of the dense amplitudes, back in the canonical basis.
    fn ladder_through_pnos(d: &Dense, basis: &PairPnoBasis) -> Array4<f64> {
        let t: Vec<f64> = t2_to_pno(&d.t, basis)
            .unwrap()
            .iter()
            .flat_map(|b| b.iter().copied().collect::<Vec<_>>())
            .collect();
        let mut x = vec![0.0; t.len()];
        pno_hh_ladder(&t, &d.woo, basis, &PairOverlaps::build(basis), &mut x).unwrap();
        let off = pair_offsets(basis);
        let blocks: Vec<Array2<f64>> = basis
            .pairs
            .iter()
            .enumerate()
            .map(|(p, pair)| {
                let n = pair.transform.ncols();
                Array2::from_shape_vec((n, n), x[off[p]..off[p + 1]].to_vec()).unwrap()
            })
            .collect();
        t2_from_pno(&blocks, basis, d.no).unwrap()
    }

    fn max_dev(x: &Array4<f64>, y: &Array4<f64>) -> f64 {
        x.iter()
            .zip(y)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max)
    }

    // =================== STAGE 1: the ladder ===================

    /// At `t_cut_pno = 0` the ladder with an overlap on both virtual indices
    /// is the dense one, elementwise. The amplitudes are not symmetric in
    /// `ab` for `i != j`, so a dropped transpose of the `(l, k)` orientation
    /// fails here.
    #[test]
    fn stage1_hh_ladder_is_exact_at_zero_truncation() {
        for name in ["sto-3g", "6-31g"] {
            let d = dense(&water(name));
            let basis = build_basis(&d, 0.0);
            assert!(basis.is_complete(), "t_cut_pno = 0 must keep every virtual");
            let want = loop_hh_ladder(&d);
            let scale = want.iter().fold(0.0f64, |m, x| m.max(x.abs()));
            assert!(scale > 1e-4, "{name}: the ladder is ~zero ({scale:.3e})");
            let swapped = d.t.view().permuted_axes([1, 0, 2, 3]).to_owned();
            assert!(max_dev(&swapped, &d.t) > 1e-4, "{name}: t is symmetric");
            let worst = max_dev(&ladder_through_pnos(&d, &basis), &want);
            assert!(worst < 1e-12, "{name}: max deviation {worst:.3e}");
        }
    }

    /// Catches: pair tasks that write another pair's block when a tight budget
    /// runs them in waves. Same bits at every admitted width.
    #[test]
    fn stage1_hh_ladder_has_the_same_bits_at_any_width() {
        let d = dense(&water("6-31g"));
        let basis = build_basis(&d, 0.0);
        assert!(basis.pairs.len() > 8, "vacuous: eight threads, few pairs");
        let t: Vec<f64> = t2_to_pno(&d.t, &basis)
            .unwrap()
            .iter()
            .flat_map(|b| b.iter().copied().collect::<Vec<_>>())
            .collect();
        let overlaps = PairOverlaps::build(&basis);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(8)
            .build()
            .unwrap();
        let ladder = |width: WorkerWidth| {
            let mut x = vec![0.0; t.len()];
            pool.install(|| {
                pno_hh_ladder_at_width(&t, &d.woo, &basis, &overlaps, &mut x, width).unwrap()
            });
            x
        };
        let want = ladder(WorkerWidth::UNBOUNDED);
        assert!(want.iter().any(|x| x.abs() > 1e-4), "vacuous ladder");
        for workers in [1, 3] {
            let width = WorkerWidth::admit("t", 0, 8, 8 * workers).unwrap();
            assert_eq!(ladder(width), want, "{workers} workers");
        }
    }

    /// The overlaps of the exactness test are real rotations, not identities.
    #[test]
    fn stage1_pair_overlaps_are_nontrivial() {
        let basis = build_basis(&dense(&water("6-31g")), 0.0);
        let overlaps = PairOverlaps::build(&basis);
        assert!(overlaps.max_nonorthogonality().unwrap() < 1e-10);
        let mut worst = 0.0f64;
        for p in 0..overlaps.n_pairs() {
            for q in (0..overlaps.n_pairs()).filter(|&q| q != p) {
                let sm = overlaps.get(p, q).unwrap();
                for ((a, c), x) in sm.indexed_iter() {
                    worst = worst.max((x - f64::from(a == c)).abs());
                }
            }
        }
        assert!(
            worst > 1e-2,
            "S^(P,Q) is ~identity ({worst:.3e}): stage 1 is vacuous"
        );
    }

    #[test]
    fn stage1_truncation_changes_the_ladder() {
        let d = dense(&water("6-31g"));
        let cut = build_basis(&d, 1e-5);
        assert!(!cut.is_complete(), "1e-5 must truncate something");
        let dev = max_dev(
            &ladder_through_pnos(&d, &cut),
            &ladder_through_pnos(&d, &build_basis(&d, 0.0)),
        );
        assert!(dev > 1e-8, "truncation moved the ladder by only {dev:.3e}");
    }

    #[test]
    fn stage1_invalid_inputs_are_rejected() {
        let d = dense(&water("sto-3g"));
        let basis = build_basis(&d, 0.0);
        let s = PairOverlaps::build(&basis);
        let n = pair_offsets(&basis).pop().unwrap();
        let (t, mut x) = (vec![0.0; n], vec![0.0; n]);
        assert!(pno_hh_ladder(&t[1..], &d.woo, &basis, &s, &mut x).is_err());
        assert!(pno_hh_ladder(&t, &d.woo, &basis, &s, &mut x[1..]).is_err());
        let small = Array2::zeros((1, 1));
        assert!(pno_hh_ladder(&t, &small, &basis, &s, &mut x).is_err());
    }

    // =================== STAGE 2: the closed iteration ===================

    /// The closed PNO iteration at `t_cut_pno = 0` against the in-memory
    /// spin-orbital solver, which has its own integrals, residual and spin
    /// treatment. Both stop at |dE| < 1e-10.
    #[test]
    fn stage2_closed_iteration_reproduces_the_spin_orbital_solver() {
        for name in ["sto-3g", "6-31g"] {
            let (s, c) = (water(name), cfg());
            let want = dense_linlccd_hh(&s.mol, &s.obs, &s.dfbs, s.op, &s.rhf, &c)
                .unwrap()
                .correlation_energy;
            let got = run(&s, &c, 0.0).unwrap();
            let dev = (got.correlation_energy - want).abs();
            eprintln!("{name}: exact {want:.14}, DLPNO off by {dev:.3e}");
            assert!(want.abs() > 1e-4, "{name}: E_corr is ~zero");
            assert_eq!(got.virtual_retention, 1.0);
            assert!(dev < 1e-9, "{name}: {} vs {want}", got.correlation_energy);
        }
    }

    #[test]
    fn stage2_the_ladder_actually_contributes() {
        let (s, c) = (water("6-31g"), cfg());
        let hh = run(&s, &c, 0.0).unwrap();
        let mp2 = crate::linlccd::linlccd(
            &s.mol,
            &s.obs,
            &s.dfbs,
            s.op,
            &s.rhf,
            &c,
            LadderVariant::DriversOnly,
        )
        .unwrap();
        let shift = (hh.correlation_energy - mp2.correlation_energy).abs();
        assert!(hh.iterations > 1);
        assert!(
            shift > 1e-5,
            "the ladder shifted the energy by only {shift:.3e}"
        );
    }

    /// Domains count spatial orbitals; ones built over spin orbitals are
    /// refused, not misread.
    #[test]
    fn stage2_domains_of_the_wrong_size_are_rejected() {
        let (s, c) = (water("sto-3g"), cfg());
        let spin = complete_pair_domains(&Array2::zeros((10, 3))).unwrap();
        let r = dlpno_linlccd_hh(&s.mol, &s.obs, &s.dfbs, s.op, &s.rhf, &c, 0.0, Some(&spin));
        assert!(r.unwrap_err().to_string().contains("spatial"));
    }

    /// A screened pair list drops exactly the energy of the missing pairs at
    /// first order: fewer pairs, smaller |E|.
    #[test]
    fn stage2_a_screened_pair_list_runs() {
        let (s, c) = (water("sto-3g"), cfg());
        let mut d = complete_pair_domains(&Array2::zeros((5, 3))).unwrap();
        d.pairs.retain(|&(i, j)| i == j);
        let diag = dlpno_linlccd_hh(&s.mol, &s.obs, &s.dfbs, s.op, &s.rhf, &c, 0.0, Some(&d));
        let (diag, all) = (diag.unwrap(), run(&s, &c, 0.0).unwrap());
        assert!(diag.correlation_energy < 0.0);
        assert!(diag.correlation_energy.abs() < all.correlation_energy.abs());
    }

    #[test]
    fn stage2_truncation_changes_the_converged_energy() {
        let (s, c) = (water("6-31g"), cfg());
        let (e0, et) = (run(&s, &c, 0.0).unwrap(), run(&s, &c, 1e-5).unwrap());
        assert!(et.virtual_retention < 1.0, "1e-5 must truncate");
        assert!(
            et.correlation_energy.abs() + 1e-8 < e0.correlation_energy.abs(),
            "truncation must reduce |E_corr|: {:.12} vs {:.12}",
            et.correlation_energy,
            e0.correlation_energy
        );
    }

    // =================== STAGE 3: structural cost ===================

    /// The cost falls with the threshold and the dense column does not move.
    #[test]
    fn stage3_cost_strictly_decreases_with_truncation() {
        let d = dense(&water("6-31g"));
        let counts: Vec<HhFlopCount> = [0.0, 1e-6, 1e-5, 1e-4]
            .iter()
            .map(|&c| HhFlopCount::of(&build_basis(&d, c)))
            .collect();
        for w in counts.windows(2) {
            assert_eq!(w[0].amplitude_elements.1, w[1].amplitude_elements.1);
            assert_eq!(w[0].ladder_flops.1, w[1].ladder_flops.1);
            assert!(w[1].amplitude_elements.0 <= w[0].amplitude_elements.0);
            assert!(w[1].ladder_flops.0 <= w[0].ladder_flops.0);
        }
        assert!(counts[3].ladder_flops.0 < counts[0].ladder_flops.0);
        assert!(counts[3].amplitude_elements.0 < counts[0].amplitude_elements.0);
        // Nothing truncated: exactly the dense count, no saving to amortize.
        assert_eq!(counts[0].ratios(), [1.0; 3]);
        assert_eq!(counts[0].transform_vs_kernel(10), None);
        assert!(counts[0].transform_flops > 0);
    }

    // =================== Memory ===================

    fn with_budget(bytes: usize) -> CcConfig {
        CcConfig {
            memory_budget_bytes: Some(bytes),
            ..cfg()
        }
    }

    #[test]
    fn tiny_budget_is_refused_by_name() {
        let err = run(&water("sto-3g"), &with_budget(1_000), 0.0)
            .unwrap_err()
            .to_string();
        assert!(err.contains("DLPNO-LinLCCD(hh) setup"), "{err}");
        assert!(err.contains("budget"), "{err}");
    }

    /// The overlap cache is charged beside the rest of the iteration: some
    /// budget admits the run with the cache out of memory, with the bits of
    /// the ample run. The budgets are found by search, so the test repeats no
    /// byte count of the plan.
    #[test]
    fn overlap_cache_leaves_memory_before_the_run_is_refused() {
        let s = water("6-31g");
        let at =
            |bytes| with_storage_policy(StoragePolicy::Auto, || run(&s, &with_budget(bytes), 0.0));
        let ample = ferric_core::memory::gib_to_bytes(4.0);
        let reference = at(ample).unwrap();
        assert_eq!(reference.overlaps_tier, Tier::Memory);
        let mut probe = 65_536usize;
        while probe < ample {
            match at(probe) {
                Err(e) => assert!(e.to_string().contains("DLPNO-LinLCCD(hh)"), "{e}"),
                Ok(r) => {
                    assert_ne!(r.overlaps_tier, Tier::Memory, "first admitted at {probe}");
                    // The factor's panels are narrower here, so rounding of
                    // the setup may differ; the tiers at ONE budget may not.
                    let d = (r.correlation_energy - reference.correlation_energy).abs();
                    assert!(d < 1e-9, "{d:.3e}");
                    return;
                }
            }
            probe = probe * 9 / 8;
        }
        panic!("no budget below {ample} admitted the run");
    }

    /// The stores of the iteration on every tier: the same energy to the bit
    /// (a real truncation, so blocks are rectangular and of different sizes).
    #[test]
    fn overlap_cache_memory_disk_and_recompute_energies_are_bitwise_equal() {
        let (s, c) = (water("6-31g"), cfg());
        let at = |policy| with_storage_policy(policy, || run(&s, &c, 1e-5)).unwrap();
        let mem = at(StoragePolicy::Memory);
        assert_eq!(mem.overlaps_tier, Tier::Memory);
        assert!(mem.virtual_retention < 1.0);
        for (policy, tier) in [
            (StoragePolicy::Disk, Tier::Disk),
            (StoragePolicy::Recompute, Tier::Recompute),
        ] {
            let r = at(policy);
            assert_eq!(r.overlaps_tier, tier);
            assert_eq!(
                mem.correlation_energy.to_bits(),
                r.correlation_energy.to_bits(),
                "{tier:?}"
            );
            assert_eq!(mem.iterations, r.iterations);
            assert_eq!(
                mem.max_nonorthogonality.to_bits(),
                r.max_nonorthogonality.to_bits()
            );
        }
    }
}
