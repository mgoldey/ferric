//! Frozen natural orbitals (FNO) with a second-order correction (ΔMP2).
//!
//! Coupled-cluster cost is a high power of the virtual count (`o²v⁴` for the
//! CCSD ladder, `o³v⁴` for (T)), yet most canonical virtuals carry almost no
//! correlation. The FNO truncation (Taube and Bartlett, *Collect. Czech. Chem.
//! Commun.* 70, 837 (2005)) rotates the active virtuals into the natural
//! orbitals of the first-order (MP2) virtual density, drops those whose
//! occupation is below a threshold, and runs the coupled-cluster method in the
//! kept space. The dropped space's correlation is then restored at second
//! order:
//!
//! ```text
//!   E_corr ≈ E_CC(kept NOs) + [ E_MP2(all virtuals) − E_MP2(kept NOs) ] .
//! ```
//!
//! The bracket is `ΔMP2`. With the threshold at zero every virtual is kept,
//! `ΔMP2 = 0` to round-off and the coupled-cluster energy is the canonical one;
//! that is the exactness anchor of this module.
//!
//! # Equations (closed shell, spatial orbitals, RI integrals)
//!
//! With `K^{ij}_{ab} = (ia|jb) = Σ_P B^P_{ia} B^P_{jb}`, `D^{ij}_{ab} =
//! ε_i + ε_j − ε_a − ε_b` and `t^{ij}_{ab} = K^{ij}_{ab} / D^{ij}_{ab}`:
//!
//! ```text
//!   E_MP2 = Σ_{ij,ab} K^{ij}_{ab} (2 K^{ij}_{ab} − K^{ij}_{ba}) / D^{ij}_{ab}
//!   P_{ab} = 2 Σ_{ij,c} (2 t^{ij}_{ac} − t^{ij}_{ca}) t^{ij}_{bc}
//! ```
//!
//! `P` is the spin-summed virtual block of the unrelaxed MP2 one-particle
//! density, so its eigenvalues are natural occupation numbers (trace = twice
//! the first-order norm; each is in `[0, 2]`). The kept orbitals are the
//! eigenvectors with occupation above the threshold. They are
//! SEMICANONICALIZED, that is the Fock matrix is diagonalized inside the kept
//! space, so the coupled-cluster code sees a diagonal Fock matrix and its
//! denominators stay orbital-energy differences. The occupied orbitals (and the
//! frozen core) are untouched. `E_MP2` in the kept space uses the same
//! integrals rotated by the kept orbitals, so `ΔMP2` is a difference of two
//! energies built the same way.
//!
//! The result is a copy of the SCF reference whose MO matrix holds the
//! rotated virtuals followed by zero columns (the padding the solvers use for
//! dropped linear dependences), so [`crate::ccsd_closed_shell`],
//! [`crate::ccsd_t_closed_shell`] and the EOM code read the shortened virtual
//! space without change.
//!
//! This is an approximation: the error is not bounded, only measured. The
//! (T) correction is evaluated in the truncated space and gets no correction.

use crate::CcConfig;
use ferric_core::linalg::{eigh_dc, Uplo};
use ferric_core::memory::plan::{Lifetime, MemoryPlan};
use ferric_core::mol::Molecule;
use ferric_core::worker_width::{ordered_waves, WorkerWidth};
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mp2::mo_transform::{AoSetup, AoTier, DressedRi};
use ferric_mp2::rimp2::{active_occ, MO_STREAM_CHUNK};
use ferric_scf::{PreparedAux, ScfResult};
use ndarray::{s, Array2, Array3};

/// How [`fno_reference`] chooses the natural virtuals to keep.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FnoCriterion {
    /// Keep the natural virtuals whose spin-summed occupation is at least this
    /// (`0` keeps every virtual: the exact limit).
    Occupation(f64),
    /// Keep the fewest natural virtuals, largest occupation first, whose
    /// occupations sum to at least this fraction of the total virtual
    /// occupation (`1` keeps every virtual: the exact limit). The fraction
    /// transfers across basis sets better than an absolute occupation.
    Retained(f64),
}

/// Truncation setting for [`fno_reference`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FnoConfig {
    /// The truncation criterion.
    pub criterion: FnoCriterion,
}

/// What the FNO truncation did, with the reference to hand to the CC code.
#[derive(Debug, Clone)]
pub struct FnoResult {
    /// The SCF reference with the active virtuals replaced by the kept,
    /// semicanonical natural orbitals (then zero padding).
    pub reference: ScfResult,
    /// Active virtuals before truncation.
    pub nv_full: usize,
    /// Natural virtuals kept.
    pub nv_kept: usize,
    /// RI-MP2 correlation energy over all active virtuals (Hartree).
    pub e_mp2_full: f64,
    /// RI-MP2 correlation energy over the kept natural virtuals (Hartree).
    pub e_mp2_kept: f64,
    /// `e_mp2_full − e_mp2_kept`: add this to the truncated CC correlation
    /// energy (it is `<= 0` up to round-off).
    pub delta_mp2: f64,
    /// Largest occupation among the dropped natural virtuals (0 if none).
    pub max_dropped_occupation: f64,
    /// Sum of the dropped occupations.
    pub sum_dropped_occupation: f64,
    /// Fraction of the total virtual occupation held by the kept orbitals
    /// (1 when nothing is dropped).
    pub retained_fraction: f64,
    /// All natural occupations (spin-summed), largest first.
    pub occupations: Vec<f64>,
}

impl FnoResult {
    /// One-line description of what was truncated and its estimated size.
    pub fn summary(&self) -> String {
        format!(
            "FNO: kept {} of {} virtuals ({:.4}% of the virtual occupation); ΔMP2 correction \
             {:.10} Hartree (largest dropped occupation {:.3e})",
            self.nv_kept,
            self.nv_full,
            100.0 * self.retained_fraction,
            self.delta_mp2,
            self.max_dropped_occupation
        )
    }
}

/// Deliberate faults the mutation tests inject; compiled in tests only.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Fault {
    None,
    #[cfg(test)]
    FlipDelta,
    #[cfg(test)]
    SkipSemicanonical,
    #[cfg(test)]
    DensityWithoutExchange,
}

fn check_config(fno: &FnoConfig) -> Result<(), FerricError> {
    match fno.criterion {
        FnoCriterion::Occupation(t) if !(t.is_finite() && t >= 0.0) => Err(FerricError::General(
            format!("FNO occupation threshold must be finite and >= 0, got {t}"),
        )),
        FnoCriterion::Retained(f) if !(f.is_finite() && f > 0.0 && f <= 1.0) => {
            Err(FerricError::General(format!(
                "FNO retained occupation fraction must be in (0, 1], got {f}"
            )))
        }
        _ => Ok(()),
    }
}

/// `K = B_iᵀ B_j` for the `[i][P][a]` layout.
fn pair_k(b: &Array3<f64>, i: usize, j: usize) -> Array2<f64> {
    b.slice(s![i, .., ..]).t().dot(&b.slice(s![j, .., ..]))
}

/// MP2 pair energy `Σ K (2K − Kᵀ) / D` given the pair's virtual energies.
fn pair_energy(k: &Array2<f64>, e_ij: f64, ev: &[f64]) -> f64 {
    let n = ev.len();
    let mut e = 0.0;
    for a in 0..n {
        for b in 0..n {
            e += k[[a, b]] * (2.0 * k[[a, b]] - k[[b, a]]) / (e_ij - ev[a] - ev[b]);
        }
    }
    e
}

/// Truncate the active virtuals of a closed-shell RHF reference to its frozen
/// natural orbitals and return the reference, `ΔMP2` and bookkeeping.
///
/// `cfg.frozen_core` core orbitals stay frozen exactly as in the CC drivers.
/// Errors on a non-restricted reference, a bad threshold, or a reference the
/// system does not match.
pub fn fno_reference(
    aux: &PreparedAux<'_>,
    rhf: &ScfResult,
    cfg: &CcConfig,
    fno: &FnoConfig,
) -> Result<FnoResult, FerricError> {
    aux.check_restricted_reference(rhf)?;
    let sys = aux.system();
    fno_reference_raw(sys.mol(), sys.basis(), aux.basis(), sys.op(), rhf, cfg, fno)
}

/// [`fno_reference`] on explicit molecule, bases and operator (the form the
/// tests and the other `*_closed_shell` drivers take).
pub fn fno_reference_raw(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    cfg: &CcConfig,
    fno: &FnoConfig,
) -> Result<FnoResult, FerricError> {
    // The orbital accessors panic on a non-restricted result, so refuse it
    // here as `fno_reference` does through the prepared system.
    if rhf.spin != ferric_scf::result::Spin::Restricted {
        return Err(FerricError::General(format!(
            "FNO needs a closed-shell restricted (RHF or RKS) reference, but the reference \
             SCF result is {:?}",
            rhf.spin
        )));
    }
    let inputs = Inputs {
        mol,
        obs,
        dfbs,
        op,
        rhf,
        cfg,
    };
    fno_reference_impl(&inputs, fno, Fault::None)
}

/// Peak bytes of [`fno_reference`] for `nbas` AO functions, `naux` auxiliary
/// functions, `no` active occupied and `nv` virtual orbitals, with `workers`
/// pair-pass tasks live at once.
///
/// Live for the whole call: the metric and its inverse square root, the MO
/// coefficient blocks, and the output reference (a clone of the SCF result,
/// counted as six `nbas²` matrices plus the new MO matrix). On top of that,
/// the largest of three phases:
/// - the AO three-index tensor (its panels only when it is on disk or
///   recomputed, `plan_fno`), the dressed ov block streamed out of it and the
///   stream's MO chunk;
/// - the undressed and dressed (transposed) `B` factors together;
/// - `B` with everything the pair passes and the density step hold: per
///   worker `K`, `t`, `X`, a density accumulator and a rotated pair block
///   (five `nv²`), and, once, the summed density, its symmetrized copy and
///   transpose, the eigenvectors, the eigensolver workspace (three), the kept
///   projector, the kept Fock matrix and its transpose, the semicanonical
///   rotation and the composed rotation, with two spare (fourteen `nv²`).
#[cfg(test)]
fn fno_peak_bytes(nbas: usize, naux: usize, no: usize, nv: usize, workers: usize) -> usize {
    fno_resident_bytes(nbas, naux, no, nv)
        .saturating_add(fno_worker_bytes(nv).saturating_mul(workers.max(1).saturating_sub(1)))
}

/// The peak at one worker: everything but the extra workers' pair
/// scratch.
fn fno_resident_bytes(nbas: usize, naux: usize, no: usize, nv: usize) -> usize {
    let ao = naux * nbas * nbas + ao_phase_blocks(naux, no, nv);
    fno_persistent_elems(nbas, naux, no, nv)
        .saturating_add(ao.max(later_phases(naux, no, nv)))
        .saturating_mul(std::mem::size_of::<f64>())
}

/// f64 live for the whole call.
fn fno_persistent_elems(nbas: usize, naux: usize, no: usize, nv: usize) -> usize {
    2 * naux * naux + nbas * (no + 2 * nv) + nbas * (no + nv) + 6 * nbas * nbas
}

/// f64 beside the AO tensor: the dressed ov block and its MO chunk.
fn ao_phase_blocks(naux: usize, no: usize, nv: usize) -> usize {
    (naux + MO_STREAM_CHUNK.min(naux)) * no * nv
}

/// f64 of the larger of the two phases after the AO tensor is gone, at one
/// worker.
fn later_phases(naux: usize, no: usize, nv: usize) -> usize {
    let dress = 2 * naux * no * nv;
    let pairs = naux * no * nv + 19 * nv * nv;
    dress.max(pairs)
}

/// One pair-pass task's scratch: `K`, `t`, `X`, its density accumulator and a
/// rotated pair block (five `nv²`).
fn fno_worker_bytes(nv: usize) -> usize {
    (5 * nv * nv).saturating_mul(std::mem::size_of::<f64>())
}

/// Admit the run, or refuse it when even one pair-pass worker beside the
/// resident planes (the peak at one worker) exceeds the resolved
/// memory budget, before anything large is allocated. Returns the worker
/// width the budget holds for the pair passes. Neither the verdict nor the
/// width reads the thread count (it used to charge five `nv²` per rayon
/// worker in this hard check, so a job admitted at one thread was refused at
/// six).
fn check_fno_memory(
    nbas: usize,
    naux: usize,
    no: usize,
    nv: usize,
    budget: Option<usize>,
) -> Result<WorkerWidth, FerricError> {
    // The resident part is the one-worker peak minus that worker.
    WorkerWidth::admit(
        &format!("FNO MP2 virtual density (nbas={nbas}, naux={naux}, no={no}, nv={nv})"),
        fno_resident_bytes(nbas, naux, no, nv).saturating_sub(fno_worker_bytes(nv)),
        fno_worker_bytes(nv),
        ferric_core::memory::resolve_budget_bytes(budget),
    )
}

/// Where the AO three-index tensor lives, the plan of the phase that holds
/// it, and the worker width of the pair passes.
struct FnoPlan {
    ao: AoTier,
    ao_phase: MemoryPlan,
    width: WorkerWidth,
}

/// Put the AO tensor in memory, on disk or recomputed
/// ([`AoSetup::decide`]: `[memory] storage`, then the budget) and admit the
/// run. With the tensor in memory the verdict and the width are
/// [`check_fno_memory`]'s; out of memory it is charged at its panels, which
/// are gone before the pair passes, so the width reads the later phases only.
fn plan_fno(
    nbas: usize,
    naux: usize,
    no: usize,
    nv: usize,
    budget: Option<usize>,
) -> Result<FnoPlan, FerricError> {
    let label = format!("FNO MP2 virtual density (nbas={nbas}, naux={naux}, no={no}, nv={nv})");
    let mut ao_phase = MemoryPlan::resolve(budget, label.clone());
    if let Some(pool) = ferric_core::memory::pool::global() {
        ao_phase = ao_phase.with_pool(&pool);
    }
    let persistent = fno_persistent_elems(nbas, naux, no, nv);
    ao_phase.reserve(
        "metric, orbitals and the output reference",
        persistent,
        Lifetime::Resident,
    );
    let ao = AoSetup {
        label: "eri3_ao (P|mn) + dressed B_ov",
        naux,
        nao: nbas,
        beside: ao_phase_blocks(naux, no, nv),
        later: 0,
    }
    .decide(&mut ao_phase)?;
    let width = match ao {
        AoTier::Dense => check_fno_memory(nbas, naux, no, nv, budget)?,
        AoTier::Panels(_) => WorkerWidth::admit(
            &label,
            persistent
                .saturating_add(later_phases(naux, no, nv))
                .saturating_mul(std::mem::size_of::<f64>())
                .saturating_sub(fno_worker_bytes(nv)),
            fno_worker_bytes(nv),
            ferric_core::memory::resolve_budget_bytes(budget),
        )?,
    };
    Ok(FnoPlan {
        ao,
        ao_phase,
        width,
    })
}

/// What [`WorkerWidth::run_width`] reports a collapse of, for the FNO pair
/// passes.
const FNO_PAIR_WIDTH: &str = "FNO MP2 pair-pass workers";

/// The system the truncation runs on, bundled so the worker takes few arguments.
struct Inputs<'a> {
    mol: &'a Molecule,
    obs: &'a PreparedBasis,
    dfbs: &'a PreparedBasis,
    op: Operator,
    rhf: &'a ScfResult,
    cfg: &'a CcConfig,
}

fn fno_reference_impl(
    inputs: &Inputs<'_>,
    fno: &FnoConfig,
    fault: Fault,
) -> Result<FnoResult, FerricError> {
    let Inputs {
        mol,
        obs,
        dfbs,
        op,
        rhf,
        cfg,
    } = *inputs;
    check_config(fno)?;
    #[cfg(not(test))]
    let _ = fault;
    crate::helpers::require_converged_reference(rhf)?;
    ferric_scf::occupations::check_perturbative_reference(mol, rhf, cfg.frozen_core, "FNO-CCSD")?;
    let (nocc_total, nmo) = crate::helpers::closed_shell_counts(mol, rhf)?;
    let no = active_occ(nocc_total, cfg.frozen_core)?;
    let nv = nmo - nocc_total;
    let first_occ = cfg.frozen_core;
    let nbas = obs.nbasis();
    let eps = rhf.eps_r();
    let c = rhf.mos_r();
    if no == 0 || nv == 0 {
        return Err(FerricError::General(
            "FNO needs at least one active occupied and one virtual orbital".into(),
        ));
    }

    let FnoPlan {
        ao,
        ao_phase,
        width,
    } = plan_fno(nbas, dfbs.nbasis(), no, nv, cfg.memory_budget_bytes)?;

    // Dressed RI factors B^P_ia, laid out [i][P][a] so each i is a matrix.
    let c_occ = c.slice(s![.., first_occ..nocc_total]).to_owned();
    let c_vir = c.slice(s![.., nocc_total..nocc_total + nv]).to_owned();
    // Soft pool charge of the AO phase; the admission above is the hard one.
    let ao_charge = ferric_core::memory::pool::try_reserve_global(
        "FNO AO phase (AO tensor + dressed B_ov)",
        ao_phase.peak_bytes(),
    );
    let b_pia = DressedRi::with_tier(op, obs, dfbs, ao)?.block(&c_occ, &c_vir)?;
    drop(ao_charge);
    let b_ipa: Array3<f64> = b_pia
        .view()
        .permuted_axes([1, 0, 2])
        .as_standard_layout()
        .to_owned();
    drop(b_pia);

    let eo: Vec<f64> = (0..no).map(|i| eps[first_occ + i]).collect();
    let ev: Vec<f64> = (0..nv).map(|a| eps[nocc_total + a]).collect();

    #[cfg(test)]
    let exchange = if fault == Fault::DensityWithoutExchange {
        0.0
    } else {
        1.0
    };
    #[cfg(not(test))]
    let exchange = 1.0;

    // The pair passes hold `B` and, per live task, five nv² of scratch: a
    // soft pool charge at the width they run at (the AO tensor is gone by
    // now, with its charge).
    let wave = width.run_width(FNO_PAIR_WIDTH);
    let _pairs_charge = ferric_core::memory::pool::try_reserve_global(
        "FNO pair passes (B + per-task scratch)",
        (no * dfbs.nbasis() * nv)
            .saturating_mul(std::mem::size_of::<f64>())
            .saturating_add(fno_worker_bytes(nv).saturating_mul(wave)),
    );

    // Pass 1: full-space MP2 energy and the virtual density. At most `wave`
    // tasks run at once; their (density, energy) partials are added in
    // ascending i, so the result does not depend on the width or the pool.
    let mut p_sum = Array2::<f64>::zeros((nv, nv));
    let mut e_full = 0.0;
    ordered_waves(
        no,
        wave,
        |i| {
            let mut p = Array2::<f64>::zeros((nv, nv));
            let mut e = 0.0;
            for j in 0..no {
                let k = pair_k(&b_ipa, i, j);
                e += pair_energy(&k, eo[i] + eo[j], &ev);
                let mut t = k;
                for a in 0..nv {
                    for b in 0..nv {
                        t[[a, b]] /= eo[i] + eo[j] - ev[a] - ev[b];
                    }
                }
                let x = 2.0 * &t - exchange * &t.t();
                p += &x.dot(&t.t());
            }
            (p, e)
        },
        |_, (p, e)| {
            p_sum += &p;
            e_full += e;
        },
    );
    let mut p_vv = 2.0 * &p_sum;
    // Symmetrize against accumulation order.
    let p_t = p_vv.t().to_owned();
    p_vv = 0.5 * (&p_vv + &p_t);

    let (occ_asc, nos) = eigh_dc(&p_vv, Uplo::Upper)?;
    // Ascending eigenvalues: keep the top n_kept.
    let total_occ: f64 = occ_asc.iter().sum();
    let n_drop = match fno.criterion {
        FnoCriterion::Occupation(t) if t <= 0.0 => 0,
        FnoCriterion::Occupation(t) => occ_asc.iter().take_while(|&&n| n < t).count(),
        FnoCriterion::Retained(f) if f >= 1.0 => 0,
        FnoCriterion::Retained(f) => {
            // Walk from the largest occupation down until the fraction is met.
            let mut acc = 0.0;
            let mut kept = 0;
            for &n in occ_asc.iter().rev() {
                acc += n;
                kept += 1;
                if acc >= f * total_occ {
                    break;
                }
            }
            nv - kept
        }
    };
    let nv_kept = nv - n_drop;
    if nv_kept == 0 {
        return Err(FerricError::General(format!(
            "the FNO criterion drops every virtual (largest occupation {:.3e})",
            occ_asc.last().copied().unwrap_or(0.0)
        )));
    }
    let max_dropped = if n_drop == 0 {
        0.0
    } else {
        occ_asc[n_drop - 1]
    };
    let sum_dropped: f64 = occ_asc[..n_drop].iter().sum();
    let retained_fraction = if total_occ > 0.0 {
        1.0 - sum_dropped / total_occ
    } else {
        1.0
    };

    // Kept NOs (n_drop..nv), semicanonicalized in the kept space.
    let u = nos.slice(s![.., n_drop..]).to_owned(); // nv x nv_kept
    let mut f_kept = u.t().dot(&Array2::from_diag(&ndarray::arr1(&ev)).dot(&u));
    let f_kept_t = f_kept.t().to_owned();
    f_kept = 0.5 * (&f_kept + &f_kept_t);
    #[allow(unused_mut)]
    let (mut eps_kept, mut w) = eigh_dc(&f_kept, Uplo::Upper)?;
    #[cfg(test)]
    if fault == Fault::SkipSemicanonical {
        w = Array2::eye(f_kept.nrows());
        eps_kept = f_kept.diag().to_vec();
    }
    let uw = u.dot(&w); // nv x nv_kept: canonical virtuals -> semicanonical NOs

    // Pass 2: MP2 energy in the kept space, at the same width and in the
    // same fixed order.
    let mut e_kept = 0.0;
    ordered_waves(
        no,
        wave,
        |i| {
            let mut e = 0.0;
            for j in 0..no {
                let k = uw.t().dot(&pair_k(&b_ipa, i, j)).dot(&uw);
                e += pair_energy(&k, eo[i] + eo[j], &eps_kept);
            }
            e
        },
        |_, e| e_kept += e,
    );

    // Build the truncated reference: occupied columns unchanged, then rotated
    // virtuals, then zero padding.
    let mut mos = Array2::<f64>::zeros((nbas, c.ncols()));
    mos.slice_mut(s![.., ..nocc_total])
        .assign(&c.slice(s![.., ..nocc_total]));
    let c_new = c_vir.dot(&uw);
    mos.slice_mut(s![.., nocc_total..nocc_total + nv_kept])
        .assign(&c_new);
    let mut new_eps = eps.to_vec();
    for (k, e) in eps_kept.iter().enumerate() {
        new_eps[nocc_total + k] = *e;
    }
    let pad = *eps_kept.last().unwrap_or(&0.0);
    for e in new_eps.iter_mut().skip(nocc_total + nv_kept) {
        *e = pad;
    }
    let mut reference = rhf.clone();
    reference.mos_alpha = mos;
    reference.eps_alpha = new_eps;

    #[cfg(test)]
    let delta = if fault == Fault::FlipDelta {
        e_kept - e_full
    } else {
        e_full - e_kept
    };
    #[cfg(not(test))]
    let delta = e_full - e_kept;
    let mut occupations = occ_asc.clone();
    occupations.reverse();

    Ok(FnoResult {
        reference,
        nv_full: nv,
        nv_kept,
        e_mp2_full: e_full,
        e_mp2_kept: e_kept,
        delta_mp2: delta,
        max_dropped_occupation: max_dropped,
        sum_dropped_occupation: sum_dropped,
        retained_fraction,
        occupations,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ccsd_closed_shell::ccsd_closed_shell;
    use ferric_core::basis;
    use ferric_core::parallel::ParallelContext;
    use ferric_mp2::rimp2::{ri_mp2, RiMp2Config};
    use ferric_scf::rhf::{solve_rhf, RhfConfig};
    use ferric_scf::screening::SchwarzBounds;

    const WATER: &str = "3\nwater\nO 0.000000 0.000000 0.117790\nH 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161\n";

    struct Case {
        mol: Molecule,
        obs: PreparedBasis,
        dfbs: PreparedBasis,
        rhf: ScfResult,
    }

    fn case() -> Case {
        let mol = Molecule::parse_xyz(WATER, 0, 1).unwrap();
        let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
        let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let cfg = RhfConfig::default()
            .with_max_iter(200)
            .with_energy_conv(1e-11)
            .with_density_conv(1e-9);
        let rhf = solve_rhf(&ParallelContext::default(), &mol, &obs, op, &bounds, &cfg).unwrap();
        assert!(rhf.converged);
        Case {
            mol,
            obs,
            dfbs,
            rhf,
        }
    }

    fn cc_cfg() -> CcConfig {
        CcConfig {
            frozen_core: 1,
            max_iter: 200,
            energy_conv: 1e-12,
            ..Default::default()
        }
    }

    fn run(c: &Case, crit: FnoCriterion, fault: Fault) -> FnoResult {
        let cfg = cc_cfg();
        let inputs = Inputs {
            mol: &c.mol,
            obs: &c.obs,
            dfbs: &c.dfbs,
            op: Operator::coulomb(),
            rhf: &c.rhf,
            cfg: &cfg,
        };
        fno_reference_impl(&inputs, &FnoConfig { criterion: crit }, fault).unwrap()
    }

    fn rimp2(c: &Case, rhf: &ScfResult) -> f64 {
        let cfg = RiMp2Config {
            frozen_core: 1,
            ..Default::default()
        };
        ri_mp2(&c.mol, &c.obs, &c.dfbs, Operator::coulomb(), rhf, &cfg)
            .unwrap()
            .mp2_corr
    }

    /// First-order norm of the MP2 wavefunction by a naive loop over explicit
    /// `(ia|jb)` built from the RI factors, as an independent check on the
    /// trace of the density (twice this number).
    fn norm1_naive(c: &Case) -> f64 {
        let (no_t, nmo) = crate::helpers::closed_shell_counts(&c.mol, &c.rhf).unwrap();
        let first = 1;
        let nv = nmo - no_t;
        let eps = c.rhf.eps_r();
        let cm = c.rhf.mos_r();
        let c_occ = cm.slice(s![.., first..no_t]).to_owned();
        let c_vir = cm.slice(s![.., no_t..no_t + nv]).to_owned();
        let op = Operator::coulomb();
        let v2c = ferric_integrals::threeindex::coulomb_metric_2c(op, &c.dfbs).unwrap();
        let vis = ferric_mp2::rimp2::cholesky_inverse_sqrt(&v2c).unwrap();
        let e3 = ferric_integrals::threeindex::eri3_tensor(op, &c.obs, &c.dfbs).unwrap();
        // The dense transform + GEMM, independent of the production DressedRi.
        let b = {
            let mo = ferric_mp2::mo_transform::transform_3center_ov(&e3, &c_occ, &c_vir);
            let (naux, d1, d2) = mo.dim();
            vis.dot(&mo.into_shape_with_order((naux, d1 * d2)).unwrap())
                .into_shape_with_order((naux, d1, d2))
                .unwrap()
        };
        let no = no_t - first;
        let mut n1 = 0.0;
        for i in 0..no {
            for j in 0..no {
                for a in 0..nv {
                    for bb in 0..nv {
                        let k = |x: usize, y: usize| -> f64 {
                            (0..b.shape()[0]).map(|p| b[[p, i, x]] * b[[p, j, y]]).sum()
                        };
                        let d = eps[no_t + a] + eps[no_t + bb] - eps[first + i] - eps[first + j];
                        let (tab, tba) = (-k(a, bb) / d, -k(bb, a) / d);
                        n1 += tab * (2.0 * tab - tba);
                    }
                }
            }
        }
        n1
    }

    /// The anchors every correct FNO result satisfies, as `(name, passed)`.
    fn anchors(c: &Case, r: &FnoResult, truncated: bool) -> Vec<(&'static str, bool)> {
        let mut out = Vec::new();
        let mp2_full = rimp2(c, &c.rhf);
        out.push((
            "e_mp2_full == RI-MP2",
            (r.e_mp2_full - mp2_full).abs() < 1e-9,
        ));
        let mp2_kept = rimp2(c, &r.reference);
        out.push((
            "e_mp2_kept == RI-MP2 on the reference",
            (r.e_mp2_kept - mp2_kept).abs() < 1e-9,
        ));
        out.push(("delta_mp2 <= 0", r.delta_mp2 <= 1e-12));
        out.push((
            "delta_mp2 = full - kept",
            (r.delta_mp2 - (mp2_full - mp2_kept)).abs() < 1e-9,
        ));
        let tr: f64 = r.occupations.iter().sum();
        out.push((
            "trace = 2 <psi1|psi1>",
            (tr - 2.0 * norm1_naive(c)).abs() < 1e-9,
        ));
        if !truncated {
            out.push(("exact limit: delta_mp2 = 0", r.delta_mp2.abs() < 1e-11));
        }
        out
    }

    fn failed(a: &[(&'static str, bool)]) -> Vec<&'static str> {
        a.iter().filter(|x| !x.1).map(|x| x.0).collect()
    }

    #[test]
    fn exact_limit_reproduces_canonical_ccsd_and_mp2() {
        let c = case();
        for crit in [FnoCriterion::Occupation(0.0), FnoCriterion::Retained(1.0)] {
            let r = run(&c, crit, Fault::None);
            assert_eq!(r.nv_kept, r.nv_full);
            let bad = failed(&anchors(&c, &r, false));
            assert!(bad.is_empty(), "{crit:?}: failed anchors {bad:?}");
            let canonical = ccsd_closed_shell(
                &c.mol,
                &c.obs,
                &c.dfbs,
                Operator::coulomb(),
                &c.rhf,
                &cc_cfg(),
            )
            .unwrap();
            let rotated = ccsd_closed_shell(
                &c.mol,
                &c.obs,
                &c.dfbs,
                Operator::coulomb(),
                &r.reference,
                &cc_cfg(),
            )
            .unwrap();
            let d = (canonical.correlation_energy - rotated.correlation_energy).abs();
            assert!(d < 1e-9, "{crit:?}: CCSD differs from canonical by {d:e}");
        }
    }

    #[test]
    fn truncation_anchors_hold() {
        let c = case();
        for crit in [
            FnoCriterion::Retained(0.995),
            FnoCriterion::Occupation(1e-4),
        ] {
            let r = run(&c, crit, Fault::None);
            assert!(r.nv_kept < r.nv_full, "{crit:?} dropped nothing");
            let bad = failed(&anchors(&c, &r, true));
            assert!(bad.is_empty(), "{crit:?}: failed anchors {bad:?}");
            // The ΔMP2-corrected CCSD is closer to canonical CCSD than the
            // uncorrected truncated CCSD, and within a few mHa.
            let canonical = ccsd_closed_shell(
                &c.mol,
                &c.obs,
                &c.dfbs,
                Operator::coulomb(),
                &c.rhf,
                &cc_cfg(),
            )
            .unwrap()
            .correlation_energy;
            let trunc = ccsd_closed_shell(
                &c.mol,
                &c.obs,
                &c.dfbs,
                Operator::coulomb(),
                &r.reference,
                &cc_cfg(),
            )
            .unwrap()
            .correlation_energy;
            let raw = (trunc - canonical).abs();
            let corrected = (trunc + r.delta_mp2 - canonical).abs();
            assert!(
                corrected < raw,
                "{crit:?}: ΔMP2 did not help: {corrected:e} vs {raw:e}"
            );
            assert!(corrected < 3e-3, "{crit:?}: corrected error {corrected:e}");
        }
    }

    #[test]
    fn retained_fraction_and_threshold_select_what_they_say() {
        let c = case();
        let r = run(&c, FnoCriterion::Retained(0.99), Fault::None);
        assert!(r.retained_fraction >= 0.99);
        // Minimality: one fewer orbital would fall below the fraction.
        let total: f64 = r.occupations.iter().sum();
        let one_less: f64 = r.occupations[..r.nv_kept - 1].iter().sum();
        assert!(one_less < 0.99 * total);
        let t = run(&c, FnoCriterion::Occupation(1e-4), Fault::None);
        let kept = r.occupations.iter().filter(|&&n| n >= 1e-4).count();
        assert_eq!(t.nv_kept, kept);
        assert!(t.max_dropped_occupation < 1e-4);
    }

    #[test]
    fn bad_criteria_are_errors() {
        let c = case();
        for crit in [
            FnoCriterion::Occupation(-1.0),
            FnoCriterion::Occupation(f64::NAN),
            FnoCriterion::Retained(0.0),
            FnoCriterion::Retained(1.5),
        ] {
            let r = fno_reference_raw(
                &c.mol,
                &c.obs,
                &c.dfbs,
                Operator::coulomb(),
                &c.rhf,
                &cc_cfg(),
                &FnoConfig { criterion: crit },
            );
            assert!(r.is_err(), "{crit:?} was accepted");
        }
        // A threshold above every occupation would drop every virtual.
        let r = fno_reference_raw(
            &c.mol,
            &c.obs,
            &c.dfbs,
            Operator::coulomb(),
            &c.rhf,
            &cc_cfg(),
            &FnoConfig {
                criterion: FnoCriterion::Occupation(10.0),
            },
        );
        assert!(r.is_err());
    }

    #[test]
    fn open_shell_reference_is_an_error_not_a_panic() {
        let c = case();
        let mut uhf = c.rhf.clone();
        uhf.spin = ferric_scf::result::Spin::Unrestricted;
        let r = fno_reference_raw(
            &c.mol,
            &c.obs,
            &c.dfbs,
            Operator::coulomb(),
            &uhf,
            &cc_cfg(),
            &FnoConfig {
                criterion: FnoCriterion::Retained(0.99),
            },
        );
        let msg = format!("{}", r.expect_err("an open-shell reference was accepted"));
        assert!(msg.contains("restricted"), "{msg}");
    }

    #[test]
    fn memory_budget_is_checked_before_allocation() {
        let c = case();
        let cfg = CcConfig {
            memory_budget_bytes: Some(1024),
            ..cc_cfg()
        };
        let r = fno_reference_raw(
            &c.mol,
            &c.obs,
            &c.dfbs,
            Operator::coulomb(),
            &c.rhf,
            &cfg,
            &FnoConfig {
                criterion: FnoCriterion::Retained(0.99),
            },
        );
        let msg = format!("{}", r.expect_err("a 1 KiB budget was accepted"));
        assert!(msg.contains("FNO") && msg.contains("budget"), "{msg}");
        // The estimate grows with the AO tensor, which dominates small systems.
        let (nbas, naux) = (c.obs.nbasis(), c.dfbs.nbasis());
        assert!(fno_peak_bytes(nbas, naux, 4, 19, 1) >= naux * nbas * nbas * 8);
        // The density and eigensolver phase dominates when the auxiliary
        // basis is tiny: there the matrices alive at the second
        // eigendecomposition alone (seven nv² plus a three-nv² workspace and
        // the dressed factors) take more than 804 kB.
        assert!(fno_peak_bytes(101, 5, 1, 100, 1) >= 10 * 100 * 100 * 8 + 5 * 100 * 8);
        // The default budget admits the water case (the other tests run it).
        assert!(check_fno_memory(nbas, naux, 4, 19, None).is_ok());
    }

    /// The AO phase is the tensor, the dressed block and one MO chunk; no
    /// `naux·no·nbas` half transform of the whole tensor is ever held.
    #[test]
    fn the_ao_phase_charges_what_the_stream_holds() {
        let (nbas, naux, no, nv) = (536usize, 1621usize, 49usize, 468usize);
        let persistent =
            2 * naux * naux + nbas * (no + 2 * nv) + nbas * (no + nv) + 6 * nbas * nbas;
        assert_eq!(
            fno_resident_bytes(nbas, naux, no, nv),
            8 * (persistent + naux * nbas * nbas + (naux + 256) * no * nv)
        );
    }

    /// The admission is a function of the shapes and the budget: the same
    /// verdict and width on pools of 1, 3 and 6 threads, refusing exactly
    /// below the one-worker peak. It used to charge five nv² per rayon worker
    /// in the hard check, so a job admitted at one thread was refused at six.
    #[test]
    fn admission_does_not_read_the_thread_count() {
        let (nbas, naux, no, nv) = (120usize, 400usize, 10usize, 100usize);
        let floor = fno_peak_bytes(nbas, naux, no, nv, 1);
        let per = fno_worker_bytes(nv);
        for (budget, want) in [
            (floor - 1, None),
            (floor, Some(1)),
            (floor + per - 1, Some(1)),
            (floor + 5 * per, Some(6)),
        ] {
            for threads in [1usize, 3, 6] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap();
                let got = pool.install(|| {
                    check_fno_memory(nbas, naux, no, nv, Some(budget))
                        .ok()
                        .map(|w| w.width)
                });
                assert_eq!(got, want, "budget {budget} B on {threads} threads");
            }
        }
        // The width-w plan is the peak at w workers.
        assert_eq!(fno_peak_bytes(nbas, naux, no, nv, 6), floor + 5 * per);
    }

    /// A budget that admits ONE pair-pass worker gives the bits of the
    /// unbudgeted run on a 6-thread pool: the partials are added in
    /// ascending i at any width.
    #[test]
    fn a_one_worker_budget_gives_the_same_bits() {
        let c = case();
        let (nbas, naux) = (c.obs.nbasis(), c.dfbs.nbasis());
        let (no, nv) = (4, nbas - 5);
        let run = |budget: Option<usize>| {
            let cfg = CcConfig {
                memory_budget_bytes: budget,
                ..cc_cfg()
            };
            fno_reference_raw(
                &c.mol,
                &c.obs,
                &c.dfbs,
                Operator::coulomb(),
                &c.rhf,
                &cfg,
                &FnoConfig {
                    criterion: FnoCriterion::Retained(0.99),
                },
            )
            .unwrap()
        };
        let six = rayon::ThreadPoolBuilder::new()
            .num_threads(6)
            .build()
            .unwrap();
        let one_worker = Some(fno_peak_bytes(nbas, naux, no, nv, 1));
        let narrow = six.install(|| run(one_worker));
        let wide = six.install(|| run(None));
        assert_eq!(narrow.e_mp2_full.to_bits(), wide.e_mp2_full.to_bits());
        assert_eq!(narrow.e_mp2_kept.to_bits(), wide.e_mp2_kept.to_bits());
        assert_eq!(narrow.nv_kept, wide.nv_kept);
    }

    /// Mutation tests: each injected fault must fail at least one anchor.
    #[test]
    fn mutations_fail_the_anchors() {
        let c = case();
        let cases = [
            (
                Fault::FlipDelta,
                FnoCriterion::Retained(0.995),
                true,
                "delta_mp2",
            ),
            (
                Fault::SkipSemicanonical,
                FnoCriterion::Occupation(0.0),
                false,
                "exact limit",
            ),
            (
                Fault::DensityWithoutExchange,
                FnoCriterion::Retained(0.995),
                true,
                "trace",
            ),
        ];
        for (fault, crit, truncated, expect) in cases {
            let r = run(&c, crit, fault);
            let bad = failed(&anchors(&c, &r, truncated));
            assert!(
                bad.iter().any(|n| n.contains(expect)),
                "fault went undetected (wanted an anchor containing {expect:?}, got {bad:?})"
            );
        }
        // The unmutated run passes all of them.
        let r = run(&c, FnoCriterion::Retained(0.995), Fault::None);
        assert!(failed(&anchors(&c, &r, true)).is_empty());
    }
}
