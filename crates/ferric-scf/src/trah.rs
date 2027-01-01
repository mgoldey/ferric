//! Trust-region augmented-Hessian (TRAH) SCF.
//!
//! This module supplies the two things ferric's existing second-order SCF
//! machinery did not have:
//!
//! 1. A **level-shifted** augmented-Hessian solve — "shift μ until ‖κ‖ ≤ Δ" —
//!    rather than the componentwise clip that [`crate::rohf_ah`] applies after
//!    the fact (its own doc comment names this as the thing it is *not* doing).
//! 2. A **trust region**: a predicted-vs-actual energy-reduction ratio ρ, a
//!    radius that expands on good steps and contracts on bad ones, and
//!    **rejection** of a step whose actual energy change disagrees with the
//!    quadratic model.
//!
//! # The algorithm
//!
//! Following Helmich-Paris, *A trust-region augmented Hessian implementation
//! for restricted and unrestricted Hartree-Fock and Kohn-Sham methods*,
//! J. Chem. Phys. **154**, 164104 (2021) (arXiv:2012.08306), which combines
//! Bacskay's quadratically-convergent AH-SCF with Fletcher's restricted-step
//! trust region. One TRAH step solves the **level-shifted Newton equations**
//! (their Eq. 8)
//!
//! ```text
//!   (H − μ I) κ = −g ,        μ ≤ λ_min(H)
//! ```
//!
//! where the shift μ is chosen so the step satisfies the trust-region
//! constraint ‖κ‖₂ ≤ Δ. The shift is *not* searched for directly on H.
//! Instead it is read off the **scaled augmented Hessian** (their Eq. 9),
//!
//! ```text
//!   A(α) = ⎡  0      α gᵀ ⎤          ⎡  1   ⎤        ⎡  1   ⎤
//!          ⎣ α g      H   ⎦ ,   A(α) ⎢      ⎥ =  μ   ⎢      ⎥
//!                                     ⎣ κ(α) ⎦        ⎣ κ(α) ⎦
//! ```
//!
//! whose lowest eigenvalue μ **is** the level shift and whose lower block,
//! **divided by α**, is the step:
//!
//! ```text
//!   κ = κ(α) / α          (Eq. 10)
//! ```
//!
//! Expanding the second row, α g + H κ(α) = μ κ(α), and dividing by α gives
//! exactly (H − μ I) κ = −g. Because μ is the lowest eigenvalue of a matrix
//! that borders H, Cauchy interlacing puts μ ≤ λ_min(H), so H − μ I is
//! positive semidefinite **automatically** — the step is a descent direction
//! even when the orbital Hessian is indefinite, with no explicit eigenvalue
//! analysis of H. That is the whole reason to use AH rather than raw Newton on
//! the near-degenerate cases this module targets.
//!
//! α is the control knob. It enters only the off-diagonal border, never H.
//! Raising α drives μ more negative, which makes H − μ I more strongly
//! definite and therefore **shortens** the step: ‖κ(α)/α‖ is monotonically
//! decreasing in α. (Measured on a random indefinite 6×6: ‖κ‖ = 23.7, 1.95,
//! 0.149, 0.0452, 0.0098, 0.0010 at α = 1, 2, 5, 20, 100, 1000, with the
//! level-shifted NR residual at 1e-14 throughout — pinned by
//! `larger_alpha_shortens_the_step_monotonically`.) So enforcing the trust
//! region is a **one-dimensional, monotone, bracketable root-find on α**,
//! which [`crate::trah::solve_trust_region`] performs by bisection on log α over
//! [α_min, α_max] = [1, 1000] (the paper's Table I bracket).
//!
//! # Predicted reduction and the ρ test
//!
//! The quadratic model's predicted energy change is (their Eqs. 18–19)
//!
//! ```text
//!   ΔE_pred = gᵀκ + ½ κᵀHκ  =  ½ ( gᵀκ + μ ‖κ‖² )
//! ```
//!
//! the second form following from substituting Hκ = −g + μκ. The two are
//! algebraically identical but *numerically independent*: the first costs an
//! extra Hessian matvec, the second is free given μ and ‖κ‖ from the
//! eigensolve. [`crate::trah::solve_trust_region`] computes **both** and reports their
//! disagreement in [`crate::trah::TrahStep::predicted_residual`], because that disagreement
//! is a direct, self-checking measure of how well the Davidson solve actually
//! converged the AH eigenproblem — an identity that only holds if the
//! eigenvector really is one. It is the cheapest available anchor on the
//! solver's own arithmetic, and `trah_consistency.rs` asserts on it.
//!
//! The actual change ΔE_act = E(κ) − E(0) is only knowable after the next Fock
//! build, so the caller feeds it back on the following SCF iteration via
//! [`crate::trah::TrahState::assess`], which forms ρ = ΔE_act / ΔE_pred (their Eqs. 16–17;
//! both are signed energy changes, so a good step gives ρ ≈ +1) and applies
//! Fletcher's update:
//!
//! | ρ            | step     | radius     |
//! |--------------|----------|------------|
//! | ρ ≤ 0        | rejected | Δ ← 0.7 Δ  |
//! | 0 < ρ ≤ 0.25 | accepted | Δ ← 0.7 Δ  |
//! | 0.25 < ρ ≤ 0.75 | accepted | unchanged |
//! | ρ > 0.75     | accepted | Δ ← 1.2 Δ  |
//!
//! # Null steps once the gradient has converged
//!
//! TRAH arms when `err_max < trah_trigger`, a bound with no lower limit, so it
//! can be asked to step after the orbital gradient has already converged. The
//! quadratic model then predicts a change below what the energy can resolve,
//! and ρ is floating-point noise over a vanishing denominator. Measured on
//! RKS/PBE water/cc-pVDZ with `FERRIC_SCF_TRACE=1`: |g_ov| = 2.7e-8,
//! predicted = −1.4e-15, actual = +2.7e-9, ρ = −1.9e6. The step is rejected,
//! the orbitals are restored to where they already were, and the next
//! iteration recomputes the identical step, so ρ repeats to the last digit
//! while the radius contracts until [`crate::trah::TrahState::collapsed`] and
//! the run falls back to DIIS (123 iterations / 98 s against DIIS's 69 / 1.5 s).
//!
//! Both SCF loops (`rhf.rs` and `uhf.rs`) decline any step whose |predicted
//! change| is below [`crate::trah::TrahConfig::predicted_min`] (default
//! 1e-12 Ha), count the decline in [`crate::trah::TRAH_NULL_STEPS_DECLINED`],
//! and fall through to DIIS in the same iteration. The DIIS step moves the
//! density and records the real change, so convergence is measured on the
//! next iteration, never declared by the decline itself: a declined step
//! leaves the density where it was, and an iteration that then saw ΔE = 0 and
//! ΔP = 0 would pass the convergence test whatever the orbital gradient
//! (`trah_rks_null_step_is_measured.rs` pins that with `predicted_min` raised
//! to 1e-6, where the declined step is NOT negligible).
//!
//! Each loop's guard is pinned by an iteration bound on a system that cycles
//! without it:
//!
//! - UKS/PBE OH/cc-pVDZ (`trah_converges.rs`, bound 30): without the guard
//!   the identical step (predicted −6.0e-15, actual 0) is rejected 28 times,
//!   74 iterations; with it, 15.
//! - RKS/PBE water/cc-pVDZ at `energy_conv` 1e-10, `density_conv` 1e-8, no
//!   level shift, `trah_trigger` 1e-3 (`trah_rks_null_step.rs`, bound 20):
//!   without the guard the step (|predicted| 5.4e-15) is rejected 24 times,
//!   57 iterations / 99 s; with it, 8 iterations and 1 decline. The same
//!   test pins RHF water/cc-pVDZ (level shift 0.2): 57 against 8.
//!
//! The guard fires on every closed-shell water/cc-pVDZ configuration measured
//! (RKS/PBE, RKS/B3LYP and RHF; `energy_conv` 1e-9 to 1e-12; level shift 0 and
//! 0.2; `trah_trigger` 1e-2 and 1e-3: 48 of 48). Whether a run cycles without
//! it is a different matter: at `density_conv` 1e-7 none does, because the
//! applied null step already meets the density test; at 1e-8 and tighter 18
//! of 36 do, in no monotone pattern (most likely because the outcome turns on
//! the sign of the energy noise the null step produces; inferred, not
//! measured directly). So the closed-shell test also
//! asserts the decline counter, which does not depend on that sign.
//!
//! # EXPERIMENT (2026-09-18): can AURORA's cheap auxiliary curvature replace
//! the exact Hessian matvec? 2026-09-18 measurement (STO-3G aux, archived
//! numbers); the 2026-10-17 re-measurement with an anchor and a rich aux is in
//! the UPDATE below and supersedes the interpretation.
//!
//! TRAH wins iterations everywhere and loses wall time everywhere, because
//! every Davidson iteration of the alpha search costs a full-basis J/K build.
//! AURORA's premise is that curvature does not need the target basis, so its
//! STO-3G auxiliary operator was substituted for
//! [`crate::rhf_newton::hessian_matvec`] behind
//! [`crate::trah::TrahConfig`]'s `aux_curvature`, changing nothing else. The falsification
//! criterion agreed in advance was rho: the trust region only works if the
//! model predicts the real energy change.
//!
//! MEASUREMENT (water/cc-pVDZ RHF, `tests/trah_aux_rho.rs`; the rho series is
//! in SCF-iteration order):
//!
//! ```text
//!   curvature   iters  matvecs   rho series
//!   exact           8      219   [0.9933 0.9928 0.9895]
//!   aux            12      497   [0.8870 0.8210 0.7823 0.7496 0.7309 0.7229 0.7143]
//! ```
//!
//! Both reach the same energy (4.4e-13 Ha apart), so the fixed point is
//! untouched; it is the MODEL that is worse. Two independent things go wrong:
//!
//! 1. **rho is biased, not noisy.** Every auxiliary rho lies below every exact
//!    rho, and the series decreases monotonically. The exact path's own spread
//!    is sd = 0.0017, so the 0.22 mean bias is ~130x the scatter. The sign is
//!    the one the physics predicts: STO-3G has 7 fitting functions for a 24x24
//!    orbital-product space, so the model UNDERSTATES the Coulomb response,
//!    believes the surface is flatter than it is, promises more energy than it
//!    delivers, and lands rho below 1.
//! 2. **The matvec count goes UP, not down** -- 497 versus 219. The cheap
//!    operator does not converge the augmented-Hessian eigenproblem as fast,
//!    so the alpha search spends more Davidson iterations, and TRAH needs more
//!    macro iterations (12 vs 8) on top. Any per-matvec saving is being spent
//!    before it reaches wall time, and the naive "18x-100x cheaper matvec"
//!    sizing does not survive contact with the iteration count. The pattern
//!    holds on every system measured (`matvec_and_iteration_counts`):
//!
//! ```text
//!   system                  it_exact  mv_exact   it_aux   mv_aux   it_DIIS
//!   water/cc-pVDZ RHF              8       219       12      497        12
//!   water/cc-pVDZ B3LYP            7       118       10      190        57
//!   benzene/STO-3G RHF             6       179        9      380        10
//! ```
//!
//!    Auxiliary TRAH needs ~1.5x the macro iterations and ~2x the matvecs of
//!    exact TRAH, consistently. On water/cc-pVDZ RHF it also loses its
//!    iteration advantage over DIIS entirely (12 vs 12).
//!
//! On DFT references the picture is worse and the two risks compound. The
//! auxiliary model carries NO XC curvature (`D_k^xc` is named but never defined
//! in the paper, and the reference implementation omits it -- see
//! [`crate::aurora`]), so on B3LYP (a_x = 0.20, the model IN regime) rho
//! reaches +7620, and on PBE (a_x = 0, the model OUT of regime by AURORA's own
//! [`crate::aurora::MIN_VALIDATED_EXCHANGE_FRACTION`]) it reaches -63.7. Those
//! excursions are NOT purely an auxiliary-curvature artifact: the exact path
//! shows the same failure mode on the same rows (+137.3 on B3LYP, +57.8 on
//! PBE), because a near-converged gradient makes rho a ratio of two vanishing
//! numbers. The auxiliary model makes an existing DFT defect more frequent, it
//! does not create it.
//!
//! VERDICT (2026-09-18, STO-3G aux only; SUPERSEDED in part by the UPDATE below): a bare
//! auxiliary-curvature substitution does not pay for itself. AURORA's
//! transported L-BFGS mismatch correction is LOAD-BEARING -- it exists exactly
//! to absorb the bias measured above -- and wiring it into a trust region means
//! reconciling two different step-length controls (L-BFGS history versus the
//! alpha/level-shift search), which is a redesign, not a substitution. The flag
//! is retained, defaulting off, so the measurement is reproducible.
//!
//! UPDATE (2026-10-17, issue #279; the interpretation is PROVISIONAL).
//!
//! MEASUREMENT 1, anchor (`tests/trah_aux_response_anchor.rs`, water/cc-pVDZ
//! RHF, worst of 3 random kappa, error of the aux operator relative to the norm
//! of the exact two-electron part of H*kappa):
//!
//! ```text
//!   aux                    canonical point   non-canonical (|k|max 0.1)
//!   def2-universal-jkfit        2.1e-3            2.5e-3   (vs exact + FULL gap)
//!   cc-pvdz-ri                  1.3e-3             -
//!   sto-3g                      0.26               -
//! ```
//!
//! The total-matvec error (gap term included) is 1.4e-4 / 7.5e-5 at the
//! canonical point; the 2e-part figure is the stricter one. Note the 2e-part
//! error is ~2e-3, about 10x the ~1e-4 the issue guessed; the guess was for the
//! total. Mutants (K dropped, one exchange contraction dropped, exchange term 2
//! replaced by term 1) all fail the anchor (`scripts/queue/trah_aux_mutations.sh`).
//!
//! CONFOUND found in review: `rhf_newton::hessian_matvec` uses the DIAGONAL gap
//! `(F_aa - F_ii) k`, the aux operator the FULL `F_vv K - K F_oo`. They agree
//! only at canonical orbitals; at a point rotated by |k|max 0.1 they differ by
//! 0.53 of the 2e response norm (aux vs diagonal-gap matvec: 0.53; aux vs
//! full-gap exact: 2.5e-3). The control arm `TrahConfig::exact_full_gap` (exact
//! 2e response + full gap) separates the two effects.
//!
//! MEASUREMENT 2 (`trah_aux_rho.rs::rho_vs_aux_basis_table`; 3 repeats per row
//! were run and are bit-identical -- the runs are deterministic, so the repeats
//! carry no scatter information). Columns: SCF iterations / TRAH matvecs, then
//! the rho series.
//!
//! ```text
//!   system       curvature            it/mv     rho series
//!   water RHF    exact (diag gap)     8/219     .993 .993 1.031
//!   water RHF    exact + full gap     7/170     .999 1.000
//!   water RHF    aux sto-3g          14/620     .887 .821 .782 .750 .731 .725 .718
//!   water RHF    aux cc-pvdz-ri       7/170     .999 1.000
//!   water RHF    aux def2-univ-jkfit  7/170     .999 1.000
//!   water B3LYP  exact (diag gap)     8/157     1.000 .997
//!   water B3LYP  exact + full gap     7/119     1.000 .997
//!   water B3LYP  aux sto-3g          11/268     1.033 .985 .895 .846
//!   water B3LYP  aux cc-pvdz-ri      11/293     1.062 1.077 1.099 1.119
//!   water B3LYP  aux def2-univ-jkfit 11/293     1.062 1.077 1.099 1.121
//!   benzene/STO-3G RHF exact (diag)   8/351     1.000
//!   benzene/STO-3G RHF exact+fullgap  6/178     1.000
//!   benzene/STO-3G RHF aux sto-3g     9/470     .994 .927 .938
//!   benzene/STO-3G RHF aux cc-pvdz-ri 6/178     1.000
//!   benzene/STO-3G RHF aux def2-univ  6/178     1.000
//! ```
//!
//! All arms converge to the same energy. The 2026-09-18 numbers (sto-3g water
//! 12/497) differ from the sto-3g row here (14/620) because main's TRAH has
//! changed since the archive branch.
//!
//! INTERPRETATION (provisional). (a) Once the full-gap exact control is in, a
//! rich aux does NOT beat exact TRAH: it ties it (identical iterations,
//! matvecs and rho to the printed digits on RHF). The earlier "matches or beats
//! exact" was the diagonal-vs-full gap difference, not AURORA. (b) The response
//! construction is correct at the density-fitting level, and the STO-3G rho bias
//! tracks aux size (sto-3g .72-.89, rich ~1.00). (c) Side observation, outside
//! this issue: on these three systems the full-gap exact matvec is cheaper than
//! `hessian_matvec`'s diagonal gap (219->170, 157->119, 351->178 matvecs) once
//! TRAH has taken Cayley steps; not pursued. (d) B3LYP with a rich aux is NOT
//! rescued (11/293, rho 1.06-1.12, versus 7/119 exact). The aux model carries
//! no XC curvature; that this explains the B3LYP rho is UNTESTED. The cost
//! question (rich-aux matvec vs J/K build) was not measured.
//!
//! UPDATE 2 (2026-10-17, issue #279 closing pass; PROVISIONAL).
//!
//! MEASUREMENT 3, aux-enrichment ladder (`tests/trah_aux_response_anchor.rs::
//! aux_error_falls_with_aux_enrichment_to_a_derived_floor`). There is no exact-B
//! route to a full-rank limit (the aux tensor is a fit by construction), so the
//! full-rank anchor is a CONVERGENCE one. 2e-part relative error of the aux
//! operator against the full-gap exact matvec, worst of 3 random kappa:
//!
//! ```text
//!   aux                   canonical    rot 0.1
//!   sto-3g                 0.26          -        (negative control)
//!   def2-universal-jkfit   2.1e-3       2.5e-3
//!   cc-pvtz-jkfit          5.2e-4       8.2e-4
//!   cc-pvqz-jkfit          2.3e-4       2.7e-4
//! ```
//!
//! Monotone along the family; floor bar 5e-4 (about 2x the worst qz value). A
//! construction defect is aux-independent, so it would set a floor the
//! enrichment cannot go under; the test resolves defects >= ~5e-4 of the 2e
//! response (a 0.5% Coulomb-prefactor mutant is caught) and says nothing about
//! smaller ones. Whether the qz error keeps falling toward zero is NOT shown
//! (three points).
//!
//! MEASUREMENT 4, step-level anchor
//! (`aux_trah_step_matches_full_gap_exact_step_off_canonical`): one TRAH step
//! each way from a point rotated by |kappa|max 0.1, radius 0.3, the aux model
//! built at the canonical orbitals and refreshed by the step. kappa relative
//! difference 1.5e-4, predicted-energy difference 1.1e-5. Mutants: `f_oo` read
//! from the virtual block 0.55, `refresh_orbitals` removed 0.10; bar 2e-3. This
//! closes the two survivors of the earlier mutation ledger (10 of 12 were
//! caught in the PR #458 run; these two now are too; the ledger script has 13
//! mutants and only these two plus the 8.04 one were rerun on this branch).
//!
//! PRE-REGISTRATION NOTE. The criterion registered in #279 before the run was
//! "rich-aux rho ~ exact rho (~0.99) => construction correct; rho still << 1 =>
//! construction bug". As written it PASSES: rich-aux rho is .999/1.000 against
//! the diagonal-gap exact .993/.993/1.031. What was NOT pre-registered is the
//! performance claim, first stated as "a rich aux matches or beats exact TRAH".
//! Review then found the exact matvec used only the diagonal Fock gap; once the
//! full-gap control arm was added the claim became "a rich aux TIES full-gap
//! exact TRAH and does not beat it". That reframing was made after seeing the
//! data (a post-hoc hypothesis), so it is supported by the control arm but was
//! not predicted. Separately, B3LYP rho 1.06-1.12 falls outside BOTH
//! pre-registered branches (it is neither ~0.99 nor << 1), so the registered
//! criterion is silent there.
//!
//! INDEPENDENT CHECK of the fitting error (PySCF DF-JK response, same dressed
//! construction, water/cc-pVDZ, worst of 3 random kappa; ferric in brackets):
//! def2-universal-jkfit 1.9e-3 [2.1e-3], cc-pvtz-jkfit 7.0e-4 [5.2e-4],
//! cc-pvqz-jkfit 3.6e-4 [2.3e-4], sto-3g 0.24 [0.26]. ferric's qz error is below
//! the independent DF error, which bounds an aux-independent construction defect
//! at about 2e-4 of the 2e response. NOTE: #279 asked for the full-rank limit
//! "to near machine precision". That criterion is NOT MET; it is REPLACED by
//! this convergence bound.
//!
//! STILL OPEN: the B3LYP shortfall (aux model has no XC curvature) is
//! untested; the cost of a rich-aux matvec against a J/K build is unmeasured
//! (counts only); the 3 repeats are bit-identical so there is no scatter
//! estimate.
//!
//! # Scope
//!
//! The solver here is deliberately method-agnostic: it works on a flat
//! coordinate vector with a caller-supplied matvec and preconditioner
//! diagonal, so RHF/RKS ([`crate::rhf_newton`]) and UHF/UKS
//! ([`crate::uhf_newton`]) reuse their **existing, FD-validated** Hessian
//! matvecs unchanged. Nothing in this module knows about spin, XC or basis
//! functions.

use crate::stability::{davidson_lowest_to_tolerance, StabilityConfig};
use ferric_core::FerricError;
use ferric_solve::space::{Dense, VectorSpace};
use ferric_solve::{pcg, positive, Halt, LinearOutcome, Residual, Rules};

/// Count of TRAH steps actually applied to orbitals, process-wide.
///
/// # Why an engagement counter exists
///
/// "Is TRAH off?" cannot be answered from converged energies alone. On an easy
/// system (water/cc-pVDZ RHF) the TRAH path converges quadratically to the SAME
/// stationary point as DIIS and the final energy is bit-identical either way —
/// measured, not assumed: a deliberate mutation that armed TRAH from a merely
/// *present* `TrahConfig` left every energy bit-identical and SURVIVED an
/// energy-only bit-identity test, while the trace showed 8 TRAH steps had run.
///
/// An energy comparison therefore proves the ANSWER is unchanged, not that the
/// code path was unused. This counter makes the path itself observable, so
/// `tests/trah_off_is_bit_identical.rs` can assert the strictly stronger claim
/// "the branch never executed" and a mutation to the gate is genuinely
/// detectable. Counters follow `crate::rohf::GGA_FXC_KERNEL_BUILDS`.
pub static TRAH_STEPS_TAKEN: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Count of TRAH steps REJECTED by the ρ test, process-wide. Lets a test prove
/// rejection is reachable on a real system rather than only in unit arithmetic.
pub static TRAH_STEPS_REJECTED: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Count of TRAH step predictions DISCARDED UNSCORED because the next
/// iteration handed control back to DIIS, process-wide. Each one is a step
/// whose ρ was never formed. The hand-off this counts is how tail-mode TRAH
/// cycled on N2/cc-pVDZ: a hard-case escape raised err_max above the trigger,
/// DIIS took the next iteration with a saddle-region history and walked back
/// into the saddle, TRAH re-armed, escaped again -- until max_iter.
pub static TRAH_PREDICTIONS_DISCARDED: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Count of TRAH steps DECLINED by the null-step guard
/// ([`TrahConfig::predicted_min`]), process-wide. Each one is an iteration on
/// which the armed loop computed a step, found |predicted| below the bound,
/// and did not apply it; both the RHF/RKS and the UHF/UKS loops then fall
/// through to DIIS in the same iteration. It makes the
/// guard's branch observable: an iteration count alone cannot tell "the guard
/// fired and helped" from "the guard was never reached".
pub static TRAH_NULL_STEPS_DECLINED: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Record that the null-step guard declined a step. Called from the SCF loops.
pub fn note_trah_null_step_declined() {
    TRAH_NULL_STEPS_DECLINED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Count of iterations handed to DIIS (or Newton) right after a TRAH
/// REJECTION (radius not collapsed), process-wide -- whether TRAH did not run
/// at all or ran and declined its step under `predicted_min`. A rejection
/// consumes the pending prediction, so "armed while a step is pending" did not
/// cover the restored point; with err_max above the trigger there, DIIS took
/// the next iteration and -- on CoH/def2-SVP UHF -- extrapolated from its
/// saddle-region history straight back to the saddle, discarding a 100 mHa
/// escape. With the `trah_engaged` latch the not-run route is closed; the
/// decline route stays open on purpose (a model gain below `predicted_min` at
/// the restored point means nothing is left to gain, and DIIS then measures
/// convergence), so a nonzero count means either a latch regression or a
/// decline right after a rejection. `tests/trah_hard_case.rs` pins zero on
/// systems where every rejection is followed by a real step (traced).
pub static TRAH_HANDOFFS_AFTER_REJECTION: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Record a hand-off to DIIS on the iteration after a TRAH rejection.
pub fn note_trah_handoff_after_rejection() {
    TRAH_HANDOFFS_AFTER_REJECTION.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Arming-gate bookkeeping for the `trah_engaged` latch, shared by the RHF/RKS
/// and UHF/UKS loops (kept here so the loop bodies gain no branches).
///
/// Call once per iteration, right after `runs` (armed AND radius not
/// collapsed) is decided. When TRAH does not run this iteration the latch is
/// released. `last_rejected` is consumed and RETURNED: whether this iteration
/// follows a rejection is only half the hand-off question, because TRAH can
/// still run here and then decline its step under `predicted_min`, which
/// falls through to DIIS too. The caller passes the returned flag to
/// [`note_handoff_if_after_rejection`] at the point the loop actually leaves
/// TRAH, so both routes to DIIS are counted.
pub(crate) fn settle_engaged_latch(
    engaged: &mut bool,
    last_rejected: &mut bool,
    runs: bool,
) -> bool {
    if !runs {
        *engaged = false;
    }
    std::mem::take(last_rejected)
}

/// Call at the loop's real TRAH-to-DIIS transition (after the
/// `if trah_took_step { continue; }`): this iteration is being handed to
/// Newton/DIIS. If it is the iteration right after a rejection and the radius
/// has not collapsed (a collapse is a legitimate hand-off), count it in
/// [`TRAH_HANDOFFS_AFTER_REJECTION`].
pub(crate) fn note_handoff_if_after_rejection(after_rejection: bool, collapsed: bool) {
    if after_rejection && !collapsed {
        note_trah_handoff_after_rejection();
    }
}

/// Record that a pending TRAH prediction was dropped at a hand-off to DIIS.
pub fn note_trah_prediction_discarded() {
    TRAH_PREDICTIONS_DISCARDED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Record that a TRAH step was applied. Called from the SCF loops.
pub fn note_trah_step() {
    TRAH_STEPS_TAKEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Record that a TRAH step was rejected by the ρ test.
pub fn note_trah_rejection() {
    TRAH_STEPS_REJECTED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Most recent ρ formed on a closed-shell (RHF/RKS) TRAH step, as raw f64 bits
/// (`f64::NAN` bits = none yet). Stored as bits so it can live in an atomic.
static LAST_RHO_RHF: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Most recent ρ formed on an open-shell (UHF/UKS) TRAH step. See
/// [`LAST_RHO_RHF`].
static LAST_RHO_UHF: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Every ρ formed on a closed-shell TRAH step since the last
/// [`reset_rho_log`], in order.
///
/// [`last_rho_rhf`] keeps only the most recent value, which is enough to catch
/// a scale error but NOT enough to answer "is ρ near 1?" -- that is a question
/// about a DISTRIBUTION. A single ρ cannot distinguish a model that is right on
/// average from one that alternates wildly, and it cannot show the repeated
/// constant that is this module's documented fingerprint of arithmetic rather
/// than measurement (see the `predicted_min` history above). So the whole
/// series is recorded.
static RHO_LOG_RHF: std::sync::Mutex<Vec<f64>> = std::sync::Mutex::new(Vec::new());

/// Clear the ρ log and start recording afresh. Tests that read the log must
/// serialize, since it is process-global.
pub fn reset_rho_log() {
    if let Ok(mut v) = RHO_LOG_RHF.lock() {
        v.clear();
    }
}

/// Every closed-shell ρ recorded since [`reset_rho_log`].
pub fn rho_log_rhf() -> Vec<f64> {
    RHO_LOG_RHF.lock().map(|v| v.clone()).unwrap_or_default()
}

/// Publish the ρ just formed on a closed-shell step.
pub fn note_rho_rhf(rho: f64) {
    LAST_RHO_RHF.store(rho.to_bits(), std::sync::atomic::Ordering::Relaxed);
}

/// Append `rho` to the series read by [`rho_log_rhf`]. Called alongside
/// [`note_rho_rhf`] on every closed-shell step.
pub fn log_rho_rhf(rho: f64) {
    if let Ok(mut v) = RHO_LOG_RHF.lock() {
        v.push(rho);
    }
}

/// Publish the ρ just formed on an open-shell step.
pub fn note_rho_uhf(rho: f64) {
    LAST_RHO_UHF.store(rho.to_bits(), std::sync::atomic::Ordering::Relaxed);
}

/// The last ρ formed on a closed-shell TRAH step, if any.
///
/// Exposed so a test can assert on ρ ITSELF rather than on a downstream
/// consequence of it. ρ is the trust region's central quantity and a scale
/// error in it is invisible in a converged energy — see
/// `RHF_ENERGY_SCALE` for the 4× bug this observable was added to catch.
pub fn last_rho_rhf() -> Option<f64> {
    let v = f64::from_bits(LAST_RHO_RHF.load(std::sync::atomic::Ordering::Relaxed));
    (v != 0.0 && v.is_finite()).then_some(v)
}
/// The last ρ formed on an open-shell TRAH step, if any. See
/// [`last_rho_rhf`].
pub fn last_rho_uhf() -> Option<f64> {
    let v = f64::from_bits(LAST_RHO_UHF.load(std::sync::atomic::Ordering::Relaxed));
    (v != 0.0 && v.is_finite()).then_some(v)
}

/// Smallest AH scale factor — the unscaled augmented Hessian, longest step.
/// Helmich-Paris Table I: α_min = 1.
const ALPHA_MIN: f64 = 1.0;
/// Largest AH scale factor. Helmich-Paris Table I: α_max = 1000.
const ALPHA_MAX: f64 = 1000.0;

/// Trust-region control parameters.
///
/// Defaults follow Helmich-Paris (arXiv:2012.08306) Table I and its Fletcher
/// update rules. κ is a dimensionless orbital-rotation angle, so a radius of
/// ~0.4 rad (the paper's initial value) is already a large step.
///
/// Note the contraction/expansion factors are **deliberately gentler** than
/// textbook trust-region values (Nocedal & Wright use 0.25 / 2.0): each macro
/// iteration costs a full set of Fock builds, so a slowly-breathing radius
/// avoids both violent collapse and overshoot.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrahConfig {
    /// Initial trust radius ‖κ‖₂ in radians. Default 0.4 (paper Table I).
    pub radius0: f64,
    /// Smallest radius before the trust region is declared collapsed and the
    /// caller falls back to DIIS. Default 1e-4.
    ///
    /// The paper publishes **no** h_min (Table I bounds α but not h); without
    /// a floor, repeated 0.7× contractions underflow into a stalled state
    /// taking vanishing steps forever. This floor is ferric's addition and is
    /// the reason [`crate::trah::TrahState::collapsed`] exists.
    pub radius_min: f64,
    /// Largest radius the expansion rule may reach. Default 2.0. Also not in
    /// the paper; it bounds unlimited 1.2× growth once the constraint goes
    /// inactive.
    pub radius_max: f64,
    /// Smallest |predicted energy change| worth stepping for. Default 1e-12 Ha.
    ///
    /// # Why this exists (the RKS null-step cycle)
    ///
    /// TRAH's arming condition is `err_max < trah_trigger` -- an UPPER bound
    /// with no lower one. Once the orbital gradient is converged there is
    /// nothing left to optimize, but TRAH kept stepping anyway. Traced on
    /// RKS/PBE water/cc-pVDZ:
    ///
    /// ```text
    ///   |g_ov| = 2.716839e-8     the gradient is ALREADY converged
    ///   pred   = -1.402617e-15   the model predicts essentially nothing
    ///   actual = +2.698314e-9    the energy moves by numerical noise
    ///   rho    = -1.9e6          noise divided by ~zero
    /// ```
    ///
    /// ρ is then meaningless: it is floating-point noise over a
    /// vanishing denominator, so it is hugely negative, the step is rejected,
    /// the orbitals are restored to the point they never really left, and the
    /// next iteration recomputes the IDENTICAL step. Every cycle reproduces ρ
    /// to the last digit -- a fingerprint of arithmetic, not of measurement --
    /// burning two Fock builds per iteration until the radius floor collapses
    /// and the run falls back to DIIS. That cost 123 iterations / 98 s versus
    /// DIIS's 69 / 1.5 s. The ρ bookkeeping itself is correct; the defect is
    /// stepping at all when the predicted gain is below what the energy can
    /// resolve. Both the closed- and open-shell loops apply this bound.
    ///
    /// 1e-12 Ha sits well above f64 noise on a total energy of order 1e2 Ha
    /// (~1e-14 relative) and far below any convergence threshold anyone would
    /// set, so it only ever fires when the step is genuinely pointless.
    pub predicted_min: f64,
    /// ρ at or below this ⇒ the step is **rejected**. Default 0.0 (the paper
    /// rejects ρ < 0; ferric also rejects ρ = 0, a step that bought nothing).
    pub rho_reject: f64,
    /// ρ at or below this (but above `rho_reject`) ⇒ accept but contract.
    /// Default 0.25 (paper).
    pub rho_poor: f64,
    /// ρ above this ⇒ accept and expand. Default 0.75 (paper).
    pub rho_good: f64,
    /// Radius contraction factor. Default 0.7 (paper / Fletcher).
    pub shrink: f64,
    /// Radius expansion factor. Default 1.2 (paper / Fletcher).
    pub grow: f64,
    /// Convergence tolerance for the Davidson solve of the augmented matrix.
    pub davidson_conv: f64,
    /// Maximum Davidson subspace size.
    pub davidson_max_vecs: usize,
    /// Maximum augmented-Hessian eigensolves spent on the α search.
    pub max_shift_iter: usize,
    /// Relative tolerance on ‖κ‖ vs Δ for the α bisection. Default 5e-2. The
    /// trust radius is itself a heuristic, so landing within a few percent of
    /// the boundary is ample and saves Davidson solves.
    pub step_tol: f64,
    /// **EXPERIMENTAL.** Take the Hessian matvec from AURORA's auxiliary
    /// curvature model (basis `RhfConfig::aurora.auxbasis`, default STO-3G)
    /// instead of the exact full-basis [`crate::rhf_newton::hessian_matvec`].
    /// Default `false`, which leaves the exact path bit-identical
    /// (`tests/trah_aux_curvature.rs::trah_aux_off_is_bit_identical`).
    ///
    /// # What this is testing
    ///
    /// TRAH wins iterations everywhere and loses wall time everywhere because
    /// every Davidson iteration of the α search costs a FULL-BASIS J/K build.
    /// AURORA's premise is that curvature does not need the target basis. If
    /// that holds here, the matvec gets ~18-100x cheaper and TRAH's iteration
    /// win survives into wall time.
    ///
    /// The criterion is ρ. The trust region only works if the model predicts
    /// the real energy change, so ρ must stay near 1. See
    /// [`crate::trah::rhf_trah_step_aux`] for the measured behaviour.
    ///
    /// Closed-shell (RHF/RKS) only — [`crate::trah::uhf_trah_step`] ignores it,
    /// because AURORA implements no open-shell tangent blocks.
    pub aux_curvature: bool,
    /// **RESEARCH CONTROL (#279), default `false`.** Add the off-diagonal part
    /// of the one-electron Fock-gap term to the exact matvec:
    /// `F_vv K - K F_oo` instead of `rhf_newton::hessian_matvec`'s diagonal
    /// `(F_aa - F_ii) K`. The two agree only at canonical orbitals; after a
    /// Cayley step they differ. The auxiliary operator uses the FULL blocks, so
    /// this arm isolates the 2e (density-fitting) difference from that
    /// one-electron difference. Closed-shell only; ignored by the aux path.
    pub exact_full_gap: bool,
}

impl Default for TrahConfig {
    fn default() -> Self {
        Self {
            radius0: 0.4,
            predicted_min: 1e-12,
            radius_min: 1e-4,
            radius_max: 2.0,
            rho_reject: 0.0,
            rho_poor: 0.25,
            rho_good: 0.75,
            shrink: 0.7,
            grow: 1.2,
            davidson_conv: 1e-7,
            davidson_max_vecs: 50,
            max_shift_iter: 20,
            step_tol: 5e-2,
            aux_curvature: false,
            exact_full_gap: false,
        }
    }
}

/// The outcome of one level-shifted augmented-Hessian solve.
#[derive(Debug, Clone)]
pub struct TrahStep {
    /// The rotation κ = κ(α)/α, flattened in the caller's packing order.
    pub kappa: Vec<f64>,
    /// ‖κ‖₂.
    pub norm: f64,
    /// The level shift μ (the AH lowest eigenvalue), ≤ λ_min(H).
    pub level_shift: f64,
    /// The AH scale factor α actually used.
    pub alpha: f64,
    /// Predicted energy change ΔE_pred = gᵀκ + ½κᵀHκ (Eq. 18). Negative for a
    /// descent step.
    pub predicted: f64,
    /// The same quantity via the free identity ½(gᵀκ + μ‖κ‖²) (Eq. 19).
    pub predicted_cheap: f64,
    /// |Eq.18 − Eq.19| / max(|Eq.18|, tiny) — a self-check on the AH solve.
    /// Large values mean Davidson did not actually converge the eigenpair.
    pub predicted_residual: f64,
    /// Whether the step sits on the trust-region boundary (‖κ‖ ≈ Δ).
    pub on_boundary: bool,
    /// Number of augmented-Hessian eigensolves spent on the α search.
    pub shift_iterations: usize,
}

/// Solve the level-shifted augmented-Hessian equations subject to ‖κ‖₂ ≤ Δ.
///
/// `g` is the orbital gradient (flat). `matvec` applies the orbital Hessian H
/// to a flat vector. `diag` is a Hessian-diagonal approximation used **only**
/// as the Davidson preconditioner (typically the orbital-energy gaps).
///
/// # The α search
///
/// ‖κ(α)/α‖ decreases monotonically in α, so:
/// - α = α_min = 1 (the unscaled AH problem) is tried first. If ‖κ‖ ≤ Δ the
///   constraint is inactive — this is the plain AH/Newton step and no search
///   is needed. The paper notes this is the usual case after the first few
///   macro iterations.
/// - Otherwise α is grown geometrically until the step is feasible, then
///   bisected on log α until ‖κ‖ lands within `step_tol` of Δ.
///
/// If the step is still infeasible at α_max the result is scaled down to the
/// radius, so the returned step **always** satisfies ‖κ‖ ≤ Δ.
pub fn solve_trust_region<F>(
    g: &[f64],
    matvec: &F,
    diag: &[f64],
    radius: f64,
    cfg: &TrahConfig,
) -> Result<TrahStep, FerricError>
where
    F: Fn(&[f64]) -> Result<Vec<f64>, FerricError>,
{
    let n = g.len();
    if n == 0 {
        return Err(FerricError::General(
            "TRAH: empty orbital-rotation space".to_string(),
        ));
    }
    if diag.len() != n {
        return Err(FerricError::General(format!(
            "TRAH: preconditioner diagonal has length {} but the gradient has length {n}",
            diag.len()
        )));
    }
    if !(radius > 0.0) {
        return Err(FerricError::General(format!(
            "TRAH: trust radius must be positive, got {radius}"
        )));
    }

    let mut step = constrained_step(g, matvec as &DynMatvec, diag, radius, cfg, 0)?;
    step.on_boundary = step.norm >= radius * (1.0 - cfg.step_tol);

    // Predicted reduction, BOTH ways (Helmich-Paris Eqs. 18 and 19). They are
    // algebraically identical given an exact AH eigenpair, so their difference
    // measures how well Davidson actually converged — see the module docs.
    // In the hard case (H − μI)κ = −g still holds with μ = λ_min, so the
    // identity — and therefore this self-check — carries over unchanged.
    let hk = matvec(&step.kappa)?;
    let gk: f64 = g.iter().zip(step.kappa.iter()).map(|(a, b)| a * b).sum();
    let khk: f64 = step.kappa.iter().zip(hk.iter()).map(|(a, b)| a * b).sum();
    step.predicted = gk + 0.5 * khk;
    step.predicted_cheap = 0.5 * (gk + step.level_shift * step.norm * step.norm);
    let scale = step.predicted.abs().max(1e-300);
    step.predicted_residual = (step.predicted - step.predicted_cheap).abs() / scale;

    Ok(step)
}

/// A Hessian matvec behind a trait object. The hard case recurses with a
/// deflated matvec wrapping the caller's, so a generic parameter would
/// monomorphize without end.
type DynMatvec<'a> = dyn Fn(&[f64]) -> Result<Vec<f64>, FerricError> + 'a;

/// Two Hessian eigenvalues closer than this (Ha) are treated as degenerate: a
/// deflated step whose shift sits within it of λ_min is an admissible hard-case
/// step along the degenerate partner. Davidson resolves eigenvalues to ~1e-9.
const DEGENERACY_TOL: f64 = 1e-6;

/// Deepest nesting of hard-case deflations before giving up. Each level
/// removes one negative mode orthogonal to g; a degenerate pair (the π-type
/// instabilities of C2/N2) needs two.
const MAX_HARD_CASE_DEPTH: usize = 4;

/// The trust-region step itself (no predicted-energy bookkeeping), with the
/// hard case handled. `depth` counts nested deflations.
fn constrained_step(
    g: &[f64],
    matvec: &DynMatvec,
    diag: &[f64],
    radius: f64,
    cfg: &TrahConfig,
    depth: usize,
) -> Result<TrahStep, FerricError> {
    // α = α_min first: the plain (unscaled) augmented-Hessian step.
    let mut best = match ah_solve_classified(g, matvec, diag, ALPHA_MIN, cfg)? {
        AhRoot::Regular(s) => s,
        AhRoot::Hard { lambda, v } => {
            return hard_case_step(g, matvec, diag, radius, cfg, depth, lambda, &v);
        }
    };
    let mut n_solves = 1usize;

    if best.norm > radius {
        // Bracket: grow α until the step is feasible. Larger α ⇒ more negative
        // μ ⇒ a harder level shift ⇒ a shorter step.
        let mut lo = ALPHA_MIN; // infeasible (‖κ‖ > Δ)
        let mut hi = ALPHA_MIN;
        let mut feasible: Option<TrahStep> = None;
        while hi < ALPHA_MAX && n_solves < cfg.max_shift_iter {
            hi = (hi * 8.0).min(ALPHA_MAX);
            // At α > α_min the g-coupled root only moves further down, so a
            // hard root cannot become lowest here; classify anyway and treat
            // one as "needs the hard-case step" rather than erroring.
            let cand = match ah_solve_classified(g, matvec, diag, hi, cfg)? {
                AhRoot::Regular(c) => c,
                AhRoot::Hard { lambda, v } => {
                    return hard_case_step(g, matvec, diag, radius, cfg, depth, lambda, &v);
                }
            };
            n_solves += 1;
            if cand.norm <= radius {
                feasible = Some(cand);
                break;
            }
            lo = hi;
        }

        match feasible {
            None => {
                // Still infeasible at α_max: clamp to the radius so the caller
                // always gets a step inside the region. The paper's "smallest
                // deviation" wording implies the same clamp.
                let s = radius / best.norm;
                for v in best.kappa.iter_mut() {
                    *v *= s;
                }
                best.norm = radius;
            }
            Some(mut feas) => {
                // Bisect on log α between the infeasible `lo` and feasible `hi`.
                let mut lo_a = lo;
                let mut hi_a = hi;
                while n_solves < cfg.max_shift_iter {
                    // Close enough to the boundary from the inside: done.
                    if feas.norm >= radius * (1.0 - cfg.step_tol) {
                        break;
                    }
                    if !(hi_a > lo_a * (1.0 + 1e-9)) {
                        break;
                    }
                    let mid = (0.5 * (lo_a.ln() + hi_a.ln())).exp();
                    let cand = match ah_solve_classified(g, matvec, diag, mid, cfg)? {
                        AhRoot::Regular(c) => c,
                        AhRoot::Hard { lambda, v } => {
                            return hard_case_step(g, matvec, diag, radius, cfg, depth, lambda, &v);
                        }
                    };
                    n_solves += 1;
                    if cand.norm <= radius {
                        feas = cand;
                        hi_a = mid;
                    } else {
                        lo_a = mid;
                    }
                }
                best = feas;
            }
        }
    }

    best.shift_iterations = n_solves;
    Ok(best)
}

/// The trust-region step in the **hard case** (Moré & Sorensen 1983): the
/// lowest augmented-Hessian root is (0, v) — v the eigenvector of the most
/// negative Hessian eigenvalue λ, with g·v = 0 — so the AH ansatz has no
/// leading entry to divide by.
///
/// In SCF this is not a numerical accident: it is EXACT whenever the
/// instability breaks a symmetry the density still has. The gradient of a
/// symmetric density is totally symmetric; a symmetry-breaking negative mode
/// is not; so g·v = 0 identically from the first iteration (measured on C2 and
/// stretched N2: g·v/|g| ~ 1e-16 with |g| = 0.03-0.2). Erroring here made TRAH
/// fail on exactly the saddles a trust-region method is supposed to escape.
///
/// With g ⟂ v the TR solution is decided by κ_h = −(H − λI)⁺ g, the step at
/// the boundary of the admissible shifts μ ≤ λ:
///   * ‖κ_h‖ ≥ Δ: the solution has μ < λ and NO v component. It is the
///     ordinary AH step of the v-deflated Hessian H + c·vvᵀ (v moved out of
///     the way), whose lowest g-coupled root is then lowest overall.
///   * ‖κ_h‖ < Δ: μ = λ and κ = κ_h + τ v with τ = √(Δ² − ‖κ_h‖²). The τ v
///     part is the symmetry-breaking move; the model credits it ½ λ τ² < 0.
///
/// ‖κ(μ)‖ is monotone in μ, so the two cases are told apart WITHOUT forming
/// κ_h: the deflated step's own shift is ≤ λ exactly in the first case. The
/// code therefore takes the deflated step first and runs CG only in the
/// second.
#[allow(clippy::too_many_arguments)]
fn hard_case_step(
    g: &[f64],
    matvec: &DynMatvec,
    diag: &[f64],
    radius: f64,
    cfg: &TrahConfig,
    depth: usize,
    lambda: f64,
    v: &[f64],
) -> Result<TrahStep, FerricError> {
    if depth >= MAX_HARD_CASE_DEPTH {
        return Err(FerricError::General(format!(
            "TRAH: {MAX_HARD_CASE_DEPTH} nested hard-case deflations (negative Hessian modes \
             orthogonal to the gradient) without reaching a gradient-coupled root"
        )));
    }
    let n = g.len();
    let vn = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    let v: Vec<f64> = v.iter().map(|x| x / vn).collect();
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();

    // Move v's eigenvalue from λ to +1: H_d = H + (1 − λ) v vᵀ. Every other
    // eigenvalue of H is ≥ λ, so H_d − λI is positive semidefinite and
    // definite off any further mode degenerate with λ (those are handled by
    // the depth recursion through the AH branch below).
    let c = 1.0 - lambda;
    let deflated = |x: &[f64]| -> Result<Vec<f64>, FerricError> {
        let mut hx = matvec(x)?;
        let vx = dot(&v, x);
        for i in 0..n {
            hx[i] += c * vx * v[i];
        }
        Ok(hx)
    };
    // g has no v component by hypothesis; remove the rounding-level remainder
    // so neither branch sees it.
    let gv = dot(g, &v);
    let gp: Vec<f64> = g.iter().zip(&v).map(|(gi, vi)| gi - gv * vi).collect();

    // Cheap branch first: the v-free trust-region step of the deflated
    // problem. If its shift is admissible for the ORIGINAL Hessian (μ ≤ λ, up
    // to a degeneracy tolerance) it IS the solution, and no CG is needed. This
    // ordering matters: when λ is degenerate (the π_x/π_y pairs of C2 and
    // stretched N2) H_d − λI is still singular on the partner, so a CG solve
    // for κ_h there is ill-conditioned (402 iterations, |κ_h| = 86 measured on
    // N2/cc-pVDZ) -- while the deflated AH step handles the partner by the
    // same recursion, as a hard case of its own if it too is orthogonal to g.
    let s = constrained_step(&gp, &deflated as &DynMatvec, diag, radius, cfg, depth + 1)?;
    if s.level_shift <= lambda + DEGENERACY_TOL {
        return Ok(s);
    }

    // The hard case proper: μ = λ. κ_h = −(H − λI)⁺ g by preconditioned CG on
    // (H_d − λI) κ = −g_⊥, which has ‖κ_h‖ < Δ by monotonicity of ‖κ(μ)‖ (the
    // deflated step stayed inside the region with μ > λ).
    let kh = pcg_shifted(&deflated as &DynMatvec, diag, lambda, &gp, cfg)?;
    let nh = dot(&kh, &kh).sqrt();
    let (kh, nh) = if nh > radius {
        // Monotonicity says this cannot happen; never return a step outside
        // the region if CG rounding says otherwise.
        let sc = radius / nh;
        (kh.iter().map(|x| x * sc).collect::<Vec<_>>(), radius)
    } else {
        (kh, nh)
    };

    let tau = (radius * radius - nh * nh).max(0.0).sqrt();
    let kappa: Vec<f64> = kh.iter().zip(&v).map(|(k, vi)| k + tau * vi).collect();
    let norm = dot(&kappa, &kappa).sqrt();
    Ok(TrahStep {
        kappa,
        norm,
        level_shift: lambda,
        alpha: ALPHA_MIN,
        predicted: 0.0,
        predicted_cheap: 0.0,
        predicted_residual: 0.0,
        on_boundary: true,
        shift_iterations: s.shift_iterations + 1,
    })
}

/// Conjugate gradients for (A − σI) x = −b, A symmetric with A − σI positive
/// semidefinite and b in its range. Preconditioner: diag − σ (positive here
/// because σ = λ_min < every orbital-gap entry).
///
/// The result may be inexact. Started from zero, every iterate of CG lowers the
/// model and lies inside the longest one, and [`solve_trust_region`] evaluates
/// `predicted` at the step it returns, so the trust-region ratio judges the
/// step that is taken whatever its residual.
///
/// # Errors
///
/// A non-finite solve, and what `a` fails with.
fn pcg_shifted(
    a: &DynMatvec,
    diag: &[f64],
    sigma: f64,
    b: &[f64],
    cfg: &TrahConfig,
) -> Result<Vec<f64>, FerricError> {
    let n = b.len();
    let rhs: Vec<f64> = b.iter().map(|bi| -bi).collect();
    let bnorm = Dense.dot(&rhs, &rhs).sqrt();
    if bnorm == 0.0 {
        return Ok(vec![0.0; n]);
    }
    let tol = (cfg.davidson_conv * 1e-2).max(1e-14) * bnorm;
    let outcome = pcg(
        &Dense,
        |p: &Vec<f64>, ap: &mut Vec<f64>| {
            *ap = a(p)?;
            Dense.axpy(-sigma, p, ap);
            Ok(())
        },
        |r: &Vec<f64>, z: &mut Vec<f64>| {
            for ((z, r), d) in z.iter_mut().zip(r).zip(diag) {
                *z = r / (d - sigma).max(1e-3);
            }
        },
        rhs,
        None,
        Rules {
            max_iter: (4 * n).clamp(50, 500),
            stop: |r: &Vec<f64>, _| {
                let size = Dense.dot(r, r).sqrt();
                Residual {
                    size,
                    met: size < tol,
                }
            },
            curvature: positive,
        },
    )?;
    match outcome {
        LinearOutcome::Converged(s) => Ok(s.x),
        // A direction of no curvature: a further mode degenerate with λ that b
        // does not touch. Nothing more to gain along it.
        LinearOutcome::Stopped(s, Halt::Curvature { .. }) => Ok(s.x),
        // A nearly degenerate mode converges slowly; the iterate is an inexact
        // step (see above).
        LinearOutcome::Stopped(s, Halt::MaxIterations) => Ok(s.x),
        LinearOutcome::Stopped(s, Halt::Breakdown { pap, rz }) => {
            Err(FerricError::General(format!(
                "TRAH: the hard-case CG solve is not finite after {} steps (pᵀAp {pap:.3e}, \
                 rᵀz {rz:.3e})",
                s.iterations
            )))
        }
    }
}

/// The lowest augmented-Hessian root, classified.
enum AhRoot {
    /// The root couples to g (leading entry usable): κ = κ(α)/α.
    Regular(TrahStep),
    /// The root is (0, v): a Hessian eigenpair (λ, v) with g·v = 0 that lies
    /// below every g-coupled root. The trust-region hard case.
    Hard { lambda: f64, v: Vec<f64> },
}

/// One augmented-Hessian eigensolve at scale factor α, returning an error on
/// a hard-case root (the pre-hard-case contract, kept for direct callers and
/// the α-limit tests). [`solve_trust_region`] uses [`ah_solve_classified`].
#[cfg_attr(not(test), allow(dead_code))]
fn ah_solve<F>(
    g: &[f64],
    matvec: &F,
    diag: &[f64],
    alpha: f64,
    cfg: &TrahConfig,
) -> Result<TrahStep, FerricError>
where
    F: Fn(&[f64]) -> Result<Vec<f64>, FerricError>,
{
    match ah_solve_classified(g, matvec, diag, alpha, cfg)? {
        AhRoot::Regular(s) => Ok(s),
        AhRoot::Hard { lambda, .. } => Err(FerricError::General(format!(
            "TRAH: the augmented-Hessian lowest root is a hard-case root (Hessian eigenvalue \
             {lambda:.3e} orthogonal to the gradient) at scale α={alpha:.3e}"
        ))),
    }
}

/// One augmented-Hessian eigensolve at scale factor α.
///
/// Builds A(α) = [[0, αgᵀ], [αg, H]] implicitly (matvec only) and takes its
/// lowest usable eigenpair via [`crate::stability::davidson_lowest_to_tolerance`], then
/// returns the step κ = κ(α)/α — or, if that eigenpair is (0, v), reports the
/// hard case instead of dividing by its zero leading entry.
fn ah_solve_classified<F>(
    g: &[f64],
    matvec: &F,
    diag: &[f64],
    alpha: f64,
    cfg: &TrahConfig,
) -> Result<AhRoot, FerricError>
where
    F: Fn(&[f64]) -> Result<Vec<f64>, FerricError> + ?Sized,
{
    let n = g.len();
    let n_aug = n + 1;

    let aug_matvec = |v: &[f64]| -> Result<Vec<f64>, FerricError> {
        let v0 = v[0];
        let hk = matvec(&v[1..])?;
        let mut out = vec![0.0f64; n_aug];
        // Row 0: α gᵀ κ(α)
        out[0] = alpha * g.iter().zip(v[1..].iter()).map(|(a, b)| a * b).sum::<f64>();
        // Rows 1..: α g v₀ + H κ(α)
        for i in 0..n {
            out[1 + i] = alpha * g[i] * v0 + hk[i];
        }
        Ok(out)
    };

    // Davidson preconditioner diagonal for the augmented matrix. The leading
    // entry is A(α)[0,0] = 0, which is below every orbital-gap entry — exactly
    // the right seed, since the sought eigenvector is dominated by its leading
    // component.
    let mut aug_diag = Vec::with_capacity(n_aug);
    aug_diag.push(0.0);
    aug_diag.extend_from_slice(diag);

    let dav_cfg = StabilityConfig {
        conv_thresh: cfg.davidson_conv,
        max_subspace: cfg.davidson_max_vecs,
        ..StabilityConfig::default()
    };
    // Read as a step only: the trust-region ratio judges it, so whether the
    // block confirmed the root as the lowest does not matter here.
    let pair = davidson_lowest_to_tolerance(n_aug, aug_matvec, &aug_diag, &dav_cfg)?;

    // The AH ansatz needs the eigenvector's leading component to be meaningful:
    // κ is read off as (lower block)/(leading entry), so a vanishing leading
    // entry would divide by ~0 and manufacture an arbitrarily large step out of
    // a numerically meaningless eigenvector. PySCF's `_regular_step` guards the
    // same way (it selects the lowest root with |v[0]| > 0.1, noting "There
    // exists systems that the first eigenvalue of AH is -inf"); here we have a
    // single root from `davidson_lowest`, so we reject rather than reselect.
    //
    // A vanishing leading entry is the trust-region HARD CASE, not a failure:
    // the root is (0, v) with (λ, v) a Hessian eigenpair orthogonal to g.
    // Report it so the caller can take the Moré-Sorensen step.
    //
    // A NUMERICALLY-ZERO Hessian mode is the hard case too, even when rounding
    // leaves it a leading entry above 1e-6. Near convergence α‖g‖ falls below
    // that mode's |λ|, so it becomes the lowest root and stays lowest at every α,
    // with v₀ set by rounding. Read as Regular, κ = v/v₀ is ~1e6 long, the α
    // search clamps it to the boundary, and the model credits ½λΔ² for a λ that
    // is noise. Measured on stretched N2/STO-3G RHF at |g| = 6e-8, λ = -4.6e-10,
    // v₀ = -1.004e-6: the step raised E by 1.5e-2 (ρ = -3.8e7), and each retry
    // repeated it at 0.7Δ. That is 10 rejections and 15 extra iterations, under
    // non-FMA OpenBLAS kernels (CI) only; with FMA the mode's λ rounds the other
    // way. Classified Hard, `hard_case_step` deflates it. Its own DEGENERACY_TOL
    // rule then returns the plain deflated Newton step for any λ > -1e-6, so a
    // curvature that small is never stepped along. |v₀| < 0.1 is PySCF's
    // `_regular_step` bound for "this root does not couple to g".
    let first = pair.eigenvector[0];
    let null_mode = first.abs() < 0.1 && pair.eigenvalue > -DEGENERACY_TOL;
    if first.abs() < 1e-6 || null_mode {
        return Ok(AhRoot::Hard {
            lambda: pair.eigenvalue,
            v: pair.eigenvector[1..].to_vec(),
        });
    }

    // κ = κ(α)/α  (Helmich-Paris Eq. 10). NOTE the division: raising α
    // SHORTENS the step. Multiplying here instead would make the α search
    // move the step length the wrong way and never satisfy the constraint.
    let kappa: Vec<f64> = pair.eigenvector[1..]
        .iter()
        .map(|&x| x / (first * alpha))
        .collect();
    let norm = kappa.iter().map(|&x| x * x).sum::<f64>().sqrt();

    Ok(AhRoot::Regular(TrahStep {
        kappa,
        norm,
        level_shift: pair.eigenvalue,
        alpha,
        predicted: 0.0,
        predicted_cheap: 0.0,
        predicted_residual: 0.0,
        on_boundary: false,
        shift_iterations: 0,
    }))
}

/// What the trust region decided about the step just assessed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrahVerdict {
    /// ρ was good; the step stands. The radius may have grown.
    Accepted,
    /// ρ was acceptable but poor; the step stands, radius contracted.
    AcceptedPoor,
    /// ρ ≤ `rho_reject` — the step went uphill relative to the model and must
    /// be **undone** by the caller. The radius has been contracted.
    Rejected,
}

/// A pending step awaiting its ρ verdict.
#[derive(Debug, Clone)]
struct Pending {
    energy_before: f64,
    predicted: f64,
}

/// Cross-iteration trust-region bookkeeping.
///
/// # Why the ρ test spans two SCF iterations
///
/// ρ needs the energy **at the stepped point**, and in an SCF loop that energy
/// only exists after the next Fock build. Rather than paying a speculative
/// Fock build inside the step (which would double the cost of every TRAH
/// iteration), the state records the prediction when the step is taken and
/// forms ρ at the top of the following iteration, where the loop's `energy` is
/// already the actual energy at the stepped density. A rejected step is undone
/// by restoring orbitals the caller saved before stepping.
#[derive(Debug, Clone)]
pub struct TrahState {
    cfg: TrahConfig,
    radius: f64,
    pending: Option<Pending>,
    /// Number of steps accepted so far.
    pub accepted: usize,
    /// Number of steps rejected so far.
    pub rejected: usize,
    /// Most recent ρ (None before the first assessment).
    pub last_rho: Option<f64>,
}

impl TrahState {
    /// Fresh trust-region state at the configured initial radius.
    pub fn new(cfg: TrahConfig) -> Self {
        Self {
            radius: cfg.radius0,
            cfg,
            pending: None,
            accepted: 0,
            rejected: 0,
            last_rho: None,
        }
    }

    /// The current trust radius.
    pub fn radius(&self) -> f64 {
        self.radius
    }

    /// The configuration in force.
    pub fn config(&self) -> &TrahConfig {
        &self.cfg
    }

    /// True when the radius has collapsed below `radius_min` — the trust
    /// region has given up and the caller should fall back to DIIS rather than
    /// take vanishing steps forever.
    pub fn collapsed(&self) -> bool {
        self.radius < self.cfg.radius_min
    }

    /// Is a step awaiting its ρ verdict?
    pub fn has_pending(&self) -> bool {
        self.pending.is_some()
    }

    /// Record that a step with predicted reduction `step.predicted` was taken
    /// from a point whose energy was `energy_before`.
    pub fn record_step(&mut self, energy_before: f64, step: &TrahStep) {
        self.pending = Some(Pending {
            energy_before,
            predicted: step.predicted,
        });
    }

    /// Form ρ for the pending step against the energy now observed, and update
    /// the trust radius per Fletcher's rules.
    ///
    /// Returns `None` when no step was pending. On [`TrahVerdict::Rejected`]
    /// the caller **must** restore the orbitals it saved before the step.
    pub fn assess(&mut self, energy_now: f64) -> Option<TrahVerdict> {
        let pending = self.pending.take()?;
        let actual = energy_now - pending.energy_before;
        if trah_rho_trace() {
            eprintln!(
                "TRAH-RHO-TRACE: E_before={:.12} E_now={:.12} actual={:.6e} \
                 predicted={:.6e} rho={:.6e}",
                pending.energy_before,
                energy_now,
                actual,
                pending.predicted,
                if pending.predicted < 0.0 {
                    actual / pending.predicted
                } else {
                    f64::NEG_INFINITY
                },
            );
        }

        // A non-negative prediction means the quadratic model never promised
        // descent, so ρ carries no information (and a zero prediction would be
        // a division by zero). Treat it as a rejection.
        let rho = if pending.predicted < 0.0 {
            actual / pending.predicted
        } else {
            f64::NEG_INFINITY
        };
        self.last_rho = Some(rho);

        let verdict = if rho <= self.cfg.rho_reject {
            self.rejected += 1;
            self.shrink();
            TrahVerdict::Rejected
        } else if rho <= self.cfg.rho_poor {
            self.accepted += 1;
            self.shrink();
            TrahVerdict::AcceptedPoor
        } else {
            self.accepted += 1;
            if rho > self.cfg.rho_good {
                self.radius = (self.radius * self.cfg.grow).min(self.cfg.radius_max);
            }
            TrahVerdict::Accepted
        };
        Some(verdict)
    }

    /// Contract the radius. Allowed to fall below `radius_min` — that is what
    /// makes [`TrahState::collapsed`] reachable and lets the caller give up.
    fn shrink(&mut self) {
        self.radius *= self.cfg.shrink;
    }

    /// Drop any pending assessment without forming ρ.
    ///
    /// Used when the caller abandons the TRAH path (converged, or fell back to
    /// DIIS) so a stale prediction cannot be matched against an energy produced
    /// by a different kind of step.
    pub fn clear_pending(&mut self) {
        self.pending = None;
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Method adapters: pack ferric's existing, FD-validated Hessian matvecs into
// the flat-vector interface `solve_trust_region` expects.
//
// These deliberately add NO new physics. Every Hessian-vector product below is
// the SAME call the `newton_trigger` path already makes; only the packing and
// the step-length control differ. That is what makes it defensible to reuse the
// FD validation those matvecs already carry (`uhf_newton_smoke.rs`'s ~3e-10
// analytic-vs-FD check, `rhf_newton_smoke.rs`'s ε-ladder) rather than
// re-deriving it here.
// ─────────────────────────────────────────────────────────────────────────────

use crate::engine_pool::EnginePool;
use ferric_core::orbitals::{pad_mo_columns, retained_mo_count};
use ferric_core::parallel::ParallelContext;
use ndarray::Array2;

/// The occ→virt block (rows = virt, cols = occ) of a square MO matrix.
fn ov_block(m: &Array2<f64>, nocc: usize, n: usize) -> Array2<f64> {
    let nv = n - nocc;
    let mut out = Array2::<f64>::zeros((nv, nocc));
    for (ir, a) in (nocc..n).enumerate() {
        for i in 0..nocc {
            out[(ir, i)] = m[(a, i)];
        }
    }
    out
}

/// `(F_vv K - K F_oo) - diag-gap K`: what the full one-electron Fock-gap term
/// adds to `rhf_newton::hessian_matvec`'s diagonal-gap term (zero at canonical
/// orbitals). TRAH-convention scale (no factor 2). See
/// [`TrahConfig::exact_full_gap`].
pub fn offdiag_gap_correction(f_mo: &Array2<f64>, k: &Array2<f64>, nocc: usize) -> Array2<f64> {
    let n = f_mo.nrows();
    let f_vv = f_mo.slice(ndarray::s![nocc.., nocc..]);
    let f_oo = f_mo.slice(ndarray::s![..nocc, ..nocc]);
    let mut out = f_vv.dot(k) - k.dot(&f_oo);
    for (ir, a) in (nocc..n).enumerate() {
        for i in 0..nocc {
            out[(ir, i)] -= (f_mo[(a, a)] - f_mo[(i, i)]) * k[(ir, i)];
        }
    }
    out
}

/// `rhf_newton::hessian_matvec`, plus the [`TrahConfig::exact_full_gap`]
/// research control when it is on (identity otherwise).
fn exact_hk(
    ctx: &ParallelContext,
    inp: &crate::rhf_newton::RhfNewtonInputs,
    jk: Option<&crate::rhf_newton::ScfJkResponse<'_, '_>>,
    cfg: &TrahConfig,
    k: &Array2<f64>,
    pool: &EnginePool,
) -> Result<Array2<f64>, FerricError> {
    let hk = crate::rhf_newton::hessian_matvec_jk(ctx, inp, k, pool, jk)?;
    Ok(if cfg.exact_full_gap {
        hk + offdiag_gap_correction(inp.f_mo, k, inp.nocc)
    } else {
        hk
    })
}

/// Orbital-energy-gap preconditioner diagonal, floored away from zero.
///
/// Matches `rhf_newton`/`uhf_newton`'s `build_gap` exactly (including the 1e-6
/// floor) so the Davidson preconditioner TRAH uses is the same one the PCG path
/// uses. Used ONLY to precondition; it never enters the step.
fn gap_diag(f_diag: &[f64], nocc: usize, n: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity((n - nocc) * nocc);
    for a in nocc..n {
        for i in 0..nocc {
            let d = f_diag[a] - f_diag[i];
            out.push(if d.abs() < 1e-6 { 1e-6 } else { d });
        }
    }
    out
}

/// Energy scale of the packed orbital-rotation coordinates.
///
/// # Why this constant has to exist, and how it was caught
///
/// `rhf_newton`/`uhf_newton` deliberately use `g_ai = F_ai` and
/// `gap = F_aa − F_ii` rather than the TRUE orbital gradient and Hessian, whose
/// common prefactor they drop. Their own doc comment says so and is right to:
/// a Newton step κ = −H⁻¹g is invariant under g → cg, H → cH, so PCG never
/// notices. The AH eigenproblem is likewise invariant — μ scales but κ does not.
///
/// The trust region is NOT invariant. ΔE_pred = gᵀκ + ½κᵀHκ scales linearly
/// with c, so a dropped prefactor makes the predicted reduction wrong by
/// exactly that factor, and ρ = ΔE_act/ΔE_pred lands at c instead of 1 — which
/// silently mis-classifies every step against Fletcher's 0.25/0.75 thresholds.
///
/// This was MEASURED, not derived after the fact: the first working TRAH runs
/// reported ρ = 3.999, 3.835 on RHF/water and ρ = 2.0047, 2.0051 on UHF/OH —
/// clean constants, not scatter, which is the fingerprint of a scale error
/// rather than a modelling error. The constants match the expected packing:
///
/// - The occ→virt block is packed ONCE but represents BOTH the (a,i) and (i,a)
///   corners of the antisymmetric κ, contributing a factor 2 per spin channel.
/// - RHF additionally carries double occupation (D = 2·C_occ·C_occᵀ), a second
///   factor 2 ⇒ **4**.
/// - UHF packs each spin separately with single occupation ⇒ **2**.
///
/// Both are confirmed to 3-4 significant figures by the measured ρ above, and
/// pinned by `tests/trah_converges.rs::trah_rho_is_order_unity_on_a_real_scf`,
/// which asserts ρ ≈ 1 — an assertion that FAILS by exactly 4× / 2× if either
/// constant is removed.
const RHF_ENERGY_SCALE: f64 = 4.0;
/// See [`RHF_ENERGY_SCALE`]. UHF packs each spin with single occupation.
const UHF_ENERGY_SCALE: f64 = 2.0;

/// One TRAH step on RHF/RKS orbitals.
///
/// Reuses [`crate::rhf_newton::hessian_matvec_jk`] verbatim for H·κ, with the
/// response J/K from the SCF's own builders when `jk` lends them (the same
/// [`crate::rhf_newton::ScfJkResponse`] the Newton step takes; `None` builds
/// them directly). Returns the rotated MO coefficients and the step record
/// (whose `predicted` the caller must hand to [`TrahState::record_step`]).
pub fn rhf_trah_step(
    ctx: &ParallelContext,
    inp: &crate::rhf_newton::RhfNewtonInputs,
    jk: Option<&crate::rhf_newton::ScfJkResponse<'_, '_>>,
    radius: f64,
    cfg: &TrahConfig,
) -> Result<(Array2<f64>, TrahStep), FerricError> {
    let padded_to = inp.c.ncols();
    let kept = inp.retained()?;
    let inp = &inp.over(&kept);
    let n = inp.c.ncols();
    let no = inp.nocc;
    let nv = n - no;

    // The orbital gradient is the occ→virt Fock block (the Brillouin condition).
    let g_mat = ov_block(inp.f_mo, no, n);
    let g: Vec<f64> = g_mat.iter().copied().collect();

    let f_diag: Vec<f64> = (0..n).map(|i| inp.f_mo[(i, i)]).collect();
    let diag = gap_diag(&f_diag, no, n);

    // One EnginePool for the whole step, reused across every matvec — the same
    // hoist `rhf_newton_step` performs, for the same reason (the pool is
    // geometry/basis-only, so rebuilding it per matvec is pure waste).
    let pool = EnginePool::new(
        inp.bounds.op,
        inp.prep,
        ferric_integrals::engine_pool::eri_precision(),
    )?;

    let matvec = |v: &[f64]| -> Result<Vec<f64>, FerricError> {
        EXACT_MATVECS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let k = Array2::from_shape_vec((nv, no), v.to_vec())
            .map_err(|e| FerricError::General(format!("TRAH RHF matvec reshape: {e}")))?;
        let hk = exact_hk(ctx, inp, jk, cfg, &k, &pool)?;
        Ok(hk.iter().copied().collect())
    };

    let mut step = solve_trust_region(&g, &matvec, &diag, radius, cfg)?;
    // Restore the prefactor the matvec drops, so `predicted` is a real energy
    // and ρ is order unity. See `RHF_ENERGY_SCALE`.
    step.predicted *= RHF_ENERGY_SCALE;
    step.predicted_cheap *= RHF_ENERGY_SCALE;
    let k = Array2::from_shape_vec((nv, no), step.kappa.clone())
        .map_err(|e| FerricError::General(format!("TRAH RHF step reshape: {e}")))?;
    let c_new = crate::cayley::apply_cayley_ov(inp.c, &k, no, n)?;
    Ok((pad_mo_columns(c_new, padded_to), step))
}

/// Ratio between AURORA's base curvature operator and TRAH's Hessian matvec.
///
/// The two operators describe the same physics in DIFFERENT scale conventions,
/// and the difference is a clean factor of 2 in EVERY term:
///
/// | term     | `rhf_newton::hessian_matvec`      | `AuxCurvature::base_apply_ref`       |
/// |----------|-----------------------------------|--------------------------------------|
/// | Fock gap | `(F_aa - F_ii) k`                 | `2 (F_vv X - X F_oo)`                |
/// | Coulomb  | `4 (ai\|bj)`                     | `8 (ai\|bj)`                        |
/// | exchange | `-2 a_x (...)`                    | `-4 a_x (...)`                       |
///
/// (The Coulomb 4 is `dD = 2*dD_single` times the two kappa corners of the
/// symmetric MO perturbation.)
///
/// AURORA works in the convention where the gradient is `g = 2 F_vo`; TRAH's
/// [`crate::rhf_newton`] uses `g = F_vo` and drops the matching prefactor from
/// the Hessian (its doc comment says so). So dividing AURORA's operator by 2
/// puts it in TRAH's convention and leaves `RHF_ENERGY_SCALE` -- the factor
/// that makes rho order unity -- correct and UNCHANGED.
///
/// This constant is NOT decorative. rho = dE_act/dE_pred is not invariant under
/// a rescaling of H (see `RHF_ENERGY_SCALE` in this module, where exactly this class of
/// error put rho at 3.999 instead of 1). Getting it wrong would produce a
/// clean, repeatable, WRONG rho that looks like a physics result. It is pinned
/// independently of any SCF run by
/// `tests/trah_aux_curvature.rs::aux_and_exact_curvature_share_one_scale`,
/// which compares the two operators directly on the same vector.
///
/// # Why this is `pub`
///
/// It is public ONLY so that anchor can reference the real value. The first
/// version of the test hardcoded `0.5` in its own arithmetic, and a mutation
/// changing this constant to 1.0 SURVIVED -- the test was comparing the aux
/// operator against a private copy of the number it was supposed to be
/// checking, so it could not see the constant change at all. That is the
/// "mutation below the observable" failure this repo's protocol warns about.
/// The test now multiplies by this symbol.
pub const AURORA_TO_TRAH_CURVATURE: f64 = 0.5;

/// One TRAH step on RHF/RKS orbitals using AURORA's **auxiliary** curvature.
///
/// Identical to [`rhf_trah_step`] in every respect except the matvec: the
/// gradient, the alpha search, the trust region, the rho test and
/// `RHF_ENERGY_SCALE` are the same code. Only `H*kappa` changes, from a
/// full-basis J/K build to a contraction against the STO-3G auxiliary tensor.
///
/// `aux` must already be built at the CURRENT orbitals (the caller refreshes
/// it), and `f_vv`/`f_oo` are the virtual and occupied blocks of the MO Fock.
///
/// # Measured behaviour
///
/// With the default STO-3G auxiliary basis rho is biased low; with a rich
/// auxiliary basis (`aurora.auxbasis`) on closed-shell HF it equals the
/// full-gap exact path. See the module-level `# EXPERIMENT` section for the
/// dated tables and their provisional interpretation.
pub fn rhf_trah_step_aux(
    inp: &crate::rhf_newton::RhfNewtonInputs,
    aux: &crate::aurora::AuxCurvature,
    radius: f64,
    cfg: &TrahConfig,
) -> Result<(Array2<f64>, TrahStep), FerricError> {
    let padded_to = inp.c.ncols();
    let kept = inp.retained()?;
    let inp = &inp.over(&kept);
    let n = inp.c.ncols();
    let no = inp.nocc;
    let nv = n - no;

    // Gradient and preconditioner are UNCHANGED from the exact path: they come
    // from the target Hamiltonian, exactly as AURORA specifies (energy and
    // gradient from the real operator, curvature only from the model).
    let g_mat = ov_block(inp.f_mo, no, n);
    let g: Vec<f64> = g_mat.iter().copied().collect();
    let f_diag: Vec<f64> = (0..n).map(|i| inp.f_mo[(i, i)]).collect();
    let diag = gap_diag(&f_diag, no, n);

    // The virt/virt and occ/occ Fock blocks the auxiliary operator needs.
    let mut f_vv = Array2::<f64>::zeros((nv, nv));
    for (ir, a) in (no..n).enumerate() {
        for (ic, b) in (no..n).enumerate() {
            f_vv[(ir, ic)] = inp.f_mo[(a, b)];
        }
    }
    let mut f_oo = Array2::<f64>::zeros((no, no));
    for i in 0..no {
        for j in 0..no {
            f_oo[(i, j)] = inp.f_mo[(i, j)];
        }
    }

    // The substitution. No J/K build, no EnginePool, no integrals at all --
    // just a contraction against the STO-3G auxiliary tensor, rescaled into
    // TRAH's convention. Every aux matvec is counted so the comparison against
    // the exact path is on load-immune integers, not seconds.
    let matvec = |v: &[f64]| -> Result<Vec<f64>, FerricError> {
        AUX_MATVECS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let x = Array2::from_shape_vec((nv, no), v.to_vec())
            .map_err(|e| FerricError::General(format!("TRAH aux matvec reshape: {e}")))?;
        let y = aux.base_apply_ref(x.view(), &f_vv, &f_oo, 0.0);
        Ok(y.iter().map(|v| v * AURORA_TO_TRAH_CURVATURE).collect())
    };

    let mut step = solve_trust_region(&g, &matvec, &diag, radius, cfg)?;
    step.predicted *= RHF_ENERGY_SCALE;
    step.predicted_cheap *= RHF_ENERGY_SCALE;
    let k = Array2::from_shape_vec((nv, no), step.kappa.clone())
        .map_err(|e| FerricError::General(format!("TRAH aux step reshape: {e}")))?;
    let c_new = crate::cayley::apply_cayley_ov(inp.c, &k, no, n)?;
    Ok((pad_mo_columns(c_new, padded_to), step))
}

/// One closed-shell TRAH step: exact curvature, or (opt-in
/// `config.trah.aux_curvature`) AURORA's auxiliary curvature.
///
/// `xc_k_mix` is `Some(c_HF)` for a KS reference (exchange fraction of the
/// curvature model) and `None` for plain HF (fraction 1).
pub fn rhf_trah_step_dispatch(
    ctx: &ferric_core::parallel::ParallelContext,
    slot: &mut Option<crate::aurora::AuxCurvature>,
    geom: (
        &ferric_core::mol::Molecule,
        &ferric_integrals::basis_bridge::PreparedBasis,
        ndarray::ArrayView2<f64>,
        usize,
    ),
    cfg: (&crate::rhf::RhfConfig, Option<f64>),
    inp: &crate::rhf_newton::RhfNewtonInputs,
    jk: Option<&crate::rhf_newton::ScfJkResponse<'_, '_>>,
    radius: f64,
) -> Result<(Array2<f64>, TrahStep), FerricError> {
    let (config, xc_k_mix) = cfg;
    if !config.trah.aux_curvature {
        return rhf_trah_step(ctx, inp, jk, radius, &config.trah);
    }
    let (mol, prep, c, nocc) = geom;
    let ax = xc_k_mix.unwrap_or(1.0);
    rhf_trah_step_aux_cached(slot, (mol, prep, c, nocc, ax), config, inp, radius)
}

/// Build (lazily, once) and refresh the AURORA auxiliary curvature model at the
/// current orbitals, then take one auxiliary-curvature TRAH step.
///
/// `slot` persists across SCF iterations so the (fixed) dressed AO tensor is
/// built once; only the MO transform is refreshed each step, because the
/// tangent space moved with the last step. `geom` is
/// `(mol, prep, c, nocc, exchange_scale)`.
pub fn rhf_trah_step_aux_cached(
    slot: &mut Option<crate::aurora::AuxCurvature>,
    geom: (
        &ferric_core::mol::Molecule,
        &ferric_integrals::basis_bridge::PreparedBasis,
        ndarray::ArrayView2<f64>,
        usize,
        f64,
    ),
    config: &crate::rhf::RhfConfig,
    inp: &crate::rhf_newton::RhfNewtonInputs,
    radius: f64,
) -> Result<(Array2<f64>, TrahStep), FerricError> {
    let (mol, prep, c, nocc, ax) = geom;
    // The model curvature lives on the retained orbitals, as the step does.
    let nmo = retained_mo_count(inp.c)?;
    let c = c.slice_move(ndarray::s![.., ..nmo]);
    if slot.is_none() {
        *slot = Some(crate::aurora::AuxCurvature::new(
            mol,
            prep,
            c,
            nocc,
            ax,
            &config.aurora,
        )?);
    }
    let aux = slot.as_mut().expect("aux slot just set");
    aux.refresh_orbitals(c)?;
    rhf_trah_step_aux(inp, aux, radius, &config.trah)
}

/// Count of AUXILIARY-curvature matvecs, process-wide. See
/// [`TRAH_STEPS_TAKEN`] for why a counter rather than an energy comparison is
/// the observable that makes the path's use provable.
pub static AUX_MATVECS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Read the auxiliary-matvec count.
pub fn aux_matvecs() -> usize {
    AUX_MATVECS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Count of EXACT full-basis curvature matvecs taken on a TRAH step.
pub static EXACT_MATVECS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Read the exact-matvec count.
pub fn exact_matvecs() -> usize {
    EXACT_MATVECS.load(std::sync::atomic::Ordering::Relaxed)
}

/// One TRAH step on UHF/UKS orbitals.
///
/// The α and β rotations are packed into ONE vector and solved as a single
/// coupled trust-region problem, exactly as [`crate::uhf_newton::uhf_newton_step`]
/// solves them with one coupled PCG: the spins are not independent (δJ sees the
/// total density, and the XC kernel carries the αβ cross term), so a per-spin
/// trust region would be constraining the wrong quantity.
///
/// Reuses [`crate::uhf_newton::hessian_matvec`] verbatim for H·κ.
pub fn uhf_trah_step(
    ctx: &ParallelContext,
    inp: &crate::uhf_newton::UhfNewtonInputs,
    radius: f64,
    cfg: &TrahConfig,
) -> Result<(Array2<f64>, Array2<f64>, TrahStep), FerricError> {
    let padded_to = inp.c_a.ncols();
    let kept = inp.retained()?;
    let inp = &inp.over(&kept);
    let n = inp.c_a.ncols();
    let na = inp.nocc_a;
    let nb = inp.nocc_b;
    let nva = n - na;
    let nvb = n - nb;
    let len_a = nva * na;
    let len_b = nvb * nb;

    let g_a = ov_block(inp.f_a_mo, na, n);
    let g_b = ov_block(inp.f_b_mo, nb, n);
    let mut g: Vec<f64> = Vec::with_capacity(len_a + len_b);
    g.extend(g_a.iter().copied());
    g.extend(g_b.iter().copied());

    let fa_diag: Vec<f64> = (0..n).map(|i| inp.f_a_mo[(i, i)]).collect();
    let fb_diag: Vec<f64> = (0..n).map(|i| inp.f_b_mo[(i, i)]).collect();
    let mut diag = gap_diag(&fa_diag, na, n);
    diag.extend(gap_diag(&fb_diag, nb, n));

    let pool = EnginePool::new(
        inp.bounds.op,
        inp.prep,
        ferric_integrals::engine_pool::eri_precision(),
    )?;

    let matvec = |v: &[f64]| -> Result<Vec<f64>, FerricError> {
        let ka = Array2::from_shape_vec((nva, na), v[..len_a].to_vec())
            .map_err(|e| FerricError::General(format!("TRAH UHF α matvec reshape: {e}")))?;
        let kb = Array2::from_shape_vec((nvb, nb), v[len_a..].to_vec())
            .map_err(|e| FerricError::General(format!("TRAH UHF β matvec reshape: {e}")))?;
        let (ha, hb) = crate::uhf_newton::hessian_matvec(ctx, inp, &ka, &kb, &pool)?;
        let mut out: Vec<f64> = Vec::with_capacity(len_a + len_b);
        out.extend(ha.iter().copied());
        out.extend(hb.iter().copied());
        Ok(out)
    };

    let mut step = solve_trust_region(&g, &matvec, &diag, radius, cfg)?;
    // Restore the prefactor the matvec drops. See `UHF_ENERGY_SCALE`.
    step.predicted *= UHF_ENERGY_SCALE;
    step.predicted_cheap *= UHF_ENERGY_SCALE;
    let ka = Array2::from_shape_vec((nva, na), step.kappa[..len_a].to_vec())
        .map_err(|e| FerricError::General(format!("TRAH UHF α step reshape: {e}")))?;
    let kb = Array2::from_shape_vec((nvb, nb), step.kappa[len_a..].to_vec())
        .map_err(|e| FerricError::General(format!("TRAH UHF β step reshape: {e}")))?;
    let ca = crate::cayley::apply_cayley_ov(inp.c_a, &ka, na, n)?;
    let cb = crate::cayley::apply_cayley_ov(inp.c_b, &kb, nb, n)?;
    Ok((
        pad_mo_columns(ca, padded_to),
        pad_mo_columns(cb, padded_to),
        step,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A dense symmetric matrix as a matvec, for exercising the solver against
    /// arithmetic we can do by hand.
    fn dense_matvec(h: Vec<Vec<f64>>) -> impl Fn(&[f64]) -> Result<Vec<f64>, FerricError> {
        move |v: &[f64]| {
            Ok(h.iter()
                .map(|row| row.iter().zip(v.iter()).map(|(a, b)| a * b).sum())
                .collect())
        }
    }

    /// Solve a small dense system by Gauss-Jordan (test reference only).
    fn solve_dense(a: &[Vec<f64>], b: &[f64]) -> Vec<f64> {
        let n = b.len();
        let mut m = vec![vec![0.0f64; n + 1]; n];
        for i in 0..n {
            m[i][..n].copy_from_slice(&a[i][..n]);
            m[i][n] = b[i];
        }
        for col in 0..n {
            let piv = (col..n)
                .max_by(|&x, &y| m[x][col].abs().partial_cmp(&m[y][col].abs()).unwrap())
                .unwrap();
            m.swap(col, piv);
            let d = m[col][col];
            for j in col..=n {
                m[col][j] /= d;
            }
            for r in 0..n {
                if r != col {
                    let f = m[r][col];
                    for j in col..=n {
                        m[r][j] -= f * m[col][j];
                    }
                }
            }
        }
        (0..n).map(|i| m[i][n]).collect()
    }

    /// The trust-region HARD CASE (More & Sorensen 1983): the gradient has no
    /// component along the most negative Hessian mode. In SCF this is exact by
    /// symmetry whenever the instability is symmetry-breaking (C2, stretched
    /// N2: the gradient of a symmetric density is totally symmetric, the
    /// negative mode is not; measured g.v_neg/|g| ~ 1e-16 with |g| ~ 0.03-0.2).
    ///
    /// H = diag(-1, 2, 3), g = (0, 1, 1). The lowest augmented-Hessian root is
    /// (0, e1) with eigenvalue -1 at every alpha <= alpha*, so the AH ansatz
    /// kappa = (lower block)/(leading entry) divides by zero. The exact TR
    /// solutions, by hand:
    ///   kappa_h = -(H + I)^+ g = (0, -1/3, -1/4),  |kappa_h| = 5/12
    ///   radius 1.0  > 5/12 : kappa = kappa_h + tau e1, tau = sqrt(1 - 25/144)
    ///                        (on the boundary, mu = lambda_min = -1)
    ///   radius 0.3  < 5/12 : mu < -1 solves |(H - mu I)^-1 g| = 0.3, no e1
    ///                        component (the hard case does not apply)
    fn hard_case_system() -> (Vec<Vec<f64>>, Vec<f64>, Vec<f64>) {
        let h = vec![
            vec![-1.0, 0.0, 0.0],
            vec![0.0, 2.0, 0.0],
            vec![0.0, 0.0, 3.0],
        ];
        (h, vec![0.0, 1.0, 1.0], vec![-1.0, 2.0, 3.0])
    }

    /// A numerically-zero Hessian mode must not be stepped along, even when
    /// rounding gives its AH root a leading entry above the 1e-6 hard-case
    /// cut. This reproduces the converged-tail state of stretched N2/STO-3G RHF
    /// (`tests/trah_hard_case.rs`) without depending on the BLAS kernel that
    /// produced it: λ = -5e-10, |g| ~ 1e-7, and a g·v coupling small enough that
    /// the lowest root's leading entry is ~1e-3. Read as Regular, κ = v/v₀ was
    /// clamped to the boundary (‖κ‖ = Δ) with a model gain of ½λΔ². On the SCF
    /// that step raised E by 1.5e-2 (ρ = -3.8e7) and was retried 9 more times.
    /// The policy this pins is `hard_case_step`'s own: curvature above
    /// -DEGENERACY_TOL earns the deflated Newton step, not a boundary step.
    #[test]
    fn a_numerically_zero_mode_is_not_stepped_along_to_the_boundary() {
        let lambda = -5e-10;
        let h = vec![
            vec![lambda, 0.0, 0.0],
            vec![0.0, 0.5, 0.0],
            vec![0.0, 0.0, 1.0],
        ];
        let g = vec![5e-13, 6e-8, 6e-8];
        // An orbital-gap-like preconditioner that knows nothing of the mode.
        let diag = vec![0.3, 0.5, 1.0];
        let mv = dense_matvec(h);
        let cfg = TrahConfig::default();
        let radius = 0.7;
        // Precondition of the regression: the root IS the null mode, and its
        // leading entry clears the old 1e-6 cut (else this tests nothing).
        match ah_solve_classified(&g, &mv, &diag, ALPHA_MIN, &cfg).unwrap() {
            AhRoot::Regular(s) => panic!("null mode read as a regular root: |k| = {:.3e}", s.norm),
            AhRoot::Hard { lambda: l, .. } => {
                assert!(
                    (l - lambda).abs() < 1e-12,
                    "lowest root is not the mode: {l:e}"
                )
            }
        }
        let s = solve_trust_region(&g, &mv, &diag, radius, &cfg).unwrap();
        assert!(
            s.norm < 1e-5 && !s.on_boundary,
            "stepped along a zero-curvature mode: |k| = {:.3e} (radius {radius}), predicted {:.3e}",
            s.norm,
            s.predicted
        );
    }

    /// Before the fix this returned Err("near-zero leading entry") and the
    /// SCF that called it failed outright.
    #[test]
    fn hard_case_inside_the_radius_steps_along_the_negative_mode() {
        let (h, g, diag) = hard_case_system();
        let mv = dense_matvec(h.clone());
        let cfg = TrahConfig {
            davidson_conv: 1e-12,
            ..TrahConfig::default()
        };
        let s = solve_trust_region(&g, &mv, &diag, 1.0, &cfg).expect("hard case must not error");
        let tau = (1.0f64 - 25.0 / 144.0).sqrt();
        assert!(
            (s.norm - 1.0).abs() < 1e-8,
            "on the boundary: |k| = {}",
            s.norm
        );
        assert!((s.kappa[1] + 1.0 / 3.0).abs() < 1e-7, "k = {:?}", s.kappa);
        assert!((s.kappa[2] + 0.25).abs() < 1e-7, "k = {:?}", s.kappa);
        assert!(
            (s.kappa[0].abs() - tau).abs() < 1e-7,
            "negative-mode component {} vs {tau}",
            s.kappa[0]
        );
        assert!(
            (s.level_shift + 1.0).abs() < 1e-8,
            "mu = lambda_min: {}",
            s.level_shift
        );
        // (H - mu I) k = -g holds exactly in the hard case too.
        for i in 0..3 {
            let r = (h[i][i] - s.level_shift) * s.kappa[i] + g[i];
            assert!(r.abs() < 1e-7, "TR optimality residual row {i}: {r}");
        }
        // The model sees the escape: 0.5 * lambda_min * tau^2 < 0 on top of the
        // ordinary decrease, and both predicted-energy forms agree.
        assert!(s.predicted < 0.0);
        assert!(
            s.predicted_residual < 1e-6,
            "Eq18 vs Eq19: {}",
            s.predicted_residual
        );
    }

    #[test]
    fn hard_structure_but_small_radius_takes_the_shifted_step_without_the_mode() {
        let (h, g, diag) = hard_case_system();
        let mv = dense_matvec(h.clone());
        let cfg = TrahConfig {
            davidson_conv: 1e-12,
            step_tol: 1e-6,
            ..TrahConfig::default()
        };
        let s = solve_trust_region(&g, &mv, &diag, 0.3, &cfg).expect("must not error");
        assert!(
            s.norm <= 0.3 * (1.0 + 1e-9),
            "inside the radius: {}",
            s.norm
        );
        assert!(
            s.kappa[0].abs() < 1e-8,
            "no negative-mode component: {:?}",
            s.kappa
        );
        assert!(
            s.level_shift < -1.0,
            "mu below lambda_min: {}",
            s.level_shift
        );
        for i in 0..3 {
            let r = (h[i][i] - s.level_shift) * s.kappa[i] + g[i];
            assert!(r.abs() < 1e-6, "level-shifted NR residual row {i}: {r}");
        }
    }

    /// Hard case with a DEGENERATE negative pair, both orthogonal to g -- the
    /// shape of the C2 / stretched-N2 instabilities (a pi_x/pi_y pair). After
    /// one mode is deflated the partner is still at lambda_min, so a CG solve
    /// on (H - lambda I) is singular on it; measured on N2/cc-pVDZ that cost
    /// 402 CG iterations and returned |kappa_h| = 86 before this was handled.
    /// H = diag(-1, -1, 2, 3), g = (0, 0, 1, 1), radius 1: the TR solution has
    /// mu = -1, kappa_h = (0, 0, -1/3, -1/4), and the remaining length
    /// sqrt(1 - 25/144) anywhere in span(e1, e2).
    #[test]
    fn hard_case_with_a_degenerate_negative_pair() {
        let h = vec![
            vec![-1.0, 0.0, 0.0, 0.0],
            vec![0.0, -1.0, 0.0, 0.0],
            vec![0.0, 0.0, 2.0, 0.0],
            vec![0.0, 0.0, 0.0, 3.0],
        ];
        let g = vec![0.0, 0.0, 1.0, 1.0];
        let diag = vec![-1.0, -1.0, 2.0, 3.0];
        let mv = dense_matvec(h.clone());
        let cfg = TrahConfig {
            davidson_conv: 1e-12,
            ..TrahConfig::default()
        };
        let s = solve_trust_region(&g, &mv, &diag, 1.0, &cfg).expect("degenerate hard case");
        let tau = (1.0f64 - 25.0 / 144.0).sqrt();
        assert!((s.norm - 1.0).abs() < 1e-7, "|k| = {}", s.norm);
        assert!(
            (s.kappa[2] + 1.0 / 3.0).abs() < 1e-6 && (s.kappa[3] + 0.25).abs() < 1e-6,
            "k = {:?}",
            s.kappa
        );
        let in_pair = (s.kappa[0] * s.kappa[0] + s.kappa[1] * s.kappa[1]).sqrt();
        assert!(
            (in_pair - tau).abs() < 1e-6,
            "negative-pair length {in_pair} vs {tau}"
        );
        assert!((s.level_shift + 1.0).abs() < 1e-6, "mu = {}", s.level_shift);
        assert!(s.predicted < 0.0);
    }

    /// EXACTNESS ANCHOR for the solver: the α → 0 limit of the AH step is the
    /// unconstrained Newton step κ = −H⁻¹g, approached at order α².
    ///
    /// # Why the anchor is a LIMIT and not an equality at α = 1
    ///
    /// The obvious anchor to write — "at a huge trust radius TRAH returns the
    /// Newton step" — is FALSE, and believing it would have hidden a real
    /// property of the method. The AH step always solves the *level-shifted*
    /// equations (H − μI)κ = −g, and μ is not zero at α = 1: it is the lowest
    /// eigenvalue of the bordered matrix, which for this system is −5.13e-3,
    /// giving a step that differs from Newton's by 2.6e-3 relative no matter
    /// how large Δ is. Since μ(α) ∝ α² (measured below: 5.1e-3, 5.1e-5,
    /// 5.1e-7, 5.1e-9 at α = 1, 0.1, 0.01, 0.001), the Newton step is the
    /// α → 0 limit, and *that* is the trivial limit worth anchoring.
    ///
    /// The residual shift is a feature: it is what keeps AH well-defined on an
    /// indefinite Hessian, where the Newton step this test computes points
    /// uphill. See `negative_curvature_still_gives_a_descent_prediction`.
    #[test]
    fn the_alpha_to_zero_limit_is_the_unconstrained_newton_step() {
        let h = vec![
            vec![4.0, 1.0, 0.0],
            vec![1.0, 3.0, 0.5],
            vec![0.0, 0.5, 2.0],
        ];
        let g = vec![0.1, -0.05, 0.02];
        let diag = vec![4.0, 3.0, 2.0];
        let mv = dense_matvec(h.clone());
        let cfg = TrahConfig {
            davidson_conv: 1e-13,
            ..TrahConfig::default()
        };
        let kref = solve_dense(&h, &g.iter().map(|x| -x).collect::<Vec<_>>());
        let nref: f64 = kref.iter().map(|x| x * x).sum::<f64>().sqrt();

        // α² convergence onto the Newton step.
        let mut prev_err = f64::INFINITY;
        for &alpha in &[1.0, 0.1, 0.01] {
            let s = ah_solve(&g, &mv, &diag, alpha, &cfg).unwrap();
            let err = s
                .kappa
                .iter()
                .zip(kref.iter())
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f64>()
                .sqrt()
                / nref;
            assert!(
                err < prev_err * 0.02,
                "the AH step must approach Newton at order α²: at α={alpha} rel err {err:e} \
                 is not ≥50× better than the previous {prev_err:e}"
            );
            prev_err = err;
        }
        assert!(
            prev_err < 1e-6,
            "at α = 0.01 the AH step must BE the Newton step to 1e-6, got {prev_err:e}"
        );

        // And at the production α_min, with a radius far outside the step, the
        // constraint must be inactive and cost exactly one eigensolve.
        let step = solve_trust_region(&g, &mv, &diag, 1e6, &cfg).unwrap();
        assert!(
            !step.on_boundary,
            "a step far inside the radius must not report as on-boundary"
        );
        assert!(
            step.predicted < 0.0,
            "a step on a positive-definite Hessian must predict a decrease, got {}",
            step.predicted
        );
        assert_eq!(step.alpha, ALPHA_MIN, "an interior step must not search α");
        assert_eq!(step.shift_iterations, 1, "an interior step costs one solve");
    }

    /// The α parameterization, pinned: raising α must SHORTEN the step, and
    /// κ(α)/α must satisfy the level-shifted Newton equations (H − μI)κ = −g at
    /// every α.
    ///
    /// This is the test that catches the κ·α vs κ/α sign error. With the wrong
    /// scaling the norms come out INCREASING in α and the NR residual is
    /// nonzero for every α but the first.
    #[test]
    fn larger_alpha_shortens_the_step_monotonically() {
        // Indefinite H so the level shift is genuinely active.
        let h = vec![
            vec![-0.30, 0.05, 0.00],
            vec![0.05, 0.60, 0.10],
            vec![0.00, 0.10, 1.50],
        ];
        let g = vec![0.08, -0.05, 0.03];
        let diag = vec![-0.30, 0.60, 1.50];
        let mv = dense_matvec(h.clone());
        let cfg = TrahConfig {
            davidson_conv: 1e-13,
            ..TrahConfig::default()
        };

        let mut prev = f64::INFINITY;
        for &alpha in &[1.0, 2.0, 8.0, 64.0, 512.0] {
            let s = ah_solve(&g, &mv, &diag, alpha, &cfg).unwrap();
            assert!(
                s.norm < prev,
                "‖κ‖ must decrease with α: at α={alpha} got {} but previous was {prev}",
                s.norm
            );
            prev = s.norm;

            // (H − μI) κ = −g, to Davidson's accuracy.
            let hk = mv(&s.kappa).unwrap();
            let resid: f64 = (0..3)
                .map(|i| {
                    let v = hk[i] - s.level_shift * s.kappa[i] + g[i];
                    v * v
                })
                .sum::<f64>()
                .sqrt();
            assert!(
                resid < 1e-6,
                "κ(α)/α must solve the level-shifted Newton equations at α={alpha}: \
                 residual {resid:e}"
            );
        }
    }

    /// The trust region must actually BIND: with a radius well below the
    /// Newton step length, ‖κ‖ must land on the boundary, not beyond it.
    #[test]
    fn small_radius_puts_the_step_on_the_boundary() {
        let h = vec![
            vec![0.05, 0.0, 0.0],
            vec![0.0, 0.08, 0.0],
            vec![0.0, 0.0, 0.10],
        ];
        // The unconstrained Newton step is ~(−2, 1.25, −0.5), far outside Δ=0.2.
        let g = vec![0.1, -0.1, 0.05];
        let diag = vec![0.05, 0.08, 0.10];
        let mv = dense_matvec(h);
        let cfg = TrahConfig::default();
        let radius = 0.2;
        let step = solve_trust_region(&g, &mv, &diag, radius, &cfg).unwrap();
        assert!(
            step.norm <= radius * (1.0 + 1e-6),
            "the trust region must not be violated: ‖κ‖ = {} > Δ = {radius}",
            step.norm
        );
        assert!(
            step.norm >= radius * (1.0 - cfg.step_tol),
            "a constrained step must land ON the boundary, got ‖κ‖ = {} for Δ = {radius}",
            step.norm
        );
        assert!(
            step.on_boundary,
            "a constrained step must report on_boundary"
        );
        assert!(
            step.alpha > ALPHA_MIN,
            "a constrained step must have searched α, got α = {}",
            step.alpha
        );
    }

    /// Negative curvature: plain Newton would step UPHILL along the negative
    /// eigenvalue. AH must produce a descent direction anyway — that is the
    /// entire reason for the augmented formulation.
    #[test]
    fn negative_curvature_still_gives_a_descent_prediction() {
        let h = vec![
            vec![-0.5, 0.0, 0.0],
            vec![0.0, 1.0, 0.0],
            vec![0.0, 0.0, 2.0],
        ];
        let g = vec![0.05, 0.1, -0.02];
        let diag = vec![-0.5, 1.0, 2.0];
        let mv = dense_matvec(h);
        let cfg = TrahConfig::default();
        let step = solve_trust_region(&g, &mv, &diag, 0.3, &cfg).unwrap();
        assert!(
            step.level_shift <= -0.5,
            "AH must shift at or below the lowest (negative) Hessian eigenvalue −0.5, got μ = {}",
            step.level_shift
        );
        assert!(
            step.predicted < 0.0,
            "even on an indefinite Hessian the AH step must predict a decrease, got {}",
            step.predicted
        );
        let gk: f64 = g.iter().zip(step.kappa.iter()).map(|(a, b)| a * b).sum();
        assert!(
            gk < 0.0,
            "the step must be a descent direction (gᵀκ < 0), got {gk}"
        );
    }

    /// The two predicted-reduction formulas (Helmich-Paris Eqs. 18 and 19) are
    /// algebraically identical for an exact AH eigenpair. Their agreement is an
    /// INDEPENDENT check on the solve — Eq. 19 never touches the Hessian matvec
    /// used to build Eq. 18.
    #[test]
    fn both_predicted_reduction_formulas_agree() {
        let h = vec![
            vec![1.2, 0.3, 0.1],
            vec![0.3, 0.9, -0.2],
            vec![0.1, -0.2, 2.5],
        ];
        let g = vec![0.07, -0.04, 0.09];
        let diag = vec![1.2, 0.9, 2.5];
        let mv = dense_matvec(h);
        let cfg = TrahConfig {
            davidson_conv: 1e-13,
            ..TrahConfig::default()
        };
        for &radius in &[1e6, 0.05] {
            let s = solve_trust_region(&g, &mv, &diag, radius, &cfg).unwrap();
            assert!(
                s.predicted_residual < 1e-6,
                "Eq.18 ({}) and Eq.19 ({}) must agree at Δ={radius}: rel resid {:e}",
                s.predicted,
                s.predicted_cheap,
                s.predicted_residual
            );
        }
    }

    /// ρ bookkeeping: a step whose actual reduction matches the prediction is
    /// accepted; one that goes uphill is rejected and shrinks the radius.
    #[test]
    fn rho_accepts_a_good_step_and_rejects_an_uphill_one() {
        let cfg = TrahConfig::default();
        let mut st = TrahState::new(cfg);
        let r0 = st.radius();
        let s = mk_step(-1e-3);

        st.record_step(-100.0, &s);
        // Actual = −0.9e-3 ⇒ ρ = 0.9 > 0.75 ⇒ accept + grow.
        assert_eq!(st.assess(-100.0009), Some(TrahVerdict::Accepted));
        assert!(
            st.radius() > r0,
            "ρ = 0.9 must grow the radius: {} vs {r0}",
            st.radius()
        );

        // Uphill step: predicted down, actual up ⇒ ρ < 0 ⇒ reject + shrink.
        let r1 = st.radius();
        st.record_step(-100.0, &s);
        assert_eq!(st.assess(-99.5), Some(TrahVerdict::Rejected));
        assert!(
            st.radius() < r1,
            "a rejected step must contract the radius: {} vs {r1}",
            st.radius()
        );
        assert_eq!(st.rejected, 1);
    }

    /// The middle Fletcher branch: 0.25 < ρ ≤ 0.75 accepts and leaves the
    /// radius ALONE. Without this the two outer branches could both be
    /// satisfied by a rule that always moved the radius.
    #[test]
    fn a_middling_rho_accepts_and_leaves_the_radius_unchanged() {
        let mut st = TrahState::new(TrahConfig::default());
        let r0 = st.radius();
        let s = mk_step(-1e-3);
        st.record_step(-100.0, &s);
        // Actual = −0.5e-3 ⇒ ρ = 0.5.
        assert_eq!(st.assess(-100.0005), Some(TrahVerdict::Accepted));
        assert_eq!(
            st.radius().to_bits(),
            r0.to_bits(),
            "0.25 < ρ ≤ 0.75 must leave the radius bit-identical"
        );
    }

    /// The poor-but-positive branch: 0 < ρ ≤ 0.25 keeps the step but contracts.
    #[test]
    fn a_poor_rho_accepts_the_step_but_contracts() {
        let mut st = TrahState::new(TrahConfig::default());
        let r0 = st.radius();
        let s = mk_step(-1e-3);
        st.record_step(-100.0, &s);
        // Actual = −0.1e-3 ⇒ ρ = 0.1.
        assert_eq!(st.assess(-100.0001), Some(TrahVerdict::AcceptedPoor));
        assert!(st.radius() < r0, "a poor ρ must contract the radius");
        assert_eq!(st.accepted, 1, "a poor step is still ACCEPTED");
        assert_eq!(st.rejected, 0);
    }

    /// A prediction that is not a decrease can never yield a meaningful ρ, so
    /// it must be rejected rather than divided by.
    #[test]
    fn a_non_descent_prediction_is_rejected_not_divided_by() {
        let mut st = TrahState::new(TrahConfig::default());
        let bad = mk_step(0.0);
        st.record_step(-100.0, &bad);
        assert_eq!(st.assess(-100.1), Some(TrahVerdict::Rejected));
        assert!(
            st.last_rho.unwrap().is_infinite(),
            "a zero prediction must not produce a finite ρ by division"
        );
    }

    /// `assess` with nothing pending must be a no-op, not a phantom verdict.
    #[test]
    fn assess_without_a_pending_step_is_none() {
        let mut st = TrahState::new(TrahConfig::default());
        assert_eq!(st.assess(-100.0), None);
        assert_eq!(st.accepted, 0);
        assert_eq!(st.rejected, 0);
    }

    /// `clear_pending` must make a stale prediction unassessable, so a DIIS
    /// step's energy can never be scored against a TRAH step's model.
    #[test]
    fn clear_pending_drops_the_assessment() {
        let mut st = TrahState::new(TrahConfig::default());
        st.record_step(-100.0, &mk_step(-1e-3));
        assert!(st.has_pending());
        st.clear_pending();
        assert!(!st.has_pending());
        assert_eq!(st.assess(-99.0), None, "a cleared step must not be scored");
    }

    /// The radius must collapse (and report it) under repeated rejections, so
    /// the caller can fall back rather than take vanishing steps forever.
    #[test]
    fn repeated_rejections_collapse_the_radius() {
        let mut st = TrahState::new(TrahConfig::default());
        let s = mk_step(-1e-3);
        assert!(!st.collapsed());
        // 0.4 · 0.7ⁿ < 1e-4 needs n ≥ 24.
        for _ in 0..30 {
            st.record_step(-100.0, &s);
            st.assess(-99.0);
        }
        assert!(
            st.collapsed(),
            "repeated uphill steps must collapse the radius below the floor, got {}",
            st.radius()
        );
    }

    /// The radius must not grow without bound once the constraint goes inactive.
    #[test]
    fn the_radius_is_capped_at_radius_max() {
        let cfg = TrahConfig::default();
        let mut st = TrahState::new(cfg);
        let s = mk_step(-1e-3);
        for _ in 0..100 {
            st.record_step(-100.0, &s);
            st.assess(-100.001); // ρ = 1.0 ⇒ grow every time
        }
        assert!(
            st.radius() <= cfg.radius_max,
            "the radius must be capped at radius_max: {} > {}",
            st.radius(),
            cfg.radius_max
        );
    }

    /// Dimension mismatch between the gradient and the preconditioner diagonal
    /// is a caller bug that must Err, not index out of bounds inside Davidson.
    #[test]
    fn mismatched_diagonal_length_errors() {
        let mv = dense_matvec(vec![vec![1.0]]);
        assert!(solve_trust_region(&[0.1], &mv, &[1.0, 2.0], 0.5, &TrahConfig::default()).is_err());
    }

    /// A non-positive trust radius is meaningless and must Err rather than
    /// silently produce a zero step.
    #[test]
    fn non_positive_radius_errors() {
        let mv = dense_matvec(vec![vec![1.0]]);
        assert!(solve_trust_region(&[0.1], &mv, &[1.0], 0.0, &TrahConfig::default()).is_err());
        assert!(solve_trust_region(&[0.1], &mv, &[1.0], -1.0, &TrahConfig::default()).is_err());
        assert!(solve_trust_region(&[], &mv, &[], 1.0, &TrahConfig::default()).is_err());
    }

    /// `assess` must report "nothing pending" DISTINCTLY from "accepted", and a
    /// caller must not read `last_rho` without checking that Option.
    ///
    /// # The bug this pins
    ///
    /// The SCF loop originally wrote `.unwrap_or(TrahVerdict::Accepted)` and
    /// then traced `last_rho`, which PERSISTS across assessments. On RKS/PBE
    /// water that printed a frozen `rho = -60.519638` repeated across a
    /// reject/"accept" alternation that was not happening — the "accept" lines
    /// were iterations with nothing pending at all. A ρ repeating to the last
    /// digit is arithmetic, not measurement, and it disguised a real
    /// convergence defect as a different one.
    #[test]
    fn a_consumed_step_is_not_reassessable_and_none_is_not_acceptance() {
        let mut st = TrahState::new(TrahConfig::default());
        st.record_step(-100.0, &mk_step(-1e-3));
        let first = st.assess(-100.001);
        assert_eq!(first, Some(TrahVerdict::Accepted));
        let rho_after_first = st.last_rho;
        assert!(rho_after_first.is_some());

        // Second call with nothing pending: NOT a verdict.
        assert_eq!(
            st.assess(-99.0),
            None,
            "a second assess with nothing pending must return None, not a verdict \
             synthesised from a step that was already consumed"
        );
        // `last_rho` deliberately still holds the previous value — which is
        // precisely why callers must gate on the Option and never on last_rho.
        assert_eq!(
            st.last_rho.map(f64::to_bits),
            rho_after_first.map(f64::to_bits),
            "last_rho persists by design; the None above is the signal it is stale"
        );
        assert_eq!(
            st.accepted, 1,
            "the no-op assess must not count an acceptance"
        );
        assert_eq!(st.rejected, 0);
    }

    fn mk_step(predicted: f64) -> TrahStep {
        TrahStep {
            kappa: vec![0.1],
            norm: 0.1,
            level_shift: -0.1,
            alpha: 1.0,
            predicted,
            predicted_cheap: predicted,
            predicted_residual: 0.0,
            on_boundary: true,
            shift_iterations: 1,
        }
    }
}

/// `FERRIC_TRAH_RHO_TRACE` descriptor: per-step TRAH trust-ratio trace
/// (env-only debug toggle). Read in trah.rs and rhf.rs via [`trah_rho_trace`].
static TRAH_RHO_TRACE: ferric_core::config::ConfigVar<bool> = ferric_core::config::ConfigVar {
    env_name: "FERRIC_TRAH_RHO_TRACE",
    default: false,
    parse: ferric_core::config::parse_toggle,
    validate: ferric_core::config::accept_any,
};

/// Whether the TRAH trust-ratio trace is on. `FERRIC_TRAH_RHO_TRACE=1/true/on/yes`,
/// off for `0/false/off/no`/unset; a malformed value logs a warning and stays off.
pub(crate) fn trah_rho_trace() -> bool {
    TRAH_RHO_TRACE.toggle()
}

#[cfg(test)]
mod trah_rho_trace_tests {
    use super::TRAH_RHO_TRACE;

    #[test]
    fn trah_rho_trace_parses_like_every_other_toggle() {
        let env = |v: &'static str| move |_: &str| Some(v.to_string());
        let unset = |_: &str| None;
        assert!(!TRAH_RHO_TRACE.resolve(None, unset).unwrap().value);
        for on in ["1", "true", "on", "yes"] {
            assert!(TRAH_RHO_TRACE.resolve(None, env(on)).unwrap().value, "{on}");
        }
        // "0" used to turn the trace ON (the old code tested only is_ok()).
        for off in ["0", "false", "off", "no"] {
            assert!(
                !TRAH_RHO_TRACE.resolve(None, env(off)).unwrap().value,
                "{off}"
            );
        }
    }
}
