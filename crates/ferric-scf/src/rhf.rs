//! Closed-shell restricted Hartree-Fock (RHF) solver.
//!
//! Implements the Roothaan-Hall SCF procedure with DIIS convergence acceleration
//! and Schwarz-screened two-electron integral evaluation.

mod config;
#[cfg(test)]
mod construction_oracle;
mod convergence;
mod injection;
mod jk;
mod orthogonalizer;
mod pooled_jk;
mod state;
#[cfg(test)]
mod tests;

pub use config::{normalize_df_aux, RhfConfig, DF_AUX_OFF_SPELLINGS};
pub(crate) use convergence::{
    aufbau_by_design, density_settled, orthogonal_gradient_max, scf_converged, stall_detected,
    AufbauVeto, ConvergenceSignals, GradientVeto, VETO_MIN_ORBITAL_GRADIENT,
};
pub(crate) use injection::check_injection_shapes;
pub use injection::{validate_injected, InjectedConfigError, PeriodicInjection, XcBuilder};
pub(crate) use orthogonalizer::{
    canonical_orthogonalizer, canonical_orthogonalizer_from_eigh, lindep_thresh,
};
pub use pooled_jk::{
    build_jk, build_jk_with_pool, build_jk_with_pool_homogeneous, build_multi_jk,
    build_multi_jk_screened, pow2_normalizer,
};
pub(crate) use pooled_jk::{
    build_multi_jk_with_pool_homogeneous, build_response_jk_with_pool_homogeneous,
    build_spin_jk_with_pool_homogeneous, PooledPass,
};

use crate::direct_j::DirectJ;
use crate::direct_k::DirectK;
use crate::fock::{JBuilder, KBuilder};
use crate::guess::hcore_guess;
use crate::options::KBuilderKind;
use crate::rank_agree::{agree_ok, stage};
use crate::result::{ScfExit, ScfResult, Spin};
use crate::screening::SchwarzBounds;
#[cfg(test)]
use convergence::{gradient_veto_bound, veto_stalled_energy_diis, AUFBAU_CHECKS};
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use jk::{link_screen, prime_k_builders, RhfJk};
use ndarray::Array2;
#[cfg(test)]
use pooled_jk::{multi_density_abs_max, multi_group_size, stack_multi_densities};
use state::{RhfGate, RhfState};

/// The restricted f_xc response of an RKS second-order step (Newton, TRAH,
/// internal stability) at the closed-shell density `d`: the SCF's own
/// screened grid when `x` has one, else the dense kernel
/// ([`crate::rohf::restricted_fxc_response`]). One selection for all three,
/// so they analyse and step on the same Hessian model.
fn rks_fxc_response<'s>(
    x: &'s dyn ferric_dft::xc_trait::XcContribution,
    (mol, prep, config): (&Molecule, &PreparedBasis, &RhfConfig),
    d: &Array2<f64>,
) -> Result<Box<crate::rohf_newton::FxcResponse<'s>>, FerricError> {
    let name = config
        .xc
        .as_deref()
        .expect("an XC evaluator implies Some(xc)");
    crate::rohf::restricted_fxc_response(x, (mol, prep, config, name), d)
}

/// The SCF's own J/K builders, lent to a closed-shell second-order product
/// (Newton, TRAH, singlet/triplet stability) as a
/// [`crate::rhf_newton::ScfJkResponse`], so the response differentiates the
/// Fock this SCF builds.
///
/// `None` (the all-exact direct response) unless a fitted builder exists:
/// an RI-J or DF-K SCF lends it, plus the unfitted half of a mixed route:
/// `DirectJ` (DF-K + conventional J) or `DirectK` (DF-J + direct K). An SCF
/// with no fitted builder keeps the direct build bit for bit.
///
/// COSX is not lent (RIJCOSX keeps the direct K response). The
/// product would be consistent with the COSX Fock (FD-anchored in
/// `tests/mixed_route_response_fd.rs`), but one COSX K build costs more than
/// the combined direct J+K it would replace: measured 2026-11-11 at
/// C8H18/def2-TZVP (nbf 356, 93788 points, warmed builder), 15-16 s per SCF
/// `build_from_occ` and 15-22 s per response `build(δD)` against 13 s for the
/// direct build, so the HVP went 13.2 s → 17.0 s (RHF) and 24.0 s → 30-31 s
/// (UHF; 30.2-31.3 s over two runs); on water TRAH it took more products
/// (219 → 248), not fewer.
/// LinK is never lent either (its density-pair list is not linear in an
/// indefinite δD).
fn lend_scf_jk<'a, 'd>(
    df_j: Option<&'a mut crate::split_rij::RiJ<'d>>,
    df_k: Option<&'a mut crate::df_k::DfK<'d>>,
    direct_j: Option<&'a mut DirectJ<'d>>,
    direct_k: Option<&'a mut DirectK<'d>>,
) -> Option<crate::rhf_newton::ScfJkResponse<'a, 'd>> {
    if df_j.is_none() && df_k.is_none() {
        return None;
    }
    Some(
        crate::rhf_newton::ScfJkResponse::new(df_j, df_k)
            .with_unfitted_j(direct_j.map(|j| j as &'a mut (dyn JBuilder + 'd)))
            .with_unfitted_k(direct_k.map(|k| k as &'a mut (dyn KBuilder + 'd))),
    )
}

/// Post-convergence stability analysis for an RHF/RKS solution: BOTH the
/// internal (singlet) and the external (RHF→UHF, triplet) verdict.
///
/// Returns `(internal, external)` for
/// [`ScfResult::stability`](crate::result::ScfResult::stability) and
/// [`ScfResult::stability_external`](crate::result::ScfResult::stability_external).
///
/// Both are run because they are different operators answering different
/// questions, and a solution can be internally stable while externally a
/// saddle — water / 6-31G at r(OH) = 2.0 Å is exactly that (singlet
/// +1.9710e-2, triplet −3.0724e-1). Reporting only the internal verdict there
/// tells the user STABLE about a saddle point.
///
/// Called ONLY from `solve_rhf`'s converged exit and ONLY when
/// `config.check_stability` is set. A `None` means "not checked", per
/// [`crate::result::ScfResult::stability`] — the reference was not analysable
/// with the operator that exists — ALWAYS after printing why. The external
/// verdict is additionally `None` on any KS reference (no triplet XC kernel;
/// see [`crate::stability::StabilitySkip::TripletXcKernel`]) while the
/// internal verdict there is still computed.
///
/// # The KS trap this function exists to avoid
///
/// [`crate::rhf_newton::hessian_matvec`] takes an OPTIONAL `fxc` response
/// closure. Passing `None` on a KS reference does not fail; it silently
/// analyses the **HF** orbital Hessian at the **KS** density, producing a
/// λ_min for an operator nobody asked about, presented with the same
/// confidence as a correct one. So for `xc.is_some()` this function builds the
/// SAME f_xc response the RKS Newton path builds at the same restricted
/// reference (`rohf::restricted_fxc_response`: the SCF's screened grid with the
/// closed-shell total-ρ floor), and where that kernel cannot be
/// built or does not cover the functional (VV10) it SKIPS with a printed
/// reason rather than checking the wrong operator. τ-only meta-GGA takes
/// `FxcKernelStore::Mgga`. Proven, not asserted, by
/// `ks_reference_is_analysed_with_the_xc_kernel_not_the_hf_hessian`.
#[allow(clippy::too_many_arguments)]
fn stability_rhf<'r>(
    ctx: &ParallelContext,
    mol: &Molecule,
    prep: &PreparedBasis,
    bounds: &SchwarzBounds,
    config: &RhfConfig,
    c: &Array2<f64>,
    f: &Array2<f64>,
    d: &Array2<f64>,
    nocc: usize,
    xc: Option<&'r dyn ferric_dft::xc_trait::XcContribution>,
    k_mix: ferric_dft::xc_trait::KMix,
    ooc_budget: usize,
    (rsh, jk): (
        Option<&'r crate::rsh_response::RshResponse<'r>>,
        Option<&crate::rhf_newton::ScfJkResponse<'_, '_>>,
    ),
) -> (
    Option<crate::stability::StabilityResult>,
    Option<crate::stability::StabilityResult>,
) {
    if let Err(skip) = crate::stability::environment_is_analysable(config).and_then(|()| {
        crate::stability::ks_reference_is_analysable(config.xc.as_deref(), k_mix.omega)
    }) {
        eprintln!(
            "SCF stability: check requested but SKIPPED — {}. \
             ScfResult::stability and ScfResult::stability_external are both None (not \
             checked), which does NOT mean stable.",
            skip.reason()
        );
        return (None, None);
    }

    // The f_xc response, built exactly as the RKS Newton step builds it
    // (`rohf::restricted_fxc_response`: the SCF's screened grid, closed-shell
    // total-ρ floor; dense kernel only for an evaluator without a screened
    // grid). `None` only for pure HF.
    let has_xc = xc.is_some();
    let fxc_storage = if let Some(x) = xc {
        match rks_fxc_response(x, (mol, prep, config), d) {
            Ok(s) => Some(s),
            Err(e) => {
                eprintln!(
                    "SCF stability: check requested but SKIPPED — the f_xc response kernel could \
                     not be built ({e}), and analysing the HF Hessian at a KS density instead \
                     would be a wrong-operator verdict. ScfResult::stability and \
                     ScfResult::stability_external are both None."
                );
                return (None, None);
            }
        }
    } else {
        None
    };
    let fxc_ref: Option<&crate::rohf_newton::FxcResponse<'_>> = fxc_storage.as_deref();

    let f_mo = c.t().dot(f).dot(c);
    let inputs = crate::rhf_newton::RhfNewtonInputs {
        prep,
        bounds,
        c,
        f_mo: &f_mo,
        nocc,
        k_mix_sr: if has_xc { k_mix.sr } else { 1.0 },
        rsh,
        fxc: fxc_ref,
        thresh: config.integral_thresh,
        ooc_budget,
    };
    let internal = match crate::stability::rhf_internal_stability_jk(
        ctx,
        &inputs,
        jk,
        &config.stability_config(),
    ) {
        Ok(res) => {
            crate::stability::report_stability(&res, config.verbose);
            Some(res)
        }
        Err(e) => {
            eprintln!(
                "SCF stability: check requested but FAILED — {}: {e}. ScfResult::stability is \
                 None (not checked). The SCF result itself is unaffected.",
                crate::stability::StabilitySkip::AnalysisFailed.reason()
            );
            None
        }
    };

    // ── EXTERNAL (RHF→UHF, triplet) ──────────────────────────────────────
    // Run UNCONDITIONALLY alongside the internal check, never instead of it:
    // the two answer different questions and routinely disagree. Water/6-31G
    // at r(OH) = 2.0 Å is internally STABLE (+1.97e-2) and externally UNSTABLE
    // (−3.07e-1), so an internal-only `check_stability` reports a saddle as a
    // minimum. That is the defect this branch exists to close, pinned by
    // `scf_stability_external.rs::check_stability_populates_both_verdicts`.
    //
    // KS references are refused by `rhf_external_stability` itself (the
    // triplet XC kernel f_aa − f_ab does not exist here); the skip is printed
    // and the INTERNAL verdict above still stands.
    let external = if has_xc {
        eprintln!(
            "SCF stability: the RHF->UHF (external, triplet) check was SKIPPED — {}. \
             ScfResult::stability_external is None (not checked), which does NOT mean \
             stable. The internal (singlet) verdict above is unaffected.",
            crate::stability::StabilitySkip::TripletXcKernel.reason()
        );
        None
    } else {
        match crate::stability::rhf_external_stability_jk(
            ctx,
            &inputs,
            jk,
            &config.stability_config(),
        ) {
            Ok(res) => {
                crate::stability::report_stability(&res, config.verbose);
                Some(res)
            }
            Err(e) => {
                eprintln!(
                    "SCF stability: the RHF->UHF (external, triplet) check was requested but \
                     FAILED — {}: {e}. ScfResult::stability_external is None (not checked). \
                     The SCF result itself is unaffected.",
                    crate::stability::StabilitySkip::AnalysisFailed.reason()
                );
                None
            }
        }
    };

    (internal, external)
}

/// Resolve the 3-index memory budget in bytes by delegating to the single
/// unified resolver [`ferric_core::memory::resolve_budget_bytes`], so every
/// memory setting shares ONE precedence chain (TOML/config > env > auto):
/// 1. A non-zero `config_bytes` — an explicit caller choice (TOML `[memory]`
///    budget / config field / kwarg). **TOML/config overrides env.**
/// 2. `FERRIC_MEM_BUDGET_GB` env var (GiB).
/// 3. Legacy `FERRIC_OOC_BUDGET_GB` / `FERRIC_ERI3_BUDGET_GB` env vars (GiB).
/// 4. Auto: 0.8 × detected available RAM (keeps the DF-JK tensor IN RAM on a
///    box with adequate memory instead of spilling under a blind 2 GiB cap).
/// 5. 2 GiB fallback.
///
/// `0` is the unset sentinel (matches the unified resolver, which treats
/// `Some(0)` as "no explicit budget"). Callers with no budget pass `0`.
///
/// Shared by RHF/UHF/ROHF so the budget is honored uniformly across all
/// DF-J/DF-K construction sites. This function no longer reads any env var
/// itself — env fallback lives entirely in the unified resolver, so TOML can
/// never be silently overridden by `FERRIC_OOC_BUDGET_GB` (it previously was).
pub fn resolve_three_index_budget(config_bytes: usize) -> usize {
    ferric_core::memory::resolve_budget_bytes(set_three_index_budget(config_bytes))
}

/// [`RhfConfig::three_index_budget_bytes`] as a budget: `None` when unset (0).
pub(crate) fn set_three_index_budget(config_bytes: usize) -> Option<usize> {
    (config_bytes != 0).then_some(config_bytes)
}

/// Refuse a molecule whose multiplicity says it is open-shell.
///
/// `solve_rhf` occupies `nelec / 2` doubly-occupied orbitals and never read
/// `mol.multiplicity`. An odd electron count failed (as a misleading
/// `ScfConvergence { iterations: 0 }`), but an EVEN count with multiplicity
/// > 1 -- triplet water, triplet O2 -- converged the closed-shell SINGLET and
/// returned it as if it answered the question. Every closed-shell consumer
/// downstream (RI-MP2, MP3, SCS-MP2, CCSD, RKS, the Python `run_*`
/// functions) inherited that silent singlet. Measured before this guard:
/// water with multiplicity = 3, RI-MP2/STO-3G, returned -74.99874958 Ha, the
/// singlet's energy to every digit.
///
/// This is the single place the multiplicity was dropped, so it is the place
/// it is checked. Callers that want an open-shell reference use
/// [`crate::uhf::solve_uhf`] or [`crate::rohf::solve_rohf`] (both of which set
/// `RhfConfig::xc` for UKS/ROKS).
pub fn require_closed_shell(mol: &Molecule) -> Result<(), FerricError> {
    if mol.multiplicity == 1 {
        return Ok(());
    }
    Err(FerricError::General(format!(
        "closed-shell (restricted) SCF requested for a molecule with multiplicity {} \
         ({} electrons): RHF/RKS cannot represent unpaired electrons, and running it \
         anyway would return the closed-shell singlet. Use an open-shell reference \
         (UHF/UKS or ROHF/ROKS) for multiplicity > 1, or set multiplicity = 1 if the \
         singlet is what you want.",
        mol.multiplicity,
        mol.nelec()
    )))
}

/// Solve the closed-shell RHF equations for a molecule.
///
/// Uses the Roothaan-Hall procedure: build Fock matrix from density, diagonalize,
/// rebuild density, iterate until convergence. DIIS extrapolation accelerates
/// convergence. Returns `Ok(ScfResult)` whether or not it converges — check
/// `result.converged` / `result.exit` (`ScfExit::MaxIter` carries the
/// best-effort density/MOs from the final iteration). Returns
/// [`FerricError::General`] up front for an open-shell molecule
/// (`mol.multiplicity != 1`, see [`require_closed_shell`]) and
/// [`FerricError::ScfConvergence`] only for an odd electron count that
/// somehow carries multiplicity 1 (unreachable through `Molecule::parse_xyz`,
/// which validates parity).
///
/// # Examples
///
/// ```no_run
/// use ferric_core::{mol::Molecule, basis, parallel::ParallelContext};
/// use ferric_integrals::{basis_bridge::PreparedBasis, operator::Operator};
/// use ferric_scf::{rhf::{solve_rhf, RhfConfig}, screening::SchwarzBounds};
///
/// let mol = Molecule::parse_xyz("3\nwater\nO 0 0 0.117790\nH 0 0.755453 -0.471161\nH 0 -0.755453 -0.471161\n", 0, 1).unwrap();
/// let bs = basis::bundled("cc-pvdz").unwrap();
/// let prep = PreparedBasis::new(&mol, &bs).unwrap();
/// let op = Operator::coulomb();
/// let bounds = SchwarzBounds::compute(op, &prep).unwrap();
/// let ctx = ParallelContext::default();
/// let result = solve_rhf(&ctx, &mol, &prep, op, &bounds, &RhfConfig::default()).unwrap();
/// println!("{}", result); // prints energy, iterations, convergence
/// ```
pub fn solve_rhf(
    ctx: &ParallelContext,
    mol: &Molecule,
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    config: &RhfConfig,
) -> Result<ScfResult, FerricError> {
    crate::symmetric::require_symmetry_off(config, "solve_rhf")?;
    let first = solve_rhf_once(ctx, mol, prep, op, bounds, config)?;
    if !config.scf_stability_descent {
        // Knob off (the default): the single solve, returned untouched.
        return Ok(first);
    }
    let report = first.guess_basis.clone();
    let r = rhf_stability_descent(ctx, mol, prep, op, bounds, config, first);
    Ok(crate::basis2::carry_report(r, report))
}

/// Closed-shell RHF on caller-supplied `(S, h, V_nn)` and J/K builders.
///
/// `mol` supplies only the electron count; `prep` supplies only `nbasis`
/// (and must be the basis the injected matrices/builders are expressed in);
/// `op`/`bounds` are never read on this path. Config features that would
/// rebuild molecular integrals are rejected by [`validate_injected`].
///
/// Errors if `s`/`h` are not `(nbasis, nbasis)` or `vnn` is not finite.
pub fn solve_rhf_injected<'a>(
    ctx: &ParallelContext,
    mol: &Molecule,
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    config: &RhfConfig,
    inj: PeriodicInjection<'a>,
) -> Result<ScfResult, FerricError> {
    validate_injected(config)?;
    check_injection_shapes("solve_rhf_injected", &inj, prep.nbasis())?;
    solve_rhf_impl_recorded(ctx, mol, prep, op, bounds, config, Some(inj), None, None)
}

/// **Closed-shell RHF/RKS state selection** — the restricted counterpart of
/// `uhf::stability_descent`, gated by the same
/// [`RhfConfig::scf_stability_descent`] knob (default off) and needing
/// [`RhfConfig::check_stability`] for the verdict it acts on.
///
/// Given a converged solution whose RHF-internal (singlet) verdict is
/// UNSTABLE, rotate the MOs along the downhill eigenvector by each of
/// [`crate::uhf::DESCENT_STEPS`] radians (Cayley transform), rebuild the
/// closed-shell density `2 C_occ C_occᵀ` from the rotated MOs, re-converge from
/// it with an otherwise identical config, and keep the LOWEST converged result
/// strictly below the incumbent. Repeats up to
/// [`crate::uhf::MAX_DESCENT_ROUNDS`] times. The step sizes are the UHF ones and
/// carry the same measured caveat: steps of ≤ 0.5 rad were seen to fall back
/// into the saddle's own DIIS basin, so the sweep reaches ~1 rad and takes the
/// lowest result, not the first success.
///
/// This is internal (singlet) state selection only: it never breaks spin
/// symmetry. An RHF→UHF (triplet) instability is a different operator, not
/// analysed here.
///
/// MEASURED motivation: N2 at r = 1.60 Å / def2-SVP. MINAO + every rung of the
/// default ladder converges to a saddle at −108.4825600107 (singlet λ_min
/// −0.0654, doubly degenerate) that is 19.06 mHa above the stable RHF minimum
/// −108.5016165203 PySCF reaches with `newton()` + `stability()`
/// (`tests/validation_scf_ladder.rs`).
///
/// # Failure policy (same as UHF)
///
/// Every failure mode returns the INPUT solution unchanged after printing why:
/// not converged, no verdict, smeared occupations, a step that does not
/// converge, or one that lands higher. The descent can only lower the energy or
/// leave the result bit-identical.
fn rhf_stability_descent(
    ctx: &ParallelContext,
    mol: &Molecule,
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    config: &RhfConfig,
    first: ScfResult,
) -> ScfResult {
    use crate::stability::StabilityVerdict;
    use crate::uhf::{accepts_candidate, rotate_mos, DESCENT_STEPS, MAX_DESCENT_ROUNDS};

    if !first.converged {
        eprintln!(
            "RHF stability descent: SKIPPED — the SCF did not converge, so the orbital \
             Hessian would be evaluated at a non-stationary point."
        );
        return first;
    }
    if config.smearing_sigma.is_some() {
        eprintln!(
            "RHF stability descent: SKIPPED — Fermi smearing is on, so the occupations are \
             fractional and the integer-occupation orbital Hessian does not describe this state."
        );
        return first;
    }
    let nocc = (mol.nelec() / 2) as usize;
    let mut best = first;
    // Candidates run without the hand-off (their tensors would sit beside
    // the slot's); once descent starts the first solve's tensor is dropped,
    // and the gradient recomputes.
    let cand_config = crate::raw_handoff::without_handoff(config);
    for round in 1..=MAX_DESCENT_ROUNDS {
        let Some(st) = best.stability.as_ref() else {
            eprintln!(
                "RHF stability descent: SKIPPED — no stability verdict is available \
                 (RhfConfig::check_stability is off, or the analysis was skipped for a \
                 stated reason). Set check_stability = true alongside \
                 scf_stability_descent. The solution is returned as converged, which does \
                 NOT mean it is the lowest state."
            );
            return best;
        };
        let verdict = st.verdict();
        let lmin = st.lowest_eigenvalue;
        if verdict != StabilityVerdict::Unstable {
            if round == 1 && config.verbose {
                eprintln!(
                    "RHF stability descent: the converged solution is {} (lambda_min = \
                     {lmin:+.4e}); no descent taken.",
                    verdict.label()
                );
            }
            return best;
        }
        let v = st.eigenvector_alpha.clone();
        eprintln!(
            "RHF stability descent (round {round}): the converged solution at E = {:.8} is \
             a SADDLE (lambda_min = {lmin:+.4e}); following the downhill eigenvector.",
            best.energy
        );

        crate::raw_handoff::clear_slot(config);
        let mut improved: Option<ScfResult> = None;
        for &step in &DESCENT_STEPS {
            let c_rot = rotate_mos(&best.mos_alpha, &v, nocc, step);
            let c_occ = c_rot.slice(ndarray::s![.., ..nocc]);
            let d0 = 2.0 * c_occ.dot(&c_occ.t());
            let mut cfg = cand_config.clone();
            cfg.init_guess_density = Some(d0);
            let cand = match solve_rhf_once(ctx, mol, prep, op, bounds, &cfg) {
                Ok(c) if c.converged => c,
                Ok(c) => {
                    eprintln!(
                        "RHF stability descent: step {step} did not converge (E = {:.8}); \
                         discarded.",
                        c.energy
                    );
                    continue;
                }
                Err(e) => {
                    eprintln!("RHF stability descent: step {step} failed ({e:?}); discarded.");
                    continue;
                }
            };
            if accepts_candidate(
                cand.energy,
                best.energy,
                improved.as_ref().map(|b| b.energy),
            ) {
                improved = Some(cand);
            }
        }

        match improved {
            Some(c) => {
                eprintln!(
                    "RHF stability descent (round {round}): reached a LOWER state, \
                     E = {:.8} (was {:.8}, dE = {:.8} Ha)",
                    c.energy,
                    best.energy,
                    best.energy - c.energy
                );
                best = c;
            }
            None => {
                eprintln!(
                    "RHF stability descent (round {round}): the solution is a saddle \
                     (lambda_min = {lmin:+.4e}) but NO step reached a lower state. Returning \
                     the saddle, which is therefore NOT established as the lowest state."
                );
                return best;
            }
        }
    }
    eprintln!(
        "RHF stability descent: still descending after {MAX_DESCENT_ROUNDS} rounds; \
         returning the lowest found (E = {:.8}). It is NOT established as the bottom.",
        best.energy
    );
    best
}

/// One closed-shell SCF solve, no state selection. [`solve_rhf`] is this plus
/// the opt-in [`rhf_stability_descent`].
pub(crate) fn solve_rhf_once(
    ctx: &ParallelContext,
    mol: &Molecule,
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    config: &RhfConfig,
) -> Result<ScfResult, FerricError> {
    solve_rhf_routed(ctx, mol, prep, op, bounds, config, None)
}

/// The point-group-blocked solve (see [`crate::symmetric`]); `mol`/`prep`/
/// `bounds` are already in the symmetry frame.
pub(crate) fn solve_rhf_blocked(
    ctx: &ParallelContext,
    mol: &Molecule,
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    config: &RhfConfig,
    spec: &crate::symmetric::SymmetrySpec,
) -> Result<ScfResult, FerricError> {
    solve_rhf_impl_recorded(ctx, mol, prep, op, bounds, config, None, Some(spec), None)
}

/// A density-dependent closed-shell Fock term for [`solve_rhf_with_hook`]:
/// called with the TOTAL density `D` every iteration, it returns `(E, V)`,
/// the term's energy and its potential `V = ∂E/∂D` (`(nbasis, nbasis)`,
/// symmetric).
pub type RhfFockHook<'a> =
    &'a mut dyn FnMut(&Array2<f64>) -> Result<(f64, Array2<f64>), FerricError>;

/// Closed-shell RHF/RKS with one extra density-dependent term:
///
/// ```text
/// F = F_rhf/rks + V,   E = E_rhf/rks + E_hook,   (E_hook, V) = hook(D)
/// ```
///
/// `V` is added to the Fock matrix before DIIS sees it and `E_hook` sits
/// outside the `½Tr[D(h + F)]` trace, exactly as V_xc/E_xc do, so the
/// converged energy is variational in the hooked functional when `V` is the
/// derivative of `E_hook`. Settings that build an orbital Hessian
/// (Newton/SOSCF, TRAH, AURORA, stability) or block by symmetry would not
/// see the hook and are refused by [`validate_fock_hook`].
pub fn solve_rhf_with_hook(
    ctx: &ParallelContext,
    mol: &Molecule,
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    config: &RhfConfig,
    hook: RhfFockHook<'_>,
) -> Result<ScfResult, FerricError> {
    validate_fock_hook(config)?;
    solve_rhf_routed(ctx, mol, prep, op, bounds, config, Some(hook))
}

/// Add `hook(d)`'s potential to `f` and return its energy (0 without a hook).
fn apply_fock_hook(
    hook: Option<&mut RhfFockHook<'_>>,
    d: &Array2<f64>,
    f: &mut Array2<f64>,
) -> Result<f64, FerricError> {
    let Some(h) = hook else {
        return Ok(0.0);
    };
    let (e, v) = h(d)?;
    if v.dim() != f.dim() || !e.is_finite() {
        return Err(FerricError::General(format!(
            "solve_rhf_with_hook: hook returned V of shape {:?} (expected {:?}) and E = {e}",
            v.dim(),
            f.dim()
        )));
    }
    *f += &v;
    Ok(e)
}

/// Reject every `RhfConfig` setting a Fock hook cannot honour
/// ([`solve_rhf_with_hook`], [`crate::uhf::solve_uhf_with_hook`],
/// [`crate::rohf::solve_rohf_with_hook`]), naming the first offending field.
/// Each one builds an orbital Hessian or a blocked solve that never calls
/// the hook.
pub fn validate_fock_hook(config: &RhfConfig) -> Result<(), FerricError> {
    let refused = [
        (
            config.symmetry || config.irrep_nelec.is_some(),
            "symmetry",
            "the point-group-blocked solve does not call the hook",
        ),
        (
            config.newton_trigger > 0.0,
            "newton_trigger",
            "the Newton orbital Hessian does not include the hook",
        ),
        (
            config.ah_trigger > 0.0,
            "ah_trigger",
            "the augmented-Hessian step does not include the hook",
        ),
        (
            config.aurora.enabled,
            "aurora.enabled",
            "the AURORA curvature model does not include the hook",
        ),
        (
            config.trah_trigger.is_some(),
            "trah_trigger",
            "the TRAH orbital Hessian does not include the hook",
        ),
        (
            config.check_stability || config.scf_stability_descent,
            "check_stability",
            "the stability Hessian does not include the hook",
        ),
    ];
    match refused.iter().find(|r| r.0) {
        Some((_, field, reason)) => Err(FerricError::General(format!(
            "RhfConfig.{field} is not supported with a Fock hook: {reason}"
        ))),
        None => Ok(()),
    }
}

/// The molecular closed-shell solve, routed through the secondary-basis
/// guess when [`RhfConfig::guess_basis`] applies: the projected density
/// becomes the explicit starting density, so the Fock projection's
/// build-and-diagonalise step is this solve's first iteration.
///
/// A Fock `hook` acts on the TARGET solve only. It is defined in the target
/// basis's AO space, so the secondary-basis SCF and the Fock projection
/// (both [`crate::basis2`]) never see it: the guess is the un-hooked one,
/// and the hooked solve starts from it.
fn solve_rhf_routed(
    ctx: &ParallelContext,
    mol: &Molecule,
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    config: &RhfConfig,
    hook: Option<RhfFockHook<'_>>,
) -> Result<ScfResult, FerricError> {
    if !crate::basis2::applies(config, false) {
        return solve_rhf_impl_recorded(ctx, mol, prep, op, bounds, config, None, None, hook);
    }
    use crate::basis2::GuessOutcome;
    let mut cfg = config.clone();
    cfg.guess_basis = None;
    // Declined (secondary SCF unconverged): the default guess, report kept.
    let report =
        match crate::basis2::build(ctx, mol, prep, bounds, config, crate::basis2::ScfKind::Rhf)? {
            GuessOutcome::Projected(g) => {
                cfg.init_guess_density = Some(g.rhf_density((mol.nelec() / 2) as usize));
                g.report
            }
            GuessOutcome::Declined(report) => report,
        };
    let mut r = solve_rhf_impl_recorded(ctx, mol, prep, op, bounds, &cfg, None, None, hook)?;
    r.guess_basis = Some(report);
    Ok(r)
}

/// Title of the `FERRIC_TIMING` phase table printed by `solve_rhf_impl`:
/// "RKS" when an XC functional is configured or injected, else "RHF", with
/// " (free-atom guess)" appended inside an internal sub-solve (the MINAO
/// guess's free-atom SCFs, see `runlog::in_sub_solve`). Nested tables are
/// retitled, never suppressed, so none disappears.
fn phase_table_title(config: &RhfConfig, injected_xc: bool) -> &'static str {
    phase_table_title_for(Spin::Restricted, config, injected_xc)
}

/// The phase-table title of a `spin` solve: the solver label (`RHF` ..
/// `ROKS`), marked when the solve is a free-atom guess sub-solve.
pub(crate) fn phase_table_title_for(
    spin: Spin,
    config: &RhfConfig,
    injected_xc: bool,
) -> &'static str {
    let ks = config.xc.is_some() || injected_xc;
    let label = match (spin, ks) {
        (Spin::Restricted, false) => ["RHF", "RHF (free-atom guess)"],
        (Spin::Restricted, true) => ["RKS", "RKS (free-atom guess)"],
        (Spin::Unrestricted, false) => ["UHF", "UHF (free-atom guess)"],
        (Spin::Unrestricted, true) => ["UKS", "UKS (free-atom guess)"],
        (Spin::RestrictedOpen, false) => ["ROHF", "ROHF (free-atom guess)"],
        (Spin::RestrictedOpen, true) => ["ROKS", "ROKS (free-atom guess)"],
    };
    label[usize::from(crate::runlog::in_sub_solve())]
}

/// The molecular closed-shell XC contribution [`solve_rhf`] builds for
/// `config`: `None` when `config.xc` is `None` (Hartree-Fock), otherwise a
/// `KsXc` on `config.dft_grid` / `config.nlc_grid` with `config.xc_omega` and
/// the caller's memory budget. Shared with [`ks_vxc_closed`] so a post-SCF
/// V_xc is evaluated with exactly the functional and grids the SCF used.
///
/// `deferred_on`: `Some(ctx)` builds the SCF's evaluator, storage deferred to
/// `driver::commit_xc` and the grid batches distributed over `ctx`'s ranks
/// (every XC call then runs on every rank: see `KsXc::new_deferred_on`);
/// `None` builds a committed, single-rank (replicated) evaluator for one-off
/// callers that may run on any subset of ranks.
pub(crate) fn molecular_ks_xc(
    mol: &Molecule,
    bs: &ferric_core::basis::BasisSet,
    config: &RhfConfig,
    deferred_on: Option<&ParallelContext>,
) -> Result<Option<ferric_dft::ks::KsXc>, FerricError> {
    let Some(name) = config.xc.as_deref() else {
        return Ok(None);
    };
    let crate::ks_gradient::KsGradGrids { main, nlc } =
        crate::ks_gradient::KsGradGrids::from_config(config);
    // Thread the caller's `[memory] budget_gb` into the grid AO cache --
    // the largest single allocation in a DFT job. This used to call the
    // UNbudgeted `new_with_omega`, which resolves from env/auto-detect
    // and so silently DISCARDED `config.three_index_budget_bytes`. The
    // budgeted constructor existed for exactly this and had ZERO
    // production callers; its own doc records the symptom ("Setting
    // `budget_gb = 4` on a 64 GB box still sized the grid cache against
    // ~51 GB"), i.e. the documented primary knob did nothing while
    // FERRIC_MEM_BUDGET_GB worked. 0 means unset, matching
    // `rhf::resolve_three_index_budget`.
    let budget = (config.three_index_budget_bytes != 0).then_some(config.three_index_budget_bytes);
    let built = if let Some(ranks) = deferred_on {
        ferric_dft::ks::KsXc::new_deferred_on(
            ranks,
            (mol, bs, name),
            (&main, &nlc),
            config.xc_omega,
            budget,
        )
    } else {
        ferric_dft::ks::KsXc::new_with_omega_budgeted(
            mol,
            bs,
            name,
            &main,
            &nlc,
            config.xc_omega,
            budget,
        )
    };
    built
        .map(Some)
        .map_err(|e| e.into_ferric(&format!("KsXc init for {name}")))
}

/// Closed-shell `(E_xc, V_xc)` of the total density `d` (tr(D S) = N), with
/// the functional, grids, ω and memory budget `solve_rhf` uses for `config`.
///
/// `V_xc` is everything the KS SCF adds to the Fock matrix through its XC
/// contribution: the semilocal (LDA/GGA/meta-GGA, incl. the τ term) potential
/// and, for a VV10 functional, the nonlocal V_nl. It EXCLUDES exact exchange:
/// for a global hybrid it is only the DFT part (the fraction of semilocal
/// exchange the functional keeps), not −½·a·K; for a range-separated hybrid
/// the semilocal exchange in it is the short-range-attenuated one, and the
/// −½(c_sr·K_SR + c_lr·K_LR) term is not included. Pinned against the SCF's
/// own Fock matrix by `ks_vxc_tests`.
/// `E_xc` is the matching energy on the same grid.
///
/// Errors when `config.xc` is `None` (no functional, so no V_xc).
pub fn ks_vxc_closed(
    mol: &Molecule,
    bs: &ferric_core::basis::BasisSet,
    config: &RhfConfig,
    d: &Array2<f64>,
) -> Result<(f64, Array2<f64>), FerricError> {
    use ferric_dft::xc_trait::XcContribution;
    let ks = molecular_ks_xc(mol, bs, config, None)?.ok_or_else(|| {
        FerricError::General("ks_vxc_closed: config.xc is None (no functional)".to_string())
    })?;
    let mut v = Array2::<f64>::zeros(d.raw_dim());
    let e = ks.add_xc(d, &mut v);
    Ok((e, v))
}

/// [`solve_rhf_impl`] plus its precision provenance record
/// ([`ScfResult::precision`]): the per-kernel counter delta over this solve.
/// The record observes only; it changes no number.
#[allow(clippy::too_many_arguments)]
fn solve_rhf_impl_recorded(
    ctx: &ParallelContext,
    mol: &Molecule,
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    config: &RhfConfig,
    inj: Option<PeriodicInjection<'_>>,
    sym: Option<&crate::symmetric::SymmetrySpec>,
    hook: Option<RhfFockHook<'_>>,
) -> Result<ScfResult, FerricError> {
    let probe = ferric_core::gpu::provenance::PrecisionProbe::start();
    let xc = crate::result::xc_record(
        config.xc.as_deref(),
        inj.as_ref().is_some_and(|i| i.xc.is_some()),
    );
    let mut r = solve_rhf_impl(ctx, mol, prep, op, bounds, config, inj, sym, hook)?;
    r.precision = probe.finish(ferric_core::gpu::provenance::SCF_KERNELS);
    r.xc = xc;
    r.relativistic = config.relativistic;
    r.xc_grids = crate::ks_gradient::KsGradGrids::record(config);
    Ok(r)
}

/// Shared body of [`solve_rhf`] (`inj = None`, byte-identical to the
/// pre-injection solver) and [`solve_rhf_injected`] (`inj = Some`, config
/// already validated).
///
/// The solve runs as named stages that own their state:
///
/// - setup: the XC contribution and exchange mix, the shared environment
///   ([`crate::driver::prepare`]), the guess ([`rhf_initial_density`]), the
///   J/K route and fitters ([`RhfRoute`]), the pluggable K, the
///   orthogonalizer, and the builders ([`RhfJk::new`]);
/// - one iteration: the Fock build ([`RhfJk::build_fock`]), the energy
///   ([`RhfState::energy`]), the commutator and its report
///   ([`RhfState::measure`]), then the orbital update: TRAH, AURORA or
///   Newton ([`RhfState::second_order_step`]), else DIIS, the level shift,
///   the diagonalization and the occupation ([`RhfState::diis_step`]);
/// - the convergence and ladder decision ([`RhfState::gate`]);
/// - finalization: [`RhfState::converged`] (final diagonalization,
///   stability, COSX final grid, result) or [`RhfState::nonconverged`].
///
/// Opt-in per-phase timing (`FERRIC_TIMING=1`; inert otherwise — no clock
/// read, no allocation). Declared before the one-time SETUP stages so they
/// are covered too: they sit outside the SCF loop but inside this solve's
/// wall time, and a table that omits them attributes their cost to nothing.
/// The guard prints the table when this function returns, so EVERY exit
/// (converged, MaxIter, Diverged, Stalled, `?`) reports, not just the ones
/// that remember to. Timers bracket whole calls only (see
/// ferric_core::timing's placement rule). Untimed on purpose: the TRAH,
/// AURORA and Newton orbital steps (they skip DIIS and the diagonalization,
/// so their cost is simply absent from the table rather than folded into
/// another label) and the converged-exit extras (final diagonalization,
/// stability analysis, COSX final grid).
///
/// Every region is bracketed with `begin`/`stop` tokens rather than wrapped
/// in a `time(|| ..)` closure: the timed statements stay textually identical
/// to the untimed code (so the disabled path is trivially the same
/// arithmetic). A `?` between `begin` and `stop` drops that one sample; the
/// guard still reports everything recorded before it.
#[allow(clippy::too_many_arguments)]
fn solve_rhf_impl(
    ctx: &ParallelContext,
    mol: &Molecule,
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    config: &RhfConfig,
    inj: Option<PeriodicInjection<'_>>,
    sym: Option<&crate::symmetric::SymmetrySpec>,
    mut hook: Option<RhfFockHook<'_>>,
) -> Result<ScfResult, FerricError> {
    // Refuse an open-shell molecule BEFORE any work. See `require_closed_shell`.
    require_closed_shell(mol)?;
    crate::mom::check_reference(config, "RHF", false)?;
    crate::incore_jk::begin_scf(bounds);
    // The response, Newton and stability builds on these bounds follow the
    // SCF's contraction rotation (`direct_jk::gc_rotation::GcSlot`).
    bounds.gc.set_request(config.gc_rotation);
    // ... and its J/K digest (`quartet_scatter::DigestSlot`).
    bounds.digest.set(config.jk_digest);
    // ... and its shared-primitive kernel (`direct_jk::gc_kernel`).
    bounds.gc_kernel.set(config.gc_kernel);
    // Split the injection: (S, h, V_nn) go to the shared env builder, the J/K
    // builders are driven in the iteration loop. All `None` on the molecular
    // path.
    let (pre_env, mut inj_jk, inj_xc) = crate::driver::split_injection(inj);

    // Build the XC contribution once. None for pure HF. Built FIRST so the
    // shared driver env can size the RSH fitter pair from k_mix, and so the
    // J/K route can see hybrid/RSH-ness. It takes its memory only
    // at `driver::commit_xc` (in `RhfJk::new`), after RI-J/K setup.
    let xc_contrib: Option<Box<dyn ferric_dft::xc_trait::XcContribution>> =
        molecular_ks_xc(mol, prep.basis_set(), config, Some(ctx))?
            .map(|ks| Box::new(ks) as Box<dyn ferric_dft::xc_trait::XcContribution>);
    // Injected (periodic) KS: validate_injected guarantees `xc_contrib` is
    // None there, so the two sources never coexist.
    let k_mix = crate::driver::resolve_k_mix(
        inj_xc.as_deref(),
        || xc_contrib.as_ref().map(|x| x.k_mix()).unwrap_or_default(),
        "solve_rhf_injected",
    )?;
    // The injected K is consumed unless an injected pure functional (a = 0)
    // multiplies it by zero; then it is never built (as the molecular
    // `k_consumed` gate does for pure DFT).
    let inj_k_consumed = inj_xc.is_none() || k_mix.sr > 0.0;

    let mut phases = ferric_core::timing::PhaseAccumulator::new()
        .report_on_drop(phase_table_title(config, inj_xc.is_some()));

    // Shared geometry-only environment: S, hcore(+ECP, +external), V_nn
    // (+external), COSMO/PCM contexts, resolved memory budget, RSH fitters.
    // One construction serving all six SCF variants — see crate::driver.
    let env = crate::driver::prepare_timed(
        &mut phases,
        ctx,
        mol,
        prep,
        config,
        &k_mix,
        pre_env,
        crate::driver::xc_plan(xc_contrib.as_deref()),
    )?;
    if config.check_stability || config.scf_stability_descent {
        crate::driver::refuse_exact_sr(&env, "stability analysis")?;
        crate::rsh_lr::refuse_nondefault(config, k_mix.omega, "stability analysis")?;
    }
    let rsh_response = crate::driver::rsh_response((ctx, prep), &env, k_mix);
    let n = prep.nbasis();
    let nocc = rhf_nocc(mol)?;
    let d = rhf_initial_density(&mut phases, mol, prep, config, &env, nocc)?;

    // RHF extrapolates with `step` (α-only), so two matrices per subspace
    // entry; an ADIIS/EDIIS flavor additionally keeps an EnergyDiis pair live
    // alongside the Pulay history (DiisDriver::new forces switch_thresh to 0
    // for Pulay, so a pure-Pulay run correctly charges nothing extra).
    crate::driver::warn_if_diis_history_large(
        "RHF",
        n,
        config.diis_size,
        crate::diis::DiisHistoryShape::SingleSpin,
        config.diis_flavor != crate::diis::DiisFlavor::Pulay && config.diis_switch_thresh > 0.0,
        env.ooc_budget,
    );
    let (route, df_j, df_k) = RhfRoute::resolve(
        &mut phases,
        (ctx, mol, op, prep, config),
        &env,
        k_mix,
        xc_contrib.is_some(),
    )?;

    // `LinkBound::SchwarzRef` applies whichever refinement the wrapped value
    // carries — CSB's Eq. (8) `min` for `csb_m`, CSAM's multiplicative factor
    // for `csam_x`, and plain Schwarz (bitwise) for neither. Wrapping BOTH the
    // fresh LinK bound (`link_screen`) and the fallback to the caller's
    // `bounds` in the same adapter gives `build_pluggable_k` one
    // monomorphization, and makes the caller's `bounds` carry the refinement
    // into LinK on the paths that reach here without a fresh bound (COSX,
    // which reads no bound at all).
    let link_schwarz = link_screen(route.pluggable_k, op, prep, config)?;
    if let Some(ls) = &link_schwarz {
        // LinK follows the SCF's contraction-rotation request and its
        // shared-primitive kernel setting, as DirectJ/K do.
        ls.gc.copy_request_from(&bounds.gc);
        ls.gc_kernel.copy_from(&bounds.gc_kernel);
    }
    let link_bound =
        crate::screening::LinkBound::SchwarzRef(link_schwarz.as_ref().unwrap_or(bounds));
    // Optional COSX grid schedule (`CosxConfig::schedule`, default off): the
    // first builder is then on the coarse grid and `before_k_build` swaps in
    // the production one. Without a schedule this is exactly
    // `build_pluggable_k(.., &config.cosx, ..)`.
    let k_args = crate::cosx_schedule::KBuilderArgs {
        kind: route.pluggable_k,
        ctx,
        mol,
        prep,
        link_bound: &link_bound,
        op,
        cosx: &config.cosx,
        integral_thresh: config.integral_thresh,
        ooc_budget: env.ooc_budget,
    };
    let (cosx_sched, mut k_builder) = crate::cosx_schedule::start_with_builder(&k_args)?;
    prime_k_builders(&mut k_builder, &mut inj_jk, &d);

    // Canonical orthogonalizer X = U_kept · diag(1/sqrt(λ_kept)), shape (n × m),
    // dropping eigenvectors of S with λ < LINDEP_THRESH (near-linear-dependence).
    // For well-conditioned S, m == n and X reproduces existing energies; see
    // canonical_orthogonalizer / diagonalize for the padding-back-to-n convention.
    let orth_t = phases.begin("setup:orthogonalizer");
    let x = canonical_orthogonalizer(&env.s)?;
    // Fock diagonalizer: global by default, per-irrep under point-group blocking.
    let diag = crate::symmetric::FockDiag::new(sym, &env.s, crate::symmetric::PlainDiag::Rect(&x))?;
    phases.stop(orth_t);

    let mut jk = RhfJk::new(
        (ctx, prep, bounds, config),
        &env,
        k_mix,
        &route,
        (df_j, df_k),
        (cosx_sched, k_builder),
        (inj_jk, inj_xc, inj_k_consumed),
        xc_contrib,
    )?;
    jk.rsh_lr =
        crate::rsh_lr::RshLr::new(ctx, mol, prep, config, bounds, k_mix.omega, env.ooc_budget)?;
    // Mixed `dfj-pack`/`dfk-occ` builds only while the density moves, and an
    // f64 exit (see `crate::jk_ladder`); inert unless one is requested.
    let jk_ladder = crate::driver::jk_ladder(jk.df_j.is_some(), jk.df_k.is_some(), &env);
    let inp = RhfInputs {
        ctx,
        mol,
        prep,
        bounds,
        config,
        env: &env,
        rsh_response: rsh_response.as_ref(),
        x: &x,
        diag: &diag,
        k_mix,
        nocc,
        effective_level_shift: crate::driver::effective_level_shift(config),
        route,
    };
    let mut st = RhfState::new(&inp, d);

    for iter in 1..=config.max_iter {
        // The interrupt check and the COSX schedule are rank-local steps
        // before this iteration's first collective (inside the Fock build).
        // Their outcome is settled in the Fock vote below rather than by an
        // early return, which would leave the other ranks in that first
        // collective: the build runs regardless (an interrupt makes the
        // builders skip their quartet work, and a failed schedule switch
        // keeps the previous, collective-free COSX builder), then the vote
        // fails every rank.
        // COSX grid schedule: a pending coarse -> production switch rebuilds
        // the builder and restarts DIIS here, before this iteration's K.
        let head = ctx.check_interrupted().and_then(|()| {
            crate::cosx_schedule::before_k_build(
                &mut jk.cosx_sched,
                iter,
                &mut jk.k_builder,
                &mut st.diis,
                &k_args,
            )
        });
        // One target-Hamiltonian J/K build happens below, unconditionally, on
        // every pass of this loop. Ticking here (rather than at each of the four
        // builder branches) keeps the count builder-independent, which is what
        // makes it comparable across DIIS and AURORA runs. Auxiliary-curvature
        // work is deliberately NOT counted here.
        crate::aurora::TARGET_JK_BUILDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // Each stage ends with rank-local work after its last collective
        // (Fock assembly; the hook and solvent terms): agreed, so a rank that
        // fails there never leaves the others in the broadcast below.
        let fock = jk.build_fock(&inp, &mut st, (iter, &jk_ladder), &mut phases);
        let e_xc_joined = agree_ok(ctx, head.and(fock), stage::SCF_FOCK_BUILD)?;
        let energy = st.energy(&inp, &mut jk, e_xc_joined, hook.as_mut(), &mut phases);
        let energy = agree_ok(ctx, energy, stage::SCF_ENERGY_STAGE)?;
        // Timed only where it broadcasts (several ranks), so a one-rank
        // phase table has no empty row.
        let hold_t = ctx
            .reduces()
            .then(|| phases.begin("hold_root_state"))
            .flatten();
        let energy = st.hold_root_state(ctx, energy);
        phases.stop(hold_t);
        let err_max = st.measure(&inp, &jk, iter, energy, &mut phases);
        jk.lr_reset_diis(&mut st.diis);
        let gate = st.gate(&inp, &mut jk, (iter, &jk_ladder), energy, err_max)?;
        match jk.lr_gate(gate) {
            RhfGate::Iterate => {}
            RhfGate::Redo => continue,
            RhfGate::Stop(exit) => {
                let cosx = crate::cosx_schedule::record(&jk.cosx_sched);
                return Ok(st.nonconverged(&inp, &jk, (exit, energy, iter), cosx));
            }
            RhfGate::Converged(exit) => return st.converged(&inp, &mut jk, exit, energy, iter),
        }
        st.mon.note_energy(energy);
        if crate::trah::trah_rho_trace() {
            let dnorm = st.d.iter().map(|x| x * x).sum::<f64>().sqrt();
            eprintln!(
                "TRAH-ITER-TRACE: iter={iter} E={energy:.12} |D|={dnorm:.12} err_max={err_max:.3e}"
            );
        }
        if !st.aufbau_veto.skip_second_order(&mut st.trah)
            && st.second_order_step(&inp, &mut jk, iter, energy, err_max)?
        {
            continue;
        }
        st.diis_step(&inp, iter, energy, err_max, &mut phases)?;
    }
    // Loop exhausted without convergence. Return the best-effort density so a
    // ladder can carry it forward; the caller checks `converged`.
    let cosx = crate::cosx_schedule::record(&jk.cosx_sched);
    let last = (ScfExit::MaxIter, st.mon.prev_e, config.max_iter);
    Ok(st.nonconverged(&inp, &jk, last, cosx))
}

/// Electron pairs of a closed-shell molecule (an odd count is refused).
fn rhf_nocc(mol: &Molecule) -> Result<usize, FerricError> {
    let nelec = mol.nelec();
    if nelec % 2 != 0 {
        return Err(FerricError::ScfConvergence {
            iterations: 0,
            last_energy: 0.0,
        });
    }
    Ok((nelec / 2) as usize)
}

/// The guess stage, timed as `setup:guess`. Initial density: explicit
/// override > SAD (default) > hcore. SAD is the default because the bare
/// hcore guess diverges on heavy-atom closed shells (COSe/C2H3Br); if SAD
/// fails to build (e.g. a free-atom solve doesn't converge) we fall back to
/// hcore rather than aborting the whole SCF.
fn rhf_initial_density(
    phases: &mut ferric_core::timing::PhaseAccumulator,
    mol: &Molecule,
    prep: &PreparedBasis,
    config: &RhfConfig,
    env: &crate::driver::ScfEnv<'_>,
    nocc: usize,
) -> Result<Array2<f64>, FerricError> {
    let guess_t = phases.begin("setup:guess");
    let d = if let Some(d0) = config.init_guess_density.as_ref() {
        d0.clone()
    } else if config.use_sad_guess {
        // MINAO projection guess (no per-element free-atom SCF for heavy atoms;
        // GWH atomic-hcore block for Z≥21/g-function elements). Falls back to
        // hcore if it fails. The `use_sad_guess` field name is retained for
        // API/config compatibility but now selects MINAO.
        match crate::driver::minao_or_report("RHF", mol, prep) {
            Some(d_minao) => d_minao,
            None => hcore_guess(&env.s, &env.h, nocc)?,
        }
    } else {
        hcore_guess(&env.s, &env.h, nocc)?
    };
    phases.stop(guess_t);
    Ok(d)
}

/// The J/K route of one RHF solve (`fock_assembly::resolve_jk_route`, one
/// decision for all three solvers; its module doc tabulates every case) and
/// the gates derived from it.
///
/// J and K are four-centre unless `df_j_aux` / `df_k_aux` name a fit. The RI-J
/// error of PBE/STO-3G against four-centre J is 0.28 kcal/mol for water, 1.16
/// for benzene and 9.5 for a 71-atom drug molecule.
///
/// A K that never reaches F is not built: a pure functional's (k_mix = 0)
/// and the main DfK of a range-separated one (its exchange comes from the
/// SR/LR fitters `driver::prepare` built). MEASURED on danuglipron (71
/// atoms) PBE/STO-3G before that gate: setup:df_fitters 91 s and jk_build
/// 33 s, most of it the unused K. With `k_builder = "cosx"` COSX replaces the
/// ω = 0 DF-K (RIJCOSX; a named `df_k_aux` next to it is refused) and DF-J
/// keeps its own resolution.
struct RhfRoute {
    /// Whether the K written into `k_buf` ever reaches F. Narrower than
    /// `k_consumed`: an RSH functional consumes exact exchange, but from its
    /// own SR/LR fitters (`dfk_sr`/`dfk_lr`, built by `driver::prepare`), so
    /// the F assembly never reads `k_buf` when ω > 0. True exactly for pure
    /// HF (k_mix = {1, 1, 0}) and ω = 0 hybrids.
    k_buf_consumed: bool,
    /// A pluggable K builder (LinK or COSX) is only consumed on the non-DF
    /// path or beside DF-J (see the branch structure of
    /// [`RhfJk::build_fock`]): when DF-K is active it would be built and then
    /// silently ignored, so `JkRoute::construct_k` warns and skips
    /// construction.
    df_any: bool,
    /// The pluggable K builder this run constructs, if any.
    pluggable_k: Option<KBuilderKind>,
    /// The builders that produced the energy, for the analytic gradient.
    df_jk_route: Option<crate::result::DfJkRoute>,
}

impl RhfRoute {
    /// Resolve the route and build its density-fitted Coulomb (RI-J) /
    /// exchange (RI-K): 3-center tensor(s) + metric(s) once, sharing one
    /// `PreparedBasis` when the J and K aux names agree (see `build_df_jk`) —
    /// the common case since both default to the same JK-fit basis. Under
    /// MPI, `new_banded(Some(ctx))` stripes the aux band across ranks so each
    /// rank builds/holds only its band of B (memory scales with rank count);
    /// size-1 / non-MPI is byte-identical to the serial path.
    #[allow(clippy::type_complexity)]
    fn resolve<'a>(
        phases: &mut ferric_core::timing::PhaseAccumulator,
        (ctx, mol, op, prep, config): (
            &'a ParallelContext,
            &Molecule,
            Operator,
            &PreparedBasis,
            &RhfConfig,
        ),
        env: &crate::driver::ScfEnv<'_>,
        k_mix: ferric_dft::xc_trait::KMix,
        functional: bool,
    ) -> Result<
        (
            Self,
            Option<crate::split_rij::RiJ<'a>>,
            Option<crate::df_k::DfK<'a>>,
        ),
        FerricError,
    > {
        let jk_route = crate::fock_assembly::resolve_jk_route(
            config,
            crate::fock_assembly::JkExchange { functional, k_mix },
        )?;
        // Whether the SCF actually consumes an exact-exchange matrix. True for
        // pure HF (no functional) and for hybrids / RSH. FALSE for a pure
        // functional (LDA/GGA such as PBE), where k_mix is all-zero and any K
        // built would be multiplied by 0 and thrown away. Gates both the
        // exchange-builder construction and the per-iteration K build, so pure
        // DFT never pays for exact exchange it does not use.
        let k_consumed = jk_route.k_consumed;
        let k_buf_consumed = k_consumed && k_mix.omega == 0.0;
        // A DF-K the route dropped (a pure functional's named fit, an RSH
        // functional's main DfK) still selects the DF ROUTING for J: with
        // conventional J (`df_j_aux = Some("")`) and a requested-but-unused DF-K,
        // the run takes the `df_any` branch (DirectJ + DfK) rather than the
        // combined DirectJK path, which would build a 4-centre K for a functional
        // that has no use for it.
        let df_k_skipped = jk_route.k_own_route && jk_route.k_aux.is_none();
        let (df_j, df_k, df_jk_route) = crate::driver::build_df_fitters(
            phases,
            ctx,
            mol,
            op,
            prep,
            config,
            &jk_route,
            env,
            functional.then_some(k_mix),
        )?;
        let df_any = df_j.is_some() || df_k.is_some() || df_k_skipped;
        let pluggable_k = jk_route.construct_k(config.k_builder);
        let route = RhfRoute {
            k_buf_consumed,
            df_any,
            pluggable_k,
            df_jk_route,
        };
        Ok((route, df_j, df_k))
    }
}

/// What one RHF solve reads and never changes: the caller's inputs, the shared
/// environment, the orthogonalizer, the exchange mix and the occupation.
struct RhfInputs<'r, 'e> {
    ctx: &'r ParallelContext,
    mol: &'r Molecule,
    prep: &'r PreparedBasis,
    bounds: &'r SchwarzBounds,
    config: &'r RhfConfig,
    env: &'r crate::driver::ScfEnv<'e>,
    /// See [`crate::driver::rsh_response`].
    rsh_response: Option<&'r crate::rsh_response::RshResponse<'r>>,
    /// The canonical orthogonalizer (`canonical_orthogonalizer`).
    x: &'r Array2<f64>,
    diag: &'r crate::symmetric::FockDiag<'r>,
    k_mix: ferric_dft::xc_trait::KMix,
    nocc: usize,
    /// Meta-GGA default virtual-block level shift (see
    /// `driver::effective_level_shift`).
    effective_level_shift: f64,
    route: RhfRoute,
}

/// `FERRIC_SCF_TRACE` descriptor: per-iteration SCF convergence trace (env-only
/// debug toggle). Read at several sites in rhf/uhf/guess via [`scf_trace`].
static SCF_TRACE: ferric_core::config::ConfigVar<bool> = ferric_core::config::ConfigVar {
    env_name: "FERRIC_SCF_TRACE",
    default: false,
    parse: ferric_core::config::parse_toggle,
    validate: ferric_core::config::accept_any,
};

/// Whether the per-iteration SCF trace is on. `FERRIC_SCF_TRACE=1/true/on/yes`,
/// off for `0/false/off/no`/unset; a malformed value logs a warning and stays off.
pub(crate) fn scf_trace() -> bool {
    SCF_TRACE.toggle()
}

/// `FERRIC_SCF_JXC_OVERLAP` descriptor: run the RI-J build and the XC digest
/// concurrently in the closed-shell SCF (default on; `0` forces the sequential
/// order). Bitwise identical either way; the switch exists for the
/// equivalence test and for timing the two stages separately.
static SCF_JXC_OVERLAP: ferric_core::config::ConfigVar<bool> = ferric_core::config::ConfigVar {
    env_name: "FERRIC_SCF_JXC_OVERLAP",
    default: true,
    parse: ferric_core::config::parse_toggle,
    validate: ferric_core::config::accept_any,
};

/// Count of closed-shell SCF iterations whose J build and XC digest ran
/// overlapped (`FERRIC_SCF_JXC_OVERLAP`). Process-global; for tests, which
/// compare deltas around a single solve to prove the overlapped arm ran.
#[doc(hidden)]
pub static JXC_OVERLAP_BUILDS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);
