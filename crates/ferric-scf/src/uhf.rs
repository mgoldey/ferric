//! Unrestricted Hartree-Fock (UHF) solver.
//!
//! Parallels `rhf.rs` but tracks independent α/β densities, Fock matrices, and
//! DIIS streams. Uses J built from D_total = D_α + D_β and K built per spin.

use crate::direct_j::DirectJ;
use crate::direct_k::DirectK;
use crate::fock::{JBuilder, KBuilder};
use crate::guess::hcore_guess;
use crate::options::KBuilderKind;
use crate::rank_agree::{agree_ok, stage};
use crate::result::{ScfExit, ScfResult, Spin};
use crate::rhf::{validate_injected, InjectedConfigError, PeriodicInjection, RhfConfig};
use crate::screening::SchwarzBounds;
use ferric_solve::diis::Diis;

use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ndarray::Array2;

/// UHF configuration mirrors RHF (separate type for forward extensibility).
pub type UhfConfig = RhfConfig;

/// In-place modifier applied to the (α, β) Fock matrices each SCF iteration —
/// the hook cDFT uses to add its constraint potential. `None` for plain UHF.
pub type UhfFockMod<'a> = &'a dyn Fn(&mut Array2<f64>, &mut Array2<f64>);

/// Solve unrestricted Hartree-Fock equations for a molecule.
///
/// Uses `mol.charge` and `mol.multiplicity` to determine α/β electron counts.
/// The initial guess is built from a single hcore diagonalization; symmetry is
/// broken by occupying fewer β orbitals than α (or by a small HOMO/LUMO mixing
/// when nocc_a == nocc_b).
pub fn solve_uhf(
    ctx: &ParallelContext,
    mol: &Molecule,
    prep: &PreparedBasis,
    bounds: &SchwarzBounds,
    config: &UhfConfig,
) -> Result<ScfResult, FerricError> {
    solve_uhf_with_guess(ctx, mol, prep, bounds, config, None)
}

/// UHF with optional caller-supplied initial MOs.
///
/// `initial_mos` lets the caller provide a directed starting point (e.g.
/// neutral RHF MOs for a cation calculation, to avoid landing in a
/// doublet-excited basin from the symmetric hcore guess). Pass `None`
/// for the default hcore guess.
///
/// The provided `c_a`/`c_b` must have shape (nbasis, nbasis) and span
/// the AO basis; only the first `nocc_α`/`nocc_β` columns are used as
/// the occupied set.
pub fn solve_uhf_with_guess(
    ctx: &ParallelContext,
    mol: &Molecule,
    prep: &PreparedBasis,
    bounds: &SchwarzBounds,
    config: &UhfConfig,
    initial_mos: Option<(&Array2<f64>, &Array2<f64>)>,
) -> Result<ScfResult, FerricError> {
    err_if_unconverged(solve_uhf_best_effort(
        ctx,
        mol,
        prep,
        bounds,
        config,
        initial_mos,
    )?)
}

/// Reject every `UhfConfig` feature [`solve_uhf_injected`] cannot honour,
/// naming the first offending field: everything [`validate_injected`] refuses
/// for RHF (DF/pluggable K, XC, Newton/TRAH/AURORA, the MINAO guess without an
/// explicit density, external potential, COSMO/PCM/polarizable,
/// `check_stability`), plus the UHF-only `scf_stability_descent` (the descent
/// re-runs the MOLECULAR solver from rotated MOs and needs the molecular
/// stability Hessian). Checked after the RHF list, so a config that sets both
/// reports the RHF field.
pub fn validate_injected_uhf(config: &UhfConfig) -> Result<(), InjectedConfigError> {
    validate_injected(config)?;
    if config.scf_stability_descent {
        return Err(InjectedConfigError {
            field: "scf_stability_descent",
            reason: "the descent re-solves with the molecular J/K and needs the molecular \
                     stability Hessian (prep/bounds)",
        });
    }
    Ok(())
}

/// Open-shell UHF on caller-supplied `(S, h, V_nn)` and J/K builders — the
/// Gamma-point periodic entry, Stage 4 (`reference/pbc/FINDINGS.md`
/// "Iteration 6"). Mirrors [`crate::rhf::solve_rhf_injected`]:
///
/// * `mol` supplies only the electron count, charge and multiplicity; `prep`
///   only `nbasis`; `bounds` is never read for integrals on this path (it is
///   required by the shared body's signature, like `solve_rhf_injected`'s).
/// * J = `inj.j` on `D_α + D_β`; K_σ = the SAME `inj.k`, called per spin as
///   `update_density(D_σ)` then `build(D_σ)` (the pluggable-K sequence of
///   the molecular path). F_σ = h + J − K_σ. Any Madelung term lives in the
///   K builder and is linear in D, so NO per-spin factor is applied here.
///   `build_from_occ` is never called on this path.
/// * Guess: `initial_mos` (per-spin MOs, as [`solve_uhf_with_guess`]) >
///   `config.init_guess_density` (spin-summed; split `D/2` per spin and the
///   guess Fock `h + J[D] − K[D/2]` is built with the INJECTED builders) >
///   the core guess (diagonalize the injected `h`, exactly the molecular
///   `use_sad_guess = false` path). The molecular `rhf::build_jk` / MINAO
///   guess is never called. The closed-shell β HOMO/LUMO mixing (0.1 rad when
///   `nocc_α == nocc_β`) is applied as on the molecular path.
/// * Kohn-Sham (Stage 5, FINDINGS "Iteration 10"): with `inj.xc = Some(x)`
///   (which must report [`crate::rhf::XcBuilder::supports_polarized`]) and
///   `a = x.exact_exchange_fraction()` ∈ [0, 1],
///
///   ```text
///   F_σ = h + J[D_α + D_β] − a·K_inj(D_σ) + V_σ,   (E_xc, V_α, V_β) = x.build_polarized(D_α, D_β)
///   E   = ½ Σ_σ Tr[D_σ (h + F_σ − V_σ)] + E_xc + V_nn
///   ```
///
///   — the molecular `UksXcContribution::add_xc_uks` convention. The injected
///   K carries any Madelung term and is linear in D_σ, so it rides on the
///   exact-exchange part only, with NO per-spin ½. For `a = 0` the injected K
///   is never built. The injected guess Fock has no XC (it is a guess).
///
/// Errors (typed, by name) on any config field [`validate_injected_uhf`]
/// refuses, on an `xc` builder without spin-polarized support or with `a`
/// outside [0, 1], on wrong-shape `s`/`h` or non-finite `vnn`, and — like
/// [`solve_uhf`] — when the SCF does not converge.
///
/// Exchange-divergence caveat (Ewald trap, FINDINGS Iteration 6): at Gamma
/// `v_M S D_σ S` lowers every occupied level by `v_M`, so a state that is
/// non-aufbau without the Madelung term can be self-consistent with it. This
/// function does not know `v_M`; `ferric_pbc::uhf::gamma_uhf` reports the
/// per-spin gap against it and offers the staged (none → ewald) start. With a
/// hybrid the shift (and the trap window) is `a·v_M`; `ferric_pbc::dft::gamma_uks`
/// checks the occupation-aware per-spin gap against it.
pub fn solve_uhf_injected<'a>(
    ctx: &ParallelContext,
    mol: &Molecule,
    prep: &PreparedBasis,
    bounds: &SchwarzBounds,
    config: &UhfConfig,
    inj: PeriodicInjection<'a>,
    initial_mos: Option<(&Array2<f64>, &Array2<f64>)>,
) -> Result<ScfResult, FerricError> {
    validate_injected_uhf(config).map_err(|e| {
        FerricError::General(format!(
            "solve_uhf_injected: RhfConfig.{} is not supported with injected S/h/J/K: {}",
            e.field, e.reason
        ))
    })?;
    crate::rhf::check_injection_shapes("solve_uhf_injected", &inj, prep.nbasis())?;
    if let Some(x) = inj.xc.as_ref() {
        if !x.supports_polarized() {
            return Err(FerricError::General(
                "solve_uhf_injected: PeriodicInjection.xc does not support spin-polarized \
                 evaluation (XcBuilder::supports_polarized() is false): the injected UKS path \
                 needs XcBuilder::build_polarized (e.g. ferric_pbc::dft::PeriodicXc)"
                    .into(),
            ));
        }
    }
    err_if_unconverged(solve_uhf_impl_recorded(
        ctx,
        mol,
        prep,
        bounds,
        config,
        initial_mos,
        None,
        Some(inj),
        None,
        None,
    )?)
}

/// The virtual-block level-shift terms `shift · S P_v S` per spin, with
/// `P_v = C_v C_vᵀ` from the previous orbitals. Serial section (outside any
/// rayon region): runs at the serial BLAS thread count.
fn virtual_level_shift_terms(
    c_a: &Array2<f64>,
    c_b: &Array2<f64>,
    nocc_a: usize,
    nocc_b: usize,
    s: &Array2<f64>,
    shift: f64,
) -> (Array2<f64>, Array2<f64>) {
    ferric_integrals::blas_threads::with_blas_threads(
        ferric_integrals::blas_threads::opt_in_blas_threads(),
        || {
            crate::blas_probe::record(&crate::blas_probe::UHF_LEVEL_SHIFT);
            let c_av = c_a.slice(ndarray::s![.., nocc_a..]);
            let c_bv = c_b.slice(ndarray::s![.., nocc_b..]);
            let p_av: Array2<f64> = c_av.dot(&c_av.t());
            let p_bv: Array2<f64> = c_bv.dot(&c_bv.t());
            (shift * s.dot(&p_av).dot(s), shift * s.dot(&p_bv).dot(s))
        },
    )
}

/// The error variant carries no text: say why a run whose density settled
/// still failed (the orbital-gradient veto refused it), when it did.
fn note_vetoed_nonconvergence(r: &ScfResult) {
    let Some(v) = r.convergence.and_then(|c| c.gradient_vetoes) else {
        return;
    };
    eprintln!(
        "UHF: not converged after {} iterations; the density settled but the \
         orbital-gradient veto refused it {} time(s) (last at iteration {}, \
         gradient {:.3e} > {:.1e})",
        r.iterations, v.count, v.last_iteration, v.last_orbital_gradient, v.bound
    );
}

/// [`note_vetoed_nonconvergence`] for the non-aufbau veto.
fn note_non_aufbau_nonconvergence(r: &ScfResult) {
    let Some(v) = r.convergence.and_then(|c| c.non_aufbau_refusals) else {
        return;
    };
    eprintln!(
        "UHF: not converged after {} iterations; the density settled but was refused {} \
         time(s) because the occupied orbitals were not the lowest (last at iteration {}, \
         first-order energy change {:.3e} Ha, tolerance {:.1e})",
        r.iterations, v.count, v.last_iteration, v.last_energy_drop, v.tol
    );
}

/// Convert a non-converged best-effort result into the historical hard error.
fn err_if_unconverged(r: ScfResult) -> Result<ScfResult, FerricError> {
    if r.converged {
        Ok(r)
    } else {
        note_vetoed_nonconvergence(&r);
        note_non_aufbau_nonconvergence(&r);
        Err(FerricError::ScfConvergence {
            iterations: r.iterations,
            last_energy: r.energy,
        })
    }
}

/// UHF that returns its best-effort state instead of erroring when it fails.
///
/// Returns `Ok` with `converged: false` (and `exit` describing why) when the SCF does
/// not converge, keeping the final density and MOs. This is what an open-shell
/// convergence ladder needs: a failed rung's density becomes the next rung's guess.
///
/// **Callers must check `converged`.** Prefer [`solve_uhf`] unless you are
/// specifically implementing restart/escalation logic.
pub fn solve_uhf_best_effort(
    ctx: &ParallelContext,
    mol: &Molecule,
    prep: &PreparedBasis,
    bounds: &SchwarzBounds,
    config: &UhfConfig,
    initial_mos: Option<(&Array2<f64>, &Array2<f64>)>,
) -> Result<ScfResult, FerricError> {
    let first = solve_uhf_fockmod(ctx, mol, prep, bounds, config, initial_mos, None)?;
    if !config.scf_stability_descent {
        return Ok(first);
    }
    let report = first.guess_basis.clone();
    let r = stability_descent(ctx, mol, prep, bounds, config, first);
    Ok(crate::basis2::carry_report(r, report))
}

/// Step sizes tried when following a downhill eigenvector, in radians.
///
/// NOT a guess. Measured in the sibling cDFT lane on
/// `test/cdft-constrained-stability`: steps ε ≤ 0.5 rad fall straight back into
/// the saddle's own DIIS basin even though those rotations demonstrably LOWER
/// the energy, and only ~1 rad escapes. A ladder probing only small steps would
/// wrongly conclude the eigenvector is useless. The smaller entries are kept so
/// a system where a gentler step suffices is not over-rotated past its minimum,
/// and the sweep takes the LOWEST result rather than the first success.
pub(crate) const DESCENT_STEPS: [f64; 3] = [0.4, 0.8, 1.2];

/// Maximum descent rounds. Each round is one Davidson eigensolve plus up to
/// `DESCENT_STEPS.len()` full SCF re-converges, bounding the worst case at a
/// small multiple of the undescended solve.
pub(crate) const MAX_DESCENT_ROUNDS: usize = 3;

/// **Unconstrained UHF state selection.** Given a converged UHF solution, check
/// whether it is a SADDLE of the orbital Hessian and, if so, follow the
/// downhill eigenvector and re-converge from there, keeping the lowest result.
///
/// Gated by [`crate::rhf::RhfConfig::scf_stability_descent`], which defaults
/// **off** — see that field's doc for why this default differs from
/// `cdft_stability_descent`'s.
///
/// # Failure policy
///
/// Every failure mode returns the INPUT solution unchanged, after printing why.
/// A descent that cannot be computed, does not re-converge, or lands HIGHER
/// must never make the answer worse than not having tried, so this function can
/// only ever improve on `first` or leave it exactly alone.
fn stability_descent(
    ctx: &ParallelContext,
    mol: &Molecule,
    prep: &PreparedBasis,
    bounds: &SchwarzBounds,
    config: &UhfConfig,
    first: ScfResult,
) -> ScfResult {
    if !first.converged {
        eprintln!(
            "SCF stability descent: SKIPPED — the SCF did not converge, so the orbital \
             Hessian would be evaluated at a non-stationary point and its eigenvalues \
             would not be a stability verdict at all."
        );
        return first;
    }
    // The descent needs a stability verdict, and the verdict is only computed
    // when `check_stability` is set. Rather than silently computing one behind
    // the user's back (which would make the cost of this knob invisible), say
    // so: the two knobs are meant to be set together.
    let mut best = first;
    for round in 1..=MAX_DESCENT_ROUNDS {
        let Some(st) = best.stability.as_ref() else {
            eprintln!(
                "SCF stability descent: SKIPPED — no stability verdict is available \
                 (RhfConfig::check_stability is off, or the analysis was skipped for a \
                 stated reason). Set check_stability = true alongside \
                 scf_stability_descent. The solution is returned as converged, which does \
                 NOT mean it is the lowest state."
            );
            return best;
        };
        let verdict = st.verdict();
        let lmin = st.lowest_eigenvalue;
        if verdict != crate::stability::StabilityVerdict::Unstable {
            if round == 1 && config.verbose {
                eprintln!(
                    "SCF stability descent: the converged solution is {} (lambda_min = \
                     {lmin:+.4e}); no descent taken.",
                    verdict.label()
                );
            }
            return best;
        }
        let va = st.eigenvector_alpha.clone();
        let Some(vb) = st.eigenvector_beta.clone() else {
            eprintln!(
                "SCF stability descent: the verdict is UNSTABLE (lambda_min = {lmin:+.4e}) \
                 but carries no beta eigenvector block, so the UHF rotation cannot be \
                 built. Returning the saddle."
            );
            return best;
        };
        eprintln!(
            "SCF stability descent (round {round}): the converged solution at E = {:.8} is \
             a SADDLE (lambda_min = {lmin:+.4e}); following the downhill eigenvector.",
            best.energy
        );

        let (nocc_a, nocc_b) = match nocc_ab(mol) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("SCF stability descent: cannot resolve occupations ({e:?})");
                return best;
            }
        };
        let Some(cb0) = best.mos_beta.clone() else {
            eprintln!("SCF stability descent: the solution carries no beta MOs; returning it.");
            return best;
        };

        // Candidates run without the hand-off (their tensors would sit beside
        // the slot's); once descent starts the first solve's tensor is
        // dropped, and the gradient recomputes.
        crate::raw_handoff::clear_slot(config);
        let cand_config = crate::raw_handoff::without_handoff(config);
        let mut improved: Option<ScfResult> = None;
        for &step in &DESCENT_STEPS {
            let g_a = rotate_mos(&best.mos_alpha, &va, nocc_a, step);
            let g_b = rotate_mos(&cb0, &vb, nocc_b, step);
            let cand = match solve_uhf_fockmod(
                ctx,
                mol,
                prep,
                bounds,
                &cand_config,
                Some((&g_a, &g_b)),
                None,
            ) {
                Ok(c) if c.converged => c,
                Ok(c) => {
                    eprintln!(
                        "SCF stability descent: step {step} did not converge (E = {:.8}); \
                         discarded.",
                        c.energy
                    );
                    continue;
                }
                Err(e) => {
                    eprintln!("SCF stability descent: step {step} failed ({e:?}); discarded.");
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
                    "SCF stability descent (round {round}): reached a LOWER state, \
                     E = {:.8} (was {:.8}, dE = {:.8} Ha = {:.4} eV)",
                    c.energy,
                    best.energy,
                    best.energy - c.energy,
                    (best.energy - c.energy) * 27.211_386_245_988
                );
                best = c;
            }
            None => {
                eprintln!(
                    "SCF stability descent (round {round}): the solution is a saddle \
                     (lambda_min = {lmin:+.4e}) but NO step reached a lower state. Returning \
                     the saddle, which is therefore NOT established as the lowest state."
                );
                return best;
            }
        }
    }
    eprintln!(
        "SCF stability descent: still descending after {MAX_DESCENT_ROUNDS} rounds; \
         returning the lowest found (E = {:.8}). It is NOT established as the bottom.",
        best.energy
    );
    best
}

/// Should a descended candidate replace the best-so-far?
///
/// Only if it is strictly BELOW both the incumbent and any better candidate
/// already found this round. Strict `<` throughout, so an exactly equal energy
/// does not churn the answer.
///
/// Extracted rather than inlined for the reason the sibling cDFT lane
/// documented: inline, this guard is UNREACHABLE by the suite, because on the
/// systems tested every descended candidate happens to be lower — so deleting
/// it leaves everything GREEN. It is the entire reason the descent cannot make
/// an answer worse than not having tried, so it is tested directly. See
/// `descent_never_accepts_a_higher_state`.
pub(crate) fn accepts_candidate(cand_e: f64, best_e: f64, improved_e: Option<f64>) -> bool {
    cand_e < best_e && improved_e.is_none_or(|b| cand_e < b)
}

/// Test-visible alias for [`accepts_candidate`], so the guard can be exercised
/// from an integration test rather than only through a path that never reaches
/// its `false` branch. Behaviour is the function itself, not a copy of it.
#[doc(hidden)]
pub fn accepts_candidate_for_test(cand_e: f64, best_e: f64, improved_e: Option<f64>) -> bool {
    accepts_candidate(cand_e, best_e, improved_e)
}

/// (nocc_α, nocc_β) from the molecule's charge and multiplicity.
pub(crate) fn nocc_ab(mol: &Molecule) -> Result<(usize, usize), FerricError> {
    let nelec = mol.nelec() as i64;
    let two_s = mol.multiplicity as i64 - 1;
    if two_s < 0 || nelec < two_s || (nelec - two_s) % 2 != 0 {
        return Err(FerricError::General(format!(
            "UHF descent: incompatible nelec={nelec} and multiplicity={}",
            mol.multiplicity
        )));
    }
    Ok((
        ((nelec + two_s) / 2) as usize,
        ((nelec - two_s) / 2) as usize,
    ))
}

/// Rotate MOs by `exp(κ)` for the antisymmetric κ built from the occ→virt
/// block `k_ov` scaled by `eps`, via the Cayley transform
/// `(I − κ/2)⁻¹ (I + κ/2)` — orthogonality-preserving to machine precision.
pub(crate) fn rotate_mos(
    c: &Array2<f64>,
    k_ov: &Array2<f64>,
    nocc: usize,
    eps: f64,
) -> Array2<f64> {
    let n = c.nrows();
    let mut kappa = Array2::<f64>::zeros((n, n));
    for (ir, a) in (nocc..n).enumerate() {
        for i in 0..nocc {
            if ir >= k_ov.nrows() || i >= k_ov.ncols() {
                continue;
            }
            let v = eps * k_ov[(ir, i)];
            kappa[(a, i)] = v;
            kappa[(i, a)] = -v;
        }
    }
    // A singular (I − κ/2) cannot happen for antisymmetric κ (its eigenvalues
    // are 1 ± i·imag), but the factorization is fallible, so fall back to the
    // identity rotation rather than panicking inside a best-effort descent.
    crate::cayley::cayley_rotate(c, &kappa).unwrap_or_else(|_| c.to_owned())
}

/// UHF with an optional per-iteration Fock modifier.
///
/// `fock_mod`, if given, is called as `fock_mod(&mut f_a, &mut f_b)` each
/// iteration immediately after the XC potential is added and before the DIIS
/// error is formed, so the added potential is part of the converged Fock and
/// of the DIIS condition. `None` reproduces ordinary UHF/UKS exactly. cDFT uses
/// this to add Σ_C λ_C W^C.
///
/// The two-electron operator (Coulomb or an attenuated erf/erfc kernel for
/// short-range correlation) is taken from `bounds.op`: the J/K builders need
/// both the operator and its matching Schwarz screening table, and the bounds
/// carry both. There is therefore no separate `op` argument — `bounds` is the
/// single source of truth, which makes an operator/screening mismatch
/// unrepresentable.
pub fn solve_uhf_fockmod(
    ctx: &ParallelContext,
    mol: &Molecule,
    prep: &PreparedBasis,
    bounds: &SchwarzBounds,
    config: &UhfConfig,
    initial_mos: Option<(&Array2<f64>, &Array2<f64>)>,
    fock_mod: Option<UhfFockMod>,
) -> Result<ScfResult, FerricError> {
    solve_uhf_molecular(ctx, mol, prep, bounds, config, initial_mos, fock_mod, None)
}

/// The molecular (non-injected, unblocked) solver: refuses the symmetry fields,
/// which only [`solve_uhf_blocked`] honours. A Fock `hook` acts on the target
/// solve only, never on the secondary-basis SCF or the Fock projection behind
/// `guess_basis` (see `rhf::solve_rhf_routed`).
#[allow(clippy::too_many_arguments)]
fn solve_uhf_molecular(
    ctx: &ParallelContext,
    mol: &Molecule,
    prep: &PreparedBasis,
    bounds: &SchwarzBounds,
    config: &UhfConfig,
    initial_mos: Option<(&Array2<f64>, &Array2<f64>)>,
    fock_mod: Option<UhfFockMod>,
    hook: Option<crate::fock::SpinFockHook<'_>>,
) -> Result<ScfResult, FerricError> {
    crate::symmetric::require_symmetry_off(config, "solve_uhf")?;
    if crate::basis2::applies(config, initial_mos.is_some()) {
        let g = crate::basis2::open_shell_guess(
            ctx,
            mol,
            prep,
            bounds,
            config,
            crate::basis2::ScfKind::Uhf,
        )?;
        let mut r = solve_uhf_impl_recorded(
            ctx,
            mol,
            prep,
            bounds,
            &g.config,
            g.initial_mos(),
            fock_mod,
            None,
            None,
            hook,
        )?;
        r.guess_basis = Some(g.report);
        return Ok(r);
    }
    solve_uhf_impl_recorded(
        ctx,
        mol,
        prep,
        bounds,
        config,
        initial_mos,
        fock_mod,
        None,
        None,
        hook,
    )
}

/// UHF/UKS with one extra density-dependent term,
/// `(E_hook, V_α, V_β) = hook(D_α, D_β)`: V_σ is added to F_σ before DIIS
/// and E_hook to the energy outside the trace, so the converged energy is
/// variational when V_σ = ∂E_hook/∂D_σ. Settings the hook would bypass are
/// refused by [`crate::rhf::validate_fock_hook`]; a non-converged SCF is an
/// error, as for [`solve_uhf`].
pub fn solve_uhf_with_hook(
    ctx: &ParallelContext,
    mol: &Molecule,
    prep: &PreparedBasis,
    bounds: &SchwarzBounds,
    config: &UhfConfig,
    hook: crate::fock::SpinFockHook<'_>,
) -> Result<ScfResult, FerricError> {
    crate::rhf::validate_fock_hook(config)?;
    err_if_unconverged(solve_uhf_molecular(
        ctx,
        mol,
        prep,
        bounds,
        config,
        None,
        None,
        Some(hook),
    )?)
}

/// [`solve_uhf`] (`hook = None`) or [`solve_uhf_with_hook`] started from
/// per-spin AO densities `(D_α, D_β)` instead of the configured guess. Each
/// spin starts from the natural orbitals of its density
/// (`spin_natural_orbitals`), so the first iteration runs at `D_σ` itself
/// when `D_σ` is idempotent with `nocc_σ` electrons (a converged SCF
/// density), and at its `nocc_σ`-orbital aufbau projection otherwise.
/// `guess_basis` does not apply. The β HOMO/LUMO turn of a closed-shell start
/// (`UhfConfig::uhf_mix_beta_frontier`) is skipped here, so a converged
/// closed-shell density restarts on its own stationary state.
pub fn solve_uhf_from_spin_densities(
    ctx: &ParallelContext,
    mol: &Molecule,
    prep: &PreparedBasis,
    bounds: &SchwarzBounds,
    config: &UhfConfig,
    densities: (&Array2<f64>, &Array2<f64>),
    hook: Option<crate::fock::SpinFockHook<'_>>,
) -> Result<ScfResult, FerricError> {
    let s = ferric_integrals::oneelectron::overlap(prep);
    let (nocc_a, nocc_b) = nocc_ab(mol)?;
    let mut config = config.clone();
    config.uhf_mix_beta_frontier = false;
    let config = &config;
    let c_a = spin_natural_orbitals(&s, densities.0, nocc_a, "alpha")?;
    let c_b = spin_natural_orbitals(&s, densities.1, nocc_b, "beta")?;
    let Some(hook) = hook else {
        return solve_uhf_with_guess(ctx, mol, prep, bounds, config, Some((&c_a, &c_b)));
    };
    crate::rhf::validate_fock_hook(config)?;
    err_if_unconverged(solve_uhf_molecular(
        ctx,
        mol,
        prep,
        bounds,
        config,
        Some((&c_a, &c_b)),
        None,
        Some(hook),
    )?)
}

/// The natural orbitals of a one-spin AO density `d` in the overlap metric
/// `s`, largest occupation first: `C = X U`, with `X` the canonical
/// orthogonalizer and `U` the eigenvectors of `Xᵀ S D S X`. `Cᵀ S C = 1` on
/// the kept span; dropped near-linear-dependent directions are zero columns,
/// as the solver's own diagonalization pads them. For `D = C_o C_oᵀ` with
/// S-orthonormal `C_o` (`k` columns) the first `k` columns span `C_o`, so
/// they rebuild `D` to round-off. The kept span must hold the spin's `nocc`
/// occupied orbitals (`spin` names it in the error).
pub(crate) fn spin_natural_orbitals(
    s: &Array2<f64>,
    d: &Array2<f64>,
    nocc: usize,
    spin: &str,
) -> Result<Array2<f64>, FerricError> {
    let n = s.nrows();
    if d.dim() != (n, n) {
        return Err(FerricError::General(format!(
            "UHF/ROHF: spin density shape {:?} != ({n},{n})",
            d.dim()
        )));
    }
    let x = crate::rhf::canonical_orthogonalizer(s)?;
    if nocc > x.ncols() {
        return Err(FerricError::General(format!(
            "UHF: {nocc} {spin}-occupied orbitals exceed the {} orthogonalized functions \
             the overlap retains",
            x.ncols()
        )));
    }
    let xs = x.t().dot(s);
    let (_, u) = descending_eigh(&xs.dot(d).dot(&xs.t()))?;
    Ok(ferric_core::orbitals::pad_mo_columns(x.dot(&u), n))
}

/// Eigenpairs of a symmetric matrix, largest eigenvalue first.
pub(crate) fn descending_eigh(m: &Array2<f64>) -> Result<(Vec<f64>, Array2<f64>), FerricError> {
    use ndarray_linalg::{Eigh, UPLO};
    let (w, u) = m
        .eigh(UPLO::Upper)
        .map_err(|e| FerricError::Lapack(format!("natural orbitals: {e}")))?;
    let order: Vec<usize> = (0..w.len()).rev().collect();
    Ok((
        order.iter().map(|&i| w[i]).collect(),
        u.select(ndarray::Axis(1), &order),
    ))
}

/// The blocked solve of [`crate::symmetric_open::solve_uhf_symmetric`]: `mol`,
/// `prep` and `bounds` are already in the symmetry frame, one spec per spin.
pub(crate) fn solve_uhf_blocked(
    ctx: &ParallelContext,
    mol: &Molecule,
    prep: &PreparedBasis,
    bounds: &SchwarzBounds,
    config: &UhfConfig,
    specs: (
        &crate::symmetric::SymmetrySpec,
        &crate::symmetric::SymmetrySpec,
    ),
) -> Result<ScfResult, FerricError> {
    err_if_unconverged(solve_uhf_impl_recorded(
        ctx,
        mol,
        prep,
        bounds,
        config,
        None,
        None,
        None,
        Some(specs),
        None,
    )?)
}

/// [`solve_uhf_impl`] plus its precision provenance record
/// ([`ScfResult::precision`]): the per-kernel counter delta over this solve.
/// The record observes only; it changes no number.
#[allow(clippy::too_many_arguments)]
fn solve_uhf_impl_recorded(
    ctx: &ParallelContext,
    mol: &Molecule,
    prep: &PreparedBasis,
    bounds: &SchwarzBounds,
    config: &UhfConfig,
    initial_mos: Option<(&Array2<f64>, &Array2<f64>)>,
    fock_mod: Option<UhfFockMod>,
    inj: Option<PeriodicInjection<'_>>,
    sym: Option<(
        &crate::symmetric::SymmetrySpec,
        &crate::symmetric::SymmetrySpec,
    )>,
    hook: Option<crate::fock::SpinFockHook<'_>>,
) -> Result<ScfResult, FerricError> {
    let probe = ferric_core::gpu::provenance::PrecisionProbe::start();
    let xc = crate::result::xc_record(
        config.xc.as_deref(),
        inj.as_ref().is_some_and(|i| i.xc.is_some()),
    );
    let mut r = solve_uhf_impl(
        ctx,
        mol,
        prep,
        bounds,
        config,
        initial_mos,
        fock_mod,
        inj,
        sym,
        hook,
    )?;
    r.precision = probe.finish(ferric_core::gpu::provenance::SCF_KERNELS);
    r.xc = xc;
    r.relativistic = config.relativistic;
    r.xc_grids = crate::ks_gradient::KsGradGrids::record(config);
    Ok(r)
}

/// Shared body of [`solve_uhf_fockmod`] (`inj = None`: the molecular solver,
/// byte-identical to the pre-injection code — every injected-path branch is
/// gated on `inj_jk.is_some()`) and [`solve_uhf_injected`] (`inj = Some`,
/// config already validated).
///
/// The solve runs as named stages that own their state, the open-shell
/// counterparts of `rhf::solve_rhf_impl`'s:
///
/// - setup: the XC contribution and exchange mix, the shared environment
///   ([`crate::driver::prepare`]), the occupation ([`uhf_nocc`]), the
///   orthogonalizer, the guess ([`uhf_initial_mos`]), the J/K route and
///   fitters, the pluggable K and the builders
///   ([`crate::driver::OpenShellJk`]);
/// - one iteration: the Fock build ([`crate::driver::OpenShellJk::build_fock`]),
///   the energy ([`UhfState::energy`]), the per-spin commutators and their
///   report ([`UhfState::measure`]), then the orbital update: TRAH or Newton
///   ([`UhfState::second_order_step`]), else coupled DIIS, the level shift,
///   the diagonalization and the occupation ([`UhfState::diis_step`]);
/// - the convergence and ladder decision ([`UhfState::gate`]);
/// - finalization: [`UhfState::converged`] or [`UhfState::max_iter`].
///
/// Opt-in per-phase timing (`FERRIC_TIMING=1`; inert otherwise), with the
/// RHF table's phase names (see `rhf::solve_rhf_impl` for the placement
/// rules). On the open-shell path `jk_build` also holds the per-spin exchange
/// fold `F_σ −= c·K_σ` (the K builds sit inside that assembly). Untimed: the
/// Newton/TRAH steps and the converged-exit extras.
#[allow(clippy::too_many_arguments)]
fn solve_uhf_impl(
    ctx: &ParallelContext,
    mol: &Molecule,
    prep: &PreparedBasis,
    bounds: &SchwarzBounds,
    config: &UhfConfig,
    initial_mos: Option<(&Array2<f64>, &Array2<f64>)>,
    fock_mod: Option<UhfFockMod>,
    inj: Option<PeriodicInjection<'_>>,
    sym: Option<(
        &crate::symmetric::SymmetrySpec,
        &crate::symmetric::SymmetrySpec,
    )>,
    mut hook: Option<crate::fock::SpinFockHook<'_>>,
) -> Result<ScfResult, FerricError> {
    crate::mom::check_reference(config, "UHF", true)?;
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
    // path. `inj_xc` is the injected (periodic) spin-polarized XC; its
    // `supports_polarized()` was checked by solve_uhf_injected.
    let (pre_env, inj_jk, inj_xc) = crate::driver::split_injection(inj);

    // Build UKS XC contribution once. None for pure UHF.
    let mut xc_contrib = crate::driver::uks_xc_contribution(mol, prep, config, ctx)?;
    // Injected (periodic) UKS: validate_injected_uhf guarantees `xc_contrib`
    // is None there, so the two sources never coexist.
    let k_mix = crate::driver::resolve_k_mix(
        inj_xc.as_deref(),
        || xc_contrib.as_ref().map(|x| x.k_mix()).unwrap_or_default(),
        "solve_uhf_injected",
    )?;
    // K coefficient on the full Coulomb K, per spin. For pure HF (no xc),
    // KMix::default() gives sr = 1.0, lr = 1.0 → c_k = 1.0 (original UHF behavior).
    // Injected UKS: c_k = a (`need_k` is then false for a = 0, so the
    // injected K is never built for a pure functional).
    let c_k: f64 = if xc_contrib.is_some() || inj_xc.is_some() {
        k_mix.sr
    } else {
        1.0
    };

    let mut phases = ferric_core::timing::PhaseAccumulator::new().report_on_drop(
        crate::rhf::phase_table_title_for(Spin::Unrestricted, config, inj_xc.is_some()),
    );
    // Shared geometry-only environment: S, hcore(+external+ECP — V_ECP folds
    // into hcore once, byte-identical to plain hcore for all-electron bases),
    // V_nn(+external), COSMO/PCM contexts, resolved memory budget, RSH
    // fitters. One construction serving all six SCF variants (crate::driver).
    crate::rsh_lr::refuse_nondefault(config, k_mix.omega, "unrestricted (UHF/UKS) SCF")?;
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
    crate::driver::refuse_exact_sr(&env, "unrestricted (UHF/UKS) SCF")?;
    let rsh_response = crate::driver::rsh_response((ctx, prep), &env, k_mix);
    let n = prep.nbasis();
    let (nocc_a, nocc_b) = uhf_nocc(mol)?;
    // Canonical orthogonalizer X (n × m): drops eigenvectors of S below
    // LINDEP_THRESH to handle near-linear-dependent basis sets (Na clusters in
    // aug-cc-pVDZ). m == n for well-conditioned S. See crate::rhf for details.
    let orth_t = phases.begin("setup:orthogonalizer");
    let x = crate::rhf::canonical_orthogonalizer(&env.s)?;
    // Per-spin Fock diagonalizers: global by default, per-irrep under
    // point-group blocking (each spin has its own occupation request).
    let plain = crate::symmetric::PlainDiag::Rect(&x);
    let diag_a = crate::symmetric::FockDiag::new(sym.map(|p| p.0), &env.s, plain)?;
    let diag_b = crate::symmetric::FockDiag::new(sym.map(|p| p.1), &env.s, plain)?;
    phases.stop(orth_t);

    // UHF extrapolates with `step_pair`, which fills the β histories as well —
    // FOUR n×n matrices per subspace entry, twice RHF's.
    crate::driver::warn_if_diis_history_large(
        "UHF",
        n,
        config.diis_size,
        crate::diis::DiisHistoryShape::PairSpin,
        false,
        env.ooc_budget,
    );

    let need_k = c_k != 0.0 || k_mix.omega > 0.0;
    let coulomb_op = bounds.op;
    // The J/K route: one decision for all three solvers
    // (`fock_assembly::resolve_jk_route`, whose module doc tabulates every
    // case). J fits for a range-separated hybrid exactly as for any
    // other functional, and with `k_builder = "cosx"` COSX replaces the
    // ω = 0 DF-K (a named `df_k_aux` alongside it is refused).
    let jk_route = crate::fock_assembly::resolve_jk_route(
        config,
        crate::fock_assembly::JkExchange {
            functional: xc_contrib.is_some(),
            k_mix,
        },
    )?;
    let (df_j, df_k, df_jk_route) = crate::driver::build_df_fitters(
        &mut phases,
        ctx,
        mol,
        coulomb_op,
        prep,
        config,
        &jk_route,
        &env,
        xc_contrib.as_ref().map(|_| k_mix),
    )?;
    // ── Pluggable exchange builder ("link" / "cosx") ────────────────────────
    // Same semantics, warnings and hard errors as `solve_rhf` (shared helper —
    // see `fock_assembly::JkRoute::construct_k`). ONE builder instance serves
    // BOTH spins: LinK's density-pair list is density-dependent, so
    // `build_open_shell_pluggable_k` calls `update_density(D_σ)` immediately
    // before each `build(D_σ)` — per-spin lists, not one list from D_α + D_β
    // (exactness over a cheap shortcut; see that helper's doc). COSX carries
    // no density state at all. Only consumed on the non-DF, ω = 0,
    // exact-exchange path — exactly where the combined `DirectJK` would
    // otherwise run; J then comes from `DirectJ`.
    let pluggable_k_kind = jk_route.construct_k(config.k_builder);
    // `LinkBound::SchwarzRef` applies whichever refinement the caller's
    // `bounds` carries — CSB (Eq. (8) of Thompson & Ochsenfeld, JCP 147,
    // 144101 (2017)) for a `csb_m` table, the non-rigorous CSAM estimate for a
    // `csam_x` one — i.e. whichever
    // `SchwarzBounds::compute_for_screening(.., kind)` attached. With no table
    // it is byte-identical to passing `bounds` directly. Without this wrapper
    // `[scf] screening = "csb"`/`"csam"` would reach every direct builder and
    // closed-shell LinK but silently NOT open-shell LinK, since `solve_uhf`
    // has no bound-construction site of its own to consult a config field at.
    let link_bound = crate::screening::LinkBound::SchwarzRef(bounds);
    // Optional COSX grid schedule (default off; see `crate::cosx_schedule`).
    let k_args = crate::cosx_schedule::KBuilderArgs {
        kind: pluggable_k_kind,
        ctx,
        mol,
        prep,
        link_bound: &link_bound,
        op: coulomb_op,
        cosx: &config.cosx,
        integral_thresh: config.integral_thresh,
        ooc_budget: env.ooc_budget,
    };
    let started_k = crate::cosx_schedule::start_with_builder(&k_args)?;
    let mut jk = crate::driver::OpenShellJk::new(
        (ctx, prep, bounds, config),
        env.ooc_budget,
        crate::driver::OpenShellJkSetup {
            inj_jk,
            df_j,
            df_k,
            started_k,
            need_k,
            omega: k_mix.omega,
        },
    )?;
    // The guess runs on the SCF's own J/K builders (`OpenShellJk::guess_jk`),
    // so it comes after them: the in-core store, RI-J and RI-K it uses are
    // the ones the iterations then reuse.
    let guess = uhf_initial_mos(
        &mut phases,
        (ctx, mol, prep, bounds, config),
        (&env, &x, (&diag_a, &diag_b)),
        (nocc_a, nocc_b),
        (initial_mos, &mut jk, sym.is_some()),
    )?;
    // Newton and TRAH rebuild an integer density after each step; under
    // fractional occupation they stay off (see second_order_blocked_by_fractional_occ).
    let fractional_blocks_second_order = second_order_blocked_by_fractional_occ(config);
    crate::driver::commit_xc(xc_contrib.as_deref_mut())?;
    if let Some(x) = xc_contrib.as_ref() {
        x.start_scf();
    }
    // Mixed `dfj-pack`/`dfk-occ` builds only while the density moves, and an
    // f64 exit (see `crate::jk_ladder`); inert unless one of them is requested.
    let jk_ladder = crate::driver::jk_ladder(jk.df_j.is_some(), jk.df_k.is_some(), &env);

    let inp = UhfInputs {
        ctx,
        mol,
        prep,
        bounds,
        config,
        env: &env,
        rsh_response: rsh_response.as_ref(),
        x: &x,
        diag: (&diag_a, &diag_b),
        nocc: (nocc_a, nocc_b),
        k_mix,
        c_k,
        effective_level_shift: crate::driver::effective_level_shift(config),
        fractional_blocks_second_order,
        stall_rescue: stall_rescue_eligible(
            config,
            fractional_blocks_second_order,
            fock_mod.is_some() || jk.inj_jk.is_some() || sym.is_some(),
        ),
        fock_mod,
        pluggable_k_kind,
        df_jk_route,
    };
    let mut xc = crate::driver::OpenShellXc { xc_contrib, inj_xc };
    let mut st = UhfState::new(&inp, guess);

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
                &mut jk.pluggable_k,
                &mut st.diis,
                &k_args,
            )
        });
        let d_total = &st.d_a + &st.d_b;
        let last = st.mon.may_converge(config, iter == config.max_iter)
            || st
                .exit_gate
                .may_accept_swap(st.mon.dp_max, config.density_conv);
        let direct_incremental = jk.begin_iteration(iter, last, config);
        let fock = jk.build_fock(
            direct_incremental,
            (&st.d_a, &st.d_b, &d_total),
            (st.d_occ_a.as_ref(), st.d_occ_b.as_ref()),
            &env,
            (k_mix, need_k, c_k),
            &jk_ladder,
            &mut phases,
        );
        // As in RHF: the Fock assembly and the energy stage are agreed
        // before the root-state broadcast.
        let (f_a, f_b) = agree_ok(ctx, head.and(fock), stage::SCF_FOCK_BUILD)?;
        (st.f_a, st.f_b) = (f_a, f_b);
        let energy = st.energy(&inp, &mut xc, &d_total, hook.as_mut(), &mut phases);
        let energy = agree_ok(ctx, energy, stage::SCF_ENERGY_STAGE)?;
        // Timed only where it broadcasts (several ranks), so a one-rank
        // phase table has no empty row.
        let hold_t = ctx
            .reduces()
            .then(|| phases.begin("hold_root_state"))
            .flatten();
        let energy = st.hold_root_state(ctx, energy);
        phases.stop(hold_t);
        let (sig, err_max) = st.measure(&inp, &xc, iter, energy, &mut phases);
        let swapped = match st.gate(
            &inp,
            &xc,
            &mut jk,
            (iter, &jk_ladder),
            (energy, sig, err_max),
        )? {
            UhfGate::Iterate => None,
            UhfGate::Redo => continue,
            UhfGate::Converged(swapped) => Some(swapped),
        };
        if let Some(swapped) = swapped {
            return st.converged(&inp, &xc, &mut jk, (energy, iter, swapped));
        }
        st.mon.note_energy(energy);
        if !st.aufbau_veto.skip_second_order(&mut st.trah) {
            match st.second_order_step(&inp, &xc, &mut jk, (iter, energy, err_max))? {
                UhfStep::Continue => continue,
                UhfStep::Diis => {}
            }
        }
        st.diis_step(&inp, iter, &mut phases)?;
    }
    Ok(st.max_iter(&inp, &jk))
}

/// The first-order energy change of one aufbau step from `(d_a, d_b)`, summed
/// over spins, and the most negative value a stationary exit can show
/// ([`crate::result::ConvergenceReport::one_step_energy_drop`],
/// [`crate::result::stationarity_tol`] plus
/// `crate::result::roothaan_drop_rounding`).
fn one_step_drop_and_tol(
    inp: &UhfInputs<'_, '_>,
    (f_a, f_b): (&Array2<f64>, &Array2<f64>),
    (d_a, d_b): (&Array2<f64>, &Array2<f64>),
) -> Result<(f64, f64), FerricError> {
    let (nocc_a, nocc_b) = inp.nocc;
    let (ea, _) = inp.diag.0.run(f_a)?;
    let (eb, _) = inp.diag.1.run(f_b)?;
    let drop = crate::result::roothaan_model_drop(&ea, nocc_a, 1.0, f_a, d_a)
        + crate::result::roothaan_model_drop(&eb, nocc_b, 1.0, f_b, d_b);
    let tol = crate::result::stationarity_tol(
        inp.config.energy_conv,
        inp.config.density_conv,
        f_a.nrows(),
        crate::result::eps_span(&ea).max(crate::result::eps_span(&eb)),
    ) + crate::result::roothaan_drop_rounding(f_a, d_a)
        + crate::result::roothaan_drop_rounding(f_b, d_b);
    Ok((drop, tol))
}

/// (nocc_α, nocc_β) from the molecule's charge and multiplicity.
fn uhf_nocc(mol: &Molecule) -> Result<(usize, usize), FerricError> {
    let nelec = mol.nelec() as i64;
    let mult = mol.multiplicity as i64;
    if mult < 1 {
        return Err(FerricError::General(
            "UHF: multiplicity must be >= 1".into(),
        ));
    }
    let two_s = mult - 1; // 2S
    if (nelec - two_s) % 2 != 0 || nelec < two_s {
        return Err(FerricError::General(format!(
            "UHF: incompatible nelec={nelec} and multiplicity={mult}"
        )));
    }
    let nocc_a = ((nelec + two_s) / 2) as usize;
    let nocc_b = ((nelec - two_s) / 2) as usize;
    if nocc_a + nocc_b != nelec as usize {
        return Err(FerricError::General("UHF: nocc_a + nocc_b != nelec".into()));
    }
    if nocc_b > nocc_a {
        return Err(FerricError::General("UHF: nocc_b > nocc_a".into()));
    }
    Ok((nocc_a, nocc_b))
}

/// The guess stage, timed as `setup:guess`: the starting α/β MOs.
/// Caller-supplied MOs if provided, else the configured density guess
/// (MINAO/SAD by default), else hcore.
///
/// # Why this is not just hcore
///
/// MEASURED on the systems in `tests/scf_state_selection.rs`, against PySCF
/// 2.13.0 / ORCA 6.1.1 / NWChem 7.2.2 at the same geometry and basis: from
/// hcore, UHF converged to a state ABOVE the reference on 4 of 7 open-shell
/// diatomics, every one of them flagged UNSTABLE by ferric's own stability
/// check —
///
///   HeNe⁺/def2-SVP  0.136 eV     HeNe⁺/6-31G  0.126 eV
///   OH/6-31G        4.222 eV     N₂⁺/6-31G   10.373 eV
///
/// From the MINAO density both HeNe⁺ rows and OH reach the external
/// reference (~1e-10 Ha for HeNe⁺, 3.5e-9 Ha for OH) and HeNe⁺ reports
/// STABLE; N₂⁺ improves by 9.58 eV. OH was not in the original sweep — it
/// surfaced because `ferric-dft`'s own f_xc finite-difference test builds its
/// reference density with `solve_uhf` on OH/6-31G, so the sweep in
/// `scf_state_selection.rs` was an UNDER-count.
///
/// The guess is NOT sufficient on its own: N₂⁺/6-31G from MINAO still lands
/// 0.79 eV high and UNSTABLE — on exactly the state PySCF's OWN default guess
/// finds before it follows its own instability. That residue is what
/// `config.scf_stability_descent` exists for; see `stability_descent`.
///
/// For genuine open shell (nocc_a > nocc_b), occupying the lowest nocc_σ
/// orbitals per spin is already symmetry-broken. For "forced" UHF on a
/// closed shell, the β HOMO/LUMO are mixed by a small angle to break symmetry.
#[allow(clippy::type_complexity)]
fn uhf_initial_mos(
    phases: &mut ferric_core::timing::PhaseAccumulator,
    (ctx, mol, prep, bounds, config): (
        &ParallelContext,
        &Molecule,
        &PreparedBasis,
        &SchwarzBounds,
        &UhfConfig,
    ),
    (env, x, (diag_a, diag_b)): (
        &crate::driver::ScfEnv<'_>,
        &Array2<f64>,
        (
            &crate::symmetric::FockDiag<'_>,
            &crate::symmetric::FockDiag<'_>,
        ),
    ),
    (nocc_a, nocc_b): (usize, usize),
    (initial_mos, jk, blocked): (
        Option<(&Array2<f64>, &Array2<f64>)>,
        &mut crate::driver::OpenShellJk<'_>,
        bool,
    ),
) -> Result<(Array2<f64>, Array2<f64>), FerricError> {
    let (s, h) = (&env.s, &env.h);
    let n = prep.nbasis();
    let guess_t = phases.begin("setup:guess");
    let (c_a, mut c_b) = if let Some((ca0, cb0)) = initial_mos {
        if ca0.dim() != (n, n) || cb0.dim() != (n, n) {
            return Err(FerricError::General(format!(
                "solve_uhf_with_guess: initial MO shape mismatch (got {:?}/{:?}, want ({n},{n}))",
                ca0.dim(),
                cb0.dim()
            )));
        }
        (ca0.clone(), cb0.clone())
    } else if let Some((ij, ik)) = jk.inj_jk.as_mut() {
        // Injected (periodic) path: never the molecular build_jk / MINAO.
        // An explicit density builds the guess Fock from the INJECTED J/K;
        // otherwise the core guess, identical to the molecular hcore branch.
        match config.init_guess_density.as_ref() {
            Some(d0) => injected_guess_mos(ij.as_mut(), ik.as_mut(), d0, h, x)?,
            None => {
                let _ = hcore_guess(s, h, nocc_a.max(1))?;
                let (_, c) = diagonalize(h, x)?;
                (c.clone(), c)
            }
        }
    } else if let Some((ga, gb)) = uhf_guess_mos(mol, prep, config, h, (diag_a, diag_b), |d| {
        jk.guess_jk((ctx, prep, bounds, config.integral_thresh), d)
    })? {
        (ga, gb)
    } else {
        // hcore guess: get MO coefficients from H' = Xᵀ H X (canonical-orthog).
        // diagonalize() pads to (n × n), keeping the guess shape historical.
        let _ = hcore_guess(s, h, nocc_a.max(1))?; // sanity check it succeeds
        (diag_a.run(h)?.1, diag_b.run(h)?.1)
    };
    mix_beta_homo_lumo(
        &mut c_b,
        nocc_a,
        nocc_b,
        x.ncols(),
        blocked || !config.uhf_mix_beta_frontier,
    );
    phases.stop(guess_t);
    Ok((c_a, c_b))
}

/// Occupied MO coefficients driving the O(naux·n²·nocc) DF-K half-transform
/// (`KBuilder::build_from_occ`) in place of the O(naux·n³) density
/// contraction. Each UHF spin density is a bare D_σ = C_σ·C_σᵀ (see
/// [`density`]), so, unlike RHF's D = 2·C_occ·C_occᵀ, no factor-2 rescale is
/// needed.
fn occ_or_none(c: &Array2<f64>, nocc: usize) -> Option<Array2<f64>> {
    (nocc > 0).then(|| c.slice(ndarray::s![.., ..nocc]).to_owned())
}

/// What one UHF solve reads and never changes.
struct UhfInputs<'r, 'e> {
    ctx: &'r ParallelContext,
    mol: &'r Molecule,
    prep: &'r PreparedBasis,
    bounds: &'r SchwarzBounds,
    config: &'r UhfConfig,
    env: &'r crate::driver::ScfEnv<'e>,
    /// See [`crate::driver::rsh_response`].
    rsh_response: Option<&'r crate::rsh_response::RshResponse<'r>>,
    /// The canonical orthogonalizer.
    x: &'r Array2<f64>,
    diag: (
        &'r crate::symmetric::FockDiag<'r>,
        &'r crate::symmetric::FockDiag<'r>,
    ),
    nocc: (usize, usize),
    k_mix: ferric_dft::xc_trait::KMix,
    /// See `c_k` in [`solve_uhf_impl`].
    c_k: f64,
    /// Meta-GGA (SCAN / r2SCAN) UKS is stiffer than LDA/GGA and limit-cycles
    /// under plain DIIS; this is the same modest default virtual-block level
    /// shift the closed-shell RKS path uses when the user hasn't set one
    /// (`driver::effective_level_shift`), damped to zero as the gradient
    /// converges. LDA/GGA/hybrid keep the user's shift (default 0).
    effective_level_shift: f64,
    /// See `second_order_blocked_by_fractional_occ`.
    fractional_blocks_second_order: bool,
    /// Whether a stalled DIIS may turn on a level shift ([`StallRescue`]).
    stall_rescue: bool,
    /// The cDFT (or other external) Fock modifier.
    fock_mod: Option<UhfFockMod<'r>>,
    pluggable_k_kind: Option<KBuilderKind>,
    /// The builders that produced the energy, for the analytic gradient.
    df_jk_route: Option<crate::result::DfJkRoute>,
}

impl UhfInputs<'_, '_> {
    /// [`crate::rhf::aufbau_by_design`], and no per-spin irrep occupations were
    /// requested: `solve_uhf_symmetric` takes those beside the config, and
    /// they may leave an orbital below an occupied one of another irrep empty.
    fn aufbau_by_design(&self) -> bool {
        crate::rhf::aufbau_by_design(self.config)
            && !self.diag.0.has_irrep_request()
            && !self.diag.1.has_irrep_request()
    }
}

/// The convergence and ladder decision of one UHF iteration.
enum UhfGate {
    Iterate,
    /// A mixed J/K build would have exited: redo this iteration in f64.
    Redo,
    /// Converged; `true` when a UKS degenerate swap was accepted.
    Converged(bool),
}

/// Whether a second-order step took this iteration.
enum UhfStep {
    /// The orbitals moved (or a TRAH rejection restored them, or a held pin
    /// is done): skip DIIS.
    Continue,
    /// DIIS takes this iteration.
    Diis,
}

/// The iteration state of one UHF solve.
struct UhfState {
    c_a: Array2<f64>,
    c_b: Array2<f64>,
    d_a: Array2<f64>,
    d_b: Array2<f64>,
    /// See [`occ_or_none`].
    d_occ_a: Option<Array2<f64>>,
    d_occ_b: Option<Array2<f64>>,
    /// This iteration's assembled spin Focks.
    f_a: Array2<f64>,
    f_b: Array2<f64>,
    /// This iteration's per-spin AO commutators `F_σ D_σ S − S D_σ F_σ`.
    err_a: Array2<f64>,
    err_b: Array2<f64>,
    /// Commutator scratch, reused across iterations and spins.
    comm_scratch: crate::diis::CommutatorScratch,
    /// Coupled α/β DIIS — single subspace, joint error norm. PySCF-style.
    /// Independent per-spin DIIS desyncs α and β on cations (e.g. H2O+ took
    /// 421 iterations to converge with independent DIIS; coupled converges
    /// in ~15-25 cycles).
    diis: Diis,
    /// Orbital-gradient exit gate (`UhfExitGate`): veto state + swap history.
    exit_gate: UhfExitGate,
    /// Non-aufbau veto state (`rhf::AufbauVeto`) and its averaging step.
    aufbau_veto: crate::rhf::AufbauVeto,
    /// Convergence bookkeeping (prev energy, ΔP over the TOTAL α+β density,
    /// divergence streak, stall history) — shared driver::ScfMonitor; ΔP is
    /// INFINITY until the first rebuild (see rhf::scf_converged).
    mon: crate::driver::ScfMonitor,
    last_report: Option<crate::result::ConvergenceReport>,
    /// Most recent Thole-damped polarizable-embedding dipoles (None when
    /// `config.polarizable` is off/empty) — threaded into both results.
    last_induced_dipoles: Option<Array2<f64>>,
    /// Maximum-Overlap Method (MOM) references: the previously-accepted
    /// occupied α/β MO blocks. From iter `mom_after_iter + 1` onward each
    /// spin's occupied set is picked by AO-overlap with these
    /// (Gilbert-Besley-Gill) instead of pure aufbau. This pins the open-shell
    /// occupation through SCF and converges open-shell atoms (e.g. S/O ³P)
    /// whose near-degenerate p-shell otherwise makes plain DIIS oscillate
    /// forever. Empty open block for UHF (each spin is a pure closed set, see
    /// `mom_pin`). Under `MomReference::Initial` the references are the
    /// starting occupied blocks, pinned against from iteration 1 and never
    /// replaced.
    mom_from_start: bool,
    mom_ref_a: Option<Array2<f64>>,
    mom_ref_b: Option<Array2<f64>>,
    /// Trust-region augmented-Hessian state; the undo pair is the α/β MOs
    /// the pending step departed from.
    trah: crate::driver::TrahLoop<(Array2<f64>, Array2<f64>)>,
    /// Turns on a level shift when a default DIIS run stalls.
    stall: StallRescue,
}

impl UhfState {
    /// Rank 0's iteration state on every rank, and its energy
    /// ([`crate::driver::hold_root_state`]): both spins' F, D, MOs and cached
    /// C_occ, and the carried ΔP.
    fn hold_root_state(&mut self, ctx: &ParallelContext, energy: f64) -> f64 {
        let mut scalars = [energy, self.mon.dp_rms, self.mon.dp_max];
        let mut arrays = vec![
            &mut self.f_a,
            &mut self.f_b,
            &mut self.d_a,
            &mut self.d_b,
            &mut self.c_a,
            &mut self.c_b,
        ];
        arrays.extend(self.d_occ_a.as_mut());
        arrays.extend(self.d_occ_b.as_mut());
        crate::driver::hold_root_state(ctx, &mut arrays, &mut [&mut scalars]);
        [_, self.mon.dp_rms, self.mon.dp_max] = scalars;
        scalars[0]
    }

    fn new(inp: &UhfInputs<'_, '_>, (c_a, c_b): (Array2<f64>, Array2<f64>)) -> Self {
        let (nocc_a, nocc_b) = inp.nocc;
        let config = inp.config;
        let d_a = density(&c_a, nocc_a);
        let d_b = density(&c_b, nocc_b);
        let mom_from_start = config.mom_reference == crate::mom::MomReference::Initial;
        UhfState {
            d_occ_a: occ_or_none(&c_a, nocc_a),
            d_occ_b: occ_or_none(&c_b, nocc_b),
            mom_ref_a: start_reference(&c_a, nocc_a, mom_from_start),
            mom_ref_b: start_reference(&c_b, nocc_b, mom_from_start),
            mom_from_start,
            c_a,
            c_b,
            d_a,
            d_b,
            f_a: Array2::zeros((0, 0)),
            f_b: Array2::zeros((0, 0)),
            err_a: Array2::zeros((0, 0)),
            err_b: Array2::zeros((0, 0)),
            comm_scratch: Default::default(),
            diis: Diis::new(config.diis_size),
            exit_gate: UhfExitGate::default(),
            aufbau_veto: Default::default(),
            mon: crate::driver::ScfMonitor::new(),
            last_report: None,
            last_induced_dipoles: None,
            trah: crate::driver::TrahLoop::new(config),
            stall: StallRescue::new(inp.stall_rescue),
        }
    }

    /// The energy stage: the electronic energy of the assembled F_σ (before
    /// V_xc: V_xc is one-body in F_σ but E_xc is its own integral), then V_xc,
    /// the hook, the Fock modifier and the solvent terms folded into F_σ with
    /// their energies.
    fn energy(
        &mut self,
        inp: &UhfInputs<'_, '_>,
        xc: &mut crate::driver::OpenShellXc<'_>,
        d_total: &Array2<f64>,
        hook: Option<&mut crate::fock::SpinFockHook<'_>>,
        phases: &mut ferric_core::timing::PhaseAccumulator,
    ) -> Result<f64, FerricError> {
        let env = inp.env;
        let h = &env.h;
        let (d_a, d_b) = (&self.d_a, &self.d_b);
        let (f_a, f_b) = (&mut self.f_a, &mut self.f_b);
        let energy_t = phases.begin("energy_trace");
        let e_elec_no_xc: f64 = 0.5 * ((&(h + &*f_a) * d_a).sum() + (&(h + &*f_b) * d_b).sum());
        phases.stop(energy_t);
        let xc_t = phases.begin("xc_digest");
        let e_xc = if let Some(x) = xc.xc_contrib.as_ref() {
            // Occupied-factored density pass per spin (D_σ = C_σ·C_σᵀ); the XC
            // side re-checks each pair and falls back to the dense D_σ, which
            // also covers fractional occupations.
            x.add_xc_uks_occ(
                (d_a, d_b),
                (self.d_occ_a.as_ref(), self.d_occ_b.as_ref()),
                f_a,
                f_b,
            )
        } else if let Some(ix) = xc.inj_xc.as_mut() {
            // Injected (periodic) UKS: V_σ added after the exchange term,
            // E_xc outside the trace (the add_xc_uks convention above).
            let (e, v_a, v_b) = ix.build_polarized(d_a, d_b)?;
            if v_a.dim() != f_a.dim() || v_b.dim() != f_b.dim() {
                return Err(FerricError::General(format!(
                    "solve_uhf_injected: XcBuilder::build_polarized returned V_xc of shapes \
                     {:?}/{:?}, expected {:?}",
                    v_a.dim(),
                    v_b.dim(),
                    f_a.dim()
                )));
            }
            *f_a += &v_a;
            *f_b += &v_b;
            e
        } else {
            0.0
        };
        phases.stop(xc_t);
        // Caller-supplied term (`solve_uhf_with_hook`): V_σ into F_σ, its
        // energy outside the trace (the E_xc convention). `None` adds nothing.
        let e_hook =
            crate::fock::apply_spin_fock_hook(hook, "solve_uhf_with_hook", (d_a, d_b), f_a, f_b)?;
        // cDFT (or any external) Fock modifier: add a fixed AO potential to
        // both spin Focks before DIIS sees them. The constraint energy term is
        // accounted for by the outer driver, not here, so the energy is the
        // ordinary KS energy at the current (constrained) density.
        if let Some(fm) = inp.fock_mod {
            fm(f_a, f_b);
        }

        // COSMO reaction field: built from the TOTAL density (D_a + D_b),
        // recomputed every iteration (see rhf::RhfState::energy /
        // crate::cosmo for the full derivation). The reaction-field potential
        // is spin-independent (a classical electrostatic term), so it is added
        // identically to both spin Focks. Its energy is added directly, not
        // via the e_elec_no_xc trace (matches PySCF's e_solvent-added-on-top
        // convention).
        let solvent_t = phases.begin("solvent_terms");
        let (e_cosmo, e_pcm, e_pol, iter_induced_dipoles) = crate::driver::solvent_terms(
            inp.mol,
            inp.prep,
            inp.config,
            env.cosmo_cavity.as_ref(),
            env.pcm_ctx.as_ref(),
            env.polarizable_site_basis.as_ref(),
            d_total,
            &mut [f_a, f_b],
        )?;
        self.last_induced_dipoles = iter_induced_dipoles;
        phases.stop(solvent_t);

        Ok(e_elec_no_xc + e_xc + e_hook + e_cosmo + e_pcm + e_pol + env.vnn)
    }

    /// The commutator stage: the per-spin DIIS errors, this iteration's
    /// convergence report, trace line, run-log record and verbose line.
    /// Returns the convergence signals and `err_max`.
    fn measure(
        &mut self,
        inp: &UhfInputs<'_, '_>,
        xc: &crate::driver::OpenShellXc<'_>,
        iter: usize,
        energy: f64,
        phases: &mut ferric_core::timing::PhaseAccumulator,
    ) -> (crate::rhf::ConvergenceSignals, f64) {
        let config = inp.config;
        let s = &inp.env.s;
        // DIIS errors per spin: F_σ D_σ S − S D_σ F_σ, through the shared
        // commutator (n²·nocc_σ from the cached C_occ,σ of D_σ = C Cᵀ; the
        // (F D) S form when the cache is empty: fractional occupations, or no
        // electrons of that spin). Fixed tiles: the same bits at any thread
        // count.
        let commutator_t = phases.begin("diis_commutator");
        crate::diis::fds_commutator(
            &self.f_a,
            s,
            &self.d_a,
            self.d_occ_a.as_ref().map(|c| (c, 1.0)),
            &mut self.comm_scratch,
            &mut self.err_a,
        );
        crate::diis::fds_commutator(
            &self.f_b,
            s,
            &self.d_b,
            self.d_occ_b.as_ref().map(|c| (c, 1.0)),
            &mut self.comm_scratch,
            &mut self.err_b,
        );
        phases.stop(commutator_t);
        let mon = &self.mon;
        let sig = mon.signals(energy);
        let de = sig.de;
        let err_max_a = self.err_a.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
        let err_max_b = self.err_b.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
        let err_max = err_max_a.max(err_max_b);
        self.last_report = Some(crate::result::ConvergenceReport {
            iteration: iter,
            de,
            dp_rms: mon.dp_rms,
            dp_max: mon.dp_max,
            err_max,
            energy_conv: config.energy_conv,
            density_conv: config.density_conv,
            density_max_conv: config.density_max_conv,
            // The open-shell solvers rebuild J/K from the full density every
            // iteration by default (measured: rounding-level dE). The opt-in
            // incremental path (`FERRIC_SCF_UHF_INCREMENTAL`) is not characterised.
            de_noise_floor: (!crate::direct_jk::open_shell_incremental_enabled())
                .then(|| {
                    crate::noise_floor::floor_for_config(
                        config,
                        energy.abs(),
                        inp.prep.nbasis(),
                        false,
                    )
                })
                .flatten(),
            // UHF reads no `diis_flavor`: it always runs Pulay.
            diis_fallback: None,
            gradient_vetoes: self.exit_gate.record(),
            non_aufbau_refusals: self.aufbau_veto.record(),
            one_step_energy_drop: None,
        });

        if crate::rhf::scf_trace() {
            eprintln!(
                "UHF iter={iter:4}  E={energy:.12}  dE={de:.3e}  \
                 dp_rms={:.3e}  dp_max={:.3e}  err_max={err_max:.3e}",
                mon.dp_rms, mon.dp_max
            );
        }
        // `grad_rms` is `None`: this loop forms only the per-spin commutator
        // MAXIMA (err_max_a/err_max_b), never an RMS.
        let label = if xc.active().contains(&true) {
            "uks"
        } else {
            "uhf"
        };
        crate::driver::log_scf_iter(
            inp.ctx,
            config,
            (label, "UHF"),
            iter,
            (energy, de),
            mon,
            err_max,
            None,
        );
        (sig, err_max)
    }

    /// [`crate::rhf::AufbauVeto::apply`] on this iteration's Fock matrices and
    /// densities. Not where the occupation is non-aufbau by choice
    /// ([`UhfInputs::aufbau_by_design`]), not under the degenerate-flip pin,
    /// whose Kohn-Sham state is non-aufbau by construction (see `FlipPin`), nor
    /// for a degenerate swap, which has its own acceptance test.
    fn veto_non_aufbau(
        &mut self,
        inp: &UhfInputs<'_, '_>,
        conv_exit: Option<ScfExit>,
        iter: usize,
        swapped: bool,
    ) -> Result<Option<ScfExit>, FerricError> {
        if !inp.aufbau_by_design() || self.exit_gate.pinned() || swapped {
            return Ok(conv_exit);
        }
        let (f, d) = ((&self.f_a, &self.f_b), (&self.d_a, &self.d_b));
        self.aufbau_veto.apply(
            conv_exit,
            || one_step_drop_and_tol(inp, f, d),
            iter,
            "UHF",
            inp.ctx.is_root(),
            &mut self.last_report,
        )
    }

    /// Replace the densities by their average with `old`, if given
    /// ([`crate::rhf::AufbauVeto`]).
    fn average_densities(&mut self, old: Option<(Array2<f64>, Array2<f64>)>) {
        if let Some((d_a, d_b)) = old {
            self.d_a = 0.5 * (&self.d_a + &d_a);
            self.d_b = 0.5 * (&self.d_b + &d_b);
            // Not `C_occ C_occᵀ` of any orbitals: DF-K takes the density.
            (self.d_occ_a, self.d_occ_b) = (None, None);
        }
    }

    /// The convergence and ladder decision.
    ///
    /// Energy + total-density change (ΔP), the same ORCA/PySCF gate as
    /// solve_rhf — NOT the DIIS commutator, which parks on the
    /// naux-dependent RI noise floor and never drains (see
    /// rhf::scf_converged). Two orbital-gradient amendments (see
    /// `UhfExitGate`): a UKS degenerate-swap stationary point is accepted, a
    /// stagnated non-stationary state is refused. A divergence or stall is an
    /// error.
    fn gate(
        &mut self,
        inp: &UhfInputs<'_, '_>,
        xc: &crate::driver::OpenShellXc<'_>,
        jk: &mut crate::driver::OpenShellJk<'_>,
        (iter, jk_ladder): (usize, &crate::jk_ladder::JkLadder),
        (energy, sig, err_max): (f64, crate::rhf::ConvergenceSignals, f64),
    ) -> Result<UhfGate, FerricError> {
        let config = inp.config;
        let (conv_exit, swapped) = self.exit_gate.decide(
            &mut jk.cosx_sched,
            UhfIterGradients {
                iter,
                last: self.mon.is_last(config, (iter, config.max_iter), err_max),
                sig,
                err_max,
                err: [&self.err_a, &self.err_b],
                x: inp.x,
                xc_active: xc.active(),
                de_signed: energy - self.mon.prev_e,
            },
            config,
            &mut self.diis,
            inp.ctx.is_root(),
            &mut self.last_report,
        );
        let conv_exit = self.veto_non_aufbau(inp, conv_exit, iter, swapped)?;
        // A converged exit after a mixed J/K build is refused: this iteration
        // is redone in f64 at the same density, from a clean DIIS history and
        // with ΔP/ΔE invalidated (see `crate::jk_ladder::JkExit`).
        let conv_exit = match jk_ladder.veto_mixed_exit(conv_exit) {
            crate::jk_ladder::JkExit::Proceed(c) => c,
            crate::jk_ladder::JkExit::RedoInF64 => {
                self.diis.reset();
                self.mon.invalidate_deltas();
                return Ok(UhfGate::Redo);
            }
        };
        crate::driver::bail_if_diverged_or_stalled(
            &mut self.mon,
            (energy, err_max, iter),
            config,
            conv_exit.is_some(),
        )?;
        Ok(if iter > 1 && conv_exit.is_some() {
            let (report, root) = (self.last_report.as_mut(), inp.ctx.is_root());
            crate::density_target::note_accepted(config, report, root);
            UhfGate::Converged(swapped)
        } else {
            UhfGate::Iterate
        })
    }

    /// Finalization at a converged exit: the f64 V_xc, the one-step
    /// stationarity check, the returned eigenpairs, the ⟨S²⟩ diagnostic, the
    /// opt-in stability analysis and COSX final-grid pass, the gradient
    /// hand-off, and the result.
    fn converged(
        self,
        inp: &UhfInputs<'_, '_>,
        xc: &crate::driver::OpenShellXc<'_>,
        jk: &mut crate::driver::OpenShellJk<'_>,
        (energy, iter, swapped): (f64, usize, bool),
    ) -> Result<ScfResult, FerricError> {
        let (ctx, config) = (inp.ctx, inp.config);
        let (nocc_a, nocc_b) = inp.nocc;
        let (diag_a, diag_b) = inp.diag;
        let s = &inp.env.s;
        let UhfState {
            d_a,
            d_b,
            d_occ_a,
            d_occ_b,
            mut f_a,
            mut f_b,
            exit_gate,
            mut last_report,
            last_induced_dipoles,
            ..
        } = self;
        // A converged SCF returns f64 V_xc (see `UksXcContribution::refine_last_to_f64_uks`).
        if let Some(x) = xc.xc_contrib.as_ref() {
            x.refine_last_to_f64_uks(&mut f_a, &mut f_b);
        }
        // Returned MOs must reproduce the returned density: after a
        // degenerate swap the aufbau eigenvectors of F hold the OTHER
        // member of the pair (`occupied_by_density`). Per spin, and only for
        // an integer density (`reorder_exit_mos`).
        // A MOM state, or a plain ΔP exit, can also settle on an integer D
        // that is not the aufbau state of F[D]; then the spin gets D's
        // semicanonical orbitals, occupied ones first
        // (`exit_mos_building_density`; not under symmetry blocking, see
        // `exit_eigenpairs`).
        // A pinned state is non-aufbau by construction (its flip was
        // MEASURED not to lower E, see `FlipPin`): the one-step model drop
        // is its inverted gap, not a stationarity defect. Its
        // stationarity is the gate's: ΔP/ΔE plus the gradient veto.
        if inp.aufbau_by_design() && !exit_gate.pinned() {
            let (drop, tol) = one_step_drop_and_tol(inp, (&f_a, &f_b), (&d_a, &d_b))?;
            if let Some(rep) = last_report.as_mut() {
                rep.one_step_energy_drop = Some(drop);
                crate::result::warn_if_non_stationary("UHF", drop, tol, ctx.is_root());
            }
        }
        let (eps_a, c_a_f) = exit_eigenpairs(
            diag_a,
            ExitSpin {
                f: &f_a,
                s,
                x: inp.x,
                d: &d_a,
                d_occ: d_occ_a.as_ref(),
            },
            nocc_a,
            swapped,
        )?;
        let (eps_b, c_b_f) = exit_eigenpairs(
            diag_b,
            ExitSpin {
                f: &f_b,
                s,
                x: inp.x,
                d: &d_b,
                d_occ: d_occ_b.as_ref(),
            },
            nocc_b,
            swapped,
        )?;
        // ⟨S²⟩ diagnostic
        let s2 = expectation_s_squared(&c_a_f, &c_b_f, s, nocc_a, nocc_b);
        let s_true = 0.5 * (nocc_a as f64 - nocc_b as f64);
        let s_ideal = s_true * (s_true + 1.0);
        if s2 > s_ideal + 0.1 {
            eprintln!(
                "UHF warning: spin contamination ⟨S²⟩ = {:.4} (ideal {:.4})",
                s2, s_ideal
            );
        }
        let density_total = &d_a + &d_b;

        // ── Opt-in internal stability analysis (UHF/UKS) ─────────────────
        // Runs ONLY at a converged exit and ONLY when the flag is set; with
        // `check_stability = false` (the default) nothing below is
        // constructed, so this branch is bit-identical to a build with no
        // stability support. Diagnostic: it warns, it never Errs.
        let stability = if config.check_stability {
            stability_uhf(
                ctx,
                inp.mol,
                inp.prep,
                inp.bounds,
                config,
                &c_a_f,
                &c_b_f,
                &f_a,
                &f_b,
                &d_a,
                &d_b,
                nocc_a,
                nocc_b,
                xc.xc_contrib.as_deref(),
                inp.k_mix,
                inp.env.ooc_budget,
                inp.fock_mod.is_some(),
                (inp.rsh_response, &jk.responses()),
            )
        } else {
            None
        };
        // COSX final-grid pass (opt-in, `CosxConfig::final_grid`):
        // `k_a_buf`/`k_b_buf` hold K_scf(D_σ) from this iteration's build.
        let (energy, cosx_final) = match (inp.pluggable_k_kind, config.cosx.final_grid.as_ref()) {
            (Some(KBuilderKind::Cosx), Some(fg)) => {
                let rec = crate::cosx_k::run_final_pass(
                    ctx,
                    inp.mol,
                    inp.prep,
                    &crate::fock_assembly::cosx_config_for_scf(&config.cosx, inp.bounds)?,
                    fg,
                    inp.env.ooc_budget,
                    energy,
                    &[
                        (&d_a, &jk.k_a_buf, -0.5 * inp.c_k),
                        (&d_b, &jk.k_b_buf, -0.5 * inp.c_k),
                    ],
                    // RIJCOSX: `j_buf` holds the fitted J(D_a + D_b) of the
                    // same build.
                    jk.df_j.is_some().then_some(crate::cosx_k::FinalPassJ {
                        d_total: &density_total,
                        j_scf: &jk.j_buf,
                        bounds: inp.bounds,
                        thresh: config.integral_thresh,
                    }),
                )?;
                (rec.e_final, Some(rec))
            }
            _ => (energy, None),
        };
        crate::raw_handoff::keep_for_gradient(
            config,
            ctx,
            inp.mol,
            inp.prep,
            &mut jk.df_j,
            inp.df_jk_route.as_ref(),
            &[nocc_a, nocc_b],
        );
        Ok(ScfResult {
            pcm: inp.config.pcm.clone(),
            xc_grids: None,
            guess_basis: None,
            spin: Spin::Unrestricted,
            energy,
            density_total,
            density_alpha: d_a,
            density_beta: Some(d_b),
            mos_alpha: c_a_f,
            mos_beta: Some(c_b_f),
            eps_alpha: eps_a,
            eps_beta: Some(eps_b),
            fock_alpha: f_a,
            fock_beta: Some(f_b),
            converged: true,
            exit: ScfExit::Converged,
            iterations: iter,
            computed_quartets: jk.total_quartets,
            induced_dipoles: last_induced_dipoles,
            stability,
            // No external check on a UHF reference: the UHF-internal
            // Hessian already spans the independent alpha/beta rotations
            // that an RHF->UHF check would open up, so there is no
            // additional spin-symmetry-breaking channel to test. (UHF->GHF
            // is a further external channel and is not implemented.)
            stability_external: None,
            df_jk: inp.df_jk_route.clone(),
            rohf_spin_focks: None,
            xc: None,
            cosx_final,
            cosx_schedule: crate::cosx_schedule::record(&jk.cosx_sched),
            rsh_lr: None,
            convergence: last_report,
            precision: Default::default(),
            relativistic: None,
        })
    }

    /// Finalization at max_iter: the best-effort state, which the caller
    /// decides what to do with. `solve_uhf` / `solve_uhf_with_guess` keep
    /// their Err contract (every existing caller unwraps or `?`s them, and
    /// silently handing those an unconverged result would be a regression);
    /// `solve_uhf_best_effort` returns it, so an open-shell convergence
    /// ladder can carry a failed rung's best-effort density forward as the
    /// next rung's guess, as `solve_rhf_ladder` does with RHF's
    /// `RhfState::nonconverged`.
    ///
    /// Orbital energies and Fock matrices are not retained across the loop
    /// (they are rebuilt each iteration), so the core-Hamiltonian eigenvalues
    /// stand in. The density and MOs -- the parts a ladder restart actually
    /// consumes -- are the genuine converged-so-far values.
    fn max_iter(self, inp: &UhfInputs<'_, '_>, jk: &crate::driver::OpenShellJk<'_>) -> ScfResult {
        let h = &inp.env.h;
        let (eps_a_last, eps_b_last) = match diagonalize(h, inp.x) {
            Ok((e, _)) => (e.clone(), e),
            Err(_) => (vec![0.0; self.c_a.ncols()], vec![0.0; self.c_a.ncols()]),
        };
        let density_total = &self.d_a + &self.d_b;
        ScfResult {
            pcm: inp.config.pcm.clone(),
            xc_grids: None,
            guess_basis: None,
            spin: Spin::Unrestricted,
            energy: self.mon.prev_e,
            density_total,
            density_alpha: self.d_a,
            density_beta: Some(self.d_b),
            mos_alpha: self.c_a,
            mos_beta: Some(self.c_b),
            eps_alpha: eps_a_last,
            eps_beta: Some(eps_b_last),
            fock_alpha: h.clone(),
            fock_beta: Some(h.clone()),
            converged: false,
            exit: ScfExit::MaxIter,
            iterations: inp.config.max_iter,
            computed_quartets: jk.total_quartets,
            induced_dipoles: self.last_induced_dipoles,
            stability: None,
            stability_external: None,
            df_jk: inp.df_jk_route.clone(),
            rohf_spin_focks: None,
            xc: None,
            cosx_final: None,
            cosx_schedule: crate::cosx_schedule::record(&jk.cosx_sched),
            rsh_lr: None,
            convergence: self.last_report,
            precision: Default::default(),
            relativistic: None,
        }
    }

    /// Install new MOs (the TRAH restore and step, and the Newton step):
    /// densities and the DF-K C_occ cache from them, recording ΔP over the
    /// total density. DF-K builds K_σ from the C_occ cache and J from D_σ, so
    /// every C update must refresh both; a stale cache would give K at the
    /// last DIIS orbitals and J at the current ones -- a wrong energy and a
    /// wrong ρ.
    fn take_orbitals(&mut self, inp: &UhfInputs<'_, '_>, (c_a, c_b): (Array2<f64>, Array2<f64>)) {
        let (nocc_a, nocc_b) = inp.nocc;
        let d_tot_old = &self.d_a + &self.d_b;
        self.c_a = c_a;
        self.c_b = c_b;
        self.d_a = density(&self.c_a, nocc_a);
        self.d_b = density(&self.c_b, nocc_b);
        self.d_occ_a = occ_or_none(&self.c_a, nocc_a);
        self.d_occ_b = occ_or_none(&self.c_b, nocc_b);
        let d_tot_new = &self.d_a + &self.d_b;
        self.mon.record_density_change(&d_tot_new, &d_tot_old);
    }

    /// The second-order orbital updates, in precedence order: TRAH, Newton.
    fn second_order_step(
        &mut self,
        inp: &UhfInputs<'_, '_>,
        xc: &crate::driver::OpenShellXc<'_>,
        jk: &mut crate::driver::OpenShellJk<'_>,
        (iter, energy, err_max): (usize, f64, f64),
    ) -> Result<UhfStep, FerricError> {
        if self.stall.observe(err_max) && inp.config.verbose {
            eprintln!(
                "[uhf] iter {iter}: DIIS error stopped falling (err_max {err_max:.2e}); \
                 shifting the virtual orbitals by {STALL_LEVEL_SHIFT} Eh (ramped down \
                 with err_max) for the rest of the solve"
            );
        }
        let (step, after_rejection, collapsed) =
            self.trah_step(inp, xc, jk, (iter, energy, err_max))?;
        if let Some(step) = step {
            return Ok(step);
        }
        // TRAH did not step this iteration (not run, or ran and declined): the
        // iteration goes to Newton/DIIS. Counted here, not at the gate, so a
        // decline right after a rejection is seen too.
        crate::trah::note_handoff_if_after_rejection(after_rejection, collapsed);
        self.newton_step(inp, xc, jk, (iter, err_max))
    }

    /// ── Trust-region augmented-Hessian (TRAH) update, UHF/UKS ──
    ///
    /// Opt-in via `config.trah_trigger`; `None` (the default) skips the whole
    /// step, so the iteration is bit-identical to a build with no TRAH
    /// support (`tests/trah_off_is_bit_identical.rs`). Structure, gates and
    /// the two-phase ρ scheme are those of the RHF step
    /// (`rhf::RhfState::trah_step`) — see its comment for the reasoning. The
    /// α and β rotations are solved as ONE coupled trust-region problem (see
    /// `crate::trah::uhf_trah_step`).
    ///
    /// A held degenerate-flip pin (`FlipPin`) arms TRAH whatever
    /// `trah_trigger` says: the held state's hole-orientation mode is nearly
    /// flat (curvature at the grid-anisotropy level) and its Roothaan coupling
    /// has the inverted pair's NEGATIVE denominator, so DIIS either parks on a
    /// stationary orientation of either curvature or wanders (MEASURED on OH,
    /// pin under DIIS: 5° and 13° tilts never converged, err_max parked at
    /// 2e-8..5e-8 for 190 iterations; a virtual-block shift instead walked the
    /// energy UP by 2e-6 Ha). TRAH rotates the held orbitals with the true
    /// Hessian, keeps the occupation by construction, and descends.
    ///
    /// Returns `(Some(step), ..)` when TRAH decided the iteration, `None`
    /// when it goes to Newton/DIIS, and the hand-off bookkeeping
    /// `(after_rejection, collapsed)`.
    fn trah_step(
        &mut self,
        inp: &UhfInputs<'_, '_>,
        xc: &crate::driver::OpenShellXc<'_>,
        jk: &mut crate::driver::OpenShellJk<'_>,
        (iter, energy, err_max): (usize, f64, f64),
    ) -> Result<(Option<UhfStep>, bool, bool), FerricError> {
        let config = inp.config;
        let pin_held = self.exit_gate.held();
        if pin_held && self.trah.state.is_none() {
            self.trah.state = Some(crate::trah::TrahState::new(config.trah));
        }
        // Armed below the trigger -- OR once TRAH has ENGAGED (see the RHF
        // step for why: a step may legitimately RAISE err_max, and handing the
        // next iteration to DIIS walked straight back into the saddle; pinned
        // in `tests/trah_hard_case.rs` and `tests/saddle_repair_compare.rs`)
        // -- or under a held pin.
        let trah_armed = (config
            .trah_trigger
            .is_some_and(|t| err_max < t || self.trah.engaged)
            || pin_held)
            && iter > 3
            && inp.k_mix.omega == 0.0
            && !crate::rohf::xc_is_metagga(config.xc.as_deref())
            && !inp.fractional_blocks_second_order;
        let arm = self.trah.arm(trah_armed);
        if !arm.runs {
            return Ok((None, arm.after_rejection, arm.collapsed));
        }
        // Phase 1: score the pending step against the energy just computed.
        let verdict = self.trah.assess(energy, iter, crate::trah::note_rho_uhf);
        if verdict == Some(crate::trah::TrahVerdict::Rejected) {
            if let Some(undo) = self.trah.reject(iter) {
                // Undo, recording the density motion so the convergence
                // monitor sees it (an undo hidden from dp_rms could let the
                // loop "converge" on a density it had just discarded).
                self.take_orbitals(inp, undo);
            }
            // After a REJECTION we do not step this iteration: `f` was built
            // from the density just discarded, so an MO-basis Fock formed
            // from it would be a gradient at the wrong point. The loop
            // continues, rebuilds F from the restored density, and steps on
            // the NEXT iteration at the already-contracted radius.
            return Ok((Some(UhfStep::Continue), arm.after_rejection, arm.collapsed));
        }
        // Phase 2: step from the current point.
        if self.trah_phase2(inp, xc, jk, (iter, energy))? {
            return Ok((Some(UhfStep::Continue), arm.after_rejection, arm.collapsed));
        }
        // A held pin whose TRAH model has nothing left to gain is done:
        // re-evaluate at this same density (ΔP = 0 is already recorded) and
        // let the gate end the run. Falling through to DIIS instead
        // extrapolated from the pre-TRAH history and threw the converged
        // state away (MEASURED on OH at 71° tilt: err_max 3.7e-9 → an
        // orbital-sized jump, E up 3.1e-6 Ha).
        if pin_held {
            return Ok((Some(UhfStep::Continue), arm.after_rejection, arm.collapsed));
        }
        Ok((None, arm.after_rejection, arm.collapsed))
    }

    /// TRAH phase 2: the coupled α/β trust-region step, or a decline when
    /// the model predicts nothing worth taking. Returns whether the orbitals
    /// moved.
    fn trah_phase2(
        &mut self,
        inp: &UhfInputs<'_, '_>,
        xc: &crate::driver::OpenShellXc<'_>,
        jk: &mut crate::driver::OpenShellJk<'_>,
        (iter, energy): (usize, f64),
    ) -> Result<bool, FerricError> {
        let config = inp.config;
        let (nocc_a, nocc_b) = inp.nocc;
        let (c_a, c_b) = (&self.c_a, &self.c_b);
        let f_a_mo = c_a.t().dot(&self.f_a).dot(c_a);
        let f_b_mo = c_b.t().dot(&self.f_b).dot(c_b);

        // The f_xc response, as the Newton step builds it: on the KS
        // evaluator's screened grid, else a dense kernel whose duplicate
        // chi+dchi cache is gated first.
        let fxc_storage = uks_fxc_response(
            xc.xc_contrib.as_deref(),
            (inp.mol, inp.prep, config),
            (&self.d_a, &self.d_b),
            TRAH_FXC_LABEL,
        )?;
        let fxc_ref: Option<&crate::rohf_newton::FxcResponse<'_>> = fxc_storage.as_deref();

        let responses = jk.responses();
        let inputs = crate::uhf_newton::UhfNewtonInputs {
            prep: inp.prep,
            bounds: inp.bounds,
            c_a,
            c_b,
            f_a_mo: &f_a_mo,
            f_b_mo: &f_b_mo,
            nocc_a,
            nocc_b,
            k_mix_sr: if xc.xc_contrib.is_some() {
                inp.c_k
            } else {
                1.0
            },
            rsh: inp.rsh_response,
            fxc: fxc_ref,
            thresh: config.integral_thresh,
            ooc_budget: inp.env.ooc_budget,
            j_response: responses.j(),
            k_response: responses.k(),
        };
        let radius = self
            .trah
            .state
            .as_ref()
            .map(|s| s.radius())
            .expect("trah_state is Some inside the armed branch");
        let (ca_new, cb_new, step) =
            crate::trah::uhf_trah_step(inp.ctx, &inputs, radius, &config.trah)?;

        // Decline a step the model says is worthless, as the RHF loop does
        // (`TrahConfig::predicted_min`). Measured on UKS/PBE OH/cc-pVDZ: from
        // iteration 17 the model predicted -6.0e-15, the energy moved by
        // exactly 0, rho = 0 rejected it, and the identical step was
        // recomputed 28 times (74 iterations against DIIS's 33). Declining
        // falls through to DIIS, and recording a zero density change lets the
        // normal convergence test end the run.
        if step.predicted.abs() < config.trah.predicted_min {
            if crate::rhf::scf_trace() {
                eprintln!(
                    "TRAH iter={iter}: predicted |{:.3e}| < {:.0e}, \
                     nothing left to gain -- deferring to DIIS",
                    step.predicted, config.trah.predicted_min
                );
            }
            if let Some(st) = self.trah.state.as_mut() {
                st.clear_pending();
            }
            self.trah.undo = None;
            crate::trah::note_trah_null_step_declined();
            self.trah.engaged = false;
            let d_tot = &self.d_a + &self.d_b;
            self.mon.record_density_change(&d_tot, &d_tot);
            return Ok(false);
        }
        if crate::rhf::scf_trace() {
            eprintln!(
                "TRAH iter={iter}: ‖κ‖={:.3e} Δ={:.3e} μ={:.3e} α={:.1} \
                 ΔE_pred={:.3e} solves={} boundary={}",
                step.norm,
                radius,
                step.level_shift,
                step.alpha,
                step.predicted,
                step.shift_iterations,
                step.on_boundary
            );
        }
        self.trah.undo = Some((self.c_a.clone(), self.c_b.clone()));
        if let Some(st) = self.trah.state.as_mut() {
            st.record_step(energy, &step);
        }
        crate::trah::note_trah_step();
        self.trah.engaged = true;
        self.take_orbitals(inp, (ca_new, cb_new));
        Ok(true)
    }

    /// ── Second-order (Newton) update, UHF/UKS ──
    ///
    /// When enabled (newton_trigger > 0) and err_max has dropped below the
    /// trigger, take a damped-Newton step on the α/β orbital rotations
    /// instead of DIIS. For UKS this uses the SAME f_xc kernel the ROKS
    /// Newton path uses (via FxcKernelStore; LDA, GGA or the τ kernel for
    /// meta-GGA). Gated to the non-RSH case (ω = 0). The REASON is not the
    /// matvec's kernel: since #292 the matvec builds
    /// `c_SR·δK[erfc(ω)] + c_LR·δK[erf(ω)]` from the converged Fock's own DF-K
    /// fitters (`crate::rsh_response`, threaded via `UhfNewtonInputs::rsh`),
    /// and that response is finite-difference-validated at ω ≠ 0 to 5.3e-12
    /// and matches PySCF's dense UKS Hessian on O2/def2-SVP/ωB97X-V to 1.0e-7
    /// relative. The gate stays only because LIFTING it changes the SCF
    /// trajectory of every RSH run, which needs its own convergence
    /// measurement (iteration counts, no regressions across the RSH test set)
    /// that has not been made. Stability analysis — which drives the same
    /// matvec through Davidson — is already unblocked.
    fn newton_step(
        &mut self,
        inp: &UhfInputs<'_, '_>,
        xc: &crate::driver::OpenShellXc<'_>,
        jk: &mut crate::driver::OpenShellJk<'_>,
        (iter, err_max): (usize, f64),
    ) -> Result<UhfStep, FerricError> {
        let config = inp.config;
        let (nocc_a, nocc_b) = inp.nocc;
        let use_newton = config.newton_trigger > 0.0
            && iter > 3
            && err_max < config.newton_trigger
            && inp.k_mix.omega == 0.0
            && !inp.fractional_blocks_second_order;
        if !use_newton {
            return Ok(UhfStep::Diis);
        }
        let (c_a, c_b) = (&self.c_a, &self.c_b);
        let f_a_mo = c_a.t().dot(&self.f_a).dot(c_a);
        let f_b_mo = c_b.t().dot(&self.f_b).dot(c_b);

        // The f_xc kernel (LDA, GGA or meta-GGA) at the reference density,
        // once per Newton step (None for pure UHF); the response closure owns
        // it. It runs on the SCF's own screened XC grid and AO cache
        // (`UksXcContribution::polarized_fxc`, `rohf::polarized_fxc_response`).
        //
        // Only an evaluator without a screened grid falls back to the dense
        // `FxcKernelStore`, which builds a SECOND (nbf, npts) chi + (3, nbf,
        // npts) dchi cache on the same grid: 1.31 GB at benzene/aug-cc-pVTZ,
        // 13.49 GB at danuglipron/def2-SVP, on top of the KS cache. That
        // fallback is gated here first: `available_budget_now` reads this
        // process's live RSS (the resident KS cache included) against the 0.9
        // headroom fraction, so a duplicate that would not fit is a clean
        // `Err` rather than a silent OOM. `check_ao_grid_budget` inside
        // `eval_basis_and_grad_on_points` cannot see the live KS cache, so it
        // would re-approve the duplicate against the whole budget.
        let fxc_storage = uks_fxc_response(
            xc.xc_contrib.as_deref(),
            (inp.mol, inp.prep, config),
            (&self.d_a, &self.d_b),
            NEWTON_FXC_LABEL,
        )?;
        let fxc_ref: Option<&crate::rohf_newton::FxcResponse<'_>> = fxc_storage.as_deref();

        let responses = jk.responses();
        let inputs = crate::uhf_newton::UhfNewtonInputs {
            prep: inp.prep,
            bounds: inp.bounds,
            c_a,
            c_b,
            f_a_mo: &f_a_mo,
            f_b_mo: &f_b_mo,
            nocc_a,
            nocc_b,
            k_mix_sr: if xc.xc_contrib.is_some() {
                inp.c_k
            } else {
                1.0
            },
            rsh: inp.rsh_response,
            fxc: fxc_ref,
            thresh: config.integral_thresh,
            ooc_budget: inp.env.ooc_budget,
            j_response: responses.j(),
            k_response: responses.k(),
        };
        let (c_a_n, c_b_n, _kmax) = crate::uhf_newton::uhf_newton_step(
            inp.ctx,
            &inputs,
            config.level_shift.max(1e-6),
            0.2, // trust radius
            20,
            1e-7,
        )?;
        self.take_orbitals(inp, (c_a_n, c_b_n));
        Ok(UhfStep::Continue)
    }

    /// The DIIS orbital update: coupled extrapolation (one set of
    /// coefficients applied to both spin Fock histories), the damped
    /// virtual-block level shift, the per-spin diagonalization, the
    /// degenerate-flip pin and MOM, and the densities (integer or
    /// fractional), recording ΔP over the total density.
    fn diis_step(
        &mut self,
        inp: &UhfInputs<'_, '_>,
        iter: usize,
        phases: &mut ferric_core::timing::PhaseAccumulator,
    ) -> Result<(), FerricError> {
        let config = inp.config;
        let (nocc_a, nocc_b) = inp.nocc;
        let (diag_a, diag_b) = inp.diag;
        let s = &inp.env.s;
        let (plain_step, average) = self.aufbau_veto.begin_step(|| self.diis.reset());
        let extrapolate_t = phases.begin("diis_extrapolate");
        let (mut f_a_new, mut f_b_new) =
            self.diis
                .step_pair(&self.f_a, &self.f_b, &self.err_a, &self.err_b);
        phases.stop(extrapolate_t);
        // Degenerate-flip pin (`FlipPin`). `None` unless a flip engaged it.
        let flip_pin = self.exit_gate.take_pin();
        let pin_now = flip_pin.is_some_and(|p| {
            p != FlipPin::Engage {
                keep_current: false,
            }
        });
        // Optional level shift on each spin's virtual–virtual block, applied
        // after DIIS so the DIIS error / convergence criterion remains
        // anchored to the unshifted Fock. Ramped by err_max
        // (`driver::open_shell_level_shift_ramp`) so the converged Fock is the
        // unshifted stationary point.
        let level_shift = if self.stall.armed {
            inp.effective_level_shift.max(STALL_LEVEL_SHIFT)
        } else {
            inp.effective_level_shift
        };
        if level_shift > 0.0 && iter > 1 && !plain_step {
            let err_max = self
                .err_a
                .iter()
                .chain(self.err_b.iter())
                .map(|v| v.abs())
                .fold(0.0_f64, f64::max);
            let shift_eff = crate::driver::open_shell_level_shift_ramp(level_shift, err_max);
            if shift_eff > 0.0 {
                let (shift_a, shift_b) =
                    virtual_level_shift_terms(&self.c_a, &self.c_b, nocc_a, nocc_b, s, shift_eff);
                f_a_new += &shift_a;
                f_b_new += &shift_b;
            }
        }
        let diagonalize_t = phases.begin("diagonalize");
        let (mut eps_a_new, mut c_a_new) = diag_a.run(&f_a_new)?;
        let (mut eps_b_new, mut c_b_new) = diag_b.run(&f_b_new)?;
        phases.stop(diagonalize_t);

        // Degenerate-flip pin: hold the occupied set by maximum overlap, from
        // the current occupation (`keep_current`) or from the one this aufbau
        // step returns to.
        if flip_pin == Some(FlipPin::Engage { keep_current: true }) {
            self.mom_ref_a = Some(self.c_a.slice(ndarray::s![.., ..nocc_a]).to_owned());
            self.mom_ref_b = Some(self.c_b.slice(ndarray::s![.., ..nocc_b]).to_owned());
        }
        // MOM occupied-orbital selection (per spin) from iter mom_after_iter+1,
        // or from iter 1 against the start (`MomReference::Initial`).
        if (config.mom_after_iter > 0 && iter > config.mom_after_iter)
            || self.mom_from_start
            || pin_now
        {
            (c_a_new, eps_a_new) = mom_pin(c_a_new, eps_a_new, s, self.mom_ref_a.as_ref(), nocc_a);
            (c_b_new, eps_b_new) = mom_pin(c_b_new, eps_b_new, s, self.mom_ref_b.as_ref(), nocc_b);
        }
        self.c_a = c_a_new;
        self.c_b = c_b_new;
        // Update MOM references to the (possibly reordered) occupied blocks, so
        // the next iter pins against the most recent accepted occupation.
        if (config.mom_after_iter > 0 && iter >= config.mom_after_iter) || flip_pin.is_some() {
            self.mom_ref_a = Some(self.c_a.slice(ndarray::s![.., ..nocc_a]).to_owned());
            self.mom_ref_b = Some(self.c_b.slice(ndarray::s![.., ..nocc_b]).to_owned());
        }
        let d_tot_old = &self.d_a + &self.d_b;
        let unaveraged = average.then(|| (self.d_a.clone(), self.d_b.clone()));
        // Density plus the cached occupied MO block for the next iteration's
        // DF-K half-transform; the cache is None whenever the ensemble density
        // is genuinely fractional (see spin_density_and_occ).
        (self.d_a, self.d_occ_a) =
            spin_density_and_occ(&self.c_a, &eps_a_new, nocc_a, config.fractional_occ);
        (self.d_b, self.d_occ_b) =
            spin_density_and_occ(&self.c_b, &eps_b_new, nocc_b, config.fractional_occ);
        self.average_densities(unaveraged);
        // ΔP over the total density (α+β) — consumed at the top of the next
        // iteration by rhf::scf_converged. Drains to zero at the RI fixed point
        // even when the DIIS commutator parks on the naux noise floor.
        let d_tot_new = &self.d_a + &self.d_b;
        self.mon.record_density_change(&d_tot_new, &d_tot_old);
        Ok(())
    }
}

/// The Newton/TRAH/stability matvec responses of the Fock's own J/K builders
/// ([`crate::uhf_newton::ScfResponses`]), so the orbital Hessian
/// differentiates the energy the SCF evaluates (`UhfNewtonInputs::j_response`).
///
/// Lends nothing (both hooks `None`: the matvec's exact four-centre response,
/// which is then the Fock's own kernel) unless a fitted builder exists. An
/// RI-J or DF-K SCF lends it, plus the unfitted half of a mixed route:
/// `DirectJ` (DF-K + conventional J) or `DirectK` (DF-J + direct K). COSX is
/// not lent: one COSX K costs more than the direct build it would replace
/// (see `rhf::lend_scf_jk`). The DF-K hook is the occupied-factor build
/// ([`crate::uhf_newton::OccKResponse`]), so a per-spin response costs two
/// `nocc`-column DF-K builds rather than one `O(naux·n³)` density build.
/// Shared by the UHF/UKS and ROHF/ROKS second-order steps.
pub(crate) fn scf_responses<'b, 'e: 'b>(
    df_j: Option<&'b mut crate::split_rij::RiJ<'e>>,
    df_k: Option<&'b mut crate::df_k::DfK<'e>>,
    direct_j: Option<&'b mut DirectJ<'e>>,
    direct_k: Option<&'b mut DirectK<'e>>,
) -> crate::uhf_newton::ScfResponses<'b> {
    use crate::uhf_newton::ScfResponses;
    if df_j.is_none() && df_k.is_none() {
        return ScfResponses::lend(None, None, None, None);
    }
    ScfResponses::lend(
        df_j.map(|j| j as &'b mut (dyn JBuilder + 'e)),
        df_k,
        direct_j.map(|j| j as &'b mut (dyn JBuilder + 'e)),
        direct_k.map(|k| k as &'b mut (dyn KBuilder + 'e)),
    )
}

/// `check_alloc` label of the TRAH step's dense f_xc fallback.
const TRAH_FXC_LABEL: &str =
    "UHF/UKS TRAH f_xc kernel (duplicate chi+dchi cache on the live KS grid)";
/// `check_alloc` label of the Newton step's dense f_xc fallback.
const NEWTON_FXC_LABEL: &str =
    "UHF/UKS Newton f_xc kernel (duplicate chi+dchi cache on the live KS grid)";

/// The UKS f_xc response for a Newton or TRAH step at `(d_a, d_b)` (`None`
/// for pure UHF, `x = None`)
/// ([`crate::rohf::polarized_fxc_response`]), with the dense fallback's
/// duplicate χ/∇χ cache gated under `label` against the live budget.
fn uks_fxc_response<'s>(
    x: Option<&'s dyn ferric_dft::xc_trait::UksXcContribution>,
    (mol, prep, config): (&Molecule, &PreparedBasis, &UhfConfig),
    d: (&Array2<f64>, &Array2<f64>),
    label: &str,
) -> Result<Option<Box<crate::rohf_newton::FxcResponse<'s>>>, FerricError> {
    let Some(x) = x else {
        return Ok(None);
    };
    let name = config.xc.as_deref().expect("xc_contrib implies Some(xc)");
    // Evaluated only on the dense fallback (it reads this process's RSS).
    let budget = || {
        let main = crate::ks_gradient::KsGradGrids::from_config(config).main;
        let needed = fxc_kernel_duplicate_bytes(prep.nbasis(), mol.atoms.len(), &main);
        (needed, crate::rohf::fxc_no_pool_budget(config))
    };
    crate::rohf::polarized_fxc_response(x, (mol, prep, config, name), d, Some((label, &budget)))
        .map(Some)
}

/// Post-convergence internal stability analysis for a UHF/UKS solution.
///
/// Called ONLY from `solve_uhf_fockmod`'s converged exit and ONLY when
/// `config.check_stability` is set. Returns `None` — meaning "not checked", per
/// [`crate::result::ScfResult::stability`] — whenever the reference is not
/// analysable with the operator that exists, ALWAYS after printing why.
///
/// # The KS trap this function exists to avoid
///
/// [`crate::uhf_newton::hessian_matvec`] takes an OPTIONAL `fxc` response
/// closure. Passing `None` on a KS reference does not fail; it silently
/// analyses the **HF** orbital Hessian at the **KS** density, producing a
/// λ_min for an operator nobody asked about, presented with the same
/// confidence as a correct one. So for `xc.is_some()` this builds the dense
/// [`crate::rohf::FxcKernelStore`] at the same (d_α, d_β) reference (LDA,
/// GGA, hybrid, RSH and τ-only meta-GGA), or, when it does not fit the
/// memory budget, the SCF's screened f_xc response
/// ([`crate::rohf::dense_first_polarized_fxc_response`]); where the reference
/// is not analysable (VV10, a Fock modifier, neither tier fits) it SKIPS with
/// a printed reason.
#[allow(clippy::too_many_arguments)]
fn stability_uhf<'r>(
    ctx: &ParallelContext,
    mol: &Molecule,
    prep: &PreparedBasis,
    bounds: &SchwarzBounds,
    config: &UhfConfig,
    c_a: &Array2<f64>,
    c_b: &Array2<f64>,
    f_a: &Array2<f64>,
    f_b: &Array2<f64>,
    d_a: &Array2<f64>,
    d_b: &Array2<f64>,
    nocc_a: usize,
    nocc_b: usize,
    xc_contrib: Option<&dyn ferric_dft::xc_trait::UksXcContribution>,
    k_mix: ferric_dft::xc_trait::KMix,
    ooc_budget: usize,
    fock_modified: bool,
    (rsh, responses): (
        Option<&'r crate::rsh_response::RshResponse<'r>>,
        &crate::uhf_newton::ScfResponses<'_>,
    ),
) -> Option<crate::stability::StabilityResult> {
    let skip = if fock_modified {
        Some(crate::stability::StabilitySkip::FockModified)
    } else {
        crate::stability::environment_is_analysable(config)
            .and_then(|()| {
                crate::stability::ks_reference_is_analysable(config.xc.as_deref(), k_mix.omega)
            })
            .err()
    };
    if let Some(skip) = skip {
        eprintln!(
            "SCF stability: check requested but SKIPPED — {}. \
             ScfResult::stability is None (not checked), which does NOT mean stable.",
            skip.reason()
        );
        return None;
    }

    // The dense f_xc store, charged while it lives and gated on the live
    // headroom (it sits beside the resident KS cache); when it does not fit,
    // the SCF's screened response (no second AO cache), else a skip.
    let has_xc = xc_contrib.is_some();
    let fxc_storage = if has_xc {
        let name = config.xc.as_deref().expect("has_xc implies Some(xc)");
        match crate::rohf::dense_first_polarized_fxc_response(
            xc_contrib,
            (mol, prep, config, name),
            (d_a, d_b),
            crate::rohf::dense_fxc_limit(config),
        ) {
            Ok((f, tier)) => {
                if tier == crate::rohf::FxcTier::Screened {
                    eprintln!(
                        "SCF stability: the dense f_xc kernel does not fit the memory budget; \
                         using the SCF's screened f_xc response (its own grid and AO cache)."
                    );
                }
                Some(f)
            }
            Err(e) => {
                eprintln!(
                    "SCF stability: check requested but SKIPPED — the f_xc response kernel could \
                     not be built ({e}), and analysing the HF Hessian at a KS density instead \
                     would be a wrong-operator verdict. ScfResult::stability is None."
                );
                return None;
            }
        }
    } else {
        None
    };
    let fxc_ref: Option<&crate::rohf_newton::FxcResponse<'_>> = fxc_storage.as_deref();

    let f_a_mo = c_a.t().dot(f_a).dot(c_a);
    let f_b_mo = c_b.t().dot(f_b).dot(c_b);
    let inputs = crate::uhf_newton::UhfNewtonInputs {
        prep,
        bounds,
        c_a,
        c_b,
        f_a_mo: &f_a_mo,
        f_b_mo: &f_b_mo,
        nocc_a,
        nocc_b,
        k_mix_sr: if has_xc { k_mix.sr } else { 1.0 },
        rsh,
        fxc: fxc_ref,
        thresh: config.integral_thresh,
        ooc_budget,
        // The SCF's own J/K builders (`scf_responses`): the Hessian of the
        // energy this SCF converged, fitted or mixed-route.
        j_response: responses.j(),
        k_response: responses.k(),
    };
    match crate::stability::uhf_internal_stability(ctx, &inputs, &config.stability_config()) {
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
    }
}

/// Bytes the Newton f_xc kernel's own (chi, dchi) cache costs: 4 planes
/// (`AoGridKind::ValueAndGrad` — 1 for chi, 3 for dchi's x/y/z) of
/// `nbf * npts` `f64`s, where `npts = natoms * cfg.n_radial * cfg.n_angular`
/// (the UNPRUNED atomic grid `GgaFxcKernel::new`/`LdaFxcKernel::new` build via
/// `build_atomic_grid`, not `build_atomic_grid_pruned`).
///
/// A pure function of shape only (no rayon/env ambient state) so it is
/// testable without constructing a molecule, basis, or grid. This is exactly
/// the allocation that duplicates the live `xc_contrib` KS grid cache — see
/// the call site's comment in `solve_uhf_fockmod` for the measured magnitude
/// at benzene/aug-cc-pVTZ and danuglipron/def2-SVP shapes.
pub fn fxc_kernel_duplicate_bytes(
    nbf: usize,
    natoms: usize,
    cfg: &ferric_dft::grid::AtomicGridConfig,
) -> usize {
    const PLANES: usize = 4; // chi (1) + dchi x/y/z (3)
    let npts = natoms
        .saturating_mul(cfg.n_radial)
        .saturating_mul(cfg.n_angular);
    PLANES
        .saturating_mul(nbf)
        .saturating_mul(npts)
        .saturating_mul(std::mem::size_of::<f64>())
}

/// For a "forced" UHF on a closed-shell occupation (`nocc_a == nocc_b`), mix the
/// beta HOMO and LUMO by a small angle so the solver can leave the restricted
/// saddle. Skipped under point-group blocking: a blocked closed-shell UHF has
/// identical alpha and beta blocks and cannot leave `alpha = beta`, so the mix
/// would only be projected away (symmetry-broken solutions are outside the
/// blocked space by construction). Also skipped when the occupied orbitals
/// fill the `n_retained` functions the overlap keeps: the LUMO column is then
/// a zero pad, and the rotation would only shrink the HOMO.
fn mix_beta_homo_lumo(
    c_b: &mut Array2<f64>,
    nocc_a: usize,
    nocc_b: usize,
    n_retained: usize,
    blocked: bool,
) {
    let n = c_b.nrows();
    if blocked || nocc_a != nocc_b || nocc_a == 0 || nocc_a >= n.min(n_retained) {
        return;
    }
    let theta = 0.1f64;
    let (cs, sn) = (theta.cos(), theta.sin());
    let homo = nocc_b - 1;
    let lumo = nocc_b;
    for mu in 0..n {
        let h_val = c_b[(mu, homo)];
        let l_val = c_b[(mu, lumo)];
        c_b[(mu, homo)] = cs * h_val + sn * l_val;
        c_b[(mu, lumo)] = -sn * h_val + cs * l_val;
    }
}

/// Largest energy change (Ha) between the two members of an accepted
/// degenerate swap, whatever `energy_conv` is (its default, 1e-3, would admit
/// two distinct states).
const SWAP_MAX_DE: f64 = 1e-5;

/// Lower limit of the gradient bound for a degenerate-swap acceptance:
/// `max(density_conv, 1e-6)`.
///
/// The bound cannot be `density_conv` itself: the swapping state's orbital
/// gradient floors on the arithmetic, and the floor straddles a tight
/// `density_conv`. MEASURED on OH UKS-LDA/STO-3G at the stationary ground
/// state: 9.1e-10 (OpenBLAS Nehalem kernels), 1.1e-9 (Prescott, the CI
/// kernels), 2.2e-9 (native FMA). At `density_conv` 1e-9 the Prescott run
/// therefore never accepted the swap, cycled ground ↔ stagnated state, and
/// ended at `max_iter` (Err) on the RIGHT energy. 1e-6 sits three orders
/// above those floors and three below the veto floor (1e-3). Accepting at
/// this bound loses nothing that `density_conv` could buy here: the swapping
/// density is only defined up to the degenerate rotation (it changes by O(1)
/// every iteration), and the energy error of a gradient g is O(g²); the ΔE
/// bound still applies at full strength.
const SWAP_GRADIENT_FLOOR: f64 = 1e-6;
/// The smallest density move [`degenerate_swap_converged`] takes for a swap.
const SWAP_MIN_DP: f64 = 0.1;

/// One iteration's inputs to [`UhfExitGate::decide`].
struct UhfIterGradients<'a> {
    iter: usize,
    /// The solve ends with this iteration if the gate does not accept it.
    last: bool,
    sig: crate::rhf::ConvergenceSignals,
    /// max over spins of |F_σD_σS − SD_σF_σ| (AO basis, pre-DIIS).
    err_max: f64,
    /// The per-spin AO commutators.
    err: [&'a Array2<f64>; 2],
    /// The lindep-filtered canonical orthogonalizer.
    x: &'a Array2<f64>,
    /// Whether an XC functional is active: (the SCF's own, an injected one).
    /// Either makes this Kohn-Sham.
    xc_active: [bool; 2],
    /// `E_k − E_{k−1}` (signed; meaningful only when `sig.de` is finite):
    /// which end of a degenerate flip is lower.
    de_signed: f64,
}

/// The UHF convergence decision: the shared ΔP/ΔE gate
/// ([`crate::rhf::scf_converged`]) with two orbital-gradient amendments,
/// MEASURED on OH UKS-LDA/STO-3G (`tests/uhf_degenerate_swap.rs`):
/// 1. a UKS degenerate swap at a stationary point is accepted
///    ([`degenerate_swap_converged`]) — the OH β hole flips between π_x and
///    π_y every iteration, so ΔP_max = 1 and the plain gate never passes at
///    the true ground state (−74.0755553242, `err_max` ~2e-9);
/// 2. a ΔP/ΔE-settled state that is not stationary is refused and the DIIS
///    history cleared (`rhf::GradientVeto`, on the orthonormal-basis
///    gradient) — without it DIIS stagnated at that system into a
///    non-aufbau state 0.586 Ha high (`err_max` 0.136), froze D, and the
///    plain gate accepted it.
#[derive(Debug, Default)]
struct UhfExitGate {
    veto: crate::rhf::GradientVeto,
    /// The previous iteration's AO `err_max` (∞ before the first).
    prev_err_max: Option<f64>,
    /// The degenerate-flip occupation pin ([`FlipPin`]); `None` until a flip
    /// engages it, which on a system without a degenerate flip is never.
    pin: Option<FlipPin>,
}

/// The occupation pin engaged at a Kohn-Sham degenerate flip.
///
/// MEASURED on OH ²Π UKS-LDA/STO-3G (`tests/uhf_oh_orientation.rs`): the
/// integer-occupation stationary state is NOT aufbau. Its occupied β π lies
/// 5.0e-3 Ha above the empty β π (the one-step model drop, the same on every
/// grid from 75x110 to 150x590, so it is the functional's self-interaction,
/// not quadrature), and aufbau moves the hole π_x ↔ π_y every iteration.
/// Physically the two ends are degenerate; on the DFT grid they are not: with
/// the bond off the z axis the flip changes E by 2.6e-6..3.3e-6 Ha on the
/// production grid, 2e-9..6e-9 at 75x302 and 6e-11..4e-10 at 99x590 (with the
/// bond ON z the grid's C4 symmetry makes the two ends exactly equal). The
/// swap acceptance ([`degenerate_swap_converged`]) needs that ΔE below
/// `min(energy_conv, 1e-5)`, so tilted orientations cycled to `max_iter`; and
/// where it did accept, the hole's orientation was whatever the eigensolver's
/// rounding picked inside the degenerate pair.
///
/// The pin replaces acceptance with convergence: at the first flip that looks
/// degenerate ([`degenerate_flip`]) the occupation is held from then on by
/// maximum overlap (the MOM rule, `mom_pin`) on the LOWER end of the flip, and
/// DIIS restarts from a clean history (its history mixes both ends). The run
/// then converges through the ordinary ΔP/ΔE gate and gradient veto to a
/// stationary non-aufbau state. Kohn-Sham only (a Hartree-Fock minimiser is
/// aufbau; OH UHF converges aufbau at every orientation), and only where the
/// occupation is aufbau by design (`rhf::aufbau_by_design`: not under a
/// configured MOM, smearing, `fractional_occ` or `irrep_nelec`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FlipPin {
    /// Engaged this iteration; the next occupation update applies it. `true`:
    /// the current density is the lower end, so hold its occupied set now.
    /// `false`: the previous one was lower, so take this aufbau step (back to
    /// that end) and hold its result.
    Engage { keep_current: bool },
    /// Held: each later occupation update is maximum-overlap with the last.
    Held,
}

std::thread_local! {
    static FLIP_PINS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Number of degenerate-flip occupation pins engaged by UHF/UKS solves on the
/// calling thread (test hook: reachability of the pin).
#[doc(hidden)]
pub fn degenerate_flip_pins_on_this_thread() -> usize {
    FLIP_PINS.with(|c| c.get())
}

/// Largest AO orbital gradient (`err_max`, at both ends) at which a flip may
/// engage the pin: the veto floor ([`crate::rhf::VETO_MIN_ORBITAL_GRADIENT`]).
/// MEASURED on OH: the first degenerate flips come at `err_max` 3e-4 → 6e-5
/// (iterations 4-5).
const FLIP_PIN_MAX_GRADIENT: f64 = crate::rhf::VETO_MIN_ORBITAL_GRADIENT;
/// Whether this iteration is a degenerate flip: an orbital-sized density move
/// (`dp_max > 0.5`) between two near-stationary densities (`err_max` below
/// [`FLIP_PIN_MAX_GRADIENT`] at both ends) that changed the energy by less
/// than [`SWAP_MAX_DE`]. A non-degenerate occupation change near a stationary
/// point moves E by about the frontier gap (the one-step model puts OH's
/// inverted π pair at 5e-3 Ha), not by 1e-5.
fn degenerate_flip(
    sig: crate::rhf::ConvergenceSignals,
    err_max: f64,
    prev_err_max: f64,
    iter: usize,
) -> bool {
    iter > 2
        && sig.dp_max > 0.5
        && err_max < FLIP_PIN_MAX_GRADIENT
        && prev_err_max < FLIP_PIN_MAX_GRADIENT
        && sig.de < SWAP_MAX_DE
}

impl UhfExitGate {
    /// Whether [`degenerate_swap_converged`] can accept the Fock build about to
    /// run: its conditions on what is known before the build.
    fn may_accept_swap(&self, dp_max: f64, density_conv: f64) -> bool {
        dp_max > SWAP_MIN_DP
            && self
                .prev_err_max
                .is_some_and(|e| e < density_conv.max(SWAP_GRADIENT_FLOOR))
    }

    /// The exit to take, and whether it is a degenerate-swap acceptance (the
    /// only exit whose MOs may be reordered; per spin, [`reorder_exit_mos`]).
    /// Not refused wholesale under `fractional_occ`: when the frontier is not
    /// degenerate `density_fractional` spreads nothing and the density is the
    /// integer `C_occ·C_occᵀ`, which the reorder must still match.
    fn decide(
        &mut self,
        cosx_sched: &mut Option<crate::cosx_schedule::ScheduleRun>,
        it: UhfIterGradients<'_>,
        config: &UhfConfig,
        diis: &mut Diis,
        announce: bool,
        report: &mut Option<crate::result::ConvergenceReport>,
    ) -> (Option<ScfExit>, bool) {
        let (econv, dconv) = (
            config.energy_conv,
            crate::density_target::in_force(config, it.last),
        );
        let prev_err_max = self
            .prev_err_max
            .replace(it.err_max)
            .unwrap_or(f64::INFINITY);
        let plain = crate::rhf::scf_converged(it.sig, econv, dconv, config.density_max_conv);
        // A degenerate flip engages the occupation pin instead of being
        // accepted (see `FlipPin`); once held, no flip is left to accept.
        let ks = it.xc_active.contains(&true);
        if ks && self.try_engage_pin(&it, config, prev_err_max) {
            diis.reset();
            return (None, false);
        }
        // Never under a pin: the ΔP of the iteration after an `Engage {
        // keep_current: false }` is that engage's own deliberate flip back,
        // and accepting it exited at whatever hole orientation the run
        // started from (MEASURED: a guess rotated 0.5 rad inside the π pair
        // exited at iteration 4, 8.9e-8 Ha above the minimum).
        let swap = plain.is_none()
            && ks
            && self.pin.is_none()
            && degenerate_swap_converged(it.sig, it.err_max, prev_err_max, it.iter, econv, dconv);
        let settled = if swap {
            Some(ScfExit::Converged)
        } else {
            plain
        };
        let gated = crate::cosx_schedule::gate(cosx_sched, it.iter, it.sig.dp_max, settled);
        let orbital_gradient = || {
            it.err
                .iter()
                .map(|e| crate::rhf::orthogonal_gradient_max(it.x, e))
                .fold(0.0f64, f64::max)
        };
        let (exit, vetoed) = self.veto.apply(
            gated,
            orbital_gradient,
            it.iter,
            dconv,
            "UHF",
            announce,
            report,
        );
        if vetoed {
            diis.reset();
        }
        (exit, swap && exit.is_some())
    }

    /// Engage the occupation pin if this KS iteration is a degenerate flip
    /// (and no pin is set and the config is aufbau by design). The pin keeps
    /// whichever end of the flip has the lower energy.
    fn try_engage_pin(
        &mut self,
        it: &UhfIterGradients<'_>,
        config: &UhfConfig,
        prev_err_max: f64,
    ) -> bool {
        if self.pin.is_some()
            || !crate::rhf::aufbau_by_design(config)
            || !degenerate_flip(it.sig, it.err_max, prev_err_max, it.iter)
        {
            return false;
        }
        let keep_current = it.de_signed <= 0.0;
        self.pin = Some(FlipPin::Engage { keep_current });
        FLIP_PINS.with(|c| c.set(c.get() + 1));
        if crate::rhf::scf_trace() {
            eprintln!(
                "UHF iter={}: degenerate flip (dE {:.3e}, dp_max {:.3}, err_max {:.3e}): \
                 occupation pinned on the {} end",
                it.iter,
                it.de_signed,
                it.sig.dp_max,
                it.err_max,
                if keep_current { "current" } else { "previous" }
            );
        }
        true
    }

    fn record(&self) -> Option<crate::result::GradientVetoes> {
        self.veto.record()
    }

    /// Whether the degenerate-flip pin has engaged (pending or held).
    fn pinned(&self) -> bool {
        self.pin.is_some()
    }

    /// Whether the pin holds an occupation already applied (the iteration
    /// after it engaged, onward).
    fn held(&self) -> bool {
        self.pin == Some(FlipPin::Held)
    }

    /// The pin to apply at this iteration's occupation update, advancing an
    /// `Engage` to `Held`.
    fn take_pin(&mut self) -> Option<FlipPin> {
        let p = self.pin;
        if p.is_some() {
            self.pin = Some(FlipPin::Held);
        }
        p
    }
}

/// A stationary point whose occupied set swaps between degenerate orbitals on
/// every iteration.
///
/// OH doublet: the β hole flips between π_x and π_y each step, so ΔP_max = 1
/// and [`crate::rhf::scf_converged`] can never pass, although each density is
/// stationary (`err_max` ~1e-9 MEASURED at −74.0755553242). Accept when the
/// density moved by an orbital-sized amount (`dp_max > 0.1`) while the
/// orbital gradient is below `max(density_conv, SWAP_GRADIENT_FLOOR)` at BOTH
/// ends of the swap (this iteration and the previous one) and the energy
/// moved by less than
/// `min(energy_conv, 1e-5)`: a swap between degenerate orbitals at a
/// stationary point, not a descending run or a hop between distinct states.
/// The caller restricts it to Kohn-Sham: a UHF (Hartree-Fock) minimiser is
/// aufbau, so a swapping HF state is not one to accept.
fn degenerate_swap_converged(
    sig: crate::rhf::ConvergenceSignals,
    err_max: f64,
    prev_err_max: f64,
    iter: usize,
    energy_conv: f64,
    density_conv: f64,
) -> bool {
    let bound = density_conv.max(SWAP_GRADIENT_FLOOR);
    iter > 2
        && sig.dp_max > SWAP_MIN_DP
        && err_max < bound
        && prev_err_max < bound
        && sig.de < energy_conv.min(SWAP_MAX_DE)
}

/// Whether one spin's exit MOs are reordered to build its density: after a
/// degenerate-swap acceptance (`swapped`, from [`UhfExitGate::decide`]) and
/// only when that spin's density is integer. `d_occ` is the occupied-block
/// cache that built the exit density, `Some` exactly when `D = C_occ·C_occᵀ`
/// (see `spin_density_and_occ`); a fractional ensemble density has no integer
/// occupied set to identify, so it keeps the aufbau eigenpairs.
fn reorder_exit_mos(swapped: bool, d_occ: Option<&Array2<f64>>) -> bool {
    swapped && d_occ.is_some()
}

/// Order one spin's eigenpairs so the first `nocc` columns are the
/// eigenvectors carrying the most weight in `d` (`w_p = c_pᵀ S D S c_p`),
/// each block kept in ascending eigenvalue order with `eps` permuted to match.
///
/// Applied (`apply`) only to an exit accepted as a degenerate swap
/// ([`degenerate_swap_converged`]): there `d` occupies the other member of
/// the degenerate pair, and returning the aufbau `C` would hand downstream
/// code (gradients, post-HF) occupied orbitals that do not build the returned
/// density. Every other exit is left to `exit_mos_building_density`. Not
/// `mom::mom_reorder`, which scrambles the occupied order. The reordered
/// result has an occupied eigenvalue above a virtual one, which is how
/// `hessian::uhf_state_refusal` recognises it.
fn occupied_by_density(
    (eps, c): (Vec<f64>, Array2<f64>),
    s: &Array2<f64>,
    d: &Array2<f64>,
    nocc: usize,
    apply: bool,
) -> (Vec<f64>, Array2<f64>) {
    let n = c.ncols();
    if !apply || nocc == 0 || nocc >= n {
        return (eps, c);
    }
    let sc = s.dot(&c);
    let w = (sc.t().dot(d) * sc.t()).sum_axis(ndarray::Axis(1));
    let mut by_weight: Vec<usize> = (0..n).collect();
    by_weight.sort_by(|&p, &q| w[q].total_cmp(&w[p]).then(p.cmp(&q)));
    let mut occ = by_weight[..nocc].to_vec();
    occ.sort_unstable();
    if occ.iter().enumerate().all(|(k, &p)| k == p) {
        return (eps, c);
    }
    let mut vir = by_weight[nocc..].to_vec();
    vir.sort_unstable();
    let order: Vec<usize> = occ.into_iter().chain(vir).collect();
    let mut c_out = Array2::<f64>::zeros(c.raw_dim());
    for (k, &p) in order.iter().enumerate() {
        c_out.column_mut(k).assign(&c.column(p));
    }
    (order.iter().map(|&p| eps[p]).collect(), c_out)
}

/// One spin's returned eigenpairs at a converged exit: F[D] diagonalised,
/// reordered after a degenerate swap (`occupied_by_density`), then replaced
/// by D's semicanonical orbitals when D is not the aufbau state of F[D]
/// (`exit_mos_building_density`).
///
/// A symmetry-blocked run (`FockDiag` with a `BlockedDiag`) is never
/// replaced: the blocked diagonaliser records each column's irrep on the
/// spec as it runs (`symmetric_open::solve_uhf_symmetric` reads them back as
/// `alpha_irreps`/`beta_irreps`), so new columns would carry stale labels, and
/// its per-irrep `U_h X_h` bases are not the global X the construction
/// projects in. The blocked solver fixes occupations per irrep, which keeps
/// the two π of a linear radical in different irreps in the first place. MOM
/// is refused with it, so no held state takes this exit.
fn exit_eigenpairs(
    diag: &crate::symmetric::FockDiag<'_>,
    spin: ExitSpin<'_>,
    nocc: usize,
    swapped: bool,
) -> Result<(Vec<f64>, Array2<f64>), FerricError> {
    let eig = occupied_by_density(
        diag.run(spin.f)?,
        spin.s,
        spin.d,
        nocc,
        reorder_exit_mos(swapped, spin.d_occ),
    );
    if diag.is_blocked() {
        return Ok(eig);
    }
    exit_mos_building_density(eig, spin)
}

/// Largest `max|C_occ C_occᵀ − D|` an exit's eigenpairs may show before the
/// exit even checks whether D is the aufbau state of F[D].
///
/// A cheap prefilter, not the decision: `rhf::scf_converged` accepts
/// `dp_max < 10·density_conv`, and D is built from the PREVIOUS iteration's
/// MOs while C diagonalises F[D], so an ordinary exit misses D by up to about
/// that (MEASURED 3.5e-8 for NH2 UKS-PBE at density_conv 1e-6, 6e-6..9e-6 for
/// the aufbau α of SH/HCl+ UKS-LDA, and above 1e-3 for SH UHF at density_conv
/// 1e-4). Below the prefilter nothing is computed, so tight runs stay
/// bit-identical at no cost; above it, the decision is the aufbau test in
/// `exit_mos_building_density`, which does not depend on `density_conv`.
const EXIT_MO_DENSITY_GATE: f64 = 1e-3;

/// One spin's exit inputs to `exit_mos_building_density`: its Fock F[D],
/// the AO overlap, the canonical orthogonaliser X (n × m), the exit density,
/// and its occupied-block cache (`Some` exactly when `D = C_occ C_occᵀ`, see
/// `spin_density_and_occ`).
pub(crate) struct ExitSpin<'a> {
    pub(crate) f: &'a Array2<f64>,
    pub(crate) s: &'a Array2<f64>,
    pub(crate) x: &'a Array2<f64>,
    pub(crate) d: &'a Array2<f64>,
    pub(crate) d_occ: Option<&'a Array2<f64>>,
}

/// Make one spin's returned MOs build its returned integer density when D is
/// not the aufbau state of F[D]. UHF/UKS calls it per spin, RHF/RKS on the
/// spatial orbitals.
///
/// `eig` are the exit eigenpairs (aufbau, or swap-reordered by
/// `occupied_by_density`). A MOM state fills orbitals that are not the lowest
/// of its own Fock matrix (a core hole). A plain ΔP/ΔE exit can also settle on
/// a state whose D is the integer density of the previous iteration's MOs but whose occupied
/// space is not the aufbau space of F[D] (UKS-LDA SH/HCl+: no integer β state
/// is aufbau, DIIS stagnates under the gradient-veto floor). The aufbau
/// eigenvectors then occupy a DIFFERENT orbital (the other π) and hand
/// gradients and post-SCF code MOs of another state.
///
/// Decision: when `eig` miss D by more than `EXIT_MO_DENSITY_GATE`, build D's
/// semicanonical orbitals (`semicanonical_orbitals`) and return them only if
/// their eigenvalues CROSS (an occupied one above a virtual one), i.e. D is
/// not the aufbau state of F[D]. A loosely converged aufbau state (a moderate
/// rotation of the aufbau space, eigenvalues still ordered) keeps F's
/// eigenpairs: its miss is the convergence scale, and the analytic Hessian
/// refuses it through its MO-density consistency check. A replaced result
/// rebuilds D to rounding with D's energy unchanged, and the crossing is what
/// `hessian::uhf_state_refusal` refuses it on (its stationarity check is a
/// second, independent backstop).
///
/// Unchanged: a fractional (ensemble) density, which has no integer occupied
/// space (`d_occ` is `None`).
pub(crate) fn exit_mos_building_density(
    eig: (Vec<f64>, Array2<f64>),
    spin: ExitSpin<'_>,
) -> Result<(Vec<f64>, Array2<f64>), FerricError> {
    let Some(c_occ) = spin.d_occ else {
        return Ok(eig);
    };
    let nocc = c_occ.ncols();
    if nocc == 0 || nocc >= spin.x.ncols() {
        return Ok(eig);
    }
    let miss = crate::occupations::occupied_density_deviation(&eig.1, spin.d, nocc);
    if miss <= EXIT_MO_DENSITY_GATE {
        return Ok(eig);
    }
    let (eps, c) = semicanonical_orbitals(spin.f, spin.s, spin.x, c_occ)?;
    let (homo, lumo) = crate::occupations::frontier(&eps[..nocc], &eps[nocc..]);
    Ok(if homo > lumo { (eps, c) } else { eig })
}

/// The semicanonical orbitals of the space spanned by `c_occ` (n × nocc,
/// `0 < nocc < m`, S-orthonormal: the occupied block of an earlier
/// `diagonalize` in the same X basis): F diagonalised separately inside that
/// space and inside its complement within span(X), with no shift and no
/// mixing between the two.
///
/// Occupied: `C_occ U_o` with `U_o` the eigenvectors of `C_occᵀ F C_occ`, so
/// the occupied block rebuilds `C_occ C_occᵀ` up to rounding. Virtual: with
/// `W = Xᵀ S C_occ` (orthonormal columns in the m-dimensional X basis), the
/// complement is the eigenvalue-1 eigenspace of the projector `I − W Wᵀ`
/// (its other eigenvalue is 0, a gap of 1); F is diagonalised in it. Returned
/// occupied block first, each block ascending, padded to n × n like
/// `driver::diagonalize_rect` (zero columns, sentinel eigenvalue 1e6).
fn semicanonical_orbitals(
    f: &Array2<f64>,
    s: &Array2<f64>,
    x: &Array2<f64>,
    c_occ: &Array2<f64>,
) -> Result<(Vec<f64>, Array2<f64>), FerricError> {
    use ndarray_linalg::{Eigh, UPLO};
    let lapack = |e: ndarray_linalg::error::LinalgError| {
        FerricError::Lapack(format!("exit semicanonical orbitals: {e}"))
    };
    let (n, m, nocc) = (x.nrows(), x.ncols(), c_occ.ncols());
    let (e_o, u_o) = c_occ
        .t()
        .dot(f)
        .dot(c_occ)
        .eigh(UPLO::Upper)
        .map_err(lapack)?;
    let w = x.t().dot(s).dot(c_occ);
    let (p_vals, p_vecs) = (Array2::<f64>::eye(m) - w.dot(&w.t()))
        .eigh(UPLO::Upper)
        .map_err(lapack)?;
    // C_occ lies in span(X) and is S-orthonormal, so the projector's spectrum
    // is exactly nocc zeros and m − nocc ones, up to rounding.
    debug_assert!(
        p_vals.iter().take(nocc).all(|v| v.abs() < 1e-8)
            && p_vals.iter().skip(nocc).all(|v| (v - 1.0).abs() < 1e-8),
        "C_occ is not an S-orthonormal set in span(X): projector spectrum {p_vals:?}"
    );
    let xq = x.dot(&p_vecs.slice(ndarray::s![.., nocc..]));
    let (e_v, u_v) = xq.t().dot(f).dot(&xq).eigh(UPLO::Upper).map_err(lapack)?;
    let mut c = Array2::<f64>::zeros((n, n));
    c.slice_mut(ndarray::s![.., ..nocc])
        .assign(&c_occ.dot(&u_o));
    c.slice_mut(ndarray::s![.., nocc..m]).assign(&xq.dot(&u_v));
    let mut eps: Vec<f64> = e_o.iter().chain(e_v.iter()).copied().collect();
    eps.resize(n, ferric_core::orbitals::PADDED_ORBITAL_ENERGY);
    Ok((eps, c))
}

fn density(c: &Array2<f64>, nocc: usize) -> Array2<f64> {
    let n = c.nrows();
    if nocc == 0 {
        return Array2::zeros((n, n));
    }
    let c_occ = c.slice(ndarray::s![.., ..nocc]);
    c_occ.dot(&c_occ.t())
}

/// The initial-MOM reference for one spin: the occupied block of the start
/// orbitals when `from_start` (`MomReference::Initial`), otherwise none.
fn start_reference(c: &Array2<f64>, nocc: usize, from_start: bool) -> Option<Array2<f64>> {
    from_start.then(|| c.slice(ndarray::s![.., ..nocc]).to_owned())
}

/// One spin's MOM step: reorder the new eigenpairs so the first `nocc` columns
/// overlap most with `mom_ref` (the previous occupied block). A no-op without a
/// reference or with nothing occupied.
///
/// The eigenvalues are permuted WITH the columns. `density_fractional` reads
/// `eps[p]` as the energy of column `p`; before 2026-10-24 only C was
/// reordered, so after a MOM swap the frontier was grouped by the energies of
/// other orbitals and the ensemble could spread an electron into a virtual.
fn mom_pin(
    c: Array2<f64>,
    eps: Vec<f64>,
    s: &Array2<f64>,
    mom_ref: Option<&Array2<f64>>,
    nocc: usize,
) -> (Array2<f64>, Vec<f64>) {
    match mom_ref {
        Some(r) if nocc > 0 => {
            let empty_open = Array2::<f64>::zeros((c.nrows(), 0));
            crate::mom::mom_reorder(&c, &eps, s, r, &empty_open, nocc, 0)
        }
        _ => (c, eps),
    }
}

/// The degenerate frontier group that [`density_fractional`] spreads: the
/// columns in `members` (ascending) each carry occupation `frac`, the other
/// occupied columns (`p < nocc`) carry 1 and the other virtuals 0.
struct FrontierGroup {
    members: Vec<usize>,
    frac: f64,
}

/// Find the fractional frontier group, or `None` when the occupation stays
/// integer. `eps[p]` must be the energy of column `p`.
///
/// Membership is by ENERGY, not by index: the HOMO is the highest occupied
/// energy, the LUMO the lowest virtual one, and the group is every occupied
/// column within `EPS_TOL` of the HOMO plus every virtual within `EPS_TOL` of
/// the LUMO. For ε-sorted columns this is exactly the contiguous walk down
/// from `nocc − 1` and up from `nocc` that this function used before
/// 2026-10-24. It also holds after a MOM step, whose occupied block is ordered
/// by overlap score (measured on Br/aug-cc-pVDZ: the 4s at −0.73 Ha lands in
/// column `nocc − 3` or `nocc − 2` of the α block), where the index walk
/// would anchor on whichever occupied orbital landed last.
fn fractional_frontier_group(eps: &[f64], nocc: usize, n: usize) -> Option<FrontierGroup> {
    if nocc == 0 || nocc >= n {
        return None;
    }
    // Tolerance must be loose enough to capture a frontier shell that the
    // *oscillating* SCF has artificially split. For a free ³P atom the three p
    // orbitals can be ~0.01–0.02 Ha apart mid-oscillation, so a tight 1e-3 tol
    // catches only 2 of 3 and the fix fails. 0.05 Ha reliably groups them; this
    // path is opt-in (free atoms only), so a loose tol cannot affect molecules.
    const EPS_TOL: f64 = 0.05;
    let e_homo = eps[..nocc]
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let e_lumo = eps[nocc..n].iter().copied().fold(f64::INFINITY, f64::min);
    // Only act if HOMO and LUMO are within tol (genuine straddling degeneracy).
    if (e_lumo - e_homo).abs() >= EPS_TOL {
        return None;
    }
    // The degenerate frontier shell straddles the occupation boundary: grow
    // it around the HOMO on the occupied side and around the LUMO (which may
    // differ from the HOMO by the artificial split) on the virtual side.
    let members: Vec<usize> = (0..n)
        .filter(|&p| {
            let anchor = if p < nocc { e_homo } else { e_lumo };
            (eps[p] - anchor).abs() < EPS_TOL
        })
        .collect();
    // Electrons to distribute over the group = (occupied orbitals in group).
    let n_in_group_occupied = members.iter().filter(|&&p| p < nocc).count();
    let frac = n_in_group_occupied as f64 / members.len() as f64;
    Some(FrontierGroup { members, frac })
}

/// The per-column occupation vector `f` (length `n`) that [`density_fractional`]
/// uses, so `D = Σ_p f_p c_p c_pᵀ`; `None` when the occupation stays integer.
/// The gradient's energy-weighted density `W = Σ_p f_p ε_p c_p c_pᵀ` is built
/// from this same vector (`gradient::build_energy_weighted_density_uhf`).
pub(crate) fn fractional_occupations(eps: &[f64], nocc: usize, n: usize) -> Option<Vec<f64>> {
    let g = fractional_frontier_group(eps, nocc, n)?;
    let mut f: Vec<f64> = (0..n).map(|p| if p < nocc { 1.0 } else { 0.0 }).collect();
    for &p in &g.members {
        f[p] = g.frac;
    }
    Some(f)
}

/// Density with fixed fractional (ensemble) occupation of a degenerate frontier
/// shell, for one spin channel: `D = Σ_p f_p c_p c_pᵀ`.
///
/// Builds integer occupation `f = 1` for orbitals fully below the frontier, then
/// detects the group of orbitals near-degenerate with the HOMO (energies within
/// `EPS_TOL` of the highest occupied energy, see [`fractional_frontier_group`])
/// that straddle the occupation boundary, and spreads
/// the remaining electrons of that shell *equally* across the whole group. For a
/// ³P atom this puts 2/3 of an electron in each of the three degenerate p
/// orbitals, restoring spherical symmetry so the GGA potential stops oscillating.
///
/// Returns `None` when the occupation stays integer (HOMO non-degenerate — the
/// common case — or nothing to spread); the caller then uses plain `density()`,
/// so it is a no-op for ordinary molecules.
fn density_fractional(c: &Array2<f64>, eps: &[f64], nocc: usize) -> Option<Array2<f64>> {
    let n = c.ncols();
    debug_assert_eq!(c.nrows(), n, "density_fractional: C must be square");
    let FrontierGroup { members, frac } = fractional_frontier_group(eps, nocc, n)?;
    let core: Vec<usize> = (0..nocc).filter(|p| !members.contains(p)).collect();
    let mut d = Array2::<f64>::zeros((n, n));
    // Fully-occupied orbitals outside the degenerate group: f = 1. For
    // ε-sorted columns they are the leading block, contracted as a slice
    // exactly as before; after a MOM reorder they are gathered.
    if core.iter().enumerate().all(|(k, &p)| k == p) {
        if !core.is_empty() {
            let c_core = c.slice(ndarray::s![.., ..core.len()]);
            d = c_core.dot(&c_core.t());
        }
    } else {
        let c_core = c.select(ndarray::Axis(1), &core);
        d = c_core.dot(&c_core.t());
    }
    // Degenerate group: f = frac each.
    for &p in &members {
        let cp = c.slice(ndarray::s![.., p]);
        let outer = {
            let col = cp.to_owned();
            let mut m = Array2::<f64>::zeros((n, n));
            for i in 0..n {
                for j in 0..n {
                    m[(i, j)] = frac * col[i] * col[j];
                }
            }
            m
        };
        d += &outer;
    }
    Some(d)
}

/// The virtual-block level shift (Eh) a stalled UHF/UKS run turns on, ramped
/// down with `err_max` like an explicit `level_shift`
/// ([`crate::driver::open_shell_level_shift_ramp`]), so the converged state is
/// the unshifted one. 0.5 Eh is NWChem's default open-shell shift.
pub(crate) const STALL_LEVEL_SHIFT: f64 = 0.5;

/// The stall window over `err_max` ([`crate::rhf::stall_detected`]): the
/// running minimum of the last five iterations has not dropped below 0.9x
/// that of the five before.
const STALL_RESCUE_WINDOW: usize = 5;

/// Whether a default UHF/UKS run may turn on a level shift when DIIS stalls.
///
/// Only when the input chose no convergence aid of its own: no `level_shift`
/// (an explicit 0 included, which is how to switch the rescue off), no
/// `newton_trigger` or `trah_trigger`, no fractional occupation
/// or smearing, no MOM, and none of `blocked` (a cDFT Fock modifier, injected
/// periodic operators, a symmetry-blocked solve).
fn stall_rescue_eligible(
    config: &UhfConfig,
    fractional_blocks_second_order: bool,
    blocked: bool,
) -> bool {
    // `meta_gga_auto_level_shift` is cleared whenever `level_shift` was given,
    // so an explicit `level_shift = 0` keeps the solve unshifted.
    config.level_shift <= 0.0
        && config.meta_gga_auto_level_shift
        && config.newton_trigger <= 0.0
        && config.trah_trigger.is_none()
        && !config.fractional_occ
        && !fractional_blocks_second_order
        && !config.smearing_sigma.is_some_and(|s| s > 0.0)
        && config.mom_after_iter == 0
        && config.mom_reference != crate::mom::MomReference::Initial
        && !blocked
}

/// Turns on a level shift once a default UHF/UKS DIIS run stops reducing its
/// error.
///
/// Open-shell cations of weakly bound clusters, like (H2O)n+, have a hole that
/// can sit on any of several nearly degenerate fragment orbitals. Coupled
/// α/β DIIS moves it between them, so the error plateaus: on a chain of 32
/// waters (PBE0/def2-SVP) it stayed between 5e-2 and 0.2 while the energy
/// climbed to 0.2 Eh above its best, and the run never converged. With the
/// shift on from iteration 11 it converges in 128 iterations, 59 mEh below
/// the lowest energy DIIS reached. A larger DIIS subspace, ADIIS/EDIIS and a
/// smaller guess basis did not help; MOM converged to higher states;
/// second-order steps (Newton, TRAH) cut iterations but each cost 20 to 40
/// DIIS steps of wall time.
///
/// A run whose DIIS error keeps falling never trips the window, so its
/// iterations and its energy stay exactly as before. A run that stalls and
/// recovers by itself can take a few more iterations: (H2O)16+ trips at
/// iteration 19 and takes 69 iterations instead of 65, to the same energy.
#[derive(Debug)]
struct StallRescue {
    eligible: bool,
    history: Vec<f64>,
    armed: bool,
}

impl StallRescue {
    fn new(eligible: bool) -> Self {
        Self {
            eligible,
            history: Vec::new(),
            armed: false,
        }
    }

    /// Record this iteration's `err_max`; `true` on the iteration that arms.
    fn observe(&mut self, err_max: f64) -> bool {
        if !self.eligible || self.armed {
            return false;
        }
        self.history.push(err_max);
        self.armed = crate::rhf::stall_detected(&self.history, STALL_RESCUE_WINDOW, err_max);
        self.armed
    }
}

/// Whether `fractional_occ` keeps the second-order (Newton / TRAH) steps off.
///
/// Both steps rotate the orbitals and rebuild the integer density
/// `C_occ·C_occᵀ`, then skip the DIIS branch, which is the only place
/// `density_fractional` runs. Under `fractional_occ` they therefore dropped
/// the ensemble occupation: before 2026-10-24, Br/def2-SVP/O3LYP with
/// `newton_trigger = 0.1` converged to the integer state, 16 mHa from the
/// fractional DIIS answer. So they stay off, and the SCF uses DIIS, the same
/// way the analytic Hessian and the KS z-vector refuse fractional occupation.
/// An explicit request is reported once per solve instead of skipped silently.
fn second_order_blocked_by_fractional_occ(config: &UhfConfig) -> bool {
    if !config.fractional_occ {
        return false;
    }
    let requested: Vec<&str> = [
        (config.newton_trigger > 0.0, "newton_trigger"),
        (config.trah_trigger.is_some(), "trah_trigger"),
    ]
    .into_iter()
    .filter_map(|(on, name)| on.then_some(name))
    .collect();
    if !requested.is_empty() {
        eprintln!(
            "[warning] solve_uhf: {} ignored: fractional occupation. Newton/TRAH steps rebuild \
             an integer-occupied density, so this SCF uses DIIS only",
            requested.join(" and ")
        );
    }
    true
}

/// One spin's density after an SCF step, paired with the occupied MO block
/// that drives the DF-K half-transform (`KBuilder::build_from_occ`, which
/// returns K for `C_occ·C_occᵀ`).
///
/// The cache is `Some(C_occ)` exactly when `D = C_occ·C_occᵀ`. A genuinely
/// fractional ensemble density (`D = Σ_p f_p c_p c_pᵀ`, 0 < f < 1 on the
/// frontier group) is not that product, so it returns `None` and K is built
/// from `D` itself — the same convention the RHF Fermi-smearing path uses
/// (`d_occ = None` in `rhf.rs`). Before 2026-10-24 the cache was always the
/// integer C_occ, so under `fractional_occ` + DF-K, K came from the integer
/// occupation while J, E and V_xc came from the fractional D. When
/// `fractional_occ` finds nothing to spread, `D` and the cache are the
/// integer ones, bit-identical to `fractional_occ = false`.
fn spin_density_and_occ(
    c: &Array2<f64>,
    eps: &[f64],
    nocc: usize,
    fractional_occ: bool,
) -> (Array2<f64>, Option<Array2<f64>>) {
    if fractional_occ {
        if let Some(d) = density_fractional(c, eps, nocc) {
            return (d, None);
        }
    }
    let occ = (nocc > 0).then(|| c.slice(ndarray::s![.., ..nocc]).to_owned());
    (density(c, nocc), occ)
}

/// Diagonalize F in the canonical-orthogonal basis X (n × m), padding the
/// result back to (n × n) with sentinel-energy zero columns for any dropped
/// near-singular modes. Mirrors `crate::rhf::diagonalize`. See that function for
/// the shape/padding rationale.
fn diagonalize(f: &Array2<f64>, x: &Array2<f64>) -> Result<(Vec<f64>, Array2<f64>), FerricError> {
    crate::driver::diagonalize_rect(f, x)
}

/// Build the open-shell initial MOs from the CONFIGURED density guess.
///
/// Returns `Ok(None)` — meaning "use hcore" — when the caller asked for the
/// bare hcore guess (`use_sad_guess = false` with no explicit density), and
/// also whenever the configured guess cannot be built. A guess that fails is
/// never fatal: hcore is what this path did unconditionally until 2026-09-16,
/// so falling back to it can only reproduce the old behavior, never break a
/// system that used to work.
///
/// # How a density becomes MOs
///
/// The SCF is MO-driven, so a guess DENSITY has to be turned into occupied
/// orbitals. That is done the only way it can be: build the Fock AT the guess
/// density and diagonalize it. The guess density is spin-summed (both `SAD`
/// and the MINAO projection return `D_total`), so it is split evenly between
/// the spins — `D_α = D_β = D/2` — and the resulting `F_α = F_β` are
/// diagonalized to give the same starting MOs for both spins. The α/β symmetry
/// is then broken exactly as before by the occupation itself (`nocc_α >
/// nocc_β`) or, for a forced-UHF closed shell, by the HOMO/LUMO mixing a few
/// lines below the call site — that code is untouched.
///
/// # Why the guess Fock is built with plain Coulomb J/K even under RSH/DFT
///
/// This is a GUESS. `guess_jk` returns `J[D]` and `K[D]` of the operator the
/// whole SCF was set up with (`bounds.op`) and no XC. Under a
/// range-separated or DFT reference the guess Fock is therefore not the
/// converged Fock — which is fine and is what every SAD-style guess in every
/// code does — but it means this function must never be mistaken for a
/// converged-Fock builder.
///
/// # One J/K build
///
/// `guess_jk` is called once, at `D`. K is linear in D, so the per-spin
/// `K[D/2]` is `K[D]/2` (exact in floating point; see
/// [`crate::guess::four_centre_guess_jk`] for the one screening caveat).
/// Until 2026-12-05 this built J/K a second time at `D/2` only for that K.
fn uhf_guess_mos(
    mol: &Molecule,
    prep: &PreparedBasis,
    config: &UhfConfig,
    h: &Array2<f64>,
    diags: (
        &crate::symmetric::FockDiag<'_>,
        &crate::symmetric::FockDiag<'_>,
    ),
    guess_jk: impl FnOnce(&Array2<f64>) -> Result<(Array2<f64>, Array2<f64>), FerricError>,
) -> Result<Option<(Array2<f64>, Array2<f64>)>, FerricError> {
    let Some(d_total) = crate::guess::open_shell_guess_density("UHF", mol, prep, config)? else {
        return Ok(None);
    };
    // Split the spin-summed guess density evenly (D_α = D_β = D/2) and build
    // F_α = F_β at it.
    let (j, k) = match guess_jk(&d_total) {
        Ok(jk) => jk,
        Err(e) => {
            if crate::rhf::scf_trace() {
                eprintln!("UHF guess: J/K build at the guess density failed ({e:?}); using hcore");
            }
            return Ok(None);
        }
    };

    // The UHF Fock convention, matching this file's own assembly below:
    //   F_σ = h + J[D_α + D_β] − K[D_σ].
    let f_guess = h + &j - &(&k * 0.5);
    match (diags.0.run(&f_guess), diags.1.run(&f_guess)) {
        (Ok((ea, ca)), Ok((eb, cb))) => {
            let (nocc_a, nocc_b) = nocc_ab(mol)?;
            Ok(Some((
                guess_frontier_basis(&ea, ca, nocc_a, diags.0.is_blocked()),
                guess_frontier_basis(&eb, cb, nocc_b, diags.1.is_blocked()),
            )))
        }
        (Err(e), _) | (_, Err(e)) => {
            if crate::rhf::scf_trace() {
                eprintln!("UHF guess: diagonalizing the guess Fock failed ({e:?}); using hcore");
            }
            Ok(None)
        }
    }
}

/// One spin's guess MOs with a straddling degenerate frontier cluster put in
/// the canonical basis ([`canonical_frontier_basis`]) and then turned by
/// [`GUESS_HOLE_ANGLE`] inside the cluster. Unchanged when the spin is
/// symmetry blocked or has no straddling cluster.
fn guess_frontier_basis(eps: &[f64], c: Array2<f64>, nocc: usize, blocked: bool) -> Array2<f64> {
    if blocked || straddling_frontier_cluster(eps, nocc).is_none() {
        return c;
    }
    let mut c = canonical_frontier_basis(eps, c, nocc);
    rotate_frontier_pair(&mut c, nocc, GUESS_HOLE_ANGLE);
    c
}

/// Fixed rotation (rad) of the guess hole away from the canonical pivot
/// inside a straddling degenerate frontier cluster ([`guess_frontier_basis`]).
///
/// The hole orientations of a degenerate open shell are physically
/// equivalent; on a DFT grid they are not, and the energy as a function of
/// the orientation ripples with the angular grid. Lebedev grids have
/// octahedral symmetry: about a molecular axis that lies on a grid axis the
/// mirror planes are at multiples of π/4 from the coordinate axes, and the
/// canonical pivot (an AO, e.g. O p_x) lies on one of them. A hole started
/// ON a mirror plane is held there by symmetry, on whatever stationary point
/// of the ripple sits on that plane, minimum or saddle. π/8 is the angle
/// farthest from both neighbouring planes (0 and π/4), so no grid symmetry
/// holds the start. One fixed angle, one start: which ripple state a run ends
/// in is a property of the grid, not of the method, and is not searched for;
/// tests that compare against another code use a grid on which the ripple is
/// below their bar.
///
/// MEASURED (OH ²Π, bond tilted 0..90° off z; scripts/queue/out/
/// oh-grid-2026-11-09/ in the commit that set this): UKS/PBE/cc-pVDZ, flat
/// 75x110, bond on z: rotations 0 and π/2 end on the axis minimum, π/4 on a
/// saddle, π/8 on the lowest stable state in 25 iterations. Off the grid
/// axis there is no plane to avoid: over 8 tilts (flat 75x110 and the
/// production grid alike) π/8 ends on a ripple saddle (λ_min ≈ −1e-4,
/// ≤ 2.5e-6 Ha above the lowest state found) at 4 tilts, exactly where the
/// unrotated start does, and no fixed angle tried avoided them all (flat
/// 75x110: 3π/16 at 1 tilt, π/16 at 4, 3π/8 at 3, π/4 at 6). UKS/LDA/STO-3G on
/// the production grid (`uhf_oh_orientation.rs`'s sweep): no saddle at any
/// tilt for any of these angles.
const GUESS_HOLE_ANGLE: f64 = std::f64::consts::FRAC_PI_8;

/// Eigenvalues closer than this (Ha) to the frontier form one degenerate
/// cluster for [`canonical_frontier_basis`]. A symmetric guess density
/// (MINAO, atom-centred) leaves a linear radical's π pair degenerate to
/// rounding (1e-14), far inside it.
const GUESS_DEGENERATE_TOL: f64 = 1e-8;

/// Replace the eigensolver's arbitrary basis of a degenerate cluster that
/// STRADDLES the occupation boundary (`lo < nocc < hi`) by a canonical one.
///
/// Inside an exactly degenerate eigenspace LAPACK returns some orthonormal
/// basis decided by rounding, so which member the guess occupies — e.g. the
/// orientation of OH's β π hole — differed between machines and moved the
/// converged energy by the grid anisotropy of the hole orientation (CI vs
/// local: 2.4e-8 Ha on OH UKS-LDA/STO-3G with the bond on z). The canonical
/// basis is a pivoted Gram-Schmidt on AO rows: the first vector is the
/// cluster combination with the most weight on the AO carrying the largest
/// cluster norm (lowest AO index on a tie within 1e-10), positive there; the
/// next is the same within the orthogonal remainder, and so on. Rotating
/// within the cluster keeps C S-orthonormal and every eigenvalue unchanged.
///
/// A cluster wholly occupied or wholly virtual leaves every density
/// unchanged, so it is left alone: the result is bit-identical unless the
/// guess genuinely has to pick inside a degenerate frontier.
fn canonical_frontier_basis(eps: &[f64], mut c: Array2<f64>, nocc: usize) -> Array2<f64> {
    let Some((lo, hi)) = straddling_frontier_cluster(eps, nocc) else {
        return c;
    };
    let k = hi - lo;
    let block = c.slice(ndarray::s![.., lo..hi]).to_owned();
    // Remaining cluster subspace, as an orthonormal basis of R^k (columns).
    let mut rest = Array2::<f64>::eye(k);
    let mut out = Array2::<f64>::zeros((c.nrows(), k));
    for col in 0..k {
        let proj = block.dot(&rest); // n × (k − col)
        let norms: Vec<f64> = proj.rows().into_iter().map(|r| r.dot(&r)).collect();
        let max = norms.iter().cloned().fold(0.0f64, f64::max);
        let p = norms
            .iter()
            .position(|&v| v >= max - 1e-10)
            .expect("a non-empty cluster has a largest AO row");
        // u ∝ restᵀ-coordinates of the pivot row, then back to R^k.
        let w = proj.row(p).to_owned();
        let u = rest.dot(&w) / w.dot(&w).sqrt();
        out.column_mut(col).assign(&block.dot(&u));
        // Deflate: orthonormal basis of rest's span ⟂ u.
        let mut next = Vec::new();
        for j in 0..rest.ncols() {
            let mut v = rest.column(j).to_owned();
            v -= &(v.dot(&u) * &u);
            for q in &next {
                let q: &ndarray::Array1<f64> = q;
                v -= &(v.dot(q) * q);
            }
            let nv = v.dot(&v).sqrt();
            if nv > 1e-8 && next.len() < rest.ncols() - 1 {
                next.push(v / nv);
            }
        }
        let mut r2 = Array2::<f64>::zeros((k, next.len()));
        for (j, v) in next.iter().enumerate() {
            r2.column_mut(j).assign(v);
        }
        rest = r2;
    }
    c.slice_mut(ndarray::s![.., lo..hi]).assign(&out);
    c
}

/// The degenerate cluster `[lo, hi)` (eigenvalues within
/// [`GUESS_DEGENERATE_TOL`] of the highest occupied) when it straddles the
/// occupation boundary (`lo < nocc < hi`), else `None`.
fn straddling_frontier_cluster(eps: &[f64], nocc: usize) -> Option<(usize, usize)> {
    let m = eps.len();
    if nocc == 0 || nocc >= m {
        return None;
    }
    let mut lo = nocc - 1;
    while lo > 0 && (eps[nocc - 1] - eps[lo - 1]).abs() < GUESS_DEGENERATE_TOL {
        lo -= 1;
    }
    let mut hi = nocc;
    while hi < m && (eps[hi] - eps[nocc - 1]).abs() < GUESS_DEGENERATE_TOL {
        hi += 1;
    }
    (hi > nocc).then_some((lo, hi))
}

/// Rotate the last occupied and first virtual column of `c` by `theta`
/// (both inside the straddling degenerate cluster, so C stays orthonormal
/// and the guess Fock's eigenvalues are unchanged).
fn rotate_frontier_pair(c: &mut Array2<f64>, nocc: usize, theta: f64) {
    let (ci, ca) = (c.column(nocc - 1).to_owned(), c.column(nocc).to_owned());
    let (cs, sn) = (theta.cos(), theta.sin());
    c.column_mut(nocc - 1).assign(&(cs * &ci + sn * &ca));
    c.column_mut(nocc).assign(&(-sn * &ci + cs * &ca));
}

/// Injected-path counterpart of [`uhf_guess_mos`] for an explicit
/// spin-summed guess density: `D_α = D_β = D/2`, guess Fock
/// `h + J[D] − K[D/2]` from the INJECTED builders (so any Madelung term is
/// included consistently), diagonalized for the same starting MOs on both
/// spins. Unlike the molecular helper, a failing build is an error, not a
/// silent fallback: on the injected path the builders ARE the integrals.
fn injected_guess_mos(
    j: &mut dyn JBuilder,
    k: &mut dyn KBuilder,
    d_total: &Array2<f64>,
    h: &Array2<f64>,
    x: &Array2<f64>,
) -> Result<(Array2<f64>, Array2<f64>), FerricError> {
    let n = h.nrows();
    if d_total.dim() != (n, n) {
        return Err(FerricError::General(format!(
            "solve_uhf_injected: init_guess_density shape {:?} != ({n},{n})",
            d_total.dim()
        )));
    }
    let d_spin = d_total * 0.5;
    let mut jm = Array2::<f64>::zeros((n, n));
    j.build(d_total, &mut jm)?;
    let mut k_spin = Array2::<f64>::zeros((n, n));
    k.update_density(&d_spin);
    k.build(&d_spin, &mut k_spin)?;
    let f_guess = &(h + &jm) - &k_spin;
    let (_, c) = diagonalize(&f_guess, x)?;
    Ok((c.clone(), c))
}

/// ⟨S²⟩ for a UHF determinant:
/// ⟨S²⟩ = S(S+1) + N_β − Σ_{i∈α-occ, j∈β-occ} |⟨α_i|β_j⟩|²
fn expectation_s_squared(
    c_a: &Array2<f64>,
    c_b: &Array2<f64>,
    s: &Array2<f64>,
    nocc_a: usize,
    nocc_b: usize,
) -> f64 {
    let s_true = 0.5 * (nocc_a as f64 - nocc_b as f64);
    let s_ideal = s_true * (s_true + 1.0);
    if nocc_a == 0 || nocc_b == 0 {
        return s_ideal;
    }
    let c_a_occ = c_a.slice(ndarray::s![.., ..nocc_a]);
    let c_b_occ = c_b.slice(ndarray::s![.., ..nocc_b]);
    // overlap_ab[i,j] = (C_α^T S C_β)[i,j]
    let overlap_ab = c_a_occ.t().dot(s).dot(&c_b_occ);
    let sum_sq: f64 = overlap_ab.iter().map(|v| v * v).sum();
    s_ideal + (nocc_b as f64) - sum_sq
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferric_core::basis;
    use ferric_core::external_potential::{ExternalPotential, PointCharge};
    use ferric_core::parallel::ParallelContext;
    use ferric_integrals::oneelectron;

    /// Overlap of rank 2 on 3 functions (functions 0 and 1 identical): the
    /// canonical orthogonalizer keeps 2 directions, so a spin with 3
    /// occupied orbitals cannot start from a density, and one with 2 can.
    #[test]
    fn spin_density_start_refuses_more_occupied_than_the_kept_rank() {
        let s = ndarray::arr2(&[[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
        let d = Array2::<f64>::zeros((3, 3));
        assert_eq!(crate::rhf::canonical_orthogonalizer(&s).unwrap().ncols(), 2);
        let msg = spin_natural_orbitals(&s, &d, 3, "beta")
            .unwrap_err()
            .to_string();
        assert!(
            msg.contains("3 beta-occupied") && msg.contains("2 orthogonalized"),
            "{msg}"
        );
        assert!(spin_natural_orbitals(&s, &d, 2, "beta").is_ok());
    }

    fn signals(de: f64, dp: f64) -> crate::rhf::ConvergenceSignals {
        crate::rhf::ConvergenceSignals {
            de,
            dp_rms: dp,
            dp_max: dp,
        }
    }

    /// The UHF veto wiring, independent of SCF arithmetic: a ΔP/ΔE-settled
    /// state with a large orbital gradient is refused, the refusal recorded,
    /// and the DIIS history cleared (the next extrapolation sees one entry and
    /// returns its input unchanged). End to end the stagnation is
    /// arithmetic-sensitive (it is reached on some OpenBLAS kernels and not
    /// others), so the wiring is pinned here.
    #[test]
    fn exit_gate_vetoes_a_settled_nonstationary_state_and_clears_diis() {
        let n = 2;
        let x = Array2::<f64>::eye(n);
        let f = |v: f64| Array2::from_elem((n, n), v);
        let mut diis = Diis::new(6);
        diis.step_pair(&f(1.0), &f(1.0), &f(0.3), &f(0.1));
        diis.step_pair(&f(2.0), &f(2.0), &f(0.2), &f(0.05));
        let err = ndarray::array![[0.0, 0.136], [-0.136, 0.0]];
        let config = UhfConfig {
            density_conv: 1e-6,
            ..Default::default()
        };
        let mut gate = UhfExitGate::default();
        let mut report = None;
        let (exit, swapped) = gate.decide(
            &mut None,
            UhfIterGradients {
                iter: 12,
                last: false,
                sig: signals(2.4e-12, 3.4e-8),
                err_max: 0.136,
                err: [&err, &err],
                x: &x,
                xc_active: [true, false],
                de_signed: 0.0,
            },
            &config,
            &mut diis,
            false,
            &mut report,
        );
        assert!(
            exit.is_none() && !swapped,
            "a non-stationary state was accepted"
        );
        let rec = gate.record().expect("the veto must be recorded");
        assert_eq!((rec.count, rec.last_iteration), (1, 12));
        let (fa, _) = diis.step_pair(&f(5.0), &f(5.0), &f(0.4), &f(0.4));
        assert_eq!(fa, f(5.0), "DIIS history was not cleared by the veto");
    }

    /// A degenerate swap under `fractional_occ` whose density is integer (no
    /// degenerate frontier to spread) must still reorder the exit MOs, per
    /// spin: before, `decide` refused any reorder under `fractional_occ`, so
    /// the returned aufbau C occupied the other member of the swapped pair
    /// and did not build the returned integer D. A fractional spin keeps its
    /// aufbau eigenpairs (no integer occupied set exists).
    #[test]
    fn swap_under_fractional_occ_reorders_each_integer_spin() {
        let n = 3;
        let x = Array2::<f64>::eye(n);
        let err = Array2::<f64>::zeros((n, n));
        let config = UhfConfig {
            density_conv: 1e-6,
            fractional_occ: true,
            ..Default::default()
        };
        let mut gate = UhfExitGate::default();
        let mut diis = Diis::new(6);
        let mut report = None;
        let mut step = |iter: usize| {
            gate.decide(
                &mut None,
                UhfIterGradients {
                    iter,
                    last: false,
                    sig: signals(1e-9, 1.0),
                    err_max: 1e-9,
                    err: [&err, &err],
                    x: &x,
                    xc_active: [true, false],
                    de_signed: 0.0,
                },
                &config,
                &mut diis,
                false,
                &mut report,
            )
        };
        let _ = step(5);
        let (exit, swapped) = step(6);
        assert!(exit.is_some(), "the degenerate swap was not accepted");
        assert!(swapped, "a swap under fractional_occ was not flagged");

        // Aufbau C = I with eps ascending; D occupies orbital 1, the other
        // member of a swapped pair, as an integer density.
        let c = Array2::<f64>::eye(n);
        let eps = vec![-0.5, -0.4, 0.3];
        let mut d = Array2::<f64>::zeros((n, n));
        d[(1, 1)] = 1.0;
        let d_occ = Some(c.slice(ndarray::s![.., 1..2]).to_owned());
        let (_, c_int) = occupied_by_density(
            (eps.clone(), c.clone()),
            &x,
            &d,
            1,
            reorder_exit_mos(swapped, d_occ.as_ref()),
        );
        let occ = c_int.slice(ndarray::s![.., ..1]);
        assert_eq!(
            occ.dot(&occ.t()),
            d,
            "integer-density exit MOs do not build D"
        );
        // A fractional spin (no cache) keeps the aufbau eigenpairs.
        assert!(!reorder_exit_mos(swapped, None));
        let (eps_f, c_f) = occupied_by_density((eps.clone(), c.clone()), &x, &d, 1, false);
        assert_eq!((eps_f, c_f), (eps, c));
        // No swap (a plain exit): not reordered here.
        assert!(!reorder_exit_mos(false, d_occ.as_ref()));
    }

    /// `exit_mos_building_density`: the gate and the construction, on a
    /// synthetic F with a non-identity S (square X) and with a rectangular X
    /// (a dropped near-singular mode, padded like `diagonalize_rect`).
    ///
    /// - eigenpairs missing D by less than the prefilter come back
    ///   bit-identical, as do fractional (no cache) exits;
    /// - above it, a D that is not the aufbau state of F[D] is replaced: the
    ///   occupied block rebuilds D to rounding, C stays S-orthonormal (the
    ///   blocks never mix), F is diagonal inside each block, each block
    ///   ascends, and the result is non-aufbau;
    /// - a moderate rotation of the aufbau space (eigenvalues still ordered)
    ///   keeps the eigenpairs.
    #[test]
    fn exit_mos_building_density_gates_and_semicanonicalises() {
        let n = 5;
        let f = Array2::from_shape_fn((n, n), |(p, q)| {
            let (a, b) = (p.min(q) as f64, p.max(q) as f64);
            if p == q {
                -1.0 + 0.4 * a
            } else {
                0.05 * (a + 1.0) / (b + 2.0)
            }
        });
        let s_full = Array2::from_shape_fn((n, n), |(p, q)| {
            if p == q {
                1.0
            } else {
                0.2 / (1.0 + (p as f64 - q as f64).abs())
            }
        });
        let x_full = crate::rhf::canonical_orthogonalizer(&s_full).unwrap();
        assert_eq!(x_full.ncols(), n);
        let s_id = Array2::<f64>::eye(n);
        let x_rect = s_id.slice(ndarray::s![.., ..n - 1]).to_owned();
        let max_abs = |a: &Array2<f64>| a.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        for (s, x) in [(&s_full, &x_full), (&s_id, &x_rect)] {
            let m = x.ncols();
            let eig = diagonalize(&f, x).unwrap();
            // A non-aufbau integer D: orbitals 0 and 2 occupied, 1 empty.
            let c_occ = ndarray::concatenate(
                ndarray::Axis(1),
                &[
                    eig.1.slice(ndarray::s![.., 0..1]),
                    eig.1.slice(ndarray::s![.., 2..3]),
                ],
            )
            .unwrap();
            let d = c_occ.dot(&c_occ.t());
            let spin = |d_occ| ExitSpin {
                f: &f,
                s,
                x,
                d: &d,
                d_occ,
            };

            // A fractional exit is never touched.
            assert_eq!(
                exit_mos_building_density(eig.clone(), spin(None)).unwrap(),
                eig
            );

            let (eps, c) = exit_mos_building_density(eig.clone(), spin(Some(&c_occ))).unwrap();
            let occ = c.slice(ndarray::s![.., ..2]);
            assert!(
                max_abs(&(occ.dot(&occ.t()) - &d)) < 1e-14,
                "occupied MOs miss D"
            );
            let ck = c.slice(ndarray::s![.., ..m]);
            let orth = max_abs(&(ck.t().dot(s).dot(&ck) - Array2::<f64>::eye(m)));
            assert!(orth < 1e-13, "C^T S C - I = {orth:.2e}");
            let g = ck.t().dot(&f).dot(&ck);
            for p in 0..m {
                assert!(
                    (g[(p, p)] - eps[p]).abs() < 1e-13,
                    "eps[{p}] is not diag(C^T F C)"
                );
                for q in 0..m {
                    if p != q && (p < 2) == (q < 2) {
                        assert!(
                            g[(p, q)].abs() < 1e-13,
                            "F not diagonal in a block ({p},{q})"
                        );
                    }
                }
            }
            assert!(eps[0] <= eps[1] && eps[2..m].windows(2).all(|w| w[0] <= w[1]));
            assert!(
                eps[1] > eps[2],
                "the occupied orbital above a virtual one is lost"
            );
            // Padding matches `diagonalize_rect`.
            assert!(eps[m..].iter().all(|&e| e == 1e6));
            assert!(c.slice(ndarray::s![.., m..]).iter().all(|&v| v == 0.0));

            // The prefilter: a miss below 1e-3 returns `eig` bit-identically
            // without looking further, even for a non-aufbau `d_occ`.
            let aufbau = eig.1.slice(ndarray::s![.., ..2]).to_owned();
            let mut d_small = aufbau.dot(&aufbau.t());
            d_small[(0, 0)] += 5e-4;
            let small = ExitSpin {
                f: &f,
                s,
                x,
                d: &d_small,
                d_occ: Some(&c_occ),
            };
            assert_eq!(exit_mos_building_density(eig.clone(), small).unwrap(), eig);
            // The decision: occupied space = {φ0, cos θ φ1 + sin θ φ2}. Its
            // semicanonical eigenvalues cross iff θ > π/4. A moderate
            // rotation of the aufbau space (θ = 0.3, a loosely converged
            // aufbau state: miss ~0.3, above the prefilter) keeps `eig`; past
            // π/4 (θ = 1.2) D is not the aufbau state of F[D] and is replaced.
            for (theta, replaced) in [(0.3f64, false), (1.2, true)] {
                let mut rot = aufbau.clone();
                let mixed = &eig.1.column(1) * theta.cos() + &eig.1.column(2) * theta.sin();
                rot.column_mut(1).assign(&mixed);
                let d_rot = rot.dot(&rot.t());
                let spin_rot = ExitSpin {
                    f: &f,
                    s,
                    x,
                    d: &d_rot,
                    d_occ: Some(&rot),
                };
                let out = exit_mos_building_density(eig.clone(), spin_rot).unwrap();
                assert_eq!(out != eig, replaced, "decision wrong at theta {theta}");
                if replaced {
                    let occ = out.1.slice(ndarray::s![.., ..2]);
                    assert!(max_abs(&(occ.dot(&occ.t()) - &d_rot)) < 1e-14);
                }
            }
        }
    }

    /// The canonical basis of a straddling degenerate cluster does not depend
    /// on the basis the eigensolver returned inside it (any rotation of the
    /// pair gives the same columns), keeps C S-orthonormal (here S = I), and
    /// leaves a non-straddling cluster bit-identical. Mutation-checked: without
    /// the canonicalisation the rotated inputs differ by O(0.3).
    #[test]
    fn canonical_frontier_basis_is_rotation_invariant_and_local() {
        let n = 4;
        let base = Array2::<f64>::eye(n);
        let eps = vec![-1.0, -0.5, -0.5, 0.3];
        let rotate = |theta: f64| {
            let mut c = base.clone();
            let (u, v) = (base.column(1).to_owned(), base.column(2).to_owned());
            c.column_mut(1)
                .assign(&(theta.cos() * &u + theta.sin() * &v));
            c.column_mut(2)
                .assign(&(-theta.sin() * &u + theta.cos() * &v));
            c
        };
        let reference = canonical_frontier_basis(&eps, rotate(0.0), 2);
        for theta in [0.3, 1.1, 2.0, -0.7] {
            let got = canonical_frontier_basis(&eps, rotate(theta), 2);
            let diff = (&got - &reference)
                .iter()
                .fold(0.0f64, |m, v| m.max(v.abs()));
            assert!(
                diff < 1e-12,
                "θ = {theta}: canonical basis moved by {diff:.2e}"
            );
            let ortho = (got.t().dot(&got) - Array2::<f64>::eye(n))
                .iter()
                .fold(0.0f64, |m, v| m.max(v.abs()));
            assert!(
                ortho < 1e-12,
                "θ = {theta}: lost orthonormality {ortho:.2e}"
            );
        }
        // Wholly occupied (nocc = 3) or wholly virtual (nocc = 1): untouched.
        for nocc in [1usize, 3] {
            let c = rotate(0.7);
            assert_eq!(canonical_frontier_basis(&eps, c.clone(), nocc), c);
        }
    }

    /// Wiring: the UHF guess applies `canonical_frontier_basis` and then the
    /// fixed `GUESS_HOLE_ANGLE` turn to a spin whose degenerate frontier
    /// straddles the occupation (OH β, the π pair). Recognisable on the pivot
    /// AO (the AO row of largest cluster norm, invariant under rotations in the
    /// pair): the canonical basis has (c, 0) there with c > 0, so the turned
    /// pair has (c cos θ, −c sin θ). Removing the canonicalisation (LAPACK's
    /// rounding-chosen basis) or the turn fails this.
    #[test]
    fn uhf_guess_canonicalises_the_straddling_beta_pi_pair() {
        let mol = Molecule::parse_xyz("2\nOH\nO 0 0 0\nH 0 0 0.98\n", 0, 2).unwrap();
        let bs = basis::bundled("sto-3g").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let bounds =
            SchwarzBounds::compute(ferric_integrals::operator::Operator::coulomb(), &prep).unwrap();
        let s = oneelectron::overlap(&prep);
        let h = oneelectron::hcore(&prep);
        let x = crate::rhf::canonical_orthogonalizer(&s).unwrap();
        let plain = crate::symmetric::PlainDiag::Rect(&x);
        let da = crate::symmetric::FockDiag::new(None, &s, plain).unwrap();
        let db = crate::symmetric::FockDiag::new(None, &s, plain).unwrap();
        let config = UhfConfig {
            xc: Some("LDA".into()),
            ..Default::default()
        };
        let ctx = ParallelContext::default();
        let (_, cb) = uhf_guess_mos(&mol, &prep, &config, &h, (&da, &db), |d| {
            crate::guess::four_centre_guess_jk(&ctx, &prep, &bounds, config.integral_thresh, d)
        })
        .unwrap()
        .expect("MINAO guess");
        let (i, a) = (3usize, 4usize); // β: 4 occupied, the π pair is columns 3, 4
        let pair = cb.slice(ndarray::s![.., i..=a]);
        let norm = |u: usize| pair.row(u).dot(&pair.row(u));
        // The same pivot rule as canonical_frontier_basis: the FIRST row within
        // 1e-10 of the largest norm. The π pair's p_x and p_y rows tie exactly
        // in exact arithmetic, so a bare max picks whichever rounding favours
        // (p_y on Windows' OpenBLAS: run 42930383672).
        let max = (0..pair.nrows()).map(norm).fold(0.0f64, f64::max);
        let p = (0..pair.nrows()).find(|&u| norm(u) >= max - 1e-10).unwrap();
        let c = norm(p).sqrt();
        let (want_i, want_a) = (c * GUESS_HOLE_ANGLE.cos(), -c * GUESS_HOLE_ANGLE.sin());
        assert!(
            c > 0.1 && (cb[(p, i)] - want_i).abs() < 1e-12 && (cb[(p, a)] - want_a).abs() < 1e-12,
            "pivot-AO coefficients ({:.6e}, {:.6e}) of the β pair, want ({want_i:.6e}, \
             {want_a:.6e}): guess not canonicalised and turned by GUESS_HOLE_ANGLE",
            cb[(p, i)],
            cb[(p, a)]
        );
    }

    /// Anchor for the one-build UHF guess: the guess MOs from ONE J/K pass
    /// at D with `K[D/2] = K[D]/2` give the same per-spin occupied densities
    /// as the pre-2026-12-05 two-pass guess (J/K at D, then again at D/2 for
    /// K), built here independently. CH3 / cc-pVDZ (no degenerate frontier)
    /// and OH / STO-3G (the β π pair straddles the occupation, so the
    /// canonicalised hole orientation is compared too). Asserted to 1e-13;
    /// MEASURED 2026-12-05: bit-identical (0) on both, since `K[D]·½` is
    /// `K[D/2]` term by term and no quartet sits between the two screens.
    /// Mutation: dropping the ½ (`F = h + J − K[D]`) fails both systems.
    #[test]
    fn one_build_uhf_guess_matches_the_two_build_guess() {
        let cases = [
            (
                "4\nCH3\nC 0 0 0\nH 1.079 0 0\nH -0.5395 0.934441 0\nH -0.5395 -0.934441 0\n",
                "cc-pvdz",
            ),
            ("2\nOH\nO 0 0 0\nH 0 0 0.98\n", "sto-3g"),
        ];
        for (xyz, basis_name) in cases {
            let mol = Molecule::parse_xyz(xyz, 0, 2).unwrap();
            let bs = basis::bundled(basis_name).unwrap();
            let prep = PreparedBasis::new(&mol, &bs).unwrap();
            let bounds =
                SchwarzBounds::compute(ferric_integrals::operator::Operator::coulomb(), &prep)
                    .unwrap();
            let s = oneelectron::overlap(&prep);
            let h = oneelectron::hcore(&prep);
            let x = crate::rhf::canonical_orthogonalizer(&s).unwrap();
            let plain = crate::symmetric::PlainDiag::Rect(&x);
            let da = crate::symmetric::FockDiag::new(None, &s, plain).unwrap();
            let db = crate::symmetric::FockDiag::new(None, &s, plain).unwrap();
            let config = UhfConfig::default();
            let ctx = ParallelContext::default();
            let thresh = config.integral_thresh;
            let (ca, cb) = uhf_guess_mos(&mol, &prep, &config, &h, (&da, &db), |d| {
                crate::guess::four_centre_guess_jk(&ctx, &prep, &bounds, thresh, d)
            })
            .unwrap()
            .expect("MINAO guess");

            // The two-pass reference, as the guess was built before.
            let d = crate::guess::minao_projection_guess(&mol, &prep, &bs).unwrap();
            let n = prep.nbasis();
            let gb = bounds.for_guess();
            let (mut j, mut k) = (Array2::zeros((n, n)), Array2::zeros((n, n)));
            crate::rhf::build_jk(&ctx, &prep, &gb, thresh, &d, &mut j, &mut k).unwrap();
            let (mut j2, mut k_half) = (Array2::zeros((n, n)), Array2::zeros((n, n)));
            crate::rhf::build_jk(&ctx, &prep, &gb, thresh, &(&d * 0.5), &mut j2, &mut k_half)
                .unwrap();
            let f = &h + &j - &k_half;
            let (nocc_a, nocc_b) = nocc_ab(&mol).unwrap();
            let (ea, ra) = da.run(&f).unwrap();
            let (eb, rb) = db.run(&f).unwrap();
            let ra = guess_frontier_basis(&ea, ra, nocc_a, false);
            let rb = guess_frontier_basis(&eb, rb, nocc_b, false);

            let max_abs = |a: &Array2<f64>| a.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            let da_diff = max_abs(&(density(&ca, nocc_a) - density(&ra, nocc_a)));
            let db_diff = max_abs(&(density(&cb, nocc_b) - density(&rb, nocc_b)));
            eprintln!("{basis_name}: max|ΔD_α| = {da_diff:.3e}, max|ΔD_β| = {db_diff:.3e}");
            assert!(
                da_diff <= 1e-13 && db_diff <= 1e-13,
                "{basis_name}: one-build guess differs from the two-build guess: \
                 max|ΔD_α| = {da_diff:e}, max|ΔD_β| = {db_diff:e}"
            );
        }
    }

    /// The degenerate-flip pin engages on the flip signature only (KS, aufbau
    /// by design, orbital-sized ΔP at a small gradient and a ΔE below
    /// SWAP_MAX_DE), returns no exit, clears DIIS, and once engaged suppresses
    /// the swap acceptance. Arithmetic-free wiring of `UhfExitGate::decide`.
    #[test]
    fn degenerate_flip_engages_the_pin_instead_of_accepting_the_swap() {
        let n = 2;
        let x = Array2::<f64>::eye(n);
        let err = Array2::<f64>::zeros((n, n));
        let f = |v: f64| Array2::from_elem((n, n), v);
        let it = |iter: usize, de: f64, dp: f64, err_max: f64, ks: bool, de_signed: f64| {
            (iter, signals(de, dp), err_max, ks, de_signed)
        };
        let decide = |gate: &mut UhfExitGate,
                      diis: &mut Diis,
                      config: &UhfConfig,
                      (iter, sig, err_max, ks, de_signed): (
            usize,
            crate::rhf::ConvergenceSignals,
            f64,
            bool,
            f64,
        )| {
            gate.decide(
                &mut None,
                UhfIterGradients {
                    iter,
                    last: false,
                    sig,
                    err_max,
                    err: [&err, &err],
                    x: &x,
                    xc_active: [ks, false],
                    de_signed,
                },
                config,
                diis,
                false,
                &mut None,
            )
        };
        let config = UhfConfig {
            density_conv: 1e-6,
            energy_conv: 1e-7,
            ..Default::default()
        };
        // Signature at iteration 6 (iteration 5 sets prev_err_max).
        let mut gate = UhfExitGate::default();
        let mut diis = Diis::new(6);
        diis.step_pair(&f(1.0), &f(1.0), &f(0.3), &f(0.1));
        diis.step_pair(&f(2.0), &f(2.0), &f(0.2), &f(0.05));
        let _ = decide(
            &mut gate,
            &mut diis,
            &config,
            it(5, 1e-5, 0.9, 1e-4, true, 0.0),
        );
        let (exit, swapped) = decide(
            &mut gate,
            &mut diis,
            &config,
            it(6, 1e-9, 0.98, 5e-7, true, 1e-9),
        );
        assert!(exit.is_none() && !swapped, "a flip must not exit");
        assert_eq!(
            gate.pin,
            Some(FlipPin::Engage {
                keep_current: false
            })
        );
        let (fa, _) = diis.step_pair(&f(5.0), &f(5.0), &f(0.4), &f(0.4));
        assert_eq!(fa, f(5.0), "DIIS history was not cleared at the pin");
        assert_eq!(
            gate.take_pin(),
            Some(FlipPin::Engage {
                keep_current: false
            })
        );
        assert!(gate.held());
        // Held: the same swap signature (which alone would satisfy
        // `degenerate_swap_converged`) is no longer accepted.
        let (exit, swapped) = decide(
            &mut gate,
            &mut diis,
            &config,
            it(7, 1e-9, 0.98, 5e-7, true, -1e-9),
        );
        assert!(exit.is_none() && !swapped, "a held pin accepted a swap");

        // Not KS, a large ΔE, or a large gradient: no pin.
        for (case, args) in [
            ("HF", it(6, 1e-9, 0.98, 5e-7, false, 0.0)),
            ("dE", it(6, 2e-5, 0.98, 5e-7, true, 0.0)),
            ("gradient", it(6, 1e-9, 0.98, 2e-3, true, 0.0)),
            ("dP", it(6, 1e-9, 0.4, 5e-7, true, 0.0)),
        ] {
            let mut gate = UhfExitGate::default();
            let mut diis = Diis::new(6);
            let _ = decide(
                &mut gate,
                &mut diis,
                &config,
                it(5, 1e-5, 0.9, 1e-4, true, 0.0),
            );
            let _ = decide(&mut gate, &mut diis, &config, args);
            assert!(gate.pin.is_none(), "{case}: the pin engaged");
        }
        // Configured MOM: occupation not aufbau by design, no pin.
        let mom = UhfConfig {
            mom_after_iter: 3,
            ..config.clone()
        };
        let mut gate = UhfExitGate::default();
        let mut diis = Diis::new(6);
        let _ = decide(
            &mut gate,
            &mut diis,
            &mom,
            it(5, 1e-5, 0.9, 1e-4, true, 0.0),
        );
        let _ = decide(
            &mut gate,
            &mut diis,
            &mom,
            it(6, 1e-9, 0.98, 5e-7, true, 0.0),
        );
        assert!(gate.pin.is_none(), "MOM config engaged the pin");
    }

    /// The swap gradient bound is `max(density_conv, 1e-6)`: at a tight
    /// `density_conv` a swap at the measured arithmetic floor (~1e-9) is
    /// accepted; a still-descending gradient, or an energy hop, is not.
    #[test]
    fn swap_acceptance_bound_is_floored_above_the_arithmetic_floor() {
        let swap = signals(1.4e-14, 0.986);
        // OH/STO-3G floor on the CI (Prescott) kernels, dconv 1e-9.
        assert!(degenerate_swap_converged(
            swap, 1.12e-9, 1.12e-9, 153, 1e-7, 1e-9
        ));
        // dconv 1e-4: the bound is dconv (OH: iterations 5 and 6).
        assert!(degenerate_swap_converged(
            swap, 8.9e-7, 6.8e-5, 6, 1e-7, 1e-4
        ));
        // One end above the floor: still descending.
        assert!(!degenerate_swap_converged(
            swap, 1.9e-8, 4.6e-6, 151, 1e-7, 1e-9
        ));
        // Energy moved: not a degenerate swap.
        assert!(!degenerate_swap_converged(
            signals(2e-5, 0.986),
            1e-9,
            1e-9,
            9,
            1e-3,
            1e-9
        ));
        // Density did not move by an orbital: the plain gate's business.
        assert!(!degenerate_swap_converged(
            signals(1e-14, 1e-3),
            1e-9,
            1e-9,
            9,
            1e-3,
            1e-9
        ));
    }

    #[test]
    fn test_uhf_h_atom_sto3g() {
        // Single H atom, doublet. Energy = -0.466581 in STO-3G (one electron, no e-e).
        let mol = Molecule::parse_xyz("1\nH\nH 0 0 0\n", 0, 2).unwrap();
        let bs = basis::bundled("sto-3g").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let op = ferric_integrals::operator::Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &prep).unwrap();
        let cfg = UhfConfig {
            energy_conv: 1e-10,
            density_conv: 1e-9,
            ..Default::default()
        };
        let ctx = ParallelContext::default();
        let res = solve_uhf(&ctx, &mol, &prep, &bounds, &cfg).unwrap();
        assert!(res.converged);
        // STO-3G H atom: H = -0.46658185 (one electron, -ζ_1s).
        assert!(
            (res.energy + 0.466581850).abs() < 1e-5,
            "H atom energy = {}",
            res.energy
        );
        // ⟨S²⟩ exact = 0.75 for doublet, single electron.
        let s2 = expectation_s_squared(
            &res.mos_alpha,
            res.mos_beta.as_ref().unwrap(),
            &oneelectron::overlap(&prep),
            1,
            0,
        );
        assert!((s2 - 0.75).abs() < 1e-10, "⟨S²⟩ = {}", s2);
    }

    #[test]
    fn test_uhf_oxygen_atom_mom_converges() {
        // Oxygen atom ground state is ³P (triplet): nα=5, nβ=3. The three
        // near-degenerate 2p orbitals make the open-shell occupation ambiguous,
        // and plain aufbau DIIS can oscillate on which p is the SOMO. MOM
        // (mom_after_iter) pins the occupation by AO-overlap and converges it.
        // This is the regression for "UHF had no MOM" — the S/O free-atom solves
        // in the C6 TS path failed without it.
        let mol = Molecule::parse_xyz("1\nO\nO 0 0 0\n", 0, 3).unwrap();
        let bs = basis::bundled("sto-3g").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let op = ferric_integrals::operator::Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &prep).unwrap();
        let cfg = UhfConfig {
            energy_conv: 1e-9,
            density_conv: 1e-8,
            mom_after_iter: 5,
            ..Default::default()
        };
        let ctx = ParallelContext::default();
        let res = solve_uhf(&ctx, &mol, &prep, &bounds, &cfg).unwrap();
        assert!(res.converged, "O atom UHF did not converge");
        // ⟨S²⟩ for a clean triplet = S(S+1) = 1·2 = 2.0 (allow mild contamination).
        let s2 = expectation_s_squared(
            &res.mos_alpha,
            res.mos_beta.as_ref().unwrap(),
            &oneelectron::overlap(&prep),
            5,
            3,
        );
        assert!(
            (s2 - 2.0).abs() < 0.05,
            "O atom ⟨S²⟩ = {} (expected ≈2.0)",
            s2
        );
    }

    #[test]
    fn uhf_ecp_xe_matches_rhf() {
        // Xe atom, def2-SVP (ECP-valence basis: 28-core def2 ECP, nelec 54→26).
        // Closed-shell singlet, so UHF must collapse to the RHF solution. This
        // is the regression for the open-shell ECP gap: driver::prepare used to
        // build UHF/ROHF hcore WITHOUT the V_ECP projector, so this comparison
        // was off by the full ECP energy (~hundreds of Ha). For all-electron
        // bases the ECP fold-in is a byte-identical no-op, so every existing
        // all-electron UHF/ROHF result is unchanged.
        let mut mol = Molecule::parse_xyz("1\nXe\nXe 0 0 0\n", 0, 1).unwrap();
        let bs = basis::bundled("def2-svp").unwrap();
        mol.apply_ecp(&bs);
        assert_eq!(
            mol.nelec(),
            26,
            "def2 Xe ECP should remove 28 core electrons"
        );
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let op = ferric_integrals::operator::Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &prep).unwrap();
        let cfg = UhfConfig {
            energy_conv: 1e-10,
            density_conv: 1e-9,
            max_iter: 200,
            ..Default::default()
        };
        let ctx = ParallelContext::default();
        let uhf = solve_uhf(&ctx, &mol, &prep, &bounds, &cfg).unwrap();
        assert!(uhf.converged, "Xe/ECP UHF did not converge");
        let rhf = crate::rhf::solve_rhf(&ctx, &mol, &prep, op, &bounds, &cfg).unwrap();
        assert!(rhf.converged, "Xe/ECP RHF did not converge");
        assert!(
            (uhf.energy - rhf.energy).abs() < 1e-8,
            "closed-shell UHF ({}) != RHF ({}) on ECP basis",
            uhf.energy,
            rhf.energy
        );
    }

    #[test]
    fn test_uks_pbe_bromine_atom_converges() {
        // Free Br atom ground state is ²P (doublet): 4s²4p⁵, one hole in the p shell.
        // nα=18, nβ=17. Without fractional occupation the degenerate 4p shell
        // makes the GGA XC potential orientation-dependent and the UKS-PBE SCF
        // oscillates forever (same failure as O/S/Si ³P). Fractional/ensemble
        // occupation spreads the hole equally over the three 4p orbitals, restoring
        // spherical symmetry and converging the SCF.
        // Regression for the HBr TS/MBD aug-cc-pVTZ hang in the free-atom proatom
        // solve (proatom closure in ferric-cli/src/lib.rs).
        let mol = Molecule::parse_xyz("1\nBr\nBr 0 0 0\n", 0, 2).unwrap();
        let bs = basis::bundled("aug-cc-pvdz").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let op = ferric_integrals::operator::Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &prep).unwrap();
        let cfg = UhfConfig {
            xc: Some("PBE".to_string()),
            fractional_occ: true,
            mom_after_iter: 5,
            max_iter: 200,
            ..Default::default()
        };
        let ctx = ParallelContext::default();
        let res = solve_uhf(&ctx, &mol, &prep, &bounds, &cfg)
            .expect("UKS-PBE Br atom with fractional occ should converge");
        assert!(
            res.converged,
            "UKS-PBE Br atom did not converge with fractional occ"
        );
        // Sanity: ⟨S²⟩ for a clean doublet (S=1/2) = 0.75; allow mild contamination.
        let s2 = expectation_s_squared(
            &res.mos_alpha,
            res.mos_beta.as_ref().unwrap(),
            &oneelectron::overlap(&prep),
            18,
            17,
        );
        assert!(
            (s2 - 0.75).abs() < 0.1,
            "Br atom ⟨S²⟩ = {} (expected ≈0.75)",
            s2
        );
    }

    #[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
    #[test]
    fn external_point_charge_changes_uks_pbe_energy() {
        // Reuses the test_uks_pbe_bromine_atom_converges fixture verbatim (free
        // Br atom, doublet, aug-cc-pvdz, fractional_occ, mom_after_iter: 5),
        // adding only the external point charge. Proves the external_potential
        // wiring from Task 5 composes with UKS (xc.is_some() + open-shell).
        let mol = Molecule::parse_xyz("1\nBr\nBr 0 0 0\n", 0, 2).unwrap();
        let bs = basis::bundled("aug-cc-pvdz").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let op = ferric_integrals::operator::Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &prep).unwrap();
        let ctx = ParallelContext::default();

        let base_cfg = UhfConfig {
            xc: Some("PBE".to_string()),
            fractional_occ: true,
            mom_after_iter: 5,
            max_iter: 200,
            ..Default::default()
        };
        let base = solve_uhf(&ctx, &mol, &prep, &bounds, &base_cfg)
            .expect("UKS-PBE Br atom baseline should converge");

        let ext = ExternalPotential {
            point_charges: vec![PointCharge {
                q: 1.0,
                x: 0.0,
                y: 0.0,
                z: 20.0,
            }],
            smeared_charges: Vec::new(),
            field: None,
        };
        let perturbed_cfg = UhfConfig {
            xc: Some("PBE".to_string()),
            fractional_occ: true,
            mom_after_iter: 5,
            max_iter: 200,
            external_potential: Some(ext),
            ..Default::default()
        };
        let perturbed = solve_uhf(&ctx, &mol, &prep, &bounds, &perturbed_cfg)
            .expect("UKS-PBE Br atom + external potential should converge");

        assert!(perturbed.converged);
        assert!((perturbed.energy - base.energy).abs() > 1e-8);
    }

    #[test]
    fn test_uks_pbe_oxygen_atom_fractional_occ_converges() {
        // Free O atom (³P) via UKS-PBE. With INTEGER occupation the degenerate
        // 2p shell makes the GGA potential orientation-dependent and the SCF
        // oscillates forever (no convergence at 200 iters). Fractional/ensemble
        // occupation spreads the open-shell electrons equally over the
        // degenerate p orbitals, restoring spherical symmetry and converging it.
        // Regression for the TS free-atom-volume residual (commit chain on
        // feat/tensor-einsum-framework). sto-3g keeps it fast and still has the
        // 3-fold-degenerate 2p shell that triggers the pathology.
        let mol = Molecule::parse_xyz("1\nO\nO 0 0 0\n", 0, 3).unwrap();
        let bs = basis::bundled("sto-3g").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let op = ferric_integrals::operator::Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &prep).unwrap();
        let cfg = UhfConfig {
            xc: Some("PBE".to_string()),
            fractional_occ: true,
            mom_after_iter: 0,
            max_iter: 200,
            ..Default::default()
        };
        let ctx = ParallelContext::default();
        let res = solve_uhf(&ctx, &mol, &prep, &bounds, &cfg)
            .expect("UKS-PBE O atom with fractional occ should solve");
        assert!(
            res.converged,
            "UKS-PBE O atom did not converge with fractional occ"
        );
    }

    /// Max-abs deviation from idempotency, `max|D·S·D − D|`: zero for an
    /// integer-occupied spin density, nonzero once the ensemble path spreads.
    fn idempotency_defect(d: &Array2<f64>, s: &Array2<f64>) -> f64 {
        (&d.dot(s).dot(d) - d)
            .iter()
            .fold(0.0_f64, |m, v| m.max(v.abs()))
    }

    #[test]
    fn fractional_occ_dfk_is_bit_identical_when_occupations_stay_integer() {
        // Exactness anchor for the fractional-occupation DF-K cache: H2O+ has a
        // non-degenerate frontier in both spins, so `fractional_occ` finds
        // nothing to spread and must reproduce `fractional_occ = false` — the
        // same density, the same C_occ half-transform, the same bits. This
        // guards against a NEEDLESS dense fallback (or any other change to the
        // integer path); it cannot see the bug itself, which needs a genuinely
        // fractional density (see fractional_occ_dfk_matches_exact_k).
        let mol = Molecule::parse_xyz(
            "3\nwater cation\nO 0.000000 0.000000 0.117300\nH 0.000000 0.757200 -0.469200\nH 0.000000 -0.757200 -0.469200\n",
            1,
            2,
        )
        .unwrap();
        let bs = basis::bundled("def2-svp").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let op = ferric_integrals::operator::Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &prep).unwrap();
        let ctx = ParallelContext::default();
        let run = |fractional_occ: bool| {
            let cfg = UhfConfig {
                max_iter: 100,
                df_k_aux: Some(crate::options::AuxBasis::parse("def2-universal-jkfit").unwrap()),
                fractional_occ,
                ..Default::default()
            };
            solve_uhf(&ctx, &mol, &prep, &bounds, &cfg).unwrap()
        };
        let (plain, frac) = (run(false), run(true));
        assert!(plain.converged && frac.converged);
        let s = oneelectron::overlap(&prep);
        assert!(
            idempotency_defect(frac.density_beta.as_ref().unwrap(), &s) < 1e-8,
            "fixture must stay integer-occupied for this anchor"
        );
        assert_eq!(frac.iterations, plain.iterations);
        assert_eq!(
            frac.energy.to_bits(),
            plain.energy.to_bits(),
            "integer-occupation fractional_occ run {} != plain {}",
            frac.energy,
            plain.energy
        );
    }

    #[test]
    fn fractional_occ_dfk_matches_exact_k() {
        // Free Br atom (²P), UKS-O3LYP (11.6 % exact exchange) with
        // `fractional_occ`: the β 4p hole is spread 1/3 over px/py/pz, so D_β is
        // NOT C_occ·C_occᵀ. (With ≥20 % exchange, PBE0/B3LYP/HF, the exchange
        // splitting of the p shell exceeds the 0.05 Ha grouping tolerance and
        // the occupations stay integer — hence this functional.) DF-K must then
        // build K_β from D_β itself; before the fix it used the integer C_occ
        // half-transform, so K described a different density from J, E and
        // V_xc. Reference: the same calculation with exact (direct) K; J is
        // exact in both arms, so the only difference left is the K fit.
        // Measured 2026-10-24: fixed DF-K −2574.3315855 vs exact-K
        // −2574.3315936 Ha (8.0e-6, the fit). The old cache broke the p-shell
        // symmetry through K, the ensemble collapsed to integer occupation, and
        // DF-K converged to a different state at −2574.3475260 Ha (1.59e-2 Ha
        // away); both asserts below fail on that behaviour.
        let mol = Molecule::parse_xyz("1\nBr\nBr 0 0 0\n", 0, 2).unwrap();
        let bs = basis::bundled("def2-svp").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let op = ferric_integrals::operator::Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &prep).unwrap();
        let ctx = ParallelContext::default();
        let s = oneelectron::overlap(&prep);
        let run = |df_k_aux: Option<&str>| {
            let cfg = UhfConfig {
                xc: Some("HYB_GGA_XC_O3LYP".to_string()),
                fractional_occ: true,
                max_iter: 200,
                df_k_aux: df_k_aux.map(|a| crate::options::AuxBasis::parse(a).unwrap()),
                ..Default::default()
            };
            solve_uhf(&ctx, &mol, &prep, &bounds, &cfg).unwrap()
        };
        let (exact, df) = (run(None), run(Some("def2-universal-jkfit")));
        assert!(exact.converged && df.converged, "Br/O3LYP did not converge");
        for (name, r) in [("exact-K", &exact), ("DF-K", &df)] {
            let defect = idempotency_defect(r.density_beta.as_ref().unwrap(), &s);
            assert!(
                defect > 1e-2,
                "{name}: β density is idempotent ({defect:.1e}) — fractional path not taken"
            );
        }
        let de = (df.energy - exact.energy).abs();
        eprintln!(
            "Br/def2-SVP O3LYP fractional: DF-K {:.10} exact-K {:.10} |dE| {de:.3e}",
            df.energy, exact.energy
        );
        assert!(
            de < 1e-4,
            "DF-K {} vs exact-K {} differ by {de:.2e} (> DF-K fitting error)",
            df.energy,
            exact.energy
        );
    }

    #[test]
    fn mom_scrambled_occupied_block_keeps_the_fractional_group() {
        // A Br-like β channel: n = 5, S = I, C = I, ε-sorted
        // [-0.700 (s), -0.276, -0.275, -0.274 (p shell), 0.030], nocc = 3, so
        // the ensemble is s full and 2/3 on each p. MOM orders the occupied
        // block by overlap SCORE: with the reference below the scores are
        // u1 = u2 = 1 and u0 = 0.81, so the block becomes [u1, u2, u0] and the
        // s orbital sits in the HOMO slot `nocc − 1`.
        //
        // Measured failure modes this pins:
        // * ε left in diagonalisation order (pre-fix): the group is columns
        //   1..=3 = [u2, u0, u3], so the s orbital got 2/3 and u1 a full 1.
        // * ε permuted but the group found by the old index walk anchored on
        //   eps[nocc − 1] = −0.700: no group, the ensemble collapses to integer.
        let n = 5;
        let s = Array2::<f64>::eye(n);
        let c = Array2::<f64>::eye(n);
        let eps = vec![-0.700, -0.276, -0.275, -0.274, 0.030];
        let mut mom_ref = Array2::<f64>::zeros((n, 3));
        mom_ref[(1, 0)] = 1.0;
        mom_ref[(2, 1)] = 1.0;
        mom_ref[(0, 2)] = 0.9;
        mom_ref[(4, 2)] = (1.0f64 - 0.81).sqrt();
        let (c_m, eps_m) = mom_pin(c, eps, &s, Some(&mom_ref), 3);
        let (d, occ) = spin_density_and_occ(&c_m, &eps_m, 3, true);
        let f = 2.0 / 3.0;
        let expected = Array2::from_diag(&ndarray::arr1(&[1.0, f, f, f, 0.0]));
        let err = (&d - &expected).iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        assert!(err < 1e-15, "wrong ensemble after the MOM reorder: {d:?}");
        assert!(occ.is_none(), "fractional density must not cache C_occ");
        assert_eq!(eps_m, vec![-0.276, -0.275, -0.700, -0.274, 0.030]);
    }

    #[test]
    fn mom_swap_groups_the_fractional_frontier_by_the_moved_energies() {
        // Four orthonormal orbitals (S = I, C = I), ε-sorted by the
        // diagonaliser: [-1.00, -0.30, -0.28, -0.20], nocc = 2. MOM keeps the
        // previously occupied set {u0, u3}: u3 is pinned although it rose
        // above u1, u2. After the swap the column order is [u0, u3, u1, u2] and
        // their energies are [-1.00, -0.20, -0.30, -0.28]: the HOMO (u3,
        // -0.20) and LUMO (u1, -0.30) are 0.10 Ha apart, outside the 0.05 Ha
        // grouping tolerance, so the occupation stays integer, D = u0 u0ᵀ +
        // u3 u3ᵀ.
        //
        // With the eigenvalues left in diagonalisation order (the pre-fix
        // code), column 1 (u3) was given -0.30 and column 2 (u1) -0.28, so the
        // ensemble spread the pinned electron half onto u1, a virtual.
        let n = 4;
        let s = Array2::<f64>::eye(n);
        let c = Array2::<f64>::eye(n);
        let eps = vec![-1.00, -0.30, -0.28, -0.20];
        let mut mom_ref = Array2::<f64>::zeros((n, 2));
        mom_ref[(0, 0)] = 1.0;
        mom_ref[(3, 1)] = 1.0;
        let (c_m, eps_m) = mom_pin(c, eps, &s, Some(&mom_ref), 2);
        let (d, occ) = spin_density_and_occ(&c_m, &eps_m, 2, true);
        let mut expected = Array2::<f64>::zeros((n, n));
        expected[(0, 0)] = 1.0;
        expected[(3, 3)] = 1.0;
        assert_eq!(d, expected, "MOM-pinned occupation was spread: {d:?}");
        assert!(occ.is_some(), "integer density must keep its C_occ cache");
        assert_eq!(eps_m, vec![-1.00, -0.20, -0.30, -0.28]);
    }

    #[test]
    fn spin_density_and_occ_caches_c_occ_only_for_integer_densities() {
        // Synthetic orthonormal-column C (identity, 6 AOs), eps with a 3-fold
        // degenerate group straddling nocc=3 (orbitals 2..=4), and a
        // non-degenerate control.
        let n = 6;
        let c = Array2::<f64>::eye(n);
        let degenerate = [-1.0, -0.5, -0.2, -0.2, -0.2, 0.5];
        let gapped = [-1.0, -0.5, -0.2, 0.3, 0.4, 0.5];
        let c_ct = |o: &Array2<f64>| o.dot(&o.t());
        // Degenerate + fractional_occ: D spreads 1/3 over the group, no cache.
        let (d, occ) = spin_density_and_occ(&c, &degenerate, 3, true);
        assert!(occ.is_none(), "fractional D must not carry a C_occ cache");
        for (p, want) in [1.0, 1.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0]
            .iter()
            .enumerate()
        {
            assert!((d[(p, p)] - want).abs() < 1e-15, "f_{p} = {}", d[(p, p)]);
        }
        // Every integer case caches exactly the C_occ with C_occ·C_occᵀ == D.
        for (eps, frac) in [(&degenerate, false), (&gapped, true), (&gapped, false)] {
            for nocc in [0, 3, n] {
                let (d, occ) = spin_density_and_occ(&c, eps, nocc, frac);
                match occ {
                    Some(o) => assert_eq!(c_ct(&o), d, "C_occ·C_occᵀ != D (nocc {nocc})"),
                    None => {
                        assert_eq!(nocc, 0, "integer D lost its cache (nocc {nocc})");
                        assert!(d.iter().all(|v| *v == 0.0));
                    }
                }
            }
        }
    }

    /// The DIIS `err_max` of the PBE0/def2-SVP (H2O)16+ doublet (RI-JK,
    /// default SAD guess), iterations 1 to 24, before the rescue existed.
    const WATER16_CATION_ERR: [f64; 24] = [
        0.0821, 0.261, 0.156, 0.125, 0.0775, 0.0681, 0.0640, 0.0611, 0.0423, 0.114, 0.0582, 0.0868,
        0.0408, 0.0143, 0.0516, 0.0996, 0.0928, 0.103, 0.0241, 0.0351, 0.0204, 0.0125, 0.0155,
        0.00769,
    ];

    #[test]
    fn stall_rescue_arms_on_the_water_cation_plateau() {
        let mut r = StallRescue::new(true);
        let armed_at = WATER16_CATION_ERR
            .iter()
            .enumerate()
            .find_map(|(i, &e)| r.observe(e).then_some(i + 1));
        // Best 1.43e-2 at iteration 14, nothing below 0.9x that through 19.
        assert_eq!(armed_at, Some(19));
        assert!(r.armed);
        // Once armed it stays armed and reports the arming only once.
        assert!(!r.observe(0.03));
        assert!(r.armed);
    }

    #[test]
    fn stall_rescue_never_arms_on_a_converging_run() {
        // Neutral water's trace (DIIS, PBE0/def2-SVP): each window drops by
        // far more than 10%, then the 1e-4 floor keeps the tail out.
        let healthy = [
            0.547, 0.195, 0.0144, 0.00252, 0.00106, 2.19e-4, 3.36e-5, 2.18e-6, 1.57e-7,
        ];
        let slow: Vec<f64> = (0..40).map(|i| 0.05 * 0.85f64.powi(i)).collect();
        for trace in [&healthy[..], &slow[..]] {
            let mut r = StallRescue::new(true);
            for (i, &e) in trace.iter().enumerate() {
                assert!(!r.observe(e), "armed at iteration {}", i + 1);
            }
        }
    }

    #[test]
    fn stall_rescue_stays_off_when_ineligible() {
        let mut r = StallRescue::new(false);
        assert!(WATER16_CATION_ERR.iter().all(|&e| !r.observe(e)));
    }

    #[test]
    fn stall_rescue_eligibility_defers_to_explicit_choices() {
        let base = UhfConfig::default();
        assert!(stall_rescue_eligible(&base, false, false));
        let cases: [(&str, UhfConfig); 7] = [
            (
                "level_shift",
                UhfConfig {
                    level_shift: 0.2,
                    ..Default::default()
                },
            ),
            (
                "explicit level_shift = 0",
                UhfConfig {
                    meta_gga_auto_level_shift: false,
                    ..Default::default()
                },
            ),
            (
                "newton_trigger",
                UhfConfig {
                    newton_trigger: 1e-3,
                    ..Default::default()
                },
            ),
            (
                "trah_trigger",
                UhfConfig {
                    trah_trigger: Some(0.1),
                    ..Default::default()
                },
            ),
            (
                "fractional_occ",
                UhfConfig {
                    fractional_occ: true,
                    ..Default::default()
                },
            ),
            (
                "smearing",
                UhfConfig {
                    smearing_sigma: Some(0.01),
                    ..Default::default()
                },
            ),
            (
                "mom",
                UhfConfig {
                    mom_after_iter: 3,
                    ..Default::default()
                },
            ),
        ];
        for (name, c) in cases {
            assert!(!stall_rescue_eligible(&c, false, false), "{name}");
        }
        let initial = UhfConfig {
            mom_reference: crate::mom::MomReference::Initial,
            ..Default::default()
        };
        assert!(
            !stall_rescue_eligible(&initial, false, false),
            "mom initial"
        );
        assert!(
            !stall_rescue_eligible(&base, true, false),
            "fractional blocks"
        );
        assert!(
            !stall_rescue_eligible(&base, false, true),
            "cdft/injected/symmetry"
        );
    }

    #[test]
    fn fractional_occ_keeps_newton_and_trah_off() {
        // Newton and TRAH rebuild an integer density after every step, so with
        // them armed the Br/O3LYP ensemble used to collapse onto the integer
        // state (−2574.3475339 Ha exact-K at newton_trigger = 0.1, 16 mHa from
        // the fractional DIIS answer). With fractional_occ they must stay off
        // and the run must land on the fractional DIIS state.
        let mol = Molecule::parse_xyz("1\nBr\nBr 0 0 0\n", 0, 2).unwrap();
        let bs = basis::bundled("def2-svp").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let op = ferric_integrals::operator::Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &prep).unwrap();
        let ctx = ParallelContext::default();
        let s = oneelectron::overlap(&prep);
        let run = |newton_trigger: f64, trah_trigger: Option<f64>| {
            let cfg = UhfConfig {
                xc: Some("HYB_GGA_XC_O3LYP".to_string()),
                fractional_occ: true,
                max_iter: 200,
                df_k_aux: Some(crate::options::AuxBasis::parse("def2-universal-jkfit").unwrap()),
                newton_trigger,
                trah_trigger,
                ..Default::default()
            };
            solve_uhf(&ctx, &mol, &prep, &bounds, &cfg).unwrap()
        };
        let diis = run(0.0, None);
        assert!(diis.converged);
        for (name, newton_trigger, trah_trigger) in
            [("newton", 0.1, None), ("trah", 0.0, Some(0.1))]
        {
            let r = run(newton_trigger, trah_trigger);
            assert!(r.converged, "{name}: not converged");
            let defect = idempotency_defect(r.density_beta.as_ref().unwrap(), &s);
            let de = (r.energy - diis.energy).abs();
            eprintln!(
                "{name}: E {:.10} vs DIIS {:.10} |dE| {de:.3e} defect {defect:.2e}",
                r.energy, diis.energy
            );
            assert!(
                defect > 1e-2,
                "{name}: β density is idempotent ({defect:.1e}) — fractional occupation dropped"
            );
            assert!(
                de < 1e-4,
                "{name}: E {} vs fractional DIIS {} ({de:.2e})",
                r.energy,
                diis.energy
            );
        }
    }

    #[test]
    fn uhf_dfjk_matches_direct_small() {
        // Water cation (H2O+), doublet, def2-svp: standard small open-shell
        // UHF benchmark. Compares direct J/K against DF-JK
        // (def2-universal-jkfit) for plain HF (omega=0).
        let mol = Molecule::parse_xyz(
            "3\nwater cation\nO 0.000000 0.000000 0.117300\nH 0.000000 0.757200 -0.469200\nH 0.000000 -0.757200 -0.469200\n",
            1,
            2,
        )
        .unwrap();
        let bs = basis::bundled("def2-svp").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let op = ferric_integrals::operator::Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &prep).unwrap();
        let ctx = ParallelContext::default();

        let cfg_direct = UhfConfig {
            max_iter: 100,
            ..Default::default()
        };
        let r_direct = solve_uhf(&ctx, &mol, &prep, &bounds, &cfg_direct).unwrap();

        let cfg_df = UhfConfig {
            max_iter: 100,
            df_j_aux: Some(crate::options::AuxBasis::parse("def2-universal-jkfit").unwrap()),
            df_k_aux: Some(crate::options::AuxBasis::parse("def2-universal-jkfit").unwrap()),
            ..Default::default()
        };
        let r_df = solve_uhf(&ctx, &mol, &prep, &bounds, &cfg_df).unwrap();

        assert!(
            (r_direct.energy - r_df.energy).abs() < 2e-4,
            "UHF DF-JK {} vs direct {} differ by {:.2e}",
            r_df.energy,
            r_direct.energy,
            (r_df.energy - r_direct.energy).abs()
        );
        assert!(r_df.converged);
        // DF-JK must actually be used (not silently ignored): it builds J/K from
        // 3-center integrals, not 4-center quartets, so it should report strictly
        // fewer computed direct quartets than the fully-direct path.
        assert!(
            r_df.computed_quartets < r_direct.computed_quartets,
            "DF-JK computed_quartets={} should be less than direct's {} \
             (df_j_aux/df_k_aux appear to be ignored)",
            r_df.computed_quartets,
            r_direct.computed_quartets
        );
    }
}
