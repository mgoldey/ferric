//! SCF/KS **internal stability analysis**: is this converged solution a
//! minimum, or a saddle point?
//!
//! # Why this module exists
//!
//! An SCF solver converges when the orbital gradient vanishes — the Brillouin
//! condition `F^σ_{ai} = 0`. That makes the solution a *stationary point* of
//! the energy with respect to occupied↔virtual orbital rotations. It does NOT
//! make it a *minimum*. A converged SCF state can be a saddle: some rotation
//! direction lowers the energy, and the solver has no way to notice, because
//! the gradient is zero in every direction at a saddle too.
//!
//! The distinguishing quantity is the lowest eigenvalue of the **electronic
//! orbital Hessian**
//!
//! ```text
//!   H_{ai,bj} = ∂²E / ∂κ_{ai} ∂κ_{bj}
//! ```
//!
//! evaluated at the converged point. If `λ_min > 0` the point is a local
//! minimum within the rotation space considered; if `λ_min < 0` the
//! corresponding eigenvector `κ` is a downhill direction and the point is a
//! saddle — the solution is UNSTABLE.
//!
//! # Motivating measurement (the reason this landed)
//!
//! HeNe⁺ / def2-SVP / UHF at R = 2.0 Å. Ferric's unconstrained UHF converges
//! cleanly (14 iterations, ΔE < 1e-11) to `E = -130.5003466413` with a hole
//! that is 100% Ne 2p_π. PySCF 2.13.0 on the identical system reaches
//! `E = -130.5053405386` from its default guess and reports that state
//! internally AND externally STABLE. Forcing PySCF onto the π state via
//! `mom_occ` reproduces ferric's energy to 1.3e-9 Ha — and `mf.stability()`
//! reports `internal stable = False` for it. Ferric was converging, silently
//! and reproducibly, onto a saddle point 4.99e-3 Ha = 0.136 eV above the true
//! minimum, with no diagnostic that could tell the two apart.
//!
//! # What this module does and does NOT cover
//!
//! **Implemented: INTERNAL stability**, i.e. real orbital rotations *within
//! the current spin ansatz*:
//!
//! * [`uhf_internal_stability`] — UHF/UKS. Rotations are the α and β
//!   occ→virt blocks (κ_α, κ_β), varied INDEPENDENTLY. This is exactly the
//!   space the UHF energy is already stationary in, so it answers "is this
//!   UHF solution a UHF minimum?".
//! * [`rhf_internal_stability`] — RHF/RKS. The single closed-shell occ→virt
//!   rotation applied identically to both spins (the *singlet* channel,
//!   `A + B` in TDHF language). This answers "is this RHF solution an RHF
//!   minimum?".
//!
//! **Implemented: EXTERNAL stability, RHF→UHF.**
//!
//! * [`rhf_external_stability`] — RHF (HF only). The *triplet* channel,
//!   `κ_β = −κ_α`: does breaking SPIN symmetry lower the energy? The triplet
//!   Hessian has the Coulomb term `δJ` ABSENT (the α and β density
//!   perturbations cancel in δD_total) where the singlet channel has it
//!   present, so it needs its own matvec —
//!   [`rhf_newton::triplet_hessian_matvec`](crate::rhf_newton::triplet_hessian_matvec).
//!   Neither existing matvec can express it:
//!   [`rhf_newton::hessian_matvec`](crate::rhf_newton::hessian_matvec)
//!   hard-codes the singlet combination (`δD = 2·δD_single`, so δJ is always
//!   present), and [`uhf_newton::hessian_matvec`](crate::uhf_newton::hessian_matvec)
//!   reads gaps from two separate Fock matrices. The triplet operator equals
//!   the triplet BLOCK of the UHF Hessian evaluated at the RHF point, and the
//!   agreement between those two independent constructions is the exactness
//!   anchor in `tests/scf_stability_external.rs`.
//!
//!   This is the check that catches the stretched-bond saddle an
//!   internal-only check calls STABLE: water / 6-31G at r(OH) = 2.0 Å is
//!   internally stable (singlet λ_min = +1.9710e-2) and externally unstable
//!   (triplet λ_min = −3.0724e-1). [`RhfConfig::check_stability`](crate::rhf::RhfConfig::check_stability)
//!   therefore runs BOTH and reports both.
//!
//!   KS references are REFUSED
//!   ([`StabilitySkip::TripletXcKernel`]): the triplet XC response kernel is
//!   `f_αα − f_αβ`, and the closed-shell `FxcResponse` in this workspace
//!   supplies the singlet combination `f_αα + f_αβ`.
//!
//! **NOT implemented:** real→complex instabilities need a complex-κ Hessian,
//! which does not exist anywhere in this crate; and there is no UHF→GHF
//! (spin-flip) external check.
//!
//! A `STABLE` verdict from this module therefore means "stable against the
//! rotations tested", never "stable" unqualified. [`StabilityResult`] carries
//! [`StabilityKind`] so callers can see which question was answered, and the
//! result struct is deliberately DIAGNOSTIC: nothing in the SCF path fails or
//! changes behaviour because of it. A deliberately-unstable state (a
//! constrained-DFT diabat, an excited MOM state) is a legitimate thing to
//! compute, and the caller decides what an instability means.
//!
//! # How it is computed
//!
//! The Hessian is never formed. The same
//! [`uhf_newton::hessian_matvec`](crate::uhf_newton::hessian_matvec) that the
//! Newton solver drives inside its PCG loop — already validated
//! analytic-vs-finite-difference to ~3e-10 in `uhf_newton_smoke.rs` — is
//! driven instead by a **Davidson extremal-eigenvalue solver**
//! ([`davidson_lowest`](crate::stability::davidson_lowest)). Stability
//! analysis and a Newton step are the same
//! operator asked two different questions: Newton does a linear solve `Hκ =
//! −g`, stability takes the lowest eigenpair of `H`.
//!
//! Davidson rather than Lanczos because the orbital Hessian is strongly
//! diagonally dominant — its diagonal is the orbital-energy gap
//! `ε_a − ε_i` plus a small two-electron correction — which is precisely the
//! regime where Davidson's diagonal preconditioner `t = r/(diag − λ)` pays
//! off (measured: 7 iterations on water/STO-3G, 23 on HeNe⁺/def2-SVP where
//! the rotation space is 148-dimensional). The eigensolver reports its own
//! residual and `converged` flag, because an iteration-starved eigensolve
//! returning a wrong λ_min would silently defeat the entire purpose of this
//! module.
//!
//! **It is a BLOCK Davidson, and that is load-bearing rather than an
//! optimization.** The orbital Hessian is block diagonal in the molecule's
//! irreps; a single tracked root can converge exactly inside one symmetry
//! block, report `converged = true` with residual 6e-11, and return an
//! eigenvalue that is not the lowest. Convergence is therefore declared only
//! when the WHOLE tracked block has converged — a root below the block leaves
//! at least one block residual large. See [`StabilityConfig::n_block`] for the
//! measured sweep that established this.

use crate::engine_pool::EnginePool;
use crate::rhf_newton::RhfNewtonInputs;
use crate::uhf_newton::UhfNewtonInputs;
use ferric_core::parallel::ParallelContext;
use ferric_core::FerricError;
use ndarray::{Array1, Array2};
use ndarray_linalg::{Eigh, UPLO};

/// Which rotation space the stability verdict refers to.
///
/// A verdict is only ever meaningful together with the space it was computed
/// in — "stable" always means "stable against these rotations".
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StabilityKind {
    /// UHF/UKS internal: independent real α and β occ→virt rotations.
    UhfInternal,
    /// RHF/RKS internal: one real closed-shell occ→virt rotation applied to
    /// both spins (the singlet channel). Says nothing about RHF→UHF spin
    /// symmetry breaking, which is the triplet channel
    /// ([`RhfExternalTriplet`](Self::RhfExternalTriplet)).
    RhfInternal,
    /// RHF external, RHF→UHF: one real occ→virt rotation applied with OPPOSITE
    /// sign to α and β (the triplet channel, `κ_β = −κ_α`). This is the
    /// spin-symmetry-breaking question — the stretched-bond instability that
    /// [`RhfInternal`](Self::RhfInternal) is blind to. HF references only (see
    /// [`StabilitySkip::TripletXcKernel`]).
    RhfExternalTriplet,
}

impl StabilityKind {
    /// Human-readable name for logs and assertion messages.
    pub fn label(self) -> &'static str {
        match self {
            StabilityKind::UhfInternal => "UHF internal (real, same-spin-ansatz)",
            StabilityKind::RhfInternal => "RHF internal (real, singlet channel)",
            StabilityKind::RhfExternalTriplet => "RHF external, RHF->UHF (real, triplet channel)",
        }
    }
}

/// Outcome of an internal stability analysis.
///
/// Follows the crate's honesty convention (cf. `ScfResult::converged`,
/// `GwResult::outer_converged`): the verdict and the evidence for trusting it
/// travel together, and the caller decides what to do about them. In
/// particular [`is_stable`](Self::is_stable) must NOT be read without checking
/// [`converged`](Self::converged) — an unconverged eigensolve has not proved
/// anything in either direction.
#[derive(Debug, Clone)]
#[must_use = "a stability verdict that is not inspected is the same as not running one"]
pub struct StabilityResult {
    /// Which rotation space this verdict covers.
    pub kind: StabilityKind,
    /// Lowest eigenvalue of the code's Newton operator (Hartree): a quarter of
    /// the curvature per radian² of orbital rotation for RHF, half for UHF.
    /// Negative ⇒ a downhill rotation exists.
    pub lowest_eigenvalue: f64,
    /// **NOT-PROVEN-UNSTABLE**, i.e. `lowest_eigenvalue > -noise_floor`.
    ///
    /// DOCSTRING CORRECTION (2026-09-16, made while wiring this into the SCF
    /// path): this previously documented the NEGATION of the code it sits on
    /// — `lowest_eigenvalue < -tol`, which is the UNSTABLE condition. The code
    /// has always been `> -noise_floor` and is unchanged; only the prose was
    /// wrong. The distinction is not cosmetic, because it makes this field a
    /// TRAP for callers:
    ///
    /// * `true` does **not** mean "a minimum". It includes the whole marginal
    ///   band `-noise_floor < λ_min <= 0`, so a NEGATIVE eigenvalue can set it
    ///   `true`.
    /// * `false` does not mean "definitely a saddle" either when
    ///   `lowest_eigenvalue.abs() <= noise_floor`.
    ///
    /// **Do not branch on this field alone.** Use [`verdict`](Self::verdict),
    /// which is total over the four distinguishable outcomes and cannot be
    /// misread, or replicate [`summary`](Self::summary)'s discipline of
    /// checking [`converged`](Self::converged) and
    /// [`is_marginal`](Self::is_marginal) FIRST. The field is retained because
    /// it is what the analysis primitively computes and the existing tests
    /// pin it.
    pub is_stable: bool,
    /// The Hessian eigenvector for `lowest_eigenvalue`, as the α occ→virt
    /// rotation block `(nvirt_α, nocc_α)`. Normalized jointly with
    /// [`eigenvector_beta`](Self::eigenvector_beta) (the packed (α,β) vector
    /// has unit 2-norm).
    ///
    /// When `lowest_eigenvalue < 0` this is the downhill direction: rotating
    /// the MOs along it and re-converging should reach a lower state.
    pub eigenvector_alpha: Array2<f64>,
    /// The β occ→virt rotation block. `None` for [`StabilityKind::RhfInternal`],
    /// where there is only one MO set.
    pub eigenvector_beta: Option<Array2<f64>>,
    /// Whether the Davidson eigensolve met `conv_thresh`. **If this is `false`
    /// the verdict is not evidence** — `lowest_eigenvalue` is an upper bound
    /// on the true λ_min (Rayleigh–Ritz is variational), so an unconverged
    /// NEGATIVE value still proves an instability, but an unconverged
    /// POSITIVE value proves nothing.
    pub converged: bool,
    /// Final Davidson residual norm ‖Hv − λv‖ for the returned eigenpair.
    pub residual: f64,
    /// Davidson iterations taken.
    pub iterations: usize,
    /// The magnitude below which `lowest_eigenvalue` is not distinguishable
    /// from zero, given the eigensolver residual and the integral threshold.
    /// A `|λ_min|` at or below this is MARGINAL stability, reported as such
    /// rather than tuned into a clean verdict.
    pub noise_floor: f64,
}

/// The four distinguishable outcomes of a stability analysis.
///
/// Exists because [`StabilityResult::is_stable`] is a `bool` over a THREE-valued
/// question (plus a fourth "we do not know"), and a `bool` cannot carry that:
/// it is really "not proven unstable", so it reads `true` for a negative
/// `lowest_eigenvalue` anywhere in the marginal band. Any caller that branches
/// on it directly will eventually report "stable" for a saddle that happens to
/// be shallow. Branching on this enum instead makes that misreading
/// unrepresentable — the match is total and each arm names what it means.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StabilityVerdict {
    /// λ_min is positive and resolvably above the noise floor: a minimum with
    /// respect to the rotations [`StabilityResult::kind`] covers, and only
    /// those.
    Stable,
    /// λ_min is negative and resolvably below the noise floor: a SADDLE POINT.
    /// The eigenvector is a downhill direction.
    Unstable,
    /// `|λ_min|` is at or below the noise floor. Neither a proven minimum nor a
    /// proven saddle — the calculation cannot tell.
    Marginal,
    /// The eigensolve did not converge, so nothing is proven in either
    /// direction. (Rayleigh–Ritz is variational, so a negative
    /// `lowest_eigenvalue` here still proves an instability; it is a POSITIVE
    /// one that proves nothing. That asymmetry is why this is a separate arm
    /// and not folded into `Marginal`.)
    Indeterminate,
}

impl StabilityVerdict {
    /// Uppercase word for logs and warnings.
    pub fn label(self) -> &'static str {
        match self {
            StabilityVerdict::Stable => "STABLE",
            StabilityVerdict::Unstable => "UNSTABLE",
            StabilityVerdict::Marginal => "MARGINAL",
            StabilityVerdict::Indeterminate => "INDETERMINATE (eigensolver not converged)",
        }
    }
}

impl StabilityResult {
    /// True when `|λ_min|` sits at or below the numerical noise floor, i.e.
    /// the calculation cannot distinguish this point from marginally stable.
    /// Such a point is neither a proven minimum nor a proven saddle.
    pub fn is_marginal(&self) -> bool {
        self.lowest_eigenvalue.abs() <= self.noise_floor
    }

    /// The verdict, as the total four-way answer rather than the
    /// easily-misread [`is_stable`](Self::is_stable) bool. **This is what
    /// callers should branch on.**
    ///
    /// Deliberately derived from `converged`, `noise_floor` and the SIGN of
    /// `lowest_eigenvalue` — NOT from `is_stable`, so that a caller reading
    /// this can never inherit that field's marginal-band ambiguity.
    pub fn verdict(&self) -> StabilityVerdict {
        if !self.converged {
            StabilityVerdict::Indeterminate
        } else if self.is_marginal() {
            StabilityVerdict::Marginal
        } else if self.lowest_eigenvalue > 0.0 {
            StabilityVerdict::Stable
        } else {
            StabilityVerdict::Unstable
        }
    }

    /// One-line human summary for logs.
    pub fn summary(&self) -> String {
        let verdict = self.verdict().label();
        format!(
            "{}: {} — lambda_min = {:+.6e} Ha (noise floor {:.1e}), \
             Davidson residual {:.2e} in {} iters",
            self.kind.label(),
            verdict,
            self.lowest_eigenvalue,
            self.noise_floor,
            self.residual,
            self.iterations
        )
    }
}

/// Knobs for the stability eigensolve.
#[derive(Debug, Clone)]
pub struct StabilityConfig {
    /// Davidson residual-norm convergence threshold.
    pub conv_thresh: f64,
    /// Maximum Davidson subspace size before collapse/restart.
    pub max_subspace: usize,
    /// Hard Davidson iteration cap.
    pub max_iter: usize,
    /// Number of unit vectors in the initial block seed (the `n_seed` smallest
    /// Hessian-diagonal entries), and the number of Ritz vectors retained on a
    /// subspace collapse.
    ///
    /// Defaults to 8. These are a CONVERGENCE AID, not a correctness
    /// mechanism: on water/STO-3G they take the default config from 19
    /// iterations to 7. They are also, on their own, actively harmful — with
    /// `n_block = 1` they are what hands the solver a block-local eigenvector
    /// and produce a converged wrong answer (see [`n_block`](Self::n_block)).
    /// Correctness comes from `n_block >= 2`, not from this knob.
    pub n_seed: usize,
    /// Number of Ritz roots tracked simultaneously (block size), and the number
    /// of preconditioned expansion vectors added per iteration.
    ///
    /// Defaults to 6, and **must stay >= 2** — this is the knob correctness
    /// rests on. The orbital Hessian is block diagonal in the molecule's
    /// irreps, so a single tracked root can converge EXACTLY (residual 6e-11,
    /// `converged = true`, in ONE iteration) inside a small symmetry block
    /// while the true λ_min sits in another. No residual check on that root
    /// can detect the miss, because the iteration genuinely converged.
    ///
    /// Measured on water/STO-3G UHF (true λ_min = +3.6256168663e-1):
    ///
    /// ```text
    ///   n_block=1 n_seed=1  -> +3.6256168663e-1  OK    (19 iters)
    ///   n_block=1 n_seed=2  -> +3.6887050762e-1  WRONG ( 1 iter)
    ///   n_block=1 n_seed=8  -> +3.6887050762e-1  WRONG ( 1 iter)
    ///   n_block=2 n_seed=1  -> +3.6256168663e-1  OK    (11 iters)
    ///   n_block=6 n_seed=8  -> +3.6256168663e-1  OK    ( 7 iters)
    /// ```
    ///
    /// Tracking a block and requiring the WHOLE block to converge is what makes
    /// the lowest root trustworthy: a root below the block leaves at least one
    /// block residual large. Pinned by
    /// `davidson_single_root_converges_inside_a_symmetry_block`.
    pub n_block: usize,
    /// Extra safety margin folded into [`StabilityResult::noise_floor`] on top
    /// of the achieved eigensolver residual. Defaults to `1e-6` Ha: eigenvalues
    /// below roughly this magnitude are not meaningfully resolved by the
    /// response builds (integral screening at `integral_thresh`, fitting).
    ///
    /// # Which Hessian
    ///
    /// The matvec's response J/K come from the SCF's own builders, so λ is the
    /// curvature of the energy the SCF minimised: RI-J / DF-K on a fitted
    /// route, `DirectJ` / `DirectK` for the direct half of a mixed route, a
    /// direct four-centre build at `integral_thresh` on an all-exact route
    /// (and for the K half of RIJCOSX, whose COSX K is not lent; see
    /// `rhf::lend_scf_jk`). On a fitted route that curvature differs from the
    /// exact-integral one by the fitting error, which can exceed this floor:
    /// measured at the same converged fitted point (cc-pVDZ,
    /// def2-universal-jkfit), RHF water internal λ_min 0.350237639 vs
    /// 0.350241800 with the exact response (4.2e-6 Ha, rel 1.2e-5), external
    /// 4.9e-6 Ha, UHF NH2 2.0e-6 Ha (rel 2.5e-5).
    ///
    /// Near zero this decides the verdict. OH ²Π UHF has an exact zero mode
    /// (the β hole's rotation about the axis; PySCF λ₀ = −7e-13 with exact
    /// integrals, asserted MARGINAL by `validation_scf_stability.rs`). On a
    /// fitted route the fitted Hessian keeps it a zero mode (λ_min 8.8e-10,
    /// MARGINAL), while the exact response at the same fitted point puts
    /// 5.6e-6 Ha of curvature on it, which would read STABLE: that curvature
    /// belongs to neither energy. Pinned by
    /// `oh_pi_radical_on_a_fitted_route_is_marginal` in
    /// `tests/mixed_route_second_order_wiring.rs`.
    pub noise_floor: f64,
}

impl Default for StabilityConfig {
    fn default() -> Self {
        Self {
            conv_thresh: 1e-6,
            max_subspace: 40,
            max_iter: 100,
            n_seed: 8,
            n_block: 6,
            noise_floor: 1e-6,
        }
    }
}

/// Internal stability of a converged **UHF/UKS** solution.
///
/// Drives [`uhf_newton::hessian_matvec`](crate::uhf_newton::hessian_matvec)
/// with a Davidson extremal-eigenvalue solver over the packed (κ_α, κ_β)
/// rotation space. `inp` is the SAME [`UhfNewtonInputs`] the Newton solver
/// builds — MO coefficients, MO-basis Fock matrices, occupations, `k_mix_sr`
/// and the optional `fxc` response closure — evaluated at the converged point.
///
/// Passing `fxc: None` on a KS reference silently analyses the WRONG operator
/// (the HF Hessian at the KS density), so a UKS caller must supply the same
/// f_xc closure the UKS Newton path uses.
///
/// # Errors
///
/// Returns [`FerricError`] if the rotation space is empty (no occupied or no
/// virtual orbitals in either spin), or if a J/K build inside the matvec fails.
pub fn uhf_internal_stability(
    ctx: &ParallelContext,
    inp: &UhfNewtonInputs,
    cfg: &StabilityConfig,
) -> Result<StabilityResult, FerricError> {
    let kept = inp.retained()?;
    let inp = &inp.over(&kept);
    let n = inp.c_a.ncols();
    let (na, nb) = (inp.nocc_a, inp.nocc_b);
    let (nva, nvb) = (n - na, n - nb);
    let dim_a = nva * na;
    let dim_b = nvb * nb;
    let dim = dim_a + dim_b;
    if dim == 0 {
        return Err(FerricError::General(
            "UHF stability analysis: the occ→virt rotation space is empty (no \
             occupied or no virtual orbitals in either spin); there is nothing \
             to rotate, so stability is undefined"
                .to_string(),
        ));
    }

    // EnginePool is geometry/basis-only — build once, reuse for every matvec
    // (mirrors uhf_newton_step, which does the same for its PCG loop).
    let pool = EnginePool::new(
        inp.bounds.op,
        inp.prep,
        ferric_integrals::engine_pool::eri_precision(),
    )?;

    // Diagonal preconditioner: the orbital-energy gap (F_aa - F_ii) per spin.
    // This is the dominant part of the Hessian diagonal — the reason Davidson
    // is the right solver here (see module docs).
    let fa_diag: Vec<f64> = (0..n).map(|i| inp.f_a_mo[(i, i)]).collect();
    let fb_diag: Vec<f64> = (0..n).map(|i| inp.f_b_mo[(i, i)]).collect();
    let mut diag = Vec::with_capacity(dim);
    for a in na..n {
        for i in 0..na {
            diag.push(fa_diag[a] - fa_diag[i]);
        }
    }
    for a in nb..n {
        for i in 0..nb {
            diag.push(fb_diag[a] - fb_diag[i]);
        }
    }

    // One block of Davidson vectors per call: their direct response J/K come
    // from one quartet pass (`uhf_newton::hessian_matvecs`).
    let matvecs = |vs: &[&[f64]]| -> Result<Vec<Vec<f64>>, FerricError> {
        let ks: Vec<(Array2<f64>, Array2<f64>)> = vs
            .iter()
            .map(|v| {
                (
                    Array2::from_shape_vec((nva, na), v[..dim_a].to_vec())
                        .expect("alpha rotation block shape is (nvirt_a, nocc_a) by construction"),
                    Array2::from_shape_vec((nvb, nb), v[dim_a..].to_vec())
                        .expect("beta rotation block shape is (nvirt_b, nocc_b) by construction"),
                )
            })
            .collect();
        Ok(crate::uhf_newton::hessian_matvecs(ctx, inp, &ks, &pool)?
            .into_iter()
            .map(|(h_a, h_b)| h_a.iter().chain(h_b.iter()).copied().collect())
            .collect())
    };

    let dav = davidson_lowest_batched(dim, matvecs, &diag, cfg)?;
    let (va, vb) = dav.eigenvector.split_at(dim_a);
    Ok(StabilityResult {
        kind: StabilityKind::UhfInternal,
        lowest_eigenvalue: dav.eigenvalue,
        is_stable: dav.eigenvalue > -noise_floor_of(cfg, dav.residual),
        eigenvector_alpha: Array2::from_shape_vec((nva, na), va.to_vec())
            .expect("alpha eigenvector block shape is (nvirt_a, nocc_a) by construction"),
        eigenvector_beta: Some(
            Array2::from_shape_vec((nvb, nb), vb.to_vec())
                .expect("beta eigenvector block shape is (nvirt_b, nocc_b) by construction"),
        ),
        converged: dav.converged,
        residual: dav.residual,
        iterations: dav.iterations,
        noise_floor: noise_floor_of(cfg, dav.residual),
    })
}

/// Internal stability of a converged **RHF/RKS** solution (singlet channel).
///
/// Drives [`rhf_newton::hessian_matvec`](crate::rhf_newton::hessian_matvec),
/// whose rotation is applied identically to α and β (it builds
/// `δD = 2·δD_single`). That is the RHF→RHF singlet Hessian: it detects
/// instabilities *within* the closed-shell ansatz.
///
/// It is BLIND to RHF→UHF spin-symmetry breaking — the classic stretched-H₂
/// instability — which lives in the triplet channel (κ_α = −κ_β) where the
/// Coulomb response cancels. That is a different operator, not a different
/// caller of this one: it is [`rhf_external_stability`], and a complete
/// verdict on an RHF solution needs both.
///
/// # Errors
///
/// Returns [`FerricError`] if the rotation space is empty, or if a J/K build
/// inside the matvec fails.
pub fn rhf_internal_stability(
    ctx: &ParallelContext,
    inp: &RhfNewtonInputs,
    cfg: &StabilityConfig,
) -> Result<StabilityResult, FerricError> {
    rhf_internal_stability_jk(ctx, inp, None, cfg)
}

/// [`rhf_internal_stability`] with the matvec's response J/K from the SCF's
/// own builders when `jk` lends them
/// ([`rhf_newton::ScfJkResponse`](crate::rhf_newton::ScfJkResponse)): the
/// Hessian of the fitted (or mixed-route) energy the SCF converged, rather than of
/// the exact four-centre one. `None` is [`rhf_internal_stability`].
///
/// # Errors
///
/// As [`rhf_internal_stability`].
pub fn rhf_internal_stability_jk(
    ctx: &ParallelContext,
    inp: &RhfNewtonInputs,
    jk: Option<&crate::rhf_newton::ScfJkResponse<'_, '_>>,
    cfg: &StabilityConfig,
) -> Result<StabilityResult, FerricError> {
    let kept = inp.retained()?;
    let inp = &inp.over(&kept);
    let n = inp.c.ncols();
    let no = inp.nocc;
    let nv = n - no;
    let dim = nv * no;
    if dim == 0 {
        return Err(FerricError::General(
            "RHF stability analysis: the occ→virt rotation space is empty (no \
             occupied or no virtual orbitals); there is nothing to rotate, so \
             stability is undefined"
                .to_string(),
        ));
    }

    let pool = EnginePool::new(
        inp.bounds.op,
        inp.prep,
        ferric_integrals::engine_pool::eri_precision(),
    )?;

    let f_diag: Vec<f64> = (0..n).map(|i| inp.f_mo[(i, i)]).collect();
    let mut diag = Vec::with_capacity(dim);
    for a in no..n {
        for i in 0..no {
            diag.push(f_diag[a] - f_diag[i]);
        }
    }

    let matvecs = |vs: &[&[f64]]| rhf_block_matvec(ctx, inp, jk, &pool, (nv, no), false, vs);
    let dav = davidson_lowest_batched(dim, matvecs, &diag, cfg)?;
    Ok(StabilityResult {
        kind: StabilityKind::RhfInternal,
        lowest_eigenvalue: dav.eigenvalue,
        is_stable: dav.eigenvalue > -noise_floor_of(cfg, dav.residual),
        eigenvector_alpha: Array2::from_shape_vec((nv, no), dav.eigenvector)
            .expect("eigenvector block shape is (nvirt, nocc) by construction"),
        eigenvector_beta: None,
        converged: dav.converged,
        residual: dav.residual,
        iterations: dav.iterations,
        noise_floor: noise_floor_of(cfg, dav.residual),
    })
}

/// **External stability of a converged RHF solution: the RHF→UHF (triplet)
/// channel.**
///
/// Drives
/// [`rhf_newton::triplet_hessian_matvec`](crate::rhf_newton::triplet_hessian_matvec)
/// with the same block Davidson [`rhf_internal_stability`] uses, over the same
/// `(nvirt, nocc)` rotation space. The question answered is "does breaking
/// SPIN symmetry lower the energy?" — the rotation `κ_β = −κ_α`, which the
/// singlet operator cannot express.
///
/// This is the check that catches the classic stretched-bond saddle. Measured
/// (water / 6-31G at r(OH) = 2.0 Å, `testdata/reference/validation/
/// scf_stability/water_stretched_6-31g.json`): the RHF solution is internally
/// STABLE (singlet λ_min = +1.9710e-2) and externally UNSTABLE (triplet
/// λ_min = −3.0724e-1). An internal-only checker reports that saddle STABLE,
/// which is why `RhfConfig::check_stability` runs BOTH.
///
/// # HF only
///
/// Returns `Err` for a KS reference (`inp.fxc.is_some()`), with the reason in
/// [`StabilitySkip::TripletXcKernel`]: the triplet XC kernel `f_αα − f_αβ`
/// does not exist in this workspace, and the singlet one would be the wrong
/// operator. The gate reads `inp.fxc`, not a functional name, because `fxc`
/// being `Some` is exactly the condition under which a semilocal response
/// term belongs in the Hessian.
///
/// # Scope
///
/// Real rotations only. A real→complex (time-reversal-breaking) instability
/// needs a complex-κ Hessian, which does not exist in this crate; neither this
/// function nor [`rhf_internal_stability`] can see one, so a `Stable` verdict
/// from both still means "stable against real rotations".
///
/// # Errors
///
/// Returns [`FerricError`] if the rotation space is empty, if `inp.fxc` is
/// `Some` (KS reference, see above), or if a J/K build inside the matvec
/// fails.
pub fn rhf_external_stability(
    ctx: &ParallelContext,
    inp: &RhfNewtonInputs,
    cfg: &StabilityConfig,
) -> Result<StabilityResult, FerricError> {
    rhf_external_stability_jk(ctx, inp, None, cfg)
}

/// [`rhf_external_stability`] with the triplet exchange response from the
/// SCF's own ω = 0 exchange builder when `jk` lends one
/// ([`rhf_newton::triplet_hessian_matvec_jk`](crate::rhf_newton::triplet_hessian_matvec_jk)).
/// `None` is [`rhf_external_stability`].
///
/// # Errors
///
/// As [`rhf_external_stability`].
pub fn rhf_external_stability_jk(
    ctx: &ParallelContext,
    inp: &RhfNewtonInputs,
    jk: Option<&crate::rhf_newton::ScfJkResponse<'_, '_>>,
    cfg: &StabilityConfig,
) -> Result<StabilityResult, FerricError> {
    if inp.fxc.is_some() {
        return Err(FerricError::General(format!(
            "RHF external (RHF->UHF triplet) stability analysis: {}",
            StabilitySkip::TripletXcKernel.reason()
        )));
    }
    let kept = inp.retained()?;
    let inp = &inp.over(&kept);
    let n = inp.c.ncols();
    let no = inp.nocc;
    let nv = n - no;
    let dim = nv * no;
    if dim == 0 {
        return Err(FerricError::General(
            "RHF external stability analysis: the occ→virt rotation space is \
             empty (no occupied or no virtual orbitals); there is nothing to \
             rotate, so stability is undefined"
                .to_string(),
        ));
    }

    let pool = EnginePool::new(
        inp.bounds.op,
        inp.prep,
        ferric_integrals::engine_pool::eri_precision(),
    )?;

    // Same diagonal preconditioner as the singlet channel: the orbital-energy
    // gap dominates the Hessian diagonal in BOTH channels (the two-electron
    // part differs only by the absent δJ).
    let f_diag: Vec<f64> = (0..n).map(|i| inp.f_mo[(i, i)]).collect();
    let mut diag = Vec::with_capacity(dim);
    for a in no..n {
        for i in 0..no {
            diag.push(f_diag[a] - f_diag[i]);
        }
    }

    let matvecs = |vs: &[&[f64]]| rhf_block_matvec(ctx, inp, jk, &pool, (nv, no), true, vs);
    let dav = davidson_lowest_batched(dim, matvecs, &diag, cfg)?;
    Ok(StabilityResult {
        kind: StabilityKind::RhfExternalTriplet,
        lowest_eigenvalue: dav.eigenvalue,
        is_stable: dav.eigenvalue > -noise_floor_of(cfg, dav.residual),
        // The α block of the triplet rotation. The β block is its NEGATIVE by
        // construction (κ_β = −κ_α), so storing it would be redundant; the
        // remedy text in `report_stability` names the sign convention.
        eigenvector_alpha: Array2::from_shape_vec((nv, no), dav.eigenvector)
            .expect("eigenvector block shape is (nvirt, nocc) by construction"),
        eigenvector_beta: None,
        converged: dav.converged,
        residual: dav.residual,
        iterations: dav.iterations,
        noise_floor: noise_floor_of(cfg, dav.residual),
    })
}

/// The block operator of an RHF stability analysis, singlet or `triplet`,
/// over `(nvirt, nocc)` rotations: with the direct response (`jk = None`) a
/// block's J/K come from one multi-density quartet pass
/// ([`rhf_newton::hessian_matvecs_direct`](crate::rhf_newton::hessian_matvecs_direct));
/// with the SCF's builders lent, each vector takes its own product, as
/// before (those builders are per density).
fn rhf_block_matvec(
    ctx: &ParallelContext,
    inp: &RhfNewtonInputs,
    jk: Option<&crate::rhf_newton::ScfJkResponse<'_, '_>>,
    pool: &EnginePool,
    shape: (usize, usize),
    triplet: bool,
    vs: &[&[f64]],
) -> Result<Vec<Vec<f64>>, FerricError> {
    let ks: Vec<Array2<f64>> = vs
        .iter()
        .map(|v| {
            Array2::from_shape_vec(shape, v.to_vec())
                .expect("rotation block shape is (nvirt, nocc) by construction")
        })
        .collect();
    let hs = match jk {
        None => crate::rhf_newton::hessian_matvecs_direct(ctx, inp, &ks, pool, triplet)?,
        Some(_) => ks
            .iter()
            .map(|k| {
                if triplet {
                    crate::rhf_newton::triplet_hessian_matvec_jk(ctx, inp, k, pool, jk)
                } else {
                    crate::rhf_newton::hessian_matvec_jk(ctx, inp, k, pool, jk)
                }
            })
            .collect::<Result<Vec<_>, _>>()?,
    };
    Ok(hs
        .into_iter()
        .map(|h| h.iter().copied().collect())
        .collect())
}

/// The noise floor is the larger of the user's configured floor and the
/// residual the eigensolve actually achieved: an eigenvalue cannot be resolved
/// more finely than the residual of the vector it came from.
fn noise_floor_of(cfg: &StabilityConfig, residual: f64) -> f64 {
    cfg.noise_floor.max(residual)
}

// ---------------------------------------------------------------------------
// Davidson for the LOWEST eigenpair of a symmetric operator given as a matvec.
// ---------------------------------------------------------------------------

/// Lowest eigenpair from a fallible matvec, with residual reporting.
#[derive(Debug, Clone)]
pub struct LowestEigenpair {
    /// Lowest Ritz value found.
    pub eigenvalue: f64,
    /// The corresponding Ritz vector, length `dim`.
    pub eigenvector: Vec<f64>,
    /// Residual norm `‖Hv − θv‖` of that vector.
    pub residual: f64,
    /// Davidson iterations run (0 for the exact `dim == 1` case).
    pub iterations: usize,
    /// Whether the iteration met the convergence test (see
    /// [`davidson_lowest`]).
    pub converged: bool,
}

/// Davidson iteration for the algebraically LOWEST eigenvalue of a symmetric
/// operator supplied as `matvec: v ↦ Hv`.
///
/// `ferric_rpa::davidson` cannot be imported here (ferric-rpa depends on
/// ferric-scf) and takes a *projected-matrix* closure shaped for the
/// dielectric operator rather than a plain `Hv`; `ferric_ci::davidson` lives
/// in a crate that depends on this one. (ferric-scf's own projected-matrix
/// copy, a `davidson_local`, would not do: its residual is formed inside the
/// subspace and is identically zero, so an ROHF AH step using it never moves;
/// the AH step calls this function.) The matvec is **fallible**: a J/K build
/// inside the orbital Hessian can fail, and that must propagate as an `Err`,
/// never be unwrapped inside the iteration.
///
/// The returned pair is variational (Rayleigh–Ritz over the built subspace),
/// so `eigenvalue` is an upper bound on the true λ_min even when `converged`
/// is false. That asymmetry is what makes an unconverged NEGATIVE verdict
/// still meaningful while an unconverged POSITIVE one is not.
///
/// # Errors
///
/// Propagates any error from `matvec`, and errors if the subspace cannot be
/// extended (which would otherwise silently return a stale eigenpair).
pub fn davidson_lowest<F>(
    dim: usize,
    matvec: F,
    diag: &[f64],
    cfg: &StabilityConfig,
) -> Result<LowestEigenpair, FerricError>
where
    F: Fn(&[f64]) -> Result<Vec<f64>, FerricError>,
{
    davidson_lowest_batched(
        dim,
        |vs: &[&[f64]]| vs.iter().map(|v| matvec(v)).collect(),
        diag,
        cfg,
    )
}

/// [`davidson_lowest`] with the operator applied to a BLOCK of vectors at a
/// time: `matvecs(vs)` returns `H·v` for every `v` of `vs`, in order. Each
/// iteration hands it all the basis vectors it added (the seed block, then
/// up to `n_block` expansion vectors), so an operator whose cost is
/// dominated by a shared pass (the four-centre integrals of a direct J/K
/// build) pays it once per iteration instead of once per vector. The
/// iteration is otherwise [`davidson_lowest`]'s, step for step.
///
/// # Errors
///
/// As [`davidson_lowest`]; `matvecs` must return one image per vector.
pub fn davidson_lowest_batched<F>(
    dim: usize,
    matvecs: F,
    diag: &[f64],
    cfg: &StabilityConfig,
) -> Result<LowestEigenpair, FerricError>
where
    F: Fn(&[&[f64]]) -> Result<Vec<Vec<f64>>, FerricError>,
{
    let matvec_block = |vs: &[&[f64]]| -> Result<Vec<Vec<f64>>, FerricError> {
        let hv = matvecs(vs)?;
        if hv.len() != vs.len() {
            return Err(FerricError::General(format!(
                "Davidson: the block operator returned {} images for {} vectors",
                hv.len(),
                vs.len()
            )));
        }
        Ok(hv)
    };
    if dim == 0 {
        return Err(FerricError::General(
            "Davidson: empty eigenvalue problem".to_string(),
        ));
    }
    assert_eq!(diag.len(), dim, "Davidson: diagonal length must equal dim");

    // Exact 1x1 case: the matvec IS the eigenvalue.
    if dim == 1 {
        let hv = matvec_block(&[&[1.0]])?.remove(0);
        return Ok(LowestEigenpair {
            eigenvalue: hv[0],
            eigenvector: vec![1.0],
            residual: 0.0,
            iterations: 0,
            converged: true,
        });
    }

    let max_sub = cfg.max_subspace.max(4).min(dim);

    // BLOCK seed on the `n_seed` smallest diagonal elements, not a single unit
    // vector.
    //
    // A single-vector seed is NOT sufficient here, and this was caught by the
    // water/STO-3G anchor before any HeNe⁺ number was believed: seeded on one
    // unit vector, Davidson converged to residual 6.6e-11 on λ = +3.6887e-1
    // while the true lowest eigenvalue was +3.6256e-1 — a confidently
    // converged WRONG eigenpair. The cause is that the lowest mode of a
    // closed-shell system run through the UHF path is α/β-ANTISYMMETRIC
    // (κ_β = −κ_α, the triplet-like direction), and the crude
    // orbital-gap preconditioner `F_aa − F_ii` is a poor enough approximation
    // to the true Hessian diagonal (20.85/1.87/1.22 vs 20.08/1.36/0.72 on
    // that system) that a single seed plus one-vector restarts can lock onto
    // the second root instead. A block seed spanning the several smallest gaps
    // in BOTH spin blocks makes the correct root reachable from the start.
    let n_seed = cfg.n_seed.max(1).min(max_sub).min(dim);
    let mut order: Vec<usize> = (0..dim).collect();
    order.sort_by(|&a, &b| {
        diag[a]
            .partial_cmp(&diag[b])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut v_basis: Vec<Array1<f64>> = Vec::with_capacity(max_sub);

    // SYMMETRY-BREAKING SEED, first and deliberately.
    //
    // The orbital Hessian of a symmetric molecule is BLOCK DIAGONAL in the
    // irreps of the point group, and a unit-vector seed lies inside exactly
    // ONE block. A dense pseudo-random vector has nonzero overlap with every
    // block, so it is the vector that makes every root reachable at all. It is
    // generated from a fixed xorshift64 seed so the analysis stays
    // deterministic and reproducible — an eigensolver whose verdict depended
    // on a clock would not be evidence.
    //
    // NOTE (measured, not assumed): the dense seed ALONE is not sufficient.
    // With `n_block = 1`, adding the smallest-diagonal unit vectors below puts
    // a block-local eigenvector into the starting subspace, and the iteration
    // converges onto it in ONE step with residual 6e-11 and `converged = true`
    // — on the wrong root. See the `n_block` doc and the regression test
    // `davidson_single_root_converges_inside_a_symmetry_block`, which carries
    // the full n_block × n_seed sweep. Correctness comes from `n_block >= 2`;
    // this dense vector and the unit vectors below are convergence aids.
    let mut rng: u64 = 0x2545_F491_4F6C_DD1D;
    let mut dense = Array1::<f64>::zeros(dim);
    for i in 0..dim {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        dense[i] = ((rng >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0;
    }
    let dn = dense.dot(&dense).sqrt();
    v_basis.push(&dense / dn);

    // Then the smallest-diagonal unit vectors, orthogonalized against it.
    // These carry the physics guess (the smallest orbital-energy gaps are
    // where an instability usually lives) and accelerate convergence; the
    // dense vector above is what makes correctness independent of them.
    for &idx in order.iter().take(n_seed) {
        if v_basis.len() >= max_sub {
            break;
        }
        let mut e = Array1::<f64>::zeros(dim);
        e[idx] = 1.0;
        for v in &v_basis {
            let ov = v.dot(&e);
            e.scaled_add(-ov, v);
        }
        let en = e.dot(&e).sqrt();
        if en > 1e-8 {
            v_basis.push(&e / en);
        }
    }
    let mut hv_basis: Vec<Array1<f64>> = Vec::new();

    let mut theta = diag[order[0]];
    let mut best_vec = v_basis[0].to_vec();
    let mut resid_norm = f64::INFINITY;
    let mut iters = 0usize;

    for it in 0..cfg.max_iter {
        iters = it + 1;

        // H-images for every newly added basis vector, as one block.
        if hv_basis.len() < v_basis.len() {
            let fresh: Vec<&[f64]> = v_basis[hv_basis.len()..]
                .iter()
                .map(|v| v.as_slice().expect("a fresh Array1 is contiguous"))
                .collect();
            for hv in matvec_block(&fresh)? {
                hv_basis.push(Array1::from(hv));
            }
        }

        let m = v_basis.len();

        // Projected (symmetric) subspace matrix. Symmetrized explicitly so
        // round-off asymmetry cannot make `eigh` complain or drift.
        let mut sub = Array2::<f64>::zeros((m, m));
        for i in 0..m {
            for j in 0..m {
                sub[(i, j)] = v_basis[i].dot(&hv_basis[j]);
            }
        }
        let sub_sym = 0.5 * (&sub + &sub.t());

        let (evals, evecs) = sub_sym
            .eigh(UPLO::Lower)
            .map_err(|e| FerricError::Lapack(format!("Davidson subspace eigh: {e}")))?;

        // Ritz roots in ascending order.
        let mut ord: Vec<usize> = (0..m).collect();
        ord.sort_by(|&a, &b| {
            evals[a]
                .partial_cmp(&evals[b])
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        // BLOCK of the lowest `n_block` Ritz pairs, not just the lowest one.
        //
        // Tracking a block is what makes the LOWEST root trustworthy, and this
        // is the second failure the water/STO-3G anchor caught. The orbital
        // Hessian is block diagonal in the molecule's irreps, and a Ritz vector
        // can lie ENTIRELY inside one small block — `H·e_4` on that system has
        // support only on {4, 14}, a closed 2×2 block. Single-root Davidson
        // then converges to residual 6.1e-11 with `converged = true` on
        // +3.6887e-1 while the true λ_min is +3.6256e-1 in a different block:
        // it is a genuinely converged eigenpair, just not the lowest one, so
        // no residual check on that root alone can detect the miss. Expanding
        // a block keeps several roots alive simultaneously, and convergence is
        // declared only when EVERY root in the block has converged — at which
        // point the lowest of them really is the lowest, because a missed root
        // below them would leave one of the block residuals large.
        let n_block = cfg.n_block.max(1).min(m);
        theta = evals[ord[0]];

        let mut residuals: Vec<Array1<f64>> = Vec::with_capacity(n_block);
        let mut worst_resid = 0.0f64;
        for (bi, &root) in ord.iter().take(n_block).enumerate() {
            let mut x = Array1::<f64>::zeros(dim);
            let mut hx = Array1::<f64>::zeros(dim);
            for i in 0..m {
                let c = evecs[(i, root)];
                x.scaled_add(c, &v_basis[i]);
                hx.scaled_add(c, &hv_basis[i]);
            }
            let r = &hx - &(evals[root] * &x);
            let rn = r.dot(&r).sqrt();
            if bi == 0 {
                best_vec = x.to_vec();
                resid_norm = rn;
            }
            worst_resid = worst_resid.max(rn);
            residuals.push(r);
        }

        // Converged only when the WHOLE block has converged (see above), OR
        // when the subspace spans the entire space, in which case the
        // Rayleigh-Ritz values ARE the exact eigenvalues and the lowest one is
        // exact regardless of any higher root's residual.
        //
        // `worst_resid` is deliberately the block-wide worst, not the lowest
        // root's own residual: a symmetry-trapped root converges tightly while
        // the true λ_min is still undiscovered, so the lowest root's residual
        // alone is not evidence. Requiring the block means an undiscovered root
        // below the block keeps at least one block residual large.
        if worst_resid < cfg.conv_thresh || m >= dim {
            return Ok(LowestEigenpair {
                eigenvalue: theta,
                eigenvector: best_vec,
                residual: resid_norm,
                iterations: iters,
                converged: true,
            });
        }

        // Subspace full: collapse onto the LOWEST FEW Ritz vectors and restart.
        // Retaining several (not just the best one) keeps the restarted basis
        // from discarding the partially converged neighbours of the target
        // root, which is how a one-vector collapse can strand the iteration on
        // a higher root.
        // Collapse only when the basis is genuinely at the cap AND cannot be
        // the whole space (if m == dim the Ritz values are already exact and
        // the block-convergence branch below handles it). `keep` must leave
        // room for at least one new expansion vector, otherwise the iteration
        // collapses and regrows the same subspace forever: on water/STO-3G RHF
        // the rotation space is only 2×5 = 10 dimensional, and a collapse rule
        // of `m + n_block > max_sub` with `keep = max(n_block, n_seed) = 8`
        // pinned m at 8 for all 100 iterations while the lowest root sat
        // converged at 5e-16 and a higher block root stalled at 5.3e-2.
        if m >= max_sub && m < dim {
            let keep = n_block.min(m).min(max_sub.saturating_sub(n_block).max(1));
            let idx = &ord;
            let mut new_basis: Vec<Array1<f64>> = Vec::with_capacity(keep);
            for &r in idx.iter().take(keep) {
                let mut y = Array1::<f64>::zeros(dim);
                for i in 0..m {
                    y.scaled_add(evecs[(i, r)], &v_basis[i]);
                }
                // Re-orthonormalize against what is already retained.
                for v in &new_basis {
                    let ov = v.dot(&y);
                    y.scaled_add(-ov, v);
                }
                let ny = y.dot(&y).sqrt();
                if ny > 1e-10 {
                    new_basis.push(&y / ny);
                }
            }
            v_basis = new_basis;
            hv_basis.clear();
            continue;
        }

        // Preconditioned expansion vector per block root:
        // t_k = r_k / (diag − θ_k), guarded against a near-zero denominator.
        let mut added = 0usize;
        for (bi, &root) in ord.iter().take(n_block).enumerate() {
            if v_basis.len() >= max_sub {
                break;
            }
            let th = evals[root];
            let r = &residuals[bi];
            let mut t = Array1::<f64>::zeros(dim);
            for i in 0..dim {
                let d = diag[i] - th;
                t[i] = if d.abs() < 1e-8 {
                    r[i] / 1e-8
                } else {
                    r[i] / d
                };
            }
            // Modified Gram-Schmidt against the current basis (twice, for
            // numerical orthogonality on an ill-conditioned subspace).
            for _ in 0..2 {
                for v in &v_basis {
                    let ov = v.dot(&t);
                    t.scaled_add(-ov, v);
                }
            }
            let tn = t.dot(&t).sqrt();
            if tn > 1e-8 {
                v_basis.push(&t / tn);
                added += 1;
            }
        }
        if added == 0 {
            // No linearly independent expansion direction remains. Two very
            // different situations land here and they must NOT be conflated:
            //
            //  * the subspace already spans the whole space (m == dim) — then
            //    the Rayleigh-Ritz values ARE the exact eigenvalues and the
            //    lowest one is exact, however large some higher block root's
            //    residual happens to look;
            //  * the block has stagnated in a proper subspace — then the
            //    lowest root is NOT proven lowest, and `converged` must stay
            //    false so the caller cannot read the verdict as evidence.
            //
            // Without this distinction a small system (water/STO-3G RHF,
            // dim = 35) burns every iteration re-deriving the same stalled
            // block and then reports `converged = false` on an eigenvalue that
            // is in fact exact.
            if m >= dim {
                return Ok(LowestEigenpair {
                    eigenvalue: theta,
                    eigenvector: best_vec,
                    residual: resid_norm,
                    iterations: iters,
                    converged: true,
                });
            }
            break;
        }
    }

    Ok(LowestEigenpair {
        eigenvalue: theta,
        eigenvector: best_vec,
        residual: resid_norm,
        iterations: iters,
        converged: resid_norm < cfg.conv_thresh,
    })
}

// ---------------------------------------------------------------------------
// Post-SCF wiring: the opt-in check the solvers run after convergence.
// ---------------------------------------------------------------------------

/// Why a requested stability check did not produce a verdict.
///
/// This exists so a skip is never silent. `RhfConfig::check_stability` is
/// opt-in, so a user who set it and got `ScfResult::stability == None` is owed
/// an explanation of which precondition failed — the alternative (analysing
/// whatever operator happens to be available) is exactly the failure mode this
/// module was written to prevent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StabilitySkip {
    /// ROHF/ROKS reference. The Roothaan open-shell Hessian is a THIRD operator
    /// (`rohf_newton::hessian_matvec`, one MO set with closed/open/virtual
    /// blocks and Roothaan coupling), not a special case of either implemented
    /// one. Running `uhf_internal_stability` on it would analyse a UHF Hessian
    /// at MO coefficients that are not a UHF stationary point — a wrong-operator
    /// verdict that would look authoritative. Skipped deliberately.
    Rohf,
    /// The functional carries VV10 nonlocal correlation. Its linear response
    /// exists (`ferric_dft::vv10::Vv10Response`, used by the Python block
    /// CPKS through `XcFunctional.response`) but is not wired into the
    /// stability Hessian: `ferric_dft::fxc` has no VV10 term, so
    /// `rohf::FxcKernelStore` would silently omit it.
    /// `zvector_ks` and `ferric_dft::lr_kernel::resolve_singlet_response_xc`
    /// refuse VV10 functionals for the same reason.
    ///
    /// Before #314 this case was unreachable: every VV10 functional ferric
    /// knows (wB97X-V, wB97X-L-V) is range-separated, so the old
    /// `omega != 0` refusal shadowed it. Removing that refusal — the Hessian
    /// now builds the correct SR/LR exchange response — is what exposes the
    /// VV10 gap, which is a SEPARATE missing term in the XC response rather
    /// than a wrong exchange kernel.
    Vv10Kernel,
    /// A per-iteration Fock modifier was active (the cDFT path,
    /// `solve_uhf_fockmod` with `fock_mod = Some(..)`). Such a run converges
    /// the CONSTRAINED Fock, so the Brillouin condition that holds at its exit
    /// is `F^constrained_{ai} = 0`; the bare UHF gradient is NOT zero there.
    /// The implemented Hessian is the bare UHF one, and its lowest eigenvalue
    /// at a non-stationary point of that same energy is not a stability
    /// verdict — a constrained diabat is *meant* not to be an unconstrained
    /// minimum. Skipped rather than answering a question nobody asked.
    FockModified,
    /// The eigensolve itself returned an error (empty rotation space, or a
    /// failed J/K build inside the matvec). The message is printed at the call
    /// site; SCF is not failed.
    AnalysisFailed,
    /// RHF→UHF (external, triplet) analysis on a KS reference. The triplet XC
    /// response kernel is `f_αα − f_αβ`; the closed-shell
    /// [`crate::rohf_newton::FxcResponse`] this workspace builds returns the
    /// SINGLET combination `f_αα + f_αβ` and cannot be reinterpreted as the
    /// other one. Running the triplet matvec with no XC response at all would
    /// analyse the HF triplet Hessian at a KS density — the same
    /// wrong-operator failure [`ks_reference_is_analysable`] exists to
    /// prevent — so a KS reference is refused here. The INTERNAL (singlet)
    /// verdict is unaffected and is still computed.
    TripletXcKernel,
    /// The SCF ran in a responsive environment: PCM or COSMO implicit
    /// solvent, or polarizable embedding. Each adds a density-dependent
    /// reaction-field term to the converged Fock, and neither orbital
    /// Hessian here has the matching response term. A verdict would describe
    /// the vacuum Hessian at the solvated density, and a descent would follow
    /// it, so both are skipped.
    Solvent,
}

/// `Err(StabilitySkip::Solvent)` when `config` puts the SCF in a responsive
/// environment (PCM, COSMO or polarizable embedding). The one gate shared by
/// the RHF and UHF/UKS stability checks; static point charges have no
/// response and are not refused.
pub fn environment_is_analysable(config: &crate::rhf::RhfConfig) -> Result<(), StabilitySkip> {
    if config.pcm.is_some() || config.cosmo.is_some() || config.polarizable.is_some() {
        Err(StabilitySkip::Solvent)
    } else {
        Ok(())
    }
}

impl StabilitySkip {
    /// The reason text printed to stderr when a requested check is skipped.
    pub fn reason(self) -> &'static str {
        match self {
            StabilitySkip::Rohf => {
                "the reference is ROHF/ROKS, whose Roothaan orbital Hessian is a \
                 different operator from both implemented ones (UHF-internal and \
                 RHF-internal); analysing either of those here would give a \
                 wrong-operator verdict"
            }
            StabilitySkip::Vv10Kernel => {
                "the functional carries VV10 nonlocal correlation and no VV10 response kernel \
                 exists in this workspace, so the orbital Hessian would omit a term the \
                 functional's own energy contains (the range-separated exchange response \
                 itself IS now built, from the converged Fock's own SR/LR fitters)"
            }
            StabilitySkip::FockModified => {
                "a per-iteration Fock modifier (cDFT constraint) was active, so the converged \
                 state is stationary for the CONSTRAINED Fock and not for the bare UHF one that \
                 the implemented Hessian belongs to"
            }
            StabilitySkip::AnalysisFailed => "the stability eigensolve returned an error",
            StabilitySkip::TripletXcKernel => {
                "the reference is KS (a functional is set) and the RHF->UHF triplet channel \
                 needs the XC response kernel f_aa - f_ab, while the closed-shell FxcResponse \
                 in this workspace supplies the singlet combination f_aa + f_ab; the external \
                 check is refused rather than analysing the HF triplet Hessian at a KS density"
            }
            StabilitySkip::Solvent => {
                "the SCF ran with PCM/COSMO implicit solvent or polarizable embedding, whose \
                 reaction-field response the orbital Hessian does not include, so the verdict \
                 (and any descent from it) would belong to the vacuum Hessian, not to the \
                 solvated solution"
            }
        }
    }
}

/// Decide whether a KS/HF reference can be analysed at all.
///
/// Returns `Ok(())` when the reference is analysable with the operators that
/// exist, or `Err(skip)` naming the precondition that failed. LDA, GGA,
/// hybrid, range-separated and τ-only meta-GGA references are analysable
/// (`rohf::FxcKernelStore` builds their f_xc); VV10 is not.
///
/// It deliberately does NOT gate on `xc.is_some()`: an LDA/GGA/hybrid KS
/// reference IS analysable, provided the caller threads the same `fxc`
/// response closure the Newton path builds. Passing `fxc: None` there would
/// silently analyse the HF Hessian at the KS density — the trap this whole
/// function exists to make impossible to fall into by accident, since a caller
/// that gets `Ok(())` for a KS reference is thereby committed to supplying the
/// kernel.
pub fn ks_reference_is_analysable(xc: Option<&str>, omega: f64) -> Result<(), StabilitySkip> {
    // The former `omega != 0.0` arm is GONE: the matvecs now build
    // `c_SR·δK[erfc(ω)] + c_LR·δK[erf(ω)]` from the converged Fock's own DF-K
    // fitters (`crate::rsh_response`), so a range-separated reference is
    // analysable with the operator it was converged with. `omega` is still a
    // parameter because the VV10 arm below is reached through it in spirit —
    // see the note there — and because removing it would silently change every
    // caller's argument list.
    let _ = omega;
    // VV10 nonlocal correlation has NO response kernel anywhere in this
    // workspace: `ferric_dft::fxc` does not mention it, so
    // `rohf::FxcKernelStore` silently omits it, and `zvector_ks` and
    // `lr_kernel::resolve_singlet_response_xc` both refuse VV10 functionals for
    // exactly this reason. Analysing one here would report a λ_min for the
    // semilocal-plus-exchange Hessian of a functional whose energy also has a
    // nonlocal term — a wrong-operator verdict of precisely the kind this
    // function exists to prevent, and one that ω ≠ 0 made unreachable until now
    // (every VV10 functional ferric knows, wB97X-V and wB97X-L-V, is
    // range-separated, so dropping the ω arm is what exposes this).
    if let Some(name) = xc {
        match ferric_dft::libxc::xc_def_from_name(name) {
            Ok(def) if def.vv10.is_some() => return Err(StabilitySkip::Vv10Kernel),
            // An unknown name cannot have produced a live `xc_contrib`
            // upstream, so this is unreachable from the solvers; be permissive
            // rather than inventing a refusal for a case that cannot occur.
            Ok(_) | Err(_) => {}
        }
    }
    Ok(())
}

/// The remedy text for an UNSTABLE verdict, which differs by channel.
///
/// An INTERNAL instability is fixed within the same ansatz — rotate and
/// re-converge. An RHF→UHF (triplet) instability cannot be: the downhill
/// direction leaves the restricted ansatz entirely, so re-converging RHF from
/// ANY rotated restricted guess lands back on the same RHF solution. The only
/// remedy is to run UHF, seeded from the triplet eigenvector so the two spins
/// start apart.
fn unstable_remedy(kind: StabilityKind) -> &'static str {
    match kind {
        StabilityKind::UhfInternal | StabilityKind::RhfInternal => {
            "re-converge from a guess rotated along the returned Hessian eigenvector \
             (ScfResult::stability -> eigenvector_alpha / eigenvector_beta). A measured \
             caveat: small steps fall straight back into the saddle's DIIS basin, so use a \
             rotation of order 1 radian, not 0.1."
        }
        StabilityKind::RhfExternalTriplet => {
            "run UHF, not RHF. This instability BREAKS SPIN SYMMETRY, so no restricted guess \
             can reach the lower state: rotating the RHF orbitals and re-converging RHF \
             returns the same solution. Seed a UHF run with the triplet eigenvector \
             (ScfResult::stability_external -> eigenvector_alpha) applied with OPPOSITE sign \
             to the alpha and beta MOs (kappa_beta = -kappa_alpha), using a rotation of order 1 \
             radian. The resulting broken-symmetry UHF state is spin-contaminated by \
             construction - that is what the instability means, not a solver defect."
        }
    }
}

/// Print the post-SCF stability verdict.
///
/// DIAGNOSTIC ONLY, by design: an instability is information, never an error.
/// A deliberately-unstable state (a cDFT diabat, a MOM excited state) is a
/// legitimate thing to compute, so this prints and returns — it never fails
/// the SCF. See the module docs.
///
/// An UNSTABLE or INDETERMINATE verdict goes to stderr as a warning naming
/// λ_min and the remedy; a STABLE or MARGINAL one goes to stderr as a plain
/// informational line only when `verbose`, so a quiet run stays quiet.
/// Branches on [`StabilityResult::verdict`], NOT on
/// [`StabilityResult::is_stable`] — that field is "not proven unstable" and
/// reads `true` for a marginal-NEGATIVE λ_min, so branching on it here would
/// make this function print "stable" for a shallow saddle. The `match` is
/// exhaustive so a future fifth outcome is a compile error, not a silent
/// fall-through into the quiet arm.
pub fn report_stability(res: &StabilityResult, verbose: bool) {
    match res.verdict() {
        StabilityVerdict::Indeterminate => eprintln!(
            "SCF stability WARNING: {}\n  The eigensolve did NOT converge, so this verdict is not \
             evidence of stability. Because Rayleigh-Ritz is variational, lambda_min is an UPPER \
             bound on the true value: a negative value here still proves an instability, a \
             positive one proves nothing. Raise StabilityConfig::max_iter or max_subspace.",
            res.summary()
        ),
        StabilityVerdict::Marginal => eprintln!(
            "SCF stability WARNING: {}\n  |lambda_min| = {:.3e} is at or below the numerical noise \
             floor {:.1e}, so this point is NOT distinguishable from marginally stable and is \
             neither a proven minimum nor a proven saddle. Note the sign is {}: treat this as \
             'unknown', not as 'stable'. Tighten StabilityConfig::conv_thresh / noise_floor, or \
             the SCF's own density_conv, to resolve it.",
            res.summary(),
            res.lowest_eigenvalue.abs(),
            res.noise_floor,
            if res.lowest_eigenvalue < 0.0 {
                "NEGATIVE"
            } else {
                "positive"
            }
        ),
        StabilityVerdict::Stable => {
            if verbose {
                eprintln!("SCF stability: {}", res.summary());
            }
        }
        StabilityVerdict::Unstable => eprintln!(
            "SCF stability WARNING: {}\n  This converged solution is a SADDLE POINT, not a \
             minimum: lambda_min = {:+.6e} Ha < 0 means an orbital rotation exists that LOWERS \
             the energy. The SCF is stationary (the gradient vanishes at a saddle too), so \
             nothing else could have detected this.\n  REMEDY: {}\n  SCOPE: this \
             verdict covers {} only; it says nothing about the rotations that space excludes.",
            res.summary(),
            res.lowest_eigenvalue,
            unstable_remedy(res.kind),
            res.kind.label()
        ),
    }
}
