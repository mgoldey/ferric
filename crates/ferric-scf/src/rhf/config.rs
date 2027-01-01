//! [`RhfConfig`]: its fields, defaults, named constructors and setters, and the
//! spellings of the density-fitting keys.

use crate::options::KBuilderKind;
use ferric_dft::cdft::Constraint;
use ndarray::Array2;

/// Configuration parameters for the RHF solver.
///
/// `#[non_exhaustive]`: outside this crate a config is built from
/// [`RhfConfig::default`], a named constructor ([`RhfConfig::periodic`],
/// [`RhfConfig::gradient_reference`]) or a lowering
/// ([`ScfOptions::into_rhf_config`](crate::options::ScfOptions::into_rhf_config)),
/// then adjusted with the `with_*` setters or by assigning a field (the
/// fields stay public). There is no struct literal, so a new field takes its
/// default at every such site.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct RhfConfig {
    /// Maximum SCF iterations for one solve (each ladder rung sets its own).
    /// Default 200.
    pub max_iter: usize,
    /// Loose bound on the energy change `|ΔE|` (Hartree) between iterations
    /// in the SCF convergence gate: a "not still descending" check, not the
    /// accuracy target. Default 1e-3.
    pub energy_conv: f64,
    /// Convergence threshold on the RMS density change. Default 1e-6.
    pub density_conv: f64,
    /// The threshold a solve that ends without meeting `density_conv` is still
    /// accepted at, with a warning ([`crate::density_target`]). `Some` only for
    /// the default threshold of a correlated reference. Default `None`.
    pub density_conv_fallback: Option<f64>,
    /// Optional threshold on the largest element of the density change
    /// (ORCA's `TolMaxP`): when set, an exit also needs `dp_max` below it.
    /// Default `None`: the exit tests `density_conv` and `energy_conv` only,
    /// as NWChem and PySCF do. Before 2026-12-20 the gate always required
    /// `dp_max < 10 × density_conv`; set `Some(10.0 * density_conv)` for that.
    pub density_max_conv: Option<f64>,
    /// Maximum number of DIIS history vectors. Default 8.
    pub diis_size: usize,
    /// DIIS family: `Pulay` (default, plain commutator DIIS — historical
    /// byte-identical behavior) or `Adiis`/`Ediis` (energy-based variant in the
    /// early SCF, switching to Pulay near convergence — for hard TM-dimer cases).
    pub diis_flavor: crate::diis::DiisFlavor,
    /// Commutator `err_max` crossover below which `diis_flavor` reverts to plain
    /// Pulay. Ignored when `diis_flavor == Pulay`. Default 1e-1 (PySCF/ORCA).
    pub diis_switch_thresh: f64,
    /// Finite-temperature (Fermi-Dirac) occupation smearing width σ = k_B·T in
    /// Hartree. `None` (default) = integer 0/2 aufbau occupation (unchanged).
    /// `Some(σ)` smears the frontier — a convergence aid for near-degenerate
    /// d-manifolds (TM dimers/metals). See `smearing.rs`.
    pub smearing_sigma: Option<f64>,
    /// Integral screening threshold for the integral-driven J/K builds.
    /// Default 1e-12. Left at its default and not named, the four-centre build
    /// an SCF can converge on is a full one at the tighter
    /// [`FINAL_INTEGRAL_THRESH`](crate::options::FINAL_INTEGRAL_THRESH)
    /// ([`Self::final_integral_thresh`]).
    pub integral_thresh: f64,
    /// `integral_thresh` was given by the user, who then gets that value in
    /// every build, the last included. Set by the options lowering. Default
    /// `false`; a value other than the default counts as named without it.
    pub integral_thresh_named: bool,
    /// Choose K matrix builder: direct (the default, also `None`), LinK, or
    /// COSX (seminumerical exchange, see [`crate::cosx_k`]); the frontends
    /// parse the user's spelling with
    /// [`KBuilderKind::parse`](crate::options::KBuilderKind::parse). Honoured by
    /// `solve_rhf`, `solve_uhf` AND `solve_rohf` (before 2026-09-08 only
    /// `solve_rhf` read it, so it was a silent no-op for open-shell runs).
    /// The open-shell solvers build K_α and K_β from ONE builder instance,
    /// refreshing any density-dependent state per spin. Ignored WITH A WARNING
    /// whenever density-fitted J/K is active (`df_j_aux` / `df_k_aux` name a
    /// fit), the functional uses no exact exchange,
    /// or the functional is range-separated (exchange then comes from the
    /// SR/LR density-fitted fitters).
    pub k_builder: Option<KBuilderKind>,
    /// COSX knobs (grid, overlap fit, screen); only read when
    /// `k_builder == Some(KBuilderKind::Cosx)`.
    pub cosx: crate::cosx_k::CosxConfig,
    /// Auxiliary basis for density-fitted Coulomb (RI-J). When fitted, J is
    /// built from precomputed 3-center ERIs in O(N^2 · naux) per iteration instead
    /// of contracting full 4-index ERIs. `None` and `Some(AuxBasis::Off)` are
    /// both exact four-centre J, in every solver and for every functional;
    /// [`Self::with_ks_fits`] names the fits a Kohn-Sham optimization defaults
    /// to.
    pub df_j_aux: Option<crate::options::AuxBasis>,
    /// Auxiliary basis for density-fitted exchange (RI-K); `None` and `Off` are
    /// exact, as for [`Self::df_j_aux`]. When fitted, K is
    /// built from the V^{-1/2}-dressed 3-center tensor in O(N^3 · naux) GEMMs.
    /// Should be a JK-fit basis (e.g. `def2-universal-jkfit`), not an RI/MP2-fit
    /// basis, which would introduce mHa-scale error in K.
    pub df_k_aux: Option<crate::options::AuxBasis>,
    /// Storage precision of the RI-J raw 3-index tensor (`[scf]
    /// ri_j_precision`, Python `ri_j_precision=`): `None` = the f64 tensor,
    /// for every task, functional, system size and memory budget, unless
    /// `dfj-f32` is named in `[precision] mixed_kernels`
    /// ([`resolve_ri_j_precision`](crate::df_j::resolve_ri_j_precision));
    /// `Some(F32)` f32 storage with f64 accumulation, at every size; an
    /// explicit value always wins. Ignored without
    /// RI-J. What was used is recorded in
    /// [`DfJkRoute::ri_j_precision`](crate::result::DfJkRoute::ri_j_precision),
    /// which the gradient and Hessian follow.
    pub ri_j_precision: Option<crate::df_j::RiJPrecision>,
    /// What this SCF's energy is used for: a label for the run log and the
    /// checkpoint ([`RiJTask`](crate::df_j::RiJTask)); it changes no number.
    /// The geometry and frequency drivers
    /// (`optimize_geometry*`, `harmonic_frequencies*`, `optimize_qmmm`, the
    /// CLI `task = "optimize"`/`"frequencies"`, Python `run_optimize*`,
    /// `run_frequencies`, `run_saddle`, `run_irc`) set `Geometry` through
    /// [`Self::for_geometry_task`].
    pub ri_j_task: crate::df_j::RiJTask,
    /// Storage precision of the RI-K (DF-K) dressed 3-index tensor (`[scf]
    /// ri_k_precision`, Python `ri_k_precision=`): `None` = the default
    /// ([`RiKPrecision::resolve`](crate::df_k::RiKPrecision::resolve)),
    /// `Some(F64)` the f64 tensor (K bit-identical to the square f64 tensor
    /// of the pre-2026-11-08 default), `Some(F32)` f32 storage with f64
    /// contraction. Ignored without RI-K. What was used is recorded in
    /// [`DfJkRoute::ri_k_precision`](crate::result::DfJkRoute::ri_k_precision).
    pub ri_k_precision: Option<crate::df_k::RiKPrecision>,
    /// XC functional name (None = pure HF; e.g. "LDA", "PBE", "B3LYP", "wB97X-V").
    pub xc: Option<String>,
    /// Range-separation ω override (Bohr⁻¹) for a range-separated `xc` —
    /// the optimal-tuning knob. `None` = the functional's published ω
    /// (byte-identical path). Hard error via libxc if `xc` has no `_omega`
    /// parameter (never silently ignored).
    pub xc_omega: Option<f64>,
    /// Main DFT grid spec. `None` = `AtomicGridConfig::for_functional`:
    /// `meta_gga()` (150x434) for a meta-GGA, else `production()` (75x302,
    /// `nwchem-radial` pruned, 1e-14 weight cut) on every KS path.
    pub dft_grid: Option<ferric_dft::grid::AtomicGridConfig>,
    /// NLC (VV10) grid spec. `None` = `AtomicGridConfig::default_nlc()` (flat
    /// 50x50) when XC requires VV10.
    pub nlc_grid: Option<ferric_dft::grid::AtomicGridConfig>,
    /// Level shift (Ha) applied to the virtual–virtual block of the Fock
    /// matrix in MO basis. Defaults to 0 (no shift). Used to damp oscillations
    /// in open-shell SCF (ROHF/UHF/ROKS) where DIIS plateaus near a near-
    /// degenerate transition. A shift of 0.1–0.5 Ha is typical. The shift is
    /// ramped off with `e`, the largest element of the DIIS error: RHF/RKS
    /// `level_shift · min(e / 0.1, 1)` (`closed_shell_level_shift_ramp`),
    /// UHF/UKS and ROHF/ROKS `level_shift · e / (e + 1e-3)`
    /// (`open_shell_level_shift_ramp`); `driver.rs` records why they differ.
    pub level_shift: f64,
    /// Whether a meta-GGA functional with `level_shift == 0` gets the automatic
    /// 0.5 Ha virtual-block shift (`driver::effective_level_shift`). `true` (the
    /// default) keeps that convention; `false` runs the literal `level_shift`, so
    /// an explicit `level_shift = 0` really runs unshifted. Entry points that
    /// know whether the caller wrote a `level_shift` (CLI `[scf] level_shift`,
    /// the Python `level_shift=` kwarg) set it to `false` when the caller did.
    pub meta_gga_auto_level_shift: bool,
    /// If > 0 (RHF/RKS, UHF/UKS, ROHF/ROKS): replace the DIIS step by a PCG
    /// Newton step once the DIIS error (err_max) drops below this trigger.
    /// RHF/RKS additionally requires iteration > 3 and a functional without
    /// range separation (ω = 0). Setting `1e-2` is a reasonable value for
    /// OH-doublet LDA/PBE plateaus; `[scf] soscf = true` sets 1e-3. A value
    /// of 0 disables Newton entirely (DIIS-only).
    pub newton_trigger: f64,

    /// AURORA auxiliary-curvature accelerator (arXiv:2608.07354).
    ///
    /// Disabled by default; see [`crate::aurora::AuroraConfig`]. When disabled,
    /// every SCF path behaves exactly as it did before this field existed.
    pub aurora: crate::aurora::AuroraConfig,
    /// If > 0 in ROHF/ROKS: switch from DIIS / damped-Newton to an
    /// augmented-Hessian Newton step once err_max drops below this trigger.
    /// AH handles vanishing Hessian eigenvalues that trip up PCG. A value
    /// of 0 disables AH. Both triggers can be set: PCG fires first (when
    /// err_max < newton_trigger) and AH takes over when err_max < ah_trigger
    /// (typically a tighter threshold).
    pub ah_trigger: f64,
    /// If `Some` in RHF/RKS or UHF/UKS: engage the **trust-region
    /// augmented-Hessian** (TRAH) solver once the DIIS error drops below
    /// `trah_trigger`. `None` (the default) disables TRAH entirely and every
    /// existing SCF result is bit-identical — see
    /// [`crate::trah`] for the algorithm and
    /// `tests/trah_off_is_bit_identical.rs` for the proof.
    ///
    /// # How this differs from `newton_trigger` / `ah_trigger`
    ///
    /// `newton_trigger` arms a PCG Newton step with a fixed componentwise clip
    /// at 0.2, and `ah_trigger` (ROHF/ROKS only) arms an augmented-Hessian step
    /// with the same fixed clip. Neither has a trust region: no radius adapts,
    /// no predicted-vs-actual ratio is formed, and a step that raises the
    /// energy is kept. TRAH adds exactly those three things — a level-shifted
    /// AH solve that lands ‖κ‖ ON the radius, a ρ test against the quadratic
    /// model, and rejection plus contraction when the model was wrong.
    ///
    /// TRAH takes precedence over `newton_trigger` where both would fire.
    pub trah_trigger: Option<f64>,
    /// Trust-region parameters, read only when `trah_trigger` is `Some`.
    pub trah: crate::trah::TrahConfig,
    /// If > 0 (RHF/UHF/ROHF/ROKS): activate Maximum-Overlap Method
    /// reordering after this many SCF iterations. From iter `mom_after_iter + 1`
    /// onward, the occupied MO set is picked by AO-overlap with the
    /// previous-iter accepted set (rather than by ε). Default 0 = disabled.
    /// MOM pins whatever basin DIIS holds at arming — it breaks occupied-set
    /// flip-flop, it does not steer to the ground state. Arm only after DIIS
    /// has settled (open-shell plateaus: ~5; closed-shell wanderers: 50+).
    pub mom_after_iter: usize,
    /// Which occupied set MOM compares against (see
    /// [`crate::mom::MomReference`]). `Previous` (the default) is the
    /// `mom_after_iter` rule above. `Initial` (UHF/UKS only) holds the
    /// starting occupation from the first diagonalization, PySCF's
    /// `scf.addons.mom_occ`; it requires `mom_after_iter = 0`.
    pub mom_reference: crate::mom::MomReference,
    /// UHF/UKS only: turn the β HOMO and LUMO by 0.1 rad at the start of a
    /// closed-shell (`nocc_α = nocc_β`) run so it can leave the restricted
    /// saddle. Default `true`. [`crate::uhf::solve_uhf_from_spin_densities`]
    /// clears it: a supplied density names the state to start from, so a
    /// converged closed-shell density restarts on itself instead of being
    /// pushed toward a spin-broken solution.
    pub uhf_mix_beta_frontier: bool,
    /// ROHF/ROKS only (ignored by every other solver): the F6 occupation guard
    /// in `solve_rohf` — hole-swap lock for degenerate open shells, orbital-
    /// gradient guard on convergence, and the single-swap energy witness that
    /// refuses to return a state a one-electron move can lower (see
    /// `crate::rohf_occupation`). Default `true`. Also inactive whenever
    /// `mom_after_iter > 0`. `false` restores the pre-F6 loop bit-for-bit.
    pub rohf_occupation_guard: bool,
    /// cDFT constraints. Empty (default) = ordinary SCF. Each constraint pins a
    /// fragment population (charge or spin) to a target via a Lagrange
    /// multiplier added to the Fock matrix. Consumed by `solve_cdft_uhf`.
    pub constraints: Vec<Constraint>,
    /// cDFT outer-loop convergence: stop when max_C |N_C − target_C| is below
    /// this (electrons). Default 1e-5.
    pub cdft_lambda_tol: f64,
    /// cDFT outer-loop iteration cap: the λ-Newton loop errors with
    /// `Convergence` after this many outer iterations. Default 30.
    ///
    /// # Why this is a knob and not a constant
    ///
    /// It was `let max_outer = 30usize;` inside `solve_cdft_uhf` until
    /// 2026-09-17, when the SAME test converged in a DIFFERENT number of
    /// outer iterations on two machines:
    ///
    /// ```text
    ///                          CI      this box
    ///   driver default (None)  18      16
    ///   hcore                   9      23
    ///   SAD                    >30     14    <- CI exhausted the cap
    /// ```
    ///
    /// The converged energies agree to ~1e-6 Ha, so this is not a physics
    /// difference: it is BLAS kernel dispatch (CI's runner vs this Zen4 box)
    /// perturbing the λ-Newton trajectory. Iteration counts are bit-stable
    /// within a machine (3/3 identical local runs) and NOT portable across
    /// machines, so a hardcoded cap turns a machine difference into a red
    /// build on a test that is otherwise measuring the right thing.
    ///
    /// Tests that assert "this path converges" should PIN this explicitly
    /// rather than inherit the default, so the assertion is about convergence
    /// and not about how many iterations one particular CPU happened to need.
    pub cdft_max_outer: usize,
    /// cDFT outer-loop STARTING multipliers, one per constraint. `None` (the
    /// default) starts the outer loop at λ = 0.
    ///
    /// # When a caller may want this (He₂⁺/PBE): cost, not correctness
    ///
    /// On a SYMMETRIC donor–acceptor pair λ = 0 is the delocalized state
    /// (N = 1.5 on either He) while the root is at λ ≈ 1.6–2.5, and the Newton
    /// step is clamped to 1 per outer iteration, so λ = 0 costs 11–21 outer
    /// iterations where a start near the root costs 3–4. Measured on the six
    /// He₂⁺ diabats of `tests/validation_cdft_et.rs`
    /// (`he2_plus_diabats_converge_from_lambda_zero`), BOTH starts reach the
    /// same root, to ≤ 3.5e-10 in λ and ≤ 1.6e-10 Ha in E. Supplying a start
    /// (a previous geometry's λ, or a reference value) buys iterations, and on
    /// a system with several constrained solutions it also selects which branch
    /// the solve begins on. Either way the result is the root of c(λ) = 0 to
    /// `cdft_lambda_tol`.
    ///
    /// A λ = 0 start does need the outer budget to reach the root: the default
    /// `cdft_max_outer` of 30 covers every measured He₂⁺ point (deepest 21),
    /// but a caller who lowers it below the distance to the root divided by the
    /// step clamp will see a bare "did not converge" from a loop that was on a
    /// monotone trajectory.
    ///
    /// Length must equal `constraints.len()` and every entry must be finite
    /// (an error otherwise). A `CdftSeed` with explicit multipliers takes
    /// precedence over this value.
    pub cdft_lambda_init: Option<Vec<f64>>,
    /// cDFT **state selection**: after the λ-Newton loop converges, check the
    /// λ-augmented orbital Hessian and, if the constrained solution is a
    /// SADDLE, follow the downhill eigenvector and re-converge the whole λ
    /// loop from there — keeping the lower-energy solution. Default `true`.
    ///
    /// # Why this defaults ON, unlike `check_stability`
    ///
    /// Without it the constrained solve returns WHICHEVER solution the hcore
    /// guess happens to fall into, and on HeNe⁺/def2-SVP at the integer Becke
    /// target that is a saddle 0.667 eV ABOVE another solution satisfying the
    /// SAME constraint to 8e-8 electrons (measured across six independent
    /// guesses in `tests/cdft_state_selection.rs`). That is not a diagnostic —
    /// it is a wrong answer, and a diabat energy is the whole output of a cDFT
    /// run. `check_stability` can default off because it only reports; this
    /// changes which state is returned, so leaving it off would mean shipping
    /// the known-wrong one by default.
    ///
    /// Setting it `false` restores the previous behavior EXACTLY (the descent
    /// block is skipped entirely, not merely made a no-op) — pinned by
    /// `descent_off_reproduces_the_old_saddle` in `tests/cdft_state_selection.rs`.
    ///
    /// Cost: one λ-augmented Davidson per converged constrained solve, plus one
    /// extra full λ-Newton solve per descent actually taken. On a STABLE or
    /// MARGINAL solution the descent is not taken and only the eigensolve is
    /// paid.
    pub cdft_stability_descent: bool,
    /// UNCONSTRAINED **state selection**: after a UHF solve — or, since
    /// 2026-09-30, a closed-shell RHF/RKS `solve_rhf` — converges, check the
    /// orbital Hessian and, if the solution is a SADDLE, follow the downhill
    /// eigenvector and re-converge from there — keeping the lower-energy
    /// solution. Default **`false`**. For RHF the check is the internal
    /// (singlet) one; RHF→UHF symmetry breaking is never followed. See
    /// `rhf_stability_descent` in rhf.rs.
    ///
    /// # Why this defaults OFF, unlike `cdft_stability_descent`
    ///
    /// The two knobs look alike and the defaults differ deliberately.
    ///
    /// `cdft_stability_descent` defaults ON because a cDFT diabat energy is the
    /// entire output of that run, the pre-fix answer was known-wrong on the
    /// lane's own system, and cDFT is a narrow, opt-in code path — nothing else
    /// in the repo pays for it.
    ///
    /// This knob is different on both counts. `solve_uhf` is on the hot path of
    /// every open-shell energy, gradient, geometry step, MP2/CC/RPA reference
    /// and free-atom SAD solve in the workspace, and a geometry optimization or
    /// a frequency job runs it hundreds of times. The descent costs a Davidson
    /// eigensolve on EVERY converged solve — paid even when the answer is
    /// already right, which after the guess fix it is on 5 of the 6 measured
    /// systems — plus a full re-converge whenever a saddle is found.
    ///
    /// The measured case for defaulting it OFF: the GUESS fix in the same
    /// commit (`uhf_guess_mos`) already moves 3-of-6-wrong to 1-of-6-wrong, and
    /// the two systems it repairs (HeNe⁺ at def2-SVP and 6-31G) land on the
    /// external reference to ~1e-10 Ha and report STABLE. The one residue,
    /// N₂⁺/6-31G, is a system PySCF 2.13.0 ALSO gets wrong from its own default
    /// guess and only fixes by running its own `stability()` — i.e. it is a
    /// known-hard case where the reference implementation likewise requires an
    /// explicit, opt-in step. Making every SCF in the repo pay a Davidson to
    /// auto-repair that class is a worse trade than telling the caller the knob
    /// exists.
    ///
    /// **What makes OFF safe is that the default is no longer silent.** With
    /// `check_stability` set, an unstable solution already prints an explicit
    /// UNSTABLE warning naming the remedy, and `ScfResult::stability` carries
    /// the verdict for a caller to branch on. A user who wants the repair
    /// applied automatically sets this to `true`; a user who does not is not
    /// left believing a saddle is a minimum.
    ///
    /// Setting it `true` costs one Davidson per converged solve plus one extra
    /// full SCF per descent actually taken.
    pub scf_stability_descent: bool,
    /// Fractional (ensemble) occupation of a degenerate frontier shell. When
    /// `true` (UHF/UKS only), if the per-spin HOMO sits inside a group of
    /// near-degenerate orbitals that straddle the occupation boundary, the
    /// integer occupation is spread *equally* over that group (e.g. a ³P atom's
    /// 2 p-electrons → 2/3 in each of px/py/pz). This restores the spherical
    /// symmetry that otherwise makes the GGA XC potential orientation-dependent
    /// and the SCF oscillate forever (free O/S/Si atoms never converge with
    /// integer occupation + PBE). Default `false` — opt-in; integer-occupation
    /// paths are unchanged.
    pub fractional_occ: bool,
    /// Hard ceiling (bytes) for the resident 3-index footprint in DfJ/DfK. When
    /// the dense `(naux,nao,nao)` tensor would exceed this, the source spills
    /// aux-blocks to disk instead of allocating in core. `0` = unset → resolved
    /// via [`resolve_three_index_budget`](super::resolve_three_index_budget) (this value, when non-zero, OVERRIDES
    /// the `FERRIC_MEM_BUDGET_GB` / `FERRIC_OOC_BUDGET_GB` env vars; env fills in
    /// only when this is 0; then auto-detect 0.8×RAM; then a 2 GiB fallback).
    pub three_index_budget_bytes: usize,
    /// Where this SCF keeps its raw RI-J/K tensors. `None`: the process's
    /// policy (`[scf] jk_storage`, `FERRIC_JK_STORAGE`). Read through
    /// [`RhfConfig::storage`].
    pub jk_storage: Option<ferric_integrals::three_index_source::JkStorage>,
    /// Optional externally-supplied initial density matrix. When `Some(d)`, the
    /// SCF loop uses this density as the starting point instead of computing an
    /// hcore or SAD guess internally. Shape must match `(nbasis, nbasis)`. The
    /// primary use-case is a SAD guess built by `guess::sad_guess(...)`.
    pub init_guess_density: Option<Array2<f64>>,
    /// Secondary-basis ("BASIS2") guess, after Q-Chem's `BASIS2` /
    /// `BASISPROJTYPE`: converge the same SCF in this basis first, project
    /// the result into the target basis and start from it (see
    /// [`crate::basis2`]). Honoured by RHF/RKS, UHF/UKS and ROHF/ROKS; refused
    /// by the injected (periodic) and point-group-blocked entry points. An
    /// explicit `init_guess_density` or caller-supplied initial MOs take
    /// precedence, as they do over `use_sad_guess`, which with this set picks
    /// only the SECONDARY solve's starting point. `None` (the default) is
    /// bit-identical to a build without this field. A secondary SCF that does
    /// not converge never fails the solve: the target starts from its default
    /// guess and [`crate::basis2::GuessBasisReport::converged`] is `false`.
    pub guess_basis: Option<crate::basis2::GuessBasis>,
    /// When `true` (the default) and no `init_guess_density` is supplied, the SCF
    /// starts from the MINAO-style superposed-atomic-density guess
    /// (`guess::minao_projection_guess`, the config string `"sad"` is an alias of
    /// it), falling back to the hcore guess if it fails. It cures the heavy-atom
    /// RHF divergence class (COSe/C2H3Br) that hcore triggers. Set `false` to
    /// force the bare hcore guess — used internally by `sad_guess` for its
    /// free-atom solves to break the recursion. The field name predates the switch
    /// from the free-atom-SCF `sad_guess` to MINAO.
    pub use_sad_guess: bool,
    /// If `Some(n)`: abort early when the running minimum of `err_max` over the
    /// last `n` iters has not dropped below 0.9× its value over the previous `n`
    /// iters (gradient stopped falling) AND err_max is still above the 1e-4
    /// plateau floor. `None` (default) disables stall detection. Used by the
    /// convergence ladder to advance a stuck rung in ~n iters instead of max_iter.
    pub stall_window: Option<usize>,
    /// If `Some(f)`: abort early when the energy rises by more than `f` Ha for 3
    /// consecutive iterations (actively diverging, not just noisy). `None`
    /// (default) disables divergence detection.
    pub divergence_tol: Option<f64>,
    /// Fixed classical external potential (point charges + uniform field).
    /// `None` (default) = no external potential; folded into `hcore` once
    /// before the SCF loop, orthogonal to cDFT's per-iteration Fock hook.
    pub external_potential: Option<ferric_core::external_potential::ExternalPotential>,
    /// COSMO implicit-solvent configuration. `None` (default) = no solvent;
    /// the SCF loop is then byte-for-byte identical to a build with no COSMO
    /// support at all. Unlike `external_potential` (folded into `hcore`
    /// ONCE before the loop), COSMO's reaction-field potential depends on
    /// the density and is recomputed EVERY iteration (see `crate::cosmo`).
    pub cosmo: Option<crate::cosmo::CosmoConfig>,
    /// IEF-PCM implicit-solvent configuration. `None` (default) = vacuum
    /// (no solvent); this MUST be byte-identical to a plain vacuum
    /// calculation (see `pcm_none_matches_vacuum_*` regression tests).
    /// Unlike `external_potential` (fixed, folded into `hcore` once before
    /// the loop), PCM's apparent surface charge depends self-consistently
    /// on the solute density, so the reaction-field operator is rebuilt
    /// from the CURRENT density every SCF iteration (see the `pcm_ctx`
    /// handling in `solve_rhf`) and the outer SCF/DIIS loop carries the
    /// overall q-vs-D fixed point, the same pattern PySCF/Psi4 use.
    /// Mutually usable alongside `cosmo` (both are independent implicit-
    /// solvent models); using both simultaneously is not validated and not
    /// currently prevented at the type level — callers should pick one.
    pub pcm: Option<ferric_pcm::PcmConfig>,
    /// Thole-damped polarizable-embedding sites (induced point dipoles).
    /// `None` (default) = no polarizable sites; this MUST be byte-identical
    /// to a build with no polarizable-embedding support at all (see
    /// `polarizable_none_is_bit_identical_to_plain_scf` in
    /// `tests/qmmm_polarizable.rs`). Like COSMO/PCM (and unlike
    /// `external_potential`, folded into `hcore` once before the loop), the
    /// induced dipoles depend self-consistently on the density and are
    /// re-solved from the CURRENT density every SCF iteration inside
    /// `crate::driver::solvent_terms` — see `crate::polarizable` for the
    /// full model.
    pub polarizable: Option<crate::polarizable::PolarizableSites>,
    /// When `true`, print one line per SCF iteration to stdout (iteration
    /// number, energy, ΔE, and the same dp_rms/dp_max/err_max quantities
    /// `scf_converged` already gates on) — live progress for a user watching
    /// a long-running job (DF-B3LYP on a medium molecule, or under MPI).
    /// Default `false`: byte-identical to today's silent-until-done output.
    /// Distinct from the pre-existing `FERRIC_SCF_TRACE`/`FERRIC_ROHF_TRACE`
    /// env-only debug toggles (`scf_trace()`/`rohf_trace()`), which print
    /// additional internal diagnostics to stderr and are unaffected by this
    /// field. Under MPI, only rank 0 prints (see `ctx.is_root()` at the print
    /// site) so ranks > 0 never duplicate the trace.
    pub verbose: bool,
    /// Opt-in post-convergence **internal stability analysis**: after the SCF
    /// converges, take the lowest eigenvalue of the electronic orbital Hessian
    /// and report whether the solution is a minimum or a SADDLE POINT (see
    /// [`crate::stability`]). Default `false` — it costs a Davidson eigensolve
    /// whose every matvec is a J/K build, and with it off nothing is
    /// constructed at all, so the SCF path is bit-identical to a build with no
    /// stability support (regression-guarded by
    /// `stability_off_is_bit_identical_*` in `tests/scf_stability_wiring.rs`).
    ///
    /// The verdict lands on [`crate::result::ScfResult::stability`] as
    /// `Some(..)`; `None` there means "not checked", never "checked and
    /// stable". An instability is DIAGNOSTIC: it warns on stderr and never
    /// makes the SCF return `Err`, because a deliberately-unstable state (a
    /// cDFT diabat, a MOM excited state) is a legitimate thing to compute.
    ///
    /// Honoured by `solve_rhf`/`solve_rks` (RHF-internal, singlet channel) and
    /// `solve_uhf`/`solve_uks` (UHF-internal, independent α/β rotations). On an
    /// RHF (not KS) reference it also runs the external RHF→UHF (triplet)
    /// analysis into [`crate::result::ScfResult::stability_external`].
    /// `solve_rohf`/`solve_roks` SKIP it with a printed reason — the Roothaan
    /// Hessian is a third operator, and analysing a UHF or RHF one there would
    /// be a wrong-operator verdict. VV10 functionals are likewise skipped with
    /// a reason (see [`crate::stability::ks_reference_is_analysable`]).
    pub check_stability: bool,
    /// Iteration and subspace limits of every stability eigensolve this
    /// config asks for: [`Self::check_stability`], the SCF descent and the
    /// cDFT one. A solve that reaches them is extended once
    /// ([`crate::stability::davidson_lowest_confirmed`]) before its verdict is
    /// INDETERMINATE.
    pub stability_limits: crate::stability::StabilityLimits,
    /// Opt-in point-group symmetry blocking (closed-shell RHF, UHF and ROHF;
    /// no Kohn-Sham). `false`
    /// (default) is bit-identical to a build without symmetry support. `true`
    /// detects the highest Abelian subgroup, runs the SCF in its symmetry
    /// frame, diagonalizes the Fock matrix per irrep and fills orbitals by
    /// aufbau across irreps (or per [`irrep_nelec`](Self::irrep_nelec)). A C1
    /// molecule runs untouched. Use [`crate::symmetric::solve_rhf_symmetric`],
    /// [`crate::symmetric_open::solve_uhf_symmetric`] or
    /// [`crate::symmetric_open::solve_rohf_symmetric`] (`solve_rhf`, `solve_uhf`
    /// and `solve_rohf` refuse it); see [`crate::symmetric`] for the contract
    /// (entry point, frame, refused features).
    pub symmetry: bool,
    /// Electrons per irrep, e.g. `[("A1", 8), ("B2", 2), ("B1", 0)]`, used only
    /// with [`symmetry`](Self::symmetry) by `solve_rhf_symmetric` (the open-shell
    /// entry points take `(n_alpha, n_beta)` per irrep as an argument and refuse
    /// this field). Each count must be even. Listed irreps
    /// hold exactly that many electrons (lowest orbitals of the irrep); unlisted
    /// irreps share the remaining electrons by aufbau. `None` = plain aufbau.
    pub irrep_nelec: Option<Vec<(String, usize)>>,
    /// Which screening bound to build for the LinK-specific pair list when
    /// `k_builder == Some(KBuilderKind::Link)`. Default
    /// [`crate::screening::ScreeningKind::Schwarz`] — byte-identical to every
    /// pre-CSB build. `Csb` selects [`crate::screening::CsbBounds`], the
    /// RIGOROUS `min{Q_µν Q_λσ, M_µλ M_νσ, M_µσ M_νλ}` bound of Thompson &
    /// Ochsenfeld, JCP 147, 144101 (2017), Eq. (8). Because CSB is a genuine
    /// upper bound (unlike the CSAM family of Eqs. (9)/(11)/(12) in the same
    /// paper), selecting it trades a slightly larger setup cost for a tighter
    /// screen — it is NOT an accuracy tradeoff and cannot discard a quartet
    /// carrying real weight.
    ///
    /// `Csam` selects [`crate::screening::CsamBounds`]' formula, Eqs.
    /// (9)/(11)/(12) of the same paper — a tighter but **NON-RIGOROUS**
    /// estimate that CAN underestimate the true integral and therefore discard
    /// quartets carrying real weight (see that type's doc, and
    /// `ferric_integrals::csam`'s module header, for the citation and the
    /// measured violation). Its error is controlled by `integral_thresh`, so
    /// selecting it trades accuracy for speed rather than tightening a bound
    /// for free. Short-range (`erfc`) operators are refused under `Csam` with a
    /// typed error naming `screening = "csb"`.
    ///
    /// SCOPE OF THIS FIELD: read ONLY at the `link_schwarz_opt` construction
    /// site in [`solve_rhf`](super::solve_rhf) (i.e. only when `k_builder == Some(KBuilderKind::Link)`), where it
    /// selects whether the FRESH LinK table gets an `M` or `X` table. It does
    /// NOT by itself affect the dense direct `build_jk`/`DirectJ`/`DirectK`/
    /// `DirectJK` path (the default, `k_builder` unset), nor
    /// `solve_uhf`/`solve_rohf` — all of those take their bound from the
    /// CALLER-supplied `bounds: &SchwarzBounds` parameter, fixed before this
    /// function is entered.
    ///
    /// Those paths are NOT stuck on plain Schwarz, though: they pick the
    /// refinement up from the `bounds` VALUE, via
    /// [`crate::screening::SchwarzBounds::csb_m`] /
    /// [`crate::screening::SchwarzBounds::csam_x`] —
    /// `quartet_scatter::scatter_bra_pair` consults them directly, and
    /// `solve_uhf`/`solve_rohf` wrap `bounds` in
    /// [`crate::screening::LinkBound::SchwarzRef`] before handing it to LinK.
    /// Build that value with
    /// `SchwarzBounds::compute_for_screening(op, prep, kind)` rather than plain
    /// `compute` to opt those paths in.
    ///
    /// `ferric-cli` resolves `[scf] screening` ONCE and uses the same resolved
    /// `ScreeningKind` for both mechanisms, so they never disagree there. A
    /// caller that builds `bounds` via plain `compute` and sets `Csb`/`Csam`
    /// only here gets that refinement on closed-shell LinK alone — legal, just
    /// unusual.
    pub screening: crate::screening::ScreeningKind,
    /// `[scf] rsh_sr_exchange`: how a range-separated functional's
    /// SHORT-range (erfc) exchange is built. `Fitted` (the default) keeps the
    /// SR/LR density-fitted pair. `Link` builds the SR part exactly with LinK
    /// every iteration, screened by `screening` (`Csb` sees the bra-ket
    /// distance, which is where erfc exchange gets sparse), and keeps only the
    /// long-range (erf) part fitted. Ignored at omega = 0. Closed-shell RKS
    /// only: open-shell solvers, stability analysis and the response-based
    /// paths (CPHF, Hessians) refuse it; the analytic gradient differentiates
    /// the same mixed energy.
    pub rsh_sr_exchange: crate::fock_assembly::RshSrExchange,
    /// `[scf] rsh_lr_exchange`: how a range-separated functional's
    /// LONG-range (erf) exchange is built every iteration. `Fitted` (the
    /// default) is the erf RI-K fitter; `Cosx` is seminumerical exchange on
    /// the erf kernel on the SCF grid of [`RhfConfig::cosx`], and no erf
    /// three-index tensor is built. Ignored at omega = 0. Closed-shell RKS
    /// energies only (see [`crate::rsh_lr`]).
    pub rsh_lr_exchange: crate::rsh_lr::RshLrExchange,
    /// `[scf] rsh_lr_anchor`: the anchored exact long-range correction
    /// ([`crate::rsh_lr`]): exact erf LinK at an anchor density and at the
    /// converged density, `rsh_lr_exchange` in between. `None` (the default)
    /// builds the long-range exchange with `rsh_lr_exchange` alone. Ignored
    /// at omega = 0. Closed-shell RKS energies only.
    pub rsh_lr_anchor: Option<crate::rsh_lr::RshLrAnchor>,
    /// `[scf] rsh_sr_ace`: the refresh interval `k` of the short-range
    /// exchange's adaptively compressed operator ([`crate::rsh_sr_ace`]):
    /// with `rsh_sr_exchange = "link"`, an exact erfc LinK build once every
    /// `k` Fock builds and a frozen low-rank operator in between, with the
    /// exact Fock matrix re-checked at the converged gate. `None` (the
    /// default) builds the short range exactly every iteration. Needs a
    /// range-separated functional; closed-shell RKS energies only.
    pub rsh_sr_ace: Option<usize>,
    /// Internal: the slot through which this config's SCF hands its raw RI-JK
    /// tensor to the gradient that follows it ([`crate::raw_handoff`]).
    /// Installed by the drivers that run an SCF and then its gradient
    /// ([`crate::raw_handoff::with_fresh_handoff`]); `None` (the default)
    /// keeps nothing.
    #[doc(hidden)]
    pub raw_handoff: Option<crate::raw_handoff::RawHandoff>,
    /// `[scf] eri`: how the exact four-centre route builds J and K
    /// ([`crate::incore_jk::EriMode`]). The default `Auto` holds the AO ERIs
    /// in memory when they fit a quarter of the budget; `Direct` is the
    /// integral-direct path; RI, LinK, COSX and range-separated routes ignore
    /// it.
    pub eri: crate::incore_jk::EriMode,
    /// Internal: what the last SCF on this config (or a clone) served J/K
    /// from, for the certificate. Written by the solver.
    #[doc(hidden)]
    pub eri_route: crate::incore_jk::EriRouteRecord,
    /// The internal contraction rotation of generally contracted shells
    /// (cc-pVXZ) in the exact four-centre J/K builds
    /// ([`crate::direct_jk::GcRotate`]; `crate::direct_jk::gc_rotation`):
    /// the SCF's, and, through the request the SCF records on its bounds,
    /// the Newton, stability, response and gradient builds that follow.
    /// `None` (the default) leaves it to `FERRIC_GC_ROTATE`, then `auto`.
    /// Changes energies at the screening-noise level (~1e-11 Ha), not
    /// bitwise; `Off` is the unrotated builder.
    pub gc_rotation: Option<crate::direct_jk::GcRotate>,
    /// `[scf] ri_k_local`: turns on the pair-major RI-K local route
    /// ([`crate::df_pair::local`]) with this tolerance in Hartree, a rigorous
    /// per-build bound on the exchange-energy error of K against the dense
    /// route; a range-separated functional's two halves share it. `None` (the default) leaves it to `FERRIC_RI_K_LOCAL`, then off.
    pub ri_k_local: Option<f64>,
    /// `[scf] ri_k_local_aux`: with [`ri_k_local`](Self::ri_k_local) set, fit
    /// each group of density vectors with nearby auxiliary functions only
    /// ([`crate::df_k_nearby`]), at the same tolerance, whatever the
    /// molecule's size. `None` (the default) leaves it to
    /// `FERRIC_RI_K_LOCAL_AUX`, then off; `Some(false)` is off whatever the
    /// variable holds.
    pub ri_k_local_aux: Option<bool>,
    /// How the direct four-centre J/K builds digest each quartet block
    /// ([`crate::quartet_scatter::JkDigest`]): the SCF's, and, through the
    /// record the SCF leaves on its bounds, the Newton, stability and
    /// response builds that follow. `None` (the default) leaves it to
    /// `FERRIC_JK_DIGEST`, then `pair`. `Legacy` is the 8-fold scatter of
    /// earlier releases bit for bit; `Pair` moves energies by about 1e-12 Ha.
    pub jk_digest: Option<crate::quartet_scatter::JkDigest>,
    /// The shared-primitive kernel of the rotated direct J/K walk
    /// ([`crate::direct_jk::GcKernel`]; `crate::direct_jk::gc_kernel`):
    /// `(ss|ss)` and `(ss|sp)` quartets of generally contracted groups from
    /// one pass over their union primitives. Only the SCF's own `DirectJK`
    /// builds (closed and open shell, full and incremental) use it; the
    /// record the SCF leaves on its bounds reaches the Newton, stability and
    /// response builds that follow, but those run `build_jk_with_pool`,
    /// which stays on libint. `None` (the default) leaves it to
    /// `FERRIC_GC_KERNEL`, then `auto`. Effective only where the rotated walk
    /// runs with the pair digest; `Off` is that walk bit for bit, `Auto`
    /// moves energies by about 1e-12 Ha.
    pub gc_kernel: Option<crate::direct_jk::GcKernel>,
    /// `[scf] relativistic`: the relativistic core Hamiltonian
    /// ([`crate::x2c::Relativistic`]), built once before the loop in place of
    /// `T + V` (see [`crate::x2c::reference_hcore`]). `None` (default) is the
    /// nonrelativistic Hamiltonian, byte-identical to a build without the
    /// option. Analytic gradients, Hessians and Z-vector response refuse it,
    /// as do ECP atoms and periodic (injected) solves.
    pub relativistic: Option<crate::x2c::Relativistic>,
}

impl Default for RhfConfig {
    fn default() -> Self {
        Self {
            // Convergence gate = ΔP primary + ΔE loose sanity (see scf_converged),
            // NOT the DIIS commutator. `density_conv` is the TIGHT threshold on
            // dp_rms (ORCA TolRMSP): the density genuinely drains here (MEASURED
            // ~1e-9 at aTZ). `energy_conv` is a LOOSE "not still descending"
            // bound on |ΔE| — deliberately 1e-3, far above the ~2e-5 DF energy
            // noise floor, because ΔE (like the commutator) floors with naux and
            // a tight ΔE is unreachable. ΔP does the real work.
            //
            // History: (1e-10, 1e-8) once guarded an H2O+ UHF false convergence
            // (a *gradient*-gated accept of a state 85 mHa high). ΔP is a stronger
            // wrong-basin signal than that gradient — regression-guarded by the
            // h2o_plus_* UHF tests, which pass under this gate.
            max_iter: crate::options::DEFAULT_SCF_MAX_ITER,
            energy_conv: crate::options::DEFAULT_SCF_ENERGY_CONV,
            density_conv: crate::options::DEFAULT_SCF_DENSITY_CONV,
            density_conv_fallback: None,
            density_max_conv: None,
            diis_size: crate::options::DEFAULT_DIIS_SIZE,
            diis_flavor: crate::diis::DiisFlavor::Pulay,
            diis_switch_thresh: 1e-1,
            smearing_sigma: None,
            integral_thresh: crate::options::DEFAULT_INTEGRAL_THRESH,
            integral_thresh_named: false,
            k_builder: None,
            cosx: crate::cosx_k::CosxConfig::default(),
            df_j_aux: None,
            df_k_aux: None,
            ri_j_precision: None,
            ri_j_task: crate::df_j::RiJTask::Energy,
            ri_k_precision: None,
            xc: None,
            xc_omega: None,
            dft_grid: None,
            nlc_grid: None,
            level_shift: 0.0,
            meta_gga_auto_level_shift: true,
            newton_trigger: 0.0,
            aurora: crate::aurora::AuroraConfig::default(),
            ah_trigger: 0.0,
            trah_trigger: None,
            trah: crate::trah::TrahConfig::default(),
            mom_after_iter: 0,
            mom_reference: crate::mom::MomReference::Previous,
            uhf_mix_beta_frontier: true,
            rohf_occupation_guard: true,
            constraints: Vec::new(),
            cdft_lambda_tol: 1e-5,
            cdft_max_outer: 30,
            cdft_lambda_init: None,
            cdft_stability_descent: true,
            scf_stability_descent: false,
            fractional_occ: false,
            // 0 = "unset" → resolve_three_index_budget auto-detects (0.8×RAM).
            three_index_budget_bytes: 0,
            jk_storage: None,
            init_guess_density: None,
            guess_basis: None,
            use_sad_guess: true,
            stall_window: None,
            divergence_tol: None,
            external_potential: None,
            cosmo: None,
            pcm: None,
            polarizable: None,
            verbose: false,
            check_stability: false,
            stability_limits: Default::default(),
            symmetry: false,
            irrep_nelec: None,
            screening: crate::screening::ScreeningKind::default(),
            rsh_sr_exchange: Default::default(),
            rsh_lr_exchange: Default::default(),
            rsh_lr_anchor: None,
            rsh_sr_ace: None,
            raw_handoff: None,
            eri: crate::incore_jk::EriMode::Auto,
            eri_route: Default::default(),
            gc_rotation: None,
            ri_k_local: None,
            ri_k_local_aux: None,
            jk_digest: None,
            gc_kernel: None,
            relativistic: None,
        }
    }
}

impl RhfConfig {
    /// Whether the occupation is picked by maximum overlap (MOM): armed by
    /// `mom_after_iter > 0`, or from the start by
    /// [`MomReference::Initial`](crate::mom::MomReference::Initial).
    pub fn mom_enabled(&self) -> bool {
        self.mom_after_iter > 0 || self.mom_reference == crate::mom::MomReference::Initial
    }

    /// The RI-J storage precision this config's SCF requests on `site`, and
    /// why ([`resolve_ri_j_precision`](crate::df_j::resolve_ri_j_precision)).
    pub fn resolved_ri_j_precision(
        &self,
        site: ferric_core::gpu::DeviceSite,
    ) -> crate::df_j::ResolvedRiJPrecision {
        crate::df_j::resolve_ri_j_precision(self.ri_j_precision, site)
    }

    /// This config marked as a geometry/frequency task
    /// ([`RiJTask::Geometry`](crate::df_j::RiJTask)): an unset
    /// `ri_j_precision` then resolves to f64, an explicit one is kept. The
    /// one call every geometry driver makes on the config it was handed.
    pub fn for_geometry_task(&self) -> Self {
        Self {
            ri_j_task: crate::df_j::RiJTask::Geometry,
            ..self.clone()
        }
    }

    /// The SCF density threshold of [`RhfConfig::gradient_reference`].
    pub const GRADIENT_REFERENCE_DENSITY_CONV: f64 = 1e-9;

    /// The reference SCF of a gradient (finite-difference or analytic) or a
    /// geometry task's certificate: the defaults with `density_conv` at
    /// [`Self::GRADIENT_REFERENCE_DENSITY_CONV`] (the reachable tight signal
    /// under the ΔP gate; `energy_conv` stays at its loose default, since a
    /// tight one floors under DF noise and would hang at `max_iter`, see
    /// `scf_converged`) and `external_potential` (an embedding field, or
    /// `None`).
    ///
    /// It leaves [`Self::ri_j_task`] at `Energy`: a geometry driver adds
    /// [`Self::for_geometry_task`] itself.
    pub fn gradient_reference(
        external_potential: Option<ferric_core::external_potential::ExternalPotential>,
    ) -> Self {
        Self {
            density_conv: Self::GRADIENT_REFERENCE_DENSITY_CONV,
            external_potential,
            ..Self::default()
        }
    }

    /// The SCF of the periodic (Gamma-point) solvers: the core-Hamiltonian
    /// guess (`use_sad_guess = false`), `density_conv` and `max_iter`, every
    /// other field at its default.
    pub fn periodic(density_conv: f64, max_iter: usize) -> Self {
        Self {
            use_sad_guess: false,
            density_conv,
            max_iter,
            ..Self::default()
        }
    }

    // The `with_*` setters each write exactly one field (`with_stability`
    // the pair it names) and nothing else; `construction_oracle` checks that
    // one setter at a time.

    /// Set [`ri_k_local`](Self::ri_k_local).
    #[must_use]
    pub fn with_ri_k_local(mut self, tol: f64) -> Self {
        self.ri_k_local = Some(tol);
        self
    }

    /// The screening threshold of the four-centre builds whose J and K a
    /// result keeps: the user's `integral_thresh` when one was named, else
    /// [`FINAL_INTEGRAL_THRESH`](crate::options::FINAL_INTEGRAL_THRESH).
    pub fn final_integral_thresh(&self) -> f64 {
        if self.integral_thresh_named
            || self.integral_thresh != crate::options::DEFAULT_INTEGRAL_THRESH
        {
            self.integral_thresh
        } else {
            crate::options::FINAL_INTEGRAL_THRESH
        }
    }

    /// The threshold of one SCF iteration's four-centre build: the final one
    /// when the SCF can converge on it (`last`), else `integral_thresh`.
    pub(crate) fn build_thresh(&self, last: bool) -> f64 {
        if last {
            self.final_integral_thresh()
        } else {
            self.integral_thresh
        }
    }

    /// Whether the run is set to build response K (Newton, augmented-Hessian or
    /// TRAH steps, a stability check or descent) on the SCF's exchange builder.
    pub fn builds_response_k(&self) -> bool {
        self.newton_trigger > 0.0
            || self.ah_trigger > 0.0
            || self.trah_trigger.is_some()
            || self.scf_stability_descent
            || self.check_stability
    }

    /// Set [`ri_k_local_aux`](Self::ri_k_local_aux).
    #[must_use]
    pub fn with_ri_k_local_aux(mut self, on: bool) -> Self {
        self.ri_k_local_aux = Some(on);
        self
    }

    /// Set [`gc_rotation`](Self::gc_rotation).
    #[must_use]
    pub fn with_gc_rotation(mut self, mode: crate::direct_jk::GcRotate) -> Self {
        self.gc_rotation = Some(mode);
        self
    }

    /// Set the maximum number of SCF iterations.
    #[must_use]
    pub fn with_max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }
    /// Set the density convergence threshold (dp_rms).
    #[must_use]
    pub fn with_density_conv(mut self, thresh: f64) -> Self {
        self.set_density_conv(thresh);
        self
    }
    /// Set the energy convergence threshold (|ΔE|, Ha).
    #[must_use]
    pub fn with_energy_conv(mut self, thresh: f64) -> Self {
        self.energy_conv = thresh;
        self
    }
    /// Set the XC functional (e.g. "PBE", "B3LYP", "wB97X-V").
    #[must_use]
    pub fn with_xc(mut self, xc: impl Into<String>) -> Self {
        self.xc = Some(xc.into());
        self
    }
    /// Set the virtual-block level shift (Ha) for convergence damping.
    ///
    /// Only [`Self::level_shift`]: [`Self::meta_gga_auto_level_shift`] keeps
    /// its value, so on the defaults `with_level_shift(0.0)` still gives a
    /// meta-GGA the automatic 0.5 Ha shift. The options lowering differs:
    /// [`ScfOptions::level_shift`](crate::options::ScfOptions::level_shift)
    /// also clears `meta_gga_auto_level_shift`, so an explicit 0 runs
    /// unshifted. A frontend lowering a user's `level_shift` should go
    /// through `ScfOptions`; this setter is the literal field write.
    #[must_use]
    pub fn with_level_shift(mut self, shift: f64) -> Self {
        self.level_shift = shift;
        self
    }
    /// Set the K-matrix builder strategy.
    #[must_use]
    pub fn with_k_builder(mut self, builder: KBuilderKind) -> Self {
        self.k_builder = Some(builder);
        self
    }
    /// Set the COSX knobs (only read when the builder is
    /// [`KBuilderKind::Cosx`]).
    #[must_use]
    pub fn with_cosx(mut self, cosx: crate::cosx_k::CosxConfig) -> Self {
        self.cosx = cosx;
        self
    }
    /// Set the RI-J storage precision ([`Self::ri_j_precision`]).
    #[must_use]
    pub fn with_ri_j_precision(mut self, precision: crate::df_j::RiJPrecision) -> Self {
        self.ri_j_precision = Some(precision);
        self
    }
    /// Set an explicit main Kohn-Sham grid ([`Self::dft_grid`]).
    #[must_use]
    pub fn with_dft_grid(mut self, grid: ferric_dft::grid::AtomicGridConfig) -> Self {
        self.dft_grid = Some(grid);
        self
    }
    /// Set the auxiliary basis for density-fitted Coulomb (RI-J).
    #[must_use]
    pub fn with_df_j_aux(mut self, aux: crate::options::AuxBasis) -> Self {
        self.df_j_aux = Some(aux);
        self
    }
    /// Set the auxiliary basis for density-fitted exchange (RI-K).
    #[must_use]
    pub fn with_df_k_aux(mut self, aux: crate::options::AuxBasis) -> Self {
        self.df_k_aux = Some(aux);
        self
    }
    /// The J and K fits a Kohn-Sham optimization of this config defaults to,
    /// where they are unset (`def2-universal-jkfit`; K only without a named
    /// `k_builder`, so set that first). Hartree-Fock is unchanged: it defaults
    /// to exact J and K for every task.
    ///
    /// ```
    /// use ferric_scf::rhf::RhfConfig;
    /// let cfg = RhfConfig::default().with_xc("PBE0");
    /// assert!(cfg.df_j_aux.is_none()); // exact
    /// assert!(cfg.with_ks_fits().df_j_aux.unwrap().fit().is_some());
    /// ```
    #[must_use]
    pub fn with_ks_fits(mut self) -> Self {
        use crate::scf_jk::defaults::{omitted_jk, ReferenceClass};
        let reference = ReferenceClass::of_functional(self.xc.as_deref());
        omitted_jk(reference, crate::df_j::RiJTask::Geometry, "", None)
            .fill(&mut self)
            .expect("the default JK-fit set is bundled (fit_basis tests)");
        self
    }
    /// Enable verbose per-iteration SCF output.
    #[must_use]
    pub fn with_verbose(mut self, verbose: bool) -> Self {
        self.verbose = verbose;
        self
    }
    /// Enable the opt-in post-convergence internal stability analysis.
    #[must_use]
    pub fn with_check_stability(mut self, check: bool) -> Self {
        self.check_stability = check;
        self
    }
    /// Where this SCF keeps its raw RI-J/K tensors: [`Self::jk_storage`], else
    /// the process's policy.
    #[must_use]
    pub fn storage(&self) -> ferric_integrals::three_index_source::JkStorage {
        self.jk_storage
            .unwrap_or_else(ferric_integrals::three_index_source::jk_storage)
    }
    /// Settings of a stability eigensolve under this config: the default ones
    /// with [`Self::stability_limits`] and the memory budget.
    #[must_use]
    pub fn stability_config(&self) -> crate::stability::StabilityConfig {
        self.stability_limits.config(self.three_index_budget_bytes)
    }

    /// Set [`Self::check_stability`] and [`Self::scf_stability_descent`]
    /// from a [`Stability`](crate::options::Stability), as the options
    /// lowering does.
    #[must_use]
    pub fn with_stability(mut self, stability: crate::options::Stability) -> Self {
        self.check_stability = stability.checks();
        self.scf_stability_descent = stability == crate::options::Stability::Descend;
        self
    }
    /// Set the initial-guess family ([`Self::use_sad_guess`]):
    /// [`Guess::Sad`](crate::options::Guess::Sad) or
    /// [`Guess::Core`](crate::options::Guess::Core).
    #[must_use]
    pub fn with_guess(mut self, guess: crate::options::Guess) -> Self {
        self.use_sad_guess = guess == crate::options::Guess::Sad;
        self
    }
    /// Start from the density `d` ([`Self::init_guess_density`]).
    #[must_use]
    pub fn with_init_guess_density(mut self, d: Array2<f64>) -> Self {
        self.init_guess_density = Some(d);
        self
    }
    /// Set (or, with `None`, clear) the embedding field
    /// ([`Self::external_potential`]).
    #[must_use]
    pub fn with_external_potential(
        mut self,
        external_potential: impl Into<Option<ferric_core::external_potential::ExternalPotential>>,
    ) -> Self {
        self.external_potential = external_potential.into();
        self
    }
    /// Arm MOM after `iter` iterations ([`Self::mom_after_iter`]; 0 is off).
    #[must_use]
    pub fn with_mom_after_iter(mut self, iter: usize) -> Self {
        self.mom_after_iter = iter;
        self
    }
}

/// Spellings of `df_j_aux` / `df_k_aux` that mean "do not density-fit"
/// (conventional four-centre J/K). Compared case-insensitively after
/// trimming. `""` is the canonical form the SCF layer reads (see
/// `resolve_aux` in [`solve_rhf`](super::solve_rhf) and `build_df_jk`).
pub const DF_AUX_OFF_SPELLINGS: &[&str] = &["", "none", "off", "exact", "conventional"];

/// Normalise a user-supplied `df_j_aux` / `df_k_aux` value: any spelling in
/// [`DF_AUX_OFF_SPELLINGS`] becomes the `""` sentinel, anything else is taken
/// as an aux basis name (trimmed) and validated later by `basis::bundled`.
///
/// ONE parser for every surface. Python `run_dft` accepted all five
/// spellings while `run_rhf`/`run_uhf`/`run_rohf` and the CLI `[scf]` keys
/// passed the string through raw, so `df_j_aux="exact"` meant conventional J
/// in one function and "look up a basis called exact" (a basis error) in the
/// next.
pub fn normalize_df_aux(value: &str) -> String {
    let t = value.trim();
    if DF_AUX_OFF_SPELLINGS.contains(&t.to_ascii_lowercase().as_str()) {
        String::new()
    } else {
        t.to_string()
    }
}
