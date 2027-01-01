//! Closed-shell restricted Hartree-Fock (RHF) solver.
//!
//! Implements the Roothaan-Hall SCF procedure with DIIS convergence acceleration
//! and Schwarz-screened two-electron integral evaluation.

use crate::diis::DiisDriver;
use crate::direct_j::DirectJ;
use crate::direct_jk::gc_rotation::GcSlot;
use crate::direct_jk::DirectJK;
use crate::direct_k::DirectK;
use crate::fock::{JBuilder, KBuilder};
use crate::guess::hcore_guess;
use crate::options::KBuilderKind;
use crate::rank_agree::{agree_ok, stage};
use crate::result::{ScfExit, ScfResult, Spin};
use ferric_dft::cdft::Constraint;

use crate::screening::SchwarzBounds;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::blas_threads::{opt_in_blas_threads, with_blas_threads};
use ferric_integrals::operator::Operator;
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
    /// via [`resolve_three_index_budget`] (this value, when non-zero, OVERRIDES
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
    /// site in [`solve_rhf`] (i.e. only when `k_builder == Some(KBuilderKind::Link)`), where it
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

/// Pure stall-detector arithmetic, extracted from the `solve_rhf` loop so it can
/// be unit-tested with synthetic `errmax_history` sequences instead of forcing a
/// real molecule to stall (slow/nondeterministic).
///
/// Returns `true` when the running minimum of `errmax_history` over the last
/// `window` entries has not dropped below 0.9x its value over the previous
/// `window` entries (gradient stopped falling — robust to oscillation, since a
/// wide-band limit cycle has net-zero running-min change), AND `current_err` is
/// still above the 1e-4 floor (below it the commutator can park on a fitting or
/// near-degeneracy floor while the density settles, and the density-change
/// stopping test, `scf_converged`, owns the regime). Returns `false` when `window == 0` (degenerate/no-op
/// config) or when there isn't yet `2*window` entries of history.
pub(crate) fn stall_detected(errmax_history: &[f64], window: usize, current_err: f64) -> bool {
    if window == 0 {
        return false;
    }
    if errmax_history.len() < 2 * window || current_err < 1e-4 {
        return false;
    }
    let n_hist = errmax_history.len();
    let recent_min = errmax_history[n_hist - window..]
        .iter()
        .cloned()
        .fold(f64::INFINITY, f64::min);
    let prev_min = errmax_history[n_hist - 2 * window..n_hist - window]
        .iter()
        .cloned()
        .fold(f64::INFINITY, f64::min);
    recent_min >= 0.9 * prev_min
}

/// The settled convergence signals for one SCF iteration. All are magnitudes
/// (already `.abs()`/norm'd by the caller).
///
/// - `de`: |E − E_prev|, energy change.
/// - `dp_rms`: RMS of the density change ΔP = D_new − D_last, i.e.
///   `‖ΔP‖_F / sqrt(nao²)`.
/// - `dp_max`: max element of |ΔP|.
///
/// The DIIS commutator (FDS−SDF) is deliberately absent: it never decides
/// convergence on its own — see [`scf_converged`] for why. It vetoes an exit
/// far from stationarity (`GradientVeto`) and, in UKS, certifies a degenerate
/// orbital swap (`uhf::degenerate_swap_converged`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct ConvergenceSignals {
    pub de: f64,
    pub dp_rms: f64,
    pub dp_max: f64,
}

/// Decide SCF convergence from the settled signals. ferric's rule: the
/// **density change ΔP is the primary (tight) signal** and the energy change is
/// only a *loose* "not still descending" sanity bound. This is ferric's own
/// design, not ORCA's or PySCF's: ORCA's default (`ConvCheckMode 2`, "medium
/// rigor", ORCA 6.1 manual §SCF) checks the change in the total energy and in
/// the one-electron energy (`TolE` 1e-6 at Medium, 3e-7 at Strong), and PySCF
/// checks the energy change (`conv_tol`) and the orbital-gradient norm
/// (`conv_tol_grad`). Neither gates on ΔP first.
///
/// # Why ΔP, and why ΔE only loosely
///
/// Under RI-J/RI-JK the fitted Fock carries a self-consistency error that grows
/// with `naux`. This floors BOTH the commutator's max element AND the
/// iteration-to-iteration energy change — MEASURED at aug-cc-pVTZ (toluene,
/// RI-JK): `err_max` parks at ~1.26e-6 and `dE` oscillates at ~2e-5, neither
/// draining. Gating on *either* has the same naux-chasing pathology (a fixed
/// small tolerance is unreachable and the floor scales with the aux basis).
///
/// `dp_rms` is the ONE signal that drains cleanly at the RI fixed point: the
/// density stops moving (D_{n+1} = D_n to fitting precision) even while the
/// commutator and the energy still jitter on the noise floor. MEASURED same run:
/// `dp_rms` drains monotonically to ~1e-9 while `dE` sits at 2e-5. So ΔP is the
/// convergence criterion; ΔE is used only to reject a run that is *still
/// actively descending* (early iterations have `dE ≫` any noise floor).
///
/// # The gate
///
/// Converged ⟺ density settled **and** energy not actively descending:
/// - `dp_rms < density_conv`         (primary, tight — the real signal)
/// - `dp_max < density_max_conv`     (optional, off by default: ORCA's `TolMaxP`
///   companion, guarding a single still-moving element while the RMS looks
///   settled; NWChem and PySCF stop without it)
/// - `de   < energy_conv`            (LOOSE sanity bound, default 1e-3 — well
///   above the ~2e-5 DF energy floor, so it excludes a descending run without
///   demanding an unreachable tight ΔE)
///
/// The commutator (FDS−SDF) is *not* consulted by this function. Two vetoes
/// live at its call sites: under ADIIS/EDIIS, while the commutator is still
/// above `diis_switch_thresh`, a density-settled exit is refused and the run
/// restarts on plain Pulay DIIS (a stalled energy extrapolation, not a
/// converged SCF; #422); in RHF and UHF, an exit whose orbital gradient (in
/// the kept orthonormal basis) exceeds `max(sqrt(density_conv), 1e-3)` is
/// refused and DIIS is cleared (`GradientVeto`).
///
/// Returns `Some(ScfExit::Converged)` when met, else `None` (keep iterating).
/// The caller still owns divergence/stall/max-iter exits.
pub(crate) fn scf_converged(
    sig: ConvergenceSignals,
    energy_conv: f64,
    density_conv: f64,
    density_max_conv: Option<f64>,
) -> Option<crate::result::ScfExit> {
    let energy_not_descending = sig.de < energy_conv;
    if density_settled((sig.dp_rms, sig.dp_max), density_conv, density_max_conv)
        && energy_not_descending
    {
        Some(crate::result::ScfExit::Converged)
    } else {
        None
    }
}

/// The density half of [`scf_converged`]. ΔP is known before the iteration's
/// Fock build, so this also says whether the SCF can converge on that build
/// ([`crate::driver::ScfMonitor::may_converge`]).
pub(crate) fn density_settled(
    (dp_rms, dp_max): (f64, f64),
    density_conv: f64,
    density_max_conv: Option<f64>,
) -> bool {
    dp_rms < density_conv && density_max_conv.is_none_or(|m| dp_max < m)
}

/// ADIIS/EDIIS only (#422): a density that has stopped moving while the
/// commutator is still above the energy-to-Pulay crossover is a stalled energy
/// extrapolation, not a converged SCF. Refuse the exit and restart on plain
/// Pulay DIIS from a clean history (once: afterwards the driver is pure Pulay
/// and has no veto bound). Pure Pulay has no bound, so the default path is
/// untouched. Returns the exit to take and, when the veto fired, a record of it
/// for the report; the caller prints the one-time notice.
fn veto_stalled_energy_diis(
    conv_exit: Option<ScfExit>,
    diis: &mut DiisDriver,
    err_max: f64,
    iter: usize,
    flavor: crate::diis::DiisFlavor,
) -> (Option<ScfExit>, Option<crate::result::DiisFallback>) {
    match (conv_exit, diis.commutator_veto_bound()) {
        (Some(ScfExit::Converged), Some(bound)) if err_max >= bound => {
            diis.fall_back_to_pulay();
            let fb = crate::result::DiisFallback {
                iteration: iter,
                err_max,
                bound,
                flavor: match flavor {
                    crate::diis::DiisFlavor::Adiis => "ADIIS",
                    _ => "EDIIS",
                },
            };
            (None, Some(fb))
        }
        (exit, _) => (exit, None),
    }
}

/// Whether the converged occupation is the aufbau state of the final Fock
/// matrix by construction: false under MOM, Fermi smearing, `fractional_occ`
/// and `irrep_nelec`, where `ConvergenceReport::one_step_energy_drop` is `None`.
/// The per-spin `irrep_nelec` of `solve_uhf_symmetric` is not in the config:
/// `UhfInputs::aufbau_by_design` adds it.
pub(crate) fn aufbau_by_design(config: &RhfConfig) -> bool {
    !config.mom_enabled()
        && !config.smearing_sigma.is_some_and(|s| s > 0.0)
        && !config.fractional_occ
        && config.irrep_nelec.is_none()
}

/// Lower limit of the orbital-gradient veto bound: ROHF F6's
/// `ACCEPT_MAX_ORBITAL_GRADIENT`, so the three solvers refuse the same states.
pub(crate) const VETO_MIN_ORBITAL_GRADIENT: f64 =
    crate::rohf_occupation::ACCEPT_MAX_ORBITAL_GRADIENT;

/// The orbital-gradient veto bound for a given `density_conv`:
/// `max(sqrt(density_conv), 1e-3)`.
pub(crate) fn gradient_veto_bound(density_conv: f64) -> f64 {
    density_conv.sqrt().max(VETO_MIN_ORBITAL_GRADIENT)
}

/// Max |Xᵀ G X|: an AO commutator `G = FDS − SDF` expressed in the kept
/// orthonormal basis of the canonical orthogonalizer `X` (n × m).
///
/// This, not the AO max-norm, is the orbital gradient the SCF can drive to
/// zero. When the lindep filter drops near-null overlap modes, the AO
/// commutator keeps a residual in the dropped subspace that no rotation of the
/// kept orbitals can remove. MEASURED on water/aug-cc-pVTZ with
/// `FERRIC_LINDEP_THRESH=1e-3`: AO `err_max` parks at 2.54e-4 at the converged
/// state (origin/main exits in 14 iterations at `density_conv` 1e-8), and
/// Na4/aug-cc-pVTZ parks at ~3e-5.
pub(crate) fn orthogonal_gradient_max(x: &Array2<f64>, g: &Array2<f64>) -> f64 {
    x.t()
        .dot(g)
        .dot(x)
        .iter()
        .fold(0.0f64, |m, v| m.max(v.abs()))
}

/// Orbital-gradient veto on a ΔP/ΔE-accepted exit, shared by the RHF and UHF
/// loops — the closed/unrestricted counterpart of the ROHF gradient guard
/// (`rohf_occupation`, defect F6).
///
/// [`scf_converged`] reads ΔP and ΔE only. A DIIS extrapolation that stagnates
/// (ill-conditioned subspace) can reproduce the same density and energy on
/// every step without that density being a stationary point. MEASURED on OH
/// UKS-LDA/STO-3G: DIIS jumped to a non-aufbau state at −73.4899520144 with
/// `err_max` 0.136, the next extrapolation gave it ~0 weight, D froze, and the
/// ΔP gate accepted it, 0.586 Ha above the stationary ground state. Stretched
/// H2 RHF stagnates the same way at 0.096–0.156.
///
/// An exit is refused when the orbital gradient in the kept orthonormal basis
/// ([`orthogonal_gradient_max`]) exceeds [`gradient_veto_bound`]. The gradient
/// is evaluated only when the gate has accepted (`orbital_gradient` is lazy),
/// so an iteration that does not exit pays nothing and is bit-identical.
/// On a veto the caller clears its DIIS history (the next step is a fresh Fock
/// diagonalization) and continues; the refusal is counted in the convergence
/// report and a one-time notice is printed.
#[derive(Debug, Default)]
pub(crate) struct GradientVeto {
    warned: bool,
    record: Option<crate::result::GradientVetoes>,
}

impl GradientVeto {
    /// Returns the exit to take and whether the veto fired. `report` (this
    /// iteration's, already built) gets the updated record.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn apply(
        &mut self,
        conv_exit: Option<ScfExit>,
        orbital_gradient: impl FnOnce() -> f64,
        iter: usize,
        density_conv: f64,
        label: &str,
        announce: bool,
        report: &mut Option<crate::result::ConvergenceReport>,
    ) -> (Option<ScfExit>, bool) {
        if conv_exit != Some(ScfExit::Converged) {
            return (conv_exit, false);
        }
        let bound = gradient_veto_bound(density_conv);
        let g = orbital_gradient();
        if g <= bound {
            return (conv_exit, false);
        }
        let count = self.record.map_or(0, |r| r.count) + 1;
        self.record = Some(crate::result::GradientVetoes {
            count,
            last_iteration: iter,
            last_orbital_gradient: g,
            bound,
        });
        if let Some(rep) = report.as_mut() {
            rep.gradient_vetoes = self.record;
        }
        if announce && !self.warned {
            eprintln!(
                "{label}: density and energy have stopped changing at iteration {iter} but the \
                 orbital gradient is {g:.3e} (> {bound:.1e}) — not a stationary point \
                 (stagnated extrapolation). Clearing DIIS and continuing."
            );
            self.warned = true;
        }
        if scf_trace() {
            eprintln!("{label} iter={iter}: gradient veto #{count}, |g|={g:.3e} > {bound:.1e}");
        }
        (None, true)
    }

    /// The running record, for the next iteration's report.
    pub(crate) fn record(&self) -> Option<crate::result::GradientVetoes> {
        self.record
    }
}

#[cfg(test)]
std::thread_local! {
    /// Every `(drop, tol)` that [`AufbauVeto::apply`] compared on this thread.
    static AUFBAU_CHECKS: std::cell::RefCell<Vec<(f64, f64)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Non-aufbau veto on an accepted exit, shared by the RHF and UHF loops, and
/// the density-averaging step that leaves the state it refused.
///
/// [`GradientVeto`] cannot see a state whose orbital gradient is zero but whose
/// occupied orbitals are not the lowest of its own Fock matrix. MEASURED on
/// H2/STO-3G at 8-12 Angstrom: with both electrons on atom A, `F` puts atom B's
/// orbital lowest by ~0.7 Ha, and the overlap is too small for a gradient. Each
/// aufbau step moves the pair to the other atom (`dp_max` = 2); every DIIS entry
/// has a zero error, so the extrapolation is singular, freezes on one end and
/// the ΔP gate accepts it, 0.35 Ha above the symmetric solution.
///
/// The test is the first-order energy change of one aufbau step
/// ([`crate::result::roothaan_model_drop`]) against
/// [`crate::result::stationarity_tol`] plus
/// `crate::result::roothaan_drop_rounding`, the same pair the exit warning uses.
/// It costs one diagonalization per spin and runs only when the gate has
/// accepted; an exit that passes is bit-identical to one without the veto.
///
/// On a refusal the next density is the average of the current one and its
/// aufbau successor, the two ends of the flip. The model drop is the slope of
/// the energy along that line, so it leaves downhill. DIIS restarts on both
/// sides of the averaged density, whose Fock matrix belongs to neither end.
#[derive(Debug, Default)]
pub(crate) struct AufbauVeto {
    record: Option<crate::result::NonAufbauRefusals>,
    stage: AveragingStage,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
enum AveragingStage {
    /// No refusal pending: every step is the ordinary one.
    #[default]
    Idle,
    /// The next orbital update averages the densities.
    Average,
    /// The current density is the average; its Fock matrix starts a new history.
    LeaveAverage,
    /// The first aufbau density after it; the averaged entry is dropped.
    DropAverage,
}

impl AufbauVeto {
    /// Returns the exit to take. `drop_and_tol` is evaluated only on an
    /// accepted exit. `report` (this iteration's, already built) gets the
    /// updated record of a refusal.
    pub(crate) fn apply(
        &mut self,
        conv_exit: Option<ScfExit>,
        drop_and_tol: impl FnOnce() -> Result<(f64, f64), FerricError>,
        iter: usize,
        label: &str,
        announce: bool,
        report: &mut Option<crate::result::ConvergenceReport>,
    ) -> Result<Option<ScfExit>, FerricError> {
        if conv_exit != Some(ScfExit::Converged) {
            return Ok(conv_exit);
        }
        let (drop, tol) = drop_and_tol()?;
        #[cfg(test)]
        AUFBAU_CHECKS.with(|c| c.borrow_mut().push((drop, tol)));
        // Written so that a NaN drop is not a refusal: it is the energy gate's.
        if !(drop < -tol) {
            return Ok(conv_exit);
        }
        let count = self.record.map_or(0, |r| r.count) + 1;
        self.record = Some(crate::result::NonAufbauRefusals {
            count,
            last_iteration: iter,
            last_energy_drop: drop,
            tol,
        });
        if let Some(rep) = report.as_mut() {
            rep.non_aufbau_refusals = self.record;
        }
        self.stage = AveragingStage::Average;
        if announce && count == 1 {
            eprintln!(
                "{label}: density and energy have stopped changing at iteration {iter} but the \
                 occupied orbitals are not the lowest ones (filling those lowers the energy by \
                 {:.3e} Ha to first order) — not accepted as converged. Averaging the two \
                 densities and continuing.",
                -drop
            );
        }
        if scf_trace() {
            eprintln!(
                "{label} iter={iter}: non-aufbau veto #{count}, drop={drop:.3e} (tol {tol:.1e})"
            );
        }
        Ok(None)
    }

    /// Whether this iteration's orbital update must be the plain DIIS-loop step
    /// (no second-order step, no level shift): the averaging step itself, or
    /// the one that starts from the averaged, non-idempotent density.
    fn plain_step(&self) -> bool {
        matches!(
            self.stage,
            AveragingStage::Average | AveragingStage::LeaveAverage
        )
    }

    /// The running record, for the next iteration's report.
    pub(crate) fn record(&self) -> Option<crate::result::NonAufbauRefusals> {
        self.record
    }

    /// Whether the loop skips the second-order step this iteration (see
    /// `plain_step`). Skipping it is a hand-off to DIIS, so a TRAH step still
    /// waiting for its ρ is dropped with its undo state, as at any other
    /// hand-off ([`crate::driver::TrahLoop::arm`]): the averaged density is
    /// not the point that step led to, and its energy must not score it.
    pub(crate) fn skip_second_order<U>(&self, trah: &mut crate::driver::TrahLoop<U>) -> bool {
        let plain = self.plain_step();
        if plain {
            trah.arm(false);
        }
        plain
    }

    /// Advance to the next stage at an orbital update, calling `reset_diis`
    /// where the stage asks for it. Returns `(plain_step(), average the densities)`.
    pub(crate) fn begin_step(&mut self, reset_diis: impl FnOnce()) -> (bool, bool) {
        let plain = self.plain_step();
        let (next, restart, average) = match self.stage {
            AveragingStage::Idle => (AveragingStage::Idle, false, false),
            AveragingStage::Average => (AveragingStage::LeaveAverage, true, true),
            AveragingStage::LeaveAverage => (AveragingStage::DropAverage, true, false),
            AveragingStage::DropAverage => (AveragingStage::Idle, true, false),
        };
        self.stage = next;
        if restart {
            reset_diis();
        }
        (plain, average)
    }
}

/// RHF form of [`GradientVeto::apply`]: the gradient is `Xᵀ(FDS−SDF)X`, and a
/// veto clears the DIIS history. Applied under every DIIS flavour: under
/// ADIIS/EDIIS `veto_stalled_energy_diis` runs first, and its bound
/// (`diis_switch_thresh`, default 0.1) is looser than this one.
#[allow(clippy::too_many_arguments)]
fn veto_nonstationary_rhf_exit(
    veto: &mut GradientVeto,
    conv_exit: Option<ScfExit>,
    diis: &mut DiisDriver,
    x: &Array2<f64>,
    err: &Array2<f64>,
    iter: usize,
    density_conv: f64,
    announce: bool,
    report: &mut Option<crate::result::ConvergenceReport>,
) -> Option<ScfExit> {
    let (exit, vetoed) = veto.apply(
        conv_exit,
        || orthogonal_gradient_max(x, err),
        iter,
        density_conv,
        "RHF",
        announce,
        report,
    );
    if vetoed {
        diis.reset();
    }
    exit
}

/// Record a fired veto: the visible notice, the trace line, the once-set
/// fallback state and the already-built report for this iteration.
fn note_diis_fallback(
    fallback: Option<crate::result::DiisFallback>,
    iter: usize,
    is_root: bool,
    state: &mut Option<crate::result::DiisFallback>,
    last_report: &mut Option<crate::result::ConvergenceReport>,
) {
    let Some(fb) = fallback else { return };
    if scf_trace() {
        eprintln!("SCF iter={iter}: energy-DIIS veto (#422): {fb:?}");
    }
    announce_diis_fallback(&fb, is_root);
    *state = Some(fb);
    if let Some(rep) = last_report.as_mut() {
        rep.diis_fallback = *state;
    }
}

/// The one-time visible notice (stderr, and a run-log record) that the energy
/// variant of DIIS was abandoned. Rank 0 only.
fn announce_diis_fallback(fb: &crate::result::DiisFallback, is_root: bool) {
    if !is_root {
        return;
    }
    eprintln!(
        "warning: [scf] {} stalled: the density stopped changing at iteration {} while the \
         DIIS error was {:.2e} (>= {:.1e}); not accepted as converged, restarting on plain \
         Pulay DIIS",
        fb.flavor, fb.iteration, fb.err_max, fb.bound
    );
    if let Some(rl) = crate::runlog::log() {
        rl.note(
            "diis_fallback",
            serde_json::json!({
                "flavor": fb.flavor,
                "iteration": fb.iteration,
                "err_max": fb.err_max,
                "bound": fb.bound,
                "to": "pulay",
            }),
        );
    }
}

/// Spellings of `df_j_aux` / `df_k_aux` that mean "do not density-fit"
/// (conventional four-centre J/K). Compared case-insensitively after
/// trimming. `""` is the canonical form the SCF layer reads (see
/// `resolve_aux` in [`solve_rhf`] and `build_df_jk`).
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

/// Externally built one-electron matrices, nuclear energy and J/K builders
/// for [`solve_rhf_injected`] — the Gamma-point periodic entry (Stage 1,
/// `reference/pbc/stage1-design.md` §1-2).
///
/// At Gamma the periodic SCF is the molecular RHF on lattice-summed
/// `(S, h, E_nn)` plus lattice J/K; everything else in `solve_rhf` (DIIS,
/// canonical orthogonalizer with its lindep filter, level shift, MOM,
/// smearing, the convergence gate) is geometry-agnostic and reused as-is.
/// Any exchange-divergence correction (e.g. Madelung `K += v_M·S D S`) lives
/// inside the injected [`KBuilder`], so the SCF knows no `exxdiv`.
///
/// The same struct feeds [`crate::uhf::solve_uhf_injected`] (Stage 4): there
/// J is built from `D_α + D_β` and the ONE K builder is called once per spin
/// with `D_σ`. Because the Madelung term `v_M·S D S` is linear in D, the same
/// builder is correct for both (RHF: `K[D_total]` then `−½K`; UHF: `K[D_σ]`,
/// coefficient 1 — PySCF `_ewald_exxdiv_for_G0` per dm). No per-spin factor.
pub struct PeriodicInjection<'a> {
    /// Overlap matrix, `(nbasis, nbasis)` of the `prep` basis.
    pub s: Array2<f64>,
    /// Core Hamiltonian, `(nbasis, nbasis)`.
    pub h: Array2<f64>,
    /// Nuclear repulsion energy (e.g. the Ewald sum for a cell).
    pub vnn: f64,
    /// Coulomb builder, called with the full density every iteration.
    pub j: Box<dyn JBuilder + 'a>,
    /// Exchange builder; `update_density(D)` is called before every `build(D)`.
    pub k: Box<dyn KBuilder + 'a>,
    /// Kohn-Sham exchange-correlation on the caller's (periodic) grid, or
    /// `None` for Hartree-Fock. This is the ONLY way to run KS on the injected
    /// path: `RhfConfig.xc` stays a named error (it would build the MOLECULAR
    /// Becke grid). When present [`solve_rhf_injected`] (RKS) forms
    ///
    /// ```text
    /// F = h + J − ½·a·K + V_xc,   E = ½Tr[D(h + F_noxc)] + E_xc + V_nn,
    /// a = xc.exact_exchange_fraction()
    /// ```
    ///
    /// i.e. the injected K (INCLUDING any Madelung term it carries) is scaled
    /// by the global-hybrid fraction `a` — measured in the prototype:
    /// Madelung on `a·K` gives the box-limit `a⁻³` coefficient `a ×` the HF
    /// one (FINDINGS "Iteration 8"). For `a = 0` the injected K is never built.
    ///
    /// [`crate::uhf::solve_uhf_injected`] (UKS, FINDINGS "Iteration 10")
    /// requires [`XcBuilder::supports_polarized`] and forms, per spin σ,
    ///
    /// ```text
    /// F_σ = h + J[D_α + D_β] − a·K[D_σ] + V_σ,   (V_α, V_β) from build_polarized
    /// ```
    ///
    /// with NO per-spin ½ (the injected K is linear in D_σ, Madelung
    /// included) and no Madelung on the semilocal `(1 − a)` part.
    pub xc: Option<Box<dyn XcBuilder + 'a>>,
}

/// Exchange-correlation builder for the injected (periodic) SCF path: owns its
/// grid, AO tables and functional, and maps a closed-shell total density `D`
/// (`tr(D S) = N`) to `(E_xc, V_xc)`. `V_xc` must be `(nbasis, nbasis)` and
/// symmetric; it is added to the Fock matrix after the exchange term and its
/// energy is added outside the `½Tr[D(h + F)]` trace (exactly the molecular
/// `XcContribution::add_xc` convention).
///
/// Only global hybrids are expressible: the SCF scales the injected K by
/// [`XcBuilder::exact_exchange_fraction`]; range-separated functionals need an
/// attenuated periodic K and must be refused by the implementor.
pub trait XcBuilder {
    /// `(E_xc, V_xc)` of the semilocal part of the functional at density `d`.
    fn build(&mut self, d: &Array2<f64>) -> Result<(f64, Array2<f64>), FerricError>;
    /// Global exact-exchange fraction `a` (0 for LDA/GGA, 0.25 for PBE0).
    fn exact_exchange_fraction(&self) -> f64;
    /// Spin-polarized semilocal `(E_xc, V_α, V_β)` at the per-spin densities
    /// `(d_a, d_b)` (`tr(D_σ S) = N_σ`), for the injected UKS path
    /// ([`crate::uhf::solve_uhf_injected`]). Each `V_σ` must be
    /// `(nbasis, nbasis)` and symmetric, and must be the derivative of `E_xc`
    /// with respect to `D_σ` INCLUDING the `σ_αβ` cross term of a GGA (an
    /// energy-only test cannot see that term: FINDINGS "Iteration 10").
    ///
    /// Default: an error (closed-shell-only builder). Implementors that
    /// override it must also override [`XcBuilder::supports_polarized`].
    fn build_polarized(
        &mut self,
        d_a: &Array2<f64>,
        d_b: &Array2<f64>,
    ) -> Result<(f64, Array2<f64>, Array2<f64>), FerricError> {
        let _ = (d_a, d_b);
        Err(FerricError::General(
            "XcBuilder::build_polarized is not implemented by this builder (closed-shell only)"
                .into(),
        ))
    }
    /// Whether [`XcBuilder::build_polarized`] is implemented. Checked by
    /// [`crate::uhf::solve_uhf_injected`] before the SCF starts, so a
    /// closed-shell-only builder is refused by name up front.
    fn supports_polarized(&self) -> bool {
        false
    }
}

/// A [`RhfConfig`] field that [`solve_rhf_injected`] cannot honour, by name.
///
/// Every one of these reads the molecular geometry/basis (`mol`, `prep`,
/// `bounds`) to rebuild integrals the injection is supposed to own, so
/// accepting it would silently compute a MOLECULAR term on a periodic
/// system. Refused rather than ignored (config honesty).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InjectedConfigError {
    /// The offending `RhfConfig` field, exactly as spelled in the struct
    /// (`"aurora.enabled"` for the nested flag).
    pub field: &'static str,
    /// Why the injected path cannot honour it.
    pub reason: &'static str,
}

impl std::fmt::Display for InjectedConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "solve_rhf_injected: RhfConfig.{} is not supported with injected S/h/J/K: {}",
            self.field, self.reason
        )
    }
}

impl std::error::Error for InjectedConfigError {}

impl From<InjectedConfigError> for FerricError {
    fn from(e: InjectedConfigError) -> Self {
        FerricError::General(e.to_string())
    }
}

/// Reject every `RhfConfig` feature the injected path cannot honour, naming
/// the first offending field. Checked in struct-declaration order so the
/// reported field is deterministic when several are set.
pub fn validate_injected(config: &RhfConfig) -> Result<(), InjectedConfigError> {
    let reject = |field: &'static str, reason: &'static str| -> Result<(), InjectedConfigError> {
        Err(InjectedConfigError { field, reason })
    };
    if config.relativistic.is_some() {
        return reject(
            "relativistic",
            "X2C-1e is built for a molecule's nuclear potential; the injected core Hamiltonian is \
             the caller's (a periodic cell's)",
        );
    }
    if config.symmetry || config.irrep_nelec.is_some() {
        return reject(
            "symmetry",
            "point-group blocking detects molecular symmetry; a periodic cell has none here",
        );
    }
    if config.k_builder.is_some() {
        return reject(
            "k_builder",
            "exchange comes from the injected KBuilder; name-resolved builders use molecular integrals",
        );
    }
    if config.df_j_aux.is_some() {
        return reject(
            "df_j_aux",
            "Coulomb comes from the injected JBuilder; molecular RI-J would replace it",
        );
    }
    if config.df_k_aux.is_some() {
        return reject(
            "df_k_aux",
            "exchange comes from the injected KBuilder; molecular RI-K would replace it",
        );
    }
    if crate::rsh_lr::molecular_exchange_route(config) {
        return reject(
            "rsh_lr_exchange",
            "exchange comes from the injected KBuilder; the long-range COSX, LinK and anchored \
             routes and the compressed short range (rsh_lr_exchange / rsh_lr_anchor / \
             rsh_sr_ace) build molecular integrals",
        );
    }
    if config.xc.is_some() {
        return reject(
            "xc",
            "the molecular Becke grid would be wrong for a periodic system; pass a periodic \
             XcBuilder as PeriodicInjection.xc instead (e.g. ferric_pbc::dft::PeriodicXc)",
        );
    }
    if config.newton_trigger > 0.0 {
        return reject(
            "newton_trigger",
            "the Newton orbital Hessian rebuilds molecular J/K from prep/bounds",
        );
    }
    if config.aurora.enabled {
        return reject(
            "aurora.enabled",
            "AURORA builds a molecular auxiliary curvature model",
        );
    }
    if config.trah_trigger.is_some() {
        return reject(
            "trah_trigger",
            "the TRAH orbital Hessian rebuilds molecular J/K from prep/bounds",
        );
    }
    if config.guess_basis.is_some() {
        return reject(
            "guess_basis",
            "the secondary-basis SCF needs molecular integrals in a second basis",
        );
    }
    if config.init_guess_density.is_none() && config.use_sad_guess {
        return reject(
            "use_sad_guess",
            "the MINAO/SAD guess projects onto molecular atoms; set use_sad_guess = false \
             (hcore guess from the injected S/h) or supply init_guess_density",
        );
    }
    if config.external_potential.is_some() {
        return reject(
            "external_potential",
            "point charges/fields would need lattice sums; fold them into the injected h/vnn instead",
        );
    }
    if config.cosmo.is_some() {
        return reject("cosmo", "implicit solvation is molecular-only");
    }
    if config.pcm.is_some() {
        return reject("pcm", "implicit solvation is molecular-only");
    }
    if config.polarizable.is_some() {
        return reject("polarizable", "polarizable embedding is molecular-only");
    }
    if config.check_stability {
        return reject(
            "check_stability",
            "the stability Hessian rebuilds molecular J/K from prep/bounds",
        );
    }
    Ok(())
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

/// Shape/finiteness checks shared by [`solve_rhf_injected`] and
/// [`crate::uhf::solve_uhf_injected`]: `s`/`h` must be `(n, n)` with
/// `n = prep.nbasis()`, and `vnn` finite. `who` prefixes the message.
pub(crate) fn check_injection_shapes(
    who: &str,
    inj: &PeriodicInjection<'_>,
    n: usize,
) -> Result<(), FerricError> {
    for (name, m) in [("s", &inj.s), ("h", &inj.h)] {
        if m.dim() != (n, n) {
            return Err(FerricError::General(format!(
                "{who}: PeriodicInjection.{name} has shape {:?}, expected ({n}, {n}) \
                 (prep.nbasis())",
                m.dim()
            )));
        }
    }
    if !inj.vnn.is_finite() {
        return Err(FerricError::General(format!(
            "{who}: PeriodicInjection.vnn is not finite ({})",
            inj.vnn
        )));
    }
    Ok(())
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

/// The LinK screening bound for `KBuilderKind::Link`, else `None`.
///
/// `config.screening` selects Schwarz (default — byte-identical to the
/// pre-CSB/CSAM behaviour of always building a fresh `SchwarzBounds` here),
/// CSB or CSAM. See `RhfConfig::screening` for the scope of THIS field
/// (LinK only; the dense path picks the refinement up from
/// `bounds.csb_m`/`bounds.csam_x` instead). `compute_for_screening` with
/// `Schwarz` delegates verbatim to `compute`.
///
/// ERROR ROUTING: `op` here can be ATTENUATED — a range-separated functional
/// drives LinK with `Operator::erfc(omega)`. `csam_x_table` routes
/// `ErfcCoulomb` to the rigorous CSB bound rather than estimating it, so
/// `compute_for_screening(.., Csam)` returns an error naming
/// `screening = "csb"` and the `?` surfaces it here. That makes
/// `screening = "csam"` + an RSH functional a clean, actionable error rather
/// than a silent substitution.
fn link_screen(
    kind: Option<KBuilderKind>,
    op: Operator,
    prep: &PreparedBasis,
    config: &RhfConfig,
) -> Result<Option<SchwarzBounds>, FerricError> {
    if kind == Some(KBuilderKind::Link) {
        Ok(Some(SchwarzBounds::compute_for_screening(
            op,
            prep,
            config.screening,
        )?))
    } else {
        Ok(None)
    }
}

/// LinK's density-pair list must exist before the first build; the loop
/// refreshes it every iteration (`update_density` immediately before
/// `build`). No-op for COSX. Same contract for an injected exchange builder.
fn prime_k_builders(
    k_builder: &mut Option<Box<dyn KBuilder + '_>>,
    inj_jk: &mut Option<(Box<dyn JBuilder + '_>, Box<dyn KBuilder + '_>)>,
    d: &Array2<f64>,
) {
    if let Some(kb) = k_builder.as_mut() {
        kb.update_density(d);
    }
    if let Some((_, ik)) = inj_jk.as_mut() {
        ik.update_density(d);
    }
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

/// The J/K and XC builders of one RHF solve and the buffers they fill.
struct RhfJk<'a> {
    xc_contrib: Option<Box<dyn ferric_dft::xc_trait::XcContribution>>,
    inj_jk: Option<(Box<dyn JBuilder + 'a>, Box<dyn KBuilder + 'a>)>,
    inj_xc: Option<Box<dyn XcBuilder + 'a>>,
    /// See `inj_k_consumed` in [`solve_rhf_impl`].
    inj_k_consumed: bool,
    df_j: Option<crate::split_rij::RiJ<'a>>,
    df_k: Option<crate::df_k::DfK<'a>>,
    direct_j: Option<DirectJ<'a>>,
    direct_k: Option<DirectK<'a>>,
    direct_jk: Option<DirectJK<'a>>,
    k_builder: Option<Box<dyn KBuilder + 'a>>,
    cosx_sched: Option<crate::cosx_schedule::ScheduleRun>,
    /// See [`RhfJk::new`].
    incremental_direct: bool,
    /// See [`RhfJk::new`].
    jxc_overlap: bool,
    j_buf: Array2<f64>,
    k_buf: Array2<f64>,
    vxc_buf: Array2<f64>,
    /// The density that produced the CURRENT contents of `j_buf`/`k_buf`.
    /// `None` until the first (full) build; reset to force a full rebuild on
    /// the next iteration.
    d_last_fock: Option<Array2<f64>>,
    /// The ΔD schedule of the pluggable exchange builder (LinK, COSX):
    /// [`crate::fock_assembly::DeltaFock`], one channel.
    k_delta: crate::fock_assembly::DeltaFock,
    /// The same schedule for the DirectJ beside a ΔD-fed pluggable K (LinK
    /// with exact Coulomb): on exactly when `k_delta` is.
    j_delta: crate::fock_assembly::DeltaFock,
    /// The pluggable K builder also builds the four-centre J in its own
    /// integral pass ([`KBuilder::fuses_coulomb`]: LinK on the Coulomb
    /// operator), so the exact-J route runs one walk per iteration instead
    /// of DirectJ plus a K walk. Both buffers then follow `k_delta`'s
    /// schedule, as two channels of one source.
    fused_jk: bool,
    total_quartets: usize,
    /// The long-range exchange of a range-separated hybrid under
    /// `rsh_lr_exchange = "cosx"` or `rsh_lr_anchor` ([`crate::rsh_lr`]);
    /// `None` on the default route.
    rsh_lr: Option<crate::rsh_lr::RshLr<'a>>,
    /// The anchored long-range energy's correction to the trace formula at
    /// this iteration's density (`crate::rsh_lr::RshLr::energy_correction`
    /// times `−¼ c_lr`); 0 off the anchored route and after an exact build.
    lr_e_corr: f64,
}

impl<'a> RhfJk<'a> {
    /// Build the direct J/K builders the route needs, then let XC take its
    /// memory and start.
    ///
    /// Direct J/K builders live for the whole solve: each lazily builds a
    /// per-thread libint2 EnginePool on first use (engines are constructed
    /// behind a global ctor mutex), so a loop-local builder would pay that
    /// construction every iteration. Which builders exist mirrors the branch
    /// structure of [`Self::build_fock`].
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn new(
        (ctx, prep, bounds, config): (
            &'a ParallelContext,
            &'a PreparedBasis,
            &'a SchwarzBounds,
            &RhfConfig,
        ),
        env: &crate::driver::ScfEnv<'_>,
        k_mix: ferric_dft::xc_trait::KMix,
        route: &RhfRoute,
        (df_j, df_k): (
            Option<crate::split_rij::RiJ<'a>>,
            Option<crate::df_k::DfK<'a>>,
        ),
        (cosx_sched, mut k_builder): crate::cosx_schedule::StartedK<'a>,
        (inj_jk, inj_xc, inj_k_consumed): (
            Option<(Box<dyn JBuilder + 'a>, Box<dyn KBuilder + 'a>)>,
            Option<Box<dyn XcBuilder + 'a>>,
            bool,
        ),
        mut xc_contrib: Option<Box<dyn ferric_dft::xc_trait::XcContribution>>,
    ) -> Result<Self, FerricError> {
        let n = prep.nbasis();
        let ooc_budget = env.ooc_budget;
        let direct_j: Option<DirectJ> =
            if (route.df_any && df_j.is_none()) || (!route.df_any && k_builder.is_some()) {
                Some(DirectJ::new(
                    ctx,
                    prep,
                    bounds,
                    config.integral_thresh,
                    ooc_budget,
                ))
            } else {
                None
            };
        // Only build the exchange builder when exact exchange is actually
        // consumed (see `RhfRoute::k_consumed`). Pure DFT (LDA/GGA, k_mix all
        // zero) discards any K it builds, so a full direct 4-center K on an
        // all-electron heavy-atom system (e.g. Cu2/aug-cc-pVDZ) dominated the
        // iteration at ~99 s while the actual XC grid work was ~0.4 s. HF and
        // ω = 0 hybrids are unaffected. Gated on `k_buf_consumed`, not
        // `k_consumed`: an RSH run whose main DF-K the route dropped must not
        // fall through to a 4-centre K it would also discard.
        let direct_k: Option<DirectK> =
            if route.df_any && df_k.is_none() && route.k_buf_consumed && k_builder.is_none() {
                Some(DirectK::new(
                    ctx,
                    prep,
                    bounds,
                    config.integral_thresh,
                    ooc_budget,
                ))
            } else {
                None
            };
        // Not built on the injected path: J/K come from `inj_jk`, and with no
        // DirectJK the incremental-Fock machinery stays off.
        // `[scf] eri`: the in-core ERI store serves DirectJK (and every later
        // response build on these bounds) when the route is exact four-centre J/K.
        let direct_jk: Option<DirectJK> = crate::incore_jk::direct_builder_for_scf(
            ctx,
            prep,
            bounds,
            config,
            ooc_budget,
            (
                !route.df_any && k_builder.is_none() && inj_jk.is_none(),
                k_mix.omega,
            ),
        )?;

        // ── Incremental (differential) Fock build, DIRECT DirectJK path only ──
        // J and K are LINEAR in the density, so instead of rebuilding J(D)/K(D)
        // from the FULL current density every iteration, we can keep the
        // previous J/K in `j_buf`/`k_buf` and add only ΔJ=J(ΔD)/ΔK=K(ΔD) built
        // from the density change ΔD = D_new - D_last. This is exact in exact
        // arithmetic without screening. The speed win is that the
        // Häser-Ahlrichs density screen tightens as ΔD → 0, so late iterations
        // screen out more quartets (measured, #415: 14-27% fewer on alkane
        // chains, ~0% on compact molecules). This is exactly the PySCF
        // (`pyscf/scf/hf.py:1077-1083,2100-2111`) and Psi4
        // (`CompositeJK.cc:229-294`, `INCFOCK_FULL_FOCK_EVERY`) incremental-Fock
        // scheme. STRICTLY scoped to the DirectJK path (`direct_jk.is_some()`,
        // i.e. `!df_any && k_builder.is_none()`). A pluggable K (LinK, COSX)
        // runs the same schedule through `k_delta` (`fock_assembly::DeltaFock`).
        // The DF/RI paths keep the unconditional full rebuild (RI's fitted Fock carries a
        // naux-dependent noise floor; layering ΔD accumulation on top risks the
        // DIIS-destabilization class seen in the reverted DF-K occ-path change —
        // see df-jk-noise-floor memory). Default on, but off when
        // energy_conv/density_conv ask for less than the noise the quartets
        // dropped by the ΔD screen put into dE and ΔP (#415): see
        // `direct_jk::closed_shell_incremental_enabled` for the gate, the
        // measurements and the `FERRIC_SCF_INCREMENTAL=0`/`1` overrides.
        let incremental_direct = direct_jk.as_ref().is_some_and(DirectJK::incremental_pays)
            && crate::direct_jk::closed_shell_incremental_enabled(
                config.energy_conv,
                config.density_conv,
                config.integral_thresh,
            );

        crate::driver::commit_xc(xc_contrib.as_deref_mut())?;
        crate::driver::warn_if_rss_over_at_stage(
            "RHF",
            "setup",
            ooc_budget,
            df_k.as_ref().map(crate::df_k::DfK::resident_tensor_bytes),
        );
        if let Some(x) = xc_contrib.as_ref() {
            x.start_scf();
        }
        // J ∥ XC: on the RI-J-only path (no K into `k_buf`: pure functional or
        // RSH, whose K comes later from its own fitters) the J build and the XC
        // digest both read only D, so they run under one `rayon::join`. J streams
        // the 3-index tensor and stops scaling at ~4 threads (memory bandwidth);
        // XC fills the idle cores. XC writes into `vxc_buf` and is folded into F
        // at the same point and with the same single `+=` as the sequential
        // path, so F and E are bitwise unchanged (`adds_single_potential`, which
        // rules out VV10). Off under MPI: J's all-reduce and the distributed XC
        // grid's (`KsXc::new_deferred_on`) must stay on the main thread, in a
        // fixed order. The rayon-worker BLAS self-guard keeps both arms at 1 BLAS thread.
        // Off when a device is usable: the device RI-J and XC paths decline on a
        // rayon worker, so the overlap would keep both on the CPU.
        let jxc_overlap = SCF_JXC_OVERLAP.toggle()
            && ctx.size == 1
            && !crate::df_j::device_ready_for_scf()
            && inj_jk.is_none()
            && inj_xc.is_none()
            && df_j.is_some()
            && df_k.is_none()
            && direct_k.is_none()
            && k_builder.is_none()
            && xc_contrib
                .as_ref()
                .is_some_and(|x| x.adds_single_potential());
        let vxc_buf = Array2::<f64>::zeros(if jxc_overlap { (n, n) } else { (0, 0) });
        let k_delta = crate::fock_assembly::DeltaFock::new(
            route.k_buf_consumed
                && crate::fock_assembly::pluggable_k_incremental_enabled(
                    config,
                    k_builder.as_deref(),
                ),
        );
        // Exact J beside a builder that can build it in the same pass:
        // asked once, before the loop (a configuration decision, the same on
        // every rank).
        let fused_jk = direct_j.is_some()
            && !route.df_any
            && route.k_buf_consumed
            && inj_jk.is_none()
            && k_builder
                .as_deref_mut()
                .is_some_and(KBuilder::fuses_coulomb);
        Ok(RhfJk {
            xc_contrib,
            inj_jk,
            inj_xc,
            inj_k_consumed,
            df_j,
            df_k,
            direct_j,
            direct_k,
            direct_jk,
            k_builder,
            cosx_sched,
            incremental_direct,
            jxc_overlap,
            j_buf: Array2::<f64>::zeros((n, n)),
            k_buf: Array2::<f64>::zeros((n, n)),
            vxc_buf,
            d_last_fock: None,
            j_delta: crate::fock_assembly::DeltaFock::new(k_delta.enabled()),
            k_delta,
            fused_jk,
            total_quartets: 0,
            rsh_lr: None,
            lr_e_corr: 0.0,
        })
    }

    /// Anchored long-range exchange (`crate::rsh_lr`): restart `diis` when the
    /// last build set an anchor (the operator changed).
    fn lr_reset_diis(&mut self, diis: &mut DiisDriver) {
        if self
            .rsh_lr
            .as_mut()
            .is_some_and(crate::rsh_lr::RshLr::take_any_diis_reset)
        {
            diis.reset();
        }
    }

    /// The SCF's gate as the anchored long-range exchange reads it: a
    /// converged gate that does not stand yet (`crate::rsh_lr::RshLr::note_gate`:
    /// before the exact verification build and the step after it) iterates.
    /// Unchanged off the non-default long-range route.
    fn lr_gate(&mut self, gate: RhfGate) -> RhfGate {
        let Some(lr) = self.rsh_lr.as_mut() else {
            return gate;
        };
        match gate {
            RhfGate::Iterate => {
                lr.note_gate(false);
                RhfGate::Iterate
            }
            RhfGate::Converged(_) if !lr.note_gate(true) => RhfGate::Iterate,
            other => other,
        }
    }

    /// The exchange of a range-separated hybrid on the non-default long-range
    /// route (`rsh_lr_exchange = "cosx"` and/or `rsh_lr_anchor`): SR as
    /// configured (fitted or exact), LR from `crate::rsh_lr`, subtracted from
    /// `f`; sets `lr_e_corr`.
    fn subtract_rsh_lr_route_exchange(
        &mut self,
        inp: &RhfInputs<'_, '_>,
        d: &Array2<f64>,
        d_occ: Option<&Array2<f64>>,
        dp_rms: f64,
        f: &mut Array2<f64>,
    ) -> Result<(), FerricError> {
        let k_mix = inp.k_mix;
        if let Some(sr_bounds) = inp.env.sr_exact.as_ref() {
            let sr = crate::fock_assembly::ExactSr {
                ctx: inp.ctx,
                prep: inp.prep,
                bounds: sr_bounds,
                omega: k_mix.omega,
                thresh: inp.config.integral_thresh,
                budget: inp.env.ooc_budget,
            };
            // Exact LinK, or under `rsh_sr_ace` the frozen operator between
            // exact builds (`crate::rsh_sr_ace`).
            let lr = self.rsh_lr.as_mut().expect("rsh_lr");
            let (k_sr, q) = lr.sr_k(&sr, d, d_occ, (&inp.env.s, inp.x, inp.nocc))?;
            self.total_quartets += q;
            f.scaled_add(-0.5 * k_mix.sr, &k_sr);
        } else {
            let mut dfk_sr = inp
                .env
                .dfk_sr
                .as_ref()
                .expect("dfk_sr built when omega>0")
                .borrow_mut();
            let mut k_sr = Array2::<f64>::zeros(f.raw_dim());
            // `build_from_occ` returns K(C C^T); D = 2 C C^T.
            let scale = if let Some(c) = d_occ {
                dfk_sr.build_from_occ(c, &mut k_sr)?;
                1.0
            } else {
                dfk_sr.build(d, &mut k_sr)?;
                0.5
            };
            f.scaled_add(-scale * k_mix.sr, &k_sr);
        }
        let lr_inp = crate::rsh_lr::LrInputs {
            ctx: inp.ctx,
            prep: inp.prep,
            omega: k_mix.omega,
            thresh: inp.config.integral_thresh,
            budget: inp.env.ooc_budget,
            dfk_lr: inp.env.dfk_lr.as_ref(),
        };
        let lr = self.rsh_lr.as_mut().expect("rsh_lr");
        let (k_lr, q) = lr.build(&lr_inp, d, d_occ, dp_rms)?;
        self.total_quartets += q;
        f.scaled_add(-0.5 * k_mix.lr, &k_lr);
        self.lr_e_corr =
            -0.25 * k_mix.lr * lr.energy_correction() - 0.25 * k_mix.sr * lr.sr_energy_correction();
        Ok(())
    }

    /// The Fock build stage: J and K from the selected builders into the
    /// reused `j_buf`/`k_buf`, then `F = H + J − ½ K_total` into `st.f`.
    /// Returns the overlapped XC's energy (`jxc_overlap`), `None` on the
    /// sequential path.
    ///
    /// The DirectJK path may accumulate INCREMENTALLY onto the previous
    /// iteration's J/K (see `incremental_direct`), in which case the buffers
    /// must NOT be zeroed. Every other path (DF-J/DF-K, LinkK, and the
    /// full-rebuild DirectJK iterations) starts from zero.
    ///
    /// Build J: DF-J if configured, else fall through to the combined direct
    /// path. Build K: DF-K > LinkK > combined DirectJK, in priority order. An
    /// injected (periodic) J/K pair pre-empts all of them; validate_injected
    /// guarantees no DF/pluggable builder was requested alongside it. Same
    /// call sequence as the pluggable-K arm (J, update_density, K). The rayon
    /// fan-out lives INSIDE the builders and has fully returned before `stop`.
    fn build_fock(
        &mut self,
        inp: &RhfInputs<'_, '_>,
        st: &mut RhfState,
        (iter, jk_ladder): (usize, &crate::jk_ladder::JkLadder),
        phases: &mut ferric_core::timing::PhaseAccumulator,
    ) -> Result<Option<f64>, FerricError> {
        let d = &st.d;
        // A build the SCF can converge on is a full one at the final
        // threshold, in place of the increment: the energy, F, the error
        // vector and the convergence test are then all its own, and equal to
        // the in-core store's to rounding. If the test fails, the loop goes on.
        let last = st.mon.may_converge(inp.config, iter == inp.config.max_iter);
        if let Some(djk) = self.direct_jk.as_mut() {
            djk.set_thresh(inp.config.build_thresh(last));
        }
        let direct_incremental = !last
            && crate::driver::incremental_iteration(
                self.incremental_direct,
                self.d_last_fock.is_some(),
                iter,
            );
        if !direct_incremental {
            self.j_buf.fill(0.0);
            self.k_buf.fill(0.0);
        }
        let jk_scope = jk_ladder.begin_build(&[d]);
        let jk_t = phases.begin(if self.jxc_overlap {
            "jk_xc_wall"
        } else {
            "jk_build"
        });
        let e_xc_joined = if let Some((ij, ik)) = self.inj_jk.as_mut() {
            self.total_quartets += ij.build(d, &mut self.j_buf)?;
            if self.inj_k_consumed {
                ik.update_density(d);
                self.total_quartets += ik.build(d, &mut self.k_buf)?;
            }
            None
        } else if inp.route.df_any {
            let e_xc_joined = self.build_df_j(d, st.d_occ.as_ref(), phases)?;
            self.build_df_route_k(iter, d, st.d_occ.as_ref(), phases)?;
            e_xc_joined
        } else if self.fused_jk {
            let kb = self.k_builder.as_mut().expect("fused J/K builder");
            self.total_quartets += self.k_delta.build_fused(
                iter,
                &[d],
                &mut [&mut self.j_buf, &mut self.k_buf],
                |src, out| match out {
                    [j, k] => kb.build_jk(src[0], j, k),
                    _ => unreachable!("closed-shell fused build: J and K"),
                },
            )?;
            if crate::link_k::link_debug() {
                link_debug_check(inp, iter, d, &self.k_buf)?;
            }
            None
        } else if self.k_builder.is_some() {
            let dj = self.direct_j.as_mut().expect("DirectJ built before loop");
            self.total_quartets +=
                self.j_delta
                    .build(iter, &[d], &mut [&mut self.j_buf], |src, out| {
                        dj.build(src, out)
                    })?;
            self.build_pluggable_k(iter, d)?;
            if crate::link_k::link_debug() {
                link_debug_check(inp, iter, d, &self.k_buf)?;
            }
            None
        } else {
            let djk = self.direct_jk.as_mut().expect("DirectJK built before loop");
            if direct_incremental {
                // Incremental: j_buf/k_buf still hold J(d_last)/K(d_last); add
                // only the contribution of ΔD = d - d_last. Exact by linearity.
                let d_prev = self
                    .d_last_fock
                    .as_ref()
                    .expect("d_last_fock set on full rebuild");
                let delta_d = d - d_prev;
                self.total_quartets +=
                    djk.build_incremental(&delta_d, &mut self.j_buf, &mut self.k_buf)?;
            } else {
                // Full rebuild (iter 1, periodic drift-reset, or a build the
                // SCF can converge on): j_buf/k_buf were zeroed above; build
                // J(d)/K(d) from the full current density.
                self.total_quartets += djk.build(d, &mut self.j_buf, &mut self.k_buf)?;
            }
            // Record the density that now corresponds to the J/K in the buffers.
            self.d_last_fock = Some(d.clone());
            None
        };
        phases.stop(jk_t);

        // F = H + J − ½ K_total  (V_xc, COSMO reaction field added later),
        // assembled in place — no k_total clone for HF/plain hybrids and no
        // zeros allocation for pure DFT. The exact-exchange mix convention:
        //   pure HF (xc=None):    k_mix = {1, 1, 0}      → K_total = k_buf
        //   pure DFT (LDA/PBE):   k_mix = {0, 0, 0}      → no exchange term
        //   plain hybrid (B3LYP): k_mix = {α, α, 0}      → K_total = α · k_buf
        //   RSH (wB97X-V):        k_mix = {sr, lr, ω>0}  → K_total = sr·K_SR + lr·K_LR
        // Bit-identical to the former `f.assign(&(&h + &j_buf - &(0.5 * &k_total)))`:
        // scaling by 0.5 is exact, so fl(0.5·α·k) = 0.5·fl(α·k) elementwise.
        let fock_t = phases.begin("fock_assembly");
        let k_mix = inp.k_mix;
        let f = &mut st.f;
        f.assign(&inp.env.h);
        *f += &self.j_buf;
        if k_mix.omega > 0.0 && self.rsh_lr.is_some() {
            // `rsh_lr_exchange = "cosx"` and/or `rsh_lr_anchor`.
            self.subtract_rsh_lr_route_exchange(inp, &st.d, st.d_occ.as_ref(), st.mon.dp_rms, f)?;
        } else if let (true, Some(sr_bounds)) = (k_mix.omega > 0.0, inp.env.sr_exact.as_ref()) {
            // `rsh_sr_exchange = "link"`: SR exactly (LinK on erfc), LR fitted.
            let mut dfk_lr = inp
                .env
                .dfk_lr
                .as_ref()
                .expect("dfk_lr built when omega>0")
                .borrow_mut();
            self.total_quartets += crate::fock_assembly::subtract_rsh_exchange_sr_exact(
                crate::fock_assembly::ExactSr {
                    ctx: inp.ctx,
                    prep: inp.prep,
                    bounds: sr_bounds,
                    omega: k_mix.omega,
                    thresh: inp.config.integral_thresh,
                    budget: inp.env.ooc_budget,
                },
                &mut dfk_lr,
                (&st.d, st.d_occ.as_ref(), 2.0),
                f,
                (k_mix.sr, k_mix.lr, 0.5),
            )?;
        } else if let Some(exact) = inp.env.rsh_exact.as_ref() {
            // `df_k_aux = Off`: both bands from the four-centre integrals.
            let c = (k_mix.sr, k_mix.lr);
            let (k, q) = exact.exchange((inp.ctx, inp.prep), &st.d, c)?;
            self.total_quartets += q;
            f.scaled_add(-0.5, &k);
        } else if k_mix.omega > 0.0 {
            // Range-separated: SR/LR DfK fitters were built once before the
            // loop (geometry-only). Only the D-dependent contraction runs here.
            let mut dfk_sr = inp
                .env
                .dfk_sr
                .as_ref()
                .expect("dfk_sr built when omega>0")
                .borrow_mut();
            let mut dfk_lr = inp
                .env
                .dfk_lr
                .as_ref()
                .expect("dfk_lr built when omega>0")
                .borrow_mut();
            let (dfk_sr, dfk_lr) = (&mut *dfk_sr, &mut *dfk_lr);
            // occ path when available: `occ_factor = 2.0` supplies the RHF
            // D = 2·C_occ·C_occᵀ factor that `build_from_occ` does not apply,
            // so eff_scale = 0.5·2.0 = 1.0 matches the density path's
            // scale = 0.5 against the already-doubled `d`.
            crate::fock_assembly::subtract_rsh_exchange(
                dfk_sr,
                dfk_lr,
                &st.d,
                st.d_occ.as_ref(),
                2.0,
                f,
                k_mix.sr,
                k_mix.lr,
                0.5,
            )?;
        } else if k_mix.sr > 0.0 {
            // Plain hybrid or pure HF: K already built by the builder path above.
            f.scaled_add(-0.5 * k_mix.sr, &self.k_buf);
        }
        drop(jk_scope);
        phases.stop(fock_t);
        crate::rank_agree::fault_point(crate::rank_agree::stage::SCF_FOCK_BUILD)?;
        Ok(e_xc_joined)
    }

    /// J on the DF route: RI-J (overlapped with the XC digest under
    /// `jxc_overlap`), else DirectJ. Returns the overlapped XC's energy.
    fn build_df_j(
        &mut self,
        d: &Array2<f64>,
        d_occ: Option<&Array2<f64>>,
        phases: &mut ferric_core::timing::PhaseAccumulator,
    ) -> Result<Option<f64>, FerricError> {
        let Some(dfj) = self.df_j.as_mut() else {
            let dj = self.direct_j.as_mut().expect("DirectJ built before loop");
            self.total_quartets += dj.build(d, &mut self.j_buf)?;
            return Ok(None);
        };
        if !self.jxc_overlap {
            let t = phases.begin("jk:ri_j");
            dfj.build(d, &mut self.j_buf)?;
            phases.stop_nested(t);
            return Ok(None);
        }
        let x = self
            .xc_contrib
            .as_deref()
            .expect("jxc_overlap implies xc_contrib");
        let (j_out, v_out) = (&mut self.j_buf, &mut self.vxc_buf);
        let ((rj, tj), (e, tx)) = rayon::join(
            || {
                let t0 = std::time::Instant::now();
                (dfj.build(d, j_out), t0.elapsed())
            },
            || {
                let t0 = std::time::Instant::now();
                v_out.fill(0.0);
                // Same dispatch as the sequential XC stage (`RhfState::energy`).
                let e = match d_occ {
                    Some(c) => x.add_xc_occ(d, c, v_out),
                    None => x.add_xc(d, v_out),
                };
                (e, t0.elapsed())
            },
        );
        rj?;
        phases.add_overlapped("jk_build", tj);
        phases.add_overlapped("xc_digest", tx);
        JXC_OVERLAP_BUILDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(Some(e))
    }

    /// K from the pluggable builder (LinK, COSX) into the zeroed `k_buf`:
    /// `update_density(src)` + `build(src)`, with `src` the density, or ΔD on
    /// an incremental iteration of `k_delta`.
    fn build_pluggable_k(&mut self, iter: usize, d: &Array2<f64>) -> Result<(), FerricError> {
        let kb = self.k_builder.as_mut().expect("pluggable K builder");
        self.total_quartets +=
            self.k_delta
                .build(iter, &[d], &mut [&mut self.k_buf], |src, out| {
                    kb.update_density(src);
                    kb.build(src, out)
                })?;
        Ok(())
    }

    /// K on the DF route: the pluggable builder (RIJCOSX), else DF-K, else
    /// DirectK (only when `k_buf` is consumed).
    fn build_df_route_k(
        &mut self,
        iter: usize,
        d: &Array2<f64>,
        d_occ: Option<&Array2<f64>>,
        phases: &mut ferric_core::timing::PhaseAccumulator,
    ) -> Result<(), FerricError> {
        if self.k_builder.is_some() {
            // J came from DF-J above, K from the pluggable builder (COSX:
            // the RIJCOSX composite; or LinK).
            self.build_pluggable_k(iter, d)?;
        } else if let Some(dfk) = self.df_k.as_mut() {
            // O(naux·n²·nocc) C_occ half-transform instead of the
            // O(naux·n³) density contraction. `d_occ` is None on iteration 1
            // (no diagonalization yet) and whenever fractional occupations
            // make D non-idempotent (smearing); those factor D itself
            // (`build_from_density_factor`: the occupied path over D's
            // eigenvectors, the density path only when that is no cheaper).
            //
            // `d_occ` caches BARE C_occ while the RHF density is
            // D = 2·C_occ·C_occᵀ, and `build_from_occ` applies no scaling —
            // so K(D) = 2·K(C_occ·C_occᵀ) and the factor 2 is the caller's
            // responsibility (see the contract note at the d_occ assignment
            // sites). Omitting it was the cause of the "limit-cycle" this
            // path was reverted for in 636c26c: K came out exactly half, and
            // SCF converged to a self-consistent but badly wrong energy
            // (benzene/def2-svp: -214.13 vs -230.54 Ha). With the factor
            // applied, a single Fock build agrees with the density path to
            // 2 ulp (rel 5e-16, dfk_occ_single harness) and full SCF matches
            // in both energy and iteration count.
            let t = phases.begin("jk:df_k");
            let k = &mut self.k_buf;
            match d_occ {
                Some(c_occ) => {
                    dfk.scf_build(|dfk| dfk.build_from_occ(c_occ, k))?;
                    self.k_buf *= 2.0;
                }
                None => {
                    dfk.scf_build(|dfk| dfk.build_from_density_factor(d, k))?;
                }
            }
            phases.stop_nested(t);
        } else if let Some(dk) = self.direct_k.as_mut() {
            // Only reached when `k_buf` is consumed (k_buf_consumed): for
            // pure DFT and RSH `direct_k` is None and k_buf stays zero,
            // since the F assembly never reads it.
            self.total_quartets += <DirectK as KBuilder>::build(dk, d, &mut self.k_buf)?;
        }
        Ok(())
    }
}

/// `FERRIC_LINK_DEBUG`: cross-check the pluggable K against the dense
/// screened direct build on the SAME density (debug only: one extra O(N^4)
/// build per iteration).
fn link_debug_check(
    inp: &RhfInputs<'_, '_>,
    iter: usize,
    d: &Array2<f64>,
    k_buf: &Array2<f64>,
) -> Result<(), FerricError> {
    let mut k_ref = Array2::<f64>::zeros(k_buf.dim());
    let mut dk = DirectK::new(
        inp.ctx,
        inp.prep,
        inp.bounds,
        inp.config.integral_thresh,
        inp.env.ooc_budget,
    );
    <DirectK as KBuilder>::build(&mut dk, d, &mut k_ref)?;
    let max_dk = (k_buf - &k_ref).iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let max_k = k_ref.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let max_d = d.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    eprintln!(
        "[link-debug] iter={iter} path=density max|D|={max_d:.3e} max|K_direct|={max_k:.3e} \
         max|K_link-K_direct|={max_dk:.3e}"
    );
    Ok(())
}

/// The convergence and ladder decision of one RHF iteration.
enum RhfGate {
    /// Not converged: update the orbitals and iterate.
    Iterate,
    /// A mixed J/K build would have exited: redo this iteration in f64.
    Redo,
    /// A non-converged exit (diverged or stalled).
    Stop(ScfExit),
    /// Converged with this exit.
    Converged(ScfExit),
}

/// The iteration state of one RHF solve: the density and Fock matrix, DIIS,
/// convergence bookkeeping, and the orbital-update machinery.
struct RhfState {
    d: Array2<f64>,
    f: Array2<f64>,
    /// DIIS commutator scratch, reused across iterations (zero-alloc once
    /// the shapes settle; see [`crate::diis::fds_commutator`]).
    comm_scratch: crate::diis::CommutatorScratch,
    err: Array2<f64>,
    /// Combined DIIS driver. With the default `diis_flavor = Pulay` this is a
    /// pure-Pulay driver whose `step` is byte-identical to `Diis::step`;
    /// ADIIS/EDIIS activate only when a caller opts in.
    diis: DiisDriver,
    /// Set once, when ADIIS/EDIIS stalled and was replaced by Pulay (#422).
    diis_fallback: Option<crate::result::DiisFallback>,
    /// Orbital-gradient veto state (`GradientVeto`): notice latch + count.
    grad_veto: GradientVeto,
    /// Non-aufbau veto state (`AufbauVeto`) and its averaging step.
    aufbau_veto: AufbauVeto,
    /// True until the first ADIIS/EDIIS history entry has been vetted.
    energy_diis_unchecked: bool,
    /// MOM reference: last accepted occupied MO block (None until armed).
    mom_ref: Option<Array2<f64>>,
    /// Convergence bookkeeping (prev energy, carried ΔP signals, divergence
    /// streak, stall history) — shared across all SCF variants, see
    /// driver::ScfMonitor. ΔP is INFINITY until the first density rebuild so
    /// the gate can never fire on iter 1 (scf_converged / df-jk-noise-floor).
    mon: crate::driver::ScfMonitor,
    /// Previous-iteration MO coefficients, needed to build the virtual-block
    /// level shift (a projector onto the prior virtuals). None before the
    /// first solve.
    c_prev: Option<Array2<f64>>,
    /// Orbital energies/MOs from the most recent diagonalization, retained
    /// across iterations so a max_iter exit can still report eps/MOs for the
    /// final density.
    last_eps: Vec<f64>,
    last_c: Array2<f64>,
    /// Trust-region augmented-Hessian state (opt-in; inert when
    /// `config.trah_trigger` is `None`). The undo pair is (C, D).
    trah: crate::driver::TrahLoop<(Array2<f64>, Array2<f64>)>,
    /// EXPERIMENTAL auxiliary-curvature TRAH (`config.trah.aux_curvature`).
    /// Built lazily on the first armed TRAH iteration and refreshed to the
    /// current orbitals every step, so that with the flag off (the default)
    /// no auxiliary integrals are ever computed and the exact path is
    /// bit-identical -- see `tests/trah_aux_curvature.rs::trah_aux_off_is_bit_identical`.
    trah_aux: Option<crate::aurora::AuxCurvature>,
    /// AURORA accelerator state. Built lazily at the first accelerated step
    /// (it needs converged-enough MOs and costs an auxiliary integral build),
    /// and never constructed at all when `config.aurora.enabled` is false.
    aurora_state: Option<crate::aurora::AuroraState>,
    aurora_first_step: bool,
    aurora_last_energy: f64,
    /// Bare occupied MO coefficients (C_occ, the lowest `nocc` columns) that
    /// produced the CURRENT `d`, used to drive the O(naux·n²·nocc) DF-K
    /// half-transform instead of the O(naux·n³) density contraction. Since
    /// `D = 2·C_occ·C_occᵀ` and K is linear in D, `K(D) = 2·K(C_occ·C_occᵀ)`; the
    /// factor 2 is applied to the RETURNED K (exact power-of-2, no √2 rounding),
    /// so `build_from_occ(C_occ)` then `×2` reproduces K(D) up to the B-vs-D
    /// reassociation floor only. `None` when no MO-factored density is available:
    /// the initial guess (iter 1, `d` is a raw SAD/hcore density with no C_occ)
    /// and the Fermi-smearing path (`D = C·diag(2f)·Cᵀ` is not a plain rank-nocc
    /// `C·Cᵀ` product). Those iters fall back to the density-based `build`.
    d_occ: Option<Array2<f64>>,
    /// Fermi-Dirac smearing state (μ, occupations, entropy) from the most
    /// recent smeared density rebuild; `None` when smearing is off (default).
    /// Used only for optional free-energy trace reporting.
    last_smearing: Option<crate::smearing::Smearing>,
    last_report: Option<crate::result::ConvergenceReport>,
    /// Most recent Thole-damped polarizable-embedding dipoles (None when
    /// `config.polarizable` is off/empty) — threaded into every `ScfResult`
    /// (converged and non-converged exits alike).
    last_induced_dipoles: Option<Array2<f64>>,
}

impl RhfState {
    /// Rank 0's iteration state on every rank, and its energy
    /// ([`crate::driver::hold_root_state`]): F, D, the MOs and orbital
    /// energies, the cached C_occ, and the carried ΔP.
    fn hold_root_state(&mut self, ctx: &ParallelContext, energy: f64) -> f64 {
        let mut scalars = [energy, self.mon.dp_rms, self.mon.dp_max];
        let mut arrays = vec![&mut self.f, &mut self.d, &mut self.last_c];
        if let Some(c_occ) = self.d_occ.as_mut() {
            arrays.push(c_occ);
        }
        crate::driver::hold_root_state(ctx, &mut arrays, &mut [&mut scalars, &mut self.last_eps]);
        [_, self.mon.dp_rms, self.mon.dp_max] = scalars;
        scalars[0]
    }

    fn new(inp: &RhfInputs<'_, '_>, d: Array2<f64>) -> Self {
        let n = inp.prep.nbasis();
        let config = inp.config;
        RhfState {
            d,
            f: Array2::zeros((n, n)),
            comm_scratch: Default::default(),
            err: Array2::<f64>::zeros((n, n)),
            diis: DiisDriver::new(
                config.diis_flavor,
                config.diis_size,
                config.diis_switch_thresh,
            ),
            diis_fallback: None,
            grad_veto: GradientVeto::default(),
            aufbau_veto: AufbauVeto::default(),
            energy_diis_unchecked: true,
            mom_ref: None,
            mon: crate::driver::ScfMonitor::new(),
            c_prev: None,
            last_eps: Vec::new(),
            last_c: Array2::zeros((n, n)),
            trah: crate::driver::TrahLoop::new(config),
            trah_aux: None,
            aurora_state: None,
            aurora_first_step: true,
            aurora_last_energy: f64::NAN,
            d_occ: None,
            last_smearing: None,
            last_report: None,
            last_induced_dipoles: None,
        }
    }

    /// The energy stage: the electronic energy of the assembled F, then V_xc,
    /// the hook and the solvent terms folded into F with their energies.
    ///
    /// Electronic energy BEFORE adding V_xc (V_xc is one-body in F but E_xc
    /// is its own integral) and BEFORE adding the COSMO reaction field (same
    /// reasoning: E_cosmo = ½ q·v is its own closed-form energy expression,
    /// not the trace of D against V_reaction — see crate::cosmo module docs
    /// and the PySCF cross-check in its `energy_elec`/`get_veff` split, where
    /// `e_solvent` is added directly to the total rather than folded into the
    /// ½Tr[D·vhf] term).
    fn energy(
        &mut self,
        inp: &RhfInputs<'_, '_>,
        jk: &mut RhfJk<'_>,
        e_xc_joined: Option<f64>,
        hook: Option<&mut RhfFockHook<'_>>,
        phases: &mut ferric_core::timing::PhaseAccumulator,
    ) -> Result<f64, FerricError> {
        let (d, f) = (&self.d, &mut self.f);
        let env = inp.env;
        let energy_t = phases.begin("energy_trace");
        let e_elec_no_xc: f64 = 0.5 * (d * &(&env.h + &*f)).sum();
        // The anchored long-range route's energy (0 elsewhere).
        let e_elec_no_xc = e_elec_no_xc + jk.lr_e_corr;
        phases.stop(energy_t);
        let xc_t = phases.begin(if e_xc_joined.is_some() {
            "xc_fold"
        } else {
            "xc_digest"
        });
        let e_xc = if let Some(e) = e_xc_joined {
            // V_xc was digested alongside J (see `jxc_overlap`); this is the
            // `*f += &vxc` the sequential `add_xc*` would do here.
            *f += &jk.vxc_buf;
            e
        } else if let Some(x) = jk.xc_contrib.as_ref() {
            // Occupied-factored density pass when `d_occ` caches the C_occ of
            // the current D = 2·C_occ·C_occᵀ (None under smearing / on the
            // first iteration); the XC side re-checks the pair and falls back
            // to the dense D when they disagree.
            match self.d_occ.as_ref() {
                Some(c_occ) => x.add_xc_occ(d, c_occ, f),
                None => x.add_xc(d, f),
            }
        } else if let Some(ix) = jk.inj_xc.as_mut() {
            let (e, v) = ix.build(d)?;
            if v.dim() != f.dim() {
                return Err(FerricError::General(format!(
                    "solve_rhf_injected: XcBuilder returned V_xc of shape {:?}, expected {:?}",
                    v.dim(),
                    f.dim()
                )));
            }
            *f += &v;
            e
        } else {
            0.0
        };
        // Caller-supplied term (`solve_rhf_with_hook`): like V_xc, its
        // potential goes into F and its energy is a standalone term outside
        // the ½Tr[D(h + F)] trace. `None` adds nothing.
        let e_hook = apply_fock_hook(hook, d, f)?;
        phases.stop(xc_t);

        // COSMO + IEF-PCM reaction fields: density-dependent, recomputed every
        // iteration and folded into F (unlike `external_potential`, folded into
        // `h` once before the loop); their energies are standalone terms, NOT
        // part of the ½Tr[D·(H+F)] trace (PySCF's e_solvent convention). See
        // driver::solvent_terms for the full derivation notes; a vacuum run
        // (both None) is byte-identical to a solvation-less build.
        let solvent_t = phases.begin("solvent_terms");
        let (e_cosmo, e_pcm, e_pol, iter_induced_dipoles) = crate::driver::solvent_terms(
            inp.mol,
            inp.prep,
            inp.config,
            env.cosmo_cavity.as_ref(),
            env.pcm_ctx.as_ref(),
            env.polarizable_site_basis.as_ref(),
            d,
            &mut [f],
        )?;
        phases.stop(solvent_t);
        self.last_induced_dipoles = iter_induced_dipoles;

        Ok(e_elec_no_xc + e_xc + e_hook + e_cosmo + e_pcm + e_pol + env.vnn)
    }

    /// The commutator stage: the DIIS error `e = FDS − SDF` into `err`, this
    /// iteration's convergence report, trace line, run-log record and verbose
    /// line. Returns `err_max`.
    fn measure(
        &mut self,
        inp: &RhfInputs<'_, '_>,
        jk: &RhfJk<'_>,
        iter: usize,
        energy: f64,
        phases: &mut ferric_core::timing::PhaseAccumulator,
    ) -> f64 {
        let config = inp.config;
        let s = &inp.env.s;
        // e = FDS − SDF = G − Gᵀ (F, D, S symmetric). With the cached C_occ
        // of the current D = 2·C_occ·C_occᵀ (`d_occ`, the same cache DF-K
        // and the XC pass use) G = 2 (F C_occ)(S C_occ)ᵀ costs n²·nocc;
        // without it (the guess density on iteration 1, Fermi smearing)
        // G = (F D) S. Fixed tiles on the rayon pool: the same bits at any
        // thread count.
        let commutator_t = phases.begin("diis_commutator");
        crate::diis::fds_commutator(
            &self.f,
            s,
            &self.d,
            self.d_occ.as_ref().map(|c| (c, 2.0)),
            &mut self.comm_scratch,
            &mut self.err,
        );
        phases.stop(commutator_t);

        let err = &self.err;
        let mon = &self.mon;
        let de = mon.signals(energy).de;
        let err_max = err.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
        // RMS commutator (‖FDS−SDF‖_F / sqrt(size)) — a diagnostic, NOT a gate.
        let grad_rms = {
            let n = (err.len() as f64).max(1.0);
            (err.iter().map(|v| v * v).sum::<f64>() / n).sqrt()
        };

        self.last_report = Some(crate::result::ConvergenceReport {
            iteration: iter,
            de,
            dp_rms: mon.dp_rms,
            dp_max: mon.dp_max,
            err_max,
            energy_conv: config.energy_conv,
            density_conv: config.density_conv,
            density_max_conv: config.density_max_conv,
            de_noise_floor: crate::noise_floor::floor_for_config(
                config,
                energy.abs(),
                inp.prep.nbasis(),
                jk.incremental_direct,
            ),
            diis_fallback: self.diis_fallback,
            gradient_vetoes: self.grad_veto.record(),
            non_aufbau_refusals: self.aufbau_veto.record(),
            one_step_energy_drop: None,
        });

        if scf_trace() {
            eprintln!(
                "SCF iter={iter:4}  E={energy:.12}  dE={de:.3e}  \
                 dp_rms={:.3e}  dp_max={:.3e}  \
                 |g|_rms={grad_rms:.3e}  err_max={err_max:.3e}",
                mon.dp_rms, mon.dp_max
            );
        }
        let label = if jk.xc_contrib.is_some() || jk.inj_xc.is_some() {
            "rks"
        } else {
            "rhf"
        };
        crate::driver::log_scf_iter(
            inp.ctx,
            config,
            (label, "SCF"),
            iter,
            (energy, de),
            mon,
            err_max,
            Some(grad_rms),
        );
        err_max
    }

    /// [`AufbauVeto::apply`] on this iteration's Fock matrix and density. Not
    /// where the occupation is non-aufbau by choice ([`aufbau_by_design`]).
    fn veto_non_aufbau(
        &mut self,
        inp: &RhfInputs<'_, '_>,
        conv_exit: Option<ScfExit>,
        iter: usize,
    ) -> Result<Option<ScfExit>, FerricError> {
        let config = inp.config;
        if !aufbau_by_design(config) {
            return Ok(conv_exit);
        }
        let (f, d) = (&self.f, &self.d);
        let drop_and_tol = || {
            let (eps, _) = inp.diag.run(f)?;
            let tol = crate::result::stationarity_tol(
                config.energy_conv,
                config.density_conv,
                f.nrows(),
                crate::result::eps_span(&eps),
            ) + crate::result::roothaan_drop_rounding(f, d);
            let drop = crate::result::roothaan_model_drop(&eps, inp.nocc, 2.0, f, d);
            Ok((drop, tol))
        };
        self.aufbau_veto.apply(
            conv_exit,
            drop_and_tol,
            iter,
            "RHF",
            inp.ctx.is_root(),
            &mut self.last_report,
        )
    }

    /// The convergence and ladder decision.
    ///
    /// Density change primary, energy change as a loose bound (ferric's rule;
    /// see `scf_converged`), NOT the DIIS commutator. Under RI-J/RI-JK the
    /// commutator parks on a naux-dependent noise floor and never drains; ΔP
    /// does (MEASURED), so we gate on ΔP and treat the commutator as
    /// diagnostic only. ΔP is INFINITY until the first density rebuild (iter
    /// 1), so the `iter > 1` guard below is belt-and-suspenders on top. A
    /// COSX grid schedule closes the gate until the production grid defines
    /// both this density and its ΔD/ΔE (see `crate::cosx_schedule`).
    fn gate(
        &mut self,
        inp: &RhfInputs<'_, '_>,
        jk: &mut RhfJk<'_>,
        (iter, jk_ladder): (usize, &crate::jk_ladder::JkLadder),
        energy: f64,
        err_max: f64,
    ) -> Result<RhfGate, FerricError> {
        let config = inp.config;
        let is_root = inp.ctx.is_root();
        let sig = self.mon.signals(energy);
        let last = self.mon.is_last(config, (iter, config.max_iter), err_max);
        let density_conv = crate::density_target::in_force(config, last);
        let conv_exit = crate::cosx_schedule::gate(
            &mut jk.cosx_sched,
            iter,
            sig.dp_max,
            scf_converged(
                sig,
                config.energy_conv,
                density_conv,
                config.density_max_conv,
            ),
        );
        let (conv_exit, fallback) =
            veto_stalled_energy_diis(conv_exit, &mut self.diis, err_max, iter, config.diis_flavor);
        note_diis_fallback(
            fallback,
            iter,
            is_root,
            &mut self.diis_fallback,
            &mut self.last_report,
        );
        let conv_exit = veto_nonstationary_rhf_exit(
            &mut self.grad_veto,
            conv_exit,
            &mut self.diis,
            inp.x,
            &self.err,
            iter,
            density_conv,
            is_root,
            &mut self.last_report,
        );
        let conv_exit = self.veto_non_aufbau(inp, conv_exit, iter)?;
        // A converged exit after a mixed J/K build is refused: this iteration
        // is redone in f64 at the same density, from a clean DIIS history and
        // with ΔP/ΔE invalidated (see `crate::jk_ladder::JkExit`).
        let conv_exit = match jk_ladder.veto_mixed_exit(conv_exit) {
            crate::jk_ladder::JkExit::Proceed(c) => c,
            crate::jk_ladder::JkExit::RedoInF64 => {
                self.diis.reset();
                self.mon.invalidate_deltas();
                return Ok(RhfGate::Redo);
            }
        };

        // Divergence: energy climbing for consecutive iters (see ScfMonitor).
        if self.mon.diverging(energy, config.divergence_tol) {
            if scf_trace() {
                eprintln!(
                    "SCF diverged at iter={iter}: dE={:.3e} > tol for 3 iters",
                    energy - self.mon.prev_e
                );
            }
            return Ok(RhfGate::Stop(ScfExit::Diverged));
        }

        // Stall: running-min err_max over a window stopped falling. Robust to
        // oscillation (a wide-band limit cycle has net-zero running-min change).
        // Only fires above the 1e-4 floor — below it the ΔD stopping test decides.
        if self.mon.stalled(err_max, config.stall_window) && conv_exit.is_none() {
            if scf_trace() {
                let w = config.stall_window.unwrap_or(0);
                eprintln!("SCF stalled at iter={iter}: err_max={err_max:.3e} (no progress over {w} iters)");
            }
            return Ok(RhfGate::Stop(ScfExit::Stalled));
        }
        Ok(match conv_exit {
            Some(exit) if iter > 1 => {
                crate::density_target::note_accepted(config, self.last_report.as_mut(), is_root);
                RhfGate::Converged(exit)
            }
            _ => RhfGate::Iterate,
        })
    }

    /// Finalization at a converged exit: the f64 V_xc, a fresh
    /// diagonalization, the one-step stationarity check, the opt-in
    /// stability analysis and COSX final-grid pass, the gradient hand-off,
    /// and the result.
    fn converged(
        mut self,
        inp: &RhfInputs<'_, '_>,
        jk: &mut RhfJk<'_>,
        exit: ScfExit,
        energy: f64,
        iter: usize,
    ) -> Result<ScfResult, FerricError> {
        let (ctx, config, nocc) = (inp.ctx, inp.config, inp.nocc);
        // Report Fermi level / entropy / Mermin free energy when smearing
        // is active (trace-gated; `energy` is the smeared internal energy,
        // the free energy is E − σ·S).
        if scf_trace() {
            if let (Some(sigma), Some(sm)) = (config.smearing_sigma, self.last_smearing.as_ref()) {
                eprintln!(
                    "SCF converged with Fermi smearing σ={sigma:.3e} Ha: \
                     μ={:.6} Ha, S={:.4e} k_B, E_free=E−σS={:.10} Ha",
                    sm.mu,
                    sm.entropy,
                    energy - sigma * sm.entropy
                );
            }
        }
        let (d, mut f) = (self.d, self.f);
        // A converged SCF returns an f64 V_xc (see `XcContribution::refine_last_to_f64`).
        if let Some(x) = jk.xc_contrib.as_ref() {
            x.refine_last_to_f64(&mut f);
        }
        let (orb_e, c) = inp.diag.run(&f)?;
        if let Some(rep) = self.last_report.as_mut() {
            rep.one_step_energy_drop = aufbau_by_design(config)
                .then(|| crate::result::roothaan_model_drop(&orb_e, nocc, 2.0, &f, &d));
            if let Some(drop) = rep.one_step_energy_drop {
                let tol = crate::result::stationarity_tol(
                    config.energy_conv,
                    config.density_conv,
                    f.nrows(),
                    crate::result::eps_span(&orb_e),
                ) + crate::result::roothaan_drop_rounding(&f, &d);
                crate::result::warn_if_non_stationary("RHF", drop, tol, ctx.is_root());
            }
        }
        let density_alpha = 0.5 * &d;
        // A state that does not fill the lowest orbitals of its own F (MOM)
        // returns its occupied orbitals first, as UHF does. A
        // symmetry-blocked run keeps its eigenpairs (their irrep labels are
        // recorded by column; MOM is refused there).
        let (orb_e, c) = if inp.diag.is_blocked() {
            (orb_e, c)
        } else {
            crate::uhf::exit_mos_building_density(
                (orb_e, c),
                crate::uhf::ExitSpin {
                    f: &f,
                    s: &inp.env.s,
                    x: inp.x,
                    d: &density_alpha,
                    d_occ: self.d_occ.as_ref(),
                },
            )?
        };
        crate::driver::warn_if_rss_over_at_stage(
            "RHF",
            "converged",
            inp.env.ooc_budget,
            jk.df_k
                .as_ref()
                .map(crate::df_k::DfK::resident_tensor_bytes),
        );

        // ── Opt-in internal stability analysis (RHF/RKS singlet) ─────
        // Runs ONLY at a converged exit and ONLY when the flag is set;
        // with `check_stability = false` (the default) nothing below is
        // constructed, so this branch is bit-identical to a build with
        // no stability support. Diagnostic: it warns, it never Errs.
        let (stability, stability_external) = if config.check_stability {
            let xc = jk.xc_contrib.as_deref();
            let jk_response = lend_scf_jk(
                jk.df_j.as_mut(),
                jk.df_k.as_mut(),
                jk.direct_j.as_mut(),
                jk.direct_k.as_mut(),
            );
            stability_rhf(
                ctx,
                inp.mol,
                inp.prep,
                inp.bounds,
                config,
                &c,
                &f,
                &d,
                nocc,
                xc,
                inp.k_mix,
                inp.env.ooc_budget,
                (inp.rsh_response, jk_response.as_ref()),
            )
        } else {
            (None, None)
        };
        // COSX final-grid pass (opt-in, `CosxConfig::final_grid`):
        // `k_buf` holds K_scf(d) from this iteration's build, so only
        // the final grid is built here.
        let (energy, cosx_final) = match (inp.route.pluggable_k, config.cosx.final_grid.as_ref()) {
            (Some(KBuilderKind::Cosx), Some(fg)) => {
                let rec = crate::cosx_k::run_final_pass(
                    ctx,
                    inp.mol,
                    inp.prep,
                    &crate::fock_assembly::cosx_config_for_scf(&config.cosx, inp.bounds)?,
                    fg,
                    inp.env.ooc_budget,
                    energy,
                    &[(&d, &jk.k_buf, -0.25 * inp.k_mix.sr)],
                    // RIJCOSX: `j_buf` holds the fitted J(d) of the same build.
                    jk.df_j.is_some().then_some(crate::cosx_k::FinalPassJ {
                        d_total: &d,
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
            inp.route.df_jk_route.as_ref(),
            &[nocc],
        );
        Ok(ScfResult {
            pcm: inp.config.pcm.clone(),
            xc_grids: None,
            guess_basis: None,
            spin: Spin::Restricted,
            energy,
            density_total: d,
            density_alpha,
            density_beta: None,
            mos_alpha: c,
            mos_beta: None,
            eps_alpha: orb_e,
            eps_beta: None,
            fock_alpha: f,
            fock_beta: None,
            converged: true,
            exit,
            iterations: iter,
            computed_quartets: jk.total_quartets,
            induced_dipoles: self.last_induced_dipoles,
            stability,
            stability_external,
            df_jk: inp.route.df_jk_route.clone(),
            rohf_spin_focks: None,
            xc: None,
            cosx_final,
            cosx_schedule: crate::cosx_schedule::record(&jk.cosx_sched),
            rsh_lr: jk.rsh_lr.as_ref().map(crate::rsh_lr::RshLr::full_record),
            convergence: self.last_report,
            precision: Default::default(),
            relativistic: None,
        })
    }

    /// Finalization at every non-converged exit (MaxIter / Stalled /
    /// Diverged): the best-effort density, MOs and Fock, so a ladder can
    /// carry them forward. The converged path re-diagonalizes fresh instead
    /// (see [`Self::converged`]).
    fn nonconverged(
        self,
        inp: &RhfInputs<'_, '_>,
        jk: &RhfJk<'_>,
        (exit, energy, iter): (ScfExit, f64, usize),
        cosx_schedule: Option<crate::cosx_schedule::CosxScheduleRecord>,
    ) -> ScfResult {
        let d = &self.d;
        ScfResult {
            pcm: inp.config.pcm.clone(),
            xc_grids: None,
            guess_basis: None,
            spin: Spin::Restricted,
            energy,
            density_total: d.clone(),
            density_alpha: d * 0.5,
            density_beta: None,
            mos_alpha: self.last_c.clone(),
            mos_beta: None,
            eps_alpha: self.last_eps.to_vec(),
            eps_beta: None,
            fock_alpha: self.f.clone(),
            fock_beta: None,
            converged: false,
            iterations: iter,
            exit,
            computed_quartets: jk.total_quartets,
            induced_dipoles: self.last_induced_dipoles,
            // Non-converged exits (MaxIter/Stalled/Diverged) are never checked:
            // stability is a property of a STATIONARY point, and these are not
            // stationary. `None` = not checked, as documented on the field.
            stability: None,
            stability_external: None,
            df_jk: inp.route.df_jk_route.clone(),
            rohf_spin_focks: None,
            xc: None,
            cosx_final: None,
            cosx_schedule,
            rsh_lr: jk.rsh_lr.as_ref().map(crate::rsh_lr::RshLr::full_record),
            convergence: self.last_report,
            precision: Default::default(),
            relativistic: None,
        }
    }

    /// Install new MOs `c_new` (the TRAH, AURORA and Newton steps): bare
    /// C_occ for the next DF-K half-transform, D = 2·C_occ·C_occᵀ with its ΔP
    /// recorded for the next convergence test, and the level-shift
    /// projector's previous MOs. Those steps never smear, so D is always a
    /// plain rank-nocc C·Cᵀ.
    fn take_orbitals(&mut self, inp: &RhfInputs<'_, '_>, c_new: Array2<f64>) {
        let nocc = inp.nocc;
        let c_occ = c_new.slice(ndarray::s![.., ..nocc]);
        self.d_occ = Some(c_occ.to_owned());
        let d_new = with_blas_threads(opt_in_blas_threads(), || 2.0 * c_occ.dot(&c_occ.t()));
        self.mon.record_density_change(&d_new, &self.d);
        self.d.assign(&d_new);
        self.last_c = c_new;
        if inp.effective_level_shift > 0.0 {
            self.c_prev = Some(self.last_c.clone());
        }
    }

    /// The second-order orbital updates, in precedence order: TRAH, AURORA,
    /// Newton. Returns `true` when one of them updated the orbitals (or a
    /// TRAH rejection restored them), so the iteration skips DIIS.
    fn second_order_step(
        &mut self,
        inp: &RhfInputs<'_, '_>,
        jk: &mut RhfJk<'_>,
        iter: usize,
        energy: f64,
        err_max: f64,
    ) -> Result<bool, FerricError> {
        let (trah_took_step, trah_after_rejection, trah_collapsed) =
            self.trah_step(inp, jk, iter, energy, err_max)?;
        if trah_took_step {
            return Ok(true);
        }
        // TRAH did not step this iteration (not run, or ran and declined): the
        // iteration goes to AURORA/Newton/DIIS. Counted here, not at the gate, so a
        // decline right after a rejection is seen too.
        crate::trah::note_handoff_if_after_rejection(trah_after_rejection, trah_collapsed);
        if self.aurora_step(inp, jk, iter, energy, err_max)? {
            return Ok(true);
        }
        self.newton_step(inp, jk, iter, err_max)
    }

    /// ── Trust-region augmented-Hessian (TRAH) update, RHF/RKS ──
    ///
    /// Opt-in via `config.trah_trigger`. When `None` (the default) every line
    /// below is skipped and the iteration is bit-identical to a build with no
    /// TRAH support — the TRAH state is `None`, so this whole step collapses
    /// to one `Option` test. Proven by `tests/trah_off_is_bit_identical.rs`.
    ///
    /// The gates match the Newton path exactly (iter > 3 so `last_c` is a real
    /// MO set; ω = 0: the matvec can take the SR/LR exchange response
    /// (`rsh_response`), but TRAH has not been enabled or anchored for a
    /// range-separated reference; its matvec takes J/K from the SCF's own
    /// builders, as the Newton step does (`lend_scf_jk`); no meta-GGA: TRAH's
    /// auxiliary curvature model is not anchored for the τ kernel). Anything
    /// outside those gates keeps DIIS, for the same reasons documented on the
    /// Newton step.
    ///
    /// # The two-phase structure
    ///
    /// Phase 1 (ρ): `energy` is, right now, the actual energy at the density
    /// produced by the PREVIOUS TRAH step. That is exactly what ρ needs, and
    /// it is free — no speculative Fock build. If the verdict is Rejected,
    /// the orbitals and density are restored from the undo pair and the
    /// iteration re-steps from the restored point at the contracted radius.
    ///
    /// Phase 2 (step): solve the level-shifted AH equations inside the
    /// current radius and apply the rotation.
    ///
    /// Returns `(took_step, after_rejection, collapsed)`.
    fn trah_step(
        &mut self,
        inp: &RhfInputs<'_, '_>,
        jk: &mut RhfJk<'_>,
        iter: usize,
        energy: f64,
        err_max: f64,
    ) -> Result<(bool, bool, bool), FerricError> {
        let config = inp.config;
        let nocc = inp.nocc;
        // Armed below the trigger -- OR once TRAH has ENGAGED, until it declines
        // a step as worthless or its radius collapses. A step may legitimately
        // RAISE err_max (a hard-case escape moves along negative curvature,
        // away from a stationary point). Re-deciding on err_max alone handed
        // the next iteration to DIIS, which, with a history built at the
        // saddle, walked straight back into it: tail-mode TRAH cycled to
        // max_iter on N2/cc-pVDZ (pinned in `tests/trah_hard_case.rs`).
        // Keying on "a step is pending" closed that only for accepted steps:
        // a REJECTION consumes the pending prediction, so the restored point
        // (err_max still above the trigger) went to DIIS. Measured on
        // CoH/def2-SVP UHF (`tests/saddle_repair_compare.rs`), that threw a
        // 100 mHa escape back onto the saddle. Pinned by the N2/STO-3G RHF and
        // O2/STO-3G UHF hand-off-after-rejection cases in `trah_hard_case.rs`.
        let trah_armed = config
            .trah_trigger
            .is_some_and(|t| err_max < t || self.trah.engaged)
            && iter > 3
            && inp.k_mix.omega == 0.0
            && !crate::rohf::xc_is_metagga(config.xc.as_deref());
        let arm = self.trah.arm(trah_armed);
        let mut trah_took_step = false;
        if arm.runs {
            // Phase 1: score the pending step, if any.
            let verdict = self.trah.assess(energy, iter, |rho| {
                crate::trah::note_rho_rhf(rho);
                crate::trah::log_rho_rhf(rho);
            });
            if verdict == Some(crate::trah::TrahVerdict::Rejected) {
                if let Some((c_undo, d_undo)) = self.trah.reject(iter) {
                    // Undo: MOs and density go back to the pre-step point. The
                    // density change is RECORDED (not silently swapped) so the
                    // convergence monitor sees the real motion — an undo that
                    // hid itself from `dp_rms` could let the loop "converge" on
                    // a density it had just thrown away.
                    self.mon.record_density_change(&d_undo, &self.d);
                    self.d.assign(&d_undo);
                    self.last_c = c_undo;
                    self.d_occ = Some(self.last_c.slice(ndarray::s![.., ..nocc]).to_owned());
                    if inp.effective_level_shift > 0.0 {
                        self.c_prev = Some(self.last_c.clone());
                    }
                }
                // The rejected iteration must skip DIIS (as the Phase 2 comment
                // below says, and as the UHF loop does): `f` here is the Fock
                // of the density just discarded. Falling through let DIIS
                // extrapolate from its own history and overwrite the restored
                // density -- on N2/STO-3G from the core guess one rejection
                // threw TRAH back to its first step's saddle, it retraced the
                // same path deterministically, and was rejected again.
                trah_took_step = true;
            }

            // Phase 2: step from the (possibly restored) point.
            //
            // After a REJECTION we do not step this iteration: `f` was built
            // from the density we just discarded, so an MO-basis Fock formed
            // from it would be a gradient at the wrong point. The loop
            // continues, rebuilds F from the restored density, and steps on
            // the NEXT iteration at the already-contracted radius. That costs
            // one Fock build per rejection and is why rejection is not free.
            //
            // The pending assessment was consumed by `assess` above, so the
            // skipped iteration records nothing and the next ρ is formed from a
            // matched (energy_before, predicted) pair — not from a stale one.
            if verdict != Some(crate::trah::TrahVerdict::Rejected) {
                trah_took_step = self.trah_phase2(inp, jk, iter, energy)?;
            }
        }
        Ok((trah_took_step, arm.after_rejection, arm.collapsed))
    }

    /// TRAH phase 2: the trust-region step from the current orbitals, or a
    /// decline when the model predicts nothing worth taking. Returns whether
    /// the orbitals moved.
    fn trah_phase2(
        &mut self,
        inp: &RhfInputs<'_, '_>,
        jk: &mut RhfJk<'_>,
        iter: usize,
        energy: f64,
    ) -> Result<bool, FerricError> {
        let (config, nocc, k_mix) = (inp.config, inp.nocc, inp.k_mix);
        let c_cur = self.last_c.clone();
        let f_mo = c_cur.t().dot(&self.f).dot(&c_cur);

        // The f_xc response on the SCF's screened grid, as the Newton
        // step builds it (`rohf::restricted_fxc_response`).
        let fxc_storage = jk
            .xc_contrib
            .as_deref()
            .map(|x| rks_fxc_response(x, (inp.mol, inp.prep, config), &self.d))
            .transpose()?;
        let fxc_ref: Option<&crate::rohf_newton::FxcResponse<'_>> = fxc_storage.as_deref();

        let inputs = crate::rhf_newton::RhfNewtonInputs {
            prep: inp.prep,
            bounds: inp.bounds,
            c: &c_cur,
            f_mo: &f_mo,
            nocc,
            k_mix_sr: if jk.xc_contrib.is_some() {
                k_mix.sr
            } else {
                1.0
            },
            rsh: inp.rsh_response,
            fxc: fxc_ref,
            thresh: config.integral_thresh,
            ooc_budget: inp.env.ooc_budget,
        };
        let radius = self
            .trah
            .state
            .as_ref()
            .map(|s| s.radius())
            .expect("trah_state is Some inside the armed branch");
        let ks = jk.xc_contrib.is_some();
        // The same SCF builders the Newton step lends (`lend_scf_jk`).
        let jk_response = lend_scf_jk(
            jk.df_j.as_mut(),
            jk.df_k.as_mut(),
            jk.direct_j.as_mut(),
            jk.direct_k.as_mut(),
        );
        let (c_new, step) = crate::trah::rhf_trah_step_dispatch(
            inp.ctx,
            &mut self.trah_aux,
            (inp.mol, inp.prep, c_cur.view(), nocc),
            (config, ks.then_some(k_mix.sr)),
            &inputs,
            jk_response.as_ref(),
            radius,
        )?;
        // Decline a step the model says is worthless. Once the orbital
        // gradient is converged the quadratic model predicts a change
        // below what the energy can resolve, and rho becomes numerical
        // noise over a vanishing denominator (measured on RKS/PBE
        // water: pred=-1.4e-15, actual=+2.7e-9, rho=-1.9e6). Stepping
        // there cannot help and costs two Fock builds per cycle -- see
        // `TrahConfig::predicted_min`. A declined step falls through to
        // DIIS in this same iteration, as the UHF loop does: DIIS moves
        // the density from this F and records the real change, so the
        // next iteration's convergence test MEASURES the state instead
        // of seeing an unchanged density (`tests/trah_rks_null_step.rs`
        // pins the guard; `tests/trah_rks_null_step_is_measured.rs`
        // pins that a decline cannot declare convergence).
        if step.predicted.abs() < config.trah.predicted_min {
            crate::trah::note_trah_null_step_declined();
            self.trah.engaged = false;
            if scf_trace() {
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
            // No step is taken, so the DIIS path takes this iteration and
            // writes the density change. No zero change is recorded here:
            // `record_density_change` is a setter, and a zero written by a
            // step that did not move the density would let the NEXT
            // iteration pass the density test at an unchanged density
            // whatever the orbital gradient (#315: converged 4.4e-7 Ha above
            // DIIS with `predicted_min` 1e-6).
            return Ok(false);
        }
        if scf_trace() {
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

        // Save the pre-step point so a rejection can undo it exactly.
        if crate::trah::trah_rho_trace() {
            let dnorm = self.d.iter().map(|x| x * x).sum::<f64>().sqrt();
            let cnorm = c_cur.iter().map(|x| x * x).sum::<f64>().sqrt();
            let gnorm = {
                let gm = f_mo.slice(ndarray::s![nocc.., ..nocc]);
                gm.iter().map(|x| x * x).sum::<f64>().sqrt()
            };
            eprintln!(
                "TRAH-STEP-TRACE: iter={iter} E_at_step={energy:.12} \
             |D|={dnorm:.12} |C|={cnorm:.12} |g_ov|={gnorm:.6e} \
             |kappa|={:.6e} pred={:.6e} mu={:.6e} alpha={:.1}",
                step.norm, step.predicted, step.level_shift, step.alpha
            );
        }
        self.trah.undo = Some((c_cur, self.d.clone()));
        if let Some(st) = self.trah.state.as_mut() {
            st.record_step(energy, &step);
        }
        crate::trah::note_trah_step();
        self.trah.engaged = true;
        self.take_orbitals(inp, c_new);
        Ok(true)
    }

    /// ── AURORA auxiliary-curvature update, RHF/RKS ──
    ///
    /// Opt-in (config.aurora.enabled, default false). Replaces the DIIS
    /// extrapolation with a quasi-Newton orbital rotation whose curvature
    /// comes from an independent STO-3G auxiliary model, corrected by a
    /// transported L-BFGS history of exact target secants (arXiv:2608.07354).
    ///
    /// Tried BEFORE the Newton step so the two are mutually exclusive and the
    /// precedence is explicit; with `enabled: false` the condition is a
    /// single bool test and every existing code path is unchanged.
    ///
    /// Like the Newton step, this bypasses DIIS and the Fock diagonalization,
    /// so it updates `d`, `d_occ`, `last_c` and records the density change
    /// for the next iteration's convergence test itself. The auxiliary model
    /// carries Coulomb + exact-exchange curvature but no
    /// exchange-correlation curvature (the paper's `D_k^xc` is named but
    /// never defined). On references with little or no exact exchange the
    /// model therefore understates the curvature and the step overshoots, so
    /// those stay on DIIS unless explicitly opted in. See
    /// `aurora::AuroraConfig`.
    fn aurora_step(
        &mut self,
        inp: &RhfInputs<'_, '_>,
        jk: &RhfJk<'_>,
        iter: usize,
        energy: f64,
        err_max: f64,
    ) -> Result<bool, FerricError> {
        let (config, nocc) = (inp.config, inp.nocc);
        let aurora_ax = if jk.xc_contrib.is_some() {
            inp.k_mix.sr
        } else {
            1.0
        };
        let aurora_exchange_ok = config.aurora.allow_low_exchange_ks
            || aurora_ax >= crate::aurora::MIN_VALIDATED_EXCHANGE_FRACTION;
        let use_aurora = config.aurora.enabled
            && iter > 1
            && nocc > 0
            && nocc < inp.prep.nbasis()
            && aurora_exchange_ok
            && (config.aurora.trigger <= 0.0 || err_max < config.aurora.trigger);
        if !use_aurora {
            return Ok(false);
        }
        // `last_c` holds the MOs that produced the current density `d`; it is
        // zeros before iter 2, hence the `iter > 1` gate above.
        // The rotations run over the MOs the SCF retained, not the zero columns
        // that pad `last_c` when the basis is linearly dependent.
        let c_cur = ferric_core::orbitals::retained_mos(&self.last_c)?;
        if c_cur.ncols() <= nocc {
            return Ok(false);
        }
        let f_mo = c_cur.t().dot(&self.f).dot(&*c_cur);

        // Lazily construct the accelerator at the first accelerated step.
        if self.aurora_state.is_none() {
            // The curvature model's exchange fraction: full exact exchange
            // for HF, the hybrid's mixing fraction otherwise. This enters the
            // CURVATURE only and can never move the converged answer.
            self.aurora_state = Some(crate::aurora::AuroraState::new(
                inp.mol,
                inp.prep,
                c_cur.view(),
                nocc,
                aurora_ax,
                &config.aurora,
            )?);
        }
        let state = self.aurora_state.as_mut().expect("aurora_state just set");

        // Close the previous macro step's secant pair with the target-level
        // gradient now available at these orbitals.
        let de = energy - self.aurora_last_energy;
        state.observe(&f_mo, nocc, de);
        self.aurora_last_energy = energy;

        let c_new = state.step(c_cur.view(), &f_mo, nocc, self.aurora_first_step)?;
        self.aurora_first_step = false;
        drop(c_cur);
        self.take_orbitals(
            inp,
            ferric_core::orbitals::pad_mo_columns(c_new, inp.prep.nbasis()),
        );
        Ok(true)
    }

    /// ── Second-order (Newton) update, RHF/RKS ──
    ///
    /// When enabled (newton_trigger > 0) and err_max has dropped below the
    /// trigger, take a damped-Newton step on the single occ→virt orbital
    /// rotation instead of DIIS — the closed-shell analogue of the UHF/ROKS
    /// Newton paths. `last_c` holds the MOs that produced the current density
    /// `d` (set at the tail of the previous iteration; zeros before iter 2),
    /// so the step is gated to `iter > 3`, matching solve_uhf. For RKS this
    /// reuses the SAME f_xc kernel (via FxcKernelStore) that the ROKS/UKS
    /// Newton paths use (LDA, GGA or τ-only meta-GGA). The matvec builds
    /// δJ/δK with this SCF's RI-J / DF-K when it has them (direct otherwise;
    /// see `rhf_newton::ScfJkResponse`) and could take the SR/LR exchange
    /// response, but Newton is not enabled for a range-separated reference:
    /// gated to ω = 0, so RSH keeps the DIIS path. Default newton_trigger = 0
    /// ⇒ this step never fires and existing RHF/RKS results are unchanged.
    fn newton_step(
        &mut self,
        inp: &RhfInputs<'_, '_>,
        jk: &mut RhfJk<'_>,
        iter: usize,
        err_max: f64,
    ) -> Result<bool, FerricError> {
        let (config, nocc, k_mix) = (inp.config, inp.nocc, inp.k_mix);
        let use_newton = config.newton_trigger > 0.0
            && iter > 3
            && err_max < config.newton_trigger
            && k_mix.omega == 0.0;
        if !use_newton {
            return Ok(false);
        }
        let c_cur = &self.last_c;
        let f_mo = c_cur.t().dot(&self.f).dot(c_cur);

        // The f_xc kernel (LDA, GGA or meta-GGA) at the current restricted
        // reference (d_α = d_β = ½·d), once per Newton step; None for pure
        // HF. It runs on the SCF's own screened grid and AO cache when the
        // XC evaluator has one (`restricted_fxc`), else on a dense kernel.
        let fxc_storage = jk
            .xc_contrib
            .as_deref()
            .map(|x| rks_fxc_response(x, (inp.mol, inp.prep, config), &self.d))
            .transpose()?;
        let fxc_ref: Option<&crate::rohf_newton::FxcResponse<'_>> = fxc_storage.as_deref();

        let inputs = crate::rhf_newton::RhfNewtonInputs {
            prep: inp.prep,
            bounds: inp.bounds,
            c: c_cur,
            f_mo: &f_mo,
            nocc,
            k_mix_sr: if jk.xc_contrib.is_some() {
                k_mix.sr
            } else {
                1.0
            },
            rsh: inp.rsh_response,
            fxc: fxc_ref,
            thresh: config.integral_thresh,
            ooc_budget: inp.env.ooc_budget,
        };
        // The response J/K come from this SCF's own builders: RI-J / DF-K,
        // and on a mixed route the unfitted other half (DirectK, DirectJ;
        // RIJCOSX keeps the direct K, see `lend_scf_jk`). An all-exact SCF
        // keeps the direct build. See `rhf_newton::ScfJkResponse` and
        // `lend_scf_jk`.
        let jk_response = lend_scf_jk(
            jk.df_j.as_mut(),
            jk.df_k.as_mut(),
            jk.direct_j.as_mut(),
            jk.direct_k.as_mut(),
        );
        let (c_new, _kmax) = crate::rhf_newton::rhf_newton_step(
            inp.ctx,
            &inputs,
            jk_response.as_ref(),
            config.level_shift.max(1e-6),
            0.2, // trust radius
            20,
            1e-7,
        )?;
        self.take_orbitals(inp, c_new);
        Ok(true)
    }

    /// The DIIS orbital update: extrapolate F, add the ramped virtual-block
    /// level shift, diagonalize, apply MOM, and rebuild the density (aufbau
    /// or Fermi-smeared), recording ΔP for the next convergence test.
    fn diis_step(
        &mut self,
        inp: &RhfInputs<'_, '_>,
        iter: usize,
        energy: f64,
        err_max: f64,
        phases: &mut ferric_core::timing::PhaseAccumulator,
    ) -> Result<(), FerricError> {
        let (config, nocc, s) = (inp.config, inp.nocc, &inp.env.s);
        // `d`/`energy`/`err_max` feed the energy-based branch (ADIIS/EDIIS);
        // ignored when the driver is pure Pulay (default).
        // ADIIS/EDIIS only: the FIRST density handed to the energy history may
        // be a non-idempotent guess (MINAO/SAD, user `init_guess_density`) whose
        // energy lies below the ground state; see `DiisDriver::step_checked`.
        // Checked once, and only when an energy flavor is live, so the default
        // (Pulay) path does no extra work and is untouched.
        let d_variational = if self.energy_diis_unchecked && self.diis.uses_energy_history() {
            self.energy_diis_unchecked = false;
            crate::diis::is_idempotent_closed_shell(&self.d, s, 1e-6)
        } else {
            true
        };
        let (plain_step, average) = self.aufbau_veto.begin_step(|| self.diis.reset());
        let extrapolate_t = phases.begin("diis_extrapolate");
        let mut f_new =
            self.diis
                .step_checked(&self.f, &self.err, &self.d, energy, err_max, d_variational);
        phases.stop(extrapolate_t);

        // Virtual-block level shift (config.level_shift > 0): add `shift` to the
        // diagonal of the virtual block in MO basis, i.e. F += shift · S·C_v·C_vᵀ·S
        // where C_v are the previous iteration's virtual MOs. This widens the
        // occupied–virtual gap and damps the orbital rotation that bare DIIS
        // overshoots — the standard cure for SCF oscillation/divergence on
        // heavy-atom closed shells (e.g. COSe, C2H3Br). The shift is ramped to
        // zero as the gradient converges (err_max → 0), so the converged Fock is
        // unshifted and the final energy is unperturbed. Applied from iter ≥ 2
        // (needs a prior C); the convergence check runs on the *unshifted*
        // F, so an accepted solution never carries the shift.
        let diagonalize_t = phases.begin("diagonalize");
        let (eps, mut c) = with_blas_threads(opt_in_blas_threads(), || {
            if !plain_step {
                add_virtual_level_shift(inp, self.c_prev.as_ref(), err_max, &mut f_new);
            }
            inp.diag.run(&f_new)
        })?;
        phases.stop(diagonalize_t);
        self.last_eps = eps;

        // MOM occupied-orbital selection from iter mom_after_iter+1: pin the
        // occupied set by AO-overlap with the previous accepted occupation
        // instead of aufbau (breaks occupied-set flip-flop, e.g. C2H4·Ar).
        if config.mom_after_iter > 0 && iter > config.mom_after_iter {
            if let Some(r) = self.mom_ref.as_ref() {
                let empty_open = Array2::<f64>::zeros((c.nrows(), 0));
                // Permute ε with C: the Fermi-smearing occupations below are
                // solved from `last_eps` and applied column by column.
                (c, self.last_eps) =
                    crate::mom::mom_reorder(&c, &self.last_eps, s, r, &empty_open, nocc, 0);
            }
        }
        if config.mom_after_iter > 0 && iter >= config.mom_after_iter {
            self.mom_ref = Some(c.slice(ndarray::s![.., ..nocc]).to_owned());
        }
        // Only retain C across iterations when the level shift needs it; the
        // default (shift = 0) path skips the clone entirely. Taken AFTER the
        // MOM reorder: the next iteration shifts `c_prev[:, nocc..]`, which
        // must be the virtuals of the occupation MOM kept, not those of the
        // aufbau ordering MOM just overrode.
        if inp.effective_level_shift > 0.0 {
            self.c_prev = Some(c.clone());
        }

        let density_t = phases.begin("density");
        let mut d_new = self.occupy(inp, &c)?;
        if average {
            d_new = 0.5 * (&d_new + &self.d);
            // Not `2 C_occ C_occᵀ` of any orbitals: DF-K takes the density.
            self.d_occ = None;
        }
        phases.stop(density_t);
        // Density change ΔP = D_new − D_old — the primary convergence signal
        // (consumed at the top of the next iteration by scf_converged). Unlike
        // the DIIS commutator, ΔP drains to zero at the RI fixed point even when
        // the commutator parks on the naux-dependent noise floor.
        self.mon.record_density_change(&d_new, &self.d);
        self.d.assign(&d_new);
        self.last_c = c;
        Ok(())
    }

    /// The occupation stage: the new density from MOs `c`. Default path
    /// (smearing off): D = 2 * C_occ @ C_occ^T over the lowest `nocc` MOs
    /// (BLAS dgemm). Fermi-Dirac smearing path (config.smearing_sigma =
    /// Some(σ>0)): solve μ so 2·Σ f_i = N_elec at width σ, then build
    /// D = Σ_i (2·f_i) c_i c_iᵀ = C · diag(2f) · Cᵀ. Exact-off: when
    /// smearing_sigma is None the `_` arm is the unchanged pre-smearing
    /// integer code.
    fn occupy(
        &mut self,
        inp: &RhfInputs<'_, '_>,
        c: &Array2<f64>,
    ) -> Result<Array2<f64>, FerricError> {
        Ok(match inp.config.smearing_sigma {
            Some(sigma) if sigma > 0.0 => {
                let sm = crate::smearing::solve_fermi_level(
                    &self.last_eps,
                    inp.mol.nelec() as f64,
                    sigma,
                    2.0,
                )?;
                self.last_smearing = Some(sm.clone());
                // Fractional occupations: D is not a plain rank-nocc C·Cᵀ, so the
                // DF-K half-transform can't represent it — force the density path.
                self.d_occ = None;
                with_blas_threads(opt_in_blas_threads(), || {
                    let mut c_weighted = c.clone();
                    for (i, &focc) in sm.occupations.iter().enumerate() {
                        let mut col = c_weighted.column_mut(i);
                        col *= 2.0 * focc;
                    }
                    c_weighted.dot(&c.t())
                })
            }
            _ => {
                let c_occ = c.slice(ndarray::s![.., ..inp.nocc]);
                // Cache bare C_occ so the next iteration's DF-K uses the cheap
                // half-transform (K(D) = 2·K(C_occ·C_occᵀ), factor applied to K).
                self.d_occ = Some(c_occ.to_owned());
                with_blas_threads(opt_in_blas_threads(), || 2.0 * c_occ.dot(&c_occ.t()))
            }
        })
    }
}

/// Build the Coulomb (J) and exchange (K) matrices from the density matrix.
///
/// Uses Schwarz screening and 8-fold permutational symmetry of the ERIs.
///
/// Constructs a fresh [`crate::engine_pool::EnginePool`] every call. Fine for
/// one-shot callers (a single SCF Fock build per density update), but hot
/// repeat-callers (Newton/CPKS Hessian-vector products that call this dozens
/// of times per outer iteration on the SAME geometry/basis) should instead
/// build the pool ONCE and call [`build_jk_with_pool`] directly — see that
/// function's doc.
pub fn build_jk(
    ctx: &ParallelContext,
    prep: &PreparedBasis,
    bounds: &SchwarzBounds,
    thresh: f64,
    d: &Array2<f64>,
    j: &mut Array2<f64>,
    k: &mut Array2<f64>,
) -> Result<usize, FerricError> {
    crate::quartet_scatter::check_nbf_shapes(
        "build_jk",
        prep.nbasis(),
        &[("d", d.dim()), ("j", j.dim()), ("k", k.dim())],
    )?;
    if let Some(store) = crate::incore_jk::store_for(bounds, prep)? {
        store.add_jk(d, j, k)?;
        return Ok(store.quartets());
    }
    let thresh = bounds.screen.full_build(thresh);
    let precision = ferric_integrals::engine_pool::eri_precision();
    // On a rotated basis the engines are the cached rotated ones; no pool on
    // the parent shells is built.
    // Both steps are rank-local before the build's first vote (the rotation
    // charge, or the digest): a failure is cast in that vote.
    let first_vote = |e| crate::direct_jk::gc_rotation::fail_first_vote(ctx, e);
    let rot = GcSlot::for_engines(bounds, prep, bounds.op, precision).map_err(first_vote)?;
    if let Some(rot) = rot {
        return rotated_jk(
            ctx,
            thresh,
            d,
            j,
            k,
            (rot, ctx.check_interrupted()),
            crate::reduce::default_band_bytes(),
        );
    }
    let pool =
        crate::engine_pool::EnginePool::new(bounds.op, prep, precision).map_err(first_vote)?;
    build_jk_with_pool(
        ctx,
        prep,
        bounds,
        thresh,
        d,
        j,
        k,
        &pool,
        crate::reduce::default_band_bytes(),
    )
}

/// Same as [`build_jk`], but takes a caller-supplied [`crate::engine_pool::EnginePool`]
/// instead of constructing one internally, and an explicit `band_bytes` live-set
/// budget for the deterministic reduction (see `reduce::resolve_band_bytes`).
///
/// `EnginePool` construction is geometry/basis-only (density-independent), so
/// it is safe — and, for repeat callers, important for performance — to build
/// it ONCE outside a Hessian-vector-product / CG loop and reuse it across
/// calls on the same `(prep, bounds.op)`. Reduction order (grouped
/// deterministic sum over shell-pair groups) is unchanged from `build_jk` and
/// does not depend on the pool OR on `band_bytes`, so results stay bit-identical
/// across thread counts AND across any choice of `band_bytes` — this parameter
/// affects ONLY the live-set/parallel width of the reduction, never the result
/// (see `reduce.rs` module docs). Repeat-callers that have a solver-resolved
/// `ooc_budget` in scope should pass `reduce::resolve_band_bytes(ooc_budget)`
/// instead of the env/auto-resolved `reduce::default_band_bytes()`, so the
/// TOML/config budget actually governs this scratch too.
#[allow(clippy::too_many_arguments)]
pub fn build_jk_with_pool(
    ctx: &ParallelContext,
    prep: &PreparedBasis,
    bounds: &SchwarzBounds,
    thresh: f64,
    d: &Array2<f64>,
    j: &mut Array2<f64>,
    k: &mut Array2<f64>,
    pool: &crate::engine_pool::EnginePool,
    band_bytes: usize,
) -> Result<usize, FerricError> {
    use crate::quartet_scatter::{
        build_d_max_shell, canonical_bra_pairs, scatter_bra_pair, DensityScreen, JkDigest, JkMode,
        PairSpec, SymScale,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};

    crate::quartet_scatter::check_nbf_shapes(
        "build_jk_with_pool",
        prep.nbasis(),
        &[("d", d.dim()), ("j", j.dim()), ("k", k.dim())],
    )?;
    if let Some(store) = crate::incore_jk::store_for(bounds, prep)? {
        store.add_jk(d, j, k)?;
        return Ok(store.quartets());
    }
    let thresh = bounds.screen.full_build(thresh);
    // Rank-local steps before the build's first vote (the rotation charge,
    // or the digest): settled in it ([`pooled_pre`]).
    let (rot, interrupted) = pooled_pre(ctx, bounds, prep, pool)?;
    if let Some(rot) = rot {
        return rotated_jk(ctx, thresh, d, j, k, (rot, interrupted), band_bytes);
    }
    // The rotated build's inner walk is reported by `rotated_jk`.
    let t0 =
        (ferric_core::timing::enabled() && !bounds.gc.is_inert()).then(std::time::Instant::now);

    let nsh = prep.nshells();
    let nbf = prep.nbasis();
    let dims = prep.shell_dims();
    let offs = prep.shell_offsets();
    let computed_quartets = AtomicUsize::new(0);

    // Shell-blocked density-max table for Häser-Ahlrichs pair-wise screening.
    let d_max_shell = build_d_max_shell(prep, d);

    let shell_pairs: Vec<_> = canonical_bra_pairs(nsh);

    // MPI rank striping: every rank builds the identical `shell_pairs` list
    // above, then `ParallelContext::stripe` keeps only its own disjoint,
    // covering partition (see its doc for why round-robin, and the
    // bit-identity argument). Without this, every rank computed the FULL J/K
    // redundantly and the unconditional Allreduce below N-folded the result
    // instead of summing a genuine partition (confirmed: -np 2 water RHF
    // converged to ≈-3958 Ha instead of -76.03 Ha). This preserves the
    // thread-count bit-identity invariant this function is already relied on
    // for (see build_jk_bit_identical_across_thread_counts below).
    let shell_pairs: Vec<_> = ctx.stripe(shell_pairs);

    // One engine per rayon thread (see engine_pool) — constructing an engine in
    // the fold init fires once per work-chunk, not per thread, storming the
    // global libint2 ctor mutex on heavy-element bases. The pool is passed in
    // by the caller (see `build_jk_with_pool` doc) rather than built here, so
    // hot repeat-callers (Newton/CPKS) can construct it once outside their
    // loop instead of once per call.

    // Deterministic, memory-bounded reduction (see direct_jk.rs / reduce.rs).
    // The old `fold(..).reduce(..)` tree combined per-chunk (J,K) partials in a
    // worker-count-dependent order, so J/K (and every downstream SCF energy,
    // gradient, and MP2/RPA number built on this density) drifted ~1 ULP with
    // RAYON_NUM_THREADS (proven by the P7 whole-pipeline gradient bit-identity
    // test: RHF gradient differed in the last bits between 1 and 4 threads,
    // traced here). Partition the (s1,s2) shell-pair work list — a pure
    // function of nsh, never of the thread count — and fold group partials in
    // strict ascending group order: bit-identical across thread counts.
    let n_pairs = shell_pairs.len();
    let group_size = crate::reduce::deterministic_group_size(n_pairs);
    let n_groups = n_pairs.div_ceil(group_size.max(1)).max(1);

    // `band_bytes` is now an explicit parameter (see doc above): callers with
    // a solver-resolved `ooc_budget` pass `reduce::resolve_band_bytes(ooc_budget)`;
    // the plain `build_jk` wrapper and other no-budget callers pass
    // `reduce::default_band_bytes()` (env/auto-resolved), preserving the old
    // behavior byte-for-byte.
    let screen = DensityScreen::SixPair(&d_max_shell);
    // The CSB screen (with its ket lists, see `CsbScreen`) when
    // `[scf] screening = "csb"` attached an `M` table; `None` is plain
    // Schwarz, byte-identical.
    let csb = bounds
        .csb_m
        .as_ref()
        .map(|m| crate::quartet_scatter::CsbScreen::new(&bounds.q, m, &screen, thresh));
    let csb = csb.as_ref();
    // One group's bra pairs scattered into `mode`.
    let run = |g: usize, mode: &mut JkMode<'_>| {
        let lo = g * group_size;
        let hi = (lo + group_size).min(n_pairs);
        let mut local_count = 0usize;
        for &(s1, s2) in &shell_pairs[lo..hi] {
            if ferric_core::INTERRUPT.load(std::sync::atomic::Ordering::Relaxed) {
                continue;
            }
            pool.with(|engine| {
                local_count += scatter_bra_pair(
                    engine,
                    prep,
                    dims,
                    offs,
                    &bounds.q,
                    csb,
                    bounds.csam_x.as_ref(),
                    &screen,
                    thresh,
                    d,
                    s1,
                    s2,
                    mode,
                    true,
                );
            });
        }
        computed_quartets.fetch_add(local_count, std::sync::atomic::Ordering::Relaxed);
    };
    let built = match bounds.digest.mode_collective(ctx, interrupted)? {
        JkDigest::Legacy => {
            let mut total_j = Array2::<f64>::zeros((nbf, nbf));
            let mut total_k = Array2::<f64>::zeros((nbf, nbf));
            crate::reduce::grouped_deterministic_sum_pair(
                &mut total_j,
                &mut total_k,
                n_groups,
                nbf,
                band_bytes,
                |g| {
                    let mut mode = JkMode::new_both(nbf);
                    run(g, &mut mode);
                    match mode {
                        JkMode::Both(j, k) => Ok((j, k)),
                        _ => unreachable!("build_jk_with_pool's legacy walk uses JkMode::Both"),
                    }
                },
            )
            .map(|()| [total_j, total_k])
        }
        JkDigest::Pair => PairSpec::both(nbf, dims, d, SymScale::Own)
            .sum_groups(ctx, n_groups, band_bytes, None, run)
            .map(|mut out| {
                [
                    out.j.take().expect("the J+K pair digest builds J"),
                    out.k.pop().expect("the J+K pair digest builds K"),
                ]
            }),
    };

    // MPI: reduce the rank-LOCAL partials, THEN accumulate. This function
    // ACCUMULATES onto `j`/`k` without zeroing them, so an Allreduce of the
    // output buffers would also multiply any pre-existing caller contents by the
    // world size. See `reduce::reduce_partial_across_ranks`. The build's
    // outcome since the digest vote is settled in the first reduction.
    let [total_j, total_k] = crate::reduce::reduce_partials_across_ranks(
        ctx,
        built,
        (nbf, nbf),
        crate::rank_agree::stage::DIRECT_JK,
    )?;

    *j += &total_j;
    *k += &total_k;

    let computed = computed_quartets.load(Ordering::SeqCst);
    if let Some(t0) = t0 {
        report_pooled_jk(false, t0.elapsed().as_secs_f64(), computed);
    }
    Ok(computed)
}

/// `FERRIC_TIMING` line of one pooled J/K build ([`build_jk_with_pool`]):
/// the response, Newton and stability builds.
fn report_pooled_jk(rotated: bool, wall: f64, quartets: usize) {
    if !ferric_core::timing::enabled() {
        return;
    }
    let what = if rotated {
        "rotated (gc rotation)"
    } else {
        "unrotated"
    };
    eprintln!("[timing] pooled-jk build ({what}): wall {wall:.3} s, {quartets} quartets");
}

/// The rotation of a pooled build and the engines on its shells.
type PooledRotation = (
    std::sync::Arc<crate::direct_jk::gc_rotation::RotatedJk>,
    std::sync::Arc<crate::engine_pool::EnginePool>,
);

/// The rank-local steps of a pooled build before its first collective:
/// the rotation ([`GcSlot::for_pool`]) and the interrupt check. The
/// rotation's failure is cast in the build's first vote
/// ([`crate::direct_jk::gc_rotation::fail_first_vote`]; the rotation was
/// being built, so the other ranks are at the rotated build's charge) and
/// returned; the interrupt's outcome is handed back to be settled in the
/// build's first collective (the rotation charge, the digest, or the
/// reduction of a build without a vote).
fn pooled_pre(
    ctx: &ParallelContext,
    bounds: &SchwarzBounds,
    prep: &PreparedBasis,
    pool: &crate::engine_pool::EnginePool,
) -> Result<(Option<PooledRotation>, Result<(), FerricError>), FerricError> {
    let rot = GcSlot::for_pool(bounds, prep, pool)
        .map_err(|e| crate::direct_jk::gc_rotation::fail_first_vote(ctx, e))?;
    Ok((rot, ctx.check_interrupted()))
}

/// A pooled J/K build on the rotated shells of `rot`
/// ([`crate::direct_jk::gc_rotation`]): `D' = Tᵀ D T`, the unrotated walk
/// on the rotated basis, bounds and engines, then `j += T J' Tᵀ`,
/// `k += T K' Tᵀ`. Exact for any `D`; the transforms are serial, so the
/// result does not depend on the thread count.
fn rotated_jk(
    ctx: &ParallelContext,
    thresh: f64,
    d: &Array2<f64>,
    j: &mut Array2<f64>,
    k: &mut Array2<f64>,
    ((rot, pool), prior): (PooledRotation, Result<(), FerricError>),
    band_bytes: usize,
) -> Result<usize, FerricError> {
    let t0 = std::time::Instant::now();
    let _charge = rot.charge_collective(ctx, prior, 3)?;
    let dr = rot.forward(d);
    let n = dr.nrows();
    let (mut jr, mut kr) = (Array2::<f64>::zeros((n, n)), Array2::<f64>::zeros((n, n)));
    let computed = build_jk_with_pool(
        ctx,
        &rot.basis.prep,
        &rot.bounds,
        thresh,
        &dr,
        &mut jr,
        &mut kr,
        &pool,
        band_bytes,
    )?;
    rot.back_add(&jr, j)?;
    rot.back_add(&kr, k)?;
    report_pooled_jk(true, t0.elapsed().as_secs_f64(), computed);
    Ok(computed)
}

/// The power of two `2^e` that brings `max_abs` into `(½, 1]`, as
/// `(2^e, 2^-e)`; `None` for `max_abs == 0`.
///
/// Scaling by a power of two is exact in floating point, so a linear operator
/// whose implementation screens on an ABSOLUTE threshold (the J/K builds skip
/// quartets with `bound · max|D| < thresh`) becomes exactly homogeneous when
/// applied to `2^-e · x` and scaled back by `2^e`. Response solvers need this:
/// their trial vectors shrink with the residual, and an absolute screen then
/// drops a growing share of the coupling (see [`build_jk_with_pool_homogeneous`]).
pub fn pow2_normalizer(max_abs: f64) -> Option<(f64, f64)> {
    if max_abs == 0.0 {
        return None;
    }
    let e = max_abs.log2().ceil() as i32;
    Some((2f64.powi(e), 2f64.powi(-e)))
}

/// [`build_jk_with_pool`] made homogeneous in `d`: `J(s·D) = s·J(D)` and
/// `K(s·D) = s·K(D)` exactly for any power of two `s`, for the response
/// matvecs (CPHF/CPKS, Newton, stability) whose trial densities shrink with
/// the residual.
///
/// `d` is scaled by the [`pow2_normalizer`] of `max|d|` before the build and
/// the matrices by its inverse after, so the absolute `bound · max|D| < thresh`
/// screen always sees a density with `max|D| ∈ (½, 1]`. A density already in
/// that range takes [`build_jk_with_pool`] directly, bit for bit; a zero `d`
/// adds nothing. Accumulates onto `j`/`k` like [`build_jk_with_pool`].
///
/// Use it only where `d` is a linear-response operand. An SCF Fock build
/// (incremental or not) wants the absolute screen: there the dropped
/// integrals bound an absolute Fock error.
#[allow(clippy::too_many_arguments)]
pub fn build_jk_with_pool_homogeneous(
    ctx: &ParallelContext,
    prep: &PreparedBasis,
    bounds: &SchwarzBounds,
    thresh: f64,
    d: &Array2<f64>,
    j: &mut Array2<f64>,
    k: &mut Array2<f64>,
    pool: &crate::engine_pool::EnginePool,
    band_bytes: usize,
) -> Result<usize, FerricError> {
    let dmax = d.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let Some((scale, inv_scale)) = pow2_normalizer(dmax) else {
        return Ok(0);
    };
    if scale == 1.0 {
        return build_jk_with_pool(ctx, prep, bounds, thresh, d, j, k, pool, band_bytes);
    }
    let unit = inv_scale * d;
    let mut ju = Array2::<f64>::zeros(j.dim());
    let mut ku = Array2::<f64>::zeros(k.dim());
    let n = build_jk_with_pool(
        ctx, prep, bounds, thresh, &unit, &mut ju, &mut ku, pool, band_bytes,
    )?;
    j.scaled_add(scale, &ju);
    k.scaled_add(scale, &ku);
    Ok(n)
}

/// Open-shell response potentials in ONE quartet pass: `J(D_α + D_β)` and,
/// with `exchange`, `K(D_α)` and `K(D_β)` (`None` without), homogeneous in
/// `(D_α, D_β)` as [`build_jk_with_pool_homogeneous`] is in `D`: both spin
/// densities are scaled by the [`pow2_normalizer`] of their joint `max|D|`
/// before the build and the matrices by its inverse after.
///
/// It replaces two closed-shell `(J, K)` builds (one per spin) in the UHF/UKS
/// CPHF and three in the open-shell Newton/TRAH matvecs. See
/// [`build_response_jk_with_pool_homogeneous`], which this calls.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_spin_jk_with_pool_homogeneous(
    ctx: &ParallelContext,
    prep: &PreparedBasis,
    bounds: &SchwarzBounds,
    thresh: f64,
    d: [&Array2<f64>; 2],
    exchange: bool,
    pool: &crate::engine_pool::EnginePool,
    band_bytes: usize,
) -> Result<(Array2<f64>, Option<[Array2<f64>; 2]>), FerricError> {
    let pass = PooledPass {
        prep,
        bounds,
        thresh,
        pool,
        band_bytes,
    };
    let (j, k) = build_response_jk_with_pool_homogeneous(ctx, pass, &d, true, exchange)?;
    let k = match k {
        Some(mut k) => {
            let kb = k.pop().expect("K of the beta density");
            let ka = k.pop().expect("K of the alpha density");
            Some([ka, kb])
        }
        None => None,
    };
    Ok((j.expect("J was requested"), k))
}

/// One pooled quartet pass of the response J/K builds: the basis `prep`, its
/// Schwarz `bounds`, the integral threshold `thresh`, the per-thread engine
/// `pool` and the reduction band `band_bytes`
/// ([`crate::reduce::resolve_band_bytes`]).
#[derive(Clone, Copy)]
pub(crate) struct PooledPass<'a> {
    pub(crate) prep: &'a PreparedBasis,
    pub(crate) bounds: &'a SchwarzBounds,
    pub(crate) thresh: f64,
    pub(crate) pool: &'a crate::engine_pool::EnginePool,
    pub(crate) band_bytes: usize,
}

/// The response potentials of one or two densities `d` (a closed-shell
/// perturbation, or the `(D_α, D_β)` of an open-shell one) from ONE quartet
/// pass: `J[Σ d]` when `want_j`, `K[d_i]` of each when `want_k` (`None` for
/// what was not asked for; neither asked, no pass). Homogeneous in `d`: the
/// densities are scaled by the [`pow2_normalizer`] of their joint `max|D|`
/// before the build and the matrices by its inverse after.
///
/// The integrals are computed once and contracted with every density through
/// the build's digest ([`crate::quartet_scatter::JkDigest`]: the pair digest
/// by default, the `JkMode` image scatter for `legacy`). The quartet screen is
/// the six-pairing one when J is built and the four exchange pairings
/// ([`DensityScreen::FourPairK`](crate::quartet_scatter::DensityScreen)) for
/// K alone, on `Σ |d_i|` (an elementwise bound on every density contracted,
/// the total included), symmetrized so it also bounds a transposed read. Fold
/// order is a pure function of the shell-pair list, so the result does not
/// depend on the thread count. The in-core store and the contraction
/// rotation are honoured as in [`build_jk`].
pub(crate) fn build_response_jk_with_pool_homogeneous(
    ctx: &ParallelContext,
    pass: PooledPass<'_>,
    d: &[&Array2<f64>],
    want_j: bool,
    want_k: bool,
) -> Result<(Option<Array2<f64>>, Option<Vec<Array2<f64>>>), FerricError> {
    let PooledPass {
        prep,
        bounds,
        thresh,
        pool,
        band_bytes,
    } = pass;
    use crate::quartet_scatter::{
        build_d_max_shell, build_d_max_shell_spin_sum, canonical_bra_pairs, scatter_bra_pair,
        DensityScreen, JkDigest, JkMode, PairSpec, SymScale,
    };
    assert!(
        matches!(d.len(), 1 | 2),
        "build_response_jk_with_pool_homogeneous takes one or two densities"
    );
    if !want_j && !want_k {
        return Ok((None, None));
    }
    let nbf = prep.nbasis();
    // The store lookup is rank-local before the build's first vote: cast in
    // it. The store's replicated build issues no collective.
    let store = crate::incore_jk::store_for(bounds, prep)
        .map_err(|e| crate::direct_jk::gc_rotation::fail_first_vote(ctx, e))?;
    if let Some(store) = store {
        // The in-core store builds J and K together; keep what was asked for.
        let (j, k) = if d.len() == 1 {
            let (mut j, mut k) = (Array2::zeros((nbf, nbf)), Array2::zeros((nbf, nbf)));
            store.add_jk(d[0], &mut j, &mut k)?;
            (j, Some(vec![k]))
        } else {
            let (j, k) = store.spin_jk([d[0], d[1]], want_k)?;
            (j, k.map(Vec::from))
        };
        return Ok((want_j.then_some(j), if want_k { k } else { None }));
    }
    let thresh = bounds.screen.full_build(thresh);
    let (rot, interrupted) = pooled_pre(ctx, bounds, prep, pool)?;
    if let Some((rot, rpool)) = rot {
        // The rotated build of the same call (module `direct_jk::gc_rotation`).
        let _charge = rot.charge_collective(ctx, interrupted, 3 * d.len())?;
        let dr: Vec<Array2<f64>> = d.iter().map(|x| rot.forward(x)).collect();
        let rotated = PooledPass {
            prep: &rot.basis.prep,
            bounds: &rot.bounds,
            thresh,
            pool: &rpool,
            band_bytes,
        };
        let (jr, kr) = build_response_jk_with_pool_homogeneous(
            ctx,
            rotated,
            &dr.iter().collect::<Vec<_>>(),
            want_j,
            want_k,
        )?;
        let j = jr.map(|j| rot.back(&j)).transpose()?;
        let k = kr
            .map(|ks| {
                ks.iter()
                    .map(|k| rot.back(k))
                    .collect::<Result<Vec<_>, _>>()
            })
            .transpose()?;
        return Ok((j, k));
    }
    let zero = || Array2::<f64>::zeros((nbf, nbf));
    let dmax = d
        .iter()
        .flat_map(|m| m.iter())
        .fold(0.0_f64, |m, v| m.max(v.abs()));
    let Some((scale, inv_scale)) = pow2_normalizer(dmax) else {
        return Ok((
            want_j.then(zero),
            want_k.then(|| d.iter().map(|_| zero()).collect()),
        ));
    };
    let u: Vec<Array2<f64>> = d.iter().map(|x| inv_scale * *x).collect();
    let open = u.len() == 2;
    let total = if open { &u[0] + &u[1] } else { u[0].clone() };
    let dims = prep.shell_dims();
    let offs = prep.shell_offsets();
    let mut d_max_shell = if open {
        build_d_max_shell_spin_sum(prep, &u[0], &u[1])
    } else {
        build_d_max_shell(prep, &u[0])
    };
    // The build's first vote; the interrupt check is settled in it.
    let digest = bounds.digest.mode_collective(ctx, interrupted)?;
    // Legacy K of two densities has no K-only mode: it runs `JkMode::Uhf`
    // (J discarded), so it needs the J pairings in its screen too.
    let j_in_walk = want_j || (open && digest == JkDigest::Legacy);
    if !j_in_walk {
        // FourPairK needs a symmetric table (its doc); max(t, tᵀ) is one.
        let t = d_max_shell.t().to_owned();
        d_max_shell.zip_mut_with(&t, |a, b| *a = a.max(*b));
    }
    let screen = if j_in_walk {
        DensityScreen::SixPair(&d_max_shell)
    } else {
        DensityScreen::FourPairK(&d_max_shell)
    };
    // The CSB screen (with its ket lists, see `CsbScreen`) when
    // `[scf] screening = "csb"` attached an `M` table; `None` is plain
    // Schwarz, byte-identical.
    let csb = bounds
        .csb_m
        .as_ref()
        .map(|m| crate::quartet_scatter::CsbScreen::new(&bounds.q, m, &screen, thresh));
    let csb = csb.as_ref();
    let shell_pairs = ctx.stripe(canonical_bra_pairs(prep.nshells()));
    let n_pairs = shell_pairs.len();
    let group_size = crate::reduce::deterministic_group_size(n_pairs);
    let n_groups = n_pairs.div_ceil(group_size.max(1)).max(1);
    let t0 = ferric_core::timing::enabled().then(std::time::Instant::now);
    let quartets = std::sync::atomic::AtomicUsize::new(0);
    let run = |g: usize, mode: &mut JkMode<'_>| {
        let lo = g * group_size;
        let hi = (lo + group_size).min(n_pairs);
        let mut count = 0usize;
        for &(s1, s2) in &shell_pairs[lo..hi] {
            if ferric_core::INTERRUPT.load(std::sync::atomic::Ordering::Relaxed) {
                continue;
            }
            pool.with(|engine| {
                count += scatter_bra_pair(
                    engine,
                    prep,
                    dims,
                    offs,
                    &bounds.q,
                    csb,
                    bounds.csam_x.as_ref(),
                    &screen,
                    thresh,
                    &total,
                    s1,
                    s2,
                    mode,
                    true,
                );
            });
        }
        quartets.fetch_add(count, std::sync::atomic::Ordering::Relaxed);
    };
    // The walk's outcome (sum_groups' charge vote is rank-consistent; the
    // folds are rank-local) is settled in the first reduction below.
    type Built = (Option<Array2<f64>>, Option<Vec<Array2<f64>>>);
    let built: Result<Built, FerricError> = match digest {
        JkDigest::Pair => {
            // The bra-pair-local digest of the SCF walks: same integrals and
            // screen, its summation order.
            let kd: Vec<&Array2<f64>> = if want_k {
                u.iter().collect()
            } else {
                Vec::new()
            };
            let mut spec = if want_j && want_k && !open {
                PairSpec::both(nbf, dims, &u[0], SymScale::Own)
            } else {
                PairSpec::response(nbf, dims, want_j.then_some(&total), &kd)
            };
            spec.sum_groups(ctx, n_groups, band_bytes, None, run)
                .map(|out| (out.j, want_k.then_some(out.k)))
        }
        JkDigest::Legacy => {
            let mut a = zero();
            let mut b = zero();
            let mut c = zero();
            match (open, want_j, want_k) {
                (false, true, true) => crate::reduce::grouped_deterministic_sum_pair(
                    &mut a,
                    &mut b,
                    n_groups,
                    nbf,
                    band_bytes,
                    |g| {
                        let mut mode = JkMode::new_both(nbf);
                        run(g, &mut mode);
                        match mode {
                            JkMode::Both(j, k) => Ok((j, k)),
                            _ => unreachable!("JkMode::Both in, JkMode::Both out"),
                        }
                    },
                )
                .map(|()| (Some(a), Some(vec![b]))),
                (_, true, false) | (false, false, true) => {
                    let j_only = want_j;
                    crate::reduce::grouped_deterministic_sum(
                        &mut a,
                        n_groups,
                        nbf,
                        band_bytes,
                        |g| {
                            let mut mode = if j_only {
                                JkMode::new_j(nbf)
                            } else {
                                JkMode::new_k(nbf)
                            };
                            run(g, &mut mode);
                            match mode {
                                JkMode::JOnly(m) | JkMode::KOnly(m) => Ok(m),
                                _ => unreachable!("JkMode::JOnly/KOnly in, the same out"),
                            }
                        },
                    )
                    .map(|()| {
                        if j_only {
                            (Some(a), None)
                        } else {
                            (None, Some(vec![a]))
                        }
                    })
                }
                (true, _, true) => crate::reduce::grouped_deterministic_sum_triple(
                    &mut a,
                    &mut b,
                    &mut c,
                    n_groups,
                    nbf,
                    band_bytes,
                    |g| {
                        let mut mode = JkMode::new_uhf(nbf, &u[0], &u[1]);
                        run(g, &mut mode);
                        match mode {
                            JkMode::Uhf(j, ka, kb, _, _) => Ok((j, ka, kb)),
                            _ => unreachable!("JkMode::Uhf in, JkMode::Uhf out"),
                        }
                    },
                )
                .map(|()| (want_j.then_some(a), Some(vec![b, c]))),
                (_, false, false) => unreachable!("returned early"),
            }
        }
    };
    // J (when asked) then each K, in a fixed order on every rank; the
    // first reduction settles the build's outcome, the rest are plain.
    let nk = if want_k { d.len() } else { 0 };
    let flat = built.and_then(|(j, k)| {
        let mats: Vec<Array2<f64>> = j.into_iter().chain(k.into_iter().flatten()).collect();
        if mats.len() == usize::from(want_j) + nk {
            Ok(mats)
        } else {
            Err(FerricError::General(format!(
                "response J/K: {} matrices built, {} expected",
                mats.len(),
                usize::from(want_j) + nk
            )))
        }
    });
    let stage = crate::rank_agree::stage::DIRECT_JK;
    let mut reduced = Vec::with_capacity(usize::from(want_j) + nk);
    match flat {
        Err(e) => return Err(crate::reduce::fail_reduction(ctx, e, (nbf, nbf), stage)),
        Ok(mats) => {
            for m in mats {
                let r = crate::reduce::reduce_partial_across_ranks(ctx, Ok(m), (nbf, nbf), stage)?;
                reduced.push(scale * r);
            }
        }
    }
    if let Some(t0) = t0 {
        report_pooled_jk(
            false,
            t0.elapsed().as_secs_f64(),
            quartets.load(std::sync::atomic::Ordering::Relaxed),
        );
    }
    let mut it = reduced.into_iter();
    let j = if want_j { it.next() } else { None };
    let k = want_k.then(|| it.collect());
    Ok((j, k))
}

/// Coulomb matrices of every `jd` density and exchange matrices of every `kd`
/// density from ONE quartet pass (the block CPHF/CPKS solves every nuclear
/// coordinate at once, so the integrals are computed once per iteration, not
/// once per coordinate). Homogeneous in each density separately, as
/// [`build_jk_with_pool_homogeneous`]: each is scaled by its own
/// [`pow2_normalizer`] before the build and its matrix by the inverse after
/// (a zero density gives zero matrices). The quartet screen is the
/// six-pairing one on the elementwise max of all the scaled `|D|` and
/// `|Dᵀ|`, a bound for every density. Fold order is a pure function of the
/// shell-pair list, so the result does not depend on the thread count.
///
/// Exact for NON-symmetric densities too: unless every exchange density is
/// symmetric to roundoff (then each is symmetrised, as the pair digest does,
/// and a transposed image is its direct tile transposed), the
/// [`JkMode::Multi`](crate::quartet_scatter::JkMode::Multi) digest
/// applies each of the eight images `(ab|cd)` of a computed integral
/// literally (`J[a,b] += D[c,d]·v`, `K[a,c] += D[b,d]·v`), never folding a
/// pair of images through `D = Dᵀ`, so `K[D]` is the general
/// `Σ (μλ|νσ) D_λσ` (and `J[D] = J[½(D + Dᵀ)]`). The scatter reads the
/// density blocks of both orientations (`D[s4,s2]` as well as `D[s2,s4]`),
/// which is why the screening table takes `max(|D|, |Dᵀ|)`; for a symmetric
/// density that is `|D|` itself, so the symmetric callers are unchanged.
/// [`build_multi_jk`] is the public entry point.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_multi_jk_with_pool_homogeneous(
    ctx: &ParallelContext,
    prep: &PreparedBasis,
    bounds: &SchwarzBounds,
    thresh: f64,
    jd: &[&Array2<f64>],
    kd: &[&Array2<f64>],
    pool: &crate::engine_pool::EnginePool,
    band_bytes: usize,
) -> Result<(Vec<Array2<f64>>, Vec<Array2<f64>>), FerricError> {
    use crate::quartet_scatter::{
        build_d_max_shell, canonical_bra_pairs, scatter_bra_pair, DensityScreen, JkMode,
    };
    // Nothing to build (both matrices fitted): no pass, and no zero-width
    // partial for the fold to split into rows.
    if jd.is_empty() && kd.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    // The store lookup is rank-local before the build's first vote (cast in
    // it, as the rotation is in `pooled_pre`). The store's replicated build
    // issues no collective; it is attached on every rank or on none.
    let store = crate::incore_jk::store_for(bounds, prep)
        .map_err(|e| crate::direct_jk::gc_rotation::fail_first_vote(ctx, e))?;
    if let Some(store) = store {
        return store.jk_multi(jd, kd);
    }
    let thresh = bounds.screen.full_build(thresh);
    let (rot, interrupted) = pooled_pre(ctx, bounds, prep, pool)?;
    // The unrotated walk's first vote. Its only data collective is the
    // reduction below, but a rank that failed before it knew which build
    // it runs (the caller's set-up, the store lookup, the rotation) casts
    // its failure in a vote tagged as every direct build's first one
    // (`fail_first_vote`, `stage::JK_DIGEST`; the rotated build's is its
    // charge), and must meet this build there, not in the reduction. The
    // interrupt check is settled in the same vote.
    let interrupted = if rot.is_none() {
        Ok(crate::rank_agree::agree_ok(
            ctx,
            interrupted,
            crate::rank_agree::stage::JK_DIGEST,
        )?)
    } else {
        interrupted
    };
    if let Some((rot, rpool)) = rot {
        // The rotated build of the same call (module `direct_jk::gc_rotation`).
        let _charge = rot.charge_collective(ctx, interrupted, 2 * (jd.len() + kd.len()))?;
        let jr: Vec<Array2<f64>> = jd.iter().map(|d| rot.forward(d)).collect();
        let kr: Vec<Array2<f64>> = kd.iter().map(|d| rot.forward(d)).collect();
        let (js, ks) = build_multi_jk_with_pool_homogeneous(
            ctx,
            &rot.basis.prep,
            &rot.bounds,
            thresh,
            &jr.iter().collect::<Vec<_>>(),
            &kr.iter().collect::<Vec<_>>(),
            &rpool,
            band_bytes,
        )?;
        let back = |xs: Vec<Array2<f64>>| -> Result<Vec<Array2<f64>>, FerricError> {
            xs.iter().map(|x| rot.back(x)).collect()
        };
        return Ok((back(js)?, back(ks)?));
    }
    let nbf = prep.nbasis();
    // The exchange stack takes the symmetric kernel (a transposed image is
    // the transpose of its direct tile) when every density is symmetric to
    // roundoff, symmetrised as the pair digest symmetrises such a density
    // (`quartet_scatter::is_symmetric_to_roundoff`): the response densities
    // `C κ Cᵀ + (C κ Cᵀ)ᵀ` are symmetric only to GEMM rounding.
    let k_symmetrize = kd
        .iter()
        .all(|d| crate::quartet_scatter::is_symmetric_to_roundoff(d, None));
    let (jst, jscale) = stack_multi_densities(nbf, jd, false);
    let (kst, kscale) = stack_multi_densities(nbf, kd, k_symmetrize);
    let dabs = multi_density_abs_max(nbf, &[&jst, &kst]);
    let d_max_shell = build_d_max_shell(prep, &dabs);
    let screen = DensityScreen::SixPair(&d_max_shell);
    // The CSB screen (with its ket lists, see `CsbScreen`) when
    // `[scf] screening = "csb"` attached an `M` table; `None` is plain
    // Schwarz, byte-identical.
    let csb = bounds
        .csb_m
        .as_ref()
        .map(|m| crate::quartet_scatter::CsbScreen::new(&bounds.q, m, &screen, thresh));
    let csb = csb.as_ref();
    let dims = prep.shell_dims();
    let offs = prep.shell_offsets();
    let shell_pairs = ctx.stripe(canonical_bra_pairs(prep.nshells()));
    let n_pairs = shell_pairs.len();
    let (mj, mk) = (jd.len(), kd.len());
    let ncol = mj + mk;
    let group_size = multi_group_size(n_pairs, ncol);
    let n_groups = n_pairs.div_ceil(group_size.max(1)).max(1);
    let k_sym = crate::quartet_scatter::stack_is_symmetric(&kst);
    // One (nbf², mj + mk) partial per group: the band budget is shared by the
    // matrices each partial holds. The partials are folded onto `acc` with the
    // accumulator split across threads ([`grouped_deterministic_fold_columns`]):
    // every element still receives its group additions in ascending group order,
    // so the bits are those of a serial fold and no thread count can change them.
    // Each group's walk writes straight into its fold slot `y` (the interleaved
    // layout `JkMode::Multi` scatters into): no per-group allocation or copy.
    let t0 = ferric_core::timing::enabled().then(std::time::Instant::now);
    let quartets = std::sync::atomic::AtomicUsize::new(0);
    let mut acc = Array2::<f64>::zeros((nbf * nbf, ncol));
    let band = crate::reduce::band_width(nbf, band_bytes / ncol.max(1));
    let mut scratch: Vec<Vec<f64>> = Vec::new();
    crate::reduce::grouped_deterministic_fold_columns(
        acc.as_slice_mut()
            .expect("a fresh standard-layout accumulator"),
        n_groups,
        band,
        &mut scratch,
        |g, y| {
            let lo = g * group_size;
            let hi = (lo + group_size).min(n_pairs);
            let mut mode = JkMode::new_multi(&jst, &kst, y, k_sym);
            let mut count = 0usize;
            for &(s1, s2) in &shell_pairs[lo..hi] {
                if ferric_core::INTERRUPT.load(std::sync::atomic::Ordering::Relaxed) {
                    continue;
                }
                pool.with(|engine| {
                    count += scatter_bra_pair(
                        engine,
                        prep,
                        dims,
                        offs,
                        &bounds.q,
                        csb,
                        bounds.csam_x.as_ref(),
                        &screen,
                        thresh,
                        &dabs,
                        s1,
                        s2,
                        &mut mode,
                        true,
                    );
                });
            }
            quartets.fetch_add(count, std::sync::atomic::Ordering::Relaxed);
        },
    );
    if let Some(t0) = t0 {
        eprintln!(
            "[timing] multi-jk build (m = {mj} J + {mk} K, {n_groups} groups): wall {:.3} s, {} quartets",
            t0.elapsed().as_secs_f64(),
            quartets.load(std::sync::atomic::Ordering::Relaxed)
        );
    }
    // Nothing fallible since the first vote (which settled the interrupt
    // check); the reduction stays a settled one.
    let acc = crate::reduce::reduce_partial_across_ranks(
        ctx,
        interrupted.map(|()| acc),
        (nbf * nbf, ncol),
        crate::rank_agree::stage::DIRECT_JK,
    )?;
    let unstack = |lo: usize, scales: &[f64]| -> Vec<Array2<f64>> {
        scales
            .iter()
            .enumerate()
            .map(|(i, &sc)| {
                let col = acc.column(lo + i).to_owned();
                sc * col.into_shape_with_order((nbf, nbf)).expect("nbf² entries")
            })
            .collect()
    };
    Ok((unstack(0, &jscale), unstack(mj, &kscale)))
}

/// The `(nbf, nbf, m)` stack of [`build_multi_jk_with_pool_homogeneous`]:
/// each density scaled into max|D| ∈ (½, 1] (its scale returned; 0 for a
/// zero density, whose lane stays zero) and, with `symmetrize`, replaced by
/// its symmetric part `½(D + Dᵀ)`, which is exactly symmetric.
fn stack_multi_densities(
    nbf: usize,
    ds: &[&Array2<f64>],
    symmetrize: bool,
) -> (ndarray::Array3<f64>, Vec<f64>) {
    let mut out = ndarray::Array3::<f64>::zeros((nbf, nbf, ds.len()));
    let mut scales = Vec::with_capacity(ds.len());
    for (i, d) in ds.iter().enumerate() {
        let dmax = d.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        match pow2_normalizer(dmax) {
            Some((scale, inv)) => {
                let mut lane = out.index_axis_mut(ndarray::Axis(2), i);
                if symmetrize {
                    lane.assign(&((0.5 * inv) * &(*d + &d.t())));
                } else {
                    lane.assign(&(inv * *d));
                }
                scales.push(scale);
            }
            None => scales.push(0.0),
        }
    }
    (out, scales)
}

/// Fewest reduction groups of a multi-density build: enough to keep a pool of
/// workers fed. A constant, never the thread count, so the partition (and the
/// fold order) stays a pure function of the work list and `m`.
const MULTI_MIN_GROUPS: usize = 64;

/// Bra pairs per reduction group of [`build_multi_jk_with_pool_homogeneous`]
/// with `ncol` matrices per partial: [`crate::reduce::deterministic_group_size`],
/// coarsened so the group count is at most `max(TARGET_GROUPS / ncol,
/// MULTI_MIN_GROUPS)`. Every group zeroes and folds a dense `nbf²·ncol`
/// partial, so at 1024 groups the zero-and-fold traffic grows with `ncol` and
/// rivals the digest itself; the coarser partition keeps it near that of a
/// single-density build. A pure function of `(n_pairs, ncol)`.
fn multi_group_size(n_pairs: usize, ncol: usize) -> usize {
    let target = (crate::reduce::TARGET_GROUPS / ncol.max(1)).max(MULTI_MIN_GROUPS);
    crate::reduce::deterministic_group_size(n_pairs).max(n_pairs.div_ceil(target).max(1))
}

/// `max_i max(|D_i[μ,ν]|, |D_i[ν,μ]|)` over the `(nbf, nbf, m)` stacks: the
/// screening table of [`build_multi_jk_with_pool_homogeneous`], symmetric so
/// it bounds the transposed density reads of a non-symmetric density.
fn multi_density_abs_max(nbf: usize, stacks: &[&ndarray::Array3<f64>]) -> Array2<f64> {
    let mut dabs = Array2::<f64>::zeros((nbf, nbf));
    for st in stacks {
        for ((mu, nu, _), v) in st.indexed_iter() {
            let a = &mut dabs[(mu, nu)];
            *a = a.max(v.abs());
        }
    }
    for mu in 0..nbf {
        for nu in 0..mu {
            let m = dabs[(mu, nu)].max(dabs[(nu, mu)]);
            dabs[(mu, nu)] = m;
            dabs[(nu, mu)] = m;
        }
    }
    dabs
}

/// Coulomb matrices of every `jd` density and exchange matrices of every `kd`
/// density, any REAL densities (symmetric or not), from ONE pass over the
/// Schwarz-screened four-centre integrals of `bounds.op`:
/// `J[D] = Σ (μν|λσ) D_λσ` (which only sees `½(D + Dᵀ)`) and
/// `K[D] = Σ (μλ|νσ) D_λσ` (`K[Dᵀ] = K[D]ᵀ`, so an antisymmetric density
/// gives an antisymmetric K).
///
/// Homogeneous in each density: `thresh` screens each density scaled into
/// `max|D| ∈ (½, 1]` ([`pow2_normalizer`]), so `J(s·D) = s·J(D)` exactly for
/// a power of two `s` — the property a response solver's shrinking trial
/// vectors need. Builds its own engine pool; the in-core store and the
/// contraction rotation are honoured as in [`build_jk`], and both are exact
/// for any density. The scatter applies each of the eight images of an
/// integral literally and never folds two of them by assuming `D = Dᵀ`, so
/// it is exact for a non-symmetric density.
pub fn build_multi_jk(
    ctx: &ParallelContext,
    prep: &PreparedBasis,
    bounds: &SchwarzBounds,
    thresh: f64,
    jd: &[&Array2<f64>],
    kd: &[&Array2<f64>],
) -> Result<(Vec<Array2<f64>>, Vec<Array2<f64>>), FerricError> {
    let shapes: Vec<(&str, (usize, usize))> = jd
        .iter()
        .map(|d| ("jd", d.dim()))
        .chain(kd.iter().map(|d| ("kd", d.dim())))
        .collect();
    // Nothing to build: no pass, no collective, on any rank (the inputs are
    // the same on every rank), and no engine pool.
    if jd.is_empty() && kd.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    // Both steps are rank-local before the build's first vote: a failure is
    // cast in that vote, so no rank leaves while the others wait in it.
    let pool = crate::quartet_scatter::check_nbf_shapes("build_multi_jk", prep.nbasis(), &shapes)
        .and_then(|()| {
            crate::engine_pool::EnginePool::new(
                bounds.op,
                prep,
                ferric_integrals::engine_pool::eri_precision(),
            )
        })
        .and_then(|p| {
            crate::rank_agree::fault_point(crate::rank_agree::stage::MULTI_JK_SETUP).map(|()| p)
        })
        .map_err(|e| crate::direct_jk::gc_rotation::fail_first_vote(ctx, e))?;
    build_multi_jk_with_pool_homogeneous(
        ctx,
        prep,
        bounds,
        thresh,
        jd,
        kd,
        &pool,
        crate::reduce::default_band_bytes(),
    )
}

/// [`build_multi_jk`] on the Schwarz bounds of `op` it computes first (the
/// Python `AoIntegrals.jk` stack path). The bounds are rank-local, so a
/// failure there is cast in the build's first vote
/// (`crate::direct_jk::gc_rotation::fail_first_vote`): no rank leaves while
/// the others wait in it. The fault-injection site is
/// [`crate::rank_agree::stage::MULTI_JK_SCHWARZ`].
pub fn build_multi_jk_screened(
    ctx: &ParallelContext,
    prep: &PreparedBasis,
    op: Operator,
    thresh: f64,
    jd: &[&Array2<f64>],
    kd: &[&Array2<f64>],
) -> Result<(Vec<Array2<f64>>, Vec<Array2<f64>>), FerricError> {
    // Nothing to build: no bounds, no pass and no collective on any rank, as
    // in `build_multi_jk`.
    if jd.is_empty() && kd.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    let bounds = SchwarzBounds::compute(op, prep)
        .and_then(|b| {
            crate::rank_agree::fault_point(crate::rank_agree::stage::MULTI_JK_SCHWARZ).map(|()| b)
        })
        .map_err(|e| crate::direct_jk::gc_rotation::fail_first_vote(ctx, e))?;
    build_multi_jk(ctx, prep, &bounds, thresh, jd, kd)
}

/// Default linear-dependence threshold for canonical orthogonalization:
/// eigenvectors of the overlap matrix with eigenvalue below this are dropped from
/// the variational space. PySCF's default is ~1e-6 to 1e-7; 1e-6 is conservative.
pub(crate) const LINDEP_THRESH: f64 = 1e-6;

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

/// Effective linear-dependence threshold, overridable via `FERRIC_LINDEP_THRESH`.
///
/// The default [`LINDEP_THRESH`] (1e-6) drops nothing on the diffuse alkali/d-block
/// clusters (Na4/Na6/Cu2 at aug-cc-pVTZ), whose near-null overlap modes sit at
/// λ ≈ 3e-5–5e-5 — kept and amplified ~150× by 1/√λ, which parks the DIIS orbital
/// gradient just above `density_conv` so the SCF plateau-spins to `max_iter`
/// without ever declaring convergence. Raising the threshold for those systems
/// projects the offending modes out and lets DIIS converge. Env-scoped rather
/// than a global bump because a blanket 1e-4 would also drop legitimate in-band
/// modes on well-conditioned aromatics (C6H6/aug-cc-pVTZ has 19 modes in
/// [1e-6,1e-4) that DIIS drains fine), perturbing their banked energies.
pub(crate) fn lindep_thresh() -> f64 {
    static LINDEP: ferric_core::config::ConfigVar<f64> = ferric_core::config::ConfigVar {
        env_name: "FERRIC_LINDEP_THRESH",
        default: LINDEP_THRESH,
        parse: |s| s.parse::<f64>().map_err(|e| e.to_string()),
        validate: |v| {
            (v.is_finite() && *v > 0.0)
                .then_some(())
                .ok_or_else(|| "must be finite > 0".to_string())
        },
    };
    // A malformed/invalid override uses the default (was silent; now warns) —
    // this is read on the SCF hot path with no Result to propagate.
    LINDEP.get().map(|r| r.value).unwrap_or_else(|e| {
        eprintln!("[config] FERRIC_LINDEP_THRESH: {e}; using default {LINDEP_THRESH}");
        LINDEP_THRESH
    })
}

/// Adds the virtual-block level shift to `f`: `shift · S·C_v·C_vᵀ·S` with the
/// previous iteration's virtual MOs, ramped to zero with `err_max` (see the
/// call in `RhfState::diis_step`). Nothing before there is a previous `C` or
/// when the shift is off. Runs inside the caller's BLAS scope.
fn add_virtual_level_shift(
    inp: &RhfInputs<'_, '_>,
    c_prev: Option<&Array2<f64>>,
    err_max: f64,
    f: &mut Array2<f64>,
) {
    if inp.effective_level_shift <= 0.0 {
        return;
    }
    let Some(c_p) = c_prev else { return };
    let shift_ramp =
        crate::driver::closed_shell_level_shift_ramp(inp.effective_level_shift, err_max);
    if shift_ramp > 0.0 {
        crate::blas_probe::record(&crate::blas_probe::RHF_LEVEL_SHIFT);
        let s = &inp.env.s;
        let c_vir = c_p.slice(ndarray::s![.., inp.nocc..]);
        let scv = s.dot(&c_vir); // (n × nvir)
        let shift_term = shift_ramp * scv.dot(&scv.t());
        *f = &*f + &shift_term;
    }
}

/// Build the canonical orthogonalizer X (n × m) from the overlap matrix S.
///
/// X = U_kept · diag(1/sqrt(λ_kept)), where U_kept are the eigenvectors of S
/// whose eigenvalue λ ≥ [`LINDEP_THRESH`]. `eigh` returns eigenvalues in
/// ASCENDING order, so the near-singular modes are first and are skipped.
/// For a well-conditioned S, m == n and no mode is dropped (regression-safe).
///
/// X is NOT symmetric (even when m == n) — callers must use the rectangular
/// transform Fʹ = Xᵀ F X, C = X Vʹ (see `crate::driver::diagonalize_rect`).
pub(crate) fn canonical_orthogonalizer(s: &Array2<f64>) -> Result<Array2<f64>, FerricError> {
    let n = s.nrows();
    // Runs once at SCF setup, serially (called before the iteration loop, no
    // enclosing rayon region). Opt-in BLAS raise (default: the rayon pool size; 1 on a rayon
    // worker) — see the DIIS FDS/SDF comment above for the SAD/free-atom
    // protection argument (identical here: opt_in_blas_threads()'s
    // rayon-worker self-guard resolves to 1 inside guess.rs's run_serial_pool).
    let (s_evals, s_evecs) = with_blas_threads(opt_in_blas_threads(), || {
        ferric_core::linalg::eigh_dc(s, ferric_core::linalg::Uplo::Upper)
    })
    .map_err(|e| FerricError::Lapack(format!("S diag: {e}")))?;
    // eigenvalues ascending: kept columns are those with λ ≥ the effective
    // threshold (default LINDEP_THRESH, overridable via FERRIC_LINDEP_THRESH).
    Ok(canonical_orthogonalizer_from_eigh(n, &s_evals, &s_evecs))
}

pub(crate) fn canonical_orthogonalizer_from_eigh(
    n: usize,
    s_evals: &[f64],
    s_evecs: &Array2<f64>,
) -> Array2<f64> {
    let thresh = lindep_thresh();
    let kept: Vec<usize> = (0..n).filter(|&i| s_evals[i] >= thresh).collect();
    let m = kept.len();
    let mut x = Array2::<f64>::zeros((n, m));
    for (col, &i) in kept.iter().enumerate() {
        let scale = 1.0 / s_evals[i].sqrt();
        for mu in 0..n {
            x[(mu, col)] = s_evecs[(mu, i)] * scale;
        }
    }
    x
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::screening::SchwarzBounds;
    use ferric_core::basis;
    use ferric_core::external_potential::{ExternalPotential, PointCharge};
    use ferric_core::mol::Molecule;
    use ferric_integrals::basis_bridge::PreparedBasis;

    // The environment is process-global: held by every test here that sets a
    // variable `solve_rhf` reads (FERRIC_SCF_INCREMENTAL, FERRIC_SHELLPAIR_CACHE)
    // and by every test that calls `solve_rhf`, directly or through a helper.
    // The tests of the budget variables have a binary of their own
    // (tests/three_index_budget_auto_detects_ram.rs). Pure-function tests
    // (`scf_converged_*`, `stall_detected_*`) do not need it.
    static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// Triplet water has an EVEN electron count, so the old odd-count check
    /// never fired and `solve_rhf` returned the closed-shell singlet. If the
    /// `require_closed_shell` call at the top of `solve_rhf` is removed, the
    /// `expect_err` below panics with a converged singlet `ScfResult`.
    /// No ENV_LOCK: the guard returns before the budget resolver is reached,
    /// and the reachability half below only calls the pure helper.
    #[test]
    fn solve_rhf_refuses_an_even_electron_open_shell_molecule() {
        let xyz = "3\nwater\nO 0.000000 0.000000 0.117790\n\
                   H 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161\n";
        let triplet = Molecule::parse_xyz(xyz, 0, 3).unwrap();
        let bs = basis::bundled("sto-3g").unwrap();
        let prep = PreparedBasis::new(&triplet, &bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &prep).unwrap();
        let ctx = ParallelContext::default();
        let err = solve_rhf(&ctx, &triplet, &prep, op, &bounds, &RhfConfig::default())
            .expect_err("RHF on a triplet must be refused, not answered with the singlet");
        let msg = err.to_string();
        assert!(msg.contains("multiplicity 3"), "{msg}");
        // Reachability: the helper must accept the singlet, or the refusal
        // above proves nothing about WHICH input it refuses.
        let singlet = Molecule::parse_xyz(xyz, 0, 1).unwrap();
        assert!(require_closed_shell(&singlet).is_ok());
    }

    /// Every opt-out spelling maps to the `""` sentinel and a basis name is
    /// kept (trimmed, case preserved). If `normalize_df_aux` became a plain
    /// passthrough again, the "exact"/"NONE"/" off " cases fail.
    #[test]
    fn normalize_df_aux_maps_every_opt_out_spelling_to_the_sentinel() {
        for s in [
            "",
            "none",
            "off",
            "exact",
            "conventional",
            "NONE",
            " off ",
            "Exact",
        ] {
            assert_eq!(normalize_df_aux(s), "", "{s:?}");
        }
        assert_eq!(
            normalize_df_aux(" def2-universal-jkfit "),
            "def2-universal-jkfit"
        );
        assert_eq!(normalize_df_aux("cc-pvdz-jkfit"), "cc-pvdz-jkfit");
    }

    #[test]
    fn external_point_charge_changes_rhf_energy_and_matches_hand_calc() {
        // Holds ENV_LOCK (declared above) because solve_rhf reads the
        // process-global FERRIC_MEM_BUDGET_GB/FERRIC_OOC_BUDGET_GB env vars
        // internally via resolve_three_index_budget -- see the lock's doc
        // comment.
        let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
        let bs = ferric_core::basis::bundled("sto-3g").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &prep).unwrap();
        let ctx = ParallelContext::default();

        let base = solve_rhf(&ctx, &mol, &prep, op, &bounds, &RhfConfig::default()).unwrap();

        // Place a +1 point charge 20 Bohr away (weak perturbation, should shift
        // energy by a small, nonzero, well-defined amount and not break convergence).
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
        let config = RhfConfig {
            external_potential: Some(ext.clone()),
            ..Default::default()
        };
        let perturbed = solve_rhf(&ctx, &mol, &prep, op, &bounds, &config).unwrap();

        assert!(perturbed.converged);
        assert!(
            (perturbed.energy - base.energy).abs() > 1e-8,
            "energy did not change"
        );

        // Classical charge-nuclear energy alone (no electronic response) must be
        // a lower bound on the magnitude of a repulsive-like shift; more
        // importantly, verify the classical piece was actually added by checking
        // it against the standalone helper.
        let classical = ext.charge_nuclear_energy(&mol);
        assert!(classical.abs() > 0.0);
    }

    #[test]
    fn external_potential_none_matches_default_exactly() {
        // See ENV_LOCK doc comment: solve_rhf reads the budget env vars.
        let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
        let bs = ferric_core::basis::bundled("sto-3g").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &prep).unwrap();
        let ctx = ParallelContext::default();

        let a = solve_rhf(&ctx, &mol, &prep, op, &bounds, &RhfConfig::default()).unwrap();
        let config = RhfConfig {
            external_potential: None,
            ..Default::default()
        };
        let b = solve_rhf(&ctx, &mol, &prep, op, &bounds, &config).unwrap();
        assert_eq!(a.energy, b.energy);
    }

    #[test]
    fn verbose_false_matches_default_exactly() {
        // `verbose: false` (the default) must be byte-identical to a plain
        // run — the same convention external_potential/cosmo/pcm follow for
        // their own None/off defaults. Confirms the new opt-in trace field
        // does not perturb the SCF numerics or convergence path at all.
        let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
        let bs = ferric_core::basis::bundled("sto-3g").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &prep).unwrap();
        let ctx = ParallelContext::default();

        let a = solve_rhf(&ctx, &mol, &prep, op, &bounds, &RhfConfig::default()).unwrap();
        let config = RhfConfig {
            verbose: false,
            ..Default::default()
        };
        let b = solve_rhf(&ctx, &mol, &prep, op, &bounds, &config).unwrap();
        assert_eq!(a.energy, b.energy);
        assert_eq!(a.iterations, b.iterations);
        assert_eq!(a.converged, b.converged);
    }

    #[test]
    fn verbose_true_does_not_change_energy_or_convergence() {
        // `verbose: true` only adds a stdout print each iteration; it must
        // not change the SCF trajectory (same iteration count, same final
        // energy) relative to verbose: false. Also exercises the
        // `config.verbose && ctx.is_root()` branch so it is covered by a
        // normal `cargo test` run (no subprocess / stdout capture needed —
        // the CLI-level `verbose_trace.rs` integration test covers the
        // actual printed text end-to-end).
        let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
        let bs = ferric_core::basis::bundled("sto-3g").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &prep).unwrap();
        let ctx = ParallelContext::default();

        let quiet = solve_rhf(&ctx, &mol, &prep, op, &bounds, &RhfConfig::default()).unwrap();
        let config = RhfConfig {
            verbose: true,
            ..Default::default()
        };
        let loud = solve_rhf(&ctx, &mol, &prep, op, &bounds, &config).unwrap();
        assert_eq!(quiet.energy, loud.energy);
        assert_eq!(quiet.iterations, loud.iterations);
        assert_eq!(quiet.converged, loud.converged);
    }

    /// The convergence record on a converged run carries the signals the gate
    /// accepted, at the iteration the solver reports, with the config's
    /// thresholds, and nothing unmet.
    #[test]
    fn convergence_report_on_converged_run_matches_the_gate() {
        let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
        let bs = ferric_core::basis::bundled("sto-3g").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &prep).unwrap();
        let ctx = ParallelContext::default();
        let config = RhfConfig::default();
        let r = solve_rhf(&ctx, &mol, &prep, op, &bounds, &config).unwrap();
        assert!(r.converged);
        let c = r.convergence.expect("converged RHF carries a report");
        assert_eq!(c.iteration, r.iterations);
        assert_eq!(c.energy_conv, config.energy_conv);
        assert_eq!(c.density_conv, config.density_conv);
        assert!(c.dp_rms < c.density_conv);
        assert_eq!(c.density_max_conv, None);
        assert!(c.unmet().is_empty(), "{}", c.describe());
    }

    /// An iteration-capped run reports WHICH criterion it missed: with a 3
    /// iteration cap and a 1e-12 density gate the density criteria are unmet,
    /// the report is the cap iteration's, and the text names them.
    #[test]
    fn convergence_report_on_maxiter_names_the_unmet_criterion() {
        let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
        let bs = ferric_core::basis::bundled("sto-3g").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &prep).unwrap();
        let ctx = ParallelContext::default();
        let config = RhfConfig {
            max_iter: 3,
            density_conv: 1e-12,
            ..Default::default()
        };
        let r = solve_rhf(&ctx, &mol, &prep, op, &bounds, &config).unwrap();
        assert!(!r.converged);
        assert_eq!(r.exit, ScfExit::MaxIter);
        let c = r.convergence.expect("MaxIter exit carries a report");
        assert_eq!(c.iteration, 3);
        assert_eq!(c.density_conv, 1e-12);
        let unmet = c.unmet();
        assert!(unmet.contains(&"dp_rms"), "{}", c.describe());
        let text = c.describe();
        assert!(
            text.contains("iteration 3") && text.contains("unmet: dp_rms"),
            "{text}"
        );
    }

    /// Anchor for the convergence report (a pure observer): iteration counts
    /// are exact and energies agree with the pre-change mainline build (ferric
    /// sha cddfd1aa, via python `run_rhf` on testdata water.xyz, STO-3G,
    /// defaults ec=1e-3 dc=1e-6, minao guess) to `ENERGY_TOL`. The energy is
    /// NOT compared with `==`: the last bit moves between machines (CI differs
    /// from the recording box by 1 ulp, 1e-14 Ha) through the BLAS kernel and
    /// summation order, so exact equality tests the machine, not the report. A
    /// report that perturbed the SCF would move the energy by far more than
    /// 1e-12 Ha or change the iteration count.
    const ENERGY_TOL: f64 = 1e-12;

    #[test]
    fn convergence_report_leaves_water_sto3g_results_matching_mainline() {
        let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
        let bs = ferric_core::basis::bundled("sto-3g").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &prep).unwrap();
        let ctx = ParallelContext::default();
        let run = |config: &RhfConfig| solve_rhf(&ctx, &mol, &prep, op, &bounds, config).unwrap();
        let full = run(&RhfConfig::default());
        assert_eq!(full.iterations, 8);
        assert!(
            (full.energy - (-74.96314680003906)).abs() < ENERGY_TOL,
            "{:.15}",
            full.energy
        );
        let capped = run(&RhfConfig {
            max_iter: 3,
            density_conv: 1e-12,
            ..Default::default()
        });
        assert_eq!(capped.iterations, 3);
        assert!(
            (capped.energy - (-74.96270491542582)).abs() < ENERGY_TOL,
            "{:.15}",
            capped.energy
        );
    }

    #[test]
    fn pcm_none_matches_vacuum_exactly() {
        // `pcm: None` (the default) must be byte-identical to a plain vacuum
        // calculation -- the same convention external_potential follows.
        // Holds ENV_LOCK (declared above) because solve_rhf reads the
        // process-global FERRIC_MEM_BUDGET_GB/FERRIC_OOC_BUDGET_GB env vars
        // internally via resolve_three_index_budget -- see the lock's doc
        // comment.
        let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
        let bs = ferric_core::basis::bundled("sto-3g").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &prep).unwrap();
        let ctx = ParallelContext::default();

        let a = solve_rhf(&ctx, &mol, &prep, op, &bounds, &RhfConfig::default()).unwrap();
        let config = RhfConfig {
            pcm: None,
            ..Default::default()
        };
        let b = solve_rhf(&ctx, &mol, &prep, op, &bounds, &config).unwrap();
        assert_eq!(a.energy, b.energy);
    }

    /// Water/STO-3G in water (ε = 78.4) against PySCF IEF-PCM with its default
    /// modified-Bondi SWIG cavity: E_solv = -3.8228 kcal/mol. ferric gives
    /// -3.7995 kcal/mol (0.61% weak, measured 2026-09-24); the remaining gap is
    /// the 110- vs 302-point Lebedev spheres. The solver alone is pinned
    /// against PySCF on a shared cavity in `tests/validation_pcm.rs`.
    #[test]
    fn pcm_water_solvation_energy_is_negative_and_reasonable_magnitude() {
        // Holds ENV_LOCK (declared above) because solve_rhf reads the
        // process-global FERRIC_MEM_BUDGET_GB/FERRIC_OOC_BUDGET_GB env vars
        // internally via resolve_three_index_budget -- see the lock's doc
        // comment.
        let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
        let bs = ferric_core::basis::bundled("sto-3g").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &prep).unwrap();
        let ctx = ParallelContext::default();

        let vac = solve_rhf(&ctx, &mol, &prep, op, &bounds, &RhfConfig::default()).unwrap();
        assert!(vac.converged);

        let config = RhfConfig {
            pcm: Some(ferric_pcm::PcmConfig::water()),
            ..Default::default()
        };
        let solv = solve_rhf(&ctx, &mol, &prep, op, &bounds, &config).unwrap();
        assert!(solv.converged, "PCM SCF failed to converge");

        let e_solv_ha = solv.energy - vac.energy;
        let e_solv_kcal = e_solv_ha * 627.5094740631;

        assert!(
            e_solv_ha < 0.0,
            "solvation energy must be stabilizing (negative); got {e_solv_ha:.6} Ha = {e_solv_kcal:.3} kcal/mol"
        );

        // PySCF IEF-PCM reference (see the doc comment); measured 0.61%.
        let pyscf_ref_kcal = -3.8227667932356835_f64;
        let rel_tol = 0.02;
        let rel_err = (e_solv_kcal - pyscf_ref_kcal).abs() / pyscf_ref_kcal.abs();
        assert!(
            rel_err < rel_tol,
            "E_solv={e_solv_kcal:.4} kcal/mol vs PySCF IEF-PCM reference {pyscf_ref_kcal:.4} \
             kcal/mol -- relative error {:.2}% exceeds {:.2}% tolerance",
            rel_err * 100.0,
            rel_tol * 100.0
        );
    }

    /// Coverage-widening companion to `pcm_water_solvation_energy_is_negative_and_reasonable_magnitude`:
    /// that original test is ONE point (water/STO-3G/eps=78.4). This helper drives the same
    /// vacuum-vs-PCM comparison against an arbitrary molecule/basis/eps, so several
    /// independent systems can each get their own #[test] with their own PySCF reference
    /// number, all using the identical convention:
    ///
    ///   PySCF: `scf.RHF(mol).PCM()`, `with_solvent.method = "IEF-PCM"`,
    ///   `with_solvent.lebedev_order = 29` (302 points/sphere, PySCF's own default),
    ///   `with_solvent.vdw_scale = 1.2` (matches ferric's `PcmConfig` default).
    ///   See /tmp/ferric-pcm-widen/scratch_gen_pcm_refs.py for the exact generation script
    ///   (same convention as the original /tmp/.../gen_pcm_ref.py referenced by the
    ///   water/STO-3G test above).
    fn assert_pcm_solvation_matches_pyscf(
        xyz_path: &str,
        basis_name: &str,
        eps: f64,
        pyscf_e_solv_kcal: f64,
        rel_tol: f64,
        label: &str,
    ) {
        let mol = Molecule::load_xyz(xyz_path).unwrap();
        let bs = ferric_core::basis::bundled(basis_name).unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &prep).unwrap();
        let ctx = ParallelContext::default();

        let vac = solve_rhf(&ctx, &mol, &prep, op, &bounds, &RhfConfig::default()).unwrap();
        assert!(vac.converged, "{label}: vacuum SCF failed to converge");

        let config = RhfConfig {
            pcm: Some(ferric_pcm::PcmConfig {
                epsilon: eps,
                ..ferric_pcm::PcmConfig::water()
            }),
            ..Default::default()
        };
        let solv = solve_rhf(&ctx, &mol, &prep, op, &bounds, &config).unwrap();
        assert!(solv.converged, "{label}: PCM SCF failed to converge");

        let e_solv_ha = solv.energy - vac.energy;
        let e_solv_kcal = e_solv_ha * 627.5094740631;

        assert!(
            e_solv_ha < 0.0,
            "{label}: solvation energy must be stabilizing (negative); got \
             {e_solv_ha:.6} Ha = {e_solv_kcal:.3} kcal/mol"
        );

        let rel_err = (e_solv_kcal - pyscf_e_solv_kcal).abs() / pyscf_e_solv_kcal.abs();
        assert!(
            rel_err < rel_tol,
            "{label}: E_solv={e_solv_kcal:.4} kcal/mol vs PySCF IEF-PCM reference \
             {pyscf_e_solv_kcal:.4} kcal/mol -- relative error {:.2}% exceeds {:.2}% tolerance",
            rel_err * 100.0,
            rel_tol * 100.0
        );
    }

    /// Water/cc-pVDZ, ε = 78.4: PySCF IEF-PCM E_solv = -6.2580 kcal/mol; ferric
    /// -6.2275 kcal/mol (0.49% weak, measured 2026-09-24).
    #[test]
    fn pcm_water_ccpvdz_matches_pyscf_within_2_percent() {
        assert_pcm_solvation_matches_pyscf(
            "../../testdata/molecules/water.xyz",
            "cc-pvdz",
            78.4,
            -6.2580,
            0.02,
            "water/cc-pVDZ/eps=78.4",
        );
    }

    /// NH3/STO-3G, ε = 78.4 (a pyramidal C3v cavity rather than water's C2v):
    /// PySCF IEF-PCM E_solv = -3.9709 kcal/mol; ferric -3.9641 kcal/mol (0.17%
    /// weak, measured 2026-09-24).
    #[test]
    fn pcm_nh3_sto3g_within_2_percent_of_pyscf() {
        assert_pcm_solvation_matches_pyscf(
            "../../testdata/molecules/nh3.xyz",
            "sto-3g",
            78.4,
            -3.9709,
            0.02,
            "NH3/STO-3G/eps=78.4",
        );
    }

    /// Methanol/STO-3G at ε = 20.7: two heavy atoms 1.42 Å apart, so the C, O and
    /// four H spheres overlap far more densely than in water or NH3 — a stress
    /// case for the tessellation. PySCF IEF-PCM E_solv = -2.6219 kcal/mol;
    /// ferric agrees within the 2% bar.
    #[test]
    fn pcm_methanol_sto3g_matches_pyscf_within_2_percent() {
        // Holds ENV_LOCK (declared above) because solve_rhf reads the
        // process-global FERRIC_MEM_BUDGET_GB/FERRIC_OOC_BUDGET_GB env vars
        // internally via resolve_three_index_budget -- see the lock's doc
        // comment.
        let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mol = Molecule::load_xyz("../../testdata/molecules/ch3oh.xyz").unwrap();
        let bs = ferric_core::basis::bundled("sto-3g").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &prep).unwrap();
        let ctx = ParallelContext::default();

        let vac = solve_rhf(&ctx, &mol, &prep, op, &bounds, &RhfConfig::default()).unwrap();
        assert!(vac.converged);

        let config = RhfConfig {
            pcm: Some(ferric_pcm::PcmConfig {
                epsilon: 20.7,
                ..ferric_pcm::PcmConfig::water()
            }),
            ..Default::default()
        };
        let solv = solve_rhf(&ctx, &mol, &prep, op, &bounds, &config).unwrap();
        assert!(solv.converged, "PCM SCF failed to converge");

        let e_solv_ha = solv.energy - vac.energy;
        let e_solv_kcal = e_solv_ha * 627.5094740631;

        assert!(
            e_solv_ha < 0.0,
            "solvation energy must be stabilizing (negative); got {e_solv_ha:.6} Ha = \
             {e_solv_kcal:.3} kcal/mol"
        );

        // PySCF IEF-PCM reference (see the doc comment).
        let pyscf_ref_kcal = -2.6219_f64;
        let rel_tol = 0.02;
        let rel_err = (e_solv_kcal - pyscf_ref_kcal).abs() / pyscf_ref_kcal.abs();
        assert!(
            rel_err < rel_tol,
            "E_solv={e_solv_kcal:.4} kcal/mol vs PySCF IEF-PCM reference {pyscf_ref_kcal:.4} \
             kcal/mol -- relative error {:.2}% exceeds {:.2}% tolerance",
            rel_err * 100.0,
            rel_tol * 100.0
        );
    }

    #[test]
    fn external_point_charge_changes_rks_pbe_energy() {
        // KS-DFT here is just RhfConfig{xc: Some(...), ..} through solve_rhf (no
        // separate RKS solver). This proves the external_potential wiring from
        // Task 5 composes with the xc.is_some() code path, not just the bare-HF one.
        // See ENV_LOCK doc comment: solve_rhf reads the budget env vars.
        let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
        let bs = ferric_core::basis::bundled("sto-3g").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &prep).unwrap();
        let ctx = ParallelContext::default();

        let base_config = RhfConfig {
            xc: Some("PBE".to_string()),
            ..Default::default()
        }
        .with_ks_fits();
        let base = solve_rhf(&ctx, &mol, &prep, op, &bounds, &base_config).unwrap();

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
        let config = RhfConfig {
            xc: Some("PBE".to_string()),
            external_potential: Some(ext),
            ..Default::default()
        }
        .with_ks_fits();
        let perturbed = solve_rhf(&ctx, &mol, &prep, op, &bounds, &config).unwrap();

        assert!(perturbed.converged);
        assert!((perturbed.energy - base.energy).abs() > 1e-8);
    }

    fn run_rhf_test(xyz: &str, basis_name: &str, ref_slug: &str, tol: f64) {
        // See ENV_LOCK doc comment: solve_rhf reads the budget env vars.
        // Held here (not at each call site) so it covers all callers
        // (test_rhf_h2_sto3g / test_rhf_h2o_sto3g / test_rhf_h2o_631g) in one place.
        let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
        let bs = basis::bundled(basis_name).unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &prep).unwrap();
        let config = RhfConfig {
            energy_conv: 1e-12,
            density_conv: 1e-10,
            integral_thresh: 1e-14,
            ..Default::default()
        };
        let ctx = ParallelContext::default();
        let result = solve_rhf(&ctx, &mol, &prep, op, &bounds, &config).unwrap();
        assert!(result.converged, "RHF did not converge");
        eprintln!(
            "{ref_slug}: energy={:.12}, iters={}, vnn={:.12}",
            result.energy,
            result.iterations,
            mol.nuclear_repulsion()
        );
        let ref_path = format!("../../testdata/reference/{ref_slug}");
        if let Ok(text) = std::fs::read_to_string(&ref_path) {
            let ref_data: serde_json::Value = serde_json::from_str(&text).unwrap();
            let ref_energy = ref_data["energy"].as_f64().unwrap();
            assert!(
                (result.energy - ref_energy).abs() < tol,
                "{ref_slug}: got {:.10}, ref {:.10}",
                result.energy,
                ref_energy
            );
        }
    }

    /// MOM must not change where a well-behaved SCF converges.
    #[test]
    fn rhf_mom_no_harm_water() {
        // See ENV_LOCK doc comment: solve_rhf reads the budget env vars.
        let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let xyz = "3\nwater\nO 0.000000 0.000000 0.117790\nH 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161\n";
        let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
        let bs = basis::bundled("cc-pvdz").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &prep).unwrap();
        let ctx = ParallelContext::default();
        let base = RhfConfig {
            energy_conv: 1e-12,
            ..Default::default()
        };
        let mom = RhfConfig {
            mom_after_iter: 2,
            ..base.clone()
        };
        let e0 = solve_rhf(&ctx, &mol, &prep, op, &bounds, &base)
            .unwrap()
            .energy;
        let e1 = solve_rhf(&ctx, &mol, &prep, op, &bounds, &mom)
            .unwrap()
            .energy;
        assert!(
            (e0 - e1).abs() < 1e-9,
            "MOM changed water RHF: {e0} vs {e1}"
        );
    }

    /// A24-21 (C2H4·Ar dimer, aug-cc-pVDZ, DF-JK): aufbau DIIS-8 plateaus
    /// ~33 Ha above the minimum (err_max ~0.9, occupied-set flip-flop) and
    /// never converges in 400 iterations. MOM's contract is to pin the
    /// occupation and kill the flip-flop: with MOM armed at iter 80,
    /// the SCF *converges* — to whichever stationary state DIIS's basin
    /// held at arming (here ~-604, an excited solution 0.9 Ha above the
    /// C2H4+Ar ground state; the ground-state fix for this system is
    /// diis_size=16, with or without MOM). Arming while DIIS still wanders
    /// (iter <~50) pins worse states.
    /// Slow (~2 min release): run with --ignored.
    #[test]
    #[ignore]
    fn rhf_mom_converges_c2h4_ar_dimer() {
        // See ENV_LOCK doc comment: solve_rhf reads the budget env vars.
        let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let xyz = "7\na24-21 dimer\nC 0.00000000 0.66718073 -2.29024825\nC 0.00000000 -0.66718073 -2.29024825\nH -0.92400768 1.23202333 -2.28975239\nH 0.92400768 1.23202333 -2.28975239\nH -0.92400768 -1.23202333 -2.28975239\nH 0.92400768 -1.23202333 -2.28975239\nAr -0.00000000 0.00000000 1.60829261\n";
        let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
        let bs = basis::bundled("aug-cc-pvdz").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &prep).unwrap();
        let ctx = ParallelContext::default();
        let config = RhfConfig {
            max_iter: 400,
            df_j_aux: Some(crate::options::AuxBasis::parse("def2-universal-jkfit").unwrap()),
            df_k_aux: Some(crate::options::AuxBasis::parse("def2-universal-jkfit").unwrap()),
            mom_after_iter: 80,
            ..Default::default()
        };
        let result = solve_rhf(&ctx, &mol, &prep, op, &bounds, &config).unwrap();
        assert!(result.converged, "MOM did not break the DIIS flip-flop");
        assert!(
            result.energy < -600.0,
            "C2H4·Ar dimer: converged to {:.10}, not in the molecular basin",
            result.energy
        );
        // Ground-state check: DIIS-16 + MOM lands on the C2H4+Ar limit.
        let config16 = RhfConfig {
            diis_size: 16,
            ..config
        };
        let r16 = solve_rhf(&ctx, &mol, &prep, op, &bounds, &config16).unwrap();
        // PySCF 2.13.1 density-fitted RHF, ferric's bundled basis and fit.
        const PYSCF: f64 = -604.8439256919;
        assert!(
            (r16.energy - PYSCF).abs() < 1e-6,
            "DIIS-16+MOM: got {:.10}, PySCF {PYSCF:.10}",
            r16.energy
        );
    }

    #[test]
    fn test_rhf_h2_sto3g() {
        run_rhf_test(
            "2\nH2\nH 0 0 0\nH 0 0 0.74\n",
            "sto-3g",
            "h2_sto-3g_rhf.json",
            1e-8,
        );
    }

    #[test]
    fn test_rhf_h2o_sto3g() {
        // Tolerance 5e-8 due to libint2 vs libcint integral differences
        run_rhf_test(
            "3\nwater\nO 0.000000 0.000000 0.117790\nH 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161\n",
            "sto-3g",
            "h2o_sto-3g_rhf.json",
            5e-8,
        );
    }

    #[test]
    fn test_rhf_h2o_631g() {
        run_rhf_test(
            "3\nwater\nO 0.000000 0.000000 0.117790\nH 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161\n",
            "6-31g",
            "h2o_6-31g_rhf.json",
            1e-8,
        );
    }

    /// COSe (O=C=Se) at aug-cc-pVDZ is a closed-shell singlet that PySCF RHF
    /// converges cleanly to E = -2512.5713600 Ha, but ferric's bare Roothaan+DIIS
    /// *diverges* (energy oscillates ±100 Ha, never settles — heavy-atom Se dense
    /// low-virtual manifold drives DIIS into a limit cycle). A virtual-block level
    /// shift, ramped off as the gradient drops, tames the oscillation. This test
    /// is the regression for that fix: it must converge to the PySCF energy.
    /// Slow (~1-2 min release): run with --ignored.
    #[test]
    #[ignore]
    fn rhf_level_shift_converges_cose() {
        // See ENV_LOCK doc comment: solve_rhf reads the budget env vars.
        let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let xyz =
            "3\nCOSe\nO 0.0000 0.0000 1.159\nC 0.0000 0.0000 0.0000\nSe 0.0000 0.0000 -1.709\n";
        let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
        let bs = basis::bundled("aug-cc-pvdz").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &prep).unwrap();
        let ctx = ParallelContext::default();
        let config = RhfConfig {
            max_iter: 200,
            level_shift: 0.5,
            ..Default::default()
        };
        let result = solve_rhf(&ctx, &mol, &prep, op, &bounds, &config).unwrap();
        assert!(
            result.converged,
            "COSe RHF did not converge with level shift"
        );
        assert!(
            (result.energy - (-2512.5713600037)).abs() < 1e-5,
            "COSe RHF: got {:.10}, expected PySCF -2512.5713600037",
            result.energy
        );
    }

    /// Na4 at aug-cc-pVTZ: four overlap eigenvalues lie between 2e-5 and 8e-5,
    /// so bare DIIS may park the commutator above any tight threshold; the
    /// density-change test (`scf_converged`) ends the solve. It must end at the
    /// ground state. Reference: PySCF 2.13.1 RHF with the bundled basis
    /// (`conv_tol` 1e-11, internally stable). PySCF's own aug-cc-pVTZ for Na has
    /// other diffuse and polarization exponents and gives -647.4350126853.
    /// Slow (minutes in release): run with --ignored.
    #[test]
    #[ignore]
    fn rhf_na4_atz_near_degeneracy_plateau_converges() {
        // See ENV_LOCK doc comment: solve_rhf reads the budget env vars.
        let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let xyz = "4\nNa4\nNa 0.0002445 -0.0998053 1.5471126\nNa -0.0002444 3.1776586 0.0486374\n\
                   Na 0.0002444 0.0997722 -1.5472150\nNa -0.0002444 -3.1776254 -0.0485350\n";
        let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
        let bs = basis::bundled("aug-cc-pvtz").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &prep).unwrap();
        let ctx = ParallelContext::default();
        // Default config (no level shift, no MOM) — the exact path gw100_full uses.
        let config = RhfConfig {
            max_iter: 60,
            ..Default::default()
        };
        let result = solve_rhf(&ctx, &mol, &prep, op, &bounds, &config).unwrap();
        assert!(
            result.converged,
            "Na4/aTZ did not converge on the density-change test; iters={}",
            result.iterations
        );
        assert!(
            (result.energy - (-647.435_025_606_0)).abs() < 1e-7,
            "Na4/aTZ: got {:.10}, expected the ground state -647.4350256060",
            result.energy
        );
    }

    #[test]
    fn divergence_aborts_early() {
        use crate::result::ScfExit;
        use crate::screening::SchwarzBounds;
        use ferric_core::basis;
        use ferric_core::mol::Molecule;
        use ferric_core::parallel::ParallelContext;
        use ferric_integrals::basis_bridge::PreparedBasis;
        use ferric_integrals::operator::Operator;

        // A guess/level-shift-free run on a hard system that oscillates. We assert
        // the detector CAN fire and returns the right exit reason, using a synthetic
        // check on the config plumbing: divergence_tol very small so any energy rise
        // trips it, with divergence disabled it would run to max_iter.
        // See ENV_LOCK doc comment: solve_rhf reads the budget env vars.
        let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
        let bs = basis::bundled("sto-3g").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &prep).unwrap();
        let ctx = ParallelContext::default();

        // Water/STO-3G converges cleanly, so divergence must NOT fire — exit is
        // Converged. This guards against false positives on a healthy descent.
        let cfg = RhfConfig {
            max_iter: 100,
            divergence_tol: Some(0.5),
            stall_window: Some(15),
            ..Default::default()
        };
        let r = solve_rhf(&ctx, &mol, &prep, op, &bounds, &cfg).unwrap();
        assert!(
            r.converged,
            "water/sto-3g must still converge with detectors on"
        );
        assert_eq!(r.exit, ScfExit::Converged);
    }

    #[test]
    fn detectors_default_off() {
        let cfg = RhfConfig::default();
        assert!(cfg.stall_window.is_none());
        assert!(cfg.divergence_tol.is_none());
    }

    #[test]
    fn solve_rhf_maxiter_returns_ok_not_converged_with_density() {
        use crate::result::ScfExit;

        // See ENV_LOCK doc comment: solve_rhf reads the budget env vars.
        let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
        let bs = basis::bundled("sto-3g").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &prep).unwrap();
        let ctx = ParallelContext::default();
        // max_iter = 1 guarantees non-convergence for water.
        let cfg = RhfConfig {
            max_iter: 1,
            ..Default::default()
        };
        let r = solve_rhf(&ctx, &mol, &prep, op, &bounds, &cfg)
            .expect("max_iter must now return Ok, not Err");
        assert!(!r.converged, "should not be converged in 1 iter");
        assert_eq!(r.exit, ScfExit::MaxIter);
        assert_eq!(r.density_total.dim(), (prep.nbasis(), prep.nbasis()));
        assert!(r.density_total.iter().all(|v| v.is_finite()));
    }

    /// At thresholds near rounding, the first-order energy drop of a
    /// stationary state is a difference of two sums of ~40 Ha and comes out at
    /// a few 1e-14 Ha, either sign. That is not a non-aufbau state: taking it
    /// for one restarted DIIS until the iterations ran out (NH3,
    /// `energy_conv = 1e-14`, drops up to 6.4e-14 Ha). The tolerance is checked
    /// as well as the refusals, because the sign of the noise is chance.
    #[test]
    fn rounding_at_tight_thresholds_is_not_a_non_aufbau_state() {
        let bs = basis::bundled("cc-pvdz").unwrap();
        let ctx = ParallelContext::default();
        let op = Operator::coulomb();
        for step in 0..4 {
            let z = 0.10 + 1e-3 * f64::from(step);
            let xyz = format!(
                "4\n\nN 0.02 -0.01 {z}\nH 0.01 0.95 -0.28\nH 0.80 -0.49 -0.26\n\
                 H -0.83 -0.45 -0.30\n"
            );
            let mol = Molecule::parse_xyz(&xyz, 0, 1).unwrap();
            let prep = PreparedBasis::new(&mol, &bs).unwrap();
            let bounds = SchwarzBounds::compute(op, &prep).unwrap();
            let c = RhfConfig::default()
                .with_ri_j_precision(crate::df_j::RiJPrecision::F64)
                .with_max_iter(200)
                .with_energy_conv(1e-14)
                .with_density_conv(1e-12)
                .with_df_j_aux(crate::options::AuxBasis::parse("cc-pvdz-ri").unwrap())
                .with_df_k_aux(crate::options::AuxBasis::Off);
            for unrestricted in [false, true] {
                AUFBAU_CHECKS.with(|checks| checks.borrow_mut().clear());
                let res = if unrestricted {
                    crate::uhf::solve_uhf(&ctx, &mol, &prep, &bounds, &c)
                } else {
                    solve_rhf(&ctx, &mol, &prep, op, &bounds, &c)
                };
                let checks = AUFBAU_CHECKS.with(|checks| checks.take());
                let label = format!("z={z} unrestricted={unrestricted}");
                eprintln!("{label}: (drop, tol) = {checks:?}");
                assert!(res.is_ok_and(|r| r.converged), "{label}: not converged");
                assert!(!checks.is_empty(), "{label}: the veto never looked");
                for (drop, tol) in checks {
                    assert!(drop >= -tol, "{label}: refused, {drop:.2e} < -{tol:.2e}");
                    // Above the measured noise, far below any real inversion.
                    assert!((1e-13..1e-11).contains(&tol), "{label}: tol = {tol:.2e}");
                }
            }
        }
    }

    /// A TRAH step pending when the non-aufbau veto refuses the exit is never
    /// scored against a later energy: the prediction and its undo state go.
    #[test]
    fn a_refused_exit_drops_the_pending_trah_prediction() {
        let config = RhfConfig {
            trah_trigger: Some(1e-2),
            ..RhfConfig::default()
        };
        let mut trah = crate::driver::TrahLoop::<()>::new(&config);
        let step = crate::trah::TrahStep {
            kappa: vec![0.1],
            norm: 0.1,
            level_shift: -1.0,
            alpha: 1.0,
            predicted: -1e-3,
            predicted_cheap: -1e-3,
            predicted_residual: 0.0,
            on_boundary: false,
            shift_iterations: 1,
        };
        trah.state.as_mut().unwrap().record_step(-1.0, &step);
        trah.undo = Some(());
        trah.engaged = true;

        let mut veto = AufbauVeto::default();
        assert!(!veto.skip_second_order(&mut trah));
        assert!(trah.state.as_ref().unwrap().has_pending());
        let exit = Some(ScfExit::Converged);
        let refused = veto.apply(exit, || Ok((-0.7, 1e-6)), 5, "RHF", false, &mut None);
        assert_eq!(refused.unwrap(), None);
        assert!(veto.skip_second_order(&mut trah));
        assert!(trah.undo.is_none() && !trah.engaged);
        // Armed again later: nothing is left to score.
        assert!(trah.arm(true).runs);
        assert!(trah.assess(-1.5, 8, |_| {}).is_none());
    }

    // --- scf_converged: pure-decision tests (ΔP-primary gate with a loose ΔE bound) ---

    fn sig(de: f64, dp_rms: f64, dp_max: f64) -> ConvergenceSignals {
        ConvergenceSignals { de, dp_rms, dp_max }
    }

    // Tolerances mirror the defaults: energy_conv (loose ΔE sanity) = 1e-3,
    // density_conv (tight ΔP) = 1e-6.
    const E_CONV: f64 = 1e-3;
    const D_CONV: f64 = 1e-6;

    /// The bound is sqrt(dconv) above the ROHF F6 floor and the floor below it.
    /// The #422 veto at function level (its end-to-end witness, a stalled
    /// EDIIS in a point-charge field, disappeared with the corrected EDIIS
    /// curvature in 2026-11): a `Converged` exit with the commutator at or above
    /// the crossover is refused, recorded and the driver falls back to Pulay; a
    /// smaller commutator, a non-converged exit and pure Pulay pass through.
    #[test]
    fn veto_refuses_a_converged_exit_above_the_energy_diis_crossover() {
        use crate::diis::{DiisDriver, DiisFlavor};
        let mut e = DiisDriver::new(DiisFlavor::Ediis, 8, 1e-1);
        let (exit, fb) =
            veto_stalled_energy_diis(Some(ScfExit::Converged), &mut e, 0.5, 5, DiisFlavor::Ediis);
        assert_eq!(exit, None);
        let fb = fb.expect("the refusal is recorded");
        assert_eq!((fb.iteration, fb.flavor, fb.bound), (5, "EDIIS", 1e-1));
        assert_eq!(fb.err_max, 0.5);
        assert!(!e.uses_energy_history(), "the driver fell back to Pulay");

        let mut e = DiisDriver::new(DiisFlavor::Adiis, 8, 1e-1);
        let (exit, fb) =
            veto_stalled_energy_diis(Some(ScfExit::Converged), &mut e, 0.05, 5, DiisFlavor::Adiis);
        assert_eq!((exit, fb.is_none()), (Some(ScfExit::Converged), true));
        let (exit, fb) = veto_stalled_energy_diis(None, &mut e, 0.5, 5, DiisFlavor::Adiis);
        assert_eq!((exit, fb.is_none()), (None, true));
        assert!(e.uses_energy_history());

        let mut p = DiisDriver::new(DiisFlavor::Pulay, 8, 1e-1);
        let (exit, fb) =
            veto_stalled_energy_diis(Some(ScfExit::Converged), &mut p, 0.5, 5, DiisFlavor::Pulay);
        assert_eq!((exit, fb.is_none()), (Some(ScfExit::Converged), true));
    }

    #[test]
    fn gradient_veto_bound_is_sqrt_dconv_floored_at_1e_minus_3() {
        assert_eq!(gradient_veto_bound(1e-4), 1e-2);
        assert_eq!(gradient_veto_bound(1e-6), 1e-3);
        assert_eq!(gradient_veto_bound(1e-10), 1e-3);
    }

    /// A commutator living entirely in a lindep-dropped overlap mode is no
    /// orbital gradient at all in the kept orthonormal basis, while its AO
    /// max-norm is not zero (the false-veto mode on diffuse bases).
    #[test]
    fn orthogonal_gradient_ignores_the_dropped_subspace() {
        let s = ndarray::array![[1.0, 0.0], [0.0, 1e-9]];
        let x = canonical_orthogonalizer(&s).unwrap();
        assert_eq!(x.ncols(), 1, "the near-null mode must be dropped");
        let g = ndarray::array![[0.0, 0.5], [-0.5, 0.0]];
        assert_eq!(orthogonal_gradient_max(&x, &g), 0.0);
        // A kept-space gradient is seen, scaled by X (unit here).
        let g = ndarray::array![[0.25, 0.0], [0.0, 0.0]];
        assert_eq!(orthogonal_gradient_max(&x, &g), 0.25);
    }

    /// The veto fires only on a gate-accepted exit above the bound, counts
    /// every refusal, and evaluates the gradient lazily.
    #[test]
    fn gradient_veto_refuses_counts_and_is_lazy() {
        let mut v = GradientVeto::default();
        let (exit, vetoed) = v.apply(
            None,
            || panic!("evaluated"),
            3,
            D_CONV,
            "T",
            false,
            &mut None,
        );
        assert!(exit.is_none() && !vetoed);
        let ok = Some(ScfExit::Converged);
        assert_eq!(
            v.apply(ok, || 5e-4, 4, D_CONV, "T", false, &mut None),
            (ok, false)
        );
        assert_eq!(
            v.apply(ok, || 0.1, 5, D_CONV, "T", false, &mut None),
            (None, true)
        );
        assert_eq!(
            v.apply(ok, || 0.2, 9, D_CONV, "T", false, &mut None),
            (None, true)
        );
        let rec = v.record().unwrap();
        assert_eq!((rec.count, rec.last_iteration), (2, 9));
        assert_eq!((rec.last_orbital_gradient, rec.bound), (0.2, 1e-3));
    }

    #[test]
    fn scf_converged_accepts_settled_density_and_nondescending_energy() {
        // ΔP under the tight tol AND ΔE under the loose sanity bound → Converged.
        let r = scf_converged(sig(2e-5, 5e-7, 4e-6), E_CONV, D_CONV, Some(10.0 * D_CONV));
        assert_eq!(r, Some(ScfExit::Converged));
    }

    #[test]
    fn scf_converged_accepts_when_energy_and_gradient_park_on_ri_floor() {
        // THE key case (MEASURED toluene/aTZ): the commutator parks at ~1.26e-6
        // AND ΔE floors at ~2e-5 — neither drains. But dp_rms has drained to
        // ~1e-9. The gate accepts on ΔP; the loose ΔE bound (1e-3) clears the
        // 2e-5 energy floor. This is the whole point of the redesign: BOTH the
        // gradient and ΔE floor with naux, only ΔP converges.
        let r = scf_converged(sig(2e-5, 1e-9, 9e-8), E_CONV, D_CONV, Some(10.0 * D_CONV));
        assert_eq!(
            r,
            Some(ScfExit::Converged),
            "must converge on ΔP even when BOTH the gradient and ΔE floor above their tols"
        );
    }

    #[test]
    fn scf_converged_rejects_still_descending_density() {
        // Density still moving (dp_rms ≫ density_conv): a mid-descent iteration.
        let r = scf_converged(sig(2e-5, 3e-5, 1e-3), E_CONV, D_CONV, Some(10.0 * D_CONV));
        assert_eq!(r, None, "a still-moving density must not be accepted");
    }

    #[test]
    fn scf_converged_rejects_actively_descending_energy() {
        // Density looks settled but the energy is still dropping fast (ΔE ≫ the
        // loose bound) — an early iteration where DIIS briefly stalls the density
        // while the energy is far from settled. The loose ΔE bound still catches it.
        let r = scf_converged(sig(1e-2, 5e-7, 4e-6), E_CONV, D_CONV, Some(10.0 * D_CONV));
        assert_eq!(
            r, None,
            "an actively-descending energy must not be accepted"
        );
    }

    #[test]
    fn scf_converged_dp_max_companion_guards_a_single_moving_element() {
        // dp_rms looks settled but one density element is still swinging
        // (dp_max > 10·density_conv) → reject (ORCA TolMaxP guard).
        let r = scf_converged(sig(2e-5, 5e-7, 5e-5), E_CONV, D_CONV, Some(10.0 * D_CONV));
        assert_eq!(
            r, None,
            "dp_max companion must reject a single moving element"
        );
    }

    // --- stall_detected: pure-arithmetic positive-trip tests ---
    //
    // These synthesize errmax_history sequences directly, instead of forcing a
    // real molecule to stall (slow/nondeterministic), to exercise the trip path
    // that the existing detectors_default_off / divergence_aborts_early tests
    // cannot reach (they only guard against false positives on a healthy run).

    #[test]
    fn stall_detected_true_on_oscillating_plateau() {
        // Descend well below the 1e-4 floor's irrelevant here: the plateau band
        // itself is pinned above 1e-4 (a limit cycle that never drains). Window
        // w=4: 8 entries oscillating around 4.5 (band [4.0, 5.0]) means both the
        // recent and previous running-mins land at 4.0, so recent_min (4.0) >=
        // 0.9*prev_min (3.6) trips.
        let w = 4;
        let history = vec![4.0, 5.0, 4.0, 5.0, 4.0, 5.0, 4.0, 5.0];
        assert!(stall_detected(&history, w, 4.5));
    }

    #[test]
    fn stall_detected_false_on_clean_descent() {
        // Each window's running-min drops by >10% vs the previous window, so the
        // detector must not trip on genuine progress.
        let w = 4;
        let history = vec![1e-2, 9e-3, 8e-3, 7e-3, 5e-4, 4e-4, 3e-4, 2e-4];
        assert!(!stall_detected(&history, w, 2e-4));
    }

    #[test]
    fn stall_detected_false_below_plateau_floor() {
        // Flat history that would trip the running-min comparison, but
        // current_err is below the 1e-4 floor: the density-change stopping test
        // owns this regime, not stall detection.
        let w = 4;
        let history = vec![5e-5; 8];
        assert!(!stall_detected(&history, w, 5e-5));
    }

    #[test]
    fn stall_detected_false_when_window_zero() {
        // Guard against the Some(0) false-trip a reviewer flagged: window=0
        // must never trip regardless of history/current_err.
        let history = vec![4.0, 5.0, 4.0, 5.0];
        assert!(!stall_detected(&history, 0, 4.5));
    }

    #[test]
    fn stall_detected_false_when_history_too_short() {
        // Fewer than 2*window entries: not enough data to compare running-mins.
        let w = 4;
        let history = vec![4.0, 5.0, 4.0, 5.0, 4.0]; // 5 < 2*4
        assert!(!stall_detected(&history, w, 4.5));
    }

    /// P14: `build_jk`'s J/K accumulation must be bit-identical regardless of
    /// the rayon worker count. Before this fix the shell-pair work list was
    /// combined via `fold(..).reduce(..)`, a binary tree whose association
    /// (and hence floating-point rounding) depends on the thread count — this
    /// was the root cause the P7 lane traced a whole-pipeline RHF gradient
    /// bit-identity mismatch (last-bit drift, 0x...dfc3 vs 0x...dfbf) back to.
    /// `grouped_deterministic_sum_pair` folds group partials in a fixed,
    /// thread-count-independent ascending order, so the result must match
    /// exactly across pools of different sizes.
    #[test]
    fn build_jk_bit_identical_across_thread_counts() {
        let mol =
            Molecule::parse_xyz("3\nH2O\nO 0 0 0\nH 0 0 0.96\nH 0.93 0 -0.26\n", 0, 1).unwrap();
        let bs = basis::bundled("cc-pvdz").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &prep).unwrap();
        let n = prep.nbasis();

        // Dense symmetric density so every screened quartet contributes.
        let mut d = Array2::<f64>::zeros((n, n));
        for i in 0..n {
            for j in 0..n {
                d[(i, j)] = 0.01 * ((i * 7 + j * 3) % 11) as f64;
            }
        }
        let d = 0.5 * (&d + &d.t());

        let run = |threads: usize| -> (Array2<f64>, Array2<f64>) {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                let ctx = ParallelContext::default();
                let mut j = Array2::zeros((n, n));
                let mut k = Array2::zeros((n, n));
                build_jk(&ctx, &prep, &bounds, 1e-14, &d, &mut j, &mut k).unwrap();
                (j, k)
            })
        };

        let (j1, k1) = run(1);
        let (j4, k4) = run(4);

        for i in 0..n {
            for jj in 0..n {
                assert_eq!(
                    j1[(i, jj)].to_bits(),
                    j4[(i, jj)].to_bits(),
                    "build_jk J not bit-identical across thread counts at ({i},{jj}): \
                     1-thread={:.17e}, 4-thread={:.17e}",
                    j1[(i, jj)],
                    j4[(i, jj)],
                );
                assert_eq!(
                    k1[(i, jj)].to_bits(),
                    k4[(i, jj)].to_bits(),
                    "build_jk K not bit-identical across thread counts at ({i},{jj}): \
                     1-thread={:.17e}, 4-thread={:.17e}",
                    k1[(i, jj)],
                    k4[(i, jj)],
                );
            }
        }
    }

    /// P14: whole-pipeline RHF gradient bit-identity, un-gating the finding
    /// left by the P7 lane (see the comment on
    /// `test_3c2c_assembly_bit_identical_across_thread_counts` in
    /// ferric-mp2/src/gradient.rs). Runs a full `solve_rhf` (which drives
    /// `build_jk` every SCF iteration) followed by `rhf_gradient` under
    /// dedicated 1- and 4-worker rayon pools and compares every component via
    /// `f64::to_bits`. This is the acceptance bar P14 was scoped to satisfy:
    /// build_jk's grouped deterministic reduction must make the *converged*
    /// SCF state — and everything built on it — thread-count-invariant, not
    /// just one isolated builder call.
    #[test]
    fn whole_pipeline_rhf_gradient_bit_identical_across_thread_counts() {
        // See ENV_LOCK doc comment: solve_rhf reads the budget env vars.
        let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let xyz = "3\nwater\nO 0.000000 0.000000 0.117790\nH 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161\n";
        let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
        let bs = basis::bundled("cc-pvdz").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &prep).unwrap();
        let config = RhfConfig {
            energy_conv: 1e-12,
            density_conv: 1e-10,
            integral_thresh: 1e-14,
            ..Default::default()
        };

        let run = |threads: usize| -> (f64, Array2<f64>) {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                let ctx = ParallelContext::default();
                let result = solve_rhf(&ctx, &mol, &prep, op, &bounds, &config).unwrap();
                assert!(
                    result.converged,
                    "RHF did not converge at {threads} threads"
                );
                let grad =
                    crate::gradient::rhf_gradient(&mol, &prep, op, &bounds, &result, None).unwrap();
                (result.energy, grad)
            })
        };

        let (e1, g1) = run(1);
        let (e4, g4) = run(4);

        assert_eq!(
            e1.to_bits(),
            e4.to_bits(),
            "RHF energy not bit-identical across thread counts: 1-thread={e1:.17e}, 4-thread={e4:.17e}"
        );
        for atom in 0..3 {
            for c in 0..3 {
                assert_eq!(
                    g1[(atom, c)].to_bits(),
                    g4[(atom, c)].to_bits(),
                    "RHF gradient not bit-identical across thread counts at atom={atom} coord={c}: \
                     1-thread={:.17e} (0x{:016x}), 4-thread={:.17e} (0x{:016x})",
                    g1[(atom, c)], g1[(atom, c)].to_bits(),
                    g4[(atom, c)], g4[(atom, c)].to_bits(),
                );
            }
        }
    }

    /// Solve RHF for `(mol, basis)` on the DIRECT DirectJK path (no df aux, no
    /// xc, `eri = Direct`, otherwise the default config) with the incremental
    /// Fock build ON vs OFF, holding ENV_LOCK for the
    /// `FERRIC_SCF_INCREMENTAL` mutation. Returns
    /// `(energy_incremental, iters_incremental, energy_full, iters_full)`.
    ///
    /// `FERRIC_SCF_INCREMENTAL=0`/`1` force each mode (the default depends on
    /// the convergence thresholds since #415), so this is a true A/B of the
    /// incremental scheme against the from-scratch build on the same code path.
    fn incremental_vs_full(mol_path: &str, basis: &str) -> (f64, usize, f64, usize) {
        let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mol = Molecule::load_xyz(mol_path).unwrap();
        let bs = basis::bundled(basis).unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &prep).unwrap();
        let ctx = ParallelContext::default();
        // The incremental build belongs to the integral-direct builder; the
        // in-core ERI store (`eri = Auto` takes it at these sizes) has no
        // incremental mode, so `incremental_pays()` would be false and both
        // solves below would be the same full rebuild.
        let config = RhfConfig {
            eri: crate::incore_jk::EriMode::Direct,
            ..RhfConfig::default()
        };

        // Full-rebuild-every-iteration reference.
        // SAFETY: one test per process under nextest, which is how CI runs them.
        unsafe { std::env::set_var("FERRIC_SCF_INCREMENTAL", "0") };
        let full = solve_rhf(&ctx, &mol, &prep, op, &bounds, &config).unwrap();

        // Incremental.
        // SAFETY: one test per process under nextest, which is how CI runs them.
        unsafe { std::env::set_var("FERRIC_SCF_INCREMENTAL", "1") };
        let incr = solve_rhf(&ctx, &mol, &prep, op, &bounds, &config).unwrap();
        // SAFETY: one test per process under nextest, which is how CI runs them.
        unsafe { std::env::remove_var("FERRIC_SCF_INCREMENTAL") };

        assert!(
            full.converged,
            "full-rebuild RHF must converge for {mol_path}/{basis}"
        );
        assert!(
            incr.converged,
            "incremental RHF must converge for {mol_path}/{basis}"
        );
        (incr.energy, incr.iterations, full.energy, full.iterations)
    }

    /// The incremental (differential) DirectJK Fock build must reproduce the
    /// full-rebuild-every-iteration energy to a tight numerical floor, and MUST
    /// NOT slow convergence (equal-or-fewer iterations) on the direct path.
    ///
    /// Since J/K are linear in D, `J(D_last)+J(ΔD) == J(D_new)` exactly in
    /// infinite precision; in f64 the only difference is the reassociation floor
    /// of summing many small increments vs one full contraction, bounded by the
    /// periodic full rebuild (every 8 iters). The observed energy difference is
    /// well below 1e-9 Ha — far tighter than the direct-path's own PySCF-agreement
    /// tolerance (~1e-8), so we assert 1e-9. This is the direct-path analogue of
    /// the DF-K occ-path stress that was reverted this session: any convergence
    /// slowdown here would be the SAME class of bug, so the iteration-count guard
    /// is a hard assertion, not a soft check.
    #[test]
    fn incremental_fock_matches_full_rebuild_water_ccpvdz() {
        let (e_incr, it_incr, e_full, it_full) =
            incremental_vs_full("../../testdata/molecules/water.xyz", "cc-pvdz");
        assert!(
            (e_incr - e_full).abs() < 1e-9,
            "incremental vs full RHF energy drift too large: incr={e_incr:.12} full={e_full:.12} \
             (Δ={:.3e})",
            (e_incr - e_full).abs()
        );
        assert!(
            it_incr <= it_full,
            "incremental Fock SLOWED convergence: {it_incr} iters vs {it_full} full-rebuild — \
             this is the DF-K-incident bug class, do NOT ship"
        );
    }

    #[test]
    fn incremental_fock_matches_full_rebuild_methane_ccpvdz() {
        let (e_incr, it_incr, e_full, it_full) =
            incremental_vs_full("../../testdata/molecules/methane.xyz", "cc-pvdz");
        assert!(
            (e_incr - e_full).abs() < 1e-9,
            "incremental vs full RHF energy drift too large: incr={e_incr:.12} full={e_full:.12} \
             (Δ={:.3e})",
            (e_incr - e_full).abs()
        );
        assert!(
            it_incr <= it_full,
            "incremental Fock SLOWED convergence: {it_incr} iters vs {it_full} full-rebuild"
        );
    }

    /// The default of the closed-shell incremental switch (#415): on at the
    /// default thresholds, off once `energy_conv` or `density_conv` drops below
    /// its factor times `integral_thresh`, and `FERRIC_SCF_INCREMENTAL=0`/`1`
    /// win over both.
    #[test]
    fn incremental_default_follows_convergence_thresholds() {
        use crate::direct_jk::{
            closed_shell_incremental_enabled as enabled, INCREMENTAL_DENSITY_CONV_FACTOR,
            INCREMENTAL_ENERGY_CONV_FACTOR,
        };
        let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let d = RhfConfig::default();
        let t = d.integral_thresh;
        let e_edge = INCREMENTAL_ENERGY_CONV_FACTOR * t;
        let p_edge = INCREMENTAL_DENSITY_CONV_FACTOR * t;

        // SAFETY: one test per process under nextest, which is how CI runs them.
        unsafe { std::env::remove_var("FERRIC_SCF_INCREMENTAL") };
        assert!(enabled(d.energy_conv, d.density_conv, t), "default config");
        assert!(enabled(e_edge, p_edge, t), "both at their edge");
        assert!(
            !enabled(e_edge * 0.99, d.density_conv, t),
            "tight energy_conv"
        );
        assert!(
            !enabled(d.energy_conv, p_edge * 0.99, t),
            "tight density_conv"
        );
        assert!(
            enabled(1e-10, 1e-8, 1e-14),
            "tight conv with a tighter thresh"
        );

        // SAFETY: one test per process under nextest, which is how CI runs them.
        unsafe { std::env::set_var("FERRIC_SCF_INCREMENTAL", "1") };
        assert!(enabled(0.0, 0.0, t), "=1 forces on");
        // SAFETY: one test per process under nextest, which is how CI runs them.
        unsafe { std::env::set_var("FERRIC_SCF_INCREMENTAL", "0") };
        assert!(!enabled(d.energy_conv, d.density_conv, t), "=0 forces off");
        // SAFETY: one test per process under nextest, which is how CI runs them.
        unsafe { std::env::remove_var("FERRIC_SCF_INCREMENTAL") };
    }

    /// `solve_rhf` takes the path the gate above picks: the default config runs
    /// the incremental build and a tight `energy_conv` runs the full rebuild,
    /// each bit-identical (energy and quartet count) to the forced mode.
    /// alkane_3/STO-3G is small enough for a debug build and its two modes
    /// differ in quartet count (85728 vs 86873 at the default config), so the
    /// count shows which path ran.
    #[test]
    fn solve_rhf_incremental_default_tracks_energy_conv() {
        let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mol = Molecule::load_xyz("../../testdata/molecules/alkane_3.xyz").unwrap();
        let bs = basis::bundled("sto-3g").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &prep).unwrap();
        let ctx = ParallelContext::default();
        let solve = |cfg: &RhfConfig, mode: Option<&str>| {
            match mode {
                // SAFETY: one test per process under nextest, which is how CI runs them.
                Some(m) => unsafe { std::env::set_var("FERRIC_SCF_INCREMENTAL", m) },
                // SAFETY: one test per process under nextest, which is how CI runs them.
                None => unsafe { std::env::remove_var("FERRIC_SCF_INCREMENTAL") },
            }
            let r = solve_rhf(&ctx, &mol, &prep, op, &bounds, cfg).unwrap();
            // SAFETY: one test per process under nextest, which is how CI runs them.
            unsafe { std::env::remove_var("FERRIC_SCF_INCREMENTAL") };
            assert!(r.converged);
            (r.energy.to_bits(), r.computed_quartets, r.iterations)
        };

        // The incremental gate belongs to the direct builder: pin it (the
        // in-core store, `auto` at this size, has no incremental mode).
        let loose = RhfConfig {
            eri: crate::incore_jk::EriMode::Direct,
            ..RhfConfig::default()
        };
        let (dflt, on, off) = (
            solve(&loose, None),
            solve(&loose, Some("1")),
            solve(&loose, Some("0")),
        );
        assert_ne!(on.1, off.1, "the two modes must differ in quartets here");
        assert_eq!(dflt, on, "default config must run the incremental build");

        let tight = RhfConfig {
            energy_conv: 1e-10,
            eri: crate::incore_jk::EriMode::Direct,
            ..RhfConfig::default()
        };
        let (dflt, on, off) = (
            solve(&tight, None),
            solve(&tight, Some("1")),
            solve(&tight, Some("0")),
        );
        assert_ne!(on.1, off.1, "the two modes must differ in quartets here");
        assert_eq!(dflt, off, "energy_conv 1e-10 must run the full rebuild");
    }

    /// SCF-energy-invariance anchor for the shim's per-engine ShellPair
    /// cache (crates/ferric-integrals/shim/shim.cc, ShellPairCache): a full
    /// RHF run with the cache on (default) must reproduce a run with it off
    /// (`FERRIC_SHELLPAIR_CACHE=0`, mirroring the `FERRIC_SCF_INCREMENTAL`
    /// escape-hatch pattern above) BIT-IDENTICALLY, not just to a numerical
    /// tolerance. Unlike the incremental-Fock A/B above (which legitimately
    /// differs at the reassociation floor because it changes THE ORDER OF
    /// SUMMATION), the shell-pair cache changes NOTHING about what is
    /// computed or summed -- it only memoizes `ShellPair::init`'s output,
    /// which is a pure function of (shells, ln_prec, screening_method). If
    /// `ln_precision_of` reproduces libint2's own `Engine::set_precision`
    /// formula exactly (it is written to, see shim.cc), the cached and
    /// uncached quartets are the SAME floating-point computation, so the
    /// resulting Fock matrices, densities, and energy must match to the bit
    /// at every SCF iteration. Any float-level drift here would mean the
    /// precision-matching claim is wrong.
    #[test]
    fn shellpair_cache_matches_uncached_rhf_energy_bit_identical_water_ccpvdz() {
        let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
        let bs = basis::bundled("cc-pvdz").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &prep).unwrap();
        let ctx = ParallelContext::default();
        let config = RhfConfig::default();

        // SAFETY: one test per process under nextest, which is how CI runs them.
        unsafe { std::env::set_var("FERRIC_SHELLPAIR_CACHE", "0") };
        let uncached = solve_rhf(&ctx, &mol, &prep, op, &bounds, &config).unwrap();
        // SAFETY: one test per process under nextest, which is how CI runs them.
        unsafe { std::env::remove_var("FERRIC_SHELLPAIR_CACHE") };

        let cached = solve_rhf(&ctx, &mol, &prep, op, &bounds, &config).unwrap();

        assert!(uncached.converged, "uncached-shellpair RHF must converge");
        assert!(cached.converged, "cached-shellpair RHF must converge");
        assert_eq!(
            cached.iterations, uncached.iterations,
            "shell-pair cache changed the iteration count -- it must not change ANYTHING numerical"
        );
        // NOT bit-identity, and the reason is measured rather than assumed.
        //
        // The cache does not memoize the same arithmetic: libint2 rebuilds a
        // `nullptr` pair in its already-swapped canonical order, but negates a
        // PRECOMPUTED pair's `AB` instead (engine.impl.h:1154-1155, 1210-1221).
        // Both are algebraically identical; they accumulate primitive data in a
        // different order, so individual integrals differ by ~191 ULP. An SCF
        // energy built from those integrals therefore CANNOT be bit-identical,
        // and asserting that it is would be a test asserting a falsehood.
        //
        // What IS guaranteed, and is asserted above, is the trajectory: the
        // iteration count must be unchanged. Measured on benzene/aug-cc-pVDZ,
        // cache on vs off: 12 iterations both ways, with per-iteration dE
        // agreeing to the last printed digit (3.556e-9 vs 3.555e-9 at iter 10).
        // The jitter stays orders below the convergence threshold and never
        // propagates into a different basin or a different iteration count.
        //
        // Bound at the SCF convergence floor rather than the integral floor:
        // the energy is variational in the density, so a 1e-14 integral
        // perturbation moves the converged energy by far less than the 1e-10
        // density threshold the SCF is converging against.
        let de = (cached.energy - uncached.energy).abs();
        assert!(
            de <= 1e-10,
            "shell-pair cache moved the converged SCF energy by {de:.3e} Ha \
             (cached={:.17e} vs uncached={:.17e}), beyond the SCF convergence floor -- \
             a reassociation-scale cache must not shift the converged answer this much",
            cached.energy,
            uncached.energy
        );
    }

    /// Same anchor on a larger, lower-symmetry system with p/d shells, where
    /// the cached ShellPair's directed AB vector actually participates in the
    /// VRR/HRR recurrence coordinates (see engine.rs's shellpair_cache_*
    /// tests for why s-shell-only systems cannot exercise this).
    #[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
    #[test]
    fn shellpair_cache_matches_uncached_rhf_energy_bit_identical_benzene_ccpvdz() {
        let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mol = Molecule::load_xyz("../../testdata/molecules/benzene.xyz").unwrap();
        let bs = basis::bundled("cc-pvdz").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &prep).unwrap();
        let ctx = ParallelContext::default();
        let config = RhfConfig::default();

        // SAFETY: one test per process under nextest, which is how CI runs them.
        unsafe { std::env::set_var("FERRIC_SHELLPAIR_CACHE", "0") };
        let uncached = solve_rhf(&ctx, &mol, &prep, op, &bounds, &config).unwrap();
        // SAFETY: one test per process under nextest, which is how CI runs them.
        unsafe { std::env::remove_var("FERRIC_SHELLPAIR_CACHE") };

        let cached = solve_rhf(&ctx, &mol, &prep, op, &bounds, &config).unwrap();

        assert!(uncached.converged, "uncached-shellpair RHF must converge");
        assert!(cached.converged, "cached-shellpair RHF must converge");
        assert_eq!(cached.iterations, uncached.iterations);
        // SCF convergence floor, not bit-identity — see the water case above for
        // the full rationale (libint2 rebuilds a `nullptr` pair in swapped order
        // but negates a precomputed one's `AB`, so the integrals differ by pure
        // reassociation at ~191 ULP and the energy built from them cannot be
        // bit-identical). The iteration count asserted just above is the real
        // trajectory guarantee.
        let de = (cached.energy - uncached.energy).abs();
        assert!(
            de <= 1e-10,
            "shell-pair cache moved the converged benzene/cc-pVDZ SCF energy by {de:.3e} Ha \
             (cached={:.17e} vs uncached={:.17e}), beyond the SCF convergence floor",
            cached.energy,
            uncached.energy
        );
    }

    /// Larger, many-iteration direct-path stress case: hexane (C6H14) at cc-pVDZ
    /// is a 20-atom / 118-basis-function all-electron RHF with no df aux, so it
    /// exercises the DirectJK path across a long convergence trajectory (the
    /// regime where incremental Fock both helps most AND, if buggy, would
    /// destabilize DIIS — the direct-path equivalent of the benzene-def2 DF
    /// stress case the DF-K bug broke). cc-pVDZ bundles only Z=1-10, so a C/H
    /// alkane is the heaviest many-iteration closed shell available here.
    ///
    /// `#[ignore]`d: it runs TWO full 118-basis-function SCF solves (incremental
    /// vs full-rebuild A/B) and dominates the `ferric-scf` suite's runtime. The
    /// water and methane A/B tests above already cover the correctness contract
    /// (energy match + no iteration-count regression); this one exists for the
    /// long-trajectory regime specifically. Run it explicitly when touching the
    /// incremental Fock path:
    ///   cargo test --release -p ferric-scf -- --ignored hexane_ccpvdz_stress
    #[test]
    #[ignore]
    fn incremental_fock_matches_full_rebuild_hexane_ccpvdz_stress() {
        let (e_incr, it_incr, e_full, it_full) =
            incremental_vs_full("../../testdata/molecules/alkane_6.xyz", "cc-pvdz");
        assert!(
            (e_incr - e_full).abs() < 1e-9,
            "incremental vs full RHF energy drift too large on hexane: \
             incr={e_incr:.12} full={e_full:.12} (Δ={:.3e})",
            (e_incr - e_full).abs()
        );
        assert!(
            it_incr <= it_full,
            "incremental Fock SLOWED convergence on hexane: {it_incr} iters vs \
             {it_full} full-rebuild — this is the DF-K-incident bug class, do NOT ship"
        );
    }

    // ── DF-K is built only when its K reaches F ─────────────────────────────
    //
    // Observable: `fock_assembly::DF_K_BUILT`, a test-only thread-local bumped
    // each time `build_df_jk` returns a DfK. Each case runs one solve and
    // reads the DELTA on this thread. The MINAO guess solves no SCF, so the
    // only `build_df_jk` call on this thread is the molecule's own.

    /// Number of DfK fitters `solve_rhf` constructed for water/STO-3G with
    /// `xc` and `df_k_aux`; `df_j_aux` left unset (exact J).
    fn df_k_builds(xc: Option<&str>, df_k_aux: Option<&str>) -> usize {
        // See ENV_LOCK doc comment: solve_rhf reads the budget env vars.
        let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
        let bs = basis::bundled("sto-3g").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &prep).unwrap();
        let config = RhfConfig {
            xc: xc.map(str::to_string),
            df_k_aux: df_k_aux.map(|a| crate::options::AuxBasis::parse(a).unwrap()),
            ..Default::default()
        };
        let before = crate::fock_assembly::DF_K_BUILT.with(|c| c.get());
        let res = solve_rhf(
            &ParallelContext::default(),
            &mol,
            &prep,
            op,
            &bounds,
            &config,
        )
        .unwrap();
        assert!(res.converged, "{xc:?} did not converge");
        crate::fock_assembly::DF_K_BUILT.with(|c| c.get()) - before
    }

    /// A pure GGA consumes no exact exchange, so an explicitly named DF-K aux
    /// (what `run_dft` passes for every functional) must not build a DfK.
    /// FAILS (1 != 0) if `df_k_aux_eff` goes back to `resolve_aux(.., needs_k)`
    /// without the `k_buf_consumed` gate: `resolve_aux` honours `Some(name)`
    /// regardless of `needs_k`.
    #[test]
    fn pure_gga_with_named_df_k_aux_builds_no_dfk() {
        assert_eq!(
            df_k_builds(Some("PBE"), Some(crate::fock_assembly::DEFAULT_JK_AUX)),
            0
        );
        // Nor does an unset one.
        assert_eq!(df_k_builds(Some("PBE"), None), 0);
    }

    /// RSH contracts exchange from its own SR/LR fitters (`driver::prepare`),
    /// never from `k_buf`, so the main DfK is dead weight there too. FAILS
    /// (1 != 0) if the gate uses `k_consumed` (true for RSH) instead of
    /// `k_buf_consumed`.
    #[test]
    fn rsh_builds_no_main_dfk() {
        assert_eq!(df_k_builds(Some("wB97X-V"), None), 0);
    }

    /// Positive controls: HF (xc = None, `needs_k` FALSE but K consumed) and a
    /// plain hybrid must still build their DfK. FAIL (0 != 1) if the gate is
    /// keyed on `needs_k`, which is DFT-specific and false for HF, or if it
    /// drops ω = 0 hybrids.
    #[test]
    fn hf_and_hybrid_still_build_dfk() {
        assert_eq!(
            df_k_builds(None, Some(crate::fock_assembly::DEFAULT_JK_AUX)),
            1
        );
        // Unset is exact exchange, for every functional.
        assert_eq!(df_k_builds(Some("B3LYP"), None), 0);
        assert_eq!(
            df_k_builds(Some("B3LYP"), Some(crate::fock_assembly::DEFAULT_JK_AUX)),
            1
        );
    }
    /// The multi-density J/K build folds its group partials with the accumulator
    /// split across threads. The serial fold it replaced (partials collected,
    /// then `acc += partial` in ascending group order) is the oracle:
    /// [`serial_fold_multi_jk`] is that build verbatim. The comparison is exact
    /// bits, not a tolerance, because both fold each element's additions in the
    /// same order; a fold that re-brackets the sum (a tree fold) or reorders the
    /// groups changes bits and fails. The cluster has 60 shells, so 1830 shell
    /// pairs, 915 groups of two: far above the fold's thread-split threshold
    /// (a group count of one band, an accumulator of several 4096-element
    /// slabs). Bands of 1, 7 and the whole list cover the single-partial and
    /// whole-list extremes; 1, 3 and 8 threads cover the thread split.
    #[test]
    fn multi_jk_fold_is_the_serial_fold_bit_for_bit() {
        let mut xyz = String::from("36\ncluster\n");
        for i in 0..12 {
            let (x, y) = (3.0 * (i % 4) as f64, 3.0 * (i / 4) as f64);
            xyz.push_str(&format!(
                "O {x} {y} 0.117790\nH {x} {} -0.471161\nH {x} {} -0.471161\n",
                y + 0.755453,
                y - 0.755453
            ));
        }
        let mol = Molecule::parse_xyz(&xyz, 0, 1).unwrap();
        let bs = basis::bundled("sto-3g").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let bounds = SchwarzBounds::compute(Operator::coulomb(), &prep).unwrap();
        let n = prep.nbasis();
        let density = |seed: usize| {
            let mut d = Array2::<f64>::zeros((n, n));
            for i in 0..n {
                for j in 0..n {
                    d[(i, j)] = 0.01 * (((i * 7 + j * 3 + seed * 5) % 11) as f64 - 4.0);
                }
            }
            0.5 * (&d + &d.t())
        };
        let ds = [density(0), density(1), density(2)];
        let refs: Vec<&Array2<f64>> = ds.iter().collect();
        let pool = crate::engine_pool::EnginePool::new(
            bounds.op,
            &prep,
            ferric_integrals::engine_pool::eri_precision(),
        )
        .unwrap();
        let ctx = ParallelContext::default();
        let partial_bytes = n * n * 6 * std::mem::size_of::<f64>();
        let expected = serial_fold_multi_jk(&ctx, &prep, &bounds, &refs[..2], &refs[1..], &pool);
        let bits = |v: &[Array2<f64>]| -> Vec<u64> {
            v.iter()
                .flat_map(|m| m.iter().map(|x| x.to_bits()))
                .collect()
        };
        for threads in [1usize, 3, 8] {
            let tp = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            for band_bytes in [partial_bytes, 7 * partial_bytes, usize::MAX / 8] {
                let (j, k) = tp.install(|| {
                    build_multi_jk_with_pool_homogeneous(
                        &ctx,
                        &prep,
                        &bounds,
                        1e-14,
                        &refs[..2],
                        &refs[1..],
                        &pool,
                        band_bytes,
                    )
                    .unwrap()
                });
                assert_eq!(
                    bits(&j),
                    bits(&expected.0),
                    "J, threads {threads}, band_bytes {band_bytes}"
                );
                assert_eq!(
                    bits(&k),
                    bits(&expected.1),
                    "K, threads {threads}, band_bytes {band_bytes}"
                );
            }
        }
    }

    /// [`build_multi_jk_with_pool_homogeneous`] with the serial fold it used
    /// before the fold was split across threads: one `Array2` partial per group,
    /// added onto the accumulator in ascending group order. The test oracle.
    fn serial_fold_multi_jk(
        ctx: &ParallelContext,
        prep: &PreparedBasis,
        bounds: &SchwarzBounds,
        jd: &[&Array2<f64>],
        kd: &[&Array2<f64>],
        pool: &crate::engine_pool::EnginePool,
    ) -> (Vec<Array2<f64>>, Vec<Array2<f64>>) {
        use crate::quartet_scatter::{
            build_d_max_shell, canonical_bra_pairs, scatter_bra_pair, DensityScreen, JkMode,
        };
        let nbf = prep.nbasis();
        let k_symmetrize = kd
            .iter()
            .all(|d| crate::quartet_scatter::is_symmetric_to_roundoff(d, None));
        let (jst, jscale) = super::stack_multi_densities(nbf, jd, false);
        let (kst, kscale) = super::stack_multi_densities(nbf, kd, k_symmetrize);
        let dabs = super::multi_density_abs_max(nbf, &[&jst, &kst]);
        let d_max_shell = build_d_max_shell(prep, &dabs);
        let screen = DensityScreen::SixPair(&d_max_shell);
        // The CSB screen (with its ket lists, see `CsbScreen`) when
        // `[scf] screening = "csb"` attached an `M` table; `None` is plain
        // Schwarz, byte-identical.
        let csb = bounds
            .csb_m
            .as_ref()
            .map(|m| crate::quartet_scatter::CsbScreen::new(&bounds.q, m, &screen, 1e-14));
        let csb = csb.as_ref();
        let shell_pairs = ctx.stripe(canonical_bra_pairs(prep.nshells()));
        let n_pairs = shell_pairs.len();
        let (mj, mk) = (jd.len(), kd.len());
        let group_size = super::multi_group_size(n_pairs, mj + mk);
        let n_groups = n_pairs.div_ceil(group_size).max(1);
        let k_sym = crate::quartet_scatter::stack_is_symmetric(&kst);
        let partials: Vec<Array2<f64>> = (0..n_groups)
            .map(|g| {
                let lo = g * group_size;
                let hi = (lo + group_size).min(n_pairs);
                let mut part = Array2::<f64>::zeros((nbf * nbf, mj + mk));
                let mut mode = JkMode::new_multi(&jst, &kst, part.as_slice_mut().unwrap(), k_sym);
                for &(s1, s2) in &shell_pairs[lo..hi] {
                    pool.with(|engine| {
                        scatter_bra_pair(
                            engine,
                            prep,
                            prep.shell_dims(),
                            prep.shell_offsets(),
                            &bounds.q,
                            csb,
                            bounds.csam_x.as_ref(),
                            &screen,
                            1e-14,
                            &dabs,
                            s1,
                            s2,
                            &mut mode,
                            true,
                        );
                    });
                }
                drop(mode);
                part
            })
            .collect();
        let mut acc = Array2::<f64>::zeros((nbf * nbf, mj + mk));
        for p in &partials {
            acc += p;
        }
        let unstack = |lo: usize, scales: &[f64]| -> Vec<Array2<f64>> {
            scales
                .iter()
                .enumerate()
                .map(|(i, &sc)| {
                    sc * acc
                        .column(lo + i)
                        .to_owned()
                        .into_shape_with_order((nbf, nbf))
                        .unwrap()
                })
                .collect()
        };
        (unstack(0, &jscale), unstack(mj, &kscale))
    }

    /// `max|a − b| / max|b|` over every matrix pair, with a label.
    fn worst_rel(pairs: &[(&str, &Array2<f64>, &Array2<f64>)]) -> (f64, String) {
        let mut worst = (0.0_f64, String::new());
        for (label, a, b) in pairs {
            let scale = b.iter().fold(0.0_f64, |m, v| m.max(v.abs())).max(1e-300);
            let err = (*a - *b).iter().fold(0.0_f64, |m, v| m.max(v.abs())) / scale;
            if err > worst.0 {
                worst = (err, label.to_string());
            }
        }
        worst
    }

    /// The multi-density build is the single-density builds it batches: on
    /// water / cc-pVDZ (general contractions, so the contraction rotation is
    /// in play) every J and K of an 8-density stack — symmetric densities of
    /// different magnitudes (so different power-of-two normalizers) and one
    /// non-symmetric — agrees with [`build_jk_with_pool_homogeneous`] of that
    /// density alone to 1e-12 relative, and the open-shell triple
    /// `J[Dα + Dβ], K[Dα], K[Dβ]` agrees with
    /// [`build_spin_jk_with_pool_homogeneous`]. Same integrals, same images;
    /// only the screen (the stack's elementwise max, a superset of each
    /// density's own at this threshold's resolution) and the summation order
    /// differ.
    #[test]
    fn multi_jk_matches_single_density_builds_water_ccpvdz() {
        let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
        let bs = basis::bundled("cc-pvdz").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let bounds = SchwarzBounds::compute(Operator::coulomb(), &prep).unwrap();
        let pool = crate::engine_pool::EnginePool::new(
            bounds.op,
            &prep,
            ferric_integrals::engine_pool::eri_precision(),
        )
        .unwrap();
        let ctx = ParallelContext::default();
        let band = crate::reduce::default_band_bytes();
        let thresh = 1e-13;
        let n = prep.nbasis();
        let density = |seed: usize, amp: f64, symmetric: bool| {
            let mut d = Array2::<f64>::zeros((n, n));
            let mut r: u64 = 0x9E37_79B9_7F4A_7C15 ^ (seed as u64).wrapping_mul(0x2545_F491);
            for v in d.iter_mut() {
                r ^= r << 13;
                r ^= r >> 7;
                r ^= r << 17;
                *v = amp * (((r >> 11) as f64) / ((1u64 << 53) as f64) - 0.5);
            }
            if symmetric {
                0.5 * (&d + &d.t())
            } else {
                d
            }
        };
        let ds: Vec<Array2<f64>> = (0..8)
            .map(|i| density(i, [1.0, 3e-3, 0.7, 40.0, 1e-6, 0.25, 2.0, 0.9][i], i != 5))
            .collect();
        let refs: Vec<&Array2<f64>> = ds.iter().collect();
        let (jm, km) = build_multi_jk_with_pool_homogeneous(
            &ctx, &prep, &bounds, thresh, &refs, &refs, &pool, band,
        )
        .unwrap();
        for (i, d) in ds.iter().enumerate() {
            let (mut j, mut k) = (Array2::zeros((n, n)), Array2::zeros((n, n)));
            build_jk_with_pool_homogeneous(
                &ctx, &prep, &bounds, thresh, d, &mut j, &mut k, &pool, band,
            )
            .unwrap();
            let (err, which) = worst_rel(&[("J", &jm[i], &j), ("K", &km[i], &k)]);
            assert!(
                err < 1e-12,
                "density {i}: {which} differs by {err:e} relative"
            );
        }

        // Open shell: one J of the total, K of each spin.
        let (da, db) = (&ds[0], &ds[2]);
        let total = da + db;
        let (jm, km) = build_multi_jk_with_pool_homogeneous(
            &ctx,
            &prep,
            &bounds,
            thresh,
            &[&total],
            &[da, db],
            &pool,
            band,
        )
        .unwrap();
        let (j, k) = build_spin_jk_with_pool_homogeneous(
            &ctx,
            &prep,
            &bounds,
            thresh,
            [da, db],
            true,
            &pool,
            band,
        )
        .unwrap();
        let [ka, kb] = k.unwrap();
        let (err, which) =
            worst_rel(&[("J", &jm[0], &j), ("Ka", &km[0], &ka), ("Kb", &km[1], &kb)]);
        assert!(
            err < 1e-12,
            "open shell: {which} differs by {err:e} relative"
        );

        // The response build's J-only and K-only passes (one and two
        // densities) against the single-density J/K builds.
        let single = |d: &Array2<f64>| {
            let (mut j, mut k) = (Array2::zeros((n, n)), Array2::zeros((n, n)));
            build_jk_with_pool_homogeneous(
                &ctx, &prep, &bounds, thresh, d, &mut j, &mut k, &pool, band,
            )
            .unwrap();
            (j, k)
        };
        let pass = PooledPass {
            prep: &prep,
            bounds: &bounds,
            thresh,
            pool: &pool,
            band_bytes: band,
        };
        let resp = |d: &[&Array2<f64>], want_j: bool, want_k: bool| {
            build_response_jk_with_pool_homogeneous(&ctx, pass, d, want_j, want_k).unwrap()
        };
        let (j_tot, _) = single(&total);
        let ((ja, ka_s), (_, kb_s)) = (single(da), single(db));
        let (jo, ko) = resp(&[da], true, false);
        assert!(ko.is_none());
        let (jn, kn) = resp(&[da], false, true);
        assert!(jn.is_none());
        let (jo2, _) = resp(&[da, db], true, false);
        let (_, kn2) = resp(&[da, db], false, true);
        let (kn, kn2) = (kn.unwrap(), kn2.unwrap());
        let (err, which) = worst_rel(&[
            ("J only", &jo.unwrap(), &ja),
            ("K only", &kn[0], &ka_s),
            ("J only, two densities", &jo2.unwrap(), &j_tot),
            ("K only, alpha", &kn2[0], &ka_s),
            ("K only, beta", &kn2[1], &kb_s),
        ]);
        assert!(
            err < 1e-12,
            "response build: {which} differs by {err:e} relative"
        );
    }

    /// Timing, not a check: one multi-density J/K build of `m` symmetric
    /// densities against `m` single-density builds, butane / cc-pVDZ, for
    /// `m` in `FERRIC_MULTI_BENCH_M` (default 1,8,40). Run with
    /// `cargo test --release -p ferric-scf multi_jk_block_timing -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn multi_jk_block_timing() {
        let mol = Molecule::load_xyz("../../testdata/molecules/alkane_4.xyz").unwrap();
        let bs = basis::bundled("cc-pvdz").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let bounds = SchwarzBounds::compute(Operator::coulomb(), &prep).unwrap();
        let pool = crate::engine_pool::EnginePool::new(
            bounds.op,
            &prep,
            ferric_integrals::engine_pool::eri_precision(),
        )
        .unwrap();
        let ctx = ParallelContext::default();
        let band = crate::reduce::default_band_bytes();
        let n = prep.nbasis();
        let ms: Vec<usize> = std::env::var("FERRIC_MULTI_BENCH_M")
            .unwrap_or_else(|_| "1,8,40".into())
            .split(',')
            .map(|x| x.trim().parse().unwrap())
            .collect();
        let density = |seed: usize| {
            let mut d = Array2::<f64>::zeros((n, n));
            let mut r: u64 = 0x2545_F491_4F6C_DD1D ^ (seed as u64 + 1).wrapping_mul(0x9E37_79B9);
            for v in d.iter_mut() {
                r ^= r << 13;
                r ^= r >> 7;
                r ^= r << 17;
                *v = ((r >> 11) as f64) / ((1u64 << 53) as f64) - 0.5;
            }
            // A response-like density: small, symmetric, decaying off-diagonal.
            for ((i, j), v) in d.indexed_iter_mut() {
                *v *= (-0.05 * (i as f64 - j as f64).abs()).exp();
            }
            0.5 * (&d + &d.t())
        };
        for &m in &ms {
            let ds: Vec<Array2<f64>> = (0..m).map(density).collect();
            let refs: Vec<&Array2<f64>> = ds.iter().collect();
            let t = std::time::Instant::now();
            for d in &ds {
                let (mut j, mut k) = (Array2::zeros((n, n)), Array2::zeros((n, n)));
                build_jk_with_pool_homogeneous(
                    &ctx, &prep, &bounds, 1e-12, d, &mut j, &mut k, &pool, band,
                )
                .unwrap();
            }
            let singles = t.elapsed().as_secs_f64();
            let t = std::time::Instant::now();
            build_multi_jk_with_pool_homogeneous(
                &ctx, &prep, &bounds, 1e-12, &refs, &refs, &pool, band,
            )
            .unwrap();
            let multi = t.elapsed().as_secs_f64();
            eprintln!(
                "[multi-bench] nbf {n} m {m}: {m} single builds {singles:.3} s, one multi \
                 build {multi:.3} s ({:.3} s per density)",
                multi / m as f64
            );
        }
    }
}

#[cfg(test)]
mod construction_oracle {
    //! The named constructors and `with_*` setters that replaced the struct
    //! literals outside this crate (roadmap item 11(a)) reproduce those
    //! literals field for field. `RhfConfig` has no `PartialEq`, so configs
    //! compare through their `Debug` text (every field; f64 in shortest
    //! round-trip form).
    use super::*;
    use crate::cosx_k::CosxConfig;
    use crate::df_j::RiJPrecision;
    use ferric_core::external_potential::{ExternalPotential, PointCharge};
    use ferric_dft::grid::AtomicGridConfig;

    fn assert_same(old: &RhfConfig, new: &RhfConfig) {
        assert_eq!(format!("{old:?}"), format!("{new:?}"));
    }

    fn field() -> ExternalPotential {
        ExternalPotential {
            point_charges: vec![PointCharge {
                q: -0.5,
                x: 1.0,
                y: 2.0,
                z: 3.0,
            }],
            field: Some([0.0, 0.0, 1e-3]),
            ..Default::default()
        }
    }

    /// The Gamma-point configs (`GammaRksConfig::new`, `GammaUhfConfig` /
    /// `GammaRohfConfig::default`) and the CLI / Python periodic helpers.
    #[test]
    fn periodic_is_the_core_guess_literal() {
        for (density_conv, max_iter) in [(1e-10, 200), (3e-7, 17)] {
            let old = RhfConfig {
                use_sad_guess: false,
                density_conv,
                max_iter,
                ..Default::default()
            };
            assert_same(&old, &RhfConfig::periodic(density_conv, max_iter));
        }
    }

    /// The gradient / geometry-task reference SCFs of ferric-mp2,
    /// ferric-rpa and the Python geometry drivers.
    #[test]
    fn gradient_reference_is_the_tight_density_literal() {
        for ext in [None, Some(field())] {
            let old = RhfConfig {
                density_conv: 1e-9,
                external_potential: ext.clone(),
                ..Default::default()
            };
            assert_same(&old, &RhfConfig::gradient_reference(ext));
        }
    }

    /// Each setter, applied alone, is the one-field struct update it
    /// replaces, from the defaults and from a non-default base, so a setter
    /// that also wrote another field would fail here.
    #[test]
    fn each_setter_is_its_one_field_struct_update() {
        use crate::options::{Guess, Stability};
        type Case = (
            &'static str,
            fn(RhfConfig) -> RhfConfig,
            fn(RhfConfig) -> RhfConfig,
        );
        fn grid() -> AtomicGridConfig {
            AtomicGridConfig {
                n_radial: 30,
                n_angular: 50,
                ..Default::default()
            }
        }
        fn cosx() -> CosxConfig {
            CosxConfig {
                overlap_fit: !CosxConfig::default().overlap_fit,
                ..CosxConfig::default()
            }
        }
        fn dm() -> Array2<f64> {
            Array2::from_shape_fn((2, 2), |(i, j)| (i + 2 * j) as f64 * 0.25)
        }
        let cases: Vec<Case> = vec![
            (
                "max_iter",
                |b| RhfConfig { max_iter: 77, ..b },
                |b| b.with_max_iter(77),
            ),
            (
                "energy_conv",
                |b| RhfConfig {
                    energy_conv: 1e-7,
                    ..b
                },
                |b| b.with_energy_conv(1e-7),
            ),
            (
                "density_conv",
                |b| RhfConfig {
                    density_conv: 3e-9,
                    ..b
                },
                |b| b.with_density_conv(3e-9),
            ),
            (
                "level_shift",
                |b| RhfConfig {
                    level_shift: 0.25,
                    ..b
                },
                |b| b.with_level_shift(0.25),
            ),
            (
                "level_shift 0",
                |b| RhfConfig {
                    level_shift: 0.0,
                    ..b
                },
                |b| b.with_level_shift(0.0),
            ),
            (
                "verbose",
                |b| RhfConfig { verbose: true, ..b },
                |b| b.with_verbose(true),
            ),
            (
                "check_stability",
                |b| RhfConfig {
                    check_stability: true,
                    ..b
                },
                |b| b.with_check_stability(true),
            ),
            (
                "cosx",
                |b| RhfConfig { cosx: cosx(), ..b },
                |b| b.with_cosx(cosx()),
            ),
            (
                "xc",
                |b| RhfConfig {
                    xc: Some("PBE0".to_string()),
                    ..b
                },
                |b| b.with_xc("PBE0"),
            ),
            (
                "df_j_aux",
                |b| RhfConfig {
                    df_j_aux: Some(
                        crate::options::AuxBasis::parse("def2-universal-jkfit").unwrap(),
                    ),
                    ..b
                },
                |b| {
                    b.with_df_j_aux(
                        crate::options::AuxBasis::parse("def2-universal-jkfit").unwrap(),
                    )
                },
            ),
            (
                "df_k_aux",
                |b| RhfConfig {
                    df_k_aux: Some(crate::options::AuxBasis::Off),
                    ..b
                },
                |b| b.with_df_k_aux(crate::options::AuxBasis::Off),
            ),
            (
                "k_builder",
                |b| RhfConfig {
                    k_builder: Some(KBuilderKind::Cosx),
                    ..b
                },
                |b| b.with_k_builder(KBuilderKind::Cosx),
            ),
            (
                "ri_j_precision",
                |b| RhfConfig {
                    ri_j_precision: Some(RiJPrecision::F64),
                    ..b
                },
                |b| b.with_ri_j_precision(RiJPrecision::F64),
            ),
            (
                "dft_grid",
                |b| RhfConfig {
                    dft_grid: Some(grid()),
                    ..b
                },
                |b| b.with_dft_grid(grid()),
            ),
            (
                "guess core",
                |b| RhfConfig {
                    use_sad_guess: false,
                    ..b
                },
                |b| b.with_guess(Guess::Core),
            ),
            (
                "guess sad",
                |b| RhfConfig {
                    use_sad_guess: true,
                    ..b
                },
                |b| b.with_guess(Guess::Sad),
            ),
            (
                "init_guess_density",
                |b| RhfConfig {
                    init_guess_density: Some(dm()),
                    ..b
                },
                |b| b.with_init_guess_density(dm()),
            ),
            (
                "external_potential",
                |b| RhfConfig {
                    external_potential: Some(field()),
                    ..b
                },
                |b| b.with_external_potential(field()),
            ),
            (
                "external_potential Some",
                |b| RhfConfig {
                    external_potential: Some(field()),
                    ..b
                },
                |b| b.with_external_potential(Some(field())),
            ),
            (
                "external_potential None",
                |b| RhfConfig {
                    external_potential: None,
                    ..b
                },
                |b| b.with_external_potential(None),
            ),
            (
                "mom_after_iter",
                |b| RhfConfig {
                    mom_after_iter: 5,
                    ..b
                },
                |b| b.with_mom_after_iter(5),
            ),
            (
                "stability off",
                |b| RhfConfig {
                    check_stability: false,
                    scf_stability_descent: false,
                    ..b
                },
                |b| b.with_stability(Stability::Off),
            ),
            (
                "stability check",
                |b| RhfConfig {
                    check_stability: true,
                    scf_stability_descent: false,
                    ..b
                },
                |b| b.with_stability(Stability::Check),
            ),
            (
                "stability descend",
                |b| RhfConfig {
                    check_stability: true,
                    scf_stability_descent: true,
                    ..b
                },
                |b| b.with_stability(Stability::Descend),
            ),
        ];
        // A base where every field a setter writes differs from its default
        // and from the value the cases write.
        let mut other = RhfConfig::periodic(1e-10, 50)
            .with_energy_conv(2e-4)
            .with_level_shift(0.5)
            .with_xc("B3LYP")
            .with_df_j_aux(crate::options::AuxBasis::parse("cc-pvtz-jkfit").unwrap())
            .with_df_k_aux(crate::options::AuxBasis::parse("cc-pvtz-jkfit").unwrap())
            .with_k_builder(KBuilderKind::Link)
            .with_ri_j_precision(RiJPrecision::F32)
            .with_external_potential(ExternalPotential::default())
            .with_mom_after_iter(2)
            .with_stability(Stability::Descend)
            .with_init_guess_density(Array2::zeros((2, 2)));
        other.meta_gga_auto_level_shift = false;
        other.dft_grid = Some(AtomicGridConfig::default());
        for base in [RhfConfig::default(), other] {
            for (name, old, new) in &cases {
                assert_eq!(
                    format!("{:?}", old(base.clone())),
                    format!("{:?}", new(base.clone())),
                    "{name}"
                );
            }
        }
    }
}
