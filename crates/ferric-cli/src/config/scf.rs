//! `[scf]`: convergence, J and K builders, guesses, the COSX grids and the
//! convergence ladder.

use super::environment::ferric_msg;
use super::Config;
use crate::methods;
use crate::methods::GradientReference;
use ferric_scf::scf_jk::defaults::OmittedJk;
use serde::Deserialize;

#[derive(Deserialize, Debug)]
#[serde(deny_unknown_fields)]
pub struct ScfCfg {
    #[serde(default = "default_max_iter")]
    pub max_iter: usize,
    #[serde(default = "default_energy_conv")]
    pub energy_conv: f64,
    /// `[scf] energy_conv` was written in the TOML (set by [`load_config`](super::load_config); false
    /// for a default and for hand-built configs). Gates the noise-floor advisory,
    /// which is about a USER-chosen tolerance.
    #[serde(skip)]
    pub energy_conv_set: bool,
    #[serde(default = "default_density_conv")]
    pub density_conv: f64,
    /// Optional exit test on the largest element of the density change
    /// (ORCA's `TolMaxP`). Unset (the default): the SCF stops on
    /// `density_conv` and `energy_conv` alone, as NWChem and PySCF do. Set it
    /// to `10 × density_conv` for the gate Ferric used before 2026-12-20.
    #[serde(default)]
    pub density_max_conv: Option<f64>,
    #[serde(default = "default_diis_size")]
    pub diis_size: usize,
    /// DIIS family: "pulay" (default), "adiis", or "ediis". ADIIS/EDIIS use an
    /// energy-based extrapolation in the early SCF (switching to Pulay near
    /// convergence) — a convergence aid for hard transition-metal cases.
    pub diis: Option<String>,
    /// Crossover `err_max` below which ADIIS/EDIIS revert to plain Pulay
    /// (ignored for "pulay"). Default 1e-1. If the density stops changing while
    /// the error is still above this level (an energy-DIIS stall), the exit is
    /// refused and the run restarts ONCE on plain Pulay DIIS from a clean
    /// history; a switch at or below the commutator floor (~1e-6) can trigger
    /// that restart on a genuinely converged run, costing a few iterations.
    pub diis_switch_thresh: Option<f64>,
    /// Finite-temperature Fermi-Dirac occupation smearing width σ = k_B·T in
    /// Hartree. Absent/None = integer occupation (default). A convergence aid
    /// for near-degenerate frontier manifolds (metals / TM dimers).
    pub smearing_sigma: Option<f64>,
    /// SCF initial guess: "minao" (default; per-atom blocks, free-atom SCF only
    /// for light main-group atoms), "sad" (an ALIAS of "minao": the free-atom-SCF
    /// SAD guess is not selectable), or "hcore".
    pub guess: Option<String>,
    /// Secondary-basis guess (Q-Chem `BASIS2`): a bundled basis name. The SCF
    /// is converged in it first and projected into the target basis as the
    /// starting point (`ferric_scf::basis2`). Unset = no secondary stage.
    /// With it set, `guess` picks only the secondary SCF's starting point. It
    /// also runs inside the closed-shell DF pre-stage (`df_guess`, on by
    /// default for the post-HF kinds such as rimp2), and re-runs at every
    /// geometry of an optimization or finite-difference Hessian.
    pub guess_basis: Option<String>,
    /// Projection for `guess_basis`: "fock" (default; Q-Chem FOPPROJECTION)
    /// or "overlap" (OVPROJECTION). Setting it without `guess_basis` is an
    /// error.
    pub guess_projection: Option<String>,
    /// Enable the closed-shell second-order (Newton/SOSCF) step in the SCF tail
    /// (sets newton_trigger). Default false.
    #[serde(default)]
    pub soscf: bool,
    /// Opt-in AURORA auxiliary-curvature accelerator (closed-shell RHF only;
    /// default false). Same fixed point as DIIS, measured as a speed-up (fewer
    /// J/K builds), not a convergence rescue.
    #[serde(default)]
    pub aurora: bool,
    /// Opt-in trust-region augmented-Hessian (TRAH) solver, engaged once the
    /// DIIS error drops below this value (RHF and UHF). Absent = off. A
    /// convergence rescue: it wins iterations but costs wall time.
    pub trah_trigger: Option<f64>,
    #[serde(default = "default_integral_thresh")]
    pub integral_thresh: f64,
    /// libint primitive-screening precision for the four-centre integrals:
    /// the SCF J/K, the exact tensor of the correlated methods, gradients,
    /// Hessians and response equations. Omitted = `FERRIC_ERI_PRECISION` if set, else 1e-20 (the
    /// loosest value measured to reach double precision; 1e-14 left up to
    /// 6e-9 Ha in E_J). `0 ≤ p ≤ 1e-8`; 0 disables primitive screening.
    pub eri_precision: Option<f64>,
    /// Where the raw RI-J/K three-index tensor lives: `"auto"` (default),
    /// `"memory"`, `"disk"` or `"direct"`. `auto` keeps it in memory when it
    /// fits `[memory] budget_gb` (packed when only the symmetric half fits),
    /// and otherwise picks disk or recompute from a rate measured on this
    /// machine. `memory` errors when it does not fit; `disk` always spills;
    /// `direct` always recomputes. Omitted: `FERRIC_JK_STORAGE` if set.
    pub jk_storage: Option<String>,
    /// Storage precision of the RI-J three-index tensor: `"f64"` (the
    /// default for every task, functional, size, budget and device) or `"f32"`
    /// (half the memory, f64 accumulation; measured converged-energy shift
    /// +5.4e-6 Ha on danuglipron PBE/def2-SVP). Gradients, optimize, Hessians and
    /// frequencies follow the SCF's value. Ignored without RI-J.
    pub ri_j_precision: Option<String>,
    /// Storage precision of the RI-K (DF-K) V^{-1/2}-dressed three-index
    /// tensor: `"f64"` or `"f32"` (strict). Both store the packed μν
    /// triangle and contract K in f64; `"f64"` gives K bit-for-bit the f64
    /// square tensor of the pre-2026-11-08 default, `"f32"` rounds each stored
    /// element once (a quarter of the square tensor). Omitted = the library
    /// default (`ferric_scf::df_k::RiKPrecision::DEFAULT`). Ignored without
    /// RI-K.
    pub ri_k_precision: Option<String>,
    /// Local RI-K: a tolerance in Hartree, in (0, 1e-2]. Omitted (the
    /// default) leaves the route to `FERRIC_RI_K_LOCAL`, which is off unless
    /// it holds a tolerance. When set, the pair-major RI-K (closed- and
    /// open-shell global hybrids and Hartree-Fock) builds K from the
    /// pivoted Cholesky factor of the density, keeping only nearby factor
    /// elements and orbital columns, under a per-build bound of `tol` on the
    /// change in the exchange energy (`ferric_scf::df_pair::local`). A build
    /// whose bound would exceed `tol` runs the dense K; the molecule's size
    /// plays no part. A range-separated hybrid's two halves share `tol`. No
    /// effect without RI-K.
    pub ri_k_local: Option<f64>,
    /// Nearby auxiliary fits: with `ri_k_local` set, `true` fits each group of
    /// density vectors with the auxiliary functions near it only, at the same
    /// tolerance (`ferric_scf::df_k_nearby`), whatever the molecule's size (it
    /// is slower than the global fit on a compact one). Omitted: `FERRIC_RI_K_LOCAL_AUX`, then off. One
    /// rank, f64, no effect on range-separated hybrids or without RI-K.
    pub ri_k_local_aux: Option<bool>,
    /// Exchange builder: "direct" (default), "link", or "cosx" (seminumerical
    /// COSX exchange). Honoured by RHF, UHF and ROHF. Ignored with a warning
    /// when DF-J/DF-K is active, when the functional uses no exact exchange, or
    /// for a range-separated functional.
    pub k_builder: Option<String>,
    /// Shell-quartet screening bound: `"schwarz"` (default), `"csb"`, or
    /// `"csam"`. Unknown values are a hard error (strict parse, matching every
    /// other string knob in this file — see CLAUDE.md's "config honesty"
    /// section).
    ///
    /// ```text
    ///   "schwarz"  RIGOROUS      Q_µν Q_λσ                                (default)
    ///   "csb"      RIGOROUS      min{ Q_µν Q_λσ, M_µλ M_νσ, M_µσ M_νλ }    Eq. (8)
    ///   "csam"     NON-RIGOROUS  Q_µν Q_λσ · sqrt(max(X_µλ X_νσ, X_µσ X_νλ))
    ///                                                                 Eq. (9)/(11)/(12)
    /// ```
    ///
    /// All three are from Thompson & Ochsenfeld, J. Chem. Phys. 147, 144101
    /// (2017), with `M_µλ = sqrt(|(µµ|λλ)|)` and `X_µλ` the normalised ratio
    /// `max|(µµ|λλ)| / sqrt(|(µµ|µµ)||(λλ|λλ)|)`.
    ///
    /// `"schwarz"` and `"csb"` ARE RIGOROUS UPPER BOUNDS, so choosing between
    /// THEM is NOT an accuracy tradeoff — it is speed-vs-setup-cost. Because
    /// CSB is a `min` that INCLUDES the plain Schwarz product, it can never be
    /// looser than `"schwarz"`, so selecting it cannot discard a quartet that
    /// `"schwarz"` would have kept above threshold. It costs one extra
    /// `nshells²` table (one `(PP|QQ)` quartet per shell pair, geometry-only,
    /// built once per bound construction — NOT per SCF iteration).
    ///
    /// `"csam"` IS NOT A BOUND. The authors explicitly call Eqs. (9)/(11)/(12)
    /// "non-rigorous" in their own voice, and the estimate CAN fall below the
    /// true integral magnitude — so it can discard a quartet carrying real
    /// weight. That makes it an ACCURACY-VS-THRESHOLD TRADEOFF: its error is
    /// controlled by `integral_thresh`, and it grows LINEARLY with system size
    /// at fixed threshold (the paper's Fig. 2). Measured energy errors are
    /// nonetheless small — −0.20 … +1.80 nanohartree at ϑ = 1e-12 (Table V),
    /// 0.05–9.35 µH at ϑ = 1e-10 (Table III) — which is why Psi4 ships CSAM as
    /// its own default (`SCREENING=CSAM`). ferric does NOT: `"schwarz"` remains
    /// the default here, and `"csam"` must be asked for explicitly.
    ///
    /// `"csam"` is refused for SHORT-RANGE (`erfc`) operators with a typed
    /// error naming `"csb"` — the paper's own recommendation for those kernels
    /// (Conclusion, p. 144101-8/9), where the rigorous bound is both available
    /// and excellent. A range-separated functional therefore fails loudly under
    /// `screening = "csam"` rather than silently substituting a different
    /// screen.
    ///
    /// WHERE IT PAYS: the paper states that for the long-range Coulomb
    /// operator "the CSB estimate is no more useful than the QQ estimate for
    /// currently tractable systems" (its Table I reports F_min = 1.000 for CSB
    /// under `1/r12`), and that the win appears for strongly distance-decaying
    /// kernels — `e^(-r12)`, `erfc(ω r12)/r12`. ferric's CLI runs Coulomb, so
    /// expect a small or null win on ordinary HF/hybrid jobs. That is the
    /// literature's own prediction, recorded here before any measurement;
    /// nothing in this feature has been benchmarked.
    ///
    /// SCOPE: this CLI resolves `screening` ONCE and uses the SAME resolved
    /// kind both to build its `SchwarzBounds` (via
    /// `SchwarzBounds::compute_for_screening`, which attaches the CSB `M` or
    /// CSAM `X` table to that value and thereby governs the default
    /// `DirectJ`/`DirectK`/`DirectJK`/`build_jk` path for RHF, UHF and ROHF)
    /// and to populate `RhfConfig::screening` (which governs the LinK path).
    /// `k_builder = "cosx"` consumes no Schwarz table at all, so `screening`
    /// has no effect there — a property of COSX, not a gap in this wiring.
    pub screening: Option<String>,
    /// Long-range (erf) exchange builder of a range-separated functional:
    /// `"fitted"` (default, the erf RI-K fitter), `"cosx"` (COSX on the erf
    /// kernel on the `cosx_grid` grid; `cosx_overlap_fit`, `cosx_backend`,
    /// `cosx_screen_thresh` and `cosx_half_transform` apply; no final-grid
    /// pass) or `"link"` (exact erf LinK every iteration). Closed-shell RKS energies only (`ferric_scf::rsh_lr`).
    pub rsh_lr_exchange: Option<String>,
    /// Anchored exact long-range correction: `"link"` builds the long-range
    /// exchange exactly (erf LinK) at an anchor density and at the converged
    /// density, `rsh_lr_exchange` in between (`ferric_scf::rsh_lr`). Omitted
    /// = off. Closed-shell RKS energies only.
    pub rsh_lr_anchor: Option<String>,
    /// rms ΔD below which the first anchor is set (default 1e-3). Only read
    /// with `rsh_lr_anchor`.
    pub rsh_lr_anchor_threshold: Option<f64>,
    /// Refresh interval `k >= 2` of the adaptively compressed short-range
    /// exchange of a range-separated hybrid: an exact erfc LinK build once
    /// every `k` Fock builds, a frozen low-rank operator in between, and the
    /// converged gate re-checked against an exact Fock matrix
    /// (`ferric_scf::rsh_sr_ace`). Builds the short range exactly (as
    /// `rsh_sr_exchange = "link"` does in Python). Omitted = off. Closed-shell
    /// RKS energies only.
    pub rsh_sr_ace: Option<usize>,
    /// How the exact four-centre route builds J and K: `"auto"` (default:
    /// hold the AO ERIs in memory when they fit a quarter of the memory
    /// budget), `"direct"` (integral-direct every build) or `"incore"` (always
    /// in memory; an error when the store does not fit the budget or the
    /// route is not exact four-centre J and K). RI-J/RI-K, LinK, COSX and
    /// range-separated routes are unaffected. Any other value is an error.
    pub eri: Option<String>,
    /// Internal contraction rotation of generally contracted shells (cc-pVXZ)
    /// in the direct four-centre J/K builder: `"auto"` (both stages),
    /// `"rot1"` (diffuse projection only) or `"off"` (the unrotated builder,
    /// bit for bit). Unset leaves it to `FERRIC_GC_ROTATE`, then `"auto"`.
    /// The exact four-centre builds of the run follow it (the SCF's direct
    /// builders and in-core store, the Newton/stability/response J/K and
    /// the gradient's four-centre derivative integrals on the same
    /// geometry, the KS Z-vector response, `[cas] integrals = "direct"` and
    /// the GW exact exchange); energies move at the screening-noise level.
    /// Any other value, another case included, is an error.
    pub gc_rotation: Option<String>,
    /// How the direct four-centre J/K builds digest each computed quartet
    /// block: `"pair"` (the bra-pair-local digest, the default) or
    /// `"legacy"` (the 8-fold image scatter of earlier releases, bit for
    /// bit). Unset leaves it to `FERRIC_JK_DIGEST`, then `"pair"`. The two
    /// agree to ~1e-14 relative in J and K (~1e-12 Ha in energies). The
    /// direct builds of the run follow it (the SCF's builders, the
    /// Newton/stability/response J/K on the same geometry, the KS Z-vector
    /// response, `[cas] integrals = "direct"` and the GW exact exchange). Any
    /// other value, another case included, is an error.
    pub jk_digest: Option<String>,
    /// Shared-primitive kernel of the contraction-rotated direct J/K walk:
    /// `"auto"` (the `(ss|ss)` and `(ss|sp)` quartets of generally
    /// contracted groups from one pass over their union primitives) or
    /// `"off"` (libint for every quartet, bit for bit). Unset leaves it to
    /// `FERRIC_GC_KERNEL`, then `"auto"`. Effective only where the rotated
    /// walk runs (`gc_rotation` not `"off"`, a generally contracted basis)
    /// with `jk_digest = "pair"`; energies move by about 1e-12 Ha. The
    /// SCF's closed- and open-shell direct builds follow it. Any other value,
    /// another case included, is an error.
    pub gc_kernel: Option<String>,
    /// Relativistic core Hamiltonian: `"x2c1e"` (spin-free X2C-1e, as PySCF
    /// `sfx2c1e()`), or unset for the nonrelativistic one. Energies only
    /// (`task = "energy"`), for the kinds in `X2C_KINDS`; all-electron bases
    /// only (an ECP atom is an error); not with `[cell]`. Same as the Python
    /// `relativistic=` kwarg. Any other value is an error.
    pub relativistic: Option<String>,
    /// COSX exchange grid (the SCF grid),
    /// `cosx_grid = { radial = 35, angular = 194, prune = "sgx" }`. Omitted =
    /// `ferric_scf::cosx_k::CosxConfig::default()` (see `site/src/reference/scf-options.md`,
    /// "Choosing how exchange is built"). `angular` is a tabulated Lebedev order
    /// (6/14/26/50/110/194/302/434/590), and with `prune = "sgx"` the PEAK of an
    /// ORCA-GridX-like row (50/110/194/302/434/590). A table WITHOUT `prune` is
    /// a FLAT grid. Unknown prune spellings and setting this with any
    /// `k_builder` other than "cosx" are hard errors.
    pub cosx_grid: Option<CosxGridCfg>,
    /// COSX final-grid pass on/off: after convergence, exchange is evaluated
    /// once more on a larger grid at the converged density (Psi4/ORCA style,
    /// non-self-consistent) and the run reports that energy. Omitted = on (the
    /// library default; ROHF/ROKS, which has no final pass, skips it with a
    /// note). `true` without `cosx_final_grid` uses
    /// `ferric_scf::cosx_k::COSX_DEFAULT_FINAL_GRID`; `false` with an explicit
    /// `cosx_final_grid` is a hard error. Gradients and
    /// frequencies run without it; an optimization runs it once, at the
    /// geometry it ends on.
    pub cosx_final_pass: Option<bool>,
    /// The COSX final grid, same table as `cosx_grid`. Setting it turns the
    /// final pass on.
    pub cosx_final_grid: Option<CosxGridCfg>,
    /// COSX SCF grid schedule (ORCA style). `true` runs the early iterations
    /// on the coarse pruned sgx (25,110) grid
    /// (`ferric_scf::cosx_schedule::COSX_DEFAULT_COARSE_GRID`), switches to
    /// `cosx_grid` once the incoming max|ΔD| < 1e-3
    /// (`COSX_DEFAULT_SWITCH_DP_MAX`), and accepts convergence only on the
    /// `cosx_grid`; the final pass is unchanged. Omitted / `false` = every
    /// iteration on `cosx_grid`. RHF/RKS and UHF/UKS only (ROHF/ROKS refuse
    /// it). Setting it with `k_builder != "cosx"` is a hard error.
    pub cosx_grid_schedule: Option<bool>,
    /// COSX overlap fit (Izsák–Neese). Omitted = `true`. At (50,110) the fit
    /// took the isodesmic reaction-energy error 0.2068 -> 0.0190 kcal/mol
    /// (water-favourable set); it is net-NEGATIVE on grids coarser than
    /// (50,110). Setting this with `k_builder != "cosx"` is a hard error.
    pub cosx_overlap_fit: Option<bool>,
    /// COSX 3c1e kernel: `"md3c1e"` (default; batched McMurchie–Davidson) or
    /// `"cosx-a"` (per-point libint2, 3.2–3.5x slower; the cross-check backend,
    /// exact vs md3c1e to ~1e-15). Unknown values and setting this with
    /// `k_builder != "cosx"` are hard errors.
    pub cosx_backend: Option<String>,
    /// COSX density-driven shell-pair screen threshold (md3c1e backend): a
    /// shell pair is evaluated for a grid sub-batch iff
    /// `bound(A^g) * max|F| >= cosx_screen_thresh`. Omitted =
    /// `ferric_scf::cosx_k::COSX_DEFAULT_SCREEN_THRESH` (1e-7: the loosest
    /// value whose K error stays < 1e-6 on water/cc-pVDZ and butane/def2-SVP,
    /// i.e. >= 100x below the (50,110) grid error). `0.0` disables the screen
    /// (bit-identical to unscreened). Negative values, and setting this with
    /// `k_builder != "cosx"` or `cosx_backend = "cosx-a"`, are hard errors.
    pub cosx_screen_thresh: Option<f64>,
    /// COSX block half transforms: `"sparse"` (default; per block only the
    /// active AOs `A`, the D-significant rows `Λ` and the kernel-touched
    /// shells `B` enter `F = D X` / `Ktilde += X G^T` / `S_num = X X^T`) or
    /// `"dense"` (the full `nbf` GEMMs — the byte-identical cross-check path).
    /// Unknown values and setting this with `k_builder != "cosx"` are hard
    /// errors.
    pub cosx_half_transform: Option<String>,
    /// COSX precision-router threshold multiplier `m` (`tau = m *
    /// cosx_screen_thresh`; Laqua/Kussmann/Ochsenfeld JCP 154, 214116 (2021)
    /// seed `1e5`). Float >= 0. Read only with `k_builder = "cosx"`,
    /// `[gpu] precision = "mixed"` and `cosx-kern` in `mixed_kernels`;
    /// set in any other configuration it is a hard error. Omitted = `1e5`
    /// when those conditions hold (and the md3c1e backend with a positive
    /// screen is in use), else `0` (router off). It only classifies and
    /// counts: K is unchanged.
    pub cosx_fp64_multiplier: Option<f64>,
    /// Aux basis for density-fitted Coulomb (RI-J), or `""` / `"exact"` /
    /// `"none"` / `"off"` / `"conventional"` for conventional four-centre J
    /// (see [`ScfCfg::df_j_aux_resolved`]). Omitted = [`Config::omitted_scf_jk`]:
    /// four-centre for an energy.
    pub df_j_aux: Option<String>,
    /// As `df_j_aux`, for exchange (RI-K).
    pub df_k_aux: Option<String>,
    /// MP2-family kinds (`scf_jk` in `crate::methods`) with task = "energy", and
    /// rimp2 / oo-rimp2 with task = "optimize": how the reference SCF builds
    /// J/K, `"exact"`, `"rijk"` (RI-J + RI-K) or
    /// `"rijcosx"` (RI-J + COSX K). The same rule as the Python `scf_jk`
    /// kwarg (`ferric_scf::scf_jk`). Omitted = [`Config::omitted_scf_jk`]:
    /// exact for an energy; for an optimization or frequencies, RI-JK on the
    /// JK-fit set matched to the orbital basis, or exact when a key only the
    /// four-centre route reads is set. Python resolves an omitted `scf_jk`
    /// with the same function.
    /// Exclusive with `df_j_aux` / `df_k_aux`; see [`ScfCfg::scf_jk_choice`].
    pub jk: Option<String>,
    /// JK-fitting basis for `jk = "rijk" | "rijcosx"` (bundled name; default
    /// the one matched to the orbital basis,
    /// `ferric_scf::scf_jk::matched_jk_aux`). Never the correlation method's RI aux.
    pub jk_aux: Option<String>,
    /// Optional virtual-virtual block level shift (Ha). The shift is ramped
    /// by the DIIS error (`ferric_scf::closed_shell_level_shift_ramp` /
    /// `open_shell_level_shift_ramp`) so the converged
    /// Fock is the unshifted stationary point. A
    /// value of 0.2 is a useful default for OH-like doublets at LDA/PBE
    /// where DIIS otherwise plateaus.
    pub level_shift: Option<f64>,
    /// Maximum-Overlap Method: pin the occupied set by AO-overlap with the
    /// previous iteration's occupation after this many DIIS iterations
    /// (0 = aufbau throughout). Fixes occupied-set flip-flop non-convergence.
    #[serde(default)]
    pub mom_after_iter: usize,
    /// Which occupied set MOM compares against: `"previous"` (default; the
    /// set accepted at the previous iteration, from iteration
    /// `mom_after_iter + 1`) or `"initial"` (the starting occupied block,
    /// held from the first iteration; UHF/UKS only, requires
    /// `mom_after_iter = 0` and no `stability_descent`). Same as the Python
    /// `run_uhf(mom_reference=)`. The library refuses the unsupported
    /// combinations when the SCF starts.
    #[serde(default)]
    pub mom_reference: Option<String>,
    /// SCF convergence ladder: a sequence of `[[scf.ladder]]` rungs walked in
    /// order (density carried forward unless a rung sets `restart = true`),
    /// stopping at the first converged rung. Empty (default, no `[[scf.ladder]]`
    /// tables in the TOML) falls back to `ferric_scf::ladder::default_ladder()`
    /// at `build_ladder` time.
    #[serde(default)]
    pub ladder: Vec<LadderRungCfg>,
    /// Print one line per SCF iteration to stdout while the job runs (energy,
    /// ΔE, density/DIIS error) — live progress for a long-running job. Default
    /// `false` (unchanged, silent-until-done output). The CLI's `--verbose`/
    /// `-v` flag ORs into this, so either the TOML key or the flag turns it on;
    /// this key lets a queued/batch job opt in without changing the invocation
    /// command. See `ferric_scf::rhf::RhfConfig::verbose`.
    #[serde(default)]
    pub verbose: bool,
    /// Two-stage "DF guess" SCF (Psi4's "Andy trick 2.0"): converge a
    /// density-fitted J/K SCF first, then hand its density to a fresh
    /// exact-4-index-integral SCF. See
    /// `ferric_scf::ladder::solve_rhf_with_df_guess`.
    ///
    /// **Default `true`** (matching Psi4, whose `DF_SCF_GUESS` also defaults
    /// on). Mathematically innocuous: the DF stage only produces a starting
    /// DENSITY; the exact stage still determines the reported energy and
    /// orbitals, so the converged answer is unchanged (measured: benzene/aTZ
    /// -230.7808857506 either way, 1e-10 agreement) — only the iteration count
    /// changes. Measured 1.93x at benzene/aug-cc-pVTZ (759.69 -> 393.85 s),
    /// cutting 12 exact iterations to 7 DF + 6 exact.
    ///
    /// Set `false` to restore the pre-feature path, which is byte-identical to
    /// before this existed (no DF pre-stage is constructed at all).
    ///
    /// SCOPE: closed shell only (`mol.multiplicity == 1`; open-shell falls
    /// through untouched). The correlated kinds (`rimp2` and friends) run it
    /// before their reference SCF. `rhf`/`ksdft` run it once before the
    /// convergence ladder (`ferric_scf::ladder::solve_rhf_ladder_with_df_guess`),
    /// decided by `ferric_scf::ladder::DfGuessPlan::decide`: unset runs it
    /// only where the SCF has a four-centre build to save and no starting
    /// point of its own; an explicit `true` that cannot apply is an error.
    /// `None` = not set by the user (defaults ON — see `df_guess_enabled`).
    ///
    /// Deliberately `Option<bool>` rather than `bool`: once `df_guess` defaults
    /// to TRUE, a plain `bool` cannot distinguish "the user asked for it" from
    /// "it defaulted on", and the `df_guess`/`df_increments` mutual-exclusion
    /// check then fires for anyone who sets only `df_increments = true` —
    /// making that feature unusable without also writing `df_guess = false`.
    /// CI caught exactly that (`scf_df_increments_key_parses_and_defaults_off`
    /// panicked in `df_increments_aux_resolved`). Keeping the user's intent
    /// distinguishable lets `df_increments` win over a DEFAULTED `df_guess`
    /// while still rejecting an EXPLICIT request for both.
    #[serde(default)]
    pub df_guess: Option<bool>,
    /// Auxiliary (JK-fit) basis for the `df_guess` pre-stage only. Omitted =
    /// `ferric_scf::ladder::DF_GUESS_DEFAULT_AUX` ("def2-universal-jkfit").
    /// Ignored (with a hard error) when `df_guess = false`, matching the
    /// project's cosx_*-style config-honesty convention: a knob that would
    /// silently do nothing is refused rather than accepted.
    pub df_guess_aux: Option<String>,
    /// Opt-in DF-corrected incremental Fock SCF: after a DF-guess pre-stage
    /// builds a density D0, do ONE exact 4-index Fock build F_ex(D0), then run
    /// a cheap DF-corrected inner loop on F(D) = F_ex(D0) + F_DF(D - D0)
    /// before a mandatory final exact build (+ exact cleanup iterations if
    /// needed) produces the reported answer. Default `false` — with this off,
    /// this mechanism is not constructed at all and the SCF path is
    /// byte-identical to before this feature existed. Mutually exclusive with
    /// `df_guess` (this subsumes it — the DF-guess pre-stage is always run as
    /// part of this mechanism); setting both is a hard error. See
    /// `ferric_scf::df_increments::solve_rhf_with_df_increments`.
    #[serde(default)]
    pub df_increments: bool,
    /// Auxiliary (JK-fit) basis for BOTH the `df_increments` pre-stage AND its
    /// DF-corrected inner-loop builders. Omitted =
    /// `ferric_scf::ladder::DF_GUESS_DEFAULT_AUX` ("def2-universal-jkfit").
    /// Ignored (with a hard error) when `df_increments = false`.
    pub df_increments_aux: Option<String>,
    /// Run a stability analysis after the SCF converges, and report whether
    /// the converged solution is a minimum or a SADDLE POINT. Default `false`
    /// — the check costs a Davidson eigensolve whose every matvec is a J/K
    /// build, and with it off the SCF path is bit-identical to a build with no
    /// stability support at all.
    ///
    /// DIAGNOSTIC ONLY: an instability prints a warning naming λ_min and the
    /// remedy, and never makes the run fail — a deliberately-unstable state (a
    /// cDFT diabat, a MOM excited state) is a legitimate thing to compute.
    ///
    /// SCOPE: on an RHF/HF run BOTH checks run and both verdicts are printed —
    /// INTERNAL (the singlet channel: is this RHF solution an RHF minimum?)
    /// and EXTERNAL RHF→UHF (the triplet channel: does breaking spin symmetry
    /// lower the energy?). They routinely disagree, and that disagreement is
    /// the point: water / 6-31G at r(OH) = 2.0 Å is internally stable
    /// (+1.97e-2) and externally a saddle (−3.07e-1), with a broken-symmetry
    /// UHF state 0.22 Ha lower. RKS runs get the internal verdict only (the
    /// triplet XC kernel f_αα − f_αβ does not exist in this workspace, printed
    /// as a skip). UHF/UKS get the internal verdict, which already spans the
    /// independent α/β rotations. ROHF/ROKS, range-separated functionals and
    /// meta-GGAs are SKIPPED entirely with a printed reason rather than
    /// analysed with the wrong operator. See `ferric_scf::stability`.
    #[serde(default)]
    pub check_stability: bool,
    /// State selection: after convergence, check internal stability and, if
    /// the solution is a SADDLE of the orbital Hessian (UHF, or the RHF
    /// singlet channel), follow the downhill eigenvector and re-converge,
    /// keeping the lowest state (`RhfConfig::scf_stability_descent`). Default
    /// `false`.
    ///
    /// Same semantics as the Python `run_uhf(stability_descent=True)`: it
    /// turns on `check_stability` as well, because the descent acts on that
    /// verdict. Costs one Davidson per converged solve plus one SCF per
    /// descent taken. Needed where the default guess lands on a saddle (O2
    /// triplet/STO-3G and N2+/6-31G with UHF; N2 at 1.6 Å/def2-SVP with RHF).
    ///
    /// SCOPE: `task = "energy"` with `kind = "rhf"`, `"uhf"` or `"ksdft"`.
    /// A KS functional with no stability verdict (range-separated, meta-GGA)
    /// skips the descent with a printed reason. ROHF has no implemented
    /// orbital Hessian, so `rohf` and every other kind refuse the key (see
    /// [`Config::validate_cli_wired_keys`]).
    #[serde(default)]
    pub stability_descent: bool,
    /// Iterations of the stability eigensolve (`check_stability`,
    /// `stability_descent`, `[cdft] stability_descent`). Default `100`. A
    /// solve that reaches them without confirming its lowest eigenvalue goes
    /// on once with twice the iterations and, if the memory budget holds it,
    /// twice the subspace; only then is the verdict INDETERMINATE. An error
    /// when no stability check runs. (`max_iter` is the SCF's own cap.)
    pub stability_max_iter: Option<usize>,
    /// Vectors that eigensolve holds before it restarts, at least 4. Default
    /// `40`. Same scope as `stability_max_iter`.
    pub stability_max_subspace: Option<usize>,
    /// Point-group-blocked closed-shell RHF (issue #294): detect the Abelian
    /// subgroup, symmetrize and reorient the geometry, and block the Fock
    /// diagonalization by irrep. Default `false` (byte-identical to today).
    ///
    /// SCOPE: `kind = "rhf"` (Hartree-Fock, or RKS with `[dft] functional`) or
    /// `kind = "ksdft"`, `task = "energy"`, singlet, no `[dft] dispersion`, no
    /// `[cell]`/`[qmmm]`. Under RKS the KS grid is built in the symmetry frame,
    /// where it is exactly symmetric; a partially filled degenerate shell
    /// needs `irrep_nelec`. The reported energy is that of the SYMMETRIZED
    /// geometry; the printout states the symmetrization shift. Vector outputs
    /// are not produced in this mode.
    #[serde(default)]
    pub symmetry: bool,
    /// Per-irrep electron counts, `{ A1 = 4, B2 = 2, ... }` (requires
    /// `symmetry = true`): pins the occupation instead of aufbau across
    /// irreps. Listed counts must be even; unlisted irreps follow aufbau.
    pub irrep_nelec: Option<std::collections::BTreeMap<String, usize>>,
    /// Write the converged reference SCF of a correlated kind to this path
    /// (`ferric_scf::checkpoint` NPZ), before the correlated stage runs, so
    /// a later run can read it with `read_reference`. Scope and refusals:
    /// [`Config::validate_reference_io`].
    pub save_reference: Option<String>,
    /// Read the reference SCF from a `save_reference` file instead of
    /// solving it: no SCF iteration runs. The file must be the calculation
    /// this run would solve (molecule, basis, spin, every setting that moves
    /// the SCF's numbers, the route that converges it, this build); anything
    /// else is an error, never a fallback to a fresh SCF.
    pub read_reference: Option<String>,
    /// Accept a `read_reference` file written by another build, or by a
    /// build not provably the same (dirty tree, unknown commit). Default
    /// `false`; the run prints and logs that the override was used.
    #[serde(default)]
    pub read_reference_other_build: bool,
    /// Save AND reuse the reference SCF through one file: when the file
    /// exists it is read exactly as `read_reference` reads it (a file for
    /// another calculation is an error; it is never overwritten and the SCF
    /// is never re-solved in its place); when it does not, the SCF is solved
    /// and saved there, as `save_reference` does. A job killed in its
    /// correlated stage then restarts without re-solving the SCF. Mutually
    /// exclusive with `save_reference` and `read_reference`.
    pub reference_file: Option<String>,
}

impl Default for ScfCfg {
    fn default() -> Self {
        ScfCfg {
            max_iter: default_max_iter(),
            // Match the library convergence gate (rhf::scf_converged): density_conv
            // is the tight (reachable) ΔP signal, energy_conv a loose
            // "not-descending" bound. A tight energy_conv is met only by chance once
            // dE reaches its noise floor (measured: ~1e-9 Ha at 240 functions for
            // exact J/K, ~1e-12 Ha with RI-JK at 264 functions), so it costs iterations.
            energy_conv: 1e-3,
            energy_conv_set: false,
            density_conv: 1e-6,
            density_max_conv: None,
            diis_size: 8,
            diis: None,
            diis_switch_thresh: None,
            smearing_sigma: None,
            guess: None,
            guess_basis: None,
            guess_projection: None,
            soscf: false,
            aurora: false,
            trah_trigger: None,
            integral_thresh: 1e-12,
            eri_precision: None,
            jk_storage: None,
            ri_j_precision: None,
            ri_k_precision: None,
            ri_k_local: None,
            ri_k_local_aux: None,
            k_builder: None,
            screening: None,
            rsh_lr_exchange: None,
            rsh_lr_anchor: None,
            rsh_lr_anchor_threshold: None,
            rsh_sr_ace: None,
            eri: None,
            gc_rotation: None,
            jk_digest: None,
            gc_kernel: None,
            relativistic: None,
            cosx_grid: None,
            cosx_final_pass: None,
            cosx_final_grid: None,
            cosx_grid_schedule: None,
            cosx_overlap_fit: None,
            cosx_backend: None,
            cosx_screen_thresh: None,
            cosx_half_transform: None,
            cosx_fp64_multiplier: None,
            df_j_aux: None,
            df_k_aux: None,
            jk: None,
            jk_aux: None,
            level_shift: None,
            mom_after_iter: 0,
            mom_reference: None,
            ladder: Vec::new(),
            verbose: false,
            df_guess: None,
            df_guess_aux: None,
            df_increments: false,
            df_increments_aux: None,
            check_stability: false,
            stability_descent: false,
            stability_max_iter: None,
            stability_max_subspace: None,
            symmetry: false,
            irrep_nelec: None,
            save_reference: None,
            read_reference: None,
            read_reference_other_build: false,
            reference_file: None,
        }
    }
}

/// `[scf] cosx_grid = { radial = .., angular = .., prune = .. }` — a COSX
/// exchange grid (also the shape of `cosx_final_grid`). `prune` omitted =
/// flat; `"sgx"` = the pruned COSX scheme; `"none"` = flat.
#[derive(Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct CosxGridCfg {
    pub radial: usize,
    pub angular: usize,
    pub prune: Option<String>,
}

impl CosxGridCfg {
    fn to_grid(&self, key: &str) -> Result<ferric_dft::grid::AtomicGridConfig, String> {
        ferric_scf::cosx_k::grid_from_parts(self.radial, self.angular, self.prune.as_deref())
            .map_err(|e| format!("[scf] {key}: {e}"))
    }
}

impl Config {
    /// `[scf] symmetry` / `irrep_nelec` scoping: only the closed-shell RHF and
    /// RKS energy runs are wired. Everything else is refused by name, because the
    /// blocked solver works in a rotated frame and a consumer assuming the
    /// input frame (gradient, optimizer, post-HF, properties) would be wrong.
    pub fn validate_symmetry_keys(&self) -> Result<(), String> {
        let s = &self.scf;
        if !s.symmetry && s.irrep_nelec.is_none() {
            return Ok(());
        }
        if !s.symmetry {
            return Err("[scf] irrep_nelec requires [scf] symmetry = true".to_string());
        }
        let kind = self.method.kind.as_str();
        let task = self.method.task.as_str();
        let refuse = |why: String| Err(format!("[scf] symmetry = true: {why}"));
        if !methods::entry(kind).is_laddered() {
            return refuse(format!(
                "wired for method.kind = \"rhf\" (Hartree-Fock, or RKS with [dft] functional) and \
                 \"ksdft\" only; got kind = \"{kind}\". Post-HF, double-hybrid and open-shell \
                 drivers are not blocked. Remove the key."
            ));
        }
        if self.dft.dispersion.is_some() {
            return refuse(
                "[dft] dispersion is not supported: the blocked solve reports the SCF energy \
                 only. Remove the key (or symmetry = true)."
                    .to_string(),
            );
        }
        if task != "energy" {
            return refuse(format!(
                "task = \"energy\" only (got \"{task}\"): the blocked SCF runs in a rotated, \
                 symmetrized frame, so gradients, optimizers and frequencies would be \
                 expressed in the wrong frame. Remove the key."
            ));
        }
        if self.molecule.multiplicity != 1 {
            return refuse(format!(
                "closed-shell singlets only (multiplicity = {}); UHF/ROHF blocking is not implemented",
                self.molecule.multiplicity
            ));
        }
        if self.cell.is_some() || self.qmmm.is_some() {
            return refuse("not available with [cell] or [qmmm]".to_string());
        }
        // The blocked solve is a single plain SCF: no convergence ladder, no
        // DF pre-stages, no second-order/orbital-Hessian steps, no COSX.
        let unsupported = [
            (!s.ladder.is_empty(), "[[scf.ladder]]"),
            (s.df_guess == Some(true), "[scf] df_guess"),
            (s.df_increments, "[scf] df_increments"),
            (s.soscf, "[scf] soscf"),
            (s.aurora, "[scf] aurora"),
            (s.trah_trigger.is_some(), "[scf] trah_trigger"),
            (
                s.runs_stability_check(),
                "[scf] check_stability / stability_descent",
            ),
            (s.smearing_sigma.is_some(), "[scf] smearing_sigma"),
            (s.mom_after_iter > 0, "[scf] mom_after_iter"),
            (s.mom_reference.is_some(), "[scf] mom_reference"),
            (s.k_builder_is_cosx(), "[scf] k_builder = \"cosx\""),
        ];
        if let Some((_, key)) = unsupported.iter().find(|(set, _)| *set) {
            return refuse(format!(
                "{key} is not supported: the blocked SCF is one plain solve with no \
                 convergence-ladder escalation, DF pre-stage, second-order step or COSX. \
                 Remove the key (or symmetry = true)."
            ));
        }
        Ok(())
    }
}

/// The tasks that differentiate the analytic correlated gradient: the
/// optimizer follows it, a frequency run central-differences it.
pub(crate) fn is_gradient_task(task: &str) -> bool {
    matches!(task, "optimize" | "frequencies")
}

/// Whether `kind` / `task` differentiates the RI-MP2-family gradient on an
/// exact or an RI-JK reference that it solves at each geometry.
fn is_mp2_gradient(kind: &str, task: &str) -> bool {
    methods::entry(kind).gradient_reference == GradientReference::ExactOrRiJk
        && is_gradient_task(task)
}

/// Whether `[scf] jk` governs the reference SCF of `kind` / `task`: the
/// energies of the kinds that read it, and the MP2 and OO-RI-MP2 gradients,
/// which differentiate an exact or an RI-JK reference
/// (`ferric_mp2::oo_rimp2_gradient::oo_ri_mp2_gradient` for OO-RI-MP2).
pub(crate) fn scf_jk_governs(kind: &str, task: &str) -> bool {
    let m = methods::entry(kind);
    let gradient = m.gradient_takes_scf_jk() && is_gradient_task(task);
    m.scf_jk && (task == "energy" || gradient)
}

/// The resolved `jk` routes a method refuses: OO-RI-MP2 has no COSX route
/// (it rebuilds J/K on the reference's four-centre or RI-JK route), and the
/// RI-MP2 gradient has no COSX exchange response.
fn refuse_scf_jk_for_kind(
    kind: &str,
    task: &str,
    jk: &ferric_scf::scf_jk::ScfJk,
) -> Result<(), String> {
    use ferric_scf::scf_jk::{ScfJkKeys, ScfJkMode, OO_BUILDS_EXACT_OR_RIJK};
    if methods::entry(kind).gradient_reference == GradientReference::Optimized {
        jk.require_exact_or_rijk(ScfJkKeys::CLI, OO_BUILDS_EXACT_OR_RIJK)?;
    }
    if is_mp2_gradient(kind, task) && jk.mode == ScfJkMode::RiJCosx {
        return Err(format!(
            "[scf] jk = \"rijcosx\" is refused for method.kind = \"{kind}\", task = \
             \"{task}\": the RI-MP2 gradient has no COSX exchange response. Use [scf] \
             jk = \"exact\" or \"rijk\""
        ));
    }
    Ok(())
}

/// Whether the gradient of `kind` / `task` solves its own reference SCF at
/// each geometry, on the run's `[scf]` settings
/// (`ferric_scf::scf_jk::ReferenceScf`, carried by `ScfJk` and
/// `ferric_rpa::gradient::RpaGradientRoute`).
pub(crate) fn re_solves_reference(kind: &str, task: &str) -> bool {
    methods::entry(kind).gradient_solves_reference() && is_gradient_task(task)
}

impl Config {
    /// `[scf] density_conv` when the input sets it, `None` when it is left to
    /// the run's default. A config with no raw text (not from
    /// [`load_config`](super::load_config)) counts any value but the default as set.
    pub(crate) fn written_density_conv(&self) -> Option<f64> {
        self.written_scf(
            "density_conv",
            self.scf.density_conv,
            default_density_conv(),
        )
    }

    /// `[scf] integral_thresh` under the same rule. A written value holds for
    /// every build; an omitted one tightens the build the SCF converges on.
    pub(crate) fn written_integral_thresh(&self) -> Option<f64> {
        self.written_scf(
            "integral_thresh",
            self.scf.integral_thresh,
            default_integral_thresh(),
        )
    }

    fn written_scf(&self, key: &str, value: f64, default: f64) -> Option<f64> {
        let written = self
            .written_keys
            .get("scf")
            .is_some_and(|keys| keys.contains_key(key));
        (written || value != default).then_some(value)
    }

    /// The warning for an explicit `[scf] density_conv` looser than the
    /// reference SCF of an analytic correlated gradient takes by default.
    pub(crate) fn loose_gradient_density_conv_warning(&self) -> Option<String> {
        if !re_solves_reference(&self.method.kind, &self.method.task) {
            return None;
        }
        ferric_scf::scf_jk::ReferenceScf::loose_density_conv_warning(
            "[scf] density_conv",
            self.written_density_conv()?,
        )
    }
}

impl ScfCfg {
    /// The reference-file keys (`save_reference`, `read_reference`,
    /// `reference_file`, `read_reference_other_build`) as the shared resolver
    /// the Python drivers use too.
    pub fn reference_keys(&self) -> crate::reference_io::ReferenceKeys {
        crate::reference_io::ReferenceKeys {
            save: self.save_reference.clone(),
            read: self.read_reference.clone(),
            reuse: self.reference_file.clone(),
            other_build: self.read_reference_other_build,
        }
    }

    /// The first `[scf]` key set that only the four-centre route reads
    /// (`k_builder`, `eri`, `screening`, `df_increments`, `df_guess = true`,
    /// `df_guess_aux`): with one of them an omitted `jk` stays exact, so an
    /// input that worked on the four-centre default keeps working unchanged.
    /// Not `jk_digest`, `gc_rotation` or `gc_kernel`: they change only the
    /// last bits of whatever four-centre builds the route runs (and are inert
    /// on a fitted one), so they must not move an omitted `jk` off the RI-JK
    /// default (a `gc_rotation` or `gc_kernel` with no four-centre build to
    /// act on warns, `gc_rotation_route_warning`).
    pub(super) fn exact_route_key(&self) -> Option<&'static str> {
        [
            ("k_builder", self.k_builder.is_some()),
            ("eri", self.eri.is_some()),
            ("screening", self.screening.is_some()),
            ("df_increments", self.df_increments),
            ("df_guess", self.df_guess == Some(true)),
            ("df_guess_aux", self.df_guess_aux.is_some()),
        ]
        .into_iter()
        .find_map(|(key, set)| set.then_some(key))
    }
}

impl ScfCfg {
    /// `[scf] k_builder` parsed (`KBuilderKind::parse`), by
    /// `try_scf_config` as its last fallible step: after loading and the
    /// run's other checks, close to where the solver refused an unknown
    /// spelling.
    pub fn k_builder_kind(&self) -> Result<Option<ferric_scf::options::KBuilderKind>, String> {
        ferric_scf::options::KBuilderKind::parse_opt(self.k_builder.as_deref())
            .map_err(|e| format!("[scf] k_builder: {e}"))
    }

    /// Whether `k_builder` spells COSX, for the load-time checks that read
    /// it as written (to quote it) before `k_builder_kind` refuses an
    /// unknown spelling, which is not COSX here.
    pub fn k_builder_is_cosx(&self) -> bool {
        self.k_builder
            .as_deref()
            .is_some_and(ferric_scf::options::KBuilderKind::spells_cosx)
    }

    /// `aurora` / `trah_trigger` scoping: AURORA is closed-shell RHF only, TRAH
    /// is wired for RHF and UHF; anything else would silently ignore the key.
    pub fn validate_accelerators(&self, kind: &str, mult: usize) -> Result<(), String> {
        if self.aurora && !(kind == "rhf" && mult == 1) {
            return Err(format!(
                "[scf] aurora = true is closed-shell RHF only (method.kind = \"rhf\", \
                 multiplicity 1); got kind = \"{kind}\", multiplicity {mult}. Remove it."
            ));
        }
        if let Some(t) = self.trah_trigger {
            // The rule (and its message) lives in `TrahTrigger::new`.
            ferric_scf::options::TrahTrigger::new(t).map_err(|e| format!("[scf] {e}"))?;
            if kind != "rhf" && kind != "uhf" {
                return Err(format!(
                    "[scf] trah_trigger is wired for method.kind = \"rhf\" and \"uhf\" only; \
                     got \"{kind}\". Remove it."
                ));
            }
        }
        Ok(())
    }

    /// `[scf] df_j_aux` through the shared spelling parser
    /// (`ferric_scf::rhf::normalize_df_aux`): the opt-out spellings become
    /// the `""` "do not density-fit" sentinel, anything else a trimmed basis
    /// name. `None` stays `None` so the method's default still applies.
    ///
    /// Before this, `""` worked but `"exact"`/`"none"`/`"off"` -- which the
    /// Python `run_dft` accepts -- reached `basis::bundled` as basis names and
    /// failed with "unknown bundled basis: exact".
    pub fn df_j_aux_resolved(&self) -> Result<Option<ferric_scf::options::AuxBasis>, String> {
        parse_aux_key("df_j_aux", self.df_j_aux.as_deref())
    }

    /// Both keys, [`ScfCfg::df_j_aux_resolved`] then
    /// [`ScfCfg::df_k_aux_resolved`].
    #[allow(clippy::type_complexity)]
    pub fn df_aux_resolved(
        &self,
    ) -> Result<
        (
            Option<ferric_scf::options::AuxBasis>,
            Option<ferric_scf::options::AuxBasis>,
        ),
        String,
    > {
        Ok((self.df_j_aux_resolved()?, self.df_k_aux_resolved()?))
    }

    /// As [`ScfCfg::df_j_aux_resolved`], for `[scf] df_k_aux`.
    pub fn df_k_aux_resolved(&self) -> Result<Option<ferric_scf::options::AuxBasis>, String> {
        parse_aux_key("df_k_aux", self.df_k_aux.as_deref())
    }

    /// `[scf] jk` / `jk_aux` resolved by the shared `ferric_scf::scf_jk`
    /// rule, with `omitted` ([`Config::omitted_scf_jk`]) standing in for an
    /// omitted `jk`, or `None` when the rule does not govern this run
    /// ([`scf_jk_governs`]): a kind that does not read it, a task other than "energy" (or the MP2
    /// optimizations), or the explicit `df_j_aux` / `df_k_aux` spelling (the
    /// run is then unchanged).
    ///
    /// Hard errors: `jk_aux` without `jk`; `jk` on a kind that does
    /// not read it or a task other than "energy"; `jk` together with
    /// `df_j_aux` / `df_k_aux` (two spellings of the same fields); every
    /// conflict the shared rule refuses (unknown value, `jk_aux` with
    /// "exact", a `k_builder` the mode would override); and the
    /// paths that would quietly NOT run the fitted reference:
    /// * oo-rimp2 with `jk = "rijcosx"` (it rebuilds J/K at every orbital
    ///   step on a four-centre or RI-JK route only,
    ///   [`ferric_scf::scf_jk::OO_BUILDS_EXACT_OR_RIJK`]) or with a fitted
    ///   `df_j_aux` / `df_k_aux` (spell the fit `jk = "rijk"`);
    /// * a fitted mode with `df_increments` (that SCF uses exact J/K and
    ///   its own aux) or an explicit `df_guess = true` (a DF pre-stage in
    ///   front of a DF SCF only repeats it; a fitted reference skips it).
    pub fn scf_jk_choice(
        &self,
        kind: &str,
        task: &str,
        omitted: &OmittedJk,
    ) -> Result<Option<ferric_scf::scf_jk::ScfJk>, String> {
        use ferric_scf::scf_jk::{ScfJk, ScfJkKeys};
        if !scf_jk_governs(kind, task) {
            if self.jk.is_some() || self.jk_aux.is_some() {
                return Err(format!(
                    "[scf] jk / jk_aux are wired for task = \"energy\" with method.kind = {} \
                     and for method.kind = \"rimp2\" / \"scs-mp2\" / \"att-rimp2\" / \
                     \"scs-mp2-2terfc\" / \"oo-rimp2\" with task = \"optimize\" or \
                     \"frequencies\" only; got \
                     kind = \"{kind}\", task = \"{task}\". Use [scf] df_j_aux / df_k_aux / \
                     k_builder there",
                    methods::kinds(|m| m.scf_jk).join(", ")
                ));
            }
            return Ok(None);
        }
        let explicit_fits = self.df_j_aux.is_some() || self.df_k_aux.is_some();
        if explicit_fits {
            if self.jk.is_some() {
                return Err(
                    "[scf] jk sets the reference SCF's RI-J/RI-K itself, so it cannot be \
                     combined with [scf] df_j_aux / df_k_aux; name the fitting basis with \
                     [scf] jk_aux"
                        .to_string(),
                );
            }
            let (j, k) = self.df_aux_resolved()?;
            let fitted = [j, k].iter().flatten().any(|a| a.fit().is_some());
            let optimized = methods::entry(kind).gradient_reference == GradientReference::Optimized;
            if optimized && fitted {
                return Err(
                    "[scf] df_j_aux / df_k_aux are refused for method.kind = \"oo-rimp2\": \
                     its orbital steps rebuild J/K on a four-centre or RI-JK route only, and \
                     these keys can spell other fits. Use [scf] jk = \"rijk\" (with jk_aux) \
                     for an RI-JK reference"
                        .to_string(),
                );
            }
            return Ok(None);
        }
        let jk = ScfJk::resolve(
            self.jk.as_deref(),
            self.jk_aux.as_deref(),
            self.k_builder.as_deref(),
            omitted,
            ScfJkKeys::CLI,
        )?;
        refuse_scf_jk_for_kind(kind, task, &jk)?;
        if jk.is_fitted() {
            let m = jk.mode.as_str();
            if self.df_increments {
                return Err(format!(
                    "[scf] df_increments cannot be combined with a fitted reference \
                     ([scf] jk = \"{m}\"): df_increments builds exact four-centre J/K \
                     and fits only with its own df_increments_aux, so the run would not be \
                     the {m} SCF. Remove df_increments, or use [scf] jk = \"exact\""
                ));
            }
            if self.df_guess == Some(true) {
                return Err(format!(
                    "[scf] df_guess = true cannot be combined with a fitted reference \
                     ([scf] jk = \"{m}\"): its density-fitted pre-stage only repeats a \
                     density-fitted SCF, so a fitted reference skips it. Remove df_guess"
                ));
            }
        }
        Ok(Some(jk))
    }

    /// Resolve the `[scf] cosx_*` knobs into a `CosxConfig` (strict).
    ///
    /// A `cosx_grid` / `cosx_overlap_fit` / `cosx_backend` key with
    /// `k_builder != "cosx"` is a hard error (a knob that silently did nothing
    /// is exactly what the config-honesty convention forbids); an untabulated
    /// Lebedev order is a hard error here rather than a panic inside the grid
    /// builder; an unknown backend name is a hard error, never a default.
    /// `router_allowed` is the resolved `[gpu]` side, true iff `precision = mixed`
    /// AND `cosx-kern` is in the allowed kernel set
    /// (`GpuSettings::mixed_allows(MixedKernel::CosxKern)`).
    pub fn cosx_config(
        &self,
        router_allowed: bool,
    ) -> Result<ferric_scf::cosx_k::CosxConfig, String> {
        use ferric_scf::cosx_k::{validate_grid, CosxBackend, CosxConfig, CosxHalfTransform};
        let is_cosx = self.reads_cosx();
        let any_cosx_knob = self.cosx_grid.is_some()
            || self.cosx_final_pass.is_some()
            || self.cosx_final_grid.is_some()
            || self.cosx_grid_schedule.is_some()
            || self.cosx_overlap_fit.is_some()
            || self.cosx_backend.is_some()
            || self.cosx_screen_thresh.is_some()
            || self.cosx_half_transform.is_some()
            || self.cosx_fp64_multiplier.is_some();
        if !is_cosx && any_cosx_knob {
            return Err(format!(
                "[scf] cosx_grid / cosx_final_pass / cosx_final_grid / cosx_grid_schedule / cosx_overlap_fit / cosx_backend / cosx_screen_thresh / cosx_half_transform / cosx_fp64_multiplier are set but k_builder = {:?}; they are only read with k_builder = \"cosx\"",
                self.k_builder
            ));
        }
        self.check_lr_cosx_knobs()?;
        let mut cfg = CosxConfig::default();
        let grid = self
            .cosx_grid
            .as_ref()
            .map(|g| g.to_grid("cosx_grid"))
            .transpose()?;
        let final_grid = self
            .cosx_final_grid
            .as_ref()
            .map(|g| g.to_grid("cosx_final_grid"))
            .transpose()?;
        ferric_scf::cosx_k::apply_grid_knobs(&mut cfg, grid, self.cosx_final_pass, final_grid)
            .map_err(|e| format!("[scf] {e}"))?;
        validate_grid(&cfg.grid).map_err(|e| format!("[scf] cosx_grid: {e}"))?;
        cfg.schedule = self
            .cosx_grid_schedule
            .unwrap_or(false)
            .then(ferric_scf::cosx_schedule::CosxGridSchedule::default);
        if let Some(fit) = self.cosx_overlap_fit {
            cfg.overlap_fit = fit;
        }
        if let Some(h) = self.cosx_half_transform.as_deref() {
            cfg.half_transform = CosxHalfTransform::parse_config_str(h)
                .map_err(|e| format!("[scf] cosx_half_transform: {e}"))?;
        }
        if let Some(b) = self.cosx_backend.as_deref() {
            cfg.backend =
                CosxBackend::parse_config_str(b).map_err(|e| format!("[scf] cosx_backend: {e}"))?;
        }
        match self.cosx_screen_thresh {
            Some(t) if !(t >= 0.0) || !t.is_finite() => {
                return Err(format!("[scf] cosx_screen_thresh = {t}: must be a finite value >= 0 (0 disables the screen)"));
            }
            Some(t) if t > 0.0 && cfg.backend == CosxBackend::CosxA => {
                return Err("[scf] cosx_screen_thresh > 0 is implemented for cosx_backend = \"md3c1e\" only; the cosx-a backend runs unscreened".into());
            }
            Some(t) => cfg.screen_thresh = Some(t),
            // The cross-check backend has no batched screen: unscreened, never a refusal from the default.
            None if cfg.backend == CosxBackend::CosxA => cfg.screen_thresh = None,
            None => {}
        }
        cfg.fp64_multiplier = self.resolve_fp64_multiplier(&cfg, router_allowed)?;
        Ok(cfg)
    }

    /// `[scf] cosx_fp64_multiplier`: refused as a dead knob unless the router
    /// can act, defaulted to the seed only when it can.
    fn resolve_fp64_multiplier(
        &self,
        cfg: &ferric_scf::cosx_k::CosxConfig,
        router_allowed: bool,
    ) -> Result<f64, String> {
        use ferric_scf::cosx_k::{CosxBackend, COSX_DEFAULT_FP64_MULTIPLIER};
        let acts =
            cfg.backend == CosxBackend::Md3c1e && matches!(cfg.screen_thresh, Some(t) if t > 0.0);
        match self.cosx_fp64_multiplier {
            Some(m) if !(m >= 0.0) || !m.is_finite() => Err(format!(
                "[scf] cosx_fp64_multiplier = {m}: must be a finite value >= 0 (0 disables the router)"
            )),
            Some(_) if !router_allowed => Err("[scf] cosx_fp64_multiplier requires k_builder = \"cosx\" and [precision] mode = \"mixed\" with cosx-kern in mixed_kernels".into()),
            Some(m) if m > 0.0 && !acts => Err("[scf] cosx_fp64_multiplier > 0 needs cosx_backend = \"md3c1e\" and cosx_screen_thresh > 0 (the router classifies by the screen's bound)".into()),
            Some(m) => Ok(m),
            None if router_allowed && acts => Ok(COSX_DEFAULT_FP64_MULTIPLIER),
            None => Ok(0.0),
        }
    }

    /// Parse the `diis` string into a `DiisFlavor` (strict — unknown values are a
    /// hard error, per the config-honesty convention). Absent = Pulay.
    ///
    /// Returns `Err` rather than panicking: this used to be a `panic!`, so a
    /// typo'd `[scf] diis` aborted the process with a Rust backtrace instead of
    /// a clean error. The parser is shared with `ferric-python`'s `diis=` kwarg.
    pub fn diis_flavor(&self) -> Result<ferric_scf::diis::DiisFlavor, String> {
        match self.diis.as_deref() {
            None => Ok(ferric_scf::diis::DiisFlavor::Pulay),
            Some(s) => ferric_scf::diis::DiisFlavor::parse_config_str(s)
                .map_err(|e| format!("[scf] diis: {e}")),
        }
    }
    /// Resolve `[scf] relativistic` (strict; unset is nonrelativistic).
    pub fn relativistic_resolved(&self) -> Result<Option<ferric_scf::x2c::Relativistic>, String> {
        self.relativistic
            .as_deref()
            .map(ferric_scf::x2c::Relativistic::parse_config_str)
            .transpose()
            .map_err(|e| format!("[scf] {}", ferric_msg(e)))
    }
    /// Resolve `[scf] mom_reference` (strict; unset is `"previous"`).
    pub fn mom_reference_resolved(&self) -> Result<ferric_scf::mom::MomReference, String> {
        self.mom_reference
            .as_deref()
            .map(ferric_scf::mom::MomReference::parse_config_str)
            .transpose()
            .map(Option::unwrap_or_default)
            .map_err(|e| format!("[scf] {}", ferric_msg(e)))
    }
    /// Resolve `[scf] guess` to `RhfConfig::use_sad_guess` (strict). `true`
    /// selects the MINAO guess (the default), `false` the hcore guess; `"sad"`
    /// is an alias of `"minao"` (see `ferric_scf::guess::InitialGuess`).
    /// Unknown values are an error -- before this, any string other than
    /// "hcore" was accepted and silently ran MINAO.
    pub fn use_density_guess(&self) -> Result<bool, String> {
        match self.guess.as_deref() {
            None => Ok(true),
            Some(s) => ferric_scf::guess::InitialGuess::parse_config_str(s)
                .map(|g| g.use_sad_guess())
                .map_err(|e| format!("[scf] guess: {e}")),
        }
    }
    /// Resolve `[scf] guess_basis` / `guess_projection` (strict): an unknown
    /// basis or projection, or a projection without a basis, is an error.
    pub fn guess_basis_config(&self) -> Result<Option<ferric_scf::basis2::GuessBasis>, String> {
        match (
            self.guess_basis.as_deref(),
            self.guess_projection.as_deref(),
        ) {
            (None, None) => Ok(None),
            (None, Some(_)) => Err("[scf] guess_projection is set but guess_basis is not".into()),
            (Some(b), p) => ferric_scf::basis2::GuessBasis::bundled(b, p.unwrap_or("fock"))
                .map(Some)
                .map_err(|e| format!("[scf] guess_basis: {e}")),
        }
    }
    /// The `[scf] jk_storage` policy, strictly parsed.
    pub fn jk_storage_policy(
        &self,
    ) -> Result<Option<ferric_integrals::three_index_source::JkStorage>, String> {
        self.jk_storage
            .as_deref()
            .map(ferric_integrals::three_index_source::JkStorage::parse)
            .transpose()
            .map_err(|e| format!("[scf] {e}"))
    }
    /// The `[scf] ri_j_precision` value, strictly parsed (`None` = default).
    pub fn ri_j_precision_resolved(
        &self,
    ) -> Result<Option<ferric_scf::df_j::RiJPrecision>, String> {
        self.ri_j_precision
            .as_deref()
            .map(ferric_scf::df_j::RiJPrecision::parse_config_str)
            .transpose()
            .map_err(|e| format!("[scf] {e}"))
    }
    /// Whether any exchange band is built by COSX (`k_builder = "cosx"`,
    /// `jk = "rijcosx"` or `rsh_lr_exchange = "cosx"`), so the `cosx_*` keys
    /// are read.
    fn reads_cosx(&self) -> bool {
        self.k_builder_is_cosx() || self.jk.as_deref() == Some("rijcosx") || self.lr_is_cosx()
    }

    /// `rsh_lr_exchange` parses to `"cosx"` (in any case the parser accepts).
    fn lr_is_cosx(&self) -> bool {
        matches!(
            self.rsh_lr_exchange_resolved(),
            Ok(Some(ferric_scf::RshLrExchange::Cosx))
        )
    }

    /// Refuse the final-grid keys with `rsh_lr_exchange = "cosx"`, whatever
    /// `k_builder` says: a range-separated functional does not use the
    /// pluggable K builder, and its long-range COSX band has no final-grid
    /// pass or schedule, so the keys would be accepted and not run.
    fn check_lr_cosx_knobs(&self) -> Result<(), String> {
        let final_keys = self.cosx_final_pass.is_some()
            || self.cosx_final_grid.is_some()
            || self.cosx_grid_schedule.is_some();
        if self.lr_is_cosx() && final_keys {
            return Err(
                "[scf] cosx_final_pass / cosx_final_grid / cosx_grid_schedule are not read \
                 with rsh_lr_exchange = \"cosx\": a range-separated functional does not use \
                 k_builder, and the long-range COSX band has no final-grid pass or schedule"
                    .into(),
            );
        }
        Ok(())
    }

    /// The RI precision keys parse, and the `rsh_lr_*` keys parse and name a
    /// supported route (an anchor on `"link"` is refused: it is already exact).
    fn check_fit_and_exchange_keys(&self) -> Result<(), String> {
        self.ri_j_precision_resolved()?;
        self.ri_k_precision_resolved()?;
        self.ri_k_local_resolved()?;
        let exchange = self.rsh_lr_exchange_resolved()?.unwrap_or_default();
        ferric_scf::rsh_lr::check_route(exchange, self.rsh_lr_anchor_resolved()?)
            .map_err(|e| format!("[scf] {e}"))
    }

    /// `[scf] rsh_sr_ace`'s refresh interval, when set.
    fn check_rsh_sr_ace(&self) -> Result<(), String> {
        match self.rsh_sr_ace {
            Some(k) => ferric_scf::rsh_sr_ace::check_refresh(k)
                .map(drop)
                .map_err(|e| format!("[scf] {e}")),
            None => Ok(()),
        }
    }

    /// The fit-precision, long-range and short-range exchange keys.
    fn check_exchange_keys(&self) -> Result<(), String> {
        self.check_fit_and_exchange_keys()?;
        self.check_rsh_sr_ace()
    }

    /// `[scf] rsh_lr_exchange` parsed (`None` when omitted).
    pub fn rsh_lr_exchange_resolved(&self) -> Result<Option<ferric_scf::RshLrExchange>, String> {
        self.rsh_lr_exchange
            .as_deref()
            .map(ferric_scf::RshLrExchange::parse)
            .transpose()
            .map_err(|e| format!("[scf] {e}"))
    }
    /// `[scf] rsh_lr_anchor` with `rsh_lr_anchor_threshold` parsed (`None`
    /// when omitted); a threshold without an anchor is an error.
    pub fn rsh_lr_anchor_resolved(&self) -> Result<Option<ferric_scf::RshLrAnchor>, String> {
        match self.rsh_lr_anchor.as_deref() {
            Some(a) => ferric_scf::RshLrAnchor::parse(a, self.rsh_lr_anchor_threshold)
                .map(Some)
                .map_err(|e| format!("[scf] {e}")),
            None if self.rsh_lr_anchor_threshold.is_some() => Err(
                "[scf] rsh_lr_anchor_threshold is only read with rsh_lr_anchor = \"link\"".into(),
            ),
            None => Ok(None),
        }
    }
    /// The `[scf] ri_k_precision` value, strictly parsed (`None` = default).
    pub fn ri_k_precision_resolved(
        &self,
    ) -> Result<Option<ferric_scf::df_k::RiKPrecision>, String> {
        self.ri_k_precision
            .as_deref()
            .map(ferric_scf::df_k::RiKPrecision::parse_config_str)
            .transpose()
            .map_err(|e| format!("[scf] {e}"))
    }
    /// `[scf] ri_k_local` checked: `None` when omitted, an error naming the
    /// key for a tolerance outside (0, 1e-2] Hartree.
    pub fn ri_k_local_resolved(&self) -> Result<Option<f64>, String> {
        let tol = self
            .ri_k_local
            .map(ferric_scf::df_pair::local::check_tol)
            .transpose()
            .map_err(|e| format!("[scf] {e}"))?;
        if self.ri_k_local_aux == Some(true) {
            ferric_scf::df_k_nearby::resolve_nearby_tol(Some(true), tol)
                .map_err(|e| e.to_string())?;
        }
        Ok(tol)
    }
    /// `[scf] gc_rotation` parsed: `None` when omitted (the variable and the
    /// default decide), an error naming the key for a value outside
    /// auto | rot1 | off. The one resolver for load-time validation and the
    /// lowering.
    pub fn gc_rotation_resolved(&self) -> Result<Option<ferric_scf::direct_jk::GcRotate>, String> {
        self.gc_rotation
            .as_deref()
            .map(ferric_scf::direct_jk::GcRotate::parse_str)
            .transpose()
            .map_err(|e| format!("[scf] gc_rotation: {e}"))
    }

    /// `[scf] jk_digest` parsed: `None` when omitted (the variable and the
    /// default decide), an error naming the key for a value outside
    /// pair | legacy.
    pub fn jk_digest_resolved(
        &self,
    ) -> Result<Option<ferric_scf::quartet_scatter::JkDigest>, String> {
        self.jk_digest
            .as_deref()
            .map(ferric_scf::quartet_scatter::JkDigest::parse_str)
            .transpose()
            .map_err(|e| format!("[scf] jk_digest: {e}"))
    }

    /// `[scf] gc_kernel` parsed: `None` when omitted (the variable and the
    /// default decide), an error naming the key for a value outside
    /// auto | off.
    pub fn gc_kernel_resolved(&self) -> Result<Option<ferric_scf::direct_jk::GcKernel>, String> {
        self.gc_kernel
            .as_deref()
            .map(ferric_scf::direct_jk::GcKernel::parse_str)
            .transpose()
            .map_err(|e| format!("[scf] gc_kernel: {e}"))
    }

    /// Post-parse validation of the `[scf]` string knobs whose resolution is
    /// otherwise deferred to the point of use. Called from [`load_config`](super::load_config) so
    /// every entry point (CLI and `ferric-batch`) fails before any integral is
    /// computed.
    pub fn validate(&self) -> Result<(), String> {
        self.diis_flavor()?;
        if self.diis_switch_thresh.is_some_and(f64::is_nan) {
            return Err("[scf] diis_switch_thresh must not be NaN".into());
        }
        self.use_density_guess()?;
        self.mom_reference_resolved()?;
        self.relativistic_resolved()?;
        self.gc_rotation_resolved()?;
        self.jk_digest_resolved()?;
        self.gc_kernel_resolved()?;
        self.stability_limits()?;
        if let Some(p) = self.eri_precision {
            (ferric_integrals::engine_pool::ERI_PRECISION_VAR.validate)(&p)
                .map_err(|e| format!("[scf] eri_precision {p:e}: {e}"))?;
        }
        self.jk_storage_policy()?;
        self.check_exchange_keys()?;
        for (i, rung) in self.ladder.iter().enumerate() {
            rung.use_sad_guess()
                .map_err(|e| format!("[[scf.ladder]] rung {i}: {e}"))?;
        }
        Ok(())
    }
    /// The `df_guess` request handed to `ferric_scf::ladder::DfGuessPlan::decide`:
    /// the explicit key, else `Some(false)` under `df_increments`, else `None`
    /// (unset, which defaults ON).
    ///
    /// `df_increments` takes precedence over a DEFAULTED `df_guess` (it runs
    /// its own DF pre-stage internally, so the two would be redundant); an
    /// EXPLICIT `df_guess = true` alongside `df_increments` is still a hard
    /// error, because that is a user asking for two mutually exclusive things
    /// rather than a default colliding with a request.
    pub fn df_guess_request(&self) -> Option<bool> {
        self.df_guess.or(self.df_increments.then_some(false))
    }
    /// Is the DF-guess pre-stage active? [`Self::df_guess_request`], with an
    /// unset key ON.
    pub fn df_guess_enabled(&self) -> bool {
        self.df_guess_request().unwrap_or(true)
    }
    /// Resolve `df_guess_aux` under the config-honesty convention: setting it
    /// while `df_guess = false` would be a silent no-op, so it is a hard
    /// error instead (mirrors `cosx_config`'s treatment of `cosx_*` knobs set
    /// without `k_builder = "cosx"`).
    pub fn df_guess_aux_resolved(&self) -> Result<Option<String>, String> {
        if !self.df_guess_enabled() && self.df_guess_aux.is_some() {
            return Err(format!(
                "[scf] df_guess_aux = {:?} is set but df_guess is off; it is only read with df_guess = true",
                self.df_guess_aux
            ));
        }
        if self.df_guess == Some(true) && self.df_increments {
            return Err(
                "[scf] df_guess = true and df_increments = true are mutually exclusive \
                 (df_increments already runs its own DF-guess pre-stage internally); set only one"
                    .to_string(),
            );
        }
        Ok(self.df_guess_aux.clone())
    }
    /// Resolve `df_increments_aux` under the same config-honesty convention as
    /// `df_guess_aux_resolved`.
    pub fn df_increments_aux_resolved(&self) -> Result<Option<String>, String> {
        if !self.df_increments && self.df_increments_aux.is_some() {
            return Err(format!(
                "[scf] df_increments_aux = {:?} is set but df_increments = false; it is only read with df_increments = true",
                self.df_increments_aux
            ));
        }
        if self.df_guess == Some(true) && self.df_increments {
            return Err(
                "[scf] df_guess = true and df_increments = true are mutually exclusive \
                 (df_increments already runs its own DF-guess pre-stage internally); set only one"
                    .to_string(),
            );
        }
        Ok(self.df_increments_aux.clone())
    }
}

// `default_df_guess()` lived here. Removed 2026-09-16: `df_guess` is now
// `Option<bool>` with a plain `#[serde(default)]` (None = user said nothing),
// and the ON default is carried by `ScfCfg::df_guess_enabled()` instead. That
// is what lets `df_increments` take precedence over a DEFAULTED df_guess while
// an EXPLICIT `df_guess = true` alongside it stays a hard error -- a
// distinction a bare `bool` cannot express. A serde default that materialised
// `true` would erase it.

/// The one SCF iteration cap: the library's `RhfConfig` default (200), so the
/// CLI, the Python layer and the Rust API cannot drift apart again.
fn default_max_iter() -> usize {
    ferric_scf::rhf::RhfConfig::default().max_iter
}

// Match the library convergence gate (rhf::scf_converged): density_conv is the
// tight (reachable) ΔP signal; energy_conv is a LOOSE "not-descending" bound. A
// tight energy_conv is met only by chance once dE reaches its noise floor
// (see `ferric_scf::noise_floor`), so it costs iterations.
fn default_energy_conv() -> f64 {
    ferric_scf::options::DEFAULT_SCF_ENERGY_CONV
}

fn default_density_conv() -> f64 {
    ferric_scf::options::DEFAULT_SCF_DENSITY_CONV
}

fn default_diis_size() -> usize {
    ferric_scf::options::DEFAULT_DIIS_SIZE
}

fn default_integral_thresh() -> f64 {
    ferric_scf::options::DEFAULT_INTEGRAL_THRESH
}

/// One `[[scf.ladder]]` rung. Every field is optional and overrides the
/// corresponding field of the `base` `RhfConfig` passed to
/// [`ScfCfg::build_ladder`] (derived from the flat `[scf]` settings); unset
/// fields inherit from `base`.
#[derive(Debug, Clone, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LadderRungCfg {
    /// Initial guess for this rung: "minao" | "sad" (alias of "minao") |
    /// "hcore". `None` (default) behaves like "minao". Strict: anything else
    /// -- including the former "sad-smallbasis", which was never wired to the
    /// CLI and silently ran plain MINAO after a warning -- is an error.
    pub guess: Option<String>,
    pub level_shift: Option<f64>,
    pub max_iter: Option<usize>,
    pub df_j_aux: Option<String>,
    pub df_k_aux: Option<String>,
    pub stall_window: Option<usize>,
    pub divergence_tol: Option<f64>,
    /// false (default): inherit the previous rung's final density.
    /// true: discard the incoming density and use this rung's own guess.
    pub restart: bool,
}

impl Default for LadderRungCfg {
    fn default() -> Self {
        Self {
            guess: None,
            level_shift: None,
            max_iter: None,
            df_j_aux: None,
            df_k_aux: None,
            stall_window: None,
            divergence_tol: None,
            restart: false,
        }
    }
}

impl LadderRungCfg {
    /// This rung's `guess`, resolved strictly (see the field doc).
    pub fn use_sad_guess(&self) -> Result<bool, String> {
        match self.guess.as_deref() {
            None => Ok(true),
            Some(s) => ferric_scf::guess::InitialGuess::parse_config_str(s)
                .map(|g| g.use_sad_guess())
                .map_err(|e| format!("guess: {e}")),
        }
    }
}

impl ScfCfg {
    /// The run's stability handling from the two independent keys:
    /// `stability_descent` is [`Stability::Descend`](ferric_scf::options::Stability)
    /// (it acts on the stability verdict, so it implies the check, as the
    /// Python `run_uhf(stability_descent=True)` does), else `check_stability`
    /// is `Check`, else `Off`.
    pub fn stability(&self) -> ferric_scf::options::Stability {
        use ferric_scf::options::Stability;
        if self.stability_descent {
            Stability::Descend
        } else if self.check_stability {
            Stability::Check
        } else {
            Stability::Off
        }
    }

    /// `[scf] stability_max_iter` and `stability_max_subspace`, unset ones at
    /// their defaults.
    pub fn stability_limits(&self) -> Result<ferric_scf::stability::StabilityLimits, String> {
        ferric_scf::stability::StabilityLimits::from_keys(
            self.stability_max_iter,
            self.stability_max_subspace,
        )
        .map_err(|e| format!("[scf] {e}"))
    }

    /// Whether this run computes the stability verdict (`check_stability`
    /// or `stability_descent`; see [`ScfCfg::stability`]).
    pub fn runs_stability_check(&self) -> bool {
        self.stability().checks()
    }

    /// Build the SCF convergence ladder. If no `[[scf.ladder]]` rungs are
    /// configured, returns the built-in `default_ladder()`. Otherwise each
    /// rung starts from `base` (the `RhfConfig` derived from the flat `[scf]`
    /// settings) and overrides the fields the rung specifies.
    pub fn build_ladder(
        &self,
        base: &ferric_scf::rhf::RhfConfig,
    ) -> Result<Vec<ferric_scf::ladder::Rung>, String> {
        use ferric_scf::ladder::Rung;
        if self.ladder.is_empty() {
            // Default escalation, but seeded from the user's [scf] settings
            // (base) so max_iter/energy_conv/density_conv/mom_after_iter/etc.
            // are honored -- a plain `kind = "rhf"`/`kind = "ksdft"` run with
            // no [[scf.ladder]] table must not silently discard the [scf]
            // block.
            //
            // Dispatch on whether `base` carries a functional: `default_ladder_from`
            // hard-codes DF-JK aux unconditionally and does not honor the
            // caller's own `max_iter` on rung 0 (always 60) -- correct for
            // pure-HF heavy-atom divergence, but it starves a hybrid/GGA
            // KS-DFT run of its rung-0 iteration budget (measured: benzene/
            // def2-SVP DF-B3LYP walks the whole 5-rung ladder to MaxIter
            // instead of converging on rung 0 the way `ksdft_ladder` does in
            // ~8s). `ksdft_ladder` is the KS-DFT-specific sibling: it starts
            // rung 0 from the caller's own level_shift/max_iter and carries the
            // DFT grid through every rung. `ferric-python`'s run_dft/run_ksdft
            // paths already call `ksdft_ladder` directly (lib.rs) -- this
            // brings the CLI's `ksdft` path in line with that, instead of
            // silently falling through to the HF-tuned ladder.
            return Ok(if base.xc.is_some() {
                ferric_scf::ladder::ksdft_ladder(base)
            } else {
                ferric_scf::ladder::default_ladder_from(base)
            });
        }
        self.ladder
            .iter()
            .enumerate()
            .map(|(i, r)| -> Result<Rung, String> {
                let mut cfg = base.clone();
                if let Some(v) = r.level_shift {
                    cfg.level_shift = v;
                }
                if let Some(v) = r.max_iter {
                    cfg.max_iter = v;
                }
                // Same spelling parser as `[scf] df_j_aux` / `df_k_aux`.
                if let Some(v) = parse_aux_key("[[scf.ladder]] df_j_aux", r.df_j_aux.as_deref())? {
                    cfg.df_j_aux = Some(v);
                }
                if let Some(v) = parse_aux_key("[[scf.ladder]] df_k_aux", r.df_k_aux.as_deref())? {
                    cfg.df_k_aux = Some(v);
                }
                cfg.stall_window = r.stall_window;
                cfg.divergence_tol = r.divergence_tol;
                cfg.use_sad_guess = r
                    .use_sad_guess()
                    .map_err(|e| format!("[[scf.ladder]] rung {i}: {e}"))?;
                Ok(Rung {
                    config: cfg,
                    restart: r.restart,
                })
            })
            .collect()
    }
}

/// A written `df_j_aux`/`df_k_aux`-style key through the shared spelling
/// parser ([`AuxBasis::parse`](ferric_scf::options::AuxBasis::parse)):
/// "exact"/"none"/"off"/`""` mean no fit, anything else must name a bundled
/// fitting basis. Omitted stays `None`. The error names `key`.
pub fn parse_aux_key(
    key: &str,
    value: Option<&str>,
) -> Result<Option<ferric_scf::options::AuxBasis>, String> {
    value
        .map(ferric_scf::options::AuxBasis::parse)
        .transpose()
        .map_err(|e| format!("{key}: {e}"))
}

/// One line saying which Coulomb/exchange path an SCF (RHF/RKS, UHF/UKS,
/// ROHF/ROKS, or a double hybrid's KS reference) uses.
///
/// `None` and `Some("")` both mean conventional four-centre integrals here:
/// `""` is the explicit "do not density-fit" sentinel, and `None` only
/// reaches this from plain HF (`rhf`/`uhf`/`rohf` without a functional;
/// every Kohn-Sham run carries an aux basis, from `[scf]` or the RI-JK
/// default), where neither `solve_rhf` nor the open-shell solvers
/// auto-select one. The all-RI and all-exact lines are kept verbatim from
/// before the per-side split, so existing logs read the same.
///
/// `exchange_used = false` (a pure functional, whose exchange-mixing
/// coefficients are all zero) reports that no K is built at all, whatever
/// `df_k_aux` says: every SCF solver skips both the DF-K fitter and the K
/// build in that case.
///
/// Before this, the log matched only on `Some(aux)` and printed
/// `SCF J/K: RI-JK via ` (empty name) for `df_j_aux = ""`, i.e. for exactly
/// the run that had turned density fitting OFF.
pub fn describe_jk_path(
    df_j_aux: Option<&str>,
    df_k_aux: Option<&str>,
    exchange_used: bool,
) -> String {
    let fitted = |a: Option<&str>| a.filter(|s| !s.is_empty()).map(str::to_string);
    if !exchange_used {
        return match fitted(df_j_aux) {
            Some(j) => format!("RI-J via {j}; no K (pure functional)"),
            None => "exact J (four-centre); no K (pure functional)".to_string(),
        };
    }
    match (fitted(df_j_aux), fitted(df_k_aux)) {
        (Some(j), Some(k)) if j == k => format!("RI-JK via {j}"),
        (None, None) => "exact 4-index (set [scf] df_j_aux/df_k_aux for RI-JK)".to_string(),
        (j, k) => {
            let j = j.map_or_else(
                || "exact J (four-centre)".to_string(),
                |a| format!("RI-J via {a}"),
            );
            let k = k.map_or_else(
                || "exact K (four-centre)".to_string(),
                |a| format!("RI-K via {a}"),
            );
            format!("{j}, {k}")
        }
    }
}
