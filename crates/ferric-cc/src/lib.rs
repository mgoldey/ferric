//! Coupled-Cluster methods for ferric.
//!
//! RI-CCD, RI-CCSD and the CCSD(T) perturbative-triples correction in a
//! spin-orbital form ([`ccd`], [`ccsd`], [`ccsd_t`]) and a spin-adapted
//! closed-shell form ([`ccsd_closed_shell`], [`ccsd_t_closed_shell`], which the
//! CLI `ccsd` / `ccsd(t)` kinds run); LinLCCD(hh) closed shell ([`linlccd`]) and
//! open shell ([`linlccd_u`]); DLPNO-CCSD(T); and the ωB97X-L-V double hybrid.
//! Both of those CCSD forms require a restricted reference. On a UHF reference
//! the CLI and Python run spin-blocked UCCSD ([`u_ccsd`]) and its (T)
//! ([`u_ccsd_t`]); the spin-orbital solvers also accept UHF spin orbitals
//! ([`ccsd::ccsd_uhf_spin_orbital`], [`ccsd_t::ccsd_t_uhf_spin_orbital`]) as
//! the independent check. RI integrals come from ferric-mp2.

use ndarray::{Array2, Array4};

/// Elements held by an amplitude DIIS ring at steady state.
///
/// `Diis::step` copies BOTH of its arguments into SEPARATE histories on
/// every call (`ferric_solve::diis`, value and error), so a subspace of `n`
/// holds `2n` full-size tensors, not `n`. For the CC
/// amplitude drivers each argument is one `oovv_elems`
/// (`(no2·nv2, no2·nv2)`), giving 12 copies at the default
/// `diis_subspace = 6` — against the 5 the plans charged:
///
/// ```text
///   system             oovv_elems    charged (5x)    DIIS (12x)
///   ethane/cc-pVDZ        1498176        0.060 GB       0.144 GB
///   benzene/cc-pVDZ      61027344        2.441 GB       5.859 GB
/// ```
///
/// `subspace = 0` charges one slot, not none: every driver constructs with
/// `cfg.diis_subspace.max(1)`, so the charge must match what the code does
/// rather than what the config literally says.
///
/// Each history is a [`VecHistory`](ferric_tensors::store::VecHistory), whose
/// in-memory slots are whole store chunks, so a slot is `per_tensor_elems`
/// rounded up to a chunk ([`VecHistory::capacity_elems`](
/// ferric_tensors::store::VecHistory::capacity_elems)): exactly what
/// `plan_diis` charges under the same label, so a plan that fits here fits
/// there.
pub fn diis_history_elems(per_tensor_elems: usize, subspace: usize) -> usize {
    ferric_tensors::store::VecHistory::capacity_elems(subspace.max(1), per_tensor_elems)
        .saturating_mul(2)
}

/// The plan label of an amplitude DIIS history ([`diis_history_elems`]).
pub(crate) const DIIS_LABEL: &str = "DIIS amplitude + error history (2 x diis_subspace)";

/// Decide where an amplitude DIIS history lives and build it: the plan's
/// DIIS reservation `label` ([`diis_history_elems`] of `per_tensor_elems`)
/// becomes the [`VecHistory`](ferric_tensors::store::VecHistory) want of the
/// value and error histories, decided by
/// [`decide_all`](ferric_tensors::store::decide_all) against the rest of
/// `plan`: in memory when the plan fits (charged at the stored, chunk-padded
/// size), else on scratch disk at two chunks. The DIIS extrapolation is the
/// same bits on either tier. Call before `commit`. Refuses (with the plan's
/// breakdown) only when the plan does not fit with the history on disk.
pub(crate) fn plan_diis(
    plan: &mut ferric_core::memory::plan::MemoryPlan,
    label: &str,
    per_tensor_elems: usize,
    subspace: usize,
) -> Result<ferric_solve::diis::Diis, ferric_core::FerricError> {
    use ferric_tensors::store::{decide_all, VecHistory};
    let want = VecHistory::want(label, subspace.max(1), per_tensor_elems, 2);
    let tier = decide_all(plan, std::slice::from_ref(&want))?[0].tier;
    Ok(ferric_solve::diis::Diis::with_tier(subspace.max(1), tier))
}

/// Strict ADC(2) singlet excitation energies (closed-shell RHF, RI).
pub mod adc2;
/// Strict ADC(3) singlet excitation energies.
pub mod adc3;
mod adc3_terms;
/// Closed-shell RI-CC2 ground-state energy.
pub mod cc2;
/// Coupled-cluster doubles (CCD): spin-adapted, and the spin-orbital reference.
pub mod ccd;
pub mod ccd_amplitude;
/// Spin-orbital CCSD: the reference the spin-adapted and unrestricted solvers
/// are tested against.
pub mod ccsd;
/// Spin-adapted closed-shell CCSD (spatial orbitals, ~8-10x faster).
pub mod ccsd_closed_shell;
/// Spin-orbital (T): the reference of the closed-shell and unrestricted (T).
pub mod ccsd_t;
/// Spin-adapted closed-shell CCSD(T) (spatial orbitals, ~10-40x faster).
pub mod ccsd_t_closed_shell;
/// Result certificates of the coupled-cluster methods.
pub mod certificate;
/// DLPNO-CCSD (domain-based local pair natural orbital CCSD).
pub mod dlpno_ccsd;
/// DLPNO-CCSD amplitude update kernel.
pub mod dlpno_ccsd_kernel;
/// DLPNO-CCSD(T) perturbative triples with local domains.
pub mod dlpno_ccsd_t;
/// DLPNO-CCSD(T) triples kernel.
pub mod dlpno_ccsd_t_kernel;
/// DLPNO-CCSD(T) virtual-domain machinery.
pub mod dlpno_ccsd_t_virtual;
/// DLPNO-CCSD virtual-domain construction.
pub mod dlpno_ccsd_virtual;
/// DLPNO-LinLCCD (linearized local coupled-cluster doubles).
pub mod dlpno_linlccd;
/// Double-hybrid DFT: wB97X-L-V and similar post-KS correlation.
pub mod double_hybrid;
/// EE-EOM-CCSD singlet excitation energies (closed shell, right vectors).
pub mod eom_ccsd;
mod eom_ccsd_left;
pub mod eom_ccsd_props;
/// Frozen natural orbitals with a second-order (ΔMP2) correction.
pub mod fno;
/// Shared CC helpers: MO integrals, amplitude utilities.
pub mod helpers;
pub mod lccsd_amplitude;
/// Linearized LCCD (LinLCCD) from RI intermediates.
pub mod linlccd;
/// LinLCCD amplitude update kernel.
pub mod linlccd_amplitude;
/// Closed-shell spin-adapted RI LinLCCD (the default `linlccd` route).
pub mod linlccd_closed_shell;
/// LinLCCD via exact (non-RI) integrals (validation only).
pub mod linlccd_exact;
/// LinLCCD(hh) and drivers-only by one eigendecomposition, no iterations.
pub mod linlccd_hh_direct;
/// Unrestricted LinLCCD (α/β spin channels).
pub mod linlccd_u;
/// What the amplitude-threshold local doubles methods share.
mod local_doubles;
/// The `ovvv` integrals of closed-shell CCSD on the tensor store.
mod ovvv_store;
/// Integral-direct (RI) particle-particle ladder for closed-shell CCSD.
pub mod ri_ladder;
/// Spin-blocked unrestricted CCSD on a UHF reference.
pub mod u_ccsd;
/// Spin-blocked (T) correction for unrestricted CCSD.
pub mod u_ccsd_t;
/// The pp ladder blocks of an unrestricted reference on the tensor store.
mod u_ladder;

#[cfg(test)]
mod einsum_exec_two_terms;

pub use ferric_mo::local_pno as pno;
/// Local-correlation machinery, re-exported from `ferric-mo`.
///
/// These live in `ferric-mo` rather than here because MP2 and RPA need them too
/// and `ferric-mo` is UPSTREAM of all three — a module here would be unreachable
/// from either. Re-exported so `ferric_cc::pair_domains::…` keeps resolving.
pub use ferric_mo::pair_domains;
pub use ferric_mp2::pair_energy_screen;

/// Configuration for coupled-cluster iterations (CCD, CCSD).
#[derive(Debug, Clone, PartialEq)]
pub struct CcConfig {
    /// Number of lowest-energy occupied MOs excluded from the correlation
    /// treatment; more than the occupied count is an error
    /// (`ferric_core::orbitals::active_occ`).
    pub frozen_core: usize,
    /// Maximum amplitude iterations; exhausting them returns
    /// `FerricError::Convergence`.
    pub max_iter: usize,
    /// Convergence threshold on the change in correlation energy between
    /// iterations (Hartree). The CCSD drivers (`ccsd`, `ccsd_closed_shell`)
    /// use `min(energy_conv, 1e-9)`; `ccd` ignores it and uses a fixed 1e-10;
    /// the LinLCCD drivers use it as given.
    pub energy_conv: f64,
    /// Not read by any driver in this crate: the drivers call DIIS on every
    /// iteration, and it extrapolates once two vectors are stored.
    pub diis_start: usize,
    /// Number of amplitude/error vectors kept in the DIIS ring (`0` is
    /// treated as `1`); see [`diis_history_elems`] for the memory it holds.
    pub diis_subspace: usize,
    /// Optional resident-bytes ceiling for the dense tensors a CC method
    /// materializes. `None` → resolved via
    /// [`ferric_core::memory::resolve_budget_bytes`].
    ///
    /// A field read by nobody on the `dlpno_*` path invites a production
    /// incident: the LNO-coupled path predicted a 0.055 GB
    /// working set and peaked at 7.3 GB. The predicted number was not wrong
    /// about what it described; it described the *compressed, pair-shaped*
    /// iteration (`HhFlopCount`, `virtual_retention`), which is genuinely tiny,
    /// while the allocator was serving the *dense canonical setup* that has to
    /// run before the first PNO exists. Nothing reconciled the two, so the only
    /// feedback was the OOM killer.
    ///
    /// It is read on every path that materializes a size-dependent dense
    /// tensor, via [`ferric_core::memory::plan::MemoryPlan`], which fails fast
    /// with a per-reservation breakdown naming the term that blew up:
    ///
    /// * `ccd`, `ccsd`, `ccsd_closed_shell`, `ccsd_t`, `ccsd_t_closed_shell`,
    ///   `linlccd`, `linlccd_u`, `linlccd_exact` — via `check_alloc`.
    /// * [`dlpno_linlccd::dlpno_linlccd_hh`] — the pair-block setup, then a
    ///   plan of the iteration on the PNO sizes the setup found.
    /// * [`dlpno_ccsd_kernel::PairOverlaps::build_within_budget`] — the
    ///   `O(nocc⁴·nvir²)` pair-pair overlap cache, the worst asymptotic here.
    /// * [`dlpno_ccsd_t_virtual::TripleTnoBasis::build_within_budget`] — the
    ///   pair-PNO and per-triple-TNO transform sets.
    pub memory_budget_bytes: Option<usize>,
    /// How closed-shell CCSD ([`ccsd_closed_shell`]) evaluates the
    /// particle-particle ladder. See [`CcsdLadder`]; the default is
    /// [`CcsdLadder::Auto`]. Read by `ccsd_closed_shell`, `ccd` and the `Full`
    /// pp ladder of closed-shell `linlccd`. UCCSD places its ladder by the
    /// memory plan alone and refuses another value; the spin-orbital solvers
    /// have no RI ladder.
    pub ladder: CcsdLadder,
    /// Explicit `a`-block width for the RI particle-particle ladder.
    ///
    /// `None` (the default) takes the widest block the memory plan still fits
    /// (see `ccsd_closed_shell::plan_ladder`). Set it only to pin a width — the
    /// tests use it to force narrow and deliberately RAGGED blocks (widths that
    /// do not divide `nv`) without having to starve the whole calculation's
    /// budget. It requires `ladder: CcsdLadder::Ri` (a pinned width on a route
    /// that may not use it would be a silently ignored knob), and a value of 0
    /// or one exceeding `nv` is a hard error rather than a clamp.
    pub ri_ladder_block: Option<usize>,
}

/// How closed-shell CCSD evaluates the particle-particle ladder
/// `Σ_cd W_abcd τ_ij^cd`.
///
/// Both routes compute the same number from the same RI tensors: the RI route
/// is an exact algebraic refactor of the dense `W_abcd`, not an approximation
/// (H2O/cc-pVDZ: `|ΔE|` and `max|Δt|` ≲ 3e-17, i.e. round-off). They differ
/// only in memory and time:
///
/// * [`Dense`](CcsdLadder::Dense) holds the pair-packed `(ac|bd)` block
///   (about half an `nv⁴`) for the whole run.
/// * [`Ri`](CcsdLadder::Ri) never holds it: the packed rows are rebuilt from
///   the 3-index blocks every iteration in blocks of the first virtual
///   ([`crate::ri_ladder`]), narrower when the budget requires. The rebuild
///   is `naux·nv⁴` flops per iteration, so it trades time for memory.
/// * [`Auto`](CcsdLadder::Auto) (the default) takes Dense whenever the packed
///   block fits the budget, and RI otherwise. In closed-shell CCSD the DIIS
///   history and the `ovvv` integrals leave memory first (scratch disk, or
///   `ovvv` rebuilt per panel): a sweep over `ovvv` moves `8·no·nv³` bytes
///   per iteration, which is far cheaper than rebuilding `(ac|bd)` when
///   `nv > 2 no`. With `storage = "memory"` nothing may leave memory, and
///   Dense is taken only if everything fits there.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CcsdLadder {
    /// Dense when its memory plan fits the budget, RI otherwise.
    #[default]
    Auto,
    /// Always the in-core `nv⁴` ladder.
    Dense,
    /// Always the integral-direct (RI) ladder.
    Ri,
}

impl CcsdLadder {
    /// Strict parser for the CLI/Python spelling: `"auto"`, `"dense"` or
    /// `"ri"`. Anything else is an error, never a silent default.
    pub fn parse_config_str(s: &str) -> Result<Self, ferric_core::FerricError> {
        match s {
            "auto" => Ok(Self::Auto),
            "dense" => Ok(Self::Dense),
            "ri" => Ok(Self::Ri),
            other => Err(ferric_core::FerricError::General(format!(
                "unknown CCSD ladder {other:?}: expected \"auto\", \"dense\" or \"ri\""
            ))),
        }
    }

    /// The config spelling, the inverse of [`CcsdLadder::parse_config_str`].
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Dense => "dense",
            Self::Ri => "ri",
        }
    }
}

impl Default for CcConfig {
    fn default() -> Self {
        Self {
            frozen_core: 0,
            max_iter: 50,
            energy_conv: 1e-8,
            diis_start: 5,
            diis_subspace: 6,
            memory_budget_bytes: None,
            ladder: CcsdLadder::Auto,
            ri_ladder_block: None,
        }
    }
}

impl CcConfig {
    /// Set the number of frozen core orbitals.
    pub fn with_frozen_core(mut self, n: usize) -> Self {
        self.frozen_core = n;
        self
    }
    /// Set the maximum number of CC iterations.
    pub fn with_max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }
    /// Set the energy convergence threshold (Ha).
    pub fn with_energy_conv(mut self, thresh: f64) -> Self {
        self.energy_conv = thresh;
        self
    }
    /// Set the memory budget in bytes.
    pub fn with_memory_budget_bytes(mut self, bytes: usize) -> Self {
        self.memory_budget_bytes = Some(bytes);
        self
    }
}

/// Converged coupled-cluster result: correlation energy and amplitudes.
#[derive(Debug, Clone)]
#[must_use]
pub struct CcResult {
    /// Correlation energy (Hartree), excluding the reference energy.
    pub correlation_energy: f64,
    /// Singles amplitudes indexed `(i, a)`; `None` for doubles-only methods
    /// (CCD, LinLCCD).
    pub t1: Option<Array2<f64>>,
    /// Doubles amplitudes indexed `(i, j, a, b)` over the active occupied and
    /// virtual orbitals: spin orbitals for `ccd`, `ccsd`, `linlccd_spin_orbital` and
    /// `linlccd_exact`, spatial orbitals for `ccsd_closed_shell` and `linlccd`; other drivers document their
    /// own layout.
    pub t2: Array4<f64>,
    /// The particle-particle ladder route closed-shell CCSD or `Full` closed-shell LinLCCD took (with
    /// [`CcsdLadder::Auto`] resolved). `None` for every other solver.
    pub ladder_route: Option<ccsd_closed_shell::LadderRoute>,
}

impl std::fmt::Display for CcResult {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let method = if self.t1.is_some() { "CCSD" } else { "CCD" };
        write!(
            f,
            "{} correlation: {:.10} Ha",
            method, self.correlation_energy
        )
    }
}
