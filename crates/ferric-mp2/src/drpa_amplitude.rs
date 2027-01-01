//! Amplitude-threshold direct RPA (drCCD Riccati) in the localized basis —
//! Rust port of `scripts/amplitude_rpa_proto.py`. The derivation is
//! `book/src/18-rpa/06-local-drpa.md` and `01-drpa-three-ways.md`. What the
//! anchors here rely on:
//!
//! 1. the drCCD Riccati root ≡ the plasmon-formula dRPA energy (exact
//!    symbolic scalar; 50-digit matrix identity) — so the canonical-plasmon
//!    anchor below tests the IMPLEMENTATION, never the formulation;
//! 2. the correlation energy is invariant under orthogonal rotations of the
//!    pair basis — the license for solving in the Boys-localized basis;
//! 3. dRPA is non-variational in the amplitudes: a solver error or a Fock
//!    inconsistency enters the energy at FIRST order, so the canonical
//!    reference is built on the exactly SEMICANONICALIZED recomputed Fock
//!    (the Python rig measured a 4e-7 Fock inconsistency producing a 1.7e-9
//!    anchor failure).
//!
//! The error of the MASK is second order in the dropped couplings: with the
//! adjoint `Λ` of the converged equation,
//! `E(ε) − E(0) = Σ_dropped Λ R(T_ε) + ⟨Λ, δBδ⟩`, a product of two small
//! factors plus a term quadratic in the amplitude error δ (book section
//! `local-drpa-error-identity`, `scripts/local_amplitude_mask_sympy.py`). To
//! lowest order it is a positive sum of squares, so the masked energy is
//! usually too high, but the sign is not guaranteed: a dropped coupling that
//! the ring terms nearly cancel can give a small negative error. In ε the error
//! grows faster than linearly, because the number of dropped couplings grows
//! too.
//!
//! Spin-adapted closed-shell drCCD: `B_iajb = 2 (ia|jb)`,
//! `R(T) = B + F(T) + BT + TB + TBT = 0` with `F` the same non-canonical
//! Fock superoperator as `lmp2_amplitude`'s linear MP2 operator, and
//! `E_c = ½ Σ B ∘ T`. The mask is the Eq-8-style threshold on |B| (B is
//! symmetric, so the pattern is swap-closed automatically). Solver: damped
//! fixed point `T ← T − R(T)/D` projected onto the pattern each iteration
//! (the Python rig measured masking to REMOVE ring coupling — iteration
//! counts fall as ε loosens).
//!
//! ASSEMBLY PATHS: `amplitude_drpa` assembles B via the global
//! (naux, no·nv) tensor (`assemble_ragged_direct` on a `LocalizedBasis`);
//! `amplitude_drpa_direct` assembles the SAME ragged B integral-direct
//! (`crate::lmp2_direct::assemble_ragged_direct_local`, scale = 2.0 — no
//! global B, no N⁵ whitening GEMM) and both feed the identical
//! `riccati_masked_solve`. `amplitude_drpa_dense` (the original V1
//! dense compound-space solver) is retained as the independent
//! cross-check. Nothing here carries a cost or scaling claim of its own —
//! the assembly is measured in `book/src/13-local-mp2/02-integral-direct.md`.
//! dRPA also has no same-spin exchange diagrams by FORMULATION — that is not a
//! property of the threshold. Closed-shell, library-only.

use ferric_scf::PreparedAux;
use ndarray::{s, Array2, Array4};

use ferric_core::basis::BasisSet;
use ferric_core::error::FerricError;
use ferric_core::memory::plan::{Lifetime, MemoryPlan};
use ferric_core::memory::pool::Reservation;
use ferric_core::mol::Molecule;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::result::ScfResult;
use ferric_solve::diis::Diis;

use crate::cutoff::{Cutoff, SWITCH_RATIO_DEFAULT, WEIGHT_FLOOR};
use crate::lmp2_amplitude::{
    assemble_basis, assemble_localized, assemble_ragged_direct_aux, checked_vvhv,
    localized_spaces_lambda, AmplitudeLmp2Config, LocalizedProblem, VvHv,
    FOCK_SCREEN_KAPPA_DEFAULT,
};
use crate::lmp2_direct::{assemble_ragged_direct_local_refusing, DirectConfig, DirectStats};
use crate::local_memory::local_storage_policy;
use crate::pair_product::{ordered_product, panel_bytes, worker_bytes};
use crate::ragged::{
    flatten_kept, fock_dressed, kept_fraction, larger, occupied_couplings, occupied_gate,
    occupied_kappa, ring_product, ring_product_planned, ring_worker_bytes, smooth_weights,
    unflatten_kept, PairBlock, PairRef, Ragged, RingPlan, RING_TRIPLE_BYTES,
};
use ferric_integrals::threeindex::coulomb_metric_2c;
use ferric_mo::metric::{metric_inverse_sqrt, metric_inverse_sqrt_workspace_elems};
use ferric_mo::mo_stream::{eri3_budget_bytes, eri3_mo_ov_blocked};
use ferric_tensors::store::residency::move_notice;
use ferric_tensors::store::{scratch, StoragePolicy, Tier, VecHistory};

/// Configuration for amplitude-threshold dRPA via localized Riccati fixed-point iteration.
#[derive(Debug, Clone)]
pub struct AmplitudeDrpaConfig {
    /// Threshold ε on |B_iajb| = |2(ia|jb)| in the localized basis; 0 keeps
    /// everything (the exactness-anchor limit).
    pub eps: f64,
    /// Width of the smooth cutoff ([`crate::cutoff`]): elements between `eps`
    /// and `eps / switch_ratio` are weighted down to 0, in the amplitudes and
    /// in the ring products. Default [`SWITCH_RATIO_DEFAULT`]; 1 is the sharp
    /// mask, whose energy jumps where an element crosses `eps`. Unused at
    /// `eps = 0`.
    pub switch_ratio: f64,
    /// The Fock-propagated screen of the local MP2
    /// ([`AmplitudeLmp2Config::fock_screen`]) at this κ, on by default: an element
    /// with a small integral and a large amplitude stays. `None` reads the
    /// integrals alone. No effect at ε = 0.
    pub fock_screen: Option<f64>,
    /// λ of the λ-Boys occupied orbitals, as in the local MP2
    /// ([`AmplitudeLmp2Config::lambda_boys`]) and with its default; 0 is plain
    /// Boys. No effect at ε = 0.
    pub lambda_boys: f64,
    /// [`AmplitudeLmp2Config::lambda_boys_solver`]. A run that misses its
    /// targets goes on with a warning ([`AmplitudeLmp2Config::family`]).
    pub lambda_boys_solver: ferric_mo::boys::LambdaBoysSolver,
    /// The localization of the occupied orbitals
    /// ([`AmplitudeLmp2Config::localization`]; default Boys).
    pub localization: ferric_mo::localize::OccupiedScheme,
    /// Number of lowest occupied orbitals excluded from correlation.
    pub frozen_core: usize,
    /// Fixed-point stopping tolerance on ‖R‖/‖B‖ (pattern-projected Riccati
    /// residual relative to the norm of B); see also `eps_rtol_factor`.
    pub fp_rtol: f64,
    /// Maximum fixed-point iterations; exceeding it is an error.
    pub fp_max_iter: usize,
    /// Memory budget (bytes) for the blocked 3-index MO transform, forwarded
    /// to the LMP2 assembly and the canonical reference; `None` auto-sizes.
    pub eri3_budget_bytes: Option<usize>,
    /// A ceiling on what the direct route's pair blocks and least solve may
    /// take, beside what the process pool has free: the caller's total budget
    /// when it may be smaller than the pool it joins. `None` leaves the pool.
    pub memory_ceiling_bytes: Option<usize>,
    /// Integral-free pair gate (see `lmp2_amplitude`); gated pairs are
    /// never assembled in the ragged path.
    pub pair_gate_cal: Option<f64>,
    /// Also compute the canonical plasmon-formula reference (a dense
    /// (no·nv)-dimensional eigensolve over a global B — the honesty
    /// printout). OPT-IN, default false; off, `e_corr_plasmon_canonical` is
    /// NaN and the eigensolve never runs. Turn it on for validation and for
    /// the ε = 0 exactness anchors. Mirrors
    /// `AmplitudeLmp2Config::compute_reference`.
    pub compute_reference: bool,
    /// Pulay/DIIS acceleration of the damped fixed point. `None` (default)
    /// keeps the plain damped iteration byte-identical to the pre-DIIS
    /// code path (needed by `masked_sweep_is_one_sided_and_iterations_shrink`,
    /// a behavioral claim about the UNACCELERATED solver). `Some(subspace)`
    /// turns DIIS on with the given max subspace size (CCSD/CCD/LinLCCD in
    /// this repo all default to 6). Error vector = the iterate increment
    /// `T_new - T_prev` (matches `ferric-cc`'s ccsd.rs/ccd.rs/linlccd*.rs
    /// convention exactly) — cheaper than re-deriving the projected
    /// residual R as a second error-vector choice, and DIIS is agnostic to
    /// the two being proportional near convergence (both -> 0 with the
    /// fixed point).
    pub diis: Option<usize>,
    /// ε-linked stopping tolerance: effective rtol = max(fp_rtol,
    /// eps_rtol_factor * eps / switch_ratio), the lower edge of the cutoff
    /// ([`Cutoff::floor`]). `None` (default) is always fp_rtol. At eps = 0 the
    /// linked part is 0 whatever the factor,
    /// so the eps=0 exactness anchors are unaffected either way). `Some(c)`
    /// activates the link. The front ends' value is
    /// [`ACCELERATED_EPS_RTOL_FACTOR`]; `eps_linked_rtol_is_subdominant_to_truncation`
    /// (`tests/drpa_amplitude.rs`) holds the added error to 10% of the
    /// truncation error.
    pub eps_rtol_factor: Option<f64>,
}

/// DIIS subspace of [`AmplitudeDrpaConfig::accelerated`].
pub const ACCELERATED_DIIS_SUBSPACE: usize = 8;
/// `eps_rtol_factor` of [`AmplitudeDrpaConfig::accelerated`].
pub const ACCELERATED_EPS_RTOL_FACTOR: f64 = 0.003;

impl AmplitudeDrpaConfig {
    /// The solver settings of the front ends: DIIS over
    /// [`ACCELERATED_DIIS_SUBSPACE`] vectors, and a stopping tolerance tied to
    /// `eps` by [`ACCELERATED_EPS_RTOL_FACTOR`]. Every other field is at its
    /// default, whose solver is the plain damped iteration.
    pub fn accelerated() -> Self {
        Self {
            diis: Some(ACCELERATED_DIIS_SUBSPACE),
            eps_rtol_factor: Some(ACCELERATED_EPS_RTOL_FACTOR),
            ..Self::default()
        }
    }

    /// The settings beside ε that define the energy.
    pub fn maps(&self) -> crate::certificate::LocalMaps {
        crate::certificate::LocalMaps {
            switch_ratio: self.switch_ratio,
            fock_screen: self.fock_screen,
            lambda_boys: self.lambda_boys,
        }
    }

    /// The localized-basis assembly configuration of this dRPA run
    /// ([`AmplitudeLmp2Config::family`]: the maps, `eps`, `frozen_core` and the
    /// 3-index budget from this config, every other field at its default). The one
    /// derivation every dRPA entry point and
    /// [`crate::local_operators::LocalOperatorSession`] share. Its
    /// [`AmplitudeLmp2Config::cutoff`] is this run's.
    pub fn assembly_config(&self) -> AmplitudeLmp2Config {
        let spec = (self.lambda_boys, self.lambda_boys_solver);
        let maps = (self.eps, self.fock_screen, spec);
        AmplitudeLmp2Config {
            switch_ratio: self.switch_ratio,
            localization: self.localization,
            ..AmplitudeLmp2Config::family(maps, self.frozen_core, self.eri3_budget_bytes)
        }
    }
}

impl Default for AmplitudeDrpaConfig {
    fn default() -> Self {
        Self {
            eps: 1e-4,
            switch_ratio: SWITCH_RATIO_DEFAULT,
            fock_screen: Some(FOCK_SCREEN_KAPPA_DEFAULT),
            lambda_boys: ferric_mo::boys::LAMBDA_BOYS_DEFAULT,
            lambda_boys_solver: ferric_mo::boys::LAMBDA_BOYS_SOLVER,
            localization: Default::default(),
            frozen_core: 0,
            fp_rtol: 1e-12,
            fp_max_iter: 500,
            eri3_budget_bytes: None,
            memory_ceiling_bytes: None,
            pair_gate_cal: None,
            compute_reference: false,
            diis: None,
            eps_rtol_factor: None,
        }
    }
}

/// Effective fixed-point rtol: `max(fp_rtol, eps_rtol_factor * eps / switch_ratio)`
/// when `eps_rtol_factor` is set, else exactly `fp_rtol`. The solver error must stay
/// small beside the truncation error, and that is set by the lower edge of the
/// cutoff ([`Cutoff::floor`]).
/// `eps = 0` always reduces to `fp_rtol` regardless of the factor, so the
/// eps=0 exactness anchors stay meaningful under either setting.
fn effective_fp_rtol(cfg: &AmplitudeDrpaConfig) -> f64 {
    match cfg.eps_rtol_factor {
        Some(c) => cfg.fp_rtol.max(c * cfg.assembly_config().cutoff().floor()),
        None => cfg.fp_rtol,
    }
}

/// Result of an amplitude-threshold dRPA calculation.
#[derive(Debug, Clone)]
#[must_use]
pub struct AmplitudeDrpaResult {
    /// dRPA correlation energy ½ Σ B∘T over the kept pattern (Hartree).
    pub e_corr: f64,
    /// Reference SCF energy plus `e_corr` (Hartree).
    pub e_total: f64,
    /// Canonical plasmon-formula dRPA on the exactly semicanonicalized
    /// recomputed Fock — the independent-construction reference (eigenvalue
    /// problem vs localized Riccati fixed point; shares only the RI
    /// integrals and the Fock operator). NaN unless `compute_reference` was
    /// set (the default is off).
    pub e_corr_plasmon_canonical: f64,
    /// Kept fraction of the `(no·nv)²` amplitude entries after the ε mask.
    pub keep_fraction: f64,
    /// Fraction of the `no²` occupied pairs `(i,j)` retained in the amplitude
    /// pattern.
    pub pair_fraction: f64,
    /// Fixed-point iterations performed.
    pub iterations: usize,
    /// Final ‖R‖/‖B‖ of the Riccati residual (in the ragged path with DIIS,
    /// re-measured on the returned amplitudes).
    pub relres: f64,
    /// Always `true` on `Ok`: a run that misses `fp_rtol` returns an error.
    pub converged: bool,
    /// Where the DIIS history was: in memory, or on scratch disk where the memory
    /// budget did not hold it (the same energy, bit for bit). `None` without DIIS.
    pub diis_tier: Option<Tier>,
    /// What the localization did; its
    /// [`warnings`](ferric_mo::boys::LambdaBoysReport::warnings) belong in the
    /// certificate ([`crate::certificate::with_localization`]).
    pub lambda_boys: ferric_mo::boys::LambdaBoysReport,
}

impl std::fmt::Display for AmplitudeDrpaResult {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Amplitude-dRPA total: {:.10} Ha (corr: {:.10}, keep: {:.1}%, {} iters)",
            self.e_total,
            self.e_corr,
            self.keep_fraction * 100.0,
            self.iterations
        )
    }
}

/// Fock superoperator F(T) in the compound (ia),(jb) representation:
/// F(T)_iajb = Σ_c f_vv[a,c] T_icjb + T_iajc f_vv[c,b]
///           − Σ_k f_oo[i,k] T_kajb − T_iakb f_oo[k,j].
fn fock_super(t4: &Array4<f64>, f_oo: &Array2<f64>, f_vv: &Array2<f64>) -> Array4<f64> {
    let (no, nv, _, _) = t4.dim();
    let mut r = Array4::<f64>::zeros((no, nv, no, nv));
    for i in 0..no {
        for j in 0..no {
            let blk = t4.slice(s![i, .., j, ..]);
            let mut acc = f_vv.dot(&blk);
            acc += &blk.dot(f_vv);
            r.slice_mut(s![i, .., j, ..]).assign(&acc);
        }
    }
    for i in 0..no {
        for j in 0..no {
            // occupied couplings gather whole (k,·) blocks
            let mut acc = Array2::<f64>::zeros((nv, nv));
            for k in 0..no {
                let fik = f_oo[(i, k)];
                if fik != 0.0 {
                    acc.scaled_add(-fik, &t4.slice(s![k, .., j, ..]));
                }
                let fkj = f_oo[(k, j)];
                if fkj != 0.0 {
                    acc.scaled_add(-fkj, &t4.slice(s![i, .., k, ..]));
                }
            }
            let mut out = r.slice_mut(s![i, .., j, ..]);
            out += &acc;
        }
    }
    r
}

fn to4(m: &Array2<f64>, no: usize, nv: usize) -> Array4<f64> {
    m.clone()
        .into_shape_with_order((no, nv, no, nv))
        .expect("compound reshape")
}

fn to2(m: &Array4<f64>) -> Array2<f64> {
    let (no, nv, _, _) = m.dim();
    m.clone()
        .into_shape_with_order((no * nv, no * nv))
        .expect("compound reshape")
}

/// Kept elements of the vectors of the solve, one block per ordered pair.
fn n_kept(rg: &Ragged) -> usize {
    let both = rg.pairs.iter().enumerate();
    both.map(|(p, pb)| rg.orders(p) * pb.n_kept()).sum()
}

/// [`amplitude_drpa`] on the system `aux` was prepared on (see [`PreparedAux`]):
/// `rhf` is checked against that system first
/// ([`PreparedAux::check_reference`]).
/// The reference must be a closed-shell restricted (RHF / RKS) result
/// ([`PreparedAux::check_restricted_reference`]).
pub fn amplitude_drpa_on(
    aux: &PreparedAux<'_>,
    rhf: &ScfResult,
    cfg: &AmplitudeDrpaConfig,
) -> Result<AmplitudeDrpaResult, FerricError> {
    let sys = aux.system();
    aux.check_restricted_reference(rhf)?;
    amplitude_drpa(
        sys.mol(),
        sys.basis(),
        sys.basis_set(),
        aux.basis(),
        sys.op(),
        rhf,
        cfg,
    )
}

/// Amplitude-threshold dRPA with the VV-HV space built internally.
pub fn amplitude_drpa(
    mol: &Molecule,
    obs: &PreparedBasis,
    obs_bs: &BasisSet,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    cfg: &AmplitudeDrpaConfig,
) -> Result<AmplitudeDrpaResult, FerricError> {
    drpa_memory_check((mol, dfbs, rhf), cfg, cfg.eps)?;
    let (vvhv, _) = checked_vvhv(mol, obs, obs_bs, rhf, "drpa_amplitude")?;
    amplitude_drpa_with_virtuals(mol, obs, dfbs, op, rhf, cfg, &vvhv)
}

/// The early memory check of a local dRPA run whose smallest ε is `eps`
/// ([`crate::local_memory::local_memory_check`] with [`LocalDrpaMemory`]),
/// before the VV-HV space, the localization and any integral.
fn drpa_memory_check(
    (mol, dfbs, rhf): (&Molecule, &PreparedBasis, &ScfResult),
    cfg: &AmplitudeDrpaConfig,
    eps: f64,
) -> Result<(), FerricError> {
    use crate::local_memory::{local_memory_check, LocalShapes};
    let s = LocalShapes::of_reference(mol, rhf, dfbs.nbasis(), cfg.frozen_core)?;
    let model = LocalDrpaMemory {
        eps,
        diis: cfg.diis,
        direct: None,
    };
    local_memory_check("amplitude dRPA", &model, &s, cfg.eri3_budget_bytes).map(drop)
}

/// The smallest ε of a scan (its largest pattern); `fallback` for an empty
/// list.
fn smallest_eps(eps_list: &[f64], fallback: f64) -> f64 {
    eps_list
        .iter()
        .copied()
        .reduce(f64::min)
        .unwrap_or(fallback)
}

/// Mutation-test / caller-supplied-virtuals entry point — RAGGED path
/// (direct assembly, no dense (no·nv)² object).
pub fn amplitude_drpa_with_virtuals(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    cfg: &AmplitudeDrpaConfig,
    vvhv: &VvHv,
) -> Result<AmplitudeDrpaResult, FerricError> {
    let lb = assemble_basis(mol, obs, dfbs, op, rhf, &cfg.assembly_config(), vvhv)?;
    amplitude_drpa_from_basis(mol, obs, dfbs, op, rhf, cfg, &lb)
}

/// Amplitude-threshold dRPA over a LIST of eps values, reusing ONE
/// `LocalizedBasis` (RHF + Boys localization + VV-HV + Fock blocks +
/// unwhitened RI B — everything eps-INDEPENDENT) across every point. The
/// eps-dependent ragged assembly + fixed-point solve still run once per
/// eps. Byte-identical per-point results vs calling
/// [`amplitude_drpa_with_virtuals`] at each eps separately (both funnel
/// through `amplitude_drpa_from_basis` on the same `LocalizedBasis`);
/// the only difference is the prefix (RHF/localization/VV-HV/assemble_basis)
/// is paid once instead of once per eps.
#[allow(clippy::too_many_arguments)]
pub fn amplitude_drpa_scan(
    mol: &Molecule,
    obs: &PreparedBasis,
    obs_bs: &BasisSet,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    base_cfg: &AmplitudeDrpaConfig,
    eps_list: &[f64],
) -> Result<Vec<AmplitudeDrpaResult>, FerricError> {
    drpa_memory_check(
        (mol, dfbs, rhf),
        base_cfg,
        smallest_eps(eps_list, base_cfg.eps),
    )?;
    let (vvhv, _) = checked_vvhv(mol, obs, obs_bs, rhf, "drpa_amplitude")?;
    // assemble_basis takes no `eps` — it is exactly the eps-independent
    // prefix (RHF is already solved by the caller; this pays localization +
    // Fock blocks + unwhitened RI B once). Built with eps=0 in the local
    // AmplitudeLmp2Config since that struct's `eps` field is unused by
    // assemble_basis itself (see its body: eps never appears).
    let lb = assemble_basis(mol, obs, dfbs, op, rhf, &base_cfg.assembly_config(), &vvhv)?;
    let mut out = Vec::with_capacity(eps_list.len());
    for &eps in eps_list {
        let cfg = AmplitudeDrpaConfig {
            eps,
            ..base_cfg.clone()
        };
        out.push(amplitude_drpa_from_basis(
            mol, obs, dfbs, op, rhf, &cfg, &lb,
        )?);
    }
    Ok(out)
}

/// [`amplitude_drpa_scan_timed`] on the system `aux` was prepared on (see [`PreparedAux`]):
/// `rhf` is checked against that system first
/// ([`PreparedAux::check_reference`]).
/// The reference must be a closed-shell restricted (RHF / RKS) result
/// ([`PreparedAux::check_restricted_reference`]).
pub fn amplitude_drpa_scan_timed_on(
    aux: &PreparedAux<'_>,
    rhf: &ScfResult,
    base_cfg: &AmplitudeDrpaConfig,
    eps_list: &[f64],
) -> Result<(Vec<AmplitudeDrpaResult>, f64, Vec<f64>), FerricError> {
    let sys = aux.system();
    aux.check_restricted_reference(rhf)?;
    amplitude_drpa_scan_timed(
        sys.mol(),
        sys.basis(),
        sys.basis_set(),
        aux.basis(),
        sys.op(),
        rhf,
        base_cfg,
        eps_list,
    )
}

/// [`amplitude_drpa_scan`] with wall-clock instrumentation: also returns
/// the shared eps-INDEPENDENT prefix wall time (VV-HV + `assemble_basis`;
/// NOT including the caller's own RHF solve, which happens before this
/// function is called) and one wall time per eps point (ragged assembly +
/// solve only). Same per-point `AmplitudeDrpaResult`s as
/// `amplitude_drpa_scan` — this wrapper adds timing, nothing else.
#[allow(clippy::too_many_arguments)]
pub fn amplitude_drpa_scan_timed(
    mol: &Molecule,
    obs: &PreparedBasis,
    obs_bs: &BasisSet,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    base_cfg: &AmplitudeDrpaConfig,
    eps_list: &[f64],
) -> Result<(Vec<AmplitudeDrpaResult>, f64, Vec<f64>), FerricError> {
    use std::time::Instant;
    drpa_memory_check(
        (mol, dfbs, rhf),
        base_cfg,
        smallest_eps(eps_list, base_cfg.eps),
    )?;
    let t_prefix = Instant::now();
    let (vvhv, _) = checked_vvhv(mol, obs, obs_bs, rhf, "drpa_amplitude")?;
    let lb = assemble_basis(mol, obs, dfbs, op, rhf, &base_cfg.assembly_config(), &vvhv)?;
    let prefix_wall_s = t_prefix.elapsed().as_secs_f64();
    let mut out = Vec::with_capacity(eps_list.len());
    let mut walls = Vec::with_capacity(eps_list.len());
    for &eps in eps_list {
        let cfg = AmplitudeDrpaConfig {
            eps,
            ..base_cfg.clone()
        };
        let t0 = Instant::now();
        let r = amplitude_drpa_from_basis(mol, obs, dfbs, op, rhf, &cfg, &lb)?;
        walls.push(t0.elapsed().as_secs_f64());
        out.push(r);
    }
    Ok((out, prefix_wall_s, walls))
}

/// Eps-dependent stage shared by [`amplitude_drpa_with_virtuals`] and
/// [`amplitude_drpa_scan`]: ragged assembly of B = 2(ia|jb) at `cfg.eps` +
/// the (possibly DIIS/eps-rtol-accelerated) Riccati fixed-point solve, from
/// an already-assembled [`LocalizedBasis`](crate::lmp2_amplitude::LocalizedBasis).
fn amplitude_drpa_from_basis(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    cfg: &AmplitudeDrpaConfig,
    lb: &crate::lmp2_amplitude::LocalizedBasis,
) -> Result<AmplitudeDrpaResult, FerricError> {
    amplitude_drpa_on_basis((mol, obs, dfbs), op, rhf, cfg, lb, false).map(|(r, _)| r)
}

/// [`amplitude_drpa_scan`]'s per-ε stage on a caller-built
/// [`LocalizedBasis`](crate::lmp2_amplitude::LocalizedBasis) for `op` (see
/// [`crate::lmp2_amplitude::assemble_basis_on_spaces`]), optionally with the
/// masked second-order energy of the same ring problem.
///
/// With `second_order`, also returns `½ Σ B ∘ T⁽¹⁾` where `T⁽¹⁾` solves the
/// ring-free equation `F(T) + B = 0` on the SAME ragged `B` and ε pattern as
/// the Riccati solve: the second-order term of this dRPA under the mask
/// (`2·E_OS` at ε = 0, where the pattern keeps everything). A method that
/// subtracts the dRPA's own second-order term (`ΔdRPA = E_dRPA − dMP2`, the
/// range-separated MP2+RPA) must subtract THIS number, not the canonical one:
/// only with the same pattern in both does the masked second-order loss
/// cancel and `Δ` carry just the higher-order rings.
pub fn amplitude_drpa_on_basis(
    (mol, obs, dfbs): (&Molecule, &PreparedBasis, &PreparedBasis),
    op: Operator,
    rhf: &ScfResult,
    cfg: &AmplitudeDrpaConfig,
    lb: &crate::lmp2_amplitude::LocalizedBasis,
    second_order: bool,
) -> Result<(AmplitudeDrpaResult, Option<f64>), FerricError> {
    let cut = cfg.assembly_config().cutoff();
    cut.validate("amplitude dRPA")?;
    // B = 2 (ia|jb), assembled directly onto ragged blocks (scale = 2.0;
    // the eps mask therefore acts on |B| exactly as the dense V1 did)
    let (gate, screen) = (cfg.pair_gate_cal, cfg.fock_screen);
    let (rg, ..) =
        assemble_ragged_direct_aux(mol, dfbs, op, lb, cut, 2.0, gate, None, None, screen)?;
    let solve = riccati_masked_solve(&rg, &lb.f_oo, cfg, true)?;
    let e_corr = solve.e_corr;
    let e_second = if second_order {
        Some(riccati_masked_solve(&rg, &lb.f_oo, cfg, false)?.e_corr)
    } else {
        None
    };
    let e_ref = if cfg.compute_reference {
        canonical_plasmon_drpa(mol, obs, dfbs, op, rhf, cfg)?
    } else {
        f64::NAN
    };
    let keep_fraction = kept_fraction(&rg, lb.no, lb.nv);
    Ok((
        AmplitudeDrpaResult {
            e_corr,
            e_total: rhf.energy + e_corr,
            e_corr_plasmon_canonical: e_ref,
            keep_fraction,
            pair_fraction: rg.ordered().len() as f64 / (lb.no * lb.no) as f64,
            iterations: solve.iterations,
            relres: solve.relres,
            converged: true,
            diis_tier: solve.diis_tier,
            lambda_boys: lb.lambda_boys,
        },
        e_second,
    ))
}

/// Amplitude sets (one block per ordered pair) the Riccati solve holds at its
/// peak beside the ring factor and the DIIS history. In the residual: `t`, the
/// residual, the intermediate `B + BT` and a ring product. In a DIIS step: the
/// iterate and its error, each as one column, and at most two vectors' worth of
/// buffers of the history. Read off [`riccati_masked_solve`]; keep the two in
/// step.
const RICCATI_WORK_COPIES: usize = 4;

/// Bytes an assembled ragged pair space holds: per pair, the f64 it
/// holds ([`PairBlock::held_elems`](crate::ragged::PairBlock::held_elems)), the pattern
/// (one byte per entry) and the four index vectors.
pub fn ragged_bytes(rg: &Ragged) -> usize {
    rg.pairs
        .iter()
        .map(|pb| {
            8 * pb.held_elems()
                + pb.pat.len()
                + 8 * (pb.da.len() + pb.db.len() + pb.pos_da.len() + pb.pos_db.len())
        })
        .sum()
}

/// What the memory of a Riccati solve follows from.
struct RiccatiSize {
    /// Elements of an amplitude set, over both orders of every pair.
    elems: usize,
    /// Those the pattern keeps: a vector of the DIIS history.
    kept: usize,
    /// Its blocks.
    blocks: usize,
    /// One worker of a product and the list of ordered pairs.
    worker: usize,
    /// The ring-product plan ([`RingPlan::bytes_for`]).
    plan: usize,
    /// The level shifts ([`Ragged::shift_bytes`]).
    shift: usize,
}

impl RiccatiSize {
    fn of(rg: &Ragged) -> Self {
        let both = rg.pairs.iter().enumerate();
        let ring = ring_worker_bytes(rg.widest(), rg.occupied().count());
        Self {
            elems: both.map(|(p, pb)| rg.orders(p) * pb.j_blk.len()).sum(),
            kept: n_kept(rg),
            blocks: rg.ordered().len(),
            worker: ring.max(worker_bytes(rg)) + order_bytes(rg.pairs.len()),
            plan: RingPlan::bytes_for(rg),
            shift: rg.shift_bytes(),
        }
    }

    /// At ε = 0 without distance maps, where every pair holds all virtuals and
    /// no level shift exists.
    fn exact(no: usize, nv: usize) -> Self {
        let blocks = no.saturating_mul(no);
        let idx = std::mem::size_of::<(usize, usize)>();
        let panel = nv.saturating_mul(nv).saturating_mul(8);
        let triple = panel.saturating_add(3 * nv * idx + RING_TRIPLE_BYTES);
        let elems = blocks.saturating_mul(nv).saturating_mul(nv);
        Self {
            elems,
            kept: elems,
            blocks,
            worker: ring_worker_bytes(nv, no).max(panel_bytes(nv, no, nv))
                + order_bytes(no * (no + 1) / 2),
            plan: blocks.saturating_mul(no).saturating_mul(triple),
            shift: 0,
        }
    }

    /// `sets` amplitude sets, a worker and the level shifts.
    fn beside_ring(&self, sets: usize) -> usize {
        let headers = self.blocks * std::mem::size_of::<Array2<f64>>();
        let set = self.elems.saturating_mul(8).saturating_add(headers);
        set.saturating_mul(sets)
            .saturating_add(self.worker)
            .saturating_add(self.shift)
    }

    /// With the ring plan.
    fn planned(&self) -> usize {
        self.beside_ring(RICCATI_WORK_COPIES)
            .saturating_add(self.plan)
    }

    /// Without it: `B` with its weights is one more set.
    fn gathered(&self) -> usize {
        self.beside_ring(RICCATI_WORK_COPIES + 1)
    }

    /// Without the plan where that is less.
    fn least(&self) -> usize {
        self.planned().min(self.gathered())
    }

    /// The values and errors of a DIIS history of `diis` steps at `tier`, kept
    /// elements only, beyond the two vectors of buffers [`RICCATI_WORK_COPIES`] has: a stored chunk is
    /// up to 8 elements longer than its part of a vector.
    fn history(&self, diis: Option<usize>, tier: Tier) -> usize {
        diis.map_or(0, |s| match tier {
            Tier::Memory => VecHistory::capacity_elems(s, self.kept).saturating_mul(2 * 8),
            _ => 8 * VecHistory::buffer_elems(self.kept).saturating_sub(2 * self.elems),
        })
    }

    /// Where the DIIS history of a solve goes: in memory when `budget_bytes` holds
    /// it beside the least of the solve, else on scratch disk if that has room;
    /// or as `[memory] storage` says. Follows from the shapes and the budget. A
    /// move is printed, and so is a history that stays in memory because the disk
    /// named has no room. The flag says that neither has room: the history stays
    /// in memory, over the budget.
    fn place_history(
        &self,
        diis: Option<usize>,
        budget_bytes: usize,
    ) -> Result<(Option<Tier>, bool), FerricError> {
        let Some(s) = diis else {
            return Ok((None, false));
        };
        let whole = self.history(diis, Tier::Memory);
        let room = || {
            let free = scratch::free_bytes(&scratch::scratch_dir());
            free.is_none_or(|free| scratch::disk_fits(whole as u64, free))
        };
        let fits = self.least().saturating_add(whole) <= budget_bytes;
        let (tier, over) = match local_storage_policy()? {
            StoragePolicy::Memory => (Tier::Memory, false),
            StoragePolicy::Disk | StoragePolicy::Recompute if room() => (Tier::Disk, false),
            StoragePolicy::Disk | StoragePolicy::Recompute if fits => {
                eprintln!(
                    "local dRPA: the {DIIS_LABEL} stays in memory, because {} has no room for its \
                     {:.3} GB",
                    scratch::scratch_dir().display(),
                    whole as f64 / 1e9
                );
                (Tier::Memory, false)
            }
            StoragePolicy::Disk | StoragePolicy::Recompute => (Tier::Memory, true),
            StoragePolicy::Auto if fits => (Tier::Memory, false),
            StoragePolicy::Auto if room() => {
                let want = VecHistory::want(DIIS_LABEL, s, self.kept, 2);
                move_notice("local dRPA", &want, Tier::Disk);
                (Tier::Disk, false)
            }
            StoragePolicy::Auto => (Tier::Memory, true),
        };
        Ok((Some(tier), over))
    }
}

/// The DIIS history of the solve in its messages.
const DIIS_LABEL: &str = "DIIS history (kept amplitudes and errors)";

/// Where the smallest solve has its DIIS history: on scratch disk, unless
/// `[memory] storage` keeps everything in memory.
fn least_history_tier() -> Tier {
    match local_storage_policy() {
        Ok(StoragePolicy::Memory) => Tier::Memory,
        _ => Tier::Disk,
    }
}

/// Bytes of the ordered pairs of `pairs` stored ones, as a ring product lists
/// them: a [`PairRef`] and a map entry for each (a hash
/// table has up to 16/7 slots an entry).
fn order_bytes(pairs: usize) -> usize {
    let entry = std::mem::size_of::<((usize, usize), usize)>() + 1;
    2 * pairs * (std::mem::size_of::<PairRef>() + 3 * entry)
}

/// Bytes the masked Riccati solve allocates on top of the assembled `rg` when
/// its ring plan and its DIIS history are in memory: `RICCATI_WORK_COPIES`
/// amplitude sets, the level shifts of a smooth cutoff, one worker of a product, the DIIS history at
/// subspace `diis`, and the ring-product plan ([`RingPlan::bytes_for`]). A pool
/// that does not hold the plan gives [`riccati_least_bytes`].
///
/// The plan dominates when the pattern is full: at ε = 0 it is `no` times
/// the size of B.
pub fn riccati_solve_bytes(rg: &Ragged, diis: Option<usize>) -> usize {
    let size = RiccatiSize::of(rg);
    size.planned()
        .saturating_add(size.history(diis, Tier::Memory))
}

/// The least the solve charges and is refused over: the smaller of
/// [`riccati_solve_bytes`] and the solve without a ring plan, whose ring
/// products gather the panels of their constant factor in every iteration from
/// one more amplitude set. The DIIS history is on scratch disk, unless
/// `[memory] storage` keeps it in memory. The energy has the same bits.
pub fn riccati_least_bytes(rg: &Ragged, diis: Option<usize>) -> usize {
    let size = RiccatiSize::of(rg);
    size.least()
        .saturating_add(size.history(diis, least_history_tier()))
}

/// The constant first factor `w∘B` of the ring product `(w∘B) T`.
enum RingFactor {
    /// Its panels, gathered once.
    Planned {
        plan: RingPlan,
        _charge: Option<Reservation>,
    },
    /// Itself: the panels are gathered in every product.
    Gathered(Vec<Array2<f64>>),
}

impl RingFactor {
    /// Planned if the solve's own charge holds the plan (`charged`), or the
    /// pool does beside that charge.
    fn new(rg: &Ragged, x: Vec<Array2<f64>>, charged: bool) -> Self {
        if charged {
            return Self::Planned {
                plan: RingPlan::new(rg, &x),
                _charge: None,
            };
        }
        let bytes = RingPlan::bytes_for(rg);
        match ferric_core::memory::pool::try_reserve_global("dRPA ring-product plan", bytes) {
            Some(charge) => Self::Planned {
                plan: RingPlan::new(rg, &x),
                _charge: Some(charge),
            },
            None => {
                eprintln!(
                    "[ferric] local dRPA: the ring-product plan ({:.2} GB) does not fit the \
                     memory budget; its panels are gathered in every iteration (same energy)",
                    bytes as f64 / 1e9
                );
                Self::Gathered(x)
            }
        }
    }

    /// `(w∘B) t`.
    fn product(&self, rg: &Ragged, t: &[Array2<f64>]) -> Vec<Array2<f64>> {
        match self {
            Self::Planned { plan, .. } => ring_product_planned(plan, t),
            Self::Gathered(x) => ring_product(rg, x, t),
        }
    }
}

/// Peak bytes of EXACT dRPA through this solver — ε = 0, no pair gate — for
/// `no` active occupied and `nv` virtual orbitals, before anything is
/// assembled: the closed form of [`ragged_bytes`] + [`riccati_solve_bytes`]
/// when every pair holds the full virtual space (pinned against the counted
/// sizes by `tests/drpa_exact_memory.rs`). The pair space holds one block a
/// pair, the vectors of the solve one for each order.
///
/// Excludes the 3-index RI tensors of the localized basis, which are
/// `naux·no·nv` (a factor `no·nv/naux` smaller than one ragged set) and are
/// charged by their own path. The early check of a local run
/// ([`LocalDrpaMemory`] in [`crate::local_memory::local_memory_check`])
/// charges the least of the solve ([`exact_riccati_least_bytes`]) instead.
pub fn exact_drpa_peak_bytes(no: usize, nv: usize, diis: Option<usize>) -> usize {
    crate::local_memory::exact_ragged_bytes(no, nv)
        .saturating_add(exact_riccati_work_bytes(no, nv, diis))
}

/// The part of [`exact_drpa_peak_bytes`] the Riccati solve allocates on top
/// of the assembled ε = 0 pair space
/// ([`crate::local_memory::exact_ragged_bytes`]): the working sets, the DIIS
/// history at subspace `diis` and the ring-product plan.
pub fn exact_riccati_work_bytes(no: usize, nv: usize, diis: Option<usize>) -> usize {
    let size = RiccatiSize::exact(no, nv);
    size.planned()
        .saturating_add(size.history(diis, Tier::Memory))
}

/// The closed form of [`riccati_least_bytes`] at ε = 0.
pub fn exact_riccati_least_bytes(no: usize, nv: usize, diis: Option<usize>) -> usize {
    let size = RiccatiSize::exact(no, nv);
    size.least()
        .saturating_add(size.history(diis, least_history_tier()))
}

/// The local dRPA's part of the early memory check
/// ([`crate::local_memory::local_memory_check`]): on the global RI factor; at
/// ε = 0 the least the Riccati solve needs ([`exact_riccati_least_bytes`]:
/// without its ring plan) beside the full pair space the shared check charges. At ε > 0 they scale with the pattern and are charged by
/// the solve itself, so the smallest tier adds nothing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LocalDrpaMemory {
    /// The smallest ε of the run.
    pub eps: f64,
    /// The DIIS subspace of the Riccati solve.
    pub diis: Option<usize>,
    /// `None`: the in-core route, on the global RI factor. `Some(full)`: the
    /// integral-direct route, which builds neither that factor nor the metric;
    /// `full` when its maps keep every element at ε = 0 (no virtual radius, no
    /// pair gate).
    pub direct: Option<bool>,
}

impl LocalDrpaMemory {
    /// Whether the shapes give the pattern: ε = 0 with nothing truncated.
    fn full_pattern(&self) -> bool {
        self.eps == 0.0 && self.direct != Some(false)
    }
}

impl crate::local_memory::LocalMemoryModel for LocalDrpaMemory {
    fn route(&self) -> crate::local_memory::LocalRoute {
        use crate::local_memory::LocalRoute;
        match self.direct {
            None => LocalRoute::GlobalFactor,
            Some(_) => LocalRoute::OwnIntegrals,
        }
    }

    fn eps(&self) -> f64 {
        self.eps
    }

    fn reserve_minimum(
        &self,
        s: &crate::local_memory::LocalShapes,
        plan: &mut ferric_core::memory::plan::MemoryPlan,
    ) -> String {
        if !self.full_pattern() {
            return "pattern-sized Riccati solve (charged by the solve)".into();
        }
        if self.direct.is_some() {
            crate::local_memory::reserve_own_full_pattern(plan, s);
        }
        plan.reserve_sized(
            "exact Riccati working sets and DIIS history",
            exact_riccati_least_bytes(s.no, s.nv, self.diis),
            1,
            ferric_core::memory::plan::Lifetime::Transient,
            1,
        );
        "exact (eps = 0) Riccati solve".into()
    }
}

/// The Riccati residual at `t`, projected on the pattern: `F(T) + B + BT +
/// T*(B + BT)`, two ring products instead of three (exact by linearity of the
/// contraction in its second operand; fp summation order shifts within anchor
/// bars). Without a ring factor (the ring-free second-order solve) it is `F(T) + B`.
/// Under a smooth cutoff `F` carries its level shift, and what the ring
/// products read, the `B` of the plan and the intermediate `B + BT`, is
/// multiplied by the weights, so nothing enters the pattern with a step.
fn residual(
    rg: &Ragged,
    fock_product: &impl Fn(&[Array2<f64>], &mut u64) -> Vec<Array2<f64>>,
    ring: &Option<RingFactor>,
    t: &[Array2<f64>],
    smooth: bool,
    flops: &mut u64,
) -> Vec<Array2<f64>> {
    let mut r = fock_product(t, flops);
    let mut u = rg.ordered_blocks(|pb| &pb.j_blk);
    if let Some(ring) = ring {
        for (u, bt) in u.iter_mut().zip(ring.product(rg, t)) {
            *u += &bt;
        }
    }
    for (r, u) in r.iter_mut().zip(&u) {
        *r += u;
    }
    if ring.is_some() {
        let u = ring_factor(rg, u, smooth);
        for (r, tu) in r.iter_mut().zip(ring_product(rg, t, &u)) {
            *r += &tu;
        }
    }
    project(rg, &mut r);
    r
}

/// The stored block of each ordered pair ([`Ragged::ordered`]). Masks, level
/// shifts and orbital energies of a pair are symmetric in its virtuals, so the
/// block serves both orders as it is.
fn blocks_in_order(rg: &Ragged) -> impl Iterator<Item = &PairBlock> {
    rg.ordered().into_iter().map(move |r| &rg.pairs[r.p])
}

/// Zero the elements of `x`, one block per ordered pair, off the pattern.
fn project(rg: &Ragged, x: &mut [Array2<f64>]) {
    for (x, pb) in x.iter_mut().zip(blocks_in_order(rg)) {
        pb.project(x);
    }
}

/// What a ring product reads of the blocks `x`: them times the weights of the
/// smooth cutoff, 0 off the pattern. A sharp mask keeps the elements that lie
/// off the pattern but inside a pair's domain.
fn ring_factor(rg: &Ragged, mut x: Vec<Array2<f64>>, smooth: bool) -> Vec<Array2<f64>> {
    if smooth {
        for (x, pb) in x.iter_mut().zip(blocks_in_order(rg)) {
            pb.denom.damp(x);
        }
        project(rg, &mut x);
    }
    x
}

/// A converged [`riccati_masked_solve`].
struct RiccatiSolve {
    e_corr: f64,
    iterations: usize,
    relres: f64,
    /// Multiply-adds of the Fock terms.
    #[cfg_attr(not(test), allow(dead_code))]
    flops: u64,
    diis_tier: Option<Tier>,
}

/// The memory a [`riccati_masked_solve`] holds while it runs.
struct RiccatiRoom {
    /// Where the DIIS history goes; `None` without DIIS.
    diis_tier: Option<Tier>,
    /// What the solve needs with that history in memory, and its budget.
    in_memory: (usize, usize),
    /// Whether the least charge has the ring plan in it, not `B` with its weights.
    plan_in_least: bool,
    _solve: Reservation,
    /// The history that went over the budget.
    _history: Option<Reservation>,
}

/// Print and record that the DIIS history is in memory because of `why`, where the
/// solve then needs more than its budget.
fn history_over((need, budget): (usize, usize), why: &str) {
    if need > budget {
        let label = format!("local dRPA with its {DIIS_LABEL} in memory, because {why},");
        ferric_core::memory::choices::go_on_over_budget(&label, need, budget);
    }
}

/// HARD charge for the least the solve allocates, before the first of it
/// exists: the working sets, DIIS history, level shifts and, unless the ring
/// plan is smaller, B with its weights. A larger plan, at ε = 0 `no` times B,
/// is charged where it is built and left out if it does not fit. The DIIS
/// history goes to scratch disk where memory does not hold it. If the disk
/// does not either, the solve goes on over the budget, with a warning and an
/// entry in the record. Inert without an installed pool or a budget of the
/// caller's.
fn charge_riccati(rg: &Ragged, cfg: &AmplitudeDrpaConfig) -> Result<RiccatiRoom, FerricError> {
    let size = RiccatiSize::of(rg);
    let free = ferric_core::memory::pool::global_available_bytes().unwrap_or(usize::MAX);
    let beside = |b: usize| b.saturating_sub(rg.heap_bytes()).min(free);
    let mut budget = cfg.eri3_budget_bytes.map_or(free, beside);
    if let Some(ceiling) = cfg.memory_ceiling_bytes {
        let need = rg
            .heap_bytes()
            .saturating_add(riccati_least_bytes(rg, cfg.diis));
        let mut plan = MemoryPlan::with_budget_bytes(ceiling, "local dRPA Riccati solve");
        plan.reserve_sized(
            "pair blocks and least working sets",
            need,
            1,
            Lifetime::Resident,
            1,
        );
        plan.check()?;
        budget = budget.min(beside(ceiling));
    }
    let (diis_tier, over) = size.place_history(cfg.diis, budget)?;
    let history = size.history(cfg.diis, diis_tier.unwrap_or(Tier::Memory));
    let solve = ferric_mo::ov_store::charge_mo_side(
        &format!(
            "dRPA Riccati solve ({} pairs, {} amplitudes; working sets, DIIS history)",
            size.blocks, size.elems
        ),
        size.least().saturating_add(if over { 0 } else { history }),
    )
    .map_err(|e| match local_storage_policy() {
        Ok(StoragePolicy::Memory) if history > 0 => FerricError::MemoryExhausted(format!(
            "{e}\n[memory] storage = \"memory\" keeps the DIIS history ({:.3} GB) in memory; \
             with storage = \"auto\" it goes to scratch disk and the solve needs {:.3} GB",
            history as f64 / 1e9,
            (size.least() + size.history(cfg.diis, Tier::Disk)) as f64 / 1e9
        )),
        _ => e,
    })?;
    let whole = size.history(cfg.diis, Tier::Memory);
    let in_memory = (size.least().saturating_add(whole), budget);
    let history = over.then(|| {
        let why = format!(
            "{} has no room for its {:.3} GB",
            scratch::scratch_dir().display(),
            history as f64 / 1e9
        );
        history_over(in_memory, &why);
        ferric_core::memory::pool::count_global(DIIS_LABEL, history)
    });
    Ok(RiccatiRoom {
        diis_tier,
        in_memory,
        plan_in_least: size.planned() < size.gathered(),
        _solve: solve,
        _history: history,
    })
}

/// Masked Riccati fixed-point solve on an already-assembled ragged
/// B = 2(ia|jb): the solver shared by the global-B path
/// ([`amplitude_drpa_from_basis`]) and the integral-direct path
/// ([`amplitude_drpa_direct_with_virtuals`]): pattern-projected damped
/// fixed point, optional DIIS (with the post-hoc residual honesty check on
/// the extrapolated iterate), optional ε-linked rtol, then
/// E = ½ Σ B ∘ T on the pattern. Non-convergence is a hard error, so an `Ok`
/// implies convergence.
///
/// `ring_terms = false` drops `BT + TB + TBT` from the residual: the solve is
/// then the linear `F(T) + B = 0` on the same pattern and the energy is the
/// masked second-order term (`ring_terms = true` is the Riccati solve,
/// unchanged).
fn riccati_masked_solve(
    rg: &Ragged,
    f_oo: &Array2<f64>,
    cfg: &AmplitudeDrpaConfig,
    ring_terms: bool,
) -> Result<RiccatiSolve, FerricError> {
    let _timing = ferric_core::timing::Stage::scope("drpa: solve");
    crate::pair_product::check_system(rg, f_oo)?;
    let room = charge_riccati(rg, cfg)?;
    // The vectors hold one block per ordered pair: T is not symmetric at ε > 0.
    // B is, so it stays in the stored blocks and is read in either order.
    let pairs = rg.ordered();
    let bnorm = pairs
        .iter()
        .map(|r| r.of_pairs(rg).iter().map(|x| x * x).sum::<f64>())
        .sum::<f64>()
        .sqrt();
    // B is the CONSTANT first operand of the ring product `B T`
    // across every fixed-point iteration (it's the integral block, never
    // reassigned below) — build the plan once so its sub-block gathers
    // and intersection bookkeeping are paid a single time per solve
    // instead of every iteration (see RingPlan's doc for the measured
    // breakdown this amortizes).
    // a smooth distance map weights elements at ε = 0 too
    let smooth = cfg.assembly_config().cutoff().is_smooth() || rg.shift_bytes() > 0;
    let b_ring = ring_terms.then(|| {
        let factor = ring_factor(rg, rg.ordered_blocks(|pb| &pb.j_blk), smooth);
        RingFactor::new(rg, factor, room.plan_in_least)
    });

    // damped fixed point T <- T - R(T)/D on the pattern, all ragged
    let dim = |r: &PairRef| r.of_pairs(rg).dim();
    let shapes: Vec<(usize, usize)> = pairs.iter().map(dim).collect();
    let mut t: Vec<Array2<f64>> = shapes.iter().map(|&n| Array2::zeros(n)).collect();
    let mut relres = 1.0;
    let mut it = 0;
    let mut converged = bnorm == 0.0;
    let mut flops = 0u64;
    // T is split into an even and an odd part under T_ji = T_ijᵀ, with one
    // product each. The odd part is exactly zero in every iteration of the
    // ring-free solve, whose residual is a sum of symmetric terms, and in the
    // first iterations with ring terms. After those T is not symmetric. At
    // ε = 0 it is symmetric to rounding, since BT and TB are made by different
    // GEMMs. At ε > 0 the mask P and the weights W act on the intermediate
    // B + (WB)T before T multiplies it from the left. For a symmetric T the rest
    // cancels and R − Rᵀ = P[T·W((WB)T) − W(T(WB))·T], which is 0 where W is 1
    // throughout: the mask makes the triple product depend on its order. So a
    // small odd part must stay: a tolerance on it, or a T made symmetric, would
    // change the energy (n-octane, 6-31G, ε = 3e-3: max |T − Tᵀ| 1.6e-5, 1.8e-7 Ha).
    // Only T is held at this point, so the copy, the products and the joined
    // result fit in the counted working sets.
    let fock_product = |t: &[Array2<f64>], flops: &mut u64| {
        ordered_product(rg, f_oo, t.to_vec(), flops).expect("check_system passed above")
    };
    let blocks: Vec<&PairBlock> = blocks_in_order(rg).collect();
    let fp_rtol_eff = effective_fp_rtol(cfg);
    let mut diis = cfg
        .diis
        .map(|s| Diis::with_tier(s, room.diis_tier.unwrap_or(Tier::Memory)));
    while it < cfg.fp_max_iter && !converged {
        it += 1;
        let res = residual(rg, &fock_product, &b_ring, &t, smooth, &mut flops);
        let mut r2 = 0.0f64;
        let mut new_t = Vec::with_capacity(t.len());
        for ((t, pb), r) in t.iter().zip(blocks_in_order(rg)).zip(&res) {
            r2 += r.iter().map(|x| x * x).sum::<f64>();
            new_t.push(t - &pb.denom.divide(r));
        }
        drop(res);
        project(rg, &mut new_t);
        relres = r2.sqrt() / bnorm.max(1e-300);
        if let Some(d) = diis.as_mut() {
            // error vector = iterate increment (ferric-cc convention:
            // ccsd.rs/ccd.rs/linlccd*.rs all DIIS on (amplitude, increment)
            // pairs, not the raw residual R)
            let mut next = flatten_kept(&blocks, &new_t);
            drop(new_t);
            let mut err = flatten_kept(&blocks, &t);
            drop(t);
            err.zip_mut_with(&next, |e, &n| *e = n - *e);
            d.try_step_in_place(&mut next, &err)?;
            drop(err);
            new_t = unflatten_kept(&blocks, &next);
        }
        t = new_t;
        if relres < fp_rtol_eff {
            converged = true;
        }
    }
    // where it was in the end: a scratch disk that fails leaves it in memory
    let diis_tier = diis.as_ref().map(Diis::tier);
    if room.diis_tier == Some(Tier::Disk) && diis_tier == Some(Tier::Memory) {
        history_over(room.in_memory, "the scratch disk failed");
    }
    if !converged {
        return Err(FerricError::General(format!(
            "drpa_amplitude(ragged): Riccati fixed point failed to converge (relres {relres:.2e} after {it} iters)"
        )));
    }
    if diis.is_some() {
        // `relres` above was measured at the PRE-mix iterate (the DIIS
        // extrapolation happens after the residual check each loop pass,
        // so the returned `t` is one linear-combination step past the
        // point relres describes). Re-measure the actual returned `t` so
        // the convergence claim is honest about what's returned, not what
        // was about to be replaced.
        let res = residual(rg, &fock_product, &b_ring, &t, smooth, &mut flops);
        let mut r2 = 0.0f64;
        for r in &res {
            r2 += r.iter().map(|x| x * x).sum::<f64>();
        }
        relres = r2.sqrt() / bnorm.max(1e-300);
        if relres >= fp_rtol_eff {
            return Err(FerricError::General(format!(
                "drpa_amplitude(ragged): DIIS-extrapolated iterate failed the post-hoc residual check (relres {relres:.2e} after {it} iters) — the pre-mix iterate converged but the DIIS point did not"
            )));
        }
    }
    Ok(RiccatiSolve {
        e_corr: masked_energy(rg, &pairs, &t),
        iterations: it,
        relres,
        flops,
        diis_tier,
    })
}

/// `E = ½ Σ B ∘ T` on the pattern, `t` with one block per ordered pair of `pairs`.
fn masked_energy(rg: &Ragged, pairs: &[PairRef], t: &[Array2<f64>]) -> f64 {
    let mut e_corr = 0.0;
    for (of, t) in pairs.iter().zip(t) {
        let pat = rg.pairs[of.p].pat.iter();
        for ((&on, b), t) in pat.zip(of.of_pairs(rg)).zip(t) {
            if on {
                e_corr += 0.5 * b * t;
            }
        }
    }
    e_corr
}

/// [`amplitude_drpa_direct`] on the system `aux` was prepared on.
pub fn amplitude_drpa_direct_on(
    aux: &PreparedAux<'_>,
    rhf: &ScfResult,
    cfg: &AmplitudeDrpaConfig,
    dcfg: &DirectConfig,
) -> Result<AmplitudeDrpaResult, FerricError> {
    let sys = aux.system();
    aux.check_restricted_reference(rhf)?;
    let (obs, bs) = (sys.basis(), sys.basis_set());
    let r = amplitude_drpa_direct(sys.mol(), obs, bs, aux.basis(), sys.op(), rhf, cfg, dcfg)?;
    Ok(r.0)
}

/// Integral-direct amplitude-threshold dRPA — the direct-path sibling of
/// [`amplitude_drpa`]: the global (naux, no·nv) B tensor and the N⁵
/// whitening GEMM are never formed. Builds the shared [`localized_spaces_lambda`]
/// front end, assembles B = 2 (ia|jb) via per-occupied sparse strips
/// (`assemble_ragged_direct_local_refusing`, scale = 2.0 — the Eq-8 mask acts on
/// the SCALED integrals exactly as the global-B path), then runs the
/// UNCHANGED masked Riccati fixed point (`riccati_masked_solve` — private,
/// so a code span, not a doc link; shared
/// verbatim with [`amplitude_drpa`]). `dcfg` carries the locality maps;
/// every map has a trivial no-op limit (the exactness-anchor
/// configuration, see `tests/drpa_direct.rs`).
///
/// `cfg.eri3_budget_bytes` decides how the strips of the occupied gate are built and
/// where they are. An assembly over what the process pool has left (without a
/// pool, over the budget) is refused. Only the opt-in canonical
/// plasmon reference (`compute_reference`) builds a global B; one that does not fit
/// is refused before the assembly.
#[allow(clippy::too_many_arguments)]
pub fn amplitude_drpa_direct(
    mol: &Molecule,
    obs: &PreparedBasis,
    obs_bs: &BasisSet,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    cfg: &AmplitudeDrpaConfig,
    dcfg: &DirectConfig,
) -> Result<(AmplitudeDrpaResult, DirectStats), FerricError> {
    let (vvhv, _) = checked_vvhv(mol, obs, obs_bs, rhf, "drpa_amplitude(direct)")?;
    amplitude_drpa_direct_with_virtuals(mol, obs, dfbs, op, rhf, cfg, dcfg, &vvhv)
}

/// [`amplitude_drpa_direct`] with a caller-supplied virtual space (the
/// mutation-test entry point, mirroring `amplitude_lmp2_direct_with_virtuals`).
#[allow(clippy::too_many_arguments)]
pub fn amplitude_drpa_direct_with_virtuals(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    cfg: &AmplitudeDrpaConfig,
    dcfg: &DirectConfig,
    vvhv: &VvHv,
) -> Result<(AmplitudeDrpaResult, DirectStats), FerricError> {
    let lcfg = cfg.assembly_config();
    let cut = lcfg.cutoff();
    cut.validate("amplitude dRPA")?;
    let lambda = lcfg.lambda_boys_spec();
    let spaces = localized_spaces_lambda(mol, obs, rhf, cfg.frozen_core, vvhv, lambda)?;
    check_reference_fits(cfg, op, (spaces.no, spaces.nv, dfbs.nbasis()))?;
    // B = 2 (ia|jb) on per-occupied sparse strips; the eps mask acts on
    // the scaled integrals inside the assembly, exactly as the global path
    let (rg, _n_gated, dstats) = assemble_ragged_direct_local_refusing(
        (mol, obs, dfbs, op),
        &spaces,
        (cut, 2.0, cfg.pair_gate_cal),
        dcfg,
        (
            cfg.fock_screen,
            cfg.eri3_budget_bytes,
            cfg.memory_ceiling_bytes,
        ),
    )?;
    let solve = riccati_masked_solve(&rg, &spaces.f_oo, cfg, true)?;
    let e_corr = solve.e_corr;
    let reference = || canonical_plasmon_drpa(mol, obs, dfbs, op, rhf, cfg);
    let e_ref = cfg.compute_reference.then(reference).transpose()?;
    let keep_fraction = kept_fraction(&rg, spaces.no, spaces.nv);
    Ok((
        AmplitudeDrpaResult {
            e_corr,
            e_total: rhf.energy + e_corr,
            e_corr_plasmon_canonical: e_ref.unwrap_or(f64::NAN),
            keep_fraction,
            pair_fraction: rg.ordered().len() as f64 / (spaces.no * spaces.no) as f64,
            iterations: solve.iterations,
            relres: solve.relres,
            converged: true,
            diis_tier: solve.diis_tier,
            lambda_boys: spaces.lambda_boys,
        },
        dstats,
    ))
}

/// The weight of every element of `b2` as the ragged path gives it (`g` over the
/// element and its virtual swap, averaged over the hard virtuals close in
/// energy), or for a sharp mask the value to compare with ε.
fn dense_gate(
    b2: &Array2<f64>,
    lp: &LocalizedProblem,
    cut: Cutoff,
    cfg: &AmplitudeDrpaConfig,
) -> Array2<f64> {
    let (no, nv) = (lp.no, lp.nv);
    let kappa = cfg.fock_screen.filter(|_| cfg.eps > 0.0);
    let mut gate = b2.clone();
    if gate.is_empty() {
        return gate; // no virtual orbital: `exact_chunks` takes no empty chunk
    }
    let all: Vec<usize> = (0..nv).collect();
    let fv = lp.f_vv.diag().to_vec();
    let of_pair = |k: usize, l: usize| b2.slice(s![k * nv..(k + 1) * nv, l * nv..(l + 1) * nv]);
    let occupied = occupied_kappa(cut, cfg.fock_screen);
    for ((i, j), mut block) in ndarray::indices((no, no))
        .into_iter()
        .zip(gate.exact_chunks_mut((nv, nv)))
    {
        let g = block.to_owned();
        let fo = (lp.f_oo[(i, i)], lp.f_oo[(j, j)]);
        let mut dressed: Vec<Array2<f64>> = Vec::with_capacity(2);
        dressed.extend(kappa.map(|kappa| fock_dressed(&g, &all, &lp.f_vv, fo, &fv, kappa)));
        dressed.extend(occupied.map(|kappa| {
            let n = occupied_couplings(&lp.f_oo, (i, j), of_pair);
            occupied_gate(n, &all, fo, &fv, kappa)
        }));
        block.assign(&match cut.is_smooth() {
            true => smooth_weights(&g, &dressed, &all, (cut, &lp.near)),
            false => dressed.first().map_or(g.clone(), |d| larger(&g, d)),
        });
    }
    gate
}

/// `F_aa + F_bb − F_ii − F_jj` of the element at (row ia, column jb), from the
/// localized Fock diagonals (positive for gapped).
fn bare_denominator(lp: &LocalizedProblem, (row, col): (usize, usize)) -> f64 {
    let (i, a, j, b) = (row / lp.nv, row % lp.nv, col / lp.nv, col % lp.nv);
    lp.f_vv[(a, a)] + lp.f_vv[(b, b)] - lp.f_oo[(i, i)] - lp.f_oo[(j, j)]
}

/// `D / w²` of every element: the denominator with the level shift of a smooth
/// cutoff. Dropped elements and those of a sharp mask have their plain `D`.
fn dense_denominators(
    lp: &LocalizedProblem,
    gate: &Array2<f64>,
    mask: &[bool],
    cut: Cutoff,
) -> Array2<f64> {
    let n = gate.ncols();
    Array2::from_shape_fn((n, n), |at| {
        let w = match cut.is_smooth() && mask[at.0 * n + at.1] {
            true => gate[at],
            false => 1.0,
        };
        bare_denominator(lp, at) / (w * w)
    })
}

/// DENSE V1 solver (compound-matrix fixed point with FULL intermediates) —
/// retained as the independent cross-check for the ragged path below. The
/// two differ at finite ε: the ragged variant projects the ring
/// INTERMEDIATES onto the pattern as well (a slightly stronger truncation,
/// measured sub-dominant to the threshold error itself — see the tests);
/// at ε = 0 they are identical by construction.
pub fn amplitude_drpa_dense(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    cfg: &AmplitudeDrpaConfig,
    vvhv: &VvHv,
) -> Result<AmplitudeDrpaResult, FerricError> {
    // reuse the LMP2 assembly (Boys occupieds, localized Fock blocks, RI J)
    let lcfg = cfg.assembly_config();
    let lp = assemble_localized(mol, obs, dfbs, op, rhf, &lcfg, vvhv)?;
    let (no, nv) = (lp.no, lp.nv);
    let n = no * nv;
    // DEBIT the shared pool for this solver's TRUE peak, before the first of
    // its many n x n matrices allocates.
    //
    // `drpa_amplitude.rs` had ZERO memory guards before the pool migration --
    // `eri3_budget_bytes` reached only the optional canonical reference, which
    // this path does not take. Meanwhile the dense fixed point holds an
    // extraordinary number of (no*nv)^2 matrices at once:
    //
    //   persistent across the whole solve : lp.j_dense, b2, d2, b_masked, t2
    //   live inside ONE fixed-point step  : t4, f_t, bt, tbt, r, t2.dot(&b2)
    //
    // i.e. ELEVEN n x n f64 matrices at the iteration peak, plus the n x n
    // byte `mask`. At no=20/nv=100 (n=2000) that is 11 x 32 MB = 0.35 GB; at
    // no=60/nv=400 (n=24000) it is 11 x 4.6 GB = 50 GB, none of it previously
    // visible to any budget.
    //
    // `lp.j_dense` is charged by `assemble_localized`'s own guard, which is
    // still outstanding (we hold `lp`), so it is NOT counted again here --
    // double-charging one allocation is as wrong as not charging it. Ten
    // matrices plus the mask, then.
    //
    // HARD: this is `amplitude_drpa_DENSE`; the blocked alternative is the
    // ragged entry point (`amplitude_drpa_direct`), which is a different
    // function the caller chooses, not a fallback available here. Refusing
    // with a breakdown naming the plane is how a caller learns to use it.
    let nn_bytes = n.saturating_mul(n).saturating_mul(8);
    let _dense_charge = ferric_mo::ov_store::charge_mo_side(
        &format!(
            "dRPA dense fixed point (no={no}, nv={nv}, n={n}; 10 co-resident n^2 matrices \
             + mask, j_dense charged by assemble_localized)"
        ),
        nn_bytes
            .saturating_mul(10)
            .saturating_add(n.saturating_mul(n)),
    )?;
    let b2 = lp.j_dense.mapv(|x| 2.0 * x); // B = 2 (ia|jb)
    let cut = lcfg.cutoff();
    cut.validate("amplitude dRPA")?;
    let gate = dense_gate(&b2, &lp, cut, cfg);
    let mask: Vec<bool> = gate
        .iter()
        .map(|&x| match cut.is_smooth() {
            true => x > WEIGHT_FLOOR,
            false => cfg.eps == 0.0 || x.abs() > cfg.eps,
        })
        .collect();
    let kept = mask.iter().filter(|&&m| m).count();

    let d2 = dense_denominators(&lp, &gate, &mask, cut);
    drop(gate);
    if d2.iter().any(|&x| x <= 0.0) {
        return Err(FerricError::General(
            "drpa_amplitude: non-positive denominator (not a gapped system?)".into(),
        ));
    }

    let apply_mask = |m: &mut Array2<f64>| {
        for (v, &keep) in m.iter_mut().zip(&mask) {
            if !keep {
                *v = 0.0;
            }
        }
    };
    let mut b_masked = b2.clone();
    apply_mask(&mut b_masked);
    let bnorm = b_masked.iter().map(|x| x * x).sum::<f64>().sqrt();

    // damped fixed point T <- T - R(T)/D on the pattern
    let mut t2 = Array2::<f64>::zeros((n, n));
    let mut relres = 1.0;
    let mut it = 0;
    let mut converged = false;
    let fp_rtol_eff = effective_fp_rtol(cfg);
    let mut diis = cfg.diis.map(Diis::new);
    while it < cfg.fp_max_iter {
        it += 1;
        let t4 = to4(&t2, no, nv);
        let f_t = to2(&fock_super(&t4, &lp.f_oo, &lp.f_vv));
        let bt = b2.dot(&t2);
        let tbt = t2.dot(&bt);
        let mut r = &b_masked + &f_t;
        r += &bt;
        r += &t2.dot(&b2);
        r += &tbt;
        if cut.is_smooth() {
            for ((at, r), t) in r.indexed_iter_mut().zip(&t2) {
                *r += (d2[at] - bare_denominator(&lp, at)) * t;
            }
        }
        apply_mask(&mut r);
        relres = r.iter().map(|x| x * x).sum::<f64>().sqrt() / bnorm.max(1e-300);
        if relres < fp_rtol_eff {
            converged = true;
            break;
        }
        let mut t2_new = &t2 - &(&r / &d2);
        apply_mask(&mut t2_new);
        if let Some(d) = diis.as_mut() {
            // same convention as the ragged path above: error = increment
            let err = &t2_new - &t2;
            t2_new = d.step(&t2_new, &err);
            apply_mask(&mut t2_new);
        }
        t2 = t2_new;
    }
    if !converged {
        return Err(FerricError::General(format!(
            "drpa_amplitude: Riccati fixed point failed to converge (relres {relres:.2e} after {it} iters)"
        )));
    }
    let e_corr = 0.5
        * b_masked
            .iter()
            .zip(t2.iter())
            .map(|(b, t)| b * t)
            .sum::<f64>();

    let e_ref = if cfg.compute_reference {
        canonical_plasmon_drpa(mol, obs, dfbs, op, rhf, cfg)?
    } else {
        f64::NAN
    };

    let pair_any = {
        let mut any = vec![false; no * no];
        for (idx, &m) in mask.iter().enumerate() {
            if m {
                let (row, col) = (idx / n, idx % n);
                any[(row / nv) * no + (col / nv)] = true;
            }
        }
        any.iter().filter(|&&x| x).count()
    };

    Ok(AmplitudeDrpaResult {
        e_corr,
        e_total: rhf.energy + e_corr,
        e_corr_plasmon_canonical: e_ref,
        keep_fraction: kept as f64 / (n * n) as f64,
        pair_fraction: pair_any as f64 / (no * no) as f64,
        iterations: it,
        relres,
        converged,
        diis_tier: cfg.diis.map(|_| Tier::Memory),
        lambda_boys: lp.lambda_boys,
    })
}

/// [`canonical_plasmon_check`] when `cfg` asks for the reference, so that it is
/// refused before the solve and not after it.
fn check_reference_fits(
    cfg: &AmplitudeDrpaConfig,
    op: Operator,
    shape: (usize, usize, usize),
) -> Result<(), FerricError> {
    match cfg.compute_reference {
        true => canonical_plasmon_check(shape, op, cfg.eri3_budget_bytes),
        false => Ok(()),
    }
}

/// What [`canonical_plasmon_drpa`] holds, checked against the budget before its
/// first integral.
fn canonical_plasmon_check(
    (no, nv, naux): (usize, usize, usize),
    op: Operator,
    budget: Option<usize>,
) -> Result<(), FerricError> {
    let n = no.saturating_mul(nv);
    let nn = n.saturating_mul(n);
    let mut plan = MemoryPlan::resolve(
        budget,
        format!("canonical plasmon dRPA reference (no={no}, nv={nv}, naux={naux})"),
    );
    plan.reserve(
        "RI factor (P|ia), its whitened copy, the metric and its inverse root",
        naux.saturating_mul(n)
            .saturating_add(naux.saturating_mul(naux))
            .saturating_mul(2),
        Lifetime::Resident,
    );
    plan.reserve(
        "factorization workspace of the metric",
        metric_inverse_sqrt_workspace_elems(naux, op),
        Lifetime::Transient,
    );
    plan.reserve("A and B", nn.saturating_mul(2), Lifetime::Resident);
    // the product (A-B)(A+B), the eigensolver's copy of it, the real
    // eigenvectors and their complex form
    plan.reserve(
        "nonsymmetric eigensolve of (A-B)(A+B)",
        nn.saturating_mul(5),
        Lifetime::Transient,
    );
    if let Some(pool) = ferric_core::memory::pool::global() {
        plan = plan.with_pool(&pool);
    }
    plan.check()
}

/// Canonical plasmon-formula dRPA on the EXACTLY semicanonicalized
/// recomputed Fock: A = D + B, B = 2(ia|jb);
/// Ω_n² = eig[(A−B)(A+B)]; E = ½(ΣΩ − Tr A).
///
/// Semicanonicalization is load-bearing (proof notebook §3): dRPA is first
/// order in Fock inconsistencies, so the occupied/virtual blocks of the
/// CONVERGED Fock are re-diagonalized here rather than trusting
/// `rhf.eps_r()` to be its exact diagonal.
pub fn canonical_plasmon_drpa(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    cfg: &AmplitudeDrpaConfig,
) -> Result<f64, FerricError> {
    use ndarray_linalg::{Eig, Eigh, UPLO};
    let space = rhf.closed_shell_space(mol, cfg.frozen_core)?;
    let (no, nvir) = (space.nocc, space.nvir);
    canonical_plasmon_check((no, nvir, dfbs.nbasis()), op, cfg.eri3_budget_bytes)?;

    let f_ao = rhf.fock_r();
    let (c_occ, c_vir) = space.active_blocks(rhf.mos_r())?;
    let semicanon = |c: &Array2<f64>| -> Result<(Array2<f64>, Vec<f64>), FerricError> {
        let f_blk = c.t().dot(&f_ao.dot(c));
        let (w, u) = f_blk
            .eigh(UPLO::Lower)
            .map_err(|e| FerricError::General(format!("drpa semicanonicalize: {e}")))?;
        Ok((c.dot(&u), w.to_vec()))
    };
    let (c_occ, e_occ) = semicanon(&c_occ)?;
    let (c_vir, e_vir) = semicanon(&c_vir)?;

    let budget = eri3_budget_bytes(cfg.eri3_budget_bytes);
    let b3 = eri3_mo_ov_blocked(op, obs, dfbs, &c_occ, &c_vir, budget)?;
    let naux = b3.shape()[0];
    let v = coulomb_metric_2c(op, dfbs)?;
    let vis = metric_inverse_sqrt(&v, op)?;
    let b_flat = b3
        .into_shape_with_order((naux, no * nvir))
        .map_err(|e| FerricError::General(format!("drpa reshape: {e}")))?;
    let btilde = vis.dot(&b_flat);
    let b_mat = btilde.t().dot(&btilde).mapv(|x| 2.0 * x); // 2 (ia|jb)

    let n = no * nvir;
    let mut a_mat = b_mat.clone();
    for i in 0..no {
        for a in 0..nvir {
            let idx = i * nvir + a;
            a_mat[(idx, idx)] += e_vir[a] - e_occ[i];
        }
    }
    let m = (&a_mat - &b_mat).dot(&(&a_mat + &b_mat));
    let (w, _) = m
        .eig()
        .map_err(|e| FerricError::General(format!("drpa plasmon eig: {e}")))?;
    let mut sum_omega = 0.0;
    for lam in w.iter() {
        if lam.im.abs() > 1e-8 * lam.re.abs().max(1.0) || lam.re < 0.0 {
            return Err(FerricError::General(format!(
                "drpa plasmon: non-real/negative Omega^2 = {lam} (RPA instability?)"
            )));
        }
        sum_omega += lam.re.sqrt();
    }
    let tr_a: f64 = (0..n).map(|k| a_mat[(k, k)]).sum();
    Ok(0.5 * (sum_omega - tr_a))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ragged::tests::coupled_system_under;

    /// The history stores the kept elements, in both orders of each pair, and
    /// gives them back bit for bit: also for amplitudes without `T_ji = T_ijᵀ`.
    #[test]
    fn the_diis_history_stores_the_kept_elements_only() {
        let cut = Cutoff {
            eps: 1e-3,
            ratio: crate::cutoff::SWITCH_RATIO_DEFAULT,
        };
        let (rg, _) = coupled_system_under(&[-1.4, -1.2, -1.0, -0.8, -0.6], cut);
        let mut x = rg.ordered_blocks(|pb| &pb.j_blk);
        for (k, v) in x.iter_mut().flatten().enumerate() {
            *v += 1.0 + (k as f64).sin();
        }
        project(&rg, &mut x);
        let (n, all) = (n_kept(&rg), x.iter().map(|b| b.len()).sum::<usize>());
        assert_eq!(n, x.iter().flatten().filter(|&&v| v != 0.0).count());
        assert!(n < all, "vacuous: every element is kept");
        let blocks: Vec<&PairBlock> = blocks_in_order(&rg).collect();
        let flat = flatten_kept(&blocks, &x);
        assert_eq!(flat.len(), n);
        assert_eq!(unflatten_kept(&blocks, &flat), x);
        let size = RiccatiSize::of(&rg);
        let history = |n| VecHistory::capacity_elems(8, n) * 16;
        assert_eq!(size.history(Some(8), Tier::Memory), history(n));
        assert!(history(n) < history(all));
    }

    /// The ring-free solve takes one Fock product, on one block per pair, in every
    /// iteration and in the check after DIIS. With ring terms the amplitudes lose
    /// their symmetry after two iterations, and the odd part has a product too.
    #[test]
    fn the_fock_term_is_halved_while_the_amplitudes_are_symmetric() {
        for switch_ratio in [1.0, crate::cutoff::SWITCH_RATIO_DEFAULT] {
            the_fock_term_is_halved_under(switch_ratio);
        }
    }

    fn the_fock_term_is_halved_under(switch_ratio: f64) {
        let cut = Cutoff {
            eps: 1e-3,
            ratio: switch_ratio,
        };
        let (rg, f_oo) = coupled_system_under(&[-1.4, -1.2, -1.0, -0.8, -0.6], cut);
        assert_eq!(rg.shift_bytes() > 0, cut.is_smooth());
        let mut one = 0;
        ordered_product(&rg, &f_oo, rg.ordered_blocks(|pb| &pb.j_blk), &mut one).unwrap();
        for (diis, after) in [(None, 0), (Some(6), 1)] {
            let cfg = AmplitudeDrpaConfig {
                diis,
                eps: cut.eps,
                switch_ratio,
                ..AmplitudeDrpaConfig::default()
            };
            let of = |rings| riccati_masked_solve(&rg, &f_oo, &cfg, rings).unwrap();
            let RiccatiSolve {
                iterations: it,
                flops,
                ..
            } = of(false);
            assert!(it > 2);
            assert_eq!(flops, (it as u64 + after) * one);
            let RiccatiSolve {
                iterations: it,
                flops,
                ..
            } = of(true);
            assert!(it > 2);
            assert_eq!(flops, 2 * one + (it as u64 - 2 + after) * 2 * one);
        }
    }

    /// The caller's total holds the pair blocks and the least working sets of
    /// the Riccati solve, or the solve is refused.
    #[test]
    fn the_riccati_solve_is_held_to_the_ceiling() {
        let cut = Cutoff {
            eps: 1e-3,
            ratio: crate::cutoff::SWITCH_RATIO_DEFAULT,
        };
        let (rg, _) = coupled_system_under(&[-1.4, -1.2, -1.0, -0.8, -0.6], cut);
        let cfg = |ceiling| AmplitudeDrpaConfig {
            eps: cut.eps,
            memory_ceiling_bytes: Some(ceiling),
            ..AmplitudeDrpaConfig::default()
        };
        let need = rg.heap_bytes() + riccati_least_bytes(&rg, cfg(0).diis);
        let refused = charge_riccati(&rg, &cfg(need - 1)).map(drop);
        assert!(
            matches!(refused, Err(FerricError::MemoryExhausted(_))),
            "{refused:?}"
        );
        assert!(charge_riccati(&rg, &cfg(need)).is_ok());
    }

    /// The erf metric is factored by an eigendecomposition, which holds the
    /// metric, the eigenvectors, their scaled copy and the factor at once: four
    /// `naux^2` where a Cholesky factor takes three.
    #[test]
    fn the_reference_check_counts_the_erf_metric_workspace() {
        let (no, nv, naux) = (1, 1, 200);
        let (rectangles, square) = (2 * naux * no * nv, naux * naux);
        // room for three `naux^2` and not four
        let budget = Some(8 * (rectangles + 3 * square + square / 2));
        let check = |op| canonical_plasmon_check((no, nv, naux), op, budget);
        assert!(check(Operator::coulomb()).is_ok());
        let refused = check(Operator::erf(0.3));
        assert!(
            matches!(refused, Err(FerricError::MemoryExhausted(_))),
            "{refused:?}"
        );
    }
}
