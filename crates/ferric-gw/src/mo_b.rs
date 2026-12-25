//! Full-MO dressed RI tensor B̃^P_{mn} = V^{-1/2}_{PQ} (Q | mn),
//! shape (naux, n_active_mo, n_active_mo).
//!
//! "Active" = MO indices `frozen_core..nmo`. The frozen-core indices are
//! excluded from the (m,n) pair list to match the PDEP intermediates that
//! were built with the same frozen_core.
//!
//! Freezing the core removes it from χ₀, W and Σ_c, not from the exchange:
//! Σ_x sums every occupied orbital, as the mean field's v_xc is that of the
//! whole density. The builds for a Σ driver ([`build_window_b`],
//! [`build_window_b_both_spins`]) therefore also sum the core's part of Σ_x,
//! from the dressed block `(P | m core)` of the same pass over the AO source.
//! Only its per-row sums are kept.

use crate::GwSystem;
use ferric_core::mol::Molecule;
use ferric_core::orbitals::{ActiveOccupied, AllOccupied, OrbitalSpace};
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::blas_threads::{opt_in_blas_threads, with_blas_threads};
use ferric_integrals::operator::Operator;
use ferric_integrals::three_index_source::ThreeIndexSource;
use ferric_integrals::threeindex;
use ferric_mp2::metric_factor::MetricFactor;
use ferric_mp2::mo_factors::{ao_source_budget_beside, dressed_mo_blocks, MoPair};
use ferric_scf::{ScfResult, Spin};
use ndarray::{s, Array1, Array2, Array3, ArrayView2, ArrayViewMut2};
use std::borrow::Cow;

/// Dressed RI integrals over the full active-MO square.
///
/// # Why this is not `Clone`
///
/// It carries a [`ferric_core::memory::pool::Reservation`] for `b_full`'s
/// bytes (see the `_charge` field). A `Clone` would either duplicate the
/// tensor without duplicating the charge -- letting the pool hand out the same
/// bytes twice, which is the exact non-composition defect the pool exists to
/// fix -- or silently re-reserve and be able to fail, which `Clone` cannot
/// express. `MoB::clone()` has no callers (only field clones:
/// `mo_b.eps_act.clone()`), and the type is not used outside this crate.
#[derive(Debug)]
pub struct MoB {
    /// Shape (naux, rows.len(), n_act):
    /// `b_full[(P, r, n)] = Σ_Q V^{-1/2}_{PQ} (Q|mn)` with `m = rows.start + r`
    /// (active-MO indices). [`build_full_b`] keeps every row; the Σ drivers
    /// build only the quasiparticle window's rows ([`build_window_b`]), since
    /// Σ_x, Σ_c and COHSEX of state `m` read row `m` alone (the sums over `n`
    /// run along the second axis, which always spans every active MO).
    pub b_full: Array3<f64>,
    /// The active-MO rows `b_full` holds (`0..n_act` for a full build). Map an
    /// active index to its row with [`MoB::row_of`].
    pub rows: std::ops::Range<usize>,
    /// V^{-1/2}, shape (naux, naux). Same as `RpaIntermediates.v_inv_sqrt`.
    pub v_inv_sqrt: Array2<f64>,
    /// Number of auxiliary (RI) basis functions; leading dimension of `b_full`.
    pub naux: usize,
    /// Number of active MOs (= n_total_mo - frozen_core).
    pub n_act: usize,
    /// Absolute MO index of the first active MO (== frozen_core).
    pub first_act: usize,
    /// Number of doubly-occupied active MOs (= nocc_total - frozen_core).
    pub n_occ_act: usize,
    /// Mean-field orbital energies on the active block, length n_act.
    pub eps_act: Vec<f64>,
    /// `−Σ_{c frozen} Σ_P B̃^P_{mc}²` for every row, when the build summed it
    /// ([`MoB::core_sigma_x`]).
    core_sigma_x: Option<Array1<f64>>,
    /// The pool charge for `b_full`, held for exactly the tensor's lifetime.
    ///
    /// Storing the RAII guard IN the struct that owns the buffer is what turns
    /// drop-of-tensor into drop-of-charge with no signature churn -- the
    /// `_charge: Reservation` pattern
    /// `ferric_integrals::three_index_source::ThreeIndexSource` uses. An evGW
    /// run builds one `MoB` and holds it across every outer iteration, so the
    /// charge must live that long and no longer; a guard released at the end of
    /// `build_mo_bs_from_source` would credit ~12.5 GB back to the pool while
    /// the tensor was still resident, and `m_proj` would then be admitted
    /// against bytes that are not there.
    ///
    /// Inert when no pool is installed -- the trivial limit that keeps the
    /// unbudgeted path bit-identical (`tests/mwe_gw_pool_is_inert_without_a_pool.rs`).
    _charge: ferric_core::memory::pool::Reservation,
    /// The pool's count of `v_inv_sqrt`.
    _factor: ferric_core::memory::pool::Reservation,
    /// The modes `V` that `b_full` is rotated to, `None` while it holds the
    /// dressed auxiliary functions themselves; see [`MoB::rotate_to`].
    frame: Option<Frame>,
}

/// Debit the shared pool for one `b_full` plane.
///
/// One function so the production path and the test fixtures charge the SAME
/// label and the SAME bytes; two open-coded `reserve_global` calls would drift,
/// which is the estimator-vs-allocator divergence `MemoryPlan`'s module doc
/// spends three paragraphs on.
///
/// HARD (`reserve_global`), not soft: there is no fallback. `b_full` is one
/// dense `(naux, n_act, n_act)` buffer that the whole crate indexes directly
/// (`mo_b.b_full[(p, m, i)]` in `sigma_x_diag`, reshaped for the projection
/// GEMM), and the only way to make it smaller is to shrink the active space or
/// truncate the rank -- both of which change the ANSWER, not the blocking. A
/// soft gate whose `None` branch cannot stream is a lie, so this one says what
/// it is: if the pool cannot cover it the job is refused up front, with the
/// occupancy breakdown naming whatever is holding the bytes, rather than
/// walking into the allocator.
fn charge_b_full(
    naux: usize,
    n_rows: usize,
    n_act: usize,
) -> Result<ferric_core::memory::pool::Reservation, FerricError> {
    ferric_core::memory::pool::reserve_global(
        &format!("GW dressed MO tensor b_full ({naux}x{n_rows}x{n_act})"),
        crate::budget::b_full_rows_bytes(naux, n_rows, n_act),
    )
}

/// The pool's count of one `V^{-1/2}`: it lowers what the stores beside it see,
/// and refuses nothing.
fn count_factor(naux: usize) -> ferric_core::memory::pool::Reservation {
    ferric_core::memory::pool::count_global(
        "GW dressing factor V^-1/2",
        crate::budget::factor_bytes(naux),
    )
}

impl MoB {
    /// Assemble a `MoB` around an already-built `b_full`, charging its bytes
    /// against the shared pool.
    ///
    /// The `_charge` field is private precisely so that no caller can own a
    /// `b_full` without owning its charge, which means struct-literal
    /// construction is not possible — including in tests, which build
    /// synthetic fixtures through this constructor. It takes the same fields and does the one thing the
    /// literal cannot, so a fixture is charged exactly as a real build is.
    /// That is deliberate, not a convenience: a fixture that skipped the
    /// charge would make the pool tests measure a different object from the
    /// one production uses.
    ///
    /// HARD, for the reason `charge_b_full` documents at length:
    /// `b_full` has no streamed alternative.
    pub fn from_parts(
        b_full: Array3<f64>,
        v_inv_sqrt: Array2<f64>,
        naux: usize,
        n_act: usize,
        first_act: usize,
        n_occ_act: usize,
        eps_act: Vec<f64>,
    ) -> Result<Self, FerricError> {
        let _charge = charge_b_full(naux, n_act, n_act)?;
        Ok(Self {
            b_full,
            rows: 0..n_act,
            v_inv_sqrt,
            naux,
            n_act,
            first_act,
            n_occ_act,
            eps_act,
            core_sigma_x: None,
            _charge,
            _factor: count_factor(naux),
            frame: None,
        })
    }
}

impl MoB {
    /// The frozen core's part of Σ_x for every row, `None` without a frozen
    /// core. An error when there is one and the build left it out
    /// ([`build_full_b`], [`MoB::from_parts`]): Σ_x of the active orbitals
    /// alone is not the exchange self-energy.
    pub(crate) fn core_sigma_x(&self) -> Result<Option<&Array1<f64>>, FerricError> {
        if self.first_act > 0 && self.core_sigma_x.is_none() {
            return Err(FerricError::General(format!(
                "GW: this dressed MO tensor was built without the exchange with its {} frozen \
                 core orbitals; build it with build_window_b or build_window_b_both_spins \
                 (qp_mos = frozen_core..nmo keeps every row)",
                self.first_act
            )));
        }
        Ok(self.core_sigma_x.as_ref())
    }

    /// Whether `b_full` holds `Vᵀ·B̃` for exactly this `v`.
    pub fn is_rotated_to(&self, v: &Array2<f64>) -> bool {
        self.frame.as_ref().is_some_and(|f| f.v == *v)
    }

    /// The matrix `R` with `Vᵀ·B̃ = Rᵀ·b_full` for `V = v`: `v` itself, or
    /// `V₀ᵀ·v` when `b_full` is already rotated to `V₀`.
    pub(crate) fn turn_to<'v>(&self, v: &'v Array2<f64>) -> Cow<'v, Array2<f64>> {
        match &self.frame {
            None => Cow::Borrowed(v),
            Some(f) => Cow::Owned(f.v.t().dot(v)),
        }
    }

    /// Replace `b_full` by its projection `Vᵀ·B̃` on the dressed modes `v`, in
    /// place, when `v` is a complete orthonormal set (`naux` unit columns; they
    /// are eigenvectors of one symmetric matrix). Returns whether it did.
    ///
    /// At full rank the projection is a rotation of the auxiliary index:
    /// `Σ_P B̃_P B̃_P = Σ_α M_α M_α`, so the bare Coulomb integrals, Σ_x and the
    /// screened interaction all read this one tensor, and the second
    /// `(naux, rows, n_act)` array a projection would add is never made. With
    /// fewer modes than `naux`, or an `erf`/`terf` metric whose null modes were
    /// dropped (columns shorter than one), `b_full` stays as it is.
    ///
    /// The columns are rotated a block at a time (`rotation_width`, from the
    /// shape alone). The choice reads `v` only, never the memory left.
    ///
    /// # Errors
    ///
    /// The memory pool refuses the block's copy or the copy of `v`.
    pub fn rotate_to(&mut self, v: &Array2<f64>) -> Result<bool, FerricError> {
        use ferric_core::memory::pool::reserve_global;
        let n = self.naux;
        let unit = |c: ndarray::ArrayView1<f64>| (c.dot(&c) - 1.0).abs() <= UNIT_COLUMN_TOL;
        if v.dim() != (n, n) || !v.columns().into_iter().all(unit) {
            return Ok(false);
        }
        if self.is_rotated_to(v) {
            return Ok(true);
        }
        let cols = self.n_rows() * self.n_act;
        let width = rotation_width(n, cols);
        // Everything that can fail comes first: `b_full` and `frame` change together.
        let _block = reserve_global("GW b_full rotation block", n * width * 8)?;
        let (_charge, before) = match self.frame.take() {
            None => (
                reserve_global("GW modes of the rotated b_full", n * n * 8)?,
                None,
            ),
            Some(f) => (f._charge, Some(f.v)),
        };
        let t = crate::timing::Stage::start("gw:m_proj(rotation in place)");
        let mut copy = Array2::<f64>::zeros((n, width));
        let mut flat = self
            .b_full
            .view_mut()
            .into_shape_with_order((n, cols))
            .expect("b_full is in standard layout");
        let v = match before {
            None => {
                rotate_rows(&v.t(), flat, &mut copy);
                v.clone()
            }
            // From V₀ to V: the overlap Vᵀ·V₀ is V₀ rotated like `b_full`, in
            // its own memory, which then takes V.
            Some(mut v0) => {
                rotate_rows(&v.t(), v0.view_mut(), &mut copy);
                rotate_rows(&v0.view(), flat.view_mut(), &mut copy);
                v0.assign(v);
                v0
            }
        };
        t.end();
        self.frame = Some(Frame { v, _charge });
        Ok(true)
    }

    /// `b_full` and its charge; everything else, the frame's copy of the modes
    /// included, is freed.
    pub(crate) fn into_b_full(self) -> (Array3<f64>, ferric_core::memory::pool::Reservation) {
        (self.b_full, self._charge)
    }

    /// Number of rows `b_full` holds.
    pub fn n_rows(&self) -> usize {
        self.rows.len()
    }

    /// The `b_full` (and `m_proj`) row of active MO `m_loc`, or an error
    /// naming it when the build did not keep that row.
    pub fn row_of(&self, m_loc: usize) -> Result<usize, FerricError> {
        if self.rows.contains(&m_loc) {
            Ok(m_loc - self.rows.start)
        } else {
            Err(FerricError::General(format!(
                "GW: active MO {m_loc} is outside the rows {:?} the dressed MO tensor was \
                 built for (the quasiparticle window)",
                self.rows
            )))
        }
    }
}

/// The modes a [`MoB`]'s `b_full` is rotated to, with the charge of the copy.
#[derive(Debug)]
struct Frame {
    v: Array2<f64>,
    _charge: ferric_core::memory::pool::Reservation,
}

/// `a ← r·a` for a square `r`, through `copy`, a block of `a`'s columns at a time.
fn rotate_rows(r: &ArrayView2<'_, f64>, mut a: ArrayViewMut2<'_, f64>, copy: &mut Array2<f64>) {
    let (cols, width) = (a.ncols(), copy.ncols());
    for c0 in (0..cols).step_by(width) {
        let c1 = (c0 + width).min(cols);
        let mut block = a.slice_mut(s![.., c0..c1]);
        let mut old = copy.slice_mut(s![.., ..c1 - c0]);
        old.assign(&block);
        ferric_core::linalg::par_gemm_into(1.0, r, &old.view(), 0.0, block.view_mut());
    }
}

/// Deviation of `‖V_α‖²` from one up to which [`MoB::rotate_to`] takes the modes
/// as orthonormal: above the rounding of the triangular solve that dresses them,
/// far below the norm a dropped metric null mode removes.
const UNIT_COLUMN_TOL: f64 = 1e-8;

/// Columns [`MoB::rotate_to`] copies and rotates at a time: a quarter of them,
/// at most `naux`, in whole GEMM column blocks.
pub(crate) fn rotation_width(naux: usize, cols: usize) -> usize {
    use ferric_core::linalg::PAR_GEMM_COL_BLOCK;
    cols.div_ceil(4)
        .min(naux)
        .next_multiple_of(PAR_GEMM_COL_BLOCK)
        .min(cols)
        .max(1)
}

/// Peak resident bytes of a dressed MO tensor `b_full` of shape
/// (naux, n_act, n_act). Used for the pre-allocation budget guard.
#[cfg(test)]
fn b_full_bytes(naux: usize, n_act: usize) -> usize {
    crate::budget::b_full_bytes(naux, n_act)
}

/// Fail-fast if the requested `b_full` allocation exceeds the memory budget.
/// The MoB peak is a single (naux, n_act, n_act) f64 buffer with the aux-blocked
/// transform (holding eri3_mm + b_flat simultaneously would double it). The AO
/// source is streamed aux-blocked under the same budget, so it is not the peak.
///
/// `memory_budget_bytes` is the caller's explicit ceiling
/// ([`GwConfig::memory_budget_bytes`](crate::GwConfig::memory_budget_bytes)),
/// threaded down rather than `resolve_budget_bytes(None)`. `None` would
/// silently DISCARD a pinned `[memory] budget_gb` and let
/// `resolve_budget` substitute the env / cgroup / RAM-auto-detected value
/// (~0.8× available RAM) instead, so a job pinned to 4 GB would be gated at ~18 GB
/// on a 23 GB box and the pin would do nothing (see also
/// `ferric_rpa::properties::pdep_polarizability_static`).
#[cfg(test)]
fn guard_b_full(
    naux: usize,
    n_act: usize,
    label: &str,
    memory_budget_bytes: Option<usize>,
) -> Result<(), FerricError> {
    guard_b_full_rows(naux, n_act, n_act, label, memory_budget_bytes)
}

fn guard_b_full_rows(
    naux: usize,
    n_rows: usize,
    n_act: usize,
    label: &str,
    memory_budget_bytes: Option<usize>,
) -> Result<(), FerricError> {
    guard_b_full_at(
        ferric_core::memory::resolve_budget_bytes(memory_budget_bytes),
        naux,
        (n_rows, n_act),
        label,
    )
}

fn guard_b_full_at(
    budget: usize,
    naux: usize,
    (n_rows, n_act): (usize, usize),
    label: &str,
) -> Result<(), FerricError> {
    let need = crate::budget::b_full_rows_bytes(naux, n_rows, n_act);
    if need > budget {
        return Err(FerricError::General(format!(
            "{label}: dressed MO tensor b_full ({naux}×{n_rows}×{n_act} f64 = \
             {:.2} GB) exceeds the memory budget ({:.2} GB). Reduce the active \
             space (frozen_core / smaller basis) or raise the budget.",
            need as f64 / 1e9,
            budget as f64 / 1e9,
        )));
    }
    Ok(())
}

/// Refuse a budget that cannot hold `b_full` beside the narrowest core panel
/// ([`crate::budget::core_exchange_width`] never goes below one orbital). A
/// `m_proj` of `naux / n_act` modes is already larger than that panel.
fn guard_core_panel(
    budget: usize,
    naux: usize,
    (n_rows, n_act): (usize, usize),
) -> Result<(), FerricError> {
    let need = crate::budget::b_full_rows_bytes(naux, n_rows, n_act)
        .saturating_add(crate::budget::core_exchange_bytes(naux, n_rows, 1, 1));
    if need > budget {
        return Err(FerricError::General(format!(
            "build_window_b: the dressed MO tensor b_full ({naux}×{n_rows}×{n_act}) beside one \
             frozen orbital's exchange block ({naux}×{n_rows}) = {:.2} GB exceeds the memory \
             budget ({:.2} GB). Use a smaller basis or raise the budget.",
            need as f64 / 1e9,
            budget as f64 / 1e9,
        )));
    }
    Ok(())
}

/// Build B̃^P_{mn} over the full active-MO square (closed-shell RHF reference).
///
/// With a frozen core the result does not carry the core's part of Σ_x (the
/// response methods that use this build read none); a Σ driver needs
/// [`build_window_b`].
pub fn build_full_b(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    frozen_core: usize,
    memory_budget_bytes: Option<usize>,
) -> Result<MoB, FerricError> {
    build_restricted_b(
        GwSystem::new(mol, obs, dfbs, op),
        rhf,
        frozen_core,
        memory_budget_bytes,
        None,
    )
}

/// [`build_full_b`] restricted to the rows `qp_mos` (absolute MO indices, the
/// quasiparticle window): `b_full` is `(naux, qp_mos.len(), n_act)`. Each
/// kept element is the one [`build_full_b`] computes, by the same streamed
/// transform with fewer left-hand orbitals.
///
/// What a Σ driver needs: Σ_x, Σ_c and COHSEX of state `m` read only row `m`
/// of `b_full` (and of the projection `m_proj` built from it), with the sums
/// over `n` along the full second axis. With a frozen core the build also sums
/// the core's part of Σ_x for the same rows (see the module doc).
pub fn build_window_b(
    sys: GwSystem<'_>,
    rhf: &ScfResult,
    frozen_core: usize,
    memory_budget_bytes: Option<usize>,
    qp_mos: std::ops::Range<usize>,
) -> Result<MoB, FerricError> {
    build_restricted_b(sys, rhf, frozen_core, memory_budget_bytes, Some(qp_mos))
}

fn build_restricted_b(
    sys: GwSystem<'_>,
    rhf: &ScfResult,
    frozen_core: usize,
    memory_budget_bytes: Option<usize>,
    qp_mos: Option<std::ops::Range<usize>>,
) -> Result<MoB, FerricError> {
    let GwSystem { mol, obs, dfbs, op } = sys;
    if !matches!(rhf.spin, Spin::Restricted) {
        return Err(FerricError::General(
            "build_full_b: closed-shell only — use build_full_b_spin for U/RO/UKS".into(),
        ));
    }
    let rhf = &*rhf.retained()?;
    let spaces = rhf.orbital_spaces(mol, frozen_core)?;
    let spin = SpinOrbitals {
        c: rhf.mos_r(),
        eps_full: rhf.eps_r(),
        space: *spaces.closed_shell()?,
    };
    build_one_b((obs, dfbs, op), spin, memory_budget_bytes, qp_mos)
}

/// Build per-spin B̃^P_{mn} for an open-shell reference (UHF, ROHF, UKS).
///
/// `is_alpha = true` uses α-MOs + α-eps; `false` uses β. A ROHF/ROKS
/// reference is semi-canonicalized first
/// (`ferric_scf::semicanonical::unrestricted_reference`), as `run_u_pdep_rpa`
/// and `run_u_gw` do, so each spin uses its own `F_σ` orbitals and energies.
///
/// The occupied count of each spin is that of [`ScfResult::orbital_spaces`].
#[allow(clippy::too_many_arguments)]
pub fn build_full_b_spin(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    scf: &ScfResult,
    is_alpha: bool,
    frozen_core: usize,
    memory_budget_bytes: Option<usize>,
) -> Result<MoB, FerricError> {
    if matches!(scf.spin, Spin::Restricted) {
        return Err(FerricError::General(
            "build_full_b_spin: use build_full_b for Restricted results".into(),
        ));
    }
    let scf_view = ferric_scf::semicanonical::unrestricted_reference(mol, scf)?;
    let scf = &*scf_view.retained()?;
    let [alpha, beta] = both_spins(mol, scf, frozen_core)?;
    let spin = if is_alpha { alpha } else { beta };
    build_one_b((obs, dfbs, op), spin, memory_budget_bytes, None)
}

/// The two spin channels of a UHF-shaped `scf` (a ROHF one semi-canonicalized
/// by the caller) without padded columns.
fn both_spins<'a>(
    mol: &Molecule,
    scf: &'a ScfResult,
    frozen_core: usize,
) -> Result<[SpinOrbitals<'a>; 2], FerricError> {
    let spaces = scf.orbital_spaces(mol, frozen_core)?;
    let [alpha, beta] = spaces.alpha_beta()?;
    Ok([
        SpinOrbitals {
            c: scf.mos_a(),
            eps_full: scf.eps_a(),
            space: *alpha,
        },
        SpinOrbitals {
            c: scf.mos_b(),
            eps_full: scf.eps_b(),
            space: *beta,
        },
    ])
}

fn build_one_b(
    bases: (&PreparedBasis, &PreparedBasis, Operator),
    spin: SpinOrbitals<'_>,
    memory_budget_bytes: Option<usize>,
    qp_mos: Option<std::ops::Range<usize>>,
) -> Result<MoB, FerricError> {
    let mut built = build_mo_bs(bases, &[spin], memory_budget_bytes, qp_mos)?;
    Ok(built.pop().expect("one spin in, one MoB out"))
}

/// One MoB per spin channel of `spins`: admit and charge the `b_full`s, then
/// build the metric dressing and the AO source beside them and stream
/// ([`build_mo_bs_from_source`]).
///
/// The `b_full`s have no other tier and the AO source has (it streams from
/// disk), so they are charged first and the source gets what they leave
/// ([`ao_source_budget_beside`]). The other order held the whole AO tensor
/// first and refused budgets a spilled source runs in.
///
/// The dressing is the Cholesky factor `L⁻¹` whatever the operator:
/// `redress_eigenpotentials` (`crate::w_pdep`) back-substitutes through the
/// triangular factor, and maps an erf PDEP basis onto it
/// ([`MetricFactor::cholesky`]).
fn build_mo_bs(
    (obs, dfbs, op): (&PreparedBasis, &PreparedBasis, Operator),
    spins: &[SpinOrbitals<'_>],
    memory_budget_bytes: Option<usize>,
    qp_mos: Option<std::ops::Range<usize>>,
) -> Result<Vec<MoB>, FerricError> {
    let (naux, nbas) = (dfbs.nbasis(), obs.nbasis());
    let adm = admit_b_fulls(naux, spins, memory_budget_bytes, qp_mos)?;

    let t = crate::timing::Stage::start("gw:mo_b:metric(V^-1/2)");
    let v2c = threeindex::coulomb_metric_2c(op, dfbs)?;
    let v_inv_sqrt = MetricFactor::cholesky(&v2c)?.into_matrix()?;
    let _factor = count_factor(naux);
    t.end();

    let t = crate::timing::Stage::start("gw:mo_b:ao_source(ERI3)");
    let budget = ao_source_budget_beside(
        ferric_core::memory::resolve_budget_bytes(memory_budget_bytes),
        adm.bytes(naux),
        naux,
        adm.stream_width(nbas),
    );
    // Under `storage = "disk"` or `"recompute"` the source takes its spill tier.
    let budget = ferric_rpa::b_ov_store::ao_source_budget(budget, naux, nbas)?;
    let mut ao_src = ThreeIndexSource::build(op, obs, dfbs, budget)?;
    t.end();
    build_mo_bs_from_source(&mut ao_src, &v_inv_sqrt, spins, adm)
}

/// The `b_full`s of one build, admitted against the budget and charged to the
/// pool, not yet allocated.
struct AdmittedB {
    /// The kept rows, as active-MO indices.
    rows: std::ops::Range<usize>,
    n_act: usize,
    /// One pool charge per spin channel, moved into its [`MoB`].
    charges: Vec<ferric_core::memory::pool::Reservation>,
    /// The panels of the frozen core's exchange, when the build sums it.
    core: Option<AdmittedCore>,
}

/// The core block `(naux, n_rows, frozen_core)` of every spin, in panels of
/// `width` frozen orbitals; one panel per spin is live at a time.
struct AdmittedCore {
    width: usize,
    /// The pool charge of the live panels, released when the sums are done.
    _charge: ferric_core::memory::pool::Reservation,
}

impl AdmittedB {
    /// Bytes of every channel's `b_full` and of the live core panels.
    fn bytes(&self, naux: usize) -> usize {
        let (n_rows, spins) = (self.rows.len(), self.charges.len());
        crate::budget::b_full_rows_bytes(naux, n_rows, self.n_act)
            .saturating_mul(spins)
            .saturating_add(crate::budget::core_exchange_bytes(
                naux,
                n_rows,
                self.core_width(),
                spins,
            ))
    }

    /// Frozen orbitals per core panel; 0 when no core exchange is summed.
    fn core_width(&self) -> usize {
        self.core.as_ref().map_or(0, |c| c.width)
    }

    /// f64 per aux row of the stream's transient MO chunk: every pair's
    /// columns, and with a core panel the half-transform `(n_rows, nbas)` the
    /// two pairs of a spin share.
    fn stream_width(&self, nbas: usize) -> usize {
        let (n_rows, core) = (self.rows.len(), self.core_width());
        let shared_half = if core > 0 { n_rows * nbas } else { 0 };
        self.charges.len() * n_rows * (self.n_act + core) + shared_half
    }
}

/// Validate the row window against the spins' common active MOs, then guard and
/// charge each spin's `b_full`, before anything is allocated. A row window
/// (`qp_mos`) marks a build for a Σ driver: with a frozen core it also admits
/// the core's exchange panels.
///
/// The ceiling check (`guard_b_full_rows`) runs first: it decides whether the
/// job is admissible at all, and it is the only gate on the unbudgeted path,
/// where the pool is inert. Deleting it in favour of the pool would RELAX the
/// guard for every caller that does not install a pool -- which today is
/// every caller except the CLI. Then the shared ledger is debited (see
/// `charge_b_full` for why it is hard).
fn admit_b_fulls(
    naux: usize,
    spins: &[SpinOrbitals<'_>],
    memory_budget_bytes: Option<usize>,
    qp_mos: Option<std::ops::Range<usize>>,
) -> Result<AdmittedB, FerricError> {
    let ActiveMos { range, core } = active_mos(spins)?;
    let (frozen_core, nmo, n_act) = (range.start, range.end, range.len());
    let with_core = !core.is_empty() && qp_mos.is_some();
    // The kept rows, as active-MO indices (`None`: all of them).
    let rows = match qp_mos {
        None => 0..n_act,
        Some(r) => {
            if r.start < frozen_core {
                return Err(FerricError::General(format!(
                    "qp_mos index {} is in the frozen-core block",
                    r.start
                )));
            }
            if r.end > nmo || r.start > r.end {
                return Err(FerricError::General(format!(
                    "build_window_b: qp_mos {r:?} is not a range of the {nmo} MOs"
                )));
            }
            (r.start - frozen_core)..(r.end - frozen_core)
        }
    };
    let mut charges = Vec::with_capacity(spins.len());
    for _ in spins {
        guard_b_full_rows(naux, rows.len(), n_act, "build_full_b", memory_budget_bytes)?;
        charges.push(charge_b_full(naux, rows.len(), n_act)?);
    }
    let core = if with_core {
        let budget = ferric_core::memory::resolve_budget_bytes(memory_budget_bytes);
        Some(admit_core(
            budget,
            naux,
            (rows.len(), n_act),
            (core.len(), spins.len()),
        )?)
    } else {
        None
    };
    Ok(AdmittedB {
        rows,
        n_act,
        charges,
        core,
    })
}

/// Size and charge the core panels beside every spin's `b_full`, which are
/// charged already. The width moves no bit (`dress_b_and_core`), so it takes
/// what the process pool has free as well as what the budget leaves.
fn admit_core(
    budget: usize,
    naux: usize,
    (n_rows, n_act): (usize, usize),
    (n_core, n_spins): (usize, usize),
) -> Result<AdmittedCore, FerricError> {
    guard_core_panel(budget, naux, (n_rows, n_act))?;
    let held = crate::budget::b_full_rows_bytes(naux, n_rows, n_act).saturating_mul(n_spins);
    let free = ferric_core::memory::pool::global_reservable_bytes().unwrap_or(usize::MAX);
    let room = budget.saturating_sub(held).min(free);
    let width = crate::budget::core_exchange_width(naux, n_rows, n_core, n_spins, room);
    let _charge = ferric_core::memory::pool::reserve_global(
        &format!("GW core exchange block ({n_spins}x{naux}x{n_rows}x{width})"),
        crate::budget::core_exchange_bytes(naux, n_rows, width, n_spins),
    )?;
    Ok(AdmittedCore { width, _charge })
}

/// One spin channel's orbitals: every MO coefficient column `c`, every
/// orbital energy `eps_full`, and which of them are occupied, frozen and
/// virtual.
#[derive(Clone, Copy)]
struct SpinOrbitals<'a> {
    c: &'a Array2<f64>,
    eps_full: &'a [f64],
    space: OrbitalSpace,
}

/// The MO ranges every spin channel of one build shares.
struct ActiveMos {
    /// Correlated MOs, occupied and virtual: both orbital axes of `b_full`.
    range: std::ops::Range<usize>,
    /// [`exchange_outside`] the tensor.
    core: std::ops::Range<usize>,
}

/// The occupied orbitals that Σ_x sums and a tensor over the `held` orbitals
/// does not have: the frozen core.
fn exchange_outside(summed: AllOccupied, held: ActiveOccupied) -> std::ops::Range<usize> {
    summed.range().start..held.range().start
}

/// The common ranges of `spins`; an error when they differ (both spins share
/// one overlap, so the retained count is one) or do not fit the MO columns.
fn active_mos(spins: &[SpinOrbitals<'_>]) -> Result<ActiveMos, FerricError> {
    let of = |s: &OrbitalSpace| s.active_occupied().range().start..s.virtuals().range().end;
    let Some(first) = spins.first().map(|sp| sp.space) else {
        return Err(FerricError::General(
            "build_full_b: no spin channel to build".into(),
        ));
    };
    for sp in spins {
        sp.space.check_columns(sp.c)?;
        if of(&sp.space) != of(&first) {
            return Err(FerricError::General(
                "build_full_b: the two spins retain different numbers of MOs".into(),
            ));
        }
    }
    Ok(ActiveMos {
        range: of(&first),
        core: exchange_outside(first.all_occupied(), first.active_occupied()),
    })
}

/// Build one MoB per spin channel of `spins` from an aux-blocked AO source
/// and V^{-1/2}, in ONE pass over the source.
///
/// The streamed transform-and-dress is the shared AO→MO streamer
/// [`ferric_mp2::mo_factors::dressed_mo_blocks`], one `(c_rows, c_act)` pair
/// per spin (`c_act` the full active-MO square this function has always
/// computed, `c_rows` the kept rows of it), in its default aux chunks (the
/// bits of a separate `stream_dressed_mo_band` per spin). Its peak footprint
/// is the dressed `(naux, n_rows, n_act)` tensors of `admitted` (the caller
/// holds both spins'), plus the transient `(≤256, n_rows·n_act)` MO chunk per
/// spin, dwarfed by them.
///
/// With admitted core panels each spin has a second pair `(c_core, c_rows)`,
/// which leaves the bits of `b_full` alone. Its block is summed into the rows'
/// core exchange and dropped. Core orbitals beyond the first panel (a tight
/// budget) take further passes.
fn build_mo_bs_from_source(
    ao_src: &mut ThreeIndexSource,
    v_inv_sqrt: &Array2<f64>,
    spins: &[SpinOrbitals<'_>],
    admitted: AdmittedB,
) -> Result<Vec<MoB>, FerricError> {
    let naux = v_inv_sqrt.nrows();
    if ao_src.naux() != naux {
        return Err(FerricError::General(format!(
            "build_full_b: AO source naux {} != metric naux {naux}",
            ao_src.naux()
        )));
    }
    let AdmittedB {
        rows,
        n_act,
        charges,
        core,
    } = admitted;
    let n_rows = rows.len();
    let ActiveMos {
        range,
        core: core_mos,
    } = active_mos(spins)?;
    let mut c_acts = Vec::with_capacity(spins.len());
    for sp in spins {
        let c_act = sp.c.slice(s![.., range.clone()]).to_owned();
        // Left-hand orbitals: the kept rows only. Each kept element is the
        // same contraction as in the full square (`c_left` narrower).
        let c_rows = c_act.slice(s![.., rows.clone()]).to_owned();
        c_acts.push((c_rows, c_act));
    }
    // Frozen orbitals to sum, and how many at a time (none without a core).
    let core_panels = core.as_ref().map_or((0..0, 1), |c| (core_mos, c.width));
    let t = crate::timing::Stage::start("gw:mo_b:transform+dress");
    let (b_flats, core_sx) = dress_b_and_core(ao_src, v_inv_sqrt, spins, &c_acts, core_panels)?;
    t.end();
    let with_core = core.is_some();
    drop(core);

    spins
        .iter()
        .zip(b_flats)
        .zip(core_sx)
        .zip(charges)
        .map(|(((sp, b_flat), sx), charge)| {
            let b_full = b_flat
                .into_shape_with_order((naux, n_rows, n_act))
                .map_err(|e| FerricError::General(format!("build_full_b reshape: {e}")))?;
            Ok(MoB {
                b_full,
                rows: rows.clone(),
                v_inv_sqrt: v_inv_sqrt.clone(),
                naux,
                n_act,
                first_act: range.start,
                n_occ_act: sp.space.active_occupied().len(),
                eps_act: sp.eps_full[range.clone()].to_vec(),
                core_sigma_x: with_core.then_some(sx),
                _charge: charge,
                _factor: count_factor(naux),
                frame: None,
            })
        })
        .collect()
}

/// Each spin's dressed `(naux, n_rows·n_act)` block for its `(c_rows, c_act)`
/// of `c_acts`, and the exchange of its rows with its orbitals `core`,
/// `width` of them at a time (zeros when `core` is empty). The first panel rides
/// in the pass that makes the blocks; each further one takes its own.
///
/// Every core orbital is transformed, dressed and summed on its own (a left
/// grid of one, [`MoPair::on_left_grid`]), so `width` sets memory and passes
/// and moves no bit.
fn dress_b_and_core(
    ao_src: &mut ThreeIndexSource,
    v_inv_sqrt: &Array2<f64>,
    spins: &[SpinOrbitals<'_>],
    c_acts: &[(Array2<f64>, Array2<f64>)],
    (core, width): (std::ops::Range<usize>, usize),
) -> Result<(Vec<Array2<f64>>, Vec<Array1<f64>>), FerricError> {
    let mut dressed = |pairs: &[MoPair<'_>]| {
        with_blas_threads(opt_in_blas_threads(), || {
            dressed_mo_blocks(
                ao_src,
                v_inv_sqrt,
                pairs,
                None,
                ferric_mp2::rimp2::MO_STREAM_CHUNK,
            )
        })
    };
    // The core orbitals `o0..o0 + width`, one matrix per spin.
    let panel = |o0: usize| -> Vec<Array2<f64>> {
        let cols = o0..(o0 + width).min(core.end);
        let of = |sp: &SpinOrbitals<'_>| sp.c.slice(s![.., cols.clone()]).to_owned();
        spins.iter().map(of).collect()
    };

    let first = if core.is_empty() {
        Vec::new()
    } else {
        panel(core.start)
    };
    // A spin's two pairs are neighbours, so one half-transform is live at a time.
    let mut pairs = Vec::with_capacity(c_acts.len() + first.len());
    for (k, (l, r)) in c_acts.iter().enumerate() {
        pairs.push(MoPair::new(l, r));
        pairs.extend(first.get(k).map(|c| MoPair::on_left_grid(c, l, 1)));
    }
    let mut blocks = dressed(&pairs)?.into_iter();
    let (mut b_flats, mut core_blocks) = (Vec::new(), Vec::new());
    for _ in c_acts {
        b_flats.extend(blocks.next());
        if !core.is_empty() {
            core_blocks.extend(blocks.next());
        }
    }
    let rows = || c_acts.iter().map(|(l, _)| l);
    let mut core_sx: Vec<_> = rows().map(|l| Array1::zeros(l.ncols())).collect();
    for o0 in core.clone().step_by(width) {
        if o0 > core.start {
            let c_core = panel(o0);
            let pairs: Vec<_> = rows()
                .zip(&c_core)
                .map(|(l, c)| MoPair::on_left_grid(c, l, 1))
                .collect();
            core_blocks = dressed(&pairs)?;
        }
        for (sx, block) in core_sx.iter_mut().zip(core_blocks.drain(..)) {
            add_exchange(sx, &block);
        }
    }
    Ok((b_flats, core_sx))
}

/// `sx[r] −= Σ_P block[P, c·n_rows + r]²` for each orbital `c` of a dressed
/// block `(naux, n_c·n_rows)` in turn: the exchange of row `r` with it. One sum
/// over `P` per orbital, so a core cut into several blocks gives the same bits.
fn add_exchange(sx: &mut Array1<f64>, block: &Array2<f64>) {
    let n_rows = sx.len();
    if n_rows == 0 {
        return;
    }
    let mut sum = Array1::<f64>::zeros(n_rows);
    for c0 in (0..block.ncols()).step_by(n_rows) {
        sum.fill(0.0);
        for row in block.slice(s![.., c0..c0 + n_rows]).rows() {
            sum.zip_mut_with(&row, |x, b| *x += b * b);
        }
        *sx -= &sum;
    }
}

/// Build both α and β MoB in one shot, sharing the AO 3-index build and V^{-1/2}.
/// Returns (MoB_α, MoB_β).
pub fn build_full_b_both_spins(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    scf: &ScfResult,
    frozen_core: usize,
    memory_budget_bytes: Option<usize>,
) -> Result<(MoB, MoB), FerricError> {
    build_b_both_spins(
        GwSystem::new(mol, obs, dfbs, op),
        scf,
        frozen_core,
        memory_budget_bytes,
        None,
    )
}

/// [`build_full_b_both_spins`] restricted to the rows `qp_mos` (absolute MO
/// indices, shared by both spins); see [`build_window_b`].
pub fn build_window_b_both_spins(
    sys: GwSystem<'_>,
    scf: &ScfResult,
    frozen_core: usize,
    memory_budget_bytes: Option<usize>,
    qp_mos: std::ops::Range<usize>,
) -> Result<(MoB, MoB), FerricError> {
    build_b_both_spins(sys, scf, frozen_core, memory_budget_bytes, Some(qp_mos))
}

fn build_b_both_spins(
    sys: GwSystem<'_>,
    scf: &ScfResult,
    frozen_core: usize,
    memory_budget_bytes: Option<usize>,
    qp_mos: Option<std::ops::Range<usize>>,
) -> Result<(MoB, MoB), FerricError> {
    let GwSystem { mol, obs, dfbs, op } = sys;
    if matches!(scf.spin, Spin::Restricted) {
        return Err(FerricError::General(
            "build_full_b_both_spins: not applicable to Restricted results".into(),
        ));
    }
    // ROHF/ROKS -> semi-canonical per-spin orbitals and energies; UHF borrowed.
    let scf_view = ferric_scf::semicanonical::unrestricted_reference(mol, scf)?;
    let scf = &*scf_view.retained()?;

    // One aux-blocked AO source and ONE pass over it for both spins. α and β
    // MoBs co-reside (the caller holds both); no separate MO intermediate is
    // co-resident.
    let spins = both_spins(mol, scf, frozen_core)?;
    let [mo_b_a, mo_b_b]: [MoB; 2] =
        build_mo_bs((obs, dfbs, op), &spins, memory_budget_bytes, qp_mos)?
            .try_into()
            .map_err(|_| FerricError::General("build_b_both_spins: two spins in".into()))?;
    Ok((mo_b_a, mo_b_b))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The rotated tensor is the projection a second tensor would hold, the sum
    /// over the auxiliary index (the bare Coulomb integrals, Σ_x) is unchanged,
    /// a second rotation goes through the first, and only a complete orthonormal
    /// set rotates.
    #[test]
    fn a_rotated_tensor_is_the_projection_and_keeps_the_aux_sums() {
        use ndarray_linalg::{Eigh, UPLO};
        // 7*41 columns: several GEMM column blocks and a partial one.
        let (naux, rows, n_act) = (9usize, 7usize, 41usize);
        assert!(rotation_width(naux, 41 * 41) < 41 * 41, "one block only");
        let wave = |k: usize| ((k * 7919 % 1009) as f64 * 0.37).sin();
        let modes = |seed: usize| {
            let a = Array2::from_shape_fn((naux, naux), |(p, q)| wave(seed + p * naux + q));
            (&a + &a.t()).eigh(UPLO::Lower).unwrap().1
        };
        let mut b = Array3::from_shape_fn((naux, n_act, n_act), |(p, r, n)| {
            wave(p * 1681 + r * n_act + n)
        });
        b.slice_mut(s![.., rows.., ..]).fill(0.0);
        let make = || {
            let eps = vec![0.0; n_act];
            MoB::from_parts(b.clone(), Array2::eye(naux), naux, n_act, 0, 3, eps).unwrap()
        };
        let close = |x: &Array3<f64>, y: &Array3<f64>| {
            let worst = (x - y).iter().fold(0.0_f64, |m, d| m.max(d.abs()));
            assert!(worst < 1e-13, "{worst:e}");
        };
        let plain = make();
        let mut turned = make();
        for v in [modes(1), modes(500)] {
            let want = crate::cohsex::project_b_into_pdep(&plain, &v, None).unwrap();
            // Before the turn it is projected through the frame it is in.
            close(
                &crate::cohsex::project_b_into_pdep(&turned, &v, None).unwrap(),
                &want,
            );
            assert!(turned.rotate_to(&v).unwrap());
            close(&turned.b_full, &want);
            let m = crate::cohsex::projection(&turned, &v, None).unwrap();
            assert!(m.beside_b_full().is_none(), "a second tensor at full rank");
            for (r, n, q, l) in [(0, 0, 0, 0), (3, 40, 6, 2), (5, 11, 5, 11)] {
                let sum = |t: &Array3<f64>| -> f64 {
                    (0..naux).map(|p| t[(p, r, n)] * t[(p, q, l)]).sum()
                };
                assert!((sum(&turned.b_full) - sum(&plain.b_full)).abs() < 1e-13);
            }
        }
        let mut kept = make();
        assert!(!kept
            .rotate_to(&modes(1).slice(s![.., ..8]).to_owned())
            .unwrap());
        assert!(!kept.rotate_to(&(modes(1) * 0.99)).unwrap());
        assert_eq!(kept.b_full, b);
    }
    use ferric_core::basis;

    // NOTE: the real-env FERRIC_BLAS_THREADS=2 identity test for the wrapped
    // BLAS sites in this file lives in tests/blas_raise_identity.rs, a
    // dedicated integration-test binary: raising the process-global OpenBLAS
    // thread count inside this parallel lib test binary races other
    // BLAS-doing tests in the same process (observed as corrupted GEMM
    // output — OpenBLAS multi-thread mode is not safe against concurrent
    // callers).

    fn water_setup() -> (PreparedBasis, PreparedBasis, Operator) {
        let mol =
            Molecule::parse_xyz("3\nH2O\nO 0 0 0\nH 0 0 0.96\nH 0.93 0 -0.26\n", 0, 1).unwrap();
        let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
        let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
        (obs, dfbs, Operator::coulomb())
    }

    /// The aux-blocked (spilled, multi-block) AO source must give the bits of
    /// the in-core single-block build: the shared streamer places its dressing
    /// chunks at global aux multiples (`ferric_mp2::mo_factors`), so the
    /// source's tier never changes the sum order. Both spins of one pass must
    /// equal their one-spin builds. Uses an explicit tiny budget for the AO
    /// source (no env dependence); the MO coefficients are arbitrary — both
    /// paths consume the same C.
    #[test]
    fn blocked_build_matches_incore() {
        let (obs, dfbs, op) = water_setup();
        let nbas = obs.nbasis();
        let v2c = threeindex::coulomb_metric_2c(op, &dfbs).unwrap();
        let v_inv_sqrt = ferric_mp2::rimp2::cholesky_inverse_sqrt(&v2c).unwrap();

        // Arbitrary well-conditioned C: identity + small off-diagonal ramp.
        let mut c = Array2::<f64>::eye(nbas);
        for i in 0..nbas {
            for j in 0..nbas {
                c[(i, j)] += 0.01 * ((i + 2 * j) % 7) as f64;
            }
        }
        let c2 = c.mapv(|x| 0.9 * x) + 0.02;
        let eps: Vec<f64> = (0..nbas).map(|k| -1.0 + 0.1 * k as f64).collect();
        let spin = |c| SpinOrbitals {
            c,
            eps_full: &eps,
            // A frozen core exercises the active-block slicing too.
            space: OrbitalSpace::checked(5, nbas, 1).unwrap(),
        };
        let build = |src: &mut ThreeIndexSource, spins: &[SpinOrbitals<'_>]| {
            let adm = admit_b_fulls(src.naux(), spins, None, Some(2..9)).unwrap();
            build_mo_bs_from_source(src, &v_inv_sqrt, spins, adm).unwrap()
        };

        // In-core: single aux block.
        let mut src_full = ThreeIndexSource::build(op, &obs, &dfbs, usize::MAX).unwrap();
        assert_eq!(src_full.n_blocks(), 1);
        let full = build(&mut src_full, &[spin(&c)]);
        let full2 = build(&mut src_full, &[spin(&c2)]);

        // Spilled: ~3 aux rows per block, both spins in one pass.
        let tiny = nbas * nbas * 8 * 3;
        let mut src_tiny = ThreeIndexSource::build(op, &obs, &dfbs, tiny).unwrap();
        assert!(src_tiny.n_blocks() > 1, "expected multi-block spill");
        let both = build(&mut src_tiny, &[spin(&c), spin(&c2)]);

        let same = |a: &MoB, b: &MoB| {
            let core = |m: &MoB| -> Vec<u64> {
                let sx = m.core_sigma_x().unwrap().expect("a frozen core");
                sx.iter().map(|x| x.to_bits()).collect()
            };
            core(a) == core(b)
                && a.b_full.dim() == b.b_full.dim()
                && a.b_full
                    .iter()
                    .zip(b.b_full.iter())
                    .all(|(x, y)| x.to_bits() == y.to_bits())
        };
        assert!(
            same(&full[0], &both[0]),
            "spilled alpha differs from in-core"
        );
        assert!(
            same(&full2[0], &both[1]),
            "spilled beta differs from in-core"
        );
        assert!(
            !same(&both[0], &both[1]),
            "the two spins must differ (vacuity)"
        );
        assert_eq!(both[0].rows, 1..8);
        assert_eq!(full[0].n_occ_act, 4);
        assert_eq!(full[0].eps_act, both[0].eps_act);
    }

    /// The core's part of Σ_x: the same bits whatever panel width the budget
    /// gives, equal to the sum over the core
    /// columns of an all-electron build, and `b_full` keeps its bits when the
    /// core pair is streamed beside it.
    #[test]
    fn core_exchange_is_the_core_columns_of_the_all_electron_tensor() {
        let (obs, dfbs, op) = water_setup();
        let (nbas, naux) = (obs.nbasis(), dfbs.nbasis());
        let v2c = threeindex::coulomb_metric_2c(op, &dfbs).unwrap();
        let v_inv_sqrt = ferric_mp2::rimp2::cholesky_inverse_sqrt(&v2c).unwrap();
        let mut c = Array2::<f64>::eye(nbas);
        for ((i, j), x) in c.indexed_iter_mut() {
            *x += 0.01 * ((i + 2 * j) % 7) as f64;
        }
        let eps = vec![0.0; nbas];
        let spins = |fc: usize| {
            [SpinOrbitals {
                c: &c,
                eps_full: &eps,
                space: OrbitalSpace::checked(5, nbas, fc).unwrap(),
            }]
        };
        let fc = 3;
        let mut src = ThreeIndexSource::build(op, &obs, &dfbs, usize::MAX).unwrap();
        let mut build = |fc: usize, budget: Option<usize>, rows: Option<_>| {
            let spins = spins(fc);
            let adm = admit_b_fulls(naux, &spins, budget, rows).unwrap();
            let width = adm.core_width();
            let b = build_mo_bs_from_source(&mut src, &v_inv_sqrt, &spins, adm).unwrap();
            (width, b.into_iter().next().unwrap())
        };
        let (n_rows, n_act) = (nbas - fc, nbas - fc);
        let b_full = crate::budget::b_full_rows_bytes(naux, n_rows, n_act);
        let orbital = crate::budget::core_exchange_bytes(naux, n_rows, 1, 1);

        let (w0, plain) = build(fc, None, None);
        assert_eq!(w0, 0, "a build without a row window sums no core");
        assert!(plain.core_sigma_x().is_err(), "and says so when asked");
        let (_, all) = build(0, None, Some(0..nbas));
        assert!(all.core_sigma_x().unwrap().is_none());

        let mut first: Option<Vec<u64>> = None;
        for (width, budget) in [
            (3, usize::MAX),
            (2, b_full + 4 * orbital),
            (1, b_full + orbital),
        ] {
            let (w, got) = build(fc, Some(budget), Some(fc..nbas));
            assert_eq!(w, width, "core panel width at {budget} bytes");
            assert!(got
                .b_full
                .iter()
                .zip(plain.b_full.iter())
                .all(|(x, y)| x.to_bits() == y.to_bits()));
            let sx = got.core_sigma_x().unwrap().unwrap();
            let bits: Vec<u64> = sx.iter().map(|x| x.to_bits()).collect();
            assert_eq!(&bits, first.get_or_insert(bits.clone()), "width {width}");
            for (r, &x) in sx.iter().enumerate() {
                let want: f64 = -all
                    .b_full
                    .slice(s![.., fc + r, ..fc])
                    .iter()
                    .map(|b| b * b)
                    .sum::<f64>();
                assert!(
                    (x - want).abs() < 1e-11 * want.abs().max(1.0),
                    "row {r}, width {width}: {x} vs {want}"
                );
            }
            assert!(sx.iter().any(|x| x.abs() > 1e-3), "vacuous core exchange");
        }
        let short = admit_b_fulls(naux, &spins(fc), Some(b_full + orbital - 1), Some(fc..nbas));
        assert!(short.is_err(), "one byte short of one core orbital");
    }

    /// Σ_x sums the occupied orbitals the tensor leaves out and no others:
    /// none without a frozen core, the frozen ones with it.
    #[test]
    fn exchange_outside_the_tensor_is_the_frozen_core() {
        for fc in [0, 1, 3] {
            let s = OrbitalSpace::checked(5, 24, fc).unwrap();
            let core = exchange_outside(s.all_occupied(), s.active_occupied());
            assert_eq!(core, 0..fc);
            assert_eq!(core.len() + s.active_occupied().len(), 5);
        }
    }

    /// Two spins over different numbers of MOs share no tensor shape.
    #[test]
    fn spins_with_different_mo_counts_are_refused() {
        let (c, eps) = (Array2::<f64>::eye(6), [0.0; 6]);
        let spin = |nmo| SpinOrbitals {
            c: &c,
            eps_full: &eps,
            space: OrbitalSpace::checked(2, nmo, 1).unwrap(),
        };
        let m = active_mos(&[spin(6), spin(6)]).unwrap();
        assert_eq!((m.range, m.core), (1..6, 0..1));
        assert!(active_mos(&[spin(6), spin(5)]).is_err());
        assert!(active_mos(&[spin(7)]).is_err(), "7 MOs in 6 columns");
        assert!(active_mos(&[]).is_err());
    }

    /// The budget guard must reject a b_full that exceeds the byte budget and
    /// pass one that fits, with the GB numbers in the message.
    #[test]
    fn b_full_budget_guard() {
        // 100 aux × 50² act × 8 B = 2 MB.
        let need = b_full_bytes(100, 50);
        assert_eq!(need, 100 * 50 * 50 * 8);
        assert!(guard_b_full_at(need, 100, (50, 50), "test").is_ok());
        let err = guard_b_full_at(need - 1, 100, (50, 50), "test").unwrap_err();
        let msg = format!("{err}");
        // The message says "the memory budget" rather than naming
        // `FERRIC_ERI3_BUDGET_GB`, because the ceiling is not env-only:
        // `guard_b_full` takes the caller's explicit
        // `GwConfig::memory_budget_bytes` and only falls back to the env /
        // cgroup / RAM-auto chain when that is `None`. Naming one env var would
        // be misleading when a config budget sets it.
        assert!(
            msg.contains("memory budget") && msg.contains("100×50×50"),
            "unexpected guard message: {msg}"
        );
    }

    /// `guard_b_full` must honour the caller's explicit ceiling.
    ///
    /// It resolved `resolve_budget_bytes(None)` unconditionally, which
    /// DISCARDS `GwConfig::memory_budget_bytes` and substitutes the env /
    /// cgroup / RAM-auto-detected value (~0.8× available RAM). A run pinned to
    /// 4 GB was therefore gated at ~18 GB on a 23 GB box and the pin did
    /// nothing. Same defect and same fix as
    /// `ferric_rpa::properties::pdep_polarizability_static`.
    ///
    /// naux = 100, n_act = 50 → 100·50·50·8 = 2 MB. Under a 1 kB explicit
    /// ceiling it must fail; under a 1 GB ceiling it must pass. Both directions
    /// are asserted, because a guard that always fails is as broken as one that
    /// always passes.
    #[test]
    fn guard_b_full_honours_the_caller_budget_rather_than_discarding_it() {
        let err = guard_b_full(100, 50, "test", Some(1_000))
            .expect_err(
                "an explicit 1 kB ceiling was ignored — the budget is not reaching \
                         the guard",
            )
            .to_string();
        assert!(err.contains("b_full"), "must name the tensor: {err}");
        assert!(err.contains("100×50×50"), "must name the shape: {err}");
        assert!(
            guard_b_full(100, 50, "test", Some(1_000_000_000)).is_ok(),
            "an ample 1 GB budget must not refuse a 2 MB tensor — an over-estimating \
             guard is also a bug"
        );
    }
}
