//! Closed-shell linear-response XC kernel in the particle–hole `(ia)` space —
//! the `(ia|f_xc|jb)` block that TDA-DFT and Casida TDDFT add to their A (and,
//! for Casida, B) matrices — for singlet (`f_αα + f_αβ`) and `M_S = 0` triplet
//! (`f_αα − f_αβ`) excitations ([`ResponseSpin`](crate::lr_kernel::ResponseSpin)).
//!
//! This is the ONE implementation of that block. It lives here, in the crate
//! that owns the kernels, so that every response driver shares it:
//!
//!   * `ferric_gw::tddft::run_tda_dft` — the library-only TDA-DFT path whose
//!     result is cross-checked against PySCF `tddft.TDA`
//!     (`crates/ferric-gw/tests/tda_dft_vs_pyscf.rs`); this code was moved here
//!     from that module unchanged;
//!   * `ferric_tddft::run_tddft` — the user-facing CLI `tda`/`tddft` and Python
//!     `run_tddft` path, which until this module existed had a TODO where this
//!     block belongs and returned kernel-less numbers for KS references.
//!
//! # The two pieces
//!
//! [`resolve_singlet_response_xc`](crate::lr_kernel::resolve_singlet_response_xc) decides whether a functional HAS a kernel
//! ferric can apply, and what exact-exchange fraction goes on the `−c_HF` K-like
//! terms. It hard-refuses (never silently degrades) every functional whose
//! response would be incomplete: VV10-carrying functionals (the nonlocal
//! response is not in the kernel) and range-separated hybrids (for drivers
//! that do not build the long-range exchange term; [`resolve_response_xc`](crate::lr_kernel::resolve_response_xc)
//! accepts them and returns the CAM coefficients for a driver that does).
//! LDA, GGA, global hybrids and τ-only meta-GGAs (SCAN / r2SCAN / TPSS) pass.
//!
//! [`singlet_fxc_ov_block`](crate::lr_kernel::singlet_fxc_ov_block) builds `K_{ia,jb} = (ia| f_αα + f_αβ |jb)` from a
//! [`SingletKernel`](crate::lr_kernel::SingletKernel): the validated
//! [`GgaFxcKernel`](crate::fxc::GgaFxcKernel) AO operator, or the τ-only
//! [`MggaFxcKernel`](crate::fxc::MggaFxcKernel) for a meta-GGA. With real orbitals
//! `(ia|f_xc|jb) = (ia|f_xc|bj)`, so the SAME block enters A and B:
//!
//! ```text
//!   A_{ia,jb} += K_{ia,jb}
//!   B_{ia,jb} += K_{ia,jb}
//! ```
//!
//! which is exactly PySCF `tdscf.rhf.get_ab`'s `a += iajb; b += iajb` (its
//! `iajb` carries the spin-summation factor 2, and K here equals that `iajb` —
//! pinned numerically against PySCF, see below).
//!
//! # The adapter
//!
//! Each kernel is an AO-density-matrix → AO-potential operator: given a
//! spin-resolved perturbation (δD_α, δD_β) at a reference density it returns
//! (δV_α, δV_β). Feeding δD_α = δD_β = the (symmetrized) AO transition density
//! of pair `jb` makes δV_α = ∫(f_αα + f_αβ) δρ, the singlet combination, and
//! `K[:, jb] = C_occᵀ δV_α C_vir`. The triplet block feeds δD_β = −δD_α and
//! keeps δV_α = ∫(f_αα − f_αβ) δρ, with the same normalization
//! (`book/src/19-tddft/05-triplets.md#triplets-spin-blocks`). The factor is not asserted from
//! theory — it
//! is pinned against PySCF `tddft.TDA` by `ferric-gw/tests/tda_dft_vs_pyscf.rs`
//! (LDA/PBE/B3LYP water, 1.0e-3 eV) and against PySCF `TDA`/`TDDFT` by
//! `ferric-tddft/tests/validation_tddft.rs`.

use crate::ao_grid::{
    collect_shells, eval_basis_and_grad_on_points_unchecked, nbasis, LocatedShell,
};
use crate::density_on_grid::{eval_density_uks, eval_tau_closed, UksDensityGrid};
use crate::fxc::{
    kernel_grid, point_hessians, spin_coefficients, AoCharge, FxcKernelError, GgaFxcKernel,
    MggaFxcKernel, MggaFxcReference,
};
use crate::grid::{AtomicGridConfig, GridPoint};
use crate::libxc::{xc_def_from_name_nspin, FunctionalFamily, XcDef};
use crate::vxc::{above_density_floor, DensityFloor};
use ferric_core::basis::BasisSet;
use ferric_core::mol::Molecule;
use ferric_core::FerricError;
use ndarray::{s, Array2, Array3, ArrayView2, ArrayView3};
use rayon::prelude::*;

mod unrestricted;
pub use unrestricted::{SpinOrbitals, UksKernel, UksOvFxc};

/// Relative `(ia)`-block asymmetry above which [`singlet_fxc_ov_block`]'s
/// result must be REJECTED rather than symmetrized.
///
/// The kernel's AO operator is symmetric by construction, so the `(ia)` block
/// must be too up to grid round-off. The GGA transition-density bug this guard
/// caught showed up at 3.1e-2 relative, five orders above it.
pub const FXC_BLOCK_ASYMMETRY_TOL: f64 = 1e-8;

/// The spin of a closed-shell response: which combination of the
/// spin-resolved kernel a block carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ResponseSpin {
    /// `f_αα + f_αβ` (δD_β = δD_α).
    #[default]
    Singlet,
    /// The `M_S = 0` triplet, `f_αα − f_αβ` (δD_β = −δD_α).
    Triplet,
}

impl ResponseSpin {
    /// `"singlet"` or `"triplet"` (case-insensitive); anything else is an
    /// error.
    pub fn parse_config_str(s: &str) -> Result<Self, FerricError> {
        match s.to_ascii_lowercase().as_str() {
            "singlet" => Ok(Self::Singlet),
            "triplet" => Ok(Self::Triplet),
            other => Err(FerricError::General(format!(
                "response spin '{other}' is not one of \"singlet\", \"triplet\""
            ))),
        }
    }

    /// Lower-case name, as the config key spells it.
    pub fn name(self) -> &'static str {
        match self {
            Self::Singlet => "singlet",
            Self::Triplet => "triplet",
        }
    }
}

/// A functional that passed [`resolve_response_xc`]: its exact-exchange
/// coefficients and the (nspin = 2) XC definition for [`SingletKernel::new`].
#[derive(Debug)]
pub struct ResponseXc {
    /// Exact-exchange fraction of the full Coulomb operator: the global-hybrid
    /// mix, or the CAM short-range coefficient `c_sr` (0 for a pure
    /// functional).
    pub c_sr: f64,
    /// Long-range (erf) exact-exchange fraction `c_lr`; equal to `c_sr`
    /// unless the functional is range-separated with `omega != 0`.
    pub c_lr: f64,
    /// Range-separation parameter ω (Bohr⁻¹); 0 when not range-separated.
    pub omega: f64,
    /// Spin-resolved XC definition, ready for [`SingletKernel::new`].
    pub xc_kernel: XcDef,
}

/// A functional that passed [`resolve_singlet_response_xc`]: its exact-exchange
/// fraction and the (nspin = 2) XC definition for [`SingletKernel::new`].
#[derive(Debug)]
pub struct SingletResponseXc {
    /// Exact-exchange fraction for the `−c_HF (ij|ab)` (A) and `−c_HF (ib|aj)`
    /// (B) terms. Same resolution order as the SCF's `KMix`: the CAM
    /// short-range coefficient (ω = 0 is enforced, so it equals the long-range
    /// one), else the global-hybrid mix, else 0.
    pub c_hf: f64,
    /// Spin-resolved XC definition, ready for [`SingletKernel::new`] (which
    /// consumes it).
    pub xc_kernel: XcDef,
}

/// The spin-resolved f_xc kernel of a restricted reference, with its
/// reference state: GGA-family (LDA / GGA / global hybrid) or τ-only
/// meta-GGA. Built at D_α = D_β = ½D.
#[derive(Debug)]
pub enum SingletKernel {
    /// No meta-GGA component: the GGA kernel (which also covers LDA and
    /// global-hybrid semilocal parts).
    Gga {
        /// The kernel and its grid / AO data.
        kernel: GgaFxcKernel,
        /// Reference α/β densities at D_α = D_β.
        reference: Box<UksDensityGrid>,
    },
    /// At least one meta-GGA component: the τ-only meta-GGA kernel.
    Mgga {
        /// The kernel and its grid / AO data.
        kernel: MggaFxcKernel,
        /// Reference per-point Hessians, gradients and density-floor mask at
        /// D_α = D_β.
        reference: Box<MggaFxcReference>,
    },
}

impl SingletKernel {
    /// Build the kernel for `def` (from [`resolve_singlet_response_xc`]) on
    /// `grid` — the reference SCF's grid — at the restricted reference
    /// `d_alpha` (= D_α = D_β).
    pub fn new(
        mol: &Molecule,
        bs: &BasisSet,
        def: XcDef,
        grid: &AtomicGridConfig,
        d_alpha: &Array2<f64>,
    ) -> Result<Self, String> {
        let points = kernel_grid(mol, grid)?;
        Ok(Self::on_grid(
            mol,
            bs,
            def,
            points,
            d_alpha,
            AoCharge::GATE,
        )?)
    }

    /// [`new`](Self::new) on a grid from [`kernel_grid`], the AO planes
    /// charged per `charge`: a caller that plans the kernel's memory
    /// ([`dense_kernel_ao_elems`](crate::fxc::dense_kernel_ao_elems) on this
    /// grid) builds the grid first.
    pub fn on_grid(
        mol: &Molecule,
        bs: &BasisSet,
        def: XcDef,
        points: Vec<GridPoint>,
        d_alpha: &Array2<f64>,
        charge: AoCharge,
    ) -> Result<Self, FxcKernelError> {
        if def
            .funcs
            .iter()
            .any(|f| f.family() == FunctionalFamily::MetaGga)
        {
            let kernel = MggaFxcKernel::on_grid(mol, bs, def, points, charge)?;
            let reference = Box::new(kernel.reference_restricted(d_alpha, d_alpha)?);
            Ok(Self::Mgga { kernel, reference })
        } else {
            let kernel = GgaFxcKernel::on_grid(mol, bs, def, points, charge)?;
            let reference = Box::new(kernel.reference_density(d_alpha, d_alpha));
            Ok(Self::Gga { kernel, reference })
        }
    }

    /// `f64` elements of the AO values and gradients this kernel holds.
    pub fn ao_elems(&self) -> usize {
        let (_, _, chi, dchi) = self.grid_data();
        chi.len() + dchi.len()
    }

    /// The functional, grid and AO values (`(nbf, npts)`) and gradients
    /// (`(3, nbf, npts)`) this kernel integrates with.
    fn grid_data(&self) -> (&XcDef, &[GridPoint], &Array2<f64>, &Array3<f64>) {
        match self {
            Self::Gga { kernel, .. } => (&kernel.xc, &kernel.grid, &kernel.chi, &kernel.dchi),
            Self::Mgga { kernel, .. } => (&kernel.xc, &kernel.grid, &kernel.chi, &kernel.dchi),
        }
    }

    /// (δV_α, δV_β) for the perturbation (δD_α, δD_β).
    pub fn apply(&self, dd_a: &Array2<f64>, dd_b: &Array2<f64>) -> (Array2<f64>, Array2<f64>) {
        match self {
            Self::Gga { kernel, reference } => {
                kernel.apply_with_ref_restricted(reference, dd_a, dd_b)
            }
            Self::Mgga { kernel, reference } => kernel.apply_with_ref(reference, dd_a, dd_b),
        }
    }
}

/// Decide whether `name` has a complete response kernel in ferric, and
/// resolve its exact-exchange coefficients, range separation included.
///
/// `caller` prefixes every error message so the user sees which driver
/// refused. The caller must assemble the long-range exchange term
/// `(c_lr − c_sr) K[erf(ω r)/r]` when `omega != 0`; a driver that does not
/// uses [`resolve_singlet_response_xc`], which refuses those functionals.
///
/// # Errors
///
/// A hard error, never a warning, for:
///   * an unknown functional name;
///   * a functional carrying VV10 nonlocal correlation (its response is not in
///     the kernel — the excitation energies would silently omit it);
///   * a meta-GGA component libxc has no second derivative for.
pub fn resolve_response_xc(name: &str, caller: &str) -> Result<ResponseXc, FerricError> {
    // nspin = 2: the kernel is spin-resolved (that IS its API), and the
    // singlet / triplet combinations are extracted by feeding δD_β = ±δD_α.
    let probe = xc_def_from_name_nspin(name, 2)
        .map_err(|e| FerricError::General(format!("{caller}: xc '{name}': {e:?}")))?;

    if probe.vv10.is_some() {
        return Err(FerricError::General(format!(
            "{caller}: functional '{name}' carries VV10 nonlocal correlation, whose \
             linear response is NOT in ferric's f_xc kernel — the excitation energies \
             would silently omit it. Refused; use a functional without VV10."
        )));
    }
    if probe
        .funcs
        .iter()
        .any(|f| f.family() == FunctionalFamily::MetaGga && !f.has_fxc())
    {
        return Err(FerricError::General(format!(
            "{caller}: functional '{name}' is a meta-GGA without a libxc second \
             derivative, so the tau f_xc response term cannot be built. Refused rather \
             than returning excitation energies without it."
        )));
    }

    let (c_sr, c_lr, omega) = match probe.cam {
        Some(cam) if cam.omega != 0.0 => (cam.c_sr, cam.c_lr, cam.omega),
        // ω = 0: erf(0) = 0, so only the short-range (= full) term remains.
        Some(cam) => (cam.c_sr, cam.c_sr, 0.0),
        None => {
            let mix = probe.b3lyp_mix.unwrap_or(0.0);
            (mix, mix, 0.0)
        }
    };
    Ok(ResponseXc {
        c_sr,
        c_lr,
        omega,
        xc_kernel: probe,
    })
}

/// [`resolve_response_xc`] for a driver that builds only the full-Coulomb
/// exchange term: range-separated hybrids (`omega != 0`) are refused.
///
/// `caller` prefixes every error message so the user sees which driver
/// refused.
///
/// # Errors
///
/// Those of [`resolve_response_xc`], plus a range-separated hybrid — the
/// long-range exact-exchange response needs erf-attenuated integrals this
/// caller does not build.
pub fn resolve_singlet_response_xc(
    name: &str,
    caller: &str,
) -> Result<SingletResponseXc, FerricError> {
    let r = resolve_response_xc(name, caller)?;
    if r.omega != 0.0 {
        return Err(FerricError::General(format!(
            "{caller}: functional '{name}' is range-separated (omega = {}); this driver \
             does not assemble the long-range exact-exchange response term, so the \
             excitation energies would be wrong. Refused; use a pure functional or \
             a global hybrid (the user-facing TDA/TDDFT handles range separation).",
            r.omega
        )));
    }
    Ok(SingletResponseXc {
        c_hf: r.c_sr,
        xc_kernel: r.xc_kernel,
    })
}

/// Build the singlet f_xc coupling block `K_{ia,jb} = (ia| f_αα + f_αβ |jb)` in
/// the active `(ia)` space, via the [`SingletKernel`] AO adapter.
///
/// Index convention: row/column `ia = i*nvir + a` with `i` in
/// `first_act..nocc_total` (local `0..nocc`) and `a` in
/// `nocc_total..nocc_total+nvir` (local `0..nvir`) of `mo_coeff`'s columns.
///
/// Returns `(K_sym, asym_rel)`: the symmetrized block and the relative
/// asymmetry of the raw one. Callers MUST reject `asym_rel >
/// FXC_BLOCK_ASYMMETRY_TOL` — a large asymmetry means the adapter, not the
/// grid, is wrong, and symmetrizing would hide it.
///
/// Cost: `nocc·nvir` kernel applications. That is deliberate — it reuses the
/// already-validated kernel unmodified rather than re-deriving the grid-space
/// contraction. Peak memory is two `(n, n)` matrices (raw + symmetrized).
pub fn singlet_fxc_ov_block(
    kernel: &SingletKernel,
    mo_coeff: &Array2<f64>,
    first_act: usize,
    nocc_total: usize,
    nocc: usize,
    nvir: usize,
) -> (Array2<f64>, f64) {
    fxc_ov_block(
        kernel,
        ResponseSpin::Singlet,
        mo_coeff,
        first_act,
        nocc_total,
        nocc,
        nvir,
    )
}

/// [`singlet_fxc_ov_block`] for either spin: `K_{ia,jb} = (ia| f_αα ± f_αβ |jb)`,
/// `+` for [`ResponseSpin::Singlet`] (the same block), `−` for
/// [`ResponseSpin::Triplet`] (the β perturbation is `−δD`).
pub fn fxc_ov_block(
    kernel: &SingletKernel,
    spin: ResponseSpin,
    mo_coeff: &Array2<f64>,
    first_act: usize,
    nocc_total: usize,
    nocc: usize,
    nvir: usize,
) -> (Array2<f64>, f64) {
    let n = nocc * nvir;
    let orbo = mo_coeff.slice(s![.., first_act..nocc_total]).to_owned();
    let orbv = mo_coeff
        .slice(s![.., nocc_total..(nocc_total + nvir)])
        .to_owned();

    let mut k = Array2::<f64>::zeros((n, n));
    for j in 0..nocc {
        let cj = orbo.column(j);
        for b in 0..nvir {
            let cb = orbv.column(b);
            // δD = ½(C_j C_bᵀ + C_b C_jᵀ), EXPLICITLY SYMMETRIZED.
            //
            // The raw outer product `C_j C_bᵀ` is fine for LDA and WRONG for
            // GGA: the gradient terms contract against ∇δD, and
            // ∇(C_j C_bᵀ) ≠ ∇(C_b C_jᵀ), so the antisymmetric part of δD leaks
            // into δV through the σ = |∇ρ|² coupling.
            //
            // MEASURED on water/STO-3G/PBE: the raw outer product gives an
            // (ia)-block asymmetry of 3.1e-2 relative — five orders of
            // magnitude above FXC_BLOCK_ASYMMETRY_TOL. Symmetrizing drops the
            // asymmetry under the guard and brings PBE excitation energies to
            // 1.0e-3 eV of PySCF `tddft.TDA`. LDA is unchanged by this.
            let dd = {
                let mut m = Array2::<f64>::zeros((cj.len(), cj.len()));
                for (mu, &x) in cj.iter().enumerate() {
                    for (nu, &y) in cb.iter().enumerate() {
                        m[(mu, nu)] = 0.5 * x * y;
                    }
                }
                for (nu, &y) in cb.iter().enumerate() {
                    for (mu, &x) in cj.iter().enumerate() {
                        m[(nu, mu)] += 0.5 * y * x;
                    }
                }
                m
            };
            let (dv_a, _dv_b) = match spin {
                ResponseSpin::Singlet => kernel.apply(&dd, &dd),
                ResponseSpin::Triplet => kernel.apply(&dd, &(-&dd)),
            };
            // K[:, jb] = C_occ^T δV_α C_vir, flattened as ia = i*nvir + a.
            let block = orbo.t().dot(&dv_a).dot(&orbv); // (nocc, nvir)
            let jb = j * nvir + b;
            for i in 0..nocc {
                for a in 0..nvir {
                    k[(i * nvir + a, jb)] = block[(i, a)];
                }
            }
        }
    }

    // Symmetry diagnostic: max |K − Kᵀ| relative to max |K|.
    let scale = k.iter().fold(0.0_f64, |m, &x| m.max(x.abs())).max(1e-30);
    let mut asym = 0.0_f64;
    for p in 0..n {
        for q in 0..n {
            asym = asym.max((k[(p, q)] - k[(q, p)]).abs());
        }
    }
    let asym_rel = asym / scale;
    let k_sym = 0.5 * (&k + &k.t());
    (k_sym, asym_rel)
}

/// Grid points per block of [`SingletOvFxc`]. A block's MO values and its
/// per-vector scratch are a few `(nvec·nocc, 256)` arrays, small enough to stay
/// in cache-sized GEMM panels.
const OV_BLOCK_PTS: usize = 256;

/// Reduction groups of [`SingletOvFxc::apply`]. The groups are contiguous
/// block ranges fixed by the block count alone, and their partials are summed
/// in group order ([`fold_groups_in_bands`]), so the product depends on
/// neither the rayon thread count nor the memory budget.
const OV_REDUCE_GROUPS: usize = 64;

/// Form the partials `make(0) … make(ngroups − 1)` in parallel and hand them
/// to `fold` in ascending group order, holding at most one band of partials of
/// `partial_bytes` each at a time.
///
/// The band width comes from the memory budget, never from the thread count:
/// a quarter of what the process memory pool has free (of the resolved budget
/// when none is installed), divided by `partial_bytes`, between 1 and
/// `ngroups`. The band's partials are charged to the pool while they live.
/// A band of one partial (the budget holds no more) still runs, serially, and
/// is reported through [`ferric_core::memory::warn_width_collapsed`].
///
/// The fold order is `0, 1, …, ngroups − 1` whatever the width, so a result
/// folded this way is bitwise the same at every width and thread count.
pub fn fold_groups_in_bands<T, M, F>(
    label: &'static str,
    ngroups: usize,
    partial_bytes: usize,
    make: M,
    fold: F,
) where
    T: Send,
    M: Fn(usize) -> T + Sync + Send,
    F: FnMut(T),
{
    let pool = ferric_core::memory::pool::global();
    fold_groups_within(
        label,
        ngroups,
        partial_bytes,
        pool.as_ref(),
        || ferric_core::memory::resolve_budget_bytes(None),
        make,
        fold,
    );
}

/// [`fold_groups_in_bands`] against `pool` (`None`: no pool installed, the
/// width then comes from `budget()`).
fn fold_groups_within<T, M, F>(
    label: &'static str,
    ngroups: usize,
    partial_bytes: usize,
    pool: Option<&ferric_core::memory::pool::MemoryPool>,
    budget: impl FnOnce() -> usize,
    make: M,
    mut fold: F,
) where
    T: Send,
    M: Fn(usize) -> T + Sync + Send,
    F: FnMut(T),
{
    use ferric_core::memory::{pool::Reservation, transient_share, Share};
    let free = pool.map_or_else(budget, |p| p.available_bytes());
    let share = transient_share(free, Share::Quarter);
    let full = ngroups.max(1);
    let width = (share / partial_bytes.max(1)).clamp(1, full);
    if width == 1 && full > 1 {
        ferric_core::memory::warn_width_collapsed(
            label,
            width,
            full,
            share,
            "the reduction partials are formed one at a time (the result is unchanged)",
        );
    }
    let live = width.saturating_mul(partial_bytes);
    let _charge = pool
        .and_then(|p| p.try_reserve(label, live))
        .unwrap_or_else(|| Reservation::inert(label));
    for lo in (0..ngroups).step_by(width) {
        let hi = (lo + width).min(ngroups);
        let band: Vec<T> = (lo..hi).into_par_iter().map(&make).collect();
        for p in band {
            fold(p);
        }
    }
}

/// One block of grid points: occupied and virtual MO values (and gradients)
/// there, and the restricted kernel coefficients of
/// [`restricted_coefficients`](crate::fxc::restricted_coefficients), quadrature
/// weight folded in and zero below the density floor.
struct OvBlock {
    /// `φ_i(r_g)`, `(nocc, nb)`.
    phi_o: Array2<f64>,
    /// `φ_a(r_g)`, `(nvir, nb)`.
    phi_v: Array2<f64>,
    /// `∂_x φ_i`, `∂_y φ_i`, `∂_z φ_i`; empty for a pure LDA.
    dphi_o: Vec<Array2<f64>>,
    /// The same for the virtuals.
    dphi_v: Vec<Array2<f64>>,
    /// `(δρ, g·∇δρ, δτ)` coefficients of u.
    cu: Vec<[f64; 3]>,
    /// `(δρ, g·∇δρ, δτ)` coefficients of `2δv_σαα + δv_σαβ`.
    cs: Vec<[f64; 3]>,
    /// `(δρ, g·∇δρ, δτ)` coefficients of t.
    ct: Vec<[f64; 3]>,
    /// ∇δρ coefficient of w, `2v_σαα + v_σαβ`.
    gam: Vec<f64>,
    /// Reference `g = ∇ρ_α`.
    grad: Vec<[f64; 3]>,
}

/// Matrix-free f_xc product in the `(ia)` space: `y = K x` with `K` the block
/// [`fxc_ov_block`] builds for the operator's [`ResponseSpin`] (singlet unless
/// built by [`SingletOvFxc::new_with_spin`]), for a block of vectors at once.
///
/// # Same kernel, contracted in the MO basis
///
/// For `x` the AO perturbation is `δD = Σ_jb x_jb ½(C_j C_bᵀ + C_b C_jᵀ)`, and
/// `(K x)_ia = (C_occᵀ δV[δD] C_vir)_ia` by linearity, `δV` the
/// [`SingletKernel`]'s α response at δD_α = δD_β = δD. With MO values on the
/// grid, `φ_p = Σ_μ C_μp χ_μ`, the perturbation density and its derivatives
/// are
///
/// ```text
///   δρ = Σ_jb x_jb φ_j φ_b,   ∇δρ = Σ_jb x_jb ∇(φ_j φ_b),   δτ = ½ Σ_jb x_jb ∇φ_j·∇φ_b
/// ```
///
/// and the kernel's back-projection `Σ_g [u χχ + w·∇(χχ) + ½ t ∇χ·∇χ]`
/// transforms to
///
/// ```text
///   (K x)_ia = Σ_g [u φ_i φ_a + w·(φ_i ∇φ_a + ∇φ_i φ_a) + ½ t ∇φ_i·∇φ_a]
/// ```
///
/// with the point coefficients `u = c_u·(δρ, g·∇δρ, δτ)`, `t = c_t·(...)`,
/// `w = (c_s·(...)) g + γ ∇δρ` of the restricted regrouping
/// `crate::fxc::restricted_coefficients` (pinned against the spin-resolved
/// `linearize_point` that both dense kernels apply). The Hessians come from
/// `crate::fxc::point_hessians`, the meta-GGA kernel's evaluator, which on a
/// τ-free functional is the GGA kernel (`mgga_kernel_on_gga_functional_equals_gga_kernel`).
/// The density floor is the restricted one both dense kernels use: a point is
/// live where `ρ_α + ρ_β` is above the functional's floor.
///
/// # Cost
///
/// Per block and product: `Ψ = X φ_v` (and `X ∇φ_v` for a GGA), the
/// point-local linearisation, then `L φ_vᵀ` (and `L_x ∇φ_vᵀ`): about
/// `8·nvec·nocc·nvir·npts` flops for a GGA, against `nocc·nvir` full AO
/// kernel applications for the dense block. Memory: the MO values,
/// `(nocc + nvir)·npts` doubles (four times that for a GGA).
pub struct SingletOvFxc {
    blocks: Vec<OvBlock>,
    nocc: usize,
    nvir: usize,
    /// The functional has a σ (or τ) dependence: gradient terms are live.
    gradients: bool,
    /// The functional has a τ dependence.
    tau: bool,
}

impl std::fmt::Debug for SingletOvFxc {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SingletOvFxc")
            .field("nblocks", &self.blocks.len())
            .field("nocc", &self.nocc)
            .field("nvir", &self.nvir)
            .field("gradients", &self.gradients)
            .field("tau", &self.tau)
            .finish()
    }
}

/// Reference ρ_α, σ and τ on the whole grid, libxc-interleaved (2, 3 and 2
/// per point), and the reference ∇ρ_α as `(3, npts)`.
struct RestrictedReference {
    rho: Vec<f64>,
    sigma: Vec<f64>,
    tau: Vec<f64>,
    grad: Array2<f64>,
}

fn restricted_reference(
    d_alpha: &Array2<f64>,
    chi: &Array2<f64>,
    dchi: &Array3<f64>,
    with_tau: bool,
) -> RestrictedReference {
    let dens = eval_density_uks(d_alpha, d_alpha, chi, dchi);
    let npts = chi.ncols();
    let tau_a = with_tau.then(|| eval_tau_closed(d_alpha, dchi));
    let mut rho = vec![0.0; 2 * npts];
    let mut sigma = vec![0.0; 3 * npts];
    let mut tau = vec![0.0; 2 * npts];
    for g in 0..npts {
        rho[2 * g] = dens.rho_a[g];
        rho[2 * g + 1] = dens.rho_b[g];
        for c in 0..3 {
            sigma[3 * g + c] = dens.sigma[(c, g)];
        }
        if let Some(t) = &tau_a {
            tau[2 * g] = t[g];
            tau[2 * g + 1] = t[g];
        }
    }
    RestrictedReference {
        rho,
        sigma,
        tau,
        grad: dens.grad_a,
    }
}

/// The occupied-virtual window of a response operator: occupied MO columns
/// `first_act..nocc_total` (`nocc` of them), virtual columns
/// `nocc_total..nocc_total + nvir`.
#[derive(Clone, Copy, Debug)]
pub struct OvWindow {
    pub first_act: usize,
    pub nocc_total: usize,
    pub nocc: usize,
    pub nvir: usize,
}

impl SingletOvFxc {
    /// Doubles held by an operator over `npts` points: the MO values (and
    /// gradients when `gradients`) plus 13 coefficients per point. For a
    /// memory plan, before construction.
    pub fn resident_doubles(nocc: usize, nvir: usize, npts: usize, gradients: bool) -> usize {
        let per_mo = if gradients { 4 } else { 1 };
        (nocc + nvir)
            .saturating_mul(per_mo)
            .saturating_add(13)
            .saturating_mul(npts)
    }

    /// Whether `kernel`'s functional has gradient (σ or τ) terms, i.e. the
    /// `gradients` argument of [`Self::resident_doubles`].
    pub fn kernel_has_gradients(kernel: &SingletKernel) -> bool {
        Self::xc_has_gradients(kernel.grid_data().0)
    }

    /// [`Self::kernel_has_gradients`] for the functional `xc`, before a
    /// kernel exists (for a memory plan).
    pub fn xc_has_gradients(xc: &XcDef) -> bool {
        xc.funcs.iter().any(|f| f.family() != FunctionalFamily::Lda)
    }

    /// Grid size of `kernel` (for [`Self::resident_doubles`]).
    pub fn kernel_npts(kernel: &SingletKernel) -> usize {
        kernel.grid_data().1.len()
    }

    /// Build the operator for `kernel` at the restricted reference `d_alpha`
    /// (= D_α = D_β, the density the kernel was built at), over the same
    /// `(ia)` space as [`singlet_fxc_ov_block`] with the same arguments.
    ///
    /// # Errors
    ///
    /// A libxc meta-GGA second-derivative failure (as the dense kernel).
    pub fn new(
        kernel: &SingletKernel,
        d_alpha: &Array2<f64>,
        mo_coeff: &Array2<f64>,
        first_act: usize,
        nocc_total: usize,
        nocc: usize,
        nvir: usize,
    ) -> Result<Self, String> {
        Self::new_with_spin(
            kernel,
            ResponseSpin::Singlet,
            d_alpha,
            mo_coeff,
            first_act,
            nocc_total,
            nocc,
            nvir,
        )
    }

    /// [`Self::new`] for either spin: the product of [`fxc_ov_block`]'s
    /// `spin` block. The triplet regrouping of the point kernel is
    /// `crate::fxc::spin_coefficients` (`book/src/19-tddft/05-triplets.md#triplets-spin-blocks`).
    ///
    /// # Errors
    ///
    /// As [`Self::new`].
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_spin(
        kernel: &SingletKernel,
        spin: ResponseSpin,
        d_alpha: &Array2<f64>,
        mo_coeff: &Array2<f64>,
        first_act: usize,
        nocc_total: usize,
        nocc: usize,
        nvir: usize,
    ) -> Result<Self, String> {
        let (xc, grid, chi, dchi) = kernel.grid_data();
        let reference = restricted_reference(d_alpha, chi, dchi, has_tau(xc));
        let ao = AoSource::Planes {
            chi,
            dchi,
            reference: &reference,
        };
        let window = OvWindow {
            first_act,
            nocc_total,
            nocc,
            nvir,
        };
        Self::from_source((xc, grid, usize::MAX), ao, spin, mo_coeff, window)
    }

    /// [`Self::new_with_spin`] without a dense kernel: the AO values and
    /// gradients, and the reference density, are evaluated per block of
    /// `grid` from `mol`'s basis `bs` and dropped once the block's MO values
    /// exist, so the whole-grid AO planes and the kernel's own reference
    /// (which the operator never reads) are never built. `grid` must be the
    /// grid the kernel would use ([`kernel_grid`]).
    ///
    /// The same operator as [`Self::new_with_spin`] on a kernel built on
    /// `grid`: the AO values are per-point independent (the same unchecked
    /// evaluator), and the reference density is the same per-point sum over a
    /// column block of the same `D χ` product
    /// (`ov_operator_on_points_equals_the_kernel_route`).
    ///
    /// Live memory: the operator itself ([`Self::resident_doubles`]) plus,
    /// per block being built, [`Self::block_scratch_doubles`]. At most
    /// `live_blocks` blocks are built at once (at least 1; `usize::MAX` for no
    /// limit); the operator's bits do not depend on it.
    ///
    /// # Errors
    ///
    /// A basis the AO evaluator cannot place; as [`Self::new`].
    pub fn on_points(
        mol: &Molecule,
        bs: &BasisSet,
        (xc, grid, live_blocks): (&XcDef, &[GridPoint], usize),
        spin: ResponseSpin,
        d_alpha: &Array2<f64>,
        mo_coeff: &Array2<f64>,
        window: OvWindow,
    ) -> Result<Self, String> {
        let shells = collect_shells(mol, bs).map_err(|e| format!("{e:?}"))?;
        let nbf = nbasis(mol, bs).map_err(|e| format!("{e:?}"))?;
        let ao = AoSource::Shells {
            shells: &shells,
            nbf,
            d_alpha,
            tau: has_tau(xc),
        };
        Self::from_source((xc, grid, live_blocks), ao, spin, mo_coeff, window)
    }

    /// `f64` elements one block under construction holds in
    /// [`Self::on_points`] beyond its own MO values: χ and ∇χ on the block
    /// (4 planes of `(nbf, OV_BLOCK_PTS)`) and the reference's `D χ` scratch
    /// (2 planes; 3 for a τ functional, after the first two are dropped).
    pub fn block_scratch_doubles(nbf: usize, xc: &XcDef) -> usize {
        let density = if has_tau(xc) { 3 } else { 2 };
        (4 + density) * nbf.saturating_mul(OV_BLOCK_PTS)
    }

    /// The operator from the AO data `ao` on `grid`, at most `live_blocks`
    /// blocks under construction at once.
    fn from_source(
        (xc, grid, live_blocks): (&XcDef, &[GridPoint], usize),
        ao: AoSource<'_>,
        spin: ResponseSpin,
        mo_coeff: &Array2<f64>,
        window: OvWindow,
    ) -> Result<Self, String> {
        let OvWindow {
            first_act,
            nocc_total,
            nocc,
            nvir,
        } = window;
        let tau = has_tau(xc);
        let gradients = Self::xc_has_gradients(xc);
        let orbo = mo_coeff.slice(s![.., first_act..nocc_total]).to_owned();
        let orbv = mo_coeff
            .slice(s![.., nocc_total..(nocc_total + nvir)])
            .to_owned();
        let floor = DensityFloor::for_xc(xc);
        let npts = grid.len();
        let starts: Vec<usize> = (0..npts).step_by(OV_BLOCK_PTS).collect();
        let ctx = BlockInputs {
            xc,
            grid,
            orbo: &orbo,
            orbv: &orbv,
            floor,
            gradients,
            triplet: spin == ResponseSpin::Triplet,
        };
        // One fan-out over every block unless it could exceed `live_blocks`: a
        // worker waiting inside a block's nested parallel AO evaluation can
        // steal another block, so a full fan-out holds up to two per worker.
        let fan_out = 2 * rayon::current_num_threads().max(1);
        let wave = if live_blocks >= fan_out {
            starts.len().max(1)
        } else {
            live_blocks.max(1)
        };
        let mut blocks = Vec::with_capacity(starts.len());
        for part in starts.chunks(wave) {
            let built = part
                .par_iter()
                .map(|&lo| ao.block(&ctx, lo, (lo + OV_BLOCK_PTS).min(npts)))
                .collect::<Result<Vec<_>, String>>()?;
            blocks.extend(built);
        }
        Ok(Self {
            blocks,
            nocc,
            nvir,
            gradients,
            tau,
        })
    }

    /// `K x` for every column of `x` (`(nocc·nvir, nvec)`, rows `ia =
    /// i·nvir + a`). Deterministic across rayon thread counts.
    pub fn apply(&self, x: &Array2<f64>) -> Array2<f64> {
        let (nocc, nvir) = (self.nocc, self.nvir);
        let nvec = x.ncols();
        assert_eq!(
            x.nrows(),
            nocc * nvir,
            "SingletOvFxc: x has the wrong length"
        );
        // Xs[(n·nocc + i), a] = x[ia, n]: one row-block per vector.
        let xs = Array2::from_shape_fn((nvec * nocc, nvir), |(r, a)| {
            x[((r % nocc) * nvir + a, r / nocc)]
        });
        let nb = self.blocks.len();
        let ngroups = nb.clamp(1, OV_REDUCE_GROUPS);
        let partial_bytes = (nvec * nocc * nvir).saturating_mul(std::mem::size_of::<f64>());
        let mut acc = Array2::<f64>::zeros((nvec * nocc, nvir));
        fold_groups_in_bands(
            "TDDFT f_xc product: reduction partials",
            ngroups,
            partial_bytes,
            |grp| {
                let mut part = Array2::<f64>::zeros((nvec * nocc, nvir));
                let mut scratch = BlockScratch::default();
                for b in &self.blocks[grp * nb / ngroups..(grp + 1) * nb / ngroups] {
                    self.block_product(b, &xs, nvec, &mut part, &mut scratch);
                }
                part
            },
            |p| acc += &p,
        );
        Array2::from_shape_fn((nocc * nvir, nvec), |(ia, n)| {
            acc[(n * nocc + ia / nvir, ia % nvir)]
        })
    }

    /// One block's contribution to `acc` (`(nvec·nocc, nvir)`, rows
    /// `n·nocc + i`), its work arrays taken from `scratch`.
    fn block_product(
        &self,
        b: &OvBlock,
        xs: &Array2<f64>,
        nvec: usize,
        acc: &mut Array2<f64>,
        scratch: &mut BlockScratch,
    ) {
        let nocc = self.nocc;
        let nb = b.phi_o.ncols();
        let BlockScratch {
            psi,
            psi_d,
            l0,
            lax,
            drho,
            dgrad,
            dtau,
            u,
            t,
            w,
        } = scratch.fit(nvec * nocc, nb, b.dphi_v.len());
        // Every element below is overwritten before it is read: the two
        // products with β = 0, l0 and lax row by row over all `nvec·nocc`
        // rows, the point vectors per vector `n`.
        ndarray::linalg::general_mat_mul(1.0, xs, &b.phi_v, 0.0, psi);
        for (p, d) in psi_d.iter_mut().zip(&b.dphi_v) {
            ndarray::linalg::general_mat_mul(1.0, xs, d, 0.0, p);
        }
        let (psi, l0) = (&*psi, &mut *l0);
        for n in 0..nvec {
            let rows = n * nocc..(n + 1) * nocc;
            // Perturbation density, gradient and τ at the block's points.
            drho.fill(0.0);
            dgrad.iter_mut().for_each(|v| v.fill(0.0));
            dtau.fill(0.0);
            for (i, r) in rows.clone().enumerate() {
                let (po, ps) = (b.phi_o.row(i), psi.row(r));
                for g in 0..nb {
                    drho[g] += po[g] * ps[g];
                }
                if !self.gradients {
                    continue;
                }
                for ax in 0..3 {
                    let (dpo, dps) = (b.dphi_o[ax].row(i), psi_d[ax].row(r));
                    for g in 0..nb {
                        dgrad[ax][g] += dpo[g] * ps[g] + po[g] * dps[g];
                    }
                    if self.tau {
                        for g in 0..nb {
                            dtau[g] += 0.5 * dpo[g] * dps[g];
                        }
                    }
                }
            }
            // Point-local linearised potential.
            for g in 0..nb {
                let gd = [dgrad[0][g], dgrad[1][g], dgrad[2][g]];
                let gr = b.grad[g];
                let bb = gr[0] * gd[0] + gr[1] * gd[1] + gr[2] * gd[2];
                let lin = |k: [f64; 3]| k[0] * drho[g] + k[1] * bb + k[2] * dtau[g];
                u[g] = lin(b.cu[g]);
                if self.gradients {
                    let sc = lin(b.cs[g]);
                    t[g] = lin(b.ct[g]);
                    for ax in 0..3 {
                        w[ax][g] = sc * gr[ax] + b.gam[g] * gd[ax];
                    }
                }
            }
            // L0 = u φ_o + w·∇φ_o,  L_x = w_x φ_o + ½ t ∂_x φ_o.
            for (i, r) in rows.enumerate() {
                let po = b.phi_o.row(i);
                let mut l0r = l0.row_mut(r);
                for g in 0..nb {
                    l0r[g] = u[g] * po[g];
                }
                if !self.gradients {
                    continue;
                }
                for ax in 0..3 {
                    let dpo = b.dphi_o[ax].row(i);
                    for g in 0..nb {
                        l0r[g] += w[ax][g] * dpo[g];
                    }
                    let mut lr = lax[ax].row_mut(r);
                    for g in 0..nb {
                        lr[g] = w[ax][g] * po[g] + 0.5 * t[g] * dpo[g];
                    }
                }
            }
        }
        ndarray::linalg::general_mat_mul(1.0, &*l0, &b.phi_v.t(), 1.0, acc);
        for (l, dv) in lax.iter().zip(&b.dphi_v) {
            ndarray::linalg::general_mat_mul(1.0, l, &dv.t(), 1.0, acc);
        }
    }
}

/// Work arrays of [`SingletOvFxc::block_product`] for one reduction group of
/// [`SingletOvFxc::apply`]: allocated on the group's first block and reused
/// for the rest (reallocated only when the shape changes — the last, partial
/// block of the grid), instead of eight `(nvec·nocc, nb)` arrays and eleven
/// point vectors per block.
#[derive(Default)]
struct BlockScratch {
    /// `X φ_v`, `(nvec·nocc, nb)`.
    psi: Array2<f64>,
    /// `X ∂_x φ_v` per axis (empty for a pure LDA).
    psi_d: Vec<Array2<f64>>,
    /// `L0`, `(nvec·nocc, nb)`.
    l0: Array2<f64>,
    /// `L_x` per axis (empty for a pure LDA).
    lax: Vec<Array2<f64>>,
    drho: Vec<f64>,
    dgrad: [Vec<f64>; 3],
    dtau: Vec<f64>,
    u: Vec<f64>,
    t: Vec<f64>,
    w: [Vec<f64>; 3],
}

impl BlockScratch {
    /// The arrays for `rows = nvec·nocc` rows, `nb` points and `naxes`
    /// gradient components (0 or 3).
    fn fit(&mut self, rows: usize, nb: usize, naxes: usize) -> &mut Self {
        if self.psi.dim() != (rows, nb) || self.psi_d.len() != naxes {
            let plane = || Array2::<f64>::zeros((rows, nb));
            let point = || vec![0.0; nb];
            *self = Self {
                psi: plane(),
                psi_d: (0..naxes).map(|_| plane()).collect(),
                l0: plane(),
                lax: (0..naxes).map(|_| plane()).collect(),
                drho: point(),
                dgrad: [point(), point(), point()],
                dtau: point(),
                u: point(),
                t: point(),
                w: [point(), point(), point()],
            };
        }
        self
    }
}

/// Whether `xc` has a τ (meta-GGA) component.
fn has_tau(xc: &XcDef) -> bool {
    xc.funcs
        .iter()
        .any(|f| f.family() == FunctionalFamily::MetaGga)
}

/// Where the AO values of a [`SingletOvFxc`] block come from.
enum AoSource<'a> {
    /// Column blocks of a dense kernel's whole-grid χ and ∇χ, and of the
    /// whole-grid reference built from them.
    Planes {
        chi: &'a Array2<f64>,
        dchi: &'a Array3<f64>,
        reference: &'a RestrictedReference,
    },
    /// Evaluated per block from the shells, the reference from `d_alpha` on
    /// the block alone.
    Shells {
        shells: &'a [LocatedShell<'a>],
        nbf: usize,
        d_alpha: &'a Array2<f64>,
        tau: bool,
    },
}

impl AoSource<'_> {
    /// The block on points `lo..hi`.
    fn block(&self, ctx: &BlockInputs<'_>, lo: usize, hi: usize) -> Result<OvBlock, String> {
        match self {
            Self::Planes {
                chi,
                dchi,
                reference,
            } => ctx.block(
                lo,
                hi,
                chi.slice(s![.., lo..hi]),
                dchi.slice(s![.., .., lo..hi]),
                reference,
                lo,
            ),
            Self::Shells {
                shells,
                nbf,
                d_alpha,
                tau,
            } => {
                let pts: Vec<[f64; 3]> = ctx.grid[lo..hi].iter().map(|g| g.xyz).collect();
                let (chi, dchi) = eval_basis_and_grad_on_points_unchecked(shells, *nbf, &pts)
                    .map_err(|e| format!("{e:?}"))?;
                let reference = restricted_reference(d_alpha, &chi, &dchi, *tau);
                ctx.block(lo, hi, chi.view(), dchi.view(), &reference, 0)
            }
        }
    }
}

/// Borrowed inputs of one [`OvBlock`] build shared by every block.
struct BlockInputs<'a> {
    xc: &'a XcDef,
    grid: &'a [GridPoint],
    orbo: &'a Array2<f64>,
    orbv: &'a Array2<f64>,
    floor: DensityFloor,
    gradients: bool,
    /// Triplet coefficients (`crate::fxc::spin_coefficients`).
    triplet: bool,
}

impl BlockInputs<'_> {
    /// MO values and kernel coefficients on points `lo..hi`, from the AO
    /// values `chi_b` (`(nbf, hi − lo)`) and gradients `dchi_b` there and
    /// the reference `r`, whose point `lo` sits at index `r_lo`.
    fn block(
        &self,
        lo: usize,
        hi: usize,
        chi_b: ArrayView2<'_, f64>,
        dchi_b: ArrayView3<'_, f64>,
        r: &RestrictedReference,
        r_lo: usize,
    ) -> Result<OvBlock, String> {
        let mo = |c: &Array2<f64>, ao: ArrayView2<f64>| c.t().dot(&ao);
        let (dphi_o, dphi_v) = if self.gradients {
            (0..3)
                .map(|ax| {
                    let d = dchi_b.index_axis(ndarray::Axis(0), ax);
                    (mo(self.orbo, d), mo(self.orbv, d))
                })
                .unzip()
        } else {
            (Vec::new(), Vec::new())
        };
        let nb = hi - lo;
        let r_hi = r_lo + nb;
        let (hess, vsigma) = point_hessians(
            self.xc,
            &r.rho[2 * r_lo..2 * r_hi],
            &r.sigma[3 * r_lo..3 * r_hi],
            &r.tau[2 * r_lo..2 * r_hi],
        )?;
        let mut blk = OvBlock {
            phi_o: mo(self.orbo, chi_b),
            phi_v: mo(self.orbv, chi_b),
            dphi_o,
            dphi_v,
            cu: vec![[0.0; 3]; nb],
            cs: vec![[0.0; 3]; nb],
            ct: vec![[0.0; 3]; nb],
            gam: vec![0.0; nb],
            grad: vec![[0.0; 3]; nb],
        };
        for k in 0..nb {
            let (g, rg) = (lo + k, r_lo + k);
            if !above_density_floor(r.rho[2 * rg] + r.rho[2 * rg + 1], self.floor) {
                continue;
            }
            let (cu, cs, ct, gam) =
                spin_coefficients(&hess[k], &vsigma[k], self.grid[g].weight, self.triplet);
            blk.cu[k] = cu;
            blk.cs[k] = cs;
            blk.ct[k] = ct;
            blk.gam[k] = gam;
            blk.grad[k] = [r.grad[(0, rg)], r.grad[(1, rg)], r.grad[(2, rg)]];
        }
        Ok(blk)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const WHO: &str = "test";

    #[test]
    fn pure_functionals_resolve_with_no_exact_exchange() {
        for name in ["LDA", "PBE"] {
            let r = resolve_singlet_response_xc(name, WHO)
                .unwrap_or_else(|e| panic!("{name} must have a kernel: {e}"));
            assert_eq!(r.c_hf, 0.0, "{name}: a pure functional has c_HF = 0");
        }
    }

    #[test]
    fn b3lyp_resolves_with_its_20_percent_exact_exchange() {
        let r = resolve_singlet_response_xc("B3LYP", WHO).expect("B3LYP has a GGA kernel");
        assert!(
            (r.c_hf - 0.2).abs() < 1e-12,
            "B3LYP c_HF must be 0.20, got {}",
            r.c_hf
        );
    }

    #[test]
    fn tau_only_meta_ggas_resolve_with_no_exact_exchange() {
        for name in ["SCAN", "r2SCAN", "TPSS"] {
            let r = resolve_singlet_response_xc(name, WHO)
                .unwrap_or_else(|e| panic!("{name} has a tau f_xc kernel: {e}"));
            assert_eq!(r.c_hf, 0.0, "{name}: a pure meta-GGA has c_HF = 0");
        }
    }

    #[test]
    fn range_separated_and_vv10_functionals_are_refused() {
        // wB97X-V is BOTH range-separated and VV10-carrying; either refusal is
        // correct, and both are hard errors.
        assert!(resolve_singlet_response_xc("wB97X-V", WHO).is_err());
        // Canonical libxc identifier (no friendly alias exists for CAM-B3LYP).
        assert!(resolve_singlet_response_xc("HYB_GGA_XC_CAM_B3LYP", WHO).is_err());
    }

    /// [`resolve_response_xc`] accepts range-separated hybrids with libxc's
    /// CAM coefficients (`c_sr = α + β`, `c_lr = α`), keeps refusing VV10,
    /// and gives a global hybrid `c_sr = c_lr`, ω = 0.
    #[test]
    fn range_separated_hybrids_resolve_with_their_cam_coefficients() {
        let close = |x: f64, y: f64| (x - y).abs() < 1e-12;
        let cam = resolve_response_xc("HYB_GGA_XC_CAM_B3LYP", WHO).unwrap();
        assert!(close(cam.c_sr, 0.19) && close(cam.c_lr, 0.65), "{cam:?}");
        assert!(close(cam.omega, 0.33), "{cam:?}");
        let wb = resolve_response_xc("HYB_GGA_XC_WB97X", WHO).unwrap();
        assert!(
            close(wb.c_lr, 1.0) && wb.c_sr > 0.15 && wb.c_sr < 0.16,
            "{wb:?}"
        );
        assert!(close(wb.omega, 0.3), "{wb:?}");
        let b3 = resolve_response_xc("B3LYP", WHO).unwrap();
        assert!(close(b3.c_sr, 0.2) && b3.c_sr == b3.c_lr && b3.omega == 0.0);
        assert!(resolve_response_xc("wB97X-V", WHO).is_err(), "VV10");
    }

    #[test]
    fn response_spin_parses_strictly() {
        assert_eq!(
            ResponseSpin::parse_config_str("Triplet").unwrap(),
            ResponseSpin::Triplet
        );
        assert_eq!(
            ResponseSpin::parse_config_str("singlet").unwrap(),
            ResponseSpin::Singlet
        );
        assert!(ResponseSpin::parse_config_str("quintet").is_err());
    }

    /// [`fold_groups_in_bands`]: the fold is bitwise the same at every band
    /// width (here 1, 3 and all 8 groups) and thread count (1 and 4), the
    /// band's partials are charged to the pool while they live (the pool's
    /// peak is exactly one band), and a band of one is reported as a
    /// collapse. The partials are chosen so that any change of association
    /// changes the bits.
    ///
    /// Mutations (applied and reverted, 2026-12-05): dropping the charge fails
    /// the peak check; folding each band in reverse order fails the bitwise
    /// check.
    #[test]
    fn banded_fold_is_width_independent_and_charged() {
        use ferric_core::memory::pool::MemoryPool;
        let ngroups = 8;
        let n = 64;
        let make = |g: usize| {
            Array2::from_shape_fn((n, 1), |(i, _)| {
                (1.0 + 1e-3 * i as f64).powi(g as i32 + 1)
                    * if g.is_multiple_of(3) { 1e8 } else { 1.0 }
            })
        };
        let pb = n * 8;
        let label = "test fold partials";
        let run = |capacity: usize, threads: usize| {
            let pool = MemoryPool::with_capacity_bytes(capacity);
            let mut acc = Array2::<f64>::zeros((n, 1));
            let tp = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            tp.install(|| {
                fold_groups_within(
                    label,
                    ngroups,
                    pb,
                    Some(&pool),
                    || 0,
                    make,
                    |p| {
                        acc = &acc * 0.75 + &p;
                    },
                )
            });
            (acc, pool.peak_bytes())
        };
        let (wide, peak) = run(4 * ngroups * pb, 4);
        assert_eq!(peak, ngroups * pb, "the band of 8 partials is charged");
        assert!(!ferric_core::memory::width_collapse_was_reported(label));
        let (mid, peak3) = run(4 * 3 * pb, 1);
        assert_eq!(peak3, 3 * pb, "the band of 3 partials is charged");
        let (one, _) = run(4 * pb, 4);
        assert!(ferric_core::memory::width_collapse_was_reported(label));
        assert!(
            wide == mid && wide == one,
            "the fold depends on the band width"
        );
    }

    /// Water/6-31G with its converged RHF, `nocc` and `nvir`.
    fn water_631g_hf() -> (Molecule, BasisSet, ferric_scf::ScfResult, usize, usize) {
        use ferric_core::basis;
        use ferric_core::parallel::ParallelContext;
        use ferric_integrals::basis_bridge::PreparedBasis;
        use ferric_integrals::operator::Operator;
        let xyz = format!(
            "{}/../../testdata/molecules/water.xyz",
            env!("CARGO_MANIFEST_DIR")
        );
        let mol = Molecule::load_xyz(&xyz).unwrap();
        let bs = basis::bundled("6-31g").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let op = Operator::coulomb();
        let bounds = ferric_scf::screening::SchwarzBounds::compute(op, &prep).unwrap();
        let scf = ferric_scf::rhf::solve_rhf(
            &ParallelContext::default(),
            &mol,
            &prep,
            op,
            &bounds,
            &ferric_scf::rhf::RhfConfig::default(),
        )
        .unwrap();
        let nocc = (mol.nelec() / 2) as usize;
        let nvir = scf.eps_r().len() - nocc;
        (mol, bs, scf, nocc, nvir)
    }

    /// [`SingletOvFxc::on_points`] (AO values and reference per block, no
    /// dense kernel) is BITWISE the operator [`SingletOvFxc::new_with_spin`]
    /// builds from a dense kernel on the same grid: the products of a dense
    /// random block of vectors are equal element for element, water/6-31G at
    /// an HF density, LDA, PBE, B3LYP and r2SCAN, singlet and triplet, on the
    /// production grid (pruned, several partial blocks) so block boundaries
    /// fall inside atoms.
    ///
    /// Mutation (applied and reverted, 2026-12-05): building the per-block
    /// reference without τ (`tau: false` in `on_points`) passes LDA, PBE and
    /// B3LYP and fails r2SCAN.
    #[test]
    fn ov_operator_on_points_equals_the_kernel_route() {
        let _env_guard = crate::TEST_BUDGET_ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let (mol, bs, scf, nocc, nvir) = water_631g_hf();
        let dim = nocc * nvir;
        let x = Array2::from_shape_fn((dim, 7), |(i, n)| ((i * 31 + n * 17) % 13) as f64 - 6.0);
        let grid = AtomicGridConfig::production();
        let points = kernel_grid(&mol, &grid).unwrap();
        assert!(
            !points.len().is_multiple_of(OV_BLOCK_PTS),
            "want a partial last block"
        );
        for (name, spin) in ["LDA", "PBE", "B3LYP", "r2SCAN"]
            .into_iter()
            .flat_map(|n| [ResponseSpin::Singlet, ResponseSpin::Triplet].map(|s| (n, s)))
        {
            let spec = resolve_singlet_response_xc(name, WHO).unwrap();
            let lean = |live_blocks: usize| {
                SingletOvFxc::on_points(
                    &mol,
                    &bs,
                    (&spec.xc_kernel, &points, live_blocks),
                    spin,
                    &scf.density_alpha,
                    scf.mos_r(),
                    OvWindow {
                        first_act: 0,
                        nocc_total: nocc,
                        nocc,
                        nvir,
                    },
                )
                .unwrap()
                .apply(&x)
            };
            // Built one block at a time and all at once: the same bits.
            let a = lean(usize::MAX);
            assert!(a == lean(1), "{name} {spin:?}: live_blocks changed bits");
            let kern = SingletKernel::on_grid(
                &mol,
                &bs,
                spec.xc_kernel,
                points.clone(),
                &scf.density_alpha,
                AoCharge::GATE,
            )
            .unwrap();
            let dense = SingletOvFxc::new_with_spin(
                &kern,
                spin,
                &scf.density_alpha,
                scf.mos_r(),
                0,
                nocc,
                nocc,
                nvir,
            )
            .unwrap();
            let b = dense.apply(&x);
            let diff = (&a - &b).iter().fold(0.0_f64, |m, &v| m.max(v.abs()));
            assert!(a == b, "{name} {spin:?}: the two routes differ by {diff:e}");
        }
    }

    /// [`SingletOvFxc`] (MO-space, batched) applied to the identity equals the
    /// dense AO-route block [`fxc_ov_block`], water/6-31G at an HF density,
    /// for an LDA, a GGA, a global hybrid and a τ-only meta-GGA, singlet and
    /// triplet. The two triplet routes share only the point Hessians: the
    /// dense one feeds δD_β = −δD_α to the spin-resolved AO kernel, the
    /// matrix-free one uses the regrouped `spin_coefficients`.
    ///
    /// Bar: `FXC_BLOCK_ASYMMETRY_TOL · max|K|`, the noise floor the dense
    /// route is accepted at (its raw block, analytically symmetric, is
    /// rejected above that asymmetry). The two routes contract the same grid
    /// sum in different orders (AO then MO against MO directly), so they
    /// agree to that floor or better; a wrong term (a dropped gradient or τ
    /// piece, a lost ½) is an O(1) relative change.
    ///
    /// Mutations (applied and reverted, 2026-11-13; the loop stops at the
    /// first failing functional): dropping the `½ t ∂φ_o` τ term passes LDA,
    /// PBE and B3LYP and fails r2SCAN (2.9e-2 against a 1.3e-9 bar); dropping
    /// `γ ∇δρ` from w fails PBE (2.6e-2); dropping the u term fails LDA
    /// (7.9e-2). The triplet γ coefficient with the singlet sign
    /// (2026-11-14) fails PBE triplet (2.1e-2 against a 7.6e-10 bar).
    #[test]
    fn ov_operator_matches_the_dense_block() {
        let _env_guard = crate::TEST_BUDGET_ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let (mol, bs, scf, nocc, nvir) = water_631g_hf();
        let dim = nocc * nvir;
        for (name, spin) in ["LDA", "PBE", "B3LYP", "r2SCAN"]
            .into_iter()
            .flat_map(|n| [ResponseSpin::Singlet, ResponseSpin::Triplet].map(|s| (n, s)))
        {
            let spec = resolve_singlet_response_xc(name, WHO).unwrap();
            let grid = AtomicGridConfig::default();
            let kern =
                SingletKernel::new(&mol, &bs, spec.xc_kernel, &grid, &scf.density_alpha).unwrap();
            let (dense, asym) = fxc_ov_block(&kern, spin, scf.mos_r(), 0, nocc, nocc, nvir);
            assert!(
                asym < FXC_BLOCK_ASYMMETRY_TOL,
                "{name}: dense asymmetry {asym:e}"
            );
            let ov = SingletOvFxc::new_with_spin(
                &kern,
                spin,
                &scf.density_alpha,
                scf.mos_r(),
                0,
                nocc,
                nocc,
                nvir,
            )
            .unwrap();
            let mf = ov.apply(&Array2::eye(dim));
            let scale = dense.iter().fold(0.0_f64, |m, &x| m.max(x.abs()));
            let diff = (&mf - &dense).iter().fold(0.0_f64, |m, &x| m.max(x.abs()));
            eprintln!("{name} {spin:?}: max|K_mf - K_dense| = {diff:.3e} (max|K| = {scale:.3e})");
            assert!(
                diff <= FXC_BLOCK_ASYMMETRY_TOL * scale,
                "{name} {spin:?}: matrix-free f_xc block differs from the dense one by \
                 {diff:e} (bar {:e})",
                FXC_BLOCK_ASYMMETRY_TOL * scale
            );
        }
    }

    /// The two spin blocks are the sum and difference of the same-spin and
    /// cross-spin kernels, so `K_S + K_T = 2 (ia|f_αα|jb)`, where the right
    /// side comes from the AO kernel fed `(δD, 0)` — a third route that never
    /// takes a spin sign. Water/6-31G at an HF density, LDA, PBE and r2SCAN.
    ///
    /// Bar: `2·FXC_BLOCK_ASYMMETRY_TOL·max|K_αα|`. The three blocks are the
    /// same grid sum of the same AO kernel at the same reference, combined
    /// linearly; the symmetrization of each raw block moves it by at most
    /// that tolerance relative (the guard every block passes).
    ///
    /// Mutation (2026-11-14): the triplet block built with the singlet sign
    /// (`kernel.apply(&dd, &dd)`) fails LDA by 1.9e-2 against a 1.4e-9 bar.
    #[test]
    fn singlet_plus_triplet_is_twice_the_same_spin_block() {
        let _env_guard = crate::TEST_BUDGET_ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let (mol, bs, scf, nocc, nvir) = water_631g_hf();
        let c = scf.mos_r();
        for name in ["LDA", "PBE", "r2SCAN"] {
            let spec = resolve_singlet_response_xc(name, WHO).unwrap();
            let grid = AtomicGridConfig::default();
            let kern =
                SingletKernel::new(&mol, &bs, spec.xc_kernel, &grid, &scf.density_alpha).unwrap();
            let (ks, _) = fxc_ov_block(&kern, ResponseSpin::Singlet, c, 0, nocc, nocc, nvir);
            let (kt, _) = fxc_ov_block(&kern, ResponseSpin::Triplet, c, 0, nocc, nocc, nvir);
            // Same-spin block: δD_β = 0, the AO adapter of `fxc_ov_block`.
            let orbo = c.slice(s![.., 0..nocc]).to_owned();
            let orbv = c.slice(s![.., nocc..nocc + nvir]).to_owned();
            let n = nocc * nvir;
            let zero = Array2::<f64>::zeros((c.nrows(), c.nrows()));
            let mut kaa = Array2::<f64>::zeros((n, n));
            for j in 0..nocc {
                for b in 0..nvir {
                    let (cj, cb) = (orbo.column(j), orbv.column(b));
                    let dd = Array2::from_shape_fn((cj.len(), cj.len()), |(m, v)| {
                        0.5 * (cj[m] * cb[v] + cb[m] * cj[v])
                    });
                    let (dv_a, _) = kern.apply(&dd, &zero);
                    let blk = orbo.t().dot(&dv_a).dot(&orbv);
                    for i in 0..nocc {
                        for a in 0..nvir {
                            kaa[(i * nvir + a, j * nvir + b)] = blk[(i, a)];
                        }
                    }
                }
            }
            let kaa = 0.5 * (&kaa + &kaa.t());
            let scale = kaa.iter().fold(0.0_f64, |m, &x| m.max(x.abs()));
            let diff = (&(&ks + &kt) - &(2.0 * &kaa))
                .iter()
                .fold(0.0_f64, |m, &x| m.max(x.abs()));
            let gap = (&ks - &kt).iter().fold(0.0_f64, |m, &x| m.max(x.abs()));
            let bar = 2.0 * FXC_BLOCK_ASYMMETRY_TOL * scale;
            eprintln!(
                "{name}: |K_S + K_T - 2 K_aa| = {diff:.3e} (bar {bar:.3e}, |K_S - K_T| {gap:.3e})"
            );
            assert!(
                gap > 1e3 * bar,
                "{name}: singlet and triplet blocks coincide"
            );
            assert!(
                diff <= bar,
                "{name}: K_S + K_T != 2 K_aa by {diff:e} (bar {bar:e})"
            );
        }
    }
}
