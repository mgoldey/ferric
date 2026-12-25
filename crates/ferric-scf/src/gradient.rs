//! Analytical nuclear gradients.
//!
//! Provides both the RHF gradient and a density-parameterized core
//! ([`crate::gradient::hf_gradient_with_density`]) that correlated methods reuse with relaxed densities.

use crate::result::{ScfResult, Spin};
use crate::screening::SchwarzBounds;
use ferric_core::mol::Molecule;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::engine::Engine;
use ferric_integrals::engine_pool::{eri_precision, EnginePool};
use ferric_integrals::ffi;
use ferric_integrals::operator::Operator;
use ndarray::Array2;

// ---------------------------------------------------------------------------
// Parallel derivative-loop infrastructure (P1)
//
// Every SCF/KS 2e nuclear-gradient path is the same shape: a Schwarz-screened
// canonical shell-quartet loop contracting ERI first derivatives with a
// two-particle density Γ built from one or more one-particle densities. The
// 1e paths are canonical shell-pair loops. Both were serial — the dominant
// cost of every RHF/UHF/KS geometry step ran on one core.
//
// Design (mirrors direct_jk.rs + ferric-mp2 P7):
//  * a screened bra-pair work list (`deriv_walk::QuartetWalk`) split into
//    fixed groups — a pure function of (bounds, the density bound, the
//    threshold), never of the thread count; each bra pair walks its kets;
//  * per-group (natoms,3) partials reduced with
//    reduce::grouped_deterministic_sum — fold order is ascending group index,
//    so the gradient is bit-identical across RAYON_NUM_THREADS;
//  * one derivative engine per rayon worker (`EnginePool::from_fn`: libint2
//    engine ctors are serialized behind a global mutex, so construct them
//    O(threads) times, not O(groups));
//  * below a small work threshold (free-atom rule) run the plain serial loop —
//    the threshold is a pure function of the work-list length, so the
//    serial/parallel path choice can never depend on the thread count either.
// ---------------------------------------------------------------------------

pub(crate) mod deriv_walk;
pub(crate) use deriv_walk::{Gamma, GammaScratch, QuartetWalk, Weight};

/// Below this many work-list shell pairs the 2e-derivative walk runs on one
/// engine, serially (pool construction + rayon fan-out overhead beats the win
/// on tiny jobs, e.g. free atoms / diatomics in minimal bases). It runs the
/// same groups in the same order either way, so the choice changes no bit.
const PAR_2E_PAIR_THRESHOLD: usize = 32;

/// Gradient quartet screen: a quartet is skipped when `Q12·Q34·w <
/// GRAD_2E_SCREEN · max_d`, `w` the pairwise two-particle density bound of
/// [`Gamma::weight`] (at most `max_d²`) and `max_d` the caller's density
/// scale.
///
/// Four orders below the former single-`max|D|` screen (`Q12·Q34·max_d <
/// 1e-12`) on purpose: the Schwarz bound bounds the integral, not its
/// derivative, and the pairwise weight drops far more quartets than the
/// single `max|D|`, so the same nominal threshold is not the same error.
/// Measured against an unscreened walk (2026-12-05, max |Δg| Ha/Bohr):
/// at `1e-12` the pairwise screen errs by 4.5e-10 (benzene/cc-pVDZ RHF) to
/// 1.2e-8 (dodecane/def2-SVP, Coulomb Γ); at `1e-16` by ≤ 9e-13 on both,
/// against 1e-13 .. 2.7e-12 for the former flat screen.
const GRAD_2E_SCREEN: f64 = 1e-16;

/// Memory-plane prefix of the four-centre gradient walk (`deriv_walk`).
const GRAD_PLANE: &str = "HF/KS gradient";

/// Below this many shell pairs the 1e-derivative loops run serially.
const PAR_1E_PAIR_THRESHOLD: usize = 64;

/// The former flat screened canonical quartet list (a canonical quartet is
/// kept unless `Q12·Q34·max_d < thresh`), serial and `O(nsh⁴)`: the test
/// oracle of [`QuartetWalk`].
#[cfg(test)]
pub(crate) fn screened_quartets_with(
    nsh: usize,
    bounds: &SchwarzBounds,
    max_d: f64,
    thresh: f64,
) -> Vec<(usize, usize, usize, usize)> {
    let mut quads = Vec::new();
    for s1 in 0..nsh {
        for s2 in 0..=s1 {
            let b12 = bounds.q[(s1, s2)];
            for s3 in 0..=s1 {
                let s4max = if s3 == s1 { s2 } else { s3 };
                for s4 in 0..=s4max {
                    let b34 = bounds.q[(s3, s4)];
                    if b12 * b34 * max_d < thresh {
                        continue;
                    }
                    quads.push((s1, s2, s3, s4));
                }
            }
        }
    }
    quads
}

/// The contraction rotation the four-centre derivative walk runs on
/// (`direct_jk::gc_rotation`): the rotation of `bounds`
/// ([`GcSlot::mode`](crate::direct_jk::gc_rotation::GcSlot::mode): the
/// request an SCF recorded on them; unrotated for bounds no config recorded
/// on) when `op` is the operator of the bounds; `None` runs the unrotated
/// walk. `T` is geometry-independent and
/// keeps every shell on its atom, so `Σ Γ[D] (μν|λσ)^x = Σ Γ[D'] (μ'ν'|λ'σ')^x`
/// with `D' = Tᵀ D T`, for every two-particle density below (each is a sum of
/// products of two matrices over the pairings `(μν)(λσ)` and `(μλ)(νσ)`).
pub(crate) fn gradient_rotation(
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
) -> Result<Option<std::sync::Arc<crate::direct_jk::gc_rotation::RotatedJk>>, FerricError> {
    if op != bounds.op || bounds.gc.is_inert() {
        return Ok(None);
    }
    bounds.gc.rotation(prep, bounds, bounds.gc.mode()?)
}

/// Shared driver for every 4-center 2e-derivative gradient contribution:
/// `grad[atom,coord] += Σ_quartets Σ_perms Γ(μ,ν,λ,σ) · d(μν|λσ)/dR`.
///
/// `gamma` is the two-particle density; the permutational symmetry sums
/// (8-fold canonical) are handled by [`Gamma::perm_summed`]. All six former
/// serial twins (RHF, UHF, KS scaled-K, K-only, UKS scaled-K, UKS K-only) are
/// thin wrappers differing only in `gamma` and `max_d`, the density scale of
/// the screen ([`GRAD_2E_SCREEN`]).
///
/// The quartets come from a [`QuartetWalk`] in fixed groups of bra pairs; a
/// group's `(natoms, 3)` partial sums its quartets in walk order and the
/// partials are added in group order, so the gradient has the same bits at
/// any thread count.
pub(crate) fn par_twoelectron_gradient(
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    max_d: f64,
    gamma: &Gamma<'_>,
) -> Result<Array2<f64>, FerricError> {
    let natoms = prep.shell_to_atom().iter().copied().max().unwrap_or(0) + 1;
    let mut grad = Array2::zeros((natoms, 3));
    if gamma.is_zero() {
        return Ok(grad);
    }
    let stage = ferric_core::timing::Stage::start("hf-grad: four-centre 2e derivative walk");
    let dims = prep.shell_dims();
    let offs = prep.shell_offsets();
    let sh2at = prep.shell_to_atom();

    // --- memory planes (`deriv_walk`): density copies, the shell-block
    // density bound, the shell-pair work list (the former flat O(nsh⁴)
    // quartet list is gone) and one band of (natoms, 3) group partials. Each
    // is charged after its build, as an accounting of a resident buffer: none
    // steers the serial/parallel choice below, and the band width changes no
    // bit.
    let _copies_charge = deriv_walk::charge_density_copies(GRAD_PLANE, gamma.owned_bytes())?;
    let walk = QuartetWalk::new(
        bounds,
        gamma.weight(prep),
        GRAD_2E_SCREEN * max_d,
        crate::reduce::TARGET_GROUPS,
        GRAD_PLANE,
    )?;
    if walk.n_groups() == 0 {
        stage.end();
        return Ok(grad);
    }
    // `grouped_deterministic_sum` sizes its band as if each partial were
    // `nbf_r × nbf_r` (`nbf_r = natoms.max(2)`); the band handed to it below is
    // exactly `width` of those, while the charge is the true `(natoms, 3)`.
    let nbf_r = natoms.max(2);
    let r_bytes = nbf_r * nbf_r * std::mem::size_of::<f64>();
    let (width, _band_charge) = deriv_walk::charge_group_band(
        GRAD_PLANE,
        walk.n_groups().min(crate::reduce::band_width(
            nbf_r,
            crate::reduce::default_band_bytes(),
        )),
        natoms * 3 * std::mem::size_of::<f64>(),
    )?;

    // One group's partial, on engine `eng`.
    let run_group = |g: usize, eng: &mut Engine| {
        let mut local = Array2::<f64>::zeros((natoms, 3));
        let mut gbuf = Vec::new();
        let mut scratch = GammaScratch::default();
        walk.for_each_in_group(g, |s1, s2, s3, s4| {
            if let Some(dq) = eng.compute_eri_deriv_quartet(prep, s1, s2, s3, s4) {
                let blk = QuartetBlock::new(dims, offs, sh2at, s1, s2, s3, s4);
                gamma.perm_summed(&blk, &mut gbuf, &mut scratch);
                deriv_walk::add_gradient(&mut local, &gbuf, dq, &blk);
            }
        });
        local
    };

    if walk.n_pairs() < PAR_2E_PAIR_THRESHOLD {
        // Serial fallback (free-atom rule): the same groups, folded in the
        // same order as `grouped_deterministic_sum`.
        let mut eng = Engine::new_2e_deriv(op, prep, eri_precision())?;
        for g in 0..walk.n_groups() {
            grad += &run_group(g, &mut eng);
        }
        stage.end();
        return Ok(grad);
    }

    let pool = EnginePool::from_fn(|| Engine::new_2e_deriv(op, prep, eri_precision()))?;
    // Per-group partials are (natoms,3) — tiny — so the band budget in
    // grouped_deterministic_sum is effectively unbounded here; what we use it
    // for is the ascending-group-order fold (bit-identical across threads).
    crate::reduce::grouped_deterministic_sum(
        &mut grad,
        walk.n_groups(),
        nbf_r,
        width * r_bytes,
        |g| Ok(pool.with(|eng| run_group(g, eng))),
    )?;
    stage.end();
    Ok(grad)
}

/// Shared driver for the 1e-derivative shell-pair loops (overlap, kinetic,
/// nuclear). `accum` computes one canonical pair's contribution into the
/// per-group partial using the worker's engine; reduction is the same
/// deterministic grouped sum as the 2e path.
fn par_pair_gradient<M, F>(
    prep: &PreparedBasis,
    natoms: usize,
    mk_engine: M,
    accum: F,
) -> Result<Array2<f64>, FerricError>
where
    M: Fn() -> Result<Engine, FerricError> + Sync,
    F: Fn(&mut Array2<f64>, &mut Engine, usize, usize) + Sync,
{
    let nsh = prep.nshells();
    let pairs: Vec<(usize, usize)> = (0..nsh)
        .flat_map(|s1| (0..=s1).map(move |s2| (s1, s2)))
        .collect();
    let n_pairs = pairs.len();

    // --- memory plane: the shell-pair list. O(nsh²), so far smaller than the
    // 2e path's O(nsh⁴) quartet list, but charged for the same reason: it is
    // resident for the whole call and the pool's job is to see the SUM. Same
    // after-the-build placement as `quads`, and for the same reason -- the
    // `n_pairs < PAR_1E_PAIR_THRESHOLD` branch below must stay a pure
    // function of the basis, never of the ledger.
    let _pairs_charge = ferric_core::memory::pool::reserve_global(
        "HF/KS gradient 1e shell-pair list",
        n_pairs.saturating_mul(std::mem::size_of::<(usize, usize)>()),
    )?;

    let mut grad = Array2::zeros((natoms, 3));
    if n_pairs == 0 {
        return Ok(grad);
    }

    if n_pairs < PAR_1E_PAIR_THRESHOLD {
        let mut eng = mk_engine()?;
        for &(s1, s2) in &pairs {
            accum(&mut grad, &mut eng, s1, s2);
        }
        return Ok(grad);
    }

    let pool = EnginePool::from_fn(&mk_engine)?;
    let group_size = crate::reduce::deterministic_group_size(n_pairs);
    let n_groups = n_pairs.div_ceil(group_size);
    crate::reduce::grouped_deterministic_sum(
        &mut grad,
        n_groups,
        natoms.max(2),
        crate::reduce::default_band_bytes(),
        |g| {
            let lo = g * group_size;
            let hi = (lo + group_size).min(n_pairs);
            let mut local = Array2::<f64>::zeros((natoms, 3));
            for &(s1, s2) in &pairs[lo..hi] {
                pool.with(|eng| accum(&mut local, eng, s1, s2));
            }
            Ok(local)
        },
    )?;
    Ok(grad)
}

/// The nuclear gradient of a Fock-hooked SCF
/// ([`crate::rhf::solve_rhf_with_hook`], [`crate::uhf::solve_uhf_with_hook`],
/// [`crate::rohf::solve_rohf_with_hook`]): `grad`, the built-in gradient of
/// the HOOKED result (from [`restricted_scf_gradient`] or its open-shell
/// siblings), plus `explicit = ∂E_hook/∂R` at fixed AO density, `(natoms, 3)`
/// in Hartree/Bohr.
///
/// The built-in gradient already holds the hook's Pulay term: its
/// energy-weighted density comes from the converged orbitals and eigenvalues
/// of the hooked Fock matrix (or, for ROHF, from the hooked spin Fock
/// matrices). Only the explicit term is the caller's; what it must and must
/// not contain is derived in `book/src/07-hartree-fock/06-fock-hooks.md#fock-hooks-equations`. A
/// mis-shaped or non-finite `explicit` is an error.
pub fn with_fock_hook_gradient(
    grad: Array2<f64>,
    explicit: &Array2<f64>,
) -> Result<Array2<f64>, FerricError> {
    if explicit.dim() != grad.dim() {
        return Err(FerricError::General(format!(
            "Fock-hook gradient: the explicit term has shape {:?}, expected {:?} (natoms, 3)",
            explicit.dim(),
            grad.dim()
        )));
    }
    if explicit.iter().any(|v| !v.is_finite()) {
        return Err(FerricError::General(
            "Fock-hook gradient: the explicit term is not finite".into(),
        ));
    }
    Ok(grad + explicit)
}

/// Build the HF energy-weighted density: W_μν = 2 Σ_i^occ ε_i C_μi C_νi.
/// Contract an arbitrary weight matrix with the overlap first derivative:
/// returns `(natoms, 3)` with `grad[A,c] = Σ_μν W_μν · ∂S_μν/∂R_{A,c}`.
///
/// Unlike [`oneelectron_gradient`]'s Pulay term (which assumes a symmetric `W`
/// and folds a `−` sign in), this is the raw, sign-free `Σ W·dS/dR` for a general
/// (possibly asymmetric) `W`. Both bra- and ket-center derivatives are summed, so
/// `W` is used exactly as given — no implicit symmetrization or factor. The
/// correlated-gradient assembly needs this to contract the asymmetric `im1`/`zeta`
/// Lagrangian matrices with `dS/dR` under PySCF's explicit sign conventions.
pub fn overlap_deriv_contract(
    prep: &PreparedBasis,
    w: &Array2<f64>,
) -> Result<Array2<f64>, FerricError> {
    let natoms = prep.shell_to_atom().iter().copied().max().unwrap_or(0) + 1;
    let dims = prep.shell_dims();
    let offs = prep.shell_offsets();
    let sh2at = prep.shell_to_atom();
    // Canonical shell-pair loop (s1 >= s2). For the off-diagonal pair we add both
    // (μ,ν) and (ν,μ) contributions explicitly, so an asymmetric W is contracted
    // exactly. dS deriv layout: [dx_bra, dy_bra, dz_bra, dx_ket, dy_ket, dz_ket].
    par_pair_gradient(
        prep,
        natoms,
        || Engine::new_1e_deriv(ffi::OP_OVERLAP, prep, 1e-14),
        |local, eng, s1, s2| {
            if let Some(deriv) = eng.compute_1e_deriv_block(prep, s1, s2) {
                let n1 = dims[s1];
                let n2 = dims[s2];
                let block_sz = n1 * n2;
                let a1 = sh2at[s1];
                let a2 = sh2at[s2];
                for i in 0..n1 {
                    for j in 0..n2 {
                        let mu = offs[s1] + i;
                        let nu = offs[s2] + j;
                        let idx = i * n2 + j;
                        // W contribution for this (μ,ν) block. For s1 != s2 the
                        // canonical loop only visits (s1,s2) once, so include the
                        // transposed (ν,μ) weight against the same symmetric dS.
                        let wval = if s1 == s2 {
                            w[(mu, nu)]
                        } else {
                            w[(mu, nu)] + w[(nu, mu)]
                        };
                        for c in 0..3 {
                            let d1 = deriv[c * block_sz + idx];
                            let d2 = deriv[(3 + c) * block_sz + idx];
                            local[(a1, c)] += wval * d1;
                            local[(a2, c)] += wval * d2;
                        }
                    }
                }
            }
        },
    )
}

/// Build the energy-weighted density matrix W = 2 C_occ diag(ε_occ) C_occ^T for gradient evaluation.
pub fn build_energy_weighted_density(result: &ScfResult, nocc: usize) -> Array2<f64> {
    let c = result.mos_r();
    let eps = result.eps_r();
    // W = 2 C_occ diag(ε) C_occ^T. Scale the columns of C_occ by ε first
    // (cw[μ,i] = ε_i C_μi), then one GEMM C_occ · cw^T.
    let c_occ = c.slice(ndarray::s![.., ..nocc]);
    let eps_occ = ndarray::ArrayView1::from(&eps[..nocc]);
    let cw = &c_occ * &eps_occ;
    c_occ.dot(&cw.t()) * 2.0
}

/// Compute the RHF analytical nuclear gradient.
/// Returns a (natoms, 3) array of dE/dR_Ax, dE/dR_Ay, dE/dR_Az per atom.
///
/// Returns `Err(FerricError::Libint(...))` if the molecule contains ghost atoms —
/// gradients with respect to ghost centers are not implemented (they involve a
/// different 1e nuclear derivative structure and are out of scope for CP use-cases
/// where only the real-atom geometry matters).
///
/// # ECPs
///
/// ECP molecules are supported: the `dV_ECP/dR` term is added via
/// [`ecp_gradient`] (libecpint first derivatives), and the nuclear-repulsion
/// derivative uses `effective_z()` to match the energy it differentiates. Both
/// halves are required — before 2026-07-28 the term was missing *and* the
/// nuclear derivative used the bare `z`, so ECP gradients were silently wrong
/// and were temporarily rejected outright. Validated against central finite
/// difference of the total energy on HI/def2-SVP (see
/// `ferric-scf/tests/ecp_rhf.rs`).
///
/// # Density fitting
///
/// When the SCF density-fitted J and/or K (`result.df_jk` is `Some`), the
/// two-electron part differentiates THAT fitted energy — three-centre,
/// auxiliary-centre and metric derivatives, see [`crate::df_gradient`] —
/// rather than the exact four-centre J/K. An all-exact SCF (`df_jk = None`)
/// takes the original four-centre path unchanged. [`uhf_gradient`],
/// [`rohf_gradient`] and the `ks_gradient_*` functions route the same way.
pub fn rhf_gradient(
    mol: &Molecule,
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    result: &ScfResult,
    ext: Option<&ferric_core::external_potential::ExternalPotential>,
) -> Result<Array2<f64>, FerricError> {
    crate::x2c::refuse_relativistic(result.relativistic, "analytic nuclear gradient")?;
    if mol.atoms.iter().any(|a| a.ghost) {
        return Err(FerricError::Libint(
            "rhf_gradient is not implemented for molecules containing ghost atoms \
             (CP gradient requires special treatment of ghost-center derivatives)"
                .into(),
        ));
    }
    let nocc = (mol.nelec() / 2) as usize;
    let w = build_energy_weighted_density(result, nocc);
    let mut grad = closed_shell_hf_gradient(mol, prep, op, bounds, result, &w, ext)?;
    // ECP term: dE/dR gains Σ_μν D_μν dV_ECP_μν/dR whenever the basis carries
    // ECPs. `ecp_gradient` is a no-op (zero work) otherwise, so the
    // all-electron path is unchanged.
    grad += &ecp_gradient(mol, prep, result.density_r())?;
    Ok(grad)
}

/// RHF gradient for an SCF whose exchange came from COSX (`k_builder = "cosx"`).
///
/// Same composition as [`rhf_gradient`] — `V_nn` + 1e + `−W dS` + ECP — but the
/// four-centre integrals supply only Coulomb (`Γ_J = ½·D·D`) and the exchange
/// term `−¼·tr[D K_COSX(D)]` is differentiated on the COSX grid by
/// [`crate::cosx_gradient::cosx_exchange_gradient`]. That is the derivative of
/// the energy the COSX SCF converged; [`rhf_gradient`] after a COSX SCF
/// differentiates exact exchange instead and is off by the COSX grid error
/// (measured 1e-5..3e-4 Ha/Bohr on water).
///
/// With `overlap_fit = true` (the energy default) the fitted energy is not
/// variational, and the gradient is the Z-vector Lagrangian one: the response
/// [`crate::cosx_gradient::fitted_exchange_response`] supplies `Zs` and the
/// Lagrangian `W`, and
///
/// ```text
///   g = V_nn' + tr[(D + Zs) h'] - tr[S' W] + J'(D, D) / 2 + J'(Zs, D)
///       - (1/4) dT(D, D) - (1/2) dT(Zs, D)       (T(Y,B) = tr[Y Q Kt(B)])
/// ```
///
/// (`cosx_gradient` module doc; prototype `scripts/cosx_fit_gradient_proto.py`).
pub fn rhf_gradient_cosx(
    mol: &Molecule,
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    result: &ScfResult,
    ext: Option<&ferric_core::external_potential::ExternalPotential>,
    cosx: &crate::cosx_k::CosxConfig,
) -> Result<Array2<f64>, FerricError> {
    crate::x2c::refuse_relativistic(result.relativistic, "analytic nuclear gradient")?;
    rhf_gradient_cosx_with_q(
        mol,
        prep,
        op,
        bounds,
        result,
        ext,
        cosx,
        crate::cosx_gradient::FitQ::Configured,
    )
}

/// [`rhf_gradient_cosx`] with an explicit [`crate::cosx_gradient::FitQ`].
/// `FitQ::Identity` runs the FITTED (Z-vector Lagrangian) assembly with
/// `Q = I`, where it must reproduce the fit-off gradient — the exactness
/// anchor of the fitted path. Production callers use [`rhf_gradient_cosx`].
#[allow(clippy::too_many_arguments)]
pub fn rhf_gradient_cosx_with_q(
    mol: &Molecule,
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    result: &ScfResult,
    ext: Option<&ferric_core::external_potential::ExternalPotential>,
    cosx: &crate::cosx_k::CosxConfig,
    q: crate::cosx_gradient::FitQ,
) -> Result<Array2<f64>, FerricError> {
    crate::x2c::refuse_relativistic(result.relativistic, "analytic nuclear gradient")?;
    crate::cosx_gradient::check_gradient_supported(cosx)?;
    if mol.atoms.iter().any(|a| a.ghost) {
        return Err(FerricError::Libint(
            "rhf_gradient_cosx is not implemented for molecules containing ghost atoms".into(),
        ));
    }
    let nocc = (mol.nelec() / 2) as usize;
    let d = result.density_r();
    let identity = q == crate::cosx_gradient::FitQ::Identity;
    if !cosx.overlap_fit && !identity {
        let w = build_energy_weighted_density(result, nocc);
        let mut grad = oneelectron_gradient(mol, prep, d, &w, ext)?;
        grad += &cosx_run_coulomb_gradient(mol, prep, op, bounds, result, d, None)?;
        grad += &crate::cosx_gradient::cosx_exchange_gradient(mol, prep, cosx, &[(d, -0.25)])?;
        grad += &ecp_gradient(mol, prep, d)?;
        return Ok(grad);
    }
    // Overlap fit: Z-vector Lagrangian (Hartree-Fock, c_x = 1).
    let resp = crate::cosx_gradient::fitted_exchange_response_routed(
        mol,
        prep,
        bounds,
        cosx,
        &[crate::cosx_gradient::SpinOrbitals {
            c: result.mos_r(),
            eps: result.eps_r(),
            nocc,
            d,
        }],
        1.0,
        q,
        active_df_route(result),
    )?;
    let zs = &resp.zs[0];
    let dz = d + zs;
    let mut grad = oneelectron_gradient(mol, prep, &dz, &resp.w, ext)?;
    grad += &cosx_run_coulomb_gradient(mol, prep, op, bounds, result, d, Some(zs))?;
    grad += &crate::cosx_gradient::cosx_exchange_gradient_bilinear_with_q(
        mol,
        prep,
        cosx,
        &[(d, d, -0.25), (zs, d, -0.5)],
        q,
    )?;
    grad += &ecp_gradient(mol, prep, &dz)?;
    Ok(grad)
}

/// UHF gradient for an SCF whose exchange came from COSX: [`uhf_gradient`]'s
/// composition with `Γ_J = ½·D·D` from the four-centre integrals and the
/// exchange `−½·Σ_σ tr[D_σ K_COSX(D_σ)]` from
/// [`crate::cosx_gradient::cosx_exchange_gradient`]. With the overlap fit, the
/// per-spin Z-vector response is added exactly as in [`rhf_gradient_cosx`]
/// (exchange terms `−½ dT(D_σ, D_σ) − dT(Zs_σ, D_σ)`).
pub fn uhf_gradient_cosx(
    mol: &Molecule,
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    result: &ScfResult,
    ext: Option<&ferric_core::external_potential::ExternalPotential>,
    cosx: &crate::cosx_k::CosxConfig,
) -> Result<Array2<f64>, FerricError> {
    crate::x2c::refuse_relativistic(result.relativistic, "analytic nuclear gradient")?;
    crate::cosx_gradient::check_gradient_supported(cosx)?;
    if mol.atoms.iter().any(|a| a.ghost) {
        return Err(FerricError::Libint(
            "uhf_gradient_cosx is not implemented for molecules containing ghost atoms".into(),
        ));
    }
    if !matches!(result.spin, Spin::Unrestricted) {
        return Err(FerricError::General(
            "uhf_gradient_cosx: ScfResult.spin must be Unrestricted".into(),
        ));
    }
    let nelec = mol.nelec() as i64;
    let two_s = mol.multiplicity as i64 - 1;
    let nocc_a = ((nelec + two_s) / 2) as usize;
    let nocc_b = ((nelec - two_s) / 2) as usize;
    let d_a = &result.density_alpha;
    let d_b = result
        .density_beta
        .as_ref()
        .ok_or_else(|| FerricError::General("uhf_gradient_cosx: missing density_beta".into()))?;
    let d_total = d_a + d_b;
    if !cosx.overlap_fit {
        let w = build_energy_weighted_density_uhf(result, prep, nocc_a, nocc_b)?;
        let mut grad = oneelectron_gradient(mol, prep, &d_total, &w, ext)?;
        grad += &cosx_run_coulomb_gradient(mol, prep, op, bounds, result, &d_total, None)?;
        grad += &crate::cosx_gradient::cosx_exchange_gradient(
            mol,
            prep,
            cosx,
            &[(d_a, -0.5), (d_b, -0.5)],
        )?;
        grad += &ecp_gradient(mol, prep, &d_total)?;
        return Ok(grad);
    }
    // Overlap fit: per-spin Z-vector Lagrangian (Hartree-Fock, c_x = 1).
    require_aufbau_uhf_occupation(
        result,
        prep,
        nocc_a,
        nocc_b,
        "uhf_gradient_cosx (overlap fit)",
    )?;
    let (c_b, eps_b) = match (result.mos_beta.as_ref(), result.eps_beta.as_ref()) {
        (Some(c), Some(e)) => (c, e.as_slice()),
        _ => {
            return Err(FerricError::General(
                "uhf_gradient_cosx: missing beta orbitals".into(),
            ))
        }
    };
    let resp = crate::cosx_gradient::fitted_exchange_response_routed(
        mol,
        prep,
        bounds,
        cosx,
        &[
            crate::cosx_gradient::SpinOrbitals {
                c: &result.mos_alpha,
                eps: &result.eps_alpha,
                nocc: nocc_a,
                d: d_a,
            },
            crate::cosx_gradient::SpinOrbitals {
                c: c_b,
                eps: eps_b,
                nocc: nocc_b,
                d: d_b,
            },
        ],
        1.0,
        crate::cosx_gradient::FitQ::Configured,
        active_df_route(result),
    )?;
    let (zs_a, zs_b) = (&resp.zs[0], &resp.zs[1]);
    let zt = zs_a + zs_b;
    let dz = &d_total + &zt;
    let mut grad = oneelectron_gradient(mol, prep, &dz, &resp.w, ext)?;
    grad += &cosx_run_coulomb_gradient(mol, prep, op, bounds, result, &d_total, Some(&zt))?;
    grad += &crate::cosx_gradient::cosx_exchange_gradient_bilinear(
        mol,
        prep,
        cosx,
        &[
            (d_a, d_a, -0.5),
            (d_b, d_b, -0.5),
            (zs_a, d_a, -1.0),
            (zs_b, d_b, -1.0),
        ],
    )?;
    grad += &ecp_gradient(mol, prep, &dz)?;
    Ok(grad)
}

/// Coulomb gradient of an SCF whose exchange came from COSX:
/// `½ J'(D, D) + J'(Z, D)` (`z = None`: `½ J'(D, D)`), differentiated with the
/// Coulomb builder the SCF actually used.
///
/// * RI-J recorded in `result.df_jk` (the RIJCOSX composite): the RI-J energy
///   `E_J(D) = ½ dᵀV⁻¹d` is quadratic, so the bilinear Z-vector term follows
///   by polarization, `½J'(D,D) + J'(Z,D) = E_J'(D + Z) − E_J'(Z)` (two passes
///   of [`crate::df_gradient::df_j_gradient`]).
/// * Exact J: the four-centre [`twoelectron_j_gradient`] /
///   [`twoelectron_j_gradient_with_response`], unchanged.
///
/// A route that also fitted exchange cannot come with COSX (the solvers refuse
/// or replace DF-K under `k_builder = "cosx"`), so it is an internal error
/// rather than a K term silently dropped.
pub(crate) fn cosx_run_coulomb_gradient(
    mol: &Molecule,
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    result: &ScfResult,
    d: &Array2<f64>,
    z: Option<&Array2<f64>>,
) -> Result<Array2<f64>, FerricError> {
    match active_df_route(result) {
        Some(route) => {
            if route.k_aux.is_some() || route.rsh_k.is_some() {
                return Err(FerricError::General(
                    "COSX gradient: the SCF recorded a density-fitted exchange route next to COSX \
                     exchange; RIJCOSX fits Coulomb only"
                        .into(),
                ));
            }
            match z {
                None => crate::df_gradient::df_j_gradient(mol, prep, route, d),
                Some(z) => {
                    let dz = d + z;
                    let mut g = crate::df_gradient::df_j_gradient(mol, prep, route, &dz)?;
                    g -= &crate::df_gradient::df_j_gradient(mol, prep, route, z)?;
                    Ok(g)
                }
            }
        }
        None => match z {
            None => twoelectron_j_gradient(prep, op, bounds, d),
            Some(z) => twoelectron_j_gradient_with_response(prep, op, bounds, d, z),
        },
    }
}

/// Coulomb-only four-centre gradient `Σ ½·D_μν D_λσ · d(μν|λσ)/dR` — the J half
/// of [`twoelectron_gradient`], for a gradient whose exchange term comes from
/// somewhere else (COSX).
pub fn twoelectron_j_gradient(
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    d: &Array2<f64>,
) -> Result<Array2<f64>, FerricError> {
    if let Some(r) = crate::gradient::gradient_rotation(prep, op, bounds)? {
        return twoelectron_j_gradient(&r.basis.prep, op, &r.bounds, &r.forward(d));
    }
    let max_d = d.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
    par_twoelectron_gradient(prep, op, bounds, max_d, &Gamma::new().coulomb(0.5, d, d))
}

/// Coulomb four-centre gradient with a Z-vector response density:
/// `Σ (μν|λσ)' [½ D_μν D_λσ + ½ (Z_μν D_λσ + D_μν Z_λσ)]`, i.e.
/// `½ J'(D, D) + J'(Z, D)` — the Coulomb part of the fitted-COSX Lagrangian
/// gradient ([`rhf_gradient_cosx`]). `Z = 0` is [`twoelectron_j_gradient`].
pub fn twoelectron_j_gradient_with_response(
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    d: &Array2<f64>,
    z: &Array2<f64>,
) -> Result<Array2<f64>, FerricError> {
    if let Some(r) = crate::gradient::gradient_rotation(prep, op, bounds)? {
        return twoelectron_j_gradient_with_response(
            &r.basis.prep,
            op,
            &r.bounds,
            &r.forward(d),
            &r.forward(z),
        );
    }
    let md = d.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
    let mz = z.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
    // Γ is bounded by |D|(|D| + 2|Z|) <= (max|D| + max|Z|)²: screen on that.
    let gam = Gamma::new()
        .coulomb(0.5, d, d)
        .coulomb(0.5, z, d)
        .coulomb(0.5, d, z);
    par_twoelectron_gradient(prep, op, bounds, md + mz, &gam)
}

/// Refuse a COSMO SCF: `ferric_scf::cosmo` has no nuclear-gradient term (the
/// derivative of the screening-charge energy with respect to the cavity and
/// nuclear positions), so every dispatcher here would return the vacuum-form
/// gradient of a solvated energy. IEF-PCM (`config.pcm`) has one
/// ([`ferric_pcm::pcm_gradient`]). Called by the gradient dispatchers and,
/// before the SCF, by the `preflight_cosx_*` functions the geometry drivers use.
pub fn refuse_cosmo_gradient(config: &crate::rhf::RhfConfig) -> Result<(), FerricError> {
    if config.cosmo.is_some() {
        return Err(FerricError::General(
            "COSMO has no analytic gradient; use [pcm] (IEF-PCM, which has one) or finite \
             differences of the energy. Geometry optimization, saddle/IRC and \
             finite-difference-of-gradient frequencies on a COSMO SCF would otherwise follow \
             the gradient of the vacuum surface."
                .into(),
        ));
    }
    Ok(())
}

/// Refuse a relativistic SCF (`config.relativistic`, X2C-1e) for gradient
/// work: the X2C core Hamiltonian has no nuclear derivative here, so every
/// dispatcher would return the nonrelativistic `T + V` derivative of an X2C
/// energy. Called next to [`refuse_cosmo_gradient`] by the dispatchers and
/// the `preflight_cosx_*` functions, so the geometry drivers (optimize,
/// saddle, IRC, finite-difference-of-gradient frequencies) fail before the
/// SCF; the gradients that take only a result refuse
/// [`ScfResult::relativistic`] themselves.
pub fn refuse_relativistic_gradient(config: &crate::rhf::RhfConfig) -> Result<(), FerricError> {
    crate::x2c::refuse_relativistic(config.relativistic, "analytic nuclear gradient")
}

/// Closed-shell (RHF / RKS) SCF gradient that differentiates the exchange the
/// SCF ACTUALLY built.
///
/// With `config.k_builder = "cosx"` and COSX in effect for this configuration
/// (see [`crate::cosx_gradient::scf_exchange_is_cosx`]), routes to
/// [`rhf_gradient_cosx`] / [`crate::ks_gradient::ks_gradient_closed_with_exchange`];
/// otherwise it is exactly [`rhf_gradient`] / [`crate::ks_gradient::ks_gradient_closed`]
/// (the same calls, so exact-K gradients are unchanged bit for bit).
#[allow(clippy::too_many_arguments)]
pub fn restricted_scf_gradient(
    mol: &Molecule,
    prep: &PreparedBasis,
    bs: &ferric_core::basis::BasisSet,
    op: Operator,
    bounds: &SchwarzBounds,
    config: &crate::rhf::RhfConfig,
    result: &ScfResult,
) -> Result<Array2<f64>, FerricError> {
    refuse_unsupported_gradient_config(config)?;
    refuse_final_pass_result(result)?;
    refuse_fractional_gradient(mol, config, result)?;
    let ext = config.external_potential.as_ref();
    let cosx = crate::cosx_gradient::scf_exchange_is_cosx(config, false)?.then_some(&config.cosx);
    // The SCF's raw RI-JK tensor, when the driver kept one for this gradient.
    let grad = crate::raw_handoff::with_kept_raw(config, || match (config.xc.as_deref(), cosx) {
        (Some(xc), cosx) => {
            closed_ks_gradient_on_scf_grid(mol, prep, bs, op, bounds, xc, result, config, cosx)
        }
        (None, Some(c)) => rhf_gradient_cosx(mol, prep, op, bounds, result, ext, c),
        (None, None) => rhf_gradient(mol, prep, op, bounds, result, ext),
    })?;
    with_pcm_gradient(grad, mol, prep, config, result)
}

/// `grad + ∂E_pcm/∂R` ([`ferric_pcm::pcm_gradient`] at the converged total
/// density) when `config.pcm` is set; `grad` unchanged otherwise. The rest
/// of the gradient already sees the reaction field through the solvated
/// orbitals and energy-weighted density.
fn with_pcm_gradient(
    mut grad: Array2<f64>,
    mol: &Molecule,
    prep: &PreparedBasis,
    config: &crate::rhf::RhfConfig,
    result: &ScfResult,
) -> Result<Array2<f64>, FerricError> {
    if let Some(pcm) = config.pcm.as_ref() {
        grad += &ferric_pcm::pcm_gradient(mol, prep, result.density_total(), pcm)?;
    }
    Ok(grad)
}

/// The closed-shell KS gradient on the XC grids `config`'s SCF ran on.
#[allow(clippy::too_many_arguments)]
fn closed_ks_gradient_on_scf_grid(
    mol: &Molecule,
    prep: &PreparedBasis,
    bs: &ferric_core::basis::BasisSet,
    op: Operator,
    bounds: &SchwarzBounds,
    xc: &str,
    result: &ScfResult,
    config: &crate::rhf::RhfConfig,
    cosx: Option<&crate::cosx_k::CosxConfig>,
) -> Result<Array2<f64>, FerricError> {
    crate::ks_gradient::ks_gradient_closed_with_exchange_on_grids(
        mol,
        prep,
        bs,
        op,
        bounds,
        xc,
        result,
        config.external_potential.as_ref(),
        cosx,
        &crate::ks_gradient::KsGradGrids::from_config(config),
    )
}

/// Open-shell counterpart of [`restricted_scf_gradient`] for a UHF / UKS SCF.
/// COSX exchange is differentiated for UHF ([`uhf_gradient_cosx`]) and UKS
/// ([`crate::ks_gradient::ks_gradient_uks_with_exchange`]; the overlap fit with
/// a functional is refused there); otherwise it is exactly [`uhf_gradient`] /
/// [`crate::ks_gradient::ks_gradient_uks`].
#[allow(clippy::too_many_arguments)]
pub fn unrestricted_scf_gradient(
    mol: &Molecule,
    prep: &PreparedBasis,
    bs: &ferric_core::basis::BasisSet,
    op: Operator,
    bounds: &SchwarzBounds,
    config: &crate::rhf::RhfConfig,
    result: &ScfResult,
) -> Result<Array2<f64>, FerricError> {
    refuse_cosmo_gradient(config)?;
    refuse_relativistic_gradient(config)?;
    refuse_final_pass_result(result)?;
    let ext = config.external_potential.as_ref();
    let cosx = crate::cosx_gradient::scf_exchange_is_cosx(config, true)?;
    let grad = crate::raw_handoff::with_kept_raw(config, || match config.xc.as_deref() {
        // `None` exchange config is exactly `ks_gradient_uks`.
        Some(xc) => crate::ks_gradient::ks_gradient_uks_with_exchange_on_grids(
            mol,
            prep,
            bs,
            op,
            bounds,
            xc,
            result,
            ext,
            cosx.then_some(&config.cosx),
            &crate::ks_gradient::KsGradGrids::from_config(config),
        ),
        None if cosx => uhf_gradient_cosx(mol, prep, op, bounds, result, ext, &config.cosx),
        None => uhf_gradient(mol, prep, op, bounds, result, ext),
    })?;
    with_pcm_gradient(grad, mol, prep, config, result)
}

/// Refuse to differentiate a result whose reported energy came from a COSX
/// final-grid pass: `result.energy` is then `e_final`, while every analytic
/// gradient here is the derivative of the SCF-grid energy, so returning one
/// would pair two surfaces (measured: 2.1e-6..1.6e-5 Ha/Bohr apart on
/// water/6-31G). Run the SCF with [`gradient_task_config`] (the geometry
/// drivers and `run_dft(with_gradient=True)` do).
fn refuse_final_pass_result(result: &ScfResult) -> Result<(), FerricError> {
    if let Some(f) = result.cosx_final {
        return Err(FerricError::General(format!(
            "this SCF result reports a COSX final-grid energy (E_final = {:.10}, SCF grid {:.10}); \
             analytic gradients differentiate the SCF-grid energy, so they are not the gradient \
             of the reported energy. Solve with the final pass off (gradient_task_config / \
             cosx final_grid = None) for gradient work",
            f.e_final, f.e_scf_grid
        )));
    }
    Ok(())
}

/// The SCF config a geometry driver (optimize, finite-difference
/// frequencies) runs with: `config` itself, except that a COSX final-grid
/// pass ([`crate::cosx_k::CosxConfig::final_grid`]) is removed, with a note.
///
/// The final pass is ENERGY-ONLY: it re-evaluates exchange non-self-
/// consistently on a larger grid, and the analytic gradient differentiates
/// the SCF-grid energy (see [`crate::cosx_k::CosxFinalPass`]). A driver that
/// paired the final-grid energy with that gradient would mix two surfaces, so
/// geometry steps use the SCF-grid energy throughout (and skip the extra
/// final-grid K build at every step).
pub fn gradient_task_config(
    config: &crate::rhf::RhfConfig,
) -> std::borrow::Cow<'_, crate::rhf::RhfConfig> {
    if config.k_builder == Some(crate::options::KBuilderKind::Cosx)
        && config.cosx.final_grid.is_some()
    {
        if config.verbose {
            eprintln!(
                "[ferric] COSX final-grid pass skipped for the geometry driver: energies and \
                 gradients use the SCF grid (the final pass is energy-only)"
            );
        }
        let mut c = config.clone();
        c.cosx.final_grid = None;
        std::borrow::Cow::Owned(c)
    } else {
        std::borrow::Cow::Borrowed(config)
    }
}

/// Refuse an analytic gradient of a range-separated hybrid under
/// `rsh_lr_exchange = "cosx"` or `rsh_lr_anchor` ([`crate::rsh_lr`]): the
/// COSX erf gradient is not wired, and the anchored energy is evaluated at a
/// density that is not stationary for the Fock matrix the SCF iterated.
pub fn refuse_rsh_lr_gradient(config: &crate::rhf::RhfConfig) -> Result<(), FerricError> {
    crate::rsh_lr::refuse_nondefault(
        config,
        crate::rsh_lr::config_omega(config),
        "analytic gradients",
    )
}

/// The configuration refusals every analytic gradient and every COSX
/// preflight shares: the non-default long-range RSH routes, COSMO and the
/// relativistic Hamiltonians.
fn refuse_unsupported_gradient_config(config: &crate::rhf::RhfConfig) -> Result<(), FerricError> {
    refuse_rsh_lr_gradient(config)?;
    refuse_cosmo_gradient(config)?;
    refuse_relativistic_gradient(config)
}

/// Refuse the closed-shell gradient of a smeared or maximum-overlap SCF whose
/// density is not made of its first `nocc` orbitals, whole
/// ([`crate::occupations::require_occupied_first`]). The energy-weighted
/// density ([`build_energy_weighted_density`]) takes those orbitals, so with
/// fractional occupations the result is the derivative neither of the energy
/// nor of the free energy (stretched N2/STO-3G, LDA, sigma 0.02 Ha: off by
/// 7.7e-2 and 1.1e-2 Ha/Bohr by finite differences). At the limit of the check
/// (a density deviation of 1e-4) the error is 1e-3 Ha/Bohr or less.
/// A state held by maximum overlap has its occupied orbitals first and passes,
/// aufbau or not, and so does a smeared one whose gap keeps the occupations
/// whole. Decided on the result, so an optimization checks every geometry.
fn refuse_fractional_gradient(
    mol: &Molecule,
    config: &crate::rhf::RhfConfig,
    result: &ScfResult,
) -> Result<(), FerricError> {
    if config.smearing_sigma.is_none() && !config.mom_enabled() {
        return Ok(());
    }
    crate::occupations::require_occupied_first(mol, result, "closed-shell SCF gradient").map(|_| ())
}

/// The reference settings the correlated (RI-MP2-family and RI-dRPA)
/// gradients do not differentiate, for either shell: those of the SCF
/// gradients, smeared or maximum-overlap occupations (their Z-vectors take the
/// lowest orbitals as occupied), a functional, a solvent or polarizable
/// environment, constraints, fractional or symmetry-pinned occupations and
/// COSX exchange.
pub fn refuse_unsupported_correlated_reference(
    config: &crate::rhf::RhfConfig,
) -> Result<(), FerricError> {
    refuse_unsupported_gradient_config(config)?;
    let cosx = config.k_builder == Some(crate::options::KBuilderKind::Cosx);
    let unsupported = [
        (config.smearing_sigma.is_some(), "smearing_sigma"),
        (config.mom_enabled(), "mom_after_iter / mom_reference"),
        (config.xc.is_some(), "a functional (xc)"),
        (config.pcm.is_some(), "a PCM solvent"),
        (config.polarizable.is_some(), "a polarizable environment"),
        (!config.constraints.is_empty(), "cDFT constraints"),
        (config.fractional_occ, "fractional occupations"),
        (config.symmetry, "symmetry-blocked orbitals"),
        (cosx, "COSX exchange (it has no exchange response here)"),
    ];
    match unsupported.iter().find(|(set, _)| *set) {
        Some((_, what)) => Err(FerricError::General(format!(
            "the analytic gradient of a correlated energy is not implemented for a reference SCF \
             with {what}"
        ))),
        None => Ok(()),
    }
}

/// Closed-shell RHF/RKS: refuse BEFORE the SCF a COSX setup whose gradient is
/// not implemented (an invalid grid; overlap fit with a KS functional), so a geometry driver
/// fails fast instead of after a full SCF. `Ok(())` when exchange is not COSX.
pub fn preflight_cosx_restricted(config: &crate::rhf::RhfConfig) -> Result<(), FerricError> {
    refuse_unsupported_gradient_config(config)?;
    if crate::cosx_gradient::scf_exchange_is_cosx(config, false)? {
        crate::cosx_gradient::check_gradient_supported(&config.cosx)?;
        crate::cosx_gradient::check_fitted_ks_supported(&config.cosx, config.xc.as_deref())?;
    }
    Ok(())
}

/// UHF/UKS counterpart of [`preflight_cosx_restricted`]: refuses, before the
/// SCF, a COSX setup whose open-shell gradient is not implemented (a grid
/// the gradient cannot differentiate; the overlap fit with a functional).
pub fn preflight_cosx_unrestricted(config: &crate::rhf::RhfConfig) -> Result<(), FerricError> {
    refuse_unsupported_gradient_config(config)?;
    if crate::cosx_gradient::scf_exchange_is_cosx(config, true)? {
        crate::cosx_gradient::check_gradient_supported(&config.cosx)?;
        crate::cosx_gradient::check_fitted_ks_supported(&config.cosx, config.xc.as_deref())?;
    }
    Ok(())
}

/// ROHF / ROKS counterpart of [`preflight_cosx_restricted`]: refuses, before
/// the SCF, a COSX setup whose restricted-open-shell gradient is not
/// implemented. Fit-off COSX is differentiated
/// ([`restricted_open_scf_gradient`]); the overlap fit is refused for ROHF and
/// ROKS alike — the fitted energy is not variational, and its response would
/// need a ROHF Z-vector (Hartree-Fock) or the XC Fock nuclear derivative
/// (Kohn-Sham), neither of which exists. `Ok(())` when exchange is not COSX.
pub fn preflight_cosx_restricted_open(config: &crate::rhf::RhfConfig) -> Result<(), FerricError> {
    refuse_unsupported_gradient_config(config)?;
    if crate::cosx_gradient::scf_exchange_is_cosx(config, true)? {
        crate::cosx_gradient::check_gradient_supported(&config.cosx)?;
        check_cosx_restricted_open_fit(&config.cosx)?;
    }
    Ok(())
}

/// The ROHF/ROKS overlap-fit refusal (see [`preflight_cosx_restricted_open`]).
fn check_cosx_restricted_open_fit(cosx: &crate::cosx_k::CosxConfig) -> Result<(), FerricError> {
    if cosx.overlap_fit {
        return Err(FerricError::General(
            "COSX analytic gradient: overlap_fit = true is not supported for ROHF/ROKS. The \
             overlap-fitted COSX energy is not variational, and its orbital-response term needs \
             a restricted-open-shell Z-vector (and, for ROKS, the nuclear derivative of the XC \
             Fock matrix), which ferric does not implement. Set cosx_overlap_fit = false for \
             ROHF/ROKS gradient tasks (exact), or use UHF."
                .into(),
        ));
    }
    Ok(())
}

/// ROHF gradient for an SCF whose exchange came from fit-off COSX:
/// [`rohf_gradient`]'s composition (`V_nn` + 1e + `−W dS` with the ROHF
/// spin-Fock `W` + ECP) with Coulomb from the builder the SCF used and the
/// exchange `−½·Σ_σ tr[D_σ K_COSX(D_σ)]` on the COSX grid. Fit-off COSX
/// exchange is a quadratic form whose `D_σ`-derivative is the `K_COSX(D_σ)` in
/// the SCF's spin Focks, so the ROHF energy stays variational in the shared
/// orbitals and no response term is needed. The overlap fit is refused.
pub fn rohf_gradient_cosx(
    mol: &Molecule,
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    result: &ScfResult,
    ext: Option<&ferric_core::external_potential::ExternalPotential>,
    cosx: &crate::cosx_k::CosxConfig,
) -> Result<Array2<f64>, FerricError> {
    crate::x2c::refuse_relativistic(result.relativistic, "analytic nuclear gradient")?;
    crate::cosx_gradient::check_gradient_supported(cosx)?;
    check_cosx_restricted_open_fit(cosx)?;
    if mol.atoms.iter().any(|a| a.ghost) {
        return Err(FerricError::Libint(
            "rohf_gradient_cosx is not implemented for molecules containing ghost atoms".into(),
        ));
    }
    if !matches!(result.spin, Spin::RestrictedOpen) {
        return Err(FerricError::General(
            "rohf_gradient_cosx: ScfResult.spin must be RestrictedOpen".into(),
        ));
    }
    let d_a = &result.density_alpha;
    let d_b = result
        .density_beta
        .as_ref()
        .ok_or_else(|| FerricError::General("rohf_gradient_cosx: missing density_beta".into()))?;
    let d_total = d_a + d_b;
    let w = rohf_energy_weighted_density(result)?;
    let mut grad = oneelectron_gradient(mol, prep, &d_total, &w, ext)?;
    grad += &cosx_run_coulomb_gradient(mol, prep, op, bounds, result, &d_total, None)?;
    grad += &crate::cosx_gradient::cosx_exchange_gradient(
        mol,
        prep,
        cosx,
        &[(d_a, -0.5), (d_b, -0.5)],
    )?;
    grad += &ecp_gradient(mol, prep, &d_total)?;
    Ok(grad)
}

/// Restricted-open-shell counterpart of [`restricted_scf_gradient`] for a
/// ROHF / ROKS SCF: differentiates the exchange the SCF ACTUALLY built.
/// With fit-off COSX in effect, [`rohf_gradient_cosx`] /
/// [`crate::ks_gradient::ks_gradient_roks_with_exchange`]; the overlap fit is
/// refused. Otherwise exactly [`rohf_gradient`] /
/// [`crate::ks_gradient::ks_gradient_roks`].
#[allow(clippy::too_many_arguments)]
pub fn restricted_open_scf_gradient(
    mol: &Molecule,
    prep: &PreparedBasis,
    bs: &ferric_core::basis::BasisSet,
    op: Operator,
    bounds: &SchwarzBounds,
    config: &crate::rhf::RhfConfig,
    result: &ScfResult,
) -> Result<Array2<f64>, FerricError> {
    refuse_cosmo_gradient(config)?;
    refuse_relativistic_gradient(config)?;
    refuse_final_pass_result(result)?;
    let ext = config.external_potential.as_ref();
    let cosx = crate::cosx_gradient::scf_exchange_is_cosx(config, true)?;
    if cosx {
        check_cosx_restricted_open_fit(&config.cosx)?;
    }
    let grad = crate::raw_handoff::with_kept_raw(config, || match config.xc.as_deref() {
        // `None` exchange config is exactly `ks_gradient_roks`.
        Some(xc) => crate::ks_gradient::ks_gradient_roks_with_exchange_on_grids(
            mol,
            prep,
            bs,
            op,
            bounds,
            xc,
            result,
            ext,
            cosx.then_some(&config.cosx),
            &crate::ks_gradient::KsGradGrids::from_config(config),
        ),
        None if cosx => rohf_gradient_cosx(mol, prep, op, bounds, result, ext, &config.cosx),
        None => rohf_gradient(mol, prep, op, bounds, result, ext),
    })?;
    with_pcm_gradient(grad, mol, prep, config, result)
}

/// Closed-shell one- plus two-electron HF gradient of `result`'s energy: the
/// fitted route when the SCF density-fitted J/K, else the original
/// four-centre `hf_gradient_with_density` path, unchanged.
fn closed_shell_hf_gradient(
    mol: &Molecule,
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    result: &ScfResult,
    w: &Array2<f64>,
    ext: Option<&ferric_core::external_potential::ExternalPotential>,
) -> Result<Array2<f64>, FerricError> {
    let dens = crate::df_gradient::TwoElectronDensity::Closed(result.density_r());
    match fitted_hf_gradient(mol, prep, op, bounds, result, dens, w, ext)? {
        Some(g) => Ok(g),
        None => hf_gradient_with_density(mol, prep, op, bounds, result.density_r(), w, ext),
    }
}

/// One-electron plus FITTED two-electron Hartree–Fock gradient when the SCF
/// density-fitted J and/or K (see [`crate::df_gradient`]); `None` for an
/// all-exact SCF, whose caller keeps its original four-centre path.
#[allow(clippy::too_many_arguments)]
fn fitted_hf_gradient(
    mol: &Molecule,
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    result: &ScfResult,
    dens: crate::df_gradient::TwoElectronDensity<'_>,
    w: &Array2<f64>,
    ext: Option<&ferric_core::external_potential::ExternalPotential>,
) -> Result<Option<Array2<f64>>, FerricError> {
    let Some(route) = active_df_route(result) else {
        return Ok(None);
    };
    let d_total = match &dens {
        crate::df_gradient::TwoElectronDensity::Closed(d) => (*d).clone(),
        crate::df_gradient::TwoElectronDensity::Open { alpha, beta } => *alpha + *beta,
    };
    let mut g = oneelectron_gradient(mol, prep, &d_total, w, ext)?;
    g += &crate::df_gradient::routed_two_electron_gradient(
        mol,
        prep,
        op,
        bounds,
        dens,
        route,
        crate::df_gradient::ExchangeMix::hartree_fock(),
    )?;
    Ok(Some(g))
}

/// The density-fitting route of `result`, if any two-electron term of its
/// energy was fitted. `None` → every gradient entry point keeps its exact
/// four-centre path byte-for-byte.
pub(crate) fn active_df_route(result: &ScfResult) -> Option<&crate::result::DfJkRoute> {
    result.df_jk.as_ref().filter(|r| r.is_active())
}

/// [`rhf_gradient`] with EXACT four-centre J/K regardless of how the SCF
/// built them — the pre-2026-09-24 behaviour of `rhf_gradient`.
///
/// Only for composite gradients that subtract an RHF gradient from a total
/// whose Hartree-Fock part they themselves build with exact integrals (the
/// SCS-MP2 scaling in `ferric_mp2::gradient`): mixing a fitted `rhf_gradient`
/// into that difference would leave the fitted-vs-exact HF difference inside
/// the "correlation" part. It is NOT the derivative of a density-fitted SCF
/// energy; use [`rhf_gradient`] for that.
pub fn rhf_gradient_exact_jk(
    mol: &Molecule,
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    result: &ScfResult,
    ext: Option<&ferric_core::external_potential::ExternalPotential>,
) -> Result<Array2<f64>, FerricError> {
    crate::x2c::refuse_relativistic(result.relativistic, "analytic nuclear gradient")?;
    let mut exact = result.clone();
    exact.df_jk = None;
    rhf_gradient(mol, prep, op, bounds, &exact, ext)
}

/// [`rhf_gradient`] plus the QM-atom-centre Fock-term contribution of
/// Thole-damped polarizable embedding (Lane B, Task B3) — a thin wrapper
/// rather than a new parameter on `rhf_gradient` itself, so the other
/// (numerous) existing call sites of `rhf_gradient` are completely
/// unaffected (zero risk of a signature-change regression outside this
/// lane). `sites`/`dipoles` are typically `config.polarizable.as_ref()`
/// and `result.induced_dipoles.as_ref()`; when either is `None` this is
/// EXACTLY `rhf_gradient` (see [`crate::polarizable::qm_gradient_contribution`]
/// for why the fixed-mu QM-centre term is a plain Hellmann-Feynman
/// contraction, no `W`-vs-naive subtlety unlike [`crate::polarizable::site_gradient`]).
#[allow(clippy::too_many_arguments)]
pub fn rhf_gradient_with_polarizable(
    mol: &Molecule,
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    result: &ScfResult,
    ext: Option<&ferric_core::external_potential::ExternalPotential>,
    sites: Option<&crate::polarizable::PolarizableSites>,
    dipoles: Option<&Array2<f64>>,
) -> Result<Array2<f64>, FerricError> {
    crate::x2c::refuse_relativistic(result.relativistic, "analytic nuclear gradient")?;
    let mut grad = rhf_gradient(mol, prep, op, bounds, result, ext)?;
    if let (Some(sites), Some(dipoles)) = (sites, dipoles) {
        grad += &crate::polarizable::polarizable_gradient_term(
            mol,
            prep,
            sites,
            dipoles,
            result.density_r(),
        )?;
    }
    Ok(grad)
}

/// [`uhf_gradient`] plus the QM-atom-centre Fock-term contribution of
/// Thole-damped polarizable embedding — the UHF sibling of
/// [`rhf_gradient_with_polarizable`]. `sites`/`dipoles` are typically
/// `config.polarizable.as_ref()` and `result.induced_dipoles.as_ref()`;
/// when either is `None`, or `sites.sites` is empty, this is EXACTLY
/// `uhf_gradient` (`polarizable_gradient_term` returns an all-zero array
/// in that case, added unconditionally so both branches share one code
/// path rather than an `if`/`else` that could silently diverge — pinned
/// by `uhf_gradient_with_polarizable_none_matches_plain_uhf_gradient`).
/// The added term uses `result.density_total()` (`= density_alpha +
/// density_beta` for UHF), matching
/// [`crate::polarizable::qm_gradient_contribution`]'s documented
/// total-density-only dependence — see that function's doc for why this
/// term needs no UHF-specific derivation.
#[allow(clippy::too_many_arguments)]
pub fn uhf_gradient_with_polarizable(
    mol: &Molecule,
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    result: &ScfResult,
    ext: Option<&ferric_core::external_potential::ExternalPotential>,
    sites: Option<&crate::polarizable::PolarizableSites>,
    dipoles: Option<&Array2<f64>>,
) -> Result<Array2<f64>, FerricError> {
    crate::x2c::refuse_relativistic(result.relativistic, "analytic nuclear gradient")?;
    let mut grad = uhf_gradient(mol, prep, op, bounds, result, ext)?;
    if let (Some(sites), Some(dipoles)) = (sites, dipoles) {
        grad += &crate::polarizable::polarizable_gradient_term(
            mol,
            prep,
            sites,
            dipoles,
            result.density_total(),
        )?;
    }
    Ok(grad)
}

/// ECP contribution to the nuclear gradient:
/// `dE_ECP/dR_{A,c} = Σ_μν D_μν dV_ECP_μν/dR_{A,c}`.
///
/// Returns a zero `(natoms, 3)` array when the basis carries no ECPs, so callers
/// can add it unconditionally without changing the all-electron result.
///
/// `V_ECP` enters the energy through `hcore_ecp` as a plain one-electron
/// operator, so its gradient is the same simple density contraction as `dT/dR`
/// and `dV_nuc/dR` — there is no Pulay-type term beyond the `−W·dS/dR` already
/// carried by [`oneelectron_gradient`], because the AO basis derivative is
/// already accounted for there. libecpint sums the bra-, ket-, and
/// ECP-center contributions per atom internally.
///
/// The density passed must be the SPIN-SUMMED (total) AO density, matching the
/// convention `oneelectron_gradient` uses for the other 1e terms.
pub fn ecp_gradient(
    mol: &Molecule,
    prep: &PreparedBasis,
    d: &Array2<f64>,
) -> Result<Array2<f64>, FerricError> {
    let natoms = mol.atoms.len();
    let Some(derivs) = ferric_integrals::oneelectron::ecp_potential_deriv(mol, prep.basis_set())?
    else {
        return Ok(Array2::zeros((natoms, 3)));
    };
    if derivs.len() != natoms {
        return Err(FerricError::Libint(format!(
            "ecp_gradient: got {} atom blocks, expected {natoms}",
            derivs.len()
        )));
    }
    let mut grad = Array2::zeros((natoms, 3));
    for (a, block) in derivs.iter().enumerate() {
        for (c, dv) in block.iter().enumerate() {
            if dv.dim() != d.dim() {
                return Err(FerricError::Libint(format!(
                    "ecp_gradient: dV_ECP shape {:?} != density shape {:?}",
                    dv.dim(),
                    d.dim()
                )));
            }
            // Σ_μν D_μν (dV_ECP/dR)_μν
            grad[(a, c)] = d.iter().zip(dv.iter()).map(|(x, y)| x * y).sum::<f64>();
        }
    }
    Ok(grad)
}

/// Compute nuclear gradient using provided density and energy-weighted density.
///
/// Shared core of both the RHF gradient and correlated gradients (which pass
/// relaxed densities). Includes nuclear repulsion, 1e (dS, dT, dV), and
/// 4-center 2e contributions.
pub fn hf_gradient_with_density(
    mol: &Molecule,
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    d: &Array2<f64>,
    w: &Array2<f64>,
    ext: Option<&ferric_core::external_potential::ExternalPotential>,
) -> Result<Array2<f64>, FerricError> {
    let mut grad = oneelectron_gradient(mol, prep, d, w, ext)?;
    grad += &twoelectron_gradient(prep, op, bounds, d)?;
    Ok(grad)
}

/// Compute one-electron gradient contributions: nuclear repulsion + dS, dT, dV.
///
/// Takes the density `d` (for kinetic + nuclear attraction derivatives) and the
/// energy-weighted density `w` (for overlap / Pulay force). Returns a `(natoms, 3)`
/// gradient array.
///
/// `ext`, when `Some`, adds the external-potential gradient contributions:
/// charge-electron (Hellmann-Feynman, via the shared nuclear-attraction
/// derivative engine extended with `set_point_charges_extra`/
/// `compute_1e_deriv_block_n`), charge-nuclear and field-nuclear (classical
/// Coulomb terms, via `ExternalPotential::charge_nuclear_gradient`/
/// `field_nuclear_gradient`), and — when a field is present — the
/// field-density Hellmann-Feynman term `d/dR_A [Σ_μν D_μν (E·<μ|r|ν>)]`.
///
/// The field-density term is evaluated by **finite difference** of
/// `oneelectron::field_hcore_term` contracted with the fixed density `D`,
/// not via a native libint2 analytical derivative. This was a deliberate
/// choice, not an oversight: the shim's derivative dispatcher
/// (`op_for_kind` in `shim.cc`, shared by `scf_engine_create_deriv`) has no
/// case for the `emultipole1` operator (dipole integrals in this codebase
/// go through a separate, non-derivative-capable `scf_compute_dipole` path
/// built directly from a hardcoded `Operator::emultipole1` engine — see
/// `shim.cc`'s "Electric dipole integrals via emultipole1" section). Passing
/// `ffi::OP_EMULTIPOLE1` (103) to `scf_engine_create_deriv` therefore returns
/// NULL. Adding a native emultipole1-derivative shim function is out of
/// scope for this plan (would require new C++), so this term uses the
/// finite-difference fallback at fixed `D` (cheap: O(natoms) hcore rebuilds,
/// not full SCF re-solves) with `h = 1e-4`, matching this file's other
/// finite-difference gradient checks.
///
/// `ext = None` reproduces the pre-external-potential gradient exactly.
pub fn oneelectron_gradient(
    mol: &Molecule,
    prep: &PreparedBasis,
    d: &Array2<f64>,
    w: &Array2<f64>,
    ext: Option<&ferric_core::external_potential::ExternalPotential>,
) -> Result<Array2<f64>, FerricError> {
    let natoms = mol.atoms.len();
    let dims = prep.shell_dims();
    let offs = prep.shell_offsets();
    let sh2at = prep.shell_to_atom();

    let mut grad = Array2::zeros((natoms, 3));

    // 1. Nuclear repulsion gradient (ghost atoms: zero charge, skip)
    for i in 0..natoms {
        if mol.atoms[i].ghost {
            continue;
        }
        for j in (i + 1)..natoms {
            if mol.atoms[j].ghost {
                continue;
            }
            let a = &mol.atoms[i];
            let b = &mol.atoms[j];
            let dx = a.x - b.x;
            let dy = a.y - b.y;
            let dz = a.zpos - b.zpos;
            let r2 = dx * dx + dy * dy + dz * dz;
            let r = r2.sqrt();
            // MUST be effective_z(), not the bare z: the ENERGY being
            // differentiated (`Molecule::nuclear_repulsion`) uses effective_z(),
            // which is `z − n_core_ecp` for an ECP atom. Using the bare z here
            // made the classical term disagree with its own energy on every ECP
            // molecule. Identical to `z` for all-electron atoms, so the
            // all-electron gradient is unchanged.
            let za = a.effective_z() as f64;
            let zb = b.effective_z() as f64;
            let f_over_r3 = za * zb / (r * r2);
            grad[(i, 0)] -= f_over_r3 * dx;
            grad[(i, 1)] -= f_over_r3 * dy;
            grad[(i, 2)] -= f_over_r3 * dz;
            grad[(j, 0)] += f_over_r3 * dx;
            grad[(j, 1)] += f_over_r3 * dy;
            grad[(j, 2)] += f_over_r3 * dz;
        }
    }

    // 2. One-electron gradient: Σ_μν D_μν dH_μν/dR - Σ_μν W_μν dS_μν/dR
    // H = T + V, so we need dT/dR, dV/dR, dS/dR
    //
    // Each piece is a canonical shell-pair loop fanned out through
    // par_pair_gradient (deterministic grouped reduction, per-worker engines).

    // 2a. Overlap derivative (Pulay force): -W_μν dS_μν/dR
    grad += &par_pair_gradient(
        prep,
        natoms,
        || Engine::new_1e_deriv(ffi::OP_OVERLAP, prep, 1e-14),
        |local, eng, s1, s2| {
            if let Some(deriv) = eng.compute_1e_deriv_block(prep, s1, s2) {
                let n1 = dims[s1];
                let n2 = dims[s2];
                let block_sz = n1 * n2;
                let a1 = sh2at[s1];
                let a2 = sh2at[s2];
                for i in 0..n1 {
                    for j in 0..n2 {
                        let mu = offs[s1] + i;
                        let nu = offs[s2] + j;
                        let idx = i * n2 + j;
                        let wval = if s1 == s2 {
                            w[(mu, nu)]
                        } else {
                            2.0 * w[(mu, nu)]
                        };
                        for c in 0..3 {
                            // deriv layout: [dx1, dy1, dz1, dx2, dy2, dz2]
                            let d1 = deriv[c * block_sz + idx];
                            let d2 = deriv[(3 + c) * block_sz + idx];
                            local[(a1, c)] -= wval * d1;
                            local[(a2, c)] -= wval * d2;
                        }
                    }
                }
            }
        },
    )?;

    // 2b. Kinetic derivative: D_μν dT_μν/dR
    grad += &par_pair_gradient(
        prep,
        natoms,
        || Engine::new_1e_deriv(ffi::OP_KINETIC, prep, 1e-14),
        |local, eng, s1, s2| {
            if let Some(deriv) = eng.compute_1e_deriv_block(prep, s1, s2) {
                let n1 = dims[s1];
                let n2 = dims[s2];
                let block_sz = n1 * n2;
                let a1 = sh2at[s1];
                let a2 = sh2at[s2];
                for i in 0..n1 {
                    for j in 0..n2 {
                        let mu = offs[s1] + i;
                        let nu = offs[s2] + j;
                        let idx = i * n2 + j;
                        let dval = if s1 == s2 {
                            d[(mu, nu)]
                        } else {
                            2.0 * d[(mu, nu)]
                        };
                        for c in 0..3 {
                            let d1 = deriv[c * block_sz + idx];
                            let d2 = deriv[(3 + c) * block_sz + idx];
                            local[(a1, c)] += dval * d1;
                            local[(a2, c)] += dval * d2;
                        }
                    }
                }
            }
        },
    )?;

    // 2c. Nuclear attraction derivative: D_μν dV_μν/dR
    // Nuclear has 2 shell centers + natoms nuclear centers = 2+natoms centers for derivatives
    // But libint2 only returns derivatives w.r.t. the 2 shell centers for nuclear operator.
    // The nuclear center derivatives need separate handling.
    // Actually for nuclear integrals, libint2 returns derivatives w.r.t. all centers:
    // For 2 shell centers, results has 3*(2+natoms) entries when using the nuclear operator.
    // This is complex — let me use a simpler approach: finite difference on V for now,
    // and use the Hellmann-Feynman term for the nuclear derivative.
    //
    // The proper approach for dV/dR:
    // dV/dR_A = Σ_μν D_μν [dV_μν/dR_A(shell) + dV_μν/dR_A(nuclear)]
    // The shell derivative part is the Pulay-like term from shells on atom A.
    // The nuclear (Hellmann-Feynman) part is: Σ_μν D_μν d/dR_A [Σ_C Z_C/|r-R_C|]
    // which only contributes when A is one of the nuclear centers.
    //
    // For the Hellmann-Feynman nuclear attraction gradient, we need:
    // dV/dR_A = -Z_A Σ_μν D_μν <μ| (r-R_A)/|r-R_A|^3 |ν>
    // This is equivalent to the electric field integral at nucleus A, contracted with D.
    //
    // However, libint2's nuclear operator derivative engine handles all of this in one shot:
    // for deriv_order=1 with nuclear operator, it returns 3*(2 + N_charges) derivative blocks.
    // Blocks 0-5 are d/d(shell center 1) and d/d(shell center 2) as usual.
    // Blocks 6, 7, 8 are d/d(charge center 0) (x, y, z).
    // Blocks 9, 10, 11 are d/d(charge center 1), etc.
    //
    // So we need to handle this specially.
    let extra_charges: &[ferric_core::external_potential::PointCharge] =
        ext.map(|e| e.point_charges.as_slice()).unwrap_or(&[]);
    let n_charges = natoms + extra_charges.len();

    grad += &par_pair_gradient(
        prep,
        natoms,
        || {
            let mut eng = Engine::new_1e_deriv(ffi::OP_NUCLEAR, prep, 1e-14)?;
            eng.set_point_charges_extra(prep, extra_charges)?;
            Ok(eng)
        },
        |local, eng, s1, s2| {
            // Engine::compute_1e_deriv_block_n sizes its buffer for
            // 3*(2 + n_charges) blocks: blocks 0-5 are the two shell-center
            // derivatives, blocks 6..6+3*natoms are the real-atom nuclear
            // centers, and blocks 6+3*natoms..6+3*n_charges (when extra
            // charges are present) are the external-charge centers.
            if let Some(deriv) = eng.compute_1e_deriv_block_n(prep, s1, s2, n_charges) {
                let n1 = dims[s1];
                let n2 = dims[s2];
                let block_sz = n1 * n2;
                let a1 = sh2at[s1];
                let a2 = sh2at[s2];
                for i in 0..n1 {
                    for j in 0..n2 {
                        let mu = offs[s1] + i;
                        let nu = offs[s2] + j;
                        let idx = i * n2 + j;
                        let dval = if s1 == s2 {
                            d[(mu, nu)]
                        } else {
                            2.0 * d[(mu, nu)]
                        };
                        // Shell center derivatives (first 6 blocks)
                        for c in 0..3 {
                            local[(a1, c)] += dval * deriv[c * block_sz + idx];
                            local[(a2, c)] += dval * deriv[(3 + c) * block_sz + idx];
                        }
                        // Real-atom nuclear-center derivatives only (blocks
                        // 6..6+3*natoms) — external-charge blocks
                        // (6+3*natoms..6+3*n_charges) are written by libint2
                        // but deliberately NOT accumulated into `local`,
                        // since `local`/`grad` are sized (natoms, 3): no
                        // force is reported on the external charges
                        // themselves (they are fixed, not gradient
                        // variables).
                        for atom_c in 0..natoms {
                            for c in 0..3 {
                                let blk = 6 + atom_c * 3 + c;
                                local[(atom_c, c)] += dval * deriv[blk * block_sz + idx];
                            }
                        }
                    }
                }
            }
        },
    )?;

    // External-potential classical + Hellmann-Feynman terms that don't come
    // from the shared nuclear-attraction engine above.
    if let Some(ext) = ext {
        grad += &ext.charge_nuclear_gradient(mol);
        grad += &ext.field_nuclear_gradient(mol);
        if let Some(field) = ext.field {
            // Field-density Hellmann-Feynman term — see the doc comment on
            // this function for why finite difference (not a native libint2
            // derivative) is used here.
            let bs = prep.basis_set();
            grad += &field_density_gradient_fd(mol, bs, d, field)?;
        }
        if !ext.smeared_charges.is_empty() {
            grad += &smeared_charge_qm_gradient(prep, d, &ext.smeared_charges)?;
        }
    }

    Ok(grad)
}

/// QM-atom-centre Hellmann-Feynman gradient contribution of the
/// Gaussian-smeared MM charges' hcore term
/// `V_μν = -Σ_i q_i (μν|g_i) / norm_i` (see
/// `oneelectron::smeared_attraction`): `dE/dR_A = Σ_μν D_μν dV_μν/dR_A`.
///
/// Uses `Engine::compute_eri3_deriv`'s 9-block layout — `[d/d(site), d/d(sh1),
/// d/d(sh2)] × [x, y, z]`, each block `np*n1*n2` doubles (`np = 1` here, one
/// function per site s-shell) — and accumulates ONLY the `sh1`/`sh2` (blocks
/// 1, 2) obs-centre derivatives into `grad`, which is `(natoms, 3)` over the
/// QM molecule. The site-centre derivative (block 0) is NOT accumulated here
/// (the sites are not QM atoms); [`smeared_site_forces`] uses translational
/// invariance (block 0 = −(block 1 + block 2), proved by
/// `engine.rs::test_eri3_deriv_translational_invariance`) to get the site's
/// own force from the SAME two blocks this function reads, without a
/// separate integral evaluation.
fn smeared_charge_qm_gradient(
    prep: &PreparedBasis,
    d: &Array2<f64>,
    smeared: &[ferric_core::external_potential::SmearedCharge],
) -> Result<Array2<f64>, FerricError> {
    use ferric_core::external_potential::SmearedCharge;
    use ferric_integrals::operator::Operator;
    use ferric_integrals::site_basis::SiteBasis;

    let natoms = prep
        .shell_to_atom()
        .iter()
        .copied()
        .max()
        .map(|m| m + 1)
        .unwrap_or(0);
    let mut grad = Array2::<f64>::zeros((natoms, 3));
    if smeared.is_empty() {
        return Ok(grad);
    }

    let sites: Vec<[f64; 4]> = smeared
        .iter()
        .map(|s: &SmearedCharge| [s.x, s.y, s.z, 1.0 / (s.width * s.width)])
        .collect();
    let site_basis = SiteBasis::new(&sites, 0)?;

    let mut eng = Engine::new_3center_deriv(Operator::coulomb(), prep, &site_basis.prep, 1e-14)?;
    let offs = prep.shell_offsets();
    let dims = prep.shell_dims();
    let sh2at = prep.shell_to_atom();
    let nsh = prep.nshells();

    for (i, sc) in smeared.iter().enumerate() {
        let sh_p = site_basis.site_shell[i];
        let norm = site_basis.norm_int[i];
        for s1 in 0..nsh {
            for s2 in 0..nsh {
                let Some(deriv) = eng.compute_eri3_deriv(prep, &site_basis.prep, sh_p, s1, s2)
                else {
                    continue;
                };
                let n1 = dims[s1];
                let n2 = dims[s2];
                let block_sz = n1 * n2;
                let a1 = sh2at[s1];
                let a2 = sh2at[s2];
                for a in 0..n1 {
                    for b in 0..n2 {
                        let mu = offs[s1] + a;
                        let nu = offs[s2] + b;
                        let idx = a * n2 + b;
                        let dval = d[(mu, nu)];
                        // dV_μν/dR = -q/norm * d(μν|g)/dR
                        let coeff = -sc.q / norm * dval;
                        for c in 0..3 {
                            // block 1 = d/d(sh1 center), block 2 = d/d(sh2 center)
                            let d1 = deriv[(3 + c) * block_sz + idx];
                            let d2 = deriv[(6 + c) * block_sz + idx];
                            grad[(a1, c)] += coeff * d1;
                            grad[(a2, c)] += coeff * d2;
                        }
                    }
                }
            }
        }
    }
    Ok(grad)
}

/// dE/dR of the SCF energy with respect to each Gaussian-smeared MM site's
/// OWN position (i.e. the force convention `mm_forces` needs is `-` this),
/// from the same `V_μν = -Σ_i q_i (μν|g_i)/norm_i` term
/// `smeared_charge_qm_gradient` differentiates.
///
/// By translational invariance of the 3-centre integral `(μν|g_i)` (site
/// center + the two obs shell centers, three centers total — proved by
/// `engine.rs::test_eri3_deriv_translational_invariance`, block 0 + block 1 +
/// block 2 = 0 elementwise), `dE/dR_site = -(dE/dR_sh1 + dE/dR_sh2)` for
/// every shell-pair contribution: the site derivative never needs to be
/// evaluated on its own, it falls out of the SAME two obs-centre blocks
/// `smeared_charge_qm_gradient` already reads.
///
/// Returns one `[f64; 3]` per site, in `smeared` order (this is `dE/dR`, NOT
/// the force `qmmm::mm_forces` returns for point charges — negate it for a
/// force, matching that function's documented sign convention).
pub fn smeared_site_forces(
    mol: &Molecule,
    prep: &PreparedBasis,
    density: &Array2<f64>,
    smeared: &[ferric_core::external_potential::SmearedCharge],
) -> Result<Vec<[f64; 3]>, FerricError> {
    use ferric_core::external_potential::SmearedCharge;
    use ferric_integrals::operator::Operator;
    use ferric_integrals::site_basis::SiteBasis;

    if smeared.is_empty() {
        return Ok(Vec::new());
    }

    let sites: Vec<[f64; 4]> = smeared
        .iter()
        .map(|s: &SmearedCharge| [s.x, s.y, s.z, 1.0 / (s.width * s.width)])
        .collect();
    let site_basis = SiteBasis::new(&sites, 0)?;

    let mut eng = Engine::new_3center_deriv(Operator::coulomb(), prep, &site_basis.prep, 1e-14)?;
    let offs = prep.shell_offsets();
    let dims = prep.shell_dims();
    let nsh = prep.nshells();

    let mut out = vec![[0.0_f64; 3]; smeared.len()];
    for (i, sc) in smeared.iter().enumerate() {
        let sh_p = site_basis.site_shell[i];
        let norm = site_basis.norm_int[i];
        let mut site_grad = [0.0_f64; 3];
        for s1 in 0..nsh {
            for s2 in 0..nsh {
                let Some(deriv) = eng.compute_eri3_deriv(prep, &site_basis.prep, sh_p, s1, s2)
                else {
                    continue;
                };
                let n1 = dims[s1];
                let n2 = dims[s2];
                let block_sz = n1 * n2;
                for a in 0..n1 {
                    for b in 0..n2 {
                        let mu = offs[s1] + a;
                        let nu = offs[s2] + b;
                        let idx = a * n2 + b;
                        let coeff = -sc.q / norm * density[(mu, nu)];
                        for c in 0..3 {
                            let d1 = deriv[(3 + c) * block_sz + idx];
                            let d2 = deriv[(6 + c) * block_sz + idx];
                            // dE/dR_site = -(dE/dR_sh1 + dE/dR_sh2) by
                            // translational invariance (see doc comment).
                            site_grad[c] += -coeff * (d1 + d2);
                        }
                    }
                }
            }
        }
        out[i] = site_grad;
    }
    // Classical nuclear-charge/site-charge term: E = sum_A Z_A q_i erf/R
    // depends on the site position exactly as it does on each atom, so
    // ferric_core::external_potential::ExternalPotential::smeared_charge_nuclear_site_gradient
    // (dE/dR_site) must be added -- the electronic Hellmann-Feynman term
    // above accounts only for the one-electron hcore contraction, not the
    // classical Z_A*q_i term also present in ExternalPotential::charge_nuclear_energy.
    let classical = ferric_core::external_potential::ExternalPotential {
        point_charges: Vec::new(),
        smeared_charges: smeared.to_vec(),
        field: None,
    }
    .smeared_charge_nuclear_site_gradient(mol);
    for (o, c) in out.iter_mut().zip(classical.iter()) {
        o[0] += c[0];
        o[1] += c[1];
        o[2] += c[2];
    }
    Ok(out)
}

/// Field-density Hellmann-Feynman gradient via finite difference of the
/// field one-electron term, contracted with the fixed density `D`.
///
/// This is O(natoms) hcore rebuilds at fixed `D` (not a full SCF re-solve),
/// cheap relative to the SCF itself. See the doc comment on
/// [`oneelectron_gradient`] for why this term does not use a native libint2
/// analytical derivative (no `emultipole1`-derivative shim function exists).
fn field_density_gradient_fd(
    mol: &Molecule,
    bs: &ferric_core::basis::BasisSet,
    d: &Array2<f64>,
    field: [f64; 3],
) -> Result<Array2<f64>, FerricError> {
    let natoms = mol.atoms.len();
    let mut grad = Array2::zeros((natoms, 3));
    let h = 1e-4;
    for a in 0..natoms {
        for c in 0..3 {
            let mut mol_p = mol.clone();
            let mut mol_m = mol.clone();
            match c {
                0 => {
                    mol_p.atoms[a].x += h;
                    mol_m.atoms[a].x -= h;
                }
                1 => {
                    mol_p.atoms[a].y += h;
                    mol_m.atoms[a].y -= h;
                }
                _ => {
                    mol_p.atoms[a].zpos += h;
                    mol_m.atoms[a].zpos -= h;
                }
            }
            let prep_p = PreparedBasis::new(&mol_p, bs)?;
            let prep_m = PreparedBasis::new(&mol_m, bs)?;
            let e_p: f64 =
                (d * &ferric_integrals::oneelectron::field_hcore_term(&prep_p, field)?).sum();
            let e_m: f64 =
                (d * &ferric_integrals::oneelectron::field_hcore_term(&prep_m, field)?).sum();
            grad[(a, c)] = (e_p - e_m) / (2.0 * h);
        }
    }
    Ok(grad)
}

/// Compute the 4-center two-electron gradient contribution: Σ Γ_μνλσ d(μν|λσ)/dR.
///
/// Uses the two-particle density Γ built from the provided one-particle density `d`:
///   Γ_μνλσ = 0.5 D_μν D_λσ - 0.25 D_μλ D_νσ
///
/// Returns a `(natoms, 3)` gradient array.
pub fn twoelectron_gradient(
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    d: &Array2<f64>,
) -> Result<Array2<f64>, FerricError> {
    if let Some(r) = crate::gradient::gradient_rotation(prep, op, bounds)? {
        return twoelectron_gradient(&r.basis.prep, op, &r.bounds, &r.forward(d));
    }
    // The 2e gradient contribution from each integral (μν|λσ) is:
    //   Γ_μνλσ * d(μν|λσ)/dR
    // where Γ_μνλσ = 0.5*D_μν*D_λσ - 0.25*D_μλ*D_νσ.
    // Canonical-quartet enumeration, permutational symmetry, and the parallel
    // deterministic reduction all live in par_twoelectron_gradient.
    let max_d = d.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
    par_twoelectron_gradient(prep, op, bounds, max_d, &Gamma::rhf(d))
}

/// Bilinear two-electron gradient: `Σ Γ(D1,D2)_μνλσ · d(μν|λσ)/dR`.
///
/// Uses the symmetrized bilinear 2-particle density
/// `Γ(D1,D2)_μνλσ = 0.25(D1_μν D2_λσ + D2_μν D1_λσ) − 0.125(D1_μλ D2_νσ + D2_μλ D1_νσ)`,
/// the polarization of the quadratic RHF `Γ(D)` (so `Γ(D,D) ≡ gamma(D)` and this
/// reduces to [`twoelectron_gradient`] when `D1 == D2`).
///
/// This is the exact form the correlated (MP2) gradient needs for the
/// two-electron-integral-derivative energy term: PySCF's `grad/mp2.py::grad_elec`
/// contracts `∂veff(hf_dm1)/∂R` with `dm1p = hf_dm1 + 2·dm1_corr` (line 184), i.e.
/// `Γ(hf_dm1, hf_dm1 + 2·dm1_corr)` — NOT `Γ(P_relax, P_relax)`. Passing
/// `d1 = hf_dm1`, `d2 = hf_dm1 + 2·dm1_corr` reproduces that term.
pub fn twoelectron_gradient_bilinear(
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    d1: &Array2<f64>,
    d2: &Array2<f64>,
) -> Result<Array2<f64>, FerricError> {
    if let Some(r) = crate::gradient::gradient_rotation(prep, op, bounds)? {
        return twoelectron_gradient_bilinear(
            &r.basis.prep,
            op,
            &r.bounds,
            &r.forward(d1),
            &r.forward(d2),
        );
    }
    let m1 = d1.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
    let m2 = d2.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
    // Screening bound: the bilinear Γ magnitude scales with max|D1|·max|D2|; use
    // the geometric-mean-free product-safe bound sqrt(m1·m2) is too loose — pass
    // the larger so screening never drops a significant quartet.
    let max_d = m1.max(m2);
    let gam = Gamma::new()
        .coulomb(0.25, d1, d2)
        .coulomb(0.25, d2, d1)
        .exchange(-0.125, d1, d2)
        .exchange(-0.125, d2, d1);
    par_twoelectron_gradient(prep, op, bounds, max_d, &gam)
}

/// Open-shell bilinear two-electron gradient: `Σ Γ(X, Y)_μνλσ · d(μν|λσ)/dR`
/// for spin-density pairs `x = (X_α, X_β)`, `y = (Y_α, Y_β)`.
///
/// `Γ(X, Y)` is the polarization of the UHF two-particle density
/// `gamma_uhf` (`Γ(D) = ½ D_T D_T − ½ Σ_σ D_σ D_σ` with the exchange
/// pairing `(μλ)(νσ)`), with `T = α + β`:
///
/// ```text
///   Γ(X, Y) = ¼ (X_T,μν Y_T,λσ + Y_T,μν X_T,λσ)
///           − ¼ Σ_σ (X_σ,μλ Y_σ,νσ + Y_σ,μλ X_σ,νσ),
/// ```
///
/// so `Γ(D, D)` is `gamma_uhf` and this reduces to
/// [`twoelectron_gradient_uhf`] when `x == y`. For a closed-shell pair
/// (`X_α = X_β = X/2`, the same for `Y`) it is
/// [`twoelectron_gradient_bilinear`] of the totals. The unrestricted MP2
/// gradient contracts `Γ(D_HF, D_HF + 2 P_corr)` per spin with it.
pub fn twoelectron_gradient_bilinear_uhf(
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    x: (&Array2<f64>, &Array2<f64>),
    y: (&Array2<f64>, &Array2<f64>),
) -> Result<Array2<f64>, FerricError> {
    if let Some(r) = crate::gradient::gradient_rotation(prep, op, bounds)? {
        return twoelectron_gradient_bilinear_uhf(
            &r.basis.prep,
            op,
            &r.bounds,
            (&r.forward(x.0), &r.forward(x.1)),
            (&r.forward(y.0), &r.forward(y.1)),
        );
    }
    let (xa, xb) = x;
    let (ya, yb) = y;
    let xt = xa + xb;
    let yt = ya + yb;
    let mx = xt.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
    let my = yt.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
    // As in `twoelectron_gradient_bilinear`: screen on the largest element of
    // any operand, totals and spin densities alike.
    let ms = [xa, xb, ya, yb]
        .iter()
        .flat_map(|m| m.iter())
        .map(|v| v.abs())
        .fold(0.0f64, f64::max);
    let max_d = mx.max(my).max(ms);
    let gam = Gamma::new()
        .coulomb(0.25, &xt, &yt)
        .coulomb(0.25, &yt, &xt)
        .exchange(-0.25, xa, ya)
        .exchange(-0.25, ya, xa)
        .exchange(-0.25, xb, yb)
        .exchange(-0.25, yb, xb);
    par_twoelectron_gradient(prep, op, bounds, max_d, &gam)
}

/// Geometry and permutational-symmetry bundle for one shell quartet.
///
/// Groups the per-quartet scalars that the 2e-gradient kernels need: the AO
/// dimensions `n` and offsets `o` of the four shells, the atom each shell sits
/// on, the derivative block size, and which index permutations are distinct.
#[derive(Clone, Copy)]
pub(crate) struct QuartetBlock {
    /// AO dimensions (n1,n2,n3,n4).
    pub(crate) n: [usize; 4],
    /// AO offsets (o1,o2,o3,o4).
    pub(crate) o: [usize; 4],
    /// Atom index for each of the four shells.
    pub(crate) atoms: [usize; 4],
    /// Number of AO quartets in one derivative block (n1*n2*n3*n4).
    pub(crate) block_sz: usize,
    /// s1 != s2 — the (1,2) pair has a distinct transpose.
    pub(crate) sym12: bool,
    /// s3 != s4 — the (3,4) pair has a distinct transpose.
    pub(crate) sym34: bool,
    /// (s1,s2) != (s3,s4) — bra and ket are distinct.
    pub(crate) sym1234: bool,
}

impl QuartetBlock {
    /// Build the bundle for shell quartet (s1,s2,s3,s4) from the prepared-basis
    /// per-shell tables.
    pub(crate) fn new(
        dims: &[usize],
        offs: &[usize],
        sh2at: &[usize],
        s1: usize,
        s2: usize,
        s3: usize,
        s4: usize,
    ) -> Self {
        let n = [dims[s1], dims[s2], dims[s3], dims[s4]];
        Self {
            n,
            o: [offs[s1], offs[s2], offs[s3], offs[s4]],
            atoms: [sh2at[s1], sh2at[s2], sh2at[s3], sh2at[s4]],
            block_sz: n[0] * n[1] * n[2] * n[3],
            sym12: s1 != s2,
            sym34: s3 != s4,
            sym1234: (s1, s2) != (s3, s4),
        }
    }
}

/// Accumulate the 2e gradient for one shell quartet, handling all permutational
/// symmetry, for an arbitrary two-particle density `gamma(μ,ν,λ,σ)`.
///
/// dq layout: 12 blocks of block_sz each. Block ordering:
///   [dx1,dy1,dz1, dx2,dy2,dz2, dx3,dy3,dz3, dx4,dy4,dz4]
/// where centers 1,2,3,4 correspond to shells s1,s2,s3,s4.
///
/// The derivative blocks always correspond to the physical shell centers s1..s4.
/// For each permutation of the integral indices, the Γ prefactor changes but the
/// derivative blocks remain the same (they are derivatives w.r.t. the shell centers).
///
/// The total Γ prefactor for each derivative block is the sum of Γ over all
/// equivalent permutations.
///
/// The former per-AO-quartet kernel (a closure per permutation), kept as the
/// test oracle of [`Gamma::perm_summed`] + [`deriv_walk::add_gradient`].
#[cfg(test)]
pub(crate) fn accum_2e_grad_gamma<G>(
    grad: &mut Array2<f64>,
    dq: &[f64],
    blk: &QuartetBlock,
    gamma: &G,
) where
    G: Fn(usize, usize, usize, usize) -> f64,
{
    let [n1, n2, n3, n4] = blk.n;
    let [o1, o2, o3, o4] = blk.o;
    let QuartetBlock {
        block_sz,
        atoms,
        sym12,
        sym34,
        sym1234,
        ..
    } = *blk;
    for a in 0..n1 {
        for b in 0..n2 {
            for c in 0..n3 {
                for dd in 0..n4 {
                    let idx = ((a * n2 + b) * n3 + c) * n4 + dd;
                    let mu = o1 + a;
                    let nu = o2 + b;
                    let la = o3 + c;
                    let sg = o4 + dd;

                    // Sum Γ over all equivalent permutations of (μ,ν,λ,σ).
                    let g = sum_equivalent_perms(gamma, mu, nu, la, sg, sym12, sym34, sym1234);

                    // Accumulate into gradient for each center
                    for center in 0..4 {
                        let atom = atoms[center];
                        for coord in 0..3 {
                            let dv = dq[(center * 3 + coord) * block_sz + idx];
                            grad[(atom, coord)] += g * dv;
                        }
                    }
                }
            }
        }
    }
}

/// `Σ Γ` over the index permutations of `(μν|λσ)` that a canonical shell
/// quartet stands for (`sym12`: s1 ≠ s2, `sym34`: s3 ≠ s4, `sym1234`:
/// (s1,s2) ≠ (s3,s4)). The addition order is fixed; the gradient and the
/// Hessian skeleton share it.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn sum_equivalent_perms<G>(
    gamma: &G,
    mu: usize,
    nu: usize,
    la: usize,
    sg: usize,
    sym12: bool,
    sym34: bool,
    sym1234: bool,
) -> f64
where
    G: Fn(usize, usize, usize, usize) -> f64,
{
    let mut g = gamma(mu, nu, la, sg);

    if sym12 {
        g += gamma(nu, mu, la, sg);
    }
    if sym34 {
        g += gamma(mu, nu, sg, la);
    }
    if sym12 && sym34 {
        g += gamma(nu, mu, sg, la);
    }
    if sym1234 {
        g += gamma(la, sg, mu, nu);
        if sym12 {
            g += gamma(la, sg, nu, mu);
        }
        if sym34 {
            g += gamma(sg, la, mu, nu);
        }
        if sym12 && sym34 {
            g += gamma(sg, la, nu, mu);
        }
    }
    g
}

/// RHF-Γ specialization of [`accum_2e_grad_gamma`], kept for the
/// component-breakdown test harness.
#[cfg(test)]
fn accum_2e_grad(grad: &mut Array2<f64>, d: &Array2<f64>, dq: &[f64], blk: &QuartetBlock) {
    accum_2e_grad_gamma(grad, dq, blk, &|mu, nu, la, sg| gamma(d, mu, nu, la, sg));
}

/// Two-particle density matrix element: Γ_μνλσ = 0.5*D_μν*D_λσ - 0.25*D_μλ*D_νσ
/// (test oracle; production code uses [`Gamma::rhf`]).
#[cfg(test)]
#[inline]
pub(crate) fn gamma(d: &Array2<f64>, mu: usize, nu: usize, la: usize, sg: usize) -> f64 {
    0.5 * d[(mu, nu)] * d[(la, sg)] - 0.25 * d[(mu, la)] * d[(nu, sg)]
}

/// UHF two-particle density: Γ_μνλσ = 0.5*D_μν D_λσ − 0.5*(D_α,μλ D_α,νσ + D_β,μλ D_β,νσ)
/// where D = D_α + D_β (test oracle; production code uses [`Gamma::uhf`]).
#[cfg(test)]
#[inline]
pub(crate) fn gamma_uhf(
    d: &Array2<f64>,
    da: &Array2<f64>,
    db: &Array2<f64>,
    mu: usize,
    nu: usize,
    la: usize,
    sg: usize,
) -> f64 {
    0.5 * d[(mu, nu)] * d[(la, sg)]
        - 0.5 * (da[(mu, la)] * da[(nu, sg)] + db[(mu, la)] * db[(nu, sg)])
}

/// Build the UHF energy-weighted density `W = W_α + W_β`, with
/// `W_σ = Σ_p f_σp ε_σp c_σp c_σpᵀ` over the SAME occupations `f_σ` that built
/// the SCF density `D_σ = Σ_p f_σp c_σp c_σpᵀ`.
///
/// For an integer occupation (`f = 1` on the first `nocc` columns) this is the
/// textbook `C_occ diag(ε_occ) C_occᵀ`, evaluated exactly as before. Under
/// `fractional_occ` the frontier group carries `f < 1`, and the Pulay term
/// needs the same `f`: with orthonormality multipliers `λ`, stationarity of
/// `E − Σ λ_pq (c_pᵀ S c_q − δ_pq)` gives `λ_qp = f_p F_qp`, which is symmetric
/// (a valid multiplier) only if `F_pq (f_p − f_q) = 0` — true for the canonical
/// orbitals of the converged F — and then `−Σ λ_pq c_pᵀ S^R c_q` is
/// `−tr(W S^R)` with `W = C f ε Cᵀ`. The occupations are fixed numbers (the
/// count over the group size), not variables, so the energy need not be
/// stationary in `f`; it only has to keep the same grouping at nearby
/// geometries. Before 2026-10-24 this used the integer `nocc` columns while
/// the gradient's densities were the fractional ones.
///
/// The occupations are recovered, not assumed: each orbital's occupation is
/// projected out of the stored density, `f_p = c_pᵀ S D S c_p`, and snapped to
/// the nearest allowed pattern within [`W_OCCUPATION_SNAP_TOL`] — the aufbau
/// integer occupation (then W is the old integer expression, bit for bit) or
/// the `fractional_occ` ensemble of `uhf::fractional_occupations`
/// (then W uses its exact fractions). Projection, not a density match, because
/// the stored D comes from the SCF's last iteration while C re-diagonalises
/// F(D): after a loose SCF the two differ by up to ~1e-3 in D, which only
/// shifts `f_p` by that much, far below the O(0.1+) gap between patterns.
///
/// A non-aufbau integer occupation is supported with `W = C diag(f ε) Cᵀ` and
/// the snapped integer `f`. It arises from a MOM excited state, and from a
/// converged open-shell KS state whose occupied set is not the lowest orbitals
/// of the re-diagonalised F(D) (measured on OH/STO-3G UKS-LDA). Before
/// 2026-10-24 both silently got the aufbau W from the wrong occupied set. An
/// occupation that snaps to no pattern is refused.
pub fn build_energy_weighted_density_uhf(
    result: &ScfResult,
    prep: &PreparedBasis,
    nocc_a: usize,
    nocc_b: usize,
) -> Result<Array2<f64>, FerricError> {
    let s = ferric_integrals::oneelectron::overlap(prep);
    let mut w = spin_energy_weighted_density(
        &result.mos_alpha,
        &result.eps_alpha,
        nocc_a,
        &result.density_alpha,
        &s,
        "alpha",
    )?;
    if let (Some(cb), Some(epsb)) = (result.mos_beta.as_ref(), result.eps_beta.as_ref()) {
        let db = result.density_beta.as_ref().ok_or_else(|| {
            FerricError::General("energy-weighted density: missing density_beta".into())
        })?;
        w = w + spin_energy_weighted_density(cb, epsb, nocc_b, db, &s, "beta")?;
    }
    Ok(w)
}

/// How far a projected occupation `f_p = c_pᵀ S D S c_p` may sit from the
/// pattern it is snapped to. Distinct patterns differ by at least 1/m on some
/// orbital for a frontier group of size m (1/3 for a p shell, 1/7 for an f
/// shell), while SCF convergence noise moves `f_p` by ≲ 1e-3.
pub const W_OCCUPATION_SNAP_TOL: f64 = 0.1;

/// One spin's `W_σ = C f ε Cᵀ`, with `f` recovered from the stored density.
fn spin_energy_weighted_density(
    c: &Array2<f64>,
    eps: &[f64],
    nocc: usize,
    d: &Array2<f64>,
    s: &Array2<f64>,
    spin: &str,
) -> Result<Array2<f64>, FerricError> {
    match recover_spin_occupations(c, eps, nocc, d, s, spin)? {
        None => {
            let c_occ = c.slice(ndarray::s![.., ..nocc]);
            let eps_occ = ndarray::ArrayView1::from(&eps[..nocc]);
            let cw = &c_occ * &eps_occ;
            Ok(c_occ.dot(&cw.t()))
        }
        Some(f) => {
            let fe = &f * &ndarray::ArrayView1::from(eps);
            Ok((c * &fe).dot(&c.t()))
        }
    }
}

/// The occupations behind one stored spin density, from the projection
/// `f_p = c_pᵀ S D S c_p` snapped to an allowed pattern: `None` for the aufbau
/// integer occupation (the first `nocc` columns), `Some(f)` for the
/// `fractional_occ` ensemble or a non-aufbau integer occupation, an error
/// otherwise (see
/// [`build_energy_weighted_density_uhf`]).
fn recover_spin_occupations(
    c: &Array2<f64>,
    eps: &[f64],
    nocc: usize,
    d: &Array2<f64>,
    s: &Array2<f64>,
    spin: &str,
) -> Result<Option<ndarray::Array1<f64>>, FerricError> {
    let n = c.ncols();
    let sc = s.dot(c);
    let projected: Vec<f64> = (0..n)
        .map(|p| sc.column(p).dot(&d.dot(&sc.column(p))))
        .collect();
    let deviation = |pattern: &dyn Fn(usize) -> f64| {
        (0..n).fold(0.0_f64, |m, p| m.max((projected[p] - pattern(p)).abs()))
    };
    let aufbau_dev = deviation(&|p| if p < nocc { 1.0 } else { 0.0 });
    let fractional = crate::uhf::fractional_occupations(eps, nocc, n);
    let fractional_dev = fractional
        .as_ref()
        .map_or(f64::INFINITY, |f| deviation(&|p| f[p]));
    if aufbau_dev <= W_OCCUPATION_SNAP_TOL && aufbau_dev <= fractional_dev {
        return Ok(None);
    }
    if let Some(f) = fractional.filter(|_| fractional_dev <= W_OCCUPATION_SNAP_TOL) {
        return Ok(Some(ndarray::Array1::from(f)));
    }
    // Any other integer occupation: a MOM excited state, or a converged
    // open-shell KS state whose occupied set is not the lowest orbitals of the
    // re-diagonalised F(D) (OH/STO-3G UKS-LDA). At an SCF fixed point D's
    // orbitals are eigenvectors of F(D), so W = C diag(f ε) Cᵀ is exact.
    let rounded: Vec<f64> = projected
        .iter()
        .map(|f| f.round().clamp(0.0, 1.0))
        .collect();
    let integer_dev = deviation(&|p| rounded[p]);
    if integer_dev <= W_OCCUPATION_SNAP_TOL && rounded.iter().sum::<f64>() == nocc as f64 {
        return Ok(Some(ndarray::Array1::from(rounded)));
    }
    Err(FerricError::General(format!(
        "UHF gradient: the {spin} density is neither an integer occupation of the stored \
         orbitals nor their fractional_occ ensemble (max |f − pattern| {aufbau_dev:.2e} \
         aufbau, {integer_dev:.2e} nearest integer, {fractional_dev:.2e} fractional, \
         tolerance {W_OCCUPATION_SNAP_TOL}), so the energy-weighted density W cannot be built \
         from the occupations the SCF used; use a finite-difference gradient"
    )))
}

/// Refuse a gradient path whose response equations assume integer
/// aufbau occupation (the COSX overlap-fit Z-vector splits occupied/virtual at
/// column `nocc`) on a fractional or non-aufbau result.
fn require_aufbau_uhf_occupation(
    result: &ScfResult,
    prep: &PreparedBasis,
    nocc_a: usize,
    nocc_b: usize,
    what: &str,
) -> Result<(), FerricError> {
    let mut spins = vec![(
        &result.mos_alpha,
        &result.eps_alpha,
        nocc_a,
        &result.density_alpha,
        "alpha",
    )];
    if let (Some(c), Some(e), Some(d)) = (
        result.mos_beta.as_ref(),
        result.eps_beta.as_ref(),
        result.density_beta.as_ref(),
    ) {
        spins.push((c, e, nocc_b, d, "beta"));
    }
    let s = ferric_integrals::oneelectron::overlap(prep);
    for (c, eps, nocc, d, spin) in spins {
        if recover_spin_occupations(c, eps, nocc, d, &s, spin)?.is_some() {
            return Err(FerricError::General(format!(
                "{what}: not implemented for a fractional or non-aufbau occupation (the \
                 {spin} density is not its first nocc orbitals; the Z-vector assumes it is)"
            )));
        }
        // A held (MOM) state builds D from its first nocc orbitals but is not
        // aufbau: some Z-vector denominators change sign.
        let (occ, vir) = eps.split_at(nocc);
        if !occ.is_empty() && !vir.is_empty() {
            crate::occupations::refuse_ungapped(occ, vir, spin, what)?;
        }
    }
    Ok(())
}

/// Compute the UHF analytical nuclear gradient.
pub fn uhf_gradient(
    mol: &Molecule,
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    result: &ScfResult,
    ext: Option<&ferric_core::external_potential::ExternalPotential>,
) -> Result<Array2<f64>, FerricError> {
    crate::x2c::refuse_relativistic(result.relativistic, "analytic nuclear gradient")?;
    let (d_total, d_beta, w) = uhf_gradient_densities(mol, prep, result)?;
    let dens = crate::df_gradient::TwoElectronDensity::Open {
        alpha: &result.density_alpha,
        beta: d_beta,
    };
    let fitted = fitted_hf_gradient(mol, prep, op, bounds, result, dens, &w, ext)?;
    let mut grad = match fitted {
        Some(g) => g,
        None => uhf_gradient_exact_2e(mol, prep, op, bounds, result, &d_total, &w, ext)?,
    };
    // ECP term Σ D_total dV_ECP/dR (zero for an all-electron basis). The SCF
    // folds V_ECP into hcore for every spin treatment (driver::prepare), so the
    // open-shell gradient needs it exactly as rhf_gradient does.
    grad += &ecp_gradient(mol, prep, &d_total)?;
    Ok(grad)
}

/// Validated inputs of [`uhf_gradient`]: `(D_α + D_β, D_β, W)`.
fn uhf_gradient_densities<'a>(
    mol: &Molecule,
    prep: &PreparedBasis,
    result: &'a ScfResult,
) -> Result<(Array2<f64>, &'a Array2<f64>, Array2<f64>), FerricError> {
    if mol.atoms.iter().any(|a| a.ghost) {
        return Err(FerricError::Libint(
            "uhf_gradient is not implemented for molecules containing ghost atoms".into(),
        ));
    }
    assert!(
        matches!(result.spin, Spin::Unrestricted),
        "uhf_gradient: ScfResult.spin must be Unrestricted"
    );
    let nelec = mol.nelec() as i64;
    let two_s = mol.multiplicity as i64 - 1;
    let nocc_a = ((nelec + two_s) / 2) as usize;
    let nocc_b = ((nelec - two_s) / 2) as usize;
    let d_beta = result
        .density_beta
        .as_ref()
        .expect("uhf_gradient: missing density_beta");
    let d_total = &result.density_alpha + d_beta;
    let w = build_energy_weighted_density_uhf(result, prep, nocc_a, nocc_b)?;
    Ok((d_total, d_beta, w))
}

/// One-electron plus exact (unfitted) two-electron UHF gradient terms.
#[allow(clippy::too_many_arguments)]
fn uhf_gradient_exact_2e(
    mol: &Molecule,
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    result: &ScfResult,
    d_total: &Array2<f64>,
    w: &Array2<f64>,
    ext: Option<&ferric_core::external_potential::ExternalPotential>,
) -> Result<Array2<f64>, FerricError> {
    let d_beta = result
        .density_beta
        .as_ref()
        .expect("uhf_gradient: missing density_beta");
    let mut g = oneelectron_gradient(mol, prep, d_total, w, ext)?;
    g += &twoelectron_gradient_uhf(prep, op, bounds, d_total, &result.density_alpha, d_beta)?;
    Ok(g)
}

/// Compute the ROHF analytical nuclear gradient.
///
/// ROHF has a single set of MOs partitioned into doubly-occupied (closed),
/// singly-α-occupied (open), and virtual blocks. The total/α/β densities are:
///   D_β = Σ_i^closed C_i C_i^T,   D_α = D_β + Σ_j^open C_j C_j^T,
///   D_total = D_α + D_β = 2 D_β + D_open.
///
/// Energy-weighted density: see `rohf_energy_weighted_density`.
///
/// The two-electron piece uses the UHF Γ form with D_α/D_β as above.
pub fn rohf_gradient(
    mol: &Molecule,
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    result: &ScfResult,
    ext: Option<&ferric_core::external_potential::ExternalPotential>,
) -> Result<Array2<f64>, FerricError> {
    crate::x2c::refuse_relativistic(result.relativistic, "analytic nuclear gradient")?;
    if mol.atoms.iter().any(|a| a.ghost) {
        return Err(FerricError::Libint(
            "rohf_gradient is not implemented for molecules containing ghost atoms".into(),
        ));
    }
    assert!(
        matches!(result.spin, Spin::RestrictedOpen),
        "rohf_gradient: ScfResult.spin must be RestrictedOpen"
    );
    let d_alpha = &result.density_alpha;
    let d_beta = result
        .density_beta
        .as_ref()
        .expect("rohf_gradient: missing density_beta");
    let d_total = d_alpha + d_beta;

    let w = rohf_energy_weighted_density(result)?;

    let dens = crate::df_gradient::TwoElectronDensity::Open {
        alpha: d_alpha,
        beta: d_beta,
    };
    let mut grad = match fitted_hf_gradient(mol, prep, op, bounds, result, dens, &w, ext)? {
        Some(g) => g,
        None => {
            let mut g = oneelectron_gradient(mol, prep, &d_total, &w, ext)?;
            g += &twoelectron_gradient_uhf(prep, op, bounds, &d_total, d_alpha, d_beta)?;
            g
        }
    };
    // ECP term, as in uhf_gradient.
    grad += &ecp_gradient(mol, prep, &d_total)?;
    Ok(grad)
}

/// ROHF/ROKS energy-weighted density `W = sym(D_α F_α D_α + D_α F_β D_β)`.
///
/// The orthonormality Lagrangian of a single ROHF orbital set is
/// `ε_ij = Σ_σ n_jσ (F_σ)_ij` over occupied `i, j`, so in the AO basis
/// `W = Σ_σ P_occ F_σ D_σ` with `P_occ = D_α` (every occupied orbital holds an
/// α electron). It is symmetric at convergence because ROHF stationarity makes
/// the closed–open block of `F_β` vanish; the symmetrization only removes
/// residual convergence noise.
///
/// This is NOT `C diag(2ε_closed, ε_open) Cᵀ` from the Roothaan effective
/// Fock: that form drops the closed–open coupling `(F_α)_co` and weights the
/// open shell by the canonicalization's average of `F_α` and `F_β`. The two
/// agree only when symmetry decouples the open shell from the closed shells
/// (e.g. the π SOMO of a linear radical such as OH), which is why an OH-only
/// test could not see the difference; HO2 misses finite differences by
/// ~1e-2 Ha/Bohr with it.
pub(crate) fn rohf_energy_weighted_density(result: &ScfResult) -> Result<Array2<f64>, FerricError> {
    let (f_a, f_b) = result.rohf_spin_focks.as_ref().ok_or_else(|| {
        FerricError::General(
            "ROHF/ROKS gradient needs the converged spin Fock matrices \
             (ScfResult::rohf_spin_focks); this result carries only the \
             effective Fock. Produce it with solve_rohf."
                .into(),
        )
    })?;
    let d_a = &result.density_alpha;
    let d_b = result
        .density_beta
        .as_ref()
        .ok_or_else(|| FerricError::General("ROHF gradient: missing density_beta".into()))?;
    let w = d_a.dot(f_a).dot(d_a) + d_a.dot(f_b).dot(d_b);
    Ok(0.5 * (&w + &w.t()))
}

/// UHF four-center two-electron gradient: Σ Γ_uhf_μνλσ d(μν|λσ)/dR.
pub fn twoelectron_gradient_uhf(
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    d_total: &Array2<f64>,
    d_alpha: &Array2<f64>,
    d_beta: &Array2<f64>,
) -> Result<Array2<f64>, FerricError> {
    if let Some(r) = crate::gradient::gradient_rotation(prep, op, bounds)? {
        return twoelectron_gradient_uhf(
            &r.basis.prep,
            op,
            &r.bounds,
            &r.forward(d_total),
            &r.forward(d_alpha),
            &r.forward(d_beta),
        );
    }
    let max_d = d_total.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
    par_twoelectron_gradient(
        prep,
        op,
        bounds,
        max_d,
        &Gamma::uhf(d_total, d_alpha, d_beta),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rhf::{solve_rhf, RhfConfig};
    use crate::screening::SchwarzBounds;
    use ferric_core::basis;
    use ferric_core::external_potential::{ExternalPotential, PointCharge};
    use ferric_core::mol::Molecule;
    use ferric_integrals::basis_bridge::PreparedBasis;

    #[test]
    fn oneelectron_gradient_none_matches_prior_behavior() {
        let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
        let bs = ferric_core::basis::bundled("sto-3g").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &prep).unwrap();
        let ctx = ferric_core::parallel::ParallelContext::default();
        let result = solve_rhf(&ctx, &mol, &prep, op, &bounds, &RhfConfig::default()).unwrap();
        let nocc = (mol.nelec() / 2) as usize;
        let d = result.density_r();
        let w = build_energy_weighted_density(&result, nocc);

        let g_orig = oneelectron_gradient(&mol, &prep, d, &w, None).unwrap();
        let ext = ExternalPotential::default();
        let g_new = oneelectron_gradient(&mol, &prep, d, &w, Some(&ext)).unwrap();
        assert_eq!(g_orig, g_new);
    }

    #[test]
    fn oneelectron_gradient_external_charge_matches_finite_difference() {
        let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
        let bs = ferric_core::basis::bundled("sto-3g").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &prep).unwrap();
        let ctx = ferric_core::parallel::ParallelContext::default();
        let ext = ExternalPotential {
            point_charges: vec![PointCharge {
                q: 1.0,
                x: 0.0,
                y: 0.0,
                z: 15.0,
            }],
            smeared_charges: Vec::new(),
            field: None,
        };
        let config = RhfConfig {
            external_potential: Some(ext.clone()),
            ..Default::default()
        };

        // Analytic gradient at the equilibrium geometry (converged SCF density/W).
        // NOTE: the finite difference below differentiates the *total* SCF
        // energy (1e + 2e + nuclear/classical-external repulsion), so the
        // comparable analytic quantity is the full `hf_gradient_with_density`
        // (1e + 2e), not the bare `oneelectron_gradient` (1e only) — comparing
        // the 1e-only piece against a total-energy FD is an apples-to-oranges
        // mismatch (verified: the 1e-only gradient is off from the FD by
        // ~2.94 Hartree/Bohr here, exactly accounted for by the missing 2e
        // contribution; the 1e-only nuclear+extra-charge term itself was
        // independently verified exact against a fixed-density FD probe).
        let result = solve_rhf(&ctx, &mol, &prep, op, &bounds, &config).unwrap();
        let nocc = (mol.nelec() / 2) as usize;
        let w = build_energy_weighted_density(&result, nocc);
        let analytic =
            hf_gradient_with_density(&mol, &prep, op, &bounds, result.density_r(), &w, Some(&ext))
                .unwrap();

        // Finite-difference check on atom 0 (O), z-component: perturb the
        // molecule's geometry by +/- h and re-run solve_rhf + hcore/vnn.
        let h = 1e-4;
        let mut mol_plus = mol.clone();
        mol_plus.atoms[0].zpos += h;
        let prep_plus = PreparedBasis::new(&mol_plus, &bs).unwrap();
        let bounds_plus = SchwarzBounds::compute(op, &prep_plus).unwrap();
        let e_plus = solve_rhf(&ctx, &mol_plus, &prep_plus, op, &bounds_plus, &config)
            .unwrap()
            .energy;

        let mut mol_minus = mol.clone();
        mol_minus.atoms[0].zpos -= h;
        let prep_minus = PreparedBasis::new(&mol_minus, &bs).unwrap();
        let bounds_minus = SchwarzBounds::compute(op, &prep_minus).unwrap();
        let e_minus = solve_rhf(&ctx, &mol_minus, &prep_minus, op, &bounds_minus, &config)
            .unwrap()
            .energy;

        let fd = (e_plus - e_minus) / (2.0 * h);
        assert!(
            (analytic[(0, 2)] - fd).abs() < 1e-5,
            "analytic={}, fd={}",
            analytic[(0, 2)],
            fd
        );
    }

    #[test]
    fn field_density_gradient_fd_propagates_basis_errors() {
        // A basis that does not cover every element makes PreparedBasis::new
        // fail on the displaced geometries; that must surface as an error, not
        // as a silently zero gradient row.
        let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
        let full = ferric_core::basis::bundled("sto-3g").unwrap();
        let h_only = ferric_core::basis::BasisSet {
            name: "h-only".to_string(),
            shells: full
                .shells
                .iter()
                .filter(|(z, _)| **z == 1)
                .map(|(z, v)| (*z, v.clone()))
                .collect(),
            ..full.clone()
        };
        let nbf = PreparedBasis::new(&mol, &full).unwrap().nbasis();
        let d = Array2::<f64>::eye(nbf);
        let r = field_density_gradient_fd(&mol, &h_only, &d, [0.0, 0.0, 0.01]);
        assert!(r.is_err(), "uncovered element must be an error");
    }

    #[test]
    fn oneelectron_gradient_uniform_field_matches_finite_difference() {
        // Covers the field-density Hellmann-Feynman term (finite-difference
        // fallback in `field_density_gradient_fd`), which the point-charge
        // test above does not exercise at all (its `ext.field` is `None`).
        let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
        let bs = ferric_core::basis::bundled("sto-3g").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &prep).unwrap();
        let ctx = ferric_core::parallel::ParallelContext::default();
        let ext = ExternalPotential {
            point_charges: vec![],
            smeared_charges: Vec::new(),
            field: Some([0.0, 0.0, 0.01]),
        };
        let config = RhfConfig {
            external_potential: Some(ext.clone()),
            ..Default::default()
        };

        let result = solve_rhf(&ctx, &mol, &prep, op, &bounds, &config).unwrap();
        let nocc = (mol.nelec() / 2) as usize;
        let w = build_energy_weighted_density(&result, nocc);
        let analytic =
            hf_gradient_with_density(&mol, &prep, op, &bounds, result.density_r(), &w, Some(&ext))
                .unwrap();

        let h = 1e-4;
        let mut mol_plus = mol.clone();
        mol_plus.atoms[0].zpos += h;
        let prep_plus = PreparedBasis::new(&mol_plus, &bs).unwrap();
        let bounds_plus = SchwarzBounds::compute(op, &prep_plus).unwrap();
        let e_plus = solve_rhf(&ctx, &mol_plus, &prep_plus, op, &bounds_plus, &config)
            .unwrap()
            .energy;

        let mut mol_minus = mol.clone();
        mol_minus.atoms[0].zpos -= h;
        let prep_minus = PreparedBasis::new(&mol_minus, &bs).unwrap();
        let bounds_minus = SchwarzBounds::compute(op, &prep_minus).unwrap();
        let e_minus = solve_rhf(&ctx, &mol_minus, &prep_minus, op, &bounds_minus, &config)
            .unwrap()
            .energy;

        let fd = (e_plus - e_minus) / (2.0 * h);
        assert!(
            (analytic[(0, 2)] - fd).abs() < 1e-5,
            "analytic={}, fd={}",
            analytic[(0, 2)],
            fd
        );
    }

    /// Compute individual gradient components for debugging.
    /// Returns (vnn_grad, overlap_grad, kinetic_grad, nuclear_grad, twoelec_grad, total_grad)
    #[allow(clippy::type_complexity)] // 6 named gradient-component arrays for FD validation
    fn gradient_components(
        mol: &Molecule,
        prep: &PreparedBasis,
        op: Operator,
        bounds: &SchwarzBounds,
        result: &ScfResult,
    ) -> (
        Array2<f64>,
        Array2<f64>,
        Array2<f64>,
        Array2<f64>,
        Array2<f64>,
        Array2<f64>,
    ) {
        let natoms = mol.atoms.len();
        let n = prep.nbasis();
        let nsh = prep.nshells();
        let dims = prep.shell_dims();
        let offs = prep.shell_offsets();
        let sh2at = prep.shell_to_atom();
        let d = result.density_r();
        let nocc = (mol.nelec() / 2) as usize;
        let c = result.mos_r();
        let eps = result.eps_r();
        let mut w = Array2::zeros((n, n));
        for mu in 0..n {
            for nu in 0..n {
                let mut sum = 0.0;
                for i in 0..nocc {
                    sum += eps[i] * c[(mu, i)] * c[(nu, i)];
                }
                w[(mu, nu)] = 2.0 * sum;
            }
        }

        let mut vnn_grad = Array2::zeros((natoms, 3));
        let mut overlap_grad = Array2::zeros((natoms, 3));
        let mut kinetic_grad = Array2::zeros((natoms, 3));
        let mut nuclear_grad = Array2::zeros((natoms, 3));
        let mut twoelec_grad = Array2::zeros((natoms, 3));

        // Vnn gradient (ghost atoms: zero charge, skip)
        for i in 0..natoms {
            if mol.atoms[i].ghost {
                continue;
            }
            for j in (i + 1)..natoms {
                if mol.atoms[j].ghost {
                    continue;
                }
                let a = &mol.atoms[i];
                let b = &mol.atoms[j];
                let dx = a.x - b.x;
                let dy = a.y - b.y;
                let dz = a.zpos - b.zpos;
                let r2 = dx * dx + dy * dy + dz * dz;
                let r = r2.sqrt();
                let za = a.z as f64;
                let zb = b.z as f64;
                let f_over_r3 = za * zb / (r * r2);
                vnn_grad[(i, 0)] -= f_over_r3 * dx;
                vnn_grad[(i, 1)] -= f_over_r3 * dy;
                vnn_grad[(i, 2)] -= f_over_r3 * dz;
                vnn_grad[(j, 0)] += f_over_r3 * dx;
                vnn_grad[(j, 1)] += f_over_r3 * dy;
                vnn_grad[(j, 2)] += f_over_r3 * dz;
            }
        }

        // Overlap (Pulay) gradient
        {
            let mut eng = Engine::new_1e_deriv(ffi::OP_OVERLAP, prep, 1e-14).unwrap();
            for s1 in 0..nsh {
                for s2 in 0..=s1 {
                    if let Some(deriv) = eng.compute_1e_deriv_block(prep, s1, s2) {
                        let n1 = dims[s1];
                        let n2 = dims[s2];
                        let block_sz = n1 * n2;
                        let a1 = sh2at[s1];
                        let a2 = sh2at[s2];
                        for i in 0..n1 {
                            for j in 0..n2 {
                                let mu = offs[s1] + i;
                                let nu = offs[s2] + j;
                                let idx = i * n2 + j;
                                let wval = if s1 == s2 {
                                    w[(mu, nu)]
                                } else {
                                    2.0 * w[(mu, nu)]
                                };
                                for cc in 0..3 {
                                    let d1 = deriv[cc * block_sz + idx];
                                    let d2 = deriv[(3 + cc) * block_sz + idx];
                                    overlap_grad[(a1, cc)] -= wval * d1;
                                    overlap_grad[(a2, cc)] -= wval * d2;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Kinetic gradient
        {
            let mut eng = Engine::new_1e_deriv(ffi::OP_KINETIC, prep, 1e-14).unwrap();
            for s1 in 0..nsh {
                for s2 in 0..=s1 {
                    if let Some(deriv) = eng.compute_1e_deriv_block(prep, s1, s2) {
                        let n1 = dims[s1];
                        let n2 = dims[s2];
                        let block_sz = n1 * n2;
                        let a1 = sh2at[s1];
                        let a2 = sh2at[s2];
                        for i in 0..n1 {
                            for j in 0..n2 {
                                let mu = offs[s1] + i;
                                let nu = offs[s2] + j;
                                let idx = i * n2 + j;
                                let dval = if s1 == s2 {
                                    d[(mu, nu)]
                                } else {
                                    2.0 * d[(mu, nu)]
                                };
                                for cc in 0..3 {
                                    let d1 = deriv[cc * block_sz + idx];
                                    let d2 = deriv[(3 + cc) * block_sz + idx];
                                    kinetic_grad[(a1, cc)] += dval * d1;
                                    kinetic_grad[(a2, cc)] += dval * d2;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Nuclear attraction gradient
        {
            let mut eng = Engine::new_1e_deriv(ffi::OP_NUCLEAR, prep, 1e-14).unwrap();
            eng.set_point_charges(prep).unwrap();
            let max_fn = prep.shell_dims().iter().copied().max().unwrap_or(1);
            let nderiv_nuclear = 6 + 3 * natoms;
            let max_block = max_fn * max_fn;
            let mut nbuf = vec![0.0f64; nderiv_nuclear * max_block];
            for s1 in 0..nsh {
                for s2 in 0..=s1 {
                    let n1 = dims[s1];
                    let n2 = dims[s2];
                    let block_sz = n1 * n2;
                    let total = nderiv_nuclear * block_sz;
                    if nbuf.len() < total {
                        nbuf.resize(total, 0.0);
                    }
                    // SAFETY: nbuf is pre-sized to nderiv_nuclear * block_sz; handle_mut()/handle()
                    // are live pointers; shell indices are in range. Shim returns written >= 0.
                    let written = unsafe {
                        ffi::scf_compute_1e_deriv_block(
                            eng.handle_mut(),
                            prep.handle(),
                            s1 as std::os::raw::c_int,
                            s2 as std::os::raw::c_int,
                            nbuf.as_mut_ptr(),
                        )
                    };
                    assert!(written >= 0, "libint2 internal error in nuclear deriv block ({s1},{s2}): status {written}");
                    if written == 0 {
                        continue;
                    }
                    let a1 = sh2at[s1];
                    let a2 = sh2at[s2];
                    for i in 0..n1 {
                        for j in 0..n2 {
                            let mu = offs[s1] + i;
                            let nu = offs[s2] + j;
                            let idx = i * n2 + j;
                            let dval = if s1 == s2 {
                                d[(mu, nu)]
                            } else {
                                2.0 * d[(mu, nu)]
                            };
                            for cc in 0..3 {
                                nuclear_grad[(a1, cc)] += dval * nbuf[cc * block_sz + idx];
                                nuclear_grad[(a2, cc)] += dval * nbuf[(3 + cc) * block_sz + idx];
                            }
                            for atom_c in 0..natoms {
                                for cc in 0..3 {
                                    let blk = 6 + atom_c * 3 + cc;
                                    nuclear_grad[(atom_c, cc)] += dval * nbuf[blk * block_sz + idx];
                                }
                            }
                        }
                    }
                }
            }
        }

        // 2e gradient
        {
            let mut eng = Engine::new_2e_deriv(op, prep, eri_precision()).unwrap();
            let max_d = d.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
            for s1 in 0..nsh {
                for s2 in 0..=s1 {
                    let b12 = bounds.q[(s1, s2)];
                    for s3 in 0..=s1 {
                        let s4max = if s3 == s1 { s2 } else { s3 };
                        for s4 in 0..=s4max {
                            let b34 = bounds.q[(s3, s4)];
                            if b12 * b34 * max_d < 1e-12 {
                                continue;
                            }
                            let deriv = eng.compute_eri_deriv_quartet(prep, s1, s2, s3, s4);
                            if let Some(dq) = deriv {
                                let blk = QuartetBlock::new(dims, offs, sh2at, s1, s2, s3, s4);
                                accum_2e_grad(&mut twoelec_grad, d, dq, &blk);
                            }
                        }
                    }
                }
            }
        }

        let mut total = Array2::zeros((natoms, 3));
        for i in 0..natoms {
            for c in 0..3 {
                total[(i, c)] = vnn_grad[(i, c)]
                    + overlap_grad[(i, c)]
                    + kinetic_grad[(i, c)]
                    + nuclear_grad[(i, c)]
                    + twoelec_grad[(i, c)];
            }
        }

        (
            vnn_grad,
            overlap_grad,
            kinetic_grad,
            nuclear_grad,
            twoelec_grad,
            total,
        )
    }

    #[test]
    fn test_gradient_components_h2() {
        let xyz = "2\nH2\nH 0 0 0\nH 0 0 0.74\n";
        let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
        let bs = basis::bundled("sto-3g").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &prep).unwrap();
        let config = RhfConfig {
            energy_conv: 1e-10,
            ..Default::default()
        };
        let result = solve_rhf(
            &ferric_core::parallel::ParallelContext::default(),
            &mol,
            &prep,
            op,
            &bounds,
            &config,
        )
        .unwrap();

        let (vnn, overlap, kinetic, nuclear, twoelec, total) =
            gradient_components(&mol, &prep, op, &bounds, &result);

        // Also compute FD of individual energy components
        let delta = 1e-5;
        let natoms = mol.atoms.len();
        let mut fd_vnn = Array2::<f64>::zeros((natoms, 3));
        let mut fd_total = Array2::<f64>::zeros((natoms, 3));
        let config2 = RhfConfig {
            energy_conv: 1e-10,
            ..Default::default()
        };
        for atom in 0..natoms {
            for coord in 0..3 {
                let mut mol_p = mol.clone();
                let mut mol_m = mol.clone();
                match coord {
                    0 => {
                        mol_p.atoms[atom].x += delta;
                        mol_m.atoms[atom].x -= delta;
                    }
                    1 => {
                        mol_p.atoms[atom].y += delta;
                        mol_m.atoms[atom].y -= delta;
                    }
                    _ => {
                        mol_p.atoms[atom].zpos += delta;
                        mol_m.atoms[atom].zpos -= delta;
                    }
                }
                fd_vnn[(atom, coord)] =
                    (mol_p.nuclear_repulsion() - mol_m.nuclear_repulsion()) / (2.0 * delta);

                let bs2 = basis::bundled("sto-3g").unwrap();
                let prep_p = PreparedBasis::new(&mol_p, &bs2).unwrap();
                let bounds_p = SchwarzBounds::compute(Operator::coulomb(), &prep_p).unwrap();
                let res_p = solve_rhf(
                    &ferric_core::parallel::ParallelContext::default(),
                    &mol_p,
                    &prep_p,
                    Operator::coulomb(),
                    &bounds_p,
                    &config2,
                )
                .unwrap();

                let prep_m = PreparedBasis::new(&mol_m, &bs2).unwrap();
                let bounds_m = SchwarzBounds::compute(Operator::coulomb(), &prep_m).unwrap();
                let res_m = solve_rhf(
                    &ferric_core::parallel::ParallelContext::default(),
                    &mol_m,
                    &prep_m,
                    Operator::coulomb(),
                    &bounds_m,
                    &config2,
                )
                .unwrap();

                fd_total[(atom, coord)] = (res_p.energy - res_m.energy) / (2.0 * delta);
            }
        }

        eprintln!("=== H2 Gradient Component Breakdown ===");
        for atom in 0..natoms {
            for c in 0..3 {
                eprintln!(
                    "atom={} coord={}: vnn={:12.8} overlap={:12.8} kinetic={:12.8} nuclear={:12.8} 2e={:12.8} total={:12.8} fd_vnn={:12.8} fd_total={:12.8}",
                    atom, c, vnn[(atom, c)], overlap[(atom, c)], kinetic[(atom, c)],
                    nuclear[(atom, c)], twoelec[(atom, c)], total[(atom, c)],
                    fd_vnn[(atom, c)], fd_total[(atom, c)]
                );
            }
        }
        // Verify total matches fd_total
        for atom in 0..natoms {
            for c in 0..3 {
                let diff = (total[(atom, c)] - fd_total[(atom, c)]).abs();
                assert!(
                    diff < 1e-5,
                    "atom={atom} coord={c}: total={:.8} fd={:.8} diff={:.2e}",
                    total[(atom, c)],
                    fd_total[(atom, c)],
                    diff
                );
            }
        }
    }

    fn finite_difference_gradient(xyz: &str, basis_name: &str, delta: f64) -> Array2<f64> {
        let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
        let natoms = mol.atoms.len();
        let mut grad = Array2::zeros((natoms, 3));
        let config = RhfConfig {
            energy_conv: 1e-10,
            ..Default::default()
        };

        for atom in 0..natoms {
            for coord in 0..3 {
                let mut mol_plus = mol.clone();
                let mut mol_minus = mol.clone();
                match coord {
                    0 => {
                        mol_plus.atoms[atom].x += delta;
                        mol_minus.atoms[atom].x -= delta;
                    }
                    1 => {
                        mol_plus.atoms[atom].y += delta;
                        mol_minus.atoms[atom].y -= delta;
                    }
                    _ => {
                        mol_plus.atoms[atom].zpos += delta;
                        mol_minus.atoms[atom].zpos -= delta;
                    }
                }
                let bs = basis::bundled(basis_name).unwrap();
                let prep_p = PreparedBasis::new(&mol_plus, &bs).unwrap();
                let bounds_p = SchwarzBounds::compute(Operator::coulomb(), &prep_p).unwrap();
                let res_p = solve_rhf(
                    &ferric_core::parallel::ParallelContext::default(),
                    &mol_plus,
                    &prep_p,
                    Operator::coulomb(),
                    &bounds_p,
                    &config,
                )
                .unwrap();

                let prep_m = PreparedBasis::new(&mol_minus, &bs).unwrap();
                let bounds_m = SchwarzBounds::compute(Operator::coulomb(), &prep_m).unwrap();
                let res_m = solve_rhf(
                    &ferric_core::parallel::ParallelContext::default(),
                    &mol_minus,
                    &prep_m,
                    Operator::coulomb(),
                    &bounds_m,
                    &config,
                )
                .unwrap();

                grad[(atom, coord)] = (res_p.energy - res_m.energy) / (2.0 * delta);
            }
        }
        grad
    }

    #[test]
    fn test_gradient_h2_sto3g_vs_finite_diff() {
        let xyz = "2\nH2\nH 0 0 0\nH 0 0 0.74\n";
        let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
        let bs = basis::bundled("sto-3g").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &prep).unwrap();
        let config = RhfConfig {
            energy_conv: 1e-10,
            ..Default::default()
        };
        let result = solve_rhf(
            &ferric_core::parallel::ParallelContext::default(),
            &mol,
            &prep,
            op,
            &bounds,
            &config,
        )
        .unwrap();

        let analytic = match rhf_gradient(&mol, &prep, op, &bounds, &result, None) {
            Ok(g) => g,
            Err(FerricError::Libint(msg)) if msg.contains("derivative engine not available") => {
                eprintln!("SKIPPED: {msg}");
                return;
            }
            Err(e) => panic!("unexpected error: {e}"),
        };
        let fd = finite_difference_gradient(xyz, "sto-3g", 1e-5);

        eprintln!("=== H2/STO-3G Gradient ===");
        for atom in 0..2 {
            for c in 0..3 {
                let diff = (analytic[(atom, c)] - fd[(atom, c)]).abs();
                eprintln!(
                    "atom={atom} coord={c}: analytic={:.8} fd={:.8} diff={:.2e}",
                    analytic[(atom, c)],
                    fd[(atom, c)],
                    diff
                );
                assert!(
                    diff < 1e-5,
                    "atom={atom} coord={c}: analytic={:.8} fd={:.8} diff={:.2e}",
                    analytic[(atom, c)],
                    fd[(atom, c)],
                    diff
                );
            }
        }
    }

    /// P1 regression guard: the full RHF gradient (1e pair loops + 2e quartet
    /// loop, both parallelized) must be bit-identical across rayon thread
    /// counts. Water/cc-pVDZ has 78 shell pairs and ~3k screened quartets —
    /// above both serial-fallback thresholds, so the parallel grouped-reduction
    /// path is exercised in both pools.
    #[test]
    fn rhf_gradient_bit_identical_across_thread_counts() {
        let xyz = "3\nwater\nO 0.000000 0.000000 0.117790\nH 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161\n";
        let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
        let bs = basis::bundled("cc-pvdz").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &prep).unwrap();
        let config = RhfConfig {
            energy_conv: 1e-10,
            ..Default::default()
        };
        // One SCF solve outside the pools: the same ScfResult feeds both
        // gradient evaluations, so any difference is the gradient's own.
        let result = solve_rhf(
            &ferric_core::parallel::ParallelContext::default(),
            &mol,
            &prep,
            op,
            &bounds,
            &config,
        )
        .unwrap();

        let run = |threads: usize| -> Array2<f64> {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| rhf_gradient(&mol, &prep, op, &bounds, &result, None).unwrap())
        };
        let g1 = run(1);
        let g4 = run(4);
        for (a, (v1, v4)) in g1.iter().zip(g4.iter()).enumerate() {
            assert_eq!(
                v1.to_bits(),
                v4.to_bits(),
                "gradient element {a} differs across thread counts: {v1:e} vs {v4:e}"
            );
        }
    }

    #[test]
    fn test_gradient_h2o_sto3g_vs_finite_diff() {
        let xyz = "3\nwater\nO 0.000000 0.000000 0.117790\nH 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161\n";
        let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
        let bs = basis::bundled("sto-3g").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &prep).unwrap();
        let config = RhfConfig {
            energy_conv: 1e-10,
            ..Default::default()
        };
        let result = solve_rhf(
            &ferric_core::parallel::ParallelContext::default(),
            &mol,
            &prep,
            op,
            &bounds,
            &config,
        )
        .unwrap();

        let analytic = match rhf_gradient(&mol, &prep, op, &bounds, &result, None) {
            Ok(g) => g,
            Err(FerricError::Libint(msg)) if msg.contains("derivative engine not available") => {
                eprintln!("SKIPPED: {msg}");
                return;
            }
            Err(e) => panic!("unexpected error: {e}"),
        };
        let fd = finite_difference_gradient(xyz, "sto-3g", 1e-5);

        eprintln!("=== H2O/STO-3G Gradient ===");
        for atom in 0..3 {
            for c in 0..3 {
                let diff = (analytic[(atom, c)] - fd[(atom, c)]).abs();
                eprintln!(
                    "atom={atom} coord={c}: analytic={:.8} fd={:.8} diff={:.2e}",
                    analytic[(atom, c)],
                    fd[(atom, c)],
                    diff
                );
                assert!(
                    diff < 1e-5,
                    "atom={atom} coord={c}: analytic={:.8} fd={:.8} diff={:.2e}",
                    analytic[(atom, c)],
                    fd[(atom, c)],
                    diff
                );
            }
        }
    }

    // -----------------------------------------------------------------------
    // Anchors of the bra-pair walk + tiled Γ contraction against the former
    // flat quartet list + per-AO-quartet closure kernel.
    // -----------------------------------------------------------------------

    /// The former 2e gradient: every quartet of the flat list
    /// (`Q12·Q34·max_d < 1e-12` skipped) through [`accum_2e_grad_gamma`].
    fn flat_closure_gradient<G>(
        prep: &PreparedBasis,
        bounds: &SchwarzBounds,
        max_d: f64,
        gamma: &G,
    ) -> Array2<f64>
    where
        G: Fn(usize, usize, usize, usize) -> f64 + Sync,
    {
        use rayon::prelude::*;
        let natoms = prep.shell_to_atom().iter().copied().max().unwrap() + 1;
        let quads = screened_quartets_with(prep.nshells(), bounds, max_d, 1e-12);
        let (dims, offs, sh2at) = (
            prep.shell_dims(),
            prep.shell_offsets(),
            prep.shell_to_atom(),
        );
        quads
            .par_chunks(4096)
            .map(|chunk| {
                let mut eng =
                    Engine::new_2e_deriv(Operator::coulomb(), prep, eri_precision()).unwrap();
                let mut local = Array2::<f64>::zeros((natoms, 3));
                for &(s1, s2, s3, s4) in chunk {
                    if let Some(dq) = eng.compute_eri_deriv_quartet(prep, s1, s2, s3, s4) {
                        let blk = QuartetBlock::new(dims, offs, sh2at, s1, s2, s3, s4);
                        accum_2e_grad_gamma(&mut local, dq, &blk, gamma);
                    }
                }
                local
            })
            .reduce(|| Array2::zeros((natoms, 3)), |a, b| a + b)
    }

    fn max_abs_diff(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f64::max)
    }

    fn mabs(m: &Array2<f64>) -> f64 {
        m.iter().map(|v| v.abs()).fold(0.0, f64::max)
    }

    /// A converged-enough closed-shell density of `xyz` in `basis` (RI-JK SCF,
    /// for speed: the anchors compare two contractions at one fixed density),
    /// plus fresh four-centre bounds (no rotation recorded: the unrotated walk).
    fn fixture(xyz: &str, basis: &str) -> (PreparedBasis, SchwarzBounds, Array2<f64>) {
        let mol = Molecule::load_xyz(xyz).unwrap();
        let bs = ferric_core::basis::bundled(basis).unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &prep).unwrap();
        let cfg = RhfConfig::default()
            .with_df_j_aux(crate::options::AuxBasis::parse("def2-universal-jkfit").unwrap())
            .with_df_k_aux(crate::options::AuxBasis::parse("def2-universal-jkfit").unwrap())
            .with_energy_conv(1e-8)
            .with_density_conv(1e-6);
        let res = solve_rhf(
            &ferric_core::parallel::ParallelContext::default(),
            &mol,
            &prep,
            op,
            &bounds,
            &cfg,
        )
        .unwrap();
        let d = res.density_r().clone();
        let fresh = SchwarzBounds::compute(op, &prep).unwrap();
        (prep, fresh, d)
    }

    /// Every Γ form the SCF gradients contract, through the walk, against the
    /// flat closure oracle at one density: RHF, UHF (spin densities split
    /// unevenly), J only, J with a response density, the closed- and
    /// open-shell bilinear forms with a NON-symmetric operand (symmetric
    /// densities would hide a transposed tile), and the KS scaled / K-only
    /// forms. Returns the largest difference over all forms.
    fn gradient_forms_against_oracle(xyz: &str, basis: &str) -> f64 {
        let (prep, bounds, d) = fixture(xyz, basis);
        let op = Operator::coulomb();
        let n = d.nrows();
        // A symmetric spin split and a non-symmetric perturbation, both O(0.1·|D|).
        let ds = d.dot(&d) * (0.05 / mabs(&d.dot(&d)));
        let da = &d * 0.5 + &ds;
        let db = &d * 0.5 - &ds;
        let ns = Array2::from_shape_fn((n, n), |(i, j)| {
            0.03 * d[(i, j)] * (1.0 + 0.5 * ((i as f64) - 0.7 * (j as f64)).sin())
        });
        let d2 = &d + &ns;
        let m = mabs(&d);
        let mut worst = 0.0f64;
        let mut check = |name: &str, new: Array2<f64>, old: Array2<f64>| {
            let diff = max_abs_diff(&new, &old);
            eprintln!(
                "{xyz} {basis} {name}: max |walk − flat| = {diff:.3e} (|g| {:.3e})",
                mabs(&old)
            );
            worst = worst.max(diff);
        };
        check(
            "rhf",
            twoelectron_gradient(&prep, op, &bounds, &d).unwrap(),
            flat_closure_gradient(&prep, &bounds, m, &|a, b, c, e| gamma(&d, a, b, c, e)),
        );
        check(
            "uhf",
            twoelectron_gradient_uhf(&prep, op, &bounds, &d, &da, &db).unwrap(),
            flat_closure_gradient(&prep, &bounds, m, &|a, b, c, e| {
                gamma_uhf(&d, &da, &db, a, b, c, e)
            }),
        );
        check(
            "j-only",
            twoelectron_j_gradient(&prep, op, &bounds, &d).unwrap(),
            flat_closure_gradient(&prep, &bounds, m, &|a, b, c, e| 0.5 * d[(a, b)] * d[(c, e)]),
        );
        let z = &ns * 3.0;
        let mz = mabs(&z);
        check(
            "j-response",
            twoelectron_j_gradient_with_response(&prep, op, &bounds, &d, &z).unwrap(),
            flat_closure_gradient(&prep, &bounds, m + mz, &|a, b, c, e| {
                0.5 * d[(a, b)] * d[(c, e)] + 0.5 * (z[(a, b)] * d[(c, e)] + d[(a, b)] * z[(c, e)])
            }),
        );
        let m2 = m.max(mabs(&d2));
        check(
            "bilinear",
            twoelectron_gradient_bilinear(&prep, op, &bounds, &d, &d2).unwrap(),
            flat_closure_gradient(&prep, &bounds, m2, &|a, b, c, e| {
                0.25 * (d[(a, b)] * d2[(c, e)] + d2[(a, b)] * d[(c, e)])
                    - 0.125 * (d[(a, c)] * d2[(b, e)] + d2[(a, c)] * d[(b, e)])
            }),
        );
        let (ya, yb) = (&da + &ns, &db - &ns * 0.5);
        let (xt, yt) = (&da + &db, &ya + &yb);
        let mb = [&xt, &yt, &da, &db, &ya, &yb]
            .iter()
            .map(|x| mabs(x))
            .fold(0.0, f64::max);
        check(
            "bilinear-uhf",
            twoelectron_gradient_bilinear_uhf(&prep, op, &bounds, (&da, &db), (&ya, &yb)).unwrap(),
            flat_closure_gradient(&prep, &bounds, mb, &|a, b, c, e| {
                0.25 * (xt[(a, b)] * yt[(c, e)] + yt[(a, b)] * xt[(c, e)])
                    - 0.25
                        * (da[(a, c)] * ya[(b, e)]
                            + ya[(a, c)] * da[(b, e)]
                            + db[(a, c)] * yb[(b, e)]
                            + yb[(a, c)] * db[(b, e)])
            }),
        );
        check(
            "ks-scaled-k",
            crate::ks_gradient::twoelectron_gradient_scaled_k(&prep, op, &bounds, &d, 0.25)
                .unwrap(),
            flat_closure_gradient(&prep, &bounds, m, &|a, b, c, e| {
                0.5 * d[(a, b)] * d[(c, e)] - 0.0625 * d[(a, c)] * d[(b, e)]
            }),
        );
        check(
            "ks-k-only-uhf",
            crate::ks_gradient::twoelectron_k_gradient_uhf(&prep, op, &bounds, &da, &db, 0.4)
                .unwrap(),
            flat_closure_gradient(&prep, &bounds, m, &|a, b, c, e| {
                -0.2 * (da[(a, c)] * da[(b, e)] + db[(a, c)] * db[(b, e)])
            }),
        );
        worst
    }

    /// Bar of the walk-vs-flat gradient anchors (Ha/Bohr).
    const WALK_GRADIENT_BAR: f64 = 1e-11;

    #[test]
    fn walk_gradient_matches_flat_closure_gradient_water() {
        for basis in ["cc-pvdz", "def2-svp"] {
            let worst = gradient_forms_against_oracle("../../testdata/molecules/water.xyz", basis);
            assert!(worst <= WALK_GRADIENT_BAR, "water/{basis}: {worst:.3e}");
        }
    }

    /// Benzene and octane, cc-pVDZ and def2-SVP (slow: about a minute).
    #[test]
    #[ignore]
    fn walk_gradient_matches_flat_closure_gradient_benzene_octane() {
        for xyz in ["benzene.xyz", "alkane_8.xyz"] {
            for basis in ["cc-pvdz", "def2-svp"] {
                let path = format!("../../testdata/molecules/{xyz}");
                let worst = gradient_forms_against_oracle(&path, basis);
                assert!(worst <= WALK_GRADIENT_BAR, "{xyz}/{basis}: {worst:.3e}");
            }
        }
    }

    /// `Gamma::perm_summed` equals the closure sum over `sum_equivalent_perms`
    /// on every canonical quartet of water/cc-pVDZ (all four symmetry cases),
    /// for Coulomb and exchange terms of NON-symmetric operands.
    #[test]
    fn perm_summed_matches_the_closure_sum_on_every_quartet() {
        let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
        let bs = ferric_core::basis::bundled("cc-pvdz").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let n = prep.nbasis();
        let a = Array2::from_shape_fn((n, n), |(i, j)| ((3 * i + 7 * j) as f64 * 0.37).sin());
        let b = Array2::from_shape_fn((n, n), |(i, j)| ((5 * i + 2 * j) as f64 * 0.21).cos());
        let gam = Gamma::new()
            .coulomb(0.7, &a, &b)
            .exchange(-0.3, &b, &a)
            .exchange(0.2, &a, &a);
        let closure = |m: usize, nu: usize, la: usize, sg: usize| gam.eval(m, nu, la, sg);
        let (dims, offs, sh2at) = (
            prep.shell_dims(),
            prep.shell_offsets(),
            prep.shell_to_atom(),
        );
        let nsh = prep.nshells();
        let (mut got, mut scratch) = (Vec::new(), GammaScratch::default());
        let mut worst = 0.0f64;
        let mut cases = [0usize; 8];
        for s1 in 0..nsh {
            for s2 in 0..=s1 {
                for s3 in 0..=s1 {
                    let s4max = if s3 == s1 { s2 } else { s3 };
                    for s4 in 0..=s4max {
                        let blk = QuartetBlock::new(dims, offs, sh2at, s1, s2, s3, s4);
                        cases[blk.sym12 as usize
                            + 2 * blk.sym34 as usize
                            + 4 * blk.sym1234 as usize] += 1;
                        gam.perm_summed(&blk, &mut got, &mut scratch);
                        let [n1, n2, n3, n4] = blk.n;
                        let [o1, o2, o3, o4] = blk.o;
                        let mut idx = 0;
                        for p in 0..n1 {
                            for q in 0..n2 {
                                for r in 0..n3 {
                                    for t in 0..n4 {
                                        let want = sum_equivalent_perms(
                                            &closure,
                                            o1 + p,
                                            o2 + q,
                                            o3 + r,
                                            o4 + t,
                                            blk.sym12,
                                            blk.sym34,
                                            blk.sym1234,
                                        );
                                        worst = worst.max((got[idx] - want).abs());
                                        idx += 1;
                                    }
                                }
                            }
                        }
                        assert_eq!(idx, got.len());
                    }
                }
            }
        }
        eprintln!("perm_summed vs closure: max diff {worst:.3e}, symmetry cases {cases:?}");
        assert!(worst < 1e-13, "{worst:e}");
    }

    /// The walk gradient has the same bits at 1, 3 and 6 threads.
    #[test]
    fn walk_gradient_bit_identical_across_thread_counts() {
        let (prep, bounds, d) = fixture("../../testdata/molecules/water.xyz", "def2-svp");
        let run = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| twoelectron_gradient(&prep, Operator::coulomb(), &bounds, &d).unwrap())
        };
        let g1 = run(1);
        for t in [3, 6] {
            let g = run(t);
            assert!(
                g.iter().zip(&g1).all(|(a, b)| a.to_bits() == b.to_bits()),
                "threads {t}"
            );
        }
    }

    /// Sum rule: each derivative quartet sums to zero over the four centres,
    /// so the 2e gradient of any Γ sums to zero over the atoms (RHF and a
    /// non-symmetric bilinear Γ, benzene-free water/def2-SVP).
    #[test]
    fn walk_gradient_is_translation_invariant() {
        let (prep, bounds, d) = fixture("../../testdata/molecules/water.xyz", "def2-svp");
        let n = d.nrows();
        let d2 = Array2::from_shape_fn((n, n), |(i, j)| {
            d[(i, j)] * (1.0 + 0.1 * ((i + 2 * j) as f64).sin())
        });
        let op = Operator::coulomb();
        for (name, g) in [
            ("rhf", twoelectron_gradient(&prep, op, &bounds, &d).unwrap()),
            (
                "bilinear",
                twoelectron_gradient_bilinear(&prep, op, &bounds, &d, &d2).unwrap(),
            ),
        ] {
            let sum = g.sum_axis(ndarray::Axis(0));
            let worst = sum.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            eprintln!("{name}: |Σ_A g_A| = {worst:.3e} (|g| {:.3e})", mabs(&g));
            assert!(worst <= 1e-11 * mabs(&g).max(1.0), "{name}: {worst:e}");
        }
    }
}
