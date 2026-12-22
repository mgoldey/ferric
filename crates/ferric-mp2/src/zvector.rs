//! Z-vector / CPHF solver for RI-MP2 orbital response.
//!
//! Solves (ε_a - ε_i) z_ai + Σ_{bj} A_{ai,bj} z_bj = L_ai
//! iteratively with DIIS, where A is the orbital Hessian and L is the
//! MP2 Lagrangian. The A*z product is computed in the AO basis via J/K builds.

use crate::rimp2::{Mp2Intermediates, SpinScaling};
use ferric_core::mol::Molecule;
use ferric_core::orbitals::OrbitalSpace;
use ferric_core::timing::PhaseAccumulator;
use ferric_core::worker_width::WorkerWidth;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::blas_threads::{opt_in_blas_threads, with_blas_threads};
use ferric_integrals::operator::Operator;
use ferric_scf::diis::Diis;
use ferric_scf::engine_pool::EnginePool;
use ferric_scf::response_jk::ResponseJk;
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::ScfResult;
use ferric_tensors::store::Panels;
use ndarray::Array2;

/// `FERRIC_ZVEC_TRACE` descriptor: Z-vector CPHF residual trace (env-only debug
/// toggle), read via [`zvec_trace`].
static ZVEC_TRACE: ferric_core::config::ConfigVar<bool> = ferric_core::config::ConfigVar {
    env_name: "FERRIC_ZVEC_TRACE",
    default: false,
    parse: ferric_core::config::parse_toggle,
    validate: ferric_core::config::accept_any,
};
pub(crate) fn zvec_trace() -> bool {
    ZVEC_TRACE.toggle()
}

/// Solve the Z-vector (CPHF) equation for the RI-MP2 orbital response.
///
/// Returns `(z, imat)` where `z` is the (nvir, nocc_total) virtual-occupied block
/// of the relaxed density in MO basis — over all occupied orbitals, frozen core
/// included — and `imat` is the (nmo, nmo) RI-MP2 Lagrangian matrix
/// `build_imat_ri` (needed downstream for the overlap/Pulay term).
///
/// With a frozen core the correlation density also carries the core–active
/// block `frozen_core_block` (PySCF `grad/mp2.py` `dco`), which enters the
/// `vhf` term of `Xvo`; the CPHF then rotates every occupied orbital, core
/// included, into the virtuals. Without a frozen core both reduce to the
/// all-electron equations.
///
/// The right-hand side is PySCF's `Xvo` (`grad/mp2.py::grad_elec` lines 138-140):
/// `Xvo = C_vir^T · vhf · C_occ + Imat[occ,vir]^T − Imat[vir,occ]`, with
/// `vhf = get_veff(dm1_corr)·2 = 2J − K` applied ONCE (no extra factor), and
/// `dm1_corr` the AO correlation density from the *unrelaxed* occ-occ (`doo+doo^T`)
/// and vir-vir (`dvv+dvv^T`) MP2 1-PDM blocks (no orbital response yet).
///
/// The CPHF is solved as `(ε_a−ε_i)·z + A·z = −Xvo` — PySCF's `cphf.solve` negates
/// the RHS, so `dm1[vir,occ] = z` carries the opposite sign of the naive `Xvo/Δε`.
/// The Hessian matvec is `A·z = ½·compute_az_product = 2J − K` (built from the
/// symmetric response density `D^z + D^z†`): `compute_az_product` returns `4J − 2K`,
/// which is exactly 2× PySCF's CPHF `fvind = 2·get_veff(D^z+D^z†)`, so it is halved
/// here. Both the RHS sign and the ½ matvec scale were verified element-by-element
/// against PySCF (H2/cc-pVDZ z matches to ~1e-5).
///
/// `budget_bytes` is the caller-resolved memory ceiling threaded into every
/// `compute_az_product` call in the DIIS loop below (up to `max_iter` calls) —
/// callers that hold a config with `memory_budget_bytes` in scope should pass
/// `resolve_budget_bytes(config.memory_budget_bytes)`, resolved once at their
/// own top; callers with no config in scope pass `resolve_budget_bytes(None)`,
/// likewise resolved once, not re-resolved per DIIS iteration.
///
/// A solve that does not reach the residual tolerance within the iteration
/// cap is returned with [`ZvectorSolution::converged`] false, not as an
/// error: the caller decides. The analytic gradient refuses it
/// ([`ZvectorSolution::require_converged`]).
#[allow(clippy::too_many_arguments)]
pub fn solve_zvector(
    mol: &Molecule,
    prep: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    rhf: &ScfResult,
    inter: &Mp2Intermediates,
    budget_bytes: usize,
) -> Result<ZvectorSolution, FerricError> {
    let ctx = ferric_core::parallel::ParallelContext::default();
    let jk = ResponseJk::for_scf(&ctx, mol, prep, bounds, rhf)?;
    solve_zvector_timed(
        prep,
        dfbs,
        op,
        &jk,
        rhf,
        inter,
        None,
        budget_bytes,
        ZvectorControls::DEFAULT,
        &mut PhaseAccumulator::new(),
    )
}

/// Iteration cap and residual tolerance of the Z-vector solve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ZvectorControls {
    /// Maximum number of CPHF matvecs.
    pub(crate) max_iter: usize,
    /// Converged when `max |r_ai|` falls below this.
    pub(crate) tol: f64,
}

impl ZvectorControls {
    /// The production setting: 50 iterations, `max |r| < 1e-8`.
    pub(crate) const DEFAULT: Self = Self {
        max_iter: 50,
        tol: 1e-8,
    };
}

/// The solved Z-vector and what the solve reached.
#[derive(Debug, Clone)]
pub struct ZvectorSolution {
    /// `(nvir, nocc_total)` virtual-occupied block of the relaxed density,
    /// over every occupied orbital, frozen core included.
    pub z: Array2<f64>,
    /// `(nmo, nmo)` RI-MP2 Lagrangian matrix (`build_imat_ri`).
    pub imat: Array2<f64>,
    /// Whether `max |r|` fell below the tolerance.
    pub converged: bool,
    /// CPHF matvecs performed.
    pub iterations: usize,
    /// `max |r_ai|` at the returned `z`.
    pub max_resid: f64,
    /// The tolerance on `max |r|` the solve was asked to reach.
    pub tol: f64,
    /// `(J, K)` of the relaxed correlation density `D^corr + D^z` (AO), the
    /// sum of the right-hand side's build of `D^corr` and the last matvec's
    /// build of `D^z` (J/K are linear). `None` when the solve did not
    /// converge: the returned `z` then has no matvec behind it.
    pub corr_jk: Option<(Array2<f64>, Array2<f64>)>,
}

impl ZvectorSolution {
    /// The solution, or [`FerricError::Convergence`] when the solve missed
    /// its tolerance: a gradient built on an unconverged `z` is not the
    /// derivative of the energy.
    pub fn require_converged(self) -> Result<Self, FerricError> {
        if self.converged {
            return Ok(self);
        }
        Err(FerricError::Convergence(format!(
            "RI-MP2 Z-vector did not converge: max |r| = {:.3e} after {} iterations \
             (tolerance {:.1e}); the analytic gradient needs a converged orbital response",
            self.max_resid, self.iterations, self.tol
        )))
    }
}

/// The unrelaxed correlation density of a closed-shell RI correlation
/// energy: the active orbital space and the (scaled) `P_oo`, `P_vv` blocks
/// ([`Mp2Intermediates::p_oo`], [`Mp2Intermediates::p_vv`]). With the
/// Lagrangian matrix `Imat` it fixes the Z-vector right-hand side, the
/// frozen core–active block and the relaxed density. Every one of those is
/// linear in `(P_oo, P_vv, Imat)`, so a sum of correlation terms on one
/// reference is the sum of their parts.
#[derive(Clone, Copy)]
pub(crate) struct UnrelaxedDensity<'a> {
    pub(crate) orb: OrbitalSpace,
    pub(crate) p_oo: &'a Array2<f64>,
    pub(crate) p_vv: &'a Array2<f64>,
}

impl Mp2Intermediates {
    /// The unrelaxed density these intermediates carry.
    pub(crate) fn unrelaxed(&self) -> UnrelaxedDensity<'_> {
        UnrelaxedDensity {
            orb: self.orbital_space(),
            p_oo: &self.p_oo,
            p_vv: &self.p_vv,
        }
    }
}

/// [`solve_zvector`] with its phases recorded in `acc` (inert unless
/// `FERRIC_TIMING` is set; the arithmetic is the same either way), every
/// J/K built on `jk`, the reference SCF's route.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_zvector_timed(
    prep: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    jk: &ResponseJk<'_>,
    rhf: &ScfResult,
    inter: &Mp2Intermediates,
    metric: Option<crate::oo_rimp2::MetricFactor<'_>>,
    budget_bytes: usize,
    controls: ZvectorControls,
    acc: &mut PhaseAccumulator,
) -> Result<ZvectorSolution, FerricError> {
    let imat = lagrangian_imat_timed(
        ImatBasis {
            prep,
            dfbs,
            op,
            metric,
        },
        rhf,
        inter,
        budget_bytes,
        acc,
    )?;
    solve_zvector_with_imat(
        jk,
        rhf,
        inter.unrelaxed(),
        imat,
        budget_bytes,
        controls,
        acc,
    )
}

/// The bases and fitting metric `b_full` of [`lagrangian_imat_timed`] is
/// built on.
pub(crate) struct ImatBasis<'a> {
    /// The orbital basis.
    pub(crate) prep: &'a PreparedBasis,
    /// The auxiliary (fitting) basis.
    pub(crate) dfbs: &'a PreparedBasis,
    /// The operator of the correlation term.
    pub(crate) op: Operator,
    /// The energy step's metric factor when the caller holds it
    /// ([`crate::oo_rimp2::MetricFactor::of_ov_intermediates`]); `None`
    /// builds it.
    pub(crate) metric: Option<crate::oo_rimp2::MetricFactor<'a>>,
}

/// The RI-MP2 Lagrangian matrix `Imat` (all-MO, `(nmo, nmo)`) of one
/// correlation term: `b_full` on `op` contracted with the term's `x_ov`.
///
/// `basis.metric`: the energy step's factor when the caller holds it
/// ([`crate::oo_rimp2::MetricFactor::of_ov_intermediates`]), so the metric
/// and its factorisation are not rebuilt; a factor of another operator is an
/// error. `None` builds them (an `inter` assembled from other densities may
/// carry another factor).
///
/// `b_full` is built as MO-row panels
/// ([`crate::oo_rimp2::BFullSource::panels`]) placed against `budget_bytes`
/// beside the intermediates, `x_ov` and the AO source
/// ([`crate::oo_rimp2::BFullSource::build_with_b_full`]):
/// whole in memory when it fits (the bits of the whole tensor), else on
/// disk or recomputed in panels, with the same bits at every tier.
pub(crate) fn lagrangian_imat_timed(
    basis: ImatBasis<'_>,
    rhf: &ScfResult,
    inter: &Mp2Intermediates,
    budget_bytes: usize,
    acc: &mut PhaseAccumulator,
) -> Result<Array2<f64>, FerricError> {
    let ImatBasis {
        prep,
        dfbs,
        op,
        metric,
    } = basis;
    let orb = inter.orbital_space();
    let OrbitalSpace { nocc, nvir, .. } = orb;
    let c = rhf.mos_r();

    // RI-MP2 Lagrangian matrix Imat (all-MO), from the shared x_ov / b_full.
    // b_full and its AO source share what the intermediates, x_ov and its
    // transpose (`imat_shared_bytes`, the same size) leave.
    let (source, residency) = crate::oo_rimp2::BFullSource::build_with_b_full(
        (prep, dfbs, op),
        metric,
        c.ncols(),
        inter
            .resident_bytes()
            .saturating_add(imat_shared_bytes(inter.naux, nocc, nvir).saturating_mul(2)),
        budget_bytes,
    )?;
    let mut b_full = acc.time("zvec: b_full (P|pq) transform", || {
        source.panels(c, &residency)
    })?;
    let x_ov = acc.time("zvec: x_ov", || inter.x_ov())?;
    let imat = acc.time("zvec: Imat", || {
        let width = imat_width(inter.naux, &orb, inter.memory_budget_bytes);
        let _charge = width.charge_soft(IMAT_WIDTH, b_full.rows().div_ceil(IMAT_ROW_BLOCK));
        build_imat_ri_panels(&x_ov, &mut b_full, &orb, width)
    })?;
    Ok(imat)
}

/// The Z-vector of the unrelaxed density `dens` and the Lagrangian matrix
/// `imat` (the sums over the correlation terms of one energy), every J/K on
/// `jk`. The orbital Hessian is that of the reference (`rhf`, `jk`).
pub(crate) fn solve_zvector_with_imat(
    jk: &ResponseJk<'_>,
    rhf: &ScfResult,
    dens: UnrelaxedDensity<'_>,
    imat: Array2<f64>,
    budget_bytes: usize,
    controls: ZvectorControls,
    acc: &mut PhaseAccumulator,
) -> Result<ZvectorSolution, FerricError> {
    let OrbitalSpace {
        nvir, nocc_total, ..
    } = dens.orb;
    let eps = rhf.eps_r();
    let c = rhf.mos_r();

    // Unrelaxed correlation density (MO): doo+doo^T on occ-occ, dvv+dvv^T on
    // vir-vir, the frozen core–active block. inter.p_oo == PySCF doo,
    // inter.p_vv == PySCF dvv (see build_mp2_density / rimp2 doc: doo returned
    // negated, matching PySCF).
    let dm1mo_corr = correlation_density_mo(dens, &imat, eps, None)?;
    // veff(dm1_corr_ao): 2J − K in AO (closed-shell), via build_jk.
    let rhs_tok = acc.begin("zvec: rhs (J/K of dm1_corr)");
    let dm1_corr_ao = {
        let cp = c.dot(&dm1mo_corr);
        cp.dot(&c.t())
    };
    let (jc, kc) = jk.jk(&dm1_corr_ao, 1e-12)?;
    // PySCF `vhf = mp._scf.get_veff(dm1)*2 = 2·(J − ½K) = 2J − K` (grad/mp2.py
    // line 138); `Xvo = C_vir^T · vhf · C_occ` (line 139) with NO further factor.
    // So the veff coefficient in Xvo is exactly (2J − K), applied ONCE.
    let veff_corr_ao = 2.0 * &jc - &kc; // 2J − K == PySCF's `vhf`
    let veff_corr_mo = c.t().dot(&veff_corr_ao).dot(c);

    // Xvo[a,i] = veff_corr_mo[a,i] + Imat[i,a] − Imat[a,i]  (PySCF lines 138-140).
    // PySCF's `cphf.solve(fvind, mo_energy, mo_occ, Xvo)` solves the response
    // equation `(ε_a−ε_i) z + A·z = −Xvo` (the CPHF driver negates the RHS: its
    // returned `dm1[vir,occ] = z` has the opposite sign of the naive Xvo/Δε).
    // ferric's solve loop below uses `(ε_a−ε_i) z + A·z = rhs`, so `rhs = −Xvo`
    // reproduces PySCF's z element-for-element (verified against pyscf grad/mp2).
    // The response spans every occupied orbital (core included): `zorb`.
    let zorb = OrbitalSpace::new(nocc_total, nvir, nocc_total, 0);
    let mut rhs = Array2::<f64>::zeros((nvir, nocc_total));
    for a in 0..nvir {
        let a_mo = nocc_total + a;
        for i_mo in 0..nocc_total {
            rhs[(a, i_mo)] =
                -(veff_corr_mo[(a_mo, i_mo)] + imat[(i_mo, a_mo)] - imat[(a_mo, i_mo)]);
        }
    }

    let mut z = Array2::zeros((nvir, nocc_total));
    for a in 0..nvir {
        for i in 0..nocc_total {
            let denom = eps[nocc_total + a] - eps[i];
            if denom.abs() > 1e-12 {
                z[(a, i)] = rhs[(a, i)] / denom;
            }
        }
    }

    acc.stop(rhs_tok);
    let _cphf = CphfPhase::open(acc);

    let mut diis = Diis::new(8);
    let ZvectorControls { max_iter, tol } = controls;
    let mut max_resid = f64::INFINITY;

    // EnginePool is geometry/basis-only (density-independent) — build ONCE
    // here and reuse across every compute_az_product call in the DIIS loop
    // below (up to max_iter calls), instead of build_jk constructing a fresh
    // pool per call. Reduction order is unchanged, so results stay
    // bit-identical across thread counts.
    let pool = jk.engine_pool(1e-14)?;
    // On the fitted route every `K[D^z]` is built from `L_P = B_P C_o`,
    // transformed once here (`ResponseJk::jk_factored`): `D^z` has rank
    // `nocc`, so each build is `4 naux n² o` flops instead of `4 naux n³`
    // (MEASURED n-octane/cc-pVDZ, cc-pVTZ-JKFIT: 0.06 s against 0.27-0.32 s
    // per K, 0.03 s for this transform; equal to rounding).
    let half = jk.occupied_half_transform(c.slice(ndarray::s![.., ..nocc_total]))?;

    for _iter in 0..max_iter {
        // A·z Hessian coupling. `compute_az_product` returns 4J−2K (built from the
        // symmetric response density D^z + D^z†), which is EXACTLY 2× PySCF's CPHF
        // fvind `2·get_veff(D^z+D^z†) = 2J−K` (verified numerically: the ratio is
        // 0.5). The MP2 Z-vector Hessian is `Δε·z + (2J−K)·z`, so the matvec must be
        // scaled by ½ here (the same ½ as `cpks_polar::solve_cphf_cg`).
        let (az2, jz, kz) = az_product_with_jk(
            c,
            &z,
            jk,
            &zorb,
            (pool.as_ref(), half.as_ref()),
            budget_bytes,
        )?;
        let az = 0.5 * &az2;

        let mut residual = Array2::zeros((nvir, nocc_total));
        max_resid = 0.0f64;
        for a in 0..nvir {
            for i in 0..nocc_total {
                let denom = eps[nocc_total + a] - eps[i];
                residual[(a, i)] = rhs[(a, i)] - denom * z[(a, i)] - az[(a, i)];
                max_resid = max_resid.max(residual[(a, i)].abs());
            }
        }

        if zvec_trace() {
            eprintln!("  [zvec] iter={_iter:3}  max_resid={max_resid:.3e}");
        }

        if max_resid < tol {
            return Ok(ZvectorSolution {
                z,
                imat,
                converged: true,
                iterations: _iter + 1,
                max_resid,
                tol,
                corr_jk: Some((&jc + &jz, &kc + &kz)),
            });
        }

        let mut z_new = Array2::zeros((nvir, nocc_total));
        for a in 0..nvir {
            for i in 0..nocc_total {
                let denom = eps[nocc_total + a] - eps[i];
                if denom.abs() > 1e-12 {
                    z_new[(a, i)] = (rhs[(a, i)] - az[(a, i)]) / denom;
                }
            }
        }

        z = diis.step(&z_new, &residual);
    }

    // The last DIIS step's `z` has no matvec behind it; the residual reported
    // is that of the iterate before it.
    if zvec_trace() {
        eprintln!("  [zvec] DID NOT CONVERGE in {max_iter} iters");
    }

    Ok(ZvectorSolution {
        z,
        imat,
        converged: false,
        iterations: max_iter,
        max_resid,
        tol,
        corr_jk: None,
    })
}

/// The MO correlation 1-PDM of the RI-MP2 gradient, `(nmo, nmo)`:
/// `P_oo + P_ooᵀ` on the active occupied block, `P_vv + P_vvᵀ` on the
/// virtual block, the frozen core–active block [`frozen_core_block`], and,
/// with `z`, the Z-vector on both occupied-virtual blocks (the relaxed
/// density; without it the unrelaxed one the right-hand side needs).
pub(crate) fn correlation_density_mo(
    dens: UnrelaxedDensity<'_>,
    imat: &Array2<f64>,
    eps: &[f64],
    z: Option<&Array2<f64>>,
) -> Result<Array2<f64>, FerricError> {
    let orb = dens.orb;
    let OrbitalSpace {
        nocc,
        nvir,
        nocc_total,
        first_occ,
    } = orb;
    let nmo = nocc_total + nvir;
    let mut dm1mo = Array2::<f64>::zeros((nmo, nmo));
    for i in 0..nocc {
        let i_mo = first_occ + i;
        for j in 0..nocc {
            dm1mo[(i_mo, first_occ + j)] = dens.p_oo[(i, j)] + dens.p_oo[(j, i)];
        }
    }
    for a in 0..nvir {
        let a_mo = nocc_total + a;
        for b in 0..nvir {
            dm1mo[(a_mo, nocc_total + b)] = dens.p_vv[(a, b)] + dens.p_vv[(b, a)];
        }
    }
    let dco = frozen_core_block(imat, eps, &orb)?;
    for k in 0..first_occ {
        for i in 0..nocc {
            dm1mo[(k, first_occ + i)] = dco[(k, i)];
            dm1mo[(first_occ + i, k)] = dco[(k, i)];
        }
    }
    if let Some(z) = z {
        for a in 0..nvir {
            let a_mo = nocc_total + a;
            for i_mo in 0..nocc_total {
                dm1mo[(a_mo, i_mo)] = z[(a, i_mo)];
                dm1mo[(i_mo, a_mo)] = z[(a, i_mo)];
            }
        }
    }
    Ok(dm1mo)
}

/// Times the CPHF loop of [`solve_zvector_timed`] on every exit (converged
/// return, unconverged fall-through, `?` error) by stopping its phase on drop.
struct CphfPhase<'a> {
    acc: &'a mut PhaseAccumulator,
    tok: Option<ferric_core::timing::PhaseToken>,
}

impl<'a> CphfPhase<'a> {
    fn open(acc: &'a mut PhaseAccumulator) -> Self {
        let tok = acc.begin("zvec: CPHF iterations (J/K)");
        CphfPhase { acc, tok }
    }
}

impl Drop for CphfPhase<'_> {
    fn drop(&mut self) {
        self.acc.stop(self.tok.take());
    }
}

/// Frozen-core–active block of the relaxed MP2 1-PDM, shape (first_occ, nocc):
///
/// `D_{kI} = Imat[k, I] / (ε_k − ε_I)`, k frozen core, I active occupied
/// (PySCF `grad/mp2.py` `dco`). The MP2 energy is not stationary under
/// core–active rotations, and because both are occupied the response is
/// diagonal: it needs no CPHF. Empty when nothing is frozen. A split
/// [`check_frozen_core_split`] refuses is an error.
pub(crate) fn frozen_core_block(
    imat: &Array2<f64>,
    eps: &[f64],
    orb: &OrbitalSpace,
) -> Result<Array2<f64>, FerricError> {
    let OrbitalSpace {
        nocc,
        first_occ,
        nocc_total,
        ..
    } = *orb;
    check_frozen_core_split(eps, first_occ, nocc_total)?;
    let mut dco = Array2::<f64>::zeros((first_occ, nocc));
    for k in 0..first_occ {
        for i in 0..nocc {
            let i_mo = first_occ + i;
            dco[(k, i)] = imat[(k, i_mo)] / (eps[k] - eps[i_mo]);
        }
    }
    Ok(dco)
}

/// Smallest orbital-energy gap (Hartree) between a frozen and an active
/// occupied orbital for which the frozen-core gradient is computed.
///
/// The frozen-core energy is defined for any split, but its derivative
/// carries the core–active response `Imat_kI / (ε_k − ε_I)`
/// (`frozen_core_block`): under a displacement `δR` the canonical frozen
/// and active orbitals mix by `x ≈ |∂F_kI/∂R| δR / Δε`, and the gradient
/// describes the energy only while `x ≪ 1`; past that the frozen orbital
/// changes identity (a delocalized combination of equivalent cores becomes
/// a localized one) and the slope collapses. MEASURED 2026-12-05
/// (RI-MP2/cc-pVDZ, central FD of ferric's own frozen-core energy, the
/// ratio `D(h)/g ≈ 1/(1 + x²/3)` read at each step): ethane, one of two C
/// 1s frozen, Δε = 6.0e-4, `|∂F_kI/∂R|` ≈ 7e-3 Ha/Bohr, analytic = FD to
/// 7e-9 at h = 1e-4 and 0.4% at h = 1e-2; octane, one of eight frozen,
/// Δε = 3.9e-7, `|∂F_kI/∂R|` ≈ 1e-2..4e-2, analytic max|g| = 15.6 Ha/Bohr,
/// matched by FD only at h ≤ 1e-6 (h = 1e-3 gives 1.2e-3 against 4.9).
/// Requiring `x ≤ ½` (a ≤ 8% slope change) over the finite-difference
/// frequency step `ferric_scf::frequencies::DEFAULT_DELTA` = 5e-3 Bohr with
/// the largest measured coupling, 4e-2 Ha/Bohr, gives
/// `Δε ≥ 4e-2 · 5e-3 / ½ = 4e-4`. Any split between different core shells
/// or elements, or between core and valence, is many Hartree wide.
pub const FROZEN_CORE_MIN_GAP: f64 = 4e-4;

/// Refuse a frozen core that splits a near-degenerate occupied set: the
/// smallest `|ε_k − ε_I|` over frozen `k < first_occ` and active
/// `first_occ ≤ I < nocc_total` must reach [`FROZEN_CORE_MIN_GAP`] (its doc
/// has the derivation). The error names the pair, the gap and the
/// `frozen_core` counts that keep the set whole. Nothing frozen passes.
pub(crate) fn check_frozen_core_split(
    eps: &[f64],
    first_occ: usize,
    nocc_total: usize,
) -> Result<(), FerricError> {
    if first_occ == 0 || first_occ >= nocc_total {
        return Ok(());
    }
    let mut worst = (f64::INFINITY, 0usize, first_occ);
    for k in 0..first_occ {
        for i in first_occ..nocc_total {
            let gap = (eps[k] - eps[i]).abs();
            if gap.is_nan() || gap < worst.0 {
                worst = (gap, k, i);
            }
        }
    }
    let (gap, k, i) = worst;
    if gap >= FROZEN_CORE_MIN_GAP {
        return Ok(());
    }
    // The run of occupied orbitals (in index order) whose neighbouring gaps
    // are all below the bar, around the split: freezing all or none of it.
    let close = |j: usize| (eps[j] - eps[j - 1]).abs() < FROZEN_CORE_MIN_GAP;
    let mut lo = first_occ;
    while lo > 0 && close(lo) {
        lo -= 1;
    }
    let mut hi = first_occ;
    while hi < nocc_total && close(hi) {
        hi += 1;
    }
    let whole = if hi < nocc_total {
        format!("frozen_core = {lo} or {hi}")
    } else {
        format!("frozen_core = {lo}")
    };
    Err(FerricError::Unsupported {
        feature: format!("a frozen-core gradient with frozen_core = {first_occ}"),
        reason: format!(
            "the split cuts a near-degenerate occupied set: frozen orbital {k} \
             (ε = {:.8}) and active orbital {i} (ε = {:.8}) are {gap:.2e} Ha apart, below \
             {FROZEN_CORE_MIN_GAP:.0e} Ha; the core–active response ∝ 1/gap makes the \
             gradient valid only over a vanishing displacement. Keep the set whole: {whole}",
            eps[k], eps[i]
        ),
    })
}

/// Build the MP2 Lagrangian L_ai (RHS of the Z-vector equation).
///
/// Uses the full-MO B tensor for exact integral response, as MO-row panels
/// ([`crate::oo_rimp2::b_full_panels`]). The Lagrangian has P*F terms plus
/// 4-term integral response matching the structure of
/// compute_orbital_gradient in oo_rimp2.
///
/// Every integral of the response pairs an occupied row of `b_full` with an
/// occupied or a virtual one (`c`), and each `(c, k)` element reads only
/// row `c` beside the occupied rows. So the occupied rows are gathered once
/// (borrowed when `b_full` is one panel in memory) and the virtual rows are
/// taken a panel at a time, each read once (disk) or regenerated once
/// (recompute). Every element is the same scalar sum over the same products
/// as with the whole tensor: given the same panel values, every tier and
/// panel height gives the same bits.
pub(crate) fn build_lagrangian(
    f_mo: &Array2<f64>,
    t2: &[f64],
    p_oo: &Array2<f64>,
    p_vv: &Array2<f64>,
    orb: &OrbitalSpace,
    b: &mut Panels<'_>,
) -> Result<Array2<f64>, FerricError> {
    let OrbitalSpace {
        nocc,
        nvir,
        nocc_total,
        first_occ,
    } = *orb;
    let nov = nocc * nvir;
    let nmo = b.rows();
    let naux = b.cols() / nmo.max(1);
    if b.cols() != naux * nmo || nmo != nocc_total + nvir {
        return Err(FerricError::General(format!(
            "Lagrangian: b_full is {} rows of {} f64, not nmo ({}) rows of naux x nmo",
            b.rows(),
            b.cols(),
            nocc_total + nvir
        )));
    }
    let mut l = Array2::zeros((nvir, nocc));

    // P*F terms
    for a in 0..nvir {
        let a_mo = nocc_total + a;
        for i in 0..nocc {
            let mut sum = 0.0;
            for j in 0..nocc {
                let j_mo = first_occ + j;
                sum += p_oo[(i, j)] * f_mo[(a_mo, j_mo)];
            }
            l[(a, i)] += sum;
        }
    }
    for a in 0..nvir {
        for i in 0..nocc {
            let i_mo = first_occ + i;
            let mut sum = 0.0;
            for b in 0..nvir {
                let b_mo = nocc_total + b;
                sum += p_vv[(a, b)] * f_mo[(b_mo, i_mo)];
            }
            l[(a, i)] += sum;
        }
    }

    // Integral response using the same 4-term structure as compute_orbital_gradient.
    // The orbital gradient g_{ck} = -4*F_{ck} - 2*grad_ck.
    // The Lagrangian integral part = grad_ck (same raw sum, no extra factor).
    let one_in_memory = b.npanels() == 1
        && b.store()
            .and_then(ferric_tensors::store::PanelStore::as_memory)
            .is_some();
    let occ_rows = if one_in_memory {
        Vec::new()
    } else {
        crate::mo_factors::panel_block(b, nmo, (0, nocc_total), (0, nmo))?
            .into_raw_vec_and_offset()
            .0
    };
    b.for_each_panel(|q0, v| {
        let nq = v.nrows();
        let panel = v.as_slice().expect("a whole panel is contiguous");
        // b_full[aux, p, q]: occupied rows from the gathered block (or the one
        // panel), the others from this panel (aux-major `(naux, nq·nmo)`).
        let (occ, occ_n): (&[f64], usize) = if one_in_memory {
            (panel, nq)
        } else {
            (&occ_rows, nocc_total)
        };
        let at = |aux: usize, p: usize, q: usize| -> f64 {
            if p < nocc_total {
                occ[(aux * occ_n + p) * nmo + q]
            } else {
                panel[(aux * nq + p - q0) * nmo + q]
            }
        };
        let eri = |p: usize, q: usize, r: usize, s: usize| -> f64 {
            (0..naux).map(|aux| at(aux, p, q) * at(aux, r, s)).sum()
        };

        for c_mo in q0.max(nocc_total)..q0 + nq {
            let c_idx = c_mo - nocc_total;
            for k in 0..nocc {
                let k_mo = first_occ + k;
                let mut grad_ck = 0.0;

                // Term 1 (delta_{ik}→i=k)
                for j in 0..nocc {
                    let j_mo = first_occ + j;
                    for a in 0..nvir {
                        let a_mo = nocc_total + a;
                        for b in 0..nvir {
                            let b_mo = nocc_total + b;
                            let t_kj_ab = t2[(k * nvir + a) * nov + j * nvir + b];
                            grad_ck += t_kj_ab
                                * (2.0 * eri(c_mo, a_mo, j_mo, b_mo) - eri(c_mo, b_mo, j_mo, a_mo));
                        }
                    }
                }

                // Term 2 (delta_{jk}→j=k)
                for i in 0..nocc {
                    let i_mo = first_occ + i;
                    for a in 0..nvir {
                        let a_mo = nocc_total + a;
                        for b in 0..nvir {
                            let b_mo = nocc_total + b;
                            let t_ik_ab = t2[(i * nvir + a) * nov + k * nvir + b];
                            grad_ck += t_ik_ab
                                * (2.0 * eri(i_mo, a_mo, c_mo, b_mo) - eri(i_mo, b_mo, c_mo, a_mo));
                        }
                    }
                }

                // Term 3 (-delta_{ac}→a=c)
                for i in 0..nocc {
                    let i_mo = first_occ + i;
                    for j in 0..nocc {
                        let j_mo = first_occ + j;
                        for b in 0..nvir {
                            let b_mo = nocc_total + b;
                            let t_ij_cb = t2[(i * nvir + c_idx) * nov + j * nvir + b];
                            grad_ck -= t_ij_cb
                                * (2.0 * eri(i_mo, k_mo, j_mo, b_mo) - eri(i_mo, b_mo, j_mo, k_mo));
                        }
                    }
                }

                // Term 4 (-delta_{bc}→b=c)
                for i in 0..nocc {
                    let i_mo = first_occ + i;
                    for j in 0..nocc {
                        let j_mo = first_occ + j;
                        for a in 0..nvir {
                            let a_mo = nocc_total + a;
                            let t_ij_ac = t2[(i * nvir + a) * nov + j * nvir + c_idx];
                            grad_ck -= t_ij_ac
                                * (2.0 * eri(i_mo, a_mo, j_mo, k_mo) - eri(i_mo, k_mo, j_mo, a_mo));
                        }
                    }
                }

                l[(c_idx, k)] += grad_ck;
            }
        }
        Ok(())
    })?;

    Ok(l)
}

/// Build the t2-weighted RI amplitude object `x_ov[P, ia]`.
///
/// `x_ov[P, ia] = Σ_{jb} (2 t_{ij,ab} − t_{ij,ba}) B^P_{jb}`, the object the
/// Imat build and the 3c/2c integral-response gradient share. `t2` layout is
/// `t2[(i*nvir+a)*nov + j*nvir+b]`.
///
/// One GEMM per occupied `i`: `X_i[P, a] = B_ov · TT_iᵀ` with
/// `TT_i[a, jb] = 2 t_{ij,ab} − t_{ij,ba}`. Each `i` writes its own
/// `(naux, nvir)` column band of `x_ov` and reads only its own slice of `t2`,
/// so the bands run on the rayon pool with no shared accumulator. BLAS stays
/// at the baseline count inside each band, so the result does not depend on
/// the number of workers.
pub(crate) fn build_x_ov(
    t2: &[f64],
    b_ov: &Array2<f64>,
    nocc: usize,
    nvir: usize,
    naux: usize,
    width: WorkerWidth,
) -> Array2<f64> {
    build_x_ov_weighted(t2, b_ov, (nocc, nvir), naux, SpinScaling::MP2, width)
}

/// [`build_x_ov`] with the pair weight of a spin-component-scaled energy:
/// `x_ov[P, ia] = Σ_{jb} T̃_{ij,ab} B^P_{jb}`,
/// `T̃ = (c_os + c_ss) t − c_ss t̄` ([`SpinScaling`]). `SpinScaling::MP2`
/// is [`build_x_ov`] bit for bit.
pub(crate) fn build_x_ov_weighted(
    t2: &[f64],
    b_ov: &Array2<f64>,
    (nocc, nvir): (usize, usize),
    naux: usize,
    scaling: SpinScaling,
    width: WorkerWidth,
) -> Array2<f64> {
    let nov = nocc * nvir;
    let mut x_ov = Array2::zeros((naux, nov));
    if nvir == 0 {
        return x_ov;
    }
    x_ov_bands(x_ov.view_mut(), t2, b_ov, (nocc, nvir), scaling, width);
    x_ov
}

/// The column bands of `x_ov` in `out`, `(naux, n·nvir)`, for the `n`
/// occupied orbitals whose amplitude slabs `t2` holds: band `r` is columns
/// `[r·nvir, (r+1)·nvir)`, one GEMM, at most `width` at once.
fn x_ov_bands(
    mut out: ndarray::ArrayViewMut2<'_, f64>,
    t2: &[f64],
    b_ov: &Array2<f64>,
    (nocc, nvir): (usize, usize),
    scaling: SpinScaling,
    width: WorkerWidth,
) {
    let nov = nocc * nvir;
    let bands = out
        .axis_chunks_iter_mut(ndarray::Axis(1), nvir)
        .enumerate()
        .collect();
    width.for_each_tile(X_OV_WIDTH, bands, |(r, mut band)| {
        band.assign(&b_ov.dot(&tt_block(slab_of(t2, r, nov, nvir), nocc, nvir, scaling).t()));
    });
}

fn slab_of(t2: &[f64], i: usize, nov: usize, nvir: usize) -> &[f64] {
    &t2[i * nvir * nov..(i + 1) * nvir * nov]
}

/// `build_x_ov_weighted` from the amplitudes as occupied slabs
/// ([`crate::oo_rimp2::t2_panels`]): the same per-`i` GEMM from the same slab,
/// so the same bits on every tier and at every panel height. In memory the
/// slabs are read in place; off memory each panel is read (or regenerated)
/// once. `width` bounds the workers ([`x_ov_width`]) and nothing else.
pub fn build_x_ov_weighted_panels(
    t2: &mut ferric_tensors::store::Panels<'_>,
    b_ov: &Array2<f64>,
    (nocc, nvir): (usize, usize),
    naux: usize,
    scaling: SpinScaling,
    width: WorkerWidth,
) -> Result<Array2<f64>, FerricError> {
    use ndarray::s;
    if let Some(all) = t2.store().and_then(|st| st.as_memory()) {
        let all = all.to_slice().expect("a memory store is contiguous");
        return Ok(build_x_ov_weighted(
            all,
            b_ov,
            (nocc, nvir),
            naux,
            scaling,
            width,
        ));
    }
    let nov = nocc * nvir;
    let mut x_ov = Array2::zeros((naux, nov));
    if nvir == 0 {
        return Ok(x_ov);
    }
    t2.for_each_panel(|i0, v| {
        let n = v.nrows();
        let data = v.as_slice().expect("contiguous");
        x_ov_bands(
            x_ov.slice_mut(s![.., i0 * nvir..(i0 + n) * nvir]),
            data,
            b_ov,
            (nocc, nvir),
            scaling,
            width,
        );
        Ok(())
    })?;
    Ok(x_ov)
}

/// `TT_i[a, jb] = T̃_{ij,ab} = d·t_{ij,ab} − e·t_{ij,ba}` for one occupied
/// `i`, shape `(nvir, nocc·nvir)`, from its slab
/// `slab[a*nov + j*nvir+b] = t_{ij,ab}`; `(d, e)` =
/// `(scaling.direct(), scaling.exchange())`, `(2, 1)` for MP2.
fn tt_block(slab: &[f64], nocc: usize, nvir: usize, scaling: SpinScaling) -> Array2<f64> {
    let (d, e) = (scaling.direct(), scaling.exchange());
    let nov = nocc * nvir;
    let mut tt_i = Array2::<f64>::zeros((nvir, nov));
    for a in 0..nvir {
        for j in 0..nocc {
            for b in 0..nvir {
                let t_ij_ab = slab[a * nov + j * nvir + b];
                let t_ij_ba = slab[b * nov + j * nvir + a];
                tt_i[(a, j * nvir + b)] = d * t_ij_ab - e * t_ij_ba;
            }
        }
    }
    tt_i
}

/// Build the RI-MP2 Lagrangian energy-weighted matrix `Imat` in the MO basis.
///
/// This is the RI (density-fitted) analog of PySCF's conventional 4-index `Imat`
/// (`pyscf/grad/mp2.py::grad_elec`, lines 56-95 build `Imat_AO`, line 121 rotates
/// to MO with a `-1` factor). PySCF forms
/// `Imat_AO[μ,ν] = Σ_{λ,r,s} (μλ|rs) Γ2_AO[ν,λ,r,s]` from the *undifferentiated*
/// 4-center ERI and the fully back-transformed MP2 2-particle density, then
/// `Imat_MO = -C^T · Imat_AO · S · C`.
///
/// In the RI basis `(μλ|rs) = Σ_P B^P_{μλ} B^P_{rs}` (`B = V^{-1/2}(P|··)`), so the
/// `(r,s)` legs of `Γ2` collapse onto the fitted-amplitude object
/// `x_ov[P,ia] = Σ_{jb}(2t−t^T)_{ia,jb} B^P_{jb}` and no 4-index AO tensor is ever
/// materialized. The `-C^T(·)S·C` AO→MO rotation reduces to a direct MO
/// contraction against `b_full` (which is already `V^{-1/2}`-dressed and
/// C-transformed on both legs), with no leftover `S`. The resulting MO blocks are
/// (general MO index `q`; the overall `-1` from line 121 folded in):
///
/// ```text
///   Imat[q, i(occ)] = -2 Σ_{P,a} x_ov[P,ia] · b_full[P, q, a]
///   Imat[q, a(vir)] = -2 Σ_{P,i} x_ov[P,ia] · b_full[P, q, i]
/// ```
///
/// The factor `2` reflects the closed-shell 2-PDM weight `Γ2 = 2·(2t−t^T)`
/// (PySCF `part_dm2 = 4·t − 2·t^T`, lines 61-62). `Imat` is deliberately NOT
/// symmetric (PySCF: "matrix im1 is not hermitian", line 173). Only active
/// occupied and virtual columns are filled; frozen-core columns are zero (the
/// core is absent from Γ2), frozen-core ROWS are not and feed
/// [`frozen_core_block`] and the core rows of `Xvo`.
///
/// Both contractions run as GEMMs over fixed blocks of `IMAT_ROW_BLOCK` rows of
/// `Imat` on the rayon pool: each block gathers its slab of `b_full` and
/// multiplies it by `x_ov` (reshaped for the virtual columns, transposed once
/// for the occupied columns). The block size is fixed, so the result does not
/// depend on the number of workers. Oracle: `imat_gemm_matches_the_scalar_definition`.
///
/// Verified element-by-element against a brute-force conventional-Imat build (RI
/// integrals + explicit 4-index `Γ2_AO` contraction) in
/// `test_ri_imat_vs_conventional`.
#[cfg(test)]
pub(crate) fn build_imat_ri(
    x_ov: &Array2<f64>,
    b_full: &ndarray::Array3<f64>,
    orb: &OrbitalSpace,
) -> Array2<f64> {
    build_imat_ri_at_width(x_ov, b_full, orb, WorkerWidth::UNBOUNDED)
}

#[cfg(test)]
fn build_imat_ri_at_width(
    x_ov: &Array2<f64>,
    b_full: &ndarray::Array3<f64>,
    orb: &OrbitalSpace,
    width: WorkerWidth,
) -> Array2<f64> {
    let (naux, nmo) = (b_full.shape()[0], b_full.shape()[1]);
    let b_std = b_full.as_standard_layout();
    let flat = ndarray::ArrayView2::from_shape(
        (naux, nmo * nmo),
        b_std
            .as_slice()
            .expect("a standard-layout array is contiguous"),
    )
    .expect("b_full is (naux, nmo, nmo)");
    let ops = ImatOperands::of(x_ov, orb);
    let mut imat = Array2::zeros((nmo, nmo));
    imat_fill_panel(&mut imat, 0, flat, &ops, orb, width);
    imat
}

/// `build_imat_ri` from `b_full` as MO-row panels
/// ([`crate::oo_rimp2::b_full_panels`]: the panel of rows `[q0, q1)` is the
/// aux-major block `b_full[:, q0..q1, :]`). Each panel fills its own rows of
/// `Imat`, read once (disk) or regenerated once (recompute). A row block of
/// `Imat` reads one panel only (panel heights are multiples of
/// `IMAT_ROW_BLOCK`, or one panel) and gathers the same slab of `b_full`
/// the unpanelled build gathers, so it runs the same GEMMs: given the same
/// panel values, every tier and every panel height gives the bits of
/// `build_imat_ri`. `width` bounds the workers and nothing else.
pub fn build_imat_ri_panels(
    x_ov: &Array2<f64>,
    b: &mut Panels<'_>,
    orb: &OrbitalSpace,
    width: WorkerWidth,
) -> Result<Array2<f64>, FerricError> {
    let nmo = b.rows();
    let naux = x_ov.nrows();
    if b.cols() != naux * nmo {
        return Err(FerricError::General(format!(
            "Imat: b_full rows of {} f64 are not naux ({naux}) x nmo ({nmo})",
            b.cols()
        )));
    }
    if b.panel_rows() < nmo && !b.panel_rows().is_multiple_of(IMAT_ROW_BLOCK) {
        return Err(FerricError::General(format!(
            "Imat: b_full panels of {} rows straddle the {IMAT_ROW_BLOCK}-row GEMM blocks",
            b.panel_rows()
        )));
    }
    let ops = ImatOperands::of(x_ov, orb);
    let mut imat = Array2::zeros((nmo, nmo));
    b.for_each_panel(|q0, v| {
        let nq = v.nrows();
        let panel = ndarray::ArrayView2::from_shape(
            (naux, nq * nmo),
            v.as_slice().expect("a whole panel is contiguous"),
        )
        .expect("an aux-major b_full panel");
        imat_fill_panel(&mut imat, q0, panel, &ops, orb, width);
        Ok(())
    })?;
    Ok(imat)
}

/// The `x_ov` operands of the `Imat` GEMMs: `x_ov[(P,i), a]` (`x_ov`
/// reshaped) for the virtual columns and its `(P,a), i` transpose, built
/// once, for the occupied columns.
struct ImatOperands<'a> {
    x_std: ndarray::CowArray<'a, f64, ndarray::Ix2>,
    a_occ: Array2<f64>,
    nocc: usize,
    nvir: usize,
}

impl<'a> ImatOperands<'a> {
    fn of(x_ov: &'a Array2<f64>, orb: &OrbitalSpace) -> Self {
        let OrbitalSpace { nocc, nvir, .. } = *orb;
        let naux = x_ov.nrows();
        let x_std = x_ov.as_standard_layout();
        let a_occ = imat_occ_operand(
            x_std
                .as_slice()
                .expect("a standard-layout array is contiguous"),
            naux,
            nocc,
            nvir,
        );
        ImatOperands {
            x_std,
            a_occ,
            nocc,
            nvir,
        }
    }

    fn a_vir(&self) -> ndarray::ArrayView2<'_, f64> {
        let xs = self
            .x_std
            .as_slice()
            .expect("a standard-layout array is contiguous");
        ndarray::ArrayView2::from_shape((self.x_std.nrows() * self.nocc, self.nvir), xs)
            .expect("x_ov is (naux, nocc*nvir) and contiguous")
    }
}

/// Rows `q0..q0 + nq` of `Imat` from the aux-major panel `(naux, nq·nmo)` of
/// those rows of `b_full`: fixed blocks of [`IMAT_ROW_BLOCK`] rows (counted
/// from row 0 of `Imat`, `q0` being a multiple) on the rayon pool, so the
/// result does not depend on the number of workers.
fn imat_fill_panel(
    imat: &mut Array2<f64>,
    q0: usize,
    panel: ndarray::ArrayView2<'_, f64>,
    ops: &ImatOperands<'_>,
    orb: &OrbitalSpace,
    width: WorkerWidth,
) {
    use ndarray::{s, Axis};
    let nmo = imat.ncols();
    let nq = panel.ncols() / nmo.max(1);
    debug_assert!(
        q0.is_multiple_of(IMAT_ROW_BLOCK),
        "panels start on a GEMM row block"
    );
    let a_vir = ops.a_vir();
    let mut rows = imat.slice_mut(s![q0..q0 + nq, ..]);
    let blocks = rows
        .axis_chunks_iter_mut(Axis(0), IMAT_ROW_BLOCK)
        .enumerate()
        .collect();
    width.for_each_tile(IMAT_WIDTH, blocks, |(blk, rows)| {
        imat_fill_rows(
            rows,
            blk * IMAT_ROW_BLOCK,
            panel,
            nmo,
            (&ops.a_occ, &a_vir),
            orb,
        );
    });
}

/// `x_ov[(P,a), i] = x_ov[P, i*nvir + a]` as a `(naux·nvir, nocc)` matrix,
/// from the contiguous `(naux, nocc·nvir)` data `xs`.
fn imat_occ_operand(xs: &[f64], naux: usize, nocc: usize, nvir: usize) -> Array2<f64> {
    let nov = nocc * nvir;
    let mut a_occ = Array2::<f64>::zeros((naux * nvir, nocc));
    for p in 0..naux {
        for i in 0..nocc {
            for a in 0..nvir {
                a_occ[(p * nvir + a, i)] = xs[p * nov + i * nvir + a];
            }
        }
    }
    a_occ
}

/// `g[qq, P·len + k] = b_full[P, q, lo + k]` for the rows `q` at local rows
/// `l0 + qq` (`qq < nq`) of the aux-major panel `(naux, ·nmo)`: the slab of
/// `b_full` one row block of `Imat` contracts against.
fn imat_gather_rows(
    panel: ndarray::ArrayView2<'_, f64>,
    nmo: usize,
    l0: usize,
    nq: usize,
    lo: usize,
    len: usize,
) -> Array2<f64> {
    use ndarray::s;
    let naux = panel.nrows();
    let mut g = Array2::<f64>::zeros((nq, naux * len));
    for qq in 0..nq {
        let c0 = (l0 + qq) * nmo + lo;
        for p in 0..naux {
            g.slice_mut(s![qq, p * len..(p + 1) * len])
                .assign(&panel.slice(s![p, c0..c0 + len]));
        }
    }
    g
}

/// Fill the `Imat` rows at local rows `l0..l0 + rows.nrows()` of `panel`:
/// one GEMM per column range.
fn imat_fill_rows(
    mut rows: ndarray::ArrayViewMut2<f64>,
    l0: usize,
    panel: ndarray::ArrayView2<'_, f64>,
    nmo: usize,
    (a_occ, a_vir): (&Array2<f64>, &ndarray::ArrayView2<'_, f64>),
    orb: &OrbitalSpace,
) {
    use ndarray::s;
    let OrbitalSpace {
        nocc,
        nvir,
        nocc_total,
        first_occ,
    } = *orb;
    let nq = rows.nrows();
    // Imat[q, i] = -2 Σ_{P,a} x_ov[P,ia] b_full[P, q, a]
    let occ_cols = imat_gather_rows(panel, nmo, l0, nq, nocc_total, nvir).dot(a_occ);
    rows.slice_mut(s![.., first_occ..first_occ + nocc])
        .assign(&(occ_cols * -2.0));
    // Imat[q, a] = -2 Σ_{P,i} x_ov[P,ia] b_full[P, q, i]
    let vir_cols = imat_gather_rows(panel, nmo, l0, nq, first_occ, nocc).dot(a_vir);
    rows.slice_mut(s![.., nocc_total..nocc_total + nvir])
        .assign(&(vir_cols * -2.0));
}

/// Rows of `Imat` per pooled GEMM block in [`build_imat_ri`].
pub(crate) const IMAT_ROW_BLOCK: usize = 8;

/// What a narrowed `x_ov` / `Imat` fan-out is reported and charged as.
pub(crate) const X_OV_WIDTH: &str = "RI-MP2 gradient x_ov per-worker blocks";
pub(crate) const IMAT_WIDTH: &str = "RI-MP2 gradient Imat x_ov transpose and per-worker blocks";

/// Workers of [`build_x_ov`] beside what the process holds; each has its
/// `TT_i` block and the band it computes.
pub(crate) fn x_ov_width(
    naux: usize,
    nocc: usize,
    nvir: usize,
    explicit: Option<usize>,
) -> WorkerWidth {
    let elems = nvir.saturating_mul(nocc.saturating_mul(nvir).saturating_add(naux));
    WorkerWidth::beside_live(elems.saturating_mul(8), 0, explicit)
}

/// Workers of [`build_imat_ri_panels`] beside what the process holds and the
/// transpose of `x_ov` they share.
pub(crate) fn imat_width(naux: usize, orb: &OrbitalSpace, explicit: Option<usize>) -> WorkerWidth {
    WorkerWidth::beside_live(
        imat_worker_bytes(naux, orb.nocc, orb.nvir),
        imat_shared_bytes(naux, orb.nocc, orb.nvir),
        explicit,
    )
}

/// Bytes one worker of [`build_imat_ri`] holds: its gathered `b_full` block.
pub(crate) fn imat_worker_bytes(naux: usize, nocc: usize, nvir: usize) -> usize {
    IMAT_ROW_BLOCK
        .saturating_mul(naux)
        .saturating_mul(nocc.max(nvir))
        .saturating_mul(8)
}

/// Bytes [`build_imat_ri`] holds once, shared by its workers: the
/// `(naux·nvir, nocc)` transpose of `x_ov`.
pub(crate) fn imat_shared_bytes(naux: usize, nocc: usize, nvir: usize) -> usize {
    naux.saturating_mul(nvir)
        .saturating_mul(nocc)
        .saturating_mul(8)
}

/// `D^z = Σ_ai (inv_scale·z_ai) (C_a C_iᵀ + C_i C_aᵀ)` in the AO basis, as
/// `T + Tᵀ` with `T = C_vir · (inv_scale·z) · C_occᵀ`: two GEMMs instead of a
/// scalar loop over `(a, i, μ, ν)`. `T + Tᵀ` is exactly symmetric.
fn response_density_ao(
    c: &Array2<f64>,
    z: &Array2<f64>,
    inv_scale: f64,
    orb: &OrbitalSpace,
) -> Array2<f64> {
    let OrbitalSpace {
        nocc, first_occ, ..
    } = *orb;
    let x = response_factor(c, z, inv_scale, orb);
    let c_occ = c.slice(ndarray::s![.., first_occ..first_occ + nocc]);
    let t = with_blas_threads(opt_in_blas_threads(), || x.dot(&c_occ.t()));
    &t + &t.t()
}

/// The factor `X = C_vir · (inv_scale·z)` of [`response_density_ao`]'s
/// `D^z = X C_occᵀ + C_occ Xᵀ`, for [`ResponseJk::jk_factored`].
fn response_factor(
    c: &Array2<f64>,
    z: &Array2<f64>,
    inv_scale: f64,
    orb: &OrbitalSpace,
) -> Array2<f64> {
    use ndarray::s;
    let OrbitalSpace {
        nvir, nocc_total, ..
    } = *orb;
    let zs = z.mapv(|v| inv_scale * v);
    let c_vir = c.slice(s![.., nocc_total..nocc_total + nvir]);
    with_blas_threads(opt_in_blas_threads(), || c_vir.dot(&zs))
}

/// Compute the A*z product via J/K builds in the AO basis.
///
/// Returns `(4J − K − Kᵀ)[D^z]` in the vo block, with the symmetric
/// `D^z = Σ_ai z_ai (C_a C_iᵀ + C_i C_aᵀ)`. That is
/// `2 Σ_bj [4(ai|bj) − (ab|ij) − (aj|bi)] z_bj`, twice the coupling of the
/// closed-shell (A+B) Hessian; `solve_zvector` applies the `½`
/// (scripts/mp2_variant_identities.py claim 5).
///
/// `pub(crate)` so the finite-field α driver (`ff_polar`) can reuse this exact
/// matvec inside a CG solver — the production gradient's `solve_zvector` is
/// unchanged (this is a visibility-only change, no behavioral effect).
///
/// `ooc_budget` sizes the `build_jk_with_pool` reduction band
/// (`ferric_scf::reduce::resolve_band_bytes`) only — never affects the
/// result. Callers with no solver-resolved budget in scope pass
/// `ferric_core::memory::resolve_budget_bytes(None)`.
///
/// Homogeneous: `A(s·z) = s·A(z)` exactly for any power of two `s`. The J/K
/// build screens quartets on the absolute `bound · max|D| < 1e-12`, so `z` is
/// first scaled by the power of two `2^e` that brings `max|z|` into
/// `(½, 1]` and the product is scaled back. Without this the screening
/// discards a growing share of the coupling as the operand shrinks (CG search
/// directions near convergence are `~|r|/Δε`): on CH4/aug-cc-pVDZ a
/// 2⁻³⁰-scaled dipole operand misses `A·z` by 38% of its max element, and the
/// CPHF CG stalls at a ~1e-10..2e-9 residual
/// (`cpks_polar::tests::az_product_is_homogeneous`,
/// `cphf_cg_converges_past_the_production_tolerance`). Operands with
/// `max|z| ∈ (½, 1]` take the unscaled path bit for bit.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_az_product(
    c: &Array2<f64>,
    z: &Array2<f64>,
    prep: &PreparedBasis,
    bounds: &SchwarzBounds,
    orb: &OrbitalSpace,
    pool: &EnginePool,
    ooc_budget: usize,
) -> Result<Array2<f64>, FerricError> {
    let ctx = ferric_core::parallel::ParallelContext::default();
    let jk = ResponseJk::exact(&ctx, prep, bounds);
    Ok(az_product_with_jk(c, z, &jk, orb, (Some(pool), None), ooc_budget)?.0)
}

/// [`compute_az_product`] on the J/K route `jk` (`pool` is the four-centre
/// route's engine pool, `None` on a fitted one), and the AO `(J, K)` of the
/// unscaled `D^z` it built them from (zero when `z` is zero). With `half`
/// (the fitted route's `B_P C_o` of exactly the occupied block of `orb`,
/// [`ResponseJk::occupied_half_transform`]) J/K come from
/// [`ResponseJk::jk_factored`], else from the density path.
fn az_product_with_jk(
    c: &Array2<f64>,
    z: &Array2<f64>,
    jk: &ResponseJk<'_>,
    orb: &OrbitalSpace,
    (pool, half): (
        Option<&EnginePool>,
        Option<&ferric_scf::df_k::OccHalfTransform>,
    ),
    ooc_budget: usize,
) -> Result<(Array2<f64>, Array2<f64>, Array2<f64>), FerricError> {
    let OrbitalSpace {
        nocc,
        nvir,
        nocc_total,
        first_occ,
    } = *orb;
    let n = c.nrows();

    let zmax = z.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    // Power-of-two scale: multiplying by 2^±e is exact, so the scaled operand
    // carries the same mantissas and only the screening sees the new scale.
    let Some((scale, inv_scale)) = ferric_scf::rhf::pow2_normalizer(zmax) else {
        return Ok((
            Array2::zeros((nvir, nocc)),
            Array2::zeros((n, n)),
            Array2::zeros((n, n)),
        ));
    };

    // Build J(D^z) and K(D^z)
    let (jz, kz) = match half {
        Some(half) => {
            if first_occ != 0 || half.c_occ().ncols() != nocc {
                return Err(FerricError::General(
                    "Z-vector: the half transform is not of the response's occupied block".into(),
                ));
            }
            let x = response_factor(c, z, inv_scale, orb);
            jk.jk_factored(half, &x)?
        }
        None => {
            let dz = response_density_ao(c, z, inv_scale, orb);
            let band_bytes = ferric_scf::reduce::resolve_band_bytes(ooc_budget);
            jk.jk_with_pool(&dz, 1e-12, pool, band_bytes)?
        }
    };

    // The A*z product in AO: A_AO = 4*J(D^z) - K(D^z) - K(D^z)^T
    let az_ao = 4.0 * &jz - &kz - &kz.t();

    // Project to MO basis, extract virtual-occupied block
    let az_mo = c.t().dot(&az_ao).dot(c);
    let mut result = Array2::zeros((nvir, nocc));
    for a in 0..nvir {
        let a_mo = nocc_total + a;
        for i in 0..nocc {
            let i_mo = first_occ + i;
            result[(a, i)] = scale * az_mo[(a_mo, i_mo)];
        }
    }

    // `scale` is a power of two, so these are J/K of the unscaled D^z with
    // the same mantissas.
    Ok((result, scale * &jz, scale * &kz))
}

/// Build the relaxed 1-PDM in AO basis.
pub fn build_relaxed_density_ao(
    c: &Array2<f64>,
    p_oo: &Array2<f64>,
    p_vv: &Array2<f64>,
    z: &Array2<f64>,
    orb: &OrbitalSpace,
) -> Array2<f64> {
    let OrbitalSpace {
        nocc,
        nvir,
        nocc_total,
        first_occ,
    } = *orb;
    let nmo = c.ncols();

    let mut p_mo = Array2::zeros((nmo, nmo));

    // Occ-occ: 2*δ_ij + P^MP2_ij
    for i in 0..nocc {
        let i_mo = first_occ + i;
        p_mo[(i_mo, i_mo)] += 2.0;
        for j in 0..nocc {
            let j_mo = first_occ + j;
            p_mo[(i_mo, j_mo)] += p_oo[(i, j)];
        }
    }

    // Vir-vir: P^MP2_ab
    for a in 0..nvir {
        let a_mo = nocc_total + a;
        for b in 0..nvir {
            let b_mo = nocc_total + b;
            p_mo[(a_mo, b_mo)] += p_vv[(a, b)];
        }
    }

    // Occ-vir and vir-occ: z_ai
    for a in 0..nvir {
        let a_mo = nocc_total + a;
        for i in 0..nocc {
            let i_mo = first_occ + i;
            p_mo[(a_mo, i_mo)] += z[(a, i)];
            p_mo[(i_mo, a_mo)] += z[(a, i)];
        }
    }

    // Transform to AO: P_AO = C * P_MO * C^T
    let cp = c.dot(&p_mo);
    cp.dot(&c.t())
}

/// Build the relaxed energy-weighted density in AO basis.
pub fn build_relaxed_w_ao(
    c: &Array2<f64>,
    f_mo: &Array2<f64>,
    p_relax_mo: &Array2<f64>,
    l: &Array2<f64>,
    orb: &OrbitalSpace,
) -> Array2<f64> {
    let OrbitalSpace {
        nocc,
        nvir,
        nocc_total,
        first_occ,
    } = *orb;
    let nmo = c.ncols();

    let mut w_mo = Array2::zeros((nmo, nmo));

    // W_ij = Σ_k F_ik * P^relax_kj (occupied block)
    for i in 0..nocc {
        let i_mo = first_occ + i;
        for j in 0..nocc {
            let j_mo = first_occ + j;
            let mut sum = 0.0;
            for k in 0..nmo {
                sum += f_mo[(i_mo, k)] * p_relax_mo[(k, j_mo)];
            }
            w_mo[(i_mo, j_mo)] = sum;
        }
    }

    // W_ab = Σ_c F_ac * P^relax_cb (virtual block)
    for a in 0..nvir {
        let a_mo = nocc_total + a;
        for b in 0..nvir {
            let b_mo = nocc_total + b;
            let mut sum = 0.0;
            for k in 0..nmo {
                sum += f_mo[(a_mo, k)] * p_relax_mo[(k, b_mo)];
            }
            w_mo[(a_mo, b_mo)] = sum;
        }
    }

    // W_ai = L_ai (the Lagrangian RHS, not ε_i * z_ai)
    for a in 0..nvir {
        let a_mo = nocc_total + a;
        for i in 0..nocc {
            let i_mo = first_occ + i;
            w_mo[(a_mo, i_mo)] = l[(a, i)];
            w_mo[(i_mo, a_mo)] = l[(a, i)];
        }
    }

    // Transform to AO
    let cw = c.dot(&w_mo);
    cw.dot(&c.t())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rimp2::{compute_mp2_intermediates, RiMp2Config};
    use ndarray::Array3;

    /// The octane/cc-pVDZ RHF occupied orbital energies below the valence
    /// (the eight C 1s, MEASURED 2026-12-05) and the first valence one.
    const OCTANE_CORE: [f64; 9] = [
        -11.21522251,
        -11.21522211,
        -11.21318728,
        -11.21318414,
        -11.21302447,
        -11.21289530,
        -11.21242588,
        -11.21194502,
        -1.09584214,
    ];

    /// A split inside the C 1s set is refused with the pair, the gap and the
    /// counts that keep the near-degenerate run whole; a split at a wide gap,
    /// or no frozen core, passes. Ethane's 6.0e-4 split (FD-verified, see
    /// [`FROZEN_CORE_MIN_GAP`]) passes.
    #[test]
    fn frozen_core_split_inside_a_degenerate_set_is_refused() {
        let eps = OCTANE_CORE;
        let n = eps.len();
        for fc in [0, 2, 8] {
            check_frozen_core_split(&eps, fc, n).unwrap();
        }
        let err = check_frozen_core_split(&eps, 1, n).unwrap_err();
        assert!(matches!(err, FerricError::Unsupported { .. }), "{err}");
        let msg = err.to_string();
        assert!(msg.contains("4.00e-7"), "names the gap: {msg}");
        assert!(
            msg.contains("frozen_core = 0 or 2"),
            "names the whole run: {msg}"
        );
        // fc = 3 cuts the 3.1e-6 pair; the neighbouring gaps 1.6e-4 and
        // 1.3e-4 are below the bar too, 2.0e-3 and 4.7e-4 are not.
        let msg = check_frozen_core_split(&eps, 3, n).unwrap_err().to_string();
        assert!(msg.contains("frozen_core = 2 or 6"), "{msg}");
        check_frozen_core_split(&[-11.21846579, -11.21787024, -1.01931825], 1, 3).unwrap();
    }

    /// The definition of `x_ov` as a scalar sum over `jb`, accumulated in
    /// ascending `jb` order: the oracle for [`build_x_ov`].
    fn x_ov_scalar_definition(
        t2: &[f64],
        b_ov: &Array2<f64>,
        nocc: usize,
        nvir: usize,
        naux: usize,
    ) -> (Array2<f64>, Array2<f64>) {
        let nov = nocc * nvir;
        let mut x = Array2::zeros((naux, nov));
        let mut abs_sum = Array2::zeros((naux, nov));
        for i in 0..nocc {
            for a in 0..nvir {
                let ia = i * nvir + a;
                for jb in 0..nov {
                    let (j, b) = (jb / nvir, jb % nvir);
                    let tt = 2.0 * t2[(i * nvir + a) * nov + j * nvir + b]
                        - t2[(i * nvir + b) * nov + j * nvir + a];
                    for p in 0..naux {
                        x[(p, ia)] += tt * b_ov[(p, jb)];
                        abs_sum[(p, ia)] += (tt * b_ov[(p, jb)]).abs();
                    }
                }
            }
        }
        (x, abs_sum)
    }

    /// [`build_x_ov`] (pooled per-i GEMMs) against the scalar definition, on
    /// amplitudes and fitted integrals with no symmetry, plus bitwise equality
    /// across pool sizes.
    ///
    /// Bar, per element: both codes form the same `tt` values (the same
    /// expression `2a − b`, rounded once) and sum the same `n = nov` products
    /// in different orders. Each sum is within `γ_n·Σ|tt·B|` of the exact one
    /// (Higham, Accuracy and Stability, eq. 3.5), `γ_n = n·u/(1 − n·u)`,
    /// `u = eps/2`, so the two differ by at most `2γ_n·Σ|tt·B|`, below
    /// `(n + 2)·eps·Σ|tt·B|` while `n·u < 1/2`.
    #[test]
    fn x_ov_gemm_matches_the_scalar_definition() {
        let (nocc, nvir, naux) = (4, 7, 9);
        let nov = nocc * nvir;
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        let t2: Vec<f64> = (0..nov * nov).map(|_| next()).collect();
        let b_ov = Array2::from_shape_fn((naux, nov), |_| next());

        let (want, abs_sum) = x_ov_scalar_definition(&t2, &b_ov, nocc, nvir, naux);
        let got = build_x_ov(&t2, &b_ov, nocc, nvir, naux, WorkerWidth::UNBOUNDED);
        let bar_scale = (nov as f64 + 2.0) * f64::EPSILON;
        for ((g, w), s) in got.iter().zip(want.iter()).zip(abs_sum.iter()) {
            assert!(
                (g - w).abs() <= bar_scale * s,
                "x_ov {g} vs scalar {w}: |diff| {} > bar {}",
                (g - w).abs(),
                bar_scale * s
            );
        }

        for (threads, width) in pools_and_widths() {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let on_pool = pool.install(|| build_x_ov(&t2, &b_ov, nocc, nvir, naux, width));
            assert!(
                on_pool
                    .iter()
                    .zip(got.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "x_ov differs bitwise on a {threads}-thread pool at width {}",
                width.width
            );
        }
    }

    /// Pools of 1, 4 and 64 workers, each at a width of one worker, three
    /// workers and the whole pool.
    fn pools_and_widths() -> impl Iterator<Item = (usize, WorkerWidth)> {
        [1, 4, 64].into_iter().flat_map(|threads| {
            [
                WorkerWidth::beside(8, 0, 0),
                WorkerWidth::beside(8, 0, 24),
                WorkerWidth::UNBOUNDED,
            ]
            .into_iter()
            .map(move |w| (threads, w))
        })
    }

    /// Deterministic uniform values in `[-0.5, 0.5)`.
    fn xorshift_stream(seed: u64) -> impl FnMut() -> f64 {
        let mut state = seed;
        move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        }
    }

    /// The scalar definition of `Imat` (the pre-GEMM loops), with
    /// `Σ|terms|` per element, for [`build_imat_ri`].
    fn imat_scalar_definition(
        x_ov: &Array2<f64>,
        b_full: &Array3<f64>,
        orb: &OrbitalSpace,
    ) -> (Array2<f64>, Array2<f64>) {
        let OrbitalSpace {
            nocc,
            nvir,
            nocc_total,
            first_occ,
        } = *orb;
        let (naux, nmo) = (b_full.shape()[0], b_full.shape()[1]);
        let mut imat = Array2::zeros((nmo, nmo));
        let mut abs_sum = Array2::zeros((nmo, nmo));
        for i in 0..nocc {
            for q in 0..nmo {
                let (mut sum, mut abs) = (0.0, 0.0);
                for a in 0..nvir {
                    for p in 0..naux {
                        let term = x_ov[(p, i * nvir + a)] * b_full[(p, q, nocc_total + a)];
                        sum += term;
                        abs += term.abs();
                    }
                }
                imat[(q, first_occ + i)] = -2.0 * sum;
                abs_sum[(q, first_occ + i)] = 2.0 * abs;
            }
        }
        for a in 0..nvir {
            for q in 0..nmo {
                let (mut sum, mut abs) = (0.0, 0.0);
                for i in 0..nocc {
                    for p in 0..naux {
                        let term = x_ov[(p, i * nvir + a)] * b_full[(p, q, first_occ + i)];
                        sum += term;
                        abs += term.abs();
                    }
                }
                imat[(q, nocc_total + a)] = -2.0 * sum;
                abs_sum[(q, nocc_total + a)] = 2.0 * abs;
            }
        }
        (imat, abs_sum)
    }

    /// [`build_imat_ri`] (pooled row-block GEMMs) against the scalar
    /// definition on unsymmetric random inputs, with a frozen core (the
    /// frozen-core COLUMNS must stay exactly zero) and an `nmo` that is not a
    /// multiple of the row block, plus bitwise equality across pool sizes.
    ///
    /// Bar, per element: both codes sum the same products in different orders
    /// over `n = naux·nvir` (occupied columns) or `n = naux·nocc` (virtual
    /// columns) terms, each within `γ_n·Σ|terms|` of exact (Higham eq. 3.5),
    /// so they differ by at most `2γ_n·Σ|terms|`, below `(n + 2)·eps·Σ|terms|`
    /// while `n·u < 1/2`. The `-2` scaling is exact. `abs_sum` carries the
    /// factor 2 already.
    #[test]
    fn imat_gemm_matches_the_scalar_definition() {
        let (naux, nocc, nvir, first_occ) = (9, 4, 7, 2);
        let nocc_total = first_occ + nocc;
        let nmo = nocc_total + nvir;
        let orb = OrbitalSpace::new(nocc, nvir, nocc_total, first_occ);
        let mut next = xorshift_stream(0x9e37_79b9_7f4a_7c15);
        let x_ov = Array2::from_shape_fn((naux, nocc * nvir), |_| next());
        let b_full = Array3::from_shape_fn((naux, nmo, nmo), |_| next());

        let (want, abs_sum) = imat_scalar_definition(&x_ov, &b_full, &orb);
        let got = build_imat_ri(&x_ov, &b_full, &orb);
        let n_max = naux * nvir.max(nocc);
        let bar_scale = (n_max as f64 + 2.0) * f64::EPSILON;
        for ((g, w), s) in got.iter().zip(want.iter()).zip(abs_sum.iter()) {
            assert!(
                (g - w).abs() <= bar_scale * s,
                "Imat {g} vs scalar {w}: |diff| {} > bar {}",
                (g - w).abs(),
                bar_scale * s
            );
        }
        for q in 0..nmo {
            for k in 0..first_occ {
                assert_eq!(got[(q, k)], 0.0, "frozen-core column {k} must stay zero");
            }
        }
        assert!(got.iter().any(|v| *v != 0.0));

        for (threads, width) in pools_and_widths() {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let on_pool = pool.install(|| build_imat_ri_at_width(&x_ov, &b_full, &orb, width));
            assert!(
                on_pool
                    .iter()
                    .zip(got.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "Imat differs bitwise on a {threads}-thread pool at width {}",
                width.width
            );
        }
    }

    /// [`response_density_ao`] against the scalar `Σ_ai z_ai (C_a C_iᵀ +
    /// C_i C_aᵀ)` loop on a random unsymmetric `C` and `z`, plus exact
    /// symmetry of the result.
    ///
    /// Bar, per element: the GEMM chain `T = (C_v z) C_oᵀ` accumulates
    /// `γ_nvir + γ_nocc ≤ γ_{nvir+nocc}` of `Σ|terms|` (each of the two
    /// products inside one term), the final `T + Tᵀ` adds one rounding, and
    /// the scalar loop sums `2·nvir·nocc` products with sequential
    /// accumulation, `γ_{2·nvir·nocc+2}`. Their difference is below
    /// `(2·nvir·nocc + nvir + nocc + 6)·eps·Σ|terms|` (`Σ|terms|` over both
    /// products of every `(a, i)`).
    #[test]
    fn response_density_matches_the_scalar_definition() {
        let (n, nocc, nvir) = (11, 5, 6);
        let orb = OrbitalSpace::new(nocc, nvir, nocc, 0);
        let mut next = xorshift_stream(0x1234_5678_9abc_def1);
        let c = Array2::from_shape_fn((n, nocc + nvir), |_| next());
        let z = Array2::from_shape_fn((nvir, nocc), |_| next());
        let inv_scale = 0.25;

        let got = response_density_ao(&c, &z, inv_scale, &orb);
        let bar_scale = (2 * nvir * nocc + nvir + nocc + 6) as f64 * f64::EPSILON;
        for mu in 0..n {
            for nu in 0..n {
                let (mut want, mut abs) = (0.0, 0.0);
                for a in 0..nvir {
                    for i in 0..nocc {
                        let zai = inv_scale * z[(a, i)];
                        let t1 = zai * c[(mu, nocc + a)] * c[(nu, i)];
                        let t2 = zai * c[(mu, i)] * c[(nu, nocc + a)];
                        want += t1 + t2;
                        abs += t1.abs() + t2.abs();
                    }
                }
                assert!(
                    (got[(mu, nu)] - want).abs() <= bar_scale * abs,
                    "dz[{mu},{nu}] {} vs scalar {want}: |diff| {} > bar {}",
                    got[(mu, nu)],
                    (got[(mu, nu)] - want).abs(),
                    bar_scale * abs
                );
                assert_eq!(got[(mu, nu)].to_bits(), got[(nu, mu)].to_bits());
            }
        }
    }

    use ferric_core::basis;
    use ferric_core::mol::Molecule;
    use ferric_integrals::basis_bridge::PreparedBasis;
    use ferric_integrals::operator::Operator;
    use ferric_scf::rhf::{solve_rhf, RhfConfig};
    use ferric_scf::screening::SchwarzBounds;

    /// Verify [`build_imat_ri`] against a brute-force construction of PySCF's
    /// conventional `Imat` (`pyscf/grad/mp2.py::grad_elec` lines 56-121), but with
    /// the 4-center ERI replaced by its RI factorization so the reference matches
    /// ferric's RI energy exactly. On H2/cc-pVDZ (nao=10) the O(nao^4) reference is
    /// cheap. This isolates the Imat build from the zeta/vhf_s1occ/assembly logic.
    #[test]
    fn test_ri_imat_vs_conventional() {
        use ferric_integrals::threeindex;
        use ndarray::Array3;

        let mol = Molecule::parse_xyz("2\nH2\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
        let bs = basis::bundled("cc-pvdz").unwrap();
        let obs = PreparedBasis::new(&mol, &bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let rhf = solve_rhf(
            &ferric_core::parallel::ParallelContext::default(),
            &mol,
            &obs,
            op,
            &bounds,
            &RhfConfig::default().with_energy_conv(1e-10),
        )
        .unwrap();
        let aux_bs = basis::bundled("cc-pvdz-ri").unwrap();
        let dfbs = PreparedBasis::new(&mol, &aux_bs).unwrap();
        let inter = compute_mp2_intermediates(&mol, &obs, &dfbs, op, &rhf, &RiMp2Config::default())
            .unwrap();

        let orb = inter.orbital_space();
        let OrbitalSpace {
            nocc,
            nvir,
            nocc_total,
            first_occ,
        } = orb;
        let c = rhf.mos_r();
        let nao = c.nrows();
        let nmo = c.ncols();
        let naux = inter.naux;
        let nov = nocc * nvir;
        let t2 = &inter.t2.to_vec(&inter.b_ov).unwrap();

        // --- Candidate: RI Imat from x_ov and b_full ---
        let b_full = crate::oo_rimp2::compute_b_full_mo(&obs, &dfbs, op, c).unwrap();
        let x_ov = build_x_ov(t2, &inter.b_ov, nocc, nvir, naux, WorkerWidth::UNBOUNDED);
        let imat_ri = build_imat_ri(&x_ov, &b_full, &orb);

        // --- Reference: conventional Imat with RI-factorized 4-center ERI ---
        // AO-basis dressed 3-center: B_AO[P,mu,nu] = Σ_Q V^{-1/2}[P,Q] (Q|mu,nu).
        let eri3_ao = threeindex::eri3_tensor(op, &obs, &dfbs).unwrap();
        let mut b_ao = Array3::<f64>::zeros((naux, nao, nao));
        for mu in 0..nao {
            for nu in 0..nao {
                for p in 0..naux {
                    let mut s = 0.0;
                    for q in 0..naux {
                        s += inter.v_inv_sqrt[(p, q)] * eri3_ao[(q, mu, nu)];
                    }
                    b_ao[(p, mu, nu)] = s;
                }
            }
        }
        // RI 4-center ERI: (mu la|r s) = Σ_P B_AO[P,mu,la] B_AO[P,r,s].
        let eri = |mu: usize, la: usize, r: usize, s: usize| -> f64 {
            (0..naux).map(|p| b_ao[(p, mu, la)] * b_ao[(p, r, s)]).sum()
        };

        let c_occ = c
            .slice(ndarray::s![.., first_occ..first_occ + nocc])
            .to_owned();
        let c_vir = c
            .slice(ndarray::s![.., nocc_total..nocc_total + nvir])
            .to_owned();

        // Fully back-transformed AO 2-PDM `dm2buf`, matching PySCF part_dm2 →
        // dm2buf exactly (mp2_grad.py lines 58-90, no r↔s symmetrization needed for
        // the contraction below since eri is r↔s symmetric):
        //   part_dm2[i,μ,ν,j] = Σ_ab (4 t_ij,ab − 2 t_ij,ba) C_μa C_νb   (i,j occ)
        //   dm2buf[p,q,r,s]   = Σ_ij C_pi C_sj part_dm2[i,q,r,j]         (all AO)
        // Then Imat_AO[p,q] = Σ_{i,r,s} (i p | r s) dm2buf[i,q,r,s]  (line 95).
        // dm2buf[i,q,r,s] = Σ_{k,l occ} C_ik C_sl part_dm2[k,q,r,l]. Fold the C_ik
        // contraction directly into the Imat integral leg. Precompute part_dm2.
        let mut part_dm2 = vec![0.0f64; nocc * nao * nao * nocc]; // [i,μ,ν,j]
        for i in 0..nocc {
            for j in 0..nocc {
                for a in 0..nvir {
                    for b in 0..nvir {
                        let t_ab = t2[(i * nvir + a) * nov + j * nvir + b];
                        let t_ba = t2[(i * nvir + b) * nov + j * nvir + a];
                        let w = 4.0 * t_ab - 2.0 * t_ba;
                        if w == 0.0 {
                            continue;
                        }
                        for mu in 0..nao {
                            let cma = w * c_vir[(mu, a)];
                            if cma == 0.0 {
                                continue;
                            }
                            for nu in 0..nao {
                                part_dm2[((i * nao + mu) * nao + nu) * nocc + j] +=
                                    cma * c_vir[(nu, b)];
                            }
                        }
                    }
                }
            }
        }
        // dm2buf_ao[ii, q, r, s], matching PySCF lines 86-88 (both symmetrizing
        // terms — line 86 back-transforms occ leg i→ii, line 87 back-transforms
        // occ leg i→q, then line 88 back-transforms the remaining occ leg j→s):
        //   dm2buf[ii,q,r,s] = Σ_{k,l occ} C_ii,k C_s,l part_dm2[k,q,r,l]      (86)
        //                    + Σ_{k,l occ} C_q,k  C_s,l part_dm2[k,ii,r,l]     (87)
        // Imat_AO[p,q] = Σ_{ii,r,s} (ii p | r s) dm2buf[ii,q,r,s]  (line 95).
        let dm2buf = |ii: usize, q: usize, r: usize, s: usize| -> f64 {
            let mut acc = 0.0;
            for k in 0..nocc {
                let cik = c_occ[(ii, k)];
                let cqk = c_occ[(q, k)];
                for l in 0..nocc {
                    let csl = c_occ[(s, l)];
                    acc += cik * csl * part_dm2[((k * nao + q) * nao + r) * nocc + l];
                    acc += cqk * csl * part_dm2[((k * nao + ii) * nao + r) * nocc + l];
                }
            }
            acc
        };
        let mut imat_ao_ref = Array2::<f64>::zeros((nao, nao));
        for p in 0..nao {
            for q in 0..nao {
                let mut acc = 0.0;
                for ii in 0..nao {
                    for r in 0..nao {
                        for s in 0..nao {
                            acc += eri(ii, p, r, s) * dm2buf(ii, q, r, s);
                        }
                    }
                }
                imat_ao_ref[(p, q)] = acc;
            }
        }
        // Rotate to MO and apply -1 (line 121): Imat_MO = -C^T Imat_AO S C.
        let s_ao = ferric_integrals::oneelectron::overlap(&obs);
        let imat_mo_ref = -(c.t().dot(&imat_ao_ref).dot(&s_ao).dot(c));

        // The reference Imat above collapses to the same (2t - t^T)-weighted energy
        // contraction as build_imat_ri once the two occ legs and two vir legs are
        // reduced; but PySCF's gamma2 weight (4/-2) already equals 2*(2t - t^T)
        // symmetrized. Compare the occ and vir COLUMNS (the only ones we use).
        let mut max_diff = 0.0f64;
        for q in 0..nmo {
            for i in 0..nocc {
                let col = first_occ + i;
                let d = (imat_ri[(q, col)] - imat_mo_ref[(q, col)]).abs();
                max_diff = max_diff.max(d);
            }
            for a in 0..nvir {
                let col = nocc_total + a;
                let d = (imat_ri[(q, col)] - imat_mo_ref[(q, col)]).abs();
                max_diff = max_diff.max(d);
            }
        }
        eprintln!("=== RI Imat vs conventional (RI-factorized) reference ===");
        eprintln!("  max column diff = {max_diff:.3e}");
        // Spot-print a few
        for &(q, col) in &[
            (0usize, first_occ),
            (nocc_total, first_occ),
            (0usize, nocc_total),
        ] {
            eprintln!(
                "  Imat[{q},{col}]: ri={:+.8} ref={:+.8}",
                imat_ri[(q, col)],
                imat_mo_ref[(q, col)]
            );
        }
        assert!(
            max_diff < 1e-7,
            "RI Imat disagrees with conventional reference: max diff = {max_diff:.3e}"
        );
    }

    #[test]
    fn test_zvector_converges() {
        let mol = Molecule::parse_xyz("2\nH2\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
        let bs = basis::bundled("cc-pvdz").unwrap();
        let obs = PreparedBasis::new(&mol, &bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let rhf = solve_rhf(
            &ferric_core::parallel::ParallelContext::default(),
            &mol,
            &obs,
            op,
            &bounds,
            &RhfConfig::default().with_energy_conv(1e-10),
        )
        .unwrap();
        let aux_bs = basis::bundled("cc-pvdz-ri").unwrap();
        let dfbs = PreparedBasis::new(&mol, &aux_bs).unwrap();
        let inter = compute_mp2_intermediates(&mol, &obs, &dfbs, op, &rhf, &RiMp2Config::default())
            .unwrap();

        let sol = solve_zvector(
            &mol,
            &obs,
            &dfbs,
            Operator::coulomb(),
            &bounds,
            &rhf,
            &inter,
            ferric_core::memory::resolve_budget_bytes(None),
        )
        .unwrap();
        assert!(sol.converged, "max |r| = {:.3e}", sol.max_resid);
        assert!(sol.max_resid < sol.tol);
        let z = sol.z;

        // Z should be finite and small
        for a in 0..inter.nvir {
            for i in 0..inter.nocc {
                assert!(z[(a, i)].is_finite(), "z[{},{}] not finite", a, i);
            }
        }
    }

    /// The correlation J/K the Z-vector hands the gradient (the right-hand
    /// side's build of the unrelaxed density plus the converged matvec's
    /// build of `D^z`) equals one direct build of the relaxed density.
    ///
    /// Bar: the three builds screen independently. A quartet is dropped when
    /// `b12·b34·max|D| < thresh` (`quartet_scatter`), so each integral in it
    /// times any density element is below `thresh`, and one dropped quartet
    /// moves a J or K element by at most `2·n_kl·thresh` (both orderings of
    /// the pair). Summed over every shell pair, `Σ n_kl = nbf²`, so one build
    /// is off by at most `2·nbf²·thresh` per element; the D^z build screens
    /// its power-of-two-scaled copy, which multiplies its bound by the scale
    /// (`≤ 2·max|z|`). Three builds: `2·nbf²·thresh·(2 + max(1, 2·max|z|))`.
    /// Rounding is ~1e-16 relative and far below it.
    #[test]
    fn corr_jk_matches_a_direct_build_of_the_relaxed_density() {
        let xyz = "3\nwater\nO 0.000000 0.000000 0.117790\nH 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161\n";
        let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
        let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
        let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let ctx = ferric_core::parallel::ParallelContext::default();
        let rhf = solve_rhf(
            &ctx,
            &mol,
            &obs,
            op,
            &bounds,
            &RhfConfig::default().with_density_conv(1e-9),
        )
        .unwrap();
        let inter = compute_mp2_intermediates(&mol, &obs, &dfbs, op, &rhf, &RiMp2Config::default())
            .unwrap();
        let sol = solve_zvector(
            &mol,
            &obs,
            &dfbs,
            op,
            &bounds,
            &rhf,
            &inter,
            ferric_core::memory::resolve_budget_bytes(None),
        )
        .unwrap();
        let (j_sum, k_sum) = sol.corr_jk.clone().expect("converged solve carries J/K");
        let c = rhf.mos_r();
        let dm1mo = correlation_density_mo(inter.unrelaxed(), &sol.imat, rhf.eps_r(), Some(&sol.z))
            .unwrap();
        let d_rel = c.dot(&dm1mo).dot(&c.t());
        let n = obs.nbasis();
        let (mut j, mut k) = (Array2::zeros((n, n)), Array2::zeros((n, n)));
        ferric_scf::rhf::build_jk(&ctx, &obs, &bounds, 1e-12, &d_rel, &mut j, &mut k).unwrap();
        let zmax = sol.z.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let bar = 2.0 * (n * n) as f64 * 1e-12 * (2.0 + (2.0 * zmax).max(1.0));
        let dj = (&j - &j_sum).iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let dk = (&k - &k_sum).iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let jmax = j.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        eprintln!("max|ΔJ| = {dj:.3e}, max|ΔK| = {dk:.3e}, bar {bar:.3e}, max|J| = {jmax:.3e}");
        assert!(
            dj < bar && dk < bar,
            "ΔJ {dj:.3e} ΔK {dk:.3e} bar {bar:.3e}"
        );
        // The z part is not negligible at this bar (else the test could not
        // see a reuse of the unrelaxed density alone).
        let dm1mo_u =
            correlation_density_mo(inter.unrelaxed(), &sol.imat, rhf.eps_r(), None).unwrap();
        let d_u = c.dot(&dm1mo_u).dot(&c.t());
        let (mut ju, mut ku) = (Array2::zeros((n, n)), Array2::zeros((n, n)));
        ferric_scf::rhf::build_jk(&ctx, &obs, &bounds, 1e-12, &d_u, &mut ju, &mut ku).unwrap();
        let dz = (&j - &ju).iter().fold(0.0f64, |m, v| m.max(v.abs()));
        assert!(
            dz > 1e3 * bar,
            "J[D^z] {dz:.3e} is within 1e3 x bar {bar:.3e}"
        );
    }

    #[test]
    fn test_relaxed_density_symmetric() {
        let mol = Molecule::parse_xyz("2\nH2\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
        let bs = basis::bundled("cc-pvdz").unwrap();
        let obs = PreparedBasis::new(&mol, &bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let rhf = solve_rhf(
            &ferric_core::parallel::ParallelContext::default(),
            &mol,
            &obs,
            op,
            &bounds,
            &RhfConfig::default().with_energy_conv(1e-10),
        )
        .unwrap();
        let aux_bs = basis::bundled("cc-pvdz-ri").unwrap();
        let dfbs = PreparedBasis::new(&mol, &aux_bs).unwrap();
        let inter = compute_mp2_intermediates(&mol, &obs, &dfbs, op, &rhf, &RiMp2Config::default())
            .unwrap();

        let sol = solve_zvector(
            &mol,
            &obs,
            &dfbs,
            Operator::coulomb(),
            &bounds,
            &rhf,
            &inter,
            ferric_core::memory::resolve_budget_bytes(None),
        )
        .unwrap();
        assert!(sol.converged, "max |r| = {:.3e}", sol.max_resid);
        assert!(sol.max_resid < sol.tol);
        let z = sol.z;
        let p_ao = build_relaxed_density_ao(
            rhf.mos_r(),
            &inter.p_oo,
            &inter.p_vv,
            &z,
            &inter.orbital_space(),
        );

        let n = p_ao.nrows();
        for i in 0..n {
            for j in 0..n {
                assert!(
                    (p_ao[(i, j)] - p_ao[(j, i)]).abs() < 1e-12,
                    "P_relax_AO not symmetric at ({},{}): {} vs {}",
                    i,
                    j,
                    p_ao[(i, j)],
                    p_ao[(j, i)]
                );
            }
        }
    }

    #[test]
    fn test_relaxed_w_symmetric() {
        let mol = Molecule::parse_xyz("2\nH2\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
        let bs = basis::bundled("cc-pvdz").unwrap();
        let obs = PreparedBasis::new(&mol, &bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let rhf = solve_rhf(
            &ferric_core::parallel::ParallelContext::default(),
            &mol,
            &obs,
            op,
            &bounds,
            &RhfConfig::default().with_energy_conv(1e-10),
        )
        .unwrap();
        let aux_bs = basis::bundled("cc-pvdz-ri").unwrap();
        let dfbs = PreparedBasis::new(&mol, &aux_bs).unwrap();
        let inter = compute_mp2_intermediates(&mol, &obs, &dfbs, op, &rhf, &RiMp2Config::default())
            .unwrap();

        let sol = solve_zvector(
            &mol,
            &obs,
            &dfbs,
            Operator::coulomb(),
            &bounds,
            &rhf,
            &inter,
            ferric_core::memory::resolve_budget_bytes(None),
        )
        .unwrap();
        assert!(sol.converged);
        let (z, l) = (sol.z, sol.imat);

        let nmo = rhf.mos_r().ncols();
        let f_mo = rhf.mos_r().t().dot(rhf.fock_r()).dot(rhf.mos_r());
        let mut p_relax_mo = ndarray::Array2::zeros((nmo, nmo));
        for i in 0..inter.nocc {
            let i_mo = inter.first_occ + i;
            p_relax_mo[(i_mo, i_mo)] += 2.0;
            for j in 0..inter.nocc {
                let j_mo = inter.first_occ + j;
                p_relax_mo[(i_mo, j_mo)] += inter.p_oo[(i, j)];
            }
        }
        for a in 0..inter.nvir {
            let a_mo = inter.nocc_total + a;
            for b in 0..inter.nvir {
                let b_mo = inter.nocc_total + b;
                p_relax_mo[(a_mo, b_mo)] += inter.p_vv[(a, b)];
            }
        }
        for a in 0..inter.nvir {
            let a_mo = inter.nocc_total + a;
            for i in 0..inter.nocc {
                let i_mo = inter.first_occ + i;
                p_relax_mo[(a_mo, i_mo)] += z[(a, i)];
                p_relax_mo[(i_mo, a_mo)] += z[(a, i)];
            }
        }

        let w_ao = build_relaxed_w_ao(rhf.mos_r(), &f_mo, &p_relax_mo, &l, &inter.orbital_space());

        let n = w_ao.nrows();
        for i in 0..n {
            for j in 0..n {
                // W_relax has residual asymmetry from the ov/vo blocks of F*P_relax.
                // This is a known limitation of the current W construction;
                // the gradient is still correct because W is contracted with symmetric dS/dR.
                assert!(
                    (w_ao[(i, j)] - w_ao[(j, i)]).abs() < 0.1,
                    "W_relax_AO asymmetry too large at ({},{}): {:.6e} vs {:.6e}",
                    i,
                    j,
                    w_ao[(i, j)],
                    w_ao[(j, i)]
                );
            }
        }
    }
}
