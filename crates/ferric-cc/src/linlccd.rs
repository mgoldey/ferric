//! Linearized ladder coupled cluster doubles — LinLCCD and its hole–hole
//! approximation LinLCCD(hh).
//!
//! Method: Carter-Fenk, *J. Phys. Chem. A* **2025**, 129, 7251–7260
//! (doi:10.1021/acs.jpca.5c03203, `papers/linccd.pdf`).
//!
//! LinCCD (the paper's eq. 5) truncates coupled cluster at first order in `T̂₂`. It
//! diverges in small-gap systems. The paper's diagnosis is that the culprit is the
//! **exchange** part of the ring and crossed-ring contractions, not small denominators
//! per se. Removing ring/crossed-ring terms entirely leaves only driver + ladder
//! diagrams:
//!
//! ```text
//! LinLCCD (eq. 7):
//!   0 = <ij||ab> + (f_ac δ_bd + δ_ac f_bd) t_ij^cd
//!                - (f_ik δ_jl + δ_ik f_jl) t_kl^ab
//!                + ½ v_ij^kl t_kl^ab        (hh ladder)
//!                + ½ v_cd^ab t_ij^cd        (pp ladder)
//! ```
//!
//! Dropping the pp ladder — the O(n_o²n_v⁴) term responsible for CCD's O(N⁶) cost —
//! gives LinLCCD(hh) (eq. 14), which scales as **O(n_o⁴n_v²)**:
//!
//! ```text
//!   (f_ac δ_bd + δ_ac f_bd) t_ij^cd
//!     − (f_ik δ_jl + δ_ik f_jl + ½ v_ij^kl) t_kl^ab = −<ij||ab>
//! ```
//!
//! In a canonical basis the Fock terms collapse to the MP2 denominator, so this is
//! solved by Jacobi iteration + DIIS exactly as CCD is. The paper's eq. 15 recasts it as
//! `(ε_a + ε_b − η̃_ij) t̃_ij^ab = −ṽ_ij^ab`, showing *why* it is regular: the hh ladder
//! widens the effective gap in an **amplitude-independent** way. That dressed form is
//! interpretive; like the paper's own implementation we solve the equations
//! self-consistently in the spin-orbital solvers; the closed-shell solver
//! diagonalizes the n_o²×n_o² hh super-Fock matrix ([`crate::linlccd_hh_direct`]).
//!
//! LinLCCD(hh) is size-consistent, size-extensive, and orbital-invariant.
//!
//! Relative to [`crate::ccd::ccd_spinorbital`], this module builds strictly fewer
//! integral blocks: the `(2n_v)⁴` VVVV tensor that dominates its memory is never formed for
//! [`crate::linlccd::LadderVariant::Hh`], nor is OVVO.
//! `book/src/16-coupled-cluster/05-linlccd.md#linlccd-equations` derives the
//! working equations and the integral blocks each variant builds.

use super::{CcConfig, CcResult};
use ferric_core::memory::plan::{Lifetime, MemoryPlan};
use ferric_core::mol::Molecule;
use ferric_core::orbitals::active_vir;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mp2::mo_transform::{plan_ao_tensor, DressedRi};
use ferric_mp2::spinorbital::{asym_oovv, asym_same, ri_bs};
use ferric_scf::PreparedAux;
use ferric_scf::ScfResult;
use ferric_tensors::{einsum, Axis, Tensor};
use ndarray::{ArrayD, IxDyn};

/// Which ladder diagrams to retain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LadderVariant {
    /// Driver terms only — no ladder contractions at all.
    ///
    /// These *are* the MP2 amplitude equations (paper eqs. 17–18), so this variant
    /// reproduces RI-MP2 exactly. It exists to isolate the ladder contractions during
    /// validation: it pins the integrals, denominators, and energy expression against
    /// already-validated RI-MP2, leaving a ladder error as the only remaining suspect.
    DriversOnly,
    /// Hole–hole ladder only — **LinLCCD(hh)**, eq. 14. O(n_o⁴n_v²).
    ///
    /// Never forms the VVVV block.
    Hh,
    /// Both hole–hole and particle–particle ladders — full **LinLCCD**, eq. 7.
    ///
    /// Restores the O(n_o²n_v⁴) pp ladder and the `(2n_v)⁴` VVVV block, so it carries
    /// CCD-like memory cost. Not exact for two-electron systems: it drops the ring
    /// terms, and on H2/cc-pVDZ it recovers about half of the CCD correlation energy
    /// (`scripts/validation/gen_linlccd.py`).
    Full,
}

impl LadderVariant {
    /// The accepted spellings, in the order error messages list them.
    pub const SPELLINGS: &'static [&'static str] = &["hh", "drivers-only", "full"];

    /// Strict parse shared by the CLI (`[mp2] linlccd_variant`) and the
    /// Python bindings (`variant=`): `"hh"`, `"drivers-only"`, `"full"`.
    /// Anything else is an error naming the accepted spellings, never a
    /// silent default.
    pub fn parse_config_str(s: &str) -> Result<Self, FerricError> {
        match s {
            "hh" => Ok(LadderVariant::Hh),
            "drivers-only" => Ok(LadderVariant::DriversOnly),
            "full" => Ok(LadderVariant::Full),
            other => Err(FerricError::General(format!(
                "LinLCCD variant {other:?} is not recognised; expected one of {}",
                Self::SPELLINGS
                    .iter()
                    .map(|v| format!("'{v}'"))
                    .collect::<Vec<_>>()
                    .join(", ")
            ))),
        }
    }

    /// The spelling [`LadderVariant::parse_config_str`] accepts for `self`.
    pub fn as_str(self) -> &'static str {
        match self {
            LadderVariant::Hh => "hh",
            LadderVariant::DriversOnly => "drivers-only",
            LadderVariant::Full => "full",
        }
    }

    pub(crate) fn needs_vvvv(self) -> bool {
        matches!(self, LadderVariant::Full)
    }
    pub(crate) fn needs_oooo(self) -> bool {
        matches!(self, LadderVariant::Hh | LadderVariant::Full)
    }
}

/// Which integrals and formulation a closed-shell LinLCCD runs on
/// (`[mp2] linlccd_integrals`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LinLccdIntegrals {
    /// Closed-shell spin-adapted RI ([`linlccd`],
    /// [`crate::linlccd_closed_shell`]): the default.
    #[default]
    Ri,
    /// Exact four-centre integrals in spin orbitals
    /// ([`crate::linlccd_exact::linlccd_exact`]): the reference route for
    /// measuring the RI error, reference-sized systems only.
    Exact,
}

impl LinLccdIntegrals {
    /// The accepted spellings, in the order error messages list them.
    pub const SPELLINGS: &'static [&'static str] = &["ri", "exact"];

    /// Strict parse of `[mp2] linlccd_integrals`: `"ri"` or `"exact"`;
    /// anything else is an error naming the accepted spellings.
    pub fn parse_config_str(s: &str) -> Result<Self, FerricError> {
        match s {
            "ri" => Ok(Self::Ri),
            "exact" => Ok(Self::Exact),
            other => Err(FerricError::General(format!(
                "LinLCCD integrals {other:?} are not recognised; expected one of {}",
                Self::SPELLINGS
                    .iter()
                    .map(|v| format!("'{v}'"))
                    .collect::<Vec<_>>()
                    .join(", ")
            ))),
        }
    }

    /// The spelling [`LinLccdIntegrals::parse_config_str`] accepts for `self`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ri => "ri",
            Self::Exact => "exact",
        }
    }
}

/// The dimensions every LinLCCD memory plan is a pure function of, so the
/// plans are reachable at production shapes without an SCF (the CLI
/// preflight, the S22-sized plan tests).
#[derive(Debug, Clone, Copy)]
pub struct LinLccdShape {
    /// Spatial active occupied orbitals (after freezing).
    pub no: usize,
    /// Spatial virtual orbitals.
    pub nv: usize,
    /// AO basis functions.
    pub nbas: usize,
    /// Auxiliary (density-fitting) basis functions.
    pub naux: usize,
    /// Requested DIIS subspace depth (`CcConfig::diis_subspace`).
    pub diis_subspace: usize,
}

/// [`linlccd`] on the system `aux` was prepared on (see [`PreparedAux`]):
/// `rhf` is checked against that system first
/// ([`PreparedAux::check_reference`]).
/// The reference must be a closed-shell restricted (RHF / RKS) result
/// ([`PreparedAux::check_restricted_reference`]).
pub fn linlccd_on(
    aux: &PreparedAux<'_>,
    rhf: &ScfResult,
    cfg: &CcConfig,
    variant: LadderVariant,
) -> Result<CcResult, FerricError> {
    let sys = aux.system();
    aux.check_restricted_reference(rhf)?;
    linlccd(
        sys.mol(),
        sys.basis(),
        aux.basis(),
        sys.op(),
        rhf,
        cfg,
        variant,
    )
}

/// Solve the linearized ladder CCD amplitude equations: closed-shell,
/// spin-adapted, RI ([`crate::linlccd_closed_shell`]).
///
/// `op` selects the two-electron operator, so the Coulomb-attenuated variant required by
/// the ωB97X-L-V double hybrid is a parameter rather than a separate code path: pass
/// [`Operator::erfc`] for short-range-only correlation.
///
/// Closed-shell RHF reference only; an unrestricted reference is an error.
/// The open-shell (UHF, or semicanonicalized ROHF) solver is
/// [`crate::linlccd_u::u_linlccd`]. `CcResult::t2` holds the spatial
/// amplitudes `T_ij^ab = t_{iα jβ}^{aα bβ}` at `[i,j,a,b]`, and
/// `CcResult::ladder_route` the pp route `Full` took.
pub fn linlccd(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    cfg: &CcConfig,
    variant: LadderVariant,
) -> Result<CcResult, FerricError> {
    crate::linlccd_closed_shell::cs_linlccd(mol, obs, dfbs, op, rhf, cfg, variant)
}

/// The memory plan of [`linlccd_spin_orbital`] at `shape`.
///
/// The VVVV/OOOO conditioning is DELIBERATE: for Hh/DriversOnly those blocks
/// are never built, and guarding on a tensor we do not allocate would reject
/// systems this route runs comfortably. `eri3_ao` (`naux·nbas²`) is live
/// across every MO-block build (it lives inside the `DressedRi`) and is
/// TRANSIENT (dead before the amplitude loop's peak); the MO blocks and
/// amplitudes are resident.
pub fn so_linlccd_memory_plan(
    shape: LinLccdShape,
    variant: LadderVariant,
    budget_bytes: usize,
) -> MemoryPlan {
    let LinLccdShape {
        no,
        nv,
        nbas,
        naux,
        diis_subspace,
    } = shape;
    let (no2, nv2) = (2 * no, 2 * nv);
    let oovv_elems = no2.saturating_pow(2).saturating_mul(nv2.saturating_pow(2));
    let mut plan = MemoryPlan::with_budget_bytes(
        budget_bytes,
        format!("LinLCCD {variant:?} (no={no}, nv={nv} spatial)"),
    );
    plan.reserve(
        ferric_mp2::mo_transform::AO_TENSOR_LABEL,
        naux.saturating_mul(nbas).saturating_mul(nbas),
        Lifetime::Transient,
    );
    plan.reserve(
        "b_ov dressed RI block",
        naux.saturating_mul(no).saturating_mul(nv),
        Lifetime::Resident,
    );
    plan.reserve(
        "v_oovv <ij||ab> + oovv_t clone",
        oovv_elems.saturating_mul(2),
        Lifetime::Resident,
    );
    // `d`, `t`, the per-iteration `t.clone()`, `r` (seeded from a
    // `v_oovv.clone()`) and one `einsum!` output are the same shape and
    // co-resident inside the loop.
    plan.reserve(
        "d denominator + t/r/x amplitude working set (x5)",
        oovv_elems.saturating_mul(5),
        Lifetime::Resident,
    );
    if variant.needs_oooo() {
        plan.reserve(
            "b_oo dressed RI block",
            naux.saturating_mul(no).saturating_mul(no),
            Lifetime::Resident,
        );
        plan.reserve("v_oooo <ij||kl>", no2.saturating_pow(4), Lifetime::Resident);
        plan.reserve(
            "g_ijkl einsum! intermediate",
            no2.saturating_pow(4),
            Lifetime::Transient,
        );
    }
    if variant.needs_vvvv() {
        plan.reserve(
            "b_vv dressed RI block",
            naux.saturating_mul(nv).saturating_mul(nv),
            Lifetime::Resident,
        );
        plan.reserve("v_vvvv <ab||cd>", nv2.saturating_pow(4), Lifetime::Resident);
        plan.reserve(
            "g_abcd einsum! intermediate",
            nv2.saturating_pow(4),
            Lifetime::Transient,
        );
    }
    // The DIIS ring: `Diis::step` copies BOTH arguments into SEPARATE
    // histories every call, each one full amplitude tensor, so the steady
    // state holds 2 x diis_subspace copies. Reserved before check(): the ring
    // is filled by the loop, after the gate.
    plan.reserve(
        crate::DIIS_LABEL,
        crate::diis_history_elems(oovv_elems, diis_subspace),
        Lifetime::Resident,
    );
    plan
}

/// LinLCCD in SPIN ORBITALS from the same RI integrals as [`linlccd`]: the
/// default before the closed-shell route, kept as the oracle that route is
/// tested against (same integrals, so the two agree to the solver
/// tolerance, not the RI floor). `(2n_o)²(2n_v)²` amplitudes and
/// antisymmetrized blocks, and `(2n_v)⁴` VVVV for `Full`: reference-sized
/// systems only. `CcResult::t2` is spin-orbital (even = α, odd = β).
pub fn linlccd_spin_orbital(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    cfg: &CcConfig,
    variant: LadderVariant,
) -> Result<CcResult, FerricError> {
    crate::helpers::require_converged_reference(rhf)?;
    ferric_scf::occupations::check_perturbative_reference(mol, rhf, cfg.frozen_core, "LinLCCD")?;
    let nbas = obs.nbasis();
    let nocc_total = mol.nelec() as usize / 2;
    let no = ferric_mp2::rimp2::active_occ(nocc_total, cfg.frozen_core)?;
    let first_occ = cfg.frozen_core;
    // Retained MOs only: a lindep-padded virtual column is all zeros, and
    // would only enlarge the amplitudes and ladder blocks.
    let rhf = &*rhf.retained()?;
    let nv = active_vir(rhf.mos_r(), nocc_total)?;
    let shape = LinLccdShape {
        no,
        nv,
        nbas,
        naux: dfbs.nbasis(),
        diis_subspace: cfg.diis_subspace,
    };
    // HARD commit against the global pool (dense tensors, no streaming
    // fallback); `_charge` is held to the end, where those tensors die.
    let mut plan = so_linlccd_memory_plan(
        shape,
        variant,
        ferric_core::memory::resolve_budget_bytes(cfg.memory_budget_bytes),
    );
    if let Some(pool) = ferric_core::memory::pool::global() {
        plan = plan.with_pool(&pool);
    }
    let ao = plan_ao_tensor(&mut plan, shape.naux, shape.nbas)?;
    let diis = crate::plan_diis(
        &mut plan,
        crate::DIIS_LABEL,
        (2 * no).pow(2) * (2 * nv).pow(2),
        cfg.diis_subspace,
    )?;
    let _charge = plan.commit()?;

    let eps = rhf.eps_r();
    let c = rhf.mos_r();
    let c_occ = c
        .slice(ndarray::s![.., first_occ..first_occ + no])
        .to_owned();
    let c_vir = c.slice(ndarray::s![.., nocc_total..]).to_owned();

    // V^{-1/2} metric and AO 3-center integrals under the requested operator.
    // Every block the variant reads, in one pass over the AO tensor.
    let ri = DressedRi::with_tier(op, obs, dfbs, ao)?;
    let mut specs = vec![(&c_occ, &c_vir, Axis::O, Axis::V)];
    if variant.needs_oooo() {
        specs.push((&c_occ, &c_occ, Axis::O, Axis::O));
    }
    if variant.needs_vvvv() {
        specs.push((&c_vir, &c_vir, Axis::V, Axis::V));
    }
    let mut b = ri_bs(&ri, &specs)?.into_iter();
    drop(ri);
    let b_ov = b.next().expect("b_ov was requested");
    let v_oovv = {
        let g_iajb: ArrayD<f64> = einsum!("Pia,Pjb->iajb", &b_ov, &b_ov);
        asym_oovv(&g_iajb, no, nv)
    };
    drop(b_ov);
    let oooo = variant.needs_oooo().then(|| {
        let b_oo = b.next().expect("b_oo was requested");
        let g_ijkl: ArrayD<f64> = einsum!("Pij,Pkl->ijkl", &b_oo, &b_oo);
        Tensor::new(asym_same(&g_ijkl, no), [Axis::O, Axis::O, Axis::O, Axis::O])
    });
    let vvvv = variant.needs_vvvv().then(|| {
        let b_vv = b.next().expect("b_vv was requested");
        let g_abcd: ArrayD<f64> = einsum!("Pab,Pcd->abcd", &b_vv, &b_vv);
        Tensor::new(asym_same(&g_abcd, nv), [Axis::V, Axis::V, Axis::V, Axis::V])
    });
    ferric_core::memory::warn_if_rss_over("LinLCCD MO blocks built", plan.budget_bytes(), 1.1);

    let eo: Vec<f64> = (first_occ..first_occ + no).map(|i| eps[i]).collect();
    let ev: Vec<f64> = (nocc_total..nocc_total + nv).map(|a| eps[a]).collect();
    solve_spin_orbital(
        SoBlocks { v_oovv, oooo, vvvv },
        &eo,
        &ev,
        cfg,
        diis,
        &format!("LinLCCD {variant:?}"),
    )
}

/// The antisymmetrized spin-orbital blocks a spin-orbital LinLCCD solve
/// reads: `<ij||ab>`, and `<ij||kl>` / `<ab||cd>` when the variant has the
/// hh / pp ladder.
pub(crate) struct SoBlocks {
    pub(crate) v_oovv: ArrayD<f64>,
    pub(crate) oooo: Option<Tensor<4>>,
    pub(crate) vvvv: Option<Tensor<4>>,
}

/// The spin-orbital LinLCCD amplitude loop shared by the RI
/// ([`linlccd_spin_orbital`]) and exact-integral
/// ([`crate::linlccd_exact::linlccd_exact`]) routes: only the provenance of
/// the blocks differs. `eo_spatial` / `ev_spatial` are the active occupied /
/// virtual orbital energies (expanded here, even = α, odd = β); `diis` is
/// the history the driver's plan placed ([`crate::plan_diis`]); `what`
/// names the route in the non-convergence error.
pub(crate) fn solve_spin_orbital(
    blocks: SoBlocks,
    eo_spatial: &[f64],
    ev_spatial: &[f64],
    cfg: &CcConfig,
    mut diis: ferric_solve::diis::Diis,
    what: &str,
) -> Result<CcResult, FerricError> {
    let SoBlocks { v_oovv, oooo, vvvv } = blocks;
    let (no2, nv2) = (2 * eo_spatial.len(), 2 * ev_spatial.len());
    let oovv_t = Tensor::new(v_oovv.clone(), [Axis::O, Axis::O, Axis::V, Axis::V]);
    let eo: Vec<f64> = (0..no2).map(|p| eo_spatial[p / 2]).collect();
    let ev: Vec<f64> = (0..nv2).map(|p| ev_spatial[p / 2]).collect();
    let mut d = ArrayD::zeros(IxDyn(&[no2, no2, nv2, nv2]));
    for i in 0..no2 {
        for j in 0..no2 {
            for a in 0..nv2 {
                for b in 0..nv2 {
                    d[[i, j, a, b]] = eo[i] + eo[j] - ev[a] - ev[b];
                }
            }
        }
    }

    // MP2 guess: t = <ij||ab> / D. For DriversOnly this is already the exact answer.
    let mut t = &v_oovv / &d;
    let dim = no2 * nv2;

    let mut e_old = 0.0;
    for iter in 0..cfg.max_iter {
        let t_t = Tensor::new(t.clone(), [Axis::O, Axis::O, Axis::V, Axis::V]);

        // Energy: E = 0.25 <ij||ab> t_ijab  (paper eq. 6).
        let e_corr: f64 = 0.25 * einsum!("ijab,ijab->", &oovv_t, &t_t);
        if iter > 0 && (e_corr - e_old).abs() < cfg.energy_conv {
            let t2 = t.clone().into_dimensionality::<ndarray::Ix4>().unwrap();
            return Ok(CcResult {
                correlation_energy: e_corr,
                t1: None,
                t2,
                ladder_route: None,
            });
        }
        e_old = e_corr;

        // --- Residual R[i,j,a,b] ---
        // Sign/factor conventions inherited verbatim from the validated CCD residual
        // (ccd.rs) so that LinLCCD is strictly CCD-minus-terms.
        let mut r = v_oovv.clone();

        // hh ladder: 0.5 <kl||ij> t_klab
        if let Some(oooo) = &oooo {
            let x: ArrayD<f64> = einsum!("klij,klab->ijab", oooo, &t_t);
            r = r + 0.5 * x;
        }
        // pp ladder: 0.5 <ab||cd> t_ijcd   (Full only)
        if let Some(vvvv) = &vvvv {
            let x: ArrayD<f64> = einsum!("ijcd,abcd->ijab", &t_t, vvvv);
            r = r + 0.5 * x;
        }

        // Jacobi update; the increment is the DIIS error vector.
        let t_new = &r / &d;
        let err = &t_new - &t;
        let t_flat = t_new
            .view()
            .into_shape_with_order((dim, dim))
            .unwrap()
            .to_owned();
        let err_flat = err
            .view()
            .into_shape_with_order((dim, dim))
            .unwrap()
            .to_owned();
        t = diis
            .try_step(&t_flat, &err_flat)?
            .into_shape_with_order(IxDyn(&[no2, no2, nv2, nv2]))
            .unwrap();
    }

    Err(FerricError::Convergence(format!(
        "{what} did not converge in {} iterations",
        cfg.max_iter
    )))
}
