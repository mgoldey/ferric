//! EE-EOM-CCSD singlet excitation energies on a closed-shell RHF reference.
//!
//! The right eigenproblem `(H̄ − E_CC) R = ω R` with `H̄ = e^{−T} H e^{T}`
//! from converged spin-adapted CCSD amplitudes ([`crate::ccsd_closed_shell`]),
//! on the singlet singles+doubles space, solved by the non-symmetric block
//! Davidson of [`ferric_solve::davidson_nonsymmetric`].
//!
//! # Space and vector
//!
//! A singlet `R` is `r1[i,a]` and `r2[i,j,a,b]` over spatial active
//! orbitals with `r2[i,j,a,b] = r2[j,i,b,a]` (the αβ doubles amplitude; the
//! same-spin block is `r2 − r2ᵀ_{ab}`). The Davidson vector packs `r1` and
//! the lower triangle of the symmetric `(ia, jb)` matrix of `r2`, the layout
//! of PySCF's `eom_rccsd.EOMEESinglet`. The doubles part of the product is
//! symmetric by construction, so the packed operator is the restriction of
//! `H̄ − E_CC` to the singlet space.
//!
//! # Product
//!
//! `σ = (H̄ − E_CC) R` is assembled from the spin-adapted EE intermediates of
//! PySCF `cc/eom_rccsd.py` (`_IMDS.make_ee`, `eeccsd_matvec_singlet`),
//! written here unblocked with the canonical-HF simplification (`f_ov = 0`,
//! diagonal `f_oo`, `f_vv`). The derivation check is the prototype
//! `scripts/prototypes/eom_ccsd_proto.py`: there the product equals the CC
//! Jacobian `∂Ω/∂t · R` of PySCF's RCCSD residual, taken by an exact
//! five-point difference (the residual is a quartic polynomial in `t`), a
//! construction that shares no code with PySCF's EOM module. At converged
//! amplitudes that Jacobian is `H̄ − E_CC` on singles+doubles.
//!
//! Integrals are the RI chemist blocks `(pq|rs) = Σ_P B^P_pq B^P_rs` of
//! [`crate::ccsd_closed_shell`], from the same auxiliary basis. The
//! particle-particle ladder `Σ_ef τ_ijef (ae|bf)` holds the packed
//! `(ae|bf)` rows (`nv⁴/2`) when its memory plan fits and otherwise rebuilds
//! them from the RI factors in panels each product; both routes are the same
//! sum, by the packed kernels of [`ferric_tensors::contract::ladder`].
//!
//! # Anchors (tests)
//!
//! * `t = 0`: the singles-singles block is the CIS (TDA-HF) matrix, and its
//!   eigenvalues equal `ferric_gw::bse::run_cis_tda`'s on the same RI
//!   integrals.
//! * H2 / 6-31G: the dense packed `H̄ − E_CC` diagonalized directly equals
//!   the Davidson roots.
//! * PySCF `eomee_ccsd_singlet` on like-for-like DF integrals (water and
//!   C2H4), `scripts/validation/gen_eom_ccsd.py`.
//!
//! With [`EomCcsdConfig::properties`] the Lambda equations, the left
//! eigenvectors and the ground-to-excited transition dipoles are solved too
//! ([`crate::eom_ccsd_props`]). Singlets only (no triplets, no spin flip).
//! Closed-shell RHF reference only.

use crate::ccsd_closed_shell::{aux_store, LadderRoute};
use crate::eom_ccsd_props::{
    property_vectors, transition_properties, DipoleInputs, EomCcsdProperties, RightRoots,
    PROPERTY_PAD,
};
use crate::CcResult;

/// Plan label of the EOM Davidson subspace and its products.
const DAVIDSON_LABEL: &str = "Davidson vectors and products (2 x max_space x dim)";
use ferric_core::davidson::{guess_floor, DavidsonSettings};
use ferric_core::memory::plan::{Lifetime, MemoryPlan, F64_BYTES};
use ferric_core::mol::Molecule;
use ferric_core::worker_width::WorkerWidth;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mo::mo_transform::{plan_ao_tensor, AoTier, DressedRi};
use ferric_mo::spinorbital::ri_ov_oo_vv;
use ferric_scf::PreparedAux;
use ferric_scf::ScfResult;
use ferric_solve::{
    davidson_nonsymmetric, nonsymmetric_space_floor, nonsymmetric_work_vectors, FnOperator,
    Outcome, Stall, Unconverged,
};
use ferric_tensors::contract::ladder::{
    packed_dense_ladder, packed_vacbd, packed_w_elems, ri_ladder_undressed_into,
    ri_store_pack_elems, ri_store_panel_elems,
};
use ferric_tensors::contract::spin_ladder::add_hole_ladder;
use ferric_tensors::store::{decide_all, PanelStore, Tier, VecHistory};
use ferric_tensors::{einsum_dyn, permute_to_owned};
use ndarray::{s, Array1, Array2, Array4, ArrayD, ArrayView1, Ix2, Ix4, IxDyn};

/// CCSD energy-change threshold the EOM drivers converge the amplitudes to
/// (`CcConfig::energy_conv`). An amplitude error `δt` moves ω at first order,
/// so the CCSD stage is run tighter than the energy-only default (1e-8).
pub const EOM_CCSD_ENERGY_CONV: f64 = 1e-10;

/// Controls of an EOM-CCSD singlet solve.
#[derive(Debug, Clone, PartialEq)]
pub struct EomCcsdConfig {
    /// Number of lowest singlet roots.
    pub n_roots: usize,
    /// Davidson residual-norm threshold (Hartree). The excitation-energy
    /// error is first order in it for this non-symmetric problem.
    pub conv_tol: f64,
    /// Davidson iteration cap; an unconverged root is an error.
    pub max_iter: usize,
    /// Davidson subspace size before a collapse (`None`: the solver default).
    pub max_space: Option<usize>,
    /// Resident-bytes ceiling for the EOM tensors (`None`: resolved by
    /// [`ferric_core::memory::resolve_budget_bytes`]).
    pub memory_budget_bytes: Option<usize>,
    /// Also solve the Lambda equations and the left eigenvectors and report
    /// transition dipoles and oscillator strengths
    /// ([`EomCcsdResult::properties`]).
    pub properties: bool,
}

impl Default for EomCcsdConfig {
    fn default() -> Self {
        Self {
            n_roots: 5,
            conv_tol: 1e-6,
            max_iter: 100,
            max_space: None,
            memory_budget_bytes: None,
            properties: false,
        }
    }
}

/// Converged EOM-CCSD singlet roots.
#[derive(Debug, Clone)]
pub struct EomCcsdResult {
    /// Excitation energies ω (Hartree), ascending.
    pub excitation_energies: Vec<f64>,
    /// Singles part `r1[i,a]` of each right eigenvector.
    pub r1: Vec<Array2<f64>>,
    /// Doubles part `r2[i,j,a,b]` (αβ amplitude) of each right eigenvector.
    pub r2: Vec<Array4<f64>>,
    /// Singles weight `2‖r1‖² / ‖R‖²` in the spin-orbital norm
    /// `‖R‖² = 2‖r1‖² + ‖r2‖² + ½‖r2 − r2ᵀ_{ab}‖²` (each vector is scaled
    /// to `‖R‖ = 1`).
    pub singles_weight: Vec<f64>,
    /// Final Davidson residual norm of each root (packed vector, unit norm).
    pub residuals: Vec<f64>,
    /// Davidson iterations.
    pub iterations: usize,
    /// Products `σ = H̄ R` evaluated.
    pub products: usize,
    /// The particle-particle ladder route the products took.
    pub ladder_route: LadderRoute,
    /// Transition properties, when [`EomCcsdConfig::properties`] asked for
    /// them.
    pub properties: Option<EomCcsdProperties>,
}

/// The dimensions the EOM memory plan depends on.
#[derive(Debug, Clone, Copy)]
pub struct EomShape {
    /// Active occupied spatial orbitals.
    pub no: usize,
    /// Virtual spatial orbitals.
    pub nv: usize,
    /// AO basis functions.
    pub nbas: usize,
    /// Auxiliary basis functions.
    pub naux: usize,
    /// Roots requested.
    pub n_roots: usize,
    /// Davidson subspace columns held (vectors and products each).
    pub max_space: usize,
}

impl EomShape {
    /// Length of the packed singlet vector, `nov + nov(nov+1)/2`.
    pub fn dim(&self) -> usize {
        packed_len(self.no, self.nv)
    }

    /// Trial vectors the Davidson solve starts from.
    fn n_guess(&self) -> usize {
        guess_floor(self.n_roots, self.dim())
    }
}

/// The EOM-CCSD memory plan for `shape` and `route`.
///
/// Resident: the RI blocks, the chemist blocks (`ovvv` is the `no·nv³`
/// term), the packed `(ae|bf)` rows (`nv⁴/2`) on the dense route, the EE
/// intermediates (`W_vovv` is `no·nv³`), the amplitudes, and the Davidson
/// vectors and products (`2·max_space·dim`). Transient: the AO 3-index tensor,
/// the intermediate build (`3·no·nv³ + 6·no²nv²`) and one product's working set
/// (`10·no²nv²`, an `no³nv` panel, the Davidson's block of trial vectors with
/// its products, and the RI ladder panel, at most `blk·nv³`, with one worker's
/// `nv²` packing row). The run charges a row for every worker
/// the budget then holds and packs on no more than those, so the core count
/// refuses nothing.
pub fn eom_memory_plan(shape: EomShape, route: LadderRoute, budget_bytes: usize) -> MemoryPlan {
    eom_memory_plan_holding(shape, route, budget_bytes, 0)
}

/// [`eom_memory_plan`] that also keeps `extra_elems` f64 resident beside the
/// operator (the transition properties' vectors; none when they are off), so
/// that the route and the ladder block are chosen with them in.
fn eom_memory_plan_holding(
    shape: EomShape,
    route: LadderRoute,
    budget_bytes: usize,
    extra_elems: usize,
) -> MemoryPlan {
    let EomShape {
        no,
        nv,
        nbas,
        naux,
        n_roots: _, // in `product_elems`
        max_space,
    } = shape;
    let nv2 = nv.saturating_pow(2);
    let nv3 = nv.saturating_pow(3);
    let no2 = no.saturating_pow(2);
    let oovv = no2.saturating_mul(nv2);
    let label = match route {
        LadderRoute::Dense => format!("EOM-CCSD singlets (no={no}, nv={nv}; dense ladder)"),
        LadderRoute::Ri { block } => {
            format!("EOM-CCSD singlets (no={no}, nv={nv}; RI ladder, block {block})")
        }
    };
    let mut plan = MemoryPlan::with_budget_bytes(budget_bytes, label);
    plan.reserve(
        ferric_mo::mo_transform::AO_TENSOR_LABEL,
        naux.saturating_mul(nbas).saturating_mul(nbas),
        Lifetime::Transient,
    );
    plan.reserve(
        "b_ov/b_oo/b_vv RI blocks",
        naux.saturating_mul(
            no.saturating_mul(nv)
                .saturating_add(no2)
                .saturating_add(nv2),
        ),
        Lifetime::Resident,
    );
    plan.reserve(
        "chemist blocks oooo/ovoo/ovov/oovv/ovvo/ovvv",
        no2.saturating_mul(no2)
            .saturating_add(no2.saturating_mul(no).saturating_mul(nv))
            .saturating_add(oovv.saturating_mul(3))
            .saturating_add(no.saturating_mul(nv3)),
        Lifetime::Resident,
    );
    plan.reserve(
        "EE intermediates (W_oooo, W_ovoo, W_ovvo x2, W_ooov, W_vovv) + t1/t2",
        no2.saturating_mul(no2)
            .saturating_add(no2.saturating_mul(no).saturating_mul(nv).saturating_mul(2))
            .saturating_add(oovv.saturating_mul(3))
            .saturating_add(no.saturating_mul(nv3)),
        Lifetime::Resident,
    );
    plan.reserve(
        DAVIDSON_LABEL,
        shape.dim().saturating_mul(max_space).saturating_mul(2),
        Lifetime::Resident,
    );
    plan.reserve(
        "intermediate build scratch (3 no nv^3 + 6 no^2 nv^2)",
        no.saturating_mul(nv3)
            .saturating_mul(3)
            .saturating_add(oovv.saturating_mul(6)),
        Lifetime::Transient,
    );
    if route == LadderRoute::Dense {
        plan.reserve(
            "(ae|bf) packed ladder rows",
            packed_w_elems(nv),
            Lifetime::Resident,
        );
    }
    if extra_elems > 0 {
        plan.reserve(
            "transition properties: root vectors and Lambda Krylov basis",
            extra_elems,
            Lifetime::Resident,
        );
    }
    reserve_product(&mut plan, shape, route, 1);
    plan
}

/// The `nv²` packing rows the RI ladder may hold at once: one per job of a
/// block, however many workers there are. The dense route holds none.
fn packing_jobs(nv: usize, route: LadderRoute) -> usize {
    match route {
        LadderRoute::Dense => 0,
        LadderRoute::Ri { block } => ri_store_pack_elems(nv, block) / nv.pow(2).max(1),
    }
}

/// f64 one product holds with `workers` packing at once.
fn product_elems(shape: EomShape, route: LadderRoute, workers: usize) -> usize {
    let (no, nv) = (shape.no, shape.nv);
    let (no2, nv2) = (no.saturating_pow(2), nv.saturating_pow(2));
    // The packed tau and result rows are among the `10 no^2 nv^2`.
    let panel = match route {
        LadderRoute::Dense => 0,
        LadderRoute::Ri { block } => ri_store_panel_elems(nv, block),
    };
    let packing = workers.min(packing_jobs(nv, route)).saturating_mul(nv2);
    let vectors =
        nonsymmetric_work_vectors(shape.n_guess(), shape.n_roots).saturating_mul(shape.dim());
    no2.saturating_mul(nv2)
        .saturating_mul(10)
        .saturating_add(no2.saturating_mul(no).saturating_mul(nv))
        .saturating_add(panel)
        .saturating_add(packing)
        .saturating_add(vectors)
}

/// Declare (again) one product in `plan` with `workers` packing at once.
fn reserve_product(plan: &mut MemoryPlan, shape: EomShape, route: LadderRoute, workers: usize) {
    plan.reserve(
        "one product: 10 no^2 nv^2 + no^3 nv panel + trial vectors + ladder panel + its workers' \
         packing rows",
        product_elems(shape, route, workers),
        Lifetime::Transient,
    );
}

/// What the ladder's workers hold, in the messages about their number.
const PACKING: &str = "EOM-CCSD RI ladder packing rows";

/// The workers the RI ladder may pack on beside everything `plan` holds, at
/// least the one it already charges; `plan` is charged for those that run.
fn admit_ladder_workers(
    plan: &mut MemoryPlan,
    shape: EomShape,
    route: LadderRoute,
) -> Result<WorkerWidth, FerricError> {
    let jobs = packing_jobs(shape.nv, route);
    if jobs == 0 {
        return Ok(WorkerWidth::UNBOUNDED);
    }
    let kept = plan
        .reservations()
        .iter()
        .filter(|r| r.lifetime != Lifetime::Transient)
        .fold(0usize, |n, r| n.saturating_add(r.bytes()));
    let product = product_elems(shape, route, 0).saturating_mul(F64_BYTES);
    let workers = WorkerWidth::admit(
        plan.label(),
        kept.saturating_add(product),
        shape.nv.pow(2).saturating_mul(F64_BYTES),
        plan.budget_bytes(),
    )?;
    reserve_product(plan, shape, route, workers.live_workers(PACKING, jobs));
    Ok(workers)
}

/// Dense when it fits, otherwise the widest RI ladder block that fits with a
/// packing row for each of its jobs (so that the block leaves every worker
/// room, and never reads their number); an error naming the plan when even
/// block 1 does not with one row.
fn choose_route(
    shape: EomShape,
    extra_elems: usize,
    budget: usize,
) -> Result<(LadderRoute, MemoryPlan), FerricError> {
    let plan_for = |route| eom_memory_plan_holding(shape, route, budget, extra_elems);
    let dense = plan_for(LadderRoute::Dense);
    if dense.check().is_ok() {
        return Ok((LadderRoute::Dense, dense));
    }
    let route = widest_ri_route(shape, plan_for);
    let plan = plan_for(route);
    plan.check()?;
    Ok((route, plan))
}

/// The widest RI ladder block whose plan fits with a packing row for each of
/// its jobs; block 1 when none does.
fn widest_ri_route(shape: EomShape, plan_for: impl Fn(LadderRoute) -> MemoryPlan) -> LadderRoute {
    let block = ferric_core::memory::plan::widest_fitting(shape.nv, |block| {
        let route = LadderRoute::Ri { block };
        let mut plan = plan_for(route);
        reserve_product(&mut plan, shape, route, usize::MAX);
        plan.check().is_ok()
    });
    LadderRoute::Ri { block }
}

/// [`choose_route`] with the route and block of the numeric budget, placed in
/// `live` bytes.
fn choose_run_route(
    shape: EomShape,
    extra_elems: usize,
    explicit: Option<usize>,
    live: usize,
) -> Result<(LadderRoute, MemoryPlan), FerricError> {
    crate::ccsd_closed_shell::plan_numeric_choice(
        "eom-ccsd-ladder",
        explicit,
        live,
        &|pin: Option<&(LadderRoute, MemoryPlan)>, bytes| match pin {
            Some(&(route, _)) => {
                let plan = eom_memory_plan_holding(shape, route, bytes, extra_elems);
                plan.check()?;
                Ok((route, plan))
            }
            None => choose_route(shape, extra_elems, bytes),
        },
        &|p| (crate::ccsd_closed_shell::describe_route(p.0), None),
    )
}

// ------------------------------------------------------------ tensor helpers

/// Run-time einsum whose output may list its indices in any order: the
/// contraction runs in the engine's (batch, left-free, right-free) order and
/// is then permuted to `out`.
pub(crate) fn ein(
    spec: &str,
    a: &ArrayD<f64>,
    b: &ArrayD<f64>,
) -> Result<ArrayD<f64>, FerricError> {
    let err = |m: String| FerricError::General(format!("EOM-CCSD einsum '{spec}': {m}"));
    let (ins, out) = spec.split_once("->").ok_or_else(|| err("no '->'".into()))?;
    let (l, r) = ins
        .split_once(',')
        .ok_or_else(|| err("not two operands".into()))?;
    let batch = l.chars().filter(|c| r.contains(*c) && out.contains(*c));
    let left = l.chars().filter(|c| !r.contains(*c) && out.contains(*c));
    let right = r.chars().filter(|c| !l.contains(*c) && out.contains(*c));
    let natural: String = batch.chain(left).chain(right).collect();
    let res = einsum_dyn(&format!("{l},{r}->{natural}"), a.view(), b.view(), 1.0)
        .map_err(|e| err(e.to_string()))?;
    if natural == out {
        return Ok(res);
    }
    let axes: Vec<usize> = out
        .chars()
        .map(|c| natural.find(c).expect("output index in natural order"))
        .collect();
    Ok(permute_to_owned(res.view().permuted_axes(IxDyn(&axes))))
}

/// `x` with its axes permuted, standard layout.
pub(crate) fn perm(x: &ArrayD<f64>, axes: &[usize]) -> ArrayD<f64> {
    permute_to_owned(x.view().permuted_axes(IxDyn(axes)))
}

/// `t2 + fac/2 · (t1_ia r1_jb + t1_jb r1_ia)` (PySCF `_make_tau`).
pub(crate) fn make_tau(
    t2: &ArrayD<f64>,
    t1: &ArrayD<f64>,
    r1: &ArrayD<f64>,
    fac: f64,
) -> Result<ArrayD<f64>, FerricError> {
    let x = ein("ia,jb->ijab", t1, r1)?;
    let sym = &x + &perm(&x, &[1, 0, 3, 2]);
    Ok(t2 + &(sym * (0.5 * fac)))
}

/// `2 x − x` with the last two axes swapped.
pub(crate) fn theta_of(x: &ArrayD<f64>) -> ArrayD<f64> {
    &(2.0 * x) - &perm(x, &[0, 1, 3, 2])
}

// ----------------------------------------------------------- integral blocks

/// Chemist MO blocks over the active space, PySCF `eris` layout:
/// `oooo[i,j,k,l] = (ij|kl)`, `ovoo[i,a,j,k] = (ia|jk)`, `ovov = (ia|jb)`,
/// `oovv[i,j,a,b] = (ij|ab)`, `ovvo[i,a,b,j] = (ia|bj)`, `ovvv[i,a,b,c] =
/// (ia|bc)`; the ladder holds the packed `(ae|bf)` or the RI factor `B_vv`.
pub(crate) struct Blocks {
    pub(crate) oooo: ArrayD<f64>,
    pub(crate) ovoo: ArrayD<f64>,
    pub(crate) ovov: ArrayD<f64>,
    pub(crate) oovv: ArrayD<f64>,
    pub(crate) ovvo: ArrayD<f64>,
    pub(crate) ovvv: ArrayD<f64>,
    pub(crate) ladder: Ladder,
}

/// The particle-particle ladder `Z_ijab = Σ_ef τ_ijef (ae|bf)`.
pub(crate) enum Ladder {
    /// The pair-packed rows of `(ae|bf)` ([`packed_vacbd`]).
    Dense(Array2<f64>),
    /// `B^P_ae`, the `a`-panel width and the workers that may pack at once.
    Ri {
        b_vv: PanelStore,
        block: usize,
        workers: WorkerWidth,
    },
}

impl Ladder {
    /// `tau` has the pair symmetry `tau_ijef = tau_jife`.
    pub(crate) fn apply(&self, tau: &ArrayD<f64>) -> Result<ArrayD<f64>, FerricError> {
        match self {
            Ladder::Dense(rows) => packed_dense_ladder(rows, tau, None),
            Ladder::Ri {
                b_vv,
                block,
                workers,
            } => {
                let mut z = ArrayD::<f64>::zeros(tau.raw_dim());
                workers.install(PACKING, || {
                    ri_ladder_undressed_into(b_vv, tau, *block, &mut z)
                })??;
                Ok(z)
            }
        }
    }
}

fn build_blocks(
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    c_occ: &Array2<f64>,
    c_vir: &Array2<f64>,
    (route, workers): (LadderRoute, WorkerWidth),
    ao: AoTier,
) -> Result<Blocks, FerricError> {
    let ri = DressedRi::with_tier(op, obs, dfbs, ao)?;
    let (b_ov, b_oo, b_vv) = ri_ov_oo_vv(&ri, c_occ, c_vir)?;
    let (b_ov, b_oo, b_vv) = (b_ov.into_inner(), b_oo.into_inner(), b_vv.into_inner());
    drop(ri);
    let b_vo = perm(&b_ov, &[0, 2, 1]);
    Ok(Blocks {
        oooo: ein("Pij,Pkl->ijkl", &b_oo, &b_oo)?,
        ovoo: ein("Pia,Pjk->iajk", &b_ov, &b_oo)?,
        ovov: ein("Pia,Pjb->iajb", &b_ov, &b_ov)?,
        oovv: ein("Pij,Pab->ijab", &b_oo, &b_vv)?,
        ovvo: ein("Pia,Pbj->iabj", &b_ov, &b_vo)?,
        ovvv: ein("Pia,Pbc->iabc", &b_ov, &b_vv)?,
        ladder: match route {
            LadderRoute::Dense => Ladder::Dense(packed_vacbd(&b_vv)?),
            LadderRoute::Ri { block } => Ladder::Ri {
                b_vv: aux_store(b_vv)?,
                block,
                workers,
            },
        },
    })
}

// ------------------------------------------------------- EE intermediates

/// Spin-adapted EE intermediates (PySCF `_IMDS.make_ee` names).
pub(crate) struct Imds {
    pub(crate) f_oo: ArrayD<f64>,
    pub(crate) f_vv: ArrayD<f64>,
    pub(crate) fov: ArrayD<f64>,
    pub(crate) w_oooo: ArrayD<f64>,
    pub(crate) w_ovoo: ArrayD<f64>,
    pub(crate) w_ovvo: ArrayD<f64>,
    pub(crate) w_ovvo_x: ArrayD<f64>,
    pub(crate) w_ooov: ArrayD<f64>,
    pub(crate) w_vovv: ArrayD<f64>,
}

fn diag_matrix(e: &[f64]) -> ArrayD<f64> {
    Array2::from_diag(&Array1::from(e.to_vec())).into_dyn()
}

/// The intermediates for amplitudes `t1`, `t2` and orbital energies `eo`,
/// `ev` (canonical HF: `f_ov = 0`, `f_oo`, `f_vv` diagonal).
fn intermediates(
    t1: &ArrayD<f64>,
    t2: &ArrayD<f64>,
    g: &Blocks,
    eo: &[f64],
    ev: &[f64],
) -> Result<Imds, FerricError> {
    let (ovoo, ovov, oovv, ovvo, ovvv, oooo) =
        (&g.ovoo, &g.ovov, &g.oovv, &g.ovvo, &g.ovvv, &g.oooo);
    let tau = make_tau(t2, t1, t1, 1.0)?;
    let theta = theta_of(t2);
    // L[m,e,n,f] = 2(me|nf) − (mf|ne)
    let l_ovov = &(2.0 * ovov) - &perm(ovov, &[0, 3, 2, 1]);

    let mut f_vv = &(2.0 * &ein("mf,mfae->ae", t1, ovvv)?) - &ein("mf,meaf->ae", t1, ovvv)?;
    let mut w_ovoo = ein("mebf,ijef->mbij", ovvv, &tau)?;
    // W_mbej: `w_ovvo` (PySCF woVvO) and the exchange-type `w_ovvo_x` (woVVo).
    let mut w_ovvo = ein("jf,mebf->mbej", t1, ovvv)?;
    let mut w_ovvo_x = -ein("jf,mfbe->mbej", t1, ovvv)?;
    let w_ooov = &ein("if,mfne->mnie", t1, ovov)? + &perm(ovoo, &[2, 0, 3, 1]);
    let tmp = ein("njbf,mfne->mbej", t2, ovov)?;
    w_ovvo = &w_ovvo - &(0.5 * &tmp);
    w_ovvo_x = &w_ovvo_x + &tmp;
    let x = ein("menf,jf->menj", ovov, t1)?;
    w_ovvo = &w_ovvo - &ein("nb,menj->mbej", t1, &x)?;
    let x = ein("mfne,jf->menj", ovov, t1)?;
    w_ovvo_x = &w_ovvo_x + &ein("nb,menj->mbej", t1, &x)?;
    w_ovvo = &w_ovvo + &(0.5 * &ein("njfb,menf->mbej", &theta, &l_ovov)?);
    let fov = ein("nf,menf->me", t1, &l_ovov)?;
    let tilab = &(0.5 * &ein("ia,jb->ijab", t1, t1)?) + t2;
    let mut f_oo = ein("mief,menf->ni", &tilab, &l_ovov)?;
    f_vv = &f_vv - &ein("mnaf,menf->ae", &tilab, &l_ovov)?;
    w_ovvo = &w_ovvo - &ein("nb,menj->mbej", t1, ovoo)?;
    w_ovvo_x = &w_ovvo_x + &ein("nb,nemj->mbej", t1, ovoo)?;
    w_ovvo = &w_ovvo + &perm(ovvo, &[0, 2, 1, 3]);
    w_ovvo_x = &w_ovvo_x - &perm(oovv, &[0, 2, 3, 1]);

    f_oo = &f_oo + &diag_matrix(eo) + &(0.5 * &ein("me,ie->mi", &fov, t1)?);
    f_vv = &f_vv + &diag_matrix(ev) - &(0.5 * &ein("me,ma->ae", &fov, t1)?);

    let w1 = ein("je,nemi->mnij", t1, ovoo)?;
    let mut w_oooo = &(&w1 + &perm(&w1, &[1, 0, 3, 2])) + &perm(oooo, &[0, 2, 1, 3]);
    let tmp = ein("meni,jneb->mbji", ovoo, t2)?;
    w_ovoo = &w_ovoo - &(0.5 * &perm(&tmp, &[0, 1, 3, 2]));
    w_ovoo = &w_ovoo - &tmp;
    let x = &(2.0 * ovoo) - &perm(ovoo, &[2, 1, 0, 3]);
    w_ovoo = &w_ovoo + &(0.5 * &ein("nemi,njeb->mbij", &x, &theta)?);
    f_oo = &f_oo + &ein("ne,nemi->mi", t1, &x)?;
    w_oooo = &w_oooo + &ein("ijef,menf->mnij", &tau, ovov)?;
    w_ovoo = &w_ovoo - &ein("nb,mnij->mbij", t1, &w_oooo)?;
    let mut t_oovv = ein("njbf,nemf->ejmb", t2, ovov)?;
    let mut t_ovvo = &(-0.5 * &ein("nifb,menf->eimb", &theta, &l_ovov)?) + &(0.5 * &t_oovv);
    w_ovoo = &w_ovoo - &ein("ie,ejmb->mbij", t1, &t_ovvo)?;
    w_ovoo = &w_ovoo - &ein("ie,ejmb->mbji", t1, &t_oovv)?;
    w_ovoo = &w_ovoo + &perm(ovoo, &[3, 1, 2, 0]);
    t_ovvo = &t_ovvo - &perm(ovvo, &[1, 3, 0, 2]);
    t_oovv = &t_oovv - &perm(oovv, &[3, 1, 0, 2]);
    w_ovoo = &w_ovoo + &ein("mebj,ie->mbij", ovvo, t1)?;
    w_ovoo = &w_ovoo + &ein("mjbe,ie->mbji", oovv, t1)?;
    w_ovoo = &w_ovoo + &ein("me,ijeb->mbij", &fov, t2)?;

    // ebmf[e,b,m,f] = (me|bf)
    let ebmf = perm(ovvv, &[1, 2, 0, 3]);
    let w = ein("ebmf,miaf->eiab", &ebmf, t2)?;
    // In place, each `no·nv³` tensor dropped after its last use: at most three
    // of them beside `ovvv` and `w_vovv`, as the plan charges.
    let mut w_vovv = perm(&w, &[0, 1, 3, 2]);
    w_vovv *= -0.5;
    w_vovv -= &w;
    drop(w);
    w_vovv += &perm(&ebmf, &[1, 2, 3, 0]);
    let mut tmp = perm(&ebmf, &[1, 0, 2, 3]);
    tmp.zip_mut_with(&ebmf, |t, &x| *t += -0.5 * x);
    drop(ebmf);
    w_vovv += &ein("efmb,mifa->eiba", &tmp, &theta)?;
    drop(tmp);
    w_vovv += &ein("meni,mnab->eiab", ovoo, &tau)?;
    w_vovv -= &ein("me,miab->eiab", &fov, t2)?;
    w_vovv += &ein("ma,eimb->eiab", t1, &t_ovvo)?;
    w_vovv += &ein("ma,eimb->eiba", t1, &t_oovv)?;
    Ok(Imds {
        f_oo,
        f_vv,
        fov,
        w_oooo,
        w_ovoo,
        w_ovvo,
        w_ovvo_x,
        w_ooov,
        w_vovv,
    })
}

/// `σ = (H̄ − E_CC) R` on the singlet space; returns `(σ1, σ2)` with `σ2`
/// symmetric under `(i,a) ↔ (j,b)`.
fn sigma(
    r1: &ArrayD<f64>,
    r2: &ArrayD<f64>,
    t1: &ArrayD<f64>,
    t2: &ArrayD<f64>,
    g: &Blocks,
    im: &Imds,
) -> Result<(ArrayD<f64>, ArrayD<f64>), FerricError> {
    let (ovov, ovvv) = (&g.ovov, &g.ovvv);
    let mut hr1 = &ein("ae,ie->ia", &im.f_vv, r1)? - &ein("mi,ma->ia", &im.f_oo, r1)?;
    hr1 = &hr1 + &(2.0 * &ein("me,imae->ia", &im.fov, r2)?);
    hr1 = &hr1 - &ein("me,imea->ia", &im.fov, r2)?;

    let tau2 = make_tau(r2, r1, t1, 2.0)?;
    let mut hr2 = g.ladder.apply(&tau2)?;
    add_hole_ladder(&im.w_oooo, r2, &mut hr2)?;
    hr2 *= 0.5;
    hr2 = &hr2 + &ein("be,ijae->ijab", &im.f_vv, r2)?;
    hr2 = &hr2 - &ein("mj,imab->ijab", &im.f_oo, r2)?;

    let theta = theta_of(r2);
    hr1 = &hr1 + &ein("mfae,mife->ia", ovvv, &theta)?;
    let tmp = ein("meaf,ijef->maij", ovvv, &tau2)?;
    hr2 = &hr2 - &ein("ma,mbij->ijab", t1, &tmp)?;
    // Doubles <- singles through one ovvv integral and t2.
    let tmp = &(2.0 * &ein("meaf,me->af", ovvv, r1)?) - &ein("mfae,me->af", ovvv, r1)?;
    hr2 = &hr2 + &ein("af,ijfb->ijab", &tmp, t2)?;
    hr2 = &hr2 - &ein("mbij,ma->ijab", &im.w_ovoo, r1)?;
    hr2 = &hr2 + &ein("ejab,ie->ijab", &im.w_vovv, r1)?;

    let tmp = ein("mbej,imea->jiab", &im.w_ovvo_x, r2)?;
    hr2 = &hr2 + &tmp;
    hr2 = &hr2 + &(0.5 * &perm(&tmp, &[0, 1, 3, 2]));

    let wvo = &(0.5 * &im.w_ovvo_x) + &im.w_ovvo;
    hr1 = &hr1 + &(2.0 * &ein("maei,me->ia", &wvo, r1)?);
    hr2 = &hr2 + &ein("mbej,imae->ijab", &wvo, &theta)?;

    hr1 = &hr1 - &ein("mnie,mnae->ia", &im.w_ooov, &theta)?;
    let tmp = &(2.0 * &ein("nmie,me->ni", &im.w_ooov, r1)?) - &ein("mnie,me->ni", &im.w_ooov, r1)?;
    hr2 = &hr2 - &ein("ni,njab->ijab", &tmp, t2)?;

    let tmp = &(2.0 * &ein("mfne,mf->en", ovov, r1)?) - &ein("menf,mf->en", ovov, r1)?;
    let tmp = &ein("en,nb->eb", &tmp, t1)? + &ein("menf,mnbf->eb", ovov, &theta)?;
    hr2 = &hr2 - &ein("eb,ijea->jiab", &tmp, t2)?;

    let tmp = ein("nemf,imef->ni", ovov, &theta)?;
    hr1 = &hr1 - &ein("na,ni->ia", t1, &tmp)?;
    hr2 = &hr2 - &ein("mj,miab->ijba", &tmp, t2)?;

    let tmp = ein("menf,ijef->mnij", ovov, &tau2)?;
    let tau = 0.5 * &make_tau(t2, t1, t1, 1.0)?;
    add_hole_ladder(&tmp, &tau, &mut hr2)?;

    let hr2 = &hr2 + &perm(&hr2, &[1, 0, 3, 2]);
    Ok((hr1, hr2))
}

// --------------------------------------------------------------- packing

/// Length of the packed singlet vector, `nov + nov(nov+1)/2` with `nov = no·nv`.
pub(crate) fn packed_len(no: usize, nv: usize) -> usize {
    let nov = no.saturating_mul(nv);
    nov.saturating_add(nov.saturating_mul(nov.saturating_add(1)) / 2)
}

/// `r1` then the lower triangle (row-major, `q ≤ p`) of `M[ia,jb] = r2[i,j,a,b]`.
pub(crate) fn pack(r1: &ArrayD<f64>, r2: &ArrayD<f64>, no: usize, nv: usize) -> Array1<f64> {
    let nov = no * nv;
    let mut out = Array1::<f64>::zeros(packed_len(no, nv));
    let mut k = 0;
    for i in 0..no {
        for a in 0..nv {
            out[k] = r1[[i, a]];
            k += 1;
        }
    }
    for p in 0..nov {
        let (i, a) = (p / nv, p % nv);
        for q in 0..=p {
            let (j, b) = (q / nv, q % nv);
            out[k] = r2[[i, j, a, b]];
            k += 1;
        }
    }
    out
}

/// Inverse of [`pack`]: `r2` filled symmetrically.
pub(crate) fn unpack(
    x: ndarray::ArrayView1<f64>,
    no: usize,
    nv: usize,
) -> (ArrayD<f64>, ArrayD<f64>) {
    let nov = no * nv;
    let mut r1 = ArrayD::<f64>::zeros(IxDyn(&[no, nv]));
    let mut r2 = ArrayD::<f64>::zeros(IxDyn(&[no, no, nv, nv]));
    let mut k = 0;
    for i in 0..no {
        for a in 0..nv {
            r1[[i, a]] = x[k];
            k += 1;
        }
    }
    for p in 0..nov {
        let (i, a) = (p / nv, p % nv);
        for q in 0..=p {
            let (j, b) = (q / nv, q % nv);
            r2[[i, j, a, b]] = x[k];
            r2[[j, i, b, a]] = x[k];
            k += 1;
        }
    }
    (r1, r2)
}

// ------------------------------------------------------------- operator

/// The system and amplitudes an [`EomCcsdOperator`] is built from.
pub(crate) struct OperatorInputs<'a> {
    mol: &'a Molecule,
    obs: &'a PreparedBasis,
    dfbs: &'a PreparedBasis,
    op: Operator,
    rhf: &'a ScfResult,
    t1: &'a Array2<f64>,
    t2: &'a Array4<f64>,
    frozen_core: usize,
}

/// What the memory plan of an [`EomCcsdOperator`] has to leave room for.
pub(crate) struct SolveRoom {
    n_roots: usize,
    max_space: Option<usize>,
    memory_budget_bytes: Option<usize>,
    /// Packed vectors the caller holds beside the operator (the transition
    /// properties' roots and Krylov basis).
    extra_vectors: usize,
}

/// The packed singlet operator `H̄ − E_CC` for one set of amplitudes.
pub struct EomCcsdOperator {
    pub(crate) no: usize,
    pub(crate) nv: usize,
    pub(crate) t1: ArrayD<f64>,
    pub(crate) t2: ArrayD<f64>,
    pub(crate) blocks: Blocks,
    pub(crate) imds: Imds,
    pub(crate) route: LadderRoute,
    /// Where the Davidson subspace lives (the plan's decision).
    pub(crate) davidson_tier: Tier,
    // Holds the plan's debit against the global pool while the tensors live.
    pub(crate) _charge: ferric_core::memory::pool::Reservation,
}

impl EomCcsdOperator {
    /// Build the operator from spin-adapted CCSD amplitudes `t1[i,a]`,
    /// `t2[i,j,a,b]` over the active space `frozen_core..nocc` × virtuals.
    /// `max_space` is the Davidson subspace size the plan charges.
    ///
    /// # Errors
    ///
    /// A non-restricted reference; amplitudes whose shape is not
    /// `(no, nv)` / `(no, no, nv, nv)` (e.g. spin-orbital ones); a memory plan
    /// that does not fit; an integral failure.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        mol: &Molecule,
        obs: &PreparedBasis,
        dfbs: &PreparedBasis,
        op: Operator,
        rhf: &ScfResult,
        t1: &Array2<f64>,
        t2: &Array4<f64>,
        frozen_core: usize,
        n_roots: usize,
        max_space: Option<usize>,
        memory_budget_bytes: Option<usize>,
    ) -> Result<Self, FerricError> {
        Self::new_holding(
            &OperatorInputs {
                mol,
                obs,
                dfbs,
                op,
                rhf,
                t1,
                t2,
                frozen_core,
            },
            &SolveRoom {
                n_roots,
                max_space,
                memory_budget_bytes,
                extra_vectors: 0,
            },
        )
    }

    /// [`Self::new`] with a plan that also charges the caller's
    /// [`SolveRoom::extra_vectors`].
    pub(crate) fn new_holding(
        inputs: &OperatorInputs<'_>,
        room: &SolveRoom,
    ) -> Result<Self, FerricError> {
        let &OperatorInputs {
            mol,
            obs,
            dfbs,
            op,
            rhf,
            t1,
            t2,
            frozen_core,
        } = inputs;
        let &SolveRoom {
            n_roots,
            max_space,
            memory_budget_bytes,
            extra_vectors,
        } = room;
        if !matches!(rhf.spin, ferric_scf::Spin::Restricted) {
            return Err(FerricError::General(
                "EOM-CCSD singlets need a closed-shell RHF reference".into(),
            ));
        }
        crate::helpers::require_hf_reference(rhf, "EOM-CCSD (run solve_rhf)")?;
        let orbitals = crate::helpers::closed_shell_space(mol, rhf, frozen_core)?;
        let (no, nv) = (orbitals.nocc, orbitals.nvir);
        if t1.dim() != (no, nv) || t2.dim() != (no, no, nv, nv) {
            return Err(FerricError::General(format!(
                "EOM-CCSD needs spin-adapted amplitudes t1 ({no}, {nv}) and t2 ({no}, {no}, {nv}, \
                 {nv}); got t1 {:?} and t2 {:?}",
                t1.dim(),
                t2.dim()
            )));
        }
        let dim = packed_len(no, nv);
        let settings = DavidsonSettings {
            max_space,
            ..Default::default()
        };
        let space = nonsymmetric_space_floor(&settings, n_roots, dim);
        let shape = EomShape {
            no,
            nv,
            nbas: obs.nbasis(),
            naux: dfbs.nbasis(),
            n_roots,
            max_space: space,
        };
        let pool = ferric_core::memory::pool::global();
        let mut budget = ferric_core::memory::resolve_budget_bytes(memory_budget_bytes);
        if let Some(p) = &pool {
            budget = budget.min(p.available_bytes());
        }
        let extra_elems = extra_vectors.saturating_mul(dim);
        let (route, mut plan) = choose_run_route(shape, extra_elems, memory_budget_bytes, budget)?;
        if let Some(p) = pool {
            plan = plan.with_pool(&p);
        }
        let ao = plan_ao_tensor(&mut plan, shape.naux, shape.nbas)?;
        // The subspace V and its products AV are the one history that may
        // live on scratch disk (`ferric_solve::davidson_nonsymmetric`).
        let davidson_tier = decide_all(
            &mut plan,
            &[VecHistory::want(DAVIDSON_LABEL, space, dim, 2)],
        )?[0]
            .tier;
        // Last: more workers take only what the tensors leave.
        let workers = admit_ladder_workers(&mut plan, shape, route)?;
        let charge = plan.commit()?;

        let (c_occ, c_vir) = orbitals.active_blocks(rhf.mos_r())?;
        let (eo, ev) = orbitals.active_energies(rhf.eps_r());
        let blocks = build_blocks(obs, dfbs, op, &c_occ, &c_vir, (route, workers), ao)?;
        let t1 = t1.clone().into_dyn();
        let t2 = t2.clone().into_dyn();
        let imds = intermediates(&t1, &t2, &blocks, eo, ev)?;
        Ok(Self {
            no,
            nv,
            t1,
            t2,
            blocks,
            imds,
            route,
            davidson_tier,
            _charge: charge,
        })
    }

    /// Where the plan put the Davidson subspace (the solver's `tier`).
    pub fn davidson_tier(&self) -> Tier {
        self.davidson_tier
    }

    /// Length of the packed singlet vector.
    pub fn dim(&self) -> usize {
        packed_len(self.no, self.nv)
    }

    /// `(no, nv)`: active occupied and virtual counts.
    pub fn sizes(&self) -> (usize, usize) {
        (self.no, self.nv)
    }

    /// The ladder route the products take.
    pub fn ladder_route(&self) -> LadderRoute {
        self.route
    }

    /// `(H̄ − E_CC) x` for one packed vector.
    ///
    /// # Errors
    ///
    /// A wrong vector length, or an internal contraction failure.
    pub fn apply(&self, x: ndarray::ArrayView1<f64>) -> Result<Array1<f64>, FerricError> {
        if x.len() != self.dim() {
            return Err(FerricError::General(format!(
                "EOM-CCSD product: vector length {} != {}",
                x.len(),
                self.dim()
            )));
        }
        let (r1, r2) = unpack(x, self.no, self.nv);
        let (h1, h2) = sigma(&r1, &r2, &self.t1, &self.t2, &self.blocks, &self.imds)?;
        Ok(pack(&h1, &h2, self.no, self.nv))
    }

    /// The Davidson preconditioner: `F_aa − F_ii` on singles and the sum of
    /// two such on doubles, from the dressed `F_oo`, `F_vv` diagonals.
    pub fn diagonal(&self) -> Array1<f64> {
        let (no, nv) = (self.no, self.nv);
        let mut d1 = ArrayD::<f64>::zeros(IxDyn(&[no, nv]));
        for i in 0..no {
            for a in 0..nv {
                d1[[i, a]] = self.imds.f_vv[[a, a]] - self.imds.f_oo[[i, i]];
            }
        }
        let mut d2 = ArrayD::<f64>::zeros(IxDyn(&[no, no, nv, nv]));
        for ((i, j, a, b), v) in d2
            .view_mut()
            .into_dimensionality::<Ix4>()
            .expect("rank 4")
            .indexed_iter_mut()
        {
            *v = d1[[i, a]] + d1[[j, b]];
        }
        pack(&d1, &d2, no, nv)
    }

    /// The packed vector as `(r1, r2)`.
    pub fn split(&self, x: ndarray::ArrayView1<f64>) -> (Array2<f64>, Array4<f64>) {
        let (r1, r2) = unpack(x, self.no, self.nv);
        (
            r1.into_dimensionality::<Ix2>().expect("rank 2"),
            r2.into_dimensionality::<Ix4>().expect("rank 4"),
        )
    }

    /// The singles-singles block `nov × nov` (columns: unit singles).
    ///
    /// # Errors
    ///
    /// A failed product.
    pub fn singles_block(&self) -> Result<Array2<f64>, FerricError> {
        let nov = self.no * self.nv;
        let mut s = Array2::<f64>::zeros((nov, nov));
        let mut e = Array1::<f64>::zeros(self.dim());
        for k in 0..nov {
            e[k] = 1.0;
            let col = self.apply(e.view())?;
            s.column_mut(k).assign(&col.slice(s![..nov]));
            e[k] = 0.0;
        }
        Ok(s)
    }

    /// The whole packed operator as a dense `dim × dim` matrix (test oracle).
    ///
    /// # Errors
    ///
    /// A failed product.
    pub fn dense(&self) -> Result<Array2<f64>, FerricError> {
        let n = self.dim();
        let mut m = Array2::<f64>::zeros((n, n));
        let mut e = Array1::<f64>::zeros(n);
        for k in 0..n {
            e[k] = 1.0;
            m.column_mut(k).assign(&self.apply(e.view())?);
            e[k] = 0.0;
        }
        Ok(m)
    }
}

/// `(singles weight, scale to ‖R‖ = 1)` in the spin-orbital norm
/// `‖R‖² = 2‖r1‖² + ‖r2‖² + ½‖r2 − r2ᵀ_{ab}‖²`.
fn spin_norm(r1: &Array2<f64>, r2: &Array4<f64>) -> (f64, f64) {
    let s1 = 2.0 * r1.iter().map(|x| x * x).sum::<f64>();
    let ab = r2.iter().map(|x| x * x).sum::<f64>();
    let swapped = r2.view().permuted_axes([0, 1, 3, 2]);
    let same: f64 = r2
        .iter()
        .zip(swapped.iter())
        .map(|(x, y)| (x - y) * (x - y))
        .sum();
    let total = s1 + ab + 0.5 * same;
    (s1 / total, 1.0 / total.sqrt())
}

/// [`eom_ccsd_singlets`] on the system `aux` was prepared on (see [`PreparedAux`]):
/// `rhf` is checked against that system first
/// ([`PreparedAux::check_reference`]).
pub fn eom_ccsd_singlets_on(
    aux: &PreparedAux<'_>,
    rhf: &ScfResult,
    cc: &CcResult,
    frozen_core: usize,
    cfg: &EomCcsdConfig,
) -> Result<EomCcsdResult, FerricError> {
    let sys = aux.system();
    aux.check_reference(rhf)?;
    eom_ccsd_singlets(
        sys.mol(),
        sys.basis(),
        aux.basis(),
        sys.op(),
        rhf,
        cc,
        frozen_core,
        cfg,
    )
}

/// The lowest `cfg.n_roots` EE-EOM-CCSD singlet excitation energies from
/// converged spin-adapted CCSD amplitudes `cc` (from
/// [`crate::ccsd_closed_shell::ccsd_closed_shell`] with the same
/// `frozen_core`, operator and auxiliary basis).
///
/// # Errors
///
/// See [`EomCcsdOperator::new`]; amplitudes without `t1`; an unconverged
/// Davidson solve.
#[allow(clippy::too_many_arguments)]
pub fn eom_ccsd_singlets(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    cc: &CcResult,
    frozen_core: usize,
    cfg: &EomCcsdConfig,
) -> Result<EomCcsdResult, FerricError> {
    let t1 = cc.t1.as_ref().ok_or_else(|| {
        FerricError::General("EOM-CCSD needs CCSD amplitudes with singles (t1)".into())
    })?;
    if cfg.n_roots == 0 {
        return Err(FerricError::General(
            "EOM-CCSD: n_roots must be at least 1".into(),
        ));
    }
    let (n_solve, extra_vectors) = roots_to_solve(cfg);
    let opr = EomCcsdOperator::new_holding(
        &OperatorInputs {
            mol,
            obs,
            dfbs,
            op,
            rhf,
            t1,
            t2: &cc.t2,
            frozen_core,
        },
        &SolveRoom {
            n_roots: n_solve,
            max_space: cfg.max_space,
            memory_budget_bytes: cfg.memory_budget_bytes,
            extra_vectors,
        },
    )?;
    let diag = opr.diagonal();
    let settings = DavidsonSettings {
        conv_tol: cfg.conv_tol,
        max_iter: cfg.max_iter,
        max_space: cfg.max_space,
    };
    let mut op = vector_by_vector(|x| opr.apply(x));
    let tier = opr.davidson_tier();
    let sol = match davidson_nonsymmetric(&mut op, &diag, n_solve, &settings, tier)? {
        Outcome::Converged(pairs, _) => pairs,
        Outcome::Unconverged(u) => return Err(unconverged("EOM", u)),
    };
    let mut roots = reported_vectors(&opr, &sol.vectors);
    let n_report = cfg.n_roots.min(sol.eigenvalues.len());
    let properties = cfg
        .properties
        .then(|| {
            let right = RightRoots {
                w: &sol.eigenvalues,
                right: &sol.vectors,
                scales: &roots.scales,
                n_report,
            };
            properties_stage(mol, obs, rhf, frozen_core, &opr, &right, &settings)
        })
        .transpose()?;
    roots.r1.truncate(n_report);
    roots.r2.truncate(n_report);
    roots.singles_weight.truncate(n_report);
    let (mut excitation_energies, mut residuals) = (sol.eigenvalues, sol.residuals);
    excitation_energies.truncate(n_report);
    residuals.truncate(n_report);
    Ok(EomCcsdResult {
        excitation_energies,
        r1: roots.r1,
        r2: roots.r2,
        singles_weight: roots.singles_weight,
        residuals,
        iterations: sol.iterations,
        products: sol.products,
        ladder_route: opr.ladder_route(),
        properties,
    })
}

/// `(roots to solve, extra packed vectors to charge)`. With properties a few
/// more roots are solved: a degenerate set cut by `n_roots` has to be complete
/// to be biorthonormalised.
fn roots_to_solve(cfg: &EomCcsdConfig) -> (usize, usize) {
    if !cfg.properties {
        return (cfg.n_roots, 0);
    }
    let n = cfg.n_roots.saturating_add(PROPERTY_PAD);
    (n, property_vectors(n))
}

/// The right vectors split and scaled to unit norm, with their singles
/// weights and the scale of each.
struct ReportedVectors {
    r1: Vec<Array2<f64>>,
    r2: Vec<Array4<f64>>,
    singles_weight: Vec<f64>,
    scales: Vec<f64>,
}

fn reported_vectors(opr: &EomCcsdOperator, vectors: &[Vec<f64>]) -> ReportedVectors {
    let mut out = ReportedVectors {
        r1: Vec::new(),
        r2: Vec::new(),
        singles_weight: Vec::new(),
        scales: Vec::new(),
    };
    for x in vectors {
        let (r1, r2) = opr.split(ArrayView1::from(x));
        let (w, scale) = spin_norm(&r1, &r2);
        out.r1.push(r1 * scale);
        out.r2.push(r2 * scale);
        out.singles_weight.push(w);
        out.scales.push(scale);
    }
    out
}

/// The nuclear dipole about the origin. Effective charges: under an ECP the
/// orbitals hold the valence electrons only.
fn nuclear_dipole(mol: &Molecule) -> [f64; 3] {
    let mut nuclear = [0.0; 3];
    for atom in &mol.atoms {
        for (v, r) in nuclear.iter_mut().zip([atom.x, atom.y, atom.zpos]) {
            *v += f64::from(atom.effective_z()) * r;
        }
    }
    nuclear
}

/// The transition properties of the solved right `roots`, over the orbitals of
/// `rhf` that `opr` was built on.
fn properties_stage(
    mol: &Molecule,
    obs: &PreparedBasis,
    rhf: &ScfResult,
    frozen_core: usize,
    opr: &EomCcsdOperator,
    roots: &RightRoots<'_>,
    settings: &DavidsonSettings,
) -> Result<EomCcsdProperties, FerricError> {
    let orbitals = crate::helpers::closed_shell_space(mol, rhf, frozen_core)?;
    let (c_occ, c_vir) = orbitals.active_blocks(rhf.mos_r())?;
    let inputs = DipoleInputs {
        obs,
        c_core: rhf.mos_r().slice(s![.., ..frozen_core]).to_owned(),
        c_occ,
        c_vir,
        nuclear: nuclear_dipole(mol),
    };
    transition_properties(opr, roots, settings, &inputs)
}

/// `apply` to each vector of a block in turn, as the solver's operator. It copies
/// neither the block nor its images, which [`nonsymmetric_work_vectors`] counts
/// once.
pub(crate) fn vector_by_vector(
    apply: impl Fn(ArrayView1<'_, f64>) -> Result<Array1<f64>, FerricError>,
) -> FnOperator<impl FnMut(&[&[f64]]) -> Result<Vec<Vec<f64>>, FerricError>> {
    FnOperator::new(move |block: &[&[f64]]| {
        block
            .iter()
            .map(|&x| Ok(apply(ArrayView1::from(x))?.into_raw_vec_and_offset().0))
            .collect()
    })
}

/// The error of a solve of the method `who` that did not converge.
pub(crate) fn unconverged(who: &str, u: Unconverged) -> FerricError {
    if u.reason != Stall::MaxIterations {
        return u.into_error(who);
    }
    let r: Vec<String> = (u.best.residuals.iter().map(|r| format!("{r:.2e}"))).collect();
    FerricError::General(format!(
        "{who} Davidson did not converge in {} iterations: root residuals [{}] against conv_tol \
         {:e} (inf = a complex Ritz pair). Raise max_iter or max_space",
        u.best.iterations,
        r.join(", "),
        u.conv_tol
    ))
}

/// The certificate of an `eom-ccsd` run: grade from
/// `ferric_core::certificate::METHOD_KIND_GRADES` folded with the SCF
/// reference, the RI basis, the frozen core and, on the RI route, the ladder
/// block.
pub fn eom_ccsd_certificate(
    reference: &ferric_core::certificate::Certificate,
    aux: &str,
    frozen_core: usize,
    r: &EomCcsdResult,
) -> ferric_core::certificate::Certificate {
    let c = ferric_core::certificate::Certificate::for_post_scf("eom-ccsd", reference)
        .with_ri(aux)
        .with_frozen_core(frozen_core);
    match r.ladder_route {
        LadderRoute::Ri { block } => c.with_approximation(
            "ri-ladder",
            format!("integral-direct VVVV ladder, block {block}"),
        ),
        LadderRoute::Dense => c,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The shape of the review case: five solved roots (one asked plus the
    /// property padding), 63 Davidson columns.
    fn padded_shape() -> EomShape {
        let (no, nv) = (5, 100);
        let settings = DavidsonSettings::default();
        let n_roots = 1 + PROPERTY_PAD;
        EomShape {
            no,
            nv,
            nbas: 105,
            naux: 300,
            n_roots,
            max_space: nonsymmetric_space_floor(&settings, n_roots, packed_len(no, nv)),
        }
    }

    /// Planning only: the dense plan (780.3 MB) fits 800 MB without the
    /// property vectors and does not with them (846.7 MB), so the RI ladder
    /// has to be chosen; zero property vectors leave the plan unchanged.
    #[test]
    fn route_choice_counts_the_property_storage() {
        let shape = padded_shape();
        assert_eq!(shape.max_space, 63);
        let budget = 800_000_000;
        let extra = property_vectors(shape.n_roots) * shape.dim();
        let peak = |route, extra| eom_memory_plan_holding(shape, route, budget, extra).peak_bytes();
        assert!(peak(LadderRoute::Dense, 0) <= budget);
        assert!(peak(LadderRoute::Dense, extra) > budget);
        assert_eq!(
            peak(LadderRoute::Dense, 0),
            eom_memory_plan(shape, LadderRoute::Dense, budget).peak_bytes()
        );

        let (without, _) = choose_route(shape, 0, budget).unwrap();
        assert_eq!(without, LadderRoute::Dense);
        let (route, plan) = choose_route(shape, extra, budget).unwrap();
        assert!(matches!(route, LadderRoute::Ri { .. }), "{route:?}");
        assert!(plan.peak_bytes() <= budget);

        // The pinned-route check of a run charges them as well.
        let (pinned, _) = choose_run_route(shape, extra, Some(budget), budget).unwrap();
        assert!(matches!(pinned, LadderRoute::Ri { .. }), "{pinned:?}");
    }
}
