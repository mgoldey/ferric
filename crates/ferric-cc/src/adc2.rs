//! Strict ADC(2) singlet excitation energies on a closed-shell RHF reference.
//!
//! The second-order algebraic diagrammatic construction of the polarization
//! propagator (Schirmer, Phys. Rev. A 26, 2395 (1982); Trofimov and
//! Schirmer, J. Phys. B 28, 2299 (1995)) in its spin-adapted closed-shell
//! form, with RI integrals `(pq|rs) = Σ_P B^P_pq B^P_rs` from the same
//! auxiliary basis as the RI-MP2 and EOM-CCSD paths.
//!
//! # Secular matrix
//!
//! On the singlet singles (`x[i,a]`) and αβ doubles (`r2[i,j,a,b]`, with
//! `r2[i,j,a,b] = r2[j,i,b,a]`) space the matrix is
//!
//! ```text
//!   [ M11   M21ᵀ G ]        M21 x: u_ijab = Σ_P (H^P_ia B^P_jb + B^P_ia H^P_jb)
//!   [ M21   D      ]        H^P_ia = Σ_c x_ic B^P_ca − Σ_k B^P_ik x_ka
//! ```
//!
//! with `D_ijab = ε_a + ε_b − ε_i − ε_j` (strict ADC(2): the doubles-doubles
//! block is zeroth order) and `G = 1 − ½ P_ab` the singlet doubles metric
//! (`‖R‖² = 2‖x‖² + 2⟨r2, G r2⟩` in the spin-orbital norm, the EOM-CCSD
//! norm of [`crate::eom_ccsd`]). The singles block is
//!
//! ```text
//!   M11 = Δε + 2(ia|jb) − (ij|ab)                        (CIS)
//!       + Θ K' + K' Θ                                    (second order)
//!       + δ_ab (Ξ + Ξᵀ)_ij + δ_ij (Υ + Υᵀ)_ab
//! ```
//!
//! where `t_ijab = (ia|jb)/(ε_i + ε_j − ε_a − ε_b)` are the MP1 amplitudes,
//! `Θ_{ia,jb} = 2 t_ijab − t_ijba`, `K'_{ia,jb} = (ia|jb) − ½ (ib|ja)`,
//! `Ξ_ij = −½ Σ_kab Θ_ikab (ja|kb)` and `Υ_ab = −½ Σ_ijc Θ_ijbc (ia|jc)`.
//! These are the spin-adapted terms of PySCF `adc/radc_ee.py` (`get_imds`,
//! `matvec`, method `"adc(2)"`), collected into `Θ`; the derivation and the
//! term-by-term mapping are in the book, section 16.10
//! (`book/src/16-coupled-cluster/10-adc2.md`).
//!
//! # Solver: doubles folded into the singles
//!
//! The doubles block is diagonal, so the eigenproblem is the singles-space
//! nonlinear problem
//!
//! ```text
//!   M_eff(ω) x = ω x,   M_eff(ω) = M11 + M21ᵀ G (ω − D)⁻¹ M21,
//! ```
//!
//! symmetric for each fixed ω. Root `n` is found by Newton iteration on
//! `f(ω) = θ_n(ω) − ω`, where `θ_n(ω)` is the `n`-th eigenvalue of
//! `M_eff(ω)` from the symmetric block Davidson of TDA-TDDFT
//! ([`ferric_solve::response::davidson_tda`]) and
//! `θ_n'(ω) = −⟨y, G y⟩` with `y = (ω − D)⁻¹ M21 x` for unit `x`. Since
//! `θ' ≤ 0` the Newton step `(θ − ω)/(1 − θ')` never divides by less than 1.
//! The doubles are never stored between products: one product holds `u`, `y`
//! and `G y` (`3 no² nv²`) and the work is `O(no² nv² naux)`, the RI-CC2
//! scaling. The singles weight of a converged root is `1/(1 − θ')`.
//!
//! # Memory
//!
//! Each doubles term of a product is a sum over its first occupied index, so
//! when `3 no² nv²` does not fit ([`adc2_plan`](crate::adc2::adc2_plan)) a product runs over bands of
//! `i`, holding `3 · band · no nv²`, and forms the `(i, j)` half of `u` twice.
//! `Θ` then goes to scratch disk, or is rebuilt from `B_ov` a band at a time.
//! Every product runs on blocks of whole orbitals (`orbital_block`) and a band
//! holds whole blocks, so the energies have the same bits at every band width
//! and wherever `Θ` lives. A budget too small for one block halves it, down to
//! one orbital; the run says so, and its energies agree with the others to
//! round-off.
//!
//! # What is not here
//!
//! No transition moments (so no oscillator strengths), no triplets, no
//! ADC(2)-x (its first-order doubles-doubles block, with the `vvvv` ladder,
//! breaks the folding) and no ADC(3). Closed-shell RHF reference only.

use crate::ccsd_closed_shell::{decide_loop_then_ao, ladder_budget_bytes};
use crate::eom_ccsd::{ein, perm};
use ferric_core::davidson::DavidsonSettings;
use ferric_core::memory::plan::{Lifetime, MemoryPlan};
use ferric_core::memory::{choices, resolve_numeric_budget};
use ferric_core::mol::Molecule;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mp2::mo_transform::{AoTier, DressedRi, AO_TENSOR_LABEL};
use ferric_mp2::rimp2::active_occ;
use ferric_mp2::spinorbital::ri_ov_oo_vv;
use ferric_scf::PreparedAux;
use ferric_scf::ScfResult;
use ferric_solve::response::davidson_tda;
use ferric_tensors::grid::{Grid, MIN_FREE_EXTENT};
use ferric_tensors::store::{
    storage_policy, PanelStore, Residency, StoragePolicy, StoreWant, Tier,
};
use ferric_tensors::{einsum_dyn, einsum_dyn_into};
use ndarray::{s, Array1, Array2, ArrayD, ArrayViewD, Axis, Ix2, IxDyn, Slice};

/// Controls of an ADC(2) singlet solve.
#[derive(Debug, Clone, PartialEq)]
pub struct Adc2Config {
    /// Number of lowest singlet roots.
    pub n_roots: usize,
    /// Residual-norm threshold of each fixed-ω Davidson solve (Hartree).
    /// The eigenvalue error is second order in it.
    pub conv_tol: f64,
    /// Newton threshold on `|θ_n(ω) − ω|` (Hartree).
    pub omega_tol: f64,
    /// Davidson iteration cap per fixed-ω solve.
    pub max_iter: usize,
    /// Newton iteration cap per root; an unconverged root is an error.
    pub max_newton: usize,
    /// Davidson subspace cap (`None`: the TDA solver's default).
    pub max_space: Option<usize>,
    /// Memory budget for the resident tensors (`None`: process default).
    pub memory_budget_bytes: Option<usize>,
}

impl Default for Adc2Config {
    fn default() -> Self {
        Self {
            n_roots: 5,
            conv_tol: 1e-6,
            omega_tol: 1e-8,
            max_iter: 100,
            max_newton: 30,
            max_space: None,
            memory_budget_bytes: None,
        }
    }
}

/// Converged ADC(2) singlet roots.
#[derive(Debug, Clone)]
pub struct Adc2Result {
    /// Excitation energies ω (Hartree), ascending.
    pub excitation_energies: Vec<f64>,
    /// Eigenvalues at or below zero (Hartree), ascending, of the folded matrix
    /// `M_eff(ω)` at the lowest root's ω, left out of
    /// [`excitation_energies`](Self::excitation_energies). They are
    /// unconverged upper bounds at an ω that is not their own.
    pub nonpositive_roots: Vec<f64>,
    /// Singles part `x[i,a]` of each eigenvector, scaled so that the whole
    /// vector has unit spin-orbital norm (`2‖x‖² = singles weight`).
    pub singles: Vec<Array2<f64>>,
    /// Singles weight of each root in the spin-orbital norm.
    pub singles_weight: Vec<f64>,
    /// Final Davidson residual norm of each root at its converged ω.
    pub residuals: Vec<f64>,
    /// Newton iterations each root took.
    pub newton_iterations: Vec<usize>,
    /// Products `M_eff(ω) x` evaluated in total.
    pub products: usize,
    /// RI-MP2 correlation energy of the same amplitudes (Hartree).
    pub mp2_correlation_energy: f64,
}

/// The dimensions the ADC(2) memory plan depends on.
#[derive(Debug, Clone, Copy)]
pub struct Adc2Shape {
    /// Active occupied spatial orbitals.
    pub no: usize,
    /// Virtual spatial orbitals.
    pub nv: usize,
    /// AO basis functions.
    pub nbas: usize,
    /// Auxiliary basis functions.
    pub naux: usize,
    /// Davidson subspace columns held (vectors and products each).
    pub max_space: usize,
}

const THETA_LABEL: &str = "theta = 2t - t_ba";

/// The ADC(2) memory plan (elements of f64) with every tensor in memory.
///
/// Resident: the RI blocks, `Θ` (`no² nv²`) and the Davidson vectors and
/// products (`2·max_space·no·nv`). Transient: the AO 3-index tensor and one
/// product (`u`, `y`, `G y`, `3 no² nv²`, plus two `naux no nv` dressed
/// factors), which also covers forming `Θ`. [`adc2_plan`] is the plan a run
/// commits.
pub fn adc2_memory_plan(shape: Adc2Shape, budget_bytes: usize) -> MemoryPlan {
    let mut plan = base_plan(&shape, shape.no, budget_bytes);
    let Adc2Shape { no, nv, .. } = shape;
    plan.reserve(
        THETA_LABEL,
        no.saturating_pow(2).saturating_mul(nv.saturating_pow(2)),
        Lifetime::Resident,
    );
    plan
}

/// The plan without `Θ`, for products over `band` occupied orbitals at a time.
fn base_plan(shape: &Adc2Shape, band: usize, budget_bytes: usize) -> MemoryPlan {
    let Adc2Shape {
        no,
        nv,
        nbas,
        naux,
        max_space,
    } = *shape;
    let nov = no.saturating_mul(nv);
    let mut plan =
        MemoryPlan::with_budget_bytes(budget_bytes, format!("ADC(2) singlets (no={no}, nv={nv})"));
    plan.reserve(
        AO_TENSOR_LABEL,
        naux.saturating_mul(nbas).saturating_mul(nbas),
        Lifetime::Transient,
    );
    plan.reserve(
        "b_ov/b_oo/b_vv RI blocks",
        naux.saturating_mul(
            nov.saturating_add(no.saturating_pow(2))
                .saturating_add(nv.saturating_pow(2)),
        ),
        Lifetime::Resident,
    );
    plan.reserve(
        "Davidson vectors and products (2 x max_space x no nv)",
        nov.saturating_mul(max_space).saturating_mul(2),
        Lifetime::Resident,
    );
    // A narrower band copies its rows of both dressed factors.
    let factor_copies = if band < no {
        naux.saturating_mul(band)
            .saturating_mul(nv)
            .saturating_mul(2)
    } else {
        0
    };
    plan.reserve(
        "one product: u, y, G y of one band and two dressed RI factors",
        band.saturating_mul(nv)
            .saturating_mul(nov)
            .saturating_mul(3)
            .saturating_add(naux.saturating_mul(nov).saturating_mul(2))
            .saturating_add(factor_copies),
        Lifetime::Transient,
    );
    plan
}

/// The plan of one ADC(2) operator.
#[derive(Debug, Clone)]
pub struct Adc2Plan {
    /// The plan, charged for the choices below. It fits.
    pub plan: MemoryPlan,
    /// Where the AO 3-index tensor of the setup lives.
    pub ao: AoTier,
    /// Where `Θ` lives, in panels of [`band`](Self::band) rows.
    pub theta: Tier,
    /// Occupied orbitals per band of a product: `no` when it fits.
    pub band: usize,
    /// Occupied orbitals per GEMM: [`orbital_block`] when a band of that many
    /// fits. Two plans with the same block give the same bits.
    pub block: usize,
}

/// Decide the band width and where `Θ` and the AO tensor live: all of them in
/// memory with the products in one piece when that fits, then the widest band
/// that keeps `Θ` in memory, then the widest one with `Θ` out of it. A band holds
/// whole blocks of [`orbital_block`] orbitals; only when not even one fits is the
/// block halved, down to one orbital.
///
/// # Errors
///
/// The plan's breakdown when it does not fit at a band of one block of orbitals
/// with `Θ` out of memory.
pub fn adc2_plan(shape: Adc2Shape, budget_bytes: usize) -> Result<Adc2Plan, FerricError> {
    plan_at(shape, budget_bytes, budget_block(&shape, budget_bytes)?)
}

/// The bands to try with blocks of `block` orbitals, widest first: halved, each
/// rounded to whole blocks.
fn bands_of(no: usize, block: usize) -> impl Iterator<Item = usize> {
    let blocks = Grid::new(no, block);
    std::iter::successors(Some(no.max(1)), move |&b| {
        let half = blocks.whole(b.div_ceil(2));
        (half < b).then_some(half)
    })
}

/// The block a budget asks for: [`orbital_block`], halved until a band fits with
/// `Θ` and the AO tensor on disk, the dearer of the two tiers outside memory. So
/// a disk run and a recompute run of one budget have the same block and the same
/// bits. A policy that keeps both in memory halves it further where it must.
fn budget_block(shape: &Adc2Shape, budget_bytes: usize) -> Result<usize, FerricError> {
    let whole = orbital_block(shape.no, shape.nv);
    let shared = fitting_block(shape, budget_bytes, whole, Tier::Disk);
    Ok(fitting_block(shape, budget_bytes, shared, least_tier()?))
}

/// The cheapest tier the storage policy allows.
fn least_tier() -> Result<Tier, FerricError> {
    Ok(match storage_policy()? {
        StoragePolicy::Memory => Tier::Memory,
        StoragePolicy::Disk => Tier::Disk,
        StoragePolicy::Auto | StoragePolicy::Recompute => Tier::Recompute,
    })
}

/// `block`, or the first halving of it ([`Grid::halved`]) at which some band
/// fits with `Θ` and the AO tensor at `tier`; 1 when none does.
fn fitting_block(shape: &Adc2Shape, budget_bytes: usize, block: usize, tier: Tier) -> usize {
    let fits = |band: usize| {
        let mut plan = base_plan(shape, band, budget_bytes);
        let ao_row = shape.nbas.saturating_mul(shape.nbas);
        for (want, life) in [
            (theta_want(shape, band), Lifetime::Resident),
            (
                StoreWant::new(AO_TENSOR_LABEL, shape.naux, ao_row, 1).recomputable(),
                Lifetime::Transient,
            ),
        ] {
            plan.reserve(&want.label, want.charged_elems(tier), life);
        }
        plan.check().is_ok()
    };
    let grids = std::iter::successors(Some(Grid::new(shape.no, block)), Grid::halved);
    grids
        .map(|g| g.widest().max(1))
        .find(|&b| bands_of(shape.no, b).any(fits))
        .unwrap_or(1)
}

/// `Θ` in panels of `band` occupied orbitals.
fn theta_want(shape: &Adc2Shape, band: usize) -> StoreWant {
    let row = shape.no.saturating_mul(shape.nv.saturating_pow(2));
    StoreWant::new(THETA_LABEL, shape.no, row, band).recomputable()
}

/// The plan with blocks of `block` orbitals.
fn plan_at(shape: Adc2Shape, budget_bytes: usize, block: usize) -> Result<Adc2Plan, FerricError> {
    let policy = storage_policy()?;
    if matches!(policy, StoragePolicy::Auto | StoragePolicy::Memory) {
        for band in bands_of(shape.no, block) {
            let mut plan = base_plan(&shape, band, budget_bytes);
            let theta = theta_want(&shape, band).charged_elems(Tier::Memory);
            plan.reserve(THETA_LABEL, theta, Lifetime::Resident);
            if let Ok((_, ao)) = decide_loop_then_ao(&mut plan, &[], shape.naux, shape.nbas) {
                return Ok(Adc2Plan {
                    plan,
                    ao,
                    theta: Tier::Memory,
                    band,
                    block,
                });
            }
        }
    }
    let mut last = Err(FerricError::General("ADC(2): no band to plan".into()));
    for band in bands_of(shape.no, block) {
        let mut plan = base_plan(&shape, band, budget_bytes);
        let want = theta_want(&shape, band);
        last = decide_loop_then_ao(&mut plan, &[want], shape.naux, shape.nbas).map(|(at, ao)| {
            Adc2Plan {
                plan,
                ao,
                theta: at[0].tier,
                band,
                block,
            }
        });
        if last.is_ok() {
            break;
        }
    }
    last
}

/// The plan of a run, recorded ([`choices`]). The block, which can move the last
/// digits, comes from the numeric budget; `live_bytes` decides the rest, and
/// halves the block further only when the run would otherwise be refused.
fn plan_run(
    shape: Adc2Shape,
    explicit: Option<usize>,
    live_bytes: usize,
) -> Result<Adc2Plan, FerricError> {
    const SITE: &str = "adc2-orbital-block";
    let numeric = resolve_numeric_budget(explicit);
    let full = orbital_block(shape.no, shape.nv);
    let want = budget_block(&shape, numeric.bytes)?;
    let block = fitting_block(&shape, live_bytes, want, least_tier()?);
    let run = plan_at(shape, live_bytes, block)?;
    let chosen = format!(
        "ADC(2): products over blocks of {} of {} occupied orbitals",
        run.block, shape.no
    );
    if run.block < want {
        choices::record_short(SITE, chosen, numeric, &format!("blocks of {want}"));
    } else if want < full {
        let why = format!("blocks of {full} do not fit");
        choices::record_narrowed(SITE, chosen, numeric, why);
    } else {
        choices::record(SITE, chosen, numeric);
    }
    Ok(run)
}

/// What the memory plan of an [`Adc2Operator`] is charged against.
#[derive(Debug, Clone, Copy)]
pub struct Adc2Storage {
    /// Davidson subspace columns the plan charges (vectors and products each).
    pub max_space: usize,
    /// Memory budget override in bytes; `None` takes the process default.
    pub memory_budget_bytes: Option<usize>,
}

/// Occupied orbitals per GEMM of the products over `(i a)`: enough for 256 rows
/// (or columns) `i a`, or for a quarter of them all in a small basis, rounded up
/// to a power of two and never more than `no`.
pub fn orbital_block(no: usize, nv: usize) -> usize {
    let quarter = no.saturating_mul(nv).div_ceil(4);
    Grid::of_items(no, nv, quarter.min(2 * MIN_FREE_EXTENT))
        .widest()
        .max(1)
}

/// The ADC(2) singlet operator: integrals, MP1 intermediates and the
/// singles-space products `M11 x` and `M_eff(ω) x`.
pub struct Adc2Operator {
    no: usize,
    nv: usize,
    eo: Vec<f64>,
    ev: Vec<f64>,
    b_ov: ArrayD<f64>,
    b_oo: ArrayD<f64>,
    b_vv: ArrayD<f64>,
    /// `Θ[i][j,a,b]`; `None` when it is rebuilt from `b_ov` as it is read.
    theta: Option<PanelStore>,
    /// Occupied orbitals per band of `Θ` and of a product.
    band: usize,
    /// Occupied orbitals per GEMM.
    block: usize,
    /// `Ξ + Ξᵀ` (`no × no`).
    x_oo: ArrayD<f64>,
    /// `Υ + Υᵀ` (`nv × nv`).
    x_vv: ArrayD<f64>,
    e_mp2: f64,
    _charge: ferric_core::memory::pool::Reservation,
}

/// What one folded product returns besides `M_eff(ω) x`.
struct Folded {
    sigma: ArrayD<f64>,
    /// `⟨y, G y⟩`, `y = (ω − D)⁻¹ M21 x`: `−θ'(ω)` for unit `x`.
    doubles_norm: f64,
}

impl Adc2Operator {
    /// Build the operator over the active space `frozen_core..nocc` ×
    /// virtuals. `storage` is the Davidson subspace size the plan charges and
    /// the budget it is checked against.
    ///
    /// # Errors
    ///
    /// A non-restricted reference, an odd electron count, a memory plan that
    /// does not fit, or an integral failure.
    pub fn new(
        mol: &Molecule,
        obs: &PreparedBasis,
        dfbs: &PreparedBasis,
        op: Operator,
        rhf: &ScfResult,
        frozen_core: usize,
        storage: Adc2Storage,
    ) -> Result<Self, FerricError> {
        let Adc2Storage {
            max_space,
            memory_budget_bytes,
        } = storage;
        if !matches!(rhf.spin, ferric_scf::Spin::Restricted) {
            return Err(FerricError::General(
                "ADC(2) singlets need a closed-shell RHF reference".into(),
            ));
        }
        crate::helpers::require_converged_reference(rhf)?;
        ferric_scf::occupations::check_perturbative_reference(mol, rhf, frozen_core, "ADC(2)")?;
        let (nocc_total, nmo) = crate::helpers::closed_shell_counts(mol, rhf)?;
        let no = active_occ(nocc_total, frozen_core)?;
        let nv = nmo - nocc_total;
        if nv == 0 {
            return Err(FerricError::General(
                "ADC(2): the basis has no virtual orbitals".into(),
            ));
        }
        let shape = Adc2Shape {
            no,
            nv,
            nbas: obs.nbasis(),
            naux: dfbs.nbasis(),
            max_space,
        };
        let pool = ferric_core::memory::pool::global();
        let budget = ladder_budget_bytes(memory_budget_bytes, pool.as_ref());
        let Adc2Plan {
            mut plan,
            ao,
            theta: theta_tier,
            band,
            block,
        } = plan_run(shape, memory_budget_bytes, budget)?;
        if let Some(p) = &pool {
            plan = plan.with_pool(p);
        }
        let charge = plan.commit()?;

        let eps = rhf.eps_r();
        let c = rhf.mos_r();
        let c_occ = c.slice(s![.., frozen_core..nocc_total]).to_owned();
        let c_vir = c.slice(s![.., nocc_total..nmo]).to_owned();
        let eo: Vec<f64> = (frozen_core..nocc_total).map(|p| eps[p]).collect();
        let ev: Vec<f64> = (nocc_total..nmo).map(|p| eps[p]).collect();

        let ri = DressedRi::with_tier(op, obs, dfbs, ao)?;
        let (b_ov, b_oo, b_vv) = ri_ov_oo_vv(&ri, &c_occ, &c_vir)?;
        drop(ri);
        let mut opr = Self {
            no,
            nv,
            eo,
            ev,
            b_ov: b_ov.into_inner(),
            b_oo: b_oo.into_inner(),
            b_vv: b_vv.into_inner(),
            theta: None,
            band,
            block,
            x_oo: ArrayD::zeros(IxDyn(&[no, no])),
            x_vv: ArrayD::zeros(IxDyn(&[nv, nv])),
            e_mp2: 0.0,
            _charge: charge,
        };
        opr.build_theta(theta_tier)?;
        Ok(opr)
    }

    /// Form `Θ` a band at a time, storing it unless `tier` is `Recompute`, and
    /// from `E^P_ia = Σ_kb Θ_ikab B^P_kb` the contractions with `(ia|jb)`:
    /// `Ξ_ij = −½ Σ_Pa E^P_ia B^P_ja`, `Υ_ab = −½ Σ_Pi E^P_ib B^P_ia` and
    /// `E(MP2) = Σ_Pia E^P_ia B^P_ia`.
    fn build_theta(&mut self, tier: Tier) -> Result<(), FerricError> {
        let (no, nv) = (self.no, self.nv);
        let mut store = match tier {
            Tier::Recompute => None,
            _ => Some(PanelStore::new(
                no,
                no * nv * nv,
                THETA_LABEL,
                &Residency {
                    tier,
                    panel_rows: self.band,
                },
            )?),
        };
        let mut e = ArrayD::<f64>::zeros(self.b_ov.raw_dim());
        for (i0, w) in self.bands() {
            let theta = self.form_theta(i0, w)?;
            self.e_rows("ikab,Pkb->Pia", (i0, w), &theta, &mut e)?;
            if let Some(st) = &mut store {
                st.write_rows(i0, theta.as_slice().expect("fresh array"))?;
            }
        }
        if let Some(st) = &mut store {
            st.finish_writes()?;
        }
        self.theta = store;
        let xi = ein("Pia,Pja->ij", &e, &self.b_ov)? * -0.5;
        let ups = ein("Pia,Pib->ab", &self.b_ov, &e)? * -0.5;
        self.x_oo = &xi + &perm(&xi, &[1, 0]);
        self.x_vv = &ups + &perm(&ups, &[1, 0]);
        self.e_mp2 = e.iter().zip(self.b_ov.iter()).map(|(x, y)| x * y).sum();
        Ok(())
    }

    /// The blocks of the first occupied index, one GEMM each.
    fn blocks(&self) -> Grid {
        Grid::new(self.no, self.block)
    }

    /// The bands `(first, width)` of the first occupied index.
    fn bands(&self) -> impl Iterator<Item = (usize, usize)> + 'static {
        let (no, band) = (self.no, self.band.max(1));
        (0..no).step_by(band).map(move |i0| (i0, band.min(no - i0)))
    }

    /// `E[P, i, a]` of the band `(i0, w)` from its rows `g[i, ..]` and `B_ov`
    /// under `spec`, one product per orbital block.
    fn e_rows(
        &self,
        spec: &str,
        (i0, w): (usize, usize),
        g: &ArrayD<f64>,
        e: &mut ArrayD<f64>,
    ) -> Result<(), FerricError> {
        for (lo, hi) in self.blocks().within(i0, i0 + w) {
            let rows = g.slice_axis(Axis(0), Slice::from(lo - i0..hi - i0));
            let part = ein(spec, &rows.to_owned(), &self.b_ov)?;
            e.slice_axis_mut(Axis(1), Slice::from(lo..hi)).assign(&part);
        }
        Ok(())
    }

    /// `half + (i↔j, a↔b)` for the band `(i0, w)`, `half_ijab = Σ_P H^P_ia
    /// B^P_jb`, built from one GEMM per pair of orbital blocks. The full band
    /// forms each once; a narrower one forms those of its rows and of its columns.
    fn symmetric_pairs(
        &self,
        h: &ArrayD<f64>,
        (i0, w): (usize, usize),
    ) -> Result<ArrayD<f64>, FerricError> {
        let (no, nv) = (self.no, self.nv);
        let blocks = self.blocks();
        let half = |i: (usize, usize), j: (usize, usize)| {
            let hi = Self::band_of(h, i.0, i.1 - i.0);
            let bj = Self::band_of(&self.b_ov, j.0, j.1 - j.0);
            ein("Pia,Pjb->ijab", &hi, &bj)
        };
        let mut y = ArrayD::<f64>::zeros(IxDyn(&[w, no, nv, nv]));
        for i in blocks.within(i0, i0 + w) {
            for j in blocks.blocks() {
                y.slice_mut(s![i.0 - i0..i.1 - i0, j.0..j.1, .., ..])
                    .assign(&half(i, j)?);
            }
        }
        if w == no {
            return Ok(&y + &perm(&y, &[1, 0, 3, 2]));
        }
        for i in blocks.within(i0, i0 + w) {
            for j in blocks.blocks() {
                let mut part = y.slice_mut(s![i.0 - i0..i.1 - i0, j.0..j.1, .., ..]);
                part += &perm(&half(j, i)?, &[1, 0, 3, 2])
                    .into_dimensionality::<ndarray::Ix4>()
                    .expect("[i,j,a,b]");
            }
        }
        Ok(y)
    }

    /// `x[P, i0..i0+w, a]` of a `[P,i,a]` tensor.
    fn band_of(x: &ArrayD<f64>, i0: usize, w: usize) -> ArrayD<f64> {
        x.slice_axis(Axis(1), Slice::from(i0..i0 + w))
            .as_standard_layout()
            .into_owned()
    }

    /// `Θ[i0..i0+w, j, a, b]` from `B_ov`.
    fn form_theta(&self, i0: usize, w: usize) -> Result<ArrayD<f64>, FerricError> {
        let mut t = ArrayD::<f64>::zeros(IxDyn(&[w, self.no, self.nv, self.nv]));
        for (lo, hi) in self.blocks().within(i0, i0 + w) {
            // One block beside the band; the GEMM gives [i,a,j,b].
            let part = einsum_dyn(
                "Pia,Pjb->iajb",
                self.b_ov.slice_axis(Axis(1), Slice::from(lo..hi)),
                self.b_ov.view(),
                1.0,
            )
            .map_err(|e| FerricError::General(format!("ADC(2) theta: {e}")))?;
            t.slice_axis_mut(Axis(0), Slice::from(lo - i0..hi - i0))
                .assign(&part.view().permuted_axes(IxDyn(&[0, 2, 1, 3])));
        }
        for (k, val) in t.indexed_iter_mut() {
            *val /= self.eo[i0 + k[0]] + self.eo[k[1]] - self.ev[k[2]] - self.ev[k[3]];
        }
        // 2t − t_ba in place: one band, inside what the plan charges.
        let nv = self.nv;
        let flat = t.as_slice_mut().expect("GEMM output is contiguous");
        for block in flat.chunks_exact_mut(nv * nv) {
            for a in 0..nv {
                for b in a + 1..nv {
                    let (p, q) = (block[a * nv + b], block[b * nv + a]);
                    block[a * nv + b] = 2.0 * p - q;
                    block[b * nv + a] = 2.0 * q - p;
                }
            }
        }
        Ok(t)
    }

    /// `f(i0, Θ[i0..i0+w, j, a, b])` over every band; from disk the next band is
    /// read meanwhile.
    fn each_theta(
        &self,
        mut f: impl FnMut(usize, ArrayViewD<'_, f64>) -> Result<(), FerricError>,
    ) -> Result<(), FerricError> {
        let Some(st) = &self.theta else {
            for (i0, w) in self.bands() {
                f(i0, self.form_theta(i0, w)?.view())?;
            }
            return Ok(());
        };
        // The store's panels are the bands.
        st.for_each_panel(|i0, rows| {
            let dims = [rows.nrows(), self.no, self.nv, self.nv];
            let rows = rows
                .into_shape_with_order(IxDyn(&dims))
                .map_err(|e| FerricError::General(format!("ADC(2) theta: {e}")))?;
            f(i0, rows)
        })
    }

    /// `(no, nv)`: active occupied and virtual counts.
    pub fn sizes(&self) -> (usize, usize) {
        (self.no, self.nv)
    }

    /// RI-MP2 correlation energy `Σ Θ_ijab (ia|jb)` of the same amplitudes.
    pub fn mp2_correlation_energy(&self) -> f64 {
        self.e_mp2
    }

    /// The MP1 amplitudes `t[i,j,a,b]`, recovered from `Θ = 2t − t_ba` as
    /// `t = (2Θ + Θ_ba)/3`: a `no² nv²` tensor the plan does not charge.
    ///
    /// # Errors
    ///
    /// `Θ` could not be read back.
    pub fn mp1_amplitudes(&self) -> Result<ndarray::Array4<f64>, FerricError> {
        let mut t = ndarray::Array4::<f64>::zeros((self.no, self.no, self.nv, self.nv));
        self.each_theta(|i0, theta| {
            let swapped = theta.view().permuted_axes(IxDyn(&[0, 1, 3, 2]));
            let part = (&(&theta * 2.0) + &swapped) / 3.0;
            t.slice_mut(s![i0..i0 + part.shape()[0], .., .., ..])
                .assign(&part);
            Ok(())
        })?;
        Ok(t)
    }

    /// Orbital-energy differences `ε_a − ε_i`, flattened `ia` (the
    /// preconditioner diagonal).
    pub fn delta_eps(&self) -> Array1<f64> {
        let mut d = Array1::<f64>::zeros(self.no * self.nv);
        for i in 0..self.no {
            for a in 0..self.nv {
                d[i * self.nv + a] = self.ev[a] - self.eo[i];
            }
        }
        d
    }

    /// `Σ_P B^P_ia Σ_jb B^P_jb x_jb − ½ Σ_P Σ_j (Σ_b B^P_ib x_jb) B^P_ja`:
    /// `K' x` with `K'_{ia,jb} = (ia|jb) − ½ (ib|ja)`, and the Coulomb part
    /// `J x` on its own.
    fn k_prime(&self, x: &ArrayD<f64>) -> Result<(ArrayD<f64>, ArrayD<f64>), FerricError> {
        let g = ein("Pjb,jb->P", &self.b_ov, x)?;
        let j = ein("Pia,P->ia", &self.b_ov, &g)?;
        let r = ein("Pib,jb->Pij", &self.b_ov, x)?;
        let k = ein("Pij,Pja->ia", &r, &self.b_ov)?;
        let kp = &j - &(k * 0.5);
        Ok((j, kp))
    }

    /// Vectors that share a pass over `Θ`: at most [`M11_VECTORS`], and no more
    /// than have room (six `no nv` matrices each) in the two `naux no nv` factors
    /// the plan charges a product, which do not exist during the pass. From the
    /// shape alone: the width of a GEMM can move a bit.
    fn vectors_per_pass(&self) -> usize {
        M11_VECTORS.min(self.b_ov.shape()[0] / 3).max(1)
    }

    /// `M11 x` for the columns `ks` of `x`, into the same columns of `out`: one
    /// pass over `Θ`, one GEMM per orbital block over all the vectors.
    fn m11_into(
        &self,
        x: ndarray::ArrayView2<f64>,
        ks: std::ops::Range<usize>,
        out: &mut ndarray::Array2<f64>,
    ) -> Result<(), FerricError> {
        let (no, nv, n) = (self.no, self.nv, ks.len());
        // (x, K' x) of every vector, and the same two times Θ.
        let mut right = ArrayD::<f64>::zeros(IxDyn(&[no, nv, 2 * n]));
        for (m, k) in ks.clone().enumerate() {
            let x = self.unflatten(x.column(k))?;
            // CIS: (ε_a − ε_i) x_ia + 2 (ia|jb) x_jb − (ij|ab) x_jb.
            let (j, kp) = self.k_prime(&x)?;
            let q = ein("Pab,jb->Pja", &self.b_vv, &x)?;
            let kx = ein("Pij,Pja->ia", &self.b_oo, &q)?;
            let mut sigma = &(j * 2.0) - &kx;
            for ((ia, s), x) in sigma.indexed_iter_mut().zip(&x) {
                *s += (self.ev[ia[1]] - self.eo[ia[0]]) * x;
            }
            // δ_ab (Ξ + Ξᵀ)_ij x_jb + δ_ij x_ib (Υ + Υᵀ)_ba.
            sigma += &ein("ij,ja->ia", &self.x_oo, &x)?;
            sigma += &ein("ib,ba->ia", &x, &self.x_vv)?;
            out.column_mut(k).assign(&flatten(sigma));
            right.index_axis_mut(Axis(2), m).assign(&x);
            right.index_axis_mut(Axis(2), n + m).assign(&kp);
        }
        let mut dressed = ArrayD::<f64>::zeros(right.raw_dim());
        self.each_theta(|i0, theta| {
            let i1 = i0 + theta.shape()[0];
            for (lo, hi) in self.blocks().within(i0, i1) {
                einsum_dyn_into(
                    "ijab,jbn->ian",
                    theta.slice_axis(Axis(0), Slice::from(lo - i0..hi - i0)),
                    right.view(),
                    dressed.slice_axis_mut(Axis(0), Slice::from(lo..hi)),
                    1.0,
                    0.0,
                )
                .map_err(|e| FerricError::General(format!("ADC(2) theta product: {e}")))?;
            }
            Ok(())
        })?;
        drop(right);
        // Θ K' x + K' Θ x (Θ is symmetric as an (ia, jb) matrix).
        for (m, k) in ks.enumerate() {
            let (_, kps) = self.k_prime(&dressed.index_axis(Axis(2), m).to_owned())?;
            let both = &kps + &dressed.index_axis(Axis(2), n + m);
            let mut sigma = out.column_mut(k);
            sigma += &flatten(both);
        }
        Ok(())
    }

    /// `M11 x` for every column of `x`, [`vectors_per_pass`](Self::vectors_per_pass)
    /// to a pass.
    fn m11(&self, x: ndarray::ArrayView2<f64>) -> Result<ndarray::Array2<f64>, FerricError> {
        let mut out = ndarray::Array2::<f64>::zeros(x.raw_dim());
        let step = self.vectors_per_pass();
        for k0 in (0..x.ncols()).step_by(step) {
            self.m11_into(x, k0..(k0 + step).min(x.ncols()), &mut out)?;
        }
        Ok(out)
    }

    /// `M11 x + M21ᵀ G (ω − D)⁻¹ M21 x` and `⟨y, G y⟩`.
    /// `sigma` is `M11 x`.
    fn folded(
        &self,
        x: &ArrayD<f64>,
        mut sigma: ArrayD<f64>,
        omega: f64,
    ) -> Result<Folded, FerricError> {
        let (no, nv) = (self.no, self.nv);
        // H^P_ia = Σ_c x_ic B^P_ca − Σ_k B^P_ik x_ka.
        let h = &ein("ic,Pca->Pia", x, &self.b_vv)? - &ein("Pik,ka->Pia", &self.b_oo, x)?;
        let mut e = ArrayD::<f64>::zeros(self.b_ov.raw_dim());
        let mut min_gap = f64::INFINITY;
        let mut doubles_norm = 0.0;
        for (i0, w) in self.bands() {
            // u_ijab = Σ_P H^P_ia B^P_jb + (i↔j, a↔b).
            let mut y = self.symmetric_pairs(&h, (i0, w))?;
            for i in 0..w {
                for j in 0..no {
                    for a in 0..nv {
                        for b in 0..nv {
                            let den =
                                omega - (self.ev[a] + self.ev[b] - self.eo[i0 + i] - self.eo[j]);
                            min_gap = min_gap.min(den.abs());
                            y[[i, j, a, b]] /= den;
                        }
                    }
                }
            }
            let gy = &y - &(perm(&y, &[0, 1, 3, 2]) * 0.5);
            // Each `i` on its own, so the band does not group the sum.
            for (y, gy) in y.outer_iter().zip(gy.outer_iter()) {
                doubles_norm += y.iter().zip(gy.iter()).map(|(p, q)| p * q).sum::<f64>();
            }
            drop(y);
            // E^P_ic = Σ_jd (G y)_ijcd B^P_jd.
            self.e_rows("ijcd,Pjd->Pic", (i0, w), &gy, &mut e)?;
        }
        if min_gap < POLE_FLOOR {
            return Err(FerricError::General(format!(
                "ADC(2): ω = {omega:.10} Ha lies within {min_gap:.1e} Ha of a doubles \
                 energy ε_a + ε_b − ε_i − ε_j; the folded singles problem is singular there"
            )));
        }
        // M21ᵀ (G y): 2 Σ_P [Σ_c E^P_ic B^P_ac − Σ_k B^P_ki E^P_ka].
        let back = &ein("Pic,Pac->ia", &e, &self.b_vv)? - &ein("Pki,Pka->ia", &self.b_oo, &e)?;
        sigma += &(back * 2.0);
        Ok(Folded {
            sigma,
            doubles_norm,
        })
    }

    /// `M11 x` for a flattened `x` (length `no·nv`, `ia` row-major).
    ///
    /// # Errors
    ///
    /// A wrong vector length or a contraction failure.
    pub fn apply_m11(&self, x: ndarray::ArrayView1<f64>) -> Result<Array1<f64>, FerricError> {
        let x = x.insert_axis(Axis(1));
        Ok(self.apply_m11_block(x)?.remove_axis(Axis(1)))
    }

    /// [`apply_m11`](Self::apply_m11) on every column of `x`, up to
    /// [`M11_VECTORS`] of them to a pass over `Θ`. A column agrees with its own
    /// product to round-off.
    ///
    /// # Errors
    ///
    /// As [`apply_m11`](Self::apply_m11).
    pub fn apply_m11_block(
        &self,
        x: ndarray::ArrayView2<f64>,
    ) -> Result<ndarray::Array2<f64>, FerricError> {
        self.check_rows(x.nrows())?;
        self.m11(x)
    }

    /// `M_eff(ω) x` for every column of `x`, with the passes over `Θ` of
    /// [`apply_m11_block`](Self::apply_m11_block).
    ///
    /// # Errors
    ///
    /// As [`apply_folded`](Self::apply_folded).
    pub fn apply_folded_block(
        &self,
        x: ndarray::ArrayView2<f64>,
        omega: f64,
    ) -> Result<ndarray::Array2<f64>, FerricError> {
        let mut out = self.apply_m11_block(x)?;
        for (x, mut sigma) in x.columns().into_iter().zip(out.columns_mut()) {
            let m11 = self.unflatten(sigma.view())?;
            let f = self.folded(&self.unflatten(x)?, m11, omega)?;
            sigma.assign(&flatten(f.sigma));
        }
        Ok(out)
    }

    /// `M_eff(ω) x` for a flattened `x`, and `⟨y, G y⟩`.
    ///
    /// # Errors
    ///
    /// A wrong vector length, ω on a doubles pole, or a contraction failure.
    pub fn apply_folded(
        &self,
        x: ndarray::ArrayView1<f64>,
        omega: f64,
    ) -> Result<(Array1<f64>, f64), FerricError> {
        let sigma = self.unflatten(self.apply_m11(x)?.view())?;
        let f = self.folded(&self.unflatten(x)?, sigma, omega)?;
        Ok((flatten(f.sigma), f.doubles_norm))
    }

    /// The doubles diagonal `D` as a flat `no·no·nv·nv` array (`ijab`).
    pub fn doubles_diagonal(&self) -> Array1<f64> {
        let (no, nv) = (self.no, self.nv);
        let mut d = Array1::<f64>::zeros(no * no * nv * nv);
        let mut k = 0;
        for i in 0..no {
            for j in 0..no {
                for a in 0..nv {
                    for b in 0..nv {
                        d[k] = self.ev[a] + self.ev[b] - self.eo[i] - self.eo[j];
                        k += 1;
                    }
                }
            }
        }
        d
    }

    /// `M21 x` as a flat `ijab` array (test oracle).
    ///
    /// # Errors
    ///
    /// A wrong vector length or a contraction failure.
    pub fn apply_m21(&self, x: ndarray::ArrayView1<f64>) -> Result<Array1<f64>, FerricError> {
        let xd = self.unflatten(x)?;
        let h = &ein("ic,Pca->Pia", &xd, &self.b_vv)? - &ein("Pik,ka->Pia", &self.b_oo, &xd)?;
        let half = ein("Pia,Pjb->ijab", &h, &self.b_ov)?;
        let u = &half + &perm(&half, &[1, 0, 3, 2]);
        Ok(u.iter().copied().collect())
    }

    fn check_rows(&self, n: usize) -> Result<(), FerricError> {
        if n != self.no * self.nv {
            return Err(FerricError::General(format!(
                "ADC(2) product: vector length {n} != {}",
                self.no * self.nv
            )));
        }
        Ok(())
    }

    fn unflatten(&self, x: ndarray::ArrayView1<f64>) -> Result<ArrayD<f64>, FerricError> {
        self.check_rows(x.len())?;
        x.to_owned()
            .into_shape_with_order(IxDyn(&[self.no, self.nv]))
            .map_err(|e| FerricError::General(format!("ADC(2) reshape: {e}")))
    }
}

/// Most vectors that share a pass over `Θ`: 64 columns to a GEMM.
pub const M11_VECTORS: usize = 32;

/// Smallest `|ω − D_ijab|` the folded product divides by.
const POLE_FLOOR: f64 = 1e-6;

fn flatten(x: ArrayD<f64>) -> Array1<f64> {
    x.iter().copied().collect()
}

/// [`adc2_singlets`] on the system `aux` was prepared on (see
/// [`PreparedAux`]): `rhf` is checked against that system first.
///
/// # Errors
///
/// See [`adc2_singlets`].
pub fn adc2_singlets_on(
    aux: &PreparedAux<'_>,
    rhf: &ScfResult,
    frozen_core: usize,
    cfg: &Adc2Config,
) -> Result<Adc2Result, FerricError> {
    let sys = aux.system();
    aux.check_reference(rhf)?;
    adc2_singlets(
        sys.mol(),
        sys.basis(),
        aux.basis(),
        sys.op(),
        rhf,
        frozen_core,
        cfg,
    )
}

/// The lowest `cfg.n_roots` strict ADC(2) singlet excitation energies.
///
/// # Errors
///
/// See [`Adc2Operator::new`]; `n_roots == 0`; a root whose Davidson or
/// Newton iteration does not converge; ω on a doubles pole.
pub fn adc2_singlets(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    frozen_core: usize,
    cfg: &Adc2Config,
) -> Result<Adc2Result, FerricError> {
    if cfg.n_roots == 0 {
        return Err(FerricError::General(
            "ADC(2): n_roots must be at least 1".into(),
        ));
    }
    // The space the plan charges: the TDA solver's default for n_roots.
    let n_guess = (2 * cfg.n_roots).max(cfg.n_roots + 8);
    let space = cfg
        .max_space
        .unwrap_or((n_guess + 10 * cfg.n_roots).max(50));
    let opr = Adc2Operator::new(
        mol,
        obs,
        dfbs,
        op,
        rhf,
        frozen_core,
        Adc2Storage {
            max_space: space,
            memory_budget_bytes: cfg.memory_budget_bytes,
        },
    )?;
    let (no, nv) = opr.sizes();
    let nov = no * nv;
    if cfg.n_roots > nov {
        return Err(FerricError::General(format!(
            "ADC(2): n_roots = {} exceeds the {nov} singles",
            cfg.n_roots
        )));
    }
    let diag = opr.delta_eps();
    let settings = DavidsonSettings {
        conv_tol: cfg.conv_tol,
        max_iter: cfg.max_iter,
        max_space: cfg.max_space,
    };
    let mut products = 0usize;

    // Newton starting points: the roots of M11 alone (no doubles coupling).
    let start = {
        let apply =
            |v: &Array2<f64>| -> Result<Array2<f64>, FerricError> { opr.apply_m11_block(v.view()) };
        let sol = davidson_tda(apply, &diag, cfg.n_roots, &settings)?;
        products += sol.products;
        sol.eigenvalues
    };

    let mut energies = Vec::with_capacity(cfg.n_roots);
    let mut singles = Vec::with_capacity(cfg.n_roots);
    let mut weights = Vec::with_capacity(cfg.n_roots);
    let mut residuals = Vec::with_capacity(cfg.n_roots);
    let mut newton_its = Vec::with_capacity(cfg.n_roots);
    let mut nonpositive_roots = Vec::new();
    for n in 0..cfg.n_roots {
        let mut omega = start[n];
        let mut converged = None;
        for it in 1..=cfg.max_newton {
            let w = omega;
            let apply = |v: &Array2<f64>| -> Result<Array2<f64>, FerricError> {
                opr.apply_folded_block(v.view(), w)
            };
            let sol = davidson_tda(apply, &diag, n + 1, &settings)?;
            products += sol.products;
            let theta = sol.eigenvalues[n];
            let x = sol.vectors.column(n).to_owned();
            let (_, dnorm) = opr.apply_folded(x.view(), omega)?;
            products += 1;
            let slope = -dnorm / x.dot(&x);
            let step = (theta - omega) / (1.0 - slope);
            if (theta - omega).abs() <= cfg.omega_tol {
                if n == 0 {
                    nonpositive_roots = sol.nonpositive;
                }
                converged = Some((theta, x, slope, sol.residuals[n], it));
                break;
            }
            omega += step;
        }
        let (w, x, slope, res, its) = converged.ok_or_else(|| {
            FerricError::General(format!(
                "ADC(2): root {n} did not converge in {} Newton iterations (last ω = {omega:.10} Ha)",
                cfg.max_newton
            ))
        })?;
        let weight = 1.0 / (1.0 - slope);
        // Whole vector unit norm in the spin-orbital metric: 2‖x‖² = weight.
        let scale = (weight / (2.0 * x.dot(&x))).sqrt();
        let xm = (x * scale)
            .into_shape_with_order((no, nv))
            .map_err(|e| FerricError::General(format!("ADC(2) reshape: {e}")))?;
        energies.push(w);
        singles.push(xm.into_dimensionality::<Ix2>().expect("rank 2"));
        weights.push(weight);
        residuals.push(res);
        newton_its.push(its);
    }
    ferric_core::davidson::warn_nonpositive("ADC(2)", &nonpositive_roots, true);
    Ok(Adc2Result {
        excitation_energies: energies,
        nonpositive_roots,
        singles,
        singles_weight: weights,
        residuals,
        newton_iterations: newton_its,
        products,
        mp2_correlation_energy: opr.mp2_correlation_energy(),
    })
}

/// The certificate of an `adc2` run: grade from
/// `ferric_core::certificate::METHOD_KIND_GRADES` folded with the SCF
/// reference, the RI basis and the frozen core.
pub fn adc2_certificate(
    reference: &ferric_core::certificate::Certificate,
    aux: &str,
    frozen_core: usize,
    result: &Adc2Result,
) -> ferric_core::certificate::Certificate {
    let mut c = ferric_core::certificate::Certificate::for_post_scf("adc2", reference)
        .with_ri(aux)
        .with_frozen_core(frozen_core);
    let roots = &result.nonpositive_roots;
    if let Some(text) = ferric_core::davidson::nonpositive_text("ADC(2)", roots, true) {
        c.push_warning(text);
    }
    c
}
