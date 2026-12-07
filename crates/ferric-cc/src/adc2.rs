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
//! ([`ferric_tddft::davidson::davidson_tda`]) and
//! `θ_n'(ω) = −⟨y, G y⟩` with `y = (ω − D)⁻¹ M21 x` for unit `x`. Since
//! `θ' ≤ 0` the Newton step `(θ − ω)/(1 − θ')` never divides by less than 1.
//! The doubles are never stored between products: one product holds `u`, `y`
//! and `G y` (`3 no² nv²`) and the work is `O(no² nv² naux)`, the RI-CC2
//! scaling. The singles weight of a converged root is `1/(1 − θ')`.
//!
//! # What is not here
//!
//! No transition moments (so no oscillator strengths), no triplets, no
//! ADC(2)-x (its first-order doubles-doubles block, with the `vvvv` ladder,
//! breaks the folding) and no ADC(3). Closed-shell RHF reference only.

use crate::eom_ccsd::{ein, perm, theta_of};
use ferric_core::memory::plan::{Lifetime, MemoryPlan};
use ferric_core::mol::Molecule;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mp2::mo_transform::{transform_3center_oo, transform_3center_ov, transform_3center_vv};
use ferric_mp2::rimp2::{active_occ, cholesky_inverse_sqrt};
use ferric_mp2::spinorbital::build_b;
use ferric_scf::PreparedAux;
use ferric_scf::ScfResult;
use ferric_tddft::davidson::{davidson_tda, DavidsonSettings};
use ferric_tensors::Axis;
use ndarray::{s, Array1, Array2, ArrayD, Ix2, IxDyn};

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

/// The ADC(2) memory plan (elements of f64).
///
/// Resident: the RI blocks, `Θ` (`no² nv²`) and the Davidson vectors and
/// products (`2·max_space·no·nv`). Transient: the AO 3-index tensor, the
/// setup (`(ia|jb)` and `t`, `2 no² nv²`) and one product (`u`, `y`, `G y`,
/// `3 no² nv²`, plus two `naux no nv` dressed factors).
pub fn adc2_memory_plan(shape: Adc2Shape, budget_bytes: usize) -> MemoryPlan {
    let Adc2Shape {
        no,
        nv,
        nbas,
        naux,
        max_space,
    } = shape;
    let oovv = no.saturating_pow(2).saturating_mul(nv.saturating_pow(2));
    let nov = no.saturating_mul(nv);
    let mut plan =
        MemoryPlan::with_budget_bytes(budget_bytes, format!("ADC(2) singlets (no={no}, nv={nv})"));
    plan.reserve(
        "eri3_ao (P|mn)",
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
    plan.reserve("theta = 2t - t_ba", oovv, Lifetime::Resident);
    plan.reserve(
        "Davidson vectors and products (2 x max_space x no nv)",
        nov.saturating_mul(max_space).saturating_mul(2),
        Lifetime::Resident,
    );
    plan.reserve(
        "setup: (ia|jb) and t",
        oovv.saturating_mul(2),
        Lifetime::Transient,
    );
    plan.reserve(
        "one product: u, y, G y and two dressed RI factors",
        oovv.saturating_mul(3)
            .saturating_add(naux.saturating_mul(nov).saturating_mul(2)),
        Lifetime::Transient,
    );
    plan
}

/// What the memory plan of an [`Adc2Operator`] is charged against.
#[derive(Debug, Clone, Copy)]
pub struct Adc2Storage {
    /// Davidson subspace columns the plan charges (vectors and products each).
    pub max_space: usize,
    /// Memory budget override in bytes; `None` takes the process default.
    pub memory_budget_bytes: Option<usize>,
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
    theta: ArrayD<f64>,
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
        let mut budget = ferric_core::memory::resolve_budget_bytes(memory_budget_bytes);
        if let Some(p) = &pool {
            budget = budget.min(p.available_bytes());
        }
        let mut plan = adc2_memory_plan(shape, budget);
        plan.check()?;
        if let Some(p) = pool {
            plan = plan.with_pool(&p);
        }
        let charge = plan.commit()?;

        let eps = rhf.eps_r();
        let c = rhf.mos_r();
        let c_occ = c.slice(s![.., frozen_core..nocc_total]).to_owned();
        let c_vir = c.slice(s![.., nocc_total..nmo]).to_owned();
        let eo: Vec<f64> = (frozen_core..nocc_total).map(|p| eps[p]).collect();
        let ev: Vec<f64> = (nocc_total..nmo).map(|p| eps[p]).collect();

        let v2c = ferric_integrals::threeindex::coulomb_metric_2c(op, dfbs)?;
        let v_inv_sqrt = cholesky_inverse_sqrt(&v2c)?;
        let eri3_ao = ferric_integrals::threeindex::eri3_tensor(op, obs, dfbs)?;
        use Axis::{O, V};
        let b_ov = build_b(
            &transform_3center_ov(&eri3_ao, &c_occ, &c_vir),
            &v_inv_sqrt,
            O,
            V,
        )
        .into_inner();
        let b_oo = build_b(&transform_3center_oo(&eri3_ao, &c_occ), &v_inv_sqrt, O, O).into_inner();
        let b_vv = build_b(&transform_3center_vv(&eri3_ao, &c_vir), &v_inv_sqrt, V, V).into_inner();
        drop(eri3_ao);

        // v[i,j,a,b] = (ia|jb); t = v / (ε_i + ε_j − ε_a − ε_b).
        let v = ein("Pia,Pjb->ijab", &b_ov, &b_ov)?;
        let mut t = v.clone();
        for (idx, val) in t.indexed_iter_mut() {
            *val /= eo[idx[0]] + eo[idx[1]] - ev[idx[2]] - ev[idx[3]];
        }
        let theta = theta_of(&t);
        drop(t);
        let e_mp2 = theta.iter().zip(v.iter()).map(|(x, y)| x * y).sum::<f64>();
        // Ξ_ij = −½ Σ_kab Θ_ikab (ja|kb) = −½ Σ Θ[i,k,a,b] v[j,k,a,b].
        let xi = ein("ikab,jkab->ij", &theta, &v)? * -0.5;
        // Υ_ab = −½ Σ_ijc Θ_ijbc (ia|jc) = −½ Σ Θ[i,j,b,c] v[i,j,a,c].
        let ups = ein("ijbc,ijac->ab", &theta, &v)? * -0.5;
        drop(v);
        let x_oo = &xi + &perm(&xi, &[1, 0]);
        let x_vv = &ups + &perm(&ups, &[1, 0]);
        Ok(Self {
            no,
            nv,
            eo,
            ev,
            b_ov,
            b_oo,
            b_vv,
            theta,
            x_oo,
            x_vv,
            e_mp2,
            _charge: charge,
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
    /// `t = (2Θ + Θ_ba)/3`.
    pub fn mp1_amplitudes(&self) -> ndarray::Array4<f64> {
        let t = (&(&self.theta * 2.0) + &perm(&self.theta, &[0, 1, 3, 2])) / 3.0;
        t.into_dimensionality::<ndarray::Ix4>().expect("rank 4")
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

    /// `M11 x` for `x[i,a]`.
    fn m11(&self, x: &ArrayD<f64>) -> Result<ArrayD<f64>, FerricError> {
        let (no, nv) = (self.no, self.nv);
        let mut out = ArrayD::<f64>::zeros(IxDyn(&[no, nv]));
        for i in 0..no {
            for a in 0..nv {
                out[[i, a]] = (self.ev[a] - self.eo[i]) * x[[i, a]];
            }
        }
        // CIS: 2 (ia|jb) x_jb − (ij|ab) x_jb.
        let (j, kp) = self.k_prime(x)?;
        let q = ein("Pab,jb->Pja", &self.b_vv, x)?;
        let kx = ein("Pij,Pja->ia", &self.b_oo, &q)?;
        out = out + &(j * 2.0) - &kx;
        // Θ K' x + K' Θ x (Θ is symmetric as an (ia, jb) matrix).
        out += &ein("ijab,jb->ia", &self.theta, &kp)?;
        let s = ein("ijab,jb->ia", &self.theta, x)?;
        let (_, kps) = self.k_prime(&s)?;
        out += &kps;
        // δ_ab (Ξ + Ξᵀ)_ij x_jb + δ_ij x_ib (Υ + Υᵀ)_ba.
        out += &ein("ij,ja->ia", &self.x_oo, x)?;
        out += &ein("ib,ba->ia", x, &self.x_vv)?;
        Ok(out)
    }

    /// `M11 x + M21ᵀ G (ω − D)⁻¹ M21 x` and `⟨y, G y⟩`.
    fn folded(&self, x: &ArrayD<f64>, omega: f64) -> Result<Folded, FerricError> {
        let (no, nv) = (self.no, self.nv);
        let mut sigma = self.m11(x)?;
        // H^P_ia = Σ_c x_ic B^P_ca − Σ_k B^P_ik x_ka.
        let h = &ein("ic,Pca->Pia", x, &self.b_vv)? - &ein("Pik,ka->Pia", &self.b_oo, x)?;
        // u_ijab = Σ_P H^P_ia B^P_jb + (i↔j, a↔b).
        let half = ein("Pia,Pjb->ijab", &h, &self.b_ov)?;
        let mut y = &half + &perm(&half, &[1, 0, 3, 2]);
        drop(half);
        let mut min_gap = f64::INFINITY;
        for i in 0..no {
            for j in 0..no {
                for a in 0..nv {
                    for b in 0..nv {
                        let den = omega - (self.ev[a] + self.ev[b] - self.eo[i] - self.eo[j]);
                        min_gap = min_gap.min(den.abs());
                        y[[i, j, a, b]] /= den;
                    }
                }
            }
        }
        if min_gap < POLE_FLOOR {
            return Err(FerricError::General(format!(
                "ADC(2): ω = {omega:.10} Ha lies within {min_gap:.1e} Ha of a doubles \
                 energy ε_a + ε_b − ε_i − ε_j; the folded singles problem is singular there"
            )));
        }
        let gy = &y - &(perm(&y, &[0, 1, 3, 2]) * 0.5);
        let doubles_norm = y.iter().zip(gy.iter()).map(|(p, q)| p * q).sum::<f64>();
        drop(y);
        // M21ᵀ (G y): 2 Σ_P [Σ_c E^P_ic B^P_ac − Σ_k B^P_ki E^P_ka],
        // E^P_ic = Σ_jd (G y)_ijcd B^P_jd.
        let e = ein("ijcd,Pjd->Pic", &gy, &self.b_ov)?;
        drop(gy);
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
        let xd = self.unflatten(x)?;
        Ok(flatten(self.m11(&xd)?))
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
        let xd = self.unflatten(x)?;
        let f = self.folded(&xd, omega)?;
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

    fn unflatten(&self, x: ndarray::ArrayView1<f64>) -> Result<ArrayD<f64>, FerricError> {
        if x.len() != self.no * self.nv {
            return Err(FerricError::General(format!(
                "ADC(2) product: vector length {} != {}",
                x.len(),
                self.no * self.nv
            )));
        }
        x.to_owned()
            .into_shape_with_order(IxDyn(&[self.no, self.nv]))
            .map_err(|e| FerricError::General(format!("ADC(2) reshape: {e}")))
    }
}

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
        let apply = |v: &Array2<f64>| -> Result<Array2<f64>, FerricError> {
            let mut out = Array2::<f64>::zeros(v.raw_dim());
            for (k, col) in v.columns().into_iter().enumerate() {
                out.column_mut(k).assign(&opr.apply_m11(col)?);
            }
            Ok(out)
        };
        let sol = davidson_tda(apply, &diag, cfg.n_roots, &settings)?;
        products += sol.products;
        sol.eigenvalues
    };

    let mut energies = Vec::with_capacity(cfg.n_roots);
    let mut singles = Vec::with_capacity(cfg.n_roots);
    let mut weights = Vec::with_capacity(cfg.n_roots);
    let mut residuals = Vec::with_capacity(cfg.n_roots);
    let mut newton_its = Vec::with_capacity(cfg.n_roots);
    for n in 0..cfg.n_roots {
        let mut omega = start[n];
        let mut converged = None;
        for it in 1..=cfg.max_newton {
            let w = omega;
            let apply = |v: &Array2<f64>| -> Result<Array2<f64>, FerricError> {
                let mut out = Array2::<f64>::zeros(v.raw_dim());
                for (k, col) in v.columns().into_iter().enumerate() {
                    out.column_mut(k).assign(&opr.apply_folded(col, w)?.0);
                }
                Ok(out)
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
    Ok(Adc2Result {
        excitation_energies: energies,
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
) -> ferric_core::certificate::Certificate {
    ferric_core::certificate::Certificate::for_post_scf("adc2", reference)
        .with_ri(aux)
        .with_frozen_core(frozen_core)
}
