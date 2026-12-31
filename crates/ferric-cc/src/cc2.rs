//! Closed-shell RI-CC2 ground-state energy.
//!
//! CC2 (Christiansen, Koch and Jørgensen, Chem. Phys. Lett. 243, 409 (1995))
//! keeps the CCSD singles equation and takes the doubles to first order in the
//! fluctuation potential. With the singles moved into the integrals
//! (`e^{-T1} H e^{T1}`) the doubles are explicit in them, in spatial orbitals on
//! a canonical RHF reference:
//!
//! ```text
//! t_ij^ab = (ai|bj)^ / (ε_i + ε_j − ε_a − ε_b)          u = 2 t_ij^ab − t_ij^ba
//! 0 = F^_ai + Σ_kcd u_ik^cd (kd|ac)^ − Σ_klc u_kl^ac (ki|lc)^ + Σ_kc u_ik^ac F^_kc
//! E = Σ_ijab (t_ij^ab + t_i^a t_j^b) [2 (ia|jb) − (ib|ja)]
//! ```
//!
//! A hat marks an integral or Fock element of the transformed Hamiltonian: a
//! creation index is `X_a = a − Σ_k t_k^a k`, `X_k = k`, an annihilation index
//! `Y_i = i + Σ_c t_i^c c`, `Y_c = c`. The derivation is in the book, section
//! 16.12 (`book/src/16-coupled-cluster/12-cc2.md`).
//!
//! # Contractions
//!
//! Everything is taken from the dressed RI factors `B^P_pq`, and no four-index
//! quantity is stored. Per iteration, with `m^P = Σ_kc B^P_kc t_k^c`:
//!
//! ```text
//! M^P_ki = Σ_c B^P_kc t_i^c        B^^P_ki = B^P_ki + M^P_ki
//! S^P_ia = Σ_c B^P_ac t_i^c − Σ_l t_l^a M^P_li            (= Σ_c B^^P_ac t_i^c)
//! B^^P_ia = B^P_ia + S^P_ia − Σ_k t_k^a B^P_ki
//! Y^P_ia = Σ_jb u_ij^ab B^P_jb
//! ```
//!
//! `t` and `u` exist for one block of `i` at a time, formed and contracted into
//! `Y` at `2·naux·no²nv²` multiplications, the step that sets the `N^5` cost.
//! The first iteration has `t_i^a = 0`, so its energy is RI-MP2's.
//!
//! # Memory
//!
//! Resident: the three RI blocks, `B^_ia`, `Y` and three `naux·no²` factors.
//! Per block of `w` occupied orbitals: `t` and `u`, `2·w·no·nv²`. The width is
//! [`crate::adc2::orbital_block`], halved until the plan fits.

use crate::adc2::orbital_block;
use crate::ccsd_closed_shell::{diis_jacobi_step, ladder_budget_bytes};
use crate::eom_ccsd::ein;
use crate::CcConfig;
use ferric_core::memory::plan::{Lifetime, MemoryPlan};
use ferric_core::memory::{choices, resolve_numeric_budget};
use ferric_core::FerricError;
use ferric_mo::mo_transform::{dressed_setup_elems, AoSetup, AoTier, DressedRi, AO_TENSOR_LABEL};
use ferric_mo::spinorbital::ri_ov_oo_vv;
use ferric_scf::{PreparedAux, ScfResult};
use ndarray::{Array2, ArrayD, Axis, Ix4, IxDyn, Slice, Zip};

/// Largest change of a singles amplitude at convergence. The CC2 energy is not
/// stationary in the amplitudes, so its error is linear in theirs.
const T1_CONV: f64 = 1e-8;

/// A converged CC2 ground state.
#[derive(Debug, Clone)]
#[must_use]
pub struct Cc2Result {
    /// CC2 correlation energy (Hartree).
    pub correlation_energy: f64,
    /// RI-MP2 correlation energy of the same integrals (Hartree).
    pub mp2_correlation_energy: f64,
    /// Singles amplitudes `t[i, a]` over the active occupied and the virtual
    /// spatial orbitals.
    pub t1: Array2<f64>,
    /// Iterations taken.
    pub iterations: usize,
}

/// The dimensions the CC2 memory plan depends on.
#[derive(Debug, Clone, Copy)]
pub struct Cc2Shape {
    /// Active occupied spatial orbitals.
    pub no: usize,
    /// Virtual spatial orbitals.
    pub nv: usize,
    /// AO basis functions.
    pub nbas: usize,
    /// Auxiliary basis functions.
    pub naux: usize,
}

impl Cc2Shape {
    /// f64 of the three RI blocks.
    fn factors(&self) -> usize {
        self.naux.saturating_mul(self.width())
    }

    /// MO pairs of the three RI blocks.
    fn width(&self) -> usize {
        let Self { no, nv, .. } = *self;
        let ov_oo = no.saturating_mul(no.saturating_add(nv));
        ov_oo.saturating_add(nv.saturating_mul(nv))
    }

    /// The stage that builds the RI blocks.
    fn setup(&self) -> AoSetup<'static> {
        AoSetup {
            label: AO_TENSOR_LABEL,
            naux: self.naux,
            nao: self.nbas,
            beside: dressed_setup_elems(self.naux, self.width()).saturating_sub(self.factors()),
            later: 0,
        }
    }
}

/// The CC2 memory plan with doubles over `block` occupied orbitals at a time and
/// the AO 3-index tensor in memory.
pub fn cc2_memory_plan(shape: Cc2Shape, block: usize, budget_bytes: usize) -> MemoryPlan {
    let mut plan = loop_plan(shape, block, budget_bytes);
    shape.setup().reserve_dense(&mut plan);
    plan
}

/// [`cc2_memory_plan`] without the stage that builds the RI blocks.
fn loop_plan(shape: Cc2Shape, block: usize, budget_bytes: usize) -> MemoryPlan {
    let Cc2Shape { no, nv, naux, .. } = shape;
    let nov = no.saturating_mul(nv);
    let oo = no.saturating_mul(no);
    let label = format!("CC2 (no={no}, nv={nv})");
    let mut plan = MemoryPlan::with_budget_bytes(budget_bytes, label);
    plan.reserve(
        "b_ov/b_oo/b_vv RI blocks",
        shape.factors(),
        Lifetime::Resident,
    );
    // Held together in an iteration: B^, S, Y and one product on its way into
    // them, M, B^_oo and a product; then t, u and the copies a contraction of
    // either gathers.
    let work = nov.saturating_mul(4).saturating_add(oo.saturating_mul(3));
    let rows = block.saturating_mul(nv).saturating_mul(nov);
    let gathered = naux.saturating_mul(block).saturating_mul(nv);
    let iteration = naux
        .saturating_mul(work)
        .saturating_add(rows.saturating_mul(3))
        .saturating_add(gathered.saturating_mul(2));
    plan.reserve(
        "T1-dressed factors, Y and one block of doubles",
        iteration,
        Lifetime::Transient,
    );
    plan
}

/// The memory check from the molecule and the sizes alone, for a driver to make before the
/// reference SCF: whether the smallest block of [`cc2_on`] fits. `nmo` counts the orbitals
/// the SCF will keep.
///
/// # Errors
/// A frozen core that leaves nothing to correlate, or a run over the budget.
pub fn cc2_preflight(aux: &PreparedAux<'_>, nmo: usize, cfg: &CcConfig) -> Result<(), FerricError> {
    let sys = aux.system();
    let spaces = ferric_core::orbitals::OrbitalSpaces::restricted(sys.mol(), nmo, cfg.frozen_core)?;
    let space = spaces.closed_shell()?;
    let shape = Cc2Shape {
        no: space.nocc,
        nv: space.nvir,
        nbas: sys.basis().nbasis(),
        naux: aux.basis().nbasis(),
    };
    let pool = ferric_core::memory::pool::global();
    let budget = ladder_budget_bytes(cfg.memory_budget_bytes, pool.as_ref());
    let mut plan = loop_plan(shape, 1, budget);
    shape.setup().decide(&mut plan)?;
    plan.check()
}

/// `full` or the first halving of it whose plan fits; 1 when none does.
fn fitting_block(shape: Cc2Shape, full: usize, budget_bytes: usize) -> usize {
    std::iter::successors(Some(full), |&w| (w > 1).then(|| w.div_ceil(2)))
        .find(|&w| {
            let mut plan = loop_plan(shape, w, budget_bytes);
            shape.setup().decide(&mut plan).is_ok() && plan.check().is_ok()
        })
        .unwrap_or(1)
}

/// The plan of a run and its block width. The width can move the last digits, so
/// it comes from the numeric budget; the memory left now only narrows it where
/// the run would otherwise be refused.
fn plan_run(
    shape: Cc2Shape,
    explicit: Option<usize>,
) -> Result<(MemoryPlan, AoTier, usize), FerricError> {
    let pool = ferric_core::memory::pool::global();
    let live = ladder_budget_bytes(explicit, pool.as_ref());
    let numeric = resolve_numeric_budget(explicit);
    let want = fitting_block(shape, orbital_block(shape.no, shape.nv), numeric.bytes);
    let block = fitting_block(shape, want, live);
    let mut plan = loop_plan(shape, block, live);
    let ao = shape.setup().decide(&mut plan)?;
    if let Some(p) = &pool {
        plan = plan.with_pool(p);
    }
    let chosen = format!(
        "CC2: doubles over {block} of {} occupied orbitals",
        shape.no
    );
    if block < want {
        choices::record_short("cc2-block", chosen, numeric, &format!("blocks of {want}"));
    } else {
        choices::record("cc2-block", chosen, numeric);
    }
    Ok((plan, ao, block))
}

/// The loop-invariant half of the equations.
struct Factors {
    b_ov: ArrayD<f64>,
    b_oo: ArrayD<f64>,
    b_vv: ArrayD<f64>,
    eo: Vec<f64>,
    ev: Vec<f64>,
    block: usize,
}

/// What one evaluation at fixed `t1` gives.
struct Step {
    /// `Ω − (ε_a − ε_i) t`: the Jacobi update is this over `ε_i − ε_a`.
    rest: ArrayD<f64>,
    energy: f64,
}

/// `Σ x y`.
fn dot(x: &ArrayD<f64>, y: &ArrayD<f64>) -> f64 {
    Zip::from(x).and(y).fold(0.0, |s, a, b| s + a * b)
}

impl Factors {
    fn evaluate(&self, t1: &ArrayD<f64>) -> Result<Step, FerricError> {
        let Self {
            b_ov, b_oo, b_vv, ..
        } = self;
        let m = ein("Pkc,kc->P", b_ov, t1)?;
        let big_m = ein("Pkc,ic->Pki", b_ov, t1)?;
        let mut s = ein("Pac,ic->Pia", b_vv, t1)?;
        s -= &ein("Pli,la->Pia", &big_m, t1)?;
        let b_ki = b_oo + &big_m;
        let mut b_ai = b_ov + &s;
        b_ai -= &ein("Pki,ka->Pia", b_oo, t1)?;

        // F^_kc, whose Fock matrix is diagonal at t1 = 0.
        let mut f_kc = ein("Pkc,P->kc", b_ov, &m)? * 2.0;
        f_kc -= &ein("Pkl,Plc->kc", &big_m, b_ov)?;

        let (y, mut rest) = self.doubles(&b_ai, &f_kc)?;
        // F^_ai without its orbital-energy part.
        rest += &(ein("Pia,P->ia", &b_ai, &m)? * 2.0);
        rest -= &ein("Pki,Pka->ia", &b_ki, &s)?;
        // Σ_kcd u_ik^cd (kd|ac)^ = Σ_Pc Y_ic (B_ac − Σ_k t_k^a B_kc).
        rest += &ein("Pic,Pac->ia", &y, b_vv)?;
        rest -= &ein("ik,ka->ia", &ein("Pic,Pkc->ik", &y, b_ov)?, t1)?;
        rest -= &ein("Pki,Pka->ia", &b_ki, &y)?;

        let singles = 2.0 * dot(&m, &m)
            - Zip::from(&big_m)
                .and(big_m.view().permuted_axes(IxDyn(&[0, 2, 1])))
                .fold(0.0, |s, a, b| s + a * b);
        Ok(Step {
            rest,
            energy: dot(&y, b_ov) + singles,
        })
    }

    /// `Y^P_ia` and `Σ_jb u_ij^ab F^_jb`, the doubles formed a block of `i` at a
    /// time from the dressed factor `b_ai`.
    fn doubles(
        &self,
        b_ai: &ArrayD<f64>,
        f_kc: &ArrayD<f64>,
    ) -> Result<(ArrayD<f64>, ArrayD<f64>), FerricError> {
        let no = self.eo.len();
        let mut y = ArrayD::zeros(b_ai.raw_dim());
        let mut fu = ArrayD::zeros(f_kc.raw_dim());
        for i0 in (0..no).step_by(self.block.max(1)) {
            let rows = Slice::from(i0..(i0 + self.block).min(no));
            let mine = b_ai.slice_axis(Axis(1), rows).to_owned();
            let mut t = ein("Pia,Pjb->iajb", &mine, b_ai)?;
            let mut rank4 = t.view_mut().into_dimensionality::<Ix4>().expect("rank 4");
            Zip::indexed(&mut rank4).par_for_each(|(i, a, j, b), x| {
                *x /= self.eo[i0 + i] + self.eo[j] - self.ev[a] - self.ev[b];
            });
            let mut u = &t * 2.0;
            u -= &t.view().permuted_axes(IxDyn(&[0, 3, 2, 1]));
            drop(t);
            y.slice_axis_mut(Axis(1), rows)
                .assign(&ein("iajb,Pjb->Pia", &u, &self.b_ov)?);
            fu.slice_axis_mut(Axis(0), rows)
                .assign(&ein("iajb,jb->ia", &u, f_kc)?);
        }
        Ok((y, fu))
    }
}

/// CC2 ground state of `rhf` with the fitting set of `aux`. Of `cfg` it reads
/// `frozen_core`, `max_iter`, `energy_conv` (at most 1e-9 Ha is used),
/// `diis_subspace` and `memory_budget_bytes`.
///
/// # Errors
///
/// A reference that is not a converged closed-shell Hartree-Fock one, no
/// virtual orbitals, a memory plan over the budget, or no convergence in
/// `max_iter` iterations.
pub fn cc2_on(
    aux: &PreparedAux<'_>,
    rhf: &ScfResult,
    cfg: &CcConfig,
) -> Result<Cc2Result, FerricError> {
    aux.check_reference(rhf)?;
    let sys = aux.system();
    if !matches!(rhf.spin, ferric_scf::Spin::Restricted) {
        return Err(FerricError::General(
            "CC2 needs a closed-shell RHF reference".into(),
        ));
    }
    crate::helpers::require_hf_reference(rhf, "CC2")?;
    ferric_scf::occupations::check_perturbative_reference(sys.mol(), rhf, cfg.frozen_core, "CC2")?;
    let space = crate::helpers::closed_shell_space(sys.mol(), rhf, cfg.frozen_core)?;
    if space.nvir == 0 {
        return Err(FerricError::General(
            "CC2: the basis has no virtual orbitals".into(),
        ));
    }
    let shape = Cc2Shape {
        no: space.nocc,
        nv: space.nvir,
        nbas: sys.basis().nbasis(),
        naux: aux.basis().nbasis(),
    };
    let (plan, ao, block) = plan_run(shape, cfg.memory_budget_bytes)?;
    let _charge = plan.commit()?;

    let (c_occ, c_vir) = space.active_blocks(rhf.mos_r())?;
    let (eo, ev) = space.active_energies(rhf.eps_r());
    let ri = DressedRi::with_tier(sys.op(), sys.basis(), aux.basis(), ao)?;
    let (b_ov, b_oo, b_vv) = ri_ov_oo_vv(&ri, &c_occ, &c_vir)?;
    drop(ri);
    let factors = Factors {
        b_ov: b_ov.into_inner(),
        b_oo: b_oo.into_inner(),
        b_vv: b_vv.into_inner(),
        eo: eo.to_vec(),
        ev: ev.to_vec(),
        block,
    };
    solve(&factors, cfg)
}

/// The certificate of a `cc2` run: the grade of the kind folded with the SCF
/// reference, the RI basis and the frozen core.
pub fn cc2_certificate(
    reference: &ferric_core::certificate::Certificate,
    aux: &str,
    frozen_core: usize,
) -> ferric_core::certificate::Certificate {
    ferric_core::certificate::Certificate::for_post_scf("cc2", reference)
        .with_ri(aux)
        .with_frozen_core(frozen_core)
}

/// Jacobi iterations on the singles, with DIIS.
fn solve(factors: &Factors, cfg: &CcConfig) -> Result<Cc2Result, FerricError> {
    let (no, nv) = (factors.eo.len(), factors.ev.len());
    let denom = ArrayD::from_shape_fn(IxDyn(&[no, nv]), |ix| factors.eo[ix[0]] - factors.ev[ix[1]]);
    let conv = cfg.energy_conv.min(1e-9);
    let mut diis = ferric_solve::diis::Diis::new(cfg.diis_subspace);
    let mut t1 = ArrayD::<f64>::zeros(IxDyn(&[no, nv]));
    let (mut mp2, mut last) = (0.0, f64::INFINITY);
    for iteration in 1..=cfg.max_iter {
        let Step { rest, energy } = factors.evaluate(&t1)?;
        if iteration == 1 {
            mp2 = energy;
        }
        let step = Zip::from(&rest)
            .and(&denom)
            .and(&t1)
            .fold(0.0_f64, |m, r, d, t| m.max((r / d - t).abs()));
        if !(energy.is_finite() && step.is_finite()) {
            return Err(FerricError::General(format!(
                "CC2 diverged at iteration {iteration}"
            )));
        }
        if step < T1_CONV && ((energy - last).abs() < conv || iteration == 1) {
            let t1 = t1.into_dimensionality().expect("t1 is a matrix");
            return Ok(Cc2Result {
                correlation_energy: energy,
                mp2_correlation_energy: mp2,
                t1,
                iterations: iteration,
            });
        }
        last = energy;
        t1 = diis_jacobi_step(&mut diis, &[(&rest, &denom, &t1)])?
            .pop()
            .expect("one part in, one out");
    }
    Err(FerricError::Convergence(format!(
        "CC2 did not converge in {} iterations (last energy {last:.10} Ha)",
        cfg.max_iter
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Factors of 5 occupied and 4 virtual orbitals with entries of no pattern.
    fn factors(block: usize) -> Factors {
        let entry = |shape: [usize; 3]| {
            ArrayD::from_shape_fn(IxDyn(&shape), |ix| {
                (1.7 * ix[0] as f64 + 2.3 * ix[1] as f64 + 0.9 * ix[2] as f64).sin() * 0.1
            })
        };
        Factors {
            b_ov: entry([7, 5, 4]),
            b_oo: entry([7, 5, 5]),
            b_vv: entry([7, 4, 4]),
            eo: vec![-1.4, -1.1, -0.9, -0.8, -0.6],
            ev: vec![0.2, 0.5, 0.6, 1.1],
            block,
        }
    }

    #[test]
    fn the_block_width_does_not_change_the_residual() {
        let t1 = ArrayD::from_shape_fn(IxDyn(&[5, 4]), |ix| 0.03 * (ix[0] as f64 - ix[1] as f64));
        let whole = factors(5).evaluate(&t1).unwrap();
        for block in [1, 2, 3] {
            let part = factors(block).evaluate(&t1).unwrap();
            assert!((part.energy - whole.energy).abs() < 1e-14);
            Zip::from(&part.rest)
                .and(&whole.rest)
                .for_each(|a, b| assert!((a - b).abs() < 1e-14));
        }
        // The energy does depend on the singles.
        let bare = factors(5).evaluate(&(&t1 * 0.0)).unwrap();
        assert!((bare.energy - whole.energy).abs() > 1e-6);
    }
}
