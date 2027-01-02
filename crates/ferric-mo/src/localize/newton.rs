//! The second-order stage of the iterative localization schemes: Newton steps
//! on the antisymmetric generator `κ`, `U = U₀ exp(κ)`, and the check that the
//! point they reach is a maximum.
//!
//! The sweeps of [`super::jacobi`] are a coordinate ascent. Along a direction
//! that couples many pairs and has little curvature they creep; a Newton step
//! uses the curvature of all pairs at once. Derivation: book sections
//! `orbital-localization-second-order` and `amplitude-lmp2-lambda-boys-newton`.

use super::jacobi::{objective, pair_terms, Power};
use ferric_core::FerricError;
use ferric_scf::stability::{
    davidson_lowest_confirmed, residual_list, StabilityConfig, StabilityLimits, SubspaceGrowth,
};
use ferric_solve::space::Blocks;
use ferric_solve::{pcg, positive, Halt, LinearOutcome, Residual, Rules};
use ndarray::Array2;
use std::borrow::Borrow;

/// Limits of the lowest-curvature eigensolve, before its one extension.
pub const CURVATURE_LIMITS: StabilityLimits = StabilityLimits {
    max_iter: 500,
    max_subspace: 40,
};

/// Most saddle points [`maximum`] leaves before it gives up.
const MAX_SADDLES: usize = 8;

/// The functional `F = Σ_k w_k Σ_i (Q^k_ii)^p` at the orbitals in which its
/// operators are expressed.
#[derive(Clone, Copy)]
pub struct Functional<'a> {
    ops: &'a [Array2<f64>],
    weights: &'a [f64],
    power: Power,
}

/// `[D, Y]` with `D` diagonal (given by its entries `d`): `(d_p − d_q) Y_pq`.
fn diag_comm(d: &[f64], y: &Array2<f64>) -> Array2<f64> {
    Array2::from_shape_fn(y.dim(), |(p, q)| (d[p] - d[q]) * y[(p, q)])
}

/// `Mᵀ − M`: the antisymmetric matrix whose `(p, q)` entry is
/// `∂ tr(Mκ)/∂κ_pq` for `κ` antisymmetric with independent `κ_pq`, `p < q`.
fn antisym_part(m: &Array2<f64>) -> Array2<f64> {
    &m.t() - m
}

/// `Σ_{p<q} A_pq B_pq` for antisymmetric `A`, `B`.
pub(crate) fn antisym_dot(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    0.5 * (a * b).sum()
}

pub(crate) fn max_abs(a: &Array2<f64>) -> f64 {
    a.iter().fold(0.0f64, |m, &v| m.max(v.abs()))
}

/// `(p/2) Q_ii^(p−1)` of each orbital: half the derivative of `Q_ii^p`.
fn half_slopes(m: &Array2<f64>, power: Power) -> Vec<f64> {
    m.diag()
        .iter()
        .map(|&q| match power {
            Power::Two => q,
            Power::Four => 2.0 * q * q * q,
        })
        .collect()
}

/// `p(p−1)/2 · Q^(p−2)`: half the second derivative of `Q^p`.
fn half_curvature(q: f64, power: Power) -> f64 {
    match power {
        Power::Two => 1.0,
        Power::Four => 6.0 * q * q,
    }
}

/// Gradient of `F(U exp(κ))` at `κ = 0` with respect to the independent
/// entries `κ_pq` (`p < q`, `κ_qp = −κ_pq`), as the antisymmetric matrix
/// `γ = Γᵀ − Γ`, `Γ = 2 Σ_k w_k [P_k, Q^k]` with `P_k` the diagonal matrix of
/// [`half_slopes`]. The operators come one at a time, so that a caller can
/// form them on the fly.
fn gradient<M: Borrow<Array2<f64>>>(
    n: usize,
    terms: impl Iterator<Item = (M, f64)>,
    power: Power,
) -> Array2<f64> {
    let mut gam = Array2::<f64>::zeros((n, n));
    for (m, w) in terms {
        let m = m.borrow();
        gam.scaled_add(2.0 * w, &diag_comm(&half_slopes(m, power), m));
    }
    antisym_part(&gam)
}

impl<'a> Functional<'a> {
    /// The functional of symmetric `ops`, one weight each.
    ///
    /// # Panics
    /// If the numbers of operators and weights differ, or there is no operator.
    pub fn new(ops: &'a [Array2<f64>], weights: &'a [f64], power: Power) -> Self {
        assert_eq!(ops.len(), weights.len(), "one weight per operator");
        assert!(!ops.is_empty(), "a functional needs an operator");
        Self {
            ops,
            weights,
            power,
        }
    }

    /// Number of orbitals.
    fn n(&self) -> usize {
        self.ops[0].nrows()
    }

    /// `(Q^k, w_k)`
    fn terms(&self) -> impl Iterator<Item = (&'a Array2<f64>, f64)> {
        self.ops.iter().zip(self.weights.iter().copied())
    }

    /// `F`
    pub fn value(&self) -> f64 {
        objective(self.ops, self.weights, self.power)
    }

    /// Gradient of `F(U exp(κ))` at `κ = 0`: an antisymmetric matrix, entry
    /// `(p, q)` the derivative by `κ_pq`.
    pub fn gradient(&self) -> Array2<f64> {
        gradient(self.n(), self.terms(), self.power)
    }

    /// Hessian of `F(U exp(κ))` at `κ = 0` applied to the antisymmetric `eta`:
    /// `Hη = Mᵀ − M`, `M = Σ_k w_k (2[V, Q] + [E, Q] + [P, A])` with
    /// `A = [Q, η]`, `P` the diagonal matrix of [`half_slopes`], `E = [η, P]`
    /// and `V_ii = p(p−1)/2 · Q_ii^(p−2) A_ii` (book eq
    /// `orbital-localization-10`).
    pub fn hessian_vec(&self, eta: &Array2<f64>) -> Array2<f64> {
        let n = self.n();
        let mut m_acc = Array2::<f64>::zeros((n, n));
        for (m, w) in self.terms() {
            let d = half_slopes(m, self.power);
            let a = m.dot(eta) - eta.dot(m);
            let v: Vec<f64> = (0..n)
                .map(|i| half_curvature(m[(i, i)], self.power) * a[(i, i)])
                .collect();
            // E = [η, P] = −[P, η]
            let e = -diag_comm(&d, eta);
            let ex = e.dot(m) - m.dot(&e);
            let term = diag_comm(&v, m) * 2.0 + ex + diag_comm(&d, &a);
            m_acc.scaled_add(w, &term);
        }
        antisym_part(&m_acc)
    }

    /// `−F''(0)` of the plane rotation of orbitals `p` and `q`: the diagonal
    /// of `−H`. `16a` at `p = 2` and `8a` at `p = 4`, `a` of [`pair_terms`].
    fn pair_curvature(&self, p: usize, q: usize) -> f64 {
        let to_curvature = match self.power {
            Power::Two => 16.0,
            Power::Four => 8.0,
        };
        self.terms()
            .map(|(m, w)| {
                let (a, _) = pair_terms(m[(p, p)], m[(q, q)], m[(p, q)], self.power);
                to_curvature * w * a
            })
            .sum()
    }

    /// [`Self::pair_curvature`] of every pair, floored so that it is a
    /// positive preconditioner away from the maximum too. The floor is the
    /// largest gradient entry `g_max`, held between [`NEWTON_FLAT_REL`] and
    /// `1e-3` of the largest curvature. Near a maximum `−H` is positive
    /// semidefinite, so a pair of small curvature couples to the others no more
    /// strongly than the root of it, and scaling by it is safe. A floor of
    /// `1e-3` there hides such pairs from the solver: two inner orbitals of one
    /// atom have `1e-10` of the largest curvature or less.
    fn neg_hessian_diag(&self, g_max: f64) -> Array2<f64> {
        let n = self.n();
        let mut h = Array2::from_shape_fn((n, n), |(p, q)| self.pair_curvature(p, q));
        let top = h.iter().fold(0.0f64, |a, &b| a.max(b));
        let floor = g_max
            .max(NEWTON_FLAT_REL * top)
            .min(1e-3 * top)
            .max(f64::MIN_POSITIVE);
        h.mapv_inplace(|v| v.max(floor));
        h
    }

    /// Rounding noise of the gradient `gam` of this functional at the rotation
    /// `u`: the difference between `γ` from `Uᵀ(QU)` and from `(UᵀQ)U`, as a
    /// 2-norm over `p < q`, times 10. Below it, a gradient component, and the
    /// step it would drive along a near-flat mode, is not determined.
    fn gradient_noise(&self, u: &Array2<f64>, gam: &Array2<f64>) -> f64 {
        let other = self.terms().map(|(m, w)| (u.t().dot(m).dot(u), w));
        let d = gradient(self.n(), other, self.power) - gam;
        10.0 * antisym_dot(&d, &d).sqrt()
    }

    /// The operators in the orbitals rotated by `u`.
    fn rotated(&self, u: &Array2<f64>) -> Vec<Array2<f64>> {
        self.ops.iter().map(|m| u.t().dot(&m.dot(u))).collect()
    }
}

/// Largest step entry `|κ_pq|` (radians) a Newton iteration may take.
const NEWTON_MAX_STEP: f64 = 0.3;
/// A search direction whose curvature `|pᵀ(−H)p| / pᵀp` is below this
/// fraction of the largest pair curvature `16 a_pq` is flat: an exact
/// symmetry of `F` (measured 2026-11-25: 2e-15 relative for the zero mode of
/// a D6h benzene ring), not a soft mode to resolve (the softest measured,
/// S22 benzene B with ghost A in STO-3G, is 1.4e-9 relative).
const NEWTON_FLAT_REL: f64 = 1e-11;
/// Most flat directions [`NewtonSystem::step`] deflates.
const NEWTON_MAX_FLAT: usize = 8;
/// Relative residual of the inner PCG solve `(−H) κ = γ` for a Newton move.
const NEWTON_CG_RTOL: f64 = 1e-3;
/// Relative residual of the PCG solve that measures the distance to the
/// maximum for the convergence test. A loose solve cannot: along a mode of
/// curvature `h` it leaves a step error `‖r‖/h`, and with `h` ~ 1e-7 (the
/// S22 benzene B + ghost A in STO-3G) `1e-3 ‖γ‖` is a 1e-6 rad error.
const NEWTON_CG_RTOL_FINAL: f64 = 1e-12;
/// Iteration cap of that solve in units of the dimension of the system. In
/// exact arithmetic one unit suffices; with a soft mode rounding delays the
/// tight residual past it.
const NEWTON_FINAL_EFFORT: usize = 10;

/// Directions along which the functional does not change to
/// [`NEWTON_FLAT_REL`]: every point along them is equally a maximum.
#[derive(Clone, Default)]
struct Flat {
    /// Pairs `p < q` whose own gradient and curvature are both flat, such as
    /// two inner orbitals of one atom under atomic populations.
    pairs: Vec<(usize, usize)>,
    /// Other directions, orthonormal and without those pairs.
    modes: Vec<Array2<f64>>,
}

impl Flat {
    /// `p` with its components along the flat directions removed.
    fn remove(&self, p: &Array2<f64>) -> Array2<f64> {
        let mut out = p.clone();
        for &(i, j) in &self.pairs {
            out[(i, j)] = 0.0;
            out[(j, i)] = 0.0;
        }
        for v in &self.modes {
            let c = -antisym_dot(v, &out);
            out.scaled_add(c, v);
        }
        out
    }
}

/// The outcome of one inner solve of the Newton iteration.
struct Step {
    kappa: Array2<f64>,
    /// Products with `−H` on search directions.
    cg_iters: usize,
    /// Whether the residual target was reached.
    solved: bool,
    /// The flat directions the step leaves alone.
    flat: Flat,
}

/// The Newton system `(−H) κ = γ` at one point, with its preconditioner
/// ([`Functional::neg_hessian_diag`]) and its flat-curvature threshold.
struct NewtonSystem<'a> {
    at: Functional<'a>,
    prec: Array2<f64>,
    h_flat: f64,
}

impl<'a> NewtonSystem<'a> {
    fn new(at: Functional<'a>, g_max: f64) -> Self {
        let prec = at.neg_hessian_diag(g_max);
        let h_flat = NEWTON_FLAT_REL * prec.iter().fold(0.0f64, |m, &v| m.max(v));
        Self { at, prec, h_flat }
    }

    /// `(−H) p`
    fn apply(&self, p: &Array2<f64>) -> Array2<f64> {
        -self.at.hessian_vec(p)
    }

    /// The pairs of [`Flat::pairs`] where the gradient is `gam`. The
    /// preconditioner is at its floor for a negative curvature too, which is
    /// not flat.
    fn flat_pairs(&self, gam: &Array2<f64>) -> Vec<(usize, usize)> {
        let flat = |&(p, q): &(usize, usize)| {
            gam[(p, q)].abs() <= self.h_flat && self.at.pair_curvature(p, q).abs() <= self.h_flat
        };
        let n = self.at.n();
        (0..n)
            .flat_map(|p| (p + 1..n).map(move |q| (p, q)))
            .filter(flat)
            .collect()
    }

    /// PCG on `(−H) κ = γ` in the complement of `flat`, to the residual
    /// 2-norm `r_target` in at most `cap` iterations. Negative curvature along
    /// a search direction (a saddle region) ends it with a step to the cap
    /// along that direction (Steihaug).
    fn pcg(&self, gam: &Array2<f64>, r_target: f64, cap: usize, flat: &Flat) -> Step {
        let outcome = pcg(
            &Blocks::new(),
            |[p]: &[Array2<f64>; 1], [ap]: &mut [Array2<f64>; 1]| {
                *ap = flat.remove(&self.apply(p));
                Ok(())
            },
            |[r]: &[Array2<f64>; 1], [z]: &mut [Array2<f64>; 1]| {
                *z = flat.remove(&(r / &self.prec));
            },
            [flat.remove(gam)],
            None,
            Rules {
                max_iter: cap,
                stop: |[r]: &[Array2<f64>; 1], _| {
                    Residual::at_most(antisym_dot(r, r).sqrt(), r_target)
                },
                curvature: positive,
            },
        )
        .expect("the operator returns no error");
        let (s, solved) = match outcome {
            LinearOutcome::Converged(s) => (s, true),
            LinearOutcome::Stopped(mut s, Halt::Curvature { p: [p], .. }) => {
                // F is convex along p: both signs raise its quadratic part, and
                // +p the linear one, since ⟨r, p⟩ = ⟨r, z⟩ > 0 in CG. Go to the
                // step cap (Steihaug); the caller's backtracking bounds the move.
                let tau = NEWTON_MAX_STEP / max_abs(&p).max(f64::MIN_POSITIVE);
                s.x[0].scaled_add(tau, &p);
                (s, false)
            }
            LinearOutcome::Stopped(s, Halt::MaxIterations | Halt::Breakdown { .. }) => (s, false),
        };
        let [kappa] = s.x;
        Step {
            kappa,
            cg_iters: s.products,
            solved,
            flat: flat.clone(),
        }
    }

    /// Inexact Newton step for the maximum, [`Self::pcg`] with flat
    /// directions removed: a step whose curvature `κᵀ(−H)κ / κᵀκ` is below
    /// `h_flat` ([`NEWTON_FLAT_REL`]) lies along an exact symmetry of `F`,
    /// where every point is equally a maximum. Its direction is deflated
    /// and the solve repeated (at most [`NEWTON_MAX_FLAT`] times), each solve
    /// with at most `effort · n(n − 1)/2` iterations, `n(n − 1)/2` the dimension
    /// of the system.
    fn step(&self, gam: &Array2<f64>, r_target: f64, effort: usize) -> Step {
        let n = self.at.n();
        let cap = effort * (n * n.saturating_sub(1) / 2).max(1);
        let mut flat = Flat {
            pairs: self.flat_pairs(gam),
            modes: Vec::new(),
        };
        let mut cg_total = 0;
        loop {
            let mut step = self.pcg(gam, r_target, cap, &flat);
            cg_total += step.cg_iters;
            step.cg_iters = cg_total;
            let kap = &step.kappa;
            let kk = antisym_dot(kap, kap);
            if kk == 0.0 || flat.modes.len() == NEWTON_MAX_FLAT {
                return step;
            }
            let rayleigh = antisym_dot(kap, &self.apply(kap)) / kk;
            if rayleigh.abs() > self.h_flat {
                return step;
            }
            let v = flat.remove(kap);
            let vv = antisym_dot(&v, &v).sqrt();
            if vv == 0.0 {
                return step;
            }
            flat.modes.push(v / vv);
        }
    }
}

/// The targets of [`newton`] and its iteration cap.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NewtonLimits {
    /// Target of `max_{p<q} |∂F/∂κ_pq|`, in the units of the functional.
    pub grad_tol: f64,
    /// Target of `max_{p<q} |κ_pq|` (radians) of the Newton step: the predicted
    /// distance to the maximum.
    pub step_tol: f64,
    /// Most Newton iterations.
    pub max_iter: usize,
}

/// Where [`newton`] ended.
#[derive(Debug, Clone)]
#[must_use]
pub struct NewtonEnd {
    /// The rotation, in the basis of the input operators.
    pub u: Array2<f64>,
    /// Newton iterations run.
    pub iters: usize,
    /// PCG iterations over all Newton iterations.
    pub cg_iters: usize,
    /// Largest `|γ_pq|` at `u`.
    pub max_grad: f64,
    /// `max |κ_pq|` of the Newton step at `u` (radians).
    pub step: f64,
    /// Whether both targets were met.
    pub converged: bool,
    /// Whether the last iteration found no step that raises the functional.
    pub stalled: bool,
}

impl NewtonEnd {
    /// What a stalled run ([`Self::stalled`]) reports.
    pub(crate) fn stall_message(&self) -> String {
        format!(
            "Newton iteration {} found no step that raises the objective (max |gradient| {:.2e})",
            self.iters, self.max_grad
        )
    }
}

/// Newton maximization of `Σ_k w_k Σ_i (Q^k_ii)^p` from the rotation `u0` of
/// the orbitals in which `ops0` are expressed. At each point it solves
/// `(−H) κ = γ` inexactly (preconditioned CG). It stops, converged, when
/// `max |γ_pq| < grad_tol` and `max |κ_pq| < step_tol`, and otherwise (up to
/// `max_iter` times) caps `max |κ_pq|` at 0.3 rad and backtracks (halving, at
/// most 30 times) until `F` rises or, within rounding of `F`, the gradient
/// outside the flat directions ([`NEWTON_FLAT_REL`]) falls. A step that does neither ends the run [`NewtonEnd::stalled`]. Serial
/// and in a fixed order: the result does not depend on the thread count.
///
/// Holds two copies of the operators beside `ops0`.
pub fn newton(
    ops0: &[Array2<f64>],
    weights: &[f64],
    power: Power,
    u0: &Array2<f64>,
    limits: &NewtonLimits,
) -> Result<NewtonEnd, FerricError> {
    let start = Functional::new(ops0, weights, power);
    let mut u = u0.clone();
    let mut ops = start.rotated(&u);
    let mut gam = Functional::new(&ops, weights, power).gradient();
    let mut g_max = max_abs(&gam);
    let mut obj = Functional::new(&ops, weights, power).value();
    let (mut iters, mut cg_iters) = (0, 0);
    let (mut converged, mut stalled) = (false, false);
    let step = loop {
        // The Newton step at the current point: its size is the predicted
        // distance to the maximum, which the gradient alone does not bound
        // along a soft mode. PCG never resolves the step below the
        // gradient's rounding noise (a flat direction stays put).
        let noise = start.gradient_noise(&u, &gam);
        let g2 = antisym_dot(&gam, &gam).sqrt();
        let system = NewtonSystem::new(Functional::new(&ops, weights, power), g_max);
        // At the iteration cap this is an inexact move, which the
        // backtracking judges.
        let target = (NEWTON_CG_RTOL * g2).max(noise);
        let Step {
            kappa: mut kap,
            cg_iters: cg,
            mut flat,
            ..
        } = system.step(&gam, target, 1);
        cg_iters += cg;
        let mut step = max_abs(&kap);
        if g_max < limits.grad_tol && step < limits.step_tol {
            // converged if an accurate solve confirms the distance
            let target = (NEWTON_CG_RTOL_FINAL * g2).max(noise);
            let fine = system.step(&gam, target, NEWTON_FINAL_EFFORT);
            let k_fine = fine.kappa;
            cg_iters += fine.cg_iters;
            step = max_abs(&k_fine);
            // the size of an unfinished solve bounds no distance
            if fine.solved && step < limits.step_tol {
                converged = true;
                break step;
            }
            (kap, flat) = (k_fine, fine.flat);
        }
        if iters == limits.max_iter {
            break step;
        }
        iters += 1;
        let big = max_abs(&kap);
        if big > NEWTON_MAX_STEP {
            kap *= NEWTON_MAX_STEP / big;
        }
        // The step leaves the flat directions alone, and the gradient along
        // them with it: judge the step on the rest.
        let to_reduce = max_abs(&flat.remove(&gam));
        let obj_round = 64.0 * f64::EPSILON * obj.abs().max(1.0);
        let mut accepted = false;
        for _ in 0..=30 {
            // Cayley retraction (1 − κ/2)⁻¹(1 + κ/2): orthogonal for
            // antisymmetric κ, exp(κ) through second order
            let u_try = u.dot(
                &crate::orbital_rotation::cayley_rotation(&kap)
                    .map_err(|e| FerricError::Lapack(format!("localization Newton step: {e}")))?,
            );
            let ops_t = start.rotated(&u_try);
            let trial = Functional::new(&ops_t, weights, power);
            let (obj_t, gam_t) = (trial.value(), trial.gradient());
            let left = max_abs(&flat.remove(&gam_t));
            if obj_t > obj + obj_round || (obj_t >= obj - obj_round && left < to_reduce) {
                g_max = max_abs(&gam_t);
                (u, ops, gam, obj) = (u_try, ops_t, gam_t, obj_t);
                accepted = true;
                break;
            }
            kap *= 0.5;
        }
        if !accepted {
            stalled = true;
            break step;
        }
    };
    Ok(NewtonEnd {
        u,
        iters,
        cg_iters,
        max_grad: g_max,
        step,
        converged,
        stalled,
    })
}

/// A maximum found by [`maximum`].
#[derive(Debug)]
pub struct Maximum {
    /// The rotation to it.
    pub u: Array2<f64>,
    /// Newton iterations.
    pub iters: usize,
    /// Why the stationary point could not be confirmed as a maximum.
    pub maximum_unconfirmed: Option<String>,
}

/// [`newton`] from the orbitals in which `ops` are expressed, then the check
/// that the stationary point is a maximum: at a saddle the orbitals are moved
/// uphill and the Newton stage repeated.
pub fn maximum(
    ops: &[Array2<f64>],
    weights: &[f64],
    power: Power,
    limits: &NewtonLimits,
    curvature: StabilityLimits,
) -> Result<Maximum, FerricError> {
    let start = Functional::new(ops, weights, power);
    let mut u = Array2::<f64>::eye(start.n());
    let mut iters = 0;
    for _ in 0..=MAX_SADDLES {
        let end = newton(ops, weights, power, &u, limits)?;
        iters += end.iters;
        if end.stalled {
            return Err(FerricError::Convergence(end.stall_message()));
        }
        if !end.converged {
            return Err(FerricError::Convergence(format!(
                "{iters} Newton iterations left max |gradient| {:.2e} (target {:.0e}) and a \
                 Newton step of {:.2e} rad (target {:.0e})",
                end.max_grad, limits.grad_tol, end.step, limits.step_tol
            )));
        }
        let here = start.rotated(&end.u);
        let maximum_unconfirmed = match uphill_from_saddle(&here, weights, power, curvature)? {
            Stationary::Maximum => None,
            Stationary::Unconfirmed(why) => Some(why),
            Stationary::Saddle { uphill } => {
                u = end.u.dot(&uphill);
                continue;
            }
        };
        return Ok(Maximum {
            u: end.u,
            iters,
            maximum_unconfirmed,
        });
    }
    Err(FerricError::Convergence(format!(
        "the Newton stage met more than {MAX_SADDLES} saddle points"
    )))
}

/// What a stationary point of the functional is.
#[derive(Debug)]
pub(crate) enum Stationary {
    /// The lowest curvature of `−H` is confirmed, and not negative.
    Maximum,
    /// A negative curvature: `uphill` rotates the orbitals of the point to a
    /// higher functional.
    Saddle { uphill: Array2<f64> },
    /// No negative curvature was found, but the eigensolve did not confirm
    /// that it found the lowest one; the reason.
    Unconfirmed(String),
}

/// Whether the orbitals in which `ops` are expressed, a stationary point, are
/// a maximum of the functional; at a saddle, a rotation with a higher
/// functional along the direction of most negative curvature of `−H`.
pub(crate) fn uphill_from_saddle(
    ops: &[Array2<f64>],
    weights: &[f64],
    power: Power,
    curvature: StabilityLimits,
) -> Result<Stationary, FerricError> {
    let at = Functional::new(ops, weights, power);
    let n = at.n();
    if n < 2 {
        return Ok(Stationary::Maximum);
    }
    let system = NewtonSystem::new(at, max_abs(&at.gradient()));
    // the independent entries κ_pq, p < q, as a vector
    let pairs: Vec<(usize, usize)> = (0..n)
        .flat_map(|p| (p + 1..n).map(move |q| (p, q)))
        .collect();
    let unpack = |v: &[f64]| {
        let mut k = Array2::<f64>::zeros((n, n));
        for (&(p, q), &a) in pairs.iter().zip(v) {
            k[(p, q)] = a;
            k[(q, p)] = -a;
        }
        k
    };
    let diag: Vec<f64> = pairs.iter().map(|&pq| system.prec[pq]).collect();
    let low = davidson_lowest_confirmed(
        // Under MPI every rank localizes on its own, so the solve must not
        // follow what is free on one of them.
        SubspaceGrowth::Always,
        pairs.len(),
        |vs: &[&[f64]]| {
            let products = vs.iter().map(|v| {
                let h = system.apply(&unpack(v));
                pairs.iter().map(|&pq| h[pq]).collect::<Vec<f64>>()
            });
            Ok(products.collect())
        },
        &diag,
        &StabilityConfig {
            max_iter: curvature.max_iter,
            max_subspace: curvature.max_subspace,
            ..Default::default()
        },
    )?;
    // The eigenvalue is a Rayleigh quotient, so a negative one is a saddle
    // whether or not the solve converged; a positive one needs the whole block
    // converged, since a lower root may otherwise have been missed.
    if low.eigenvalue >= -system.h_flat.max(low.residual) {
        return Ok(if low.lowest_confirmed {
            Stationary::Maximum
        } else {
            let extended = low.extension.map(|e| e.note()).unwrap_or_default();
            Stationary::Unconfirmed(format!(
                "the lowest curvature at the stationary point is not confirmed ({:.2e}, \
                 residuals of the tracked roots {}), so it is not known to be a maximum{extended}",
                low.eigenvalue,
                residual_list(&low.block_residuals)
            ))
        });
    }
    let mut kap = unpack(&low.eigenvector);
    // Both ways along the direction go up. An eigenvector's sign is arbitrary:
    // fix it by its largest entry, and take the other way only if it is higher
    // beyond rounding.
    let big = pairs.iter().fold(
        0.0f64,
        |m, &pq| if kap[pq].abs() > m.abs() { kap[pq] } else { m },
    );
    kap *= NEWTON_MAX_STEP / big;
    let obj = at.value();
    let round = 64.0 * f64::EPSILON * obj.abs().max(1.0);
    let moved = |k: &Array2<f64>| -> Result<(Array2<f64>, f64), FerricError> {
        let u_try = crate::orbital_rotation::cayley_rotation(k)?;
        let value = Functional::new(&at.rotated(&u_try), weights, power).value();
        Ok((u_try, value))
    };
    for _ in 0..=30 {
        let (plus, g_plus) = moved(&kap)?;
        let (minus, g_minus) = moved(&-&kap)?;
        let (best, g) = if g_minus > g_plus + round {
            (minus, g_minus)
        } else {
            (plus, g_plus)
        };
        if g > obj + round {
            return Ok(Stationary::Saddle { uphill: best });
        }
        kap *= 0.5;
    }
    Err(FerricError::Convergence(format!(
        "no step along the uphill direction of a saddle point (curvature {:.2e}) raises the \
         functional",
        low.eigenvalue
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::orbital_rotation::cayley_rotation;

    fn symmetric(n: usize, seed: f64) -> Array2<f64> {
        let a = Array2::from_shape_fn((n, n), |(i, j)| (seed + (3 * i + 7 * j) as f64).sin());
        &a + &a.t()
    }

    fn antisymmetric(n: usize, seed: f64) -> Array2<f64> {
        let a = Array2::from_shape_fn((n, n), |(i, j)| (seed + (5 * i + 2 * j) as f64).cos());
        &a - &a.t()
    }

    /// The gradient, the Hessian and its diagonal against central differences
    /// of the functional itself, at a point that is not stationary. The Cayley
    /// rotation equals the exponential through second order.
    #[test]
    fn derivatives_match_finite_differences_at_both_powers() {
        let n = 5;
        let ops: Vec<_> = (0..3).map(|k| symmetric(n, k as f64)).collect();
        let weights = [1.0, 0.5, 2.0];
        for power in [Power::Two, Power::Four] {
            let at = Functional::new(&ops, &weights, power);
            let f = |k: &Array2<f64>| {
                let moved = at.rotated(&cayley_rotation(k).unwrap());
                Functional::new(&moved, &weights, power).value()
            };
            let (eta, zeta) = (antisymmetric(n, 0.4), antisymmetric(n, 1.9));
            let h = 1e-4;
            let slope = (f(&(&eta * h)) - f(&(&eta * -h))) / (2.0 * h);
            let exact = antisym_dot(&at.gradient(), &eta);
            assert!(
                (slope - exact).abs() < 1e-5 * exact.abs(),
                "{slope} {exact}"
            );
            let g = |a: f64, b: f64| f(&(&(&eta * a) + &(&zeta * b)));
            let h = 1e-3;
            let mixed = (g(h, h) - g(h, -h) - g(-h, h) + g(-h, -h)) / (4.0 * h * h);
            let exact = antisym_dot(&eta, &at.hessian_vec(&zeta));
            assert!(
                (mixed - exact).abs() < 1e-4 * exact.abs(),
                "{mixed} {exact}"
            );
            // the floor of the preconditioner is below this pair's curvature
            let diag = at.neg_hessian_diag(0.0);
            let (p, q) = (0..n)
                .flat_map(|p| (p + 1..n).map(move |q| (p, q)))
                .max_by(|&a, &b| diag[a].total_cmp(&diag[b]))
                .unwrap();
            let mut e = Array2::<f64>::zeros((n, n));
            e[(p, q)] = 1.0;
            e[(q, p)] = -1.0;
            let exact = -at.hessian_vec(&e)[(p, q)];
            assert!((diag[(p, q)] - exact).abs() < 1e-10 * exact, "{power:?}");
        }
    }

    /// Three inner orbitals of one atom, whose mixture changes the functional
    /// by 1e-16, beside two bonds that do need rotating. Their gradient must
    /// neither be chased nor keep a step for the others from being accepted.
    #[test]
    fn flat_pairs_do_not_stop_the_others() {
        let e = 1e-8;
        let bond = symmetric(5, 0.7);
        let core = |k: f64| {
            let noise = symmetric(5, k);
            Array2::from_shape_fn((5, 5), |(i, j)| {
                let one = if k == 0.2 && i == j { 1.0 } else { 0.0 };
                match (i < 3, j < 3) {
                    (true, true) => one + e * noise[(i, j)],
                    (false, false) => 0.3 * bond[(i, j)] * (1.0 + k),
                    _ => 0.0,
                }
            })
        };
        let ops = [core(0.2), core(1.1), core(2.3)];
        let limits = NewtonLimits {
            grad_tol: 1e-8,
            step_tol: 1e-8,
            max_iter: 30,
        };
        for power in [Power::Two, Power::Four] {
            let end = maximum(&ops, &[0.05; 3], power, &limits, CURVATURE_LIMITS).unwrap();
            let at = Functional::new(&ops, &[0.05; 3], power);
            assert!(end.iters > 0);
            let moved = at.rotated(&end.u);
            assert!(Functional::new(&moved, &[0.05; 3], power).value() > at.value() + 1e-6);
        }
    }
}
