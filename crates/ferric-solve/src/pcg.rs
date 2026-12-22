//! Preconditioned conjugate gradients for a symmetric `A x = b`.
//!
//! One recurrence ([`Recurrence`]) over a [`VectorSpace`], driven for one
//! system ([`pcg`]) or for several in lockstep ([`pcg_block`]), where the
//! operator sees all search directions at once. What callers differ in is
//! passed in, not switched on:
//!
//! * the stopping rule sees the residual vector and says how large it is and
//!   whether that ends the solve, so any norm, a relative or absolute
//!   tolerance, a minimum iteration count, or a tolerance tightened on the way
//!   are all closures;
//! * the curvature rule sees `p`, `A p` and `pᵀ A p` and says whether to step
//!   along `p`. A refused direction ends the solve and is handed back, so a
//!   caller can step to its trust radius, accept a rounding floor, or fail;
//! * projections (a null mode, a reference root) belong in the operator and
//!   the preconditioner.
//!
//! Nothing here reads the thread count.

use crate::linear::{CgTrace, Halt, LinearOutcome, Solution};
use crate::space::VectorSpace;
use ferric_core::FerricError;

/// The verdict of a stopping rule on one residual.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Residual {
    /// Its size, in the rule's own norm.
    pub size: f64,
    /// Whether the solve is converged.
    pub met: bool,
}

impl Residual {
    /// Converged when `size <= tol` (never for NaN).
    pub fn at_most(size: f64, tol: f64) -> Self {
        Self {
            size,
            met: size <= tol,
        }
    }
}

/// When a solve ends.
///
/// `stop(r, iterations)` is asked about the initial residual (`iterations = 0`)
/// and after every step; `curvature(p, ap, pap)` before every step.
#[derive(Debug, Clone, Copy)]
pub struct Rules<T, C> {
    /// Steps at most.
    pub max_iter: usize,
    /// The stopping rule.
    pub stop: T,
    /// The curvature rule: `false` refuses the direction.
    pub curvature: C,
}

/// The curvature rule of a positive definite operator: `pᵀ A p > 0`.
pub fn positive<V>(_p: &V, _ap: &V, pap: f64) -> bool {
    pap > 0.0
}

/// One conjugate-gradient recurrence between operator applications.
struct Recurrence<V> {
    x: V,
    r: V,
    p: V,
    rz: f64,
    iterations: usize,
    products: usize,
    residual: f64,
    trace: CgTrace,
    end: Option<End>,
}

/// How a recurrence ended ([`Halt`] without the direction, which stays in
/// [`Recurrence::p`] until the end).
enum End {
    Converged,
    Curvature { pap: f64 },
    Breakdown { pap: f64, rz: f64 },
    MaxIterations,
}

impl<V> Recurrence<V> {
    /// Start from `x0` with its image `a_x0`, or from zero. `z` is scratch.
    fn begin<S, M, T, C>(
        space: &S,
        rhs: V,
        start: Option<(V, &V)>,
        precond: &mut M,
        rules: &mut Rules<T, C>,
        z: &mut V,
    ) -> Self
    where
        S: VectorSpace<Vector = V>,
        M: FnMut(&V, &mut V),
        T: FnMut(&V, usize) -> Residual,
    {
        let mut r = rhs;
        let x = match start {
            Some((x0, a_x0)) => {
                space.axpy(-1.0, a_x0, &mut r);
                x0
            }
            None => space.zeros_like(&r),
        };
        let res = (rules.stop)(&r, 0);
        let mut p = space.zeros_like(&r);
        let mut rz = 0.0;
        let end = if res.met {
            Some(End::Converged)
        } else if rules.max_iter == 0 {
            Some(End::MaxIterations)
        } else {
            precond(&r, z);
            space.xpby(z, 0.0, &mut p);
            rz = space.dot(&r, z);
            None
        };
        Self {
            x,
            r,
            p,
            rz,
            iterations: 0,
            products: 0,
            residual: res.size,
            trace: CgTrace::default(),
            end,
        }
    }

    /// One iteration, given the image `ap` of the current direction.
    fn advance<S, M, T, C>(
        &mut self,
        space: &S,
        ap: &V,
        precond: &mut M,
        rules: &mut Rules<T, C>,
        z: &mut V,
    ) where
        S: VectorSpace<Vector = V>,
        M: FnMut(&V, &mut V),
        T: FnMut(&V, usize) -> Residual,
        C: FnMut(&V, &V, f64) -> bool,
    {
        self.end = self.step(space, ap, precond, rules, z).err();
    }

    fn step<S, M, T, C>(
        &mut self,
        space: &S,
        ap: &V,
        precond: &mut M,
        rules: &mut Rules<T, C>,
        z: &mut V,
    ) -> Result<(), End>
    where
        S: VectorSpace<Vector = V>,
        M: FnMut(&V, &mut V),
        T: FnMut(&V, usize) -> Residual,
        C: FnMut(&V, &V, f64) -> bool,
    {
        self.products += 1;
        let pap = space.dot(&self.p, ap);
        let broken = |rz| End::Breakdown { pap, rz };
        if !pap.is_finite() {
            return Err(broken(self.rz));
        }
        if !(rules.curvature)(&self.p, ap, pap) {
            return Err(End::Curvature { pap });
        }
        let alpha = self.rz / pap;
        if !alpha.is_finite() {
            return Err(broken(self.rz));
        }
        space.step(alpha, &self.p, ap, &mut self.x, &mut self.r);
        self.trace.alphas.push(alpha);
        self.iterations += 1;
        let res = (rules.stop)(&self.r, self.iterations);
        self.residual = res.size;
        if res.met {
            return Err(End::Converged);
        }
        if self.iterations >= rules.max_iter {
            return Err(End::MaxIterations);
        }
        precond(&self.r, z);
        let rz = space.dot(&self.r, z);
        let beta = rz / self.rz;
        if !beta.is_finite() {
            return Err(broken(rz));
        }
        self.trace.betas.push(beta);
        space.xpby(z, beta, &mut self.p);
        self.rz = rz;
        Ok(())
    }

    fn finish(self) -> LinearOutcome<V> {
        let s = Solution {
            x: self.x,
            iterations: self.iterations,
            products: self.products,
            residual: self.residual,
            trace: self.trace,
        };
        let why = match self.end {
            Some(End::Converged) => return LinearOutcome::Converged(s),
            Some(End::Curvature { pap }) => Halt::Curvature { p: self.p, pap },
            Some(End::Breakdown { pap, rz }) => Halt::Breakdown { pap, rz },
            Some(End::MaxIterations) | None => Halt::MaxIterations,
        };
        LinearOutcome::Stopped(s, why)
    }
}

/// Solve `A x = rhs` from `start`, or from zero (which saves the product that
/// forms the first residual).
///
/// `apply(p, ap)` overwrites `ap` with `A p`; `precond(r, z)` overwrites `z`
/// with `M⁻¹ r`, `M` symmetric positive definite.
///
/// Memory: five vectors, `rhs` included.
///
/// # Errors
///
/// Only what `apply` fails with. A solve that does not converge is a
/// [`LinearOutcome::Stopped`].
pub fn pcg<S, A, M, T, C>(
    space: &S,
    mut apply: A,
    mut precond: M,
    rhs: S::Vector,
    start: Option<S::Vector>,
    mut rules: Rules<T, C>,
) -> Result<LinearOutcome<S::Vector>, FerricError>
where
    S: VectorSpace,
    A: FnMut(&S::Vector, &mut S::Vector) -> Result<(), FerricError>,
    M: FnMut(&S::Vector, &mut S::Vector),
    T: FnMut(&S::Vector, usize) -> Residual,
    C: FnMut(&S::Vector, &S::Vector, f64) -> bool,
{
    let mut ap = space.zeros_like(&rhs);
    let mut z = space.zeros_like(&rhs);
    let start = match start {
        Some(x0) => {
            apply(&x0, &mut ap)?;
            Some((x0, &ap))
        }
        None => None,
    };
    let mut cg = Recurrence::begin(space, rhs, start, &mut precond, &mut rules, &mut z);
    while cg.end.is_none() {
        apply(&cg.p, &mut ap)?;
        cg.advance(space, &ap, &mut precond, &mut rules, &mut z);
    }
    Ok(cg.finish())
}

/// One system of a [`pcg_block`].
#[derive(Debug, Clone)]
pub struct System<V> {
    /// The right-hand side.
    pub rhs: V,
    /// The starting guess; `None` starts from zero.
    pub start: Option<V>,
}

/// Solve several systems of one shape in lockstep. Each runs exactly the
/// recurrence of [`pcg`] and stops on its own.
///
/// `apply(ids, ps)` returns the image of every `ps[k]`, a vector of system
/// `ids[k]`; it is called once per iteration with the systems still running
/// (and once for the starting guesses), so a shared pass over integrals or a
/// grid is paid once. `precond(id, r, z)` and `rules(id)` are per system.
///
/// The number of systems is the caller's block width: take it from shape and
/// budget.
///
/// Memory: three vectors per system, the images of the running ones, and one
/// more.
///
/// # Errors
///
/// Only what `apply` fails with, or a wrong number of images.
pub fn pcg_block<S, A, M, R, T, C>(
    space: &S,
    mut apply: A,
    mut precond: M,
    systems: Vec<System<S::Vector>>,
    rules: R,
) -> Result<Vec<LinearOutcome<S::Vector>>, FerricError>
where
    S: VectorSpace,
    A: FnMut(&[usize], &[&S::Vector]) -> Result<Vec<S::Vector>, FerricError>,
    M: FnMut(usize, &S::Vector, &mut S::Vector),
    R: Fn(usize) -> Rules<T, C>,
    T: FnMut(&S::Vector, usize) -> Residual,
    C: FnMut(&S::Vector, &S::Vector, f64) -> bool,
{
    let Some(first) = systems.first() else {
        return Ok(Vec::new());
    };
    let mut z = space.zeros_like(&first.rhs);
    let mut images = |ids: &[usize], ps: &[&S::Vector]| {
        let out = apply(ids, ps)?;
        if out.len() != ids.len() {
            return Err(FerricError::General(format!(
                "block conjugate gradients: {} images of {} vectors",
                out.len(),
                ids.len()
            )));
        }
        Ok(out)
    };

    let started: Vec<usize> = (0..systems.len())
        .filter(|&i| systems[i].start.is_some())
        .collect();
    let a_x0 = if started.is_empty() {
        Vec::new()
    } else {
        let x0: Vec<&S::Vector> = systems.iter().filter_map(|s| s.start.as_ref()).collect();
        images(&started, &x0)?
    };
    let mut a_x0 = a_x0.into_iter();
    let mut runs = Vec::with_capacity(systems.len());
    for (i, sys) in systems.into_iter().enumerate() {
        let mut rules = rules(i);
        let image = sys.start.as_ref().and_then(|_| a_x0.next());
        let start = sys.start.zip(image.as_ref());
        let mut m = |r: &S::Vector, z: &mut S::Vector| precond(i, r, z);
        let cg = Recurrence::begin(space, sys.rhs, start, &mut m, &mut rules, &mut z);
        runs.push((cg, rules));
    }

    loop {
        let ids: Vec<usize> = (0..runs.len())
            .filter(|&i| runs[i].0.end.is_none())
            .collect();
        if ids.is_empty() {
            break;
        }
        let ps: Vec<&S::Vector> = ids.iter().map(|&i| &runs[i].0.p).collect();
        let aps = images(&ids, &ps)?;
        for (&i, ap) in ids.iter().zip(aps) {
            let (cg, rules) = &mut runs[i];
            let mut m = |r: &S::Vector, z: &mut S::Vector| precond(i, r, z);
            cg.advance(space, &ap, &mut m, rules, &mut z);
        }
    }
    Ok(runs.into_iter().map(|(cg, _)| cg.finish()).collect())
}
