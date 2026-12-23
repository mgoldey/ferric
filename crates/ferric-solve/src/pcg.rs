//! Preconditioned conjugate gradients for a symmetric `A x = b`.
//!
//! One recurrence ([`Recurrence`]) over a [`VectorSpace`], driven for one
//! system ([`pcg`]) or for several in lockstep ([`pcg_block`]), where the
//! operator sees all search directions at once. A caller that stores its
//! vectors itself runs the same recurrence through [`pcg_with`]. What callers differ in is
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

/// The vectors of one solve, for a caller that keeps them itself: on scratch
/// disk, spread over ranks, or updated with several operations in one pass.
/// [`pcg_with`] runs the recurrence of [`pcg`] on them.
pub trait CgVectors {
    /// Form `A p` and return `pᵀ A p`.
    ///
    /// # Errors
    ///
    /// Whatever the product or the storage fails with.
    fn product(&mut self) -> Result<f64, FerricError>;

    /// The curvature rule on `pᵀ A p`: `false` refuses the direction. Every
    /// direction is accepted by default.
    fn accepts(&mut self, pap: f64) -> bool {
        let _ = pap;
        true
    }

    /// `x += alpha p` and `r -= alpha A p`, then the stopping rule on the new
    /// `r`, `iterations` steps taken.
    ///
    /// # Errors
    ///
    /// Whatever the storage fails with.
    fn step(&mut self, alpha: f64, iterations: usize) -> Result<Residual, FerricError>;

    /// `rᵀ M⁻¹ r`. Called once for each `r`, before [`turn`](Self::turn).
    ///
    /// # Errors
    ///
    /// Whatever the storage fails with.
    fn rz(&mut self) -> Result<f64, FerricError>;

    /// `p = M⁻¹ r + beta p`. The first call has `beta = 0` and a `p` of zeros.
    ///
    /// # Errors
    ///
    /// Whatever the storage fails with.
    fn turn(&mut self, beta: f64) -> Result<(), FerricError>;
}

/// The scalars of one conjugate-gradient recurrence between two products.
struct Recurrence {
    rz: f64,
    iterations: usize,
    products: usize,
    residual: f64,
    trace: CgTrace,
    end: Option<End>,
}

/// How a recurrence ended ([`Halt`] without the direction).
enum End {
    Converged,
    Curvature { pap: f64 },
    Breakdown { pap: f64, rz: f64 },
    MaxIterations,
}

impl Recurrence {
    /// Start from the residual whose verdict is `first`.
    fn begin(
        w: &mut impl CgVectors,
        first: Residual,
        max_iter: usize,
    ) -> Result<Self, FerricError> {
        let mut rz = 0.0;
        let end = if first.met {
            Some(End::Converged)
        } else if max_iter == 0 {
            Some(End::MaxIterations)
        } else {
            rz = w.rz()?;
            w.turn(0.0)?;
            None
        };
        Ok(Self {
            rz,
            iterations: 0,
            products: 0,
            residual: first.size,
            trace: CgTrace::default(),
            end,
        })
    }

    /// One iteration.
    fn advance(&mut self, w: &mut impl CgVectors, max_iter: usize) -> Result<(), FerricError> {
        self.end = self.step(w, max_iter)?;
        Ok(())
    }

    /// One iteration; how the solve ended, if it did.
    fn step(
        &mut self,
        w: &mut impl CgVectors,
        max_iter: usize,
    ) -> Result<Option<End>, FerricError> {
        self.products += 1;
        let pap = w.product()?;
        let broken = |rz| Ok(Some(End::Breakdown { pap, rz }));
        if !pap.is_finite() {
            return broken(self.rz);
        }
        if !w.accepts(pap) {
            return Ok(Some(End::Curvature { pap }));
        }
        let alpha = self.rz / pap;
        if !alpha.is_finite() {
            return broken(self.rz);
        }
        self.trace.alphas.push(alpha);
        self.iterations += 1;
        let res = w.step(alpha, self.iterations)?;
        self.residual = res.size;
        if res.met {
            return Ok(Some(End::Converged));
        }
        if self.iterations >= max_iter {
            return Ok(Some(End::MaxIterations));
        }
        let rz = w.rz()?;
        let beta = rz / self.rz;
        if !beta.is_finite() {
            return broken(rz);
        }
        self.trace.betas.push(beta);
        w.turn(beta)?;
        self.rz = rz;
        Ok(None)
    }

    /// The outcome with the iterate `x` and the last direction `p`.
    fn finish<V>(self, x: V, p: V) -> LinearOutcome<V> {
        let s = Solution {
            x,
            iterations: self.iterations,
            products: self.products,
            residual: self.residual,
            trace: self.trace,
        };
        let why = match self.end {
            Some(End::Converged) => return LinearOutcome::Converged(s),
            Some(End::Curvature { pap }) => Halt::Curvature { p, pap },
            Some(End::Breakdown { pap, rz }) => Halt::Breakdown { pap, rz },
            Some(End::MaxIterations) | None => Halt::MaxIterations,
        };
        LinearOutcome::Stopped(s, why)
    }
}

/// The recurrence of [`pcg`] on vectors the caller keeps, of whose residual the
/// stopping rule said `first`. The iterate and the last direction stay with the
/// caller, so the outcome carries only the counts, the residual and the reason.
///
/// # Errors
///
/// What `vectors` fails with. A solve that does not converge is a
/// [`LinearOutcome::Stopped`].
pub fn pcg_with(
    vectors: &mut impl CgVectors,
    first: Residual,
    max_iter: usize,
) -> Result<LinearOutcome<()>, FerricError> {
    let mut cg = Recurrence::begin(vectors, first, max_iter)?;
    while cg.end.is_none() {
        cg.advance(vectors, max_iter)?;
    }
    Ok(cg.finish((), ()))
}

/// The vectors of one system that stay from one iteration to the next.
struct Held<V> {
    x: V,
    r: V,
    p: V,
}

impl<V> Held<V> {
    /// Start from `x0` with its image, or from zero.
    fn new<S: VectorSpace<Vector = V>>(space: &S, rhs: V, start: Option<(V, &V)>) -> Self {
        let mut r = rhs;
        let x = match start {
            Some((x0, a_x0)) => {
                space.axpy(-1.0, a_x0, &mut r);
                x0
            }
            None => space.zeros_like(&r),
        };
        let p = space.zeros_like(&r);
        Self { x, r, p }
    }
}

/// [`Held`] vectors with the image `ap` of their direction, already formed, a
/// scratch vector `z` for `M⁻¹ r`, and the caller's closures.
struct InSpace<'a, S: VectorSpace, M, T, C> {
    space: &'a S,
    held: &'a mut Held<S::Vector>,
    ap: &'a S::Vector,
    z: &'a mut S::Vector,
    precond: M,
    rules: &'a mut Rules<T, C>,
}

impl<S, M, T, C> CgVectors for InSpace<'_, S, M, T, C>
where
    S: VectorSpace,
    M: FnMut(&S::Vector, &mut S::Vector),
    T: FnMut(&S::Vector, usize) -> Residual,
    C: FnMut(&S::Vector, &S::Vector, f64) -> bool,
{
    fn product(&mut self) -> Result<f64, FerricError> {
        Ok(self.space.dot(&self.held.p, self.ap))
    }

    fn accepts(&mut self, pap: f64) -> bool {
        (self.rules.curvature)(&self.held.p, self.ap, pap)
    }

    fn step(&mut self, alpha: f64, iterations: usize) -> Result<Residual, FerricError> {
        let Held { x, r, p } = &mut *self.held;
        self.space.step(alpha, &*p, self.ap, x, r);
        Ok((self.rules.stop)(&*r, iterations))
    }

    fn rz(&mut self) -> Result<f64, FerricError> {
        (self.precond)(&self.held.r, self.z);
        Ok(self.space.dot(&self.held.r, self.z))
    }

    fn turn(&mut self, beta: f64) -> Result<(), FerricError> {
        self.space.xpby(self.z, beta, &mut self.held.p);
        Ok(())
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
    let mut held = Held::new(space, rhs, start);
    let (first, max_iter) = ((rules.stop)(&held.r, 0), rules.max_iter);
    let mut cg = Recurrence::begin(
        &mut InSpace {
            space,
            held: &mut held,
            ap: &ap,
            z: &mut z,
            precond: &mut precond,
            rules: &mut rules,
        },
        first,
        max_iter,
    )?;
    while cg.end.is_none() {
        apply(&held.p, &mut ap)?;
        let mut w = InSpace {
            space,
            held: &mut held,
            ap: &ap,
            z: &mut z,
            precond: &mut precond,
            rules: &mut rules,
        };
        cg.advance(&mut w, max_iter)?;
    }
    Ok(cg.finish(held.x, held.p))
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
    // The start reads no image of a direction.
    let no_image = space.zeros_like(&z);
    let mut runs = Vec::with_capacity(systems.len());
    for (i, sys) in systems.into_iter().enumerate() {
        let mut rules = rules(i);
        let image = sys.start.as_ref().and_then(|_| a_x0.next());
        let start = sys.start.zip(image.as_ref());
        let mut held = Held::new(space, sys.rhs, start);
        let (first, max_iter) = ((rules.stop)(&held.r, 0), rules.max_iter);
        let mut w = InSpace {
            space,
            held: &mut held,
            ap: &no_image,
            z: &mut z,
            precond: |r: &S::Vector, z: &mut S::Vector| precond(i, r, z),
            rules: &mut rules,
        };
        let cg = Recurrence::begin(&mut w, first, max_iter)?;
        runs.push((cg, held, rules));
    }
    drop(no_image);

    loop {
        let ids: Vec<usize> = (0..runs.len())
            .filter(|&i| runs[i].0.end.is_none())
            .collect();
        if ids.is_empty() {
            break;
        }
        let ps: Vec<&S::Vector> = ids.iter().map(|&i| &runs[i].1.p).collect();
        let aps = images(&ids, &ps)?;
        for (&i, ap) in ids.iter().zip(aps) {
            let (cg, held, rules) = &mut runs[i];
            let max_iter = rules.max_iter;
            let mut w = InSpace {
                space,
                held,
                ap: &ap,
                z: &mut z,
                precond: |r: &S::Vector, z: &mut S::Vector| precond(i, r, z),
                rules,
            };
            cg.advance(&mut w, max_iter)?;
        }
    }
    let done = runs.into_iter();
    Ok(done.map(|(cg, h, _)| cg.finish(h.x, h.p)).collect())
}
