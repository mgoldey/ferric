//! Orbital localization: every scheme behind [`localize`].
//!
//! | [`Scheme`] | maximizes | operators |
//! |---|---|---|
//! | Foster-Boys | `Σ_i |⟨i|r|i⟩|²` | dipoles |
//! | Pipek-Mezey | `Σ_A Σ_i (Q^A_ii)²` | atomic populations |
//! | IBO | `Σ_A Σ_i (Q^A_ii)^p`, `p = 2, 4` | populations over intrinsic atomic orbitals |
//! | Edmiston-Ruedenberg | `Σ_i (ii|ii)` | RI factors `B^P` |
//! | Cholesky | (not iterative) | the density |
//!
//! All but Cholesky are sweeps of the one kernel in [`jacobi`], finished by
//! the Newton stage in [`newton`] when the sweeps run out. The kernel also
//! carries the λ-Boys objective ([`crate::boys`]) and the periodic
//! Berghold-Resta one (ferric-pbc). Derivations: book section
//! `orbital-localization`.

pub mod cholesky;
pub mod jacobi;
pub mod newton;
pub mod operators;

pub use jacobi::Power;
pub use operators::Population;

use crate::boys::{boys_localize_checked, warn_unconfirmed, BOYS_ANGLE_TOL};
use ferric_core::basis::BasisSet;
use ferric_core::mol::Molecule;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::oneelectron::{dipole, orbital_centroids, overlap, r2_moment};
use jacobi::{objective, sweep, SweepRules};
use ndarray::{s, Array2};
use newton::{maximum, NewtonLimits, CURVATURE_LIMITS};
use std::ops::Range;

/// The power of the IBO functional when the caller names none (Knizia 2013).
pub const IBO_DEFAULT_POWER: Power = Power::Four;

/// A localization scheme.
#[derive(Clone, Copy)]
pub enum Scheme<'a> {
    /// Foster-Boys: the smallest orbital spread. Mixes σ and π bonds into
    /// banana bonds.
    FosterBoys,
    /// Pipek-Mezey: the fewest atoms per orbital. Keeps σ and π apart.
    PipekMezey(Population),
    /// Intrinsic bond orbitals (Knizia 2013): Pipek-Mezey over intrinsic
    /// atomic orbitals, so it does not degrade with the basis. Occupied and
    /// valence orbitals only.
    Ibo(Power),
    /// Edmiston-Ruedenberg: the largest self-repulsion, fitted in `aux`.
    EdmistonRuedenberg {
        /// The auxiliary (JK or RI) basis.
        aux: &'a PreparedBasis,
    },
    /// Cholesky factor of the density: no iterations and no starting guess,
    /// less compact than the optimized schemes.
    Cholesky,
}

/// The schemes a local-correlation method can take its occupied orbitals
/// from: those that need nothing beyond the orbital basis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OccupiedScheme {
    /// Foster-Boys, with the λ-Boys weight.
    #[default]
    Boys,
    /// Pipek-Mezey, Mulliken populations.
    PipekMezey,
    /// Pipek-Mezey, Löwdin populations.
    PipekMezeyLowdin,
    /// Intrinsic bond orbitals.
    Ibo,
    /// Cholesky factor of the density.
    Cholesky,
}

impl OccupiedScheme {
    /// Every scheme with the name the input and Python use.
    pub const NAMES: [(&'static str, Self); 5] = [
        ("boys", Self::Boys),
        ("pipek-mezey", Self::PipekMezey),
        ("pipek-mezey-lowdin", Self::PipekMezeyLowdin),
        ("ibo", Self::Ibo),
        ("cholesky", Self::Cholesky),
    ];

    /// The scheme called `name`.
    ///
    /// # Errors
    /// A name not in [`Self::NAMES`].
    pub fn parse(name: &str) -> Result<Self, FerricError> {
        match Self::NAMES.iter().find(|(n, _)| *n == name) {
            Some(&(_, scheme)) => Ok(scheme),
            None => Err(FerricError::General(format!(
                "unknown localization {name:?}; known: {}",
                Self::NAMES.map(|(n, _)| n).join(", ")
            ))),
        }
    }

    /// The input name.
    pub fn name(self) -> &'static str {
        Self::NAMES
            .iter()
            .find(|(_, s)| *s == self)
            .map_or("boys", |(n, _)| n)
    }

    /// The [`Scheme`] that computes it.
    pub fn scheme(self) -> Scheme<'static> {
        match self {
            Self::Boys => Scheme::FosterBoys,
            Self::PipekMezey => Scheme::PipekMezey(Population::Mulliken),
            Self::PipekMezeyLowdin => Scheme::PipekMezey(Population::Lowdin),
            Self::Ibo => Scheme::Ibo(IBO_DEFAULT_POWER),
            Self::Cholesky => Scheme::Cholesky,
        }
    }
}

/// The molecule and orbital basis of the orbitals.
#[derive(Clone, Copy)]
pub struct System<'a> {
    /// The molecule, ECP applied.
    pub mol: &'a Molecule,
    /// The orbital basis, prepared on `mol`.
    pub obs: &'a PreparedBasis,
    /// The orbital basis set `obs` was prepared from.
    pub obs_bs: &'a BasisSet,
}

/// Iteration settings of the sweeps.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Most sweeps over all pairs. Newton steps go on after them.
    pub max_sweeps: usize,
    /// Largest pair angle (radians) of a converged sweep, and largest entry of
    /// the Newton step after them, for the schemes other than Foster-Boys.
    pub angle_tol: f64,
    /// Budget of the three-index pass of Edmiston-Ruedenberg, and of the
    /// operators the Newton stage holds.
    pub memory_budget_bytes: usize,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            max_sweeps: 500,
            angle_tol: BOYS_ANGLE_TOL,
            memory_budget_bytes: 2 << 30,
        }
    }
}

/// Localized orbitals.
#[derive(Debug, Clone)]
#[must_use]
pub struct Localized {
    /// Localized coefficients, `(nao, n)`.
    pub c_loc: Array2<f64>,
    /// The orthogonal rotation: `c_loc = c U`.
    pub u: Array2<f64>,
    /// Orbital centroids `⟨i|r|i⟩`, `(n, 3)`, Bohr.
    pub centers: Array2<f64>,
    /// Orbital spreads `⟨i|r²|i⟩ − |⟨i|r|i⟩|²`, Bohr²: smaller is more local.
    pub spreads: Vec<f64>,
    /// Sweeps run (0 for Cholesky).
    pub sweeps: usize,
    /// Newton iterations after the sweeps (0 when the sweeps converged).
    pub newton_iters: usize,
    /// The scheme's functional at the start and at the end, in its own units;
    /// `None` for Cholesky.
    pub objective: Option<(f64, f64)>,
    /// Why the end point of the Newton stage could not be confirmed as a
    /// maximum ([`crate::boys::BoysResult::maximum_unconfirmed`]).
    pub maximum_unconfirmed: Option<String>,
}

/// Localize the orthonormal orbitals in the columns of `c`.
///
/// `reference_occ` is the whole occupied block the intrinsic atomic orbitals
/// of IBO are built from; `None` uses `c`, which is right only when `c` is
/// that whole block. The other schemes ignore it.
///
/// # Errors
/// A localization that does not converge, shapes that do not match the basis, and for
/// IBO orbitals outside the span of the intrinsic atomic orbitals.
pub fn localize(
    sys: &System<'_>,
    scheme: Scheme<'_>,
    c: &Array2<f64>,
    reference_occ: Option<&Array2<f64>>,
    settings: &Settings,
) -> Result<Localized, FerricError> {
    let nao = sys.obs.nbasis();
    for m in std::iter::once(c).chain(reference_occ) {
        if m.nrows() != nao {
            return Err(FerricError::General(format!(
                "localize: {} orbital rows for {nao} AOs",
                m.nrows()
            )));
        }
    }
    let dip = dipole(sys.obs, [0.0; 3])?;
    let r2 = r2_moment(sys.obs, [0.0; 3])?;
    let done = |c_loc: Array2<f64>, sweeps, objective| Localized {
        u: c.t().dot(&overlap(sys.obs).dot(&c_loc)),
        centers: orbital_centroids(&dip, &c_loc),
        spreads: spreads(&dip, &r2, &c_loc),
        c_loc,
        sweeps,
        newton_iters: 0,
        objective,
        maximum_unconfirmed: None,
    };
    let (ops, power) = match scheme {
        Scheme::FosterBoys => {
            let start = boys_functional(&dip, c);
            let r = boys_localize_checked(c, &dip, settings.max_sweeps)?;
            let end = boys_functional(&dip, &r.c_loc);
            let mut out = done(r.c_loc, r.iterations, Some((start, end)));
            out.newton_iters = r.newton_iters;
            out.maximum_unconfirmed = r.maximum_unconfirmed;
            return Ok(out);
        }
        Scheme::Cholesky => return Ok(done(cholesky::cholesky_localize(c)?, 0, None)),
        Scheme::PipekMezey(p) => (
            operators::atomic_populations(sys.mol, sys.obs, c, p)?,
            Power::Two,
        ),
        Scheme::Ibo(power) => (
            operators::iao_populations(
                sys.mol,
                sys.obs,
                sys.obs_bs,
                c,
                reference_occ.unwrap_or(c),
            )?,
            power,
        ),
        Scheme::EdmistonRuedenberg { aux } => (
            operators::ri_factors(sys.obs, aux, c, settings.memory_budget_bytes)?,
            Power::Two,
        ),
    };
    let weights = vec![1.0; ops.len()];
    let run = maximize(ops, &weights, c, power, settings)?;
    warn_unconfirmed("localization", run.maximum_unconfirmed.as_deref());
    let mut out = done(run.c_loc, run.sweeps, Some(run.objective));
    out.newton_iters = run.newton_iters;
    out.maximum_unconfirmed = run.maximum_unconfirmed;
    Ok(out)
}

/// [`localize`] block by block: orbitals are rotated only within their block
/// (core and valence, or one symmetry species), so `u` is block diagonal and
/// each block keeps its span. `blocks` must partition `0..c.ncols()`.
/// `sweeps` and `newton_iters` are the largest of any block, `objective` the
/// sum over blocks.
pub fn localize_blocks(
    sys: &System<'_>,
    scheme: Scheme<'_>,
    c: &Array2<f64>,
    blocks: &[Range<usize>],
    reference_occ: Option<&Array2<f64>>,
    settings: &Settings,
) -> Result<Localized, FerricError> {
    let n = c.ncols();
    check_partition(blocks, n)?;
    let mut out = Localized {
        c_loc: c.clone(),
        u: Array2::zeros((n, n)),
        centers: Array2::zeros((n, 3)),
        spreads: vec![0.0; n],
        sweeps: 0,
        newton_iters: 0,
        objective: None,
        maximum_unconfirmed: None,
    };
    let reference = reference_occ.unwrap_or(c);
    for r in blocks {
        let cb = c.slice(s![.., r.clone()]).to_owned();
        let res =
            localize(sys, scheme, &cb, Some(reference), settings).map_err(|e| in_block(r, e))?;
        out.c_loc.slice_mut(s![.., r.clone()]).assign(&res.c_loc);
        out.u.slice_mut(s![r.clone(), r.clone()]).assign(&res.u);
        out.centers
            .slice_mut(s![r.clone(), ..])
            .assign(&res.centers);
        out.spreads[r.clone()].copy_from_slice(&res.spreads);
        out.sweeps = out.sweeps.max(res.sweeps);
        out.newton_iters = out.newton_iters.max(res.newton_iters);
        out.objective = match (out.objective, res.objective) {
            (Some((a, b)), Some((c, d))) => Some((a + c, b + d)),
            (a, b) => a.or(b),
        };
        out.maximum_unconfirmed = out.maximum_unconfirmed.or(res.maximum_unconfirmed);
    }
    Ok(out)
}

/// Error unless `blocks` covers `0..n` exactly once.
pub fn check_partition(blocks: &[Range<usize>], n: usize) -> Result<(), FerricError> {
    let mut covered = vec![false; n];
    let bad = || FerricError::General("localization blocks must partition the orbitals".into());
    for r in blocks {
        if r.start > r.end || r.end > n {
            return Err(bad());
        }
        for i in r.clone() {
            if covered[i] {
                return Err(bad());
            }
            covered[i] = true;
        }
    }
    if covered.iter().all(|&c| c) {
        Ok(())
    } else {
        Err(bad())
    }
}

/// `⟨i|r²|i⟩ − |⟨i|r|i⟩|²` of each column of `c`.
fn spreads(dip: &[Array2<f64>; 3], r2: &Array2<f64>, c: &Array2<f64>) -> Vec<f64> {
    let centers = orbital_centroids(dip, c);
    (c * &r2.dot(c))
        .sum_axis(ndarray::Axis(0))
        .iter()
        .zip(centers.rows())
        .map(|(r2, x)| r2 - x.dot(&x))
        .collect()
}

/// `Σ_α Σ_i ⟨i|r_α|i⟩²`.
fn boys_functional(dip: &[Array2<f64>; 3], c: &Array2<f64>) -> f64 {
    orbital_centroids(dip, c).iter().map(|x| x * x).sum()
}

/// What [`maximize`] returns.
#[derive(Debug, Clone)]
pub struct Maximized {
    /// The rotated orbitals.
    pub c_loc: Array2<f64>,
    /// Sweeps run.
    pub sweeps: usize,
    /// Newton iterations after the sweeps (0 when the sweeps converged).
    pub newton_iters: usize,
    /// Why the end point of the Newton stage could not be confirmed as a
    /// maximum. `None` after converged sweeps, whose end point is not checked.
    pub maximum_unconfirmed: Option<String>,
    /// `Σ_k w_k Σ_i (Q^k_ii)^p` at the start and at the end.
    pub objective: (f64, f64),
}

fn too_large() -> FerricError {
    FerricError::General(
        "localization: the objective is not finite; the operators are too large".into(),
    )
}

/// `e` with the block it came from, in the same error category (which picks
/// the Python exception class).
fn in_block(r: &Range<usize>, e: FerricError) -> FerricError {
    let at = |m: String| format!("block {r:?}: {m}");
    match e {
        FerricError::Convergence(m) => FerricError::Convergence(at(m)),
        FerricError::MemoryExhausted(m) => FerricError::MemoryExhausted(at(m)),
        FerricError::General(m) => FerricError::General(at(m)),
        other => other,
    }
}

/// Pairs whose operator differences and couplings are at this fraction of the
/// largest operator element have no preferred angle ([`SweepRules::noise`]).
const NOISE_RTOL: f64 = 1e-12;

/// Gradient target of the Newton stage, for operators scaled by
/// [`newton_finish`]. The step target, `angle_tol`, is the tighter one.
const NEWTON_GRAD_TOL: f64 = 1e-8;
/// Newton iterations of [`newton_finish`]. Ten small molecules in cc-pVDZ took at
/// most 6 after 500 sweeps.
const NEWTON_MAX_ITER: usize = 30;

/// The rotation from orbitals the sweeps left short of a maximum to it, for
/// `ops` in the basis of those orbitals.
fn newton_finish(
    ops: &[Array2<f64>],
    weights: &[f64],
    power: Power,
    settings: &Settings,
) -> Result<newton::Maximum, FerricError> {
    // the operators, and the two copies the Newton stage rotates
    let held = ops.iter().map(Array2::len).sum::<usize>();
    let held = held.saturating_mul(3 * std::mem::size_of::<f64>());
    if held > settings.memory_budget_bytes {
        return Err(FerricError::MemoryExhausted(format!(
            "localization: the sweeps did not converge, and the Newton stage after them needs \
             {} MiB, over the {} MiB budget",
            held >> 20,
            settings.memory_budget_bytes >> 20
        )));
    }
    // the stage's rounding tests are for a functional of order one
    let order = match power {
        Power::Two => 2,
        Power::Four => 4,
    };
    let size = ops.iter().zip(weights).fold(0.0f64, |sum, (m, w)| {
        sum + w.abs() * newton::max_abs(m).powi(order)
    });
    if !size.is_normal() {
        return Err(FerricError::Convergence(
            "the functional is too large or too small for the Newton stage".into(),
        ));
    }
    let weights: Vec<f64> = weights.iter().map(|w| w / size).collect();
    let limits = NewtonLimits {
        grad_tol: NEWTON_GRAD_TOL,
        step_tol: settings.angle_tol,
        max_iter: NEWTON_MAX_ITER,
    };
    maximum(ops, &weights, power, &limits, CURVATURE_LIMITS)
}

/// The error `e` of [`newton_finish`] with what the sweeps before it did.
fn after_sweeps(e: FerricError, sweeps: usize, angle: f64, target: f64) -> FerricError {
    match e {
        FerricError::Convergence(why) => FerricError::Convergence(format!(
            "localization did not converge in {sweeps} sweeps (largest pair angle {angle:.1e} \
             rad, target {target:.0e}), nor in the Newton stage after them: {why}"
        )),
        other => other,
    }
}

/// Refuse operators and weights that are not finite.
fn check_finite(ops: &[Array2<f64>], weights: &[f64]) -> Result<(), FerricError> {
    // element by element: a maximum would pass over a NaN
    if ops.iter().flat_map(|m| m.iter()).any(|v| !v.is_finite())
        || weights.iter().any(|w| !w.is_finite())
    {
        return Err(FerricError::General(
            "localization: the operators and weights must be finite".into(),
        ));
    }
    Ok(())
}

/// Maximize `Σ_k w_k Σ_i (Q^k_ii)^p` over rotations of the orbitals in the
/// columns of `c`, for symmetric `ops = Q^k` in the basis of those orbitals.
/// The building block of the schemes above, open to new functionals.
///
/// Sweeps that converge are returned as they are. When `max_sweeps` runs out,
/// the Newton stage ([`newton`]) goes on from the last sweep: a direction that
/// couples many pairs and has little curvature can take the sweeps thousands
/// of passes and Newton a few steps.
///
/// # Errors
/// Shapes that disagree, and a localization that neither stage converges.
pub fn maximize(
    mut ops: Vec<Array2<f64>>,
    weights: &[f64],
    c: &Array2<f64>,
    power: Power,
    settings: &Settings,
) -> Result<Maximized, FerricError> {
    check_finite(&ops, weights)?;
    // weighted as the noise test weighs a pair, so that rescaling the weights
    // changes nothing and an operator of weight zero counts for nothing
    let scale = ops.iter().zip(weights).fold(0.0f64, |scale, (m, w)| {
        let largest = m.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        scale.max(w.abs().sqrt() * largest)
    });
    let rules = SweepRules {
        power,
        // below the requested tolerance, or a tighter one could never be met
        skip_angle: settings.angle_tol.min(1e-12),
        flat: 0.0,
        screen_tau: 0.0,
        noise: NOISE_RTOL * scale,
    };
    let n = c.ncols();
    if weights.len() != ops.len() || ops.iter().any(|m| m.dim() != (n, n)) {
        return Err(FerricError::General(format!(
            "localization: {} operators with {} weights for {n} orbitals",
            ops.len(),
            weights.len()
        )));
    }
    let mut refs: Vec<&mut Array2<f64>> = ops.iter_mut().collect();
    let mut ct = c.t().as_standard_layout().into_owned();
    let start = objective(&refs, weights, power);
    // finite operators can still overflow it, and one orbital has no pair
    // angle to show that
    if !start.is_finite() {
        return Err(too_large());
    }
    let mut sweeps = 0;
    let mut converged = c.ncols() < 2;
    let mut angle = 0.0;
    while !converged && sweeps < settings.max_sweeps {
        sweeps += 1;
        angle = sweep(&mut refs, weights, &mut ct, &rules).max_angle;
        converged = angle < settings.angle_tol;
        if angle.is_nan() {
            return Err(FerricError::General(
                "localization: a pair angle is not finite; the operators are too large".into(),
            ));
        }
    }
    let (mut newton_iters, mut maximum_unconfirmed) = (0, None);
    if !converged {
        let end = newton_finish(&ops, weights, power, settings)
            .map_err(|e| after_sweeps(e, sweeps, angle, settings.angle_tol))?;
        for m in &mut ops {
            *m = end.u.t().dot(&m.dot(&end.u));
        }
        ct = end.u.t().dot(&ct);
        newton_iters = end.iters;
        maximum_unconfirmed = end.maximum_unconfirmed;
    }
    // a rotation can gather finite elements into a diagonal that overflows
    let end = objective(&ops, weights, power);
    if !end.is_finite() {
        return Err(too_large());
    }
    Ok(Maximized {
        c_loc: ct.t().as_standard_layout().into_owned(),
        sweeps,
        newton_iters,
        maximum_unconfirmed,
        objective: (start, end),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn swap(weight: f64) -> Result<Maximized, FerricError> {
        let q = ndarray::array![[0.0, 1.0], [1.0, 0.0]];
        let c = Array2::<f64>::eye(2);
        maximize(vec![q], &[weight], &c, Power::Two, &Settings::default())
    }

    #[test]
    fn the_weights_scale_does_not_change_the_rotation() {
        let (one, tiny) = (swap(1.0).unwrap(), swap(1e-30).unwrap());
        assert_eq!(one.c_loc, tiny.c_loc);
        assert!((tiny.objective.1 - 2e-30).abs() < 1e-44);
    }

    #[test]
    fn a_nan_operator_is_refused_even_alone() {
        let q = ndarray::array![[f64::NAN]];
        let c = Array2::<f64>::eye(1);
        let out = maximize(vec![q], &[1.0], &c, Power::Two, &Settings::default());
        assert!(out.is_err());
    }

    #[test]
    fn an_overflowing_objective_is_refused_even_for_one_orbital() {
        let q = ndarray::array![[1e200]];
        let c = Array2::<f64>::eye(1);
        let out = maximize(vec![q], &[1.0], &c, Power::Two, &Settings::default());
        assert!(out.is_err());
    }

    #[test]
    fn an_objective_that_overflows_only_after_rotating_is_refused() {
        let q = ndarray::array![[0.0, 1e154], [1e154, 0.0]];
        let c = Array2::<f64>::eye(2);
        let out = maximize(vec![q], &[1.0], &c, Power::Two, &Settings::default());
        assert!(out.is_err());
    }

    #[test]
    fn a_block_error_keeps_its_category() {
        let e = in_block(&(0..2), FerricError::MemoryExhausted("over".into()));
        assert!(matches!(e, FerricError::MemoryExhausted(m) if m == "block 0..2: over"));
    }
}
