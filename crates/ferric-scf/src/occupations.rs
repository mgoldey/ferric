//! Which orbitals of an SCF result are occupied, and what a correlated method
//! may assume about them.
//!
//! Every correlated method reads the first `n_σ` columns of `C_σ` as the
//! occupied orbitals. The UHF and RHF exits return them in that order also when
//! the state is not aufbau (a maximum-overlap core hole), so an occupied
//! energy can lie above a virtual one.
//!
//! - [`require_occupied_first`](crate::occupations::require_occupied_first): each spin density is the projector on its
//!   first `n_σ` orbitals. Refuses fractional occupations.
//! - [`require_gap`](crate::occupations::require_gap): the above, and every `ε_a − ε_i` is positive. For
//!   methods that expand or integrate `1/(ε_a − ε_i)` (Laplace, imaginary
//!   time and frequency, RPA, GW).
//! - [`check_perturbative_reference`](crate::occupations::check_perturbative_reference): the above without the gap, for MP2 and
//!   coupled cluster: the frozen core must be occupied, and small or negative
//!   denominators are reported.

use crate::result::{ScfResult, Spin};
use ferric_core::mol::Molecule;
use ferric_core::FerricError;
use ndarray::{s, Array2};

/// Largest `max|C_occ C_occᵀ − D|` accepted as "the first `n` orbitals are the
/// occupied ones": a converged density agrees with its own orbitals to the SCF
/// density threshold, and another occupation differs at O(1).
pub const OCCUPATION_DENSITY_TOL: f64 = 1e-4;

/// Smallest `|ε_a + ε_b − ε_i − ε_j|` (Ha) [`check_perturbative_reference`]
/// passes without a warning.
pub const SMALL_DENOMINATOR: f64 = 0.05;

/// `max|C_occ C_occᵀ − D|` with `C_occ` the first `nocc` columns of `c`.
pub fn occupied_density_deviation(c: &Array2<f64>, d: &Array2<f64>, nocc: usize) -> f64 {
    let occ = c.slice(s![.., ..nocc]);
    (occ.dot(&occ.t()) - d)
        .iter()
        .fold(0.0f64, |m, v| m.max(v.abs()))
}

/// The highest occupied and the lowest virtual energy; `-inf` and `+inf` for an
/// empty space. The order of the energies is free.
pub fn frontier(eps_occ: &[f64], eps_vir: &[f64]) -> (f64, f64) {
    (
        eps_occ.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        eps_vir.iter().copied().fold(f64::INFINITY, f64::min),
    )
}

/// `Some((HOMO, LUMO))` when the energies do not have a finite, positive gap,
/// so that some `ε_a − ε_i` is not a positive number.
pub fn ungapped(eps_occ: &[f64], eps_vir: &[f64]) -> Option<(f64, f64)> {
    let (homo, lumo) = frontier(eps_occ, eps_vir);
    // f64::max/min skip a NaN, so check every energy, not just the extremes.
    let finite = eps_occ.iter().chain(eps_vir).all(|e| e.is_finite());
    let gapped = finite && homo.is_finite() && lumo.is_finite() && lumo - homo > 0.0;
    (!gapped).then_some((homo, lumo))
}

/// One spin of a reference: its orbitals, energies, density and occupied count.
struct SpinBlock<'a> {
    label: &'static str,
    c: &'a Array2<f64>,
    eps: &'a [f64],
    d: &'a Array2<f64>,
    nocc: usize,
}

impl<'a> SpinBlock<'a> {
    fn new(
        label: &'static str,
        c: &'a Array2<f64>,
        eps: &'a [f64],
        d: &'a Array2<f64>,
        nocc: usize,
    ) -> Self {
        Self {
            label,
            c,
            eps,
            d,
            nocc,
        }
    }
}

/// The spins of `scf`: one block for a restricted reference (`nelec / 2`
/// orbitals, the density of one spin), two otherwise. A field an unrestricted
/// or restricted open-shell result does not carry for β is read from α.
fn spin_blocks<'a>(
    mol: &Molecule,
    scf: &'a ScfResult,
    who: &str,
) -> Result<Vec<SpinBlock<'a>>, FerricError> {
    let (c, eps, d) = (&scf.mos_alpha, &scf.eps_alpha, &scf.density_alpha);
    let blocks = if scf.spin == Spin::Restricted {
        vec![SpinBlock::new(
            "closed-shell",
            c,
            eps,
            d,
            mol.nelec() as usize / 2,
        )]
    } else {
        let (na, nb) = crate::semicanonical::occupations(mol)?;
        vec![
            SpinBlock::new("alpha", c, eps, d, na),
            SpinBlock::new(
                "beta",
                scf.mos_beta.as_ref().unwrap_or(c),
                scf.eps_beta.as_ref().unwrap_or(eps),
                scf.density_beta.as_ref().unwrap_or(d),
                nb,
            ),
        ]
    };
    for b in &blocks {
        let (rows, cols) = b.c.dim();
        if b.nocc > cols || b.eps.len() != cols || b.d.dim() != (rows, rows) {
            return Err(FerricError::General(format!(
                "{who}: the {} reference has {rows}x{cols} orbital coefficients, {} orbital \
                 energies and a {:?} density for {} occupied orbitals",
                b.label,
                b.eps.len(),
                b.d.dim(),
                b.nocc
            )));
        }
    }
    Ok(blocks)
}

/// The density deviation accepted for `scf`: [`OCCUPATION_DENSITY_TOL`], or ten
/// times its `density_conv` when that is looser, because the SCF gate accepts
/// a last density change up to that size.
fn density_tolerance(scf: &ScfResult) -> f64 {
    let gate = scf
        .convergence
        .as_ref()
        .map_or(0.0, |r| 10.0 * r.density_conv);
    OCCUPATION_DENSITY_TOL.max(gate)
}

/// Refuse a reference whose spin densities are not the projectors on their
/// first `n_σ` orbitals, for the method `who`; returns `(n_α, n_β)`.
///
/// # Errors
///
/// Fractional occupations (Fermi smearing, `fractional_occ`), a result whose
/// orbitals belong to another state than its density, and one too loosely
/// converged to tell.
pub fn require_occupied_first(
    mol: &Molecule,
    scf: &ScfResult,
    who: &str,
) -> Result<(usize, usize), FerricError> {
    let blocks = spin_blocks(mol, scf, who)?;
    let tol = density_tolerance(scf);
    for b in &blocks {
        let dev = occupied_density_deviation(b.c, b.d, b.nocc);
        if dev > tol {
            return Err(FerricError::General(format!(
                "{who}: the {} density of the reference is not made of its first {} orbitals \
                 (largest deviation {dev:.1e}, limit {tol:.0e}). This method needs whole \
                 occupations. Converge the reference without Fermi smearing or fractional_occ, \
                 if need be starting from this density; if neither was on, converge the SCF \
                 further (density_conv)",
                b.label, b.nocc
            )));
        }
    }
    let n = |k: usize| blocks[k.min(blocks.len() - 1)].nocc;
    Ok((n(0), n(1)))
}

/// [`require_occupied_first`] (returns its `(n_α, n_β)`), and every `ε_a − ε_i`
/// of each spin is finite and positive. For a method that writes `1/(ε_a − ε_i)`
/// as an integral, or that solves with the gaps as a positive operator. A
/// restricted open-shell reference is judged on its semicanonical energies. A
/// spin without occupied or without virtual orbitals passes.
///
/// # Errors
///
/// Those of [`require_occupied_first`], and an occupied orbital at or above a
/// virtual one (a core hole, another non-aufbau state).
pub fn require_gap(
    mol: &Molecule,
    scf: &ScfResult,
    who: &str,
) -> Result<(usize, usize), FerricError> {
    let nocc = require_occupied_first(mol, scf, who)?;
    let view = crate::semicanonical::unrestricted_reference(mol, scf)?;
    for b in spin_blocks(mol, &view, who)? {
        let (occ, vir) = b.eps.split_at(b.nocc);
        if !occ.is_empty() && !vir.is_empty() {
            refuse_ungapped(occ, vir, b.label, who)?;
        }
    }
    Ok(nocc)
}

/// Refuse energies without a finite, positive gap, for the method `who`.
pub fn refuse_ungapped(
    eps_occ: &[f64],
    eps_vir: &[f64],
    label: &str,
    who: &str,
) -> Result<(), FerricError> {
    match ungapped(eps_occ, eps_vir) {
        None => Ok(()),
        Some((homo, lumo)) => Err(FerricError::General(format!(
            "{who}: {label} orbital energies are not gapped (highest occupied {homo:.6} Ha, lowest \
             virtual {lumo:.6} Ha, gap {:.6}). This method needs every e_a - e_i to be finite and \
             > 0, so it cannot use a reference that is not aufbau, such as a core hole; use one \
             that fills the lowest orbitals of each spin",
            lumo - homo
        ))),
    }
}

/// For a method that needs no gap (a response eigenproblem): a warning on
/// stderr (rank 0) for each spin with an occupied orbital at or above a
/// virtual one, whose excitations into it have negative energies.
///
/// # Errors
///
/// A reference without the orbitals its electron count needs.
pub fn warn_ungapped(mol: &Molecule, scf: &ScfResult, who: &str) -> Result<(), FerricError> {
    for b in spin_blocks(mol, scf, who)? {
        let (occ, vir) = b.eps.split_at(b.nocc);
        if occ.is_empty() || vir.is_empty() {
            continue;
        }
        let Some((homo, lumo)) = ungapped(occ, vir) else {
            continue;
        };
        if ferric_core::parallel::ParallelContext::default().is_root() {
            eprintln!(
                "WARNING: {who}: the reference is not aufbau: the highest occupied {} orbital \
                 ({homo:.6} Ha) lies at or above the lowest virtual one ({lumo:.6} Ha). \
                 Excitations to states below the reference have negative energies",
                b.label
            );
        }
    }
    Ok(())
}

/// The checks of a method that divides by `ε_i + ε_j − ε_a − ε_b` without
/// needing its sign (MP2, coupled cluster), for the method `who`:
/// [`require_occupied_first`]; the `frozen_core` orbitals are core orbitals
/// that are occupied; and a warning on stderr (rank 0) when a denominator is
/// smaller than [`SMALL_DENOMINATOR`] or some have the other sign.
///
/// # Errors
///
/// Those of [`require_occupied_first`], and a hole in the frozen core: the
/// first occupied orbitals are then not the core, and freezing them would
/// leave out a valence orbital.
pub fn check_perturbative_reference(
    mol: &Molecule,
    scf: &ScfResult,
    frozen_core: usize,
    who: &str,
) -> Result<(), FerricError> {
    require_occupied_first(mol, scf, who)?;
    let view = crate::semicanonical::unrestricted_reference(mol, scf)?;
    let blocks = spin_blocks(mol, &view, who)?;
    let mut spins = Vec::with_capacity(blocks.len());
    for b in &blocks {
        let (occ, vir) = b.eps.split_at(b.nocc);
        let core = &occ[..frozen_core.min(b.nocc)];
        let (top_core, lumo) = frontier(core, vir);
        if top_core > lumo {
            return Err(FerricError::General(format!(
                "{who}: frozen_core = {frozen_core}, but the {} core has a hole: a virtual \
                 orbital at {lumo:.6} Ha lies below the highest orbital that would be frozen \
                 ({top_core:.6} Ha). Set frozen_core = 0 for this reference",
                b.label
            )));
        }
        spins.push((&occ[core.len()..], vir));
    }
    if let Some(warning) = denominator_warning(&spins, who) {
        if ferric_core::parallel::ParallelContext::default().is_root() {
            eprintln!("{warning}");
        }
    }
    Ok(())
}

/// What to say about the denominators `ε_a + ε_b − ε_i − ε_j` over the active
/// `(occupied, virtual)` energies of each spin; `None` when all are at least
/// [`SMALL_DENOMINATOR`].
fn denominator_warning(spins: &[(&[f64], &[f64])], who: &str) -> Option<String> {
    // With every gap positive the smallest denominator is twice the smallest gap.
    let gap = spins
        .iter()
        .map(|(occ, vir)| {
            let (homo, lumo) = frontier(occ, vir);
            lumo - homo
        })
        .fold(f64::INFINITY, f64::min);
    if 2.0 * gap >= SMALL_DENOMINATOR {
        return None;
    }
    let mut x: Vec<f64> = spins
        .iter()
        .flat_map(|(occ, vir)| occ.iter().flat_map(move |i| vir.iter().map(move |a| a - i)))
        .collect();
    x.sort_unstable_by(f64::total_cmp);
    let smallest = smallest_pair_sum(&x);
    let negative = x.iter().take_while(|v| **v < 0.0).count();
    Some(if negative == 0 {
        format!(
            "WARNING: {who}: the smallest denominator e_a + e_b - e_i - e_j is {smallest:.4} Ha; \
             the perturbation series is not reliable for this reference"
        )
    } else {
        format!(
            "WARNING: {who}: the reference is not aufbau: {negative} of {} orbital excitations \
             e_a - e_i are negative (lowest {:.4} Ha), so some denominators have the opposite \
             sign; the smallest |e_a + e_b - e_i - e_j| is {smallest:.4} Ha",
            x.len(),
            x[0]
        )
    })
}

/// `min |x_p + x_q|` over all pairs, `p = q` included, of ascending `x`;
/// infinite for an empty list.
fn smallest_pair_sum(x: &[f64]) -> f64 {
    let (mut lo, mut hi) = (0, x.len());
    let mut best = f64::INFINITY;
    while lo < hi {
        let sum = x[lo] + x[hi - 1];
        best = best.min(sum.abs());
        if sum < 0.0 {
            lo += 1;
        } else {
            hi -= 1;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_gap_is_finite_and_positive() {
        assert_eq!(ungapped(&[-1.0, -0.5], &[0.1, 0.4]), None);
        assert_eq!(ungapped(&[-0.5, 0.2], &[0.1]), Some((0.2, 0.1)));
        assert_eq!(ungapped(&[0.1], &[0.1]), Some((0.1, 0.1)));
        assert!(ungapped(&[f64::NAN, -0.5], &[0.1]).is_some());
        assert!(ungapped(&[-0.5], &[]).is_some());
    }

    /// Against the double loop, on lists with and without a sign change.
    #[test]
    fn smallest_pair_sum_matches_the_double_loop() {
        for x in [
            vec![-20.0f64, -19.2, -3.0, 0.4, 2.9, 11.0, 19.25, 30.0],
            vec![-5.0, -4.0, -0.3],
            vec![0.2, 0.7, 1.5],
            vec![-1.0, 0.01, 3.0],
        ] {
            let brute = x
                .iter()
                .flat_map(|a| x.iter().map(move |b| (a + b).abs()))
                .fold(f64::INFINITY, f64::min);
            assert_eq!(smallest_pair_sum(&x), brute, "{x:?}");
        }
        assert_eq!(smallest_pair_sum(&[]), f64::INFINITY);
    }

    #[test]
    fn denominators_are_reported_when_small_or_of_the_other_sign() {
        let warn = |occ: &[f64], vir: &[f64]| denominator_warning(&[(occ, vir)], "t");
        assert_eq!(warn(&[-1.0, -0.5], &[0.1]), None);
        let small = warn(&[-0.5], &[-0.49, 1.0]).unwrap();
        assert!(small.contains("0.0200"), "{small}");
        // A core hole: the only virtual below the occupied orbital.
        let hole = warn(&[-1.0], &[-20.0, 0.5]).unwrap();
        assert!(hole.contains("1 of 2") && hole.contains("-19.0"), "{hole}");
        // An empty spin has no denominators.
        assert_eq!(warn(&[], &[0.1]), None);
    }
}
