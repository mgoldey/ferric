//! Direct RPA by the plasmon formula: one dense eigenvalue problem over the
//! excitations, with no frequency grid and no iteration. The reference route
//! for the others on small molecules.
//!
//! With the excitations `n = (i, a, σ)`, gaps `Δ_n` and couplings
//! `K = BᵀB` (`B` the metric-dressed `(P|ia)_σ`), the RPA excitation energies
//! `Ω` are the square roots of the eigenvalues of
//!
//! ```text
//! Δ^½ (Δ + 2K) Δ^½ = Δ² + 2 (B Δ^½)ᵀ (B Δ^½),
//! E_c = ½ (Σ Ω − Σ Δ − tr K).
//! ```
//!
//! For a closed shell only the spin-summed combination of each `(i, a)`
//! couples, with `K = 2 BᵀB` (book section "dRPA three ways").

use ferric_core::mol::Molecule;
use ferric_core::orbitals::OrbitalSpaces;
use ferric_core::FerricError;
use ferric_mo::intermediates::{
    compute_rpa_intermediates, compute_rpa_intermediates_spin, RpaIntermediates,
};
use ferric_scf::{PreparedAux, ScfResult, Spin};
use ndarray::{concatenate, Array2, ArrayView2, Axis};

/// A plasmon-formula energy, Eh.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlasmonEnergy {
    /// dRPA correlation energy.
    pub e_rpa: f64,
    /// Second-order singles of a ROHF reference; `None` for any other.
    pub e_singles: Option<f64>,
    /// Excitations in the eigenvalue problem.
    pub n_excitations: usize,
}

/// The excitations of the per-spin `(occupied, virtual)` counts `dims` (one
/// entry for a closed shell).
fn excitations(dims: &[(usize, usize)]) -> usize {
    dims.iter()
        .fold(0, |n, (o, v)| n.saturating_add(o.saturating_mul(*v)))
}

/// Peak bytes of the run: the factor and its scaled copy, the matrix and the
/// eigensolver's copy of it. An unrestricted run also joins two spin blocks.
fn peak_bytes(dims: &[(usize, usize)], naux: usize) -> usize {
    let n = excitations(dims);
    let factors = if dims.len() > 1 { 3 } else { 2 };
    n.saturating_mul(factors * naux)
        .saturating_add(n.saturating_mul(n).saturating_mul(2))
        .saturating_mul(8)
}

fn refuse_over_budget(
    dims: &[(usize, usize)],
    naux: usize,
    budget: Option<usize>,
) -> Result<(), FerricError> {
    ferric_core::memory::check_alloc(
        &format!(
            "dRPA plasmon formula ({} excitations, naux {naux})",
            excitations(dims)
        ),
        peak_bytes(dims, naux),
        ferric_core::memory::resolve_budget_bytes(budget),
    )
}

/// The memory check of [`plasmon_rpa_on`] from the molecule and the sizes
/// alone, for a driver to make before the reference SCF. `nmo` counts the
/// orbitals the SCF will keep.
///
/// # Errors
/// A frozen core that leaves nothing to correlate, or a peak over the budget.
pub fn plasmon_preflight(
    mol: &Molecule,
    unrestricted: bool,
    (nmo, naux): (usize, usize),
    frozen_core: usize,
    budget: Option<usize>,
) -> Result<(), FerricError> {
    let spaces = if unrestricted {
        OrbitalSpaces::unrestricted(mol, [nmo; 2], frozen_core)?
    } else {
        OrbitalSpaces::restricted(mol, nmo, frozen_core)?
    };
    let dims: Vec<_> = spaces.spins().map(|s| (s.nocc, s.nvir)).collect();
    refuse_over_budget(&dims, naux, budget)
}

/// The dRPA correlation energy of `scf` (RHF, UHF or ROHF) by the plasmon
/// formula, with the Coulomb interaction in the fitting set of `aux`.
///
/// # Errors
/// A reference of another system, no virtual orbitals, a closed gap, or a peak
/// over the budget.
pub fn plasmon_rpa_on(
    aux: &PreparedAux<'_>,
    scf: &ScfResult,
    frozen_core: usize,
    budget: Option<usize>,
) -> Result<PlasmonEnergy, FerricError> {
    let sys = aux.system();
    aux.check_reference(scf)?;
    let e_singles = crate::reference_singles(sys.mol(), scf, frozen_core)?;
    let (b, gaps, spin_factor) = match scf.spin {
        Spin::Restricted => {
            aux.check_restricted_reference(scf)?;
            aux.check_virtual_orbitals("plasmon_rpa_on", scf)?;
            ferric_scf::occupations::require_gap(sys.mol(), scf, "dRPA")?;
            closed_shell_factor(aux, scf, frozen_core, budget)?
        }
        _ => open_shell_factor(aux, scf, frozen_core, budget)?,
    };
    Ok(PlasmonEnergy {
        e_rpa: plasmon_energy(b, &gaps, spin_factor)?,
        e_singles,
        n_excitations: gaps.len(),
    })
}

type Factor = (Array2<f64>, Vec<f64>, f64);

fn closed_shell_factor(
    aux: &PreparedAux<'_>,
    scf: &ScfResult,
    frozen_core: usize,
    budget: Option<usize>,
) -> Result<Factor, FerricError> {
    let sys = aux.system();
    let spaces = scf.orbital_spaces(sys.mol(), frozen_core)?;
    let dims: Vec<_> = spaces.spins().map(|s| (s.nocc, s.nvir)).collect();
    refuse_over_budget(&dims, aux.basis().nbasis(), budget)?;
    let ao = Some(ferric_core::memory::resolve_budget_bytes(budget));
    let inter = compute_rpa_intermediates(sys.basis(), aux.basis(), sys.op(), scf, &spaces, ao)?;
    let gaps = gaps_of(&inter, scf.eps_r());
    Ok((inter.b_ov, gaps, 2.0))
}

fn open_shell_factor(
    aux: &PreparedAux<'_>,
    scf: &ScfResult,
    frozen_core: usize,
    budget: Option<usize>,
) -> Result<Factor, FerricError> {
    let sys = aux.system();
    // ROHF -> per-spin semi-canonical orbitals and energies; UHF borrowed.
    let view = ferric_scf::semicanonical::unrestricted_reference(sys.mol(), scf)?;
    let scf: &ScfResult = &view;
    let spaces = scf.orbital_spaces(sys.mol(), frozen_core)?;
    let dims: Vec<_> = spaces.spins().map(|s| (s.nocc, s.nvir)).collect();
    refuse_over_budget(&dims, aux.basis().nbasis(), budget)?;
    let ao = Some(ferric_core::memory::resolve_budget_bytes(budget));
    let spin = |alpha: bool| {
        compute_rpa_intermediates_spin(sys.basis(), aux.basis(), sys.op(), scf, &spaces, ao, alpha)
    };
    let (a, b) = (spin(true)?, spin(false)?);
    crate::refuse_ungapped_spins([
        a.orbital_space().active_energies(scf.eps_a()),
        b.orbital_space().active_energies(scf.eps_b()),
    ])?;
    let mut gaps = gaps_of(&a, scf.eps_a());
    gaps.extend(gaps_of(&b, scf.eps_b()));
    let joined = concatenate(Axis(1), &[a.b_ov.view(), b.b_ov.view()])
        .map_err(|e| FerricError::General(format!("dRPA plasmon: joining the spins: {e}")))?;
    Ok((joined, gaps, 1.0))
}

/// `Δ_ia` in the column order of `inter.b_ov`.
fn gaps_of(inter: &RpaIntermediates, eps: &[f64]) -> Vec<f64> {
    let (occ, vir) = inter.orbital_space().active_energies(eps);
    occ.iter()
        .flat_map(|i| vir.iter().map(move |a| a - i))
        .collect()
}

/// `½ (Σ Ω − Σ Δ − tr K)` for `K = spin_factor · BᵀB`. The gaps are positive
/// and `K` has no negative eigenvalue, so every `Ω²` is positive.
fn plasmon_energy(mut b: Array2<f64>, gaps: &[f64], spin_factor: f64) -> Result<f64, FerricError> {
    let trace_k = spin_factor * b.iter().map(|x| x * x).sum::<f64>();
    let roots = ArrayView2::from_shape((1, gaps.len()), gaps)
        .map_err(|e| FerricError::General(format!("dRPA plasmon: {e}")))?
        .mapv(f64::sqrt);
    b *= &roots;
    let mut m = b.t().dot(&b);
    drop(b);
    m *= 2.0 * spin_factor;
    for (n, gap) in gaps.iter().enumerate() {
        m[(n, n)] += gap * gap;
    }
    let squares = ferric_core::linalg::eigvalsh_dc(&m, ferric_core::linalg::Uplo::Upper)?;
    if let Some(w) = squares.iter().find(|w| w.is_nan() || **w <= 0.0) {
        return Err(FerricError::General(format!(
            "dRPA plasmon: a squared excitation energy is {w}, not positive"
        )));
    }
    let shift: f64 = squares.iter().map(|w| w.sqrt()).sum::<f64>() - gaps.iter().sum::<f64>();
    Ok(0.5 * (shift - trace_k))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One excitation: `E = ½(√(Δ(Δ + 2K)) − Δ − K)` with `K = g b²`.
    #[test]
    fn one_excitation_is_the_closed_form() {
        for g in [1.0, 2.0] {
            let (gap, b) = (0.7_f64, 0.4_f64);
            let k = g * b * b;
            let want = 0.5 * ((gap * (gap + 2.0 * k)).sqrt() - gap - k);
            let got = plasmon_energy(Array2::from_elem((1, 1), b), &[gap], g).unwrap();
            assert!((got - want).abs() < 1e-15, "{got} vs {want}");
        }
    }

    /// Two equal spin blocks give the closed shell's spin-summed problem.
    #[test]
    fn equal_spins_are_the_closed_shell() {
        let b = ndarray::array![[0.3, -0.2, 0.1], [0.05, 0.25, -0.15]];
        let gaps = [0.5, 0.8, 1.4];
        let closed = plasmon_energy(b.clone(), &gaps, 2.0).unwrap();
        let both = concatenate(Axis(1), &[b.view(), b.view()]).unwrap();
        let doubled = [gaps, gaps].concat();
        let open = plasmon_energy(both, &doubled, 1.0).unwrap();
        assert!((closed - open).abs() < 1e-14, "{closed} vs {open}");
    }
}
