//! MBD@rsSCS evaluated on an SCF density: Hirshfeld volume ratios from the
//! molecular density, the MBD@rsSCS energy, and its nuclear gradient.
//!
//! The volume ratio of atom A is `r_A = v_A / v_A^free`, with
//! `v_A = ∫ w_A ρ |r − R_A|³` from [`atomic_effective_volumes_hirshfeld`] and
//! `v_A^free` the same integral on the same atom-centred Becke–Lebedev
//! quadrature for the isolated neutral atom ([`live_free_atom_volume`]): the
//! volumes and ratios of the TS C6 path. The weights `w_A` and `v_A^free` come
//! from the same free atom, spherical and non-spin-polarised
//! ([`SphericalFreeAtom`]), that [`MbdFreeAtomCache`] solves once per element.
//!
//! Why this grid: the `r³` moment of a diffuse atom reaches far out (cutting
//! it at 6 Bohr loses 24% of a free Li and 2.3% of a free C in aug-cc-pVDZ, PBE),
//! its radial shells cover that tail to 1.1e-6 relative or better (H, Li, C, O
//! in cc-pVDZ and aug-cc-pVDZ, 75 against 400 shells), and its points are a
//! fixed set riding on the atoms, so the volumes have no jumps as atoms move.
//!
//! The exact nuclear gradient, returned by [`mbd_rsscs_for_scf`], is
//! ```text
//!   dE/dR_B = ∂E/∂R_B |_{ratios fixed}                      (mbd_rsscs_gradient)
//!           + Σ_A c_A dv_A/dR_B |_{D fixed, grid riding}    (hirshfeld_volume_gradient)
//!           − ½ Tr[V D Sˣ D]   (UKS: − Σ_σ Tr[V D_σ Sˣ D_σ];   (orthonormality)
//!                               ROKS: − Tr[Sˣ W_Q], see below)
//!           + Σ_ai Z_ai ∂F_ai/∂R_B                           (orbital relaxation)
//!   c_A = (∂E/∂r_A) / v_A^free,   V = ∂(Σ_A c_A v_A)/∂D
//! ```
//! The first three are the derivative with the occupied orbitals held fixed
//! (`gradient_unrelaxed`, also returned by [`mbd_rsscs_for_density`]); the
//! orthonormality term keeps them orthonormal as the basis moves. The volume
//! term carries the motion of the grid points and of their Becke weights, so
//! its sum over atoms vanishes. The relaxation term is the
//! KS Z-vector of [`ferric_scf::zvector_ks`] (closed-shell for RKS, coupled
//! α/β for UKS, three-block closed/open/virtual for ROKS) with V as its
//! right-hand side; MBD depends on the total density, so both spins see the
//! same V. For ROKS the closed and open orbitals are re-orthonormalized as one
//! set, so W_Q = D_α V D_α + P_c V P_c + ½ (P_c V P_o + P_o V P_c) carries a
//! closed–open cross term.
//!
//! Measured against central FD (h = 1e-3 Bohr) of the full SCF + MBD pipeline
//! at 6-31G (`tests/mbd_scf_gradient.rs`): ≤ 3.5e-9 Hartree/Bohr for H2O with
//! PBE, PBE0, HSE06 and PBE + RI-J; 2.0e-10 for NH3/PBE. The relaxation term
//! alone is 1.0e-5 (H2O) and 1.6e-6 (NH3) and matches FD to 3.5e-9. The
//! proatom interpolant is C2 in r (see `RadialProatom`), so the volumes and
//! the energy are smooth in the nuclear coordinates and the FD step needs no
//! special choice.
//!
//! UKS (`tests/mbd_scf_gradient_uks.rs`, h = 3e-5 Bohr): ≤ 1.9e-9 for NH2,
//! OH and O2 at 6-31G with PBE, PBE0 and HSE06, 6.0e-9 / 5.0e-9 for OH with
//! PBE + RI-J / PBE0 + RI-JK (the Z-vector Hessian uses exact J/K), against a
//! relaxation term of 2.7e-6 to 1.0e-5; an RKS result run through the UKS
//! path reproduces the closed-shell gradient to 3e-14.
//!
//! ROKS (`tests/mbd_scf_gradient_roks.rs`, h = 1e-3 Bohr): ≤ 2.1e-11 for HCO,
//! NH2 (doublets), CH2 and O2 (triplets) at 6-31G with PBE and PBE0, ≤ 4.5e-10
//! with HSE06 and 7.5e-9 for HCO with PBE + RI-J (the Z-vector Hessian uses
//! exact J/K), against a relaxation term of 2.7e-6 to 9.8e-6; an RKS result
//! run through the ROKS path reproduces the closed-shell gradient to 2.7e-14.

use std::collections::BTreeMap;

use ferric_core::basis::BasisSet;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::properties::{
    free_atom_functional, scf_proatom_radii, spherically_averaged_proatom, RadialProatom,
    SphericalFreeAtom,
};
use ferric_scf::rhf::RhfConfig;
use ferric_scf::screening::SchwarzBounds;
use ndarray::Array2;

use crate::dispersion::mbd_rsscs::{
    mbd_rsscs_energy, mbd_rsscs_gradient, MbdRsscsConfig, MbdRsscsResult,
};
use crate::properties::{
    atomic_effective_volumes_hirshfeld, hirshfeld_volume_gradient, ProatomProvider,
};

/// The free atom of one element as TS and MBD@rsSCS use it. Both numbers come
/// from the same density, so numerator and denominator of a volume ratio know
/// the same atom.
#[derive(Debug, Clone)]
struct FreeAtom {
    /// Hirshfeld weight of the element's atoms in a molecule.
    proatom: RadialProatom,
    /// `v_free = ∫ ρ r³` (Bohr³).
    volume: f64,
}

impl FreeAtom {
    /// Solve [`SphericalFreeAtom`] for `z` and tabulate it.
    fn solve(
        ctx: &ParallelContext,
        z: i32,
        bs: &BasisSet,
        op: Operator,
        rhf_config: &RhfConfig,
    ) -> Result<Self, FerricError> {
        let atom = SphericalFreeAtom::solve(ctx, z, bs, op, rhf_config)?;
        let volume =
            atomic_effective_volumes_hirshfeld(&atom.molecule, &atom.basis, &atom.density, None)?
                .first()
                .copied()
                .unwrap_or(f64::NAN);
        if !(volume.is_finite() && volume > 0.0) {
            return Err(FerricError::General(format!(
                "free-atom volume of Z={z} is {volume}, not finite and > 0"
            )));
        }
        let proatom =
            spherically_averaged_proatom(z, &atom.basis, &atom.density, &scf_proatom_radii())?;
        Ok(Self { proatom, volume })
    }
}

/// Free-atom TS volume `v_free` (Bohr³) of neutral element `z` in basis `bs`:
/// the denominator of the Hirshfeld volume ratio, on the quadrature of
/// [`atomic_effective_volumes_hirshfeld`] that the molecular volumes of TS and
/// MBD@rsSCS are integrated on.
///
/// The atom is the spherical, non-spin-polarised one of [`SphericalFreeAtom`],
/// the convention of FHI-aims. Its volume is larger than that of the
/// spin-polarised ground state: 10.49 against 8.67 Bohr³ for H at the PBE basis
/// limit.
///
/// It carries `bs`'s effective core potential for `z`, if any, so an ECP atom's
/// free volume is the valence-density volume its molecular volume is compared
/// to. The molecule's environment (point charges and field, COSMO/PCM solvent,
/// polarizable sites, cDFT constraints) is not applied to it.
///
/// # Errors
///
/// Those of [`SphericalFreeAtom::solve`] and of the volume integral. Nothing is
/// substituted.
pub fn live_free_atom_volume(
    ctx: &ParallelContext,
    z: usize,
    bs: &BasisSet,
    op: Operator,
    rhf_config: &RhfConfig,
) -> Result<f64, FerricError> {
    FreeAtom::solve(ctx, element_number(z)?, bs, op, rhf_config).map(|a| a.volume)
}

/// `z` in the type of [`ferric_core::mol::Atom::z`].
fn element_number(z: usize) -> Result<i32, FerricError> {
    i32::try_from(z)
        .map_err(|_| FerricError::General(format!("live_free_atom_volume: invalid Z={z}")))
}

/// Per-element free-atom data for the TS and MBD@rsSCS volume ratios, built once
/// and reused across geometries: the proatom (the Hirshfeld weight) and the
/// volume (the ratio denominator) of one [`SphericalFreeAtom`] per element.
#[derive(Debug, Clone)]
pub struct MbdFreeAtomCache {
    atoms: BTreeMap<i32, FreeAtom>,
    functional: String,
}

impl MbdFreeAtomCache {
    /// Solve each distinct element of `mol` once.
    ///
    /// # Errors
    ///
    /// Any element whose free atom fails (named in the message). Nothing falls
    /// back to a Slater proatom or a table volume here.
    pub fn build(
        ctx: &ParallelContext,
        mol: &Molecule,
        bs: &BasisSet,
        op: Operator,
        rhf_config: &RhfConfig,
    ) -> Result<Self, FerricError> {
        let mut atoms = BTreeMap::new();
        for atom in &mol.atoms {
            if let std::collections::btree_map::Entry::Vacant(slot) = atoms.entry(atom.z) {
                slot.insert(FreeAtom::solve(ctx, atom.z, bs, op, rhf_config)?);
            }
        }
        Ok(Self {
            atoms,
            functional: free_atom_functional(rhf_config)?,
        })
    }

    /// Proatom provider over the cached elements: neutral (`q == 0`) only;
    /// `None` for any other charge state or an element not in the cache. The
    /// Hirshfeld routines substitute the Slater proatom for `None`, so for a
    /// molecule whose elements were all cached by [`build`](Self::build) that
    /// fallback never fires.
    pub fn proatom(&self) -> impl Fn(i32, i32) -> Option<RadialProatom> + '_ {
        move |z: i32, q: i32| {
            if q != 0 {
                return None;
            }
            self.atoms.get(&z).map(|a| a.proatom.clone())
        }
    }

    /// The functional the free atoms were solved with ([`free_atom_functional`]).
    pub fn functional(&self) -> &str {
        &self.functional
    }

    /// Cached free-atom volume of element `z` (Bohr³).
    pub fn free_volume(&self, z: usize) -> Option<f64> {
        self.atoms.get(&i32::try_from(z).ok()?).map(|a| a.volume)
    }
}

/// MBD@rsSCS on an SCF density (see the module doc).
#[derive(Debug, Clone)]
pub struct MbdScfResult {
    /// MBD@rsSCS dispersion energy (Hartree).
    pub energy: f64,
    /// Hirshfeld effective volumes v_A (Bohr³).
    pub volumes: Vec<f64>,
    /// Free-atom volumes v_A^free (Bohr³), per atom.
    pub free_volumes: Vec<f64>,
    /// r_A = v_A / v_A^free.
    pub volume_ratios: Vec<f64>,
    /// The full MBD@rsSCS result.
    pub rsscs: MbdRsscsResult,
    /// The exact analytic nuclear gradient, (natoms,3), Hartree/Bohr:
    /// `gradient_unrelaxed + gradient_relaxation`. Set only by
    /// [`mbd_rsscs_for_scf`], which has the SCF needed for the relaxation term.
    pub gradient: Option<Array2<f64>>,
    /// The gradient with the occupied orbitals held fixed (no orbital
    /// relaxation): fixed-ratio term + fixed-D volume term + orthonormality
    /// term. Set when a gradient was requested.
    pub gradient_unrelaxed: Option<Array2<f64>>,
    /// The orbital-relaxation term Σ Z_ai ∂F_ai/∂R (Z-vector, see
    /// [`ferric_scf::zvector_ks`]). Set only by [`mbd_rsscs_for_scf`].
    pub gradient_relaxation: Option<Array2<f64>>,
    /// The axis-rotation null mode the open-shell Z-vector removed (linear
    /// molecules in a symmetry-broken state, e.g. ²Π radicals; issue #265),
    /// or `None` (no such mode, or no relaxation term was formed).
    pub null_mode: Option<ferric_scf::zvector_ks::NullModeDiagnostics>,
    /// Term 1 alone (ratios fixed), for diagnostics/tests.
    pub gradient_fixed_ratios: Option<Array2<f64>>,
    /// Volume term at fixed AO density matrix (AOs, proatoms and the
    /// quadrature follow the atoms), for diagnostics/tests.
    pub gradient_volume_fixed_d: Option<Array2<f64>>,
    /// Orbital-orthonormality term −½ Tr[V D S^x D], V = ∂(Σ c_A v_A)/∂D,
    /// for diagnostics/tests.
    pub gradient_orthonormality: Option<Array2<f64>>,
    /// V = ∂E_MBD/∂D (AO, symmetric) at fixed geometry: the right-hand side
    /// of the Z-vector equation. Set when a gradient was requested.
    pub density_derivative: Option<Array2<f64>>,
}

/// MBD@rsSCS energy (and, with `want_gradient`, nuclear gradient) for the
/// total AO density `density_total` of `mol` in `bs`.
///
/// Volumes: [`atomic_effective_volumes_hirshfeld`] with `cache`'s proatoms;
/// ratios against `cache`'s free volumes. Gradient: `∂E/∂R|_ratios` from
/// [`mbd_rsscs_gradient`] plus [`hirshfeld_volume_gradient`] contracted with
/// `de_dv_A = (∂E/∂r_A) / v_A^free`, plus the
/// orthonormality term: `gradient_unrelaxed`, the
/// derivative with the occupied orbitals held fixed (see the module doc).
/// The orbital relaxation needs the SCF: [`mbd_rsscs_for_scf`]. The gradient
/// requires a closed-shell density (checked:
/// D S D = 2D); `want_gradient` on an open-shell density is an error.
///
/// # Errors
///
/// An element of `mol` missing from `cache`, a non-positive volume, and any
/// error of the volume, MBD or gradient routines.
pub fn mbd_rsscs_for_density(
    cache: &MbdFreeAtomCache,
    mol: &Molecule,
    bs: &BasisSet,
    density_total: &Array2<f64>,
    config: &MbdRsscsConfig,
    want_gradient: bool,
) -> Result<MbdScfResult, FerricError> {
    mbd_rsscs_impl(
        cache,
        mol,
        bs,
        density_total,
        OccupiedDensities::Closed,
        config,
        want_gradient,
    )
}

/// [`mbd_rsscs_for_density`] for an open-shell (UKS) reference given its spin
/// densities `d_alpha`, `d_beta` (each D_σ = C_σ,occ C_σ,occᵀ). The volumes,
/// energy and every gradient term but one use the total density
/// D_α + D_β; the orthonormality term keeps each spin's occupied orbitals
/// orthonormal, −Σ_σ Tr[V D_σ Sˣ D_σ] (checked: D_σ S D_σ = D_σ).
///
/// # Errors
///
/// Those of [`mbd_rsscs_for_density`]; with `want_gradient`, spin densities
/// that are not idempotent in the S metric.
pub fn mbd_rsscs_for_spin_densities(
    cache: &MbdFreeAtomCache,
    mol: &Molecule,
    bs: &BasisSet,
    d_alpha: &Array2<f64>,
    d_beta: &Array2<f64>,
    config: &MbdRsscsConfig,
    want_gradient: bool,
) -> Result<MbdScfResult, FerricError> {
    let total = d_alpha + d_beta;
    mbd_rsscs_impl(
        cache,
        mol,
        bs,
        &total,
        OccupiedDensities::Open {
            alpha: d_alpha,
            beta: d_beta,
        },
        config,
        want_gradient,
    )
}

/// [`mbd_rsscs_for_density`] for a restricted open-shell (ROKS) reference
/// given its spin densities `d_alpha` = P_c + P_o and `d_beta` = P_c (one set
/// of spatial orbitals: closed, open). As for UKS, everything but the
/// orthonormality term uses the total density. The closed and open orbitals
/// are re-orthonormalized as ONE set, so the term carries a closed–open cross
/// piece: −Tr\[Sˣ W_Q\], W_Q = D_α V D_α + P_c V P_c + ½ (P_c V P_o + P_o V P_c)
/// (see [`ferric_scf::zvector_ks`], "Restricted open-shell (ROKS)
/// references"). Checked: D_σ S D_σ = D_σ and D_α S D_β = D_β.
///
/// # Errors
///
/// Those of [`mbd_rsscs_for_density`]; with `want_gradient`, spin densities
/// that are not idempotent in the S metric or a β space not inside the α one.
pub fn mbd_rsscs_for_restricted_open_densities(
    cache: &MbdFreeAtomCache,
    mol: &Molecule,
    bs: &BasisSet,
    d_alpha: &Array2<f64>,
    d_beta: &Array2<f64>,
    config: &MbdRsscsConfig,
    want_gradient: bool,
) -> Result<MbdScfResult, FerricError> {
    let total = d_alpha + d_beta;
    mbd_rsscs_impl(
        cache,
        mol,
        bs,
        &total,
        OccupiedDensities::RestrictedOpen {
            alpha: d_alpha,
            beta: d_beta,
        },
        config,
        want_gradient,
    )
}

/// How the occupied orbitals behind the total density are held orthonormal.
#[derive(Clone, Copy)]
enum OccupiedDensities<'a> {
    /// Closed shell: D = 2 C_occ C_occᵀ, the total density.
    Closed,
    /// Open shell: D_σ = C_σ,occ C_σ,occᵀ per spin.
    Open {
        alpha: &'a Array2<f64>,
        beta: &'a Array2<f64>,
    },
    /// Restricted open shell: shared spatial orbitals, D_α = P_c + P_o,
    /// D_β = P_c, closed and open orthonormalized together.
    RestrictedOpen {
        alpha: &'a Array2<f64>,
        beta: &'a Array2<f64>,
    },
}

fn mbd_rsscs_impl(
    cache: &MbdFreeAtomCache,
    mol: &Molecule,
    bs: &BasisSet,
    density_total: &Array2<f64>,
    occupied: OccupiedDensities<'_>,
    config: &MbdRsscsConfig,
    want_gradient: bool,
) -> Result<MbdScfResult, FerricError> {
    let natoms = mol.atoms.len();
    let mut z = Vec::with_capacity(natoms);
    let mut free_volumes = Vec::with_capacity(natoms);
    for (i, atom) in mol.atoms.iter().enumerate() {
        let zu = usize::try_from(atom.z).map_err(|_| {
            FerricError::General(format!("mbd_rsscs_for_density: invalid Z={}", atom.z))
        })?;
        let vf = cache.free_volume(zu).ok_or_else(|| {
            FerricError::General(format!(
                "mbd_rsscs_for_density: atom {i} ({}, Z={zu}) has no cached free atom; \
                 build the MbdFreeAtomCache from a molecule containing every element",
                atom.symbol
            ))
        })?;
        z.push(zu);
        free_volumes.push(vf);
    }
    let positions: Vec<[f64; 3]> = mol.atoms.iter().map(|a| [a.x, a.y, a.zpos]).collect();

    let provider = cache.proatom();
    let provider_ref: &ProatomProvider = &provider;
    let volumes = atomic_effective_volumes_hirshfeld(mol, bs, density_total, Some(provider_ref))?;
    let volume_ratios: Vec<f64> = volumes
        .iter()
        .zip(&free_volumes)
        .map(|(v, vf)| v / vf)
        .collect();

    if !want_gradient {
        let rsscs = mbd_rsscs_energy(&z, &positions, &volume_ratios, config)?;
        return Ok(MbdScfResult {
            energy: rsscs.energy,
            volumes,
            free_volumes,
            volume_ratios,
            rsscs,
            gradient: None,
            gradient_unrelaxed: None,
            gradient_relaxation: None,
            null_mode: None,
            gradient_fixed_ratios: None,
            gradient_volume_fixed_d: None,
            gradient_orthonormality: None,
            density_derivative: None,
        });
    }

    let (g, de_dr) = mbd_rsscs_gradient(&z, &positions, &volume_ratios, config)?;
    if g.d_positions.len() != natoms || de_dr.len() != natoms {
        return Err(FerricError::General(format!(
            "mbd_rsscs_for_density: MBD gradient returned {} positions / {} ratio \
             derivatives for {natoms} atoms",
            g.d_positions.len(),
            de_dr.len()
        )));
    }
    let mut fixed = Array2::<f64>::zeros((natoms, 3));
    for (a, row) in g.d_positions.iter().enumerate() {
        for k in 0..3 {
            fixed[(a, k)] = row[k];
        }
    }
    let de_dv: Vec<f64> = de_dr
        .iter()
        .zip(&free_volumes)
        .map(|(d, vf)| d / vf)
        .collect();
    let term2 = hirshfeld_volume_gradient(mol, bs, density_total, Some(provider_ref), &de_dv)?;
    let (orth, v) = orthonormality_term(mol, bs, density_total, occupied, provider_ref, &de_dv)?;
    let full = &fixed + &term2 + &orth;
    Ok(MbdScfResult {
        energy: g.result.energy,
        volumes,
        free_volumes,
        volume_ratios,
        rsscs: g.result,
        gradient: None,
        gradient_unrelaxed: Some(full),
        gradient_relaxation: None,
        null_mode: None,
        gradient_fixed_ratios: Some(fixed),
        gradient_volume_fixed_d: Some(term2),
        gradient_orthonormality: Some(orth),
        density_derivative: Some(v),
    })
}

/// The change of Σ_A c_A v_A from keeping the occupied orbitals orthonormal
/// as the basis moves (dC_occ = −½ C_occ S^x_oo at fixed orbital rotation):
/// closed shell, D = 2 C_occ C_occᵀ, dD = −½ D S^x D, term −½ Tr[V D S^x D];
/// open shell, D_σ = C_σ,occ C_σ,occᵀ, dD_σ = −D_σ S^x D_σ, term
/// −Σ_σ Tr[V D_σ S^x D_σ]; restricted open shell (closed + open
/// orthonormalized as one set), term −Tr[S^x W_Q] with
/// W_Q = D_α V D_α + P_c V P_c + ½ (P_c V P_o + P_o V P_c). Returns the term
/// and V.
fn orthonormality_term(
    mol: &Molecule,
    bs: &BasisSet,
    density_total: &Array2<f64>,
    occupied: OccupiedDensities<'_>,
    provider: &ProatomProvider,
    de_dv: &[f64],
) -> Result<(Array2<f64>, Array2<f64>), FerricError> {
    let prep = PreparedBasis::new(mol, bs)?;
    let s = ferric_integrals::oneelectron::overlap(&prep);
    // Projector check: D S D = occ·D (occ = 2 closed shell, 1 per spin). A
    // density that fails it is not what the term above assumes.
    let check = |d: &Array2<f64>, occ: f64, what: &str| -> Result<(), FerricError> {
        let dsd = d.dot(&s).dot(d);
        let scale = d.iter().fold(0.0_f64, |m, v| m.max(v.abs())).max(1.0);
        let resid = (&dsd - &(d * occ))
            .iter()
            .fold(0.0_f64, |m, v| m.max(v.abs()));
        if resid > 1e-6 * scale {
            return Err(FerricError::General(format!(
                "mbd_rsscs_for_density: the MBD nuclear gradient needs {what}; \
                 max|D S D - {occ}D| = {resid:.3e}"
            )));
        }
        Ok(())
    };
    match occupied {
        OccupiedDensities::Closed => check(
            density_total,
            2.0,
            "a closed-shell (RKS) density (use mbd_rsscs_for_spin_densities for UKS)",
        )?,
        OccupiedDensities::Open { alpha, beta } => {
            check(alpha, 1.0, "an idempotent alpha spin density")?;
            check(beta, 1.0, "an idempotent beta spin density")?;
        }
        OccupiedDensities::RestrictedOpen { alpha, beta } => {
            check(alpha, 1.0, "an idempotent alpha spin density")?;
            check(beta, 1.0, "an idempotent beta spin density")?;
            // The closed space inside the occupied one: D_α S D_β = D_β.
            let scale = beta.iter().fold(0.0_f64, |m, v| m.max(v.abs())).max(1.0);
            let resid = (&alpha.dot(&s).dot(beta) - beta)
                .iter()
                .fold(0.0_f64, |m, v| m.max(v.abs()));
            if resid > 1e-6 * scale {
                return Err(FerricError::General(format!(
                    "mbd_rsscs_for_density: the ROKS MBD nuclear gradient needs the beta \
                     (closed) space inside the alpha one; max|D_a S D_b - D_b| = {resid:.3e}"
                )));
            }
        }
    }
    let v = crate::properties::hirshfeld_volume_density_derivative(mol, bs, Some(provider), de_dv)?;
    let g = match occupied {
        OccupiedDensities::Closed => {
            let dvd = density_total.dot(&v).dot(density_total);
            ferric_scf::gradient::overlap_deriv_contract(&prep, &dvd)? * -0.5
        }
        OccupiedDensities::Open { alpha, beta } => {
            let dvd = alpha.dot(&v).dot(alpha) + beta.dot(&v).dot(beta);
            -ferric_scf::gradient::overlap_deriv_contract(&prep, &dvd)?
        }
        OccupiedDensities::RestrictedOpen { alpha, beta } => {
            let p_o = alpha - beta;
            let cross = beta.dot(&v).dot(&p_o);
            let w_q =
                alpha.dot(&v).dot(alpha) + beta.dot(&v).dot(beta) + 0.5 * (&cross + &cross.t());
            -ferric_scf::gradient::overlap_deriv_contract(&prep, &w_q)?
        }
    };
    Ok((g, v))
}

/// MBD@rsSCS at the converged KS `result` of `config` with its exact nuclear
/// gradient, dispatching on `result.spin`:
///
/// * `Restricted` (RKS): [`mbd_rsscs_for_density`] plus the orbital-relaxation
///   term from [`ferric_scf::zvector_ks::relaxation_gradient_closed`];
/// * `Unrestricted` (UKS): [`mbd_rsscs_for_spin_densities`] plus the term from
///   [`ferric_scf::zvector_ks::relaxation_gradient_unrestricted`];
/// * `RestrictedOpen` (ROKS): [`mbd_rsscs_for_restricted_open_densities`]
///   plus the term from [`ferric_scf::zvector_ks::relaxation_gradient_roks`].
///
/// `gradient` is then the exact derivative of the energy the SCF + MBD
/// pipeline reports (see the module doc for the terms and their validation).
///
/// # Errors
///
/// Those of the density routines and every reference the Z-vector does not
/// support ([`ferric_scf::zvector_ks::unsupported_reason`],
/// [`ferric_scf::zvector_ks::unsupported_reason_unrestricted`],
/// [`ferric_scf::zvector_ks::unsupported_reason_roks`]): never an unrelaxed
/// gradient presented as the exact one.
#[allow(clippy::too_many_arguments)]
pub fn mbd_rsscs_for_scf(
    ctx: &ParallelContext,
    cache: &MbdFreeAtomCache,
    mol: &Molecule,
    bs: &BasisSet,
    op: Operator,
    rhf_config: &RhfConfig,
    result: &ferric_scf::ScfResult,
    config: &MbdRsscsConfig,
) -> Result<MbdScfResult, FerricError> {
    let unsupported = match result.spin {
        ferric_scf::Spin::Restricted => ferric_scf::zvector_ks::unsupported_reason(rhf_config),
        ferric_scf::Spin::Unrestricted => {
            ferric_scf::zvector_ks::unsupported_reason_unrestricted(rhf_config)
        }
        ferric_scf::Spin::RestrictedOpen => {
            ferric_scf::zvector_ks::unsupported_reason_roks(rhf_config)
        }
    };
    if let Some(r) = unsupported {
        return Err(FerricError::General(format!(
            "MBD@rsSCS nuclear gradient: the orbital-relaxation (Z-vector) term is not \
             available: {r}"
        )));
    }
    let beta = || {
        result.density_beta.as_ref().ok_or_else(|| {
            FerricError::General("mbd_rsscs_for_scf: open-shell result has no beta density".into())
        })
    };
    let mut out = match result.spin {
        ferric_scf::Spin::Unrestricted => mbd_rsscs_for_spin_densities(
            cache,
            mol,
            bs,
            &result.density_alpha,
            beta()?,
            config,
            true,
        )?,
        ferric_scf::Spin::RestrictedOpen => mbd_rsscs_for_restricted_open_densities(
            cache,
            mol,
            bs,
            &result.density_alpha,
            beta()?,
            config,
            true,
        )?,
        ferric_scf::Spin::Restricted => {
            mbd_rsscs_for_density(cache, mol, bs, result.density_r(), config, true)?
        }
    };
    let v = out.density_derivative.as_ref().ok_or_else(|| {
        FerricError::General("mbd_rsscs_for_scf: no density derivative was formed".into())
    })?;
    let prep = PreparedBasis::new(mol, bs)?;
    let bounds = SchwarzBounds::compute_for_screening(op, &prep, rhf_config.screening)?;
    // The Z-vector's direct J/K follow the SCF's `jk_digest`, as on the
    // SCF's own bounds (`quartet_scatter::DigestSlot`).
    bounds.digest.set(rhf_config.jk_digest);
    bounds.gc_kernel.set(rhf_config.gc_kernel);
    let (relax, null_mode) = match result.spin {
        ferric_scf::Spin::Unrestricted => {
            let r = ferric_scf::zvector_ks::relaxation_gradient_unrestricted(
                ctx, mol, &prep, bs, op, &bounds, rhf_config, result, v,
            )?;
            (r.gradient, r.null_mode)
        }
        ferric_scf::Spin::RestrictedOpen => {
            let r = ferric_scf::zvector_ks::relaxation_gradient_roks(
                ctx, mol, &prep, bs, op, &bounds, rhf_config, result, v,
            )?;
            (r.gradient, r.null_mode)
        }
        ferric_scf::Spin::Restricted => (
            ferric_scf::zvector_ks::relaxation_gradient_closed(
                ctx, mol, &prep, bs, op, &bounds, rhf_config, result, v,
            )?
            .gradient,
            None,
        ),
    };
    out.null_mode = null_mode;
    let unrelaxed = out.gradient_unrelaxed.as_ref().ok_or_else(|| {
        FerricError::General("mbd_rsscs_for_scf: no unrelaxed gradient was formed".into())
    })?;
    out.gradient = Some(unrelaxed + &relax);
    out.gradient_relaxation = Some(relax);
    Ok(out)
}
