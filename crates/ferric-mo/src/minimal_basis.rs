//! The minimal valence basis (STO-3G less any ECP core) on a molecule, and
//! its overlap with the orbital basis. The valence virtual space of the local
//! methods and the intrinsic atomic orbitals are both projected from it.

use ferric_core::basis::{BasisSet, Shell};
use ferric_core::mol::Molecule;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::oneelectron::overlap;
use ndarray::Array2;
use std::collections::HashMap;

/// Closed s, p and d subshells of the core an ECP of `n_core` electrons
/// replaces, or `None` for a count that is not one of these cores. Every core
/// an element up to Xe (the end of STO-3G) can have is listed: He, Ne, Ar,
/// Ar 3d¹⁰, Kr, Kr 4d¹⁰.
pub fn ecp_core_subshells(n_core: i32) -> Option<[usize; 3]> {
    Some(match n_core {
        0 => [0, 0, 0],
        2 => [1, 0, 0],
        10 => [2, 1, 0],
        18 => [3, 2, 0],
        28 => [3, 2, 1],
        36 => [4, 3, 1],
        46 => [4, 3, 2],
        _ => return None,
    })
}

/// The STO-3G shells of element `z` without the core subshells the ECP of
/// `obs_bs` replaces (all of them when it has no ECP for `z`).
///
/// # Why the valence-virtual count is then right
///
/// The all-electron minimal basis has one function per occupied or valence
/// atomic orbital, `n_min = Σ_A (n_core,A + n_val,A)`, and the all-electron
/// occupied space holds every core orbital, `n_occ = n_core + n_occ,val`. The
/// valence virtuals are the difference `n_min − n_occ = n_val − n_occ,val`:
/// the core cancels. An ECP of `n_core` electrons on atom A takes
/// `n_core/2` orbitals out of `n_occ` (`Molecule::nelec` counts what is
/// left), so the same `n_core/2` functions have to leave `n_min` for the
/// cancellation to hold. They are the core's closed subshells: the lowest
/// `n` of each `l` ([`ecp_core_subshells`]; `Σ_l (2l+1) n_l = n_core/2`).
/// Left in, they would each add a spurious valence virtual: HI with a
/// 28-electron ECP gives 28 − 13 = 15 instead of 14 − 13 = 1, the σ*.
///
/// STO-3G has one contracted shell per subshell, and within one `l` its
/// largest exponent falls as `n` rises (checked for every element, H to Xe),
/// so the core shells of an `l` are its tightest ones.
///
/// The choice is per element, so a ghost of an ECP element carries the same
/// functions as the real atom, as a counterpoise calculation needs.
pub fn minimal_valence_shells(
    z: i32,
    shells: &[ferric_core::basis::Shell],
    obs_bs: &BasisSet,
) -> Result<Vec<ferric_core::basis::Shell>, FerricError> {
    let n_core = obs_bs.ecp_for_element(z).map_or(0, |e| e.n_core);
    let core = ecp_core_subshells(n_core).ok_or_else(|| {
        FerricError::Basis(format!(
            "minimal basis: the ECP of basis {:?} replaces {n_core} electrons of Z={z}, \
             which is not a closed-subshell core this code knows; the valence virtuals \
             cannot be counted. Use the exact (non-local) method",
            obs_bs.name
        ))
    })?;
    let tightest =
        |sh: &ferric_core::basis::Shell| sh.exponents.iter().fold(0.0f64, |m, &e| m.max(e));
    let kept: Vec<_> = shells
        .iter()
        .filter(|sh| {
            // its place among the shells of the same l, tightest first
            let rank = shells
                .iter()
                .filter(|o| o.l == sh.l && tightest(o) > tightest(sh))
                .count();
            rank >= core.get(sh.l as usize).copied().unwrap_or(0)
        })
        .cloned()
        .collect();
    let dropped = shells.len() - kept.len();
    if dropped != core.iter().sum::<usize>() {
        return Err(FerricError::Basis(format!(
            "minimal basis: STO-3G has no shell for part of the {n_core}-electron core of Z={z}"
        )));
    }
    Ok(kept)
}

/// Refuse a molecule whose electron count does not match the ECPs of its
/// basis (`Molecule::apply_ecp` not called, or called with another basis):
/// the occupied count, and with it the valence-virtual count, would be wrong.
fn check_ecp_applied(mol: &Molecule, obs_bs: &BasisSet) -> Result<(), FerricError> {
    for a in mol.atoms.iter().filter(|a| !a.ghost) {
        let n_core = obs_bs.ecp_for_element(a.z).map_or(0, |e| e.n_core);
        if a.n_core_ecp != n_core {
            return Err(FerricError::Basis(format!(
                "minimal basis: {} has {} core electrons replaced by an ECP but basis {:?} \
                 replaces {n_core}; call Molecule::apply_ecp with this basis",
                a.symbol, a.n_core_ecp, obs_bs.name
            )));
        }
    }
    Ok(())
}

/// [`cross_overlap_with_minimal`]'s blocks of the combined overlap.
#[derive(Debug, Clone)]
pub struct MinimalOverlap {
    /// ⟨orbital AO | minimal⟩, `(nao, n_min)`.
    pub cross: Array2<f64>,
    /// ⟨minimal | minimal⟩, `(n_min, n_min)`.
    pub own: Array2<f64>,
    /// The atom of every minimal function.
    pub atom: Vec<usize>,
}

/// One basis holding the orbital shells and then the minimal shells of every
/// element, and where each set's functions sit in it.
pub struct Combined {
    /// The combined basis on the molecule.
    pub basis: PreparedBasis,
    /// The orbital functions, in the order of the orbital basis.
    pub obs_idx: Vec<usize>,
    /// The minimal functions.
    pub min_idx: Vec<usize>,
    /// The atom of every minimal function.
    pub min_atom: Vec<usize>,
}

/// Build [`Combined`]; `minimal` gives the minimal shells of an element. ferric
/// has no cross-basis one-electron path, so a cross term is a block of the
/// combined basis's matrix. Per-atom shell order follows the merged
/// `Vec<Shell>` order (basis_bridge walks `bs.for_element` per atom), so
/// membership is reconstructible exactly.
pub fn combine_with_minimal(
    mol: &Molecule,
    obs: &PreparedBasis,
    obs_bs: &BasisSet,
    minimal: impl Fn(i32) -> Result<Vec<Shell>, FerricError>,
) -> Result<Combined, FerricError> {
    let mut merged: HashMap<i32, Vec<Shell>> = HashMap::new();
    let mut n_obs_shells: HashMap<i32, usize> = HashMap::new();
    for atom in &mol.atoms {
        let z = atom.z;
        if merged.contains_key(&z) {
            continue;
        }
        let o = obs_bs
            .for_element(z)
            .ok_or_else(|| FerricError::Basis(format!("no obs shells for Z={z}")))?;
        let mut v: Vec<Shell> = o.to_vec();
        v.extend(minimal(z)?);
        n_obs_shells.insert(z, o.len());
        merged.insert(z, v);
    }
    let merged_bs = BasisSet {
        name: "obs+minimal".to_string(),
        shells: merged,
        ecps: obs_bs.ecps.clone(),
    };
    let basis = PreparedBasis::new(mol, &merged_bs)?;

    // classify each combined AO as obs or minimal by walking shells per atom
    let (mut obs_idx, mut min_idx, mut min_atom) = (Vec::new(), Vec::new(), Vec::new());
    let mut seen: Vec<usize> = vec![0; mol.atoms.len()];
    for (sh, &ai) in basis.shell_to_atom().iter().enumerate() {
        let is_obs = seen[ai] < n_obs_shells[&mol.atoms[ai].z];
        let off = basis.shell_offsets()[sh];
        for f in 0..basis.shell_dims()[sh] {
            if is_obs {
                obs_idx.push(off + f);
            } else {
                min_idx.push(off + f);
                min_atom.push(ai);
            }
        }
        seen[ai] += 1;
    }
    if obs_idx.len() != obs.nbasis() {
        return Err(FerricError::General(format!(
            "minimal basis: combined-basis bookkeeping mismatch ({} obs AOs vs {})",
            obs_idx.len(),
            obs.nbasis()
        )));
    }
    Ok(Combined {
        basis,
        obs_idx,
        min_idx,
        min_atom,
    })
}

/// The overlaps with the minimal basis: slices of the overlap of the
/// [`combine_with_minimal`] basis of the orbital shells and the
/// [`minimal_valence_shells`] of STO-3G.
pub fn cross_overlap_with_minimal(
    mol: &Molecule,
    obs: &PreparedBasis,
    obs_bs: &BasisSet,
) -> Result<MinimalOverlap, FerricError> {
    check_ecp_applied(mol, obs_bs)?;
    let min_bs = ferric_core::basis::bundled("sto-3g")
        .map_err(|e| FerricError::General(format!("minimal basis: bundled sto-3g: {e}")))?;
    let Combined {
        basis,
        obs_idx,
        min_idx,
        min_atom,
    } = combine_with_minimal(mol, obs, obs_bs, |z| {
        let m = min_bs
            .for_element(z)
            .ok_or_else(|| FerricError::Basis(format!("no sto-3g shells for Z={z}")))?;
        minimal_valence_shells(z, m, obs_bs)
    })?;
    let s_comb = overlap(&basis);
    let block = |rows: &[usize], cols: &[usize]| {
        Array2::from_shape_fn((rows.len(), cols.len()), |(r, c)| {
            s_comb[(rows[r], cols[c])]
        })
    };
    Ok(MinimalOverlap {
        cross: block(&obs_idx, &min_idx),
        own: block(&min_idx, &min_idx),
        atom: min_atom,
    })
}
