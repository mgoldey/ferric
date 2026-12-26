//! Bridge between Rust basis/molecule types and the libint2 C++ engine.
//!
//! [`crate::basis_bridge::PreparedBasis`] translates a [`ferric_core::mol::Molecule`] + [`ferric_core::basis::BasisSet`] pair into the
//! internal libint2 representation, managing the C++ handle lifetime.

use crate::ao_grid::LocatedShell;
use crate::ffi::{self, CAtom, CShell};
use crate::shell_pairs::{packed_len, EmptyPairs};
use ferric_core::basis::BasisSet;
use ferric_core::mol::Molecule;
use ferric_core::FerricError;
use std::collections::HashMap;
use std::os::raw::{c_int, c_void};
use std::sync::{Mutex, Once};

static LIBINT_INIT: Once = Once::new();

pub(crate) fn ensure_init() {
    // SAFETY: Called exactly once via std::sync::Once. scf_libint_init
    // initializes libint2's global state (no arguments, no preconditions).
    LIBINT_INIT.call_once(|| unsafe { ffi::scf_libint_init() });
}

/// A molecule + basis set prepared for integral evaluation.
///
/// Owns the opaque libint2 `BasisSet` handle and precomputed shell metadata
/// (dimensions, offsets, atom mapping). Thread-safe (`Send + Sync`).
#[must_use = "PreparedBasis is expensive to construct; dropping it wastes work"]
pub struct PreparedBasis {
    handle: *mut c_void,
    basis_set: BasisSet,
    atoms: Vec<CAtom>,
    shell_dims: Vec<usize>,
    shell_offsets: Vec<usize>,
    shell_to_atom: Vec<usize>,
    /// Per-shell angular momentum, pure flag and primitive data, in shell
    /// order (the same data handed to libint2; kept so pure-Rust kernels such
    /// as `md3c1e` can be built from a `PreparedBasis` alone).
    shell_l: Vec<i32>,
    shell_pure: Vec<bool>,
    shell_exps: Vec<Vec<f64>>,
    shell_coefs: Vec<Vec<f64>>,
    nbasis: usize,
    nshells: usize,
    max_nprim: i32,
    max_l: i32,
    /// [`Self::empty_pairs`] per primitive screen asked for (one or two in a
    /// run: the density-fitting and the 4-centre precision).
    empty_pairs: Mutex<Vec<(PairScreenKey, EmptyPairs)>>,
}

/// `(ln(precision) bits, libint2 ScreeningMethod)`: all that decides which
/// primitive pairs of a basis libint2 keeps.
pub(crate) type PairScreenKey = (u64, c_int);

// SAFETY: PreparedBasis owns its libint2 handle exclusively and all fields
// but the mutex-guarded `empty_pairs` memo are immutable after construction. The C++ BasisSet is a read-only data
// structure (shell metadata, no mutable scratch), so concurrent &-access
// from multiple threads is sound. The handle is destroyed in Drop
// (single-owner, no aliasing).
unsafe impl Send for PreparedBasis {}
unsafe impl Sync for PreparedBasis {}

/// Refuse, at setup, a molecule whose V_ECP the ECP integral code cannot
/// build: when any real atom carries an ECP, V_ECP couples EVERY shell of the
/// molecule, and both ECP backends stop at l = [`crate::ecp_quad::MAX_SHELL_L`]
/// (4, g). Without this the first hcore build panics mid-SCF. Reached by
/// e.g. Pd or Ag in cc-pVQZ-PP, whose h (l = 5) shells exceed the limit.
///
/// V_ECP is also built in the SPHERICAL AO basis only (`ecp_potential` sizes
/// it as 2l+1 per shell), so a Cartesian l >= 2 shell anywhere in an ECP
/// molecule (e.g. a user JSON typed `gto_cartesian`) would mis-size it and
/// panic; that is refused here too.
fn check_ecp_shell_l(mol: &Molecule, bs: &BasisSet) -> Result<(), FerricError> {
    let Some(ecp_atom) = mol
        .atoms
        .iter()
        .find(|a| !a.ghost && bs.ecp_for_element(a.z).is_some())
    else {
        return Ok(());
    };
    for atom in &mol.atoms {
        let shells = bs.for_element(atom.z).unwrap_or_default();
        if let Some(why) = ecp_incompatible_shell(shells) {
            return Err(FerricError::Basis(format!(
                "basis {:?} puts {why} on {} but {} carries an ECP, and ECP integrals \
                 support only spherical shells up to l={}; use a smaller basis (e.g. \
                 the TZ member of the family) or a spherical (gto_spherical) one",
                bs.name,
                atom.symbol,
                ecp_atom.symbol,
                crate::ecp_quad::MAX_SHELL_L
            )));
        }
    }
    Ok(())
}

/// Why `shells` cannot share a molecule with an ECP, if they cannot.
fn ecp_incompatible_shell(shells: &[ferric_core::basis::Shell]) -> Option<String> {
    let max_l = crate::ecp_quad::MAX_SHELL_L as i32;
    if let Some(sh) = shells.iter().find(|s| s.l > max_l) {
        return Some(format!("an l={} shell (above l={max_l})", sh.l));
    }
    shells
        .iter()
        .find(|s| s.l >= 2 && !s.pure)
        .map(|sh| format!("a Cartesian l={} shell", sh.l))
}

impl PreparedBasis {
    /// Create a prepared basis from a molecule and basis set.
    ///
    /// Initializes libint2 on first call and constructs the internal C++ basis handle.
    pub fn new(mol: &Molecule, bs: &BasisSet) -> Result<Self, FerricError> {
        let c_atoms = Self::libint_atoms(mol, bs)?;
        let located = bs.shells_on(mol)?;
        Self::from_located(c_atoms, &located, bs.clone())
    }

    /// The setup checks every basis on `mol` passes, then the libint atom
    /// list with effective nuclear charges from `bs`'s ECP table. Shared by
    /// [`new`](Self::new) and [`union`](Self::union).
    fn libint_atoms(mol: &Molecule, bs: &BasisSet) -> Result<Vec<CAtom>, FerricError> {
        // Every calculation prepares a basis before any kernel runs, so this
        // is where a `configure_precision` request that no `configure_gpu`
        // installed is refused, in every front end, instead of being dropped.
        ferric_core::gpu::check_staged_precision_installed().map_err(FerricError::General)?;
        ensure_init();
        check_ecp_shell_l(mol, bs)?;
        // Effective nuclear charge for the `nuclear` 1e operator and point-charge
        // list: 0 for a ghost (basis-only) center so libint2 excludes it from the
        // nuclear-attraction operator; otherwise Z − n_core for ECP atoms, plain Z
        // for all-electron atoms. The ECP n_core is derived from the basis set's
        // ECP table so it is correct even if the caller did not call
        // `Molecule::apply_ecp`. The basis-set SHELL lookup below still uses the
        // REAL `atom.z`, so ghost/ECP atoms keep their full basis.
        let c_atoms: Vec<CAtom> = mol
            .atoms
            .iter()
            .map(|a| {
                let z_eff = if a.ghost {
                    0
                } else {
                    match bs.ecp_for_element(a.z) {
                        Some(def) => a.z - def.n_core,
                        None => a.z,
                    }
                };
                CAtom {
                    atomic_number: z_eff as f64,
                    x: a.x,
                    y: a.y,
                    z: a.zpos,
                }
            })
            .collect();
        Ok(c_atoms)
    }

    /// The union basis of `first` and `second` on `mol`: per atom, `first`'s
    /// shells for the element, then `second`'s (an element one set lacks
    /// contributes only the other's shells). No ECPs. Returns the basis and,
    /// per AO, `true` if the function came from `first`.
    ///
    /// The one place that knows which union function came from which set
    /// (the CABS cross overlap and the F12 RI basis), so callers read the
    /// provenance here instead of re-enumerating the atoms.
    pub fn union(
        mol: &Molecule,
        first: &BasisSet,
        second: &BasisSet,
    ) -> Result<(Self, Vec<bool>), FerricError> {
        let mut shells: HashMap<i32, Vec<ferric_core::basis::Shell>> = HashMap::new();
        for set in [first, second] {
            for (&z, shs) in &set.shells {
                shells.entry(z).or_default().extend(shs.iter().cloned());
            }
        }
        let merged = BasisSet {
            name: format!("{}+{}", first.name, second.name),
            shells,
            ecps: HashMap::new(),
        };
        let c_atoms = Self::libint_atoms(mol, &merged)?;
        let mut located: Vec<(usize, &ferric_core::basis::Shell)> = Vec::new();
        let mut shell_from_first: Vec<bool> = Vec::new();
        for (ai, atom) in mol.atoms.iter().enumerate() {
            let (a, b) = (first.for_element(atom.z), second.for_element(atom.z));
            if a.is_none() && b.is_none() {
                return Err(merged.missing_element_error(atom.z));
            }
            for (tag, shs) in [(true, a), (false, b)] {
                for sh in shs.unwrap_or_default() {
                    located.push((ai, sh));
                    shell_from_first.push(tag);
                }
            }
        }
        let prep = Self::from_located(c_atoms, &located, merged.clone())?;
        let ao_from_first = shell_from_first
            .iter()
            .zip(prep.shell_dims())
            .flat_map(|(&tag, &n)| std::iter::repeat_n(tag, n))
            .collect();
        Ok((prep, ao_from_first))
    }

    /// The same atoms, shell order and shell-to-atom map as `self`, with each
    /// shell's contraction replaced by `shells[s]` (same `l` and `pure`; the
    /// exponent list may differ). Used by
    /// [`crate::contraction_rotation::RotatedBasis::detect_prepared`] to build
    /// an internal, column-rotated copy of a basis.
    ///
    /// The copy's [`basis_set`](Self::basis_set) is the parent's element
    /// templates renamed `name`: the rotated contractions are per atom, so they
    /// are reachable only through the libint handle and
    /// [`located_shells`](Self::located_shells). Rebuilding a basis from that
    /// `BasisSet` gives the PARENT basis back.
    pub fn with_contractions(
        &self,
        shells: &[ferric_core::basis::Shell],
        name: &str,
    ) -> Result<Self, FerricError> {
        if shells.len() != self.nshells
            || shells
                .iter()
                .enumerate()
                .any(|(s, sh)| sh.l != self.shell_l[s] || sh.pure != self.shell_pure[s])
        {
            return Err(FerricError::General(format!(
                "PreparedBasis::with_contractions: {} shells given for a basis of {}, or an \
                 l / pure flag differs",
                shells.len(),
                self.nshells
            )));
        }
        let located: Vec<(usize, &ferric_core::basis::Shell)> =
            self.shell_to_atom.iter().copied().zip(shells).collect();
        let bs = BasisSet {
            name: name.to_string(),
            shells: self.basis_set.shells.clone(),
            ecps: self.basis_set.ecps.clone(),
        };
        Self::from_located(self.atoms.clone(), &located, bs)
    }

    /// The same basis with a libint handle of its own, for an integral
    /// producer that outlives this one.
    pub fn duplicate(&self) -> Result<Self, FerricError> {
        let shells: Vec<ferric_core::basis::Shell> = (0..self.nshells)
            .map(|s| ferric_core::basis::Shell {
                l: self.shell_l[s],
                pure: self.shell_pure[s],
                exponents: self.shell_exps[s].clone(),
                coefficients: self.shell_coefs[s].clone(),
            })
            .collect();
        let located: Vec<_> = self.shell_to_atom.iter().copied().zip(&shells).collect();
        Self::from_located(self.atoms.clone(), &located, self.basis_set.clone())
    }

    /// The libint basis of `located` (`(atom index, shell)` in shell order)
    /// on `c_atoms`, recorded with `bs`.
    fn from_located(
        c_atoms: Vec<CAtom>,
        located: &[(usize, &ferric_core::basis::Shell)],
        bs: BasisSet,
    ) -> Result<Self, FerricError> {
        let mut c_shells = Vec::new();
        let mut shell_to_atom = Vec::new();
        let mut shell_l = Vec::new();
        let mut shell_pure = Vec::new();
        let mut keep_exps = Vec::new();
        let mut keep_coefs = Vec::new();
        // The shim reads `nprim` values from both arrays and indexes the atom
        // list: refuse a shell that would make it read out of bounds.
        for (s, &(ai, sh)) in located.iter().enumerate() {
            if sh.exponents.len() != sh.coefficients.len() {
                return Err(FerricError::Basis(format!(
                    "basis {:?}: shell {s} (l = {}) has {} exponents but {} coefficients",
                    bs.name,
                    sh.l,
                    sh.exponents.len(),
                    sh.coefficients.len()
                )));
            }
            if ai >= c_atoms.len() {
                return Err(FerricError::Basis(format!(
                    "basis {:?}: shell {s} is on atom {ai}, but there are {} atoms",
                    bs.name,
                    c_atoms.len()
                )));
            }
        }
        for &(ai, sh) in located {
            let exps: Vec<f64> = sh.exponents.clone();
            let coefs: Vec<f64> = sh.coefficients.clone();
            c_shells.push(CShell {
                l: sh.l as c_int,
                nprim: exps.len() as c_int,
                atom_index: ai as c_int,
                pure: if sh.pure { 1 } else { 0 },
                exponents: exps.as_ptr(),
                coefficients: coefs.as_ptr(),
            });
            shell_to_atom.push(ai);
            shell_l.push(sh.l);
            shell_pure.push(sh.pure);
            keep_exps.push(exps);
            keep_coefs.push(coefs);
        }

        // SAFETY: c_shells and c_atoms are valid slices with matching lengths.
        // keep_exps/keep_coefs keep the pointed-to exponent/coefficient arrays
        // alive until scf_basis_create returns (the C++ side copies the data);
        // they are then retained as `shell_exps`/`shell_coefs` for Rust-side
        // consumers. Null-checked below.
        let handle = unsafe {
            ffi::scf_basis_create(
                c_shells.as_ptr(),
                c_shells.len() as c_int,
                c_atoms.as_ptr(),
                c_atoms.len() as c_int,
            )
        };

        if handle.is_null() {
            return Err(FerricError::Libint("scf_basis_create returned null".into()));
        }
        // SAFETY: handle is a valid (non-null, just-created) basis handle.
        // These accessors read immutable metadata from the C++ BasisSet object.
        let nbasis = unsafe { ffi::scf_basis_nbasis(handle) } as usize;
        let nshells = unsafe { ffi::scf_basis_nshells(handle) } as usize;
        if nshells != c_shells.len() {
            // SAFETY: handle is non-null and was created just above; it is not
            // used again after this point.
            unsafe { ffi::scf_basis_destroy(handle) };
            return Err(FerricError::Libint(format!(
                "scf_basis_create: libint2 reports {nshells} shells, {} were passed",
                c_shells.len()
            )));
        }
        let mut dims_raw = vec![0i32; nshells];
        // SAFETY: `dims_raw` has exactly `nshells` elements, matching the
        // number of shells in the C++ basis. The shim writes exactly that many.
        unsafe { ffi::scf_basis_shell_dims(handle, dims_raw.as_mut_ptr()) };
        let shell_dims: Vec<usize> = dims_raw.iter().map(|&d| d as usize).collect();
        let mut shell_offsets = vec![0usize; nshells + 1];
        for i in 0..nshells {
            shell_offsets[i + 1] = shell_offsets[i] + shell_dims[i];
        }
        let mut mp: c_int = 0;
        let mut ml: c_int = 0;
        // SAFETY: Valid handle; writes two c_int values into stack locals.
        unsafe { ffi::scf_basis_max_dims(handle, &mut mp, &mut ml) };
        Ok(PreparedBasis {
            handle,
            basis_set: bs,
            atoms: c_atoms,
            shell_dims,
            shell_offsets,
            shell_to_atom,
            shell_l,
            shell_pure,
            shell_exps: keep_exps,
            shell_coefs: keep_coefs,
            nbasis,
            nshells,
            max_nprim: mp,
            max_l: ml,
            empty_pairs: Mutex::new(Vec::new()),
        })
    }

    /// The shell pairs with no libint2 primitive pair under the primitive
    /// screen `key`, built once per screen and basis (one byte per pair).
    /// Empty (nothing to skip) for a screening method libint2 cannot build
    /// pair data for on its own.
    pub(crate) fn empty_pairs(&self, key: PairScreenKey) -> EmptyPairs {
        let mut memo = self.empty_pairs.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, hit)) = memo.iter().find(|(k, _)| *k == key) {
            return hit.clone();
        }
        let mut mask = vec![0u8; packed_len(self.nshells)];
        // SAFETY: valid handle; `mask` holds the nshells(nshells+1)/2 bytes
        // the shim writes.
        let status = unsafe {
            ffi::scf_basis_empty_shell_pairs(
                self.handle,
                f64::from_bits(key.0),
                key.1,
                mask.as_mut_ptr(),
            )
        };
        let set = if status == 0 {
            EmptyPairs::from_lower(mask.into_iter().map(|b| b != 0).collect())
        } else {
            EmptyPairs::none()
        };
        memo.push((key, set.clone()));
        set
    }

    /// Get the underlying basis set used to build this prepared basis.
    pub fn basis_set(&self) -> &BasisSet {
        &self.basis_set
    }
    /// Raw pointer to the C++ basis handle (for FFI calls).
    pub fn handle(&self) -> *const c_void {
        self.handle
    }
    /// Atom array passed to libint2.
    pub fn atoms(&self) -> &[CAtom] {
        &self.atoms
    }
    /// Total number of basis functions.
    pub fn nbasis(&self) -> usize {
        self.nbasis
    }
    /// Number of shells.
    pub fn nshells(&self) -> usize {
        self.nshells
    }
    /// Number of basis functions per shell.
    pub fn shell_dims(&self) -> &[usize] {
        &self.shell_dims
    }
    /// Cumulative offset of each shell into the full basis (length nshells+1).
    pub fn shell_offsets(&self) -> &[usize] {
        &self.shell_offsets
    }
    /// Atom index that each shell belongs to.
    pub fn shell_to_atom(&self) -> &[usize] {
        &self.shell_to_atom
    }
    /// Atom index of each basis function (length nbasis).
    pub fn ao_to_atom(&self) -> Vec<usize> {
        ferric_core::layout::expand_labels(&self.shell_to_atom, &self.shell_dims)
    }
    /// The basis functions of each atom as one contiguous range (length
    /// natoms; empty for an atom with no functions). Shells are grouped by
    /// atom in every `PreparedBasis` order, so each atom's functions are one
    /// range.
    pub fn atom_ao_ranges(&self) -> Vec<std::ops::Range<usize>> {
        let mut out = vec![0..0; self.atoms.len()];
        let mut seen = vec![false; self.atoms.len()];
        for (s, &a) in self.shell_to_atom.iter().enumerate() {
            let (lo, hi) = (
                self.shell_offsets[s],
                self.shell_offsets[s] + self.shell_dims[s],
            );
            if seen[a] {
                assert_eq!(out[a].end, lo, "atom {a}: shells are not contiguous");
                out[a].end = hi;
            } else {
                seen[a] = true;
                out[a] = lo..hi;
            }
        }
        out
    }
    /// Number of atoms.
    pub fn natoms(&self) -> usize {
        self.atoms.len()
    }
    /// Maximum number of primitives across all shells.
    pub fn max_nprim(&self) -> i32 {
        self.max_nprim
    }
    /// Maximum angular momentum across all shells.
    pub fn max_l(&self) -> i32 {
        self.max_l
    }
    /// The angular momentum of the first Cartesian shell with l > 1, if any.
    pub fn cartesian_l(&self) -> Option<i32> {
        let mut shells = self.shell_l.iter().zip(&self.shell_pure);
        shells.find(|&(&l, &pure)| l > 1 && !pure).map(|(&l, _)| l)
    }
    /// Cartesian center of each shell (from its atom).
    pub fn shell_centers(&self) -> Vec<[f64; 3]> {
        self.shell_to_atom
            .iter()
            .map(|&ai| {
                let a = &self.atoms[ai];
                [a.x, a.y, a.z]
            })
            .collect()
    }
    /// Smallest primitive exponent of each shell, in shell order (its most
    /// diffuse primitive; the QQR pair centres and extents are built from it).
    pub fn shell_min_exponents(&self) -> Vec<f64> {
        self.shell_exps
            .iter()
            .map(|e| e.iter().copied().fold(f64::INFINITY, f64::min))
            .collect()
    }
    /// The shells of this basis, in `PreparedBasis` shell order, as located
    /// shells (angular momentum, pure flag, primitive exponents and the
    /// contraction coefficients exactly as stored in the `BasisSet`, i.e.
    /// WITHOUT the per-primitive normalization — see `ao_grid`).
    ///
    /// This is the same shell list that was handed to libint2, so a Rust-side
    /// kernel built from it produces blocks in the same AO order/offsets as
    /// `shell_offsets()`. Centres are the parent atom's coordinates (Bohr).
    pub fn located_shells(&self) -> Vec<LocatedShell<'_>> {
        (0..self.nshells)
            .map(|s| {
                let a = &self.atoms[self.shell_to_atom[s]];
                LocatedShell {
                    l: self.shell_l[s],
                    pure: self.shell_pure[s],
                    exponents: &self.shell_exps[s],
                    coefficients: &self.shell_coefs[s],
                    center: [a.x, a.y, a.z],
                }
            })
            .collect()
    }
}

impl std::fmt::Debug for PreparedBasis {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PreparedBasis")
            .field("nbasis", &self.nbasis)
            .field("nshells", &self.nshells)
            .field("basis_set", &self.basis_set.name)
            .finish_non_exhaustive()
    }
}

impl Drop for PreparedBasis {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: handle is non-null and was created by scf_basis_create;
            // Drop runs exactly once per PreparedBasis.
            unsafe { ffi::scf_basis_destroy(self.handle) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferric_core::basis;
    use ferric_core::mol::Molecule;

    /// A shell whose exponent and coefficient lists differ in length is
    /// refused with a typed error before anything reaches the shim, through
    /// `new` and through `with_contractions`.
    #[test]
    fn mismatched_primitive_arrays_are_refused() {
        let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
        let mut bad = basis::bundled("sto-3g").unwrap();
        bad.shells.get_mut(&1).unwrap()[0].coefficients.pop();
        let e = PreparedBasis::new(&mol, &bad).unwrap_err();
        assert!(matches!(e, FerricError::Basis(_)), "{e}");
        assert!(e.to_string().contains("exponents but"), "{e}");

        let prep = PreparedBasis::new(&mol, &basis::bundled("sto-3g").unwrap()).unwrap();
        let mut shells: Vec<ferric_core::basis::Shell> = prep
            .located_shells()
            .iter()
            .map(|p| ferric_core::basis::Shell {
                l: p.l,
                pure: p.pure,
                exponents: p.exponents.to_vec(),
                coefficients: p.coefficients.to_vec(),
            })
            .collect();
        assert!(prep.with_contractions(&shells, "copy").is_ok());
        shells[2].exponents.push(0.5);
        let e = prep.with_contractions(&shells, "bad").unwrap_err();
        assert!(e.to_string().contains("shell 2"), "{e}");
    }

    #[test]
    fn test_prepared_basis_h2o_sto3g() {
        let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
        let bs = basis::bundled("sto-3g").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        assert_eq!(prep.nbasis(), 7);
        assert_eq!(prep.nshells(), 5);
    }

    #[test]
    fn test_prepared_basis_h2o_631g() {
        let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
        let bs = basis::bundled("6-31g").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        assert_eq!(prep.nbasis(), 13);
    }

    /// A user BSE JSON for HI: aug-cc-pVDZ-PP's H and I (I with its ECP),
    /// with every l >= 2 shell retyped `function_type`.
    fn hi_user_basis(function_type: &str) -> basis::BasisSet {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../ferric-core/src/basis/bundled/aug-cc-pvdz-pp.json"
        );
        let mut doc: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        let els = doc["elements"].as_object_mut().unwrap();
        els.retain(|z, _| z == "1" || z == "53");
        for el in els.values_mut() {
            for sh in el["electron_shells"].as_array_mut().unwrap() {
                let max_l = sh["angular_momentum"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .filter_map(serde_json::Value::as_i64)
                    .max()
                    .unwrap();
                if max_l >= 2 {
                    sh["function_type"] = function_type.into();
                }
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("hi-user.json");
        std::fs::write(&file, doc.to_string()).unwrap();
        basis::load_bse_json(file.to_str().unwrap()).unwrap()
    }

    /// V_ECP is spherical-only; a Cartesian d shell on an ECP molecule is
    /// a setup error (not a panic in `ecp_potential`'s `.expect`), and the
    /// same basis typed spherical is accepted (so the refusal is the d type).
    #[test]
    fn ecp_with_cartesian_d_shell_is_a_clean_setup_error() {
        let xyz = "2\nHI\nH 0 0 0\nI 0 0 1.609\n";
        let cart = hi_user_basis("gto_cartesian");
        let mut mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
        mol.apply_ecp(&cart);
        let msg = match PreparedBasis::new(&mol, &cart) {
            Ok(_) => panic!("Cartesian d with an ECP must be refused"),
            Err(e) => e.to_string(),
        };
        assert!(
            msg.contains("Cartesian l=2 shell on I but I carries an ECP"),
            "{msg}"
        );
        let sph = hi_user_basis("gto_spherical");
        let mut mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
        mol.apply_ecp(&sph);
        let prep = PreparedBasis::new(&mol, &sph).unwrap();
        let v = crate::oneelectron::ecp_potential(&mol, &sph).unwrap();
        assert_eq!(v.nrows(), prep.nbasis());
    }

    fn bits(v: &[f64]) -> Vec<u64> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    /// The old loader walk: `mol.atoms` × `for_element`, as (atom, shell).
    fn old_walk<'a>(mol: &Molecule, bs: &'a BasisSet) -> Vec<(usize, &'a basis::Shell)> {
        let mut out = Vec::new();
        for (ai, atom) in mol.atoms.iter().enumerate() {
            for sh in bs.for_element(atom.z).unwrap() {
                out.push((ai, sh));
            }
        }
        out
    }

    /// `shells_on`, `located_shells` and `shell_min_exponents` are bitwise
    /// the old `mol.atoms` × `for_element` walk (with a ghost atom).
    #[test]
    fn shell_order_bitwise_matches_atom_walk() {
        let mut mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
        mol.atoms[2].ghost = true;
        let bs = basis::bundled("cc-pvdz").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let old = old_walk(&mol, &bs);
        let new = bs.shells_on(&mol).unwrap();
        assert_eq!(old.len(), new.len());
        let located = prep.located_shells();
        let mins = prep.shell_min_exponents();
        for (s, &(ai, sh)) in old.iter().enumerate() {
            assert_eq!(new[s].0, ai);
            assert!(std::ptr::eq(new[s].1, sh));
            assert_eq!(prep.shell_to_atom()[s], ai);
            let a = &mol.atoms[ai];
            assert_eq!(bits(&located[s].center), bits(&[a.x, a.y, a.zpos]));
            assert_eq!(bits(located[s].exponents), bits(&sh.exponents));
            assert_eq!(bits(located[s].coefficients), bits(&sh.coefficients));
            let m = sh.exponents.iter().cloned().fold(f64::INFINITY, f64::min);
            assert_eq!(mins[s].to_bits(), m.to_bits());
        }
    }

    /// `union` builds bitwise the basis the old merged `BasisSet` built,
    /// with the per-AO provenance the old atom walk computed.
    #[test]
    fn union_bitwise_matches_merged_basis_and_mask() {
        let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
        let obs = basis::bundled("cc-pvdz").unwrap();
        let ri = basis::bundled("cc-pvdz-ri").unwrap();
        let mut shells: HashMap<i32, Vec<basis::Shell>> = HashMap::new();
        for set in [&obs, &ri] {
            for (&z, shs) in &set.shells {
                shells.entry(z).or_default().extend(shs.iter().cloned());
            }
        }
        let merged = BasisSet {
            name: "merged".into(),
            shells,
            ecps: HashMap::new(),
        };
        let old = PreparedBasis::new(&mol, &merged).unwrap();
        let mut old_mask = Vec::new();
        for atom in &mol.atoms {
            for (tag, set) in [(true, &obs), (false, &ri)] {
                for sh in set.for_element(atom.z).unwrap_or_default() {
                    old_mask.extend(std::iter::repeat_n(
                        tag,
                        basis::num_functions(sh.l, sh.pure),
                    ));
                }
            }
        }
        let (prep, mask) = PreparedBasis::union(&mol, &obs, &ri).unwrap();
        assert_eq!(mask, old_mask);
        assert_eq!(prep.shell_to_atom(), old.shell_to_atom());
        assert_eq!(prep.shell_dims(), old.shell_dims());
        for (a, b) in prep.located_shells().iter().zip(old.located_shells()) {
            assert_eq!((a.l, a.pure), (b.l, b.pure));
            assert_eq!(bits(a.exponents), bits(b.exponents));
            assert_eq!(bits(a.coefficients), bits(b.coefficients));
            assert_eq!(bits(&a.center), bits(&b.center));
        }
        let (s_new, s_old) = (
            crate::oneelectron::overlap(&prep),
            crate::oneelectron::overlap(&old),
        );
        assert!(s_new
            .iter()
            .zip(&s_old)
            .all(|(x, y)| x.to_bits() == y.to_bits()));
    }

    /// The ECP inputs' Gaussian shells, now from `shells_on`, are bitwise
    /// the old walk's (HI with a real ECP on I).
    #[test]
    fn ecp_inputs_bitwise_match_atom_walk() {
        let sph = hi_user_basis("gto_spherical");
        let mut mol = Molecule::parse_xyz("2\nHI\nH 0 0 0\nI 0 0 1.609\n", 0, 1).unwrap();
        mol.apply_ecp(&sph);
        let inp = crate::oneelectron::ecp_inputs_with_atoms(&mol, &sph).unwrap();
        let old = old_walk(&mol, &sph);
        assert_eq!(inp.shells.len(), old.len());
        for (g, &(ai, sh)) in inp.shells.iter().zip(&old) {
            let a = &mol.atoms[ai];
            assert_eq!(g.l, sh.l);
            assert_eq!(bits(&g.center), bits(&[a.x, a.y, a.zpos]));
            assert_eq!(bits(&g.exponents), bits(&sh.exponents));
            let c: Vec<f64> = sh
                .exponents
                .iter()
                .zip(&sh.coefficients)
                .map(|(&e, &c)| c * crate::ecp::gto_norm(sh.l, e))
                .collect();
            assert_eq!(bits(&g.coefficients), bits(&c));
        }
        assert_eq!(inp.shell_atom, old.iter().map(|p| p.0).collect::<Vec<_>>());
        assert_eq!(inp.ecp_atom, vec![1]);
    }
}
