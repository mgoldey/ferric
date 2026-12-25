//! A density-fitting auxiliary basis as a value ([`FitBasis`]): what
//! [`RhfConfig::df_j_aux`](crate::rhf::RhfConfig::df_j_aux) /
//! [`df_k_aux`](crate::rhf::RhfConfig::df_k_aux) and
//! [`DfJkRoute`](crate::result::DfJkRoute) carry.
//!
//! The config used to carry a bundled NAME, looked up again at every place
//! that built a fit (the SCF, gradients, Hessians, response). It now carries
//! the basis itself, so a caller-built set (Python
//! `BasisSet.from_bse_json`) fits exactly like a bundled one and an unknown
//! name fails when the config is built, not at the first fit.
//!
//! Identity is CONTENT: two values are equal when their shells and ECPs are
//! (`BasisSet::content_fingerprint`), whatever they are called. The
//! [`label`](FitBasis::label) is what records and checkpoints name: the
//! bundled name for a bundled set (also for a caller-built copy of one, so
//! passing `BasisSet.bundled("def2-universal-jkfit")` is the same fit, the
//! same route record and the same checkpoint as the name), else
//! `<name>#<fingerprint>`.

use std::fmt;
use std::sync::Arc;

use ferric_core::basis::{bundled_stem, BasisSet};
use ferric_core::mol::Molecule;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;

/// A density-fitting auxiliary basis (see the module docs). Cheap to clone.
#[derive(Clone)]
pub struct FitBasis {
    set: Arc<BasisSet>,
    label: Arc<str>,
    fingerprint: Arc<str>,
    bundled: bool,
}

impl FitBasis {
    /// The bundled set `name` (case-insensitive, aliases included; see
    /// `ferric_core::basis::bundled`), or the generated set registered under
    /// `name`, which a checkpoint stores in full like any other caller-built
    /// set. Errors on an unknown name.
    pub fn bundled(name: &str) -> Result<Self, FerricError> {
        if let Some(set) = ferric_core::basis::generated(name) {
            return Ok(Self::new(set));
        }
        let set = ferric_core::basis::bundled(name)?;
        let fingerprint = set.content_fingerprint();
        Ok(Self {
            label: set.name.as_str().into(),
            fingerprint: fingerprint.into(),
            set: Arc::new(set),
            bundled: true,
        })
    }

    /// [`DEFAULT_JK_AUX`](crate::options::DEFAULT_JK_AUX), the JK-fit set
    /// the Kohn-Sham solvers default to.
    pub fn default_jk() -> Self {
        Self::bundled(crate::options::DEFAULT_JK_AUX)
            .expect("DEFAULT_JK_AUX is a bundled basis (fit_basis tests)")
    }

    /// A caller-built set. One whose name is bundled and whose content
    /// matches the bundled set is that bundled set (same label).
    pub fn new(set: BasisSet) -> Self {
        let fingerprint = set.content_fingerprint();
        let bundled = bundled_stem(&set.name).is_some()
            && ferric_core::basis::bundled(&set.name)
                .is_ok_and(|b| b.content_fingerprint() == fingerprint);
        if bundled {
            if let Ok(b) = Self::bundled(&set.name) {
                return b;
            }
        }
        // A generated set carries its fingerprint in its name.
        let label = if set.name.ends_with(&format!("#{fingerprint}")) {
            set.name.clone()
        } else {
            format!("{}#{fingerprint}", set.name)
        };
        Self {
            label: label.into(),
            fingerprint: fingerprint.into(),
            set: Arc::new(set),
            bundled: false,
        }
    }

    /// The name records and checkpoints carry: the bundled name, or
    /// `<name>#<fingerprint>` for a set that is not bundled.
    pub fn label(&self) -> &str {
        &self.label
    }

    /// The basis set itself.
    pub fn set(&self) -> &BasisSet {
        &self.set
    }

    /// `BasisSet::content_fingerprint` of the set.
    pub fn fingerprint(&self) -> &str {
        &self.fingerprint
    }

    /// Whether this is a bundled set (a checkpoint can name it alone).
    pub fn is_bundled(&self) -> bool {
        self.bundled
    }

    /// The set placed on `mol`'s atoms.
    pub fn prepare(&self, mol: &Molecule) -> Result<PreparedBasis, FerricError> {
        PreparedBasis::new(mol, &self.set)
    }
}

impl PartialEq for FitBasis {
    fn eq(&self, other: &Self) -> bool {
        self.fingerprint == other.fingerprint
    }
}

impl fmt::Debug for FitBasis {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "FitBasis({:?})", self.label())
    }
}

impl fmt::Display for FitBasis {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_generated_set_is_one_fit_by_name_and_by_value_and_not_bundled() {
        use ferric_core::basis::{acd, bundled, register_generated};
        let orbital = bundled("6-31g").unwrap();
        let set = acd::generate(&orbital, &[1], acd::Kind::Accd, 1e-5, 7).unwrap();
        let name = register_generated(set.clone());
        let (named, given) = (FitBasis::bundled(&name).unwrap(), FitBasis::new(set));
        assert!(named == given && !named.is_bundled());
        assert_eq!((named.label(), given.label()), (&*name, &*name));
    }

    #[test]
    fn a_copy_of_a_bundled_set_is_that_bundled_set() {
        let named = FitBasis::bundled("def2-universal-jkfit").unwrap();
        let copy = FitBasis::new(ferric_core::basis::bundled("def2-universal-jkfit").unwrap());
        assert_eq!(named, copy);
        assert_eq!(copy.label(), "def2-universal-jkfit");
        assert!(copy.is_bundled());
    }

    #[test]
    fn an_edited_set_is_labelled_by_content() {
        let mut set = ferric_core::basis::bundled("def2-universal-jkfit").unwrap();
        set.shells.get_mut(&1).unwrap().pop();
        let edited = FitBasis::new(set);
        assert!(!edited.is_bundled());
        assert_ne!(edited, FitBasis::bundled("def2-universal-jkfit").unwrap());
        assert_eq!(
            edited.label(),
            format!("def2-universal-jkfit#{}", edited.fingerprint())
        );
    }

    #[test]
    fn the_default_jk_fit_is_bundled() {
        assert_eq!(
            FitBasis::default_jk().label(),
            crate::options::DEFAULT_JK_AUX
        );
    }

    #[test]
    fn an_unknown_name_fails_at_construction() {
        assert!(FitBasis::bundled("no-such-fit").is_err());
    }
}
