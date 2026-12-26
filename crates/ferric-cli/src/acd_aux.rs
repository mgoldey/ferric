//! Fitting-basis keys spelled `"acd"` or `"accd"`: the set is generated from
//! the orbital basis (`ferric_core::basis::acd`) to `[basis] aux_threshold`.
//!
//! [`resolve`] runs before every other check of a loaded input. It generates
//! and registers the set for the elements of the run and puts the registered
//! name in place of the spelling, so the rest of the CLI handles it as it
//! handles a bundled name.

use crate::config::Config;
use ferric_core::basis::{self, acd};
use ferric_core::mol::Molecule;
use ferric_integrals::capability::generate_auxiliary;

/// The keys that take `"acd"` and `"accd"`, `"section.key"`. One run of each is
/// in `tests/generated_aux_keys.rs`, which has no input for a new row.
#[doc(hidden)]
pub const GENERATED_AUX_KEYS: [&str; 12] = [
    "mp2.auxbasis",
    "rpa.auxbasis",
    "scf.df_j_aux",
    "scf.df_k_aux",
    "scf.jk_aux",
    "scf.df_guess_aux",
    "scf.df_increments_aux",
    "scf.ladder.df_j_aux",
    "scf.ladder.df_k_aux",
    "cas.auxbasis",
    "opmp3.auxbasis",
    "f12.df_aux",
];

/// The value of each of [`GENERATED_AUX_KEYS`], in that order; a section or
/// rung the input lacks gives none.
fn aux_keys(cfg: &mut Config) -> Vec<&mut Option<String>> {
    let scf = &mut cfg.scf;
    let mut keys = vec![
        &mut cfg.mp2.auxbasis,
        &mut cfg.rpa.auxbasis,
        &mut scf.df_j_aux,
        &mut scf.df_k_aux,
        &mut scf.jk_aux,
        &mut scf.df_guess_aux,
        &mut scf.df_increments_aux,
    ];
    for rung in &mut scf.ladder {
        keys.extend([&mut rung.df_j_aux, &mut rung.df_k_aux]);
    }
    keys.extend(cfg.cas.as_mut().map(|c| &mut c.auxbasis));
    keys.extend(cfg.opmp3.as_mut().map(|o| &mut o.auxbasis));
    keys.extend(cfg.f12.as_mut().map(|f| &mut f.df_aux));
    keys
}

/// The molecule the run places basis functions on.
fn molecule(cfg: &Config) -> Result<Molecule, String> {
    let m = &cfg.molecule;
    match &cfg.qmmm {
        Some(q) => q
            .to_system(m.charge, m.multiplicity)
            .map(|s| s.to_qm_molecule())
            .map_err(|e| e.to_string()),
        None => Molecule::load_xyz_with_charge(&m.xyz, m.charge, m.multiplicity)
            .map_err(|e| e.to_string()),
    }
}

/// The kind a key spells, if it spells one.
fn kind_of(key: &Option<String>) -> Option<acd::Kind> {
    key.as_deref().and_then(acd::Kind::parse)
}

/// The kinds the keys of `cfg` spell. Refuses a generated set for a periodic
/// run, and a threshold no key makes use of.
fn requested_kinds(cfg: &mut Config) -> Result<Vec<acd::Kind>, String> {
    if let Some(kind) = cfg.cell.as_ref().and_then(|c| kind_of(&c.auxbasis)) {
        return Err(format!(
            "[cell] auxbasis = \"{}\": generated fitting sets are for molecules; name a bundled \
             set for a periodic run",
            kind.as_str()
        ));
    }
    let kinds: Vec<acd::Kind> = [acd::Kind::Acd, acd::Kind::Accd]
        .into_iter()
        .filter(|&k| aux_keys(cfg).iter().any(|name| kind_of(name) == Some(k)))
        .collect();
    if kinds.is_empty() && cfg.basis.aux_threshold.is_some() {
        return Err(
            "[basis] aux_threshold is read only when a fitting basis is spelled \"acd\" or \
             \"accd\" (for example [mp2] auxbasis = \"accd\")"
                .into(),
        );
    }
    Ok(kinds)
}

/// The orbital basis of the run.
fn orbital_basis(cfg: &Config) -> Result<basis::BasisSet, String> {
    match (&cfg.basis.name, &cfg.basis.path) {
        (Some(name), _) => basis::bundled(name),
        (None, Some(path)) => basis::load_g94(path),
        (None, None) => return Err("no basis specified".into()),
    }
    .map_err(|e| e.to_string())
}

/// Generate the sets `cfg` asks for, register them and name them in `cfg`.
pub(crate) fn resolve(cfg: &mut Config) -> Result<(), String> {
    let kinds = requested_kinds(cfg)?;
    if kinds.is_empty() {
        return Ok(());
    }
    let orbital = orbital_basis(cfg)?;
    let zs: Vec<i32> = molecule(cfg)?.atoms.iter().map(|a| a.z).collect();
    let threshold = cfg.basis.aux_threshold.unwrap_or(acd::DEFAULT_THRESHOLD);
    for kind in kinds {
        let set = generate_auxiliary(&orbital, &zs, kind, threshold).map_err(|e| e.to_string())?;
        let functions: usize = zs
            .iter()
            .map(|z| acd::functions_per_atom(&set.shells[z]))
            .sum();
        let name = basis::register_generated(set);
        cfg.generated_aux.push(format!(
            "fitting basis \"{}\": {name}, aux_threshold {threshold:e} Hartree, {functions} \
             functions",
            kind.as_str()
        ));
        for key in aux_keys(cfg) {
            if kind_of(key) == Some(kind) {
                *key = Some(name.clone());
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{aux_keys, GENERATED_AUX_KEYS};
    use crate::config::{load_config, Config};
    use ferric_integrals::capability::{spherical_aux_only, SPHERICAL_AUX_ONLY};
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Load `tail` after a water / 6-31G* header; `threshold` goes to `[basis]`.
    fn load(threshold: &str, tail: &str) -> Result<Config, String> {
        let xyz = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../testdata/molecules/water.xyz"
        );
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let input = std::env::temp_dir().join(format!(
            "ferric-acd-aux-{}-{}.toml",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::write(
            &input,
            format!(
                "[molecule]\nxyz = \"{xyz}\"\n[basis]\nname = \"6-31g*\"\n{threshold}\n{tail}\n"
            ),
        )
        .unwrap();
        let loaded = load_config(input.to_str().unwrap());
        std::fs::remove_file(&input).unwrap();
        loaded
    }

    /// [`load`]; `None` where the linked libint2 takes no generated set, and
    /// then the refusal must be the one that says so.
    fn load_generated(threshold: &str, tail: &str) -> Option<Config> {
        let loaded = load(threshold, tail);
        if !spherical_aux_only() {
            return Some(loaded.unwrap());
        }
        let e = loaded.err().unwrap();
        assert!(e.contains(SPHERICAL_AUX_ONLY), "{e}");
        None
    }

    #[test]
    fn every_key_has_one_row_in_the_list_of_keys() {
        let tail = "[method]\nkind = \"rhf\"\n[[scf.ladder]]\n[cas]\nn_active = 2\n\
                    n_elec_active = [1, 1]\n[opmp3]\n[f12]\ncabs = \"x\"\n";
        let text = format!("[molecule]\nxyz = \"x\"\n[basis]\nname = \"x\"\n{tail}");
        let mut cfg: Config = toml::from_str(&text).unwrap();
        assert_eq!(aux_keys(&mut cfg).len(), GENERATED_AUX_KEYS.len());
    }

    #[test]
    fn a_spelled_set_is_generated_registered_and_reported() {
        let Some(cfg) = load_generated(
            "aux_threshold = 1e-4",
            "[method]\nkind = \"rimp2\"\n[mp2]\nauxbasis = \"ACCD\"",
        ) else {
            return;
        };
        let name = cfg.mp2.auxbasis.as_deref().unwrap();
        assert!(name.starts_with("accd(") && name.contains("1e-4"), "{name}");
        let aux = ferric_core::basis::bundled(name).unwrap();
        assert_eq!(aux.elements(), [1, 8]);
        let [line] = cfg.generated_aux.as_slice() else {
            panic!("{:?}", cfg.generated_aux);
        };
        for part in ["\"accd\"", "1e-4 Hartree", "functions"] {
            assert!(line.contains(part), "{part}: {line}");
        }
    }

    #[test]
    fn the_scf_keys_take_it_too_with_the_default_threshold() {
        let Some(cfg) = load_generated(
            "",
            "[method]\nkind = \"rhf\"\n[scf]\ndf_j_aux = \"acd\"\ndf_k_aux = \"accd\"",
        ) else {
            return;
        };
        let (j, k) = (cfg.scf.df_j_aux.unwrap(), cfg.scf.df_k_aux.unwrap());
        assert!(j.starts_with("acd(") && k.starts_with("accd("), "{j} {k}");
        assert!(j.contains("1e-5"), "{j}");
        assert_eq!(cfg.generated_aux.len(), 2);
    }

    #[test]
    fn a_threshold_nothing_reads_or_out_of_range_is_refused() {
        let rhf = "[method]\nkind = \"rhf\"";
        let e = load("aux_threshold = 1e-4", rhf).err().unwrap();
        assert!(e.contains("[basis] aux_threshold"), "{e}");
        let mp2 = "[method]\nkind = \"rimp2\"\n[mp2]\nauxbasis = \"acd\"";
        let e = load("aux_threshold = 0.5", mp2).err().unwrap();
        assert!(e.contains("aux_threshold must be between"), "{e}");
    }

    #[test]
    fn a_periodic_run_refuses_it_by_name() {
        let e = load(
            "",
            "[method]\nkind = \"rhf\"\n[cell]\nlattice = [[9.0, 0.0, 0.0], [0.0, 9.0, 0.0], \
             [0.0, 0.0, 9.0]]\njk = \"rsgdf\"\nauxbasis = \"accd\"",
        )
        .err()
        .unwrap();
        assert!(e.contains("[cell] auxbasis = \"accd\""), "{e}");
    }
}
