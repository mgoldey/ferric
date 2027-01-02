//! `preflight_rpax` and `preflight_linlccd` count the orbitals of a closed
//! shell as the run does, so they refuse what the run would refuse after
//! its SCF. The input checks catch these molecules earlier; the preflights
//! are called here directly.
use super::*;

type Preflight = fn(&Config, &PreparedSystem, Option<usize>) -> Result<(), CliError>;

/// Each preflight and integral route, with its `[method]` and `[mp2]` keys.
fn cases() -> [(&'static str, &'static str, Preflight); 3] {
    [
        ("rpax", "", preflight_rpax),
        ("linlccd", "", preflight_linlccd),
        (
            "linlccd",
            "linlccd_integrals = \"exact\"\n",
            preflight_linlccd,
        ),
    ]
}

/// Water (5 doubly occupied orbitals), or its singlet-labelled cation with
/// 9 electrons, which no parser lets through.
fn water(charge: i32) -> PreparedSystem {
    let xyz = "3\n\nO 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692\n";
    let mut mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
    mol.charge = charge;
    PreparedSystem::new(mol, &basis::bundled("sto-3g").unwrap()).unwrap()
}

fn run(kind: &str, keys: &str, frozen: usize, check: Preflight, charge: i32) -> Option<String> {
    let text = format!(
        "[molecule]\nxyz = \"water.xyz\"\n[basis]\nname = \"sto-3g\"\n\
         [method]\nkind = \"{kind}\"\n[mp2]\nfrozen_core = {frozen}\n{keys}"
    );
    let cfg: Config = toml::from_str(&text).unwrap();
    let checked = check(&cfg, &water(charge), Some(8 << 30));
    checked.err().map(|e| e.to_string())
}

/// FAILS if a preflight halves the electron count, as both did: 9
/// electrons then pass as 4 pairs.
#[test]
fn an_odd_electron_count_is_refused() {
    for (kind, keys, check) in cases() {
        assert_eq!(run(kind, keys, 0, check, 0), None, "{kind} {keys}: neutral");
        let e = run(kind, keys, 0, check, 1).expect("9 electrons are no closed shell");
        assert!(
            e.contains("even") && e.contains("has 9"),
            "{kind} {keys}: {e}"
        );
    }
}

/// FAILS if a preflight subtracts the frozen core with saturation, as both
/// did: no correlated orbitals then need no memory and pass.
#[test]
fn a_frozen_core_of_every_occupied_orbital_is_refused() {
    for (kind, keys, check) in cases() {
        assert_eq!(run(kind, keys, 4, check, 0), None, "{kind} {keys}: 4 of 5");
        for frozen in [5, 6] {
            let e = run(kind, keys, frozen, check, 0).expect("nothing to correlate");
            assert!(e.contains("frozen_core"), "{kind} {keys}: {e}");
        }
    }
}
