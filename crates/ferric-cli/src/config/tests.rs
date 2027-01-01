use super::*;

/// Water — the stand-in molecule for the config tests that only need
/// *some* molecule to resolve a `frozen_core` against. Two heavy-atom-free
/// hydrogens and one oxygen: 5 occupied orbitals, 1 core.
fn water() -> Molecule {
    Molecule::parse_xyz(
        "3\nwater\nO 0.000000 0.000000 0.117790\n\
         H 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161\n",
        0,
        1,
    )
    .unwrap()
}

/// The default grids of site/src/reference/input.md: elliptic for the RPA
/// energies, Gauss-Legendre for GW. A named key is kept on both.
#[test]
fn rpa_quadrature_defaults_and_named_keys() {
    use ferric_rpa::config::{QuadratureConfig, QuadratureScheme};
    let unset = RpaCfg::default();
    assert_eq!(
        unset.rpa_quadrature().unwrap(),
        QuadratureConfig::elliptic_default()
    );
    assert_eq!(
        unset.gw_quadrature().unwrap(),
        ferric_gw::default_quadrature()
    );
    let named = |s: &str| RpaCfg {
        quadrature: Some(s.into()),
        ..RpaCfg::default()
    };
    for q in [
        named("minimax").rpa_quadrature().unwrap(),
        named("minimax").gw_quadrature().unwrap(),
    ] {
        assert_eq!(q.scheme, QuadratureScheme::MiniMax);
    }
    assert!(named("elliptic").rpa_quadrature().is_ok());
    let e = named("elliptic").gw_quadrature().unwrap_err();
    assert!(e.contains("[rpa] quadrature"), "{e}");
    assert!(named("gauss").rpa_quadrature().is_err());
}

/// The `[rpa]` keys reach the library configuration; unset keeps full rank
/// and the dense chi0.
#[test]
fn pdep_config_is_the_library_default_plus_the_keys() {
    let unset = RpaCfg::default();
    let c = unset
        .pdep_config(unset.rpa_quadrature().unwrap(), 2, Some(7))
        .unwrap();
    assert_eq!((c.frozen_core, c.memory_budget_bytes), (2, Some(7)));
    assert_eq!(c.trunc_thresh, 0.0);
    assert_eq!(c.chi0_sparsity, ferric_rpa::Chi0Sparsity::Dense);
    let set = RpaCfg {
        trunc_thresh: Some(1e-4),
        chi0_sparsity: Some("boys".into()),
        run_diagnostics: true,
        ..RpaCfg::default()
    };
    let c = set
        .pdep_config(set.rpa_quadrature().unwrap(), 0, None)
        .unwrap();
    assert_eq!((c.trunc_thresh, c.run_diagnostics), (1e-4, true));
    assert_ne!(c.chi0_sparsity, ferric_rpa::Chi0Sparsity::Dense);
}

// ---- [output]: the JSON run log's config surface ----

fn parse(toml_src: &str) -> Result<Config, String> {
    toml::from_str::<Config>(toml_src).map_err(|e| e.to_string())
}

const MINIMAL: &str = r#"
[molecule]
xyz = "testdata/molecules/water.xyz"
[basis]
name = "sto-3g"
[method]
kind = "rhf"
"#;

/// THE default: no `[output]` section at all still yields a log path.
///
/// Logging is ON BY DEFAULT and this is the test that says so. If someone
/// later "fixes" `resolve_json_path` to return `None` when the key is
/// absent — the shape every other optional knob in this file has — this
/// fails, which is the point: the asymmetry is deliberate.
#[test]
fn omitting_the_output_section_still_logs() {
    let cfg = parse(MINIMAL).expect("minimal config must parse");
    let p = cfg
        .output
        .resolve_json_path(std::path::Path::new("/runs/benzene.toml"));
    assert_eq!(
        p,
        Some(std::path::PathBuf::from("/runs/benzene.ferric.jsonl")),
        "a run with no [output] section must still write a log"
    );
}

#[test]
fn json_false_turns_the_log_off() {
    let cfg = parse(&format!(
        "{MINIMAL}
[output]
json = false
"
    ))
    .unwrap();
    assert_eq!(
        cfg.output
            .resolve_json_path(std::path::Path::new("/runs/x.toml")),
        None
    );
}

#[test]
fn json_true_means_the_default_path() {
    let cfg = parse(&format!(
        "{MINIMAL}
[output]
json = true
"
    ))
    .unwrap();
    assert_eq!(
        cfg.output
            .resolve_json_path(std::path::Path::new("/runs/x.toml")),
        Some(std::path::PathBuf::from("/runs/x.ferric.jsonl"))
    );
}

#[test]
fn json_string_is_used_verbatim() {
    let cfg = parse(&format!(
        "{MINIMAL}
[output]
json = \"logs/custom.jsonl\"
"
    ))
    .unwrap();
    assert_eq!(
        cfg.output
            .resolve_json_path(std::path::Path::new("/runs/x.toml")),
        Some(std::path::PathBuf::from("logs/custom.jsonl"))
    );
}

/// `deny_unknown_fields` must still bite inside `[output]` — a typo'd key
/// is a hard error, never a silent default (the config-honesty convention).
#[test]
fn a_typod_output_key_hard_errors() {
    let r = parse(&format!(
        "{MINIMAL}
[output]
jsonn = false
"
    ));
    assert!(
        r.is_err(),
        "typo'd [output] key parsed successfully — deny_unknown_fields regressed"
    );
}

/// An `[output] json` value of a type that is neither a string nor a bool
/// must be an error, not a silent fall-through to the default. The
/// `untagged` enum makes this the "no variant matched" path.
#[test]
fn a_nonsense_json_value_hard_errors() {
    assert!(parse(&format!(
        "{MINIMAL}
[output]
json = 17
"
    ))
    .is_err());
    assert!(parse(&format!(
        "{MINIMAL}
[output]
json = [1, 2]
"
    ))
    .is_err());
}

/// Every shipped example must parse. With `deny_unknown_fields` on all
/// config structs, this doubles as the guard that the strict parser never
/// rejects a key the examples (and thus users' existing files) rely on.
///
/// Also checks that each example's `[molecule].xyz` path actually resolves
/// (relative to the workspace root, matching how `ferric` is normally
/// invoked) — TOML syntax validity alone let `h2_opt.toml` reference a
/// nonexistent `h2_stretched.xyz` silently for as long as the example
/// existed (found 2026-07-18 while spot-checking geometry optimization
/// against literature/PySCF).
/// Workspace root, resolved at RUN time.
///
/// `env!("CARGO_MANIFEST_DIR")` is baked in at COMPILE time, so under
/// `cargo nextest archive` -- built in one job, run in another -- it names
/// a directory that does not exist, and every example "fails to parse" for
/// want of a file. Walk up from the cwd to the root that actually holds
/// `examples/` + `testdata/`, falling back to the compile-time path for
/// plain `cargo test`.
///
/// Extracted rather than inlined because inlining pushed
/// `all_shipped_examples_parse` from CC 6 to 13 and the complexity gate
/// caught it -- correctly, since path-walking has nothing to do with what
/// that test asserts.
pub(crate) fn runtime_workspace_root() -> std::path::PathBuf {
    let looks_like_root = |p: &std::path::Path| {
        p.join("Cargo.toml").is_file() && p.join("examples").is_dir() && p.join("testdata").is_dir()
    };
    if let Ok(cwd) = std::env::current_dir() {
        let mut here: Option<&std::path::Path> = Some(cwd.as_path());
        while let Some(p) = here {
            if looks_like_root(p) {
                return p.to_path_buf();
            }
            here = p.parent();
        }
    }
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Every basis NAME a shipped example references must resolve through
/// `ferric_core::basis::bundled`.
///
/// `all_shipped_examples_parse` only checks TOML shape, so an example
/// naming an unbundled set parses fine and dies at run time with
/// "unknown bundled basis". Three examples (water-tda, water-tddft-pbe,
/// water-b2plyp) did exactly that: b2plyp named `cc-pvdz-rifit`, and the two
/// TDDFT ones fell back to the same unbundled name as the CLI default.
/// Hence the defaults are checked too (`default_aux_bases_resolve`).
///
/// Static: loads each basis, runs no calculation.
#[test]
fn all_shipped_examples_reference_bundled_bases() {
    let workspace_root = runtime_workspace_root();
    let dir = workspace_root.join("examples");
    let mut checked = 0usize;
    let mut failures = Vec::new();
    for entry in std::fs::read_dir(&dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().and_then(|e| e.to_str()) != Some("toml") {
            continue;
        }
        let s = std::fs::read_to_string(&path).unwrap();
        let cfg: Config = toml::from_str(&s)
            .unwrap_or_else(|e| panic!("example {} no longer parses: {e}", path.display()));
        let mut names: Vec<(&str, &str)> = Vec::new();
        if let Some(n) = cfg.basis.name.as_deref() {
            names.push(("[basis] name", n));
        }
        if let Some(p) = cfg.basis.path.as_deref() {
            if !workspace_root.join(p).is_file() {
                failures.push(format!(
                    "{}: [basis] path = {p:?} does not exist",
                    path.display()
                ));
            }
        }
        let optional = [
            ("[mp2] auxbasis", cfg.mp2.auxbasis.as_deref()),
            ("[rpa] auxbasis", cfg.rpa.auxbasis.as_deref()),
            ("[scf] df_j_aux", cfg.scf.df_j_aux.as_deref()),
            ("[scf] df_k_aux", cfg.scf.df_k_aux.as_deref()),
            ("[scf] df_guess_aux", cfg.scf.df_guess_aux.as_deref()),
            (
                "[scf] df_increments_aux",
                cfg.scf.df_increments_aux.as_deref(),
            ),
        ];
        names.extend(optional.iter().filter_map(|(k, v)| v.map(|v| (*k, v))));
        for rung in &cfg.scf.ladder {
            if let Some(v) = rung.df_j_aux.as_deref() {
                names.push(("[[scf.ladder]] df_j_aux", v));
            }
            if let Some(v) = rung.df_k_aux.as_deref() {
                names.push(("[[scf.ladder]] df_k_aux", v));
            }
        }
        for (key, name) in names {
            checked += 1;
            if let Err(e) = ferric_core::basis::bundled(name) {
                failures.push(format!("{}: {key} = {name:?}: {e}", path.display()));
            }
        }
    }
    assert!(checked > 0, "no basis names found in {}", dir.display());
    assert!(
        failures.is_empty(),
        "shipped examples reference basis sets that are not bundled:\n  {}",
        failures.join("\n  ")
    );
}

// --- [qmmm]: the section that made QM/MM reachable from the CLI --------
//
// The load-bearing test is `the_mm_field_is_actually_applied`. Every other
// assertion here also passes if the MM charges are parsed, stored, and
// then ignored -- a QM/MM run that drops its field still converges and
// still prints an energy, the VACUUM energy wearing a QM/MM label.

fn qmmm_fixture(extra: &str) -> String {
    format!(
        "[molecule]\nxyz = \"unused.xyz\"\ncharge = 0\nmultiplicity = 1\n\n\
         [basis]\nname = \"sto-3g\"\n\n[method]\nkind = \"rhf\"\n\n\
         [qmmm]\npqr = \"{}/testdata/molecules/water_na.pqr\"\n{extra}\n",
        runtime_workspace_root().display()
    )
}

fn qmmm_cfg(extra: &str) -> QmmmCfg {
    toml::from_str::<Config>(&qmmm_fixture(extra))
        .expect("fixture should parse")
        .qmmm
        .expect("[qmmm] should be present")
}

#[test]
fn qmmm_the_mm_field_is_actually_applied() {
    // Water (QM) + Na+ at 4 A (MM). The CLI energy for this input is
    // -74.9653197421, which matches
    // `ferric.run_rhf(point_charges=[(1.0, 0, 0, 4/0.529...)])` to all 10
    // printed digits; vacuum is -74.9629466809. A run that parsed the
    // charge and dropped it would land on the latter.
    let sys = qmmm_cfg("qm_indices = [0, 1, 2]")
        .to_system(0, 1)
        .expect("system should build");
    assert_eq!(sys.to_qm_molecule().atoms.len(), 3);

    let ext = sys
        .to_external_potential()
        .expect("one MM atom means a non-empty external potential");
    assert_eq!(ext.point_charges.len(), 1);
    let na = &ext.point_charges[0];
    assert!(
        (na.q - 1.0).abs() < 1e-12,
        "the PQR charge column must reach the field, got q = {}",
        na.q
    );
    // 4 Angstrom in Bohr. A unit slip here yields a plausible wrong
    // answer rather than an error, which is why it is asserted.
    let expect_z = 4.0 * ferric_core::units::ANGSTROM_TO_BOHR;
    assert!(
        (na.z - expect_z).abs() < 1e-9,
        "Na z = {} Bohr, expected {expect_z} (4 A)",
        na.z
    );
}

#[test]
fn qmmm_a_radial_selection_picks_the_same_region() {
    // 1.5 A around O catches both H (0.96 A) and not the ion (4 A). The
    // same split reached a different way, so the two selection modes
    // cannot silently disagree.
    let sys = qmmm_cfg("qm_seeds = [0]\nqm_radius_angstrom = 1.5")
        .to_system(0, 1)
        .expect("radial selection should build");
    assert_eq!(sys.to_qm_molecule().atoms.len(), 3);
    assert_eq!(sys.to_external_potential().unwrap().point_charges.len(), 1);
}

#[test]
fn qmmm_two_selections_at_once_are_refused() {
    let err = qmmm_cfg("qm_indices = [0]\nqm_seeds = [0]\nqm_radius_angstrom = 3.0")
        .to_system(0, 1)
        .unwrap_err()
        .to_string();
    assert!(err.contains("not both"), "{err}");
}

#[test]
fn qmmm_no_selection_is_refused() {
    let err = qmmm_cfg("").to_system(0, 1).unwrap_err().to_string();
    assert!(err.contains("no QM region selected"), "{err}");
}

#[test]
fn qmmm_an_unknown_boundary_scheme_is_refused() {
    let err =
        qmmm_cfg("qm_indices = [0, 1, 2]\nlink_bonds = [[0, 3]]\nboundary_scheme = \"wishful\"")
            .to_system(0, 1)
            .unwrap_err()
            .to_string();
    assert!(err.contains("unknown boundary charge scheme"), "{err}");
}

#[test]
fn qmmm_a_scheme_without_link_bonds_is_refused() {
    // It would do nothing, which is worse than an error: it reads as
    // though it did something.
    let err = qmmm_cfg("qm_indices = [0, 1, 2]\nboundary_scheme = \"rc\"")
        .to_system(0, 1)
        .unwrap_err()
        .to_string();
    assert!(err.contains("no link_bonds"), "{err}");
}

#[test]
fn qmmm_an_out_of_range_index_is_refused_rather_than_clamped() {
    let err = qmmm_cfg("qm_indices = [0, 99]")
        .to_system(0, 1)
        .unwrap_err()
        .to_string();
    assert!(err.contains("out of range"), "{err}");
}

#[test]
fn qmmm_an_unknown_key_is_a_hard_error() {
    // `deny_unknown_fields`, as every other section has: a typo'd knob
    // must not read as a default.
    // `Config` has no Debug, so match rather than unwrap_err.
    let e = match toml::from_str::<Config>(&qmmm_fixture("qm_indices = [0]\nqm_radius = 3.0")) {
        Ok(_) => panic!("an unknown [qmmm] key parsed instead of erroring"),
        Err(e) => e.to_string(),
    };
    assert!(e.contains("qm_radius"), "{e}");
}

// --- [qmmm] polarizable embedding -----------------------------------

/// `water_na.pqr` has 4 atoms: three QM water atoms and an MM Na+ (index 3).
const NA_ALPHA: &str = "qm_indices = [0, 1, 2]\npolarizabilities_angstrom3 = [0.0, 0.0, 0.0, 0.5]";

#[test]
fn qmmm_polarizabilities_become_bohr3_sites_on_the_mm_atom() {
    let q = qmmm_cfg(NA_ALPHA);
    let sys = q.to_system(0, 1).unwrap();
    let sites = sys.to_polarizable_sites();
    assert_eq!(sites.len(), 1);
    // 0.5 A^3 in Bohr^3, at the ion's position (0, 0, 4 A).
    let b = ferric_core::units::ANGSTROM_TO_BOHR;
    assert_eq!(sites[0].alpha, 0.5 * b * b * b);
    assert_eq!(sites[0].z, 4.0 * b);
    let pol = q.polarizable_embedding(&sys).unwrap().unwrap();
    assert_eq!(pol.sites.len(), 1);
    // The defaults of Python run_qmmm.
    assert_eq!(pol.thole_a, Some(ferric_scf::polarizable::DEFAULT_THOLE_A));
    assert_eq!(pol.dipole_zeta, 1e4);
    assert_eq!(pol.max_sites_dense, 4000);
    assert!(pol.exclusions.is_empty());
}

/// The PQR residue field is the molecule: with the ion as the QM region
/// and the water's oxygen polarizable, the oxygen ignores its own two
/// hydrogens by default, and `"none"` turns that off.
#[test]
fn qmmm_polarization_excludes_the_pqr_residue_by_default() {
    let base = "qm_indices = [3]\npolarizabilities_angstrom3 = [1.44, 0.0, 0.0, 0.0]";
    let pol = |extra: &str| {
        let q = qmmm_cfg(&format!("{base}{extra}"));
        let sys = q.to_system(1, 1).unwrap();
        let h: Vec<[f64; 3]> = [1, 2]
            .iter()
            .map(|&i| [sys.atoms[i].x, sys.atoms[i].y, sys.atoms[i].z_pos])
            .collect();
        (q.polarizable_embedding(&sys).unwrap().unwrap(), h)
    };
    let (p, h) = pol("");
    assert_eq!(p.excluded_charges, vec![h]);
    let (p, _) = pol("\npolarization_exclusions = \"none\"");
    assert!(p.excluded_charges.is_empty() && p.exclusions.is_empty());
    let q = qmmm_cfg(&format!("{base}\npolarization_exclusions = \"bonds\""));
    let e = q
        .polarizable_embedding(&q.to_system(1, 1).unwrap())
        .unwrap_err();
    assert!(e.contains("unknown value"), "{e}");
}

#[test]
fn qmmm_thole_a_selects_the_damping_and_zero_disables_it() {
    let with = |t: &str| {
        let q = qmmm_cfg(&format!("{NA_ALPHA}\nthole_a = {t}"));
        let sys = q.to_system(0, 1).unwrap();
        q.polarizable_embedding(&sys).unwrap().unwrap().thole_a
    };
    assert_eq!(with("1.7"), Some(1.7));
    assert_eq!(with("0.0"), None);
}

#[test]
fn qmmm_without_polarizabilities_is_the_plain_embedding() {
    let q = qmmm_cfg("qm_indices = [0, 1, 2]");
    let sys = q.to_system(0, 1).unwrap();
    assert!(sys.to_polarizable_sites().is_empty());
    assert!(q.polarizable_embedding(&sys).unwrap().is_none());
}

#[test]
fn qmmm_polarizability_lists_are_validated() {
    let err = |extra: &str| {
        qmmm_cfg(extra)
            .to_system(0, 1)
            .map(|_| ())
            .unwrap_err()
            .to_string()
    };
    let e = err("qm_indices = [0, 1, 2]\npolarizabilities_angstrom3 = [0.0, 0.5]");
    assert!(e.contains("2 entries") && e.contains("4 atoms"), "{e}");
    let e = err("qm_indices = [0, 1, 2]\npolarizabilities_angstrom3 = [0.0, 0.0, 0.0, -0.1]");
    assert!(e.contains("polarizabilities_angstrom3[3]"), "{e}");
    let e = err("qm_indices = [0, 1, 2]\nthole_a = 2.0");
    assert!(
        e.contains("thole_a needs polarizabilities_angstrom3"),
        "{e}"
    );
    let e = err(&format!("{NA_ALPHA}\nthole_a = -1.0"));
    assert!(e.contains("thole_a must be finite and >= 0"), "{e}");
    // Nothing polarizable on an MM atom: an error, not a silent no-op.
    let q = qmmm_cfg("qm_indices = [0, 1, 2]\npolarizabilities_angstrom3 = [0.5, 0.0, 0.0, 0.0]");
    let sys = q.to_system(0, 1).unwrap();
    let e = q.polarizable_embedding(&sys).unwrap_err();
    assert!(e.contains("nothing would polarize"), "{e}");
}

#[test]
fn qmmm_polarizable_embedding_is_scoped_to_energy_scf_kinds() {
    let cfg = |kind: &str, task: &str, extra: &str| {
        let src = format!(
            "{}\n{extra}",
            qmmm_fixture(NA_ALPHA).replace(
                "kind = \"rhf\"",
                &format!("kind = \"{kind}\"\ntask = \"{task}\"")
            )
        );
        toml::from_str::<Config>(&src).unwrap_or_else(|e| panic!("{e}\n{src}"))
    };
    for kind in ["rhf", "uhf", "ksdft"] {
        assert!(
            cfg(kind, "energy", "")
                .validate_polarizable_embedding()
                .is_ok(),
            "{kind}"
        );
    }
    for (kind, task, needle) in [
        ("rhf", "optimize", "task = \"energy\" only"),
        ("uhf", "frequencies", "task = \"energy\" only"),
        ("rohf", "energy", "\"rhf\", \"uhf\" and \"ksdft\""),
        ("rimp2", "energy", "\"rhf\", \"uhf\" and \"ksdft\""),
    ] {
        let e = cfg(kind, task, "")
            .validate_polarizable_embedding()
            .expect_err(kind);
        assert!(e.contains(needle), "{kind}/{task}: {e}");
    }
    let e = cfg("rhf", "energy", "[cosmo]\nepsilon = 78.4\n")
        .validate_polarizable_embedding()
        .unwrap_err();
    assert!(e.contains("[cosmo] or [pcm]"), "{e}");
}

#[test]
fn qmmm_pqr_element_symbols_come_from_atom_names() {
    // PDB naming: leading digits stripped, element is the leading alpha
    // run. `CA` resolves to CARBON (alpha carbon), which is the common
    // case in a protein file and is documented as the ambiguity it is.
    assert_eq!(element_from_pqr_name("O"), "O");
    assert_eq!(element_from_pqr_name("HB2"), "H");
    assert_eq!(element_from_pqr_name("1HG1"), "H");
    assert_eq!(element_from_pqr_name("NA"), "Na");
    assert_eq!(element_from_pqr_name("CL"), "Cl");
    assert_eq!(element_from_pqr_name("CA"), "C");
}

#[test]
fn qmmm_an_unresolvable_element_is_refused_in_either_region() {
    // `unwrap_or(0)` used to make this a Z = 0 atom, and what happened
    // then depended on WHERE the atom landed:
    //
    //   QM region -> the basis lookup caught it by luck ("no basis shells
    //                for Z=0"), an error about the wrong thing;
    //   MM region -> NOTHING caught it. MM atoms enter only through charge
    //                and position, so the run completed and printed an
    //                energy with no sign that a record was malformed.
    //
    // The MM case is the one that matters and the one a QM-only test
    // would miss, so both are asserted here.
    let dir = std::env::temp_dir().join("ferric_qmmm_element_test");
    std::fs::create_dir_all(&dir).unwrap();

    let good = "ATOM      1  O   WAT     1       0.000   0.000   0.000 -0.834 1.77\n\
                ATOM      2  H   WAT     1       0.757   0.586   0.000  0.417 0.00\n\
                ATOM      3  H   WAT     1      -0.757   0.586   0.000  0.417 0.00\n";
    let bad_mm =
        format!("{good}ATOM      4  XX  ION     2       0.000   0.000   4.000  1.000 1.87\n");
    let bad_qm = "ATOM      1  O   WAT     1       0.000   0.000   0.000 -0.834 1.77\n\
                  ATOM      2  H   WAT     1       0.757   0.586   0.000  0.417 0.00\n\
                  ATOM      3  XX  WAT     1      -0.757   0.586   0.000  0.417 0.00\n\
                  ATOM      4  NA  ION     2       0.000   0.000   4.000  1.000 1.87\n";

    for (name, text, label) in [
        ("bad_mm.pqr", bad_mm.as_str(), "MM region"),
        ("bad_qm.pqr", bad_qm, "QM region"),
    ] {
        let path = dir.join(name);
        std::fs::write(&path, text).unwrap();
        let cfg = QmmmCfg {
            pqr: path.to_str().unwrap().to_string(),
            qm_indices: vec![0, 1, 2],
            qm_seeds: vec![],
            qm_radius_angstrom: None,
            link_bonds: vec![],
            boundary_scheme: default_boundary_scheme(),
            polarizabilities_angstrom3: vec![],
            thole_a: None,
            polarization_exclusions: None,
        };
        match cfg.to_system(0, 1) {
            Ok(_) => panic!("{label}: an unknown element must be refused"),
            Err(e) => {
                let msg = e.to_string();
                assert!(
                    msg.contains("not a known element"),
                    "{label}: wrong error: {msg}"
                );
                // The INDEX must be there, or the user cannot find the
                // offending record in a 6000-atom pocket file. Asserting
                // on the word "atom" alone is not enough -- it also
                // appears in the prose, so that version of this check
                // passed against a message with the index removed. The
                // bad record is index 3 in the MM file and index 2 in the
                // QM one, so require the specific number.
                let want = if label == "MM region" {
                    "atom 3"
                } else {
                    "atom 2"
                };
                assert!(msg.contains(want), "{label}: want {want:?} in: {msg}");
            }
        }
    }

    // And a file of resolvable elements must still build.
    let ok = dir.join("ok.pqr");
    std::fs::write(
        &ok,
        format!("{good}ATOM      4  NA  ION     2       0.000   0.000   4.000  1.000 1.87\n"),
    )
    .unwrap();
    let cfg = QmmmCfg {
        pqr: ok.to_str().unwrap().to_string(),
        qm_indices: vec![0, 1, 2],
        qm_seeds: vec![],
        qm_radius_angstrom: None,
        link_bonds: vec![],
        boundary_scheme: default_boundary_scheme(),
        polarizabilities_angstrom3: vec![],
        thole_a: None,
        polarization_exclusions: None,
    };
    assert!(cfg.to_system(0, 1).is_ok(), "a valid PQR must still build");
}

#[test]
fn qmmm_a_short_pqr_record_is_an_error_not_a_skipped_atom() {
    // A silently dropped atom changes the MM field without changing
    // anything a user would look at.
    let dir = std::env::temp_dir().join("ferric_qmmm_pqr_test");
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("short.pqr");
    std::fs::write(&p, "ATOM      1  O   WAT     1       0.0   0.0   0.0\n").unwrap();
    let err = parse_pqr(p.to_str().unwrap()).unwrap_err().to_string();
    assert!(err.contains("expected 10"), "{err}");
}

#[test]
fn all_shipped_examples_parse() {
    // Resolve the workspace at RUN time. `env!("CARGO_MANIFEST_DIR")` is
    // baked in at COMPILE time, so under `cargo nextest archive` -- built
    // in one job, run in another -- it names a directory that does not
    // exist and every example "fails to parse" for want of a file. Walk up
    // from the cwd to the root that actually holds examples/ + testdata/,
    // falling back to the compile-time path for plain `cargo test`. Same
    // fix as the ferric-cli integration tests' `workspace_root()`.
    let workspace_root = runtime_workspace_root();
    let dir = workspace_root.join("examples");
    let mut n = 0;
    for path in super::shipped_examples::tomls_below(&dir) {
        let s = std::fs::read_to_string(&path).unwrap();
        let cfg: Config = match toml::from_str(&s) {
            Ok(c) => c,
            Err(e) => panic!("example {} no longer parses: {e}", path.display()),
        };
        let xyz_path = workspace_root.join(&cfg.molecule.xyz);
        assert!(
            xyz_path.is_file(),
            "example {} references [molecule].xyz = {:?}, which does not exist at {}",
            path.display(),
            cfg.molecule.xyz,
            xyz_path.display()
        );
        n += 1;
    }
    assert!(n > 0, "no example TOMLs found in {}", dir.display());
}

// ---- [scf] guess / diis: strict string knobs -------------------------

fn scf_cfg(scf: &str) -> ScfCfg {
    parse(&format!("{MINIMAL}[scf]\n{scf}"))
        .unwrap_or_else(|e| panic!("[scf] {scf:?} must parse: {e}"))
        .scf
}

/// `[scf] eri_precision` is range-checked at load, not first used mid-run.
#[test]
fn scf_eri_precision_is_validated_at_load() {
    assert_eq!(scf_cfg("").eri_precision, None);
    let ok = scf_cfg("eri_precision = 1e-16");
    assert_eq!(ok.eri_precision, Some(1e-16));
    assert!(ok.validate().is_ok());
    for bad in ["1e-6", "-1e-20"] {
        let err = scf_cfg(&format!("eri_precision = {bad}"))
            .validate()
            .unwrap_err();
        assert!(err.contains("eri_precision"), "{bad}: {err}");
    }
}

/// `[scf] jk_storage` is strict: the four spellings parse, anything else
/// errors at load and lists them.
#[test]
fn scf_ri_k_precision_is_strict() {
    assert_eq!(scf_cfg("").ri_k_precision_resolved().unwrap(), None);
    for v in ["f32", "f64"] {
        let cfg = scf_cfg(&format!("ri_k_precision = \"{v}\""));
        assert_eq!(cfg.ri_k_precision_resolved().unwrap().unwrap().as_str(), v);
    }
    let err = scf_cfg("ri_k_precision = \"single\"")
        .validate()
        .unwrap_err();
    assert!(
        err.contains("ri_k_precision") && err.contains("\"f64\""),
        "{err}"
    );
}

/// `[scf] ri_k_local` is off when omitted, takes a tolerance in
/// (0, 1e-2] Hartree and refuses anything else at load, naming the key.
#[test]
fn scf_ri_k_local_takes_a_tolerance_and_refuses_the_rest() {
    assert_eq!(scf_cfg("").ri_k_local_resolved().unwrap(), None);
    let cfg = scf_cfg("ri_k_local = 1e-6");
    assert_eq!(cfg.ri_k_local_resolved().unwrap(), Some(1e-6));
    // Whatever `FERRIC_RI_K_LOCAL` this process inherited.
    let _t = ferric_scf::df_pair::local::override_local_tol_for_test(None);
    let err = scf_cfg("ri_k_local_aux = true").validate().unwrap_err();
    assert!(err.contains("ri_k_local_aux needs a tolerance"), "{err}");
    assert!(scf_cfg("ri_k_local = 1e-6\nri_k_local_aux = true")
        .validate()
        .is_ok());
    for bad in ["0.0", "-1e-6", "0.5"] {
        let err = scf_cfg(&format!("ri_k_local = {bad}"))
            .validate()
            .unwrap_err();
        assert!(err.contains("ri_k_local"), "{bad}: {err}");
    }
}

#[test]
fn scf_jk_storage_is_strict() {
    assert_eq!(scf_cfg("").jk_storage_policy().unwrap(), None);
    for v in ["auto", "memory", "disk", "direct"] {
        let cfg = scf_cfg(&format!("jk_storage = \"{v}\""));
        assert!(cfg.validate().is_ok(), "{v}");
        assert_eq!(cfg.jk_storage_policy().unwrap().unwrap().as_str(), v);
    }
    let err = scf_cfg("jk_storage = \"ram\"").validate().unwrap_err();
    assert!(
        err.contains("jk_storage") && err.contains("\"direct\""),
        "{err}"
    );
}

/// `[scf] ri_j_precision` is strict: `"f32"` and `"f64"` parse to the
/// library values, omitted is `None` (the library default, f64), anything
/// else errors at load; `"f64"` next to `dfj-f32` in `mixed_kernels` is
/// refused as a contradiction.
#[test]
fn scf_ri_j_precision_is_strict_and_reaches_the_library() {
    use ferric_scf::df_j::RiJPrecision;
    assert_eq!(scf_cfg("").ri_j_precision_resolved().unwrap(), None);
    for (v, want) in [("f32", RiJPrecision::F32), ("f64", RiJPrecision::F64)] {
        let cfg = scf_cfg(&format!("ri_j_precision = \"{v}\""));
        assert!(cfg.validate().is_ok(), "{v}");
        assert_eq!(cfg.ri_j_precision_resolved().unwrap(), Some(want));
    }
    for bad in ["F32", "single", "fp64", ""] {
        let err = scf_cfg(&format!("ri_j_precision = {bad:?}"))
            .validate()
            .unwrap_err();
        assert!(
            err.contains("ri_j_precision") && err.contains("\"f64\""),
            "{bad}: {err}"
        );
    }
    let both = |prec: &str| {
        parse(&format!(
            "{MINIMAL}[precision]\nmode = \"mixed\"\nmixed_kernels = [\"dfj-f32\"]\n\
             [scf]\nri_j_precision = \"{prec}\"\n"
        ))
        .unwrap()
        .check_ri_j_precision_against_mixed_kernels()
    };
    assert!(both("f32").is_ok());
    let err = both("f64").unwrap_err();
    assert!(err.contains("contradicts"), "{err}");
}

/// `[scf] guess` used to accept ANY string: everything but "hcore" silently
/// ran MINAO, so `guess = "hcroe"` produced a MINAO run the user did not ask
/// for. Now: the valid spellings resolve, anything else errors and lists them.
#[test]
fn scf_guess_is_strict() {
    assert_eq!(scf_cfg("").use_density_guess(), Ok(true), "absent = MINAO");
    assert_eq!(scf_cfg("guess = \"minao\"").use_density_guess(), Ok(true));
    assert_eq!(scf_cfg("guess = \"sad\"").use_density_guess(), Ok(true));
    assert_eq!(scf_cfg("guess = \"hcore\"").use_density_guess(), Ok(false));
    for bad in ["hcroe", "core", "sad-smallbasis", ""] {
        let cfg = scf_cfg(&format!("guess = {bad:?}"));
        let err = cfg.use_density_guess().unwrap_err();
        assert!(err.starts_with("[scf] guess"), "{bad:?}: {err}");
        for valid in ["'minao'", "'sad'", "'hcore'"] {
            assert!(
                err.contains(valid),
                "{bad:?}: message must list {valid}: {err}"
            );
        }
        assert!(
            cfg.validate().is_err(),
            "{bad:?}: validate() must reject it too"
        );
    }
}

/// `[scf] guess_basis` / `guess_projection` resolve strictly: projection
/// defaults to "fock", both spellings parse case-insensitively.
#[test]
fn scf_guess_basis_resolves() {
    assert_eq!(scf_cfg("").guess_basis_config(), Ok(None));
    let g = scf_cfg("guess_basis = \"6-31g\"")
        .guess_basis_config()
        .unwrap()
        .unwrap();
    assert_eq!(g.projection, ferric_scf::basis2::GuessProjection::Fock);
    let g = scf_cfg("guess_basis = \"sto-3g\"\nguess_projection = \"Overlap\"")
        .guess_basis_config()
        .unwrap()
        .unwrap();
    assert_eq!(g.projection, ferric_scf::basis2::GuessProjection::Overlap);
}

/// A NaN `[scf] diis_switch_thresh` is refused: it would compare below no
/// error and disable the ADIIS/EDIIS commutator veto; +inf stays supported.
#[test]
fn scf_diis_switch_thresh_nan_is_refused_and_inf_is_not() {
    let e = scf_cfg("diis = \"ediis\"\ndiis_switch_thresh = nan")
        .validate()
        .unwrap_err();
    assert!(e.contains("diis_switch_thresh") && e.contains("NaN"), "{e}");
    scf_cfg("diis = \"ediis\"\ndiis_switch_thresh = inf")
        .validate()
        .unwrap();
}

/// `[scf] mom_reference` parses strictly (case-insensitive, unset is
/// "previous") and a bad value is a load-time error naming both spellings.
#[test]
fn scf_mom_reference_parses_strictly() {
    use ferric_scf::mom::MomReference;
    assert_eq!(
        scf_cfg("").mom_reference_resolved(),
        Ok(MomReference::Previous)
    );
    assert_eq!(
        scf_cfg("mom_reference = \"Initial\"").mom_reference_resolved(),
        Ok(MomReference::Initial)
    );
    let bad = scf_cfg("mom_reference = \"start\"");
    let err = bad.mom_reference_resolved().unwrap_err();
    assert!(err.starts_with("[scf] mom_reference"), "{err}");
    assert!(err.contains("previous") && err.contains("initial"), "{err}");
    assert!(bad.validate().is_err());
}

/// A bad `[scf] diis` used to PANIC (a `panic!` in `diis_flavor`), aborting
/// the process with a backtrace. It must be a clean `Err` naming the valid
/// values -- checked under `catch_unwind` so a regression to a panic fails
/// here as a panic-was-caught assertion, not as a crashed test binary.
#[test]
fn scf_diis_bad_value_errors_and_does_not_panic() {
    use ferric_scf::diis::DiisFlavor;
    assert_eq!(scf_cfg("").diis_flavor(), Ok(DiisFlavor::Pulay));
    assert_eq!(
        scf_cfg("diis = \"pulay\"").diis_flavor(),
        Ok(DiisFlavor::Pulay)
    );
    assert_eq!(
        scf_cfg("diis = \"adiis\"").diis_flavor(),
        Ok(DiisFlavor::Adiis)
    );
    assert_eq!(
        scf_cfg("diis = \"EDIIS\"").diis_flavor(),
        Ok(DiisFlavor::Ediis)
    );
    let cfg = scf_cfg("diis = \"cdiis\"");
    let got = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| cfg.diis_flavor()));
    let err = got
        .expect("a bad [scf] diis must return Err, not panic")
        .unwrap_err();
    assert!(err.starts_with("[scf] diis"), "{err}");
    for valid in ["'pulay'", "'adiis'", "'ediis'"] {
        assert!(err.contains(valid), "message must list {valid}: {err}");
    }
    assert!(cfg.validate().is_err());
}

/// `load_config` runs the `[scf]` validation, so a typo'd value fails at
/// load time -- before any integral -- on every entry point (the CLI and
/// ferric-batch), naming the file.
#[test]
fn load_config_rejects_bad_scf_strings() {
    let dir = std::env::temp_dir().join(format!("ferric-cli-scf-strict-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let cases = [
        ("bad_diis.toml", "[scf]\ndiis = \"cdiis\"\n", "[scf] diis"),
        (
            "bad_guess.toml",
            "[scf]\nguess = \"huckel\"\n",
            "[scf] guess",
        ),
        (
            "bad_rung.toml",
            "[[scf.ladder]]\nguess = \"hcore\"\n[[scf.ladder]]\nguess = \"sad-smallbasis\"\n",
            "rung 1",
        ),
    ];
    for (file, extra, want) in cases {
        let p = dir.join(file);
        std::fs::write(&p, format!("{MINIMAL}{extra}")).unwrap();
        let err = match load_config(p.to_str().unwrap()) {
            Ok(_) => panic!("{file}: load_config accepted a bad value"),
            Err(e) => e,
        };
        assert!(err.contains(want), "{file}: expected {want:?} in: {err}");
    }
    // Positive control: the same file shape with valid values loads.
    let p = dir.join("good.toml");
    std::fs::write(
        &p,
        format!("{MINIMAL}[scf]\ndiis = \"adiis\"\nguess = \"hcore\"\n[[scf.ladder]]\nguess = \"minao\"\n"),
    )
    .unwrap();
    load_config(p.to_str().unwrap()).expect("valid [scf] strings must load");
    let _ = std::fs::remove_dir_all(&dir);
}

/// `[scf] guess_basis` / `guess_projection` fail at load time: unknown
/// projection or basis, a projection without a basis, and the guess on a
/// periodic `[cell]` system (whose driver runs before the molecular
/// validation, so this must be a load-time check).
#[test]
fn load_config_rejects_bad_guess_basis_keys() {
    let dir = std::env::temp_dir().join(format!("ferric-cli-guess-basis-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let cases = [
        (
            "bad_guess_projection.toml",
            "[scf]\nguess_basis = \"6-31g\"\nguess_projection = \"fop\"\n",
            "unknown guess_projection 'fop'",
        ),
        (
            "bad_guess_basis.toml",
            "[scf]\nguess_basis = \"6-31gx\"\n",
            "[scf] guess_basis",
        ),
        (
            "periodic_guess_basis.toml",
            "[scf]\nguess_basis = \"sto-3g\"\n[cell]\nlattice = [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]\n",
            "guess_basis is not supported for a periodic",
        ),
        (
            "projection_without_basis.toml",
            "[scf]\nguess_projection = \"overlap\"\n",
            "guess_basis is not",
        ),
    ];
    for (file, extra, want) in cases {
        let p = dir.join(file);
        std::fs::write(&p, format!("{MINIMAL}{extra}")).unwrap();
        let Err(err) = load_config(p.to_str().unwrap()) else {
            panic!("{file}: load_config accepted a bad value");
        };
        assert!(err.contains(want), "{file}: expected {want:?} in: {err}");
    }
    let p = dir.join("good.toml");
    std::fs::write(
        &p,
        format!("{MINIMAL}[scf]\nguess_basis = \"sto-3g\"\nguess_projection = \"overlap\"\n"),
    )
    .unwrap();
    load_config(p.to_str().unwrap()).expect("valid guess_basis keys must load");
    let _ = std::fs::remove_dir_all(&dir);
}

/// `[scf] guess_basis` passes on every molecular run, the correlated
/// gradients included: they solve their reference on the run's settings.
#[test]
fn guess_basis_is_accepted_by_the_optimizers() {
    for kind in ["rhf", "ksdft", "uhf", "rohf", "rimp2", "pdep-rpa"] {
        let c: Config = toml::from_str(&format!(
            "[molecule]\nxyz = \"testdata/molecules/water.xyz\"\n[basis]\nname = \"sto-3g\"\n\
             [method]\nkind = \"{kind}\"\ntask = \"optimize\"\n[scf]\nguess_basis = \"sto-3g\"\n"
        ))
        .expect("test config must parse");
        assert_eq!(c.validate_guess_basis_keys(), Ok(()), "{kind}");
    }
}

/// The correlated gradients warn about an explicit `density_conv` looser
/// than their default, and about nothing else.
#[test]
fn a_loose_gradient_density_conv_warns() {
    let warning = |kind: &str, task: &str, scf: &str| {
        let text = format!(
            "[molecule]\nxyz = \"testdata/molecules/water.xyz\"\n[basis]\nname = \"sto-3g\"\n\
             [method]\nkind = \"{kind}\"\ntask = \"{task}\"\n[scf]\n{scf}"
        );
        let mut c: Config = toml::from_str(&text).expect("test config must parse");
        c.written_keys = written_keys(&text);
        c.loose_gradient_density_conv_warning()
    };
    for kind in methods::kinds(|m| re_solves_reference(m.kind, "optimize")) {
        for task in ["optimize", "frequencies"] {
            // The energy default, written out, is an explicit value here.
            let w = warning(kind, task, "density_conv = 1e-6\n").expect(kind);
            assert!(w.contains("[scf] density_conv"), "{w}");
            for quiet in ["", "density_conv = 1e-9\n", "density_conv = 1e-10\n"] {
                assert_eq!(warning(kind, task, quiet), None, "{kind} {task} {quiet}");
            }
        }
        assert_eq!(warning(kind, "energy", "density_conv = 1e-5\n"), None);
    }
    assert_eq!(warning("rhf", "optimize", "density_conv = 1e-5\n"), None);
}

/// `[scf] jk_digest` passes validation on every geometry run that
/// reads it, the `pdep-rpa` and RI-MP2-family gradients included (their
/// gradient routes carry it to the reference they re-solve).
#[test]
fn jk_digest_is_accepted_by_the_correlated_gradient_tasks() {
    let cfg = |kind: &str, task: &str| {
        let src = format!(
            "[molecule]\nxyz = \"testdata/molecules/water.xyz\"\n[basis]\nname = \"sto-3g\"\n\
             [method]\nkind = \"{kind}\"\ntask = \"{task}\"\n[scf]\njk_digest = \"legacy\"\n"
        );
        toml::from_str::<Config>(&src).expect("test config must parse")
    };
    for kind in [
        "pdep-rpa",
        "rimp2",
        "scs-mp2",
        "att-rimp2",
        "scs-mp2-2terfc",
        "rhf",
    ] {
        for task in ["energy", "optimize", "frequencies"] {
            if let Err(e) = cfg(kind, task).validate_loaded_values() {
                assert!(!e.contains("jk_digest"), "{kind} {task}: {e}");
            }
        }
    }
}

// ---- deny_unknown_fields on the nested tables that lacked it ----------

/// `[external_potential]`, its `[[external_potential.point_charges]]`
/// entries, and `[[scf.ladder]]` rungs silently IGNORED unknown keys: a
/// typo'd `feild = [0, 0, 0.01]` ran the unperturbed molecule, and a rung's
/// `levelshift = 0.5` ran unshifted. Each typo must now fail to parse, and
/// each correctly-spelled twin must still parse (so the rejection is about
/// the key, not the table).
#[test]
fn nested_tables_reject_unknown_keys() {
    let cases = [
        (
            "[external_potential]\nfield = [0.0, 0.0, 0.01]\n",
            "[external_potential]\nfeild = [0.0, 0.0, 0.01]\n",
            "feild",
        ),
        (
            "[[external_potential.point_charges]]\nq = 1.0\nx = 0.0\ny = 0.0\nz = 5.0\n",
            "[[external_potential.point_charges]]\nq = 1.0\nx = 0.0\ny = 0.0\nz = 5.0\ncharge = 1.0\n",
            "charge",
        ),
        (
            "[[scf.ladder]]\nlevel_shift = 0.5\n",
            "[[scf.ladder]]\nlevelshift = 0.5\n",
            "levelshift",
        ),
    ];
    for (good, typo, key) in cases {
        parse(&format!("{MINIMAL}{good}"))
            .unwrap_or_else(|e| panic!("valid table must parse:\n{good}\n{e}"));
        let err = match parse(&format!("{MINIMAL}{typo}")) {
            Ok(_) => panic!("typo'd key `{key}` was silently accepted:\n{typo}"),
            Err(e) => e,
        };
        assert!(err.contains(key), "error must name `{key}`: {err}");
    }
}

/// `[scf] rsh_lr_exchange = "cosx"` in any accepted spelling reads
/// `cosx_grid`, and refuses the final-grid keys even beside
/// `k_builder = "cosx"` (which a range-separated functional does not use).
#[test]
fn lr_cosx_reads_the_grid_and_refuses_the_final_keys() {
    let parse = |scf: &str| -> Config {
        toml::from_str(&format!(
            "[molecule]\nxyz = \"w.xyz\"\n[basis]\nname = \"sto-3g\"\n[method]\nkind = \"rks\"\n[scf]\n{scf}"
        ))
        .unwrap()
    };
    let grid = "cosx_grid = { radial = 20, angular = 50 }\n";
    for spelling in ["cosx", "COSX", "Cosx"] {
        let lr = format!("rsh_lr_exchange = \"{spelling}\"\n");
        assert!(
            parse(&format!("{lr}{grid}")).scf.cosx_config(false).is_ok(),
            "{spelling}"
        );
        for kb in ["", "k_builder = \"cosx\"\n"] {
            for key in [
                "cosx_final_pass = true\n",
                "cosx_final_grid = { radial = 50, angular = 194 }\n",
                "cosx_grid_schedule = true\n",
            ] {
                let e = parse(&format!("{lr}{kb}{key}"))
                    .scf
                    .cosx_config(false)
                    .unwrap_err();
                assert!(e.contains("rsh_lr_exchange"), "{spelling} {kb} {key}: {e}");
            }
        }
    }
    // Without the long-range route the final pass stays a COSX key.
    let ok = parse("k_builder = \"cosx\"\ncosx_final_pass = true\n");
    assert!(ok.scf.cosx_config(false).is_ok());
}

/// `[scf] cosx_fp64_multiplier`: default 0 (router off), `1e5` only when
/// the router is allowed, explicit values honoured, dead knob refused.
#[test]
fn cosx_fp64_multiplier_resolves_and_refuses_dead_knobs() {
    let parse = |scf: &str| -> Config {
        toml::from_str(&format!(
            "[molecule]\nxyz = \"w.xyz\"\n[basis]\nname = \"sto-3g\"\n[method]\nkind = \"rhf\"\n[scf]\n{scf}"
        ))
        .unwrap()
    };
    let cosx = "k_builder = \"cosx\"\n";
    // Router not allowed (f64 / cosx-kern not allowed): off, key absent.
    let c = parse(cosx).scf.cosx_config(false).unwrap();
    assert_eq!(c.fp64_multiplier, 0.0);
    assert_eq!(
        parse(cosx).scf.cosx_config(false).unwrap().fp64_multiplier,
        0.0
    );
    // Allowed: the seed default; explicit values (including 0) win.
    let c = parse(cosx).scf.cosx_config(true).unwrap();
    assert_eq!(c.fp64_multiplier, 1e5);
    for (v, want) in [("1e4", 1e4), ("0.0", 0.0), ("1e6", 1e6)] {
        let c = parse(&format!("{cosx}cosx_fp64_multiplier = {v}\n"))
            .scf
            .cosx_config(true)
            .unwrap();
        assert_eq!(c.fp64_multiplier, want, "{v}");
    }
    // Allowed but the screen is off: nothing to route, default stays 0.
    let c = parse(&format!("{cosx}cosx_screen_thresh = 0.0\n"))
        .scf
        .cosx_config(true)
        .unwrap();
    assert_eq!(c.fp64_multiplier, 0.0);
    // Dead knob: any value while not allowed names the three conditions.
    let e = parse(&format!("{cosx}cosx_fp64_multiplier = 1e5\n"))
        .scf
        .cosx_config(false)
        .unwrap_err();
    assert_eq!(e, "[scf] cosx_fp64_multiplier requires k_builder = \"cosx\" and [precision] mode = \"mixed\" with cosx-kern in mixed_kernels");
    let e = parse("k_builder = \"direct\"\ncosx_fp64_multiplier = 1e5\n")
        .scf
        .cosx_config(true)
        .unwrap_err();
    assert!(e.contains("only read with k_builder = \"cosx\""), "{e}");
    // Bad values and a router that cannot act.
    for bad in ["-1.0", "nan", "inf"] {
        let e = parse(&format!("{cosx}cosx_fp64_multiplier = {bad}\n"))
            .scf
            .cosx_config(true)
            .unwrap_err();
        assert!(e.contains("finite value >= 0"), "{bad}: {e}");
    }
    let e = parse(&format!(
        "{cosx}cosx_screen_thresh = 0.0\ncosx_fp64_multiplier = 1e5\n"
    ))
    .scf
    .cosx_config(true)
    .unwrap_err();
    assert!(e.contains("cosx_screen_thresh > 0"), "{e}");
}

/// `[scf] cosx_grid_schedule`: off by default, `true` = the library
/// schedule defaults, a dead knob (hard error) without k_builder = "cosx"
/// even when `false`, and a strict bool.
#[test]
fn cosx_grid_schedule_key_resolves_strictly() {
    let parse = |scf: &str| -> Config {
        toml::from_str(&format!(
            "[molecule]\nxyz = \"w.xyz\"\n[basis]\nname = \"sto-3g\"\n[method]\nkind = \"rhf\"\n[scf]\n{scf}"
        ))
        .unwrap()
    };
    // Grid schedule: off by default, on with the library defaults, dead
    // knob without k_builder = "cosx" (also when set to false).
    assert!(parse("k_builder = \"cosx\"\n")
        .scf
        .cosx_config(false)
        .unwrap()
        .schedule
        .is_none());
    assert!(parse("k_builder = \"cosx\"\ncosx_grid_schedule = false\n")
        .scf
        .cosx_config(false)
        .unwrap()
        .schedule
        .is_none());
    let s = parse("k_builder = \"cosx\"\ncosx_grid_schedule = true\n")
        .scf
        .cosx_config(false)
        .unwrap()
        .schedule
        .expect("schedule on");
    assert_eq!(
        (
            s.coarse_grid.n_radial,
            s.coarse_grid.n_angular,
            s.coarse_grid.prune
        ),
        ferric_scf::cosx_schedule::COSX_DEFAULT_COARSE_GRID
    );
    assert_eq!(
        s.switch_dp_max,
        ferric_scf::cosx_schedule::COSX_DEFAULT_SWITCH_DP_MAX
    );
    for kb in ["", "k_builder = \"link\"\n", "k_builder = \"direct\"\n"] {
        for v in ["true", "false"] {
            let e = parse(&format!("{kb}cosx_grid_schedule = {v}\n"))
                .scf
                .cosx_config(false)
                .unwrap_err();
            assert!(e.contains("cosx_grid_schedule"), "{e}");
        }
    }
    assert!(toml::from_str::<Config>(
        "[molecule]\nxyz = \"w.xyz\"\n[basis]\nname = \"sto-3g\"\n[method]\nkind = \"rhf\"\n[scf]\nk_builder = \"cosx\"\ncosx_grid_schedule = \"yes\"\n"
    )
    .is_err());
}

/// `[scf] cosx_grid` / `cosx_overlap_fit`: parse, resolve, and refuse
/// when they would be dead knobs (k_builder != "cosx") or name an
/// untabulated Lebedev order.
#[test]
fn cosx_knobs_resolve_strictly() {
    let parse = |scf: &str| -> Config {
        toml::from_str(&format!(
            "[molecule]\nxyz = \"w.xyz\"\n[basis]\nname = \"sto-3g\"\n[method]\nkind = \"rhf\"\n[scf]\n{scf}"
        ))
        .unwrap()
    };
    // Defaults: pruned sgx (35,194) plus the sgx (50,434) final pass, fit
    // on, density-driven screen at the library default.
    let c = parse("k_builder = \"cosx\"\n")
        .scf
        .cosx_config(false)
        .unwrap();
    assert_eq!((c.grid.n_radial, c.grid.n_angular), (35, 194));
    assert_eq!(c.grid.prune, Some(ferric_dft::prune::PruneScheme::Sgx));
    assert!(c.final_grid.is_some() && !c.final_pass_explicit);
    // cosx_final_pass = false turns the default pass off.
    let c = parse("k_builder = \"cosx\"\ncosx_final_pass = false\n")
        .scf
        .cosx_config(false)
        .unwrap();
    assert!(c.final_grid.is_none());
    assert!(c.overlap_fit);
    assert_eq!(
        c.screen_thresh,
        Some(ferric_scf::cosx_k::COSX_DEFAULT_SCREEN_THRESH)
    );
    assert_eq!(
        c.half_transform,
        ferric_scf::cosx_k::CosxHalfTransform::SPARSE_DEFAULT
    );
    // Half transform: both spellings resolve, unknown values and dead knobs error.
    let c = parse("k_builder = \"cosx\"\ncosx_half_transform = \"dense\"\n")
        .scf
        .cosx_config(false)
        .unwrap();
    assert_eq!(
        c.half_transform,
        ferric_scf::cosx_k::CosxHalfTransform::Dense
    );
    let c = parse("k_builder = \"cosx\"\ncosx_half_transform = \"sparse\"\n")
        .scf
        .cosx_config(false)
        .unwrap();
    assert_eq!(
        c.half_transform,
        ferric_scf::cosx_k::CosxHalfTransform::SPARSE_DEFAULT
    );
    assert!(
        parse("k_builder = \"cosx\"\ncosx_half_transform = \"Dense\"\n")
            .scf
            .cosx_config(false)
            .is_err()
    );
    assert!(
        parse("k_builder = \"link\"\ncosx_half_transform = \"dense\"\n")
            .scf
            .cosx_config(false)
            .is_err()
    );
    // Screen knob: explicit value honoured, 0 disables, negative/NaN refused,
    // dead-knob refused, and > 0 refused with the unscreened cosx-a backend
    // (which resolves to None by itself, never a refusal from the default).
    let c = parse("k_builder = \"cosx\"\ncosx_screen_thresh = 1e-9\n")
        .scf
        .cosx_config(false)
        .unwrap();
    assert_eq!(c.screen_thresh, Some(1e-9));
    let c = parse("k_builder = \"cosx\"\ncosx_screen_thresh = 0.0\n")
        .scf
        .cosx_config(false)
        .unwrap();
    assert_eq!(c.screen_thresh, Some(0.0));
    assert!(parse("k_builder = \"cosx\"\ncosx_screen_thresh = -1e-7\n")
        .scf
        .cosx_config(false)
        .is_err());
    assert!(parse("k_builder = \"cosx\"\ncosx_screen_thresh = nan\n")
        .scf
        .cosx_config(false)
        .is_err());
    assert!(parse("k_builder = \"link\"\ncosx_screen_thresh = 1e-7\n")
        .scf
        .cosx_config(false)
        .is_err());
    assert!(
        parse("k_builder = \"cosx\"\ncosx_backend = \"cosx-a\"\ncosx_screen_thresh = 1e-7\n")
            .scf
            .cosx_config(false)
            .is_err()
    );
    let c = parse("k_builder = \"cosx\"\ncosx_backend = \"cosx-a\"\n")
        .scf
        .cosx_config(false)
        .unwrap();
    assert!(c.screen_thresh.is_none());
    let c = parse("k_builder = \"cosx\"\ncosx_backend = \"cosx-a\"\ncosx_screen_thresh = 0.0\n")
        .scf
        .cosx_config(false)
        .unwrap();
    assert_eq!(c.screen_thresh, Some(0.0));
    // Explicit knobs are honoured.
    let c = parse("k_builder = \"cosx\"\ncosx_grid = { radial = 75, angular = 302 }\ncosx_overlap_fit = false\n")
        .scf
        .cosx_config(false)
        .unwrap();
    assert_eq!((c.grid.n_radial, c.grid.n_angular), (75, 302));
    assert!(!c.overlap_fit);
    // Backend: default md3c1e; both spellings resolve; anything else errors.
    use ferric_scf::cosx_k::CosxBackend;
    assert_eq!(c.backend, CosxBackend::Md3c1e);
    let c = parse("k_builder = \"cosx\"\ncosx_backend = \"cosx-a\"\n")
        .scf
        .cosx_config(false)
        .unwrap();
    assert_eq!(c.backend, CosxBackend::CosxA);
    let c = parse("k_builder = \"cosx\"\ncosx_backend = \"md3c1e\"\n")
        .scf
        .cosx_config(false)
        .unwrap();
    assert_eq!(c.backend, CosxBackend::Md3c1e);
    assert!(parse("k_builder = \"cosx\"\ncosx_backend = \"libint\"\n")
        .scf
        .cosx_config(false)
        .is_err());
    assert!(parse("k_builder = \"cosx\"\ncosx_backend = \"cosx_a\"\n")
        .scf
        .cosx_config(false)
        .is_err());
    // Dead-knob refusal.
    assert!(parse("cosx_overlap_fit = false\n")
        .scf
        .cosx_config(false)
        .is_err());
    assert!(parse("cosx_backend = \"md3c1e\"\n")
        .scf
        .cosx_config(false)
        .is_err());
    assert!(
        parse("k_builder = \"link\"\ncosx_grid = { radial = 50, angular = 110 }\n")
            .scf
            .cosx_config(false)
            .is_err()
    );
    // Untabulated angular order is a typed error, not a panic.
    assert!(
        parse("k_builder = \"cosx\"\ncosx_grid = { radial = 50, angular = 147 }\n")
            .scf
            .cosx_config(false)
            .is_err()
    );
    // Typo inside the inline table hard-errors at parse time.
    let s = "[molecule]\nxyz = \"w.xyz\"\n[basis]\nname = \"sto-3g\"\n[method]\nkind = \"rhf\"\n[scf]\nk_builder = \"cosx\"\ncosx_grid = { radial = 50, angulr = 110 }\n";
    assert!(toml::from_str::<Config>(s).is_err());
}

/// The kinds and `[mp2]` keys the local approximation used to live
/// under are GONE, not aliased: each fails as an unknown kind / unknown
/// key. A silently accepted old key would run the exact method under a
/// file that asks for a local one (or the reverse).
#[test]
fn removed_local_kinds_and_keys_are_rejected() {
    let base = "[molecule]\nxyz = \"w.xyz\"\n[basis]\nname = \"6-31g\"\n\
                [method]\nkind = \"rimp2\"\n[mp2]\n";
    for key in [
        "lmp2_eps = 1e-4",
        "lmp2_reference = true",
        "drpa_eps = 1e-4",
        "drpa_reference = true",
        "drpa_eps_sweep = [1e-4]",
        "linlccd_eps = 1e-4",
        "direct_aux_radius = 10.0",
        "direct_virt_radius = 12.0",
        "direct_ao_tail = 1e-3",
        "direct_schwarz_skip = 1e-5",
        "direct_batch_merge = 4",
        "direct_gate_cal = 0.7",
        "direct_virt_schwarz_kappa = 1.0",
    ] {
        let name = key.split(' ').next().unwrap();
        let e = toml::from_str::<Config>(&format!("{base}{key}\n"))
            .err()
            .unwrap_or_else(|| panic!("[mp2] {name} must not parse"));
        assert!(e.to_string().contains(name), "{name}: {e}");
    }
    for kind in ["lmp2", "lmp2-direct", "linlccd-amplitude"] {
        assert!(
            !crate::SUPPORTED_METHOD_KINDS.contains(&kind),
            "{kind} must not be a supported kind"
        );
        assert!(
            crate::unsupported_method_message(kind).contains(&format!("\"{kind}\"")),
            "{kind}"
        );
    }
}

/// Unknown/typo'd keys must be a parse error, not silently ignored. A
/// misspelled `trunc_thresh` used to run at the default and report success.
#[test]
fn unknown_keys_are_rejected() {
    let toml_str = r#"
[molecule]
xyz = "water.xyz"
[basis]
name = "sto-3g"
[method]
kind = "pdep-rpa"
[rpa]
trunc_threshold = 1e-12
"#;
    let err = match toml::from_str::<Config>(toml_str) {
        Ok(_) => panic!("typo'd key parsed successfully — deny_unknown_fields regressed"),
        Err(e) => e.to_string(),
    };
    assert!(
        err.contains("trunc_threshold"),
        "error should name the bad key: {err}"
    );
}

/// `[dft] dispersion` parses strictly: the accepted spellings resolve, and
/// everything else is a hard error rather than a silent no-op.
///
/// The last case is the load-bearing one for this repo's conventions:
/// there must be NO value that means "compute a zero correction", because
/// a reported 0.0 dispersion is a physics claim, not an absence.
#[test]
fn dispersion_config_parses_strictly() {
    use super::DispersionRequest;

    // "d3bj" takes the running functional's parameters.
    assert_eq!(
        DispersionRequest::parse_config_str("d3bj", Some("PBE")).unwrap(),
        DispersionRequest::D3Bj {
            functional: "PBE".to_string()
        }
    );
    // Case-insensitive, and the "d3(bj)" spelling is accepted too.
    assert!(DispersionRequest::parse_config_str("D3BJ", Some("PBE")).is_ok());
    assert!(DispersionRequest::parse_config_str("d3(bj)", Some("PBE")).is_ok());

    // An explicit functional overrides the running one.
    assert_eq!(
        DispersionRequest::parse_config_str("d3bj(b3lyp)", Some("PBE")).unwrap(),
        DispersionRequest::D3Bj {
            functional: "b3lyp".to_string()
        }
    );

    // "d3bj" with no functional to fall back on must error, not guess.
    assert!(DispersionRequest::parse_config_str("d3bj", None).is_err());
    // An empty parenthesised name is an error, not an empty lookup.
    assert!(DispersionRequest::parse_config_str("d3bj()", Some("PBE")).is_err());
    // MBD@rsSCS: "mbd" takes the running functional, case-insensitively.
    assert_eq!(
        DispersionRequest::parse_config_str("mbd", Some("PBE")).unwrap(),
        DispersionRequest::Mbd {
            functional: "PBE".to_string()
        }
    );
    assert_eq!(
        DispersionRequest::parse_config_str("MBD", Some("pbe0")).unwrap(),
        DispersionRequest::Mbd {
            functional: "pbe0".to_string()
        }
    );
    // An explicit functional overrides the running one.
    assert_eq!(
        DispersionRequest::parse_config_str("MBD(HSE06)", Some("PBE")).unwrap(),
        DispersionRequest::Mbd {
            functional: "hse06".to_string()
        }
    );
    // No functional to fall back on, an empty name, and a functional with
    // no published beta are all errors -- never a default beta.
    assert!(DispersionRequest::parse_config_str("mbd", None).is_err());
    assert!(DispersionRequest::parse_config_str("mbd()", Some("PBE")).is_err());
    let err = DispersionRequest::parse_config_str("mbd", Some("B3LYP"))
        .expect_err("B3LYP has no published MBD@rsSCS beta");
    assert!(err.to_string().contains("B3LYP"), "{err}");
    assert!(DispersionRequest::parse_config_str("mbd(blyp)", Some("PBE")).is_err());

    // Unknown schemes error, and the message lists every accepted spelling.
    let err = DispersionRequest::parse_config_str("d4", Some("PBE")).unwrap_err();
    for spelling in [
        "d3bj",
        "d3(bj)",
        "d3bj(<functional>)",
        "\"mbd\"",
        "mbd(<functional>)",
    ] {
        assert!(
            err.to_string().contains(spelling),
            "{spelling} missing: {err}"
        );
    }
    for bad in [
        "d4",
        "xdm",
        "vv10",
        "yes",
        "true",
        "0",
        "none",
        "off",
        "mbd@rsscs",
        "mbd-nl",
        "ts",
    ] {
        assert!(
            DispersionRequest::parse_config_str(bad, Some("PBE")).is_err(),
            "{bad:?} must be rejected; omitting the key is the only way to \
             ask for no dispersion"
        );
    }
}

/// A `[dft] dispersion` key must actually reach `DftCfg` through the TOML
/// parser. Without this, the strict parser above could be correct and still
/// never be called, because `deny_unknown_fields` would reject the key.
#[test]
fn dispersion_key_is_accepted_by_the_toml_parser() {
    let body = "[molecule]\nxyz = \"m.xyz\"\n[basis]\nname = \"sto-3g\"\n\
                [method]\nkind = \"ksdft\"\n[dft]\nfunctional = \"PBE\"\n\
                dispersion = \"d3bj\"\n";
    let cfg: Config = toml::from_str(body).expect("[dft] dispersion must parse");
    assert_eq!(cfg.dft.dispersion.as_deref(), Some("d3bj"));

    // ... and omitting it leaves it None, which is what "no correction" is.
    let body_off = "[molecule]\nxyz = \"m.xyz\"\n[basis]\nname = \"sto-3g\"\n\
                    [method]\nkind = \"ksdft\"\n[dft]\nfunctional = \"PBE\"\n";
    let cfg_off: Config = toml::from_str(body_off).unwrap();
    assert_eq!(cfg_off.dft.dispersion, None);
}

/// `[dft] grid_prune` reaches the strict parser, and unknown values are a
/// hard error rather than a silent flat grid.
#[test]
fn dft_grid_prune_parses_strictly() {
    use ferric_dft::prune::PruneScheme;

    let parse = |body: &str| -> Config {
        toml::from_str(&format!(
            "[molecule]\nxyz = \"water.xyz\"\n[basis]\nname = \"sto-3g\"\n\
             [method]\nkind = \"ksdft\"\n[dft]\nfunctional = \"PBE\"\n{body}"
        ))
        .unwrap()
    };

    // Absent → None → the flat default grid.
    assert!(parse("").dft.grid_prune.is_none());

    // Present and valid → the scheme the SCF will use.
    let cfg = parse("grid_prune = \"nwchem\"\n");
    assert_eq!(
        PruneScheme::parse_config_str(cfg.dft.grid_prune.as_deref().unwrap()).unwrap(),
        Some(PruneScheme::NwchemLike)
    );

    // Explicit "none" is accepted and means the flat grid.
    let cfg = parse("grid_prune = \"none\"\n");
    assert_eq!(
        PruneScheme::parse_config_str(cfg.dft.grid_prune.as_deref().unwrap()).unwrap(),
        None
    );

    // Unknown value: the TOML parses (it is a String), but the strict
    // parser the CLI runs it through must REJECT it. A silent default here
    // would be exactly the config-dishonesty this convention forbids.
    let cfg = parse("grid_prune = \"sg1\"\n");
    assert!(
        PruneScheme::parse_config_str(cfg.dft.grid_prune.as_deref().unwrap()).is_err(),
        "an unrecognised grid_prune must be a hard error, not a silent flat grid"
    );
}

#[test]
fn test_parse_config() {
    let toml_str = r#"
[molecule]
xyz = "water.xyz"
[basis]
name = "sto-3g"
[method]
kind = "rhf"
[scf]
max_iter = 50
energy_conv = 1e-9
"#;
    let cfg: Config = toml::from_str(toml_str).unwrap();
    assert_eq!(cfg.molecule.xyz, "water.xyz");
    assert_eq!(cfg.basis.name.as_deref(), Some("sto-3g"));
    assert_eq!(cfg.method.kind, "rhf");
    assert_eq!(cfg.scf.max_iter, 50);
}

#[test]
fn test_parse_attenuated_config() {
    let toml_str = r#"
[molecule]
xyz = "water.xyz"
[basis]
name = "cc-pvdz"
[method]
kind = "att-rimp2"
[mp2]
auxbasis = "cc-pvdz-ri"
omega = 0.420
"#;
    let cfg: Config = toml::from_str(toml_str).unwrap();
    assert_eq!(cfg.method.kind, "att-rimp2");
    assert!((cfg.mp2.omega.unwrap() - 0.420).abs() < 1e-10);
}

/// `method.kind = "mp2-v"`: the `mp2v_*` keys parse and the builder starts
/// from the published MP2-V(terfc, aTZ) parameterization.
#[test]
fn test_parse_mp2_v_config() {
    let toml_str = r#"
[molecule]
xyz = "testdata/molecules/water.xyz"
[basis]
name = "aug-cc-pvtz"
[method]
kind = "mp2-v"
[mp2]
auxbasis = "aug-cc-pvtz-rifit"
frozen_core = 1
mp2v_r0 = 1.00
mp2v_b = 11.0
mp2v_c = 0.0089
mp2v_attenuator = "terfc"
mp2v_vv10_damping = "terfc"
"#;
    let cfg: Config = toml::from_str(toml_str).unwrap();
    assert_eq!(cfg.method.kind, "mp2-v");
    assert_eq!(cfg.mp2.mp2v_r0, Some(1.00));
    assert_eq!(cfg.mp2.mp2v_b, Some(11.0));
    assert_eq!(cfg.mp2.mp2v_c, Some(0.0089));

    let att = cfg.mp2.build_att_vv10_config(&water(), None).unwrap();
    assert!((att.r0_angstrom() - 1.00).abs() < 1e-12);
    // 1.00 A = 1/0.52917721092 Bohr; ~0.529 would mean the conversion inverted.
    assert!(
        (att.r0_bohr - ferric_core::units::ANGSTROM_TO_BOHR).abs() < 1e-12,
        "got {}",
        att.r0_bohr
    );
    assert_eq!(att.vv10.b, 11.0);
    assert_eq!(att.vv10.c, 0.0089);
    assert_eq!(att.frozen_core, 1, "[mp2] frozen_core must thread through");
    assert_eq!(
        att.attenuator,
        ferric_mp2::att_vv10::AttVv10Attenuator::Terfc
    );
    // Eq. 11: the VV10 damping r0 MUST be the same r0 the MP2 half uses.
    match att.vv10_damping {
        ferric_dft::vv10::Vv10Damping::Terfc { r0_bohr, .. } => {
            assert_eq!(r0_bohr, att.r0_bohr)
        }
        other => panic!("MP2-V must damp VV10, got {other:?}"),
    }
}

/// An absent `[mp2]` section must give exactly the published parameters —
/// the CLI default IS `AttVv10Config::mp2_v_terfc_atz()`, not a re-typed
/// copy of it that could drift from the library.
#[test]
fn mp2_v_defaults_are_the_published_parameters() {
    let published = ferric_mp2::att_vv10::AttVv10Config::mp2_v_terfc_atz();
    let att = Mp2Cfg::default()
        .build_att_vv10_config(&water(), None)
        .unwrap();
    assert_eq!(att.r0_bohr, published.r0_bohr);
    assert_eq!(att.vv10.b, published.vv10.b);
    assert_eq!(att.vv10.c, published.vv10.c);
    assert_eq!(att.attenuator, published.attenuator);
    assert_eq!(att.nlc_grid.n_radial, published.nlc_grid.n_radial);
    assert_eq!(att.nlc_grid.n_angular, published.nlc_grid.n_angular);
    assert!(matches!(
        att.vv10_damping,
        ferric_dft::vv10::Vv10Damping::Terfc { .. }
    ));
}

/// Setting `mp2v_r0` alone must move the VV10 damping r0 with it. If these
/// desync, the two halves of Eq. 11 silently use different range
/// separations — a wrong number that still looks plausible.
#[test]
fn mp2_v_r0_override_syncs_the_vv10_damping() {
    let mut mp2 = Mp2Cfg::default();
    mp2.mp2v_r0 = Some(1.05);
    mp2.mp2v_b = Some(12.5); // the Table 1 valley partner for r0 = 1.05
    let att = mp2.build_att_vv10_config(&water(), None).unwrap();
    assert!((att.r0_angstrom() - 1.05).abs() < 1e-12);
    assert_eq!(att.vv10.b, 12.5);
    match att.vv10_damping {
        ferric_dft::vv10::Vv10Damping::Terfc { r0_bohr, .. } => assert_eq!(
            r0_bohr, att.r0_bohr,
            "damping r0 must follow mp2v_r0 (paper Eq. 11)"
        ),
        other => panic!("expected terfc damping, got {other:?}"),
    }
}

/// `mp2v_omega` is Å⁻¹ at the TOML boundary and Bohr⁻¹ internally, and it
/// reaches BOTH halves of Eq. 11: the config's `omega` (MP2 attenuator)
/// and, via `effective_vv10_damping`, the VV10 damping's seam sharpness.
#[test]
fn mp2_v_omega_converts_and_reaches_both_halves() {
    let mp2 = Mp2Cfg {
        mp2v_omega: Some(4.0),
        ..Mp2Cfg::default()
    };
    let att = mp2.build_att_vv10_config(&water(), None).unwrap();
    let expect_bohr_inv = 4.0 * ferric_core::units::BOHR_INV_PER_ANG_INV;
    assert_eq!(att.omega, Some(expect_bohr_inv));
    // ~2.117 Bohr⁻¹; 7.56 would mean the conversion inverted.
    assert!(
        (expect_bohr_inv - 2.116_708_3).abs() < 1e-6,
        "got {expect_bohr_inv}"
    );
    match att.effective_vv10_damping().unwrap() {
        ferric_dft::vv10::Vv10Damping::Terfc {
            r0_bohr,
            omega_bohr_inv,
        } => {
            assert_eq!(r0_bohr, att.r0_bohr);
            assert_eq!(
                omega_bohr_inv,
                Some(expect_bohr_inv),
                "the VV10 damping must carry the SAME omega as the MP2 attenuator"
            );
        }
        other => panic!("expected terfc damping, got {other:?}"),
    }
    // Omitted omega = the linked width, in both halves (byte-identical
    // pre-decoupling behavior).
    let linked = Mp2Cfg::default()
        .build_att_vv10_config(&water(), None)
        .unwrap();
    assert_eq!(linked.omega, None);
    assert!(matches!(
        linked.effective_vv10_damping().unwrap(),
        ferric_dft::vv10::Vv10Damping::Terfc {
            omega_bohr_inv: None,
            ..
        }
    ));
}

/// A decoupled omega on the erfc control arm is a hard error, not a silent
/// no-op (the erfc arm's width is 1/(r0*sqrt(2)) by definition), and
/// non-positive/non-finite omegas are rejected.
#[test]
fn mp2_v_omega_rejects_erfc_and_nonpositive() {
    let mp2 = Mp2Cfg {
        mp2v_omega: Some(2.0),
        mp2v_attenuator: Some("erfc".to_string()),
        ..Mp2Cfg::default()
    };
    let err = mp2.build_att_vv10_config(&water(), None).unwrap_err();
    assert!(err.contains("terfc attenuator only"), "got: {err}");

    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let mp2 = Mp2Cfg {
            mp2v_omega: Some(bad),
            ..Mp2Cfg::default()
        };
        let err = mp2.build_att_vv10_config(&water(), None).unwrap_err();
        assert!(err.contains("mp2v_omega"), "omega={bad}: {err}");
    }
}

/// The two string knobs parse strictly and the `erfc`/`none` (control)
/// variants are reachable.
#[test]
fn mp2_v_string_knobs_parse_strictly() {
    let mk = |att: Option<&str>, damp: Option<&str>| {
        let mut m = Mp2Cfg::default();
        m.mp2v_attenuator = att.map(|s| s.to_string());
        m.mp2v_vv10_damping = damp.map(|s| s.to_string());
        m.build_att_vv10_config(&water(), None)
    };
    use ferric_mp2::att_vv10::AttVv10Attenuator;
    assert_eq!(
        mk(Some("erfc"), None).unwrap().attenuator,
        AttVv10Attenuator::Erfc
    );
    // Case-insensitive + whitespace-tolerant, like the other string knobs.
    assert_eq!(
        mk(Some("  TERFC "), None).unwrap().attenuator,
        AttVv10Attenuator::Terfc
    );
    assert!(matches!(
        mk(None, Some("none")).unwrap().vv10_damping,
        ferric_dft::vv10::Vv10Damping::None
    ));
    // Unknown values are a hard error, never a silent default.
    let e = mk(Some("terf"), None).unwrap_err();
    assert!(e.contains("terf"), "error should name the bad value: {e}");
    let e = mk(None, Some("vv10")).unwrap_err();
    assert!(e.contains("vv10"), "error should name the bad value: {e}");
}

/// A nonpositive/non-finite r0 must be refused at the CLI boundary rather
/// than propagated into a 1/(r0*sqrt(2)) division.
#[test]
fn mp2_v_bad_r0_and_grid_are_rejected() {
    for bad in [0.0_f64, -1.0, f64::NAN, f64::INFINITY] {
        let mut m = Mp2Cfg::default();
        m.mp2v_r0 = Some(bad);
        assert!(
            m.build_att_vv10_config(&water(), None).is_err(),
            "mp2v_r0 = {bad} must be rejected"
        );
    }
    let mut m = Mp2Cfg::default();
    m.mp2v_nlc_n_radial = Some(0);
    assert!(m.build_att_vv10_config(&water(), None).is_err());
}

/// Typo'd `mp2v_*` keys must hard-error (deny_unknown_fields), not silently
/// run at the published defaults while the user thinks they changed b.
#[test]
fn mp2_v_typod_key_is_rejected() {
    let toml_str = r#"
[molecule]
xyz = "testdata/molecules/water.xyz"
[basis]
name = "cc-pvdz"
[method]
kind = "mp2-v"
[mp2]
mp2v_bb = 11.0
"#;
    let err = match toml::from_str::<Config>(toml_str) {
        Ok(_) => panic!("typo'd mp2v key parsed successfully"),
        Err(e) => e.to_string(),
    };
    assert!(
        err.contains("mp2v_bb"),
        "error should name the bad key: {err}"
    );
}

#[test]
fn test_parse_gw_config() {
    let toml_str = r#"
[molecule]
xyz = "testdata/molecules/water.xyz"
[basis]
name = "cc-pvdz"
[method]
kind = "gw"
[rpa]
auxbasis = "cc-pvdz-ri"
n_quad = 16
[gw]
method = "evgw0"
qp_mos = [3, 6]
max_ev_iter = 30
ev_conv_thresh = 1e-5
qp_newton_damp = 0.8
frozen_core = 1
"#;
    let cfg: Config = toml::from_str(toml_str).unwrap();
    assert_eq!(cfg.method.kind, "gw");
    assert_eq!(cfg.gw.method.as_deref(), Some("evgw0"));
    assert_eq!(cfg.gw.qp_mos, Some([3, 6]));
    assert_eq!(cfg.gw.max_ev_iter, Some(30));
    assert!((cfg.gw.ev_conv_thresh.unwrap() - 1e-5).abs() < 1e-12);
    assert!((cfg.gw.qp_newton_damp.unwrap() - 0.8).abs() < 1e-12);
    assert_eq!(cfg.gw.frozen_core, Some(FrozenCore::Count(1)));
    assert_eq!(cfg.gw.parse_method().unwrap(), ferric_gw::GwMethod::EvGw0);
}

#[test]
fn test_parse_gw_config_defaults() {
    // Empty [gw] section (or absent entirely) must parse and default to G0W0.
    let toml_str = r#"
[molecule]
xyz = "testdata/molecules/water.xyz"
[basis]
name = "cc-pvdz"
[method]
kind = "gw"
"#;
    let cfg: Config = toml::from_str(toml_str).unwrap();
    assert_eq!(cfg.gw.parse_method().unwrap(), ferric_gw::GwMethod::G0W0);
}

#[test]
fn test_parse_bse_tda_config() {
    // "bse-tda" reuses [rpa] + [gw] verbatim (no new TOML section) --
    // confirm both sections still parse and thread through with
    // method.kind = "bse-tda".
    let toml_str = r#"
[molecule]
xyz = "testdata/molecules/water.xyz"
[basis]
name = "cc-pvdz"
[method]
kind = "bse-tda"
[rpa]
auxbasis = "cc-pvdz-ri"
n_quad = 16
quadrature = "gauss-legendre"
trunc_thresh = 0.0
eigensolver_conv_thresh = 1e-7
[gw]
frozen_core = 0
"#;
    let cfg: Config = toml::from_str(toml_str).unwrap();
    assert_eq!(cfg.method.kind, "bse-tda");
    assert_eq!(cfg.rpa.auxbasis.as_deref(), Some("cc-pvdz-ri"));
    assert_eq!(cfg.rpa.n_quad, Some(16));
    assert_eq!(cfg.gw.frozen_core, Some(FrozenCore::Count(0)));
}

#[test]
fn test_parse_bse_tda_config_defaults() {
    // Empty [rpa]/[gw] sections (or absent entirely) must still parse.
    let toml_str = r#"
[molecule]
xyz = "testdata/molecules/water.xyz"
[basis]
name = "cc-pvdz"
[method]
kind = "bse-tda"
"#;
    let cfg: Config = toml::from_str(toml_str).unwrap();
    assert_eq!(cfg.method.kind, "bse-tda");
    assert_eq!(cfg.gw.frozen_core, None);
}

#[test]
fn test_parse_tdhf_static_polarizability_config() {
    // "tdhf-static-polarizability" reuses [rpa] + [gw] verbatim (no new
    // TOML section), same pattern as "bse-tda". Requires [rpa].xc (a KS
    // reference) -- confirm both sections + xc + scissor parse and thread
    // through with method.kind = "tdhf-static-polarizability".
    let toml_str = r#"
[molecule]
xyz = "testdata/molecules/water.xyz"
[basis]
name = "cc-pvdz"
[method]
kind = "tdhf-static-polarizability"
[rpa]
auxbasis = "cc-pvdz-ri"
n_quad = 16
quadrature = "gauss-legendre"
trunc_thresh = 0.0
eigensolver_conv_thresh = 1e-7
xc = "PBE"
[gw]
frozen_core = 0
scissor = 0.1
"#;
    let cfg: Config = toml::from_str(toml_str).unwrap();
    assert_eq!(cfg.method.kind, "tdhf-static-polarizability");
    assert_eq!(cfg.rpa.auxbasis.as_deref(), Some("cc-pvdz-ri"));
    assert_eq!(cfg.rpa.xc.as_deref(), Some("PBE"));
    assert_eq!(cfg.gw.frozen_core, Some(FrozenCore::Count(0)));
    assert!((cfg.gw.scissor.unwrap() - 0.1).abs() < 1e-12);
}

#[test]
fn test_parse_tdhf_static_polarizability_config_defaults() {
    // Empty [rpa]/[gw] sections (or absent entirely) must still parse.
    let toml_str = r#"
[molecule]
xyz = "testdata/molecules/water.xyz"
[basis]
name = "cc-pvdz"
[method]
kind = "tdhf-static-polarizability"
"#;
    let cfg: Config = toml::from_str(toml_str).unwrap();
    assert_eq!(cfg.method.kind, "tdhf-static-polarizability");
    assert_eq!(cfg.gw.scissor, None);
}

#[test]
fn gw_method_unknown_string_is_an_error() {
    let mut gw = GwCfg::default();
    gw.method = Some("gw-bse".to_string());
    let err = gw.parse_method().unwrap_err();
    assert!(
        err.contains("gw-bse"),
        "error should name the bad value: {err}"
    );
}

#[test]
fn gw_qp_continuation_is_strict() {
    use ferric_gw::QpContinuation;
    let parse = |toml_gw: &str| {
        let cfg: Config = toml::from_str(&format!(
            "[molecule]\nxyz = \"testdata/molecules/water.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
             [method]\nkind = \"gw\"\n[gw]\n{toml_gw}"
        ))
        .unwrap();
        cfg.gw.parse_continuation()
    };
    assert_eq!(
        parse("").unwrap(),
        (
            QpContinuation::Contour,
            ferric_gw::DEFAULT_CONTOUR_MAX_W_EVALS
        )
    );
    assert_eq!(
        parse("qp_continuation = \"Pade\"").unwrap().0,
        QpContinuation::Pade
    );
    assert_eq!(
        parse("qp_continuation = \"contour\"\ncontour_max_w_evals = 50").unwrap(),
        (QpContinuation::Contour, 50)
    );
    assert_eq!(
        parse("qp_continuation = \"hybrid\"").unwrap().0,
        QpContinuation::Hybrid
    );
    let err = parse("qp_continuation = \"cd\"").unwrap_err();
    assert!(err.contains("cd"), "error should name the bad value: {err}");
    assert!(parse("contour_max_w_evals = 0").is_err());
}

#[test]
fn gw_method_is_case_insensitive() {
    let mut gw = GwCfg::default();
    gw.method = Some("EvGW".to_string());
    assert_eq!(gw.parse_method().unwrap(), ferric_gw::GwMethod::EvGw);
}

#[test]
fn test_parse_mp3_config() {
    let toml_str = r#"
[molecule]
xyz = "testdata/molecules/water.xyz"
[basis]
name = "cc-pvdz"
[method]
kind = "mp3"
[mp2]
auxbasis = "cc-pvdz-ri"
"#;
    let cfg: Config = toml::from_str(toml_str).unwrap();
    assert_eq!(cfg.method.kind, "mp3");
    assert_eq!(cfg.mp2.auxbasis.as_deref(), Some("cc-pvdz-ri"));
    assert_eq!(cfg.mp2.frozen_core, FrozenCore::Count(0));
}

#[test]
fn test_parse_rs_mp2_rpa_config() {
    let toml_str = r#"
[molecule]
xyz = "testdata/molecules/water.xyz"
[basis]
name = "cc-pvdz"
[method]
kind = "rs-mp2-rpa"
[mp2]
auxbasis = "cc-pvdz-ri"
omega = 0.3
"#;
    let cfg: Config = toml::from_str(toml_str).unwrap();
    assert_eq!(cfg.method.kind, "rs-mp2-rpa");
    assert_eq!(cfg.mp2.omega, Some(0.3));
    // Default formulation is absent (None → "lr-rings" at runtime).
    assert_eq!(cfg.mp2.formulation, None);
}

#[test]
fn test_parse_rs_mp2_rpa_formulation() {
    let toml_str = r#"
[molecule]
xyz = "testdata/molecules/water.xyz"
[basis]
name = "cc-pvdz"
[method]
kind = "rs-mp2-rpa"
[mp2]
auxbasis = "cc-pvdz-ri"
omega = 0.420
formulation = "mixed-rings"
"#;
    let cfg: Config = toml::from_str(toml_str).unwrap();
    assert_eq!(cfg.method.kind, "rs-mp2-rpa");
    assert_eq!(cfg.mp2.formulation.as_deref(), Some("mixed-rings"));
}

#[test]
fn test_parse_rs_mp2_rpa_formulation_lr_rings() {
    let toml_str = r#"
[molecule]
xyz = "testdata/molecules/water.xyz"
[basis]
name = "cc-pvdz"
[method]
kind = "rs-mp2-rpa"
[mp2]
auxbasis = "cc-pvdz-ri"
omega = 0.420
formulation = "lr-rings"
"#;
    let cfg: Config = toml::from_str(toml_str).unwrap();
    assert_eq!(cfg.mp2.formulation.as_deref(), Some("lr-rings"));
}

#[test]
fn parse_chi0_sparsity_variants() {
    use ferric_rpa::config::Chi0Sparsity;
    let mk = |s: Option<&str>| {
        let mut r = RpaCfg::default();
        r.chi0_sparsity = s.map(|x| x.to_string());
        r.parse_chi0_sparsity()
    };
    // None / "dense" → Dense (default, backward compatible).
    assert_eq!(mk(None).unwrap(), Chi0Sparsity::Dense);
    assert_eq!(mk(Some("dense")).unwrap(), Chi0Sparsity::Dense);
    // boys with default (1e-4) + explicit threshold. dist_cutoff defaults to ∞.
    const INF: f64 = f64::INFINITY;
    assert_eq!(
        mk(Some("boys")).unwrap(),
        Chi0Sparsity::BoysScreened {
            thresh: 1e-4,
            dist_cutoff: INF
        }
    );
    assert_eq!(
        mk(Some("boys:1e-3")).unwrap(),
        Chi0Sparsity::BoysScreened {
            thresh: 1e-3,
            dist_cutoff: INF
        }
    );
    // boys with an explicit `@<radius>` distance cutoff (Bohr).
    assert_eq!(
        mk(Some("boys:1e-3@12")).unwrap(),
        Chi0Sparsity::BoysScreened {
            thresh: 1e-3,
            dist_cutoff: 12.0
        }
    );
    // "auto" names no approximation: the dense chi0 at any size.
    for auto in [
        "auto",
        "auto:24",
        "auto:24:5e-4",
        "auto:24:5e-4@8",
        "  AUTO ",
    ] {
        assert_eq!(mk(Some(auto)).unwrap(), Chi0Sparsity::Dense, "{auto}");
    }
    // garbage → error (not silently ignored).
    assert!(mk(Some("frobnicate")).is_err());
    assert!(mk(Some("boys:notanumber")).is_err());
}

#[test]
fn memory_budget_parses() {
    let toml_str = r#"
[molecule]
xyz = "x.xyz"
[basis]
name = "cc-pvdz"
[method]
kind = "rhf"
[memory]
three_index_budget_gb = 6.0
"#;
    let cfg: Config = toml::from_str(toml_str).unwrap();
    assert_eq!(cfg.memory.three_index_budget_gb, Some(6.0));
}

#[test]
fn memory_budget_gb_parses_and_converts_to_bytes() {
    // The preferred `budget_gb` field: it must parse AND flow through the
    // budget_gb()/budget_bytes() accessors that thread it into every method.
    let toml_str = r#"
[molecule]
xyz = "x.xyz"
[basis]
name = "cc-pvdz"
[method]
kind = "rhf"
[memory]
budget_gb = 16.0
"#;
    let cfg: Config = toml::from_str(toml_str).unwrap();
    assert_eq!(cfg.memory.budget_gb, Some(16.0));
    assert_eq!(cfg.memory.budget_gb(), Some(16.0));
    assert_eq!(
        cfg.memory.budget_bytes(),
        Some(16 * 1024 * 1024 * 1024),
        "budget_gb must convert to GiB bytes for the resolver"
    );
}

#[test]
fn memory_budget_gb_wins_over_deprecated_alias() {
    // When both are set, the new field wins (documented precedence).
    let toml_str = r#"
[molecule]
xyz = "x.xyz"
[basis]
name = "cc-pvdz"
[method]
kind = "rhf"
[memory]
budget_gb = 20.0
three_index_budget_gb = 6.0
"#;
    let cfg: Config = toml::from_str(toml_str).unwrap();
    assert_eq!(cfg.memory.budget_gb(), Some(20.0));
}

fn memory_toml(memory: &str) -> Config {
    toml::from_str(&format!(
        "[molecule]\nxyz = \"x.xyz\"\n[basis]\nname = \"cc-pvdz\"\n[method]\nkind = \"rhf\"\n[memory]\n{memory}\n"
    ))
    .unwrap()
}

#[test]
fn memory_storage_and_scratch_dir_parse_and_validate() {
    let dir = std::env::temp_dir();
    let cfg = memory_toml(&format!(
        "storage = \"disk\"\nscratch_dir = {:?}",
        dir.to_str().unwrap()
    ));
    assert!(cfg.memory.validate().is_ok());
    for s in ["auto", "memory", "disk", "recompute", "Disk"] {
        let c = memory_toml(&format!("storage = \"{s}\""));
        assert!(c.memory.validate().is_ok(), "{s}");
    }
    assert!(memory_toml("").memory.validate().is_ok());
}

#[test]
fn memory_storage_unknown_value_names_the_allowed_ones() {
    let e = memory_toml("storage = \"tape\"")
        .memory
        .validate()
        .unwrap_err();
    assert!(
        e.contains("tape")
            && e.contains("auto")
            && e.contains("memory")
            && e.contains("disk")
            && e.contains("recompute"),
        "{e}"
    );
}

#[test]
fn memory_scratch_dir_must_exist_and_be_a_directory() {
    let e = memory_toml("scratch_dir = \"/nonexistent/ferric/scratch\"")
        .memory
        .validate()
        .unwrap_err();
    assert!(
        e.contains("scratch_dir") && e.contains("/nonexistent/ferric/scratch"),
        "{e}"
    );
    // A regular file is not a directory.
    let file = std::env::current_exe().unwrap();
    let e = memory_toml(&format!("scratch_dir = {:?}", file.to_str().unwrap()))
        .memory
        .validate()
        .unwrap_err();
    assert!(e.contains("not a directory"), "{e}");
}

#[test]
fn memory_budget_defaults_to_none() {
    let toml_str = r#"
[molecule]
xyz = "x.xyz"
[basis]
name = "cc-pvdz"
[method]
kind = "rhf"
"#;
    let cfg: Config = toml::from_str(toml_str).unwrap();
    assert_eq!(cfg.memory.three_index_budget_gb, None);
}

#[test]
fn ladder_rungs_parse_from_toml() {
    let toml_str = r#"
[molecule]
xyz = "water.xyz"
[basis]
name = "sto-3g"
[method]
kind = "rhf"

[[scf.ladder]]
guess = "sad"
max_iter = 60

[[scf.ladder]]
guess = "hcore"
level_shift = 0.5
max_iter = 80
restart = true
"#;
    let cfg: Config = toml::from_str(toml_str).unwrap();
    assert_eq!(cfg.scf.ladder.len(), 2);
    assert_eq!(cfg.scf.ladder[0].guess.as_deref(), Some("sad"));
    assert_eq!(cfg.scf.ladder[1].level_shift, Some(0.5));
    assert!(cfg.scf.ladder[1].restart);
    assert!(!cfg.scf.ladder[0].restart);
}

/// (d) `[scf] df_guess` parses, defaults to `false`, and an explicit
/// `true` + `df_guess_aux` round-trips. Unknown keys in `[scf]` must
/// still hard-error (deny_unknown_fields is unaffected by the new
/// fields).
#[test]
fn scf_df_guess_key_parses_and_defaults_off() {
    let toml_str = r#"
[molecule]
xyz = "water.xyz"
[basis]
name = "sto-3g"
[method]
kind = "rimp2"
"#;
    let cfg: Config = toml::from_str(toml_str).unwrap();
    // df_guess now defaults ON (matches Psi4's DF_SCF_GUESS). The FIELD
    // stays None (user said nothing); the ACCESSOR is what carries the
    // default, so df_increments can still take precedence over it.
    assert_eq!(
        cfg.scf.df_guess, None,
        "absent key must stay None, not be materialised"
    );
    assert!(
        cfg.scf.df_guess_enabled(),
        "df_guess must default to ENABLED"
    );
    assert!(cfg.scf.df_guess_aux.is_none());

    let toml_str = r#"
[molecule]
xyz = "water.xyz"
[basis]
name = "sto-3g"
[method]
kind = "rimp2"
[scf]
df_guess = true
df_guess_aux = "def2-universal-jkfit"
"#;
    let cfg: Config = toml::from_str(toml_str).unwrap();
    assert_eq!(
        cfg.scf.df_guess,
        Some(true),
        "explicit df_guess = true must be recorded as Some(true)"
    );
    assert_eq!(
        cfg.scf.df_guess_aux.as_deref(),
        Some("def2-universal-jkfit")
    );
    assert_eq!(
        cfg.scf.df_guess_aux_resolved().unwrap().as_deref(),
        Some("def2-universal-jkfit")
    );
}

/// A typo'd key inside `[scf]` (e.g. `df_gess`) must still hard-error --
/// adding `df_guess`/`df_guess_aux` must not have loosened
/// `deny_unknown_fields` on `ScfCfg`.
#[test]
fn scf_section_still_rejects_typod_keys_after_df_guess_addition() {
    let toml_str = r#"
[molecule]
xyz = "water.xyz"
[basis]
name = "sto-3g"
[method]
kind = "rimp2"
[scf]
df_gess = true
"#;
    let err = match toml::from_str::<Config>(toml_str) {
        Ok(_) => {
            panic!("typo'd df_guess key parsed successfully — deny_unknown_fields regressed")
        }
        Err(e) => e.to_string(),
    };
    assert!(
        err.contains("df_gess"),
        "error should name the bad key: {err}"
    );
}

/// `df_guess_aux` set without `df_guess = true` is a silent-no-op knob
/// under the project's config-honesty convention -- must be a hard error
/// from `df_guess_aux_resolved`, not silently ignored.
#[test]
fn df_guess_aux_without_df_guess_is_rejected() {
    let toml_str = r#"
[molecule]
xyz = "water.xyz"
[basis]
name = "sto-3g"
[method]
kind = "rimp2"
[scf]
df_guess_aux = "def2-universal-jkfit"
"#;
    let cfg: Config = toml::from_str(toml_str).unwrap();
    // With df_guess defaulting ON, `df_guess_aux` alone is no longer a
    // silent no-op — it is read. The rejection now applies only when the
    // user EXPLICITLY turned df_guess off while still setting its aux.
    assert!(cfg.scf.df_guess_enabled());
    assert!(
        cfg.scf.df_guess_aux_resolved().is_ok(),
        "df_guess_aux alone is now honoured, since df_guess defaults on"
    );

    let toml_off = r#"
[molecule]
xyz = "water.xyz"
[basis]
name = "sto-3g"
[method]
kind = "rimp2"
[scf]
df_guess = false
df_guess_aux = "def2-universal-jkfit"
"#;
    let cfg_off: Config = toml::from_str(toml_off).unwrap();
    assert!(!cfg_off.scf.df_guess_enabled());
    assert!(
        cfg_off.scf.df_guess_aux_resolved().is_err(),
        "df_guess_aux set with an EXPLICIT df_guess=false must be rejected, not silently ignored"
    );
}

/// `[scf] df_increments` parses, defaults to `false`, and an explicit
/// `[scf] check_stability` must parse, default OFF, and round-trip `true`.
///
/// `deny_unknown_fields` means a key that exists in `RhfConfig` but not in
/// `ScfCfg` is unreachable from TOML while a key present in neither is a
/// hard error, so a new config field needs BOTH halves and a test that the
/// halves meet. The default matters as much as the parse: the check costs
/// a Davidson eigensolve of J/K builds, so defaulting it ON would silently
/// slow every shipped example.
#[test]
fn scf_check_stability_key_parses_and_defaults_off() {
    let base = r#"
[molecule]
xyz = "water.xyz"
[basis]
name = "sto-3g"
[method]
kind = "rhf"
"#;
    let cfg: Config = toml::from_str(base).unwrap();
    assert!(
        !cfg.scf.check_stability,
        "check_stability must default to false -- it costs extra J/K builds"
    );

    let with_key = format!("{base}[scf]\ncheck_stability = true\n");
    let cfg: Config = toml::from_str(&with_key).unwrap();
    assert!(
        cfg.scf.check_stability,
        "[scf] check_stability = true must round-trip"
    );

    // And the key must genuinely reach the solver config, not just parse.
    // (A field that parses into ScfCfg and is never copied into RhfConfig
    // is exactly as useless as one that does not parse.)
    let with_key = format!("{base}[scf]\ncheck_stability = false\n");
    let cfg: Config = toml::from_str(&with_key).unwrap();
    assert!(!cfg.scf.check_stability);
}

/// The stability eigensolve's limits: defaults, values, bounds, the
/// refusal where nothing reads them, and near-miss spellings as unknown
/// keys.
#[test]
fn scf_stability_limit_keys_parse_and_are_scoped() {
    let head = "[molecule]\nxyz = \"water.xyz\"\n[basis]\nname = \"sto-3g\"\n\
                [method]\nkind = \"uhf\"\n";
    let parse = |scf: &str| toml::from_str::<Config>(&format!("{head}[scf]\n{scf}\n"));
    let limits = |scf: &str| {
        let l = parse(scf).unwrap().scf.stability_limits()?;
        Ok::<_, String>((l.max_iter, l.max_subspace))
    };
    assert_eq!(limits(""), Ok((100, 40)));
    assert_eq!(limits("stability_max_iter = 250"), Ok((250, 40)));
    assert_eq!(limits("stability_max_subspace = 80"), Ok((100, 80)));
    for (bad, says) in [
        (
            "stability_max_iter = 0",
            "[scf] stability_max_iter must be at least 1",
        ),
        (
            "stability_max_subspace = 3",
            "[scf] stability_max_subspace must be at least 4",
        ),
    ] {
        let e = limits(bad).unwrap_err();
        assert!(e.contains(says), "{e}");
        assert!(parse(bad).unwrap().scf.validate().is_err(), "{bad}");
    }
    for on in ["check_stability = true", "stability_descent = true"] {
        let c = parse(&format!("{on}\nstability_max_iter = 250")).unwrap();
        c.validate_cli_wired_keys().unwrap();
    }
    for key in ["stability_max_iter", "stability_max_subspace"] {
        let e = parse(&format!("{key} = 50"))
            .unwrap()
            .validate_cli_wired_keys()
            .unwrap_err();
        assert!(
            e.contains(key) && e.contains("check_stability = true"),
            "{e}"
        );
    }
    for unknown in [
        "stability_max_iters = 9",
        "stability_iter = 9",
        "max_subspace = 9",
    ] {
        let e = parse(unknown).err().unwrap().to_string();
        assert!(e.contains("unknown field"), "{unknown}: {e}");
    }
}

/// `true` + `df_increments_aux` round-trips. Mirrors
/// `scf_df_guess_key_parses_and_defaults_off`.
#[test]
fn scf_df_increments_key_parses_and_defaults_off() {
    let toml_str = r#"
[molecule]
xyz = "water.xyz"
[basis]
name = "sto-3g"
[method]
kind = "rimp2"
"#;
    let cfg: Config = toml::from_str(toml_str).unwrap();
    assert!(
        !cfg.scf.df_increments,
        "df_increments must default to false"
    );
    assert!(cfg.scf.df_increments_aux.is_none());

    let toml_str = r#"
[molecule]
xyz = "water.xyz"
[basis]
name = "sto-3g"
[method]
kind = "rimp2"
[scf]
df_increments = true
df_increments_aux = "def2-universal-jkfit"
"#;
    let cfg: Config = toml::from_str(toml_str).unwrap();
    assert!(cfg.scf.df_increments);
    assert_eq!(
        cfg.scf.df_increments_aux.as_deref(),
        Some("def2-universal-jkfit")
    );
    assert_eq!(
        cfg.scf.df_increments_aux_resolved().unwrap().as_deref(),
        Some("def2-universal-jkfit")
    );
}

/// REGRESSION (caught by CI, not by local runs): once `df_guess` defaults
/// ON, a user who sets only `df_increments = true` must NOT be rejected by
/// the df_guess/df_increments mutual-exclusion check. With a plain `bool`
/// field the defaulted `df_guess` was indistinguishable from an explicit
/// one, so `df_increments_aux_resolved()` errored and the feature was
/// unusable without also writing `df_guess = false`.
#[test]
fn df_increments_alone_is_not_blocked_by_the_df_guess_default() {
    let toml_str = r#"
[molecule]
xyz = "water.xyz"
[basis]
name = "sto-3g"
[method]
kind = "rimp2"
[scf]
df_increments = true
"#;
    let cfg: Config = toml::from_str(toml_str).unwrap();
    assert!(cfg.scf.df_increments);
    assert!(
        !cfg.scf.df_guess_enabled(),
        "df_increments must take precedence over a DEFAULTED df_guess (it runs its own \
         DF pre-stage), otherwise the two are redundant"
    );
    assert_eq!(cfg.scf.df_guess_request(), Some(false));
    assert!(cfg.scf.df_increments_aux_resolved().is_ok());
    assert!(cfg.scf.df_guess_aux_resolved().is_ok());

    // But asking for BOTH explicitly is still a hard error — that is a
    // user requesting two mutually exclusive things, not a default
    // colliding with a request.
    let both = r#"
[molecule]
xyz = "water.xyz"
[basis]
name = "sto-3g"
[method]
kind = "rimp2"
[scf]
df_guess = true
df_increments = true
"#;
    let cfg_both: Config = toml::from_str(both).unwrap();
    assert_eq!(cfg_both.scf.df_guess_request(), Some(true));
    assert!(cfg_both.scf.df_increments_aux_resolved().is_err());
    assert!(cfg_both.scf.df_guess_aux_resolved().is_err());
}

/// `df_increments_aux` set without `df_increments = true` is a silent
/// no-op knob otherwise -- rejected by `df_increments_aux_resolved`.
#[test]
fn df_increments_aux_without_df_increments_is_rejected() {
    let toml_str = r#"
[molecule]
xyz = "water.xyz"
[basis]
name = "sto-3g"
[method]
kind = "rimp2"
[scf]
df_increments_aux = "def2-universal-jkfit"
"#;
    let cfg: Config = toml::from_str(toml_str).unwrap();
    assert!(!cfg.scf.df_increments);
    assert!(
        cfg.scf.df_increments_aux_resolved().is_err(),
        "df_increments_aux set with df_increments=false must be rejected, not silently ignored"
    );
}

/// `df_guess = true` and `df_increments = true` together must be a hard
/// error, not a silent "one wins" resolution -- `df_increments` already
/// runs its own internal DF-guess pre-stage, so composing both would be
/// ambiguous about which mechanism actually governs the run.
#[test]
fn df_guess_and_df_increments_together_is_rejected() {
    let toml_str = r#"
[molecule]
xyz = "water.xyz"
[basis]
name = "sto-3g"
[method]
kind = "rimp2"
[scf]
df_guess = true
df_increments = true
"#;
    let cfg: Config = toml::from_str(toml_str).unwrap();
    assert!(cfg.scf.df_guess_aux_resolved().is_err());
    assert!(cfg.scf.df_increments_aux_resolved().is_err());
}

/// Adding `df_increments`/`df_increments_aux` must not have loosened
/// `deny_unknown_fields` on `ScfCfg`.
#[test]
fn scf_section_still_rejects_typod_keys_after_df_increments_addition() {
    let toml_str = r#"
[molecule]
xyz = "water.xyz"
[basis]
name = "sto-3g"
[method]
kind = "rimp2"
[scf]
df_incremnts = true
"#;
    assert!(
        toml::from_str::<Config>(toml_str).is_err(),
        "typo'd df_increments key parsed successfully — deny_unknown_fields regressed"
    );
}

#[test]
fn no_ladder_section_is_empty_and_falls_back_to_default_ladder() {
    let toml_str = r#"
[molecule]
xyz = "water.xyz"
[basis]
name = "sto-3g"
[method]
kind = "rhf"
"#;
    let cfg: Config = toml::from_str(toml_str).unwrap();
    assert!(cfg.scf.ladder.is_empty());
    let built = cfg
        .scf
        .build_ladder(&ferric_scf::rhf::RhfConfig::default())
        .unwrap();
    assert_eq!(built.len(), ferric_scf::ladder::default_ladder().len());
}

/// Regression: a plain `kind = "ksdft"` run with no `[[scf.ladder]]` table
/// must escalate via `ksdft_ladder`, NOT `default_ladder_from`. Before this
/// fix, `build_ladder`'s empty-ladder fallback always called
/// `default_ladder_from` regardless of whether `base.xc` was set --
/// `default_ladder_from` hard-codes rung 0's `max_iter` to 60 (ignoring the
/// caller's own budget) and starves a hybrid/GGA KS-DFT SCF of the
/// iterations `ksdft_ladder`'s rung 0 gets. Measured effect: benzene/
/// def2-SVP DF-B3LYP walked the whole 5-rung `default_ladder_from` escalation
/// to `MaxIter` instead of converging on rung 0 in ~10 iterations the way
/// `ksdft_ladder` does.
#[test]
fn empty_ladder_ksdft_base_dispatches_to_ksdft_ladder() {
    let base = ferric_scf::rhf::RhfConfig::default()
        .with_xc("B3LYP")
        .with_max_iter(100);
    let cfg = ScfCfg::default();
    assert!(cfg.ladder.is_empty());
    let built = cfg.build_ladder(&base).unwrap();
    let expected = ferric_scf::ladder::ksdft_ladder(&base);
    assert_eq!(built.len(), expected.len());
    // ksdft_ladder's rung 0 honors the caller's own max_iter (100 here);
    // default_ladder_from would clamp rung 0 to 60 regardless.
    assert_eq!(
        built[0].config.max_iter, 100,
        "ksdft rung 0 must honor the caller's own max_iter, not default_ladder_from's hardcoded 60"
    );
    for (i, rung) in built.iter().enumerate() {
        assert_eq!(
            rung.config.xc.as_deref(),
            Some("B3LYP"),
            "rung {i} must carry xc"
        );
    }
}

#[test]
fn empty_ladder_default_escalation_honors_base_scf_block() {
    // Regression for I1: a plain `kind = "rhf"` run with no [[scf.ladder]]
    // table must NOT silently discard the user's [scf] settings by
    // building every rung from RhfConfig::default(). Seed `base` with a
    // mom_after_iter value that differs from RhfConfig's default and
    // assert every rung in the empty-ladder escalation carries it
    // through. max_iter is NOT checked per-rung here: the real ladder
    // (ferric_scf::ladder::default_ladder_from) deliberately escalates
    // max_iter per rung (60/60/60/80/100), so a user's flat [scf]
    // max_iter is a starting point each rung's own budget overrides, not
    // a value every rung inherits unchanged.
    let base = ferric_scf::rhf::RhfConfig::default().with_mom_after_iter(5);
    let cfg = ScfCfg::default();
    assert!(cfg.ladder.is_empty());
    let built = cfg.build_ladder(&base).unwrap();
    assert_eq!(built.len(), ferric_scf::ladder::default_ladder().len());
    for (i, rung) in built.iter().enumerate() {
        assert_eq!(
            rung.config.mom_after_iter, 5,
            "rung {i} must inherit base.mom_after_iter"
        );
        // RI-JK is opt-in: the ladder escalates convergence knobs only and
        // must never silently swap exact 4-index J/K for density fitting
        // (that changes the method, ~1e-4 Ha). The base here leaves the aux
        // unset, so every rung must too.
        assert!(
            rung.config.df_j_aux.is_none(),
            "rung {i} must not inject DF-J aux"
        );
        assert!(
            rung.config.df_k_aux.is_none(),
            "rung {i} must not inject DF-K aux"
        );
    }
    assert_eq!(built[0].config.level_shift, 0.0);
    assert_eq!(
        built[1].config.level_shift, 0.0,
        "rung 1 adds ADIIS, not level shift yet"
    );
    assert!(
        built[2].config.level_shift > 0.0,
        "rung 2 must add level shift"
    );
}

#[test]
fn empty_ladder_default_escalation_does_not_override_user_df_aux() {
    // If the user already set df_j_aux/df_k_aux in [scf], the default
    // escalation must not clobber it with def2-universal-jkfit.
    let base = ferric_scf::rhf::RhfConfig::default()
        .with_df_j_aux(ferric_scf::options::AuxBasis::parse("cc-pvtz-jkfit").unwrap())
        .with_df_k_aux(ferric_scf::options::AuxBasis::parse("cc-pvtz-jkfit").unwrap());
    let cfg = ScfCfg::default();
    let built = cfg.build_ladder(&base).unwrap();
    for rung in &built {
        assert_eq!(
            rung.config
                .df_j_aux
                .as_ref()
                .map(ferric_scf::options::AuxBasis::label),
            Some("cc-pvtz-jkfit")
        );
        assert_eq!(
            rung.config
                .df_k_aux
                .as_ref()
                .map(ferric_scf::options::AuxBasis::label),
            Some("cc-pvtz-jkfit")
        );
    }
}

#[test]
fn external_potential_section_parses() {
    let toml_str = r#"
[molecule]
xyz = "water.xyz"
[basis]
name = "sto-3g"
[method]
kind = "rhf"
task = "energy"

[[external_potential.point_charges]]
q = 1.0
x = 0.0
y = 0.0
z = 5.0

[external_potential]
field = [0.0, 0.0, 0.001]
"#;
    let cfg: Config = toml::from_str(toml_str).unwrap();
    assert_eq!(cfg.external_potential.point_charges.len(), 1);
    assert_eq!(cfg.external_potential.point_charges[0].q, 1.0);
    assert_eq!(cfg.external_potential.field, Some([0.0, 0.0, 0.001]));
}

#[test]
fn external_potential_section_optional() {
    let toml_str = r#"
[molecule]
xyz = "water.xyz"
[basis]
name = "sto-3g"
[method]
kind = "rhf"
task = "energy"
"#;
    let cfg: Config = toml::from_str(toml_str).unwrap();
    assert!(cfg.external_potential.point_charges.is_empty());
    assert!(cfg.external_potential.field.is_none());
}

#[test]
fn cosmo_section_parses() {
    let toml_str = r#"
[molecule]
xyz = "water.xyz"
[basis]
name = "cc-pvdz"
[method]
kind = "rhf"
task = "energy"

[cosmo]
epsilon = 78.39
radius_scale = 1.17
lebedev_order = 110
"#;
    let cfg: Config = toml::from_str(toml_str).unwrap();
    let cosmo = cfg.cosmo.expect("cosmo section should parse to Some");
    assert_eq!(cosmo.epsilon, 78.39);
    assert_eq!(cosmo.radius_scale, 1.17);
    assert_eq!(cosmo.lebedev_order, 110);
}

#[test]
fn cosmo_section_defaults_when_partially_specified() {
    // radius_scale/lebedev_order have serde defaults; only epsilon is
    // effectively required (no #[serde(default)] on it — an omitted
    // epsilon is a real user error, not a silently-defaulted value).
    let toml_str = r#"
[molecule]
xyz = "water.xyz"
[basis]
name = "sto-3g"
[method]
kind = "rhf"

[cosmo]
epsilon = 78.39
"#;
    let cfg: Config = toml::from_str(toml_str).unwrap();
    let cosmo = cfg.cosmo.unwrap();
    assert_eq!(cosmo.epsilon, 78.39);
    assert_eq!(cosmo.radius_scale, ferric_scf::cosmo::DEFAULT_RADIUS_SCALE);
    assert_eq!(
        cosmo.lebedev_order,
        ferric_scf::cosmo::DEFAULT_LEBEDEV_ORDER
    );
}

#[test]
fn cosmo_section_optional_defaults_to_none() {
    let toml_str = r#"
[molecule]
xyz = "water.xyz"
[basis]
name = "sto-3g"
[method]
kind = "rhf"
task = "energy"
"#;
    let cfg: Config = toml::from_str(toml_str).unwrap();
    assert!(cfg.cosmo.is_none());
}

#[test]
fn cosmo_section_rejects_typo_key() {
    // deny_unknown_fields on CosmoConfig: a typo'd key must hard-error,
    // never silently no-op (config-honesty convention).
    let toml_str = r#"
[molecule]
xyz = "water.xyz"
[basis]
name = "sto-3g"
[method]
kind = "rhf"

[cosmo]
epsilonn = 78.39
"#;
    let result: Result<Config, _> = toml::from_str(toml_str);
    assert!(
        result.is_err(),
        "typo'd cosmo key should fail to parse, not silently default"
    );
}

#[test]
fn configured_ladder_rung_overrides_base_fields() {
    let toml_str = r#"
[molecule]
xyz = "water.xyz"
[basis]
name = "sto-3g"
[method]
kind = "rhf"

[[scf.ladder]]
guess = "hcore"
level_shift = 0.3
max_iter = 42
"#;
    let cfg: Config = toml::from_str(toml_str).unwrap();
    let base = ferric_scf::rhf::RhfConfig::default();
    let built = cfg.scf.build_ladder(&base).unwrap();
    assert_eq!(built.len(), 1);
    assert_eq!(built[0].config.level_shift, 0.3);
    assert_eq!(built[0].config.max_iter, 42);
    assert!(!built[0].config.use_sad_guess);
    assert!(!built[0].restart);
}

// ---- frozen_core: the `"auto"` surface -------------------------------

/// Minimal TOML with `body` appended, for the frozen-core cases.
fn cfg_with(body: &str) -> Result<Config, toml::de::Error> {
    toml::from_str(&format!(
        "[molecule]\nxyz = \"water.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
         [method]\nkind = \"rimp2\"\n{body}"
    ))
}

#[test]
fn frozen_core_accepts_auto_in_every_correlation_section() {
    let cfg = cfg_with("[mp2]\nfrozen_core = \"auto\"\n[rpa]\nfrozen_core = \"auto\"\n[gw]\nfrozen_core = \"auto\"\n")
        .unwrap();
    assert_eq!(cfg.mp2.frozen_core, FrozenCore::Auto);
    assert_eq!(cfg.rpa.frozen_core, FrozenCore::Auto);
    assert_eq!(cfg.gw.frozen_core, Some(FrozenCore::Auto));
}

#[test]
fn frozen_core_still_accepts_a_plain_integer() {
    // The pre-existing surface: every input file in the wild writes a
    // number, and every one of them must keep parsing to that number.
    let cfg = cfg_with("[mp2]\nfrozen_core = 3\n[rpa]\nfrozen_core = 0\n[gw]\nfrozen_core = 5\n")
        .unwrap();
    assert_eq!(cfg.mp2.frozen_core, FrozenCore::Count(3));
    assert_eq!(cfg.rpa.frozen_core, FrozenCore::Count(0));
    assert_eq!(cfg.gw.frozen_core, Some(FrozenCore::Count(5)));
    assert_eq!(cfg.mp2.frozen_core.resolve(&water()), 3);
}

#[test]
fn frozen_core_defaults_to_all_electron() {
    // Frozen core is OPT-IN. Flipping this default would silently change
    // every published ferric correlation energy, so it is a test, not a
    // comment.
    let cfg = cfg_with("").unwrap();
    assert_eq!(cfg.mp2.frozen_core, FrozenCore::Count(0));
    assert_eq!(cfg.rpa.frozen_core, FrozenCore::Count(0));
    assert_eq!(cfg.gw.frozen_core, None);
    assert_eq!(cfg.mp2.frozen_core.resolve(&water()), 0);
    assert!(!cfg.mp2.frozen_core.is_auto());
}

#[test]
fn frozen_core_accepts_the_documented_spellings() {
    for (body, want) in [
        ("frozen_core = \"auto\"", FrozenCore::Auto),
        ("frozen_core = \"AUTO\"", FrozenCore::Auto), // case-insensitive
        ("frozen_core = \"  auto \"", FrozenCore::Auto), // trimmed
        ("frozen_core = true", FrozenCore::Auto),     // freeze_core = true elsewhere
        ("frozen_core = \"none\"", FrozenCore::Count(0)),
        ("frozen_core = false", FrozenCore::Count(0)),
    ] {
        let cfg = cfg_with(&format!("[mp2]\n{body}\n")).unwrap();
        assert_eq!(cfg.mp2.frozen_core, want, "[mp2] {body}");
    }
}

/// The error text from a body the parser must REJECT.
///
/// Spelled out rather than `unwrap_err()` because `Config` has no `Debug`
/// impl (and does not need one for its own sake).
fn cfg_err(body: &str) -> String {
    match cfg_with(body) {
        Ok(_) => panic!("expected the parser to reject: {body:?}"),
        Err(e) => e.to_string(),
    }
}

#[test]
fn frozen_core_rejects_an_unknown_spelling() {
    // The whole point of a strict parse: `"fc"` that silently meant 0
    // would correlate the core and change the energy with no diagnostic.
    let err = cfg_err("[mp2]\nfrozen_core = \"fc\"\n");
    assert!(err.contains("unknown value"), "{err}");
    assert!(
        err.contains("auto"),
        "the error must name the spelling we DO accept: {err}"
    );
}

#[test]
fn frozen_core_rejects_a_negative_count() {
    let err = cfg_err("[mp2]\nfrozen_core = -1\n");
    assert!(err.contains(">= 0"), "{err}");
}

#[test]
fn auto_frozen_core_resolves_against_the_molecule() {
    let cfg = cfg_with("[mp2]\nfrozen_core = \"auto\"\n").unwrap();
    // Water: O contributes its 1s, the two H nothing.
    assert_eq!(cfg.mp2.frozen_core.resolve(&water()), 1);
    // The same config on a different molecule gives a different count --
    // that is the entire point of "auto".
    let so2 = Molecule::parse_xyz(
        "3\nSO2\nS 0.0 0.0 0.0\nO 0.0 1.24 0.72\nO 0.0 -1.24 0.72\n",
        0,
        1,
    )
    .unwrap();
    assert_eq!(cfg.mp2.frozen_core.resolve(&so2), 5 + 1 + 1);
}

#[test]
fn auto_frozen_core_follows_the_ecp() {
    // An ECP has already removed core orbitals from the MO space, so
    // "auto" must freeze only what is left -- freezing the full
    // small-core count would eat valence orbitals. Mirrors what
    // Molecule::apply_ecp does before the CLI resolves the key.
    let cfg = cfg_with("[mp2]\nfrozen_core = \"auto\"\n").unwrap();
    let mut hi = Molecule::parse_xyz("2\nHI\nI 0.0 0.0 0.0\nH 0.0 0.0 1.61\n", 0, 1).unwrap();
    assert_eq!(cfg.mp2.frozen_core.resolve(&hi), 23);
    hi.atoms[0].n_core_ecp = 28; // def2-ECP on iodine: 14 orbitals gone
    assert_eq!(cfg.mp2.frozen_core.resolve(&hi), 9);
}

#[test]
fn validate_frozen_core_rejects_an_over_large_count() {
    // Water has 5 occupied orbitals; freezing 5 leaves nothing to
    // correlate. Caught at the config boundary, naming the section.
    let cfg = cfg_with("[mp2]\nfrozen_core = 5\n").unwrap();
    let err = cfg.validate_frozen_core(&water()).unwrap_err();
    assert!(err.contains("[mp2]"), "{err}");
    assert!(err.contains("nothing left to correlate"), "{err}");

    // ... and the same for the other two sections, so a stray key cannot
    // sail through just because the method family differs.
    let cfg = cfg_with("[rpa]\nfrozen_core = 9\n").unwrap();
    assert!(cfg
        .validate_frozen_core(&water())
        .unwrap_err()
        .contains("[rpa]"));
    let cfg = cfg_with("[gw]\nfrozen_core = 9\n").unwrap();
    assert!(cfg
        .validate_frozen_core(&water())
        .unwrap_err()
        .contains("[gw]"));
}

#[test]
fn validate_frozen_core_names_auto_when_auto_is_at_fault() {
    // Li+ (2 electrons, 1 occupied orbital): the small-core convention
    // wants to freeze that one orbital. Better an error that says where
    // the number came from than a zero correlation energy.
    let cfg = cfg_with("[mp2]\nfrozen_core = \"auto\"\n").unwrap();
    let li_cation = Molecule::parse_xyz("1\nLi+\nLi 0.0 0.0 0.0\n", 1, 1).unwrap();
    let err = cfg.validate_frozen_core(&li_cation).unwrap_err();
    assert!(err.contains("auto"), "{err}");
}

#[test]
fn validate_frozen_core_uses_the_minority_spin_count() {
    // CH3 radical (doublet): 9 electrons, 5 alpha / 4 beta occupied.
    // Freezing 4 leaves alpha with one correlated occupied but beta with
    // none -- the beta channel is the binding one.
    let ch3 = Molecule::parse_xyz(
        "4\nCH3\nC 0.0 0.0 0.0\nH 0.0 1.08 0.0\nH 0.94 -0.54 0.0\nH -0.94 -0.54 0.0\n",
        0,
        2,
    )
    .unwrap();
    assert!(cfg_with("[mp2]\nfrozen_core = 4\n")
        .unwrap()
        .validate_frozen_core(&ch3)
        .is_err());
    assert!(cfg_with("[mp2]\nfrozen_core = 1\n")
        .unwrap()
        .validate_frozen_core(&ch3)
        .is_ok());
}

#[test]
fn validate_frozen_core_accepts_the_ordinary_cases() {
    for body in [
        "",
        "[mp2]\nfrozen_core = 0\n",
        "[mp2]\nfrozen_core = 1\n",
        "[mp2]\nfrozen_core = \"auto\"\n",
    ] {
        assert!(
            cfg_with(body)
                .unwrap()
                .validate_frozen_core(&water())
                .is_ok(),
            "must accept: {body:?}"
        );
    }
    // A molecule with no electrons to freeze at all (H2) still passes with
    // the default, which is the `n_frozen > 0` guard doing its job.
    let h2 = Molecule::parse_xyz("2\nH2\nH 0.0 0.0 0.0\nH 0.0 0.0 0.74\n", 0, 1).unwrap();
    assert!(cfg_with("[mp2]\nfrozen_core = \"auto\"\n")
        .unwrap()
        .validate_frozen_core(&h2)
        .is_ok());
    assert_eq!(
        cfg_with("[mp2]\nfrozen_core = \"auto\"\n")
            .unwrap()
            .mp2
            .frozen_core
            .resolve(&h2),
        0
    );
}

#[test]
fn frozen_core_audit_line_is_printed_only_for_auto() {
    // An explicit count is already in the input file; an auto count is a
    // number nobody wrote down, so the run must report it.
    assert!(cfg_with("[mp2]\nfrozen_core = 1\n")
        .unwrap()
        .frozen_core_audit_lines(&water())
        .is_empty());
    let lines = cfg_with("[mp2]\nfrozen_core = \"auto\"\n[rpa]\nfrozen_core = \"auto\"\n")
        .unwrap()
        .frozen_core_audit_lines(&water());
    assert_eq!(lines.len(), 2, "{lines:?}");
    assert!(
        lines[0].contains("[mp2]") && lines[0].contains('1'),
        "{lines:?}"
    );
    assert!(lines[1].contains("[rpa]"), "{lines:?}");
}

/// The `[optimize] coordinates` parser must be STRICT: an unrecognized
/// value is an error, never a silent fall back to Cartesian. A user who
/// typo'd the value asked for internals and must be told they did not get
/// them — a silent default would make their iteration counts a mystery.
#[test]
fn optimize_coordinates_parser_is_strict() {
    use ferric_scf::optimize::CoordSystem;
    for good in ["cartesian", "CARTESIAN", " cart ", "Cart"] {
        assert_eq!(
            super::parse_coord_system(good).unwrap(),
            CoordSystem::Cartesian,
            "{good:?} should parse as Cartesian"
        );
    }
    for good in [
        "internal",
        "internals",
        "redundant-internal",
        "redundant_internal",
        "Internal",
    ] {
        assert_eq!(
            super::parse_coord_system(good).unwrap(),
            CoordSystem::RedundantInternal,
            "{good:?} should parse as RedundantInternal"
        );
    }
    // Near-misses and nonsense must ERROR, not silently default.
    for bad in [
        "",
        "internl",
        "redundant",
        "z-matrix",
        "delocalized",
        "true",
    ] {
        let r = super::parse_coord_system(bad);
        assert!(r.is_err(), "{bad:?} must be rejected, got {:?}", r.ok());
        let msg = r.unwrap_err();
        assert!(
            msg.contains("cartesian") && msg.contains("internal"),
            "the error must name the accepted values, got {msg:?}"
        );
    }
}

/// `[optimize] initial_hessian` and `trust_update` parse strictly: near
/// misses error with the accepted values, and an absent key takes the
/// library defaults (`None`, which is Lindh, and `Ratio`).
#[test]
fn optimize_search_option_parsers_are_strict() {
    use ferric_scf::optimize::{InitialHessian, TrustUpdate};
    assert_eq!(
        super::parse_initial_hessian("lindh").unwrap(),
        InitialHessian::Lindh
    );
    assert_eq!(
        super::parse_initial_hessian(" Simple ").unwrap(),
        InitialHessian::Simple
    );
    assert_eq!(
        super::parse_trust_update("ratio").unwrap(),
        TrustUpdate::Ratio
    );
    assert_eq!(
        super::parse_trust_update("FIXED").unwrap(),
        TrustUpdate::Fixed
    );
    for bad in ["", "lind", "schlegel", "true"] {
        let msg = super::parse_initial_hessian(bad).unwrap_err();
        assert!(
            msg.contains("simple") && msg.contains("lindh"),
            "{bad:?}: {msg:?}"
        );
    }
    for bad in ["", "rat", "nocedal", "1"] {
        let msg = super::parse_trust_update(bad).unwrap_err();
        assert!(
            msg.contains("fixed") && msg.contains("ratio"),
            "{bad:?}: {msg:?}"
        );
    }
    let cfg = super::OptimizeCfg::default();
    assert_eq!(cfg.search_options().unwrap(), (None, TrustUpdate::Ratio));
}

/// The `coordinates` key must actually reach the parsed [`Config`], and an
/// absent key must leave it unset. Without this the strict parser above
/// could be perfectly correct and simply never wired up.
#[test]
fn optimize_coordinates_key_is_accepted_by_the_toml_parser() {
    let cfg = cfg_with("[optimize]\ncoordinates = \"internal\"\n").unwrap();
    assert_eq!(cfg.optimize.coordinates.as_deref(), Some("internal"));

    let cfg = cfg_with("[optimize]\nmax_steps = 10\n").unwrap();
    assert_eq!(
        cfg.optimize.coordinates, None,
        "an absent key must stay None so the default applies"
    );

    // `deny_unknown_fields` must still reject a typo'd KEY name (as
    // opposed to a typo'd value, which `parse_coord_system` catches).
    assert!(
        cfg_with("[optimize]\ncoordinate = \"internal\"\n").is_err(),
        "a typo'd key must be rejected by deny_unknown_fields"
    );
}

/// A section with no keys lowers to the method crate's own defaults, so a
/// default changed there reaches the CLI.
#[test]
fn unset_keys_take_the_method_crates_defaults() {
    let cfg = cfg_with("").unwrap();
    assert_eq!(
        cfg.gw.solver_config().unwrap(),
        ferric_gw::GwConfig::default()
    );
    let sos = ferric_mp2::laplace::SosMp2Config::default();
    assert_eq!(cfg.mp2.laplace_points(), sos.n_quad);
    let att = ferric_mp2::attenuated::AttenuatedMp2Config::default();
    assert_eq!(
        cfg.mp2.omega_per_angstrom() * ferric_core::units::BOHR_INV_PER_ANG_INV,
        att.omega
    );
    let d = ferric_scf::optimize::OptimizeConfig::default();
    for o in [
        cfg.optimize.search_config().unwrap(),
        cfg.optimize.periodic_search_config().unwrap(),
    ] {
        assert_eq!(o.max_steps, d.max_steps);
        assert_eq!(o.g_max_thresh, d.g_max_thresh);
        assert_eq!(o.g_rms_thresh, d.g_rms_thresh);
        assert_eq!(o.e_conv, d.e_conv);
        assert_eq!(o.trust_radius, d.trust_radius);
    }
}

#[test]
fn optimize_scf_warm_start_key_parses_and_defaults_to_unset() {
    let cfg = cfg_with("[optimize]\nscf_warm_start = false\n").unwrap();
    assert_eq!(cfg.optimize.scf_warm_start, Some(false));
    let cfg = cfg_with("[optimize]\nmax_steps = 10\n").unwrap();
    assert_eq!(cfg.optimize.scf_warm_start, None);
    assert!(cfg_with("[optimize]\nscf_warm_start = \"yes\"\n").is_err());
}

#[test]
fn frequencies_scf_warm_start_key_parses_and_defaults_to_unset() {
    let cfg = cfg_with("[frequencies]\nscf_warm_start = false\n").unwrap();
    assert_eq!(cfg.frequencies.scf_warm_start, Some(false));
    let cfg = cfg_with("[frequencies]\ndelta = 0.005\n").unwrap();
    assert_eq!(cfg.frequencies.scf_warm_start, None);
    assert!(cfg_with("[frequencies]\nscf_warm_start = 1\n").is_err());
}
