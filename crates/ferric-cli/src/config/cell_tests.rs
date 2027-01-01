use super::*;

/// `load_config` minus the file read: typed parse, then the periodic plan.
fn plan(src: &str) -> Result<Option<PeriodicPlan>, String> {
    let cfg: Config = toml::from_str(src).map_err(|e| e.to_string())?;
    let raw: toml::Value = toml::from_str(src).map_err(|e| e.to_string())?;
    periodic_plan(&cfg, &raw)
}

fn err(src: &str) -> String {
    match plan(src) {
        Ok(_) => panic!("config was accepted but must be refused:\n{src}"),
        Err(e) => e,
    }
}

fn ok(src: &str) -> PeriodicPlan {
    match plan(src) {
        Ok(Some(p)) => p,
        Ok(None) => panic!("[cell] present but no plan resolved:\n{src}"),
        Err(e) => panic!("config must be accepted, got: {e}\n{src}"),
    }
}

const LDA: &str = "[dft]\nfunctional = \"LDA\"";

/// The section `kind` cannot run without: a functional for `ksdft`.
fn required(kind: &str) -> &'static str {
    if kind == "ksdft" {
        LDA
    } else {
        ""
    }
}

/// H2 in a 4 Bohr cube, method kind and extra lines substituted.
fn h2(kind: &str, cell_extra: &str, extra: &str) -> String {
    format!(
        r#"
[molecule]
xyz = "testdata/molecules/h2.xyz"
[basis]
name = "sto-3g"
[method]
kind = "{kind}"
[cell]
unit = "bohr"
lattice = [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]]
{cell_extra}
{extra}
"#
    )
}

#[test]
fn no_cell_section_means_no_plan() {
    let src = r#"
[molecule]
xyz = "testdata/molecules/water.xyz"
[basis]
name = "sto-3g"
[method]
kind = "ccsd"
"#;
    assert!(plan(src).unwrap().is_none());
}

#[test]
fn gamma_rhf_defaults_mirror_the_python_bindings() {
    let p = ok(&h2("rhf", "", ""));
    assert_eq!(p.route, PeriodicRoute::Rhf);
    assert!(p.kmesh.is_none());
    assert_eq!(p.exxdiv, ferric_pbc::ExxDiv::Ewald);
    assert!(matches!(p.jk, PeriodicJk::Dense { .. }));
    assert_eq!(p.lattice_bohr[0][0], 4.0);
    assert_eq!((p.max_iter, p.density_conv), (200, 1e-10));
}

#[test]
fn angstrom_is_the_default_unit() {
    let src = h2("rhf", "", "").replace("unit = \"bohr\"\n", "");
    let p = ok(&src);
    assert!((p.lattice_bohr[1][1] - 4.0 * ANGSTROM_TO_BOHR).abs() < 1e-12);
    assert!(!p.unit_bohr);
}

#[test]
fn bad_unit_errors() {
    let e = err(&h2("rhf", "", "").replace("\"bohr\"", "\"nm\""));
    assert!(e.contains("unit"), "{e}");
}

#[test]
fn kmesh_rhf_resolves_the_mesh() {
    let p = ok(&h2("rhf", "kmesh = [2, 2, 2]", ""));
    let (n, c) = p.kmesh.expect("kmesh");
    assert_eq!(n, [2, 2, 2]);
    assert_eq!(c, ferric_pbc::MeshCentring::Gamma);
    assert_eq!(p.energy_conv, 1e-12);
}

#[test]
fn unknown_cell_key_errors() {
    let e = err(&h2("rhf", "exxdivv = \"ewald\"", ""));
    assert!(e.contains("exxdivv"), "{e}");
}

#[test]
fn lattice_must_be_three_by_three() {
    let src = h2("rhf", "", "").replace(
        "lattice = [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]]",
        "lattice = [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0]]",
    );
    err(&src);
}

#[test]
fn bad_exxdiv_errors() {
    let e = err(&h2("rhf", "exxdiv = \"madelung\"", ""));
    assert!(e.contains("exxdiv"), "{e}");
    assert_eq!(
        ok(&h2("rhf", "exxdiv = \"none\"", "")).exxdiv,
        ferric_pbc::ExxDiv::None
    );
}

/// (kind, extra TOML, triplet?, fragments the refusal must contain).
/// The open-shell routes take SCAN / r2SCAN / TPSS only.
type KmeshRefusal = (&'static str, &'static str, bool, &'static [&'static str]);
const PBE: &str = "[dft]\nfunctional = \"PBE\"";
const SCAN: &str = "[dft]\nfunctional = \"SCAN\"";
const SCAN0: &str = "[dft]\nfunctional = \"SCAN0\"";
const HSE: &str = "[dft]\nfunctional = \"HSE06\"";
const TPSS: &str = "[dft]\nfunctional = \"TPSS\"";
const RAW_TPSS: &str = "[dft]\nfunctional = \"MGGA_X_TPSS\"";
const KMESH_REFUSALS: &[KmeshRefusal] = &[
    // Other meta-GGAs stay refused on the UKS route.
    (
        "uhf",
        "[dft]\nfunctional = \"MGGA_X_TPSS\"",
        false,
        &["kmesh", "meta-GGA", "SCAN / r2SCAN / TPSS"],
    ),
];

/// Error text for a k-mesh run of `kind` with `extra` TOML.
fn kmesh_refusal(kind: &str, extra: &str, triplet: bool) -> String {
    let src = h2(kind, "kmesh = [2, 2, 2]", extra);
    let mol = "[molecule]\n";
    err(&match triplet {
        true => src.replace(mol, &format!("{mol}multiplicity = 3\n")),
        false => src,
    })
}

#[test]
fn kmesh_with_an_unsupported_method_errors() {
    for &(kind, extra, triplet, frags) in KMESH_REFUSALS {
        let e = kmesh_refusal(kind, extra, triplet);
        for f in frags {
            assert!(e.contains(f), "{kind} {extra:?} missing {f:?}: {e}");
        }
    }
}

#[test]
fn kmesh_open_shell_routes_and_meta_gga_resolve() {
    for (kind, extra, triplet, route) in [
        ("rohf", "", false, PeriodicRoute::Rohf),
        ("uhf", PBE, false, PeriodicRoute::Uks),
        ("rohf", PBE, false, PeriodicRoute::Roks),
        ("ksdft", PBE, true, PeriodicRoute::Uks),
        ("ksdft", SCAN, false, PeriodicRoute::Rks),
        ("ksdft", TPSS, false, PeriodicRoute::Rks),
        // Open-shell SCAN / r2SCAN and range-separated hybrid ENERGIES.
        ("uhf", SCAN, false, PeriodicRoute::Uks),
        ("ksdft", SCAN, true, PeriodicRoute::Uks),
        ("uhf", HSE, false, PeriodicRoute::Uks),
        ("ksdft", HSE, true, PeriodicRoute::Uks),
        // Open-shell TPSS (issue #492).
        ("uhf", TPSS, false, PeriodicRoute::Uks),
        ("ksdft", TPSS, true, PeriodicRoute::Uks),
        ("rohf", TPSS, false, PeriodicRoute::Roks),
        // ROKS range-separated hybrid and SCAN ENERGY (issue #498).
        ("rohf", SCAN, false, PeriodicRoute::Roks),
        ("rohf", HSE, false, PeriodicRoute::Roks),
    ] {
        let mut src = h2(kind, "kmesh = [1, 1, 2]", extra);
        if triplet {
            src = src.replace("[molecule]\n", "[molecule]\nmultiplicity = 3\n");
        }
        let p = ok(&src);
        assert_eq!(p.route, route, "{kind} {extra}");
        assert!(p.kmesh.is_some());
    }
}

#[test]
fn kmesh_ksdft_resolves_to_krks() {
    for (kind, extra) in [
        ("ksdft", LDA),
        ("ksdft", "[dft]\nfunctional = \"PBE0\""),
        ("rhf", "[dft]\nfunctional = \"PBE\""),
        ("ksdft", HSE),
    ] {
        let p = ok(&h2(kind, "kmesh = [1, 1, 2]", extra));
        assert_eq!(p.route, PeriodicRoute::Rks, "{kind} {extra}");
        assert!(p.kmesh.is_some());
    }
}

#[test]
fn non_periodic_method_kinds_error_naming_the_method() {
    for kind in ["ccsd", "gw", "lmp2", "scs-mp2"] {
        let e = err(&h2(kind, "", ""));
        assert!(
            e.contains(&format!("\"{kind}\"")) && e.contains("not implemented for periodic"),
            "{kind}: {e}"
        );
    }
}

/// `[cell] neighbour_switch`: absent = 0 (hard cutoff), converted from
/// `unit`, refused when negative/non-finite and on non-KS routes.
#[test]
fn neighbour_switch_resolves_and_is_refused_where_unread() {
    assert_eq!(ok(&h2("ksdft", "", LDA)).neighbour_switch_bohr, 0.0);
    let p = ok(&h2("ksdft", "neighbour_switch = 1.5", LDA));
    assert_eq!(p.neighbour_switch_bohr, 1.5);
    let ang = h2("ksdft", "neighbour_switch = 1.0", LDA).replace("unit = \"bohr\"\n", "");
    assert!((ok(&ang).neighbour_switch_bohr - ferric_core::units::ANGSTROM_TO_BOHR).abs() < 1e-12);
    assert!(err(&h2("ksdft", "neighbour_switch = -1.0", LDA)).contains("neighbour_switch"));
    assert!(err(&h2("rhf", "neighbour_switch = 1.0", "")).contains("neighbour_switch"));
}

/// `[cell] n_angular` carries any Lebedev order to the periodic grid,
/// including the refinement orders above 590.
#[test]
fn cell_n_angular_takes_the_refinement_orders() {
    assert_eq!(ok(&h2("ksdft", "", LDA)).n_angular, 302);
    for n_ang in [974, 1202] {
        let p = ok(&h2("ksdft", &format!("n_angular = {n_ang}"), LDA));
        assert_eq!((p.n_radial, p.n_angular), (75, n_ang));
    }
}

#[test]
fn functional_promotes_to_kohn_sham_routes() {
    let f = "[dft]\nfunctional = \"PBE\"";
    assert_eq!(ok(&h2("rhf", "", f)).route, PeriodicRoute::Rks);
    assert_eq!(ok(&h2("ksdft", "", LDA)).route, PeriodicRoute::Rks);
    assert_eq!(ok(&h2("ksdft", "", LDA)).functional.as_deref(), Some("LDA"));
    assert!(err(&h2("ksdft", "", "")).contains("needs a functional"));
}

#[test]
fn correlation_requires_denominators_and_rejects_them_elsewhere() {
    let e = err(&h2("rimp2", "", ""));
    assert!(e.contains("denominators"), "{e}");
    let p = ok(&h2("rimp2", "denominators = \"shifted\"", ""));
    assert_eq!(p.route, PeriodicRoute::Mp2);
    let e = err(&h2("rhf", "denominators = \"shifted\"", ""));
    assert!(e.contains("denominators"), "{e}");
    let e = err(&h2("rimp2", "denominators = \"shiftd\"", ""));
    assert!(e.contains("shifted"), "{e}");
}

#[test]
fn molecular_correlation_sections_are_refused() {
    let e = err(&h2(
        "rimp2",
        "denominators = \"shifted\"",
        "[mp2]\nfrozen_core = 0",
    ));
    assert!(e.contains("[mp2]"), "{e}");
}

#[test]
fn scf_keys_the_path_ignores_are_refused() {
    // Gamma reads density_conv, not energy_conv; k-point the reverse.
    err(&h2("rhf", "", "[scf]\nenergy_conv = 1e-9"));
    err(&h2(
        "rhf",
        "kmesh = [1, 1, 2]",
        "[scf]\ndensity_conv = 1e-9",
    ));
    err(&h2("rhf", "", "[scf]\nk_builder = \"link\""));
    let p = ok(&h2("rhf", "", "[scf]\nmax_iter = 50\ndensity_conv = 1e-8"));
    assert_eq!((p.max_iter, p.density_conv), (50, 1e-8));
}

#[test]
fn jk_knobs_are_path_specific() {
    err(&h2("rhf", "jk = \"rsgdf\"", ""));
    err(&h2("rhf", "auxbasis = \"cc-pvdz-ri\"", ""));
    err(&h2(
        "rhf",
        "jk = \"rsgdf\"\nauxbasis = \"cc-pvdz-ri\"\nmax_eri_gb = 1.0",
        "",
    ));
    err(&h2("rhf", "", "[memory]\nbudget_gb = 2.0"));
    err(&h2("rhf", "jk = \"fft\"", ""));
    let p = ok(&h2(
        "rhf",
        "jk = \"rsgdf\"\nauxbasis = \"cc-pvdz-ri\"",
        "[memory]\nbudget_gb = 2.0",
    ));
    assert!(matches!(p.jk, PeriodicJk::RsGdf { .. }));
}

#[test]
fn charged_and_open_shell_closed_routes_are_refused() {
    let e = err(&h2("rhf", "", "").replace("xyz = ", "charge = 1\nxyz = "));
    assert!(e.contains("charged"), "{e}");
    let e = err(&h2("rhf", "", "").replace("xyz = ", "multiplicity = 3\nxyz = "));
    assert!(e.contains("multiplicity"), "{e}");
    let p = ok(&h2("ksdft", "", LDA).replace("xyz = ", "multiplicity = 3\nxyz = "));
    assert_eq!(p.route, PeriodicRoute::Uks);
}

/// Unset knobs are those of the periodic crate, at Gamma and on a mesh.
#[test]
fn unset_periodic_knobs_are_the_library_defaults() {
    let p = ok(&h2("ksdft", "", LDA));
    let gamma = ferric_pbc::GammaUhfConfig::default().scf;
    assert_eq!(p.max_iter, gamma.max_iter);
    assert_eq!(p.density_conv, gamma.density_conv);
    let k = ferric_pbc::KScfConfig::default();
    assert_eq!(p.max_iter, k.max_iter);
    assert_eq!(p.energy_conv, k.energy_conv);
    assert_eq!(p.grad_conv, k.grad_conv);
    let grid = ferric_pbc::dft::PeriodicGridConfig::default();
    assert_eq!((p.n_radial, p.n_angular), (grid.n_radial, grid.n_angular));
    assert!(matches!(
        p.jk,
        PeriodicJk::Dense { max_eri_bytes }
            if max_eri_bytes == ferric_pbc::dense_aft::DEFAULT_DENSE_AFT_MAX_BYTES
    ));
}

#[test]
fn ewald_start_is_open_shell_and_ewald_only() {
    err(&h2("rhf", "ewald_start = \"direct\"", ""));
    err(&h2(
        "uhf",
        "exxdiv = \"none\"\newald_start = \"direct\"",
        "",
    ));
    err(&h2("uhf", "ewald_start = \"sideways\"", ""));
    let p = ok(&h2("uhf", "ewald_start = \"direct\"", ""));
    assert_eq!(p.ewald_start, ferric_pbc::EwaldStart::Direct);
}

#[test]
fn drpa_knobs_are_route_and_mesh_specific() {
    let d = "denominators = \"shifted\"";
    // Gamma dense dRPA has no quadrature.
    err(&h2("pdep-rpa", &format!("{d}\nquad_points = 20"), ""));
    // drpa_energy is the k-point construction.
    err(&h2(
        "pdep-rpa",
        &format!("{d}\ndrpa_energy = \"plasmon\""),
        "",
    ));
    err(&h2(
        "pdep-rpa",
        &format!("{d}\nkmesh = [1, 1, 2]\ndrpa_energy = \"plasmon\"\nquad_points = 20"),
        "",
    ));
    let p = ok(&h2(
        "pdep-rpa",
        &format!("{d}\nkmesh = [1, 1, 2]\ndrpa_energy = \"plasmon\""),
        "",
    ));
    assert_eq!(p.drpa_energy, ferric_pbc::KDrpaEnergy::Plasmon);
}

/// `h2` with `task = "optimize"`.
fn opt(kind: &str, cell: &str, extra: &str) -> String {
    h2(kind, cell, extra).replace("kind = ", "task = \"optimize\"\nkind = ")
}

/// `[optimize] cell` text appended to an optimize input.
fn vc(kind: &str, cell: &str, extra: &str, optimize: &str) -> String {
    format!("{}\n[optimize]\n{optimize}\n", opt(kind, cell, extra))
}

/// The `[optimize] cell` / `pressure` / `stress_thresh` keys are strict:
/// every value is resolved or refused by name, never ignored.
#[test]
fn variable_cell_keys_are_strict() {
    use ferric_pbc::cellopt::CellMode;
    let p = ok(&vc("rhf", "", "", "cell = \"full\""));
    let cr = p.cell_relax.as_ref().expect("variable cell");
    assert_eq!(cr.mode, CellMode::Full);
    assert_eq!(
        (cr.pressure_gpa, cr.stress_thresh_gpa),
        (0.0, DEFAULT_STRESS_THRESH_GPA)
    );
    let p = ok(&vc(
        "rhf",
        "",
        "",
        "cell = \"Isotropic\"\npressure = -2.5\nstress_thresh = 0.01",
    ));
    let cr = p.cell_relax.as_ref().expect("variable cell");
    assert_eq!(cr.mode, CellMode::Isotropic);
    assert_eq!((cr.pressure_gpa, cr.stress_thresh_gpa), (-2.5, 0.01));
    // "fixed" and absent are the fixed-lattice optimize.
    assert!(ok(&vc("rhf", "", "", "cell = \"fixed\""))
        .cell_relax
        .is_none());
    assert!(ok(&opt("rhf", "", "")).cell_relax.is_none());
    // The knobs the fixed lattice would ignore are refused.
    for key in ["pressure = 5", "stress_thresh = 0.2"] {
        for cell in ["", "cell = \"fixed\"\n"] {
            let e = err(&vc("rhf", "", "", &format!("{cell}{key}")));
            assert!(
                e.starts_with("[optimize] ")
                    && e.contains("is read only by a variable-cell optimization"),
                "{key}: {e}"
            );
        }
    }
    let e = err(&vc("rhf", "", "", "cell = \"shear\""));
    assert_eq!(
        e,
        "[optimize] cell must be \"fixed\", \"full\" or \"isotropic\", got \"shear\""
    );
    for bad in ["0.0", "-1.0", "nan", "inf"] {
        let e = err(&vc(
            "rhf",
            "",
            "",
            &format!("cell = \"full\"\nstress_thresh = {bad}"),
        ));
        assert!(
            e.contains("stress_thresh must be finite and > 0"),
            "{bad}: {e}"
        );
    }
    for bad in ["nan", "inf"] {
        let e = err(&vc(
            "rhf",
            "",
            "",
            &format!("cell = \"full\"\npressure = {bad}"),
        ));
        assert!(
            e.contains("[optimize] pressure must be finite"),
            "{bad}: {e}"
        );
    }
    // Not an optimization: the whole [optimize] section is not read.
    let e = err(&format!(
        "{}\n[optimize]\ncell = \"full\"\n",
        h2("rhf", "", "")
    ));
    assert!(e.contains("[optimize] is not read by the periodic"), "{e}");
    // A molecule has no lattice: each key needs [cell].
    for key in [
        "cell = \"full\"",
        "cell = \"fixed\"",
        "pressure = 1.0",
        "stress_thresh = 0.1",
    ] {
        let src = format!(
            "[molecule]\nxyz = \"testdata/molecules/water.xyz\"\n[basis]\nname = \"sto-3g\"\n\
             [method]\nkind = \"rhf\"\ntask = \"optimize\"\n[optimize]\n{key}\n"
        );
        let mut cfg: Config = toml::from_str(&src).unwrap();
        let e = validate_loaded(&mut cfg, &src).unwrap_err();
        assert!(
            e.contains("relaxes the lattice of a periodic cell and needs a [cell] section"),
            "{key}: {e}"
        );
    }
    // The stress of an optimization is used (and printed) only with a
    // variable cell: at a fixed lattice `[cell] stress = true` is refused,
    // naming the key that does what it was probably after.
    let e = err(&opt("rhf", "stress = true", ""));
    assert!(
        e.starts_with("[cell] stress = true is not available with method.task = \"optimize\" at a fixed lattice")
            && e.contains("[optimize] cell = \"full\" or \"isotropic\""),
        "{e}"
    );
    let p = ok(&vc("rhf", "stress = true", "", "cell = \"full\""));
    assert!(p.stress && p.optimize && p.cell_relax.is_some());
}

/// A variable-cell optimization needs BOTH the analytic force and the
/// analytic stress of its route, through the library's own gates: over every
/// route, J/K, mesh and a range of functionals it resolves exactly when the
/// fixed-lattice optimize AND the `[cell] stress = true` energy run both do,
/// and a route with a force but no stress is refused with the stress gate's
/// own sentence.
#[test]
fn variable_cell_needs_force_and_stress_over_every_route() {
    let rs = "jk = \"rsgdf\"\nauxbasis = \"cc-pvdz-ri\"";
    let split = "jk = \"rsgdf\"\nauxbasis = \"cc-pvdz-ri\"\nrange_split = true";
    let mut force_without_stress = Vec::new();
    let mut n_ok = 0;
    for (kind, f) in [
        ("rhf", ""),
        ("uhf", ""),
        ("rohf", ""),
        ("ksdft", "LDA"),
        ("ksdft", "PBE"),
        ("ksdft", "PBE0"),
        ("ksdft", "SCAN"),
        ("ksdft", "r2SCAN"),
        ("ksdft", "TPSS"),
        ("ksdft", "SCAN0"),
        ("ksdft", "TPSSh"),
        ("ksdft", "HSE06"),
        ("ksdft", "HYB_GGA_XC_CAM_B3LYP"),
        ("ksdft", "HYB_GGA_XC_WB97X"),
        ("ksdft", "LC-TMLYP"),
        ("uhf", "PBE"),
        ("uhf", "SCAN"),
        ("uhf", "SCAN0"),
        ("uhf", "HSE06"),
        ("rohf", "PBE"),
        ("rohf", "SCAN"),
        ("rohf", "SCAN0"),
        ("rohf", "HSE06"),
    ] {
        let dft = if f.is_empty() {
            String::new()
        } else {
            format!("[dft]\nfunctional = \"{f}\"")
        };
        for jk in ["", rs, split] {
            for km in ["", "kmesh = [1, 1, 2]"] {
                let cell = format!("{jk}\n{km}");
                let force = plan(&opt(kind, &cell, &dft)).is_ok();
                let stress = plan(&h2(kind, &format!("{cell}\nstress = true"), &dft)).is_ok();
                let both = plan(&vc(kind, &cell, &dft, "cell = \"full\""));
                let iso = plan(&vc(kind, &cell, &dft, "cell = \"isotropic\"\npressure = 5"));
                assert_eq!(
                    both.is_ok(),
                    force && stress,
                    "{kind} {f:?} [{cell}]: force {force}, stress {stress}, variable cell {both:?}"
                );
                assert_eq!(both.is_ok(), iso.is_ok(), "{kind} {f:?} [{cell}] isotropic");
                if let Ok(Some(p)) = &both {
                    assert!(p.optimize && p.cell_relax.is_some(), "{kind} {f:?}");
                    n_ok += 1;
                }
                if force && !stress {
                    let e = err(&vc(kind, &cell, &dft, "cell = \"full\""));
                    assert!(
                        e.starts_with("[optimize] cell = \"full\" (the variable-cell"),
                        "{e}"
                    );
                    force_without_stress.push(format!("{kind} {f:?} [{cell}]: {e}"));
                }
            }
        }
    }
    eprintln!("{n_ok} variable-cell routes resolved");
    eprintln!("force without stress ({}):", force_without_stress.len());
    for l in &force_without_stress {
        eprintln!("  {l}");
    }
    assert!(n_ok > 20);
}

/// Gamma-point meta-GGA (issues #355, #492): SCAN / r2SCAN / TPSS energies
/// resolve and optimize passes the plan on the dense J (the force is the
/// 1x1x1 route) and with `jk = "rsgdf"` (the routed RS-GDF force), and any
/// other meta-GGA is refused at plan time.
#[test]
fn gamma_meta_gga_gates() {
    let rsgdf = "jk = \"rsgdf\"\nauxbasis = \"cc-pvdz-ri\"";
    for f in ["SCAN", "r2SCAN", "TPSS"] {
        let dft = format!("[dft]\nfunctional = \"{f}\"");
        assert_eq!(ok(&h2("ksdft", "", &dft)).route, PeriodicRoute::Rks, "{f}");
        assert!(ok(&opt("ksdft", "", &dft)).optimize, "{f}");
        assert!(ok(&opt("ksdft", rsgdf, &dft)).optimize, "{f} rsgdf");
    }
    let e = err(&h2("ksdft", "", "[dft]\nfunctional = \"MGGA_X_TPSS\""));
    assert!(
        e.contains("Gamma point") && e.contains("only the validated SCAN / r2SCAN / TPSS"),
        "{e}"
    );
    // GGA optimize is untouched.
    assert!(ok(&opt("ksdft", "", "[dft]\nfunctional = \"PBE\"")).optimize);
    // Open-shell (UKS, ROKS) Gamma SCAN: the energy resolves on either J/K
    // (#498 dense, #492 RS-GDF) and so does optimize (the force is the
    // routed 1x1x1 UKS / ROKS force on the SCF's own J); the SCAN0 hybrid
    // runs on either J/K since #731 and the LC-TMLYP hybrid energy stays
    // dense-AFT only (refused on RS-GDF by name).
    let scan0 = "[dft]\nfunctional = \"SCAN0\"";
    let lc = "[dft]\nfunctional = \"HYB_MGGA_XC_LC_TMLYP\"";
    for (kind, route, label) in [
        ("uhf", PeriodicRoute::Uks, "UKS"),
        ("ksdft", PeriodicRoute::Uks, "UKS"),
        ("rohf", PeriodicRoute::Roks, "ROKS"),
    ] {
        let triplet = |src: String| match kind {
            "ksdft" => src.replace("[molecule]\n", "[molecule]\nmultiplicity = 3\n"),
            _ => src,
        };
        assert_eq!(ok(&triplet(h2(kind, "", SCAN))).route, route, "{kind}");
        assert_eq!(
            ok(&triplet(h2(kind, rsgdf, SCAN))).route,
            route,
            "{kind} rsgdf"
        );
        assert!(
            ok(&triplet(opt(kind, "", SCAN))).optimize,
            "{kind} optimize"
        );
        assert!(
            ok(&triplet(opt(kind, rsgdf, SCAN))).optimize,
            "{kind} optimize rsgdf"
        );
        for src in [
            triplet(h2(kind, "", scan0)),
            triplet(h2(kind, rsgdf, scan0)),
        ] {
            assert_eq!(ok(&src).route, route, "{kind} SCAN0");
        }
        assert!(
            ok(&triplet(opt(kind, rsgdf, scan0))).optimize,
            "{kind} SCAN0 optimize rsgdf"
        );
        assert_eq!(
            ok(&triplet(h2(kind, "", lc))).route,
            route,
            "{kind} LC-TMLYP"
        );
        assert!(
            ok(&triplet(opt(kind, "", lc))).optimize,
            "{kind} LC-TMLYP optimize"
        );
        for src in [triplet(h2(kind, rsgdf, lc)), triplet(opt(kind, rsgdf, lc))] {
            let e = err(&src);
            assert!(
                e.contains("Gamma point")
                    && e.contains(&format!(
                        "Gamma-point {label} meta-GGA energy is validated on the dense-AFT J/K only"
                    )),
                "{kind} LC-TMLYP rsgdf: {e}"
            );
        }
    }
}

/// `[scf] level_shift` on the periodic path (#356): read by the k-point
/// ROHF / ROKS routes only (where it overrides the solver's automatic
/// hybrid shift), strictly validated, refused everywhere else by name.
#[test]
fn periodic_level_shift_is_kpoint_restricted_open_shell_only() {
    let pbe0 = "[dft]\nfunctional = \"PBE0\"";
    let km = "kmesh = [1, 1, 2]";
    let with = |f: &str, v: &str| format!("{f}\n[scf]\nlevel_shift = {v}");
    let p = ok(&h2("rohf", km, pbe0));
    assert!(p.route == PeriodicRoute::Roks && p.level_shift.is_none());
    let p = ok(&h2("rohf", km, &with(pbe0, "0.0")));
    assert!(p.route == PeriodicRoute::Roks && p.level_shift == Some(0.0));
    let p = ok(&h2("rohf", km, &with("", "0.1")));
    assert!(p.route == PeriodicRoute::Rohf && p.level_shift == Some(0.1));
    for v in ["-0.1", "nan", "inf"] {
        let e = err(&h2("rohf", km, &with(pbe0, v)));
        assert!(
            e.contains("level_shift must be finite and >= 0"),
            "{v}: {e}"
        );
    }
    for (kind, cell) in [("rohf", ""), ("uhf", km), ("rhf", km)] {
        let e = err(&h2(kind, cell, &with(pbe0, "0.05")));
        assert!(
            e.contains("[scf] level_shift is not read by the periodic"),
            "{kind} {cell}: {e}"
        );
    }
}

/// Gamma-point range-separated hybrids: the UKS and ROKS energies
/// resolve; the RKS, UKS and ROKS optimize run on either J/K (#498);
/// an unvalidated functional (wB97X) is refused by name at plan time and
/// `range_split` partitions the exchange's full-Coulomb fit.
#[test]
fn gamma_open_shell_rsh_gates() {
    let rsgdf = "jk = \"rsgdf\"\nauxbasis = \"cc-pvdz-ri\"";
    for (kind, route) in [("uhf", PeriodicRoute::Uks), ("rohf", PeriodicRoute::Roks)] {
        let p = ok(&h2(kind, "", HSE));
        assert!(p.route == route && p.kmesh.is_none(), "{kind}");
        assert_eq!(ok(&h2(kind, rsgdf, HSE)).route, route, "{kind}");
        let p = ok(&h2(kind, &format!("{rsgdf}\nrange_split = true"), HSE));
        assert!(p.route == route && split_of(&p).is_some(), "{kind}");
    }
    let wb = "[dft]\nfunctional = \"HYB_GGA_XC_WB97X\"";
    for kind in ["ksdft", "uhf", "rohf"] {
        for cell in ["", rsgdf] {
            assert!(ok(&opt(kind, cell, HSE)).optimize, "{kind} {cell}");
        }
        let e = err(&opt(kind, "", wb));
        assert!(
            e.contains("method.task = \"optimize\" with [cell]: ")
                && e.contains("validated for HSE06 / CAM-B3LYP"),
            "{kind}: {e}"
        );
    }
}

/// The k-point UKS and ROKS meta-GGA energies run on either J/K (UKS
/// #498, ROKS #492).
#[test]
fn kmesh_open_shell_meta_gga_runs_on_either_jk() {
    let rsgdf = "jk = \"rsgdf\"\nauxbasis = \"cc-pvdz-ri\"\nkmesh = [1, 1, 2]";
    for f in [SCAN, TPSS] {
        assert_eq!(ok(&h2("rohf", rsgdf, f)).route, PeriodicRoute::Roks);
        assert_eq!(ok(&h2("uhf", rsgdf, f)).route, PeriodicRoute::Uks);
    }
    assert_eq!(ok(&h2("ksdft", rsgdf, SCAN)).route, PeriodicRoute::Rks);
    assert_eq!(ok(&h2("rohf", rsgdf, HSE)).route, PeriodicRoute::Roks);
    let dense = "kmesh = [1, 1, 2]";
    assert_eq!(ok(&h2("rohf", dense, SCAN)).route, PeriodicRoute::Roks);
}

#[test]
fn optimize_is_accepted_for_every_gamma_scf_route_and_jk() {
    let rsgdf = "jk = \"rsgdf\"\nauxbasis = \"cc-pvdz-ri\"";
    let pbe = "[dft]\nfunctional = \"PBE\"";
    for (kind, extra, route) in [
        ("rhf", "", PeriodicRoute::Rhf),
        ("uhf", "", PeriodicRoute::Uhf),
        ("rohf", "", PeriodicRoute::Rohf),
        ("ksdft", LDA, PeriodicRoute::Rks),
        ("rhf", pbe, PeriodicRoute::Rks),
        ("uhf", pbe, PeriodicRoute::Uks),
        ("rohf", pbe, PeriodicRoute::Roks),
    ] {
        for jk in ["", rsgdf] {
            let p = ok(&opt(kind, jk, extra));
            assert!(p.optimize, "{kind} {extra} {jk}");
            assert_eq!(p.route, route, "{kind} {extra} {jk}");
            assert!(p.kmesh.is_none());
            assert_eq!(
                matches!(p.jk, PeriodicJk::RsGdf { .. }),
                !jk.is_empty(),
                "{kind} {extra} {jk}"
            );
        }
    }
    // ksdft picks UKS for an open shell (H2 triplet).
    let triplet = opt("ksdft", "", LDA).replace("[molecule]\n", "[molecule]\nmultiplicity = 3\n");
    assert_eq!(ok(&triplet).route, PeriodicRoute::Uks);
    // [optimize] is read on the optimize path.
    assert!(ok(&opt("uhf", rsgdf, "[optimize]\nmax_steps = 5")).optimize);
}

#[test]
fn k_point_optimize_resolves_for_hf_and_closed_shell_ks_routes() {
    for (kind, route) in [
        ("rhf", PeriodicRoute::Rhf),
        ("uhf", PeriodicRoute::Uhf),
        ("ksdft", PeriodicRoute::Rks),
    ] {
        let p = ok(&opt(kind, "kmesh = [1, 1, 2]", required(kind)));
        assert!(p.optimize && p.kmesh.is_some(), "{kind}");
        assert_eq!(p.route, route, "{kind}");
    }
    // Global hybrids and GGAs, dense or RS-GDF J/K.
    let rsgdf = "jk = \"rsgdf\"\nauxbasis = \"cc-pvdz-ri\"\nkmesh = [1, 1, 2]";
    for f in ["PBE", "PBE0", "B3LYP"] {
        let dft = format!("[dft]\nfunctional = \"{f}\"");
        for cell in ["kmesh = [1, 1, 2]", rsgdf] {
            let p = ok(&opt("ksdft", cell, &dft));
            assert!(p.optimize && p.kmesh.is_some(), "{f} {cell}");
            assert_eq!(p.route, PeriodicRoute::Rks, "{f} {cell}");
            assert_eq!(p.functional.as_deref(), Some(f), "{f} {cell}");
        }
    }
}

/// `[optimize] scf_warm_start = true` is admitted exactly on the routes
/// whose periodic optimizer warm-starts (k-point RHF and RKS, fixed lattice
/// or variable cell) and refused, naming the route, on the others;
/// `false` is accepted everywhere.
#[test]
fn periodic_scf_warm_start_true_only_where_the_route_warm_starts() {
    let k = "kmesh = [1, 1, 2]";
    let pbe = "[dft]\nfunctional = \"PBE\"";
    for warm in ["scf_warm_start = true", "scf_warm_start = false"] {
        for relax in ["", "cell = \"full\"\n"] {
            let o = format!("{relax}{warm}");
            assert_eq!(ok(&vc("rhf", k, "", &o)).route, PeriodicRoute::Rhf);
            assert_eq!(ok(&vc("ksdft", k, pbe, &o)).route, PeriodicRoute::Rks);
        }
    }
    for (kind, cell, extra, route, mesh) in [
        ("rhf", "", "", "RHF", "Gamma point"),
        ("ksdft", "", pbe, "RKS", "Gamma point"),
        ("uhf", k, "", "UHF", "k-point mesh"),
    ] {
        assert!(ok(&vc(kind, cell, extra, "scf_warm_start = false")).optimize);
        let e = err(&vc(kind, cell, extra, "scf_warm_start = true"));
        assert!(
            e.starts_with("[optimize] scf_warm_start = true")
                && e.contains(&format!("this {route} run ({mesh})")),
            "{kind} {cell}: {e}"
        );
    }
}

#[test]
fn k_point_force_allowlist_is_independent_of_the_energy_gate() {
    // The force entry points (CLI optimize / stress gates, Python
    // with_gradient / with_stress) consult the library
    // `check_deriv_functional`, not the energy resolver, so widening the
    // energy gate cannot silently enable a derivative.
    // The force and the stress share the allowlist.
    use ferric_pbc::kxcgrad::{check_deriv_functional as gate, DerivSpin};
    let common = ["LDA", "PBE", "BLYP", "PBE0", "B3LYP"];
    let spins = [
        DerivSpin::Restricted,
        DerivSpin::Unrestricted,
        DerivSpin::RestrictedOpen,
    ];
    for spin in spins {
        for rsgdf in [false, true] {
            for f in common {
                gate(spin, rsgdf, f).unwrap_or_else(|e| panic!("{spin:?} {rsgdf} {f}: {e}"));
            }
            for f in ["wB97X-V", "wB97X-L-V", "B2PLYP", "MGGA_X_TPSS"] {
                assert!(
                    gate(spin, rsgdf, f).is_err(),
                    "{spin:?} {rsgdf} {f} must not pass the derivative allowlist"
                );
            }
            // Range-separated hybrids: either J/K for every SCF family
            // (#498); every libxc range-separated GGA hybrid at a k-mesh
            // (wB97X, #492); VV10 ones stay refused (above).
            for f in ["HSE06", "HYB_GGA_XC_CAM_B3LYP", "HYB_GGA_XC_WB97X"] {
                gate(spin, rsgdf, f).unwrap();
            }
        }
    }
    // SCAN / r2SCAN / TPSS: closed shell, UKS and ROKS on either J/K.
    for f in ["SCAN", "r2SCAN", "TPSS"] {
        for spin in spins {
            for rsgdf in [false, true] {
                gate(spin, rsgdf, f).unwrap_or_else(|e| panic!("{spin:?} {rsgdf} {f}: {e}"));
            }
        }
    }
}

#[test]
fn k_point_optimize_gates() {
    // Pure meta-GGAs now resolve at a mesh with optimize (closed shell).
    for f in ["SCAN", "r2SCAN", "TPSS"] {
        let dft = format!("[dft]\nfunctional = \"{f}\"");
        assert!(ok(&opt("ksdft", "kmesh = [1, 1, 2]", &dft)).optimize, "{f}");
    }
    // Range-separated hybrids: the closed-shell force runs on either J/K.
    let rsgdf = "jk = \"rsgdf\"\nauxbasis = \"cc-pvdz-ri\"\nkmesh = [1, 1, 2]";
    assert!(ok(&opt("ksdft", "kmesh = [1, 1, 2]", HSE)).optimize);
    assert!(ok(&opt("ksdft", rsgdf, HSE)).optimize);
    // Open-shell KS: the UKS and ROKS SCAN forces run on the dense J/K
    // (#498); the UKS and ROKS RSH forces run on either J/K (#498).
    for kind in ["uhf", "rohf"] {
        assert!(ok(&opt(kind, "kmesh = [1, 1, 2]", SCAN)).optimize, "{kind}");
    }
    for kind in ["uhf", "rohf"] {
        for cell in ["kmesh = [1, 1, 2]", rsgdf] {
            assert!(ok(&opt(kind, cell, HSE)).optimize, "{kind} {cell}");
        }
    }
    // #492: open-shell TPSS and ROKS SCAN on either J/K, and every libxc
    // range-separated GGA hybrid (wB97X) at a mesh.
    let wb = "[dft]\nfunctional = \"HYB_GGA_XC_WB97X\"";
    for kind in ["uhf", "rohf"] {
        for cell in ["kmesh = [1, 1, 2]", rsgdf] {
            for f in [TPSS, SCAN, wb] {
                assert!(ok(&opt(kind, cell, f)).optimize, "{kind} {cell} {f}");
            }
        }
    }
    for cell in ["kmesh = [1, 1, 2]", rsgdf] {
        assert!(ok(&opt("ksdft", cell, wb)).optimize, "{cell}");
    }
    // UKS, ROKS and ROHF resolve at a mesh with optimize (dense J/K).
    for (kind, dft, route) in [
        ("uhf", "[dft]\nfunctional = \"PBE\"", PeriodicRoute::Uks),
        ("rohf", "[dft]\nfunctional = \"PBE\"", PeriodicRoute::Roks),
        ("rohf", "", PeriodicRoute::Rohf),
    ] {
        let p = ok(&opt(kind, "kmesh = [1, 1, 2]", dft));
        assert!(p.optimize && p.kmesh.is_some(), "{kind} {dft}");
        assert_eq!(p.route, route);
    }
    // ROHF/ROKS and UKS all take RS-GDF forces.
    assert!(ok(&opt("rohf", rsgdf, "")).optimize);
    assert!(ok(&opt("uhf", rsgdf, "[dft]\nfunctional = \"PBE\"")).optimize);
    // A range split with optimize at a mesh goes through the library
    // gate: RHF and UKS pass, the pure meta-GGA is anchored, a hybrid one
    // is refused by name (the split gate: no anchor for a hybrid meta-GGA).
    let rs = "jk = \"rsgdf\"\nauxbasis = \"cc-pvdz-ri\"\nkmesh = [1, 1, 2]\nrange_split = true";
    assert!(ok(&opt("rhf", rs, "")).optimize);
    assert!(ok(&opt("uhf", rs, "[dft]\nfunctional = \"PBE0\"")).optimize);
    assert!(ok(&opt("uhf", rs, "[dft]\nfunctional = \"SCAN\"")).optimize);
    let e = err(&opt("uhf", rs, "[dft]\nfunctional = \"SCAN0\""));
    assert!(
        e.contains("optimize") && e.contains("SCAN0") && e.contains("meta-GGA"),
        "{e}"
    );
}

/// `[cell] stress = true` (issue #357): the k-point analytic stress of a
/// `task = "energy"` run. Accepted on every SCF route with a mesh; every
/// refusal names the key.
#[test]
fn stress_key_gates() {
    let km = "kmesh = [1, 1, 2]\nstress = true";
    let pbe = "[dft]\nfunctional = \"PBE\"";
    for (kind, extra) in [
        ("rhf", ""),
        ("uhf", ""),
        ("rohf", ""),
        ("ksdft", LDA),
        ("rhf", pbe),
        ("uhf", pbe),
        ("rohf", pbe),
    ] {
        assert!(ok(&h2(kind, km, extra)).stress, "{kind} {extra}");
    }
    // Absent / false is the default, with or without a mesh.
    assert!(!ok(&h2("rhf", "kmesh = [1, 1, 2]", "")).stress);
    assert!(!ok(&h2("rhf", "stress = false", "")).stress);
    // Range-separated hybrids: the closed-shell stress runs on either J/K.
    let rs = "jk = \"rsgdf\"\nauxbasis = \"cc-pvdz-ri\"";
    assert!(ok(&h2("ksdft", km, HSE)).stress);
    assert!(ok(&h2("ksdft", &format!("{rs}\n{km}"), HSE)).stress);
    // Open-shell SCAN has a dense-AFT stress; the open-shell
    // range-separated stress runs on either J/K (#498); wB97X too since #492.
    assert!(ok(&h2("uhf", km, SCAN)).stress);
    let wb = "[dft]\nfunctional = \"HYB_GGA_XC_WB97X\"";
    for kind in ["uhf", "rohf"] {
        assert!(ok(&h2(kind, km, HSE)).stress, "{kind}");
        assert!(ok(&h2(kind, &format!("{rs}\n{km}"), HSE)).stress, "{kind}");
        // Every libxc range-separated GGA hybrid at a mesh (#492).
        assert!(ok(&h2(kind, km, wb)).stress, "{kind}");
        assert!(ok(&h2(kind, &format!("{rs}\n{km}"), wb)).stress, "{kind}");
    }
    assert!(ok(&h2("ksdft", &format!("{rs}\n{km}"), wb)).stress);
    // Open-shell TPSS and ROKS meta-GGA stress on either J/K (#492).
    for kind in ["uhf", "rohf"] {
        for f in ["SCAN", "r2SCAN", "TPSS"] {
            let dft = format!("[dft]\nfunctional = \"{f}\"");
            assert!(ok(&h2(kind, km, &dft)).stress, "{kind} {f}");
            assert!(
                ok(&h2(kind, &format!("{rs}\n{km}"), &dft)).stress,
                "{kind} {f}"
            );
        }
    }
    // The SCAN / r2SCAN stress runs on RS-GDF as on dense J (closed shell).
    for f in ["SCAN", "r2SCAN"] {
        let dft = format!("[dft]\nfunctional = \"{f}\"");
        assert!(ok(&h2("ksdft", &format!("{rs}\n{km}"), &dft)).stress, "{f}");
    }
    // Split RS-GDF (library gate: every route and non-meta-GGA functional at a
    // mesh, any lambda), Gamma point, optimize, correlated routes.
    let split = format!("{rs}\n{km}\nrange_split = true");
    let pbe0 = "[dft]\nfunctional = \"PBE0\"";
    for (kind, extra) in [
        ("rhf", ""),
        ("uhf", ""),
        ("rohf", ""),
        ("rhf", pbe0),
        ("rohf", pbe0),
        ("uhf", pbe0),
        ("rhf", pbe),
        ("uhf", pbe),
        ("rohf", pbe),
    ] {
        assert!(ok(&h2(kind, &split, extra)).stress, "{kind} {extra}");
    }
    // The pure meta-GGA is anchored with a split; a hybrid one has no anchor and
    // the route is named.
    for kind in ["rhf", "uhf"] {
        assert!(ok(&h2(kind, &split, SCAN)).stress, "{kind} SCAN");
    }
    // The closed-shell SCAN0 / TPSSh are anchored with a split since #731; the
    // open-shell hybrid has no derivative at all and the range-separated
    // meta-GGA has no split anchor.
    assert!(ok(&h2("rhf", &split, SCAN0)).stress, "rhf SCAN0");
    let e = err(&h2("uhf", &split, SCAN0));
    assert!(
        e.contains("[cell] stress = true") && e.contains("SCAN0") && e.contains("meta-GGA"),
        "uhf: {e}"
    );
    let e = err(&h2(
        "rhf",
        &split,
        "[dft]\nfunctional = \"HYB_MGGA_XC_LC_TMLYP\"",
    ));
    assert!(
        e.contains("[cell] stress = true")
            && e.contains("HYB_MGGA_XC_LC_TMLYP")
            && e.contains("meta-GGA"),
        "rhf LC-TMLYP: {e}"
    );
    // lambda is not a rule: the derivative is the split energy's at any lambda.
    assert!(ok(&h2("rhf", &format!("{rs}\n{km}\nrange_split = 1.5"), "")).stress);
    // The Gamma point has the stress too, through the library gates the
    // Python `run_*_gamma(with_stress=True)` runs: every route plans, and
    // what the library refuses stays refused by name, naming the key.
    for (kind, extra) in [
        ("rhf", ""),
        ("uhf", ""),
        ("rohf", ""),
        ("ksdft", LDA),
        ("rhf", pbe),
        ("uhf", pbe),
        ("rohf", pbe),
        ("ksdft", HSE),
        ("uhf", HSE),
        // The Gamma ROKS range-separated stress (1x1x1 k-point ROKS stress).
        ("rohf", HSE),
        ("ksdft", SCAN),
        // Gamma open-shell SCAN / r2SCAN stress (routed 1x1x1 UKS / ROKS).
        ("uhf", SCAN),
        ("rohf", SCAN),
        // ... and TPSS (FD-anchored since #492).
        ("uhf", TPSS),
        ("rohf", TPSS),
    ] {
        assert!(
            ok(&h2(kind, "stress = true", extra)).stress,
            "{kind} {extra}"
        );
    }
    for (kind, extra, want) in [
        // Unvalidated range-separated hybrid.
        ("ksdft", wb, "validated for HSE06 / CAM-B3LYP"),
        ("rohf", wb, "validated for HSE06 / CAM-B3LYP"),
    ] {
        let e = err(&h2(kind, "stress = true", extra));
        assert!(
            e.starts_with("[cell] stress = true: ") && e.contains(want),
            "{kind} {extra}: {e}"
        );
    }
    // Another open-shell meta-GGA (a raw component name): the energy gate
    // fires first, at plan time, before the stress key is read.
    for (kind, want) in [
        ("uhf", "unsupported at the Gamma-point UKS"),
        ("rohf", "unsupported at the Gamma-point ROKS"),
    ] {
        let e = err(&h2(kind, "stress = true", RAW_TPSS));
        assert!(e.contains("MGGA_X_TPSS") && e.contains(want), "{kind}: {e}");
    }
    // The ROHF / ROKS stress on RS-GDF J/K is the routed 1x1x1 k-point
    // stress on the SCF's own fit: planned, not refused.
    for (kind, extra) in [("rohf", ""), ("rohf", pbe)] {
        assert!(
            ok(&h2(kind, &format!("{rs}\nstress = true"), extra)).stress,
            "{kind} {extra}"
        );
    }
    // A range-separated ROKS stress is routed on either J/K too.
    assert!(ok(&h2("rohf", &format!("{rs}\nstress = true"), HSE)).stress);
    // A Gamma SCAN / r2SCAN / TPSS stress runs on RS-GDF (the routed RS-GDF
    // J), closed shell and open shell (UKS, and ROKS: its native RS-GDF
    // refusal does not apply to the routed meta-GGA stress); only the
    // LC-TMLYP hybrid, whose open-shell energy is dense-AFT only, is refused.
    for f in [SCAN, TPSS] {
        assert!(ok(&h2("ksdft", &format!("{rs}\nstress = true"), f)).stress);
        for kind in ["uhf", "rohf"] {
            assert!(
                ok(&h2(kind, &format!("{rs}\nstress = true"), f)).stress,
                "{kind} {f}"
            );
        }
    }
    for kind in ["uhf", "rohf"] {
        // SCAN0 / TPSSh run on RS-GDF since #731; LC-TMLYP does not.
        assert!(
            ok(&h2(
                kind,
                &format!("{rs}\nstress = true"),
                "[dft]\nfunctional = \"SCAN0\""
            ))
            .stress,
            "{kind} SCAN0"
        );
        let e = err(&h2(
            kind,
            &format!("{rs}\nstress = true"),
            "[dft]\nfunctional = \"HYB_MGGA_XC_LC_TMLYP\"",
        ));
        assert!(
            e.contains("validated on the dense-AFT J/K only"),
            "{kind}: {e}"
        );
    }
    let e = err(&opt("rhf", km, ""));
    assert!(
        e.starts_with(
            "[cell] stress = true is not available with method.task = \"optimize\" at a \
             fixed lattice"
        ) && e.contains("[optimize] cell = \"full\" or \"isotropic\""),
        "{e}"
    );
    let e = err(&h2(
        "rimp2",
        &format!("{km}\ndenominators = \"shifted\""),
        "",
    ));
    assert_eq!(
        e,
        "[cell] stress = true: periodic MP2 has no analytic stress (rhf, uhf, rohf and \
         ksdft only, at the Gamma point or a k-point mesh)"
    );
}

#[test]
fn optimize_is_refused_for_correlated_routes_and_frequencies() {
    for kind in ["rimp2", "pdep-rpa"] {
        let e = err(&opt(kind, "denominators = \"shifted\"", ""));
        assert!(
            e.contains("optimize") && e.contains("no analytic gradient"),
            "{kind}: {e}"
        );
    }
    let freq = h2("rhf", "", "").replace("kind = ", "task = \"frequencies\"\nkind = ");
    assert!(err(&freq).contains("not implemented for periodic"));
}

fn shipped_plan(name: &str) -> PeriodicPlan {
    let root = super::tests::runtime_workspace_root();
    let src = std::fs::read_to_string(root.join("examples").join(name))
        .unwrap_or_else(|e| panic!("{name}: {e}"));
    ok(&src)
}

#[test]
fn shipped_periodic_examples_resolve() {
    for name in ["h2-cell-rhf.toml", "h2-cell-kpts-rhf.toml"] {
        assert_eq!(shipped_plan(name).route, PeriodicRoute::Rhf, "{name}");
    }
    let name = "h2-cell-rks-opt.toml";
    let p = shipped_plan(name);
    assert_eq!(p.route, PeriodicRoute::Rks, "{name}");
    assert!(p.optimize && p.kmesh.is_none(), "{name}");
    let name = "h2-cell-kpts-rhf-opt.toml";
    let p = shipped_plan(name);
    assert_eq!(p.route, PeriodicRoute::Rhf, "{name}");
    assert!(p.optimize && p.kmesh.is_some(), "{name}");
}

#[test]
fn shipped_k_point_stress_example_resolves() {
    let name = "h2-cell-kpts-rhf-stress.toml";
    let p = shipped_plan(name);
    assert_eq!(p.route, PeriodicRoute::Rhf, "{name}");
    assert!(p.stress && !p.optimize, "{name}");
    assert_eq!(
        p.kmesh.map(|(_, c)| c),
        Some(ferric_pbc::MeshCentring::MonkhorstPack),
        "{name}"
    );
}

#[test]
fn shipped_k_point_ks_optimize_example_resolves() {
    let name = "h2-cell-kpts-rks-opt.toml";
    let p = shipped_plan(name);
    assert_eq!(p.route, PeriodicRoute::Rks, "{name}");
    assert!(p.optimize && p.kmesh.is_some(), "{name}");
    assert_eq!(p.functional.as_deref(), Some("PBE0"), "{name}");
    let cutoff = p.neighbour_cutoff_bohr.expect("explicit neighbour_cutoff");
    assert!(
        (cutoff - 7.5 * ferric_core::units::ANGSTROM_TO_BOHR).abs() < 1e-12,
        "{name}"
    );
}

/// The resolved RS-GDF range-split λ (`None` = off); panics on dense.
fn split_of(p: &PeriodicPlan) -> Option<f64> {
    match p.jk {
        PeriodicJk::RsGdf { range_split, .. } => range_split,
        PeriodicJk::Dense { .. } => panic!("expected jk = rsgdf"),
    }
}

const RSGDF: &str = "jk = \"rsgdf\"\nauxbasis = \"cc-pvdz-ri\"";

#[test]
fn range_split_is_accepted_on_every_gamma_rsgdf_energy_route() {
    let pbe = "[dft]\nfunctional = \"PBE\"";
    let den = "denominators = \"shifted\"";
    for (kind, cell, extra) in [
        ("rhf", "", ""),
        ("uhf", "", ""),
        ("rohf", "", ""),
        ("ksdft", "", LDA),
        ("uhf", "", pbe),
        ("rimp2", den, ""),
        ("pdep-rpa", den, ""),
    ] {
        let with = |v: &str| format!("{RSGDF}\n{cell}\nrange_split = {v}");
        let p = ok(&h2(kind, &with("true"), extra));
        assert_eq!(
            split_of(&p),
            Some(ferric_pbc::rsgdf::DEFAULT_RANGE_SPLIT_LAMBDA),
            "{kind} {extra}"
        );
        assert_eq!(split_of(&ok(&h2(kind, &with("0.5"), extra))), Some(0.5));
        // An integer λ is a number too.
        assert_eq!(split_of(&ok(&h2(kind, &with("2"), extra))), Some(2.0));
        assert_eq!(split_of(&ok(&h2(kind, &with("false"), extra))), None);
        // Absent = off.
        assert_eq!(
            split_of(&ok(&h2(kind, &format!("{RSGDF}\n{cell}"), extra))),
            None
        );
    }
}

#[test]
fn range_split_refuses_a_bad_value() {
    for v in ["0", "0.0", "-1.0", "nan", "inf", "\"yes\"", "[1.0]"] {
        let e = err(&h2("rhf", &format!("{RSGDF}\nrange_split = {v}"), ""));
        assert!(
            e.contains("range_split") || e.contains("lambda"),
            "{v}: {e}"
        );
    }
}

#[test]
fn range_split_is_accepted_on_every_kmesh_rsgdf_energy_route() {
    for (kind, extra) in [
        ("rhf", ""),
        ("uhf", ""),
        ("rimp2", "\ndenominators = \"shifted\""),
        ("pdep-rpa", "\ndenominators = \"shifted\""),
    ] {
        let p = ok(&h2(
            kind,
            &format!("{RSGDF}\nkmesh = [1, 1, 2]\nrange_split = 1.0{extra}"),
            "",
        ));
        assert!(p.kmesh.is_some(), "{kind}");
        assert_eq!(split_of(&p), Some(1.0), "{kind}");
        let p = ok(&h2(
            kind,
            &format!("{RSGDF}\nkmesh = [1, 1, 2]\nrange_split = true{extra}"),
            "",
        ));
        assert_eq!(
            split_of(&p),
            Some(ferric_pbc::rsgdf::DEFAULT_RANGE_SPLIT_LAMBDA),
            "{kind}"
        );
    }
}

#[test]
fn range_split_is_refused_where_the_split_is_not_implemented() {
    // Dense J/K: nothing to split (Gamma and kmesh).
    let e = err(&h2("rhf", "range_split = true", ""));
    assert!(e.contains("range_split") && e.contains("rsgdf"), "{e}");
    let e = err(&h2("rhf", "kmesh = [1, 1, 2]\nrange_split = true", ""));
    assert!(e.contains("range_split") && e.contains("rsgdf"), "{e}");
    // The Gamma-point split force is the library's for every SCF route
    // (`check_range_split_deriv`), at any lambda; only a hybrid meta-GGA with a
    // split is refused, naming the route.
    for kind in ["rhf", "uhf", "rohf", "ksdft"] {
        let p = ok(&opt(
            kind,
            &format!("{RSGDF}\nrange_split = true"),
            required(kind),
        ));
        assert!(p.optimize && split_of(&p).is_some(), "{kind}");
    }
    let p = ok(&opt("rhf", &format!("{RSGDF}\nrange_split = 2.0"), ""));
    assert_eq!(split_of(&p), Some(2.0));
    let km_split = format!("{RSGDF}\nkmesh = [1, 1, 2]\nrange_split = true");
    assert!(ok(&opt("ksdft", &km_split, SCAN)).optimize);
    // The closed-shell SCAN0 is anchored with a split (#731); the open-shell
    // hybrid passes its functional gate (#731) and the split gate refuses it,
    // naming the route; the range-separated meta-GGA has no split anchor.
    assert!(ok(&opt("ksdft", &km_split, SCAN0)).optimize);
    let e = err(&opt("uhf", &km_split, SCAN0));
    assert!(
        e.contains("range_split with a force or stress is not supported on the k-point UKS: SCAN0")
            && e.contains("a hybrid or other meta-GGA with a split has no anchor"),
        "{e}"
    );
    let e = err(&opt(
        "ksdft",
        &km_split,
        "[dft]\nfunctional = \"HYB_MGGA_XC_LC_TMLYP\"",
    ));
    assert!(
        e.contains("HYB_MGGA_XC_LC_TMLYP") && e.contains("meta-GGA"),
        "{e}"
    );
    // `false` is the construction every route runs: accepted anywhere.
    let p = ok(&h2("rhf", "range_split = false", ""));
    assert!(matches!(p.jk, PeriodicJk::Dense { .. }));
    let p = ok(&opt("rhf", &format!("{RSGDF}\nrange_split = false"), ""));
    assert!(p.optimize && split_of(&p).is_none());
    ok(&h2(
        "rhf",
        &format!("{RSGDF}\nkmesh = [1, 1, 2]\nrange_split = false"),
        "",
    ));
}

/// The resolved RS-GDF ω (Bohr⁻¹; `None` = the default); panics on dense.
fn gdf_omega_of(p: &PeriodicPlan) -> Option<f64> {
    match p.jk {
        PeriodicJk::RsGdf { gdf_omega_bohr, .. } => gdf_omega_bohr,
        PeriodicJk::Dense { .. } => panic!("expected jk = rsgdf"),
    }
}

#[test]
fn gdf_omega_is_parsed_in_the_cell_unit_on_every_rsgdf_route() {
    let den = "denominators = \"shifted\"";
    for (kind, cell) in [
        ("rhf", ""),
        ("uhf", ""),
        ("rohf", ""),
        ("ksdft", ""),
        ("rimp2", den),
        ("pdep-rpa", den),
    ] {
        // h2() writes unit = "bohr": the value is Bohr⁻¹ as given.
        let p = ok(&h2(
            kind,
            &format!("{RSGDF}\n{cell}\ngdf_omega = 0.5"),
            required(kind),
        ));
        assert_eq!(gdf_omega_of(&p), Some(0.5), "{kind}");
        // An integer is a number too.
        let p = ok(&h2(
            kind,
            &format!("{RSGDF}\n{cell}\ngdf_omega = 2"),
            required(kind),
        ));
        assert_eq!(gdf_omega_of(&p), Some(2.0), "{kind}");
        // Absent = the library default (None; today's build bit for bit).
        let p = ok(&h2(kind, &format!("{RSGDF}\n{cell}"), required(kind)));
        assert_eq!(gdf_omega_of(&p), None, "{kind}");
    }
    // k-point energy and Gamma optimize carry it too.
    let p = ok(&h2(
        "rhf",
        &format!("{RSGDF}\nkmesh = [1, 1, 2]\ngdf_omega = 0.5"),
        "",
    ));
    assert!(p.kmesh.is_some());
    assert_eq!(gdf_omega_of(&p), Some(0.5));
    let p = ok(&opt("rhf", &format!("{RSGDF}\ngdf_omega = 0.5"), ""));
    assert!(p.optimize);
    assert_eq!(gdf_omega_of(&p), Some(0.5));
    // unit = "angstrom" (the default): Å⁻¹, converted like [cell] omega.
    let ang = h2("rhf", &format!("{RSGDF}\ngdf_omega = 1.0"), "").replace("unit = \"bohr\"\n", "");
    let p = ok(&ang);
    assert!(!p.unit_bohr);
    let want = 1.0 / ANGSTROM_TO_BOHR;
    assert_eq!(gdf_omega_of(&p), Some(want));
    assert!((want - ferric_core::units::BOHR_TO_ANGSTROM).abs() < 1e-12);
}

#[test]
fn gdf_omega_refuses_a_bad_value() {
    for v in ["0", "0.0", "-1.0", "nan", "inf", "-inf"] {
        let e = err(&h2("rhf", &format!("{RSGDF}\ngdf_omega = {v}"), ""));
        assert!(
            e.contains("gdf_omega") && e.contains("finite and > 0"),
            "{v}: {e}"
        );
    }
    // A string is a type error from the typed parse.
    let e = err(&h2("rhf", &format!("{RSGDF}\ngdf_omega = \"1.0\""), ""));
    assert!(e.contains("gdf_omega") || e.contains("invalid type"), "{e}");
}

/// `gdf_omega = "auto"` as the plan carries it: `(value, auto)`.
fn gdf_omega_auto_of(p: &PeriodicPlan) -> (Option<f64>, bool) {
    match p.jk {
        PeriodicJk::RsGdf {
            gdf_omega_bohr,
            gdf_omega_auto,
            ..
        } => (gdf_omega_bohr, gdf_omega_auto),
        PeriodicJk::Dense { .. } => panic!("expected jk = rsgdf"),
    }
}

#[test]
fn gdf_omega_auto_is_opt_in_and_only_on_gamma_energy_runs() {
    // Absent and an explicit number are today's builds: not auto.
    let p = ok(&h2("rhf", RSGDF, ""));
    assert_eq!(gdf_omega_auto_of(&p), (None, false));
    let p = ok(&h2("rhf", &format!("{RSGDF}\ngdf_omega = 1.0"), ""));
    assert_eq!(gdf_omega_auto_of(&p), (Some(1.0), false));
    // "auto" has no value until the run resolves it from the cell.
    for kind in ["rhf", "uhf", "rohf", "ksdft"] {
        let p = ok(&h2(
            kind,
            &format!("{RSGDF}\ngdf_omega = \"auto\""),
            required(kind),
        ));
        assert_eq!(gdf_omega_auto_of(&p), (None, true), "{kind}");
    }
    // Not calibrated for k-points or forces: refused by name.
    let e = err(&h2(
        "rhf",
        &format!("{RSGDF}\nkmesh = [1, 1, 2]\ngdf_omega = \"auto\""),
        "",
    ));
    assert!(e.contains("gdf_omega") && e.contains("Gamma"), "{e}");
    let e = err(&opt("rhf", &format!("{RSGDF}\ngdf_omega = \"auto\""), ""));
    assert!(e.contains("gdf_omega") && e.contains("optimize"), "{e}");
    // The dense J/K has no RS-GDF split.
    let e = err(&h2("rhf", "jk = \"dense\"\ngdf_omega = \"auto\"", ""));
    assert!(e.contains("gdf_omega") && e.contains("dense"), "{e}");
    // Only the exact word, lower case.
    for bad in ["\"Auto\"", "\"automatic\"", "\"\"", "true"] {
        let e = err(&h2("rhf", &format!("{RSGDF}\ngdf_omega = {bad}"), ""));
        assert!(e.contains("gdf_omega") || e.contains("auto"), "{bad}: {e}");
    }
}

#[test]
fn gdf_omega_is_refused_by_the_dense_jk() {
    for cell in [
        "gdf_omega = 1.0",
        "jk = \"dense\"\ngdf_omega = 1.0",
        "kmesh = [1, 1, 2]\ngdf_omega = 1.0",
    ] {
        let e = err(&h2("rhf", cell, ""));
        assert!(
            e.contains("gdf_omega") && e.contains("dense") && e.contains("rsgdf"),
            "{cell}: {e}"
        );
    }
    // Even a bad value names the dense refusal (it is never read there).
    let e = err(&h2("rhf", "gdf_omega = -1.0", ""));
    assert!(e.contains("dense"), "{e}");
    // The hcore split `omega` is a different knob and stays accepted.
    let p = ok(&h2("rhf", "omega = 1.0", ""));
    assert_eq!(p.omega_bohr, Some(1.0));
}

#[test]
fn sr_column_rotation_is_accepted_on_every_gamma_rsgdf_energy_route() {
    let den = "denominators = \"shifted\"";
    let pbe = "[dft]\nfunctional = \"PBE\"";
    for (kind, cell, extra) in [
        ("rhf", "", ""),
        ("uhf", "", ""),
        ("rohf", "", ""),
        ("ksdft", "", LDA),
        ("uhf", "", pbe),
        ("rohf", "", pbe),
        ("rimp2", den, ""),
        ("pdep-rpa", den, ""),
    ] {
        let with = |v: &str| format!("{RSGDF}\n{cell}\nsr_column_rotation = {v}");
        assert!(
            ok(&h2(kind, &with("true"), extra)).sr_column_rotation,
            "{kind}"
        );
        assert!(
            !ok(&h2(kind, &with("false"), extra)).sr_column_rotation,
            "{kind}"
        );
        // Absent = on (the default on a Gamma rsgdf energy run).
        let p = ok(&h2(kind, &format!("{RSGDF}\n{cell}"), extra));
        assert!(p.sr_column_rotation, "{kind}");
        assert_eq!(p.sr_column_rotation_note, "on (default)", "{kind}");
    }
    // It composes with the range split and an explicit gdf_omega.
    let p = ok(&h2(
        "rhf",
        &format!("{RSGDF}\nrange_split = true\ngdf_omega = 0.5\nsr_column_rotation = true"),
        "",
    ));
    assert!(p.sr_column_rotation);
    // A number or a string is a type error from the typed parse.
    for v in ["1", "\"true\""] {
        let e = err(&h2(
            "rhf",
            &format!("{RSGDF}\nsr_column_rotation = {v}"),
            "",
        ));
        assert!(
            e.contains("sr_column_rotation") || e.contains("invalid type"),
            "{v}: {e}"
        );
    }
}

#[test]
fn sr_column_rotation_is_refused_by_name_where_it_cannot_be_honoured() {
    // Dense J/K (the default jk, and written out).
    for cell in [
        "sr_column_rotation = true",
        "jk = \"dense\"\nsr_column_rotation = true",
    ] {
        let e = err(&h2("rhf", cell, ""));
        assert!(
            e.contains("sr_column_rotation") && e.contains("dense") && e.contains("rsgdf"),
            "{cell}: {e}"
        );
    }
    // k-point mesh with the dense J/K: refused like the Gamma dense route.
    let e = err(&h2(
        "rhf",
        "jk = \"dense\"\nkmesh = [1, 1, 2]\nsr_column_rotation = true",
        "",
    ));
    assert!(
        e.contains("sr_column_rotation") && e.contains("dense"),
        "{e}"
    );
    // task = "optimize" accepts it with RS-GDF: the forces differentiate
    // the same rotated walks the energy runs (dense stays refused).
    for kind in ["rhf", "uhf", "rohf", "ksdft"] {
        let p = ok(&opt(
            kind,
            &format!("{RSGDF}\nsr_column_rotation = true"),
            required(kind),
        ));
        assert!(p.optimize && p.sr_column_rotation, "{kind}");
        let e = err(&opt(
            kind,
            "jk = \"dense\"\nsr_column_rotation = true",
            required(kind),
        ));
        assert!(
            e.contains("sr_column_rotation") && e.contains("dense"),
            "{kind}: {e}"
        );
    }
    // false is today's build, which every route runs.
    assert!(!ok(&h2("rhf", "sr_column_rotation = false", "")).sr_column_rotation);
    assert!(
        !ok(&h2(
            "rhf",
            &format!("{RSGDF}\nkmesh = [1, 1, 2]\nsr_column_rotation = false"),
            ""
        ))
        .sr_column_rotation
    );
    let p = ok(&opt(
        "rhf",
        &format!("{RSGDF}\nsr_column_rotation = false"),
        "",
    ));
    assert!(p.optimize && !p.sr_column_rotation);
}

#[test]
fn sr_column_rotation_default_resolves_off_where_unsupported() {
    // Absent: silently off (no refusal) wherever `true` is refused, with
    // the reason in the note; the same TOML with `true` is the refusal.
    let den = "denominators = \"shifted\"";
    // Dense J/K (the default jk, and written out).
    for cell in ["", "jk = \"dense\""] {
        let p = ok(&h2("rhf", cell, ""));
        assert!(!p.sr_column_rotation, "{cell}");
        assert!(
            p.sr_column_rotation_note.starts_with("off (default")
                && p.sr_column_rotation_note.contains("dense"),
            "{cell}: {}",
            p.sr_column_rotation_note
        );
    }
    // k-point mesh with RS-GDF, on every k-point route: ON (the k-point
    // energy builds implement it); `true` is accepted too.
    for (kind, cell) in [("rhf", ""), ("uhf", ""), ("rimp2", den), ("pdep-rpa", den)] {
        let p = ok(&h2(
            kind,
            &format!("{RSGDF}\n{cell}\nkmesh = [1, 1, 2]"),
            "",
        ));
        assert!(p.sr_column_rotation, "{kind}");
        assert_eq!(p.sr_column_rotation_note, "on (default)", "{kind}");
        let p = ok(&h2(
            kind,
            &format!("{RSGDF}\n{cell}\nkmesh = [1, 1, 2]\nsr_column_rotation = true"),
            "",
        ));
        assert!(p.sr_column_rotation, "{kind}");
    }
    // k-point mesh with the dense J/K: off by default.
    let p = ok(&h2("rhf", "jk = \"dense\"\nkmesh = [1, 1, 2]", ""));
    assert!(!p.sr_column_rotation);
    assert!(p.sr_column_rotation_note.contains("dense"));
    // task = "optimize": ON with RS-GDF (default), off with dense.
    for kind in ["rhf", "uhf", "rohf", "ksdft"] {
        let p = ok(&opt(kind, RSGDF, required(kind)));
        assert!(p.optimize && p.sr_column_rotation, "{kind}");
        assert_eq!(p.sr_column_rotation_note, "on (default)", "{kind}");
        let p = ok(&opt(kind, "", required(kind)));
        assert!(p.optimize && !p.sr_column_rotation, "{kind} dense");
        assert!(
            p.sr_column_rotation_note.starts_with("off (default")
                && p.sr_column_rotation_note.contains("dense"),
            "{kind}: {}",
            p.sr_column_rotation_note
        );
    }
    // Explicit false is reported as such.
    let p = ok(&h2(
        "rhf",
        &format!("{RSGDF}\nsr_column_rotation = false"),
        "",
    ));
    assert_eq!(
        p.sr_column_rotation_note,
        "off (sr_column_rotation = false)"
    );
    let p = ok(&h2(
        "rhf",
        &format!("{RSGDF}\nsr_column_rotation = true"),
        "",
    ));
    assert_eq!(p.sr_column_rotation_note, "on (sr_column_rotation = true)");
}
