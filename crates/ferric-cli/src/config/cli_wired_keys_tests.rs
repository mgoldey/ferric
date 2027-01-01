//! Pure-config checks for the keys that wire Python-only capabilities into
//! the CLI (`[pcm]`, `[scf] stability_descent`, `[dft] grid_radial` /
//! `grid_angular`, smeared `[external_potential]` charges, `[mp2] oo_*` /
//! `terf_omega` / att-rimp2 `attenuator`+`r0`, `[gw] reference`). The
//! numerical CLI-vs-library equivalence of each is asserted end to end in
//! `crates/ferric-cli/tests/cli_wired_keys.rs`.

use super::*;

fn cfg(kind: &str, task: &str, mult: usize, extra: &str) -> Config {
    let src = format!(
        "[molecule]\nxyz = \"testdata/molecules/water.xyz\"\nmultiplicity = {mult}\n\
         [basis]\nname = \"sto-3g\"\n[method]\nkind = \"{kind}\"\ntask = \"{task}\"\n{extra}"
    );
    toml::from_str::<Config>(&src).unwrap_or_else(|e| panic!("parse: {e}\n{src}"))
}

fn refused(c: &Config, needle: &str) {
    let e = c
        .validate_cli_wired_keys()
        .expect_err("config must be refused");
    assert!(e.contains(needle), "error must mention {needle:?}: {e}");
}

/// `[rpa]` under rs-mp2-rpa: the four keys it reads reach the dRPA
/// configuration (unset keeps the library's 20 points at full rank), every
/// other key is refused, and `[local]` reads none.
#[test]
fn rs_mp2_rpa_reads_its_rpa_keys_and_refuses_the_rest() {
    let c = |extra: &str| cfg("rs-mp2-rpa", "energy", 1, extra);
    let d = c("").rpa.rs_mp2_rpa_drpa(None).unwrap();
    assert_eq!((d.quadrature.n_points, d.trunc_thresh), (20, 0.0));
    assert_eq!(
        d.quadrature.scheme,
        ferric_rpa::config::QuadratureScheme::Elliptic
    );
    let set = c("[rpa]\nn_quad = 12\nu0 = 0.7\nquadrature = \"ct\"\ntrunc_thresh = 1e-5\n");
    set.validate_cli_wired_keys().unwrap();
    let d = set.rpa.rs_mp2_rpa_drpa(Some(7)).unwrap();
    assert_eq!((d.quadrature.n_points, d.quadrature.u0), (12, 0.7));
    assert_eq!(
        d.quadrature.scheme,
        ferric_rpa::config::QuadratureScheme::ChebyshevTan
    );
    assert_eq!((d.trunc_thresh, d.memory_budget_bytes), (1e-5, Some(7)));
    for line in [
        "auxbasis = \"cc-pvdz-ri\"",
        "frozen_core = 1",
        "eigensolver_conv_thresh = 1e-6",
        "chi0_sparsity = \"boys\"",
        "run_diagnostics = true",
        "export_npz = \"x.npz\"",
        "xc = \"PBE\"",
    ] {
        let key = line.split(' ').next().unwrap();
        refused(&c(&format!("[rpa]\n{line}\n")), key);
    }
    refused(
        &c("[rpa]\nn_quad = 12\n[local]\nscheme = \"amplitude-threshold\"\neps = 1e-6\n"),
        "[rpa] n_quad",
    );
}

// ---- [scf] save_reference / read_reference ----

fn reference(c: &Config) -> Result<(), String> {
    c.validate_reference_io()
}

#[test]
fn reference_keys_are_accepted_on_the_correlated_energy_kinds() {
    for (kind, mult) in [
        ("rimp2", 1),
        ("ccsd", 1),
        ("drpa", 1),
        ("gw", 1),
        ("tddft", 1),
        ("rimp2", 2),
        ("gw", 2),
        ("pdep-rpa", 2),
    ] {
        let save = cfg(kind, "energy", mult, "[scf]\nsave_reference = \"r.npz\"\n");
        reference(&save).unwrap_or_else(|e| panic!("{kind} save: {e}"));
        let read = cfg(
            kind,
            "energy",
            mult,
            "[scf]\nread_reference = \"r.npz\"\nread_reference_other_build = true\n",
        );
        reference(&read).unwrap_or_else(|e| panic!("{kind} read: {e}"));
        let reuse = cfg(
            kind,
            "energy",
            mult,
            "[scf]\nreference_file = \"r.npz\"\nread_reference_other_build = true\n",
        );
        reference(&reuse).unwrap_or_else(|e| panic!("{kind} reuse: {e}"));
    }
    // Neither key: nothing to check.
    reference(&cfg("rhf", "optimize", 1, "")).unwrap();
}

#[test]
fn reference_keys_are_refused_where_no_shared_reference_is_solved() {
    let save = "[scf]\nsave_reference = \"r.npz\"\n";
    let read = "[scf]\nread_reference = \"r.npz\"\n";
    for (kind, task, mult, extra, needle) in [
        ("rhf", "energy", 1, save, "kind = \"rhf\""),
        ("ksdft", "energy", 1, save, "kind = \"ksdft\""),
        // Open-shell ksdft dispatches to the UKS route.
        ("ksdft", "energy", 2, read, "kind = \"uhf\""),
        ("uhf", "energy", 2, save, "kind = \"uhf\""),
        ("rohf", "energy", 2, read, "kind = \"rohf\""),
        ("b2plyp", "energy", 1, save, "double hybrid"),
        ("wb97x-l-v", "energy", 1, read, "double hybrid"),
        ("casscf", "energy", 1, save, "its own reference SCF"),
        ("opmp3", "energy", 1, read, "its own reference SCF"),
        ("rimp2", "optimize", 1, save, "task = \"energy\" only"),
        ("rimp2", "frequencies", 1, read, "task = \"energy\" only"),
        (
            "rimp2",
            "energy",
            1,
            "[scf]\nsave_reference = \"a\"\nread_reference = \"b\"\n",
            "cannot both be set",
        ),
        (
            "rimp2",
            "energy",
            1,
            "[scf]\nread_reference_other_build = true\n",
            "read only with",
        ),
        (
            "rimp2",
            "energy",
            1,
            "[scf]\nsave_reference = \"a\"\nread_reference_other_build = true\n",
            "read only with",
        ),
        (
            "rimp2",
            "energy",
            1,
            "[scf]\nsave_reference = \" \"\n",
            "empty string",
        ),
        (
            "rimp2",
            "energy",
            1,
            "[scf]\nread_reference = \"a\"\ncheck_stability = true\n",
            "check_stability",
        ),
        (
            "rimp2",
            "energy",
            1,
            "[scf]\nread_reference = \"a\"\nstability_descent = true\n",
            "stability_descent",
        ),
        (
            "rimp2",
            "energy",
            1,
            "[scf]\nreference_file = \"a\"\nsave_reference = \"b\"\n",
            "cannot both be set",
        ),
        (
            "rimp2",
            "energy",
            1,
            "[scf]\nreference_file = \"a\"\nread_reference = \"b\"\n",
            "cannot both be set",
        ),
        (
            "rimp2",
            "energy",
            1,
            "[scf]\nreference_file = \"\"\n",
            "empty string",
        ),
        (
            "rimp2",
            "energy",
            1,
            "[scf]\nreference_file = \"a\"\ncheck_stability = true\n",
            "check_stability",
        ),
        (
            "rhf",
            "energy",
            1,
            "[scf]\nreference_file = \"a\"\n",
            "kind = \"rhf\"",
        ),
        (
            "rimp2",
            "optimize",
            1,
            "[scf]\nreference_file = \"a\"\n",
            "task = \"energy\" only",
        ),
    ] {
        let e = reference(&cfg(kind, task, mult, extra))
            .expect_err(&format!("{kind}/{task}/{mult}: {extra}"));
        assert!(e.contains(needle), "{kind}/{task}: {e}");
    }
    // Saving a reference whose run also checks stability is fine: the
    // verdict is simply not stored.
    reference(&cfg(
        "rimp2",
        "energy",
        1,
        "[scf]\nsave_reference = \"a\"\ncheck_stability = true\n",
    ))
    .unwrap();
}

// ---- [pcm] ----

#[test]
fn pcm_solvent_and_epsilon_build_the_same_config() {
    let a = cfg("rhf", "energy", 1, "[pcm]\nsolvent = \"Water\"\n");
    let b = cfg(
        "rhf",
        "energy",
        1,
        "[pcm]\nepsilon = 78.4\nlebedev_order = 110\n",
    );
    let pa = a.pcm.as_ref().unwrap().to_pcm_config().unwrap();
    let pb = b.pcm.as_ref().unwrap().to_pcm_config().unwrap();
    assert_eq!(pa.epsilon, pb.epsilon);
    assert_eq!(pa.lebedev_order, pb.lebedev_order);
    assert_eq!(pa.vdw_scale, ferric_pcm::PcmConfig::water().vdw_scale);
    a.validate_cli_wired_keys().unwrap();
}

#[test]
fn pcm_values_are_strict() {
    for (body, needle) in [
        ("[pcm]\n", "needs epsilon"),
        (
            "[pcm]\nepsilon = 4.0\nsolvent = \"thf\"\n",
            "both epsilon and solvent",
        ),
        ("[pcm]\nsolvent = \"watr\"\n", "not recognised"),
        ("[pcm]\nepsilon = 1.0\n", "must be > 1.0"),
        ("[pcm]\nepsilon = nan\n", "finite"),
        (
            "[pcm]\nsolvent = \"water\"\nlebedev_order = 195\n",
            "lebedev_order",
        ),
    ] {
        refused(&cfg("rhf", "energy", 1, body), needle);
    }
    // A typo'd key is a parse error (deny_unknown_fields).
    let src = "[molecule]\nxyz = \"x.xyz\"\n[basis]\nname = \"sto-3g\"\n\
               [method]\nkind = \"rhf\"\n[pcm]\nsolvnt = \"water\"\n";
    assert!(toml::from_str::<Config>(src).is_err());
}

/// COSMO has no analytic gradient: every gradient-consuming task refuses
/// it at load; energy stays accepted. Removing the `[cosmo]` guard in
/// `validate_cli_wired_keys` fails the `refused` calls.
#[test]
fn cosmo_has_no_gradient_so_only_energy_is_accepted() {
    let body = "[cosmo]\nepsilon = 78.39\n";
    for kind in ["rhf", "uhf", "rohf", "ksdft"] {
        cfg(kind, "energy", 1, body)
            .validate_cli_wired_keys()
            .unwrap_or_else(|e| panic!("{kind} energy: {e}"));
        for task in ["optimize", "frequencies"] {
            refused(&cfg(kind, task, 1, body), "COSMO has no analytic gradient");
        }
    }
}

#[test]
fn pcm_scope_is_scf_kinds_and_pdep_rpa_on_energy() {
    for kind in ["rhf", "uhf", "rohf", "ksdft", "pdep-rpa"] {
        cfg(kind, "energy", 1, "[pcm]\nsolvent = \"water\"\n")
            .validate_cli_wired_keys()
            .unwrap_or_else(|e| panic!("{kind}: {e}"));
    }
    refused(
        &cfg("rimp2", "energy", 1, "[pcm]\nsolvent = \"water\"\n"),
        "wired for method.kind",
    );
    for kind in ["rhf", "uhf", "rohf", "ksdft"] {
        cfg(kind, "optimize", 1, "[pcm]\nsolvent = \"water\"\n")
            .validate_cli_wired_keys()
            .unwrap_or_else(|e| panic!("{kind} optimize: {e}"));
    }
    refused(
        &cfg("rhf", "frequencies", 1, "[pcm]\nsolvent = \"water\"\n"),
        "gradient term is wired into task = \"optimize\"",
    );
    refused(
        &cfg("pdep-rpa", "optimize", 1, "[pcm]\nsolvent = \"water\"\n"),
        "gradient term is wired into task = \"optimize\"",
    );
    refused(
        &cfg(
            "rhf",
            "energy",
            1,
            "[pcm]\nsolvent = \"water\"\n[cosmo]\nepsilon = 78.39\n",
        ),
        "solvating the molecule twice",
    );
    refused(
        &cfg(
            "pdep-rpa",
            "energy",
            1,
            "[pcm]\nsolvent = \"water\"\n[rpa]\nexport_npz = \"x.npz\"\n",
        ),
        "export_npz",
    );
}

// ---- [scf] stability_descent ----

#[test]
fn stability_descent_is_rhf_uhf_ksdft_on_energy_only() {
    let sd = "[scf]\nstability_descent = true\n";
    for (kind, mult) in [
        ("uhf", 3),
        ("uhf", 1),
        ("ksdft", 3),
        ("ksdft", 1),
        ("rhf", 1),
    ] {
        cfg(kind, "energy", mult, sd)
            .validate_cli_wired_keys()
            .unwrap_or_else(|e| panic!("{kind} mult {mult}: {e}"));
    }
    refused(
        &cfg("rohf", "energy", 3, sd),
        "ROHF/ROKS has no implemented",
    );
    refused(&cfg("rimp2", "energy", 1, sd), "\"rhf\", \"uhf\" and");
    refused(&cfg("uhf", "optimize", 3, sd), "task = \"energy\" only");
    refused(&cfg("rhf", "optimize", 1, sd), "task = \"energy\" only");
    // Default off.
    assert!(!cfg("uhf", "energy", 3, "").scf.stability_descent);
}

// ---- [scf] symmetry / irrep_nelec ----

#[test]
fn symmetry_is_closed_shell_rhf_or_rks_energy_only() {
    let on = "[scf]\nsymmetry = true\nirrep_nelec = { A1 = 4, B2 = 2 }\n";
    let c = cfg("rhf", "energy", 1, on);
    c.validate_cli_wired_keys().unwrap();
    assert_eq!(c.scf.irrep_nelec.as_ref().unwrap()["A1"], 4);
    let sym = "[scf]\nsymmetry = true\n";
    refused(&cfg("rhf", "optimize", 1, sym), "task = \"energy\" only");
    refused(&cfg("rhf", "frequencies", 1, sym), "task = \"energy\" only");
    refused(&cfg("uhf", "energy", 3, sym), "kind = \"rhf\"");
    refused(&cfg("rimp2", "energy", 1, sym), "kind = \"rhf\"");
    refused(&cfg("rhf", "energy", 3, sym), "closed-shell singlets");
    // Closed-shell RKS is wired: rhf + [dft] functional, and ksdft.
    let rks = "[scf]\nsymmetry = true\n[dft]\nfunctional = \"PBE\"\n";
    cfg("rhf", "energy", 1, rks)
        .validate_cli_wired_keys()
        .unwrap();
    cfg("ksdft", "energy", 1, rks)
        .validate_cli_wired_keys()
        .unwrap();
    refused(
        &cfg(
            "ksdft",
            "energy",
            1,
            "[scf]\nsymmetry = true\n[dft]\nfunctional = \"PBE\"\ndispersion = \"d3bj\"\n",
        ),
        "[dft] dispersion",
    );
    refused(&cfg("ksdft", "energy", 3, rks), "closed-shell singlets");
    refused(&cfg("ksdft", "optimize", 1, rks), "task = \"energy\" only");
    refused(
        &cfg("rhf", "energy", 1, "[scf]\nirrep_nelec = { A1 = 4 }\n"),
        "requires [scf] symmetry",
    );
    for (extra, key) in [
        ("df_guess = true\n", "df_guess"),
        ("df_increments = true\n", "df_increments"),
        ("soscf = true\n", "soscf"),
        ("aurora = true\n", "aurora"),
        ("stability_descent = true\n", "check_stability"),
        ("mom_after_iter = 2\n", "mom_after_iter"),
        ("mom_reference = \"previous\"\n", "mom_reference"),
        ("k_builder = \"cosx\"\n", "cosx"),
        ("[[scf.ladder]]\nmax_iter = 3\n", "[[scf.ladder]]"),
    ] {
        let src = format!("[scf]\nsymmetry = true\n{extra}");
        refused(&cfg("rhf", "energy", 1, &src), key);
    }
    // Default off: no refusal for any kind.
    let off = cfg("uhf", "energy", 3, "");
    off.validate_cli_wired_keys().unwrap();
    assert!(!off.scf.symmetry && off.scf.irrep_nelec.is_none());
}

// ---- [scf] aurora / trah_trigger ----

#[test]
fn accelerator_keys_are_scoped_and_default_off() {
    let c = cfg(
        "rhf",
        "energy",
        1,
        "[scf]\naurora = true\ntrah_trigger = 0.01\n",
    );
    c.validate_cli_wired_keys().unwrap();
    assert!(c.scf.aurora && c.scf.trah_trigger == Some(0.01));
    let d = cfg("rhf", "energy", 1, "");
    assert!(!d.scf.aurora && d.scf.trah_trigger.is_none());
    cfg("uhf", "energy", 3, "[scf]\ntrah_trigger = 0.01\n")
        .validate_cli_wired_keys()
        .unwrap();
    refused(
        &cfg("uhf", "energy", 3, "[scf]\naurora = true\n"),
        "closed-shell RHF only",
    );
    refused(
        &cfg("rhf", "energy", 3, "[scf]\naurora = true\n"),
        "closed-shell RHF only",
    );
    refused(
        &cfg("ksdft", "energy", 1, "[scf]\naurora = true\n"),
        "closed-shell RHF only",
    );
    refused(
        &cfg("rohf", "energy", 3, "[scf]\ntrah_trigger = 0.01\n"),
        "\"rhf\" and \"uhf\" only",
    );
    refused(
        &cfg("rhf", "energy", 1, "[scf]\ntrah_trigger = 0.0\n"),
        "positive",
    );
}

/// The CLI text is pinned byte for byte: `[scf] ` + the
/// `InvalidTrahTrigger` Display shared with the Python frontend.
#[test]
fn trah_trigger_refusal_message_is_exact() {
    for (toml, shown) in [
        ("0.0", "0"),
        ("-0.5", "-0.5"),
        ("nan", "NaN"),
        ("inf", "inf"),
    ] {
        let c = cfg(
            "rhf",
            "energy",
            1,
            &format!("[scf]\ntrah_trigger = {toml}\n"),
        );
        let e = c.validate_cli_wired_keys().expect_err("must be refused");
        assert_eq!(
            e,
            format!("[scf] trah_trigger must be a positive number, got {shown}")
        );
    }
}

// ---- [dft] grid_radial / grid_angular ----

#[test]
fn grid_keys_build_the_python_equivalent_grid() {
    let c = cfg(
        "ksdft",
        "energy",
        1,
        "[dft]\nfunctional = \"PBE\"\ngrid_radial = 99\ngrid_angular = 302\n",
    );
    c.validate_dft_section().unwrap();
    c.validate_cli_wired_keys().unwrap();
    let g = c.dft.grid_config(None, None).unwrap().unwrap();
    let sized = ferric_dft::grid::AtomicGridConfig::production_sized(99, 302);
    assert_eq!((g.n_radial, g.n_angular, g.prune), (99, 302, sized.prune));
    assert_eq!(g.weight_cut, sized.weight_cut);
    // One key alone keeps the other at the production default.
    let c = cfg("ksdft", "energy", 1, "[dft]\ngrid_angular = 302\n");
    let g = c.dft.grid_config(None, None).unwrap().unwrap();
    let d = ferric_dft::grid::AtomicGridConfig::production();
    assert_eq!((g.n_radial, g.n_angular), (d.n_radial, 302));
    // No key at all: None, which every KS path resolves to the production grid.
    assert!(cfg("ksdft", "energy", 1, "")
        .dft
        .grid_config(None, None)
        .unwrap()
        .is_none());
}

#[test]
fn grid_keys_are_refused_where_they_cannot_apply() {
    let bad_ang = cfg(
        "ksdft",
        "energy",
        1,
        "[dft]\nfunctional = \"PBE\"\ngrid_angular = 147\n",
    );
    let e = bad_ang.validate_dft_section().unwrap_err();
    assert!(e.contains("not a supported Lebedev order"), "{e}");
    for n_ang in [974, 1202] {
        let c = cfg(
            "ksdft",
            "energy",
            1,
            &format!("[dft]\nfunctional = \"PBE\"\ngrid_angular = {n_ang}\n"),
        );
        c.validate_dft_section().unwrap();
        assert_eq!(
            c.dft.grid_config(None, None).unwrap().unwrap().n_angular,
            n_ang
        );
    }
    let zero = cfg(
        "ksdft",
        "energy",
        1,
        "[dft]\nfunctional = \"PBE\"\ngrid_radial = 0\n",
    );
    assert!(zero.validate_dft_section().unwrap_err().contains("> 0"));
    let hf = cfg("rhf", "energy", 1, "[dft]\ngrid_radial = 99\n");
    assert!(hf
        .validate_dft_section()
        .unwrap_err()
        .contains("no Kohn-Sham grid"));
    // A custom grid is differentiated on that grid, so optimize is allowed.
    cfg("ksdft", "optimize", 1, "[dft]\ngrid_radial = 99\n")
        .validate_cli_wired_keys()
        .unwrap();
    let gw = cfg(
        "gw",
        "energy",
        1,
        "[dft]\ngrid_radial = 99\n[rpa]\nxc = \"PBE\"\n",
    );
    assert!(gw.validate_dft_section().unwrap_err().contains("gw"));
}

// ---- [dft] grid_partition ----

/// `[dft] grid_partition` parses strictly and lands on the grid config:
/// absent keeps the production grid (`None`, whose partition is
/// `DEFAULT_PARTITION`); `"becke"` and `"ssf"` (or `"stratmann"`) build the
/// production sizes on that partition, and keep it beside the other grid
/// keys; an unknown value is an error; and it is refused on a kind with no
/// KS grid and on `gw`.
#[test]
fn grid_partition_parses_strictly() {
    use ferric_dft::becke::PartitionScheme;
    let c = cfg("ksdft", "energy", 1, "[dft]\nfunctional = \"PBE\"\n");
    assert!(c.dft.grid_config(None, None).unwrap().is_none());
    assert_eq!(
        ferric_dft::grid::AtomicGridConfig::production().partition,
        ferric_dft::grid::DEFAULT_PARTITION
    );
    for (value, want) in [
        ("becke", PartitionScheme::Becke),
        ("ssf", PartitionScheme::Ssf),
        ("stratmann", PartitionScheme::Ssf),
        ("Becke", PartitionScheme::Becke),
    ] {
        let c = cfg(
            "ksdft",
            "energy",
            1,
            &format!("[dft]\nfunctional = \"PBE\"\ngrid_partition = \"{value}\"\n"),
        );
        c.validate_dft_section().unwrap();
        c.validate_cli_wired_keys().unwrap();
        let g = c.dft.grid_config(None, None).unwrap().unwrap();
        let d = ferric_dft::grid::AtomicGridConfig::production();
        assert_eq!(
            (g.n_radial, g.n_angular, g.prune, g.weight_cut),
            (d.n_radial, d.n_angular, d.prune, d.weight_cut),
            "{value}"
        );
        assert_eq!(g.partition, want, "{value}");
    }
    // Beside the other grid keys.
    let c = cfg(
        "ksdft",
        "optimize",
        1,
        "[dft]\ngrid_radial = 99\ngrid_angular = 434\ngrid_partition = \"becke\"\n",
    );
    c.validate_cli_wired_keys().unwrap();
    let g = c.dft.grid_config(None, None).unwrap().unwrap();
    assert_eq!((g.n_radial, g.n_angular), (99, 434));
    assert_eq!(g.partition, PartitionScheme::Becke);
    // A size key alone keeps the production partition.
    let c = cfg("ksdft", "energy", 1, "[dft]\ngrid_angular = 434\n");
    let g = c.dft.grid_config(None, None).unwrap().unwrap();
    assert_eq!(g.partition, ferric_dft::grid::DEFAULT_PARTITION);
    // Unknown values are errors.
    let c = cfg(
        "ksdft",
        "energy",
        1,
        "[dft]\nfunctional = \"PBE\"\ngrid_partition = \"hirshfeld\"\n",
    );
    let e = c.validate_dft_section().unwrap_err();
    assert!(e.contains("grid_partition"), "{e}");
    assert!(c.dft.grid_config(None, None).is_err());
    // No KS grid to partition, and gw's fixed v_xc grid.
    let e = cfg("rhf", "energy", 1, "[dft]\ngrid_partition = \"becke\"\n")
        .validate_dft_section()
        .unwrap_err();
    assert!(e.contains("no Kohn-Sham grid"), "{e}");
    let e = cfg("gw", "energy", 1, "[dft]\ngrid_partition = \"becke\"\n")
        .validate_dft_section()
        .unwrap_err();
    assert!(e.contains("grid_partition"), "{e}");
}

// ---- [dft] grid_weight_cut ----

/// `[dft] grid_weight_cut` parses strictly: absent (and `0`) is no cutoff
/// and keeps the default-grid `None`; a valid value lands on the grid
/// config alone or next to the other grid keys; negative / NaN / infinite
/// values are errors (never a silent "off"); and a cutoff on a kind with no
/// KS grid, or on `gw`, is refused like the size keys.
#[test]
fn grid_weight_cut_parses_strictly() {
    // Absent: no cutoff, and no explicit grid config at all.
    let c = cfg("ksdft", "energy", 1, "[dft]\nfunctional = \"PBE\"\n");
    assert!(c.dft.grid_weight_cut.is_none());
    assert!(c.dft.grid_config(None, None).unwrap().is_none());

    // Present and valid: the production grid with this cutoff.
    let c = cfg(
        "ksdft",
        "energy",
        1,
        "[dft]\nfunctional = \"PBE\"\ngrid_weight_cut = 1e-14\n",
    );
    c.validate_dft_section().unwrap();
    c.validate_cli_wired_keys().unwrap();
    let g = c.dft.grid_config(None, None).unwrap().unwrap();
    let d = ferric_dft::grid::AtomicGridConfig::production();
    assert_eq!(
        (g.n_radial, g.n_angular, g.prune),
        (d.n_radial, d.n_angular, d.prune)
    );
    assert_eq!(g.weight_cut, Some(1e-14));
    // Next to the other grid keys and a prune scheme.
    let c = cfg(
        "ksdft",
        "energy",
        1,
        "[dft]\ngrid_radial = 99\ngrid_angular = 302\ngrid_prune = \"nwchem\"\ngrid_weight_cut = 1e-12\n",
    );
    let g = c
        .dft
        .grid_config(Some(ferric_dft::prune::PruneScheme::NwchemLike), None)
        .unwrap()
        .unwrap();
    assert_eq!((g.n_radial, g.n_angular), (99, 302));
    assert_eq!(g.prune, Some(ferric_dft::prune::PruneScheme::NwchemLike));
    assert_eq!(g.weight_cut, Some(1e-12));
    // Optimize differentiates the cut energy: allowed.
    cfg("ksdft", "optimize", 1, "[dft]\ngrid_weight_cut = 1e-14\n")
        .validate_cli_wired_keys()
        .unwrap();

    // Zero (float or integer TOML) is "off": the production grid without a
    // cutoff, and harmless on a kind with no KS grid.
    for zero in ["0.0", "0"] {
        let c = cfg(
            "rhf",
            "energy",
            1,
            &format!("[dft]\ngrid_weight_cut = {zero}\n"),
        );
        assert_eq!(c.dft.grid_weight_cut(), Ok(None), "{zero}");
        let g = c.dft.grid_config(None, None).unwrap().unwrap();
        assert_eq!(g.weight_cut, None, "{zero}");
        assert_eq!(
            g.prune,
            ferric_dft::grid::AtomicGridConfig::production().prune,
            "{zero}"
        );
        c.validate_dft_section().unwrap();
    }

    // Invalid values: hard errors from both the accessor and the grid build.
    for bad in ["-1e-14", "nan", "inf", "-inf"] {
        let c = cfg(
            "ksdft",
            "energy",
            1,
            &format!("[dft]\nfunctional = \"PBE\"\ngrid_weight_cut = {bad}\n"),
        );
        let e = c.dft.grid_weight_cut().unwrap_err();
        assert!(e.contains("grid_weight_cut"), "{bad}: {e}");
        assert!(c.dft.grid_config(None, None).is_err(), "{bad}");
        assert!(c.validate_dft_section().is_err(), "{bad}");
    }

    // A string is not a number: the TOML itself is rejected.
    assert!(toml::from_str::<Config>(
        "[molecule]\nxyz = \"water.xyz\"\n[basis]\nname = \"sto-3g\"\n\
         [method]\nkind = \"ksdft\"\n[dft]\ngrid_weight_cut = \"1e-14\"\n"
    )
    .is_err());

    // No KS grid to cut, and gw's v_xc on the default grid: refused.
    let hf = cfg("rhf", "energy", 1, "[dft]\ngrid_weight_cut = 1e-14\n");
    assert!(hf
        .validate_dft_section()
        .unwrap_err()
        .contains("no Kohn-Sham grid"));
    let gw = cfg(
        "gw",
        "energy",
        1,
        "[dft]\ngrid_weight_cut = 1e-14\n[rpa]\nxc = \"PBE\"\n",
    );
    assert!(gw.validate_dft_section().unwrap_err().contains("gw"));
    // "Off" values still move a gw reference off the default grid.
    for key in ["grid_prune = \"none\"", "grid_weight_cut = 0"] {
        let gw = cfg(
            "gw",
            "energy",
            1,
            &format!("[dft]\n{key}\n[rpa]\nxc = \"PBE\"\n"),
        );
        let e = gw.validate_dft_section().unwrap_err();
        assert!(e.contains("gw"), "{key}: {e}");
    }
}

// ---- smeared [external_potential] charges ----

#[test]
fn a_width_makes_a_charge_smeared_and_is_validated() {
    let c = cfg(
        "rhf",
        "energy",
        1,
        "[[external_potential.point_charges]]\nq = 0.5\nx = 0.0\ny = 0.0\nz = 5.0\n\
         [[external_potential.point_charges]]\nq = -0.3\nx = 1.0\ny = 0.0\nz = 6.0\nwidth = 0.8\n",
    );
    c.external_potential.validate().unwrap();
    let ep = c.external_potential.to_external_potential().unwrap();
    assert_eq!(ep.point_charges.len(), 1);
    assert_eq!(ep.point_charges[0].q, 0.5);
    assert_eq!(ep.smeared_charges.len(), 1);
    let s = ep.smeared_charges[0];
    assert_eq!((s.q, s.x, s.z, s.width), (-0.3, 1.0, 6.0, 0.8));
    for w in ["0.0", "-1.0", "nan", "inf"] {
        let c = cfg(
            "rhf",
            "energy",
            1,
            &format!(
                "[[external_potential.point_charges]]\nq = 1.0\nx = 0.0\ny = 0.0\n\
                 z = 5.0\nwidth = {w}\n"
            ),
        );
        let e = c.external_potential.validate().unwrap_err();
        assert!(e.contains("point_charges[0]") && e.contains("width"), "{e}");
    }
}

// ---- [mp2] oo_* ----

#[test]
fn oo_keys_are_oo_rimp2_only_and_range_checked() {
    let oo = "[mp2]\noo_max_iter = 50\noo_grad_conv = 1e-6\noo_level_shift = 0.2\n\
              oo_diis_size = 4\n";
    cfg("oo-rimp2", "energy", 1, oo)
        .validate_cli_wired_keys()
        .unwrap();
    cfg("oo-rimp2", "energy", 2, oo)
        .validate_cli_wired_keys()
        .unwrap();
    refused(&cfg("rimp2", "energy", 1, oo), "oo-rimp2\" only");
    for (body, needle) in [
        ("[mp2]\noo_max_iter = 0\n", "oo_max_iter"),
        ("[mp2]\noo_diis_size = 0\n", "oo_diis_size"),
        ("[mp2]\noo_grad_conv = 0.0\n", "oo_grad_conv"),
        ("[mp2]\noo_level_shift = -0.1\n", "oo_level_shift"),
    ] {
        refused(&cfg("oo-rimp2", "energy", 1, body), needle);
    }
}

// ---- [mp2] terf_omega / att-rimp2 attenuator ----

#[test]
fn rs_scan_keys_are_strict() {
    cfg(
        "rs-mp2-rpa",
        "energy",
        1,
        "[mp2]\nomega_scan = [0.2, 0.42]\nformulations = [\"lr-rings\", \"mixed-rings\"]\n",
    )
    .validate_cli_wired_keys()
    .unwrap();
    for (body, needle) in [
        ("[mp2]\nomega_scan = []\n", "non-empty"),
        (
            "[mp2]\nomega_scan = [0.2, -1.0]\n",
            "non-empty list of finite",
        ),
        (
            "[mp2]\nomega_scan = [0.2]\nomega = 0.4\n",
            "mutually exclusive",
        ),
        (
            "[mp2]\nomega_scan = [0.2]\nr0_sweep = [1.0]\n",
            "mutually exclusive",
        ),
        ("[mp2]\nformulations = []\n", "must not be empty"),
        ("[mp2]\nformulations = [\"t\"]\n", "unknown"),
        (
            "[mp2]\nformulations = [\"lr-rings\", \"lr-rings\"]\n",
            "twice",
        ),
        (
            "[mp2]\nformulations = [\"lr-rings\"]\nformulation = \"lr-rings\"\n",
            "mutually exclusive",
        ),
    ] {
        refused(&cfg("rs-mp2-rpa", "energy", 1, body), needle);
    }
    refused(
        &cfg("rimp2", "energy", 1, "[mp2]\nomega_scan = [0.2]\n"),
        "rs-mp2-rpa",
    );
}

#[test]
fn rs_mp2_rpa_earlier_formulation_names_select_the_same_run() {
    use ferric_rpa::RsMp2RpaFormulation::{LrRings, MixedRings};
    let run = |mp2: &str| cfg("rs-mp2-rpa", "energy", 1, &format!("[mp2]\n{mp2}\n"));
    for (mp2, want) in [
        ("omega = 0.42", vec![LrRings]),
        ("formulation = \"lr-rings\"", vec![LrRings]),
        ("formulation = \"delta-lr\"", vec![LrRings]),
        ("formulation = \"mixed-rings\"", vec![MixedRings]),
        ("formulation = \"coupled-rings\"", vec![MixedRings]),
        (
            "formulations = [\"coupled-rings\", \"lr-rings\"]",
            vec![MixedRings, LrRings],
        ),
        (
            "formulation = \"delta-lr\"\nlr_aux_threshold = 1e-2",
            vec![LrRings],
        ),
    ] {
        let c = run(mp2);
        c.validate_cli_wired_keys()
            .unwrap_or_else(|e| panic!("{mp2}: {e}"));
        assert_eq!(c.mp2.rs_formulations(), Ok(want), "{mp2}");
    }
    // One formulation under both of its names is a repeat.
    refused(&run("formulations = [\"lr-rings\", \"delta-lr\"]"), "twice");
    // The drivers index the list, so an empty one is an error here too.
    let empty = run("formulations = []");
    refused(&empty, "[mp2] formulations must not be empty");
    assert_eq!(
        empty.mp2.rs_formulations(),
        Err("[mp2] formulations must not be empty".to_string())
    );
    let e = run("formulation = \"split\"")
        .mp2
        .rs_formulations()
        .unwrap_err();
    assert!(e.contains("\"lr-rings\" or \"mixed-rings\""), "{e}");
}

#[test]
fn rs_scan_both_needs_omega_scan_and_r0_sweep() {
    cfg(
        "rs-mp2-rpa",
        "energy",
        1,
        "[mp2]\nattenuator = \"both\"\nomega_scan = [0.2]\nr0_sweep = [1.0]\n",
    )
    .validate_cli_wired_keys()
    .unwrap();
    for body in [
        "[mp2]\nattenuator = \"both\"\nr0_sweep = [1.0]\n",
        "[mp2]\nattenuator = \"both\"\nomega_scan = [0.2]\n",
    ] {
        refused(&cfg("rs-mp2-rpa", "energy", 1, body), "needs omega_scan");
    }
}

#[test]
fn terf_omega_needs_rs_mp2_rpa_with_terf() {
    cfg(
        "rs-mp2-rpa",
        "energy",
        1,
        "[mp2]\nattenuator = \"terf\"\nterf_omega = 0.5\n",
    )
    .validate_cli_wired_keys()
    .unwrap();
    refused(
        &cfg("rs-mp2-rpa", "energy", 1, "[mp2]\nterf_omega = 0.5\n"),
        "attenuator = \"terf\" only",
    );
    refused(
        &cfg(
            "att-rimp2",
            "energy",
            1,
            "[mp2]\natt_operator = \"terfc\"\nterf_omega = 0.5\n",
        ),
        "rs-mp2-rpa",
    );
    refused(
        &cfg(
            "rs-mp2-rpa",
            "energy",
            1,
            "[mp2]\nattenuator = \"terf\"\nterf_omega = -1.0\n",
        ),
        "finite and > 0",
    );
}

#[test]
fn rings_is_read_by_rs_mp2_rpa_only_and_strictly_parsed() {
    for v in ["needed", "all"] {
        cfg(
            "rs-mp2-rpa",
            "energy",
            1,
            &format!("[mp2]\nrings = \"{v}\"\n"),
        )
        .validate_cli_wired_keys()
        .unwrap();
    }
    refused(
        &cfg("rs-mp2-rpa", "energy", 1, "[mp2]\nrings = \"some\"\n"),
        "expected \"needed\" or \"all\"",
    );
    refused(
        &cfg("att-rimp2", "energy", 1, "[mp2]\nrings = \"all\"\n"),
        "rs-mp2-rpa\" only",
    );
}

/// `[mp2] rpa_route` and its windows: parsed strictly, read by `drpa` without `[local]`.
#[test]
fn rpa_route_is_strict_and_belongs_to_the_full_rank_drpa() {
    use ferric_rpa::rpa_route::RpaRoute;
    let parsed = |kind: &str, mp2: &str, rest: &str| {
        let c = cfg(kind, "energy", 1, &format!("[mp2]\n{mp2}\n{rest}"));
        c.validate_cli_wired_keys()
            .and_then(|()| c.mp2.full_rank_rpa())
    };
    assert_eq!(parsed("drpa", "", "").unwrap().0, RpaRoute::LogDet);
    let (route, windows) = parsed(
        "drpa",
        "rpa_route = \"imaginary-time\"\nrpa_local_fit = [6.0, 9.0]\nrpa_propagator = [8.0, 10.0]",
        "",
    )
    .unwrap();
    assert_eq!(route, RpaRoute::ImaginaryTime);
    assert_eq!(windows.local_fit, Some((6.0, 9.0)));
    assert_eq!(windows.propagator, Some((8.0, 10.0)));
    let time = "rpa_route = \"imaginary-time\"\n";
    for (kind, mp2, rest, word) in [
        (
            "drpa",
            "rpa_route = \"time\"".to_string(),
            "",
            "unknown route",
        ),
        (
            "drpa",
            "rpa_local_fit = [6.0, 9.0]".into(),
            "",
            "imaginary-time",
        ),
        (
            "drpa",
            format!("{time}rpa_local_fit = [6.0]"),
            "",
            "two numbers",
        ),
        (
            "drpa",
            format!("{time}rpa_local_fit = [9.0, 6.0]"),
            "",
            "inner < outer",
        ),
        (
            "drpa",
            format!("{time}rpa_propagator = [8.0, 10.0]"),
            "",
            "needs the local-fit",
        ),
        (
            "drpa",
            time.into(),
            "[local]\nscheme = \"amplitude-threshold\"\neps = 1e-5\n",
            "[local]",
        ),
    ] {
        let e = parsed(kind, &mp2, rest).unwrap_err();
        assert!(e.contains(word), "{mp2}: {e}");
    }
}

#[test]
fn lr_propagator_refuses_the_truncation_of_the_dense_drpa() {
    let body = |trunc: &str| {
        let extra = format!(
            "[mp2]\nlr_aux_threshold = 1e-2\nlr_local_fit = [4.0, 7.0]\n\
             lr_propagator = [8.0, 10.0]\n[rpa]\n{trunc}\n"
        );
        cfg("rs-mp2-rpa", "energy", 1, &extra)
    };
    refused(&body("trunc_thresh = 1e-4"), "trunc_thresh");
    refused(&body("trunc_thresh = 1e-4"), "lr_propagator");
    body("n_quad = 12").validate_cli_wired_keys().unwrap();
    body("trunc_thresh = 0.0")
        .validate_cli_wired_keys()
        .unwrap();
}

#[test]
fn the_local_long_range_keys_need_the_small_set_and_each_other() {
    let run = |kind: &str, body: &str| {
        cfg(
            kind,
            "energy",
            1,
            &format!("[mp2]\nlr_aux_threshold = 1e-2\n{body}\n"),
        )
    };
    let all = "lr_local_fit = [4.0, 7.0]\nlr_propagator = [8.0, 10.0]";
    for body in ["lr_local_fit = [4.0, 7.0]", all] {
        run("rs-mp2-rpa", body).validate_cli_wired_keys().unwrap();
    }
    let fit = run("rs-mp2-rpa", all)
        .mp2
        .lr_local("rs-mp2-rpa")
        .unwrap()
        .unwrap();
    assert_eq!(
        (fit.outer, fit.response.unwrap().propagator),
        (7.0, (8.0, 10.0))
    );
    for (kind, body, want) in [
        ("drpa", "lr_local_fit = [4.0, 7.0]", "rs-mp2-rpa"),
        ("rs-mp2-rpa", "lr_local_fit = [4.0]", "two numbers"),
        ("rs-mp2-rpa", "lr_local_fit = [7.0, 4.0]", "lr_local_fit"),
        (
            "rs-mp2-rpa",
            "lr_propagator = [8.0, 10.0]",
            "needs lr_local_fit",
        ),
        (
            "rs-mp2-rpa",
            "lr_local_fit = [4.0, 7.0]\nlr_propagator = [10.0, 8.0]",
            "lr_propagator",
        ),
    ] {
        refused(&run(kind, body), want);
    }
    let no_set = cfg(
        "rs-mp2-rpa",
        "energy",
        1,
        "[mp2]\nlr_local_fit = [4.0, 7.0]\n",
    );
    refused(&no_set, "lr_aux_threshold");
}

#[test]
fn lr_aux_threshold_is_read_by_lr_rings_only_and_must_be_usable() {
    let run = |kind: &str, body: &str| {
        let body = format!("[mp2]\nlr_aux_threshold = {body}\n");
        cfg(kind, "energy", 1, &body)
    };
    for body in [
        "1e-2",
        "1e-2\nformulation = \"lr-rings\"",
        "1e-2\nformulations = [\"lr-rings\"]",
        "1e-2\nattenuator = \"both\"\nomega_scan = [0.4]\nr0_sweep = [1.0]",
    ] {
        run("rs-mp2-rpa", body).validate_cli_wired_keys().unwrap();
    }
    for (kind, body, want) in [
        ("drpa", "1e-2", "lr_aux_threshold"),
        ("att-rimp2", "1e-2", "lr_aux_threshold"),
        (
            "rs-mp2-rpa",
            "1e-2\nformulation = \"mixed-rings\"",
            "belongs to formulation",
        ),
        (
            "rs-mp2-rpa",
            "1e-2\nformulations = [\"lr-rings\", \"mixed-rings\"]",
            "belongs to formulation",
        ),
        ("rs-mp2-rpa", "0.0", "between 0 and 1"),
        ("rs-mp2-rpa", "1.0", "between 0 and 1"),
        ("rs-mp2-rpa", "nan", "between 0 and 1"),
    ] {
        refused(&run(kind, body), want);
    }
}

/// The terfc att-rimp2 gradient runs closed and open shell: both
/// gradient tasks pass the task check at multiplicity 1 and 3, with terfc
/// and with the erfc operator.
#[test]
fn att_rimp2_gradient_tasks_admit_terfc_at_any_multiplicity() {
    for task in ["optimize", "frequencies"] {
        for mult in [1, 3] {
            cfg(
                "att-rimp2",
                task,
                mult,
                "[mp2]\natt_operator = \"terfc\"\natt_r0 = 1.0\n",
            )
            .validate_task_compat()
            .unwrap_or_else(|e| panic!("{task}: terfc at multiplicity {mult} refused: {e}"));
        }
        for mult in [1, 3] {
            cfg("att-rimp2", task, mult, "[mp2]\nomega = 0.5\n")
                .validate_task_compat()
                .unwrap_or_else(|e| panic!("{task}: erfc refused: {e}"));
        }
    }
    cfg(
        "att-rimp2",
        "energy",
        1,
        "[mp2]\natt_operator = \"terfc\"\natt_r0 = 1.0\n",
    )
    .validate_task_compat()
    .unwrap();
}

#[test]
fn att_rimp2_operator_is_strict_and_keys_match_the_operator() {
    let op = |body: &str| cfg("att-rimp2", "energy", 1, body).mp2.att_rimp2_op();
    assert_eq!(op("").unwrap(), AttRimp2Op::Erfc);
    assert_eq!(
        op("[mp2]\natt_operator = \"ERFC\"\n").unwrap(),
        AttRimp2Op::Erfc
    );
    assert_eq!(
        op("[mp2]\natt_operator = \"terfc\"\n").unwrap(),
        AttRimp2Op::Terfc
    );
    assert_eq!(
        op("[mp2]\natt_operator = \"terfc\"\natt_r0 = 1.2\n").unwrap(),
        AttRimp2Op::Terfc
    );
    for (body, needle) in [
        ("[mp2]\natt_operator = \"terf\"\n", "unknown value"),
        (
            "[mp2]\natt_r0 = 1.0\n",
            "not read by att-rimp2's default erfc",
        ),
        (
            "[mp2]\natt_operator = \"terfc\"\nomega = 0.4\n",
            "omega is not read",
        ),
        (
            "[mp2]\natt_operator = \"terfc\"\natt_r0 = 0.0\n",
            "finite and > 0",
        ),
        // The rs-mp2-rpa keys are refused with a pointer to the att_* ones.
        ("[mp2]\nattenuator = \"terfc\"\n", "use att_operator"),
        ("[mp2]\nr0 = 1.0\n", "use att_operator"),
        ("[mp2]\nr0_sweep = [1.0]\n", "use att_operator"),
    ] {
        let e = op(body).unwrap_err();
        assert!(e.contains(needle), "{body}: {e}");
        refused(&cfg("att-rimp2", "energy", 1, body), needle);
    }
}

#[test]
fn terfc_r0_default_is_basis_aware_and_explicit_wins() {
    let bohr_per_ang = ferric_core::units::ANGSTROM_TO_BOHR;
    let c = cfg(
        "att-rimp2",
        "energy",
        1,
        "[mp2]\natt_operator = \"terfc\"\n",
    );
    let r0_ang = |basis: &str| {
        c.mp2
            .att_rimp2_operator(basis)
            .map(|o| o.distance / bohr_per_ang)
    };
    // aTZ uses 1.35, aDZ keeps 1.05; an alias hits the same row.
    assert!((r0_ang("aug-cc-pvtz").unwrap() - 1.35).abs() < 1e-12);
    assert!((r0_ang("AUG-CC-PVDZ").unwrap() - 1.05).abs() < 1e-12);
    assert!((r0_ang("6-31G(d)").unwrap() - 1.75).abs() < 1e-12);
    // Untabulated: hard error, never a silent 1.05.
    let e = r0_ang("sto-3g").unwrap_err();
    assert!(e.contains("set r0 explicitly"), "{e}");
    // Explicit r0 overrides the table, tabulated or not.
    let x = cfg(
        "att-rimp2",
        "energy",
        1,
        "[mp2]\natt_operator = \"terfc\"\natt_r0 = 1.05\n",
    );
    let d = |b: &str| x.mp2.att_rimp2_operator(b).unwrap().distance / bohr_per_ang;
    assert!((d("aug-cc-pvtz") - 1.05).abs() < 1e-12);
    assert!((d("sto-3g") - 1.05).abs() < 1e-12);
}

/// The att-rimp2 operator of `body` in aug-cc-pVDZ (a tabulated basis).
fn att_operator_in_adz(body: &str) -> Result<ferric_integrals::operator::Operator, String> {
    cfg("att-rimp2", "energy", 1, body)
        .mp2
        .att_rimp2_operator("aug-cc-pvdz")
}

#[test]
fn att_omega_decouples_terfc_and_is_strict() {
    use ferric_integrals::operator::{Operator, OperatorKind};
    let bohr_per_ang = ferric_core::units::ANGSTROM_TO_BOHR;
    let op = att_operator_in_adz;
    // Linked default: byte-identical to Operator::terfc(r0).
    let linked = op("[mp2]\natt_operator = \"terfc\"\natt_r0 = 1.0\n").unwrap();
    let want = Operator::terfc(bohr_per_ang);
    assert_eq!(linked.kind, OperatorKind::Terfc);
    assert_eq!(linked.omega, want.omega);
    assert_eq!(linked.distance, want.distance);
    // Decoupled: att_omega in Å⁻¹ reaches the operator in Bohr⁻¹.
    let sharp = op("[mp2]\natt_operator = \"terfc\"\natt_r0 = 1.0\natt_omega = 4.0\n").unwrap();
    assert_eq!(sharp.distance, bohr_per_ang);
    assert!((sharp.omega - 4.0 / bohr_per_ang).abs() < 1e-12);
    assert!((sharp.omega * sharp.distance - 4.0).abs() < 1e-12);
    // erfc: omega Å⁻¹ -> Bohr⁻¹ (default 0.420).
    let e = op("").unwrap();
    assert_eq!(e.kind, OperatorKind::ErfcCoulomb);
    assert!((e.omega - 0.420 / bohr_per_ang).abs() < 1e-12);
    for (body, needle) in [
        (
            "[mp2]\natt_omega = 1.0\n",
            "not read by att-rimp2's default erfc",
        ),
        (
            "[mp2]\natt_operator = \"terfc\"\natt_omega = -1.0\n",
            "att_omega must be finite and > 0",
        ),
        (
            "[mp2]\natt_operator = \"terfc\"\natt_omega = 1.0\nomega = 0.4\n",
            "omega is not read",
        ),
    ] {
        let e = op(body).unwrap_err();
        assert!(e.contains(needle), "{body}: {e}");
    }
    refused(
        &cfg("rimp2", "energy", 1, "[mp2]\natt_omega = 1.0\n"),
        "\"att-rimp2\" only",
    );
}

#[test]
fn ri_section_and_cdd_keys_are_strict() {
    let erfc = "[ri]\nmetric = \"erfc\"\nomega_bohr = 0.1\n";
    for kind in ["rimp2", "laplace-mp2", "laplace-sos-mp2", "pdep-rpa"] {
        let c = cfg(kind, "energy", 1, erfc);
        c.validate_cli_wired_keys().unwrap();
        assert!(!c.ri_fit().unwrap().is_coulomb());
    }
    // absent section: Coulomb, and no CDD route
    let c = cfg("laplace-mp2", "energy", 1, "");
    assert!(c.ri_fit().unwrap().is_coulomb() && !c.uses_cdd_route());
    assert!(cfg("laplace-mp2", "energy", 1, "[mp2]\ncdd_tol = 1e-6\n").uses_cdd_route());
    for (kind, task, mult, body, needle) in [
        ("ccsd", "energy", 1, erfc, "[ri] applies to"),
        ("rimp2", "optimize", 1, erfc, "energy-only"),
        ("rimp2", "energy", 3, erfc, "closed-shell"),
        ("laplace-mp2", "energy", 3, erfc, "closed-shell"),
        ("rimp2", "energy", 1, "[ri]\nmetric = \"erf\"\nomega_bohr = 0.1\n", "[ri]"),
        ("rimp2", "energy", 1, "[ri]\nmetric = \"erfc\"\n", "[ri]"),
        ("rimp2", "energy", 1, "[ri]\nomega_bohr = 0.1\n", "[ri]"),
        ("rimp2", "energy", 1, "[mp2]\ncdd_tol = 1e-6\n", "laplace-mp2"),
        ("laplace-mp2", "energy", 1, "[mp2]\ncdd_tol = -1.0\n", "finite and >= 0"),
        (
            "laplace-sos-mp2",
            "energy",
            1,
            "[mp2]\ncdd_pair_thresh = 1e-6\n",
            "SOS-MP2 does not have",
        ),
        (
            "laplace-sos-mp2",
            "energy",
            1,
            "[mp2]\ncdd_tol = 1e-6\nsos_formulation = \"ao\"\n",
            "sos_formulation",
        ),
        (
            "pdep-rpa",
            "energy",
            1,
            "[ri]\nmetric = \"erfc\"\nomega_bohr = 0.1\n[rpa]\nexport_npz = \"x.npz\"\n",
            "energy-only",
        ),
        (
            "rimp2",
            "energy",
            1,
            "[ri]\nmetric = \"erfc\"\nomega_bohr = 0.1\n[local]\nscheme = \"amplitude-threshold\"\neps = 1e-3\n",
            "[local]",
        ),
    ] {
        refused(&cfg(kind, task, mult, body), needle);
    }
    // a typo'd key in [ri] fails to parse at all (deny_unknown_fields)
    let bad = "[molecule]\nxyz = \"w.xyz\"\n[basis]\nname = \"sto-3g\"\n[method]\nkind = \"rimp2\"\n[ri]\nomega = 0.1\n";
    assert!(toml::from_str::<Config>(bad).is_err());
}

#[test]
fn att_rimp2_local_is_wired_and_terfc_direct_takes_the_default_schwarz_skip() {
    let loc = "[local]\nscheme = \"amplitude-threshold\"\neps = 1e-3\nintegral_direct = true\n";
    // erfc + direct: the default Schwarz skip is fine (erfc has bounds).
    cfg(
        "att-rimp2",
        "energy",
        1,
        &format!("[mp2]\natt_operator = \"erfc\"\nomega = 1.0\n{loc}"),
    )
    .validate_local()
    .unwrap();
    // terfc + direct takes the same default Schwarz skip, and schwarz_skip
    // = 0.0 stays available as the explicit opt-out.
    for extra in ["", "schwarz_skip = 0.0\n"] {
        cfg(
            "att-rimp2",
            "energy",
            1,
            &format!(
                "[mp2]\natt_operator = \"terfc\"\natt_r0 = 1.05\natt_omega = 4.0\n{loc}{extra}"
            ),
        )
        .validate_local()
        .unwrap();
    }
    // [mp2] keys the local path does not read are still hard errors.
    refused(
        &cfg(
            "att-rimp2",
            "energy",
            1,
            &format!("[mp2]\nc_os = 1.0\n{loc}schwarz_skip = 0.0\n"),
        ),
        "not read by the local",
    );
}

#[test]
fn att_keys_are_refused_off_att_rimp2() {
    refused(
        &cfg(
            "rs-mp2-rpa",
            "energy",
            1,
            "[mp2]\nattenuator = \"terf\"\natt_operator = \"terfc\"\n",
        ),
        "attenuator = \"erf\" | \"terf\"",
    );
    refused(
        &cfg("rimp2", "energy", 1, "[mp2]\natt_r0 = 1.0\n"),
        "\"att-rimp2\" only",
    );
    // rs-mp2-rpa's own keys are untouched.
    cfg(
        "rs-mp2-rpa",
        "energy",
        1,
        "[mp2]\nattenuator = \"terf\"\nr0 = 1.2\n",
    )
    .validate_cli_wired_keys()
    .unwrap();
}

// ---- [mp2] reference ----

#[test]
fn mp2_reference_is_strict_and_open_shell_rimp2_energy_only() {
    let rohf = "[mp2]\nreference = \"ROHF\"\n";
    let c = cfg("rimp2", "energy", 2, rohf);
    c.validate_cli_wired_keys().unwrap();
    assert_eq!(c.mp2.parse_reference().unwrap(), OpenShellReference::Rohf);
    assert_eq!(
        cfg("rimp2", "energy", 2, "").mp2.parse_reference().unwrap(),
        OpenShellReference::Uhf
    );
    refused(
        &cfg("rimp2", "energy", 2, "[mp2]\nreference = \"rks\"\n"),
        "[mp2] reference: unknown value",
    );
    refused(&cfg("rimp2", "energy", 1, rohf), "open-shell molecule");
    for (kind, task) in [
        ("rimp2", "optimize"),
        ("rimp2", "frequencies"),
        ("scs-mp2", "energy"),
        ("oo-rimp2", "energy"),
    ] {
        refused(&cfg(kind, task, 2, rohf), "[mp2] reference is read by");
    }
}

// ---- [gw] reference ----

#[test]
fn gw_reference_is_strict_open_shell_and_gw_only() {
    let c = cfg("gw", "energy", 2, "[gw]\nreference = \"ROHF\"\n");
    c.validate_cli_wired_keys().unwrap();
    assert_eq!(c.gw.parse_reference().unwrap(), OpenShellReference::Rohf);
    assert_eq!(
        cfg("gw", "energy", 2, "").gw.parse_reference().unwrap(),
        OpenShellReference::Uhf
    );
    refused(
        &cfg("gw", "energy", 2, "[gw]\nreference = \"rks\"\n"),
        "unknown value",
    );
    refused(
        &cfg("gw", "energy", 1, "[gw]\nreference = \"rohf\"\n"),
        "open-shell molecule",
    );
    refused(
        &cfg("pdep-rpa", "energy", 2, "[gw]\nreference = \"rohf\"\n"),
        "\"gw\" only",
    );
}
