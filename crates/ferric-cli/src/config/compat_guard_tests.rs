use super::*;

/// The kinds with an open-shell route for `task = "energy"`, spelled out
/// here independently of `OPEN_SHELL_ENERGY_KINDS`.
const OPEN_SHELL_ENERGY_EXPECTED: [&str; 23] = [
    "uhf",
    "rohf",
    "ksdft",
    "rimp2",
    "oo-rimp2",
    "att-rimp2",
    "scs-mp2",
    "scs-mp2-2terfc",
    "laplace-sos-mp2",
    "rs-mp2-rpa",
    "pdep-rpa",
    "gw",
    "mp2-v",
    "tda",
    "tddft",
    "b2plyp",
    "dsd-pbep86",
    "ccsd",
    "ccsd(t)",
    "opmp3",
    "mp3",
    "linlccd",
    "rpax",
];

fn cfg(kind: &str, task: &str, extra: &str) -> Config {
    let src = format!(
        "[molecule]\nxyz = \"testdata/molecules/water.xyz\"\n\
         [basis]\nname = \"sto-3g\"\n\
         [method]\nkind = \"{kind}\"\ntask = \"{task}\"\n{extra}"
    );
    toml::from_str::<Config>(&src).expect("test config must parse")
}

/// Every kind and spin: an energy's omitted J/K is exact. Only the
/// geometry tasks of the Kohn-Sham kinds and of the RI-MP2 family fit.
#[test]
fn omitted_jk_of_every_kind() {
    use ferric_scf::scf_jk::ScfJkMode;
    let functional = "[dft]\nfunctional = \"PBE0\"\n[rpa]\nxc = \"PBE\"\n\
                      [tddft]\nxc = \"PBE0\"\n";
    for m in methods::METHODS {
        for extra in ["", functional] {
            for mult in [1, 3] {
                let of = |task: &str| {
                    let mut c = cfg(m.kind, task, extra);
                    c.molecule.multiplicity = mult;
                    c.omitted_scf_jk(task)
                };
                let who = format!("{} x{mult} {extra:?}", m.kind);
                let energy = of("energy");
                assert_eq!(energy.mode, ScfJkMode::Exact, "{who}");
                assert_eq!(energy.fit(), Ok(None), "{who}");
                let fits = m.gradient_takes_scf_jk() || (!extra.is_empty() && m.is_scf());
                if fits {
                    for task in ["optimize", "frequencies"] {
                        assert_eq!(of(task).mode, ScfJkMode::RiJk, "{who} {task}");
                    }
                } else if extra.is_empty() {
                    assert_eq!(of("optimize").mode, ScfJkMode::Exact, "{who}");
                }
            }
        }
    }
}

/// `(n_radial, n_angular, prune, weight_cut)` of the run's main KS grid.
type GridKey = (
    usize,
    usize,
    Option<ferric_dft::prune::PruneScheme>,
    Option<f64>,
);
fn main_grid_key(c: &Config) -> Option<GridKey> {
    let prune = c
        .dft
        .grid_prune
        .as_deref()
        .and_then(|s| ferric_dft::prune::PruneScheme::parse_config_str(s).unwrap());
    c.main_dft_grid(prune)
        .unwrap()
        .map(|g| (g.n_radial, g.n_angular, g.prune, g.weight_cut))
}

/// (a) With no grid key every kind passes `None`, the default grid of its
/// functional, and that functional is the one the kind integrates.
#[test]
fn a_run_without_grid_keys_takes_its_functionals_default_grid() {
    let cases = [
        ("tda", "[tddft]\nxc = \"PBE\"\n", Some("PBE")),
        ("tddft", "[tddft]\nxc = \"r2SCAN\"\n", Some("r2SCAN")),
        ("tda", "", None),
        ("ksdft", "[dft]\nfunctional = \"r2SCAN\"\n", Some("r2SCAN")),
        ("rhf", "[dft]\nfunctional = \"SCAN\"\n", Some("SCAN")),
        ("pdep-rpa", "[rpa]\nxc = \"r2SCAN\"\n", Some("r2SCAN")),
        // A stray [tddft] xc on a non-TDDFT kind must not reach its grid.
        (
            "ksdft",
            "[dft]\nfunctional = \"PBE\"\n[tddft]\nxc = \"r2SCAN\"\n",
            Some("PBE"),
        ),
    ];
    for (kind, extra, xc) in cases {
        let c = cfg(kind, "energy", extra);
        assert_eq!(main_grid_key(&c), None, "{kind} {extra}");
        assert_eq!(c.ks_grid_functional().as_deref(), xc, "{kind} {extra}");
    }
}

/// (b) Any one explicit grid key wins; the unset sizes stay the meta-GGA
/// default's, for the ground state as for the response.
#[test]
fn explicit_grid_keys_keep_the_meta_gga_default_sizes() {
    use ferric_dft::prune::PruneScheme;
    let cut = Some(ferric_dft::grid::DEFAULT_WEIGHT_CUT);
    let cases = [
        (
            "grid_radial = 99\n",
            (99, 434, Some(PruneScheme::NwchemRadial), cut),
        ),
        (
            "grid_angular = 302\n",
            (150, 302, Some(PruneScheme::NwchemRadial), cut),
        ),
        ("grid_prune = \"none\"\n", (150, 434, None, cut)),
        (
            "grid_weight_cut = 0\n",
            (150, 434, Some(PruneScheme::NwchemRadial), None),
        ),
    ];
    for (keys, want) in cases {
        for (kind, extra) in [
            ("tda", format!("[tddft]\nxc = \"r2SCAN\"\n[dft]\n{keys}")),
            ("ksdft", format!("[dft]\nfunctional = \"r2SCAN\"\n{keys}")),
        ] {
            let c = cfg(kind, "energy", &extra);
            assert_eq!(main_grid_key(&c), Some(want), "{kind} {keys}");
        }
    }
}

/// Pre-fix, every one of these ran and reported a result WITHOUT the key
/// (e.g. `rimp2` + PBE printed the RHF-based RI-MP2 energy). If
/// `validate_dft_section` is reverted to `Ok(())`, every `expect_err`
/// below panics; if a correlated kind became an SCF kind in the table, that
/// kind's `expect_err` panics.
#[test]
fn dft_keys_a_kind_never_reads_are_refused() {
    for kind in ["rimp2", "pdep-rpa", "tddft", "ccsd", "mp3"] {
        let e = cfg(kind, "energy", "[dft]\nfunctional = \"PBE\"\n")
            .validate_dft_section()
            .expect_err(kind);
        assert!(e.contains("[dft] functional") && e.contains(kind), "{e}");
    }
    // pdep-rpa must point at the key it DOES read.
    let e = cfg("pdep-rpa", "energy", "[dft]\nfunctional = \"PBE\"\n")
        .validate_dft_section()
        .unwrap_err();
    assert!(e.contains("[rpa] xc"), "{e}");

    let e = cfg(
        "ksdft",
        "energy",
        "[dft]\nfunctional = \"PBE\"\nlambda = 0.5\n",
    )
    .validate_dft_section()
    .unwrap_err();
    assert!(e.contains("lambda"), "{e}");
    let e = cfg("rhf", "energy", "[dft]\ngrid_prune = \"nwchem\"\n")
        .validate_dft_section()
        .unwrap_err();
    assert!(e.contains("grid_prune"), "{e}");
}

/// Reachability: every combination the CLI DOES honour must still pass,
/// or the refusals above would pass for a guard that rejects everything.
#[test]
fn dft_keys_a_kind_reads_still_pass() {
    let ok = [
        (
            "ksdft",
            "[dft]\nfunctional = \"PBE\"\ngrid_prune = \"nwchem\"\n",
        ),
        ("wb97x-l-v", "[dft]\nlambda = 0.6\nomega = 0.1\n"),
        ("b2plyp", "[dft]\nfunctional = \"B2PLYP\"\n"),
        (
            "pdep-rpa",
            "[rpa]\nxc = \"PBE\"\n[dft]\ngrid_prune = \"nwchem\"\n",
        ),
        (
            "tddft",
            "[tddft]\nxc = \"PBE\"\n[dft]\ngrid_prune = \"nwchem\"\n",
        ),
        // "none" asks for no pruning, so it is harmless on any kind.
        ("rhf", "[dft]\ngrid_prune = \"none\"\n"),
        ("uhf", ""),
        // A functional promotes the SCF-only kinds to RKS/UKS/ROKS, and
        // then their grid is real, so pruning it is meaningful.
        ("rhf", "[dft]\nfunctional = \"PBE\"\n"),
        (
            "uhf",
            "[dft]\nfunctional = \"PBE\"\ngrid_prune = \"nwchem\"\n",
        ),
        ("rohf", "[dft]\nfunctional = \"B3LYP\"\n"),
    ];
    for (kind, extra) in ok {
        assert_eq!(
            cfg(kind, "energy", extra).validate_dft_section(),
            Ok(()),
            "{kind}: {extra}"
        );
    }
}

/// The functional-promotion table `run()` relies on. `ks_functional`
/// decides whether the SCF gets an `xc` (reverting the `"rhf" | "uhf" |
/// "rohf"` arm makes `uhf` + PBE plain UHF again and fails the second
/// assertion); `dispatch_kind` decides which solver runs (reverting its
/// `ksdft if multiplicity > 1` arm sends a doublet to `solve_rhf`, which
/// refuses it, and fails the `"uhf"` assertion).
#[test]
fn a_functional_promotes_the_scf_kinds_to_kohn_sham() {
    let pbe = "[dft]\nfunctional = \"PBE\"\n";
    // No default functional: the run is refused before it reads this.
    assert_eq!(cfg("ksdft", "energy", "").ks_functional(), None);
    let e = cfg("ksdft", "energy", "")
        .validate_dft_section()
        .unwrap_err();
    assert!(e.contains("needs a functional"), "{e}");
    assert!(cfg("rhf", "energy", "").validate_dft_section().is_ok());
    assert_eq!(
        cfg("uhf", "energy", pbe).ks_functional().as_deref(),
        Some("PBE")
    );
    assert_eq!(
        cfg("rohf", "energy", pbe).ks_functional().as_deref(),
        Some("PBE")
    );
    assert_eq!(
        cfg("rhf", "energy", pbe).ks_functional().as_deref(),
        Some("PBE")
    );
    // Anchors: plain HF stays HF, and a correlated kind never gets one.
    assert_eq!(cfg("uhf", "energy", "").ks_functional(), None);
    assert_eq!(cfg("rimp2", "energy", "").ks_functional(), None);

    assert_eq!(cfg("ksdft", "energy", pbe).dispatch_kind(2), "uhf");
    assert_eq!(cfg("ksdft", "energy", pbe).dispatch_kind(1), "ksdft");
    assert_eq!(cfg("rhf", "energy", pbe).dispatch_kind(1), "ksdft");
    assert_eq!(cfg("rhf", "energy", "").dispatch_kind(1), "rhf");
    assert_eq!(cfg("rohf", "energy", pbe).dispatch_kind(2), "rohf");
    assert_eq!(cfg("rimp2", "energy", "").dispatch_kind(3), "rimp2");

    // `uhf` + PBE and `ksdft` + PBE on the same doublet are the same
    // calculation.
    for task in ["energy", "optimize"] {
        let (uhf, ks) = (cfg("uhf", task, pbe), cfg("ksdft", task, pbe));
        assert_eq!(uhf.scf_functional().as_deref(), Some("PBE"));
        assert_eq!(uhf.scf_functional(), ks.scf_functional());
        assert_eq!(uhf.omitted_scf_jk(task), ks.omitted_scf_jk(task));
    }
    assert_eq!(cfg("uhf", "energy", "").scf_functional(), None);
}

/// `[cc] fno_threshold` / `fno_retained`: ranges, exclusivity, kind and
/// reference scope, all errors rather than clamps.
#[test]
fn cc_fno_keys_are_strict_and_scoped() {
    use ferric_cc::fno::FnoCriterion;
    let with = |kind: &str, mult: usize, body: &str| {
        let text = format!(
            "[molecule]\nxyz = \"w.xyz\"\nmultiplicity = {mult}\n[basis]\nname = \"sto-3g\"\n\
             [method]\nkind = \"{kind}\"\n{body}"
        );
        let cfg: Config = toml::from_str(&text).unwrap();
        cfg.validate_loaded_values()
            .and_then(|_| cfg.validate_cli_wired_keys())
            .and_then(|_| cfg.cc_fno())
    };
    for kind in ["ccsd", "ccsd(t)"] {
        assert_eq!(with(kind, 1, ""), Ok(None));
        assert_eq!(
            with(kind, 1, "[cc]\nfno_threshold = 1e-4\n"),
            Ok(Some(FnoCriterion::Occupation(1e-4)))
        );
        assert_eq!(
            with(kind, 1, "[cc]\nfno_threshold = 0\n"),
            Ok(Some(FnoCriterion::Occupation(0.0)))
        );
        assert_eq!(
            with(kind, 1, "[cc]\nfno_retained = 0.995\n"),
            Ok(Some(FnoCriterion::Retained(0.995)))
        );
        for bad in [
            "fno_threshold = -1e-4",
            "fno_retained = 0",
            "fno_retained = 1.5",
            "fno_retained = nan",
            "fno_threshold = inf",
        ] {
            let e = with(kind, 1, &format!("[cc]\n{bad}\n")).unwrap_err();
            assert!(e.contains("[cc] fno_"), "{bad}: {e}");
        }
        let e = with(kind, 1, "[cc]\nfno_threshold = 1e-4\nfno_retained = 0.99\n").unwrap_err();
        assert!(e.contains("exclusive"), "{e}");
        let e = with(kind, 3, "[cc]\nfno_retained = 0.99\n").unwrap_err();
        assert!(e.contains("[cc]"), "{e}");
    }
    let e = with("eom-ccsd", 1, "[cc]\nfno_retained = 0.99\n").unwrap_err();
    assert!(
        e.contains("fno_threshold / fno_retained") && e.contains("excitation"),
        "{e}"
    );
    let e = with("rimp2", 1, "[cc]\nfno_retained = 0.99\n").unwrap_err();
    assert!(e.contains("[cc]") && e.contains("rimp2"), "{e}");
}

/// `[cc]` is read by `ccsd`/`ccsd(t)` only, and its `ladder` is strict.
#[test]
fn cc_section_is_kind_scoped_and_strict() {
    let with = |kind: &str, body: &str| {
        let text = format!(
            "[molecule]\nxyz = \"w.xyz\"\n[basis]\nname = \"sto-3g\"\n\
             [method]\nkind = \"{kind}\"\n{body}"
        );
        let cfg: Config = toml::from_str(&text).unwrap();
        cfg.validate_loaded_values()
            .and_then(|_| cfg.validate_cli_wired_keys())
            .map(|_| cfg.cc_ladder().unwrap())
    };
    for kind in ["ccsd", "ccsd(t)", "eom-ccsd"] {
        for (v, want) in [
            ("auto", ferric_cc::CcsdLadder::Auto),
            ("dense", ferric_cc::CcsdLadder::Dense),
            ("ri", ferric_cc::CcsdLadder::Ri),
        ] {
            assert_eq!(with(kind, &format!("[cc]\nladder = \"{v}\"\n")), Ok(want));
        }
        assert_eq!(with(kind, ""), Ok(ferric_cc::CcsdLadder::Auto));
        let e = with(kind, "[cc]\nladder = \"direct\"\n").unwrap_err();
        assert!(e.contains("[cc] ladder") && e.contains("direct"), "{e}");
    }
    for kind in ["ccd", "rimp2", "linlccd", "rhf"] {
        let e = with(kind, "[cc]\nladder = \"ri\"\n").unwrap_err();
        assert!(e.contains("[cc]") && e.contains(kind), "{kind}: {e}");
    }
    let typo: Result<Config, _> = toml::from_str(
        "[molecule]\nxyz = \"w.xyz\"\n[basis]\nname = \"sto-3g\"\n\
         [method]\nkind = \"ccsd\"\n[cc]\nladdr = \"ri\"\n",
    );
    assert!(typo.is_err(), "deny_unknown_fields must bite inside [cc]");
    let open: Config = toml::from_str(
        "[molecule]\nxyz = \"w.xyz\"\nmultiplicity = 3\n[basis]\nname = \"sto-3g\"\n\
         [method]\nkind = \"ccsd\"\n[cc]\nladder = \"ri\"\n",
    )
    .unwrap();
    let e = open.validate_cli_wired_keys().unwrap_err();
    assert!(e.contains("[cc]") && e.contains("multiplicity = 3"), "{e}");
}

/// `[eom]` is read by `eom-ccsd` only, its values are strict, and its
/// keys reach the library config.
#[test]
fn eom_section_is_kind_scoped_and_strict() {
    let with = |kind: &str, body: &str| {
        let text = format!(
            "[molecule]\nxyz = \"w.xyz\"\n[basis]\nname = \"sto-3g\"\n\
             [method]\nkind = \"{kind}\"\n{body}"
        );
        let cfg: Config = toml::from_str(&text).unwrap();
        cfg.validate_loaded_values()
            .and_then(|_| cfg.validate_cli_wired_keys())
            .and_then(|_| cfg.eom_config(None))
    };
    let c = with(
        "eom-ccsd",
        "[eom]\nn_roots = 3\nconv_tol = 1e-7\nmax_iter = 40\nmax_space = 30\n",
    )
    .unwrap();
    assert_eq!(
        (c.n_roots, c.conv_tol, c.max_iter, c.max_space),
        (3, 1e-7, 40, Some(30))
    );
    assert_eq!(
        with("eom-ccsd", "").unwrap(),
        ferric_cc::eom_ccsd::EomCcsdConfig::default()
    );
    for bad in [
        "n_roots = 0",
        "conv_tol = 0.0",
        "max_iter = 0",
        "max_space = 0",
    ] {
        let e = with("eom-ccsd", &format!("[eom]\n{bad}\n")).unwrap_err();
        assert!(e.contains("[eom]"), "{bad}: {e}");
    }
    for kind in ["ccsd", "tda", "rhf"] {
        let e = with(kind, "[eom]\nn_roots = 2\n").unwrap_err();
        assert!(e.contains("[eom]") && e.contains(kind), "{kind}: {e}");
    }
    let typo: Result<Config, _> = toml::from_str(
        "[molecule]\nxyz = \"w.xyz\"\n[basis]\nname = \"sto-3g\"\n\
         [method]\nkind = \"eom-ccsd\"\n[eom]\nnroots = 2\n",
    );
    assert!(typo.is_err(), "deny_unknown_fields must bite inside [eom]");
}

/// `[adc2]` is read by `adc2` only, its values are strict, and its keys
/// reach the library config.
#[test]
fn adc2_section_is_kind_scoped_and_strict() {
    let with = |kind: &str, body: &str| {
        let cfg = cfg(kind, "energy", body);
        cfg.validate_loaded_values()
            .and_then(|_| cfg.validate_cli_wired_keys())
            .and_then(|_| cfg.adc2_config(None))
    };
    let body = "[adc2]\nn_roots = 3\nconv_tol = 1e-7\nomega_tol = 1e-9\n\
                max_iter = 40\nmax_newton = 12\nmax_space = 30\n";
    let want = ferric_cc::adc2::Adc2Config {
        n_roots: 3,
        conv_tol: 1e-7,
        omega_tol: 1e-9,
        max_iter: 40,
        max_newton: 12,
        max_space: Some(30),
        memory_budget_bytes: None,
    };
    assert_eq!(with("adc2", body).unwrap(), want);
    assert_eq!(with("adc2", "").unwrap(), Default::default());
    for bad in [
        "n_roots = 0",
        "conv_tol = 0.0",
        "omega_tol = -1.0",
        "max_iter = 0",
        "max_newton = 0",
        "max_space = 0",
    ] {
        let e = with("adc2", &format!("[adc2]\n{bad}\n")).unwrap_err();
        assert!(e.contains("[adc2]"), "{bad}: {e}");
    }
    for kind in ["cc2", "eom-ccsd", "rhf"] {
        let e = with(kind, "[adc2]\nn_roots = 2\n").unwrap_err();
        assert!(e.contains("[adc2]") && e.contains(kind), "{kind}: {e}");
    }
}

/// Before the guard, `rimp2` on triplet water returned the singlet, and
/// the closed-shell-only kinds below still have no open-shell route. If
/// `validate_multiplicity` is reverted to `Ok(())`, every `is_err()`
/// below fails.
#[test]
fn closed_shell_kinds_refuse_an_open_shell_molecule() {
    for kind in [
        "rhf",
        "ccd",
        "eom-ccsd",
        "cc2",
        "adc2",
        "drpa",
        "laplace-mp2",
        "bse-tda",
        "wb97x-l-v",
    ] {
        let e = cfg(kind, "energy", "")
            .validate_multiplicity(3)
            .expect_err(kind);
        assert!(e.contains("multiplicity = 3"), "{kind}: {e}");
    }
    // Open-shell OO-RI-MP2 and UCCSD(T) have no nuclear gradient: their
    // energy route must not leak into the other tasks, and the message
    // must say why.
    for (kind, task) in [
        ("oo-rimp2", "optimize"),
        ("oo-rimp2", "frequencies"),
        ("ccsd", "optimize"),
        ("ccsd(t)", "frequencies"),
    ] {
        let e = cfg(kind, task, "")
            .validate_multiplicity(3)
            .expect_err(kind);
        assert!(e.contains("task = \"energy\""), "{kind}/{task}: {e}");
    }
}

/// `[scf] diis` (energy-based flavours) and `smearing_sigma` are read by
/// the closed-shell driver only. On an open-shell run they were silently
/// ignored; they are refused, and the same keys on a closed-shell run, and
/// the keys the open-shell solvers do read, still pass.
#[test]
fn open_shell_runs_refuse_the_closed_shell_only_scf_keys() {
    for kind in ["uhf", "rohf"] {
        for (key, needle) in [
            ("diis = \"adiis\"", "[scf] diis"),
            ("diis = \"ediis\"", "[scf] diis"),
            ("smearing_sigma = 0.01", "[scf] smearing_sigma"),
        ] {
            let c = cfg(kind, "energy", &format!("[scf]\n{key}\n"));
            let e = c.validate_open_shell_scf_keys(1).expect_err(key);
            assert!(e.contains(needle), "{kind} {key}: {e}");
        }
    }
    // A multiplicity > 1 run of a post-SCF kind reaches UHF too.
    let c = cfg("rimp2", "energy", "[scf]\nsmearing_sigma = 0.01\n");
    assert!(c.validate_open_shell_scf_keys(2).is_err());
    // Reachability: closed-shell runs, plain Pulay, and the keys the
    // open-shell drivers read all pass.
    let c = cfg(
        "rhf",
        "energy",
        "[scf]\ndiis = \"adiis\"\nsmearing_sigma = 0.01\n",
    );
    assert!(c.validate_open_shell_scf_keys(1).is_ok());
    let c = cfg(
        "uhf",
        "energy",
        "[scf]\ndiis = \"pulay\"\nlevel_shift = 0.2\nmom_after_iter = 5\n",
    );
    assert!(c.validate_open_shell_scf_keys(2).is_ok());
}

/// Reachability: a guard that refused everything would pass the test
/// above. Singlets always pass; the open-shell-capable kinds pass for the
/// tasks they support, and ONLY those. Removing `ksdft`/`rimp2`/
/// `oo-rimp2` from `open_shell_kinds` (i.e. restoring the refusal) fails
/// the second and third loops.
/// The attenuated, SCS and RS-MP2 + LR-RPA kinds take a UHF reference for
/// an energy. Removing any of them from `OPEN_SHELL_ENERGY_KINDS` fails
/// this test.
#[test]
fn attenuated_scs_and_rs_kinds_pass_at_multiplicity_two() {
    for kind in ["att-rimp2", "scs-mp2", "scs-mp2-2terfc", "rs-mp2-rpa"] {
        assert!(
            cfg(kind, "energy", "").validate_multiplicity(2).is_ok(),
            "{kind}"
        );
    }
}

/// Laplace SOS-MP2 has an open shell in its `mo` formulation only.
#[test]
fn laplace_sos_mp2_takes_an_open_shell_in_the_mo_formulation_only() {
    let sos = |form: &str, mult| {
        let extra = format!("[mp2]\nsos_formulation = \"{form}\"\n");
        cfg("laplace-sos-mp2", "energy", &extra).validate_multiplicity(mult)
    };
    assert!(sos("mo", 2).is_ok());
    for form in ["ao", "ao-sparse", "local"] {
        assert!(sos(form, 1).is_ok(), "{form}");
        let e = sos(form, 2).expect_err(form);
        assert!(e.contains("closed-shell") && e.contains(form), "{e}");
    }
}

#[test]
fn open_shell_capable_kinds_and_all_singlets_pass() {
    for kind in ["rhf", "ksdft", "rimp2", "ccsd"] {
        assert!(
            cfg(kind, "energy", "").validate_multiplicity(1).is_ok(),
            "{kind}"
        );
    }
    for kind in OPEN_SHELL_ENERGY_EXPECTED {
        assert!(
            cfg(kind, "energy", "").validate_multiplicity(2).is_ok(),
            "{kind}"
        );
    }
    for kind in ["uhf", "rohf", "ksdft"] {
        for task in ["optimize", "frequencies"] {
            assert!(
                cfg(kind, task, "").validate_multiplicity(3).is_ok(),
                "{kind}/{task}"
            );
        }
    }
    // pdep-rpa's OPTIMIZER builds an RHF reference, so the energy-task
    // exemption must not leak into the gradient task.
    assert!(cfg("pdep-rpa", "optimize", "")
        .validate_multiplicity(3)
        .is_err());
}

/// The MP2-based double hybrids take an open-shell molecule on a UKS
/// reference for the energy task only: no nuclear gradient exists for
/// them, and wB97X-L-V stays closed shell. Dropping them from
/// `OPEN_SHELL_ENERGY_KINDS` fails the first assert; leaking them into the
/// optimize list fails the second.
#[test]
fn open_shell_double_hybrids_are_energy_only() {
    for kind in ["b2plyp", "dsd-pbep86"] {
        assert!(cfg(kind, "energy", "").validate_multiplicity(2).is_ok());
        for task in ["optimize", "frequencies"] {
            let e = cfg(kind, task, "")
                .validate_multiplicity(2)
                .expect_err(kind);
            assert!(e.contains("multiplicity = 2"), "{kind}/{task}: {e}");
        }
    }
    let e = cfg("wb97x-l-v", "energy", "")
        .validate_multiplicity(2)
        .unwrap_err();
    assert!(e.contains("open-shell wB97X-L-V"), "{e}");
    // Kinds without any gradient say so rather than name an RHF path.
    let e = cfg("mp2-v", "optimize", "")
        .validate_multiplicity(2)
        .unwrap_err();
    assert!(e.contains("no nuclear gradient"), "{e}");
}

/// `[dft] dispersion` on a double hybrid selects the kind's own D3(BJ)
/// set. "d3bj" and "d3(bj)" do; a named functional (a substituted fit),
/// MBD, and an unknown value are errors, and no key is `false`.
#[test]
fn double_hybrid_d3bj_accepts_only_its_own_set() {
    for kind in ["b2plyp", "dsd-pbep86"] {
        assert_eq!(cfg(kind, "energy", "").double_hybrid_d3bj(), Ok(false));
        for spec in ["d3bj", "D3(BJ)"] {
            let extra = format!("[dft]\ndispersion = \"{spec}\"\n");
            assert_eq!(cfg(kind, "energy", &extra).double_hybrid_d3bj(), Ok(true));
        }
        for spec in ["d3bj(pbe)", "mbd", "d2"] {
            let extra = format!("[dft]\ndispersion = \"{spec}\"\n");
            let e = cfg(kind, "energy", &extra)
                .double_hybrid_d3bj()
                .expect_err(spec);
            assert!(e.contains(kind) && e.contains("d3bj"), "{spec}: {e}");
        }
    }
}

/// mp3, linlccd and rpax take an open-shell molecule for the energy task
/// only (no gradient), and the open-shell LinLCCD refuses what has no
/// independent reference: `full`, the exact-integral route and `[local]`.
#[test]
fn open_shell_mp3_linlccd_rpax_are_energy_only_and_linlccd_refuses_full() {
    for kind in ["mp3", "linlccd", "rpax"] {
        assert!(cfg(kind, "energy", "").validate_multiplicity(2).is_ok());
        for task in ["optimize", "frequencies"] {
            let e = cfg(kind, task, "").validate_multiplicity(2).unwrap_err();
            assert!(e.contains("task = \"energy\" only"), "{kind}/{task}: {e}");
        }
    }
    let open = |extra: &str| {
        let mut c = cfg("linlccd", "energy", extra);
        c.molecule.multiplicity = 2;
        c.validate_local()
    };
    assert!(open("").is_ok());
    assert!(open("[mp2]\nlinlccd_variant = \"hh\"\n").is_ok());
    assert!(open("[mp2]\nlinlccd_variant = \"drivers-only\"\n").is_ok());
    for (extra, what) in [
        ("[mp2]\nlinlccd_variant = \"full\"\n", "full"),
        ("[mp2]\nlinlccd_integrals = \"exact\"\n", "exact"),
        (
            "[local]\nscheme = \"amplitude-threshold\"\neps = 1e-4\n",
            "multiplicity",
        ),
    ] {
        let e = open(extra).unwrap_err();
        assert!(e.contains(what), "{extra}: {e}");
    }
    // Closed-shell keeps both.
    assert!(
        cfg("linlccd", "energy", "[mp2]\nlinlccd_variant = \"full\"\n")
            .validate_local()
            .is_ok()
    );
}

/// rimp2, scs-mp2, att-rimp2 and scs-mp2-2terfc optimize an open shell on
/// the U-RI-MP2 gradient (Coulomb, spin-scaled, erfc/terfc, two-cutoff SCS
/// terfc) and take frequencies by finite differences of it; oo-rimp2's
/// optimize stays closed-shell only. Dropping any of the four
/// from `OPEN_SHELL_OPTIMIZE_KINDS` fails its assert.
#[test]
fn open_shell_rimp2_optimize_is_admitted_and_nothing_else_new() {
    assert!(cfg("rimp2", "optimize", "")
        .validate_multiplicity(2)
        .is_ok());
    assert!(cfg("rimp2", "frequencies", "")
        .validate_multiplicity(2)
        .is_ok());
    for task in ["optimize", "frequencies"] {
        assert!(cfg("scs-mp2", task, "").validate_multiplicity(2).is_ok());
        assert!(cfg("att-rimp2", task, "").validate_multiplicity(2).is_ok());
        assert!(cfg("scs-mp2-2terfc", task, "")
            .validate_multiplicity(2)
            .is_ok());
    }
    assert!(cfg("oo-rimp2", "optimize", "")
        .validate_multiplicity(2)
        .is_err());
    // rs-mp2-rpa has an open-shell energy and no gradient: the energy
    // route must not leak into the gradient tasks.
    for task in ["optimize", "frequencies"] {
        assert!(cfg("rs-mp2-rpa", task, "")
            .validate_multiplicity(2)
            .is_err());
    }
}

/// Pre-fix, pdep-rpa + optimize + `[rpa] xc = "PBE"` ran RPA@HF and
/// printed "(RHF + RPA)". Reverting `validate_task_compat` to `Ok(())`
/// fails the `expect_err`; the two `Ok` cases are its reachability
/// anchor (the same xc on the energy task, and optimize without xc).
#[test]
fn rpa_optimize_refuses_a_ks_reference_it_cannot_build() {
    let xc = "[rpa]\nxc = \"PBE\"\n";
    let e = cfg("pdep-rpa", "optimize", xc)
        .validate_task_compat()
        .expect_err("pdep-rpa optimize with [rpa] xc");
    assert!(e.contains("[rpa] xc") && e.contains("RHF"), "{e}");
    assert_eq!(cfg("pdep-rpa", "energy", xc).validate_task_compat(), Ok(()));
    assert_eq!(
        cfg("pdep-rpa", "optimize", "").validate_task_compat(),
        Ok(())
    );
}

/// An omitted `[scf] jk` resolves through [`Config::omitted_scf_jk`]:
/// exact for an energy, RI-JK on the basis-matched set for an MP2-family
/// gradient task (exact when a key only the four-centre route reads is
/// set), `None` off the governed kinds.
#[test]
fn omitted_jk_is_exact_except_for_an_mp2_gradient_task() {
    use ferric_scf::scf_jk::ScfJkMode;
    let choice = |kind: &str, task: &str, extra: &str| {
        cfg(kind, task, &format!("[scf]\n{extra}")).scf_jk_choice(task)
    };
    for kind in ["rimp2", "rs-mp2-rpa", "mp2-v", "laplace-mp2"] {
        let unset = choice(kind, "energy", "").unwrap().unwrap();
        assert_eq!((unset.mode, unset.aux), (ScfJkMode::Exact, None), "{kind}");
    }
    assert_eq!(choice("rhf", "energy", ""), Ok(None));
    // "rijk" written out takes the matched set of the fitted default.
    let tz = |task: &str, extra: &str| {
        let mut c = cfg("rimp2", task, extra);
        c.basis.name = Some("cc-pvtz".into());
        c.scf_jk_choice(task).unwrap().unwrap()
    };
    let named = tz("energy", "[scf]\njk = \"rijk\"\n");
    assert_eq!(named.aux, tz("optimize", "").aux);
    assert_eq!(
        named.aux.as_ref().map(ferric_scf::FitBasis::label),
        Some("cc-pvtz-jkfit")
    );
    // The MP2 optimizations are fitted; an explicit "exact" still wins.
    for (kind, task) in ["rimp2", "scs-mp2", "oo-rimp2"]
        .into_iter()
        .flat_map(|k| ["optimize", "frequencies"].map(move |t| (k, t)))
    {
        let opt_default = choice(kind, task, "").unwrap().unwrap();
        assert_eq!(opt_default.mode, ScfJkMode::RiJk, "{kind}");
        assert_eq!(
            opt_default.aux.as_ref().map(ferric_scf::FitBasis::label),
            Some("def2-universal-jkfit"),
            "{kind}"
        );
        let exact = choice(kind, task, "jk = \"exact\"\n").unwrap().unwrap();
        assert_eq!(exact.mode, ScfJkMode::Exact, "{kind}");
    }
    // A task the rule does not govern is untouched.
    assert_eq!(
        choice("rimp2", "frequencies", "").map(|c| c.is_some()),
        Ok(true)
    );
    assert_eq!(choice("pdep-rpa", "frequencies", ""), Ok(None));
    // Open shell: the optimization and frequencies take the fitted
    // default, the energy stays four-centre.
    let open = |kind: &str, task: &str| {
        let mut c = cfg(kind, task, "[scf]\n");
        c.molecule.multiplicity = 2;
        c.scf_jk_choice(task)
    };
    for kind in ["rimp2", "scs-mp2"] {
        for task in ["optimize", "frequencies"] {
            let opt = open(kind, task).unwrap().unwrap();
            assert_eq!(opt.mode, ScfJkMode::RiJk, "{kind} {task}");
            assert_eq!(
                opt.aux.as_ref().map(ferric_scf::FitBasis::label),
                Some("def2-universal-jkfit"),
                "{kind} {task}"
            );
        }
        let energy = open(kind, "energy").unwrap().unwrap();
        assert_eq!(
            (energy.mode, energy.aux),
            (ScfJkMode::Exact, None),
            "{kind}"
        );
    }
    // `jk_digest`, `gc_rotation` and `gc_kernel` do not move an omitted jk: the
    // MP2 kinds resolve the same fitted route with or without them.
    for (kind, task) in [
        ("rimp2", "optimize"),
        ("rimp2", "frequencies"),
        ("scs-mp2", "optimize"),
        ("att-rimp2", "optimize"),
        ("oo-rimp2", "optimize"),
    ] {
        let none = choice(kind, task, "").unwrap().unwrap();
        assert_eq!(none.mode, ScfJkMode::RiJk, "{kind} {task}");
        for key in [
            "jk_digest = \"pair\"",
            "jk_digest = \"legacy\"",
            "gc_rotation = \"off\"",
            "gc_rotation = \"auto\"",
            "gc_rotation = \"rot1\"",
            "gc_kernel = \"auto\"",
            "gc_kernel = \"off\"",
        ] {
            let with = choice(kind, task, &format!("{key}\n")).unwrap().unwrap();
            assert_eq!(with, none, "{kind} {task} {key}");
        }
    }
    // A key only the four-centre route reads keeps an omitted jk exact.
    for key in [
        "k_builder = \"link\"",
        "eri = \"incore\"",
        "df_increments = true",
        "df_guess = true",
    ] {
        let kept = choice("rimp2", "optimize", &format!("{key}\n"))
            .unwrap()
            .unwrap();
        assert_eq!((kept.mode, kept.aux), (ScfJkMode::Exact, None), "{key}");
    }
}

/// The `[scf] jk` keys go through `ferric_scf::scf_jk::ScfJk::resolve`:
/// each mode lands on the expected `RhfConfig` fields, and every
/// conflict is refused with the CLI's own key names.
#[test]
fn scf_jk_keys_resolve_through_the_shared_rule() {
    use ferric_scf::scf_jk::ScfJkMode;
    let choice = |kind: &str, task: &str, extra: &str| {
        cfg(kind, task, &format!("[scf]\n{extra}")).scf_jk_choice(task)
    };
    let exact = choice("rimp2", "energy", "jk = \"exact\"\n")
        .unwrap()
        .unwrap();
    assert_eq!((exact.mode, exact.aux), (ScfJkMode::Exact, None));
    // The explicit df_*_aux spelling leaves the run untouched.
    assert_eq!(
        choice("rimp2", "energy", "df_j_aux = \"def2-universal-jkfit\"\n"),
        Ok(None)
    );
    let rijk = choice("scs-mp2", "energy", "jk = \"rijk\"\n")
        .unwrap()
        .unwrap();
    assert_eq!(rijk.mode, ScfJkMode::RiJk);
    assert_eq!(
        rijk.aux.as_ref().map(ferric_scf::FitBasis::label),
        Some("def2-universal-jkfit")
    );
    let mut rc = ferric_scf::rhf::RhfConfig::default();
    choice(
        "rimp2",
        "energy",
        "jk = \"rijcosx\"\njk_aux = \"cc-pvtz-jkfit\"\n",
    )
    .unwrap()
    .unwrap()
    .apply(&mut rc);
    assert_eq!(
        rc.df_j_aux
            .as_ref()
            .map(ferric_scf::options::AuxBasis::label),
        Some("cc-pvtz-jkfit")
    );
    assert_eq!(
        (rc.df_k_aux, rc.k_builder),
        (None, Some(ferric_scf::options::KBuilderKind::Cosx))
    );
    let mut rs = ferric_scf::rhf::RhfConfig::default()
        .with_df_j_aux(ferric_scf::options::AuxBasis::parse("def2-universal-jkfit").unwrap())
        .with_df_k_aux(ferric_scf::options::AuxBasis::parse("def2-universal-jkfit").unwrap());
    choice("rs-mp2-rpa", "energy", "jk = \"exact\"\n")
        .unwrap()
        .unwrap()
        .apply(&mut rs);
    assert_eq!((rs.df_j_aux, rs.df_k_aux), (None, None));
    for (kind, task, extra, needle) in [
        (
            "rimp2",
            "energy",
            "jk = \"RIJK\"\n",
            "[scf] jk: unknown value",
        ),
        (
            "rimp2",
            "energy",
            "jk_aux = \"cc-pvtz-jkfit\"\n",
            "only read with [scf] jk",
        ),
        (
            "rimp2",
            "energy",
            "jk = \"exact\"\njk_aux = \"cc-pvtz-jkfit\"\n",
            "only read",
        ),
        (
            "rimp2",
            "energy",
            "jk = \"rijk\"\njk_aux = \"none\"\n",
            "turns density fitting off",
        ),
        (
            "rimp2",
            "energy",
            "jk = \"rijk\"\nk_builder = \"link\"\n",
            "[scf] k_builder = \"link\" conflicts",
        ),
        (
            "rimp2",
            "energy",
            "jk = \"rijcosx\"\nk_builder = \"direct\"\n",
            "conflicts",
        ),
        (
            "rimp2",
            "energy",
            "jk = \"rijk\"\ndf_j_aux = \"def2-universal-jkfit\"\n",
            "df_j_aux / df_k_aux",
        ),
        (
            "oo-rimp2",
            "energy",
            "jk = \"rijcosx\"\n",
            "[scf] jk = \"rijcosx\" is refused here: orbital-optimised MP2 rebuilds",
        ),
        (
            "oo-rimp2",
            "optimize",
            "jk = \"rijcosx\"\n",
            "COSX exchange has no OO route",
        ),
        (
            "oo-rimp2",
            "energy",
            "df_j_aux = \"def2-universal-jkfit\"\n",
            "refused for method.kind = \"oo-rimp2\"",
        ),
        (
            "rimp2",
            "energy",
            "jk = \"rijk\"\ndf_increments = true\n",
            "df_increments cannot be combined with a fitted reference",
        ),
        (
            "rimp2",
            "energy",
            "jk = \"rijcosx\"\ndf_increments = true\n",
            "df_increments cannot be combined",
        ),
        (
            "rimp2",
            "energy",
            "jk = \"rijk\"\ndf_guess = true\n",
            "df_guess = true cannot be combined",
        ),
        ("rhf", "energy", "jk = \"rijk\"\n", "wired for task"),
        (
            "rhf",
            "energy",
            "jk_aux = \"cc-pvtz-jkfit\"\n",
            "wired for task",
        ),
        ("ccsd", "energy", "jk = \"rijk\"\n", "wired for task"),
        (
            "pdep-rpa",
            "frequencies",
            "jk = \"rijk\"\n",
            "wired for task",
        ),
        (
            "rimp2",
            "frequencies",
            "jk = \"rijcosx\"\n",
            "no COSX exchange response",
        ),
        ("mp2-v", "optimize", "jk = \"rijk\"\n", "wired for task"),
        (
            "att-rimp2",
            "optimize",
            "jk = \"rijcosx\"\n",
            "no COSX exchange response",
        ),
        (
            "scs-mp2",
            "optimize",
            "jk = \"rijcosx\"\n",
            "no COSX exchange response",
        ),
        (
            "rimp2",
            "optimize",
            "jk = \"rijcosx\"\n",
            "no COSX exchange response",
        ),
    ] {
        let e = choice(kind, task, extra).expect_err(extra);
        assert!(e.contains(needle), "{extra}: {e}");
    }
    assert!(choice("oo-rimp2", "energy", "jk = \"exact\"\n").is_ok());
    for task in ["energy", "optimize"] {
        let oo = choice("oo-rimp2", task, "jk = \"rijk\"\n")
            .unwrap()
            .unwrap();
        assert_eq!(oo.mode, ScfJkMode::RiJk, "{task}");
    }
    let rijk_opt = choice("rimp2", "optimize", "jk = \"rijk\"\n")
        .unwrap()
        .unwrap();
    assert_eq!(rijk_opt.mode, ScfJkMode::RiJk);
    assert_eq!(
        rijk_opt.aux.as_ref().map(ferric_scf::FitBasis::label),
        Some("def2-universal-jkfit")
    );
    let scs_opt = choice("scs-mp2", "optimize", "jk = \"rijk\"\n")
        .unwrap()
        .unwrap();
    assert_eq!(scs_opt.mode, ScfJkMode::RiJk);
    assert!(choice("rimp2", "energy", "jk = \"exact\"\ndf_increments = true\n").is_ok());
    assert!(choice("rimp2", "energy", "df_increments = true\n").is_ok());
    // The exact default leaves a named builder and df_increments free.
    assert!(choice("rs-mp2-rpa", "energy", "k_builder = \"link\"\n").is_ok());
    assert!(choice("rs-mp2-rpa", "energy", "df_increments = true\n").is_ok());
    let e = cfg(
        "rimp2",
        "energy",
        "[scf]\njk = \"rijk\"\ndf_increments = true\n",
    )
    .validate_cli_wired_keys()
    .unwrap_err();
    assert!(e.contains("cannot be combined"), "{e}");
    // Both OO-RI-MP2 solvers (closed shell, and the unrestricted one on an
    // open shell) follow an RI-JK reference.
    let mut open = cfg("oo-rimp2", "energy", "[scf]\njk = \"rijk\"\n");
    for mult in [1, 2] {
        open.molecule.multiplicity = mult;
        let r = open.validate_cli_wired_keys();
        assert!(r.is_ok(), "multiplicity {mult}: {r:?}");
    }
    let e = cfg(
        "rimp2",
        "energy",
        "[scf]\njk = \"rijk\"\nk_builder = \"link\"\n",
    )
    .validate_cli_wired_keys()
    .unwrap_err();
    assert!(
        e.contains("conflicts"),
        "load-time validation must refuse it: {e}"
    );
}

/// `[scf] relativistic` parses strictly, and runs energies only, for
/// `X2C_KINDS`, without `[cell]`. Unset is accepted everywhere.
#[test]
fn scf_relativistic_is_strict_and_energy_only() {
    let rel = "[scf]\nrelativistic = \"x2c1e\"\n";
    for kind in X2C_KINDS {
        cfg(kind, "energy", rel).validate_cli_wired_keys().unwrap();
    }
    assert_eq!(
        cfg("rhf", "energy", rel).scf.relativistic_resolved(),
        Ok(Some(ferric_scf::x2c::Relativistic::X2c1e))
    );
    assert_eq!(
        cfg("rhf", "energy", "").scf.relativistic_resolved(),
        Ok(None)
    );
    let bad = cfg("rhf", "energy", "[scf]\nrelativistic = \"X2C\"\n");
    let e = bad.scf.validate().unwrap_err();
    assert!(
        e.starts_with("[scf] relativistic") && e.contains("x2c1e"),
        "{e}"
    );
    for task in ["optimize", "frequencies"] {
        let e = cfg("rhf", task, rel).validate_cli_wired_keys().unwrap_err();
        assert!(e.contains("no analytic nuclear derivative"), "{task}: {e}");
        cfg("rhf", task, "").validate_cli_wired_keys().unwrap();
    }
    for kind in ["oo-rimp2", "casscf", "nevpt2", "gw"] {
        let e = cfg(kind, "energy", rel)
            .validate_cli_wired_keys()
            .unwrap_err();
        assert!(e.contains("is wired for method.kind"), "{kind}: {e}");
    }
    let cell =
        format!("{rel}[cell]\nlattice = [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]\n");
    let e = cfg("rhf", "energy", &cell)
        .validate_cli_wired_keys()
        .unwrap_err();
    assert!(e.contains("[cell]"), "{e}");
}

/// `[scf] df_j_aux = "exact"` used to reach `basis::bundled("exact")`
/// and fail with "unknown bundled basis: exact", while Python `run_dft`
/// read the same spelling as conventional J. If `df_*_aux_resolved` (or
/// the ladder rung override) goes back to passing the string through,
/// the `Some("")` assertions fail.
#[test]
fn scf_df_aux_uses_the_shared_opt_out_spellings() {
    let c = cfg(
        "rhf",
        "energy",
        "[scf]\ndf_j_aux = \"exact\"\ndf_k_aux = \"None\"\n\
         [[scf.ladder]]\ndf_j_aux = \"off\"\n",
    );
    use ferric_scf::options::AuxBasis;
    assert_eq!(c.scf.df_j_aux_resolved(), Ok(Some(AuxBasis::Off)));
    assert_eq!(c.scf.df_k_aux_resolved(), Ok(Some(AuxBasis::Off)));
    let rungs =
        c.scf
            .build_ladder(&ferric_scf::rhf::RhfConfig::default().with_df_j_aux(
                ferric_scf::options::AuxBasis::parse("def2-universal-jkfit").unwrap(),
            ))
            .unwrap();
    assert_eq!(
        rungs[0]
            .config
            .df_j_aux
            .as_ref()
            .map(ferric_scf::options::AuxBasis::label),
        Some("")
    );
    // Anchors: a basis name and an omitted key are unchanged.
    let named = cfg(
        "rhf",
        "energy",
        "[scf]\ndf_j_aux = \"def2-universal-jkfit\"\n",
    );
    assert_eq!(
        named
            .scf
            .df_j_aux_resolved()
            .unwrap()
            .as_ref()
            .map(AuxBasis::label),
        Some("def2-universal-jkfit")
    );
    assert_eq!(cfg("rhf", "energy", "").scf.df_j_aux_resolved(), Ok(None));
    // An unknown name is now refused at the key, not at the first fit.
    let bad = cfg("rhf", "energy", "[scf]\ndf_j_aux = \"no-such-jkfit\"\n");
    assert!(bad
        .scf
        .df_j_aux_resolved()
        .unwrap_err()
        .contains("df_j_aux"));
}

/// Pre-fix the log printed `RI-JK via ` (empty) for `df_j_aux = ""`.
/// Reverting `describe_jk_path` to the old `Some(aux) => "RI-JK via
/// {aux}"` match fails the first two assertions; the last two pin the
/// unchanged all-RI / all-exact lines.
#[test]
fn jk_log_line_names_what_is_actually_used() {
    let aux = Some("def2-universal-jkfit");
    assert_eq!(
        describe_jk_path(Some(""), aux, true),
        "exact J (four-centre), RI-K via def2-universal-jkfit"
    );
    assert_eq!(
        describe_jk_path(Some(""), Some(""), true),
        "exact 4-index (set [scf] df_j_aux/df_k_aux for RI-JK)"
    );
    // A pure functional builds no K, whatever df_k_aux names.
    assert_eq!(
        describe_jk_path(Some(""), aux, false),
        "exact J (four-centre); no K (pure functional)"
    );
    assert_eq!(
        describe_jk_path(aux, aux, true),
        "RI-JK via def2-universal-jkfit"
    );
    assert_eq!(
        describe_jk_path(None, None, true),
        "exact 4-index (set [scf] df_j_aux/df_k_aux for RI-JK)"
    );
}

/// The CLI kinds with no nuclear gradient (`ccd`, `ccsd(t)`, `drpa`)
/// refuse `optimize`/`frequencies` in `validate_task_compat`, before any
/// integral. Removing the `ENERGY_ONLY_KINDS` branch fails the
/// `expect_err`s; the energy task and a gradient-capable kind are the
/// reachability anchors.
#[test]
fn energy_only_kinds_refuse_gradient_tasks() {
    for kind in ["ccd", "ccsd(t)", "drpa"] {
        for task in ["optimize", "frequencies"] {
            let e = cfg(kind, task, "").validate_task_compat().expect_err(kind);
            assert!(
                e.contains(&format!("\"{kind}\"")) && e.contains(task),
                "{kind}/{task}: {e}"
            );
        }
        assert_eq!(cfg(kind, "energy", "").validate_task_compat(), Ok(()));
    }
    assert_eq!(cfg("rimp2", "optimize", "").validate_task_compat(), Ok(()));
}

/// Every kind the capability table gives no gradient refuses
/// `optimize`/`frequencies` in `validate_route`, before the basis, and the
/// message names the kinds that do have one; every kind it gives a
/// gradient passes. Before the table, the kinds outside
/// `ENERGY_ONLY_KINDS` reached `run_optimize` / `run_frequencies` first.
#[test]
fn capability_table_refuses_gradient_tasks_up_front() {
    use ferric_core::capability::{GRADIENT_KINDS, SUPPORTED_METHOD_KINDS};
    for kind in SUPPORTED_METHOD_KINDS {
        for task in ["optimize", "frequencies"] {
            let r = cfg(kind, task, "").validate_route(1);
            if GRADIENT_KINDS.contains(kind) {
                assert_eq!(r, Ok(()), "{kind}/{task}");
                continue;
            }
            let e = r.expect_err(kind);
            assert!(
                e.contains("needs a method.kind with a nuclear gradient")
                    && e.contains(&format!("a nuclear gradient for method kind \"{kind}\""))
                    && e.contains("\"rimp2\"")
                    && e.contains(task),
                "{kind}/{task}: {e}"
            );
        }
    }
}

/// `[mp2] linlccd_variant` is strict. Each accepted spelling is checked
/// to map to its own variant (a parser that returned `Hh` for everything
/// would pass a bare `is_ok`), and a bad value fails at LOAD (through
/// `validate_loaded_values`), not after the SCF.
#[test]
fn linlccd_variant_parses_strictly() {
    use ferric_cc::linlccd::LadderVariant;
    let mp2 = |extra: &str| cfg("linlccd", "energy", &format!("[mp2]\n{extra}")).mp2;
    assert_eq!(mp2("").linlccd_variant(), Ok(LadderVariant::Hh));
    assert_eq!(
        mp2("linlccd_variant = \"hh\"").linlccd_variant(),
        Ok(LadderVariant::Hh)
    );
    assert_eq!(
        mp2("linlccd_variant = \"drivers-only\"").linlccd_variant(),
        Ok(LadderVariant::DriversOnly)
    );
    assert_eq!(
        mp2("linlccd_variant = \"full\"").linlccd_variant(),
        Ok(LadderVariant::Full)
    );
    for bad in ["HH", "drivers", "pp", ""] {
        let c = cfg(
            "linlccd",
            "energy",
            &format!("[mp2]\nlinlccd_variant = {bad:?}"),
        );
        let e = c.validate_loaded_values().expect_err(bad);
        assert!(
            e.contains("linlccd_variant") && e.contains("'drivers-only'"),
            "{e}"
        );
    }
}

/// `[mp2] linlccd_integrals` is strict, read by `linlccd` only, and the
/// exact route reads no aux basis and has no `[local]` form.
#[test]
fn linlccd_integrals_parses_strictly_and_is_scoped() {
    use ferric_cc::linlccd::LinLccdIntegrals;
    let c = |kind: &str, mp2: &str| cfg(kind, "energy", &format!("[mp2]\n{mp2}"));
    assert_eq!(
        c("linlccd", "").mp2.linlccd_integrals(),
        Ok(LinLccdIntegrals::Ri)
    );
    for (s, want) in [
        ("ri", LinLccdIntegrals::Ri),
        ("exact", LinLccdIntegrals::Exact),
    ] {
        let k = c("linlccd", &format!("linlccd_integrals = {s:?}"));
        assert_eq!(k.mp2.linlccd_integrals(), Ok(want));
        assert_eq!(k.validate_local(), Ok(()));
    }
    for bad in ["RI", "df", "exact4c", ""] {
        let e = c("linlccd", &format!("linlccd_integrals = {bad:?}"))
            .validate_loaded_values()
            .expect_err(bad);
        assert!(
            e.contains("linlccd_integrals") && e.contains("'exact'"),
            "{e}"
        );
    }
    let e = c("rimp2", "linlccd_integrals = \"ri\"")
        .validate_local()
        .expect_err("linlccd_integrals on rimp2");
    assert!(
        e.contains("linlccd_integrals") && e.contains("\"rimp2\""),
        "{e}"
    );
    let e = c(
        "linlccd",
        "linlccd_integrals = \"exact\"\nauxbasis = \"cc-pvdz-ri\"",
    )
    .validate_local()
    .expect_err("auxbasis with the exact route");
    assert!(e.contains("auxbasis") && e.contains("no aux basis"), "{e}");
    let e = cfg(
        "linlccd",
        "energy",
        "[mp2]\nlinlccd_integrals = \"exact\"\n\
         [local]\nscheme = \"amplitude-threshold\"\neps = 1e-4",
    )
    .validate_local()
    .expect_err("[local] with the exact route");
    assert!(e.contains("exact") && e.contains("[local]"), "{e}");
}

/// `[local]` rules that do not depend on the kind: the scheme is strict,
/// `eps` is REQUIRED with the amplitude threshold (no default), every
/// other key is refused under `scheme = "none"`, values are range-checked,
/// the sweep is sorted + de-duplicated, and the integral-direct knobs need
/// `integral_direct = true`. Each refusal is its own case, so dropping
/// any one check fails exactly the case that names it.
/// The configs a local RI-MP2 run hands the library, built by the ONE
/// builder the CLI and the Python binding share
/// (`LocalModel::rimp2_configs`): with no map key they are the
/// production maps of `DirectConfig::production`, the Fock screen at
/// `DIRECT_FOCK_SCREEN_KAPPA`, λ-Boys at its default, no pair gate.
/// The end-to-end CLI-vs-Python check is
/// `crates/ferric-python/tests/test_cli_lmp2_direct_matches_python.py`.
#[test]
fn local_rimp2_configs_are_the_production_defaults() {
    use ferric_mp2::lmp2_direct::{DirectConfig, DIRECT_FOCK_SCREEN_KAPPA};
    let m = cfg(
        "rimp2",
        "energy",
        "[local]\nscheme = \"amplitude-threshold\"\neps = 1e-4\nintegral_direct = true",
    )
    .local_model()
    .unwrap()
    .unwrap();
    let (l, d) = m.rimp2_configs(3, Some(123));
    let d = d.expect("integral_direct = true builds the direct maps");
    let p = DirectConfig::production();
    assert_eq!(
        (
            d.aux_radius_bohr,
            d.virt_radius_bohr,
            d.ao_tail,
            d.schwarz_skip,
            d.batch_merge,
            d.virt_schwarz_kappa,
            d.scratch_budget_bytes,
            d.slab_budget_bytes,
            d.eri3_pass,
            d.pair_skip,
            d.exact_gate,
        ),
        (
            p.aux_radius_bohr,
            p.virt_radius_bohr,
            p.ao_tail,
            p.schwarz_skip,
            p.batch_merge,
            p.virt_schwarz_kappa,
            p.scratch_budget_bytes,
            p.slab_budget_bytes,
            p.eri3_pass,
            p.pair_skip,
            p.exact_gate,
        )
    );
    // The production values themselves (a change here is a model change).
    assert_eq!(
        (
            p.aux_radius_bohr,
            p.virt_radius_bohr,
            p.ao_tail,
            p.schwarz_skip,
            p.batch_merge,
            p.eri3_pass,
        ),
        (
            10.0,
            Some(20.0),
            1e-4,
            1e-5,
            1,
            ferric_mp2::lmp2_direct::Eri3Pass::AuxMajor
        )
    );
    // No drift, field for field: a keyless `[local]` section resolves to
    // the library's production configs exactly. Debug covers every field,
    // so a field added later is compared without touching this test.
    let lib =
        ferric_mp2::lmp2_amplitude::AmplitudeLmp2Config::production_direct(1e-4, 3, Some(123));
    assert_eq!(format!("{l:?}"), format!("{lib:?}"));
    assert_eq!(format!("{d:?}"), format!("{p:?}"));
    assert_eq!(l.eps, 1e-4);
    assert_eq!(l.frozen_core, 3);
    assert_eq!(l.eri3_budget_bytes, Some(123));
    assert_eq!(l.fock_screen, Some(DIRECT_FOCK_SCREEN_KAPPA));
    assert_eq!(l.lambda_boys, ferric_mo::boys::LAMBDA_BOYS_DEFAULT);
    assert_eq!(l.pair_gate_cal, Some(40.0));
    assert!(!l.compute_reference);
    // In-core: no maps, the same Fock screen (a model knob, not a map).
    let m = cfg(
        "rimp2",
        "energy",
        "[local]\nscheme = \"amplitude-threshold\"\neps = 1e-4",
    )
    .local_model()
    .unwrap()
    .unwrap();
    let (l, d) = m.rimp2_configs(0, None);
    assert!(d.is_none());
    assert_eq!(l.fock_screen, Some(DIRECT_FOCK_SCREEN_KAPPA));
    assert_eq!(l.lambda_boys, ferric_mo::boys::LAMBDA_BOYS_DEFAULT);
}

#[test]
fn local_eri3_pass_resolution_is_strict() {
    let model = |body: &str| cfg("drpa", "energy", &format!("[local]\n{body}")).local_model();
    // eri3_pass: aux-major by default (batch_merge 1); an explicit
    // batch_merge > 1 with it is a hard error naming eri3_pass = "batches";
    // picking batches defaults batch_merge to 4.
    {
        use ferric_mp2::lmp2_direct::Eri3Pass;
        let pre = "scheme = \"amplitude-threshold\"\neps = 1e-4\nintegral_direct = true\n";
        for extra in [
            "batch_merge = 4",
            "eri3_pass = \"aux-major\"\nbatch_merge = 2",
        ] {
            let e = model(&format!("{pre}{extra}")).unwrap_err();
            assert!(e.contains("eri3_pass = \"batches\""), "{extra}: {e}");
        }
        let d = |extra: &str| {
            model(&format!("{pre}{extra}"))
                .unwrap()
                .unwrap()
                .direct
                .unwrap()
        };
        let a = d("eri3_pass = \"aux-major\"\nbatch_merge = 1");
        assert_eq!((a.eri3_pass, a.batch_merge), (Eri3Pass::AuxMajor, 1));
        let b = d("eri3_pass = \"batches\"");
        assert_eq!((b.eri3_pass, b.batch_merge), (Eri3Pass::Batches, 4));
        let b2 = d("eri3_pass = \"batches\"\nbatch_merge = 2");
        assert_eq!((b2.eri3_pass, b2.batch_merge), (Eri3Pass::Batches, 2));
    }
}

#[test]
fn local_section_values_are_strict() {
    let model = |body: &str| cfg("drpa", "energy", &format!("[local]\n{body}")).local_model();
    // exact: absent section, empty section, explicit none
    assert_eq!(cfg("drpa", "energy", "").local_model(), Ok(None));
    assert_eq!(model(""), Ok(None));
    assert_eq!(model("scheme = \"none\""), Ok(None));
    // strict scheme
    let e = model("scheme = \"amplitude_threshold\"").unwrap_err();
    assert!(
        e.contains("\"amplitude-threshold\"") && e.contains("\"none\""),
        "{e}"
    );
    let e = model("scheme = \"dlpno\"").unwrap_err();
    assert!(e.contains("dlpno"), "{e}");
    // eps required, no default
    let e = model("scheme = \"amplitude-threshold\"").unwrap_err();
    assert!(
        e.contains("requires eps") && e.contains("no default"),
        "{e}"
    );
    // 1e-4 loses tens of mEh on a chain of 16 carbons: not a value to name
    assert!(!e.contains("1e-4") && e.contains("compare"), "{e}");
    // eps = 0 is allowed (the exactness anchor)
    let m = model("scheme = \"amplitude-threshold\"\neps = 0.0")
        .unwrap()
        .unwrap();
    assert_eq!((m.eps, m.is_sweep, m.reference), (vec![0.0], false, false));
    let m = model("scheme = \"amplitude-threshold\"\neps = 1e-4\nreference = true")
        .unwrap()
        .unwrap();
    assert_eq!((m.eps, m.reference), (vec![1e-4], true));
    for bad in ["-1e-4", "inf", "nan"] {
        let e = model(&format!("scheme = \"amplitude-threshold\"\neps = {bad}")).unwrap_err();
        assert!(e.contains("eps must be finite and >= 0"), "{bad}: {e}");
    }
    // sweep: sorted, de-duplicated, validated, exclusive with eps
    let m = model("scheme = \"amplitude-threshold\"\neps_sweep = [1e-3, 0.0, 1e-3, 1e-4]")
        .unwrap()
        .unwrap();
    assert_eq!((m.eps, m.is_sweep), (vec![0.0, 1e-4, 1e-3], true));
    for bad in ["[]", "[1e-4, nan]", "[-1e-4]"] {
        assert!(
            model(&format!(
                "scheme = \"amplitude-threshold\"\neps_sweep = {bad}"
            ))
            .is_err(),
            "{bad}"
        );
    }
    let e = model("scheme = \"amplitude-threshold\"\neps = 1e-4\neps_sweep = [1e-4]").unwrap_err();
    assert!(e.contains("mutually exclusive"), "{e}");
    // every key is refused under scheme = "none" (and with no scheme)
    for (key, val) in [
        ("eps", "1e-4"),
        ("eps_sweep", "[1e-4]"),
        ("reference", "true"),
        ("reference", "false"),
        ("integral_direct", "true"),
        ("aux_radius", "10.0"),
        ("gate_cal", "0.7"),
    ] {
        for scheme in ["scheme = \"none\"\n", ""] {
            let e = model(&format!("{scheme}{key} = {val}")).unwrap_err();
            assert!(
                e.contains(key) && e.contains("scheme = \"none\""),
                "{key} under none: {e}"
            );
        }
    }
    // direct knobs need integral_direct = true
    for (key, val) in [
        ("aux_radius", "10.0"),
        ("virt_radius", "12.0"),
        ("ao_tail", "1e-3"),
        ("schwarz_skip", "1e-5"),
        ("batch_merge", "4"),
        ("eri3_pass", "\"batches\""),
        ("gate_cal", "0.7"),
        ("virt_schwarz_kappa", "1.0"),
    ] {
        for direct in ["", "integral_direct = false\n"] {
            let e = model(&format!(
                "scheme = \"amplitude-threshold\"\neps = 1e-4\n{direct}{key} = {val}"
            ))
            .unwrap_err();
            assert!(e.contains("integral_direct = true"), "{key}: {e}");
        }
    }
    // direct defaults are the measured production values; values checked
    let m = model("scheme = \"amplitude-threshold\"\neps = 1e-4\nintegral_direct = true")
        .unwrap()
        .unwrap();
    assert_eq!(
        m.direct,
        Some(LocalDirectKnobs {
            aux_radius: 10.0,
            virt_radius: 20.0,
            ao_tail: 1e-4,
            schwarz_skip: 1e-5,
            batch_merge: 1,
            eri3_pass: ferric_mp2::lmp2_direct::Eri3Pass::AuxMajor,
            gate_cal: Some(40.0),
            virt_schwarz_kappa: None,
            pair_skip: ferric_mp2::lmp2_direct::PairSkip::Auto,
            exact_gate: false,
        })
    );
    // the pair gate: a number, whole or not, or off by name
    for (val, cal) in [("\"off\"", None), ("40", Some(40.0)), ("5.6", Some(5.6))] {
        let m = model(&format!(
            "scheme = \"amplitude-threshold\"\neps = 1e-4\nintegral_direct = true\ngate_cal = {val}"
        ));
        assert_eq!(m.unwrap().unwrap().direct.unwrap().gate_cal, cal);
    }
    // The Fock screen is on by default on both paths; fock_screen = false
    // turns it off on either; a non-bool is a type error.
    let kappa = Some(ferric_mp2::lmp2_amplitude::FOCK_SCREEN_KAPPA_DEFAULT);
    assert_eq!(m.fock_screen, kappa);
    for direct in ["", "integral_direct = true\n"] {
        let on = model(&format!(
            "scheme = \"amplitude-threshold\"\neps = 1e-4\n{direct}"
        ))
        .unwrap()
        .unwrap();
        assert_eq!(on.fock_screen, kappa, "{direct:?}");
        let off = model(&format!(
            "scheme = \"amplitude-threshold\"\neps = 1e-4\n{direct}fock_screen = false"
        ))
        .unwrap()
        .unwrap();
        assert_eq!(off.fock_screen, None, "{direct:?}");
    }
    // virt_schwarz_kappa bounds the plain mask only: refused under the
    // Fock screen, accepted with it off
    let base = "scheme = \"amplitude-threshold\"\neps = 1e-4\nintegral_direct = true\n\
                virt_schwarz_kappa = 1.0\n";
    let e = model(base).unwrap_err();
    assert!(e.contains("fock_screen = false"), "{e}");
    let off = model(&format!("{base}fock_screen = false"))
        .unwrap()
        .unwrap();
    assert_eq!(off.direct.unwrap().virt_schwarz_kappa, Some(1.0));
    for bad in ["fock_screen = 1.0", "fock_screen = \"off\""] {
        let src = format!(
            "[molecule]\nxyz = \"testdata/molecules/water.xyz\"\n[basis]\nname = \"sto-3g\"\n\
             [method]\nkind = \"rimp2\"\ntask = \"energy\"\n[local]\n\
             scheme = \"amplitude-threshold\"\neps = 1e-4\nintegral_direct = true\n{bad}"
        );
        assert!(toml::from_str::<Config>(&src).is_err(), "{bad}");
    }
    for bad in [
        "aux_radius = 0.0",
        "virt_radius = -1.0",
        "ao_tail = -1e-3",
        "schwarz_skip = nan",
        "batch_merge = 0",
        "eri3_pass = \"batches\"\nbatch_merge = 0",
        "eri3_pass = \"Batches\"",
        "eri3_pass = \"aux_major\"",
        "gate_cal = 0.0",
        "gate_cal = \"none\"",
        "virt_schwarz_kappa = -1.0",
    ] {
        assert!(
            model(&format!(
                "scheme = \"amplitude-threshold\"\neps = 1e-4\nintegral_direct = true\n{bad}"
            ))
            .is_err(),
            "{bad}"
        );
    }
    // virtual_space: dense by default, strict selector, thresholds only
    // with "local", refused under scheme = "none"
    use ferric_mp2::vvhv_local::{LocalVvhvConfig, VirtualSpace};
    let at = "scheme = \"amplitude-threshold\"\neps = 1e-4\n";
    assert_eq!(
        model(at).unwrap().unwrap().virtual_space,
        VirtualSpace::Dense
    );
    assert_eq!(
        model(&format!("{at}virtual_space = \"dense\""))
            .unwrap()
            .unwrap()
            .virtual_space,
        VirtualSpace::Dense
    );
    assert_eq!(
        model(&format!("{at}virtual_space = \"local\""))
            .unwrap()
            .unwrap()
            .virtual_space,
        VirtualSpace::Local(LocalVvhvConfig::default())
    );
    assert_eq!(
        model(&format!(
            "{at}virtual_space = \"local\"\nvirtual_tau = 0.0\nvirtual_tau_loose = 0.0\n\
             virtual_solve_radius = 1e6\nvirtual_boys_tau = 0.0"
        ))
        .unwrap()
        .unwrap()
        .virtual_space,
        VirtualSpace::Local(LocalVvhvConfig {
            tau: 0.0,
            tau_loose: 0.0,
            solve_radius_bohr: Some(1e6),
            boys_tau: 0.0,
            ..LocalVvhvConfig::default()
        })
    );
    for bad in ["\"Local\"", "\"sparse\"", "\"\""] {
        let e = model(&format!("{at}virtual_space = {bad}")).unwrap_err();
        assert!(e.contains("virtual_space"), "{bad}: {e}");
    }
    for (key, val) in [
        ("virtual_tau", "1e-9"),
        ("virtual_tau_loose", "1e-6"),
        ("virtual_solve_radius", "30.0"),
        ("virtual_boys_tau", "1e-8"),
    ] {
        for vs in ["", "virtual_space = \"dense\"\n"] {
            let e = model(&format!("{at}{vs}{key} = {val}")).unwrap_err();
            assert!(e.contains("virtual_space = \"local\""), "{key}: {e}");
        }
        for scheme in ["scheme = \"none\"\n", ""] {
            let e = model(&format!("{scheme}{key} = {val}")).unwrap_err();
            assert!(e.contains(key) && e.contains("scheme = \"none\""), "{e}");
        }
    }
    for bad in [
        "virtual_tau = -1e-9",
        "virtual_tau_loose = nan",
        "virtual_solve_radius = 0.0",
        "virtual_boys_tau = inf",
    ] {
        assert!(
            model(&format!("{at}virtual_space = \"local\"\n{bad}")).is_err(),
            "{bad}"
        );
    }
    let e = model("virtual_space = \"local\"").unwrap_err();
    assert!(e.contains("virtual_space"), "{e}");
    // a typo'd [local] key is a parse error
    let src = "[molecule]\nxyz = \"w.xyz\"\n[basis]\nname = \"sto-3g\"\n[method]\n\
               kind = \"drpa\"\n[local]\nscheme = \"amplitude-threshold\"\nepsilon = 1e-4\n";
    let e = toml::from_str::<Config>(src)
        .err()
        .expect("typo must not parse");
    assert!(e.to_string().contains("epsilon"), "{e}");
}

/// `[local]` on `rs-mp2-rpa` reads eps and `cg_energy_target` from the
/// shared model, requires an explicit eps, and refuses every key the
/// route cannot honour BY NAME: the MP2-only direct/virtual/lambda/fock
/// keys, the terf split, a canonical reference, a sweep, and open shell.
#[test]
fn local_rs_mp2_rpa_takes_eps_and_refuses_what_it_cannot_mask() {
    let at = "[local]\nscheme = \"amplitude-threshold\"\n";
    let run = |mp2: &str, local: &str| {
        let body = format!("{mp2}{at}{local}");
        cfg("rs-mp2-rpa", "energy", &body).validate_local()
    };
    run("", "eps = 1e-4\n").unwrap();
    run(
        "[mp2]\nomega = 0.42\nformulation = \"mixed-rings\"\n",
        "eps = 0.0\n",
    )
    .unwrap();
    run("", "eps = 1e-4\ncg_energy_target = \"strict\"\n").unwrap();
    run("", "eps = 1e-4\nlambda_boys = 0.5\n").unwrap();
    let e = run("", "").unwrap_err();
    assert!(e.contains("requires eps"), "{e}");
    for (mp2, local, key) in [
        (
            "",
            "eps = 1e-4\nintegral_direct = true\n",
            "integral_direct",
        ),
        (
            "",
            "eps = 1e-4\nvirtual_space = \"local\"\n",
            "virtual_space",
        ),
        ("", "eps_sweep = [1e-3, 1e-4]\n", "eps_sweep"),
        ("", "eps = 1e-4\nreference = true\n", "reference"),
        (
            "[mp2]\nattenuator = \"terf\"\n",
            "eps = 1e-4\n",
            "attenuator",
        ),
        ("[mp2]\nr0 = 1.6\n", "eps = 1e-4\n", "r0"),
        ("[mp2]\nterf_omega = 0.4\n", "eps = 1e-4\n", "terf_omega"),
        (
            "[mp2]\nlr_aux_threshold = 1e-2\n",
            "eps = 1e-4\n",
            "lr_aux_threshold",
        ),
        (
            "[mp2]\nomega_scan = [0.3, 0.4]\n",
            "eps = 1e-4\n",
            "omega_scan",
        ),
        (
            "[mp2]\nformulations = [\"lr-rings\"]\n",
            "eps = 1e-4\n",
            "formulations",
        ),
    ] {
        let e = run(mp2, local).expect_err(key);
        assert!(e.contains(key), "{key}: {e}");
    }
    // attenuator = "erf" is the default spelled out, not a terf request
    run("[mp2]\nattenuator = \"erf\"\n", "eps = 1e-4\n").unwrap();
    let open = format!(
        "[molecule]\nxyz = \"testdata/molecules/water.xyz\"\nmultiplicity = 3\n\
         [basis]\nname = \"sto-3g\"\n[method]\nkind = \"rs-mp2-rpa\"\ntask = \"energy\"\n\
         {at}eps = 1e-4\n"
    );
    let e = toml::from_str::<Config>(&open)
        .unwrap()
        .validate_local()
        .unwrap_err();
    assert!(e.contains("closed-shell only"), "{e}");
}

/// `subtraction = "matched"` takes both splits, one point and the
/// frequency grid of its exact ring, and is never on unless named.
#[test]
fn matched_subtraction_is_named_and_refuses_what_it_does_not_read() {
    let at = "[local]\nscheme = \"amplitude-threshold\"\neps = 1e-4\n";
    let on = "subtraction = \"matched\"\n";
    let make = |kind: &str, mp2: &str, l: &str| cfg(kind, "energy", &format!("{mp2}{at}{l}"));
    let model = |mp2: &str, l: &str| {
        let c = make("rs-mp2-rpa", mp2, l);
        c.validate_local().unwrap();
        c.local_model().unwrap().unwrap().matched
    };
    assert_eq!(model("", ""), None);
    assert_eq!(model("", "subtraction = \"per-range\"\n"), None);
    let m = model("", on).unwrap();
    let ratio = ferric_mp2::cutoff::SWITCH_RATIO_DEFAULT;
    assert_eq!((m.eps, m.switch_ratio), (1e-4, ratio));
    assert_eq!(m.lambda_boys, ferric_mo::boys::LAMBDA_BOYS_DEFAULT);
    assert_eq!(m.localization, ferric_mo::localize::OccupiedScheme::Boys);
    let ibo = model("", &format!("{on}localization = \"ibo\"\n")).unwrap();
    assert_eq!(ibo.localization, ferric_mo::localize::OccupiedScheme::Ibo);
    assert_eq!(ibo.lambda_boys, 0.0);
    let terf = "[mp2]\nattenuator = \"terf\"\nr0 = 0.73\nterf_omega = 0.9\n";
    let m = model(terf, &format!("{on}switch_ratio = 5.0\n")).unwrap();
    assert_eq!(m.switch_ratio, 5.0);
    // 1 is the sharp mask, as in every local kind
    let m = model("", &format!("{on}switch_ratio = 1.0\nlambda_boys = 0.0\n")).unwrap();
    assert_eq!((m.switch_ratio, m.lambda_boys), (1.0, 0.0));
    // the matched mask has no Fock screen
    assert!(model("", &format!("{on}fock_screen = false\n")).is_some());
    // the ring is the exact one, on the [rpa] grid
    let c = make("rs-mp2-rpa", "[rpa]\nn_quad = 24\n", on);
    key_table::check_section(&c, "rpa").unwrap();
    let c = make("rs-mp2-rpa", "[rpa]\nn_quad = 24\n", "");
    assert!(key_table::check_section(&c, "rpa").is_err());

    let refused = |mp2: &str, l: &str, key: &str| {
        let e = make("rs-mp2-rpa", mp2, l).validate_local().expect_err(key);
        assert!(e.contains(key), "{key}: {e}");
    };
    refused("", &format!("{on}switch_ratio = 0.5\n"), "switch_ratio");
    refused("", &format!("{on}fock_screen = true\n"), "fock_screen");
    refused("", &format!("{on}reference = true\n"), "reference");
    refused("[mp2]\nlr_aux_threshold = 1e-6\n", on, "lr_aux_threshold");
    let fit = "[mp2]\nlr_aux_threshold = 1e-6\nlr_local_fit = [5.0, 7.0]\n";
    refused(fit, on, "lr_local_fit");
    refused(
        "",
        &format!("{on}cg_energy_target = 1e-8\n"),
        "cg_energy_target",
    );
    refused("", "subtraction = \"both\"\n", "unknown subtraction");
    refused("[mp2]\nformulation = \"mixed-rings\"\n", on, "mixed-rings");
    refused("[mp2]\nrings = \"all\"\n", on, "rings");
    refused("[mp2]\nomega_scan = [0.3, 0.4]\n", on, "omega_scan");
    refused(
        "[mp2]\nattenuator = \"terf\"\nr0_sweep = [1.0]\n",
        on,
        "r0_sweep",
    );
    for kind in ["rimp2", "drpa"] {
        let e = make(kind, "", on).validate_local().unwrap_err();
        assert!(e.contains("subtraction"), "{kind}: {e}");
    }
}

/// Every local kind reads `[local] switch_ratio`: 2 by default, 1 is the
/// sharp mask. A width below 1 or not finite is refused, and so is the key
/// without a scheme.
#[test]
fn switch_ratio_is_the_width_of_every_local_kind() {
    let at = "[local]\nscheme = \"amplitude-threshold\"\neps = 1e-4\n";
    for kind in ["rimp2", "drpa", "rs-mp2-rpa"] {
        let ratio = |l: &str| {
            let c = cfg(kind, "energy", &format!("{at}{l}"));
            c.validate_local()?;
            Ok::<_, String>(c.local_model()?.unwrap().switch_ratio)
        };
        let default = ferric_mp2::cutoff::SWITCH_RATIO_DEFAULT;
        assert_eq!(ratio("").unwrap(), default, "{kind}");
        assert_eq!(ratio("switch_ratio = 1.0\n").unwrap(), 1.0, "{kind}");
        for bad in ["0.9", "nan", "inf"] {
            let e = ratio(&format!("switch_ratio = {bad}\n")).unwrap_err();
            assert!(e.contains("switch_ratio"), "{kind} {bad}: {e}");
        }
        let c = cfg(kind, "energy", "[local]\nswitch_ratio = 2.0\n");
        let e = c.validate_local().unwrap_err();
        // one key, named once and in the singular
        assert!(e.contains("[local] switch_ratio set with"), "{kind}: {e}");
        assert!(e.ends_with("or remove the key"), "{kind}: {e}");
    }
}

/// `[local]` rules that depend on the kind/task/molecule, and the `[mp2]`
/// keys the local paths do not read. Each refusal is its own case.
#[test]
fn unread_mp2_keys_are_refused_even_when_non_finite() {
    // serde_json maps a non-finite f64 to null, which once made
    // `omega = nan` look unset and slip past the refusal.
    for value in ["0.4", "nan", "inf", "-inf"] {
        let body = format!("[mp2]\nomega = {value}\n");
        assert_eq!(
            cfg("drpa", "energy", &body).mp2.set_keys(),
            vec!["omega".to_string()],
            "{value}"
        );
        let e = cfg("drpa", "energy", &body)
            .validate_task_compat()
            .expect_err(value);
        assert!(e.contains("omega"), "{value}: {e}");
    }
    assert!(cfg("drpa", "energy", "").mp2.set_keys().is_empty());
}

/// `[local] lambda_boys`: default 10 on every local kind, 0 accepted (plain
/// Boys), negative / non-finite refused, refused under scheme = "none".
#[test]
fn local_lambda_boys_is_strict_and_read_by_every_local_kind() {
    let at = "[local]\nscheme = \"amplitude-threshold\"\neps = 1e-4\n";
    let model =
        |kind: &str, extra: &str| cfg(kind, "energy", &format!("{at}{extra}")).local_model();
    let lam = |m: Result<Option<LocalModel>, String>| m.unwrap().unwrap().lambda_boys;
    assert_eq!(
        lam(model("rimp2", "")),
        ferric_mo::boys::LAMBDA_BOYS_DEFAULT
    );
    assert_eq!(lam(model("rimp2", "lambda_boys = 0.0\n")), 0.0);
    assert_eq!(lam(model("rimp2", "lambda_boys = 3.5\n")), 3.5);
    // another scheme: lambda_boys is Boys' own, so unset means 0
    let ibo = "localization = \"ibo\"\n";
    for kind in ["rimp2", "drpa", "linlccd"] {
        let m = model(kind, ibo).unwrap().unwrap();
        assert_eq!(m.localization, ferric_mo::localize::OccupiedScheme::Ibo);
        assert_eq!(m.lambda_boys, 0.0);
    }
    let e = model("rimp2", &format!("{ibo}lambda_boys = 3.5\n")).unwrap_err();
    assert!(e.contains("lambda_boys") && e.contains("boys"), "{e}");
    let e = model("rimp2", "localization = \"bogus\"\n").unwrap_err();
    assert!(e.contains("unknown localization"), "{e}");
    for bad in ["-1.0", "nan", "inf"] {
        let e = model("rimp2", &format!("lambda_boys = {bad}\n")).unwrap_err();
        assert!(
            e.contains("lambda_boys") && e.contains(">= 0"),
            "{bad}: {e}"
        );
    }
    let e = cfg(
        "rimp2",
        "energy",
        "[local]\nscheme = \"none\"\nlambda_boys = 10.0\n",
    )
    .local_model()
    .unwrap_err();
    assert!(
        e.contains("lambda_boys") && e.contains("scheme = \"none\""),
        "{e}"
    );
    let ok = |kind: &str| {
        cfg(kind, "energy", &format!("{at}lambda_boys = 10.0\n")).validate_task_compat()
    };
    for kind in ["rimp2", "opmp3", "drpa", "linlccd", "rs-mp2-rpa"] {
        assert_eq!(ok(kind), Ok(()), "{kind}");
        let default = lam(model(kind, ""));
        assert_eq!(default, ferric_mo::boys::LAMBDA_BOYS_DEFAULT, "{kind}");
        assert_eq!(lam(model(kind, "lambda_boys = 0.0\n")), 0.0, "{kind}");
    }
}

/// `[local] cg_energy_target` is the stopping rule of the local-MP2 PCG:
/// omitted, the 1e-7 Ha energy target (the library default); an energy
/// or `"strict"` reaches the library config unchanged; a non-positive or
/// non-finite energy, any other word, a boolean, the exact method, and
/// every non-MP2 kind refuse it.
#[test]
fn local_cg_energy_target_defaults_to_1e7_takes_strict_and_is_mp2_only() {
    use ferric_mp2::lmp2_amplitude::{CgEnergyTarget, LMP2_CG_ENERGY_TARGET_DEFAULT};
    let at = "[local]\nscheme = \"amplitude-threshold\"\neps = 1e-4\n";
    let model =
        |kind: &str, extra: &str| cfg(kind, "energy", &format!("{at}{extra}")).local_model();
    let lib = |m: Result<Option<LocalModel>, String>| {
        m.unwrap()
            .unwrap()
            .rimp2_configs(0, None)
            .0
            .cg_energy_target
    };
    assert_eq!(
        lib(model("rimp2", "")),
        CgEnergyTarget::Ha(LMP2_CG_ENERGY_TARGET_DEFAULT)
    );
    assert_eq!(LMP2_CG_ENERGY_TARGET_DEFAULT, 1e-7);
    assert_eq!(
        lib(model("rimp2", "cg_energy_target = 1e-8\n")),
        CgEnergyTarget::Ha(1e-8)
    );
    assert_eq!(
        lib(model("rimp2", "cg_energy_target = \"strict\"\n")),
        CgEnergyTarget::Strict
    );
    for bad in ["0.0", "-1e-7", "nan", "inf"] {
        let e = model("rimp2", &format!("cg_energy_target = {bad}\n")).unwrap_err();
        assert!(
            e.contains("cg_energy_target") && e.contains("> 0") && e.contains("strict"),
            "{bad}: {e}"
        );
    }
    let e = model("rimp2", "cg_energy_target = \"loose\"\n").unwrap_err();
    assert!(
        e.contains("unknown value \"loose\"") && e.contains("strict"),
        "{e}"
    );
    let src = format!(
        "[molecule]\nxyz = \"testdata/molecules/water.xyz\"\n[basis]\nname = \"sto-3g\"\n\
         [method]\nkind = \"rimp2\"\ntask = \"energy\"\n{at}cg_energy_target = true\n"
    );
    assert!(
        toml::from_str::<Config>(&src).is_err(),
        "a boolean is not a target"
    );
    for set in ["1e-7", "\"strict\""] {
        let e = cfg(
            "rimp2",
            "energy",
            &format!("[local]\nscheme = \"none\"\ncg_energy_target = {set}\n"),
        )
        .local_model()
        .unwrap_err();
        assert!(
            e.contains("cg_energy_target") && e.contains("scheme = \"none\""),
            "{e}"
        );
        let ok = |kind: &str| {
            cfg(kind, "energy", &format!("{at}cg_energy_target = {set}\n")).validate_task_compat()
        };
        assert_eq!(ok("rimp2"), Ok(()));
        for kind in ["drpa", "linlccd", "opmp3"] {
            let e = ok(kind).expect_err(kind);
            assert!(
                e.contains("cg_energy_target") && e.contains("\"rimp2\" or \"att-rimp2\""),
                "{e}"
            );
        }
    }
}

/// `[local] fock_screen` is read by every local kind, and by rimp2 also with
/// integral_direct.
#[test]
fn local_fock_screen_applies_to_every_local_kind() {
    let at = "[local]\nscheme = \"amplitude-threshold\"\neps = 1e-4\n";
    let ok = |kind: &str, extra: &str| {
        cfg(kind, "energy", &format!("{at}{extra}fock_screen = false\n")).validate_task_compat()
    };
    assert_eq!(ok("rimp2", "integral_direct = true\n"), Ok(()));
    for kind in ["rimp2", "opmp3", "drpa", "linlccd", "rs-mp2-rpa"] {
        assert_eq!(ok(kind, ""), Ok(()), "{kind}");
    }
}

#[test]
fn local_section_kind_rules() {
    let at = "[local]\nscheme = \"amplitude-threshold\"\neps = 1e-4\n";
    let ok = |kind: &str, extra: &str| cfg(kind, "energy", extra).validate_task_compat();
    // the three kinds accept the scheme
    for kind in ["rimp2", "drpa", "linlccd"] {
        assert_eq!(ok(kind, at), Ok(()), "{kind}");
    }
    // [local] on any other kind, even scheme = "none"
    for kind in ["rhf", "ccsd", "pdep-rpa", "oo-rimp2", "scs-mp2"] {
        for body in [at, "[local]\nscheme = \"none\"\n"] {
            let e = ok(kind, body).expect_err(kind);
            assert!(e.contains("[local] applies to") && e.contains(kind), "{e}");
        }
    }
    // eps_sweep: drpa only
    let sweep = "[local]\nscheme = \"amplitude-threshold\"\neps_sweep = [1e-4, 1e-3]\n";
    assert_eq!(ok("drpa", sweep), Ok(()));
    for kind in ["rimp2", "linlccd"] {
        let e = ok(kind, sweep).expect_err(kind);
        assert!(e.contains("eps_sweep") && e.contains("drpa"), "{e}");
    }
    // integral_direct: rimp2 only (true or false)
    for flag in ["true", "false"] {
        let direct = format!("{at}integral_direct = {flag}\n");
        assert_eq!(ok("rimp2", &direct), Ok(()));
        for kind in ["drpa", "linlccd"] {
            let e = ok(kind, &direct).expect_err(kind);
            assert!(e.contains("integral_direct") && e.contains("rimp2"), "{e}");
        }
    }
    // virtual_space: rimp2 / att-rimp2 only (drpa / linlccd always dense)
    for vs in ["dense", "local"] {
        let body = format!("{at}virtual_space = \"{vs}\"\n");
        assert_eq!(ok("rimp2", &body), Ok(()));
        for kind in ["drpa", "linlccd"] {
            let e = ok(kind, &body).expect_err(kind);
            assert!(e.contains("virtual_space") && e.contains("rimp2"), "{e}");
        }
    }
    // local is energy-only
    for task in ["optimize", "frequencies"] {
        let e = cfg("rimp2", task, at)
            .validate_task_compat()
            .expect_err(task);
        assert!(
            e.contains("task = \"energy\" only") && e.contains(task),
            "{e}"
        );
        assert_eq!(cfg("rimp2", task, "").validate_task_compat(), Ok(()));
    }
    // local is closed-shell only
    let open = cfg("rimp2", "energy", at);
    let open = Config {
        molecule: MoleculeCfg {
            multiplicity: 3,
            ..open.molecule
        },
        ..open
    };
    let e = open.validate_task_compat().unwrap_err();
    assert!(
        e.contains("closed-shell only") && e.contains("multiplicity = 3"),
        "{e}"
    );
    // [mp2] keys the local rimp2 does not read
    let e = ok("rimp2", &format!("{at}[mp2]\nkappa = 1.45\n")).unwrap_err();
    assert!(e.contains("kappa") && e.contains("without [local]"), "{e}");
    assert_eq!(ok("rimp2", "[mp2]\nkappa = 1.45\n"), Ok(()));
    let e = ok("rimp2", &format!("{at}[mp2]\nc_os = 1.2\n")).unwrap_err();
    assert!(e.contains("c_os"), "{e}");
    assert_eq!(
        ok(
            "rimp2",
            &format!("{at}[mp2]\nauxbasis = \"cc-pvdz-ri\"\nfrozen_core = 1\n")
        ),
        Ok(())
    );
    // drpa and linlccd, exact or local
    for kind in ["drpa", "linlccd"] {
        for body in ["", at] {
            let e = ok(kind, &format!("{body}[mp2]\nomega = 0.4\n")).expect_err(kind);
            assert!(e.contains("omega"), "{kind}: {e}");
        }
    }
    // linlccd_variant: linlccd only (exact and local)
    let v = "[mp2]\nlinlccd_variant = \"full\"\n";
    assert_eq!(ok("linlccd", v), Ok(()));
    assert_eq!(ok("linlccd", &format!("{at}{v}")), Ok(()));
    for kind in ["drpa", "rimp2"] {
        let e = ok(kind, v).expect_err(kind);
        assert!(e.contains("linlccd_variant"), "{e}");
    }
}

/// Pre-fix, `k_builder = "cosx"` + optimize ran silently, pairing COSX
/// energies with an exact-exchange gradient. Reverting the cosx branch of
/// `validate_task_compat` fails the `expect_err`s; the `Ok` cases pin
/// that COSX energies and exact-exchange gradients are both still allowed.
/// COSX gradient tasks are admitted exactly for the SCF kinds whose
/// library gradient differentiates COSX, and refused for the rest.
#[test]
fn cosx_gradient_tasks_are_admitted_only_where_a_cosx_gradient_exists() {
    let cosx = "[scf]\nk_builder = \"cosx\"\n";
    for task in ["optimize", "frequencies"] {
        let e = cfg("rimp2", task, cosx)
            .validate_task_compat()
            .expect_err(task);
        assert!(e.contains("cosx") && e.contains(task), "{e}");
        for kind in ["rhf", "uhf", "rohf", "ksdft"] {
            assert_eq!(
                cfg(kind, task, cosx).validate_task_compat(),
                Ok(()),
                "{kind}"
            );
        }
    }
    assert_eq!(cfg("rhf", "energy", cosx).validate_task_compat(), Ok(()));
    for kb in ["direct", "link"] {
        let extra = format!("[scf]\nk_builder = \"{kb}\"\n");
        assert_eq!(
            cfg("rhf", "optimize", &extra).validate_task_compat(),
            Ok(())
        );
    }
}
