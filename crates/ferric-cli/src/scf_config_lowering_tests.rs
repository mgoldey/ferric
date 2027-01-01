//! [`try_scf_config`] must reproduce, field by field, the `RhfConfig`
//! literal `run` built before the `[scf]` section went through
//! `ferric_scf::options`. [`old_literal`] is that literal (with the
//! helpers it called), one field assignment per field on
//! `RhfConfig::default()` since `RhfConfig` became `#[non_exhaustive]`
//! (same values; a new field no longer fails to compile here), except
//! that the one global it read, the installed `[gpu]` settings, is the
//! `router_allowed` argument both sides receive. Configs are compared
//! through their `Debug` text, except `guess_basis`, whose `BasisSet` keeps
//! shells in a `HashMap` (its `Debug` order differs between equal values)
//! and is compared with `PartialEq`.
use super::*;
use crate::config::Config;
use crate::error::CliError;

// ── the oracle: the pre-refactor literal and the helpers it called ──

fn guess_basis_or_panic(cfg: &Config) -> Option<ferric_scf::basis2::GuessBasis> {
    cfg.scf
        .guess_basis_config()
        .unwrap_or_else(|e| panic!("error: {e}"))
}

fn resolve_pcm(cfg: &Config) -> Option<ferric_pcm::PcmConfig> {
    match cfg.pcm.as_ref()?.to_pcm_config() {
        Ok(p) => Some(p),
        Err(e) => {
            panic!("error: {e}");
        }
    }
}

fn resolve_polarizable(
    cfg: &Config,
    sys: Option<&ferric_scf::qmmm::QmmmSystem>,
) -> Option<ferric_scf::polarizable::PolarizableSites> {
    let (q, sys) = cfg.qmmm.as_ref().zip(sys)?;
    q.polarizable_embedding(sys)
        .unwrap_or_else(|e| panic!("error: {e}"))
}

fn scf_eri_mode(eri: Option<&str>) -> ferric_scf::incore_jk::EriMode {
    match eri.map(ferric_scf::incore_jk::EriMode::parse_config_str) {
        None => ferric_scf::incore_jk::EriMode::Auto,
        Some(Ok(m)) => m,
        Some(Err(e)) => {
            panic!("error: [scf] eri: {e}");
        }
    }
}

/// The inputs `run` computes before the literal, computed the same way.
struct Pre {
    xc: Option<String>,
    grid_prune: Option<ferric_dft::prune::PruneScheme>,
    screening_kind: ferric_scf::screening::ScreeningKind,
    budget_bytes: Option<usize>,
}

/// `None` when `run` would have exited before reaching the literal (a
/// bad `[scf] screening` or `[dft] grid_prune`); such a case has nothing
/// to compare.
fn pre(cfg: &Config) -> Option<Pre> {
    let screening_kind = cfg
        .scf
        .screening
        .as_deref()
        .map_or(Ok(ferric_scf::screening::ScreeningKind::default()), |s| {
            ferric_scf::screening::ScreeningKind::parse_config_str(s)
        })
        .ok()?;
    Some(Pre {
        xc: cfg.scf_functional(),
        grid_prune: resolve_grid_prune(cfg).ok()?,
        screening_kind,
        budget_bytes: cfg.memory.budget_bytes(),
    })
}

fn old_literal(
    cfg: &Config,
    task: &str,
    router_allowed: bool,
    qmmm_system: Option<&ferric_scf::qmmm::QmmmSystem>,
) -> RhfConfig {
    let Pre {
        xc,
        grid_prune,
        screening_kind,
        budget_bytes,
    } = pre(cfg).unwrap();
    // `run` held `Option<QmmmSystem>` and the literal borrowed it
    // (`match &qmmm_system`, `qmmm_system.as_ref()`); here the caller
    // hands in that borrow.
    let qmmm_system = qmmm_system.cloned();
    let mut c = RhfConfig::default();
    c.guess_basis = guess_basis_or_panic(cfg);
    c.xc_omega = None;
    c.max_iter = cfg.scf.max_iter;
    c.energy_conv = cfg.scf.energy_conv;
    // The one intended difference: a correlated gradient's reference
    // converges to 1e-9, and a correlated energy's to 1e-8, unless
    // `[scf] density_conv` says otherwise.
    let gradient = matches!(task, "optimize" | "frequencies") && cfg.method.kind == "rimp2";
    match cfg.scf.density_conv {
        v if gradient && v == 1e-6 => c.density_conv = 1e-9,
        v if v == 1e-6 && !methods::entry(&cfg.method.kind).is_scf() => {
            c.set_correlated_density_conv();
        }
        v => c.density_conv = v,
    }
    c.diis_size = cfg.scf.diis_size;
    c.diis_flavor = cfg
        .scf
        .diis_flavor()
        .unwrap_or_else(|e| panic!("error: {e}"));
    c.diis_switch_thresh = cfg.scf.diis_switch_thresh.unwrap_or(1e-1);
    c.smearing_sigma = cfg.scf.smearing_sigma;
    c.integral_thresh = cfg.scf.integral_thresh;
    c.integral_thresh_named = cfg.written_integral_thresh().is_some();
    // Verbatim then; the solver refused an unknown spelling, which
    // `old_first_error` reports where the lowering now does.
    c.k_builder = ferric_scf::options::KBuilderKind::parse_opt(cfg.scf.k_builder.as_deref())
        .ok()
        .flatten();
    c.cosx = cfg
        .scf
        .cosx_config(router_allowed)
        .unwrap_or_else(|e| panic!("error: {e}"));
    // Omitted fits: unset (exact) for Hartree-Fock and every energy,
    // def2-universal-jkfit for a Kohn-Sham geometry task (K only
    // without a named builder).
    let default_fit = |k: bool| match (&xc, ri_j_task_for(task)) {
        (None, _) | (_, ferric_scf::df_j::RiJTask::Energy) => None,
        _ if k && cfg.scf.k_builder.is_some() => None,
        _ => Some(ferric_scf::options::AuxBasis::default_jk()),
    };
    let k_unset = cfg.scf.rsh_lr_exchange.is_some()
        || cfg.scf.rsh_lr_anchor.is_some()
        || cfg.scf.rsh_sr_ace.is_some();
    c.df_j_aux = cfg.scf.df_j_aux_resolved().unwrap().or(default_fit(false));
    c.ri_j_precision = cfg
        .scf
        .ri_j_precision_resolved()
        .unwrap_or_else(|e| panic!("error: {e}"));
    c.ri_j_task = ri_j_task_for(task);
    c.ri_k_precision = cfg
        .scf
        .ri_k_precision_resolved()
        .unwrap_or_else(|e| panic!("error: {e}"));
    c.df_k_aux = cfg
        .scf
        .df_k_aux_resolved()
        .unwrap()
        .or(default_fit(true).filter(|_| !k_unset));
    c.xc = xc;
    c.dft_grid = cfg
        .main_dft_grid(grid_prune)
        .unwrap_or_else(|e| panic!("error: {e}"));
    c.nlc_grid = None;
    c.level_shift = cfg.scf.level_shift.unwrap_or(0.0);
    c.meta_gga_auto_level_shift = cfg.scf.level_shift.is_none();
    c.newton_trigger = if cfg.scf.soscf { 1e-3 } else { 0.0 };
    c.ah_trigger = 0.0;
    c.mom_after_iter = cfg.scf.mom_after_iter;
    c.mom_reference = cfg
        .scf
        .mom_reference_resolved()
        .unwrap_or_else(|e| panic!("error: {e}"));
    c.rohf_occupation_guard = true;
    c.constraints = Vec::new();
    c.cdft_lambda_tol = 1e-5;
    c.cdft_max_outer = 30;
    c.cdft_lambda_init = None;
    c.aurora = ferric_scf::aurora::AuroraConfig {
        enabled: cfg.scf.aurora,
        ..Default::default()
    };
    c.trah = Default::default();
    c.trah_trigger = cfg.scf.trah_trigger;
    c.cdft_stability_descent = true;
    c.scf_stability_descent = cfg.scf.stability_descent;
    c.fractional_occ = false;
    c.three_index_budget_bytes = budget_bytes.unwrap_or(0);
    c.init_guess_density = None;
    c.use_sad_guess = cfg
        .scf
        .use_density_guess()
        .unwrap_or_else(|e| panic!("error: {e}"));
    c.stall_window = None;
    c.divergence_tol = None;
    c.external_potential = match &qmmm_system {
        Some(sys) => sys.to_external_potential(),
        None => cfg.external_potential.to_external_potential(),
    };
    c.cosmo = cfg.cosmo.clone();
    c.pcm = resolve_pcm(cfg);
    c.polarizable = resolve_polarizable(cfg, qmmm_system.as_ref());
    c.verbose = cfg.scf.verbose;
    c.check_stability = cfg.scf.check_stability || cfg.scf.stability_descent;
    c.stability_limits = ferric_scf::stability::StabilityLimits {
        max_iter: cfg.scf.stability_max_iter.unwrap_or(100),
        max_subspace: cfg.scf.stability_max_subspace.unwrap_or(40),
    };
    c.screening = screening_kind;
    c.irrep_nelec = cfg.scf.irrep_nelec.as_ref().map(|m| {
        m.iter()
            .map(|(label, n)| (label.clone(), *n))
            .collect::<Vec<_>>()
    });
    c.symmetry = cfg.scf.symmetry;
    c.raw_handoff = None;
    c.eri = scf_eri_mode(cfg.scf.eri.as_deref());
    c.eri_route = Default::default();
    c.relativistic = cfg
        .scf
        .relativistic_resolved()
        .unwrap_or_else(|e| panic!("error: {e}"));
    c
}

/// The error `run` exited with while evaluating [`old_literal`], or
/// `None` if the literal was built: the literal's fallible resolvers, in
/// its field order, each mapped to the text its `or_exit` / bespoke exit
/// printed after `error: `.
fn old_first_error(
    cfg: &Config,
    router_allowed: bool,
    qmmm_system: Option<&ferric_scf::qmmm::QmmmSystem>,
) -> Option<String> {
    fn text<T, E: std::fmt::Display>(r: Result<T, E>) -> Result<(), String> {
        r.map(|_| ()).map_err(|e| e.to_string())
    }
    let grid_prune = pre(cfg)?.grid_prune;
    let first = || -> Result<(), String> {
        text(cfg.scf.guess_basis_config())?; // guess_basis
        text(cfg.scf.diis_flavor())?; // diis_flavor
        text(cfg.scf.cosx_config(router_allowed))?; // cosx
        text(cfg.scf.ri_j_precision_resolved())?; // ri_j_precision
        text(cfg.scf.ri_k_precision_resolved())?; // ri_k_precision
        text(cfg.main_dft_grid(grid_prune))?; // dft_grid
        text(cfg.scf.mom_reference_resolved())?; // mom_reference
        text(cfg.scf.use_density_guess())?; // use_sad_guess
        if let Some(pcm) = cfg.pcm.as_ref() {
            text(pcm.to_pcm_config())?; // pcm
        }
        if let Some((q, sys)) = cfg.qmmm.as_ref().zip(qmmm_system) {
            text(q.polarizable_embedding(sys))?; // polarizable
        }
        if let Some(eri) = cfg.scf.eri.as_deref() {
            // eri: `scf_eri_mode`'s own message
            ferric_scf::incore_jk::EriMode::parse_config_str(eri)
                .map_err(|e| format!("[scf] eri: {e}"))?;
        }
        // relativistic
        text(cfg.scf.relativistic_resolved())?;
        // k_builder: copied verbatim by the literal and refused by the
        // solver after everything else; now refused by the lowering as
        // its last fallible step, naming the file.
        let kb = cfg
            .scf
            .k_builder_kind()
            .map_err(|e| format!("{INPUT}: {e}"))?;
        // A builder next to a named K fit: one of the two is not run.
        let fit = cfg.scf.df_k_aux_resolved()?;
        ferric_scf::scf_jk::defaults::refuse_builder_beside_k_fit(kb, fit.as_ref())
            .map_err(|e| format!("{INPUT}: [scf] {e}"))
    };
    first().err()
}

// ── the new path, fed exactly what `try_run` now passes ──

/// The input file name the tests' lowering is given.
const INPUT: &str = "in.toml";

fn new_lowering(
    cfg: &Config,
    task: &str,
    router_allowed: bool,
    qmmm_system: Option<&ferric_scf::qmmm::QmmmSystem>,
) -> Option<Result<RhfConfig, CliError>> {
    let Pre {
        grid_prune,
        screening_kind,
        budget_bytes,
        ..
    } = pre(cfg)?;
    Some(try_scf_config(
        cfg,
        ScfConfigInputs {
            input_path: INPUT,
            task,
            cosx_router_allowed: router_allowed,
            grid_prune,
            budget_bytes,
            screening: screening_kind,
            qmmm_system,
        },
    ))
}

fn same(a: &RhfConfig, b: &RhfConfig, msg: &str) {
    assert_eq!(a.guess_basis, b.guess_basis, "{msg}: guess_basis");
    let (mut a, mut b) = (a.clone(), b.clone());
    a.guess_basis = None;
    b.guess_basis = None;
    assert_eq!(format!("{a:#?}"), format!("{b:#?}"), "{msg}");
}

/// `gc_rotation_route_warning`: an explicit `gc_rotation` warns only
/// when the SCF's route has no four-centre direct J or K build: RI-JK
/// (closed and open shell), RIJCOSX, and a pure functional on RI-J; not
/// four-centre HF, RI-J next to four-centre K, a hybrid's auto RI-JK
/// opted out with `""`, or an unset key.
#[test]
fn gc_rotation_warns_only_without_a_four_centre_build() {
    use ferric_scf::options::KBuilderKind;
    let hf = RhfConfig::default();
    let rijk = RhfConfig::default()
        .with_df_j_aux(ferric_scf::options::AuxBasis::parse("def2-universal-jkfit").unwrap())
        .with_df_k_aux(ferric_scf::options::AuxBasis::parse("def2-universal-jkfit").unwrap());
    let rij_direct_k = RhfConfig::default()
        .with_df_j_aux(ferric_scf::options::AuxBasis::parse("def2-universal-jkfit").unwrap());
    let rijcosx = RhfConfig::default()
        .with_df_j_aux(ferric_scf::options::AuxBasis::parse("def2-universal-jkfit").unwrap())
        .with_k_builder(KBuilderKind::Cosx);
    // The cosx-a backend runs the parent shells: gc_rotation is inert there.
    let rijcosx_a = rijcosx.clone().with_cosx(ferric_scf::cosx_k::CosxConfig {
        backend: ferric_scf::cosx_k::CosxBackend::CosxA,
        ..Default::default()
    });
    let pbe_exact = RhfConfig::default().with_xc("PBE");
    let pbe = pbe_exact.clone().with_ks_fits();
    let pbe0 = RhfConfig::default().with_xc("PBE0").with_ks_fits();
    let wb97x = RhfConfig::default()
        .with_xc("HYB_GGA_XC_WB97X")
        .with_ks_fits();
    let pbe0_exact = RhfConfig::default()
        .with_xc("PBE0")
        .with_df_j_aux(ferric_scf::options::AuxBasis::Off)
        .with_df_k_aux(ferric_scf::options::AuxBasis::Off);
    let rimp2 = ("rimp2", "optimize");
    let ksdft = ("ksdft", "energy");
    for (name, c, run, warns) in [
        ("hf", &hf, ("rhf", "energy"), false),
        ("rijk", &rijk, rimp2, true),
        ("ri-j + direct K", &rij_direct_k, ("rhf", "energy"), false),
        ("rijcosx", &rijcosx, ("rhf", "energy"), true),
        ("rijcosx cosx-a", &rijcosx_a, ("rhf", "energy"), true),
        ("pbe (RI-J, no K)", &pbe, ksdft, true),
        ("pbe (four-centre J)", &pbe_exact, ksdft, false),
        ("pbe0 (RI-JK)", &pbe0, ksdft, true),
        ("pbe0 opted out", &pbe0_exact, ksdft, false),
        // GW's exact-exchange diagonal is four-centre under gc_rotation.
        ("gw@pbe0", &pbe0, ("gw", "energy"), false),
        ("gw@wb97x", &wb97x, ("gw", "energy"), false),
        ("gw@pbe (no exact exchange)", &pbe, ("gw", "energy"), true),
    ] {
        // The md3c1e COSX kernel follows gc_rotation (not gc_kernel).
        let rot_reaches_cosx = name == "rijcosx";
        let w = gc_rotation_route_warning(&["gc_rotation"], c, run);
        assert_eq!(w.is_some(), warns && !rot_reaches_cosx, "{name}: {w:?}");
        if let Some(w) = w {
            assert!(w.contains("[scf] gc_rotation does not"), "{w}");
        }
        // `gc_kernel` alone, and both, warn the same way.
        let w = gc_rotation_route_warning(&["gc_kernel"], c, run);
        assert_eq!(w.is_some(), warns, "{name} gc_kernel: {w:?}");
        if let Some(w) = w {
            assert!(w.contains("[scf] gc_kernel does not"), "{w}");
        }
        let w = gc_rotation_route_warning(&["gc_rotation", "gc_kernel"], c, run);
        if let Some(w) = w {
            let want = if rot_reaches_cosx {
                "[scf] gc_kernel does not"
            } else {
                "[scf] gc_rotation and [scf] gc_kernel do not"
            };
            assert!(w.contains(want), "{w}");
        }
        assert_eq!(gc_rotation_route_warning(&[], c, run), None, "{name}");
    }
    // The advice is the opt-out the kind accepts: `jk = "exact"` where
    // `[scf] jk` is read, the df_*_aux opt-out (and no COSX) elsewhere.
    let jk = "set [scf] jk = \"exact\"";
    let df = "set [scf] df_j_aux = \"\" and df_k_aux = \"\"";
    for (c, run, want, not) in [
        (&rijk, ("rimp2", "optimize"), jk, df),
        (&rijk, ("rimp2", "frequencies"), jk, df),
        (&rijk, ("scs-mp2-2terfc", "optimize"), jk, df),
        (&rijk, ("rimp2", "energy"), jk, df),
        (&rijk, ("oo-rimp2", "optimize"), jk, df),
        (&rijk, ("pdep-rpa", "optimize"), df, jk),
        (&rijk, ("pdep-rpa", "energy"), df, jk),
        (&rijk, ("rhf", "energy"), df, jk),
        (&pbe0, ("ksdft", "optimize"), df, jk),
        (&pbe, ("gw", "energy"), df, jk),
    ] {
        let w = gc_rotation_route_warning(&["gc_rotation"], c, run).unwrap();
        assert!(w.ends_with(want) && !w.contains(not), "{run:?}: {w}");
    }
    let w = gc_rotation_route_warning(&["gc_kernel"], &rijcosx, ("rhf", "energy")).unwrap();
    assert!(w.ends_with("and drop k_builder = \"cosx\""), "{w}");
}

/// `[scf] gc_rotation` reaches `RhfConfig::gc_rotation`; unset leaves it
/// `None`; a value outside auto | rot1 | off (another case included) is
/// refused by key name.
#[test]
fn gc_rotation_key_reaches_the_config() {
    use ferric_scf::direct_jk::GcRotate;
    for (value, want) in [
        ("auto", GcRotate::Auto),
        ("rot1", GcRotate::Rot1),
        ("off", GcRotate::Off),
    ] {
        let cfg = parse(&header(
            "rhf",
            &format!("[scf]\ngc_rotation = \"{value}\"\n"),
        ));
        let c = new_lowering(&cfg, "energy", false, None).unwrap().unwrap();
        assert_eq!(c.gc_rotation, Some(want), "{value}");
    }
    let cfg = parse(&header("rhf", ""));
    let c = new_lowering(&cfg, "energy", false, None).unwrap().unwrap();
    assert_eq!(c.gc_rotation, None);
    // The spelling is exact, like the other `[scf]` string keys.
    for bad in ["ROT1", "Off", " auto"] {
        let cfg = parse(&header("rhf", &format!("[scf]\ngc_rotation = \"{bad}\"\n")));
        assert!(cfg.scf.validate().is_err(), "{bad:?}");
    }
    let cfg = parse(&header("rhf", "[scf]\ngc_rotation = \"none\"\n"));
    let e = new_lowering(&cfg, "energy", false, None)
        .unwrap()
        .unwrap_err();
    assert!(e.to_string().contains("[scf] gc_rotation"), "{e}");
    // ... and at load time, by the `[scf]` validation `load_config` runs.
    let e = cfg.scf.validate().unwrap_err();
    assert!(e.contains("[scf] gc_rotation"), "{e}");
    assert!(parse(&header("rhf", "[scf]\ngc_rotation = \"rot1\"\n"))
        .scf
        .validate()
        .is_ok());
}

/// With no `[scf]` key, the reference of every correlated gradient is
/// bit for bit the config its library driver takes by default; a key the
/// input sets reaches it.
#[test]
fn correlated_gradient_references_run_the_scf_section() {
    let kinds = methods::kinds(|m| config::re_solves_reference(m.kind, "optimize"));
    let mol = Molecule::parse_xyz("2\nh2\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
    let bs = basis::bundled("sto-3g").unwrap();
    // The config the driver solves its reference with.
    let reference = |kind: &str, task: &str, scf: &str| {
        let cfg = parse(&header(kind, &format!("task = \"{task}\"\n[scf]\n{scf}")));
        let mut c = new_lowering(&cfg, task, false, None).unwrap().unwrap();
        apply_scf_jk(&cfg, task, &mut c).unwrap();
        let r = if matches!(kind, "rpa" | "pdep-rpa") {
            let (_, _, route, _) =
                rpa_gradient_setup(&cfg, &mol, &bs, Operator::coulomb(), &c, None).unwrap();
            route.reference.config(None)
        } else {
            let jk = rimp2_gradient_scf_jk(kind, &c).unwrap();
            jk.on_route(&jk.reference.config(None))
        };
        // The certificate's SCF runs on `c` itself.
        same(&c, &r, &format!("{kind} {task}: certificate vs gradient"));
        r
    };
    for kind in kinds {
        for task in ["optimize", "frequencies"] {
            let library = RhfConfig::gradient_reference(None).for_geometry_task();
            same(
                &library,
                &reference(
                    kind,
                    task,
                    if matches!(kind, "rpa" | "pdep-rpa") {
                        ""
                    } else {
                        "jk = \"exact\"\n"
                    },
                ),
                &format!("{kind} {task}"),
            );
            let c = reference(
                kind,
                task,
                "max_iter = 7\nenergy_conv = 1e-7\ndensity_conv = 1e-5\n\
                 density_max_conv = 1e-4\ndiis = \"adiis\"\ndiis_size = 5\n\
                 diis_switch_thresh = 0.2\nguess = \"hcore\"\nsoscf = true\n\
                 level_shift = 0.3\ngc_rotation = \"off\"\nk_builder = \"link\"\n\
                 screening = \"csam\"\neri = \"direct\"\nintegral_thresh = 1e-11\n",
            );
            assert_eq!(
                (
                    c.max_iter,
                    c.energy_conv,
                    c.density_conv,
                    c.density_max_conv
                ),
                (7, 1e-7, 1e-5, Some(1e-4)),
                "{kind}"
            );
            assert_eq!(
                (
                    c.diis_flavor,
                    c.diis_size,
                    c.diis_switch_thresh,
                    c.level_shift
                ),
                (ferric_scf::diis::DiisFlavor::Adiis, 5, 0.2, 0.3),
                "{kind}"
            );
            assert!(!c.use_sad_guess && c.newton_trigger > 0.0, "{kind}");
            assert_eq!(c.gc_rotation, Some(ferric_scf::direct_jk::GcRotate::Off));
            assert_eq!(c.k_builder, Some(ferric_scf::options::KBuilderKind::Link));
            assert_eq!(c.screening, ferric_scf::screening::ScreeningKind::Csam);
            assert_eq!(c.eri, ferric_scf::incore_jk::EriMode::Direct);
            assert_eq!(c.integral_thresh, 1e-11);
        }
    }
    for key in ["smearing_sigma = 0.01\n", "mom_after_iter = 3\n"] {
        let cfg = parse(&header(
            "rimp2",
            &format!("task = \"optimize\"\n[scf]\n{key}"),
        ));
        let c = new_lowering(&cfg, "optimize", false, None)
            .unwrap()
            .unwrap();
        assert!(rimp2_gradient_scf_jk("rimp2", &c).is_err(), "{key}");
    }
}

/// The RI-MP2 family's geometry gradient carries `[scf] jk_digest` on
/// its J/K route (`ScfJk::jk_digest`), four-centre and RI-JK alike; an
/// unset key leaves the route's digest unset (the variable decides) and
/// the route otherwise unchanged.
#[test]
fn rimp2_geometry_route_carries_jk_digest() {
    use ferric_scf::direct_jk::GcKernel;
    use ferric_scf::quartet_scatter::JkDigest;
    use ferric_scf::scf_jk::ScfJk;
    let fitted = |c: &mut ferric_scf::rhf::RhfConfig| {
        c.df_j_aux = Some(ferric_scf::options::AuxBasis::parse("def2-universal-jkfit").unwrap());
        c.df_k_aux = Some(ferric_scf::options::AuxBasis::parse("def2-universal-jkfit").unwrap());
    };
    for (fit, want) in [
        (false, ScfJk::exact()),
        (
            true,
            ScfJk::rijk(ferric_scf::FitBasis::bundled("def2-universal-jkfit").unwrap()),
        ),
    ] {
        let mut c = ferric_scf::rhf::RhfConfig::default();
        if fit {
            fitted(&mut c);
        }
        // The J/K route alone: the settings of the reference SCF are in
        // `correlated_gradient_references_run_the_scf_section`.
        let route = |kind: &str, c: &RhfConfig| {
            let mut jk = rimp2_gradient_scf_jk(kind, c).unwrap();
            jk.reference = Default::default();
            jk
        };
        assert_eq!(route("rimp2", &c), want.clone());
        for d in [JkDigest::Pair, JkDigest::Legacy] {
            c.jk_digest = Some(d);
            for kind in ["rimp2", "scs-mp2", "att-rimp2", "scs-mp2-2terfc"] {
                assert_eq!(
                    route(kind, &c),
                    want.clone().with_jk_digest(Some(d)),
                    "{kind} fit={fit}"
                );
            }
        }
        // `[scf] gc_kernel` travels the same way.
        for g in [GcKernel::Auto, GcKernel::Off] {
            c.gc_kernel = Some(g);
            for kind in ["rimp2", "scs-mp2", "att-rimp2", "scs-mp2-2terfc"] {
                assert_eq!(
                    route(kind, &c),
                    want.clone()
                        .with_jk_digest(c.jk_digest)
                        .with_gc_kernel(Some(g)),
                    "{kind} fit={fit} {g}"
                );
            }
        }
    }
}

/// The `pdep-rpa` gradient route (`optimize` and `frequencies` share
/// `rpa_gradient_setup`) carries `[scf] jk_digest`; unset leaves it
/// unset, and the method is the one the key does not touch.
#[test]
fn pdep_rpa_gradient_route_carries_jk_digest() {
    use ferric_scf::quartet_scatter::JkDigest;
    let mol = Molecule::parse_xyz("2\nh2\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
    let bs = basis::bundled("sto-3g").unwrap();
    let route = |extra: &str| {
        let cfg = parse(&header(
            "pdep-rpa",
            &format!("task = \"optimize\"\n{extra}"),
        ));
        let c = new_lowering(&cfg, "optimize", false, None)
            .unwrap()
            .unwrap();
        rpa_gradient_setup(&cfg, &mol, &bs, Operator::coulomb(), &c, None)
            .unwrap()
            .2
    };
    let unset = route("");
    assert_eq!(unset.jk_digest, None);
    assert_eq!(unset.gc_kernel, None);
    for (value, want) in [("pair", JkDigest::Pair), ("legacy", JkDigest::Legacy)] {
        let r = route(&format!("[scf]\njk_digest = \"{value}\"\n"));
        assert_eq!(r.jk_digest, Some(want), "{value}");
        assert_eq!(r.method, unset.method, "{value}");
    }
    use ferric_scf::direct_jk::GcKernel;
    for (value, want) in [("auto", GcKernel::Auto), ("off", GcKernel::Off)] {
        let r = route(&format!("[scf]\ngc_kernel = \"{value}\"\n"));
        assert_eq!(r.gc_kernel, Some(want), "{value}");
        assert_eq!(r.method, unset.method, "{value}");
    }
}

/// `[scf] jk_digest` reaches `RhfConfig::jk_digest`; unset leaves it
/// `None`; a value outside pair | legacy (another case included) is
/// refused by key name, at load time and at lowering.
#[test]
fn jk_digest_key_reaches_the_config() {
    use ferric_scf::quartet_scatter::JkDigest;
    for (value, want) in [("pair", JkDigest::Pair), ("legacy", JkDigest::Legacy)] {
        let cfg = parse(&header("rhf", &format!("[scf]\njk_digest = \"{value}\"\n")));
        let c = new_lowering(&cfg, "energy", false, None).unwrap().unwrap();
        assert_eq!(c.jk_digest, Some(want), "{value}");
    }
    let cfg = parse(&header("rhf", ""));
    let c = new_lowering(&cfg, "energy", false, None).unwrap().unwrap();
    assert_eq!(c.jk_digest, None);
    for bad in ["Legacy", "PAIR", " pair", "8fold"] {
        let cfg = parse(&header("rhf", &format!("[scf]\njk_digest = \"{bad}\"\n")));
        let e = cfg.scf.validate().unwrap_err();
        assert!(e.contains("[scf] jk_digest"), "{bad:?}: {e}");
        let e = new_lowering(&cfg, "energy", false, None)
            .unwrap()
            .unwrap_err();
        assert!(e.to_string().contains("[scf] jk_digest"), "{e}");
    }
}

/// `[scf] gc_kernel` reaches `RhfConfig::gc_kernel` (unset: `None`) and
/// is refused by key name outside auto | off.
#[test]
fn gc_kernel_key_reaches_the_config() {
    use ferric_scf::direct_jk::GcKernel;
    for (value, want) in [("auto", GcKernel::Auto), ("off", GcKernel::Off)] {
        let cfg = parse(&header("rhf", &format!("[scf]\ngc_kernel = \"{value}\"\n")));
        let c = new_lowering(&cfg, "energy", false, None).unwrap().unwrap();
        assert_eq!(c.gc_kernel, Some(want), "{value}");
    }
    let cfg = parse(&header("rhf", ""));
    let c = new_lowering(&cfg, "energy", false, None).unwrap().unwrap();
    assert_eq!(c.gc_kernel, None);
    for bad in ["Auto", "OFF", " auto", "on"] {
        let cfg = parse(&header("rhf", &format!("[scf]\ngc_kernel = \"{bad}\"\n")));
        let e = cfg.scf.validate().unwrap_err();
        assert!(e.contains("[scf] gc_kernel"), "{bad:?}: {e}");
        let e = new_lowering(&cfg, "energy", false, None)
            .unwrap()
            .unwrap_err();
        assert!(e.to_string().contains("[scf] gc_kernel"), "{e}");
    }
}

/// The task / `[gpu]` combinations that change the CLI policy: the RI-J
/// task class (energy vs the geometry tasks) and the COSX fp64 router.
const TASKS: &[&str] = &["energy", "optimize", "frequencies", "md"];

fn parse(toml_text: &str) -> Config {
    toml::from_str(toml_text).unwrap_or_else(|e| panic!("{e}\n{toml_text}"))
}

fn header(kind: &str, extra: &str) -> String {
    format!(
        "[molecule]\nxyz = \"unused.xyz\"\n[basis]\nname = \"sto-3g\"\n\
         [method]\nkind = \"{kind}\"\n{extra}"
    )
}

/// The `[qmmm]` system `try_run` builds (`resolve_geometry`), if any.
fn qmmm_system_of(cfg: &Config) -> Option<ferric_scf::qmmm::QmmmSystem> {
    let q = cfg.qmmm.as_ref()?;
    Some(
        q.to_system(cfg.molecule.charge, cfg.molecule.multiplicity)
            .unwrap(),
    )
}

/// Whether `[scf] trah_trigger` is one `TrahTrigger::new` refuses.
fn bad_trah_trigger(cfg: &Config) -> bool {
    cfg.scf
        .trah_trigger
        .is_some_and(|t| ferric_scf::options::TrahTrigger::new(t).is_err())
}

/// Assert old == new for every task and router state -- the config when
/// both build one, the first error text when either refuses; returns how
/// many combinations the new lowering accepted.
///
/// The one difference allowed: `try_scf_config` checks `trah_trigger`
/// (`TrahTrigger::new`), which the old literal copied unchecked. That
/// check is unreachable in production: before `try_scf_config`, `try_run`
/// calls `Config::validate_task_compat`, which runs the same rule
/// (`ScfCfg::validate_accelerators`, via `validate_cli_wired_keys`) and
/// exits. So where the two sides disagree, the config must have a bad
/// `trah_trigger` AND be one that validation refuses -- the run never
/// got here.
fn check_all(toml_text: &str, label: &str) -> usize {
    let cfg = parse(toml_text);
    let sys = qmmm_system_of(&cfg);
    let mut ok = 0;
    for task in TASKS {
        for router in [false, true] {
            let msg = format!("{label}, task = {task}, router = {router}\n{toml_text}");
            let Some(new) = new_lowering(&cfg, task, router, sys.as_ref()) else {
                continue;
            };
            let old_err = old_first_error(&cfg, router, sys.as_ref());
            let new_err = new.as_ref().err().map(ToString::to_string);
            if new_err != old_err {
                assert!(
                    bad_trah_trigger(&cfg) && cfg.validate_task_compat().is_err(),
                    "{msg}: error differs: new {new_err:?}, old {old_err:?}"
                );
                continue;
            }
            if let Ok(new) = new {
                same(&old_literal(&cfg, task, router, sys.as_ref()), &new, &msg);
                ok += 1;
            }
        }
    }
    ok
}

const KINDS: &[(&str, &str)] = &[
    ("rhf", ""),
    ("uhf", ""),
    ("ksdft", "[dft]\nfunctional = \"pbe0\"\n"),
    ("rimp2", ""),
    (
        "rhf",
        "[dft]\nfunctional = \"b3lyp\"\ngrid_radial = 50\ngrid_angular = 110\n",
    ),
];

#[test]
fn default_toml_matches_old_literal() {
    for (kind, extra) in KINDS {
        let ok = check_all(&header(kind, extra), &format!("default {kind}"));
        assert_eq!(ok, 2 * TASKS.len(), "{kind}");
    }
}

/// Every `[scf]` key the literal read, with values valid together, plus
/// the other sections it read (`[memory]`, `[pcm]`, `[dft]` grid).
const ALL_KEYS: &str = "\
[scf]
max_iter = 77
energy_conv = 1e-7
density_conv = 3e-9
diis_size = 5
diis = \"adiis\"
diis_switch_thresh = 0.05
smearing_sigma = 0.01
guess = \"hcore\"
guess_basis = \"sto-3g\"
guess_projection = \"overlap\"
soscf = true
aurora = true
trah_trigger = 1e-4
integral_thresh = 1e-11
ri_j_precision = \"f64\"
ri_k_precision = \"f32\"
k_builder = \"cosx\"
screening = \"csb\"
eri = \"direct\"
relativistic = \"x2c1e\"
cosx_grid = { radial = 35, angular = 194, prune = \"sgx\" }
cosx_final_pass = true
cosx_final_grid = { radial = 50, angular = 302 }
cosx_grid_schedule = true
cosx_overlap_fit = false
cosx_backend = \"md3c1e\"
cosx_screen_thresh = 1e-8
cosx_half_transform = \"dense\"
cosx_fp64_multiplier = 1e4
df_j_aux = \" def2-universal-jkfit \"
df_k_aux = \"Exact\"
level_shift = 0.0
mom_after_iter = 4
mom_reference = \"previous\"
verbose = true
check_stability = true
stability_descent = true
stability_max_iter = 77
stability_max_subspace = 31
symmetry = true
irrep_nelec = { A1 = 6, B2 = 2 }
[memory]
budget_gb = 2
[pcm]
solvent = \"water\"
";

#[test]
fn all_keys_toml_matches_old_literal() {
    for (kind, extra) in KINDS {
        let text = header(kind, &format!("{extra}{ALL_KEYS}"));
        // `cosx_fp64_multiplier` is only accepted with the router on.
        let ok = check_all(&text, &format!("all keys {kind}"));
        assert_eq!(ok, TASKS.len(), "{kind}");
    }
}

/// With the installed `[gpu]` settings of this (no-`gpu`-feature) test
/// build as the router input, as `try_run` reads it.
#[test]
fn installed_gpu_settings_router_matches_old_literal() {
    let router = ferric_core::gpu::settings().mixed_allows(ferric_core::gpu::MixedKernel::CosxKern);
    let cfg = parse(&header(
        "rhf",
        "[scf]\nk_builder = \"cosx\"\ncosx_screen_thresh = 1e-7\n",
    ));
    for task in TASKS {
        let new = new_lowering(&cfg, task, router, None).unwrap().unwrap();
        same(&old_literal(&cfg, task, router, None), &new, task);
    }
}

/// The bundled Thole fixture: a QM water and three MM point charges.
/// Resolved at run time (not via `CARGO_MANIFEST_DIR`), so an archived
/// test binary run from another checkout still finds it.
fn qmmm_pqr() -> String {
    crate::config::tests::runtime_workspace_root()
        .join("testdata/molecules/water_thole_sites.pqr")
        .display()
        .to_string()
}

/// `[qmmm]`: the MM point charges reach `external_potential` and the
/// Thole sites `polarizable` (with the default and an explicit `thole_a`,
/// and `thole_a = 0` = undamped), on the plain and the all-keys `[scf]`;
/// a polarizability list with no MM entry is the polarizable error path.
#[test]
fn qmmm_matches_old_literal() {
    let pqr = qmmm_pqr();
    let base = format!("[qmmm]\npqr = {pqr:?}\nqm_indices = [0, 1, 2]\n");
    let alphas = "polarizabilities_angstrom3 = \
                  [0.0, 0.0, 0.0, 0.0740923557432, 0.0740923557432, 0.163003182635]\n";
    let qmmm = [
        base.clone(),
        format!("{base}{alphas}"),
        format!("{base}{alphas}thole_a = 2.1304\n"),
        format!("{base}{alphas}thole_a = 0.0\n"),
    ];
    for (kind, extra) in KINDS {
        for q in &qmmm {
            for scf in ["", ALL_KEYS] {
                let text = header(kind, &format!("{extra}{scf}{q}"));
                let cfg = parse(&text);
                let sys = qmmm_system_of(&cfg).unwrap();
                assert!(!sys.mm_charge_positions().is_empty());
                let ok = check_all(&text, &format!("qmmm {kind}"));
                let want = if scf.is_empty() { 2 } else { 1 } * TASKS.len();
                assert_eq!(ok, want, "{kind}\n{text}");
                let new = new_lowering(&cfg, "energy", true, Some(&sys))
                    .unwrap()
                    .unwrap();
                assert!(new.external_potential.is_some(), "{text}");
                assert_eq!(
                    new.polarizable.is_some(),
                    q.contains("polarizabilities"),
                    "{text}"
                );
            }
        }
    }
    // No positive polarizability on an MM atom: the polarizable error,
    // which both sides must report identically.
    let text = header(
        "rhf",
        &format!("{base}polarizabilities_angstrom3 = [0.1, 0.1, 0.1, 0.0, 0.0, 0.0]\n"),
    );
    let cfg = parse(&text);
    let sys = qmmm_system_of(&cfg).unwrap();
    let old = old_first_error(&cfg, false, Some(&sys)).unwrap();
    assert!(old.contains("nothing would polarize"), "{old}");
    assert_eq!(check_all(&text, "qmmm no MM alpha"), 0);
}

/// splitmix64, as in `ferric_scf::options`' tests (no rand dependency).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn coin(&mut self) -> bool {
        self.next() & 1 == 1
    }
    /// True with probability 1/n.
    fn one_in(&mut self, n: u64) -> bool {
        self.next().is_multiple_of(n)
    }
    fn pick<T: Clone>(&mut self, xs: &[T]) -> T {
        xs[(self.next() % xs.len() as u64) as usize].clone()
    }
    /// A positive finite f64 spanning many decades, as TOML.
    fn pos(&mut self) -> String {
        let mantissa = 1.0 + (self.next() % 1000) as f64 / 1000.0;
        format!(
            "{:e}",
            mantissa * 10f64.powi((self.next() % 16) as i32 - 13)
        )
    }
    fn string(&mut self, xs: &[&str]) -> String {
        format!("{:?}", self.pick(xs))
    }
}

/// One random `[scf]` table (each key independently present, values
/// mostly valid with an occasional bad one) plus optional `[memory]` /
/// `[pcm]` / `[dft]` grid sections.
fn random_toml(r: &mut Rng) -> String {
    const AUX: &[&str] = &[
        "def2-universal-jkfit",
        "  def2-svp-jkfit ",
        "Exact",
        "none",
        " OFF ",
        "",
        "conventional",
    ];
    let cosx = r.one_in(3);
    let mut keys: Vec<(&'static str, String)> = Vec::new();
    fn put(
        r: &mut Rng,
        keys: &mut Vec<(&'static str, String)>,
        key: &'static str,
        value: impl FnOnce(&mut Rng) -> String,
    ) {
        if r.coin() {
            let v = value(r);
            keys.push((key, v));
        }
    }
    put(r, &mut keys, "max_iter", |r| {
        (r.next() % 300 + 1).to_string()
    });
    put(r, &mut keys, "energy_conv", |r| r.pos());
    put(r, &mut keys, "density_conv", |r| r.pos());
    put(r, &mut keys, "diis_size", |r| {
        (r.next() % 20 + 1).to_string()
    });
    put(r, &mut keys, "diis", |r| {
        r.string(&["pulay", "adiis", "ediis", "pulay", "nope"])
    });
    put(r, &mut keys, "diis_switch_thresh", |r| r.pos());
    put(r, &mut keys, "smearing_sigma", |r| r.pos());
    put(r, &mut keys, "guess", |r| {
        r.string(&["minao", "sad", "hcore", "minao", "nope"])
    });
    put(r, &mut keys, "soscf", |r| r.coin().to_string());
    put(r, &mut keys, "aurora", |r| r.coin().to_string());
    put(r, &mut keys, "trah_trigger", |r| {
        if r.one_in(8) {
            "-1.0".into()
        } else {
            r.pos()
        }
    });
    put(r, &mut keys, "integral_thresh", |r| r.pos());
    put(r, &mut keys, "ri_j_precision", |r| {
        r.string(&["f32", "f64", "f32", "f16"])
    });
    put(r, &mut keys, "ri_k_precision", |r| {
        r.string(&["f32", "f64", "f64", "f16"])
    });
    put(r, &mut keys, "screening", |r| {
        r.string(&["schwarz", "csb", "csam", "csb", "nope"])
    });
    put(r, &mut keys, "eri", |r| {
        r.string(&["auto", "direct", "incore", "auto", "nope"])
    });
    put(r, &mut keys, "relativistic", |r| {
        r.string(&["x2c1e", "x2c1e", "x2c1e", "nope"])
    });
    put(r, &mut keys, "df_j_aux", |r| r.string(AUX));
    put(r, &mut keys, "df_k_aux", |r| r.string(AUX));
    put(r, &mut keys, "level_shift", |r| {
        if r.coin() {
            "0.0".into()
        } else {
            r.pos()
        }
    });
    put(r, &mut keys, "mom_after_iter", |r| {
        (r.next() % 10).to_string()
    });
    put(r, &mut keys, "mom_reference", |r| {
        r.string(&["previous", "initial", "previous", "nope"])
    });
    put(r, &mut keys, "verbose", |r| r.coin().to_string());
    put(r, &mut keys, "check_stability", |r| r.coin().to_string());
    put(r, &mut keys, "stability_descent", |r| r.coin().to_string());
    put(r, &mut keys, "stability_max_iter", |r| {
        (1 + r.next() % 300).to_string()
    });
    put(r, &mut keys, "stability_max_subspace", |r| {
        (4 + r.next() % 60).to_string()
    });
    put(r, &mut keys, "symmetry", |r| r.coin().to_string());
    put(r, &mut keys, "irrep_nelec", |r| {
        format!("{{ A1 = {}, B2 = {} }}", r.next() % 9, r.next() % 3)
    });
    if r.coin() {
        put(r, &mut keys, "guess_basis", |r| {
            r.string(&["sto-3g", "6-31g"])
        });
    }
    if r.one_in(4) {
        put(r, &mut keys, "guess_projection", |r| {
            r.string(&["fock", "overlap", "fock", "nope"])
        });
    }
    // The COSX knobs are an error without `k_builder = "cosx"` (or
    // `jk = "rijcosx"`), so they mostly come together.
    if cosx || r.one_in(8) {
        if cosx {
            keys.push(("k_builder", "\"cosx\"".into()));
        } else {
            keys.push(("k_builder", r.string(&["direct", "link"])));
        }
        put(r, &mut keys, "cosx_grid", |r| {
            let angular = r.pick(&[110, 194, 302, 195]);
            if r.coin() {
                format!("{{ radial = 35, angular = {angular}, prune = \"sgx\" }}")
            } else {
                format!("{{ radial = 35, angular = {angular} }}")
            }
        });
        put(r, &mut keys, "cosx_final_pass", |r| r.coin().to_string());
        if r.one_in(3) {
            put(r, &mut keys, "cosx_final_grid", |_| {
                "{ radial = 50, angular = 302 }".into()
            });
        }
        put(r, &mut keys, "cosx_grid_schedule", |r| r.coin().to_string());
        put(r, &mut keys, "cosx_overlap_fit", |r| r.coin().to_string());
        put(r, &mut keys, "cosx_backend", |r| {
            r.string(&["md3c1e", "cosx-a", "md3c1e", "nope"])
        });
        put(r, &mut keys, "cosx_screen_thresh", |r| {
            r.pick(&["0.0", "1e-7", "1e-9", "-1.0"]).into()
        });
        put(r, &mut keys, "cosx_half_transform", |r| {
            r.string(&["sparse", "dense", "nope"])
        });
        if r.one_in(3) {
            put(r, &mut keys, "cosx_fp64_multiplier", |r| {
                r.pick(&["0.0", "1e5"]).into()
            });
        }
    } else if r.coin() {
        keys.push(("k_builder", r.string(&["direct", "link"])));
    }
    let mut text = String::from("[scf]\n");
    for (k, v) in keys {
        text.push_str(&format!("{k} = {v}\n"));
    }
    if r.one_in(3) {
        text.push_str(&format!("[memory]\nbudget_gb = {}\n", r.next() % 8 + 1));
    }
    if r.one_in(4) {
        text.push_str("[pcm]\nsolvent = \"water\"\n");
    }
    text
}

/// `[scf] k_builder` is parsed by the lowering, as its last fallible
/// step, with the text the solver refused an unknown spelling with; any
/// key the lowering resolves earlier reports first, and the load-time
/// COSX-knob check still quotes the spelling as written.
#[test]
fn unknown_k_builder_is_the_lowerings_last_error() {
    for kb in ["Link", "COSX", "Direct", "", " cosx", "bogus"] {
        let unknown = format!(
            "{INPUT}: [scf] k_builder: unknown k_builder '{kb}': valid options are 'direct', \
             'link', 'cosx'"
        );
        let alone = parse(&header("rhf", &format!("[scf]\nk_builder = {kb:?}\n")));
        for task in TASKS {
            let e = new_lowering(&alone, task, false, None)
                .unwrap()
                .unwrap_err();
            assert_eq!(e.to_string(), unknown, "{kb:?} {task}");
        }
        assert_eq!(old_first_error(&alone, false, None), Some(unknown.clone()));
        let earlier = parse(&header(
            "rhf",
            &format!("[scf]\nk_builder = {kb:?}\ndiis = \"nope\"\n"),
        ));
        let e = new_lowering(&earlier, "energy", false, None)
            .unwrap()
            .unwrap_err()
            .to_string();
        assert!(e.starts_with("[scf] diis: "), "{kb:?}: {e}");
        let knob = parse(&header(
            "rhf",
            &format!("[scf]\nk_builder = {kb:?}\ncosx_overlap_fit = false\n"),
        ));
        let e = new_lowering(&knob, "energy", false, None)
            .unwrap()
            .unwrap_err()
            .to_string();
        assert!(
            e.ends_with(&format!(
                "but k_builder = Some({kb:?}); they are only read with k_builder = \"cosx\""
            )),
            "{kb:?}: {e}"
        );
        assert!(!knob.scf.k_builder_is_cosx());
    }
    for kind in ferric_scf::options::KBuilderKind::ALL {
        let cfg = parse(&header(
            "rhf",
            &format!("[scf]\nk_builder = \"{}\"\n", kind.as_str()),
        ));
        let c = new_lowering(&cfg, "energy", false, None).unwrap().unwrap();
        assert_eq!(c.k_builder, Some(kind));
        assert_eq!(
            cfg.scf.k_builder_is_cosx(),
            kind == ferric_scf::options::KBuilderKind::Cosx
        );
    }
}

/// Seeded random `[scf]` tables across kinds, tasks and router states:
/// wherever the new lowering accepts the config, it equals the old
/// literal. A table with a bad value compares only the error text, and how
/// many are bad shifts with every new key, so the test draws at least
/// `CASES` tables and goes on until `COMPARED` configs were compared.
#[test]
fn random_scf_tables_match_old_literal() {
    const CASES: usize = 192;
    const COMPARED: usize = 384;
    let mut r = Rng(0x5eed_0c11_0007);
    let (mut ok, mut case) = (0, 0);
    // The stability limits of the compared tables.
    let mut limits = [(); 2].map(|()| std::collections::BTreeSet::new());
    while case < CASES || ok < COMPARED {
        assert!(
            case < 2 * CASES,
            "only {ok} combinations compared in {case} tables"
        );
        let (kind, extra) = r.pick(KINDS);
        let text = header(kind, &format!("{extra}{}", random_toml(&mut r)));
        let compared = check_all(&text, &format!("case {case}"));
        if compared > 0 {
            let scf = parse(&text).scf;
            limits[0].extend(scf.stability_max_iter);
            limits[1].extend(scf.stability_max_subspace);
        }
        ok += compared;
        case += 1;
    }
    eprintln!("{ok} combinations compared in {case} tables, limits {limits:?}");
    for (key, values) in ["stability_max_iter", "stability_max_subspace"]
        .iter()
        .zip(&limits)
    {
        assert!(values.len() > 5, "{key} hardly varied: {values:?}");
    }
}
