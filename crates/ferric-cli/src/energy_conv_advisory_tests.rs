use super::{energy_conv_advisory, load_config, Config, Molecule, RhfConfig};

/// The advisory reads `FERRIC_SCF_INCREMENTAL` (the closed-shell incremental
/// Fock switch); pin it for the duration of a test.
static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

const ALKANE20: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../testdata/molecules/alkane_20.xyz"
);

fn load(kind: &str, scf: &str) -> Config {
    let dir = std::env::temp_dir().join(format!(
        "ferric_advisory_{}_{}",
        std::process::id(),
        kind.replace('-', "_")
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(format!("{}.toml", scf.len()));
    let toml = format!(
        "[molecule]\nxyz = \"{ALKANE20}\"\n[basis]\nname = \"sto-3g\"\n\
         [method]\nkind = \"{kind}\"\n[scf]\n{scf}\n"
    );
    std::fs::write(&path, toml).unwrap();
    load_config(path.to_str().unwrap()).expect("config parses")
}

/// With `FERRIC_SCF_INCREMENTAL` unset (the default gate).
fn advise(kind: &str, scf: &str, rhf: RhfConfig) -> Option<String> {
    advise_with(kind, scf, rhf, None)
}

/// With the incremental Fock forced on: by default a tight `energy_conv`
/// (below `1e4 * integral_thresh`, issue #415) turns it off, which removes
/// the screening noise the advisory is about.
fn advise_incremental(kind: &str, scf: &str, rhf: RhfConfig) -> Option<String> {
    advise_with(kind, scf, rhf, Some("1"))
}

fn advise_with(kind: &str, scf: &str, rhf: RhfConfig, incremental: Option<&str>) -> Option<String> {
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    match incremental {
        // SAFETY: one test per process under nextest, which is how CI runs them.
        Some(v) => unsafe { std::env::set_var("FERRIC_SCF_INCREMENTAL", v) },
        // SAFETY: one test per process under nextest, which is how CI runs them.
        None => unsafe { std::env::remove_var("FERRIC_SCF_INCREMENTAL") },
    }
    let cfg = load(kind, scf);
    let mol = Molecule::load_xyz(ALKANE20).unwrap();
    let out = energy_conv_advisory(&cfg, kind, &mol, 142, &rhf);
    // SAFETY: one test per process under nextest, which is how CI runs them.
    unsafe { std::env::remove_var("FERRIC_SCF_INCREMENTAL") };
    out
}

fn rhf(ec: f64, thresh: f64) -> RhfConfig {
    let mut c = RhfConfig::default().with_energy_conv(ec);
    c.integral_thresh = thresh;
    c
}

/// Reporter class: a written 1e-10 on alkane C20/STO-3G (142 functions, exact J/K).
#[test]
fn a_written_tight_energy_conv_warns() {
    let t = advise_incremental("rhf", "energy_conv = 1e-10", rhf(1e-10, 1e-12)).expect("fires");
    assert!(t.contains("energy_conv 1.0e-10"), "{t}");
    assert!(t.contains("142 basis functions"), "{t}");
    // With the default gate 1e-10 turns the incremental Fock off, leaving only
    // the rounding floor (~1e-12 Ha): reachable, so no advice.
    assert!(advise("rhf", "energy_conv = 1e-10", rhf(1e-10, 1e-12)).is_none());
}

/// The same effective tolerance, NOT written: no advice (the CLI default is
/// not the user's choice), even with a loosened integral_thresh that puts the
/// 1e-3 default below the floor.
#[test]
fn the_default_energy_conv_never_warns_even_with_a_loosened_integral_thresh() {
    let loose = rhf(1e-3, 1e-3); // floor ~ 0.022 * 1e-3 * 142^2 ~ 0.4, far above 1e-3
    assert!(advise_incremental("rhf", "integral_thresh = 1e-3", loose.clone()).is_none());
    // ... and the same configuration with energy_conv WRITTEN does warn,
    // so the gate (not the model) is what stayed quiet above.
    assert!(
        advise_incremental("rhf", "integral_thresh = 1e-3\nenergy_conv = 1e-3", loose).is_some()
    );
}

#[test]
fn written_ordinary_values_do_not_warn() {
    for ec in ["1e-6", "1e-8"] {
        let v: f64 = ec.parse().unwrap();
        assert!(advise("rhf", &format!("energy_conv = {ec}"), rhf(v, 1e-12)).is_none());
    }
}

/// The double-hybrid arms force a functional plus RI-JK; `rhf_config` is built
/// before the arm and describes plain HF, so the advisory must stay silent.
#[test]
fn double_hybrid_kinds_are_skipped() {
    for kind in ["wb97x-l-v", "b2plyp", "dsd-pbep86"] {
        assert!(
            advise(kind, "energy_conv = 1e-10", rhf(1e-10, 1e-12)).is_none(),
            "{kind}"
        );
    }
}
