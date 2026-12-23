//! `mp3`, `linlccd` and `rpax` on an open-shell molecule (a UHF reference),
//! through the real `ferric-cli` binary.
//!
//! The numbers are held to independent references one level down:
//! open-shell MP3 to PySCF in `crates/ferric-mp2/tests/u_mp3.rs`, open-shell
//! LinLCCD (`hh` and `drivers-only`) to PySCF and a numpy solver in
//! `crates/ferric-cc/tests/validation_linlccd.rs`, and open-shell RPAx to the
//! dense spin-orbital brute force in `exchange_variants.rs`
//! (`unrestricted_matches_brute_force_spin_orbitals`) plus PySCF's dRPA and
//! the U-RI-MP2 second order in `ferric-rpa/tests/rpa_exchange_variants.rs`.
//! What the CLI can get wrong, and these tests pin, is the wiring: that the
//! open-shell kernel is the one called, which `[mp2]` key reaches which config
//! field, which number is logged as the total, and that what has no reference
//! or no route is refused by name.
//!
//! ```text
//! OPENBLAS_NUM_THREADS=1 cargo test -p ferric-cli --release --test open_shell_mp3_linlccd_rpax
//! ```
//!
//! OH radical (doublet), and NH2 for RPAx, STO-3G, `cc-pvdz-ri`. Both sides solve the same
//! exact-integral UHF (`[scf] df_guess = false`, `density_conv = 1e-10`), so
//! what is left between them is reduction-order round-off, far under the 1e-9
//! bar. The knobs a mis-wiring would drop move the answer by far more than the
//! bar, and the tests assert that where it is not obvious: hh differs from
//! drivers-only by more than 1e-6 Ha.
//!
//! # MUTATIONS
//!
//! * `run_u_linlccd` ignoring `[mp2] linlccd_variant` (always `Hh`): the
//!   drivers-only case of `linlccd_matches_the_library` fails.
//! * `run_rpax` running the closed-shell channels on the UHF result: the run
//!   fails on the restricted accessor, and `rpax_matches_the_library` with it.
//! * `u_mp3_on` without `require_converged_uhf`: the KS-tagged and ROHF
//!   references of `the_entries_refuse_what_they_do_not_cover` run.

use std::path::{Path, PathBuf};
use std::process::Command;

use ferric_cc::linlccd::LadderVariant;
use ferric_cc::CcConfig;
use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_mp2::u_mp3::{u_mp3, UMp3Config, UMp3Eri};
use ferric_scf::result::Spin;
use ferric_scf::rhf::RhfConfig;
use ferric_scf::PreparedSystem;
use serde_json::Value;

#[path = "support/cli_bin.rs"]
mod cli_bin;
use cli_bin::ferric_cli_bin;

const TOL: f64 = 1e-9;
const OH: &str = "testdata/molecules/oh.xyz";
const NH2: &str = "testdata/molecules/nh2.xyz";
const SCF: &str = "[scf]\nmax_iter = 200\ndensity_conv = 1e-10\ndf_guess = false\n";

/// See `ccsd_dispatch.rs`: resolved at RUN time for `cargo nextest archive`.
fn workspace_root() -> PathBuf {
    let looks_like_root = |p: &Path| {
        p.join("Cargo.toml").is_file() && p.join("examples").is_dir() && p.join("testdata").is_dir()
    };
    if let Ok(cwd) = std::env::current_dir() {
        let mut here: Option<&Path> = Some(cwd.as_path());
        while let Some(p) = here {
            if looks_like_root(p) {
                return p.to_path_buf();
            }
            here = p.parent();
        }
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("ferric-cli manifest dir should be workspace_root/crates/ferric-cli")
        .to_path_buf()
}

struct Run {
    ok: bool,
    stdout: String,
    stderr: String,
    log: Vec<Value>,
}

impl Run {
    /// The `result` record of the run log.
    fn result(&self) -> &Value {
        self.log
            .iter()
            .find(|v| v["record"] == "result")
            .unwrap_or_else(|| panic!("no result record:\n{}\n{}", self.stdout, self.stderr))
    }

    fn e(&self, key: &str) -> f64 {
        self.result()["components"][key]
            .as_f64()
            .unwrap_or_else(|| panic!("no number {key:?} in {}", self.result()))
    }

    fn total(&self) -> f64 {
        self.result()["total"].as_f64().expect("total")
    }
}

/// OH doublet, STO-3G, `kind` with `[mp2]` = `mp2` and `task`.
fn run_cli(tag: &str, kind: &str, task: &str, mp2: &str, extra: &str) -> Run {
    run_cli_on(OH, tag, kind, task, mp2, extra)
}

/// [`run_cli`] on the doublet of the file `xyz`.
fn run_cli_on(xyz: &str, tag: &str, kind: &str, task: &str, mp2: &str, extra: &str) -> Run {
    let root = workspace_root();
    let toml_path = root.join("target").join(format!("u_mlr_{tag}.toml"));
    let log_path = root.join("target").join(format!("u_mlr_{tag}.jsonl"));
    let _ = std::fs::remove_file(&log_path);
    let body = format!(
        "[molecule]\nxyz = \"{xyz}\"\nmultiplicity = 2\n\n[basis]\nname = \"sto-3g\"\n\n\
         [method]\nkind = \"{kind}\"\ntask = \"{task}\"\n\n{SCF}\n\
         [mp2]\nauxbasis = \"cc-pvdz-ri\"\n{mp2}\n{extra}"
    );
    std::fs::write(&toml_path, body).expect("write temp toml");
    let out = Command::new(ferric_cli_bin())
        .arg(&toml_path)
        .arg("--json")
        .arg(&log_path)
        .current_dir(&root)
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("RAYON_NUM_THREADS", "2")
        .output()
        .expect("failed to run ferric-cli");
    let log = std::fs::read_to_string(&log_path)
        .unwrap_or_default()
        .lines()
        .filter_map(|l| serde_json::from_str(l).ok())
        .collect();
    Run {
        ok: out.status.success(),
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        log,
    }
}

fn run_ok(tag: &str, kind: &str, mp2: &str) -> Run {
    run_ok_on(OH, tag, kind, mp2)
}

/// [`run_ok`] on the doublet of the file `xyz`.
fn run_ok_on(xyz: &str, tag: &str, kind: &str, mp2: &str) -> Run {
    let r = run_cli_on(xyz, tag, kind, "energy", mp2, "");
    assert!(
        r.ok,
        "{kind} must run.\nstdout:\n{}\nstderr:\n{}",
        r.stdout, r.stderr
    );
    assert_eq!(r.result()["kind"], kind);
    assert_eq!(r.result()["components"]["reference"], "UHF", "{kind}");
    r
}

/// The library side: OH doublet, STO-3G, the exact-integral UHF with the
/// CLI's SCF settings above.
fn library_uhf() -> (PreparedSystem, ferric_scf::result::ScfResult) {
    library_uhf_on(OH)
}

/// [`library_uhf`] on the doublet of the file `xyz`.
fn library_uhf_on(xyz: &str) -> (PreparedSystem, ferric_scf::result::ScfResult) {
    let mol = Molecule::load_xyz_with_charge(workspace_root().join(xyz).to_str().unwrap(), 0, 2)
        .expect("load the doublet");
    let sys = PreparedSystem::new(mol, &basis::bundled("sto-3g").unwrap()).expect("prepare");
    let uhf = sys
        .solve_uhf(
            &RhfConfig::default()
                .with_max_iter(200)
                .with_density_conv(1e-10),
        )
        .expect("library UHF");
    assert!(uhf.converged && uhf.spin == Spin::Unrestricted);
    (sys, uhf)
}

fn close(cli: f64, lib: f64, what: &str) {
    assert!(
        (cli - lib).abs() < TOL,
        "{what}: CLI {cli:.12} vs library {lib:.12} (|diff| {:.3e} >= {TOL:.0e})",
        (cli - lib).abs()
    );
}

/// `kind = "mp3"` == `ferric_mp2::u_mp3::u_mp3` (RI), MP2 and MP3 orders each.
#[test]
fn mp3_matches_the_library() {
    let cli = run_ok("mp3", "mp3", "");
    assert!(cli.stdout.contains("U-MP3/"), "{}", cli.stdout);
    let (sys, uhf) = library_uhf();
    let aux = sys
        .prepare_aux(&basis::bundled("cc-pvdz-ri").unwrap())
        .unwrap();
    let r = u_mp3(
        sys.mol(),
        sys.basis(),
        sys.op(),
        &uhf,
        UMp3Eri::Ri { aux: aux.basis() },
        &UMp3Config::default(),
    )
    .expect("library u_mp3");
    close(cli.e("e_mp2"), r.e2.total(), "MP2 order");
    close(cli.e("e_mp3"), r.e3.total(), "MP3 order");
    close(cli.e("e_corr"), r.e_corr(), "MP3 correlation");
    close(cli.total(), r.e_total, "MP3 total");
    // The MP3 step is a real third-order correction, not zero or the MP2 term.
    assert!(r.e3.total().abs() > 1e-6, "{}", r.e3.total());
}

/// `kind = "linlccd"` == `ferric_cc::linlccd_u::u_linlccd_blocks`, for `hh`
/// (the default) and `drivers-only`; drivers-only IS the RI-MP2 second order
/// of `u_mp3`, so the variant key demonstrably reaches the solver.
#[test]
fn linlccd_matches_the_library() {
    let (sys, uhf) = library_uhf();
    let aux = sys
        .prepare_aux(&basis::bundled("cc-pvdz-ri").unwrap())
        .unwrap();
    let lib = |v| {
        ferric_cc::linlccd_u::u_linlccd_blocks(
            sys.mol(),
            sys.basis(),
            aux.basis(),
            sys.op(),
            &uhf,
            &CcConfig::default(),
            v,
        )
        .expect("library u_linlccd")
        .correlation_energy
    };
    let hh_cli = run_ok("linlccd_hh", "linlccd", "");
    assert!(
        hh_cli.stdout.contains("U-LinLCCD(hh)/"),
        "{}",
        hh_cli.stdout
    );
    let hh = lib(LadderVariant::Hh);
    close(hh_cli.e("e_corr"), hh, "LinLCCD(hh) correlation");
    close(hh_cli.total(), uhf.energy + hh, "LinLCCD(hh) total");

    let drv_cli = run_ok(
        "linlccd_drv",
        "linlccd",
        "linlccd_variant = \"drivers-only\"\n",
    );
    let drv = lib(LadderVariant::DriversOnly);
    close(
        drv_cli.e("e_corr"),
        drv,
        "LinLCCD(drivers-only) correlation",
    );
    assert!(
        (hh - drv).abs() > 1e-6,
        "hh {hh} and drivers-only {drv} must differ"
    );
    let mp3 = u_mp3(
        sys.mol(),
        sys.basis(),
        sys.op(),
        &uhf,
        UMp3Eri::Ri { aux: aux.basis() },
        &UMp3Config::default(),
    )
    .expect("library u_mp3");
    close(drv, mp3.e2.total(), "drivers-only vs U-RI-MP2 second order");
}

/// `kind = "rpax"` == `ferric_rpa::run_rpax` on the UHF reference; its second
/// order is the U-RI-MP2 energy of the same integrals. Both molecules have the
/// spin rotation as a zero mode of `A - B` and `A + B` in the spin-flip
/// channel. OH (2Pi) has one more in the spin-conserving channel: its pi hole
/// turns from px to py at no cost, and STO-3G has no function that would lift
/// that in `A - B`. The fitting basis puts it at -2.4e-5 Eh (exact integrals:
/// 0), which is not an instability.
#[test]
fn rpax_matches_the_library() {
    for (tag, xyz) in [("rpax_oh", OH), ("rpax_nh2", NH2)] {
        let cli = run_ok_on(xyz, tag, "rpax", "");
        assert!(
            cli.stdout.contains("UHF energy")
                && cli
                    .stdout
                    .contains("1/2 [E_pl(spin-conserving) + E_pl(spin-flip)]"),
            "{}",
            cli.stdout
        );
        let (sys, uhf) = library_uhf_on(xyz);
        let aux = sys
            .prepare_aux(&basis::bundled("cc-pvdz-ri").unwrap())
            .unwrap();
        let r = ferric_rpa::run_rpax(
            sys.mol(),
            sys.basis(),
            ferric_rpa::RingIntegrals::Ri(aux.basis()),
            sys.op(),
            &uhf,
            0,
            None,
        )
        .expect("library run_rpax");
        let e = r.energy().expect("stable channels");
        close(cli.e("e_corr"), e, "RPAx correlation");
        close(cli.total(), uhf.energy + e, "RPAx total");
        close(cli.e("second_order"), r.second_order, "RPAx second order");
        let mp3 = u_mp3(
            sys.mol(),
            sys.basis(),
            sys.op(),
            &uhf,
            UMp3Eri::Ri { aux: aux.basis() },
            &UMp3Config::default(),
        )
        .expect("library u_mp3");
        close(
            r.second_order,
            mp3.e2.total(),
            "RPAx second order vs U-RI-MP2",
        );
        let zeros = |c: &Value| {
            (
                c["zero_modes_a_minus_b"].as_u64().unwrap(),
                c["zero_modes_a_plus_b"].as_u64().unwrap(),
            )
        };
        let logged = &cli.result()["components"]["channels"];
        let pi_hole = u64::from(xyz == OH);
        assert_eq!(zeros(&logged[0]), (pi_hole, pi_hole), "{tag}: {logged}");
        assert_eq!(zeros(&logged[1]), (1, 1), "{tag}: {logged}");
        assert!(cli.stdout.contains("zero mode(s)"), "{}", cli.stdout);
    }
}

/// OH at 1.6 Angstrom: the UHF the default guess reaches is a saddle point, with
/// eigenvalues of `A + B` near -0.22 Eh. Its pi-hole zero mode is still there,
/// and must not carry the run past the instability.
#[test]
fn rpax_refuses_an_unstable_reference() {
    let xyz = "target/u_mlr_oh_stretched.xyz";
    std::fs::write(
        workspace_root().join(xyz),
        "2\nstretched OH\nO 0 0 0\nH 0 0 1.6\n",
    )
    .expect("write the stretched OH");
    let r = run_cli_on(xyz, "rpax_unstable", "rpax", "energy", "", "");
    assert!(!r.ok, "an unstable channel gave an energy:\n{}", r.stdout);
    for channel in ["spin-conserving-exchange", "spin-flip-exchange"] {
        let part = format!("{channel} channel unstable: min eig(A-B) = ");
        assert!(r.stderr.contains(&part), "no {part:?} in:\n{}", r.stderr);
    }
}

/// Unknown keys are rejected, the gradient tasks are refused, and the
/// open-shell LinLCCD refuses the variant and routes that have no independent
/// reference or no open-shell solver.
#[test]
fn refusals_are_named() {
    let unknown = run_cli("unk_mp3", "mp3", "energy", "bogus_key = 1\n", "");
    assert!(!unknown.ok && unknown.stderr.contains("bogus_key"));
    for kind in ["mp3", "linlccd", "rpax"] {
        let r = run_cli(
            &format!("sec_{kind}"),
            kind,
            "energy",
            "",
            "[bogus]\nx = 1\n",
        );
        assert!(!r.ok && r.stderr.contains("bogus"), "{kind}: {}", r.stderr);
        for task in ["optimize", "frequencies"] {
            let r = run_cli(&format!("task_{kind}_{task}"), kind, task, "", "");
            assert!(!r.ok, "{kind}/{task} must be refused");
            assert!(
                r.stderr.contains("multiplicity = 2") && r.stderr.contains("energy"),
                "{kind}/{task}: {}",
                r.stderr
            );
        }
    }
    for (tag, mp2, extra, want) in [
        ("full", "linlccd_variant = \"full\"\n", "", "full"),
        ("exact", "linlccd_integrals = \"exact\"\n", "", "exact"),
        (
            "local",
            "",
            "[local]\nscheme = \"amplitude-threshold\"\neps = 1e-4\n",
            "closed-shell only",
        ),
    ] {
        let r = run_cli(&format!("lin_{tag}"), "linlccd", "energy", mp2, extra);
        assert!(!r.ok, "linlccd {tag} must be refused:\n{}", r.stdout);
        assert!(r.stderr.contains(want), "{tag}: {}", r.stderr);
    }
}

/// The library entries the CLI and Python call refuse every reference their
/// equations do not cover, naming the method: a Kohn-Sham result, raw and
/// semicanonicalized ROHF orbitals, a restricted result and an unconverged SCF.
#[test]
fn the_entries_refuse_what_they_do_not_cover() {
    let (sys, uhf) = library_uhf();
    let aux = sys
        .prepare_aux(&basis::bundled("cc-pvdz-ri").unwrap())
        .unwrap();
    let rohf = sys
        .solve_rohf(
            &RhfConfig::default()
                .with_max_iter(200)
                .with_density_conv(1e-10),
        )
        .expect("library ROHF");
    let semi = ferric_scf::semicanonical::unrestricted_reference(sys.mol(), &rohf)
        .expect("semicanonical view")
        .into_owned();
    let mut ks = uhf.clone();
    ks.xc = Some("PBE".into());
    let mut unconverged = uhf.clone();
    unconverged.converged = false;
    let cc = CcConfig::default();
    let mp3 = UMp3Config::default();
    let op = sys.op();
    for (what, scf) in [
        ("Kohn-Sham", &ks),
        ("raw ROHF", &rohf),
        ("semicanonical ROHF", &semi),
        ("unconverged", &unconverged),
    ] {
        let errs = [
            ferric_mp2::u_mp3::u_mp3_on(&aux, scf, &mp3).map(drop),
            ferric_cc::linlccd_u::u_linlccd_on(&aux, scf, &cc, LadderVariant::Hh).map(drop),
            ferric_rpa::rpax_on_uhf(&aux, op, scf, 0, None).map(drop),
        ];
        for (i, e) in errs.into_iter().enumerate() {
            assert!(e.is_err(), "{what}: entry {i} accepted the reference");
        }
    }
    // A restricted result belongs to the closed-shell route.
    let mut restricted = uhf.clone();
    restricted.spin = Spin::Restricted;
    assert!(ferric_mp2::u_mp3::u_mp3_on(&aux, &restricted, &mp3).is_err());
    // The variant without an independent open-shell reference.
    let e = ferric_cc::linlccd_u::u_linlccd_on(&aux, &uhf, &cc, LadderVariant::Full)
        .map(drop)
        .unwrap_err()
        .to_string();
    assert!(e.contains("full") && e.contains("reference"), "{e}");
}
