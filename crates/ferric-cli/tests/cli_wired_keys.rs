//! TOML keys that wire library capabilities which used to be reachable only
//! from Python into the CLI. Each test runs a tiny input through the real
//! `ferric-cli` binary and holds the printed number to the SAME library call
//! the Python binding makes (or checks that a refusal fires with the right
//! message). Every numerical test also carries a negative control: the key
//! must CHANGE the answer, or "the CLI matches the library" would be true of
//! a key that is silently ignored (both sides would equal the default run).
//!
//! Tolerance: the CLI prints 10 decimals, so agreement is asserted at 1e-8
//! Ha, with SCF thresholds tight enough (density 1e-9) that the converged
//! energies of two slightly different SCF paths (the CLI's ladder rung 0 vs a
//! bare `solve_rhf`, a DF-guess pre-stage vs none) agree far below that.
//!
//! The terf/terfc tests need the interpolation tables: the committed
//! `terf-tables/`, or those of `FERRIC_TERF_TABLE_DIR`. They fail without them.

use std::path::{Path, PathBuf};
use std::process::Command;

use ferric_core::basis;
use ferric_core::external_potential::{ExternalPotential, SmearedCharge};
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::{SchwarzBounds, ScreeningKind};
use ferric_scf::ScfResult;
use ferric_testkit::paths::use_terf_tables;

#[path = "support/cli_bin.rs"]
mod cli_bin;
use cli_bin::ferric_cli_bin;

/// Workspace root at RUN time (same helper as `r0_sweep.rs`).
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

/// Run the CLI on `body` (written under `target/`, one file per `tag` so
/// parallel tests never share a file).
fn run_toml(tag: &str, body: &str) -> std::process::Output {
    run_toml_env(tag, body, &[])
}

/// [`run_toml`] with extra environment variables.
fn run_toml_env(tag: &str, body: &str, env: &[(&str, &str)]) -> std::process::Output {
    let root = workspace_root();
    let dir = root.join("target");
    // Absent under a custom CARGO_TARGET_DIR or a nextest archive.
    std::fs::create_dir_all(&dir).expect("create target/ for the temp toml");
    let path = dir.join(format!("cli_wired_keys_{tag}.toml"));
    std::fs::write(&path, body).expect("write temp toml");
    Command::new(ferric_cli_bin())
        .arg(&path)
        .arg("--no-json")
        .current_dir(&root)
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("RAYON_NUM_THREADS", "2")
        .envs(env.iter().copied())
        .output()
        .expect("failed to run ferric-cli binary")
}

fn run_ok(tag: &str, body: &str) -> String {
    let out = run_toml(tag, body);
    assert!(
        out.status.success(),
        "{tag} must run.\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn assert_refused(tag: &str, body: &str, needles: &[&str]) {
    let out = run_toml(tag, body);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        !out.status.success(),
        "{tag} must be REFUSED, but the run succeeded.\nstdout: {}\nstderr: {err}",
        String::from_utf8_lossy(&out.stdout)
    );
    for n in needles {
        assert!(
            err.contains(n),
            "{tag}: error must mention {n:?}, got: {err}"
        );
    }
}

/// The number after the first `=` or `:` on the first stdout line whose
/// trimmed text starts with `label`.
fn value(stdout: &str, label: &str) -> f64 {
    stdout
        .lines()
        .map(str::trim)
        .find(|l| l.starts_with(label))
        .and_then(|l| {
            let rest = &l[label.len()..];
            let rest = rest.trim_start_matches([' ', '=', ':']);
            rest.split_whitespace().next()
        })
        .and_then(|v| v.parse().ok())
        .unwrap_or_else(|| panic!("no {label:?} line in stdout:\n{stdout}"))
}

/// Molecule + basis + method header, then `extra` verbatim.
fn body(xyz: &str, mult: usize, basis: &str, kind: &str, extra: &str) -> String {
    format!(
        "[molecule]\nxyz = \"testdata/molecules/{xyz}\"\nmultiplicity = {mult}\n\n\
         [basis]\nname = \"{basis}\"\n\n\
         [method]\nkind = \"{kind}\"\ntask = \"energy\"\n\n{extra}"
    )
}

/// Tight SCF thresholds shared by every energy comparison below.
const TIGHT: &str = "[scf]\ndensity_conv = 1e-9\nenergy_conv = 1e-10\nmax_iter = 200\n";

/// The library side: the molecule, basis and bounds exactly as `run()` builds
/// them (ECP applied, CSB/Schwarz resolved from the default screening kind).
struct Lib {
    mol: Molecule,
    prep: PreparedBasis,
    bounds: SchwarzBounds,
    ctx: ParallelContext,
}

fn lib(xyz: &str, mult: usize, basis_name: &str) -> Lib {
    let path = workspace_root().join("testdata/molecules").join(xyz);
    let mut mol = Molecule::load_xyz_with_charge(path.to_str().unwrap(), 0, mult).unwrap();
    let bs = basis::bundled(basis_name).unwrap();
    mol.apply_ecp(&bs);
    let prep = PreparedBasis::new(&mol, &bs).unwrap();
    let bounds =
        SchwarzBounds::compute_for_screening(Operator::coulomb(), &prep, ScreeningKind::default())
            .unwrap();
    Lib {
        mol,
        prep,
        bounds,
        ctx: ParallelContext::default(),
    }
}

/// `RhfConfig::default()` with the thresholds of [`TIGHT`].
fn tight() -> RhfConfig {
    RhfConfig::default()
        .with_max_iter(200)
        .with_density_conv(1e-9)
        .with_energy_conv(1e-10)
}

fn rhf(l: &Lib, cfg: &RhfConfig) -> ScfResult {
    let r = solve_rhf(&l.ctx, &l.mol, &l.prep, Operator::coulomb(), &l.bounds, cfg).unwrap();
    assert!(r.converged, "library reference SCF did not converge");
    r
}

fn assert_close(what: &str, cli: f64, lib: f64, tol: f64) {
    assert!(
        (cli - lib).abs() < tol,
        "{what}: CLI {cli:.10} vs library {lib:.10} (|d| = {:.2e} > {tol:.0e})",
        (cli - lib).abs()
    );
}

// ─── [pcm] ──────────────────────────────────────────────────────────────────

/// `[pcm] solvent = "water"` on `rhf` is `solve_rhf` with
/// `PcmConfig::for_solvent("water")` (what the Python `run_rhf(solvent=
/// "water")` builds), and `epsilon = 78.4` is the same run. Negative control:
/// the vacuum energy differs by the solvation energy (~6 mHa here).
#[test]
fn pcm_rhf_matches_the_library_and_solvates() {
    let l = lib("water.xyz", 1, "sto-3g");
    let e_lib = rhf(&l, &{
        let mut c = tight();
        c.pcm = Some(ferric_pcm::PcmConfig::for_solvent("water").unwrap());
        c
    })
    .energy;
    let by_name = run_ok(
        "pcm_name",
        &body(
            "water.xyz",
            1,
            "sto-3g",
            "rhf",
            &format!("{TIGHT}[pcm]\nsolvent = \"water\"\n"),
        ),
    );
    let by_eps = run_ok(
        "pcm_eps",
        &body(
            "water.xyz",
            1,
            "sto-3g",
            "rhf",
            &format!("{TIGHT}[pcm]\nepsilon = 78.4\n"),
        ),
    );
    let vac = run_ok("pcm_vacuum", &body("water.xyz", 1, "sto-3g", "rhf", TIGHT));
    let (e_name, e_eps, e_vac) = (
        value(&by_name, "energy "),
        value(&by_eps, "energy "),
        value(&vac, "energy "),
    );
    assert_close("[pcm] solvent = water", e_name, e_lib, 1e-8);
    assert_close("[pcm] epsilon = 78.4", e_eps, e_lib, 1e-8);
    assert!(
        e_vac - e_name > 1e-3,
        "PCM must stabilise water: vacuum {e_vac:.10}, solvated {e_name:.10}"
    );
}

/// `uhf` honours `[pcm]` too (the reaction field is folded in by the shared
/// SCF driver): on the closed-shell water singlet UHF must reproduce the
/// solvated RHF energy of the library.
#[test]
fn pcm_uhf_on_a_singlet_matches_solvated_rhf() {
    let l = lib("water.xyz", 1, "sto-3g");
    let e_lib = rhf(&l, &{
        let mut c = tight();
        c.pcm = Some(ferric_pcm::PcmConfig::for_solvent("water").unwrap());
        c
    })
    .energy;
    let out = run_ok(
        "pcm_uhf",
        &body(
            "water.xyz",
            1,
            "sto-3g",
            "uhf",
            &format!("{TIGHT}[pcm]\nsolvent = \"water\"\n"),
        ),
    );
    assert_close("uhf + [pcm]", value(&out, "energy "), e_lib, 1e-8);
}

#[test]
fn pcm_is_refused_where_it_is_not_honoured() {
    let pcm = "[pcm]\nsolvent = \"water\"\n";
    assert_refused(
        "pcm_rimp2",
        &body("water.xyz", 1, "sto-3g", "rimp2", pcm),
        &["[pcm]", "rimp2"],
    );
    assert_refused(
        "pcm_freq",
        &body("water.xyz", 1, "sto-3g", "rhf", pcm)
            .replace("task = \"energy\"", "task = \"frequencies\""),
        &["[pcm]", "task = \"optimize\""],
    );
    assert_refused(
        "pcm_bad_name",
        &body(
            "water.xyz",
            1,
            "sto-3g",
            "rhf",
            "[pcm]\nsolvent = \"watr\"\n",
        ),
        &["not recognised"],
    );
}

/// `[cosmo]` on `tda`/`tddft` is refused before the SCF. The linear-response
/// matrices carry no solvent term, so the roots would be those of a solvated
/// reference under a gas-phase response.
#[test]
fn cosmo_is_refused_under_linear_response() {
    for kind in ["tda", "tddft"] {
        assert_refused(
            &format!("cosmo_{kind}"),
            &body("water.xyz", 1, "sto-3g", kind, "[cosmo]\nepsilon = 78.4\n"),
            &[
                "[cosmo] is not supported with method.kind",
                "no solvent response term",
            ],
        );
    }
}

/// `task = "optimize"` with `[pcm]` on `rhf` (water/STO-3G): the run
/// converges, and at the printed geometry the library's solvated analytic
/// gradient (`restricted_scf_gradient`, PCM term included) is below the
/// optimizer's `g_max_thresh`, while the same gradient WITHOUT the PCM term
/// is not (negative control: a run that ignored the PCM gradient would have
/// stopped elsewhere). The printed final energy is the library's solvated
/// SCF energy at that geometry.
#[test]
fn pcm_rhf_optimize_reaches_a_solvated_stationary_point() {
    let toml = body(
        "water.xyz",
        1,
        "sto-3g",
        "rhf",
        &format!("{TIGHT}[pcm]\nsolvent = \"water\"\n"),
    )
    .replace("task = \"energy\"", "task = \"optimize\"");
    let out = run_ok("pcm_optimize", &toml);
    assert!(out.contains("converged  = true"), "not converged:\n{out}");
    let e_cli = value(&out, "final E");

    let mut l = lib("water.xyz", 1, "sto-3g");
    let start = out
        .find("Final Optimized Geometry (Bohr):")
        .expect("geometry block");
    for (atom, line) in l.mol.atoms.iter_mut().zip(out[start..].lines().skip(1)) {
        let f: Vec<f64> = line
            .split_whitespace()
            .skip(2)
            .map(|t| t.parse().unwrap())
            .collect();
        (atom.x, atom.y, atom.zpos) = (f[0], f[1], f[2]);
    }
    let bs = basis::bundled("sto-3g").unwrap();
    l.prep = PreparedBasis::new(&l.mol, &bs).unwrap();
    l.bounds = SchwarzBounds::compute_for_screening(
        Operator::coulomb(),
        &l.prep,
        ScreeningKind::default(),
    )
    .unwrap();
    let pcm = ferric_pcm::PcmConfig::for_solvent("water").unwrap();
    let mut cfg = tight();
    cfg.pcm = Some(pcm.clone());
    let r = rhf(&l, &cfg);
    assert_close("optimize final E", e_cli, r.energy, 1e-8);
    let g = ferric_scf::gradient::restricted_scf_gradient(
        &l.mol,
        &l.prep,
        &bs,
        Operator::coulomb(),
        &l.bounds,
        &cfg,
        &r,
    )
    .unwrap();
    let g_pcm = ferric_pcm::pcm_gradient(&l.mol, &l.prep, r.density_total(), &pcm).unwrap();
    let gmax = |a: &ndarray::Array2<f64>| a.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    let g_vacuum_form = &g - &g_pcm;
    assert!(
        gmax(&g) < 4.5e-4,
        "solvated gradient at the optimum: {}",
        gmax(&g)
    );
    assert!(
        gmax(&g_vacuum_form) > 4.5e-4,
        "control: without the PCM term the gradient is {} (must not look converged)",
        gmax(&g_vacuum_form)
    );
}

// ─── [scf] stability_descent ────────────────────────────────────────────────

/// O2 triplet / STO-3G: the default UHF guess lands on a SADDLE (-147.63397);
/// the descent reaches the UHF minimum (-147.63530, see
/// `ferric-scf/tests/uhf_o2_sto3g.rs`). The CLI key must give the library's
/// `check_stability + scf_stability_descent` result (the Python
/// `run_uhf(stability_descent=True)` config), and must differ from the run
/// without it by the ~1.3 mHa saddle-to-minimum gap.
#[test]
fn stability_descent_reaches_the_library_uhf_minimum() {
    let l = lib("o2.xyz", 3, "sto-3g");
    let r = ferric_scf::uhf::solve_uhf(
        &l.ctx,
        &l.mol,
        &l.prep,
        &l.bounds,
        &tight().with_stability(ferric_scf::options::Stability::Descend),
    )
    .unwrap();
    assert!(r.converged);
    let with = run_ok(
        "sd_on",
        &body(
            "o2.xyz",
            3,
            "sto-3g",
            "uhf",
            &format!("{TIGHT}stability_descent = true\n"),
        ),
    );
    let without = run_ok("sd_off", &body("o2.xyz", 3, "sto-3g", "uhf", TIGHT));
    let (e_on, e_off) = (value(&with, "energy "), value(&without, "energy "));
    assert_close("uhf + stability_descent", e_on, r.energy, 1e-8);
    assert!(
        e_off - e_on > 1e-3,
        "the descent must lower the saddle: without {e_off:.10}, with {e_on:.10}"
    );
}

/// N2 at 1.60 Å / def2-SVP, RHF: the default SCF lands on the plain-DIIS
/// SADDLE (-108.48256, internal singlet lambda_min -0.0654); the RHF descent
/// reaches the stable minimum (-108.5016165203, PySCF-validated in
/// `ferric-scf/tests/validation_scf_ladder.rs`). The CLI key must give the
/// library's `check_stability + scf_stability_descent` result and differ from
/// the run without it by the ~19 mHa saddle-to-minimum gap.
#[test]
fn stability_descent_reaches_the_library_rhf_minimum() {
    let l = lib("validation/n2_r1.60.xyz", 1, "def2-svp");
    let r = solve_rhf(
        &l.ctx,
        &l.mol,
        &l.prep,
        Operator::coulomb(),
        &l.bounds,
        &tight().with_stability(ferric_scf::options::Stability::Descend),
    )
    .unwrap();
    assert!(r.converged);
    let with = run_ok(
        "sd_rhf_on",
        &body(
            "validation/n2_r1.60.xyz",
            1,
            "def2-svp",
            "rhf",
            &format!("{TIGHT}stability_descent = true\n"),
        ),
    );
    let without = run_ok(
        "sd_rhf_off",
        &body("validation/n2_r1.60.xyz", 1, "def2-svp", "rhf", TIGHT),
    );
    let (e_on, e_off) = (value(&with, "energy "), value(&without, "energy "));
    assert_close("rhf + stability_descent", e_on, r.energy, 1e-8);
    assert!(
        e_off - e_on > 1e-2,
        "the descent must leave the saddle: without {e_off:.10}, with {e_on:.10}"
    );
}

#[test]
fn stability_descent_is_refused_off_the_rhf_uhf_ksdft_route() {
    let sd = "[scf]\nstability_descent = true\n";
    assert_refused(
        "sd_rohf",
        &body("o2.xyz", 3, "sto-3g", "rohf", sd),
        &["stability_descent", "ROHF"],
    );
    assert_refused(
        "sd_rimp2",
        &body("water.xyz", 1, "sto-3g", "rimp2", sd),
        &["stability_descent", "\"rhf\", \"uhf\" and"],
    );
}

// ─── [dft] grid_radial / grid_angular ───────────────────────────────────────

/// `ksdft` PBE with a 99x302 grid is the library KS solve on
/// `AtomicGridConfig::production_sized(99, 302)` (the default scheme and cutoff
/// at that size, as the Python `grid_radial=99, grid_angular=302` grid), under
/// the CLI's default exact J/K. Negative control: the default 75x110
/// grid differs.
#[test]
fn dft_grid_keys_match_the_library_grid() {
    let l = lib("water.xyz", 1, "sto-3g");
    let jk = Some(ferric_scf::options::AuxBasis::Off);
    let e_lib = rhf(&l, &{
        let mut c = tight().with_xc("PBE").with_dft_grid(
            ferric_dft::grid::AtomicGridConfig::production_sized(99, 302),
        );
        c.df_j_aux = jk.clone();
        c.df_k_aux = jk;
        c
    })
    .energy;
    let custom = run_ok(
        "grid_custom",
        &body(
            "water.xyz",
            1,
            "sto-3g",
            "ksdft",
            &format!("{TIGHT}[dft]\nfunctional = \"PBE\"\ngrid_radial = 99\ngrid_angular = 302\n"),
        ),
    );
    let default = run_ok(
        "grid_default",
        &body(
            "water.xyz",
            1,
            "sto-3g",
            "ksdft",
            &format!("{TIGHT}[dft]\nfunctional = \"PBE\"\n"),
        ),
    );
    let (e_c, e_d) = (value(&custom, "energy "), value(&default, "energy "));
    assert_close("ksdft 99x302", e_c, e_lib, 1e-8);
    assert!(
        (e_c - e_d).abs() > 1e-8,
        "a 99x302 grid must change the energy vs 75x110: {e_c:.10} vs {e_d:.10}"
    );
}

#[test]
fn dft_grid_keys_are_refused_where_they_cannot_apply() {
    assert_refused(
        "grid_bad_angular",
        &body(
            "water.xyz",
            1,
            "sto-3g",
            "ksdft",
            "[dft]\nfunctional = \"PBE\"\ngrid_angular = 147\n",
        ),
        &["grid_angular", "Lebedev"],
    );
}

// ─── smeared [external_potential] charges ───────────────────────────────────

/// A `width` turns an `[[external_potential.point_charges]]` entry into a
/// Gaussian-smeared charge (Bohr): the CLI must equal `solve_rhf` with that
/// `SmearedCharge` (the Python `smeared_charges=[(q, x, y, z, width)]`).
/// Negative control: the same charge as a POINT gives a different energy.
#[test]
fn a_smeared_charge_matches_the_library() {
    let (q, x, y, z, w) = (-0.8, 0.0, 0.0, 3.5, 1.5);
    let l = lib("water.xyz", 1, "sto-3g");
    let e_lib = rhf(
        &l,
        &tight().with_external_potential(ExternalPotential {
            point_charges: Vec::new(),
            smeared_charges: vec![SmearedCharge {
                q,
                x,
                y,
                z,
                width: w,
            }],
            field: None,
        }),
    )
    .energy;
    let charge = |width: &str| {
        format!(
            "{TIGHT}[[external_potential.point_charges]]\nq = {q:?}\nx = {x:?}\ny = {y:?}\nz = {z:?}\n{width}"
        )
    };
    let smeared = run_ok(
        "smeared",
        &body(
            "water.xyz",
            1,
            "sto-3g",
            "rhf",
            &charge(&format!("width = {w:?}\n")),
        ),
    );
    let point = run_ok(
        "smeared_point",
        &body("water.xyz", 1, "sto-3g", "rhf", &charge("")),
    );
    let (e_s, e_p) = (value(&smeared, "energy "), value(&point, "energy "));
    assert_close("smeared charge", e_s, e_lib, 1e-8);
    assert!(
        (e_s - e_p).abs() > 1e-6,
        "smearing must change the energy vs a point charge: {e_s:.10} vs {e_p:.10}"
    );
    assert_refused(
        "smeared_zero_width",
        &body("water.xyz", 1, "sto-3g", "rhf", &charge("width = 0.0\n")),
        &["point_charges[0]", "width"],
    );
}

// ─── [mp2] oo_* ─────────────────────────────────────────────────────────────

/// Closed shell: the CLI's `oo_*` keys build the same `OoRiMp2Config` as the
/// Python `run_oo_rimp2(max_iter=, grad_conv=, level_shift=, diis_size=)`.
#[test]
fn oo_keys_match_the_library_closed_shell() {
    let l = lib("water.xyz", 1, "sto-3g");
    let r = rhf(&l, &tight());
    let aux = basis::bundled("cc-pvdz-ri").unwrap();
    let dfbs = PreparedBasis::new(&l.mol, &aux).unwrap();
    let oo_cfg = ferric_mp2::oo_rimp2::OoRiMp2Config {
        max_iter: 80,
        grad_conv: 1e-7,
        level_shift: 0.2,
        diis_size: 4,
        ..Default::default()
    };
    let o = ferric_mp2::oo_rimp2::oo_ri_mp2(
        &l.mol,
        &l.prep,
        &dfbs,
        Operator::coulomb(),
        &l.bounds,
        &r,
        &oo_cfg,
        None,
    )
    .unwrap();
    assert!(o.converged);
    let out = run_ok(
        "oo_closed",
        &body(
            "water.xyz",
            1,
            "sto-3g",
            "oo-rimp2",
            &format!(
                // `jk = "exact"`: the library side runs the four-centre reference,
                // and an omitted `[scf] jk` would take RI-JK.
                "{TIGHT}jk = \"exact\"\n[mp2]\noo_max_iter = 80\noo_grad_conv = 1e-7\n\
                 oo_level_shift = 0.2\noo_diis_size = 4\n"
            ),
        ),
    );
    assert_close("oo-rimp2 Total", value(&out, "Total"), o.total_energy, 1e-8);
}

/// Open shell on an RI-JK reference: `jk = "rijk"` runs the unrestricted
/// OO-RI-MP2 on the reference's fit, the library `u_oo_ri_mp2` on a UHF that
/// fitted J and K on the same basis (RI-J in f64 on both sides). Negative
/// control: the four-centre run's total differs by the fit error (2.8e-5 Ha
/// in the library anchor `u_oo_rijk_shift_is_the_reference_rijk_error_nh2_ccpvdz`);
/// an OO that kept four-centre J/K on the fitted reference would land within
/// about 2e-7 of it (second order in the fit error's orbital gradient), so the
/// control asks for 1e-6.
#[test]
fn open_shell_oo_rimp2_on_rijk_matches_the_library() {
    const AUX: &str = "def2-universal-jkfit";
    let l = lib("nh2.xyz", 2, "cc-pvdz");
    let uhf = ferric_scf::uhf::solve_uhf(
        &l.ctx,
        &l.mol,
        &l.prep,
        &l.bounds,
        &tight()
            .with_df_j_aux(ferric_scf::options::AuxBasis::parse(AUX).unwrap())
            .with_df_k_aux(ferric_scf::options::AuxBasis::parse(AUX).unwrap())
            .for_geometry_task(),
    )
    .unwrap();
    assert!(uhf.converged);
    let aux = basis::bundled("cc-pvdz-ri").unwrap();
    let dfbs = PreparedBasis::new(&l.mol, &aux).unwrap();
    let o = ferric_mp2::u_oo_rimp2::u_oo_ri_mp2(
        &l.mol,
        &l.prep,
        &dfbs,
        Operator::coulomb(),
        &l.bounds,
        &uhf,
        &ferric_mp2::u_oo_rimp2::UOoRiMp2Config {
            grad_conv: 1e-7,
            ..Default::default()
        },
        None,
    )
    .unwrap();
    assert!(o.converged && o.jk_route.is_some());
    let run = |tag: &str, jk: &str| {
        run_ok(
            tag,
            &body(
                "nh2.xyz",
                2,
                "cc-pvdz",
                "oo-rimp2",
                &format!("{TIGHT}{jk}[mp2]\nauxbasis = \"cc-pvdz-ri\"\noo_grad_conv = 1e-7\n"),
            ),
        )
    };
    let fit = run(
        "uoo_rijk",
        &format!("jk = \"rijk\"\njk_aux = \"{AUX}\"\nri_j_precision = \"f64\"\n"),
    );
    assert!(
        fit.contains(&format!("Reference SCF J/K: rijk({AUX})")) && fit.contains("U-OO-RI-MP2/"),
        "{fit}"
    );
    assert_close(
        "U-OO-RI-MP2 on RI-JK Total",
        value(&fit, "Total"),
        o.total_energy,
        1e-8,
    );
    let exact = run("uoo_exact", "jk = \"exact\"\n");
    let d = (value(&fit, "Total") - value(&exact, "Total")).abs();
    eprintln!(
        "NH2/cc-pVDZ U-OO-RI-MP2: CLI RI-JK {:.10}, library {:.10}, |RI-JK − exact| {d:.3e}",
        value(&fit, "Total"),
        o.total_energy
    );
    assert!(d > 1e-6, "rijk did not move the U-OO total: |d| = {d:.2e}");
}

/// Both the closed-shell and the open-shell (UHF-reference, `u_oo_ri_mp2`)
/// paths must read `oo_max_iter`: capped at 2, each prints `iterations = 2`
/// and does not converge, where the default converges.
#[test]
fn oo_max_iter_reaches_both_the_closed_and_open_shell_paths() {
    for (tag, xyz, mult) in [
        ("oo_cap_closed", "water.xyz", 1),
        ("oo_cap_open", "oh.xyz", 2),
    ] {
        let out = run_ok(
            tag,
            &body(
                xyz,
                mult,
                "sto-3g",
                "oo-rimp2",
                &format!("{TIGHT}[mp2]\noo_max_iter = 2\noo_grad_conv = 1e-10\n"),
            ),
        );
        assert_eq!(value(&out, "iterations"), 2.0, "{tag}:\n{out}");
        assert!(out.contains("converged  = false"), "{tag}:\n{out}");
    }
}

// ─── [gw] reference = "rohf" ────────────────────────────────────────────────

/// Open-shell `gw` with `reference = "rohf"` runs `run_u_gw` on a
/// `solve_rohf` reference (the Python `run_u_gw(reference="rohf")`): the
/// printed ROHF energy is the library's, and the alpha-HOMO QP IP matches the
/// library's U-G0W0@ROHF to the printed precision. Negative control: the
/// default (UHF) reference prints a different reference energy.
#[test]
fn gw_rohf_reference_matches_the_library() {
    use ferric_rpa::config::{QuadratureConfig, QuadratureScheme};
    let l = lib("oh.xyz", 2, "sto-3g");
    let scf_cfg = tight();
    let scf = ferric_scf::rohf::solve_rohf(
        &l.ctx,
        &l.mol,
        &l.prep,
        Operator::coulomb(),
        &l.bounds,
        &scf_cfg,
    )
    .unwrap();
    assert!(scf.converged);
    let aux = basis::bundled("cc-pvdz-ri").unwrap();
    let dfbs = PreparedBasis::new(&l.mol, &aux).unwrap();
    let pdep = ferric_rpa::PdepRpaConfig {
        trunc_thresh: 0.0,
        quadrature: QuadratureConfig {
            scheme: QuadratureScheme::GaussLegendre,
            n_points: 16,
            u0: 0.5,
        },
        need_inv_dielectric_freq: true,
        need_eigenvalues_freq: true,
        ..Default::default()
    };
    let gw = ferric_gw::run_u_gw(
        &l.mol,
        &l.prep,
        &dfbs,
        Operator::coulomb(),
        &scf,
        &pdep,
        &ferric_gw::GwConfig::default(),
        None,
    )
    .unwrap();
    let nocc_a = (l.mol.nelec() as usize).div_ceil(2);
    let loc = gw
        .mo_indices
        .iter()
        .position(|&m| m == nocc_a - 1)
        .expect("alpha HOMO in the default QP window");
    let ip_lib = -gw.eps_qp_a[loc] * 27.211_386_245_988_f64;

    let gw_toml = |reference: &str| {
        format!(
            "{TIGHT}[rpa]\nauxbasis = \"cc-pvdz-ri\"\nn_quad = 16\nquadrature = \"gauss-legendre\"\n\
             trunc_thresh = 0.0\n\n[gw]\nmethod = \"g0w0\"\n{reference}"
        )
    };
    let rohf_out = run_ok(
        "gw_rohf",
        &body(
            "oh.xyz",
            2,
            "sto-3g",
            "gw",
            &gw_toml("reference = \"rohf\"\n"),
        ),
    );
    let uhf_out = run_ok("gw_uhf", &body("oh.xyz", 2, "sto-3g", "gw", &gw_toml("")));
    assert!(rohf_out.contains("ref: ROHF"), "{rohf_out}");
    assert_close(
        "ROHF reference energy",
        value(&rohf_out, "ROHF energy"),
        scf.energy,
        1e-8,
    );
    let ip_cli = value(&rohf_out, "alpha-HOMO IP");
    assert!(
        (ip_cli - ip_lib).abs() < 2e-4,
        "U-G0W0@ROHF alpha-HOMO IP: CLI {ip_cli:.4} eV vs library {ip_lib:.4} eV"
    );
    let e_uhf = value(&uhf_out, "UHF energy");
    assert!(
        (e_uhf - scf.energy).abs() > 1e-5,
        "UHF and ROHF references must differ on OH: {e_uhf:.10} vs {:.10}",
        scf.energy
    );
}

#[test]
fn gw_reference_is_refused_on_a_closed_shell() {
    assert_refused(
        "gw_ref_closed",
        &body(
            "water.xyz",
            1,
            "sto-3g",
            "gw",
            "[gw]\nreference = \"rohf\"\n",
        ),
        &["[gw] reference", "open-shell"],
    );
}

// ─── terfc gradients: scs-mp2-2terfc and open-shell att-rimp2 frequencies ───

/// A CLI `task = "frequencies"` run (`[scf] jk = "exact"`, `delta = 5e-3`)
/// against central differences of the library gradient driver it calls:
/// the reference energy to 1e-9 Ha and every printed frequency to its two
/// decimals.
fn freq_matches_library(
    tag: &str,
    xyz: &str,
    mult: usize,
    basis_name: &str,
    kind: &str,
    mp2: &str,
    surface: impl Fn(
        &Molecule,
        &mut ferric_scf::warm_start::ScfWarmStart,
    ) -> Result<(f64, ndarray::Array2<f64>), ferric_core::FerricError>,
) -> (f64, Vec<f64>) {
    let out = run_ok(
        tag,
        &body(
            xyz,
            mult,
            basis_name,
            kind,
            &format!("[scf]\njk = \"exact\"\n{mp2}"),
        )
        .replace("task = \"energy\"", "task = \"frequencies\"")
        .replace("[scf]\njk", "[frequencies]\ndelta = 5e-3\n\n[scf]\njk"),
    );
    let l = lib(xyz, mult, "sto-3g");
    let mut warm = ferric_scf::warm_start::ScfWarmStart::anchored(false);
    let (e, _) = surface(&l.mol, &mut warm).unwrap();
    let res = ferric_scf::frequencies::harmonic_frequencies_from_gradient(&l.mol, 5e-3, e, |m| {
        surface(m, &mut warm).map(|(_, g)| g)
    })
    .unwrap();
    assert_close(&format!("{tag} energy"), value(&out, "energy"), e, 1e-9);
    let printed: Vec<f64> = out
        .split("frequency (cm^-1)")
        .nth(1)
        .unwrap_or_else(|| panic!("{tag}: no frequency table:\n{out}"))
        .lines()
        .skip(1)
        .take_while(|l| !l.trim().is_empty())
        .map(|l| l.split_whitespace().nth(1).unwrap().parse().unwrap())
        .collect();
    assert_eq!(printed.len(), res.frequencies.len(), "{tag}:\n{out}");
    for (p, w) in printed.iter().zip(&res.frequencies) {
        assert!(
            (p - w).abs() <= 0.0051,
            "{tag}: CLI {p} vs library {w:.4} cm^-1"
        );
    }
    (e, res.frequencies)
}

/// `scs-mp2-2terfc` frequencies (closed shell on water / STO-3G, open shell
/// on OH / 6-31G with one frozen core) are central differences of
/// `total_scs_mp2_2terfc_gradient_on` / `total_u_scs_mp2_2terfc_gradient_on`,
/// and open-shell `att-rimp2` terfc frequencies of
/// `total_u_terfc_rimp2_gradient_on`. The parameters are off the published
/// set and both systems have a same-spin energy (c_SS 3.0 -> 1.2 moves the
/// energy by about 2e-4 Ha), so a key the CLI drops changes the answer. H2 /
/// STO-3G and OH / STO-3G have E_SS = 0 and cannot see `c_ss`. Negative
/// control: on OH the two surfaces differ.
#[test]
fn terfc_gradient_frequencies_match_the_library() {
    use_terf_tables();
    use ferric_mp2::scs::ScsMp2TerfcConfig;
    let a2b = ferric_core::units::ANGSTROM_TO_BOHR;
    let aux = basis::bundled("cc-pvdz-ri").unwrap();
    let sto = basis::bundled("sto-3g").unwrap();
    let g631 = basis::bundled("6-31g").unwrap();
    let jk = ferric_scf::scf_jk::ScfJk::exact();
    let scs = |fc: usize| ScsMp2TerfcConfig {
        r0_bonded: 0.8 * a2b,
        r0_nonbonded: 1.2 * a2b,
        c_os: 1.2,
        c_ss: 3.0,
        frozen_core: fc,
        memory_budget_bytes: None,
    };
    let scs_mp2 = "[mp2]\nauxbasis = \"cc-pvdz-ri\"\nr0_bonded = 0.8\nr0_nonbonded = 1.2\n\
                   c_os = 1.2\nc_ss = 3.0\n";
    let c0 = scs(0);
    freq_matches_library(
        "scs2terfc_freq_water",
        "water.xyz",
        1,
        "sto-3g",
        "scs-mp2-2terfc",
        &format!("{scs_mp2}frozen_core = 0\n"),
        |m, w| {
            ferric_mp2::scs_2terfc_gradient::total_scs_mp2_2terfc_gradient_on(
                m, &sto, &aux, &c0, None, &jk, w,
            )
        },
    );
    let c1 = scs(1);
    let (e_scs, _) = freq_matches_library(
        "scs2terfc_freq_oh",
        "oh.xyz",
        2,
        "6-31g",
        "scs-mp2-2terfc",
        &format!("{scs_mp2}frozen_core = 1\n"),
        |m, w| {
            ferric_mp2::scs_2terfc_gradient::total_u_scs_mp2_2terfc_gradient_on(
                m, &g631, &aux, &c1, None, &jk, w,
            )
        },
    );
    let ri = ferric_mp2::rimp2::RiMp2Config {
        frozen_core: 1,
        ..Default::default()
    };
    let (e_att, _) = freq_matches_library(
        "att_terfc_freq_oh",
        "oh.xyz",
        2,
        "6-31g",
        "att-rimp2",
        "[mp2]\nauxbasis = \"cc-pvdz-ri\"\natt_operator = \"terfc\"\natt_r0 = 1.05\n\
         frozen_core = 1\n",
        |m, w| {
            ferric_mp2::att_rimp2_gradient::total_u_terfc_rimp2_gradient_on(
                m,
                &g631,
                &aux,
                Operator::terfc(1.05 * a2b),
                &ri,
                None,
                &jk,
                w,
            )
        },
    );
    assert!(
        (e_scs - e_att).abs() > 1e-4,
        "the two OH surfaces must differ: {e_scs:.10} vs {e_att:.10}"
    );
}

/// Open-shell `scs-mp2` frequencies (OH doublet / 6-31G, one frozen core,
/// `c_os = 1.0`, `c_ss = 0.5`) are central differences of
/// `total_u_scs_mp2_gradient_on`. Negative control: U-RI-MP2 on the same
/// molecule has another energy, so a dropped `c_ss` shows.
#[test]
fn open_shell_scs_mp2_frequencies_match_the_library() {
    let aux = basis::bundled("cc-pvdz-ri").unwrap();
    let g631 = basis::bundled("6-31g").unwrap();
    let jk = ferric_scf::scf_jk::ScfJk::exact();
    let mp2 = "[mp2]\nauxbasis = \"cc-pvdz-ri\"\nfrozen_core = 1\n";
    let scs = ferric_mp2::scs::ScsMp2Config {
        c_os: 1.0,
        c_ss: 0.5,
        frozen_core: 1,
        memory_budget_bytes: None,
    };
    let (e_scs, _) = freq_matches_library(
        "scs_freq_oh",
        "oh.xyz",
        2,
        "6-31g",
        "scs-mp2",
        &format!("{mp2}c_os = 1.0\nc_ss = 0.5\n"),
        |m, w| {
            ferric_mp2::u_rimp2_gradient::total_u_scs_mp2_gradient_on(
                m, &g631, &aux, &scs, None, &jk, w,
            )
        },
    );
    let ri = ferric_mp2::rimp2::RiMp2Config {
        frozen_core: 1,
        ..Default::default()
    };
    let (e_mp2, _) = freq_matches_library(
        "rimp2_freq_oh",
        "oh.xyz",
        2,
        "6-31g",
        "rimp2",
        mp2,
        |m, w| {
            ferric_mp2::u_rimp2_gradient::total_u_rimp2_gradient_on(
                m,
                &g631,
                &aux,
                Operator::coulomb(),
                &ri,
                None,
                &jk,
                w,
            )
        },
    );
    assert!(
        (e_scs - e_mp2).abs() > 1e-4,
        "c_ss = 0.5 must move the energy: {e_scs:.10} vs {e_mp2:.10}"
    );
}

/// `[mp2] reference = "rohf"` on open-shell `rimp2` is `u_ri_mp2` on the
/// library's ROHF, singles included; the default stays UHF.
#[test]
fn rimp2_rohf_reference_matches_the_library() {
    let l = lib("oh.xyz", 2, "6-31g");
    let rohf = ferric_scf::rohf::solve_rohf(
        &l.ctx,
        &l.mol,
        &l.prep,
        Operator::coulomb(),
        &l.bounds,
        &tight(),
    )
    .unwrap();
    let dfbs = PreparedBasis::new(&l.mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let want = ferric_mp2::u_rimp2::u_ri_mp2(
        &l.mol,
        &l.prep,
        &dfbs,
        Operator::coulomb(),
        &rohf,
        &ferric_mp2::rimp2::RiMp2Config::default(),
    )
    .unwrap();
    let singles = want.e_singles.expect("ROHF singles").total();
    assert!(singles < -1e-4, "vacuous singles {singles}");
    let run = |tag: &str, reference: &str| {
        run_ok(
            tag,
            &body(
                "oh.xyz",
                2,
                "6-31g",
                "rimp2",
                &format!("{TIGHT}\n[mp2]\nauxbasis = \"cc-pvdz-ri\"\n{reference}"),
            ),
        )
    };
    let out = run("rimp2_rohf", "reference = \"rohf\"\n");
    assert_close("E(singles)", value(&out, "E(singles)"), singles, 1e-8);
    assert_close("Total", value(&out, "Total  "), want.total_energy, 1e-8);
    let uhf = run("rimp2_uhf", "");
    assert!(!uhf.contains("E(singles)"), "{uhf}");
    assert!((value(&uhf, "Total  ") - want.total_energy).abs() > 1e-6);
}

// ─── [mp2] att_operator = "terfc" on att-rimp2, [mp2] terf_omega ────────────

/// `att-rimp2` with `att_operator = "terfc"`, `att_r0 = 1.05` Å is the Python
/// `run_terfc_rimp2`: `ri_mp2` with `Operator::terfc(1.05 Å in Bohr)` on the
/// Coulomb RHF. Negative control: the default erfc operator differs.
#[test]
fn att_rimp2_terfc_matches_the_library() {
    use_terf_tables(); // the CLI child inherits the variable it sets
    let l = lib("water.xyz", 1, "sto-3g");
    let r = rhf(&l, &tight());
    let aux = basis::bundled("cc-pvdz-ri").unwrap();
    let dfbs = PreparedBasis::new(&l.mol, &aux).unwrap();
    let mp2 = ferric_mp2::rimp2::ri_mp2(
        &l.mol,
        &l.prep,
        &dfbs,
        Operator::terfc(1.05 * ferric_core::units::ANGSTROM_TO_BOHR),
        &r,
        &ferric_mp2::rimp2::RiMp2Config::default(),
    )
    .unwrap();
    let terfc = run_ok(
        "att_terfc",
        &body(
            "water.xyz",
            1,
            "sto-3g",
            "att-rimp2",
            // `jk = "exact"`: the library side runs the four-centre reference,
            // and an omitted `[scf] jk` would take RI-JK.
            &format!("{TIGHT}jk = \"exact\"\n[mp2]\natt_operator = \"terfc\"\natt_r0 = 1.05\n"),
        ),
    );
    let erfc = run_ok(
        "att_erfc",
        &body(
            "water.xyz",
            1,
            "sto-3g",
            "att-rimp2",
            &format!("{TIGHT}jk = \"exact\"\n"),
        ),
    );
    let (e_t, e_e) = (value(&terfc, "Total"), value(&erfc, "Total"));
    assert!(terfc.contains("(terfc)"), "{terfc}");
    assert_close("att-rimp2 terfc", e_t, mp2.total_energy, 1e-8);
    assert!(
        (e_t - e_e).abs() > 1e-6,
        "terfc and erfc must differ: {e_t:.10} vs {e_e:.10}"
    );
}

/// Omitted `att_r0` on a terfc `att-rimp2` run is the basis-aware table value
/// (cc-pVDZ 1.55 A, Goldey & Head-Gordon CPL 608, 249; dissertation Table
/// 6.2), identical to writing it explicitly, and the run prints the value and
/// its source. An untabulated basis (STO-3G) is refused, never run at 1.05;
/// `scs-mp2-2terfc` is refused off its aug-cc-pVTZ fit unless both r0 are set.
/// Negative control: the explicit 1.05 run differs from the default.
#[test]
fn terfc_r0_default_follows_the_basis() {
    use_terf_tables();
    let mp2 = |r0: &str| {
        format!("{TIGHT}[mp2]\nauxbasis = \"cc-pvdz-ri\"\natt_operator = \"terfc\"\n{r0}")
    };
    let run =
        |tag: &str, r0: &str| run_ok(tag, &body("water.xyz", 1, "cc-pvdz", "att-rimp2", &mp2(r0)));
    let dflt = run("terfc_r0_default", "");
    let tab = run("terfc_r0_explicit_table", "att_r0 = 1.55\n");
    let old = run("terfc_r0_explicit_old", "att_r0 = 1.05\n");
    assert!(
        dflt.contains("Table 6.2") && dflt.contains("1.55"),
        "{dflt}"
    );
    assert!(dflt.contains("r0=1.550"), "{dflt}");
    assert_close(
        "default == explicit table r0",
        value(&dflt, "Total"),
        value(&tab, "Total"),
        1e-10,
    );
    assert!((value(&dflt, "Total") - value(&old, "Total")).abs() > 1e-6);
    assert_refused(
        "terfc_r0_untabulated",
        &body("water.xyz", 1, "sto-3g", "att-rimp2", &mp2("")),
        &["set r0 explicitly"],
    );
    assert_refused(
        "scs2terfc_untabulated",
        &body(
            "water.xyz",
            1,
            "cc-pvdz",
            "scs-mp2-2terfc",
            &format!("{TIGHT}[mp2]\nauxbasis = \"cc-pvdz-ri\"\n"),
        ),
        &["aug-cc-pVTZ only", "r0_bonded"],
    );
}

/// `rs-mp2-rpa` terf split with `terf_omega` (Å⁻¹) is the library
/// `rs_mp2_lr_rpa` with `RsMp2RpaConfig::terf_omega = Some(ω in Bohr⁻¹)` (the
/// Python `run_rs_mp2_rpa(terf_omega=)`). Negative control: without it the
/// curvature-linked ω gives a different total.
#[test]
fn rs_mp2_rpa_terf_omega_matches_the_library() {
    use_terf_tables(); // the CLI child inherits the variable it sets
    const ANG2BOHR: f64 = ferric_core::units::ANGSTROM_TO_BOHR;
    let (r0_ang, w_ang) = (1.2, 2.5);
    let l = lib("water.xyz", 1, "sto-3g");
    let r = rhf(&l, &tight());
    let aux = basis::bundled("cc-pvdz-ri").unwrap();
    let dfbs = PreparedBasis::new(&l.mol, &aux).unwrap();
    let rs = ferric_rpa::rs_mp2_lr_rpa(
        &l.mol,
        &l.prep,
        &dfbs,
        &r,
        &ferric_rpa::RsMp2RpaConfig {
            attenuator: ferric_rpa::rs_mp2_rpa::Attenuator::Terf,
            r0: r0_ang * ANG2BOHR,
            terf_omega: Some(w_ang * ferric_core::units::BOHR_INV_PER_ANG_INV),
            ..Default::default()
        },
    )
    .unwrap();
    let toml = |extra: &str| format!("{TIGHT}[mp2]\nattenuator = \"terf\"\nr0 = {r0_ang}\n{extra}");
    let with = run_ok(
        "rs_terf_omega",
        &body(
            "water.xyz",
            1,
            "sto-3g",
            "rs-mp2-rpa",
            &toml(&format!("terf_omega = {w_ang}\n")),
        ),
    );
    let without = run_ok(
        "rs_terf_linked",
        &body("water.xyz", 1, "sto-3g", "rs-mp2-rpa", &toml("")),
    );
    let (e_w, e_l) = (
        value(&with, "Total energy"),
        value(&without, "Total energy"),
    );
    assert!(with.contains("from [mp2] terf_omega"), "{with}");
    assert_close("rs-mp2-rpa terf_omega", e_w, rs.total_energy, 1e-8);
    assert!(
        (e_w - e_l).abs() > 1e-7,
        "terf_omega must change the answer: {e_w:.10} vs {e_l:.10}"
    );
}

#[test]
fn terf_keys_are_refused_off_their_kind() {
    // Pure config refusals: no tables needed, the run stops before any integral.
    assert_refused(
        "terf_omega_erf",
        &body(
            "water.xyz",
            1,
            "sto-3g",
            "rs-mp2-rpa",
            "[mp2]\nterf_omega = 0.5\n",
        ),
        &["terf_omega", "attenuator = \"terf\""],
    );
    // att-rimp2 refuses the rs-mp2-rpa split keys, pointing at its own...
    assert_refused(
        "att_attenuator",
        &body(
            "water.xyz",
            1,
            "sto-3g",
            "att-rimp2",
            "[mp2]\nattenuator = \"terfc\"\n",
        ),
        &["attenuator", "use att_operator"],
    );
    assert_refused(
        "att_rs_r0",
        &body("water.xyz", 1, "sto-3g", "att-rimp2", "[mp2]\nr0 = 1.0\n"),
        &["use att_operator"],
    );
    // ...its own keys are strict...
    assert_refused(
        "att_erfc_att_r0",
        &body(
            "water.xyz",
            1,
            "sto-3g",
            "att-rimp2",
            "[mp2]\natt_r0 = 1.0\n",
        ),
        &["att_r0", "erfc"],
    );
    // ...and rs-mp2-rpa refuses them.
    assert_refused(
        "rs_att_operator",
        &body(
            "water.xyz",
            1,
            "sto-3g",
            "rs-mp2-rpa",
            "[mp2]\natt_operator = \"terfc\"\n",
        ),
        &["att_operator", "\"att-rimp2\" only"],
    );
}

/// `[frequencies] hessian`: water/STO-3G frequencies with the analytic Hessian
/// and with finite differences, each reporting which ran, agreeing to the FD
/// step's truncation; an unknown value is refused. Negative control: the key
/// changes the construction (the printed `Hessian` line and the gradient-count
/// line differ), so a key the CLI ignored could not pass.
#[test]
fn frequencies_hessian_key_selects_the_construction() {
    let toml = |hessian: &str| {
        format!(
            "[molecule]\nxyz = \"testdata/molecules/water.xyz\"\n\n\
             [basis]\nname = \"sto-3g\"\n\n\
             [method]\nkind = \"rhf\"\ntask = \"frequencies\"\n\n\
             [frequencies]\nhessian = \"{hessian}\"\n\n{TIGHT}"
        )
    };
    let modes = |stdout: &str| -> Vec<f64> {
        stdout
            .lines()
            .skip_while(|l| !l.contains("frequency (cm^-1)"))
            .skip(1)
            .map_while(|l| {
                let mut it = l.split_whitespace();
                it.next()?.parse::<usize>().ok()?;
                it.next()?.parse::<f64>().ok()
            })
            .collect()
    };
    let an = run_ok("freq_analytic", &toml("analytic"));
    let fd = run_ok("freq_fd", &toml("fd"));
    assert!(an.contains("Hessian           = analytic"), "{an}");
    assert!(fd.contains("Hessian           = finite-difference"), "{fd}");
    assert_eq!(value(&an, "gradient evals"), 0.0);
    assert_eq!(value(&fd, "gradient evals"), 18.0);
    let (wa, wf) = (modes(&an), modes(&fd));
    assert_eq!(wa.len(), 3, "{an}");
    assert_eq!(wf.len(), 3, "{fd}");
    for (a, f) in wa.iter().zip(&wf) {
        assert!((a - f).abs() < 1.0, "analytic {a} vs FD {f} cm^-1");
    }
    assert_refused("freq_bad", &toml("numerical"), &["hessian", "numerical"]);
}

/// `[scf] jk_storage` places the raw RI-J tensor; it must never change the
/// answer. Each of the four spellings runs the same PBE job through the real
/// binary under a budget that forces the packed in-core tier (for `auto` and
/// `memory`), a spill (`disk`) and recompute (`direct`); all four agree with
/// the unconstrained run. `memory` under a budget that holds neither the
/// unpacked nor the packed tensor is refused with the key named.
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn jk_storage_places_the_tensor_without_changing_the_energy() {
    // f64 RI-J pinned: the f32 tier exists only in memory, so `disk`/`direct`
    // fall back to f64 by design (`DfJ::new_for_jk`) and an f32 reference
    // would differ from them by the f32 rounding (2.2e-7 Ha on CI), not by
    // the placement this test is about.
    let job = |storage: &str, budget: &str| {
        let extra = format!(
            "[memory]\nbudget_gb = {budget}\n{TIGHT}jk_storage = \"{storage}\"\ndf_j_aux = \"def2-universal-jkfit\"\nri_j_precision = \"f64\"\n[dft]\nfunctional = \"PBE\"\n"
        );
        body("alkane_3.xyz", 1, "def2-svp", "ksdft", &extra)
    };
    let reference = run_ok("jk_ref", &job("auto", "4.0"));
    let e_ref = value(&reference, "energy ");
    // propane/def2-SVP: unpacked ~20 MB, packed ~10 MB plus 3.4 MB of scratch.
    for (storage, budget) in [
        ("auto", "0.015"),
        ("memory", "0.015"),
        ("disk", "0.015"),
        ("direct", "0.015"),
        ("direct", "4.0"),
    ] {
        let out = run_ok(&format!("jk_{storage}_{budget}"), &job(storage, budget));
        assert_close(
            &format!("jk_storage={storage} budget={budget}"),
            value(&out, "energy "),
            e_ref,
            1e-8,
        );
    }
    assert_refused(
        "jk_memory_refused",
        &job("memory", "0.005"),
        &["jk_storage", "memory"],
    );
}

// ─── [ri] (omega-RI fit) ────────────────────────────────────────────────────

const OMEGA_RI: &str =
    "[mp2]\nauxbasis = \"cc-pvdz-ri\"\n[ri]\nmetric = \"erfc\"\nomega_bohr = 0.1\n";

fn omega_ri_lib() -> (Lib, ScfResult, PreparedBasis) {
    let l = lib("water.xyz", 1, "cc-pvdz");
    let r = rhf(&l, &tight());
    let dfbs = PreparedBasis::new(&l.mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    (l, r, dfbs)
}

/// `[ri] metric = "erfc"` on `rimp2` is `ri_mp2_fitted` with that fit, and
/// on `laplace-mp2` it is `omega_ri_cdd_mp2` (the CDD route). Compared as
/// shifts from the Coulomb run of the same kind: the CLI's default SCF (RI-J)
/// is not the library's exact-J reference, and the shift is first-order
/// insensitive to that. The negative control is the shift itself (~2e-6 Eh).
#[test]
fn omega_ri_rimp2_and_cdd_shifts_match_the_library() {
    use ferric_mo::omega_ri::RiFit;
    let (l, r, dfbs) = omega_ri_lib();
    let fit = RiFit::omega_ri(0.1).unwrap();
    let plain = format!("{TIGHT}[mp2]\nauxbasis = \"cc-pvdz-ri\"\n");
    let cli = |tag: &str, kind: &str, extra: &str, label: &str| {
        value(
            &run_ok(tag, &body("water.xyz", 1, "cc-pvdz", kind, extra)),
            label,
        )
    };
    let mp2 = |f: &RiFit| {
        ferric_mp2::rimp2::ri_mp2_fitted(
            &l.mol,
            &l.prep,
            &dfbs,
            Operator::coulomb(),
            &r,
            &ferric_mp2::rimp2::RiMp2Config::default(),
            f,
        )
        .unwrap()
        .mp2_corr
    };
    let lib_shift = mp2(&fit) - mp2(&RiFit::Coulomb);
    assert!(lib_shift.abs() > 1e-6);
    let cli_shift = cli(
        "omega_ri_rimp2",
        "rimp2",
        &format!("{TIGHT}{OMEGA_RI}"),
        "MP2 corr",
    ) - cli("omega_ri_rimp2_c", "rimp2", &plain, "MP2 corr");
    assert_close("omega-RI rimp2 shift", cli_shift, lib_shift, 1e-9);

    let cdd = ferric_mp2::omega_ri_cdd::omega_ri_cdd_mp2(
        &l.mol,
        &l.prep,
        &dfbs,
        Operator::coulomb(),
        &r,
        &ferric_mp2::omega_ri_cdd::OmegaRiCddConfig {
            fit,
            ..Default::default()
        },
    )
    .unwrap();
    let lap = ferric_mp2::laplace::LaplaceMp2::new(7)
        .compute_mo(&l.mol, &l.prep, &dfbs, Operator::coulomb(), &r, 0)
        .unwrap();
    let cli_cdd = cli(
        "omega_ri_cdd",
        "laplace-mp2",
        &format!("{TIGHT}{OMEGA_RI}"),
        "omega-RI-CDD total",
    );
    let cli_lap = cli("omega_ri_lap_c", "laplace-mp2", &plain, "Total");
    assert_close(
        "omega-RI-CDD shift",
        cli_cdd - cli_lap,
        cdd.e_corr - lap,
        1e-9,
    );
}

/// `[ri]` on `pdep-rpa` moves the energy by the library's omega-RI shift
/// (compared as a shift so the CLI's own quadrature defaults cancel).
#[test]
fn omega_ri_pdep_rpa_shift_matches_the_library() {
    use ferric_mo::omega_ri::RiFit;
    let (l, r, dfbs) = omega_ri_lib();
    let base = format!("{TIGHT}[rpa]\nauxbasis = \"cc-pvdz-ri\"\n");
    let e_c = value(
        &run_ok(
            "omega_ri_rpa_c",
            &body("water.xyz", 1, "cc-pvdz", "pdep-rpa", &base),
        ),
        "RPA correlation",
    );
    let e_w = value(
        &run_ok(
            "omega_ri_rpa_w",
            &body(
                "water.xyz",
                1,
                "cc-pvdz",
                "pdep-rpa",
                &format!("{TIGHT}{}", OMEGA_RI.replace("[mp2]", "[rpa]")),
            ),
        ),
        "RPA correlation",
    );
    let cfg = ferric_rpa::config::PdepRpaConfig::default();
    let e = |fit: &RiFit| {
        ferric_rpa::run_pdep_rpa_fitted(&l.mol, &l.prep, &dfbs, Operator::coulomb(), &r, &cfg, fit)
            .unwrap()
            .e_rpa
    };
    let shift = e(&RiFit::omega_ri(0.1).unwrap()) - e(&RiFit::Coulomb);
    assert!(
        shift.abs() > 1e-7,
        "negative control: the fit must move the energy"
    );
    assert_close("omega-RI RPA shift", e_w - e_c, shift, 1e-9);
}

#[test]
fn omega_ri_is_refused_where_it_is_not_honoured() {
    assert_refused(
        "omega_ri_ccsd",
        &body("water.xyz", 1, "sto-3g", "ccsd", OMEGA_RI),
        &["[ri] applies to"],
    );
    assert_refused(
        "omega_ri_triplet",
        &body("water.xyz", 3, "sto-3g", "rimp2", OMEGA_RI),
        &["closed-shell"],
    );
}

/// `[rpa] n_quad` reaches the dRPA of every rs-mp2-rpa route: the certificate
/// reports the points used (20 when unset) and the energy moves with them. A
/// key the routes do not read stops the run.
#[test]
fn rs_mp2_rpa_reads_n_quad_and_refuses_unread_rpa_keys() {
    let run =
        |tag: &str, extra: &str| run_ok(tag, &body("water.xyz", 1, "sto-3g", "rs-mp2-rpa", extra));
    let default = run("rs_nquad_default", "");
    assert!(default.contains("20 points"), "{default}");
    let single = run("rs_nquad_single", "[rpa]\nn_quad = 6\n");
    assert!(
        single.contains(", 6 points") && !single.contains("20 points"),
        "{single}"
    );
    let (a, b) = (
        value(&default, "Total energy"),
        value(&single, "Total energy"),
    );
    assert!((a - b).abs() > 1e-9, "6 and 20 points agree: {a} vs {b}");
    let scan = run(
        "rs_nquad_scan",
        "[mp2]\nomega_scan = [0.42]\n[rpa]\nn_quad = 6\n",
    );
    assert!(scan.contains(", 6 points"), "{scan}");
    assert_close("scan at 6 points", value(&scan, "Total energy"), b, 1e-9);
    assert_refused(
        "rs_rpa_unread",
        &body(
            "water.xyz",
            1,
            "sto-3g",
            "rs-mp2-rpa",
            "[rpa]\nchi0_sparsity = \"boys\"\n",
        ),
        &["[rpa] chi0_sparsity", "n_quad"],
    );
}

/// `attenuator = "both"` on an open shell (triplet O2): the blocks of the one
/// combined run print the energies of the separate erf and terf runs.
#[test]
fn rs_mp2_rpa_both_scan_runs_on_an_open_shell() {
    use_terf_tables(); // the CLI child inherits the variable it sets
    let run = |tag: &str, mp2: &str| {
        run_ok(
            tag,
            &body(
                "o2.xyz",
                3,
                "sto-3g",
                "rs-mp2-rpa",
                &format!("{TIGHT}[mp2]\n{mp2}"),
            ),
        )
    };
    let totals = |out: &str| -> Vec<f64> {
        out.lines()
            .filter(|l| l.trim().starts_with("Total energy"))
            .map(|l| value(l, "Total energy"))
            .collect()
    };
    let both = totals(&run(
        "rs_both_open",
        "attenuator = \"both\"\nomega_scan = [0.42]\nr0_sweep = [1.2]\n",
    ));
    let erf = totals(&run("rs_erf_open", "omega_scan = [0.42]\n"));
    let terf = totals(&run(
        "rs_terf_open",
        "attenuator = \"terf\"\nr0_sweep = [1.2]\n",
    ));
    assert_eq!((both.len(), erf.len(), terf.len()), (2, 1, 1));
    assert_close("erf block", both[0], erf[0], 1e-9);
    assert_close("terf block", both[1], terf[0], 1e-9);
    assert!((erf[0] - terf[0]).abs() > 1e-7, "the splits must differ");
}

/// `[memory] storage` and `scratch_dir` place the fitted tensor of a periodic
/// Gamma run: the energy keeps its printed digits, the certificate names the
/// tier, and nothing warns. The dense integrals have no disk form and say so.
#[test]
fn periodic_run_puts_its_fitted_tensor_where_storage_says() {
    let run = |tag: &str, cell: &str, env: &[(&str, &str)]| {
        let out = run_toml_env(
            tag,
            &format!(
                "[molecule]\nxyz = \"testdata/molecules/h2.xyz\"\n[basis]\nname = \"sto-3g\"\n\
                 [method]\nkind = \"rhf\"\n[cell]\nunit = \"bohr\"\n\
                 lattice = [[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]]\n\
                 {cell}"
            ),
            env,
        );
        let err = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(out.status.success(), "{tag} must run:\n{err}");
        (String::from_utf8_lossy(&out.stdout).into_owned(), err)
    };
    let fit = "jk = \"rsgdf\"\nauxbasis = \"cc-pvdz-ri\"\n[memory]\nbudget_gb = 1.0\n";
    let (plain, _) = run("pbc_storage_unset", fit, &[]);
    assert!(plain.contains("fitted B in memory"), "{plain}");
    let dir = format!("scratch_dir = {:?}\n", std::env::temp_dir());
    for (storage, line) in [
        ("disk", "fitted B on scratch disk"),
        ("recompute", "fitted B recomputed"),
    ] {
        let keys = format!("{fit}storage = \"{storage}\"\n{dir}");
        let (out, err) = run(&format!("pbc_storage_{storage}"), &keys, &[]);
        assert!(out.contains(line), "{storage}: {out}");
        assert!(
            !err.contains("no effect") && !err.contains("stay in memory"),
            "{storage}: {err}"
        );
        assert_eq!(
            value(&out, "energy "),
            value(&plain, "energy "),
            "{storage}"
        );
    }
    // Named alone, the directory is used by nothing here and nothing is wrong:
    // the fit could go there.
    let (_, err) = run("pbc_scratch_energy", &format!("{fit}{dir}"), &[]);
    assert!(!err.contains("no effect"), "{err}");
    // What never leaves memory says that the directory does nothing for it.
    for (tag, keys, what) in [
        (
            "pbc_scratch_stress",
            format!("stress = true\n{fit}{dir}"),
            "B of a periodic RS-GDF force or domain fit",
        ),
        (
            "pbc_scratch_kpoint",
            format!("kmesh = [1, 1, 2]\n{fit}{dir}"),
            "B of a k-point RS-GDF build",
        ),
    ] {
        let (_, err) = run(tag, &keys, &[]);
        let warning = format!("has no effect here: {what} stays in memory");
        assert!(err.contains(&warning), "{tag}: {err}");
    }
    let tmp = std::env::temp_dir();
    let named = [("FERRIC_SCRATCH_DIR", tmp.to_str().unwrap())];
    for (tag, keys, what) in [
        (
            "pbc_scratch_dense",
            "jk = \"dense\"\n",
            "The dense analytic-FT",
        ),
        (
            "pbc_scratch_kdense",
            "jk = \"dense\"\nkmesh = [1, 1, 2]\n",
            "The dense k-point analytic-FT",
        ),
    ] {
        let (_, err) = run(tag, keys, &named);
        let warning = format!("has no effect here: {what} integral tensor stays in memory");
        assert!(err.contains(&warning), "{tag}: {err}");
    }
    // A dense run refuses `[memory]`, so only the variable can ask it.
    let disk = [("FERRIC_STORAGE", "disk")];
    let (_, err) = run("pbc_storage_dense", "jk = \"dense\"\n", &disk);
    assert!(
        err.contains("dense analytic-FT integral tensor has no disk form"),
        "{err}"
    );
}
