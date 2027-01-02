//! The RI-MP2 MO-side admission runs BEFORE the reference SCF
//! (`preflight_ri_mp2_mo_side` in ferric-cli preflight.rs).
//!
//! The budget is half the MO side's hard floor, found from the library's own
//! pre-SCF admission (`ri_mp2_preflight` / `u_ri_mp2_preflight`) at this
//! system's shapes, so the test stays in band however the basis data changes.
//! Each refusal is paired with the plain SCF (`rhf` / `uhf`) at the SAME budget
//! completing, so the refusal is the preflight's and not the SCF's own memory
//! gate. HOW THIS FAILS IF BROKEN: without the preflight the SCF runs (the run
//! log carries `scf_iter` records) and the MP2 stage refuses afterwards.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_integrals::basis_bridge::PreparedBasis;
use std::path::PathBuf;
use std::process::{Command, Output};

#[path = "support/cli_bin.rs"]
mod cli_bin;
use cli_bin::ferric_cli_bin;

/// `CARGO_MANIFEST_DIR` is stale in an unpacked nextest archive as well.
fn root() -> PathBuf {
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
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("ferric-cli manifest dir should be workspace_root/crates/ferric-cli")
        .to_path_buf()
}

const DZ: &str = "name = \"cc-pvdz\"";
const TZ: &str = "name = \"cc-pvtz\"";

const GIB: f64 = (1u64 << 30) as f64;

/// Run `kind` on water/cc-pVDZ (charge/multiplicity as given) at `budget_gb`;
/// returns the process output and the number of `scf_iter` run-log records.
fn run(tag: &str, kind: &str, charge: i32, mult: usize, budget_gb: f64) -> (Output, usize) {
    run_extra(tag, kind, charge, mult, budget_gb, "")
}

/// [`run`] with `extra` (further TOML sections) appended to the input.
fn run_extra(
    tag: &str,
    kind: &str,
    charge: i32,
    mult: usize,
    budget_gb: f64,
    extra: &str,
) -> (Output, usize) {
    run_in(DZ, tag, kind, (charge, mult), budget_gb, extra)
}

/// [`run_extra`] with another line in `[basis]`.
fn run_in(
    basis: &str,
    tag: &str,
    kind: &str,
    (charge, mult): (i32, usize),
    budget_gb: f64,
    extra: &str,
) -> (Output, usize) {
    let dir = std::env::temp_dir().join(format!("ferric_rimp2_preflight_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create scratch dir");
    let (toml, log) = (
        dir.join(format!("{tag}.toml")),
        dir.join(format!("{tag}.jsonl")),
    );
    let _ = std::fs::remove_file(&log);
    std::fs::write(
        &toml,
        format!(
            "[molecule]\nxyz = \"testdata/molecules/water.xyz\"\ncharge = {charge}\n\
             multiplicity = {mult}\n\
             [basis]\n{basis}\n\
             [method]\nkind = \"{kind}\"\n\
             [memory]\nbudget_gb = {budget_gb:.12e}\n{extra}"
        ),
    )
    .expect("write toml");
    let out = Command::new(ferric_cli_bin())
        .arg(&toml)
        .arg("--json")
        .arg(&log)
        .current_dir(root())
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("RAYON_NUM_THREADS", "2")
        .output()
        .expect("run ferric-cli");
    let iters = std::fs::read_to_string(&log)
        .unwrap_or_default()
        .lines()
        .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
        .filter(|r| r["record"] == "scf_iter")
        .count();
    (out, iters)
}

/// (nbas, naux) of water/cc-pVDZ with the CLI's default correlation aux.
fn shapes() -> (Molecule, usize, usize) {
    let mol = Molecule::load_xyz(
        root()
            .join("testdata/molecules/water.xyz")
            .to_str()
            .unwrap(),
    )
    .unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
    let aux = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    (mol, obs.nbasis(), aux.nbasis())
}

/// The smallest budget `admits` accepts (it is monotone in the budget).
fn floor(admits: impl Fn(usize) -> bool) -> usize {
    let (mut lo, mut hi) = (1usize, 1usize << 34);
    assert!(admits(hi) && !admits(lo));
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if admits(mid) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    hi
}

fn assert_refused_before_scf(label: &str, (out, iters): &(Output, usize)) {
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "{label} must be refused:\n{stderr}");
    assert!(
        stderr.contains("refused before the SCF") && stderr.contains("MO-side"),
        "{label}: refusal must be the pre-SCF MO-side admission:\n{stderr}"
    );
    assert_eq!(*iters, 0, "{label}: no SCF iteration may run:\n{stderr}");
}

fn assert_ran(label: &str, (out, iters): &(Output, usize)) {
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{label} must run:\n{stderr}");
    assert!(*iters > 0, "{label}: the SCF must have iterated:\n{stderr}");
}

#[test]
fn closed_shell_rimp2_that_cannot_fit_is_refused_before_the_scf() {
    let (mol, nbas, naux) = shapes();
    let need = floor(|b| ferric_mp2::rimp2::ri_mp2_preflight(&mol, nbas, None, naux, 0, b).is_ok());
    let tight = need as f64 * 0.5 / GIB;
    assert_ran(
        "rhf at the tight budget",
        &run("rhf_tight", "rhf", 0, 1, tight),
    );
    assert_refused_before_scf("rimp2", &run("rimp2_tight", "rimp2", 0, 1, tight));
    assert_refused_before_scf("scs-mp2", &run("scs_tight", "scs-mp2", 0, 1, tight));
    assert_ran(
        "rimp2 at an ample budget",
        &run("rimp2_ample", "rimp2", 0, 1, 1.0),
    );
}

#[test]
fn open_shell_rimp2_that_cannot_fit_is_refused_before_the_scf() {
    let (mut mol, nbas, naux) = shapes();
    mol.charge = 1;
    mol.multiplicity = 2;
    let need = floor(|b| ferric_mp2::u_rimp2::u_ri_mp2_preflight(&mol, nbas, naux, 0, b).is_ok());
    let tight = need as f64 * 0.5 / GIB;
    assert_ran(
        "uhf at the tight budget",
        &run("uhf_tight", "uhf", 1, 2, tight),
    );
    assert_refused_before_scf(
        "open-shell rimp2",
        &run("urimp2_tight", "rimp2", 1, 2, tight),
    );
    assert_ran(
        "open-shell rimp2 at an ample budget",
        &run("urimp2_ample", "rimp2", 1, 2, 1.0),
    );
}

/// `kind = "linlccd"` (closed-shell RI route, `full`) is refused BEFORE the
/// SCF when even its no-history plan does not fit (`preflight_linlccd`); the
/// floor is the library's own `cs_linlccd_plan` at this system's shapes.
#[test]
fn linlccd_that_cannot_fit_is_refused_before_the_scf() {
    use ferric_cc::linlccd::{LadderVariant, LinLccdShape};
    let (_, nbas, naux) = shapes();
    let cc = ferric_cc::CcConfig::default();
    let shape = LinLccdShape {
        no: 5,
        nv: nbas - 5,
        nbas,
        naux,
        diis_subspace: cc.diis_subspace,
    };
    let need = floor(|b| {
        ferric_cc::linlccd_closed_shell::cs_linlccd_plan(shape, LadderVariant::Full, &cc, b)
            .is_ok_and(|p| p.plan.check().is_ok())
    });
    let tight = need as f64 * 0.5 / GIB;
    let mp2 = "[mp2]\nlinlccd_variant = \"full\"\n";
    assert_ran(
        "rhf at the tight budget",
        &run("lin_rhf_tight", "rhf", 0, 1, tight),
    );
    let out = run_extra("lin_tight", "linlccd", 0, 1, tight, mp2);
    let stderr = String::from_utf8_lossy(&out.0.stderr);
    assert!(
        !out.0.status.success(),
        "linlccd must be refused:\n{stderr}"
    );
    assert!(
        stderr.contains("refused before the SCF") && stderr.contains("\"linlccd\""),
        "refusal must be the pre-SCF LinLCCD admission:\n{stderr}"
    );
    assert_eq!(out.1, 0, "no SCF iteration may run:\n{stderr}");
    assert_ran(
        "linlccd at an ample budget",
        &run_extra("lin_ample", "linlccd", 0, 1, 1.0, mp2),
    );
}

/// RI-JK takes what the pool has free, and the gradient of the orbital
/// optimization needs its part: at these budgets the builders left too little,
/// and the run stopped in its first gradient, after the SCF. The energies are
/// those of an ample budget. Half of what the gradient needs alone is refused
/// before the SCF.
#[test]
fn oo_rimp2_with_rijk_leaves_its_gradient_room_or_is_refused_before_the_scf() {
    let extra = "[scf]\njk = \"rijk\"\n[mp2]\nauxbasis = \"cc-pvdz-ri\"\n";
    let energy = |out: &Output| {
        let text = String::from_utf8_lossy(&out.stdout).into_owned();
        let line = text.lines().find(|l| l.trim_start().starts_with("Total "));
        let value = line.and_then(|l| l.split_whitespace().nth(2));
        value.unwrap_or_else(|| panic!("{text}")).to_string()
    };
    for (basis, state, tight) in [(TZ, (0, 1), 0.005), (DZ, (1, 2), 0.002)] {
        let kind = "oo-rimp2";
        let ample = run_in(basis, "oo_ample", kind, state, 1.0, extra);
        assert_ran("oo-rimp2 at an ample budget", &ample);
        let short = run_in(basis, "oo_tight", kind, state, tight, extra);
        assert_ran("oo-rimp2 at a tight budget", &short);
        assert_eq!(energy(&short.0), energy(&ample.0), "{basis}");
    }
    // Exact J/K needs little beside the gradient: here `b_full` is recomputed,
    // in less room than its disk panels take.
    let exact = "[mp2]\nauxbasis = \"cc-pvdz-ri\"\n";
    let [ample, short] =
        [1.0, 0.0007].map(|b| run_in(DZ, "oo_exact", "oo-rimp2", (0, 1), b, exact));
    assert_ran("oo-rimp2 at the least budget with exact J/K", &short);
    assert_eq!(energy(&short.0), energy(&ample.0));
    let (mut mol, nbas, naux) = shapes();
    let closed =
        floor(|b| ferric_mp2::oo_rimp2::oo_ri_mp2_preflight(&mol, nbas, naux, 0, b).is_ok());
    (mol.charge, mol.multiplicity) = (1, 2);
    let open =
        floor(|b| ferric_mp2::u_oo_rimp2::u_oo_ri_mp2_preflight(&mol, nbas, naux, 0, b).is_ok());
    for (state, need) in [((0, 1), closed), ((1, 2), open)] {
        let gb = 0.5 * need as f64 / GIB;
        let (out, iters) = run_in(DZ, "oo_least", "oo-rimp2", state, gb, extra);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success() && stderr.contains("refused before the SCF"));
        assert_eq!(iters, 0, "{stderr}");
    }
}

/// The check before the SCF is the least budget that runs: just under it the run
/// is refused before the SCF, at it and just above it finishes with the energy of
/// an ample budget, on both J/K routes and in both spins. Until the open shell
/// shared its pool with the AO source, the J/K builders and the in-core ERI store,
/// it stopped after the SCF from here up to 1.8 times this budget.
#[test]
fn oo_rimp2_runs_at_the_least_budget_it_admits() {
    let (mol, nbas, naux) = shapes();
    let mut cation = mol.clone();
    (cation.charge, cation.multiplicity) = (1, 2);
    let least = [
        floor(|b| ferric_mp2::oo_rimp2::oo_ri_mp2_preflight(&mol, nbas, naux, 0, b).is_ok()),
        floor(|b| ferric_mp2::u_oo_rimp2::u_oo_ri_mp2_preflight(&cation, nbas, naux, 0, b).is_ok()),
    ];
    let energy = |out: &Output| -> f64 {
        let text = String::from_utf8_lossy(&out.stdout).into_owned();
        let line = text.lines().find(|l| l.trim_start().starts_with("Total "));
        let value = line.and_then(|l| l.split_whitespace().nth(2));
        value
            .and_then(|v| v.parse().ok())
            .unwrap_or_else(|| panic!("{text}"))
    };
    for (state, least) in [((0, 1), least[0]), ((1, 2), least[1])] {
        for jk in ["exact", "rijk"] {
            let extra = format!("[scf]\njk = \"{jk}\"\n[mp2]\nauxbasis = \"cc-pvdz-ri\"\n");
            let at = |b: f64| run_in(DZ, "oo_window", "oo-rimp2", state, b / GIB, &extra);
            let (out, iters) = at((least - 1) as f64);
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert!(stderr.contains("refused before the SCF"), "{jk}: {stderr}");
            assert_eq!(iters, 0, "{jk}: {stderr}");
            let ample = energy(&at(GIB).0);
            for scale in [1.0, 1.05, 1.15, 1.3, 1.6, 2.0] {
                let run = at((least as f64 * scale).ceil() + 1.0);
                assert_ran(
                    &format!("oo-rimp2, {jk}, {scale} of the least budget"),
                    &run,
                );
                // Direct J/K screen what the in-core store does not.
                let e = energy(&run.0);
                assert!(
                    (e - ample).abs() < 1e-7,
                    "{jk} {scale}: {e} against {ample}"
                );
            }
        }
    }
}

/// Two copied hydrogen shells, which the SCF drops, take no room in the check:
/// at a budget that holds the gradient of the 24 orbitals kept but not of 26,
/// both spins pass the check and reach the SCF, and the closed shell finishes.
#[test]
fn oo_rimp2_counts_the_orbitals_the_scf_keeps() {
    let (mut mol, kept, naux) = shapes();
    let file = std::env::temp_dir().join(format!("ferric_doubled_{}.g94", std::process::id()));
    std::fs::write(&file, ferric_testkit::lindep::doubled_cc_pvdz_g94()).expect("write the basis");
    let doubled = format!("path = {:?}", file.display().to_string());
    let extra = "[mp2]\nauxbasis = \"cc-pvdz-ri\"\n";
    let closed = |mol: &Molecule, nmo| {
        floor(|b| ferric_mp2::oo_rimp2::oo_ri_mp2_preflight(mol, nmo, naux, 0, b).is_ok())
    };
    let open = |mol: &Molecule, nmo| {
        floor(|b| ferric_mp2::u_oo_rimp2::u_oo_ri_mp2_preflight(mol, nmo, naux, 0, b).is_ok())
    };
    let gap = [closed(&mol, kept), closed(&mol, kept + 2)];
    (mol.charge, mol.multiplicity) = (1, 2);
    let gap_open = [open(&mol, kept), open(&mol, kept + 2)];
    for (state, [least, over]) in [((0, 1), gap), ((1, 2), gap_open)] {
        assert!(least < over);
        let gb = (over - 1) as f64 / GIB;
        let (out, iters) = run_in(&doubled, "oo_doubled", "oo-rimp2", state, gb, extra);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(iters > 0 && !stderr.contains("before the SCF"), "{stderr}");
        if state == (0, 1) {
            assert!(out.status.success(), "{stderr}");
        }
    }
    std::fs::remove_file(&file).expect("remove the basis file");
}
