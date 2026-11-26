//! `kind = "tda"` / `"tddft"` on a reference embedded in fixed charges,
//! through the CLI binary: `[external_potential]` point charges, the same
//! charges as the MM region of a `[qmmm]` PQR, and smeared charges
//! (`width`).
//!
//! The roots are compared with the PySCF `qmmm.mm_charge` reference of
//! `crates/ferric-tddft/tests/validation_tddft_embedded.rs`
//! (`testdata/reference/validation/tddft_embedded/water_6-31g.json`, B3LYP),
//! with the grid and the reference-SCF fit matched as there. The CLI prints
//! the energies in Ha to 6 decimals, so the bar is the print rounding,
//! `5e-7` Ha, plus that test's `2e-5` eV. In each case the field moves the
//! largest-shifted root by 0.41 eV or more, so a CLI that dropped the charges
//! from the reference SCF fails every case at about 1e4 bars (checked against the stored `vacuum`
//! control). Mutation check (applied and reverted, 2026-11-26): the SCF
//! lowering in `src/lib.rs` fed `external_potential = None` fails both tests
//! on the vacuum-control assertion (the roots 4.1e-7 Ha from vacuum).

use std::path::PathBuf;
use std::process::Command;

#[path = "support/cli_bin.rs"]
mod cli_bin;
use cli_bin::ferric_cli_bin;

const HARTREE_TO_EV: f64 = 27.211_386_245_988;
const BOHR_TO_ANGSTROM: f64 = 0.529_177_210_92;
const TOL_HA: f64 = 5e-7 + 2e-5 / HARTREE_TO_EV;
const N: usize = 5;

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .to_path_buf()
}

fn reference() -> serde_json::Value {
    let p = workspace_root().join("testdata/reference/validation/tddft_embedded/water_6-31g.json");
    serde_json::from_str(&std::fs::read_to_string(p).expect("reference")).unwrap()
}

fn charges(refj: &serde_json::Value, field: &str) -> Vec<[f64; 4]> {
    refj["fields"][field]["charges"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| {
            let v: Vec<f64> = c
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap())
                .collect();
            [v[0], v[1], v[2], v[3]]
        })
        .collect()
}

/// The `[tddft]`, grid and SCF keys of the validation test; `geometry` is
/// the `[molecule]` / `[qmmm]` / `[external_potential]` part.
fn input(geometry: &str) -> String {
    format!(
        "{geometry}\n[basis]\nname = \"6-31g\"\n[method]\nkind = \"tda\"\n[tddft]\nn_roots = {N}\n\
         xc = \"B3LYP\"\nsolver = \"dense\"\n[mp2]\nauxbasis = \"cc-pvdz-ri\"\n[dft]\n\
         grid_radial = 75\ngrid_angular = 110\ngrid_prune = \"none\"\ngrid_weight_cut = 0\n\
         [scf]\nri_j_precision = \"f64\"\ndensity_conv = 1e-8\n"
    )
}

/// Run the binary on `body` and return the printed roots (Ha) and stdout.
fn run(tag: &str, body: &str, files: &[(&str, String)]) -> (Vec<f64>, String) {
    let root = workspace_root();
    let dir = root
        .join("target")
        .join("tddft_external_potential_cli_test");
    std::fs::create_dir_all(&dir).expect("create the temp dir");
    for (name, text) in files {
        std::fs::write(dir.join(name), text).expect("write fixture");
    }
    let toml = dir.join(format!("{tag}.toml"));
    std::fs::write(&toml, body).expect("write temp toml");
    let out = Command::new(ferric_cli_bin())
        .arg(&toml)
        .arg("--no-json")
        .current_dir(&root)
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("RAYON_NUM_THREADS", "4")
        .output()
        .expect("run ferric-cli");
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    assert!(
        out.status.success(),
        "{tag}: {}\n{stdout}",
        String::from_utf8_lossy(&out.stderr)
    );
    let roots: Vec<f64> = stdout
        .lines()
        .skip_while(|l| !l.contains("Energy (Ha)"))
        .skip(1)
        .map_while(|l| {
            let f: Vec<&str> = l.split_whitespace().collect();
            (f.len() == 6 && f[0].parse::<usize>().is_ok()).then(|| f[1].parse::<f64>().unwrap())
        })
        .collect();
    assert_eq!(roots.len(), N, "{tag}: roots not found in\n{stdout}");
    (roots, stdout)
}

fn check(tag: &str, roots: &[f64], stdout: &str, refj: &serde_json::Value, field: &str) {
    let rec = &refj["cases"]["B3LYP"]["fields"][field];
    let want: Vec<f64> = rec["singlet"]["tda"]["omega_ha"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect();
    let vacuum: Vec<f64> = rec["controls"]["vacuum"]["omega_ev"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap() / HARTREE_TO_EV)
        .collect();
    let dev = (0..N)
        .map(|k| (roots[k] - want[k]).abs())
        .fold(0.0, f64::max);
    let off_vacuum = (0..N)
        .map(|k| (roots[k] - vacuum[k]).abs())
        .fold(0.0, f64::max);
    println!("{tag}: max |d| {dev:.2e} Ha, {off_vacuum:.2e} Ha from the vacuum roots");
    assert!(
        off_vacuum > 100.0 * TOL_HA,
        "{tag}: the roots sit {off_vacuum:.2e} Ha from the vacuum control: the charges did \
         not reach the reference SCF"
    );
    assert!(dev < TOL_HA, "{tag}: {dev:.2e} Ha off PySCF mm_charge");
    assert!(
        stdout.contains("external-potential"),
        "{tag}: the certificate does not record the embedding\n{stdout}"
    );
}

const WATER: &str = "[molecule]\nxyz = \"testdata/molecules/water.xyz\"\n";

#[test]
fn external_potential_point_and_smeared_charges_match_pyscf() {
    let refj = reference();
    for (field, width) in [("tip3p_1", None), ("smeared_1", Some(1.0))] {
        let mut geo = WATER.to_string();
        for [q, x, y, z] in charges(&refj, field) {
            geo += &format!(
                "[[external_potential.point_charges]]\nq = {q:?}\nx = {x:?}\ny = {y:?}\nz = {z:?}\n"
            );
            if let Some(w) = width {
                geo += &format!("width = {w:?}\n");
            }
        }
        let (roots, stdout) = run(field, &input(&geo), &[]);
        check(field, &roots, &stdout, &refj, field);
    }
}

#[test]
fn qmmm_mm_charges_match_pyscf() {
    let refj = reference();
    let mut pqr = String::new();
    let water = [
        ("O", 0.0, 0.0, 0.117790),
        ("H", 0.0, 0.755453, -0.471161),
        ("H", 0.0, -0.755453, -0.471161),
    ];
    for (i, (el, x, y, z)) in water.iter().enumerate() {
        pqr += &format!("ATOM {} {el} QM 1 {x:?} {y:?} {z:?} 0.0 0.0\n", i + 1);
    }
    for (i, [q, x, y, z]) in charges(&refj, "tip3p_1").into_iter().enumerate() {
        let el = if i == 0 { "O" } else { "H" };
        let [x, y, z] = [x, y, z].map(|c| c * BOHR_TO_ANGSTROM);
        pqr += &format!("ATOM {} {el} WAT 2 {x:?} {y:?} {z:?} {q:?} 0.0\n", i + 4);
    }
    let geo = format!(
        "{WATER}[qmmm]\npqr = \"target/tddft_external_potential_cli_test/water_tip3p.pqr\"\n\
         qm_indices = [0, 1, 2]\n"
    );
    let (roots, stdout) = run("qmmm", &input(&geo), &[("water_tip3p.pqr", pqr)]);
    check("qmmm", &roots, &stdout, &refj, "tip3p_1");
}

/// `[cosmo]` on `tda`/`tddft` is refused before the SCF, as `[pcm]` is: the
/// solvent's response term is not in A and B.
#[test]
fn cosmo_with_linear_response_is_refused() {
    let root = workspace_root();
    let dir = root
        .join("target")
        .join("tddft_external_potential_cli_test");
    std::fs::create_dir_all(&dir).expect("create the temp dir");
    for kind in ["tda", "tddft"] {
        let toml = dir.join(format!("cosmo_{kind}.toml"));
        std::fs::write(
            &toml,
            format!(
                "{WATER}[basis]\nname = \"sto-3g\"\n[method]\nkind = \"{kind}\"\n\
                 [cosmo]\nepsilon = 78.4\n"
            ),
        )
        .expect("write temp toml");
        let out = Command::new(ferric_cli_bin())
            .arg(&toml)
            .arg("--no-json")
            .current_dir(&root)
            .output()
            .expect("run ferric-cli");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "{kind}: [cosmo] ran");
        assert!(
            stderr.contains("[cosmo] is not supported with method.kind")
                && stderr.contains("no solvent response term"),
            "{kind}: {stderr}"
        );
    }
}
