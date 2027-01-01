//! `kind = "tda"` with `[pcm]` through the CLI binary: the solvated reference
//! SCF plus the linear-response IEF-PCM term (`book/src/19-tddft/07-pcm.md`).
//!
//! The CLI builds ferric's own cavity (110 points per sphere, point probes),
//! so the solvent SHIFT of the roots (solvated minus vacuum, each from the
//! CLI) is compared with the shift in the PySCF reference of
//! `crates/ferric-tddft/tests/validation_tddft_pcm.rs`
//! (`testdata/reference/validation/tddft_pcm/formaldehyde_6-31g.json`,
//! B3LYP), with that file's native-cavity bar `5e-3 eV + 10 %` per root plus
//! the 6-decimal print rounding of two energies. Grid and SCF fit are the
//! validation test's.
//!
//! Mutation check (applied and reverted, 2026-11-27): `run_tddft_arm` in
//! `src/tddft.rs` passing `pcm: None` to the response fails
//! `nonequilibrium_and_equilibrium_shifts_match_pyscf` on the shift of
//! root 1 (0.023 eV off, bar 0.022 eV); the stored `no_response` control puts
//! root 2 0.15 eV off.

use std::path::PathBuf;
use std::process::Command;

#[path = "support/cli_bin.rs"]
mod cli_bin;
use cli_bin::ferric_cli_bin;

const HARTREE_TO_EV: f64 = 27.211_386_245_988;
const N: usize = 5;
const SHIFT_ABS_EV: f64 = 5e-3 + 2.0 * 5e-7 * HARTREE_TO_EV;
const SHIFT_REL: f64 = 0.10;

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .to_path_buf()
}

fn reference() -> serde_json::Value {
    let p =
        workspace_root().join("testdata/reference/validation/tddft_pcm/formaldehyde_6-31g.json");
    serde_json::from_str(&std::fs::read_to_string(p).expect("reference")).unwrap()
}

fn input(extra: &str) -> String {
    format!(
        "[molecule]\nxyz = \"testdata/molecules/h2co.xyz\"\n[basis]\nname = \"6-31g\"\n\
         [method]\nkind = \"tda\"\n[tddft]\nn_roots = {N}\nxc = \"B3LYP\"\nsolver = \"davidson\"\n\
         [mp2]\nauxbasis = \"cc-pvdz-ri\"\n[dft]\ngrid_radial = 75\ngrid_angular = 110\n\
         grid_prune = \"none\"\ngrid_weight_cut = 0\n[scf]\ndf_j_aux = \"def2-universal-jkfit\"\n\
         df_k_aux = \"def2-universal-jkfit\"\nri_j_precision = \"f64\"\n\
         density_conv = 1e-8\n{extra}"
    )
}

/// Run the binary on `body`: `Ok((roots in Ha, stdout))` or `Err(stderr)`.
fn run(tag: &str, body: &str) -> Result<(Vec<f64>, String), String> {
    let root = workspace_root();
    let dir = root.join("target").join("tddft_pcm_cli_test");
    std::fs::create_dir_all(&dir).expect("create the temp dir");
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
    if !out.status.success() {
        return Err(format!(
            "{}\n{stdout}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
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
    Ok((roots, stdout))
}

fn tda(rec: &serde_json::Value) -> Vec<f64> {
    rec["singlet"]["tda"]["omega_ev"]
        .as_array()
        .unwrap()
        .iter()
        .take(N)
        .map(|x| x.as_f64().unwrap())
        .collect()
}

#[test]
fn nonequilibrium_and_equilibrium_shifts_match_pyscf() {
    let refj = reference();
    let case = &refj["cases"]["B3LYP"];
    let (vac, _) = run("vacuum", &input("")).unwrap();
    let solvated = input("[pcm]\nsolvent = \"water\"\n");
    let equilibrium = solvated.replace(
        "solver = \"davidson\"\n",
        "solver = \"davidson\"\npcm_solvation = \"equilibrium\"\n",
    );
    for (mode, body) in [("nonequilibrium", solvated), ("equilibrium", equilibrium)] {
        let (sol, stdout) = run(mode, &body).unwrap();
        let want: Vec<f64> = tda(&case[mode])
            .iter()
            .zip(tda(&case["vacuum"]))
            .map(|(s, v)| s - v)
            .collect();
        for k in 0..N {
            let got = (sol[k] - vac[k]) * HARTREE_TO_EV;
            let bar = SHIFT_ABS_EV + SHIFT_REL * want[k].abs();
            println!(
                "{mode} root {k}: CLI shift {got:+.5} PySCF {:+.5} eV",
                want[k]
            );
            assert!(
                (got - want[k]).abs() < bar,
                "{mode} root {k}: CLI shift {got:+.5} vs PySCF {:+.5} eV (bar {bar:.1e})",
                want[k]
            );
        }
        assert!(
            stdout.contains(&format!("TDDFT IEF-PCM response: {mode}")),
            "{mode}: the response line is missing\n{stdout}"
        );
    }
}

#[test]
fn pcm_response_keys_are_strict() {
    let cases = [
        (
            "numeric_no_optical",
            input("[pcm]\nepsilon = 78.4\n"),
            "eps_optical",
        ),
        (
            "optical_with_equilibrium",
            input("[pcm]\nsolvent = \"water\"\neps_optical = 1.8\n").replace(
                "solver = \"davidson\"\n",
                "solver = \"davidson\"\npcm_solvation = \"equilibrium\"\n",
            ),
            "equilibrium",
        ),
        (
            "solvation_without_pcm",
            input("").replace(
                "solver = \"davidson\"\n",
                "solver = \"davidson\"\npcm_solvation = \"equilibrium\"\n",
            ),
            "pcm_solvation needs [pcm]",
        ),
        (
            "bad_mode",
            input("[pcm]\nsolvent = \"water\"\n").replace(
                "solver = \"davidson\"\n",
                "solver = \"davidson\"\npcm_solvation = \"fast\"\n",
            ),
            "pcm_solvation",
        ),
        (
            "optical_on_rhf",
            "[molecule]\nxyz = \"testdata/molecules/h2co.xyz\"\n[basis]\nname = \"6-31g\"\n\
             [method]\nkind = \"rhf\"\n[pcm]\nsolvent = \"water\"\neps_optical = 1.8\n"
                .to_string(),
            "read by kind",
        ),
    ];
    for (tag, body, needle) in cases {
        let err = run(tag, &body).expect_err(tag);
        assert!(
            err.contains(needle),
            "{tag}: error does not name {needle:?}:\n{err}"
        );
    }
}
