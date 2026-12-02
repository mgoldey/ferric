//! `[optimize] cell = "full" | "isotropic"`: the variable-cell optimization of a
//! periodic cell, driven by the analytic stress (`ferric_pbc::cellopt`).
//!
//! What is anchored against what (every number is ferric's OWN energy through
//! the real `ferric-cli` binary; nothing here is a fixture of the answer):
//!
//! * GRADIENT ANCHOR (any point, Gamma point and a k mesh): after a few steps
//!   the run log carries the optimizer vector `x = [r~, cell DOFs]` and the
//!   composite enthalpy gradient `dH/dx` it followed. Central finite
//!   differences of `H(x) = E + P Omega` built from `task = "energy"` runs of
//!   the deformed cell `lattice(F) , positions F r~` (`CellCoords::physical`)
//!   must reproduce it on every degree of freedom, atoms and the six strain
//!   components, at `F` away from `I` and `P != 0`. This is the end-to-end
//!   check of `Omega sigma F^-T`, `F^T dE/dr` and `P Omega F^-T` through the
//!   CLI's stress and force.
//! * STATIONARY ANCHOR (relaxed cell): a converged run has `max|dH/dx|`, the
//!   force and `max|sigma + P I|` under their thresholds; INDEPENDENT energies of
//!   the relaxed cell at `+/-` strains in all six Voigt directions and `+/-` atom
//!   displacements are not below the relaxed enthalpy beyond the quadratic
//!   tolerance, and their central FD of `H` is ~ 0. A run with `P = 20 GPa`
//!   shrinks the volume and ends at `sigma = -P I`.
//! * MUTANTS (`FERRIC_TEST_CELL_GRAD_MUTATION`, the test-only twin of
//!   `ferric_pbc::cellopt::CellGradMutation`): each of the four defects is run
//!   through the binary; the gradient anchor fails for every one, and the
//!   stationary anchor fails for the two that move the stationary point (the
//!   sign of sigma and the pressure term; `F^-T` and the atom map `F^T` are
//!   invertible factors of the gradient, so they change the PATH, not the
//!   stationary point: said by the numbers below, not hidden).
//! * SMOOTHNESS: the energy along a strain path of fresh cells has no jump at
//!   the optimizer's step sizes, and the analytic stress is its slope.
//! * `cell = "fixed"` and the absent key are the fixed-lattice optimizer, bit
//!   for bit, with every cell-only key refused where it would be ignored.
//!
//! Systems: a He crystal on a [2,2,2] Gamma-centred mesh (one atom: the cell
//! degrees of freedom only; closed shell, a genuine minimum at 3.2 Angstrom and a
//! stiff repulsive wall under pressure) and an H2 molecule at the Gamma point
//! (atoms plus cell, used where no minimum is needed: the Gamma point alone has
//! none for a molecular crystal, its band-bottom sampling attracts at every
//! volume). STO-3G, LDA, dense J/K, `omega` fixed so every energy of one
//! surface is built identically.

use ferric_core::units::{ANGSTROM_TO_BOHR, HARTREE_PER_BOHR3_TO_GPA};
use ferric_pbc::cellopt::{CellCoords, CellGradMutation, CellMode, Mat3};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

#[path = "support/cli_bin.rs"]
mod cli_bin;
use cli_bin::ferric_cli_bin;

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
        .expect("workspace root")
        .to_path_buf()
}

fn scratch(tag: &str) -> PathBuf {
    // Per process, so two invocations of this binary never share a run log.
    let d = workspace_root()
        .join("target")
        .join("periodic_cell_relax")
        .join(format!("{}-{tag}", std::process::id()));
    std::fs::create_dir_all(&d).expect("scratch dir");
    d
}

/// A fixture: atoms (Bohr), the lattice (Bohr, rows) and the run's
/// Kohn-Sham settings.
#[derive(Clone)]
struct Fix {
    atoms: Vec<(&'static str, [f64; 3])>,
    lattice: Mat3,
    kmesh: Option<[usize; 3]>,
}

impl Fix {
    /// One He atom on a [2,2,2] mesh, a sheared cell near the pressure-free
    /// minimum scaled by `s`.
    fn he(s: f64) -> Self {
        let l: Mat3 = [[5.9, 0.0, 0.0], [0.7, 6.1, 0.0], [0.5, 0.4, 6.3]];
        let mut lat = l;
        for v in lat.iter_mut().flatten() {
            *v *= s;
        }
        Fix {
            atoms: vec![("He", [0.0, 0.0, 0.0])],
            lattice: lat,
            kmesh: Some([2, 2, 2]),
        }
    }

    /// One H2 molecule (off axis) in a 6.5 Bohr triclinic cell at the Gamma point.
    fn h2() -> Self {
        Fix {
            atoms: vec![("H", [0.2, 0.3, 0.4]), ("H", [1.0, 0.8, 1.7])],
            lattice: [[6.5, 0.0, 0.0], [0.4, 6.7, 0.0], [0.3, 0.5, 7.0]],
            kmesh: None,
        }
    }

    fn xyz(&self, positions: &[f64]) -> String {
        let mut s = format!("{}\nfixture\n", self.atoms.len());
        for (i, (sym, _)) in self.atoms.iter().enumerate() {
            s.push_str(&format!(
                "{sym} {:.15} {:.15} {:.15}\n",
                positions[3 * i] / ANGSTROM_TO_BOHR,
                positions[3 * i + 1] / ANGSTROM_TO_BOHR,
                positions[3 * i + 2] / ANGSTROM_TO_BOHR
            ));
        }
        s
    }

    fn positions(&self) -> Vec<f64> {
        self.atoms.iter().flat_map(|(_, p)| *p).collect()
    }

    /// The input of a run at `lattice` / `positions`; `body` is the `[method]
    /// task` and the trailing sections.
    fn toml(
        &self,
        tag: &str,
        lattice: &Mat3,
        positions: &[f64],
        task: &str,
        extra: &str,
    ) -> PathBuf {
        let dir = scratch(tag);
        std::fs::write(dir.join("m.xyz"), self.xyz(positions)).unwrap();
        let km = self
            .kmesh
            .map(|k| format!("kmesh = [{}, {}, {}]\n", k[0], k[1], k[2]))
            .unwrap_or_default();
        let lat = format!(
            "[[{:.16e}, {:.16e}, {:.16e}], [{:.16e}, {:.16e}, {:.16e}], [{:.16e}, {:.16e}, {:.16e}]]",
            lattice[0][0],
            lattice[0][1],
            lattice[0][2],
            lattice[1][0],
            lattice[1][1],
            lattice[1][2],
            lattice[2][0],
            lattice[2][1],
            lattice[2][2]
        );
        let t = format!(
            r#"[molecule]
xyz = "{xyz}"
[basis]
name = "sto-3g"
[method]
kind = "ksdft"
task = "{task}"
[dft]
functional = "LDA"
[scf]
{scf}
[cell]
unit = "bohr"
lattice = {lat}
{km}{grad}exxdiv = "ewald"
omega = 0.8
jk = "dense"
n_radial = 30
n_angular = 50
neighbour_switch = 2.0
[output]
json = "{json}"
{extra}
"#,
            xyz = dir.join("m.xyz").display(),
            task = task,
            scf = if self.kmesh.is_some() {
                "energy_conv = 1e-12"
            } else {
                "density_conv = 1e-12"
            },
            lat = lat,
            km = km,
            grad = if self.kmesh.is_some() {
                "grad_conv = 1e-10\n"
            } else {
                ""
            },
            json = dir.join("run.jsonl").display(),
            extra = extra,
        );
        let path = dir.join("in.toml");
        std::fs::write(&path, t).unwrap();
        path
    }
}

fn run(toml: &Path, env: &[(&str, &str)]) -> Output {
    let mut c = Command::new(ferric_cli_bin());
    c.arg(toml)
        .current_dir(workspace_root())
        .env("OPENBLAS_NUM_THREADS", "1");
    for (k, v) in env {
        c.env(k, v);
    }
    c.output().expect("run ferric-cli")
}

/// The `run_end` record of `toml`'s run log (full-precision floats).
fn run_end(toml: &Path, o: &Output) -> serde_json::Value {
    let log = toml.with_file_name("run.jsonl");
    let text = std::fs::read_to_string(&log).unwrap_or_else(|e| {
        panic!(
            "no run log {log:?}: {e}\n{}\n{}",
            String::from_utf8_lossy(&o.stdout),
            String::from_utf8_lossy(&o.stderr)
        )
    });
    for line in text.lines() {
        let v: serde_json::Value = serde_json::from_str(line).unwrap();
        if v.get("record").and_then(|r| r.as_str()) == Some("run_end") {
            return v;
        }
    }
    panic!("no run_end in {text}");
}

fn floats(v: &serde_json::Value) -> Vec<f64> {
    v.as_array()
        .unwrap_or_else(|| panic!("not an array: {v}"))
        .iter()
        .flat_map(|x| {
            if x.is_array() {
                floats(x)
            } else {
                vec![x.as_f64().expect("number")]
            }
        })
        .collect()
}

fn mat3(v: &serde_json::Value) -> Mat3 {
    let f = floats(v);
    [[f[0], f[1], f[2]], [f[3], f[4], f[5]], [f[6], f[7], f[8]]]
}

fn extra<'a>(end: &'a serde_json::Value, key: &str) -> &'a serde_json::Value {
    end.get("extra")
        .and_then(|e| e.get(key))
        .or_else(|| end.get(key))
        .unwrap_or_else(|| panic!("run_end has no {key}: {end}"))
}

/// Energy (Hartree per cell) of `fix` at a deformed cell, through the CLI.
fn energy_at(fix: &Fix, tag: &str, lattice: &Mat3, positions: &[f64]) -> f64 {
    let toml = fix.toml(tag, lattice, positions, "energy", "");
    let o = run(&toml, &[]);
    assert!(
        o.status.success(),
        "{tag}: {}\n{}",
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    );
    let end = run_end(&toml, &o);
    end.get("energy")
        .and_then(|e| e.as_f64())
        .unwrap_or_else(|| panic!("no energy in {end}"))
}

fn det(m: &Mat3) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

/// `H(x) = E + P Omega` through the CLI at the deformed cell of `x`.
fn enthalpy_at(fix: &Fix, cc: &CellCoords, tag: &str, x: &[f64], p_au: f64) -> f64 {
    let at = cc.physical(x).expect("physical");
    let e = energy_at(fix, tag, &at.lattice, &at.positions);
    CellCoords::enthalpy(e, p_au, det(&at.lattice).abs())
}

fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |m, x| {
        if x.is_finite() {
            m.max(x.abs())
        } else {
            f64::INFINITY
        }
    })
}

/// What one optimization run logged.
struct Relaxed {
    x: Vec<f64>,
    g_h: Vec<f64>,
    de_dr: Vec<f64>,
    sigma: Mat3,
    lattice: Mat3,
    volume: f64,
    residual_gpa: f64,
    converged: bool,
    out: String,
}

fn relax(fix: &Fix, tag: &str, optimize: &str, env: &[(&str, &str)]) -> Relaxed {
    let toml = fix.toml(tag, &fix.lattice, &fix.positions(), "optimize", optimize);
    let o = run(&toml, env);
    let out = String::from_utf8_lossy(&o.stdout).into_owned();
    assert!(
        o.status.success(),
        "{tag}: ferric-cli failed\n{out}\n{}",
        String::from_utf8_lossy(&o.stderr)
    );
    let end = run_end(&toml, &o);
    Relaxed {
        x: floats(extra(&end, "final_optimizer_vector")),
        g_h: floats(extra(&end, "final_enthalpy_gradient")),
        de_dr: floats(extra(&end, "final_gradient_hartree_per_bohr")),
        sigma: mat3(extra(&end, "final_stress_hartree_per_bohr3")),
        lattice: mat3(extra(&end, "final_lattice_bohr")),
        volume: extra(&end, "final_volume_bohr3").as_f64().unwrap(),
        residual_gpa: extra(&end, "final_stress_residual_gpa").as_f64().unwrap(),
        converged: end["converged"].as_bool().unwrap_or(false)
            || end["status"].as_str() == Some("converged"),
        out,
    }
}

const GPA: f64 = HARTREE_PER_BOHR3_TO_GPA;

/// Central FD of `H` on every optimizer degree of freedom at `x`.
fn fd_gradient(fix: &Fix, cc: &CellCoords, tag: &str, x: &[f64], p_au: f64, h: f64) -> Vec<f64> {
    (0..x.len())
        .map(|k| {
            let (mut xp, mut xm) = (x.to_vec(), x.to_vec());
            xp[k] += h;
            xm[k] -= h;
            let hp = enthalpy_at(fix, cc, &format!("{tag}-p{k}"), &xp, p_au);
            let hm = enthalpy_at(fix, cc, &format!("{tag}-m{k}"), &xm, p_au);
            (hp - hm) / (2.0 * h)
        })
        .collect()
}

fn diff(a: &[f64], b: &[f64]) -> f64 {
    max_abs(&a.iter().zip(b).map(|(u, v)| u - v).collect::<Vec<_>>())
}

// ---------------------------------------------------------------------------
// The tests are appended below.
// ---------------------------------------------------------------------------

/// Loose search settings that take `n` large fixed steps: the run stops
/// unconverged at a cell well away from `F = I`, where the gradient is not zero.
fn wandering(n: usize, pressure_gpa: f64) -> String {
    format!(
        "[optimize]\ncell = \"full\"\npressure = {pressure_gpa}\nmax_steps = {n}\n\
         trust_update = \"fixed\"\ntrust_radius = 0.3\ninitial_hessian = \"simple\"\n"
    )
}

/// The optimizer vector of a logged run, its strain `e = F - I` and a check
/// that the logged lattice is the library's deformed lattice of `x`.
fn check_state(fix: &Fix, r: &Relaxed) -> (CellCoords, f64) {
    let cc = CellCoords::new(CellMode::Full, fix.lattice, fix.atoms.len()).unwrap();
    let at = cc.physical(&r.x).unwrap();
    for i in 0..3 {
        for j in 0..3 {
            assert!(
                (at.lattice[i][j] - r.lattice[i][j]).abs() < 1e-12,
                "logged lattice is not the deformed lattice of the logged vector"
            );
        }
    }
    assert!((at.volume - r.volume).abs() < 1e-9 * at.volume);
    let e_max = (0..3)
        .flat_map(|i| (0..3).map(move |j| (i, j)))
        .map(|(i, j)| (at.f[i][j] - if i == j { 1.0 } else { 0.0 }).abs())
        .fold(0.0_f64, f64::max);
    (cc, e_max)
}

/// The composite gradient of the library from the logged force and stress.
fn library_gradient(
    cc: &CellCoords,
    r: &Relaxed,
    p_au: f64,
    m: Option<CellGradMutation>,
) -> Vec<f64> {
    let at = cc.physical(&r.x).unwrap();
    cc.gradient_with(&at, &r.de_dr, &r.sigma, p_au, m).unwrap()
}

const P_GPA: f64 = 20.0;

#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn cell_gradient_equals_fd_of_cli_enthalpy_at_the_gamma_point() {
    let fix = Fix::h2();
    let p_au = P_GPA / GPA;
    let r = relax(&fix, "gamma-fd-run", &wandering(3, P_GPA), &[]);
    let (cc, e_max) = check_state(&fix, &r);
    eprintln!(
        "Gamma H2: max |F - I| = {e_max:.4}, steps printed:\n{}",
        r.out
    );
    assert!(
        e_max > 0.03,
        "the anchor must sit away from F = I ({e_max})"
    );
    // CLI == library, bit for bit through the run log.
    let lib = library_gradient(&cc, &r, p_au, None);
    assert_eq!(lib, r.g_h, "CLI composite gradient vs library");
    let fd = fd_gradient(&fix, &cc, "gamma-fd", &r.x, p_au, 2e-3);
    let d = diff(&fd, &r.g_h);
    eprintln!(
        "Gamma: max|g| = {:.3e}; CLI gradient vs CLI-energy FD: {d:.3e}",
        max_abs(&r.g_h)
    );
    for (k, (a, b)) in r.g_h.iter().zip(&fd).enumerate() {
        eprintln!(
            "  dof {k:2}: CLI {a:+.9e}  FD {b:+.9e}  diff {:+.2e}",
            a - b
        );
    }
    assert!(max_abs(&r.g_h) > 1e-3, "trivial anchor");
    assert!(d < 2e-6, "{d:e}\nFD {fd:?}\nCLI {:?}", r.g_h);
}

// ---------------------------------------------------------------------------
// Relaxed cells (He crystal on a [2,2,2] mesh).
// ---------------------------------------------------------------------------

/// `[optimize]` of a He relaxation: tight enough that the stress test, not
/// the force test, decides (a He cell is soft: `Omega^(2/3) sigma` is small).
fn he_opts(mode: &str, pressure_gpa: f64, max_steps: usize) -> String {
    format!(
        "[optimize]\ncell = \"{mode}\"\npressure = {pressure_gpa}\nstress_thresh = 0.1\n\
         max_steps = {max_steps}\ng_max_thresh = 4.5e-4\ng_rms_thresh = 3.0e-4\n"
    )
}

/// The independent stationarity check at a relaxed cell: single-point
/// energies (CLI, `task = "energy"`) at the relaxed lattice strained by
/// `+/- h` in each of the six Voigt directions (lattice rows and atoms moved
/// together, fractional coordinates fixed) of size `h` (a strain step of
/// `h L` Bohr in the cell coordinate).
fn voigt_scan(fix: &Fix, tag: &str, r: &Relaxed, p_au: f64, h: f64) -> VoigtScan {
    let pos: Vec<f64> = CellCoords::new(CellMode::Full, fix.lattice, fix.atoms.len())
        .unwrap()
        .physical(&r.x)
        .unwrap()
        .positions;
    let cc = CellCoords::new(CellMode::Full, r.lattice, fix.atoms.len()).unwrap();
    let x0 = cc.initial(&pos).unwrap();
    let h0 = enthalpy_at(fix, &cc, &format!("{tag}-0"), &x0, p_au);
    let n = 3 * fix.atoms.len();
    let dx = h * cc.length();
    let mut out = VoigtScan {
        dx,
        fd: Vec::new(),
        d2: Vec::new(),
        lowest_rise: f64::INFINITY,
    };
    for k in n..x0.len() {
        let (mut xp, mut xm) = (x0.clone(), x0.clone());
        xp[k] += dx;
        xm[k] -= dx;
        let hp = enthalpy_at(fix, &cc, &format!("{tag}-p{k}"), &xp, p_au);
        let hm = enthalpy_at(fix, &cc, &format!("{tag}-m{k}"), &xm, p_au);
        out.fd.push((hp - hm) / (2.0 * dx));
        out.d2.push((hp + hm - 2.0 * h0) / (dx * dx));
        out.lowest_rise = out.lowest_rise.min(hp - h0).min(hm - h0);
    }
    out
}

/// What [`voigt_scan`] measured: central FD of `H` per DOF (Hartree/Bohr), its
/// second difference, the lowest rise `H(+-dx) - H(0)` over every DOF and
/// direction, and the step `dx` (Bohr).
struct VoigtScan {
    dx: f64,
    fd: Vec<f64>,
    d2: Vec<f64>,
    lowest_rise: f64,
}

fn assert_relaxed(fix: &Fix, tag: &str, r: &Relaxed, p_gpa: f64, thresh_gpa: f64) {
    assert!(r.converged, "{tag} did not converge:\n{}", r.out);
    assert!(
        r.residual_gpa < thresh_gpa,
        "{tag}: max|sigma+P| = {} GPa",
        r.residual_gpa
    );
    let sym = |a: usize, b: usize| 0.5 * (r.sigma[a][b] + r.sigma[b][a]) * GPA;
    for a in 0..3 {
        for b in 0..3 {
            let want = if a == b { -p_gpa } else { 0.0 };
            assert!(
                (sym(a, b) - want).abs() < thresh_gpa,
                "{tag}: sigma[{a}][{b}] = {} GPa, wanted {want}",
                sym(a, b)
            );
        }
    }
    assert!(
        max_abs(&r.g_h) < 4.5e-4,
        "{tag}: max|dH/dx| = {:e}",
        max_abs(&r.g_h)
    );
    let p_au = p_gpa / GPA;
    let scan = voigt_scan(fix, &format!("{tag}-voigt"), r, p_au, 0.01);
    eprintln!(
        "{tag}: Voigt central FD of H (Hartree/Bohr) = {:?}\n{tag}: second differences = {:?}\n\
         {tag}: lowest H(+-dx) - H(0) = {:.3e} Hartree at dx = {:.4} Bohr",
        scan.fd, scan.d2, scan.lowest_rise, scan.dx
    );
    // Stationary: the central FD of H in all six directions is below the
    // gradient threshold.
    for (k, g) in scan.fd.iter().enumerate() {
        assert!(
            g.abs() < 4.5e-4,
            "{tag}: dH/dx[{k}] = {g:e} Hartree/Bohr, not stationary"
        );
    }
    // A minimum within the thresholds: the enthalpy is not lower at +/- strain
    // than the relaxed one by more than the gradient threshold allows over the
    // step (a residual gradient g lowers H by g dx; the curvature term is
    // positive for a minimum), plus the noise of the energies (1e-9).
    let tol = 4.5e-4 * scan.dx + 1e-9;
    assert!(
        scan.lowest_rise > -tol,
        "{tag}: H falls by {:e} (> {tol:e}) along a strain of the relaxed cell",
        -scan.lowest_rise
    );
}

#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn relaxed_he_cell_under_pressure_is_stationary_and_shrinks() {
    let fix = Fix::he(1.0);
    let v0 = det(&fix.lattice).abs();
    let r = relax(&fix, "he-full-p", &he_opts("full", P_GPA, 60), &[]);
    eprintln!("{}", r.out);
    assert_relaxed(&fix, "he-full-p", &r, P_GPA, 0.1);
    assert!(r.volume < v0, "volume {} must shrink from {v0}", r.volume);
    eprintln!(
        "He full, P = {P_GPA} GPa: volume {v0:.3} -> {:.3} Bohr^3",
        r.volume
    );
}

#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn isotropic_he_cell_keeps_its_shape_and_balances_the_pressure() {
    let fix = Fix::he(0.8);
    let r = relax(&fix, "he-iso-p", &he_opts("isotropic", P_GPA, 40), &[]);
    eprintln!("{}", r.out);
    assert!(r.converged, "{}", r.out);
    // The shape is the initial one scaled: every lattice row is `s` times its input row.
    let s = r.lattice[0][0] / fix.lattice[0][0];
    for i in 0..3 {
        for j in 0..3 {
            assert!(
                (r.lattice[i][j] - s * fix.lattice[i][j]).abs() < 1e-9,
                "row {i} col {j}: isotropic mode changed the cell shape"
            );
        }
    }
    // The pressure balances: -tr(sigma)/3 = P (the deviatoric stress is not zero:
    // the shape did not move).
    let p_cell = -(r.sigma[0][0] + r.sigma[1][1] + r.sigma[2][2]) / 3.0 * GPA;
    eprintln!(
        "isotropic: s = {s:.6}, pressure {p_cell:.6} GPa, volume {:.4}",
        r.volume
    );
    assert!((p_cell - P_GPA).abs() < 0.1, "{p_cell}");
    assert!(r.residual_gpa < 0.1, "residual {}", r.residual_gpa);
    assert!(r.volume < det(&fix.lattice).abs(), "the volume must shrink");
    // Independent: FD of H(s) around the relaxed scale through CLI energies is ~0 and a minimum.
    let cc = CellCoords::new(CellMode::Isotropic, r.lattice, 1).unwrap();
    let p_au = P_GPA / GPA;
    let x0 = cc.initial(&fix.positions()).unwrap();
    let h0 = enthalpy_at(&fix, &cc, "he-iso-p-0", &x0, p_au);
    let dx = 0.01 * cc.length();
    let (mut xp, mut xm) = (x0.clone(), x0.clone());
    xp[3] += dx;
    xm[3] -= dx;
    let hp = enthalpy_at(&fix, &cc, "he-iso-p-p", &xp, p_au);
    let hm = enthalpy_at(&fix, &cc, "he-iso-p-m", &xm, p_au);
    let g = (hp - hm) / (2.0 * dx);
    let c = (hp + hm - 2.0 * h0) / (dx * dx);
    eprintln!("isotropic FD dH/dx = {g:.3e} Hartree/Bohr, curvature {c:.3e}");
    assert!(g.abs() < 4.5e-4, "{g:e}");
    assert!(c > 0.0, "{c:e}");
}

#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn zero_pressure_he_cell_relaxes_to_zero_stress() {
    let fix = Fix::he(0.62);
    let r = relax(&fix, "he-full-0", &he_opts("full", 0.0, 60), &[]);
    eprintln!("{}", r.out);
    assert_relaxed(&fix, "he-full-0", &r, 0.0, 0.1);
    assert!(
        r.volume > det(&fix.lattice).abs(),
        "a compressed cell must expand"
    );
}

/// A deliberate defect through the binary. The gradient it followed is
/// compared with the library's clean composite gradient at the SAME logged
/// state (force and stress are mutation-independent): they must differ.
fn mutant_gradient_gap(fix: &Fix, tag: &str, name: &str, m: CellGradMutation, p_gpa: f64) -> f64 {
    let r = relax(
        fix,
        tag,
        &wandering(3, p_gpa),
        &[("FERRIC_TEST_CELL_GRAD_MUTATION", name)],
    );
    assert!(
        r.out.contains("TEST HOOK"),
        "the hook must announce itself:\n{}",
        r.out
    );
    let (cc, _) = check_state(fix, &r);
    let clean = library_gradient(&cc, &r, p_gpa / GPA, None);
    let mutated = library_gradient(&cc, &r, p_gpa / GPA, Some(m));
    assert_eq!(
        mutated, r.g_h,
        "{name}: the binary followed the {name} gradient"
    );
    diff(&clean, &r.g_h)
}

#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn each_gradient_mutant_misses_the_clean_gradient_through_the_binary() {
    let fix = Fix::h2();
    for (name, m) in [
        ("sigma-sign", CellGradMutation::SigmaSign),
        ("no-finvt", CellGradMutation::NoFInvT),
        ("no-pressure", CellGradMutation::NoPressure),
        ("atoms-unmapped", CellGradMutation::AtomsUnmapped),
    ] {
        let gap = mutant_gradient_gap(&fix, &format!("mut-{name}"), name, m, P_GPA);
        eprintln!(
            "mutant {name}: |g_mutant - g_clean| = {gap:.3e} (the clean gradient agrees with the \
             CLI-energy FD to 2e-7)"
        );
        // The atom map F^T differs from the identity by the strain of the
        // wandering cell (0.06 here) times a force of order 1e-2: 1e-4, still
        // 500x the clean-vs-FD agreement.
        assert!(gap > 5e-5, "{name}: {gap:e}");
    }
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn sign_and_pressure_mutants_do_not_reach_the_relaxed_cell() {
    // Same run as `relaxed_he_cell_under_pressure_is_stationary_and_shrinks`,
    // with the two defects that move the stationary point: neither ends at
    // sigma = -P I within the threshold.
    let fix = Fix::he(0.62);
    // Clean control: the same start, pressure and step budget without a defect.
    // It must complete (no error), so a failure of a mutant below is the
    // mutation's, and it sets the residual the mutants must not reach.
    let clean_toml = fix.toml(
        "he-mut-clean",
        &fix.lattice,
        &fix.positions(),
        "optimize",
        &he_opts("full", P_GPA, 25),
    );
    let clean = run(&clean_toml, &[]);
    assert!(
        clean.status.success(),
        "clean control failed: {}",
        String::from_utf8_lossy(&clean.stderr)
    );
    let clean_resid = extra(&run_end(&clean_toml, &clean), "final_stress_residual_gpa")
        .as_f64()
        .unwrap();
    eprintln!("clean control: max|sigma + P| = {clean_resid:.3} GPa");
    for name in ["sigma-sign", "no-pressure"] {
        let toml = fix.toml(
            &format!("he-mut-{name}"),
            &fix.lattice,
            &fix.positions(),
            "optimize",
            &he_opts("full", P_GPA, 25),
        );
        let o = run(&toml, &[("FERRIC_TEST_CELL_GRAD_MUTATION", name)]);
        let out = String::from_utf8_lossy(&o.stdout);
        // The defect must have run: the hook announces itself and the search
        // evaluated at least one cell (an unrelated early CLI error is not a
        // caught mutant).
        assert!(
            out.contains("TEST HOOK"),
            "{name}: the mutation did not run\n{out}"
        );
        assert!(
            out.contains("eval   0:"),
            "{name}: no cell was evaluated\n{out}"
        );
        if !o.status.success() {
            // A defective gradient may also drive the search into a failure;
            // only the numerical ones it can cause count.
            let err = String::from_utf8_lossy(&o.stderr);
            eprintln!("{name}: the run failed ({})", err.trim());
            assert!(
                err.contains("collapsed the cell")
                    || err.contains("SCF did not converge")
                    || err.contains("outside the XC grid's held image cutoff"),
                "{name}: an unrelated failure: {err}"
            );
            continue;
        }
        let end = run_end(&toml, &o);
        let resid = extra(&end, "final_stress_residual_gpa").as_f64().unwrap();
        let conv = end["converged"].as_bool() == Some(true);
        eprintln!("{name}: converged {conv}, max|sigma + P| = {resid:.3} GPa\n{out}");
        assert!(!(conv && resid < 0.1), "{name} reached the relaxed cell");
        assert!(resid > 0.1, "{name}: residual {resid}");
        assert!(
            resid > clean_resid,
            "{name}: residual {resid} not above the clean control's {clean_resid}"
        );
    }
}

#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn energy_along_a_strain_path_has_no_step() {
    // E(t) of fresh cells (`Cell::new` at every point, as every optimizer step
    // builds one) along a strain of the xx component, at the step sizes the
    // optimizer takes (a trust radius of 0.1 Bohr in a 6 Bohr cell is 1.7 %).
    let fix = Fix::he(0.9);
    let n = 17usize;
    let h = 0.0025;
    let pos = fix.positions();
    let e: Vec<f64> = (0..n)
        .map(|i| {
            let t = (i as f64 - (n / 2) as f64) * h;
            let mut lat = fix.lattice;
            for row in lat.iter_mut() {
                row[0] += t * row[0];
            }
            energy_at(&fix, &format!("path-{i}"), &lat, &pos)
        })
        .collect();
    // Fourth differences vanish for a smooth E at this h except for E'''' h^4;
    // a step of size j shows up as ~ 6 j.
    let d4: Vec<f64> = (0..n - 4)
        .map(|i| e[i] - 4.0 * e[i + 1] + 6.0 * e[i + 2] - 4.0 * e[i + 3] + e[i + 4])
        .collect();
    let worst = max_abs(&d4);
    eprintln!("E(t): {e:?}\nfourth differences: {d4:?}\nmax = {worst:.3e}");
    assert!(worst < 1e-7, "a step in E along the strain path: {worst:e}");
    // The analytic stress is the slope of the same surface.
    let toml = fix.toml("path-stress", &fix.lattice, &pos, "energy", "");
    let stress_toml = {
        let t = std::fs::read_to_string(&toml).unwrap();
        let t = t.replace("n_angular = 50", "n_angular = 50\nstress = true");
        let p = toml.with_file_name("in-stress.toml");
        std::fs::write(&p, t).unwrap();
        p
    };
    let o = run(&stress_toml, &[]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let end = run_end(&stress_toml, &o);
    let sigma = mat3(extra(&end, "stress_hartree_per_bohr3"));
    let omega = det(&fix.lattice).abs();
    let slope = (e[n / 2 + 1] - e[n / 2 - 1]) / (2.0 * h);
    let fd4 = (8.0 * (e[n / 2 + 1] - e[n / 2 - 1]) - (e[n / 2 + 2] - e[n / 2 - 2])) / (12.0 * h);
    eprintln!(
        "dE/d eps_xx: 5-point FD {fd4:.9e}, 3-point {slope:.9e}, Omega sigma_xx {:.9e}",
        omega * sigma[0][0]
    );
    assert!(
        (fd4 - omega * sigma[0][0]).abs() < 2e-6,
        "{fd4} vs {}",
        omega * sigma[0][0]
    );
}

/// Baseline numbers of `examples/h2-cell-rks-opt.toml` (the Gamma-point PBE
/// fixed-lattice optimization), taken from the binary at the commit before the
/// variable-cell keys existed (`4e992af0b`), run log `run_end` full precision.
const BASE_ENERGY: f64 = -1.166083034137725;
const BASE_GEOMETRY: [f64; 6] = [
    -3.6127369676439236e-16,
    -6.605741635588142e-17,
    0.2386542443850511,
    2.3892826653030056e-16,
    1.8037598242401689e-16,
    1.651071880180007,
];
const BASE_GRADIENT: [f64; 6] = [
    1.5878227631484966e-16,
    -4.502490553121029e-18,
    1.2377049084688618e-05,
    2.2777175049376986e-17,
    -1.7443712225048882e-17,
    -1.2377049083855951e-05,
];

#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn fixed_and_absent_cell_key_are_the_fixed_lattice_optimizer_bit_for_bit() {
    let root = workspace_root();
    let base = std::fs::read_to_string(root.join("examples/h2-cell-rks-opt.toml")).unwrap();
    for (tag, extra_opt) in [("absent", ""), ("fixed", "cell = \"fixed\"\n")] {
        let dir = scratch(&format!("fixed-{tag}"));
        let mut t = base.replace(
            "xyz = \"testdata/molecules/h2_stretched.xyz\"",
            &format!(
                "xyz = \"{}\"",
                root.join("testdata/molecules/h2_stretched.xyz").display()
            ),
        );
        t.push_str(extra_opt);
        t.push_str(&format!(
            "\n[output]\njson = \"{}\"\n",
            dir.join("run.jsonl").display()
        ));
        let path = dir.join("in.toml");
        std::fs::write(&path, t).unwrap();
        let o = run(&path, &[]);
        assert!(
            o.status.success(),
            "{tag}: {}",
            String::from_utf8_lossy(&o.stderr)
        );
        let out = String::from_utf8_lossy(&o.stdout);
        assert!(out.contains("fixed lattice"), "{tag}: {out}");
        assert!(!out.contains("variable cell"), "{tag}");
        let end = run_end(&path, &o);
        assert_eq!(end["energy"].as_f64().unwrap(), BASE_ENERGY, "{tag} energy");
        assert_eq!(
            floats(extra(&end, "final_geometry_bohr")),
            BASE_GEOMETRY.to_vec(),
            "{tag}"
        );
        assert_eq!(
            floats(extra(&end, "final_gradient_hartree_per_bohr")),
            BASE_GRADIENT.to_vec(),
            "{tag}"
        );
        assert!(end
            .get("extra")
            .and_then(|e| e.get("final_lattice_bohr"))
            .is_none());
    }
}
