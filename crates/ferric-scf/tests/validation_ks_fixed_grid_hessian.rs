//! VALIDATION tier - VALIDATION.md row "Analytic closed-shell KS Hessian on a fixed grid".
//!
//! Runs only in the weekly `validation` CI job (and on demand):
//!
//! ```text
//! OPENBLAS_NUM_THREADS=1 cargo nextest run -p ferric-scf \
//!     --test validation_ks_fixed_grid_hessian --run-ignored only \
//!     -E 'binary(/^validation_/)'
//! ```
//!
//! # What ferric computes
//!
//! `rks_fixed_grid_hessian_parts_with` on an SCF whose XC lives on a grid
//! frozen in space (`ferric_scf::ks_fixed_grid`): exact four-centre J/K,
//! RI-J (`_rij` cases, pure functionals; exact K) or RI-J + RI-K (`_rijk`
//! cases, global hybrids, one auxiliary basis for both), LDA, hybrid LDA, GGA or hybrid GGA (see `CASES`), no weight response.
//!
//! # Reference (`scripts/validation/gen_ks_fixed_grid_hessian.py`)
//!
//! PySCF `dft.RKS` with the case's functional (`CASES`) and ferric's own basis JSON, Bohr
//! geometry and masses, and **ferric's grid**: the 30 radial x 50 angular
//! Becke-Lebedev points and weights ferric builds for the reference geometry
//! are written to `h2o_distorted_grid.f64` (rows of `x y z w`, little-endian
//! f64, Bohr) by the test `reference_grid_matches_the_grid_ferric_builds` (run with `FERRIC_WRITE_REFERENCE_GRID=1`) and installed as `mf.grids.coords` /
//! `weights`, so both codes integrate on the same points with the same weights
//! and neither differentiates them (`Hessian.grid_response = False`, the
//! default). The like-for-like conditions are: same points and weights, same
//! basis functions, same functional (libxc), exact J (no density fitting; the `_rij` cases fit
//! J with `density_fit(only_dfj=True)` over the same auxiliary basis, the
//! `_rijk` cases J and K with `density_fit(auxbasis)`), SCF
//! converged to 1e-12 in energy on both sides.
//!
//! Stored per system: PySCF's total energy, analytic Hessian, central FD of
//! PySCF's analytic fixed-grid gradient (the reference's own consistency, so a
//! PySCF Hessian that is not the fixed-grid surface would show), and
//! harmonic frequencies (ferric's masses).
//!
//! # Physics hypothesis vs artifact hypothesis
//!
//! * Right: ferric's Hessian matches PySCF's analytic Hessian to the SCF/CPHF
//!   noise (~1e-9), the energies to ~1e-9, on identical points.
//! * A grid mismatch (different points or weights): the ENERGIES differ at
//!   the 1e-6 level or more, before any Hessian is compared; the energy check
//!   below runs first for that reason.
//! * Weight response in PySCF's reference (it would then not be the
//!   fixed-grid surface): `hessian_fd` of PySCF's fixed-grid gradient would
//!   disagree with its own analytic Hessian.
//! * Production Hessian (moving grid) as the reference: misses by the weight
//!   response scale, measured in `ks_fixed_grid_hessian.rs`.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_dft::grid::AtomicGridConfig;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::frequencies::{atom_masses, frequencies_from_cartesian_hessian};
use ferric_scf::hessian::{rks_fixed_grid_hessian_parts_with, KsFixedGridMutants};
use ferric_scf::ks_fixed_grid::{solve_rks_fixed_grid_dfjk, FixedGridKs};
use ferric_scf::rhf::RhfConfig;
use ferric_scf::screening::SchwarzBounds;
use ndarray::Array2;
use serde_json::Value;

/// The shared grid of `system` (rows of `x y z w`, little-endian f64, Bohr).
fn grid_file(system: &str) -> String {
    format!("testdata/reference/validation/ks_fixed_grid_hessian/{system}_grid.f64")
}

fn repo_root() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

fn molecule() -> Molecule {
    let path = repo_root().join("testdata/molecules/validation/h2o_distorted.xyz");
    Molecule::load_xyz(path.to_str().unwrap()).unwrap()
}

/// HI (`validation/ecp/hi.xyz`) with the def2 ECP of iodine applied.
fn hi_molecule() -> Molecule {
    let path = repo_root().join("testdata/molecules/validation/ecp/hi.xyz");
    let mut mol = Molecule::load_xyz(path.to_str().unwrap()).unwrap();
    mol.apply_ecp(&basis::bundled("def2-svp").unwrap());
    mol
}

fn system_molecule(system: &str) -> Molecule {
    match system {
        "h2o_distorted" => molecule(),
        "hi" => hi_molecule(),
        other => panic!("no molecule for {other}"),
    }
}

/// The grid file PySCF was fed must still be the grid ferric builds for the
/// reference geometry (a drift guard). With `FERRIC_WRITE_REFERENCE_GRID=1` it
/// is rewritten instead (then re-run `gen_ks_fixed_grid_hessian.py`).
#[test]
#[ignore = "validation: shared reference grid matches ferric's grid"]
fn reference_grid_matches_the_grid_ferric_builds() {
    for system in ["h2o_distorted", "hi"] {
        check_or_write_grid(system);
    }
}

fn check_or_write_grid(system: &str) {
    let mol = system_molecule(system);
    let cfg = AtomicGridConfig {
        n_radial: 30,
        n_angular: 50,
        prune: None,
        weight_cut: None,
        partition: ferric_dft::becke::PartitionScheme::Becke,
    };
    let grid = ferric_scf::ks_fixed_grid::FixedGridKs::new(&mol, "LDA", &cfg).unwrap();
    let (pts, w) = grid.points_and_weights();
    let mut bytes = Vec::with_capacity(32 * pts.len());
    for (p, wg) in pts.iter().zip(w) {
        for v in [p[0], p[1], p[2], *wg] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    let path = repo_root().join(grid_file(system));
    if std::env::var("FERRIC_WRITE_REFERENCE_GRID").is_ok_and(|v| v == "1") {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, &bytes).unwrap();
        eprintln!("wrote {} points to {}", pts.len(), path.display());
        return;
    }
    let on_disk = std::fs::read(&path).unwrap();
    assert!(
        on_disk == bytes,
        "{} differs from the grid ferric builds now; the PySCF references were made on the old \
         grid (FERRIC_WRITE_REFERENCE_GRID=1 rewrites it, then regenerate the JSON)",
        path.display()
    );
}

fn load_grid(system: &str) -> (Vec<[f64; 3]>, Vec<f64>) {
    let bytes = std::fs::read(repo_root().join(grid_file(system))).unwrap();
    assert_eq!(bytes.len() % 32, 0, "grid file is rows of x y z w (f64)");
    let val = |i: usize| f64::from_le_bytes(bytes[8 * i..8 * i + 8].try_into().unwrap());
    let n = bytes.len() / 32;
    let pts = (0..n)
        .map(|g| [val(4 * g), val(4 * g + 1), val(4 * g + 2)])
        .collect();
    let w = (0..n).map(|g| val(4 * g + 3)).collect();
    (pts, w)
}

fn matrix(v: &Value) -> Array2<f64> {
    let rows = v.as_array().unwrap();
    let n = rows.len();
    Array2::from_shape_fn((n, n), |(i, j)| rows[i][j].as_f64().unwrap())
}

fn max_abs_diff(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    a.iter()
        .zip(b.iter())
        .fold(0.0f64, |m, (x, y)| m.max((x - y).abs()))
}

struct Case {
    basis: &'static str,
    /// Functional name (ferric's) and the reference file suffix.
    xc: &'static str,
    suffix: &'static str,
    /// Energy vs PySCF, Hartree.
    tol_energy: f64,
    /// Hessian vs PySCF's analytic Hessian, Hartree/Bohr^2.
    tol_hessian: f64,
    /// Frequencies vs PySCF's, cm^-1.
    tol_freq: f64,
    /// RI-J auxiliary basis (PySCF `density_fit(only_dfj=True)`), or exact J.
    aux: Option<&'static str>,
    /// RI-K auxiliary basis, or exact K (with `aux` the same basis: PySCF
    /// `density_fit(auxbasis)` fits J and K over one basis).
    k_aux: Option<&'static str>,
}

/// Bars: ~10x the maxima measured on the first run (see the VALIDATION row).
const CASES: [Case; 10] = [
    Case {
        basis: "6-31g",
        xc: "LDA",
        suffix: "",
        tol_energy: 1e-9,
        tol_hessian: 5e-7,
        tol_freq: 1e-3,
        aux: None,
        k_aux: None,
    },
    Case {
        basis: "cc-pvdz",
        xc: "LDA",
        suffix: "",
        tol_energy: 1e-9,
        tol_hessian: 1e-5,
        tol_freq: 3e-2,
        aux: None,
        k_aux: None,
    },
    // Global-hybrid LDA (a = 0.25): the a-scaled exact exchange of the skeleton,
    // first-order Fock and CPHF against PySCF's own hybrid Hessian.
    Case {
        basis: "6-31g",
        xc: "HYB_LDA_XC_LDA0",
        suffix: "_hyb",
        tol_energy: 1e-9,
        tol_hessian: 5e-7,
        tol_freq: 1e-3,
        aux: None,
        k_aux: None,
    },
    // GGA and hybrid GGA: third AO derivatives and the sigma kernel.
    Case {
        basis: "6-31g",
        xc: "PBE0",
        suffix: "_pbe0",
        tol_energy: 1e-9,
        tol_hessian: 5e-7,
        tol_freq: 1e-3,
        aux: None,
        k_aux: None,
    },
    Case {
        basis: "cc-pvdz",
        xc: "PBE",
        suffix: "_pbe",
        tol_energy: 1e-9,
        tol_hessian: 1e-5,
        tol_freq: 3e-2,
        aux: None,
        k_aux: None,
    },
    Case {
        basis: "6-31g",
        xc: "B3LYP",
        suffix: "_b3lyp",
        // Measured 7.1e-10 (libxc B3LYP definition vs PySCF's); every other case
        // is at <= 1.2e-11, and a different functional definition moves it by mHa.
        tol_energy: 5e-9,
        tol_hessian: 5e-7,
        tol_freq: 1e-3,
        aux: None,
        k_aux: None,
    },
    // RI-J (def2-universal-jkfit, exact K): PySCF `density_fit(only_dfj=True)`
    // Hessian with the full auxiliary-basis response, on the same grid.
    Case {
        basis: "6-31g",
        xc: "LDA",
        suffix: "_rij",
        tol_energy: 1e-10,
        tol_hessian: 5e-7,
        tol_freq: 1e-3,
        aux: Some("def2-universal-jkfit"),
        k_aux: None,
    },
    Case {
        basis: "6-31g",
        xc: "PBE",
        suffix: "_pbe_rij",
        tol_energy: 1e-10,
        // Measured 7.6e-7. PySCF's stored raw analytic PBE DF-J Hessian is itself
        // 9.1e-7 asymmetric (`hessian_analytic_asymmetry`), so agreement much below
        // 1e-6 is not attainable; the bar is ~2x that resolution. The
        // discriminating test is the per-PR FD anchor (ks_rij_fixed_grid_hessian.rs,
        // 2e-7); this PySCF comparison is corroboration.
        tol_hessian: 2e-6,
        tol_freq: 1e-2,
        aux: Some("def2-universal-jkfit"),
        k_aux: None,
    },
    // RI-J + RI-K (global hybrids, one def2-universal-jkfit for both): PySCF
    // `density_fit(auxbasis)` Hessian with the full auxiliary-basis response
    // (`auxbasis_response = 2`), on the same grid; `_rijk` files.
    Case {
        basis: "6-31g",
        xc: "PBE0",
        suffix: "_pbe0_rijk",
        tol_energy: 1e-10,
        tol_hessian: TOL_RIJK_HESSIAN,
        tol_freq: 2e-3,
        aux: Some("def2-universal-jkfit"),
        k_aux: Some("def2-universal-jkfit"),
    },
    Case {
        basis: "6-31g",
        xc: "B3LYP",
        suffix: "_b3lyp_rijk",
        tol_energy: 5e-9,
        tol_hessian: TOL_RIJK_HESSIAN,
        tol_freq: 2e-3,
        aux: Some("def2-universal-jkfit"),
        k_aux: Some("def2-universal-jkfit"),
    },
];

/// RI-J + RI-K vs PySCF's analytic DF-RKS Hessian, Ha/Bohr^2: 10x the
/// measured 1.0e-7 (PBE0) and 1.0e-7 (B3LYP); PySCF's own raw analytic
/// Hessians are 4.1e-8 and 1.9e-7 asymmetric. Energies measured 3.9e-12 and
/// 7.1e-10 (B3LYP: the libxc-vs-PySCF definition offset of the exact-K case),
/// frequencies 1.4e-4 and 1.6e-4 cm^-1.
const TOL_RIJK_HESSIAN: f64 = 1e-6;

fn run_case(case: &Case) {
    run_system_case("h2o_distorted", case);
}

fn run_system_case(system: &str, case: &Case) {
    if ferric_integrals::engine::libint_max_deriv_order() < 2 {
        eprintln!("SKIP: libint2 has no second derivatives");
        return;
    }
    let path = repo_root().join(format!(
        "testdata/reference/validation/ks_fixed_grid_hessian/{system}_{}{}.json",
        case.basis, case.suffix
    ));
    let text = std::fs::read_to_string(&path).unwrap();
    let r: Value = serde_json::from_str(&text).unwrap();
    let mol = system_molecule(system);
    let bs = basis::bundled(case.basis).unwrap();
    let prep = PreparedBasis::new(&mol, &bs).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let ctx = ParallelContext::default();
    let (pts, w) = load_grid(system);
    assert_eq!(pts.len() as u64, r["npts"].as_u64().unwrap());
    let grid = FixedGridKs::from_points(case.xc, pts, w).unwrap();

    let enuc = (mol.nuclear_repulsion() - r["nuclear_repulsion"].as_f64().unwrap()).abs();
    assert!(
        enuc < 1e-10,
        "geometry/constants mismatch: dVnn = {enuc:.3e}"
    );

    let scf_cfg = RhfConfig::default()
        .with_guess(ferric_scf::options::Guess::Core)
        .with_max_iter(200)
        .with_energy_conv(1e-13)
        .with_density_conv(1e-11);
    let dfbs = case
        .aux
        .map(|a| PreparedBasis::new(&mol, &basis::bundled(a).unwrap()).unwrap());
    let kbs = case
        .k_aux
        .map(|a| PreparedBasis::new(&mol, &basis::bundled(a).unwrap()).unwrap());
    let res = solve_rks_fixed_grid_dfjk(
        &ctx,
        &mol,
        &prep,
        op,
        &bounds,
        &grid,
        dfbs.as_ref(),
        kbs.as_ref(),
        &scf_cfg,
    )
    .unwrap();
    assert!(res.converged);
    let de = (res.energy - r["energy"].as_f64().unwrap()).abs();
    eprintln!("{}: |E_ferric - E_PySCF| = {de:.3e} Ha", case.basis);
    assert!(
        de < case.tol_energy,
        "energy {de:.3e}: grid or functional mismatch"
    );

    let hess_cfg = RhfConfig::default()
        .with_xc(case.xc)
        .with_df_j_aux(ferric_scf::options::AuxBasis::parse(case.aux.unwrap_or_default()).unwrap())
        .with_df_k_aux(
            ferric_scf::options::AuxBasis::parse(case.k_aux.unwrap_or_default()).unwrap(),
        );
    let h = rks_fixed_grid_hessian_parts_with(
        &ctx,
        &mol,
        &prep,
        op,
        &bounds,
        &res,
        &hess_cfg,
        &grid,
        &KsFixedGridMutants::default(),
    )
    .unwrap()
    .total();
    let h_an = matrix(&r["hessian_analytic"]);
    let h_fd = matrix(&r["hessian_fd"]);
    let d_an = max_abs_diff(&h, &h_an);
    let d_fd = max_abs_diff(&h, &h_fd);
    let masses = atom_masses(&mol).unwrap();
    let f = frequencies_from_cartesian_hessian(&mol, &h, &masses).unwrap();
    let f_ref: Vec<f64> = r["frequencies_analytic_cm1"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    let dnu = f
        .frequencies
        .iter()
        .zip(&f_ref)
        .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
    eprintln!(
        "{}: ferric vs PySCF analytic {d_an:.3e}, vs PySCF FD {d_fd:.3e}, PySCF analytic vs its \
         FD {:.3e}; max |dnu| = {dnu:.3e} cm^-1 (max |H| {:.3e})",
        case.basis,
        r["pyscf_analytic_vs_fd_max"].as_f64().unwrap(),
        h.iter().fold(0.0f64, |m, x| m.max(x.abs()))
    );
    assert!(d_an < case.tol_hessian, "Hessian {d_an:.3e}");
    assert!(dnu < case.tol_freq, "frequencies {dnu:.3e}");
}

#[test]
#[ignore = "validation: analytic fixed-grid KS Hessian vs PySCF"]
fn fixed_grid_lda_hessian_6_31g_matches_pyscf_on_the_same_grid() {
    run_case(&CASES[0]);
}

#[test]
#[ignore = "validation: analytic fixed-grid KS Hessian vs PySCF"]
fn fixed_grid_lda_hessian_cc_pvdz_matches_pyscf_on_the_same_grid() {
    run_case(&CASES[1]);
}

#[test]
#[ignore = "validation: analytic fixed-grid KS hybrid-LDA Hessian vs PySCF"]
fn fixed_grid_hybrid_lda_hessian_6_31g_matches_pyscf_on_the_same_grid() {
    run_case(&CASES[2]);
}

#[test]
#[ignore = "validation: analytic fixed-grid KS hybrid-GGA Hessian vs PySCF"]
fn fixed_grid_pbe0_hessian_6_31g_matches_pyscf_on_the_same_grid() {
    run_case(&CASES[3]);
}

#[test]
#[ignore = "validation: analytic fixed-grid KS GGA Hessian (d functions) vs PySCF"]
fn fixed_grid_pbe_hessian_cc_pvdz_matches_pyscf_on_the_same_grid() {
    run_case(&CASES[4]);
}

#[test]
#[ignore = "validation: analytic fixed-grid KS B3LYP Hessian vs PySCF"]
fn fixed_grid_b3lyp_hessian_6_31g_matches_pyscf_on_the_same_grid() {
    run_case(&CASES[5]);
}

#[test]
#[ignore = "validation: analytic fixed-grid KS RI-J Hessian (LDA) vs PySCF density_fit(only_dfj)"]
fn fixed_grid_lda_rij_hessian_6_31g_matches_pyscf_on_the_same_grid() {
    run_case(&CASES[6]);
}

#[test]
#[ignore = "validation: analytic fixed-grid KS RI-J Hessian (PBE) vs PySCF density_fit(only_dfj)"]
fn fixed_grid_pbe_rij_hessian_6_31g_matches_pyscf_on_the_same_grid() {
    run_case(&CASES[7]);
}

#[test]
#[ignore = "validation: analytic fixed-grid KS RI-J + RI-K Hessian (PBE0) vs PySCF density_fit"]
fn fixed_grid_pbe0_rijk_hessian_6_31g_matches_pyscf_on_the_same_grid() {
    run_case(&CASES[8]);
}

#[test]
#[ignore = "validation: analytic fixed-grid KS RI-J + RI-K Hessian (B3LYP) vs PySCF density_fit"]
fn fixed_grid_b3lyp_rijk_hessian_6_31g_matches_pyscf_on_the_same_grid() {
    run_case(&CASES[9]);
}

/// HI / def2-SVP, PBE, exact J/K, with iodine's def2 ECP: the ECP skeleton
/// and `∂V_ECP/∂x` in the KS Hessian against PySCF's analytic RKS Hessian
/// (which inherits the ECP terms of its RHF Hessian) on the same grid.
/// Measured: energy 1.5e-12 Ha, Hessian 1.1e-7 Ha/Bohr² (PySCF's analytic vs
/// its own FD 3.9e-7), frequency 8.6e-4 cm⁻¹. Bars ~10x those (energy at the
/// 1e-9 floor of the other cases).
#[test]
#[ignore = "validation: analytic fixed-grid KS Hessian with an ECP vs PySCF"]
fn fixed_grid_pbe_hessian_with_an_ecp_matches_pyscf_on_the_same_grid() {
    run_system_case("hi", &HI_ECP_CASE);
}

const HI_ECP_CASE: Case = Case {
    basis: "def2-svp",
    xc: "PBE",
    suffix: "_pbe_ecp",
    tol_energy: 1e-9,
    tol_hessian: 1e-6,
    tol_freq: 1e-2,
    aux: None,
    k_aux: None,
};
