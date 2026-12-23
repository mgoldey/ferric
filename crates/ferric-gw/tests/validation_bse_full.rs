//! VALIDATION tier — the full (non-Tamm-Dancoff) BSE, `run_bse_full`.
//!
//! ```text
//! OPENBLAS_NUM_THREADS=1 cargo test -p ferric-gw --release --test validation_bse_full \
//!     -- --ignored --nocapture --test-threads=1
//! ```
//!
//! # What is compared, and with what
//!
//! References: `testdata/reference/validation/bse_full/<system>_<basis>.json`
//! from `scripts/validation/gen_bse_full.py` (H2O cc-pVDZ and aug-cc-pVDZ, NH3
//! cc-pVDZ, and H2O cc-pVDZ with the O 1s frozen, `h2o_cc-pvdz_fc1.json`). PySCF has no BSE, so the reference is an INDEPENDENT numpy BSE
//! (PySCF RHF, `gw_ac`'s density-fitted Lpq, the exact dRPA pole-sum Sigma_c
//! for the QP energies; nothing in it calls ferric) that stores the QP-free
//! kernels `K_A = A - diag` and `B`. This test puts FERRIC'S OWN QP energies
//! (`BseResult::eps_qp`) on the diagonal and re-solves the Casida problem here
//! (own `eigh` code, not bse.rs's), so the comparison contains no GW
//! difference: it tests the A and B assembly, W, the Casida solve and the
//! oscillator strengths.
//!
//! The generator asserts, before it writes anything, that its A and B builders
//! fed exact integrals, HF energies and W -> v reproduce PySCF
//! `tdscf.rhf.get_ab` (A and B, <= 1e-10) and that its Casida solve and
//! length-gauge oscillator strengths reproduce PySCF `tdscf.TDHF` (energies
//! <= 1e-8 Ha, dimensionless oscillator strengths <= 1e-6).
//! So the index order of B, the singlet factor and the (A-B)^1/2 solve are tied
//! to PySCF; the only BSE-specific ingredient not so tied is the screened
//! exchange `(ib|W|aj)` of B (the same W object as the graded BSE-TDA's A).
//!
//! `run_bse_tda` is compared the same way (`K_A` alone, no `B`).
//!
//! # Frozen core
//!
//! `frozen_core = 1` removes the O 1s from W, from the sum over states of
//! Sigma_c and from the (ia) space. The generator applies that to PySCF's
//! density-fitted Lpq, checks its quasiparticle energies against PySCF
//! `gw_ac(frozen=1)` (<= 1.7e-7 Ha) and its A/B/Casida conventions against
//! `get_ab(frozen=1)` and `TDHF(frozen=1)`. `h2o_cc_pvdz_frozen_core` uses the
//! bars of the all-electron cases, since freezing the core adds no
//! approximation of its own to the comparison, and also compares the
//! quasiparticle energies of HOMO-2..LUMO+2 (`TOL_QP`). The core moves the
//! lowest five Omega by 8e-5 to 1.1e-4 Ha, 5e4 times `TOL_OMEGA`.
//!
//! # NOT validated
//!
//! * Against a published BSE code (MOLGW, BerkeleyGW, Turbomole): none was
//!   available. Absolute numbers inherit the BSE-TDA row's status: G0W0@HF
//!   quasiparticles, static W.
//! * Systems beyond water and ammonia; a frozen core on anything but water /
//!   cc-pVDZ (on a Kohn-Sham reference: `validation_bse_ks.rs`); triplets; open shell
//!   (refused).
//! * The QP energies themselves (compared in `validation_bse.rs` and
//!   `validation_gw.rs`; here only consumed).
//!
//! # Negative controls
//!
//! * Full vs TDA: ferric's full Omega misses the reference TDA spectrum and
//!   `run_bse_tda` misses the full reference (B is not silently zero).
//! * B with bare exchange `(ib|ja)` instead of `(ib|W|ja)` is missed.

use std::path::{Path, PathBuf};

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_gw::bse::{run_bse_full, run_bse_tda, BseMethod, BseResult};
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_rpa::config::{Eigensolver, PdepRpaConfig, QuadratureConfig, QuadratureScheme};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::ScfResult;
use ferric_testkit::reference::num_ctx;
use ndarray::Array2;
use ndarray_linalg::{Eigh, UPLO};
use serde_json::Value;

const ROW_DIR: &str = "testdata/reference/validation/bse_full";
const MOL_DIR: &str = "testdata/molecules/validation";
const HA_TO_EV: f64 = 27.211_386_245_988;
const N_QUAD: usize = 100;

/// Omega: ferric vs the stored kernels re-solved on ferric's QP energies.
const TOL_OMEGA: f64 = 2e-9;
/// Same for NH3 (degenerate orbitals: Omega depends on each code's MO
/// rotation inside a degenerate set; see validation_bse.rs).
const TOL_OMEGA_DEGENERATE: f64 = 5e-7;
/// Oscillator strengths (group sums).
const TOL_F: f64 = 3e-8;
/// Omega on each side's own QP energies (loose: far-from-gap QP energies are
/// ill-conditioned, see validation_bse.rs).
const TOL_OMEGA_RAW: f64 = 2e-6;
/// QP energies of HOMO-2..LUMO+2, the bar of the G0W0 row (validation_gw.rs).
const TOL_QP: f64 = 1e-6;
const TOL_E_SCF: f64 = 1e-9;
const TOL_ENUC: f64 = 1e-9;
const TOL_EPS_MF: f64 = 3e-8;
const MUST_MISS_FACTOR: f64 = 10.0;

fn workspace_root() -> PathBuf {
    let looks_like_root = |p: &Path| {
        p.join("Cargo.toml").is_file() && p.join("testdata").is_dir() && p.join("crates").is_dir()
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
        .expect("ferric-gw manifest dir should be <root>/crates/ferric-gw")
        .to_path_buf()
}

/// Load a reference JSON. Missing or unparsable is a HARD failure.
fn reference(system: &str, basis_name: &str) -> Value {
    let path = workspace_root()
        .join(ROW_DIR)
        .join(format!("{system}_{basis_name}.json"));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| {
        panic!(
            "missing validation reference {} ({e}); regenerate with \
             scripts/validation/gen_bse_full.py: a missing reference is a failure, never a skip",
            path.display()
        )
    });
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: bad JSON: {e}", path.display()))
}

/// A stored upper triangle (base64 little-endian f64) as a symmetric matrix.
fn kernel(r: &Value, which: &str, nov: usize, ctx: &str) -> Array2<f64> {
    let text = r
        .pointer(&format!("/{which}/upper_f64le_b64"))
        .and_then(Value::as_str)
        .unwrap_or_else(|| panic!("{ctx}: /{which}/upper_f64le_b64 missing"));
    let bytes = base64_decode(text);
    let upper: Vec<f64> = bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_le_bytes(*c))
        .collect();
    assert_eq!(upper.len(), nov * (nov + 1) / 2, "{ctx}: {which} length");
    let mut m = Array2::<f64>::zeros((nov, nov));
    let mut k = 0;
    for p in 0..nov {
        for q in p..nov {
            m[(p, q)] = upper[k];
            m[(q, p)] = upper[k];
            k += 1;
        }
    }
    m
}

/// Standard-alphabet base64 with `=` padding (what Python's b64encode writes).
fn base64_decode(text: &str) -> Vec<u8> {
    fn val(c: u8) -> u32 {
        match c {
            b'A'..=b'Z' => (c - b'A') as u32,
            b'a'..=b'z' => (c - b'a' + 26) as u32,
            b'0'..=b'9' => (c - b'0' + 52) as u32,
            b'+' => 62,
            b'/' => 63,
            _ => panic!("base64: invalid byte {c}"),
        }
    }
    let raw = text.as_bytes();
    assert_eq!(
        raw.len() % 4,
        0,
        "base64: length {} is not a multiple of 4",
        raw.len()
    );
    let mut out = Vec::with_capacity(raw.len() / 4 * 3);
    for quad in raw.as_chunks::<4>().0 {
        let pad = quad.iter().rev().take_while(|&&c| c == b'=').count();
        let mut n = 0u32;
        for &c in &quad[..4 - pad] {
            n = (n << 6) | val(c);
        }
        n <<= 6 * pad as u32;
        let b = [(n >> 16) as u8, (n >> 8) as u8, n as u8];
        out.extend_from_slice(&b[..3 - pad]);
    }
    out
}

fn vec_f64(v: &Value, ptr: &str, ctx: &str) -> Vec<f64> {
    v.pointer(ptr)
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("{ctx}: reference field {ptr} missing or not an array"))
        .iter()
        .map(|x| x.as_f64().expect("number"))
        .collect()
}

fn groups(v: &Value, ptr: &str, ctx: &str) -> Vec<Vec<usize>> {
    v.pointer(ptr)
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("{ctx}: reference field {ptr} missing or not an array"))
        .iter()
        .map(|g| {
            g.as_array()
                .expect("group")
                .iter()
                .map(|k| k.as_u64().expect("state index") as usize)
                .collect()
        })
        .collect()
}

fn check_close(ctx: &str, what: &str, got: f64, want: f64, tol: f64) {
    let d = (got - want).abs();
    eprintln!(
        "{ctx}: {what:<34} ferric {got:+.10} ref {want:+.10} |d| {d:.2e} ({:.4} meV)",
        d * HA_TO_EV * 1e3
    );
    assert!(
        d < tol,
        "{ctx}: {what}: ferric {got:.10} vs reference {want:.10} (|d| {d:.2e} Ha) exceeds {tol:.1e}"
    );
}

/// Print every element's difference first, then assert the worst one.
fn check_vec(ctx: &str, what: &str, got: &[f64], want: &[f64], tol: f64) -> f64 {
    assert_eq!(got.len(), want.len(), "{ctx}: {what} length");
    let mut worst = (0.0_f64, 0usize);
    for (k, (&g, &w)) in got.iter().zip(want).enumerate() {
        let d = (g - w).abs();
        eprintln!(
            "{ctx}: {:<34} ferric {g:+.10} ref {w:+.10} |d| {d:.2e}",
            format!("{what}[{k}]")
        );
        assert!(
            d.is_finite(),
            "{ctx}: {what}[{k}] is not finite (ferric {g}, ref {w})"
        );
        if d > worst.0 {
            worst = (d, k);
        }
    }
    let (d, k) = worst;
    eprintln!(
        "{ctx}: {what} WORST |d| {d:.3e} ({:.4} meV if Ha) at {k}",
        d * HA_TO_EV * 1e3
    );
    assert!(
        d < tol,
        "{ctx}: {what}[{k}]: ferric {:.10} vs reference {:.10} (|d| {d:.2e}) exceeds {tol:.1e}",
        got[k],
        want[k]
    );
    d
}

struct Sys {
    label: String,
    frozen: usize,
    r: Value,
    mol: Molecule,
    obs: PreparedBasis,
    dfbs: PreparedBasis,
    scf: ScfResult,
}

fn load_system(system: &str, basis_name: &str, frozen: usize) -> Sys {
    let (r, label) = if frozen == 0 {
        (
            reference(system, basis_name),
            format!("{system}/{basis_name}"),
        )
    } else {
        let r = reference(system, &format!("{basis_name}_fc{frozen}"));
        assert_eq!(r["frozen"].as_u64(), Some(frozen as u64), "wrong reference");
        (r, format!("{system}/{basis_name} fc{frozen}"))
    };
    let xyz = workspace_root().join(MOL_DIR).join(format!("{system}.xyz"));
    let mol = Molecule::load_xyz_with_charge(xyz.to_str().unwrap(), 0, 1)
        .unwrap_or_else(|e| panic!("{}: {e:?}", xyz.display()));
    check_close(
        &label,
        "E_nuc",
        mol.nuclear_repulsion(),
        num_ctx(&r, "/nuclear_repulsion", &label),
        TOL_ENUC,
    );
    assert_eq!(
        mol.nelec() as i64,
        r["nelectron"].as_i64().unwrap(),
        "{label}: electron count"
    );
    let obs_bs = basis::bundled(basis_name).unwrap();
    let aux_name = r["aux"].as_str().expect("aux").to_string();
    let aux_bs = basis::bundled(&aux_name).unwrap();
    let obs = PreparedBasis::new(&mol, &obs_bs).unwrap();
    let dfbs = PreparedBasis::new(&mol, &aux_bs).unwrap();
    assert_eq!(
        obs.nbasis() as i64,
        r["nao"].as_i64().unwrap(),
        "{label}: AO count"
    );
    assert_eq!(
        dfbs.nbasis() as i64,
        r["naux"].as_i64().unwrap(),
        "{label}: aux count"
    );
    let bounds = SchwarzBounds::compute(Operator::coulomb(), &obs).unwrap();
    let cfg = RhfConfig::default()
        .with_max_iter(400)
        .with_energy_conv(1e-11)
        .with_density_conv(1e-10);
    let scf = solve_rhf(
        &ParallelContext::default(),
        &mol,
        &obs,
        Operator::coulomb(),
        &bounds,
        &cfg,
    )
    .unwrap_or_else(|e| panic!("{label}: RHF failed: {e:?}"));
    assert!(scf.converged, "{label}: RHF did not converge");
    check_close(
        &label,
        "E_RHF",
        scf.energy,
        num_ctx(&r, "/rhf/energy", &label),
        TOL_E_SCF,
    );
    check_vec(
        &label,
        "eps_mf",
        &scf.eps_r()[frozen..],
        &vec_f64(&r, "/qp/eps_mf", &label),
        TOL_EPS_MF,
    );
    Sys {
        label,
        frozen,
        r,
        mol,
        obs,
        dfbs,
        scf,
    }
}

/// The G0W0 row's like-for-like PDEP settings: full rank, 100-point GL.
fn pdep_cfg(frozen_core: usize) -> PdepRpaConfig {
    PdepRpaConfig {
        frozen_core,
        trunc_thresh: 0.0,
        eigensolver: Eigensolver::Lanczos,
        quadrature: QuadratureConfig {
            scheme: QuadratureScheme::GaussLegendre,
            n_points: N_QUAD,
            u0: 0.5,
        },
        need_inv_dielectric_freq: true,
        need_eigenvalues_freq: true,
        ..Default::default()
    }
}

/// Casida solve of (A, B), written here independently of bse.rs: Omega
/// ascending and (X+Y) with |X|^2 - |Y|^2 = 1.
fn casida(a: &Array2<f64>, b: &Array2<f64>) -> (Vec<f64>, Array2<f64>) {
    let (lam, u) = (a - b).eigh(UPLO::Upper).expect("eigh(A-B)");
    assert!(lam.iter().all(|&l| l > 0.0), "A-B not positive definite");
    let s = (&u * &lam.mapv(f64::sqrt)).dot(&u.t());
    let (w2, z) = s.dot(&(a + b)).dot(&s).eigh(UPLO::Upper).expect("eigh(M)");
    let w: Vec<f64> = w2.iter().map(|&v| v.sqrt()).collect();
    let mut xpy = s.dot(&z);
    for (k, mut col) in xpy.columns_mut().into_iter().enumerate() {
        col.mapv_inplace(|v| v / w[k].sqrt());
    }
    (w, xpy)
}

/// Lowest `n` Omega and length-gauge f of (K_A + diag(eps_qp), `b`), or of the
/// Tamm-Dancoff problem when `b` is `None`. `eps_qp` is active-indexed.
fn reference_spectrum(
    sys: &Sys,
    ka: &Array2<f64>,
    b: Option<&Array2<f64>>,
    eps_qp: &[f64],
    n: usize,
) -> (Vec<f64>, Vec<f64>) {
    let r = &sys.r;
    let nocc = r["nocc"].as_u64().unwrap() as usize;
    let nvir = r["nvir"].as_u64().unwrap() as usize;
    let nov = nocc * nvir;
    let mut a = ka.clone();
    for i in 0..nocc {
        for v in 0..nvir {
            a[(i * nvir + v, i * nvir + v)] += eps_qp[nocc + v] - eps_qp[i];
        }
    }
    let (w, x) = match b {
        Some(b) => casida(&a, b),
        None => {
            let (w, x) = a.eigh(UPLO::Upper).expect("eigh(A)");
            (w.to_vec(), x)
        }
    };
    let dip: Vec<Vec<f64>> = (0..3)
        .map(|d| vec_f64(r, &format!("/dipole_ia/values/{d}"), &sys.label))
        .collect();
    let f = (0..n)
        .map(|s| {
            let mu2: f64 = dip
                .iter()
                .map(|dd| {
                    let m = std::f64::consts::SQRT_2
                        * (0..nov).map(|ia| x[(ia, s)] * dd[ia]).sum::<f64>();
                    m * m
                })
                .sum();
            (2.0 / 3.0) * w[s] * mu2
        })
        .collect();
    (w[..n].to_vec(), f)
}

fn group_sums(f: &[f64], gs: &[Vec<usize>]) -> Vec<f64> {
    gs.iter().map(|g| g.iter().map(|&k| f[k]).sum()).collect()
}

fn max_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

fn run_full(sys: &Sys) -> BseResult {
    run_bse_full(
        &sys.mol,
        &sys.obs,
        &sys.dfbs,
        Operator::coulomb(),
        &sys.scf,
        &pdep_cfg(sys.frozen),
        sys.frozen,
    )
    .unwrap_or_else(|e| panic!("{}: run_bse_full failed: {e:?}", sys.label))
}

/// Compares ferric's full and TDA spectra with the reference and returns them.
fn case(
    system: &str,
    basis_name: &str,
    frozen: usize,
    tol_omega: f64,
) -> (Sys, BseResult, BseResult) {
    let sys = load_system(system, basis_name, frozen);
    let ctx = format!("{} BSE-full", sys.label);
    let r = &sys.r;
    let nocc = r["nocc"].as_u64().unwrap() as usize;
    let nvir = r["nvir"].as_u64().unwrap() as usize;
    let nov = nocc * nvir;
    let ka = kernel(r, "kernel_a", nov, &ctx);
    let b = kernel(r, "kernel_b", nov, &ctx);
    let om_ref = vec_f64(r, "/bse_full/omega", &ctx);
    let n = om_ref.len();
    let gs = groups(r, "/bse_full/groups", &ctx);

    // Anchor: the stored kernels read back, with the reference's own QP
    // energies, reproduce the stored spectrum.
    let eps_ref = vec_f64(r, "/qp/eps_qp", &ctx);
    let (om_back, f_back) = reference_spectrum(&sys, &ka, Some(&b), &eps_ref, n);
    check_vec(&ctx, "kernel read-back Omega", &om_back, &om_ref, 1e-10);
    check_vec(
        &ctx,
        "kernel read-back f (groups)",
        &group_sums(&f_back, &gs),
        &vec_f64(r, "/bse_full/group_osc_strength", &ctx),
        1e-10,
    );

    let full = run_full(&sys);
    assert_eq!(full.method, BseMethod::Full);
    assert_eq!((full.nocc, full.nvir), (nocc, nvir), "{ctx}: window");
    assert!(full.omega.len() >= n, "{ctx}: too few states");

    // The headline: ferric vs the stored kernels on ferric's own QP energies.
    let (om_k, f_k) = reference_spectrum(&sys, &ka, Some(&b), &full.eps_qp, n);
    check_vec(
        &ctx,
        "Omega (ferric QP on the diagonal)",
        &full.omega[..n],
        &om_k,
        tol_omega,
    );
    check_vec(
        &ctx,
        "f (groups, ferric QP on the diagonal)",
        &group_sums(&full.oscillator_strength[..n], &gs),
        &group_sums(&f_k, &gs),
        TOL_F,
    );
    // Raw Omega against the generator's own QP energies.
    check_vec(&ctx, "Omega raw", &full.omega[..n], &om_ref, TOL_OMEGA_RAW);

    // Negative controls.
    let tda_ref = vec_f64(r, "/bse_tda/omega", &ctx);
    let miss = |what: &str, got: &[f64], want: &[f64]| {
        let d = max_diff(&got[..want.len().min(got.len())], want);
        eprintln!("{ctx}: control {what}: max |d| {d:.3e} Ha");
        assert!(
            d > MUST_MISS_FACTOR * tol_omega,
            "{ctx}: control '{what}' did not miss ({d:.2e} Ha): B is not exercised"
        );
    };
    miss("full vs reference TDA", &full.omega, &tda_ref);
    let b_bare = vec_f64(r, "/controls/bse_full_b_with_bare_exchange/omega", &ctx);
    miss("full vs B with bare exchange", &full.omega, &b_bare);
    let tda = run_bse_tda(
        &sys.mol,
        &sys.obs,
        &sys.dfbs,
        Operator::coulomb(),
        &sys.scf,
        &pdep_cfg(frozen),
        frozen,
    )
    .unwrap();
    assert_eq!(tda.method, BseMethod::Tda);
    assert_eq!((tda.nocc, tda.nvir), (nocc, nvir), "{ctx}: TDA window");
    let (om_t, f_t) = reference_spectrum(&sys, &ka, None, &tda.eps_qp, n);
    check_vec(
        &ctx,
        "TDA Omega (ferric QP on the diagonal)",
        &tda.omega[..n],
        &om_t,
        tol_omega,
    );
    let tda_gs = groups(r, "/bse_tda/groups", &ctx);
    check_vec(
        &ctx,
        "TDA f (groups, ferric QP on the diagonal)",
        &group_sums(&tda.oscillator_strength[..n], &tda_gs),
        &group_sums(&f_t, &tda_gs),
        TOL_F,
    );
    check_vec(
        &ctx,
        "TDA Omega raw",
        &tda.omega[..n],
        &tda_ref[..n],
        TOL_OMEGA_RAW,
    );
    miss("run_bse_tda vs reference full", &tda.omega, &om_ref);
    // The same QP energies on both paths, and the coupling lowers Omega.
    assert_eq!(
        tda.eps_qp, full.eps_qp,
        "{ctx}: QP energies differ between TDA and full"
    );
    assert!(
        full.omega[0] < tda.omega[0],
        "{ctx}: B must lower the lowest root"
    );
    eprintln!(
        "{ctx}: lowest {:.5} eV full vs {:.5} eV TDA",
        full.omega[0] * HA_TO_EV,
        tda.omega[0] * HA_TO_EV
    );
    (sys, full, tda)
}

#[test]
#[ignore = "validation: BSE full"]
fn h2o_cc_pvdz() {
    let _ = case("h2o", "cc-pvdz", 0, TOL_OMEGA);
}

#[test]
#[ignore = "validation: BSE full"]
fn h2o_aug_cc_pvdz() {
    let _ = case("h2o", "aug-cc-pvdz", 0, TOL_OMEGA);
}

#[test]
#[ignore = "validation: BSE full"]
fn nh3_cc_pvdz() {
    let _ = case("nh3", "cc-pvdz", 0, TOL_OMEGA_DEGENERATE);
}

/// Water with the O 1s frozen. The quasiparticle energies are compared by
/// absolute orbital, so an index offset misses by the orbital spacing
/// (>= 0.05 Ha), and the all-electron reference must be missed, by the size
/// of the core effect and not more.
#[test]
#[ignore = "validation: BSE full"]
fn h2o_cc_pvdz_frozen_core() {
    let (sys, full, tda) = case("h2o", "cc-pvdz", 1, TOL_OMEGA);
    let ctx = format!("{} vs all-electron", sys.label);
    let homo = full.nocc - 1;
    let eps_ref = vec_f64(&sys.r, "/qp/eps_qp", &ctx);
    assert_eq!(full.eps_qp.len(), eps_ref.len(), "{ctx}: active orbitals");
    check_vec(
        &ctx,
        "eps_qp HOMO-2..LUMO+2",
        &full.eps_qp[homo - 2..homo + 4],
        &eps_ref[homo - 2..homo + 4],
        TOL_QP,
    );
    let all = reference("h2o", "cc-pvdz");
    for (what, got) in [("bse_full", &full), ("bse_tda", &tda)] {
        let want = vec_f64(&all, &format!("/{what}/omega"), &ctx);
        let d = max_diff(&got.omega[..want.len()], &want);
        eprintln!("{ctx}: {what} moved by {d:.3e} Ha");
        assert!(
            d > MUST_MISS_FACTOR * TOL_OMEGA_RAW,
            "{ctx}: {what}: {d:.2e}"
        );
        assert!(d < 1e-3, "{ctx}: {what}: a core effect of {d:.2e} Ha");
    }
}

#[test]
#[ignore = "validation: BSE full"]
fn base64_decoder_matches_python_b64encode() {
    let bytes = base64_decode("AAAAAAAA8D8AAAAAAADQvw==");
    let v: Vec<f64> = bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_le_bytes(*c))
        .collect();
    assert_eq!(v, vec![1.0, -0.25]);
}
