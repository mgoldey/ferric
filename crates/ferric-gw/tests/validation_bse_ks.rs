//! VALIDATION tier — BSE on a Kohn–Sham starting point (G0W0@PBE0 -> BSE, and
//! G0W0@PBE -> BSE with the O 1s frozen), `run_bse_full_ks_on` /
//! `run_bse_tda_ks_on`.
//!
//! ```text
//! OPENBLAS_NUM_THREADS=1 cargo test -p ferric-gw --release --test validation_bse_ks \
//!     -- --ignored --nocapture --test-threads=1
//! ```
//!
//! # What is compared, and with what
//!
//! Reference: `testdata/reference/validation/bse_ks/h2o_cc-pvdz.json` from
//! `scripts/validation/gen_bse_ks.py`: an INDEPENDENT numpy BSE on PySCF PBE0
//! orbitals (nothing in it calls ferric) that stores the QP-free kernels
//! `K_A = A - diag` and `B` with W built from the KS energies. As in
//! `validation_bse_full.rs`, this test puts FERRIC'S OWN quasiparticle energies on
//! the diagonal and re-solves (own `eigh` code), so the comparison contains no GW
//! difference: it tests the KS orbitals, the screening on KS energies, the A/B
//! assembly, the Casida solve and the oscillator strengths on a KS reference. The
//! generator ties its A and B builders to PySCF `tdscf.rhf.get_ab` run on the KS
//! orbitals (<= 1e-10) and its Casida solve to a dense RPA diagonalization.
//!
//! The G0W0@PBE0 quasiparticle energies that go on the diagonal are checked here
//! against the PySCF `gw_ac` reference of `gw_hybrid_reference.rs` (grid-free
//! `exact` block, HOMO-2 .. LUMO+2).
//!
//! # Frozen core
//!
//! `h2o_cc-pvdz_pbe_fc1.json` is the same construction on PBE orbitals over the
//! active orbitals: the O 1s is absent from W, from the self-energy sum and from
//! the (ia) space, and present in Sigma_x, because v_xc is that of the whole
//! density. Its quasiparticle energies are the grid-free `g0w0_pbe_fc1` block of
//! `gw/h2o_cc-pvdz.json`. The bars are the all-electron ones: freezing removes
//! terms from the sums on both sides and adds no approximation to the comparison.
//!
//! # NOT validated
//!
//! * Against a published BSE code (MOLGW, BerkeleyGW, Turbomole): none was
//!   available. Absolute BSE@PBE0 numbers are a method choice, not a graded row.
//! * Systems beyond water; basis sets beyond cc-pVDZ; range-separated hybrids
//!   (their SCF exchange is RI-K only in ferric); more than one frozen orbital;
//!   open shell.
//!
//! # Negative controls
//!
//! * The HF-based BSE-TDA on the SAME orbitals (no v_mf shift) misses the KS route.
//! * Full vs TDA on the same QP energies misses (B is exercised).

use std::path::{Path, PathBuf};

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_dft::grid::AtomicGridConfig;
use ferric_gw::bse::{run_bse_full_ks_on, run_bse_tda_ks_on, run_bse_tda_on, BseMethod, BseResult};
use ferric_gw::vxc_mo::{vxc_diagonal_mo_on_grids, JkRoute};
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_rpa::config::{Eigensolver, PdepRpaConfig, QuadratureConfig, QuadratureScheme};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::{PreparedSystem, ScfResult};
use ferric_testkit::reference::num_ctx;
use ndarray::{Array1, Array2};
use ndarray_linalg::{Eigh, UPLO};
use serde_json::Value;

const ROW_DIR: &str = "testdata/reference/validation/bse_ks";
const HYBRID_GW_REF: &str = "testdata/reference/validation/gw_hybrid/h2o_cc-pvdz.json";
const MOL_DIR: &str = "testdata/molecules/validation";
const HA_TO_EV: f64 = 27.211_386_245_988;
const N_QUAD: usize = 100;

/// Omega: ferric vs the stored kernels re-solved on ferric's QP energies.
const TOL_OMEGA: f64 = 2e-9;
/// Oscillator strengths.
const TOL_F: f64 = 3e-8;
const TOL_E_SCF: f64 = 1e-9;
const TOL_ENUC: f64 = 1e-9;
const TOL_EPS_MF: f64 = 3e-8;
/// ferric's G0W0@PBE0 QP energies vs the PySCF grid-free block (the pade
/// continuation both sides use; gw_hybrid_reference.rs measured 2.1e-9 Ha).
const TOL_QP: f64 = 1e-6;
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
fn reference(file: &str) -> Value {
    let path = workspace_root().join(ROW_DIR).join(file);
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| {
        panic!(
            "missing validation reference {} ({e}); regenerate with \
             scripts/validation/gen_bse_ks.py: a missing reference is a failure, never a skip",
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

/// Lowest `n` Omega and length-gauge f of (K_A + diag(eps_qp), `b`).
fn reference_spectrum(
    sys: &Sys,
    ka: &Array2<f64>,
    b: &Array2<f64>,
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
    let (w, x) = casida(&a, b);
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

struct Sys {
    label: String,
    r: Value,
    psys: PreparedSystem,
    aux_bs: ferric_core::basis::BasisSet,
    scf: ScfResult,
    vxc: Array1<f64>,
}

fn ks_config(xc: &str) -> RhfConfig {
    // Exact J and K, the flat default grid, as the reference (gen_gw_hybrid.py).
    let mut c = RhfConfig::default()
        .with_xc(xc)
        .with_df_j_aux(ferric_scf::options::AuxBasis::Off)
        .with_max_iter(400)
        .with_energy_conv(1e-11)
        .with_density_conv(1e-10)
        .with_dft_grid(AtomicGridConfig::default());
    c.df_k_aux = Some(ferric_scf::options::AuxBasis::Off);
    c
}

/// Water / cc-pVDZ on the functional reference `file` names.
fn load_system(file: &str) -> Sys {
    let (system, basis_name) = ("h2o", "cc-pvdz");
    let r = reference(file);
    let xc = r["xc"].as_str().expect("xc").to_string();
    let label = format!("{system}/{basis_name}@{}", xc.to_uppercase());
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
    let obs_bs = basis::bundled(basis_name).unwrap();
    let aux_name = r["aux"].as_str().expect("aux").to_string();
    let aux_bs = basis::bundled(&aux_name).unwrap();
    let obs = PreparedBasis::new(&mol, &obs_bs).unwrap();
    let bounds = SchwarzBounds::compute(Operator::coulomb(), &obs).unwrap();
    let scf = solve_rhf(
        &ParallelContext::default(),
        &mol,
        &obs,
        Operator::coulomb(),
        &bounds,
        &ks_config(&xc),
    )
    .unwrap_or_else(|e| panic!("{label}: RKS failed: {e:?}"));
    assert!(scf.converged, "{label}: RKS did not converge");
    check_close(
        &label,
        "E_RKS",
        scf.energy,
        num_ctx(&r, "/rks/energy", &label),
        TOL_E_SCF,
    );
    check_vec(
        &label,
        "eps_ks",
        scf.eps_r(),
        &vec_f64(&r, "/rks/mo_energy", &label),
        TOL_EPS_MF,
    );
    let (vxc, vxc_b) = vxc_diagonal_mo_on_grids(
        &mol,
        &obs_bs,
        &xc,
        &scf,
        &AtomicGridConfig::default(),
        &AtomicGridConfig::default_nlc(),
        JkRoute::default(),
    )
    .unwrap();
    assert_eq!(
        vxc, vxc_b,
        "{label}: restricted reference gives equal spins"
    );
    let psys = PreparedSystem::new(mol, &obs_bs).unwrap();
    Sys {
        label,
        r,
        psys,
        aux_bs,
        scf,
        vxc,
    }
}

fn run_ks(sys: &Sys, method: BseMethod, frozen_core: usize) -> BseResult {
    let cfg = pdep_cfg(frozen_core);
    let aux = sys.psys.prepare_aux(&sys.aux_bs).unwrap();
    match method {
        BseMethod::Full => run_bse_full_ks_on(&aux, &sys.scf, &sys.vxc, &cfg, frozen_core),
        BseMethod::Tda => run_bse_tda_ks_on(&aux, &sys.scf, &sys.vxc, &cfg, frozen_core),
    }
    .unwrap_or_else(|e| panic!("{}: KS-reference BSE failed: {e:?}", sys.label))
}

#[test]
#[ignore = "validation: BSE on a KS reference"]
fn h2o_cc_pvdz_pbe0() {
    let sys = load_system("h2o_cc-pvdz.json");
    let ctx = format!("{} BSE-full", sys.label);
    let r = &sys.r;
    let nocc = r["nocc"].as_u64().unwrap() as usize;
    let nvir = r["nvir"].as_u64().unwrap() as usize;
    let nov = nocc * nvir;
    let ka = kernel(r, "kernel_a", nov, &ctx);
    let b = kernel(r, "kernel_b", nov, &ctx);
    let om_ref = vec_f64(r, "/bse_full_on_ks_energies/omega", &ctx);
    let n = om_ref.len();
    let gs = groups(r, "/bse_full_on_ks_energies/groups", &ctx);

    // Anchor: the stored kernels read back, on the KS energies, reproduce the
    // stored spectrum (decoding and layout).
    let eps_ks = vec_f64(r, "/rks/mo_energy", &ctx);
    let (om_back, f_back) = reference_spectrum(&sys, &ka, &b, &eps_ks, n);
    check_vec(&ctx, "kernel read-back Omega", &om_back, &om_ref, 1e-10);
    check_vec(
        &ctx,
        "kernel read-back f (groups)",
        &group_sums(&f_back, &gs),
        &vec_f64(r, "/bse_full_on_ks_energies/group_osc_strength", &ctx),
        1e-10,
    );

    let full = run_ks(&sys, BseMethod::Full, 0);
    assert_eq!(full.method, BseMethod::Full);
    assert_eq!((full.nocc, full.nvir), (nocc, nvir), "{ctx}: window");
    assert!(full.omega.len() >= n, "{ctx}: too few states");

    // The G0W0@PBE0 QP energies on the diagonal vs PySCF's grid-free block.
    {
        let path = workspace_root().join(HYBRID_GW_REF);
        let hy: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let orbs: Vec<usize> = hy["g0w0_pbe0"]["orbs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as usize)
            .collect();
        let want = vec_f64(&hy, "/g0w0_pbe0/exact/eps_qp", &ctx);
        let got: Vec<f64> = orbs.iter().map(|&p| full.eps_qp[p]).collect();
        check_vec(&ctx, "G0W0@PBE0 eps_qp (window)", &got, &want, TOL_QP);
    }

    // The headline: ferric vs the stored kernels on ferric's own QP energies.
    let (om_k, f_k) = reference_spectrum(&sys, &ka, &b, &full.eps_qp, n);
    check_vec(
        &ctx,
        "Omega (ferric QP on the diagonal)",
        &full.omega[..n],
        &om_k,
        TOL_OMEGA,
    );
    check_vec(
        &ctx,
        "f (groups, ferric QP on the diagonal)",
        &group_sums(&full.oscillator_strength[..n], &gs),
        &group_sums(&f_k, &gs),
        TOL_F,
    );

    // Negative controls.
    let miss = |what: &str, got: &[f64], want: &[f64], tol: f64| {
        let d = max_diff(&got[..want.len().min(got.len())], want);
        eprintln!("{ctx}: control {what}: max |d| {d:.3e} Ha");
        assert!(
            d > MUST_MISS_FACTOR * tol,
            "{ctx}: control '{what}' did not miss ({d:.2e} Ha)"
        );
    };
    // The HF-based route on these same PBE0 orbitals leaves out Sigma_x - v_mf:
    // the QP energies, and with them Omega, must move by far more than the bar.
    // (TDA, which needs no stable A-B; the full problem on those QP energies is
    // refused as unstable, which is the same defect seen from the other side.)
    let tda = run_ks(&sys, BseMethod::Tda, 0);
    let no_shift = {
        let aux = sys.psys.prepare_aux(&sys.aux_bs).unwrap();
        run_bse_tda_on(&aux, &sys.scf, &pdep_cfg(0), 0).unwrap()
    };
    let d_qp = max_diff(&tda.eps_qp, &no_shift.eps_qp);
    eprintln!("{ctx}: control no Sigma_x - v_mf: max |d eps_qp| {d_qp:.3e} Ha");
    assert!(d_qp > 1e-3, "{ctx}: v_mf is not reaching the QP equation");
    miss(
        "TDA vs no-shift TDA",
        &tda.omega,
        &no_shift.omega,
        TOL_OMEGA,
    );

    // B is exercised: full and TDA differ on the SAME QP energies, and the
    // coupling lowers the lowest root.
    assert_eq!(tda.method, BseMethod::Tda);
    assert_eq!(
        tda.eps_qp, full.eps_qp,
        "{ctx}: QP energies differ between TDA and full"
    );
    miss(
        "full vs TDA (same QP energies)",
        &full.omega,
        &tda.omega,
        TOL_OMEGA,
    );
    assert!(
        full.omega[0] < tda.omega[0],
        "{ctx}: B must lower the lowest root"
    );
    eprintln!(
        "{ctx}: lowest {:.5} eV full vs {:.5} eV TDA; no-shift TDA {:.5} eV",
        full.omega[0] * HA_TO_EV,
        tda.omega[0] * HA_TO_EV,
        no_shift.omega[0] * HA_TO_EV
    );
}

#[test]
#[ignore = "validation: BSE on a KS reference"]
fn h2o_cc_pvdz_pbe_frozen_core() {
    let sys = load_system("h2o_cc-pvdz_pbe_fc1.json");
    let r = &sys.r;
    let (nocc, nvir) = (4, 19);
    let ka = kernel(r, "kernel_a", nocc * nvir, &sys.label);
    let kb = kernel(r, "kernel_b", nocc * nvir, &sys.label);
    let none = Array2::<f64>::zeros(kb.raw_dim());
    let mut lowest = Vec::new();
    for (method, block, b) in [
        (BseMethod::Full, "bse_full", &kb),
        (BseMethod::Tda, "bse_tda", &none),
    ] {
        let ctx = format!("{} frozen core 1, {block}", sys.label);
        let om_ref = vec_f64(r, &format!("/{block}/omega"), &ctx);
        let n = om_ref.len();
        let gs = groups(r, &format!("/{block}/groups"), &ctx);

        // Anchor: the stored kernels on the stored quasiparticle energies.
        let eps_ref = vec_f64(r, "/g0w0_all_active/eps_qp", &ctx);
        assert_eq!(eps_ref.len(), nocc + nvir, "{ctx}: active orbitals");
        let (om_back, _) = reference_spectrum(&sys, &ka, b, &eps_ref, n);
        check_vec(&ctx, "kernel read-back Omega", &om_back, &om_ref, 1e-10);

        let res = run_ks(&sys, method, 1);
        assert_eq!((res.nocc, res.nvir), (nocc, nvir), "{ctx}: window");
        assert_eq!(res.eps_qp.len(), nocc + nvir, "{ctx}: eps_qp");
        // eps_qp[p] is orbital p + 1; the reference window is absolute.
        let want = vec_f64(r, "/g0w0/eps_qp", &ctx);
        let got: Vec<f64> = r["g0w0"]["orbs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| res.eps_qp[p.as_u64().unwrap() as usize - 1])
            .collect();
        check_vec(&ctx, "G0W0@PBE eps_qp (window)", &got, &want, TOL_QP);

        let (om_k, f_k) = reference_spectrum(&sys, &ka, b, &res.eps_qp, n);
        check_vec(
            &ctx,
            "Omega (ferric QP on the diagonal)",
            &res.omega[..n],
            &om_k,
            TOL_OMEGA,
        );
        check_vec(
            &ctx,
            "f (groups, ferric QP on the diagonal)",
            &group_sums(&res.oscillator_strength[..n], &gs),
            &group_sums(&f_k, &gs),
            TOL_F,
        );
        // MEASURE: each side on its own quasiparticle energies.
        eprintln!(
            "{ctx}: MEASURE Omega, own QP energies: max |d| {:.3e} Ha",
            max_diff(&res.omega[..n], &om_ref)
        );
        lowest.push(res.omega[0]);
    }
    assert!(
        lowest[1] - lowest[0] > MUST_MISS_FACTOR * TOL_OMEGA,
        "B must lower the lowest root: full {:.8}, TDA {:.8}",
        lowest[0],
        lowest[1]
    );
}

#[test]
#[ignore = "validation: BSE on a KS reference"]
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
