//! Limits of the SRSH-PBE family that libxc ships under their own names
//! (runs on every commit; the PySCF anchors are `validation_tddft_pcm.rs`).
//!
//! | SRSH name | equals |
//! |---|---|
//! | `SRSH-PBE(alpha=0.2, eps=1, omega=0.2)` | `HYB_GGA_XC_LRC_WPBEH` (LRC-ωPBEh) |
//! | `SRSH-PBE(alpha=0, eps=1, omega=0.3)` | `HYB_GGA_XC_LRC_WPBE` (LRC-ωPBE) |
//! | `SRSH-PBE(alpha=0.25, beta=0, omega=0.2)` | `PBE0` |
//!
//! The first two resolve to the same exact-exchange coefficients and ω and
//! a pointwise-identical semilocal part (`ferric_dft::srsh` unit test
//! `named_limits_of_the_family`), so the SCF energy and every root agree to
//! SCF-convergence noise: formaldehyde (RKS singlets and triplets) and NH2
//! (UKS) / 6-31G, gas and IEF-PCM (nonequilibrium), TDA and Casida,
//! oscillator strengths: the ε = 1 corner with α = 0.2 and with α = 0
//! (c_sr = 0, where a zero coefficient could take a different code path).
//! libxc's `HYB_GGA_XC_HJS_PBE` is NOT the α + β = 0 limit (its full-range
//! exchange is HJS at ω = 0, not PBE; `ferric_dft::srsh` unit test
//! `hjs_pbe_is_not_the_alpha_plus_beta_zero_limit`); that edge (c_lr = 0) is
//! anchored to PySCF instead (point S0 of the SRSH matrix).
//!
//! β = 0 is PBE0 in the semilocal part (HJS weight 0) and in the response
//! (long-range increment c_lr − c_sr = 0), exactly: the response of either
//! name on the SAME orbitals agrees to roundoff. The SCF differs only in how
//! the fitted exchange is assembled (SRSH, ω > 0: c K_fit[erfc] + c
//! K_fit[erf], each in its own metric; PBE0: c K_fit[1/r]), so its energy
//! agrees to the RI fit difference, printed and held to a sanity bound only.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_pcm::PcmConfig;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::uhf::solve_uhf;
use ferric_scf::ScfResult;
use ferric_tddft::{
    run_tddft, ResponseSpin, TddftConfig, TddftMethod, TddftPcm, TddftResult, TddftSolver,
};

const HARTREE_TO_EV: f64 = 27.211_386_245_988;
const N: usize = 5;
/// Water's optical dielectric (1.3328²).
const EPS_INF: f64 = 1.776_355_84;
const E_TOL: f64 = 1e-8;
const W_TOL_EV: f64 = 1e-6;
const F_TOL: f64 = 1e-6;
/// β = 0 vs PBE0 SCF energy: the RI-K assembly difference (sanity bound,
/// not an exactness claim).
const B0_SCF_SANITY: f64 = 1e-4;

const PAIRS: [(&str, &str); 2] = [
    (
        "SRSH-PBE(alpha=0.2, eps=1, omega=0.2)",
        "HYB_GGA_XC_LRC_WPBEH",
    ),
    ("SRSH-PBE(alpha=0, eps=1, omega=0.3)", "HYB_GGA_XC_LRC_WPBE"),
];
const B0: &str = "SRSH-PBE(alpha=0.25, beta=0, omega=0.2)";

struct Sys {
    mol: Molecule,
    obs: PreparedBasis,
    dfbs: PreparedBasis,
}

fn sys(xyz: &str, mult: usize) -> Sys {
    let mol = Molecule::load_xyz_with_charge(&format!("../../testdata/molecules/{xyz}"), 0, mult)
        .unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("6-31g").unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    Sys { mol, obs, dfbs }
}

fn scf(s: &Sys, xc: &str, pcm: Option<PcmConfig>) -> ScfResult {
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &s.obs).unwrap();
    let mut cfg = RhfConfig::default()
        .with_df_j_aux(ferric_scf::options::AuxBasis::parse("def2-universal-jkfit").unwrap())
        .with_df_k_aux(ferric_scf::options::AuxBasis::parse("def2-universal-jkfit").unwrap())
        .with_ri_j_precision(ferric_scf::df_j::RiJPrecision::F64)
        .with_density_conv(1e-10);
    cfg.xc = Some(xc.to_string());
    cfg.pcm = pcm;
    let ctx = ParallelContext::default();
    let r = if s.mol.multiplicity > 1 {
        solve_uhf(&ctx, &s.mol, &s.obs, &bounds, &cfg)
    } else {
        solve_rhf(&ctx, &s.mol, &s.obs, op, &bounds, &cfg)
    }
    .unwrap();
    assert!(r.converged, "{xc}: SCF did not converge");
    r
}

fn roots(
    s: &Sys,
    r: &ScfResult,
    xc: &str,
    method: TddftMethod,
    spin: ResponseSpin,
    pcm: Option<TddftPcm>,
) -> TddftResult {
    let cfg = TddftConfig {
        n_roots: N,
        method,
        xc: Some(xc.to_string()),
        solver: TddftSolver::Davidson,
        spin,
        pcm,
        ..Default::default()
    };
    run_tddft(&s.mol, &s.obs, &s.dfbs, r, &cfg).unwrap()
}

/// Max |ΔΩ| (eV) and max |Δf| over the lowest `N` roots.
fn dev(a: &TddftResult, b: &TddftResult) -> (f64, f64) {
    let w = (0..N)
        .map(|k| (a.excitation_energies[k] - b.excitation_energies[k]).abs() * HARTREE_TO_EV)
        .fold(0.0, f64::max);
    let f = (0..N)
        .map(|k| (a.oscillator_strengths[k] - b.oscillator_strengths[k]).abs())
        .fold(0.0, f64::max);
    (w, f)
}

/// Every response path of `(xa on ra)` against `(xb on rb)`.
fn compare_responses(
    label: &str,
    s: &Sys,
    (xa, ra): (&str, &ScfResult),
    (xb, rb): (&str, &ScfResult),
    pcm: Option<TddftPcm>,
) {
    let spins: &[ResponseSpin] = if s.mol.multiplicity > 1 {
        &[ResponseSpin::Singlet]
    } else {
        &[ResponseSpin::Singlet, ResponseSpin::Triplet]
    };
    for &spin in spins {
        for method in [TddftMethod::Tda, TddftMethod::Casida] {
            let a = roots(s, ra, xa, method, spin, pcm.clone());
            let b = roots(s, rb, xb, method, spin, pcm.clone());
            let (dw, df) = dev(&a, &b);
            println!("{label} {method:?} {spin:?}: |dOmega| {dw:.1e} eV, |df| {df:.1e}");
            assert!(
                dw < W_TOL_EV && df < F_TOL,
                "{label} {method:?} {spin:?}: {xa} vs {xb}: {dw:e} eV, df {df:e}"
            );
        }
    }
}

fn envs(pcm: bool) -> Vec<(&'static str, Option<TddftPcm>)> {
    let mut v = vec![("gas", None)];
    if pcm {
        let neq =
            TddftPcm::nonequilibrium(PcmConfig::for_solvent("water").unwrap(), EPS_INF).unwrap();
        v.push(("pcm", Some(neq)));
    }
    v
}

fn check_pairs(s: &Sys, tag: &str, pcm: bool) {
    for (srsh, named) in PAIRS {
        for (env, pcm) in envs(pcm) {
            let pcm = pcm.as_ref();
            let ground = pcm.map(|p| p.pcm.clone());
            let ra = scf(s, srsh, ground.clone());
            let rb = scf(s, named, ground);
            let de = (ra.energy - rb.energy).abs();
            let label = format!("{tag} {env} {named}");
            println!(
                "{label}: E {:.10} vs {:.10} (|d| {de:.1e} Ha)",
                ra.energy, rb.energy
            );
            assert!(
                de < E_TOL,
                "{label}: {srsh} vs {named}: E differs by {de:e} Ha"
            );
            compare_responses(&label, s, (srsh, &ra), (named, &rb), pcm.cloned());
        }
    }
}

fn check_beta_zero(s: &Sys, tag: &str, pcm: bool) {
    for (env, pcm) in envs(pcm) {
        let pcm = pcm.as_ref();
        let ground = pcm.map(|p| p.pcm.clone());
        let r0 = scf(s, "PBE0", ground.clone());
        let rb = scf(s, B0, ground);
        let de = (r0.energy - rb.energy).abs();
        println!("{tag} {env} beta=0 vs PBE0: SCF |dE| {de:.2e} Ha (RI-K assembly; reported)");
        assert!(
            de < B0_SCF_SANITY,
            "{tag} {env}: beta = 0 SCF {de:e} Ha from PBE0"
        );
        // Same orbitals: the response is exactly PBE0's.
        let label = format!("{tag} {env} beta=0 on PBE0 orbitals");
        compare_responses(&label, s, (B0, &r0), ("PBE0", &r0), pcm.cloned());
    }
}

/// Every commit: formaldehyde in vacuum (RKS singlets and triplets).
#[test]
fn srsh_named_limits_rks_gas() {
    let s = sys("h2co.xyz", 1);
    check_pairs(&s, "formaldehyde/6-31g", false);
    check_beta_zero(&s, "formaldehyde/6-31g", false);
}

/// IEF-PCM and UKS (about 2 min in release; measured 2026-12-01: every
/// pair and both environments agree to 0 in E and roots; beta = 0 vs PBE0
/// SCF 2.4e-8 Ha).
#[test]
#[ignore = "slow: SRSH named limits in IEF-PCM and on UKS"]
fn srsh_named_limits_pcm_and_uks() {
    let s = sys("h2co.xyz", 1);
    check_pairs(&s, "formaldehyde/6-31g", true);
    check_beta_zero(&s, "formaldehyde/6-31g", true);
    let s = sys("nh2.xyz", 2);
    check_pairs(&s, "nh2/6-31g", true);
    check_beta_zero(&s, "nh2/6-31g", true);
}
