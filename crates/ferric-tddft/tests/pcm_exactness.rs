//! Exactness anchors and internal consistency of `run_tddft` with IEF-PCM
//! (runs on every commit; the PySCF anchors are in `validation_tddft_pcm.rs`).
//!
//! * ε → 1 (reaction field and kernel) reproduces the vacuum roots, and
//!   ε∞ → 1 in the kernel alone reproduces the run without the kernel term.
//! * The PCM kernel term moves the roots (it is not silently dropped).
//! * Dense = Davidson with the PCM term, TDA and Casida.
//! * The UKS route on a closed shell gives the RKS singlets (PCM term with
//!   the spin-summed density) and triplets (no PCM term).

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
const N: usize = 6;
/// Water's optical dielectric (1.3328²).
const EPS_INF: f64 = 1.776_355_84;

struct Sys {
    mol: Molecule,
    obs: PreparedBasis,
    dfbs: PreparedBasis,
}

fn formaldehyde() -> Sys {
    let mol = Molecule::load_xyz("../../testdata/molecules/h2co.xyz").unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("6-31g").unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    Sys { mol, obs, dfbs }
}

fn scf(s: &Sys, xc: Option<&str>, pcm: Option<PcmConfig>, unrestricted: bool) -> ScfResult {
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &s.obs).unwrap();
    let mut cfg = RhfConfig::default()
        .with_df_j_aux(ferric_scf::options::AuxBasis::parse("def2-universal-jkfit").unwrap())
        .with_df_k_aux(ferric_scf::options::AuxBasis::parse("def2-universal-jkfit").unwrap())
        .with_density_conv(1e-9);
    cfg.xc = xc.map(str::to_string);
    cfg.pcm = pcm;
    let ctx = ParallelContext::default();
    let r = if unrestricted {
        solve_uhf(&ctx, &s.mol, &s.obs, &bounds, &cfg)
    } else {
        solve_rhf(&ctx, &s.mol, &s.obs, op, &bounds, &cfg)
    }
    .unwrap();
    assert!(r.converged);
    r
}

fn roots(
    s: &Sys,
    r: &ScfResult,
    xc: Option<&str>,
    method: TddftMethod,
    spin: ResponseSpin,
    solver: TddftSolver,
    pcm: Option<TddftPcm>,
) -> TddftResult {
    let cfg = TddftConfig {
        n_roots: N,
        method,
        xc: xc.map(str::to_string),
        solver,
        spin,
        pcm,
        ..Default::default()
    };
    run_tddft(&s.mol, &s.obs, &s.dfbs, r, &cfg).unwrap()
}

fn max_dev_ev(a: &TddftResult, b: &TddftResult) -> f64 {
    a.excitation_energies
        .iter()
        .zip(&b.excitation_energies)
        .map(|(x, y)| (x - y).abs() * HARTREE_TO_EV)
        .fold(0.0, f64::max)
}

fn water_pcm() -> PcmConfig {
    PcmConfig::for_solvent("water").unwrap()
}

/// Catches: a PCM term that survives ε → 1 (an offset, or a dielectric
/// read from the wrong field), and a kernel term that is not linear in
/// f(ε∞). Also the "ε = 1 reproduces vacuum" control of the campaign.
#[test]
fn unit_dielectric_limits_reproduce_vacuum_and_the_kernel_free_run() {
    let s = formaldehyde();
    let (tda, sing, dav) = (
        TddftMethod::Tda,
        ResponseSpin::Singlet,
        TddftSolver::Davidson,
    );
    let vac = scf(&s, None, None, false);
    let r_vac = roots(&s, &vac, None, tda, sing, dav, None);
    let near1 = PcmConfig::with_epsilon(1.0 + 1e-10).unwrap();
    let r1 = scf(&s, None, Some(near1.clone()), false);
    let neq1 = TddftPcm::nonequilibrium(near1, 1.0 + 1e-10).unwrap();
    let r_near1 = roots(&s, &r1, None, tda, sing, dav, Some(neq1));
    let d = max_dev_ev(&r_vac, &r_near1);
    assert!(
        d < 1e-7,
        "eps, eps_inf -> 1: roots differ from vacuum by {d:e} eV"
    );

    let sol = scf(&s, None, Some(water_pcm()), false);
    let free = roots(&s, &sol, None, tda, sing, dav, None);
    let k1 = TddftPcm::nonequilibrium(water_pcm(), 1.0 + 1e-10).unwrap();
    let r_k1 = roots(&s, &sol, None, tda, sing, dav, Some(k1));
    let d = max_dev_ev(&free, &r_k1);
    assert!(
        d < 1e-7,
        "eps_inf -> 1: roots differ from the kernel-free run by {d:e} eV"
    );

    // The term itself is not zero: water's eps_inf moves the roots.
    let neq = TddftPcm::nonequilibrium(water_pcm(), EPS_INF).unwrap();
    let r_neq = roots(&s, &sol, None, tda, sing, dav, Some(neq));
    let d = max_dev_ev(&free, &r_neq);
    assert!(
        d > 1e-2,
        "the PCM kernel term moves the roots by only {d:e} eV"
    );
    // And the solvated reference moves them from vacuum.
    let d = max_dev_ev(&r_vac, &r_neq);
    assert!(d > 1e-2, "PCM moves the roots from vacuum by only {d:e} eV");
}

/// Catches: a PCM term in one solver path and not the other, or in A and
/// not B (the Casida products).
#[test]
fn dense_and_davidson_agree_with_the_pcm_term() {
    let s = formaldehyde();
    let sol = scf(&s, None, Some(water_pcm()), false);
    for pcm in [
        TddftPcm::nonequilibrium(water_pcm(), EPS_INF).unwrap(),
        TddftPcm::equilibrium(water_pcm()),
    ] {
        for method in [TddftMethod::Tda, TddftMethod::Casida] {
            let run = |solver| {
                roots(
                    &s,
                    &sol,
                    None,
                    method,
                    ResponseSpin::Singlet,
                    solver,
                    Some(pcm.clone()),
                )
            };
            let (d, v) = (run(TddftSolver::Dense), run(TddftSolver::Davidson));
            let dev = max_dev_ev(&d, &v);
            assert!(
                dev < 1e-6,
                "{method:?} {:?}: dense vs Davidson {dev:e} eV",
                pcm.solvation
            );
        }
    }
}

/// Catches: an unrestricted PCM term on one spin only, without the
/// cross-spin blocks, or with the restricted factor 2. On a closed shell
/// the UKS roots are the RKS singlets (with the PCM term) and the RKS
/// triplets (whose transition density has no charge, so no PCM term).
#[test]
fn unrestricted_route_on_a_closed_shell_is_singlets_plus_triplets() {
    let s = formaldehyde();
    let xc = Some("PBE");
    let pcm = TddftPcm::nonequilibrium(water_pcm(), EPS_INF).unwrap();
    let dav = TddftSolver::Davidson;
    let r = scf(&s, xc, Some(water_pcm()), false);
    let u = scf(&s, xc, Some(water_pcm()), true);
    let de = (r.energy - u.energy).abs();
    assert!(de < 1e-8, "closed-shell UKS vs RKS PCM energy {de:e}");
    for method in [TddftMethod::Tda, TddftMethod::Casida] {
        let sing = roots(
            &s,
            &r,
            xc,
            method,
            ResponseSpin::Singlet,
            dav,
            Some(pcm.clone()),
        );
        let trip = roots(
            &s,
            &r,
            xc,
            method,
            ResponseSpin::Triplet,
            dav,
            Some(pcm.clone()),
        );
        let mut both: Vec<f64> = sing
            .excitation_energies
            .iter()
            .chain(&trip.excitation_energies)
            .copied()
            .collect();
        both.sort_by(f64::total_cmp);
        let cfg = TddftConfig {
            n_roots: N,
            method,
            xc: xc.map(str::to_string),
            solver: dav,
            pcm: Some(pcm.clone()),
            ..Default::default()
        };
        let ur = run_tddft(&s.mol, &s.obs, &s.dfbs, &u, &cfg).unwrap();
        for (k, (a, b)) in ur.excitation_energies.iter().zip(&both).enumerate() {
            let d = (a - b).abs() * HARTREE_TO_EV;
            assert!(
                d < 1e-5,
                "{method:?} root {k}: UKS {a} vs RKS {b} ({d:e} eV)"
            );
        }
    }
}

/// The cavity matrices (`PCM_SETUP_MATRICES` blocks of `nt x nt`) are budgeted
/// before they are allocated: a budget just under that peak is refused with
/// `MemoryExhausted` naming the PCM setup, and a generous one runs.
#[test]
fn the_pcm_setup_peak_is_checked_against_the_memory_budget_up_front() {
    let s = formaldehyde();
    let pcm = water_pcm();
    let r = scf(&s, None, Some(pcm.clone()), false);
    let nt = ferric_pcm::build_cavity(&s.mol, &pcm.cavity_config())
        .unwrap()
        .len();
    let peak = 8 * nt * nt * std::mem::size_of::<f64>();
    let with_budget = |bytes: usize| {
        let cfg = TddftConfig {
            n_roots: 3,
            solver: TddftSolver::Dense,
            pcm: Some(TddftPcm::nonequilibrium(pcm.clone(), EPS_INF).unwrap()),
            memory_budget_bytes: Some(bytes),
            ..TddftConfig::new(3, TddftMethod::Tda)
        };
        run_tddft(&s.mol, &s.obs, &s.dfbs, &r, &cfg)
    };
    match with_budget(peak * 9 / 10) {
        Err(ferric_core::FerricError::MemoryExhausted(msg)) => {
            assert!(msg.contains("PCM"), "{msg}")
        }
        other => panic!("expected MemoryExhausted, got {:?}", other.map(|_| ())),
    }
    assert!(with_budget(peak * 40).is_ok());
}

/// A solvent response on a reference converged in another model is refused,
/// not silently combined: vacuum SCF, a different dielectric, and the same
/// model (accepted).
#[test]
fn a_response_on_a_reference_from_another_solvent_model_is_refused() {
    let s = formaldehyde();
    let resp = TddftPcm::nonequilibrium(water_pcm(), EPS_INF).unwrap();
    let cfg = TddftConfig {
        n_roots: 2,
        solver: TddftSolver::Dense,
        pcm: Some(resp),
        ..TddftConfig::new(2, TddftMethod::Tda)
    };
    let run = |r: &ScfResult| run_tddft(&s.mol, &s.obs, &s.dfbs, r, &cfg);

    let vacuum = scf(&s, None, None, false);
    let err = run(&vacuum).map(|_| ()).unwrap_err().to_string();
    assert!(err.contains("records none"), "{err}");

    let other = scf(
        &s,
        None,
        Some(PcmConfig::with_epsilon(10.0).unwrap()),
        false,
    );
    let err = run(&other).map(|_| ()).unwrap_err().to_string();
    assert!(err.contains("differs"), "{err}");

    assert!(run(&scf(&s, None, Some(water_pcm()), false)).is_ok());
}
