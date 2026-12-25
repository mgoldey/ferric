//! `run_tddft` with IEF-PCM implicit solvation against PySCF
//! `TDSCFWithSolvent` (linear-response PCM, nonequilibrium and equilibrium).
//!
//! References: `testdata/reference/validation/tddft_pcm/<mol>_6-31g.json`,
//! from `scripts/validation/gen_tddft_pcm_refs.py`. The PySCF cases are
//! `#[ignore]`d:
//!
//! ```text
//! OPENBLAS_NUM_THREADS=1 cargo test --release -p ferric-tddft --test validation_tddft_pcm \
//!     -- --ignored --nocapture --test-threads=1
//! ```
//!
//! # What is under test
//!
//! The reference SCF carries the static-ε reaction field; the response adds
//! `c · L_σᵀ Q_sym L_τ` to A and B where the Coulomb term sits, with `Q_sym`
//! at the optical `ε∞` (nonequilibrium) or the static `ε` (equilibrium)
//! (`book/src/19-tddft/07-pcm.md#pcm-kernel`). The reference is PySCF's
//! vacuum `get_ab` on its PCM SCF plus that block from PySCF's own `K`, `R`
//! and tessera integrals, checked inside the generator against PySCF's
//! `_B_dot_x` and its native `TDSCFWithSolvent` roots.
//!
//! # What is matched, and so what the bar is
//!
//! Everything `validation_tddft_embedded.rs` matches (bundled basis, RI-JK
//! reference SCF with J in f64, RSH exchange fit, response RI over
//! cc-pvdz-ri, flat (75, 110) grid), plus the solvent: PySCF's cavity
//! (110 points per sphere) is injected through `PcmConfig::cavity` with
//! Gaussian-smeared S/D and probes, so the solvent model is identical. The
//! bar is that file's `TOL_EV = 2e-5` eV.
//!
//! [`native_cavity_shift`] compares ferric's own default cavity (its
//! `solvent = "water"`: 110 points, point probes) by the solvent SHIFT, each
//! code against its own vacuum, to `NATIVE_SHIFT_TOL_EV`.
//!
//! # Teeth
//!
//! * Stored controls (TDA singlets): `no_response` (the PCM kernel term
//!   dropped), `swapped` (SCF at ε∞, kernel at ε) and, for the
//!   nonequilibrium anchor, the equilibrium roots (kernel at ε). Each must sit
//!   `NEG_CONTROL_FACTOR` bars from the reference, and ferric must reproduce
//!   the `no_response` and `swapped` controls themselves to the bar.
//! * The reference SCF energy (which carries `E_pcm`) to `SCF_TOL`.
//! * `pcm_exactness.rs` (every commit): ε, ε∞ → 1 recovers vacuum; dense =
//!   Davidson; the UKS route on a closed shell = RKS singlets + triplets.
//!
//! Mutations applied and reverted (2026-11-27) are recorded in
//! `site/src/reference/validation.md` (TDDFT IEF-PCM row).

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_dft::grid::AtomicGridConfig;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_pcm::matrices::SdKind;
use ferric_pcm::{PcmConfig, ProbeKind, Tessera};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::uhf::solve_uhf;
use ferric_scf::ScfResult;
use ferric_tddft::{
    run_tddft, ResponseSpin, TddftConfig, TddftMethod, TddftPcm, TddftResult, TddftSolver,
};
use serde_json::Value;

const HARTREE_TO_EV: f64 = 27.211_386_245_988;
/// Excitation-energy bar on the shared cavity (module docs).
const TOL_EV: f64 = 2e-5;
const TOL_HA: f64 = TOL_EV / HARTREE_TO_EV;
/// Reference SCF energy agreement (Ha).
const SCF_TOL: f64 = 1e-6;
const N_CHECK: usize = 5;
const ISOLATED_GAP_EV: f64 = 1e-2;
const OSC_ABS: f64 = 1e-4;
const OSC_REL: f64 = 1e-3;
const NEG_CONTROL_FACTOR: f64 = 100.0;
/// ferric's own cavity vs PySCF's: bar on the solvent shift of each of the
/// lowest roots (eV), relative part plus a floor. Measured maxima are printed.
const NATIVE_SHIFT_REL: f64 = 0.10;
const NATIVE_SHIFT_ABS_EV: f64 = 5e-3;
const SCF_JK_AUX: &str = "def2-universal-jkfit";
const BASIS: &str = "6-31g";
const SOLVERS: [TddftSolver; 2] = [TddftSolver::Dense, TddftSolver::Davidson];
const DAVIDSON: &[TddftSolver] = &[TddftSolver::Davidson];

thread_local! {
    /// The TDDFT memory budget of the test on this thread. `None` leaves it to
    /// `FERRIC_MEM_BUDGET_GB` (3 GB in CI). A test that needs more says so in
    /// its own function ([`srsh_matrix`]'s `budget_gib`), so the need is in
    /// the test and not in the workflow.
    static BUDGET_BYTES: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

fn flat_grid() -> AtomicGridConfig {
    AtomicGridConfig {
        n_radial: 75,
        n_angular: 110,
        ..Default::default()
    }
}

fn load_ref(mol: &str) -> Value {
    let path = format!(
        "{}/../../testdata/reference/validation/tddft_pcm/{mol}_{BASIS}.json",
        env!("CARGO_MANIFEST_DIR")
    );
    let txt = std::fs::read_to_string(&path).unwrap_or_else(|e| {
        panic!(
            "missing reference {path}: {e}\n  generate it with `OPENBLAS_NUM_THREADS=1 uv run \
             --no-sync python scripts/validation/gen_tddft_pcm_refs.py`"
        )
    });
    serde_json::from_str(&txt).unwrap()
}

/// A reference of the SRSH matrix: `tddft_srsh/<stem>.json`
/// (`scripts/validation/gen_tddft_srsh_refs.py`).
fn load_srsh(stem: &str) -> Value {
    let path = format!(
        "{}/../../testdata/reference/validation/tddft_srsh/{stem}.json",
        env!("CARGO_MANIFEST_DIR")
    );
    let txt = std::fs::read_to_string(&path).unwrap_or_else(|e| {
        panic!(
            "missing reference {path}: {e}\n  generate it with `OPENBLAS_NUM_THREADS=1 python \
             scripts/validation/gen_tddft_srsh_refs.py {stem}`"
        )
    });
    serde_json::from_str(&txt).unwrap()
}

fn f64s(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap_or_else(|| panic!("expected an array, got {v}"))
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

fn vec3s(v: &Value) -> Vec<[f64; 3]> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|r| {
            let r = f64s(r);
            [r[0], r[1], r[2]]
        })
        .collect()
}

/// PySCF's cavity as ferric tesserae (the field map of
/// `ferric-scf/tests/validation_pcm.rs::pyscf_cavity`).
fn pyscf_cavity(r: &Value) -> Vec<Tessera> {
    let c = &r["cavity"];
    let pos = vec3s(&c["position"]);
    let nrm = vec3s(&c["normal"]);
    let area = f64s(&c["area"]);
    let rad = f64s(&c["sphere_radius"]);
    let xi = f64s(&c["charge_exp"]);
    let sw = f64s(&c["switch_fun"]);
    let n = c["n_tesserae"].as_u64().unwrap() as usize;
    for len in [nrm.len(), area.len(), rad.len(), xi.len(), sw.len()] {
        assert_eq!(len, n, "cavity arrays disagree on the tessera count");
    }
    let mut atom_of = vec![usize::MAX; n];
    for (a, sl) in c["atom_slices"].as_array().unwrap().iter().enumerate() {
        let (p0, p1) = (
            sl[0].as_u64().unwrap() as usize,
            sl[1].as_u64().unwrap() as usize,
        );
        atom_of[p0..p1].iter_mut().for_each(|s| *s = a);
    }
    assert!(atom_of.iter().all(|&a| a != usize::MAX));
    (0..n)
        .map(|k| Tessera {
            position: pos[k],
            normal: nrm[k],
            area: area[k],
            sphere_radius: rad[k],
            atom_index: atom_of[k],
            charge_exp: xi[k],
            switch_fun: sw[k],
        })
        .collect()
}

/// IEF-PCM at `eps` on PySCF's cavity, PySCF's Gaussian conventions.
fn injected(eps: f64, tess: &[Tessera]) -> PcmConfig {
    PcmConfig {
        epsilon: eps,
        sd_kind: SdKind::GaussianSmeared,
        probe: ProbeKind::GaussianSmeared,
        cavity: Some(tess.to_vec()),
        ..PcmConfig::water()
    }
}

struct Setup {
    mol: Molecule,
    obs: PreparedBasis,
    dfbs: PreparedBasis,
    scf: ScfResult,
}

/// The reference SCF of `validation_tddft_embedded.rs` with `pcm`.
fn setup(refj: &Value, xc: Option<&str>, pcm: Option<PcmConfig>) -> Setup {
    let xyz = format!(
        "{}/../../{}",
        env!("CARGO_MANIFEST_DIR"),
        refj["xyz"].as_str().unwrap()
    );
    let mult = refj["multiplicity"].as_u64().unwrap() as usize;
    let charge = refj["charge"].as_i64().unwrap() as i32;
    let mol = Molecule::load_xyz_with_charge(&xyz, charge, mult).unwrap();
    assert_eq!(refj["scf_jk_aux"].as_str().unwrap(), SCF_JK_AUX);
    let obs_name = refj["basis"].as_str().unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled(obs_name).unwrap()).unwrap();
    let aux = refj["response_aux"].as_str().unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled(aux).unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let mut cfg = RhfConfig::default()
        .with_dft_grid(flat_grid())
        .with_df_j_aux(ferric_scf::options::AuxBasis::parse(SCF_JK_AUX).unwrap())
        .with_df_k_aux(ferric_scf::options::AuxBasis::parse(SCF_JK_AUX).unwrap())
        .with_ri_j_precision(ferric_scf::df_j::RiJPrecision::F64)
        .with_density_conv(1e-8)
        .with_max_iter(300);
    cfg.xc = xc.map(str::to_string);
    cfg.pcm = pcm;
    let ctx = ParallelContext::default();
    let scf = if mult > 1 {
        solve_uhf(&ctx, &mol, &obs, &bounds, &cfg)
    } else {
        solve_rhf(&ctx, &mol, &obs, op, &bounds, &cfg)
    }
    .unwrap();
    assert!(scf.converged, "{xc:?}: reference SCF did not converge");
    Setup {
        mol,
        obs,
        dfbs,
        scf,
    }
}

fn run(
    s: &Setup,
    xc: Option<&str>,
    method: TddftMethod,
    spin: ResponseSpin,
    solver: TddftSolver,
    pcm: Option<TddftPcm>,
) -> Result<TddftResult, ferric_core::error::FerricError> {
    let cfg = TddftConfig {
        n_roots: N_CHECK,
        method,
        grid: Some(flat_grid()),
        xc: xc.map(str::to_string),
        solver,
        spin,
        pcm,
        memory_budget_bytes: BUDGET_BYTES.with(std::cell::Cell::get),
        ..Default::default()
    };
    run_tddft(&s.mol, &s.obs, &s.dfbs, &s.scf, &cfg)
}

fn ev(r: &TddftResult) -> Vec<f64> {
    r.excitation_energies
        .iter()
        .map(|w| w * HARTREE_TO_EV)
        .collect()
}

fn max_dev(a: &[f64], b: &[f64], n: usize) -> f64 {
    (0..n).map(|k| (a[k] - b[k]).abs()).fold(0.0_f64, f64::max)
}

fn isolated(w: &[f64], k: usize) -> Option<f64> {
    let below = if k == 0 {
        f64::INFINITY
    } else {
        w[k] - w[k - 1]
    };
    let above = if k + 1 >= w.len() {
        f64::INFINITY
    } else {
        w[k + 1] - w[k]
    };
    (below > ISOLATED_GAP_EV && above > ISOLATED_GAP_EV).then_some(below.min(above) / HARTREE_TO_EV)
}

/// Lowest `N_CHECK` roots against `refm`; oscillator strengths and `<S²>`
/// on isolated roots. Returns max |dΩ| (eV).
fn compare(label: &str, r: &TddftResult, refm: &Value, triplet: bool) -> f64 {
    let w_ref = f64s(&refm["omega_ev"]);
    let f_ref = f64s(&refm["osc"]);
    let s2_ref = refm.get("s2").map(f64s);
    let n = N_CHECK.min(w_ref.len());
    let w = ev(r);
    let dev = max_dev(&w, &w_ref, n);
    println!("  {label}: ferric {:?}", &w[..n]);
    println!("  {label}: pyscf  {:?}", &w_ref[..n]);
    println!("  {label}: max |dOmega| = {dev:.3e} eV");
    assert!(
        dev < TOL_EV,
        "{label}: max |dOmega| {dev:.3e} eV exceeds the {TOL_EV:.0e} eV bar"
    );
    let mut df_max = 0.0_f64;
    for k in 0..n {
        let Some(gap) = isolated(&w_ref, k) else {
            continue;
        };
        if !triplet {
            let df = (r.oscillator_strengths[k] - f_ref[k]).abs();
            df_max = df_max.max(df);
            assert!(
                df < OSC_ABS + OSC_REL * f_ref[k].abs(),
                "{label} state {k}: f {} vs PySCF {} (|df| {df:.2e})",
                r.oscillator_strengths[k],
                f_ref[k]
            );
        }
        if let Some(s2_ref) = s2_ref.as_ref() {
            let d = (r.s2[k] - s2_ref[k]).abs();
            let bar = 8.0 * TOL_HA / gap;
            assert!(
                d <= bar,
                "{label} state {k}: <S2> {} vs {}",
                r.s2[k],
                s2_ref[k]
            );
        }
    }
    if !triplet {
        println!("  {label}: max |df| = {df_max:.2e} (isolated roots)");
    }
    dev
}

fn compare_casida(
    label: &str,
    cas: Result<TddftResult, ferric_core::error::FerricError>,
    rec: &Value,
    triplet: bool,
) -> f64 {
    if rec.is_null() {
        // The native-route chromophore references store no Casida record
        // on some paths (gen_tddft_srsh_refs.py, cost).
        println!("  {label} Casida: no reference stored; skipped");
        return 0.0;
    }
    if rec["unstable"].as_bool().unwrap() {
        let err = cas.expect_err("an unstable Casida problem must be refused");
        println!("  {label} Casida: reference unstable; ferric refuses: {err}");
        0.0
    } else {
        compare(&format!("{label} Casida"), &cas.unwrap(), rec, triplet)
    }
}

/// The singlet records of a solvation block: `rec["singlet"]` (restricted)
/// or `rec` itself (unrestricted).
fn singlets(rec: &Value, unrestricted: bool) -> &Value {
    if unrestricted {
        rec
    } else {
        &rec["singlet"]
    }
}

fn check_control_gap(label: &str, truth: &[f64], ctrl: &[f64], ferric: &[f64]) {
    let n = N_CHECK.min(ctrl.len());
    let ref_gap = max_dev(truth, ctrl, n);
    let fer_gap = max_dev(ferric, ctrl, n);
    println!("  {label}: reference {ref_gap:.4} eV, ferric {fer_gap:.4} eV away");
    assert!(
        ref_gap > NEG_CONTROL_FACTOR * TOL_EV,
        "{label}: the control moves the roots by only {ref_gap:.2e} eV"
    );
    assert!(
        fer_gap > NEG_CONTROL_FACTOR * TOL_EV,
        "{label}: ferric sits within {fer_gap:.2e} eV of the control"
    );
}

fn check_case(mol: &str, key: &str, xc: Option<&str>, solvers: &[TddftSolver]) {
    let refj = load_ref(mol);
    check_case_ref(&refj, &format!("{mol}/{BASIS}"), key, xc, solvers);
}

/// [`check_case`] on a loaded reference. A case without stored `controls`
/// (the SRSH matrix stores them at its first point only) skips the two
/// control reproductions; the nonequilibrium-vs-equilibrium gap is always
/// checked.
fn check_case_ref(refj: &Value, tag: &str, key: &str, xc: Option<&str>, solvers: &[TddftSolver]) {
    let case = &refj["cases"][key];
    assert!(case.is_object(), "{tag}: reference has no case {key}");
    let unrestricted = refj["multiplicity"].as_u64().unwrap() > 1;
    let p = &refj["pcm"];
    let (eps, eps_inf) = (
        p["eps"].as_f64().unwrap(),
        p["eps_optical"].as_f64().unwrap(),
    );
    let tess = pyscf_cavity(refj);
    assert_eq!(tess.len(), case["n_tesserae"].as_u64().unwrap() as usize);
    let ground = injected(eps, &tess);
    let neq = TddftPcm::nonequilibrium(ground.clone(), eps_inf).unwrap();
    let eq = TddftPcm::equilibrium(ground.clone());
    let s = setup(refj, xc, Some(ground.clone()));
    let base = format!("{tag}/{key}");
    let controls = case.get("controls").is_some();

    // Reference SCF energy, with E_pcm in it.
    let e_ref = case["e_scf_pcm"].as_f64().unwrap();
    let de = (s.scf.energy - e_ref).abs();
    println!(
        "{base}: E_SCF(PCM) ferric {:.10} PySCF {e_ref:.10} (|d| {de:.1e})",
        s.scf.energy
    );
    assert!(de < SCF_TOL, "{base}: PCM SCF energy differs by {de:e} Ha");

    let mut worst = 0.0_f64;
    for &solver in solvers {
        for (mode, cfg) in [("nonequilibrium", &neq), ("equilibrium", &eq)] {
            let label = format!("{base} {mode} [{}]", solver.name());
            println!("== {label} ==");
            let rec = singlets(&case[mode], unrestricted);
            let tda = run(
                &s,
                xc,
                TddftMethod::Tda,
                ResponseSpin::Singlet,
                solver,
                Some(cfg.clone()),
            )
            .unwrap();
            let rec_pcm = tda.pcm.expect("a PCM run records its PCM response");
            assert!(rec_pcm.kernel_term && rec_pcm.n_tesserae == tess.len());
            assert_eq!(rec_pcm.epsilon_response, cfg.response_epsilon());
            worst = worst.max(compare(&format!("{label} TDA"), &tda, &rec["tda"], false));
            let cas = run(
                &s,
                xc,
                TddftMethod::Casida,
                ResponseSpin::Singlet,
                solver,
                Some(cfg.clone()),
            );
            worst = worst.max(compare_casida(&label, cas, &rec["casida"], false));
            if mode == "nonequilibrium" {
                let truth = f64s(&rec["tda"]["omega_ev"]);
                let eq_ref = f64s(&singlets(&case["equilibrium"], unrestricted)["tda"]["omega_ev"]);
                check_control_gap(
                    &format!("{label} vs kernel at static eps"),
                    &truth,
                    &eq_ref,
                    &ev(&tda),
                );
                for c in ["no_response", "swapped"].iter().filter(|_| controls) {
                    let ctrl = f64s(&case["controls"][c]["omega_ev"]);
                    check_control_gap(&format!("{label} vs {c}"), &truth, &ctrl, &ev(&tda));
                }
                if !unrestricted && case[mode].get("triplet").is_some() {
                    let trec = &case[mode]["triplet"];
                    let lt = format!("{label} triplet");
                    let t = run(
                        &s,
                        xc,
                        TddftMethod::Tda,
                        ResponseSpin::Triplet,
                        solver,
                        Some(cfg.clone()),
                    )
                    .unwrap();
                    assert!(
                        !t.pcm.unwrap().kernel_term,
                        "a triplet has no PCM kernel term"
                    );
                    worst = worst.max(compare(&format!("{lt} TDA"), &t, &trec["tda"], true));
                    if trec.get("casida").is_some() {
                        let tc = run(
                            &s,
                            xc,
                            TddftMethod::Casida,
                            ResponseSpin::Triplet,
                            solver,
                            Some(cfg.clone()),
                        );
                        worst = worst.max(compare_casida(&lt, tc, &trec["casida"], true));
                    }
                }
            }
        }
    }
    if !controls {
        println!(
            "\n{base}: worst |dOmega| = {worst:.3e} eV (bar {TOL_EV:.0e}; no stored controls)"
        );
        return;
    }
    // ferric reproduces the controls themselves: the kernel term dropped on
    // the PCM SCF, and the dielectrics swapped.
    let solver = solvers[solvers.len() - 1];
    let no = run(
        &s,
        xc,
        TddftMethod::Tda,
        ResponseSpin::Singlet,
        solver,
        None,
    )
    .unwrap();
    let want = f64s(&case["controls"]["no_response"]["omega_ev"]);
    let d = max_dev(&ev(&no), &want, N_CHECK);
    println!("{base}: no_response control |dOmega| {d:.2e} eV");
    assert!(d < TOL_EV, "{base}: no_response control off by {d:e} eV");
    let sw = setup(refj, xc, Some(injected(eps_inf, &tess)));
    let swapped = TddftPcm::nonequilibrium(injected(eps_inf, &tess), eps).unwrap();
    let r = run(
        &sw,
        xc,
        TddftMethod::Tda,
        ResponseSpin::Singlet,
        solver,
        Some(swapped),
    )
    .unwrap();
    let want = f64s(&case["controls"]["swapped"]["omega_ev"]);
    let d = max_dev(&ev(&r), &want, N_CHECK);
    println!("{base}: swapped control |dOmega| {d:.2e} eV");
    assert!(d < TOL_EV, "{base}: swapped control off by {d:e} eV");
    println!("\n{base}: worst |dOmega| = {worst:.3e} eV (bar {TOL_EV:.0e})");
}

/// ferric's own default cavity (`PcmConfig::for_solvent`-style: 110
/// points, point probes, modified Bondi) against PySCF's, by the solvent
/// shift of each code against its own vacuum (nonequilibrium TDA singlets).
fn native_cavity_shift(mol: &str, key: &str, xc: Option<&str>) {
    let refj = load_ref(mol);
    native_cavity_shift_ref(&refj, &format!("{mol}/{BASIS}"), key, xc);
}

fn native_cavity_shift_ref(refj: &Value, tag: &str, key: &str, xc: Option<&str>) {
    let case = &refj["cases"][key];
    let unrestricted = refj["multiplicity"].as_u64().unwrap() > 1;
    let p = &refj["pcm"];
    let (eps, eps_inf) = (
        p["eps"].as_f64().unwrap(),
        p["eps_optical"].as_f64().unwrap(),
    );
    let ground = PcmConfig::with_epsilon(eps).unwrap();
    let vac = setup(refj, xc, None);
    let sol = setup(refj, xc, Some(ground.clone()));
    let solver = TddftSolver::Davidson;
    let r0 = run(
        &vac,
        xc,
        TddftMethod::Tda,
        ResponseSpin::Singlet,
        solver,
        None,
    )
    .unwrap();
    let cfg = TddftPcm::nonequilibrium(ground, eps_inf).unwrap();
    let r1 = run(
        &sol,
        xc,
        TddftMethod::Tda,
        ResponseSpin::Singlet,
        solver,
        Some(cfg),
    )
    .unwrap();
    let w_vac = f64s(&singlets(&case["vacuum"], unrestricted)["tda"]["omega_ev"]);
    let w_sol = f64s(&singlets(&case["nonequilibrium"], unrestricted)["tda"]["omega_ev"]);
    let label = format!("{tag}/{key} native cavity");
    let mut worst = 0.0_f64;
    for k in 0..N_CHECK {
        let sf = (r1.excitation_energies[k] - r0.excitation_energies[k]) * HARTREE_TO_EV;
        let sp = w_sol[k] - w_vac[k];
        let d = (sf - sp).abs();
        worst = worst.max(d);
        println!("  {label} root {k}: shift ferric {sf:+.5} PySCF {sp:+.5} eV (|d| {d:.1e})");
        assert!(
            d < NATIVE_SHIFT_ABS_EV + NATIVE_SHIFT_REL * sp.abs(),
            "{label} root {k}: shift {sf:+.5} vs PySCF {sp:+.5} eV"
        );
    }
    println!(
        "  {label}: {} ferric tesserae vs {} PySCF; worst shift |d| {worst:.2e} eV",
        r1.pcm.unwrap().n_tesserae,
        case["n_tesserae"]
    );
}

macro_rules! case {
    ($name:ident, $mol:literal, $key:literal, $xc:expr) => {
        case!($name, $mol, $key, $xc, &SOLVERS);
    };
    ($name:ident, $mol:literal, $key:literal, $xc:expr, $solvers:expr) => {
        #[test]
        #[ignore = "validation: TDDFT with IEF-PCM vs PySCF"]
        fn $name() {
            check_case($mol, $key, $xc, $solvers);
        }
    };
}

macro_rules! native {
    ($name:ident, $mol:literal, $key:literal, $xc:expr) => {
        #[test]
        #[ignore = "validation: ferric's own PCM cavity vs PySCF's, by solvent shift"]
        fn $name() {
            native_cavity_shift($mol, $key, $xc);
        }
    };
}

const CAM: Option<&str> = Some("HYB_GGA_XC_CAM_B3LYP");

case!(formaldehyde_hf, "formaldehyde", "HF", None);
case!(formaldehyde_pbe, "formaldehyde", "PBE", Some("PBE"));
case!(formaldehyde_b3lyp, "formaldehyde", "B3LYP", Some("B3LYP"));
case!(
    formaldehyde_cam_b3lyp,
    "formaldehyde",
    "HYB_GGA_XC_CAM_B3LYP",
    CAM
);

// The anions: Davidson only (dense f_xc costs one kernel application per
// column), as 4-hydroxybenzaldehyde in validation_tddft_embedded.rs.
case!(formylphenolate_hf, "formylphenolate", "HF", None, DAVIDSON);
case!(
    formylphenolate_b3lyp,
    "formylphenolate",
    "B3LYP",
    Some("B3LYP"),
    DAVIDSON
);
case!(
    formylphenolate_cam_b3lyp,
    "formylphenolate",
    "HYB_GGA_XC_CAM_B3LYP",
    CAM,
    DAVIDSON
);
case!(dfhbi_b3lyp, "dfhbi", "B3LYP", Some("B3LYP"), DAVIDSON);
case!(
    dfhbi_cam_b3lyp,
    "dfhbi",
    "HYB_GGA_XC_CAM_B3LYP",
    CAM,
    DAVIDSON
);

case!(nh2_hf, "nh2", "HF", None);
case!(nh2_pbe, "nh2", "PBE", Some("PBE"));
case!(nh2_cam_b3lyp, "nh2", "HYB_GGA_XC_CAM_B3LYP", CAM);

native!(
    native_formaldehyde_b3lyp,
    "formaldehyde",
    "B3LYP",
    Some("B3LYP")
);
native!(
    native_formylphenolate_cam_b3lyp,
    "formylphenolate",
    "HYB_GGA_XC_CAM_B3LYP",
    CAM
);
native!(native_dfhbi_cam_b3lyp, "dfhbi", "HYB_GGA_XC_CAM_B3LYP", CAM);
native!(native_nh2_pbe, "nh2", "PBE", Some("PBE"));

// ---------------------------------------------------------------------------
// Screened range-separated hybrid (SRSH-PBE), gas phase and in IEF-PCM.
// ---------------------------------------------------------------------------

/// The SRSH key the generator stores (PMC13671178's cis-azobenzene setting):
/// α = 0.35, α + β = 1/37.5, ω = 0.192.
const SRSH: &str = "SRSH-PBE(alpha=0.35, eps=37.5, omega=0.192)";

/// `SRSH-PBE` with the vacuum (no PCM) reference SCF and response: SCF energy
/// and the lowest roots, TDA and Casida.
fn check_vacuum(mol: &str, key: &str, xc: Option<&str>, solver: TddftSolver) {
    let refj = load_ref(mol);
    check_vacuum_ref(&refj, &format!("{mol}/{BASIS}"), key, xc, solver);
}

/// [`check_vacuum`] on a loaded reference; RKS triplets too when the
/// reference stores them (the SRSH matrix does).
fn check_vacuum_ref(refj: &Value, tag: &str, key: &str, xc: Option<&str>, solver: TddftSolver) {
    let case = &refj["cases"][key];
    let unrestricted = refj["multiplicity"].as_u64().unwrap() > 1;
    let s = setup(refj, xc, None);
    let base = format!("{tag}/{key} vacuum");
    let e_ref = case["e_scf_vacuum"].as_f64().unwrap();
    let de = (s.scf.energy - e_ref).abs();
    println!(
        "{base}: E_SCF ferric {:.10} PySCF {e_ref:.10} (|d| {de:.1e})",
        s.scf.energy
    );
    assert!(
        de < SCF_TOL,
        "{base}: vacuum SCF energy differs by {de:e} Ha"
    );
    let rec = singlets(&case["vacuum"], unrestricted);
    let tda = run(
        &s,
        xc,
        TddftMethod::Tda,
        ResponseSpin::Singlet,
        solver,
        None,
    )
    .unwrap();
    compare(&format!("{base} TDA"), &tda, &rec["tda"], false);
    let cas = run(
        &s,
        xc,
        TddftMethod::Casida,
        ResponseSpin::Singlet,
        solver,
        None,
    );
    compare_casida(&base, cas, &rec["casida"], false);
    if let Some(trec) = case["vacuum"].get("triplet").filter(|_| !unrestricted) {
        let lt = format!("{base} triplet");
        let t = run(
            &s,
            xc,
            TddftMethod::Tda,
            ResponseSpin::Triplet,
            solver,
            None,
        )
        .unwrap();
        compare(&format!("{lt} TDA"), &t, &trec["tda"], true);
        if trec.get("casida").is_some() {
            let tc = run(
                &s,
                xc,
                TddftMethod::Casida,
                ResponseSpin::Triplet,
                solver,
                None,
            );
            compare_casida(&lt, tc, &trec["casida"], true);
        }
    }
}

/// The β override reaches every path and moves it.
///
/// The stored `beta_shift` control is PySCF's SRSH with β + 0.05 (α, ω and
/// the solvent unchanged). ferric with the shifted name must reproduce it to
/// the bar, gas and nonequilibrium PCM, and each path-specific mismatch must
/// sit `NEG_CONTROL_FACTOR` bars from both the reference and the control:
///
/// * SCF at β + δ, response at β: the SCF (exact-exchange mixing and the
///   libxc complement) consumed β;
/// * SCF at β, response at β + δ: the response (its exchange mixing and the
///   f_xc kernel) consumed β, under PCM.
fn check_beta_shift(mol: &str, solver: TddftSolver) {
    let refj = load_ref(mol);
    let case = &refj["cases"][SRSH];
    let ctl = &case["controls"]["beta_shift"];
    let shifted = ctl["name"].as_str().unwrap();
    let unrestricted = refj["multiplicity"].as_u64().unwrap() > 1;
    let p = &refj["pcm"];
    let (eps, eps_inf) = (
        p["eps"].as_f64().unwrap(),
        p["eps_optical"].as_f64().unwrap(),
    );
    let tess = pyscf_cavity(&refj);
    let ground = injected(eps, &tess);
    let neq = TddftPcm::nonequilibrium(ground.clone(), eps_inf).unwrap();
    let base = format!("{mol}/{BASIS} beta_shift [{shifted}]");

    let truth_vac = f64s(&singlets(&case["vacuum"], unrestricted)["tda"]["omega_ev"]);
    let truth_neq = f64s(&singlets(&case["nonequilibrium"], unrestricted)["tda"]["omega_ev"]);
    let ctl_vac = f64s(&ctl["vacuum_tda_ev"]);
    let ctl_neq = f64s(&ctl["nonequilibrium_tda_ev"]);

    for (label, pcm, truth, want, e_key) in [
        ("vacuum", None, &truth_vac, &ctl_vac, "e_scf_vacuum"),
        (
            "nonequilibrium",
            Some(&neq),
            &truth_neq,
            &ctl_neq,
            "e_scf_pcm",
        ),
    ] {
        let ground_pcm = pcm.map(|_| ground.clone());
        let s_shift = setup(&refj, Some(shifted), ground_pcm.clone());
        let e_want = ctl[e_key].as_f64().unwrap();
        let de = (s_shift.scf.energy - e_want).abs();
        println!("{base} {label}: E_SCF |d| {de:.1e} Ha");
        assert!(
            de < SCF_TOL,
            "{base} {label}: shifted SCF energy off by {de:e} Ha"
        );
        let e_truth = case[e_key].as_f64().unwrap();
        assert!(
            (e_want - e_truth).abs() > NEG_CONTROL_FACTOR * SCF_TOL,
            "{base} {label}: beta + 0.05 moves E_SCF by only {:e} Ha",
            (e_want - e_truth).abs()
        );
        let both = run(
            &s_shift,
            Some(shifted),
            TddftMethod::Tda,
            ResponseSpin::Singlet,
            solver,
            pcm.cloned(),
        )
        .unwrap();
        let d = max_dev(&ev(&both), want, N_CHECK);
        println!("{base} {label}: shifted SCF + shifted response |dOmega| {d:.2e} eV");
        assert!(d < TOL_EV, "{base} {label}: shifted roots off by {d:e} eV");
        let gap = max_dev(truth, want, N_CHECK);
        println!("{base} {label}: beta + 0.05 moves the PySCF roots by {gap:.4} eV");
        assert!(
            gap > NEG_CONTROL_FACTOR * TOL_EV,
            "{base} {label}: beta + 0.05 moves the roots by only {gap:.2e} eV"
        );

        // SCF shifted, response unshifted.
        let scf_only = run(
            &s_shift,
            Some(SRSH),
            TddftMethod::Tda,
            ResponseSpin::Singlet,
            solver,
            pcm.cloned(),
        )
        .unwrap();
        // SCF unshifted, response shifted.
        let s = setup(&refj, Some(SRSH), ground_pcm);
        let resp_only = run(
            &s,
            Some(shifted),
            TddftMethod::Tda,
            ResponseSpin::Singlet,
            solver,
            pcm.cloned(),
        )
        .unwrap();
        for (what, r) in [
            ("SCF-only shift", &scf_only),
            ("response-only shift", &resp_only),
        ] {
            let w = ev(r);
            let to_truth = max_dev(&w, truth, N_CHECK);
            let to_ctl = max_dev(&w, want, N_CHECK);
            println!(
                "{base} {label} {what}: {to_truth:.4} eV from the reference, {to_ctl:.4} eV \
                 from the control"
            );
            assert!(
                to_truth > NEG_CONTROL_FACTOR * TOL_EV && to_ctl > NEG_CONTROL_FACTOR * TOL_EV,
                "{base} {label} {what}: beta did not reach this path"
            );
        }
        // The response records the coefficients it used.
        assert!((both.c_hf - 0.35).abs() < 1e-14, "c_sr {}", both.c_hf);
        assert!(
            (both.c_lr - (1.0 / 37.5 + 0.05)).abs() < 1e-14,
            "c_lr {}",
            both.c_lr
        );
        assert!((both.omega - 0.192).abs() < 1e-14);
    }
}

macro_rules! srsh {
    ($vac:ident, $pcm:ident, $beta:ident, $mol:literal, $solver:expr) => {
        #[test]
        #[ignore = "validation: SRSH-PBE TDDFT in vacuum vs PySCF"]
        fn $vac() {
            check_vacuum($mol, SRSH, Some(SRSH), $solver);
        }
        #[test]
        #[ignore = "validation: SRSH-PBE TDDFT in IEF-PCM vs PySCF"]
        fn $pcm() {
            check_case($mol, SRSH, Some(SRSH), &[$solver]);
        }
        #[test]
        #[ignore = "validation: SRSH-PBE beta override reaches the SCF and the response"]
        fn $beta() {
            check_beta_shift($mol, $solver);
        }
    };
}

srsh!(
    formaldehyde_srsh_vacuum,
    formaldehyde_srsh_pcm,
    formaldehyde_srsh_beta_shift,
    "formaldehyde",
    TddftSolver::Dense
);
srsh!(
    formylphenolate_srsh_vacuum,
    formylphenolate_srsh_pcm,
    formylphenolate_srsh_beta_shift,
    "formylphenolate",
    TddftSolver::Davidson
);
srsh!(
    nh2_srsh_vacuum,
    nh2_srsh_pcm,
    nh2_srsh_beta_shift,
    "nh2",
    TddftSolver::Dense
);

// ---------------------------------------------------------------------------
// The SRSH matrix (`tddft_srsh/<stem>.json`, gen_tddft_srsh_refs.py): bases
// with diffuse and triple-zeta functions, a cation, UKS triplet and doublet
// radical cation, S / Cl / Br, two azo chromophores, and the corners of the
// α ∈ [0, 0.5] × ε ∈ [1, 78.4] × ω ∈ [0.1, 0.4] box
// (`book/src/19-tddft/08-srsh.md#srsh-validation`). Same bars as above.
//
// Every point of a reference runs in vacuum (SCF energy; TDA and Casida
// singlets; RKS triplets) and in IEF-PCM (`check_case_ref`). A failing point
// does not stop the others; the test fails at the end listing them.
// `FERRIC_SRSH_POINTS=A,C1` restricts the points (matched against the
// stored point keys). The dense-route molecules run their first point with
// the dense ferric solver as well as Davidson, the rest with Davidson only.
//
// Cost, measured in CI (run 51468563235 of main and the batch 3 run; slow runners
// 1.2x to 1.6x the fast ones). The first point of a reference carries the dense
// solver and the native-cavity check and costs nearly all of it: formaldehyde
// aug-cc-pVDZ point A 1608 s, the other 10 points 15 to 26 s each; methaniminium
// aug-cc-pVDZ points C2 49 s, A more than 1750 s (never finished in 1800 s).
// Those two therefore run as two tests each, `_point_a` and `_other_points`,
// with their own time limits in `.config/nextest.toml`. The two azobenzenes
// need more than the 3 GB of CI (4.62 and 7.72 GB without the disk route), so
// they set their own budget and run each in a job of its own (ci.yml,
// `validation-solvent-*`).
// ---------------------------------------------------------------------------

/// Which of a reference's points one test runs.
#[derive(Clone, Copy, PartialEq)]
enum Points {
    All,
    /// The point that carries the stored controls (dense route), else A.
    First,
    /// Every other point.
    Rest,
}

/// The budget of the two azobenzenes (GiB). Azobenzene needs 4.62 GB (decimal)
/// of the TDDFT memory plan; aminonitroazobenzene needs 7.72 GB in memory and
/// ran in 5 GiB through the disk route (2 h 12 min on 3 threads, batch 3 check).
const SOLVENT_BIG_BUDGET_GIB: usize = 5;

fn srsh_matrix(
    stem: &str,
    first: &[TddftSolver],
    native_shift: bool,
    points: Points,
    budget_gib: Option<usize>,
) {
    BUDGET_BYTES.with(|b| b.set(budget_gib.map(|g| g << 30)));
    let refj = load_srsh(stem);
    let only: Option<Vec<String>> = std::env::var("FERRIC_SRSH_POINTS")
        .ok()
        .map(|v| v.split(',').map(|s| s.trim().to_string()).collect());
    // The point that carries the stored controls (dense route), else A, else
    // the only one, also gets `first` and the native-cavity check.
    let cases = refj["cases"].as_object().unwrap();
    let point_of = |v: &Value| v["point"].as_str().unwrap().to_string();
    let first_point = cases
        .values()
        .find(|v| v.get("controls").is_some())
        .map(point_of)
        .or_else(|| cases.values().map(point_of).find(|p| p == "A"))
        .unwrap_or_else(|| point_of(cases.values().next().unwrap()));
    let keys: Vec<(String, String)> = cases
        .iter()
        .map(|(k, v)| (k.clone(), point_of(v)))
        .filter(|(_, p)| match points {
            Points::All => true,
            Points::First => *p == first_point,
            Points::Rest => *p != first_point,
        })
        .filter(|(_, p)| only.as_ref().is_none_or(|o| o.contains(p)))
        .collect();
    assert!(!keys.is_empty(), "{stem}: no points selected");
    let mut failed = Vec::new();
    for (key, point) in &keys {
        let tag = format!("{stem}[{point}]");
        let t0 = std::time::Instant::now();
        let ok = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let solvers = if *point == first_point {
                first
            } else {
                DAVIDSON
            };
            for &solver in solvers {
                check_vacuum_ref(&refj, &tag, key, Some(key), solver);
            }
            check_case_ref(&refj, &tag, key, Some(key), solvers);
            if native_shift && *point == first_point {
                native_cavity_shift_ref(&refj, &tag, key, Some(key));
            }
        }));
        println!(
            "SRSH-MATRIX {tag} {key}: {} ({:.0} s)",
            if ok.is_ok() { "PASS" } else { "FAIL" },
            t0.elapsed().as_secs_f64()
        );
        if ok.is_err() {
            failed.push(tag);
        }
    }
    let (ma, mi, pa) = ferric_dft::libxc::libxc_version();
    let linked = format!("{ma}.{mi}.{pa}");
    let reference = refj["libxc_version"].as_str().unwrap_or("unknown");
    println!("{stem}: libxc linked {linked}, reference {reference}");
    assert!(
        failed.is_empty(),
        "{stem}: failing points {failed:?} (libxc linked {linked}, reference {reference}; \
         GGA_X_HJS_PBE differs between libxc 7.0 and 7.1 at small reduced gradient, \
         book/src/19-tddft/08-srsh.md#srsh-validation)"
    );
}

macro_rules! srsh_matrix {
    ($name:ident, $stem:literal, $first:expr, $shift:expr) => {
        srsh_matrix!($name, $stem, $first, $shift, Points::All);
    };
    ($name:ident, $stem:literal, $first:expr, $shift:expr, $points:expr) => {
        #[test]
        #[ignore = "validation: SRSH-PBE matrix vs PySCF (bases, charge/spin, parameter box)"]
        fn $name() {
            srsh_matrix($stem, $first, $shift, $points, None);
        }
    };
}

// Formaldehyde and methaniminium: the first point alone, the rest together.
srsh_matrix!(
    srsh_matrix_formaldehyde_aug_cc_pvdz_point_a,
    "formaldehyde_aug-cc-pvdz",
    &SOLVERS,
    true,
    Points::First
);
srsh_matrix!(
    srsh_matrix_formaldehyde_aug_cc_pvdz_other_points,
    "formaldehyde_aug-cc-pvdz",
    &SOLVERS,
    true,
    Points::Rest
);
srsh_matrix!(
    srsh_matrix_methaniminium_aug_cc_pvdz_point_a,
    "methaniminium_aug-cc-pvdz",
    &SOLVERS,
    false,
    Points::First
);
srsh_matrix!(
    srsh_matrix_methaniminium_aug_cc_pvdz_other_points,
    "methaniminium_aug-cc-pvdz",
    &SOLVERS,
    false,
    Points::Rest
);
srsh_matrix!(
    srsh_matrix_o2_aug_cc_pvdz,
    "o2_aug-cc-pvdz",
    &SOLVERS,
    false
);
srsh_matrix!(
    srsh_matrix_thiophene_def2_tzvp,
    "thiophene_def2-tzvp",
    DAVIDSON,
    false
);
srsh_matrix!(
    srsh_matrix_chlorobenzene_def2_svpd,
    "chlorobenzene_def2-svpd",
    DAVIDSON,
    true
);
srsh_matrix!(
    srsh_matrix_thiophene_cation_def2_svpd,
    "thiophene_cation_def2-svpd",
    DAVIDSON,
    false
);
srsh_matrix!(
    srsh_matrix_ch3br_def2_tzvp,
    "ch3br_def2-tzvp",
    DAVIDSON,
    false
);
srsh_matrix!(
    srsh_matrix_formaldehyde_native_def2_svpd,
    "formaldehyde_native_def2-svpd",
    DAVIDSON,
    false
);

// The two azobenzenes: a budget of their own and a CI job each (written out,
// not generated, because ci_validation_tier_guard.rs reads a solo job's test
// by its `fn` line).
#[test]
#[ignore = "validation: SRSH-PBE matrix vs PySCF (bases, charge/spin, parameter box)"]
fn srsh_matrix_azobenzene_def2_svpd() {
    srsh_matrix(
        "azobenzene_def2-svpd",
        DAVIDSON,
        true,
        Points::All,
        Some(SOLVENT_BIG_BUDGET_GIB),
    );
}

#[test]
#[ignore = "validation: SRSH-PBE matrix vs PySCF (bases, charge/spin, parameter box)"]
fn srsh_matrix_aminonitroazobenzene_def2_svpd() {
    srsh_matrix(
        "aminonitroazobenzene_def2-svpd",
        DAVIDSON,
        false,
        Points::All,
        Some(SOLVENT_BIG_BUDGET_GIB),
    );
}
