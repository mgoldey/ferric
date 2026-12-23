#![cfg(all(feature = "gpu", feature = "test-seams"))]
//! The SCF precision ladder for the mixed J/K device kernels `dfj-pack` (RI-J)
//! and `dfk-occ` (DF-K occupied path): mixed builds only while the density
//! moves, and an f64 exit (`ferric_scf::jk_ladder`). Both kernels are unshipped,
//! so the tests allow them through the `MIXED_SETTINGS_OVERRIDE` seam of
//! `df_k_gpu` (the resolver's shipped set plus both names); mode, device and
//! pool come from the installed (auto, 3.5 GB) settings. Its own binary: the GPU
//! settings are installed once per process.
//!
//! THE BAR IS DERIVED, NOT FITTED (module docs of `jk_ladder`, "Error budget").
//! For each system the test computes, at the f64 reference density, the
//! summation magnitudes `S_J = |c|ᵀ|B||w|` (RI-J energy) and
//! `Σ|D|∘S`, `S = Σ_P (|B_P||C|)(|B_P||C|)ᵀ` (DF-K energy), and from them
//!   * the f64 floor `T_γ = (γ_pair+γ_naux)(u64)·S_J
//!       + ½(2γ_nbf+γ_{naux·nocc})(u64)·Σ|D|S + γ_{n_tr}(u64)·½Σ|D||H+F|`
//!     (either code path's f64 accumulation of J, K and the energy trace);
//!   * the bar `2·T_γ + 2·|dE_exit(f64 run)|`: two f64 SCFs, each within T_γ
//!     of exact arithmetic, stopped by the same ΔP gate, whose realized
//!     termination is the energy change of the f64 reference's exit iteration.
//!     (A laddered run's own exit dE is NOT used: after the exit veto its last
//!     step crosses from the mixed to the f64 fixed point, a first-order jump
//!     of the mutant's size, and would make the bar vacuous. Measured: the
//!     τ = 0 water run's exit dE equalled the mutant's error, 6.3e-7 Eh.)
//!   * the first-order mixed budget `M = (u32+γ_pair+γ_naux)·S_J + ½ε_K·Σ|D|S`
//!     that a converged energy keeps when its last build was mixed.
//!
//! Asserted per system: the f64 default never consults the ladder and is
//! bit-identical to the no-ladder seam (structural) and, for water and
//! benzene, to the energies and iteration counts recorded at the pre-ladder
//! merge base (`f64_default_matches_pre_ladder_golden`, energies to the bar); the production ladder (τ = 1e-5,
//! both kernels, and `dfk-occ` alone, which pins τ by behaviour and makes a
//! dropped `dfk-occ` notification visible) and the stress ladder (τ = 0: every
//! build after the first mixed until the exit; `dfj-pack` only beyond water,
//! see `Kernels::JOnly`) land inside the bar AND return a density within
//! `10·density_conv` of the f64 reference's and of their own orbitals, with
//! counters showing mixed builds AND the f64 exit; the
//! mutant without the exit rebuild (τ = 0) lands OUTSIDE the bar and inside
//! `M + bar` (the error model, not just its size); the mutant whose exit
//! criterion never fires is caught by the counters (the τ test must end the
//! mixed builds by itself at a tight `density_conv`, without the exit veto).
use ferric_core::basis;
use ferric_core::gpu::config::{GpuSettings, GpuSettingsExplicit};
use ferric_core::gpu::mixed::effective_k_panel;
use ferric_core::gpu::mixed_host::{gamma, U32, U64};
use ferric_core::gpu::stats::{kernel_counters, KernelCounters};
use ferric_core::gpu::{
    install, probe, stats, GpuMode, GpuStatsSnapshot, GpuStatus, MixedKernel, MixedKernelSet,
    Precision,
};
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_core::precision_ladder::seams::{NEVER_EXIT, NO_EXIT_REBUILD};
use ferric_core::precision_ladder::{counters, LadderCounters, LadderSite};
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::oneelectron;
use ferric_integrals::operator::Operator;
use ferric_integrals::three_index_source::ThreeIndexSource;
use ferric_scf::df_j::DfJ;
use ferric_scf::df_k::DfK;
use ferric_scf::df_k_gpu::{k_error_factor_mixed, MIXED_SETTINGS_OVERRIDE};
use ferric_scf::jk_ladder::seams::{JK_LADDER_OFF, JK_LADDER_THRESH_OVERRIDE, NO_SETTLE_LATCH};
use ferric_scf::result::ScfResult;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::rohf::solve_rohf;
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::uhf::solve_uhf;
use ferric_testkit::molecules::water_xyz;
use ndarray::{Array1, Array2, ArrayView2};
use std::sync::atomic::Ordering;
use std::sync::Mutex;

static GPU: Mutex<()> = Mutex::new(());

const AUX: &str = "def2-universal-jkfit";

/// The SCF's `density_conv`: the returned density of every arm that exits in
/// f64 must sit within `10 · DENSITY_CONV` of the f64 reference's and of its
/// own orbitals (`ΔP_max < 10 · density_conv` is the exit gate).
const DENSITY_CONV: f64 = 1e-9;

fn ready() -> bool {
    if !matches!(probe(0), GpuStatus::Ready(_)) {
        eprintln!("skipping: no CUDA device");
        assert!(
            std::env::var("FERRIC_GPU_TESTS_REQUIRED").ok().as_deref() != Some("1"),
            "FERRIC_GPU_TESTS_REQUIRED=1 but no device"
        );
        return false;
    }
    static INSTALL: std::sync::Once = std::sync::Once::new();
    INSTALL.call_once(|| {
        install(GpuSettingsExplicit {
            mode: Some(GpuMode::On),
            memory_gb: Some(3.5),
            ..Default::default()
        })
        .expect("install");
    });
    true
}

/// Which mixed J/K kernels an arm allows.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Kernels {
    /// `dfj-pack` and `dfk-occ`.
    Both,
    /// `dfj-pack` only. The τ = 0 stress needs it beyond water: `dfk-occ`
    /// re-rounds C_occ every build, and with EVERY build mixed that noise held
    /// ΔP above `density_conv` = 1e-9 for 200 iterations on C6H6/def2-SVP
    /// (measured), so the exit gate the veto acts on was never reached. The
    /// production ladder stops mixing at ΔD_rms ≤ 1e-5 and has no such stall.
    JOnly,
    /// `dfk-occ` only: the arm in which a dropped `dfk-occ` ladder notification
    /// (`df_k_gpu::note_ladder_build`) is visible, since under `Both` the
    /// `dfj-pack` notification alone keeps the counters and the veto going.
    KOnly,
}

/// The build's shipped set plus the arm's J/K kernels.
fn jk_kernels(k: Kernels) -> MixedKernelSet {
    let s = MixedKernelSet::SHIPPED;
    match k {
        Kernels::Both => s.with(MixedKernel::DfjPack).with(MixedKernel::DfkOcc),
        Kernels::JOnly => s.with(MixedKernel::DfjPack),
        Kernels::KOnly => s.with(MixedKernel::DfkOcc),
    }
}

fn mixed_settings(k: Kernels) -> GpuSettings {
    GpuSettings::resolve_with_default(
        GpuSettingsExplicit {
            mode: Some(GpuMode::On),
            precision: Some(Precision::Mixed),
            mixed_kernels: Some(jk_kernels(k)),
            memory_gb: Some(3.5),
            ..Default::default()
        },
        |_| None,
        Precision::F64,
        jk_kernels(k),
    )
    .map(|(s, _)| s)
    .expect("resolve")
}

/// One SCF configuration.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Arm {
    /// f64 (no mixed kernel allowed): the reference.
    F64,
    /// f64, with the no-ladder seam (must equal `F64` bit for bit).
    F64NoLadder,
    /// Mixed allowed, the production ladder (τ = `JK_LADDER_THRESH`).
    Ladder,
    /// Mixed allowed, τ = 0: every build after the first mixed until the exit.
    LadderTau0,
    /// Mutant: τ = 0 and no exit rebuild.
    NoExitRebuild,
    /// Mutant: production τ, but the exit criterion never fires.
    NeverExit,
    /// Mutant: production τ, no one-way latch (the ladder returns to mixed
    /// whenever the density moves by more than τ again).
    TwoWay,
}

/// Sets the seams for an arm; resets every seam on drop.
struct Seams;
impl Seams {
    fn arm(arm: Arm, k: Kernels) -> Self {
        let mixed = !matches!(arm, Arm::F64 | Arm::F64NoLadder);
        *MIXED_SETTINGS_OVERRIDE.lock().unwrap() = mixed.then(|| mixed_settings(k));
        JK_LADDER_OFF.store(arm == Arm::F64NoLadder, Ordering::SeqCst);
        *JK_LADDER_THRESH_OVERRIDE.lock().unwrap() =
            matches!(arm, Arm::LadderTau0 | Arm::NoExitRebuild).then_some(0.0);
        NO_EXIT_REBUILD.store(arm == Arm::NoExitRebuild, Ordering::SeqCst);
        NEVER_EXIT.store(arm == Arm::NeverExit, Ordering::SeqCst);
        // The stress arms run mixed up to the exit to exercise the veto, so
        // the one-way latch (which would end the mixed builds first) is off.
        NO_SETTLE_LATCH.store(
            matches!(
                arm,
                Arm::LadderTau0 | Arm::NoExitRebuild | Arm::NeverExit | Arm::TwoWay
            ),
            Ordering::SeqCst,
        );
        Seams
    }
}
impl Drop for Seams {
    fn drop(&mut self) {
        *MIXED_SETTINGS_OVERRIDE
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = None;
        *JK_LADDER_THRESH_OVERRIDE
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = None;
        JK_LADDER_OFF.store(false, Ordering::SeqCst);
        NO_EXIT_REBUILD.store(false, Ordering::SeqCst);
        NEVER_EXIT.store(false, Ordering::SeqCst);
        NO_SETTLE_LATCH.store(false, Ordering::SeqCst);
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Rhf,
    Uhf,
    Rohf,
}

struct System {
    label: &'static str,
    mol: Molecule,
    obs: PreparedBasis,
    dfbs: PreparedBasis,
    kind: Kind,
}

impl System {
    fn new(label: &'static str, mol: Molecule, obs: &str, kind: Kind) -> Self {
        let obs = PreparedBasis::new(&mol, &basis::bundled(obs).unwrap()).unwrap();
        let dfbs = PreparedBasis::new(&mol, &basis::bundled(AUX).unwrap()).unwrap();
        Self {
            label,
            mol,
            obs,
            dfbs,
            kind,
        }
    }
}

struct Run {
    res: ScfResult,
    ladder: LadderCounters,
    /// The provenance counters of `dfj-pack`, `dfk-occ` over the run.
    kernels: [KernelCounters; 2],
    gpu: GpuStatsSnapshot,
}

/// The per-kernel provenance counters agree with the ladder's own. Catches: a
/// dropped `note_ladder_build`/`note_kernel_mixed`/`note_exit_rebuild`, a count
/// per device build instead of per Fock build (UHF forms K twice per iteration),
/// and a kernel the arm does not allow being credited with anything. ROHF
/// reaches the `dfk-occ` occupied path through its factored spin densities
/// (`DfK::build_from_density_factor`), like RHF and UHF.
fn check_kernel_provenance(label: &str, kind: Kind, k: Kernels, r: &Run) {
    let l = r.ladder;
    let [j_on, k_on] = [k != Kernels::KOnly, k != Kernels::JOnly];
    for (name, on, c) in [
        ("dfj-pack", j_on, r.kernels[0]),
        ("dfk-occ", k_on, r.kernels[1]),
    ] {
        if !on {
            assert_eq!(c, KernelCounters::default(), "{label} {k:?}: {name} ran");
            continue;
        }
        assert_eq!(c.ladder_builds, l.builds_total, "{label} {k:?}: {name}");
        let _ = kind;
        assert!(
            c.mixed >= 1,
            "{label} {k:?}: {name} recorded {} mixed builds",
            c.mixed
        );
        assert!(
            c.mixed <= l.builds_mixed,
            "{label} {k:?}: {name} mixed {} above the ladder's {}",
            c.mixed,
            l.builds_mixed
        );
        assert!(
            c.exit_rebuilds <= l.exit_rebuilt_f64,
            "{label} {k:?}: {name}"
        );
    }
    assert_eq!(
        r.kernels[0].mixed.max(r.kernels[1].mixed),
        l.builds_mixed,
        "{label} {k:?}: a mixed Fock build no kernel recorded"
    );
    assert_eq!(
        r.kernels[0].exit_rebuilds.max(r.kernels[1].exit_rebuilds),
        l.exit_rebuilt_f64,
        "{label} {k:?}: an exit veto no kernel recorded"
    );
}

fn gpu_delta(a: &GpuStatsSnapshot, b: &GpuStatsSnapshot) -> (u64, u64, u64) {
    (
        b.dfj_device_builds - a.dfj_device_builds,
        b.dfk_device_builds - a.dfk_device_builds,
        b.mixed_panels - a.mixed_panels,
    )
}

fn scf(sys: &System, arm: Arm, k: Kernels) -> Run {
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &sys.obs).unwrap();
    let mut cfg = RhfConfig::default()
        // dP is the real gate; energy_conv is only a "not still descending" bound
        // (an RI energy never settles to 1e-10, see the noise-floor notes).
        .with_energy_conv(1e-6)
        .with_density_conv(DENSITY_CONV)
        .with_max_iter(200)
        .with_df_j_aux(ferric_scf::options::AuxBasis::parse(AUX).unwrap())
        .with_df_k_aux(ferric_scf::options::AuxBasis::parse(AUX).unwrap());
    cfg.three_index_budget_bytes = 3 << 30;
    let _s = Seams::arm(arm, k);
    let (l0, g0) = (counters(LadderSite::Jk), stats());
    let k0 = kernel_counters();
    let ctx = ParallelContext::default();
    let res = match sys.kind {
        Kind::Rhf => solve_rhf(&ctx, &sys.mol, &sys.obs, op, &bounds, &cfg),
        Kind::Uhf => solve_uhf(&ctx, &sys.mol, &sys.obs, &bounds, &cfg),
        Kind::Rohf => solve_rohf(&ctx, &sys.mol, &sys.obs, op, &bounds, &cfg),
    }
    .unwrap_or_else(|e| panic!("{} {arm:?}: {e:?}", sys.label));
    // The two-way mutant may stall for good: its test reads the iteration count.
    assert!(
        res.converged || arm == Arm::TwoWay,
        "{} {arm:?}: not converged",
        sys.label
    );
    Run {
        res,
        ladder: counters(LadderSite::Jk).since(&l0),
        kernels: [MixedKernel::DfjPack, MixedKernel::DfkOcc]
            .map(|m| kernel_counters()[m.index()].since(&k0[m.index()])),
        gpu: {
            let g1 = stats();
            let mut d = g1;
            let (j, k, p) = gpu_delta(&g0, &g1);
            d.dfj_device_builds = j;
            d.dfk_device_builds = k;
            d.mixed_panels = p;
            d
        },
    }
}

/// The derived bar against the f64 reference (see the file docs).
fn bar_of(b: &Budget, f64_run: &ScfResult) -> f64 {
    2.0 * b.t_gamma + 2.0 * last_de(f64_run)
}

fn last_de(r: &ScfResult) -> f64 {
    r.convergence.as_ref().map(|c| c.de.abs()).unwrap_or(0.0)
}

fn max_abs_diff(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    a.iter()
        .zip(b.iter())
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
}

/// `max |D − D_f64|` over the returned total and spin densities.
fn density_error(r: &ScfResult, f64_run: &ScfResult) -> f64 {
    let mut m = max_abs_diff(&r.density_total, &f64_run.density_total)
        .max(max_abs_diff(&r.density_alpha, &f64_run.density_alpha));
    if let (Some(a), Some(b)) = (&r.density_beta, &f64_run.density_beta) {
        m = m.max(max_abs_diff(a, b));
    }
    m
}

/// `max |D_σ − n_σ C_σ,occ C_σ,occᵀ|`: the returned density against the
/// returned orbitals (RHF `|D − 2CCᵀ|`; UHF/ROHF per spin with `n_σ = 1`).
/// The orbitals come from the exit's Fock matrix, the density from the step
/// before it, so a density produced by a different (mixed) Fock map shows here.
fn density_orbital_gap(sys: &System, r: &ScfResult) -> f64 {
    let occ_factor = if sys.kind == Kind::Rhf { 2.0 } else { 1.0 };
    spin_blocks(sys, r)
        .iter()
        .map(|(d, c, _)| max_abs_diff(d, &(occ_factor * c.dot(&c.t()))))
        .fold(0.0, f64::max)
}

/// The two density measures of one arm against the f64 reference.
#[derive(Clone, Copy, Debug)]
struct DensityErr {
    /// `max |D − D_f64|`.
    vs_f64: f64,
    /// `max |D − n C Cᵀ|` (see [`density_orbital_gap`]).
    vs_orbitals: f64,
}

fn density_err(sys: &System, r: &ScfResult, f64_run: &ScfResult) -> DensityErr {
    DensityErr {
        vs_f64: density_error(r, f64_run),
        vs_orbitals: density_orbital_gap(sys, r),
    }
}

/// An arm that exits in f64 returns an f64 density: within `10·density_conv`
/// of the f64 reference's and of its own orbitals.
fn assert_f64_density(label: &str, what: &str, e: DensityErr) {
    let tol = 10.0 * DENSITY_CONV;
    assert!(
        e.vs_f64 <= tol,
        "{label} {what}: max|D - D_f64| {:e} above {tol:e}",
        e.vs_f64
    );
    assert!(
        e.vs_orbitals <= tol,
        "{label} {what}: max|D - nCC^T| {:e} above {tol:e} (density not from the f64 Fock map)",
        e.vs_orbitals
    );
}

// ---------------------------------------------------------------- the budget

/// The packed raw tensor `(naux, n(n+1)/2)` (streamed from a spilled source; every
/// tier stores the same numbers bit for bit).
fn packed_tensor(sys: &System) -> Array2<f64> {
    let (n, naux) = (sys.obs.nbasis(), sys.dfbs.nbasis());
    let mut src = ThreeIndexSource::build_band(
        Operator::coulomb(),
        &sys.obs,
        &sys.dfbs,
        n * n * 8 * 40,
        0,
        naux,
    )
    .unwrap();
    let mut out = Array2::<f64>::zeros((naux, n * (n + 1) / 2));
    src.for_each_packed_block(1, |blk| {
        let rows = blk.data.nrows();
        out.slice_mut(ndarray::s![blk.p0..blk.p0 + rows, ..])
            .assign(&blk.data);
        Ok(())
    })
    .unwrap();
    out
}

/// Packed weights `w_k` of `tr(D J) = Σ_k w_k J_k` (off-diagonals doubled).
fn weights(d: &Array2<f64>) -> Vec<f64> {
    let n = d.nrows();
    let mut w = Vec::with_capacity(n * (n + 1) / 2);
    for mu in 0..n {
        for nu in 0..mu {
            w.push(d[(mu, nu)] + d[(nu, mu)]);
        }
        w.push(d[(mu, mu)]);
    }
    w
}

/// `S = Σ_P (|B_P||C|)(|B_P||C|)ᵀ` over the dressed tensor.
fn s_matrix(flat: &ArrayView2<f64>, n: usize, c: &Array2<f64>) -> Array2<f64> {
    let abs_c = c.mapv(f64::abs);
    let mut s = Array2::<f64>::zeros((n, n));
    let all = flat.as_slice().expect("incore_flat is standard layout");
    for p in 0..flat.nrows() {
        let bp = ArrayView2::from_shape((n, n), &all[p * n * n..(p + 1) * n * n]).unwrap();
        let a = bp.mapv(f64::abs).dot(&abs_c);
        s += &a.dot(&a.t());
    }
    s
}

fn abs_dot(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| (x * y).abs()).sum()
}

/// The derived quantities of one system at the f64 reference solution.
struct Budget {
    /// f64 floor `T_γ` (Eh).
    t_gamma: f64,
    /// First-order mixed budget `M` (Eh).
    m_mixed: f64,
    s_j: f64,
    s_k: f64,
}

/// Spin blocks `(D_σ, C_occ,σ, F_σ)` whose K-energy is `−½ tr(D_σ K(C_σ))` and
/// trace term `½ tr(D_σ (H + F_σ))` (closed shell: `D` total, `K(D) = 2 K(C)`,
/// one block).
fn spin_blocks(sys: &System, r: &ScfResult) -> Vec<(Array2<f64>, Array2<f64>, Array2<f64>)> {
    let nelec = sys.mol.nelec() as usize;
    let unpaired = sys.mol.multiplicity - 1;
    let na = (nelec + unpaired) / 2;
    let nb = nelec - na;
    let occ = |c: &Array2<f64>, k: usize| c.slice(ndarray::s![.., ..k]).to_owned();
    match sys.kind {
        Kind::Rhf => vec![(
            r.density_total.clone(),
            occ(&r.mos_alpha, na),
            r.fock_alpha.clone(),
        )],
        Kind::Uhf | Kind::Rohf => {
            let (fa, fb) = match (&r.rohf_spin_focks, &r.fock_beta) {
                (Some((fa, fb)), _) => (fa.clone(), fb.clone()),
                (None, Some(fb)) => (r.fock_alpha.clone(), fb.clone()),
                (None, None) => panic!("{}: no spin Fock matrices", sys.label),
            };
            let cb = r.mos_beta.as_ref().unwrap_or(&r.mos_alpha);
            vec![
                (r.density_alpha.clone(), occ(&r.mos_alpha, na), fa),
                (
                    r.density_beta.clone().expect("open-shell beta density"),
                    occ(cb, nb),
                    fb,
                ),
            ]
        }
    }
}

fn budget(sys: &System, f64_run: &ScfResult) -> Budget {
    let (n, naux) = (sys.obs.nbasis(), sys.dfbs.nbasis());
    let pair = n * (n + 1) / 2;
    // J: S_J = |c|ᵀ|B||w| at the converged total density.
    let bp = packed_tensor(sys);
    let w = weights(&f64_run.density_total);
    let mut d_p = vec![0.0; naux];
    let mut s_d = vec![0.0; naux];
    for p in 0..naux {
        for (k, wk) in w.iter().enumerate() {
            let t = bp[(p, k)] * wk;
            d_p[p] += t;
            s_d[p] += t.abs();
        }
    }
    drop(bp);
    let dfj = DfJ::new(Operator::coulomb(), &sys.obs, &sys.dfbs, usize::MAX).unwrap();
    let c = dfj.solve_metric_for_test(&Array1::from(d_p)).unwrap();
    drop(dfj);
    let s_j: f64 = c.iter().zip(&s_d).map(|(c, s)| c.abs() * s).sum();
    // K: Σ_σ Σ|D_σ| S(C_σ), and the trace term Σ_σ ½Σ|D_σ||H+F_σ|.
    let dfk = DfK::new(Operator::coulomb(), &sys.obs, &sys.dfbs, usize::MAX).unwrap();
    let flat = dfk
        .dressed_incore_flat_for_test()
        .expect("in-core dressed B");
    let h = oneelectron::hcore(&sys.obs);
    let blocks = spin_blocks(sys, f64_run);
    let (mut s_k, mut s_tr, mut nocc_max) = (0.0, 0.0, 0usize);
    for (d, c, f) in &blocks {
        let s = s_matrix(&flat, n, c);
        // RHF: E_K = −¼ tr(D K(D)), K(D) = 2K(C)  ⇒ ½ Σ|D| S; UHF: −½ tr(D_σ K(C_σ)) ⇒ ½ Σ|D_σ| S_σ.
        s_k += 0.5 * abs_dot(d, &s);
        s_tr += 0.5 * abs_dot(d, &(&h + f));
        nocc_max = nocc_max.max(c.ncols());
    }
    let nblk = blocks.len();
    let g_j = gamma(pair, U64) + gamma(naux, U64);
    let g_k64 = 2.0 * gamma(n, U64) + gamma(naux * nocc_max + naux, U64);
    let t_gamma = g_j * s_j + g_k64 * s_k + gamma(nblk * n * n, U64) * s_tr;
    let eps_k = k_error_factor_mixed(n, effective_k_panel(), naux * nocc_max, naux);
    let m_mixed = (U32 + g_j) * s_j + eps_k * s_k;
    Budget {
        t_gamma,
        m_mixed,
        s_j,
        s_k,
    }
}

// ---------------------------------------------------------------- the sweep

fn sized_systems() -> Vec<System> {
    vec![
        System::new("H2O/cc-pVDZ", water_xyz(), "cc-pvdz", Kind::Rhf),
        System::new(
            "C6H6/def2-SVP",
            Molecule::load_xyz("../../testdata/molecules/benzene.xyz").unwrap(),
            "def2-svp",
            Kind::Rhf,
        ),
        System::new(
            "C8H18/def2-SVP",
            Molecule::load_xyz("../../testdata/molecules/alkane_8.xyz").unwrap(),
            "def2-svp",
            Kind::Rhf,
        ),
        System::new(
            "C10H22/def2-SVP",
            Molecule::load_xyz("../../testdata/molecules/alkane_10.xyz").unwrap(),
            "def2-svp",
            Kind::Rhf,
        ),
    ]
}

/// One arm of a sweep row.
#[derive(Clone, Copy, Debug)]
struct ArmResult {
    arm: Arm,
    k: Kernels,
    /// `|E − E_f64|`.
    de: f64,
    bar: f64,
    dens: DensityErr,
    iterations: usize,
}

/// One sweep row: label, nbf, the f64 run's iterations and density gap, the
/// arms, and M.
struct Row {
    label: String,
    nbf: usize,
    f64_iterations: usize,
    f64_gap: f64,
    arms: Vec<ArmResult>,
    m: f64,
}

/// The f64 default: never consults the ladder, and runs the pre-ladder code.
fn check_f64_default(sys: &System, f64_run: &Run) {
    let label = sys.label;
    // Not circular: the counters are the ladder's own record of being stepped,
    // and they stay at zero only if `begin_build` returned before stepping it.
    assert_eq!(
        f64_run.ladder,
        LadderCounters::default(),
        "{label}: an f64 SCF stepped the ladder"
    );
    // Structural only: `JK_LADDER_OFF` is the ladder's own seam, so this pins
    // "inert" == "off", not "off" == origin/main (see
    // `f64_default_matches_pre_ladder_golden` for that).
    let off = scf(sys, Arm::F64NoLadder, Kernels::Both);
    assert_eq!(
        f64_run.res.energy.to_bits(),
        off.res.energy.to_bits(),
        "{label}: the f64 default is not bit-identical to the no-ladder path"
    );
    assert_eq!(f64_run.res.iterations, off.res.iterations);
    assert!(
        f64_run
            .res
            .fock_alpha
            .iter()
            .zip(off.res.fock_alpha.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "{label}: f64 Fock matrices differ"
    );
}

/// The counter and device assertions of one mixed arm.
fn check_arm_counters(sys: &System, arm: Arm, k: Kernels, r: &Run, f64_iterations: usize) {
    let label = sys.label;
    let l = r.ladder;
    check_kernel_provenance(label, sys.kind, k, r);
    // Every mixed arm really ran mixed device builds of its kernels, and the
    // ladder heard about it (a dropped notification leaves builds_mixed at 0).
    assert!(
        l.builds_mixed >= 1,
        "{label} {arm:?} {k:?}: no build ran mixed"
    );
    if k != Kernels::KOnly {
        assert!(
            r.gpu.dfj_device_builds >= 1,
            "{label} {arm:?}: RI-J never on the device"
        );
    }
    if sys.kind == Kind::Rhf && k != Kernels::JOnly {
        assert!(
            r.gpu.mixed_panels > 0,
            "{label} {arm:?} {k:?}: DF-K never ran mixed"
        );
    }
    // The f64 builds the ladder asks for run on the device too (the DfK holds
    // the f64 copy of B beside the f32 one), and iteration 1 (K from the guess
    // density) and ROHF's spin densities go through the occupied path by
    // factoring the density, so every K build of this SCF is a device build,
    // once per spin. Before the f64 copy the ladder's f64 builds ran the host
    // path; before the factor, iteration 1 and every ROHF build did.
    if k != Kernels::JOnly {
        let spins = if sys.kind == Kind::Rhf { 1 } else { 2 };
        let want = spins * r.res.iterations as u64;
        assert!(
            r.gpu.dfk_device_builds >= want,
            "{label} {arm:?} {k:?}: {} device DF-K builds, want >= {want} ({} iterations, {} mixed)",
            r.gpu.dfk_device_builds,
            r.res.iterations,
            l.builds_mixed
        );
    }
    // Consulted on every build of this SCF (the counters are process-wide, so
    // the SAD guess's free-atom SCFs add their own, all f64: they run inside
    // a rayon pool, where the device path never runs).
    assert!(
        l.builds_total as usize >= r.res.iterations,
        "{label} {arm:?}: the ladder skipped a build"
    );
    match arm {
        Arm::Ladder => {
            // The τ test ends the mixed builds by itself (no exit veto), and
            // at least two builds are f64: the first and the settled tail.
            assert_eq!(
                l.exit_rebuilt_f64, 0,
                "{label} {k:?}: the ladder never exited by itself"
            );
            assert!(l.builds_total >= l.builds_mixed + 2, "{label}: no f64 tail");
            // Pins the production τ by behaviour: at JK_LADDER_THRESH = 1e-5
            // every kernel set (dfk-occ included, whose τ = 0 run of C6H6
            // never converged) converges within the f64 count + 2.
            assert!(
                r.res.iterations <= f64_iterations + 2,
                "{label} {k:?}: production ladder took {} iterations vs f64 {f64_iterations}",
                r.res.iterations
            );
        }
        Arm::LadderTau0 | Arm::NeverExit => {
            // Mixed up to the exit, which the veto turned into f64 iterations.
            assert_eq!(l.exit_rebuilt_f64, 1, "{label} {arm:?}: no f64 exit");
            assert!(l.builds_total >= l.builds_mixed + 2);
        }
        Arm::NoExitRebuild => assert_eq!(l.exit_rebuilt_f64, 0),
        Arm::F64 | Arm::F64NoLadder | Arm::TwoWay => unreachable!(),
    }
}

/// One system through every arm: the production ladder with `both` and with
/// `dfk-occ` alone, then the τ = 0 stress and both mutants per `stress` kernel
/// set.
fn sweep(sys: &System, stress: &[Kernels]) -> Row {
    let label = sys.label;
    let f64_run = scf(sys, Arm::F64, Kernels::Both);
    check_f64_default(sys, &f64_run);
    let b = budget(sys, &f64_run.res);
    let f64_gap = density_orbital_gap(sys, &f64_run.res);
    let mut arms = vec![(Arm::Ladder, Kernels::Both), (Arm::Ladder, Kernels::KOnly)];
    for &k in stress {
        arms.extend([
            (Arm::LadderTau0, k),
            (Arm::NoExitRebuild, k),
            (Arm::NeverExit, k),
        ]);
    }
    eprintln!(
        "{label}: nbf {} naux {}  E_f64 {:.12} ({} it, max|D-2CC^T| {f64_gap:.2e})  S_J {:.3e}  S_K {:.3e}  T_gamma {:.3e}  M {:.3e}",
        sys.obs.nbasis(),
        sys.dfbs.nbasis(),
        f64_run.res.energy,
        f64_run.res.iterations,
        b.s_j,
        b.s_k,
        b.t_gamma,
        b.m_mixed
    );
    let bar = bar_of(&b, &f64_run.res);
    let mut out = Vec::new();
    for (arm, k) in arms {
        let r = scf(sys, arm, k);
        let de = (r.res.energy - f64_run.res.energy).abs();
        let dens = density_err(sys, &r.res, &f64_run.res);
        let l = r.ladder;
        eprintln!(
            "{label}: {arm:?} {k:?}: |dE| {de:.3e}  bar {bar:.3e}  max|D-D_f64| {:.2e}  max|D-2CC^T| {:.2e}  ({} it; ladder builds {} mixed {} exit-f64 {}; device J {} K {} mixed panels {})",
            dens.vs_f64, dens.vs_orbitals,
            r.res.iterations, l.builds_total, l.builds_mixed, l.exit_rebuilt_f64,
            r.gpu.dfj_device_builds, r.gpu.dfk_device_builds, r.gpu.mixed_panels
        );
        check_arm_counters(sys, arm, k, &r, f64_run.res.iterations);
        out.push(ArmResult {
            arm,
            k,
            de,
            bar,
            dens,
            iterations: r.res.iterations,
        });
    }
    Row {
        label: label.to_string(),
        nbf: sys.obs.nbasis(),
        f64_iterations: f64_run.res.iterations,
        f64_gap,
        arms: out,
        m: b.m_mixed,
    }
}

/// The energy and density assertions of a finished sweep (after the table, so
/// a failure still prints every row).
fn check_rows(rows: &[Row]) {
    for row in rows {
        let (label, m) = (&row.label, row.m);
        for a in &row.arms {
            let (arm, k, de, bar) = (a.arm, a.k, a.de, a.bar);
            if arm == Arm::NoExitRebuild {
                // The mutant without the exit rebuild keeps the first-order
                // mixed term: outside the bar, inside its derived budget.
                assert!(
                    de > bar,
                    "{label} {k:?}: no-exit mutant {de:e} inside the bar {bar:e}"
                );
                assert!(
                    de <= m + bar,
                    "{label} {k:?}: no-exit mutant {de:e} exceeds its first-order budget {:e}",
                    m + bar
                );
            } else {
                assert!(
                    de <= bar,
                    "{label} {arm:?} {k:?}: |dE| {de:e} above the bar {bar:e}"
                );
                assert_f64_density(label, &format!("{arm:?} {k:?}"), a.dens);
            }
        }
    }
}

/// The size sweep (H2O/cc-pVDZ, C6H6, C8H18, C10H22 at def2-SVP; RHF, RI-J and
/// DF-K from def2-universal-jkfit): see the file docs for what is asserted.
#[test]
fn ladder_energy_is_f64_quality_across_system_size_and_mutants_fail() {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    if !ready() {
        return;
    }
    let mut rows = Vec::new();
    for (i, sys) in sized_systems().into_iter().enumerate() {
        // Water also runs the stress with both kernels and with dfk-occ alone
        // (it converges there).
        let stress: &[Kernels] = if i == 0 {
            &[Kernels::JOnly, Kernels::Both, Kernels::KOnly]
        } else {
            &[Kernels::JOnly]
        };
        rows.push(sweep(&sys, stress));
    }
    eprintln!(
        "system            nbf  arm             kernels  it (f64)   |dE|        bar         M           max|D-D_f64|  max|D-2CC^T| (f64)"
    );
    for row in &rows {
        for a in &row.arms {
            eprintln!(
                "{:<17} {:>4}  {:<15} {:<8} {:>3} ({:>3})  {:.3e}   {:.3e}   {:.3e}   {:.2e}      {:.2e} ({:.2e})",
                row.label,
                row.nbf,
                format!("{:?}", a.arm),
                format!("{:?}", a.k),
                a.iterations,
                row.f64_iterations,
                a.de,
                a.bar,
                row.m,
                a.dens.vs_f64,
                a.dens.vs_orbitals,
                row.f64_gap
            );
        }
    }
    check_rows(&rows);
}

/// The f64 default against energies recorded WITHOUT the ladder code: the same
/// SCFs (this file's `scf` config, `Arm::F64`) run at b2ec65a9b, the merge
/// base of the ladder branch, which has no `jk_ladder` and no ladder hooks in
/// the device dispatchers. Unlike the `F64NoLadder` comparison (the ladder's
/// own off seam, bitwise but structural only) this would catch a change the
/// ladder made to the f64 path itself, such as a mixed build reaching it.
/// Recorded on this box's GTX 1080 (device f64 RI-J runs in the f64 default).
///
/// Iteration counts are exact. Energies are NOT bitwise: deliberate changes to
/// the f64 arithmetic move the last bits without touching the ladder (the first
/// was d1cedaf73, `dsyevd` for the Fock diagonalization; on 2026-11-10 water sat
/// 2.3e-13 Eh and benzene 1.1e-11 Eh from the golden, same 13 iterations). Two
/// f64 SCFs that differ only in rounding are what the derived bar bounds (file
/// docs: `2·T_γ + 2·|dE_exit|`; 3.4e-11 Eh for water, 3.5e-9 Eh for benzene),
/// so that is the tolerance. It stays five orders below the first-order error
/// `M` of a mixed build leaking into the f64 path (1e-4 Eh and up), which is
/// what this test is for; that margin is asserted too. All systems run and
/// print before anything is asserted.
#[test]
fn f64_default_matches_pre_ladder_golden() {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    if !ready() {
        return;
    }
    let golden: [(&str, Molecule, &str, u64, usize); 2] = [
        (
            "H2O/cc-pVDZ",
            water_xyz(),
            "cc-pvdz",
            0xc053_01b6_0893_26f6,
            13,
        ),
        (
            "C6H6/def2-SVP",
            Molecule::load_xyz("../../testdata/molecules/benzene.xyz").unwrap(),
            "def2-svp",
            0xc06c_d123_b8a0_0188,
            13,
        ),
    ];
    let mut rows = Vec::new();
    for (label, mol, obs, e_bits, iters) in golden {
        let sys = System::new(label, mol, obs, Kind::Rhf);
        let r = scf(&sys, Arm::F64, Kernels::Both);
        let b = budget(&sys, &r.res);
        let (bar, m) = (bar_of(&b, &r.res), b.m_mixed);
        let e_gold = f64::from_bits(e_bits);
        let de = (r.res.energy - e_gold).abs();
        eprintln!(
            "{label}: E {:.15} golden {e_gold:.15} |dE| {de:.2e} (bar {bar:.2e}, M {m:.2e}), {} it (golden {iters})",
            r.res.energy, r.res.iterations
        );
        rows.push((label, r, de, iters, bar, m));
    }
    for (label, r, de, iters, bar, m) in rows {
        assert_eq!(r.ladder, LadderCounters::default(), "{label}: stepped");
        assert_eq!(r.res.iterations, iters, "{label}: iterations");
        assert!(
            de <= bar,
            "{label}: f64 energy {de:e} Eh from the pre-ladder golden, above the bar {bar:e}"
        );
        // The tolerance must stay far below what it is meant to detect.
        assert!(bar < 1e-3 * m, "{label}: bar {bar:e} not below M {m:e}");
    }
}

/// Open shell: UHF and ROHF on H2O⁺/cc-pVDZ, the same split as `sweep`.
///
/// * The production ladder (τ = 1e-5) with BOTH kernels: RI-J and both spin
///   DF-K builds run mixed (ROHF reaches the occupied path through its factored
///   spin densities), end in f64 by themselves, and land inside the derived bar.
/// * The τ = 0 stress and its no-exit mutant with `dfj-pack` only, as `sweep`
///   does beyond water (`Kernels::JOnly`). With `dfk-occ` in every build the
///   SCF sits on the f32 noise floor and reaches the 1e-9 exit gate only by
///   chance. Measured on ROHF at d1cedaf73..main (2026-11-10, FERRIC_ROHF_TRACE):
///   DIIS error 2.5e-8 to 9e-8 and |dE| up to 2e-7 from iteration 8 to 200,
///   never converging; one rounding change earlier (3008a34b1) the same run
///   happened to pass the gate at iteration 125 (f64: 12), UHF at 63 (f64: 14).
#[test]
fn open_shell_ladder_exits_in_f64() {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    if !ready() {
        return;
    }
    let cation =
        || Molecule::load_xyz_with_charge("../../testdata/molecules/water.xyz", 1, 2).unwrap();
    let mut densities = Vec::new();
    for kind in [Kind::Uhf, Kind::Rohf] {
        let label = if kind == Kind::Uhf {
            "UHF H2O+"
        } else {
            "ROHF H2O+"
        };
        let sys = System::new(label, cation(), "cc-pvdz", kind);
        let f = scf(&sys, Arm::F64, Kernels::Both);
        assert_eq!(f.ladder, LadderCounters::default());
        let b = budget(&sys, &f.res);
        let bar = bar_of(&b, &f.res);
        let prod = scf(&sys, Arm::Ladder, Kernels::Both);
        let t0 = scf(&sys, Arm::LadderTau0, Kernels::JOnly);
        let mu = scf(&sys, Arm::NoExitRebuild, Kernels::JOnly);
        let de = |r: &Run| (r.res.energy - f.res.energy).abs();
        let (dp, d0, dm) = (de(&prod), de(&t0), de(&mu));
        eprintln!(
            "{label}: |dE| production {dp:.3e}  tau=0 {d0:.3e}  no-exit {dm:.3e}  bar {bar:.3e}  M {:.3e}",
            b.m_mixed
        );
        for (what, r) in [("production", &prod), ("tau=0", &t0)] {
            let dens = density_err(&sys, &r.res, &f.res);
            eprintln!(
                "{label}: {what} {} it (f64 {})  max|D-D_f64| {:.2e}  max|D-CC^T| {:.2e} (f64 {:.2e})  ladder {:?}",
                r.res.iterations,
                f.res.iterations,
                dens.vs_f64,
                dens.vs_orbitals,
                density_orbital_gap(&sys, &f.res),
                r.ladder
            );
            densities.push((label, what, dens));
        }
        check_arm_counters(&sys, Arm::Ladder, Kernels::Both, &prod, f.res.iterations);
        check_arm_counters(&sys, Arm::LadderTau0, Kernels::JOnly, &t0, f.res.iterations);
        check_kernel_provenance(label, kind, Kernels::JOnly, &mu);
        assert!(
            dp <= bar,
            "{label}: production |dE| {dp:e} above the bar {bar:e}"
        );
        assert!(
            d0 <= bar,
            "{label}: tau=0 |dE| {d0:e} above the bar {bar:e}"
        );
        assert!(
            dm > bar,
            "{label}: the no-exit mutant {dm:e} is inside the bar {bar:e}"
        );
        assert!(dm <= b.m_mixed + bar, "{label}: mutant above its budget");
    }
    // After both kinds, so a failure still prints both.
    for (label, what, dens) in densities {
        assert_f64_density(label, what, dens);
    }
}

/// The one-way latch, on a diffuse basis set. Benzene / aug-cc-pVDZ is where the
/// mixed `dfk-occ` builds' own error holds the density change at 5e-5 to 1e-4
/// (above τ) while the DIIS error falls: without the latch the ladder kept
/// returning to mixed and the SCF stalled. With it the mixed SCF converges
/// within a few iterations of the f64 one, and its energy within the f64 bar.
/// The iteration counts are MEASUREMENTS on this device (GTX 1080; this file's
/// `density_conv` 1e-9): f64 14, ladder 17, two-way not converged after 200.
/// The stalled mutant's count is chaotic (53 and 173 in earlier versions): it
/// hangs on the last bits of K. The bounds leave slack on both sides: ladder ≤ f64 +
/// 10, two-way ≥ 2·f64 and ≥ ladder + 10.
#[test]
fn a_diffuse_basis_does_not_stall_the_ladder_and_the_two_way_mutant_does() {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    if !ready() {
        return;
    }
    let sys = System::new(
        "C6H6/aug-cc-pVDZ",
        Molecule::load_xyz("../../testdata/molecules/benzene.xyz").unwrap(),
        "aug-cc-pvdz",
        Kind::Rhf,
    );
    let f = scf(&sys, Arm::F64, Kernels::KOnly);
    let l = scf(&sys, Arm::Ladder, Kernels::KOnly);
    let two = scf(&sys, Arm::TwoWay, Kernels::KOnly);
    let (nf, nl, n2) = (f.res.iterations, l.res.iterations, two.res.iterations);
    eprintln!("C6H6/aug-cc-pVDZ iterations: f64 {nf}, ladder {nl}, two-way {n2}");
    assert!(l.ladder.builds_mixed >= 1, "the ladder never ran mixed");
    assert!(nl <= nf + 10, "ladder took {nl} iterations vs f64 {nf}");
    assert!(
        n2 >= 2 * nf && n2 >= nl + 10,
        "the two-way mutant took {n2} iterations (ladder {nl}, f64 {nf}): the test no longer separates it"
    );
    let bar = bar_of(&budget(&sys, &f.res), &f.res);
    let de = (l.res.energy - f.res.energy).abs();
    assert!(de <= bar, "|dE| {de:e} above the f64 bar {bar:e}");
}
