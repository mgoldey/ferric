//! MPI distribution of the KS-DFT XC grid (`KsXc::new_deferred_on`,
//! `ferric_dft::xc_batch` `ranks.rs`): each rank integrates only its own
//! cost-balanced share of the grid batches and one all-reduce per build returns
//! the full V_xc / E_xc on every rank.
//!
//! Launch under `mpirun` (CI: np 1, 2, 3; see `.github/workflows/ci.yml`):
//!   OPENBLAS_NUM_THREADS=1 cargo test -p ferric-scf --features mpi \
//!       --test mpi_xc_grid --no-run
//!   mpirun -np 3 <binary> --nocapture --test-threads=1
//!
//! Every rank compares the distributed evaluator with a single-rank
//! (replicated) evaluator it builds itself with `ParallelContext::for_rank(0,
//! 1)`, which issues no collective. Without the `mpi` feature (or at np 1)
//! the distributed evaluator IS the single-rank one and every check holds
//! exactly.
//!
//! # The bound
//!
//! Both evaluators form the same per-batch contributions `x_b = V_b + V_bᵀ`
//! bit for bit (same batches, same screening, same points in the same order
//! inside a batch, same GEMMs, a pointwise libxc), and the same per-point
//! E_xc terms `t_g`; only the order in which they are summed differs (fixed
//! groups over a rank's batches, then the MPI sum). Any order of summation
//! of `n` terms is within `γ_{n−1}·Σ|x|` of the exact sum (Higham, Accuracy
//! and Stability, Thm 4.1; `γ_k = k·u/(1−k·u)`, `u = 2⁻⁵³`), so two orders
//! differ by at most
//!
//!   `|ΔV_ij| <= 2·γ_{K−1}·Σ_b |x_b,ij|`,   `|ΔE_xc| <= 2·γ_{N−1}·Σ_g |t_g|`,
//!
//! with `K` the batch count and `N` the point count of the whole grid; the
//! electron count is a point sum like E_xc. The magnitudes come from the
//! evaluator itself (`KsXc::xc_magnitudes`: the same sums over absolute
//! values). The f_xc response products are batch sums like V_xc.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_dft::grid::{AtomicGridConfig, GridPoint};
use ferric_dft::ks::{KsXc, KsXcUks};
use ferric_dft::xc_trait::{UksXcContribution, XcContribution, XcStorage};
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ndarray::Array2;

fn gamma(n: usize) -> f64 {
    let u = f64::EPSILON / 2.0;
    let nu = n as f64 * u;
    nu / (1.0 - nu)
}

fn water() -> Molecule {
    Molecule::parse_xyz(
        "3\nH2O\nO 0 0 0\nH 0 0.7572 0.5868\nH 0 -0.7572 0.5868\n",
        0,
        1,
    )
    .unwrap()
}

/// NH2 radical (doublet): the open-shell case.
fn nh2() -> Molecule {
    Molecule::parse_xyz(
        "3\nNH2\nN 0 0 0.1490\nH 0 0.8020 -0.5216\nH 0 -0.8020 -0.5216\n",
        0,
        2,
    )
    .unwrap()
}

/// Ethanol: enough batches that three ranks get genuinely uneven ranges.
fn ethanol() -> Molecule {
    Molecule::parse_xyz(
        "9\nethanol\n\
         C -0.0013 -0.4130 0.0000\nC 1.2124 0.4889 0.0000\nO -1.1871 0.3780 0.0000\n\
         H -0.0274 -1.0573 0.8848\nH -0.0274 -1.0573 -0.8848\nH 2.1371 -0.0950 0.0000\n\
         H 1.2013 1.1305 0.8851\nH 1.2013 1.1305 -0.8851\nH -1.9472 -0.2189 0.0000\n",
        0,
        1,
    )
    .unwrap()
}

/// A deterministic positive semi-definite density `scale·C·Cᵀ` (identical on
/// every rank), with `nocc` columns.
fn density(nbf: usize, nocc: usize, seed: usize, scale: f64) -> Array2<f64> {
    let c = Array2::from_shape_fn((nbf, nocc), |(i, j)| {
        ((i * 7 + j * 3 + seed * 5) % 11) as f64 * 0.04 - 0.18
    });
    scale * c.dot(&c.t())
}

/// Every rank's owned batch list covers each of the `nbatches` batches
/// exactly once: the ownership map is a partition of the whole grid's batches.
fn assert_partition(ctx: &ParallelContext, label: &str, (ids, nb): (&[u32], usize)) {
    let (hi, lo) = ctx.all_reduce_extremes(nb as f64);
    assert_eq!(hi, lo, "[{label}] ranks disagree on the batch count");
    let mut owned = vec![0.0_f64; nb];
    for &b in ids {
        owned[b as usize] += 1.0;
    }
    ctx.all_reduce_sum(&mut owned);
    let bad: Vec<usize> = (0..nb).filter(|&b| owned[b] != 1.0).collect();
    assert!(
        bad.is_empty(),
        "[{label}] {} of {nb} batches are not owned by exactly one rank (first {:?}: {:?})",
        bad.len(),
        bad.first(),
        bad.first().map(|&b| owned[b])
    );
    if ctx.size > 1 {
        assert!(
            ids.len() < nb,
            "[{label}] rank {} owns every batch",
            ctx.rank
        );
    }
    if ctx.is_root() {
        eprintln!(
            "[{label}] ownership: rank {} owns {} of {nb} batches",
            ctx.rank,
            ids.len()
        );
    }
}

/// `|a − b| <= 2·γ_{k−1}·m` elementwise; returns the largest ratio.
fn assert_within(label: &str, a: &Array2<f64>, b: &Array2<f64>, m: &Array2<f64>, k: usize) -> f64 {
    let g = 2.0 * gamma(k.saturating_sub(1));
    let mut worst = 0.0_f64;
    for ((x, y), s) in a.iter().zip(b).zip(m) {
        let d = (x - y).abs();
        let bound = g * s;
        assert!(
            d <= bound,
            "[{label}] |ΔV| = {d:.3e} over the bound 2γ_{}·M = {bound:.3e}",
            k - 1
        );
        if bound > 0.0 {
            worst = worst.max(d / bound);
        }
    }
    worst
}

/// The whole grid (`build_atomic_grid_pruned_on`: Becke weights computed in
/// bands and all-reduced) is the single-rank grid bit for bit: same points,
/// same order, same weights.
fn assert_same_grid(label: &str, a: &[GridPoint], b: &[GridPoint]) {
    assert_eq!(a.len(), b.len(), "[{label}] grid sizes differ");
    let bits = |p: &GridPoint| (p.xyz.map(f64::to_bits), p.weight.to_bits(), p.home_atom);
    let bad = a.iter().zip(b).position(|(p, q)| bits(p) != bits(q));
    assert!(
        bad.is_none(),
        "[{label}] grids differ first at point {bad:?}"
    );
}

fn grids() -> (AtomicGridConfig, AtomicGridConfig) {
    (
        AtomicGridConfig::production(),
        AtomicGridConfig::default_nlc(),
    )
}

/// Closed shell: distributed vs single-rank V_xc, E_xc and ∫ρ, and the RKS
/// f_xc response product, for one functional.
fn check_closed(ctx: &ParallelContext, mol: &Molecule, bs_name: &str, xc: &str) {
    let label = format!("{xc}/{bs_name} closed");
    let bs = basis::bundled(bs_name).unwrap();
    let (main, nlc) = grids();
    let one = ParallelContext::for_rank(0, 1);
    let mut r = KsXc::new_deferred_on(&one, (mol, &bs, xc), (&main, &nlc), None, None).unwrap();
    let mut d = KsXc::new_deferred_on(ctx, (mol, &bs, xc), (&main, &nlc), None, None).unwrap();
    r.commit_storage().unwrap();
    d.commit_storage().unwrap();
    assert_same_grid(&label, &r.grid, &d.grid);
    assert_partition(ctx, &label, d.xc_owned_batches());
    let local = d.xc_screening_stats().npts as f64;
    let mut sum = [local];
    ctx.all_reduce_sum(&mut sum);
    assert_eq!(
        sum[0],
        r.grid.len() as f64,
        "[{label}] owned points do not add up to the grid"
    );

    let nbf = ferric_dft::ao_grid::nbasis(mol, &bs).unwrap();
    let dm = density(nbf, mol.nelec() as usize / 2, 1, 2.0);
    let (k, n) = (r.xc_owned_batches().1, r.grid.len());
    let (mut vr, mut vd) = (Array2::zeros((nbf, nbf)), Array2::zeros((nbf, nbf)));
    let er = r.add_xc(&dm, &mut vr);
    let ed = d.add_xc(&dm, &mut vd);
    let (me, mv, mn) = r.xc_magnitudes(&dm);
    let wv = assert_within(&label, &vd, &vr, &mv, k);
    let be = 2.0 * gamma(n - 1) * me;
    assert!(
        (ed - er).abs() <= be,
        "[{label}] |ΔE_xc| = {:.3e} > {be:.3e}",
        (ed - er).abs()
    );
    let (nr, nd) = (r.integrated_electrons(&dm), d.integrated_electrons(&dm));
    let bn = 2.0 * gamma(n - 1) * mn;
    assert!(
        (nd - nr).abs() <= bn,
        "[{label}] |ΔN| = {:.3e} > {bn:.3e}",
        (nd - nr).abs()
    );
    eprintln!(
        "[{label}] rank {}/{}: E_xc {ed:.15} (ΔE {:.2e}, bound {be:.2e}); N {nd:.12} (ΔN {:.2e}, bound {bn:.2e}); max |ΔV|/bound {wv:.3}",
        ctx.rank,
        ctx.size,
        (ed - er).abs(),
        (nd - nr).abs()
    );

    // The f_xc response (Newton / stability) on the same partition.
    let xc_pol = ferric_dft::libxc::xc_def_from_name_nspin(xc, 2).unwrap();
    let budget = || usize::MAX;
    let fr = r.restricted_fxc(&xc_pol, &dm, &budget).unwrap().unwrap();
    let fd = d.restricted_fxc(&xc_pol, &dm, &budget).unwrap().unwrap();
    let dd = density(nbf, 2, 7, 0.01);
    let (ar, ad) = (fr.apply_restricted(&dd), fd.apply_restricted(&dd));
    let wf = assert_within(
        &format!("{label} f_xc"),
        &ad,
        &ar,
        &fr.restricted_magnitudes(&dd),
        k,
    );
    eprintln!("[{label}] rank {}: f_xc max |Δ|/bound {wf:.3}", ctx.rank);
}

/// Open shell: distributed vs single-rank V_α, V_β, E_xc and ∫ρ_σ.
fn check_open(ctx: &ParallelContext, mol: &Molecule, bs_name: &str, xc: &str) {
    let label = format!("{xc}/{bs_name} open");
    let bs = basis::bundled(bs_name).unwrap();
    let (main, nlc) = grids();
    let one = ParallelContext::for_rank(0, 1);
    let mut r = KsXcUks::new_deferred_on(&one, (mol, &bs, xc), (&main, &nlc), None, None).unwrap();
    let mut d = KsXcUks::new_deferred_on(ctx, (mol, &bs, xc), (&main, &nlc), None, None).unwrap();
    r.commit_storage().unwrap();
    d.commit_storage().unwrap();
    assert_same_grid(&label, &r.grid, &d.grid);
    assert_partition(ctx, &label, d.xc_owned_batches());
    let nbf = ferric_dft::ao_grid::nbasis(mol, &bs).unwrap();
    let ne = mol.nelec() as usize;
    let (na, nb) = (ne.div_ceil(2), ne / 2);
    let (da, db) = (density(nbf, na, 2, 1.0), density(nbf, nb, 3, 1.0));
    let (k, n) = (r.xc_owned_batches().1, r.grid.len());
    let z = || Array2::<f64>::zeros((nbf, nbf));
    let (mut ra, mut rb, mut xa, mut xb) = (z(), z(), z(), z());
    let er = r.add_xc_uks(&da, &db, &mut ra, &mut rb);
    let ed = d.add_xc_uks(&da, &db, &mut xa, &mut xb);
    let (me, ma, mb, (mna, mnb)) = r.xc_magnitudes_uks(&da, &db);
    let wa = assert_within(&format!("{label} α"), &xa, &ra, &ma, k);
    let wb = assert_within(&format!("{label} β"), &xb, &rb, &mb, k);
    let be = 2.0 * gamma(n - 1) * me;
    assert!(
        (ed - er).abs() <= be,
        "[{label}] |ΔE_xc| = {:.3e} > {be:.3e}",
        (ed - er).abs()
    );
    let (nra, nrb) = r.integrated_electrons_uks(&da, &db);
    let (nda, ndb) = d.integrated_electrons_uks(&da, &db);
    for (x, y, m, s) in [(nda, nra, mna, "α"), (ndb, nrb, mnb, "β")] {
        let bn = 2.0 * gamma(n - 1) * m;
        assert!(
            (x - y).abs() <= bn,
            "[{label}] |ΔN_{s}| = {:.3e} > {bn:.3e}",
            (x - y).abs()
        );
    }
    eprintln!(
        "[{label}] rank {}/{}: E_xc {ed:.15} (ΔE {:.2e}, bound {be:.2e}); max |ΔV|/bound α {wa:.3} β {wb:.3}",
        ctx.rank,
        ctx.size,
        (ed - er).abs()
    );
}

#[test]
fn mpi_xc_grid_matrices_match_single_rank() {
    let ctx = ParallelContext::default();
    let w = water();
    // LDA, GGA, hybrid GGA (its semilocal part), meta-GGA.
    for xc in ["LDA", "PBE", "B3LYP", "SCAN"] {
        check_closed(&ctx, &w, "cc-pvdz", xc);
    }
    check_closed(&ctx, &ethanol(), "def2-svp", "PBE");
    let r = nh2();
    for xc in ["PBE", "B3LYP"] {
        check_open(&ctx, &r, "cc-pvdz", xc);
    }
}

/// Converged KS energies: the SCF with the distributed grid (and the
/// distributed J/K the context selects) against the same SCF on a one-rank
/// context, on every rank. Four-centre direct J/K for the hybrids
/// (`df_j_aux = df_k_aux = ""`, the explicit opt-out of the hybrid DF
/// auto-default), so the J/K side only reorders a sum too. On this branch's
/// base the auto-default RI-K takes a different route under MPI (aux-major,
/// banded) than on one rank (pair-major) and the two differ by 2.7e-7 Eh
/// (measured, B3LYP water, np 2 and 3 alike): a J/K property, not the
/// grid's. That rank-count difference is fixed on the MPI integration branch
/// (`perf/mpi-parallelism`), so once this merges there the four-centre pin
/// can be dropped and the hybrids run on the RI-JK default.
#[test]
fn mpi_xc_grid_scf_energies_match_single_rank() {
    use ferric_scf::rhf::{solve_rhf, RhfConfig};
    use ferric_scf::rohf::solve_rohf;
    use ferric_scf::screening::SchwarzBounds;
    use ferric_scf::uhf::solve_uhf;
    let ctx = ParallelContext::default();
    let one = ParallelContext::for_rank(0, 1);
    let tight = |xc: &str| {
        RhfConfig::default()
            .with_xc(xc)
            .with_energy_conv(1e-11)
            .with_density_conv(1e-9)
    };
    let op = Operator::coulomb();
    let mut worst = 0.0_f64;
    let mut report = |label: &str, e_one: f64, e_dist: f64| {
        let de = (e_dist - e_one).abs();
        eprintln!(
            "[{label}] rank {}/{}: E(dist) {e_dist:.12} E(one rank) {e_one:.12} |ΔE| {de:.2e}",
            ctx.rank, ctx.size
        );
        assert!(de <= 1e-10, "[{label}] |ΔE| = {de:.3e} Eh > 1e-10 Eh");
        worst = worst.max(de);
    };

    let w = water();
    let bs = basis::bundled("cc-pvdz").unwrap();
    let obs = PreparedBasis::new(&w, &bs).unwrap();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    for (xc, cfg) in [
        ("PBE", tight("PBE").with_df_j_aux("def2-universal-jkfit")),
        ("B3LYP", tight("B3LYP").with_df_j_aux("").with_df_k_aux("")),
    ] {
        let e1 = solve_rhf(&one, &w, &obs, op, &bounds, &cfg).unwrap().energy;
        let ed = solve_rhf(&ctx, &w, &obs, op, &bounds, &cfg).unwrap().energy;
        report(&format!("RKS {xc} water"), e1, ed);
    }

    let r = nh2();
    let obs = PreparedBasis::new(&r, &bs).unwrap();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let cfg = tight("B3LYP").with_df_j_aux("").with_df_k_aux("");
    let e1 = solve_uhf(&one, &r, &obs, &bounds, &cfg).unwrap().energy;
    let ed = solve_uhf(&ctx, &r, &obs, &bounds, &cfg).unwrap().energy;
    report("UKS B3LYP NH2", e1, ed);
    let cfg = tight("PBE");
    let e1 = solve_rohf(&one, &r, &obs, op, &bounds, &cfg)
        .unwrap()
        .energy;
    let ed = solve_rohf(&ctx, &r, &obs, op, &bounds, &cfg)
        .unwrap()
        .energy;
    report("ROKS PBE NH2", e1, ed);

    let (hi, _) = ctx.all_reduce_extremes(worst);
    if ctx.is_root() {
        eprintln!("[scf] worst |E(dist) − E(one rank)| over ranks: {hi:.2e} Eh");
    }
}

/// Aborts the process if not dropped within `limit`: a rank stuck in a
/// collective its peers skipped never returns, and a hung job is the failure
/// this guards against, so it must fail the run rather than stall it.
struct Watchdog(Option<std::sync::mpsc::Sender<()>>);

impl Watchdog {
    fn start(limit: std::time::Duration) -> Self {
        let (tx, rx) = std::sync::mpsc::channel::<()>();
        std::thread::spawn(move || {
            if let Err(std::sync::mpsc::RecvTimeoutError::Timeout) = rx.recv_timeout(limit) {
                eprintln!("[fault] watchdog: no result after {limit:?}, a rank is hung; aborting");
                std::process::abort();
            }
        });
        Self(Some(tx))
    }
}

impl Drop for Watchdog {
    fn drop(&mut self) {
        self.0.take();
    }
}

/// A failure on ONE rank (rank 1; nothing to check at np 1) of any distributed XC stage
/// fails EVERY rank, promptly, with the same verdict: the failing rank its own
/// error and the others `OTHER_RANK_FAILED`. No rank enters the reduction
/// after a failed vote, so the ranks stay in lockstep: each stage is followed
/// by a clean call that must succeed and agree across ranks. The fault is
/// injected (`ferric_dft::xc_batch::fault`, test-only feature) into each
/// stage in turn: the Becke weight band, the construction (screening and
/// storage), the deferred commit, an RKS and a UKS integration, the f_xc
/// kernel build, and one f_xc product (which panics, on every rank).
#[test]
fn mpi_xc_grid_failure_on_one_rank_fails_every_rank() {
    use ferric_dft::xc_batch::{fault, XcStage, OTHER_RANK_FAILED};
    use std::time::{Duration, Instant};
    let ctx = ParallelContext::default();
    if ctx.size == 1 {
        // One rank has no peer to leave waiting, and its grid build is the
        // untouched single-rank one (no vote to inject into).
        eprintln!("[fault] one rank: nothing to check");
        return;
    }
    let victim = 1;
    let _watchdog = Watchdog::start(Duration::from_secs(300));
    let want = |stage: XcStage| {
        if ctx.rank == victim {
            fault::message(stage, victim)
        } else {
            OTHER_RANK_FAILED.to_string()
        }
    };
    let mut slowest = 0.0_f64;
    let mut check = |label: &str, stage: XcStage, t: Instant, got: Result<(), String>| {
        let secs = t.elapsed().as_secs_f64();
        let e = got.expect_err(&format!("[{label}] rank {} succeeded", ctx.rank));
        assert!(
            e.contains(&want(stage)),
            "[{label}] rank {}: expected {:?} in {e:?}",
            ctx.rank,
            want(stage)
        );
        eprintln!(
            "[fault {label}] rank {}/{}: failed in {secs:.3} s: {e}",
            ctx.rank, ctx.size
        );
        slowest = slowest.max(secs);
    };
    // The ranks agree on a value after each failure: they are in lockstep.
    let agreed = |label: &str, x: f64| {
        let (hi, lo) = ctx.all_reduce_extremes(x);
        assert_eq!(hi.to_bits(), lo.to_bits(), "[{label}] ranks disagree");
    };
    let armed = |stage: XcStage, f: &mut dyn FnMut() -> Result<(), String>| {
        fault::arm(stage, victim);
        let r = f();
        fault::disarm();
        r
    };

    let (main, nlc) = grids();
    let w = water();
    let bs = basis::bundled("cc-pvdz").unwrap();
    let build = || KsXc::new_deferred_on(&ctx, (&w, &bs, "PBE"), (&main, &nlc), None, None);
    for (label, stage) in [
        ("becke", XcStage::BeckeWeights),
        ("construct", XcStage::Construct),
    ] {
        let t = Instant::now();
        let r = armed(stage, &mut || {
            build().map(|_| ()).map_err(|e| e.to_string())
        });
        check(label, stage, t, r);
    }
    let mut x = build().unwrap();
    let t = Instant::now();
    let r = armed(XcStage::Commit, &mut || x.commit_storage().map(|_| ()));
    check("commit", XcStage::Commit, t, r);

    let mut x = build().unwrap();
    x.commit_storage().unwrap();
    let nbf = ferric_dft::ao_grid::nbasis(&w, &bs).unwrap();
    let dm = density(nbf, 5, 1, 2.0);
    let t = Instant::now();
    let r = armed(XcStage::Integrate, &mut || {
        let mut f = Array2::zeros((nbf, nbf));
        x.try_add_xc(&dm, &mut f)
            .map(|_| ())
            .map_err(|e| e.to_string())
    });
    check("rks integrate", XcStage::Integrate, t, r);
    let mut f = Array2::zeros((nbf, nbf));
    agreed("rks integrate", x.try_add_xc(&dm, &mut f).unwrap());

    let xc_pol = ferric_dft::libxc::xc_def_from_name_nspin("PBE", 2).unwrap();
    let budget = || usize::MAX;
    let t = Instant::now();
    let r = armed(XcStage::Fxc, &mut || {
        x.restricted_fxc(&xc_pol, &dm, &budget)
            .expect("a screened grid")
            .map(|_| ())
    });
    check("fxc build", XcStage::Fxc, t, r);
    let fx = x.restricted_fxc(&xc_pol, &dm, &budget).unwrap().unwrap();
    let dd = density(nbf, 2, 7, 0.01);
    let t = Instant::now();
    // The product reports a failed vote by panicking on every rank. The
    // panic is expected and caught here, so the default hook's "panicked at"
    // line is kept out of the rank's output: the CI job reads any such line
    // as a failed rank.
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let r = armed(XcStage::Fxc, &mut || {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| fx.apply_restricted(&dd)))
            .map(|_| ())
            .map_err(|p| {
                p.downcast_ref::<String>()
                    .cloned()
                    .unwrap_or_else(|| "non-string panic".into())
            })
    });
    std::panic::set_hook(hook);
    check("fxc product", XcStage::Fxc, t, r);
    agreed("fxc product", fx.apply_restricted(&dd).sum());

    let r = nh2();
    let mut u =
        KsXcUks::new_deferred_on(&ctx, (&r, &bs, "PBE"), (&main, &nlc), None, None).unwrap();
    u.commit_storage().unwrap();
    let (da, db) = (density(nbf, 5, 2, 1.0), density(nbf, 4, 3, 1.0));
    let t = Instant::now();
    let res = armed(XcStage::Integrate, &mut || {
        let (mut fa, mut fb) = (Array2::zeros((nbf, nbf)), Array2::zeros((nbf, nbf)));
        u.try_add_xc_uks((&da, &db), &mut fa, &mut fb)
            .map(|_| ())
            .map_err(|e| e.to_string())
    });
    check("uks integrate", XcStage::Integrate, t, res);
    let (mut fa, mut fb) = (Array2::zeros((nbf, nbf)), Array2::zeros((nbf, nbf)));
    agreed(
        "uks integrate",
        u.try_add_xc_uks((&da, &db), &mut fa, &mut fb).unwrap(),
    );

    let (hi, _) = ctx.all_reduce_extremes(slowest);
    if ctx.is_root() {
        eprintln!("[fault] slowest failing stage over ranks: {hi:.3} s");
    }
    assert!(hi < 60.0, "a failing stage took {hi:.1} s");
}
