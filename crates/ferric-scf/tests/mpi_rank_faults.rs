//! A rank-local failure on ONE rank of an MPI world, at each rank-local step
//! that sits before a collective (`ferric_scf::rank_agree`): every rank must
//! return an error, promptly, instead of the failing rank leaving while the
//! others wait in the collective.
//!
//! Launch under `mpirun` at np = 1, 2, 3 (the CI `mpi` job does):
//!   OPENBLAS_NUM_THREADS=1 cargo test -p ferric-scf --features mpi \
//!       --test mpi_rank_faults --no-run
//!   mpirun -np 2 <path-to-test-binary> --nocapture --test-threads=1
//!
//! The fault is armed on rank `size − 1` only (at np 1 that is the one rank,
//! which then just returns its own error). Each test ends in a world
//! collective, so a rank that left early would be caught there too; the
//! watchdog aborts a hung run.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::df_j::{DfJ, RiJPrecision};
use ferric_scf::optimize::OptimizeConfig;
use ferric_scf::rank_agree::{inject_fault_for_test, stage};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ndarray::Array2;
use std::time::{Duration, Instant};

#[path = "common/watchdog.rs"]
mod watchdog;
use watchdog::Watchdog;

const WATER: &str = "3\nH2O\nO 0 0 0\nH 0 0.7572 0.5868\nH 0 -0.7572 0.5868\n";
const BASIS: &str = "sto-3g";
const AUX: &str = "def2-universal-jkfit";

/// The watchdog limit: every test here finishes in seconds when the ranks
/// agree, and a hung one is the failure.
const LIMIT: Duration = Duration::from_secs(120);

fn water(charge: i32, mult: usize) -> Molecule {
    Molecule::parse_xyz(WATER, charge, mult).unwrap()
}

fn setup(mol: &Molecule, name: &str) -> (PreparedBasis, SchwarzBounds) {
    let obs = PreparedBasis::new(mol, &basis::bundled(name).unwrap()).unwrap();
    let bounds = SchwarzBounds::compute(Operator::coulomb(), &obs).unwrap();
    (obs, bounds)
}

fn config() -> RhfConfig {
    RhfConfig::default()
        .with_density_conv(1e-8)
        .with_max_iter(60)
}

/// Run `f` with `site` armed on the last rank, then require an error on
/// every rank within the watchdog, and meet the other ranks once more.
fn every_rank_fails<T>(
    world: &ParallelContext,
    site: &'static str,
    f: impl FnOnce() -> Result<T, FerricError>,
) {
    let _watchdog = Watchdog::start(LIMIT);
    let t0 = Instant::now();
    let armed = world.rank + 1 == world.size;
    let out = {
        let _fault = armed.then(|| inject_fault_for_test(site));
        f()
    };
    let msg = match &out {
        Ok(_) => "Ok".to_string(),
        Err(e) => e.to_string(),
    };
    eprintln!(
        "[fault] {site}: rank {}/{} ({}) -> {msg} after {:.2?}",
        world.rank,
        world.size,
        if armed { "armed" } else { "healthy" },
        t0.elapsed()
    );
    let failed_here = out.is_err();
    // Every rank failed: one collective all of them meet.
    assert!(
        world.all_true(failed_here, "test: every rank failed"),
        "{site}: some rank returned Ok while another failed"
    );
    assert!(failed_here, "{site}: this rank returned Ok");
}

/// The RI-J metric build of `DfJ::new_for_jk` fails on one rank while the
/// f32 tier is asked for, so the healthy ranks would next meet the f32 vote
/// (the CodeRabbit 4730370003 hazard). Every rank must return an error.
#[test]
fn mpi_rank_faults_ri_j_metric_on_one_rank_fails_every_rank() {
    let world = ParallelContext::default();
    let mol = water(0, 1);
    let obs = PreparedBasis::new(&mol, &basis::bundled("def2-svp").unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled(AUX).unwrap()).unwrap();
    every_rank_fails(&world, stage::RI_J_METRIC, || {
        DfJ::new_for_jk(
            Operator::coulomb(),
            &mol,
            &obs,
            &dfbs,
            usize::MAX / 4,
            Some(&world),
            0.0,
            RiJPrecision::F32,
            ferric_core::gpu::DeviceSite::plain(obs.nbasis()),
        )
    });
}

/// A geometry step's correction fails on one rank (each of the three SCF
/// families' callbacks), with `max_steps = 0`: the initial geometry is still
/// evaluated through the callback (the CodeRabbit 4730370009 hazard).
#[test]
fn mpi_rank_faults_a_geometry_correction_on_one_rank_fails_every_rank() {
    let world = ParallelContext::default();
    let opt = OptimizeConfig {
        max_steps: 0,
        ..OptimizeConfig::default()
    };
    let op = Operator::coulomb();
    let failing = world.rank + 1 == world.size;
    let correction = |_: &Molecule, _: &ferric_scf::result::ScfResult| {
        if failing {
            Err(FerricError::General("injected correction failure".into()))
        } else {
            Ok((0.0, None::<Array2<f64>>))
        }
    };
    let closed = water(0, 1);
    let open = water(1, 2);
    every_rank_fails(&world, stage::GEOMETRY_CORRECTION, || {
        ferric_scf::optimize::optimize_geometry_with_scf_correction(
            &world,
            &closed,
            BASIS,
            op,
            &config(),
            &opt,
            correction,
        )
    });
    every_rank_fails(&world, stage::GEOMETRY_CORRECTION, || {
        ferric_scf::optimize::optimize_geometry_uhf_with_scf_correction(
            &world,
            &open,
            BASIS,
            op,
            &config(),
            &opt,
            correction,
        )
    });
    every_rank_fails(&world, stage::GEOMETRY_CORRECTION, || {
        ferric_scf::optimize::optimize_geometry_rohf_with_scf_correction(
            &world,
            &open,
            BASIS,
            op,
            &config(),
            &opt,
            correction,
        )
    });
}

/// A geometry step's SCF gradient fails on one rank.
#[test]
fn mpi_rank_faults_a_geometry_gradient_on_one_rank_fails_every_rank() {
    let world = ParallelContext::default();
    let opt = OptimizeConfig {
        max_steps: 0,
        ..OptimizeConfig::default()
    };
    let op = Operator::coulomb();
    let (closed, open) = (water(0, 1), water(1, 2));
    every_rank_fails(&world, stage::SCF_GRADIENT, || {
        ferric_scf::optimize::optimize_geometry(&world, &closed, BASIS, op, &config(), &opt)
    });
    every_rank_fails(&world, stage::SCF_GRADIENT, || {
        ferric_scf::optimize::optimize_geometry_uhf(&world, &open, BASIS, op, &config(), &opt)
    });
    every_rank_fails(&world, stage::SCF_GRADIENT, || {
        ferric_scf::optimize::optimize_geometry_rohf(&world, &open, BASIS, op, &config(), &opt)
    });
}

/// An SCF iteration's Fock assembly, then its energy stage, fails on one
/// rank (after the last J/K collective, before the root-state broadcast),
/// for RHF, UHF and ROHF.
#[test]
fn mpi_rank_faults_an_scf_iteration_step_on_one_rank_fails_every_rank() {
    let world = ParallelContext::default();
    let op = Operator::coulomb();
    let closed = water(0, 1);
    let open = water(1, 2);
    let (cp, cb) = setup(&closed, BASIS);
    let (op_, ob) = setup(&open, BASIS);
    for site in [stage::SCF_FOCK_BUILD, stage::SCF_ENERGY_STAGE] {
        every_rank_fails(&world, site, || {
            solve_rhf(&world, &closed, &cp, op, &cb, &config())
        });
        every_rank_fails(&world, site, || {
            ferric_scf::uhf::solve_uhf(&world, &open, &op_, &ob, &config())
        });
        every_rank_fails(&world, site, || {
            ferric_scf::rohf::solve_rohf(&world, &open, &op_, op, &ob, &config())
        });
    }
}

/// A DF-increments step's Fock diagonalization fails on one rank.
#[test]
fn mpi_rank_faults_a_df_increments_diagonalization_on_one_rank_fails_every_rank() {
    let world = ParallelContext::default();
    let mol = water(0, 1);
    let (prep, bounds) = setup(&mol, "def2-svp");
    every_rank_fails(&world, stage::DF_INCREMENTS_DIAG, || {
        ferric_scf::df_increments::solve_rhf_with_df_increments(
            &world,
            &mol,
            &prep,
            Operator::coulomb(),
            &bounds,
            &config(),
            None,
        )
    });
}

/// A block-CPHF operator application of the analytic Hessian fails on one
/// rank.
#[test]
fn mpi_rank_faults_a_cphf_application_on_one_rank_fails_every_rank() {
    let world = ParallelContext::default();
    let mol = water(0, 1);
    let op = Operator::coulomb();
    let (prep, bounds) = setup(&mol, BASIS);
    let cfg = config();
    let res = solve_rhf(&world, &mol, &prep, op, &bounds, &cfg).unwrap();
    every_rank_fails(&world, stage::CPHF_APPLY, || {
        ferric_scf::hessian::rhf_hessian(&world, &mol, &prep, op, &bounds, &res, &cfg)
    });
}

/// An RI-JK configuration (RI-J and RI-K on the def2 JK-fit basis).
fn ri_jk_config() -> RhfConfig {
    config()
        .with_df_j_aux(ferric_scf::options::AuxBasis::parse(AUX).unwrap())
        .with_df_k_aux(ferric_scf::options::AuxBasis::parse(AUX).unwrap())
}

/// The exact four-centre J/K built directly every iteration (never from
/// the in-core ERI store, which `auto` picks for water on one rank and
/// whose replicated build has no collective to test).
fn direct_config() -> RhfConfig {
    let mut cfg = config();
    cfg.eri = ferric_scf::incore_jk::EriMode::Direct;
    cfg
}

/// The range-separated hybrid whose separate SR and LR RI-K builds follow
/// each other within one Fock build (on the stored-tensor RI-J).
const RSH: &str = "wb97x-v";

/// A rank-local failure inside one J/K build, just before one of its
/// reductions (the J reduction of RI-J, the K reduction of RI-K), for the
/// RHF, UHF and ROHF RI-JK SCF, and the d_P, J and K reductions of a
/// range-separated UKS (whose SR and LR exchange builds follow each other;
/// its stored-tensor RI-J has the d_P reduction, the shared pair-major
/// tensor of the others does not). On one rank the build's error used to
/// return while the others waited in that reduction, or in the next
/// build's (the open-shell J before K, the second RSH exchange).
#[test]
fn mpi_rank_faults_an_ri_jk_reduction_on_one_rank_fails_every_rank() {
    let world = ParallelContext::default();
    let op = Operator::coulomb();
    let (closed, open) = (water(0, 1), water(1, 2));
    let (cp, cb) = setup(&closed, "def2-svp");
    let (op_, ob) = setup(&open, "def2-svp");
    for site in [stage::RI_J_J, stage::RI_K] {
        every_rank_fails(&world, site, || {
            solve_rhf(&world, &closed, &cp, op, &cb, &ri_jk_config())
        });
        every_rank_fails(&world, site, || {
            ferric_scf::uhf::solve_uhf(&world, &open, &op_, &ob, &ri_jk_config())
        });
        every_rank_fails(&world, site, || {
            ferric_scf::rohf::solve_rohf(&world, &open, &op_, op, &ob, &ri_jk_config())
        });
    }
    for site in [stage::RI_J_D_P, stage::RI_J_J, stage::RI_K] {
        every_rank_fails(&world, site, || {
            ferric_scf::uhf::solve_uhf(&world, &open, &op_, &ob, &ri_jk_config().with_xc(RSH))
        });
    }
}

/// A rank-local failure inside one J/K build of a DF-increments step,
/// whose RI-J build is followed by its RI-K build (gap: the J build's
/// error returned while the others waited in the K reduction), and in its
/// exact four-centre increment build (before its digest vote and before
/// its reduction).
#[test]
fn mpi_rank_faults_a_df_increments_build_on_one_rank_fails_every_rank() {
    let world = ParallelContext::default();
    let mol = water(0, 1);
    let (prep, bounds) = setup(&mol, "def2-svp");
    for site in [
        stage::RI_J_J,
        stage::RI_K,
        stage::JK_DIGEST,
        stage::DIRECT_JK,
    ] {
        every_rank_fails(&world, site, || {
            ferric_scf::df_increments::solve_rhf_with_df_increments(
                &world,
                &mol,
                &prep,
                Operator::coulomb(),
                &bounds,
                &config(),
                None,
            )
        });
    }
}

/// A rank-local failure in a four-centre J/K build: before its first vote
/// (the digest), and just before its reduction, for the default direct
/// builders of RHF, UHF and ROHF and LinK's J/K walk (RHF and UHF).
#[test]
fn mpi_rank_faults_a_direct_jk_build_on_one_rank_fails_every_rank() {
    let world = ParallelContext::default();
    let op = Operator::coulomb();
    let (closed, open) = (water(0, 1), water(1, 2));
    let (cp, cb) = setup(&closed, BASIS);
    let (op_, ob) = setup(&open, BASIS);
    for site in [stage::JK_DIGEST, stage::DIRECT_JK] {
        every_rank_fails(&world, site, || {
            solve_rhf(&world, &closed, &cp, op, &cb, &direct_config())
        });
        every_rank_fails(&world, site, || {
            ferric_scf::uhf::solve_uhf(&world, &open, &op_, &ob, &direct_config())
        });
        every_rank_fails(&world, site, || {
            ferric_scf::rohf::solve_rohf(&world, &open, &op_, op, &ob, &direct_config())
        });
    }
    let link = direct_config().with_k_builder(ferric_scf::options::KBuilderKind::Link);
    // LinK builds J and K in one walk, closed and open shell: its set-up
    // (shapes, interrupt, engine pool) is settled in the build's first vote,
    // under the digest's tag, and the walk in its J/K reduction.
    for site in [stage::JK_DIGEST, stage::LINK_JK] {
        every_rank_fails(&world, site, || {
            solve_rhf(&world, &closed, &cp, op, &cb, &link)
        });
        every_rank_fails(&world, site, || {
            ferric_scf::uhf::solve_uhf(&world, &open, &op_, &ob, &link)
        });
    }
}

/// `rhf::build_multi_jk` (the Python `get_jk` path) with a rank-local
/// failure in its set-up, before the build's first collective: the engine
/// pool (an injected fault) and the shape check (a density of the wrong
/// shape on the last rank only), on the unrotated build (STO-3G) and the
/// contraction-rotated one (cc-pVDZ, `gc_rotation = auto`). The failing
/// rank used to return while the others waited in the build's reduction
/// (unrotated) or its rotation charge (rotated). Then a healthy build on
/// every rank equals the one-rank build.
#[test]
fn mpi_rank_faults_a_multi_jk_set_up_on_one_rank_fails_every_rank() {
    use ferric_scf::direct_jk::GcRotate;
    use ferric_scf::rhf::build_multi_jk;
    let world = ParallelContext::default();
    let mol = water(0, 1);
    let last = world.rank + 1 == world.size;
    for (name, rotate) in [(BASIS, None), ("cc-pvdz", Some(GcRotate::Auto))] {
        let (prep, bounds) = setup(&mol, name);
        bounds.gc.set_request(rotate);
        let n = prep.nbasis();
        let d = Array2::from_shape_fn((n, n), |(i, j)| 0.01 * ((i * j + i + j) % 7) as f64);
        let bad = Array2::<f64>::zeros((n + 1, n + 1));
        let thresh = 1e-12;
        every_rank_fails(&world, stage::MULTI_JK_SETUP, || {
            build_multi_jk(&world, &prep, &bounds, thresh, &[&d], &[&d])
        });
        every_rank_fails(&world, "test: a wrong shape, no injected fault", || {
            let mine = if last { &bad } else { &d };
            build_multi_jk(&world, &prep, &bounds, thresh, &[mine], &[mine])
        });
        let (j, k) = build_multi_jk(&world, &prep, &bounds, thresh, &[&d], &[&d]).unwrap();
        let one = ParallelContext::for_rank(0, 1);
        let (j1, k1) = build_multi_jk(&one, &prep, &bounds, thresh, &[&d], &[&d]).unwrap();
        let diff = |a: &Array2<f64>, b: &Array2<f64>| {
            a.iter()
                .zip(b)
                .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
        };
        let (dj, dk) = (diff(&j[0], &j1[0]), diff(&k[0], &k1[0]));
        eprintln!(
            "[multi-jk] {name}: rank {}/{} |J - J1| {dj:.1e} |K - K1| {dk:.1e}",
            world.rank, world.size
        );
        assert!(dj < 1e-12 && dk < 1e-12, "{name}: {dj:e} {dk:e}");
    }
}

/// A geometry step's basis and screening set-up fails on one rank, before
/// the step's SCF (whose first collective the others would wait in).
#[test]
fn mpi_rank_faults_a_geometry_set_up_on_one_rank_fails_every_rank() {
    let world = ParallelContext::default();
    let opt = OptimizeConfig {
        max_steps: 0,
        ..OptimizeConfig::default()
    };
    let op = Operator::coulomb();
    let (closed, open) = (water(0, 1), water(1, 2));
    every_rank_fails(&world, stage::GEOMETRY_SETUP, || {
        ferric_scf::optimize::optimize_geometry(&world, &closed, BASIS, op, &config(), &opt)
    });
    every_rank_fails(&world, stage::GEOMETRY_SETUP, || {
        ferric_scf::optimize::optimize_geometry_uhf(&world, &open, BASIS, op, &config(), &opt)
    });
    every_rank_fails(&world, stage::GEOMETRY_SETUP, || {
        ferric_scf::optimize::optimize_geometry_rohf(&world, &open, BASIS, op, &config(), &opt)
    });
}

/// The votes carry a stage tag: ranks at the same stage agree as before,
/// and a rank at another stage (a mis-paired collective) makes EVERY rank
/// fail loudly instead of reading the other stage's counts as its own. The
/// panic is caught here (its message silenced) so the test reports it.
#[test]
fn mpi_rank_faults_a_mis_paired_vote_is_detected_on_every_rank() {
    let _watchdog = Watchdog::start(LIMIT);
    let world = ParallelContext::default();
    let vote = ferric_scf::rank_agree::tagged_vote_for_test;
    // Same stage: the plain vote.
    assert!(vote(&world, true, "stage A"));
    // Rank 0 votes false: false on every rank.
    assert!(!vote(&world, world.rank != 0, "stage A"));
    // Rank 0 at another stage than the rest.
    let stage = if world.rank == 0 {
        "stage A"
    } else {
        "stage B"
    };
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let caught = std::panic::catch_unwind(|| vote(&world, true, stage));
    std::panic::set_hook(hook);
    let detected = match &caught {
        Err(p) => p
            .downcast_ref::<String>()
            .is_some_and(|m| m.contains("mis-paired rank collective")),
        Ok(_) => false,
    };
    eprintln!(
        "[tag] rank {}/{}: mis-paired vote detected = {detected}",
        world.rank, world.size
    );
    assert_eq!(detected, world.size > 1, "detection on this rank");
    // The ranks are still in lockstep after it.
    assert!(vote(&world, true, "stage C"));
    // The fallible form (the Python `MpiWorld.barrier` / `all_true`): the
    // same mis-pairing is an error on every rank, not a panic.
    let fallible = world.try_all_true(true, stage);
    eprintln!(
        "[tag] rank {}/{}: fallible mis-paired vote -> {fallible:?}",
        world.rank, world.size
    );
    match fallible {
        Err(e) => assert!(world.size > 1 && e.to_string().contains("mis-paired")),
        Ok(v) => assert!(world.size == 1 && v),
    }
    assert!(world.try_all_true(true, "stage C").unwrap());
}

/// No fault: the same calls succeed on every rank with one result (the
/// bits printed, for a before/after comparison of the agreed code paths).
#[test]
fn mpi_rank_faults_without_a_fault_every_rank_gets_one_result() {
    let _watchdog = Watchdog::start(LIMIT * 4);
    let world = ParallelContext::default();
    let op = Operator::coulomb();
    let (closed, open) = (water(0, 1), water(1, 2));
    let (cp, cb) = setup(&closed, BASIS);
    let (op_, ob) = setup(&open, BASIS);
    let opt = OptimizeConfig {
        max_steps: 2,
        ..OptimizeConfig::default()
    };
    let rhf = solve_rhf(&world, &closed, &cp, op, &cb, &config()).unwrap();
    let uhf = ferric_scf::uhf::solve_uhf(&world, &open, &op_, &ob, &config()).unwrap();
    let rohf = ferric_scf::rohf::solve_rohf(&world, &open, &op_, op, &ob, &config()).unwrap();
    let geo = ferric_scf::optimize::optimize_geometry(&world, &closed, BASIS, op, &config(), &opt)
        .unwrap();
    let h =
        ferric_scf::hessian::rhf_hessian(&world, &closed, &cp, op, &cb, &rhf, &config()).unwrap();
    let (sp, sb) = setup(&closed, "def2-svp");
    let inc = ferric_scf::df_increments::solve_rhf_with_df_increments(
        &world,
        &closed,
        &sp,
        op,
        &sb,
        &config(),
        None,
    )
    .unwrap();
    let (op2, ob2) = setup(&open, "def2-svp");
    let rijk = solve_rhf(&world, &closed, &sp, op, &sb, &ri_jk_config()).unwrap();
    let uhf_rijk = ferric_scf::uhf::solve_uhf(&world, &open, &op2, &ob2, &ri_jk_config()).unwrap();
    let rohf_rijk =
        ferric_scf::rohf::solve_rohf(&world, &open, &op2, op, &ob2, &ri_jk_config()).unwrap();
    let pbe = solve_rhf(
        &world,
        &closed,
        &sp,
        op,
        &sb,
        &ri_jk_config().with_xc("pbe"),
    )
    .unwrap();
    let rsh = ferric_scf::uhf::solve_uhf(&world, &open, &op2, &ob2, &ri_jk_config().with_xc(RSH))
        .unwrap();
    let link = solve_rhf(
        &world,
        &closed,
        &cp,
        op,
        &cb,
        &config().with_k_builder(ferric_scf::options::KBuilderKind::Link),
    )
    .unwrap();
    let values = [
        ("rhf", rhf.energy),
        ("uhf", uhf.energy),
        ("rohf", rohf.energy),
        ("opt", geo.energy),
        // The stepped geometry (the gradients decided it).
        (
            "opt_geom",
            geo.mol
                .atoms
                .iter()
                .map(|a| a.x + 2.0 * a.y + 3.0 * a.zpos)
                .sum::<f64>(),
        ),
        ("hess", h.iter().sum::<f64>()),
        ("dfinc", inc.result.energy),
        ("rijk", rijk.energy),
        ("uhf_rijk", uhf_rijk.energy),
        ("rohf_rijk", rohf_rijk.energy),
        ("pbe_rijk", pbe.energy),
        ("wb97x_uks_rijk", rsh.energy),
        ("link", link.energy),
    ];
    for (name, v) in values {
        let (hi, lo) = world.all_reduce_extremes(v);
        eprintln!(
            "[nofault] rank {}/{} {name} = {v:.15} bits {:016x}",
            world.rank,
            world.size,
            v.to_bits()
        );
        // The SCF-family values are rank 0's (held root state); the
        // Hessian sums each rank's own fitted parts, as mpi_budget_agreement
        // checks it.
        if name == "hess" {
            assert!(
                (hi - lo).abs() <= 1e-10 * hi.abs().max(1.0),
                "{name}: {lo} vs {hi}"
            );
        } else {
            assert_eq!(
                hi.to_bits(),
                lo.to_bits(),
                "{name} differs between the ranks"
            );
        }
    }
}

/// An analytic Hessian's rank-local steps (the skeleton and first-order
/// Fock walks, whose plane charges read this rank's own pool) fail on one
/// rank: the healthy ranks would next wait in the CPHF's J/K collectives.
/// RHF, UHF, ROHF (exact J/K) and the fixed-grid RKS (PBE, exact J).
#[test]
fn mpi_rank_faults_a_hessian_walk_charge_on_one_rank_fails_every_rank() {
    let world = ParallelContext::default();
    let op = Operator::coulomb();
    let (closed, open) = (water(0, 1), water(1, 2));
    let (cp, cb) = setup(&closed, BASIS);
    let (op_, ob) = setup(&open, BASIS);
    let rhf = solve_rhf(&world, &closed, &cp, op, &cb, &config()).unwrap();
    let uhf = ferric_scf::uhf::solve_uhf(&world, &open, &op_, &ob, &config()).unwrap();
    let rohf = ferric_scf::rohf::solve_rohf(&world, &open, &op_, op, &ob, &config()).unwrap();
    let pbe_cfg = config()
        .with_xc("pbe")
        .with_df_j_aux(ferric_scf::options::AuxBasis::Off)
        .with_df_k_aux(ferric_scf::options::AuxBasis::Off);
    let pbe = solve_rhf(&world, &closed, &cp, op, &cb, &pbe_cfg).unwrap();
    use ferric_scf::hessian as h;
    every_rank_fails(&world, stage::WALK_PLANE, || {
        h::rhf_hessian(&world, &closed, &cp, op, &cb, &rhf, &config())
    });
    every_rank_fails(&world, stage::WALK_PLANE, || {
        h::uhf_hessian(&world, &open, &op_, op, &ob, &uhf, &config())
    });
    every_rank_fails(&world, stage::WALK_PLANE, || {
        h::rohf_hessian(&world, &open, &op_, op, &ob, &rohf, &config())
    });
    every_rank_fails(&world, stage::WALK_PLANE, || {
        h::rks_fixed_grid_hessian(&world, &closed, &cp, op, &cb, &pbe, &pbe_cfg)
    });
}

/// The CPHF lockstep block's charge fails on one rank (its width sets how
/// many J/K collectives the CPHF runs), and, with no fault, a rank whose own
/// budget gives a narrower block than the others': every rank must take
/// one width, so the ranks still meet in every block and agree on H.
#[test]
fn mpi_rank_faults_the_cphf_block_on_one_rank_fails_or_agrees_every_rank() {
    let world = ParallelContext::default();
    let op = Operator::coulomb();
    let closed = water(0, 1);
    let (cp, cb) = setup(&closed, BASIS);
    let rhf = solve_rhf(&world, &closed, &cp, op, &cb, &config()).unwrap();
    use ferric_scf::hessian as h;
    every_rank_fails(&world, stage::CPHF_BLOCK, || {
        h::rhf_hessian(&world, &closed, &cp, op, &cb, &rhf, &config())
    });
    let _watchdog = Watchdog::start(LIMIT);
    // Water/STO-3G: 7 basis functions, a 1568-byte block coordinate; a
    // 40 kB three-index budget is a 10 kB band, 6 of the 9 coordinates.
    let mut narrow = config();
    if world.rank + 1 == world.size {
        narrow.three_index_budget_bytes = 40_000;
    }
    let hess = h::rhf_hessian(&world, &closed, &cp, op, &cb, &rhf, &narrow).unwrap();
    // ‖H‖² (the plain sum is ~0 by translational invariance).
    let sum = hess.iter().map(|x| x * x).sum::<f64>();
    let (hi, lo) = world.all_reduce_extremes(sum);
    eprintln!(
        "[cphf-block] rank {}/{}: |H|^2 = {sum:.15} (spread {:.1e})",
        world.rank,
        world.size,
        hi - lo
    );
    assert!((hi - lo).abs() <= 1e-10 * hi.abs().max(1.0), "{lo} vs {hi}");
}

/// Frequencies: the analytic Hessian's RI-K memory probe (this rank's own
/// pool) refuses on one rank, with `hessian = "analytic"` (an error) and
/// `"auto"` (finite differences on every rank, or on none); and a
/// finite-difference displaced gradient fails on one rank before the next
/// displaced SCF.
#[test]
fn mpi_rank_faults_a_frequency_probe_or_gradient_on_one_rank_fails_every_rank() {
    use ferric_scf::frequencies::{FrequencyConfig, HessianMethod};
    let world = ParallelContext::default();
    let op = Operator::coulomb();
    let closed = water(0, 1);
    let freq = |hessian| FrequencyConfig {
        hessian,
        ..FrequencyConfig::default()
    };
    every_rank_fails(&world, stage::RIK_MEMORY_PROBE, || {
        ferric_scf::harmonic_frequencies(
            &world,
            &closed,
            "def2-svp",
            op,
            &ri_jk_config(),
            &freq(HessianMethod::Analytic),
        )
    });
    every_rank_fails(&world, stage::WALK_PLANE, || {
        ferric_scf::harmonic_frequencies(
            &world,
            &closed,
            BASIS,
            op,
            &config(),
            &freq(HessianMethod::FiniteDifference),
        )
    });
}

/// `rhf::build_multi_jk_screened` (the Python `AoIntegrals.jk` stack path)
/// fails computing its Schwarz bounds on one rank, before the build's
/// collectives; then a healthy build matches the one-rank build.
#[test]
fn mpi_rank_faults_multi_jk_schwarz_on_one_rank_fails_every_rank() {
    let world = ParallelContext::default();
    let op = Operator::coulomb();
    let closed = water(0, 1);
    let (cp, cb) = setup(&closed, BASIS);
    let rhf = solve_rhf(&world, &closed, &cp, op, &cb, &config()).unwrap();
    let d = rhf.density_r().clone();
    let build = |ctx: &ParallelContext| {
        ferric_scf::rhf::build_multi_jk_screened(ctx, &cp, op, 1e-12, &[&d], &[&d])
    };
    every_rank_fails(&world, stage::MULTI_JK_SCHWARZ, || build(&world));
    let _watchdog = Watchdog::start(LIMIT);
    let (j, k) = build(&world).unwrap();
    let (j1, k1) = build(&ParallelContext::for_rank(0, 1)).unwrap();
    let diff = |a: &Array2<f64>, b: &Array2<f64>| {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f64::max)
    };
    let (dj, dk) = (diff(&j[0], &j1[0]), diff(&k[0], &k1[0]));
    eprintln!(
        "[multi-jk-schwarz] rank {}/{} |J - J1| {dj:.1e} |K - K1| {dk:.1e}",
        world.rank, world.size
    );
    assert!(dj < 1e-12 && dk < 1e-12, "{dj:e} {dk:e}");
}
