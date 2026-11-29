//! Loops whose every iteration runs collectives keep the ranks in lockstep
//! when one rank's own arithmetic differs: each takes rank 0's state where
//! its control reads it (`hold_root_state`).
//!
//! Launch under `mpirun` at np = 1, 2, 3 (the CI `mpi` job does):
//!   OPENBLAS_NUM_THREADS=1 cargo test -p ferric-scf --features mpi \
//!       --test mpi_loop_lockstep --no-run
//!   mpirun -np 2 <path-to-test-binary> --nocapture --test-threads=1
//!
//! Each test makes rank `size − 1` compute differently on purpose (a
//! rank-different setting or correction; at np 1 there is no other rank and
//! nothing is perturbed), then asserts every rank reports the same iteration
//! counts and the same result to the bit, and that the result is the
//! unperturbed one-rank result to 1e-10 Ha. A watchdog fails a run whose
//! ranks split into collectives only some entered.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::df_increments::solve_rhf_with_df_increments;
use ferric_scf::optimize::{optimize_geometry, optimize_geometry_with_correction, OptimizeConfig};
use ferric_scf::rhf::RhfConfig;
use ferric_scf::screening::SchwarzBounds;
use ndarray::Array2;

#[path = "common/watchdog.rs"]
mod watchdog;
use watchdog::Watchdog;

const WATER: &str = "3\nH2O\nO 0 0 0\nH 0 0.7572 0.5868\nH 0 -0.7572 0.5868\n";

/// `(max, min)` of `v` over the ranks.
fn extremes(ctx: &ParallelContext, v: f64) -> (f64, f64) {
    ctx.all_reduce_extremes(v)
}

/// Is this the rank the tests perturb (the last of several)?
fn perturbed(world: &ParallelContext) -> bool {
    world.size > 1 && world.rank + 1 == world.size
}

/// DF increments (`solve_rhf_with_df_increments`): its DF-corrected inner
/// loop and its exact cleanup loop build J/K over the ranks every
/// iteration. With rank `size − 1` on a shorter DIIS history (3 instead of
/// the default 8) its inner iterates differ from the others'; before, its
/// gate then fired at another iteration (or never), and the ranks' J/K
/// reductions paired different iterations. Asserts: every rank reports the
/// same inner, cleanup and exact-build counts and the same energy to the
/// bit, the energy is the one-rank (default DIIS) energy to 1e-10 Ha.
#[test]
fn mpi_loop_lockstep_df_increments() {
    let _watchdog = Watchdog::start(std::time::Duration::from_secs(300));
    let world = ParallelContext::default();
    let one = ParallelContext::for_rank(0, 1);
    let mol = Molecule::parse_xyz(WATER, 0, 1).unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("def2-svp").unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let base = RhfConfig::default()
        .with_energy_conv(1e-10)
        .with_density_conv(1e-9);
    let r1 = solve_rhf_with_df_increments(&one, &mol, &obs, op, &bounds, &base, None).unwrap();
    let mut mine = base.clone();
    if perturbed(&world) {
        mine.diis_size = 3;
    }
    let rw = solve_rhf_with_df_increments(&world, &mol, &obs, op, &bounds, &mine, None).unwrap();
    let counts = [
        rw.inner_iterations as f64,
        rw.exact_cleanup_iterations as f64,
        rw.exact_builds as f64,
        rw.result.energy,
    ];
    eprintln!(
        "[df increments] rank {}/{}: diis {}, inner {}, cleanup {}, exact builds {}, \
         E(world) = {:.15} E(1 rank) = {:.15} diff {:.3e}",
        world.rank,
        world.size,
        mine.diis_size,
        rw.inner_iterations,
        rw.exact_cleanup_iterations,
        rw.exact_builds,
        rw.result.energy,
        r1.result.energy,
        rw.result.energy - r1.result.energy
    );
    for (what, v) in [
        "inner iterations",
        "cleanup iterations",
        "exact builds",
        "energy",
    ]
    .iter()
    .zip(counts)
    {
        let (hi, lo) = extremes(&world, v);
        assert!(hi == lo, "{what} differ over the ranks ({lo} .. {hi})");
    }
    assert!(rw.result.converged, "the exact stage did not converge");
    assert!(
        (rw.result.energy - r1.result.energy).abs() <= 1e-10,
        "{} ranks give {:.15}, one rank {:.15}",
        world.size,
        rw.result.energy,
        r1.result.energy
    );
}

/// Geometry optimisation: every step's SCF builds J/K over the ranks, at
/// the geometry the previous step's gradient chose. Rank `size − 1`'s
/// gradient is perturbed (an additive correction of 1e-4 Eh/Bohr on one
/// component, zero on the others; the CLI's corrections, D3 or MBD, also run
/// on each rank alone); before, that rank walked its own path and the
/// ranks' J/K reductions summed partials of different geometries. Asserts:
/// every rank reports the same step count, energy and final geometry to the
/// bit, and the energy is the uncorrected one-rank optimum's to 1e-10 Ha.
#[test]
fn mpi_loop_lockstep_geometry_optimisation() {
    let _watchdog = Watchdog::start(std::time::Duration::from_secs(300));
    let world = ParallelContext::default();
    let one = ParallelContext::for_rank(0, 1);
    let mol = Molecule::parse_xyz(WATER, 0, 1).unwrap();
    let op = Operator::coulomb();
    let scf = RhfConfig::default()
        .with_energy_conv(1e-10)
        .with_density_conv(1e-9);
    let opt = OptimizeConfig::default();
    let r1 = optimize_geometry(&one, &mol, "sto-3g", op, &scf, &opt).unwrap();
    let nudge = perturbed(&world);
    let rw = optimize_geometry_with_correction(&world, &mol, "sto-3g", op, &scf, &opt, |m| {
        let mut g = Array2::<f64>::zeros((m.atoms.len(), 3));
        if nudge {
            g[(0, 0)] = 1e-4;
        }
        Ok((0.0, Some(g)))
    })
    .unwrap();
    let coords: f64 = rw
        .mol
        .atoms
        .iter()
        .enumerate()
        .map(|(i, a)| (i + 1) as f64 * (a.x + 3.0 * a.y + 7.0 * a.zpos))
        .sum();
    eprintln!(
        "[optimise] rank {}/{}: nudged {nudge}, {} steps, converged {}, \
         E(world) = {:.15} E(1 rank) = {:.15} diff {:.3e}",
        world.rank,
        world.size,
        rw.steps,
        rw.converged,
        rw.energy,
        r1.energy,
        rw.energy - r1.energy
    );
    for (what, v) in [
        ("steps", rw.steps as f64),
        ("energy", rw.energy),
        ("geometry", coords),
    ] {
        let (hi, lo) = extremes(&world, v);
        assert!(hi == lo, "{what} differ over the ranks ({lo} .. {hi})");
    }
    assert!(
        rw.converged && r1.converged,
        "an optimisation did not converge"
    );
    assert!(
        (rw.energy - r1.energy).abs() <= 1e-10,
        "{} ranks give {:.15}, one rank {:.15}",
        world.size,
        rw.energy,
        r1.energy
    );
}
