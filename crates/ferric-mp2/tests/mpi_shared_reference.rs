//! The reference SCF of the distributed correlated stages is solved ONCE for
//! the job, collectively, and handed to them bit-identical on every rank.
//!
//! `solve_rhf(&ctx, ..)` with the world context stripes the direct J/K shell
//! pairs over the ranks (`ParallelContext::stripe` in `ferric_scf::rhf`), so
//! the Fock builds are distributed rather than repeated per rank;
//! `ferric_mp2::mpi_rimp2::share_reference` then copies rank 0's orbitals,
//! orbital energies, densities and Fock matrices to every rank. This file
//! checks, at any rank count:
//!   * the shared reference is bit-identical on every rank (min == max of a
//!     checksum of C, of eps, and the energy);
//!   * it equals the single-process (np = 1) solve to the SCF's own
//!     guarantee: the energy within 1e-9 Eh (the ranks only re-associate the
//!     J/K sums, so both runs converge to the same fixed point to within
//!     `density_conv`, and the energy error is second order in that);
//!   * the Fock builds ran distributed: each rank evaluated a strict share
//!     of the integral quartets, and the shares sum to about one serial
//!     solve (not `size` of them).
//!
//! ```text
//! OPENBLAS_NUM_THREADS=1 cargo test -p ferric-mp2 --features mpi \
//!     --test mpi_shared_reference --no-run
//! mpirun -np 2 <bin> --nocapture --test-threads=1
//! ```

#![cfg(feature = "mpi")]

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mp2::mpi_rimp2::share_reference;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;

/// A weighted checksum, so a permutation of the values changes it too.
fn checksum<'a>(xs: impl Iterator<Item = &'a f64>) -> f64 {
    xs.enumerate()
        .map(|(k, x)| x * (1.0 + 1e-3 * k as f64))
        .sum()
}

#[test]
fn mpi_shared_reference_is_one_distributed_solve_water() {
    let ctx = ParallelContext::default();
    let mol = Molecule::parse_xyz(
        "3\nH2O\nO 0.000000 0.000000 0.117790\nH 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161\n",
        0,
        1,
    )
    .unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let cfg = RhfConfig::default();

    // np = 1 anchor, in this process (no MPI world).
    let serial = solve_rhf(
        &ParallelContext::for_rank(0, 1),
        &mol,
        &obs,
        op,
        &bounds,
        &cfg,
    )
    .unwrap();
    // The job's one collective solve, then the shared copy.
    let dist = solve_rhf(&ctx, &mol, &obs, op, &bounds, &cfg).unwrap();
    let shared = share_reference(&ctx, &dist);
    assert!(serial.converged && shared.converged);

    for (what, v) in [
        ("C", checksum(shared.mos_alpha.iter())),
        ("eps", checksum(shared.eps_alpha.iter())),
        ("D", checksum(shared.density_total.iter())),
        ("E", shared.energy),
    ] {
        let (hi, lo) = ctx.all_reduce_extremes(v);
        assert_eq!(
            hi.to_bits(),
            lo.to_bits(),
            "shared reference {what} differs across ranks: {hi:e} vs {lo:e}"
        );
    }
    let de = (shared.energy - serial.energy).abs();
    let mut q = [dist.computed_quartets as f64];
    ctx.all_reduce_sum(&mut q);
    eprintln!(
        "[ref] rank {}/{}: E shared {:.12} np1 {:.12} |dE| {de:.2e}  iters {} / {}  \
         quartets this rank {} summed {} serial {}",
        ctx.rank,
        ctx.size,
        shared.energy,
        serial.energy,
        dist.iterations,
        serial.iterations,
        dist.computed_quartets,
        q[0],
        serial.computed_quartets,
    );
    assert!(de <= 1e-9, "shared reference vs np=1: |dE| = {de:.3e}");
    if ctx.reduces() {
        // A per-rank solve would evaluate every quartet on every rank.
        let per_iter = serial.computed_quartets as f64 / serial.iterations.max(1) as f64;
        assert!(
            (dist.computed_quartets as f64) < 0.8 * serial.computed_quartets as f64,
            "rank {}: {} quartets, serial {}: the Fock builds were not striped",
            ctx.rank,
            dist.computed_quartets,
            serial.computed_quartets
        );
        let iters = dist.iterations.max(serial.iterations) as f64;
        assert!(
            q[0] <= per_iter * (iters + 1.0) * 1.05,
            "summed quartets {} exceed one serial solve ({} per iteration)",
            q[0],
            per_iter
        );
    }
}
