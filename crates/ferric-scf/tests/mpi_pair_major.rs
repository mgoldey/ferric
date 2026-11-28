//! The pair-major RI-JK tensor (`ferric_scf::df_pair`) on several MPI ranks.
//!
//! Launch under `mpirun` at np = 1, 2, 3 (the CI `mpi` job does):
//!   OPENBLAS_NUM_THREADS=1 cargo test -p ferric-scf --features mpi \
//!       --test mpi_pair_major --no-run
//!   mpirun -np 2 <path-to-test-binary> --nocapture --test-threads=1
//!
//! Every test compares the world run against a SINGLE-PROCESS reference
//! computed in the same process (a one-rank context, no collectives), so a
//! multi-rank run is checked against the one-rank answer and not only against
//! its sibling ranks (which a uniformly wrong result also satisfies).
//!
//! Without `--features mpi` (or at np 1) the world is one rank and every
//! comparison is exact by construction.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::df_pair::{pair_major_count_for_test, pair_major_rotated_count_for_test};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;

const AUX: &str = "def2-universal-jkfit";
const WATER: &str = "3\nH2O\nO 0 0 0\nH 0 0.7572 0.5868\nH 0 -0.7572 0.5868\n";

/// `(max, min)` of `v` over the ranks (both `v` on one rank).
fn extremes(ctx: &ParallelContext, v: f64) -> (f64, f64) {
    ctx.all_reduce_extremes(v)
}

/// A converged RI-JK RHF energy at the DEFAULT RI-J precision (unset key:
/// f32 for an energy task, which only the aux-major route honours), and how
/// many set-ups on this thread took the pair route, how many of them on
/// rotated shells.
fn ri_jk_rhf(ctx: &ParallelContext, mol: &Molecule, obs: &PreparedBasis) -> (f64, usize, usize) {
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, obs).unwrap();
    let cfg = RhfConfig::default()
        .with_df_j_aux(AUX)
        .with_df_k_aux(AUX)
        .with_density_conv(1e-9)
        .with_max_iter(100);
    let (taken0, rot0) = (
        pair_major_count_for_test(),
        pair_major_rotated_count_for_test(),
    );
    let res = solve_rhf(ctx, mol, obs, op, &bounds, &cfg).unwrap();
    assert!(res.converged, "the RI-JK RHF did not converge");
    (
        res.energy,
        pair_major_count_for_test() - taken0,
        pair_major_rotated_count_for_test() - rot0,
    )
}

/// The Part-1 regression of the MPI pair-major work: an RI-JK RHF at default
/// settings gave a different energy on 2+ ranks than on one (water/cc-pVDZ:
/// 6.3e-7 Ha, C12H26/cc-pVDZ 2.3e-6 Ha), because one rank took the pair-major
/// route (f64 RI-J whatever was asked) and several the aux-major one, which
/// honours the default f32 RI-J request. The route, and with it the RI-J
/// precision, must not depend on the rank count.
///
/// Asserts, for water on a segmented basis (def2-SVP) and a generally
/// contracted one with the contraction rotation on (cc-pVDZ, the unset
/// `gc_rotation` = auto): the world energy equals the one-rank energy to
/// 1e-10 Ha (the two differ only in how the bands' partial J and K are summed,
/// ~1e-14 Ha measured), every rank agrees to the bit, and every rank took
/// the pair route (on rotated shells for cc-pVDZ).
#[test]
fn mpi_pair_major_rhf_energy_matches_one_rank() {
    let world = ParallelContext::default();
    let one = ParallelContext::for_rank(0, 1);
    let mol = Molecule::parse_xyz(WATER, 0, 1).unwrap();
    for (name, rotated) in [("def2-svp", false), ("cc-pvdz", true)] {
        let obs = PreparedBasis::new(&mol, &basis::bundled(name).unwrap()).unwrap();
        let (e_one, taken_one, _) = ri_jk_rhf(&one, &mol, &obs);
        let (e_world, taken, rot) = ri_jk_rhf(&world, &mol, &obs);
        let (hi, lo) = extremes(&world, e_world);
        let (t_hi, t_lo) = extremes(&world, taken as f64);
        let (_, r_lo) = extremes(&world, rot as f64);
        eprintln!(
            "[{name}] rank {}/{}: E(world) = {e_world:.15} E(1 rank) = {e_one:.15} \
             diff {:.3e} pair set-ups {taken} (rotated {rot})",
            world.rank,
            world.size,
            e_world - e_one
        );
        assert!(
            taken_one >= 1,
            "{name}: the one-rank run did not take the pair route"
        );
        assert!(
            t_lo >= 1.0,
            "{name}: some rank did not take the pair route (min {t_lo}, max {t_hi} set-ups)"
        );
        if rotated {
            assert!(
                r_lo >= 1.0,
                "{name}: some rank's pair tensor was not on rotated shells"
            );
        }
        assert!(
            hi == lo,
            "{name}: the ranks disagree ({lo:.15} .. {hi:.15})"
        );
        assert!(
            (e_world - e_one).abs() <= 1e-10,
            "{name}: {} ranks give {e_world:.15}, one rank {e_one:.15} ({:.3e} Ha)",
            world.size,
            e_world - e_one
        );
    }
}
