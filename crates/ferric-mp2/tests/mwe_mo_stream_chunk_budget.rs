//! MWE: the MO-stream chunk is one fixed width, whatever the budget.
//!
//! The dressing step accumulates each chunk of aux rows into the same output
//! (`β = 1`), so the chunk is the k-blocking of that sum and a width that
//! followed the budget made two runs of one system at different `budget_gb`
//! differ in the last digits. The chunk is now `MO_STREAM_CHUNK`, and its
//! transient is bounded by the output it fills.

use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mo::mo_rows::{mo_stream_scratch_bytes, MO_STREAM_CHUNK};
use ferric_mp2::rimp2::{ri_mp2, RiMp2Config};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_testkit::pool::CleanSlot;

/// The chunk is a multiple of the auxiliary grid, so a chunk of a triangular
/// metric factor starts on a block of output rows.
#[test]
fn the_chunk_is_on_the_auxiliary_grid() {
    assert_eq!(MO_STREAM_CHUNK % ferric_tensors::grid::AUX_BLOCK, 0);
}

/// The chunk's transient is positive and never more than the output.
#[test]
fn the_transient_is_bounded_by_the_output() {
    let width = 150 * 650;
    for naux in [1, 84, 255, 256, 257, 5000] {
        let held = mo_stream_scratch_bytes(naux, width);
        assert!(held > 0 && held <= naux * width * 8, "naux {naux}");
        assert!(held <= MO_STREAM_CHUNK * width * 8, "naux {naux}");
    }
}

/// Water/cc-pVDZ (`B(P|ia)` 64 kB, one pair-loop worker 14 kB): the same
/// energy bits at 1 GB, at 1 MB (where the chunk used to narrow) and at 60 kB
/// (occupied panels).
#[test]
fn the_budget_does_not_move_the_water_energy() {
    let _slot = CleanSlot::acquire();
    let mol = Molecule::parse_xyz(
        "3\nH2O\nO 0 0 0.117790\nH 0 0.755453 -0.471161\nH 0 -0.755453 -0.471161\n",
        0,
        1,
    )
    .unwrap();
    let basis = |name: &str| ferric_core::basis::bundled(name).unwrap();
    let obs = PreparedBasis::new(&mol, &basis("cc-pvdz")).unwrap();
    let aux = PreparedBasis::new(&mol, &basis("cc-pvdz-ri")).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let ctx = ParallelContext::default();
    let rhf = solve_rhf(&ctx, &mol, &obs, op, &bounds, &RhfConfig::default()).unwrap();
    let at = |bytes: usize| {
        let config = RiMp2Config::default().with_memory_budget_bytes(bytes);
        ri_mp2(&mol, &obs, &aux, op, &rhf, &config)
            .unwrap()
            .mp2_corr
    };
    let ample = at(1 << 30);
    assert!(ample < -0.1, "{ample}");
    for bytes in [1 << 20, 60_000] {
        let e = at(bytes);
        assert_eq!(
            e.to_bits(),
            ample.to_bits(),
            "{bytes} bytes: {e} vs {ample}"
        );
    }
}
