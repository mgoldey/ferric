//! What the local dRPA holds against what its solve is charged for
//! (`riccati_solve_bytes`), at ε = 0 and under a smooth cutoff, with and without
//! DIIS.
//!
//! Keep this file to ONE test: the counting allocator sees every thread.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mp2::cutoff::{Cutoff, SWITCH_RATIO_DEFAULT};
use ferric_mp2::drpa_amplitude::{
    amplitude_drpa_on_basis, riccati_solve_bytes, AmplitudeDrpaConfig,
};
use ferric_mp2::lmp2_amplitude::{
    assemble_basis, assemble_ragged_direct_aux, build_vvhv, AmplitudeLmp2Config,
};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_testkit::heap::{peak_of, Counting};

#[global_allocator]
static HEAP: Counting = Counting;

#[test]
fn the_solve_holds_what_it_is_charged_for() {
    let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
    let obs_bs = basis::bundled("cc-pvdz").unwrap();
    let obs = PreparedBasis::new(&mol, &obs_bs).unwrap();
    let aux = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let ctx = ParallelContext::default();
    let rhf = solve_rhf(&ctx, &mol, &obs, op, &bounds, &RhfConfig::default()).unwrap();
    let vvhv = build_vvhv(&mol, &obs, &obs_bs, &rhf).unwrap();
    let lcfg = AmplitudeLmp2Config::default();
    let lb = assemble_basis(&mol, &obs, &aux, op, &rhf, &lcfg, &vvhv).unwrap();
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    for (eps, diis) in [(0.0, None), (0.0, Some(8)), (1e-2, None), (1e-2, Some(8))] {
        let cfg = AmplitudeDrpaConfig {
            eps,
            diis,
            eps_rtol_factor: Some(0.003),
            ..AmplitudeDrpaConfig::default()
        };
        let cut = Cutoff {
            eps,
            ratio: SWITCH_RATIO_DEFAULT,
        };
        let screen = cfg.fock_screen;
        let (rg, ..) =
            assemble_ragged_direct_aux(&mol, &aux, op, &lb, cut, 2.0, None, None, None, screen)
                .unwrap();
        let blocks = rg.ordered_blocks(|pb| &pb.j_blk);
        let set: usize = blocks.iter().map(|b| 8 * b.len()).sum();
        // the level shifts are in both
        let counted = rg.heap_bytes() - rg.shift_bytes() + riccati_solve_bytes(&rg, diis);
        drop((rg, blocks));
        let sys = (&mol, &obs, &aux);
        let run = || amplitude_drpa_on_basis(sys, op, &rhf, &cfg, &lb, false).unwrap();
        let (peak, _) = one.install(|| peak_of(run));
        eprintln!("eps {eps:.0e} diis {diis:?}: held {peak} B, counted {counted} B, set {set} B");
        assert!(peak <= counted, "{peak} B over {counted} B");
        assert!(peak + 2 * set > counted, "the count is not tight");
    }
}
