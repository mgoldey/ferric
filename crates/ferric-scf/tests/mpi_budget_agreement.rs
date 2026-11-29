//! An unset memory budget agreed by the ranks of an MPI world
//! (`ferric_core::memory::agree_unset_budget`, which the CLI runs right
//! after MPI comes up), on ranks that see different free memory.
//!
//! Launch under `mpirun` at np = 1, 2, 3 (the CI `mpi` job does):
//!   OPENBLAS_NUM_THREADS=1 cargo test -p ferric-scf --features mpi \
//!       --test mpi_budget_agreement --no-run
//!   mpirun -np 2 <path-to-test-binary> --nocapture --test-threads=1
//!
//! The agreement is set once per process, so this binary holds one test.

use ferric_core::basis;
use ferric_core::memory::{agree_unset_budget, node_sharers, override_available_ram_for_test};
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_integrals::three_index_source::{F32Declined, F32Rounding, ThreeIndexSource};
use ferric_scf::df_j::{DfJ, RiJPrecision};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;

#[path = "common/watchdog.rs"]
mod watchdog;
use watchdog::Watchdog;

const AUX: &str = "def2-universal-jkfit";
const WATER: &str = "3\nH2O\nO 0 0 0\nH 0 0.7572 0.5868\nH 0 -0.7572 0.5868\n";

fn precision_code(p: RiJPrecision) -> f64 {
    match p {
        RiJPrecision::F32 => 32.0,
        _ => 64.0,
    }
}

/// The f32 RI-J need (tensor plus build block) of the aux rows `band`,
/// unscreened, as the budget test reads it: from its decline at a 1-byte
/// budget.
fn f32_need(obs: &PreparedBasis, dfbs: &PreparedBasis, band: (usize, usize)) -> usize {
    let op = Operator::coulomb();
    match ThreeIndexSource::build_ri_j_f32(op, obs, dfbs, 1, band, None, F32Rounding::Nearest) {
        Ok(Err(F32Declined::DoesNotFit { need, .. })) => need,
        Ok(Err(other)) => panic!("the 1-byte f32 build declined for another reason: {other}"),
        Ok(Ok(_)) => panic!("a 1-byte budget held an f32 tensor"),
        Err(e) => panic!("the f32 build failed: {e}"),
    }
}

/// Ranks that see different free memory (rank `size − 1` sees enough for
/// its f32 RI-J band but one word too little for the whole f32 tensor; the
/// others the machine's) agree on one unset budget, the smallest, so every per-rank
/// budget decision after the SCF is one decision: the analytic Hessian's
/// CPHF RI-J (`DfJ::new_with_precision` on the SCF's budget, which has no
/// vote of its own) is stored at one precision on every rank.
///
/// Before the agreement each rank resolved the unset budget from its own
/// free memory: the SCF's banded f32 RI-J fitted every rank (the route said
/// f32; np 3, measured), and the CPHF's whole tensor fitted the others but
/// not the short rank, which kept f64 alone, so the ranks' CPHF J differed.
///
/// Asserts every rank resolved the same SCF budget, the SCF stored RI-J at
/// one precision, the f32 CPHF builder's precision is one on every rank and
/// at np > 1 f64 (the short rank's budget is the agreed one; the ample
/// ranks' own budgets hold f32, so the input is not vacuous: before, they
/// stored f32 and the short rank f64), and the ranks' Hessians agree to
/// 1e-10. At np 1 there is nothing to agree (`agree_unset_budget` returns
/// `None`).
#[test]
fn mpi_budget_agreement_the_hessian_ri_j_precision_is_one_choice_on_every_rank() {
    let _watchdog = Watchdog::start(std::time::Duration::from_secs(600));
    let world = ParallelContext::default();
    let mol = Molecule::parse_xyz(WATER, 0, 1).unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("def2-svp").unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled(AUX).unwrap()).unwrap();
    let naux = dfbs.nbasis();
    let full = f32_need(&obs, &dfbs, (0, naux));
    let band = f32_need(&obs, &dfbs, world.aux_band(naux));
    // One word short of the whole tensor's need: the CPHF's whole f32 tensor
    // does not fit, the SCF's band (beside its share of DF-K) does.
    let short_budget = full - 8;
    let short = world.rank + 1 == world.size;
    // The unset budget is 0.8 × this rank's share of the available RAM.
    let sharers = node_sharers().max(1);
    if short {
        override_available_ram_for_test(Some(sharers * (short_budget / 4 * 5 + 1)));
    }
    let agreed = agree_unset_budget(&world);

    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let cfg = RhfConfig::default()
        .with_df_j_aux(AUX)
        .with_df_k_aux(AUX)
        .with_density_conv(1e-9)
        .with_max_iter(100)
        .with_ri_j_precision(RiJPrecision::F32);
    let res = solve_rhf(&world, &mol, &obs, op, &bounds, &cfg).unwrap();
    assert!(res.converged, "the RI-JK RHF did not converge");
    let route = res.df_jk.clone().expect("RI-JK was density-fitted");
    let scf = route.ri_j_precision;
    // The Hessian's CPHF RI-J, as `hessian::df_j_builder` makes it after an
    // SCF that stored f32 (its request: the SCF's own f32 choice also reads
    // the DF-K route it is stored beside, not this budget alone).
    let cphf =
        DfJ::new_with_precision(route.op, &obs, &dfbs, route.budget_bytes, RiJPrecision::F32)
            .unwrap()
            .precision();
    let h = ferric_scf::hessian::rhf_hessian(&world, &mol, &obs, op, &bounds, &res, &cfg).unwrap();
    override_available_ram_for_test(None);

    let (b_hi, b_lo) = world.all_reduce_extremes(route.budget_bytes as f64);
    let (s_hi, s_lo) = world.all_reduce_extremes(precision_code(scf));
    assert_eq!(s_hi, s_lo, "the SCF stored RI-J at two precisions");
    let (c_hi, c_lo) = world.all_reduce_extremes(precision_code(cphf));
    let sum: f64 = h.iter().sum();
    let (h_hi, h_lo) = world.all_reduce_extremes(sum);
    eprintln!(
        "[budget] rank {}/{}: {}, agreed {:?}; SCF budget {} bytes (f32 band need {band}, \
         whole {full}, short {short_budget}), SCF RI-J {scf:?}, CPHF RI-J {cphf:?}, \
         sum(H) = {sum:.12}",
        world.rank,
        world.size,
        if short { "short" } else { "ample" },
        agreed,
        route.budget_bytes,
    );
    assert_eq!(b_hi, b_lo, "the ranks resolved different SCF budgets");
    assert_eq!(
        c_hi, c_lo,
        "the CPHF RI-J is f32 on some ranks and f64 on others"
    );
    if world.size > 1 {
        assert!(agreed.is_some(), "a multi-rank world agreed nothing");
        assert_eq!(c_hi, 64.0, "the CPHF RI-J is not the short rank's f64");
    }
    assert!(
        (h_hi - h_lo).abs() <= 1e-10 * h_hi.abs().max(1.0),
        "the ranks' Hessians differ: {h_lo} vs {h_hi}"
    );
}
