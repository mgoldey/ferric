//! The panel height of the directly solved LinLCCD(hh), closed and open shell:
//! every virtual in one panel where the numeric budget holds it, narrower where
//! it does not, recorded either way; the buffers of both heights are charged;
//! and a height that free memory lowered is recorded as changed.
//!
//! Keep this file to ONE test (see `counting`).

mod counting;

use ferric_cc::linlccd::{linlccd, LadderVariant};
use ferric_cc::linlccd_u::u_linlccd_blocks;
use ferric_cc::CcConfig;
use ferric_core::basis;
use ferric_core::memory::choices::{snapshot, Choice};
use ferric_core::memory::pool::{clear_global, install_resolved_global, reserve_global};
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::uhf::solve_uhf;
use ferric_tensors::store::StoragePolicy::{self, Memory, Recompute};

const SLACK: usize = 1 << 20;

/// `solve(budget)` at an `ample` and a `tight` budget, and at the ample one
/// with only `tight` bytes free. The solve must put `buffers` bytes more on the
/// heap at the ample one.
fn check(
    what: &str,
    site: &str,
    (ample, tight, buffers): (usize, usize, usize),
    solve: impl Fn(usize) -> f64 + Sync,
) {
    let recorded = || -> Choice {
        let mut all = snapshot().into_iter();
        all.find(|c| c.site == site)
            .expect("the height is recorded")
    };
    // First: a height is printed once, by whichever run comes to it.
    install_resolved_global(Some(ample));
    let held = reserve_global("held elsewhere", ample - tight).unwrap();
    let (e_live, live) = (solve(ample), recorded());
    drop(held);
    clear_global();
    let run = |policy: StoragePolicy, budget: usize| {
        let ((e, c), heap) =
            counting::charged_run(what, policy, budget, SLACK, || (solve(budget), recorded()));
        eprintln!("{what}: E = {e:.15}, {}", c.describe());
        (e, c, heap)
    };
    let (e, c, wide) = run(Recompute, ample);
    assert!(c.narrowed.is_none() && c.changed.is_none(), "{c:?}");
    let (e_held, ..) = run(Memory, ample);
    assert_eq!(
        e.to_bits(),
        e_held.to_bits(),
        "{what}: the tier moved a bit"
    );
    let (e_low, low, narrow) = run(Recompute, tight);
    assert!(low.narrowed.is_some() && low.changed.is_none(), "{low:?}");
    assert!((e - e_low).abs() < 1e-13, "{what}: {e} against {e_low}");
    assert!(
        wide > narrow + buffers,
        "{what}: {wide} B in one panel, {narrow} B in narrow ones"
    );

    // The pool is the budget: what the run holds beside the solve repeats.
    assert!(
        live.narrowed.is_some() && live.changed.is_none(),
        "{live:?}"
    );
    assert_eq!(
        live.chosen, low.chosen,
        "as many virtuals as the free bytes hold"
    );
    assert!((e - e_live).abs() < 1e-13, "{what}: {e} against {e_live}");
}

#[test]
fn panels_are_whole_where_they_fit_and_charged() {
    let op = Operator::coulomb();
    let ctx = ParallelContext::default();
    let prep = |mol: &Molecule, name: &str| {
        PreparedBasis::new(mol, &basis::bundled(name).unwrap()).unwrap()
    };
    let cfg = |frozen_core: usize, budget: usize| CcConfig {
        frozen_core,
        memory_budget_bytes: Some(budget),
        ..Default::default()
    };

    // 21 occupied, 93 virtual: 31 MB of amplitudes, twice that in one panel.
    let mol = Molecule::load_xyz("../../testdata/molecules/benzene.xyz").unwrap();
    let (obs, aux) = (prep(&mol, "cc-pvdz"), prep(&mol, "cc-pvdz-ri"));
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let rhf = solve_rhf(&ctx, &mol, &obs, op, &bounds, &RhfConfig::default()).unwrap();
    let sizes = (160_000_000, 60_000_000, 30_000_000);
    check("LinLCCD(hh)", "linlccd-virtual-panels", sizes, |b| {
        linlccd(&mol, &obs, &aux, op, &rhf, &cfg(0, b), LadderVariant::Hh)
            .unwrap()
            .correlation_energy
    });

    // 5 MB of amplitudes, 7 MB of buffers in one panel.
    let xyz = "3\nNO2\nN 0 0 0\nO 0 1.0989 0.4653\nO 0 -1.0989 0.4653\n";
    let mol = Molecule::parse_xyz(xyz, 0, 2).unwrap();
    let (obs, aux) = (prep(&mol, "cc-pvtz"), prep(&mol, "cc-pvtz-rifit"));
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let scf = RhfConfig::default().with_max_iter(300);
    let uhf = solve_uhf(&ctx, &mol, &obs, &bounds, &scf).unwrap();
    let sizes = (60_000_000, 10_000_000, 3_000_000);
    check("U-LinLCCD(hh)", "u-linlccd-ab-virtual-panels", sizes, |b| {
        u_linlccd_blocks(&mol, &obs, &aux, op, &uhf, &cfg(3, b), LadderVariant::Hh)
            .unwrap()
            .correlation_energy
    });
}
