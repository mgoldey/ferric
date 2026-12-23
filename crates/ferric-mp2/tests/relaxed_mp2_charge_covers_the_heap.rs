//! The relaxed RI-MP2 density and the RI-MP2 gradient charge the pool for what
//! they hold, measured on the Rust heap through a counting global allocator,
//! with the storage policy at memory, disk and recompute, at an ample budget
//! and at the least one each runs in.
//!
//! Water/cc-pVTZ (nbas 58, naux 141), all electrons, one worker. The arrays in
//! the charge: B(P|ia) and its density x_ov, V and V^-1/2, the amplitudes,
//! b_full, the MO chunk it is streamed through, the AO source and one worker's
//! blocks.
//!
//! What can go uncharged is [`SLACK`]: small matrices of nbas^2, shell tables,
//! engine buffers. It is less than half of the smallest array in the charge,
//! V^-1/2, so a run that left out any one of them would be over the bound
//! wherever that array is live at the peak.
//!
//! Keep this file to ONE test (see `counting`).

#[path = "../../ferric-cc/tests/counting/mod.rs"]
mod counting;

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mp2::cpks_polar::static_relaxed_density_ao;
use ferric_mp2::gradient::rimp2_gradient_analytical;
use ferric_mp2::rimp2::RiMp2Config;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_tensors::store::StoragePolicy;
use ndarray::Array2;

const AMPLE: usize = 1 << 30;
/// Uncharged small arrays, bytes.
const SLACK: usize = 70_000;

/// The least budget each run is admitted in, bytes: one byte less is refused.
/// Read off this test's own search, which runs when a figure is wrong.
const LEAST: [(StoragePolicy, usize); 3] = [
    (StoragePolicy::Memory, 11_430_104),
    (StoragePolicy::Disk, 3_688_728),
    (StoragePolicy::Recompute, 3_165_336),
];

/// The smallest budget in `lo..=hi` that `runs` accepts, to the byte.
fn search(mut lo: usize, mut hi: usize, runs: impl Fn(usize) -> bool) -> usize {
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if runs(mid) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    hi
}

#[test]
fn the_charge_covers_the_heap_at_the_least_budget_on_every_tier() {
    let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
    let prepared = |name| PreparedBasis::new(&mol, &basis::bundled(name).unwrap()).unwrap();
    let (obs, aux) = (prepared("cc-pvtz"), prepared("cc-pvtz-ri"));
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let ctx = ParallelContext::default();
    let rhf = solve_rhf(&ctx, &mol, &obs, op, &bounds, &RhfConfig::default()).unwrap();
    let cfg = RiMp2Config {
        frozen_core: 0,
        ..Default::default()
    };
    let density = || static_relaxed_density_ao(&ctx, &mol, &obs, &aux, op, &bounds, &rhf, &cfg);
    let gradient = || rimp2_gradient_analytical(&mol, &obs, &aux, op, &bounds, &rhf, &cfg, None);

    let (nmo, naux, nocc) = (obs.nbasis(), aux.nbasis(), 5);
    let nov = nocc * (nmo - nocc);
    let arrays = [
        ("V^-1/2", naux * naux * 8),
        ("B(P|ia)", naux * nov * 8),
        ("t2", nov * nov * 8),
        ("b_full", naux * nmo * nmo * 8),
    ];
    for (name, bytes) in arrays {
        assert!(
            2 * SLACK < bytes,
            "{name} ({bytes} B) could hide in the slack"
        );
    }

    type Run<'a> = &'a (dyn Fn() -> Result<Array2<f64>, FerricError> + Sync);
    let runs: [(&str, Run<'_>); 2] = [("relaxed density", &density), ("gradient", &gradient)];
    for (what, f) in runs {
        let bits = |a: &Array2<f64>| a.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let mut want: Option<Vec<u64>> = None;
        for (policy, floor) in LEAST {
            // charged_run asserts heap <= charge + SLACK on every call, the
            // refused ones too.
            let at = |budget: usize| counting::charged_run(what, policy, budget, SLACK, f);
            let ample = at(AMPLE).0.unwrap();
            let below = at(floor - 1).0;
            let (tight, high) = at(floor);
            if below.is_ok() || tight.is_err() {
                let least = search(1, AMPLE, |b| at(b).0.is_ok());
                panic!("{what} {policy:?}: the least budget is {least} B, not {floor} B");
            }
            assert!(
                high <= floor + SLACK,
                "{what} {policy:?}: {high} B in {floor} B"
            );

            // No tier, panel height or width moves a bit.
            let want = want.get_or_insert_with(|| bits(&ample));
            assert_eq!(&bits(&ample), want, "{what} {policy:?}, ample");
            let tight = bits(&tight.unwrap());
            assert_eq!(&tight, want, "{what} {policy:?}, least budget");
        }
    }
}
