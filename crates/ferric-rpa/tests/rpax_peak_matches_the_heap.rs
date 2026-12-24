//! What the dense exchange-kernel ring solves hold on the heap, against what
//! they charge: `RingProblem::rpax` and every variant of `energies_within`, on
//! a closed shell without zero modes (water) and on OH, whose
//! spin-conserving channel has a zero mode in one matrix and whose spin-flip
//! channel, the wider one, has it in both.
//!
//! In its own binary: it counts the heap.

use std::path::Path;

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_rpa::exchange_variants::{build_ring_problem, RingProblem};
use ferric_rpa::{RingIntegrals, RpaVariant};
use ferric_scf::rhf::RhfConfig;
use ferric_scf::PreparedSystem;
use ferric_testkit::heap::{peak_of, Counting};

#[global_allocator]
static HEAP: Counting = Counting;

fn problem(xyz: &str, mult: usize) -> RingProblem {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/molecules")
        .join(xyz);
    let mol = Molecule::load_xyz_with_charge(path.to_str().unwrap(), 0, mult).unwrap();
    let sys = PreparedSystem::new(mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
    let cfg = RhfConfig::default()
        .with_max_iter(200)
        .with_density_conv(1e-9);
    let scf = if mult == 1 {
        sys.solve_rhf(&cfg).unwrap()
    } else {
        sys.solve_uhf(&cfg).unwrap()
    };
    let aux = sys
        .prepare_aux(&basis::bundled("cc-pvdz-ri").unwrap())
        .unwrap();
    let ints = RingIntegrals::Ri(aux.basis());
    build_ring_problem(sys.mol(), sys.basis(), ints, sys.op(), &scf, 0, None).unwrap()
}

/// The smallest budget (bytes) `run` accepts, by bisection between 1 and `hi`
/// (0 asks for the automatic budget).
fn least_budget(hi: usize, run: impl Fn(usize) -> bool) -> usize {
    let (mut no, mut yes) = (1, hi);
    assert!(run(yes) && !run(no));
    while yes - no > 1 {
        let mid = no + (yes - no) / 2;
        if run(mid) {
            yes = mid;
        } else {
            no = mid;
        }
    }
    yes
}

/// The least budget of each run covers the ring blocks the problem already
/// holds and the heap peak of the run, with less than half a matrix to spare.
///
/// FAILS if a solve keeps a matrix it has used up, or if its charge falls behind
/// (both were so: 19 to 20 matrices held, 22 for all variants, 10 charged).
#[test]
fn the_ring_solves_hold_no_more_than_their_charge() {
    for (xyz, mult) in [("water.xyz", 1), ("oh.xyz", 2)] {
        let p = problem(xyz, mult);
        let r = p.rpax(None).unwrap();
        let dims: Vec<usize> = r.channels.iter().map(|c| c.stability.dim).collect();
        let (n, m) = (dims[0], dims[1]);
        let pairs: Vec<usize> = r
            .channels
            .iter()
            .map(|c| c.stability.paired_zero_modes)
            .collect();
        // Closed shell: no zero modes. OH: the flip channel has the spin rotation.
        assert_eq!(pairs, if mult == 1 { [0, 0] } else { [0, 1] }, "{xyz}");
        let held = (3 * n * n + 2 * m * m + n + m) * 8;
        let square = n * n * 8;
        let check = |name: &str, most: f64, run: &dyn Fn(Option<usize>) -> bool| {
            let (peak, ok) = peak_of(|| run(None));
            assert!(ok, "{xyz} {name}");
            let least = least_budget(64 * square, |b| run(Some(b)));
            let (peak, charged) = (
                peak as f64 / square as f64,
                (least - held) as f64 / square as f64,
            );
            println!("{xyz} n {n} {name}: held {peak:.3}, charged {charged:.3} matrices");
            assert!(
                peak <= charged && charged - peak < 0.5,
                "{xyz} {name}: the solve holds {peak:.3} matrices of {n}x{n} and charges {charged:.3}"
            );
            assert!(
                charged < most,
                "{xyz} {name}: {charged:.3} matrices charged"
            );
        };
        check("rpax", 8.5, &|b| p.rpax(b).is_ok());
        for v in RpaVariant::ALL {
            // SO1 keeps the singlet amplitudes through the triplet's solve; an
            // open shell has no SO1.
            let most = if v == RpaVariant::So1 && mult == 1 {
                9.5
            } else {
                8.5
            };
            check(v.as_str(), most, &|b| p.energies_within(&[v], 8, b).is_ok());
        }
        check("all", 9.5, &|b| {
            p.energies_within(&RpaVariant::ALL, 8, b).is_ok()
        });
    }
}
