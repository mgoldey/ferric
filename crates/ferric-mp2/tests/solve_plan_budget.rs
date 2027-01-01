//! What the ragged PCG holds, against what it is charged
//! ([`solve_bytes_at`]), and that neither the budget nor the storage tier moves
//! a bit of its solution.
//!
//! The allocation is MEASURED with a thread-local counting allocator: it sees
//! the heap, not the formula.
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mp2::cutoff::{Cutoff, SWITCH_RATIO_DEFAULT};
use ferric_mp2::lmp2_amplitude::{checked_vvhv, linear_energy, localized_spaces};
use ferric_mp2::lmp2_direct::{assemble_ragged_direct_local, DirectConfig};
use ferric_mp2::local_memory::with_storage_policy;
use ferric_mp2::pair_product::{PairPlan, Parity};
use ferric_mp2::ragged::{
    amplitude_vector_bytes, pcg_place, pcg_tier, solve_bytes_at, solve_least_bytes,
    solve_ragged_into, solve_ragged_stored_steered, solve_resident_bytes, MatvecPath, PcgPlace,
    Ragged, RaggedSolve,
};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_tensors::store::{trace::record_io, StoragePolicy, Tier};

/// Counts the live heap bytes allocated BY THE CURRENT THREAD. The plan is
/// built on rayon, so [`build_counted`] builds it on a one-thread pool and reads
/// the counter on that pool's thread: the plan's whole allocation lands
/// there, while the other test threads of this binary are not counted.
struct ThreadCounting;

thread_local! {
    static LIVE: Cell<isize> = const { Cell::new(0) };
    static HIGH: Cell<isize> = const { Cell::new(0) };
}

fn bump(delta: isize) {
    let _ = LIVE.try_with(|c| {
        c.set(c.get() + delta);
        let _ = HIGH.try_with(|h| h.set(h.get().max(c.get())));
    });
}

unsafe impl GlobalAlloc for ThreadCounting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        unsafe {
            let p = System.alloc(l);
            if !p.is_null() {
                bump(l.size() as isize);
            }
            p
        }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe {
            System.dealloc(p, l);
            bump(-(l.size() as isize));
        }
    }
}

#[global_allocator]
static GLOBAL: ThreadCounting = ThreadCounting;

fn live() -> isize {
    LIVE.with(|c| c.get())
}

/// `build()` and the live heap bytes it left behind, run on a one-thread
/// rayon pool so that every allocation of its parallel loops is counted.
fn build_counted<T: Send>(build: impl FnOnce() -> T + Send) -> (T, isize) {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    pool.install(|| {
        let before = live();
        let x = build();
        (x, live() - before)
    })
}

/// `f()` and the most live heap bytes it held above where it started, on a
/// one-thread rayon pool.
fn peak_counted<T: Send>(f: impl FnOnce() -> T + Send) -> (T, usize) {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    pool.install(|| {
        let before = live();
        HIGH.with(|h| h.set(before));
        let x = f();
        (x, (HIGH.with(Cell::get) - before) as usize)
    })
}

struct Case {
    rg: Ragged,
    f_oo: ndarray::Array2<f64>,
}

/// C_n/6-31G, cc-pvdz-ri aux, Coulomb, frozen core = n carbons, assembled
/// on the integral-direct path with the narrow maps of the original
/// measurements here (aux 10, virt 12 Bohr, ao_tail 1e-3).
fn case(xyz: &str, fc: usize, eps: impl Into<Cutoff>) -> Case {
    let dcfg = DirectConfig {
        aux_radius_bohr: 10.0,
        virt_radius_bohr: Some(12.0),
        ao_tail: 1e-3,
        schwarz_skip: 1e-5,
        ..Default::default()
    };
    let mol = Molecule::load_xyz(&format!(
        "{}/../../testdata/molecules/{xyz}",
        env!("CARGO_MANIFEST_DIR")
    ))
    .unwrap();
    let obs_bs = basis::bundled("6-31g").unwrap();
    let obs = PreparedBasis::new(&mol, &obs_bs).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let rhf = solve_rhf(
        &ferric_core::parallel::ParallelContext::default(),
        &mol,
        &obs,
        op,
        &bounds,
        &RhfConfig::default().with_energy_conv(1e-10),
    )
    .unwrap();
    let (vvhv, _) = checked_vvhv(&mol, &obs, &obs_bs, &rhf, "test").unwrap();
    let spaces = localized_spaces(&mol, &obs, &rhf, fc, &vvhv).unwrap();
    let (rg, _, _) =
        assemble_ragged_direct_local(&mol, &obs, &dfbs, op, &spaces, eps, 1.0, None, &dcfg)
            .unwrap();
    Case {
        rg,
        f_oo: spaces.f_oo,
    }
}

/// A sharp mask and the default smooth cutoff, with its level shifts.
fn cutoffs() -> [Cutoff; 2] {
    [1.0, SWITCH_RATIO_DEFAULT].map(|ratio| Cutoff { eps: 1e-4, ratio })
}

/// A solve has the same bits at any budget: with its vectors in memory at an
/// ample one, on disk in panels of one block at none. Its plan holds one flag
/// per pair. The assembly stores each pair once.
#[test]
fn the_budget_moves_no_bit_of_a_solve() {
    for cut in cutoffs() {
        let c = case("alkane_4.xyz", 4, cut);
        assert_eq!(c.rg.shift_bytes() > 0, cut.is_smooth());
        assert!(c.rg.holds_pairs_once());
        assert!(c.rg.pairs.iter().all(|pb| pb.i <= pb.j));
        let n = c.rg.pairs.len();
        for rho in [0.0, 1.5] {
            let (plan, held) = build_counted(|| PairPlan::new(&c.rg, rho));
            assert_eq!((held, plan.heap_bytes()), (n as isize, n));
            let want = if rho > 1.0 { n } else { 0 };
            assert_eq!(plan.n_fvv_sparse(), want);
            let run = |budget| {
                let solve = || {
                    let stop = |_| None;
                    solve_ragged_stored_steered(&c.rg, &c.f_oo, 1e-11, 400, budget, rho, stop)
                };
                with_storage_policy(StoragePolicy::Auto, || record_io(solve))
            };
            let ((ample, unread), (none, files)) = (run(usize::MAX), run(1));
            let (ample, none) = (ample.unwrap(), none.unwrap());
            let calls = files.iter().map(|f| f.calls.reads + f.calls.writes);
            assert!(unread.is_empty(), "{unread:?}");
            assert!(calls.sum::<u64>() > n as u64, "a panel is not one block");
            for (b, budget) in [(&ample, usize::MAX), (&none, 1)] {
                let PcgPlace { tier, .. } =
                    with_storage_policy(StoragePolicy::Auto, || pcg_place(&c.rg, budget));
                assert_eq!(b.decision.path, MatvecPath::Halved);
                assert_eq!(b.decision.plan_bytes, n);
                assert_eq!(b.decision.resident_bytes, solve_bytes_at(&c.rg, 400, tier));
                assert_eq!(b.plan().unwrap().n_fvv_sparse(), want);
            }
            assert!(none.decision.resident_bytes < ample.decision.resident_bytes);
            assert_bitwise(&c.rg, &ample.solve, &none.solve);
        }
    }
}

fn assert_bitwise(c_rg: &Ragged, a: &RaggedSolve, b: &RaggedSolve) {
    assert!(a.converged && b.converged);
    assert_eq!(a.iterations, b.iterations);
    assert_eq!(a.relres.to_bits(), b.relres.to_bits());
    for (x, y) in a.t.iter().zip(&b.t) {
        assert!(
            x.iter()
                .zip(y.iter())
                .all(|(u, v)| u.to_bits() == v.to_bits()),
            "amplitudes differ between the budgets"
        );
    }
    let (ea, eb) = (linear_energy(c_rg, &a.t), linear_energy(c_rg, &b.t));
    assert_eq!(ea.to_bits(), eb.to_bits(), "energy differs: {ea} vs {eb}");
}

/// What a solve holds beside the pair blocks, measured, is what
/// [`solve_bytes_at`] charges: four vectors in memory, two with `t`, `r` and
/// `A p` on disk, and one worker of the matvec. The solution, the iteration
/// count and the CG coefficients are the same bits on both.
#[test]
fn the_pcg_vectors_charge_covers_the_heap_and_disk_keeps_the_bits() {
    for cut in cutoffs() {
        the_pcg_vectors_charge_covers_the_heap_and_disk_keeps_the_bits_at(cut);
    }
}

fn the_pcg_vectors_charge_covers_the_heap_and_disk_keeps_the_bits_at(cut: Cutoff) {
    let c = case("alkane_4.xyz", 4, cut);
    assert_eq!(c.rg.shift_bytes() > 0, cut.is_smooth());
    let (rg, f_oo) = (&c.rg, &c.f_oo);
    let vector = amplitude_vector_bytes(rg);
    let plan = PairPlan::new(rg, 0.0);
    let product = plan.product(rg, f_oo, Parity::Even).unwrap();
    let run = |tier| {
        // Recorded on the thread that solves, which drops the files.
        peak_counted(|| {
            record_io(|| {
                solve_ragged_into(rg, 1e-10, 200, tier, |p, first, out, flops| {
                    product.apply_from(p, first, out, flops)
                })
                .unwrap()
            })
        })
    };
    let ((held, none), high) = run(Tier::Memory);
    assert!(none.is_empty(), "{none:?}");
    let ((moved, files), low) = run(Tier::Disk);
    // At most 17 panels (each two hold over an eighth of the vector), and
    // per iteration four reads and three writes of each: hundreds of calls, not
    // one per pair block.
    let calls = files.iter().map(|f| f.calls.reads + f.calls.writes);
    let (calls, most) = (calls.sum::<u64>(), 17 * (7 * moved.iterations as u64 + 3));
    assert!(calls > 0 && calls <= most, "{calls} IO calls over {most}");
    assert!(rg.pairs.len() > 2 * 17, "the test system has too few pairs");
    assert!(held.converged && held.iterations > 3);
    assert_eq!(held.iterations, moved.iterations);
    assert_eq!(held.relres.to_bits(), moved.relres.to_bits());
    assert_eq!(held.trace.alphas, moved.trace.alphas);
    assert_eq!(held.trace.betas, moved.trace.betas);
    assert_eq!(held.t, moved.t);
    // Beside the charge: per-pair headers and lists.
    let slack = 512 * rg.pairs.len() + (64 << 10);
    eprintln!("PCG heap: memory {high} B, disk {low} B, one vector {vector} B, slack {slack} B");
    for (tier, peak) in [(Tier::Memory, high), (Tier::Disk, low)] {
        let charge = solve_bytes_at(rg, 200, tier) - rg.heap_bytes();
        assert!(peak <= charge + slack, "{tier:?}: {peak} B over {charge} B");
    }
    // Two whole vectors less, up to that slack: the data really left.
    assert!(
        low + 2 * vector <= high + slack,
        "{low} B on disk, {high} B in memory"
    );
    assert!(
        slack < vector,
        "the test system is too small to see a vector"
    );
}

/// The tier follows the budget: in memory when all four vectors fit beside the
/// pair blocks, on disk below that, never a refusal.
#[test]
fn the_pcg_vectors_leave_memory_when_the_budget_asks() {
    let c = case("alkane_4.xyz", 4, 1e-4);
    let whole = solve_resident_bytes(&c.rg, 0);
    let tier = |policy, budget| with_storage_policy(policy, || pcg_tier(&c.rg, budget));
    assert_eq!(tier(StoragePolicy::Auto, whole), Tier::Memory);
    let below = whole - amplitude_vector_bytes(&c.rg);
    assert_eq!(tier(StoragePolicy::Auto, below), Tier::Disk);
    assert_eq!(tier(StoragePolicy::Auto, 0), Tier::Disk);
    assert_eq!(tier(StoragePolicy::Memory, 0), Tier::Memory);
    assert_eq!(tier(StoragePolicy::Disk, usize::MAX), Tier::Disk);
    let least = |policy| with_storage_policy(policy, || solve_least_bytes(&c.rg, 0));
    assert_eq!(least(StoragePolicy::Memory), whole);
    assert!(least(StoragePolicy::Auto) < whole);
}
