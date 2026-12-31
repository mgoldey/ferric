//! MO-side admission that does not read the thread count, the worker width it
//! derives, and the lindep-padded virtual space.
//!
//! # Admission (perf batch 2026-12-05, item 5)
//!
//! `check_mo_side_alloc` / `check_u_mo_side_alloc` used to charge the
//! per-worker `g_i` energy transient times `rayon::current_num_threads()` in
//! a HARD check, so one budget admitted a job at one thread and refused it at
//! six. They now charge the resident blocks plus ONE worker as the hard
//! minimum and return the width the budget leaves; the energy loop runs at
//! `min(width, pool)` and sums its per-i partials in a fixed order.
//!
//! Artifact hypothesis: a width that silently re-reads the pool size makes the
//! verdicts differ across pools (caught by the 1/3/6 comparison); a narrowed
//! loop that changes the summation order changes the bits (caught by the
//! bit-identity tests); a width that is not honoured keeps every worker's
//! block live (caught by the counting allocator).
//!
//! # Lindep (item 17)
//!
//! A ghost H on top of a real H duplicates its five cc-pVDZ functions
//! exactly, so the SCF drops five and pads five zero columns. The retained
//! space spans exactly plain water's, so every energy must match plain water
//! to SCF convergence, and OO-RI-MP2 (whose Löwdin step inverted `CᵀSC` over
//! the padded columns) must run at all.
//!
//! The counting allocator sees every thread, so every test holds `SERIAL`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use std::sync::Mutex;

use ferric_core::orbitals::{active_vir, retained_mo_count};
use ferric_core::worker_width::WorkerWidth;
use ferric_mo::ov_store::{mo_side_alloc_bytes, mo_side_worker_bytes, u_mo_side_worker_bytes};
use ferric_mp2::rimp2::{
    check_mo_side_alloc, check_u_mo_side_alloc, ri_mp2_preflight, spin_components_cpu_at_width,
};
use ferric_mp2::u_rimp2::{
    opposite_spin_pair_kernel_at_width, same_spin_pair_kernel_at_width, SpinChannel,
};
use ndarray::Array2;

struct Counting;
static LIVE: AtomicUsize = AtomicUsize::new(0);
static HIGH: AtomicUsize = AtomicUsize::new(0);

fn grew(by: usize) {
    let now = LIVE.fetch_add(by, SeqCst) + by;
    HIGH.fetch_max(now, SeqCst);
}

// SAFETY: every method forwards to `System` unchanged and only updates two
// atomics afterwards; no allocation happens inside the allocator.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        unsafe {
            let p = System.alloc(l);
            if !p.is_null() {
                grew(l.size());
            }
            p
        }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        unsafe {
            let p = System.alloc_zeroed(l);
            if !p.is_null() {
                grew(l.size());
            }
            p
        }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe {
            System.dealloc(p, l);
            LIVE.fetch_sub(l.size(), SeqCst);
        }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, new: usize) -> *mut u8 {
        unsafe {
            let q = System.realloc(p, l, new);
            if !q.is_null() {
                if new >= l.size() {
                    grew(new - l.size());
                } else {
                    LIVE.fetch_sub(l.size() - new, SeqCst);
                }
            }
            q
        }
    }
}

#[global_allocator]
static COUNTING: Counting = Counting;

static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

fn pool(threads: usize) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("rayon pool")
}

/// Deterministic pseudo-random matrix in [-0.5, 0.5).
fn random(rows: usize, cols: usize, seed: u64) -> Array2<f64> {
    let mut state = seed;
    Array2::from_shape_fn((rows, cols), |_| {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
    })
}

/// Occupied energies below virtual ones, `nocc` then `nvir` entries.
fn energies(nocc: usize, nvir: usize) -> Vec<f64> {
    (0..nocc)
        .map(|i| -1.2 + 0.07 * i as f64)
        .chain((0..nvir).map(|a| 0.2 + 0.013 * a as f64))
        .collect()
}

/// The verdict and width at `budget` must not depend on the pool size.
/// `check(budget)` returns `Some(width)` when admitted.
fn same_on_every_pool(
    what: &str,
    budgets: &[usize],
    check: impl Fn(usize) -> Option<usize> + Sync,
) {
    for &b in budgets {
        let at: Vec<Option<usize>> = [1usize, 3, 6]
            .iter()
            .map(|&t| pool(t).install(|| check(b)))
            .collect();
        assert!(
            at.iter().all(|v| *v == at[0]),
            "{what}: budget {b} B gives {at:?} on pools of 1/3/6 threads"
        );
    }
}

/// Closed and open shell: same verdict and width on 1, 3 and 6 threads; the
/// smallest admitted budget is the width-1 plan exactly (resident blocks plus
/// one worker), and each extra worker's bytes buy exactly one more width.
///
/// FAILS if admission reads the pool size (the 1/3/6 comparison and the
/// floor equality) or if the floor drops the one worker it must hold.
#[test]
fn mo_side_admission_is_a_function_of_the_problem_and_the_budget() {
    let _s = serial();
    let (naux, nocc, nvir) = (300usize, 10usize, 90usize);
    let resident = mo_side_alloc_bytes(naux, nocc, nvir, false);
    let per = mo_side_worker_bytes(nocc, nvir);
    let floor = resident + per;
    let check = |b: usize| {
        check_mo_side_alloc("t", naux, nocc, nvir, false, b)
            .ok()
            .map(|w| w.width)
    };
    let budgets = [
        floor - 1,
        floor,
        floor + per - 1,
        floor + per,
        floor + 2 * per + 7,
        floor + 10 * per,
    ];
    same_on_every_pool("closed shell", &budgets, check);
    for t in [1usize, 6] {
        pool(t).install(|| {
            assert_eq!(
                check(floor - 1),
                None,
                "{t} threads: admitted below the floor"
            );
            assert_eq!(
                check(floor),
                Some(1),
                "{t} threads: refused the width-1 plan"
            );
            assert_eq!(check(floor + per - 1), Some(1));
            assert_eq!(check(floor + per), Some(2));
            assert_eq!(check(floor + 10 * per), Some(11));
        });
    }

    // Open shell, energy lane (no amplitudes) and amplitude lane.
    let (na, va, nb, vb) = (10usize, 90usize, 9usize, 91usize);
    let per_u = u_mo_side_worker_bytes(na, va, nb, vb);
    let b_ov = 8 * naux * (na * va + nb * vb);
    for sets in [0usize, 3] {
        let t_bytes = 8 * na.max(nb).pow(2) * va.max(vb).pow(2) * sets;
        let floor_u = b_ov + t_bytes + per_u;
        let check_u = |b: usize| {
            check_u_mo_side_alloc("t", naux, na, va, nb, vb, sets, b)
                .ok()
                .map(|w| w.width)
        };
        same_on_every_pool(
            "open shell",
            &[
                floor_u - 1,
                floor_u,
                floor_u + 3 * per_u,
                floor_u + 9 * per_u,
            ],
            check_u,
        );
        pool(6).install(|| {
            assert_eq!(check_u(floor_u - 1), None);
            assert_eq!(check_u(floor_u), Some(1));
            assert_eq!(check_u(floor_u + 3 * per_u), Some(4));
        });
    }
}

/// The pre-SCF admission (item 11) is the post-SCF one at the same shapes:
/// for water/cc-pVDZ (nbas 24, 5 occupied) + cc-pVDZ-RI (naux 84) it refuses
/// and admits at the same byte as `check_mo_side_alloc(84, 5, 19)`, on any
/// pool, and a lindep `nmo` only lowers the need.
#[test]
fn preflight_is_the_post_scf_admission_at_the_same_shapes() {
    let _s = serial();
    let mol = ferric_core::mol::Molecule::load_xyz("../../testdata/molecules/water.xyz")
        .expect("water.xyz");
    let floor = mo_side_alloc_bytes(84, 5, 19, false) + mo_side_worker_bytes(5, 19);
    same_on_every_pool("preflight", &[floor - 1, floor, floor * 3], |b| {
        ri_mp2_preflight(&mol, 24, None, 84, 0, b)
            .ok()
            .map(|w| w.width)
    });
    assert!(ri_mp2_preflight(&mol, 24, None, 84, 0, floor - 1).is_err());
    assert_eq!(
        ri_mp2_preflight(&mol, 24, None, 84, 0, floor)
            .map(|w| w.width)
            .ok(),
        check_mo_side_alloc("t", 84, 5, 19, false, floor)
            .map(|w| w.width)
            .ok()
    );
    // 19 retained of 24 functions: fewer virtuals, admitted below the full floor.
    assert!(ri_mp2_preflight(&mol, 24, Some(19), 84, 0, floor - 1).is_ok());
}

/// A width admitted from `budget` above the closed-shell floor for `n` extra workers.
fn width_for(naux: usize, nocc: usize, nvir: usize, extra: usize) -> WorkerWidth {
    let floor = mo_side_alloc_bytes(naux, nocc, nvir, false) + mo_side_worker_bytes(nocc, nvir);
    let w = check_mo_side_alloc(
        "t",
        naux,
        nocc,
        nvir,
        false,
        floor + extra * mo_side_worker_bytes(nocc, nvir),
    )
    .expect("admitted");
    assert_eq!(w.width, extra + 1);
    w
}

/// Narrowed widths reproduce the full-width energy to the bit, closed and
/// open shell (energy-only and amplitude kernels), on a 6-thread pool.
///
/// FAILS if a narrowed loop sums its partials in another order than the
/// full-width one (e.g. per wave, or in completion order).
#[test]
fn energies_at_a_narrowed_width_are_bit_identical() {
    let _s = serial();
    let (naux, nocc, nvir) = (40usize, 9usize, 30usize);
    let b = random(naux, nocc * nvir, 0x2545_F491_4F6C_DD1D);
    let eps = energies(nocc, nvir);
    let six = pool(6);
    let dims = (nocc, nvir, 0, nocc);
    let full =
        six.install(|| spin_components_cpu_at_width(&b, &eps, dims, None, WorkerWidth::UNBOUNDED));
    for extra in [0usize, 1, 3] {
        let w = width_for(naux, nocc, nvir, extra);
        let got = six.install(|| spin_components_cpu_at_width(&b, &eps, dims, None, w));
        assert_eq!(
            (got.e_os.to_bits(), got.e_ss.to_bits()),
            (full.e_os.to_bits(), full.e_ss.to_bits()),
            "closed shell at width {}: {got:?} vs {full:?}",
            w.width
        );
    }

    let (nb, vb) = (7usize, 32usize);
    let b_b = random(naux, nb * vb, 0x9E37_79B9_7F4A_7C15);
    let eps_b = energies(nb, vb);
    let ch_a = SpinChannel {
        b: &b,
        eps: &eps,
        nocc,
        nvir,
        first_occ: 0,
        nocc_total: nocc,
    };
    let ch_b = SpinChannel {
        b: &b_b,
        eps: &eps_b,
        nocc: nb,
        nvir: vb,
        first_occ: 0,
        nocc_total: nb,
    };
    for amps in [false, true] {
        let (ss_full, ts_full) =
            six.install(|| same_spin_pair_kernel_at_width(ch_a, amps, WorkerWidth::UNBOUNDED));
        let (os_full, to_full) = six.install(|| {
            opposite_spin_pair_kernel_at_width(ch_a, ch_b, amps, WorkerWidth::UNBOUNDED)
        });
        for extra in [0usize, 2] {
            let w = width_for(naux, nocc, nvir, extra);
            let (ss, ts) = six.install(|| same_spin_pair_kernel_at_width(ch_a, amps, w));
            let (os, to) = six.install(|| opposite_spin_pair_kernel_at_width(ch_a, ch_b, amps, w));
            assert_eq!(
                ss.to_bits(),
                ss_full.to_bits(),
                "same spin, amps {amps}, width {}",
                w.width
            );
            assert_eq!(
                os.to_bits(),
                os_full.to_bits(),
                "opposite spin, amps {amps}, width {}",
                w.width
            );
            assert_eq!(
                ts, ts_full,
                "same-spin amplitudes differ at width {}",
                w.width
            );
            assert_eq!(
                to, to_full,
                "opposite-spin amplitudes differ at width {}",
                w.width
            );
        }
    }
}

/// The admitted width bounds the heap: on a 6-thread pool, a width-`w` run of
/// the closed-shell pair loop never holds more than `w` g_i blocks.
///
/// The window per worker adds `matrixmultiply`'s packing buffers for the
/// `g_i` product, which the admission excludes by design (bounded by its
/// fixed block sizes, here `(64 + 960)·40·8 = 327 kB`); the `g_i` blocks are
/// 921.6 kB each, so a run that ignores the width (6 workers, at least
/// 3.8 MB of blocks at once) leaves the window.
#[test]
fn a_narrowed_run_holds_at_most_width_blocks() {
    let _s = serial();
    let (naux, nocc, nvir) = (40usize, 8usize, 120usize);
    let b = random(naux, nocc * nvir, 0xD1B5_4A32_D192_ED03);
    let eps = energies(nocc, nvir);
    let per = mo_side_worker_bytes(nocc, nvir);
    const PACK_SLACK: usize = 400 * 1024;
    let six = pool(6);
    for extra in [0usize, 1] {
        let w = width_for(naux, nocc, nvir, extra);
        let measured = six.install(|| {
            let base = LIVE.load(SeqCst);
            HIGH.store(base, SeqCst);
            let sc = spin_components_cpu_at_width(&b, &eps, (nocc, nvir, 0, nocc), None, w);
            std::hint::black_box(sc);
            HIGH.load(SeqCst) - base
        });
        let bound = w.width * (per + PACK_SLACK);
        assert!(
            measured <= bound,
            "width {}: heap high-water {measured} B above {bound} B (g_i block {per} B)",
            w.width
        );
    }
}

/// The t2 alone (one nov² buffer, item 4) has the bits of the t2 that
/// `compute_t2_and_integrals` returns beside the integrals.
///
/// FAILS if the in-place division drifts from the copy's (another
/// denominator order, or dividing the integrals twice).
#[test]
fn compute_t2_is_the_t2_of_compute_t2_and_integrals() {
    let _s = serial();
    let (nocc, nvir, naux) = (4usize, 70usize, 30usize);
    let b = random(naux, nocc * nvir, 0x5851_F42D_4C95_7F2D);
    let eps = energies(nocc + 1, nvir);
    let (t2_pair, _) =
        ferric_mp2::oo_rimp2::compute_t2_and_integrals(&b, &eps, nocc, nvir, nocc + 1, 1, naux);
    let t2 = ferric_mp2::oo_rimp2::compute_t2(&b, &eps, nocc, nvir, nocc + 1, 1);
    assert_eq!(t2.len(), t2_pair.len());
    assert!(
        t2.iter()
            .zip(&t2_pair)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "compute_t2 differs from compute_t2_and_integrals' t2"
    );
}

mod lindep {
    use super::*;
    use ferric_core::mol::Molecule;
    use ferric_core::parallel::ParallelContext;
    use ferric_integrals::basis_bridge::PreparedBasis;
    use ferric_integrals::operator::Operator;
    use ferric_mp2::oo_rimp2::{oo_ri_mp2, OoRiMp2Config};
    use ferric_mp2::rimp2::{ri_mp2, RiMp2Config};
    use ferric_scf::rhf::{solve_rhf, RhfConfig};
    use ferric_scf::screening::SchwarzBounds;

    const WATER: &str = "3\nwater\nO 0.000000 0.000000 0.117790\n\
                         H 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161\n";
    /// Water plus a ghost H exactly on the first H: its five cc-pVDZ
    /// functions duplicate that atom's, so the overlap has five null modes.
    const WATER_GHOST: &str = "4\nwater + ghost\nO 0.000000 0.000000 0.117790\n\
                               H 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161\n\
                               @H 0.000000 0.755453 -0.471161\n";

    struct Case {
        mol: Molecule,
        obs: PreparedBasis,
        dfbs: PreparedBasis,
        bounds: SchwarzBounds,
        rhf: ferric_scf::ScfResult,
    }

    fn case(xyz: &str) -> Case {
        let mol = Molecule::parse_xyz(xyz, 0, 1).expect("xyz");
        let obs = PreparedBasis::new(&mol, &ferric_core::basis::bundled("cc-pvdz").unwrap())
            .expect("obs");
        // The fitting basis on the real atoms only: a ghost copy would make
        // the aux metric singular, which is not what this test is about.
        let plain = Molecule::parse_xyz(WATER, 0, 1).expect("water");
        let dfbs = PreparedBasis::new(&plain, &ferric_core::basis::bundled("cc-pvdz-ri").unwrap())
            .expect("dfbs");
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &obs).expect("schwarz");
        let cfg = RhfConfig::default()
            .with_max_iter(200)
            .with_energy_conv(1e-11)
            .with_density_conv(1e-9);
        let rhf =
            solve_rhf(&ParallelContext::default(), &mol, &obs, op, &bounds, &cfg).expect("rhf");
        Case {
            mol,
            obs,
            dfbs,
            bounds,
            rhf,
        }
    }

    /// The SCF drops the five duplicated functions; `retained_mo_count` and
    /// `active_vir` see 24 MOs and 19 virtuals of 29 columns; RI-MP2 and
    /// OO-RI-MP2 on that reference match plain water.
    ///
    /// FAILS (OO-RI-MP2 errors in the Löwdin step) if the OO driver carries
    /// the padded zero columns, and fails the counts if the helpers count
    /// columns instead of retained orbitals.
    #[test]
    fn lindep_padded_virtuals_are_not_orbitals() {
        let _s = serial();
        let plain = case(WATER);
        let ghost = case(WATER_GHOST);
        assert_eq!(ghost.obs.nbasis(), 29);
        assert_eq!(retained_mo_count(ghost.rhf.mos_r()).unwrap(), 24);
        assert_eq!(active_vir(ghost.rhf.mos_r(), 5).unwrap(), 19);
        assert_eq!(active_vir(plain.rhf.mos_r(), 5).unwrap(), 19);
        assert!(
            (ghost.rhf.energy - plain.rhf.energy).abs() < 1e-8,
            "SCF: {} vs {}",
            ghost.rhf.energy,
            plain.rhf.energy
        );

        let op = Operator::coulomb();
        let cfg = RiMp2Config::default();
        let e_plain = ri_mp2(&plain.mol, &plain.obs, &plain.dfbs, op, &plain.rhf, &cfg)
            .unwrap()
            .mp2_corr;
        let e_ghost = ri_mp2(&ghost.mol, &ghost.obs, &ghost.dfbs, op, &ghost.rhf, &cfg)
            .unwrap()
            .mp2_corr;
        assert!(
            (e_ghost - e_plain).abs() < 1e-8,
            "RI-MP2: {e_ghost} vs {e_plain}"
        );

        let mp3 = |c: &Case| {
            ferric_mp2::mp3::mp3_energy(&c.mol, &c.obs, &c.dfbs, op, &c.rhf, 0, None)
                .unwrap()
                .e_corr
        };
        let (m_plain, m_ghost) = (mp3(&plain), mp3(&ghost));
        assert!(
            (m_ghost - m_plain).abs() < 1e-8,
            "MP3: {m_ghost} vs {m_plain}"
        );

        let oo = |c: &Case| {
            oo_ri_mp2(
                &c.mol,
                &c.obs,
                &c.dfbs,
                op,
                &c.bounds,
                &c.rhf,
                &OoRiMp2Config::default(),
                None,
            )
        };
        let oo_plain = oo(&plain).expect("OO-RI-MP2 on plain water");
        let oo_ghost = oo(&ghost).expect("OO-RI-MP2 on the lindep reference");
        assert!(oo_plain.converged && oo_ghost.converged);
        assert!(
            (oo_ghost.total_energy - oo_plain.total_energy).abs() < 1e-7,
            "OO-RI-MP2: {} vs {}",
            oo_ghost.total_energy,
            oo_plain.total_energy
        );
        // The result keeps the SCF's convention: nbas columns, padding trailing.
        assert_eq!(oo_ghost.mos.ncols(), 29);
        assert_eq!(retained_mo_count(&oo_ghost.mos).unwrap(), 24);
    }
}
