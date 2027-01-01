//! Canonical MP2 and closed-shell MP3 charge ONE true peak to both the budget
//! ceiling and the shared pool.
//!
//! # The defect
//!
//! Both functions carried two different peaks, one for the ceiling and one for
//! the pool. `canonical_mp2`'s ceiling summed `ao + t1 + mo` (but `mo` never
//! coexists with `ao`), while its pool charge took a max that missed `t1`
//! being alive while `t2` is zeroed. Following #537, each computes one peak
//! that feeds both `check_alloc` and the pool.
//!
//! # Artifact hypothesis (stated before measuring)
//!
//! If the charge is the stated peak, the pool high-water after a call is
//! EXACTLY that peak (nothing else on these paths charges the pool). For
//! canonical MP2 the formula is re-derived below, room of `peak` admits and
//! `peak - 1` refuses. MP3 plans its run from the budget: the high-water under
//! an ample pool is the ample plan's peak (`cs_mp3_plan`), room of the
//! narrowest plan's peak admits, and one byte under it refuses. A token, inert
//! or stale charge moves the high-water off the plan and moves the boundary.
//! That the plan is what the run holds is
//! `mwe_canonical_mp3_peak_matches_the_heap.rs`'s to show.

#[path = "common/in_core_mp3_peaks.rs"]
mod in_core_mp3_peaks;

use std::sync::MutexGuard;

use ferric_core::memory::pool::{clear_global, install_global, reserve_global, MemoryPool};
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mp2::canonical::canonical_mp2;
use ferric_mp2::mp3::mp3_energy;
use ferric_mp2::opmp3_closed_shell::{cs_mp3_plan, CsOpmp3Shape};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_tensors::store::StoragePolicy;
use ferric_testkit::pool::pool_lock;

const AMPLE: usize = 64_000_000_000;

/// Serialize, clear the process-global pool on entry AND exit, and pin the
/// budget env so the caller's environment cannot move a ceiling.
struct CleanSlot(#[allow(dead_code)] MutexGuard<'static, ()>);

impl CleanSlot {
    fn acquire() -> Self {
        let g = pool_lock();
        clear_global();
        pin_env_budget("64");
        Self(g)
    }
}

impl Drop for CleanSlot {
    fn drop(&mut self) {
        clear_global();
        pin_env_budget("64");
    }
}

fn pin_env_budget(gib: &str) {
    // SAFETY: one test per process under nextest, which is how CI runs them.
    unsafe { std::env::set_var("FERRIC_MEM_BUDGET_GB", gib) };
    // SAFETY: one test per process under nextest, which is how CI runs them.
    unsafe { std::env::remove_var("FERRIC_OOC_BUDGET_GB") };
    // SAFETY: one test per process under nextest, which is how CI runs them.
    unsafe { std::env::remove_var("FERRIC_ERI3_BUDGET_GB") };
}

/// `FERRIC_MEM_BUDGET_GB` (GiB) that resolves to exactly `bytes`: a byte count
/// over 2^30 is an exact binary fraction, `{}` prints the round-trip repr, and
/// `gib_to_bytes` multiplies back by 2^30.
fn exact_gib(bytes: usize) -> String {
    format!("{}", bytes as f64 / 1_073_741_824.0)
}

struct Fixture {
    mol: Molecule,
    obs: PreparedBasis,
    dfbs: PreparedBasis,
    rhf: ferric_scf::ScfResult,
}

fn fixture(xyz_path: Option<&str>, obs_name: &str) -> Fixture {
    let mol = match xyz_path {
        Some(p) => Molecule::load_xyz(p).expect("xyz"),
        None => Molecule::parse_xyz("2\n\nH 0.0 0.0 0.0\nH 0.0 0.0 0.74\n", 0, 1).expect("H2"),
    };
    let obs = PreparedBasis::new(&mol, &ferric_core::basis::bundled(obs_name).expect("obs"))
        .expect("prepared obs");
    let dfbs = PreparedBasis::new(
        &mol,
        &ferric_core::basis::bundled("cc-pvdz-ri").expect("cc-pvdz-ri"),
    )
    .expect("prepared dfbs");
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).expect("schwarz");
    let rhf = solve_rhf(
        &ParallelContext::default(),
        &mol,
        &obs,
        op,
        &bounds,
        &RhfConfig::default(),
    )
    .expect("rhf");
    Fixture {
        mol,
        obs,
        dfbs,
        rhf,
    }
}

/// water/STO-3G: nbas 7, nocc 5, nvir 2.
fn water() -> Fixture {
    fixture(Some("../../testdata/molecules/water.xyz"), "sto-3g")
}

/// methane/STO-3G (+ cc-pVDZ-RI, naux 112): nbas 9, nocc 5, nvir 4.
fn methane() -> Fixture {
    fixture(Some("../../testdata/molecules/methane.xyz"), "sto-3g")
}

/// H2/cc-pVDZ (+ cc-pVDZ-RI): nbas 10, nocc 1, nvir 9.
fn h2() -> Fixture {
    fixture(None, "cc-pvdz")
}

impl Fixture {
    fn nbas(&self) -> usize {
        self.obs.nbasis()
    }
    fn nocc(&self) -> usize {
        self.mol.nelec() as usize / 2
    }
    fn nvir(&self) -> usize {
        self.nbas() - self.nocc()
    }
    fn naux(&self) -> usize {
        self.dfbs.nbasis()
    }

    /// Canonical MP2: c_occ + c_vir, plus the `ao + t1` stage (dominant).
    fn canonical_peak(&self) -> usize {
        let (n, o, v) = (self.nbas(), self.nocc(), self.nvir());
        (n * (o + v) + n.pow(4) + o * n.pow(3)) * 8
    }
    fn run_canonical(&self) -> Result<f64, FerricError> {
        canonical_mp2(&self.mol, &self.obs, Operator::coulomb(), &self.rhf, 0)
    }

    /// The peak MP3 plans under `budget` bytes.
    fn mp3_peak(&self, budget: usize) -> usize {
        let shape = CsOpmp3Shape {
            no: self.nocc(),
            nv: self.nvir(),
            nbas: self.nbas(),
            naux: self.naux(),
        };
        let (_, plan) = cs_mp3_plan(shape, budget, StoragePolicy::Auto, None);
        plan.peak_bytes()
    }
    fn run_mp3(&self, budget: Option<usize>) -> Result<f64, FerricError> {
        mp3_energy(
            &self.mol,
            &self.obs,
            &self.dfbs,
            Operator::coulomb(),
            &self.rhf,
            0,
            budget,
        )
        .map(|r| r.e_total)
    }
}

/// Run `f` under a 64 GB pool whose incumbent leaves `room` bytes free.
fn with_room<T>(room: usize, f: impl FnOnce() -> T) -> T {
    install_global(MemoryPool::with_capacity_bytes(AMPLE));
    let incumbent = reserve_global("incumbent", AMPLE - room).expect("incumbent");
    let out = f();
    drop(incumbent);
    clear_global();
    out
}

/// Run `f` under an ample pool; return its result, outstanding bytes after the
/// call, and the pool high-water.
fn high_water<T>(f: impl FnOnce() -> T) -> (T, usize, usize) {
    let pool = MemoryPool::with_capacity_bytes(AMPLE);
    install_global(pool.clone());
    let out = f();
    let (outstanding, peak) = (pool.outstanding_bytes(), pool.peak_bytes());
    clear_global();
    (out, outstanding, peak)
}

// ---------------------------------------------------------------- canonical

#[test]
fn canonical_ample_pool_does_not_move_the_energy_one_bit() {
    let _s = CleanSlot::acquire();
    let f = water();
    let no_pool = f.run_canonical().expect("no pool must run");
    let (with_pool, _, _) = high_water(|| f.run_canonical());
    assert_eq!(
        no_pool.to_bits(),
        with_pool.expect("ample pool must admit").to_bits()
    );
    assert!(no_pool < 0.0, "sanity: E_corr < 0, got {no_pool}");
}

#[test]
fn canonical_high_water_is_exactly_the_true_peak() {
    let _s = CleanSlot::acquire();
    let f = water();
    let (out, outstanding, peak) = high_water(|| f.run_canonical());
    out.expect("ample pool");
    assert_eq!(outstanding, 0, "a reservation outlived the call");
    assert_eq!(
        peak,
        f.canonical_peak(),
        "pool high-water != c_occ + c_vir + nbas⁴ + nocc·nbas³"
    );
}

#[test]
fn canonical_pool_admits_at_its_peak_and_refuses_one_byte_under() {
    let _s = CleanSlot::acquire();
    let f = water();
    let peak = f.canonical_peak();
    with_room(peak, || f.run_canonical()).expect("room for exactly the peak must admit");
    let err = match with_room(peak - 1, || f.run_canonical()) {
        Ok(e) => panic!("{} B free admitted canonical MP2: {e}", peak - 1),
        Err(e) => e.to_string(),
    };
    assert!(err.contains("canonical MP2"), "{err}");
}

#[test]
fn canonical_ceiling_admits_at_its_peak_and_refuses_one_byte_under() {
    let _s = CleanSlot::acquire();
    let f = water();
    let peak = f.canonical_peak();
    pin_env_budget(&exact_gib(peak));
    let at_peak = f.run_canonical();
    pin_env_budget(&exact_gib(peak - 1));
    let under = f.run_canonical();
    at_peak.expect("a ceiling of exactly the peak must admit");
    let err = match under {
        Ok(e) => panic!("ceiling {} B admitted canonical MP2: {e}", peak - 1),
        Err(e) => e.to_string(),
    };
    assert!(
        err.contains("canonical MP2") && err.contains("budget is"),
        "{err}"
    );
}

// ---------------------------------------------------------------------- MP3

#[test]
fn mp3_ample_pool_does_not_move_the_energy_one_bit() {
    let _s = CleanSlot::acquire();
    let f = water();
    let no_pool = f.run_mp3(None).expect("no pool must run");
    let (with_pool, _, _) = high_water(|| f.run_mp3(None));
    assert_eq!(
        no_pool.to_bits(),
        with_pool.expect("ample pool must admit").to_bits()
    );
}

/// The high-water is the ample plan's peak, below what the in-core
/// spin-orbital route held; H2/cc-pVDZ has nv much larger than no, methane
/// /STO-3G the reverse.
#[test]
fn mp3_high_water_is_exactly_the_planned_peak() {
    let _s = CleanSlot::acquire();
    for f in [methane(), h2()] {
        let (out, outstanding, peak) = high_water(|| f.run_mp3(None));
        out.expect("ample pool");
        assert_eq!(outstanding, 0, "a reservation outlived the call");
        assert_eq!(peak, f.mp3_peak(AMPLE), "pool high-water != the plan");
        let in_core = in_core_mp3_peaks::mp3_peak_bytes(f.naux(), f.nbas(), f.nocc(), f.nvir());
        assert!(peak < in_core, "{peak} against {in_core} in core");
    }
}

#[test]
fn mp3_pool_admits_at_its_floor_and_refuses_one_byte_under() {
    let _s = CleanSlot::acquire();
    let f = methane();
    let floor = f.mp3_peak(0);
    with_room(floor, || f.run_mp3(None)).expect("room for exactly the floor must admit");
    let err = match with_room(floor - 1, || f.run_mp3(None)) {
        Ok(e) => panic!("{} B free admitted MP3: {e}", floor - 1),
        Err(e) => e.to_string(),
    };
    assert!(err.contains("MP3"), "{err}");
}

#[test]
fn mp3_ceiling_admits_at_its_floor_and_refuses_one_byte_under() {
    let _s = CleanSlot::acquire();
    let f = methane();
    let floor = f.mp3_peak(0);
    f.run_mp3(Some(floor))
        .expect("a ceiling of exactly the floor must admit");
    let err = match f.run_mp3(Some(floor - 1)) {
        Ok(e) => panic!("ceiling {} B admitted MP3: {e}", floor - 1),
        Err(e) => e.to_string(),
    };
    assert!(err.contains("MP3") && err.contains("budget is"), "{err}");
}
