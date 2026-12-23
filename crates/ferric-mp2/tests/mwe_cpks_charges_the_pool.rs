//! The dense nmo⁴ MO-ERI paths in `cpks_polar` must charge the shared pool.
//!
//! # The defect
//!
//! `check_full_mo_eri_alloc` compared ~3 nmo⁴ f64 against the whole budget
//! ceiling and charged nothing, so the nmo⁴ tensors held by
//! `dynamic_cphf_alpha_iw` and `bse_gate0_residuals` were invisible to every
//! other plane's gate. `guard_full_mo_eri` now checks the ceiling against AND
//! charges the pool with the caller's true nmo⁴-phase peak (2 nmo⁴ + b_full),
//! held to function end and so, conservatively, across the AO build too.
//!
//! The analytic relaxed MP2 α (`mp2_polarizability_analytic`) builds no nmo⁴
//! tensor; it charges the pool through the RI-MP2 intermediates
//! (B_ov, V^-1/2 and the amplitudes), x_ov, and b_full with the chunk and the AO
//! source it is streamed from.
//!
//! # Artifact hypothesis (stated before measuring)
//!
//! If the charge is REAL, a pool whose free room is just under that peak must
//! refuse, naming the CPHF plane. If the charge is DECORATION (inert, or a
//! token amount), the same pool admits, because the only other plane on the
//! path (the AO 3-index tensor, charged by its own source) fits in the room
//! left. The predictions differ, so the test can tell them apart.
//! `the_dynamic_path_admits_at_exactly_its_peak` is the reachability guard
//! that the refusal is not just a pool too small for anything.

use ferric_core::memory::pool::{clear_global, install_global, reserve_global, MemoryPool};
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mp2::cpks_polar::{
    bse_gate0_residuals, dynamic_cphf_alpha_iw, mp2_polarizability_analytic,
};
use ferric_mp2::rimp2::RiMp2Config;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_testkit::pool::CleanSlot;

const AMPLE: usize = 64_000_000_000;
const OMEGA: f64 = 0.5;

struct Fixture {
    mol: Molecule,
    obs: PreparedBasis,
    dfbs: PreparedBasis,
    bounds: SchwarzBounds,
    rhf: ferric_scf::ScfResult,
}

/// water/STO-3G + cc-pVDZ-RI (nmo = 7).
fn fixture() -> Fixture {
    let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").expect("water.xyz");
    let bs = ferric_core::basis::bundled("sto-3g").expect("sto-3g");
    let dfbs_set = ferric_core::basis::bundled("cc-pvdz-ri").expect("cc-pvdz-ri");
    let obs = PreparedBasis::new(&mol, &bs).expect("prepared obs");
    let dfbs = PreparedBasis::new(&mol, &dfbs_set).expect("prepared dfbs");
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
        bounds,
        rhf,
    }
}

impl Fixture {
    fn nmo(&self) -> usize {
        self.obs.nbasis()
    }
    fn nmo4_bytes(&self) -> usize {
        self.nmo().pow(4) * 8
    }
    fn b_full_bytes(&self) -> usize {
        self.dfbs.nbasis() * self.nmo() * self.nmo() * 8
    }
    /// MEASURED pool high-water of `compute_b_full_mo` alone (the AO 3-index
    /// tensor, charged by its own source). Every CPHF path calls it while its
    /// own reservation is outstanding, so a held charge stacks on top of this.
    fn ao_path_peak(&self) -> usize {
        let pool = MemoryPool::with_capacity_bytes(AMPLE);
        install_global(pool.clone());
        let b = ferric_mp2::oo_rimp2::compute_b_full_mo(
            &self.obs,
            &self.dfbs,
            Operator::coulomb(),
            self.rhf.mos_r(),
        );
        clear_global();
        b.expect("b_full");
        pool.peak_bytes()
    }
    /// The TDHF path's true peak: Gram + tensor + b_full.
    fn dynamic_peak(&self) -> usize {
        2 * self.nmo4_bytes() + self.b_full_bytes()
    }
    fn run_dynamic(&self) -> Result<[[f64; 3]; 3], ferric_core::FerricError> {
        dynamic_cphf_alpha_iw(
            &ParallelContext::default(),
            &self.mol,
            &self.obs,
            &self.dfbs,
            Operator::coulomb(),
            &self.rhf,
            OMEGA,
        )
    }
    /// What the relaxed-α path holds across the b_full build, from the shapes:
    /// B_ov, V^-1/2, the amplitudes, x_ov and b_full (no frozen core).
    fn held_bytes(&self) -> usize {
        let nocc = (self.mol.nelec() / 2) as usize;
        let (nov, naux) = (nocc * (self.nmo() - nocc), self.dfbs.nbasis());
        (2 * naux * nov + naux * naux + nov * nov) * 8 + self.b_full_bytes()
    }
    fn run_analytic(&self) -> Result<[[f64; 3]; 3], ferric_core::FerricError> {
        let cfg = RiMp2Config {
            frozen_core: 0,
            ..Default::default()
        };
        mp2_polarizability_analytic(
            &ParallelContext::default(),
            &self.mol,
            &self.obs,
            &self.dfbs,
            Operator::coulomb(),
            &self.bounds,
            &self.rhf,
            &cfg,
        )
        .map(|a| a.tensor)
    }
    fn run_bse_gate0(&self) -> Result<(f64, f64), ferric_core::FerricError> {
        bse_gate0_residuals(
            &ParallelContext::default(),
            &self.mol,
            &self.obs,
            &self.dfbs,
            Operator::coulomb(),
            &self.rhf,
        )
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

fn bits(t: &[[f64; 3]; 3]) -> [[u64; 3]; 3] {
    t.map(|row| row.map(f64::to_bits))
}

/// Inertness anchor: with no pool installed the reservation is inert, and an
/// ample pool changes no bit of α(iω).
#[test]
fn an_ample_pool_does_not_move_dynamic_alpha_one_bit() {
    let _s = CleanSlot::acquire();
    let f = fixture();
    let no_pool = f.run_dynamic().expect("no pool must run");
    let pool = MemoryPool::with_capacity_bytes(AMPLE);
    install_global(pool.clone());
    let with_pool = f.run_dynamic().expect("an ample pool must admit");
    clear_global();
    assert_eq!(bits(&no_pool), bits(&with_pool));
    assert!(no_pool[0][0] > 0.0, "sanity: α_xx(iω) > 0, got {no_pool:?}");
}

/// Composes: free room just under the peak must refuse, naming the CPHF plane.
#[test]
fn a_pool_with_room_just_under_the_peak_refuses() {
    let _s = CleanSlot::acquire();
    let f = fixture();
    let room = f.dynamic_peak() - 1;
    assert!(
        room > f.ao_path_peak(),
        "the room must still fit the AO tensor, or an inert charge would refuse too"
    );
    let pool = MemoryPool::with_capacity_bytes(AMPLE);
    install_global(pool.clone());
    let incumbent = reserve_global("incumbent", AMPLE - room).expect("incumbent");
    let out = f.run_dynamic();
    drop(incumbent);
    clear_global();
    let err = match out {
        Ok(t) => panic!("pool with {room} B free admitted the TDHF plane: {t:?}"),
        Err(e) => e.to_string(),
    };
    assert!(err.contains("dynamic CPHF/TDHF"), "{err}");
}

/// Reachability boundary: room for exactly the CPHF charge plus the AO
/// path's in-core peak (they are outstanding together) admits. One byte less
/// no longer fits the AO tensor's in-core tier beside the charge; the tensor
/// then takes a smaller tier (it is admitted against what the pool has free)
/// and the run gives the same α. The refusal boundary is the CPHF charge
/// itself: `a_pool_with_room_just_under_the_peak_refuses`.
#[test]
fn the_dynamic_path_admits_at_exactly_its_peak() {
    let _s = CleanSlot::acquire();
    let f = fixture();
    let room = f.dynamic_peak() + f.ao_path_peak();
    let full = with_room(room, || f.run_dynamic()).expect("room for the full peak must admit");
    let lean = with_room(room - 1, || f.run_dynamic())
        .expect("one byte under the in-core peak the AO tensor takes a smaller tier");
    for (a, b) in full.iter().flatten().zip(lean.iter().flatten()) {
        assert!(
            (a - b).abs() <= 1e-10 * a.abs().max(1.0),
            "the smaller tier moved alpha: {full:?} vs {lean:?}"
        );
    }
}

/// The BSE gate-0 path is guarded too: room just under its peak refuses.
#[test]
fn the_bse_gate0_path_refuses_just_under_its_peak() {
    let _s = CleanSlot::acquire();
    let f = fixture();
    let room = f.dynamic_peak() - 1;
    assert!(room > f.ao_path_peak());
    let err = match with_room(room, || f.run_bse_gate0()) {
        Ok(r) => panic!("{room} B free admitted the BSE gate-0 plane: {r:?}"),
        Err(e) => e.to_string(),
    };
    assert!(err.contains("BSE gate-0 residuals"), "{err}");
}

/// The relaxed-α path charges what it holds: the high-water is at least the
/// arrays live together while b_full is built, from the shapes. Every
/// reservation is released on return, and an ample pool moves no bit of α.
#[test]
fn the_relaxed_alpha_path_charges_what_it_holds() {
    let _s = CleanSlot::acquire();
    let f = fixture();
    let no_pool = f.run_analytic().expect("no pool must run");
    let pool = MemoryPool::with_capacity_bytes(AMPLE);
    install_global(pool.clone());
    let with_pool = f.run_analytic().expect("ample pool");
    let (outstanding, peak) = (pool.outstanding_bytes(), pool.peak_bytes());
    clear_global();
    assert_eq!(bits(&no_pool), bits(&with_pool));
    assert_eq!(outstanding, 0, "a reservation outlived the call");
    let held = f.held_bytes();
    assert!(
        peak >= held,
        "pool high-water {peak} B < {held} B held together"
    );
}

/// The least room the relaxed-α path is admitted in, bytes.
const RELAXED_ALPHA_LEAST: usize = 170_376;

/// Room for exactly the high-water admits, and so does every smaller room down
/// to [`RELAXED_ALPHA_LEAST`]: the tensors that have a smaller tier or narrower
/// panels take it, and α keeps its bits. One byte less is refused, because no
/// tier or width makes the least plan smaller.
#[test]
fn the_relaxed_alpha_path_is_gated_by_its_least_plan() {
    let _s = CleanSlot::acquire();
    let f = fixture();
    let pool = MemoryPool::with_capacity_bytes(AMPLE);
    install_global(pool.clone());
    let ample = f.run_analytic().expect("ample pool");
    let peak = pool.peak_bytes();
    clear_global();
    let runs = |room: usize| with_room(room, || f.run_analytic());
    if runs(RELAXED_ALPHA_LEAST).is_err() || runs(RELAXED_ALPHA_LEAST - 1).is_ok() {
        let (mut lo, mut hi) = (1, peak);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            match runs(mid) {
                Ok(_) => hi = mid,
                Err(_) => lo = mid + 1,
            }
        }
        panic!("the least room is {hi} B, not {RELAXED_ALPHA_LEAST} B");
    }
    for room in [peak, peak - 1, RELAXED_ALPHA_LEAST] {
        let got = runs(room).unwrap_or_else(|e| panic!("{room} B: {e}"));
        assert_eq!(bits(&ample), bits(&got), "{room} B moved alpha");
    }
}
