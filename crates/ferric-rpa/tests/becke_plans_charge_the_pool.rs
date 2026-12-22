//! The Becke per-atom polarizability drivers debit the shared pool for
//! EXACTLY their frequency-loop plan, written out here from the shapes:
//! static closed shell (R2: one serial frequency, no eigensolve planes, no
//! per-worker pairs) and dynamic open shell (R5: BOTH spins' resident
//! intermediates and BOTH spins' per-frequency `b_scaled`, in one figure).
//!
//! Each driver runs under an installed pool of ample capacity with an ample
//! explicit budget; the pool's high-water mark is then the largest charge
//! held during the call. For water/cc-pVDZ that is the driver's own plan:
//! the RI build's AO-tensor charge (naux·nao² ≈ 0.4 MB) is released before
//! the plan is committed and is far smaller than the grid phase.
//!
//! Mutations this catches: dropping the second spin from the open-shell
//! shape (`novs = [max]`), or dropping/adding any resident row. It does NOT
//! catch charging the static path at more than one frequency: on water the
//! grid phase is larger than eight frequencies' scratch, so the max hides it.
//!
//! ONE test: the pool is process-global, so a concurrent test in this binary
//! would see it.

use ferric_core::basis;
use ferric_core::memory::pool::{clear_global, install_global, MemoryPool};
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_rpa::budget::{effective_dipole_band_width, estimate_grid_bytes, GridEstimateShape};
use ferric_rpa::properties::{
    dipole_band_width_for_test, pdep_polarizability_becke, pdep_polarizability_becke_dynamic,
    response_kernel_scratch_elems,
};
use ferric_rpa::PdepRpaConfig;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;

const F64: usize = 8;
const AMPLE: usize = 1 << 36;
const THREADS: usize = 4;

/// The plan, written from the shapes: resident RI intermediates per spin
/// (`b_ov` + `v_inv_sqrt`), the bra/ket vectors `(natoms+1)·3·Σnov`, the
/// grid arrays (`5·npts`), then the larger of the grid accumulation and
/// `width` per-frequency scratch sets.
fn expected_plan(
    naux: usize,
    novs: &[usize],
    natoms: usize,
    nbf: usize,
    npts: usize,
    width: usize,
) -> usize {
    let nov: usize = novs.iter().sum();
    let resident = naux * nov + novs.len() * naux * naux + (natoms + 1) * 3 * nov + 5 * npts;
    let band = effective_dipole_band_width(
        dipole_band_width_for_test(natoms, nbf, AMPLE, THREADS),
        npts,
    );
    let grid = estimate_grid_bytes(GridEstimateShape {
        npts,
        nbf,
        natoms,
        dipole_band_width: band,
        n_workers: THREADS,
    });
    let scratch = width * response_kernel_scratch_elems(naux, novs) * F64;
    resident * F64 + grid.max(scratch)
}

fn charged<T>(f: impl FnOnce() -> T) -> usize {
    let pool = MemoryPool::with_capacity_bytes(AMPLE);
    install_global(pool.clone());
    let out = f();
    clear_global();
    drop(out);
    pool.peak_bytes()
}

#[test]
fn becke_drivers_charge_exactly_their_plan() {
    let xyz = "3\nh2o\nO 0 0 0.117790\nH 0 0.755453 -0.471161\nH 0 -0.755453 -0.471161\n";
    let obs_bs = basis::bundled("cc-pvdz").unwrap();
    let dfbs_bs = basis::bundled("cc-pvdz-ri").unwrap();
    let op = Operator::coulomb();
    let cfg = PdepRpaConfig {
        memory_budget_bytes: Some(AMPLE),
        ..Default::default()
    };
    let freqs = [0.0, 0.25, 0.5, 1.0, 2.0];

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(THREADS)
        .build()
        .unwrap();
    pool.install(|| {
        // Static, closed shell.
        let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
        let obs = PreparedBasis::new(&mol, &obs_bs).unwrap();
        let dfbs = PreparedBasis::new(&mol, &dfbs_bs).unwrap();
        let ctx = ParallelContext::default();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let rhf = solve_rhf(&ctx, &mol, &obs, op, &bounds, &RhfConfig::default()).unwrap();
        let (naux, nbf, natoms) = (dfbs.nbasis(), obs.nbasis(), mol.atoms.len());
        let npts = ferric_dft::grid::build_atomic_grid(
            &mol,
            &ferric_dft::grid::AtomicGridConfig::default(),
        )
        .len();
        let got = charged(|| {
            pdep_polarizability_becke(&mol, &obs, &obs_bs, &dfbs, &rhf, op, &cfg).unwrap()
        });
        let want = expected_plan(naux, &[5 * (nbf - 5)], natoms, nbf, npts, 1);
        assert_eq!(got, want, "static closed-shell Becke charge");

        // Dynamic, open shell (H2O+ doublet: 5 alpha, 4 beta occupied).
        let mol = Molecule::parse_xyz(xyz, 1, 2).unwrap();
        let obs = PreparedBasis::new(&mol, &obs_bs).unwrap();
        let dfbs = PreparedBasis::new(&mol, &dfbs_bs).unwrap();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let uhf =
            ferric_scf::uhf::solve_uhf(&ctx, &mol, &obs, &bounds, &RhfConfig::default()).unwrap();
        let got = charged(|| {
            pdep_polarizability_becke_dynamic(&mol, &obs, &obs_bs, &dfbs, &uhf, op, &cfg, &freqs)
                .unwrap()
        });
        let novs = [5 * (nbf - 5), 4 * (nbf - 4)];
        let want = expected_plan(naux, &novs, natoms, nbf, npts, freqs.len());
        assert_eq!(got, want, "dynamic open-shell Becke charge");
    });
}
