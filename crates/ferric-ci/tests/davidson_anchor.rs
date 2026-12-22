//! Regression anchors for the CI Davidson schedule (incremental projected
//! matrix, restart without a sigma call, fixed-order parallel reductions).
//!
//! The reference numbers were recorded from the serial Davidson of origin/main
//! 37c375c42 (projected matrix rebuilt every iteration, a sigma call for the
//! collapsed Ritz vector). The new schedule does the same arithmetic up to the
//! summation order of the long dot products, so the energy and the CI vector
//! must agree to 1e-12 and the iteration count exactly while no restart
//! happens.
//!
//! The CI vector is compared through two fixed pseudo-random projections
//! `|c · w|` (the overall sign of an eigenvector is arbitrary): a vector that
//! moved by `δ` moves each projection by about `δ`. The projections are taken
//! with the RHF orbital phases fixed by `fix_mo_phases`; without it they
//! measure which signs the SCF's eigensolver returned. The energies and
//! iteration counts are the 37c375c42 recordings; the projections were
//! re-recorded under the phase convention on 2026-12-06 (batch tip 32373bd82)
//! after the shared DIIS commutator (4239e145c) flipped some orbital signs:
//! tip vs that commit reverted, the RHF energy moved 5.7e-14 Ha, the CAS-CI
//! energies ≤2.8e-14 Ha and the sorted |c| ≤3e-15, the raw projections by up
//! to 1.3e-3, and the phase-fixed projections by ≤4.4e-16 (fix-testfix probe).
//!
//! The recorded numbers come from one machine and OpenBLAS build. By default
//! the comparison uses the CROSS-MACHINE bars: energy to 1e-10 Ha,
//! projections to 1e-8, iterations within one. Derivation: another CPU or
//! BLAS build reorders the long sums, which can move the point where the
//! residual crosses `conv_thresh` = 1e-9 by an iteration; two solves that
//! both stop at residual r < 1e-9 hold eigenvectors within r/Δ of the exact
//! one (Δ, the gap to the next root of the M_s = 0 sector, is the lowest
//! excitation of water, singlet or triplet, about 7 eV ≈ 0.26 Ha, so
//! r/Δ < 4e-9 ≤ 1e-8) and energies within r²/Δ ≪ 1e-10. The bar 1e-10 Ha is the
//! same-root bar `check_same_root` already uses. A schedule defect (a dropped
//! or stale entry of the incremental projected matrix, a wrong collapse) moves
//! the energy by far more. Set `FERRIC_DAVIDSON_BIT_EXACT=1` for the original
//! refactor bars (1e-12 and the exact iteration count): the check to run on
//! the machine that recorded the anchors.
//!
//! Mutations in the solver ferric-ci had before `ferric_solve` (its
//! `push_column` and `dot` are now `Subspace::project_image` and
//! `VecHistory::dots_with`), seen to fail at the default bars on the
//! phase-fixed anchors (2026-12-06): skipping the first row of each new
//! projected-matrix column in `push_column` (`.enumerate().skip(1)`; the
//! sto-3g and 6-31g anchors fail), leaving `G[0][0]` stale at a collapse (the
//! subspace-6 restart does not converge), and an adaptive rayon `sum` in `dot`
//! (the thread-count bit identity fails). Not dividing `Hx` by `‖x‖` at a
//! collapse passes: `x = V y` with orthonormal `V` and unit `y` has norm 1 to
//! rounding, so that mutant changes nothing above the last bits.

use ferric_ci::{run_cas_ci, CasCiConfig, CasCiResult};
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::ScfResult;

const H2O: &str = "3\nH2O\nO 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692\n";

struct Fixture {
    mol: Molecule,
    prep: PreparedBasis,
    rhf: ScfResult,
}

fn fixture(basis: &str) -> Fixture {
    let mol = Molecule::parse_xyz(H2O, 0, 1).unwrap();
    let bs = ferric_core::basis::bundled(basis).unwrap();
    let prep = PreparedBasis::new(&mol, &bs).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let rhf = solve_rhf(
        &ParallelContext::default(),
        &mol,
        &prep,
        op,
        &bounds,
        &RhfConfig::default()
            .with_energy_conv(1e-12)
            .with_density_conv(1e-10),
    )
    .unwrap();
    Fixture {
        mol,
        prep,
        rhf: fix_mo_phases(rhf),
    }
}

/// Sign convention for the RHF orbitals: each column has a positive overlap
/// with a fixed, generic gauge vector `w_μ = 1 + frac(0.618…·(μ+1))`.
///
/// Why: a CI coefficient changes sign with every active orbital whose sign
/// flips an odd number of its occupations, so the projections `|c · w|`
/// depend on the orbital phases the SCF happens to return. A last-bit change
/// in the converged Fock (the shared DIIS commutator, 4239e145c, moved this
/// water RHF energy by 6e-14 Ha) can flip an eigenvector's sign from LAPACK and
/// so move the projections at O(1e-3) with the physics unchanged. Using a generic
/// `w` instead of "largest coefficient positive" avoids the ties of
/// symmetry-related AOs (a b₂ orbital has equal-magnitude H coefficients);
/// the smallest `|C_μj w_μ|` sum is asserted far from zero so that rounding
/// cannot pick the sign.
fn fix_mo_phases(mut rhf: ScfResult) -> ScfResult {
    let n = rhf.mos_alpha.nrows();
    let w: Vec<f64> = (0..n)
        .map(|mu| 1.0 + ((mu as f64 + 1.0) * 0.618_033_988_749_895).fract())
        .collect();
    for mut col in rhf.mos_alpha.columns_mut() {
        let d: f64 = col.iter().zip(&w).map(|(c, w)| c * w).sum();
        assert!(
            d.abs() > 1e-6,
            "gauge overlap {d:e} too small to fix a phase"
        );
        if d < 0.0 {
            col.mapv_inplace(|x| -x);
        }
    }
    rhf
}

fn run(f: &Fixture, n_active: usize, nel: usize, start: usize, max_sub: usize) -> CasCiResult {
    run_cas_ci(
        &f.mol,
        &f.prep,
        &f.rhf,
        CasCiConfig {
            n_active,
            n_elec_active: (nel, nel),
            active_start: start,
            max_subspace: max_sub,
            ..Default::default()
        },
    )
    .unwrap()
}

/// Two fixed unit vectors of length `n` (xorshift), for `|c · w|`.
fn projections(c: &[f64]) -> [f64; 2] {
    let mut out = [0.0; 2];
    for (k, seed) in [0x9E37_79B9_7F4A_7C15u64, 0xD1B5_4A32_D192_ED03]
        .iter()
        .enumerate()
    {
        let mut x = *seed;
        let w: Vec<f64> = (0..c.len())
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x >> 11) as f64 / (1u64 << 53) as f64 - 0.5
            })
            .collect();
        let nw = w.iter().map(|v| v * v).sum::<f64>().sqrt();
        out[k] = (c.iter().zip(&w).map(|(a, b)| a * b).sum::<f64>() / nw).abs();
    }
    out
}

/// A recorded origin/main result: energy, iterations, the two projections.
struct Anchor {
    e: f64,
    iters: usize,
    p: [f64; 2],
}

/// `(energy bar, projection bar, iteration slack)`: the refactor bars under
/// `FERRIC_DAVIDSON_BIT_EXACT=1`, else the cross-machine ones (module doc).
fn bars() -> (f64, f64, usize) {
    if std::env::var("FERRIC_DAVIDSON_BIT_EXACT").is_ok_and(|v| v == "1") {
        (1e-12, 1e-12, 0)
    } else {
        (1e-10, 1e-8, 1)
    }
}

fn check(tag: &str, r: &CasCiResult, a: &Anchor) {
    let p = projections(&r.ci_vector);
    println!(
        "ANCHOR {tag}: e={:.17e} iters={} conv={} p0={:.17e} p1={:.17e}",
        r.e_total, r.iterations, r.converged, p[0], p[1]
    );
    let (e_bar, p_bar, it_slack) = bars();
    assert!(r.converged, "{tag}: not converged");
    assert!(
        (r.e_total - a.e).abs() < e_bar,
        "{tag}: e {} vs {} (bar {e_bar:e})",
        r.e_total,
        a.e
    );
    assert!(
        r.iterations.abs_diff(a.iters) <= it_slack,
        "{tag}: iteration count moved: {} vs recorded {} (slack {it_slack})",
        r.iterations,
        a.iters
    );
    for k in 0..2 {
        assert!(
            (p[k] - a.p[k]).abs() < p_bar,
            "{tag}: projection {k} {} vs {} (bar {p_bar:e})",
            p[k],
            a.p[k]
        );
    }
}

/// Same root as the unrestarted solve: energy to 1e-10 Ha, vector to the
/// convergence threshold (the solve stops at residual 1e-9, so the vectors
/// of two different schedules agree only to that order).
fn check_same_root(tag: &str, r: &CasCiResult, full: &CasCiResult) {
    let (p, q) = (projections(&r.ci_vector), projections(&full.ci_vector));
    println!(
        "RESTART {tag}: e={:.17e} iters={} conv={} de={:.2e} dp=({:.2e},{:.2e})",
        r.e_total,
        r.iterations,
        r.converged,
        r.e_total - full.e_total,
        p[0] - q[0],
        p[1] - q[1]
    );
    assert!(r.converged, "{tag}: not converged");
    assert!(
        (r.e_total - full.e_total).abs() < 1e-10,
        "{tag}: other root"
    );
    let overlap: f64 = r
        .ci_vector
        .iter()
        .zip(&full.ci_vector)
        .map(|(a, b)| a * b)
        .sum();
    assert!(1.0 - overlap.abs() < 1e-12, "{tag}: overlap {overlap}");
}

/// H2O/STO-3G full FCI (441 dets) and frozen-core CAS(8e,6o) (225 dets): no
/// restart at the default subspace.
#[test]
fn sto3g_matches_the_serial_davidson() {
    let f = fixture("sto-3g");
    check(
        "fci_sto3g",
        &run(&f, 7, 5, 0, 50),
        &Anchor {
            e: -7.501_257_826_639_601_94e1,
            iters: 13,
            p: [6.321_547_511_354_004_56e-2, 4.347_244_218_848_782_95e-3],
        },
    );
    let full = run(&f, 6, 4, 1, 50);
    check(
        "cas8e6o_sto3g",
        &full,
        &Anchor {
            e: -7.501_250_017_925_264_05e1,
            iters: 13,
            p: [8.281_135_268_088_198_05e-2, 3.005_628_060_080_600_34e-2],
        },
    );
    // Subspace 4 forces a collapse every few iterations (origin/main: 15
    // iterations, same root).
    check_same_root("cas8e6o_sto3g_sub4", &run(&f, 6, 4, 1, 4), &full);
}

/// H2O/6-31G CAS(8e,10o): 44 100 determinants, so the long-vector kernels
/// run over many chunks.
#[test]
fn many_chunks_match_the_serial_davidson() {
    let f = fixture("6-31g");
    let full = run(&f, 10, 4, 1, 50);
    check(
        "cas8e10o_631g",
        &full,
        &Anchor {
            e: -7.607_306_191_540_601_50e1,
            iters: 18,
            p: [4.380_194_420_321_401_40e-3, 1.456_114_990_297_535_49e-3],
        },
    );
    // origin/main: 20 iterations at subspace 6.
    check_same_root("cas8e10o_631g_sub6", &run(&f, 10, 4, 1, 6), &full);
}

/// The energy and the CI vector are bit-identical across rayon thread counts
/// (with or without restarts).
#[test]
fn bit_identical_across_thread_counts() {
    let f = fixture("6-31g");
    for max_sub in [50, 6] {
        let solve = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| run(&f, 10, 4, 1, max_sub))
        };
        let (a, b) = (solve(1), solve(5));
        assert_eq!(
            a.e_total.to_bits(),
            b.e_total.to_bits(),
            "max_sub {max_sub}: energy"
        );
        assert_eq!(a.iterations, b.iterations);
        assert!(
            a.ci_vector
                .iter()
                .zip(&b.ci_vector)
                .all(|(x, y)| x.to_bits() == y.to_bits()),
            "max_sub {max_sub}: CI vector differs between 1 and 5 threads"
        );
    }
}
