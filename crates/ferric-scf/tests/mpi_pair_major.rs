//! The pair-major RI-JK tensor (`ferric_scf::df_pair`) on several MPI ranks.
//!
//! Launch under `mpirun` at np = 1, 2, 3 (the CI `mpi` job does):
//!   OPENBLAS_NUM_THREADS=1 cargo test -p ferric-scf --features mpi \
//!       --test mpi_pair_major --no-run
//!   mpirun -np 2 <path-to-test-binary> --nocapture --test-threads=1
//!
//! Every test compares the world run against a SINGLE-PROCESS reference
//! computed in the same process (a one-rank context, no collectives), so a
//! multi-rank run is checked against the one-rank answer and not only against
//! its sibling ranks (which a uniformly wrong result also satisfies).
//!
//! Without `--features mpi` (or at np 1) the world is one rank and every
//! comparison is exact by construction.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::df_pair::{
    pair_major_count_for_test, pair_major_rotated_count_for_test, PairMajor,
};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ndarray::Array2;

const AUX: &str = "def2-universal-jkfit";
const WATER: &str = "3\nH2O\nO 0 0 0\nH 0 0.7572 0.5868\nH 0 -0.7572 0.5868\n";
/// Two waters 6 Å apart: a 1e-5 Schwarz screen drops intermolecular pairs.
const TWO_WATERS: &str = "6\n\n\
    O 0.000 0.000 0.117\nH 0.000 0.757 -0.467\nH 0.000 -0.757 -0.467\n\
    O 6.000 0.000 0.117\nH 6.000 0.757 -0.467\nH 6.000 -0.757 -0.467\n";

/// `(max, min)` of `v` over the ranks (both `v` on one rank).
fn extremes(ctx: &ParallelContext, v: f64) -> (f64, f64) {
    ctx.all_reduce_extremes(v)
}

/// A converged RI-JK RHF energy at the DEFAULT RI-J precision (unset key:
/// f32 for an energy task, which only the aux-major route honours), and how
/// many set-ups on this thread took the pair route, how many of them on
/// rotated shells.
fn ri_jk_rhf(ctx: &ParallelContext, mol: &Molecule, obs: &PreparedBasis) -> (f64, usize, usize) {
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, obs).unwrap();
    let cfg = RhfConfig::default()
        .with_df_j_aux(AUX)
        .with_df_k_aux(AUX)
        .with_density_conv(1e-9)
        .with_max_iter(100);
    let (taken0, rot0) = (
        pair_major_count_for_test(),
        pair_major_rotated_count_for_test(),
    );
    let res = solve_rhf(ctx, mol, obs, op, &bounds, &cfg).unwrap();
    assert!(res.converged, "the RI-JK RHF did not converge");
    (
        res.energy,
        pair_major_count_for_test() - taken0,
        pair_major_rotated_count_for_test() - rot0,
    )
}

/// The Part-1 regression of the MPI pair-major work: an RI-JK RHF at default
/// settings gave a different energy on 2+ ranks than on one (water/cc-pVDZ:
/// 6.3e-7 Ha, C12H26/cc-pVDZ 2.3e-6 Ha), because one rank took the pair-major
/// route (f64 RI-J whatever was asked) and several the aux-major one, which
/// honours the default f32 RI-J request. The route, and with it the RI-J
/// precision, must not depend on the rank count.
///
/// Asserts, for water on a segmented basis (def2-SVP) and a generally
/// contracted one with the contraction rotation on (cc-pVDZ, the unset
/// `gc_rotation` = auto): the world energy equals the one-rank energy to
/// 1e-10 Ha (the two differ only in how the bands' partial J and K are summed,
/// ~1e-14 Ha measured), every rank agrees to the bit, and every rank took
/// the pair route (on rotated shells for cc-pVDZ).
#[test]
fn mpi_pair_major_rhf_energy_matches_one_rank() {
    let world = ParallelContext::default();
    let one = ParallelContext::for_rank(0, 1);
    let mol = Molecule::parse_xyz(WATER, 0, 1).unwrap();
    for (name, rotated) in [("def2-svp", false), ("cc-pvdz", true)] {
        let obs = PreparedBasis::new(&mol, &basis::bundled(name).unwrap()).unwrap();
        let (e_one, taken_one, _) = ri_jk_rhf(&one, &mol, &obs);
        let (e_world, taken, rot) = ri_jk_rhf(&world, &mol, &obs);
        let (hi, lo) = extremes(&world, e_world);
        let (t_hi, t_lo) = extremes(&world, taken as f64);
        let (_, r_lo) = extremes(&world, rot as f64);
        eprintln!(
            "[{name}] rank {}/{}: E(world) = {e_world:.15} E(1 rank) = {e_one:.15} \
             diff {:.3e} pair set-ups {taken} (rotated {rot})",
            world.rank,
            world.size,
            e_world - e_one
        );
        assert!(
            taken_one >= 1,
            "{name}: the one-rank run did not take the pair route"
        );
        assert!(
            t_lo >= 1.0,
            "{name}: some rank did not take the pair route (min {t_lo}, max {t_hi} set-ups)"
        );
        if rotated {
            assert!(
                r_lo >= 1.0,
                "{name}: some rank's pair tensor was not on rotated shells"
            );
        }
        assert!(
            hi == lo,
            "{name}: the ranks disagree ({lo:.15} .. {hi:.15})"
        );
        assert!(
            (e_world - e_one).abs() <= 1e-10,
            "{name}: {} ranks give {e_world:.15}, one rank {e_one:.15} ({:.3e} Ha)",
            world.size,
            e_world - e_one
        );
    }
}

/// `|B|` of a pair-major tensor as a dense `(naux, n, n)` array, from its
/// stored columns (a tensor holding every aux row): the scale of a
/// reassociation error.
fn dense_abs(t: &PairMajor) -> ndarray::Array3<f64> {
    let (n, naux) = (t.nao(), t.naux());
    let mut b = ndarray::Array3::<f64>::zeros((naux, n, n));
    for mu in 0..n {
        for (k, &nu) in t.layout().partners(mu).iter().enumerate() {
            for (p, v) in t.column_for_test(mu, k).iter().enumerate() {
                b[(p, mu, nu as usize)] = v.abs();
            }
        }
    }
    b
}

/// `γ_m = m u / (1 − m u)` (Higham, Accuracy and Stability, eq. 3.8).
fn gamma(m: usize) -> f64 {
    let mu = m as f64 * f64::EPSILON / 2.0;
    mu / (1.0 - mu)
}

/// A deterministic, non-orthogonal occupied factor with mixed signs.
fn factor(n: usize, m: usize) -> Array2<f64> {
    Array2::from_shape_fn((n, m), |(i, j)| {
        let x = ((i * 7 + j * 13 + 3) % 17) as f64 / 17.0 - 0.45;
        x * (1.0 + 0.1 * j as f64)
    })
}

/// The distributed pair-major builder against the single-process one, for
/// water on def2-SVP and on cc-pVDZ (both unrotated here: the bit-for-bit
/// check reads stored columns), two waters 6 Å apart under a 1e-5 screen so
/// pairs are dropped.
///
/// * Every held column of every rank is the single-process column's rows
///   `[p0, p1)` BIT FOR BIT: each column is filled and dressed by one
///   `DTRMM` of the same shape on either route, and rank 0's `L⁻¹` is
///   broadcast.
/// * J and K, each rank's band partial summed over the ranks, equal the
///   single-process J and K within `2 γ_N` times the sum of |terms| (any two
///   evaluation orders of a sum, Higham Thm 3.1): `N = n² + naux` for J
///   (the per-μ fold of `g`, then a dot over P) and `N = |sig|_max + naux ·
///   nocc` for K (the half transform over `sig(μ)`, then the reduction over
///   (P, i)), the |terms| from the dense `|B|`, `|D|` and `|C|`. At np 1
///   both are the same code on the same data, so they must be bitwise.
#[test]
fn mpi_pair_major_distributed_jk_matches_one_process() {
    let world = ParallelContext::default();
    let mol = Molecule::parse_xyz(TWO_WATERS, 0, 1).unwrap();
    let op = Operator::coulomb();
    for name in ["def2-svp", "cc-pvdz"] {
        let obs = PreparedBasis::new(&mol, &basis::bundled(name).unwrap()).unwrap();
        let dfbs = PreparedBasis::new(&mol, &basis::bundled(AUX).unwrap()).unwrap();
        let v = ferric_integrals::threeindex::coulomb_metric_2c(op, &dfbs).unwrap();
        let linv = ferric_core::linalg::cholesky_inverse_lower(&v).unwrap();
        let q = ferric_integrals::three_index_source::pair_screen::aux_schwarz_max(&v);
        let screen = (q, 1e-5);
        let serial = PairMajor::build(op, &obs, &dfbs, &linv, screen, None, usize::MAX)
            .unwrap()
            .expect("fits");
        let dist = PairMajor::build_on(&world, op, (&obs, &dfbs), &linv, screen, None, usize::MAX)
            .unwrap()
            .expect("fits");
        let (n, naux) = (serial.nao(), serial.naux());
        let (p0, p1) = dist.rows();
        assert_eq!((p0, p1), world.aux_band(naux), "{name}: rows held");
        assert!(
            serial.layout().stored() < n * n,
            "{name}: the screen dropped nothing"
        );
        let mut cols = 0usize;
        for mu in 0..n {
            for k in 0..serial.layout().partners(mu).len() {
                let (want, got) = (
                    &serial.column_for_test(mu, k)[p0..p1],
                    dist.column_for_test(mu, k),
                );
                assert!(
                    want.iter()
                        .zip(got)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "{name}: rank {} column ({mu}, {k}) differs from the one-process rows",
                    world.rank
                );
                cols += 1;
            }
        }
        let c = factor(n, 5);
        let d = c.dot(&c.t());
        let jk = |t: &PairMajor| {
            let (mut j, mut k) = (Array2::<f64>::zeros((n, n)), Array2::zeros((n, n)));
            t.build_j(&d, &mut j).unwrap();
            t.build_k_occ(&c, &mut k).unwrap();
            (j, k)
        };
        let (j1, k1) = jk(&serial);
        let (mut j, mut k) = jk(&dist);
        world.all_reduce_sum_array(&mut j);
        world.all_reduce_sum_array(&mut k);
        // Reference scales.
        let b = dense_abs(&serial);
        let (ad, ac) = (d.mapv(f64::abs), c.mapv(f64::abs));
        let (mut ja, mut ka) = (Array2::<f64>::zeros((n, n)), Array2::<f64>::zeros((n, n)));
        for p in 0..naux {
            let bp = b.index_axis(ndarray::Axis(0), p);
            let g: f64 = bp.iter().zip(ad.iter()).map(|(x, y)| x * y).sum();
            ja.scaled_add(g, &bp);
            let m = bp.dot(&ac);
            ka += &m.dot(&m.t());
        }
        let nsig = (0..n)
            .map(|mu| serial.layout().partners(mu).len())
            .max()
            .unwrap();
        let (gj, gk) = (
            2.0 * gamma(n * n + naux),
            2.0 * gamma(nsig + naux * c.ncols()),
        );
        let (mut worst_j, mut worst_k) = (0.0f64, 0.0f64);
        for ((x, y), s) in j.iter().zip(j1.iter()).zip(ja.iter()) {
            assert!(
                (x - y).abs() <= gj * s,
                "{name}: J off by {:e} > bound {:e}",
                (x - y).abs(),
                gj * s
            );
            worst_j = worst_j.max((x - y).abs());
        }
        for ((x, y), s) in k.iter().zip(k1.iter()).zip(ka.iter()) {
            assert!(
                (x - y).abs() <= gk * s,
                "{name}: K off by {:e} > bound {:e}",
                (x - y).abs(),
                gk * s
            );
            worst_k = worst_k.max((x - y).abs());
        }
        if world.size == 1 {
            assert!(
                j == j1 && k == k1,
                "{name}: one rank must reproduce the one-process J and K bitwise"
            );
        }
        eprintln!(
            "[{name}] rank {}/{}: rows [{p0}, {p1}) of {naux}, {cols} columns bitwise; \
             max|dJ| {worst_j:.2e} (bound scale {:.2e}), max|dK| {worst_k:.2e} (bound scale {:.2e})",
            world.rank,
            world.size,
            gj * ja.iter().fold(0.0f64, |m, v| m.max(*v)),
            gk * ka.iter().fold(0.0f64, |m, v| m.max(*v)),
        );
    }
}
