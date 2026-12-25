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
use ferric_scf::df_aux_dist::aux_distributed_count_for_test;
use ferric_scf::df_j::RiJPrecision;
use ferric_scf::df_pair::{
    override_pair_layout_for_test, pair_major_count_for_test, pair_major_rotated_count_for_test,
    PairMajor,
};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ndarray::Array2;

#[path = "common/watchdog.rs"]
mod watchdog;
use watchdog::Watchdog;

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

/// What one converged RI-JK RHF reports.
struct Run {
    energy: f64,
    /// Set-ups on this thread that took the pair route, and of those on
    /// rotated shells.
    pair: usize,
    rotated: usize,
    /// Set-ups that built the aux-major tensors from one distributed fill.
    aux_distributed: usize,
    /// The RI-J storage precision the energy was built from.
    ri_j: RiJPrecision,
    /// The certificate's `ri-j` detail (stored and requested precision).
    ri_j_detail: String,
}

/// A converged RI-JK RHF at the RI-J precision `request` (`None`: the unset
/// key, f64 beside a fitted K).
fn ri_jk_rhf_at(
    ctx: &ParallelContext,
    mol: &Molecule,
    obs: &PreparedBasis,
    request: Option<RiJPrecision>,
) -> Run {
    ri_jk_rhf_within(ctx, mol, obs, request, 0)
}

/// [`ri_jk_rhf_at`] with a 3-index budget of `budget_bytes` (0: the default).
fn ri_jk_rhf_within(
    ctx: &ParallelContext,
    mol: &Molecule,
    obs: &PreparedBasis,
    request: Option<RiJPrecision>,
    budget_bytes: usize,
) -> Run {
    ri_jk_rhf_with(ctx, mol, obs, ri_jk_config(request, budget_bytes))
}

/// The RI-JK RHF configuration of [`ri_jk_rhf_within`].
fn ri_jk_config(request: Option<RiJPrecision>, budget_bytes: usize) -> RhfConfig {
    let mut cfg = RhfConfig::default()
        .with_df_j_aux(ferric_scf::options::AuxBasis::parse(AUX).unwrap())
        .with_df_k_aux(ferric_scf::options::AuxBasis::parse(AUX).unwrap())
        .with_density_conv(1e-9)
        .with_max_iter(100);
    cfg.three_index_budget_bytes = budget_bytes;
    if let Some(p) = request {
        cfg = cfg.with_ri_j_precision(p);
    }
    cfg
}

/// A converged RHF under `cfg` (an RI-JK one) and what it reports.
fn ri_jk_rhf_with(
    ctx: &ParallelContext,
    mol: &Molecule,
    obs: &PreparedBasis,
    cfg: RhfConfig,
) -> Run {
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, obs).unwrap();
    let (taken0, rot0, aux0) = (
        pair_major_count_for_test(),
        pair_major_rotated_count_for_test(),
        aux_distributed_count_for_test(),
    );
    let res = solve_rhf(ctx, mol, obs, op, &bounds, &cfg).unwrap();
    assert!(res.converged, "the RI-JK RHF did not converge");
    let ri_j_detail = ferric_scf::certificate::scf_certificate(mol, &res, &cfg)
        .approximations
        .iter()
        .find(|a| a.name == "ri-j")
        .map(|a| a.detail.clone())
        .expect("the certificate names RI-J");
    Run {
        ri_j_detail,
        energy: res.energy,
        pair: pair_major_count_for_test() - taken0,
        rotated: pair_major_rotated_count_for_test() - rot0,
        aux_distributed: aux_distributed_count_for_test() - aux0,
        ri_j: res.ri_j_precision().expect("RI-J was density-fitted"),
    }
}

/// [`ri_jk_rhf_at`] at the DEFAULT RI-J precision: the energy, and how many
/// set-ups took the pair route, how many of them on rotated shells.
fn ri_jk_rhf(ctx: &ParallelContext, mol: &Molecule, obs: &PreparedBasis) -> (f64, usize, usize) {
    let r = ri_jk_rhf_at(ctx, mol, obs, None);
    (r.energy, r.pair, r.rotated)
}

/// The Part-1 regression of the MPI pair-major work: an RI-JK RHF at default
/// settings gave a different energy on 2+ ranks than on one (water/cc-pVDZ:
/// 6.3e-7 Ha, C12H26/cc-pVDZ 2.3e-6 Ha), because one rank took the pair-major
/// route (f64 RI-J whatever was asked) and several the aux-major one, which
/// honours an f32 RI-J request. The route, and with it the RI-J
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

/// The sums of |terms| of J and K on the tensor's own (stored) shells, from
/// the dense `|B|` of `t` (every aux row), an elementwise bound `ad ≥ |D|`
/// and `ac ≥ |C|` on those shells: `Σ_P |B_P| (Σ |B_P| ad)` and
/// `Σ_P (|B_P| ac)(|B_P| ac)ᵀ`.
fn abs_scales(t: &PairMajor, ad: &Array2<f64>, ac: &Array2<f64>) -> (Array2<f64>, Array2<f64>) {
    let (n, naux) = (t.nao(), t.naux());
    let b = dense_abs(t);
    let (mut ja, mut ka) = (Array2::<f64>::zeros((n, n)), Array2::<f64>::zeros((n, n)));
    for p in 0..naux {
        let bp = b.index_axis(ndarray::Axis(0), p);
        let g: f64 = bp.iter().zip(ad.iter()).map(|(x, y)| x * y).sum();
        ja.scaled_add(g, &bp);
        let m = bp.dot(ac);
        ka += &m.dot(&m.t());
    }
    (ja, ka)
}

/// `(2 γ_N(J), 2 γ_N(K))`: any two evaluation orders of the J and K sums of
/// `t` with an `nocc`-column factor differ by at most these times the sums
/// of |terms| (Higham Thm 3.1), `N = n² + naux` for J (the per-μ fold of
/// `g`, then a dot over P) and `N = |sig|_max + naux · nocc` for K (the
/// half transform over `sig(μ)`, then the reduction over (P, i)).
fn reassociation_factors(t: &PairMajor, nocc: usize) -> (f64, f64) {
    let (n, naux) = (t.nao(), t.naux());
    let nsig = (0..n)
        .map(|mu| t.layout().partners(mu).len())
        .max()
        .unwrap();
    (2.0 * gamma(n * n + naux), 2.0 * gamma(nsig + naux * nocc))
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
        let (ja, ka) = abs_scales(&serial, &d.mapv(f64::abs), &c.mapv(f64::abs));
        let (gj, gk) = reassociation_factors(&serial, c.ncols());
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

/// The distributed pair-major tensor on ROTATED shells (cc-pVDZ, the
/// contraction rotation `auto` applies) against the single-process one:
/// J and K in the parent basis, each rank's band partial summed over the
/// ranks, within the bound below; bitwise at np 1.
///
/// Both sides take the same `D' = Tᵀ D T` and `C' = Tᵀ C` (same code, same
/// inputs), so they differ by the reassociation of the rotated-basis sums
/// (`2 γ_N` of their sums of |terms|, [`reassociation_factors`], with
/// `|D'| ≤ |T|ᵀ|D||T|` and `|C'| ≤ |T|ᵀ|C|`), carried to the parent basis by
/// `|T| · |T|ᵀ`, plus the rounding of each side's back transform
/// `T J' Tᵀ` (applied per band partial) and of the sum over the ranks:
/// `γ_{2n + R}` each side, times `|T| S' |T|ᵀ` (`|J'| ≤ S'_J`, `|K'| ≤ S'_K`).
#[test]
fn mpi_pair_major_rotated_jk_matches_one_process() {
    use ferric_integrals::contraction_rotation::RotationLevel;
    let world = ParallelContext::default();
    let mol = Molecule::parse_xyz(TWO_WATERS, 0, 1).unwrap();
    let op = Operator::coulomb();
    let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled(AUX).unwrap()).unwrap();
    let v = ferric_integrals::threeindex::coulomb_metric_2c(op, &dfbs).unwrap();
    let linv = ferric_core::linalg::cholesky_inverse_lower(&v).unwrap();
    let q = ferric_integrals::three_index_source::pair_screen::aux_schwarz_max(&v);
    for level in [RotationLevel::Rot1, RotationLevel::Ogc] {
        let screen = (q, 1e-5);
        let serial = PairMajor::build(op, &obs, &dfbs, &linv, screen, Some(level), usize::MAX)
            .unwrap()
            .expect("fits");
        let dist = PairMajor::build_on(
            &world,
            op,
            (&obs, &dfbs),
            &linv,
            screen,
            Some(level),
            usize::MAX,
        )
        .unwrap()
        .expect("fits");
        assert!(
            serial.is_rotated() && dist.is_rotated(),
            "{level:?}: cc-pVDZ water is not rotated"
        );
        let n = serial.nao();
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
        let t_abs = serial
            .rotation_t_for_test()
            .expect("rotated")
            .mapv(f64::abs);
        let ad = t_abs.t().dot(&d.mapv(f64::abs)).dot(&t_abs);
        let ac = t_abs.t().dot(&c.mapv(f64::abs));
        let (sj, sk) = abs_scales(&serial, &ad, &ac);
        let (gj, gk) = reassociation_factors(&serial, c.ncols());
        let back = 2.0 * gamma(2 * n + world.size);
        let to_parent = |s: &Array2<f64>| t_abs.dot(s).dot(&t_abs.t());
        let (bj, bk) = (to_parent(&sj) * (gj + back), to_parent(&sk) * (gk + back));
        let (mut worst_j, mut worst_k) = (0.0f64, 0.0f64);
        for (what, got, want, bound, worst) in [
            ("J", &j, &j1, &bj, &mut worst_j),
            ("K", &k, &k1, &bk, &mut worst_k),
        ] {
            for ((x, y), b) in got.iter().zip(want.iter()).zip(bound.iter()) {
                assert!(
                    (x - y).abs() <= *b,
                    "{level:?}: {what} off by {:e} > bound {b:e}",
                    (x - y).abs()
                );
                *worst = worst.max((x - y).abs());
            }
        }
        if world.size == 1 {
            assert!(
                j == j1 && k == k1,
                "{level:?}: one rank must reproduce the one-process J and K bitwise"
            );
        }
        eprintln!(
            "[cc-pvdz {level:?}] rank {}/{}: rotated; max|dJ| {worst_j:.2e} (bound scale {:.2e}), \
             max|dK| {worst_k:.2e} (bound scale {:.2e})",
            world.rank,
            world.size,
            bj.iter().fold(0.0f64, |m, v| m.max(*v)),
            bk.iter().fold(0.0f64, |m, v| m.max(*v)),
        );
    }
}

/// `ri_j_precision` on each RI-JK tensor layout, on one rank and on the
/// world: the request is resolved once, before the layout is chosen
/// (`ferric_scf::df_j::resolve_ri_j_precision`), so every layout and rank
/// count stores what it resolves to:
///
/// | layout       | unset | "f32" | "f64" |
/// |--------------|-------|-------|-------|
/// | pair-major   | f64   | f32   | f64   |
/// | aux-major    | f64   | f32   | f64   |
///
/// (unset is f64 because K is fitted too; an explicit "f32" on the pair
/// layout takes K from the pair tensor and J from the f32 aux-major RI-J
/// tensor beside it). Until 2026-11-28 the pair layout stored f64 for every
/// request and the aux layout f32 for the unset key. Water on def2-SVP, the
/// aux-major layout forced with the `FERRIC_DF_LAYOUT=aux` override.
/// Asserts:
///
/// * the stored precision, read from the result (`ScfResult::ri_j_precision`,
///   what the RI-J tensor was built at), not inferred from the energy;
/// * the layout taken (the pair counter; on several ranks the aux-major
///   tensors come from one fill spread over them, `ferric_scf::df_aux_dist`,
///   the aux counter);
/// * unset is "f64" to the bit on each layout;
/// * the layouts agree for each request to 1e-10 Ha (f64: they differ by
///   summation order only, measured ~1e-13; f32: both round each raw
///   integral to the nearest f32 once, unscreened at this size, so they too
///   differ by summation order only);
/// * "f32" is really f32: it moves the energy from "f64" by more than
///   1e-9 Ha and by less than the documented f32 RI-J error bound of 1e-5 Ha
///   (`[scf] ri_j_precision`);
/// * every layout and request gives the world the one-rank energy to
///   1e-10 Ha and the one-rank stored precision, the ranks agreeing bitwise.
#[test]
fn mpi_pair_major_ri_j_precision_is_the_same_on_every_layout() {
    let world = ParallelContext::default();
    let one = ParallelContext::for_rank(0, 1);
    let mol = Molecule::parse_xyz(WATER, 0, 1).unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("def2-svp").unwrap()).unwrap();
    let requests = [None, Some(RiJPrecision::F32), Some(RiJPrecision::F64)];
    let name = |r: Option<RiJPrecision>| r.map_or("unset", |p| p.as_str());
    let mut e_one = std::collections::HashMap::new();
    for pair in [true, false] {
        let route = if pair { "pair" } else { "aux" };
        let _layout = override_pair_layout_for_test(pair);
        for request in requests {
            let want = request.unwrap_or(RiJPrecision::F64);
            let r1 = ri_jk_rhf_at(&one, &mol, &obs, request);
            let rw = ri_jk_rhf_at(&world, &mol, &obs, request);
            let (hi, lo) = extremes(&world, rw.energy);
            let (_, aux_lo) = extremes(&world, rw.aux_distributed as f64);
            eprintln!(
                "[precision] rank {}/{}: {route} {:>5}: stored {} (one rank {}), \
                 E(world) = {:.15} E(1 rank) = {:.15} diff {:.3e}",
                world.rank,
                world.size,
                name(request),
                rw.ri_j,
                r1.ri_j,
                rw.energy,
                r1.energy,
                rw.energy - r1.energy
            );
            assert_eq!(
                r1.ri_j,
                want,
                "{route} {}: one-rank precision",
                name(request)
            );
            assert_eq!(rw.ri_j, want, "{route} {}: world precision", name(request));
            assert_eq!(
                (r1.pair >= 1, rw.pair >= 1),
                (pair, pair),
                "{route} {}: pair layout taken",
                name(request)
            );
            if !pair && world.size > 1 {
                assert!(
                    aux_lo >= 1.0,
                    "aux {}: some rank did not build the aux-major tensors from one \
                     distributed fill",
                    name(request)
                );
            }
            assert!(hi == lo, "{route} {}: the ranks disagree", name(request));
            assert!(
                (rw.energy - r1.energy).abs() <= 1e-10,
                "{route} {}: {} ranks give {:.15}, one rank {:.15}",
                name(request),
                world.size,
                rw.energy,
                r1.energy
            );
            e_one.insert((pair, name(request)), r1.energy);
        }
    }
    let e = |pair: bool, r: &str| e_one[&(pair, r)];
    for pair in [true, false] {
        assert!(
            e(pair, "unset") == e(pair, "f64"),
            "pair={pair}: the unset key must be \"f64\" beside a fitted K"
        );
        let shift = (e(pair, "f32") - e(pair, "f64")).abs();
        assert!(
            shift > 1e-9 && shift <= 1e-5,
            "pair={pair}: f32 RI-J moved the energy {shift:.3e} Ha"
        );
    }
    for r in ["f32", "f64"] {
        assert!(
            (e(true, r) - e(false, r)).abs() <= 1e-10,
            "{r}: pair vs aux {:.3e} Ha",
            e(true, r) - e(false, r)
        );
    }
    eprintln!(
        "[precision] rank {}/{}: f32 - f64 (pair {:.3e}, aux {:.3e}); pair - aux (f32 {:.3e}, f64 {:.3e})",
        world.rank,
        world.size,
        e(true, "f32") - e(true, "f64"),
        e(false, "f32") - e(false, "f64"),
        e(true, "f32") - e(false, "f32"),
        e(true, "f64") - e(false, "f64")
    );
}

/// A metric factor whose shape differs between the ranks (rank `size − 1`
/// passes a `1 × 1` factor, the others the right one) fails the distributed
/// set-up on EVERY rank, before rank 0's factor is broadcast: a broadcast of
/// `naux²` values on one rank and of one on another is a mismatched MPI type
/// signature (truncation error or hang), and the shape check that ran only
/// inside each rank's dressing came after it. At np 1 the one rank's own
/// dressing refuses the factor.
#[test]
fn mpi_pair_major_a_wrong_size_factor_on_one_rank_fails_every_rank() {
    let world = ParallelContext::default();
    let mol = Molecule::parse_xyz(WATER, 0, 1).unwrap();
    let op = Operator::coulomb();
    let obs = PreparedBasis::new(&mol, &basis::bundled("def2-svp").unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled(AUX).unwrap()).unwrap();
    let v = ferric_integrals::threeindex::coulomb_metric_2c(op, &dfbs).unwrap();
    let linv = ferric_core::linalg::cholesky_inverse_lower(&v).unwrap();
    let q = ferric_integrals::three_index_source::pair_screen::aux_schwarz_max(&v);
    let factor = if world.rank + 1 == world.size {
        Array2::<f64>::eye(1)
    } else {
        linv
    };
    let r = PairMajor::build_on(
        &world,
        op,
        (&obs, &dfbs),
        &factor,
        (q, 0.0),
        None,
        usize::MAX,
    );
    let failed = r.is_err();
    let (_, lo) = extremes(&world, f64::from(u8::from(failed)));
    // The refusal is the factor's, not an unrelated planning failure: the
    // injected rank names the factor's shape, every other rank its peer.
    let cause_ok = match &r {
        Ok(_) => false,
        Err(e) if world.rank + 1 == world.size => {
            let e = e.to_string();
            e.contains("metric factor is (1, 1), expected")
        }
        Err(e) => e.to_string().contains("another rank failed"),
    };
    let (_, causes) = extremes(&world, f64::from(u8::from(cause_ok)));
    eprintln!(
        "[factor] rank {}/{}: factor {:?}, set-up {}",
        world.rank,
        world.size,
        factor.dim(),
        match &r {
            Ok(_) => "built".to_string(),
            Err(e) => format!("refused: {e}"),
        }
    );
    assert!(
        lo == 1.0,
        "some rank built a tensor from a mismatched factor"
    );
    assert!(
        causes == 1.0,
        "some rank refused for another reason than the mismatched factor"
    );
}

/// A layout request that differs between the ranks (rank `size − 1` opts
/// out with `FERRIC_DF_LAYOUT=aux`, by the thread-local test hook; the
/// others ask for pair-major) is agreed before any rank declines: every rank
/// takes the aux-major route, none the pair route, the ranks agree to the
/// bit, and the energy is the one-rank aux-major energy to 1e-10 Ha. The
/// watchdog fails the run if the opting-out rank left the others in a vote.
#[test]
fn mpi_pair_major_a_layout_request_one_rank_declines_is_declined_by_every_rank() {
    let _watchdog = Watchdog::start(std::time::Duration::from_secs(300));
    let world = ParallelContext::default();
    let mol = Molecule::parse_xyz(WATER, 0, 1).unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("def2-svp").unwrap()).unwrap();
    let one = {
        let _layout = override_pair_layout_for_test(false);
        ri_jk_rhf_at(&ParallelContext::for_rank(0, 1), &mol, &obs, None)
    };
    let opts_out = world.rank + 1 == world.size;
    let run = {
        let _layout = override_pair_layout_for_test(!opts_out);
        ri_jk_rhf_at(&world, &mol, &obs, None)
    };
    let (hi, lo) = extremes(&world, run.energy);
    let (pair_hi, _) = extremes(&world, run.pair as f64);
    eprintln!(
        "[layout] rank {}/{}: requested {}, E = {:.12} (one rank {:.12}), pair {}",
        world.rank,
        world.size,
        if opts_out { "aux" } else { "pair" },
        run.energy,
        one.energy,
        run.pair
    );
    if world.size > 1 {
        assert_eq!(pair_hi, 0.0, "a rank took the pair route alone");
    }
    assert_eq!(hi, lo, "the ranks disagree on the energy");
    assert!(
        (run.energy - one.energy).abs() < 1e-10,
        "world {} vs one rank {}",
        run.energy,
        one.energy
    );
}

/// H2 on STO-3G with the JK-fit aux basis, the smallest RI-JK system the
/// bundled bases give (the fewest aux rows, so at np 3 the thinnest bands):
/// the world energy equals the one-rank energy to 1e-10 Ha on the
/// pair-major and on the aux-major layout, the ranks agree to the bit, and
/// each layout was taken (the aux-major one from one distributed fill on
/// several ranks). A band with NO rows (more ranks than aux functions)
/// cannot be reached with a real basis at these rank counts; the unit tests
/// drive the band builders on an empty band directly.
#[test]
fn mpi_pair_major_tiny_bands_match_one_rank() {
    let world = ParallelContext::default();
    let one = ParallelContext::for_rank(0, 1);
    let mol = Molecule::parse_xyz("2\nH2\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("sto-3g").unwrap()).unwrap();
    let naux = PreparedBasis::new(&mol, &basis::bundled(AUX).unwrap())
        .unwrap()
        .nbasis();
    let band = world.aux_band(naux);
    for pair in [true, false] {
        let route = if pair { "pair" } else { "aux" };
        let _layout = override_pair_layout_for_test(pair);
        let r1 = ri_jk_rhf_at(&one, &mol, &obs, None);
        let rw = ri_jk_rhf_at(&world, &mol, &obs, None);
        let (hi, lo) = extremes(&world, rw.energy);
        let (_, pair_lo) = extremes(&world, rw.pair as f64);
        let (_, aux_lo) = extremes(&world, rw.aux_distributed as f64);
        eprintln!(
            "[tiny] rank {}/{}: {route}: aux rows {band:?} of {naux}, E(world) = {:.15} \
             E(1 rank) = {:.15} diff {:.3e}",
            world.rank,
            world.size,
            rw.energy,
            r1.energy,
            rw.energy - r1.energy
        );
        if pair {
            assert!(
                pair_lo >= 1.0,
                "pair: some rank did not take the pair route"
            );
        } else if world.size > 1 {
            assert!(aux_lo >= 1.0, "aux: some rank did not fill distributed");
        }
        assert!(
            hi == lo,
            "{route}: the ranks disagree ({lo:.15} .. {hi:.15})"
        );
        assert!(
            (rw.energy - r1.energy).abs() <= 1e-10,
            "{route}: {} ranks give {:.15}, one rank {:.15}",
            world.size,
            rw.energy,
            r1.energy
        );
    }
}

/// Clears the process-global memory pool when dropped (also on a panic).
struct PoolGuard;
impl Drop for PoolGuard {
    fn drop(&mut self) {
        ferric_core::memory::pool::clear_global();
    }
}

/// One rank whose memory pool holds its aux band once but not twice (rank
/// `size − 1`; the others run without a pool): the aux-major RI-JK set-up
/// filled over the ranks (`ferric_scf::df_aux_dist`) holds a raw and a
/// dressed band, so it must DECLINE on every rank together (the pool's fit
/// is part of the agreed plan), and each rank then builds its tensors the
/// per-rank way, which can spill. Before, the short rank's hard charge of
/// its second band failed after the others had agreed the route: that rank
/// left the set-up with an error while the others went on into the SCF's
/// collectives.
///
/// Asserts: without the short pool every rank takes the distributed route
/// (np > 1), so the test is not vacuous; with it NO rank does; the SCF
/// completes on every rank; the ranks agree to the bit; and the energy is
/// the one-rank energy to 1e-10 Ha.
#[test]
fn mpi_pair_major_a_short_pool_on_one_rank_declines_the_distributed_aux_fill() {
    use ferric_core::memory::pool::{install_global, MemoryPool};
    let world = ParallelContext::default();
    let one = ParallelContext::for_rank(0, 1);
    let mol = Molecule::parse_xyz(WATER, 0, 1).unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("def2-svp").unwrap()).unwrap();
    let naux = PreparedBasis::new(&mol, &basis::bundled(AUX).unwrap())
        .unwrap()
        .nbasis();
    let n = obs.nbasis();
    let (p0, p1) = world.aux_band(naux);
    let band_bytes = (p1 - p0) * n * (n + 1) / 2 * 8;
    let r1 = ri_jk_rhf_at(&one, &mol, &obs, None);
    if world.size < 2 {
        // One rank never takes the distributed fill: nothing to decline.
        return;
    }
    // A budget just short of the square raw tensor the per-rank builders
    // would hold: it still holds both bands and a round of the distributed
    // fill, and once that is declined the builders keep the raw tensor
    // packed or spilled. The short pool is one byte-word below the two
    // packed bands the distributed fill reserves, which still holds the
    // per-rank builders' square DF-K band (`w n²` < `w n (n + 1)`).
    let budget = naux * n * n * 8 - 8;
    let _layout = override_pair_layout_for_test(false);
    let ample = ri_jk_rhf_within(&world, &mol, &obs, None, budget);
    let (_, ample_lo) = extremes(&world, ample.aux_distributed as f64);
    assert!(
        ample_lo >= 1.0,
        "without a short pool some rank did not fill distributed"
    );
    let short_rank = world.rank + 1 == world.size;
    let pool = 2 * band_bytes - 8;
    let short = {
        let _guard = short_rank.then(|| {
            install_global(MemoryPool::with_capacity_bytes(pool));
            PoolGuard
        });
        ri_jk_rhf_within(&world, &mol, &obs, None, budget)
    };
    let (taken_hi, _) = extremes(&world, short.aux_distributed as f64);
    let (hi, lo) = extremes(&world, short.energy);
    eprintln!(
        "[short pool] rank {}/{}: pool {}, budget {budget}, distributed fills {} (ample {}), \
         E(world) = {:.15} E(1 rank) = {:.15} diff {:.3e}",
        world.rank,
        world.size,
        if short_rank {
            format!("{pool} bytes (one band {band_bytes})")
        } else {
            "none".to_string()
        },
        short.aux_distributed,
        ample.aux_distributed,
        short.energy,
        r1.energy,
        short.energy - r1.energy
    );
    assert!(
        taken_hi == 0.0,
        "a rank took the distributed fill although one rank's pool cannot hold both bands"
    );
    // Bitwise although the short rank's tensors (and its guess's free-atom
    // tensors) sit on other tiers: every rank holds rank 0's SCF state.
    assert!(hi == lo, "the ranks disagree ({lo:.15} .. {hi:.15})");
    assert!(
        (short.energy - r1.energy).abs() <= 1e-10,
        "{} ranks give {:.15}, one rank {:.15}",
        world.size,
        short.energy,
        r1.energy
    );
}

/// An f32 RI-K request on the distributed aux-major fill holds the f32
/// dressed band while both f64 bands are still live (20 bytes per element),
/// so a pool on ONE rank (rank `size − 1`) that holds the two f64 bands but
/// not the f32 band beside them declines the distributed fill on EVERY
/// rank, as a pool short of the two f64 bands does
/// (`mpi_pair_major_a_short_pool_on_one_rank_declines_the_distributed_aux_fill`).
/// Before, the reservation covered 16 bytes per element and was released
/// before the f32 band was allocated: the fill was taken and the conversion
/// ran a half f64 band past what the pool had agreed to.
///
/// Asserts: without the short pool every rank takes the distributed route
/// (np > 1), so the test is not vacuous; with it no rank does; the ranks
/// agree to the bit.
#[test]
fn mpi_pair_major_an_f32_k_conversion_one_pool_cannot_hold_declines_the_distributed_fill() {
    use ferric_core::memory::pool::{install_global, MemoryPool};
    let _watchdog = Watchdog::start(std::time::Duration::from_secs(300));
    let world = ParallelContext::default();
    if world.size < 2 {
        // One rank never takes the distributed fill: nothing to decline.
        return;
    }
    let mol = Molecule::parse_xyz(WATER, 0, 1).unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("def2-svp").unwrap()).unwrap();
    let naux = PreparedBasis::new(&mol, &basis::bundled(AUX).unwrap())
        .unwrap()
        .nbasis();
    let n = obs.nbasis();
    let (p0, p1) = world.aux_band(naux);
    let band_bytes = (p1 - p0) * n * (n + 1) / 2 * 8;
    // The budget of the short-pool test: the distributed fill fits it.
    let mut cfg = ri_jk_config(None, naux * n * n * 8 - 8);
    cfg.ri_k_precision = Some(ferric_scf::df_k::RiKPrecision::F32);
    let _layout = override_pair_layout_for_test(false);
    let ample = ri_jk_rhf_with(&world, &mol, &obs, cfg.clone());
    let (_, ample_lo) = extremes(&world, ample.aux_distributed as f64);
    assert!(
        ample_lo >= 1.0,
        "without a short pool some rank did not fill distributed"
    );
    let short_rank = world.rank + 1 == world.size;
    // The two f64 bands and one word less than the f32 band beside them.
    let pool = 2 * band_bytes + band_bytes / 2 - 8;
    let short = {
        let _guard = short_rank.then(|| {
            install_global(MemoryPool::with_capacity_bytes(pool));
            PoolGuard
        });
        ri_jk_rhf_with(&world, &mol, &obs, cfg)
    };
    let (taken_hi, _) = extremes(&world, short.aux_distributed as f64);
    let (hi, lo) = extremes(&world, short.energy);
    eprintln!(
        "[f32 conversion pool] rank {}/{}: pool {}, distributed fills {} (ample {}), \
         E(world) = {:.15}",
        world.rank,
        world.size,
        if short_rank {
            format!("{pool} bytes (one f64 band {band_bytes})")
        } else {
            "none".to_string()
        },
        short.aux_distributed,
        ample.aux_distributed,
        short.energy,
    );
    assert!(
        taken_hi == 0.0,
        "a rank took the distributed fill although one rank's pool cannot hold its f32 conversion"
    );
    assert!(hi == lo, "the ranks disagree ({lo:.15} .. {hi:.15})");
}

/// A plan that fails on ONE rank (rank `size − 1` asks for the Schwarz
/// bounds of the terf operator, which are invalid; the others plan the
/// Coulomb tensor) fails the pair-major set-up on EVERY rank, promptly: the
/// failing rank no longer returns before the vote the others wait in.
#[test]
fn mpi_pair_major_a_failed_plan_on_one_rank_fails_every_rank() {
    let _watchdog = Watchdog::start(std::time::Duration::from_secs(120));
    let world = ParallelContext::default();
    let mol = Molecule::parse_xyz(WATER, 0, 1).unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("def2-svp").unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled(AUX).unwrap()).unwrap();
    let coulomb = Operator::coulomb();
    let v = ferric_integrals::threeindex::coulomb_metric_2c(coulomb, &dfbs).unwrap();
    let linv = ferric_core::linalg::cholesky_inverse_lower(&v).unwrap();
    let q = ferric_integrals::three_index_source::pair_screen::aux_schwarz_max(&v);
    let failing = world.rank + 1 == world.size;
    let op = if failing {
        Operator::terf(2.0)
    } else {
        coulomb
    };
    let r = PairMajor::build_on(&world, op, (&obs, &dfbs), &linv, (q, 0.0), None, usize::MAX);
    let (_, lo) = extremes(&world, f64::from(u8::from(r.is_err())));
    eprintln!(
        "[plan] rank {}/{}: {}, set-up {}",
        world.rank,
        world.size,
        if failing { "terf" } else { "coulomb" },
        match &r {
            Ok(_) => "built".to_string(),
            Err(e) => format!("refused: {e}"),
        }
    );
    assert!(
        lo == 1.0,
        "some rank built a tensor although a rank's plan failed"
    );
}

/// An RI-J set-up that fails on ONE rank (rank `size − 1`, by the test
/// hook) after the distributed aux-major fill fails the SCF on EVERY rank,
/// promptly, instead of the others entering the first J/K reduction alone.
#[test]
fn mpi_pair_major_a_failed_ri_j_set_up_on_one_rank_fails_every_rank() {
    let _watchdog = Watchdog::start(std::time::Duration::from_secs(120));
    let world = ParallelContext::default();
    let mol = Molecule::parse_xyz(WATER, 0, 1).unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("def2-svp").unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let cfg = RhfConfig::default()
        .with_df_j_aux(ferric_scf::options::AuxBasis::parse(AUX).unwrap())
        .with_df_k_aux(ferric_scf::options::AuxBasis::parse(AUX).unwrap())
        .with_density_conv(1e-9)
        .with_max_iter(100);
    let _layout = override_pair_layout_for_test(false);
    let failing = world.rank + 1 == world.size;
    let r = {
        let _fail = failing.then(ferric_scf::df_j::fail_ri_j_set_up_for_test);
        solve_rhf(&world, &mol, &obs, op, &bounds, &cfg)
    };
    let (_, lo) = extremes(&world, f64::from(u8::from(r.is_err())));
    eprintln!(
        "[ri-j] rank {}/{}: {}",
        world.rank,
        world.size,
        match &r {
            Ok(res) => format!("converged E = {:.12}", res.energy),
            Err(e) => format!("failed: {e}"),
        }
    );
    assert!(
        lo == 1.0,
        "some rank ran the SCF although a rank's RI-J set-up failed"
    );
}

/// Rank-different storage tiers keep the ranks in lockstep: with rank
/// `size − 1` on a short memory pool its tensors (and its MINAO guess's
/// free-atom RI-JK tensors) sit on other tiers than the others', so its
/// rank-local arithmetic rounds differently, yet every rank reports the same
/// converged flag, the same iteration count and the same energy to the bit,
/// for RHF, UHF and ROHF, and the energy is the one-rank energy to 1e-10 Ha.
/// The watchdog fails the run if a control decision split the ranks into a
/// collective only some entered.
#[test]
fn mpi_pair_major_rank_different_tiers_keep_the_scf_in_lockstep() {
    use ferric_core::memory::pool::{install_global, MemoryPool};
    use ferric_scf::{solve_rohf, solve_uhf};
    let _watchdog = Watchdog::start(std::time::Duration::from_secs(300));
    let world = ParallelContext::default();
    let one = ParallelContext::for_rank(0, 1);
    let op = Operator::coulomb();
    let cases = [
        ("RHF H2O", WATER, 1, "rhf"),
        ("UHF OH", "2\nOH\nO 0 0 0\nH 0 0 0.97\n", 2, "uhf"),
        ("ROHF OH", "2\nOH\nO 0 0 0\nH 0 0 0.97\n", 2, "rohf"),
    ];
    for (name, xyz, mult, kind) in cases {
        let mol = Molecule::parse_xyz(xyz, 0, mult).unwrap();
        let obs = PreparedBasis::new(&mol, &basis::bundled("def2-svp").unwrap()).unwrap();
        let naux = PreparedBasis::new(&mol, &basis::bundled(AUX).unwrap())
            .unwrap()
            .nbasis();
        let n = obs.nbasis();
        let (p0, p1) = world.aux_band(naux);
        let band_bytes = (p1 - p0) * n * (n + 1) / 2 * 8;
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let mut cfg = RhfConfig::default()
            .with_df_j_aux(ferric_scf::options::AuxBasis::parse(AUX).unwrap())
            .with_df_k_aux(ferric_scf::options::AuxBasis::parse(AUX).unwrap())
            .with_density_conv(1e-9)
            .with_max_iter(100);
        // The short-pool test's configuration: the short rank's tensors land
        // on another tier.
        cfg.three_index_budget_bytes = naux * n * n * 8 - 8;
        let solve = |ctx: &ParallelContext| {
            match kind {
                "rhf" => solve_rhf(ctx, &mol, &obs, op, &bounds, &cfg),
                "uhf" => solve_uhf(ctx, &mol, &obs, &bounds, &cfg),
                _ => solve_rohf(ctx, &mol, &obs, op, &bounds, &cfg),
            }
            .unwrap()
        };
        let r1 = solve(&one);
        let short_rank = world.size > 1 && world.rank + 1 == world.size;
        let got = {
            let _guard = short_rank.then(|| {
                install_global(MemoryPool::with_capacity_bytes(2 * band_bytes - 8));
                PoolGuard
            });
            solve(&world)
        };
        let (e_hi, e_lo) = extremes(&world, got.energy);
        let (it_hi, it_lo) = extremes(&world, got.iterations as f64);
        let (c_hi, c_lo) = extremes(&world, f64::from(u8::from(got.converged)));
        eprintln!(
            "[lockstep] {name} rank {}/{}: {} pool, {} iterations, converged {}, \
             E(world) = {:.15} E(1 rank) = {:.15} diff {:.3e}",
            world.rank,
            world.size,
            if short_rank { "short" } else { "no" },
            got.iterations,
            got.converged,
            got.energy,
            r1.energy,
            got.energy - r1.energy
        );
        assert!(
            c_lo == 1.0 && c_hi == 1.0,
            "{name}: the ranks' converged flags differ"
        );
        assert!(
            it_hi == it_lo,
            "{name}: iterations {it_lo} .. {it_hi} over the ranks"
        );
        assert!(
            e_hi == e_lo,
            "{name}: the ranks' energies differ ({e_lo:.15} .. {e_hi:.15})"
        );
        assert!(
            (got.energy - r1.energy).abs() <= 1e-10,
            "{name}: {} ranks give {:.15}, one rank {:.15}",
            world.size,
            got.energy,
            r1.energy
        );
    }
}

/// The RI-J storage precision as a number, for [`extremes`].
fn precision_code(p: RiJPrecision) -> f64 {
    match p {
        RiJPrecision::F32 => 32.0,
        RiJPrecision::F64 => 64.0,
    }
}

/// An explicit f32 RI-J request that ONE rank's budget cannot hold (rank
/// `size − 1` runs on a 3-index budget of half its f32 band; the others on
/// the default) is still f32 on EVERY rank: where the tensor does not fit, the
/// rows are read from an f64 source through the same rounding, so memory never
/// picks the integrals. Catches: one rank summing f64 rows into the others'
/// f32 partials (water/def2-SVP at np 2: 1.0e-6 Ha from the f64 energy), and
/// one short rank turning every rank to f64.
///
/// Asserts, on the pair layout, the aux layout's per-rank builders and its
/// distributed fill: with the default budget and with the short rank every
/// rank reads f32, the ranks agree to the bit and the energy is the one-rank
/// f32 energy to 1e-10 Ha (the bound of the band-sum order, as in
/// `mpi_pair_major_ri_j_precision_is_the_same_on_every_layout`), which is not
/// the f64 one. At np 1 the short budget is the whole run's.
#[test]
fn mpi_pair_major_an_f32_ri_j_one_rank_cannot_hold_is_f32_on_every_rank() {
    let _watchdog = Watchdog::start(std::time::Duration::from_secs(300));
    let world = ParallelContext::default();
    let one = ParallelContext::for_rank(0, 1);
    let short_rank = world.rank + 1 == world.size;
    let f32 = Some(RiJPrecision::F32);
    let mol = Molecule::parse_xyz(WATER, 0, 1).unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("def2-svp").unwrap()).unwrap();
    let naux = PreparedBasis::new(&mol, &basis::bundled(AUX).unwrap())
        .unwrap()
        .nbasis();
    let n = obs.nbasis();
    let (p0, p1) = world.aux_band(naux);
    let f32_band = (p1 - p0) * n * (n + 1) / 2 * 4;
    // Half its f32 band: every tensor of the short rank leaves memory. The pair
    // layout keeps K's tensor in bands on every rank; the aux layout falls to
    // the per-rank builders. The f32 J tensor does not fit there either way.
    let short_budget = if short_rank { f32_band / 2 } else { 0 };
    for pair in [true, false] {
        let route = if pair { "pair" } else { "aux" };
        let _layout = override_pair_layout_for_test(pair);
        let one_f32 = ri_jk_rhf_at(&one, &mol, &obs, f32);
        let one_f64 = ri_jk_rhf_at(&one, &mol, &obs, Some(RiJPrecision::F64));
        assert_eq!(one_f32.ri_j, RiJPrecision::F32, "{route}: one-rank f32");
        let ample = ri_jk_rhf_at(&world, &mol, &obs, f32);
        let (a_hi, a_lo) = extremes(&world, precision_code(ample.ri_j));
        let short = ri_jk_rhf_within(&world, &mol, &obs, f32, short_budget);
        let (p_hi, p_lo) = extremes(&world, precision_code(short.ri_j));
        let (e_hi, e_lo) = extremes(&world, short.energy);
        eprintln!(
            "[f32 vote] {route} rank {}/{}: budget {}, stored {} (ample {}), \
             pair set-ups {}, distributed fills {}, E(world) = {:.15} \
             E(1 rank f64) = {:.15} diff {:.3e}; certificate: {}",
            world.rank,
            world.size,
            if short_rank {
                format!("{short_budget} bytes (f32 band {f32_band})")
            } else {
                "default".to_string()
            },
            short.ri_j,
            ample.ri_j,
            short.pair,
            short.aux_distributed,
            short.energy,
            one_f64.energy,
            short.energy - one_f64.energy,
            short.ri_j_detail
        );
        assert!(
            a_hi == 32.0 && a_lo == 32.0,
            "{route}: with the default budget some rank did not store f32"
        );
        assert!(
            (ample.energy - one_f32.energy).abs() <= 1e-10,
            "{route}: ample world {:.15}, one-rank f32 {:.15}",
            ample.energy,
            one_f32.energy
        );
        assert!(
            (one_f32.energy - one_f64.energy).abs() > 1e-9,
            "{route}: f32 and f64 RI-J agree: the energies cannot tell them apart"
        );
        assert!(
            p_hi == 32.0 && p_lo == 32.0,
            "{route}: the ranks read f{p_lo} .. f{p_hi}, expected f32 on every rank"
        );
        assert!(
            !short
                .ri_j_detail
                .ends_with("f64 tensor storage (requested f32: explicit)"),
            "{route}: the certificate says {}",
            short.ri_j_detail
        );
        assert!(
            e_hi == e_lo,
            "{route}: the ranks disagree ({e_lo:.15} .. {e_hi:.15})"
        );
        assert!(
            (short.energy - one_f32.energy).abs() <= 1e-10,
            "{route}: {} ranks give {:.15}, one rank {:.15}",
            world.size,
            short.energy,
            one_f32.energy,
        );
    }
}

/// The f32 conversion of an f64 band the ranks already hold (the RI-J side
/// of the distributed aux-major fill, `DfJ::from_source_beside`), voted over
/// the ranks: with rank `size − 1`'s budget below its f32 band, and the
/// others' ample, EVERY rank keeps its f64
/// band (to be read through the rounding); the short rank says why (`DoesNotFit`), the others that another
/// rank declined (`OtherRank`). With every budget ample every rank converts.
#[test]
fn mpi_pair_major_an_f32_conversion_one_rank_cannot_hold_keeps_every_band_f64() {
    use ferric_integrals::three_index_source::{F32Declined, F32Rounding, ThreeIndexSource};
    let _watchdog = Watchdog::start(std::time::Duration::from_secs(120));
    let world = ParallelContext::default();
    let mol = Molecule::parse_xyz(WATER, 0, 1).unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("def2-svp").unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled(AUX).unwrap()).unwrap();
    let (p0, p1) = world.aux_band(dfbs.nbasis());
    let n = obs.nbasis();
    let f32_band = (p1 - p0) * n * (n + 1) / 2 * 4;
    let short_rank = world.rank + 1 == world.size;
    let vote = |ok: bool| world.all_true(ok, "test: pair-major vote");
    let band = || {
        ThreeIndexSource::build_band(Operator::coulomb(), &obs, &dfbs, usize::MAX, p0, p1).unwrap()
    };
    for (case, short) in [("ample", false), ("short", true)] {
        // Below the f32 band alone, so below it plus any f64 placement.
        let budget = if short && short_rank {
            f32_band - 8
        } else {
            usize::MAX
        };
        let (src, declined) = band()
            .into_ri_j_f32_beside_voted((budget, 0), F32Rounding::Nearest, &vote)
            .unwrap();
        let code = if src.is_ri_j_f32() { 32.0 } else { 64.0 };
        let (hi, lo) = extremes(&world, code);
        eprintln!(
            "[f32 conversion] {case} rank {}/{}: budget {budget}, stored f{code}, declined {:?}",
            world.rank, world.size, declined
        );
        assert!(hi == lo, "{case}: the ranks' bands differ in precision");
        if !short {
            assert!(lo == 32.0 && declined.is_none(), "{case}: not converted");
            continue;
        }
        assert!(lo == 64.0, "{case}: a band was converted");
        if short_rank {
            assert!(
                matches!(declined, Some(F32Declined::DoesNotFit { .. })),
                "{case}: the short rank's reason is {declined:?}"
            );
        } else {
            assert_eq!(declined, Some(F32Declined::OtherRank), "{case}");
        }
    }
}

/// A range-separated hybrid with `ri_k_local` keeps the local exchange route
/// on every rank count, with its two tensors whole and in bands: the world
/// energy is the one-rank run's to rounding, while the route itself moves it
/// by far more, so a dropped route, or one truncated from a rank's own rows
/// instead of all of them, shows.
///
/// MUTATIONS: skip the pair-major route in `rsh_fitter` when `ctx.reduces()`
/// (what it did until 2026-12-24): RED at np 2 and 3 on the set-up count. Return
/// at the top of `PairMajor::share_norms`: RED at np 2 and 3 on the energy.
#[test]
fn mpi_pair_major_range_separated_local_k_matches_one_rank() {
    const TOL: f64 = 1e-3;
    let _watchdog = Watchdog::start(std::time::Duration::from_secs(280));
    let world = ParallelContext::default();
    let one = ParallelContext::for_rank(0, 1);
    // Three waters 2.85 Å apart in a chain.
    let atoms: String = [0.0, 2.85, 5.7]
        .iter()
        .map(|x| {
            format!(
                "O {x:.6} 0 0\nH {:.6} 0 0\nH {:.6} 0.926627 0\n",
                x + 0.9572,
                x - 0.239987
            )
        })
        .collect();
    let mol = Molecule::parse_xyz(&format!("9\n\n{atoms}"), 0, 1).unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("def2-svp").unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled(AUX).unwrap()).unwrap();
    let square = obs.nbasis() * obs.nbasis() * dfbs.nbasis() * 8;
    let run = |ctx: &ParallelContext, tol: f64, budget: usize| {
        let mut cfg = ri_jk_config(None, budget)
            .with_energy_conv(1e-11)
            .with_ri_k_local(tol);
        cfg.xc = Some("HYB_GGA_XC_WB97X".into());
        ri_jk_rhf_with(ctx, &mol, &obs, cfg)
    };
    let reference = run(&one, TOL, 8 * square);
    let cut = (reference.energy - run(&one, 1e-9, 8 * square).energy).abs();
    assert!(cut > 1e-8, "vacuous: the route moves E by {cut:e}");
    for (case, budget) in [("whole", 8 * square), ("bands", square / 8)] {
        let got = run(&world, TOL, budget);
        let (hi, lo) = extremes(&world, got.energy);
        let (n_hi, n_lo) = extremes(&world, got.pair as f64);
        let de = got.energy - reference.energy;
        eprintln!(
            "[rsh local] {case} rank {}/{}: E = {:.15}, against one rank {de:.3e}, \
             pair set-ups {}, the route moves E by {cut:.3e}",
            world.rank, world.size, got.energy, got.pair
        );
        assert!(
            n_lo == 2.0 && n_hi == 2.0,
            "{case}: the local route was dropped ({n_lo} to {n_hi} set-ups)"
        );
        assert!(
            hi == lo,
            "{case}: the ranks disagree ({lo:.15} .. {hi:.15})"
        );
        assert!(de.abs() <= 1e-10, "{case}: {de:e} against one rank");
    }
}
