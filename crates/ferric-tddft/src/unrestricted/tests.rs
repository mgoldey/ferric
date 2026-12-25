//! Exactness anchors of the unrestricted response
//! (`book/src/19-tddft/06-unrestricted.md#unrestricted-spin-problem`,
//! `book/src/19-tddft/06-unrestricted.md#unrestricted-each-root`).

use super::*;
use crate::tddft::{add_fxc_block, build_kernel, coulomb_factor};
use crate::{ResponseSpin, TddftConfig};
use ferric_core::parallel::ParallelContext;
use ferric_dft::grid::AtomicGridConfig;
use ferric_dft::lr_kernel::UksKernel;
use ferric_integrals::operator::Operator;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ndarray_linalg::{Eigh, UPLO};

struct Case {
    mol: Molecule,
    obs: PreparedBasis,
    dfbs: PreparedBasis,
    scf: ScfResult,
}

fn prepare(xyz: &str, mult: usize) -> (Molecule, PreparedBasis, PreparedBasis) {
    let path = format!(
        "{}/../../testdata/molecules/{xyz}",
        env!("CARGO_MANIFEST_DIR")
    );
    let mol = Molecule::load_xyz_with_charge(&path, 0, mult).unwrap();
    let obs = PreparedBasis::new(&mol, &ferric_core::basis::bundled("6-31g").unwrap()).unwrap();
    let dfbs =
        PreparedBasis::new(&mol, &ferric_core::basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    (mol, obs, dfbs)
}

/// The references run on the grid the kernels below are built on: 75 x 302, for
/// a meta-GGA too (the measured numbers in this file are of that grid).
fn scf_config(xc: Option<&str>) -> RhfConfig {
    let mut c = RhfConfig::default()
        .with_dft_grid(AtomicGridConfig::production())
        .with_density_conv(1e-9)
        .with_max_iter(300);
    c.xc = xc.map(str::to_string);
    c
}

/// Water/6-31G, restricted.
fn water(xc: Option<&str>) -> Case {
    let (mol, obs, dfbs) = prepare("water.xyz", 1);
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let scf = solve_rhf(
        &ParallelContext::default(),
        &mol,
        &obs,
        op,
        &bounds,
        &scf_config(xc),
    )
    .unwrap();
    assert!(scf.converged);
    Case {
        mol,
        obs,
        dfbs,
        scf,
    }
}

/// OH/6-31G, unrestricted. Its ²Π ground state is doubly degenerate, so the
/// β π→π rotation between the two components is a zero mode (Ω² at the
/// noise floor, either sign): fine for products, not for Casida roots.
fn oh(xc: Option<&str>) -> Case {
    open_shell("oh.xyz", xc)
}

/// NH2/6-31G (²B₁, non-degenerate), unrestricted.
fn nh2(xc: Option<&str>) -> Case {
    open_shell("nh2.xyz", xc)
}

fn open_shell(xyz: &str, xc: Option<&str>) -> Case {
    let (mol, obs, dfbs) = prepare(xyz, 2);
    let bounds = SchwarzBounds::compute(Operator::coulomb(), &obs).unwrap();
    let scf = ferric_scf::uhf::solve_uhf(
        &ParallelContext::default(),
        &mol,
        &obs,
        &bounds,
        &scf_config(xc),
    )
    .unwrap();
    assert!(scf.converged);
    Case {
        mol,
        obs,
        dfbs,
        scf,
    }
}

/// RHF H2 at 3 Angstrom lies above the triplet state, so TDA has one negative
/// root. The restricted triplet run and the unrestricted one (which holds the
/// singlets and the triplets) report the same value beside the positive roots;
/// Davidson reports an upper bound on it.
#[test]
fn a_state_below_the_reference_is_reported() {
    let mol = Molecule::parse_xyz("2\n\nH 0.0 0.0 0.0\nH 0.0 0.0 3.0\n", 0, 1).unwrap();
    let basis = |name| ferric_core::basis::bundled(name).unwrap();
    let obs = PreparedBasis::new(&mol, &basis("6-31g")).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis("cc-pvdz-ri")).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let ctx = ParallelContext::default();
    let rhf = solve_rhf(&ctx, &mol, &obs, op, &bounds, &scf_config(None)).unwrap();
    let uhf = as_unrestricted(&rhf);
    let solve = |scf: &ScfResult, spin, solver| {
        let cfg = TddftConfig {
            n_roots: 1,
            spin,
            solver,
            ..TddftConfig::default()
        };
        let r = crate::run_tddft(&mol, &obs, &dfbs, scf, &cfg).unwrap();
        assert!(r.excitation_energies.iter().all(|&w| w > 0.0));
        assert_eq!(r.nonpositive_roots.len(), 1, "{:?}", r.nonpositive_roots);
        let reference = ferric_core::certificate::Certificate::for_method_kind("rhf");
        let c = crate::certificate::tddft_certificate(&reference, "cc-pvdz-ri", &cfg, &r, false);
        assert!(c.warnings.iter().any(|w| w.contains("at or below zero")));
        r.nonpositive_roots[0]
    };
    for (scf, spin) in [(&rhf, ResponseSpin::Triplet), (&uhf, ResponseSpin::Singlet)] {
        let dense = solve(scf, spin, TddftSolver::Dense);
        let same = solve(&rhf, ResponseSpin::Triplet, TddftSolver::Dense);
        assert!(dense < -1e-3, "{dense}");
        assert!((dense - same).abs() < 1e-9, "{dense} against {same}");
        let bound = solve(scf, spin, TddftSolver::Davidson);
        assert!(bound < 0.0 && bound >= dense - 1e-9, "{bound}, {dense}");
    }
}

/// The restricted reference written as an unrestricted one with
/// `C_α = C_β`, `ε_α = ε_β`, `D_α = D_β`.
fn as_unrestricted(r: &ScfResult) -> ScfResult {
    let mut u = r.clone();
    u.spin = ferric_scf::Spin::Unrestricted;
    u.mos_beta = Some(r.mos_alpha.clone());
    u.eps_beta = Some(r.eps_alpha.clone());
    u.density_beta = Some(r.density_alpha.clone());
    u.fock_beta = Some(r.fock_alpha.clone());
    u
}

fn maxabs(m: &Array2<f64>) -> f64 {
    m.iter().fold(0.0_f64, |x, &y| x.max(y.abs()))
}

fn frobenius(m: &Array2<f64>) -> f64 {
    m.iter().map(|x| x * x).sum::<f64>().sqrt()
}

fn spectral(m: &Array2<f64>) -> f64 {
    let (w, _) = (0.5 * (m + &m.t())).eigh(UPLO::Lower).unwrap();
    w.iter().fold(0.0_f64, |x, &y| x.max(y.abs()))
}

/// Elementwise rounding bound of the RI terms of one spin's tensors with
/// exchange `mix` and Coulomb coefficient `c_j`: each element is an
/// `naux`-term dot product, within `γ_n Σ|terms|` of the exact sum, and two
/// routes that order it differently are within twice that. `Σ|terms|` is
/// bounded by the largest element of `|B|ᵀ|B|`, weighted by the coefficient
/// each term enters `A+B` with.
fn ri_bar(ri: &RiTensors, mix: ExchangeMix, c_j: f64) -> f64 {
    let naux = ri.b_ov.nrows() as f64;
    let gamma = naux * f64::EPSILON / (1.0 - naux * f64::EPSILON);
    let sums = |t: &RiTensors| {
        let s_j = maxabs(&t.b_ov.mapv(f64::abs).t().dot(&t.b_ov.mapv(f64::abs)));
        // Without exchange B(P|ab) is not built and no term reads it.
        let exchange = mix.c_sr != 0.0 || mix.long_range().is_some();
        assert_eq!(t.b_vv.is_some(), exchange, "{mix:?}");
        let s_k = t.b_vv.as_ref().map_or(s_j, |vv| {
            let vv = vv.to_dense().mapv(f64::abs);
            maxabs(&t.b_oo.mapv(f64::abs).t().dot(&vv)).max(s_j)
        });
        (s_j, s_k)
    };
    let (s_j, s_k) = sums(ri);
    let mut bar = 2.0 * gamma * (2.0 * c_j * s_j + 2.0 * mix.c_sr.abs() * s_k);
    if let (Some(lr), Some(dc)) = (ri.lr.as_deref(), mix.long_range()) {
        bar += 2.0 * gamma * 2.0 * dc.abs() * sums(lr).1;
    }
    bar
}

/// Everything the dense and matrix-free comparisons need for one run: the
/// production f_xc route (`fxc_grid`, `fxc_kernel`) and the run's inputs.
struct Built {
    sp: USpace,
    ri: [RiTensors; 2],
    mix: ExchangeMix,
    def: Option<XcDef>,
    grid: Option<FxcResponseGrid>,
    cfg: TddftConfig,
}

impl Built {
    /// The production kernel at the case's reference.
    fn kernel(&self, scf: &ScfResult) -> Option<ScreenedFxc<'_>> {
        let (g, def) = (self.grid.as_ref()?, self.def.as_ref()?);
        Some(fxc_kernel(g, def, scf, &self.cfg).unwrap())
    }
}

fn build(c: &Case, xc: Option<&str>) -> Built {
    let (na, nb) = require_occupied_first(&c.mol, &c.scf, "test").unwrap();
    let (mix, def) = resolve_response_xc(xc, None).unwrap();
    let sp = space(&c.scf, na, nb).unwrap();
    let cfg = TddftConfig {
        grid: Some(AtomicGridConfig::production()),
        ..TddftConfig::default()
    };
    let mut plan = MemoryPlan::resolve(None, "test");
    let mut acc = PhaseAccumulator::new();
    let ri = build_spin_tensors(
        (&c.obs, &c.dfbs),
        &sp,
        mix,
        &cfg,
        IN_MEMORY,
        &mut plan,
        &mut acc,
    )
    .unwrap();
    let grid = def.as_ref().map(|d| {
        let mut g = fxc_grid(&c.mol, &c.obs, d, cfg.grid.as_ref().unwrap(), None).unwrap();
        commit_fxc_grid(&mut g).unwrap();
        g
    });
    Built {
        sp,
        ri,
        mix,
        def,
        grid,
        cfg,
    }
}

/// Every `B(P|ab)` in memory.
const IN_MEMORY: [[Option<ferric_tensors::store::Residency>; 2]; 2] = [[None; 2]; 2];

/// Elements of one spin's `B(P|ab)`, 0 when it is not built.
fn vv_elems(t: &RiTensors) -> usize {
    t.b_vv.as_ref().map_or(0, |b| b.to_dense().len())
}

/// Elements of one spin's RI tensors, the erf set included.
fn ri_elems(t: &RiTensors) -> usize {
    t.b_ov.len() + t.b_oo.len() + vv_elems(t) + t.lr.as_deref().map_or(0, ri_elems)
}

/// Elements the widest of one spin's RI sets holds while it is built, beside
/// the tensors: the metric factor and one 256-row MO chunk of each tensor.
fn ri_build_elems(t: &RiTensors) -> usize {
    let naux = t.b_ov.nrows();
    let chunk = naux.min(256) * (t.b_ov.ncols() + t.b_oo.ncols() + vv_elems(t) / naux);
    (naux * naux + chunk).max(t.lr.as_deref().map_or(0, ri_build_elems))
}

/// The unrestricted run declares BOTH spins' RI tensors in its one plan: the
/// plan's peak is exactly the bytes of the α and β tensors that are resident
/// together plus the widest set's build scratch, Coulomb-only (HF) and with
/// the erf set (CAM-B3LYP exchange).
///
/// Mutation (applied and reverted, 2026-12-05): passing the same tag for both
/// spins in `build_spin_tensors` (the pre-fix labels) charges only the β
/// tensors and fails the equality for both mixes.
#[test]
fn two_spin_plan_charges_both_spins_ri_tensors() {
    let c = nh2(None);
    let (na, nb) = require_occupied_first(&c.mol, &c.scf, "test").unwrap();
    let sp = space(&c.scf, na, nb).unwrap();
    let cfg = TddftConfig::default();
    for xc in [None, Some("HYB_GGA_XC_CAM_B3LYP")] {
        let (mix, _) = resolve_response_xc(xc, None).unwrap();
        let mut plan = MemoryPlan::with_budget_bytes(usize::MAX, "test");
        let mut acc = PhaseAccumulator::new();
        let ri = build_spin_tensors(
            (&c.obs, &c.dfbs),
            &sp,
            mix,
            &cfg,
            IN_MEMORY,
            &mut plan,
            &mut acc,
        )
        .unwrap();
        assert_eq!(ri[0].lr.is_some(), xc.is_some(), "{xc:?}: erf set");
        let build = ri_build_elems(&ri[0]).max(ri_build_elems(&ri[1]));
        let held = (ri_elems(&ri[0]) + ri_elems(&ri[1]) + build) * 8;
        assert_eq!(plan.peak_bytes(), held, "{xc:?}:\n{}", plan.report());
    }
}

/// The restricted dense `(A, B)` of `spin` on `c`'s orbitals.
fn restricted_dense(c: &Case, xc: Option<&str>, spin: ResponseSpin) -> (Array2<f64>, Array2<f64>) {
    let nocc = (c.mol.nelec() / 2) as usize;
    let (mix, def) = resolve_response_xc(xc, None).unwrap();
    let space = OvSpace::from_mos(c.scf.mos_r(), c.scf.eps_r().len(), nocc).unwrap();
    let mut plan = MemoryPlan::resolve(None, "test");
    let mut acc = PhaseAccumulator::new();
    let cfg = TddftConfig::default();
    let ri = build_response_tensors(
        RiInputs::new(&c.obs, &c.dfbs, &cfg, ""),
        &space,
        mix,
        RiNeed::ALL,
        &mut plan,
        &mut acc,
    )
    .unwrap();
    let kernel =
        build_kernel(&c.mol, &c.obs, def, &AtomicGridConfig::production(), &c.scf).unwrap();
    let c_j = coulomb_factor(spin);
    let mut a = build_a_matrix(c.scf.eps_r(), nocc, space.nvir, &ri, mix, c_j).unwrap();
    let mut b = build_b_matrix(nocc, space.nvir, &ri, mix, c_j);
    add_fxc_block(
        kernel.as_ref(),
        spin,
        &c.scf,
        nocc,
        space.nvir,
        &mut [&mut a, &mut b],
    )
    .unwrap();
    (a, b)
}

/// `Uᵀ M U` for `U = [[1, 1], [1, −1]]/√2` on the `(α, β)` halves: the
/// singlet / triplet blocks of a closed-shell unrestricted matrix.
fn rotate_to_spin_adapted(m: &Array2<f64>) -> Array2<f64> {
    let d = m.nrows() / 2;
    let h = std::f64::consts::FRAC_1_SQRT_2;
    let mut u = Array2::<f64>::zeros((2 * d, 2 * d));
    for k in 0..d {
        u[(k, k)] = h;
        u[(k + d, k)] = h;
        u[(k, k + d)] = h;
        u[(k + d, k + d)] = -h;
    }
    u.t().dot(m).dot(&u)
}

fn blockdiag(s: &Array2<f64>, t: &Array2<f64>) -> Array2<f64> {
    let d = s.nrows();
    let mut m = Array2::<f64>::zeros((2 * d, 2 * d));
    m.slice_mut(s![..d, ..d]).assign(s);
    m.slice_mut(s![d.., d..]).assign(t);
    m
}

fn run(
    c: &Case,
    xc: Option<&str>,
    method: TddftMethod,
    solver: TddftSolver,
    n: usize,
) -> TddftResult {
    let cfg = TddftConfig {
        n_roots: n,
        method,
        xc: xc.map(str::to_string),
        grid: Some(AtomicGridConfig::production()),
        solver,
        ..TddftConfig::default()
    };
    crate::run_tddft(&c.mol, &c.obs, &c.dfbs, &c.scf, &cfg).unwrap()
}

const CLOSED_CASES: [Option<&str>; 5] = [
    None,
    Some("PBE"),
    Some("B3LYP"),
    Some("HYB_GGA_XC_CAM_B3LYP"),
    Some("r2SCAN"),
];

/// The exactness anchor (`book/src/19-tddft/06-unrestricted.md#unrestricted-spin-problem`):
/// water/6-31G, the RHF/RKS reference
/// written as an unrestricted one (`C_α = C_β`), HF, PBE, B3LYP, CAM-B3LYP
/// and r2SCAN.
///
/// 1. Matrices: `Uᵀ A_u U` (and `B`) equals `blockdiag(A_S, A_T)` of the
///    restricted builders elementwise, within `E_bar` = the RI rounding bar
///    of the two routes (`ri_bar` with the singlet's Coulomb coefficient 2,
///    times 2 for the four-element rotation) + `3·FXC_BLOCK_ASYMMETRY_TOL·max|K|`
///    (the symmetrization of the restricted block and, through the
///    rotation, of two unrestricted elements). The kernels differ also by
///    their density screen (per spin against total), which is not bounded
///    a priori; the measured difference sitting under the rounding bar
///    shows it is not reached on this grid.
/// 2. Roots: all `2d` unrestricted roots of `run_tddft` equal the sorted
///    union of the restricted singlets and triplets, within Weyl's
///    `‖E‖₂ ≤ ‖E‖_F ≤ n·E_bar` plus `2·n·ε·‖A‖₂` for the two `eigh` (TDA),
///    and the Casida perturbation bound of
///    `tddft::tests::davidson_roots_equal_the_dense_roots` with
///    `e± = n·E_bar` (Casida).
/// 3. `<S²>`: 0 on the roots matched to singlets and 2 on the triplets,
///    within `2(‖E‖₂/gap)² + 1e-10`, `gap` the distance to the nearest root
///    of the other spin (Davis–Kahan: the eigenvector leaks `sin θ ≤ ‖E‖/gap`
///    into the other spin, and `<S²>` is quadratic in it).
///
/// Measured (water/6-31G): matrices within 7.1e-12 (r2SCAN; 7.2e-14 or less
/// for the rest) against bars of 2e-13 (HF) to 3.9e-9; roots within
/// 9.1e-12 Ha; `<S²>` within 8.4e-15 of 0 or 2.
///
/// Mutations (applied and reverted, 2026-11-14): the α-β f_xc block dropped
/// (`UksOvFxc::apply`) fails the PBE matrix check (|dA| 8.2e-3 against
/// 2.8e-9); the cross-spin Coulomb block zeroed fails the HF matrix check
/// (|dA| 0.159); the `<S²>` cross term with its sign flipped fails the `<S²>`
/// check (a triplet root reports 0).
#[test]
fn closed_shell_through_the_unrestricted_route_is_singlets_plus_triplets() {
    for xc in CLOSED_CASES {
        let mut c = water(xc);
        let (a_s, b_s) = restricted_dense(&c, xc, ResponseSpin::Singlet);
        let (a_t, b_t) = restricted_dense(&c, xc, ResponseSpin::Triplet);
        c.scf = as_unrestricted(&c.scf);
        let u = build(&c, xc);
        let k = u.kernel(&c.scf);
        let fxc = k.as_ref().map(|k| UksOvFxc::screened(k, u.sp.orbitals()));
        let m = dense_matrices(
            TddftMethod::Casida,
            &u.sp,
            &c.scf,
            &u.ri,
            u.mix,
            fxc.as_ref(),
            None,
        )
        .unwrap();
        let b_u = m.b.as_ref().unwrap();
        let k_scale = maxabs(
            &(&a_s
                - &build_a_matrix(
                    c.scf.eps_a(),
                    u.sp.spins[0].nocc,
                    u.sp.spins[0].nvir,
                    &u.ri[0],
                    u.mix,
                    2.0,
                )
                .unwrap()),
        );
        let e_bar = 2.0 * ri_bar(&u.ri[0], u.mix, 2.0)
            + 3.0 * ferric_dft::lr_kernel::FXC_BLOCK_ASYMMETRY_TOL * k_scale;
        let da = maxabs(&(&rotate_to_spin_adapted(&m.a) - &blockdiag(&a_s, &a_t)));
        let db = maxabs(&(&rotate_to_spin_adapted(b_u) - &blockdiag(&b_s, &b_t)));
        eprintln!("{xc:?}: matrices |dA| {da:.2e}, |dB| {db:.2e} (bar {e_bar:.2e})");
        assert!(
            da <= e_bar && db <= e_bar,
            "{xc:?}: A {da:e} / B {db:e} > {e_bar:e}"
        );

        let n = m.a.nrows();
        let d = n / 2;
        let e_norm = n as f64 * e_bar;
        let floor = 2.0 * n as f64 * f64::EPSILON * spectral(&m.a);
        // TDA roots.
        let ur = run(&c, xc, TddftMethod::Tda, TddftSolver::Dense, n);
        let cs = water(xc);
        let singlets = run(&cs, xc, TddftMethod::Tda, TddftSolver::Dense, d);
        let triplets = {
            let cfg = TddftConfig {
                n_roots: d,
                method: TddftMethod::Tda,
                xc: xc.map(str::to_string),
                grid: Some(AtomicGridConfig::production()),
                solver: TddftSolver::Dense,
                spin: ResponseSpin::Triplet,
                ..TddftConfig::default()
            };
            crate::run_tddft(&cs.mol, &cs.obs, &cs.dfbs, &cs.scf, &cfg).unwrap()
        };
        let mut merged: Vec<(f64, f64)> = singlets
            .excitation_energies
            .iter()
            .map(|&w| (w, 0.0))
            .chain(triplets.excitation_energies.iter().map(|&w| (w, 2.0)))
            .collect();
        merged.sort_by(|x, y| x.0.total_cmp(&y.0));
        assert_eq!(ur.excitation_energies.len(), merged.len());
        let mut worst = (0.0_f64, 0.0_f64);
        for (k, (&w, &(w_r, s2_r))) in ur.excitation_energies.iter().zip(&merged).enumerate() {
            let dw = (w - w_r).abs();
            assert!(
                dw <= e_norm + floor,
                "{xc:?} TDA root {k}: {dw:e} > {:e}",
                e_norm + floor
            );
            let gap = merged
                .iter()
                .filter(|(_, s)| *s != s2_r)
                .map(|(x, _)| (x - w_r).abs())
                .fold(f64::INFINITY, f64::min);
            let s2_bar = 2.0 * (e_norm / gap).powi(2) + 1e-10;
            let ds2 = (ur.s2[k] - s2_r).abs();
            assert!(
                ds2 <= s2_bar,
                "{xc:?} TDA root {k}: <S2> {} vs {s2_r} (bar {s2_bar:e})",
                ur.s2[k]
            );
            worst = (worst.0.max(dw), worst.1.max(ds2));
        }
        assert!(
            ur.s2_reference.abs() < 1e-10,
            "closed-shell <S2>_0 {}",
            ur.s2_reference
        );
        eprintln!(
            "{xc:?}: TDA max |dw| {:.2e}, max |d<S2>| {:.2e}",
            worst.0, worst.1
        );
        casida_anchor(&c, &cs, xc, &m.a, b_u, e_norm);
    }
}

/// Part 2 and 3 of the anchor for Casida.
fn casida_anchor(c: &Case, cs: &Case, xc: Option<&str>, a: &Array2<f64>, b: &Array2<f64>, e: f64) {
    let n = a.nrows();
    let d = n / 2;
    let ur = run(c, xc, TddftMethod::Casida, TddftSolver::Dense, n);
    let singlets = run(cs, xc, TddftMethod::Casida, TddftSolver::Dense, d);
    let triplets = {
        let cfg = TddftConfig {
            n_roots: d,
            method: TddftMethod::Casida,
            xc: xc.map(str::to_string),
            grid: Some(AtomicGridConfig::production()),
            solver: TddftSolver::Dense,
            spin: ResponseSpin::Triplet,
            ..TddftConfig::default()
        };
        crate::run_tddft(&cs.mol, &cs.obs, &cs.dfbs, &cs.scf, &cfg).unwrap()
    };
    let mut merged: Vec<(f64, f64)> = singlets
        .excitation_energies
        .iter()
        .map(|&w| (w, 0.0))
        .chain(triplets.excitation_energies.iter().map(|&w| (w, 2.0)))
        .collect();
    merged.sort_by(|x, y| x.0.total_cmp(&y.0));
    let apb = a + b;
    let amb = a - b;
    let (lam, _) = amb.eigh(UPLO::Lower).unwrap();
    let (lmin, lmax) = (lam[0], lam[lam.len() - 1]);
    let cond = (lmax / lmin).sqrt();
    let n_p = spectral(&apb);
    let pert = cond * (e * n_p + lmax * e + e * e);
    let floor = 2.0 * n as f64 * f64::EPSILON * lmax * n_p;
    let mut worst = (0.0_f64, 0.0_f64);
    for (k, (&w, &(w_r, s2_r))) in ur.excitation_energies.iter().zip(&merged).enumerate() {
        let bar = (pert + floor) / (w + w_r);
        let dw = (w - w_r).abs();
        assert!(dw <= bar, "{xc:?} Casida root {k}: {dw:e} > {bar:e}");
        let gap = merged
            .iter()
            .filter(|(_, s)| *s != s2_r)
            .map(|(x, _)| (x - w_r).abs())
            .fold(f64::INFINITY, f64::min);
        let s2_bar = 2.0 * (bar.max(e) / gap).powi(2) + 1e-10;
        let ds2 = (ur.s2[k] - s2_r).abs();
        assert!(
            ds2 <= s2_bar,
            "{xc:?} Casida root {k}: <S2> {} vs {s2_r}",
            ur.s2[k]
        );
        worst = (worst.0.max(dw), worst.1.max(ds2));
    }
    eprintln!(
        "{xc:?}: Casida max |dW| {:.2e}, max |d<S2>| {:.2e}",
        worst.0, worst.1
    );
}

const OPEN_CASES: [Option<&str>; 4] = [
    None,
    Some("PBE"),
    Some("HYB_GGA_XC_CAM_B3LYP"),
    Some("r2SCAN"),
];

/// The matrix-free products, applied to the identity, reproduce the dense
/// A, A+B and A−B elementwise on OH/6-31G UHF/UKS (HF, PBE, CAM-B3LYP,
/// r2SCAN). Bar: the larger spin's `ri_bar` with Coulomb coefficient 2
/// (the spin-summed Coulomb term of `(A+B)`) plus `2·FXC_BLOCK_ASYMMETRY_TOL·max|K|`
/// (the dense block is the matrix-free one symmetrized, entering `A+B`
/// twice).
///
/// Mutation (applied and reverted, 2026-11-14): the Coulomb term of
/// `apply_pm` taken once instead of twice fails the `A+B` check (0.158
/// against 9e-14) while `A` and `A−B` stay at 4e-16.
#[test]
fn matrix_free_products_equal_the_dense_matrices() {
    for xc in OPEN_CASES {
        let c = oh(xc);
        let u = build(&c, xc);
        let k = u.kernel(&c.scf);
        let fxc = || k.as_ref().map(|k| UksOvFxc::screened(k, u.sp.orbitals()));
        let m = dense_matrices(
            TddftMethod::Casida,
            &u.sp,
            &c.scf,
            &u.ri,
            u.mix,
            fxc().as_ref(),
            None,
        )
        .unwrap();
        let b = m.b.unwrap();
        let k_max = fxc().map_or(0.0, |f| maxabs(&f.apply(&Array2::eye(f.dim()))));
        let bar = ri_bar(&u.ri[0], u.mix, 2.0).max(ri_bar(&u.ri[1], u.mix, 2.0))
            + 2.0 * ferric_dft::lr_kernel::FXC_BLOCK_ASYMMETRY_TOL * k_max;
        let op = u_operator(&u.sp, &c.scf, &u.ri, u.mix, fxc(), None);
        let eye = Array2::<f64>::eye(u.sp.dim());
        let mut acc = PhaseAccumulator::new();
        let a_mf = op.apply_a(&eye, &mut acc).unwrap();
        let (p_mf, m_mf) = op.apply_pm(&eye, &mut acc).unwrap();
        let da = maxabs(&(&a_mf - &m.a));
        let dp = maxabs(&(&p_mf - &(&m.a + &b)));
        let dm = maxabs(&(&m_mf - &(&m.a - &b)));
        eprintln!("{xc:?}: A {da:.2e}, A+B {dp:.2e}, A-B {dm:.2e} (bar {bar:.2e})");
        assert!(
            da <= bar && dp <= bar && dm <= bar,
            "{xc:?}: {da:e} {dp:e} {dm:e} > {bar:e}"
        );
    }
}

/// `run_tddft` through Davidson equals the dense route on NH2/6-31G (HF,
/// PBE, CAM-B3LYP, r2SCAN), TDA and Casida, 5 roots, energies and `<S²>`.
///
/// Energy bars as `tddft::tests::davidson_roots_equal_the_dense_roots`
/// (TDA: `‖r‖²/gap + ‖Ã − A‖_F + dim·ε·‖A‖₂`; Casida: the perturbation of
/// `(A−B)(A+B)` plus the Davidson residual term). `<S²>` is compared on
/// roots isolated by more than 1e-3 Ha from their neighbours, with bar
/// `8 (r / gap)`: a residual `r` leaves the eigenvector `sin θ ≤ r/gap` off,
/// and `<S²>` moves by at most `2·‖S² − <S²>‖·sin θ`, `‖S²‖ ≤ 4` here.
#[test]
fn davidson_roots_equal_the_dense_roots() {
    for xc in OPEN_CASES {
        let c = nh2(xc);
        let u = build(&c, xc);
        let k = u.kernel(&c.scf);
        let fxc = || k.as_ref().map(|k| UksOvFxc::screened(k, u.sp.orbitals()));
        let m = dense_matrices(
            TddftMethod::Casida,
            &u.sp,
            &c.scf,
            &u.ri,
            u.mix,
            fxc().as_ref(),
            None,
        )
        .unwrap();
        let b = m.b.unwrap();
        let op = u_operator(&u.sp, &c.scf, &u.ri, u.mix, fxc(), None);
        let eye = Array2::<f64>::eye(u.sp.dim());
        let mut acc = PhaseAccumulator::new();
        let a_mf = op.apply_a(&eye, &mut acc).unwrap();
        let (p_mf, m_mf) = op.apply_pm(&eye, &mut acc).unwrap();
        let dim = m.a.nrows() as f64;
        let eps = f64::EPSILON;

        let dense = run(&c, xc, TddftMethod::Tda, TddftSolver::Dense, 5);
        let dav = run(&c, xc, TddftMethod::Tda, TddftSolver::Davidson, 5);
        assert_eq!(dav.solver, TddftSolver::Davidson);
        let (w_all, _) = solve_tda(&m.a).unwrap();
        let e_a = frobenius(&(&a_mf - &m.a));
        let floor = dim * eps * spectral(&m.a);
        for k in 0..5 {
            let r = dav.residuals[k];
            let gap = (0..w_all.len())
                .filter(|&j| j != k)
                .map(|j| (w_all[j] - w_all[k]).abs())
                .fold(f64::INFINITY, f64::min);
            let bar = r * r / gap + e_a + floor;
            let de = (dav.excitation_energies[k] - dense.excitation_energies[k]).abs();
            eprintln!("{xc:?} TDA root {k}: |dw| {de:.2e} (bar {bar:.2e})");
            assert!(de <= bar, "{xc:?} TDA root {k}: {de:e} > {bar:e}");
            if k < 4 {
                compare_s2(&dense, &dav, k, 8.0 * r);
            }
        }

        let dense = run(&c, xc, TddftMethod::Casida, TddftSolver::Dense, 5);
        let dav = run(&c, xc, TddftMethod::Casida, TddftSolver::Davidson, 5);
        let apb = &m.a + &b;
        let amb = &m.a - &b;
        let (lam, _) = amb.eigh(UPLO::Lower).unwrap();
        let (lmin, lmax) = (lam[0], lam[lam.len() - 1]);
        let cond = (lmax / lmin).sqrt();
        let e_p = frobenius(&(&p_mf - &apb));
        let e_m = frobenius(&(&m_mf - &amb));
        let n_p = spectral(&apb);
        let (lam_p, _) = apb.eigh(UPLO::Lower).unwrap();
        let pert = cond * (e_m * n_p + lmax * e_p + e_m * e_p);
        let floor = dim * eps * lmax * n_p;
        for k in 0..5 {
            let r = dav.residuals[k];
            let (om, om_d) = (dav.excitation_energies[k], dense.excitation_energies[k]);
            let solve = 2f64.sqrt() * r * (om + n_p) * cond * (om / lam_p[0]).sqrt();
            let bar = (pert + solve + floor) / (om + om_d);
            let de = (om - om_d).abs();
            eprintln!("{xc:?} Casida root {k}: |dW| {de:.2e} (bar {bar:.2e})");
            assert!(de <= bar, "{xc:?} Casida root {k}: {de:e} > {bar:e}");
            if k < 4 {
                compare_s2(&dense, &dav, k, 8.0 * solve.max(r) * cond);
            }
        }
    }
}

/// `<S²>` of root `k` of two solves agree within `scale / gap` when the
/// root is isolated (gap > 1e-3 Ha) in the dense spectrum.
fn compare_s2(dense: &TddftResult, dav: &TddftResult, k: usize, scale: f64) {
    let w = &dense.excitation_energies;
    let gap = (0..w.len())
        .filter(|&j| j != k)
        .map(|j| (w[j] - w[k]).abs())
        .fold(f64::INFINITY, f64::min);
    if gap > 1e-3 {
        let ds2 = (dense.s2[k] - dav.s2[k]).abs();
        assert!(
            ds2 <= scale / gap + 1e-10,
            "root {k}: <S2> dense {} vs Davidson {} (bar {:e})",
            dense.s2[k],
            dav.s2[k],
            scale / gap
        );
    }
}

/// Allyl/6-31G (²A₂, non-degenerate), unrestricted.
fn allyl(xc: Option<&str>) -> Case {
    open_shell("validation/allyl.xyz", xc)
}

/// `nvec` fixed pseudo-random columns over `dim` rows (an LCG; no orbital
/// phase enters a comparison of two kernels applied to the same columns).
fn probe_columns(dim: usize, nvec: usize) -> Array2<f64> {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    Array2::from_shape_fn((dim, nvec), |_| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    })
}

/// A molecule, its reference builder, how many roots to compare (`None`:
/// all) and the functionals to run.
type CaseRow<'a> = (
    &'a str,
    fn(Option<&str>) -> Case,
    Option<usize>,
    &'a [Option<&'a str>],
);

/// Roots and oscillator strengths of the dense two-spin problem with `fxc`.
fn dense_roots(
    method: TddftMethod,
    c: &Case,
    u: &Built,
    fxc: &UksOvFxc<'_>,
    n: usize,
) -> (Array1<f64>, Vec<f64>) {
    let cfg = TddftConfig {
        n_roots: n,
        method,
        ..u.cfg.clone()
    };
    let mut acc = PhaseAccumulator::new();
    let r = solve_dense_u(
        &cfg,
        &u.sp,
        &c.scf,
        &u.ri,
        u.mix,
        KernelTerms {
            fxc: Some(fxc),
            pcm: None,
        },
        &mut acc,
    )
    .unwrap();
    let (osc, _) = transition_properties(&c.obs, &u.sp, &r.roots).unwrap();
    (r.roots.omega, osc)
}

/// The production unrestricted f_xc route (the screened polarized kernel,
/// `fxc_grid` + `fxc_kernel`) against the dense AO kernel it replaced
/// (`UksKernel`) at the case's own UKS reference: NH2/6-31G with LDA, PBE,
/// B3LYP and r2SCAN, allyl/6-31G with PBE and B3LYP (the dense kernel
/// applied to the identity is the slow part):
///
/// 1. With the shell screen off (`screen_thresh = 0`) the two kernels are
///    the same quadrature summed in a different order: `K x` agrees
///    elementwise within `KERNEL_ROUNDING · max|K x|` on fixed probe columns.
/// 2. At the production screen (the SCF default) the TDA and Casida roots
///    of the dense two-spin problem agree within `ROOT_BAR` Ha and the
///    oscillator strengths within `OSC_BAR`, all roots of NH2 and the lowest
///    `N_ALLYL` of allyl.
/// 3. The production product is bitwise the same on 1 and 4 rayon threads.
///
/// Mutations (applied and reverted, 2026-12-06): the α and β accumulators
/// swapped in `ScreenedFxc::apply_polarized` fails part 1 (NH2/LDA,
/// 4.6e-2 against 5.6e-13); the cross-spin term dropped from the screened
/// branch of `UksOvFxc::apply` fails part 1 (6.9e-3).
///
/// Measured (2026-12-06): unscreened `|ΔKx|` ≤ 8.3e-17 (≤ 1.8e-15 relative);
/// production-screen `|ΔKx|` ≤ 4.8e-14, roots ≤ 2.4e-13 Ha, `f` ≤ 6.3e-14.
///
/// This test is NH2; [`screened_kernel_equals_the_dense_kernel_allyl`]
/// (ignored: ~9 min, the dense kernel applied to a 586-column identity)
/// is allyl.
#[test]
fn screened_kernel_equals_the_dense_kernel() {
    let all: &[Option<&str>] = &[Some("LDA"), Some("PBE"), Some("B3LYP"), Some("r2SCAN")];
    screened_vs_dense(("NH2", nh2, None, all));
}

/// The allyl half of [`screened_kernel_equals_the_dense_kernel`].
#[test]
#[ignore = "slow (~9 min): the dense kernel applied to the identity of allyl/6-31G"]
fn screened_kernel_equals_the_dense_kernel_allyl() {
    screened_vs_dense(("allyl", allyl, Some(12), &[Some("PBE"), Some("B3LYP")]));
}

fn screened_vs_dense((name, case, nroots, xcs): CaseRow<'_>) {
    const KERNEL_ROUNDING: f64 = 1e-11;
    const ROOT_BAR: f64 = 1e-10;
    const OSC_BAR: f64 = 1e-9;
    {
        for &xc in xcs {
            let c = case(xc);
            let u = build(&c, xc);
            let def = u.def.as_ref().unwrap();
            let db = c.scf.density_beta.as_ref().unwrap();
            // `XcDef` is not `Clone`: the dense kernel takes its own.
            let dense = UksKernel::new(
                &c.mol,
                c.obs.basis_set(),
                resolve_response_xc(xc, None).unwrap().1.unwrap(),
                u.cfg.grid.as_ref().unwrap(),
                &c.scf.density_alpha,
                db,
            )
            .unwrap();
            let unscreened = FxcResponseGrid::new(
                &c.mol,
                c.obs.basis_set(),
                def,
                u.cfg.grid.as_ref().unwrap(),
                None,
                XcBatchConfig {
                    screen_thresh: 0.0,
                    ..XcBatchConfig::default()
                },
            )
            .unwrap();
            assert_eq!(unscreened.npts(), dense.npts(), "{name} {xc:?}: grids");
            let k0 = unscreened
                .polarized(def, (&c.scf.density_alpha, db), &|| usize::MAX)
                .unwrap();
            let kp = u.kernel(&c.scf).unwrap();
            let op_d = UksOvFxc::new(&dense, u.sp.orbitals());
            let op_0 = UksOvFxc::screened(&k0, u.sp.orbitals());
            let op_p = UksOvFxc::screened(&kp, u.sp.orbitals());

            // 1. Unscreened: the same sum.
            let x = probe_columns(u.sp.dim(), 6);
            let yd = op_d.apply(&x);
            let scale = maxabs(&yd);
            let d0 = maxabs(&(&op_0.apply(&x) - &yd));
            let dp = maxabs(&(&op_p.apply(&x) - &yd));
            eprintln!("{name} {xc:?}: |Kx| {scale:.2e}, unscreened {d0:.2e}, production {dp:.2e}");
            assert!(
                d0 <= KERNEL_ROUNDING * scale,
                "{name} {xc:?}: unscreened kernel differs by {d0:e} (bar {:e})",
                KERNEL_ROUNDING * scale
            );

            // 3. Thread count.
            let on = |n: usize| {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(n)
                    .build()
                    .unwrap()
                    .install(|| op_p.apply(&x))
            };
            assert!(
                on(1) == on(4),
                "{name} {xc:?}: product depends on the thread count"
            );

            // 2. Production screen: roots and oscillator strengths.
            let n = nroots.unwrap_or(u.sp.dim()).min(u.sp.dim());
            for method in [TddftMethod::Tda, TddftMethod::Casida] {
                let (wd, fd) = dense_roots(method, &c, &u, &op_d, n);
                let (wp, fp) = dense_roots(method, &c, &u, &op_p, n);
                let dw = (&wp - &wd).iter().fold(0.0_f64, |m, x| m.max(x.abs()));
                let df = fp
                    .iter()
                    .zip(&fd)
                    .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
                eprintln!("{name} {xc:?} {method:?}: {n} roots |dw| {dw:.2e}, |df| {df:.2e}");
                assert!(dw <= ROOT_BAR, "{name} {xc:?} {method:?}: roots {dw:e}");
                assert!(df <= OSC_BAR, "{name} {xc:?} {method:?}: f {df:e}");
            }
        }
    }
}
