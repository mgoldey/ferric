//! Bit-identity guard for the KS gradient entry points in `ks_gradient.rs`.
//!
//! Every closed-shell (RKS), UKS and ROKS public entry point is evaluated on a
//! tiny system and the f64 bit patterns of the result are compared against
//! values recorded from the implementation before the spin-generic refactor
//! (ARCHITECTURE.md roadmap item 14). The cases cover each two-electron
//! branch: density-fitted route (default RI-J / RSH fitted K), exact
//! four-centre scaled-K (B3LYP with fitting off), exact range-separated
//! erfc/erf (wB97X with the recorded route removed), COSX (RIJCOSX for RKS,
//! four-centre J for UKS / ROKS), plus the polarizable wrappers, the
//! `_on_grids` grid plumbing, meta-GGA and VV10 XC dispatch, and the
//! standalone `xc_gradient_*` helpers.
//!
//! The recorded bits come from one machine. Another CPU or BLAS build
//! reorders floating-point sums and moves the last bits (~1e-12 relative),
//! so by default each component must match to `TOL` (1e-10 Hartree/Bohr):
//! far below any change a refactor that drops, doubles or reorders a term
//! would make, and far above cross-machine rounding. Set
//! `FERRIC_GRADIENT_BIT_EXACT=1` to demand identical bits instead, which is
//! the check to run on the machine that recorded the table when refactoring.
//!
//! Re-recorded 2026-12-20 when the default KS grid went from 75 x 110 with the
//! Becke partition to 75 x 302 with the SSF partition (every case moved: each
//! reference SCF runs on the default grid).
//!
//! Re-record (only when a numerical change is intended):
//!   OPENBLAS_NUM_THREADS=1 cargo test -p ferric-scf --test ks_gradient_bit_identity -- --nocapture
//! with `EXPECTED` emptied, and paste the printed table.

use ferric_core::basis::{bundled, BasisSet};
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_dft::grid::AtomicGridConfig;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::cosx_k::{CosxConfig, CosxHalfTransform};
use ferric_scf::ks_gradient::{
    ks_gradient_closed, ks_gradient_closed_for_density, ks_gradient_closed_with_exchange,
    ks_gradient_closed_with_exchange_on_grids, ks_gradient_closed_with_polarizable,
    ks_gradient_closed_with_polarizable_on_grids, ks_gradient_roks, ks_gradient_roks_for_density,
    ks_gradient_roks_with_exchange, ks_gradient_roks_with_exchange_on_grids, ks_gradient_uks,
    ks_gradient_uks_for_density, ks_gradient_uks_with_exchange,
    ks_gradient_uks_with_exchange_on_grids, ks_gradient_uks_with_polarizable, xc_gradient_closed,
    xc_gradient_open, KsGradGrids,
};
use ferric_scf::polarizable::{PolarizableSite, PolarizableSites};
use ferric_scf::result::ScfResult;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::rohf::solve_rohf;
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::uhf::solve_uhf;
use ndarray::Array2;

const WATER: &str = "3\nwater\nO 0.00 0.02 0.11\nH 0.03 0.76 -0.47\nH -0.02 -0.75 -0.45\n";
/// The open-shell system. NH2 (2B1) has a non-degenerate ground state. Not
/// OH: a diatomic's Pi hole can point anywhere in the plane normal to the
/// bond, and only the KS grid's anisotropy (~3e-6 Ha on the default grid,
/// 1.3e-10 on 150x974) tells the orientations apart, so which one the SCF
/// lands on, and with it the gradient, moved with 1e-14 changes to the guess
/// (fix-roksfix, perf-2026-12-05).
const NH2: &str = "3\nNH2\nN 0.0 0.01 0.0\nH 0.02 0.80 0.62\nH 0.0 -0.79 0.64\n";

struct Sys {
    mol: Molecule,
    bs: BasisSet,
    prep: PreparedBasis,
    bounds: SchwarzBounds,
}

fn sys(xyz: &str, mult: usize) -> Sys {
    let mol = Molecule::parse_xyz(xyz, 0, mult).unwrap();
    let bs = bundled("sto-3g").unwrap();
    let prep = PreparedBasis::new(&mol, &bs).unwrap();
    let bounds = SchwarzBounds::compute(Operator::coulomb(), &prep).unwrap();
    Sys {
        mol,
        bs,
        prep,
        bounds,
    }
}

fn cosx() -> CosxConfig {
    CosxConfig {
        overlap_fit: false,
        screen_thresh: None,
        half_transform: CosxHalfTransform::Dense,
        ..CosxConfig::flat_reference()
    }
}

/// `exact` turns density fitting off (four-centre J and K).
fn cfg(xc: &str, exact: bool, cosx_cfg: Option<CosxConfig>) -> RhfConfig {
    let off = exact.then(String::new);
    let mut c = RhfConfig::default()
        .with_xc(xc)
        .with_cosx(cosx_cfg.clone().unwrap_or_default())
        .with_energy_conv(1e-12)
        .with_density_conv(1e-10)
        .with_max_iter(400)
        .with_level_shift(0.2)
        .with_mom_after_iter(5);
    c.k_builder = cosx_cfg
        .as_ref()
        .map(|_| ferric_scf::options::KBuilderKind::Cosx);
    c.df_j_aux = off
        .clone()
        .map(|a| ferric_scf::options::AuxBasis::parse(&a).unwrap());
    c.df_k_aux = off.map(|a| ferric_scf::options::AuxBasis::parse(&a).unwrap());
    c
}

#[derive(Clone, Copy)]
enum Ref {
    Rks,
    Uks,
    Roks,
}

fn scf(s: &Sys, r: Ref, c: &RhfConfig) -> ScfResult {
    let ctx = ParallelContext::default();
    let op = Operator::coulomb();
    let res = match r {
        Ref::Rks => solve_rhf(&ctx, &s.mol, &s.prep, op, &s.bounds, c),
        Ref::Uks => solve_uhf(&ctx, &s.mol, &s.prep, &s.bounds, c),
        Ref::Roks => solve_rohf(&ctx, &s.mol, &s.prep, op, &s.bounds, c),
    }
    .unwrap();
    assert!(res.converged, "SCF did not converge");
    res
}

fn without_route(r: &ScfResult) -> ScfResult {
    let mut r = r.clone();
    r.df_jk = None;
    r
}

fn coarse_grids() -> KsGradGrids {
    KsGradGrids {
        main: AtomicGridConfig {
            n_radial: 40,
            n_angular: 86,
            prune: None,
            weight_cut: None,
            partition: ferric_dft::becke::PartitionScheme::Becke,
        },
        nlc: AtomicGridConfig {
            n_radial: 30,
            n_angular: 50,
            prune: None,
            weight_cut: None,
            partition: ferric_dft::becke::PartitionScheme::Becke,
        },
    }
}

fn sites() -> PolarizableSites {
    PolarizableSites {
        sites: vec![
            PolarizableSite {
                x: 4.0,
                y: -1.0,
                z: 2.0,
                alpha: 8.0,
            },
            PolarizableSite {
                x: -3.5,
                y: 2.0,
                z: -2.5,
                alpha: 6.0,
            },
        ],
        thole_a: Some(2.1304),
        exclusions: vec![],
        excluded_charges: vec![],
        dipole_zeta: 1e4,
        max_sites_dense: 4000,
    }
}

fn dipoles() -> Array2<f64> {
    Array2::from_shape_vec((2, 3), vec![0.03, -0.01, 0.02, -0.02, 0.015, 0.01]).unwrap()
}

/// A density perturbation (symmetric) for the `_for_density` entry points.
fn bump(d: &Array2<f64>) -> Array2<f64> {
    let n = d.nrows();
    Array2::from_shape_fn((n, n), |(i, j)| {
        d[(i, j)] + 1e-3 * (((i + j) % 5) as f64 - 2.0)
    })
}

fn bits(g: &Array2<f64>) -> Vec<u64> {
    g.iter().map(|v| v.to_bits()).collect()
}

fn all_cases() -> Vec<(&'static str, Array2<f64>)> {
    let op = Operator::coulomb();
    let mut out: Vec<(&'static str, Array2<f64>)> = Vec::new();

    // ---- closed shell (RKS) on water ------------------------------------
    let w = sys(WATER, 1);
    let (m, p, b, bs) = (&w.mol, &w.prep, &w.bounds, &w.bs);
    let pbe = scf(&w, Ref::Rks, &cfg("pbe", false, None));
    out.push((
        "rks_pbe_ri",
        ks_gradient_closed(m, p, bs, op, b, "pbe", &pbe, None).unwrap(),
    ));
    out.push((
        "rks_pbe_coarse",
        ks_gradient_closed_with_exchange_on_grids(
            m,
            p,
            bs,
            op,
            b,
            "pbe",
            &pbe,
            None,
            None,
            &coarse_grids(),
        )
        .unwrap(),
    ));
    out.push((
        "rks_pbe_polar",
        ks_gradient_closed_with_polarizable(
            m,
            p,
            bs,
            op,
            b,
            "pbe",
            &pbe,
            None,
            Some(&sites()),
            Some(&dipoles()),
        )
        .unwrap(),
    ));
    out.push((
        "rks_pbe_polar_coarse",
        ks_gradient_closed_with_polarizable_on_grids(
            m,
            p,
            bs,
            op,
            b,
            "pbe",
            &pbe,
            None,
            Some(&sites()),
            Some(&dipoles()),
            &coarse_grids(),
        )
        .unwrap(),
    ));
    {
        let d = bump(pbe.density_r());
        let wd = bump(&ferric_scf::gradient::build_energy_weighted_density(
            &pbe, 5,
        ));
        out.push((
            "rks_pbe_for_density",
            ks_gradient_closed_for_density(
                m,
                p,
                bs,
                op,
                b,
                "pbe",
                &pbe,
                None,
                None,
                &d,
                &wd,
                &KsGradGrids::default(),
            )
            .unwrap(),
        ));
    }
    out.push((
        "rks_pbe_xc_only",
        xc_gradient_closed(m, p, bs, "pbe", pbe.density_r(), &KsGradGrids::default()).unwrap(),
    ));
    let b3 = scf(&w, Ref::Rks, &cfg("b3lyp", true, None));
    out.push((
        "rks_b3lyp_exact",
        ks_gradient_closed(m, p, bs, op, b, "b3lyp", &b3, None).unwrap(),
    ));
    let wb = scf(&w, Ref::Rks, &cfg("HYB_GGA_XC_WB97X", false, None));
    out.push((
        "rks_wb97x_routed",
        ks_gradient_closed(m, p, bs, op, b, "HYB_GGA_XC_WB97X", &wb, None).unwrap(),
    ));
    out.push((
        "rks_wb97x_exact_rsh",
        ks_gradient_closed(
            m,
            p,
            bs,
            op,
            b,
            "HYB_GGA_XC_WB97X",
            &without_route(&wb),
            None,
        )
        .unwrap(),
    ));
    let cx = cosx();
    let b3c = scf(&w, Ref::Rks, &cfg("b3lyp", false, Some(cx.clone())));
    out.push((
        "rks_b3lyp_rijcosx",
        ks_gradient_closed_with_exchange(m, p, bs, op, b, "b3lyp", &b3c, None, Some(&cx)).unwrap(),
    ));
    out.push((
        "rks_b3lyp_cosx_4c_j",
        ks_gradient_closed_with_exchange(
            m,
            p,
            bs,
            op,
            b,
            "b3lyp",
            &without_route(&b3c),
            None,
            Some(&cx),
        )
        .unwrap(),
    ));
    let scan = scf(&w, Ref::Rks, &cfg("scan", false, None));
    out.push((
        "rks_scan",
        ks_gradient_closed(m, p, bs, op, b, "scan", &scan, None).unwrap(),
    ));
    let lda = scf(&w, Ref::Rks, &cfg("lda", false, None));
    out.push((
        "rks_lda",
        ks_gradient_closed(m, p, bs, op, b, "lda", &lda, None).unwrap(),
    ));
    let wbv = scf(&w, Ref::Rks, &cfg("wB97X-V", false, None));
    out.push((
        "rks_wb97xv_coarse",
        ks_gradient_closed_with_exchange_on_grids(
            m,
            p,
            bs,
            op,
            b,
            "wB97X-V",
            &wbv,
            None,
            None,
            &coarse_grids(),
        )
        .unwrap(),
    ));

    // ---- open shell (UKS, ROKS) on NH2 ----------------------------------
    let o = sys(NH2, 2);
    let (m, p, b, bs) = (&o.mol, &o.prep, &o.bounds, &o.bs);
    for (r, tag) in [(Ref::Uks, "uks"), (Ref::Roks, "roks")] {
        let plain = |xc: &str, res: &ScfResult| match r {
            Ref::Uks => ks_gradient_uks(m, p, bs, op, b, xc, res, None).unwrap(),
            _ => ks_gradient_roks(m, p, bs, op, b, xc, res, None).unwrap(),
        };
        let with_x = |xc: &str, res: &ScfResult, c: Option<&CosxConfig>| match r {
            Ref::Uks => ks_gradient_uks_with_exchange(m, p, bs, op, b, xc, res, None, c).unwrap(),
            _ => ks_gradient_roks_with_exchange(m, p, bs, op, b, xc, res, None, c).unwrap(),
        };
        let on_grids = |xc: &str, res: &ScfResult| match r {
            Ref::Uks => ks_gradient_uks_with_exchange_on_grids(
                m,
                p,
                bs,
                op,
                b,
                xc,
                res,
                None,
                None,
                &coarse_grids(),
            )
            .unwrap(),
            _ => ks_gradient_roks_with_exchange_on_grids(
                m,
                p,
                bs,
                op,
                b,
                xc,
                res,
                None,
                None,
                &coarse_grids(),
            )
            .unwrap(),
        };
        let name = |s: &str| -> &'static str { Box::leak(format!("{tag}_{s}").into_boxed_str()) };

        let pbe = scf(&o, r, &cfg("pbe", false, None));
        out.push((name("pbe_ri"), plain("pbe", &pbe)));
        out.push((name("pbe_coarse"), on_grids("pbe", &pbe)));
        let b3 = scf(&o, r, &cfg("b3lyp", true, None));
        out.push((name("b3lyp_exact"), plain("b3lyp", &b3)));
        let wb = scf(&o, r, &cfg("HYB_GGA_XC_WB97X", false, None));
        out.push((name("wb97x_routed"), plain("HYB_GGA_XC_WB97X", &wb)));
        out.push((
            name("wb97x_exact_rsh"),
            plain("HYB_GGA_XC_WB97X", &without_route(&wb)),
        ));
        let cx = cosx();
        let b3c = scf(&o, r, &cfg("b3lyp", true, Some(cx.clone())));
        out.push((name("b3lyp_cosx"), with_x("b3lyp", &b3c, Some(&cx))));
        out.push((name("b3lyp_cosx_none"), with_x("b3lyp", &b3c, None)));
        {
            let da = bump(&pbe.density_alpha);
            let db = pbe.density_beta.clone().unwrap();
            let wd = bump(&da);
            let f = match r {
                Ref::Uks => ks_gradient_uks_for_density,
                _ => ks_gradient_roks_for_density,
            };
            out.push((
                name("pbe_for_density"),
                f(
                    m,
                    p,
                    bs,
                    op,
                    b,
                    "pbe",
                    &pbe,
                    None,
                    None,
                    &da,
                    &db,
                    &wd,
                    &KsGradGrids::default(),
                )
                .unwrap(),
            ));
        }
        if let Ref::Uks = r {
            out.push((
                name("pbe_polar"),
                ks_gradient_uks_with_polarizable(
                    m,
                    p,
                    bs,
                    op,
                    b,
                    "pbe",
                    &pbe,
                    None,
                    Some(&sites()),
                    Some(&dipoles()),
                )
                .unwrap(),
            ));
            out.push((
                name("pbe_xc_only"),
                xc_gradient_open(
                    m,
                    p,
                    bs,
                    "pbe",
                    (&pbe.density_alpha, pbe.density_beta.as_ref().unwrap()),
                    &KsGradGrids::default(),
                )
                .unwrap(),
            ));
            let scan = scf(&o, r, &cfg("scan", false, None));
            out.push((name("scan"), plain("scan", &scan)));
            let wbv = scf(&o, r, &cfg("wB97X-V", false, None));
            out.push((name("wb97xv_coarse"), on_grids("wB97X-V", &wbv)));
        }
    }
    out
}

/// Bits recorded on origin/main 37c375c42 (the code before the
/// perf-2026-12-05 batch) with this file's settings: NH2 for the open-shell
/// cases and a tight SCF (energy_conv 1e-12, density_conv 1e-10), at which
/// two recordings agree bit for bit. At the earlier 1e-8 / 1e-6 the
/// gradients moved by up to 5e-7 with the SCF's stopping point, so the 1e-10
/// bar measured the SCF trajectory rather than the gradient code.
const EXPECTED: &[(&str, &[u64])] = &[
    (
        "rks_pbe_ri",
        &[
            0x3f5c6c61a3e7d874,
            0x3f87ec07866b5d90,
            0xbfc1dc03b6c2d74e,
            0xbf68a043acc0ed3a,
            0xbfb19aafc027266c,
            0x3fb38e9a643a0140,
            0x3f54d425b599dd44,
            0x3fad3a5d9eb3791c,
            0x3fb0296d094ba636,
        ],
    ),
    (
        "rks_pbe_coarse",
        &[
            0x3f5d7aa64393a9a4,
            0x3f87c01f81d30597,
            0xbfc1e9affef17968,
            0xbf693d4889377166,
            0xbfb18c13f1bc11f2,
            0x3fb398256976365a,
            0x3f54ffeacedbb9b0,
            0x3fad282003035eec,
            0x3fb03b3a946cb836,
        ],
    ),
    (
        "rks_pbe_polar",
        &[
            0x3f616ca019cb536f,
            0x3f879e86e039dc86,
            0xbfc1ec4489fb6db2,
            0xbf68855d8ccf3179,
            0xbfb1a5bf5b87c442,
            0x3fb3a1e279494ad3,
            0x3f540bdaa6e05f5c,
            0x3fad56457e033c1f,
            0x3fb03844bd8951f7,
        ],
    ),
    (
        "rks_pbe_polar_coarse",
        &[
            0x3f61f3c269a13c07,
            0x3f87729edba1848d,
            0xbfc1f9f0d22a0fcc,
            0xbf6922626945b5a5,
            0xbfb197238d1cafc8,
            0x3fb3ab6d7e857fed,
            0x3f54379fc0223bc8,
            0x3fad4407e25321ef,
            0x3fb04a1248aa63f7,
        ],
    ),
    (
        "rks_pbe_for_density",
        &[
            0x3f690acad7b73b30,
            0x3f932b86e9b5985e,
            0xbfc2e42ff4b8671c,
            0xbf6b82d856a827cc,
            0xbfb3e36f9a583394,
            0x3fb49e9f49a93ec4,
            0x3f33c06bf7870850,
            0x3fae311bbfd59578,
            0x3fb129c09fc787be,
        ],
    ),
    (
        "rks_pbe_xc_only",
        &[
            0xbf655e1138f5ceae,
            0x3f7bbaec305e6981,
            0x3fd2d44db51a6f91,
            0x3f7fd8fe065ce063,
            0x3fc89297bb32be0a,
            0xbfc32e02e77899a8,
            0xbf7529f569e201c7,
            0xbfc9706f1cb5b079,
            0xbfc27a9882bc448d,
        ],
    ),
    (
        "rks_b3lyp_exact",
        &[
            0x3f5ab9b03e0d1712,
            0x3f888a5f72a93274,
            0xbfc05c38a1a91e5a,
            0xbf66d975ac12bf5a,
            0xbfb05ed1ca521004,
            0x3fb20a4cf88ffc65,
            0x3f52f93b1a17f018,
            0x3faa9b0bb7f9d6ec,
            0x3fad5c48958471b4,
        ],
    ),
    (
        "rks_wb97x_routed",
        &[
            0x3f5a0b05c2ca5e1a,
            0x3f893c2668c5ae1c,
            0xbfbee911e5b96950,
            0xbf64fe4eafc1f2f6,
            0xbfae479c2d9503f0,
            0x3fb1218be67796ff,
            0x3f4fe32f397350a0,
            0x3fa7f89293639d04,
            0x3fab8f0bfe838d64,
        ],
    ),
    (
        "rks_wb97x_exact_rsh",
        &[
            0x3f5a0bafe1fe4f36,
            0x3f893d4f4e8ad078,
            0xbfbee9a6ee4665d8,
            0xbf64fec1c20d8872,
            0xbfae484173ad3de8,
            0x3fb121e63d69ce53,
            0x3f4fe3a74439c450,
            0x3fa7f8eda00a8ec4,
            0x3fab8f8161b91898,
        ],
    ),
    (
        "rks_b3lyp_rijcosx",
        &[
            0x3f5aea504fcf7dde,
            0x3f888445876cf3bb,
            0xbfc059754250a10b,
            0xbf66f08e67e9e960,
            0xbfb06055d46f6440,
            0x3fb207bb781a6dce,
            0x3f52f6cc80041bc8,
            0x3faa9f9a47038d18,
            0x3fad565e190d9862,
        ],
    ),
    (
        "rks_b3lyp_cosx_4c_j",
        &[
            0x3f5aeb10d47387de,
            0x3f88858ff91b3cfb,
            0xbfc059cac1c95bbb,
            0xbf66f11b85c43da0,
            0xbfb060bd5be0f890,
            0x3fb20822cc990cfe,
            0x3f52f7263714ba68,
            0x3faaa016b97b2398,
            0x3fad56e56df343c2,
        ],
    ),
    (
        "rks_scan",
        &[
            0x3f5a3fe12c83708e,
            0x3f886adbe9d31ceb,
            0xbfc006eaf820ba94,
            0xbf655e4c7ce136f4,
            0xbfaea3a405513c54,
            0x3fb1aeadd9383eae,
            0x3f507cb7cd3eb230,
            0x3fa888ed0adc7458,
            0x3facbe502e1262a4,
        ],
    ),
    (
        "rks_lda",
        &[
            0x3f5b0002890e757e,
            0x3f886a521579fc40,
            0xbfc09a92c2b135e0,
            0xbf677790e75116e0,
            0xbfb0e0eb12e28d6a,
            0x3fb24a2c31bf8c26,
            0x3f53ef1f459433a0,
            0x3faba741a0669944,
            0x3fadd5f2a745ac58,
        ],
    ),
    (
        "rks_wb97xv_coarse",
        &[
            0x3f5ad0b3c60be981,
            0x3f88ed15b9c809f0,
            0xbfbfb57455522809,
            0xbf6632bc2892f786,
            0xbfaf0f323427869b,
            0x3fb188a609581f30,
            0x3f5194c48b1b0074,
            0x3fa8d3ecc5b57d31,
            0x3fac599c97f40063,
        ],
    ),
    (
        "uks_pbe_ri",
        &[
            0x3f5fed511b263c4c,
            0x3f93ab848f0217b2,
            0x3fbb4351d9788d64,
            0xbf5c816529eac708,
            0xbfaee02778abe2d0,
            0xbfaf0191f11955d0,
            0xbf2b5f5f89dea3f3,
            0x3fa50a65312ad7d4,
            0xbfa78511c1d7c694,
        ],
    ),
    (
        "uks_pbe_coarse",
        &[
            0x3f6021ead8e2e67c,
            0x3f939db22bd1569b,
            0x3fbb3480b3bfcf14,
            0xbf5caf42910e1660,
            0xbfaee96726d9af94,
            0xbfaefa3f7e095698,
            0xbf2ca49905c18834,
            0x3fa51a8e10f0fcd4,
            0xbfa76ec1e9764c28,
        ],
    ),
    (
        "uks_b3lyp_exact",
        &[
            0x3f5d2973b586f050,
            0x3f93b78f0ede9a1e,
            0x3fb88f1eeca025f2,
            0xbf5a52aa8cf722ac,
            0xbfacec168d95885c,
            0xbfac51aa21c6f4e4,
            0xbf26b6494473cd28,
            0x3fa3104f06264020,
            0xbfa4cc93b779979e,
        ],
    ),
    (
        "uks_wb97x_routed",
        &[
            0x3f5b5df4a52bcf90,
            0x3f9407342411e7a4,
            0x3fb72cf2a61adeb2,
            0xbf58857346a4b2da,
            0xbfab6539d1f2d960,
            0xbfab031dcc8a6244,
            0xbf26c40af43b5cd1,
            0x3fa1619fbfe9e58c,
            0xbfa356c77fab5d40,
        ],
    ),
    (
        "uks_wb97x_exact_rsh",
        &[
            0x3f5b5df3ea154df8,
            0x3f94071dcce3059a,
            0x3fb72cf6664397e6,
            0xbf58856f1b0e32ba,
            0xbfab653041d49eb0,
            0xbfab031d48329100,
            0xbf26c426783b50f9,
            0x3fa161a15b631bf4,
            0xbfa356cf8454a0f0,
        ],
    ),
    (
        "uks_b3lyp_cosx",
        &[
            0x3f5d446af4f0d89a,
            0x3f93b7edae31fd4a,
            0x3fb88be19394e19a,
            0xbf5a6aa4c076706c,
            0xbfacf04498213bcc,
            0xbfac4d8774261328,
            0xbf26ce31a3c4d76b,
            0x3fa3144dc1084058,
            0xbfa4ca3bb303f0a0,
        ],
    ),
    (
        "uks_b3lyp_cosx_none",
        &[
            0x3f5d2984b088d77a,
            0x3f93b7a87895fe34,
            0x3fb88efe5c22671a,
            0xbf5a52c3c52b3b8c,
            0xbfacebdd7325558c,
            0xbfac518af0f48a28,
            0xbf26b6075ade777f,
            0x3fa3100936da5918,
            0xbfa4cc71c7508520,
        ],
    ),
    (
        "uks_pbe_for_density",
        &[
            0xbf591aaeac173b40,
            0x3f9785ecdbac783d,
            0xbfc895371036b970,
            0x3f643a009d97109e,
            0x3fb35aa419abc2a0,
            0x3fb5ceee792d4a84,
            0xbf4eb2a51e2e761c,
            0xbfb93c1f5096e046,
            0x3fbb5b7fa74026a6,
        ],
    ),
    (
        "uks_pbe_polar",
        &[
            0x3f5f90da409c9902,
            0x3f9399c7bf52f982,
            0x3fbb5f7be932a481,
            0xbf5dd9e478dd327b,
            0xbfaef07db7d33d20,
            0xbfaf166a17ff9ed2,
            0xbf35b1fc4fd75f12,
            0x3fa52c261707182a,
            0xbfa7a5e271b0e899,
        ],
    ),
    (
        "uks_pbe_xc_only",
        &[
            0xbf72698c160288fd,
            0x3f4ea6b21effb043,
            0xbfd210bad1b0333f,
            0x3f722af452e5dcc6,
            0x3fc62ec53f46e40c,
            0x3fc1cf160b07aa64,
            0x3f0f4be18e4a3783,
            0xbfc64d6bf165e37b,
            0x3fc2525f9858bc8b,
        ],
    ),
    (
        "uks_scan",
        &[
            0x3f59ad761f6dd8d0,
            0x3f93b868658c253a,
            0x3fb823ed35823f50,
            0xbf57a3d449e594e0,
            0xbfabb15286927cc8,
            0xbfabe886bc8858e4,
            0xbf204d0eac2ba503,
            0x3fa1d51e53cc5c4c,
            0xbfa45f53ae7dd754,
        ],
    ),
    (
        "uks_wb97xv_coarse",
        &[
            0x3f5c826d684ee2c7,
            0x3f940ae6b6cf5040,
            0x3fb7a339555b29cb,
            0xbf598e8262daf3ac,
            0xbfabd900ee5fc406,
            0xbfab7ddf11fc5191,
            0xbf279f582b9fb3df,
            0x3fa1d38d92f81a08,
            0xbfa3c89398ba018d,
        ],
    ),
    (
        "roks_pbe_ri",
        &[
            0x3f5ff2506d840344,
            0x3f93add8a9b50625,
            0x3fbb47c066c26f14,
            0xbf5c7f6f1dbb0520,
            0xbfaed50be831d3bc,
            0xbfaf06a349c5deac,
            0xbf2b970a7e49eed6,
            0x3fa4fe1f93574fa8,
            0xbfa788dd83beffec,
        ],
    ),
    (
        "roks_pbe_coarse",
        &[
            0x3f60246ef2958952,
            0x3f93a009824c12ce,
            0x3fbb38f7d1a331a4,
            0xbf5cad22a43ec438,
            0xbfaede5698b8a32c,
            0xbfaeff5678bd7c20,
            0xbf2cddda0770bf4b,
            0x3fa50e51d7929f5c,
            0xbfa772992a88ea48,
        ],
    ),
    (
        "roks_b3lyp_exact",
        &[
            0x3f5d2ea3e9951602,
            0x3f93ba7e532155d8,
            0x3fb8939e17d7f02a,
            0xbf5a4f32f3faeade,
            0xbfacdcfd74457158,
            0xbfac56f846466a46,
            0xbf26fb87acca0f8e,
            0x3fa2ffbe4ab4cdd8,
            0xbfa4d043e969af28,
        ],
    ),
    (
        "roks_wb97x_routed",
        &[
            0x3f5b52cd15637a14,
            0x3f940a4327f28138,
            0x3fb724bae6a827b0,
            0xbf587381d16217b6,
            0xbfab4491ef9a1314,
            0xbfaafbcb1be696da,
            0xbf26fa5a200c28a7,
            0x3fa13f705ba0d114,
            0xbfa34daab169bc28,
        ],
    ),
    (
        "roks_wb97x_exact_rsh",
        &[
            0x3f5b52cc4a9fe1f0,
            0x3f940a2cd18e9bae,
            0x3fb724be970bdea4,
            0xbf58737d9bcc0526,
            0xbfab44885a8a0e58,
            0xbfaafbca87eff906,
            0xbf26fa75769ffc19,
            0x3fa13f71f1c2bf14,
            0xbfa34db2a627c808,
        ],
    ),
    (
        "roks_b3lyp_cosx",
        &[
            0x3f5d49b0c5576d60,
            0x3f93badc94a9148a,
            0x3fb8905f0160ab16,
            0xbf5a673d63e35506,
            0xbface12c9d0e53b0,
            0xbfac52d4040bc7c0,
            0xbf27139b0b983d3c,
            0x3fa303be52b9d33c,
            0xbfa4cde9feb5c926,
        ],
    ),
    (
        "roks_b3lyp_cosx_none",
        &[
            0x3f5d2eb8e73f77a0,
            0x3f93ba97d9e857f7,
            0x3fb8937d6754d4d6,
            0xbf5a4f4d1503dec6,
            0xbfacdcc438a14530,
            0xbfac56d8f95881a0,
            0xbf26fb5e91d43f0c,
            0x3fa2ff784bad22fc,
            0xbfa4d021d5516286,
        ],
    ),
    (
        "roks_pbe_for_density",
        &[
            0xbf5acccb9d23e694,
            0x3f974cd3725599ce,
            0xbfc96657dad91a9e,
            0x3f64f36f6e6224ae,
            0x3fb412cbc1dcf00c,
            0x3fb6a39e62f5f488,
            0xbf4e34267f3ff31a,
            0xbfb9e6009e72558c,
            0x3fbc291152bc3e50,
        ],
    ),
];

/// Per-component tolerance (Hartree/Bohr) for the default, cross-machine mode.
const TOL: f64 = 1e-10;

#[test]
fn ks_gradients_match_recorded() {
    let cases = all_cases();
    if EXPECTED.is_empty() {
        for (name, g) in &cases {
            let hex: Vec<String> = bits(g).iter().map(|b| format!("0x{b:016x}")).collect();
            println!("    (\"{name}\", &[{}]),", hex.join(", "));
        }
        panic!("EXPECTED is empty: recorded table printed above");
    }
    let bit_exact = std::env::var("FERRIC_GRADIENT_BIT_EXACT").is_ok_and(|v| v == "1");
    assert_eq!(cases.len(), EXPECTED.len(), "case count");
    for ((name, g), (ename, ebits)) in cases.iter().zip(EXPECTED) {
        assert_eq!(name, ename);
        assert_eq!(
            g.ncols(),
            3,
            "{name}: gradient must have three Cartesian columns"
        );
        if bit_exact {
            assert_eq!(bits(g).as_slice(), *ebits, "{name}: gradient bits changed");
            continue;
        }
        let got: Vec<f64> = g.iter().copied().collect();
        assert_eq!(got.len(), ebits.len(), "{name}: component count");
        for (i, (x, b)) in got.iter().zip(ebits.iter()).enumerate() {
            let want = f64::from_bits(*b);
            assert!(
                (x - want).abs() <= TOL,
                "{name}[{i}]: {x:e} vs recorded {want:e} (|diff| {:e} > {TOL:e})",
                (x - want).abs()
            );
        }
    }
}

/// The open-shell reference must not depend on rounding in the guess: from
/// the MINAO density and from three copies perturbed by 1e-6 (symmetric,
/// seeded), the ROKS B3LYP exact SCF of `cfg` must reach one energy, to
/// 1e-10 Ha (MEASURED 2026-12-05 on NH2: spread 2.8e-14 over nine starts).
/// The recorded table only guards the gradient code if every build reaches
/// the same SCF solution. Mutation: OH (2Pi, the system this file used
/// before) spreads 3.0e-6 over nine such starts and 2.6e-6 between two
/// guess builds that agree to 5e-15, and fails.
#[test]
fn open_shell_reference_is_guess_insensitive() {
    let xyz = NH2;
    let s = sys(xyz, 2);
    let d0 = ferric_scf::guess::minao_projection_guess(&s.mol, &s.prep, &s.bs).unwrap();
    let n = d0.nrows();
    let mut energies = Vec::new();
    for seed in 0u64..4 {
        let mut state = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64 / (1u64 << 53) as f64) - 0.5
        };
        let mut p = Array2::<f64>::zeros((n, n));
        for i in 0..n {
            for j in 0..=i {
                let v = next();
                p[(i, j)] = v;
                p[(j, i)] = v;
            }
        }
        let amp = if seed == 0 { 0.0 } else { 1e-6 };
        let mut c = cfg("b3lyp", true, None);
        c.init_guess_density = Some(&d0 + &(&p * amp));
        energies.push(scf(&s, Ref::Roks, &c).energy);
    }
    let lo = energies.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = energies.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    assert!(
        hi - lo <= 1e-10,
        "the open-shell reference depends on the guess: energies {energies:?} (spread {:e})",
        hi - lo
    );
}
