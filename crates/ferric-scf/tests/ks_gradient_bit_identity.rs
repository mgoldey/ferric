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
//! Re-recorded 2026-12-20 when the default KS grid went from 75 x 110 to
//! 75 x 302 (every case moved: each reference SCF runs on the default grid).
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
            0x3f5c5a7d9b17571c,
            0x3f87f315f5981baa,
            0xbfc1db802c6f9f22,
            0xbf689c75f64ca360,
            0xbfb19a4a206e0f76,
            0x3fb38e3962ab60b0,
            0x3f54de6e5181a8dc,
            0x3fad37cec3761798,
            0x3fb028c6f633d4f4,
        ],
    ),
    (
        "rks_pbe_coarse",
        &[
            0x3f5d7a8287a4adcc,
            0x3f87c03567c14bf7,
            0xbfc1e9abec7397e6,
            0xbf693d4d47d297c6,
            0xbfb18c12f5914a3e,
            0x3fb398221264e8b0,
            0x3f55001807ffe3f8,
            0x3fad281891324790,
            0x3fb03b35c68243fc,
        ],
    ),
    (
        "rks_pbe_polar",
        &[
            0x3f6163aeb8e52e86,
            0x3f87a5953fa54161,
            0xbfc1ebc1014dc0f1,
            0xbf68818fc31410b7,
            0xbfb1a559bc1f922f,
            0x3fb3a18179862046,
            0x3f541622908f802e,
            0x3fad53b6a337495e,
            0x3fb0379eab6b11da,
        ],
    ),
    (
        "rks_pbe_polar_coarse",
        &[
            0x3f61f3b12f2bd9de,
            0x3f8772b4b1ce71ae,
            0xbfc1f9ecc151b9b5,
            0xbf692267149a051d,
            0xbfb197229142ccf7,
            0x3fb3ab6a293fa846,
            0x3f5437cc470dbb4a,
            0x3fad440070f37956,
            0x3fb04a0d7bb980e2,
        ],
    ),
    (
        "rks_pbe_for_density",
        &[
            0x3f6901d690f40e0c,
            0x3f932f0f07c8009a,
            0xbfc2e3ac9a430efc,
            0xbf6b7f09c462d0a2,
            0xbfb3e30a6f235868,
            0x3fb49e3e82c7eaf2,
            0x3f33e9999b7b6090,
            0x3fae2e8d5a62a988,
            0x3fb1291ab1be2c0c,
        ],
    ),
    (
        "rks_pbe_xc_only",
        &[
            0xbf656706fbe92992,
            0x3f7bc8e17b920ed3,
            0x3fd2d48de6974c1f,
            0x3f7fdae290737670,
            0x3fc892ca41d2a925,
            0xbfc32e324c844620,
            0xbf75275f127ef339,
            0xbfc971114daf39aa,
            0xbfc27ae980aa5276,
        ],
    ),
    (
        "rks_b3lyp_exact",
        &[
            0x3f5aaa88d9a54ea0,
            0x3f888ffc410e943b,
            0xbfc05bd6a0ae1b28,
            0xbf66d77232b5fafa,
            0xbfb05e7962bfe444,
            0x3fb20a08166f24ca,
            0x3f53045b8bc62994,
            0x3faa98f3b53c289c,
            0x3fad5b4a55da1012,
        ],
    ),
    (
        "rks_wb97x_routed",
        &[
            0x3f5a05dec89ffe80,
            0x3f89413f631e46e8,
            0xbfbee7b244c8b994,
            0xbf64f5111f21c7a6,
            0xbfae4768da021f64,
            0x3fb120fc7e406721,
            0x3f4fc886eb476290,
            0x3fa7f719013a8f20,
            0x3fab8d6b8d1091bc,
        ],
    ),
    (
        "rks_wb97x_exact_rsh",
        &[
            0x3f5a0688e79cc750,
            0x3f894268480b60c6,
            0xbfbee8474d878d4c,
            0xbf64f58431ab77fe,
            0xbfae480e203d0fb4,
            0x3fb12156d542641d,
            0x3f4fc8fef7749258,
            0x3fa7f7740e3a3a10,
            0x3fab8de0f08a3fa4,
        ],
    ),
    (
        "rks_b3lyp_rijcosx",
        &[
            0x3f5adb28bad7c63c,
            0x3f8889e260cf5195,
            0xbfc0591340be432d,
            0xbf66ee8af5d52444,
            0xbfb05ffd6ba09e90,
            0x3fb207769575d5cd,
            0x3f5301ed30d30a44,
            0x3faa9d823f0d6ff4,
            0x3fad555fd80d4fd4,
        ],
    ),
    (
        "rks_b3lyp_cosx_4c_j",
        &[
            0x3f5adbe93f47df5c,
            0x3f888b2cd0fcb7a5,
            0xbfc05968c052344d,
            0xbf66ef1813b1a7e4,
            0xbfb06064f31eea90,
            0x3fb207dde9ff1ddd,
            0x3f530246e81bf724,
            0x3faa9dfeb1feaef4,
            0x3fad55e72d4a8474,
        ],
    ),
    (
        "rks_scan",
        &[
            0x3f5a4d41e0a6f7f2,
            0x3f886c3db2316422,
            0xbfc005fccad75d3a,
            0xbf655fda1a4052e4,
            0xbfaea267b41253ac,
            0x3fb1adc715404cc2,
            0x3f50727253d85fa0,
            0x3fa88758478600f4,
            0x3facbc6500dcc8a4,
        ],
    ),
    (
        "rks_lda",
        &[
            0x3f5aef34ba8b61cc,
            0x3f887112873df282,
            0xbfc09a1eff1d80aa,
            0xbf6774c03bbc423c,
            0xbfb0e0884214bbb0,
            0x3fb249d8420ba6f2,
            0x3f53fa4bbcecb574,
            0x3faba4cbe259fa24,
            0x3fadd4cb785e9eac,
        ],
    ),
    (
        "rks_wb97xv_coarse",
        &[
            0x3f5ad09be5d07efe,
            0x3f88ed24a74caffd,
            0xbfbfb56f2e138118,
            0xbf6632bbef689e8c,
            0xbfaf0f30f59cf00c,
            0x3fb188a3e8dcc72b,
            0x3f5194dbf901fed0,
            0x3fa8d3e7cbc9c1f1,
            0x3fac59968a6d67c7,
        ],
    ),
    (
        "uks_pbe_ri",
        &[
            0x3f5fe759218d4340,
            0x3f93ae3cbb2325b0,
            0x3fbb430a354f13a8,
            0xbf5c7bca777edb28,
            0xbfaedf9ab84452b0,
            0xbfaf01667489f64c,
            0xbf2b5c755072572b,
            0x3fa5087c5ab2b86c,
            0xbfa784adf6142f7c,
        ],
    ),
    (
        "uks_pbe_coarse",
        &[
            0x3f6021e78c0bcd5c,
            0x3f939db82b4a4a2a,
            0x3fbb347dd1195084,
            0xbf5caf3ceb1e1c48,
            0xbfaee9667eec20f4,
            0xbfaefa3d7c0e2f00,
            0xbf2ca49167d5fd86,
            0x3fa51a8a6946fc34,
            0xbfa76ebe262471a4,
        ],
    ),
    (
        "uks_b3lyp_exact",
        &[
            0x3f5d25719d71f5ae,
            0x3f93b9c0aaa38302,
            0x3fb88ef83e5ecb80,
            0xbf5a4efc19cd9d60,
            0xbfaceba03cb53ef0,
            0xbfac519afd46edf2,
            0xbf26b3ac1d16380c,
            0x3fa30ebfe7638690,
            0xbfa4cc557f76ea6a,
        ],
    ),
    (
        "uks_wb97x_routed",
        &[
            0x3f5b559644729770,
            0x3f940905cd56d30a,
            0x3fb72c9dcd5ccb3e,
            0xbf587d508ebaa0ee,
            0xbfab64fda5fc52d4,
            0xbfab02b8569b95a8,
            0xbf26c22dadbccd8a,
            0x3fa1607abf50ebd4,
            0xbfa35683441e0a5a,
        ],
    ),
    (
        "uks_wb97x_exact_rsh",
        &[
            0x3f5b5595895f6bd0,
            0x3f9408ef76241bb9,
            0x3fb72ca18d80ae1a,
            0xbf587d4c6325649e,
            0xbfab64f415d7b234,
            0xbfab02b7d23e83a8,
            0xbf26c24931cd5307,
            0x3fa1607c5ac5a6e4,
            0xbfa3568b48c2e216,
        ],
    ),
    (
        "uks_b3lyp_cosx",
        &[
            0x3f5d4068dcbffe40,
            0x3f93ba1f49a1dffa,
            0x3fb88bbae5465a58,
            0xbf5a66f64d0dceae,
            0xbfacefce474d9954,
            0xbfac4d784f9c8c78,
            0xbf26cb947d85ffed,
            0x3fa312bea27cb054,
            0xbfa4c9fd7af066f2,
        ],
    ),
    (
        "uks_b3lyp_cosx_none",
        &[
            0x3f5d258298d59c00,
            0x3f93b9da13e3b9ab,
            0x3fb88ed7adcf5d98,
            0xbf5a4f155258076e,
            0xbfaceb67226270f4,
            0xbfac517bcc616c98,
            0xbf26b36a33e12631,
            0x3fa30e7a18709b74,
            0xbfa4cc338f3d8d32,
        ],
    ),
    (
        "uks_pbe_for_density",
        &[
            0xbf5920ae7ada9b9c,
            0x3f9788a199e0837f,
            0xbfc8955ac312d51a,
            0x3f643cd27b26f264,
            0x3fb35aeb0a11b3d6,
            0x3fb5cf04804466da,
            0xbf4eb1ecf6e5bc7d,
            0xbfb93d137089d7e6,
            0x3fbb5bb105e13d5c,
        ],
    ),
    (
        "uks_pbe_polar",
        &[
            0x3f5f8ae2f7dcda18,
            0x3f939c7fe7c38ddb,
            0x3fbb5f344616b1bd,
            0xbf5dd449fed9aeb6,
            0xbfaeeff0f71c1de8,
            0xbfaf163e9bbd50ad,
            0xbf35b089acf65277,
            0x3fa52a3d40cc4194,
            0xbfa7a57ea67994d2,
        ],
    ),
    (
        "uks_pbe_xc_only",
        &[
            0xbf726b0a410aaad0,
            0x3f4efd10ff92bd73,
            0xbfd210cc2706881e,
            0x3f722c5b95b83d86,
            0x3fc62ee85fea1bc4,
            0x3fc1cf20914458d5,
            0x3f0f5755a93a48f5,
            0xbfc64de570e9b075,
            0x3fc25277bcc8b809,
        ],
    ),
    (
        "uks_scan",
        &[
            0x3f59a35e1568d4f0,
            0x3f93b8bbc89f71d2,
            0x3fb8238e43641be0,
            0xbf579a1cc15470dc,
            0xbfabaff7421d2b1c,
            0xbfabe83477d53a20,
            0xbf204a0aa08af146,
            0x3fa1d3995dcd60a8,
            0xbfa45ee80ef4a290,
        ],
    ),
    (
        "uks_wb97xv_coarse",
        &[
            0x3f5c826443bb80a8,
            0x3f940aeac128bc74,
            0x3fb7a3385a5e1653,
            0xbf598e79c68f296d,
            0xbfabd9009be81cef,
            0xbfab7ddebb1c4b73,
            0xbf279f53e96555c7,
            0x3fa1d38b3b53bac9,
            0xbfa3c891f99fe331,
        ],
    ),
    (
        "roks_pbe_ri",
        &[
            0x3f5fec5a00840db4,
            0x3f93b090b520b624,
            0x3fbb4778c0af8018,
            0xbf5c79d60f0c3bdc,
            0xbfaed47f40abc4cc,
            0xbfaf0677d8de107c,
            0xbf2b941f8bba8c89,
            0x3fa4fc36e61b6b84,
            0xbfa78879a880f24c,
        ],
    ),
    (
        "roks_pbe_coarse",
        &[
            0x3f60246b999f46d8,
            0x3f93a00f82c040ad,
            0x3fbb38f4edae4890,
            0xbf5cad1cfee7e2cc,
            0xbfaede55efffb0a4,
            0xbfaeff54756c1828,
            0xbf2cddd1a2bea393,
            0x3fa50e4e2e9f91f8,
            0xbfa7729565f080e8,
        ],
    ),
    (
        "roks_b3lyp_exact",
        &[
            0x3f5d2aa2319ff0de,
            0x3f93bcafd4d55d2b,
            0x3fb893775b6b003a,
            0xbf5a4b84b4792da0,
            0xbfacdc8745135a8c,
            0xbfac56e920e49498,
            0xbf26f8ebe92c0e94,
            0x3fa2fe2f5aa8b364,
            0xbfa4d00595f1a098,
        ],
    ),
    (
        "roks_wb97x_routed",
        &[
            0x3f5b4a58e8ed6ce2,
            0x3f940c15ef4962f1,
            0x3fb72467cb919f50,
            0xbf586b45071f129e,
            0xbfab4453ac61b580,
            0xbfaafb66b224545e,
            0xbf26f89f0e717fa8,
            0x3fa13e48b4bd0510,
            0xbfa34d68e4feeee8,
        ],
    ),
    (
        "roks_wb97x_exact_rsh",
        &[
            0x3f5b4a581e2d93ea,
            0x3f940bff98e0f4fb,
            0x3fb7246b7bf03b68,
            0xbf586b40d18af91e,
            0xbfab444a174ac0d0,
            0xbfaafb661e281102,
            0xbf26f8ba65138340,
            0x3fa13e4a4ada476c,
            0xbfa34d70d9b86a8c,
        ],
    ),
    (
        "roks_b3lyp_cosx",
        &[
            0x3f5d45af0d52120c,
            0x3f93bd0e1607d353,
            0x3fb8903844e6968a,
            0xbf5a638f24272924,
            0xbface0b66de90058,
            0xbfac52c4dea08efa,
            0xbf2710ff494e111b,
            0x3fa3022f62e51ea0,
            0xbfa4cdabab2cd5e0,
        ],
    ),
    (
        "roks_b3lyp_cosx_none",
        &[
            0x3f5d2ab72fb9594c,
            0x3f93bcc95b24d1e8,
            0x3fb89356aad6270a,
            0xbf5a4b9ed5de60a4,
            0xbfacdc4e098cc598,
            0xbfac56c9d3e39eba,
            0xbf26f8c2cece909f,
            0x3fa2fde95bfa64c0,
            0xbfa4cfe381c8e680,
        ],
    ),
    (
        "roks_pbe_for_density",
        &[
            0xbf5ad2ca2a87ba60,
            0x3f974f883f83f506,
            0xbfc9667b9cf19fc4,
            0x3f64f640a37d7be2,
            0x3fb41312a8acbe1e,
            0x3fb6a3b470032f1c,
            0xbf4e336e38e71e08,
            0xbfb9e6f4b88dbc2c,
            0x3fbc2942c9e00dea,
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
