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
        },
        nlc: AtomicGridConfig {
            n_radial: 30,
            n_angular: 50,
            prune: None,
            weight_cut: None,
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
            0x3f5d7b0b36e7824c,
            0x3f87dd4618e8bab0,
            0xbfc1ca7af94c23e2,
            0xbf692791da07e356,
            0xbfb1a38af7ce6234,
            0x3fb37e75aa85d212,
            0x3f54d4187d27c0d8,
            0x3fad4fc469629ca0,
            0x3fb0168048127240,
        ],
    ),
    (
        "rks_pbe_coarse",
        &[
            0x3f5d7e5f22bc0762,
            0x3f87bca62837946c,
            0xbfc1e985570cd20c,
            0xbf693e5a35aaac56,
            0xbfb18b8bc5e3be72,
            0x3fb397c817c0fbd0,
            0x3f54fe554899c2b8,
            0x3fad27ee01b99a94,
            0x3fb03b4296589e3e,
        ],
    ),
    (
        "rks_pbe_polar",
        &[
            0x3f61f3f309b8a44a,
            0x3f878fc5cd1efed7,
            0xbfc1dabc2012eb9b,
            0xbf690ca5a77c7833,
            0xbfb1ae9a71296025,
            0x3fb391be40ab99f4,
            0x3f540bd18831ba17,
            0x3fad6bac3998f1e7,
            0x3fb0255832bbf6e0,
        ],
    ),
    (
        "rks_pbe_polar_coarse",
        &[
            0x3f61f59cffa2e6d5,
            0x3f876f25dc6dd893,
            0xbfc1f9c67dd399c5,
            0xbf69236e031f4133,
            0xbfb1969b3f3ebc63,
            0x3fb3ab10ade6c3b2,
            0x3f54360e53a3bbf7,
            0x3fad43d5d1efefdb,
            0x3fb04a1a810222de,
        ],
    ),
    (
        "rks_pbe_for_density",
        &[
            0x3f699170487dc091,
            0x3f9323eddb665138,
            0xbfc2d2ada2ceb8c2,
            0xbf6c09810bf13ba6,
            0xbfb3ec3ef53b11da,
            0x3fb48e85ae9aaf94,
            0x3f33c0861b98eee0,
            0x3fae4686fcc2ffd4,
            0x3fb116d59702b758,
        ],
    ),
    (
        "rks_pbe_xc_only",
        &[
            0xbf64d51d0b085fe2,
            0x3f7ba5ee75c12b71,
            0x3fd2dd1d2b23850f,
            0x3f7f940e1ca27b15,
            0x3fc88dde77c5cb56,
            0xbfc3360bfce167ef,
            0xbf75297f971e6c5a,
            0xbfc96b0deb73d2d8,
            0xbfc2842e5965a0b0,
        ],
    ),
    (
        "rks_b3lyp_exact",
        &[
            0x3f5ba639de10c4f4,
            0x3f887aaacf728080,
            0xbfc04cb90566361a,
            0xbf6754f0767909e8,
            0xbfb066476a4e4baa,
            0x3fb1fc0026619b8f,
            0x3f5303a70ee1c0c8,
            0x3faaade420bffef8,
            0x3fad3ae3c8d589dc,
        ],
    ),
    (
        "rks_wb97x_routed",
        &[
            0x3f5a027e20992f54,
            0x3f894d2f0c25faed,
            0xbfbee5b9fb381d56,
            0xbf65596fdb0e9a50,
            0xbfae4ddae93c8b1c,
            0x3fb12195c78d2a33,
            0x3f50b061958501a8,
            0x3fa7fa8f26331798,
            0x3fab88486755d6d0,
        ],
    ),
    (
        "rks_wb97x_exact_rsh",
        &[
            0x3f5a03284b2d7fcc,
            0x3f894e582ae77708,
            0xbfbee64f0d239a0a,
            0xbf6559e2f9fd36c4,
            0xbfae4e80478cbb74,
            0x3fb121f026265b77,
            0x3f50b09da8cdead8,
            0x3fa7faea3cd2ea60,
            0x3fab88bdcdfa6dec,
        ],
    ),
    (
        "rks_b3lyp_rijcosx",
        &[
            0x3f5bd6db987aaef0,
            0x3f887490845956ce,
            0xbfc049f585fae266,
            0xbf676c09faf204e0,
            0xbfb067cb7c4e8bb8,
            0x3fb1f96e8d826664,
            0x3f5301385d6888f4,
            0x3faab272d786c428,
            0x3fad34f8fce6aa84,
        ],
    ),
    (
        "rks_b3lyp_cosx_4c_j",
        &[
            0x3f5bd79c20958960,
            0x3f8875db1a6e481e,
            0xbfc04a4b05bbeba6,
            0xbf676c9718c24600,
            0xbfb0683306b4fbc8,
            0x3fb1f9d5e40f6cd4,
            0x3f53019210ee32b4,
            0x3faab2ef46ce6868,
            0x3fad35804ed0c124,
        ],
    ),
    (
        "rks_scan",
        &[
            0x3f5a434532c5002a,
            0x3f8885ce187082d8,
            0xbfbfff2734fe8690,
            0xbf64e0ed4b555a60,
            0xbfaebc1b224b77fc,
            0x3fb1a55d766b1a24,
            0x3f4efd2ac7cb5a70,
            0x3fa89aa79c2f5924,
            0x3facb3937d26c978,
        ],
    ),
    (
        "rks_lda",
        &[
            0x3f5c1effc3cbdd78,
            0x3f885b02dc63375c,
            0xbfc08913ddfe69e6,
            0xbf680c03e7d8fd8c,
            0xbfb0ea1b311f8568,
            0x3fb23a823a91e28e,
            0x3f53f9080be62c18,
            0x3fabbd75ab2633b8,
            0x3fadaf4b02d5ca6c,
        ],
    ),
    (
        "rks_wb97xv_coarse",
        &[
            0x3f5ad22d8504383d,
            0x3f88eada20b3a949,
            0xbfbfb541f8d72217,
            0xbf6632d095dac38c,
            0xbfaf0e7bb60497b6,
            0x3fb18871040c1abb,
            0x3f519373a6b21802,
            0x3fa8d3c52dd7af54,
            0x3fac59a1e9960453,
        ],
    ),
    (
        "uks_pbe_ri",
        &[
            0x3f604a4c08acff52,
            0x3f93b0017a735d64,
            0x3fbb2e7858670534,
            0xbf5d1a14cf5b2b88,
            0xbfaef8b766728458,
            0xbfaee7b5b7026180,
            0xbf2bd41a0ff16eab,
            0x3fa520b6a938ccd4,
            0xbfa7753af9cba874,
        ],
    ),
    (
        "uks_pbe_coarse",
        &[
            0x3f60246948c37eb6,
            0x3f939e186dce54ce,
            0x3fbb33d64f86a390,
            0xbf5cb2568c682dbc,
            0xbfaee8a993317d80,
            0xbfaef992cefe578c,
            0xbf2cb3e02900cb96,
            0x3fa5199d5c4a504c,
            0xbfa76e19d00eedd4,
        ],
    ),
    (
        "uks_b3lyp_exact",
        &[
            0x3f5dcb02fdffc77a,
            0x3f93bb39f8c82a34,
            0x3fb87bbe08177bc0,
            0xbf5ae4f4daa4de50,
            0xbfad02353604b6c8,
            0xbfac39cefdf3fa9a,
            0xbf2730711ad53598,
            0x3fa3249839a09fe0,
            0xbfa4bdad123b111e,
        ],
    ),
    (
        "uks_wb97x_routed",
        &[
            0x3f5bf998adcad1ea,
            0x3f940ddd54305b7a,
            0x3fb72965831c7154,
            0xbf5927ffc4876e46,
            0xbfab795dada4d51c,
            0xbfaaf85fc987326e,
            0xbf268cc74a1c51b7,
            0x3fa1726f038ca41c,
            0xbfa35a6b3cb1b4b8,
        ],
    ),
    (
        "uks_wb97x_exact_rsh",
        &[
            0x3f5bf997f3b8951a,
            0x3f940dc7028fd24c,
            0x3fb7296940c43a5c,
            0xbf5927fb989bd8d2,
            0xbfab79541c8aae28,
            0xbfaaf85f43d8077e,
            0xbf268ce2d8e717ef,
            0x3fa172709b42c1d4,
            0xbfa35a733db071a8,
        ],
    ),
    (
        "uks_b3lyp_cosx",
        &[
            0x3f5de5fa20120972,
            0x3f93bb9895aaf956,
            0x3fb87880b3090b64,
            0xbf5afceeda0e28b2,
            0xbfad06633578b5b4,
            0xbfac35ac566f216e,
            0xbf27485a301e1ec6,
            0x3fa32896eaa33ad8,
            0xbfa4bb550fa307b4,
        ],
    ),
    (
        "uks_b3lyp_cosx_none",
        &[
            0x3f5dcb13fccf0f32,
            0x3f93bb5360cba8a8,
            0x3fb87b9d79e16804,
            0xbf5ae50e012c88d2,
            0xbfad01fc16498514,
            0xbfac39afd036e92e,
            0xbf27302fdd1350e6,
            0x3fa3245265e3b198,
            0xbfa4bd8b238bfc14,
        ],
    ),
    (
        "uks_pbe_for_density",
        &[
            0xbf5871e4bdfcb838,
            0x3f978aa95f052cc5,
            0xbfc89f7f5b58503c,
            0x3f63ebb6dfd55d0a,
            0x3fb34dcdc683fc82,
            0x3fb5dbd9c803a4a8,
            0xbf4ecb12035ab18e,
            0xbfb930781e454786,
            0x3fbb6324eeacf84c,
        ],
    ),
    (
        "uks_pbe_polar",
        &[
            0x3f601c1f03aa0501,
            0x3f939e442356dbba,
            0x3fbb4aa2878654ee,
            0xbf5e729c6b33d4e8,
            0xbfaf090d299d3ebf,
            0xbfaefc8e0f2180dc,
            0xbf35ecb136ec8226,
            0x3fa542773ec69d9f,
            0xbfa7960b9bc1d5cc,
        ],
    ),
    (
        "uks_pbe_xc_only",
        &[
            0xbf723f835e252a77,
            0x3f4f303e5d9c3b8c,
            0xbfd215cadf0861cb,
            0x3f72046d56b905fe,
            0x3fc628601e4714c2,
            0x3fc1d56e7ab3ade8,
            0x3f0d8b03b627093d,
            0xbfc647905ca4b243,
            0x3fc25627435d155b,
        ],
    ),
    (
        "uks_scan",
        &[
            0x3f5f8493325da3f8,
            0x3f93bca9d5c7bfa0,
            0x3fb843b79d864eb0,
            0xbf59120dddf5d9d4,
            0xbfabce50faf2c188,
            0xbfac04971b83441c,
            0xbf39ca155166f1f8,
            0x3fa1effc100e5504,
            0xbfa482d81f8fa844,
        ],
    ),
    (
        "uks_wb97xv_coarse",
        &[
            0x3f5c7c524866ed9d,
            0x3f940b1b47f92f68,
            0x3fb7a2daec7f27d2,
            0xbf598c42ba4a1931,
            0xbfabd895104d42b7,
            0xbfab7d7b17d9b0eb,
            0xbf27807c70e7f101,
            0x3fa1d3076c50aa1c,
            0xbfa3c83ac124a676,
        ],
    ),
    (
        "roks_pbe_ri",
        &[
            0x3f604c975a582e5e,
            0x3f93b255dddffff9,
            0x3fbb32e8ebc160dc,
            0xbf5d17dfec6fa020,
            0xbfaeeda0242f444c,
            0xbfaeecc78412f67c,
            0xbf2c0a7641ffdff5,
            0x3fa51475353f40c4,
            0xbfa7790a536fd490,
        ],
    ),
    (
        "roks_pbe_coarse",
        &[
            0x3f6026b8ff514264,
            0x3f93a06ff83ac082,
            0x3fbb384c54346be4,
            0xbf5caffd8f4b1944,
            0xbfaedd9829b2db68,
            0xbfaefea87d67abe8,
            0xbf2ceba37ac41721,
            0x3fa50d602d957948,
            0xbfa771f02b012f6c,
        ],
    ),
    (
        "roks_b3lyp_exact",
        &[
            0x3f5dcf6b1d2dd9f4,
            0x3f93be2a29e34651,
            0x3fb880408c292d1a,
            0xbf5ae0fb07b425fe,
            0xbfacf3190d99e780,
            0xbfac3f202fad3a8a,
            0xbf277380abcfbe0c,
            0x3fa31403f8a84814,
            0xbfa4c160e8a53650,
        ],
    ),
    (
        "roks_wb97x_routed",
        &[
            0x3f5bfbe3b6b30780,
            0x3f9410b3da9e63d1,
            0x3fb721fe5ec7ff90,
            0xbf5928ba8165fdd2,
            0xbfab576c4568b77c,
            0xbfaaf1fc31d7828c,
            0xbf269949aa65751f,
            0x3fa14f12581986b0,
            0xbfa352008bb87dd6,
        ],
    ),
    (
        "roks_wb97x_exact_rsh",
        &[
            0x3f5bfbe2ecd8aed0,
            0x3f94109d89cf78e6,
            0x3fb722020c948df8,
            0xbf5928b64b2489e2,
            0xbfab5762af3e5060,
            0xbfaaf1fb9c742194,
            0xbf2699650d9e4eb3,
            0x3fa14f13ea5694f0,
            0xbfa352087cb4fb86,
        ],
    ),
    (
        "roks_b3lyp_cosx",
        &[
            0x3f5dea77d73a7098,
            0x3f93be88690083c2,
            0x3fb87d0179b6d980,
            0xbf5af90540b4138c,
            0xbfacf7482b3e1b9c,
            0xbfac3afbf399ea48,
            0xbf278b94b4302126,
            0x3fa31803f6bddd74,
            0xbfa4bf06ffd3d94a,
        ],
    ),
    (
        "roks_b3lyp_cosx_none",
        &[
            0x3f5dcf80199d1d38,
            0x3f93be43aef713aa,
            0x3fb8801fddf26980,
            0xbf5ae11514572aec,
            0xbfacf2dfccaaebbc,
            0xbfac3f00e5d91588,
            0xbf2773582a2cc126,
            0x3fa313bdf52f6654,
            0xbfa4c13ed60bcd4a,
        ],
    ),
    (
        "roks_pbe_for_density",
        &[
            0xbf5a24ce3ff33d58,
            0x3f975195b5982f6b,
            0xbfc9709dfb186bfc,
            0x3f64a559245354ea,
            0x3fb405f0a04f1d56,
            0x3fb6b08657729720,
            0xbf4e4bc81165a201,
            0xbfb9da560db52b46,
            0x3fbc30b59ebe4066,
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
