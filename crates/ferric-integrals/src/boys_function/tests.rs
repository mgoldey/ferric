use super::*;
use ferric_core::basis::{BasisSet, Shell};
use std::collections::HashMap;

/// `(T, [F_0, F_1, F_2, F_8, F_14])` from mpmath at 50 digits, rounded once.
const ORACLE: [(f64, [f64; 5]); 10] = [
    (
        0.0,
        [
            1.0,
            0.3333333333333333,
            0.2,
            0.058823529411764705,
            0.034482758620689655,
        ],
    ),
    (
        1e-06,
        [
            0.9999996666667667,
            0.33333313333340475,
            0.19999985714291268,
            0.05882347678020957,
            0.03448272636264029,
        ],
    ),
    (
        0.03125,
        [
            0.9896802673670109,
            0.32715252625066793,
            0.19558950841055656,
            0.057201824496187575,
            0.03348934625189614,
        ],
    ),
    (
        3.7,
        [
            0.4577223969254835,
            0.05851336087231677,
            0.020380615695487964,
            0.0023105152558675606,
            0.0011137032092080124,
        ],
    ),
    (
        17.35,
        [
            0.21276255620548776,
            0.006131484928871462,
            0.0005300987208347654,
            2.0377490018675149e-07,
            9.720935968728526e-09,
        ],
    ),
    (
        34.99,
        [
            0.14982109588297673,
            0.002140913059202288,
            9.177963957711098e-05,
            5.280080694843264e-10,
            4.734096586550551e-13,
        ],
    ),
    (
        35.0,
        [
            0.14979969134027404,
            0.0021399955905753347,
            9.17140967389339e-05,
            5.267271373115233e-10,
            4.714522583668417e-13,
        ],
    ),
    (
        44.0,
        [
            0.13360373594713928,
            0.0015182242721265826,
            5.1757645640678954e-05,
            7.530370255772307e-11,
            1.7075510294813617e-14,
        ],
    ),
    (
        60.0,
        [
            0.11441140410797113,
            0.0009534283675664261,
            2.3835709189160652e-05,
            5.393596484906189e-12,
            1.9021484239667328e-16,
        ],
    ),
    (
        200.0,
        [
            0.06266570686577501,
            0.00015666426716443754,
            1.1749820037332815e-06,
            1.9382469857726683e-16,
            4.9831343372143685e-24,
        ],
    ),
];

/// Every node, midpoint and switch up to `T = 60`, with both neighbours of each,
/// and three points far out. Ascending.
fn points() -> Vec<f64> {
    let mut ts = vec![0.0, f64::from_bits(1)];
    for k in 1..=60 * 32 {
        let bits = (k as f64 / 32.0).to_bits();
        ts.extend([bits - 1, bits, bits + 1].map(f64::from_bits));
    }
    ts.extend([100.0, 200.0, 599.5]);
    ts
}

fn reference(nmax: usize, t: f64) -> Vec<f64> {
    let mut out = vec![0.0; nmax + 1];
    boys_reference(nmax, t, &mut out);
    out
}

#[test]
fn reference_is_the_correctly_rounded_value() {
    for (t, want) in ORACLE {
        let f = reference(14, t);
        assert_eq!([f[0], f[1], f[2], f[8], f[14]], want, "T = {t}");
    }
    // The order the series starts at does not matter.
    assert_eq!(reference(14, 17.35), reference(23, 17.35)[..15]);
}

/// The evaluators without an `exp`, and the step they make between two
/// neighbouring `f64` at a midpoint of the table or at the switch. With nodes
/// from the plain `f64` series the error is 1.5e-15 and the step 2e-15; with the
/// switch at 40 the step of `F_2` there is 1e-15.
#[test]
fn low_orders_are_good_to_two_roundings_and_do_not_jump() {
    let tab = BoysTable::get();
    let mut before = (-1.0, [0.0_f64; 3]);
    for t in points() {
        let (f, r) = (tab.orders::<2>(t), reference(2, t));
        let mut off = [0.0_f64; 3];
        for m in 0..3 {
            off[m] = (f[m] - r[m]) / r[m];
            let bar = [3e-16, 4e-16, 6e-16][m];
            assert!(off[m].abs() <= bar, "F_{m}({t}): off by {:e}", off[m]);
            if t - before.0 < 1e-13 {
                let step = off[m] - before.1[m];
                assert!(step.abs() <= 7e-16, "F_{m} jumps by {step:e} at {t}");
            }
        }
        before = (t, off);
        assert_eq!(tab.f0(t), f[0]);
        assert_eq!(tab.f01(t), [f[0], f[1]]);
    }
}

/// The recursions, for each step of the downward one. At `nmax = 0`, the pure
/// Taylor sum, nodes from the plain `f64` series give 1.4e-15.
#[test]
fn fill_is_good_to_the_rounding_of_its_recursion() {
    let tab = BoysTable::get();
    let mut out = [0.0; MAX_ORDER + 1];
    for t in points() {
        for (nmax, bar) in [(0, 3e-16), (4, 9e-16), (8, 1.6e-15), (14, 2.5e-15)] {
            let r = reference(nmax, t);
            for divide in [true, false] {
                if divide {
                    tab.fill::<true>(nmax, t, &mut out, 1);
                } else {
                    tab.fill::<false>(nmax, t, &mut out, 1);
                }
                for n in 0..=nmax {
                    let off = ((out[n] - r[n]) / r[n]).abs();
                    assert!(off <= bar, "F_{n}({t}) of 0..={nmax}: off by {off:e}");
                }
            }
        }
    }
}

/// Moving the upward switch down to 25 must be visible: what `F_0` leaves out
/// there is 1.5e-12 of it.
#[test]
fn the_upward_switch_is_where_the_power_law_is_exact() {
    let off = |t: f64| {
        let exact = reference(0, t)[0];
        ((0.5 * (std::f64::consts::PI / t).sqrt() - exact) / exact).abs()
    };
    assert!(off(T_UPWARD) < 3e-16);
    assert!(off(25.0) > 1e-13);
}

#[test]
fn a_stride_only_moves_the_output() {
    let (mut a, mut b) = ([0.0; 9], [7.0; 25]);
    for t in [0.0, 3.3, 34.99, 35.0, 90.0] {
        BoysTable::get().fill::<false>(8, t, &mut a, 1);
        BoysTable::get().fill::<false>(8, t, &mut b, 3);
        for n in 0..9 {
            assert_eq!(a[n], b[3 * n]);
        }
    }
    assert!(b.iter().skip(1).step_by(3).all(|&v| v == 7.0));
}

/// Every lane has the bits of the scalar call, whichever branches the lanes take.
#[test]
fn lanes_are_scalar_calls() {
    let tuples = [
        [0.0, 1.0 / 32.0, 7.7, 34.999],
        [35.0, 44.0, 745.9, 746.0],
        [12.0, 36.0, 0.3, 1e4],
    ];
    for t in tuples {
        for nmax in 0..=14 {
            let mut lanes = [[0.0; 4]; 15];
            BoysTable::get().fill_lanes(nmax, &t, &mut lanes);
            for i in 0..4 {
                let mut one = [0.0; 15];
                boys(nmax, t[i], &mut one);
                for n in 0..=nmax {
                    assert_eq!(lanes[n][i], one[n], "F_{n}({}) of 0..={nmax}", t[i]);
                }
            }
        }
    }
}

/// `scaled` is `c/√s F_m(x/s)`, on both sides of its switch.
#[test]
fn scaled_is_the_scaled_function() {
    let tab = BoysTable::get();
    let (s, c) = (3.7_f64, 0.83);
    for t in [0.0, 0.4, 12.6, 39.9, 43.99, 44.01, 300.0] {
        let f = tab.scaled::<2>(t * s, s, 1.0 / s, c);
        let r = reference(2, t);
        for m in 0..3 {
            // `x/s` moves T by up to three roundings, and F_m by m + 1/2 as much.
            let want = c / s.sqrt() * r[m];
            assert!((f[m] - want).abs() <= 2e-15 * want, "F_{m}({t})");
        }
        assert_eq!(tab.scaled::<0>(t * s, s, 1.0 / s, c), [f[0], 0.0, 0.0]);
    }
}

/// `f32` roundings only: 6e-7 measured for the highest order 8.
#[test]
fn the_f32_evaluator_is_good_to_its_own_rounding() {
    let mut out = [0.0_f32; 9];
    for k in 0..6000 {
        let t = k as f32 * 0.0101;
        BoysTable32::get().fill(8, t, &mut out, 1);
        let r = reference(8, t as f64);
        for n in 0..9 {
            let off = ((out[n] as f64 - r[n]) / r[n]).abs();
            assert!(off < 1e-6, "F_{n}({t}): off by {off:e}");
        }
    }
}

/// Against libint's own evaluator (`FmEval_Chebyshev7`), a third construction.
#[test]
fn the_table_matches_libint() {
    for t in points() {
        let lib = crate::engine::boys_fm_chebyshev7(t, 2).unwrap();
        let ours = BoysTable::get().orders::<2>(t);
        for m in 0..3 {
            let off = ((ours[m] - lib[m]) / lib[m]).abs();
            assert!(off < 5e-15, "F_{m}({t}): off by {off:e} from libint");
        }
    }
}

/// `F_n(T)`, `n = 0..=8`, from mpmath at 50 decimal digits via the closed
/// form `F_n(T) = γ(n+½, T) / (2 T^{n+½})` (cross-checked against 50-dps
/// quadrature to 20 digits at `n=7, T=80`). Generated 2026-09-07 with
/// mpmath 1.3.0; scipy `quad` is NOT an adequate oracle here (spec §4).
const LOW_ORDERS: &[(f64, [f64; 9])] = &[
    (
        0.0,
        [
            1.0,
            0.33333333333333333,
            0.2,
            0.14285714285714286,
            0.11111111111111111,
            0.090909090909090909,
            0.076923076923076923,
            0.066666666666666667,
            0.058823529411764706,
        ],
    ),
    (
        1e-14,
        [
            0.99999999999999667,
            0.33333333333333133,
            0.19999999999999857,
            0.14285714285714175,
            0.1111111111111102,
            0.09090909090909014,
            0.076923076923076256,
            0.066666666666666078,
            0.05882352941176418,
        ],
    ),
    (
        1e-06,
        [
            0.99999966666676667,
            0.33333313333340476,
            0.1999998571429127,
            0.1428570317460772,
            0.11111102020205866,
            0.090909013986047319,
            0.076923010256439668,
            0.066666607843163571,
            0.058823476780209568,
        ],
    ),
    (
        0.001,
        [
            0.99966676664286177,
            0.33313340474339003,
            0.1998571983975501,
            0.14274607718775947,
            0.11102024047063182,
            0.090832201155699437,
            0.076856439659405016,
            0.066607869445109679,
            0.058770921635096437,
        ],
    ),
    (
        0.1,
        [
            0.96764331263559183,
            0.31402947299816129,
            0.18625500479262147,
            0.13218802963573895,
            0.10239394707106532,
            0.083540528018141482,
            0.070541950817983683,
            0.061039712989141552,
            0.053791384005818538,
        ],
    ),
    (
        0.7,
        [
            0.80849580691258348,
            0.22279321651512426,
            0.1227102469671166,
            0.083547093602981055,
            0.063031679592469896,
            0.050499866100585381,
            0.042080873796449753,
            0.036047182544598041,
            0.031516024555400769,
        ],
    ),
    (
        2.5,
        [
            0.54629197178514799,
            0.092841394632249839,
            0.039287837054570145,
            0.022870837329790386,
            0.015602172536926781,
            0.011666910841688446,
            0.0092502041269348226,
            0.0076335310052507798,
            0.0064835932909725804,
        ],
    ),
    (
        7.0,
        [
            0.33490105817655928,
            0.023856369729357483,
            0.0050469448016084238,
            0.0017373458601776859,
            0.00080353850397780609,
            0.00045142604073183847,
            0.00028955746303540764,
            0.00020374036099327022,
            0.00015315881781032408,
        ],
    ),
    (
        12.0,
        [
            0.25583143052938306,
            0.010659386929876239,
            0.0013321673573864745,
            0.00027727885727412685,
            8.0616991190231656e-5,
            2.9975362848281529e-5,
            1.3482699124073692e-5,
            7.0471198441512411e-6,
            4.1484410545391836e-6,
        ],
    ),
    (
        20.0,
        [
            0.19816636482997365,
            0.0049541590692205008,
            0.000371561878662697,
            4.6445183303996564e-5,
            8.1278555493588377e-6,
            1.8287159697651775e-6,
            5.0284536284486285e-7,
            1.6337321408401946e-7,
            6.1213426440946335e-8,
        ],
    ),
    (
        29.9,
        [
            0.16207250569912541,
            0.0027102425702177592,
            0.00013596534633026522,
            1.136833999243994e-5,
            1.3307421378538772e-6,
            2.0027891533891585e-7,
            3.6840601426594427e-8,
            8.008824667692306e-9,
            2.0089007792250321e-9,
        ],
    ),
    (
        34.99,
        [
            0.14982109588297675,
            0.0021409130592022878,
            9.1779639577110979e-5,
            6.5575621303932269e-6,
            6.5594362549465186e-7,
            8.4359711757859646e-8,
            1.3260314785647437e-8,
            2.4633336892907723e-9,
            5.2800806948432636e-10,
        ],
    ),
    (
        35.0,
        [
            0.14979969134027405,
            0.0021399955905753346,
            9.1714096738933905e-5,
            6.5510069099148431e-6,
            6.55100690982477e-7,
            8.4227231688739733e-8,
            1.3235707827794648e-8,
            2.4580600161545536e-9,
            5.2672713731152326e-10,
        ],
    ),
    (
        35.01,
        [
            0.14977829596898158,
            0.0021390787770491426,
            9.164861941083696e-5,
            6.5444601121616765e-6,
            6.5425908004152385e-7,
            8.4094997425728035e-8,
            1.3211153542684525e-8,
            2.4527991349708777e-9,
            5.2544967723971991e-10,
        ],
    ),
    (
        50.0,
        [
            0.12533141373155003,
            0.0012533141373155003,
            3.7599424119465008e-5,
            1.8799712059732504e-6,
            1.3159798441812752e-7,
            1.1843818597631475e-8,
            1.3028200457394603e-9,
            1.6936660594612792e-10,
            2.5404990891917259e-11,
        ],
    ),
    (
        80.0,
        [
            0.099083182440150275,
            0.00061926989025093922,
            1.161131044220511e-5,
            3.628534513189097e-7,
            1.5874838495202299e-8,
            8.9295966535512934e-10,
            6.1390976993165142e-11,
            4.9880168806946678e-12,
            4.6762658256512511e-13,
        ],
    ),
    (
        200.0,
        [
            0.062665706865775013,
            0.00015666426716443753,
            1.1749820037332815e-6,
            1.4687275046666019e-8,
            2.5702731331665532e-10,
            5.7831145496247448e-12,
            1.5903565011468048e-13,
            5.1686586287271157e-15,
            1.9382469857726684e-16,
        ],
    ),
    (
        10000.0,
        [
            0.0088622692545275801,
            4.4311346272637901e-7,
            6.6467019408956851e-11,
            1.6616754852239213e-14,
            5.8158641982837245e-18,
            2.617138889227676e-21,
            1.4394263890752218e-24,
            9.3562715289889417e-28,
            7.0172036467417063e-31,
        ],
    ),
];

#[test]
fn fill_matches_the_fifty_digit_values_to_order_eight() {
    let max_rel = |got: &[f64], want: &[f64]| {
        let rel = got.iter().zip(want).map(|(x, y)| ((x - y) / y).abs());
        rel.fold(0.0, f64::max)
    };
    for &(t, ref want) in LOW_ORDERS {
        let mut got = [0.0; 9];
        BoysTable::get().fill::<false>(8, t, &mut got, 1);
        let r = max_rel(&got, want);
        assert!(r < 1e-15, "multiplying at T = {t}: {r:.3e}");
        boys(8, t, &mut got);
        let r = max_rel(&got, want);
        assert!(r < 1e-15, "dividing at T = {t}: {r:.3e}");
    }
}

/// Boys arguments at the table's edges for the kernel tests: 0, grid points,
/// the nearest-point switch, both sides of the asymptotic switch and beyond.
pub(crate) const EDGE_T: [f64; 17] = [
    0.0,
    1e-9,
    0.05,
    0.05000001,
    0.1,
    0.15,
    3.25,
    17.35,
    1.0 / 32.0,
    1.0 / 16.0,
    3.28125,
    43.96874,
    43.99999,
    44.0,
    44.00001,
    41.0,
    60.0,
];

/// H `s(1)`, `p(1)`; He `s(1)`, a contracted `s(1e4) + s(0.01)`, `p(0.03)`:
/// at `T = R²` Bohr², with tight × diffuse pairs. `pure_p` as the kernel
/// under test takes its p shells.
pub(crate) fn edge_basis(pure_p: bool) -> BasisSet {
    let shell = |l: i32, exponents: &[f64], coefficients: &[f64]| Shell {
        l,
        pure: l != 1 || pure_p,
        exponents: exponents.to_vec(),
        coefficients: coefficients.to_vec(),
    };
    let mut bs = BasisSet {
        name: "kernel-edge-test".into(),
        shells: HashMap::new(),
        ecps: HashMap::new(),
    };
    let h = vec![shell(0, &[1.0], &[1.0]), shell(1, &[1.0], &[1.0])];
    let he = vec![
        shell(0, &[1.0], &[1.0]),
        shell(0, &[1e4, 0.01], &[0.3, 0.8]),
        shell(1, &[0.03], &[1.0]),
    ];
    bs.shells.insert(1, h);
    bs.shells.insert(2, he);
    bs
}
