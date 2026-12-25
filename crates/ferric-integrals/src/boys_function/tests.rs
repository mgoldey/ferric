use super::*;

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
