//! Exact-bits pin for the closed-shell CCSD iteration (2026-12-05).
//!
//! The iteration was restructured for speed (integral layouts built once per
//! solve instead of gathered or cloned every pass, fused element-wise
//! assembly, wider GEMM row bands). Every one of those is the same arithmetic
//! on the same values in the same order, so the correlation energy and both
//! converged amplitudes must be BIT-identical to the pre-change code, and to
//! each other across rayon thread counts.
//!
//! * If the restructure is exact: identical `to_bits` everywhere.
//! * If a hoisted layout is wrong (two axes swapped, a stale buffer reused
//!   across iterations, a dropped term in a fused pass): the energy moves by
//!   1e-4 Ha or more and the amplitude hashes change.
//!
//! Two tests:
//! * `cs_ccsd_bits_are_thread_count_independent` runs the solve in child
//!   processes at `RAYON_NUM_THREADS` = 1, 3 and 6 (OpenBLAS pinned to 1) and
//!   requires one bit pattern. Machine-independent, so it is not ignored.
//! * `cs_ccsd_bits_match_the_recorded_base` compares against bits recorded on
//!   the base commit (`CS_CCSD_BITS_PRINT=1` prints the current ones). Those
//!   bits belong to one machine and OpenBLAS build, so it is ignored by
//!   default; run it with `--ignored --nocapture` before and after a refactor
//!   that claims to be exact, and re-record from the base on a new machine.
//!
//! Water/aug-cc-pVDZ (no = 5, nv = 36) is large enough that the ring and
//! ladder GEMMs take the row-banded path and the `no·nv³` blocks take the
//! parallel permute, so the thread-count test exercises the parallel paths.
use ferric_cc::ccsd_closed_shell::ccsd_closed_shell;
use ferric_cc::{CcConfig, CcsdLadder};
use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;

const WATER: &str = "3\n\nO 0.000000 0.000000 0.117790\nH 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161\n";

/// Set in a child process: run every case and print its bits.
const CHILD: &str = "CS_CCSD_BITS_CHILD";

/// (case, energy bits, t1 hash, t2 hash), this box, OpenBLAS single-threaded,
/// printed by this test (`CS_CCSD_BITS_PRINT=1`).
///
/// The bits do not depend on the cargo profile: `--release` and the test
/// profile (opt-level 2, debug assertions on) print the same four values
/// (measured 2026-12-06), so either profile checks them. They do depend on
/// everything upstream of CCSD (a last-bit change in the RHF reference moves
/// e_corr by ~2e-16 Ha and every amplitude hash) and on the ladder's
/// summation order: the pair-packed pp ladder (33b834915) is not bit-exact
/// with the old one and is held to it at <= 1e-10 by
/// `tests/cs_ccsd_packed_ladder.rs` instead. Recorded 2026-12-21, after the
/// `ovvv` sweep (`ovvv_store`) regrouped the t1 terms: against the values
/// before it, e_corr moved by 0 (dense) and 1.7e-16 Eh (ri).
/// Re-record on the base of the next refactor this pin is meant to check.
const RECORDED: &[(&str, u64, u64, u64)] = &[
    (
        "dense",
        0xbfcd62189dda7f89,
        0x552124ba8f41d3cf,
        0x8c1a9e3b22fb5650,
    ), // e_corr -2.295561571854672e-1
    (
        "ri",
        0xbfcd62189dda7f86,
        0x0d991cdc40c3f26f,
        0xe5897f40ca77bc1a,
    ), // e_corr -2.295561571854671e-1
];

/// FNV-1a over the IEEE bit patterns, in iteration (standard) order.
fn hash_bits<'a>(xs: impl Iterator<Item = &'a f64>) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for x in xs {
        for b in x.to_bits().to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// Run every case once, in this process: `(case, e bits, t1 hash, t2 hash)`.
fn run_cases() -> Vec<(&'static str, u64, u64, u64)> {
    let mol = Molecule::parse_xyz(WATER, 0, 1).unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("aug-cc-pvdz").unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("aug-cc-pvdz-ri").unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let scf = RhfConfig::default()
        .with_density_conv(1e-10)
        .with_energy_conv(1e-11)
        .with_max_iter(300);
    let rhf = solve_rhf(&ParallelContext::default(), &mol, &obs, op, &bounds, &scf).unwrap();
    assert!(rhf.converged);
    let mut out = Vec::new();
    for (case, ladder) in [("dense", CcsdLadder::Dense), ("ri", CcsdLadder::Ri)] {
        let cfg = CcConfig {
            max_iter: 200,
            energy_conv: 1e-12,
            ladder,
            ..Default::default()
        };
        let r = ccsd_closed_shell(&mol, &obs, &dfbs, op, &rhf, &cfg).unwrap();
        let t1 = r.t1.expect("closed-shell CCSD returns t1");
        out.push((
            case,
            r.correlation_energy.to_bits(),
            hash_bits(t1.iter()),
            hash_bits(r.t2.iter()),
        ));
    }
    out
}

/// The child entry point: prints `CSBITS case e t1 t2` lines when `CHILD` is
/// set, and does nothing otherwise (so a plain test run skips it cheaply).
#[test]
fn child_prints_cs_ccsd_bits() {
    if std::env::var_os(CHILD).is_none() {
        return;
    }
    for (case, e, h1, h2) in run_cases() {
        println!("CSBITS {case} {e:#018x} {h1:#018x} {h2:#018x}");
    }
}

fn child(threads: usize) -> Vec<String> {
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["child_prints_cs_ccsd_bits", "--exact", "--nocapture"])
        .env(CHILD, "1")
        .env("RAYON_NUM_THREADS", threads.to_string())
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("FERRIC_BLAS_THREADS", "1")
        .output()
        .expect("spawn the child");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "child at {threads} threads failed: {stdout}\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let lines: Vec<String> = stdout
        .lines()
        .filter_map(|l| l.strip_prefix("CSBITS "))
        .map(str::to_string)
        .collect();
    assert_eq!(
        lines.len(),
        2,
        "child at {threads} threads printed {lines:?}"
    );
    lines
}

#[test]
fn cs_ccsd_bits_are_thread_count_independent() {
    let one = child(1);
    for threads in [3, 6] {
        assert_eq!(
            child(threads),
            one,
            "closed-shell CCSD bits differ between 1 and {threads} rayon threads"
        );
    }
}

#[test]
#[ignore = "machine-specific bits: refactor pin, run with --ignored (see module doc)"]
fn cs_ccsd_bits_match_the_recorded_base() {
    let got = run_cases();
    if std::env::var_os("CS_CCSD_BITS_PRINT").is_some() {
        for (case, e, h1, h2) in &got {
            eprintln!(
                "    (\"{case}\", {e:#018x}, {h1:#018x}, {h2:#018x}), // e_corr {:+.15e}",
                f64::from_bits(*e)
            );
        }
    }
    assert_eq!(got.len(), RECORDED.len(), "recorded set is not this set");
    for (g, r) in got.iter().zip(RECORDED) {
        assert_eq!(
            g,
            r,
            "{}: bits moved (e_corr {:+.15e} vs recorded {:+.15e})",
            g.0,
            f64::from_bits(g.1),
            f64::from_bits(r.1)
        );
    }
}
