//! The memory gate refuses a run BEFORE the large allocations, measured on the
//! process's resident high-water mark.
//!
//! `VmHWM` is a property of the whole process, and `cargo test` runs the tests
//! of one binary concurrently in one process, so this is the only test in this
//! file. Any other test allocating here would raise the mark that this one
//! reads and the measurement would be meaningless (observed: with the test
//! beside three others, the mark grew 26 MB from their allocations and the
//! assertion became a coin flip).
//!
//! Benzene / def2-SVP: the tensors the gate declines are over 100 MB, well
//! above allocator and integral-engine noise, and the whole test is about ten
//! seconds.
//!
//! Mutation checks (applied and reverted, 2026-11-27): moving the
//! `plan.check()?` in `ferric_tddft::tddft::build_b_tensors` to after the three
//! `stream_dressed_mo_band` calls still returns `MemoryExhausted`, and this
//! test then fails on the high-water mark (the refused runs grow it by the size
//! of the tensors they were supposed to decline); dropping the check entirely
//! makes the refusal itself disappear.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_tddft::{run_tddft, TddftConfig, TddftMethod, TddftSolver};

/// Resident high-water mark of this process, in bytes.
fn vm_hwm_bytes() -> usize {
    let status = std::fs::read_to_string("/proc/self/status").expect("/proc/self/status");
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            let kb: usize = rest
                .split_whitespace()
                .next()
                .and_then(|v| v.parse().ok())
                .expect("VmHWM value");
            return kb * 1024;
        }
    }
    panic!("VmHWM not reported");
}

fn config(budget_bytes: Option<usize>) -> TddftConfig {
    TddftConfig {
        n_roots: 3,
        method: TddftMethod::Tda,
        solver: TddftSolver::Dense,
        memory_budget_bytes: budget_bytes,
        ..Default::default()
    }
}

#[test]
fn refusal_happens_before_the_large_allocations() {
    let path = format!(
        "{}/../../testdata/molecules/benzene.xyz",
        env!("CARGO_MANIFEST_DIR")
    );
    let mol = Molecule::load_xyz_with_charge(&path, 0, 1).unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("def2-svp").unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("def2-svp-rifit").unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let cfg = RhfConfig::default().with_density_conv(1e-8);
    let ctx = ParallelContext::default();
    let scf = solve_rhf(&ctx, &mol, &obs, op, &bounds, &cfg).unwrap();

    // Everything the SCF and the integral engine need is already resident, so
    // further growth can only come from the response.
    let before = vm_hwm_bytes();
    for _ in 0..3 {
        let err = run_tddft(&mol, &obs, &dfbs, &scf, &config(Some(16 * 1024 * 1024)));
        assert!(
            matches!(err, Err(FerricError::MemoryExhausted(_))),
            "a 16 MiB budget must be refused, got {err:?}"
        );
    }
    let grew = vm_hwm_bytes().saturating_sub(before);

    // Only now run it for real, to learn what the refused runs declined.
    let ok = run_tddft(&mol, &obs, &dfbs, &scf, &config(Some(40_000_000_000))).unwrap();
    let declared = ok.memory.projected_peak_bytes;
    assert!(
        declared > 100 * 1024 * 1024,
        "the system must be large enough for the measurement to mean something: \
         declared only {declared} B"
    );
    assert!(
        grew < declared / 4,
        "three refused runs grew the resident high-water mark by {grew} B, more than a \
         quarter of the {declared} B a completed run declares: the gate fired after the \
         allocation, not before it"
    );
    println!(
        "benzene/def2-SVP: three refused runs grew VmHWM by {:.1} MB; a completed run \
         declares {:.3} GB and the process peaked at {:.3} GB",
        grew as f64 / 1e6,
        ok.memory.projected_peak_gb(),
        vm_hwm_bytes() as f64 / 1e9,
    );
}
