//! The pair solve of in-core local MP2 and of `PairSystem` is charged to the
//! memory pool on the plan-free matvec too. The charge refuses nothing: a solve
//! over the budget warns, runs on and gives the same bits.
//!
//! The pool is process-wide: one test in this binary.

use ferric_core::basis;
use ferric_core::memory::choices::{snapshot, OVER_BUDGET_SITE};
use ferric_core::memory::pool::{clear_global, install_global, MemoryPool};
use ferric_core::mol::Molecule;
use ferric_integrals::operator::Operator;
use ferric_mp2::lmp2_amplitude::{
    amplitude_lmp2, checked_vvhv, localized_spaces, AmplitudeLmp2Config, LocalMp2Memory,
};
use ferric_mp2::local_memory::{local_memory_minimum, LocalShapes};
use ferric_mp2::local_pairs::{dressed_local_factor, PairSystem, Place};
use ferric_mp2::opmp3_driver::{opmp3_scf, Opmp3Config, Opmp3RefKind};
use ferric_mp2::ragged::{
    amplitude_vector_bytes, solve_least_bytes, solve_ragged_budgeted, solve_ragged_rhs,
    solve_resident_bytes, MatvecPath, RaggedSolve,
};
use ferric_scf::PreparedSystem;
use ferric_tensors::store::Tier;

const FC: usize = 4;
const EPS: f64 = 1e-6;

/// `f` in a pool of `capacity`, and the most it charged.
fn charged<T>(capacity: usize, f: impl FnOnce() -> T) -> (usize, T) {
    let pool = MemoryPool::with_capacity_bytes(capacity);
    install_global(pool.clone());
    let out = f();
    clear_global();
    (pool.peak_bytes(), out)
}

#[test]
fn the_solve_is_charged_on_both_paths_and_refuses_nothing() {
    let xyz = format!(
        "{}/../../testdata/molecules/alkane_4.xyz",
        env!("CARGO_MANIFEST_DIR")
    );
    let mol = Molecule::load_xyz(&xyz).unwrap();
    let sys = PreparedSystem::new(mol, &basis::bundled("6-31g").unwrap()).unwrap();
    let rhf = opmp3_scf(&sys, &Opmp3Config::new(Opmp3RefKind::Hf)).unwrap();
    let set = basis::bundled("cc-pvdz-ri").unwrap();
    let aux = sys.prepare_aux(&set).unwrap();
    let (mol, obs, bs, df) = (sys.mol(), sys.basis(), sys.basis_set(), aux.basis());
    let op = Operator::coulomb();
    const AMPLE: usize = 1 << 40;

    let (vvhv, _) = checked_vvhv(mol, obs, bs, &rhf, "t").unwrap();
    let sp = localized_spaces(mol, obs, &rhf, FC, &vvhv).unwrap();
    let b = dressed_local_factor((obs, df), op, (&sp.c_locc, &sp.c_vloc), None).unwrap();
    let fock = || (sp.f_oo.clone(), sp.f_vv.clone());
    let (f_oo, f_vv) = fock();
    let rg = ferric_mp2::lmp2_amplitude::assemble_ragged_on_factor(b.view(), (&f_oo, &f_vv), EPS)
        .unwrap();
    let resident = solve_resident_bytes(&rg, 200);
    let vector = amplitude_vector_bytes(&rg);
    for (budget, want) in [(1, MatvecPath::Indexed), (AMPLE, MatvecPath::Planned)] {
        let (peak, (_, d)) = charged(AMPLE, || {
            solve_ragged_budgeted(&rg, &f_oo, 1e-8, 200, budget)
        });
        assert_eq!((d.path, d.resident_bytes), (want, resident));
        assert!(
            peak >= resident,
            "{want:?}: {peak} B charged of {resident} B"
        );
    }

    // The entries every local method solves through, in a pool that holds nothing.
    let bits = |s: RaggedSolve| -> Vec<u64> {
        let t = s.t.iter().flatten();
        t.map(|x| x.to_bits()).collect()
    };
    let minus_j: Vec<_> = rg.pairs.iter().map(|pb| -&pb.j_blk).collect();
    let solves = || {
        (
            bits(solve_ragged_budgeted(&rg, &f_oo, 1e-8, 200, 1).0),
            bits(solve_ragged_rhs(&rg, &f_oo, &minus_j, 1e-8, 200)),
        )
    };
    let (free, tight) = (charged(AMPLE, solves).1, charged(1, solves).1);
    assert!(free == tight, "a full pool moved the solution");

    // The same through the pattern's own handle, whose product holds the
    // weights, the direction and the scaled direction.
    let at = Place {
        tier: Some(Tier::Disk),
        budget_bytes: Some(AMPLE),
    };
    let (peak, ()) = charged(AMPLE, || {
        let pairs = PairSystem::from_factor(b.view(), f_oo.clone(), f_vv.clone(), EPS, None);
        let pairs = pairs.unwrap();
        let x = pairs.values_from_factor(b.view(), at).unwrap();
        let w = pairs.switch_weights(&x, EPS, 3.0, at).unwrap();
        pairs.matvec_switched(&x, Some(&w), at).unwrap();
    });
    let pattern = rg.heap_bytes() - vector;
    assert!(peak >= pattern + 3 * vector, "{peak} B charged");

    // In-core local MP2: the early check passes, the pattern does not fit, and
    // the run warns and goes on.
    let run = |budget| {
        let cfg = AmplitudeLmp2Config {
            fock_screen: None,
            ..AmplitudeLmp2Config::production(EPS, FC, Some(budget))
        };
        amplitude_lmp2(mol, obs, bs, df, op, &rhf, &cfg).map(|r| r.e_corr)
    };
    let shapes = LocalShapes::of_reference(mol, &rhf, df.nbasis(), FC).unwrap();
    let model = LocalMp2Memory::in_core(&AmplitudeLmp2Config::production(EPS, FC, None));
    let early = local_memory_minimum("t", &model, &shapes);
    let least = solve_least_bytes(&rg, 0);
    assert!(early < least, "vacuous: {early} B and {least} B");
    // `run` in a pool of its budget, as a driver installs it, and the warning.
    let warned = |budget| {
        let (_, (e, record)) = charged(budget, || (run(budget).unwrap(), snapshot()));
        let over = record.into_iter().find(|c| c.site == OVER_BUDGET_SITE);
        (e, over.and_then(|c| c.fitted))
    };
    let (free, none) = warned(AMPLE);
    assert!(none.is_none(), "{none:?}");
    let (tight, why) = warned(early);
    assert_eq!(free.to_bits(), tight.to_bits(), "{free} and {tight}");
    // the need names the RI factor and metric held beside the solve
    let beside = 8 * (b.len() + df.nbasis() * df.nbasis());
    let gb = |b: usize| format!("{:.3} GB", b as f64 / 1e9);
    let why = why.expect("no warning");
    println!("{why}; {beside} B beside, {least} B without");
    for part in [
        "lmp2_amplitude pair solve".to_string(),
        format!("needs {}", gb(beside + least)),
        format!("budget is {}", gb(early)),
    ] {
        assert!(why.contains(&part), "no {part:?} in {why:?}");
    }
    assert_eq!(
        free.to_bits(),
        run(early).unwrap().to_bits(),
        "without a pool"
    );
}
