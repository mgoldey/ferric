//! The pair solve of in-core local MP2 and of `PairSystem` is charged to the
//! memory pool. The charge refuses nothing: a solve over the budget warns, runs
//! on and gives the same bits.
//!
//! The pool is process-wide: one test in this binary.

use ferric_core::basis;
use ferric_core::memory::choices::{snapshot, OVER_BUDGET_SITE};
use ferric_core::memory::pool::{clear_global, install_global, MemoryPool};
use ferric_core::mol::Molecule;
use ferric_integrals::operator::Operator;
use ferric_mp2::lmp2_amplitude::{
    amplitude_lmp2, assemble_ragged_on_factor, checked_vvhv, localized_spaces, AmplitudeLmp2Config,
    LocalMp2Memory,
};
use ferric_mp2::local_memory::{local_memory_minimum, LocalShapes};
use ferric_mp2::local_pairs::{dressed_local_factor, PairSystem, PairValues, Place};
use ferric_mp2::opmp3_driver::{opmp3_scf, Opmp3Config, Opmp3RefKind};
use ferric_mp2::ragged::{
    amplitude_vector_bytes, solve_least_bytes, solve_ragged_rhs, solve_ragged_with,
    solve_resident_bytes, MatvecPath, RaggedSolve,
};
use ferric_scf::PreparedSystem;
use ferric_tensors::store::Tier;
use std::sync::Arc;

const FC: usize = 4;
const EPS: f64 = 1e-6;
const MAX_ITER: usize = 200;

/// `f` in a pool of `capacity`, and the most it charged.
fn charged<T>(capacity: usize, f: impl FnOnce() -> T) -> (usize, T) {
    let pool = MemoryPool::with_capacity_bytes(capacity);
    install_global(pool.clone());
    let out = f();
    clear_global();
    (pool.peak_bytes(), out)
}

#[test]
fn the_solve_is_charged_and_refuses_nothing() {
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
    let (f_oo, f_vv) = (&sp.f_oo, &sp.f_vv);
    let cut = AmplitudeLmp2Config::production(EPS, FC, None).cutoff();
    let rg = assemble_ragged_on_factor(b.view(), (f_oo, f_vv, &sp.near), cut).unwrap();
    let resident = solve_resident_bytes(&rg, MAX_ITER);
    let vector = amplitude_vector_bytes(&rg);
    let solve = || solve_ragged_with(&rg, f_oo, 1e-8, MAX_ITER, 0.0).unwrap();
    let (peak, run) = charged(AMPLE, solve);
    let d = run.decision;
    assert_eq!((d.path, d.resident_bytes), (MatvecPath::Halved, resident));
    let whole = resident + d.plan_bytes;
    assert!(peak >= whole, "{peak} B charged of {whole} B");

    // The entries every local method solves through, in a pool that holds nothing.
    let bits = |s: &RaggedSolve| -> Vec<u64> {
        let t = s.t.iter().flatten();
        t.map(|x| x.to_bits()).collect()
    };
    let minus_j: Vec<_> = rg.pairs.iter().map(|pb| -&pb.j_blk).collect();
    let rhs = || solve_ragged_rhs(&rg, f_oo, &minus_j, 1e-8, MAX_ITER).unwrap();
    let solves = || (bits(&solve().solve), bits(&rhs()));
    let (free, tight) = (charged(AMPLE, solves).1, charged(1, solves).1);
    assert!(free == tight, "a full pool moved the solution");

    // The same through the pattern's own handle, which charges the pattern: a
    // product holds the vector and its image, a solve every vector of the PCG.
    let at = |tier| Place {
        tier: Some(tier),
        budget_bytes: Some(AMPLE),
    };
    let pattern = rg.heap_bytes() - vector;
    let handle = |then: &dyn Fn(&Arc<PairSystem>, &PairValues)| {
        charged(AMPLE, || {
            let pairs = PairSystem::from_spaces(b.view(), &sp, cut, None).unwrap();
            let x = pairs.values_from_factor(b.view(), at(Tier::Disk)).unwrap();
            then(&pairs, &x);
        })
        .0
    };
    let peak = handle(&|p, x| drop(p.matvec(x, at(Tier::Disk)).unwrap()));
    assert!(peak >= pattern + 2 * vector, "{peak} B charged");
    let peak = handle(&|p, x| {
        let (_, info) = p.solve(x, 1e-8, MAX_ITER, at(Tier::Memory)).unwrap();
        assert!(info.converged);
    });
    // the handle's pattern has no integrals of its own
    let need = resident - vector;
    assert!(need > pattern + 4 * vector, "a vector is missing");
    assert!(peak >= need, "{peak} B charged of {need} B");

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
    let max_iter = AmplitudeLmp2Config::production(EPS, FC, None).cg_max_iter;
    let least = solve_least_bytes(&rg, max_iter);
    // what the run holds beside the solve: the RI factor and the metric
    let beside = 8 * (b.len() + df.nbasis() * df.nbasis());
    let need = beside + least;
    assert!(early < need, "vacuous: {early} B and {need} B");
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
    let gb = |b: usize| format!("{:.3} GB", b as f64 / 1e9);
    let why = why.expect("no warning");
    println!("{why}; {beside} B beside, {least} B without");
    for part in [
        "lmp2_amplitude pair solve".to_string(),
        format!("needs {}", gb(need)),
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
