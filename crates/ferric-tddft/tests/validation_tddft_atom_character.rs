//! Atom-resolved state character of `run_tddft` roots against PySCF: the
//! per-atom hole and particle weights of each root, Mulliken and Löwdin, TDA
//! and Casida, dense and Davidson, on formaldehyde / 6-31G (HF, B3LYP,
//! CAM-B3LYP) and on formaldehyde plus ethylene 8 Å apart (B3LYP), where every
//! root must come out on one fragment.
//!
//! Each `(method, solver)` runs once for both analyses
//! (`atom_character = [Mulliken, Lowdin]`) and both are compared, then the two
//! single-scheme runs are compared against that one.
//!
//! References: `testdata/reference/validation/tddft_atom_character/`, from
//! `scripts/validation/gen_tddft_atom_character_refs.py` (the vacuum reference
//! SCF and RI-matched dense A, B of `validation_tddft_character.rs`; the
//! amplitudes through PySCF's own TD object, the orbitals, overlap, AO → atom
//! map and Mulliken aggregation PySCF's). `#[ignore]`d:
//!
//! ```text
//! OPENBLAS_NUM_THREADS=1 cargo test --release -p ferric-tddft \
//!     --test validation_tddft_atom_character -- --ignored --nocapture --test-threads=1
//! ```
//!
//! Bars: roots 2e-5 eV (as the character test). On roots at least 10 meV from
//! their neighbours, each atom's hole and particle weight to
//! `1e-5 + 1e-3 |w|`. A degenerate pair is skipped: within a degenerate
//! subspace the individual roots are an arbitrary rotation, so their per-atom
//! character is not defined root by root.
//!
//! Controls, on every case and both partitions:
//!
//! * the weights of each root sum to 1 to 1e-10 (the exactness anchor:
//!   `Uᵀ V = Cᵀ S C = 1`, so the partition can only redistribute);
//! * on the two-fragment case each root's hole weight, and its particle
//!   weight, lies within 0.02 of 1 on one fragment, and the two sides need
//!   not agree: root 1 is locally excited on formaldehyde, roots 2 and 4
//!   carry the hole on ethylene with the particle on formaldehyde, root 3 is
//!   the reverse, root 5 sits on ethylene and root 6 is the bright ethylene
//!   π → π* (0.985 on ethylene). Hole and particle therefore label the two
//!   charge-transfer directions apart;
//! * a root of the isolated fragment (formaldehyde alone) is 100 % on it by
//!   construction, which is the sum rule above;
//! * a multi-scheme call returns the schemes in the order asked for, with
//!   weights equal to two single-scheme calls' bit for bit and the same
//!   excitation energies, so a second analysis neither perturbs the first nor
//!   re-solves; an empty request reports nothing and a repeat is ignored.
//!
//! Mutation checks (applied and reverted, 2026-11-27), each failing
//! the pair's case (then one test, `pair_b3lyp`, now three):
//!
//! * the hole and particle weights swapped: root 1's hole comes out 0.627 on
//!   the carbonyl carbon against PySCF's 0.015, a deviation of 0.61 (the
//!   localization control alone does not see a swap, the PySCF comparison
//!   does);
//! * the Löwdin metric left as `S` instead of `S^{1/2}`: the hole weights of
//!   root 1 sum to 1.358;
//! * the `Y` term dropped from `T^h` and `T^p`: TDA is unchanged (`Y = 0`) and
//!   the first Casida run breaks the sum rule, `Σ X² = 1.0018` on root 1 and
//!   1.0326 on root 5;
//! * Mulliken without its metric (`V = C` instead of `S C`): the hole weights
//!   of root 1 sum to 0.814.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_dft::grid::AtomicGridConfig;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_tddft::{
    run_tddft, AtomCharacter, AtomPartition, TddftConfig, TddftMethod, TddftResult, TddftSolver,
};
use serde_json::Value;

const HARTREE_TO_EV: f64 = 27.211_386_245_988;
const TOL_EV: f64 = 2e-5;
const ISOLATED_GAP_EV: f64 = 1e-2;
/// A fragment-localized root carries this much of its weight on one side.
const LOCAL_TOL: f64 = 0.02;

fn flat_grid() -> AtomicGridConfig {
    AtomicGridConfig {
        n_radial: 75,
        n_angular: 110,
        ..Default::default()
    }
}

fn load_ref(mol: &str) -> Value {
    let path = format!(
        "{}/../../testdata/reference/validation/tddft_atom_character/{mol}_6-31g.json",
        env!("CARGO_MANIFEST_DIR")
    );
    serde_json::from_str(&std::fs::read_to_string(&path).expect("reference")).unwrap()
}

fn f64s(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

fn fragments(refj: &Value) -> Option<Vec<Vec<usize>>> {
    refj["fragments"].as_array().map(|fs| {
        fs.iter()
            .map(|f| {
                f.as_array()
                    .unwrap()
                    .iter()
                    .map(|a| a.as_u64().unwrap() as usize)
                    .collect()
            })
            .collect()
    })
}

/// Every `(method, solver)` of a case.
const ALL_RUNS: [(TddftMethod, TddftSolver); 4] = [
    (TddftMethod::Tda, TddftSolver::Dense),
    (TddftMethod::Tda, TddftSolver::Davidson),
    (TddftMethod::Casida, TddftSolver::Dense),
    (TddftMethod::Casida, TddftSolver::Davidson),
];

fn check_case(mol: &str, key: &str, xc: Option<&str>, runs: &[(TddftMethod, TddftSolver)]) {
    let refj = load_ref(mol);
    let n_states = refj["n_states"].as_u64().unwrap() as usize;
    let xyz = format!(
        "{}/../../{}",
        env!("CARGO_MANIFEST_DIR"),
        refj["xyz"].as_str().unwrap()
    );
    let m = Molecule::load_xyz_with_charge(&xyz, 0, 1).unwrap();
    let obs = PreparedBasis::new(&m, &basis::bundled("6-31g").unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&m, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let mut cfg = RhfConfig::default()
        .with_dft_grid(flat_grid())
        .with_df_j_aux(ferric_scf::options::AuxBasis::parse("def2-universal-jkfit").unwrap())
        .with_df_k_aux(ferric_scf::options::AuxBasis::parse("def2-universal-jkfit").unwrap())
        .with_ri_j_precision(ferric_scf::df_j::RiJPrecision::F64)
        .with_density_conv(1e-8)
        .with_max_iter(300);
    cfg.xc = xc.map(str::to_string);
    cfg = cfg.with_ks_fits();
    let ctx = ParallelContext::default();
    let scf = solve_rhf(&ctx, &m, &obs, op, &bounds, &cfg).unwrap();
    let frags = fragments(&refj);
    let both = vec![AtomPartition::Mulliken, AtomPartition::Lowdin];
    for method in [TddftMethod::Tda, TddftMethod::Casida] {
        let mkey = if method == TddftMethod::Tda {
            "tda"
        } else {
            "casida"
        };
        let rec = &refj["cases"][key][mkey];
        for solver in [TddftSolver::Dense, TddftSolver::Davidson] {
            if !runs.contains(&(method, solver)) {
                continue;
            }
            let run = |schemes: Vec<AtomPartition>| {
                let tcfg = TddftConfig {
                    n_roots: n_states,
                    method,
                    grid: Some(flat_grid()),
                    xc: xc.map(str::to_string),
                    solver,
                    atom_character: schemes,
                    ..Default::default()
                };
                run_tddft(&m, &obs, &dfbs, &scf, &tcfg).unwrap()
            };
            // One solve, both analyses: the schemes read the same
            // amplitudes. The repeated Mulliken is dropped, so the order asked
            // for comes back without it.
            let r = run(vec![
                AtomPartition::Mulliken,
                AtomPartition::Lowdin,
                AtomPartition::Mulliken,
            ]);
            assert_eq!(
                r.atom_character
                    .iter()
                    .map(|set| set.partition)
                    .collect::<Vec<_>>(),
                both,
                "{mol}/{key}/{mkey}: the schemes come back in the order asked for, deduplicated"
            );
            for set in &r.atom_character {
                compare(
                    &format!(
                        "{mol}/{key}/{mkey}/{}/{}",
                        set.partition.name(),
                        solver.name()
                    ),
                    &r,
                    &set.roots,
                    rec,
                    set.partition,
                    n_states,
                    frags.as_deref(),
                );
            }
            // A multi-scheme call must give what two single-scheme calls give,
            // bit for bit: asking for the second analysis may not perturb the
            // first, and neither may it re-solve. Checked on TDA with the dense
            // solver to keep the run time down; the property involves neither
            // the method nor the eigensolver, and it held for all four
            // combinations when it was first measured.
            if method != TddftMethod::Tda || solver != TddftSolver::Dense {
                continue;
            }
            for partition in both.iter().copied() {
                let single = run(vec![partition]);
                let want = &single.atom_character;
                assert_eq!(want.len(), 1, "a single scheme returns one set");
                let got = r
                    .atom_character
                    .iter()
                    .find(|set| set.partition == partition)
                    .expect("the scheme asked for");
                assert_eq!(
                    got,
                    &want[0],
                    "{mol}/{key}/{mkey}/{}/{}: multi-scheme weights differ from the \
                     single-scheme ones",
                    partition.name(),
                    solver.name()
                );
                assert_eq!(
                    single.excitation_energies,
                    r.excitation_energies,
                    "{mol}/{key}/{mkey}/{}: the roots themselves must be identical",
                    solver.name()
                );
            }
        }
    }
    // Asking for nothing reports nothing. Checked beside the dense TDA run.
    if !runs.contains(&(TddftMethod::Tda, TddftSolver::Dense)) {
        return;
    }
    let off = TddftConfig {
        n_roots: n_states,
        method: TddftMethod::Tda,
        grid: Some(flat_grid()),
        xc: xc.map(str::to_string),
        solver: TddftSolver::Dense,
        ..Default::default()
    };
    assert!(run_tddft(&m, &obs, &dfbs, &scf, &off)
        .unwrap()
        .atom_character
        .is_empty());
}

fn compare(
    label: &str,
    r: &TddftResult,
    character: &[AtomCharacter],
    rec: &Value,
    partition: AtomPartition,
    n_states: usize,
    frags: Option<&[Vec<usize>]>,
) {
    let w_ref = f64s(&rec["omega_ev"]);
    let rows = &rec["partitions"][partition.name()];
    let mut worst = 0.0_f64;
    for k in 0..n_states {
        let w = r.excitation_energies[k] * HARTREE_TO_EV;
        assert!(
            (w - w_ref[k]).abs() < TOL_EV,
            "{label} root {k}: {w} vs {}",
            w_ref[k]
        );
        let c = &character[k];
        // Exactness anchor: the partition redistributes, it cannot create or
        // destroy weight.
        for (what, v) in [("hole", &c.hole), ("particle", &c.particle)] {
            let sum: f64 = v.iter().sum();
            assert!(
                (sum - 1.0).abs() < 1e-10,
                "{label} root {k}: {what} weights sum to {sum}"
            );
        }
        // Localization: on separated fragments one side holds the whole hole,
        // and one side the whole particle (not necessarily the same side).
        if let Some(frags) = frags {
            for (what, v) in [("hole", &c.hole), ("particle", &c.particle)] {
                let on: Vec<f64> = frags
                    .iter()
                    .map(|f| f.iter().map(|&a| v[a]).sum::<f64>())
                    .collect();
                let best = on.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                assert!(
                    best > 1.0 - LOCAL_TOL,
                    "{label} root {k}: {what} is not on one fragment: {on:?}"
                );
            }
        }
        let below = if k == 0 {
            f64::INFINITY
        } else {
            w_ref[k] - w_ref[k - 1]
        };
        let above = w_ref.get(k + 1).map_or(f64::INFINITY, |a| a - w_ref[k]);
        if below.min(above) < ISOLATED_GAP_EV {
            continue;
        }
        for (what, got) in [("hole", &c.hole), ("particle", &c.particle)] {
            let want = f64s(&rows[k][what]);
            assert_eq!(got.len(), want.len(), "{label} root {k}: {what} atom count");
            for (a, (&g, &v)) in got.iter().zip(&want).enumerate() {
                let d = (g - v).abs();
                worst = worst.max(d);
                assert!(
                    d < 1e-5 + 1e-3 * v.abs(),
                    "{label} root {k} atom {a}: {what} {g} vs PySCF {v} (|d| {d:.2e})"
                );
            }
        }
    }
    println!("{label}: weights sum to 1, worst atom deviation {worst:.2e}");
}

macro_rules! case {
    ($name:ident, $mol:literal, $key:literal, $xc:expr) => {
        case!($name, $mol, $key, $xc, &ALL_RUNS);
    };
    ($name:ident, $mol:literal, $key:literal, $xc:expr, $runs:expr) => {
        #[test]
        #[ignore = "validation: TDDFT atom-resolved state character vs PySCF"]
        fn $name() {
            check_case($mol, $key, $xc, $runs);
        }
    };
}

case!(formaldehyde_hf, "formaldehyde", "HF", None);
case!(formaldehyde_b3lyp, "formaldehyde", "B3LYP", Some("B3LYP"));
case!(
    formaldehyde_cam_b3lyp,
    "formaldehyde",
    "HYB_GGA_XC_CAM_B3LYP",
    Some("HYB_GGA_XC_CAM_B3LYP")
);
// The pair is by far the longest case, so its four runs are three tests.
case!(
    pair_b3lyp_tda_dense,
    "h2co_c2h4_8ang",
    "B3LYP",
    Some("B3LYP"),
    &ALL_RUNS[..1]
);
case!(
    pair_b3lyp_tda_davidson,
    "h2co_c2h4_8ang",
    "B3LYP",
    Some("B3LYP"),
    &ALL_RUNS[1..2]
);
case!(
    pair_b3lyp_casida,
    "h2co_c2h4_8ang",
    "B3LYP",
    Some("B3LYP"),
    &ALL_RUNS[2..]
);
