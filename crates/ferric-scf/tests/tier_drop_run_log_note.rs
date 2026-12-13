//! A 3-index tensor that does not get a memory tier (spilled, recomputed, or a
//! dressed band spilled beside what is resident) is recorded in the run log as
//! a `three_index_tier_drop` note, not only on stderr: a run that is slow for
//! this reason must say so after the fact.
//!
//! Artifact hypothesis: with an ample budget nothing drops, so the ample run
//! writes no note (the hook fires only on a real drop); at a budget below the
//! raw tensor the note names the raw tensor and the tier it took.
//!
//! Own binary: the run log is process-global.

use ferric_core::basis;
use ferric_core::memory::pool::clear_global;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_scf::df_k::RiKPrecision;

const AUX: &str = "def2-universal-jkfit";

fn notes(path: &std::path::Path) -> Vec<serde_json::Value> {
    std::fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
        .filter(|v| v["record"] == "three_index_tier_drop")
        .collect()
}

#[test]
fn a_spilled_tensor_is_noted_in_the_run_log() {
    clear_global();
    let path = std::env::temp_dir().join(format!("ferric-tier-drop-{}.jsonl", std::process::id()));
    assert!(ferric_scf::runlog::init(&path));
    let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
    let prep = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
    let aux = PreparedBasis::new(&mol, &basis::bundled(AUX).unwrap()).unwrap();
    let tensor = aux.nbasis() * prep.nbasis() * prep.nbasis() * 8;
    let ctx = ParallelContext::default();
    let pair = |budget| {
        ferric_scf::build_rsh_dfk_pair(
            &ctx,
            &mol,
            &prep,
            &ferric_scf::FitBasis::bundled(AUX).unwrap(),
            0.33,
            budget,
            RiKPrecision::F64,
        )
        .map(|_| ())
        .unwrap()
    };

    pair(1 << 30);
    assert!(notes(&path).is_empty(), "an ample budget drops nothing");

    pair(tensor / 8);
    let n = notes(&path);
    assert!(
        n.iter().any(|v| v["tensor"] == "raw (P|mn)"
            && v["tier"] == "Spill"
            && v["reason"] == "budget"),
        "the spilled raw tensor must be noted: {n:?}"
    );
    let _ = std::fs::remove_file(&path);
}
