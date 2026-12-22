//! References that do not fill their lowest orbitals, for the tests of what a
//! correlated method does with them. Shared by the MP2, coupled-cluster and
//! RPA test binaries.
#![allow(dead_code)] // no binary uses every state

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::mom::MomReference;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::uhf::solve_uhf_from_spin_densities;
use ferric_scf::ScfResult;
use ndarray::{s, Array2};

const WATER: &str = "3\nh2o\nO 0 0 0.117790\nH 0 0.755453 -0.471161\nH 0 -0.755453 -0.471161\n";
const CO: &str = "2\nco\nC 0 0 0\nO 0 0 1.13\n";

/// A molecule, its orbital and fitting bases, and an SCF result.
pub struct Held {
    pub mol: Molecule,
    pub obs: PreparedBasis,
    pub aux: PreparedBasis,
    pub scf: ScfResult,
}

/// `C_occ C_occᵀ` of the given columns of `c`.
pub fn density_of(c: &Array2<f64>, columns: std::ops::Range<usize>) -> Array2<f64> {
    let occ = c.slice(s![.., columns]);
    occ.dot(&occ.t())
}

fn tight() -> RhfConfig {
    RhfConfig::default()
        .with_energy_conv(1e-11)
        .with_density_conv(1e-9)
        .with_max_iter(200)
}

fn bases(mol: &Molecule, obs: &str) -> (PreparedBasis, PreparedBasis) {
    let prepare = |name: &str| PreparedBasis::new(mol, &basis::bundled(name).unwrap()).unwrap();
    (prepare(obs), prepare("cc-pvdz-ri"))
}

/// The closed shell `xyz` in `obs` under `cfg`.
fn closed_shell(xyz: &str, obs: &str, cfg: &RhfConfig) -> Held {
    let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
    let (obs, aux) = bases(&mol, obs);
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let scf = solve_rhf(&ParallelContext::default(), &mol, &obs, op, &bounds, cfg).unwrap();
    Held { mol, obs, aux, scf }
}

/// The water cation (STO-3G UHF) with the beta hole in the O 1s orbital, held
/// by initial maximum overlap with the neutral molecule's orbitals.
pub fn water_core_hole() -> Held {
    let neutral = closed_shell(WATER, "sto-3g", &tight());
    let c = neutral.scf.mos_r();
    let mol = Molecule::parse_xyz(WATER, 1, 2).unwrap();
    let (obs, aux) = (neutral.obs, neutral.aux);
    let bounds = SchwarzBounds::compute(Operator::coulomb(), &obs).unwrap();
    let mut cfg = tight();
    cfg.mom_reference = MomReference::Initial;
    let start = (&density_of(c, 0..5), &density_of(c, 1..5));
    let ctx = ParallelContext::default();
    let scf = solve_uhf_from_spin_densities(&ctx, &mol, &obs, &bounds, &cfg, start, None).unwrap();
    assert!(scf.converged);
    // The hole is in the core: about 20 Ha above the cation's ground state.
    assert!(
        scf.energy - neutral.scf.energy > 15.0,
        "no core hole: {} against the neutral's {}",
        scf.energy,
        neutral.scf.energy
    );
    Held { mol, obs, aux, scf }
}

/// CO/6-31G RHF held 5.5 Ha above its ground state by maximum overlap with a
/// poor core-Hamiltonian guess (`ferric-scf/tests/rhf_level_shift_mom.rs`).
pub fn co_held_closed_shell() -> Held {
    let cfg = tight()
        .with_guess(ferric_scf::options::Guess::Core)
        .with_mom_after_iter(1);
    let held = closed_shell(CO, "6-31g", &cfg);
    let ground = closed_shell(CO, "6-31g", &tight());
    assert!(held.scf.converged);
    assert!(
        held.scf.energy - ground.scf.energy > 5.0,
        "the state is not a held one: {} against {}",
        held.scf.energy,
        ground.scf.energy
    );
    held
}

/// Water/STO-3G with occupations smeared at 0.1 Ha.
pub fn water_smeared() -> Held {
    let mut cfg = tight();
    cfg.smearing_sigma = Some(0.1);
    let smeared = closed_shell(WATER, "sto-3g", &cfg);
    let whole = density_of(smeared.scf.mos_r(), 0..5);
    let dev = ferric_testkit::compare::max_abs_diff(&whole, &smeared.scf.density_alpha);
    assert!(dev > 1e-3, "the smearing changed nothing: {dev:.1e}");
    smeared
}

/// `Err`'s text, for a call that must refuse.
pub fn refusal<T>(what: &str, r: Result<T, FerricError>) -> String {
    match r {
        Ok(_) => panic!("{what} ran on a reference it must refuse"),
        Err(e) => e.to_string(),
    }
}
