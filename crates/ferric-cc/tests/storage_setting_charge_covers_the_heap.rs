//! The memory plans of LinLCCD, DLPNO-LinLCCD, FNO, LCCD and closed-shell (T)
//! against the Rust heap, through a counting global allocator: what each
//! charges covers what it holds, and a tensor the store moved out is really
//! gone.
//!
//! (H2)3/cc-pVTZ: 3 occupied, 81 virtual orbitals, 180 auxiliary functions, so
//! the AO 3-index tensor is 10.2 MB, `B_vv` 9.4 MB and `ovvv` 12.7 MB. The
//! `Memory` run has a budget that holds everything, the others one that does
//! not hold the AO tensor (nor, for (T), `ovvv`). LCCD keeps packed
//! `(ac|bd)` rows and DLPNO-LinLCCD a pair-pair overlap cache that dwarf their
//! AO tensor, so for them, on water, only the charge is checked.
//!
//! SLACK = 1 MiB is for what the plans leave out: integral engines, orbital
//! coefficients and energies, one worker's dressing scratch.
//!
//! Keep this file to ONE test (see `counting`).

mod counting;

use counting::charged_run;
use ferric_cc::ccsd_closed_shell::ccsd_closed_shell;
use ferric_cc::ccsd_t_closed_shell::ccsd_t_closed_shell;
use ferric_cc::dlpno_linlccd::dlpno_linlccd_hh;
use ferric_cc::fno::{fno_reference_raw, FnoConfig, FnoCriterion};
use ferric_cc::linlccd::{linlccd, LadderVariant};
use ferric_cc::CcConfig;
use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mp2::lccd_cepa0::{lccd, LccdConfig};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::ScfResult;
use ferric_tensors::store::StoragePolicy::{self, Disk, Memory, Recompute};

const SLACK: usize = 1 << 20;
const AMPLE: usize = 60_000_000;
const OP: fn() -> Operator = Operator::coulomb;

struct Sys {
    mol: Molecule,
    obs: PreparedBasis,
    aux: PreparedBasis,
    rhf: ScfResult,
}

fn system(xyz: &str, obs: &str, aux: &str) -> Sys {
    let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled(obs).unwrap()).unwrap();
    let aux = PreparedBasis::new(&mol, &basis::bundled(aux).unwrap()).unwrap();
    let bounds = SchwarzBounds::compute(OP(), &obs).unwrap();
    let ctx = ParallelContext::default();
    let rhf = solve_rhf(&ctx, &mol, &obs, OP(), &bounds, &RhfConfig::default()).unwrap();
    Sys { mol, obs, aux, rhf }
}

fn cfg(budget: usize) -> CcConfig {
    CcConfig {
        memory_budget_bytes: Some(budget),
        ..Default::default()
    }
}

/// `f(budget)` in memory at [`AMPLE`] and off memory at `tight`: the same
/// energy, each heap covered, and the in-memory one higher by `gone` bytes.
fn check(what: &str, tight: usize, gone: usize, f: impl Fn(usize) -> f64 + Sync) {
    let run =
        |policy: StoragePolicy, budget| charged_run(what, policy, budget, SLACK, || f(budget));
    let (e_held, held) = run(Memory, AMPLE);
    for policy in [Disk, Recompute] {
        let (e, moved) = run(policy, tight);
        assert!(
            (e - e_held).abs() < 1e-10,
            "{what} {policy:?}: {e} vs {e_held}"
        );
        assert!(
            held > moved + gone,
            "{what} {policy:?}: high-water {moved} B, in memory {held} B, expected {gone} B less"
        );
    }
}

#[test]
fn charges_cover_the_heap_on_every_tier() {
    let s = system(
        "6\n(H2)3\nH 0 0 0\nH 0 0 0.74\nH 0 3 0\nH 0 3 0.74\nH 3 0 0\nH 3 0 0.74\n",
        "cc-pvtz",
        "cc-pvtz-ri",
    );
    let (mol, obs, aux, rhf) = (&s.mol, &s.obs, &s.aux, &s.rhf);
    let ao = aux.nbasis() * obs.nbasis().pow(2) * 8;

    for variant in [LadderVariant::Hh, LadderVariant::DriversOnly] {
        check(&format!("LinLCCD {variant:?}"), 5_000_000, ao / 3, |b| {
            let r = linlccd(mol, obs, aux, OP(), rhf, &cfg(b), variant);
            r.unwrap().correlation_energy
        });
    }
    // In memory the ladder panel takes what 60 MB leave; at 24 MB, little more
    // than the dressed blocks need, it is narrow and the stores are on disk.
    check("LinLCCD Full", 24_000_000, ao, |b| {
        let r = linlccd(mol, obs, aux, OP(), rhf, &cfg(b), LadderVariant::Full);
        r.unwrap().correlation_energy
    });
    check("FNO", 5_000_000, ao / 3, |b| {
        let keep = FnoConfig {
            criterion: FnoCriterion::Retained(0.99),
        };
        let r = fno_reference_raw(mol, obs, aux, OP(), rhf, &cfg(b), &keep);
        r.unwrap().e_mp2_kept
    });
    let cc = ccsd_closed_shell(mol, obs, aux, OP(), rhf, &cfg(AMPLE)).unwrap();
    // The dressed blocks alone, with their MO chunk, are 20 MB.
    check("(T)", 24_000_000, ao / 4, |b| {
        ccsd_t_closed_shell(mol, obs, aux, OP(), rhf, &cc, &cfg(b)).unwrap()
    });

    let w = system(
        "3\nwater\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n",
        "cc-pvdz",
        "cc-pvdz-ri",
    );
    for policy in [Memory, Disk, Recompute] {
        let _ = charged_run("DLPNO-LinLCCD", policy, AMPLE, SLACK, || {
            let c = cfg(AMPLE);
            dlpno_linlccd_hh(&w.mol, &w.obs, &w.aux, OP(), &w.rhf, &c, 1e-6, None).unwrap()
        });
        let _ = charged_run("LCCD", policy, AMPLE, SLACK, || {
            let c = LccdConfig {
                memory_budget_bytes: Some(AMPLE),
                ..Default::default()
            };
            lccd(&w.mol, &w.obs, &w.aux, OP(), &w.rhf, &c).unwrap()
        });
    }
}
