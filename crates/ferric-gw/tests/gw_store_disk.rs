//! Memory == disk == recompute, bit for bit, for GW and BSE: under
//! `storage = "disk"` or `"recompute"` the AO 3-index source the dressed MO
//! tensor `b_full` streams from (`mo_b::build_mo_bs_from_source`) takes its
//! spill tier, and the shared streamer chunks the dressing at global aux
//! multiples, so neither the quasiparticle nor the excitation energies move in
//! the last bit. The inverse dielectric matrices `ε̃(iω_k)⁻¹ − I` go to disk
//! with it, one node per panel, and so do the factors of the matrix-free BSE
//! solver. (`b_full` itself is one dense array while GW builds and reads it.)
//!
//! `ferric_testkit::tiers` checks that each run spilled both; the QP
//! correction and the BSE energies are checked to be non-trivial.
//!
//! About 15 s.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_gw::bse::{
    run_bse_full, run_bse_solver_on, run_bse_tda, BseMethod, BseOptions, BseSolver,
};
use ferric_gw::{run_gw, run_u_gw, GwConfig, GwMethod};
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_integrals::three_index_source::AO_SPILL_LABEL;
use ferric_rpa::config::{PdepRpaConfig, QuadratureConfig, QuadratureScheme};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::rohf::solve_rohf;
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::uhf::solve_uhf;
use ferric_scf::{PreparedSystem, ScfResult};
use ferric_testkit::tiers::{assert_tiers_agree, Moves, Tier};

const WATER: &str = "3\nH2O\nO 0 0 0.117790\nH 0 0.755453 -0.471161\nH 0 -0.755453 -0.471161\n";
const NH2: &str = "3\nNH2\nN 0 0 0.150\nH 0 0.800 -0.450\nH 0 -0.800 -0.450\n";

/// Both go to disk under `storage = "recompute"` too.
const MOVED: &[Moves<'static>] = &[
    (AO_SPILL_LABEL, Tier::Disk),
    ("the inverse dielectric W(iω)", Tier::Disk),
];

struct Sys {
    mol: Molecule,
    obs: PreparedBasis,
    dfbs: PreparedBasis,
    scf: ScfResult,
}

#[derive(Clone, Copy, Debug)]
enum Ref {
    Rhf,
    Uhf,
    Rohf,
}

fn system(reference: Ref, obs: &str) -> Sys {
    let mol = match reference {
        Ref::Rhf => Molecule::parse_xyz(WATER, 0, 1),
        _ => Molecule::parse_xyz(NH2, 0, 2),
    }
    .unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled(obs).unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let ctx = ParallelContext::default();
    let cfg = RhfConfig::default().with_max_iter(200);
    let scf = match reference {
        Ref::Rhf => solve_rhf(&ctx, &mol, &obs, op, &bounds, &cfg),
        Ref::Uhf => solve_uhf(&ctx, &mol, &obs, &bounds, &cfg),
        Ref::Rohf => solve_rohf(&ctx, &mol, &obs, op, &bounds, &cfg),
    }
    .unwrap();
    assert!(scf.converged, "{reference:?}");
    Sys {
        mol,
        obs,
        dfbs,
        scf,
    }
}

fn pdep_cfg() -> PdepRpaConfig {
    PdepRpaConfig {
        quadrature: QuadratureConfig {
            scheme: QuadratureScheme::GaussLegendre,
            n_points: 12,
            u0: 0.5,
        },
        trunc_thresh: 0.0,
        need_eigenvalues_freq: true,
        ..Default::default()
    }
}

/// HOMO and LUMO of water; of NH2, the alpha HOMO and the beta LUMO are both
/// orbital 4.
fn g0w0() -> GwConfig {
    GwConfig {
        method: GwMethod::G0W0,
        qp_mos: Some(4..6),
        ..Default::default()
    }
}

#[test]
fn g0w0_qp_energies_are_the_same_bits_with_the_stores_out_of_memory() {
    let s = system(Ref::Rhf, "cc-pvdz");
    let op = Operator::coulomb();
    let qp = assert_tiers_agree("G0W0@RHF", MOVED, || {
        let r = run_gw(
            &s.mol,
            &s.obs,
            &s.dfbs,
            op,
            &s.scf,
            &pdep_cfg(),
            &g0w0(),
            None,
        );
        r.unwrap().eps_qp.to_vec()
    });
    let shift = (qp[0] - s.scf.eps_r()[4]).abs();
    assert!(shift > 1e-3, "trivial QP correction {shift:e}");
}

/// With a frozen core the same pass over the AO source also feeds the core's
/// part of Σ_x, which a Kohn–Sham reference brings into the QP energies. The
/// v_xc here is a constant: only the bits are compared.
#[test]
fn frozen_core_exchange_is_the_same_bits_with_the_stores_out_of_memory() {
    let s = system(Ref::Rhf, "6-31g");
    let vxc = ndarray::Array1::from_elem(s.scf.eps_r().len(), -0.4);
    let run = |frozen_core: usize| {
        let pdep = PdepRpaConfig {
            frozen_core,
            ..pdep_cfg()
        };
        let gw = GwConfig {
            frozen_core,
            ..g0w0()
        };
        let op = Operator::coulomb();
        run_gw(&s.mol, &s.obs, &s.dfbs, op, &s.scf, &pdep, &gw, Some(&vxc)).unwrap()
    };
    let got = assert_tiers_agree("G0W0, frozen core 1", MOVED, || {
        let r = run(1);
        r.eps_qp.iter().chain(&r.sigma_x).copied().collect()
    });
    // Freezing the core leaves Σ_x where it was.
    for (x, all) in got[2..].iter().zip(&run(0).sigma_x) {
        assert!((x - all).abs() < 1e-11, "Σx {x} vs all-electron {all}");
    }
}

#[test]
fn u_g0w0_qp_energies_are_the_same_bits_with_the_stores_out_of_memory() {
    let op = Operator::coulomb();
    for reference in [Ref::Uhf, Ref::Rohf] {
        let s = system(reference, "6-31g");
        let what = format!("U-G0W0@{reference:?}");
        let qp = assert_tiers_agree(&what, MOVED, || {
            let r = run_u_gw(
                &s.mol,
                &s.obs,
                &s.dfbs,
                op,
                &s.scf,
                &pdep_cfg(),
                &g0w0(),
                None,
            )
            .unwrap();
            r.eps_qp_a.iter().chain(&r.eps_qp_b).copied().collect()
        });
        assert_eq!(qp.len(), 4, "{what}: two orbitals per spin");
    }
}

#[test]
fn bse_energies_are_the_same_bits_with_the_stores_out_of_memory() {
    let s = system(Ref::Rhf, "6-31g");
    let op = Operator::coulomb();
    for (what, run) in [
        ("BSE-TDA", run_bse_tda as BseDriver),
        ("BSE", run_bse_full as BseDriver),
    ] {
        let mut lowest = Vec::new();
        for frozen_core in [0, 1] {
            let what = format!("{what}, frozen core {frozen_core}");
            let cfg = PdepRpaConfig {
                frozen_core,
                ..pdep_cfg()
            };
            let w = assert_tiers_agree(&what, MOVED, || {
                let r = run(&s.mol, &s.obs, &s.dfbs, op, &s.scf, &cfg, frozen_core).unwrap();
                r.omega.to_vec()
            });
            assert!(w[0] > 0.05, "{what}: lowest excitation {} Ha", w[0]);
            lowest.push(w[0]);
        }
        assert_ne!(lowest[0], lowest[1], "{what}: the core was not frozen");
    }
}

type BseDriver = fn(
    &Molecule,
    &PreparedBasis,
    &PreparedBasis,
    Operator,
    &ScfResult,
    &PdepRpaConfig,
    usize,
) -> Result<ferric_gw::bse::BseResult, ferric_core::FerricError>;

/// The matrix-free solver reads `b_full` from scratch disk in the chunks it
/// contracts, so the roots of TDA and of the full problem are the same bits.
/// Keeping `b_full` in memory whatever `storage` says fails the store check.
#[test]
fn matrix_free_bse_is_the_same_bits_with_its_factors_out_of_memory() {
    let s = system(Ref::Rhf, "cc-pvdz");
    let psys = PreparedSystem::new(s.mol.clone(), &basis::bundled("cc-pvdz").unwrap()).unwrap();
    let aux = psys
        .prepare_aux(&basis::bundled("cc-pvdz-ri").unwrap())
        .unwrap();
    let moved: Vec<Moves<'static>> = MOVED
        .iter()
        .copied()
        .chain([("the BSE factors", Tier::Disk)])
        .collect();
    let opts = BseOptions {
        solver: BseSolver::Davidson {
            n_roots: 3,
            settings: Default::default(),
        },
        pcm: None,
    };
    for method in [BseMethod::Tda, BseMethod::Full] {
        let omega = assert_tiers_agree("matrix-free BSE", &moved, || {
            let r = run_bse_solver_on(&aux, &s.scf, None, method, &opts, &pdep_cfg(), 0);
            let r = r.unwrap();
            [r.omega, r.oscillator_strength].concat()
        });
        assert!(omega[0] > 0.1, "{method:?}: {}", omega[0]);
    }
}
