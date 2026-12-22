//! Memory == disk == recompute, bit for bit, for a G0W0 quasiparticle
//! energy: under `storage = "disk"` or `"recompute"` the AO 3-index source
//! the dressed MO tensor `b_full` streams from
//! (`mo_b::build_mo_bs_from_source`) takes its spill tier, and the shared
//! streamer chunks the dressing at global aux multiples, so the QP energies
//! must not move in the last bit. (`b_full` itself is not on the store yet.)
//!
//! Vacuity: each run must actually spill (checked on the AO budget the policy
//! hands the source) and the QP correction must be non-trivial.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_gw::{run_gw, GwConfig, GwMethod};
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_rpa::config::{PdepRpaConfig, QuadratureConfig, QuadratureScheme};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_tensors::store::{set_storage_policy, StoragePolicy};

const WATER: &str = "3\nH2O\nO 0 0 0.117790\nH 0 0.755453 -0.471161\nH 0 -0.755453 -0.471161\n";

#[test]
fn g0w0_qp_energies_are_the_same_bits_with_the_ao_source_out_of_memory() {
    let mol = Molecule::parse_xyz(WATER, 0, 1).unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let scf = solve_rhf(
        &ParallelContext::default(),
        &mol,
        &obs,
        op,
        &bounds,
        &RhfConfig::default(),
    )
    .unwrap();
    assert!(scf.converged);
    let pdep_cfg = PdepRpaConfig {
        quadrature: QuadratureConfig {
            scheme: QuadratureScheme::GaussLegendre,
            n_points: 12,
            u0: 0.5,
        },
        trunc_thresh: 0.0,
        ..Default::default()
    };
    let homo = 4;
    let gw_cfg = GwConfig {
        method: GwMethod::G0W0,
        qp_mos: Some(homo..homo + 2),
        ..Default::default()
    };
    let run = |policy| {
        set_storage_policy(Some(policy));
        let r = run_gw(&mol, &obs, &dfbs, op, &scf, &pdep_cfg, &gw_cfg, None);
        set_storage_policy(None);
        r.unwrap()
    };
    let mem = run(StoragePolicy::Memory);
    for policy in [StoragePolicy::Disk, StoragePolicy::Recompute] {
        set_storage_policy(Some(policy));
        let out_budget =
            ferric_rpa::b_ov_store::ao_source_budget(usize::MAX, dfbs.nbasis(), obs.nbasis())
                .unwrap();
        set_storage_policy(None);
        let (tier, _) = ferric_integrals::three_index_source::planned_residency(
            obs.nbasis(),
            dfbs.nbasis(),
            out_budget,
        );
        assert_eq!(
            tier,
            ferric_integrals::three_index_source::jk_storage::Tier::Spill,
            "{policy:?} must take the AO source out of memory"
        );
        let other = run(policy);
        assert_eq!(mem.mo_indices, other.mo_indices);
        for (k, (a, b)) in mem.eps_qp.iter().zip(&other.eps_qp).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "QP {}: memory {a:.16e} vs {policy:?} {b:.16e}",
                mem.mo_indices[k]
            );
        }
    }
    let shift = (mem.eps_qp[0] - mem.eps_mf[0]).abs();
    assert!(shift > 1e-3, "trivial QP correction {shift:e}");
}
