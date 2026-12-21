//! TDDFT excitation energies have the same bits with the AO 3-index source of
//! their RI tensors in memory and on scratch disk (`[memory] storage`).
//!
//! Ignored for now: `stream_ri_set` (`src/tddft.rs`) sizes the source from the
//! budget alone and never reads the storage policy, so `storage = "disk"`
//! leaves the whole run in memory, which `ferric_testkit::tiers` reports. A
//! budget small enough to spill the source is refused first, because the
//! response tensors `b_ov`, `b_oo`, `b_vv` together are as large as it.
//!
//! About 5 s once it runs (water and NH2 in 6-31G).

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_integrals::three_index_source::AO_SPILL_LABEL;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::uhf::solve_uhf;
use ferric_tddft::{run_tddft, TddftConfig, TddftMethod};
use ferric_testkit::tiers::{assert_tiers_agree, Tier};

const WATER: &str = "3\nH2O\nO 0 0 0.117790\nH 0 0.755453 -0.471161\nH 0 -0.755453 -0.471161\n";
const NH2: &str = "3\nNH2\nN 0 0 0.150\nH 0 0.800 -0.450\nH 0 -0.800 -0.450\n";

#[test]
#[ignore = "storage policy not read: tddft.rs, stream_ri_set builds its AO source at the budget; run once it does"]
fn excitation_energies_are_the_same_bits_with_the_ao_source_out_of_memory() {
    let op = Operator::coulomb();
    let ctx = ParallelContext::default();
    for (xyz, mult) in [(WATER, 1), (NH2, 2)] {
        let mol = Molecule::parse_xyz(xyz, 0, mult).unwrap();
        let obs = PreparedBasis::new(&mol, &basis::bundled("6-31g").unwrap()).unwrap();
        let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let cfg = RhfConfig::default().with_max_iter(200);
        let scf = if mult == 1 {
            solve_rhf(&ctx, &mol, &obs, op, &bounds, &cfg)
        } else {
            solve_uhf(&ctx, &mol, &obs, &bounds, &cfg)
        }
        .unwrap();
        for method in [TddftMethod::Tda, TddftMethod::Casida] {
            let cfg = TddftConfig {
                n_roots: 4,
                method,
                ..Default::default()
            };
            let what = format!("{method:?}, multiplicity {mult}");
            let e = assert_tiers_agree(&what, &[(AO_SPILL_LABEL, Tier::Disk)], || {
                let r = run_tddft(&mol, &obs, &dfbs, &scf, &cfg).unwrap();
                r.excitation_energies
            });
            assert_eq!(e.len(), 4, "{what}: {e:?}");
        }
    }
}
