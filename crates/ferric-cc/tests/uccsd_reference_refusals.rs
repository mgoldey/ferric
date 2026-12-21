//! UCCSD, its (T) and the spin-orbital oracle leave out every term with an
//! occupied-virtual Fock element, so they must refuse a reference for which
//! those elements do not vanish, whatever its `Spin` tag says.
//!
//! A semicanonicalized ROHF result is tagged `Spin::Unrestricted` and carries
//! per-spin orbital energies, so nothing but its stored spin Focks (or a
//! functional name, for a Kohn-Sham result) tells it from a UHF one.
//!
//! ```text
//! OPENBLAS_NUM_THREADS=1 cargo test -p ferric-cc --test uccsd_reference_refusals
//! ```

use ferric_cc::ccsd::ccsd_uhf_spin_orbital;
use ferric_cc::u_ccsd::u_ccsd;
use ferric_cc::u_ccsd_t::u_ccsd_t;
use ferric_cc::{CcConfig, CcsdLadder};
use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::rhf::RhfConfig;
use ferric_scf::rohf::solve_rohf;
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::semicanonical::semicanonicalize_from_spin_focks;
use ferric_scf::uhf::solve_uhf;
use ferric_scf::Spin;

const OH: &str = "2\n\nO 0.0 0.0 0.0\nH 0.0 0.0 0.9697\n";

#[test]
fn references_with_a_nonzero_ov_fock_are_refused() {
    let mol = Molecule::parse_xyz(OH, 0, 2).unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("6-31g").unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let ctx = ParallelContext::default();
    let scf_cfg = RhfConfig::default()
        .with_density_conv(1e-9)
        .with_energy_conv(1e-10)
        .with_max_iter(300);
    let cfg = CcConfig::default();

    // Control: the UHF reference itself runs through all three.
    let uhf = solve_uhf(&ctx, &mol, &obs, &bounds, &scf_cfg).unwrap();
    let cc = u_ccsd(&mol, &obs, &dfbs, op, &uhf, &cfg).unwrap();
    assert!(u_ccsd_t(&mol, &obs, &dfbs, op, &uhf, &cc, &cfg).is_ok());
    assert!(ccsd_uhf_spin_orbital(&mol, &obs, &dfbs, op, &uhf, &cfg).is_ok());

    let rohf = solve_rohf(&ctx, &mol, &obs, op, &bounds, &scf_cfg).unwrap();
    let semi = semicanonicalize_from_spin_focks(&mol, &rohf).unwrap();
    // Not vacuous: the elements the equations drop are far from zero here.
    assert!(
        semi.max_ov_alpha.max(semi.max_ov_beta) > 1e-3,
        "f_ov {:.1e}/{:.1e}",
        semi.max_ov_alpha,
        semi.max_ov_beta
    );
    let semi = semi.to_unrestricted_result(&rohf);
    assert!(matches!(semi.spin, Spin::Unrestricted));
    let mut ks = uhf.clone();
    ks.xc = Some("PBE".into());

    for (what, scf, needle) in [
        ("raw ROHF", &rohf, "UHF reference"),
        ("semicanonical ROHF", &semi, "semicanonicalized"),
        ("Kohn-Sham", &ks, "Kohn-Sham"),
    ] {
        let errors = [
            u_ccsd(&mol, &obs, &dfbs, op, scf, &cfg).err(),
            u_ccsd_t(&mol, &obs, &dfbs, op, scf, &cc, &cfg).err(),
            ccsd_uhf_spin_orbital(&mol, &obs, &dfbs, op, scf, &cfg).err(),
        ];
        for (k, e) in errors.into_iter().enumerate() {
            let e = e.unwrap_or_else(|| panic!("{what}: entry point {k} accepted it"));
            assert!(e.to_string().contains(needle), "{what}, entry {k}: {e}");
        }
    }

    // A ladder setting UCCSD does not read is an error, not ignored.
    let ri = CcConfig {
        ladder: CcsdLadder::Ri,
        ..Default::default()
    };
    let e = u_ccsd(&mol, &obs, &dfbs, op, &uhf, &ri).unwrap_err();
    assert!(e.to_string().contains("closed-shell CCSD only"), "{e}");
}
