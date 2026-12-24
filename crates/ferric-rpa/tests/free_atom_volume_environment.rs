//! The free-atom volume (the TS / MBD@rsSCS ratio denominator) is a property
//! of the ISOLATED atom: the molecule's environment must not reach it.
//!
//!   OPENBLAS_NUM_THREADS=1 cargo test -p ferric-rpa --test free_atom_volume_environment

use ferric_core::basis;
use ferric_core::external_potential::{ExternalPotential, PointCharge};
use ferric_core::parallel::ParallelContext;
use ferric_integrals::operator::Operator;
use ferric_rpa::dispersion::live_free_atom_volume;
use ferric_scf::properties::SphericalFreeAtom;
use ferric_scf::rhf::RhfConfig;

fn base() -> RhfConfig {
    RhfConfig::default()
        .with_max_iter(200)
        .with_energy_conv(1e-10)
        .with_density_conv(1e-8)
}

/// A +1 point charge 3 Bohr from the origin (where the free atom is solved)
/// and a uniform field: an environment that strongly polarizes an atom there.
fn embedded() -> RhfConfig {
    let mut c = base().with_external_potential(ExternalPotential {
        point_charges: vec![PointCharge {
            q: 1.0,
            x: 0.0,
            y: 0.0,
            z: 3.0,
        }],
        smeared_charges: Vec::new(),
        field: Some([0.0, 0.0, 0.02]),
    });
    c.cosmo = Some(Default::default());
    c
}

fn pbe() -> RhfConfig {
    base().with_xc("PBE")
}

/// `∫ ρ r³` over all space in closed form for an s-only density: each pair of
/// primitives with exponents summing to p contributes `4π/p³`.
fn closed_form_volume(atom: &SphericalFreeAtom, z: i32) -> f64 {
    let shells = atom.basis.for_element(z).expect("shells");
    let s: Vec<_> = shells.iter().filter(|s| s.l == 0).collect();
    let offsets: Vec<usize> = shells
        .iter()
        .scan(0, |next, sh| {
            let here = *next;
            *next += 2 * sh.l as usize + 1;
            Some((sh.l, here))
        })
        .filter_map(|(l, o)| (l == 0).then_some(o))
        .collect();
    let norm = |a: f64| (2.0 * a / std::f64::consts::PI).powf(0.75);
    let mut v = 0.0;
    for (si, &oi) in s.iter().zip(&offsets) {
        for (sj, &oj) in s.iter().zip(&offsets) {
            for (&ai, &ci) in si.exponents.iter().zip(&si.coefficients) {
                for (&aj, &cj) in sj.exponents.iter().zip(&sj.coefficients) {
                    v += atom.density[(oi, oj)]
                        * ci
                        * cj
                        * norm(ai)
                        * norm(aj)
                        * 4.0
                        * std::f64::consts::PI
                        / (ai + aj).powi(3);
                }
            }
        }
    }
    v
}

/// The free-atom volume is `∫ ρ r³` over all space. For H and Li it has a closed
/// form, with no quadrature in it. Catches: a density floor in the Hirshfeld
/// weight (H is 1.2e-3 low in cc-pVDZ and 4e-2 in aug-cc-pVDZ with 1e-12), a
/// grid that ends too close to the atom (Li loses 24% at 6 Bohr).
#[test]
fn free_atom_volume_is_the_whole_r3_moment() {
    let ctx = ParallelContext::default();
    let op = Operator::coulomb();
    for (z, bname) in [
        (1, "cc-pvdz"),
        (1, "aug-cc-pvdz"),
        (3, "cc-pvdz"),
        (3, "aug-cc-pvdz"),
    ] {
        let bs = basis::bundled(bname).expect("basis");
        let atom = SphericalFreeAtom::solve(&ctx, z, &bs, op, &pbe()).expect("atom");
        let exact = closed_form_volume(&atom, z);
        let v = live_free_atom_volume(&ctx, z as usize, &bs, op, &pbe()).expect("volume");
        let rel = (v / exact - 1.0).abs();
        println!("Z={z} {bname}: v = {v:.9}, closed form {exact:.9}, rel {rel:.1e}");
        assert!(rel < 3e-6, "Z={z} {bname}: {v} vs {exact} ({rel:.2e})");
    }
}

/// PBE volumes of the spherical, non-spin-polarised atom in def2-SVP against an
/// independent solver on PySCF integrals (`spherical_atom.py`, whose volumes
/// agree between its level-3 and level-9 grids to 1e-6). I carries a
/// 28-electron ECP. Catches: a spin-polarised atom, an
/// occupation taken from orbital energies, a missing ECP.
#[test]
fn free_atom_volumes_match_the_pyscf_spherical_atom() {
    let ctx = ParallelContext::default();
    let bs = basis::bundled("def2-svp").expect("def2-svp");
    for (z, reference) in [
        (1, 8.3035373),
        (3, 102.5967650),
        (6, 33.3778829),
        (8, 19.9518809),
        (53, 148.6626058),
    ] {
        let v = live_free_atom_volume(&ctx, z, &bs, Operator::coulomb(), &pbe()).expect("volume");
        let rel = (v / reference - 1.0).abs();
        println!("Z={z}: v = {v:.7}, PySCF {reference:.7}, rel {rel:.1e}");
        assert!(rel < 1e-5, "Z={z}: {v} vs {reference} ({rel:.2e})");
    }
}

/// An isolated closed-shell atom has volume ratio 1: it is its own free atom.
/// Catches a floor on either side of the ratio, and a free atom solved with
/// another functional or basis than the molecule. (A spin-polarised atom has a
/// smaller ratio, 0.83 for H at the PBE basis limit.)
#[test]
fn an_isolated_closed_shell_atom_has_volume_ratio_one() {
    use ferric_core::mol::Molecule;
    use ferric_rpa::dispersion::{mbd_rsscs_for_density, MbdFreeAtomCache, MbdRsscsConfig};
    use ferric_scf::screening::SchwarzBounds;

    let ctx = ParallelContext::default();
    let bs = basis::bundled("aug-cc-pvdz").expect("basis");
    let op = Operator::coulomb();
    let mol = Molecule::parse_xyz("1\nHe\nHe 0 0 0\n", 0, 1).expect("He");
    let cache = MbdFreeAtomCache::build(&ctx, &mol, &bs, op, &pbe()).expect("cache");
    let prep = ferric_integrals::basis_bridge::PreparedBasis::new(&mol, &bs).expect("prep");
    let bounds = SchwarzBounds::compute(op, &prep).expect("bounds");
    let scf = ferric_scf::rhf::solve_rhf(&ctx, &mol, &prep, op, &bounds, &pbe()).expect("scf");
    let cfg = MbdRsscsConfig::with_beta(0.83);
    let out = mbd_rsscs_for_density(&cache, &mol, &bs, scf.density_total(), &cfg, false)
        .expect("volumes");
    let ratio = out.volume_ratios[0];
    // The two SCFs of the same atom differ by their convergence only.
    assert!((ratio - 1.0).abs() < 1e-6, "isolated He ratio {ratio}");
}

/// Catches: the environment leaking into the free-atom SCF (external
/// potential, COSMO). Bit-identical, because the stripped configuration IS
/// the vacuum one. O and Ne in 6-31G: a minimal basis has no
/// virtuals for Ne, so its density cannot polarize and the test would pass vacuously (measured: 2e-16).
#[test]
fn free_atom_volume_ignores_the_molecular_environment() {
    let ctx = ParallelContext::default();
    let bs = basis::bundled("6-31g").expect("6-31g");
    let op = Operator::coulomb();
    for z in [8usize, 10] {
        let vac = live_free_atom_volume(&ctx, z, &bs, op, &base()).expect("vacuum");
        let emb = live_free_atom_volume(&ctx, z, &bs, op, &embedded()).expect("embedded");
        assert_eq!(
            vac.to_bits(),
            emb.to_bits(),
            "Z={z}: free volume {vac} (vacuum) vs {emb} (molecule embedded)"
        );
    }
}

/// Negative control: the environment above is strong enough that an atom
/// really solved inside it has a measurably different volume, so the test
/// above cannot pass by the environment being too weak to matter. Uses the
/// free-atom SCF directly, with the environment applied.
#[test]
fn the_environment_would_change_the_volume_if_applied() {
    use ferric_core::mol::Molecule;
    use ferric_integrals::basis_bridge::PreparedBasis;
    use ferric_rpa::properties::atomic_effective_volumes_hirshfeld;
    use ferric_scf::rhf::solve_rhf;
    use ferric_scf::screening::SchwarzBounds;

    let ctx = ParallelContext::default();
    let bs = basis::bundled("6-31g").expect("6-31g");
    let op = Operator::coulomb();
    let mol = Molecule::parse_xyz("1\nNe\nNe 0 0 0\n", 0, 1).expect("Ne");
    let prep = PreparedBasis::new(&mol, &bs).expect("prep");
    let bounds = SchwarzBounds::compute(op, &prep).expect("bounds");
    let vol = |cfg: &RhfConfig| {
        let r = solve_rhf(&ctx, &mol, &prep, op, &bounds, cfg).expect("scf");
        assert!(r.converged);
        atomic_effective_volumes_hirshfeld(&mol, &bs, r.density_r(), None).expect("vol")[0]
    };
    let vac = vol(&base());
    let emb = vol(&embedded());
    let rel = (emb - vac).abs() / vac;
    println!("Ne/6-31G free volume: vacuum {vac:.10}, embedded {emb:.10}, rel {rel:.3e}");
    assert!(
        rel > 1e-6,
        "environment changed the volume by only {rel:.3e}"
    );
}

/// Catches: a molecular starting density (`dm0`, the molecule's basis
/// dimension) reaching the free-atom SCF, whose guess check then rejects it
/// and the volume is lost. Water/6-31G is 13 functions, O alone 9, Ne 9.
#[test]
fn free_atom_volume_ignores_the_molecular_starting_density() {
    let ctx = ParallelContext::default();
    let bs = basis::bundled("6-31g").expect("6-31g");
    let op = Operator::coulomb();
    let with_dm0 = base().with_init_guess_density(ndarray::Array2::eye(13));
    for z in [8usize, 10] {
        let vac = live_free_atom_volume(&ctx, z, &bs, op, &base()).expect("default guess");
        let dm0 = live_free_atom_volume(&ctx, z, &bs, op, &with_dm0)
            .unwrap_or_else(|e| panic!("Z={z}: free-atom SCF with a molecular dm0: {e}"));
        assert_eq!(vac.to_bits(), dm0.to_bits(), "Z={z}: {vac} vs {dm0}");
    }
}

/// Catches: the free atom solved without the basis set's ECP. Iodine in
/// def2-SVP has a 28-electron ECP; solved with all 53 electrons in the valence
/// basis a free-atom UHF panicked (occupied block past the basis dimension).
/// With the ECP applied it is the 25-electron valence atom, whose volume is a
/// finite positive number.
#[test]
fn free_atom_volume_of_an_ecp_atom_uses_the_ecp() {
    let ctx = ParallelContext::default();
    let bs = basis::bundled("def2-svp").expect("def2-svp");
    let v = live_free_atom_volume(&ctx, 53, &bs, Operator::coulomb(), &base()).expect("iodine");
    assert!(v.is_finite() && v > 0.0, "iodine free volume {v}");
}

/// The free atom of Hartree–Fock and of a hybrid without a semi-local parent is
/// the LDA atom, so no exchange setting of the run reaches it: Hartree–Fock, a
/// range-separated hybrid on fitted exchange and the same hybrid with exact
/// short-range exchange give one volume, bit for bit. PBE0 has the PBE atom.
#[test]
fn the_free_atom_follows_the_parent_functional() {
    let ctx = ParallelContext::default();
    let bs = basis::bundled("6-31g").expect("6-31g");
    let volume = |cfg: &RhfConfig| {
        live_free_atom_volume(&ctx, 8, &bs, Operator::coulomb(), cfg).expect("volume")
    };
    let fitted = base()
        .with_xc("HYB_GGA_XC_WB97X")
        .with_df_k_aux(ferric_scf::options::AuxBasis::default_jk());
    let mut link = fitted.clone();
    link.rsh_sr_exchange = ferric_scf::RshSrExchange::Link;
    let hf = volume(&base());
    for cfg in [&fitted, &link] {
        let v = volume(cfg);
        assert_eq!(v.to_bits(), hf.to_bits(), "{v} vs {hf}");
    }
    let own = volume(&pbe());
    assert!((own - hf).abs() > 1e-5 * hf, "PBE {own} vs LDA {hf}");
    let pbe0 = volume(&base().with_xc("PBE0"));
    assert_eq!(pbe0.to_bits(), own.to_bits(), "PBE0 {pbe0} vs PBE {own}");
}
