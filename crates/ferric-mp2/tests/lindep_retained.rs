//! Every MP2-family result on a basis with a duplicated shell equals the one
//! on the basis without it.
//!
//! cc-pVDZ water and NH2 with the diffuse hydrogen shell entered twice: the
//! SCF drops the copies and pads the MO matrix with zero columns. The spanned
//! space is unchanged (`lindep_common`).

#[path = "../../ferric-scf/tests/lindep_common/mod.rs"]
mod lindep_common;

use ferric_core::orbitals::retained_mo_count;
use ferric_core::parallel::ParallelContext;
use ferric_mo::intermediates::compute_rpa_intermediates;
use ferric_mp2::cpks_polar::{
    analytic_alpha_relaxed, dynamic_cphf_alpha_iw, mp2_polarizability_analytic_hf,
};
use ferric_mp2::ff_polar::{mp2_polarizability_static, DensityMode};
use ferric_mp2::gradient::rimp2_gradient_analytical;
use ferric_mp2::laplace::{
    laplace_lmp2, laplace_ri_mp2, laplace_sos_mp2_with_basis, SosFormulation, SosMp2Config,
};
use ferric_mp2::lmp2_amplitude::{amplitude_lmp2, AmplitudeLmp2Config};
use ferric_mp2::oo_rimp2::{oo_ri_mp2, OoRiMp2Config};
use ferric_mp2::oo_rimp2_gradient::oo_ri_mp2_gradient;
use ferric_mp2::opmp3_reference::opmp3_reference;
use ferric_mp2::rimp2::{ri_mp2, RiMp2Config};
use ferric_mp2::u_oo_rimp2::{u_oo_ri_mp2, UOoRiMp2Config};
use ferric_mp2::u_rimp2::u_ri_mp2;
use ferric_mp2::u_rimp2_gradient::u_rimp2_gradient_analytical;
use ferric_testkit::compare::max_abs_diff;
use ferric_testkit::lindep::{nh2, water};
use lindep_common::{op, pair, same, tight, Case};
use ndarray::Array2;

fn same_matrix(what: &str, cases: &[Case; 2], tol: f64, f: impl Fn(&Case) -> Array2<f64>) {
    let d = max_abs_diff(&f(&cases[0]), &f(&cases[1]));
    assert!(d < tol, "{what}: max deviation {d:.3e}");
}

fn tensor(t: [[f64; 3]; 3]) -> Array2<f64> {
    Array2::from_shape_fn((3, 3), |(i, j)| t[i][j])
}

/// The Laplace range is set by the largest virtual energy, 1e6 with padding.
#[test]
fn laplace_mp2_on_every_route() {
    let c = pair(&water());
    let e_mp2 = same("RI-MP2", &c, 1e-9, |c| {
        ri_mp2(
            &c.mol,
            &c.obs,
            &c.dfbs,
            op(),
            &c.scf,
            &RiMp2Config::default(),
        )
        .unwrap()
        .mp2_corr
    });
    let mo = same("Laplace, MO route", &c, 1e-8, |c| {
        laplace_ri_mp2(&c.mol, &c.obs, &c.dfbs, op(), &c.scf, 7, 0, None)
            .unwrap()
            .mp2_corr
    });
    assert!((mo - e_mp2).abs() < 1e-4, "{mo} vs {e_mp2}");
    let _ = same("Laplace, AO route", &c, 1e-8, |c| {
        laplace_lmp2(&c.mol, &c.obs, &c.dfbs, op(), &c.scf, 7, 0, 1e3)
            .unwrap()
            .mp2_corr
    });
    for form in [
        SosFormulation::Mo,
        SosFormulation::Ao,
        SosFormulation::Local(1e3),
    ] {
        let what = format!("SOS {form:?}");
        let _ = same(&what, &c, 1e-7, |c| {
            laplace_sos_mp2_with_basis(
                &c.mol,
                &c.obs,
                &c.bs,
                &c.dfbs,
                op(),
                &c.scf,
                &SosMp2Config::default(),
                form,
            )
            .unwrap()
            .e_os
        });
    }
}

/// Shapes, hence charges, are those of the retained orbitals.
#[test]
fn intermediates_have_the_retained_virtual_count() {
    let c = pair(&water());
    for case in &c {
        let i = compute_rpa_intermediates(
            &case.obs,
            &case.dfbs,
            op(),
            &case.scf,
            &case.scf.orbital_spaces(&case.mol, 0).unwrap(),
            None,
        )
        .unwrap();
        assert_eq!((i.nocc, i.nvir), (5, 19));
        assert_eq!(i.b_ov.dim(), (case.dfbs.nbasis(), 5 * 19));
    }
}

/// VV-HV at eps = 0 spans the canonical virtuals, so it is RI-MP2.
#[test]
fn local_mp2_at_zero_threshold_is_ri_mp2() {
    let c = pair(&water());
    let cfg = AmplitudeLmp2Config {
        eps: 0.0,
        compute_reference: true,
        ..Default::default()
    };
    let _ = same("LMP2(eps = 0)", &c, 1e-8, |c| {
        let r = amplitude_lmp2(&c.mol, &c.obs, &c.bs, &c.dfbs, op(), &c.scf, &cfg).unwrap();
        assert_eq!(r.n_valence_virt + r.n_hard_virt, 19);
        assert!((r.e_corr - r.e_corr_canonical_ri).abs() < 1e-8);
        r.e_corr
    });
}

#[test]
fn rimp2_and_oo_rimp2_gradients() {
    let c = pair(&water());
    same_matrix("RI-MP2 gradient", &c, 1e-7, |c| {
        rimp2_gradient_analytical(
            &c.mol,
            &c.obs,
            &c.dfbs,
            op(),
            &c.bounds,
            &c.scf,
            &RiMp2Config::default(),
            None,
        )
        .unwrap()
    });
    let cfg = OoRiMp2Config {
        grad_conv: 1e-6,
        max_iter: 200,
        ..Default::default()
    };
    same_matrix("OO-RI-MP2 gradient", &c, 1e-5, |c| {
        let r = oo_ri_mp2(&c.mol, &c.obs, &c.dfbs, op(), &c.bounds, &c.scf, &cfg, None).unwrap();
        assert!(r.converged);
        oo_ri_mp2_gradient(&c.mol, &c.obs, &c.dfbs, op(), &c.bounds, &r, 0, None).unwrap()
    });
}

#[test]
fn open_shell_mp2_gradient_and_orbital_optimization() {
    let c = pair(&nh2());
    let _ = same("U-RI-MP2", &c, 1e-9, |c| {
        u_ri_mp2(
            &c.mol,
            &c.obs,
            &c.dfbs,
            op(),
            &c.scf,
            &RiMp2Config::default(),
        )
        .unwrap()
        .mp2_corr
    });
    same_matrix("U-RI-MP2 gradient", &c, 1e-7, |c| {
        u_rimp2_gradient_analytical(
            &c.mol,
            &c.obs,
            &c.dfbs,
            op(),
            &c.bounds,
            &c.scf,
            &RiMp2Config::default(),
            None,
        )
        .unwrap()
    });
    let cfg = UOoRiMp2Config {
        grad_conv: 1e-6,
        max_iter: 200,
        ..Default::default()
    };
    let _ = same("U-OO-RI-MP2", &c, 1e-7, |c| {
        let r = u_oo_ri_mp2(&c.mol, &c.obs, &c.dfbs, op(), &c.bounds, &c.scf, &cfg, None).unwrap();
        assert!(r.converged);
        // The result keeps the SCF's convention: padding trails.
        assert_eq!(r.mos_alpha.ncols(), c.obs.nbasis());
        assert_eq!(retained_mo_count(&r.mos_alpha).unwrap(), 24);
        assert_eq!(retained_mo_count(&r.mos_beta).unwrap(), 24);
        r.total_energy
    });
}

#[test]
fn polarizabilities() {
    let c = pair(&water());
    let ctx = ParallelContext::default();
    let mp2 = RiMp2Config::default();
    same_matrix("CPHF", &c, 1e-5, |c| {
        tensor(
            mp2_polarizability_analytic_hf(&ctx, &c.mol, &c.obs, &op(), &c.bounds, &c.scf)
                .unwrap()
                .tensor,
        )
    });
    same_matrix("dynamic CPHF", &c, 1e-5, |c| {
        tensor(dynamic_cphf_alpha_iw(&ctx, &c.mol, &c.obs, &c.dfbs, op(), &c.scf, 0.5).unwrap())
    });
    same_matrix("relaxed MP2", &c, 1e-4, |c| {
        tensor(
            analytic_alpha_relaxed(&ctx, &c.mol, &c.obs, &c.dfbs, op(), &c.bounds, &c.scf, &mp2)
                .unwrap()
                .tensor,
        )
    });
    for mode in [DensityMode::Relaxed, DensityMode::Unrelaxed] {
        same_matrix("finite-field MP2", &c, 1e-3, |c| {
            tensor(
                mp2_polarizability_static(
                    &ctx,
                    &c.mol,
                    &c.obs,
                    &c.dfbs,
                    op(),
                    &c.bounds,
                    &tight(),
                    &mp2,
                    1e-3,
                    mode,
                )
                .unwrap()
                .tensor,
            )
        });
    }
}

/// The reference re-diagonalizes the virtual Fock block, where a zero column
/// came back as a virtual at 0 Ha.
#[test]
fn opmp3_reference_has_no_padded_orbital() {
    let ctx = ParallelContext::default();
    for mol in [water(), nh2()] {
        let [p, d] = pair(&mol)
            .map(|c| opmp3_reference(&ctx, &c.mol, &c.obs, &c.bounds, 1e-12, &c.scf).unwrap());
        for (a, b) in p.spins.iter().zip(&d.spins) {
            assert_eq!(b.mos.ncols(), 24);
            assert_eq!(b.eps.len(), 24);
            for (x, y) in a.eps.iter().zip(&b.eps) {
                assert!((x - y).abs() < 1e-6, "{x} vs {y}");
            }
        }
    }
}
