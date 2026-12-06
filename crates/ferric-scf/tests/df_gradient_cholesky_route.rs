//! The DF-K gradient's full-rank Cholesky route (`dfg:metric-gemms`: Γ solves
//! V Γ = L with the Cholesky factor of V, and H_K = −Σ α Γ Γᵀ, taken when no
//! metric mode is dropped) gives the
//! gradient of the eigenbasis route it replaces (Γ = U Λ⁻¹ Uᵀ L,
//! H_K = U (F ∘ Ỹ) Uᵀ), which is kept for metrics that drop a mode.
//!
//! Exactness: with every mode kept the two are the same matrices in exact
//! arithmetic; they differ by the rounding of the Cholesky solve versus the
//! `eigh` route. Bar: 1e-10 Ha/Bohr, the brief's bar for this change.
//! MEASURED 2026-12-06 (solve): 9.4e-15 closed, 6.3e-15 open. The first
//! version multiplied by an explicit `V⁻¹` and differed by ~κ(V) ε max|g|,
//! which passed this bar but made the own-gradient FD Hessians of
//! `df_hessian_uhf.rs` miss by 5e-8; that file's
//! `dfk_gradient_cholesky_route_is_smooth_enough_for_the_fd_*` tests hold the
//! tight bar (1.3e-12 Ha/Bohr) derived from the FD step.
//!
//! The densities are synthetic PSD matrices `C Cᵀ` with fixed pseudo-random
//! `C` (no SCF needed: the identity holds for any channel densities), in the
//! closed-shell form (one channel, α = −¼ of the total) and the open-shell
//! form (two spin channels, α = −½, J on the total).
//!
//! Reachability: the route counter proves the Cholesky route ran in the
//! default pass and did not in the forced-eigenbasis pass.
//!
//! The octane case of the brief is the real RI-MP2 gradient
//! (`ferric-mp2/tests/rimp2_gradient_rijk_cholesky_route.rs`): a synthetic
//! octane density of this file's kind gives |g| ~ 18 Ha/Bohr, a hundred times
//! a physical gradient, and the explicit-inverse version differed there by
//! 2.5e-9 (1.4e-10 relative, κ(V) ε).
//!
//! Mutations seen to fail (2026-12-05):
//! - `h2[(k, l)] -= s[(k, l)]` → `+=`: every case fails (O(1e-2)).
//! - `syrk_lower_accumulate(*alpha, ..)` → `(1.0, ..)`: every case fails.

use ferric_core::mol::Molecule;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::df_gradient::{
    df_jk_gradient, dfg_cholesky_routes_for_test, with_dfg_eigen_route_for_test, DfKChannel,
};
use ndarray::Array2;

const AUX: &str = "def2-universal-jkfit";

/// A deterministic PSD density `C Cᵀ`, `C` (nao, rank) from a fixed LCG.
fn psd_density(nao: usize, rank: usize, seed: u64) -> Array2<f64> {
    let mut x = seed;
    let mut next = || {
        x = x
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((x >> 11) as f64 / (1u64 << 53) as f64) - 0.5
    };
    let c = Array2::from_shape_fn((nao, rank), |_| 0.3 * next());
    c.dot(&c.t())
}

fn max_abs_diff(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    a.iter()
        .zip(b.iter())
        .fold(0.0f64, |m, (x, y)| m.max((x - y).abs()))
}

/// Both routes on `mol` in `basis`; returns `max |Δg|` and `max |g|`.
fn both_routes(mol: &Molecule, basis: &str, open_shell: bool) -> (f64, f64) {
    let obs = PreparedBasis::new(mol, &ferric_core::basis::bundled(basis).unwrap()).unwrap();
    let dfbs = PreparedBasis::new(mol, &ferric_core::basis::bundled(AUX).unwrap()).unwrap();
    let nao = obs.nbasis();
    let nocc = (mol.nelec() / 2) as usize;
    let da = psd_density(nao, nocc, 7);
    let db = psd_density(nao, nocc.saturating_sub(1).max(1), 11);
    let total = if open_shell { &da + &db } else { 2.0 * &da };
    let closed = 2.0 * &da;
    let channels: Vec<DfKChannel<'_>> = if open_shell {
        vec![
            DfKChannel {
                density: &da,
                alpha: -0.5,
            },
            DfKChannel {
                density: &db,
                alpha: -0.5,
            },
        ]
    } else {
        vec![DfKChannel {
            density: &closed,
            alpha: -0.25,
        }]
    };
    let run = || {
        df_jk_gradient(
            mol.atoms.len(),
            &obs,
            &dfbs,
            Operator::coulomb(),
            Some(&total),
            &channels,
            4 << 30,
        )
        .unwrap()
    };
    let before = dfg_cholesky_routes_for_test();
    let chol = run();
    assert_eq!(
        dfg_cholesky_routes_for_test(),
        before + 1,
        "the default pass must take the Cholesky route (no mode dropped)"
    );
    let eig = with_dfg_eigen_route_for_test(run);
    assert_eq!(
        dfg_cholesky_routes_for_test(),
        before + 1,
        "the forced pass must take the eigenbasis route"
    );
    let gmax = eig.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    (max_abs_diff(&chol, &eig), gmax)
}

fn check(name: &str, mol: &Molecule, basis: &str, open_shell: bool) {
    let (d, gmax) = both_routes(mol, basis, open_shell);
    eprintln!("{name}: max |g_chol − g_eigen| = {d:.2e} Ha/Bohr (max |g| {gmax:.2e})");
    assert!(d < 1e-10, "{name}: routes differ by {d:.3e} Ha/Bohr");
}

#[test]
fn cholesky_route_matches_eigen_route_water_closed_shell() {
    let mol = ferric_testkit::molecules::water_xyz();
    check("water/cc-pVDZ closed", &mol, "cc-pvdz", false);
}

#[test]
fn cholesky_route_matches_eigen_route_water_open_shell_channels() {
    let mol = ferric_testkit::molecules::water_xyz();
    check("water/cc-pVDZ open", &mol, "cc-pvdz", true);
}
