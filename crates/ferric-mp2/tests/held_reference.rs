//! MP2 and MP3 on a reference held away from the lowest orbitals by maximum
//! overlap, and on a smeared one.
//!
//! The expected energies come from a dense spin-orbital sum over orbitals the
//! test makes itself from the SCF's density and Fock matrices: the occupied
//! space is the range of the density, and each block diagonalizes the Fock
//! matrix. Neither the order nor the energies of the returned orbitals enter,
//! so a method that correlates another determinant than the one the SCF
//! converged disagrees.

#[path = "common/held_states.rs"]
mod held_states;
#[path = "common/spin_orbital_mp3.rs"]
mod spin_orbital;

use ferric_core::linalg::{eigh_dc, symmetric_sqrt, Uplo};
use ferric_integrals::{oneelectron::overlap, operator::Operator};
use ferric_mp2::canonical::canonical_mp2;
use ferric_mp2::laplace::laplace_ri_mp2;
use ferric_mp2::mp3::mp3_energy;
use ferric_mp2::rimp2::{ri_mp2, RiMp2Config};
use ferric_mp2::u_mp3::UMp3SpinReference;
use ferric_mp2::u_rimp2::u_ri_mp2;
use held_states::{co_held_closed_shell, refusal, water_core_hole, water_smeared, Held};
use ndarray::{concatenate, s, Array2, Axis};
use ndarray_linalg::Inverse;
use spin_orbital::{ri_ao_eri, spin_orbital_mp3};

/// Orbitals (occupied first) and energies of the determinant with density `d`
/// and Fock matrix `f`, from nothing but those and the overlap `s_ao`.
fn orbitals_of_density(
    s_ao: &Array2<f64>,
    d: &Array2<f64>,
    f: &Array2<f64>,
    nocc: usize,
) -> (Array2<f64>, Vec<f64>) {
    let half = symmetric_sqrt(s_ao).unwrap();
    let back = half.inv().unwrap();
    // Eigenvalues 0 (virtual) then 1 (occupied).
    let (n, u) = eigh_dc(&half.dot(d).dot(&half), Uplo::Lower).unwrap();
    let nvir = n.len() - nocc;
    assert!(
        n[..nvir].iter().all(|x| x.abs() < 1e-6)
            && n[nvir..].iter().all(|x| (x - 1.0).abs() < 1e-6),
        "not the density of a determinant: {n:?}"
    );
    let c = back.dot(&u);
    let block = |columns: std::ops::Range<usize>| {
        let b = c.slice(s![.., columns]);
        let (e, v) = eigh_dc(&b.t().dot(f).dot(&b), Uplo::Lower).unwrap();
        (b.dot(&v), e)
    };
    let ((co, mut e), (cv, ev)) = (block(nvir..n.len()), block(0..nvir));
    e.extend(ev);
    (concatenate![Axis(1), co, cv], e)
}

/// `(e_mp2, e_mp3)` of the state's determinant from the dense sum.
fn expected(h: &Held, nocc: [usize; 2]) -> (f64, f64) {
    let s_ao = overlap(&h.obs);
    let scf = &h.scf;
    let d_b = scf.density_beta.as_ref().unwrap_or(&scf.density_alpha);
    let f_b = scf.fock_beta.as_ref().unwrap_or(&scf.fock_alpha);
    let a = orbitals_of_density(&s_ao, &scf.density_alpha, &scf.fock_alpha, nocc[0]);
    let b = orbitals_of_density(&s_ao, d_b, f_b, nocc[1]);
    // The states are not aufbau, so these tests check something.
    assert!(
        b.1[nocc[1] - 1] > b.1[nocc[1]],
        "the state is aufbau: {:?}",
        b.1
    );
    let ao = ri_ao_eri(&h.obs, &h.aux, Operator::coulomb());
    let spins = [
        UMp3SpinReference {
            mos: &a.0,
            eps: &a.1,
            nocc: nocc[0],
        },
        UMp3SpinReference {
            mos: &b.0,
            eps: &b.1,
            nocc: nocc[1],
        },
    ];
    spin_orbital_mp3(&ao, h.obs.nbasis(), spins, 0)
}

fn close(what: &str, got: f64, want: f64) {
    println!("{what}: {got:.12} against {want:.12}");
    assert!(
        (got - want).abs() < 1e-6 * want.abs().max(1.0),
        "{what}: {got:.12} but the held determinant gives {want:.12}"
    );
}

fn no_core() -> RiMp2Config {
    RiMp2Config {
        frozen_core: 0,
        ..Default::default()
    }
}

/// Open shell: the O 1s hole. The energy is that of the core-ionized
/// determinant, not of the one that fills the first beta orbitals by energy.
#[test]
fn open_shell_mp2_correlates_the_core_hole_state() {
    let h = water_core_hole();
    let (want, _) = expected(&h, [5, 4]);
    let op = Operator::coulomb();
    let got = u_ri_mp2(&h.mol, &h.obs, &h.aux, op, &h.scf, &no_core()).unwrap();
    close("U-RI-MP2, core hole", got.components.e_total, want);
}

/// A frozen core would freeze a valence orbital in the spin with the hole.
#[test]
fn a_frozen_core_with_a_hole_in_it_is_refused() {
    let h = water_core_hole();
    let cfg = RiMp2Config {
        frozen_core: 1,
        ..Default::default()
    };
    let op = Operator::coulomb();
    let why = refusal(
        "U-RI-MP2 with a frozen core",
        u_ri_mp2(&h.mol, &h.obs, &h.aux, op, &h.scf, &cfg),
    );
    assert!(why.contains("Set frozen_core = 0"), "{why}");
}

/// Closed shell: MP2 and MP3 of the state maximum overlap held, and the
/// Laplace transform, which has no value there.
#[test]
fn closed_shell_mp2_and_mp3_correlate_the_held_state() {
    let h = co_held_closed_shell();
    let (e2, e3) = expected(&h, [7, 7]);
    let op = Operator::coulomb();
    let got = ri_mp2(&h.mol, &h.obs, &h.aux, op, &h.scf, &no_core()).unwrap();
    close("RI-MP2, held CO", got.mp2_corr, e2);
    let mp3 = mp3_energy(&h.mol, &h.obs, &h.aux, op, &h.scf, 0, None).unwrap();
    close("MP3 third order, held CO", mp3.e_mp3, e3);
    let why = refusal(
        "Laplace MP2",
        laplace_ri_mp2(&h.mol, &h.obs, &h.aux, op, &h.scf, 8, 0, None),
    );
    assert!(why.contains("not gapped"), "{why}");
}

/// Fractional occupations have no determinant to correlate.
#[test]
fn a_smeared_reference_is_refused() {
    let h = water_smeared();
    let op = Operator::coulomb();
    let ri = ri_mp2(&h.mol, &h.obs, &h.aux, op, &h.scf, &no_core());
    let canonical = canonical_mp2(&h.mol, &h.obs, op, &h.scf, 0);
    for why in [refusal("RI-MP2", ri), refusal("canonical MP2", canonical)] {
        assert!(why.contains("without Fermi smearing"), "{why}");
    }
}
