//! Anchors of strict ADC(3) singlets (`ferric_cc::adc3`).
//!
//! # What is checked
//!
//! PySCF's restricted EE-ADC(3) (`pyscf.adc`, method "adc(3)") on
//! like-for-like integrals: exact-integral RHF, then every correlation block
//! from one DF factorization with ferric's bundled auxiliary basis, handed to
//! PySCF's in-core RADC (`scripts/validation/gen_adc3.py`, stored in
//! `testdata/reference/validation/adc3/<system>_<basis>.json`). At 6-31G
//! PySCF's whole ADC(3) matrix is diagonalized densely there, so its lowest
//! roots carry no root-selection doubt. Compared:
//!
//! 1. the DF-MP2 energy of the first-order amplitudes;
//! 2. the third-order singles block `M11` less its zeroth order
//!    `diag(ε_a − ε_i)` (each code's own orbital energies): trace and
//!    Frobenius norm, which take in every one of the 470 generated `M11`
//!    terms, the second-order amplitudes and the integral layouts they read;
//!    and that `M11` is symmetric (PySCF's is, to 7e-16);
//! 3. the lowest five singlet excitation energies, which add the generated
//!    `M12`, `M21`, `M22` products and the non-symmetric Davidson.
//!
//! Water, all electrons correlated, cc-pVDZ-RI: 6-31G (dimension 1640; the
//! reference roots are PySCF's whole matrix diagonalized densely) runs with
//! every test; cc-pVDZ (9120; PySCF's Davidson, lowest five of ten) is the
//! validation tier in `validation_adc3.rs` (about 1.5 s in a release build).
//!
//! H4 (two H2 on a line) / 6-31G, forty roots: PySCF's matrix acts on every
//! `y_ijab` and so has eigenvalues with `y_ijab = −y_jiba`, which are not singlet
//! excitations. The lowest, 1.8547 Ha, lies among these forty roots. The
//! reference is PySCF's matrix restricted to `y_ijab = y_jiba`; the solver
//! must return that list, the same one the whole packed matrix gives, and not
//! the nonsinglet eigenvalue. A solver on unpacked vectors converges to a list
//! that is off by 4e-2 (measured in the Python prototype).
//!
//! # Bars and measured values
//!
//! * E_RHF 1e-9 and E_MP2 1e-10: two RHF solvers on the same exact
//!   integrals, the same DF factorization.
//! * `M11` less its zeroth order: 1e-9 on the trace and the norm. Measured
//!   1.3e-10 / 2.2e-11 (6-31G) and 9.5e-11 / 1.3e-11 (cc-pVDZ). The zeroth
//!   order is taken out because the two codes' orbital energies differ by up
//!   to 2.9e-10, which the 40 to 95 diagonal elements add up (the whole
//!   trace differs by 3e-9).
//! * Symmetry of `M11`: 1e-12. Measured 3e-16 and 1.2e-15.
//! * ω: 1e-7 Ha. Ferric's Davidson stops at a residual of 1e-8 and the
//!   problem is non-symmetric, so the eigenvalue error is first order in it.
//!   Measured ≤ 1.6e-10 (6-31G) and ≤ 9.7e-10 (cc-pVDZ).
//!
//! # Mutations (run by hand, 6-31G)
//!
//! * Flip the sign of one generated third-order `M11` term
//!   (`A,IiDa,LiAa->IDLA` over `ε_v`, `t2_1`, `t2_2`): `M11` is asymmetric by
//!   5.3e-4.
//! * Build `vvvv` as chemist `(ab|cd)` instead of `<ab|cd>`: the
//!   correlation trace is off by 0.96 and every root by about 3e-2 Ha; the
//!   MP2 energy still passes (it reads no `vvvv`).

mod adc3_common;

#[test]
fn pyscf_adc3_water_631g() {
    adc3_common::run("h2o", "6-31g");
}

#[test]
fn only_singlets_are_returned_h4_631g() {
    adc3_common::run("h4_pairs", "6-31g");
}
