//! VALIDATION tier: strict ADC(3) singlets (`ferric_cc::adc3`) against
//! PySCF's restricted EE-ADC(3) on like-for-like DF integrals, water /
//! cc-pVDZ (cc-pVDZ-RI, dimension 9120).
//!
//! ```text
//! cargo nextest run -p ferric-cc --test validation_adc3 \
//!     --run-ignored only -E 'binary(/^validation_/)'
//! ```
//!
//! The comparisons, bars, measured values and mutations are the 6-31G
//! anchor's, documented in `adc3_anchors.rs`; the reference is
//! `testdata/reference/validation/adc3/h2o_cc-pvdz.json` from
//! `scripts/validation/gen_adc3.py`, whose roots are PySCF's Davidson (the
//! lowest five of ten), not a dense diagonalization.

mod adc3_common;

#[test]
#[ignore = "validation: ADC(3), dimension 9120"]
fn validation_adc3_water_ccpvdz() {
    adc3_common::run("h2o", "cc-pvdz");
}
