//! MWE: the open-shell per-frequency response loops must charge BOTH spins'
//! `b_ov` and per-frequency scratch, and BOTH live `naux²` buffers, in ONE
//! checked figure.
//!
//! # The defect (history)
//!
//! `pdep_polarizability_becke_dynamic`'s open-shell branch builds two complete
//! `RpaIntermediates` and keeps both resident through the frequency loop,
//! whose per-frequency scratch is a `(b_scaled_a, b_scaled_b)` pair plus
//! `eps_mat` and a second `naux²` plane (the `b_scaled·b_scaledᵀ` product added
//! into it, later the Cholesky factor). Its gate charged the larger spin's
//! single-channel estimate, and the second spin's terms
//! (`open_shell_dynamic_extra_bytes`) were checked ALONE against the budget,
//! never summed into the checked or debited total (R5, 2026-12-05). The
//! molecular open-shell path did the same with its second `naux²` plane.
//!
//! Both now go through `properties::frequency_response_plan`; these contracts
//! pin its arithmetic. Pure functions of the shapes: no SCF, no grid.

use ferric_rpa::properties::{
    frequency_response_plan, response_kernel_scratch_elems, ResponseShape,
    NOMINAL_FREQUENCY_WORKERS,
};

const NAUX: usize = 1000;
const NOV_A: usize = 20_000;
const NOV_B: usize = 15_000;
const F64_BYTES: usize = 8;
const AMPLE: usize = usize::MAX / 4;

fn shape(novs: &[usize], n_freq: usize) -> ResponseShape<'_> {
    ResponseShape {
        naux: NAUX,
        nov_per_spin: novs,
        extra_resident_elems: 0,
        prior_phase_bytes: 0,
        n_freq,
    }
}

/// CONTRACT 1: the per-frequency scratch matches the hand-derived formula,
/// both spins and both `naux²` planes.
#[test]
fn kernel_scratch_matches_the_hand_derived_formula() {
    let expected = NAUX * NOV_A + NAUX * NOV_B + 2 * NAUX * NAUX;
    assert_eq!(
        response_kernel_scratch_elems(NAUX, &[NOV_A, NOV_B]),
        expected
    );
    // Closed shell: one b_scaled, the same two naux² planes.
    assert_eq!(
        response_kernel_scratch_elems(NAUX, &[NOV_A]),
        NAUX * NOV_A + 2 * NAUX * NAUX
    );
}

/// CONTRACT 2: the whole open-shell charge is ONE figure: both spins'
/// resident intermediates (`b_ov` and `v_inv_sqrt` each) plus the admitted
/// number of per-frequency scratch sets. Dropping the second spin from either
/// the resident or the scratch term changes this number.
#[test]
fn open_shell_plan_is_one_summed_figure() {
    let n_freq = 20;
    let p = frequency_response_plan("open", AMPLE, shape(&[NOV_A, NOV_B], n_freq));
    assert_eq!(p.full_width, NOMINAL_FREQUENCY_WORKERS);
    assert_eq!(p.width, NOMINAL_FREQUENCY_WORKERS);
    let resident = NAUX * (NOV_A + NOV_B) + 2 * NAUX * NAUX;
    let scratch = NAUX * (NOV_A + NOV_B) + 2 * NAUX * NAUX;
    assert_eq!(
        p.plan.peak_bytes(),
        (resident + NOMINAL_FREQUENCY_WORKERS * scratch) * F64_BYTES,
        "{}",
        p.plan.report()
    );
}

/// CONTRACT 3: an empty spin channel (nocc_b = 0, `b_ov` is `(naux, 0)`)
/// charges no phantom `naux·nov` buffer, only its `v_inv_sqrt`.
#[test]
fn an_empty_spin_channel_charges_no_phantom_b_ov() {
    let p = frequency_response_plan("empty-b", AMPLE, shape(&[NOV_A, 0], 1));
    let resident = NAUX * NOV_A + 2 * NAUX * NAUX;
    let scratch = NAUX * NOV_A + 2 * NAUX * NAUX;
    assert_eq!(p.plan.peak_bytes(), (resident + scratch) * F64_BYTES);
}
