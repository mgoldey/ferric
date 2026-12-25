//! Spin-unrestricted GW self-energy: U-G0W0, U-evGW₀, U-evGW.
//!
//! W is built from the spin-summed dielectric (ε̃ = I + Π_α + Π_β) via
//! `run_u_pdep_rpa`, so the PDEP eigenpotentials V_α and frequency-dependent
//! eigenvalues λ_α(iω) are spin-independent.
//!
//! Per-spin Σ_c is then:
//!
//!   Σ_c,σ(m, z) = − (1/π) Σ_{n in σ} Σ_α  M_σ²_{mn,α}
//!                   ∫₀^∞ dω' w_α(iω')
//!                    ·  (z − ε_{n,σ}) / ((z − ε_{n,σ})² + ω'²)
//!
//! where M_σ_α^{mn} = Σ_P V_α^P B̃_σ^P_{mn} (per-spin projection of B̃ onto
//! the shared eigenpotentials), and w_α(iω) = 1/λ_α(iω) − 1.
//!
//! KS reference (UKS): the per-spin QP equation carries the static shift
//! Δ_σp = Σ_x,σp − v_xc,σp INSIDE the root search,
//!
//!   ω − ε_σp − Δ_σp − Re Σ_c,σp(ω) = 0,
//!
//! exactly as the closed-shell `sigma::run_g0w0(.., Some(vxc))` does. Δ is a
//! property of the starting orbitals: computed once per state by
//! `static_shifts` and held fixed across the U-evGW₀/U-evGW outer loops. With
//! `vxc_diag = None` (UHF/ROHF reference) every Δ is exactly `0.0` (Σ_x is
//! already in ε_mf for an HF reference).

use crate::cohsex::{projection, sigma_x_diag};
use crate::contour::{ContourChannel, ContourScreen, RealFreqScreening, ScreeningChannel};
use crate::mo_b::MoB;
use crate::sigma::{
    fermi_level, screened_elements_timed, solve_qp_for_mo_with, solve_qp_from_screened,
    warn_if_unconverged, worker_extra_bytes, ProductQuadrature, QpLevel, ScreenedCache,
};
use crate::w_pdep;
use crate::{GwConfig, UGwResult};
use ferric_core::FerricError;
use ferric_rpa::{DielectricNodes, PdepRpaResult};
use ndarray::Array1;

/// The contour screen of a U-GW sweep (`None` under Padé): the spin-summed
/// real-frequency screening of the two projections, with W's χ₀ energies
/// `eps_w_a`/`eps_w_b` (active blocks).
fn u_screen<'a>(
    gw_cfg: &GwConfig,
    (m_proj_a, mo_b_a, eps_w_a): (&'a ndarray::Array3<f64>, &MoB, &'a [f64]),
    (m_proj_b, mo_b_b, eps_w_b): (&'a ndarray::Array3<f64>, &MoB, &'a [f64]),
    inv_diel_freq: &dyn DielectricNodes,
    (quad_freqs, quad_weights): (&[f64], &[f64]),
) -> Result<Option<ContourScreen<'a>>, FerricError> {
    ContourScreen::for_config(
        gw_cfg,
        || {
            Ok(RealFreqScreening::unrestricted(
                ScreeningChannel::of(m_proj_a, mo_b_a, eps_w_a)?,
                ScreeningChannel::of(m_proj_b, mo_b_b, eps_w_b)?,
            ))
        },
        inv_diel_freq,
        quad_freqs,
        quad_weights,
    )
}

/// Per-state static shifts Σ_x − v_xc for one spin channel, aligned with
/// `mo_indices` (absolute MO indices). `vxc_diag` is absolute-MO-indexed;
/// `sigma_x_all` is active-MO-indexed (offset `first_act`). `None` (HF
/// reference) ⇒ every shift is exactly `0.0`, i.e. the HF path solves the
/// unshifted QP equation.
pub(crate) fn static_shifts(
    mo_indices: &[usize],
    mo_b: &MoB,
    sigma_x_all: &Array1<f64>,
    vxc_diag: Option<&Array1<f64>>,
) -> Result<Vec<f64>, FerricError> {
    mo_indices
        .iter()
        .map(|&mo_abs| match vxc_diag {
            Some(v) => Ok(sigma_x_all[mo_b.row_of(mo_abs - mo_b.first_act)?] - v[mo_abs]),
            None => Ok(0.0),
        })
        .collect()
}

/// Run U-G0W0 given pre-built per-spin MoB and a shared U-PDEP-RPA result.
/// `vxc_diag`: per-spin absolute-MO-indexed v_xc diagonals for a KS
/// reference (Σ_x − v_xc then enters the QP equation — see the module doc);
/// `None` ⇒ HF reference, no shift.
pub fn run_u_g0w0(
    mo_b_a: &MoB,
    mo_b_b: &MoB,
    pdep: PdepRpaResult,
    qp_range: std::ops::Range<usize>,
    gw_cfg: &GwConfig,
    v_dressed: &ndarray::Array2<f64>,
    vxc_diag: Option<(&Array1<f64>, &Array1<f64>)>,
) -> Result<UGwResult, FerricError> {
    let m_modes = v_dressed.ncols();
    if pdep.eigenvalues_freq.ncols() != m_modes {
        return Err(FerricError::General(
            "pdep eigenvalues_freq mode count does not match dressed eigenpotentials".into(),
        ));
    }
    // Spin-summed pre-flight: both projections are live together below, but
    // each projection gates only against the whole budget alone.
    crate::cohsex::guard_m_proj_both_mob(v_dressed, mo_b_a, mo_b_b, gw_cfg.memory_budget_bytes)?;
    let m_proj_a = projection(mo_b_a, v_dressed, gw_cfg.memory_budget_bytes)?;
    let m_proj_b = projection(mo_b_b, v_dressed, gw_cfg.memory_budget_bytes)?;
    let sigma_x_a_all = sigma_x_diag(mo_b_a)?;
    let sigma_x_b_all = sigma_x_diag(mo_b_b)?;
    let inv_diel_freq = pdep.inv_dielectric_freq.as_ref().ok_or_else(|| {
        FerricError::General(
            "PDEP result missing inv_dielectric_freq (GW requires the dense χ₀ path)".into(),
        )
    })?;
    let quad_freqs = pdep.quad_freqs.clone();
    let quad_weights = pdep.quad_weights.clone();
    // Product integration of the W frequency integral (see
    // `sigma::sigma_c_at_z_product`); `None` for a non-Gauss–Legendre rule,
    // which then keeps the plain quadrature.
    let product = ProductQuadrature::from_scaled_gauss_legendre(&quad_freqs, &quad_weights);
    let screen = u_screen(
        gw_cfg,
        (&m_proj_a, mo_b_a, &mo_b_a.eps_act),
        (&m_proj_b, mo_b_b, &mo_b_b.eps_act),
        inv_diel_freq,
        (&quad_freqs, &quad_weights),
    )?;

    let (eps_qp_a, eps_mf_a, sx_a, sc_a, z_a, conv_a) = qp_per_spin_g0w0(
        mo_b_a,
        &m_proj_a,
        &sigma_x_a_all,
        inv_diel_freq,
        &quad_weights,
        &quad_freqs,
        &qp_range,
        gw_cfg,
        vxc_diag.map(|(a, _)| a),
        product.as_ref(),
        screen.as_ref().map(|s| s.channel(0)),
    )?;
    let (eps_qp_b, eps_mf_b, sx_b, sc_b, z_b, conv_b) = qp_per_spin_g0w0(
        mo_b_b,
        &m_proj_b,
        &sigma_x_b_all,
        inv_diel_freq,
        &quad_weights,
        &quad_freqs,
        &qp_range,
        gw_cfg,
        vxc_diag.map(|(_, b)| b),
        product.as_ref(),
        screen.as_ref().map(|s| s.channel(1)),
    )?;
    let mo_indices: Vec<usize> = qp_range.collect();
    warn_if_unconverged("U-G0W0 (alpha)", &mo_indices, &conv_a);
    warn_if_unconverged("U-G0W0 (beta)", &mo_indices, &conv_b);

    Ok(UGwResult {
        mo_indices,
        eps_mf_a,
        eps_qp_a,
        sigma_x_a: sx_a,
        sigma_c_a: sc_a,
        z_factor_a: z_a,
        eps_mf_b,
        eps_qp_b,
        sigma_x_b: sx_b,
        sigma_c_b: sc_b,
        z_factor_b: z_b,
        qp_converged_a: conv_a,
        qp_converged_b: conv_b,
        n_ev_iter: 0,
        outer_converged: true,
        pdep,
    })
}

/// Helper: per-spin G0W0 QP loop. `vxc_diag` is this spin's absolute-MO-
/// indexed v_xc diagonal (KS reference) or `None` (HF reference).
#[allow(clippy::type_complexity)]
#[allow(clippy::too_many_arguments)]
fn qp_per_spin_g0w0(
    mo_b: &MoB,
    m_proj: &ndarray::Array3<f64>,
    sigma_x_all: &Array1<f64>,
    inv_diel_freq: &dyn DielectricNodes,
    quad_weights: &[f64],
    quad_freqs: &[f64],
    qp_range: &std::ops::Range<usize>,
    gw_cfg: &GwConfig,
    vxc_diag: Option<&Array1<f64>>,
    product: Option<&ProductQuadrature>,
    contour: Option<ContourChannel<'_, '_>>,
) -> Result<
    (
        Array1<f64>,
        Array1<f64>,
        Array1<f64>,
        Array1<f64>,
        Array1<f64>,
        Vec<bool>,
    ),
    FerricError,
> {
    let first_act = mo_b.first_act;
    let ef = fermi_level(&mo_b.eps_act, mo_b.n_occ_act);
    let mo_indices: Vec<usize> = qp_range.clone().collect();
    let mut eps_qp = Array1::<f64>::zeros(mo_indices.len());
    let mut eps_mf = Array1::<f64>::zeros(mo_indices.len());
    let mut sx_out = Array1::<f64>::zeros(mo_indices.len());
    let mut sc_out = Array1::<f64>::zeros(mo_indices.len());
    let mut z_out = Array1::<f64>::ones(mo_indices.len());
    let mut qp_converged = vec![true; mo_indices.len()];
    // Independent per-state QP solves (scalar math only) — parallelize.
    let solve_one = |_: usize, &mo_abs: &usize| {
        if mo_abs < first_act {
            return Err(FerricError::General(format!(
                "qp_mos index {mo_abs} is in the frozen-core block"
            )));
        }
        let m_loc = mo_abs - first_act;
        let row = mo_b.row_of(m_loc)?;
        let eps_m = mo_b.eps_act[m_loc];
        // KS reference: shift = Σ_x − v_xc INSIDE the QP equation (Σ_c is then
        // evaluated at the shifted root). HF reference: exactly 0.0.
        let shift = match vxc_diag {
            Some(v) => sigma_x_all[row] - v[mo_abs],
            None => 0.0,
        };
        let (eps_qp_m, sc_final, z_renorm, converged) = solve_qp_for_mo_with(
            row,
            eps_m,
            m_proj,
            inv_diel_freq,
            quad_weights,
            quad_freqs,
            &mo_b.eps_act,
            gw_cfg.pade_npts,
            gw_cfg.qp_newton_damp,
            ef,
            shift,
            product,
            contour,
        )?;
        Ok((
            eps_m,
            sigma_x_all[row],
            eps_qp_m,
            sc_final,
            z_renorm,
            converged,
        ))
    };
    // Soft gate with the same serial fallback as the closed-shell drivers --
    // see `crate::sigma::charge_qp_sweep_scratch`. `downstream_hard = 0`:
    // BOTH spins' `m_proj` are built and charged before either sweep runs
    // (u_sigma.rs builds `m_proj_a` then `m_proj_b`, then calls this helper
    // twice), so nothing mandatory asks after this gate and reserving
    // headroom would only refuse jobs that fit.
    let gate = crate::sigma::charge_qp_sweep_scratch_n(
        m_proj.shape()[0],
        mo_b.n_act,
        quad_freqs.len(),
        1,
        contour
            .map_or(0, |c| c.worker_scratch_bytes())
            .saturating_add(inv_diel_freq.node_buffer_bytes()),
        0,
    );
    let qp_rows = crate::sigma::run_qp_sweep(
        "ugw:qp_sweep(U-G0W0, one spin)",
        &mo_indices,
        &gate,
        solve_one,
    )?;
    for (idx, &(eps_m, sx, eps_qp_m, sc_final, z_renorm, converged)) in qp_rows.iter().enumerate() {
        eps_mf[idx] = eps_m;
        sx_out[idx] = sx;
        eps_qp[idx] = eps_qp_m;
        sc_out[idx] = sc_final;
        z_out[idx] = z_renorm;
        qp_converged[idx] = converged;
    }
    Ok((eps_qp, eps_mf, sx_out, sc_out, z_out, qp_converged))
}

/// U-evGW₀: per-spin eigenvalue self-consistency on G; W frozen at iter 0.
/// `vxc_diag` as in [`run_u_g0w0`]; the per-state Σ_x − v_xc shift is computed
/// once from the starting orbitals and held fixed across the outer loop (same
/// treatment as the closed-shell `sigma::run_evgw0`).
pub fn run_u_evgw0(
    mo_b_a: &MoB,
    mo_b_b: &MoB,
    pdep: PdepRpaResult,
    qp_range: std::ops::Range<usize>,
    gw_cfg: &GwConfig,
    v_dressed: &ndarray::Array2<f64>,
    vxc_diag: Option<(&Array1<f64>, &Array1<f64>)>,
) -> Result<UGwResult, FerricError> {
    let m_modes = v_dressed.ncols();
    if pdep.eigenvalues_freq.ncols() != m_modes {
        return Err(FerricError::General(
            "pdep eigenvalues_freq mode count does not match dressed eigenpotentials".into(),
        ));
    }
    // Spin-summed pre-flight: both projections are live together below, but
    // each projection gates only against the whole budget alone.
    crate::cohsex::guard_m_proj_both_mob(v_dressed, mo_b_a, mo_b_b, gw_cfg.memory_budget_bytes)?;
    let m_proj_a = projection(mo_b_a, v_dressed, gw_cfg.memory_budget_bytes)?;
    let m_proj_b = projection(mo_b_b, v_dressed, gw_cfg.memory_budget_bytes)?;
    let sigma_x_a_all = sigma_x_diag(mo_b_a)?;
    let sigma_x_b_all = sigma_x_diag(mo_b_b)?;
    let inv_diel_freq = pdep.inv_dielectric_freq.as_ref().ok_or_else(|| {
        FerricError::General(
            "PDEP result missing inv_dielectric_freq (GW requires the dense χ₀ path)".into(),
        )
    })?;

    let product =
        ProductQuadrature::from_scaled_gauss_legendre(&pdep.quad_freqs, &pdep.quad_weights);
    // W is frozen at the mean-field energies for U-evGW₀.
    let screen = u_screen(
        gw_cfg,
        (&m_proj_a, mo_b_a, &mo_b_a.eps_act),
        (&m_proj_b, mo_b_b, &mo_b_b.eps_act),
        inv_diel_freq,
        (&pdep.quad_freqs, &pdep.quad_weights),
    )?;

    let mo_indices: Vec<usize> = qp_range.clone().collect();
    let first_act_a = mo_b_a.first_act;
    let first_act_b = mo_b_b.first_act;
    let mut eps_qp_a = Array1::<f64>::zeros(mo_indices.len());
    let mut eps_qp_b = Array1::<f64>::zeros(mo_indices.len());
    let mut eps_mf_a = Array1::<f64>::zeros(mo_indices.len());
    let mut eps_mf_b = Array1::<f64>::zeros(mo_indices.len());
    let mut sx_a = Array1::<f64>::zeros(mo_indices.len());
    let mut sx_b = Array1::<f64>::zeros(mo_indices.len());
    let mut sc_a = Array1::<f64>::zeros(mo_indices.len());
    let mut sc_b = Array1::<f64>::zeros(mo_indices.len());
    let mut z_a = Array1::<f64>::ones(mo_indices.len());
    let mut z_b = Array1::<f64>::ones(mo_indices.len());
    let mut conv_a = vec![true; mo_indices.len()];
    let mut conv_b = vec![true; mo_indices.len()];
    // Each state's row in `b_full` / `m_proj` / Σ_x per spin (the window).
    let rows_a: Vec<usize> = mo_indices
        .iter()
        .map(|&m| mo_b_a.row_of(m - first_act_a))
        .collect::<Result<_, _>>()?;
    let rows_b: Vec<usize> = mo_indices
        .iter()
        .map(|&m| mo_b_b.row_of(m - first_act_b))
        .collect::<Result<_, _>>()?;
    for (idx, &mo_abs) in mo_indices.iter().enumerate() {
        let mla = mo_abs - first_act_a;
        let mlb = mo_abs - first_act_b;
        eps_mf_a[idx] = mo_b_a.eps_act[mla];
        eps_mf_b[idx] = mo_b_b.eps_act[mlb];
        sx_a[idx] = sigma_x_a_all[rows_a[idx]];
        sx_b[idx] = sigma_x_b_all[rows_b[idx]];
        eps_qp_a[idx] = eps_mf_a[idx];
        eps_qp_b[idx] = eps_mf_b[idx];
    }
    // KS static shifts Σ_x − v_xc per spin, computed ONCE from the starting
    // orbitals and held fixed across the outer loop (all 0.0 for HF).
    let shifts_a = static_shifts(
        &mo_indices,
        mo_b_a,
        &sigma_x_a_all,
        vxc_diag.map(|(a, _)| a),
    )?;
    let shifts_b = static_shifts(
        &mo_indices,
        mo_b_b,
        &sigma_x_b_all,
        vxc_diag.map(|(_, b)| b),
    )?;

    let ef_a = fermi_level(&mo_b_a.eps_act, mo_b_a.n_occ_act);
    let ef_b = fermi_level(&mo_b_b.eps_act, mo_b_b.n_occ_act);
    let mut eps_prop_a = mo_b_a.eps_act.clone();
    let mut eps_prop_b = mo_b_b.eps_act.clone();
    // W is fixed for the whole loop: each state's screened elements are built
    // once per spin (`ScreenedCache`), or every iteration when the pool
    // declines a cache.
    let (cache_a, cache_b) = if gw_cfg.max_ev_iter > 0 {
        (
            ScreenedCache::build(
                "ugw:screened_cache(U-evGW0 alpha, built once)",
                &rows_a,
                &m_proj_a,
                inv_diel_freq,
            )?,
            ScreenedCache::build(
                "ugw:screened_cache(U-evGW0 beta, built once)",
                &rows_b,
                &m_proj_b,
                inv_diel_freq,
            )?,
        )
    } else {
        (None, None)
    };
    let cached = cache_a.is_some() && cache_b.is_some();
    let mut iter_done = 0usize;
    let mut outer_converged = gw_cfg.max_ev_iter == 0;
    for it in 0..gw_cfg.max_ev_iter {
        // Update propagator ε's per spin from previous QP estimates.
        for (idx, &mo_abs) in mo_indices.iter().enumerate() {
            eps_prop_a[mo_abs - first_act_a] = eps_qp_a[idx];
            eps_prop_b[mo_abs - first_act_b] = eps_qp_b[idx];
        }
        let mut max_dev = 0.0_f64;
        // Frozen per-iteration eps_prop snapshots ⇒ independent per-state solves.
        let solve_one = |idx: usize, &mo_abs: &usize| {
            let mla = mo_abs - first_act_a;
            let mlb = mo_abs - first_act_b;
            let quad = (&pdep.quad_weights[..], &pdep.quad_freqs[..]);
            let newton = (gw_cfg.pade_npts, gw_cfg.qp_newton_damp);
            // One spin: its cached screened elements, or built here.
            let spin = |(cache, ch): (&Option<ScreenedCache>, usize),
                        row: usize,
                        m_proj: &ndarray::Array3<f64>,
                        eps_mf: f64,
                        eps_prop: &[f64],
                        ef: f64,
                        shift: f64| {
                let built;
                let w_nk = match cache.as_ref() {
                    Some(c) => c.state(idx),
                    None => {
                        built = screened_elements_timed(row, m_proj, inv_diel_freq)?;
                        &built
                    }
                };
                solve_qp_from_screened(
                    w_nk,
                    QpLevel {
                        eps_m_mf: eps_mf,
                        static_shift: shift,
                    },
                    quad,
                    eps_prop,
                    (newton.0, newton.1, ef),
                    product.as_ref(),
                    screen.as_ref().map(|s| s.channel(ch).state(m_proj, row)),
                )
            };
            let ra = spin(
                (&cache_a, 0),
                rows_a[idx],
                &m_proj_a,
                mo_b_a.eps_act[mla],
                &eps_prop_a,
                ef_a,
                shifts_a[idx],
            )?;
            let rb = spin(
                (&cache_b, 1),
                rows_b[idx],
                &m_proj_b,
                mo_b_b.eps_act[mlb],
                &eps_prop_b,
                ef_b,
                shifts_b[idx],
            )?;
            Ok((ra, rb))
        };
        // BOTH spins are solved inside ONE closure here, so a worker holds two
        // `sigma_c_at_z` scratch sets at once -- hence `n_channels = 2`, which
        // `charge_qp_sweep_scratch_n` takes and the closed-shell wrapper does
        // not. Widths taken from the ALPHA channel; the two `n_act` differ only
        // when the spin channels have different active sizes, and the charge is
        // then the wider one twice, which is the conservative direction at the
        // one place where being wrong low would OOM.
        let qp_new: Vec<((f64, f64, f64, bool), (f64, f64, f64, bool))> =
            crate::sigma::run_qp_sweep(
                "ugw:qp_sweep(U-evGW0 iteration)",
                &mo_indices,
                &crate::sigma::charge_qp_sweep_scratch_n(
                    // Cached: no worker builds screened elements.
                    if cached { 0 } else { m_proj_a.shape()[0] },
                    mo_b_a.n_act.max(mo_b_b.n_act),
                    pdep.quad_freqs.len(),
                    2,
                    worker_extra_bytes(
                        screen.as_ref(),
                        (!cached).then_some(inv_diel_freq as &dyn DielectricNodes),
                    ),
                    0,
                ),
                solve_one,
            )?;
        for (idx, &((ena, sca, za, cona), (enb, scb, zb, conb))) in qp_new.iter().enumerate() {
            max_dev = max_dev
                .max((ena - eps_qp_a[idx]).abs())
                .max((enb - eps_qp_b[idx]).abs());
            eps_qp_a[idx] = ena;
            sc_a[idx] = sca;
            z_a[idx] = za;
            conv_a[idx] = cona;
            eps_qp_b[idx] = enb;
            sc_b[idx] = scb;
            z_b[idx] = zb;
            conv_b[idx] = conb;
        }
        iter_done = it + 1;
        // Live per-iteration progress (see RhfConfig.verbose's doc for the
        // full rationale). STDOUT, opt-in via `gw_cfg.verbose`.
        if gw_cfg.verbose {
            println!(
                "U-evGW0 iter={it:4}  max|d_eps_qp|={max_dev:.3e}  ev_conv_thresh={:.3e}",
                gw_cfg.ev_conv_thresh
            );
        }
        if max_dev < gw_cfg.ev_conv_thresh {
            outer_converged = true;
            break;
        }
    }
    crate::timing::outer_iterations("ugw:U-evGW0", iter_done, outer_converged);
    warn_if_unconverged("U-evGW0 (alpha)", &mo_indices, &conv_a);
    warn_if_unconverged("U-evGW0 (beta)", &mo_indices, &conv_b);
    if !outer_converged {
        eprintln!(
            "ferric-gw WARNING: U-evGW0 outer loop did not converge within max_ev_iter={} \
             (ev_conv_thresh={:.3e}); returned energies are the last iterate, not \
             self-consistent.",
            gw_cfg.max_ev_iter, gw_cfg.ev_conv_thresh
        );
    }

    Ok(UGwResult {
        mo_indices,
        eps_mf_a,
        eps_qp_a,
        sigma_x_a: sx_a,
        sigma_c_a: sc_a,
        z_factor_a: z_a,
        eps_mf_b,
        eps_qp_b,
        sigma_x_b: sx_b,
        sigma_c_b: sc_b,
        z_factor_b: z_b,
        qp_converged_a: conv_a,
        qp_converged_b: conv_b,
        n_ev_iter: iter_done,
        outer_converged,
        pdep,
    })
}

/// U-evGW: rebuild W every iteration with QP-shifted ε's per spin.
/// `vxc_diag` as in [`run_u_evgw0`] (shift fixed from the starting orbitals).
#[allow(clippy::too_many_arguments)]
pub fn run_u_evgw(
    mol: &ferric_core::mol::Molecule,
    obs: &ferric_integrals::basis_bridge::PreparedBasis,
    dfbs: &ferric_integrals::basis_bridge::PreparedBasis,
    op: ferric_integrals::operator::Operator,
    scf: &ferric_scf::ScfResult,
    pdep_cfg: &ferric_rpa::config::PdepRpaConfig,
    mo_b_a: &mut MoB,
    mo_b_b: &mut MoB,
    (pdep0, stack0): (PdepRpaResult, crate::budget::StackCharge),
    qp_range: std::ops::Range<usize>,
    gw_cfg: &GwConfig,
    vxc_diag: Option<(&Array1<f64>, &Array1<f64>)>,
) -> Result<UGwResult, FerricError> {
    // UHF-shaped (a ROHF input is semi-canonicalized; `run_u_gw` already passes
    // the semi-canonical view, for which this is a plain clone). It MUST be
    // Unrestricted: `run_u_pdep_rpa` would re-semi-canonicalize a RestrictedOpen
    // result from its spin Focks and discard the QP overlay below.
    let mut shifted_scf = ferric_scf::semicanonical::unrestricted_reference(mol, scf)?.into_owned();
    let mut current_pdep = pdep0;
    let mut stack = stack0;
    let mut current_v_dressed =
        w_pdep::redress_eigenpotentials(&mo_b_a.v_inv_sqrt, &current_pdep.eigenpotentials)?;
    let mut count = crate::budget::count_modes(&current_v_dressed);

    let first_act_a = mo_b_a.first_act;
    let first_act_b = mo_b_b.first_act;
    let mo_indices: Vec<usize> = qp_range.clone().collect();
    let sigma_x_a_all = sigma_x_diag(mo_b_a)?;
    let sigma_x_b_all = sigma_x_diag(mo_b_b)?;

    let mut eps_qp_a = Array1::<f64>::zeros(mo_indices.len());
    let mut eps_qp_b = Array1::<f64>::zeros(mo_indices.len());
    let mut eps_mf_a = Array1::<f64>::zeros(mo_indices.len());
    let mut eps_mf_b = Array1::<f64>::zeros(mo_indices.len());
    let mut sx_a = Array1::<f64>::zeros(mo_indices.len());
    let mut sx_b = Array1::<f64>::zeros(mo_indices.len());
    let mut sc_a = Array1::<f64>::zeros(mo_indices.len());
    let mut sc_b = Array1::<f64>::zeros(mo_indices.len());
    let mut z_a = Array1::<f64>::ones(mo_indices.len());
    let mut z_b = Array1::<f64>::ones(mo_indices.len());
    let mut conv_a = vec![true; mo_indices.len()];
    let mut conv_b = vec![true; mo_indices.len()];
    // Each state's row in `b_full` / `m_proj` / Σ_x per spin (the window).
    let rows_a: Vec<usize> = mo_indices
        .iter()
        .map(|&m| mo_b_a.row_of(m - first_act_a))
        .collect::<Result<_, _>>()?;
    let rows_b: Vec<usize> = mo_indices
        .iter()
        .map(|&m| mo_b_b.row_of(m - first_act_b))
        .collect::<Result<_, _>>()?;
    for (idx, &mo_abs) in mo_indices.iter().enumerate() {
        let mla = mo_abs - first_act_a;
        let mlb = mo_abs - first_act_b;
        eps_mf_a[idx] = mo_b_a.eps_act[mla];
        eps_mf_b[idx] = mo_b_b.eps_act[mlb];
        sx_a[idx] = sigma_x_a_all[rows_a[idx]];
        sx_b[idx] = sigma_x_b_all[rows_b[idx]];
        eps_qp_a[idx] = eps_mf_a[idx];
        eps_qp_b[idx] = eps_mf_b[idx];
    }
    // KS static shifts Σ_x − v_xc per spin, computed ONCE from the starting
    // orbitals and held fixed across the outer loop (all 0.0 for HF).
    let shifts_a = static_shifts(
        &mo_indices,
        mo_b_a,
        &sigma_x_a_all,
        vxc_diag.map(|(a, _)| a),
    )?;
    let shifts_b = static_shifts(
        &mo_indices,
        mo_b_b,
        &sigma_x_b_all,
        vxc_diag.map(|(_, b)| b),
    )?;

    let ef_a = fermi_level(&mo_b_a.eps_act, mo_b_a.n_occ_act);
    let ef_b = fermi_level(&mo_b_b.eps_act, mo_b_b.n_occ_act);
    let mut iter_done = 0usize;
    let mut outer_converged = false;
    for it in 0..gw_cfg.max_ev_iter {
        // Overlay current QP energies on shifted_scf so PDEP χ₀ denominators
        // see the QP gaps, per spin.
        for (idx, &mo_abs) in mo_indices.iter().enumerate() {
            shifted_scf.eps_alpha[mo_abs] = eps_qp_a[idx];
        }
        if let Some(eps_b_vec) = shifted_scf.eps_beta.as_mut() {
            for (idx, &mo_abs) in mo_indices.iter().enumerate() {
                eps_b_vec[mo_abs] = eps_qp_b[idx];
            }
        }
        if it > 0 {
            // Free the old stack and its charge BEFORE the rebuild allocates
            // the new one (see `sigma::run_evgw`).
            crate::budget::free_screening(&mut current_pdep, stack);
            drop(std::mem::take(&mut current_v_dressed));
            count.release_now();
            let t = crate::timing::Stage::start("ugw:U-evGW:pdep_rebuild");
            current_pdep = ferric_rpa::run_u_pdep_rpa(mol, obs, dfbs, op, &shifted_scf, pdep_cfg)?;
            t.end();
            let modes = current_pdep.eigenpotentials.ncols();
            let sum = |f: &dyn Fn(&MoB) -> usize| f(&*mo_b_a).saturating_add(f(&*mo_b_b));
            let beside = (
                sum(&|b| {
                    crate::budget::mo_b_bytes(b).saturating_add(crate::budget::factor_bytes(b.naux))
                }),
                sum(&|b| crate::budget::projection_bytes(b, modes))
                    .saturating_add(crate::budget::mode_bytes(mo_b_a.naux, modes)),
            );
            crate::budget::make_room(&mut current_pdep, beside, gw_cfg.memory_budget_bytes)?;
            stack = crate::budget::StackCharge::of(&current_pdep)?;
            let t = crate::timing::Stage::start("gw:redress");
            current_v_dressed =
                w_pdep::redress_eigenpotentials(&mo_b_a.v_inv_sqrt, &current_pdep.eigenpotentials)?;
            count = crate::budget::count_modes(&current_v_dressed);
            t.end();
        }
        // At full rank both tensors are rotated to this iteration's modes.
        mo_b_a.rotate_to(&current_v_dressed)?;
        mo_b_b.rotate_to(&current_v_dressed)?;
        let (mo_b_a, mo_b_b) = (&*mo_b_a, &*mo_b_b);
        // Spin-summed pre-flight, inside the evGW loop: the pair is rebuilt
        // every iteration, so this is checked every iteration too.
        crate::cohsex::guard_m_proj_both_mob(
            &current_v_dressed,
            mo_b_a,
            mo_b_b,
            stack.beside(gw_cfg.memory_budget_bytes),
        )?;
        let beside = stack.beside(gw_cfg.memory_budget_bytes);
        let m_proj_a = projection(mo_b_a, &current_v_dressed, beside)?;
        let m_proj_b = projection(mo_b_b, &current_v_dressed, beside)?;
        let inv_diel_freq = current_pdep.inv_dielectric_freq.as_ref().ok_or_else(|| {
            FerricError::General(
                "PDEP result missing inv_dielectric_freq (GW requires the dense χ₀ path)".into(),
            )
        })?;

        let mut eps_prop_a = mo_b_a.eps_act.clone();
        let mut eps_prop_b = mo_b_b.eps_act.clone();
        for (idx, &mo_abs) in mo_indices.iter().enumerate() {
            eps_prop_a[mo_abs - first_act_a] = eps_qp_a[idx];
            eps_prop_b[mo_abs - first_act_b] = eps_qp_b[idx];
        }
        let product = ProductQuadrature::from_scaled_gauss_legendre(
            &current_pdep.quad_freqs,
            &current_pdep.quad_weights,
        );
        // W was rebuilt from the same QP-shifted energies as the propagator.
        let screen = u_screen(
            gw_cfg,
            (&m_proj_a, mo_b_a, &eps_prop_a),
            (&m_proj_b, mo_b_b, &eps_prop_b),
            inv_diel_freq,
            (&current_pdep.quad_freqs, &current_pdep.quad_weights),
        )?;
        let mut max_dev = 0.0_f64;
        // Frozen (m_proj, W, eps_prop) snapshot ⇒ independent per-state solves.
        let solve_one = |idx: usize, &mo_abs: &usize| {
            let mla = mo_abs - first_act_a;
            let mlb = mo_abs - first_act_b;
            let ra = solve_qp_for_mo_with(
                rows_a[idx],
                mo_b_a.eps_act[mla],
                &m_proj_a,
                inv_diel_freq,
                &current_pdep.quad_weights,
                &current_pdep.quad_freqs,
                &eps_prop_a,
                gw_cfg.pade_npts,
                gw_cfg.qp_newton_damp,
                ef_a,
                shifts_a[idx],
                product.as_ref(),
                screen.as_ref().map(|s| s.channel(0)),
            )?;
            let rb = solve_qp_for_mo_with(
                rows_b[idx],
                mo_b_b.eps_act[mlb],
                &m_proj_b,
                inv_diel_freq,
                &current_pdep.quad_weights,
                &current_pdep.quad_freqs,
                &eps_prop_b,
                gw_cfg.pade_npts,
                gw_cfg.qp_newton_damp,
                ef_b,
                shifts_b[idx],
                product.as_ref(),
                screen.as_ref().map(|s| s.channel(1)),
            )?;
            Ok((ra, rb))
        };
        // Two channels per worker (see the identical gate in `run_u_evgw0`).
        // `downstream_hard = 0`: the next iteration's `run_u_pdep_rpa` and
        // rebuilt `m_proj` pair are allocated only after this scratch, both
        // `m_proj`s and the match arm have all gone out of scope, so they never
        // co-reside with it.
        let qp_new: Vec<((f64, f64, f64, bool), (f64, f64, f64, bool))> =
            crate::sigma::run_qp_sweep(
                "ugw:qp_sweep(U-evGW iteration)",
                &mo_indices,
                &crate::sigma::charge_qp_sweep_scratch_n(
                    m_proj_a.shape()[0],
                    mo_b_a.n_act.max(mo_b_b.n_act),
                    current_pdep.quad_freqs.len(),
                    2,
                    worker_extra_bytes(screen.as_ref(), Some(inv_diel_freq)),
                    0,
                ),
                solve_one,
            )?;
        for (idx, &((ena, sca, za, cona), (enb, scb, zb, conb))) in qp_new.iter().enumerate() {
            max_dev = max_dev
                .max((ena - eps_qp_a[idx]).abs())
                .max((enb - eps_qp_b[idx]).abs());
            eps_qp_a[idx] = ena;
            sc_a[idx] = sca;
            z_a[idx] = za;
            conv_a[idx] = cona;
            eps_qp_b[idx] = enb;
            sc_b[idx] = scb;
            z_b[idx] = zb;
            conv_b[idx] = conb;
        }
        iter_done = it + 1;
        // Live per-iteration progress (see RhfConfig.verbose's doc for the
        // full rationale). STDOUT, opt-in via `gw_cfg.verbose`.
        if gw_cfg.verbose {
            println!(
                "U-evGW  iter={it:4}  max|d_eps_qp|={max_dev:.3e}  ev_conv_thresh={:.3e}",
                gw_cfg.ev_conv_thresh
            );
        }
        if max_dev < gw_cfg.ev_conv_thresh && it > 0 {
            outer_converged = true;
            break;
        }
    }
    crate::timing::outer_iterations("ugw:U-evGW", iter_done, outer_converged);
    warn_if_unconverged("U-evGW (alpha)", &mo_indices, &conv_a);
    warn_if_unconverged("U-evGW (beta)", &mo_indices, &conv_b);
    if !outer_converged {
        eprintln!(
            "ferric-gw WARNING: U-evGW outer loop did not converge within max_ev_iter={} \
             (ev_conv_thresh={:.3e}); returned energies (and W) are the last iterate, \
             not self-consistent.",
            gw_cfg.max_ev_iter, gw_cfg.ev_conv_thresh
        );
    }

    Ok(UGwResult {
        mo_indices,
        eps_mf_a,
        eps_qp_a,
        sigma_x_a: sx_a,
        sigma_c_a: sc_a,
        z_factor_a: z_a,
        eps_mf_b,
        eps_qp_b,
        sigma_x_b: sx_b,
        sigma_c_b: sc_b,
        z_factor_b: z_b,
        qp_converged_a: conv_a,
        qp_converged_b: conv_b,
        n_ev_iter: iter_done,
        outer_converged,
        pdep: current_pdep,
    })
}
