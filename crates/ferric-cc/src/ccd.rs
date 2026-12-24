use super::{CcConfig, CcResult};
use crate::ccsd_closed_shell::{self, expand_amplitudes_to_spin_orbital, LadderKernel, Singles};
use ferric_core::memory::plan::{Lifetime, MemoryPlan};
use ferric_core::mol::Molecule;
use ferric_core::orbitals::active_vir;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mp2::mo_transform::{plan_ao_tensor, DressedRi};
use ferric_mp2::rimp2::active_occ;
use ferric_mp2::spinorbital::{asym_oovv, asym_ovvo, asym_same, ri_ov_oo_vv, transpose_b};
use ferric_scf::PreparedAux;
use ferric_scf::ScfResult;
use ferric_tensors::{einsum, permute_to_owned, Axis, Tensor};
use ndarray::{ArrayD, IxDyn};

// Permutation antisymmetrizers P(ij)/P(ab)/P(ij)P(ab) on the i,j,a,b axes are
// shared with the CCSD residual builder — see `helpers.rs`.
use super::helpers::{closed_shell_counts, commit_expansion, expansion_plan, p_ab, p_ij, p_ij_ab};

/// [`ccd`] on the system `aux` was prepared on (see [`PreparedAux`]):
/// `rhf` is checked against that system first
/// ([`PreparedAux::check_reference`]).
/// The reference must be a converged closed-shell restricted Hartree-Fock
/// result ([`PreparedAux::check_restricted_reference`]); a Kohn-Sham result
/// is refused.
pub fn ccd_on(
    aux: &PreparedAux<'_>,
    rhf: &ScfResult,
    cfg: &CcConfig,
) -> Result<CcResult, FerricError> {
    let sys = aux.system();
    aux.check_restricted_reference(rhf)?;
    ccd(sys.mol(), sys.basis(), aux.basis(), sys.op(), rhf, cfg)
}

/// The RI-CCD correlation energy of a closed-shell reference.
///
/// Runs the spin-adapted solver of [`crate::ccsd_closed_shell`] with its
/// singles held at zero, which leaves the CCD equations: every other term of
/// its doubles residual carries a `t1`. So the pp ladder, the stores and the
/// memory plan are that solver's, `cfg.ladder` included. `t2` comes back over
/// interleaved spin orbitals, as [`ccd_spinorbital`] returns it.
///
/// # Errors
///
/// An open-shell molecule, a plan over budget (before any integral is built),
/// or `FerricError::Convergence`.
pub fn ccd(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    cfg: &CcConfig,
) -> Result<CcResult, FerricError> {
    crate::helpers::require_hf_reference(rhf, "CCD (run solve_rhf)")?;
    let (nocc, nmo) = closed_shell_counts(mol, rhf)?;
    let (no, nv) = (active_occ(nocc, cfg.frozen_core)?, nmo - nocc);
    let plan = expansion_plan("CCD", (no * nv).pow(2), (2 * no, 2 * nv), cfg)?;
    let (r, _) = ccsd_closed_shell::solve(
        (mol, obs, dfbs, op),
        rhf,
        cfg,
        LadderKernel::Production,
        Singles::Zero,
    )?;
    let _charge = commit_expansion(plan)?;
    let (_, t2) =
        expand_amplitudes_to_spin_orbital(&ArrayD::zeros(IxDyn(&[no, nv])), &r.t2.into_dyn());
    Ok(CcResult {
        t1: None,
        t2: t2.into_dimensionality().expect("rank 4"),
        ..r
    })
}

/// Energy-change bar of the spin-orbital CCD loop (Hartree).
const CCD_ENERGY_CONV: f64 = 1e-10;

/// Bar on the largest amplitude increment `max |R/D - t|` (the DIIS error
/// vector). An increment this small moves the energy by `~|<ij||ab>|` times
/// it, well under [`CCD_ENERGY_CONV`] per step once the loop is contracting;
/// the energy test alone could pass on a step that happened to leave the
/// energy still while the amplitudes were not.
const CCD_AMPLITUDE_CONV: f64 = 1e-8;

/// Whether the spin-orbital CCD loop has converged: the energy change AND
/// the amplitude increment are under their bars. A NaN in either is not.
fn ccd_converged(d_e: f64, amp_resid: f64) -> bool {
    d_e < CCD_ENERGY_CONV && amp_resid < CCD_AMPLITUDE_CONV
}

/// Complete spin-orbital CCD (all residual terms) via `einsum!` + DIIS: the
/// independent reference [`ccd`] is tested against, at 16 times the memory of
/// the spin-adapted tensors. No driver calls it.
///
/// Amplitudes `t[i,j,a,b]` (spin-orbital, antisymmetric in ij and ab).
/// Residual (all integrals antisymmetrized `<pq||rs>`):
/// ```text
/// R = <ij||ab>
///   + 0.5 <ab||cd> t_ijcd                              (pp ladder)
///   + 0.5 <kl||ij> t_klab                              (hh ladder)
///   + P(ij)P(ab) <kb||cj> t_ikac                       (ring)
///   + 0.25 <kl||cd> t_ijcd t_klab                      (quad 1)
///   + P(ij)P(ab) 0.5 <kl||cd> t_ikac t_jlbd            (quad 2)
///   - 0.5 P(ab) <kl||cd> t_ijac t_klbd                 (quad 3)
///   - 0.5 P(ij) <kl||cd> t_ikab t_jlcd                 (quad 4)
/// ```
/// `t_new = R / D`, `D[i,j,a,b] = eps_i + eps_j - eps_a - eps_b`.
/// Energy `E = 0.25 <ij||ab> t_ijab`.
pub fn ccd_spinorbital(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    cfg: &CcConfig,
) -> Result<CcResult, FerricError> {
    let nbas = obs.nbasis();
    let nelec = mol.nelec() as usize;
    let nocc_total = nelec / 2;
    let no = active_occ(nocc_total, cfg.frozen_core)?;
    let first_occ = cfg.frozen_core;
    // Retained MOs only: a lindep-padded virtual column is all zeros, and
    // would only enlarge the amplitudes and ladder blocks.
    let rhf = &*rhf.retained()?;
    let nv = active_vir(rhf.mos_r(), nocc_total)?;

    let eps = rhf.eps_r();
    let c = rhf.mos_r();
    let c_occ = c
        .slice(ndarray::s![.., first_occ..first_occ + no])
        .to_owned();
    let c_vir = c.slice(ndarray::s![.., nocc_total..]).to_owned();

    // Fail-fast size guard, expressed as a [`MemoryPlan`].
    //
    // # Why this changed shape
    //
    // The previous guard charged ONLY `2·(2nv)⁴` — the VVVV ladder and its
    // `einsum!` intermediate. It never charged the dense AO 3-center tensor
    // `eri3_ao` (`naux·nbas²`), even though the sibling `ccsd.rs` guard DOES
    // charge exactly that term, and `eri3_ao` is live here across all four
    // `build_b` MO-block transforms below (it is the input to each). The
    // omission is not small: at `nbas=200`/`naux=800` it is 0.26 GB, and for a
    // small-virtual system it can dominate the VVVV term outright.
    //
    // Also declared: the antisymmetrized spatial
    // blocks `v_oovv` (plus its full clone into `oovv_t`), `v_oooo` and
    // `v_ovvo`, and the `d` denominator — all resident for the whole
    // amplitude loop.
    //
    // `eri3_ao` is TRANSIENT: it is dead once the `b_*` blocks are built,
    // before the `(2nv)⁴` ladder is formed. Charging it as resident would
    // over-estimate and refuse jobs that fit.
    let nv2 = 2 * nv;
    let no2 = 2 * no;
    let naux = dfbs.nbasis();
    let mut plan = MemoryPlan::resolve(
        cfg.memory_budget_bytes,
        format!("CCD (no={no}, nv={nv} spatial; {no2}o/{nv2}v spin-orbital)"),
    );
    plan.reserve(
        ferric_mp2::mo_transform::AO_TENSOR_LABEL,
        naux.saturating_mul(nbas).saturating_mul(nbas),
        Lifetime::Transient,
    );
    plan.reserve(
        "b_ov/b_vo/b_oo/b_vv dressed RI blocks",
        naux.saturating_mul(
            no.saturating_mul(nv)
                .saturating_mul(2)
                .saturating_add(no.saturating_pow(2))
                .saturating_add(nv.saturating_pow(2)),
        ),
        Lifetime::Resident,
    );
    plan.reserve("v_vvvv <ab||cd>", nv2.saturating_pow(4), Lifetime::Resident);
    plan.reserve(
        "g_abcd einsum! intermediate",
        nv2.saturating_pow(4),
        Lifetime::Transient,
    );
    plan.reserve(
        "v_oovv <ij||ab> + oovv_t clone",
        no2.saturating_pow(2)
            .saturating_mul(nv2.saturating_pow(2))
            .saturating_mul(2),
        Lifetime::Resident,
    );
    plan.reserve("v_oooo <ij||kl>", no2.saturating_pow(4), Lifetime::Resident);
    plan.reserve(
        "v_ovvo <ia||bj>",
        no2.saturating_pow(2).saturating_mul(nv2.saturating_pow(2)),
        Lifetime::Resident,
    );
    // `d`, `t`, the per-iteration `t.clone()` behind `t_t`, the residual `r`
    // (seeded from a `v_oovv.clone()`), and one `einsum!` output `x` live at a
    // time inside the loop — six same-shaped buffers, charged as one aggregate
    // rather than one reservation per name (they are the same shape, and
    // enumerating each temporary separately would be a second drift surface).
    plan.reserve(
        "d denominator + t/r/x amplitude working set (x6)",
        no2.saturating_pow(2)
            .saturating_mul(nv2.saturating_pow(2))
            .saturating_mul(6),
        Lifetime::Resident,
    );
    // DIIS ring on flattened t (no2*nv2, no2*nv2): `Diis::step` copies BOTH
    // arguments into separate histories every call, so a subspace of n holds
    // 2n full-size copies of this driver's `oovv`-shaped amplitude tensor.
    // See `crate::diis_history_elems`'s doc for the general derivation.
    plan.reserve(
        crate::DIIS_LABEL,
        crate::diis_history_elems(
            no2.saturating_pow(2).saturating_mul(nv2.saturating_pow(2)),
            cfg.diis_subspace,
        ),
        Lifetime::Resident,
    );
    // COMMIT against the process-global pool rather than merely CHECK against
    // a ceiling every other subsystem may re-read in full. `commit()` is
    // `check()` plus a DEBIT plus an RAII guard; with no pool installed it
    // degenerates to exactly the old `check()` plus an inert guard, which is
    // the trivial limit pinned by `mwe_cc_pool_is_inert_without_a_pool.rs`.
    //
    // HARD: every reservation on this plan is a dense tensor with no streaming
    // fallback in this driver, so there is no None branch to take and a soft
    // gate would be decoration. `_charge` is held to the end of the function,
    // which is where those tensors die.
    if let Some(pool) = ferric_core::memory::pool::global() {
        plan = plan.with_pool(&pool);
    }
    let ao = plan_ao_tensor(&mut plan, dfbs.nbasis(), obs.nbasis())?;
    let mut diis = crate::plan_diis(
        &mut plan,
        crate::DIIS_LABEL,
        no2.pow(2) * nv2.pow(2),
        cfg.diis_subspace,
    )?;
    let _charge = plan.commit()?;

    // V^{-1/2} metric and AO 3-center integrals.
    let ri = DressedRi::with_tier(op, obs, dfbs, ao)?;

    // Spatial dressed RI 3-index MO blocks, in one pass.
    let (b_ov, b_oo, b_vv) = ri_ov_oo_vv(&ri, &c_occ, &c_vir)?;
    let b_vo = transpose_b(&b_ov);
    drop(ri); // the AO tensor; every block it feeds is built

    // --- Spin-orbital antisymmetrized integral blocks ---
    let v_oovv = {
        let g_iajb: ArrayD<f64> = einsum!("Pia,Pjb->iajb", &b_ov, &b_ov);
        asym_oovv(&g_iajb, no, nv)
    };
    let v_vvvv = {
        let g_abcd: ArrayD<f64> = einsum!("Pab,Pcd->abcd", &b_vv, &b_vv);
        asym_same(&g_abcd, nv)
    };
    let v_oooo = {
        let g_ijkl: ArrayD<f64> = einsum!("Pij,Pkl->ijkl", &b_oo, &b_oo);
        asym_same(&g_ijkl, no)
    };
    let v_ovvo = {
        let g_kcbj: ArrayD<f64> = einsum!("Pkc,Pbj->kcbj", &b_ov, &b_vo);
        let g_kjbc: ArrayD<f64> = einsum!("Pkj,Pbc->kjbc", &b_oo, &b_vv);
        asym_ovvo(&g_kcbj, &g_kjbc, no, nv)
    };

    // Pre-wrap loop-invariant integral tensors.
    let oovv_t = Tensor::new(v_oovv.clone(), [Axis::O, Axis::O, Axis::V, Axis::V]);
    let vvvv_t = Tensor::new(v_vvvv, [Axis::V, Axis::V, Axis::V, Axis::V]);
    let oooo_t = Tensor::new(v_oooo, [Axis::O, Axis::O, Axis::O, Axis::O]);
    let ovvo_t = Tensor::new(v_ovvo, [Axis::O, Axis::V, Axis::V, Axis::O]);

    // Stage-seam RSS safety net: every block the plan declared resident is now
    // allocated, so this is the first point at which the pre-flight estimate
    // can be compared against reality. Observational only, never an error —
    // this file's guard had silently omitted `eri3_ao` entirely before the plan
    // rewrite above, which is exactly the undershoot class this net catches.
    ferric_core::memory::warn_if_rss_over(
        "CCD AO->MO transform complete",
        plan.budget_bytes(),
        1.1,
    );

    // --- Spin-orbital energies ---
    let no2 = 2 * no; // nv2 computed above for the size guard
    let mut eo = vec![0.0f64; no2];
    let mut ev = vec![0.0f64; nv2];
    for i in 0..no {
        eo[2 * i] = eps[first_occ + i];
        eo[2 * i + 1] = eps[first_occ + i];
    }
    for a in 0..nv {
        ev[2 * a] = eps[nocc_total + a];
        ev[2 * a + 1] = eps[nocc_total + a];
    }
    // Denominator D[i,j,a,b].
    let mut d = ArrayD::zeros(IxDyn(&[no2, no2, nv2, nv2]));
    for i in 0..no2 {
        for j in 0..no2 {
            for a in 0..nv2 {
                for b in 0..nv2 {
                    d[[i, j, a, b]] = eo[i] + eo[j] - ev[a] - ev[b];
                }
            }
        }
    }

    // MP2 guess: t = <ij||ab> / D.
    let mut t = &v_oovv / &d;

    // DIIS on amplitudes flattened to (no2*nv2, no2*nv2).
    let dim = no2 * nv2;

    let mut e_old = 0.0;

    for iter in 0..cfg.max_iter {
        let t_t = Tensor::new(t.clone(), [Axis::O, Axis::O, Axis::V, Axis::V]);

        // Energy: 0.25 <ij||ab> t_ijab.
        let e_corr: f64 = 0.25 * einsum!("ijab,ijab->", &oovv_t, &t_t);
        let d_e = (e_corr - e_old).abs();
        e_old = e_corr;

        // --- Residual R[i,j,a,b] ---
        // R0 = <ij||ab>
        let mut r = v_oovv.clone();

        // pp ladder: 0.5 <ab||cd> t_ijcd -> einsum('ijcd,abcd->ijab').
        {
            let x: ArrayD<f64> = einsum!("ijcd,abcd->ijab", &t_t, &vvvv_t);
            r = r + 0.5 * x;
        }
        // hh ladder: 0.5 <kl||ij> t_klab -> einsum('klij,klab->ijab').
        {
            let x: ArrayD<f64> = einsum!("klij,klab->ijab", &oooo_t, &t_t);
            r = r + 0.5 * x;
        }
        // ring: P(ij)P(ab) <kb||cj> t_ikac. Contract k,c -> left-free (b,j),
        // right-free (i,a): output 'bjia', then permute to 'ijab' = axes[2,1,0,3]
        // mapping (b,j,i,a)->(i,j,a,b): src order [b=0,j=1,i=2,a=3] -> want
        // [i,j,a,b] = src[2,1,3,0].
        {
            let bjia: ArrayD<f64> = einsum!("kbcj,ikac->bjia", &ovvo_t, &t_t);
            let x = permute_to_owned(bjia.view().permuted_axes(IxDyn(&[2, 1, 3, 0])));
            r = r + p_ij_ab(&x);
        }
        // quad 1: 0.25 <kl||cd> t_ijcd t_klab.
        // i1[i,j,k,l] = t_ijcd <kl||cd> ; then i1 . t_klab.
        {
            let i1: ArrayD<f64> = einsum!("ijcd,klcd->ijkl", &t_t, &oovv_t);
            let i1_t = Tensor::new(i1, [Axis::O, Axis::O, Axis::O, Axis::O]);
            let x: ArrayD<f64> = einsum!("ijkl,klab->ijab", &i1_t, &t_t);
            r = r + 0.25 * x;
        }
        // quad 2: P(ij)P(ab) 0.5 <kl||cd> t_ikac t_jlbd.
        // i2[i,a,l,d] = t_ikac <kl||cd> (contract k,c; left-free i,a; right-free l,d).
        // res[i,a,j,b] = i2[i,a,l,d] t_jlbd (contract l,d); permute iajb->ijab.
        {
            let i2: ArrayD<f64> = einsum!("ikac,klcd->iald", &t_t, &oovv_t);
            let i2_t = Tensor::new(i2, [Axis::O, Axis::V, Axis::O, Axis::V]);
            let iajb: ArrayD<f64> = einsum!("iald,jlbd->iajb", &i2_t, &t_t);
            let x = permute_to_owned(iajb.view().permuted_axes(IxDyn(&[0, 2, 1, 3])));
            r = r + 0.5 * p_ij_ab(&x);
        }
        // quad 3: -0.5 P(ab) <kl||cd> t_ijac t_klbd.
        // Y[c,b] = <kl||cd> t_klbd ; then x[i,j,a,b] = t_ijac Y[c,b].
        {
            let y: ArrayD<f64> = einsum!("klcd,klbd->cb", &oovv_t, &t_t);
            let y_t = Tensor::new(y, [Axis::V, Axis::V]);
            let x: ArrayD<f64> = einsum!("ijac,cb->ijab", &t_t, &y_t);
            r = r - 0.5 * p_ab(&x);
        }
        // quad 4: -0.5 P(ij) <kl||cd> t_ikab t_jlcd.
        // Z[k,j] = <kl||cd> t_jlcd ; then x[i,j,a,b] = t_ikab Z[k,j].
        {
            let z: ArrayD<f64> = einsum!("klcd,jlcd->kj", &oovv_t, &t_t);
            let z_t = Tensor::new(z, [Axis::O, Axis::O]);
            // contract k: left-free i,a,b; right-free j -> 'iabj'; permute to ijab.
            let iabj: ArrayD<f64> = einsum!("ikab,kj->iabj", &t_t, &z_t);
            let x = permute_to_owned(iabj.view().permuted_axes(IxDyn(&[0, 3, 1, 2])));
            r = r - 0.5 * p_ij(&x);
        }

        // Jacobi update t_new = R / D; increment is the DIIS error vector.
        let t_new = &r / &d;
        let err = &t_new - &t;
        // The test reads the SAME increment the DIIS error vector is built
        // from: the energy alone can sit still while amplitudes still move.
        let amp_resid = ferric_core::linalg::max_abs_or_nan(err.iter());
        if iter > 0 && ccd_converged(d_e, amp_resid) {
            // Reshape spin-orbital t (no2,no2,nv2,nv2) into Array4 stored (i,j,a,b).
            let t2 = t.clone().into_dimensionality::<ndarray::Ix4>().unwrap();
            println!(
                "spin-orbital CCD converged in {} iterations. E_corr = {:.10}",
                iter, e_corr
            );
            return Ok(CcResult {
                correlation_energy: e_corr,
                t1: None,
                t2,
                ladder_route: None,
            });
        }

        let t_flat = t_new
            .view()
            .into_shape_with_order((dim, dim))
            .unwrap()
            .to_owned();
        let err_flat = err
            .view()
            .into_shape_with_order((dim, dim))
            .unwrap()
            .to_owned();
        let t_ext = diis.try_step(&t_flat, &err_flat)?;
        t = t_ext
            .into_shape_with_order(IxDyn(&[no2, no2, nv2, nv2]))
            .unwrap();
    }

    Err(FerricError::Convergence(
        "spin-orbital CCD did not converge".into(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferric_core::basis;
    use ferric_core::mol::Molecule;
    use ferric_core::parallel::ParallelContext;
    use ferric_integrals::basis_bridge::PreparedBasis;
    use ferric_integrals::operator::Operator;
    use ferric_scf::rhf::{solve_rhf, RhfConfig};
    use ferric_scf::screening::SchwarzBounds;

    /// The energy change alone is not convergence: a loop whose energy sits
    /// still while the amplitudes move (or are NaN) must keep iterating. The
    /// base tested `|dE| < 1e-10` only and returned in both cases.
    #[test]
    fn ccd_convergence_needs_the_amplitudes_too() {
        assert!(ccd_converged(1e-12, 1e-9));
        assert!(!ccd_converged(1e-12, 1e-3), "amplitudes still moving");
        assert!(!ccd_converged(1e-12, f64::NAN), "NaN amplitudes");
        assert!(!ccd_converged(1e-6, 1e-12), "energy still moving");
        assert!(!ccd_converged(f64::NAN, 1e-12));
    }

    #[test]
    fn test_ccd_h2_sto3g() {
        let mol = Molecule::parse_xyz("2\nH2\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
        let obs_set = basis::bundled("sto-3g").unwrap();
        let dfbs_set = basis::bundled("cc-pvdz-ri").unwrap();
        let obs = PreparedBasis::new(&mol, &obs_set).unwrap();
        let dfbs = PreparedBasis::new(&mol, &dfbs_set).unwrap();
        let op = Operator::coulomb();

        let ctx = ParallelContext::default();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let rhf_config = RhfConfig::default();
        let rhf = solve_rhf(&ctx, &mol, &obs, op, &bounds, &rhf_config).unwrap();

        let cc_cfg = CcConfig {
            frozen_core: 0,
            max_iter: 50,
            energy_conv: 1e-8,
            ..Default::default()
        };

        let result = ccd(&mol, &obs, &dfbs, op, &rhf, &cc_cfg).unwrap();

        println!("CCD correlation energy: {:.10}", result.correlation_energy);
        // ccd() now delegates to the complete spin-orbital CCD. H2/STO-3G CCD
        // (= CCSD for 2 electrons) is -0.02052453; cc-pVDZ-RI aux adds ~5e-6 RI
        // error. The exact value is gated tightly by `ccd_so_h2_sto3g` below.
        assert!((result.correlation_energy - (-0.02052453)).abs() < 1e-4);
    }

    #[test]
    fn ccd_fails_fast_under_tiny_budget() {
        // M2 size guard: an explicit ~1 KB budget must ERROR before the VVVV
        // ladder allocation. Explicit config budget → no env var touched.
        // cc-pVDZ (nv2=18 → ~1.7 MB VVVV peak) so the tiny budget actually trips
        // (H2/STO-3G's VVVV is only 256 bytes — under even a 1 KB budget).
        let mol = Molecule::parse_xyz("2\nH2\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
        let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
        let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
        let op = Operator::coulomb();
        let ctx = ParallelContext::default();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let rhf = solve_rhf(&ctx, &mol, &obs, op, &bounds, &RhfConfig::default()).unwrap();
        let cc_cfg = CcConfig {
            frozen_core: 0,
            memory_budget_bytes: Some(ferric_core::memory::gib_to_bytes(1e-6)),
            ..Default::default()
        };
        // The driver refuses the amplitudes it returns; the spin-orbital
        // reference refuses its VVVV ladder.
        let driver = ccd(&mol, &obs, &dfbs, op, &rhf, &cc_cfg);
        let reference = ccd_spinorbital(&mol, &obs, &dfbs, op, &rhf, &cc_cfg);
        for (run, term) in [(driver, "t2 over spin orbitals"), (reference, "v_vvvv")] {
            let err = match run {
                Err(e) => e,
                Ok(_) => panic!("CCD should fail fast under tiny budget"),
            };
            let msg = err.to_string();
            assert!(
                msg.contains("CCD") && msg.contains("budget is"),
                "unexpected: {msg}"
            );
            // The plan's breakdown must NAME the terms, not just report a
            // total (a bare "needs X GB" is slow to diagnose).
            assert!(msg.contains("memory plan"), "no plan breakdown: {msg}");
            assert!(msg.contains(term), "breakdown must name {term}: {msg}");
        }
    }

    /// `eri3_ao` must be charged by the guard of the spin-orbital reference
    /// (the driver's own plan is the spin-adapted solver's, whose charge
    /// `cs_ccsd_charge_covers_the_heap` measures).
    ///
    /// The regression: this file's guard charged only the VVVV ladder and
    /// silently omitted the dense AO 3-center tensor, even though the sibling
    /// `ccsd.rs` guard charges exactly that term and `eri3_ao` is live across
    /// every `build_b` below the guard.
    ///
    /// The test does NOT re-derive the plan's arithmetic — doing so would
    /// reintroduce the second-estimator drift this pass removes. Instead it
    /// BISECTS for the smallest budget the guard accepts, then asserts that
    /// figure is larger than `eri3_ao` alone. `eri3_ao`'s size is read off the
    /// basis dimensions (`naux·nbas²·8`), which is a property of the INPUT, not
    /// a restatement of the plan.
    #[test]
    fn ccd_guard_charges_eri3_ao() {
        let mol = Molecule::parse_xyz("2\nH2\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
        let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
        // A deliberately LARGE aux basis: this makes eri3_ao the dominant term,
        // so a guard that omits it is caught by the bisection below.
        let dfbs = PreparedBasis::new(&mol, &basis::bundled("def2-qzvpp-rifit").unwrap()).unwrap();
        let op = Operator::coulomb();
        let ctx = ParallelContext::default();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let rhf = solve_rhf(&ctx, &mol, &obs, op, &bounds, &RhfConfig::default()).unwrap();

        let accepts = |bytes: usize| -> bool {
            let cfg = CcConfig {
                frozen_core: 0,
                max_iter: 1,
                memory_budget_bytes: Some(bytes),
                ..Default::default()
            };
            // Only the guard's verdict matters: a budget error is a REFUSAL,
            // anything else (including a converged/unconverged energy) means
            // the guard let it through.
            match ccd_spinorbital(&mol, &obs, &dfbs, op, &rhf, &cfg) {
                Err(e) => !e.to_string().contains("budget is"),
                Ok(_) => true,
            }
        };

        let eri3_ao_bytes = dfbs.nbasis() * obs.nbasis() * obs.nbasis() * 8;

        // A budget of exactly `eri3_ao_bytes` cannot possibly hold `eri3_ao`
        // PLUS everything else this driver allocates, so a correct guard must
        // refuse it. A guard that never charges `eri3_ao`
        // accepts it. One probe rather than a bisection: each probe is a full
        // CCD driver entry, so the cheap direct contradiction is preferred over
        // ~30 of them.
        assert!(
            !accepts(eri3_ao_bytes),
            "the guard accepted a budget of exactly eri3_ao's own size \
             ({eri3_ao_bytes} bytes) — that tensor is still uncharged"
        );
    }

    /// An AMPLE budget must still run. An over-estimating guard is also a bug:
    /// it refuses jobs that would have fit, and this pass ADDED terms to the
    /// estimate, so the over-count direction needs its own coverage.
    #[test]
    fn ccd_ample_budget_still_runs() {
        let mol = Molecule::parse_xyz("2\nH2\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
        let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
        let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
        let op = Operator::coulomb();
        let ctx = ParallelContext::default();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let rhf = solve_rhf(&ctx, &mol, &obs, op, &bounds, &RhfConfig::default()).unwrap();
        let base = CcConfig {
            frozen_core: 0,
            max_iter: 50,
            energy_conv: 1e-8,
            ..Default::default()
        };
        let unbudgeted = ccd(&mol, &obs, &dfbs, op, &rhf, &base).unwrap();
        let budgeted = ccd(
            &mol,
            &obs,
            &dfbs,
            op,
            &rhf,
            &CcConfig {
                memory_budget_bytes: Some(ferric_core::memory::gib_to_bytes(4.0)),
                ..base
            },
        )
        .expect("4 GiB must be ample for H2/cc-pVDZ CCD");
        // Guards and accounting only: the gate must not perturb the number it
        // gates, to the last bit.
        assert_eq!(
            budgeted.correlation_energy, unbudgeted.correlation_energy,
            "the memory guard changed the energy"
        );
    }

    /// The DIIS amplitude/error history must be charged by the spin-orbital
    /// reference.
    ///
    /// `Diis::step` copies BOTH its arguments into separate ring histories
    /// every call, so a subspace of n holds 2n full `oovv`-shaped tensors —
    /// against the 6 the working-set line already charges. Rather than
    /// guess a discriminating budget, this reconstructs the OTHER
    /// reservations' byte total directly from the basis dimensions (their
    /// formulas are properties of the plan's non-DIIS lines, already pinned
    /// by `ccd_guard_charges_eri3_ao`/`ccd_ample_budget_still_runs`; this
    /// test's job is only to isolate the DIIS term) and bisects a budget
    /// strictly between "holds everything else" and "also holds the ring".
    #[test]
    fn ccd_guard_charges_diis_history() {
        let mol = Molecule::parse_xyz("2\nH2\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
        let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
        let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
        let op = Operator::coulomb();
        let ctx = ParallelContext::default();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let rhf = solve_rhf(&ctx, &mol, &obs, op, &bounds, &RhfConfig::default()).unwrap();

        let nbas = obs.nbasis();
        let naux = dfbs.nbasis();
        let nocc_total = (mol.nelec() as usize) / 2;
        let no = nocc_total; // frozen_core = 0
        let nv = nbas - nocc_total;
        let (no2, nv2) = (2 * no, 2 * nv);
        let oovv_elems = no2.pow(2) * nv2.pow(2);

        // Sum of every plan reservation EXCEPT the DIIS ring (the largest
        // transient, not the sum of transients, per `MemoryPlan::peak_bytes`).
        let eri3_ao = naux * nbas * nbas;
        let b_blocks = naux * (no * nv * 2 + no.pow(2) + nv.pow(2));
        let vvvv = nv2.pow(4);
        let g_abcd = nv2.pow(4); // transient, same size as vvvv
        let oovv_plus_clone = oovv_elems * 2;
        let oooo = no2.pow(4);
        let ovvo = oovv_elems;
        let working_set = oovv_elems * 6;
        let largest_transient = eri3_ao.max(g_abcd);
        let non_diis_elems =
            b_blocks + vvvv + oovv_plus_clone + oooo + ovvo + working_set + largest_transient;
        let non_diis_bytes = non_diis_elems * 8;

        let diis_subspace = 4;
        let diis_bytes = crate::diis_history_elems(oovv_elems, diis_subspace) * 8;

        // Budget holds everything else with room to spare, but less than
        // an eighth of the DIIS ring on top: must be refused once the ring is
        // charged, and would have been ACCEPTED by a guard that omits it.
        // (An eighth of 2 x 4 slots is one vector: less than the two stored
        // chunks the ring charges even on scratch disk, so the disk tier does
        // not fit either.)
        let budget_between = non_diis_bytes + diis_bytes / 8 - 8;

        let cfg = CcConfig {
            frozen_core: 0,
            max_iter: 1,
            diis_subspace,
            memory_budget_bytes: Some(budget_between),
            ..Default::default()
        };
        let refused = match ccd_spinorbital(&mol, &obs, &dfbs, op, &rhf, &cfg) {
            Err(e) => e.to_string().contains("budget is"),
            Ok(_) => false,
        };
        assert!(
            refused,
            "a budget covering every non-DIIS reservation plus only a \
             eighth of the DIIS ring (subspace={diis_subspace}) was \
             accepted — the ring is still uncharged"
        );
    }

    #[test]
    fn ccd_so_h2_sto3g() {
        // ref: CCD(T1=0) = -0.02052453 (= CCSD for H2), exact-integral numpy value.
        // Use a large RI aux (def2-qzvpp-rifit) so the density-fitting error is
        // below the 1e-6 gate; cc-pvdz-ri leaves ~5e-6 RI error for STO-3G H2
        // (see ri_convergence_check_h2), which would falsely fail a correct
        // residual. The hard correctness gate is the exact reference + 1e-6 tol.
        let mol = Molecule::parse_xyz("2\nH2\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
        let obs = PreparedBasis::new(&mol, &basis::bundled("sto-3g").unwrap()).unwrap();
        let dfbs = PreparedBasis::new(&mol, &basis::bundled("def2-qzvpp-rifit").unwrap()).unwrap();
        let op = Operator::coulomb();
        let ctx = ParallelContext::default();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let rhf = solve_rhf(&ctx, &mol, &obs, op, &bounds, &RhfConfig::default()).unwrap();
        let cfg = CcConfig {
            frozen_core: 0,
            max_iter: 100,
            energy_conv: 1e-8,
            ..Default::default()
        };
        let r = ccd_spinorbital(&mol, &obs, &dfbs, op, &rhf, &cfg).unwrap();
        assert!(
            (r.correlation_energy - (-0.02052453)).abs() < 1e-6,
            "got {:.8}",
            r.correlation_energy
        );
    }

    #[test]
    #[ignore]
    fn ri_convergence_check_h2() {
        for aux in [
            "cc-pvdz-ri",
            "def2-tzvpp-rifit",
            "def2-qzvpp-rifit",
            "aug-cc-pvtz-rifit",
        ] {
            let mol = Molecule::parse_xyz("2\nH2\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
            let obs = PreparedBasis::new(&mol, &basis::bundled("sto-3g").unwrap()).unwrap();
            let dfbs = PreparedBasis::new(&mol, &basis::bundled(aux).unwrap()).unwrap();
            let op = Operator::coulomb();
            let ctx = ParallelContext::default();
            let bounds = SchwarzBounds::compute(op, &obs).unwrap();
            let rhf = solve_rhf(&ctx, &mol, &obs, op, &bounds, &RhfConfig::default()).unwrap();
            let cfg = CcConfig {
                frozen_core: 0,
                max_iter: 100,
                energy_conv: 1e-8,
                ..Default::default()
            };
            let r = ccd_spinorbital(&mol, &obs, &dfbs, op, &rhf, &cfg).unwrap();
            println!(
                "aux={:20} E_corr={:.10} (ref -0.02052453, diff {:.2e})",
                aux,
                r.correlation_energy,
                r.correlation_energy - (-0.02052453)
            );
        }
    }

    #[test]
    #[ignore]
    fn ri_convergence_check_h2o() {
        for aux in [
            "cc-pvdz-ri",
            "def2-tzvpp-rifit",
            "aug-cc-pvtz-rifit",
            "def2-qzvpp-rifit",
        ] {
            let mol = Molecule::parse_xyz(
                "3\n\nO 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692\n",
                0,
                1,
            )
            .unwrap();
            let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
            let dfbs = PreparedBasis::new(&mol, &basis::bundled(aux).unwrap()).unwrap();
            let op = Operator::coulomb();
            let ctx = ParallelContext::default();
            let bounds = SchwarzBounds::compute(op, &obs).unwrap();
            let rhf = solve_rhf(&ctx, &mol, &obs, op, &bounds, &RhfConfig::default()).unwrap();
            let cfg = CcConfig {
                frozen_core: 0,
                max_iter: 100,
                energy_conv: 1e-8,
                ..Default::default()
            };
            let r = ccd_spinorbital(&mol, &obs, &dfbs, op, &rhf, &cfg).unwrap();
            println!(
                "aux={:20} E_corr={:.10} (ref -0.21259542, diff {:.2e})",
                aux,
                r.correlation_energy,
                r.correlation_energy - (-0.21259542)
            );
        }
    }

    #[test]
    fn ccd_so_h2o_ccpvdz() {
        // ref: CCD(T1=0) = -0.21259542 (exact-integral value); RI vs exact -> 1e-4.
        // def2-qzvpp-rifit drives the RI error to ~3e-7 (cc-pvdz-ri leaves ~1.4e-4,
        // just over the gate — see ri_convergence_check_h2o); the residual physics
        // is exact (H2 nails the exact value at 1e-6).
        let mol = Molecule::parse_xyz(
            "3\n\nO 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692\n",
            0,
            1,
        )
        .unwrap();
        let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
        let dfbs = PreparedBasis::new(&mol, &basis::bundled("def2-qzvpp-rifit").unwrap()).unwrap();
        let op = Operator::coulomb();
        let ctx = ParallelContext::default();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let rhf = solve_rhf(&ctx, &mol, &obs, op, &bounds, &RhfConfig::default()).unwrap();
        let cfg = CcConfig {
            frozen_core: 0,
            max_iter: 100,
            energy_conv: 1e-8,
            ..Default::default()
        };
        let r = ccd_spinorbital(&mol, &obs, &dfbs, op, &rhf, &cfg).unwrap();
        assert!(
            (r.correlation_energy - (-0.21259542)).abs() < 1e-4,
            "got {:.8}",
            r.correlation_energy
        );
    }

    #[test]
    fn ccd_so_ch4_sto3g() {
        // Third molecule (widens past H2/H2O): CH4/STO-3G, Td symmetry.
        // ref: CCD(T1=0) = -0.07904596471422148, generated via PySCF
        // cc.CCSD with update_amps monkey-patched to zero t1 every
        // iteration (same T1=0 convention as the H2/H2O refs above).
        let mol = Molecule::parse_xyz(
            "5\nmethane Td\nC 0.0 0.0 0.0\nH 0.629118 0.629118 0.629118\n\
             H -0.629118 -0.629118 0.629118\nH -0.629118 0.629118 -0.629118\n\
             H 0.629118 -0.629118 -0.629118\n",
            0,
            1,
        )
        .unwrap();
        let obs = PreparedBasis::new(&mol, &basis::bundled("sto-3g").unwrap()).unwrap();
        let dfbs = PreparedBasis::new(&mol, &basis::bundled("def2-qzvpp-rifit").unwrap()).unwrap();
        let op = Operator::coulomb();
        let ctx = ParallelContext::default();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let rhf = solve_rhf(&ctx, &mol, &obs, op, &bounds, &RhfConfig::default()).unwrap();
        let cfg = CcConfig {
            frozen_core: 0,
            max_iter: 100,
            energy_conv: 1e-8,
            ..Default::default()
        };
        let r = ccd_spinorbital(&mol, &obs, &dfbs, op, &rhf, &cfg).unwrap();
        assert!(
            (r.correlation_energy - (-0.07904596471422148)).abs() < 1e-4,
            "got {:.8}",
            r.correlation_energy
        );
    }

    /// Water in `basis_name` (STO-3G: 7 functions, 6-31G: 13), with its
    /// converged RHF, for the reference-check tests of the `*_on` entries.
    fn reference_check_water(
        basis_name: &str,
    ) -> (ferric_scf::PreparedSystem, ferric_scf::ScfResult) {
        let mol = ferric_core::mol::Molecule::parse_xyz(
            "3\n\nO 0 0 0.117\nH 0 0.757 -0.467\nH 0 -0.757 -0.467\n",
            0,
            1,
        )
        .unwrap();
        let bs = ferric_core::basis::bundled(basis_name).unwrap();
        let sys = ferric_scf::PreparedSystem::new(mol, &bs).unwrap();
        let rhf = sys
            .solve_rhf(&ferric_scf::rhf::RhfConfig::default())
            .unwrap();
        (sys, rhf)
    }

    fn assert_reference_refused<T>(who: &str, r: Result<T, ferric_core::FerricError>) {
        let msg = r.map(|_| ()).unwrap_err().to_string();
        assert!(
            msg.contains("does not belong to this system"),
            "{who}: {msg}"
        );
    }

    #[test]
    fn on_entries_refuse_a_reference_of_another_system() {
        let (small, _) = reference_check_water("sto-3g");
        let (_large, rhf_large) = reference_check_water("6-31g");
        let aux = small
            .prepare_aux(&basis::bundled("cc-pvdz-ri").unwrap())
            .unwrap();
        let cfg = CcConfig::default();
        assert_reference_refused("ccd_on", ccd_on(&aux, &rhf_large, &cfg));
        assert_reference_refused(
            "linlccd_on",
            crate::linlccd::linlccd_on(&aux, &rhf_large, &cfg, crate::linlccd::LadderVariant::Hh),
        );
        assert_reference_refused(
            "ccsd_closed_shell_on",
            crate::ccsd_closed_shell::ccsd_closed_shell_on(&aux, &rhf_large, &cfg),
        );
        assert_reference_refused(
            "u_ccsd_on",
            crate::u_ccsd::u_ccsd_on(&aux, &rhf_large, &cfg),
        );
    }
}
