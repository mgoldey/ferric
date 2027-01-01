//! `RhfState`: one RHF iteration, from the Fock matrix to the next density.

use super::convergence::{
    aufbau_by_design, note_diis_fallback, scf_converged, veto_nonstationary_rhf_exit,
    veto_stalled_energy_diis, AufbauVeto, GradientVeto,
};
use super::jk::RhfJk;
use super::orthogonalizer::add_virtual_level_shift;
use super::{
    apply_fock_hook, lend_scf_jk, rks_fxc_response, scf_trace, stability_rhf, RhfFockHook,
    RhfInputs,
};
use crate::diis::DiisDriver;
use crate::options::KBuilderKind;
use crate::result::{ScfExit, ScfResult, Spin};
use ferric_core::parallel::ParallelContext;
use ferric_core::FerricError;
use ferric_integrals::blas_threads::{opt_in_blas_threads, with_blas_threads};
use ndarray::Array2;

/// The convergence and ladder decision of one RHF iteration.
pub(super) enum RhfGate {
    /// Not converged: update the orbitals and iterate.
    Iterate,
    /// A mixed J/K build would have exited: redo this iteration in f64.
    Redo,
    /// A non-converged exit (diverged or stalled).
    Stop(ScfExit),
    /// Converged with this exit.
    Converged(ScfExit),
}

/// The iteration state of one RHF solve: the density and Fock matrix, DIIS,
/// convergence bookkeeping, and the orbital-update machinery.
pub(super) struct RhfState {
    pub(super) d: Array2<f64>,
    pub(super) f: Array2<f64>,
    /// DIIS commutator scratch, reused across iterations (zero-alloc once
    /// the shapes settle; see [`crate::diis::fds_commutator`]).
    comm_scratch: crate::diis::CommutatorScratch,
    err: Array2<f64>,
    /// Combined DIIS driver. With the default `diis_flavor = Pulay` this is a
    /// pure-Pulay driver whose `step` is byte-identical to `Diis::step`;
    /// ADIIS/EDIIS activate only when a caller opts in.
    pub(super) diis: DiisDriver,
    /// Set once, when ADIIS/EDIIS stalled and was replaced by Pulay (#422).
    diis_fallback: Option<crate::result::DiisFallback>,
    /// Orbital-gradient veto state (`GradientVeto`): notice latch + count.
    grad_veto: GradientVeto,
    /// Non-aufbau veto state (`AufbauVeto`) and its averaging step.
    pub(super) aufbau_veto: AufbauVeto,
    /// True until the first ADIIS/EDIIS history entry has been vetted.
    energy_diis_unchecked: bool,
    /// MOM reference: last accepted occupied MO block (None until armed).
    mom_ref: Option<Array2<f64>>,
    /// Convergence bookkeeping (prev energy, carried ΔP signals, divergence
    /// streak, stall history) — shared across all SCF variants, see
    /// driver::ScfMonitor. ΔP is INFINITY until the first density rebuild so
    /// the gate can never fire on iter 1 (scf_converged / df-jk-noise-floor).
    pub(super) mon: crate::driver::ScfMonitor,
    /// Previous-iteration MO coefficients, needed to build the virtual-block
    /// level shift (a projector onto the prior virtuals). None before the
    /// first solve.
    c_prev: Option<Array2<f64>>,
    /// Orbital energies/MOs from the most recent diagonalization, retained
    /// across iterations so a max_iter exit can still report eps/MOs for the
    /// final density.
    last_eps: Vec<f64>,
    last_c: Array2<f64>,
    /// Trust-region augmented-Hessian state (opt-in; inert when
    /// `config.trah_trigger` is `None`). The undo pair is (C, D).
    pub(super) trah: crate::driver::TrahLoop<(Array2<f64>, Array2<f64>)>,
    /// EXPERIMENTAL auxiliary-curvature TRAH (`config.trah.aux_curvature`).
    /// Built lazily on the first armed TRAH iteration and refreshed to the
    /// current orbitals every step, so that with the flag off (the default)
    /// no auxiliary integrals are ever computed and the exact path is
    /// bit-identical -- see `tests/trah_aux_curvature.rs::trah_aux_off_is_bit_identical`.
    trah_aux: Option<crate::aurora::AuxCurvature>,
    /// AURORA accelerator state. Built lazily at the first accelerated step
    /// (it needs converged-enough MOs and costs an auxiliary integral build),
    /// and never constructed at all when `config.aurora.enabled` is false.
    aurora_state: Option<crate::aurora::AuroraState>,
    aurora_first_step: bool,
    aurora_last_energy: f64,
    /// Bare occupied MO coefficients (C_occ, the lowest `nocc` columns) that
    /// produced the CURRENT `d`, used to drive the O(naux·n²·nocc) DF-K
    /// half-transform instead of the O(naux·n³) density contraction. Since
    /// `D = 2·C_occ·C_occᵀ` and K is linear in D, `K(D) = 2·K(C_occ·C_occᵀ)`; the
    /// factor 2 is applied to the RETURNED K (exact power-of-2, no √2 rounding),
    /// so `build_from_occ(C_occ)` then `×2` reproduces K(D) up to the B-vs-D
    /// reassociation floor only. `None` when no MO-factored density is available:
    /// the initial guess (iter 1, `d` is a raw SAD/hcore density with no C_occ)
    /// and the Fermi-smearing path (`D = C·diag(2f)·Cᵀ` is not a plain rank-nocc
    /// `C·Cᵀ` product). Those iters fall back to the density-based `build`.
    pub(super) d_occ: Option<Array2<f64>>,
    /// Fermi-Dirac smearing state (μ, occupations, entropy) from the most
    /// recent smeared density rebuild; `None` when smearing is off (default).
    /// Used only for optional free-energy trace reporting.
    last_smearing: Option<crate::smearing::Smearing>,
    last_report: Option<crate::result::ConvergenceReport>,
    /// Most recent Thole-damped polarizable-embedding dipoles (None when
    /// `config.polarizable` is off/empty) — threaded into every `ScfResult`
    /// (converged and non-converged exits alike).
    last_induced_dipoles: Option<Array2<f64>>,
}

impl RhfState {
    /// Rank 0's iteration state on every rank, and its energy
    /// ([`crate::driver::hold_root_state`]): F, D, the MOs and orbital
    /// energies, the cached C_occ, and the carried ΔP.
    pub(super) fn hold_root_state(&mut self, ctx: &ParallelContext, energy: f64) -> f64 {
        let mut scalars = [energy, self.mon.dp_rms, self.mon.dp_max];
        let mut arrays = vec![&mut self.f, &mut self.d, &mut self.last_c];
        if let Some(c_occ) = self.d_occ.as_mut() {
            arrays.push(c_occ);
        }
        crate::driver::hold_root_state(ctx, &mut arrays, &mut [&mut scalars, &mut self.last_eps]);
        [_, self.mon.dp_rms, self.mon.dp_max] = scalars;
        scalars[0]
    }

    pub(super) fn new(inp: &RhfInputs<'_, '_>, d: Array2<f64>) -> Self {
        let n = inp.prep.nbasis();
        let config = inp.config;
        RhfState {
            d,
            f: Array2::zeros((n, n)),
            comm_scratch: Default::default(),
            err: Array2::<f64>::zeros((n, n)),
            diis: DiisDriver::new(
                config.diis_flavor,
                config.diis_size,
                config.diis_switch_thresh,
            ),
            diis_fallback: None,
            grad_veto: GradientVeto::default(),
            aufbau_veto: AufbauVeto::default(),
            energy_diis_unchecked: true,
            mom_ref: None,
            mon: crate::driver::ScfMonitor::new(),
            c_prev: None,
            last_eps: Vec::new(),
            last_c: Array2::zeros((n, n)),
            trah: crate::driver::TrahLoop::new(config),
            trah_aux: None,
            aurora_state: None,
            aurora_first_step: true,
            aurora_last_energy: f64::NAN,
            d_occ: None,
            last_smearing: None,
            last_report: None,
            last_induced_dipoles: None,
        }
    }

    /// The energy stage: the electronic energy of the assembled F, then V_xc,
    /// the hook and the solvent terms folded into F with their energies.
    ///
    /// Electronic energy BEFORE adding V_xc (V_xc is one-body in F but E_xc
    /// is its own integral) and BEFORE adding the COSMO reaction field (same
    /// reasoning: E_cosmo = ½ q·v is its own closed-form energy expression,
    /// not the trace of D against V_reaction — see crate::cosmo module docs
    /// and the PySCF cross-check in its `energy_elec`/`get_veff` split, where
    /// `e_solvent` is added directly to the total rather than folded into the
    /// ½Tr[D·vhf] term).
    pub(super) fn energy(
        &mut self,
        inp: &RhfInputs<'_, '_>,
        jk: &mut RhfJk<'_>,
        e_xc_joined: Option<f64>,
        hook: Option<&mut RhfFockHook<'_>>,
        phases: &mut ferric_core::timing::PhaseAccumulator,
    ) -> Result<f64, FerricError> {
        let (d, f) = (&self.d, &mut self.f);
        let env = inp.env;
        let energy_t = phases.begin("energy_trace");
        let e_elec_no_xc: f64 = 0.5 * (d * &(&env.h + &*f)).sum();
        // The anchored long-range route's energy (0 elsewhere).
        let e_elec_no_xc = e_elec_no_xc + jk.lr_e_corr;
        phases.stop(energy_t);
        let xc_t = phases.begin(if e_xc_joined.is_some() {
            "xc_fold"
        } else {
            "xc_digest"
        });
        let e_xc = if let Some(e) = e_xc_joined {
            // V_xc was digested alongside J (see `jxc_overlap`); this is the
            // `*f += &vxc` the sequential `add_xc*` would do here.
            *f += &jk.vxc_buf;
            e
        } else if let Some(x) = jk.xc_contrib.as_ref() {
            // Occupied-factored density pass when `d_occ` caches the C_occ of
            // the current D = 2·C_occ·C_occᵀ (None under smearing / on the
            // first iteration); the XC side re-checks the pair and falls back
            // to the dense D when they disagree.
            match self.d_occ.as_ref() {
                Some(c_occ) => x.add_xc_occ(d, c_occ, f),
                None => x.add_xc(d, f),
            }
        } else if let Some(ix) = jk.inj_xc.as_mut() {
            let (e, v) = ix.build(d)?;
            if v.dim() != f.dim() {
                return Err(FerricError::General(format!(
                    "solve_rhf_injected: XcBuilder returned V_xc of shape {:?}, expected {:?}",
                    v.dim(),
                    f.dim()
                )));
            }
            *f += &v;
            e
        } else {
            0.0
        };
        // Caller-supplied term (`solve_rhf_with_hook`): like V_xc, its
        // potential goes into F and its energy is a standalone term outside
        // the ½Tr[D(h + F)] trace. `None` adds nothing.
        let e_hook = apply_fock_hook(hook, d, f)?;
        phases.stop(xc_t);

        // COSMO + IEF-PCM reaction fields: density-dependent, recomputed every
        // iteration and folded into F (unlike `external_potential`, folded into
        // `h` once before the loop); their energies are standalone terms, NOT
        // part of the ½Tr[D·(H+F)] trace (PySCF's e_solvent convention). See
        // driver::solvent_terms for the full derivation notes; a vacuum run
        // (both None) is byte-identical to a solvation-less build.
        let solvent_t = phases.begin("solvent_terms");
        let (e_cosmo, e_pcm, e_pol, iter_induced_dipoles) = crate::driver::solvent_terms(
            inp.mol,
            inp.prep,
            inp.config,
            env.cosmo_cavity.as_ref(),
            env.pcm_ctx.as_ref(),
            env.polarizable_site_basis.as_ref(),
            d,
            &mut [f],
        )?;
        phases.stop(solvent_t);
        self.last_induced_dipoles = iter_induced_dipoles;

        Ok(e_elec_no_xc + e_xc + e_hook + e_cosmo + e_pcm + e_pol + env.vnn)
    }

    /// The commutator stage: the DIIS error `e = FDS − SDF` into `err`, this
    /// iteration's convergence report, trace line, run-log record and verbose
    /// line. Returns `err_max`.
    pub(super) fn measure(
        &mut self,
        inp: &RhfInputs<'_, '_>,
        jk: &RhfJk<'_>,
        iter: usize,
        energy: f64,
        phases: &mut ferric_core::timing::PhaseAccumulator,
    ) -> f64 {
        let config = inp.config;
        let s = &inp.env.s;
        // e = FDS − SDF = G − Gᵀ (F, D, S symmetric). With the cached C_occ
        // of the current D = 2·C_occ·C_occᵀ (`d_occ`, the same cache DF-K
        // and the XC pass use) G = 2 (F C_occ)(S C_occ)ᵀ costs n²·nocc;
        // without it (the guess density on iteration 1, Fermi smearing)
        // G = (F D) S. Fixed tiles on the rayon pool: the same bits at any
        // thread count.
        let commutator_t = phases.begin("diis_commutator");
        crate::diis::fds_commutator(
            &self.f,
            s,
            &self.d,
            self.d_occ.as_ref().map(|c| (c, 2.0)),
            &mut self.comm_scratch,
            &mut self.err,
        );
        phases.stop(commutator_t);

        let err = &self.err;
        let mon = &self.mon;
        let de = mon.signals(energy).de;
        let err_max = err.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
        // RMS commutator (‖FDS−SDF‖_F / sqrt(size)) — a diagnostic, NOT a gate.
        let grad_rms = {
            let n = (err.len() as f64).max(1.0);
            (err.iter().map(|v| v * v).sum::<f64>() / n).sqrt()
        };

        self.last_report = Some(crate::result::ConvergenceReport {
            iteration: iter,
            de,
            dp_rms: mon.dp_rms,
            dp_max: mon.dp_max,
            err_max,
            energy_conv: config.energy_conv,
            density_conv: config.density_conv,
            density_max_conv: config.density_max_conv,
            de_noise_floor: crate::noise_floor::floor_for_config(
                config,
                energy.abs(),
                inp.prep.nbasis(),
                jk.incremental_direct,
            ),
            diis_fallback: self.diis_fallback,
            gradient_vetoes: self.grad_veto.record(),
            non_aufbau_refusals: self.aufbau_veto.record(),
            one_step_energy_drop: None,
        });

        if scf_trace() {
            eprintln!(
                "SCF iter={iter:4}  E={energy:.12}  dE={de:.3e}  \
                 dp_rms={:.3e}  dp_max={:.3e}  \
                 |g|_rms={grad_rms:.3e}  err_max={err_max:.3e}",
                mon.dp_rms, mon.dp_max
            );
        }
        let label = if jk.xc_contrib.is_some() || jk.inj_xc.is_some() {
            "rks"
        } else {
            "rhf"
        };
        crate::driver::log_scf_iter(
            inp.ctx,
            config,
            (label, "SCF"),
            iter,
            (energy, de),
            mon,
            err_max,
            Some(grad_rms),
        );
        err_max
    }

    /// [`AufbauVeto::apply`] on this iteration's Fock matrix and density. Not
    /// where the occupation is non-aufbau by choice ([`aufbau_by_design`]).
    fn veto_non_aufbau(
        &mut self,
        inp: &RhfInputs<'_, '_>,
        conv_exit: Option<ScfExit>,
        iter: usize,
    ) -> Result<Option<ScfExit>, FerricError> {
        let config = inp.config;
        if !aufbau_by_design(config) {
            return Ok(conv_exit);
        }
        let (f, d) = (&self.f, &self.d);
        let drop_and_tol = || {
            let (eps, _) = inp.diag.run(f)?;
            let tol = crate::result::stationarity_tol(
                config.energy_conv,
                config.density_conv,
                f.nrows(),
                crate::result::eps_span(&eps),
            ) + crate::result::roothaan_drop_rounding(f, d);
            let drop = crate::result::roothaan_model_drop(&eps, inp.nocc, 2.0, f, d);
            Ok((drop, tol))
        };
        self.aufbau_veto.apply(
            conv_exit,
            drop_and_tol,
            iter,
            "RHF",
            inp.ctx.is_root(),
            &mut self.last_report,
        )
    }

    /// The convergence and ladder decision.
    ///
    /// Density change primary, energy change as a loose bound (ferric's rule;
    /// see `scf_converged`), NOT the DIIS commutator. Under RI-J/RI-JK the
    /// commutator parks on a naux-dependent noise floor and never drains; ΔP
    /// does (MEASURED), so we gate on ΔP and treat the commutator as
    /// diagnostic only. ΔP is INFINITY until the first density rebuild (iter
    /// 1), so the `iter > 1` guard below is belt-and-suspenders on top. A
    /// COSX grid schedule closes the gate until the production grid defines
    /// both this density and its ΔD/ΔE (see `crate::cosx_schedule`).
    pub(super) fn gate(
        &mut self,
        inp: &RhfInputs<'_, '_>,
        jk: &mut RhfJk<'_>,
        (iter, jk_ladder): (usize, &crate::jk_ladder::JkLadder),
        energy: f64,
        err_max: f64,
    ) -> Result<RhfGate, FerricError> {
        let config = inp.config;
        let is_root = inp.ctx.is_root();
        let sig = self.mon.signals(energy);
        let last = self.mon.is_last(config, (iter, config.max_iter), err_max);
        let density_conv = crate::density_target::in_force(config, last);
        let conv_exit = crate::cosx_schedule::gate(
            &mut jk.cosx_sched,
            iter,
            sig.dp_max,
            scf_converged(
                sig,
                config.energy_conv,
                density_conv,
                config.density_max_conv,
            ),
        );
        let (conv_exit, fallback) =
            veto_stalled_energy_diis(conv_exit, &mut self.diis, err_max, iter, config.diis_flavor);
        note_diis_fallback(
            fallback,
            iter,
            is_root,
            &mut self.diis_fallback,
            &mut self.last_report,
        );
        let conv_exit = veto_nonstationary_rhf_exit(
            &mut self.grad_veto,
            conv_exit,
            &mut self.diis,
            inp.x,
            &self.err,
            iter,
            density_conv,
            is_root,
            &mut self.last_report,
        );
        let conv_exit = self.veto_non_aufbau(inp, conv_exit, iter)?;
        // A converged exit after a mixed J/K build is refused: this iteration
        // is redone in f64 at the same density, from a clean DIIS history and
        // with ΔP/ΔE invalidated (see `crate::jk_ladder::JkExit`).
        let conv_exit = match jk_ladder.veto_mixed_exit(conv_exit) {
            crate::jk_ladder::JkExit::Proceed(c) => c,
            crate::jk_ladder::JkExit::RedoInF64 => {
                self.diis.reset();
                self.mon.invalidate_deltas();
                return Ok(RhfGate::Redo);
            }
        };

        // Divergence: energy climbing for consecutive iters (see ScfMonitor).
        if self.mon.diverging(energy, config.divergence_tol) {
            if scf_trace() {
                eprintln!(
                    "SCF diverged at iter={iter}: dE={:.3e} > tol for 3 iters",
                    energy - self.mon.prev_e
                );
            }
            return Ok(RhfGate::Stop(ScfExit::Diverged));
        }

        // Stall: running-min err_max over a window stopped falling. Robust to
        // oscillation (a wide-band limit cycle has net-zero running-min change).
        // Only fires above the 1e-4 floor — below it the ΔD stopping test decides.
        if self.mon.stalled(err_max, config.stall_window) && conv_exit.is_none() {
            if scf_trace() {
                let w = config.stall_window.unwrap_or(0);
                eprintln!("SCF stalled at iter={iter}: err_max={err_max:.3e} (no progress over {w} iters)");
            }
            return Ok(RhfGate::Stop(ScfExit::Stalled));
        }
        Ok(match conv_exit {
            Some(exit) if iter > 1 => {
                crate::density_target::note_accepted(config, self.last_report.as_mut(), is_root);
                RhfGate::Converged(exit)
            }
            _ => RhfGate::Iterate,
        })
    }

    /// Finalization at a converged exit: the f64 V_xc, a fresh
    /// diagonalization, the one-step stationarity check, the opt-in
    /// stability analysis and COSX final-grid pass, the gradient hand-off,
    /// and the result.
    pub(super) fn converged(
        mut self,
        inp: &RhfInputs<'_, '_>,
        jk: &mut RhfJk<'_>,
        exit: ScfExit,
        energy: f64,
        iter: usize,
    ) -> Result<ScfResult, FerricError> {
        let (ctx, config, nocc) = (inp.ctx, inp.config, inp.nocc);
        // Report Fermi level / entropy / Mermin free energy when smearing
        // is active (trace-gated; `energy` is the smeared internal energy,
        // the free energy is E − σ·S).
        if scf_trace() {
            if let (Some(sigma), Some(sm)) = (config.smearing_sigma, self.last_smearing.as_ref()) {
                eprintln!(
                    "SCF converged with Fermi smearing σ={sigma:.3e} Ha: \
                     μ={:.6} Ha, S={:.4e} k_B, E_free=E−σS={:.10} Ha",
                    sm.mu,
                    sm.entropy,
                    energy - sigma * sm.entropy
                );
            }
        }
        let (d, mut f) = (self.d, self.f);
        // A converged SCF returns an f64 V_xc (see `XcContribution::refine_last_to_f64`).
        if let Some(x) = jk.xc_contrib.as_ref() {
            x.refine_last_to_f64(&mut f);
        }
        let (orb_e, c) = inp.diag.run(&f)?;
        if let Some(rep) = self.last_report.as_mut() {
            rep.one_step_energy_drop = aufbau_by_design(config)
                .then(|| crate::result::roothaan_model_drop(&orb_e, nocc, 2.0, &f, &d));
            if let Some(drop) = rep.one_step_energy_drop {
                let tol = crate::result::stationarity_tol(
                    config.energy_conv,
                    config.density_conv,
                    f.nrows(),
                    crate::result::eps_span(&orb_e),
                ) + crate::result::roothaan_drop_rounding(&f, &d);
                crate::result::warn_if_non_stationary("RHF", drop, tol, ctx.is_root());
            }
        }
        let density_alpha = 0.5 * &d;
        // A state that does not fill the lowest orbitals of its own F (MOM)
        // returns its occupied orbitals first, as UHF does. A
        // symmetry-blocked run keeps its eigenpairs (their irrep labels are
        // recorded by column; MOM is refused there).
        let (orb_e, c) = if inp.diag.is_blocked() {
            (orb_e, c)
        } else {
            crate::uhf::exit_mos_building_density(
                (orb_e, c),
                crate::uhf::ExitSpin {
                    f: &f,
                    s: &inp.env.s,
                    x: inp.x,
                    d: &density_alpha,
                    d_occ: self.d_occ.as_ref(),
                },
            )?
        };
        crate::driver::warn_if_rss_over_at_stage(
            "RHF",
            "converged",
            inp.env.ooc_budget,
            jk.df_k
                .as_ref()
                .map(crate::df_k::DfK::resident_tensor_bytes),
        );

        // ── Opt-in internal stability analysis (RHF/RKS singlet) ─────
        // Runs ONLY at a converged exit and ONLY when the flag is set;
        // with `check_stability = false` (the default) nothing below is
        // constructed, so this branch is bit-identical to a build with
        // no stability support. Diagnostic: it warns, it never Errs.
        let (stability, stability_external) = if config.check_stability {
            let xc = jk.xc_contrib.as_deref();
            let jk_response = lend_scf_jk(
                jk.df_j.as_mut(),
                jk.df_k.as_mut(),
                jk.direct_j.as_mut(),
                jk.direct_k.as_mut(),
            );
            stability_rhf(
                ctx,
                inp.mol,
                inp.prep,
                inp.bounds,
                config,
                &c,
                &f,
                &d,
                nocc,
                xc,
                inp.k_mix,
                inp.env.ooc_budget,
                (inp.rsh_response, jk_response.as_ref()),
            )
        } else {
            (None, None)
        };
        // COSX final-grid pass (opt-in, `CosxConfig::final_grid`):
        // `k_buf` holds K_scf(d) from this iteration's build, so only
        // the final grid is built here.
        let (energy, cosx_final) = match (inp.route.pluggable_k, config.cosx.final_grid.as_ref()) {
            (Some(KBuilderKind::Cosx), Some(fg)) => {
                let rec = crate::cosx_k::run_final_pass(
                    ctx,
                    inp.mol,
                    inp.prep,
                    &crate::fock_assembly::cosx_config_for_scf(&config.cosx, inp.bounds)?,
                    fg,
                    inp.env.ooc_budget,
                    energy,
                    &[(&d, &jk.k_buf, -0.25 * inp.k_mix.sr)],
                    // RIJCOSX: `j_buf` holds the fitted J(d) of the same build.
                    jk.df_j.is_some().then_some(crate::cosx_k::FinalPassJ {
                        d_total: &d,
                        j_scf: &jk.j_buf,
                        bounds: inp.bounds,
                        thresh: config.integral_thresh,
                    }),
                )?;
                (rec.e_final, Some(rec))
            }
            _ => (energy, None),
        };
        crate::raw_handoff::keep_for_gradient(
            config,
            ctx,
            inp.mol,
            inp.prep,
            &mut jk.df_j,
            inp.route.df_jk_route.as_ref(),
            &[nocc],
        );
        Ok(ScfResult {
            pcm: inp.config.pcm.clone(),
            xc_grids: None,
            guess_basis: None,
            spin: Spin::Restricted,
            energy,
            density_total: d,
            density_alpha,
            density_beta: None,
            mos_alpha: c,
            mos_beta: None,
            eps_alpha: orb_e,
            eps_beta: None,
            fock_alpha: f,
            fock_beta: None,
            converged: true,
            exit,
            iterations: iter,
            computed_quartets: jk.total_quartets,
            induced_dipoles: self.last_induced_dipoles,
            stability,
            stability_external,
            df_jk: inp.route.df_jk_route.clone(),
            rohf_spin_focks: None,
            xc: None,
            cosx_final,
            cosx_schedule: crate::cosx_schedule::record(&jk.cosx_sched),
            rsh_lr: jk.rsh_lr.as_ref().map(crate::rsh_lr::RshLr::full_record),
            convergence: self.last_report,
            precision: Default::default(),
            relativistic: None,
        })
    }

    /// Finalization at every non-converged exit (MaxIter / Stalled /
    /// Diverged): the best-effort density, MOs and Fock, so a ladder can
    /// carry them forward. The converged path re-diagonalizes fresh instead
    /// (see [`Self::converged`]).
    pub(super) fn nonconverged(
        self,
        inp: &RhfInputs<'_, '_>,
        jk: &RhfJk<'_>,
        (exit, energy, iter): (ScfExit, f64, usize),
        cosx_schedule: Option<crate::cosx_schedule::CosxScheduleRecord>,
    ) -> ScfResult {
        let d = &self.d;
        ScfResult {
            pcm: inp.config.pcm.clone(),
            xc_grids: None,
            guess_basis: None,
            spin: Spin::Restricted,
            energy,
            density_total: d.clone(),
            density_alpha: d * 0.5,
            density_beta: None,
            mos_alpha: self.last_c.clone(),
            mos_beta: None,
            eps_alpha: self.last_eps.to_vec(),
            eps_beta: None,
            fock_alpha: self.f.clone(),
            fock_beta: None,
            converged: false,
            iterations: iter,
            exit,
            computed_quartets: jk.total_quartets,
            induced_dipoles: self.last_induced_dipoles,
            // Non-converged exits (MaxIter/Stalled/Diverged) are never checked:
            // stability is a property of a STATIONARY point, and these are not
            // stationary. `None` = not checked, as documented on the field.
            stability: None,
            stability_external: None,
            df_jk: inp.route.df_jk_route.clone(),
            rohf_spin_focks: None,
            xc: None,
            cosx_final: None,
            cosx_schedule,
            rsh_lr: jk.rsh_lr.as_ref().map(crate::rsh_lr::RshLr::full_record),
            convergence: self.last_report,
            precision: Default::default(),
            relativistic: None,
        }
    }

    /// Install new MOs `c_new` (the TRAH, AURORA and Newton steps): bare
    /// C_occ for the next DF-K half-transform, D = 2·C_occ·C_occᵀ with its ΔP
    /// recorded for the next convergence test, and the level-shift
    /// projector's previous MOs. Those steps never smear, so D is always a
    /// plain rank-nocc C·Cᵀ.
    fn take_orbitals(&mut self, inp: &RhfInputs<'_, '_>, c_new: Array2<f64>) {
        let nocc = inp.nocc;
        let c_occ = c_new.slice(ndarray::s![.., ..nocc]);
        self.d_occ = Some(c_occ.to_owned());
        let d_new = with_blas_threads(opt_in_blas_threads(), || 2.0 * c_occ.dot(&c_occ.t()));
        self.mon.record_density_change(&d_new, &self.d);
        self.d.assign(&d_new);
        self.last_c = c_new;
        if inp.effective_level_shift > 0.0 {
            self.c_prev = Some(self.last_c.clone());
        }
    }

    /// The second-order orbital updates, in precedence order: TRAH, AURORA,
    /// Newton. Returns `true` when one of them updated the orbitals (or a
    /// TRAH rejection restored them), so the iteration skips DIIS.
    pub(super) fn second_order_step(
        &mut self,
        inp: &RhfInputs<'_, '_>,
        jk: &mut RhfJk<'_>,
        iter: usize,
        energy: f64,
        err_max: f64,
    ) -> Result<bool, FerricError> {
        let (trah_took_step, trah_after_rejection, trah_collapsed) =
            self.trah_step(inp, jk, iter, energy, err_max)?;
        if trah_took_step {
            return Ok(true);
        }
        // TRAH did not step this iteration (not run, or ran and declined): the
        // iteration goes to AURORA/Newton/DIIS. Counted here, not at the gate, so a
        // decline right after a rejection is seen too.
        crate::trah::note_handoff_if_after_rejection(trah_after_rejection, trah_collapsed);
        if self.aurora_step(inp, jk, iter, energy, err_max)? {
            return Ok(true);
        }
        self.newton_step(inp, jk, iter, err_max)
    }

    /// ── Trust-region augmented-Hessian (TRAH) update, RHF/RKS ──
    ///
    /// Opt-in via `config.trah_trigger`. When `None` (the default) every line
    /// below is skipped and the iteration is bit-identical to a build with no
    /// TRAH support — the TRAH state is `None`, so this whole step collapses
    /// to one `Option` test. Proven by `tests/trah_off_is_bit_identical.rs`.
    ///
    /// The gates match the Newton path exactly (iter > 3 so `last_c` is a real
    /// MO set; ω = 0: the matvec can take the SR/LR exchange response
    /// (`rsh_response`), but TRAH has not been enabled or anchored for a
    /// range-separated reference; its matvec takes J/K from the SCF's own
    /// builders, as the Newton step does (`lend_scf_jk`); no meta-GGA: TRAH's
    /// auxiliary curvature model is not anchored for the τ kernel). Anything
    /// outside those gates keeps DIIS, for the same reasons documented on the
    /// Newton step.
    ///
    /// # The two-phase structure
    ///
    /// Phase 1 (ρ): `energy` is, right now, the actual energy at the density
    /// produced by the PREVIOUS TRAH step. That is exactly what ρ needs, and
    /// it is free — no speculative Fock build. If the verdict is Rejected,
    /// the orbitals and density are restored from the undo pair and the
    /// iteration re-steps from the restored point at the contracted radius.
    ///
    /// Phase 2 (step): solve the level-shifted AH equations inside the
    /// current radius and apply the rotation.
    ///
    /// Returns `(took_step, after_rejection, collapsed)`.
    fn trah_step(
        &mut self,
        inp: &RhfInputs<'_, '_>,
        jk: &mut RhfJk<'_>,
        iter: usize,
        energy: f64,
        err_max: f64,
    ) -> Result<(bool, bool, bool), FerricError> {
        let config = inp.config;
        let nocc = inp.nocc;
        // Armed below the trigger -- OR once TRAH has ENGAGED, until it declines
        // a step as worthless or its radius collapses. A step may legitimately
        // RAISE err_max (a hard-case escape moves along negative curvature,
        // away from a stationary point). Re-deciding on err_max alone handed
        // the next iteration to DIIS, which, with a history built at the
        // saddle, walked straight back into it: tail-mode TRAH cycled to
        // max_iter on N2/cc-pVDZ (pinned in `tests/trah_hard_case.rs`).
        // Keying on "a step is pending" closed that only for accepted steps:
        // a REJECTION consumes the pending prediction, so the restored point
        // (err_max still above the trigger) went to DIIS. Measured on
        // CoH/def2-SVP UHF (`tests/saddle_repair_compare.rs`), that threw a
        // 100 mHa escape back onto the saddle. Pinned by the N2/STO-3G RHF and
        // O2/STO-3G UHF hand-off-after-rejection cases in `trah_hard_case.rs`.
        let trah_armed = config
            .trah_trigger
            .is_some_and(|t| err_max < t || self.trah.engaged)
            && iter > 3
            && inp.k_mix.omega == 0.0
            && !crate::rohf::xc_is_metagga(config.xc.as_deref());
        let arm = self.trah.arm(trah_armed);
        let mut trah_took_step = false;
        if arm.runs {
            // Phase 1: score the pending step, if any.
            let verdict = self.trah.assess(energy, iter, |rho| {
                crate::trah::note_rho_rhf(rho);
                crate::trah::log_rho_rhf(rho);
            });
            if verdict == Some(crate::trah::TrahVerdict::Rejected) {
                if let Some((c_undo, d_undo)) = self.trah.reject(iter) {
                    // Undo: MOs and density go back to the pre-step point. The
                    // density change is RECORDED (not silently swapped) so the
                    // convergence monitor sees the real motion — an undo that
                    // hid itself from `dp_rms` could let the loop "converge" on
                    // a density it had just thrown away.
                    self.mon.record_density_change(&d_undo, &self.d);
                    self.d.assign(&d_undo);
                    self.last_c = c_undo;
                    self.d_occ = Some(self.last_c.slice(ndarray::s![.., ..nocc]).to_owned());
                    if inp.effective_level_shift > 0.0 {
                        self.c_prev = Some(self.last_c.clone());
                    }
                }
                // The rejected iteration must skip DIIS (as the Phase 2 comment
                // below says, and as the UHF loop does): `f` here is the Fock
                // of the density just discarded. Falling through let DIIS
                // extrapolate from its own history and overwrite the restored
                // density -- on N2/STO-3G from the core guess one rejection
                // threw TRAH back to its first step's saddle, it retraced the
                // same path deterministically, and was rejected again.
                trah_took_step = true;
            }

            // Phase 2: step from the (possibly restored) point.
            //
            // After a REJECTION we do not step this iteration: `f` was built
            // from the density we just discarded, so an MO-basis Fock formed
            // from it would be a gradient at the wrong point. The loop
            // continues, rebuilds F from the restored density, and steps on
            // the NEXT iteration at the already-contracted radius. That costs
            // one Fock build per rejection and is why rejection is not free.
            //
            // The pending assessment was consumed by `assess` above, so the
            // skipped iteration records nothing and the next ρ is formed from a
            // matched (energy_before, predicted) pair — not from a stale one.
            if verdict != Some(crate::trah::TrahVerdict::Rejected) {
                trah_took_step = self.trah_phase2(inp, jk, iter, energy)?;
            }
        }
        Ok((trah_took_step, arm.after_rejection, arm.collapsed))
    }

    /// TRAH phase 2: the trust-region step from the current orbitals, or a
    /// decline when the model predicts nothing worth taking. Returns whether
    /// the orbitals moved.
    fn trah_phase2(
        &mut self,
        inp: &RhfInputs<'_, '_>,
        jk: &mut RhfJk<'_>,
        iter: usize,
        energy: f64,
    ) -> Result<bool, FerricError> {
        let (config, nocc, k_mix) = (inp.config, inp.nocc, inp.k_mix);
        let c_cur = self.last_c.clone();
        let f_mo = c_cur.t().dot(&self.f).dot(&c_cur);

        // The f_xc response on the SCF's screened grid, as the Newton
        // step builds it (`rohf::restricted_fxc_response`).
        let fxc_storage = jk
            .xc_contrib
            .as_deref()
            .map(|x| rks_fxc_response(x, (inp.mol, inp.prep, config), &self.d))
            .transpose()?;
        let fxc_ref: Option<&crate::rohf_newton::FxcResponse<'_>> = fxc_storage.as_deref();

        let inputs = crate::rhf_newton::RhfNewtonInputs {
            prep: inp.prep,
            bounds: inp.bounds,
            c: &c_cur,
            f_mo: &f_mo,
            nocc,
            k_mix_sr: if jk.xc_contrib.is_some() {
                k_mix.sr
            } else {
                1.0
            },
            rsh: inp.rsh_response,
            fxc: fxc_ref,
            thresh: config.integral_thresh,
            ooc_budget: inp.env.ooc_budget,
        };
        let radius = self
            .trah
            .state
            .as_ref()
            .map(|s| s.radius())
            .expect("trah_state is Some inside the armed branch");
        let ks = jk.xc_contrib.is_some();
        // The same SCF builders the Newton step lends (`lend_scf_jk`).
        let jk_response = lend_scf_jk(
            jk.df_j.as_mut(),
            jk.df_k.as_mut(),
            jk.direct_j.as_mut(),
            jk.direct_k.as_mut(),
        );
        let (c_new, step) = crate::trah::rhf_trah_step_dispatch(
            inp.ctx,
            &mut self.trah_aux,
            (inp.mol, inp.prep, c_cur.view(), nocc),
            (config, ks.then_some(k_mix.sr)),
            &inputs,
            jk_response.as_ref(),
            radius,
        )?;
        // Decline a step the model says is worthless. Once the orbital
        // gradient is converged the quadratic model predicts a change
        // below what the energy can resolve, and rho becomes numerical
        // noise over a vanishing denominator (measured on RKS/PBE
        // water: pred=-1.4e-15, actual=+2.7e-9, rho=-1.9e6). Stepping
        // there cannot help and costs two Fock builds per cycle -- see
        // `TrahConfig::predicted_min`. A declined step falls through to
        // DIIS in this same iteration, as the UHF loop does: DIIS moves
        // the density from this F and records the real change, so the
        // next iteration's convergence test MEASURES the state instead
        // of seeing an unchanged density (`tests/trah_rks_null_step.rs`
        // pins the guard; `tests/trah_rks_null_step_is_measured.rs`
        // pins that a decline cannot declare convergence).
        if step.predicted.abs() < config.trah.predicted_min {
            crate::trah::note_trah_null_step_declined();
            self.trah.engaged = false;
            if scf_trace() {
                eprintln!(
                    "TRAH iter={iter}: predicted |{:.3e}| < {:.0e}, \
                     nothing left to gain -- deferring to DIIS",
                    step.predicted, config.trah.predicted_min
                );
            }
            if let Some(st) = self.trah.state.as_mut() {
                st.clear_pending();
            }
            self.trah.undo = None;
            // No step is taken, so the DIIS path takes this iteration and
            // writes the density change. No zero change is recorded here:
            // `record_density_change` is a setter, and a zero written by a
            // step that did not move the density would let the NEXT
            // iteration pass the density test at an unchanged density
            // whatever the orbital gradient (#315: converged 4.4e-7 Ha above
            // DIIS with `predicted_min` 1e-6).
            return Ok(false);
        }
        if scf_trace() {
            eprintln!(
                "TRAH iter={iter}: ‖κ‖={:.3e} Δ={:.3e} μ={:.3e} α={:.1} \
             ΔE_pred={:.3e} solves={} boundary={}",
                step.norm,
                radius,
                step.level_shift,
                step.alpha,
                step.predicted,
                step.shift_iterations,
                step.on_boundary
            );
        }

        // Save the pre-step point so a rejection can undo it exactly.
        if crate::trah::trah_rho_trace() {
            let dnorm = self.d.iter().map(|x| x * x).sum::<f64>().sqrt();
            let cnorm = c_cur.iter().map(|x| x * x).sum::<f64>().sqrt();
            let gnorm = {
                let gm = f_mo.slice(ndarray::s![nocc.., ..nocc]);
                gm.iter().map(|x| x * x).sum::<f64>().sqrt()
            };
            eprintln!(
                "TRAH-STEP-TRACE: iter={iter} E_at_step={energy:.12} \
             |D|={dnorm:.12} |C|={cnorm:.12} |g_ov|={gnorm:.6e} \
             |kappa|={:.6e} pred={:.6e} mu={:.6e} alpha={:.1}",
                step.norm, step.predicted, step.level_shift, step.alpha
            );
        }
        self.trah.undo = Some((c_cur, self.d.clone()));
        if let Some(st) = self.trah.state.as_mut() {
            st.record_step(energy, &step);
        }
        crate::trah::note_trah_step();
        self.trah.engaged = true;
        self.take_orbitals(inp, c_new);
        Ok(true)
    }

    /// ── AURORA auxiliary-curvature update, RHF/RKS ──
    ///
    /// Opt-in (config.aurora.enabled, default false). Replaces the DIIS
    /// extrapolation with a quasi-Newton orbital rotation whose curvature
    /// comes from an independent STO-3G auxiliary model, corrected by a
    /// transported L-BFGS history of exact target secants (arXiv:2608.07354).
    ///
    /// Tried BEFORE the Newton step so the two are mutually exclusive and the
    /// precedence is explicit; with `enabled: false` the condition is a
    /// single bool test and every existing code path is unchanged.
    ///
    /// Like the Newton step, this bypasses DIIS and the Fock diagonalization,
    /// so it updates `d`, `d_occ`, `last_c` and records the density change
    /// for the next iteration's convergence test itself. The auxiliary model
    /// carries Coulomb + exact-exchange curvature but no
    /// exchange-correlation curvature (the paper's `D_k^xc` is named but
    /// never defined). On references with little or no exact exchange the
    /// model therefore understates the curvature and the step overshoots, so
    /// those stay on DIIS unless explicitly opted in. See
    /// `aurora::AuroraConfig`.
    fn aurora_step(
        &mut self,
        inp: &RhfInputs<'_, '_>,
        jk: &RhfJk<'_>,
        iter: usize,
        energy: f64,
        err_max: f64,
    ) -> Result<bool, FerricError> {
        let (config, nocc) = (inp.config, inp.nocc);
        let aurora_ax = if jk.xc_contrib.is_some() {
            inp.k_mix.sr
        } else {
            1.0
        };
        let aurora_exchange_ok = config.aurora.allow_low_exchange_ks
            || aurora_ax >= crate::aurora::MIN_VALIDATED_EXCHANGE_FRACTION;
        let use_aurora = config.aurora.enabled
            && iter > 1
            && nocc > 0
            && nocc < inp.prep.nbasis()
            && aurora_exchange_ok
            && (config.aurora.trigger <= 0.0 || err_max < config.aurora.trigger);
        if !use_aurora {
            return Ok(false);
        }
        // `last_c` holds the MOs that produced the current density `d`; it is
        // zeros before iter 2, hence the `iter > 1` gate above.
        // The rotations run over the MOs the SCF retained, not the zero columns
        // that pad `last_c` when the basis is linearly dependent.
        let c_cur = ferric_core::orbitals::retained_mos(&self.last_c)?;
        if c_cur.ncols() <= nocc {
            return Ok(false);
        }
        let f_mo = c_cur.t().dot(&self.f).dot(&*c_cur);

        // Lazily construct the accelerator at the first accelerated step.
        if self.aurora_state.is_none() {
            // The curvature model's exchange fraction: full exact exchange
            // for HF, the hybrid's mixing fraction otherwise. This enters the
            // CURVATURE only and can never move the converged answer.
            self.aurora_state = Some(crate::aurora::AuroraState::new(
                inp.mol,
                inp.prep,
                c_cur.view(),
                nocc,
                aurora_ax,
                &config.aurora,
            )?);
        }
        let state = self.aurora_state.as_mut().expect("aurora_state just set");

        // Close the previous macro step's secant pair with the target-level
        // gradient now available at these orbitals.
        let de = energy - self.aurora_last_energy;
        state.observe(&f_mo, nocc, de);
        self.aurora_last_energy = energy;

        let c_new = state.step(c_cur.view(), &f_mo, nocc, self.aurora_first_step)?;
        self.aurora_first_step = false;
        drop(c_cur);
        self.take_orbitals(
            inp,
            ferric_core::orbitals::pad_mo_columns(c_new, inp.prep.nbasis()),
        );
        Ok(true)
    }

    /// ── Second-order (Newton) update, RHF/RKS ──
    ///
    /// When enabled (newton_trigger > 0) and err_max has dropped below the
    /// trigger, take a damped-Newton step on the single occ→virt orbital
    /// rotation instead of DIIS — the closed-shell analogue of the UHF/ROKS
    /// Newton paths. `last_c` holds the MOs that produced the current density
    /// `d` (set at the tail of the previous iteration; zeros before iter 2),
    /// so the step is gated to `iter > 3`, matching solve_uhf. For RKS this
    /// reuses the SAME f_xc kernel (via FxcKernelStore) that the ROKS/UKS
    /// Newton paths use (LDA, GGA or τ-only meta-GGA). The matvec builds
    /// δJ/δK with this SCF's RI-J / DF-K when it has them (direct otherwise;
    /// see `rhf_newton::ScfJkResponse`) and could take the SR/LR exchange
    /// response, but Newton is not enabled for a range-separated reference:
    /// gated to ω = 0, so RSH keeps the DIIS path. Default newton_trigger = 0
    /// ⇒ this step never fires and existing RHF/RKS results are unchanged.
    fn newton_step(
        &mut self,
        inp: &RhfInputs<'_, '_>,
        jk: &mut RhfJk<'_>,
        iter: usize,
        err_max: f64,
    ) -> Result<bool, FerricError> {
        let (config, nocc, k_mix) = (inp.config, inp.nocc, inp.k_mix);
        let use_newton = config.newton_trigger > 0.0
            && iter > 3
            && err_max < config.newton_trigger
            && k_mix.omega == 0.0;
        if !use_newton {
            return Ok(false);
        }
        let c_cur = &self.last_c;
        let f_mo = c_cur.t().dot(&self.f).dot(c_cur);

        // The f_xc kernel (LDA, GGA or meta-GGA) at the current restricted
        // reference (d_α = d_β = ½·d), once per Newton step; None for pure
        // HF. It runs on the SCF's own screened grid and AO cache when the
        // XC evaluator has one (`restricted_fxc`), else on a dense kernel.
        let fxc_storage = jk
            .xc_contrib
            .as_deref()
            .map(|x| rks_fxc_response(x, (inp.mol, inp.prep, config), &self.d))
            .transpose()?;
        let fxc_ref: Option<&crate::rohf_newton::FxcResponse<'_>> = fxc_storage.as_deref();

        let inputs = crate::rhf_newton::RhfNewtonInputs {
            prep: inp.prep,
            bounds: inp.bounds,
            c: c_cur,
            f_mo: &f_mo,
            nocc,
            k_mix_sr: if jk.xc_contrib.is_some() {
                k_mix.sr
            } else {
                1.0
            },
            rsh: inp.rsh_response,
            fxc: fxc_ref,
            thresh: config.integral_thresh,
            ooc_budget: inp.env.ooc_budget,
        };
        // The response J/K come from this SCF's own builders: RI-J / DF-K,
        // and on a mixed route the unfitted other half (DirectK, DirectJ;
        // RIJCOSX keeps the direct K, see `lend_scf_jk`). An all-exact SCF
        // keeps the direct build. See `rhf_newton::ScfJkResponse` and
        // `lend_scf_jk`.
        let jk_response = lend_scf_jk(
            jk.df_j.as_mut(),
            jk.df_k.as_mut(),
            jk.direct_j.as_mut(),
            jk.direct_k.as_mut(),
        );
        let (c_new, _kmax) = crate::rhf_newton::rhf_newton_step(
            inp.ctx,
            &inputs,
            jk_response.as_ref(),
            config.level_shift.max(1e-6),
            0.2, // trust radius
            20,
            1e-7,
        )?;
        self.take_orbitals(inp, c_new);
        Ok(true)
    }

    /// The DIIS orbital update: extrapolate F, add the ramped virtual-block
    /// level shift, diagonalize, apply MOM, and rebuild the density (aufbau
    /// or Fermi-smeared), recording ΔP for the next convergence test.
    pub(super) fn diis_step(
        &mut self,
        inp: &RhfInputs<'_, '_>,
        iter: usize,
        energy: f64,
        err_max: f64,
        phases: &mut ferric_core::timing::PhaseAccumulator,
    ) -> Result<(), FerricError> {
        let (config, nocc, s) = (inp.config, inp.nocc, &inp.env.s);
        // `d`/`energy`/`err_max` feed the energy-based branch (ADIIS/EDIIS);
        // ignored when the driver is pure Pulay (default).
        // ADIIS/EDIIS only: the FIRST density handed to the energy history may
        // be a non-idempotent guess (MINAO/SAD, user `init_guess_density`) whose
        // energy lies below the ground state; see `DiisDriver::step_checked`.
        // Checked once, and only when an energy flavor is live, so the default
        // (Pulay) path does no extra work and is untouched.
        let d_variational = if self.energy_diis_unchecked && self.diis.uses_energy_history() {
            self.energy_diis_unchecked = false;
            crate::diis::is_idempotent_closed_shell(&self.d, s, 1e-6)
        } else {
            true
        };
        let (plain_step, average) = self.aufbau_veto.begin_step(|| self.diis.reset());
        let extrapolate_t = phases.begin("diis_extrapolate");
        let mut f_new =
            self.diis
                .step_checked(&self.f, &self.err, &self.d, energy, err_max, d_variational);
        phases.stop(extrapolate_t);

        // Virtual-block level shift (config.level_shift > 0): add `shift` to the
        // diagonal of the virtual block in MO basis, i.e. F += shift · S·C_v·C_vᵀ·S
        // where C_v are the previous iteration's virtual MOs. This widens the
        // occupied–virtual gap and damps the orbital rotation that bare DIIS
        // overshoots — the standard cure for SCF oscillation/divergence on
        // heavy-atom closed shells (e.g. COSe, C2H3Br). The shift is ramped to
        // zero as the gradient converges (err_max → 0), so the converged Fock is
        // unshifted and the final energy is unperturbed. Applied from iter ≥ 2
        // (needs a prior C); the convergence check runs on the *unshifted*
        // F, so an accepted solution never carries the shift.
        let diagonalize_t = phases.begin("diagonalize");
        let (eps, mut c) = with_blas_threads(opt_in_blas_threads(), || {
            if !plain_step {
                add_virtual_level_shift(inp, self.c_prev.as_ref(), err_max, &mut f_new);
            }
            inp.diag.run(&f_new)
        })?;
        phases.stop(diagonalize_t);
        self.last_eps = eps;

        // MOM occupied-orbital selection from iter mom_after_iter+1: pin the
        // occupied set by AO-overlap with the previous accepted occupation
        // instead of aufbau (breaks occupied-set flip-flop, e.g. C2H4·Ar).
        if config.mom_after_iter > 0 && iter > config.mom_after_iter {
            if let Some(r) = self.mom_ref.as_ref() {
                let empty_open = Array2::<f64>::zeros((c.nrows(), 0));
                // Permute ε with C: the Fermi-smearing occupations below are
                // solved from `last_eps` and applied column by column.
                (c, self.last_eps) =
                    crate::mom::mom_reorder(&c, &self.last_eps, s, r, &empty_open, nocc, 0);
            }
        }
        if config.mom_after_iter > 0 && iter >= config.mom_after_iter {
            self.mom_ref = Some(c.slice(ndarray::s![.., ..nocc]).to_owned());
        }
        // Only retain C across iterations when the level shift needs it; the
        // default (shift = 0) path skips the clone entirely. Taken AFTER the
        // MOM reorder: the next iteration shifts `c_prev[:, nocc..]`, which
        // must be the virtuals of the occupation MOM kept, not those of the
        // aufbau ordering MOM just overrode.
        if inp.effective_level_shift > 0.0 {
            self.c_prev = Some(c.clone());
        }

        let density_t = phases.begin("density");
        let mut d_new = self.occupy(inp, &c)?;
        if average {
            d_new = 0.5 * (&d_new + &self.d);
            // Not `2 C_occ C_occᵀ` of any orbitals: DF-K takes the density.
            self.d_occ = None;
        }
        phases.stop(density_t);
        // Density change ΔP = D_new − D_old — the primary convergence signal
        // (consumed at the top of the next iteration by scf_converged). Unlike
        // the DIIS commutator, ΔP drains to zero at the RI fixed point even when
        // the commutator parks on the naux-dependent noise floor.
        self.mon.record_density_change(&d_new, &self.d);
        self.d.assign(&d_new);
        self.last_c = c;
        Ok(())
    }

    /// The occupation stage: the new density from MOs `c`. Default path
    /// (smearing off): D = 2 * C_occ @ C_occ^T over the lowest `nocc` MOs
    /// (BLAS dgemm). Fermi-Dirac smearing path (config.smearing_sigma =
    /// Some(σ>0)): solve μ so 2·Σ f_i = N_elec at width σ, then build
    /// D = Σ_i (2·f_i) c_i c_iᵀ = C · diag(2f) · Cᵀ. Exact-off: when
    /// smearing_sigma is None the `_` arm is the unchanged pre-smearing
    /// integer code.
    fn occupy(
        &mut self,
        inp: &RhfInputs<'_, '_>,
        c: &Array2<f64>,
    ) -> Result<Array2<f64>, FerricError> {
        Ok(match inp.config.smearing_sigma {
            Some(sigma) if sigma > 0.0 => {
                let sm = crate::smearing::solve_fermi_level(
                    &self.last_eps,
                    inp.mol.nelec() as f64,
                    sigma,
                    2.0,
                )?;
                self.last_smearing = Some(sm.clone());
                // Fractional occupations: D is not a plain rank-nocc C·Cᵀ, so the
                // DF-K half-transform can't represent it — force the density path.
                self.d_occ = None;
                with_blas_threads(opt_in_blas_threads(), || {
                    let mut c_weighted = c.clone();
                    for (i, &focc) in sm.occupations.iter().enumerate() {
                        let mut col = c_weighted.column_mut(i);
                        col *= 2.0 * focc;
                    }
                    c_weighted.dot(&c.t())
                })
            }
            _ => {
                let c_occ = c.slice(ndarray::s![.., ..inp.nocc]);
                // Cache bare C_occ so the next iteration's DF-K uses the cheap
                // half-transform (K(D) = 2·K(C_occ·C_occᵀ), factor applied to K).
                self.d_occ = Some(c_occ.to_owned());
                with_blas_threads(opt_in_blas_threads(), || 2.0 * c_occ.dot(&c_occ.t()))
            }
        })
    }
}
