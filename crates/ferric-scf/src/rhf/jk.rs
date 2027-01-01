//! `RhfJk`: which J and K builders one RHF solve uses, and each call to them.

use super::config::RhfConfig;
use super::injection::XcBuilder;
use super::state::{RhfGate, RhfState};
use super::{RhfInputs, RhfRoute, JXC_OVERLAP_BUILDS, SCF_JXC_OVERLAP};
use crate::diis::DiisDriver;
use crate::direct_j::DirectJ;
use crate::direct_jk::DirectJK;
use crate::direct_k::DirectK;
use crate::fock::{JBuilder, KBuilder};
use crate::options::KBuilderKind;
use crate::screening::SchwarzBounds;
use ferric_core::parallel::ParallelContext;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ndarray::Array2;

/// The LinK screening bound for `KBuilderKind::Link`, else `None`.
///
/// `config.screening` selects Schwarz (default — byte-identical to the
/// pre-CSB/CSAM behaviour of always building a fresh `SchwarzBounds` here),
/// CSB or CSAM. See `RhfConfig::screening` for the scope of THIS field
/// (LinK only; the dense path picks the refinement up from
/// `bounds.csb_m`/`bounds.csam_x` instead). `compute_for_screening` with
/// `Schwarz` delegates verbatim to `compute`.
///
/// ERROR ROUTING: `op` here can be ATTENUATED — a range-separated functional
/// drives LinK with `Operator::erfc(omega)`. `csam_x_table` routes
/// `ErfcCoulomb` to the rigorous CSB bound rather than estimating it, so
/// `compute_for_screening(.., Csam)` returns an error naming
/// `screening = "csb"` and the `?` surfaces it here. That makes
/// `screening = "csam"` + an RSH functional a clean, actionable error rather
/// than a silent substitution.
pub(super) fn link_screen(
    kind: Option<KBuilderKind>,
    op: Operator,
    prep: &PreparedBasis,
    config: &RhfConfig,
) -> Result<Option<SchwarzBounds>, FerricError> {
    if kind == Some(KBuilderKind::Link) {
        Ok(Some(SchwarzBounds::compute_for_screening(
            op,
            prep,
            config.screening,
        )?))
    } else {
        Ok(None)
    }
}

/// LinK's density-pair list must exist before the first build; the loop
/// refreshes it every iteration (`update_density` immediately before
/// `build`). No-op for COSX. Same contract for an injected exchange builder.
pub(super) fn prime_k_builders(
    k_builder: &mut Option<Box<dyn KBuilder + '_>>,
    inj_jk: &mut Option<(Box<dyn JBuilder + '_>, Box<dyn KBuilder + '_>)>,
    d: &Array2<f64>,
) {
    if let Some(kb) = k_builder.as_mut() {
        kb.update_density(d);
    }
    if let Some((_, ik)) = inj_jk.as_mut() {
        ik.update_density(d);
    }
}

/// The J/K and XC builders of one RHF solve and the buffers they fill.
pub(super) struct RhfJk<'a> {
    pub(super) xc_contrib: Option<Box<dyn ferric_dft::xc_trait::XcContribution>>,
    inj_jk: Option<(Box<dyn JBuilder + 'a>, Box<dyn KBuilder + 'a>)>,
    pub(super) inj_xc: Option<Box<dyn XcBuilder + 'a>>,
    /// See `inj_k_consumed` in [`solve_rhf_impl`](super::solve_rhf_impl).
    inj_k_consumed: bool,
    pub(super) df_j: Option<crate::split_rij::RiJ<'a>>,
    pub(super) df_k: Option<crate::df_k::DfK<'a>>,
    pub(super) direct_j: Option<DirectJ<'a>>,
    pub(super) direct_k: Option<DirectK<'a>>,
    direct_jk: Option<DirectJK<'a>>,
    pub(super) k_builder: Option<Box<dyn KBuilder + 'a>>,
    pub(super) cosx_sched: Option<crate::cosx_schedule::ScheduleRun>,
    /// See [`RhfJk::new`].
    pub(super) incremental_direct: bool,
    /// See [`RhfJk::new`].
    jxc_overlap: bool,
    pub(super) j_buf: Array2<f64>,
    pub(super) k_buf: Array2<f64>,
    pub(super) vxc_buf: Array2<f64>,
    /// The density that produced the CURRENT contents of `j_buf`/`k_buf`.
    /// `None` until the first (full) build; reset to force a full rebuild on
    /// the next iteration.
    d_last_fock: Option<Array2<f64>>,
    /// The ΔD schedule of the pluggable exchange builder (LinK, COSX):
    /// [`crate::fock_assembly::DeltaFock`], one channel.
    k_delta: crate::fock_assembly::DeltaFock,
    /// The same schedule for the DirectJ beside a ΔD-fed pluggable K (LinK
    /// with exact Coulomb): on exactly when `k_delta` is.
    j_delta: crate::fock_assembly::DeltaFock,
    /// The pluggable K builder also builds the four-centre J in its own
    /// integral pass ([`KBuilder::fuses_coulomb`]: LinK on the Coulomb
    /// operator), so the exact-J route runs one walk per iteration instead
    /// of DirectJ plus a K walk. Both buffers then follow `k_delta`'s
    /// schedule, as two channels of one source.
    fused_jk: bool,
    pub(super) total_quartets: usize,
    /// The long-range exchange of a range-separated hybrid under
    /// `rsh_lr_exchange = "cosx"` or `rsh_lr_anchor` ([`crate::rsh_lr`]);
    /// `None` on the default route.
    pub(super) rsh_lr: Option<crate::rsh_lr::RshLr<'a>>,
    /// The anchored long-range energy's correction to the trace formula at
    /// this iteration's density (`crate::rsh_lr::RshLr::energy_correction`
    /// times `−¼ c_lr`); 0 off the anchored route and after an exact build.
    pub(super) lr_e_corr: f64,
}

impl<'a> RhfJk<'a> {
    /// Build the direct J/K builders the route needs, then let XC take its
    /// memory and start.
    ///
    /// Direct J/K builders live for the whole solve: each lazily builds a
    /// per-thread libint2 EnginePool on first use (engines are constructed
    /// behind a global ctor mutex), so a loop-local builder would pay that
    /// construction every iteration. Which builders exist mirrors the branch
    /// structure of [`Self::build_fock`].
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub(super) fn new(
        (ctx, prep, bounds, config): (
            &'a ParallelContext,
            &'a PreparedBasis,
            &'a SchwarzBounds,
            &RhfConfig,
        ),
        env: &crate::driver::ScfEnv<'_>,
        k_mix: ferric_dft::xc_trait::KMix,
        route: &RhfRoute,
        (df_j, df_k): (
            Option<crate::split_rij::RiJ<'a>>,
            Option<crate::df_k::DfK<'a>>,
        ),
        (cosx_sched, mut k_builder): crate::cosx_schedule::StartedK<'a>,
        (inj_jk, inj_xc, inj_k_consumed): (
            Option<(Box<dyn JBuilder + 'a>, Box<dyn KBuilder + 'a>)>,
            Option<Box<dyn XcBuilder + 'a>>,
            bool,
        ),
        mut xc_contrib: Option<Box<dyn ferric_dft::xc_trait::XcContribution>>,
    ) -> Result<Self, FerricError> {
        let n = prep.nbasis();
        let ooc_budget = env.ooc_budget;
        let direct_j: Option<DirectJ> =
            if (route.df_any && df_j.is_none()) || (!route.df_any && k_builder.is_some()) {
                Some(DirectJ::new(
                    ctx,
                    prep,
                    bounds,
                    config.integral_thresh,
                    ooc_budget,
                ))
            } else {
                None
            };
        // Only build the exchange builder when exact exchange is actually
        // consumed (see `RhfRoute::k_consumed`). Pure DFT (LDA/GGA, k_mix all
        // zero) discards any K it builds, so a full direct 4-center K on an
        // all-electron heavy-atom system (e.g. Cu2/aug-cc-pVDZ) dominated the
        // iteration at ~99 s while the actual XC grid work was ~0.4 s. HF and
        // ω = 0 hybrids are unaffected. Gated on `k_buf_consumed`, not
        // `k_consumed`: an RSH run whose main DF-K the route dropped must not
        // fall through to a 4-centre K it would also discard.
        let direct_k: Option<DirectK> =
            if route.df_any && df_k.is_none() && route.k_buf_consumed && k_builder.is_none() {
                Some(DirectK::new(
                    ctx,
                    prep,
                    bounds,
                    config.integral_thresh,
                    ooc_budget,
                ))
            } else {
                None
            };
        // Not built on the injected path: J/K come from `inj_jk`, and with no
        // DirectJK the incremental-Fock machinery stays off.
        // `[scf] eri`: the in-core ERI store serves DirectJK (and every later
        // response build on these bounds) when the route is exact four-centre J/K.
        let direct_jk: Option<DirectJK> = crate::incore_jk::direct_builder_for_scf(
            ctx,
            prep,
            bounds,
            config,
            ooc_budget,
            (
                !route.df_any && k_builder.is_none() && inj_jk.is_none(),
                k_mix.omega,
            ),
        )?;

        // ── Incremental (differential) Fock build, DIRECT DirectJK path only ──
        // J and K are LINEAR in the density, so instead of rebuilding J(D)/K(D)
        // from the FULL current density every iteration, we can keep the
        // previous J/K in `j_buf`/`k_buf` and add only ΔJ=J(ΔD)/ΔK=K(ΔD) built
        // from the density change ΔD = D_new - D_last. This is exact in exact
        // arithmetic without screening. The speed win is that the
        // Häser-Ahlrichs density screen tightens as ΔD → 0, so late iterations
        // screen out more quartets (measured, #415: 14-27% fewer on alkane
        // chains, ~0% on compact molecules). This is exactly the PySCF
        // (`pyscf/scf/hf.py:1077-1083,2100-2111`) and Psi4
        // (`CompositeJK.cc:229-294`, `INCFOCK_FULL_FOCK_EVERY`) incremental-Fock
        // scheme. STRICTLY scoped to the DirectJK path (`direct_jk.is_some()`,
        // i.e. `!df_any && k_builder.is_none()`). A pluggable K (LinK, COSX)
        // runs the same schedule through `k_delta` (`fock_assembly::DeltaFock`).
        // The DF/RI paths keep the unconditional full rebuild (RI's fitted Fock carries a
        // naux-dependent noise floor; layering ΔD accumulation on top risks the
        // DIIS-destabilization class seen in the reverted DF-K occ-path change —
        // see df-jk-noise-floor memory). Default on, but off when
        // energy_conv/density_conv ask for less than the noise the quartets
        // dropped by the ΔD screen put into dE and ΔP (#415): see
        // `direct_jk::closed_shell_incremental_enabled` for the gate, the
        // measurements and the `FERRIC_SCF_INCREMENTAL=0`/`1` overrides.
        let incremental_direct = direct_jk.as_ref().is_some_and(DirectJK::incremental_pays)
            && crate::direct_jk::closed_shell_incremental_enabled(
                config.energy_conv,
                config.density_conv,
                config.integral_thresh,
            );

        crate::driver::commit_xc(xc_contrib.as_deref_mut())?;
        crate::driver::warn_if_rss_over_at_stage(
            "RHF",
            "setup",
            ooc_budget,
            df_k.as_ref().map(crate::df_k::DfK::resident_tensor_bytes),
        );
        if let Some(x) = xc_contrib.as_ref() {
            x.start_scf();
        }
        // J ∥ XC: on the RI-J-only path (no K into `k_buf`: pure functional or
        // RSH, whose K comes later from its own fitters) the J build and the XC
        // digest both read only D, so they run under one `rayon::join`. J streams
        // the 3-index tensor and stops scaling at ~4 threads (memory bandwidth);
        // XC fills the idle cores. XC writes into `vxc_buf` and is folded into F
        // at the same point and with the same single `+=` as the sequential
        // path, so F and E are bitwise unchanged (`adds_single_potential`, which
        // rules out VV10). Off under MPI: J's all-reduce and the distributed XC
        // grid's (`KsXc::new_deferred_on`) must stay on the main thread, in a
        // fixed order. The rayon-worker BLAS self-guard keeps both arms at 1 BLAS thread.
        // Off when a device is usable: the device RI-J and XC paths decline on a
        // rayon worker, so the overlap would keep both on the CPU.
        let jxc_overlap = SCF_JXC_OVERLAP.toggle()
            && ctx.size == 1
            && !crate::df_j::device_ready_for_scf()
            && inj_jk.is_none()
            && inj_xc.is_none()
            && df_j.is_some()
            && df_k.is_none()
            && direct_k.is_none()
            && k_builder.is_none()
            && xc_contrib
                .as_ref()
                .is_some_and(|x| x.adds_single_potential());
        let vxc_buf = Array2::<f64>::zeros(if jxc_overlap { (n, n) } else { (0, 0) });
        let k_delta = crate::fock_assembly::DeltaFock::new(
            route.k_buf_consumed
                && crate::fock_assembly::pluggable_k_incremental_enabled(
                    config,
                    k_builder.as_deref(),
                ),
        );
        // Exact J beside a builder that can build it in the same pass:
        // asked once, before the loop (a configuration decision, the same on
        // every rank).
        let fused_jk = direct_j.is_some()
            && !route.df_any
            && route.k_buf_consumed
            && inj_jk.is_none()
            && k_builder
                .as_deref_mut()
                .is_some_and(KBuilder::fuses_coulomb);
        Ok(RhfJk {
            xc_contrib,
            inj_jk,
            inj_xc,
            inj_k_consumed,
            df_j,
            df_k,
            direct_j,
            direct_k,
            direct_jk,
            k_builder,
            cosx_sched,
            incremental_direct,
            jxc_overlap,
            j_buf: Array2::<f64>::zeros((n, n)),
            k_buf: Array2::<f64>::zeros((n, n)),
            vxc_buf,
            d_last_fock: None,
            j_delta: crate::fock_assembly::DeltaFock::new(k_delta.enabled()),
            k_delta,
            fused_jk,
            total_quartets: 0,
            rsh_lr: None,
            lr_e_corr: 0.0,
        })
    }

    /// Anchored long-range exchange (`crate::rsh_lr`): restart `diis` when the
    /// last build set an anchor (the operator changed).
    pub(super) fn lr_reset_diis(&mut self, diis: &mut DiisDriver) {
        if self
            .rsh_lr
            .as_mut()
            .is_some_and(crate::rsh_lr::RshLr::take_any_diis_reset)
        {
            diis.reset();
        }
    }

    /// The SCF's gate as the anchored long-range exchange reads it: a
    /// converged gate that does not stand yet (`crate::rsh_lr::RshLr::note_gate`:
    /// before the exact verification build and the step after it) iterates.
    /// Unchanged off the non-default long-range route.
    pub(super) fn lr_gate(&mut self, gate: RhfGate) -> RhfGate {
        let Some(lr) = self.rsh_lr.as_mut() else {
            return gate;
        };
        match gate {
            RhfGate::Iterate => {
                lr.note_gate(false);
                RhfGate::Iterate
            }
            RhfGate::Converged(_) if !lr.note_gate(true) => RhfGate::Iterate,
            other => other,
        }
    }

    /// The exchange of a range-separated hybrid on the non-default long-range
    /// route (`rsh_lr_exchange = "cosx"` and/or `rsh_lr_anchor`): SR as
    /// configured (fitted or exact), LR from `crate::rsh_lr`, subtracted from
    /// `f`; sets `lr_e_corr`.
    fn subtract_rsh_lr_route_exchange(
        &mut self,
        inp: &RhfInputs<'_, '_>,
        d: &Array2<f64>,
        d_occ: Option<&Array2<f64>>,
        dp_rms: f64,
        f: &mut Array2<f64>,
    ) -> Result<(), FerricError> {
        let k_mix = inp.k_mix;
        if let Some(sr_bounds) = inp.env.sr_exact.as_ref() {
            let sr = crate::fock_assembly::ExactSr {
                ctx: inp.ctx,
                prep: inp.prep,
                bounds: sr_bounds,
                omega: k_mix.omega,
                thresh: inp.config.integral_thresh,
                budget: inp.env.ooc_budget,
            };
            // Exact LinK, or under `rsh_sr_ace` the frozen operator between
            // exact builds (`crate::rsh_sr_ace`).
            let lr = self.rsh_lr.as_mut().expect("rsh_lr");
            let (k_sr, q) = lr.sr_k(&sr, d, d_occ, (&inp.env.s, inp.x, inp.nocc))?;
            self.total_quartets += q;
            f.scaled_add(-0.5 * k_mix.sr, &k_sr);
        } else {
            let mut dfk_sr = inp
                .env
                .dfk_sr
                .as_ref()
                .expect("dfk_sr built when omega>0")
                .borrow_mut();
            let mut k_sr = Array2::<f64>::zeros(f.raw_dim());
            // `build_from_occ` returns K(C C^T); D = 2 C C^T.
            let scale = if let Some(c) = d_occ {
                dfk_sr.build_from_occ(c, &mut k_sr)?;
                1.0
            } else {
                dfk_sr.build(d, &mut k_sr)?;
                0.5
            };
            f.scaled_add(-scale * k_mix.sr, &k_sr);
        }
        let lr_inp = crate::rsh_lr::LrInputs {
            ctx: inp.ctx,
            prep: inp.prep,
            omega: k_mix.omega,
            thresh: inp.config.integral_thresh,
            budget: inp.env.ooc_budget,
            dfk_lr: inp.env.dfk_lr.as_ref(),
        };
        let lr = self.rsh_lr.as_mut().expect("rsh_lr");
        let (k_lr, q) = lr.build(&lr_inp, d, d_occ, dp_rms)?;
        self.total_quartets += q;
        f.scaled_add(-0.5 * k_mix.lr, &k_lr);
        self.lr_e_corr =
            -0.25 * k_mix.lr * lr.energy_correction() - 0.25 * k_mix.sr * lr.sr_energy_correction();
        Ok(())
    }

    /// The Fock build stage: J and K from the selected builders into the
    /// reused `j_buf`/`k_buf`, then `F = H + J − ½ K_total` into `st.f`.
    /// Returns the overlapped XC's energy (`jxc_overlap`), `None` on the
    /// sequential path.
    ///
    /// The DirectJK path may accumulate INCREMENTALLY onto the previous
    /// iteration's J/K (see `incremental_direct`), in which case the buffers
    /// must NOT be zeroed. Every other path (DF-J/DF-K, LinkK, and the
    /// full-rebuild DirectJK iterations) starts from zero.
    ///
    /// Build J: DF-J if configured, else fall through to the combined direct
    /// path. Build K: DF-K > LinkK > combined DirectJK, in priority order. An
    /// injected (periodic) J/K pair pre-empts all of them; validate_injected
    /// guarantees no DF/pluggable builder was requested alongside it. Same
    /// call sequence as the pluggable-K arm (J, update_density, K). The rayon
    /// fan-out lives INSIDE the builders and has fully returned before `stop`.
    pub(super) fn build_fock(
        &mut self,
        inp: &RhfInputs<'_, '_>,
        st: &mut RhfState,
        (iter, jk_ladder): (usize, &crate::jk_ladder::JkLadder),
        phases: &mut ferric_core::timing::PhaseAccumulator,
    ) -> Result<Option<f64>, FerricError> {
        let d = &st.d;
        // A build the SCF can converge on is a full one at the final
        // threshold, in place of the increment: the energy, F, the error
        // vector and the convergence test are then all its own, and equal to
        // the in-core store's to rounding. If the test fails, the loop goes on.
        let last = st.mon.may_converge(inp.config, iter == inp.config.max_iter);
        if let Some(djk) = self.direct_jk.as_mut() {
            djk.set_thresh(inp.config.build_thresh(last));
        }
        let direct_incremental = !last
            && crate::driver::incremental_iteration(
                self.incremental_direct,
                self.d_last_fock.is_some(),
                iter,
            );
        if !direct_incremental {
            self.j_buf.fill(0.0);
            self.k_buf.fill(0.0);
        }
        let jk_scope = jk_ladder.begin_build(&[d]);
        let jk_t = phases.begin(if self.jxc_overlap {
            "jk_xc_wall"
        } else {
            "jk_build"
        });
        let e_xc_joined = if let Some((ij, ik)) = self.inj_jk.as_mut() {
            self.total_quartets += ij.build(d, &mut self.j_buf)?;
            if self.inj_k_consumed {
                ik.update_density(d);
                self.total_quartets += ik.build(d, &mut self.k_buf)?;
            }
            None
        } else if inp.route.df_any {
            let e_xc_joined = self.build_df_j(d, st.d_occ.as_ref(), phases)?;
            self.build_df_route_k(iter, d, st.d_occ.as_ref(), phases)?;
            e_xc_joined
        } else if self.fused_jk {
            let kb = self.k_builder.as_mut().expect("fused J/K builder");
            self.total_quartets += self.k_delta.build_fused(
                iter,
                &[d],
                &mut [&mut self.j_buf, &mut self.k_buf],
                |src, out| match out {
                    [j, k] => kb.build_jk(src[0], j, k),
                    _ => unreachable!("closed-shell fused build: J and K"),
                },
            )?;
            if crate::link_k::link_debug() {
                link_debug_check(inp, iter, d, &self.k_buf)?;
            }
            None
        } else if self.k_builder.is_some() {
            let dj = self.direct_j.as_mut().expect("DirectJ built before loop");
            self.total_quartets +=
                self.j_delta
                    .build(iter, &[d], &mut [&mut self.j_buf], |src, out| {
                        dj.build(src, out)
                    })?;
            self.build_pluggable_k(iter, d)?;
            if crate::link_k::link_debug() {
                link_debug_check(inp, iter, d, &self.k_buf)?;
            }
            None
        } else {
            let djk = self.direct_jk.as_mut().expect("DirectJK built before loop");
            if direct_incremental {
                // Incremental: j_buf/k_buf still hold J(d_last)/K(d_last); add
                // only the contribution of ΔD = d - d_last. Exact by linearity.
                let d_prev = self
                    .d_last_fock
                    .as_ref()
                    .expect("d_last_fock set on full rebuild");
                let delta_d = d - d_prev;
                self.total_quartets +=
                    djk.build_incremental(&delta_d, &mut self.j_buf, &mut self.k_buf)?;
            } else {
                // Full rebuild (iter 1, periodic drift-reset, or a build the
                // SCF can converge on): j_buf/k_buf were zeroed above; build
                // J(d)/K(d) from the full current density.
                self.total_quartets += djk.build(d, &mut self.j_buf, &mut self.k_buf)?;
            }
            // Record the density that now corresponds to the J/K in the buffers.
            self.d_last_fock = Some(d.clone());
            None
        };
        phases.stop(jk_t);

        // F = H + J − ½ K_total  (V_xc, COSMO reaction field added later),
        // assembled in place — no k_total clone for HF/plain hybrids and no
        // zeros allocation for pure DFT. The exact-exchange mix convention:
        //   pure HF (xc=None):    k_mix = {1, 1, 0}      → K_total = k_buf
        //   pure DFT (LDA/PBE):   k_mix = {0, 0, 0}      → no exchange term
        //   plain hybrid (B3LYP): k_mix = {α, α, 0}      → K_total = α · k_buf
        //   RSH (wB97X-V):        k_mix = {sr, lr, ω>0}  → K_total = sr·K_SR + lr·K_LR
        // Bit-identical to the former `f.assign(&(&h + &j_buf - &(0.5 * &k_total)))`:
        // scaling by 0.5 is exact, so fl(0.5·α·k) = 0.5·fl(α·k) elementwise.
        let fock_t = phases.begin("fock_assembly");
        let k_mix = inp.k_mix;
        let f = &mut st.f;
        f.assign(&inp.env.h);
        *f += &self.j_buf;
        if k_mix.omega > 0.0 && self.rsh_lr.is_some() {
            // `rsh_lr_exchange = "cosx"` and/or `rsh_lr_anchor`.
            self.subtract_rsh_lr_route_exchange(inp, &st.d, st.d_occ.as_ref(), st.mon.dp_rms, f)?;
        } else if let (true, Some(sr_bounds)) = (k_mix.omega > 0.0, inp.env.sr_exact.as_ref()) {
            // `rsh_sr_exchange = "link"`: SR exactly (LinK on erfc), LR fitted.
            let mut dfk_lr = inp
                .env
                .dfk_lr
                .as_ref()
                .expect("dfk_lr built when omega>0")
                .borrow_mut();
            self.total_quartets += crate::fock_assembly::subtract_rsh_exchange_sr_exact(
                crate::fock_assembly::ExactSr {
                    ctx: inp.ctx,
                    prep: inp.prep,
                    bounds: sr_bounds,
                    omega: k_mix.omega,
                    thresh: inp.config.integral_thresh,
                    budget: inp.env.ooc_budget,
                },
                &mut dfk_lr,
                (&st.d, st.d_occ.as_ref(), 2.0),
                f,
                (k_mix.sr, k_mix.lr, 0.5),
            )?;
        } else if let Some(exact) = inp.env.rsh_exact.as_ref() {
            // `df_k_aux = Off`: both bands from the four-centre integrals.
            let c = (k_mix.sr, k_mix.lr);
            let (k, q) = exact.exchange((inp.ctx, inp.prep), &st.d, c)?;
            self.total_quartets += q;
            f.scaled_add(-0.5, &k);
        } else if k_mix.omega > 0.0 {
            // Range-separated: SR/LR DfK fitters were built once before the
            // loop (geometry-only). Only the D-dependent contraction runs here.
            let mut dfk_sr = inp
                .env
                .dfk_sr
                .as_ref()
                .expect("dfk_sr built when omega>0")
                .borrow_mut();
            let mut dfk_lr = inp
                .env
                .dfk_lr
                .as_ref()
                .expect("dfk_lr built when omega>0")
                .borrow_mut();
            let (dfk_sr, dfk_lr) = (&mut *dfk_sr, &mut *dfk_lr);
            // occ path when available: `occ_factor = 2.0` supplies the RHF
            // D = 2·C_occ·C_occᵀ factor that `build_from_occ` does not apply,
            // so eff_scale = 0.5·2.0 = 1.0 matches the density path's
            // scale = 0.5 against the already-doubled `d`.
            crate::fock_assembly::subtract_rsh_exchange(
                dfk_sr,
                dfk_lr,
                &st.d,
                st.d_occ.as_ref(),
                2.0,
                f,
                k_mix.sr,
                k_mix.lr,
                0.5,
            )?;
        } else if k_mix.sr > 0.0 {
            // Plain hybrid or pure HF: K already built by the builder path above.
            f.scaled_add(-0.5 * k_mix.sr, &self.k_buf);
        }
        drop(jk_scope);
        phases.stop(fock_t);
        crate::rank_agree::fault_point(crate::rank_agree::stage::SCF_FOCK_BUILD)?;
        Ok(e_xc_joined)
    }

    /// J on the DF route: RI-J (overlapped with the XC digest under
    /// `jxc_overlap`), else DirectJ. Returns the overlapped XC's energy.
    fn build_df_j(
        &mut self,
        d: &Array2<f64>,
        d_occ: Option<&Array2<f64>>,
        phases: &mut ferric_core::timing::PhaseAccumulator,
    ) -> Result<Option<f64>, FerricError> {
        let Some(dfj) = self.df_j.as_mut() else {
            let dj = self.direct_j.as_mut().expect("DirectJ built before loop");
            self.total_quartets += dj.build(d, &mut self.j_buf)?;
            return Ok(None);
        };
        if !self.jxc_overlap {
            let t = phases.begin("jk:ri_j");
            dfj.build(d, &mut self.j_buf)?;
            phases.stop_nested(t);
            return Ok(None);
        }
        let x = self
            .xc_contrib
            .as_deref()
            .expect("jxc_overlap implies xc_contrib");
        let (j_out, v_out) = (&mut self.j_buf, &mut self.vxc_buf);
        let ((rj, tj), (e, tx)) = rayon::join(
            || {
                let t0 = std::time::Instant::now();
                (dfj.build(d, j_out), t0.elapsed())
            },
            || {
                let t0 = std::time::Instant::now();
                v_out.fill(0.0);
                // Same dispatch as the sequential XC stage (`RhfState::energy`).
                let e = match d_occ {
                    Some(c) => x.add_xc_occ(d, c, v_out),
                    None => x.add_xc(d, v_out),
                };
                (e, t0.elapsed())
            },
        );
        rj?;
        phases.add_overlapped("jk_build", tj);
        phases.add_overlapped("xc_digest", tx);
        JXC_OVERLAP_BUILDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(Some(e))
    }

    /// K from the pluggable builder (LinK, COSX) into the zeroed `k_buf`:
    /// `update_density(src)` + `build(src)`, with `src` the density, or ΔD on
    /// an incremental iteration of `k_delta`.
    fn build_pluggable_k(&mut self, iter: usize, d: &Array2<f64>) -> Result<(), FerricError> {
        let kb = self.k_builder.as_mut().expect("pluggable K builder");
        self.total_quartets +=
            self.k_delta
                .build(iter, &[d], &mut [&mut self.k_buf], |src, out| {
                    kb.update_density(src);
                    kb.build(src, out)
                })?;
        Ok(())
    }

    /// K on the DF route: the pluggable builder (RIJCOSX), else DF-K, else
    /// DirectK (only when `k_buf` is consumed).
    fn build_df_route_k(
        &mut self,
        iter: usize,
        d: &Array2<f64>,
        d_occ: Option<&Array2<f64>>,
        phases: &mut ferric_core::timing::PhaseAccumulator,
    ) -> Result<(), FerricError> {
        if self.k_builder.is_some() {
            // J came from DF-J above, K from the pluggable builder (COSX:
            // the RIJCOSX composite; or LinK).
            self.build_pluggable_k(iter, d)?;
        } else if let Some(dfk) = self.df_k.as_mut() {
            // O(naux·n²·nocc) C_occ half-transform instead of the
            // O(naux·n³) density contraction. `d_occ` is None on iteration 1
            // (no diagonalization yet) and whenever fractional occupations
            // make D non-idempotent (smearing); those factor D itself
            // (`build_from_density_factor`: the occupied path over D's
            // eigenvectors, the density path only when that is no cheaper).
            //
            // `d_occ` caches BARE C_occ while the RHF density is
            // D = 2·C_occ·C_occᵀ, and `build_from_occ` applies no scaling —
            // so K(D) = 2·K(C_occ·C_occᵀ) and the factor 2 is the caller's
            // responsibility (see the contract note at the d_occ assignment
            // sites). Omitting it was the cause of the "limit-cycle" this
            // path was reverted for in 636c26c: K came out exactly half, and
            // SCF converged to a self-consistent but badly wrong energy
            // (benzene/def2-svp: -214.13 vs -230.54 Ha). With the factor
            // applied, a single Fock build agrees with the density path to
            // 2 ulp (rel 5e-16, dfk_occ_single harness) and full SCF matches
            // in both energy and iteration count.
            let t = phases.begin("jk:df_k");
            let k = &mut self.k_buf;
            match d_occ {
                Some(c_occ) => {
                    dfk.scf_build(|dfk| dfk.build_from_occ(c_occ, k))?;
                    self.k_buf *= 2.0;
                }
                None => {
                    dfk.scf_build(|dfk| dfk.build_from_density_factor(d, k))?;
                }
            }
            phases.stop_nested(t);
        } else if let Some(dk) = self.direct_k.as_mut() {
            // Only reached when `k_buf` is consumed (k_buf_consumed): for
            // pure DFT and RSH `direct_k` is None and k_buf stays zero,
            // since the F assembly never reads it.
            self.total_quartets += <DirectK as KBuilder>::build(dk, d, &mut self.k_buf)?;
        }
        Ok(())
    }
}

/// `FERRIC_LINK_DEBUG`: cross-check the pluggable K against the dense
/// screened direct build on the SAME density (debug only: one extra O(N^4)
/// build per iteration).
fn link_debug_check(
    inp: &RhfInputs<'_, '_>,
    iter: usize,
    d: &Array2<f64>,
    k_buf: &Array2<f64>,
) -> Result<(), FerricError> {
    let mut k_ref = Array2::<f64>::zeros(k_buf.dim());
    let mut dk = DirectK::new(
        inp.ctx,
        inp.prep,
        inp.bounds,
        inp.config.integral_thresh,
        inp.env.ooc_budget,
    );
    <DirectK as KBuilder>::build(&mut dk, d, &mut k_ref)?;
    let max_dk = (k_buf - &k_ref).iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let max_k = k_ref.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let max_d = d.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    eprintln!(
        "[link-debug] iter={iter} path=density max|D|={max_d:.3e} max|K_direct|={max_k:.3e} \
         max|K_link-K_direct|={max_dk:.3e}"
    );
    Ok(())
}
