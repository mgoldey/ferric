//! MPI-distributed RPA imaginary-frequency quadrature (T10, RPA half).
//!
//! For the results that need the static eigenbasis: eigenpotentials,
//! per-frequency eigenvalues, `W(iω)`, truncated energies. An energy with
//! nothing truncated does not need it, and [`crate::dist_rpa`] computes it
//! with `B` distributed instead of copied.
//!
//! ## Why frequency-point round-robin, not aux-band striping (T8/T9's lever)
//!
//! T8 (`ferric-scf::df_j`/`df_k`) and T9 (`ferric-mp2::mpi_rimp2`) both
//! distribute by splitting the `naux`-sized auxiliary-basis axis of a B
//! tensor into contiguous bands, because in both cases the B tensor itself
//! (`(naux, nao²)` or `(naux, nocc·nvir)`) is the dominant memory footprint
//! and a genuine per-rank subset of its ROWS can be built and held.
//!
//! RPA's post-eigensolve frequency loop
//! ([`crate::energy::eval_eigenvalues_at_frequencies`] /
//! [`crate::energy::eval_inv_dielectric_matrices`]) does not have that shape.
//! Each quadrature point ω_k needs the FULL projection `y = Vᵀ·B_ov` (shape
//! `(m, nov)`, m = number of retained PDEP eigenpotentials) — there is no way
//! to hand one rank only some of `y`'s rows/columns and still evaluate a
//! single ω_k's dielectric build, because the eigh/inverse at each ω touches
//! the whole `(m×m)` projected matrix. Banding `y` (or the upstream `b_ov`)
//! the way T8/T9 band `B` would not shrink anything here — every rank would
//! still need the full tensor to process even one frequency. `b_ov` is
//! already fully assembled (replicated on every rank) by the time this
//! module's functions run, exactly as it was pre-T10 (see module docs on
//! [`crate::mpi_rpa::run_pdep_rpa_mpi`] for what remains undistributed).
//!
//! What DOES have T8/T9's "disjoint, embarrassingly parallel, summed at the
//! end" shape is the **frequency axis itself**: `rayon` already parallelizes
//! `eval_eigenvalues_at_frequencies`/`eval_inv_dielectric_matrices` over
//! `quad_freqs` because every ω_k's dielectric build + eigh/inverse is fully
//! independent of every other ω_k. This is the same shell-quartet
//! round-robin idiom `direct_j.rs`/`direct_k.rs` use for MPI (`mpi.md`
//! Section 2), applied to frequency points instead of shell quartets: split
//! `0..n_quad` round-robin across ranks (`k % size == rank`), have each rank
//! run its OWN quadrature points through the same dielectric-build + eigh/inv
//! kernel the serial function uses (rayon still fills cores within a rank),
//! then `Allreduce(sum)` a zero-padded buffer (every non-owned row is 0.0) to
//! reassemble the full per-frequency arrays on every rank. This is a plain
//! LINEAR reduction — unlike RI-MP2's `(ia|jb)²` coupling, no cross-frequency
//! term ever needs a partial-rank result before it's assembled, so ONE
//! `Allreduce(sum)` (not DF-J's/RI-MP2's two-stage pattern) suffices.
//!
//! `inv_dielectric_freq` (one M×M matrix per ω_k) is reduced one node at a
//! time through one M×M buffer into its store, in memory or on scratch disk.
//!
//! ## Memory
//!
//! Every rank holds what the serial run holds: `B(P|ia)`, the static
//! eigensolve, the inverse-dielectric store. So every rank takes the serial
//! run's plan and pool charge against its own budget. A plan that does not fit
//! puts the inverse-dielectric store on disk; when even that does not fit the run
//! goes on, as it did before its memory was counted, with one warning a node and
//! a certificate entry. A budget the user
//! sets is one rank's; one read from the machine is divided among the ranks
//! that share the node (`ferric_core::memory::resolve_budget`). A step that can
//! fail on one rank alone is voted on before the next collective.
//!
//! ## What is NOT distributed here
//!
//! The static eigensolve that produces `eigenvectors`
//! ([`crate::run_pdep_rpa_eigensolve`], Steps 1-5 of
//! [`crate::run_pdep_rpa_from_intermediates`]) is unchanged and still runs
//! identically (replicated) on every rank. It operates on the aux-basis
//! dielectric built from `b_ov`, which is itself still fully replicated per
//! rank (the RI 3-index transform, `compute_rpa_intermediates`, does not
//! take an MPI context). Distributing the eigensolve itself (or the
//! upstream RI transform) is a separate, larger lever that would need
//! a distributed assembly and `eigh`; this module
//! only distributes the compute-bound frequency loop that CONSUMES the
//! eigensolve's small `(naux × M)` output.
//!
//! ## GW inherits the W-construction half of this for free
//!
//! `ferric-gw`'s Σ_c evaluation consumes `PdepRpaResult.inv_dielectric_freq`
//! (see `ferric-gw/src/sigma.rs`/`u_sigma.rs`). Since [`crate::mpi_rpa::run_pdep_rpa_mpi`]
//! fills that field via [`crate::mpi_rpa::eval_inv_dielectric_matrices_mpi`], any caller that
//! builds its `PdepRpaResult` via [`crate::mpi_rpa::run_pdep_rpa_mpi`] instead of
//! [`crate::run_pdep_rpa`] gets an MPI-distributed W for free. The
//! GW-specific axis named in the T10 task brief — distributing the per-MO
//! `solve_qp_for_mo`/Σ_c(iω) Padé-continuation loop in `ferric-gw::sigma`
//! itself (currently rayon-parallel over MOs, not MPI-distributed) — is a
//! SEPARATE, NOT-yet-done piece; see the T10 report / `mpi.md` for what
//! remains.

#[cfg(feature = "mpi")]
mod inner {
    use crate::energy::{eval_eigenvalues_panelled, inv_dielectric_at_nodes, PanelAllowance};
    use crate::inverse_dielectric::InverseDielectric;
    use ferric_core::parallel::ParallelContext;
    use ferric_core::rank_agree::agree_ok;
    use ferric_core::FerricError;
    use ferric_integrals::basis_bridge::PreparedBasis;
    use ferric_tensors::store::Tier;
    use ndarray::Array2;

    /// This rank's nodes of `0..n_quad`: round-robin, as the direct-JK
    /// shell-quartet convention (`idx % size == rank`).
    fn own_nodes(ctx: &ParallelContext, n_quad: usize) -> Vec<usize> {
        let size = ctx.size.max(1);
        (0..n_quad).filter(|k| k % size == ctx.rank).collect()
    }

    /// MPI-distributed variant of [`crate::energy::eval_eigenvalues_at_frequencies`].
    ///
    /// Splits `0..n_quad` round-robin across ranks (`k % size == rank`), runs
    /// this rank's own frequencies through the serial loop (rayon inside this
    /// rank's subset, its panel and scratch sized by `allowance`), then sums a
    /// zero-padded `(n_quad, m)` array over the ranks so every rank ends up
    /// holding all of it: each row is written by exactly one rank and zero
    /// everywhere else, so the sum is the full matrix, not an approximation.
    /// On one rank every row is this rank's and the bits are the serial loop's.
    pub fn eval_eigenvalues_at_frequencies_mpi(
        ctx: &ParallelContext,
        (eigenvectors, b_ov): (&Array2<f64>, &Array2<f64>),
        eps: (&[f64], &[f64]),
        quad_freqs: &[f64],
        allowance: PanelAllowance,
    ) -> Result<Array2<f64>, FerricError> {
        let mine = own_nodes(ctx, quad_freqs.len());
        let freqs: Vec<f64> = mine.iter().map(|&k| quad_freqs[k]).collect();
        let rows = if freqs.is_empty() {
            Ok(Array2::zeros((0, eigenvectors.ncols())))
        } else {
            eval_eigenvalues_panelled(eigenvectors, b_ov, eps, &freqs, allowance)
        };
        let rows = agree_ok(ctx, rows, "RPA dielectric eigenvalues")?;
        let mut all = Array2::<f64>::zeros((quad_freqs.len(), eigenvectors.ncols()));
        for (row, &k) in rows.rows().into_iter().zip(&mine) {
            all.row_mut(k).assign(&row);
        }
        ctx.all_reduce_sum_array(&mut all);
        Ok(all)
    }

    /// MPI-distributed variant of [`crate::energy::eval_inv_dielectric_matrices`].
    ///
    /// Same round-robin as [`eval_eigenvalues_at_frequencies_mpi`], applied to
    /// the M×M inverse-dielectric matrices: each rank runs the serial loop on its
    /// own ω_k into a store at `tier`, and the matrices of the other ranks are
    /// summed into it one node at a time. The tier is each rank's own and moves
    /// no bit.
    pub fn eval_inv_dielectric_matrices_mpi(
        ctx: &ParallelContext,
        factors: (&Array2<f64>, &Array2<f64>),
        eps: (&[f64], &[f64]),
        quad_freqs: &[f64],
        (allowance, tier): (PanelAllowance, Tier),
    ) -> Result<InverseDielectric, FerricError> {
        let mine = own_nodes(ctx, quad_freqs.len());
        let nodes = inv_dielectric_at_nodes(factors, eps, (quad_freqs, &mine), (allowance, tier));
        agree_ok(ctx, nodes, "RPA inverse dielectric")?.share_over(ctx)
    }

    /// The serial route's charge, on every rank: each holds the planes the
    /// serial run does (module notes). The ranks agree on whether the plan fits.
    fn admit_on_every_rank(
        ctx: &ParallelContext,
        mol: &ferric_core::mol::Molecule,
        (obs, dfbs): (&PreparedBasis, &PreparedBasis),
        rhf: &ferric_scf::ScfResult,
        config: &crate::config::PdepRpaConfig,
    ) -> Result<crate::RpaPoolCharge, FerricError> {
        let nmo = ferric_core::orbitals::retained_mo_count(rhf.mos_r())?;
        let label = "PDEP-RPA on each MPI rank";
        let charge = crate::admit_or_go_on(mol, (obs, nmo, dfbs), config, label, |fits| {
            let fits = agree_ok(ctx, fits, "PDEP-RPA memory plan")?;
            ctx.try_all_true(fits, "PDEP-RPA memory plan fits")
        });
        agree_ok(ctx, charge, "PDEP-RPA memory charge")
    }

    /// This rank's RI intermediates, the AO tensor within `ao_budget`.
    fn intermediates(
        mol: &ferric_core::mol::Molecule,
        (obs, dfbs): (&PreparedBasis, &PreparedBasis),
        op: ferric_integrals::operator::Operator,
        rhf: &ferric_scf::ScfResult,
        (config, ao_budget): (&crate::config::PdepRpaConfig, usize),
    ) -> Result<ferric_mp2::rimp2::RpaIntermediates, FerricError> {
        let ao = crate::b_ov_store::ao_source_budget(ao_budget, dfbs.nbasis(), obs.nbasis())?;
        let spaces = rhf.orbital_spaces(mol, config.frozen_core)?;
        ferric_mp2::rimp2::compute_rpa_intermediates(obs, dfbs, op, rhf, &spaces, Some(ao))
    }

    /// MPI-distributed top-level PDEP-RPA energy calculation.
    ///
    /// Identical to [`crate::run_pdep_rpa_from_intermediates`] through Step 5
    /// (RI transform, static eigensolve, truncation) — shares
    /// [`crate::run_pdep_rpa_eigensolve`] verbatim, so those steps are NOT
    /// distributed here (see module docs) and run replicated on every rank,
    /// exactly as they do in the serial path. Only Steps 6/6b (the
    /// imaginary-frequency quadrature evaluation) are routed through
    /// [`eval_eigenvalues_at_frequencies_mpi`] /
    /// [`eval_inv_dielectric_matrices_mpi`] instead of their serial
    /// counterparts. Restricted to the `Chi0Backend::Dense` path (the
    /// production default) — the Laplace-separable χ₀ backend is not
    /// MPI-distributed by this module (mirrors T9's scoping to the paths T8
    /// already validated); errors out explicitly rather than silently
    /// falling back to a non-distributed Laplace evaluation.
    pub fn run_pdep_rpa_mpi(
        ctx: &ParallelContext,
        mol: &ferric_core::mol::Molecule,
        obs: &ferric_integrals::basis_bridge::PreparedBasis,
        dfbs: &ferric_integrals::basis_bridge::PreparedBasis,
        op: ferric_integrals::operator::Operator,
        rhf: &ferric_scf::ScfResult,
        config: &crate::config::PdepRpaConfig,
    ) -> Result<crate::PdepRpaResult, FerricError> {
        ferric_scf::occupations::require_gap(mol, rhf, "run_pdep_rpa_mpi")?;
        if !matches!(config.chi0_backend, crate::config::Chi0Backend::Dense) {
            return Err(FerricError::General(
                "run_pdep_rpa_mpi: only Chi0Backend::Dense is MPI-distributed (T10 scope); \
                 use crate::run_pdep_rpa for the Laplace backend"
                    .into(),
            ));
        }

        let mut charge = admit_on_every_rank(ctx, mol, (obs, dfbs), rhf, config)?;
        let inter = intermediates(mol, (obs, dfbs), op, rhf, (config, charge.ao_budget()));
        let inter = agree_ok(ctx, inter, "PDEP-RPA intermediates")?;
        let freq = charge.reserve_drpa_phase();
        let freq = agree_ok(ctx, freq, "PDEP-RPA eigensolve charge")?;
        let b_ov = &inter.b_ov;
        let nocc = inter.nocc;
        let nvir = inter.nvir;
        let first_occ = inter.first_occ;
        let nocc_total = inter.nocc_total;
        let eps_occ: Vec<f64> = rhf.eps_r()[first_occ..first_occ + nocc].to_vec();
        let eps_vir: Vec<f64> = rhf.eps_r()[nocc_total..nocc_total + nvir].to_vec();

        // Steps 1-5: shared, replicated eigensolve (same function the serial
        // path uses).
        let stage = crate::run_pdep_rpa_eigensolve(&inter, mol, obs, dfbs, op, rhf, config);
        let stage = agree_ok(ctx, stage, "PDEP-RPA static eigensolve")?;
        debug_assert!(
            stage.laplace_chi0_quad.is_none(),
            "chi0_backend already checked Dense above"
        );

        // Steps 6/6b: MPI-distributed frequency loop.
        let eigenvalues_freq = eval_eigenvalues_at_frequencies_mpi(
            ctx,
            (&stage.eigenvectors, b_ov),
            (&eps_occ, &eps_vir),
            &stage.quad_freqs,
            freq,
        )?;

        let inv_dielectric_freq = if config.need_inv_dielectric_freq {
            Some(eval_inv_dielectric_matrices_mpi(
                ctx,
                (&stage.eigenvectors, b_ov),
                (&eps_occ, &eps_vir),
                &stage.quad_freqs,
                (freq, charge.stack),
            )?)
        } else {
            None
        };

        // Step 7: Integrate RPA correlation energy (same trace-log formula,
        // now fed by the MPI-assembled eigenvalues_freq).
        let e_rpa = crate::energy::rpa_correlation_energy(&stage.quad_weights, &eigenvalues_freq);

        // Step 8: Diagnostic RI-dRPA energy — not distributed (rarely used,
        // opt-in `run_diagnostics` flag); kept serial/replicated like the
        // rest of `run_pdep_rpa_from_intermediates`'s Step 8.
        let e_rpa_dft_diag = if config.run_diagnostics {
            Some(crate::diagnostics::ri_drpa_energy(
                b_ov,
                &eps_occ,
                &eps_vir,
                &stage.quad_freqs,
                &stage.quad_weights,
                config.memory_budget_bytes,
            )?)
        } else {
            None
        };

        Ok(crate::PdepRpaResult {
            e_rpa,
            e_singles: None,
            n_eigenpotentials: stage.n_keep,
            eigenvalues_static: stage.eigenvalues_static,
            eigenpotentials: stage.eigenpotentials_aux,
            dressed_eigenvectors: stage.eigenvectors,
            quad_freqs: stage.quad_freqs,
            quad_weights: stage.quad_weights,
            eigenvalues_freq,
            inv_dielectric_freq,
            e_rpa_dft_diag,
            eigensolver_converged: stage.eigensolver_converged,
            route: crate::RpaEnergyRoute::StaticEigenbasis,
        })
    }
}

#[cfg(feature = "mpi")]
pub use inner::{
    eval_eigenvalues_at_frequencies_mpi, eval_inv_dielectric_matrices_mpi, run_pdep_rpa_mpi,
};
