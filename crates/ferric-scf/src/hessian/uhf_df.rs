//! The open-shell Hessian assembly shared by the exact-integral and the
//! density-fitted (RI-J / RI-K) paths: [`uhf_hessian_parts_with`] builds the
//! five UHF terms, and [`open_shell_two_electron`] (also used by the ROHF
//! Hessian, which differentiates the same functional of `(D_α, D_β)`) builds
//! the two-electron half with RI-J on the TOTAL density, one RI-K channel per
//! spin and the SCF's own `DfJ` / `DfK` for the coupled CPHF where the SCF
//! fitted them (the derivation is in `crate::hessian_df_k`, "UHF: one channel
//! per spin"). With no route recorded it is the exact four-centre path,
//! unchanged.

use super::*;

/// The open-shell densities the two-electron terms are built from.
pub(super) struct OpenShellDensities<'a> {
    pub alpha: &'a Array2<f64>,
    pub beta: &'a Array2<f64>,
    pub total: &'a Array2<f64>,
    /// Occupied counts `[n_α, n_β]`.
    pub nocc: [usize; 2],
    /// Exact-exchange fraction of the skeleton (1 for Hartree-Fock, the
    /// global-hybrid `a` for UKS, 0 for a pure functional).
    pub k_skeleton: f64,
    /// The same for the first-order Fock matrices.
    pub k_fock: f64,
}

/// The two-electron half of an open-shell Hessian: the skeleton, the
/// first-order Fock matrices (two-electron part and one-electron part, without
/// any external-potential terms) and the SCF's own fitted builders for the CPHF.
pub(super) struct OpenShellTwoElectron {
    pub two_electron: Array2<f64>,
    pub first: FirstOrderAo,
    /// The CPHF's `DfK` (the RI-J builder is a collective, built by the
    /// caller after its rank-local steps are agreed: [`super::fitted_coulomb`]).
    pub df_k: Option<crate::df_k::DfK<'static>>,
    /// Held until the CPHF is done (the RI-K reservation of the CPHF phase).
    pub _cphf_charge: Option<ferric_core::memory::pool::Reservation>,
}

/// [`uhf_hessian_parts`] with deliberately broken density-fitting constructions
/// (mutation tests); the `Default`s are the production path.
#[allow(clippy::too_many_arguments)]
pub(super) fn uhf_hessian_parts_with(
    ctx: &ParallelContext,
    mol: &Molecule,
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    uhf: &ScfResult,
    config: &RhfConfig,
    rij_mutants: &RijMutants,
    rik_mutants: &RikMutants,
    uhf_mutants: &UhfDfMutants,
) -> Result<UhfHessianParts, FerricError> {
    // Opt-in stage timing (`FERRIC_TIMING=1`), whole calls only.
    let mut phases = PhaseAccumulator::new().report_on_drop("UHF Hessian");
    let nocc = uhf_occupations(mol);
    let nuclear = nuclear_term(mol, config);
    // Everything up to the CPHF's first collective is this rank's alone.
    let (one_electron, overlap, mut fitted, g) = rank_local(ctx, || {
        check_supported(Reference::Uhf, mol, prep, op, bounds, uhf, config)?;
        let natoms = mol.atoms.len();
        let (da, db) = uhf_spin_densities(uhf)?;
        let d = da + db;
        let w = build_energy_weighted_density_uhf(uhf, prep, nocc[0], nocc[1])?;
        let extra = extra_charges(config);
        let t = phases.begin("1e + overlap skeleton");
        let one_electron =
            skeleton_hess_1e(prep, natoms, extra, &d)? + extra_skeleton(mol, prep, config, &d)?;
        let overlap = skeleton_hess_overlap(prep, natoms, &w)?;
        phases.stop(t);
        let t = phases.begin("2e skeleton + J/K first-order");
        let mut fitted = open_shell_two_electron(
            mol,
            prep,
            op,
            bounds,
            uhf,
            OpenShellDensities {
                alpha: da,
                beta: db,
                total: &d,
                nocc,
                k_skeleton: 1.0,
                k_fock: 1.0,
            },
            config,
            || uhf_occupied_factors(uhf, nocc, [da, db]),
            rij_mutants,
            rik_mutants,
            uhf_mutants,
            &mut phases,
        )?;
        add_extra_first_order(&mut fitted.first, mol, prep, config)?;
        phases.stop(t);
        let g = TwoElectronBuilder::new(ctx, prep, bounds)?;
        Ok((one_electron, overlap, fitted, g))
    })?;
    let t = phases.begin("coupled UHF CPHF");
    let df_j = fitted_coulomb(ctx, mol, prep, uhf)?;
    let g = g
        .with_band_bytes(hessian_band_bytes(config))
        .fitted(df_j, fitted.df_k.take(), false)
        .with_uhf_mutants(*uhf_mutants);
    let resp = ucphf_response_with(&g, uhf, nocc, &fitted.first)?;
    phases.stop(t);
    g.report_phases("UHF CPHF inner phases");
    report_cphf_iterations("UHF", &resp);
    Ok(parts_from_terms(
        [nuclear, one_electron, overlap, fitted.two_electron],
        resp,
    ))
}

/// RI-J on the TOTAL density and one RI-K channel per spin (`X_σ` from
/// `occupied_factors`, only called when exchange is fitted). UHF uses
/// `X_σ = C_σ,occ`; ROHF `X_α = C[:, ..n_α]`, `X_β = C[:, ..n_β]` of its one
/// orbital set: the energy is the same functional of `(D_α, D_β)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn open_shell_two_electron(
    mol: &Molecule,
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    res: &ScfResult,
    dens: OpenShellDensities<'_>,
    config: &RhfConfig,
    occupied_factors: impl FnOnce() -> Result<[Array2<f64>; 2], FerricError>,
    rij_mutants: &RijMutants,
    rik_mutants: &RikMutants,
    uhf_mutants: &UhfDfMutants,
    phases: &mut PhaseAccumulator,
) -> Result<OpenShellTwoElectron, FerricError> {
    let OpenShellDensities {
        alpha: da,
        beta: db,
        total: d,
        nocc,
        k_skeleton,
        k_fock,
    } = dens;
    let natoms = mol.atoms.len();
    let route = crate::gradient::active_df_route(res);
    let route_j = route.filter(|r| r.j_aux.is_some());
    let route_k = route.filter(|r| r.k_aux.is_some());
    let extra = extra_charges(config);

    // RI-J: the Coulomb energy ½ dᵀV⁻¹d depends on the TOTAL density only, so
    // the closed-shell RI-J terms are used with D = D_α + D_β unchanged.
    let d_for_j = if uhf_mutants.j_from_alpha {
        da.clone()
    } else {
        d.clone()
    };
    let rij = route_j
        .map(|r| crate::hessian_df::rij_terms(mol, prep, r, &d_for_j, rij_mutants))
        .transpose()?;
    // RI-K: one channel per spin, E_K = −½ Σ_σ L^σ · M L^σ.
    let xs = match route_k {
        Some(_) => {
            let mut xs = occupied_factors()?;
            if uhf_mutants.beta_factor_is_alpha {
                xs[1] = xs[0].clone();
            }
            Some(xs)
        }
        None => None,
    };
    let rik = match (route_k, &xs) {
        (Some(r), Some(xs)) => {
            let (scale, alpha) = if uhf_mutants.closed_shell_channel {
                (std::f64::consts::SQRT_2, crate::hessian_df_k::RIK_ALPHA)
            } else {
                (1.0, crate::hessian_df_k::RIK_ALPHA_SPIN)
            };
            let scaled: Vec<Array2<f64>> = xs.iter().map(|x| x * scale).collect();
            let n_channels = if uhf_mutants.drop_beta_channel { 1 } else { 2 };
            let channels: Vec<crate::hessian_df_k::RikChannel<'_>> = scaled
                .iter()
                .take(n_channels)
                .filter(|x| x.ncols() > 0)
                .map(|x| crate::hessian_df_k::RikChannel { x, alpha })
                .collect();
            let mut terms =
                crate::hessian_df_k::rik_channel_terms(mol, prep, r, &channels, rik_mutants)?;
            // Every RI-K piece is linear in the channel weight at fixed X, so
            // the Kohn-Sham fraction scales skeleton and K^x separately.
            if k_skeleton != 1.0 {
                terms.skeleton *= k_skeleton;
            }
            if k_fock != 1.0 {
                for ch in terms.channels.iter_mut() {
                    for k in ch.first_order_fock.iter_mut() {
                        *k *= k_fock;
                    }
                }
            }
            Some(terms)
        }
        _ => None,
    };
    // The RI-K terms released their reservation on return but their outputs
    // stay alive through the first-order Fock matrices and the CPHF: charge
    // that phase (a typed error when it does not fit the pool).
    let cphf_charge = match route_k {
        Some(r) => {
            let aux = r.k_aux.as_ref().ok_or_else(|| {
                FerricError::General(
                    "analytic RI-K Hessian: the SCF route has no RI-K basis".into(),
                )
            })?;
            let naux = aux.prepare(mol)?.nbasis();
            let noccs: Vec<usize> = nocc.iter().copied().filter(|&m| m > 0).collect();
            Some(crate::hessian_df_k::reserve_cphf_phase(
                natoms,
                prep.nbasis(),
                &noccs,
                naux,
            )?)
        }
        None => None,
    };
    // A spin with no electrons has no channel; its K^x is zero.
    let channel_of_spin = |sp: usize| -> Option<usize> {
        if sp == 1 && uhf_mutants.drop_beta_channel {
            return None;
        }
        if nocc[sp] == 0 {
            return None;
        }
        Some(if sp == 1 && nocc[0] > 0 { 1 } else { 0 })
    };
    // Four-centre skeleton: only the parts of Γ that stayed exact.
    let band_bytes = hessian_band_bytes(config);
    let t = phases.begin("2e skeleton (ERI 2nd derivatives)");
    let mut two_electron = match (&rij, &rik) {
        (None, None) if k_skeleton == 1.0 => {
            skeleton_hess_2e(prep, op, bounds, natoms, &Gamma::uhf(d, da, db), band_bytes)?
        }
        (None, None) => {
            let c_k = 0.5 * k_skeleton;
            let gam = Gamma::new()
                .coulomb(0.5, d, d)
                .exchange(-c_k, da, da)
                .exchange(-c_k, db, db);
            skeleton_hess_2e(prep, op, bounds, natoms, &gam, band_bytes)?
        }
        (Some(_), None) if k_skeleton == 0.0 => Array2::<f64>::zeros((3 * natoms, 3 * natoms)),
        (Some(_), None) => {
            let c_k = 0.5 * k_skeleton;
            let gam_k = Gamma::new().exchange(-c_k, da, da).exchange(-c_k, db, db);
            skeleton_hess_2e(prep, op, bounds, natoms, &gam_k, band_bytes)?
        }
        (None, Some(_)) => skeleton_hess_2e(
            prep,
            op,
            bounds,
            natoms,
            &Gamma::new().coulomb(0.5, d, d),
            band_bytes,
        )?,
        (Some(_), Some(_)) => Array2::<f64>::zeros((3 * natoms, 3 * natoms)),
    };
    phases.stop_nested(t);
    if let Some(rij) = &rij {
        two_electron += &rij.skeleton;
    }
    if let Some(rik) = &rik {
        two_electron += &rik.skeleton;
    }

    let no_density = Array2::<f64>::zeros(d.dim());
    let specs = [da, db].map(|ds| FockSpec {
        coulomb: if rij.is_some() { &no_density } else { d },
        exchange: if rik.is_some() { &no_density } else { ds },
        k_scale: k_fock,
    });
    let t = phases.begin("first-order Fock (1e + ERI 1st derivs)");
    let fock1 = Fock1Budget::for_run(config, cphf_charge.is_some());
    let mut first = first_order_ao(prep, op, bounds, natoms, extra, &specs, fock1)?;
    phases.stop_nested(t);
    if let Some(rij) = &rij {
        for f in first.f1.iter_mut() {
            for (f, j) in f.iter_mut().zip(&rij.first_order_j) {
                *f += j;
            }
        }
    }
    if let Some(rik) = &rik {
        for sp in 0..2 {
            let src_spin = if uhf_mutants.swap_k_channels {
                1 - sp
            } else {
                sp
            };
            if let Some(ci) = channel_of_spin(src_spin) {
                for (f, k) in first.f1[sp]
                    .iter_mut()
                    .zip(&rik.channels[ci].first_order_fock)
                {
                    *f += k;
                }
            }
        }
    }
    let df_k = route_k.map(|r| df_k_builder(mol, prep, r)).transpose()?;
    Ok(OpenShellTwoElectron {
        two_electron,
        first,
        df_k,
        _cphf_charge: cphf_charge,
    })
}

/// The occupied factors `X_σ = C_σ,occ` of the two spin channels of the RI-K
/// Hessian, each checked to reproduce its spin density.
fn uhf_occupied_factors(
    uhf: &ScfResult,
    nocc: [usize; 2],
    dens: [&Array2<f64>; 2],
) -> Result<[Array2<f64>; 2], FerricError> {
    let cs = [uhf.mos_a(), uhf.mos_b()];
    let mut out = [Array2::<f64>::zeros((0, 0)), Array2::<f64>::zeros((0, 0))];
    for sp in 0..2 {
        let x = cs[sp].slice(s![.., ..nocc[sp]]).to_owned();
        if max_abs(&(x.dot(&x.t()) - dens[sp])) > OCC_CONSISTENCY_TOL {
            return Err(refusal(
                Reference::Uhf,
                "a UHF result whose spin density is not built from its first nocc MOs (RI-K \
                 needs the occupied factor)",
            ));
        }
        out[sp] = x;
    }
    Ok(out)
}

/// The occupied factors of an ROHF result: its one orbital set's first `n_α`
/// and first `n_β` columns, each checked to reproduce its spin density.
pub(super) fn rohf_occupied_factors(
    rohf: &ScfResult,
    nocc: [usize; 2],
    dens: [&Array2<f64>; 2],
) -> Result<[Array2<f64>; 2], FerricError> {
    let c = &rohf.mos_alpha;
    let mut out = [Array2::<f64>::zeros((0, 0)), Array2::<f64>::zeros((0, 0))];
    for sp in 0..2 {
        if nocc[sp] > c.ncols() {
            return Err(refusal(
                Reference::Rohf,
                "an ROHF result with fewer MOs than occupied orbitals",
            ));
        }
        let x = c.slice(s![.., ..nocc[sp]]).to_owned();
        if max_abs(&(x.dot(&x.t()) - dens[sp])) > OCC_CONSISTENCY_TOL {
            return Err(refusal(
                Reference::Rohf,
                "an ROHF result whose spin density is not built from its first nocc MOs (RI-K \
                 needs the occupied factor)",
            ));
        }
        out[sp] = x;
    }
    Ok(out)
}
