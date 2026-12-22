//! RI-MP2 nuclear gradients: analytical and finite-difference reference.

use crate::rimp2::{
    compute_mp2_intermediates_ov_only, ri_mp2, ri_mp2_spin_components, RiMp2Config, SpinScaling,
};
use crate::zvector::{solve_zvector_timed, ZvectorControls};
use ferric_core::basis::BasisSet;
use ferric_core::external_potential::ExternalPotential;
use ferric_core::mol::Molecule;
use ferric_core::timing::PhaseAccumulator;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::blas_threads::{opt_in_blas_threads, with_blas_threads};
use ferric_integrals::engine_pool::DF_ERI_PRECISION;
use ferric_integrals::operator::Operator;
use ferric_integrals::shell_pairs::Triangle;
use ferric_scf::response_jk::ResponseJk;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::scf_jk::{ScfJk, ScfJkMode};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::warm_start::{solve_rhf_warm, ScfWarmStart};
use ferric_scf::PreparedAux;
use ferric_scf::ScfResult;
use ndarray::Array2;

/// Compute the total RI-MP2 energy (E_HF + E_MP2) for a given geometry.
fn total_energy(
    mol: &Molecule,
    obs_basis: &BasisSet,
    aux_basis: &BasisSet,
    op: Operator,
    mp2_config: &RiMp2Config,
) -> Result<f64, FerricError> {
    let obs = PreparedBasis::new(mol, obs_basis)?;
    let bounds = SchwarzBounds::compute(op, &obs)?;
    // Tight SCF so finite-difference gradients are not noise-limited. Under the
    // ΔP convergence gate the *reachable* tight signal is density_conv (the
    // density drains cleanly to ~1e-9); energy_conv is only a loose
    // "not-descending" bound and floors above 1e-10 under DF noise, so setting it
    // tight would just hang the SCF at MaxIter (see rhf::scf_converged).
    let rhf_config = RhfConfig::gradient_reference(None);
    let ctx = ferric_core::parallel::ParallelContext::default();
    let rhf = solve_rhf(&ctx, mol, &obs, op, &bounds, &rhf_config)?;
    if !rhf.converged {
        return Err(FerricError::ScfConvergence {
            iterations: rhf.iterations,
            last_energy: rhf.energy,
        });
    }
    let dfbs = PreparedBasis::new(mol, aux_basis)?;
    let mp2 = ri_mp2(mol, &obs, &dfbs, op, &rhf, mp2_config)?;
    Ok(mp2.total_energy)
}

/// Compute RI-MP2 nuclear gradient via central finite differences.
///
/// `delta` is in Bohr (molecular coordinates are in Bohr).
/// Returns a `(natoms, 3)` array of dE/dR per atom per Cartesian direction.
pub fn rimp2_gradient_fd(
    mol: &Molecule,
    obs_basis: &BasisSet,
    aux_basis: &BasisSet,
    op: Operator,
    mp2_config: &RiMp2Config,
    delta: f64,
) -> Result<Array2<f64>, FerricError> {
    let natoms = mol.atoms.len();
    let mut grad = Array2::zeros((natoms, 3));
    for atom in 0..natoms {
        for coord in 0..3 {
            let mut mol_p = mol.clone();
            let mut mol_m = mol.clone();
            match coord {
                0 => {
                    mol_p.atoms[atom].x += delta;
                    mol_m.atoms[atom].x -= delta;
                }
                1 => {
                    mol_p.atoms[atom].y += delta;
                    mol_m.atoms[atom].y -= delta;
                }
                _ => {
                    mol_p.atoms[atom].zpos += delta;
                    mol_m.atoms[atom].zpos -= delta;
                }
            }
            let e_p = total_energy(&mol_p, obs_basis, aux_basis, op, mp2_config)?;
            let e_m = total_energy(&mol_m, obs_basis, aux_basis, op, mp2_config)?;
            grad[(atom, coord)] = (e_p - e_m) / (2.0 * delta);
        }
    }
    Ok(grad)
}

/// [`rimp2_gradient_analytical`] on the system `aux` was prepared on (see [`PreparedAux`]):
/// `rhf` is checked against that system first
/// ([`PreparedAux::check_reference`]).
/// The reference must be a closed-shell restricted (RHF / RKS) result
/// ([`PreparedAux::check_restricted_reference`]).
pub fn rimp2_gradient_analytical_on(
    aux: &PreparedAux<'_>,
    rhf: &ScfResult,
    config: &RiMp2Config,
    ext: Option<&ExternalPotential>,
) -> Result<Array2<f64>, FerricError> {
    let sys = aux.system();
    aux.check_restricted_reference(rhf)?;
    rimp2_gradient_analytical(
        sys.mol(),
        sys.basis(),
        aux.basis(),
        sys.op(),
        sys.bounds(),
        rhf,
        config,
        ext,
    )
}

/// Compute the analytical RI-MP2 nuclear gradient via the real multi-block
/// Lagrangian, following PySCF's verified `grad/mp2.py::grad_elec` (line numbers
/// below reference the fetched upstream source), RI-adapted.
///
/// The gradient is the sum of FOUR structurally distinct energy-weighted-density
/// contributions plus the hcore-deriv and RI 3c/2c integral-response terms — NOT
/// a single `F·P_relax` object (the old, ~50%-wrong construction):
///
/// 1. **Imat / overlap** (`+Σ dS·(im1+im1^T)`): the RI-MP2 Lagrangian matrix
///    `crate::zvector::build_imat_ri` rotated to AO (`im1 = C·Imat·C^T`, with the
///    vir-occ block set to the occ-vir transpose per PySCF line 145). This is the
///    RI analog of the 2-particle-density-derived Lagrangian block — built from the
///    same `x_ov`/`b_full` RI intermediates, no 4-index AO tensor. PySCF lines 121,
///    145-146, 174-175.
/// 2. **hcore-deriv** (`+Σ dH·dm1_total`): standard, `dm1_total = dm1_corr + hf_dm1`
///    (full relaxed correlation density plus the HF density). PySCF line 178. Also
///    carries the nuclear-repulsion gradient (once) via `oneelectron_gradient`.
/// 3. **zeta / overlap** (`−Σ dS·(zeta+zeta^T)`): the orbital-energy-weighted
///    relaxed density `zeta_mo = ζ ⊙ dm1mo` (ζ = 0.5(ε_i+ε_j) on oo/vv, ε_i on
///    ov/vo) PLUS the plain-HF energy-weighted density (`Σ_i 2ε_i C_i C_i^T`, reused
///    from `ferric_scf::gradient::build_energy_weighted_density`). This is
///    fundamentally `(ε-weight)⊙P_relax`, NOT `F·P_relax`. PySCF lines 156-159, 169,
///    180-181.
/// 4. **vhf_s1occ / overlap** (`−2Σ dS·vhf_s1occ`): PySCF's `get_veff = J − ½K`
///    potential of the full relaxed correlation density (`get_veff(dm1+dm1†)`, so
///    `J[2·dm1_corr] − ½K[2·dm1_corr]` from `build_jk` — NOT the SCF `2J − K`
///    convention on the already-doubled density), projected into the
///    occupied-occupied AO subspace by the HF-occupied projector on both sides.
///    PySCF lines 161-163, 183.
/// 5. **2e-integral-deriv** (`−Σ Γ(hf_dm1, hf_dm1+2·dm1_corr)·d(μν|λσ)`): the
///    BILINEAR two-electron gradient (`twoelectron_gradient_bilinear`), NOT
///    `Γ(P_relax,P_relax)`. Verified equal to PySCF's `vhf1·dm1p` element-by-element.
///    PySCF lines 103-109, 167, 184.
/// 6. **RI 3c/2c integral response** `integral_response_gradient_3c2c`: the RI
///    analog of PySCF's `part_dm2·int2e_ip1` (the separable 2-PDM contracted with
///    the differentiated integrals). Carries the closed-shell 2-PDM factor
///    Γ2 = 2·(2t−t̄): 3-center uses `2·y_ov = 2·V^{-1/2}·x_ov`; 2-center uses
///    `−2·(V^{-1}b_ov)·y_ov^T·dV` (the extra 2 vs 3-center from the metric
///    contracting both fitting legs).
///
/// **Frozen core** (`config.frozen_core > 0`): the correlation density gains the
/// core–active block `D_{kI} = Imat[k,I]/(ε_k − ε_I)`
/// (`crate::zvector::frozen_core_block`, PySCF lines 125-129), and the
/// Z-vector, `zeta` and `im1` span every occupied orbital, core included
/// (PySCF lines 137-145).
///
/// Cross-checked block-by-block against `pyscf/grad/mp2.py::grad_elec`: blocks 1-5
/// match to ≤1e-4, block 6 to PySCF's `part_dm2·int2e_ip1`, for H2/cc-pVDZ AND
/// H2O/STO-3G. Both H2 (nocc=1) and H2O (nocc>1) are exact overall (~1e-9 vs FD).
///
/// `op` is the correlation operator (the `(P|ia)` integrals, the RI metric and
/// block 6); block 5 runs on `bounds.op`, the reference SCF's operator. They
/// are the same operator for RI-MP2; [`crate::att_rimp2_gradient`] passes erfc
/// on a Coulomb reference.
#[allow(clippy::too_many_arguments)]
pub fn rimp2_gradient_analytical(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    rhf: &ScfResult,
    config: &RiMp2Config,
    ext: Option<&ExternalPotential>,
) -> Result<Array2<f64>, FerricError> {
    ferric_scf::x2c::refuse_relativistic(rhf.relativistic, "RI-MP2 analytic gradient")?;
    let mut acc = PhaseAccumulator::new().report_on_drop("RI-MP2 gradient");
    rimp2_gradient_analytical_timed(
        mol,
        obs,
        dfbs,
        op,
        bounds,
        rhf,
        config,
        SpinScaling::MP2,
        ext,
        ZvectorControls::DEFAULT,
        &mut acc,
    )
}

/// [`rimp2_gradient_analytical`] of the spin-component-scaled energy
/// `scaling` ([`SpinScaling`]; `SpinScaling::MP2` is the RI-MP2 gradient
/// bit for bit) with its phases recorded in `acc` (inert unless
/// `FERRIC_TIMING` is set; the arithmetic is the same either way) and the
/// Z-vector solved under `controls`. A Z-vector that misses its tolerance
/// is an error.
///
/// The scaling enters only through the intermediates
/// ([`crate::rimp2::Mp2Intermediates::apply_spin_scaling`]): the scaled
/// unrelaxed densities and the pair weight `T̃` of every `x_ov` build. The
/// Z-vector, the Lagrangian blocks and the 3c/2c response are those of
/// RI-MP2, on the reference J/K route of `rhf` (four-centre or RI-JK).
#[allow(clippy::too_many_arguments)]
pub(crate) fn rimp2_gradient_analytical_timed(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    rhf: &ScfResult,
    config: &RiMp2Config,
    scaling: SpinScaling,
    ext: Option<&ExternalPotential>,
    controls: ZvectorControls,
    acc: &mut PhaseAccumulator,
) -> Result<Array2<f64>, FerricError> {
    let inter = rimp2_gradient_intermediates_timed(mol, obs, dfbs, op, rhf, config, acc)?;
    rimp2_gradient_from_intermediates_timed(
        mol, obs, dfbs, op, bounds, rhf, config, scaling, inter, ext, controls, acc,
    )
}

/// The ov-only intermediates of [`rimp2_gradient_analytical_timed`]: the
/// gradient/zvector pipeline never reads b_oo/b_vv, so the (naux, nvir²)
/// block is never materialized here.
fn rimp2_gradient_intermediates_timed(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    config: &RiMp2Config,
    acc: &mut PhaseAccumulator,
) -> Result<crate::rimp2::Mp2Intermediates, FerricError> {
    check_closed_reference(mol, rhf, config)?;
    acc.time("intermediates (b_ov, t2, P)", || {
        compute_mp2_intermediates_ov_only(mol, obs, dfbs, op, rhf, config)
    })
}

/// The reference checks of the closed-shell correlated gradients, before any
/// correlated work: a Hartree-Fock result (the Z-vector and Lagrangian are the
/// RHF ones; the MP2 ENERGY takes a Kohn-Sham reference, its gradient does
/// not), and [`crate::zvector::check_frozen_core_split`].
fn check_closed_reference(
    mol: &Molecule,
    rhf: &ScfResult,
    config: &RiMp2Config,
) -> Result<(), FerricError> {
    ferric_scf::semicanonical::require_hf_stationary(rhf, "RI-MP2 analytic gradient")?;
    // The Z-vector equation is solved with the orbital-energy gaps as its diagonal.
    ferric_scf::occupations::require_gap(mol, rhf, "RI-MP2 analytic gradient")?;
    let nocc_total = (mol.nelec() / 2) as usize;
    crate::zvector::check_frozen_core_split(&rhf.eps_alpha, config.frozen_core, nocc_total)
}

/// [`rimp2_gradient_analytical_timed`] on intermediates already built by
/// [`rimp2_gradient_intermediates_timed`] (unscaled, as built).
#[allow(clippy::too_many_arguments)]
fn rimp2_gradient_from_intermediates_timed(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    rhf: &ScfResult,
    config: &RiMp2Config,
    scaling: SpinScaling,
    mut inter: crate::rimp2::Mp2Intermediates,
    ext: Option<&ExternalPotential>,
    controls: ZvectorControls,
    acc: &mut PhaseAccumulator,
) -> Result<Array2<f64>, FerricError> {
    acc.time("intermediates: spin scaling", || {
        inter.apply_spin_scaling(scaling)
    })?;
    let budget_bytes = ferric_core::memory::resolve_budget_bytes(config.memory_budget_bytes);
    relaxed_gradient_from_intermediates(
        mol,
        obs,
        dfbs,
        op,
        bounds,
        rhf,
        &inter,
        // `inter` is the energy step's on `op` (`rimp2_gradient_intermediates_timed`).
        Some(crate::oo_rimp2::MetricFactor::of_ov_intermediates(
            op, &inter,
        )),
        budget_bytes,
        ext,
        controls,
        acc,
    )
}

/// The analytic gradient of `E_ref + E_c` for any RI correlation energy
/// whose first variation is carried by `inter` (`x`, `p_oo`, `p_vv`; see
/// [`crate::rimp2::Mp2Intermediates::from_ri_densities`]): the Z-vector on
/// the reference J/K route of `rhf`, the relaxed-density Lagrangian terms and
/// the 3c/2c RI response of the RI-MP2 gradient (theory section 9),
/// unchanged. The Z-vector runs to `max |r| < 1e-8` within 50 iterations or
/// the call is an error. `budget_bytes` bounds the Z-vector's J/K scratch.
#[allow(clippy::too_many_arguments)]
pub fn relaxed_ri_gradient(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    rhf: &ScfResult,
    inter: &crate::rimp2::Mp2Intermediates,
    budget_bytes: usize,
    acc: &mut PhaseAccumulator,
) -> Result<Array2<f64>, FerricError> {
    ferric_scf::x2c::refuse_relativistic(rhf.relativistic, "RI correlation analytic gradient")?;
    ferric_scf::semicanonical::require_hf_stationary(rhf, "RI correlation analytic gradient")?;
    relaxed_gradient_from_intermediates(
        mol,
        obs,
        dfbs,
        op,
        bounds,
        rhf,
        inter,
        None,
        budget_bytes,
        None,
        ZvectorControls::DEFAULT,
        acc,
    )
}

/// The shared tail of the RI-MP2 and [`relaxed_ri_gradient`] paths.
/// `metric` is `inter`'s `V^{-1/2}` when it is the factor of `op` on `dfbs`
/// (see [`crate::zvector::lagrangian_imat_timed`]).
#[allow(clippy::too_many_arguments)]
fn relaxed_gradient_from_intermediates(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    rhf: &ScfResult,
    inter: &crate::rimp2::Mp2Intermediates,
    metric: Option<crate::oo_rimp2::MetricFactor<'_>>,
    budget_bytes: usize,
    ext: Option<&ExternalPotential>,
    controls: ZvectorControls,
    acc: &mut PhaseAccumulator,
) -> Result<Array2<f64>, FerricError> {
    let rhf = &*rhf.retained()?;
    let ctx = ferric_core::parallel::ParallelContext::default();
    let jk = acc.time("J/K route setup", || {
        ResponseJk::for_scf(&ctx, mol, obs, bounds, rhf)
    })?;
    let zv = solve_zvector_timed(
        obs,
        dfbs,
        op,
        &jk,
        rhf,
        inter,
        metric,
        budget_bytes,
        controls,
        acc,
    )?
    .require_converged()?;
    // `op` is the CORRELATION operator (the (P|ia) integrals and the RI
    // metric, so `b_full` in the Z-vector and the 3c/2c response); the
    // reference's own two-electron derivative runs on the operator its
    // Schwarz bounds (and SCF) were built for. The two are the same for
    // RI-MP2 and differ for attenuated RI-MP2 (Coulomb HF, erfc correlation).
    let mut grad = mp2_relaxed_lagrangian_gradient(
        mol,
        obs,
        bounds.op,
        &jk,
        rhf,
        inter.unrelaxed(),
        &zv,
        ext,
        acc,
    )?;
    grad += &integral_response_gradient_3c2c_timed(mol, obs, dfbs, op, inter, rhf.mos_r(), acc)?;
    Ok(grad)
}

/// Assemble the non-RI part of the MP2 analytical gradient (the four
/// overlap/hcore/2e-deriv Lagrangian blocks) from the converged Z-vector
/// solution `zv` (its `z`, the RI Lagrangian matrix `imat`, and the J/K of the
/// relaxed correlation density). Shared by the RI-MP2 and SCS-MP2 gradient
/// paths. The caller adds the RI 3c/2c integral-response term separately.
///
/// See [`rimp2_gradient_analytical`] for the block-by-block derivation and PySCF
/// line citations. `ref_op` is the reference SCF's two-electron operator: it
/// is the operator of the four-centre derivative term, the only operator this
/// function reads.
#[allow(clippy::too_many_arguments)]
fn mp2_relaxed_lagrangian_gradient(
    mol: &Molecule,
    obs: &PreparedBasis,
    ref_op: Operator,
    jk: &ResponseJk<'_>,
    rhf: &ScfResult,
    dens: crate::zvector::UnrelaxedDensity<'_>,
    zv: &crate::zvector::ZvectorSolution,
    ext: Option<&ExternalPotential>,
    acc: &mut PhaseAccumulator,
) -> Result<Array2<f64>, FerricError> {
    use ferric_scf::gradient::{
        build_energy_weighted_density, oneelectron_gradient, overlap_deriv_contract,
    };
    let (z, imat) = (&zv.z, &zv.imat);
    let c = rhf.mos_r();
    let eps = rhf.eps_r();
    let nmo = c.ncols();
    let ferric_core::orbitals::OrbitalSpace {
        nvir, nocc_total, ..
    } = dens.orb;

    let dens_tok = acc.begin("lagr: densities (MO->AO)");
    // --- dm1mo: full relaxed correlation 1-PDM (MO), no HF 2·I part. ---
    // occ-occ: doo+doo^T; vir-vir: dvv+dvv^T; the frozen core–active block
    // (PySCF lines 125-129); occ-vir/vir-occ: z over every occupied orbital,
    // frozen core included (PySCF lines 134-135 + _response_dm1).
    let dm1mo = crate::zvector::correlation_density_mo(dens, imat, eps, Some(z))?;
    // Correlation density in AO, and the total (correlation + HF) density.
    let dm1_corr_ao = {
        let cp = c.dot(&dm1mo);
        cp.dot(&c.t())
    };
    let hf_dm1 = rhf.density_r();
    let dm1_total_ao = &dm1_corr_ao + hf_dm1;

    // --- im1 = C · Imat_pulay · C^T (Imat with vir-occ := occ-vir^T, PySCF 145) ---
    let mut imat_pulay = imat.clone();
    for a in 0..nvir {
        let a_mo = nocc_total + a;
        for i_mo in 0..nocc_total {
            imat_pulay[(a_mo, i_mo)] = imat[(i_mo, a_mo)];
        }
    }
    let im1 = {
        let cp = c.dot(&imat_pulay);
        cp.dot(&c.t())
    };

    // --- zeta_ao = C·(ζ ⊙ dm1mo)·C^T  +  make_rdm1e (PySCF lines 156-159, 169) ---
    let mut zeta_mo = Array2::<f64>::zeros((nmo, nmo));
    // ζ[i,j] = 0.5(ε_i+ε_j) on occ-occ AND vir-vir; ζ[vir,occ]=ε_i (occ energy);
    // ζ[occ,vir]=ε_i. Multiply element-wise by dm1mo.
    for p in 0..nmo {
        for q in 0..nmo {
            zeta_mo[(p, q)] = 0.5 * (eps[p] + eps[q]) * dm1mo[(p, q)];
        }
    }
    for a in 0..nvir {
        let a_mo = nocc_total + a;
        for i_mo in 0..nocc_total {
            zeta_mo[(a_mo, i_mo)] = eps[i_mo] * dm1mo[(a_mo, i_mo)];
            zeta_mo[(i_mo, a_mo)] = eps[i_mo] * dm1mo[(i_mo, a_mo)];
        }
    }
    let mut zeta_ao = {
        let cz = c.dot(&zeta_mo);
        cz.dot(&c.t())
    };
    // + plain-HF energy-weighted density Σ_i 2 ε_i C_i C_i^T.
    let nocc_hf = (mol.nelec() / 2) as usize;
    zeta_ao += &build_energy_weighted_density(rhf, nocc_hf);

    // --- vhf_s1occ = P_occ · get_veff(dm1_corr + dm1_corr^T) · P_occ (PySCF 161-163) ---
    // dm1_corr symmetric ⇒ dm1_corr+dm1_corr^T = 2·dm1_corr. PySCF's `get_veff(D)`
    // is `J[D] − ½K[D]` (the density D carries its own occupancy factor); here D is
    // the doubled 2·dm1_corr, so veff = J[2dm] − ½K[2dm] = 2J[dm] − K[dm] — NOT
    // the SCF `2J − K` convention on the doubled density. J[dm], K[dm] come from
    // the Z-vector solve (its right-hand-side build of the unrelaxed part plus
    // the converged matvec's build of the z part), so no J/K build runs here.
    acc.stop(dens_tok);
    let (j_corr, k_corr) = zv.corr_jk.as_ref().ok_or_else(|| {
        FerricError::Convergence(
            "RI-MP2 gradient: the Z-vector solution carries no correlation J/K (it did not \
             converge)"
                .into(),
        )
    })?;
    let two_dm_corr = 2.0 * &dm1_corr_ao;
    // J[2dm] − ½K[2dm] == PySCF get_veff(dm1+dm1^T).
    let veff_full = 2.0 * j_corr - k_corr;
    // P_occ = C_occ C_occ^T (HF-occupied AO projector).
    let c_occ_hf = c.slice(ndarray::s![.., ..nocc_hf]);
    let p_occ = c_occ_hf.dot(&c_occ_hf.t());
    let vhf_s1occ = p_occ.dot(&veff_full).dot(&p_occ);

    // --- Assemble with PySCF's explicit signs (grad/mp2.py lines 174-184). ---
    // hcore-deriv (+ nuclear-repulsion, once) with dm1_total; pass W=0 so the
    // overlap/Pulay terms are added explicitly below with the correct per-block
    // signs (im1/zeta/vhf are asymmetric or differently-signed).
    //
    // `ext`, when Some, adds exactly the two terms an external potential
    // contributes to a correlated gradient: the charge-electron
    // Hellmann-Feynman term with the RELAXED total density (dm1_total_ao,
    // built above) and the classical charge-nuclear/field-nuclear gradient
    // (added ONCE, here — see oneelectron_gradient's doc comment. The
    // z-vector/imat/zeta pipeline above never needs `ext` itself: it is built
    // from `rhf`'s Fock/orbital energies, which already carry the potential
    // via `hcore_with_external` at the SCF stage).
    let one_tok = acc.begin("lagr: 1e + ECP + overlap derivs");
    let zero_w = Array2::<f64>::zeros((c.nrows(), c.nrows()));
    let mut grad = oneelectron_gradient(mol, obs, &dm1_total_ao, &zero_w, ext)?;
    // ECP term Σ D_relaxed dV_ECP/dR (zero for an all-electron basis): V_ECP
    // is part of hcore (the RHF reference folds it in), so its derivative is
    // contracted with the same relaxed total density as dT/dR and dV_nuc/dR.
    grad += &ferric_scf::gradient::ecp_gradient(mol, obs, &dm1_total_ao)?;

    // Overlap (Pulay) contributions:
    //   + s1·im1 + s1^T·im1^T       →  + overlap_deriv_contract(im1)        (174-175)
    //   − s1·zeta − s1^T·zeta^T     →  − overlap_deriv_contract(zeta_ao)    (180-181)
    //   − 2·s1·vhf_s1occ            →  − overlap_deriv_contract(vhf_s1occ)  (183)
    // overlap_deriv_contract(M) = Σ_μν dS_μν (M+M^T)_μν, so it reproduces PySCF's
    // paired (s1 + s1^T) / ×2 conventions in one call per matrix (verified against
    // the RHF EWD term). Combine into one weight matrix.
    let w_overlap = &im1 - &zeta_ao - &vhf_s1occ;
    grad += &overlap_deriv_contract(obs, &w_overlap)?;
    acc.stop(one_tok);

    // 2e-integral-derivative: bilinear Γ(hf_dm1, hf_dm1 + 2·dm1_corr) (PySCF 184,
    // dm1p = hf_dm1 + 2·dm1). ferric's twoelectron_gradient(X) = −∂veff(X)·X for
    // the HF case; the bilinear form generalizes it to −∂veff(hf_dm1)·dm1p.
    let dm1p = hf_dm1 + &two_dm_corr;
    grad += &acc.time("lagr: 2e derivs", || {
        jk.two_electron_gradient_bilinear(mol, ref_op, hf_dm1, &dm1p)
    })?;

    Ok(grad)
}

/// 3-center + 2-center RI integral-response gradient terms.
///
/// Factored out of [`rimp2_gradient_analytical`] so the P7-parallelized region
/// (x_ov par-i build, aux-shell 3c-derivative assembly, aux-pair 2c-derivative
/// assembly) can be exercised in isolation — e.g. by the thread-count
/// bit-identity test — with fixed precomputed intermediates, independent of the
/// z-vector/JK pipeline upstream. Returns just the 3c+2c contribution as a
/// `(natoms, 3)` array; the caller adds it onto the relaxed-density HF gradient.
pub(crate) fn integral_response_gradient_3c2c(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    inter: &crate::rimp2::Mp2Intermediates,
    c: &Array2<f64>,
) -> Result<Array2<f64>, FerricError> {
    integral_response_gradient_3c2c_timed(
        mol,
        obs,
        dfbs,
        op,
        inter,
        c,
        &mut PhaseAccumulator::new(),
    )
}

/// [`integral_response_gradient_3c2c`] with its phases recorded in `acc`
/// (inert unless `FERRIC_TIMING` is set; the arithmetic is the same either way).
fn integral_response_gradient_3c2c_timed(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    inter: &crate::rimp2::Mp2Intermediates,
    c: &Array2<f64>,
    acc: &mut PhaseAccumulator,
) -> Result<Array2<f64>, FerricError> {
    // 3-center derivative: Σ_{P,μ,ν} G3c_{P,μ,ν} * d(P|μν)/dR
    // G3c = "effective density" contracted with t2-weighted amplitudes
    let nocc = inter.nocc;
    let nvir = inter.nvir;
    let naux = inter.naux;
    let nov = nocc * nvir;
    // --- memory plane: the (naux, nov) MO-side tensors this function builds.
    //
    // `inter`'s own tensors (t2, b_ov, v_inv_sqrt) are charged by their
    // BUILDER via `Mp2Intermediates::_charge`, so they are deliberately NOT
    // re-charged here -- doing so would double-debit one allocation, the
    // mistake `Mp2Intermediates::uncharged` was named to prevent.
    //
    // What IS ours, and co-resident from here to the end of the function:
    //   x_ov     (naux, nov)
    //   y_ov     (naux, nov)   = V^{-1/2}ᵀ · x_ov
    //   c_fit    (naux, nov)   = V^{-1/2}ᵀ · b_ov   (built later, still live)
    //   gamma_2c (naux, naux)
    // HARD, because there is no fallback: these are dense GEMM outputs with no
    // streaming or blocked variant in this function. A soft charge whose
    // `None` branch does not actually stream would be a lie, so it hard-errors
    // with the plan's per-term breakdown instead.
    //
    // The guard is bound for the whole function body: all four tensors are
    // still live at the 2-centre block at the bottom.
    let _mo_charge = {
        let per = naux.saturating_mul(nov).saturating_mul(8);
        let gamma = naux.saturating_mul(naux).saturating_mul(8);
        ferric_core::memory::pool::reserve_global(
            "RI-MP2 gradient x_ov/y_ov/c_fit + gamma_2c",
            per.saturating_mul(3).saturating_add(gamma),
        )?
    };

    // --- memory plane: the per-rayon-worker transients.
    //
    // SOFT, and derived from `rayon::current_num_threads()` rather than
    // frozen: hard-charging a quantity that reads the thread count would make
    // ADMISSION depend on `RAYON_NUM_THREADS`, so the same job would be
    // accepted on 4 workers and refused on 12. That is the nondeterminism
    // `charge_mo_side_soft` documents at length, and the standing rule that
    // the migration must not refuse a job the current tree completes.
    //
    // The fallback is real and needs no new code: rayon's work-stealing means
    // the live transient count is bounded by however many workers are actually
    // active, and both loops make progress down to a single worker. The `None`
    // branch is therefore not a claim about a path that does not exist.
    //
    //   tt_i    (nvir, nov)  in the x_ov build
    //   g3c_sp  (max_np, nbf, nbf) in the 3-centre block
    // The two loops do not overlap, so the larger of the two is the peak.
    //
    // # Why this soft charge cannot starve a downstream hard plane
    //
    // A bare `try_reserve` is GREEDY -- it takes bytes whenever they happen to
    // fit, with no regard for a MANDATORY allocation that asks next, which is
    // how a soft gate can refuse a job that would otherwise have run (see the
    // measured table in `ferric_rpa::run_pdep_rpa`, where an optional
    // quadrature scratch starved the DF 3-index tensor).
    //
    // That cannot happen here, for a structural reason rather than a lucky
    // one: this is the LAST pool reservation the function takes. The hard
    // MO-side charge above is already held, and everything after this point
    // allocates either libint2 derivative engines (not on the ledger at all)
    // or `(natoms, 3)` partials. There is no later hard plane for a greedy
    // soft charge to starve. If one is ever added below, this charge must
    // become `soft + downstream_hard <= available` instead.
    let _worker_charge = {
        let workers = rayon::current_num_threads().max(1);
        let tt_i = crate::zvector::x_ov_worker_bytes(nocc, nvir);
        let max_np = dfbs.shell_dims().iter().copied().max().unwrap_or(0);
        let nbas = obs.nbasis();
        let g3c = max_np
            .saturating_mul(nbas)
            .saturating_mul(nbas)
            .saturating_mul(8);
        crate::rimp2::charge_mo_side_soft(
            "RI-MP2 gradient per-worker transients (tt_i / g3c_sp)",
            workers.saturating_mul(tt_i.max(g3c)),
        )
    };

    // X^P_{ia} = Σ_{jb} T̃_{ij,ab} B^P_{jb} (T̃ = 2t − t̄ for MP2, the
    // spin-scaled pair weight otherwise), one pooled GEMM per occupied i (the
    // same object the Z-vector's Imat build uses).
    let xov_tok = acc.begin("resp: x_ov (per-i GEMMs)");
    let x_ov = inter.x_ov()?;
    acc.stop(xov_tok);
    let y_ov = acc.time("resp: y_ov = V^-1/2 x_ov", || {
        with_blas_threads(opt_in_blas_threads(), || inter.v_inv_sqrt.t().dot(&*x_ov))
    });
    let channel = RiResponseChannel {
        y_ov: &y_ov,
        b_ov: &inter.b_ov,
        c_occ: c
            .slice(ndarray::s![.., inter.first_occ..inter.first_occ + nocc])
            .to_owned(),
        c_vir: c
            .slice(ndarray::s![
                ..,
                inter.nocc_total..inter.nocc_total + inter.nvir
            ])
            .to_owned(),
        weight: 2.0,
    };
    ri_response_gradient_channels(
        mol,
        obs,
        dfbs,
        op,
        &inter.v_inv_sqrt,
        std::slice::from_ref(&channel),
        acc,
    )
}

/// One spin channel of the RI 3c/2c integral response
/// ([`ri_response_gradient_channels`]): the `V^{-1/2}`-dressed amplitude
/// weight `y_ov = V^{-1/2}ᵀ x_ov` and the dressed `B(P|ia)` of the same
/// occupied (`c_occ`) and virtual (`c_vir`) orbitals, shape
/// `(naux, nocc·nvir)` each, and the factor `weight` the channel enters
/// with. The closed-shell RI-MP2 response is one channel of weight 2 (the
/// 2-PDM factor `Γ2 = 2·(2t − t̄)`); the unrestricted one is one channel per
/// spin of weight 1, with `x_ov^σ` the per-spin energy weight.
pub(crate) struct RiResponseChannel<'a> {
    /// `V^{-1/2}ᵀ x_ov`, `(naux, nocc·nvir)`.
    pub(crate) y_ov: &'a Array2<f64>,
    /// Dressed `B(P|ia)`, `(naux, nocc·nvir)`.
    pub(crate) b_ov: &'a Array2<f64>,
    /// Active occupied MO coefficients, `(nao, nocc)`.
    pub(crate) c_occ: Array2<f64>,
    /// Virtual MO coefficients, `(nao, nvir)`.
    pub(crate) c_vir: Array2<f64>,
    /// The channel's factor.
    pub(crate) weight: f64,
}

/// The RI 3c/2c integral-response gradient of a sum of channels:
///
/// ```text
///   3c:  Σ_{P,μν} [Σ_ch w (G_ch + G_chᵀ)]_{P,μν} d(P|μν)/dR,   G_ch,P = C_occ Y_P C_virᵀ
///   2c:  Σ_{PQ} [−Σ_ch w C_fit,ch y_chᵀ]_{PQ} d(P|Q)/dR,        C_fit = V^{-1/2}ᵀ B
/// ```
///
/// (`Y_P` the row `P` of `y_ov` reshaped `(nocc, nvir)`), for a shared
/// metric factor `v_inv_sqrt`. One channel of weight 2 is the closed-shell
/// arithmetic of [`integral_response_gradient_3c2c`] exactly.
pub(crate) fn ri_response_gradient_channels(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    v_inv_sqrt: &Array2<f64>,
    channels: &[RiResponseChannel<'_>],
    acc: &mut PhaseAccumulator,
) -> Result<Array2<f64>, FerricError> {
    let mut grad = Array2::<f64>::zeros((mol.atoms.len(), 3));
    // Back-transform X to AO and contract with 3-center derivative integrals,
    // blocked over the aux SHELL index. For each aux shell sp we build only its
    // g3c slab G3c_{p,μ,ν} = Σ_{ia} X^p_{ia} C_{μi} C_{νa} (symmetrized), then
    // contract it with that shell's derivative block. Peak g3c footprint is one
    // aux-shell slab (np, nbf, nbf) instead of the full (naux, nbf, nbf) tensor.
    let nbas = obs.nbasis();
    let d3c_tok = acc.begin("resp: 3c derivs");
    {
        use ferric_integrals::engine::Engine;
        use rayon::prelude::*;
        let nsh_obs = obs.nshells();
        let nsh_df = dfbs.nshells();
        let dims_obs = obs.shell_dims();
        let offs_obs = obs.shell_offsets();
        let dims_df = dfbs.shell_dims();
        let offs_df = dfbs.shell_offsets();
        let sh2at_obs = obs.shell_to_atom();
        let sh2at_df = dfbs.shell_to_atom();
        let natoms = mol.atoms.len();

        // Surface any engine-construction error up front (serial, cheap) so the
        // per-worker rebuilds inside for_each_init cannot fail for the same args
        // (mirrors ferric_integrals::threeindex::eri3_tensor).
        Engine::new_3center_deriv(op, obs, dfbs, DF_ERI_PRECISION)?;

        // Axis: aux shells `sp`. Each sp is independent (own g3c slab, own deriv
        // engine call) and produces a (natoms, 3) partial. Reduction must not use
        // a rayon fold/reduce tree (thread-count-dependent FP association) or a
        // shared accumulator (data race) — instead: par-map sp -> partial via
        // for_each_init (one Engine per rayon worker), `collect` into an
        // sp-ordered Vec (IndexedParallelIterator preserves order regardless of
        // worker count), then fold serially in ascending sp order. This mirrors
        // ferric_scf::reduce::grouped_deterministic_sum's group-order-fold
        // discipline without depending on ferric-scf (mp2 does not link it);
        // natoms is small so no banding is needed — the live set is one
        // (natoms,3) partial per aux shell, negligible memory.
        let partials: Vec<Array2<f64>> = (0..nsh_df)
            .into_par_iter()
            .map_init(
                || {
                    Engine::new_3center_deriv(op, obs, dfbs, DF_ERI_PRECISION)
                        .expect("3-center deriv engine (pre-validated)")
                },
                |eng3d, sp| {
                    let np = dims_df[sp];
                    let pf0 = offs_df[sp];
                    let mut local_grad = Array2::<f64>::zeros((natoms, 3));

                    // g3c for just this aux shell's rows: (np, nbf, nbf), symmetrized.
                    // For each aux fn p: X_p is (nocc, nvir); G_raw = C_occ · X_p · C_vir^T,
                    // then G3c_p = G_raw + G_raw^T (matches the old full-tensor symmetrize,
                    // including the ×2 on the diagonal via mu==nu).
                    let mut g3c_sp = ndarray::Array3::<f64>::zeros((np, nbas, nbas));
                    for p in 0..np {
                        let pf = pf0 + p;
                        let mut g_slot = g3c_sp.slice_mut(ndarray::s![p, .., ..]);
                        for (n_ch, ch) in channels.iter().enumerate() {
                            let (nocc, nvir) = (ch.c_occ.ncols(), ch.c_vir.ncols());
                            let x_p = ch
                                .y_ov
                                .slice(ndarray::s![pf, ..])
                                .into_shape_with_order((nocc, nvir))
                                .unwrap();
                            // G_raw_{μν} = Σ_{ia} X^p_{ia} C_{μi} C_{νa} = C_occ · X_p · C_vir^T
                            // Symmetrized: dE/d(P|μν)_raw = g_raw[μν] + g_raw[νμ] (the aux fn P
                            // couples ia symmetrically; a raw 3c integral (P|μν) and its μ↔ν
                            // transpose share the derivative). g_raw + g_raw^T doubles the
                            // diagonal correctly (matches the FD single-element probe).
                            // The 3-center weight carries the closed-shell 2-PDM factor
                            // Γ2 = 2·(2t−t̄) (PySCF `part_dm2 = 4t − 2t^T`, grad/mp2.py
                            // lines 61-62). `x_ov`/`y_ov` are built with the ENERGY weight
                            // (2t−t̄) (shared with the Imat/energy path), so the separable
                            // 2-PDM gradient needs an explicit ×2 here. Verified: the term
                            // then equals PySCF's `dm2buf·int2e_ip1` contribution and drives
                            // both H2 (nocc=1) and H2O (nocc=5) analytic−FD to ~1e-9.
                            let g_raw = ch.c_occ.dot(&x_p).dot(&ch.c_vir.t());
                            let g_sym = ch.weight * (&g_raw + &g_raw.t());
                            if n_ch == 0 {
                                g_slot.assign(&g_sym);
                            } else {
                                g_slot += &g_sym;
                            }
                        }
                    }

                    for (s1, s2) in Triangle::Lower.pairs(nsh_obs) {
                        if let Some(deriv) = eng3d.compute_eri3_deriv(obs, dfbs, sp, s1, s2) {
                            let n1 = dims_obs[s1];
                            let n2 = dims_obs[s2];
                            let block_sz = np * n1 * n2;
                            let sym12 = s1 != s2;

                            for p in 0..np {
                                for i in 0..n1 {
                                    for j in 0..n2 {
                                        let mu = offs_obs[s1] + i;
                                        let nu = offs_obs[s2] + j;
                                        let idx = (p * n1 + i) * n2 + j;

                                        let gval = if sym12 {
                                            g3c_sp[(p, mu, nu)] + g3c_sp[(p, nu, mu)]
                                        } else {
                                            g3c_sp[(p, mu, nu)]
                                        };

                                        // 9 derivative blocks: [dP_x, dP_y, dP_z, d1_x, d1_y, d1_z, d2_x, d2_y, d2_z]
                                        let atom_p = sh2at_df[sp];
                                        let atom_1 = sh2at_obs[s1];
                                        let atom_2 = sh2at_obs[s2];

                                        for coord in 0..3 {
                                            let dp = deriv[coord * block_sz + idx];
                                            let d1 = deriv[(3 + coord) * block_sz + idx];
                                            let d2 = deriv[(6 + coord) * block_sz + idx];

                                            local_grad[(atom_p, coord)] += gval * dp;
                                            local_grad[(atom_1, coord)] += gval * d1;
                                            local_grad[(atom_2, coord)] += gval * d2;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    local_grad
                },
            )
            .collect();

        // Serial fold in ascending sp order — the determinism anchor (same
        // discipline as grouped_deterministic_sum, just without banding since
        // the partials are tiny).
        for p in &partials {
            grad += p;
        }
    }

    // 2-center metric derivative: Σ_{PQ} Γ^2c_{PQ} * d(P|Q)/dR. This GEMM sits
    // between two rayon regions (the 3c-derivative fan-out above has already
    // collected/returned; the 2c-derivative fan-out below hasn't started) —
    // outside any rayon region itself. Opt-in BLAS raise via
    // FERRIC_BLAS_THREADS (default: the rayon pool size; 1 on a rayon worker).
    // 2-center metric-derivative weight Γ2c for V^{-1/2} fitting. Deriving the RI
    // energy `E = Σ Γ_ia,jb (ia|P) V^{-1}_PQ (Q|jb)` w.r.t. R gives the 2-center
    // term `Σ_PQ Γ2c_PQ dV_PQ` with base weight `−½·C·y_ov^T`, where
    // `C = V^{-1}(P|ov) = V^{-1/2}·b_ov` (the Coulomb-fitted 3-index integrals) and
    // `y_ov = V^{-1/2}·x_ov` (the same V^{-1/2}-dressed amplitudes the 3-center term
    // uses). The pair loop below symmetrizes (Γ2c_PQ + Γ2c_QP), so the asymmetric
    // C·y^T is contracted correctly. (The prior `−½ x_ov·x_ov^T` form was wrong — it
    // omitted the C factor and used x_ov instead of the fitted C/y pair.)
    //
    // The base weight is scaled by 4: the SAME closed-shell 2-PDM factor 2 the
    // 3-center term carries (Γ2 = 2·(2t−t̄)), PLUS a second factor 2 because the
    // metric appears on BOTH fitting legs — differentiating V^{-1} = −V^{-1}·dV·V^{-1}
    // contracts symmetrically against the P and Q legs. Verified against PySCF's
    // `part_dm2·int2e_ip1` DF-metric response and the frozen-amplitude FD (H2 + H2O
    // analytic−FD ~1e-9; the pre-fix ×1 weight left H2O ~1e-2 off).
    acc.stop(d3c_tok);
    let g2c_tok = acc.begin("resp: Gamma_2c GEMMs");
    let mut gamma_2c = Array2::<f64>::zeros((v_inv_sqrt.ncols(), v_inv_sqrt.ncols()));
    for (n_ch, ch) in channels.iter().enumerate() {
        let c_fit = with_blas_threads(opt_in_blas_threads(), || v_inv_sqrt.t().dot(ch.b_ov));
        let g = with_blas_threads(opt_in_blas_threads(), || {
            -ch.weight * c_fit.dot(&ch.y_ov.t())
        });
        if n_ch == 0 {
            gamma_2c = g;
        } else {
            gamma_2c += &g;
        }
    }
    acc.stop(g2c_tok);
    let d2c_tok = acc.begin("resp: 2c derivs");

    {
        use ferric_integrals::engine::Engine;
        use rayon::prelude::*;
        let nsh_df = dfbs.nshells();
        let dims_df = dfbs.shell_dims();
        let offs_df = dfbs.shell_offsets();
        let sh2at_df = dfbs.shell_to_atom();
        let natoms = mol.atoms.len();

        Engine::new_2center_deriv(op, dfbs, DF_ERI_PRECISION)?;

        // Axis: aux shell `sp` (outer loop of the sp>=sq triangle). Same
        // par-map + sp-ordered collect + serial fold discipline as the 3c block
        // above — each sp owns the full sq<=sp inner sweep as its unit of work,
        // so partials are independent and the fold order is sp-ascending only.
        let partials: Vec<Array2<f64>> = (0..nsh_df)
            .into_par_iter()
            .map_init(
                || {
                    Engine::new_2center_deriv(op, dfbs, DF_ERI_PRECISION)
                        .expect("2-center deriv engine (pre-validated)")
                },
                |eng2d, sp| {
                    let mut local_grad = Array2::<f64>::zeros((natoms, 3));
                    for sq in 0..=sp {
                        if let Some(deriv) = eng2d.compute_eri2_deriv(dfbs, sp, sq) {
                            let np = dims_df[sp];
                            let nq = dims_df[sq];
                            let block_sz = np * nq;
                            let sym_pq = sp != sq;

                            for p in 0..np {
                                for q in 0..nq {
                                    let pf = offs_df[sp] + p;
                                    let qf = offs_df[sq] + q;
                                    let idx = p * nq + q;

                                    let gval = if sym_pq {
                                        gamma_2c[(pf, qf)] + gamma_2c[(qf, pf)]
                                    } else {
                                        gamma_2c[(pf, qf)]
                                    };

                                    let atom_p = sh2at_df[sp];
                                    let atom_q = sh2at_df[sq];

                                    for coord in 0..3 {
                                        let dp = deriv[coord * block_sz + idx];
                                        let dq = deriv[(3 + coord) * block_sz + idx];

                                        local_grad[(atom_p, coord)] += gval * dp;
                                        local_grad[(atom_q, coord)] += gval * dq;
                                    }
                                }
                            }
                        }
                    }
                    local_grad
                },
            )
            .collect();

        // Serial fold in ascending sp order.
        for p in &partials {
            grad += p;
        }
    }
    acc.stop(d2c_tok);

    Ok(grad)
}

/// The analytical SCS-MP2 nuclear gradient, `d(E_HF + c_os E_os +
/// c_ss E_ss)/dR`: the relaxed RI-MP2 gradient with the pair weight
/// `T̃ = (c_os + c_ss) t − c_ss t̄` in place of `2t − t̄` and the
/// correspondingly scaled unrelaxed densities ([`SpinScaling`] has the
/// derivation). `config.c_os = config.c_ss = 1` is
/// [`rimp2_gradient_analytical`] bit for bit.
///
/// Frozen core (`config.frozen_core`) and a density-fitted (RI-JK)
/// reference are supported exactly as in [`rimp2_gradient_analytical`]:
/// both act on the Z-vector/Lagrangian side, which the scaling reaches only
/// through `Imat` and the densities.
#[allow(clippy::too_many_arguments)]
pub fn scs_mp2_gradient_analytical(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    rhf: &ScfResult,
    config: &crate::scs::ScsMp2Config,
    ext: Option<&ExternalPotential>,
) -> Result<Array2<f64>, FerricError> {
    ferric_scf::x2c::refuse_relativistic(rhf.relativistic, "SCS-MP2 analytic gradient")?;
    let mut acc = PhaseAccumulator::new().report_on_drop("SCS-MP2 gradient");
    rimp2_gradient_analytical_timed(
        mol,
        obs,
        dfbs,
        op,
        bounds,
        rhf,
        &scs_rimp2_config(config),
        scs_scaling(config),
        ext,
        ZvectorControls::DEFAULT,
        &mut acc,
    )
}

/// The RI-MP2 configuration [`crate::scs::scs_mp2`] computes its energy
/// with.
pub(crate) fn scs_rimp2_config(config: &crate::scs::ScsMp2Config) -> RiMp2Config {
    RiMp2Config {
        frozen_core: config.frozen_core,
        memory_budget_bytes: config.memory_budget_bytes,
        ..Default::default()
    }
}

pub(crate) fn scs_scaling(config: &crate::scs::ScsMp2Config) -> SpinScaling {
    SpinScaling {
        c_os: config.c_os,
        c_ss: config.c_ss,
    }
}

/// Compute the total RI-MP2 energy and its analytical nuclear gradient at a
/// single geometry: solve RHF, then run `rimp2_gradient_analytical`.
///
/// Mirrors `ferric_rpa::gradient::total_rpa_gradient`'s energy+gradient
/// pairing so `ferric_mp2::optimize::optimize_geometry_rimp2` can drive a
/// BFGS loop the same way `ferric_rpa::optimize::optimize_geometry_rpa`
/// does for RPA. `E_total = E_HF + E_MP2`; the returned gradient is
/// dE_total/dR (analytical, not finite-difference).
pub fn total_rimp2_gradient(
    mol: &Molecule,
    obs_basis: &BasisSet,
    aux_basis: &BasisSet,
    op: Operator,
    mp2_config: &RiMp2Config,
    ext: Option<&ExternalPotential>,
) -> Result<(f64, Array2<f64>), FerricError> {
    total_rimp2_gradient_warm(
        mol,
        obs_basis,
        aux_basis,
        op,
        mp2_config,
        ext,
        &mut ScfWarmStart::new(false),
    )
}

/// [`total_rimp2_gradient`] with its RHF solved through `warm`
/// ([`ferric_scf::warm_start::solve_rhf_warm`]): started from the carried
/// orbitals of the previous geometry when the carrier allows it, retried cold
/// if that fails, and recorded for the next geometry. A disabled carrier is
/// exactly [`total_rimp2_gradient`].
pub fn total_rimp2_gradient_warm(
    mol: &Molecule,
    obs_basis: &BasisSet,
    aux_basis: &BasisSet,
    op: Operator,
    mp2_config: &RiMp2Config,
    ext: Option<&ExternalPotential>,
    warm: &mut ScfWarmStart,
) -> Result<(f64, Array2<f64>), FerricError> {
    total_rimp2_gradient_on(
        mol,
        obs_basis,
        aux_basis,
        op,
        mp2_config,
        ext,
        &ScfJk::exact(),
        warm,
    )
}

/// The four-centre reference: [`ScfJk`] `"exact"` with the direct exchange
/// builder.
#[deprecated(note = "use ferric_scf::scf_jk::ScfJk::exact()")]
pub fn exact_scf_jk() -> ScfJk {
    ScfJk::exact()
}

/// [`total_rimp2_gradient_warm`] on the reference J/K route `scf_jk`:
/// `"exact"` (four-centre, the default of every other entry point) or
/// `"rijk"` (RI-J + RI-K on `scf_jk.aux`, the SCF, Z-vector and two-electron
/// derivative terms all fitted;
/// `book/src/15-correlated-gradients/02-rimp2-gradient.md#rimp2-gradient-fitted-ri-jk-reference`).
/// The
/// gradient is that of the energy the fitted SCF and RI-MP2 compute.
/// `"rijcosx"` is an error: there is no COSX exchange response here.
#[allow(clippy::too_many_arguments)]
pub fn total_rimp2_gradient_on(
    mol: &Molecule,
    obs_basis: &BasisSet,
    aux_basis: &BasisSet,
    op: Operator,
    mp2_config: &RiMp2Config,
    ext: Option<&ExternalPotential>,
    scf_jk: &ScfJk,
    warm: &mut ScfWarmStart,
) -> Result<(f64, Array2<f64>), FerricError> {
    total_mp2_gradient_scaled_on(
        mol,
        obs_basis,
        aux_basis,
        op,
        op,
        mp2_config,
        SpinScaling::MP2,
        ext,
        scf_jk,
        warm,
    )
}

/// The total SCS-MP2 energy `E_HF + c_os E_os + c_ss E_ss` (the energy
/// [`crate::scs::scs_mp2`] reports, Coulomb operator) and its analytical
/// nuclear gradient ([`scs_mp2_gradient_analytical`]) at one geometry, the
/// reference SCF on `scf_jk` (`"exact"` or `"rijk"`, as in
/// [`total_rimp2_gradient_on`]) and warm-started through `warm`.
pub fn total_scs_mp2_gradient_on(
    mol: &Molecule,
    obs_basis: &BasisSet,
    aux_basis: &BasisSet,
    config: &crate::scs::ScsMp2Config,
    ext: Option<&ExternalPotential>,
    scf_jk: &ScfJk,
    warm: &mut ScfWarmStart,
) -> Result<(f64, Array2<f64>), FerricError> {
    total_mp2_gradient_scaled_on(
        mol,
        obs_basis,
        aux_basis,
        Operator::coulomb(),
        Operator::coulomb(),
        &scs_rimp2_config(config),
        scs_scaling(config),
        ext,
        scf_jk,
        warm,
    )
}

/// [`total_rimp2_gradient_on`] for the spin-component-scaled energy
/// `scaling`. `SpinScaling::MP2` takes the energy from [`ri_mp2`]; any
/// other scaling from [`ri_mp2_spin_components`] as
/// `E_HF + c_os E_os + c_ss E_ss`, the arithmetic of [`crate::scs::scs_mp2`].
/// `ref_op` is the reference SCF's operator, `corr_op` the operator of the
/// correlation energy's `(P|ia)` integrals and RI metric (the same for
/// RI-MP2 and SCS-MP2; erfc on a Coulomb reference for attenuated RI-MP2).
#[allow(clippy::too_many_arguments)]
pub(crate) fn total_mp2_gradient_scaled_on(
    mol: &Molecule,
    obs_basis: &BasisSet,
    aux_basis: &BasisSet,
    ref_op: Operator,
    corr_op: Operator,
    mp2_config: &RiMp2Config,
    scaling: SpinScaling,
    ext: Option<&ExternalPotential>,
    scf_jk: &ScfJk,
    warm: &mut ScfWarmStart,
) -> Result<(f64, Array2<f64>), FerricError> {
    let reference = solve_rhf_reference(
        mol, obs_basis, aux_basis, ref_op, mp2_config, ext, scf_jk, warm,
    )?;
    reference.with_kept(|r| {
        let term = CorrelationTerm {
            op: corr_op,
            scaling,
        };
        mp2_energy_and_gradient_on(mol, r, term, mp2_config, ext)
    })
}

/// The energy and gradient of [`total_mp2_gradient_scaled_on`] on its
/// converged reference.
fn mp2_energy_and_gradient_on(
    mol: &Molecule,
    reference: &RhfReference,
    term: CorrelationTerm,
    mp2_config: &RiMp2Config,
    ext: Option<&ExternalPotential>,
) -> Result<(f64, Array2<f64>), FerricError> {
    let RhfReference {
        rhf,
        obs,
        dfbs,
        bounds,
        ..
    } = reference;
    let CorrelationTerm {
        op: corr_op,
        scaling,
    } = term;
    let mut acc = PhaseAccumulator::new().report_on_drop("RI-MP2 energy + gradient");
    let inter =
        rimp2_gradient_intermediates_timed(mol, obs, dfbs, corr_op, rhf, mp2_config, &mut acc)?;
    let energy = if energy_is_the_intermediates(mp2_config, scaling) {
        // The intermediates hold E_os + E_ss from the same B[P,ia] as the
        // energy driver, so the 3c integrals are not built a second time.
        rhf.energy + scaling.c_os * inter.e_mp2
    } else {
        acc.time("ri_mp2 energy", || {
            if scaling == SpinScaling::MP2 {
                ri_mp2(mol, obs, dfbs, corr_op, rhf, mp2_config).map(|r| r.total_energy)
            } else {
                let (sc, _) = ri_mp2_spin_components(mol, obs, dfbs, corr_op, rhf, mp2_config)?;
                Ok(rhf.energy + (scaling.c_os * sc.e_os + scaling.c_ss * sc.e_ss))
            }
        })?
    };
    let grad = rimp2_gradient_from_intermediates_timed(
        mol,
        obs,
        dfbs,
        corr_op,
        bounds,
        rhf,
        mp2_config,
        scaling,
        inter,
        ext,
        ZvectorControls::DEFAULT,
        &mut acc,
    )?;
    Ok((energy, grad))
}

/// Whether the correlation energy `ri_mp2` would report for `config` and
/// `scaling` is `c · e_mp2` of the gradient's own intermediates: equal spin
/// scaling `c_os = c_ss = c`, and nothing the intermediates do not apply
/// (QQR-3 3c screening, a decoupled metric operator, kappa regularization).
fn energy_is_the_intermediates(config: &RiMp2Config, scaling: SpinScaling) -> bool {
    scaling.c_os == scaling.c_ss
        && config.eri3_screen_thresh.is_none_or(|t| t == 0.0)
        && config.metric_op.is_none()
        && config.kappa.is_none()
}

/// The Coulomb (`ref_op`) RHF reference of the closed-shell total-gradient
/// drivers at `density_conv = 1e-9`, on `scf_jk` (`"exact"` or `"rijk"`;
/// the fitted route's whole peak is checked against
/// `mp2_config.memory_budget_bytes` before any integral), warm-started
/// through `warm`, with its prepared bases and Schwarz bounds.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_rhf_reference(
    mol: &Molecule,
    obs_basis: &BasisSet,
    aux_basis: &BasisSet,
    ref_op: Operator,
    mp2_config: &RiMp2Config,
    ext: Option<&ExternalPotential>,
    scf_jk: &ScfJk,
    warm: &mut ScfWarmStart,
) -> Result<RhfReference, FerricError> {
    if scf_jk.mode == ScfJkMode::RiJCosx {
        return Err(FerricError::General(
            "RI-MP2 gradient: scf_jk = \"rijcosx\" is not supported (no COSX exchange \
             response); use \"exact\" or \"rijk\""
                .into(),
        ));
    }
    let ctx = ferric_core::parallel::ParallelContext::default();
    let obs = PreparedBasis::new(mol, obs_basis)?;
    let dfbs = PreparedBasis::new(mol, aux_basis)?;
    // Tight SCF via density_conv (reachable under the ΔP gate); energy_conv left
    // at the loose default — a tight 1e-10 would hang at MaxIter. See total_energy above.
    // A geometry task: an unset RI-J precision resolves to f64 (no effect on
    // the four-centre route).
    let mut rhf_cfg = RhfConfig::gradient_reference(ext.cloned()).for_geometry_task();
    scf_jk.apply(&mut rhf_cfg);
    // The route's J/K digest, when it names one (unset keeps the base
    // config's): the SCF records it on `bounds`, which the Z-vector
    // response reuses.
    if scf_jk.jk_digest.is_some() {
        rhf_cfg.jk_digest = scf_jk.jk_digest;
    }
    // ... and its shared-primitive kernel setting, likewise.
    if scf_jk.gc_kernel.is_some() {
        rhf_cfg.gc_kernel = scf_jk.gc_kernel;
    }
    if let (ScfJkMode::RiJk, Some(aux)) = (scf_jk.mode, scf_jk.aux.as_ref()) {
        // The fitted route keeps the reference's RI-J/RI-K tensors through
        // the gradient: check the whole peak before any integral, and size
        // the reference's tensors by the same budget.
        let shape = crate::gradient_memory::FittedGradientShape::new(
            mol,
            &obs,
            &dfbs,
            aux,
            mp2_config.frozen_core,
        )?;
        crate::gradient_memory::preflight_fitted_gradient(shape, mp2_config.memory_budget_bytes)?;
        rhf_cfg.three_index_budget_bytes = mp2_config.memory_budget_bytes.unwrap_or(0);
        // ... and hand the SCF's raw (P|μν) tensor (and its DF-K metric
        // `eigh`) to the gradient's J/K response and DF-K derivative, which
        // would otherwise rebuild them (`ferric_scf::raw_handoff`). The plan
        // above already holds the RI-J raw tensor resident from the
        // reference SCF to the end of the gradient.
        rhf_cfg = ferric_scf::raw_handoff::with_fresh_handoff(&rhf_cfg);
    }
    let bounds = SchwarzBounds::compute(ref_op, &obs)?;
    let rhf = solve_rhf_warm(&ctx, mol, &obs, ref_op, &bounds, &rhf_cfg, warm)?;
    if !rhf.converged {
        return Err(FerricError::ScfConvergence {
            iterations: rhf.iterations,
            last_energy: rhf.energy,
        });
    }
    Ok(RhfReference {
        rhf,
        obs,
        dfbs,
        bounds,
        handoff: rhf_cfg.raw_handoff,
    })
}

/// The converged reference of [`solve_rhf_reference`]: the RHF, its prepared
/// orbital and correlation-aux bases, its Schwarz bounds, and the hand-off
/// carrying what its fitted SCF kept for the gradient (`None` on the
/// four-centre route). Run the gradient inside [`RhfReference::with_kept`]
/// so it reads them.
pub(crate) struct RhfReference {
    pub(crate) rhf: ScfResult,
    pub(crate) obs: PreparedBasis,
    pub(crate) dfbs: PreparedBasis,
    pub(crate) bounds: SchwarzBounds,
    handoff: Option<ferric_scf::raw_handoff::RawHandoff>,
}

impl RhfReference {
    /// Run `f` (the gradient on this reference) with the SCF's kept raw
    /// tensor and metric `eigh` available to its fitted J/K set-up and DF-K
    /// derivative ([`ferric_scf::raw_handoff::with_kept`]); whatever `f` does
    /// not take is dropped when it returns.
    pub(crate) fn with_kept<T>(&self, f: impl FnOnce(&Self) -> T) -> T {
        ferric_scf::raw_handoff::with_kept(self.handoff.as_ref(), || f(self))
    }
}

/// One correlation term of a closed-shell energy that is a sum of
/// RI-MP2-shaped terms on one Coulomb reference: the spin-component scaling
/// `scaling` of RI-MP2 with `op` in the `(P|ia)` integrals and the RI metric.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CorrelationTerm {
    pub(crate) op: Operator,
    pub(crate) scaling: SpinScaling,
}

/// `d(E_HF + Σ_k E_k)/dR` on the converged RHF `rhf` (J/K route `bounds`),
/// `E_k` the correlation energy of `terms[k]`: one relaxed Lagrangian and
/// ONE Z-vector (`book/src/15-correlated-gradients/02-rimp2-gradient.md#rimp2-gradient`). Each term
/// contributes its own `Imat_k`
/// and unrelaxed density (on `op_k`, with its scaling) and its own 3c/2c
/// response; the Z-vector right-hand side, the relaxed density and every
/// reference-side term are linear in `(Σ Imat_k, Σ P_k)`. The terms are
/// built one at a time, so only one term's intermediates are resident.
#[allow(clippy::too_many_arguments)]
pub(crate) fn rimp2_terms_gradient_timed(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    terms: &[CorrelationTerm],
    bounds: &SchwarzBounds,
    rhf: &ScfResult,
    config: &RiMp2Config,
    ext: Option<&ExternalPotential>,
    controls: ZvectorControls,
    acc: &mut PhaseAccumulator,
) -> Result<Array2<f64>, FerricError> {
    check_closed_reference(mol, rhf, config)?;
    let rhf = &*rhf.retained()?;
    let mut sum: Option<(
        ferric_core::orbitals::OrbitalSpace,
        [Array2<f64>; 3],
        Array2<f64>,
    )> = None;
    for term in terms {
        let mut inter = acc.time("intermediates (b_ov, t2, P)", || {
            compute_mp2_intermediates_ov_only(mol, obs, dfbs, term.op, rhf, config)
        })?;
        acc.time("intermediates: spin scaling", || {
            inter.apply_spin_scaling(term.scaling)
        })?;
        // `inter` is the energy step's, on `term.op`: its V^-1/2 is b_full's.
        let imat = crate::zvector::lagrangian_imat_timed(
            crate::zvector::ImatBasis {
                prep: obs,
                dfbs,
                op: term.op,
                metric: Some(crate::oo_rimp2::MetricFactor::of_ov_intermediates(
                    term.op, &inter,
                )),
            },
            rhf,
            &inter,
            ferric_core::memory::resolve_budget_bytes(config.memory_budget_bytes),
            acc,
        )?;
        let g_ri = integral_response_gradient_3c2c_timed(
            mol,
            obs,
            dfbs,
            term.op,
            &inter,
            rhf.mos_r(),
            acc,
        )?;
        let orb = inter.orbital_space();
        sum = Some(match sum {
            None => (orb, [imat, inter.p_oo.clone(), inter.p_vv.clone()], g_ri),
            Some((o, [im, po, pv], g)) => {
                debug_assert_eq!(o, orb, "terms on one reference share the orbital space");
                (
                    o,
                    [im + &imat, po + &inter.p_oo, pv + &inter.p_vv],
                    g + &g_ri,
                )
            }
        });
    }
    let (orb, [imat, p_oo, p_vv], g_ri) =
        sum.ok_or_else(|| FerricError::General("correlated gradient: no correlation term".into()))?;
    let dens = crate::zvector::UnrelaxedDensity {
        orb,
        p_oo: &p_oo,
        p_vv: &p_vv,
    };
    let budget_bytes = ferric_core::memory::resolve_budget_bytes(config.memory_budget_bytes);
    let ctx = ferric_core::parallel::ParallelContext::default();
    let jk = acc.time("J/K route setup", || {
        ResponseJk::for_scf(&ctx, mol, obs, bounds, rhf)
    })?;
    let zv =
        crate::zvector::solve_zvector_with_imat(&jk, rhf, dens, imat, budget_bytes, controls, acc)?
            .require_converged()?;
    let mut grad =
        mp2_relaxed_lagrangian_gradient(mol, obs, bounds.op, &jk, rhf, dens, &zv, ext, acc)?;
    grad += &g_ri;
    Ok(grad)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferric_core::basis;
    use ferric_scf::gradient::{
        hf_gradient_with_density, oneelectron_gradient, twoelectron_gradient,
    };

    /// The total driver takes its energy from the gradient's own
    /// intermediates when the spin scaling is equal
    /// ([`energy_is_the_intermediates`]); it must be the energy `ri_mp2`
    /// reports on the same reference. Both are `E_os + E_ss` of the same
    /// `B[P,ia]`, built through two MO-transform routes that differ in
    /// association only: `|ΔE_c| ≲ ε · nocc² nvir² · max|term| ≈ 1e-15` for
    /// water / cc-pVDZ, so the bar is 1e-12 Ha. The unequal-scaling case
    /// (SCS) keeps the energy driver and is checked against it too.
    #[test]
    fn total_driver_energy_is_ri_mp2_on_the_same_reference() {
        let mol = Molecule::parse_xyz(
            "3\nwater\nO 0.02 -0.01 0.117790\nH 0.0 0.785453 -0.451161\nH 0.03 -0.735453 -0.491161\n",
            0,
            1,
        )
        .unwrap();
        let obs_bs = basis::bundled("cc-pvdz").unwrap();
        let aux_bs = basis::bundled("cc-pvdz-ri").unwrap();
        let cfg = RiMp2Config {
            frozen_core: 1,
            ..Default::default()
        };
        let cases = [
            (Operator::coulomb(), SpinScaling::MP2),
            (
                Operator::erfc(0.33),
                SpinScaling {
                    c_os: 0.8,
                    c_ss: 0.8,
                },
            ),
            (
                Operator::coulomb(),
                SpinScaling {
                    c_os: 1.2,
                    c_ss: 0.33,
                },
            ),
        ];
        for (op, scaling) in cases {
            let jk = ScfJk::exact();
            let (e_drv, _) = total_mp2_gradient_scaled_on(
                &mol,
                &obs_bs,
                &aux_bs,
                Operator::coulomb(),
                op,
                &cfg,
                scaling,
                None,
                &jk,
                &mut ScfWarmStart::new(false),
            )
            .unwrap();
            let RhfReference { rhf, obs, dfbs, .. } = solve_rhf_reference(
                &mol,
                &obs_bs,
                &aux_bs,
                Operator::coulomb(),
                &cfg,
                None,
                &jk,
                &mut ScfWarmStart::new(false),
            )
            .unwrap();
            let (sc, _) = ri_mp2_spin_components(&mol, &obs, &dfbs, op, &rhf, &cfg).unwrap();
            let e = rhf.energy + scaling.c_os * sc.e_os + scaling.c_ss * sc.e_ss;
            eprintln!(
                "{:?} {scaling:?}: driver - ri_mp2 = {:.2e}",
                op.kind,
                e_drv - e
            );
            assert!(
                (e_drv - e).abs() < 1e-12,
                "{:?} {scaling:?}: driver {e_drv:.15} vs ri_mp2 {e:.15}",
                op.kind
            );
        }
    }

    /// The Z-vector's `b_full` on the energy step's `V^{-1/2}` (attenuated
    /// operator too) is the `b_full` that rebuilds the metric and its
    /// factor, bit for bit, so the gradient that reuses it is unchanged.
    #[test]
    fn b_full_on_the_energy_steps_metric_is_bitwise_the_rebuilt_one() {
        let mol = Molecule::parse_xyz(
            "3\nwater\nO 0.02 -0.01 0.117790\nH 0.0 0.785453 -0.451161\nH 0.03 -0.735453 -0.491161\n",
            0,
            1,
        )
        .unwrap();
        let obs_bs = basis::bundled("cc-pvdz").unwrap();
        let aux_bs = basis::bundled("cc-pvdz-ri").unwrap();
        let cfg = RiMp2Config {
            frozen_core: 1,
            ..Default::default()
        };
        let RhfReference { rhf, obs, dfbs, .. } = solve_rhf_reference(
            &mol,
            &obs_bs,
            &aux_bs,
            Operator::coulomb(),
            &cfg,
            None,
            &ScfJk::exact(),
            &mut ScfWarmStart::new(false),
        )
        .unwrap();
        for op in [Operator::coulomb(), Operator::erfc(0.33)] {
            let inter =
                compute_mp2_intermediates_ov_only(&mol, &obs, &dfbs, op, &rhf, &cfg).unwrap();
            let c = rhf.mos_r();
            let rebuilt = crate::oo_rimp2::compute_b_full_mo(&obs, &dfbs, op, c).unwrap();
            let factor = crate::oo_rimp2::MetricFactor::of_ov_intermediates(op, &inter);
            let reused =
                crate::oo_rimp2::compute_b_full_mo_with_metric(&obs, &dfbs, op, factor, c).unwrap();
            assert_eq!(rebuilt.dim(), reused.dim());
            assert!(
                rebuilt
                    .iter()
                    .zip(reused.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{:?}: b_full differs",
                op.kind
            );
        }
        // A factor of another operator is refused, not used.
        let inter =
            compute_mp2_intermediates_ov_only(&mol, &obs, &dfbs, Operator::coulomb(), &rhf, &cfg)
                .unwrap();
        let coulomb =
            crate::oo_rimp2::MetricFactor::of_ov_intermediates(Operator::coulomb(), &inter);
        let err = crate::oo_rimp2::compute_b_full_mo_with_metric(
            &obs,
            &dfbs,
            Operator::erfc(0.33),
            coulomb,
            rhf.mos_r(),
        );
        assert!(err.is_err());
    }

    #[test]
    fn test_rimp2_gradient_fd_h2_symmetry() {
        // H2 along z-axis: gradient should be equal and opposite on the two atoms
        // and zero in x,y directions.
        let mol = Molecule::parse_xyz("2\nH2\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
        let obs_bs = basis::bundled("cc-pvdz").unwrap();
        let aux_bs = basis::bundled("cc-pvdz-ri").unwrap();
        let op = Operator::coulomb();
        let config = RiMp2Config::default();
        let grad = rimp2_gradient_fd(&mol, &obs_bs, &aux_bs, op, &config, 1e-4).unwrap();

        eprintln!("H2 RI-MP2 gradient (FD, delta=1e-4):");
        for atom in 0..2 {
            eprintln!(
                "  atom {}: [{:+.10}, {:+.10}, {:+.10}]",
                atom,
                grad[(atom, 0)],
                grad[(atom, 1)],
                grad[(atom, 2)]
            );
        }

        // x and y gradients should be ~0
        for atom in 0..2 {
            for c in 0..2 {
                assert!(
                    grad[(atom, c)].abs() < 1e-8,
                    "atom={atom} coord={c}: {:.2e} should be ~0",
                    grad[(atom, c)]
                );
            }
        }

        // z gradients should be equal and opposite (translational invariance)
        assert!(
            (grad[(0, 2)] + grad[(1, 2)]).abs() < 1e-8,
            "z gradients not equal/opposite: {} vs {}",
            grad[(0, 2)],
            grad[(1, 2)]
        );

        // Should be nonzero (H2 at 0.74 A is near but not at equilibrium for MP2/cc-pVDZ)
        assert!(
            grad[(0, 2)].abs() > 1e-4,
            "z gradient too small: {}",
            grad[(0, 2)]
        );
    }

    #[test]
    fn test_rimp2_gradient_fd_consistency() {
        // Check that two different deltas give consistent results (FD convergence).
        let mol = Molecule::parse_xyz("2\nH2\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
        let obs_bs = basis::bundled("cc-pvdz").unwrap();
        let aux_bs = basis::bundled("cc-pvdz-ri").unwrap();
        let op = Operator::coulomb();
        let config = RiMp2Config::default();

        let g1 = rimp2_gradient_fd(&mol, &obs_bs, &aux_bs, op, &config, 1e-4).unwrap();
        let g2 = rimp2_gradient_fd(&mol, &obs_bs, &aux_bs, op, &config, 5e-5).unwrap();

        eprintln!("FD consistency check (H2 z-component):");
        eprintln!("  delta=1e-4: {:.10}", g1[(0, 2)]);
        eprintln!("  delta=5e-5: {:.10}", g2[(0, 2)]);
        eprintln!("  diff:       {:.2e}", (g1[(0, 2)] - g2[(0, 2)]).abs());

        // Central FD has O(delta^2) error, so halving delta should reduce error by ~4x.
        // Two independent runs should agree to ~1e-5 or better.
        assert!(
            (g1[(0, 2)] - g2[(0, 2)]).abs() < 1e-5,
            "FD inconsistent: delta=1e-4 gives {:.10}, delta=5e-5 gives {:.10}",
            g1[(0, 2)],
            g2[(0, 2)]
        );
    }

    #[test]
    fn test_rimp2_gradient_fd_h2o_translational_invariance() {
        // For any geometry the sum of forces over all atoms should be zero
        // (translational invariance / Newton's third law).
        let xyz = "3\nwater\nO 0.000000 0.000000 0.117790\nH 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161\n";
        let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
        let obs_bs = basis::bundled("sto-3g").unwrap();
        let aux_bs = basis::bundled("cc-pvdz-ri").unwrap();
        let op = Operator::coulomb();
        let config = RiMp2Config::default();

        let grad = rimp2_gradient_fd(&mol, &obs_bs, &aux_bs, op, &config, 1e-4).unwrap();

        eprintln!("H2O/STO-3G RI-MP2 gradient (FD):");
        for atom in 0..3 {
            eprintln!(
                "  atom {}: [{:+.10}, {:+.10}, {:+.10}]",
                atom,
                grad[(atom, 0)],
                grad[(atom, 1)],
                grad[(atom, 2)]
            );
        }

        // Sum of gradients over all atoms should vanish for each coordinate.
        for c in 0..3 {
            let sum: f64 = (0..3).map(|a| grad[(a, c)]).sum();
            assert!(
                sum.abs() < 1e-6,
                "translational invariance violated: coord={c}, sum={:.2e}",
                sum
            );
        }
    }

    #[test]
    fn test_analytical_vs_fd_h2() {
        let mol = Molecule::parse_xyz("2\nH2\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
        let obs_bs = basis::bundled("cc-pvdz").unwrap();
        let obs = PreparedBasis::new(&mol, &obs_bs).unwrap();
        let aux_bs = basis::bundled("cc-pvdz-ri").unwrap();
        let dfbs = PreparedBasis::new(&mol, &aux_bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let rhf = solve_rhf(
            &ferric_core::parallel::ParallelContext::default(),
            &mol,
            &obs,
            op,
            &bounds,
            &RhfConfig::default().with_energy_conv(1e-10),
        )
        .unwrap();
        let config = RiMp2Config::default();

        let analytical =
            rimp2_gradient_analytical(&mol, &obs, &dfbs, op, &bounds, &rhf, &config, None).unwrap();
        let fd = rimp2_gradient_fd(&mol, &obs_bs, &aux_bs, op, &config, 1e-4).unwrap();

        eprintln!("=== H2/cc-pVDZ Analytical vs FD RI-MP2 gradient ===");
        let mut max_diff = 0.0f64;
        for atom in 0..2 {
            for c in 0..3 {
                let diff = (analytical[(atom, c)] - fd[(atom, c)]).abs();
                max_diff = max_diff.max(diff);
                eprintln!(
                    "  atom={} coord={}: analytical={:+.8} fd={:+.8} diff={:.2e}",
                    atom,
                    c,
                    analytical[(atom, c)],
                    fd[(atom, c)],
                    diff
                );
            }
        }
        eprintln!("  max diff = {:.2e}", max_diff);
        // Full multi-block Lagrangian (Imat/zeta/vhf_s1occ) + RI 3c/2c response.
        // Analytic == FD to ~1e-9 after the 3c/2c 2-PDM-factor fix; 1e-6 leaves
        // headroom over the delta=1e-4 central-difference reference's truncation floor.
        assert!(
            max_diff < 1e-6,
            "analytical vs FD max diff = {:.2e} (expected < 1e-6)",
            max_diff
        );
    }

    #[test]
    fn test_analytical_gradient_translational_invariance() {
        let mol = Molecule::parse_xyz("2\nH2\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
        let obs_bs = basis::bundled("cc-pvdz").unwrap();
        let obs = PreparedBasis::new(&mol, &obs_bs).unwrap();
        let aux_bs = basis::bundled("cc-pvdz-ri").unwrap();
        let dfbs = PreparedBasis::new(&mol, &aux_bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let rhf = solve_rhf(
            &ferric_core::parallel::ParallelContext::default(),
            &mol,
            &obs,
            op,
            &bounds,
            &RhfConfig::default().with_energy_conv(1e-10),
        )
        .unwrap();
        let config = RiMp2Config::default();

        let grad =
            rimp2_gradient_analytical(&mol, &obs, &dfbs, op, &bounds, &rhf, &config, None).unwrap();

        for c in 0..3 {
            let sum: f64 = (0..2).map(|a| grad[(a, c)]).sum();
            assert!(
                sum.abs() < 1e-8,
                "translational invariance: coord={} sum={:.2e}",
                c,
                sum
            );
        }
    }

    #[test]
    fn test_3c_density_numerical() {
        // Numerically verify dE/d(P|mu,nu) for a single element.
        // Perturb one raw 3-center integral and see how E_corr changes.
        use crate::rimp2::{cholesky_inverse_sqrt, compute_mp2_intermediates, RiMp2Config};
        use ferric_integrals::threeindex;

        let mol = Molecule::parse_xyz("2\nH2\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
        let obs_bs = basis::bundled("cc-pvdz").unwrap();
        let aux_bs = basis::bundled("cc-pvdz-ri").unwrap();
        let obs = PreparedBasis::new(&mol, &obs_bs).unwrap();
        let dfbs = PreparedBasis::new(&mol, &aux_bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let rhf = solve_rhf(
            &ferric_core::parallel::ParallelContext::default(),
            &mol,
            &obs,
            op,
            &bounds,
            &RhfConfig::default().with_energy_conv(1e-10),
        )
        .unwrap();
        let config = RiMp2Config::default();
        let inter = compute_mp2_intermediates(&mol, &obs, &dfbs, op, &rhf, &config).unwrap();

        let nocc = inter.nocc;
        let nvir = inter.nvir;
        let nov = nocc * nvir;
        let naux = inter.naux;
        let c = rhf.mos_r();
        let t2 = &inter.t2.to_vec(&inter.b_ov).unwrap();

        // Get raw 3-center integrals and metric
        let eri3_ao = threeindex::eri3_tensor(op, &obs, &dfbs).unwrap();
        let v2c = threeindex::coulomb_metric_2c(op, &dfbs).unwrap();

        let c_occ = c
            .slice(ndarray::s![.., inter.first_occ..inter.first_occ + nocc])
            .to_owned();
        let c_vir = c.slice(ndarray::s![.., inter.nocc_total..]).to_owned();

        let compute_ecorr_from_3c = |eri3: &ndarray::Array3<f64>| -> f64 {
            let v_inv_sqrt = cholesky_inverse_sqrt(&v2c).unwrap();
            let pair = [crate::mo_factors::MoPair::new(&c_occ, &c_vir)];
            let b_ov = crate::mo_factors::dressed_mo_blocks_dense(
                eri3.view(),
                &v_inv_sqrt,
                &pair,
                crate::rimp2::MO_STREAM_CHUNK,
            )
            .pop()
            .unwrap();
            let mut e = 0.0;
            for i in 0..nocc {
                for a in 0..nvir {
                    let ia = i * nvir + a;
                    for j in 0..nocc {
                        for b in 0..nvir {
                            let jb = j * nvir + b;
                            let t_ij_ab = t2[ia * nov + jb];
                            let t_ij_ba = t2[(i * nvir + b) * nov + (j * nvir + a)];
                            let tt = 2.0 * t_ij_ab - t_ij_ba;
                            let eri: f64 = (0..naux).map(|p| b_ov[(p, ia)] * b_ov[(p, jb)]).sum();
                            e += tt * eri;
                        }
                    }
                }
            }
            e * 0.5
        };

        // Build x_ov and analytical densities
        let mut x_ov = Array2::zeros((naux, nov));
        for i in 0..nocc {
            for a in 0..nvir {
                let ia = i * nvir + a;
                for p_aux in 0..naux {
                    let mut sum = 0.0;
                    for j in 0..nocc {
                        for b in 0..nvir {
                            let jb = j * nvir + b;
                            let t_ij_ab = t2[(i * nvir + a) * nov + j * nvir + b];
                            let t_ij_ba = t2[(i * nvir + b) * nov + j * nvir + a];
                            let tt = 2.0 * t_ij_ab - t_ij_ba;
                            sum += tt * inter.b_ov[(p_aux, jb)];
                        }
                    }
                    x_ov[(p_aux, ia)] = sum;
                }
            }
        }
        let y_ov = inter.v_inv_sqrt.t().dot(&x_ov);

        // Test a specific 3c element: perturb eri3[P=0, mu=0, nu=0]
        let test_p = 0;
        let test_mu = 0;
        let test_nu = 1;
        let delta = 1e-6;

        let mut eri3_plus = eri3_ao.clone();
        let mut eri3_minus = eri3_ao.clone();
        eri3_plus[(test_p, test_mu, test_nu)] += delta;
        eri3_plus[(test_p, test_nu, test_mu)] += delta; // symmetrize
        eri3_minus[(test_p, test_mu, test_nu)] -= delta;
        eri3_minus[(test_p, test_nu, test_mu)] -= delta;

        let e_plus = compute_ecorr_from_3c(&eri3_plus);
        let e_minus = compute_ecorr_from_3c(&eri3_minus);
        let fd_deriv = (e_plus - e_minus) / (2.0 * delta);

        // Analytical: dE/d(P|mu,nu) using x_ov (original code's formula)
        let g3c_x_munu = (0..nocc)
            .flat_map(|i| (0..nvir).map(move |a| (i, a)))
            .map(|(i, a)| {
                x_ov[(test_p, i * nvir + a)] * c_occ[(test_mu, i)] * c_vir[(test_nu, a)]
                    + x_ov[(test_p, i * nvir + a)] * c_occ[(test_nu, i)] * c_vir[(test_mu, a)]
            })
            .sum::<f64>();

        // Analytical: dE/d(P|mu,nu) using y_ov (proposed fix)
        let g3c_y_munu = (0..nocc)
            .flat_map(|i| (0..nvir).map(move |a| (i, a)))
            .map(|(i, a)| {
                y_ov[(test_p, i * nvir + a)] * c_occ[(test_mu, i)] * c_vir[(test_nu, a)]
                    + y_ov[(test_p, i * nvir + a)] * c_occ[(test_nu, i)] * c_vir[(test_mu, a)]
            })
            .sum::<f64>();

        eprintln!("=== dE/d(P={},mu={},nu={}) ===", test_p, test_mu, test_nu);
        eprintln!("FD:        {:.12}", fd_deriv);
        eprintln!(
            "x_ov:      {:.12}  (code's formula, no extra V^{{-1/2}})",
            g3c_x_munu
        );
        eprintln!("y_ov:      {:.12}  (with extra V^{{-1/2}})", g3c_y_munu);
        eprintln!("2*y_ov:    {:.12}  (with factor 2)", 2.0 * g3c_y_munu);
        eprintln!("diff(x):   {:.6e}", g3c_x_munu - fd_deriv);
        eprintln!("diff(y):   {:.6e}", g3c_y_munu - fd_deriv);
        eprintln!("diff(2y):  {:.6e}", 2.0 * g3c_y_munu - fd_deriv);
    }

    #[test]
    fn test_analytical_vs_fd_h2o() {
        let xyz = "3\nwater\nO 0.000000 0.000000 0.117790\nH 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161\n";
        let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
        let obs_bs = basis::bundled("sto-3g").unwrap();
        let obs = PreparedBasis::new(&mol, &obs_bs).unwrap();
        let aux_bs = basis::bundled("cc-pvdz-ri").unwrap();
        let dfbs = PreparedBasis::new(&mol, &aux_bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let rhf = solve_rhf(
            &ferric_core::parallel::ParallelContext::default(),
            &mol,
            &obs,
            op,
            &bounds,
            &RhfConfig::default().with_energy_conv(1e-10),
        )
        .unwrap();
        let config = RiMp2Config::default();

        let analytical =
            rimp2_gradient_analytical(&mol, &obs, &dfbs, op, &bounds, &rhf, &config, None).unwrap();
        let fd = rimp2_gradient_fd(&mol, &obs_bs, &aux_bs, op, &config, 1e-4).unwrap();

        eprintln!("=== H2O/STO-3G Analytical vs FD RI-MP2 gradient ===");
        let mut max_diff = 0.0f64;
        for atom in 0..3 {
            for c in 0..3 {
                let diff = (analytical[(atom, c)] - fd[(atom, c)]).abs();
                max_diff = max_diff.max(diff);
                eprintln!(
                    "  atom={} coord={}: analytical={:+.8} fd={:+.8} diff={:.2e}",
                    atom,
                    c,
                    analytical[(atom, c)],
                    fd[(atom, c)],
                    diff
                );
            }
        }
        eprintln!("  max diff = {:.2e}", max_diff);
        // Both H2 (nocc=1) and H2O (nocc=5) now agree with FD to ~1e-9 after the
        // RI 3c/2c integral-response 2-PDM-factor fix (see
        // `integral_response_gradient_3c2c`). Previously H2O sat at ~1.0e-2: the
        // 3-center weight was missing the closed-shell 2-PDM factor 2 (Γ2 = 2·(2t−t̄))
        // and the 2-center metric weight was missing 4 (that same 2, times a second 2
        // from the metric contracting both fitting legs). At nocc=1 the two channel
        // errors cancelled in the total (H2 was accidentally tight at 2.8e-5); at
        // nocc>1 they did not. Term-by-term cross-check vs PySCF conventional MP2
        // (hcore/im1/zeta/vhf_s1occ/bilinear-2e all already matched to ≤1e-4; only the
        // RI 2e-response `part_dm2·int2e_ip1` term was off) pinned it precisely.
        assert!(
            max_diff < 1e-6,
            "H2O analytical vs FD max diff = {:.2e} (expected < 1e-6)",
            max_diff
        );
    }

    /// Frozen-core analytic gradient vs FD of ferric's own frozen-core RI-MP2
    /// energy, H2O/STO-3G, O 1s frozen. Without the core–active density block
    /// and the core rows of the Z-vector the miss is ~1e-4 Ha/Bohr (H2O/cc-pVDZ:
    /// 9.8e-5); with them it is the FD floor of the all-electron test (<1e-6).
    #[test]
    fn test_analytical_vs_fd_h2o_frozen_core() {
        let xyz = "3\nwater\nO 0.000000 0.000000 0.117790\nH 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161\n";
        let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
        let obs_bs = basis::bundled("sto-3g").unwrap();
        let obs = PreparedBasis::new(&mol, &obs_bs).unwrap();
        let aux_bs = basis::bundled("cc-pvdz-ri").unwrap();
        let dfbs = PreparedBasis::new(&mol, &aux_bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let rhf = solve_rhf(
            &ferric_core::parallel::ParallelContext::default(),
            &mol,
            &obs,
            op,
            &bounds,
            &RhfConfig::default().with_density_conv(1e-9),
        )
        .unwrap();
        let config = RiMp2Config {
            frozen_core: 1,
            ..Default::default()
        };
        let analytical =
            rimp2_gradient_analytical(&mol, &obs, &dfbs, op, &bounds, &rhf, &config, None).unwrap();
        let fd = rimp2_gradient_fd(&mol, &obs_bs, &aux_bs, op, &config, 1e-4).unwrap();
        let max_diff = (&analytical - &fd)
            .iter()
            .map(|v| v.abs())
            .fold(0.0f64, f64::max);
        eprintln!("H2O/STO-3G frozen-core analytic vs FD: max |d| = {max_diff:.2e}");
        eprintln!("  analytic {analytical:?}\n  fd       {fd:?}");
        assert!(
            max_diff < 1e-6,
            "H2O frozen-core analytical vs FD max diff = {max_diff:.2e} (expected < 1e-6)"
        );
    }

    #[test]
    fn test_analytical_vs_fd_ch4() {
        // Third molecule (widens past H2/H2O): CH4/cc-pVDZ, Td symmetry,
        // nocc=5. Self-consistent check (analytic vs FD, both computed
        // internally -- no external reference needed), same pattern as the
        // H2/H2O tests above.
        let xyz = "5\nmethane Td\nC 0.000000 0.000000 0.000000\n\
                   H 0.629118 0.629118 0.629118\nH -0.629118 -0.629118 0.629118\n\
                   H -0.629118 0.629118 -0.629118\nH 0.629118 -0.629118 -0.629118\n";
        let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
        let obs_bs = basis::bundled("cc-pvdz").unwrap();
        let obs = PreparedBasis::new(&mol, &obs_bs).unwrap();
        let aux_bs = basis::bundled("cc-pvdz-ri").unwrap();
        let dfbs = PreparedBasis::new(&mol, &aux_bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let rhf = solve_rhf(
            &ferric_core::parallel::ParallelContext::default(),
            &mol,
            &obs,
            op,
            &bounds,
            &RhfConfig::default().with_energy_conv(1e-10),
        )
        .unwrap();
        let config = RiMp2Config::default();

        let analytical =
            rimp2_gradient_analytical(&mol, &obs, &dfbs, op, &bounds, &rhf, &config, None).unwrap();
        let fd = rimp2_gradient_fd(&mol, &obs_bs, &aux_bs, op, &config, 1e-4).unwrap();

        eprintln!("=== CH4/cc-pVDZ Analytical vs FD RI-MP2 gradient ===");
        let mut max_diff = 0.0f64;
        for atom in 0..5 {
            for c in 0..3 {
                let diff = (analytical[(atom, c)] - fd[(atom, c)]).abs();
                max_diff = max_diff.max(diff);
                eprintln!(
                    "  atom={} coord={}: analytical={:+.8} fd={:+.8} diff={:.2e}",
                    atom,
                    c,
                    analytical[(atom, c)],
                    fd[(atom, c)],
                    diff
                );
            }
        }
        eprintln!("  max diff = {:.2e}", max_diff);
        assert!(
            max_diff < 1e-6,
            "CH4 analytical vs FD max diff = {:.2e} (expected < 1e-6)",
            max_diff
        );
    }

    #[test]
    fn test_3c2c_assembly_bit_identical_across_thread_counts() {
        // Scope: ONLY the P7-parallelized region (x_ov par-i build, aux-shell
        // 3c-derivative assembly, aux-pair 2c-derivative assembly), fed the
        // SAME precomputed intermediates in rayon pools pinned to 1 and 4
        // workers, compared via f64::to_bits. The whole-pipeline gate this
        // test used to carry is RESOLVED: P14 migrated build_jk (used inside
        // solve_zvector, upstream of this region) off its thread-count-
        // dependent fold/reduce tree onto the grouped deterministic sum, and
        // the full solve_rhf → rhf_gradient pipeline is now covered by
        // `whole_pipeline_rhf_gradient_bit_identical_across_thread_counts`
        // in ferric-scf/src/rhf.rs.
        let mol = Molecule::parse_xyz("2\nH2\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
        let obs_bs = basis::bundled("cc-pvdz").unwrap();
        let obs = PreparedBasis::new(&mol, &obs_bs).unwrap();
        let aux_bs = basis::bundled("cc-pvdz-ri").unwrap();
        let dfbs = PreparedBasis::new(&mol, &aux_bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let rhf = solve_rhf(
            &ferric_core::parallel::ParallelContext::default(),
            &mol,
            &obs,
            op,
            &bounds,
            &RhfConfig::default().with_energy_conv(1e-10),
        )
        .unwrap();
        let config = RiMp2Config::default();

        // Precompute intermediates ONCE, outside any pinned pool, so both runs
        // see bit-identical inputs and only the P7 region is under test.
        let inter =
            compute_mp2_intermediates_ov_only(&mol, &obs, &dfbs, op, &rhf, &config).unwrap();

        let run_with_threads = |n: usize| -> Array2<f64> {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .build()
                .unwrap();
            pool.install(|| {
                integral_response_gradient_3c2c(&mol, &obs, &dfbs, op, &inter, rhf.mos_r()).unwrap()
            })
        };

        let g1 = run_with_threads(1);
        let g4 = run_with_threads(4);

        for atom in 0..2 {
            for c in 0..3 {
                assert_eq!(
                    g1[(atom, c)].to_bits(),
                    g4[(atom, c)].to_bits(),
                    "3c+2c assembly not bit-identical across thread counts at atom={atom} coord={c}: \
                     1-thread={:.17e} (0x{:016x}), 4-thread={:.17e} (0x{:016x})",
                    g1[(atom, c)], g1[(atom, c)].to_bits(),
                    g4[(atom, c)], g4[(atom, c)].to_bits(),
                );
            }
        }
    }

    /// A Z-vector that stops at its iteration cap is an error on the
    /// gradient path, not a silently wrong gradient. One CPHF matvec cannot
    /// reach `max |r| < 1e-8` on water (the first iterate is the uncoupled
    /// `rhs / Δε`, whose residual is the whole coupling `A·z`); the default
    /// cap of 50 does. Both arms run so the error cannot come from an
    /// unrelated failure of the setup.
    #[test]
    fn unconverged_zvector_is_a_gradient_error() {
        let xyz = "3\nwater\nO 0.000000 0.000000 0.117790\nH 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161\n";
        let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
        let obs_bs = basis::bundled("sto-3g").unwrap();
        let obs = PreparedBasis::new(&mol, &obs_bs).unwrap();
        let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let rhf = solve_rhf(
            &ferric_core::parallel::ParallelContext::default(),
            &mol,
            &obs,
            op,
            &bounds,
            &RhfConfig::default().with_density_conv(1e-9),
        )
        .unwrap();
        let config = RiMp2Config::default();
        let run = |controls| {
            rimp2_gradient_analytical_timed(
                &mol,
                &obs,
                &dfbs,
                op,
                &bounds,
                &rhf,
                &config,
                SpinScaling::MP2,
                None,
                controls,
                &mut PhaseAccumulator::new(),
            )
        };
        let starved = run(ZvectorControls {
            max_iter: 1,
            tol: 1e-8,
        });
        match starved {
            Err(FerricError::Convergence(msg)) => {
                assert!(msg.contains("Z-vector did not converge"), "{msg}")
            }
            other => panic!("a 1-iteration Z-vector must be a Convergence error, got {other:?}"),
        }
        assert!(run(ZvectorControls::DEFAULT).is_ok());
    }

    #[test]
    fn test_analytical_h2_symmetry() {
        let mol = Molecule::parse_xyz("2\nH2\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
        let obs_bs = basis::bundled("cc-pvdz").unwrap();
        let obs = PreparedBasis::new(&mol, &obs_bs).unwrap();
        let aux_bs = basis::bundled("cc-pvdz-ri").unwrap();
        let dfbs = PreparedBasis::new(&mol, &aux_bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let rhf = solve_rhf(
            &ferric_core::parallel::ParallelContext::default(),
            &mol,
            &obs,
            op,
            &bounds,
            &RhfConfig::default().with_energy_conv(1e-10),
        )
        .unwrap();
        let config = RiMp2Config::default();

        let grad =
            rimp2_gradient_analytical(&mol, &obs, &dfbs, op, &bounds, &rhf, &config, None).unwrap();

        // x,y components should be zero for H2 along z-axis
        for atom in 0..2 {
            for c in 0..2 {
                assert!(
                    grad[(atom, c)].abs() < 1e-12,
                    "atom={} coord={}: {:.2e} should be ~0",
                    atom,
                    c,
                    grad[(atom, c)]
                );
            }
        }
        // z components equal and opposite
        assert!(
            (grad[(0, 2)] + grad[(1, 2)]).abs() < 1e-10,
            "z not equal/opposite: {} vs {}",
            grad[(0, 2)],
            grad[(1, 2)]
        );
        // z should be nonzero
        assert!(
            grad[(0, 2)].abs() > 1e-4,
            "z gradient too small: {}",
            grad[(0, 2)]
        );
    }

    #[test]
    fn test_analytical_h2o_translational_invariance() {
        let xyz = "3\nwater\nO 0.000000 0.000000 0.117790\nH 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161\n";
        let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
        let obs_bs = basis::bundled("sto-3g").unwrap();
        let obs = PreparedBasis::new(&mol, &obs_bs).unwrap();
        let aux_bs = basis::bundled("cc-pvdz-ri").unwrap();
        let dfbs = PreparedBasis::new(&mol, &aux_bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let rhf = solve_rhf(
            &ferric_core::parallel::ParallelContext::default(),
            &mol,
            &obs,
            op,
            &bounds,
            &RhfConfig::default().with_energy_conv(1e-10),
        )
        .unwrap();
        let config = RiMp2Config::default();

        let grad =
            rimp2_gradient_analytical(&mol, &obs, &dfbs, op, &bounds, &rhf, &config, None).unwrap();

        for c in 0..3 {
            let sum: f64 = (0..3).map(|a| grad[(a, c)]).sum();
            assert!(
                sum.abs() < 1e-8,
                "H2O translational invariance: coord={} sum={:.2e}",
                c,
                sum
            );
        }
    }

    #[test]
    fn test_gradient_split_consistency() {
        // oneelectron_gradient + twoelectron_gradient should equal hf_gradient_with_density
        let mol = Molecule::parse_xyz("2\nH2\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
        let bs = basis::bundled("sto-3g").unwrap();
        let obs = PreparedBasis::new(&mol, &bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let rhf = solve_rhf(
            &ferric_core::parallel::ParallelContext::default(),
            &mol,
            &obs,
            op,
            &bounds,
            &RhfConfig::default().with_energy_conv(1e-10),
        )
        .unwrap();
        let nocc = (mol.nelec() / 2) as usize;
        let w = ferric_scf::gradient::build_energy_weighted_density(&rhf, nocc);

        let combined =
            hf_gradient_with_density(&mol, &obs, op, &bounds, rhf.density_r(), &w, None).unwrap();
        let oe = oneelectron_gradient(&mol, &obs, rhf.density_r(), &w, None).unwrap();
        let te = twoelectron_gradient(&obs, op, &bounds, rhf.density_r()).unwrap();
        let split = &oe + &te;

        for atom in 0..2 {
            for c in 0..3 {
                let diff = (combined[(atom, c)] - split[(atom, c)]).abs();
                assert!(
                    diff < 1e-12,
                    "split mismatch: atom={} coord={} combined={:.10} split={:.10} diff={:.2e}",
                    atom,
                    c,
                    combined[(atom, c)],
                    split[(atom, c)],
                    diff
                );
            }
        }
    }
}
