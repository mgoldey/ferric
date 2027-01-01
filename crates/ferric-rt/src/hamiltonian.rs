//! The Hamiltonian at a density and a time.
//!
//! The density is `D = R + iQ`, complex Hermitian: `R` symmetric, `Q`
//! antisymmetric, spin-summed. Coulomb and semilocal exchange-correlation see
//! only `R`; exact exchange needs `K[R]` and `K[Q]`, and `K[Q]` is
//! antisymmetric.

use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_core::FerricError;
use ferric_dft::ks::KsXc;
use ferric_dft::libxc::{xc_def_from_name, FunctionalFamily};
use ferric_dft::xc_trait::XcContribution;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::oneelectron;
use ferric_scf::options::{AuxBasis, KBuilderKind};
use ferric_scf::rhf::{build_multi_jk, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ndarray::{Array2, Zip};
use num_complex::Complex64;

use crate::field::ExternalField;

/// The Fock matrix and the energy at one density and time.
#[derive(Debug, Clone)]
pub struct Evaluation {
    /// Hermitian AO Fock matrix, field included.
    pub fock: Array2<Complex64>,
    /// Energy of the molecule without the field interaction, nuclear
    /// repulsion included (Hartree).
    pub energy: f64,
}

/// What the propagator needs to know about the physics.
pub trait Hamiltonian {
    /// `F(D, t)` for the AO density `D = re + i·im`.
    ///
    /// # Errors
    ///
    /// Integral or exchange-correlation failure.
    fn evaluate(
        &mut self,
        re: &Array2<f64>,
        im: &Array2<f64>,
        t: f64,
    ) -> Result<Evaluation, FerricError>;
}

/// The closed-shell Hartree-Fock or Kohn-Sham Hamiltonian, exact four-centre
/// J and K.
pub struct MeanField<'a> {
    ctx: &'a ParallelContext,
    prep: &'a PreparedBasis,
    bounds: &'a SchwarzBounds,
    thresh: f64,
    h: Array2<f64>,
    e_nuc: f64,
    /// AO matrices of x, y, z about the coordinate origin.
    r: [Array2<f64>; 3],
    nuclear_dipole: [f64; 3],
    field: ExternalField,
    /// Fraction of exact exchange.
    c_x: f64,
    xc: Option<KsXc>,
}

impl<'a> MeanField<'a> {
    /// The Hamiltonian of `config` (functional, grids, external potential,
    /// integral threshold) under `field`.
    ///
    /// # Errors
    ///
    /// A functional or setting that is not supported: meta-GGA,
    /// range-separated or double hybrid, VV10, density fitting, COSX,
    /// solvation, polarizable embedding, relativistic, smearing, cDFT.
    pub fn new(
        ctx: &'a ParallelContext,
        mol: &Molecule,
        prep: &'a PreparedBasis,
        bounds: &'a SchwarzBounds,
        config: &RhfConfig,
        field: ExternalField,
    ) -> Result<Self, FerricError> {
        check_settings(config)?;
        let (c_x, xc) = exchange_correlation(mol, prep, config)?;
        let ext = config.external_potential.as_ref();
        let h = oneelectron::hcore_ecp_with_external(prep, mol, prep.basis_set(), ext)?;
        let e_nuc = mol.nuclear_repulsion()
            + ext.map_or(0.0, |x| {
                x.charge_nuclear_energy(mol) + x.field_nuclear_energy(mol)
            });
        let mut nuclear_dipole = [0.0; 3];
        for atom in mol.atoms.iter().filter(|a| !a.ghost) {
            for (mu, x) in nuclear_dipole.iter_mut().zip([atom.x, atom.y, atom.zpos]) {
                *mu += f64::from(atom.effective_z()) * x;
            }
        }
        Ok(Self {
            ctx,
            prep,
            bounds,
            thresh: config
                .integral_thresh
                .min(ferric_scf::options::FINAL_INTEGRAL_THRESH),
            h,
            e_nuc,
            r: oneelectron::dipole(prep, [0.0; 3])?,
            nuclear_dipole,
            field,
            c_x,
            xc,
        })
    }

    /// The dipole moment about the coordinate origin of the density whose real
    /// part is `re`: the antisymmetric imaginary part does not contribute.
    #[must_use]
    pub fn dipole(&self, re: &Array2<f64>) -> [f64; 3] {
        let mut mu = self.nuclear_dipole;
        for (m, r_q) in mu.iter_mut().zip(&self.r) {
            *m -= dot(re, r_q);
        }
        mu
    }

    /// The AO matrix of `n·r`.
    #[must_use]
    pub fn position(&self, n: [f64; 3]) -> Array2<f64> {
        let mut op = Array2::<f64>::zeros(self.r[0].dim());
        for (n_q, r_q) in n.iter().zip(&self.r) {
            op.scaled_add(*n_q, r_q);
        }
        op
    }
}

pub(crate) fn refuse(what: &str) -> FerricError {
    FerricError::General(format!("rt: {what}"))
}

/// Refuse a functional the propagator cannot run, so that a front end can do
/// it before the SCF.
///
/// # Errors
///
/// An unknown name, a meta-GGA, a range-separated or double hybrid, or a
/// nonlocal correlation functional.
pub fn check_functional(name: &str) -> Result<(), FerricError> {
    let def = xc_def_from_name(name).map_err(|e| refuse(&format!("functional {name}: {e}")))?;
    if def
        .funcs
        .iter()
        .any(|f| f.family() == FunctionalFamily::MetaGga)
    {
        return Err(refuse(&format!(
            "{name} is a meta-GGA, which is not supported: with a complex density the \
             kinetic-energy density needs a current correction that is not implemented"
        )));
    }
    if def.cam.is_some() {
        return Err(refuse(&format!(
            "{name}: range-separated hybrids are not supported"
        )));
    }
    if def.vv10.is_some() {
        return Err(refuse(&format!(
            "{name}: nonlocal (VV10) correlation is not supported"
        )));
    }
    if def.is_double_hybrid() {
        return Err(refuse(&format!("{name}: double hybrids are not supported")));
    }
    Ok(())
}

/// The Kohn-Sham evaluator of `config.xc` and its exact-exchange fraction.
fn exchange_correlation(
    mol: &Molecule,
    prep: &PreparedBasis,
    config: &RhfConfig,
) -> Result<(f64, Option<KsXc>), FerricError> {
    let Some(name) = config.xc.as_deref() else {
        return Ok((1.0, None));
    };
    check_functional(name)?;
    if config.xc_omega.is_some() {
        return Err(refuse(&format!(
            "{name}: range-separated hybrids are not supported"
        )));
    }
    let grids = ferric_scf::ks_gradient::KsGradGrids::from_config(config);
    let budget = (config.three_index_budget_bytes != 0).then_some(config.three_index_budget_bytes);
    let xc = KsXc::new_with_omega_budgeted(
        mol,
        prep.basis_set(),
        name,
        &grids.main,
        &grids.nlc,
        None,
        budget,
    )
    .map_err(|e| e.into_ferric("rt: XC grid"))?;
    Ok((xc.k_mix().sr, Some(xc)))
}

/// Refuse the SCF settings the propagator cannot honour.
fn check_settings(config: &RhfConfig) -> Result<(), FerricError> {
    let fitted = |aux: &Option<AuxBasis>| matches!(aux, Some(AuxBasis::Fit(_)));
    if fitted(&config.df_j_aux) || fitted(&config.df_k_aux) {
        return Err(refuse(
            "the propagation uses exact four-centre J and K; run the SCF without density fitting",
        ));
    }
    if matches!(config.k_builder, Some(KBuilderKind::Cosx)) {
        return Err(refuse("seminumerical exchange (COSX) is not supported"));
    }
    let unsupported = [
        (config.pcm.is_some(), "PCM solvation"),
        (config.cosmo.is_some(), "COSMO solvation"),
        (config.polarizable.is_some(), "a polarizable embedding"),
        (config.relativistic.is_some(), "a relativistic Hamiltonian"),
        (config.smearing_sigma.is_some(), "fractional occupations"),
        (!config.constraints.is_empty(), "constrained DFT"),
    ];
    if let Some((_, what)) = unsupported.iter().find(|(on, _)| *on) {
        return Err(refuse(&format!("{what} is not supported")));
    }
    Ok(())
}

/// `Σ a_mn b_mn`.
fn dot(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    Zip::from(a).and(b).fold(0.0, |s, x, y| s + x * y)
}

impl Hamiltonian for MeanField<'_> {
    fn evaluate(
        &mut self,
        re: &Array2<f64>,
        im: &Array2<f64>,
        t: f64,
    ) -> Result<Evaluation, FerricError> {
        self.complex_fock(re, im, t)
    }
}

impl MeanField<'_> {
    /// `F = h + J[R] − c_x (K[R] + i K[Q])/2 + V_xc[R] + E(t)·r` and the
    /// field-free energy of the density `R + iQ`.
    fn complex_fock(
        &self,
        re: &Array2<f64>,
        im: &Array2<f64>,
        t: f64,
    ) -> Result<Evaluation, FerricError> {
        let exchange: &[&Array2<f64>] = if self.c_x == 0.0 { &[] } else { &[re, im] };
        let (j, k) = build_multi_jk(
            self.ctx,
            self.prep,
            self.bounds,
            self.thresh,
            &[re],
            exchange,
        )?;
        let mut f_re = &self.h + &j[0];
        // Tr[hR] + ½ Tr[J[R] R]; J[Q] = 0.
        let mut energy = self.e_nuc + dot(&self.h, re) + 0.5 * dot(&j[0], re);
        let mut f_im = Array2::<f64>::zeros(f_re.dim());
        if let [k_re, k_im] = k.as_slice() {
            f_re.scaled_add(-0.5 * self.c_x, k_re);
            f_im.scaled_add(-0.5 * self.c_x, k_im);
            // Tr[K[D] D] = K[R]·R + K[Q]·Q; the cross terms vanish.
            energy -= 0.25 * self.c_x * (dot(k_re, re) + dot(k_im, im));
        }
        if let Some(xc) = &self.xc {
            let mut v = Array2::<f64>::zeros(f_re.dim());
            energy += xc.try_add_xc(re, &mut v)?;
            f_re += &v;
        }
        for (e_q, r_q) in self.field.at(t).iter().zip(&self.r) {
            if *e_q != 0.0 {
                f_re.scaled_add(*e_q, r_q);
            }
        }
        // Make the rounding-level asymmetry of the builds exact Hermiticity.
        let fock = Array2::from_shape_fn(f_re.dim(), |(m, n)| {
            Complex64::new(
                0.5 * (f_re[(m, n)] + f_re[(n, m)]),
                0.5 * (f_im[(m, n)] - f_im[(n, m)]),
            )
        });
        Ok(Evaluation { fock, energy })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferric_scf::FitBasis;

    /// `Some(AuxBasis::Off)` is the explicit spelling of exact J and K and
    /// passes; a fitted basis for either is refused.
    #[test]
    fn only_a_fitted_aux_basis_is_refused() {
        let mut config = RhfConfig::default();
        assert!(check_settings(&config).is_ok());
        config.df_j_aux = Some(AuxBasis::Off);
        config.df_k_aux = Some(AuxBasis::Off);
        assert!(check_settings(&config).is_ok());
        let fit = AuxBasis::Fit(FitBasis::bundled("def2-universal-jkfit").unwrap());
        config.df_j_aux = Some(fit.clone());
        assert!(check_settings(&config).is_err());
        config.df_j_aux = Some(AuxBasis::Off);
        config.df_k_aux = Some(fit);
        assert!(check_settings(&config).is_err());
    }
}
