//! The long-range factor of `rs-mp2-rpa` (`lr-rings`) from a LOCAL fit of the
//! occupied coefficients in the small fitting set
//! ([`crate::rs_mp2_rpa::RsMp2RpaConfig::lr_local_fit`]).
//!
//! Each Boys-localized occupied `i` is fitted on the shells within a smooth window of
//! its centre ([`ferric_mp2::local_fit_factor`], the penalty fit of
//! [`ferric_mp2::robust_fit`] with the long-range metric). The factor is the fitted
//! integrals dressed by the metric factor `F` of the exact route, `b = F V c`, so a
//! window that holds every shell returns the exact factor `F B`. The occupieds are
//! rotated back to the canonical ones (the energies are those of the canonical
//! orbitals) and the existing dRPA and second-order code read the result; both read
//! the same fit.
//! Derivation: `book/src/26-rs-mp2-rpa/10-imaginary-time.md`; check:
//! `scripts/lr_local_fit_sympy.py`.

use ferric_core::orbitals::OrbitalSpaces;
use ferric_core::units::ANGSTROM_TO_BOHR;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::oneelectron::{dipole, overlap};
use ferric_integrals::operator::Operator;
use ferric_integrals::threeindex::coulomb_metric_2c;
use ferric_mo::intermediates::RpaIntermediates;
use ferric_mo::omega_ri::RiFit;
use ferric_mp2::lmp2_direct::{fit_strips, FitStripInputs, StripCuts};
use ferric_mp2::local_fit_factor::{dress, LocalFit, LocalIntegrals};
use ferric_mp2::robust_fit::{fit_domains, FitWindow};
use ferric_scf::ScfResult;
use ndarray::{Array2, Axis};

/// The cuts of the integrals of the fits, fixed. The small eigenvalues of the metric of a
/// small fitting set amplify an error of an integral, so the cuts are far below what a
/// large set needs: at `lr_aux_threshold` 1e-6 the cuts 1e-5 and 1e-6 moved delta of
/// octane by 23 uEh (`a_window_that_holds_every_shell_is_the_global_fit`); with these, a
/// window that holds every shell is the global fit to 1e-9 Ha from 1e-2 to 1e-6, and
/// dodecane moves by less than 1e-12 Ha (`the_cuts_of_the_fit_integrals_are_below_1e_8_ha`).
const STRIP_CUTS: StripCuts = StripCuts {
    ao_tail: 1e-7,
    schwarz_skip: 1e-9,
};

/// Jacobi sweeps of the occupied Boys localization.
const BOYS_SWEEPS: usize = 200;

/// The window (Ångström) over which an aux shell fades out of the fit of an
/// occupied: whole up to `inner`, absent from `outer` on.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LrLocalFit {
    pub inner: f64,
    pub outer: f64,
    /// The local response of the dRPA on top of the fit
    /// ([`crate::lr_local_response`]); `None` is the dense response.
    pub response: Option<crate::lr_local_response::LrLocalResponse>,
}

impl LrLocalFit {
    /// The window of the setting, in Bohr.
    pub fn window(&self) -> FitWindow {
        FitWindow {
            inner: self.inner * ANGSTROM_TO_BOHR,
            outer: self.outer * ANGSTROM_TO_BOHR,
        }
    }

    /// The windows of the setting for a certificate or a printout (Å).
    pub fn describe(&self) -> String {
        let fit = format!("lr_local_fit {} to {} A", self.inner, self.outer);
        match &self.response {
            Some(r) => format!(
                "{fit}, lr_propagator {} to {} A",
                r.propagator.0, r.propagator.1
            ),
            None => fit,
        }
    }

    /// A window with `0 < inner < outer`, both finite.
    pub fn validate(&self) -> Result<(), FerricError> {
        let ok = self.inner.is_finite() && self.inner > 0.0 && self.outer > self.inner;
        if !ok || !self.outer.is_finite() {
            return Err(FerricError::General(format!(
                "lr_local_fit window ({}, {}) A: need 0 < inner < outer",
                self.inner, self.outer
            )));
        }
        self.response.map_or(Ok(()), |r| r.validate())
    }
}

/// What the local fit of the small set is made of, beside the fits themselves.
pub(crate) struct Prepared {
    pub c_can: Array2<f64>,
    pub c_loc: Array2<f64>,
    pub centres: Vec<[f64; 3]>,
    pub factor: Array2<f64>,
    /// `F V`.
    pub dress: Array2<f64>,
    pub nv: usize,
    pub no: usize,
}

/// The interaction of a fit, the treatment of its metric, and the name of the window setting
/// for a message.
#[derive(Clone, Copy)]
pub(crate) struct FitOf {
    pub op: Operator,
    pub metric: RiFit,
    pub key: &'static str,
    /// See [`crate::lr_local_response::ResponseData::kernel_target`].
    pub kernel_target: f64,
}

impl FitOf {
    /// The long range of `rs-mp2-rpa` in its small set.
    pub fn long_range(op: Operator) -> Self {
        Self {
            op,
            metric: RiFit::Faded,
            key: "rs-mp2-rpa lr_local_fit",
            kernel_target: crate::time_quadrature::KERNEL_BOUND,
        }
    }
}

/// Run `body` on the local fits of `of` in the aux set `dfbs`.
pub(crate) fn with_local_fit<R>(
    (obs, dfbs): (&PreparedBasis, &PreparedBasis),
    of: FitOf,
    (rhf, spaces): (&ScfResult, &OrbitalSpaces),
    (setting, budget): (&LrLocalFit, usize),
    body: impl FnOnce(&LocalFit<'_>, &Prepared) -> Result<R, FerricError>,
) -> Result<R, FerricError> {
    setting.validate()?;
    let op = of.op;
    let space = *spaces.closed_shell()?;
    let (c_can, c_vir) = space.active_blocks(rhf.mos_r())?;
    let dip = dipole(obs, [0.0; 3])?;
    let (boys, _) = ferric_mo::boys::lambda_boys_localize_checked(
        &c_can,
        &dip,
        rhf.fock_r(),
        0.0,
        BOYS_SWEEPS,
        &ferric_mo::boys::LAMBDA_BOYS_SOLVER,
    )?;
    let (naux, nv, no) = (dfbs.nbasis(), space.nvir, space.nocc);
    let centres: Vec<[f64; 3]> = boys
        .centers
        .rows()
        .into_iter()
        .map(|r| [r[0], r[1], r[2]])
        .collect();
    let (_, f) = ferric_mo::omega_ri::fit_dressing(&of.metric, op, dfbs, budget)?;
    let v = coulomb_metric_2c(op, dfbs)?;
    let domains = fit_domains(&centres, &dfbs.shell_centers(), setting.window());
    if let Some(k) = domains.iter().position(|d| d.shells.is_empty()) {
        return Err(FerricError::General(format!(
            "{}: no auxiliary function lies within the window ({}, {}) A of occupied {k}; \
             widen it",
            of.key, setting.inner, setting.outer
        )));
    }
    let shell_dims = dfbs.shell_dims();
    let domain_elements: usize = domains
        .iter()
        .map(|d| nv * d.shells.iter().map(|&p| shell_dims[p]).sum::<usize>())
        .sum();
    // While the fits are made: the integrals of the domains, the coefficients, and the metric,
    // its factor, `F V` and a copy.
    let making = ferric_core::memory::pool::reserve_global(
        "local RPA fit (domain integrals, coefficients, metrics)",
        8 * (2 * domain_elements + 4 * naux * naux),
    )?;
    let shells: Vec<Vec<usize>> = domains.iter().map(|d| d.shells.clone()).collect();
    let scratch = budget.saturating_sub(8 * (2 * domain_elements + 4 * naux * naux));
    let rows = fit_strips(
        &FitStripInputs {
            op,
            obs,
            dfbs,
            c_occ: &boys.c_loc,
            c_vir: &c_vir,
            shells: &shells,
        },
        STRIP_CUTS,
        scratch.max(1),
    )?;
    let inputs = LocalIntegrals::from_rows(dfbs.shell_dims(), v.clone(), domains.clone(), rows);
    // The solves share the budget with what `making` holds.
    let fits = LocalFit::new(inputs, domains, nv, scratch.max(1))?;
    drop(making);
    // Held for the body: the coefficients and the metrics.
    let _held = ferric_core::memory::pool::reserve_global(
        "local RPA fit (coefficients, metrics)",
        8 * (domain_elements + 3 * naux * naux),
    )?;
    let dress = f.dot(&v);
    let prepared = Prepared {
        c_can,
        c_loc: boys.c_loc,
        centres,
        factor: f,
        dress,
        nv,
        no,
    };
    body(&fits, &prepared)
}

/// The factor `b_ov` of `op` (the long range, in the aux set `dfbs`) from the local fits.
pub(crate) fn local_fit_intermediates(
    (obs, dfbs): (&PreparedBasis, &PreparedBasis),
    op: Operator,
    (rhf, spaces): (&ScfResult, &OrbitalSpaces),
    (setting, budget): (&LrLocalFit, usize),
) -> Result<RpaIntermediates, FerricError> {
    let space = *spaces.closed_shell()?;
    let naux = dfbs.nbasis();
    let (b_ov, factor) = with_local_fit(
        (obs, dfbs),
        FitOf::long_range(op),
        (rhf, spaces),
        (setting, budget),
        |fits, p| {
            let _held = ferric_core::memory::pool::reserve_global(
                "rs-mp2-rpa local fit (fitted integrals, rotated copy)",
                16 * naux * p.no * p.nv,
            )?;
            // the fitted integrals and the rotated copy are both live until the copy is made
            let b_loc = dress(fits, p.dress.view())?;
            let t = p.c_can.t().dot(&overlap(obs).dot(&p.c_loc));
            let b_ov = canonical_occupieds(&b_loc, &t, (space.nocc, space.nvir));
            Ok((b_ov, p.factor.clone()))
        },
    )?;
    Ok(RpaIntermediates {
        b_ov,
        v_inv_sqrt: factor,
        nocc: space.nocc,
        nvir: space.nvir,
        nocc_total: space.nocc_total,
        first_occ: space.first_occ,
        naux,
    })
}

/// Test hook: what the pool holds when the occupieds are rotated.
#[cfg(test)]
fn probe_pool_at_rotation() {
    tests::POOL_AT_ROTATION.store(
        ferric_core::memory::pool::global().map_or(0, |p| p.outstanding_bytes()),
        std::sync::atomic::Ordering::SeqCst,
    );
}

#[cfg(not(test))]
fn probe_pool_at_rotation() {}

/// `b[:, (j, a)] = Σ_i t[j, i] b_loc[:, (i, a)]`: the occupied index back to the
/// canonical orbitals, `t = C_canᵀ S C_loc`.
fn canonical_occupieds(
    b_loc: &Array2<f64>,
    t: &Array2<f64>,
    (no, nv): (usize, usize),
) -> Array2<f64> {
    probe_pool_at_rotation();
    let mut out = Array2::<f64>::zeros(b_loc.raw_dim());
    for (from, mut to) in b_loc.axis_iter(Axis(0)).zip(out.axis_iter_mut(Axis(0))) {
        let m = from
            .into_shape_with_order((no, nv))
            .expect("(occupied, virtual) rows");
        let x = t.dot(&m);
        to.assign(&x.into_shape_with_order(no * nv).expect("one row"));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferric_core::memory::pool::{self, MemoryPool};
    use ferric_core::parallel::ParallelContext;
    use ferric_scf::rhf::{solve_rhf, RhfConfig};
    use ferric_scf::screening::SchwarzBounds;
    use ferric_scf::PreparedSystem;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Bytes the pool holds when the occupieds are rotated back to the canonical ones.
    pub(super) static POOL_AT_ROTATION: AtomicUsize = AtomicUsize::new(0);

    /// The fitted integrals and the rotated copy of them are both live while the copy is made:
    /// the reservation for the two (`16 naux no nv`) is still held then.
    #[test]
    fn the_rotated_copy_is_made_inside_its_reservation() {
        if ferric_testkit::pool::rerun_in_own_process() {
            return;
        }
        let _slot = ferric_testkit::pool::CleanSlot::acquire();
        let path = format!(
            "{}/../../testdata/molecules/water.xyz",
            env!("CARGO_MANIFEST_DIR")
        );
        let mol = ferric_core::mol::Molecule::load_xyz(&path).unwrap();
        let sys =
            PreparedSystem::new(mol, &ferric_core::basis::bundled("def2-svp").unwrap()).unwrap();
        let bounds = SchwarzBounds::compute(Operator::coulomb(), sys.basis()).unwrap();
        let rhf = solve_rhf(
            &ParallelContext::default(),
            sys.mol(),
            sys.basis(),
            Operator::coulomb(),
            &bounds,
            &RhfConfig::default(),
        )
        .unwrap();
        let aux = sys
            .prepare_aux(&ferric_core::basis::bundled("def2-svp-rifit").unwrap())
            .unwrap();
        let spaces = rhf.orbital_spaces(sys.mol(), 0).unwrap();
        let setting = LrLocalFit {
            inner: 1e3,
            outer: 2e3,
            response: None,
        };
        pool::install_global(MemoryPool::with_capacity_bytes(1 << 30));
        let made = local_fit_intermediates(
            (sys.basis(), aux.basis()),
            Operator::erf(0.4),
            (&rhf, &spaces),
            (&setting, 1 << 28),
        );
        pool::clear_global();
        let made = made.unwrap();
        let held = POOL_AT_ROTATION.load(Ordering::SeqCst);
        let copies = 16 * made.naux * made.nocc * made.nvir;
        assert!(
            held >= copies,
            "{held} B held, the two copies need {copies} B"
        );
    }
}
