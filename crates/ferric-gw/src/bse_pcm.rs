//! IEF-PCM response term of the BSE kernel.
//!
//! The same term ferric's TDDFT adds for a solvated reference
//! (`ferric_tddft::TddftPcm`, `book/src/19-tddft/07-pcm.md`): the reference SCF
//! carries the ground-state reaction field (static dielectric) in its Fock
//! operator, so the orbitals and orbital energies are the solvated ones, and the
//! response adds the solvent polarisation induced by the transition density, a
//! Coulomb-like term in the slot of `(ia|jb)`:
//!
//! ```text
//!   A_{ia,jb} += c_J (L^T Q_sym L)_{ia,jb}        B_{ia,jb} += c_J (L^T Q_sym L)_{ia,jb}
//! ```
//!
//! with `c_J = 2` for singlets, `L[k, ia] = <i|L^k|a>` the tessera potential
//! integrals in the particle-hole basis and `Q_sym` the symmetrised IEF-PCM
//! response matrix at the response dielectric (the optical one for the default
//! nonequilibrium response, the static one for equilibrium).
//!
//! # What this is not
//!
//! The solvent enters the BSE only here and through the reference orbitals. It
//! does **not** enter the GW self-energy (no solvent polarisation of the
//! quasiparticle energies: the G0W0 step is the gas-phase formalism evaluated on
//! the solvated reference) nor the screened direct term `(ab|W|ij)` (the
//! screening of the electron-hole attraction is the molecule's alone). Those are
//! the terms of a state-specific PCM-GW/BSE; they largely cancel each other in a
//! neutral excitation, and omitting both leaves the exchange-like local-field term
//! this module adds. The certificate says so.

use ferric_core::memory::pool::{self, Reservation};
use ferric_core::mol::Molecule;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_pcm::{tessera_mo_potentials, PcmConfig, PcmContext};
use ndarray::{s, Array1, Array2, ArrayView2};

/// `(n_tess)^2` matrices alive at once while the response matrix is built
/// (`ferric_tddft::pcm::PCM_SETUP_MATRICES`).
const PCM_SETUP_MATRICES: usize = 8;

/// The solvent of a BSE run: the ground-state model its reference SCF was
/// converged with, and the dielectric of the response term.
#[derive(Debug, Clone)]
pub struct BsePcm {
    /// The reference's `RhfConfig::pcm`: cavity, probe, S/D formulation and the
    /// static dielectric.
    pub pcm: PcmConfig,
    /// Dielectric of the response term: the optical one (nonequilibrium) or
    /// `pcm.epsilon` (equilibrium).
    pub response_epsilon: f64,
}

impl BsePcm {
    /// Validates `1 < response_epsilon <= pcm.epsilon`.
    pub fn new(pcm: PcmConfig, response_epsilon: f64) -> Result<Self, FerricError> {
        if !response_epsilon.is_finite() || response_epsilon <= 1.0 {
            return Err(FerricError::General(format!(
                "BSE PCM response dielectric must be finite and > 1.0, got {response_epsilon}"
            )));
        }
        if response_epsilon > pcm.epsilon {
            return Err(FerricError::General(format!(
                "BSE PCM response dielectric {response_epsilon} exceeds the static dielectric {}",
                pcm.epsilon
            )));
        }
        Ok(Self {
            pcm,
            response_epsilon,
        })
    }

    /// Refuse a reference SCF that was not converged in this model.
    pub(crate) fn check_reference(
        &self,
        reference: Option<&PcmConfig>,
        driver: &str,
    ) -> Result<(), FerricError> {
        match reference {
            Some(r) if r.same_model(&self.pcm) => Ok(()),
            Some(r) => Err(FerricError::General(format!(
                "{driver}: the PCM response (static dielectric {}) differs from the model the \
                 reference was converged in ({}): solvate the reference with the same \
                 RhfConfig::pcm",
                self.pcm.epsilon, r.epsilon
            ))),
            None => Err(FerricError::General(format!(
                "{driver}: a PCM response needs a solvated reference (RhfConfig::pcm = the \
                 response's model); this ScfResult records none (a vacuum SCF)"
            ))),
        }
    }
}

/// `L` and `Q_sym` of one run.
pub(crate) struct PcmBlock {
    /// `(n_tess, nocc * nvir)`, column `i * nvir + a`.
    l: Array2<f64>,
    /// `(n_tess, n_tess)`.
    q: Array2<f64>,
}

impl PcmBlock {
    /// Build the cavity, `Q_sym` at the response dielectric and `L` for the
    /// `(ia)` window `mos[:, first_act..nocc_total]` x `mos[:, nocc_total..+nvir]`.
    /// The setup peak is checked against the budget before any `(n_tess)^2`
    /// matrix exists; the resident planes stay charged to the shared pool for
    /// the life of the returned reservation.
    pub(crate) fn build(
        cfg: &BsePcm,
        mol: &Molecule,
        obs: &PreparedBasis,
        mos: ArrayView2<'_, f64>,
        window: (usize, usize, usize),
        budget: Option<usize>,
    ) -> Result<(Self, Reservation), FerricError> {
        let (first_act, nocc_total, nvir) = window;
        let nocc = nocc_total - first_act;
        let n = nocc * nvir;
        let tess = match cfg.pcm.cavity.as_ref() {
            Some(t) => t.clone(),
            None => ferric_pcm::build_cavity(mol, &cfg.pcm.cavity_config())?,
        };
        let nt = tess.len();
        let resident = nt.saturating_mul(n).saturating_add(nt.saturating_mul(nt));
        let peak =
            resident.saturating_add(PCM_SETUP_MATRICES.saturating_mul(nt.saturating_mul(nt)));
        let label = format!("BSE PCM response (n_tess = {nt}, nocc*nvir = {n})");
        ferric_core::memory::check_alloc(
            &label,
            peak.saturating_mul(8),
            ferric_core::memory::resolve_budget_bytes(budget),
        )?;
        let reservation = pool::reserve_global(&label, resident.saturating_mul(8))?;
        let resp_cfg = PcmConfig {
            epsilon: cfg.response_epsilon,
            ..cfg.pcm.clone()
        };
        let ctx = PcmContext::from_tesserae(tess, &resp_cfg)?;
        let q = ctx.response_matrix()?;
        let c_occ = mos.slice(s![.., first_act..nocc_total]);
        let c_vir = mos.slice(s![.., nocc_total..nocc_total + nvir]);
        let l = tessera_mo_potentials(ctx.probe(), obs, ctx.tesserae(), c_occ, c_vir)?;
        Ok((Self { l, q }, reservation))
    }

    /// `L^T Q_sym L x` for one `(ia)` vector.
    pub(crate) fn apply(&self, x: &Array1<f64>) -> Array1<f64> {
        let w = self.q.dot(&self.l.dot(x));
        self.l.t().dot(&w)
    }

    /// The dense `(n, n)` term, symmetrised.
    pub(crate) fn dense(&self) -> Array2<f64> {
        let m = self.l.t().dot(&self.q.dot(&self.l));
        0.5 * (&m + &m.t())
    }

    /// The diagonal of the term, in column blocks so the `(n_tess, n)` product
    /// `Q L` never exists at once.
    pub(crate) fn diagonal(&self) -> Array1<f64> {
        const BLOCK: usize = 1024;
        let n = self.l.ncols();
        let mut d = Array1::<f64>::zeros(n);
        let mut c0 = 0;
        while c0 < n {
            let c1 = (c0 + BLOCK).min(n);
            let lb = self.l.slice(s![.., c0..c1]);
            let ql = self.q.dot(&lb);
            for (k, col) in lb.columns().into_iter().enumerate() {
                d[c0 + k] = col.dot(&ql.column(k));
            }
            c0 = c1;
        }
        d
    }
}
