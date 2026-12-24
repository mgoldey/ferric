//! IEF-PCM implicit solvation in the linear-response kernel
//! (`book/src/19-tddft/07-pcm.md#pcm-kernel`).
//!
//! The reference SCF carries the ground-state reaction field (static ε) in
//! its Fock operator, so the orbitals and orbital energies are the solvated
//! ones. The response adds the solvent polarisation induced by the
//! transition density, a Coulomb-like term in the same place as `(ia|jb)`:
//!
//! ```text
//!   A_{iaσ,jbτ} += (L_σᵀ Q_sym L_τ)_{ia,jb}      B_{iaσ,jbτ} += (L_σᵀ Q_sym L_τ)_{ia,jb}
//! ```
//!
//! with `L_σ[k, ia] = (C_iσᵀ L^k C_aσ)` the tessera potential integrals in the
//! particle-hole basis ([`ferric_pcm::tessera_mo_potentials`]) and `Q_sym`
//! the symmetrised IEF-PCM response matrix
//! ([`ferric_pcm::PcmContext::response_matrix`]) at the response dielectric:
//! the optical `ε∞` (nonequilibrium, the default for vertical absorption) or
//! the static `ε` (equilibrium). On a restricted reference the singlet term
//! carries the Coulomb factor 2 and the triplet term is zero (a triplet
//! transition density has no net charge density).

use crate::tddft::OvSpace;
use ferric_core::memory::plan::{Lifetime, MemoryPlan};
use ferric_core::mol::Molecule;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_pcm::{tessera_mo_potentials, PcmConfig, PcmContext};
use ndarray::{s, Array2};

/// `(n_tess)^2` matrices alive at once while the response matrix is built.
const PCM_SETUP_MATRICES: usize = 8;

/// Which dielectric the solvent's response to the transition density sees.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PcmSolvation {
    /// Only the electronic (fast) solvent polarisation follows a vertical
    /// excitation: the response kernel uses the optical dielectric
    /// `eps_optical` (`n²`, the squared refractive index). The conventional
    /// choice for absorption.
    Nonequilibrium {
        /// Optical (high-frequency) dielectric constant, `> 1`.
        eps_optical: f64,
    },
    /// The whole solvent polarisation relaxes to the transition density: the
    /// response kernel uses the static dielectric of [`TddftPcm::pcm`].
    Equilibrium,
}

impl PcmSolvation {
    /// `"nonequilibrium"` or `"equilibrium"`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Nonequilibrium { .. } => "nonequilibrium",
            Self::Equilibrium => "equilibrium",
        }
    }

    /// Parse a frontend's mode string (case-insensitive): `true` for
    /// `"equilibrium"`, `false` for `"nonequilibrium"` (or
    /// `"non-equilibrium"`); anything else is an error.
    pub fn parse_mode(s: &str) -> Result<bool, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "nonequilibrium" | "non-equilibrium" => Ok(false),
            "equilibrium" => Ok(true),
            other => Err(format!(
                "'{other}' is not one of \"nonequilibrium\", \"equilibrium\""
            )),
        }
    }
}

/// IEF-PCM in the linear response of a solvated reference.
#[derive(Debug, Clone)]
pub struct TddftPcm {
    /// The ground-state model: cavity, probe, S/D formulation and the static
    /// dielectric. It must be the `RhfConfig::pcm` the reference SCF was
    /// converged with; `run_tddft` cannot check that (an `ScfResult` does not
    /// record its solvent), as it cannot check `TddftConfig::xc`.
    pub pcm: PcmConfig,
    /// Equilibrium or nonequilibrium response.
    pub solvation: PcmSolvation,
}

impl TddftPcm {
    /// Nonequilibrium response with optical dielectric `eps_optical`, which
    /// must be finite and `> 1` (1 is vacuum).
    pub fn nonequilibrium(pcm: PcmConfig, eps_optical: f64) -> Result<Self, FerricError> {
        if !eps_optical.is_finite() || eps_optical <= 1.0 {
            return Err(FerricError::General(format!(
                "PCM optical dielectric must be > 1.0 and finite, got {eps_optical}"
            )));
        }
        Ok(Self {
            pcm,
            solvation: PcmSolvation::Nonequilibrium { eps_optical },
        })
    }

    /// Equilibrium response at the static dielectric of `pcm`.
    pub fn equilibrium(pcm: PcmConfig) -> Self {
        Self {
            pcm,
            solvation: PcmSolvation::Equilibrium,
        }
    }

    /// The response model of a frontend's solvent settings, the one rule set
    /// behind Python `run_tddft(solvent=, pcm_solvation=, pcm_eps_optical=)`
    /// and the CLI's `[pcm]` / `[tddft] pcm_solvation`. `mode` absent is
    /// nonequilibrium. Nonequilibrium takes `eps_optical`, else `n²` of the
    /// named `solvent` ([`ferric_pcm::solvent_eps_optical`]); with neither (a
    /// numeric dielectric) it is an error, never a silent water value. An
    /// `eps_optical` with equilibrium, or above the static dielectric, is an
    /// error.
    pub fn from_settings(
        pcm: PcmConfig,
        solvent: Option<&str>,
        eps_optical: Option<f64>,
        mode: Option<&str>,
    ) -> Result<Self, String> {
        let equilibrium = mode
            .map(PcmSolvation::parse_mode)
            .transpose()
            .map_err(|e| format!("pcm_solvation: {e}"))?
            .unwrap_or(false);
        if equilibrium {
            if eps_optical.is_some() {
                return Err(
                    "the optical dielectric is the nonequilibrium response's; the \
                            equilibrium response uses the static one. Drop one of them."
                        .to_string(),
                );
            }
            return Ok(Self::equilibrium(pcm));
        }
        let eps_optical = eps_optical
            .or_else(|| solvent.and_then(ferric_pcm::solvent_eps_optical))
            .ok_or_else(|| {
                "a numeric dielectric needs the optical dielectric (pcm_eps_optical / \
                 [pcm] eps_optical: the squared refractive index, e.g. 1.776 for water) for \
                 the default nonequilibrium response, or the equilibrium response"
                    .to_string()
            })?;
        if eps_optical > pcm.epsilon {
            return Err(format!(
                "optical dielectric {eps_optical} exceeds the static dielectric {}",
                pcm.epsilon
            ));
        }
        Self::nonequilibrium(pcm, eps_optical).map_err(|e| match e {
            FerricError::General(m) => m,
            other => other.to_string(),
        })
    }

    /// The dielectric of the response kernel.
    pub fn response_epsilon(&self) -> f64 {
        match self.solvation {
            PcmSolvation::Nonequilibrium { eps_optical } => eps_optical,
            PcmSolvation::Equilibrium => self.pcm.epsilon,
        }
    }
}

/// The PCM response term of one run: the tessera potentials of each spin's
/// particle-hole space and the symmetrised response matrix.
pub(crate) struct PcmKernel {
    /// `L_σ`, `(n_tess, nocc_σ·nvir_σ)`, one per spin (one on a restricted
    /// reference).
    l: Vec<Array2<f64>>,
    /// `Q_sym` at the response dielectric, `(n_tess, n_tess)`.
    q: Array2<f64>,
}

/// A [`PcmKernel`] whose cavity is fixed and whose arrays are in the plan, but
/// not built yet.
///
/// Two steps, because `B(P|ab)` leaves memory only once the plan names every
/// array of the run: a check of the plan before that placement refuses runs
/// the disk tier fits.
#[must_use = "the declared arrays are built by `build`"]
pub(crate) struct DeclaredPcm<'a> {
    cfg: &'a TddftPcm,
    tess: Vec<ferric_pcm::Tessera>,
}

impl<'a> DeclaredPcm<'a> {
    /// Build the cavity of `cfg.pcm` (`O(n_tess)`) and declare in `plan` what
    /// [`DeclaredPcm::build`] allocates for `spaces`. The caller places the
    /// other tensors and commits the plan in between.
    pub(crate) fn new(
        cfg: &'a TddftPcm,
        mol: &Molecule,
        spaces: &[&OvSpace],
        plan: &mut MemoryPlan,
    ) -> Result<Self, FerricError> {
        let tess = match cfg.pcm.cavity.as_ref() {
            Some(t) => t.clone(),
            None => ferric_pcm::build_cavity(mol, &cfg.pcm.cavity_config())?,
        };
        let nt = tess.len();
        let width: usize = spaces.iter().map(|o| o.dim()).sum();
        plan.reserve(
            "PCM tessera potentials L (tess, ia)",
            nt.saturating_mul(width),
            Lifetime::Resident,
        );
        plan.reserve(
            "PCM response matrix Q_sym",
            nt.saturating_mul(nt),
            Lifetime::Resident,
        );
        // S, D, K, R, K^-1, K^-1 R and the symmetrised copy are alive together
        // while the response matrix is formed.
        plan.reserve(
            "PCM setup (S, D, K, R, K inverse, K^-1 R)",
            PCM_SETUP_MATRICES.saturating_mul(nt.saturating_mul(nt)),
            Lifetime::Transient,
        );
        Ok(Self { cfg, tess })
    }

    /// Number of tesserae.
    pub(crate) fn n_tesserae(&self) -> usize {
        self.tess.len()
    }

    /// `Q_sym` at the response dielectric and `L_σ` for each of `spaces`, the
    /// ones declared.
    pub(crate) fn build(
        self,
        obs: &PreparedBasis,
        spaces: &[&OvSpace],
    ) -> Result<PcmKernel, FerricError> {
        // The context is built once, directly at the response dielectric (no
        // ground-state context to derive it from).
        let resp_cfg = PcmConfig {
            epsilon: self.cfg.response_epsilon(),
            ..self.cfg.pcm.clone()
        };
        let ctx = PcmContext::from_tesserae(self.tess, &resp_cfg)?;
        let q = ctx.response_matrix()?;
        let l = spaces
            .iter()
            .map(|o| {
                tessera_mo_potentials(
                    ctx.probe(),
                    obs,
                    ctx.tesserae(),
                    o.c_occ.view(),
                    o.c_vir.view(),
                )
            })
            .collect::<Result<_, _>>()?;
        Ok(PcmKernel { l, q })
    }
}

impl PcmKernel {
    /// `(L_σᵀ Q_sym Σ_τ L_τ x_τ)_σ` for the spin-stacked block `x` (rows:
    /// each spin's `ia` in turn), in the same layout.
    pub(crate) fn apply(&self, x: &Array2<f64>) -> Array2<f64> {
        let mut w = Array2::<f64>::zeros((self.q.nrows(), x.ncols()));
        let mut off = 0;
        for l in &self.l {
            let d = l.ncols();
            w += &l.dot(&x.slice(s![off..off + d, ..]));
            off += d;
        }
        let qw = self.q.dot(&w);
        let mut out = Array2::<f64>::zeros(x.raw_dim());
        let mut off = 0;
        for l in &self.l {
            let d = l.ncols();
            out.slice_mut(s![off..off + d, ..]).assign(&l.t().dot(&qw));
            off += d;
        }
        out
    }

    /// The dense term over the spin-stacked space, `(dim, dim)`.
    pub(crate) fn dense(&self) -> Array2<f64> {
        let dims: Vec<usize> = self.l.iter().map(|l| l.ncols()).collect();
        let n: usize = dims.iter().sum();
        let mut m = Array2::<f64>::zeros((n, n));
        let ql: Vec<Array2<f64>> = self.l.iter().map(|l| self.q.dot(l)).collect();
        let mut ro = 0;
        for (s, ls) in self.l.iter().enumerate() {
            let mut co = 0;
            for (t, qlt) in ql.iter().enumerate() {
                let blk = ls.t().dot(qlt);
                m.slice_mut(s![ro..ro + dims[s], co..co + dims[t]])
                    .assign(&blk);
                co += dims[t];
            }
            ro += dims[s];
        }
        0.5 * (&m + &m.t())
    }

    /// Number of tesserae.
    pub(crate) fn n_tesserae(&self) -> usize {
        self.q.nrows()
    }
}
