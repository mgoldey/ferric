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
//! # Local-field only (the default)
//!
//! The solvent enters the BSE only here and through the reference orbitals. It
//! does **not** enter the GW self-energy (no solvent polarisation of the
//! quasiparticle energies: the G0W0 step is the gas-phase formalism evaluated on
//! the solvated reference) nor the screened direct term `(ab|W|ij)` (the
//! screening of the electron-hole attraction is the molecule's alone). The
//! certificate says so.
//!
//! # State-specific (`BsePcm::state_specific`)
//!
//! Adds the two missing pieces, which together (with `Z = 1`; the driver weights
//! each orbital's `Sigma_pol` by its `Z` and not the direct term) are the polarisation energy of
//! the exciton's difference density `Δρ = ρ_a − ρ_i` in the response dielectric,
//! `½ Δρᵀ (Lᵀ Q L) Δρ = ½ r_aa + ½ r_ii − L_aaᵀ Q L_ii`, with
//! `r_pp = L_ppᵀ Q L_pp` (negative) and `L_pp[k] = <p|L^k|p>`:
//!
//! * the **self-energy** terms `Σ_pol,pp = +½ r_pp` (virtual: an added electron
//!   is stabilised) and `−½ r_pp` (occupied: a hole is stabilised, so the
//!   orbital energy rises), applied as the first-order-exact quasiparticle
//!   shift `ε_qp,p += Z_p Σ_pol,pp` (`Z_p` the G0W0 renormalisation factor);
//! * the **direct** terms `A_{ia,jb} −= L^T Q L` on `(ab|ij)` and
//!   `B_{ia,jb} −= L^T Q L` on `(ib|aj)`: the solvent's screening of the
//!   electron-hole attraction, with the same `Q` as the local-field term.
//!
//! This is a diagonal-in-orbitals self-energy correction in the spirit of
//! state-specific PCM-GW/BSE (Duchemin, Jacquemin and Blase, J. Chem. Phys. 144,
//! 164106 (2016)), not a reproduction of that method: ferric has no off-diagonal
//! `Σ_pol`, no frequency dependence of the solvent response, and the reference's
//! ground-state reaction field (static dielectric) is not subtracted from the
//! orbital energies it already shifts. No other code was compared. The
//! certificate says so.

use ferric_core::memory::pool::{self, Reservation};
use ferric_core::mol::Molecule;
use ferric_core::orbitals::{ActiveOccupied, Virtuals};
use ferric_core::worker_width::ordered_waves;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_pcm::{tessera_mo_potential_blocks, PcmConfig, PcmContext};
use ferric_solve::space::{Dense, VectorSpace};
use ferric_solve::{pcg, positive, Halt, LinearOutcome, Residual, Rules};
use ndarray::{s, Array1, Array2};

/// `(n_tess)^2` matrices alive at once while the response matrix is built
/// (`ferric_tddft::pcm::PCM_SETUP_MATRICES`).
const PCM_SETUP_MATRICES: usize = 8;

/// Column block of the dense `L^T Q L` contraction.
const DENSE_BLOCK: usize = 1024;

/// How many frontier orbitals per side the COHSEX diagnostic reports.
const FRONTIER: usize = 3;

/// The static COHSEX direct self-energy of one frontier orbital `p`, in Ha:
/// `psex = -Σ_i^occ r_pi`, `pcoh = ½ Σ_n^all r_pn` with
/// `r_pn = L_pn^T Q L_pn` (negative), the sums over the window's orbitals;
/// `diagonal` is the `n = p` approximation the BSE uses (`-r_pp/2` for an
/// occupied `p`, `+r_pp/2` for a virtual one).
#[derive(Debug, Clone, Copy)]
pub(crate) struct CohsexRow {
    /// Index into the window's occupied (or virtual) orbitals.
    pub index: usize,
    pub occupied: bool,
    pub diagonal: f64,
    pub psex: f64,
    pub pcoh: f64,
}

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
    /// Also put the solvent in the quasiparticle energies and the direct term
    /// (see the module docs). Default `false`: the local-field term only.
    pub state_specific: bool,
    /// With `state_specific`: the polarisation self-energy of each orbital as
    /// the full static COHSEX direct sum over every orbital of the window
    /// (`½(Σ_a r_pa − Σ_i r_pi)`), instead of its `n = p` term. Needs
    /// `state_specific`. Default `false`.
    pub full_self_energy: bool,
}

impl BsePcm {
    /// Validates `1 < response_epsilon <= pcm.epsilon`, both finite.
    pub fn new(pcm: PcmConfig, response_epsilon: f64) -> Result<Self, FerricError> {
        if !pcm.epsilon.is_finite() || pcm.epsilon <= 1.0 {
            return Err(FerricError::General(format!(
                "BSE PCM static dielectric must be finite and > 1.0, got {}",
                pcm.epsilon
            )));
        }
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
            state_specific: false,
            full_self_energy: false,
        })
    }

    /// Use the full static COHSEX sums for the polarisation self-energy
    /// (needs [`BsePcm::with_state_specific`]).
    #[must_use]
    pub fn with_full_self_energy(mut self, on: bool) -> Self {
        self.full_self_energy = on;
        self
    }

    /// Switch the state-specific terms on or off.
    #[must_use]
    pub fn with_state_specific(mut self, on: bool) -> Self {
        self.state_specific = on;
        self
    }

    /// The checks of [`BsePcm::new`], again: the fields are public, so a caller
    /// can assign a response dielectric above the static one after `new`.
    pub(crate) fn validate(&self) -> Result<(), FerricError> {
        Self::new(self.pcm.clone(), self.response_epsilon)?;
        if self.full_self_energy && !self.state_specific {
            return Err(FerricError::General(
                "BSE PCM: the full COHSEX self-energy is a state-specific term; set \
                 state_specific as well"
                    .into(),
            ));
        }
        Ok(())
    }

    /// Refuse a reference SCF that was not converged in this model.
    pub(crate) fn check_reference(
        &self,
        reference: Option<&PcmConfig>,
        driver: &str,
    ) -> Result<(), FerricError> {
        self.validate()?;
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
    /// The state-specific planes, when asked for.
    ss: Option<StateSpecific>,
}

/// The planes of the state-specific terms.
struct StateSpecific {
    /// `Q · L_oo`, `(n_tess, nocc²)`, column `i * nocc + j`.
    g_oo: Array2<f64>,
    /// `L_vv`, `(n_tess, nvir²)`, column `a * nvir + b`.
    l_vv: Array2<f64>,
    /// `Q · L_ov`, `(n_tess, nocc * nvir)`; only the full problem reads it.
    h_ov: Option<Array2<f64>>,
    /// `L_pp` for the occupied window, `(n_tess, nocc)`.
    d_oo: Array2<f64>,
    /// `L_pp` for the virtuals, `(n_tess, nvir)`.
    d_vv: Array2<f64>,
    /// The raw `L_oo` columns of the last [`FRONTIER`] occupied orbitals `p`
    /// (all `i`), `(n_tess, n_front * nocc)`, column `k * nocc + i` for
    /// `p = front_first + k`: what the static COHSEX sums of the frontier read.
    l_oo_front: Array2<f64>,
    front_first: usize,
    /// The full static COHSEX self-energies `(occupied, virtual)` when asked
    /// for (`BsePcm::full_self_energy`).
    sigma_full: Option<(Array1<f64>, Array1<f64>)>,
    nocc: usize,
    nvir: usize,
}

/// Bytes (f64s) of the state-specific planes, besides `L` and `Q`.
fn state_specific_words(nt: usize, nocc: usize, nvir: usize, full: bool) -> usize {
    let g = nt.saturating_mul(nocc * nocc);
    let v = nt.saturating_mul(nvir * nvir);
    let h = if full {
        nt.saturating_mul(nocc * nvir)
    } else {
        0
    };
    let d = nt.saturating_mul(nocc + nvir); // the stored diagonals d_oo, d_vv
                                            // The raw `L_oo` columns of the frontier occupied orbitals kept for the
                                            // COHSEX report (`StateSpecific::l_oo_front`).
    let front = nt.saturating_mul(nocc.min(FRONTIER).saturating_mul(nocc));
    g.saturating_add(v)
        .saturating_add(h)
        .saturating_add(d)
        .saturating_add(front)
}

/// Most partial sums a direct term keeps. The tesserae are split into at most
/// this many equal blocks, a function of their count only, so the grouping of
/// the sum (and its bits) does not depend on the thread count.
const TESSERA_BLOCKS: usize = 64;

/// `-Σ_k term(k)` over `k < nt`, flattened row-major: each block of tesserae
/// is summed by one task and the blocks are added in ascending order. Holds
/// at most [`TESSERA_BLOCKS`] arrays of `dim`, small beside `L_vv`.
fn tessera_sum(
    nt: usize,
    dim: (usize, usize),
    term: impl Fn(usize) -> Array2<f64> + Sync + Send,
) -> Array1<f64> {
    let block = nt.div_ceil(TESSERA_BLOCKS).max(1);
    let n_blocks = nt.div_ceil(block);
    let mut sum = Array2::<f64>::zeros(dim);
    ordered_waves(
        n_blocks,
        n_blocks,
        |b| {
            let mut acc = Array2::<f64>::zeros(dim);
            for k in b * block..((b + 1) * block).min(nt) {
                acc -= &term(k);
            }
            acc
        },
        |_, part| sum += &part,
    );
    Array1::from_iter(sum)
}

impl PcmBlock {
    /// Build the cavity, `Q_sym` at the response dielectric and `L` for the
    /// `(ia)` space of the columns `(occ, vir)` of `mos`.
    /// The setup peak is checked against the budget before any `(n_tess)^2`
    /// matrix exists; the resident planes stay charged to the shared pool for
    /// the life of the returned reservation.
    pub(crate) fn build(
        cfg: &BsePcm,
        mol: &Molecule,
        obs: &PreparedBasis,
        mos: &Array2<f64>,
        (occ, vir): (ActiveOccupied, Virtuals),
        budget: Option<usize>,
        full: bool,
    ) -> Result<(Self, Reservation), FerricError> {
        let (nocc, nvir) = (occ.len(), vir.len());
        let n = nocc * nvir;
        let tess = match cfg.pcm.cavity.as_ref() {
            Some(t) => t.clone(),
            None => ferric_pcm::build_cavity(mol, &cfg.pcm.cavity_config())?,
        };
        let nt = tess.len();
        let mut resident = nt.saturating_mul(n).saturating_add(nt.saturating_mul(nt));
        if cfg.state_specific {
            resident = resident.saturating_add(state_specific_words(nt, nocc, nvir, full));
            if cfg.full_self_energy {
                // The stored full COHSEX self-energies, `(nocc, nvir)`, live
                // as long as the block.
                resident = resident.saturating_add(nocc.saturating_add(nvir));
            }
        }
        // Transient while the planes are built: the raw `L_oo` before `Q L_oo`
        // replaces it, and (for the full problem) the raw `L_ov` beside `Q L_ov`.
        let transient = if cfg.state_specific {
            // `L_oo`, and for the full self-energy the blocked `Q L` products
            // and the quadratic-form results `r_oo`, `r_ov`, `r_vv` that
            // `full_self_energy` holds at once.
            nt.saturating_mul(nocc * nocc)
                .saturating_add(if cfg.full_self_energy {
                    nt.saturating_mul(2 * 1024)
                        .saturating_add(nocc.saturating_mul(nocc))
                        .saturating_add(n)
                        .saturating_add(nvir.saturating_mul(nvir))
                } else {
                    0
                })
        } else {
            0
        };
        let peak = resident
            .saturating_add(transient)
            .saturating_add(PCM_SETUP_MATRICES.saturating_mul(nt.saturating_mul(nt)));
        let label = format!(
            "BSE PCM response{} (n_tess = {nt}, nocc = {nocc}, nvir = {nvir})",
            if cfg.state_specific {
                " (state-specific)"
            } else {
                ""
            }
        );
        ferric_core::memory::check_alloc(
            &label,
            peak.saturating_mul(8),
            ferric_core::memory::resolve_budget_bytes(budget),
        )?;
        let reservation = pool::reserve_global(&label, resident.saturating_mul(8))?;
        // The setup matrices (S, D, their inverse, the response matrix) and the
        // raw `L_oo` are co-resident beside the planes until the block is built:
        // charge them to the live pool too, and release them on return.
        let _scratch = pool::reserve_global(
            &format!("{label}: setup scratch"),
            peak.saturating_sub(resident).saturating_mul(8),
        )?;
        let resp_cfg = PcmConfig {
            epsilon: cfg.response_epsilon,
            ..cfg.pcm.clone()
        };
        let ctx = PcmContext::from_tesserae(tess, &resp_cfg)?;
        let q = ctx.response_matrix()?;
        let c_occ = occ.columns(mos);
        let c_vir = vir.columns(mos);
        if !cfg.state_specific {
            let mut out =
                tessera_mo_potential_blocks(ctx.probe(), obs, ctx.tesserae(), &[(c_occ, c_vir)])?;
            return Ok((
                Self {
                    l: out.remove(0),
                    q,
                    ss: None,
                },
                reservation,
            ));
        }
        // One AO sweep for the three blocks.
        let mut out = tessera_mo_potential_blocks(
            ctx.probe(),
            obs,
            ctx.tesserae(),
            &[(c_occ, c_vir), (c_occ, c_occ), (c_vir, c_vir)],
        )?;
        let l_vv = out.pop().expect("three blocks");
        let l_oo = out.pop().expect("three blocks");
        let l = out.pop().expect("three blocks");
        let d_oo = diagonal_columns(&l_oo, nocc);
        let d_vv = diagonal_columns(&l_vv, nvir);
        let front_first = nocc.saturating_sub(FRONTIER);
        let l_oo_front = l_oo
            .slice(s![.., front_first * nocc..nocc * nocc])
            .to_owned();
        let g_oo = q.dot(&l_oo);
        let sigma_full = cfg
            .full_self_energy
            .then(|| full_self_energy(&q, &l, &l_oo, &g_oo, &l_vv, nocc, nvir));
        drop(l_oo);
        let h_ov = full.then(|| q.dot(&l));
        Ok((
            Self {
                l,
                q,
                ss: Some(StateSpecific {
                    g_oo,
                    l_vv,
                    h_ov,
                    d_oo,
                    d_vv,
                    l_oo_front,
                    front_first,
                    sigma_full,
                    nocc,
                    nvir,
                }),
            },
            reservation,
        ))
    }

    /// Whether the state-specific planes are present.
    pub(crate) fn is_state_specific(&self) -> bool {
        self.ss.is_some()
    }

    /// Whether the self-energies are the full static COHSEX sums.
    pub(crate) fn is_full_self_energy(&self) -> bool {
        self.ss.as_ref().is_some_and(|s| s.sigma_full.is_some())
    }

    /// The raw polarisation self-energies `(Σ_pol(occupied), Σ_pol(virtual))`
    /// in Ha: `-r_pp/2` for each occupied orbital of the window (positive: a
    /// hole is stabilised, so the orbital energy rises) and `+r_pp/2` for each
    /// virtual (negative), `r_pp = L_pp^T Q L_pp`. `None` without the
    /// state-specific planes.
    pub(crate) fn polarisation_self_energy(&self) -> Option<(Array1<f64>, Array1<f64>)> {
        let ss = self.ss.as_ref()?;
        if let Some((occ, vir)) = ss.sigma_full.as_ref() {
            return Some((occ.clone(), vir.clone()));
        }
        let r = |d: &Array2<f64>| -> Array1<f64> {
            let qd = self.q.dot(d);
            Array1::from_iter((0..d.ncols()).map(|p| d.column(p).dot(&qd.column(p))))
        };
        let occ = r(&ss.d_oo).mapv(|v| -0.5 * v);
        let vir = r(&ss.d_vv).mapv(|v| 0.5 * v);
        Some((occ, vir))
    }

    /// The direct term of A on one `(ia)` vector: `-Σ_k G_k X L_vv^k`, with
    /// `G_k = (Q L_oo)_k`. Zero without the state-specific planes.
    pub(crate) fn direct_a_apply(&self, x: &Array1<f64>) -> Array1<f64> {
        let Some(ss) = self.ss.as_ref() else {
            return Array1::zeros(x.len());
        };
        let (no, nv) = (ss.nocc, ss.nvir);
        let xm = x
            .view()
            .into_shape_with_order((no, nv))
            .expect("(nocc, nvir)");
        tessera_sum(ss.g_oo.nrows(), (no, nv), |k| {
            let g = ss
                .g_oo
                .row(k)
                .into_shape_with_order((no, no))
                .expect("(nocc, nocc)");
            let v = ss
                .l_vv
                .row(k)
                .into_shape_with_order((nv, nv))
                .expect("(nvir, nvir)");
            g.dot(&xm).dot(&v)
        })
    }

    /// The direct term of B on one `(ia)` vector: `-Σ_k (L_ov^k Xᵀ) H_k`, with
    /// `H_k = (Q L_ov)_k`. Zero without the state-specific planes.
    pub(crate) fn direct_b_apply(&self, x: &Array1<f64>) -> Array1<f64> {
        let Some(ss) = self.ss.as_ref() else {
            return Array1::zeros(x.len());
        };
        let h = ss
            .h_ov
            .as_ref()
            .expect("the full problem builds Q L_ov (PcmBlock::build full=true)");
        let (no, nv) = (ss.nocc, ss.nvir);
        let xt = x
            .view()
            .into_shape_with_order((no, nv))
            .expect("(nocc, nvir)")
            .t()
            .to_owned();
        tessera_sum(self.l.nrows(), (no, nv), |k| {
            let l = self
                .l
                .row(k)
                .into_shape_with_order((no, nv))
                .expect("(nocc, nvir)");
            let hk = h
                .row(k)
                .into_shape_with_order((no, nv))
                .expect("(nocc, nvir)");
            l.dot(&xt).dot(&hk)
        })
    }

    /// The diagonal of the direct term of A: `-L_aa^T Q L_ii` at `(ia, ia)`.
    pub(crate) fn direct_a_diagonal(&self) -> Array1<f64> {
        let Some(ss) = self.ss.as_ref() else {
            return Array1::zeros(self.l.ncols());
        };
        let (no, nv) = (ss.nocc, ss.nvir);
        let m = ss.d_vv.t().dot(&self.q.dot(&ss.d_oo)); // (nvir, nocc)
        Array1::from_iter(
            (0..no)
                .flat_map(|i| (0..nv).map(move |a| (i, a)))
                .map(|(i, a)| -m[(a, i)]),
        )
    }

    /// The dense direct terms `(A_direct, B_direct)`, each `(n, n)`, or `None`
    /// without the state-specific planes. `B_direct` is `None` for a TDA build.
    pub(crate) fn dense_direct(&self) -> Option<(Array2<f64>, Option<Array2<f64>>)> {
        let ss = self.ss.as_ref()?;
        let (no, nv) = (ss.nocc, ss.nvir);
        let n = no * nv;
        // A[(ia),(jb)] = -sum_k G^k_ij Lvv^k_ab.
        let t = ss.g_oo.t().dot(&ss.l_vv); // ((ij), (ab))
        let mut a = Array2::<f64>::zeros((n, n));
        for i in 0..no {
            for j in 0..no {
                for aa in 0..nv {
                    for b in 0..nv {
                        a[(i * nv + aa, j * nv + b)] = -t[(i * no + j, aa * nv + b)];
                    }
                }
            }
        }
        let b = ss.h_ov.as_ref().map(|h| {
            // B[(ia),(jb)] = -sum_k Lov^k_ib H^k_ja.
            let t2 = self.l.t().dot(h); // ((ib), (ja))
            let mut bm = Array2::<f64>::zeros((n, n));
            for i in 0..no {
                for j in 0..no {
                    for aa in 0..nv {
                        for bb in 0..nv {
                            bm[(i * nv + aa, j * nv + bb)] = -t2[(i * nv + bb, j * nv + aa)];
                        }
                    }
                }
            }
            bm
        });
        Some((a, b))
    }

    /// Static solvent contribution to the screened self-energy of orbital
    /// `p`, additive and coupled: `(1/2) <pp| W_solv |pp>` for the added or
    /// removed charge density `|p|^2`.
    ///
    /// The additive value is `r_pp = L_pp^T Q L_pp` (the solvent polarised
    /// by the bare charge, on top of the solute's own RPA screening). The
    /// coupled value is `W_tot - W_RPA` with `W_tot = (v + F) + (v + F) chi
    /// (v + F)`, where the solute's static RPA response `chi` is itself
    /// screened by the solvent's reaction-field kernel `F = L^T Q L`
    /// (closed shell, `A + B = Delta + 4 (V + F)` on the `(ia)` pairs, the
    /// transitions of the window only). The solute's polarisability reduces
    /// the field the solvent sees, and the solvent's reaction field reduces
    /// the solute's response. Which of the two is larger in magnitude is not
    /// fixed by the algebra (the cross term between the solute's response to
    /// the bare charge and the solvent's field can have either sign); the
    /// computed values decide.
    ///
    /// `b_ov` is `(naux, n)` (column `i * nvir + a`), `b_pp` the bare RI
    /// factors of `|p|^2`, `l_pp` its tessera potentials, `delta` the
    /// transition energies of the screening. Returns `(additive, coupled)`,
    /// both `<pp| W_solv |pp>` (negative); the caller applies the `+-1/2`.
    pub(crate) fn coupled_wsolv(
        &self,
        b_ov: &Array2<f64>,
        delta: &Array1<f64>,
        b_pp: &Array1<f64>,
        l_pp: &Array1<f64>,
    ) -> Result<(f64, f64), FerricError> {
        let mv = |x: &Array1<f64>| -> Array1<f64> { delta * x + 4.0 * b_ov.t().dot(&b_ov.dot(x)) };
        let mvf = |x: &Array1<f64>| -> Array1<f64> { mv(x) + 4.0 * self.apply(x) };
        let g = b_ov.t().dot(b_pp);
        let bb = b_pp.dot(b_pp);
        let ql = self.q.dot(l_pp);
        let f = self.l.t().dot(&ql);
        let fpp = l_pp.dot(&ql);
        let w0 = bb - 4.0 * g.dot(&solve_static_response(mv, &g, delta)?);
        let gt = &g + &f;
        let wt = (bb + fpp) - 4.0 * gt.dot(&solve_static_response(mvf, &gt, delta)?);
        Ok((fpp, wt - w0))
    }

    /// Print the additive and the coupled static solvent self-energy of the
    /// frontier orbitals (a diagnostic; see [`PcmBlock::coupled_wsolv`]).
    pub(crate) fn report_coupled_screening(
        &self,
        b_ov: &Array2<f64>,
        delta: &Array1<f64>,
        b_oo_diag: &Array2<f64>,
        b_vv_diag: &Array2<f64>,
    ) -> Result<(), FerricError> {
        let ss = self.ss.as_ref().ok_or_else(|| {
            FerricError::General("coupled screening needs the state-specific planes".into())
        })?;
        let ev = 27.211_386_245_988;
        let (no, nv) = (ss.nocc, ss.nvir);
        let occ: Vec<usize> = (0..no.min(3)).map(|k| no - 1 - k).collect();
        let vir: Vec<usize> = (0..nv.min(3)).collect();
        for (label, orbs, sign) in [("occupied", occ, -0.5), ("virtual", vir, 0.5)] {
            for p in orbs {
                let (b_pp, l_pp) = if label == "occupied" {
                    (b_oo_diag.column(p).to_owned(), ss.d_oo.column(p).to_owned())
                } else {
                    (b_vv_diag.column(p).to_owned(), ss.d_vv.column(p).to_owned())
                };
                let (add, coupled) = self.coupled_wsolv(b_ov, delta, &b_pp, &l_pp)?;
                eprintln!(
                    "ferric BSE PCM coupled screening, {label} {p:>3}: additive {:+.3} eV, \
                     coupled {:+.3} eV, ratio {:.3}",
                    sign * add * ev,
                    sign * coupled * ev,
                    coupled / add
                );
            }
        }
        Ok(())
    }

    /// `r_n = L_n^T Q L_n` for each column `n` of `l`.
    fn quad_forms(&self, l: &Array2<f64>) -> Array1<f64> {
        let ql = self.q.dot(l);
        Array1::from_iter((0..l.ncols()).map(|n| l.column(n).dot(&ql.column(n))))
    }

    /// The full static COHSEX direct sums of the frontier orbitals (see
    /// [`CohsexRow`]), over every occupied and virtual orbital of the window.
    /// `None` without the state-specific planes.
    pub(crate) fn static_cohsex_sums(&self) -> Option<Vec<CohsexRow>> {
        let ss = self.ss.as_ref()?;
        let (no, nv) = (ss.nocc, ss.nvir);
        let mut rows = Vec::new();
        // Occupied p: r_pi from the raw L_oo columns and G = Q L_oo, r_pa from L_ov.
        for p in ss.front_first..no {
            let k = p - ss.front_first;
            let r_oo: Vec<f64> = (0..no)
                .map(|i| {
                    ss.l_oo_front
                        .column(k * no + i)
                        .dot(&ss.g_oo.column(p * no + i))
                })
                .collect();
            let l_pv =
                Array2::from_shape_fn((self.l.nrows(), nv), |(t, a)| self.l[[t, p * nv + a]]);
            let r_ov = self.quad_forms(&l_pv);
            let sum_oo: f64 = r_oo.iter().sum();
            let sum_ov: f64 = r_ov.iter().sum();
            rows.push(CohsexRow {
                index: p,
                occupied: true,
                diagonal: -0.5 * r_oo[p],
                psex: -sum_oo,
                pcoh: 0.5 * (sum_oo + sum_ov),
            });
        }
        // Virtual p: r_pb from L_vv, r_pi from the L_ov columns of the pair (i, p).
        for p in 0..nv.min(FRONTIER) {
            let l_pb =
                Array2::from_shape_fn((self.l.nrows(), nv), |(t, b)| ss.l_vv[[t, p * nv + b]]);
            let r_vv = self.quad_forms(&l_pb);
            let l_ip =
                Array2::from_shape_fn((self.l.nrows(), no), |(t, i)| self.l[[t, i * nv + p]]);
            let r_ov = self.quad_forms(&l_ip);
            let sum_vv: f64 = r_vv.iter().sum();
            let sum_ov: f64 = r_ov.iter().sum();
            rows.push(CohsexRow {
                index: p,
                occupied: false,
                diagonal: 0.5 * r_vv[p],
                psex: -sum_ov,
                pcoh: 0.5 * (sum_ov + sum_vv),
            });
        }
        Some(rows)
    }

    /// Words the static COHSEX report allocates at its peak: per frontier
    /// orbital a gathered `(n_tess, m)` plane and its `Q` product, one orbital
    /// at a time, `m = max(nocc, nvir)`.
    pub(crate) fn cohsex_workspace_words(&self) -> usize {
        let Some(ss) = self.ss.as_ref() else {
            return 0;
        };
        self.l
            .nrows()
            .saturating_mul(2)
            .saturating_mul(ss.nocc.max(ss.nvir))
    }

    /// Print the full static COHSEX direct sums of the frontier orbitals next
    /// to the diagonal approximation (a diagnostic).
    pub(crate) fn report_static_cohsex(&self) {
        let Some(rows) = self.static_cohsex_sums() else {
            return;
        };
        let ev = 27.211_386_245_988;
        for r in rows {
            let full = r.psex + r.pcoh;
            eprintln!(
                "ferric BSE PCM static COHSEX, {} {:>3}: diagonal {:+.3} eV, full {:+.3} eV \
                 (PSEX {:+.3}, PCOH {:+.3}), PSEX/PCOH {:.3}",
                if r.occupied { "occupied" } else { "virtual " },
                r.index,
                r.diagonal * ev,
                full * ev,
                r.psex * ev,
                r.pcoh * ev,
                r.psex / r.pcoh
            );
        }
    }

    /// `L^T Q_sym L x` for one `(ia)` vector.
    pub(crate) fn apply(&self, x: &Array1<f64>) -> Array1<f64> {
        let w = self.q.dot(&self.l.dot(x));
        self.l.t().dot(&w)
    }

    /// Words of the scratch [`PcmBlock::dense`] holds beside its `(n, n)`
    /// result at a time: the `(n_tess, BLOCK)` product `Q L` and the
    /// `(n, BLOCK)` block of `L^T (Q L)` before it is copied in.
    pub(crate) fn dense_scratch_words(&self) -> usize {
        DENSE_BLOCK
            .min(self.l.ncols())
            .saturating_mul(self.l.nrows().saturating_add(self.l.ncols()))
    }

    /// The dense `(n, n)` term, symmetrised. Built in column blocks, so the
    /// `(n_tess, n)` product `Q L` never exists at once and the peak is the
    /// result alone (symmetrised in place).
    pub(crate) fn dense(&self) -> Array2<f64> {
        const BLOCK: usize = DENSE_BLOCK;
        let n = self.l.ncols();
        let mut m = Array2::<f64>::zeros((n, n));
        let mut c0 = 0;
        while c0 < n {
            let c1 = (c0 + BLOCK).min(n);
            let ql = self.q.dot(&self.l.slice(s![.., c0..c1]));
            m.slice_mut(s![.., c0..c1]).assign(&self.l.t().dot(&ql));
            c0 = c1;
        }
        for i in 0..n {
            for j in i + 1..n {
                let v = 0.5 * (m[[i, j]] + m[[j, i]]);
                m[[i, j]] = v;
                m[[j, i]] = v;
            }
        }
        m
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

/// Columns `p * n + p` of a `(n_tess, n * n)` plane: the `(n_tess, n)` diagonal
/// potentials `L_pp`.
/// `r_c = L_c^T Q L_c` for every column `c` of `l`, in column blocks so the
/// `(n_tess, ncols)` product `Q L` never exists at once.
fn quad_forms_blocked(q: &Array2<f64>, l: &Array2<f64>) -> Array1<f64> {
    const BLOCK: usize = 1024;
    let n = l.ncols();
    let mut r = Array1::<f64>::zeros(n);
    let mut c0 = 0;
    while c0 < n {
        let c1 = (c0 + BLOCK).min(n);
        let lb = l.slice(s![.., c0..c1]);
        let ql = q.dot(&lb);
        for c in c0..c1 {
            r[c] = lb.column(c - c0).dot(&ql.column(c - c0));
        }
        c0 = c1;
    }
    r
}

/// The full static COHSEX direct self-energy of every orbital of the window,
/// `½(Σ_a r_pa − Σ_i r_pi)` (`PSEX + PCOH`, with `r_pn = L_pn^T Q L_pn`, the
/// sums over the window's virtual and occupied orbitals), as `(occupied,
/// virtual)`. The `n = p` term alone is `-r_pp/2` (occupied) and `+r_pp/2`
/// (virtual), the diagonal approximation. `g_oo = Q l_oo` is already built.
fn full_self_energy(
    q: &Array2<f64>,
    l_ov: &Array2<f64>,
    l_oo: &Array2<f64>,
    g_oo: &Array2<f64>,
    l_vv: &Array2<f64>,
    nocc: usize,
    nvir: usize,
) -> (Array1<f64>, Array1<f64>) {
    // r_oo[p * nocc + i] = L_pi . (Q L_pi)
    let r_oo: Array1<f64> =
        Array1::from_iter((0..nocc * nocc).map(|c| l_oo.column(c).dot(&g_oo.column(c))));
    let r_ov = quad_forms_blocked(q, l_ov); // [i * nvir + a]
    let r_vv = quad_forms_blocked(q, l_vv); // [a * nvir + b]
    let occ = Array1::from_iter((0..nocc).map(|p| {
        let s_vir: f64 = (0..nvir).map(|a| r_ov[p * nvir + a]).sum();
        let s_occ: f64 = (0..nocc).map(|i| r_oo[p * nocc + i]).sum();
        0.5 * (s_vir - s_occ)
    }));
    let vir = Array1::from_iter((0..nvir).map(|a| {
        let s_vir: f64 = (0..nvir).map(|b| r_vv[a * nvir + b]).sum();
        let s_occ: f64 = (0..nocc).map(|i| r_ov[i * nvir + a]).sum();
        0.5 * (s_vir - s_occ)
    }));
    (occ, vir)
}

fn diagonal_columns(plane: &Array2<f64>, n: usize) -> Array2<f64> {
    let mut d = Array2::<f64>::zeros((plane.nrows(), n));
    for p in 0..n {
        d.column_mut(p).assign(&plane.column(p * n + p));
    }
    d
}

/// Conjugate gradients for the symmetric positive definite `m x = rhs`,
/// preconditioner `diag`, to a relative residual of `1e-10`. Fails on a
/// non-positive curvature (an unstable response) or on reaching the iteration
/// cap.
fn solve_static_response(
    m: impl Fn(&Array1<f64>) -> Array1<f64>,
    rhs: &Array1<f64>,
    diag: &Array1<f64>,
) -> Result<Array1<f64>, FerricError> {
    let target = 1e-10 * rhs.dot(rhs).sqrt();
    let outcome = pcg(
        &Dense,
        |p: &Vec<f64>, ap: &mut Vec<f64>| {
            *ap = m(&Array1::from_vec(p.clone())).to_vec();
            Ok(())
        },
        |r: &Vec<f64>, z: &mut Vec<f64>| {
            for ((z, r), d) in z.iter_mut().zip(r).zip(diag) {
                *z = r / d;
            }
        },
        rhs.to_vec(),
        None,
        Rules {
            max_iter: 1000,
            stop: |r: &Vec<f64>, _| Residual::at_most(Dense.dot(r, r).sqrt(), target),
            curvature: positive,
        },
    )?;
    match outcome {
        LinearOutcome::Converged(s) => Ok(Array1::from_vec(s.x)),
        LinearOutcome::Stopped(_, Halt::Curvature { .. }) => Err(FerricError::General(
            "the coupled static response is not positive definite".into(),
        )),
        LinearOutcome::Stopped(s, halt) => Err(FerricError::General(format!(
            "the coupled static response did not converge: {} after {} iterations, residual \
             {:.3e} (target {target:.3e})",
            if matches!(halt, Halt::MaxIterations) {
                "iteration cap"
            } else {
                "not finite"
            },
            s.iterations,
            s.residual
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferric_core::basis;
    use ferric_core::orbitals::OrbitalSpace;
    use ferric_core::parallel::ParallelContext;
    use ferric_integrals::operator::Operator;
    use ferric_pcm::tessera_mo_potentials;
    use ferric_scf::rhf::{solve_rhf, RhfConfig};
    use ferric_scf::screening::SchwarzBounds;

    struct Water {
        mol: Molecule,
        obs: PreparedBasis,
        mos: Array2<f64>,
        nocc: usize,
        nvir: usize,
    }

    fn water_scf(pcm: &PcmConfig) -> Water {
        let xyz =
            "3\nH2O\nO 0.0 0.0 0.117790\nH 0.0 0.755453 -0.471161\nH 0.0 -0.755453 -0.471161\n";
        let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
        let bs = basis::bundled("6-31g").unwrap();
        let obs = PreparedBasis::new(&mol, &bs).unwrap();
        let bounds = SchwarzBounds::compute(Operator::coulomb(), &obs).unwrap();
        let mut cfg = RhfConfig::default();
        cfg.pcm = Some(pcm.clone());
        let r = solve_rhf(
            &ParallelContext::default(),
            &mol,
            &obs,
            Operator::coulomb(),
            &bounds,
            &cfg,
        )
        .unwrap();
        let nocc = mol.nelec() as usize / 2;
        let nmo = r.eps_r().len();
        Water {
            mol,
            obs,
            mos: r.mos_r().to_owned(),
            nocc,
            nvir: nmo - nocc,
        }
    }

    fn block(w: &Water, cfg: &BsePcm, full: bool) -> PcmBlock {
        let space = OrbitalSpace::checked(w.nocc, w.nocc + w.nvir, 0).unwrap();
        PcmBlock::build(
            cfg,
            &w.mol,
            &w.obs,
            &w.mos,
            (space.active_occupied(), space.virtuals()),
            None,
            full,
        )
        .unwrap()
        .0
    }

    fn pseudo_vec(n: usize, seed: f64) -> Array1<f64> {
        Array1::from_shape_fn(n, |i| ((i as f64 * 0.83 + seed).sin() * 0.7).tanh())
    }

    /// Catches: the static COHSEX sums of the frontier orbitals reading the
    /// wrong pair columns (an `(i, a)` vs `(a, i)` slip, a stale `L_oo`
    /// slice), the diagonal not being the `n = p` term of the full sum, and
    /// a sum that drops an orbital. Reference: every `r_pn` rebuilt from an
    /// independent AO sweep of the full MO set.
    #[test]
    fn static_cohsex_sums_match_an_independent_rebuild() {
        let pcm = PcmConfig::for_solvent("water")
            .unwrap()
            .with_lebedev_order(26)
            .unwrap();
        let w = water_scf(&pcm);
        let cfg = BsePcm::new(pcm.clone(), 1.776)
            .unwrap()
            .with_state_specific(true);
        let blk = block(&w, &cfg, false);
        let (s_occ, s_vir) = blk.polarisation_self_energy().expect("state-specific");
        let rows = blk.static_cohsex_sums().expect("state-specific");
        let resp = PcmConfig {
            epsilon: 1.776,
            ..pcm
        };
        let tess = ferric_pcm::build_cavity(&w.mol, &resp.cavity_config()).unwrap();
        let ctx = PcmContext::from_tesserae(tess, &resp).unwrap();
        let q = ctx.response_matrix().unwrap();
        let nmo = w.nocc + w.nvir;
        let mut n_occ_rows = 0;
        for row in &rows {
            let p = if row.occupied {
                row.index
            } else {
                w.nocc + row.index
            };
            let cp = w.mos.slice(s![.., p..p + 1]);
            // columns: (p, n) for every MO n.
            let l = tessera_mo_potentials(ctx.probe(), &w.obs, ctx.tesserae(), cp, w.mos.view())
                .unwrap();
            let r: Vec<f64> = (0..nmo)
                .map(|n| l.column(n).dot(&q.dot(&l.column(n))))
                .collect();
            let sum_occ: f64 = r[..w.nocc].iter().sum();
            let sum_all: f64 = r.iter().sum();
            assert!(
                (row.psex + sum_occ).abs() < 1e-12,
                "PSEX {:e} vs {:e}",
                row.psex,
                -sum_occ
            );
            assert!(
                (row.pcoh - 0.5 * sum_all).abs() < 1e-12,
                "PCOH {:e} vs {:e}",
                row.pcoh,
                0.5 * sum_all
            );
            let want_diag = if row.occupied {
                s_occ[row.index]
            } else {
                s_vir[row.index]
            };
            assert!(
                (row.diagonal - want_diag).abs() < 1e-12,
                "diagonal {:e} vs polarisation self-energy {:e}",
                row.diagonal,
                want_diag
            );
            assert!(sum_all < 0.0, "every r_pn is negative: {sum_all:e}");
            n_occ_rows += usize::from(row.occupied);
        }
        assert_eq!(n_occ_rows, w.nocc.min(FRONTIER));
        assert_eq!(rows.len(), w.nocc.min(FRONTIER) + w.nvir.min(FRONTIER));
    }

    /// Catches: the full self-energy reading the wrong pair block for a
    /// virtual or occupied orbital (`Sigma_p = (sum_a r_pa - sum_i r_pi) / 2`
    /// for EVERY orbital of the window), and the full mode not being the
    /// diagonal one plus the `n != p` terms. Reference: every `r_pn` rebuilt
    /// from an independent AO sweep.
    #[test]
    fn full_self_energy_is_the_complete_cohsex_sum_for_every_orbital() {
        let pcm = PcmConfig::for_solvent("water")
            .unwrap()
            .with_lebedev_order(26)
            .unwrap();
        let w = water_scf(&pcm);
        let diag_cfg = BsePcm::new(pcm.clone(), 1.776)
            .unwrap()
            .with_state_specific(true);
        let full_cfg = diag_cfg.clone().with_full_self_energy(true);
        let (d_occ, d_vir) = block(&w, &diag_cfg, false)
            .polarisation_self_energy()
            .unwrap();
        let blk = block(&w, &full_cfg, false);
        assert!(blk.is_full_self_energy());
        let (f_occ, f_vir) = blk.polarisation_self_energy().unwrap();
        let resp = PcmConfig {
            epsilon: 1.776,
            ..pcm
        };
        let tess = ferric_pcm::build_cavity(&w.mol, &resp.cavity_config()).unwrap();
        let ctx = PcmContext::from_tesserae(tess, &resp).unwrap();
        let q = ctx.response_matrix().unwrap();
        let nmo = w.nocc + w.nvir;
        let mut max_dev = 0.0f64;
        for p in 0..nmo {
            let cp = w.mos.slice(s![.., p..p + 1]);
            let l = tessera_mo_potentials(ctx.probe(), &w.obs, ctx.tesserae(), cp, w.mos.view())
                .unwrap();
            let r: Vec<f64> = (0..nmo)
                .map(|n| l.column(n).dot(&q.dot(&l.column(n))))
                .collect();
            let want = 0.5 * (r[w.nocc..].iter().sum::<f64>() - r[..w.nocc].iter().sum::<f64>());
            let got = if p < w.nocc {
                f_occ[p]
            } else {
                f_vir[p - w.nocc]
            };
            assert!(
                (got - want).abs() < 1e-12,
                "orbital {p}: full {got:e} vs rebuilt {want:e}"
            );
            // the n = p term is the diagonal value.
            let diag = if p < w.nocc {
                d_occ[p]
            } else {
                d_vir[p - w.nocc]
            };
            let diag_from_r = if p < w.nocc { -0.5 * r[p] } else { 0.5 * r[p] };
            assert!((diag - diag_from_r).abs() < 1e-12);
            max_dev = max_dev.max((got - diag).abs());
        }
        assert!(
            max_dev > 1e-4,
            "the full sums must differ from the diagonal ones, max {max_dev:e}"
        );
        // Needs the state-specific planes.
        let bad = BsePcm::new(resp.clone(), 1.776)
            .unwrap()
            .with_full_self_energy(true);
        assert!(bad.validate().is_err());
    }

    /// Catches: the matrix-free direct terms (`direct_a_apply`,
    /// `direct_b_apply`) and the dense ones (`dense_direct`) being different
    /// operators (an index slip in the `(ab|ij)` / `(ib|aj)` pairing, a missing
    /// transpose), a non-symmetric A or B, and a diagonal that does not match.
    /// The Davidson route reads the first group, the dense route the second.
    #[test]
    fn direct_terms_matrix_free_equals_dense() {
        let pcm = PcmConfig::for_solvent("water")
            .unwrap()
            .with_lebedev_order(26)
            .unwrap();
        let w = water_scf(&pcm);
        let cfg = BsePcm::new(pcm, 1.776).unwrap().with_state_specific(true);
        let blk = block(&w, &cfg, true);
        let n = w.nocc * w.nvir;
        let (a, b) = blk.dense_direct().expect("state-specific");
        let b = b.expect("full build has B");
        // Element-wise, so a NaN fails (a `fold(max)` reduction skips it).
        let close = |what: &str, x: &Array2<f64>, y: &Array2<f64>, tol: f64| {
            assert_eq!(x.dim(), y.dim(), "{what}: shape");
            for (u, v) in x.iter().zip(y.iter()) {
                assert!((u - v).abs() < tol, "{what}: {u:e} vs {v:e}");
            }
        };
        close("A symmetric", &a, &a.t().to_owned(), 1e-12);
        close("B symmetric", &b, &b.t().to_owned(), 1e-12);
        let x = pseudo_vec(n, 0.4);
        let col = |v: Array1<f64>| v.insert_axis(ndarray::Axis(1));
        close(
            "A: matrix-free vs dense",
            &col(blk.direct_a_apply(&x)),
            &col(a.dot(&x)),
            1e-12,
        );
        close(
            "B: matrix-free vs dense",
            &col(blk.direct_b_apply(&x)),
            &col(b.dot(&x)),
            1e-12,
        );
        close(
            "diagonal vs dense diagonal",
            &col(blk.direct_a_diagonal()),
            &col(a.diag().to_owned()),
            1e-12,
        );
        // Not a vacuous pass: the terms are there.
        assert!(a.iter().any(|v| v.abs() > 1e-4) && b.iter().any(|v| v.abs() > 1e-4));
    }

    /// Catches: the direct terms summed over the tesserae by a rayon
    /// reduction, whose grouping follows the pool size and the timing.
    #[test]
    fn direct_terms_have_the_same_bits_at_every_pool_size() {
        let pcm = PcmConfig::for_solvent("water")
            .unwrap()
            .with_lebedev_order(110)
            .unwrap();
        let w = water_scf(&pcm);
        let cfg = BsePcm::new(pcm, 1.776).unwrap().with_state_specific(true);
        let blk = block(&w, &cfg, true);
        let x = pseudo_vec(w.nocc * w.nvir, 0.4);
        let bits = |v: Array1<f64>| -> Vec<u64> { v.iter().map(|e| e.to_bits()).collect() };
        // Not vacuous: one running sum over the tesserae has other bits than
        // the blocks, so this input tells one grouping from another.
        let ss = blk.ss.as_ref().unwrap();
        let (no, nv) = (w.nocc, w.nvir);
        let xm = x.view().into_shape_with_order((no, nv)).unwrap();
        let mut running = Array2::<f64>::zeros((no, nv));
        for k in 0..blk.l.nrows() {
            let g = ss.g_oo.row(k).into_shape_with_order((no, no)).unwrap();
            let v = ss.l_vv.row(k).into_shape_with_order((nv, nv)).unwrap();
            running -= &g.dot(&xm).dot(&v);
        }
        let want_a = bits(blk.direct_a_apply(&x));
        let want_b = bits(blk.direct_b_apply(&x));
        assert!(blk.l.nrows() > TESSERA_BLOCKS, "one tessera per block");
        assert_ne!(bits(Array1::from_iter(running)), want_a, "same grouping");
        for threads in [1, 2, 3, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            for _ in 0..10 {
                let (a, b) = pool.install(|| (blk.direct_a_apply(&x), blk.direct_b_apply(&x)));
                assert_eq!(bits(a), want_a, "A at {threads} threads");
                assert_eq!(bits(b), want_b, "B at {threads} threads");
            }
        }
    }

    /// Catches a wrong sign or factor in `Sigma_pol` or in the direct diagonal:
    /// for every `(i, a)` the added diagonal energy, the self-energy shifts
    /// plus the direct diagonal, must equal the polarisation energy of the
    /// difference density, `1/2 V^T Q V` with `V = L_aa - L_ii`, computed from
    /// the tessera potentials of the two orbital densities directly (not from
    /// the diagonal planes the code stores). It must be negative: a neutral
    /// excitation is stabilised by a polarisable medium.
    #[test]
    fn diagonal_energy_is_the_polarisation_energy_of_the_exciton() {
        let pcm = PcmConfig::for_solvent("water")
            .unwrap()
            .with_lebedev_order(26)
            .unwrap();
        let w = water_scf(&pcm);
        let cfg = BsePcm::new(pcm.clone(), 1.776)
            .unwrap()
            .with_state_specific(true);
        let blk = block(&w, &cfg, false);
        let (s_occ, s_vir) = blk.polarisation_self_energy().expect("state-specific");
        let d_dir = blk.direct_a_diagonal();
        let resp = PcmConfig {
            epsilon: 1.776,
            ..pcm
        };
        let tess = ferric_pcm::build_cavity(&w.mol, &resp.cavity_config()).unwrap();
        let ctx = PcmContext::from_tesserae(tess, &resp).unwrap();
        let q = ctx.response_matrix().unwrap();
        let mut checked = 0;
        for i in [0, w.nocc - 1] {
            for a in [0, w.nvir - 1] {
                let c = ndarray::concatenate![
                    ndarray::Axis(1),
                    w.mos.slice(s![.., a + w.nocc..a + w.nocc + 1]),
                    w.mos.slice(s![.., i..i + 1])
                ];
                let l =
                    tessera_mo_potentials(ctx.probe(), &w.obs, ctx.tesserae(), c.view(), c.view())
                        .unwrap();
                // columns: (aa, ai, ia, ii)
                let v = &l.column(0) - &l.column(3);
                let want = 0.5 * v.dot(&q.dot(&v));
                let got = s_vir[a] - s_occ[i] + d_dir[i * w.nvir + a];
                assert!(
                    (got - want).abs() < 1e-12,
                    "(i={i}, a={a}): shifts+direct {got:e} vs 1/2 V^T Q V {want:e}"
                );
                assert!(want < 0.0, "polarisation energy must stabilise: {want:e}");
                checked += 1;
            }
        }
        assert_eq!(checked, 4);
        // Both quasiparticle shifts shrink the gap: occupied up, virtual down.
        assert!(s_occ.iter().all(|&v| v > 0.0), "occupied shifts: {s_occ:?}");
        assert!(s_vir.iter().all(|&v| v < 0.0), "virtual shifts: {s_vir:?}");
    }

    /// Total SCF energy and the HOMO energy of H2O (`charge` 0) or its cation
    /// (`charge` +1, doublet), 6-31G, in `pcm` or in vacuum.
    fn water_energy(pcm: Option<&PcmConfig>, charge: i32) -> (f64, f64, f64) {
        let xyz =
            "3\nH2O\nO 0.0 0.0 0.117790\nH 0.0 0.755453 -0.471161\nH 0.0 -0.755453 -0.471161\n";
        let mol = Molecule::parse_xyz(xyz, charge, if charge == 0 { 1 } else { 2 }).unwrap();
        let bs = basis::bundled("6-31g").unwrap();
        let obs = PreparedBasis::new(&mol, &bs).unwrap();
        let bounds = SchwarzBounds::compute(Operator::coulomb(), &obs).unwrap();
        let mut cfg = RhfConfig::default();
        cfg.pcm = pcm.cloned();
        let ctx = ParallelContext::default();
        let r = if charge == 0 {
            solve_rhf(&ctx, &mol, &obs, Operator::coulomb(), &bounds, &cfg).unwrap()
        } else {
            ferric_scf::solve_uhf(&ctx, &mol, &obs, &bounds, &cfg).unwrap()
        };
        assert!(r.converged, "SCF (charge {charge}) did not converge");
        let (homo, lumo) = if charge == 0 {
            (r.eps_r()[4], r.eps_r()[5])
        } else {
            (0.0, 0.0)
        };
        (r.energy, homo, lumo)
    }

    /// Catches: the polarisation self-energy double counting the reaction
    /// field the solvated SCF orbital energy already contains, or missing a
    /// factor. The frozen-orbital estimate of the solvent shift of the first
    /// ionisation energy, `-(eps_solv - eps_vac) - Sigma_pol` (Koopmans in the
    /// solvated and the gas-phase SCF, plus the equilibrium polarisation of
    /// the hole), and of the electron affinity, `-(eps_solv - eps_vac) -
    /// Sigma_pol`, must agree with the shifts of the Delta-SCF energy
    /// differences, which relax the orbitals and so differ only at second
    /// order. A double count of the self term would be the size of Sigma_pol
    /// itself (several eV); the check bounds the difference to a fraction of
    /// it. The anion is unbound in this basis; the comparison is between two
    /// energies in the same basis, not a physical electron affinity.
    #[test]
    fn polarisation_self_energy_reproduces_the_delta_scf_shifts() {
        let pcm = PcmConfig::for_solvent("water")
            .unwrap()
            .with_lebedev_order(26)
            .unwrap();
        let (e0_v, homo_v, lumo_v) = water_energy(None, 0);
        let (e0_s, homo_s, lumo_s) = water_energy(Some(&pcm), 0);
        let (ep_v, _, _) = water_energy(None, 1);
        let (ep_s, _, _) = water_energy(Some(&pcm), 1);
        let (em_v, _, _) = water_energy(None, -1);
        let (em_s, _, _) = water_energy(Some(&pcm), -1);
        let ip_delta = (ep_s - e0_s) - (ep_v - e0_v);
        let ea_delta = (e0_s - em_s) - (e0_v - em_v);

        let w = water_scf(&pcm);
        let cfg = BsePcm::new(pcm.clone(), pcm.epsilon)
            .unwrap()
            .with_state_specific(true);
        let blk = block(&w, &cfg, false);
        let (s_occ, s_vir) = blk.polarisation_self_energy().expect("state-specific");
        let (sig_h, sig_l) = (s_occ[w.nocc - 1], s_vir[0]);
        // IP = -eps_HOMO^QP and EA = -eps_LUMO^QP, with eps^QP = eps + Sigma.
        let ip_pred = -(homo_s - homo_v) - sig_h;
        let ea_pred = -(lumo_s - lumo_v) - sig_l;
        let ev = 27.211386;
        eprintln!(
            "IP shift (eV): Delta-SCF {:.3}  predicted {:.3}  (Koopmans {:.3}, Sigma {:.3})",
            ip_delta * ev,
            ip_pred * ev,
            -(homo_s - homo_v) * ev,
            sig_h * ev
        );
        eprintln!(
            "EA shift (eV): Delta-SCF {:.3}  predicted {:.3}  (Koopmans {:.3}, Sigma {:.3})",
            ea_delta * ev,
            ea_pred * ev,
            -(lumo_s - lumo_v) * ev,
            sig_l * ev
        );
        assert!(sig_h > 0.0 && sig_l < 0.0);
        assert!(
            (ip_delta - ip_pred).abs() < 0.25 * sig_h,
            "IP: Delta-SCF {ip_delta} vs predicted {ip_pred} (Sigma {sig_h})"
        );
        assert!(
            (ea_delta - ea_pred).abs() < 0.25 * sig_l.abs(),
            "EA: Delta-SCF {ea_delta} vs predicted {ea_pred} (Sigma {sig_l})"
        );
    }

    /// Catches: the conjugate-gradient solve not solving the two linear
    /// systems of the coupled static screening (a wrong operator, or a
    /// preconditioner that changes the answer), and the coupled value not
    /// tending to the additive one when the solute does not respond
    /// (transition energies to infinity). The dense reference solves
    /// `M x = g` by Gaussian elimination on the explicit matrices. The sign
    /// and size of the coupling for a real solute are not constrained here
    /// (the toy kernel is not a Coulomb kernel); the dye run reports them.
    #[test]
    fn coupled_screening_matches_a_dense_solve_and_tends_to_the_additive_value() {
        let pcm = PcmConfig::for_solvent("water")
            .unwrap()
            .with_lebedev_order(26)
            .unwrap();
        let w = water_scf(&pcm);
        let cfg = BsePcm::new(pcm.clone(), 1.776)
            .unwrap()
            .with_state_specific(true);
        let blk = block(&w, &cfg, false);
        let n = w.nocc * w.nvir;
        let naux = 7;
        let b_ov = Array2::from_shape_fn((naux, n), |(q, k)| {
            0.35 * ((q as f64 * 1.7 + k as f64 * 0.61).sin())
        });
        let b_pp = pseudo_vec(naux, 3.0);
        let ss = blk.ss.as_ref().unwrap();
        let l_pp = ss.d_oo.column(w.nocc - 1).to_owned();
        let solve = |m: &Array2<f64>, rhs: &Array1<f64>| -> Array1<f64> {
            let mut a = m.clone();
            let mut x = rhs.clone();
            for c in 0..n {
                let piv = (c..n)
                    .max_by(|&i, &j| a[[i, c]].abs().total_cmp(&a[[j, c]].abs()))
                    .unwrap();
                for k in 0..n {
                    a.swap([c, k], [piv, k]);
                }
                x.swap(c, piv);
                for r in c + 1..n {
                    let f = a[[r, c]] / a[[c, c]];
                    for k in c..n {
                        let t = a[[c, k]];
                        a[[r, k]] -= f * t;
                    }
                    let t = x[c];
                    x[r] -= f * t;
                }
            }
            for c in (0..n).rev() {
                let mut v = x[c];
                for k in c + 1..n {
                    v -= a[[c, k]] * x[k];
                }
                x[c] = v / a[[c, c]];
            }
            x
        };
        let mut ratio_last = 0.0;
        for scale in [0.3, 3.0, 1e6] {
            let delta = Array1::from_shape_fn(n, |k| scale * (0.5 + 0.4 * (k as f64 * 0.3).sin()));
            let (add, coupled) = blk.coupled_wsolv(&b_ov, &delta, &b_pp, &l_pp).unwrap();
            let v = b_ov.t().dot(&b_ov);
            let f_mat = blk.dense();
            let mut m0 = 4.0 * &v;
            for k in 0..n {
                m0[[k, k]] += delta[k];
            }
            let m1 = &m0 + &(4.0 * &f_mat);
            let g = b_ov.t().dot(&b_pp);
            let bb = b_pp.dot(&b_pp);
            let ql = blk.q.dot(&l_pp);
            let f = blk.l.t().dot(&ql);
            let fpp = l_pp.dot(&ql);
            let gt = &g + &f;
            let w0 = bb - 4.0 * g.dot(&solve(&m0, &g));
            let wt = bb + fpp - 4.0 * gt.dot(&solve(&m1, &gt));
            assert!((add - fpp).abs() < 1e-14);
            assert!(
                (coupled - (wt - w0)).abs() < 1e-8 * add.abs(),
                "scale {scale}: CG {coupled} vs dense {}",
                wt - w0
            );
            ratio_last = coupled / add;
        }
        assert!(
            (ratio_last - 1.0).abs() < 1e-5,
            "no solute response must give the additive value: {ratio_last}"
        );
    }

    /// Without the flag nothing but the local-field plane exists.
    #[test]
    fn local_field_only_has_no_state_specific_planes() {
        let pcm = PcmConfig::for_solvent("water")
            .unwrap()
            .with_lebedev_order(26)
            .unwrap();
        let w = water_scf(&pcm);
        let blk = block(&w, &BsePcm::new(pcm, 1.776).unwrap(), false);
        assert!(!blk.is_state_specific());
        assert!(blk.polarisation_self_energy().is_none());
        assert!(blk.dense_direct().is_none());
        let x = pseudo_vec(w.nocc * w.nvir, 1.0);
        assert!(blk.direct_a_apply(&x).iter().all(|&v| v == 0.0));
    }
}
