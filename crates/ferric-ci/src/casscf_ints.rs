//! The two-electron integrals of a two-step CASSCF macro iteration.
//!
//! Each [`crate::casscf::CasScfProblem::evaluate`] needs three things from
//! the AO ERIs, at the current orbitals:
//!
//! * `J[D]` and `K[D]` for the core density `D^c` (inactive Fock `F^I`);
//! * the same for the active density `D^a` (active Fock `F^A`);
//! * `(pu|vw)`, `p` over all MOs, `u, v, w` active.
//!
//! [`CasScfIntegrals::Direct`] builds the first two with
//! ferric-scf's direct J/K builder ([`ferric_scf::rhf::build_jk_with_pool`],
//! Schwarz and density screened, deterministic reduction) and the third with
//! a direct half transform (`direct_paaa`); no `nbas^4` array exists. The
//! peak is the half-transformed block `(mn|vw)`, `nbas^2 n_act^2` doubles.
//!
//! [`CasScfIntegrals::Dense`] keeps the full `nbas^4` AO block
//! ([`ferric_mp2::ao_eri::AoEri`]: in memory, on scratch disk, or recomputed
//! on every read, as `[memory] storage` and the budget decide) and contracts
//! it by parallel GEMVs (`dense_jk`) and quarter-transform GEMMs, one panel of
//! its first index at a time. It is the test oracle for the direct route. The
//! default,
//! [`CasScfIntegrals::Auto`], takes the dense route when its block fits in
//! half of the numeric budget
//! ([`ferric_core::memory::numeric_budget`]) and the direct route otherwise.
//!
//! [`CasScfIntegrals::Ri`] replaces the integrals by their density fit in an
//! auxiliary basis ([`crate::ri`]): the fitted AO tensor `B[P, mn]`
//! (`naux nbas^2` doubles) is built once, in memory or on scratch disk, and
//! every class above is a GEMM on it. It is an approximation of the Hamiltonian, not of its evaluation: the
//! RI route equals the dense route fed the reconstructed block `BᵀB` to
//! rounding, and its energies differ from the exact ones by the fitting error.

use crate::casscf::{dense_jk, dense_jk_multi};
use crate::integrals::{mu_grid, transform_eri_mixed, transform_ppaa_papa};
use crate::ri::{RiTensor, RI_ROW_ALIGN};
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::blas_threads::{opt_in_blas_threads, with_blas_threads};
use ferric_integrals::engine_pool::EnginePool;
use ferric_integrals::operator::Operator;
use ferric_mp2::ao_eri::AoEri;
use ferric_scf::screening::SchwarzBounds;
use ferric_tensors::store::{Residency, StoreWant};
use ndarray::{Array2, ArrayView2};
use rayon::prelude::*;

/// Default Schwarz threshold of the direct route: the
/// [`ferric_scf::rhf::RhfConfig`] default `integral_thresh`.
pub const DEFAULT_INTEGRAL_THRESH: f64 = 1e-12;

/// Schwarz threshold of the direct route when [`CasScfIntegrals::Auto`] takes
/// it: memory picked that route, so its energy must be the dense route's, which
/// skips nothing, to rounding. Measured on full J/K builds (RHF/def2-SVP,
/// against every quartet kept): C6H14 9.0e-12 Ha at 1e-12 and 3.4e-13 here,
/// C12H26 3.3e-11 and 4.6e-13, for 4% and 8% more quartets; CASSCF(6,6) of
/// hexatriene 3.6e-12 and 8.5e-14.
pub const AUTO_INTEGRAL_THRESH: f64 = ferric_scf::options::FINAL_INTEGRAL_THRESH;

/// How a CASSCF problem gets its two-electron integrals.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CasScfIntegrals {
    /// Direct J/K builds and a direct `(pu|vw)` half transform, recomputed
    /// every macro iteration. Shell quartets with Schwarz product
    /// `Q_bra Q_ket` (times `max|D|` in the J/K builds) below `thresh` are
    /// skipped; `thresh = 0` keeps every quartet.
    Direct {
        /// Integral screening threshold.
        thresh: f64,
    },
    /// The dense `nbas^4` AO block, built once; J/K by parallel GEMVs over
    /// it (`dense_jk`). The oracle of the direct route.
    Dense,
    /// [`CasScfIntegrals::Dense`] when its arrays fit in half of the numeric
    /// budget ([`ferric_core::memory::numeric_budget`]), otherwise [`CasScfIntegrals::Direct`] at
    /// [`AUTO_INTEGRAL_THRESH`]. The dense route re-reads one block per
    /// iteration where the direct one recomputes every shell quartet three
    /// times (benzene/cc-pVDZ CAS(6,6): 4.1 s per macro iteration direct,
    /// 0.29 s dense, `book/src/17-multireference/05-casscf.md#casscf-proven-routes`), so the direct
    /// route is
    /// for the bases whose block does not fit.
    Auto,
    /// Density-fitted integrals in the bundled auxiliary basis `aux` (the
    /// registry's primary name, [`crate::ri::resolve_aux_name`]), Coulomb
    /// metric. Never chosen by `Auto`.
    Ri {
        /// Auxiliary basis.
        aux: &'static str,
    },
}

impl Default for CasScfIntegrals {
    fn default() -> Self {
        CasScfIntegrals::Auto
    }
}

impl CasScfIntegrals {
    /// Elements resident for the life of the problem, and the transient peak
    /// of one `(pu|vw)` build with `nmo` output rows (and, on the RI route,
    /// of one core or active J/K build, `nocc` the larger of the two widths),
    /// for the memory plan. The resident part of the dense and RI routes is
    /// the tensor of [`Self::want`]; `w` rows of it are read at a time.
    /// `naux` is read by the RI route only.
    pub(crate) fn plan_elems(
        &self,
        (nbas, nmo, nact, nocc): (usize, usize, usize, usize),
        naux: usize,
        w: usize,
    ) -> (usize, usize) {
        let n2 = nbas.saturating_mul(nbas);
        let a2 = nact.saturating_mul(nact);
        let a3 = a2.saturating_mul(nact);
        match self {
            CasScfIntegrals::Ri { .. } => {
                let paaa = naux
                    .saturating_mul(nact)
                    .saturating_mul(nbas.saturating_add(nmo).saturating_add(nact))
                    .saturating_add(nmo.saturating_mul(a3));
                // H = B X, G = H M, both permuted copies, two alive at once
                // beside H.
                let jk = naux
                    .saturating_mul(nbas)
                    .saturating_mul(nocc)
                    .saturating_mul(3)
                    .saturating_add(n2.saturating_mul(3));
                let build = RiTensor::build_elems(naux, nbas);
                (naux.saturating_mul(n2), paaa.max(jk).max(build))
            }
            CasScfIntegrals::Dense | CasScfIntegrals::Auto => (
                n2.saturating_mul(n2),
                // First two quarter outputs of `transform_eri_mixed` for one
                // panel.
                nact.saturating_mul(w.saturating_mul(n2))
                    .saturating_add(a2.saturating_mul(w.saturating_mul(nbas))),
            ),
            CasScfIntegrals::Direct { .. } => (
                // Schwarz table (nshells^2 <= nbas^2).
                n2,
                // `(mn|vw)` plus the per-pair blocks it is assembled from,
                // then `(m u|vw)` beside it, then the output.
                direct_paaa_peak_elems(nbas, nmo, nact).max(a3),
            ),
        }
    }

    /// Transient peak of one `(pq|vw)`, `(pu|qv)` build
    /// ([`IntegralBackend::ppaa_papa`]) with `ncol` columns in `v, w` (the
    /// occupied orbitals for the AH step) beside its two outputs, `w` rows of
    /// the integral tensor at a time.
    pub(crate) fn hessian_transient_elems(
        &self,
        (nbas, nmo, ncol): (usize, usize, usize),
        naux: usize,
        w: usize,
    ) -> usize {
        let out = nmo.saturating_mul(nmo).saturating_mul(ncol * ncol);
        match self {
            // (P|vw), (P|pu), then (P|pq) beside its right half B C, and the
            // two outputs (`RiTensor::ppaa_papa`).
            CasScfIntegrals::Ri { .. } => naux
                .saturating_mul(
                    ncol.saturating_mul(ncol)
                        .saturating_add(nmo.saturating_mul(ncol))
                        .saturating_add(nmo.saturating_mul(nmo))
                        .saturating_add(nbas.saturating_mul(nmo.max(ncol))),
                )
                .saturating_add(out.saturating_mul(2)),
            CasScfIntegrals::Dense | CasScfIntegrals::Auto => {
                let wn = w.saturating_mul(nbas);
                // The shared first quarter of one panel and the copy (or swapped
                // copy) of its rows, beside the second quarter output of a chain.
                ncol.saturating_mul(wn.saturating_mul(nbas))
                    .saturating_mul(2)
                    .saturating_add(ncol.saturating_mul(nmo).saturating_mul(wn))
                    .saturating_add(out.saturating_mul(2))
            }
            CasScfIntegrals::Direct { .. } => direct_ppaa_papa_peak_elems(nbas, nmo, ncol),
        }
    }

    /// The tensor the route keeps for the whole run, read `w` rows at a time:
    /// the AO block or `B`. `None` on the direct route, which keeps none.
    pub(crate) fn want(&self, nbas: usize, naux: usize, w: usize) -> Option<StoreWant> {
        match self {
            CasScfIntegrals::Ri { .. } => Some(RiTensor::want(naux, nbas, w)),
            CasScfIntegrals::Dense | CasScfIntegrals::Auto => Some(AoEri::want(nbas, w)),
            CasScfIntegrals::Direct { .. } => None,
        }
    }

    /// Rows of that tensor, the multiple its panels are cut at and the narrowest
    /// panel.
    pub(crate) fn row_shape(&self, nbas: usize, naux: usize) -> (usize, usize, usize) {
        match self {
            CasScfIntegrals::Ri { .. } => (naux, RI_ROW_ALIGN, RI_ROW_ALIGN),
            _ => (nbas, mu_grid(nbas).block(), 1),
        }
    }

    /// Strict parse of a config route: `"auto"`, `"direct"` (with `thresh`,
    /// default [`DEFAULT_INTEGRAL_THRESH`]), `"dense"` or `"ri"` (with the
    /// bundled auxiliary basis `aux`, required). Any other spelling, a
    /// threshold given without `"direct"`, an `aux` given without `"ri"` or
    /// an `aux` that is not a bundled set is an error.
    pub fn parse_config_str(
        route: &str,
        thresh: Option<f64>,
        aux: Option<&str>,
    ) -> Result<Self, String> {
        if route != "ri" && aux.is_some() {
            return Err(format!(
                "auxbasis is read by integrals = \"ri\" only, not by {route:?}"
            ));
        }
        let r = match (route, thresh) {
            ("direct", t) => CasScfIntegrals::Direct {
                thresh: t.unwrap_or(DEFAULT_INTEGRAL_THRESH),
            },
            ("dense", None) => CasScfIntegrals::Dense,
            ("auto", None) => CasScfIntegrals::Auto,
            ("ri", None) => match aux {
                Some(a) => CasScfIntegrals::Ri {
                    aux: crate::ri::resolve_aux_name(a)?,
                },
                None => {
                    return Err(
                        "integrals = \"ri\" needs auxbasis (a bundled auxiliary basis, \
                         e.g. \"def2-universal-jkfit\"); there is no default"
                            .to_string(),
                    )
                }
            },
            ("dense" | "auto" | "ri", Some(_)) => {
                return Err(format!(
                    "integral_thresh is read by integrals = \"direct\" only, not by {route:?}"
                ))
            }
            (other, _) => {
                return Err(format!(
                    "integrals must be \"auto\", \"direct\", \"dense\" or \"ri\", got {other:?}"
                ))
            }
        };
        r.validate().map_err(|e| e.to_string())?;
        Ok(r)
    }

    /// `"auto"`, `"direct"`, `"dense"` or `"ri"`.
    pub fn as_str(&self) -> &'static str {
        match self {
            CasScfIntegrals::Direct { .. } => "direct",
            CasScfIntegrals::Dense => "dense",
            CasScfIntegrals::Auto => "auto",
            CasScfIntegrals::Ri { .. } => "ri",
        }
    }

    /// The auxiliary basis of the RI route, `None` on the others.
    pub fn aux(&self) -> Option<&'static str> {
        match self {
            CasScfIntegrals::Ri { aux } => Some(aux),
            _ => None,
        }
    }

    /// The concrete route: `Auto` becomes `Dense` when the dense route's
    /// resident and transient arrays (`plan_elems`) take at most half of
    /// the numeric budget of `explicit`, else `Direct` at
    /// [`AUTO_INTEGRAL_THRESH`]. `live_bytes`, half of which must hold them too (the CI solve
    /// needs the rest), can only turn that choice to `Direct`, and is then
    /// recorded as having done so.
    pub(crate) fn resolve(
        self,
        nbas: usize,
        nmo: usize,
        nact: usize,
        (explicit, live_bytes): (Option<usize>, usize),
    ) -> Self {
        use ferric_core::memory::choices;
        const SITE: &str = "casscf-integrals";
        match self {
            CasScfIntegrals::Auto => {
                let (r, t) = CasScfIntegrals::Dense.plan_elems((nbas, nmo, nact, 0), 0, nbas);
                let bytes = r
                    .saturating_add(t)
                    .saturating_mul(std::mem::size_of::<f64>());
                let budget = ferric_core::memory::resolve_numeric_budget(explicit);
                let direct = CasScfIntegrals::auto_direct();
                if bytes > budget.bytes / 2 {
                    choices::record(SITE, direct.as_str(), budget);
                    return direct;
                }
                if bytes > live_bytes / 2 {
                    let what = format!(
                        "{:.3} GB of dense integrals and as much again for the CI solve",
                        bytes as f64 / 1e9
                    );
                    choices::record_short(SITE, direct.as_str(), budget, &what);
                    return direct;
                }
                choices::record(SITE, CasScfIntegrals::Dense.as_str(), budget);
                CasScfIntegrals::Dense
            }
            other => other,
        }
    }

    /// `Direct` as `Auto` takes it, at [`AUTO_INTEGRAL_THRESH`].
    pub fn auto_direct() -> Self {
        CasScfIntegrals::Direct {
            thresh: AUTO_INTEGRAL_THRESH,
        }
    }

    pub(crate) fn validate(&self) -> Result<(), FerricError> {
        if let CasScfIntegrals::Direct { thresh } = self {
            if !(thresh.is_finite() && *thresh >= 0.0) {
                return Err(FerricError::General(format!(
                    "CASSCF: integral threshold must be a finite number >= 0, got {thresh}"
                )));
            }
        }
        Ok(())
    }
}

/// The integral source of one problem.
pub(crate) enum IntegralBackend {
    Dense(AoEri),
    // Boxed so the enum is the size of the dense variant.
    Direct {
        bounds: Box<SchwarzBounds>,
        pool: Box<EnginePool>,
        thresh: f64,
    },
    Ri(Box<RiTensor>),
}

impl IntegralBackend {
    pub(crate) fn new(
        mol: &Molecule,
        prep: &PreparedBasis,
        route: CasScfIntegrals,
        residency: Residency,
        gc_rotation: Option<ferric_scf::direct_jk::GcRotate>,
        jk_digest: Option<ferric_scf::quartet_scatter::JkDigest>,
        gc_kernel: Option<ferric_scf::direct_jk::GcKernel>,
    ) -> Result<Self, FerricError> {
        route.validate()?;
        match route {
            CasScfIntegrals::Ri { aux } => Ok(IntegralBackend::Ri(Box::new(RiTensor::build_at(
                mol, prep, aux, &residency,
            )?))),
            CasScfIntegrals::Dense | CasScfIntegrals::Auto => Ok(IntegralBackend::Dense(
                AoEri::build(prep, Operator::coulomb(), &residency)?,
            )),
            CasScfIntegrals::Direct { thresh } => {
                let op = Operator::coulomb();
                // The J/K builds follow the config's contraction rotation
                // (`CasScfConfig::gc_rotation`, `direct_jk::gc_rotation`).
                let bounds = SchwarzBounds::compute(op, prep)?;
                bounds.gc.set_request(gc_rotation);
                bounds.digest.set(jk_digest);
                bounds.gc_kernel.set(gc_kernel);
                Ok(IntegralBackend::Direct {
                    bounds: Box::new(bounds),
                    pool: Box::new(EnginePool::new(
                        op,
                        prep,
                        ferric_integrals::engine_pool::eri_precision(),
                    )?),
                    thresh,
                })
            }
        }
    }

    /// `J[D]`, `K[D]` (AO basis), `J_mn = Σ (mn|ls) D_ls`,
    /// `K_mn = Σ (ml|ns) D_ls`, for a symmetric `d`.
    pub(crate) fn jk(
        &self,
        prep: &PreparedBasis,
        d: &Array2<f64>,
    ) -> Result<(Array2<f64>, Array2<f64>), FerricError> {
        match self {
            IntegralBackend::Dense(ao) => dense_jk(&mut ao.panels(prep)?, d),
            IntegralBackend::Ri(ri) => ri.jk(d),
            IntegralBackend::Direct {
                bounds,
                pool,
                thresh,
            } => {
                let n = prep.nbasis();
                let mut j = Array2::<f64>::zeros((n, n));
                let mut k = Array2::<f64>::zeros((n, n));
                ferric_scf::rhf::build_jk_with_pool(
                    &ParallelContext::default(),
                    prep,
                    bounds,
                    *thresh,
                    d,
                    &mut j,
                    &mut k,
                    pool,
                    ferric_scf::reduce::default_band_bytes(),
                )?;
                Ok((j, k))
            }
        }
    }

    /// [`Self::jk`] of `d = x m xᵀ` (`m` symmetric). The RI route contracts
    /// the factors ([`RiTensor::jk_factored`]); the others read `d`.
    pub(crate) fn jk_factored(
        &self,
        prep: &PreparedBasis,
        d: &Array2<f64>,
        x: ArrayView2<'_, f64>,
        m: ArrayView2<'_, f64>,
    ) -> Result<(Array2<f64>, Array2<f64>), FerricError> {
        match self {
            IntegralBackend::Ri(ri) => ri.jk_factored(x, m),
            _ => self.jk(prep, d),
        }
    }

    /// `(pu|vw) = Σ C1[m,p] Ca[n,u] Ca[l,v] Ca[s,w] (mn|ls)`, flat
    /// `[((p n_a + u) n_a + v) n_a + w]`, `p` over the columns of `c1`.
    pub(crate) fn paaa<'c>(
        &self,
        prep: &PreparedBasis,
        c1: ArrayView2<'c, f64>,
        ca: ArrayView2<'c, f64>,
    ) -> Result<Vec<f64>, FerricError> {
        match self {
            // The quarter transforms are four GEMMs outside any parallel
            // region, so they run at the serial-section BLAS thread count.
            IntegralBackend::Dense(ao) => {
                let mut ao = ao.panels(prep)?;
                with_blas_threads(opt_in_blas_threads(), || {
                    transform_eri_mixed(&mut ao, [c1, ca, ca, ca])
                })
            }
            IntegralBackend::Direct {
                bounds,
                pool,
                thresh,
            } => direct_paaa(prep, pool, &bounds.q, *thresh, c1, ca),
            IntegralBackend::Ri(ri) => ri.paaa(c1, ca),
        }
    }

    /// `J[D_i]`, `K[D_i]` (AO basis) for several symmetric densities. The
    /// dense route reads its block once for all of them
    /// ([`crate::casscf::dense_jk_multi`]); the direct route builds each.
    pub(crate) fn jk_multi(
        &self,
        prep: &PreparedBasis,
        ds: &[Array2<f64>],
    ) -> Result<Vec<(Array2<f64>, Array2<f64>)>, FerricError> {
        match self {
            IntegralBackend::Dense(ao) => dense_jk_multi(&mut ao.panels(prep)?, ds),
            IntegralBackend::Direct { .. } | IntegralBackend::Ri(_) => {
                ds.iter().map(|d| self.jk(prep, d)).collect()
            }
        }
    }

    /// `(pq|vw)` flat `[((p n + q) n_a + v) n_a + w]` and `(pu|qv)` flat
    /// `[((p n_a + u) n + q) n_a + v]`, `p, q` over the `n` columns of `c`
    /// and `u, v, w` over those of `ca`.
    pub(crate) fn ppaa_papa<'c>(
        &self,
        prep: &PreparedBasis,
        c: ArrayView2<'c, f64>,
        ca: ArrayView2<'c, f64>,
    ) -> Result<(Vec<f64>, Vec<f64>), FerricError> {
        match self {
            IntegralBackend::Dense(ao) => {
                let mut ao = ao.panels(prep)?;
                with_blas_threads(opt_in_blas_threads(), || {
                    transform_ppaa_papa(&mut ao, c, ca)
                })
            }
            IntegralBackend::Direct {
                bounds,
                pool,
                thresh,
            } => direct_ppaa_papa(prep, pool, &bounds.q, *thresh, c, ca),
            IntegralBackend::Ri(ri) => ri.ppaa_papa(c, ca),
        }
    }
}

/// The ket half of a direct transform: for one bra shell pair `(s1, s2)`,
/// `T[ab, l, w] = Σ_s (ab|ls) Ca[s,w]` over every ket shell pair
/// `(s3 >= s4)` with `q[s1,s2] q[s3,s4] >= thresh` (both ket orders when
/// `s3 != s4`), flat `[(ab nbas + l) na + w]`, `ab = a n2 + b`.
struct KetHalf<'a> {
    prep: &'a PreparedBasis,
    pool: &'a EnginePool,
    q: &'a Array2<f64>,
    thresh: f64,
    /// Canonical shell pairs `(s3 >= s4)`.
    pairs: &'a [(usize, usize)],
    /// `Ca` row-major, `nbas x na`.
    ca_rows: &'a [f64],
    nbas: usize,
    na: usize,
}

impl KetHalf<'_> {
    fn transform(&self, s1: usize, s2: usize) -> Vec<f64> {
        let (nbas, na, ca_rows) = (self.nbas, self.na, self.ca_rows);
        let dims = self.prep.shell_dims();
        let offs = self.prep.shell_offsets();
        let n12 = dims[s1] * dims[s2];
        let mut t = vec![0.0f64; n12 * nbas * na];
        let q12 = self.q[(s1, s2)];
        self.pool.with(|eng| {
            for &(s3, s4) in self.pairs {
                if q12 * self.q[(s3, s4)] < self.thresh {
                    continue;
                }
                let Some(blk) = eng.compute_quartet(self.prep, s1, s2, s3, s4) else {
                    continue;
                };
                let (n3, n4) = (dims[s3], dims[s4]);
                let (o3, o4) = (offs[s3], offs[s4]);
                for ab in 0..n12 {
                    let tab = &mut t[ab * nbas * na..(ab + 1) * nbas * na];
                    for c in 0..n3 {
                        let la = o3 + c;
                        for d in 0..n4 {
                            let sg = o4 + d;
                            let v = blk[(ab * n3 + c) * n4 + d];
                            if v == 0.0 {
                                continue;
                            }
                            let cs = &ca_rows[sg * na..(sg + 1) * na];
                            let tl = &mut tab[la * na..(la + 1) * na];
                            for (x, &cw) in tl.iter_mut().zip(cs) {
                                *x += v * cw;
                            }
                            if s3 != s4 {
                                let cl = &ca_rows[la * na..(la + 1) * na];
                                let ts = &mut tab[sg * na..(sg + 1) * na];
                                for (x, &cw) in ts.iter_mut().zip(cl) {
                                    *x += v * cw;
                                }
                            }
                        }
                    }
                }
            }
        });
        t
    }
}

/// Peak elements of [`direct_paaa`] with `nmo` output rows: the per-pair
/// blocks and `(mn|vw)` they are scattered into (each `nbas^2 n_a^2`, the
/// former half of it for the canonical pairs, counted whole), then
/// `(mn|vw)` beside `(m u|vw)` (`nbas n_a^3`), then `(m u|vw)` beside the
/// output (`nmo n_a^3`).
pub(crate) fn direct_paaa_peak_elems(nbas: usize, nmo: usize, nact: usize) -> usize {
    let a2 = nact.saturating_mul(nact);
    let a3 = a2.saturating_mul(nact);
    let x = nbas.saturating_mul(nbas).saturating_mul(a2);
    let y = nbas.saturating_mul(a3);
    let out = nmo.saturating_mul(a3);
    x.saturating_mul(2)
        .max(x.saturating_add(y))
        .max(y.saturating_add(out))
}

/// Direct `(pu|vw)` with `u, v, w` the columns of `ca` and `p` those of `c1`.
///
/// Pass 1, parallel over canonical bra shell pairs `(s1 >= s2)`: every ket
/// shell pair `(s3 >= s4)` with `q[s1,s2] q[s3,s4] >= thresh` is computed
/// (four-fold symmetry: each bra pair owns its row block, so no reduction
/// and the result does not depend on the thread count), and its ket is
/// contracted with `Ca` in two steps,
///
/// ```text
///   T[mn, l, w]  = Σ_s (mn|ls) Ca[s,w]          (both ket orders when s3 != s4)
///   X[mn, v, w]  = Σ_l Ca[l,v] T[mn, l, w]      (one GEMM per bra function pair)
/// ```
///
/// Pass 2: `Y[m, u, vw] = Σ_n Ca[n,u] X[m, n, vw]` (one GEMM per `m`, in
/// parallel) and `(pu|vw) = C1ᵀ Y` (one GEMM).
///
/// Each skipped quartet's integrals are bounded by `q q < thresh`, so every
/// output element moves by at most `thresh` times the product of the four
/// coefficient-column 1-norms per skipped quartet function.
pub(crate) fn direct_paaa(
    prep: &PreparedBasis,
    pool: &EnginePool,
    q: &Array2<f64>,
    thresh: f64,
    c1: ArrayView2<'_, f64>,
    ca: ArrayView2<'_, f64>,
) -> Result<Vec<f64>, FerricError> {
    let nbas = prep.nbasis();
    let na = ca.ncols();
    let np = c1.ncols();
    if ca.nrows() != nbas || c1.nrows() != nbas {
        return Err(FerricError::General(format!(
            "CASSCF direct (pu|vw): coefficient rows {} / {} != nbas {nbas}",
            c1.nrows(),
            ca.nrows()
        )));
    }
    let na2 = na * na;
    if na == 0 || np == 0 {
        return Ok(Vec::new());
    }
    let nsh = prep.nshells();
    let dims = prep.shell_dims();
    let offs = prep.shell_offsets();
    let ca_std = ca.as_standard_layout().into_owned();
    let ca_rows = ca_std
        .as_slice()
        .ok_or_else(|| FerricError::General("CASSCF direct (pu|vw): Ca layout".to_string()))?;
    let pairs: Vec<(usize, usize)> = (0..nsh)
        .flat_map(|s1| (0..=s1).map(move |s2| (s1, s2)))
        .collect();

    // Pass 1: one (n1 n2) x na² block of X per canonical bra pair.
    let ket = KetHalf {
        prep,
        pool,
        q,
        thresh,
        pairs: &pairs,
        ca_rows,
        nbas,
        na,
    };
    let blocks: Vec<Vec<f64>> = pairs
        .par_iter()
        .map(|&(s1, s2)| {
            let n12 = dims[s1] * dims[s2];
            let t = ket.transform(s1, s2);
            // X[ab, v, w] = Σ_l Ca[l, v] T[ab, l, w]: Caᵀ (na x nbas) · T_ab (nbas x na).
            let mut out = vec![0.0f64; n12 * na2];
            for ab in 0..n12 {
                let tab =
                    ArrayView2::from_shape((nbas, na), &t[ab * nbas * na..(ab + 1) * nbas * na])
                        .expect("T block shape is (nbas, na) by construction");
                let xab = ca_std.t().dot(&tab);
                for (dst, src) in out[ab * na2..(ab + 1) * na2].iter_mut().zip(xab.iter()) {
                    *dst = *src;
                }
            }
            out
        })
        .collect();

    // Scatter into X[m, n, vw] and its bra transpose.
    let mut x = vec![0.0f64; nbas * nbas * na2];
    for (&(s1, s2), blk) in pairs.iter().zip(&blocks) {
        let (n1, n2) = (dims[s1], dims[s2]);
        let (o1, o2) = (offs[s1], offs[s2]);
        for a in 0..n1 {
            for b in 0..n2 {
                let src = &blk[(a * n2 + b) * na2..(a * n2 + b + 1) * na2];
                let (m, n) = (o1 + a, o2 + b);
                x[(m * nbas + n) * na2..(m * nbas + n + 1) * na2].copy_from_slice(src);
                x[(n * nbas + m) * na2..(n * nbas + m + 1) * na2].copy_from_slice(src);
            }
        }
    }
    drop(blocks);

    // Pass 2: Y[m, u, vw] = Σ_n Ca[n, u] X[m, n, vw].
    let mut y = vec![0.0f64; nbas * na * na2];
    y.par_chunks_mut(na * na2)
        .zip(x.par_chunks(nbas * na2))
        .for_each(|(ym, xm)| {
            let xm = ArrayView2::from_shape((nbas, na2), xm)
                .expect("X row block shape is (nbas, na²) by construction");
            let prod = ca_std.t().dot(&xm);
            for (dst, src) in ym.iter_mut().zip(prod.iter()) {
                *dst = *src;
            }
        });
    drop(x);
    let ym = ArrayView2::from_shape((nbas, na * na2), &y)
        .map_err(|e| FerricError::General(format!("CASSCF direct (pu|vw) Y shape: {e}")))?;
    let c1t = c1.t().as_standard_layout().into_owned();
    let out = c1t.dot(&ym);
    let out = out.as_standard_layout().into_owned();
    let (v, off) = out.into_raw_vec_and_offset();
    if off.unwrap_or(0) != 0 {
        return Err(FerricError::General(
            "CASSCF direct (pu|vw): unexpected non-zero array offset".to_string(),
        ));
    }
    Ok(v)
}

/// Peak elements of [`direct_ppaa_papa`] with `nmo` output orbitals: the
/// Coulomb and exchange half transforms (`nbas^2 n_a^2` each), then one of
/// them beside its first-index transform (`nmo nbas n_a^2`), then the two
/// outputs (`nmo^2 n_a^2` each).
pub(crate) fn direct_ppaa_papa_peak_elems(nbas: usize, nmo: usize, nact: usize) -> usize {
    let a2 = nact.saturating_mul(nact);
    let x = nbas.saturating_mul(nbas).saturating_mul(a2);
    let half = nmo.saturating_mul(nbas).saturating_mul(a2);
    let out = nmo.saturating_mul(nmo).saturating_mul(a2);
    x.saturating_mul(2)
        .saturating_add(half)
        .max(x.saturating_add(half).saturating_add(out.saturating_mul(2)))
}

/// Direct `(pq|vw)` and `(pu|qv)`, `p, q` over the columns of `c` and
/// `u, v, w` over those of `ca`: flat `[((p n + q) n_a + v) n_a + w]` and
/// `[((p n_a + u) n + q) n_a + v]`, `n = c.ncols()`.
///
/// Parallel over the first bra shell `s1`, every second bra shell `s2`
/// (no bra symmetry, so each task owns the rows `m` of `s1` and the result
/// does not depend on the thread count); per bra pair the ket half
/// `T[ml, n, w] = Σ_s (ml|ns) Ca[s,w]` ([`KetHalf`]) feeds both
///
/// ```text
///   X[m, l, v, w] = Σ_n Ca[n,v] T[ml, n, w]     (Coulomb: (pq|vw) = Σ C_mp C_lq X)
///   Z[m, u, n, w] = Σ_l Ca[l,u] T[ml, n, w]     (exchange: (pu|qv) = Σ C_mp C_nq Z)
/// ```
///
/// The screening bound is that of [`direct_paaa`]. Twice its shell-quartet
/// work, once per macro iteration of the augmented-Hessian optimizer.
pub(crate) fn direct_ppaa_papa(
    prep: &PreparedBasis,
    pool: &EnginePool,
    q: &Array2<f64>,
    thresh: f64,
    c: ArrayView2<'_, f64>,
    ca: ArrayView2<'_, f64>,
) -> Result<(Vec<f64>, Vec<f64>), FerricError> {
    let nbas = prep.nbasis();
    let na = ca.ncols();
    let nmo = c.ncols();
    if ca.nrows() != nbas || c.nrows() != nbas {
        return Err(FerricError::General(format!(
            "CASSCF direct (pq|vw): coefficient rows {} / {} != nbas {nbas}",
            c.nrows(),
            ca.nrows()
        )));
    }
    if na == 0 || nmo == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let na2 = na * na;
    let nsh = prep.nshells();
    let dims = prep.shell_dims();
    let offs = prep.shell_offsets();
    let ca_std = ca.as_standard_layout().into_owned();
    let ca_rows = ca_std
        .as_slice()
        .ok_or_else(|| FerricError::General("CASSCF direct (pq|vw): Ca layout".to_string()))?;
    let pairs: Vec<(usize, usize)> = (0..nsh)
        .flat_map(|s1| (0..=s1).map(move |s2| (s1, s2)))
        .collect();
    let ket = KetHalf {
        prep,
        pool,
        q,
        thresh,
        pairs: &pairs,
        ca_rows,
        nbas,
        na,
    };
    let row = nbas * na2;
    // Per s1: X rows [a, l, vw] and Z rows [a, u, n w], a over the functions of s1.
    let rows: Vec<(Vec<f64>, Vec<f64>)> = (0..nsh)
        .into_par_iter()
        .map(|s1| {
            let n1 = dims[s1];
            let mut x = vec![0.0f64; n1 * row];
            let mut z = vec![0.0f64; n1 * row];
            for s2 in 0..nsh {
                let n2 = dims[s2];
                let o2 = offs[s2];
                let t = ket.transform(s1, s2);
                let ca2 = ca_std.slice(ndarray::s![o2..o2 + n2, ..]);
                for a in 0..n1 {
                    for b in 0..n2 {
                        let ab = a * n2 + b;
                        let tab = ArrayView2::from_shape(
                            (nbas, na),
                            &t[ab * nbas * na..(ab + 1) * nbas * na],
                        )
                        .expect("T block shape is (nbas, na) by construction");
                        let xab = ca_std.t().dot(&tab);
                        let l = o2 + b;
                        let dst = &mut x[a * row + l * na2..a * row + (l + 1) * na2];
                        for (d, s) in dst.iter_mut().zip(xab.iter()) {
                            *d = *s;
                        }
                    }
                    // Z[a, u, (n w)] += Σ_b Ca[o2 + b, u] T[(a b), (n w)].
                    let ta = ArrayView2::from_shape(
                        (n2, nbas * na),
                        &t[a * n2 * nbas * na..(a + 1) * n2 * nbas * na],
                    )
                    .expect("T rows of one bra function are (n2, nbas na) by construction");
                    let za = ca2.t().dot(&ta);
                    for (d, s) in z[a * row..(a + 1) * row].iter_mut().zip(za.iter()) {
                        *d += *s;
                    }
                }
            }
            (x, z)
        })
        .collect();
    let mut x = Vec::with_capacity(nbas * row);
    let mut z = Vec::with_capacity(nbas * row);
    for (xr, zr) in rows {
        x.extend_from_slice(&xr);
        z.extend_from_slice(&zr);
    }
    let ppaa = two_index_transform(&x, nbas, c, 1, na2)?;
    drop(x);
    let papa = two_index_transform(&z, nbas, c, na, na)?;
    Ok((ppaa, papa))
}

/// `out[p, i, q, j] = Σ_{m,n} C[m,p] C[n,q] y[m, i, n, j]` for a flat
/// `y[m, i, n, j]` with `i < ni`, `j < nj`, `m, n < nbas`: one GEMM over `m`,
/// then one GEMM over `n` per `(p, i)` in parallel.
fn two_index_transform(
    y: &[f64],
    nbas: usize,
    c: ArrayView2<'_, f64>,
    ni: usize,
    nj: usize,
) -> Result<Vec<f64>, FerricError> {
    let nmo = c.ncols();
    let ym = ArrayView2::from_shape((nbas, ni * nbas * nj), y)
        .map_err(|e| FerricError::General(format!("CASSCF two-index transform shape: {e}")))?;
    let ct = c.t().as_standard_layout().into_owned();
    let first = with_blas_threads(opt_in_blas_threads(), || ct.dot(&ym));
    let first = first.as_standard_layout().into_owned();
    let first = first
        .as_slice()
        .ok_or_else(|| FerricError::General("CASSCF two-index transform layout".to_string()))?;
    let blk = nbas * nj;
    let mut out = vec![0.0f64; nmo * ni * nmo * nj];
    out.par_chunks_mut(nmo * nj)
        .zip(first.par_chunks(blk))
        .for_each(|(o, f)| {
            let fm = ArrayView2::from_shape((nbas, nj), f)
                .expect("one (p, i) slab is (nbas, nj) by construction");
            let r = ct.dot(&fm);
            for (d, s) in o.iter_mut().zip(r.iter()) {
                *d = *s;
            }
        });
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `Auto` takes the route of the numeric budget at two live readings, of
    /// which only the larger holds twice the dense arrays; live memory that
    /// cannot hold them turns a dense choice to direct.
    #[test]
    fn the_automatic_route_does_not_follow_free_memory() {
        let (nbas, nmo, nact) = (60, 60, 6);
        let (r, t) = CasScfIntegrals::Dense.plan_elems((nbas, nmo, nact, 0), 0, nbas);
        let need = (r + t) * std::mem::size_of::<f64>();
        let at = |set: usize, live: usize| {
            CasScfIntegrals::Auto.resolve(nbas, nmo, nact, (Some(set), live))
        };
        let (dense, direct) = (CasScfIntegrals::Dense, CasScfIntegrals::auto_direct());
        // Too small a budget stays direct however much is free: the old rule
        // read `live` and went dense at the second reading.
        let small = 2 * need - 2;
        for live in [small, 100 * need] {
            assert_eq!(at(small, live), direct, "{live}");
        }
        for live in [2 * need, 100 * need] {
            assert_eq!(at(2 * need, live), dense, "{live}");
        }
        assert_eq!(at(100 * need, small), direct);
    }
}
