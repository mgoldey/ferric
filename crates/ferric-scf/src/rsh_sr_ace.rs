//! Short-range (erfc) exchange of a range-separated hybrid by adaptively
//! compressed exchange (ACE, Lin, JCTC 12, 2242 (2016)) between exact LinK
//! builds (`rsh_sr_ace`).
//!
//! The route sits on `rsh_sr_exchange = "link"`, where every iteration builds
//! the short-range exchange exactly. With `rsh_sr_ace = k` an exact build
//! happens once every `k` Fock builds, and in between the Fock matrix uses a
//! frozen low-rank operator compressed from the last exact one.
//!
//! # Compression
//!
//! An exact `K = K_sr(D_n)` is built at `D_n = 2 C Cᵀ` (`C` the occupied
//! orbitals, `Cᵀ S C = 1`). With `W = K C` and `M = Cᵀ W` (positive
//! semidefinite in ferric's convention, where the minus sign sits in `F`):
//!
//! ```text
//!   K_ACE = W M⁻¹ Wᵀ = ξ ξᵀ,     ξ = W V Λ^(-1/2)     (M = V Λ Vᵀ),
//! ```
//!
//! so `K_ACE C = K C` exactly, `K_ACE` is symmetric of rank at most `nocc`,
//! and `K − K_ACE` is a Schur complement, hence positive semidefinite. Only
//! `ξ` (`n × nocc`) is stored. `M` is inverted through its eigendecomposition,
//! dropping eigenvalues at or below `RANK_TOL` times the largest, so a
//! screened `K` that is slightly indefinite on a null direction cannot make
//! the factorization fail. At the very first build the density is a guess
//! (not idempotent) and `C` is the `nocc` natural orbitals of `D`.
//!
//! # Schedule
//!
//! The first build is exact. A build is then frozen until `k` builds
//! (counting the exact one) have used the same operator, and the next one is
//! exact. Every exact build refreshes the operator, and the SCF restarts DIIS
//! there, since Fock matrices from different operators are not
//! interchangeable in one subspace (MEASURED in the prototype: kept across
//! refreshes they stall the extrapolation and cost 7 to 25 exact builds).
//!
//! # Verification and the energy
//!
//! The frozen operator is not the exact one away from `D_n`, so a converged
//! gate on a frozen build is not trusted: the next build is exact at the
//! current density (every frozen and anchored operator together, the protocol
//! of `crate::rsh_lr`'s verification), the SCF takes one step from that
//! exact Fock matrix, and a gate passed from the build after it stands
//! (`SrAce::note_gate`). A failed gate there is counted and ends that
//! verification: the SCF iterates on, and its next pass asks for a new exact
//! build. After `MAX_FAILED_VERIFICATIONS` failures every remaining
//! build is exact, so the fixed point is the exact-short-range SCF in every
//! case.
//!
//! The Fock matrix of a frozen build carries `K_ACE`, whose trace energy
//! `−¼ c tr(D K_ACE)` is not the exact energy away from `D_n`. The reported
//! energy of a frozen build is instead the first-order model
//!
//! ```text
//!   E_K(D) = −¼ c [ tr(D_n K(D_n)) + 2 tr((D − D_n) K_ACE) ],
//! ```
//!
//! exact at `D_n` and with the exact first-order term (`K_ACE` equals `K` on
//! the occupied columns), omitting only the second-order term. The SCF adds
//! the difference from its trace formula (`SrAce::energy_correction`). The
//! energy of every exact build, the verifying one included, is exact; a
//! converged SCF may stop on a frozen build after the verification, so its
//! reported energy is this model, with an error second order in `D − D_n`.
//!
//! The J build of a frozen iteration is the route's own (RI-J or DirectJ):
//! on this route K is a separate pass from J, so there is nothing to split
//! off, and a J-only integral pass would replace `DirectJ` where that is used.
//! TODO(j-only-pass): switch the DirectJ call to the J-only pass when
//! `feat/j-only-pass` lands.
//!
//! ACE is not offered for the long-range band: compressing `K_erf` needed 9
//! builds against the 2 of the anchored route (prototype), so the long-range
//! band stays on `rsh_lr_exchange` / `rsh_lr_anchor`.

use ndarray::Array2;

use ferric_core::linalg::{eigh_dc, par_gemm, Uplo};
use ferric_core::FerricError;

use crate::fock_assembly::{exact_sr_k, ExactSr};

/// Smallest `rsh_sr_ace`: a refresh interval of 1 is an exact build every
/// iteration, which is `rsh_sr_ace` unset.
pub const MIN_REFRESH: usize = 2;

/// Failed verifications after which every remaining build is exact.
pub const MAX_FAILED_VERIFICATIONS: usize = 3;

/// Eigenvalues of `M` at or below this fraction of the largest are dropped
/// from its inverse.
pub const RANK_TOL: f64 = 1e-12;

/// Validate `rsh_sr_ace = k` (the refresh interval, in Fock builds per exact
/// build).
pub fn check_refresh(k: usize) -> Result<usize, FerricError> {
    if k < MIN_REFRESH {
        return Err(FerricError::General(format!(
            "rsh_sr_ace = {k}: the refresh interval counts Fock builds per exact build \
             and must be at least {MIN_REFRESH} (leave it unset for an exact build every \
             iteration)"
        )));
    }
    Ok(k)
}

/// `ξ` of the compression `K_ACE = ξ ξᵀ` of the exact `k` onto the orbitals
/// `c` (module doc). `n × r` with `r <= c.ncols()`.
pub(crate) fn compress(k: &Array2<f64>, c: &Array2<f64>) -> Result<Array2<f64>, FerricError> {
    let n = k.nrows();
    let mut w = Array2::<f64>::zeros((n, c.ncols()));
    par_gemm(1.0, &k.view(), &c.view(), 0.0, &mut w);
    let mut m = c.t().dot(&w);
    let mt = m.t().to_owned();
    m = (m + mt) * 0.5;
    let (lam, v) = eigh_dc(&m, Uplo::Upper)?;
    let top = lam.iter().cloned().fold(0.0_f64, f64::max);
    let keep: Vec<usize> = (0..lam.len())
        .filter(|&i| lam[i] > RANK_TOL * top && lam[i] > 0.0)
        .collect();
    let mut vs = Array2::<f64>::zeros((v.nrows(), keep.len()));
    for (j, &i) in keep.iter().enumerate() {
        let s = 1.0 / lam[i].sqrt();
        vs.column_mut(j).assign(&(&v.column(i) * s));
    }
    Ok(w.dot(&vs))
}

/// The `nocc` natural orbitals of the (not necessarily idempotent) guess
/// density `d`: the top eigenvectors of `Xᵀ S D S X` mapped back by `X`, with
/// `X` the canonical orthogonalizer (`Xᵀ S X = 1`).
pub(crate) fn natural_orbitals(
    d: &Array2<f64>,
    s: &Array2<f64>,
    x: &Array2<f64>,
    nocc: usize,
) -> Result<Array2<f64>, FerricError> {
    let sx = s.dot(x);
    let a = sx.t().dot(d).dot(&sx);
    let at = a.t().to_owned();
    let a = (a + at) * 0.5;
    let (_, u) = eigh_dc(&a, Uplo::Upper)?;
    let m = u.ncols();
    let r = nocc.min(m);
    let top = u.slice(ndarray::s![.., m - r..]).to_owned();
    Ok(x.dot(&top))
}

/// What a build needs besides the density.
pub(crate) struct SrOrbitals<'r> {
    /// Occupied orbitals of `d` (`d = 2 c c^T`) when the SCF has them.
    pub c_occ: Option<&'r Array2<f64>>,
    pub nocc: usize,
    pub s: &'r Array2<f64>,
    /// The canonical orthogonalizer.
    pub x: &'r Array2<f64>,
}

/// The frozen operator and the scalar of its energy model.
struct Frozen {
    xi: Array2<f64>,
    /// `tr(D_n K(D_n)) − 2 tr(D_n K_ACE)`: with `tr(D K_ACE)` it gives the
    /// correction of module doc.
    anchor_term: f64,
}

/// The SR ACE schedule's state between Fock builds.
pub(crate) struct SrAce {
    refresh: usize,
    frozen: Option<Frozen>,
    /// Builds that have used the current operator, the exact one included.
    in_cycle: usize,
    /// The next build is exact at the current density (a verification).
    pending_exact: bool,
    /// Builds since a verification's exact build (`None`: none in flight);
    /// a converged gate stands from 1 on (`SrAce::note_gate`).
    verify: Option<usize>,
    failed_verifications: usize,
    /// After `MAX_FAILED_VERIFICATIONS` failures: exact every build.
    exact_only: bool,
    /// Set on the switch to `exact_only`: the next (exact) build restarts DIIS
    /// once, after which exact-only builds keep their history.
    exact_only_reset: bool,
    /// The last build refreshed the operator: the caller restarts DIIS.
    diis_reset: bool,
    /// `tr(D K_ACE)` plus the anchor term, for the last build.
    e_corr: f64,
    exact_builds: usize,
    frozen_builds: usize,
}

impl SrAce {
    pub(crate) fn new(refresh: usize) -> Self {
        Self {
            refresh,
            frozen: None,
            in_cycle: 0,
            pending_exact: false,
            verify: None,
            failed_verifications: 0,
            exact_only: false,
            exact_only_reset: false,
            diis_reset: false,
            e_corr: 0.0,
            exact_builds: 0,
            frozen_builds: 0,
        }
    }

    /// `K_sr(D)` for this iteration, and the exact build's shell quartets: an
    /// exact LinK build that also refreshes the frozen operator, or the
    /// frozen operator itself.
    pub(crate) fn build(
        &mut self,
        sr: &ExactSr<'_>,
        orb: &SrOrbitals<'_>,
        d: &Array2<f64>,
    ) -> Result<(Array2<f64>, usize), FerricError> {
        let verifying = self.pending_exact;
        self.verify = if verifying {
            Some(0)
        } else {
            self.verify.map(|k| k + 1)
        };
        let exact = self.exact_only
            || self.pending_exact
            || self.frozen.is_none()
            || self.in_cycle >= self.refresh;
        if !exact {
            let xi = &self.frozen.as_ref().expect("frozen operator").xi;
            let a = self.frozen.as_ref().expect("frozen operator").anchor_term;
            let mut kf = Array2::<f64>::zeros(d.raw_dim());
            if xi.ncols() > 0 {
                par_gemm(1.0, &xi.view(), &xi.t(), 0.0, &mut kf);
            }
            self.e_corr = a + (d * &kf).sum();
            self.in_cycle += 1;
            self.frozen_builds += 1;
            return Ok((kf, 0));
        }
        let (k, q) = exact_sr_k(sr, d)?;
        self.exact_builds += 1;
        self.pending_exact = false;
        self.e_corr = 0.0;
        // Every build is exact once `exact_only`: one operator, so DIIS keeps
        // its history after the restart at the switch.
        self.diis_reset = !self.exact_only || std::mem::take(&mut self.exact_only_reset);
        self.in_cycle = 1;
        if self.exact_only {
            return Ok((k, q));
        }
        let owned;
        let c = match orb.c_occ {
            Some(c) if c.nrows() == d.nrows() && c.ncols() == orb.nocc => c,
            _ => {
                owned = natural_orbitals(d, orb.s, orb.x, orb.nocc)?;
                &owned
            }
        };
        let xi = compress(&k, c)?;
        let tr_k = (d * &k).sum();
        let tr_f = if xi.ncols() > 0 {
            (d.dot(&xi) * &xi).sum()
        } else {
            0.0
        };
        self.frozen = Some(Frozen {
            xi,
            anchor_term: tr_k - 2.0 * tr_f,
        });
        Ok((k, q))
    }

    /// The last build's correction to the SCF's trace energy, in units of
    /// `−¼ c_sr` (the caller scales it): 0 after an exact build.
    pub(crate) fn energy_correction(&self) -> f64 {
        self.e_corr
    }

    /// The SCF's gate passed (`passed`) or not on this iteration's Fock
    /// matrix; returns whether a pass stands. A pass with no verification in
    /// flight asks for the next build to be exact and iterates; the gate on
    /// that exact build iterates whatever it says (one step first); from the
    /// build after it a pass stands. A failed gate there is counted and ends
    /// the verification, so the next pass asks for a new exact build (a
    /// frozen operator is never trusted on an earlier check). After
    /// `MAX_FAILED_VERIFICATIONS` failures every build is exact and every
    /// pass stands.
    pub(crate) fn note_gate(&mut self, passed: bool) -> bool {
        if self.exact_only {
            return passed;
        }
        match self.verify {
            Some(k) if k >= 1 => {
                if !passed {
                    self.verify = None;
                    self.failed_verifications += 1;
                    if self.failed_verifications >= MAX_FAILED_VERIFICATIONS {
                        self.exact_only = true;
                        self.exact_only_reset = true;
                    }
                }
                passed
            }
            Some(_) => false,
            None => {
                self.pending_exact |= passed;
                false
            }
        }
    }

    /// Asks for the next build to be exact at the current density (the
    /// long-range anchor started a verification on this gate).
    pub(crate) fn request_exact(&mut self) {
        if !self.exact_only {
            self.pending_exact = true;
        }
    }

    /// Test hooks: a schedule mid-verification, and whether it asks for an
    /// exact build.
    #[cfg(test)]
    pub(crate) fn verifying(mut self, k: usize) -> Self {
        self.verify = Some(k);
        self
    }

    #[cfg(test)]
    pub(crate) fn wants_exact(&self) -> bool {
        self.pending_exact
    }

    /// Whether the last build refreshed the operator (DIIS restarts); clears
    /// it.
    pub(crate) fn take_diis_reset(&mut self) -> bool {
        std::mem::take(&mut self.diis_reset)
    }

    /// `(exact, frozen)` builds so far.
    pub(crate) fn counts(&self) -> (usize, usize) {
        (self.exact_builds, self.frozen_builds)
    }

    pub(crate) fn refresh(&self) -> usize {
        self.refresh
    }

    pub(crate) fn failed_verifications(&self) -> usize {
        self.failed_verifications
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A deterministic symmetric positive semidefinite `K` of rank `rank`
    /// and an `S`-orthonormal `C` (here `S = 1`) with `nocc` columns.
    fn psd_and_orbitals(n: usize, rank: usize, nocc: usize) -> (Array2<f64>, Array2<f64>) {
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        let g = Array2::from_shape_fn((n, rank), |_| next());
        let k = g.dot(&g.t());
        let q = Array2::from_shape_fn((n, n), |_| next());
        let (_, u) = eigh_dc(&(&q + &q.t()), Uplo::Upper).unwrap();
        let c = u.slice(ndarray::s![.., ..nocc]).to_owned();
        (k, c)
    }

    #[test]
    fn compression_reproduces_k_on_the_occupied_columns() {
        let (k, c) = psd_and_orbitals(12, 12, 4);
        let xi = compress(&k, &c).unwrap();
        let kf = xi.dot(&xi.t());
        let err = (&kf.dot(&c) - &k.dot(&c))
            .iter()
            .fold(0.0_f64, |m, x| m.max(x.abs()));
        assert!(err < 1e-12, "K_ACE C != K C: {err}");
        assert_eq!(xi.ncols(), 4);
    }

    #[test]
    fn compression_is_symmetric_and_a_lower_bound_of_k() {
        let (k, c) = psd_and_orbitals(10, 10, 3);
        let xi = compress(&k, &c).unwrap();
        let kf = xi.dot(&xi.t());
        let asym = (&kf - &kf.t()).iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        assert!(asym < 1e-13, "{asym}");
        let (lam, _) = eigh_dc(&(&k - &kf), Uplo::Upper).unwrap();
        assert!(lam[0] > -1e-12, "K - K_ACE is not PSD: {}", lam[0]);
    }

    #[test]
    fn a_null_direction_of_a_rank_deficient_k_is_dropped_not_fatal() {
        // Rank 2 K with 4 compression orbitals: M is singular.
        let (k, c) = psd_and_orbitals(9, 2, 4);
        let xi = compress(&k, &c).unwrap();
        assert!(xi.ncols() <= 2, "rank {}", xi.ncols());
        let kf = xi.dot(&xi.t());
        let err = (&kf.dot(&c) - &k.dot(&c))
            .iter()
            .fold(0.0_f64, |m, x| m.max(x.abs()));
        assert!(err < 1e-10, "{err}");
    }

    #[test]
    fn natural_orbitals_of_an_idempotent_density_span_its_occupied_space() {
        let (_, c) = psd_and_orbitals(8, 8, 3);
        let d = 2.0 * c.dot(&c.t());
        let s = Array2::<f64>::eye(8);
        let x = Array2::<f64>::eye(8);
        let nat = natural_orbitals(&d, &s, &x, 3).unwrap();
        let back = 2.0 * nat.dot(&nat.t());
        let err = (&back - &d).iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        assert!(err < 1e-12, "{err}");
    }

    #[test]
    fn refresh_interval_is_validated() {
        assert!(check_refresh(3).is_ok());
        assert!(check_refresh(2).is_ok());
        for bad in [0, 1] {
            let e = check_refresh(bad).unwrap_err().to_string();
            assert!(e.contains("rsh_sr_ace"), "{e}");
        }
    }

    #[test]
    fn failed_verifications_end_in_exact_only() {
        let mut a = SrAce::new(3);
        // A pass on an unverified build asks for the exact build and iterates.
        assert!(!a.note_gate(true));
        assert!(a.pending_exact);
        // One step after the exact build, a pass stands; failures count.
        a.verify = Some(1);
        assert!(a.note_gate(true));
        for i in 0..MAX_FAILED_VERIFICATIONS {
            // A failed check ends the verification: a pass after it does not
            // stand on the old check, it asks for a new exact build.
            a.verify = Some(1);
            assert!(!a.note_gate(false));
            assert_eq!(a.verify, None);
            if i + 1 < MAX_FAILED_VERIFICATIONS {
                assert!(!a.note_gate(true));
                assert!(a.pending_exact);
                a.pending_exact = false;
            }
        }
        assert!(a.exact_only);
        assert_eq!(a.failed_verifications(), MAX_FAILED_VERIFICATIONS);
        assert!(a.note_gate(true), "exact-only: every pass stands");
    }

    #[test]
    fn exact_only_restarts_diis_once() {
        let mut a = SrAce::new(3);
        a.exact_only = true;
        a.exact_only_reset = true;
        // `build` sets the flag the same way without needing integrals.
        for want in [true, false, false] {
            a.diis_reset = !a.exact_only || std::mem::take(&mut a.exact_only_reset);
            assert_eq!(a.take_diis_reset(), want);
        }
        a.request_exact();
        assert!(!a.pending_exact, "exact-only builds are already exact");
    }
}
