//! QQR-style distance-aware screening bounds for 3-index integrals (P|μν).
//!
//! Refines the 3-index Schwarz bound  `|(P|μν)| ≤ Q3[P] · Q(μ,ν)`  with a
//! distance/extent envelope. The bound is
//!
//! ```text
//!   |(P|μν)|  ≤  Q3[P] · Q(μ,ν) · min(1, (ext_aux[P] + ext_obs(μν)) / R_eff)
//! ```
//!
//! where `R_eff = max(0, R − ext_aux[P] − ext_obs(μν))` is the EDGE-TO-EDGE
//! distance between the aux blob P and the obs-pair blob μν, and R is the
//! distance between their charge centers.
//!
//! ## Why this form (and why the earlier forms were INVALID)
//!
//! `(P|μν)` is the Coulomb interaction of two Gaussian charge clouds. The
//! leading multipole term decays as 1/R, so the distance factor must scale as
//! 1/R_eff — NOT `ext·ext/R` (which under-states the cloud charges and
//! collapses far too fast, ratio 14.8) nor `ext·ext/R²` (wrong power, 1/R² is
//! the FIELD not the potential). The factor is clamped to 1 (the Schwarz
//! bound) for overlapping/penetrating clouds, where the multipole expansion is
//! invalid; with the 1.10 safety multiplier it stays at 1 out to
//! R = 2.10·ext_sum and decays continuously as 1/R_eff beyond. Validated against the true dense integral on water +
//! alkane_6: worst |true|/bound = 0.9999 ≤ 1 (see `tests` + `examples/`).
//!
//! ## erfc attenuation is carried by the Schwarz factors, not a distance factor
//!
//! For an `ErfcCoulomb` operator the per-operator Schwarz self-integrals
//! `Q3[P]` and `Q(μ,ν)` are computed with the erfc kernel and are therefore
//! already smaller than their Coulomb counterparts — that is where the
//! attenuation enters. The Coulomb `ext_sum/R_eff` envelope is already nearly
//! tight (ratio 0.9999), leaving NO headroom to multiply in a separate
//! `erfc(ω̃·R)` long-range factor: doing so over-suppresses real long-range
//! triples and makes the bound INVALID (measured worst ratio 1.7–5.3). So the
//! same Coulomb envelope is used for both operators; erfc screening benefit
//! comes entirely from the smaller erfc Schwarz factors.

use crate::basis_bridge::PreparedBasis;
use crate::engine::Engine;
use crate::operator::Operator;
use ferric_core::mol::Molecule;
use ferric_core::FerricError;
use ndarray::Array2;

/// Tight integral precision for the Schwarz self-integrals that seed the QQR-3
/// bound. The default screening precision (1e-14) lets libint round a diffuse
/// obs-pair self-integral `(μν|μν)` down to EXACTLY 0 (verified on alkane_6:
/// shells 70,10 give true 8.8e-11 but 0.0 at 1e-14). A zero Schwarz factor
/// would zero the whole bound and silently drop a triple whose true 3-index
/// integral is ~1e-4 — an invalid bound. Computing the seed self-integrals at
/// 1e-30 recovers the true tiny value so the Cauchy–Schwarz product stays a
/// genuine upper bound.
const QQR3_SEED_PREC: f64 = 1e-30;

/// Distance-aware screening for 3-index ERIs.
///
/// Holds per-aux-shell self-Schwarz and pair-center/extent, plus per-obs-pair
/// Schwarz and pair-center/extent. `estimate3(P, s1, s2)` returns the QQR bound.
pub struct QqrBounds3 {
    /// Per-aux-shell Schwarz: Q3[P] = sqrt(max_a |(P_a|P_a)|).
    q3: Vec<f64>,
    /// Aux-shell self-pair extents:  ext_aux[P] = 1/sqrt(2·α_min(P)).
    aux_extents: Vec<f64>,
    /// Aux-shell centers (= atom centers of the aux shell).
    aux_centers: Vec<[f64; 3]>,
    /// Aux-shell minimum (most diffuse) primitive exponent α_P. Used to form
    /// the effective erfc range parameter ω̃ (the finite blob width softens the
    /// attenuation, so the valid envelope uses ω̃ < ω, not bare ω).
    aux_min_exp: Vec<f64>,

    /// Obs-pair Schwarz matrix, Q(s1,s2) = sqrt(|(s1,s2|s1,s2)|).
    q_obs: Array2<f64>,
    /// Obs-pair extents and centers, indexed `i*nsh_obs + j`.
    obs_pair_extents: Vec<f64>,
    obs_pair_centers: Vec<[f64; 3]>,
    /// Obs-pair summed min exponents α_i_min + α_j_min, indexed `i*nsh_obs + j`.
    obs_pair_alpha: Vec<f64>,

    op: Operator,
    nsh_obs: usize,
    nsh_aux: usize,
}

impl std::fmt::Debug for QqrBounds3 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QqrBounds3")
            .field("nsh_obs", &self.nsh_obs)
            .field("nsh_aux", &self.nsh_aux)
            .field("op", &self.op)
            .finish_non_exhaustive()
    }
}

impl QqrBounds3 {
    /// Build the QQR-3 bounds for an obs/aux basis pair under operator `op`.
    ///
    /// Every shell datum comes from `obs` and `aux` in their own shell order;
    /// `_mol` is unused and kept only so the current callers compile (drop it
    /// when they next change).
    pub fn new(
        op: Operator,
        _mol: &Molecule,
        obs: &PreparedBasis,
        aux: &PreparedBasis,
    ) -> Result<Self, FerricError> {
        // Seed Schwarz factors at TIGHT precision so diffuse-pair self-integrals
        // do not underflow to exactly 0 (which would zero the bound and drop a
        // real triple — see QQR3_SEED_PREC).
        let q3 = q3_aux_tight(op, aux)?;
        let q_obs = q_obs_tight(op, obs)?;

        // Per-shell minimum exponent and centre for each basis, read from the
        // PreparedBasis in ITS shell order (as ferric_scf::qqr::QqrBounds
        // does), never re-enumerated from `mol` × the element templates: that
        // would pair the wrong shells for a sorted or contraction-rotated basis.
        let (obs_min, obs_origin) = (obs.shell_min_exponents(), obs.shell_centers());
        let (aux_min, aux_origin) = (aux.shell_min_exponents(), aux.shell_centers());
        let nsh_obs = obs.nshells();
        let nsh_aux = aux.nshells();

        // Fail-fast guard on the dense nsh_obs² pair tables below (defect E).
        //
        // These three tables are DENSE over ordered obs shell pairs by design —
        // O(1) indexed lookup by `i * nsh_obs + j` is what makes the screening
        // predicate cheap enough to be worth applying, and sparsifying them
        // would defeat the purpose. That design is deliberate and is NOT changed
        // here. What was missing is any check at all: the three `vec![...]`
        // allocations went straight to the allocator with no reference to the
        // memory budget, so an oversized system walked into a multi-gigabyte
        // allocation and was killed by the OOM killer rather than told why.
        //
        // Per ordered pair: `[f64; 3]` center (24 B) + `f64` extent (8 B) +
        // `f64` alpha (8 B) = 40 B. At nsh_obs = 5000 that is 1.0 GB.
        let pair_bytes = nsh_obs
            .saturating_mul(nsh_obs)
            .saturating_mul(std::mem::size_of::<[f64; 3]>() + 2 * std::mem::size_of::<f64>());
        ferric_core::memory::check_alloc(
            &format!("QQR-3 obs pair tables (nsh_obs={nsh_obs} ordered pairs, dense by design)"),
            pair_bytes,
            ferric_core::memory::resolve_budget_bytes(None),
        )?;

        // Obs pair centers/extents: same definition as 4-center QQR.
        let mut obs_pair_centers = vec![[0.0; 3]; nsh_obs * nsh_obs];
        let mut obs_pair_extents = vec![0.0; nsh_obs * nsh_obs];
        let mut obs_pair_alpha = vec![0.0; nsh_obs * nsh_obs];
        for i in 0..nsh_obs {
            let ai = obs_min[i];
            let ri = obs_origin[i];
            for j in 0..nsh_obs {
                let aj = obs_min[j];
                let rj = obs_origin[j];
                let sum = ai + aj;
                let idx = i * nsh_obs + j;
                obs_pair_centers[idx] = [
                    (ai * ri[0] + aj * rj[0]) / sum,
                    (ai * ri[1] + aj * rj[1]) / sum,
                    (ai * ri[2] + aj * rj[2]) / sum,
                ];
                obs_pair_extents[idx] = 1.0 / sum.sqrt();
                obs_pair_alpha[idx] = sum;
            }
        }

        // Aux self-pair extents/centers (P with itself).
        let mut aux_extents = vec![0.0; nsh_aux];
        let mut aux_centers = vec![[0.0; 3]; nsh_aux];
        let mut aux_min_exp = vec![0.0; nsh_aux];
        for p in 0..nsh_aux {
            let ap = aux_min[p];
            aux_centers[p] = aux_origin[p];
            aux_extents[p] = 1.0 / (2.0 * ap).sqrt();
            aux_min_exp[p] = ap;
        }

        Ok(QqrBounds3 {
            q3,
            aux_extents,
            aux_centers,
            aux_min_exp,
            q_obs,
            obs_pair_extents,
            obs_pair_centers,
            obs_pair_alpha,
            op,
            nsh_obs,
            nsh_aux,
        })
    }

    /// Number of obs-basis shells.
    pub fn nsh_obs(&self) -> usize {
        self.nsh_obs
    }
    /// Number of aux-basis shells.
    pub fn nsh_aux(&self) -> usize {
        self.nsh_aux
    }
    /// Operator this bound was built for.
    pub fn op(&self) -> Operator {
        self.op
    }

    #[doc(hidden)]
    pub fn debug_distance(&self, p: usize, s1: usize, s2: usize) -> f64 {
        let idx = s1 * self.nsh_obs + s2;
        let c = self.obs_pair_centers[idx];
        let a = self.aux_centers[p];
        ((c[0] - a[0]).powi(2) + (c[1] - a[1]).powi(2) + (c[2] - a[2]).powi(2)).sqrt()
    }
    #[doc(hidden)]
    pub fn debug_aux_extent(&self, p: usize) -> f64 {
        self.aux_extents[p]
    }
    #[doc(hidden)]
    pub fn debug_obs_extent(&self, s1: usize, s2: usize) -> f64 {
        self.obs_pair_extents[s1 * self.nsh_obs + s2]
    }
    #[doc(hidden)]
    pub fn debug_omega_tilde(&self, p: usize, s1: usize, s2: usize) -> f64 {
        let a = self.aux_min_exp[p];
        let b = self.obs_pair_alpha[s1 * self.nsh_obs + s2];
        let gamma = a * b / (a + b);
        let w2 = self.op.omega * self.op.omega;
        (w2 * gamma / (w2 + gamma)).sqrt()
    }

    /// Upper bound estimate for |(P | s1 s2)|.
    pub fn estimate3(&self, p: usize, s1: usize, s2: usize) -> f64 {
        let schwarz_est = self.q3[p] * self.q_obs[(s1, s2)];
        if schwarz_est == 0.0 {
            return 0.0;
        }
        let idx_obs = s1 * self.nsh_obs + s2;
        let c_obs = self.obs_pair_centers[idx_obs];
        let c_aux = self.aux_centers[p];
        let dx = c_obs[0] - c_aux[0];
        let dy = c_obs[1] - c_aux[1];
        let dz = c_obs[2] - c_aux[2];
        let r = (dx * dx + dy * dy + dz * dz).sqrt();
        if r < 1e-14 {
            return schwarz_est;
        }
        // QQR multipole distance envelope. `(P|μν)` is the Coulomb interaction
        // of two Gaussian charge clouds; its leading (monopole) term decays as
        // 1/R, so the distance factor scales as 1/R_eff. The numerator is the
        // sum of cloud extents; with the min(1) clamp below the factor is 1
        // (the Schwarz bound) for overlapping/penetrating clouds, where the
        // multipole expansion breaks down, and stays 1 out to
        // R = 2.10·ext_sum (r_eff = SAFETY_FACTOR·ext_sum). The earlier `ext·ext/R_eff` (and `/R_eff²`) forms under-stated
        // the cloud charges and collapsed far too fast — invalid bounds that
        // silently dropped real integrals (worst |true|/bound 3.8–14.8).
        let ext_obs_e = self.obs_pair_extents[idx_obs];
        let ext_aux_e = self.aux_extents[p];
        let ext_sum = ext_obs_e + ext_aux_e;
        // Edge-to-edge separation: when the clouds overlap (r ≤ ext_sum) the
        // integral is dominated by the penetration region where the 1/R decay
        // has not set in, so the factor falls back to 1 (Schwarz).
        let r_eff = (r - ext_sum).max(0.0);
        // SAFETY_FACTOR: the bare `ext_sum/r_eff` monopole envelope is NOT a
        // rigorous upper bound — it decays slightly faster than the true
        // integral in the near-intermediate zone (r ≈ 2.4·ext_sum), where the
        // dipole/quadrupole terms the monopole model omits are still
        // appreciable. MEASURED on 797_568 shell triples across
        // alkane_6/water/benzene at cc-pVDZ + cc-pVDZ-RI, erfc(0.222): the
        // uncorrected form under-estimates by up to 5.9% (worst |true|/bound =
        // 1.059, 16 violating triples on alkane_6 alone, all at r = 3.65 with
        // decay ≈ 0.61–0.71 — neither the contact nor the asymptotic regime).
        // A flat 1.10 multiplier restores validity with the least distortion of
        // the envelope's shape: worst ratio falls to 0.9998 while bounds inflate
        // only 4.9% on average. Alternatives scanned and rejected as more
        // expensive for the same validity: exponent softening to 0.85 (+6.5%),
        // mult 1.05 with exponent 0.95 (+4.7%, two tuned constants instead of
        // one). Note 0.9998 is the floor for EVERY valid variant, so some triple
        // is genuinely tight here — this is not over-conservative padding.
        // Re-derive with benchmarks if the extent/center definitions change.
        const SAFETY_FACTOR: f64 = 1.10;
        let decay = if r_eff > 0.0 {
            (SAFETY_FACTOR * ext_sum / r_eff).min(1.0)
        } else {
            1.0
        };
        // NOTE: no separate erfc(ω̃·R) factor. For an ErfcCoulomb operator the
        // attenuation is already carried by the per-operator erfc Schwarz
        // factors (`q3`, `q_obs` computed with the erfc kernel). The Coulomb
        // ext_sum/R_eff envelope is already nearly tight (ratio 0.9999), so an
        // extra erfc factor < 1 would over-suppress real long-range triples and
        // break validity (measured worst ratio 1.7–5.3).
        schwarz_est * decay
    }
}

/// Complementary error function; canonical implementation in [`ferric_core::special::erfc`].
pub use ferric_core::special::erfc;

/// Below this many shells, run the tight-Schwarz seed loops serially — avoids
/// rayon/engine-construction overhead for free-atom/tiny-basis jobs.
const PAR_SEED_SHELL_THRESHOLD: usize = 64;

/// Per-aux-shell Schwarz `Q3[P] = sqrt(max_a |(P_a|P_a)|)` at tight precision.
///
/// Same quantity as [`crate::schwarz::schwarz3_aux`] but computed at
/// [`QQR3_SEED_PREC`] so diffuse self-integrals are not screened to 0.
///
/// Parallelized over `p` once `nsh` clears [`PAR_SEED_SHELL_THRESHOLD`]: each
/// rayon worker builds its own `Engine` via `for_each_init` (never per-item).
/// Each iteration writes only `q3[p]` — a single distinct index per task — so
/// the write set is trivially disjoint across workers with no scatter pattern
/// needed; `into_par_iter().map().collect()` is order-preserving, giving a
/// `Vec` bit-identical to the serial loop.
fn q3_aux_tight(op: Operator, dfbs: &PreparedBasis) -> Result<Vec<f64>, FerricError> {
    let nsh = dfbs.nshells();
    let dims = dfbs.shell_dims();

    if nsh < PAR_SEED_SHELL_THRESHOLD {
        let mut eng = Engine::new_2center(op, dfbs, QQR3_SEED_PREC)?;
        let mut q3 = vec![0.0f64; nsh];
        for p in 0..nsh {
            let block = eng.compute_eri2(dfbs, p, p);
            let np = dims[p];
            let mut maxv = 0.0f64;
            for a in 0..np {
                let v = block[a * np + a].abs();
                if v > maxv {
                    maxv = v;
                }
            }
            q3[p] = maxv.sqrt();
        }
        return Ok(q3);
    }

    use rayon::prelude::*;
    Engine::new_2center(op, dfbs, QQR3_SEED_PREC)?;
    let q3: Vec<f64> = (0..nsh)
        .into_par_iter()
        .map_init(
            || {
                Engine::new_2center(op, dfbs, QQR3_SEED_PREC)
                    .expect("2-center engine (pre-validated)")
            },
            |eng, p| {
                let block = eng.compute_eri2(dfbs, p, p);
                let np = dims[p];
                let mut maxv = 0.0f64;
                for a in 0..np {
                    let v = block[a * np + a].abs();
                    if v > maxv {
                        maxv = v;
                    }
                }
                maxv.sqrt()
            },
        )
        .collect();
    Ok(q3)
}

/// Obs-pair Schwarz matrix `Q(s1,s2) = sqrt(max |(s1 s2|s1 s2)|)` at tight
/// precision, so diffuse pair self-integrals are not screened to 0.
///
/// Returns a dense `nsh × nsh` matrix mirroring [`crate::schwarz::schwarz`],
/// but built from the diagonal `(μν|μν)` elements at [`QQR3_SEED_PREC`].
///
/// Parallelized over the outer shell index `s1` (independent row bands) once
/// `nsh` clears [`PAR_SEED_SHELL_THRESHOLD`] (serial below it), with one
/// pooled `Engine` per rayon worker (`for_each_with_engine`). Worker `s1`
/// writes the coordinate pairs `{(s1,s2), (s2,s1) : s2 ≤ s1}` — i.e. every unordered pair `{i,j}` with
/// `i ≤ j` is written exactly once, by the worker whose `s1` equals the larger
/// index `j`. Two distinct workers `s1 ≠ s1'` (say `s1 < s1'`) can only
/// collide if some pair `{s1, s2}` from the first equals some pair
/// `{s1', s2'}` from the second; since `s1'` is the larger index in every one
/// of *its* pairs while `s1` is the larger index in every one of *its* own
/// pairs, and `s1 ≠ s1'`, no such collision exists. So distinct workers'
/// write sets are disjoint and each `(row, col)` element of `q` is written
/// exactly once.
fn q_obs_tight(op: Operator, obs: &PreparedBasis) -> Result<Array2<f64>, FerricError> {
    let nsh = obs.nshells();
    let dims = obs.shell_dims();
    let mut q = Array2::zeros((nsh, nsh));
    let q_ptr = q.as_mut_ptr() as usize;
    let stride = nsh;
    crate::engine_pool::for_each_with_engine(
        nsh >= PAR_SEED_SHELL_THRESHOLD,
        nsh,
        || Engine::new_2e(op, obs, QQR3_SEED_PREC),
        |eng, s1| -> Result<(), FerricError> {
            let n1 = dims[s1];
            for s2 in 0..=s1 {
                let mut maxv = 0.0f64;
                if let Some(block) = eng.compute_quartet(obs, s1, s2, s1, s2) {
                    let n2 = dims[s2];
                    for i in 0..n1 {
                        for j in 0..n2 {
                            let idx = ((i * n2 + j) * n1 + i) * n2 + j;
                            if idx < block.len() {
                                let v = block[idx].abs();
                                if v > maxv {
                                    maxv = v;
                                }
                            }
                        }
                    }
                }
                let val = maxv.sqrt();
                // SAFETY: each `s1` (one task) writes its own disjoint
                // (s1, s2) shell-pair entries; the symmetric write stays
                // within the same pair (see the doc comment).
                unsafe {
                    let base = q_ptr as *mut f64;
                    *base.add(s1 * stride + s2) = val;
                    *base.add(s2 * stride + s1) = val;
                }
            }
            Ok(())
        },
    )?;
    Ok(q)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::threeindex::eri3_tensor;
    use ferric_core::basis;

    #[test]
    fn test_erfc_accuracy() {
        // Reference erfc values (computed in high precision) — the Cody
        // approximation must match to ~1e-12.
        let cases = [
            (0.0, 1.0),
            (0.1, 0.8875370839817152),
            (0.25, 0.7236736098317631),
            (0.5, 0.4795001221869535),
            (1.0, 0.15729920705028513),
            (2.0, 0.004677734981047266),
            (3.0, 2.209049699858544e-5),
            (5.0, 1.5374597944280349e-12),
        ];
        for (x, expect) in cases {
            let got = erfc(x);
            let err = (got - expect).abs();
            // Relative tolerance for the tiny tail values.
            let tol = 1e-12 * expect.max(1e-12) + 1e-13;
            assert!(
                err < tol.max(1e-12),
                "erfc({x}) = {got}, expected {expect}, err {err:.3e}"
            );
        }
        assert!((erfc(0.0) - 1.0).abs() < 1e-15);
        // monotone decreasing
        let mut prev = erfc(0.0);
        for i in 1..=200 {
            let x = i as f64 * 0.05;
            let v = erfc(x);
            assert!(v <= prev + 1e-15, "erfc not monotone at x={x}");
            assert!(v >= 0.0, "erfc negative at x={x}");
            prev = v;
        }
    }

    /// THE missing validity test: estimate3 must be a TRUE upper bound on the
    /// actual dense erfc integral |(P|μν)| — not just ≤ Schwarz. Its absence is
    /// why the bare-Gaussian under-estimating bound shipped. We assert
    /// estimate3 ≥ max-element |(P|s1 s2)| for EVERY shell triple.
    fn assert_estimate3_bounds_true_integral(path: &str) {
        let mol = Molecule::load_xyz(path).unwrap();
        let obs_bs = basis::bundled("cc-pvdz").unwrap();
        let aux_bs = basis::bundled("cc-pvdz-ri").unwrap();
        let obs = PreparedBasis::new(&mol, &obs_bs).unwrap();
        let aux = PreparedBasis::new(&mol, &aux_bs).unwrap();
        let op = Operator::erfc(0.222);
        let qqr3 = QqrBounds3::new(op, &mol, &obs, &aux).unwrap();
        let dense = eri3_tensor(op, &obs, &aux).unwrap();

        let dims_obs = obs.shell_dims();
        let offs_obs = obs.shell_offsets();
        let dims_aux = aux.shell_dims();
        let offs_aux = aux.shell_offsets();

        let mut worst_ratio = 0.0f64; // |true| / bound; must stay ≤ 1
        for p in 0..qqr3.nsh_aux() {
            for s1 in 0..qqr3.nsh_obs() {
                for s2 in 0..=s1 {
                    let bound = qqr3.estimate3(p, s1, s2);
                    // Max |integral| over the AO functions in this shell triple.
                    let mut tru = 0.0f64;
                    for pp in 0..dims_aux[p] {
                        for ii in 0..dims_obs[s1] {
                            for jj in 0..dims_obs[s2] {
                                let v = dense
                                    [(offs_aux[p] + pp, offs_obs[s1] + ii, offs_obs[s2] + jj)]
                                    .abs();
                                if v > tru {
                                    tru = v;
                                }
                            }
                        }
                    }
                    assert!(
                        bound >= tru - 1e-12,
                        "estimate3({p},{s1},{s2}) = {bound:.6e} UNDER-estimates \
                         true |(P|μν)| = {tru:.6e} (deficit {:.3e})",
                        tru - bound
                    );
                    if tru > 1e-14 {
                        let ratio = tru / bound;
                        if ratio > worst_ratio {
                            worst_ratio = ratio;
                        }
                    }
                }
            }
        }
        eprintln!("{path}: worst |true|/bound = {worst_ratio:.4} (must be ≤ 1)");
        assert!(
            worst_ratio <= 1.0 + 1e-9,
            "bound is invalid: worst ratio {worst_ratio} > 1"
        );
    }

    #[test]
    fn test_estimate3_is_valid_upper_bound_water() {
        assert_estimate3_bounds_true_integral("../../testdata/molecules/water.xyz");
    }

    #[test]
    fn test_estimate3_is_valid_upper_bound_alkane6() {
        assert_estimate3_bounds_true_integral("../../testdata/molecules/alkane_6.xyz");
    }

    #[test]
    fn test_qqr3_le_schwarz3() {
        // QQR-3 estimate must be ≤ the Schwarz-3 estimate (Q3·Q_obs) for every
        // shell triple — the distance/operator factor is always ≤ 1.
        let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
        let obs_bs = basis::bundled("cc-pvdz").unwrap();
        let aux_bs = basis::bundled("cc-pvdz-ri").unwrap();
        let obs = PreparedBasis::new(&mol, &obs_bs).unwrap();
        let aux = PreparedBasis::new(&mol, &aux_bs).unwrap();
        let op = Operator::erfc(0.222);
        let qqr3 = QqrBounds3::new(op, &mol, &obs, &aux).unwrap();
        for p in 0..qqr3.nsh_aux() {
            for s1 in 0..qqr3.nsh_obs() {
                for s2 in 0..qqr3.nsh_obs() {
                    let schwarz3 = qqr3.q3[p] * qqr3.q_obs[(s1, s2)];
                    let q = qqr3.estimate3(p, s1, s2);
                    assert!(
                        q <= schwarz3 + 1e-14,
                        "QQR3({p},{s1},{s2}) = {q} > Schwarz3 = {schwarz3}"
                    );
                }
            }
        }
    }

    /// The per-shell tables read from `PreparedBasis` are bitwise the old
    /// ones re-enumerated from `mol.atoms` × `for_element`, so every bound is
    /// unchanged for an input-order basis.
    #[test]
    fn shell_tables_bitwise_match_atom_enumeration() {
        fn old(mol: &Molecule, bs: &ferric_core::basis::BasisSet) -> (Vec<u64>, Vec<[u64; 3]>) {
            let (mut m, mut o) = (Vec::new(), Vec::new());
            for atom in &mol.atoms {
                for sh in bs.for_element(atom.z).unwrap() {
                    let a = sh.exponents.iter().cloned().fold(f64::INFINITY, f64::min);
                    m.push(a.to_bits());
                    o.push([atom.x.to_bits(), atom.y.to_bits(), atom.zpos.to_bits()]);
                }
            }
            (m, o)
        }
        let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
        let obs_bs = basis::bundled("cc-pvdz").unwrap();
        let aux_bs = basis::bundled("cc-pvdz-ri").unwrap();
        let obs = PreparedBasis::new(&mol, &obs_bs).unwrap();
        let aux = PreparedBasis::new(&mol, &aux_bs).unwrap();
        let b = QqrBounds3::new(Operator::erfc(0.4), &mol, &obs, &aux).unwrap();
        let (aux_m, aux_o) = old(&mol, &aux_bs);
        let bits3 = |c: [f64; 3]| c.map(f64::to_bits);
        assert_eq!(b.aux_min_exp.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), aux_m);
        assert_eq!(b.aux_centers.iter().map(|&c| bits3(c)).collect::<Vec<_>>(), aux_o);
        let (obs_m, obs_o) = old(&mol, &obs_bs);
        let n = b.nsh_obs;
        for i in 0..n {
            for j in 0..n {
                let (ai, aj) = (f64::from_bits(obs_m[i]), f64::from_bits(obs_m[j]));
                let (ri, rj) = (obs_o[i].map(f64::from_bits), obs_o[j].map(f64::from_bits));
                let sum = ai + aj;
                let c = [0, 1, 2].map(|k| (ai * ri[k] + aj * rj[k]) / sum);
                assert_eq!(bits3(b.obs_pair_centers[i * n + j]), bits3(c));
                assert_eq!(b.obs_pair_alpha[i * n + j].to_bits(), sum.to_bits());
            }
        }
    }

    #[test]
    fn test_qqr3_erfc_tighter_than_qqr3_coulomb() {
        // Same Schwarz factors, but ErfcCoulomb adds the exp(-ω²R²) decay,
        // so erfc-QQR3 must be ≤ Coulomb-QQR3 at every triple, strictly
        // smaller for some distant triple.
        let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
        let obs_bs = basis::bundled("cc-pvdz").unwrap();
        let aux_bs = basis::bundled("cc-pvdz-ri").unwrap();
        let obs = PreparedBasis::new(&mol, &obs_bs).unwrap();
        let aux = PreparedBasis::new(&mol, &aux_bs).unwrap();
        let qqr3_c = QqrBounds3::new(Operator::coulomb(), &mol, &obs, &aux).unwrap();
        let qqr3_e = QqrBounds3::new(Operator::erfc(0.5), &mol, &obs, &aux).unwrap();
        let mut found_strictly_smaller = false;
        for p in 0..qqr3_c.nsh_aux() {
            for s1 in 0..qqr3_c.nsh_obs() {
                for s2 in 0..qqr3_c.nsh_obs() {
                    let c = qqr3_c.estimate3(p, s1, s2);
                    let e = qqr3_e.estimate3(p, s1, s2);
                    // Note: Q3 and Q_obs differ per operator (libint computes
                    // erfc Schwarz factors that are themselves smaller), so we
                    // only check the distance envelope on a normalized ratio
                    // when both are nonzero. The strict-smaller condition is
                    // about the *combined* bound being tighter.
                    assert!(
                        e <= c + 1e-14,
                        "erfc QQR3 not ≤ Coulomb QQR3 at ({p},{s1},{s2}): {e} vs {c}"
                    );
                    if c > 1e-10 && (e / c) < 0.99 {
                        found_strictly_smaller = true;
                    }
                }
            }
        }
        assert!(
            found_strictly_smaller,
            "erfc QQR3 should be strictly smaller than Coulomb QQR3 somewhere"
        );
    }

    /// Serial references for `q3_aux_tight`/`q_obs_tight` (pre-parallelization
    /// implementations, kept verbatim).
    fn q3_aux_tight_serial(op: Operator, dfbs: &PreparedBasis) -> Vec<f64> {
        let nsh = dfbs.nshells();
        let dims = dfbs.shell_dims();
        let mut eng = Engine::new_2center(op, dfbs, QQR3_SEED_PREC).unwrap();
        let mut q3 = vec![0.0f64; nsh];
        for p in 0..nsh {
            let block = eng.compute_eri2(dfbs, p, p);
            let np = dims[p];
            let mut maxv = 0.0f64;
            for a in 0..np {
                let v = block[a * np + a].abs();
                if v > maxv {
                    maxv = v;
                }
            }
            q3[p] = maxv.sqrt();
        }
        q3
    }

    fn q_obs_tight_serial(op: Operator, obs: &PreparedBasis) -> Array2<f64> {
        let nsh = obs.nshells();
        let dims = obs.shell_dims();
        let mut eng = Engine::new_2e(op, obs, QQR3_SEED_PREC).unwrap();
        let mut q = Array2::zeros((nsh, nsh));
        for s1 in 0..nsh {
            for s2 in 0..=s1 {
                let mut maxv = 0.0f64;
                if let Some(block) = eng.compute_quartet(obs, s1, s2, s1, s2) {
                    let n1 = dims[s1];
                    let n2 = dims[s2];
                    for i in 0..n1 {
                        for j in 0..n2 {
                            let idx = ((i * n2 + j) * n1 + i) * n2 + j;
                            if idx < block.len() {
                                let v = block[idx].abs();
                                if v > maxv {
                                    maxv = v;
                                }
                            }
                        }
                    }
                }
                let val = maxv.sqrt();
                q[(s1, s2)] = val;
                q[(s2, s1)] = val;
            }
        }
        q
    }

    #[test]
    fn test_q3_aux_tight_bitidentical_to_serial() {
        // alkane_6/cc-pVDZ-RI clears PAR_SEED_SHELL_THRESHOLD (64 aux shells).
        let mol = Molecule::load_xyz("../../testdata/molecules/alkane_6.xyz").unwrap();
        let aux_bs = basis::bundled("cc-pvdz-ri").unwrap();
        let aux = PreparedBasis::new(&mol, &aux_bs).unwrap();
        assert!(
            aux.nshells() >= 64,
            "test aux basis too small to exercise the parallel path: {} shells",
            aux.nshells()
        );
        for op in [Operator::coulomb(), Operator::erfc(0.222)] {
            let par = q3_aux_tight(op, &aux).unwrap();
            let ser = q3_aux_tight_serial(op, &aux);
            assert_eq!(par.len(), ser.len());
            let n_diff = par
                .iter()
                .zip(ser.iter())
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            assert_eq!(
                n_diff, 0,
                "q3_aux_tight: {n_diff} elements differ bitwise (op={op:?})"
            );
        }
    }

    #[test]
    fn test_q_obs_tight_bitidentical_to_serial() {
        // alkane_6/cc-pVDZ clears PAR_SEED_SHELL_THRESHOLD (64 obs shells).
        let mol = Molecule::load_xyz("../../testdata/molecules/alkane_6.xyz").unwrap();
        let obs_bs = basis::bundled("cc-pvdz").unwrap();
        let obs = PreparedBasis::new(&mol, &obs_bs).unwrap();
        assert!(
            obs.nshells() >= 64,
            "test obs basis too small to exercise the parallel path: {} shells",
            obs.nshells()
        );
        for op in [Operator::coulomb(), Operator::erfc(0.222)] {
            let par = q_obs_tight(op, &obs).unwrap();
            let ser = q_obs_tight_serial(op, &obs);
            assert_eq!(par.dim(), ser.dim());
            let n_diff = par
                .iter()
                .zip(ser.iter())
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            assert_eq!(
                n_diff, 0,
                "q_obs_tight: {n_diff} elements differ bitwise (op={op:?})"
            );
        }
    }
}
