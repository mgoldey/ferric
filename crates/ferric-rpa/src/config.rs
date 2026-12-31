//! Configuration types for PDEP-RPA.

/// Backend for the χ₀ kernel that powers the dielectric matrix.
///
/// `Dense` is the original O(naux² × nocc × nvir) MO-basis path used in
/// `dielectric_matrix_into`. `Laplace { n_quad }` factorizes the energy-gap
/// denominator into a sum of exponentials via minimax-Laplace quadrature; in
/// the MO-basis form it is correctness-equivalent to `Dense` (and the same
/// arithmetic complexity), but it admits an AO-basis cubic-scaling
/// reformulation as a follow-up.
#[derive(Debug, Clone, Copy, PartialEq, Default, serde::Serialize, serde::Deserialize)]
pub enum Chi0Backend {
    /// Dense MO-basis χ₀ with the exact energy-gap denominator. Default.
    #[default]
    Dense,
    /// Minimax-Laplace factorization of the energy-gap denominator.
    Laplace {
        /// Number of Laplace nodes; only the tabulated sizes 3, 5 and 7 are
        /// accepted (anything else is an error from `LaplaceQuadrature::new`).
        n_quad: usize,
    },
}

impl Chi0Backend {
    /// Parse a config string. Accepted forms: "dense" (default), "laplace",
    /// "laplace:N" with N in {3,5,7}. Returns Err on anything else.
    pub fn parse_config_str(s: Option<&str>) -> Result<Self, String> {
        match s {
            None => Ok(Chi0Backend::Dense),
            Some(raw) => {
                let raw = raw.trim().to_lowercase();
                if raw == "dense" || raw.is_empty() {
                    return Ok(Chi0Backend::Dense);
                }
                if raw == "laplace" {
                    return Ok(Chi0Backend::Laplace { n_quad: 7 });
                }
                if let Some(rest) = raw.strip_prefix("laplace:") {
                    let n: usize = rest
                        .trim()
                        .parse()
                        .map_err(|_| format!("chi0_backend: invalid node count '{rest}'"))?;
                    if !matches!(n, 3 | 5 | 7) {
                        return Err(format!(
                            "chi0_backend: Laplace node count must be 3, 5 or 7, got {n}"
                        ));
                    }
                    return Ok(Chi0Backend::Laplace { n_quad: n });
                }
                Err(format!(
                    "chi0_backend: unrecognized value '{raw}' (expected 'dense' or 'laplace[:N]')"
                ))
            }
        }
    }
}

/// Sparsity strategy for the χ₀ build / dielectric matvec.
///
/// `Dense` (default) uses the canonical `(naux × nocc·nvir)` `b_ov` tensor.
///
/// `BoysScreened { thresh, dist_cutoff }` runs Foster-Boys on the active
/// occupied block, builds per-orbital `B^P_{i_loc, a}` tiles, and drops aux
/// rows P whose per-row L∞ norm `max_a |B^P_{i_loc, a}|` is below `thresh`. The
/// dielectric matvec then iterates over orbitals, gathering and scattering
/// through the per-orbital aux index lists.
///
/// `dist_cutoff` (Bohr) is the G6 centroid distance pre-filter length scale
/// `r_ref` (see `screen.rs`): for each localized orbital, aux shells and OBS
/// shell-pairs whose *Cauchy-Schwarz upper bound* — the same loose density-pair
/// bound the exact metric replaces — falls below `thresh` **after** a rigorous
/// `min(1, r_ref / R)` Coulomb-tail decay envelope (`R` = distance from the
/// aux/pair center to the Boys centroid) are skipped *before* their exact
/// `(P|i_loc i_loc)` integral is evaluated. Because `min(1, r_ref/R) ≤ 1`
/// always and the pre-decay factor is a genuine upper bound on `|p_ii[P]|`, a
/// shell is skipped only when its exact metric is provably ≤ `thresh` — the
/// same drop the exact-metric decision would make, just reached without
/// evaluating the integral. `dist_cutoff = f64::INFINITY` (the default) makes
/// the envelope ≡ 1 everywhere, so the retained set and every energy are
/// byte-for-byte identical to the pre-G6 code path.
///
/// Closed-shell only.
///
/// Nothing selects `BoysScreened` but its name: a molecule's size never does.
/// Atom count does not predict whether it prunes: on a 32-atom alkane chain
/// the metric kept about 92% of the aux rows per orbital at `thresh` 1e-4 to
/// 1e-3, and the screened run was about 5x slower than the dense one.
#[derive(Debug, Clone, Copy, PartialEq, Default, serde::Serialize, serde::Deserialize)]
pub enum Chi0Sparsity {
    /// Canonical dense `(naux × nocc·nvir)` `b_ov` tensor. Default.
    #[default]
    Dense,
    /// Boys-localized occupied orbitals with per-orbital aux-row screening.
    BoysScreened {
        /// Aux rows whose per-orbital L∞ norm falls below this are dropped
        /// (`parse_config_str` default 1e-4).
        thresh: f64,
        /// Centroid distance pre-filter length scale `r_ref`, Bohr;
        /// `f64::INFINITY` disables the pre-filter.
        dist_cutoff: f64,
    },
}

impl Chi0Sparsity {
    /// Parse a config string into a `Chi0Sparsity`. Shared by the CLI (TOML) and
    /// the Python bindings so both accept identical syntax (case-insensitive,
    /// whitespace-trimmed). An optional `@<radius_bohr>` suffix on the `boys`
    /// and `auto` forms sets the G6 centroid distance pre-filter length scale
    /// `dist_cutoff` (Bohr); omitting it leaves `dist_cutoff = ∞` (the filter is
    /// a no-op and the retained set is byte-identical to the pre-G6 path):
    ///   None / `"dense"`                 → Dense (default; backward compatible)
    ///   `"boys"`                         → BoysScreened { thresh: 1e-4, dist: ∞ }
    ///   `"boys:<thresh>"`                → BoysScreened with that threshold, dist ∞
    ///   `"boys:<thresh>@<radius>"`       → …and that distance-cutoff radius (Bohr)
    ///   `"boys@<radius>"`                → default threshold, that radius
    ///   `"auto[:<cutoff>[:<thresh>]][@<radius>]"` → Dense, with a warning
    ///
    /// `"auto"` used to pick `BoysScreened` from 30 atoms on, which put a step
    /// in any curve over molecule size. It still parses, so inputs that name
    /// it run, and it runs the exact dense χ₀.
    pub fn parse_config_str(s: Option<&str>) -> Result<Chi0Sparsity, String> {
        const DEF_THRESH: f64 = 1e-4;
        let raw = match s {
            None => return Ok(Chi0Sparsity::Dense),
            Some(s) => s.trim().to_ascii_lowercase(),
        };
        // Split off an optional `@<radius>` distance-cutoff suffix (Bohr) that
        // may follow either the `boys` or the `auto` colon-forms. Absent → ∞.
        let (head, dist_cutoff) = match raw.split_once('@') {
            None => (raw.as_str(), f64::INFINITY),
            Some((h, r)) => {
                let r = r.trim();
                let radius = r.parse::<f64>().map_err(|_| {
                    format!(
                        "chi0_sparsity: invalid distance cutoff '{r}' (expected radius in Bohr)"
                    )
                })?;
                // Explicit NaN check + `<= 0.0` instead of `!(radius > 0.0)`: the
                // negated-comparison form is equivalent (NaN fails `> 0.0`, so its
                // negation is true) but clippy::neg_cmp_op_on_partial_ord flags it
                // as unclear on a partially-ordered type; this spells out the same
                // "reject NaN or non-positive" intent without tripping the lint.
                if radius.is_nan() || radius <= 0.0 {
                    return Err(format!(
                        "chi0_sparsity: distance cutoff must be a positive radius in Bohr, got '{r}'"
                    ));
                }
                (h, radius)
            }
        };
        // `@` only makes sense on boys/auto; reject it on dense (or a bare `@`).
        if dist_cutoff.is_finite() && (head == "dense" || head.is_empty()) {
            return Err(format!(
                "chi0_sparsity: distance cutoff '@' is only valid on the boys/auto forms, not '{head}'"
            ));
        }
        let parts: Vec<&str> = head.split(':').collect();
        match parts.as_slice() {
            ["dense"] => Ok(Chi0Sparsity::Dense),
            ["boys"] => Ok(Chi0Sparsity::BoysScreened {
                thresh: DEF_THRESH,
                dist_cutoff,
            }),
            ["boys", t] => Ok(Chi0Sparsity::BoysScreened {
                thresh: t
                    .parse::<f64>()
                    .map_err(|_| format!("chi0_sparsity: invalid boys threshold '{t}'"))?,
                dist_cutoff,
            }),
            ["auto", rest @ ..] if rest.len() <= 2 => {
                if let Some(c) = rest.first() {
                    c.parse::<usize>()
                        .map_err(|_| format!("chi0_sparsity: invalid auto cutoff '{c}'"))?;
                }
                if let Some(t) = rest.get(1) {
                    t.parse::<f64>()
                        .map_err(|_| format!("chi0_sparsity: invalid auto threshold '{t}'"))?;
                }
                eprintln!(
                    "warning: chi0_sparsity = \"{raw}\" no longer switches to the \
                     Boys-screened chi0 by atom count; running the exact dense chi0. Name \
                     \"boys[:thresh][@radius]\" to screen, or drop the key"
                );
                Ok(Chi0Sparsity::Dense)
            }
            _ => Err(format!(
                "chi0_sparsity: unrecognized value '{raw}' \
                 (expected dense | boys[:thresh][@radius])"
            )),
        }
    }
}

/// How the static dielectric matrix is diagonalized ([`crate::static_eigs`]).
/// Neither backend iterates: every PDEP-RPA path asks for all `naux` pairs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Eigensolver {
    /// One dense `eigh` of the assembled matrix. Default.
    #[default]
    Dense,
    /// Rayleigh-Ritz on a seeded subspace of `eigensolver_max_vecs` vectors:
    /// the matrix is seen only through its projection there. That is
    /// exact when it holds all `naux` and reported as unconverged otherwise.
    Projected,
}

/// Top-level PDEP-RPA configuration.
#[derive(Debug, Clone)]
pub struct PdepRpaConfig {
    /// Number of frozen core orbitals.
    pub frozen_core: usize,
    /// Truncate eigenpotentials whose |λ_α(0) − 1| ≤ trunc_thresh. `0` (the
    /// default, or below) means full rank: every mode is kept, an exact λ = 1
    /// included (see [`PdepRpaConfig::n_kept_modes`]).
    pub trunc_thresh: f64,
    /// Size of the subspace of [`Eigensolver::Projected`]; `0` is the whole
    /// space. A smaller one gives a result marked unconverged. The default
    /// [`Eigensolver::Dense`] always solves the whole matrix and does not
    /// read it.
    pub eigensolver_max_vecs: usize,
    /// Imaginary-frequency quadrature for the ω-integral. Default
    /// [`QuadratureConfig::elliptic_default`].
    pub quadrature: QuadratureConfig,
    /// Sternheimer solver settings. No code path in this crate reads it.
    pub sternheimer: SternheimerConfig,
    /// If true, also compute the full-basis RI-dRPA diagnostic energy (expensive).
    pub run_diagnostics: bool,
    /// Eigensolver backend for the static dielectric eigenproblem.
    pub eigensolver: Eigensolver,
    /// χ₀ kernel backend. Default `Dense` preserves legacy behavior.
    pub chi0_backend: Chi0Backend,
    /// χ₀ sparsity strategy. Default `Dense` preserves legacy behavior.
    pub chi0_sparsity: Chi0Sparsity,
    /// Optional resident-bytes ceiling for the RI 3-index transform and the
    /// static eigensolve's assembly panel. `None` → resolved via
    /// [`ferric_core::memory::resolve_budget_bytes`] (env override > auto
    /// 0.8×RAM > 2 GiB). Passed on to the `B(P|ia)` builders.
    pub memory_budget_bytes: Option<usize>,
    /// If true, materialize the per-frequency full inverse-dielectric matrices
    /// `PdepRpaResult.inv_dielectric_freq` (nquad matrices of M², in memory or on
    /// scratch disk: [`crate::InverseDielectric`]). Only the GW self-energy (ferric-gw sigma/u_sigma),
    /// BSE, and the PDEP dynamic-polarizability property paths consume them; an
    /// energy-only RPA run leaves this `false` and never allocates the stack.
    /// Default `false` — set `true` at every call site that later reads
    /// `PdepRpaResult.inv_dielectric_freq`.
    pub need_inv_dielectric_freq: bool,
    /// If true, populate `PdepRpaResult.eigenvalues_freq` (the per-frequency
    /// dielectric eigenvalues) by DIAGONALIZING at every quadrature point.
    ///
    /// The correlation energy itself does NOT need them: it needs only
    /// `Σ_α [ln λ_α + (1 − λ_α)]`, which is identically
    /// `ln det(ε) + tr(I − ε)` and is computed by LU (`dgetrf`, ~2/3 n³) for
    /// about half the FLOPs of the eigenvalues-only divide-and-conquer
    /// `dsyevd` (~4/3 n³) — measured 3.1–6.4x on the isolated kernel at
    /// n = 64…1024, since dsyevd's tridiagonal reduction is memory-bound BLAS2
    /// while dgetrf is blocked BLAS3. This is what PySCF does
    /// (`pyscf/gw/rpa.py:83`).
    ///
    /// `true` keeps the historical eigenvalue path and output. Set `false` on
    /// energy-only runs to take the log-det fast path. It must stay `true`
    /// wherever `eigenvalues_freq` is actually read: `ferric-python` exports it,
    /// `mpi_rpa_freq_banding.rs` asserts serial-vs-MPI agreement row-for-row to
    /// 1e-11, and `ferric-gw` shape-checks it.
    ///
    /// Default `true` — preserves existing behavior for every caller that does
    /// not opt out, exactly like `need_inv_dielectric_freq` above but inverted
    /// (that one defaults off because its output is huge; this one defaults on
    /// because its output is small and historically always present).
    pub need_eigenvalues_freq: bool,
}

impl Default for PdepRpaConfig {
    fn default() -> Self {
        Self {
            frozen_core: 0,
            trunc_thresh: 0.0,
            eigensolver_max_vecs: 0,
            quadrature: QuadratureConfig::elliptic_default(),
            sternheimer: SternheimerConfig::default(),
            run_diagnostics: false,
            eigensolver: Eigensolver::Dense,
            chi0_backend: Chi0Backend::Dense,
            chi0_sparsity: Chi0Sparsity::Dense,
            memory_budget_bytes: None,
            need_inv_dielectric_freq: false,
            // Default ON: `eigenvalues_freq` has historically always been
            // populated, so this preserves behavior for every caller that does
            // not explicitly opt out. Energy-only paths set it false to take
            // the LU log-det fast path.
            need_eigenvalues_freq: true,
        }
    }
}

impl PdepRpaConfig {
    /// How many of `eigenvalues` (ordered by |λ − 1| descending, as every
    /// eigensolver here returns them) survive `trunc_thresh`; at least one.
    ///
    /// `trunc_thresh <= 0` asks for full rank and keeps every mode. The plain
    /// filter `|λ − 1| > 0` would silently drop a mode whose λ is exactly 1.0
    /// (an aux direction with a zero row in B, i.e. a null vector of Π).
    /// That drop is invisible to the energy (such a mode adds ln 1 + 1 − 1 = 0
    /// at every frequency) but not to the rank, `eigenvalues_static`, the
    /// exported eigenpotentials, or an energy evaluated on an operator other
    /// than the one diagonalized (the Boys-screened path).
    pub fn n_kept_modes(&self, eigenvalues: &[f64]) -> usize {
        let n = if self.trunc_thresh <= 0.0 {
            eigenvalues.len()
        } else {
            eigenvalues
                .iter()
                .filter(|&&lam| (lam - 1.0).abs() > self.trunc_thresh)
                .count()
        };
        n.max(1)
    }

    /// Set the number of frozen core orbitals.
    pub fn with_frozen_core(mut self, n: usize) -> Self {
        self.frozen_core = n;
        self
    }
    /// Set the eigenpotential truncation threshold.
    pub fn with_trunc_thresh(mut self, thresh: f64) -> Self {
        self.trunc_thresh = thresh;
        self
    }
    /// Set the eigensolver backend (dense or projected).
    pub fn with_eigensolver(mut self, solver: Eigensolver) -> Self {
        self.eigensolver = solver;
        self
    }
    /// Set the memory budget in bytes.
    pub fn with_memory_budget_bytes(mut self, bytes: usize) -> Self {
        self.memory_budget_bytes = Some(bytes);
        self
    }
}

/// Points of the default [`QuadratureScheme::Elliptic`] rule, for every RPA
/// correlation energy and gradient. The estimated relative error is 2e-10 for
/// excitation energies spanning a factor 1e3, 3e-8 at 1e4 and 9e-7 at 1e5.
pub const DEFAULT_RPA_QUAD_POINTS: usize = 20;

/// Estimated relative error of the elliptic rule above which a run warns.
pub const QUAD_ERROR_WARN: f64 = 1e-6;

/// Imaginary-frequency quadrature configuration.
///
/// | What is integrated | Scheme | `n_points` | `u0` |
/// |---|---|---|---|
/// | every RPA correlation energy and gradient ([`QuadratureConfig::elliptic_default`], [`PdepRpaConfig`]'s default) | `Elliptic` | 20 | not read |
/// | the GW self-energy (`ferric_gw::default_quadrature`; `gw`, `bse-tda`) | `GaussLegendre` | 48 | 1 |
/// | α(iω) and C6 grids, shared between molecules ([`QuadratureConfig::range_free`]) | `GaussLegendre` | 20 | 0.5 |
///
/// The CLI and Python lower their `quadrature`, `n_quad` and `u0` keys with
/// [`QuadratureConfig::from_keys`].
#[derive(Debug, Clone, PartialEq)]
pub struct QuadratureConfig {
    /// Node/weight construction.
    pub scheme: QuadratureScheme,
    /// Number of quadrature points.
    pub n_points: usize,
    /// Domain scale parameter u₀ in Eₕ.
    ///
    /// Honoured by [`QuadratureScheme::GaussLegendre`] and
    /// [`QuadratureScheme::ChebyshevTan`]. Not read by
    /// [`QuadratureScheme::MiniMax`], which derives u₀ from `n_points`
    /// (a three-entry table), nor by [`QuadratureScheme::Elliptic`], which takes its
    /// scale from the orbital energies: see [`QuadratureScheme::honours_u0`].
    pub u0: f64,
}

impl QuadratureConfig {
    /// The default of every RPA correlation energy and gradient:
    /// [`QuadratureScheme::Elliptic`] with [`DEFAULT_RPA_QUAD_POINTS`] points.
    pub fn elliptic_default() -> Self {
        Self {
            scheme: QuadratureScheme::Elliptic,
            n_points: DEFAULT_RPA_QUAD_POINTS,
            ..Self::default()
        }
    }

    /// The rule for a certificate.
    pub fn label(&self) -> String {
        match self.scheme {
            QuadratureScheme::MiniMax => format!(
                "minimax (gauss-legendre, tabulated u0 = {}), {} points",
                crate::quadrature::tabulated_u0(self.n_points),
                self.n_points
            ),
            _ => format!("{:?}, {} points", self.scheme, self.n_points).to_lowercase(),
        }
    }

    /// The quadrature the user keys ask for, `default` filling what they leave
    /// out. A named scheme is used as named. `u0` without a scheme selects
    /// `GaussLegendre`, the map it scales. A scheme other than `default`'s
    /// takes `u0 = 0.5` when none is given.
    pub fn from_keys(
        scheme: Option<&str>,
        n_points: Option<usize>,
        u0: Option<f64>,
        default: Self,
    ) -> Result<Self, String> {
        let chosen = match (scheme, u0) {
            (Some(s), _) => QuadratureScheme::parse_config_str(s)?,
            (None, Some(_)) => QuadratureScheme::GaussLegendre,
            (None, None) => default.scheme.clone(),
        };
        if u0.is_some() && !chosen.honours_u0() {
            eprintln!(
                "warning: u0 is ignored by quadrature = \"{}\"; remove u0 or name \
                 \"gauss-legendre\" or \"chebyshev-tan\"",
                scheme.unwrap_or_default()
            );
        }
        let fallback = if chosen == default.scheme {
            default.u0
        } else {
            Self::default().u0
        };
        Ok(Self {
            scheme: chosen,
            n_points: n_points.unwrap_or(default.n_points),
            u0: u0.unwrap_or(fallback),
        })
    }

    /// This rule when its nodes do not depend on the molecule, else
    /// Gauss-Legendre with the same number of points at `u0 = 0.5`. For grids
    /// on which quantities of different molecules are combined (α(iω), C6).
    pub fn range_free(&self) -> Self {
        match self.scheme {
            QuadratureScheme::Elliptic => Self {
                n_points: self.n_points,
                ..Self::default()
            },
            _ => self.clone(),
        }
    }
}

/// Gauss-Legendre, 20 points, `u0 = 0.5`: the grid that needs no molecule.
/// [`PdepRpaConfig`] does not use it: see [`QuadratureConfig::elliptic_default`].
impl Default for QuadratureConfig {
    fn default() -> Self {
        Self {
            scheme: QuadratureScheme::GaussLegendre,
            n_points: 20,
            u0: 0.5,
        }
    }
}

/// Imaginary-frequency quadrature rule on [0, ∞) used by
/// [`crate::quadrature::build_quadrature`].
#[derive(Debug, Clone, PartialEq)]
pub enum QuadratureScheme {
    /// Elliptic midpoint rule on the range of the reference's excitation
    /// energies ([`ferric_quadrature::elliptic`]), with a closed-form
    /// estimate of its error. The default of the RPA energies.
    Elliptic,
    /// Eshuis-Yarkony-Furche modified Gauss-Chebyshev (JCP 2010): Chebyshev-2
    /// nodes tan-mapped to [0,∞), largest node about 0.4 of Gauss-Legendre's
    /// at equal (n, u₀). Recommended with `Chi0Backend::Laplace`, which uses
    /// the dense kernel at nodes with ω·t_max > π/2; this grid has fewer of
    /// them. Its error falls only as n⁻²: relative to `∫e/(ω² + e²)dω`,
    /// `(h²/24)(u₀/e + e/u₀)` with `h = π/(n + 1)`. It does not read the
    /// excitation energies. See [`crate::quadrature::chebyshev_tan_nodes`].
    ChebyshevTan,
    /// [`GaussLegendre`](Self::GaussLegendre) with u₀ from a table in the number
    /// of points (0.3 up to 8, 0.4 up to 16, 0.5 above). Not a minimax rule: it
    /// does not read the excitation energies. On `∫e/(ω² + e²)dω` 16 points are
    /// off by 4e-7 or less for e of 0.3 to 3 Eₕ and by 4.5 % at 45 Eₕ. For a
    /// rule on the excitation energies use [`Elliptic`](Self::Elliptic).
    MiniMax,
    /// Gauss-Legendre nodes mapped to [0,∞) via ω = u₀(1+x)/(1−x).
    GaussLegendre,
}

impl QuadratureScheme {
    /// Parse a `[rpa] quadrature` TOML string / Python kwarg into a scheme.
    ///
    /// Accepted forms (case-insensitive, whitespace-trimmed):
    ///   "elliptic"                        → `Elliptic`
    ///   "gauss-legendre" | "gl"           → `GaussLegendre`
    ///   "minimax" | "mm"                  → `MiniMax`
    ///   "chebyshev-tan" | "chebyshev" | "ct" → `ChebyshevTan`
    ///
    /// Any other string is an error: a mistyped scheme never runs another one.
    pub fn parse_config_str(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "elliptic" => Ok(QuadratureScheme::Elliptic),
            "gauss-legendre" | "gauss_legendre" | "gl" => Ok(QuadratureScheme::GaussLegendre),
            "minimax" | "mini-max" | "mm" => Ok(QuadratureScheme::MiniMax),
            "chebyshev-tan" | "chebyshev_tan" | "chebyshev" | "ct" => {
                Ok(QuadratureScheme::ChebyshevTan)
            }
            other => Err(format!(
                "unknown quadrature scheme {other:?}; expected one of \
                 \"elliptic\", \"gauss-legendre\" (\"gl\"), \"minimax\" (\"mm\"), \
                 or \"chebyshev-tan\" (\"ct\")"
            )),
        }
    }

    /// Whether this scheme uses the caller-supplied [`QuadratureConfig::u0`].
    ///
    /// `MiniMax` derives u₀ from `n_points` and `Elliptic` its scale from the
    /// orbital energies; [`QuadratureConfig::from_keys`] warns when a user
    /// setting is dropped.
    pub fn honours_u0(&self) -> bool {
        !matches!(self, QuadratureScheme::MiniMax | QuadratureScheme::Elliptic)
    }
}

/// Sternheimer linear solver configuration.
#[derive(Debug, Clone)]
pub struct SternheimerConfig {
    /// Maximum iterations (default 50).
    pub max_iter: usize,
    /// Convergence threshold (default 1e-8).
    pub conv_thresh: f64,
}

impl Default for SternheimerConfig {
    fn default() -> Self {
        Self {
            max_iter: 50,
            conv_thresh: 1e-8,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The defaults the docs state (QuadratureConfig, site input.md).
    #[test]
    fn default_quadratures() {
        let rpa = PdepRpaConfig::default();
        assert_eq!(rpa.quadrature, QuadratureConfig::elliptic_default());
        assert_eq!(rpa.quadrature.scheme, QuadratureScheme::Elliptic);
        assert_eq!(rpa.quadrature.n_points, 20);
        assert_eq!(rpa.trunc_thresh, 0.0);
        let free = rpa.quadrature.range_free();
        assert_eq!(free, QuadratureConfig::default());
        assert_eq!(free.scheme, QuadratureScheme::GaussLegendre);
        assert_eq!((free.n_points, free.u0), (20, 0.5));
        assert_eq!(free.range_free(), free);
    }

    /// Every key acts: a named scheme is kept, `u0` alone selects the map it
    /// scales, `n_quad` alone keeps the default scheme.
    #[test]
    fn from_keys_never_drops_a_key() {
        let rpa = QuadratureConfig::elliptic_default;
        let gw = || QuadratureConfig {
            scheme: QuadratureScheme::GaussLegendre,
            n_points: 28,
            u0: 1.5,
        };
        let f = |s, n, u, d| QuadratureConfig::from_keys(s, n, u, d).unwrap();
        assert_eq!(f(None, None, None, rpa()), rpa());
        let n = f(None, Some(9), None, rpa());
        assert_eq!((&n.scheme, n.n_points), (&QuadratureScheme::Elliptic, 9));
        let u = f(None, None, Some(0.7), rpa());
        assert_eq!((&u.scheme, u.u0), (&QuadratureScheme::GaussLegendre, 0.7));
        assert_eq!(
            f(Some("gl"), None, None, rpa()),
            QuadratureConfig::default()
        );
        assert_eq!(f(None, None, None, gw()), gw());
        assert_eq!(f(Some("gl"), None, None, gw()), gw());
        assert_eq!(f(Some("ct"), None, None, gw()).u0, 0.5);
        assert!(QuadratureConfig::from_keys(Some("cheby"), None, None, rpa()).is_err());
    }

    /// Full rank keeps an exact λ = 1 mode; a positive threshold still drops
    /// it. Mutation: the old `|λ − 1| > 0` filter returns 2 here, not 3.
    #[test]
    fn zero_trunc_thresh_keeps_an_exact_unit_mode() {
        let lams = [3.0, 1.5, 1.0];
        let cfg = |t| PdepRpaConfig::default().with_trunc_thresh(t);
        assert_eq!(cfg(0.0).n_kept_modes(&lams), 3);
        assert_eq!(cfg(1e-4).n_kept_modes(&lams), 2);
        assert_eq!(cfg(0.75).n_kept_modes(&lams), 1);
        assert_eq!(cfg(10.0).n_kept_modes(&lams), 1, "at least one mode");
    }

    #[test]
    fn parse_config_str_all_forms() {
        use Chi0Sparsity::*;
        const INF: f64 = f64::INFINITY;
        assert_eq!(Chi0Sparsity::parse_config_str(None).unwrap(), Dense);
        assert_eq!(
            Chi0Sparsity::parse_config_str(Some("dense")).unwrap(),
            Dense
        );
        assert_eq!(
            Chi0Sparsity::parse_config_str(Some("boys")).unwrap(),
            BoysScreened {
                thresh: 1e-4,
                dist_cutoff: INF
            }
        );
        assert_eq!(
            Chi0Sparsity::parse_config_str(Some("boys:1e-3")).unwrap(),
            BoysScreened {
                thresh: 1e-3,
                dist_cutoff: INF
            }
        );
        // "auto" never screens, whatever cutoff it carries.
        for auto in [
            "auto",
            "auto:1",
            "auto:24:5e-4",
            "  AUTO ",
            "auto:24:5e-4@15",
        ] {
            assert_eq!(Chi0Sparsity::parse_config_str(Some(auto)).unwrap(), Dense);
        }
        assert!(Chi0Sparsity::parse_config_str(Some("auto:x")).is_err());
        assert!(Chi0Sparsity::parse_config_str(Some("auto:24:x")).is_err());
        assert!(Chi0Sparsity::parse_config_str(Some("auto:1:2:3")).is_err());
        assert!(Chi0Sparsity::parse_config_str(Some("frobnicate")).is_err());
        assert!(Chi0Sparsity::parse_config_str(Some("boys:nope")).is_err());
    }

    #[test]
    fn parse_config_str_distance_cutoff_suffix() {
        use Chi0Sparsity::*;
        // `@<radius>` sets dist_cutoff (Bohr).
        assert_eq!(
            Chi0Sparsity::parse_config_str(Some("boys@12")).unwrap(),
            BoysScreened {
                thresh: 1e-4,
                dist_cutoff: 12.0
            }
        );
        assert_eq!(
            Chi0Sparsity::parse_config_str(Some("boys:1e-3@8.5")).unwrap(),
            BoysScreened {
                thresh: 1e-3,
                dist_cutoff: 8.5
            }
        );
        // Bad radii and misplaced `@` error rather than silently defaulting.
        assert!(Chi0Sparsity::parse_config_str(Some("boys@nope")).is_err());
        assert!(Chi0Sparsity::parse_config_str(Some("boys@-3")).is_err());
        assert!(Chi0Sparsity::parse_config_str(Some("boys@0")).is_err());
        assert!(Chi0Sparsity::parse_config_str(Some("dense@10")).is_err());
        assert!(Chi0Sparsity::parse_config_str(Some("@10")).is_err());
    }

    #[test]
    fn quadrature_parse_config_str_all_forms() {
        use QuadratureScheme::*;
        let p = QuadratureScheme::parse_config_str;
        assert_eq!(p("elliptic").unwrap(), Elliptic);
        assert_eq!(p("gauss-legendre").unwrap(), GaussLegendre);
        assert_eq!(p("gl").unwrap(), GaussLegendre);
        assert_eq!(p("minimax").unwrap(), MiniMax);
        assert_eq!(p("mm").unwrap(), MiniMax);
        assert_eq!(p("chebyshev-tan").unwrap(), ChebyshevTan);
        assert_eq!(p("chebyshev").unwrap(), ChebyshevTan);
        assert_eq!(p("ct").unwrap(), ChebyshevTan);
        assert_eq!(p("  MiniMax ").unwrap(), MiniMax);
    }

    /// A typo'd scheme is an error, never another quadrature.
    #[test]
    fn quadrature_typo_errors_instead_of_silent_gauss_legendre() {
        assert!(QuadratureScheme::parse_config_str("minmax").is_err());
        assert!(QuadratureScheme::parse_config_str("cheby").is_err());
        assert!(QuadratureScheme::parse_config_str("frobnicate").is_err());
    }

    #[test]
    fn schemes_that_ignore_u0() {
        assert!(QuadratureScheme::GaussLegendre.honours_u0());
        assert!(QuadratureScheme::ChebyshevTan.honours_u0());
        assert!(!QuadratureScheme::MiniMax.honours_u0());
        assert!(!QuadratureScheme::Elliptic.honours_u0());
    }
}
