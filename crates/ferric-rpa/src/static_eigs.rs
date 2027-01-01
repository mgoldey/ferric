//! The eigenpairs of the static dielectric matrix `ε̃(0) = I + Π(0)`, which the
//! PDEP drivers truncate.
//!
//! Every driver asks for all `naux` pairs: an RI auxiliary set has 20 to 30
//! functions per atom, so a physical threshold keeps most modes, and one dense
//! `eigh` beats a subspace iteration at that fraction. The eigensolvers are in
//! `ferric_solve`; this module says how `ε̃(0)` is built.
//!
//! | route | `ε̃(0)` from |
//! |---|---|
//! | [`full_rank_static_eigs`] | one SYRK per χ₀ channel (the default) |
//! | [`operator_static_eigs`] | products with panels of the identity (Boys-screened χ₀) |
//! | [`projected_static_eigs`] | its projection on a subspace ([`Eigensolver::Projected`](crate::Eigensolver::Projected)) |
//!
//! Pairs are ordered by `|λ − 1|`, largest first: an eigenvalue 1 contributes
//! nothing to the correlation energy.

use crate::sternheimer::SYRK_SUM_BLOCK;
use ferric_core::FerricError;
use ferric_integrals::blas_threads::{opt_in_blas_threads, with_blas_threads};
use ferric_solve::{dense_from_operator, dense_symmetric, rayleigh_ritz, DensePairs};
use ferric_solve::{Projected, Wanted};
use ferric_tensors::grid::Grid;
use ndarray::{Array1, Array2};

/// Eigenpairs of a static dielectric matrix.
#[derive(Debug, Clone)]
#[must_use]
pub struct StaticEigs {
    /// Largest `|λ − 1|` first.
    pub eigenvalues: Vec<f64>,
    /// `naux × n`; column `k` belongs to `eigenvalues[k]`.
    pub eigenvectors: Array2<f64>,
    /// `Some` when the solve was confined to a subspace smaller than the
    /// auxiliary space. The pairs are then Ritz pairs of unknown error, fewer
    /// than were asked for.
    pub truncated: Option<Truncated>,
}

/// The subspace a truncated solve was confined to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Truncated {
    /// Vectors in it.
    pub space: usize,
    /// Dimension of the auxiliary space.
    pub naux: usize,
}

impl StaticEigs {
    fn exact(pairs: DensePairs) -> Self {
        Self {
            eigenvalues: pairs.eigenvalues,
            eigenvectors: pairs.vectors,
            truncated: None,
        }
    }

    /// Whether these are all the eigenpairs, to LAPACK's backward error.
    pub fn converged(&self) -> bool {
        self.truncated.is_none()
    }
}

/// All `naux` pairs, the most relevant first.
fn all(naux: usize) -> Wanted {
    Wanted::Farthest {
        centre: 1.0,
        count: naux,
    }
}

/// Columns the static eigensolve assembles at a time.
pub(crate) const ENV_PANEL: &str = "FERRIC_PDEP_PANEL";
/// The former name of [`ENV_PANEL`], read when that is not set.
pub(crate) const ENV_LEGACY_PANEL: &str = "FERRIC_LANCZOS_PANEL";

/// Identity columns an operator route takes at a time.
///
/// `FERRIC_PDEP_PANEL=N` (or its former name `FERRIC_LANCZOS_PANEL`) wins,
/// clamped to `[1, naux]`. Otherwise half the budget over the `(nov + naux)` doubles one column costs, when a budget was
/// set (`memory_budget_bytes` or a budget environment variable); a fixed 256
/// when it was not, because a detected or fallback budget guards the large
/// tensors and is no reason to widen this panel.
fn panel_width(naux: usize, nov: usize, memory_budget_bytes: Option<usize>) -> usize {
    // Read through ConfigVar for its parsing and messages; the clamp needs naux,
    // so it is applied here.
    static PANEL: ferric_core::config::ConfigVar<usize> = ferric_core::config::ConfigVar {
        env_name: ENV_PANEL,
        default: 0,
        parse: |s| s.trim().parse::<usize>().map_err(|e| e.to_string()),
        validate: ferric_core::config::accept_any,
    };
    let get = |k: &str| {
        use ferric_core::config::env_lookup;
        env_lookup(k).or_else(|| env_lookup(ENV_LEGACY_PANEL))
    };
    match PANEL.resolve(None, get) {
        Ok(r) if r.source == ferric_core::config::ConfigSource::Env => {
            return r.value.max(1).min(naux.max(1));
        }
        Ok(_) => {}
        Err(e) => eprintln!(
            "[config] {ENV_PANEL} (or {ENV_LEGACY_PANEL}): {e}; using budget-derived width"
        ),
    }
    let budget = ferric_core::memory::resolve_budget(memory_budget_bytes);
    if budget.explicit_bytes().is_none() {
        return 256.min(naux.max(1));
    }
    let per_column = nov.saturating_add(naux).saturating_mul(8).max(1);
    ferric_core::memory::plan::WidthRule::up_to(naux).width_within(budget.bytes / 2, per_column)
}

/// The full-rank static eigensolve of the closed-shell DENSE-χ₀ dielectric
/// `ε̃(0) = I + B S(0)² Bᵀ` (`S(0)² = 4/e_ia`): [`full_rank_static_eigs`] of
/// the one channel `(B, S(0))`.
pub fn full_rank_dense_static_eigs(
    b_ov: &Array2<f64>,
    (eps_occ, eps_vir): (&[f64], &[f64]),
    memory_budget_bytes: Option<usize>,
) -> Result<StaticEigs, FerricError> {
    assert_eq!(b_ov.ncols(), eps_occ.len() * eps_vir.len(), "b_ov width");
    let scale = crate::sternheimer::build_scale_factors(eps_occ, eps_vir, 0.0);
    full_rank_static_eigs(&[(b_ov, &scale)], memory_budget_bytes)
}

/// The full-rank static eigensolve of a dielectric
/// `ε̃(0) = I + Σ_c (B_c∘s_c)(B_c∘s_c)ᵀ` given as χ₀ channels `(B_c, s_c)`
/// (`B_c` is `naux × nov_c`, `s_c` the per-`ia` square root of the static χ₀
/// weight), assembled by one (panelled) SYRK per channel into one triangle.
///
/// The channels a caller passes, each with the operator it equals:
///
/// | dielectric | channels | operator |
/// |---|---|---|
/// | closed shell, dense χ₀ | `(B, √(4/e))` ([`full_rank_dense_static_eigs`]) | `sternheimer::dielectric_apply(.., 0)` |
/// | open shell, dense χ₀ | `(B_α, √(2/e_α))`, `(B_β, √(2/e_β))` | `sternheimer::dielectric_apply_unrestricted(.., 0)` |
/// | Laplace χ₀ (either) | `s² = p Σ_l w_l e^{−t_l e}` per spin | `laplace_chi0::dielectric_apply_laplace{,_unrestricted}(.., 0)` |
///
/// The scales come from [`crate::laplace_chi0::static_scale_factors`]. The
/// matrix is the operator's, to rounding, at no more than half the flops
/// (`1/n_quad` of that on the Laplace backend).
///
/// The SYRKs and the `eigh` run at the opt-in serial BLAS width
/// ([`ferric_integrals::blas_threads::opt_in_blas_threads`]; 1 on a rayon
/// worker). At `blas_threads = 1` the bits are thread-count independent.
///
/// Memory: beside the matrix and its eigenvectors, one `naux × w` scratch
/// shared by the channels: the `(nov + naux)·k` panel scratch `budget.rs`
/// charges for this stage (`nov = Σ_c nov_c`), in whole blocks of
/// [`SYRK_SUM_BLOCK`] columns when one fits.
///
/// # Panics
/// No channel, channels with different row counts, or a scale whose length
/// is not its channel's column count.
pub fn full_rank_static_eigs(
    channels: &[(&Array2<f64>, &Array1<f64>)],
    memory_budget_bytes: Option<usize>,
) -> Result<StaticEigs, FerricError> {
    let naux = channels
        .first()
        .expect("at least one chi0 channel")
        .0
        .nrows();
    let mut nov = 0usize;
    let mut widest = 1usize;
    for (b, s) in channels {
        assert_eq!(b.nrows(), naux, "every channel lives on the same aux basis");
        assert_eq!(b.ncols(), s.len(), "scale length must be the channel width");
        nov = nov.saturating_add(b.ncols());
        widest = widest.max(b.ncols());
    }
    let mut a = Array2::<f64>::zeros((naux, naux));
    if naux == 0 {
        return dense_symmetric(a, all(naux)).map(StaticEigs::exact);
    }
    with_blas_threads(opt_in_blas_threads(), || {
        let k = panel_width(naux, nov, memory_budget_bytes);
        // Whole blocks of the SYRK's sum, so the budget moves no bit.
        let w = Grid::new(widest, SYRK_SUM_BLOCK)
            .whole_or_less(k.saturating_mul(nov.saturating_add(naux)) / naux);
        if w < widest.min(SYRK_SUM_BLOCK) {
            ferric_core::memory::choices::record_narrowed(
                "PDEP static dielectric panel",
                format!("{w} of {widest} occupied-virtual columns"),
                ferric_core::memory::resolve_budget(memory_budget_bytes),
                format!("one block of its sum is {SYRK_SUM_BLOCK} columns"),
            );
        }
        let mut scratch = Array2::<f64>::zeros((naux, w));
        crate::sternheimer::dielectric_matrix_of_channels_into(channels, &mut scratch, &mut a);
        drop(scratch);
        dense_symmetric(a, all(naux)).map(StaticEigs::exact)
    })
}

/// The full-rank static eigensolve of the operator `matvec` (`V ↦ ε̃(0) V`),
/// assembled from its products with `panel` identity columns at a time.
///
/// Runs at `solver_blas_threads`, which covers `matvec`: one that opens a
/// rayon region must pin BLAS to 1 thread inside it, as
/// [`dielectric_apply_screened`](crate::sternheimer_sparse::dielectric_apply_screened)
/// does.
pub fn operator_static_eigs<F>(
    naux: usize,
    panel: usize,
    matvec: F,
) -> Result<StaticEigs, FerricError>
where
    F: Fn(&Array2<f64>) -> Array2<f64>,
{
    with_blas_threads(solver_blas_threads(), || {
        dense_from_operator(naux, panel, all(naux), |v| Ok(matvec(v))).map(StaticEigs::exact)
    })
}

/// The static eigensolve through projections only, `project` being
/// `V ↦ Vᵀ ε̃(0) V`, on a subspace of at most `max_vecs` vectors spanned by the
/// columns of `seed` and then unit vectors.
///
/// A projection gives no residual (its part inside the subspace is zero for
/// every Ritz pair), so nothing here tells how good a smaller subspace is: only
/// `max_vecs ≥ naux`, or no `seed`, gives the eigenpairs. A smaller one is
/// reported on stderr and marked [`StaticEigs::truncated`].
///
/// Threads as in [`operator_static_eigs`].
pub fn projected_static_eigs<F>(
    naux: usize,
    max_vecs: usize,
    seed: Option<Array2<f64>>,
    project: F,
) -> Result<StaticEigs, FerricError>
where
    F: Fn(&Array2<f64>) -> Array2<f64>,
{
    let (seed, space) = match seed {
        // A seed is never cut: `max_vecs` limits what is added to it.
        Some(s) => {
            let space = max_vecs.max(s.ncols());
            (s, space)
        }
        None => (Array2::zeros((naux, 0)), naux),
    };
    let solved = with_blas_threads(solver_blas_threads(), || {
        rayleigh_ritz(naux, space, all(naux), || Ok(seed), |v| Ok(project(v)))
    })?;
    Ok(match solved {
        Projected::Whole(pairs) => StaticEigs::exact(pairs),
        Projected::Truncated { pairs, space, dim } => {
            eprintln!(
                "warning: PDEP eigenpotentials and the RPA energy built on them are best-effort: \
                 the static eigensolve was confined to {space} of {dim} dimensions. Raise \
                 eigensolver_max_vecs to {dim}, or use the default eigensolver"
            );
            StaticEigs {
                truncated: Some(Truncated { space, naux: dim }),
                ..StaticEigs::exact(pairs)
            }
        }
    })
}

/// BLAS threads of the operator and projection routes.
///
/// `FERRIC_LANCZOS_BLAS_THREADS`, else the umbrella setting when one was given
/// (`[parallel] blas_threads`, `ferric.set_blas_threads`,
/// `FERRIC_BLAS_THREADS`), else 1: a threaded GEMM or `eigh` reorders its
/// sums, which moves last bits but not the accuracy. Not the umbrella's
/// pool-size default, because the caller's closure may open rayon regions. On a
/// rayon worker always 1.
fn solver_blas_threads() -> usize {
    solver_blas_threads_with(|k| std::env::var(k).ok())
}

/// [`solver_blas_threads`] with an injected environment: tests that set the real
/// one would race with the tests doing BLAS in the same process.
fn solver_blas_threads_with(get: impl Fn(&str) -> Option<String> + Copy) -> usize {
    if rayon::current_thread_index().is_some() {
        return 1;
    }
    // Not a ConfigVar: a value that does not parse falls through to the
    // umbrella setting, not to a default of its own.
    if let Some(n) = get("FERRIC_LANCZOS_BLAS_THREADS").and_then(|v| v.trim().parse().ok()) {
        return usize::max(n, 1);
    }
    ferric_integrals::blas_threads::resolve_serial_blas_threads(
        ferric_integrals::blas_threads::explicit_serial_blas_threads(),
        get,
        1,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::s;

    #[test]
    fn solver_blas_threads_defaults_to_one() {
        assert_eq!(solver_blas_threads_with(|_| None), 1);
    }

    #[test]
    fn solver_blas_threads_falls_back_to_umbrella() {
        let get = |k: &str| (k == "FERRIC_BLAS_THREADS").then(|| "5".to_string());
        assert_eq!(solver_blas_threads_with(get), 5);
    }

    #[test]
    fn solver_blas_threads_own_var_wins_over_umbrella() {
        let get = |k: &str| match k {
            "FERRIC_LANCZOS_BLAS_THREADS" => Some("2".to_string()),
            "FERRIC_BLAS_THREADS" => Some("5".to_string()),
            _ => None,
        };
        assert_eq!(
            solver_blas_threads_with(get),
            2,
            "the eigensolve's own var must win over the umbrella"
        );
    }

    #[test]
    fn solver_blas_threads_forces_one_inside_rayon_worker() {
        let get = |k: &str| (k == "FERRIC_LANCZOS_BLAS_THREADS").then(|| "4".to_string());
        assert_eq!(solver_blas_threads_with(get), 4);
        let inside = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(|| solver_blas_threads_with(get));
        assert_eq!(
            inside, 1,
            "rayon-worker guard must force 1 even with own var set"
        );
    }

    /// ANCHOR (R1): the SYRK assembly of the dense static dielectric gives
    /// the eigenpairs of the identity-panel operator route
    /// ([`operator_static_eigs`] over `sternheimer::dielectric_apply(.., 0)`),
    /// at full width and panelled (`FERRIC_PDEP_PANEL` narrows both
    /// routes' scratch). Eigenvalues to 1e-12 absolute in the same
    /// `|λ − 1|` order, eigenvectors to 1e-9 up to sign (gaps here are
    /// O(1e-2), so a rounding-level change in `A` moves them ~1e-13).
    ///
    /// Mutations seen to fail (applied, run, restored): the scale built at
    /// ω = 1 instead of 0; the panelled branch dropping the last `ia`
    /// column of `B` (fails only the panelled case).
    #[test]
    fn syrk_static_eigensolve_matches_the_operator_route() {
        let _env_guard = crate::TEST_BUDGET_ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let (eps_occ, eps_vir) = static_test_energies(5, 23, 0.0);
        let naux = 48usize;
        let b = static_test_b(naux, eps_occ.len() * eps_vir.len(), 0x1234_5678);
        for panel in [None, Some(3usize)] {
            let (got, want) = with_panel(panel, || {
                let want = operator_static_eigs(naux, panel.unwrap_or(naux), |v| {
                    crate::sternheimer::dielectric_apply(v, &b, &eps_occ, &eps_vir, 0.0)
                })
                .unwrap();
                let got = full_rank_dense_static_eigs(&b, (&eps_occ, &eps_vir), None).unwrap();
                (got, want)
            });
            assert_same_static_eigs(&got, &want, &format!("{panel:?}"));
        }
    }

    /// Orbital energies for the static-eigensolve anchors: `nocc` occupied
    /// and `nvir` virtual levels, both ascending, shifted by `shift`.
    fn static_test_energies(nocc: usize, nvir: usize, shift: f64) -> (Vec<f64>, Vec<f64>) {
        (
            (0..nocc).map(|i| -1.5 + shift + 0.2 * i as f64).collect(),
            (0..nvir).map(|a| 0.1 + shift + 0.13 * a as f64).collect(),
        )
    }

    /// A deterministic `naux × nov` pseudo-random `B` with entries in ±0.2.
    fn static_test_b(naux: usize, nov: usize, seed: u64) -> Array2<f64> {
        let mut state = seed;
        Array2::from_shape_fn((naux, nov), |_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            0.4 * (((state >> 33) as f64 / u32::MAX as f64) - 0.5)
        })
    }

    /// `f()` with `FERRIC_PDEP_PANEL` set to `panel` (unset for `None`),
    /// which narrows both the operator route's panel and the SYRK route's
    /// scratch.
    fn with_panel<T>(panel: Option<usize>, f: impl FnOnce() -> T) -> T {
        if let Some(p) = panel {
            // SAFETY: one test per process under nextest, which is how CI runs them.
            unsafe { std::env::set_var(ENV_PANEL, p.to_string()) };
        }
        let out = f();
        // SAFETY: one test per process under nextest, which is how CI runs them.
        unsafe { std::env::remove_var(ENV_PANEL) };
        out
    }

    /// The SYRK route's eigenpairs equal the operator route's: eigenvalues to
    /// 1e-12 absolute in the same `|λ − 1|` order, eigenvectors to 1e-9 up
    /// to sign.
    fn assert_same_static_eigs(got: &StaticEigs, want: &StaticEigs, tag: &str) {
        assert_eq!(got.eigenvalues.len(), want.eigenvalues.len(), "{tag}");
        for (k, (g, w)) in got.eigenvalues.iter().zip(&want.eigenvalues).enumerate() {
            assert!((g - w).abs() < 1e-12, "{tag} λ_{k}: {g:e} vs {w:e}");
            let (gv, wv) = (got.eigenvectors.column(k), want.eigenvectors.column(k));
            let sign = gv.dot(&wv).signum();
            let d = gv
                .iter()
                .zip(wv.iter())
                .fold(0.0_f64, |m, (x, y)| m.max((x - sign * y).abs()));
            assert!(d < 1e-9, "{tag} u_{k} differs by {d:e}");
        }
    }

    /// The first `n_keep` eigenvectors of each route (a truncated PDEP basis),
    /// handed to `energy_of`, give the same RPA correlation energy to 1e-10
    /// Ha; the energy is not vacuous (|E| > 1e-3).
    fn assert_same_truncated_energy(
        got: &StaticEigs,
        want: &StaticEigs,
        n_keep: usize,
        energy_of: impl Fn(&Array2<f64>) -> f64,
        tag: &str,
    ) {
        let keep = |r: &StaticEigs| r.eigenvectors.slice(s![.., ..n_keep]).to_owned();
        let (e_got, e_want) = (energy_of(&keep(got)), energy_of(&keep(want)));
        assert!(e_want.abs() > 1e-3, "{tag}: vacuous energy {e_want:e}");
        assert!(
            (e_got - e_want).abs() <= 1e-10,
            "{tag}: E = {e_got:.15} vs operator route {e_want:.15}"
        );
    }

    /// RPA correlation energy from per-frequency eigenvalues on the default
    /// range-free frequency quadrature.
    fn energy_from(eigs_at: impl Fn(&[f64]) -> Array2<f64>) -> f64 {
        let grid =
            crate::quadrature::build_quadrature(&crate::config::QuadratureConfig::default(), &[])
                .unwrap();
        crate::energy::rpa_correlation_energy(&grid.weights, &eigs_at(&grid.freqs))
    }

    /// ANCHOR (open shell): the spin-summed `ε̃_U(0) = I + Π_α + Π_β` by one
    /// SYRK per spin ([`full_rank_static_eigs`] with prefactor-2 channels)
    /// has the eigenpairs of the operator route
    /// (`sternheimer::dielectric_apply_unrestricted(.., 0)`), full width and
    /// panelled; the U-PDEP energy in a truncated basis (32 of 48 modes) is
    /// the same to 1e-10 Ha. The spins differ in `nocc`, `nvir` and levels,
    /// so a swapped or doubled spin block cannot pass.
    ///
    /// Mutations seen to fail (applied, run, restored): the β channel given
    /// the α scale (wrong spin block); the shared panel loop skipping one
    /// `ia` column per panel (dropped column; fails the panelled case).
    #[test]
    fn syrk_static_eigensolve_matches_the_open_shell_operator_route() {
        use crate::channel::RpaChannel;
        use crate::laplace_chi0::static_scale_factors;
        let _env_guard = crate::TEST_BUDGET_ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let naux = 48usize;
        let (eo_a, ev_a) = static_test_energies(5, 23, 0.0);
        let (eo_b, ev_b) = static_test_energies(4, 24, 0.07);
        let b_a = static_test_b(naux, eo_a.len() * ev_a.len(), 0x1234_5678);
        let b_b = static_test_b(naux, eo_b.len() * ev_b.len(), 0x8765_4321);
        let (chan_a, chan_b) = (
            RpaChannel::new(&b_a, &eo_a, &ev_a),
            RpaChannel::new(&b_b, &eo_b, &ev_b),
        );
        let s_a = static_scale_factors(&eo_a, &ev_a, 2.0, None);
        let s_b = static_scale_factors(&eo_b, &ev_b, 2.0, None);
        for panel in [None, Some(3usize)] {
            let (got, want) = with_panel(panel, || {
                let want = operator_static_eigs(naux, panel.unwrap_or(naux), |v| {
                    crate::sternheimer::dielectric_apply_unrestricted(v, &chan_a, &chan_b, 0.0)
                })
                .unwrap();
                let got = full_rank_static_eigs(&[(&b_a, &s_a), (&b_b, &s_b)], None).unwrap();
                (got, want)
            });
            let tag = format!("open shell {panel:?}");
            assert_same_static_eigs(&got, &want, &tag);
            assert_same_truncated_energy(
                &got,
                &want,
                32,
                |v| {
                    energy_from(|f| {
                        crate::energy::eval_eigenvalues_at_frequencies_unrestricted(
                            v, &chan_a, &chan_b, f,
                        )
                        .unwrap()
                    })
                },
                &tag,
            );
        }
    }

    /// ANCHOR (Laplace χ₀ backend): the static Laplace dielectric by one SYRK
    /// of `B∘s`, `s² = p Σ_l w_l e^{−t_l e}`
    /// ([`crate::laplace_chi0::static_scale_factors`]), has the eigenpairs of
    /// the operator route (one GEMM per Laplace node,
    /// `laplace_chi0::dielectric_apply_laplace{,_unrestricted}(.., 0)`),
    /// closed and open shell, full width and panelled; the Laplace-backend
    /// energy in a truncated basis (32 of 48 modes) is the same to 1e-10 Ha.
    ///
    /// Artifact check: the 7-node Laplace static matrix differs from the
    /// dense one by far more than 1e-12 here (asserted), so a route that
    /// silently took the dense scale would fail.
    ///
    /// Mutation seen to fail (applied, run, restored): the node sum built
    /// with `e^{−t_l e / 2}` (the half exponent of the per-node square-root
    /// factor the matrix kernel uses).
    #[test]
    fn syrk_static_eigensolve_matches_the_laplace_operator_route() {
        use crate::channel::RpaChannel;
        use crate::laplace_chi0::{
            build_laplace_for_gaps, dielectric_apply_laplace,
            dielectric_apply_laplace_unrestricted, static_scale_factors,
        };
        let _env_guard = crate::TEST_BUDGET_ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let naux = 48usize;
        let (eo, ev) = static_test_energies(5, 23, 0.0);
        let b = static_test_b(naux, eo.len() * ev.len(), 0x1234_5678);
        let q = build_laplace_for_gaps(&eo, &ev, 7).unwrap();
        let s = static_scale_factors(&eo, &ev, 4.0, Some(&q));
        let dense = static_scale_factors(&eo, &ev, 4.0, None);
        let gap = s
            .iter()
            .zip(dense.iter())
            .fold(0.0_f64, |m, (x, y)| m.max((x * x - y * y).abs()));
        assert!(
            gap > 1e-9,
            "Laplace and dense static kernels coincide ({gap:e})"
        );
        for panel in [None, Some(3usize)] {
            let (got, want) = with_panel(panel, || {
                let want = operator_static_eigs(naux, panel.unwrap_or(naux), |v| {
                    dielectric_apply_laplace(v, &b, &eo, &ev, 0.0, &q)
                })
                .unwrap();
                let got = full_rank_static_eigs(&[(&b, &s)], None).unwrap();
                (got, want)
            });
            let tag = format!("Laplace closed shell {panel:?}");
            assert_same_static_eigs(&got, &want, &tag);
            assert_same_truncated_energy(
                &got,
                &want,
                32,
                |v| {
                    energy_from(|f| {
                        crate::energy::eval_eigenvalues_at_frequencies_laplace(
                            v,
                            &b,
                            &eo,
                            &ev,
                            f,
                            &q,
                            crate::energy::PanelAllowance::Unbudgeted,
                        )
                        .unwrap()
                    })
                },
                &tag,
            );
        }

        let (eo_b, ev_b) = static_test_energies(4, 24, 0.07);
        let b_b = static_test_b(naux, eo_b.len() * ev_b.len(), 0x8765_4321);
        let q_b = build_laplace_for_gaps(&eo_b, &ev_b, 7).unwrap();
        let (chan_a, chan_b) = (
            RpaChannel::new(&b, &eo, &ev),
            RpaChannel::new(&b_b, &eo_b, &ev_b),
        );
        let s_a = static_scale_factors(&eo, &ev, 2.0, Some(&q));
        let s_b = static_scale_factors(&eo_b, &ev_b, 2.0, Some(&q_b));
        for panel in [None, Some(3usize)] {
            let (got, want) = with_panel(panel, || {
                let want = operator_static_eigs(naux, panel.unwrap_or(naux), |v| {
                    dielectric_apply_laplace_unrestricted(v, &chan_a, &q, &chan_b, &q_b, 0.0)
                })
                .unwrap();
                let got = full_rank_static_eigs(&[(&b, &s_a), (&b_b, &s_b)], None).unwrap();
                (got, want)
            });
            let tag = format!("Laplace open shell {panel:?}");
            assert_same_static_eigs(&got, &want, &tag);
            assert_same_truncated_energy(
                &got,
                &want,
                32,
                |v| {
                    energy_from(|f| {
                        crate::energy::eval_eigenvalues_at_frequencies_laplace_unrestricted(
                            v,
                            &chan_a,
                            &q,
                            &chan_b,
                            &q_b,
                            f,
                            crate::energy::PanelAllowance::Unbudgeted,
                        )
                        .unwrap()
                    })
                },
                &tag,
            );
        }
    }

    /// A negative Laplace weight is refused, not turned into a NaN scale.
    #[test]
    fn static_laplace_scale_refuses_a_negative_weight() {
        let (eo, ev) = static_test_energies(2, 3, 0.0);
        let (gap, width) = (ev[0] - eo[1], ev[2] - eo[0]);
        let mut q = ferric_quadrature::LaplaceQuadrature::new(3, gap, width).unwrap();
        q.weights[1] = -q.weights[1];
        assert!(crate::laplace_chi0::LaplaceKernel::new(vec![(1.0, q)]).is_err());
    }

    /// Regression: a caller-supplied explicit
    /// budget (e.g. a TOML `[memory] budget_gb`, threaded through
    /// `full_rank_static_eigs`) must reach `panel_width`;
    /// counting only an environment-variable-sourced budget as "explicit"
    /// would pin the panel to the fixed 256-column default regardless of what a
    /// TOML/kwarg budget requests. This does not read/set any process env var
    /// (would race with the other env-sensitive tests in this file) —  it
    /// tests purely that passing `Some(explicit_bytes)` changes the resolved
    /// panel width relative to `None`, at a big enough naux/nov that the
    /// legacy 256-column default and a budget-derived width can actually
    /// differ.
    #[test]
    fn panel_width_honors_explicit_budget_argument() {
        // This test's "no explicit-or-env budget" branch asserts the
        // default 256-column panel, which requires NO budget-family env var
        // (FERRIC_MEM_BUDGET_GB / FERRIC_PDEP_PANEL / legacy vars) set
        // anywhere in the process. Other tests in this crate (ao_rpa,
        // rs_mp2_rpa) mutate those
        // process-global vars; without this lock this test intermittently
        // saw a stale env value from a concurrently-running test and failed
        // (observed twice under parallel `cargo test`). See
        // TEST_BUDGET_ENV_LOCK's doc in lib.rs.
        let _env_guard = crate::TEST_BUDGET_ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());

        // The lock alone is NOT enough: a Mutex serialises threads within one
        // PROCESS, and nextest is process-per-test. See BudgetEnvCleared's doc
        // in lib.rs for the measurement (986 vs 256 under ci.yml's
        // FERRIC_MEM_BUDGET_GB=3) and why this must be enforced, not hoped for.
        let _restore = crate::BudgetEnvCleared::new();

        let naux = 4000;
        let nov = 200_000;

        // No explicit budget, no env var set: legacy fixed 256-column default.
        let default_panel = panel_width(naux, nov, None);
        assert_eq!(
            default_panel, 256,
            "with no explicit-or-env budget, panel width must stay at the legacy 256 default"
        );

        // A tiny explicit budget must shrink the panel well below 256 (proves
        // the explicit value is actually reaching the budget-derived branch,
        // not silently falling through to the 256 default as it did before
        // the fix).
        let tiny_budget_bytes = 4 * 1024 * 1024; // 4 MiB
        let tiny_panel = panel_width(naux, nov, Some(tiny_budget_bytes));
        assert!(
            tiny_panel < default_panel,
            "an explicit 4 MiB budget should yield a panel narrower than the 256-col default, \
             got {tiny_panel} (default was {default_panel})"
        );
        assert!(tiny_panel >= 1, "panel width must never be zero");

        // A generous explicit budget must widen the panel beyond 256 (proves
        // the explicit path isn't just clamping down, it genuinely scales
        // with the supplied budget in both directions).
        let generous_budget_bytes = 8usize * 1024 * 1024 * 1024; // 8 GiB
        let generous_panel = panel_width(naux, nov, Some(generous_budget_bytes));
        assert!(
            generous_panel > default_panel,
            "an explicit 8 GiB budget should yield a panel wider than the 256-col default, \
             got {generous_panel} (default was {default_panel})"
        );
        assert!(
            generous_panel <= naux,
            "panel width must never exceed naux, got {generous_panel} for naux={naux}"
        );
    }

    /// The panel variable's former name still works, and the present one wins.
    #[test]
    fn panel_width_reads_both_names_of_its_variable() {
        let _env_guard = crate::TEST_BUDGET_ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let _restore = crate::BudgetEnvCleared::new();
        // SAFETY: one test per process under nextest, which is how CI runs them.
        unsafe { std::env::set_var(ENV_LEGACY_PANEL, "7") };
        assert_eq!(panel_width(100, 1000, None), 7);
        // SAFETY: one test per process under nextest, which is how CI runs them.
        unsafe { std::env::set_var(ENV_PANEL, "9") };
        assert_eq!(panel_width(100, 1000, None), 9);
        // SAFETY: one test per process under nextest, which is how CI runs them.
        unsafe { std::env::remove_var(ENV_LEGACY_PANEL) };
        // SAFETY: one test per process under nextest, which is how CI runs them.
        unsafe { std::env::remove_var(ENV_PANEL) };
        assert_eq!(panel_width(100, 1000, None), 100);
    }

    /// `Eigensolver::Projected` gives the eigenpairs only on the whole space, and
    /// says so. On a smaller one every residual inside the subspace is zero, so a
    /// residual test passes there whatever the error.
    ///
    /// Catches: fewer pairs than the auxiliary space has reported as converged.
    #[test]
    fn a_projection_on_part_of_the_space_is_not_converged() {
        let _env_guard = crate::TEST_BUDGET_ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let (eps_occ, eps_vir) = static_test_energies(5, 23, 0.0);
        let naux = 48usize;
        let b = static_test_b(naux, eps_occ.len() * eps_vir.len(), 0x1234_5678);
        let want = full_rank_dense_static_eigs(&b, (&eps_occ, &eps_vir), None).unwrap();
        let project =
            |v: &Array2<f64>| crate::sternheimer::dielectric_matrix(v, &b, &eps_occ, &eps_vir, 0.0);
        let seed = || Some(static_test_b(naux, 6, 99));
        for (max_vecs, seed) in [(3, None), (naux, seed()), (3 * naux, seed())] {
            let got = projected_static_eigs(naux, max_vecs, seed, project).unwrap();
            assert!(got.converged(), "{max_vecs}");
            assert_same_static_eigs(&got, &want, &format!("max_vecs {max_vecs}"));
        }
        for (max_vecs, space) in [(20, 20), (3, 6)] {
            let got = projected_static_eigs(naux, max_vecs, seed(), project).unwrap();
            assert!(!got.converged());
            assert_eq!(got.truncated, Some(Truncated { space, naux }));
            assert_eq!(got.eigenvalues.len(), space);
            assert!(want.eigenvalues[0] - got.eigenvalues[0] > 1e-6, "vacuous");
        }
    }
}
