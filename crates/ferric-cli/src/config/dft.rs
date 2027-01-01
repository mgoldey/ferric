//! `[dft]`: the functional's grid, and the dispersion correction it asks for.

use serde::Deserialize;

#[derive(Deserialize, Default, Clone)]
#[serde(deny_unknown_fields)]
pub struct DftCfg {
    /// XC functional name: "LDA", "PBE", "B3LYP", "HSE06-V", or any libxc name.
    pub functional: Option<String>,
    /// Double-hybrid adiabatic-connection parameter λ scaling the WFT
    /// correlation (ωB97X-L-V, paper eqn 27). `None` → the published value
    /// carried by `DoubleHybridConfig::default()` (0.6). Only read by
    /// `method.kind = "wb97x-l-v"`.
    pub lambda: Option<f64>,
    /// Double-hybrid range-separation parameter ω in Bohr⁻¹. `None` → the
    /// published value carried by `DoubleHybridConfig::default()` (0.1).
    /// Only read by `method.kind = "wb97x-l-v"`.
    pub omega: Option<f64>,
    /// Angular-grid pruning scheme for the main DFT grid.
    ///
    ///   omitted            — `nwchem-radial` (the production grid; see
    ///                        `AtomicGridConfig::production`).
    ///   `"none"`           — flat grid, every radial shell at the full
    ///                        Lebedev order (with `grid_weight_cut = 0`, the
    ///                        pre-production default exactly).
    ///   `"nwchem"`         — NWChem-style 5-region angular pruning. Removes
    ///                        ~23% of grid points at 75x110 for a live-SCF
    ///                        energy shift well inside the PySCF reference
    ///                        tolerances (see
    ///                        `ferric-dft/tests/grid_prune_live_scf.rs`).
    ///   `"nwchem-radial"`  — `nwchem` plus fewer radial shells on H/He/Li-Ne.
    ///   `"defgrid1"`..`"defgrid3"` — ORCA DEFGRIDs (fix their own sizes).
    ///
    /// Unknown values are a hard error (`PruneScheme::parse_config_str`).
    ///
    /// Applies to the main grid ONLY — the VV10/NLC grid stays unpruned,
    /// because pruning has no valid table at its 50x50 angular order.
    ///
    /// Optimize / frequency runs differentiate the pruned energy they
    /// converged (the XC grid-response term is built on the pruned grid).
    pub grid_prune: Option<String>,
    /// Radial points per atom on the MAIN DFT grid. Omitted = the library
    /// default (`AtomicGridConfig::for_functional`: 75, or 150 for a meta-GGA).
    /// Must be > 0. Same meaning
    /// as the Python `grid_radial=` kwarg.
    ///
    /// Optimize / frequency runs use the same grid for the analytic XC
    /// gradient as for the energy.
    pub grid_radial: Option<usize>,
    /// Lebedev order (angular points per radial shell) on the MAIN DFT grid.
    /// Omitted = the library default (302, or 434 for a meta-GGA). Must be a supported Lebedev order
    /// (`ferric_dft::prune::SUPPORTED_LEBEDEV_ORDERS`); anything else is an
    /// error here rather than a panic inside the grid build.
    pub grid_angular: Option<usize>,
    /// Grid weight cutoff on the MAIN DFT grid (ORCA's `WeightCut`): drop every
    /// grid point whose final weight (radial x angular x Becke partition) has
    /// `|w| < grid_weight_cut`. Omitted = the production cutoff,
    /// `ferric_dft::grid::DEFAULT_WEIGHT_CUT` (1e-14); `0` turns it off. Must
    /// be finite and `>= 0` (anything else is an error). Same meaning as the
    /// Python `grid_weight_cut=` kwarg.
    ///
    /// Optimize / frequency runs differentiate the cut energy they converged
    /// (the XC grid-response term drops the same points). Applies to the main
    /// grid only; the VV10/NLC grid is uncut.
    pub grid_weight_cut: Option<f64>,
    /// Atomic partition of the MAIN DFT grid: `"ssf"` (Stratmann-Scuseria-Frisch,
    /// the default) or `"becke"` (Becke 1988, the default before Dec 2026;
    /// `"stratmann"` is accepted for `"ssf"`). Omitted = the production
    /// partition, `ferric_dft::grid::DEFAULT_PARTITION`. Unknown values are a
    /// hard error. Both use Becke's atomic-size adjustment; they differ in the
    /// cell smoothing, by about the grid's own quadrature error (see
    /// `AtomicGridConfig::partition`). Optimize / frequency runs differentiate
    /// the partition they converged. Same as the Python `grid_partition=` kwarg.
    pub grid_partition: Option<String>,
    /// Empirical dispersion correction to ADD to the SCF energy.
    ///
    ///   omitted / absent  — no correction. The reported energy is the plain
    ///                       KS-DFT energy, exactly as before this key existed.
    ///   `"d3bj"`          — Grimme D3(BJ), using the damping parameters
    ///                       published for `functional`.
    ///   `"d3bj(<name>)"`  — D3(BJ) using `<name>`'s published parameters
    ///                       instead, for when ferric's XC name and the D3
    ///                       fit's name differ (e.g. a libxc spelling).
    ///   `"mbd"`           — MBD@rsSCS on Hirshfeld volumes of the SCF
    ///                       density, with the β published for `functional`
    ///                       (PBE 0.83, PBE0 0.85, HSE06 0.85).
    ///   `"mbd(<name>)"`   — MBD@rsSCS with `<name>`'s published β.
    ///
    /// Unknown values are a hard error, and so is a functional with no
    /// published D3(BJ) fit or MBD β: the correction is FITTED per functional, so
    /// substituting another one's parameters would silently change the answer.
    /// There is deliberately no "off" value that reports a 0.0 correction --
    /// absent means absent.
    pub dispersion: Option<String>,
}

impl DftCfg {
    /// True when any main-grid SIZE key is set (`grid_radial`/`grid_angular`).
    pub fn sets_grid_size(&self) -> bool {
        self.grid_radial.is_some() || self.grid_angular.is_some()
    }

    /// Whether any main-grid key (`grid_radial`, `grid_angular`,
    /// `grid_prune`, `grid_weight_cut`, `grid_partition`) is set.
    pub fn sets_any_grid_key(&self) -> bool {
        self.sets_grid_size()
            || self.grid_prune.is_some()
            || self.grid_weight_cut.is_some()
            || self.grid_partition.is_some()
    }

    /// `[dft] grid_partition`, strictly parsed: `Ok(None)` when unset (the
    /// caller then keeps the production partition), the scheme when set, and an
    /// error for any other value.
    pub fn grid_partition(&self) -> Result<Option<ferric_dft::becke::PartitionScheme>, String> {
        self.grid_partition
            .as_deref()
            .map(|p| {
                ferric_dft::becke::PartitionScheme::parse_config_str(p)
                    .map_err(|e| format!("[dft] grid_partition: {e}"))
            })
            .transpose()
    }

    /// `[dft] grid_weight_cut`, strictly checked: `Ok(None)` when unset (the
    /// caller then keeps the production cutoff) or `0` (off), `Ok(Some(cut))`
    /// for a finite `cut > 0`, and an error for a negative, NaN or infinite
    /// value (never silently "off").
    pub fn grid_weight_cut(&self) -> Result<Option<f64>, String> {
        match self.grid_weight_cut {
            None => Ok(None),
            Some(c) if c.is_finite() && c >= 0.0 => Ok((c > 0.0).then_some(c)),
            Some(c) => Err(format!(
                "[dft] grid_weight_cut = {c} is invalid: it must be a finite number >= 0 \
                 (e.g. 1e-14; omitted = the 1e-14 default, 0 = no cutoff)"
            )),
        }
    }

    /// The main KS grid for `RhfConfig::dft_grid`, from `grid_radial` /
    /// `grid_angular` and an already-parsed `grid_prune` scheme.
    ///
    /// `[dft] grid_weight_cut` (see [`Self::grid_weight_cut`]) sets the
    /// config's `weight_cut`.
    ///
    /// All unset returns `None`: the default grid of the run's functional `xc`
    /// (`AtomicGridConfig::for_functional`: 150x434 for a meta-GGA, else
    /// 75x302; nwchem-radial, 1e-14 weight cutoff), which every KS path
    /// resolves `None` to. Any one set
    /// materialises an explicit config: unset sizes from that grid, and an
    /// unset `grid_prune` / `grid_weight_cut` keeps its scheme / cutoff
    /// (`AtomicGridConfig::production_sized`; `"none"` / `0` turn them off).
    /// Mirrors the Python `resolve_dft_grid` (same checks, same defaults), so
    /// `[dft] grid_radial = 99` and `grid_radial=99` build the same grid.
    pub fn grid_config(
        &self,
        prune: Option<ferric_dft::prune::PruneScheme>,
        xc: Option<&str>,
    ) -> Result<Option<ferric_dft::grid::AtomicGridConfig>, String> {
        let weight_cut = self.grid_weight_cut()?;
        self.refuse_sizes_with_defgrid(prune)?;
        if !self.sets_any_grid_key() {
            return Ok(None);
        }
        self.explicit_grid(prune, weight_cut, xc).map(Some)
    }

    /// The explicit grid [`Self::grid_config`] builds once any grid key is
    /// set: unset sizes from the default grid of `xc`, and an unset `grid_prune` /
    /// `grid_weight_cut` keeps the production scheme / cutoff at that size.
    fn explicit_grid(
        &self,
        prune: Option<ferric_dft::prune::PruneScheme>,
        weight_cut: Option<f64>,
        xc: Option<&str>,
    ) -> Result<ferric_dft::grid::AtomicGridConfig, String> {
        let default = ferric_dft::grid::AtomicGridConfig::for_functional(xc);
        let n_radial = self.grid_radial.unwrap_or(default.n_radial);
        let n_angular = self.grid_angular.unwrap_or(default.n_angular);
        let sized = ferric_dft::grid::AtomicGridConfig::production_sized(n_radial, n_angular);
        let prune = self.grid_prune.as_ref().map_or(sized.prune, |_| prune);
        let weight_cut = self
            .grid_weight_cut
            .map_or(sized.weight_cut, |_| weight_cut);
        let partition = self.grid_partition()?.unwrap_or(sized.partition);
        validate_grid_sizes(n_radial, n_angular, prune)?;
        Ok(ferric_dft::grid::AtomicGridConfig {
            n_radial,
            n_angular,
            prune,
            weight_cut,
            partition,
        })
    }

    /// `grid_prune = "defgrid1/2/3"` fixes both grid sizes, so an explicit
    /// `grid_radial` / `grid_angular` beside it is an error, not ignored.
    fn refuse_sizes_with_defgrid(
        &self,
        prune: Option<ferric_dft::prune::PruneScheme>,
    ) -> Result<(), String> {
        let defgrid = matches!(prune, Some(ferric_dft::prune::PruneScheme::DefGrid(_)));
        if defgrid && (self.grid_radial.is_some() || self.grid_angular.is_some()) {
            return Err(
                "[dft] grid_prune = \"defgrid1/2/3\" fixes the radial and angular \
                        grid; remove grid_radial / grid_angular"
                    .to_string(),
            );
        }
        Ok(())
    }
}

/// The checks every explicit `[dft]` grid passes: a positive radial count, a
/// supported Lebedev order, and a prune scheme that has a table for it.
fn validate_grid_sizes(
    n_radial: usize,
    n_angular: usize,
    prune: Option<ferric_dft::prune::PruneScheme>,
) -> Result<(), String> {
    use ferric_dft::prune::{validate_xc_scheme, SUPPORTED_LEBEDEV_ORDERS};
    if n_radial == 0 {
        return Err("[dft] grid_radial must be > 0".to_string());
    }
    if !SUPPORTED_LEBEDEV_ORDERS.contains(&n_angular) {
        return Err(format!(
            "[dft] grid_angular = {n_angular} is not a supported Lebedev order \
             (supported: {SUPPORTED_LEBEDEV_ORDERS:?})"
        ));
    }
    if let Some(scheme) = prune {
        validate_xc_scheme(scheme, n_angular).map_err(|e| format!("[dft] grid_prune: {e}"))?;
    }
    Ok(())
}

/// What `[dft] dispersion` asked for, after strict parsing.
#[derive(Debug, Clone, PartialEq)]
pub enum DispersionRequest {
    /// D3(BJ) with the named functional's published damping parameters.
    D3Bj { functional: String },
    /// MBD@rsSCS (Ambrosetti et al., JCP 140, 18A508 (2014)) with the named
    /// functional's published range-separation β. Parsing guarantees β exists
    /// for `functional` (see [`ferric_rpa::dispersion::mbd_rsscs_beta_for_functional`]).
    Mbd { functional: String },
}

/// Every accepted `[dft] dispersion` spelling, for error messages.
const DISPERSION_SPELLINGS: &str =
    "\"d3bj\", \"d3(bj)\", \"d3bj(<functional>)\", \"mbd\" or \"mbd(<functional>)\"";

impl DispersionRequest {
    /// Parse the `[dft] dispersion` value.
    ///
    /// `xc` is the functional being run, used when the value does not name one
    /// explicitly. Strict by this config's convention: an unknown value is an
    /// error, never a silent no-op. For MBD the functional must have a
    /// published β; an unlisted one is an error here, never a default β.
    pub fn parse_config_str(s: &str, xc: Option<&str>) -> Result<Self, ferric_core::FerricError> {
        let v = s.trim();
        let lower = v.to_ascii_lowercase();
        let d3 = |f: &str| -> Result<Self, ferric_core::FerricError> {
            Ok(DispersionRequest::D3Bj {
                functional: f.to_string(),
            })
        };
        let mbd = |f: &str| -> Result<Self, ferric_core::FerricError> {
            ferric_rpa::dispersion::mbd_rsscs_beta_for_functional(f).map_err(|e| {
                ferric_core::FerricError::General(format!("[dft] dispersion = {v:?}: {e}"))
            })?;
            Ok(DispersionRequest::Mbd {
                functional: f.to_string(),
            })
        };
        let running = |spelling: &str, example: &str| {
            xc.ok_or_else(|| {
                ferric_core::FerricError::General(format!(
                    "[dft] dispersion = \"{spelling}\" needs [dft] functional to know which \
                     parameters to use, or name one explicitly as \"{example}\"."
                ))
            })
        };
        if lower == "d3bj" || lower == "d3(bj)" {
            return d3(running("d3bj", "d3bj(pbe)")?);
        }
        if lower == "mbd" {
            return mbd(running("mbd", "mbd(pbe)")?);
        }
        let named = |prefix: &str| -> Result<Option<String>, ferric_core::FerricError> {
            match lower.strip_prefix(prefix).and_then(|r| r.strip_suffix(')')) {
                None => Ok(None),
                Some(rest) if rest.trim().is_empty() => Err(ferric_core::FerricError::General(
                    format!("[dft] dispersion = \"{prefix})\" names no functional"),
                )),
                Some(rest) => Ok(Some(rest.trim().to_string())),
            }
        };
        if let Some(f) = named("d3bj(")? {
            return d3(&f);
        }
        if let Some(f) = named("mbd(")? {
            return mbd(&f);
        }
        Err(ferric_core::FerricError::General(format!(
            "unknown [dft] dispersion value {v:?}; expected {DISPERSION_SPELLINGS}. \
             Omit the key entirely for no dispersion correction -- there is no value \
             that means \"compute zero\"."
        )))
    }
}
