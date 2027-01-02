//! Double-hybrid runs: wB97X-L-V, B2PLYP and DSD-PBEP86.

use crate::config::Config;
use crate::dispersion::DispersionCorrection;
use crate::error::CliError;
use crate::methods::PreScf;
use crate::mp2::{correlation_aux, correlation_aux_name};
use crate::scf::{print_and_note_certificate, print_rsh_lr, scf_certificate_stamped};
use crate::scf_setup::log_jk_path;
use ferric_cc::double_hybrid::{run_wb97x_l_v_on, DoubleHybridConfig};
use ferric_cc::CcConfig;
use ferric_core::basis;
use ferric_core::basis::BasisSet;
use ferric_core::mol::Molecule;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_mp2::double_hybrid::{mp2_double_hybrid_on, u_mp2_double_hybrid_on, DoubleHybridKind};
use ferric_scf::rhf::RhfConfig;
use ferric_scf::uhf::solve_uhf;
use ferric_scf::PreparedSystem;

/// `method.kind = "wb97x-l-v"`. The ωB97X-L-V double hybrid.
///
/// Unlike every other correlated arm, this one converges its own Kohn-Sham
/// reference: [`run_wb97x_l_v`] forces `xc = "wB97X-L-V"` and drives
/// `ksdft_ladder` itself, then computes the SR-LinLCCD(hh) correction on those
/// frozen orbitals. It hard-errors on an unconverged reference — that guard is
/// deliberate (an unconverged KS density yields a plausible-looking but
/// meaningless correlation energy), so it is surfaced as a fatal error here
/// rather than downgraded to a warning.
///
/// λ and ω default to the published values (0.6 and 0.1 Bohr⁻¹) carried by
/// `DoubleHybridConfig::default()`; `[dft] lambda` / `[dft] omega` override
/// them individually, so an omitted key always yields the published parameter.
pub(crate) fn run_wb97x_l_v_arm(
    cfg: &Config,
    sys: &PreparedSystem,
    bs: &BasisSet,
    rhf_config: &RhfConfig,
    budget_bytes: Option<usize>,
) -> Result<(), CliError> {
    let (mol, prep) = (sys.mol(), sys.basis());
    let (aux_name, dfbs) = correlation_aux(cfg, sys)?;
    // Start from the published defaults and OVERRIDE only what the user set, so
    // an omitted `[dft] lambda`/`omega` gives the paper's parameter rather than
    // a zero from a `..Default::default()`-less struct literal.
    let mut dh_cfg = DoubleHybridConfig {
        cc: CcConfig {
            frozen_core: cfg.mp2.frozen_core.resolve(mol),
            memory_budget_bytes: budget_bytes,
            ..DoubleHybridConfig::default().cc
        },
        ..Default::default()
    };
    if let Some(lambda) = cfg.dft.lambda {
        dh_cfg.lambda = lambda;
    }
    if let Some(omega) = cfg.dft.omega {
        dh_cfg.omega = omega;
    }
    if let Some(f) = cfg.dft.functional.as_deref() {
        // `run_wb97x_l_v` overwrites `xc` unconditionally. Say so rather than
        // letting a user believe `[dft] functional = "PBE"` did anything.
        if !f.eq_ignore_ascii_case("wB97X-L-V") {
            eprintln!(
                "warning: [dft] functional = \"{f}\" is ignored for method.kind = \"wb97x-l-v\"; \
                 the double hybrid always converges its own wB97X-L-V reference"
            );
        }
    }
    // `ref_cfg` is the reference config of the ladder rung that converged:
    // the functional itself, the default for an omitted aux key, and that rung's
    // level shift or smearing, which the certificate must record.
    let (dh, ks, ref_cfg) = run_wb97x_l_v_on(&dfbs, rhf_config, &dh_cfg)?;
    println!(
        "wB97X-L-V/{} (aux: {}, lambda={:.4}, omega={:.4} Bohr^-1) on {}",
        bs.name, aux_name, dh.lambda, dh.omega, cfg.molecule.xyz
    );
    println!("  nbasis       = {}", prep.nbasis());
    println!("  SCF iters    = {}", ks.iterations);
    // The reference reads `[scf] rsh_lr_*` (it is a range-separated RKS).
    print_rsh_lr(&ks);
    // Components are printed separately on purpose: the DFT and WFT halves have
    // very different reliability characteristics, and one collapsed number makes
    // a bad SCF indistinguishable from a bad amplitude solve.
    println!("  E_KS         = {:.10} Hartree", dh.e_ks);
    println!("  E_c LinLCCD  = {:.10} Hartree", dh.e_c_wft);
    println!("  lambda*E_c   = {:.10} Hartree", dh.e_c_scaled);
    println!("  Total        = {:.10} Hartree", dh.total_energy);
    let reference = ferric_scf::certificate::with_scf_envelope(
        scf_certificate_stamped(mol, &ks, &ref_cfg, None),
        mol,
        &ks,
        &ref_cfg,
        bs,
    );
    print_and_note_certificate(&ferric_cc::certificate::wb97x_l_v_certificate(
        &reference, &aux_name, &dh_cfg,
    ));
    Ok(())
}

/// `method.kind = "b2plyp"` or `"dsd-pbep86"`. MP2-based double hybrids.
///
/// Like wB97X-L-V, these converge their own KS reference (the SCF functional
/// is baked into the double-hybrid definition), then add scaled RI-MP2
/// correlation. Returns early — must not fall through to the generic SCF path.
pub(crate) fn run_mp2_double_hybrid_arm(
    run: PreScf<'_>,
    base_kind: DoubleHybridKind,
) -> Result<(), CliError> {
    let PreScf {
        cfg,
        sys,
        bs,
        rhf_config,
        budget_bytes,
    } = run;
    let method = cfg.method.kind.as_str();
    let (mol, prep) = (sys.mol(), sys.basis());
    // `[dft] dispersion = "d3bj"` selects the published D3(BJ) set of this
    // double hybrid: B2PLYP keeps its coefficients, DSD-PBEP86 switches to the
    // refit set (0.69 HF, 0.31 PBE, 0.44 P86, c_os 0.52, c_ss 0.22). Already
    // validated by `refuse_dispersion_without_ks`.
    let d3bj = cfg.double_hybrid_d3bj().map_err(CliError::msg)?;
    let dh_kind = if d3bj {
        base_kind.with_d3bj()
    } else {
        base_kind
    };
    let aux_name = correlation_aux_name(&cfg.mp2.auxbasis, sys.basis_set(), sys.mol());
    let aux_bs = basis::bundled(aux_name)?;
    let dfbs = sys.prepare_aux(&aux_bs)?;

    warn_ignored_dh_functional(cfg, method, base_kind, dh_kind);
    // `rhf_config.df_*_aux` already carry `[scf] df_j_aux`/`df_k_aux` through
    // the shared spelling parser (`""`/"exact"/"none"/"off" -> the `""`
    // no-fit sentinel, a name -> that aux); an omitted key is exact.
    let mut ks_cfg = rhf_config.clone();
    ks_cfg.xc = Some(dh_kind.xc_name().to_string());
    log_jk_path(&ks_cfg);

    let open_shell = mol.multiplicity > 1;
    // From here `ks_cfg` is the config of the ladder rung that converged.
    let (ks, ks_cfg) = solve_double_hybrid_reference(sys, &ks_cfg, method)?;

    let mut mp2_cfg = dh_kind.mp2_config();
    mp2_cfg.frozen_core = cfg.mp2.frozen_core.resolve(mol);
    mp2_cfg.memory_budget_bytes = budget_bytes;

    let dh = if open_shell {
        u_mp2_double_hybrid_on(&dfbs, &ks, &mp2_cfg)
    } else {
        mp2_double_hybrid_on(&dfbs, &ks, &mp2_cfg)
    };
    let r = dh?;
    let dispersion = double_hybrid_d3bj_correction(dh_kind, mol)?;
    let e_total = r.total_energy + dispersion.as_ref().map_or(0.0, |d| d.energy);
    print_double_hybrid_result(
        cfg,
        mol,
        bs,
        prep,
        &DhPrint {
            method,
            d3bj,
            aux_name,
            open_shell,
            iterations: ks.iterations,
            r: &r,
            dispersion: dispersion.as_ref(),
            e_total,
        },
    );
    // The RKS anchor's envelope (elements, basis, functional) describes the
    // plain Kohn-Sham solver, not this functional: each double hybrid's own
    // anchor covers its Kohn-Sham half and carries its own envelope below.
    let scf_cert = scf_certificate_stamped(mol, &ks, &ks_cfg, dispersion.as_ref());
    let cert = ferric_mp2::certificate::mp2_double_hybrid_certificate(
        method, &scf_cert, aux_name, &mp2_cfg,
    );
    for line in double_hybrid_notices(method, d3bj, open_shell) {
        eprintln!("[warning] {line}");
    }
    print_and_note_certificate(&ferric_core::certificate::with_anchor_envelope(
        cert,
        dh_kind.anchor_name(),
        mol,
        bs,
        Some(&aux_bs),
    ));
    Ok(())
}

/// Warn when `[dft] functional` names something other than the double hybrid's
/// own functional: the double hybrid always converges its own reference, so a
/// different one is overridden -- say so rather than let the user believe it
/// did anything (the same courtesy as the wb97x-l-v arm).
fn warn_ignored_dh_functional(
    cfg: &Config,
    method: &str,
    base_kind: DoubleHybridKind,
    dh_kind: DoubleHybridKind,
) {
    if let Some(f) = cfg.dft.functional.as_deref() {
        if !f.eq_ignore_ascii_case(dh_kind.xc_name())
            && !f.eq_ignore_ascii_case(base_kind.xc_name())
        {
            eprintln!(
                "warning: [dft] functional = \"{f}\" is ignored for method.kind = \"{method}\"; \
                 the double hybrid always converges its own {} reference",
                dh_kind.xc_name()
            );
        }
    }
}

/// The double hybrid's own Kohn-Sham reference. An open-shell molecule runs a
/// UKS (`solve_uhf` with the functional set, as `kind = "uhf"` + `[dft]
/// functional` does); a closed shell takes the RKS ladder. An unconverged SCF
/// is an error.
fn solve_double_hybrid_reference(
    sys: &PreparedSystem,
    ks_cfg: &RhfConfig,
    method: &str,
) -> Result<(ferric_scf::result::ScfResult, RhfConfig), CliError> {
    let (ctx, mol, prep, bounds) = (sys.ctx(), sys.mol(), sys.basis(), sys.bounds());
    let (ks, reached) = if mol.multiplicity > 1 {
        log_jk_path(ks_cfg);
        let ks = solve_uhf(ctx, mol, prep, bounds, ks_cfg).map_err(|e| {
            CliError::msg(format!(
                "UKS reference for method.kind = \"{method}\" failed: {e}"
            ))
        })?;
        (ks, ks_cfg.clone())
    } else {
        let (lr, reached) = ferric_scf::ladder::solve_ksdft_ladder(ctx, mol, prep, bounds, ks_cfg)?;
        (lr.result, reached)
    };
    if !ks.converged {
        return Err(CliError::msg(format!(
            "{} SCF did not converge after {} iterations",
            method, ks.iterations
        )));
    }
    Ok((ks, reached))
}

/// The D3(BJ) term of a D3 double-hybrid set: a geometry sum with the set's
/// published damping row; `None` for a set without one.
fn double_hybrid_d3bj_correction(
    kind: DoubleHybridKind,
    mol: &Molecule,
) -> Result<Option<DispersionCorrection>, CliError> {
    kind.d3bj_functional()
        .map(|functional| {
            ferric_d3::d3bj_params_for_functional(functional)
                .and_then(|params| ferric_d3::d3bj_energy_for_molecule(mol, &params))
                .map(|energy| DispersionCorrection {
                    model: "D3(BJ)",
                    params: functional.to_string(),
                    energy,
                    mbd: None,
                })
                .map_err(|e| CliError::msg(format!("[dft] dispersion: {e}")))
        })
        .transpose()
}

/// What `print_double_hybrid_result` prints.
struct DhPrint<'a> {
    method: &'a str,
    d3bj: bool,
    aux_name: &'a str,
    open_shell: bool,
    iterations: usize,
    r: &'a ferric_mp2::double_hybrid::Mp2DoubleHybridResult,
    dispersion: Option<&'a DispersionCorrection>,
    e_total: f64,
}

fn print_double_hybrid_result(
    cfg: &Config,
    mol: &Molecule,
    bs: &BasisSet,
    prep: &PreparedBasis,
    p: &DhPrint<'_>,
) {
    let r = p.r;
    println!(
        "{}{}/{} (aux: {}) on {}",
        p.method.to_uppercase(),
        if p.d3bj { "-D3(BJ)" } else { "" },
        bs.name,
        p.aux_name,
        cfg.molecule.xyz
    );
    if p.open_shell {
        println!(
            "  reference    = UKS (mult = {}, spin components: E_OS = alpha-beta, E_SS = \
             alpha-alpha + beta-beta)",
            mol.multiplicity
        );
    }
    println!("  nbasis       = {}", prep.nbasis());
    println!("  SCF iters    = {}", p.iterations);
    println!("  E_KS         = {:.10} Hartree", r.e_ks);
    println!("  E_OS (raw)   = {:.10} Hartree", r.spin_components.e_os);
    println!("  E_SS (raw)   = {:.10} Hartree", r.spin_components.e_ss);
    println!(
        "  scaled corr  = {:.10} Hartree (c_os={}, c_ss={})",
        r.e_corr_scaled, r.c_os, r.c_ss
    );
    if let Some(d) = p.dispersion {
        println!(
            "  E_disp       = {:.10} Hartree ({} with {} parameters)",
            d.energy, d.model, d.params
        );
    }
    println!("  Total        = {:.10} Hartree", p.e_total);
}

/// Run-time notices for `b2plyp` and `dsd-pbep86`. Each closed-shell energy
/// is Proven against PySCF at the settings of its `validation_*_pyscf.rs`
/// (see `site/src/reference/validation.md`); the default KS grid is not one of
/// those settings. The quoted shifts are the last recorded output of
/// `default_grid_and_ri_j_storage_shift_the_total` in those tests; run it again
/// after a change of the default grid or fit and update them here. `d3bj` names the D3(BJ) set, and
/// `open_shell` a UKS reference, whose evidence is the small-molecule
/// comparison of `validation_udh_pyscf.rs`. Not a
/// `warning` of the method table, which is reserved for kinds that are not Proven.
fn double_hybrid_notices(method: &str, d3bj: bool, open_shell: bool) -> Vec<String> {
    let (parameters, shift) = match (method, d3bj) {
        ("b2plyp", false) => (
            "Grimme's 2006 set (0.53 HF, 0.47 B88, 0.73 LYP, 0.27 PT2)".to_string(),
            "5.9e-5",
        ),
        ("b2plyp", true) => (
            "Grimme's 2006 set (0.53 HF, 0.47 B88, 0.73 LYP, 0.27 PT2) plus D3(BJ) with the \
             B2PLYP row of Goerigk and Grimme 2011"
                .to_string(),
            "5.9e-5",
        ),
        (_, false) => (
            "the no-dispersion set of Kozuch and Martin 2013 (0.72 HF, 0.28 PBE, 0.44 P86, \
             c_os = 0.51, c_ss = 0.36); the 2011 DSD-PBEP86-D2 set is not available"
                .to_string(),
            "4.6e-5",
        ),
        (_, true) => (
            "the D3(BJ) refit set of Kozuch and Martin 2013 (0.69 HF, 0.31 PBE, 0.44 P86, \
             c_os = 0.52, c_ss = 0.22, D3(BJ) s6 = 0.48, a1 = 0, s8 = 0, a2 = 5.6); the 2011 \
             DSD-PBEP86-D2 set is not available"
                .to_string(),
            "4.6e-5",
        ),
    };
    let scope = if open_shell {
        "The UKS reference is validated against PySCF on small radicals (see \
         validation_udh_pyscf.rs); the closed-shell grid and storage shifts are not measured \
         for it."
    } else {
        "The energy is validated against PySCF on the flat (75, 110) Becke grid; the finer \
         default grid (75, 302 pruned, SSF partition) shifts the total by up to {shift} Ha on \
         the validation systems, a figure taken with the former f32 RI-J storage, which \
         accounts for about 1e-6 Ha of it."
    };
    let scope = scope.replace("{shift}", shift);
    vec![format!(
        "{method}: {scope} The parameters are {parameters}; no benchmark of {method} against \
         experiment or a larger basis is claimed."
    )]
}
