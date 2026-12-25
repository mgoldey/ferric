//! What a checkpoint must match, and what happens when it does not.

use super::{Checkpoint, CheckpointError, FinalState, FORMAT_VERSION};
use crate::basis2::GuessBasis;
use crate::result::{ScfExit, Spin};
use crate::rhf::RhfConfig;
use ferric_core::basis::{BasisSet, Shell};
use ferric_core::ecp::{EcpDef, EcpShell, EcpTerm};
use ferric_core::mol::{Atom, Molecule};
use ferric_integrals::operator::Operator;
use ndarray::Array2;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

/// How a mismatch in a field is treated; see the table in the module docs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FieldClass {
    /// Atoms, basis data, ECP, charge, multiplicity, spin kind: the matrices mean
    /// nothing against a different one of these.
    Structure,
    /// Nuclear positions. Compared bitwise.
    Coordinates,
    /// What the electrons feel besides the nuclei.
    Environment,
    /// Which state and functional the SCF solves for.
    Method,
    /// How J, K and the integrals are built: same state, different numbers.
    Route,
    /// Which converged state the iteration lands in. These look like solver
    /// settings but are not path-only: all three of these runs report
    /// `converged = true` for UHF N2+/6-31G (review of this module, 2026-10-31):
    /// default -108.289540, hcore guess -107.937501, `trah_trigger = 0.1`
    /// -108.318684. A field stays here until it is measured to be path-only.
    StateSelecting,
}

/// One compared field. `value` is canonical text, compared exactly.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IdentityField {
    /// Field key, e.g. `spin`, `nao`, `basis[Z=8]`, or a `RhfConfig` field
    /// name; fields are matched across files by this key.
    pub name: String,
    /// How a mismatch in this field is treated.
    pub class: FieldClass,
    /// Canonical text of the value; basis, ECP, density and other bulky data
    /// enter as FNV-1a hashes of explicit text or bytes.
    pub value: String,
}

/// Which build produced a file. Passed in by the caller because the
/// `ferric-build-info` crate is deliberately not a dependency of this one.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BuildStamp {
    /// Package version string; shown in messages, not used to decide whether
    /// two builds are the same.
    pub version: String,
    /// Source commit hash, `None` when unknown. Two stamps are the same build
    /// only when both commits are known and equal.
    pub commit: Option<String>,
    /// Whether the working tree had uncommitted changes, `None` when unknown.
    /// Only `Some(false)` on both sides counts as the same build.
    pub dirty: Option<bool>,
}

impl BuildStamp {
    /// Provably the same source: the same known commit, clean on both sides. Two
    /// dirty trees on one commit can hold different code, so they do not qualify.
    fn same_build(&self, other: &Self) -> bool {
        self.commit.is_some()
            && self.commit == other.commit
            && self.dirty == Some(false)
            && other.dirty == Some(false)
    }
}

impl std::fmt::Display for BuildStamp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let commit = self.commit.as_deref().unwrap_or("unknown commit");
        let state = match self.dirty {
            Some(false) => "clean",
            Some(true) => "dirty",
            None => "unknown state",
        };
        write!(f, "{} {commit} {state}", self.version)
    }
}

/// The calculation a file belongs to, or the one about to run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScfIdentity {
    /// Every compared field except coordinates and the two convergence
    /// thresholds, in construction order.
    pub fields: Vec<IdentityField>,
    /// Bohr, atom order. Not in `fields` because a guess reports the max shift.
    pub coords_bohr: Vec<[f64; 3]>,
    /// `RhfConfig::energy_conv`. A skip requires the file's value to be no
    /// larger than the current one; a guess ignores it.
    pub energy_conv: f64,
    /// `RhfConfig::density_conv`, compared like `energy_conv`.
    pub density_conv: f64,
    /// `RhfConfig::density_max_conv` of the calculation about to run. Not
    /// stored: a file's own gate and its achieved `dp_max` are in its
    /// convergence report, which a skip compares against this.
    #[serde(skip)]
    pub density_max_conv: Option<f64>,
    /// Number of AO basis functions for this molecule and basis (spherical
    /// `2l+1` or Cartesian `(l+1)(l+2)/2` per shell); fixes the matrix shapes.
    pub nao: usize,
    /// For messages only: the data decides, so an alias of the same basis passes.
    pub basis_name: String,
}

fn field(out: &mut Vec<IdentityField>, name: &str, class: FieldClass, value: String) {
    out.push(IdentityField {
        name: name.to_string(),
        class,
        value,
    });
}

/// 64-bit FNV-1a state: dependency-free and stable across Rust releases.
pub(super) struct Fnv(pub(super) u64);

impl Fnv {
    pub(super) fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
    pub(super) fn update(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
}

fn hash_text(text: &str) -> u64 {
    let mut h = Fnv::new();
    h.update(text.as_bytes());
    h.0
}

fn bits(values: &[f64]) -> String {
    values
        .iter()
        .map(|v| format!("{:016x}", v.to_bits()))
        .collect::<Vec<_>>()
        .join(",")
}

/// One element's shells, in load order, which is AO order.
fn shells_text(shells: &[Shell]) -> String {
    let mut s = String::new();
    for shell in shells {
        let Shell {
            l,
            pure,
            exponents,
            coefficients,
        } = shell;
        let _ = writeln!(
            s,
            "l={l} pure={pure} exp={} coef={}",
            bits(exponents),
            bits(coefficients)
        );
    }
    s
}

fn ecp_text(ecp: &EcpDef) -> String {
    let EcpDef { n_core, shells } = ecp;
    let mut s = format!("n_core={n_core}\n");
    for shell in shells {
        let EcpShell {
            angular_momentum,
            terms,
        } = shell;
        let _ = write!(s, "l={angular_momentum}");
        for term in terms {
            let EcpTerm { coef, r_exp, gexp } = term;
            let _ = write!(s, " ({},{r_exp},{})", bits(&[*coef]), bits(&[*gexp]));
        }
        s.push('\n');
    }
    s
}

fn shell_nao(shell: &Shell) -> usize {
    let l = shell.l as usize;
    if shell.pure {
        2 * l + 1
    } else {
        (l + 1) * (l + 2) / 2
    }
}

/// Elements of the molecule only, ascending: what else the basis covers cannot
/// change this calculation, and neither can its map's iteration order.
fn basis_fields(
    mol: &Molecule,
    basis: &BasisSet,
    out: &mut Vec<IdentityField>,
) -> Result<usize, CheckpointError> {
    let BasisSet {
        name,
        shells: _,
        ecps: _,
    } = basis;
    let elements: BTreeSet<i32> = mol.atoms.iter().map(|a| a.z).collect();
    let mut nao_of = BTreeMap::new();
    for &z in &elements {
        let shells = basis.for_element(z).ok_or_else(|| {
            CheckpointError::Format(format!("basis {name:?} has no shells for Z={z}"))
        })?;
        nao_of.insert(z, shells.iter().map(shell_nao).sum::<usize>());
        let text = shells_text(shells);
        let value = format!("shells={} fnv={:016x}", shells.len(), hash_text(&text));
        field(out, &format!("basis[Z={z}]"), FieldClass::Structure, value);
        if let Some(ecp) = basis.ecp_for_element(z) {
            let value = format!("{:016x}", hash_text(&ecp_text(ecp)));
            field(out, &format!("ecp[Z={z}]"), FieldClass::Structure, value);
        }
    }
    Ok(mol.atoms.iter().map(|a| nao_of[&a.z]).sum())
}

fn molecule_fields(mol: &Molecule, out: &mut Vec<IdentityField>) -> Vec<[f64; 3]> {
    let Molecule {
        atoms,
        charge,
        multiplicity,
    } = mol;
    let mut atom_text = String::new();
    let mut coords = Vec::with_capacity(atoms.len());
    for atom in atoms {
        // `symbol` is a label for `z`, which decides.
        let Atom {
            symbol: _,
            z,
            x,
            y,
            zpos,
            ghost,
            n_core_ecp,
        } = atom;
        let _ = write!(atom_text, "{z}:{ghost}:{n_core_ecp};");
        coords.push([*x, *y, *zpos]);
    }
    field(out, "atoms", FieldClass::Structure, atom_text);
    field(out, "charge", FieldClass::Structure, charge.to_string());
    field(
        out,
        "multiplicity",
        FieldClass::Structure,
        multiplicity.to_string(),
    );
    coords
}

/// `guess_basis` holds a `BasisSet`, whose `{:?}` order changes per process, so
/// it gets the same explicit text as the target basis, for all its elements.
fn guess_basis_value(guess: &GuessBasis) -> String {
    let GuessBasis { basis, projection } = guess;
    let mut text = String::new();
    for z in basis.elements() {
        let _ = writeln!(text, "Z={z}");
        text.push_str(&shells_text(basis.for_element(z).unwrap_or_default()));
        if let Some(ecp) = basis.ecp_for_element(z) {
            text.push_str(&ecp_text(ecp));
        }
    }
    format!("{projection:?} fnv={:016x}", hash_text(&text))
}

/// By content in logical order, so memory layout does not count.
fn density_value(density: &Array2<f64>) -> String {
    let mut h = Fnv::new();
    for v in density {
        h.update(&v.to_le_bytes());
    }
    format!("shape={:?} fnv={:016x}", density.shape(), h.0)
}

/// Classify every `RhfConfig` field. No `..`: a new field does not compile until
/// it appears here. Values use `{:?}`, which is deterministic for the types it is
/// used on because none holds a map (`full_config` in the tests populates them
/// across processes), and prints an f64 so that it round-trips, sign of zero
/// included. `guess_basis` does hold maps, and has its own text.
///
/// Returns `(energy_conv, density_conv)`, which are compared by inequality.
fn config_fields(config: &RhfConfig, out: &mut Vec<IdentityField>) -> (f64, f64) {
    let RhfConfig {
        energy_conv,
        density_conv,
        // What the electrons feel.
        external_potential,
        cosmo,
        pcm,
        polarizable,
        // Which state and functional.
        xc,
        xc_omega,
        dft_grid,
        nlc_grid,
        smearing_sigma,
        symmetry,
        irrep_nelec,
        fractional_occ,
        scf_stability_descent,
        rohf_occupation_guard,
        mom_after_iter,
        mom_reference,
        constraints,
        cdft_lambda_tol,
        cdft_lambda_init,
        cdft_stability_descent,
        relativistic,
        // How J, K and the integrals are built.
        k_builder,
        cosx,
        df_j_aux,
        df_k_aux,
        ri_j_precision,
        ri_j_task,
        ri_k_precision,
        integral_thresh,
        integral_thresh_named,
        screening,
        rsh_sr_exchange,
        rsh_lr_exchange,
        rsh_lr_anchor,
        rsh_sr_ace,
        eri,
        gc_rotation,
        ri_k_local,
        ri_k_local_aux,
        jk_digest,
        gc_kernel,
        // Which converged state the iteration lands in: see `StateSelecting`. Only
        // `use_sad_guess` and `trah_trigger` have a measured difference. The rest
        // are here because nothing shows them to be path-only.
        use_sad_guess,
        uhf_mix_beta_frontier,
        init_guess_density,
        guess_basis,
        trah_trigger,
        trah,
        newton_trigger,
        ah_trigger,
        aurora,
        diis_flavor,
        diis_size,
        diis_switch_thresh,
        level_shift,
        meta_gga_auto_level_shift,
        // Unchecked. Stop rules decide when an iteration ends, and the exit gate
        // judges where it ended. The rest are resources.
        max_iter: _,
        stall_window: _,
        density_conv_fallback: _,
        density_max_conv: _,
        divergence_tol: _,
        cdft_max_outer: _,
        three_index_budget_bytes: _,
        jk_storage: _,
        verbose: _,
        // Asks for a post-SCF diagnostic, whose absence on a restored result reads
        // "not checked".
        check_stability: _,
        // How hard the eigensolve behind a verdict tries.
        stability_limits: _,
        // A hand-off slot for the gradient that follows: moves no number.
        raw_handoff: _,
        // A record the solver writes of the route it took: moves no number.
        eri_route: _,
    } = config;
    // An empty potential is the same physics as none: every consumer treats it as
    // a no-op, and QM/MM with no MM atoms produces either.
    let external = external_potential.as_ref().filter(|p| !p.is_empty());
    let environment = [
        ("external_potential", format!("{external:?}")),
        ("cosmo", format!("{cosmo:?}")),
        ("pcm", format!("{pcm:?}")),
        ("polarizable", format!("{polarizable:?}")),
    ];
    let method = [
        ("xc", format!("{xc:?}")),
        ("xc_omega", format!("{xc_omega:?}")),
        (
            "dft_grid",
            format!("{:?}", stated_grid(xc.as_deref(), dft_grid)),
        ),
        ("nlc_grid", format!("{nlc_grid:?}")),
        ("smearing_sigma", format!("{smearing_sigma:?}")),
        ("symmetry", format!("{symmetry:?}")),
        ("irrep_nelec", format!("{irrep_nelec:?}")),
        ("fractional_occ", format!("{fractional_occ:?}")),
        (
            "scf_stability_descent",
            format!("{scf_stability_descent:?}"),
        ),
        (
            "rohf_occupation_guard",
            format!("{rohf_occupation_guard:?}"),
        ),
        ("mom_after_iter", format!("{mom_after_iter:?}")),
        ("mom_reference", format!("{mom_reference:?}")),
        ("constraints", format!("{constraints:?}")),
        ("cdft_lambda_tol", format!("{cdft_lambda_tol:?}")),
        ("cdft_lambda_init", format!("{cdft_lambda_init:?}")),
        (
            "cdft_stability_descent",
            format!("{cdft_stability_descent:?}"),
        ),
        // The core Hamiltonian (X2C-1e or T + V).
        ("relativistic", format!("{relativistic:?}")),
    ];
    let route = [
        // The spelling's Debug (`Some("cosx")`), as when the field was a
        // string, so identities written before the enum still match.
        (
            "k_builder",
            format!("{:?}", k_builder.map(crate::options::KBuilderKind::as_str)),
        ),
        ("cosx", format!("{cosx:?}")),
        ("df_j_aux", aux_identity(df_j_aux.as_ref())),
        ("df_k_aux", aux_identity(df_k_aux.as_ref())),
        ("ri_j_precision", format!("{ri_j_precision:?}")),
        // The task label.
        ("ri_j_task", format!("{ri_j_task:?}")),
        // As requested (like the aux names): resolving it would read the GPU
        // mode, which has its own field.
        ("ri_k_precision", format!("{ri_k_precision:?}")),
        ("integral_thresh", format!("{integral_thresh:?}")),
        // A named threshold holds for the last build too, which is otherwise
        // tighter. Written only when named.
        ("integral_thresh_named", integral_thresh_named.to_string()),
        ("screening", format!("{screening:?}")),
        ("rsh_sr_exchange", format!("{rsh_sr_exchange:?}")),
        ("rsh_lr_exchange", format!("{rsh_lr_exchange:?}")),
        // The anchor changes which density the exact long-range exchange is
        // built at, and the reported energy is exact rather than fitted.
        ("rsh_lr_anchor", format!("{rsh_lr_anchor:?}")),
        // The refresh interval decides which Fock matrices are built with a
        // frozen short-range operator, so which converged state is reached
        // (to the gate) and which builds are exact.
        ("rsh_sr_ace", format!("{rsh_sr_ace:?}")),
        // In-core and direct J/K differ in the last bits (summation order and
        // the screening the direct builder applies).
        ("eri", format!("{eri:?}")),
        // The direct J/K builder's contraction rotation moves cc-pVXZ
        // energies by up to ~1e-11 Ha (screening noise; `tests/gc_rotation.rs`).
        ("gc_rotation", format!("{gc_rotation:?}")),
        // The pair-major RI-K local route (`df_pair::local`): its tolerance
        // bounds each K build's exchange-energy error, so another tolerance
        // is another K. Recorded resolved (config, then `FERRIC_RI_K_LOCAL`,
        // then `off`), written only when on, so a default file reads in a
        // build from before the field (which ran the dense route, `off`).
        ("ri_k_local", ri_k_local_value(*ri_k_local)),
        // Nearby auxiliary fits (`df_k_nearby`): another fit at the same
        // tolerance, so another K. Recorded resolved and only when on, as
        // `ri_k_local` is.
        (
            "ri_k_local_aux",
            ri_k_local_aux_value(*ri_k_local_aux, *ri_k_local),
        ),
        // The direct J/K digest moves energies by about 1e-12 Ha (summation
        // order; `quartet_scatter::JkDigest`). Recorded resolved (config,
        // then `FERRIC_JK_DIGEST`, then `pair`), so the variable needs no
        // entry of its own. A file written before the field existed ran the
        // legacy digest (`ABSENT_IN_OLDER_FILES`).
        (
            "jk_digest",
            crate::quartet_scatter::JkDigest::resolved_label(*jk_digest),
        ),
        // The rotated walk's shared-primitive kernel moves energies by about
        // 1e-12 Ha (other integrals for the low-l classes;
        // `direct_jk::gc_kernel`). Recorded resolved (config, then
        // `FERRIC_GC_KERNEL`, then `auto`); a file written before the field
        // existed ran without it (`ABSENT_IN_OLDER_FILES`).
        (
            "gc_kernel",
            crate::direct_jk::GcKernel::resolved_label(*gc_kernel),
        ),
    ];
    let state_selecting = [
        ("use_sad_guess", format!("{use_sad_guess:?}")),
        (
            "uhf_mix_beta_frontier",
            format!("{uhf_mix_beta_frontier:?}"),
        ),
        (
            "init_guess_density",
            format!("{:?}", init_guess_density.as_ref().map(density_value)),
        ),
        (
            "guess_basis",
            format!("{:?}", guess_basis.as_ref().map(guess_basis_value)),
        ),
        ("trah_trigger", format!("{trah_trigger:?}")),
        ("trah", format!("{trah:?}")),
        ("newton_trigger", format!("{newton_trigger:?}")),
        ("ah_trigger", format!("{ah_trigger:?}")),
        ("aurora", format!("{aurora:?}")),
        ("diis_flavor", format!("{diis_flavor:?}")),
        ("diis_size", format!("{diis_size:?}")),
        ("diis_switch_thresh", format!("{diis_switch_thresh:?}")),
        ("level_shift", format!("{level_shift:?}")),
        (
            "meta_gga_auto_level_shift",
            format!("{meta_gga_auto_level_shift:?}"),
        ),
    ];
    for (class, group) in [
        (FieldClass::Environment, &environment[..]),
        (FieldClass::Method, &method[..]),
        (FieldClass::Route, &route[..]),
        (FieldClass::StateSelecting, &state_selecting[..]),
    ] {
        for (name, value) in group.iter().filter(|(n, v)| !omitted_at_default(n, v)) {
            field(out, name, class, value.clone());
        }
    }
    (*energy_conv, *density_conv)
}

/// The recorded `ri_k_local`: the tolerance the run's pair-major K uses
/// (config, else `FERRIC_RI_K_LOCAL`, else `off`). A malformed variable keeps
/// its raw text (the SCF itself refuses it).
/// The main grid the identity states: the setting, except that an unset one is
/// written out where the functional's default is not the production grid
/// (a meta-GGA). A file from before meta-GGAs had their own default says
/// `None` and so does not match one.
fn stated_grid(
    xc: Option<&str>,
    set: &Option<ferric_dft::grid::AtomicGridConfig>,
) -> Option<ferric_dft::grid::AtomicGridConfig> {
    set.clone().or_else(|| {
        xc.is_some_and(ferric_dft::grid::is_meta_gga)
            .then(ferric_dft::grid::AtomicGridConfig::meta_gga)
    })
}

fn ri_k_local_value(config: Option<f64>) -> String {
    match crate::df_pair::local::resolve_local_tol(config) {
        Ok(tol) => crate::df_pair::local::LocalTol(tol).to_string(),
        Err(_) => std::env::var("FERRIC_RI_K_LOCAL").unwrap_or_default(),
    }
}

/// The recorded `ri_k_local_aux`: `on` when the config or
/// `FERRIC_RI_K_LOCAL_AUX` asks for nearby auxiliary fits, else `off`. A
/// setting the SCF refuses keeps the variable's raw text.
fn ri_k_local_aux_value(aux: Option<bool>, tol: Option<f64>) -> String {
    match crate::df_k_nearby::resolve_nearby_tol(aux, tol) {
        Ok(Some(_)) => "on".into(),
        Ok(None) => "off".into(),
        Err(_) => format!(
            "refused: {aux:?} {}",
            std::env::var("FERRIC_RI_K_LOCAL_AUX").unwrap_or_default()
        ),
    }
}

/// The `k_builder` value of a run that names LinK.
const LINK_NAMED: &str = "Some(\"link\")";

/// What development builds between v0.1.0rc15 and the next release appended to
/// a `jk_digest` neither the config nor `FERRIC_JK_DIGEST` named. Read only.
const JK_DIGEST_UNSET: &str = " (unset)";

impl ScfIdentity {
    /// Restate the identity of a file from a development build in which an
    /// unset `k_builder` could run LinK: `link_ran` is that file's record that
    /// it did. Such a file is the run that names `k_builder = "link"`, so it
    /// compares as one; any other file's unset `k_builder` ran the direct
    /// builder, as it does now. The `(unset)` mark on the digest only told the
    /// two apart and is dropped.
    pub(super) fn name_defaulted_link(&mut self, link_ran: bool) {
        for f in &mut self.fields {
            if f.name == "jk_digest" {
                if let Some(digest) = f.value.strip_suffix(JK_DIGEST_UNSET) {
                    f.value = digest.to_string();
                }
            } else if link_ran && f.name == "k_builder" {
                f.value = LINK_NAMED.to_string();
            }
        }
    }
}

/// Fields a file written before they existed lacks, with the value that file
/// was computed under: the comparison reads the absent field as that value.
/// `jk_digest`: every earlier build ran the 8-fold scatter, `legacy`;
/// `gc_kernel`: every earlier build ran libint throughout, `off`;
/// `rsh_sr_exchange`: every earlier build fitted both bands, `Fitted`;
/// `rsh_lr_exchange` / `rsh_lr_anchor`: every earlier build fitted the
/// long-range band, `Fitted`, with no anchor, `None`;
/// `rsh_sr_ace`: every earlier build built the short range exactly every
/// iteration, `None`;
/// `ri_k_local`: every earlier build ran the dense pair-major K, `off`;
/// `ri_k_local_aux`: every earlier build fitted globally, `off`.
const ABSENT_IN_OLDER_FILES: [(&str, &str); 9] = [
    ("integral_thresh_named", "false"),
    ("ri_k_local_aux", "off"),
    ("ri_k_local", "off"),
    ("jk_digest", "legacy"),
    ("gc_kernel", "off"),
    ("rsh_sr_exchange", "Fitted"),
    ("rsh_lr_exchange", "Fitted"),
    ("rsh_lr_anchor", "None"),
    ("rsh_sr_ace", "None"),
];

/// Fields written only when they differ from [`ABSENT_IN_OLDER_FILES`]'s
/// value, so a default-route file is the one a build from before the field
/// wrote, and that build still reads it (it would see an unknown field as a
/// mismatch). The comparison reads an absent field as that value on both
/// sides.
const OMITTED_AT_DEFAULT: [&str; 6] = [
    "integral_thresh_named",
    "rsh_lr_exchange",
    "rsh_lr_anchor",
    "rsh_sr_ace",
    "ri_k_local",
    "ri_k_local_aux",
];

fn omitted_at_default(name: &str, value: &str) -> bool {
    OMITTED_AT_DEFAULT.contains(&name)
        && ABSENT_IN_OLDER_FILES
            .iter()
            .any(|(n, v)| *n == name && *v == value)
}

/// Environment switches an SCF reads directly, with raw values compared. None has
/// a measured effect on the answer here, so they are in on suspicion: a false
/// refusal costs a rerun, and a false accept costs a wrong number. `1` and `on`
/// count as different.
///
/// Left out on purpose: [`ENV_NOT_IN_IDENTITY`], each with its reason. Every
/// `FERRIC_*` variable the SCF-path crates read is in exactly one of this list,
/// [`ENV_RECORDED_AS_FIELD`] and [`ENV_NOT_IN_IDENTITY`]
/// (`checkpoint::tests::every_scf_path_environment_variable_is_classified`).
pub(super) const ENV_SWITCHES: [(&str, FieldClass); 12] = [
    ("FERRIC_SCF_INCREMENTAL", FieldClass::Route),
    ("FERRIC_SCF_UHF_INCREMENTAL", FieldClass::Route),
    ("FERRIC_SCF_COMBINED_JK", FieldClass::Route),
    ("FERRIC_SHELLPAIR_CACHE", FieldClass::Route),
    ("FERRIC_DFK_FORCE_DENSITY", FieldClass::Route),
    ("FERRIC_JK_STORAGE", FieldClass::Route),
    ("FERRIC_DF_GUESS_TIGHT", FieldClass::StateSelecting),
    ("FERRIC_DFK_METRIC", FieldClass::Route),
    // Recorded parsed (see `env_switch_value`); the config field
    // `gc_rotation`, when set, wins over it.
    ("FERRIC_GC_ROTATE", FieldClass::Route),
    // The k-panel width of the mixed-precision GEMM: it moves the last digits
    // of a mixed result (`ferric_core::gpu::precision`).
    ("FERRIC_GPU_MIXED_K_PANEL", FieldClass::Route),
    // Pair- vs aux-major RI-JK tensors: `|ΔE| <= 6e-11` Ha, not bitwise
    // (`df_pair::DF_LAYOUT`). Recorded parsed (`pair`/`aux`, unset = `pair`).
    // A file written before this entry has no value for it and is refused on
    // a skip: the unset default was `aux` before 2026-11-27 and `pair` after,
    // so its absence names neither.
    ("FERRIC_DF_LAYOUT", FieldClass::Route),
    // The segmented low-`l` kernel of the direct J/K walk
    // (`direct_jk::SEG_KERNEL_ENV`): `auto` vs `off` moves J/K at the 1e-14
    // relative level, not bitwise. A file written before this entry has no
    // value for it and is refused on a skip.
    ("FERRIC_SEG_KERNEL", FieldClass::Route),
    // `FERRIC_JK_DIGEST` and `FERRIC_GC_KERNEL` are not here: the config
    // fields `jk_digest` and `gc_kernel` are recorded resolved, the variable
    // included ([`ENV_RECORDED_AS_FIELD`]).
];

/// Variables the SCF path reads that the identity compares through another
/// field, with that field's name: the field records the resolved setting.
// Read only by the drift test; kept beside ENV_SWITCHES as the record.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) const ENV_RECORDED_AS_FIELD: [(&str, &str); 11] = [
    ("FERRIC_JK_DIGEST", "jk_digest"),
    ("FERRIC_RI_K_LOCAL", "ri_k_local"),
    ("FERRIC_RI_K_LOCAL_AUX", "ri_k_local_aux"),
    ("FERRIC_GC_KERNEL", "gc_kernel"),
    ("FERRIC_ERI_PRECISION", "eri_precision"),
    ("FERRIC_ECP_BACKEND", "ecp_backend"),
    ("FERRIC_LINDEP_THRESH", "lindep_thresh"),
    ("FERRIC_GPU", "gpu_mode"),
    ("FERRIC_GPU_PRESET", "gpu_mode"),
    ("FERRIC_GPU_PRECISION", "precision"),
    ("FERRIC_GPU_MIXED_KERNELS", "precision"),
];

/// Variables the SCF-path crates read that are deliberately NOT part of the
/// identity, each with the reason. Adding a variable to the code without
/// classifying it here, in [`ENV_SWITCHES`] or in [`ENV_RECORDED_AS_FIELD`]
/// fails `every_scf_path_environment_variable_is_classified`.
/// A file that recorded one of these, from before it was moved here, is
/// compared without it ([`compare_fields`]).
pub(super) const ENV_NOT_IN_IDENTITY: [(&str, &str); 41] = [
    (
        "FERRIC_RI_K_LOCAL_DEBUG",
        "diagnostic print of the local RI-K plan",
    ),
    // Threads: unchecked by design (blas_threads=1 is bitwise across counts;
    // otherwise last-bit drift a rerun would reproduce anyway).
    ("FERRIC_BLAS_THREADS", "thread count"),
    ("RAYON_NUM_THREADS", "thread count"),
    ("OPENBLAS_NUM_THREADS", "thread count"),
    ("RUST_MIN_STACK", "thread stack size"),
    // Memory budgets: unchecked by design (blocking only).
    ("FERRIC_MEM_BUDGET_GB", "memory budget"),
    ("FERRIC_OOC_BUDGET_GB", "memory budget"),
    ("FERRIC_ERI3_BUDGET_GB", "memory budget"),
    // Where spill files go: the memory, disk and recompute tiers are bitwise equal,
    // so the directory cannot change a result.
    (
        "FERRIC_SCRATCH_DIR",
        "spill directory; tiers are bitwise equal",
    ),
    // Where the terf/terfc tables are. The reference SCF is Coulomb
    // (`PreparedSystem::op`), its range-separated parts are erf/erfc, and the
    // terfc damping of VV10 is analytic, so no SCF reads a table.
    (
        "FERRIC_TERF_TABLE_DIR",
        "directory of the terf tables, which no SCF reads",
    ),
    // MPI: the reduction band size and launcher hints.
    ("FERRIC_REDUCE_BAND_BYTES", "MPI reduction band size"),
    // Which device and when: the kernels chosen are in `gpu_mode`/`precision`.
    ("FERRIC_GPU_DEVICE", "GPU device index"),
    ("FERRIC_GPU_MEM_GB", "GPU memory budget"),
    ("FERRIC_GPU_MIN_FLOPS", "GPU offload size cutover"),
    // Bitwise identical either way (its equivalence test, rhf.rs).
    ("FERRIC_SCF_JXC_OVERLAP", "bitwise-identical J/XC overlap"),
    // Traces and debug output: print only.
    ("FERRIC_TIMING", "trace"),
    ("FERRIC_SCF_TRACE", "trace"),
    ("FERRIC_ROHF_TRACE", "trace"),
    ("FERRIC_CDFT_TRACE", "trace"),
    ("FERRIC_TRAH_RHO_TRACE", "trace"),
    ("FERRIC_MEM_TRACE", "trace"),
    ("FERRIC_OOC_TRACE", "trace"),
    ("FERRIC_GPU_TRACE", "trace"),
    ("FERRIC_LINK_DEBUG", "trace"),
    ("FERRIC_HI_DEBUG", "trace"),
    // Post-SCF properties: they never touch the stored orbitals.
    ("FERRIC_CHELPG_MARGIN", "post-SCF property grid"),
    ("FERRIC_CHELPG_OUTER_CUTOFF", "post-SCF property grid"),
    ("FERRIC_CHELPG_SPACING", "post-SCF property grid"),
    ("FERRIC_CHELPG_VDW_SCALE", "post-SCF property grid"),
    ("FERRIC_HIRSHFELD_MARGIN", "post-SCF property grid"),
    ("FERRIC_HIRSHFELD_SPACING", "post-SCF property grid"),
    ("FERRIC_RESP_RESTRAINT_B", "post-SCF property fit"),
    ("FERRIC_RESP_RESTRAINT_WEIGHT", "post-SCF property fit"),
    // Test and developer harnesses, never set in a production run.
    ("FERRIC_TEST_FORCE_NO_G12", "test harness"),
    ("FERRIC_XC_DUMP_XYZ", "developer dump harness"),
    ("FERRIC_XC_DUMP_OUT", "developer dump harness"),
    ("FERRIC_ATOMIC_TEST_KILL", "test harness"),
    (
        "FERRIC_MULTI_BENCH_M",
        "ignored timing bench (rhf.rs multi_jk_block_timing)",
    ),
    ("FERRIC_FROZEN_SRC", "test harness"),
    ("FERRIC_FROZEN_REV", "test harness"),
    // `env!` at build time: the libint version is its own field.
    ("FERRIC_LIBINT_LINKAGE", "build-time constant"),
];

/// The recorded value of one [`ENV_SWITCHES`] entry: the raw text, except
/// for a switch with a parsed form, which records that (so `FERRIC_DFK_METRIC`
/// unset, `auto` and ` AUTO ` are one identity). A value that does not parse
/// keeps its raw text; the SCF itself refuses it.
fn env_switch_value(name: &str) -> Option<String> {
    if name == "FERRIC_DFK_METRIC" {
        if let Ok(setting) = crate::df_k::dfk_metric_setting() {
            return Some(setting.as_str().to_string());
        }
    }
    if name == crate::direct_jk::GC_ROTATE_ENV {
        if let Ok(setting) = crate::direct_jk::GcRotate::env_setting() {
            return Some(setting.as_str().to_string());
        }
    }
    if name == "FERRIC_DF_LAYOUT" {
        // The thread's test override included: it is the layout the run uses.
        if let Ok(pair) = crate::df_pair::pair_layout_requested() {
            return Some(if pair { "pair" } else { "aux" }.to_string());
        }
    }
    std::env::var(name).ok()
}

/// Process-wide state that changes an SCF's numbers and is not in `RhfConfig`. An
/// exact commit match does not cover it: these are runtime settings, the libint
/// version comes from the machine, and features come from the build command.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct ProcessSettings {
    /// Water/cc-pVDZ moved 1.48e-5 Ha (review, 2026-10-31).
    pub(super) eri_precision: f64,
    /// HI/def2-SVP moved 2.3e-8 Ha (review, 2026-10-31).
    pub(super) ecp_backend: String,
    /// Changes the variational space, so it is `Method`, not `Route`. Water/
    /// aug-cc-pVDZ at 3e-3 moved 5.0e-4 Ha but did not converge (review,
    /// 2026-10-31): an effect, not a converged-to-converged shift.
    pub(super) lindep_thresh: f64,
    pub(super) precision: String,
    /// Unmeasured: no device on the box this was written on.
    pub(super) gpu_mode: String,
    pub(super) libint_version: String,
    pub(super) cargo_features: String,
    /// Parallel to [`ENV_SWITCHES`]: `None` when unset.
    pub(super) env: Vec<Option<String>>,
}

impl ProcessSettings {
    fn current() -> Result<Self, CheckpointError> {
        // No `..`: a new GPU setting must be classified here to compile.
        let ferric_core::gpu::GpuSettings {
            mode,
            precision,
            mixed_kernels,
            // Which device and when to use it: the kernels chosen are in `mode`
            // and `precision`.
            device: _,
            memory_gb: _,
            min_flops: _,
        } = *ferric_core::gpu::settings();
        let ecp_backend = ferric_integrals::ecp::ecp_backend()
            .map_err(|e| CheckpointError::Format(e.to_string()))?;
        Ok(Self {
            eri_precision: ferric_integrals::engine_pool::eri_precision(),
            ecp_backend: ecp_backend.to_string(),
            lindep_thresh: crate::rhf::lindep_thresh(),
            precision: format!("{precision:?} {mixed_kernels:?}"),
            gpu_mode: format!("{mode:?}"),
            libint_version: ferric_integrals::libint_version().to_string(),
            cargo_features: format!(
                "mpi={} gpu={} cfmm-incomplete={}",
                cfg!(feature = "mpi"),
                cfg!(feature = "gpu"),
                cfg!(feature = "cfmm-incomplete"),
            ),
            env: ENV_SWITCHES
                .iter()
                .map(|(name, _)| env_switch_value(name))
                .collect(),
        })
    }

    fn fields(&self, out: &mut Vec<IdentityField>) {
        let Self {
            eri_precision,
            ecp_backend,
            lindep_thresh,
            precision,
            gpu_mode,
            libint_version,
            cargo_features,
            env,
        } = self;
        use FieldClass::{Method, Route};
        field(out, "eri_precision", Route, format!("{eri_precision:?}"));
        field(out, "ecp_backend", Route, ecp_backend.clone());
        field(out, "lindep_thresh", Method, format!("{lindep_thresh:?}"));
        field(out, "precision", Route, precision.clone());
        field(out, "gpu_mode", Route, gpu_mode.clone());
        field(out, "libint_version", Route, libint_version.clone());
        field(out, "cargo_features", Route, cargo_features.clone());
        for ((name, class), value) in ENV_SWITCHES.iter().zip(env) {
            field(out, name, *class, format!("{value:?}"));
        }
    }
}

impl ScfIdentity {
    /// Identity of an SCF on `mol`/`basis` with this spin treatment, two-electron
    /// operator and configuration, under this process's global settings.
    pub fn new(
        mol: &Molecule,
        basis: &BasisSet,
        spin: Spin,
        op: &Operator,
        config: &RhfConfig,
    ) -> Result<Self, CheckpointError> {
        let process = ProcessSettings::current()?;
        Self::with_process(mol, basis, spin, op, config, &process)
    }

    pub(super) fn with_process(
        mol: &Molecule,
        basis: &BasisSet,
        spin: Spin,
        op: &Operator,
        config: &RhfConfig,
        process: &ProcessSettings,
    ) -> Result<Self, CheckpointError> {
        let mut fields = Vec::new();
        let coords_bohr = molecule_fields(mol, &mut fields);
        field(
            &mut fields,
            "spin",
            FieldClass::Structure,
            format!("{spin:?}"),
        );
        let nao = basis_fields(mol, basis, &mut fields)?;
        field(&mut fields, "nao", FieldClass::Structure, nao.to_string());
        field(
            &mut fields,
            "operator",
            FieldClass::Method,
            format!("{op:?}"),
        );
        process.fields(&mut fields);
        let (energy_conv, density_conv) = config_fields(config, &mut fields);
        Ok(Self {
            fields,
            coords_bohr,
            energy_conv,
            density_conv,
            density_max_conv: config.density_max_conv,
            nao,
            basis_name: basis.name.clone(),
        })
    }
}

/// Which use a file is being read for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReadMode {
    /// Seed an SCF that still iterates to self-consistency.
    Guess,
    /// Replace the SCF. `allow_other_build` is the explicit override; it exists
    /// only here, so it cannot be passed under a guess.
    Skip {
        /// Accept a file from a different (or not provably identical) build.
        allow_other_build: bool,
    },
}

/// One field that differs. `file`/`current` are `None` if the field is absent
/// from that side, which is how a field added by a newer build appears.
#[derive(Debug, Clone, PartialEq)]
pub struct Mismatch {
    /// [`IdentityField::name`] of the field, or `coordinates` / `build` for
    /// the two comparisons made outside `fields`.
    pub name: String,
    /// The field's class, which decides error, warning or log.
    pub class: FieldClass,
    /// The file's value, as canonical text.
    pub file: Option<String>,
    /// The current calculation's value, as canonical text.
    pub current: Option<String>,
}

impl std::fmt::Display for Mismatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let side = |v: &Option<String>| v.clone().unwrap_or_else(|| "(absent)".to_string());
        write!(
            f,
            "{}: file {} vs current {}",
            self.name,
            side(&self.file),
            side(&self.current)
        )
    }
}

/// The refusal text. A mismatch on a key whose default changed after older
/// files were written ([`ABSENT_IN_OLDER_FILES`]) names the setting that
/// resumes the file, since the user changed nothing.
pub(super) fn describe(mismatches: &[Mismatch]) -> String {
    let lines: Vec<String> = mismatches.iter().map(with_hint).collect();
    lines.join("; ")
}

/// The mismatch, with the setting that resumes the file on a key of
/// [`ABSENT_IN_OLDER_FILES`].
fn with_hint(m: &Mismatch) -> String {
    let changed_default = ABSENT_IN_OLDER_FILES.iter().any(|(n, _)| *n == m.name);
    match (&m.file, changed_default && m.current.is_some()) {
        // A file may have run LinK without its writer naming it
        // ([`ScfIdentity::name_defaulted_link`]).
        (Some(file), _) if m.name == "k_builder" && file == LINK_NAMED => format!(
            "{m} (set k_builder = \"link\" to resume this file, or rerun the SCF without it)"
        ),
        (Some(file), true) => format!(
            "{m} (set {} = \"{file}\" to resume this file, or rerun the SCF without it)",
            m.name
        ),
        _ => m.to_string(),
    }
}

/// What a caller must print and record after an accepted read.
#[derive(Debug, Clone, PartialEq)]
pub struct ReadVerdict {
    /// To print as warnings (guess only; under skip these are errors).
    pub warnings: Vec<Mismatch>,
    /// To log (guess only).
    pub logged: Vec<Mismatch>,
    /// Largest per-axis coordinate difference in Bohr, when positions differ.
    pub max_coord_shift_bohr: Option<f64>,
    /// The file's exit state, to echo. `None` for a mid-run file.
    // TODO(PR 3): a guess accepts any exit, including `NotCertified`. The caller
    // must echo this, and a guess from a `NotCertified` file must not report
    // `Converged` without a fresh witness pass.
    pub file_exit: Option<ScfExit>,
    /// The file's build, always.
    pub file_build: BuildStamp,
    /// Set when a skip crossed builds on the explicit override. Goes in the result.
    pub build_override_used: bool,
    /// [`Checkpoint::file_hash`]: the checksum read from disk, `None` for a
    /// checkpoint that was never read from a file.
    pub file_hash: Option<u64>,
    /// [`FORMAT_VERSION`] of this build (a read already refused any other).
    pub format_version: u64,
}

/// The value [`ABSENT_IN_OLDER_FILES`] gives a field a file lacks.
fn implied(name: &str) -> Option<String> {
    ABSENT_IN_OLDER_FILES
        .iter()
        .find(|(n, _)| *n == name)
        .map(|(_, v)| (*v).to_string())
}

/// The current side's value. It is filled in only for a field written just
/// off its default ([`OMITTED_AT_DEFAULT`]): any other field absent from it
/// is a real difference.
fn current_value(field: Option<&IdentityField>, name: &str) -> Option<String> {
    match field {
        Some(f) => Some(f.value.clone()),
        None if OMITTED_AT_DEFAULT.contains(&name) => implied(name),
        None => None,
    }
}

fn compare_fields(file: &ScfIdentity, current: &ScfIdentity) -> Vec<Mismatch> {
    let file_by_name: BTreeMap<&str, &IdentityField> =
        file.fields.iter().map(|f| (f.name.as_str(), f)).collect();
    let current_by_name: BTreeMap<&str, &IdentityField> = current
        .fields
        .iter()
        .map(|f| (f.name.as_str(), f))
        .collect();
    let names: BTreeSet<&str> = file_by_name
        .keys()
        .chain(current_by_name.keys())
        .copied()
        .collect();
    let excluded = |name: &str| ENV_NOT_IN_IDENTITY.iter().any(|(n, _)| *n == name);
    names
        .into_iter()
        .filter(|name| !excluded(name))
        .filter_map(|name| {
            let (a, b) = (file_by_name.get(name), current_by_name.get(name));
            let class = b.or(a).map(|f| f.class)?;
            // An older file's missing field reads as the value it ran under.
            let file_value = a.map(|f| f.value.clone()).or_else(|| implied(name));
            let current_value = current_value(b.copied(), name);
            (file_value != current_value).then(|| Mismatch {
                name: name.to_string(),
                class,
                file: file_value,
                current: current_value,
            })
        })
        .collect()
}

/// `(mismatch if any, max shift)`. A different atom count is a `Structure`
/// mismatch already, so only same-length lists are compared here.
fn compare_coords(file: &ScfIdentity, current: &ScfIdentity) -> (Option<Mismatch>, Option<f64>) {
    let (a, b) = (&file.coords_bohr, &current.coords_bohr);
    if a.len() != b.len() {
        return (None, None);
    }
    let same = a
        .iter()
        .flatten()
        .zip(b.iter().flatten())
        .all(|(x, y)| x.to_bits() == y.to_bits());
    if same {
        return (None, None);
    }
    let shift = a
        .iter()
        .flatten()
        .zip(b.iter().flatten())
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
    let mismatch = Mismatch {
        name: "coordinates".to_string(),
        class: FieldClass::Coordinates,
        file: Some(format!("max shift {shift:e} Bohr")),
        current: None,
    };
    (Some(mismatch), Some(shift))
}

enum Disposition {
    Error,
    Warn,
    Log,
}

/// The table in the module docs. No wildcard, so a new class must be placed.
fn disposition(class: FieldClass, mode: ReadMode) -> Disposition {
    match (mode, class) {
        (ReadMode::Skip { .. }, _) | (ReadMode::Guess, FieldClass::Structure) => Disposition::Error,
        (
            ReadMode::Guess,
            FieldClass::Coordinates
            | FieldClass::Environment
            | FieldClass::Method
            | FieldClass::StateSelecting,
        ) => Disposition::Warn,
        (ReadMode::Guess, FieldClass::Route) => Disposition::Log,
    }
}

/// The exit gate of a skip. No wildcard, so a new exit must be classified.
fn exit_replaces_scf(exit: ScfExit) -> bool {
    match exit {
        ScfExit::Converged => true,
        ScfExit::Stalled | ScfExit::Diverged | ScfExit::MaxIter | ScfExit::NotCertified => false,
    }
}

/// The non-identity gates of a skip. Returns whether the build override was used.
fn check_skip_gates(
    ck: &Checkpoint,
    current: &ScfIdentity,
    current_build: &BuildStamp,
    allow_other_build: bool,
) -> Result<bool, CheckpointError> {
    let state = ck.final_state.as_ref().ok_or(CheckpointError::MidRun)?;
    if !exit_replaces_scf(state.exit) {
        return Err(CheckpointError::ExitRefused {
            exit: format!("{:?}", state.exit),
        });
    }
    if !state.converged {
        return Err(CheckpointError::ExitRefused {
            exit: format!("{:?} with converged = false", state.exit),
        });
    }
    let blocking: Vec<String> = state
        .not_stored
        .iter()
        .filter(|name| matches!(name.as_str(), "induced_dipoles" | "cosx_final"))
        .cloned()
        .collect();
    if !blocking.is_empty() {
        return Err(CheckpointError::NotRestorable(blocking));
    }
    for (name, file, requested) in [
        ("energy_conv", ck.identity.energy_conv, current.energy_conv),
        (
            "density_conv",
            ck.identity.density_conv,
            current.density_conv,
        ),
    ] {
        if file > requested {
            return Err(CheckpointError::Looser {
                field: name.to_string(),
                file,
                requested,
            });
        }
    }
    check_skip_density_max(state, current.density_max_conv)?;
    let same = ck.build.same_build(current_build);
    if !same && !allow_other_build {
        return Err(CheckpointError::OtherBuild {
            file: ck.build.to_string(),
            current: current_build.to_string(),
        });
    }
    Ok(!same)
}

/// A requested `density_max_conv` holds a skip read to the largest density
/// change the stored state actually reached (its report's `dp_max`), so a file
/// converged with the gate off, or a looser one, cannot stand in for a run that
/// asks for it. A state without a report cannot show it and is refused.
fn check_skip_density_max(
    state: &FinalState,
    requested: Option<f64>,
) -> Result<(), CheckpointError> {
    let Some(requested) = requested else {
        return Ok(());
    };
    let achieved = state.convergence.map_or(f64::INFINITY, |c| c.dp_max);
    if achieved < requested {
        return Ok(());
    }
    Err(CheckpointError::Looser {
        field: "dp_max".to_string(),
        file: achieved,
        requested,
    })
}

pub(super) fn check(
    ck: &Checkpoint,
    current: &ScfIdentity,
    current_build: &BuildStamp,
    mode: ReadMode,
) -> Result<ReadVerdict, CheckpointError> {
    let mut mismatches = compare_fields(&ck.identity, current);
    let (coord_mismatch, max_coord_shift_bohr) = compare_coords(&ck.identity, current);
    mismatches.extend(coord_mismatch);
    let (mut errors, mut warnings, mut logged) = (Vec::new(), Vec::new(), Vec::new());
    for m in mismatches {
        match disposition(m.class, mode) {
            Disposition::Error => errors.push(m),
            Disposition::Warn => warnings.push(m),
            Disposition::Log => logged.push(m),
        }
    }
    if !errors.is_empty() {
        return Err(CheckpointError::Identity(errors));
    }
    let build_override_used = match mode {
        ReadMode::Skip { allow_other_build } => {
            check_skip_gates(ck, current, current_build, allow_other_build)?
        }
        ReadMode::Guess => {
            if !ck.build.same_build(current_build) {
                logged.push(Mismatch {
                    name: "build".to_string(),
                    class: FieldClass::Route,
                    file: Some(ck.build.to_string()),
                    current: Some(current_build.to_string()),
                });
            }
            false
        }
    };
    Ok(ReadVerdict {
        warnings,
        logged,
        max_coord_shift_bohr,
        file_exit: ck.final_state.as_ref().map(|s| s.exit),
        file_build: ck.build.clone(),
        build_override_used,
        file_hash: ck.file_hash,
        format_version: FORMAT_VERSION,
    })
}

/// The identity spelling of a `df_j_aux` / `df_k_aux` request: what the
/// field's `Option<String>` Debug form was before the config carried a
/// basis (`None`, `Some("")` for an opt-out, `Some("<name>")`), so existing
/// checkpoints keep matching. A set that is not bundled is named by its
/// label, `<name>#<content fingerprint>`.
fn aux_identity(aux: Option<&crate::options::AuxBasis>) -> String {
    use crate::options::AuxBasis;
    let name = aux.map(|a| match a {
        AuxBasis::Off => "",
        AuxBasis::Fit(f) => f.label(),
    });
    format!("{name:?}")
}
