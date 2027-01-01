//! The method table: one [`MethodEntry`] per `[method] kind`.
//!
//! Dispatch, the key check (`crate::key_table`), the section rules of
//! `crate::config`, the unknown-kind message and the documentation tests read
//! this table; no other list of kinds exists in this crate. A new kind is a
//! row here and a name in `ferric_core::capability::SUPPORTED_METHOD_KINDS`,
//! which the Python bindings read and which cannot see this crate: the
//! assertion below the table fails to compile when the two differ.
//!
//! A row does not repeat the route facts of `ferric_core::capability` (which
//! kinds have a gradient, an open shell, a solvent, X2C). No kind has an
//! alias.
//!
//! Kind names still appear outside this file where a rule belongs to one
//! method (`[mp2] terf_omega` is read by `rs-mp2-rpa` only) and where a
//! method names itself in its output.

use crate::config::{Config, LocalModel, PeriodicRoute};
use crate::error::CliError;
use crate::key_table::{self, KeySet, Keys};
use ferric_core::basis::BasisSet;
use ferric_core::capability::SUPPORTED_METHOD_KINDS;
use ferric_core::certificate::Certificate;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_core::FerricError;
use ferric_integrals::operator::Operator;
use ferric_mp2::double_hybrid::DoubleHybridKind;
use ferric_mp2::local_memory::LocalMemoryModel;
use ferric_rpa::properties::RadialProatom;
use ferric_scf::frequencies::FrequencyReference;
use ferric_scf::optimize::OptimizeConfig;
use ferric_scf::prepared::PreparedSystem;
use ferric_scf::result::ScfResult;
use ferric_scf::rhf::RhfConfig;
use ferric_scf::warm_start::ScfWarmStart;
use ferric_scf::Spin;
use ferric_tddft::TddftMethod;

/// One `[method] kind`.
pub(crate) struct MethodEntry {
    pub kind: &'static str,
    /// The functional of the run's reference SCF.
    pub functional: Functional,
    /// The open-shell solver the kind itself names (`uhf`, `rohf`). `None`:
    /// the multiplicity decides.
    pub solver: Option<Spin>,
    /// How the shared reference of an open-shell molecule is solved.
    pub open_shell: OpenShellSolve,
    /// Said when an open-shell molecule is refused; `{kind}` and `{task}` are
    /// filled in. `None`: no open-shell variant exists.
    pub open_shell_hint: Option<&'static str>,
    /// `[scf] jk` / `jk_aux` select the reference SCF (what an omitted `jk`
    /// means is `Config::omitted_scf_jk`).
    pub scf_jk: bool,
    /// The reference that `optimize` and `frequencies` differentiate.
    pub gradient_reference: GradientReference,
    /// `task = "md"` runs it.
    pub md: bool,
    /// The `[cell]` routes.
    pub periodic: Option<Periodic>,
    /// `[local]` applies.
    pub local: bool,
    /// `[ri]` applies.
    pub ri: bool,
    /// The keys read of the sections that depend on the kind. `None`: the
    /// kind resolves its own plan and checks every section there.
    pub keys: Option<Keys>,
    /// Printed before the run of a kind graded Smoke or Spike.
    pub warning: Option<&'static str>,
    /// The run writes a `result` record to the JSON log. A post-SCF kind that
    /// does not is recorded as `result_unlogged`.
    pub logs_result: bool,
    /// A refusal, before the reference SCF of any task, of an input the run
    /// would refuse after it.
    pub before_scf: Option<BeforeScf>,
    /// The memory refusal of an energy, before its reference SCF.
    pub preflight: Option<Preflight>,
    /// The local method that a `[local]` energy runs, for its memory refusal.
    pub local_memory: Option<LocalMemory>,
    /// `task = "energy"`; every row has one.
    pub energy: Option<Energy>,
    /// `task = "optimize"`.
    pub optimize: Option<Optimize>,
    /// `task = "frequencies"`.
    pub frequencies: Option<Frequencies>,
}

type BeforeScf = fn(&Config, &PreparedSystem, &BasisSet, Option<usize>) -> Result<(), CliError>;
type Preflight = fn(&Config, &PreparedSystem, Option<usize>) -> Result<(), CliError>;
type LocalMemory =
    fn(&Config, &LocalModel, usize, Option<usize>) -> Result<Box<dyn LocalMemoryModel>, CliError>;
type Optimize = fn(GeometryRun<'_>, &OptimizeConfig) -> Result<(), CliError>;

/// How the energy of a kind runs.
#[derive(Clone, Copy)]
pub(crate) enum Energy {
    /// From the plan `load_config` resolved for the kind, before any molecular
    /// setup. The flag says whether `--gpu` was given.
    OwnPlan(fn(&Config, bool) -> Result<(), CliError>),
    /// On a reference the kind solves itself.
    OwnReference(fn(PreScf<'_>) -> Result<(), CliError>),
    /// On the converged shared reference.
    OnReference(fn(PostScf<'_>) -> Result<(), CliError>),
}

/// What an energy that solves its own reference is given.
#[derive(Clone, Copy)]
pub(crate) struct PreScf<'a> {
    pub cfg: &'a Config,
    pub sys: &'a PreparedSystem,
    pub bs: &'a BasisSet,
    pub rhf_config: &'a RhfConfig,
    pub budget_bytes: Option<usize>,
}

/// What an energy on the shared reference is given.
#[derive(Clone, Copy)]
pub(crate) struct PostScf<'a> {
    pub cfg: &'a Config,
    pub sys: &'a PreparedSystem,
    pub bs: &'a BasisSet,
    pub rhf_config: &'a RhfConfig,
    pub budget_bytes: Option<usize>,
    pub result: &'a ScfResult,
    /// The certificate of `result`.
    pub cert: &'a Certificate,
    /// The `[dft] dispersion` correction of a Kohn-Sham energy.
    pub dispersion: Option<&'a crate::DispersionCorrection>,
    /// The free-atom densities of the Hirshfeld properties, in this basis.
    pub proatom: &'a dyn Fn(i32, i32) -> Option<RadialProatom>,
}

/// What `optimize` and `frequencies` are given.
#[derive(Clone, Copy)]
pub(crate) struct GeometryRun<'a> {
    /// The kind dispatched on (`Config::dispatch_kind`).
    pub method: &'a str,
    pub cfg: &'a Config,
    pub ctx: &'a ParallelContext,
    pub mol: &'a Molecule,
    pub bs: &'a BasisSet,
    pub op: Operator,
    pub rhf_config: &'a RhfConfig,
    pub budget_bytes: Option<usize>,
}

/// How the frequencies of a kind run.
#[derive(Clone, Copy)]
pub(crate) enum Frequencies {
    /// The Hessian of an SCF energy.
    Scf(FrequencyReference),
    /// Central differences of a correlated gradient. Returns the surface and
    /// the certificate's name for the gradient.
    Gradient(SurfaceOf),
}

pub(crate) type SurfaceOf = fn(GeometryRun<'_>) -> Result<(GradientSurface<'_>, String), CliError>;

/// The energy and the nuclear gradient at a geometry.
pub(crate) type GradientSurface<'a> = Box<
    dyn FnMut(&Molecule, &mut ScfWarmStart) -> Result<(f64, ndarray::Array2<f64>), FerricError>
        + 'a,
>;

/// Where the functional of the reference SCF comes from.
#[derive(Clone, Copy)]
pub(crate) enum Functional {
    /// The reference is Hartree-Fock.
    HartreeFock,
    /// An SCF kind: `[dft] functional`; without one, Hartree-Fock or, where
    /// it is `required`, an error.
    Dft { required: bool },
    /// `[rpa] xc`.
    Rpa,
    /// `[tddft] xc`.
    Tddft,
    /// `[dft] functional`, or Hartree-Fock without one, for a reference that
    /// is then propagated in time: the kind is not an SCF kind.
    RealTime,
    /// A double hybrid's own functional (`name`). `mp2_based` ones add their
    /// own D3(BJ).
    DoubleHybrid {
        name: fn() -> &'static str,
        mp2_based: bool,
    },
}

/// The open-shell reference solved for a post-SCF kind.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum OpenShellSolve {
    /// `solve_uhf`.
    Uhf,
    /// UHF, or ROHF with `[mp2] reference = "rohf"`.
    Mp2Reference,
    /// UHF or ROHF by `[gw] reference` (UKS or ROKS with `[rpa] xc`).
    GwReference,
}

/// The reference SCF of a correlated gradient.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum GradientReference {
    /// No correlated gradient.
    None,
    /// Solved by the gradient at each geometry, four-centre or RI-JK.
    ExactOrRiJk,
    /// Solved by the gradient at each geometry, four-centre, with no
    /// embedding term.
    FourCentre,
    /// The starting orbitals of an orbital optimization, which rebuilds J and
    /// K on a four-centre or RI-JK route.
    Optimized,
}

/// The `[cell]` routes of a kind, without and with a functional.
#[derive(Clone, Copy)]
pub(crate) struct Periodic {
    pub hf: PeriodicRoute,
    pub ks: Option<PeriodicRoute>,
}

impl MethodEntry {
    /// The gradient runs on a four-centre or an RI-JK reference, by `[scf] jk`.
    pub fn gradient_takes_scf_jk(&self) -> bool {
        matches!(
            self.gradient_reference,
            GradientReference::ExactOrRiJk | GradientReference::Optimized
        )
    }

    /// The gradient solves its reference SCF itself, at each geometry.
    pub fn gradient_solves_reference(&self) -> bool {
        matches!(
            self.gradient_reference,
            GradientReference::ExactOrRiJk | GradientReference::FourCentre
        )
    }

    /// An SCF energy is the run's result: `rhf`, `uhf`, `rohf`, `ksdft`.
    pub fn is_scf(&self) -> bool {
        matches!(self.functional, Functional::Dft { .. })
    }

    /// The closed-shell SCF kinds, which converge through the level-shift
    /// ladder: `rhf`, `ksdft`.
    pub fn is_laddered(&self) -> bool {
        self.is_scf() && self.solver.is_none()
    }

    /// The SCF kinds of the RHF and UHF solvers; the ROHF solver has no
    /// orbital Hessian, polarizable embedding or cuEST route.
    pub fn is_rhf_or_uhf_solver(&self) -> bool {
        self.is_scf() && self.solver != Some(Spin::RestrictedOpen)
    }

    pub fn is_tddft(&self) -> bool {
        matches!(self.functional, Functional::Tddft)
    }

    pub fn is_double_hybrid(&self) -> bool {
        matches!(self.functional, Functional::DoubleHybrid { .. })
    }

    /// The spin treatment of the reference SCF at `multiplicity`.
    pub fn spin(&self, multiplicity: usize) -> Spin {
        match self.solver {
            Some(spin) => spin,
            None if multiplicity > 1 => Spin::Unrestricted,
            None => Spin::Restricted,
        }
    }
}

/// A row that claims nothing: the fields the rows below leave out, and what
/// [`entry`] answers for an unknown kind.
const NONE: MethodEntry = MethodEntry {
    kind: "",
    functional: Functional::HartreeFock,
    solver: None,
    open_shell: OpenShellSolve::Uhf,
    open_shell_hint: None,
    scf_jk: false,
    gradient_reference: GradientReference::None,
    md: false,
    periodic: None,
    local: false,
    ri: false,
    keys: Some(Keys::NONE),
    warning: None,
    logs_result: false,
    before_scf: None,
    preflight: None,
    local_memory: None,
    energy: None,
    optimize: None,
    frequencies: None,
};

const NO_GRADIENT_OF_ANY_SHELL: &str =
    "kind = \"{kind}\" accepts an open-shell molecule, but for task = \"energy\" only: it has no \
     nuclear gradient, for a closed shell either";
const UHF_ENERGY_ONLY: &str =
    "kind = \"{kind}\" accepts an open-shell molecule (on a UHF reference) for task = \"energy\" \
     only; it has no nuclear gradient";
const UCCSD_ENERGY_ONLY: &str =
    "kind = \"{kind}\" accepts an open-shell molecule (on a UHF reference) for task = \"energy\" \
     only; there is no UCCSD nuclear gradient";

/// `[mp2] auxbasis` and `frozen_core`: a kind on an RI fit.
const MP2_COMMON: &[&str] = &["auxbasis", "frozen_core"];

/// The `[mp2]` keys of a kind: the common two and its own.
const fn mp2_keys(groups: &'static [&'static [&'static str]]) -> Option<Keys> {
    Some(Keys {
        mp2: KeySet::Groups(groups),
        ..Keys::NONE
    })
}

/// Direct RPA in the eigenmodes of the static dielectric matrix. `rpa` is the
/// same row without the keys that name, drop or export modes. Each names its optimizer.
const PDEP_RPA: MethodEntry = MethodEntry {
    kind: "pdep-rpa",
    functional: Functional::Rpa,
    open_shell: OpenShellSolve::Uhf,
    open_shell_hint: Some(
        "kind = \"{kind}\" accepts an open-shell molecule for task = \"energy\" only; its \
         task = \"{task}\" path builds an RHF reference",
    ),
    gradient_reference: GradientReference::FourCentre,
    periodic: Some(Periodic {
        hf: PeriodicRoute::Drpa,
        ks: None,
    }),
    ri: true,
    keys: Some(Keys {
        rpa: KeySet::By(key_table::pdep_rpa_keys),
        ..Keys::NONE
    }),
    logs_result: true,
    energy: Some(Energy::OnReference(crate::run_pdep_rpa)),
    frequencies: Some(Frequencies::Gradient(crate::pdep_rpa_surface)),
    ..NONE
};

/// Every kind, in the order the unknown-kind message lists them.
pub(crate) static METHODS: &[MethodEntry] = &[
    MethodEntry {
        kind: "rhf",
        functional: Functional::Dft { required: false },
        open_shell_hint: Some(
            "use kind = \"uhf\" or \"rohf\" for an open-shell Hartree-Fock reference (with [dft] \
             functional for UKS/ROKS)",
        ),
        md: true,
        periodic: Some(Periodic {
            hf: PeriodicRoute::Rhf,
            ks: Some(PeriodicRoute::Rks),
        }),
        energy: Some(Energy::OnReference(|r| {
            crate::run_rhf(r.cfg, r.bs, r.sys.basis(), r.result, r.cert);
            Ok(())
        })),
        optimize: Some(crate::run_optimize_rhf),
        frequencies: Some(Frequencies::Scf(FrequencyReference::Rhf)),
        ..NONE
    },
    MethodEntry {
        kind: "uhf",
        functional: Functional::Dft { required: false },
        solver: Some(Spin::Unrestricted),
        md: true,
        periodic: Some(Periodic {
            hf: PeriodicRoute::Uhf,
            ks: Some(PeriodicRoute::Uks),
        }),
        energy: Some(Energy::OwnReference(|r| {
            crate::run_uhf_or_cdft(r.cfg, r.sys, r.bs, r.rhf_config)
        })),
        optimize: Some(crate::run_optimize_uhf),
        frequencies: Some(Frequencies::Scf(FrequencyReference::Uhf)),
        ..NONE
    },
    MethodEntry {
        kind: "rohf",
        functional: Functional::Dft { required: false },
        solver: Some(Spin::RestrictedOpen),
        md: true,
        periodic: Some(Periodic {
            hf: PeriodicRoute::Rohf,
            ks: Some(PeriodicRoute::Roks),
        }),
        energy: Some(Energy::OwnReference(|r| {
            crate::run_rohf(r.cfg, r.sys, r.bs, r.rhf_config)
        })),
        optimize: Some(crate::run_optimize_rohf),
        frequencies: Some(Frequencies::Scf(FrequencyReference::Rohf)),
        ..NONE
    },
    MethodEntry {
        kind: "ksdft",
        functional: Functional::Dft { required: true },
        md: true,
        periodic: Some(Periodic {
            hf: PeriodicRoute::Rks,
            ks: Some(PeriodicRoute::Rks),
        }),
        energy: Some(Energy::OnReference(|r| {
            crate::run_ksdft(r.cfg, r.bs, r.sys.basis(), r.result, r.dispersion, r.cert);
            Ok(())
        })),
        optimize: Some(crate::run_optimize_rhf),
        frequencies: Some(Frequencies::Scf(FrequencyReference::Rhf)),
        ..NONE
    },
    MethodEntry {
        kind: "rimp2",
        open_shell: OpenShellSolve::Mp2Reference,
        open_shell_hint: Some(
            "kind = \"rimp2\" accepts an open-shell molecule (on a UHF reference) for task = \
             \"energy\", \"optimize\" and \"frequencies\" only; task = \"{task}\" has no \
             unrestricted path",
        ),
        scf_jk: true,
        gradient_reference: GradientReference::ExactOrRiJk,
        periodic: Some(Periodic {
            hf: PeriodicRoute::Mp2,
            ks: None,
        }),
        local: true,
        ri: true,
        keys: Some(Keys {
            mp2: KeySet::By(key_table::rimp2_keys),
            ..Keys::NONE
        }),
        logs_result: true,
        preflight: Some(|cfg, sys, budget| {
            crate::f12::preflight(cfg, sys.mol(), sys.basis_set())?;
            crate::preflight_ri_mp2_mo_side(cfg, sys, budget, true)
        }),
        local_memory: Some(crate::local_mp2_memory),
        energy: Some(Energy::OnReference(|r| {
            crate::run_rimp2(r.cfg, r.sys, r.bs, r.result, r.budget_bytes, r.cert)
        })),
        optimize: Some(crate::run_optimize_rimp2),
        frequencies: Some(Frequencies::Gradient(crate::rimp2_surface)),
        ..NONE
    },
    MethodEntry {
        kind: "mp3",
        open_shell_hint: Some(UHF_ENERGY_ONLY),
        keys: mp2_keys(&[MP2_COMMON]),
        logs_result: true,
        preflight: Some(crate::preflight_u_mp3),
        energy: Some(Energy::OnReference(|r| {
            crate::run_mp3(r.cfg, r.sys, r.bs, r.result, r.budget_bytes, r.cert)
        })),
        ..NONE
    },
    MethodEntry {
        kind: "oo-rimp2",
        open_shell_hint: Some(
            "kind = \"{kind}\" accepts an open-shell molecule (on a UHF reference) for task = \
             \"energy\" only; there is no unrestricted OO-MP2 nuclear gradient",
        ),
        scf_jk: true,
        gradient_reference: GradientReference::Optimized,
        keys: mp2_keys(&[
            MP2_COMMON,
            &[
                "oo_max_iter",
                "oo_grad_conv",
                "oo_level_shift",
                "oo_diis_size",
            ],
        ]),
        logs_result: true,
        preflight: Some(crate::preflight_oo_rimp2),
        energy: Some(Energy::OnReference(|r| {
            let ext = r.rhf_config.external_potential.as_ref();
            crate::run_oo_rimp2(r.cfg, r.sys, r.bs, r.result, r.budget_bytes, ext, r.cert)
        })),
        optimize: Some(crate::run_optimize_oo_rimp2),
        frequencies: Some(Frequencies::Gradient(crate::oo_rimp2_surface)),
        ..NONE
    },
    MethodEntry {
        kind: "att-rimp2",
        scf_jk: true,
        gradient_reference: GradientReference::ExactOrRiJk,
        local: true,
        keys: mp2_keys(&[
            MP2_COMMON,
            &["omega", "att_operator", "att_r0", "att_omega"],
        ]),
        logs_result: true,
        preflight: Some(|cfg, sys, budget| {
            crate::preflight_ri_mp2_mo_side(cfg, sys, budget, false)
        }),
        local_memory: Some(crate::local_mp2_memory),
        energy: Some(Energy::OnReference(|r| {
            crate::run_att_rimp2(r.cfg, r.sys, r.bs, r.result, r.budget_bytes, r.cert)
        })),
        optimize: Some(crate::run_optimize_att_rimp2),
        frequencies: Some(Frequencies::Gradient(crate::att_rimp2_surface)),
        ..NONE
    },
    MethodEntry {
        kind: "mp2-v",
        open_shell: OpenShellSolve::Uhf,
        open_shell_hint: Some(NO_GRADIENT_OF_ANY_SHELL),
        scf_jk: true,
        keys: mp2_keys(&[
            MP2_COMMON,
            &[
                "mp2v_r0",
                "mp2v_b",
                "mp2v_c",
                "mp2v_attenuator",
                "mp2v_omega",
                "mp2v_vv10_damping",
                "mp2v_nlc_n_radial",
                "mp2v_nlc_n_angular",
            ],
        ]),
        logs_result: true,
        energy: Some(Energy::OnReference(|r| {
            crate::run_mp2_v(r.cfg, r.sys, r.bs, r.result, r.budget_bytes, r.cert)
        })),
        ..NONE
    },
    MethodEntry {
        kind: "scs-mp2",
        scf_jk: true,
        gradient_reference: GradientReference::ExactOrRiJk,
        keys: mp2_keys(&[MP2_COMMON, &["c_os", "c_ss"]]),
        logs_result: true,
        preflight: Some(|cfg, sys, budget| {
            crate::preflight_ri_mp2_mo_side(cfg, sys, budget, false)
        }),
        energy: Some(Energy::OnReference(|r| {
            crate::run_scs_mp2(r.cfg, r.sys, r.bs, r.result, r.budget_bytes, r.cert)
        })),
        optimize: Some(crate::run_optimize_scs_mp2),
        frequencies: Some(Frequencies::Gradient(crate::scs_mp2_surface)),
        ..NONE
    },
    MethodEntry {
        kind: "scs-mp2-2terfc",
        scf_jk: true,
        gradient_reference: GradientReference::ExactOrRiJk,
        keys: mp2_keys(&[MP2_COMMON, &["c_os", "c_ss", "r0_bonded", "r0_nonbonded"]]),
        logs_result: true,
        before_scf: Some(crate::refuse_2terfc_without_parameters),
        preflight: Some(|cfg, sys, budget| {
            crate::preflight_ri_mp2_mo_side(cfg, sys, budget, false)
        }),
        energy: Some(Energy::OnReference(|r| {
            crate::run_scs_mp2_2terfc(r.cfg, r.sys, r.bs, r.result, r.budget_bytes, r.cert)
        })),
        optimize: Some(crate::run_optimize_scs_mp2_2terfc),
        frequencies: Some(Frequencies::Gradient(crate::scs_mp2_2terfc_surface)),
        ..NONE
    },
    MethodEntry {
        kind: "laplace-mp2",
        scf_jk: true,
        ri: true,
        keys: mp2_keys(&[
            MP2_COMMON,
            &["n_quad", "cdd_tol", "cdd_schwarz_thresh", "cdd_pair_thresh"],
        ]),
        logs_result: true,
        energy: Some(Energy::OnReference(|r| {
            crate::run_laplace_mp2(r.cfg, r.sys, r.bs, r.result, r.budget_bytes, r.cert)
        })),
        ..NONE
    },
    MethodEntry {
        kind: "laplace-sos-mp2",
        scf_jk: true,
        ri: true,
        // c_ss is accepted with a warning (SOS-MP2 has no same-spin term).
        keys: mp2_keys(&[
            MP2_COMMON,
            &[
                "n_quad",
                "c_os",
                "c_ss",
                "sos_formulation",
                "domain_cutoff_bohr",
                "cdd_tol",
            ],
        ]),
        logs_result: true,
        energy: Some(Energy::OnReference(|r| {
            crate::run_laplace_sos_mp2(r.cfg, r.sys, r.bs, r.result, r.budget_bytes, r.cert)
        })),
        ..NONE
    },
    MethodEntry {
        kind: "rpa",
        keys: Some(Keys {
            rpa: KeySet::By(key_table::rpa_keys),
            ..Keys::NONE
        }),
        optimize: Some(crate::run_optimize_pdep_rpa),
        ..PDEP_RPA
    },
    MethodEntry {
        kind: "pdep-rpa",
        optimize: Some(crate::run_optimize_pdep_rpa),
        ..PDEP_RPA
    },
    MethodEntry {
        kind: "rs-mp2-rpa",
        scf_jk: true,
        local: true,
        keys: Some(Keys {
            mp2: KeySet::Groups(&[
                MP2_COMMON,
                &[
                    "omega",
                    "formulation",
                    "attenuator",
                    "r0",
                    "terf_omega",
                    "r0_sweep",
                    "omega_scan",
                    "formulations",
                    "rings",
                    "lr_aux_threshold",
                    "lr_local_fit",
                    "lr_propagator",
                ],
            ]),
            rpa: KeySet::By(key_table::rs_mp2_rpa_ring_keys),
            ..Keys::NONE
        }),
        logs_result: true,
        local_memory: Some(|_, model, _, _| {
            crate::local_drpa_memory(model, ferric_mp2::local_operators::DRPA_DIIS_SUBSPACE)
        }),
        energy: Some(Energy::OnReference(|r| {
            crate::run_rs_mp2_rpa(r.cfg, r.sys, r.bs, r.result, r.budget_bytes, r.cert)
        })),
        ..NONE
    },
    MethodEntry {
        kind: "gw",
        functional: Functional::Rpa,
        open_shell: OpenShellSolve::GwReference,
        open_shell_hint: Some(NO_GRADIENT_OF_ANY_SHELL),
        keys: Some(Keys {
            rpa: KeySet::Groups(&[key_table::RPA_CORE, &["run_diagnostics", "xc"]]),
            gw: KeySet::Groups(&[&[
                "method",
                "qp_mos",
                "max_ev_iter",
                "ev_conv_thresh",
                "pade_npts",
                "qp_newton_damp",
                "qp_continuation",
                "contour_max_w_evals",
                "frozen_core",
                "reference",
            ]]),
            ..Keys::NONE
        }),
        before_scf: Some(crate::preflight_gw),
        energy: Some(Energy::OnReference(|r| {
            crate::run_gw(r.cfg, r.sys, r.bs, r.result, r.budget_bytes, r.cert)
        })),
        ..NONE
    },
    MethodEntry {
        kind: "bse-tda",
        keys: Some(Keys {
            rpa: KeySet::Groups(&[key_table::RPA_CORE, &["run_diagnostics"]]),
            gw: KeySet::Groups(&[&["frozen_core"]]),
            ..Keys::NONE
        }),
        warning: Some(
            "method.kind = \"bse-tda\" is Smoke-grade (see site/src/reference/validation.md): \
             the lowest five singlets match an independent numpy BSE-TDA to 2e-10 Ha given \
             the same quasiparticle energies (H2O cc-pVDZ/aug-cc-pVDZ, NH3 and CH2O cc-pVDZ), \
             but those come from the internal G0W0 at the [rpa] settings of this run, which \
             are compared with PySCF only on its own grid (n_quad = 100, u0 = 0.5).",
        ),
        before_scf: Some(crate::preflight_bse_tda),
        energy: Some(Energy::OnReference(|r| {
            crate::run_bse_tda(r.cfg, r.sys, r.bs, r.result, r.budget_bytes, r.cert)
        })),
        ..NONE
    },
    MethodEntry {
        kind: "tdhf-static-polarizability",
        functional: Functional::Rpa,
        keys: Some(Keys {
            rpa: KeySet::Groups(&[key_table::RPA_CORE, &["run_diagnostics", "xc"]]),
            gw: KeySet::Groups(&[&["frozen_core", "scissor"]]),
            ..Keys::NONE
        }),
        warning: Some(
            "method.kind = \"tdhf-static-polarizability\" is Smoke-grade (see \
             site/src/reference/validation.md): the kernel (statically screened RPAx, not \
             bare TDHF) matches an independent numpy build of the same kernel to 5e-9 \
             relative only at matched settings (exact-J SCF, [rpa] trunc_thresh = 0; the \
             default is 1e-4). Its PHYSICS is not validated: water/cc-pVDZ, RPAx@PBE, [gw] \
             scissor = 0.36 Ha gives 5.20 a.u. vs the DOSD reference 9.64, 46% low, and the \
             independent build gives the same 5.20. The same kernel gives C6 ~63% low \
             regardless of gap; do not use it for dispersion. At the default scissor = 0.0 \
             this kernel is prone to a genuine excitonic instability that yields a NEGATIVE \
             alpha diagonal (the independent build reproduces it); the run hard-errors \
             instead of returning it, so if the job aborts on an unphysical alpha diagonal, \
             set [gw] scissor to ~0.3-0.4 Ha rather than treating it as a crash.",
        ),
        energy: Some(Energy::OnReference(|r| {
            crate::run_tdhf_static_polarizability(
                r.cfg,
                r.sys,
                r.bs,
                r.result,
                r.budget_bytes,
                r.cert,
            )
        })),
        ..NONE
    },
    MethodEntry {
        kind: "ccsd",
        open_shell_hint: Some(UCCSD_ENERGY_ONLY),
        keys: mp2_keys(&[MP2_COMMON]),
        logs_result: true,
        energy: Some(Energy::OnReference(|r| {
            crate::run_ccsd(r.cfg, r.sys, r.bs, r.result, r.budget_bytes, r.cert)
        })),
        ..NONE
    },
    MethodEntry {
        kind: "ccd",
        open_shell_hint: Some(
            "no open-shell CCD exists in ferric; for an open-shell molecule use kind = \"ccsd\" \
             or \"ccsd(t)\" (spin-blocked UCCSD on a UHF reference)",
        ),
        keys: mp2_keys(&[MP2_COMMON]),
        logs_result: true,
        energy: Some(Energy::OnReference(|r| {
            crate::run_ccd(r.cfg, r.sys, r.bs, r.result, r.budget_bytes, r.cert)
        })),
        ..NONE
    },
    MethodEntry {
        kind: "ccsd(t)",
        open_shell_hint: Some(UCCSD_ENERGY_ONLY),
        keys: mp2_keys(&[MP2_COMMON]),
        logs_result: true,
        energy: Some(Energy::OnReference(|r| {
            crate::run_ccsd_t(r.cfg, r.sys, r.bs, r.result, r.budget_bytes, r.cert)
        })),
        ..NONE
    },
    MethodEntry {
        kind: "eom-ccsd",
        open_shell_hint: Some(
            "no open-shell EOM-CCSD exists in ferric; for an open-shell molecule use kind = \
             \"ccsd\" or \"ccsd(t)\" (spin-blocked UCCSD on a UHF reference)",
        ),
        keys: mp2_keys(&[MP2_COMMON]),
        logs_result: true,
        energy: Some(Energy::OnReference(|r| {
            crate::run_eom_ccsd(r.cfg, r.sys, r.bs, r.result, r.budget_bytes, r.cert)
        })),
        ..NONE
    },
    MethodEntry {
        kind: "cc2",
        open_shell_hint: Some(
            "no open-shell CC2 exists in ferric; for an open-shell molecule use kind = \"rimp2\" \
             or \"ccsd\" on a UHF reference",
        ),
        keys: mp2_keys(&[MP2_COMMON]),
        logs_result: true,
        preflight: Some(crate::preflight_cc2),
        energy: Some(Energy::OnReference(|r| {
            crate::run_cc2(r.cfg, r.sys, r.bs, r.result, r.budget_bytes, r.cert)
        })),
        ..NONE
    },
    MethodEntry {
        kind: "adc2",
        open_shell_hint: Some(
            "no open-shell ADC(2) exists in ferric; for excitations of an open-shell molecule \
             use kind = \"tda\" or \"tddft\"",
        ),
        keys: mp2_keys(&[MP2_COMMON]),
        logs_result: true,
        energy: Some(Energy::OnReference(|r| {
            crate::run_adc2(r.cfg, r.sys, r.bs, r.result, r.budget_bytes, r.cert)
        })),
        ..NONE
    },
    MethodEntry {
        kind: "linlccd",
        open_shell_hint: Some(UHF_ENERGY_ONLY),
        local: true,
        keys: Some(Keys {
            mp2: KeySet::By(key_table::linlccd_keys),
            ..Keys::NONE
        }),
        logs_result: true,
        preflight: Some(crate::preflight_linlccd),
        local_memory: Some(crate::local_linlccd_memory),
        energy: Some(Energy::OnReference(|r| {
            crate::run_linlccd(r.cfg, r.sys, r.bs, r.result, r.budget_bytes, r.cert)
        })),
        ..NONE
    },
    MethodEntry {
        kind: "drpa",
        open_shell_hint: Some(
            "dRPA (exact or local) runs on a single restricted occupied space; no open-shell \
             variant exists in the CLI (open-shell RPA is kind = \"rpa\")",
        ),
        local: true,
        keys: mp2_keys(&[
            MP2_COMMON,
            &["rpa_route", "rpa_local_fit", "rpa_propagator"],
        ]),
        logs_result: true,
        preflight: Some(crate::preflight_exact_drpa),
        local_memory: Some(|_, model, _, _| {
            crate::local_drpa_memory(model, ferric_mp2::drpa_amplitude::ACCELERATED_DIIS_SUBSPACE)
        }),
        energy: Some(Energy::OnReference(|r| {
            crate::run_drpa(r.cfg, r.sys, r.bs, r.result, r.budget_bytes, r.cert)
        })),
        ..NONE
    },
    MethodEntry {
        kind: "rpax",
        open_shell_hint: Some(UHF_ENERGY_ONLY),
        keys: mp2_keys(&[MP2_COMMON]),
        logs_result: true,
        preflight: Some(crate::preflight_rpax),
        energy: Some(Energy::OnReference(|r| {
            crate::run_rpax(r.cfg, r.sys, r.bs, r.result, r.budget_bytes, r.cert)
        })),
        ..NONE
    },
    MethodEntry {
        kind: "wb97x-l-v",
        functional: Functional::DoubleHybrid {
            name: || ferric_cc::double_hybrid::WB97X_L_V_NAME,
            mp2_based: false,
        },
        open_shell_hint: Some(
            "open-shell wB97X-L-V is library-only (ferric_cc::double_hybrid::u_solve_wb97x_l_v)",
        ),
        keys: mp2_keys(&[MP2_COMMON]),
        energy: Some(Energy::OwnReference(|r| {
            crate::run_wb97x_l_v_arm(r.cfg, r.sys, r.bs, r.rhf_config, r.budget_bytes)
        })),
        ..NONE
    },
    MethodEntry {
        kind: "b2plyp",
        functional: Functional::DoubleHybrid {
            name: || DoubleHybridKind::B2plyp.xc_name(),
            mp2_based: true,
        },
        keys: mp2_keys(&[MP2_COMMON]),
        energy: Some(Energy::OwnReference(|r| {
            crate::run_mp2_double_hybrid_arm(r, DoubleHybridKind::B2plyp)
        })),
        ..NONE
    },
    MethodEntry {
        kind: "dsd-pbep86",
        functional: Functional::DoubleHybrid {
            name: || DoubleHybridKind::DsdPbep86.xc_name(),
            mp2_based: true,
        },
        keys: mp2_keys(&[MP2_COMMON]),
        energy: Some(Energy::OwnReference(|r| {
            crate::run_mp2_double_hybrid_arm(r, DoubleHybridKind::DsdPbep86)
        })),
        ..NONE
    },
    MethodEntry {
        kind: "rt-tddft",
        functional: Functional::RealTime,
        keys: Some(Keys::NONE),
        warning: Some(
            "method.kind = \"rt-tddft\" is Smoke-grade (see site/src/reference/validation.md): \
             H2 and water in minimal and small bases only, against a PySCF-based propagation \
             and ferric's linear-response roots; closed shell, no meta-GGA or range separation.",
        ),
        before_scf: Some(crate::rt::refuse_before_scf),
        logs_result: true,
        energy: Some(Energy::OnReference(crate::rt::run_rt_arm)),
        ..NONE
    },
    MethodEntry {
        kind: "tda",
        functional: Functional::Tddft,
        keys: Some(Keys {
            mp2: KeySet::Groups(&[&["auxbasis"]]),
            tddft: true,
            ..Keys::NONE
        }),
        before_scf: Some(crate::refuse_tddft_xc_without_kernel),
        energy: Some(Energy::OnReference(|r| {
            crate::run_tddft_arm(r, TddftMethod::Tda)
        })),
        ..NONE
    },
    MethodEntry {
        kind: "tddft",
        functional: Functional::Tddft,
        keys: Some(Keys {
            mp2: KeySet::Groups(&[&["auxbasis"]]),
            tddft: true,
            ..Keys::NONE
        }),
        before_scf: Some(crate::refuse_tddft_xc_without_kernel),
        energy: Some(Energy::OnReference(|r| {
            crate::run_tddft_arm(r, TddftMethod::Casida)
        })),
        ..NONE
    },
    MethodEntry {
        kind: "casscf",
        keys: None,
        energy: Some(Energy::OwnPlan(crate::cas::run_cas)),
        ..NONE
    },
    MethodEntry {
        kind: "nevpt2",
        keys: None,
        energy: Some(Energy::OwnPlan(crate::cas::run_cas)),
        ..NONE
    },
    MethodEntry {
        kind: "opmp3",
        open_shell_hint: Some(NO_GRADIENT_OF_ANY_SHELL),
        local: true,
        keys: None,
        warning: Some(
            "method.kind = \"opmp3\" is Smoke-grade (see site/src/reference/validation.md): \
             the resummation reproduces the paper's per-reaction W4-17 errors from its W \
             matrices, ferric's own HF-reference W, E_HF and E_NBS match the paper's on six \
             small structures, and HF/PBE0 references match Q-Chem at cc-pVDZ; DFT references \
             beyond PBE0 and larger systems are not compared with an independent code.",
        ),
        preflight: Some(crate::preflight_opmp3),
        energy: Some(Energy::OwnPlan(crate::opmp3::run_opmp3)),
        ..NONE
    },
];

/// Whether two strings are equal, at compile time.
const fn same(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    if a.len() != b.len() {
        return false;
    }
    let mut i = 0;
    while i < a.len() {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    true
}

// The table and the list the Python bindings read name the same kinds in the
// same order, and every kind has a run function.
const _: () = {
    assert!(METHODS.len() == SUPPORTED_METHOD_KINDS.len());
    let mut i = 0;
    while i < METHODS.len() {
        assert!(same(METHODS[i].kind, SUPPORTED_METHOD_KINDS[i]));
        assert!(METHODS[i].energy.is_some());
        i += 1;
    }
};

/// The row of `kind`; `None` when no such kind exists.
pub(crate) fn find(kind: &str) -> Option<&'static MethodEntry> {
    METHODS.iter().find(|m| m.kind == kind)
}

/// The row of `kind`. An unknown kind gets a row that claims nothing, so a
/// section rule can refuse it or let it pass on to the unknown-kind message.
pub(crate) fn entry(kind: &str) -> &'static MethodEntry {
    static UNKNOWN: MethodEntry = NONE;
    find(kind).unwrap_or(&UNKNOWN)
}

/// The kinds `keep` selects, in table order.
pub(crate) fn kinds(keep: impl Fn(&MethodEntry) -> bool) -> Vec<&'static str> {
    METHODS.iter().filter(|m| keep(m)).map(|m| m.kind).collect()
}

/// [`kinds`] for a message: `"rimp2", "drpa"`.
pub(crate) fn quoted(keep: impl Fn(&MethodEntry) -> bool) -> String {
    kinds(keep)
        .iter()
        .map(|k| format!("\"{k}\""))
        .collect::<Vec<_>>()
        .join(", ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferric_core::capability::{
        CORRELATED_GRADIENT_KINDS, GRADIENT_KINDS, OPEN_SHELL_ENERGY_KINDS,
    };

    /// The columns that restate a route fact in more detail agree with the
    /// route table.
    #[test]
    fn rows_agree_with_the_route_table() {
        for m in METHODS {
            let kind = m.kind;
            assert_eq!(
                m.gradient_reference != GradientReference::None,
                CORRELATED_GRADIENT_KINDS.contains(&kind),
                "{kind}: gradient reference"
            );
            assert_eq!(
                matches!(m.frequencies, Some(Frequencies::Gradient(_))),
                CORRELATED_GRADIENT_KINDS.contains(&kind),
                "{kind}: gradient surface"
            );
            assert_eq!(
                (m.optimize.is_some(), m.frequencies.is_some()),
                (
                    GRADIENT_KINDS.contains(&kind),
                    GRADIENT_KINDS.contains(&kind)
                ),
                "{kind}: optimize, frequencies"
            );
            assert!(!m.md || m.is_scf(), "{kind}: md needs an SCF gradient");
            if m.open_shell != OpenShellSolve::Uhf {
                assert!(OPEN_SHELL_ENERGY_KINDS.contains(&kind), "{kind}");
            }
        }
    }

    /// A name outside the table claims nothing.
    #[test]
    fn an_unknown_kind_has_no_row() {
        for kind in ["", "lmp2", "RHF", "rhf "] {
            assert!(find(kind).is_none(), "{kind:?}");
            let m = entry(kind);
            assert!(!m.is_scf() && !m.local && !m.ri && !m.md && m.periodic.is_none());
        }
    }

    /// Every placeholder of a refusal hint is one the refusal fills in.
    #[test]
    fn open_shell_hints_hold_only_known_placeholders() {
        for m in METHODS {
            let hint = m.open_shell_hint.unwrap_or_default();
            let left = hint.replace("{kind}", "").replace("{task}", "");
            assert!(!left.contains(['{', '}']), "{}: {hint}", m.kind);
        }
    }
}
