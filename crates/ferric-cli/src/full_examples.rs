//! `examples/full/`: one input per `method.kind`, and one per switched-on
//! feature (`<name>+<feature>.toml`), with every key written out.
//!
//! Each file is a minimal input (the keys that have no default) expanded so
//! that every key of every section the run reads is either set to the value
//! the CLI would use when the key is omitted, or listed in a comment line:
//! `# key = value  # ...` when the default is "unset" (or another live key
//! excludes it), with an example value; `# key: ...` when this run does not
//! read it, with the reason.
//!
//! The files are generated from the table in this module:
//!
//! ```text
//! FERRIC_WRITE_FULL_EXAMPLES=1 cargo test -p ferric-cli --release full_example
//! ```
//!
//! and these tests hold them to it:
//!
//! * `full_examples_are_generated`: each file on disk equals what the table
//!   generates now, and no other `.toml` file sits in `examples/full/`;
//! * `full_examples_name_every_key_of_their_sections`: in each file, every
//!   serde field of every section (read from serde's own `FIELDS` table, so a
//!   new config field fails here until it is classified) appears as a key or
//!   as a comment line, and the file has every section its kind reads;
//! * `full_examples_together_write_every_key`: over all files, every key of
//!   every section of the input is written, or shown with an example value,
//!   except the few in [`NOT_WRITTEN`], each with its reason;
//! * `commented_example_values_parse`: each `# key = value` line is a valid
//!   key once uncommented;
//! * `full_examples_load`: each file passes `load_config`.
//!
//! That a written value IS the default is checked by running the CLI: the
//! integration test `tests/full_examples_anchor.rs` runs each file and the
//! minimal input in its header and requires identical run logs.
//!
//! Which sections a kind reads, and which keys of a section are active on its
//! default branch, are hand-listed here with the reason a key is not written.
//! The CLI's own lists win: a key the run refuses (`crate::key_table`, and
//! `READ_SCF_KEYS` of the CAS and OP-MP3 kinds) is never written, whatever its
//! row says.

use super::*;
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use ferric_scf::options::DEFAULT_JK_AUX;
use ferric_scf::scf_jk::defaults::{matched_ri_aux, UNMATCHED_RI_AUX};

/// The correlation set of an omitted `auxbasis`, for these light elements.
fn omitted_ri(orbital: &str) -> &'static str {
    matched_ri_aux(orbital).unwrap_or(UNMATCHED_RI_AUX)
}

/// One fully specified file: its name, and the minimal input it expands.
struct Target {
    name: &'static str,
    minimal: String,
}

const W_STO: &str =
    "[molecule]\nxyz = \"testdata/molecules/water.xyz\"\n[basis]\nname = \"sto-3g\"\n";
const W_631: &str =
    "[molecule]\nxyz = \"testdata/molecules/water.xyz\"\n[basis]\nname = \"6-31g\"\n";
const OH_STO: &str =
    "[molecule]\nxyz = \"testdata/molecules/oh.xyz\"\nmultiplicity = 2\n[basis]\nname = \"sto-3g\"\n";
const OH_631: &str =
    "[molecule]\nxyz = \"testdata/molecules/oh.xyz\"\nmultiplicity = 2\n[basis]\nname = \"6-31g\"\n";
const H2_STO: &str =
    "[molecule]\nxyz = \"testdata/molecules/h2.xyz\"\n[basis]\nname = \"sto-3g\"\n";
const H2_631: &str = "[molecule]\nxyz = \"testdata/molecules/h2.xyz\"\n[basis]\nname = \"6-31g\"\n";

/// The fully specified files. `minimal` holds only the method and the keys
/// with no default; a `<name>+<feature>` file adds the keys that switch the
/// feature on.
fn targets() -> Vec<Target> {
    let t = |name: &'static str, mol: &str, rest: &str| Target {
        name,
        minimal: format!("{mol}{rest}"),
    };
    vec![
        t("rhf", W_STO, "[method]\nkind = \"rhf\"\n"),
        t("rhf-optimize", H2_631, "[method]\nkind = \"rhf\"\ntask = \"optimize\"\n"),
        t("rhf-frequencies", W_STO, "[method]\nkind = \"rhf\"\ntask = \"frequencies\"\n"),
        t("uhf", OH_STO, "[method]\nkind = \"uhf\"\n"),
        t("rohf", OH_STO, "[method]\nkind = \"rohf\"\n"),
        t("ksdft", W_STO, "[method]\nkind = \"ksdft\"\n[dft]\nfunctional = \"LDA\"\n"),
        t("ksdft-optimize", H2_631, "[method]\nkind = \"ksdft\"\ntask = \"optimize\"\n[dft]\nfunctional = \"LDA\"\n"),
        t("ksdft-frequencies", W_STO, "[method]\nkind = \"ksdft\"\ntask = \"frequencies\"\n[dft]\nfunctional = \"LDA\"\n"),
        t("rimp2", W_STO, "[method]\nkind = \"rimp2\"\n"),
        t("rimp2-optimize", H2_631, "[method]\nkind = \"rimp2\"\ntask = \"optimize\"\n"),
        t("rimp2-frequencies", H2_631, "[method]\nkind = \"rimp2\"\ntask = \"frequencies\"\n"),
        t("mp3", W_STO, "[method]\nkind = \"mp3\"\n"),
        t("oo-rimp2", W_STO, "[method]\nkind = \"oo-rimp2\"\n"),
        t("att-rimp2", W_STO, "[method]\nkind = \"att-rimp2\"\n"),
        t("mp2-v", W_STO, "[method]\nkind = \"mp2-v\"\n"),
        t("scs-mp2", W_STO, "[method]\nkind = \"scs-mp2\"\n"),
        // The four SCS-MP2(2terfc) parameters are fitted in aug-cc-pVTZ only;
        // in any other basis they are required.
        t(
            "scs-mp2-2terfc",
            W_STO,
            "[method]\nkind = \"scs-mp2-2terfc\"\n[mp2]\nr0_bonded = 0.75\nr0_nonbonded = 1.05\nc_os = 1.27\nc_ss = 4.05\n",
        ),
        t("laplace-mp2", W_STO, "[method]\nkind = \"laplace-mp2\"\n"),
        t("laplace-sos-mp2", W_STO, "[method]\nkind = \"laplace-sos-mp2\"\n"),
        t("rpa", W_STO, "[method]\nkind = \"rpa\"\n"),
        t("pdep-rpa", W_STO, "[method]\nkind = \"pdep-rpa\"\n"),
        t("rs-mp2-rpa", W_STO, "[method]\nkind = \"rs-mp2-rpa\"\n"),
        t("gw", W_631, "[method]\nkind = \"gw\"\n"),
        t("bse-tda", W_631, "[method]\nkind = \"bse-tda\"\n"),
        t(
            "tdhf-static-polarizability",
            W_631,
            "[method]\nkind = \"tdhf-static-polarizability\"\n[rpa]\nxc = \"PBE\"\n[gw]\nscissor = 0.36\n",
        ),
        t("ccsd", W_STO, "[method]\nkind = \"ccsd\"\n"),
        t("ccd", W_STO, "[method]\nkind = \"ccd\"\n"),
        t("ccsd(t)", W_STO, "[method]\nkind = \"ccsd(t)\"\n"),
        t("eom-ccsd", W_STO, "[method]\nkind = \"eom-ccsd\"\n"),
        t("cc2", W_STO, "[method]\nkind = \"cc2\"\n"),
        t("adc2", W_STO, "[method]\nkind = \"adc2\"\n"),
        t("rt-tddft", H2_STO, "[method]\nkind = \"rt-tddft\"\n"),
        t("rt-tddft+gaussian", H2_STO, "[method]\nkind = \"rt-tddft\"\n[rt]\nfield = \"gaussian\"\namplitude = 0.01\nomega = 0.5\ncenter = 10.0\nwidth = 3.0\ndensity_cubes = \"target/h2-rt\"\n"),
        t("linlccd", W_STO, "[method]\nkind = \"linlccd\"\n"),
        t("drpa", W_STO, "[method]\nkind = \"drpa\"\n"),
        t("rpax", W_STO, "[method]\nkind = \"rpax\"\n"),
        t("wb97x-l-v", W_STO, "[method]\nkind = \"wb97x-l-v\"\n"),
        t("b2plyp", W_STO, "[method]\nkind = \"b2plyp\"\n"),
        t("dsd-pbep86", W_STO, "[method]\nkind = \"dsd-pbep86\"\n"),
        t("tda", W_631, "[method]\nkind = \"tda\"\n[tddft]\nxc = \"PBE\"\n"),
        t("tddft", W_631, "[method]\nkind = \"tddft\"\n[tddft]\nxc = \"PBE\"\n"),
        t(
            "casscf",
            W_STO,
            "[method]\nkind = \"casscf\"\n[cas]\nn_active = 4\nn_elec_active = [2, 2]\n",
        ),
        t(
            "nevpt2",
            W_STO,
            "[method]\nkind = \"nevpt2\"\n[cas]\nn_active = 4\nn_elec_active = [2, 2]\n",
        ),
        t("opmp3", W_631, "[method]\nkind = \"opmp3\"\n"),
        // The open-shell energy routes (a UHF reference): U-MP3, LinLCCD
        // (`hh` and `drivers-only`) and RPAx.
        t("mp3-open-shell", OH_STO, "[method]\nkind = \"mp3\"\n"),
        t("linlccd-open-shell", OH_STO, "[method]\nkind = \"linlccd\"\n"),
        t("rpax-open-shell", OH_STO, "[method]\nkind = \"rpax\"\n"),
        t("rimp2-open-shell", OH_STO, "[method]\nkind = \"rimp2\"\n"),
        t("gw-open-shell", OH_631, "[method]\nkind = \"gw\"\n"),
        t("rpa-optimize", H2_631, "[method]\nkind = \"rpa\"\ntask = \"optimize\"\n"),
        t("rhf-md", H2_STO, "[method]\nkind = \"rhf\"\ntask = \"md\"\n[md]\nn_steps = 5\n"),
        // One switched-on feature each, so that the keys it reads are written
        // at their defaults.
        t("rhf-md+berendsen", H2_STO, "[method]\nkind = \"rhf\"\ntask = \"md\"\n[md]\nn_steps = 5\nthermostat = \"berendsen\"\ntemperature_k = 300.0\ntau_fs = 50.0\n"),
        t("rhf-md+langevin", H2_STO, "[method]\nkind = \"rhf\"\ntask = \"md\"\n[md]\nn_steps = 5\nthermostat = \"langevin\"\ntemperature_k = 300.0\nfriction_per_ps = 1.0\n"),
        t("rhf+cosx", W_STO, "[method]\nkind = \"rhf\"\n[scf]\nk_builder = \"cosx\"\n"),
        t("rhf+rijk", W_STO, "[method]\nkind = \"rhf\"\n[scf]\ndf_j_aux = \"def2-universal-jkfit\"\ndf_k_aux = \"def2-universal-jkfit\"\n"),
        t("rhf+mixed", W_STO, "[method]\nkind = \"rhf\"\n[scf]\ndf_j_aux = \"def2-universal-jkfit\"\ndf_k_aux = \"def2-universal-jkfit\"\n[precision]\nmode = \"mixed\"\nmixed_kernels = [\"dfj-f32\"]\n"),
        t("rhf+adiis", W_STO, "[method]\nkind = \"rhf\"\n[scf]\ndiis = \"adiis\"\n"),
        t("rhf+guess-basis", W_631, "[method]\nkind = \"rhf\"\n[scf]\nguess_basis = \"sto-3g\"\n"),
        t("rhf+stability", W_STO, "[method]\nkind = \"rhf\"\n[scf]\ncheck_stability = true\n"),
        t("rhf+symmetry", W_STO, "[method]\nkind = \"rhf\"\n[scf]\nsymmetry = true\n"),
        t("rhf+cosmo", W_STO, "[method]\nkind = \"rhf\"\n[cosmo]\nepsilon = 78.4\n"),
        t("rhf+external-potential", W_STO, "[method]\nkind = \"rhf\"\n[external_potential]\npoint_charges = [{ q = 0.5, x = 0.0, y = 0.0, z = 6.0 }]\n"),
        t("rhf+qmmm", W_STO, "[method]\nkind = \"rhf\"\n[qmmm]\npqr = \"testdata/molecules/water_thole_sites.pqr\"\nqm_indices = [0, 1, 2]\npolarizabilities_angstrom3 = [0.0, 0.0, 0.0, 0.0740923557432, 0.0740923557432, 0.163003182635]\n"),
        t("ksdft+rsh", W_STO, "[method]\nkind = \"ksdft\"\n[dft]\nfunctional = \"wB97X-V\"\n[scf]\nrsh_lr_exchange = \"cosx\"\nrsh_lr_anchor = \"link\"\n"),
        t("ksdft+cell", "[molecule]\nxyz = \"testdata/molecules/h_atom.xyz\"\nmultiplicity = 2\n[basis]\nname = \"sto-3g\"\n", "[method]\nkind = \"ksdft\"\n[dft]\nfunctional = \"LDA\"\n[cell]\nlattice = [[2.1, 0.0, 0.0], [0.0, 2.1, 0.0], [0.0, 0.0, 2.1]]\n"),
        t("ksdft-optimize+cell", "[molecule]\nxyz = \"testdata/molecules/he_atom.xyz\"\n[basis]\nname = \"sto-3g\"\n", "[method]\nkind = \"ksdft\"\ntask = \"optimize\"\n[dft]\nfunctional = \"LDA\"\n[cell]\nunit = \"bohr\"\nlattice = [[5.2, 0.0, 0.0], [0.0, 5.2, 0.0], [0.0, 0.0, 5.2]]\nkmesh = [2, 2, 2]\nn_radial = 30\nn_angular = 50\n[optimize]\ncell = \"isotropic\"\n"),
        t("rpa+cell", H2_STO, "[method]\nkind = \"rpa\"\n[cell]\nunit = \"bohr\"\nlattice = [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]]\nkmesh = [1, 1, 2]\njk = \"rsgdf\"\nauxbasis = \"cc-pvdz-ri\"\ndenominators = \"shifted\"\n"),
        t("uhf+cdft", "[molecule]\nxyz = \"testdata/molecules/lih.xyz\"\n[basis]\nname = \"sto-3g\"\n", "[method]\nkind = \"uhf\"\n[cdft]\nconstraint = [{ atoms = [0], target = 2.2, kind = \"charge\" }]\n"),
        t("rimp2+rijk", W_STO, "[method]\nkind = \"rimp2\"\n[scf]\njk = \"rijk\"\n"),
        t("rimp2+accd", W_631, "[method]\nkind = \"rimp2\"\n[mp2]\nauxbasis = \"accd\"\n"),
        t("rimp2+df-increments", W_STO, "[method]\nkind = \"rimp2\"\n[scf]\ndf_increments = true\n"),
        t("rimp2+local", W_631, "[method]\nkind = \"rimp2\"\n[local]\nscheme = \"amplitude-threshold\"\neps = 1e-4\n"),
        t("rimp2+local-direct", W_631, "[method]\nkind = \"rimp2\"\n[local]\nscheme = \"amplitude-threshold\"\neps = 1e-4\nintegral_direct = true\nvirtual_space = \"local\"\n"),
        t("rimp2+omega-ri", W_STO, "[method]\nkind = \"rimp2\"\n[ri]\nmetric = \"erfc\"\nomega_bohr = 0.3\n"),
        t("rimp2+f12", "[molecule]\nxyz = \"testdata/molecules/h2.xyz\"\n[basis]\nname = \"cc-pvdz-f12\"\n", "[method]\nkind = \"rimp2\"\n[f12]\ncabs = \"cc-pvdz-f12-optri\"\n"),
        t("rimp2+gpu", W_STO, "[method]\nkind = \"rimp2\"\n[gpu]\nmode = \"auto\"\n"),
        t("att-rimp2+terfc", W_STO, "[method]\nkind = \"att-rimp2\"\n[mp2]\natt_operator = \"terfc\"\natt_r0 = 1.05\n"),
        t("rs-mp2-rpa+terf", W_STO, "[method]\nkind = \"rs-mp2-rpa\"\n[mp2]\nattenuator = \"terf\"\n"),
        t("rs-mp2-rpa+local", W_631, "[method]\nkind = \"rs-mp2-rpa\"\n[local]\nscheme = \"amplitude-threshold\"\neps = 1e-4\nsubtraction = \"matched\"\n"),
        t("laplace-mp2+cdd", W_STO, "[method]\nkind = \"laplace-mp2\"\n[mp2]\ncdd_tol = 0.0\n"),
        t("laplace-sos-mp2+ao-sparse", W_STO, "[method]\nkind = \"laplace-sos-mp2\"\n[mp2]\nsos_formulation = \"ao-sparse\"\ndomain_cutoff_bohr = 12.0\n"),
        t("drpa+local", W_631, "[method]\nkind = \"drpa\"\n[local]\nscheme = \"amplitude-threshold\"\neps = 1e-4\n"),
        t("pdep-rpa+exports", H2_STO, "[method]\nkind = \"pdep-rpa\"\n[rpa]\nexport_npz = \"target/h2-rpa.npz\"\nexport_eigpot_prefix = \"target/h2-rpa\"\n"),
        t("gw+evgw0", W_631, "[method]\nkind = \"gw\"\n[gw]\nmethod = \"evgw0\"\n"),
        t("tda+pcm", W_631, "[method]\nkind = \"tda\"\n[tddft]\nxc = \"PBE\"\n[pcm]\nsolvent = \"water\"\n"),
        t("casscf+ri", W_STO, "[method]\nkind = \"casscf\"\n[cas]\nn_active = 4\nn_elec_active = [2, 2]\nintegrals = \"ri\"\nauxbasis = \"def2-universal-jkfit\"\n"),
        t("casscf+direct", W_STO, "[method]\nkind = \"casscf\"\n[cas]\nn_active = 4\nn_elec_active = [2, 2]\nintegrals = \"direct\"\n"),
        t("opmp3+ri", W_631, "[method]\nkind = \"opmp3\"\n[opmp3]\nintegrals = \"ri\"\nauxbasis = \"cc-pvdz-ri\"\n"),
    ]
}

/// What a file says about one key.
enum Line {
    /// Written with this TOML value: the value an omitted key resolves to.
    Set(String),
    /// Written as a commented `# key = <example>` line: the default is
    /// "absent", which no value expresses, or another live key of the file
    /// excludes it. `(example value, what holds without it)`.
    Unset(&'static str, &'static str),
    /// Not written: read only under another key's value or by another kind.
    Off(&'static str),
}
use Line::{Off, Set, Unset};

/// A value the code computes, written as TOML (`Debug` of a number, bool,
/// string or list is its TOML spelling).
fn v(x: impl std::fmt::Debug) -> Line {
    Set(format!("{x:?}"))
}
/// A COSX grid table; every default COSX grid is pruned with `sgx`.
fn cosx_grid(g: &ferric_dft::grid::AtomicGridConfig) -> Line {
    Set(format!(
        "{{ radial = {}, angular = {}, prune = \"sgx\" }}",
        g.n_radial, g.n_angular
    ))
}
fn scf0() -> ScfCfg {
    ScfCfg::default()
}
fn cosx0() -> ferric_scf::cosx_k::CosxConfig {
    ferric_scf::cosx_k::CosxConfig::default()
}
fn stability0() -> ferric_scf::stability::StabilityLimits {
    ferric_scf::stability::StabilityLimits::default()
}
fn optimize0() -> ferric_scf::optimize::OptimizeConfig {
    ferric_scf::optimize::OptimizeConfig::default()
}
fn rhf0() -> ferric_scf::rhf::RhfConfig {
    ferric_scf::rhf::RhfConfig::default()
}
fn gw0() -> ferric_gw::GwConfig {
    GwCfg::default().solver_config().unwrap()
}
fn mp2_defaults() -> Mp2Cfg {
    Mp2Cfg::default()
}
fn direct0() -> ferric_mp2::lmp2_direct::DirectConfig {
    ferric_mp2::lmp2_direct::DirectConfig::production()
}
fn vvhv0() -> ferric_mp2::vvhv_local::LocalVvhvConfig {
    ferric_mp2::vvhv_local::LocalVvhvConfig::default()
}
fn eom0() -> ferric_cc::eom_ccsd::EomCcsdConfig {
    ferric_cc::eom_ccsd::EomCcsdConfig::default()
}
fn adc0() -> ferric_cc::adc2::Adc2Config {
    ferric_cc::adc2::Adc2Config::default()
}
fn npz0() -> ferric_rpa::property_bundle::PdepPropertyRequest {
    ferric_rpa::property_bundle::PdepPropertyRequest::default()
}
fn rt_cubes0() -> ferric_rt::DensityCubes {
    ferric_rt::DensityCubes::new("")
}
fn cube0() -> ferric_export::pdep_bundle::EigpotCubeSpec {
    ferric_export::pdep_bundle::EigpotCubeSpec::default()
}
fn cdd0() -> ferric_mp2::omega_ri_cdd::OmegaRiCddConfig {
    ferric_mp2::omega_ri_cdd::OmegaRiCddConfig::default()
}
fn md0() -> ferric_md::MdConfig {
    ferric_md::MdConfig::default()
}

fn s(v: &str) -> Line {
    Set(format!("{v:?}"))
}
fn n(v: &str) -> Line {
    Set(v.to_string())
}

/// The run a minimal input describes, as the rules below need it.
struct Ctx {
    kind: String,
    task: String,
    mult: usize,
    basis: String,
    /// The minimal input: the keys it sets decide which others are read.
    min: toml::Table,
}

impl Ctx {
    fn new(text: &str) -> (Self, Config) {
        let min: toml::Table = toml::from_str(text).expect("the input parses");
        let cfg: Config = toml::from_str(text).expect("the input is a Config");
        let ctx = Ctx {
            kind: cfg.method.kind.clone(),
            task: cfg.method.task.clone(),
            mult: cfg.molecule.multiplicity,
            basis: cfg.basis.name.clone().unwrap_or_default(),
            min,
        };
        (ctx, cfg)
    }
    fn section(&self, sec: &str) -> bool {
        self.min.contains_key(sec)
    }
    /// The minimal input sets `[sec] key`.
    fn has(&self, sec: &str, key: &str) -> bool {
        minimal_value(&self.min, sec, key).is_some()
    }
    /// The minimal input sets `[sec] key = "value"`.
    fn on(&self, sec: &str, key: &str, value: &str) -> bool {
        minimal_value(&self.min, sec, key) == Some(format!("{value:?}"))
    }
    /// The minimal input sets `[sec] key = true`.
    fn flag(&self, sec: &str, key: &str) -> bool {
        minimal_value(&self.min, sec, key).as_deref() == Some("true")
    }
    /// `on` where the run reads the key, else `Off(off)`.
    fn when(&self, read: bool, on: Line, off: &'static str) -> Line {
        if read {
            on
        } else {
            Off(off)
        }
    }
    /// A real-time run with a delta kick (the default field).
    fn rt_kick(&self) -> bool {
        !self.has("rt", "field") || self.on("rt", "field", "kick")
    }
    /// A local (amplitude-threshold) run.
    fn local(&self) -> bool {
        self.on("local", "scheme", "amplitude-threshold")
    }
    /// A local run of the MP2 family, which has the full set of `[local]` keys.
    fn local_mp2(&self) -> bool {
        self.local() && self.is(&["rimp2", "att-rimp2"])
    }
    fn local_direct(&self) -> bool {
        self.flag("local", "integral_direct")
    }
    fn local_virtuals(&self) -> bool {
        self.on("local", "virtual_space", "local")
    }
    /// The reference SCF builds K by COSX.
    fn cosx(&self) -> bool {
        self.on("scf", "k_builder", "cosx") || self.on("scf", "jk", "rijcosx")
    }
    /// COSX builds K, or the long-range band of a range-separated hybrid.
    fn any_cosx(&self) -> bool {
        self.cosx() || self.on("scf", "rsh_lr_exchange", "cosx")
    }
    fn cell(&self) -> bool {
        self.section("cell")
    }
    fn kpts(&self) -> bool {
        self.has("cell", "kmesh")
    }
    fn rsgdf(&self) -> bool {
        self.on("cell", "jk", "rsgdf")
    }
    /// A periodic Kohn-Sham run.
    fn cell_ks(&self) -> bool {
        self.cell() && self.is(&["ksdft"])
    }
    fn cell_relax(&self) -> bool {
        self.on("optimize", "cell", "full") || self.on("optimize", "cell", "isotropic")
    }
    /// Why `[sec] key` is not read by a run that checks its own keys.
    fn foreign(&self, sec: &str, key: &str) -> Option<&'static str> {
        let scf = |read: &[&str], why| (sec == "scf" && !read.contains(&key)).then_some(why);
        if self.cell() {
            let conv = if self.kpts() {
                "energy_conv"
            } else {
                "density_conv"
            };
            let other = sec == "dft" && key != "functional";
            return scf(&["max_iter", conv], CELL_SCF).or(other.then_some(CELL_SCF));
        }
        if self.section("cdft") {
            return scf(crate::cdft::READ_SCF_KEYS, CDFT_SCF);
        }
        match self.kind.as_str() {
            "casscf" | "nevpt2" => scf(crate::cas::READ_SCF_KEYS, OWN_START_CAS),
            "opmp3" => scf(crate::opmp3::READ_SCF_KEYS, OWN_START),
            _ => None,
        }
    }
    fn is(&self, kinds: &[&str]) -> bool {
        kinds.contains(&self.kind.as_str())
    }
    /// `line`, but for a local `rs-mp2-rpa` run, which refuses the key.
    fn unless_local_ranges(&self, line: Line) -> Line {
        if self.local() && self.is(&["rs-mp2-rpa"]) {
            Off("refused with [local]: use a separate input without that section")
        } else {
            line
        }
    }

    /// A key of the full-rank `drpa`, which `[local]` replaces by its own solver.
    fn full_rank_rpa(&self, value: Line, otherwise: &'static str) -> Line {
        if self.local() {
            Off("[local] has its own solver")
        } else {
            self.only(&["drpa"], value, otherwise)
        }
    }

    /// `on` for the `kinds` that read the key, else `Off(off)`: the one rule
    /// most rows of [`keys`] state, kept out of the table's own branches.
    fn only(&self, kinds: &[&str], on: Line, off: &'static str) -> Line {
        if self.is(kinds) {
            on
        } else {
            Off(off)
        }
    }
    fn energy(&self) -> bool {
        self.task == "energy"
    }
    /// CASSCF, SC-NEVPT2 and OP-MP3 run their own reference SCF.
    fn own_start(&self) -> bool {
        self.is(&["casscf", "nevpt2", "opmp3"])
    }
    /// The SCF-only kinds.
    fn scf_kind(&self) -> bool {
        self.is(&["rhf", "uhf", "rohf", "ksdft"])
    }
    /// `[scf] jk` governs the reference.
    fn reads_jk(&self) -> bool {
        scf_jk_governs(&self.kind, &self.task) && self.mult == 1
    }
    /// The run fits J and K when no key says otherwise: the optimizations and
    /// frequencies of the MP2 family and of `ksdft`, and any run whose
    /// minimal input names the fit.
    fn fits_jk(&self) -> bool {
        let named = self.has("scf", "df_k_aux") || self.on("scf", "jk", "rijk");
        named || !self.energy() && (self.reads_jk() || self.ks_geometry())
    }
    /// A Kohn-Sham geometry task, fitted on `def2-universal-jkfit`.
    fn ks_geometry(&self) -> bool {
        self.is(&["ksdft"]) && !self.energy()
    }
    /// The double hybrids, which build their own Kohn-Sham reference.
    fn double_hybrid(&self) -> bool {
        self.is(&["wb97x-l-v", "b2plyp", "dsd-pbep86"])
    }
    /// An `[scf] rsh_lr_*` key's line: `read` where the reference is a
    /// closed-shell range-separated RKS (wB97X-L-V), whose long-range
    /// exchange reads them, else not read.
    fn rsh_lr(&self, read: Line) -> Line {
        self.rsh_lr_or(read, Off(RSH_LR))
    }
    /// `yes` on such a reference, else `no`.
    fn rsh_lr_or(&self, yes: Line, no: Line) -> Line {
        let functional = self.on("dft", "functional", "wB97X-V") && self.energy();
        if (functional || self.is(&["wb97x-l-v"])) && self.mult == 1 {
            yes
        } else {
            no
        }
    }
    /// The run builds a Kohn-Sham grid (gw excepted: it refuses grid keys;
    /// the rt-tddft files are Hartree-Fock).
    fn ks_grid(&self) -> bool {
        self.is(&["ksdft", "tda", "tddft"]) || self.double_hybrid()
    }
    /// The reference SCF builds four-centre K.
    fn exact_k(&self) -> bool {
        !self.own_start() && !self.fits_jk()
    }
    /// The run's reference is the shared correlated one, which
    /// `[scf] save_reference` / `read_reference` / `reference_file` checkpoint.
    fn reference_io(&self) -> bool {
        self.energy() && !self.own_start() && !self.scf_kind() && !self.double_hybrid()
    }
    /// The `rhf` and `ksdft` energies, exact J/K by default: the DF-guess
    /// pre-stage runs before their convergence ladder when `df_guess` is on.
    fn ladder_df_guess(&self) -> bool {
        let plain = self.mult == 1 && !self.fits_jk() && self.own_guess().is_none();
        self.is(&["rhf", "ksdft"]) && self.energy() && plain
    }
    /// The key of an `rhf` or `ksdft` run that leaves no room for the DF-guess
    /// pre-stage: `df_guess = true` beside it is refused.
    fn own_guess(&self) -> Option<&'static str> {
        if self.flag("scf", "symmetry") {
            Some("refused with symmetry = true")
        } else if self.has("scf", "guess_basis") {
            Some("refused with guess_basis")
        } else {
            None
        }
    }
    /// The closed-shell, non-laddered reference SCF that reads `df_guess`
    /// and `df_increments`.
    fn df_guess_path(&self) -> bool {
        self.mult == 1
            && !self.own_start()
            && !self.is(&["rhf", "ksdft"])
            && !self.fits_jk()
            && !self.double_hybrid()
            && !self.flag("scf", "df_increments")
    }
    /// The defaulted DF-guess pre-stage runs: on [`Self::df_guess_path`]
    /// and before the `rhf` and `ksdft` ladders.
    fn df_guess_runs(&self) -> bool {
        self.df_guess_path() || self.ladder_df_guess()
    }
}

/// One key: its section, name, one-line meaning, and what a file says.
struct Key {
    section: &'static str,
    key: &'static str,
    doc: &'static str,
    line: fn(&Ctx) -> Line,
}

macro_rules! key {
    ($sec:literal, $key:literal, $doc:literal, $line:expr) => {
        Key {
            section: $sec,
            key: $key,
            doc: $doc,
            line: $line,
        }
    };
}

const OWN_START: &str = "refused: this kind runs its own reference SCF, which reads only \
                         max_iter, energy_conv and density_conv";
const OWN_START_CAS: &str = "refused: this kind runs its own reference SCF, which reads only \
                             max_iter, energy_conv, density_conv, gc_rotation, jk_digest and \
                             gc_kernel";
const REFUSED: &str = "refused: this run does not read it";
const UNUSED: &str =
    "this run does not use it: a warning at the default, an error at another value";
const CELL_SCF: &str = "refused: a periodic run reads only max_iter, density_conv (Gamma point) \
                        or energy_conv (k-point mesh), and [dft] functional";
const CDFT_SCF: &str = "refused: a constrained-DFT run does not read it";
const COSX: &str = "only with k_builder = \"cosx\" or jk = \"rijcosx\"";
/// [`COSX`] for a closed-shell range-separated reference, whose long-range
/// COSX band (`rsh_lr_exchange = "cosx"`) reads the grid and kernel keys.
const COSX_OR_LR: &str = "only with k_builder = \"cosx\", jk = \"rijcosx\" or \
                          rsh_lr_exchange = \"cosx\"";
/// The final-grid keys there: the long-range band has no final pass.
const COSX_FINAL_LR: &str = "only with k_builder = \"cosx\" or jk = \"rijcosx\"; refused \
                             with rsh_lr_exchange = \"cosx\"";
const RSH_LR: &str =
    "only for a closed-shell range-separated hybrid energy (unsupported on this run, not ignored)";
const FOUR_CENTRE: &str = "only on a four-centre exchange route; this run fits K";
/// The direct J/K digest is read by a four-centre J build too (`DirectJ`
/// next to a fitted K); every run this note is printed for fits both.
const FOUR_CENTRE_JK: &str = "only on a four-centre J or K route; this run fits both";
const STABILITY_100: &str = "only with check_stability or stability_descent (default 100)";
const STABILITY_40: &str = "only with check_stability or stability_descent (default 40)";
const NO_GRID: &str = "only on a run with a Kohn-Sham grid";
const NPZ: &str = "only with export_npz";
const LOCAL: &str = "only with scheme = \"amplitude-threshold\"";
const KPTS: &str = "only with kmesh";
const CELL_KS: &str = "Kohn-Sham runs only";
const RSGDF: &str = "only with jk = \"rsgdf\"";
const PERIODIC_RPA: &str = "rpa and pdep-rpa only";
const POLARIZABLE: &str = "only with polarizabilities_angstrom3";

/// Every key the files may mention, in file order within each section.
fn keys() -> Vec<Key> {
    vec![
        // ---- [molecule] / [basis] / [method]: the required keys come from
        // the minimal input; the rest are listed here.
        key!("molecule", "xyz", "XYZ geometry in Angstrom, relative to the working directory (required)", |_| Off("required")),
        key!("molecule", "charge", "total charge", |_| n("0")),
        key!("molecule", "multiplicity", "2S + 1", |c| Set(c.mult.to_string())),
        key!("basis", "name", "bundled basis name, case-insensitive (required unless path is set)", |_| Off("required")),
        key!("basis", "path", "Gaussian-94 basis file", |_| Unset("\"my-basis.gbs\"", "name selects a bundled basis; read only without name")),
        key!("basis", "aux_threshold", "Hartree; accuracy of a fitting basis spelled \"acd\" or \"accd\", generated from the orbital basis", |c| c.when(c.on("mp2", "auxbasis", "accd"), v(ferric_core::basis::acd::DEFAULT_THRESHOLD), "only with a fitting basis spelled \"acd\" or \"accd\" (default 1e-5)")),
        key!("method", "kind", "the method (required)", |_| Off("required")),
        key!("method", "task", "energy | optimize | frequencies | md", |c| s(&c.task)),
        // ---- [scf]
        key!("scf", "max_iter", "SCF iteration cap", |_| v(scf0().max_iter)),
        key!("scf", "energy_conv", "energy-change bound, a sanity bound and not the convergence signal", |c| if c.is(&["opmp3"]) { n("1e-10") } else if c.cell() { n("1e-12") } else { v(scf0().energy_conv) }),
        key!("scf", "density_conv", "density-change threshold, the convergence signal", |c| {
            if c.cell() {
                n("1e-10")
            } else if crate::config::re_solves_reference(&c.kind, &c.task) {
                n("1e-9")
            } else if crate::methods::entry(&c.kind).is_scf() {
                v(scf0().density_conv)
            } else {
                v(ferric_scf::options::CORRELATED_REFERENCE_DENSITY_CONV)
            }
        }),
        key!("scf", "density_max_conv", "exit test on the largest density change (ORCA TolMaxP)", |_| Unset("1e-5", "no max-element test; the density and energy changes gate the exit, with the orbital-gradient check")),
        key!("scf", "diis_size", "DIIS subspace size", |_| v(scf0().diis_size)),
        key!("scf", "diis", "pulay | adiis | ediis", |c| if c.mult == 1 { s("pulay") } else { Off("the open-shell SCF runs Pulay DIIS; adiis/ediis are refused") }),
        key!("scf", "diis_switch_thresh", "error level where ADIIS/EDIIS hand over to Pulay", |c| c.when(c.on("scf", "diis", "adiis"), v(rhf0().diis_switch_thresh), "only with diis = \"adiis\" or \"ediis\" (default 1e-1)")),
        key!("scf", "smearing_sigma", "Fermi-Dirac smearing width, Hartree", |c| if c.mult == 1 { Unset("0.01", "integer occupations") } else { Off("closed-shell SCF only") }),
        key!("scf", "guess", "minao | sad (alias of minao) | hcore", |_| s("minao")),
        key!("scf", "guess_basis", "secondary-basis guess: converge in this basis first, then project", |_| Unset("\"sto-3g\"", "no secondary-basis guess")),
        key!("scf", "guess_projection", "fock | overlap", |c| c.when(c.has("scf", "guess_basis"), s("fock"), "only with guess_basis (default \"fock\")")),
        key!("scf", "soscf", "second-order (Newton) step in the SCF tail", |_| n("false")),
        key!("scf", "aurora", "AURORA auxiliary-curvature accelerator", |c| if c.is(&["rhf"]) && c.mult == 1 { n("false") } else { Off("closed-shell rhf only") }),
        key!("scf", "trah_trigger", "DIIS error below which the TRAH solver takes over", |c| if c.is(&["rhf", "uhf"]) { Unset("0.1", "TRAH off") } else { Off("rhf and uhf only") }),
        key!("scf", "integral_thresh", "integral screening threshold", |_| v(scf0().integral_thresh)),
        key!("scf", "eri_precision", "libint primitive-screening precision, 0 to 1e-8 (omitted: FERRIC_ERI_PRECISION, else 1e-20)", |_| n("1e-20")),
        key!("scf", "jk_storage", "RI tensor storage: auto | memory | disk | direct | split", |c| if c.fits_jk() { s("auto") } else { Off("only with RI-J or RI-K") }),
        key!("scf", "ri_j_precision", "RI-J tensor storage precision: f32 | f64 (omitted: f64)", |c| {
            if c.on("precision", "mode", "mixed") { Off("mixed_kernels sets it") } else if c.fits_jk() { s("f64") } else { Off("only with RI-J") }
        }),
        key!("scf", "ri_k_precision", "RI-K tensor storage precision: f64 | f32", |c| if c.fits_jk() { s("f64") } else { Off("only with RI-K") }),
        key!("scf", "ri_k_local", "local RI-K tolerance in Hartree, (0, 1e-2] (omitted: FERRIC_RI_K_LOCAL, then off)", |c| if c.fits_jk() { Unset("1e-6", "off") } else { Off("only with RI-K") }),
        key!("scf", "ri_k_local_aux", "with ri_k_local: fit with nearby auxiliary functions only (omitted: FERRIC_RI_K_LOCAL_AUX, then off)", |c| if c.fits_jk() { Unset("true", "off") } else { Off("only with RI-K") }),
        key!("scf", "k_builder", "exchange builder: direct | link | cosx", |c| if c.exact_k() { s("direct") } else { Off(FOUR_CENTRE) }),
        key!("scf", "screening", "four-centre screening: schwarz | csb | csam", |c| if c.exact_k() { s("schwarz") } else { Off(FOUR_CENTRE) }),
        key!("scf", "rsh_lr_exchange", "long-range exchange builder of a range-separated hybrid: fitted | cosx | link", |c| c.rsh_lr(Unset("\"cosx\"", "exact, as the short range"))),
        key!("scf", "rsh_lr_anchor", "anchored exact long-range exchange: link", |c| c.rsh_lr(Unset("\"link\"", "no anchor: the long-range band uses rsh_lr_exchange alone"))),
        key!("scf", "rsh_lr_anchor_threshold", "rms dD at which the long-range anchor is set", |c| c.rsh_lr(c.when(c.has("scf", "rsh_lr_anchor"), v(ferric_scf::RshLrAnchor::DEFAULT_THRESHOLD), "only with rsh_lr_anchor = \"link\" (default 1e-3)"))),
        key!("scf", "rsh_sr_ace", "refresh interval k >= 2 of the compressed (ACE) exact short-range exchange of a range-separated hybrid", |c| c.rsh_lr(Unset("3", "off: no short-range compression"))),
        key!("scf", "eri", "four-centre J/K build: auto | direct | incore", |c| if c.exact_k() { s("auto") } else { Off(FOUR_CENTRE) }),
        key!("scf", "gc_rotation", "direct J/K contraction rotation: auto | rot1 | off (unset: FERRIC_GC_ROTATE, then auto)", |c| if c.exact_k() || c.is(&["casscf", "nevpt2"]) { Unset("\"auto\"", "FERRIC_GC_ROTATE, then auto") } else { Off(FOUR_CENTRE) }),
        key!("scf", "jk_digest", "direct J/K quartet digest: pair | legacy (unset: FERRIC_JK_DIGEST, then pair)", |c| if c.exact_k() || c.is(&["casscf", "nevpt2"]) { Unset("\"pair\"", "FERRIC_JK_DIGEST, then pair") } else { Off(FOUR_CENTRE_JK) }),
        key!("scf", "gc_kernel", "shared-primitive (ss|ss)/(ss|sp) kernel of the rotated direct J/K walk: auto | off (unset: FERRIC_GC_KERNEL, then auto)", |c| if c.exact_k() || c.is(&["casscf", "nevpt2"]) { Unset("\"auto\"", "FERRIC_GC_KERNEL, then auto") } else { Off(FOUR_CENTRE) }),
        key!("scf", "relativistic", "x2c1e: spin-free X2C-1e core Hamiltonian (energy only)", |c| {
            if c.energy() && X2C_KINDS.contains(&c.kind.as_str()) { Unset("\"x2c1e\"", "nonrelativistic") } else { Off("energies of the X2C kinds only") }
        }),
        key!("scf", "cosx_grid", "COSX SCF grid", |c| if c.any_cosx() { cosx_grid(&cosx0().grid) } else { c.rsh_lr_or(Off(COSX_OR_LR), Off(COSX)) }),
        key!("scf", "cosx_final_pass", "COSX final pass on a larger grid", |c| if c.cosx() { v(cosx0().final_grid.is_some()) } else { c.rsh_lr_or(Off(COSX_FINAL_LR), Off(COSX)) }),
        key!("scf", "cosx_final_grid", "COSX final-pass grid", |c| if c.cosx() { cosx_grid(&cosx0().final_grid.unwrap()) } else { c.rsh_lr_or(Off(COSX_FINAL_LR), Off(COSX)) }),
        key!("scf", "cosx_grid_schedule", "coarse-then-production COSX grid", |c| if c.cosx() { v(cosx0().schedule.is_some()) } else { c.rsh_lr_or(Off(COSX_FINAL_LR), Off(COSX)) }),
        key!("scf", "cosx_overlap_fit", "COSX overlap fitting", |c| if c.any_cosx() { v(cosx0().overlap_fit) } else { c.rsh_lr_or(Off(COSX_OR_LR), Off(COSX)) }),
        key!("scf", "cosx_backend", "COSX kernel", |c| if c.any_cosx() { s(cosx0().backend.as_str()) } else { c.rsh_lr_or(Off(COSX_OR_LR), Off(COSX)) }),
        key!("scf", "cosx_screen_thresh", "COSX screen", |c| if c.any_cosx() { v(cosx0().screen_thresh.unwrap()) } else { c.rsh_lr_or(Off(COSX_OR_LR), Off(COSX)) }),
        key!("scf", "cosx_half_transform", "COSX half transform", |c| if c.any_cosx() { s(cosx0().half_transform.as_str()) } else { c.rsh_lr_or(Off(COSX_OR_LR), Off(COSX)) }),
        key!("scf", "cosx_fp64_multiplier", "COSX precision-router threshold", |_| Off("only with k_builder = \"cosx\" and [precision] mixed_kernels containing cosx-kern")),
        key!("scf", "df_j_aux", "RI-J auxiliary basis; \"\" is exact J", |c| {
            if c.ks_geometry() { s(DEFAULT_JK_AUX) } else if c.reads_jk() { Off("jk sets the fit on this kind; the two spellings cannot be combined") } else { Unset("\"def2-universal-jkfit\"", "exact four-centre J") }
        }),
        key!("scf", "df_k_aux", "RI-K auxiliary basis; \"\" is exact K", |c| {
            if c.ks_geometry() { s(DEFAULT_JK_AUX) } else if c.reads_jk() { Off("jk sets the fit on this kind; the two spellings cannot be combined") } else { Unset("\"def2-universal-jkfit\"", "exact four-centre K") }
        }),
        key!("scf", "jk", "reference J/K route of the MP2 family: exact | rijk | rijcosx", |c| if c.reads_jk() { s(if c.energy() { "exact" } else { "rijk" }) } else { Off("MP2-family kinds only") }),
        key!("scf", "jk_aux", "JK-fit basis of jk = rijk/rijcosx", |c| {
            if c.reads_jk() && c.fits_jk() { s(ferric_scf::scf_jk::matched_jk_aux(&c.basis)) } else { Off("only with jk = \"rijk\" or \"rijcosx\"") }
        }),
        key!("scf", "level_shift", "virtual-block level shift, Hartree", |c| if c.double_hybrid() { Off("the double hybrid's own SCF") } else { v(rhf0().level_shift) }),
        key!("scf", "mom_after_iter", "maximum-overlap pinning after this many iterations; 0 = aufbau", |_| n("0")),
        key!("scf", "mom_reference", "previous | initial", |c| c.only(&["uhf"], s("previous"), "UHF/UKS only")),
        key!("scf", "verbose", "one line per SCF iteration", |_| n("false")),
        key!("scf", "df_guess", "two-stage SCF: DF first, then exact", |c| {
            if c.df_guess_runs() { n("true") } else if c.fits_jk() { Off("skipped: the reference already fits J and K") } else if let Some(why) = c.own_guess() { Off(why) } else if c.is(&["rhf", "ksdft"]) { Off("energy task only") } else if c.flag("scf", "df_increments") { Off("exclusive with df_increments = true") } else { Off("closed-shell correlated kinds only") }
        }),
        key!("scf", "df_guess_aux", "aux basis of the DF-guess pre-stage", |c| if c.df_guess_runs() { s(DEFAULT_JK_AUX) } else { Off("only with df_guess") }),
        key!("scf", "df_increments", "DF-corrected incremental Fock SCF", |c| if c.df_guess_path() { n("false") } else if c.is(&["rhf", "ksdft"]) { Off("closed-shell correlated kinds only") } else { Off("same scope as df_guess") }),
        key!("scf", "df_increments_aux", "aux basis of df_increments", |c| c.when(c.flag("scf", "df_increments"), s(DEFAULT_JK_AUX), "only with df_increments = true (default def2-universal-jkfit)")),
        key!("scf", "check_stability", "diagnostic orbital-Hessian check of the converged SCF", |c| if c.double_hybrid() { Off("the double hybrid's own SCF") } else { n("false") }),
        key!("scf", "stability_descent", "follow a downhill mode at a saddle and re-converge", |c| if c.is(&["rhf", "uhf", "ksdft"]) && c.energy() { n("false") } else { Off("rhf, uhf and ksdft energies only") }),
        key!("scf", "stability_max_iter", "iterations of the stability eigensolve, extended once before it gives up", |c| c.when(c.flag("scf", "check_stability") || c.section("cdft"), v(stability0().max_iter), STABILITY_100)),
        key!("scf", "stability_max_subspace", "vectors of the stability eigensolve before a restart", |c| c.when(c.flag("scf", "check_stability") || c.section("cdft"), v(stability0().max_subspace), STABILITY_40)),
        key!("scf", "symmetry", "point-group-blocked closed-shell RHF/RKS", |c| if c.is(&["rhf", "ksdft"]) && c.energy() && c.mult == 1 { n("false") } else { Off("closed-shell rhf/ksdft energies only") }),
        key!("scf", "irrep_nelec", "electrons per irrep", |c| c.when(c.flag("scf", "symmetry"), Unset("{ A1 = 6, B1 = 2, B2 = 2 }", "aufbau over the irreps"), "only with symmetry = true")),
        key!("scf", "save_reference", "write the converged reference SCF to this file", |c| if c.reference_io() { Unset("\"water.ref\"", "no file is written") } else { Off("correlated kinds with task = \"energy\" only") }),
        key!("scf", "read_reference", "read the reference SCF from a save_reference file instead of solving it", |c| if c.reference_io() { Unset("\"water.ref\"", "the reference SCF is solved") } else { Off("correlated kinds with task = \"energy\" only") }),
        key!("scf", "read_reference_other_build", "accept a read_reference / reference_file file written by another build", |c| if c.reference_io() { Unset("true", "such a file is refused; read only with read_reference or reference_file") } else { Off("correlated kinds with task = \"energy\" only") }),
        key!("scf", "reference_file", "read the reference SCF from this file when it exists, else solve it and save it there", |c| if c.reference_io() { Unset("\"water.ref\"", "the reference SCF is solved and not saved") } else { Off("correlated kinds with task = \"energy\" only") }),
        key!("scf", "ladder", "[[scf.ladder]] convergence-ladder rungs", |c| if c.is(&["rhf", "ksdft"]) { Unset("[{ guess = \"hcore\", level_shift = 0.5, max_iter = 100, stall_window = 20, divergence_tol = 1.0, restart = true, df_j_aux = \"def2-universal-jkfit\", df_k_aux = \"def2-universal-jkfit\" }]", "the built-in ladder; [[scf.ladder]] rungs replace it") } else { Off("rhf and ksdft only") }),
        // ---- [dft]
        key!("dft", "functional", "XC functional name (LDA, PBE, B3LYP, ...) or libxc name", |c| {
            if c.is(&["ksdft"]) { s("LDA") } else if c.scf_kind() || c.is(&["rt-tddft"]) { Unset("\"PBE\"", "Hartree-Fock; a functional makes it Kohn-Sham") } else { Off("this kind sets its functional elsewhere") }
        }),
        key!("dft", "lambda", "wB97X-L-V double-hybrid lambda", |c| c.only(&["wb97x-l-v"], n("0.6"), "wb97x-l-v only")),
        key!("dft", "omega", "wB97X-L-V double-hybrid omega, Bohr^-1", |c| c.only(&["wb97x-l-v"], n("0.1"), "wb97x-l-v only")),
        key!("dft", "grid_prune", "none | nwchem | nwchem-radial | defgrid1..3", |c| if c.ks_grid() { s("nwchem-radial") } else { Off(NO_GRID) }),
        key!("dft", "grid_radial", "radial points per atom", |c| if c.ks_grid() { v(ferric_dft::grid::DEFAULT_GRID_RADIAL) } else { Off(NO_GRID) }),
        key!("dft", "grid_angular", "Lebedev order", |c| if c.ks_grid() { v(ferric_dft::grid::DEFAULT_GRID_ANGULAR) } else { Off(NO_GRID) }),
        key!("dft", "grid_partition", "ssf | becke", |c| if c.ks_grid() { s("ssf") } else { Off(NO_GRID) }),
        key!("dft", "grid_weight_cut", "drop grid points with |weight| below this; 0 = off", |c| if c.ks_grid() { v(ferric_dft::grid::DEFAULT_WEIGHT_CUT) } else { Off(NO_GRID) }),
        key!("dft", "dispersion", "d3bj | d3bj(<functional>) | mbd | mbd(<functional>)", |c| {
            if c.is(&["ksdft", "b2plyp", "dsd-pbep86"]) && (c.energy() || c.is(&["ksdft"])) { Unset("\"d3bj\"", "no dispersion correction") } else { Off("Kohn-Sham SCF and the MP2 double hybrids only") }
        }),
        // ---- [mp2]
        key!("mp2", "auxbasis", "RI auxiliary basis of the correlation", |c| s(omitted_ri(&c.basis))),
        key!("mp2", "frozen_core", "frozen occupied orbitals: integer, \"auto\", true (= auto), false (= 0)", |_| n("0")),
        key!("mp2", "omega", "erf/erfc range-separation omega, Angstrom^-1", |c| if c.on("mp2", "attenuator", "terf") || c.on("mp2", "att_operator", "terfc") { Off("the terf and terfc operators take r0") } else { c.only(&["att-rimp2", "rs-mp2-rpa"], v(mp2_defaults().omega_per_angstrom()), "att-rimp2 (erfc) and rs-mp2-rpa only") }),
        key!("mp2", "linlccd_variant", "hh | drivers-only | full", |c| c.only(&["linlccd"], s("hh"), "linlccd only")),
        key!("mp2", "linlccd_integrals", "ri | exact", |c| c.only(&["linlccd"], s("ri"), "linlccd only")),
        key!("mp2", "rings", "needed | all", |c| c.only(&["rs-mp2-rpa"], s("needed"), "rs-mp2-rpa only")),
        key!("mp2", "lr_aux_threshold", "smaller fitting set of the long-range numbers", |c| c.unless_local_ranges(c.only(&["rs-mp2-rpa"], Unset("1e-2", "the full set"), "rs-mp2-rpa with formulation = \"lr-rings\" only"))),
        key!("mp2", "lr_local_fit", "local fit of the long-range coefficients, [inner, outer] in Angstrom; needs lr_aux_threshold; with lr_propagator the long-range part is faster for straight chains beyond about 24 carbons", |c| c.unless_local_ranges(if c.on("mp2", "attenuator", "terf") { Off("the erf long range only") } else { c.only(&["rs-mp2-rpa"], Unset("[4.0, 7.0]", "the global fit"), "rs-mp2-rpa with lr_aux_threshold only") })),
        key!("mp2", "lr_propagator", "fade of the occupied propagator of the imaginary-time response, [inner, outer] in Angstrom; needs lr_local_fit", |c| c.unless_local_ranges(if c.on("mp2", "attenuator", "terf") { Off("the erf long range only") } else { c.only(&["rs-mp2-rpa"], Unset("[8.0, 10.0]", "the dense response"), "rs-mp2-rpa with lr_local_fit only") })),
        key!("mp2", "rpa_route", "log-det | laplace[:N] (N = 3, 5, 7) | imaginary-time | plasmon", |c| c.full_rank_rpa(s("log-det"), "drpa only")),
        key!("mp2", "rpa_local_fit", "local fit of the imaginary-time route, [inner, outer] in Angstrom", |c| c.full_rank_rpa(Unset("[6.0, 9.0]", "the global fit"), "drpa with rpa_route = \"imaginary-time\" only")),
        key!("mp2", "rpa_propagator", "fade of the occupied propagator, [inner, outer] in Angstrom; needs rpa_local_fit", |c| c.full_rank_rpa(Unset("[8.0, 10.0]", "every pair of occupieds"), "drpa with rpa_local_fit only")),
        key!("mp2", "kappa", "kappa-regularized MP2, Hartree^-1", |c| if c.is(&["rimp2"]) && c.energy() { Unset("1.45", "plain MP2") } else { Off("exact rimp2 energies only") }),
        key!("mp2", "reference", "uhf | rohf", |c| c.when(c.is(&["rimp2"]) && c.energy() && c.mult > 1, s("uhf"), "open-shell rimp2 energies only")),
        key!("mp2", "c_os", "opposite-spin scale", |c| match c.kind.as_str() {
            "scs-mp2" => n("1.2"),
            "scs-mp2-2terfc" => n("1.27"),
            "laplace-sos-mp2" => n("1.3"),
            _ => Off("scs-mp2, scs-mp2-2terfc and laplace-sos-mp2 only"),
        }),
        key!("mp2", "c_ss", "same-spin scale", |c| match c.kind.as_str() {
            "scs-mp2" => n("0.3333333333333333"),
            "scs-mp2-2terfc" => n("4.05"),
            _ => Off("scs-mp2 and scs-mp2-2terfc only"),
        }),
        key!("mp2", "n_quad", "Laplace quadrature points: 3 | 5 | 7", |c| c.only(&["laplace-mp2", "laplace-sos-mp2"], v(mp2_defaults().laplace_points()), "laplace-mp2 and laplace-sos-mp2 only")),
        key!("mp2", "sos_formulation", "mo | ao | ao-sparse | local", |c| c.only(&["laplace-sos-mp2"], s("mo"), "laplace-sos-mp2 only")),
        key!("mp2", "domain_cutoff_bohr", "ao-sparse/local radius, Bohr", |_| Off("only with sos_formulation = \"ao-sparse\" or \"local\"")),
        key!("mp2", "formulation", "lr-rings | mixed-rings", |c| c.only(&["rs-mp2-rpa"], s("lr-rings"), "rs-mp2-rpa only")),
        key!("mp2", "attenuator", "erf | terf", |c| c.only(&["rs-mp2-rpa"], s("erf"), "rs-mp2-rpa only")),
        key!("mp2", "r0", "terf seam radius, Angstrom", |c| c.when(c.on("mp2", "attenuator", "terf"), v(3.18 / ferric_core::units::ANGSTROM_TO_BOHR), "rs-mp2-rpa with attenuator = \"terf\" only")),
        key!("mp2", "terf_omega", "terf sharpness, Angstrom^-1", |c| c.when(c.on("mp2", "attenuator", "terf"), Unset("0.4", "linked, omega = 1/(r0 sqrt 2)"), "rs-mp2-rpa with attenuator = \"terf\" only")),
        key!("mp2", "r0_sweep", "several terf r0 values on one SCF", |c| c.when(c.on("mp2", "attenuator", "terf"), Unset("[1.5, 1.8]", "one value, r0; exclusive with it"), "rs-mp2-rpa with attenuator = \"terf\" only")),
        key!("mp2", "omega_scan", "several omega values on one SCF", |c| c.unless_local_ranges(c.when(c.is(&["rs-mp2-rpa"]) && !c.on("mp2", "attenuator", "terf"), Unset("[0.3, 0.42]", "one value, omega; exclusive with it"), "rs-mp2-rpa only, instead of omega"))),
        key!("mp2", "formulations", "several formulations in one job", |c| c.unless_local_ranges(c.when(c.is(&["rs-mp2-rpa"]), Unset("[\"lr-rings\", \"mixed-rings\"]", "one value, formulation; exclusive with it"), "rs-mp2-rpa only, instead of formulation"))),
        key!("mp2", "r0_bonded", "bonded terfc r0, Angstrom", |c| c.only(&["scs-mp2-2terfc"], n("0.75"), "scs-mp2-2terfc only")),
        key!("mp2", "r0_nonbonded", "non-bonded terfc r0, Angstrom", |c| c.only(&["scs-mp2-2terfc"], n("1.05"), "scs-mp2-2terfc only")),
        key!("mp2", "mp2v_r0", "MP2-V r0, Angstrom (also the VV10 damping r0)", |c| c.only(&["mp2-v"], n("1.0"), "mp2-v only")),
        key!("mp2", "mp2v_b", "MP2-V VV10 b", |c| c.only(&["mp2-v"], n("11.0"), "mp2-v only")),
        key!("mp2", "mp2v_c", "MP2-V VV10 C", |c| c.only(&["mp2-v"], n("0.0089"), "mp2-v only")),
        key!("mp2", "mp2v_attenuator", "terfc | erfc", |c| c.only(&["mp2-v"], s("terfc"), "mp2-v only")),
        key!("mp2", "mp2v_omega", "MP2-V terfc sharpness, Angstrom^-1", |c| if c.is(&["mp2-v"]) { Unset("0.7", "linked, omega = 1/(r0 sqrt 2)") } else { Off("mp2-v only") }),
        key!("mp2", "mp2v_vv10_damping", "terfc | none", |c| c.only(&["mp2-v"], s("terfc"), "mp2-v only")),
        key!("mp2", "mp2v_nlc_n_radial", "MP2-V VV10 radial points", |c| c.only(&["mp2-v"], n("50"), "mp2-v only")),
        key!("mp2", "mp2v_nlc_n_angular", "MP2-V VV10 angular points", |c| c.only(&["mp2-v"], n("50"), "mp2-v only")),
        key!("mp2", "oo_max_iter", "orbital-optimization iterations", |c| c.only(&["oo-rimp2"], n("100"), "oo-rimp2 only")),
        key!("mp2", "oo_grad_conv", "orbital-gradient norm threshold", |c| c.only(&["oo-rimp2"], n("1e-4"), "oo-rimp2 only")),
        key!("mp2", "oo_level_shift", "orbital-Hessian level shift, Hartree", |c| c.only(&["oo-rimp2"], n("0.1"), "oo-rimp2 only")),
        key!("mp2", "oo_diis_size", "orbital-rotation DIIS subspace", |c| c.only(&["oo-rimp2"], n("6"), "oo-rimp2 only")),
        key!("mp2", "att_operator", "erfc | terfc", |c| c.only(&["att-rimp2"], s("erfc"), "att-rimp2 only")),
        key!("mp2", "att_r0", "terfc r0, Angstrom", |_| Off("att-rimp2 with att_operator = \"terfc\" only")),
        key!("mp2", "att_omega", "terfc sharpness, Angstrom^-1", |c| c.when(c.on("mp2", "att_operator", "terfc"), Unset("0.5", "linked, omega = 1/(att_r0 sqrt 2)"), "att-rimp2 with att_operator = \"terfc\" only")),
        key!("mp2", "cdd_tol", "omega-RI-CDD pseudo-MO Cholesky truncation; setting it selects that route", |c| c.when(c.is(&["laplace-mp2", "laplace-sos-mp2"]), Unset("1e-8", "the canonical Laplace route"), "laplace-mp2 / laplace-sos-mp2; setting it selects the omega-RI-CDD route")),
        key!("mp2", "cdd_schwarz_thresh", "omega-RI-CDD exchange virtual screen", |c| c.when(c.is(&["laplace-mp2"]) && c.has("mp2", "cdd_tol"), v(cdd0().schwarz_thresh), "laplace-mp2 omega-RI-CDD route only")),
        key!("mp2", "cdd_pair_thresh", "omega-RI-CDD exchange pair prescreen", |c| c.when(c.is(&["laplace-mp2"]) && c.has("mp2", "cdd_tol"), v(cdd0().pair_thresh), "laplace-mp2 omega-RI-CDD route only")),
        // ---- [ri]
        key!("ri", "metric", "coulomb | erfc", |_| s("coulomb")),
        key!("ri", "omega_bohr", "omega-RI attenuation, Bohr^-1", |_| Off("only with metric = \"erfc\", where it is required")),
        // ---- [local]
        key!("local", "scheme", "none | amplitude-threshold", |_| s("none")),
        key!("local", "eps", "amplitude threshold (required with amplitude-threshold; no default)", |_| Off("only with scheme = \"amplitude-threshold\", where it is required")),
        key!("local", "eps_sweep", "several eps on one SCF (drpa)", |c| c.when(c.local() && c.is(&["drpa"]), Unset("[1e-5, 1e-4]", "one value, eps; exclusive with it"), "drpa with scheme = \"amplitude-threshold\" only")),
        key!("local", "reference", "also run the exact method", |c| c.unless_local_ranges(c.when(c.local() && !c.is(&["opmp3"]), n("false"), LOCAL))),
        key!("local", "integral_direct", "integral-direct local MP2", |c| c.when(c.local_mp2(), n("false"), "rimp2 and att-rimp2 with scheme = \"amplitude-threshold\" only")),
        key!("local", "aux_radius", "auxiliary-fit domain radius, Bohr", |c| c.when(c.local_direct(), v(direct0().aux_radius_bohr), "only with integral_direct = true")),
        key!("local", "virt_radius", "virtual domain radius, Bohr", |c| c.when(c.local_direct(), v(direct0().virt_radius_bohr.unwrap()), "only with integral_direct = true")),
        key!("local", "ao_tail", "AO support threshold on max |C|", |c| c.when(c.local_direct(), v(direct0().ao_tail), "only with integral_direct = true")),
        key!("local", "schwarz_skip", "Schwarz cut on the three-index integrals", |c| c.when(c.local_direct(), v(direct0().schwarz_skip), "only with integral_direct = true")),
        key!("local", "batch_merge", "occupied batches merged per pass; above 1 only with eri3_pass = \"batches\"", |c| c.when(c.local_direct(), v(direct0().batch_merge), "only with integral_direct = true")),
        key!("local", "eri3_pass", "aux-major | batches", |c| c.when(c.local_direct(), s("aux-major"), "only with integral_direct = true")),
        key!("local", "gate_cal", "constant of the R^-6 pair gate, larger keeps more pairs; \"off\" keeps all", |c| c.when(c.local_direct(), v(ferric_mp2::lmp2_direct::DIRECT_DEFAULT_PAIR_GATE_CAL), "only with integral_direct = true")),
        key!("local", "virt_schwarz_kappa", "Schwarz screen on the virtual candidates", |c| c.when(c.local_direct(), Unset("1.0", "no candidate screen; needs fock_screen = false"), "only with integral_direct = true")),
        key!("local", "pair_skip", "skip pairs proven empty: auto | off", |c| c.when(c.local_direct(), s("auto"), "only with integral_direct = true")),
        key!("local", "exact_gate", "make every integral the occupied gate reads (for tests)", |c| c.when(c.local_direct(), n("false"), "only with integral_direct = true")),
        key!("local", "fock_screen", "keep amplitudes coupled through the Fock matrix", |c| if c.on("local", "subtraction", "matched") { Off("the mask of subtraction = \"matched\" reads the bare integrals; true is refused") } else { c.when(c.local(), n("true"), LOCAL) }),
        key!("local", "virtual_space", "virtual orbital build: dense | local", |c| c.when(c.local() && c.is(&["rimp2", "att-rimp2", "opmp3"]), s("dense"), "only with scheme = \"amplitude-threshold\" (rimp2, att-rimp2, opmp3)")),
        key!("local", "virtual_tau", "sparsity threshold of the local build", |c| c.when(c.local_virtuals(), v(vvhv0().tau), "only with virtual_space = \"local\"")),
        key!("local", "virtual_tau_loose", "sparsity threshold of its intermediates", |c| c.when(c.local_virtuals(), v(vvhv0().tau_loose), "only with virtual_space = \"local\"")),
        key!("local", "virtual_solve_radius", "radius of its local solves, Bohr", |c| c.when(c.local_virtuals(), v(vvhv0().solve_radius_bohr.unwrap()), "only with virtual_space = \"local\"")),
        key!("local", "virtual_boys_tau", "threshold of its Boys step", |c| c.when(c.local_virtuals(), v(vvhv0().boys_tau), "only with virtual_space = \"local\"")),
        key!("local", "lambda_boys", "weight of the energy term in the occupied localization", |c| c.when(c.local(), v(ferric_mo::boys::LAMBDA_BOYS_DEFAULT), LOCAL)),
        key!("local", "localization", "occupied localization: boys, pipek-mezey, pipek-mezey-lowdin, ibo or cholesky; other than boys, remove lambda_boys or set it to 0", |c| c.when(c.local(), v("boys"), LOCAL)),
        key!("local", "cg_energy_target", "stop of the amplitude PCG: energy-error target, Ha (default 1e-7), or \"strict\" (relres 1e-6 tightened to a 1e-10 Ha bound)", |c| c.when(c.local_mp2(), v(ferric_mp2::lmp2_amplitude::LMP2_CG_ENERGY_TARGET_DEFAULT), "only with scheme = \"amplitude-threshold\" (rimp2, att-rimp2)")),
        key!("local", "mask_certificate", "bound the energy of the dropped amplitudes", |c| c.when(c.local_mp2() && !c.local_direct(), n("false"), "only with scheme = \"amplitude-threshold\" in core (rimp2, att-rimp2)")),
        key!("local", "subtraction", "the long-range second order of rs-mp2-rpa: per-range (every range has its own mask) | matched (one kept set, the dRPA without a mask)", |c| c.when(c.local() && c.is(&["rs-mp2-rpa"]), s("per-range"), "rs-mp2-rpa with scheme = \"amplitude-threshold\" only")),
        key!("local", "switch_ratio", "the smooth cutoff ends at eps / switch_ratio", |c| c.when(c.local(), v(ferric_mp2::cutoff::SWITCH_RATIO_DEFAULT), LOCAL)),
        // ---- [cc] / [eom]
        key!("cc", "ladder", "particle-particle ladder: auto | dense | ri", |_| s("auto")),
        key!("cc", "fno_threshold", "frozen natural orbitals: keep MP2 natural virtuals with occupation >= this, add DeltaMP2 (0 = all)", |c| if c.is(&["eom-ccsd"]) { Off("ccsd and ccsd(t) only") } else { Unset("1e-5", "the canonical virtual space; exclusive with fno_retained") }),
        key!("cc", "fno_retained", "frozen natural orbitals: keep the fewest MP2 natural virtuals holding this fraction of the virtual occupation, add DeltaMP2 (1 = all)", |c| if c.is(&["eom-ccsd"]) { Off("ccsd and ccsd(t) only") } else { Unset("0.995", "the canonical virtual space; exclusive with fno_threshold") }),
        key!("eom", "n_roots", "lowest singlet excitations", |_| v(eom0().n_roots)),
        key!("eom", "conv_tol", "Davidson residual norm per root", |_| v(eom0().conv_tol)),
        key!("eom", "max_iter", "Davidson iterations", |_| v(eom0().max_iter)),
        key!("eom", "max_space", "subspace columns before a collapse: max(g + 10 n_roots, 50), g = max(2 n_roots, n_roots + 8)", |_| n("63")),
        key!("eom", "properties", "also report transition dipoles and oscillator strengths (CCSD Lambda and left eigenvectors)", |_| v(eom0().properties)),
        // ---- [adc2]
        key!("adc2", "n_roots", "lowest singlet excitations", |_| v(adc0().n_roots)),
        key!("adc2", "conv_tol", "Davidson residual norm per root", |_| v(adc0().conv_tol)),
        key!("adc2", "omega_tol", "Newton threshold on a root's energy, Hartree", |_| v(adc0().omega_tol)),
        key!("adc2", "max_iter", "Davidson iterations per Newton step", |_| v(adc0().max_iter)),
        key!("adc2", "max_newton", "Newton iterations per root", |_| v(adc0().max_newton)),
        key!("adc2", "max_space", "subspace columns before a collapse: max(g + 10 n_roots, 50), g = max(2 n_roots, n_roots + 8)", |_| n("63")),
        // ---- [rt]
        key!("rt", "dt", "time step, au", |_| n("0.05")),
        key!("rt", "n_steps", "number of steps", |_| n("1000")),
        key!("rt", "field", "kick | cw | gaussian | off", |_| s("kick")),
        key!("rt", "direction", "polarization", |_| n("[0.0, 0.0, 1.0]")),
        key!("rt", "strength", "kick strength, au", |c| c.when(c.rt_kick(), v(ferric_rt::DEFAULT_KICK_STRENGTH), RT_KICK)),
        key!("rt", "amplitude", "field amplitude, au", |_| Off(RT_PULSE)),
        key!("rt", "omega", "carrier frequency, Hartree", |_| Off(RT_PULSE)),
        key!("rt", "center", "time of the pulse maximum, au", |_| Off(RT_GAUSSIAN)),
        key!("rt", "width", "width of the pulse envelope, au", |_| Off(RT_GAUSSIAN)),
        key!("rt", "phase", "carrier phase, radians", |c| c.when(!c.rt_kick(), n("0.0"), RT_PULSE)),
        key!("rt", "midpoint_tol", "convergence of the midpoint Fock matrix", |_| n("1e-9")),
        key!("rt", "midpoint_max_iter", "Fock builds allowed per step", |_| n("50")),
        key!("rt", "damping", "damping of the spectrum, Hartree", |c| c.when(c.rt_kick(), Unset("0.08", "4 / (dt n_steps)"), RT_KICK)),
        key!("rt", "omega_max", "largest frequency of the spectrum, Hartree", |c| c.when(c.rt_kick(), v(ferric_rt::DEFAULT_OMEGA_MAX), RT_KICK)),
        key!("rt", "n_omega", "number of frequencies of the spectrum", |c| c.when(c.rt_kick(), v(ferric_rt::DEFAULT_N_OMEGA), RT_KICK)),
        key!("rt", "csv", "write time, field, dipole, energy and electron count to this file", |_| Unset("\"rt.csv\"", "no file is written")),
        key!("rt", "spectrum_csv", "write frequency, polarizability and strength to this file", |c| c.when(c.rt_kick(), Unset("\"spectrum.csv\"", "no file is written"), RT_KICK)),
        key!("rt", "density_cubes", "write the electron density to <prefix>_density_<step>.cube", |_| Unset("\"rt\"", "no cube files")),
        key!("rt", "density_every", "steps between two density cubes", |c| c.when(c.has("rt", "density_cubes"), v(rt_cubes0().every), "only with density_cubes (default 20)")),
        key!("rt", "cube_spacing", "grid step of the density cubes, Bohr", |c| c.when(c.has("rt", "density_cubes"), v(rt_cubes0().spacing), "only with density_cubes (default 0.3 Bohr)")),
        key!("rt", "cube_margin", "grid margin around the molecule, Bohr", |c| c.when(c.has("rt", "density_cubes"), v(rt_cubes0().margin), "only with density_cubes (default 4.0 Bohr)")),
        // ---- [rpa]
        key!("rpa", "auxbasis", "RI auxiliary basis", |c| if c.is(&["rs-mp2-rpa"]) { Off(RS_RPA) } else { s(omitted_ri(&c.basis)) }),
        key!("rpa", "frozen_core", "as [mp2] frozen_core", |c| if c.is(&["rs-mp2-rpa"]) { Off(RS_RPA) } else { n("0") }),
        key!("rpa", "n_quad", "frequency quadrature points", |c| {
            if c.is(&["gw", "bse-tda"]) { v(ferric_gw::DEFAULT_N_QUAD) } else { v(ferric_rpa::config::DEFAULT_RPA_QUAD_POINTS) }
        }),
        key!("rpa", "quadrature", "elliptic (RPA energies and gradients) | gauss-legendre | minimax | chebyshev-tan", |c| {
            s(if c.is(&["gw", "bse-tda"]) { "gauss-legendre" } else { "elliptic" })
        }),
        key!("rpa", "u0", "scale of the gauss-legendre and chebyshev-tan maps (Hartree)", |c| {
            if c.is(&["gw", "bse-tda"]) { v(ferric_gw::DEFAULT_QUAD_U0) } else { Off("read by gauss-legendre and chebyshev-tan only") }
        }),
        key!("rpa", "trunc_thresh", "PDEP truncation; 0 = full rank", |c| c.when(!c.is(&["rpa"]), n("0.0"), "pdep-rpa only: rpa keeps the whole response")),
        key!("rpa", "gradient", "fd | analytic", |c| c.when(c.is(&["rpa", "pdep-rpa"]) && !c.energy(), s("analytic"), "rpa and pdep-rpa with task = \"optimize\" or \"frequencies\" only")),
        key!("rpa", "eigensolver_conv_thresh", "deprecated (alias davidson_conv_thresh)", |_| Off("has no effect and warns: the static eigensolve does not iterate")),
        key!("rpa", "chi0_sparsity", "dense | boys[:thresh][@radius]", |c| if c.is(&["rs-mp2-rpa"]) { Off(RS_RPA) } else { c.when(!c.is(&["rpa"]), s("dense"), "pdep-rpa only: how its modes are found") }),
        key!("rpa", "run_diagnostics", "also print the RI-dRPA check energy", |c| c.when(!c.is(&["rs-mp2-rpa"]), n("false"), RS_RPA)),
        key!("rpa", "export_eigpot_prefix", "write <prefix>_eigpot_NNN.cube", |c| if c.is(&["pdep-rpa"]) { Unset("\"water\"", "no cube files") } else { Off("pdep-rpa only") }),
        key!("rpa", "export_eigpot_count", "eigenpotentials written", |c| c.when(c.has("rpa", "export_eigpot_prefix"), v(cube0().count), "only with export_eigpot_prefix (default 10)")),
        key!("rpa", "cube_spacing", "grid step, Bohr", |c| c.when(c.has("rpa", "export_eigpot_prefix"), v(cube0().spacing), "only with export_eigpot_prefix (default 0.2 Bohr)")),
        key!("rpa", "cube_margin", "grid margin around the molecule, Bohr", |c| c.when(c.has("rpa", "export_eigpot_prefix"), v(cube0().margin), "only with export_eigpot_prefix (default 4.0 Bohr)")),
        key!("rpa", "export_npz", "path of the NPZ property bundle", |c| if c.is(&["pdep-rpa"]) { Unset("\"water.npz\"", "no NPZ bundle") } else { Off("pdep-rpa only") }),
        key!("rpa", "compute_esp", "", |c| c.when(c.has("rpa", "export_npz"), v(npz0().esp), NPZ)),
        key!("rpa", "compute_esp_surface", "", |c| c.when(c.has("rpa", "export_npz"), v(npz0().esp_surface), NPZ)),
        key!("rpa", "esp_surface_vdw_scale", "", |c| c.when(c.has("rpa", "export_npz"), v(npz0().esp_surface_vdw_scale), NPZ)),
        key!("rpa", "esp_surface_n_angular", "", |c| c.when(c.has("rpa", "export_npz"), v(npz0().esp_surface_n_angular), NPZ)),
        key!("rpa", "compute_polarizability", "", |c| c.when(c.has("rpa", "export_npz"), v(npz0().polarizability), NPZ)),
        key!("rpa", "compute_alpha_atomic", "", |c| c.when(c.has("rpa", "export_npz"), v(npz0().alpha_atomic), NPZ)),
        key!("rpa", "compute_electric_field", "", |c| c.when(c.has("rpa", "export_npz"), v(npz0().electric_field), NPZ)),
        key!("rpa", "compute_density_matrix", "", |c| c.when(c.has("rpa", "export_npz"), v(npz0().density_matrix), NPZ)),
        key!("rpa", "compute_dipole", "", |c| c.when(c.has("rpa", "export_npz"), v(npz0().dipole), NPZ)),
        key!("rpa", "compute_hirshfeld_charges", "", |c| c.when(c.has("rpa", "export_npz"), v(npz0().hirshfeld), NPZ)),
        key!("rpa", "compute_lowdin_charges", "", |c| c.when(c.has("rpa", "export_npz"), v(npz0().lowdin), NPZ)),
        key!("rpa", "compute_mulliken_charges", "", |c| c.when(c.has("rpa", "export_npz"), v(npz0().mulliken), NPZ)),
        key!("rpa", "compute_chelpg_charges", "", |c| c.when(c.has("rpa", "export_npz"), v(npz0().chelpg), NPZ)),
        key!("rpa", "compute_resp_charges", "", |c| c.when(c.has("rpa", "export_npz"), v(npz0().resp), NPZ)),
        key!("rpa", "compute_c6", "", |c| c.when(c.has("rpa", "export_npz"), v(npz0().c6), NPZ)),
        key!("rpa", "allow_partial_npz", "exit 0 although a requested property failed", |c| c.when(c.has("rpa", "export_npz"), v(RpaCfg::default().allows_partial_npz()), NPZ)),
        key!("rpa", "c6_source", "", |c| c.when(c.has("rpa", "export_npz"), s("ts"), "only with export_npz (default \"ts\")")),
        key!("rpa", "c6_partition", "", |c| c.when(c.has("rpa", "export_npz"), s("becke"), "only with export_npz")),
        key!("rpa", "xc", "Kohn-Sham reference functional", |c| {
            if c.is(&["rpa", "pdep-rpa", "gw"]) { Unset("\"PBE\"", "Hartree-Fock reference") } else if c.is(&["rs-mp2-rpa"]) { Off(RS_RPA) } else { Off("refused by bse-tda") }
        }),
        // ---- [gw]
        key!("gw", "method", "g0w0 | cohsex | evgw0 | evgw", |c| c.only(&["gw"], s("g0w0"), "gw only")),
        key!("gw", "qp_mos", "[lo, hi) MO indices of the quasiparticles", |c| if c.is(&["gw"]) { Unset("[4, 6]", "HOMO-2 to LUMO+2") } else { Off("gw only") }),
        key!("gw", "max_ev_iter", "eigenvalue self-consistency iterations", |c| c.when(c.on("gw", "method", "evgw0") || c.on("gw", "method", "evgw"), v(gw0().max_ev_iter), "only with method = \"evgw0\" or \"evgw\" (default 20)")),
        key!("gw", "ev_conv_thresh", "eigenvalue change at convergence, Hartree", |c| c.when(c.on("gw", "method", "evgw0") || c.on("gw", "method", "evgw"), v(gw0().ev_conv_thresh), "only with method = \"evgw0\" or \"evgw\" (default 1e-4)")),
        key!("gw", "pade_npts", "Pade nodes; 0 = 18", |c| c.only(&["gw"], v(gw0().pade_npts), "gw only")),
        key!("gw", "qp_newton_damp", "quasiparticle Newton damping", |c| c.only(&["gw"], v(gw0().qp_newton_damp), "gw only")),
        key!("gw", "qp_continuation", "real-axis Sigma_c: contour | hybrid | pade", |c| c.only(&["gw"], s("contour"), "gw only")),
        key!("gw", "contour_max_w_evals", "W(nu) evaluations per contour-solved state", |c| c.only(&["gw"], v(gw0().contour_max_w_evals), "gw only")),
        key!("gw", "frozen_core", "frozen core of W and Sigma", |_| Unset("1", "follows [rpa] frozen_core")),
        key!("gw", "scissor", "scissor shift, Hartree", |_| Off("tdhf-static-polarizability only")),
        key!("gw", "reference", "uhf | rohf", |c| c.when(c.is(&["gw"]) && c.mult > 1, s("uhf"), "open-shell gw only")),
        // ---- [tddft]
        key!("tddft", "n_roots", "excited states", |_| v(TddftCfg::default().n_roots)),
        key!("tddft", "xc", "reference functional", |_| Unset("\"PBE\"", "Hartree-Fock (CIS / TDHF)")),
        key!("tddft", "c_hf", "exact-exchange fraction", |_| Unset("0.25", "the functional's own fraction")),
        key!("tddft", "solver", "dense | davidson | auto", |_| s("auto")),
        key!("tddft", "spin", "singlet | triplet", |_| s("singlet")),
        key!("tddft", "pcm_solvation", "solvent response: nonequilibrium | equilibrium", |c| c.when(c.section("pcm"), s("nonequilibrium"), "only with [pcm] (default \"nonequilibrium\")")),
        // ---- [optimize] / [frequencies]
        key!("optimize", "max_steps", "geometry steps", |_| v(optimize0().max_steps)),
        key!("optimize", "g_max_thresh", "max gradient, Hartree/Bohr", |_| v(optimize0().g_max_thresh)),
        key!("optimize", "g_rms_thresh", "rms gradient, Hartree/Bohr", |_| v(optimize0().g_rms_thresh)),
        key!("optimize", "e_conv", "energy change, Hartree", |_| v(optimize0().e_conv)),
        key!("optimize", "trust_radius", "initial step, Bohr", |_| v(optimize0().trust_radius)),
        key!("optimize", "coordinates", "cartesian | internal", |_| s("cartesian")),
        key!("optimize", "initial_hessian", "lindh | simple (periodic cells: simple only)", |c| s(if c.cell() { "simple" } else { "lindh" })),
        key!("optimize", "trust_update", "ratio | fixed", |_| s("ratio")),
        key!("optimize", "scf_warm_start", "start each SCF from the previous geometry's orbitals", |_| v(optimize0().scf_warm_start)),
        key!("optimize", "cell", "fixed | full | isotropic", |c| c.when(c.cell(), s("fixed"), "periodic [cell] runs only (default \"fixed\")")),
        key!("optimize", "pressure", "external pressure, GPa", |c| c.when(c.cell_relax(), n("0.0"), "only with cell = \"full\" or \"isotropic\" (default 0)")),
        key!("optimize", "stress_thresh", "stress residual, GPa: max |sym(sigma) + P I| (full) or |tr(sigma)/3 + P| (isotropic)", |c| c.when(c.cell_relax(), v(crate::config::DEFAULT_STRESS_THRESH_GPA), "only with cell = \"full\" or \"isotropic\" (default 0.1)")),
        key!("optimize", "resume", "keep the optimizer state in a resume file and continue from it: true (<input stem>.opt-resume.json) or a path", |_| Unset("true", "no resume file is kept")),
        key!("frequencies", "hessian", "auto | analytic | analytic-moving-grid | fd", |_| s("auto")),
        key!("frequencies", "delta", "central-difference step, Bohr", |c| if c.scf_kind() { Off("finite-difference Hessians only; auto is analytic here (default 5e-3)") } else { v(ferric_scf::frequencies::DEFAULT_DELTA) }),
        key!("frequencies", "scf_warm_start", "warm-start the displaced SCFs", |c| if c.scf_kind() { Off("finite-difference Hessians only") } else { n("false") }),
        key!("frequencies", "temperature", "thermochemistry temperature, K", |_| v(ferric_scf::thermo::DEFAULT_TEMPERATURE_K)),
        key!("frequencies", "pressure", "thermochemistry pressure, Pa", |_| n("101325.0")),
        key!("frequencies", "symmetry_number", "rotational symmetry number", |_| Unset("2", "counted from the geometry")),
        key!("frequencies", "ir_intensities", "IR intensities from the dipole derivative", |c| n(if c.scf_kind() { "true" } else { "false" })),
        key!("frequencies", "resume", "keep each displaced gradient in a resume file and reuse it: true (<input stem>.freq-resume.jsonl) or a path", |_| Unset("true", "no resume file is kept")),
        // ---- [cas] / [cas.ci] / [opmp3]
        key!("cas", "n_active", "active spatial orbitals (required)", |_| Off("required")),
        key!("cas", "n_elec_active", "[n_alpha, n_beta] active electrons (required)", |_| Off("required")),
        key!("cas", "n_core", "doubly occupied orbitals below the active window", |_| Unset("3", "(N - n_alpha - n_beta) / 2")),
        key!("cas", "reference", "casscf | casci", |c| c.only(&["nevpt2"], s("casscf"), "nevpt2 only")),
        key!("cas", "canonicalize", "canonical core/virtual and natural active orbitals", |c| c.only(&["casscf"], n("false"), "casscf only")),
        key!("cas", "grad_tol", "orbital-gradient norm threshold", |_| n("1e-7")),
        key!("cas", "energy_tol", "energy-change threshold, Hartree", |_| n("1e-12")),
        key!("cas", "max_iter", "macro iterations", |_| n("300")),
        key!("cas", "max_step", "largest rotation-step element, rad", |_| n("0.2")),
        key!("cas", "optimizer", "ah | bfgs", |_| s("ah")),
        key!("cas", "integrals", "auto | direct | dense | ri", |_| s("auto")),
        key!("cas", "integral_thresh", "integral screening threshold", |c| c.when(c.on("cas", "integrals", "direct"), v(ferric_ci::casscf_ints::DEFAULT_INTEGRAL_THRESH), "only with integrals = \"direct\" (default 1e-12)")),
        key!("cas", "auxbasis", "", |_| Off("only with integrals = \"ri\", where it is required")),
        key!("cas", "stability", "follow | check | off", |_| s("follow")),
        key!("cas", "stability_max_iter", "iterations of the stability eigensolve, extended once before it gives up", |_| n("100")),
        key!("cas", "stability_max_subspace", "vectors of the stability eigensolve before a restart", |_| n("40")),
        key!("cas", "ci", "the [cas.ci] table below", |_| Off("written as [cas.ci]")),
        key!("cas.ci", "conv_thresh", "CI residual threshold", |_| n("1e-10")),
        key!("cas.ci", "max_subspace", "Davidson subspace before a restart", |_| n("50")),
        key!("cas.ci", "max_iter", "Davidson iterations", |_| n("200")),
        key!("opmp3", "reference", "hf or a functional name", |_| s("hf")),
        key!("opmp3", "x_ss", "same-spin damping (the paper's value for the reference)", |_| n("0.0")),
        key!("opmp3", "integrals", "exact | ri", |_| s("exact")),
        key!("opmp3", "auxbasis", "", |_| Off("only with integrals = \"ri\", where it is required")),
        key!("opmp3", "frozen_core", "frozen occupied orbitals of each spin", |_| n("0")),
        // ---- [md]
        key!("md", "n_steps", "time steps (required)", |_| Off("required")),
        key!("md", "dt_fs", "time step, fs", |_| v(md0().dt_fs)),
        key!("md", "thermostat", "nve | berendsen | langevin", |_| s("nve")),
        key!("md", "temperature_k", "target temperature of a thermostat, K", |_| Off("berendsen and langevin only, where it is required")),
        key!("md", "init_temperature_k", "temperature of the initial velocities, K", |c| if c.has("md", "temperature_k") { Unset("300.0", "temperature_k") } else { Unset("300.0", "atoms start at rest") }),
        key!("md", "tau_fs", "berendsen coupling time, fs", |_| Off("berendsen only, where it is required")),
        key!("md", "friction_per_ps", "langevin friction, 1/ps", |_| Off("langevin only, where it is required")),
        key!("md", "seed", "seed of the random velocities and forces", |_| v(md0().seed)),
        key!("md", "remove_com_motion", "remove the motion of the centre of mass", |_| v(md0().remove_com_motion)),
        key!("md", "stride", "write every this many steps", |_| v(md0().stride)),
        key!("md", "scf_warm_start", "start each SCF from the previous step's orbitals", |_| n("true")),
        key!("md", "trajectory", "trajectory file", |_| Unset("\"water.md.xyz\"", "<input stem>.md.xyz beside the input")),
        key!("md", "energies", "energy table", |_| Unset("\"water.md.csv\"", "<input stem>.md.csv beside the input")),
        // ---- [pcm] / [cosmo] / [external_potential] / [qmmm]
        key!("pcm", "epsilon", "dielectric constant, instead of solvent", |c| if c.has("pcm", "solvent") { Unset("78.4", "that of solvent; exclusive with it") } else { Off("required unless solvent is set") }),
        key!("pcm", "solvent", "named solvent, instead of epsilon", |_| Unset("\"water\"", "epsilon; exclusive with it")),
        key!("pcm", "lebedev_order", "surface points per atom", |_| v(ferric_pcm::PcmConfig::water().lebedev_order)),
        key!("pcm", "eps_optical", "optical dielectric constant of a TDDFT response", |c| c.when(c.is(&["tda", "tddft"]), Unset("1.776", "that of solvent; required with epsilon"), "tda and tddft only")),
        key!("cosmo", "epsilon", "dielectric constant (required)", |_| Off("required")),
        key!("cosmo", "radius_scale", "factor on the Bondi radii", |_| v(ferric_scf::cosmo::DEFAULT_RADIUS_SCALE)),
        key!("cosmo", "lebedev_order", "surface points per atom", |_| v(ferric_scf::cosmo::DEFAULT_LEBEDEV_ORDER)),
        key!("cosmo", "s_matrix_kind", "GaussianSmeared | PointCharge", |_| Set(format!("\"{:?}\"", ferric_scf::cosmo::SMatrixKind::default()))),
        key!("external_potential", "point_charges", "charges q (e) at x, y, z (Bohr); width (Bohr) makes one Gaussian", |_| Unset("[{ q = 0.5, x = 0.0, y = 0.0, z = 6.0, width = 1.5 }]", "no charges")),
        key!("external_potential", "field", "uniform field, Hartree/(e Bohr)", |_| Unset("[0.0, 0.0, 0.001]", "no field")),
        key!("qmmm", "pqr", "PQR file of the whole system (required)", |_| Off("required")),
        key!("qmmm", "qm_indices", "0-based QM atoms", |_| Unset("[0, 1, 2]", "chosen by qm_seeds and qm_radius_angstrom")),
        key!("qmmm", "qm_seeds", "0-based atoms the QM region grows from", |_| n("[]")),
        key!("qmmm", "qm_radius_angstrom", "radius around qm_seeds, Angstrom", |_| Unset("4.0", "no growth; required with qm_seeds")),
        key!("qmmm", "link_bonds", "[QM atom, MM atom] of each cut bond", |_| n("[]")),
        key!("qmmm", "boundary_scheme", "keep | delete-host | rc | rcd", |_| v(crate::config::default_boundary_scheme())),
        key!("qmmm", "polarizabilities_angstrom3", "one polarizability per atom, Angstrom^3; [] for fixed charges", |_| n("[]")),
        key!("qmmm", "thole_a", "Thole damping of the induced dipoles", |c| c.when(c.has("qmmm", "polarizabilities_angstrom3"), v(ferric_scf::polarizable::DEFAULT_THOLE_A), POLARIZABLE)),
        key!("qmmm", "polarization_exclusions", "molecule | none", |c| c.when(c.has("qmmm", "polarizabilities_angstrom3"), s("molecule"), POLARIZABLE)),
        // ---- [cdft] / [f12]
        key!("cdft", "constraint", "one { atoms, target, kind } per constraint (required)", |_| Off("required")),
        key!("cdft", "lambda_tol", "error of the constrained population, electrons", |_| v(rhf0().cdft_lambda_tol)),
        key!("cdft", "max_outer", "multiplier iterations", |_| v(rhf0().cdft_max_outer)),
        key!("cdft", "stability_descent", "leave a saddle of the constrained energy", |_| v(rhf0().cdft_stability_descent)),
        key!("cdft", "grid_radial", "radial points of the weight and XC grids", |_| Unset("75", "99 x 302 for the weight, the functional's own grid for XC")),
        key!("cdft", "grid_angular", "Lebedev points of the weight and XC grids", |_| Unset("302", "99 x 302 for the weight, the functional's own grid for XC")),
        key!("f12", "cabs", "complementary auxiliary basis (required)", |_| Off("required")),
        key!("f12", "gamma", "Slater exponent of the geminal, Bohr^-1", |c| v(ferric_mp2::f12_mp2::default_gamma(&c.basis).unwrap())),
        key!("f12", "geminal", "slater | stg-6g", |_| s("slater")),
        key!("f12", "df_aux", "fit the geminal integrals on this basis", |_| Unset("\"aug-cc-pvtz-rifit\"", "exact four-index integrals")),
        // ---- [cell]
        key!("cell", "lattice", "lattice vectors as rows, in unit (required)", |_| Off("required")),
        key!("cell", "unit", "angstrom | bohr", |_| s("angstrom")),
        key!("cell", "kmesh", "k-point mesh", |_| Unset("[1, 1, 2]", "the Gamma point")),
        key!("cell", "centring", "gamma | mp", |c| c.when(c.kpts(), s("gamma"), KPTS)),
        key!("cell", "exxdiv", "G = 0 term of the exchange: ewald | none", |_| s("ewald")),
        key!("cell", "jk", "dense | rsgdf", |_| s("dense")),
        key!("cell", "auxbasis", "fitting basis", |_| Off("only with jk = \"rsgdf\", where it is required")),
        key!("cell", "range_split", "split the exact exchange by range: false | true | lambda", |c| c.when(c.rsgdf() && c.energy(), n("false"), RSGDF)),
        key!("cell", "omega", "Ewald split of the nuclear attraction, 1/unit", |_| Unset("0.9", "from the cell volume")),
        key!("cell", "gdf_omega", "Ewald split of the fit, 1/unit, or auto", |c| c.when(c.rsgdf() && c.on("cell", "unit", "bohr"), v(ferric_pbc::rsgdf::DEFAULT_RSGDF_OMEGA), RSGDF)),
        key!("cell", "sr_column_rotation", "rotate general contractions in the short-range sums", |c| v(c.rsgdf())),
        key!("cell", "max_eri_gb", "limit of the dense integral tensor, GB", |c| c.when(!c.rsgdf(), n("0.5"), "only with jk = \"dense\"")),
        key!("cell", "ewald_start", "staged | direct", |c| c.when(c.mult > 1, s("staged"), "open-shell runs with exxdiv = \"ewald\" only")),
        key!("cell", "denominators", "shifted | unshifted", |_| Off("rimp2, rpa and pdep-rpa only, where it is required")),
        key!("cell", "frozen_core", "frozen occupied orbitals", |c| c.when(c.is(&["rimp2", "rpa", "pdep-rpa"]), n("0"), "rimp2, rpa and pdep-rpa only")),
        key!("cell", "quad_points", "RPA frequency points", |c| c.when(c.is(&["rpa", "pdep-rpa"]) && c.kpts(), v(ferric_pbc::kcorr::DEFAULT_KDRPA_QUAD_POINTS), PERIODIC_RPA)),
        key!("cell", "drpa_energy", "quadrature | plasmon | second-order", |c| c.when(c.is(&["rpa", "pdep-rpa"]) && c.kpts(), s("quadrature"), PERIODIC_RPA)),
        key!("cell", "grad_conv", "orbital-gradient threshold", |c| c.when(c.kpts(), n("1e-9"), KPTS)),
        key!("cell", "stress", "print the stress tensor", |c| c.when(c.energy(), n("false"), "energies only")),
        key!("cell", "n_radial", "radial points of the XC grid", |c| c.when(c.cell_ks(), v(ferric_pbc::dft::DEFAULT_PERIODIC_N_RADIAL), CELL_KS)),
        key!("cell", "n_angular", "Lebedev points of the XC grid", |c| c.when(c.cell_ks(), v(ferric_pbc::dft::DEFAULT_PERIODIC_N_ANGULAR), CELL_KS)),
        key!("cell", "neighbour_cutoff", "image cutoff of the XC grid, unit", |c| c.when(c.cell_ks(), Unset("12.0", "10 Bohr or the covering radius, whichever is larger"), CELL_KS)),
        key!("cell", "neighbour_switch", "width of the smooth end of that cutoff, unit; 0 is a hard one", |c| c.when(c.cell_ks(), n("0.0"), CELL_KS)),
        // ---- [memory] / [parallel] / [gpu] / [precision] / [output]
        key!("memory", "budget_gb", "memory budget, GB", |_| Unset("4.0", "FERRIC_MEM_BUDGET_GB, else 0.8 x available RAM; machine-dependent, so not written")),
        key!("memory", "three_index_budget_gb", "", |_| Off("deprecated alias of budget_gb")),
        key!("memory", "storage", "tensor storage: auto | memory | disk | recompute", |_| s("auto")),
        key!("memory", "scratch_dir", "directory for disk-backed tensors", |_| Unset("\"/tmp\"", "FERRIC_SCRATCH_DIR, else $TMPDIR, else /tmp; machine-dependent, so not written")),
        key!("parallel", "blas_threads", "OpenBLAS threads of the serial sections", |_| Unset("4", "FERRIC_BLAS_THREADS, else the rayon thread count; machine-dependent, so not written")),
        key!("gpu", "preset", "off | auto | on | mixed | auto-mixed", |c| if c.has("gpu", "mode") { Off("written as mode; a preset sets several keys at once") } else if c.has("precision", "mode") { Off("a preset sets [precision] mode too, which this file writes") } else { s("off") }),
        key!("gpu", "mode", "off | auto | on", |_| s("off")),
        key!("gpu", "device", "device index", |c| c.when(c.has("gpu", "mode"), n("0"), "only with mode = \"auto\" or \"on\" (default 0)")),
        key!("gpu", "memory_gb", "device memory limit, GB", |c| c.when(c.has("gpu", "mode"), Unset("4.0", "80% of the free device memory"), "only with mode = \"auto\" or \"on\"")),
        key!("gpu", "min_flops", "smallest product sent to the device", |c| c.when(c.has("gpu", "mode"), v(ferric_core::gpu::config::FERRIC_GPU_MIN_FLOPS_DEFAULT), "only with mode = \"auto\" or \"on\"")),
        key!("gpu", "precision", "", |_| Off("deprecated alias of [precision] mode")),
        key!("gpu", "mixed_kernels", "", |_| Off("deprecated alias of [precision] mixed_kernels")),
        key!("gpu", "backend", "ferric | cuest (SCF integrals on NVIDIA cuEST; needs --features cuest)", |_| s("ferric")),
        key!("precision", "mode", "f64 | mixed", |_| s("f64")),
        key!("precision", "mixed_kernels", "", |_| Off("only with mode = \"mixed\"")),
        key!("output", "json", "run-log path; true = <input-stem>.ferric.jsonl beside the input, false = off", |_| n("true")),
    ]
}

const RT_KICK: &str = "field = \"kick\" only";
const RT_PULSE: &str = "field = \"cw\" or \"gaussian\" only; required there";
const RT_GAUSSIAN: &str = "field = \"gaussian\" only; required there";
const RS_RPA: &str = "rs-mp2-rpa reads only n_quad, quadrature, trunc_thresh and u0 from [rpa]";

/// Sections that switch a feature on: their absence is the default, so a file
/// has one only where its minimal input does.
const FEATURE_SECTIONS: &[&str] = &[
    "cosmo",
    "pcm",
    "external_potential",
    "qmmm",
    "cell",
    "cdft",
    "f12",
];

/// The sections a run reads, in file order.
fn sections(c: &Ctx) -> Vec<&'static str> {
    if c.cell() {
        let mut out = vec!["molecule", "basis", "method", "scf"];
        out.extend(c.cell_ks().then_some("dft"));
        out.push("cell");
        out.extend((!c.energy()).then_some("optimize"));
        out.extend(c.rsgdf().then_some("memory"));
        out.push("output");
        return out;
    }
    if c.section("cdft") {
        let own = ["molecule", "basis", "method", "scf", "dft", "cdft"];
        return [&own[..], &["memory", "parallel", "output"]].concat();
    }
    let own = match c.kind.as_str() {
        "casscf" | "nevpt2" => Some(crate::cas::READ_SECTIONS),
        "opmp3" => Some(crate::opmp3::READ_SECTIONS),
        _ => None,
    };
    let mut out = vec!["molecule", "basis", "method", "scf"];
    if let Some(own) = own {
        for sec in ["cas", "cas.ci", "opmp3", "local"] {
            let top = sec.split('.').next().unwrap();
            if own.contains(&top) {
                out.push(sec);
            }
        }
        out.extend(["memory", "parallel", "output"]);
        return out;
    }
    let mp2_kinds = [
        "rimp2",
        "mp3",
        "oo-rimp2",
        "att-rimp2",
        "mp2-v",
        "scs-mp2",
        "scs-mp2-2terfc",
        "laplace-mp2",
        "laplace-sos-mp2",
        "rs-mp2-rpa",
        "ccsd",
        "ccd",
        "ccsd(t)",
        "eom-ccsd",
        "cc2",
        "adc2",
        "linlccd",
        "drpa",
        "rpax",
        "wb97x-l-v",
        "b2plyp",
        "dsd-pbep86",
        "tda",
        "tddft",
    ];
    if c.scf_kind() || c.ks_grid() {
        out.push("dft");
    }
    if c.is(&mp2_kinds) {
        out.push("mp2");
    }
    // MP2-F12 is canonical on the Coulomb metric: it refuses both sections.
    let plain_energy = c.energy() && !c.section("f12");
    if c.is(&methods::kinds(|m| m.local)) && plain_energy {
        out.push("local");
    }
    if c.is(&methods::kinds(|m| m.ri)) && plain_energy {
        out.push("ri");
    }
    if c.is(&["ccsd", "ccsd(t)", "eom-ccsd"]) {
        out.push("cc");
    }
    if c.is(&["eom-ccsd"]) {
        out.push("eom");
    }
    if c.is(&["adc2"]) {
        out.push("adc2");
    }
    if c.is(&["rt-tddft"]) {
        out.push("rt");
    }
    if c.is(&[
        "rpa",
        "pdep-rpa",
        "gw",
        "bse-tda",
        "tdhf-static-polarizability",
        "rs-mp2-rpa",
    ]) {
        out.push("rpa");
    }
    if c.is(&["gw", "bse-tda", "tdhf-static-polarizability"]) {
        out.push("gw");
    }
    if c.is(&["tda", "tddft"]) {
        out.push("tddft");
    }
    match c.task.as_str() {
        "optimize" => out.push("optimize"),
        "frequencies" => out.push("frequencies"),
        "md" => out.push("md"),
        _ => {}
    }
    out.extend(FEATURE_SECTIONS.iter().filter(|s| c.section(s)));
    out.extend(["memory", "parallel", "gpu", "precision", "output"]);
    out
}

/// The accepted keys of each table a full file may write (serde's own lists,
/// aliases removed: an alias is documented on the key it aliases).
fn serde_fields(section: &str) -> BTreeSet<&'static str> {
    let mut f = super::doc_tests::accepted_keys(section);
    for (table, alias) in super::doc_tests::SERDE_ALIASES {
        if *table == section {
            f.remove(alias);
        }
    }
    f
}

/// The marker lines around the minimal input in a file's header.
const MIN_BEGIN: &str = "# --- minimal input (begin) ---";
const MIN_END: &str = "# --- minimal input (end) ---";

/// A TOML value as one line.
fn inline(v: &toml::Value) -> String {
    match v {
        toml::Value::Table(t) => {
            let parts: Vec<String> = t
                .iter()
                .map(|(k, v)| format!("{k} = {}", inline(v)))
                .collect();
            format!("{{ {} }}", parts.join(", "))
        }
        toml::Value::Array(a) => {
            format!("[{}]", a.iter().map(inline).collect::<Vec<_>>().join(", "))
        }
        other => other.to_string(),
    }
}

/// The value `minimal` writes for `section.key`, if any.
fn minimal_value(min: &toml::Table, section: &str, key: &str) -> Option<String> {
    let mut t = min;
    for part in section.split('.') {
        t = t.get(part)?.as_table()?;
    }
    t.get(key).map(inline)
}

/// A `# key: ...` comment line.
fn note(k: &Key, why: &str) -> String {
    if k.doc.is_empty() {
        format!("# {}: not read here: {why}", k.key)
    } else {
        format!("# {}: {}; not read here: {why}", k.key, k.doc)
    }
}

/// The full file generated from one target.
fn generate(t: &Target) -> String {
    let (ctx, cfg) = Ctx::new(&t.minimal);
    let keys = keys();
    let mut out = String::new();
    out.push_str(&format!(
        "# Fully specified input: method.kind = \"{}\", task = \"{}\".\n\
         #\n\
         # Every key of every section this run reads is written at the value the\n\
         # CLI uses when the key is omitted, so this file and the minimal input\n\
         # below describe the same run. `# key = value` is a key that is unset by\n\
         # default, or that another key of this file excludes, with an example\n\
         # value. `# key: ...` is a key this run does not read. Not written at all:\n\
         # [{}],\n\
         # each of which turns a feature on when present.\n\
         #\n\
         # Generated by crates/ferric-cli/src/full_examples.rs; regenerate with\n\
         #   FERRIC_WRITE_FULL_EXAMPLES=1 cargo test -p ferric-cli --release full_example\n\
         #\n{MIN_BEGIN}\n",
        ctx.kind,
        ctx.task,
        FEATURE_SECTIONS
            .iter()
            .filter(|s| !ctx.section(s))
            .copied()
            .collect::<Vec<_>>()
            .join("], [")
    ));
    for l in t.minimal.lines() {
        out.push_str(&format!("#   {l}\n"));
    }
    out.push_str(&format!("{MIN_END}\n"));
    let run = crate::key_table::Run::of(&cfg);
    let unread = |sec: &str, key: &str| run.is_some_and(|r| !r.reads(sec).has(key));
    for sec in sections(&ctx) {
        out.push_str(&format!("\n[{sec}]\n"));
        let mut active = Vec::new();
        let mut notes = Vec::new();
        for k in keys.iter().filter(|k| k.section == sec) {
            let from_min = minimal_value(&ctx.min, sec, k.key);
            let line = match (&from_min, ctx.foreign(sec, k.key)) {
                (Some(v), _) => Set(v.clone()),
                (None, Some(why)) => Off(why),
                (None, None) => match (k.line)(&ctx) {
                    Set(_) if unread(sec, k.key) => Off(UNUSED),
                    Unset(..) if unread(sec, k.key) => Off(REFUSED),
                    line => line,
                },
            };
            match line {
                Set(v) => {
                    let mark = if from_min.is_some() {
                        " [minimal input]"
                    } else {
                        ""
                    };
                    active.push((format!("{} = {v}", k.key), format!("{}{mark}", k.doc)));
                }
                Unset(example, why) => notes.push(format!(
                    "# {} = {example}  # {}; unset: {why}",
                    k.key, k.doc
                )),
                Off(why) => notes.push(note(k, why)),
            }
        }
        // A line longer than this does not set the comment column.
        let lengths = active.iter().map(|(a, _)| a.len());
        let width = lengths.filter(|n| *n <= 60).max().unwrap_or(0);
        for (assign, doc) in &active {
            out.push_str(&format!("{assign:width$}  # {doc}\n"));
        }
        for note in &notes {
            out.push_str(note);
            out.push('\n');
        }
    }
    out
}

fn full_dir() -> PathBuf {
    super::doc_tests::repo_root().join("examples/full")
}

fn file_name(t: &Target) -> String {
    format!("{}.toml", t.name)
}

#[test]
fn full_examples_are_generated() {
    let dir = full_dir();
    let write = std::env::var_os("FERRIC_WRITE_FULL_EXAMPLES").is_some();
    if write {
        std::fs::create_dir_all(&dir).unwrap();
    }
    let mut stale = Vec::new();
    let mut expected = BTreeSet::new();
    for t in targets() {
        let path = dir.join(file_name(&t));
        expected.insert(file_name(&t));
        let text = generate(&t);
        if write {
            std::fs::write(&path, &text).unwrap();
        } else if std::fs::read_to_string(&path).ok().as_deref() != Some(text.as_str()) {
            stale.push(path.display().to_string());
        }
    }
    let present: BTreeSet<String> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        // Running an example leaves its log and geometry next to it.
        .filter(|name| name.ends_with(".toml"))
        .collect();
    let extra: Vec<&String> = present.difference(&expected).collect();
    assert!(
        stale.is_empty() && extra.is_empty(),
        "examples/full/ is out of date (stale: {stale:?}; not generated: {extra:?}); run \
         FERRIC_WRITE_FULL_EXAMPLES=1 cargo test -p ferric-cli --release full_example"
    );
}

/// One comment line that stands for a key.
struct Commented {
    section: String,
    key: String,
    /// The example of a `# key = value  # ...` line; `None` for `# key: ...`.
    example: Option<String>,
    line: String,
}

/// The `# key = value` and `# key: ...` comment lines of a file.
fn commented(text: &str) -> Vec<Commented> {
    let mut out = Vec::new();
    let mut section = String::new();
    for line in text.lines() {
        if let Some(h) = line.strip_prefix('[') {
            section = h.trim_end_matches(']').to_string();
            continue;
        }
        let Some(rest) = line.strip_prefix("# ").filter(|_| !section.is_empty()) else {
            continue;
        };
        let end = rest
            .find(|ch: char| !ch.is_ascii_alphanumeric() && ch != '_')
            .unwrap_or(rest.len());
        let (key, tail) = rest.split_at(end);
        let example = tail.strip_prefix(" = ");
        if !key.is_empty() && (example.is_some() || tail.starts_with(':')) {
            out.push(Commented {
                section: section.clone(),
                key: key.to_string(),
                example: example.map(|e| e.split("  # ").next().unwrap().to_string()),
                line: line.to_string(),
            });
        }
    }
    out
}

/// The table `section` (dotted) of a parsed file.
fn table<'a>(root: &'a toml::Table, section: &str) -> Option<&'a toml::Table> {
    let mut t = root;
    for part in section.split('.') {
        t = t.get(part)?.as_table()?;
    }
    Some(t)
}

/// Check one file's text: every section its kind reads is there, and every
/// serde field of each of its sections is a key or a comment line.
fn completeness_problems(t: &Target, text: &str) -> Vec<String> {
    let name = t.name;
    let mut problems = Vec::new();
    let root: toml::Table = match toml::from_str(text) {
        Ok(t) => t,
        Err(e) => return vec![format!("{name}: does not parse: {e}")],
    };
    if let Err(e) = toml::from_str::<Config>(text) {
        return vec![format!("{name}: is not a Config: {e}")];
    }
    let (ctx, _) = Ctx::new(&t.minimal);
    let comments = commented(text);
    let reads = sections(&ctx);
    for sec in &reads {
        let Some(written) = table(&root, sec) else {
            problems.push(format!(
                "{name}: has no [{sec}] section, which this kind reads"
            ));
            continue;
        };
        for field in serde_fields(sec) {
            let noted = comments.iter().any(|c| c.section == *sec && c.key == field);
            if !written.contains_key(field) && !noted {
                problems.push(format!(
                    "{name}: [{sec}] `{field}` is neither written nor listed in a comment"
                ));
            }
        }
    }
    for sec in root.keys().filter(|s| !reads.contains(&s.as_str())) {
        problems.push(format!(
            "{name}: writes [{sec}], which this kind does not read"
        ));
    }
    problems
}

#[test]
fn full_examples_name_every_key_of_their_sections() {
    let dir = full_dir();
    let mut problems = Vec::new();
    for t in targets() {
        let path = dir.join(file_name(&t));
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
        problems.extend(completeness_problems(&t, &text));
    }
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}

/// Every key the table names is a real field, so a renamed field cannot leave
/// a stale row that still "documents" it.
#[test]
fn full_example_table_names_only_real_fields() {
    let mut bad = Vec::new();
    for k in keys() {
        if !serde_fields(k.section).contains(k.key) {
            bad.push(format!("[{}] {}", k.section, k.key));
        }
    }
    assert!(bad.is_empty(), "table rows with no serde field: {bad:?}");
}

/// The completeness check fails when a key is dropped from a file: the
/// generated rhf file minus its `[scf] max_iter` line, and minus a comment
/// line, are each reported.
#[test]
fn full_example_completeness_catches_a_deleted_key() {
    let t = targets().into_iter().find(|t| t.name == "rhf").unwrap();
    let text = generate(&t);
    assert!(completeness_problems(&t, &text).is_empty());
    let drop_line = |pred: &dyn Fn(&str) -> bool| -> String {
        text.lines()
            .filter(|l| !pred(l))
            .map(|l| format!("{l}\n"))
            .collect()
    };
    let no_max_iter = drop_line(&|l| l.starts_with("max_iter = "));
    let p = completeness_problems(&t, &no_max_iter);
    assert!(p.iter().any(|m| m.contains("[scf] `max_iter`")), "{p:?}");
    let no_note = drop_line(&|l| l.starts_with("# cosx_grid:"));
    let p = completeness_problems(&t, &no_note);
    assert!(p.iter().any(|m| m.contains("[scf] `cosx_grid`")), "{p:?}");
}

/// The keys no file writes or shows with an example value.
const NOT_WRITTEN: &[(&str, &str, &str)] = &[
    (
        "scf",
        "cosx_fp64_multiplier",
        "only with the cosx-kern device kernel",
    ),
    (
        "memory",
        "three_index_budget_gb",
        "deprecated alias of budget_gb",
    ),
    ("gpu", "precision", "deprecated alias of [precision] mode"),
    (
        "gpu",
        "mixed_kernels",
        "deprecated alias of [precision] mixed_kernels",
    ),
    (
        "rpa",
        "eigensolver_conv_thresh",
        "deprecated, has no effect: the static eigensolve does not iterate",
    ),
];

/// Every key of every section of the input appears in some file, live or as
/// an example: a new key fails here until the table has a row and a target
/// that writes it.
#[test]
fn full_examples_together_write_every_key() {
    let mut shown: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut add = |section: &str, value: &toml::Table| {
        let keys = value.keys().cloned();
        shown.entry(section.to_string()).or_default().extend(keys);
    };
    // The rows of an array-of-tables key ([[scf.ladder]], [[cdft.constraint]]).
    let rows = |t: &toml::Table, key: &str| -> Vec<toml::Table> {
        let list = t.get(key).and_then(|v| v.as_array());
        let rows = list.into_iter().flatten().filter_map(|v| v.as_table());
        rows.cloned().collect()
    };
    for t in targets() {
        let text = generate(&t);
        let mut examples: BTreeMap<String, toml::Table> = BTreeMap::new();
        for c in commented(&text) {
            if let Some(e) = &c.example {
                let one: toml::Table = toml::from_str(&format!("{} = {e}", c.key)).unwrap();
                examples.entry(c.section).or_default().extend(one);
            }
        }
        let root: toml::Table = toml::from_str(&text).unwrap();
        for (sec, _) in super::doc_tests::SECTION_FIELDS {
            for t in table(&root, sec).into_iter().chain(examples.get(*sec)) {
                add(sec, t);
                for key in ["ladder", "constraint"] {
                    for row in rows(t, key) {
                        add(&format!("{sec}.{key}"), &row);
                    }
                }
            }
        }
    }
    let mut missing = BTreeSet::new();
    for (sec, _) in super::doc_tests::SECTION_FIELDS {
        for field in serde_fields(sec) {
            if !shown.get(*sec).is_some_and(|k| k.contains(field)) {
                missing.insert((*sec, field));
            }
        }
    }
    let excused: BTreeSet<(&str, &str)> = NOT_WRITTEN.iter().map(|(s, k, _)| (*s, *k)).collect();
    assert_eq!(missing, excused, "keys no file writes, against NOT_WRITTEN");
}

/// Uncommenting any one `# key = value` line gives a file that still parses,
/// so each example value has the key's type.
#[test]
fn commented_example_values_parse() {
    let mut problems = Vec::new();
    for t in targets() {
        let text = generate(&t);
        for c in commented(&text) {
            let Some(example) = &c.example else { continue };
            let live = format!("{} = {example}", c.key);
            let changed = text.replacen(&c.line, &live, 1);
            // The first line that reads the same may sit in another section;
            // the key names there are the same, so the check is too.
            if let Err(e) = toml::from_str::<Config>(&changed) {
                problems.push(format!("{}: [{}] {live}: {e}", t.name, c.section));
            }
        }
    }
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}

#[test]
fn full_examples_load() {
    use ferric_integrals::capability::{spherical_aux_only, SPHERICAL_AUX_ONLY};
    let dir = full_dir();
    let root = super::doc_tests::repo_root();
    let mut problems = Vec::new();
    for t in targets() {
        // A generated fitting basis reads the geometry while the input loads,
        // and the test does not run in the repository root.
        let text = std::fs::read_to_string(dir.join(file_name(&t))).unwrap();
        let absolute = format!("xyz = \"{}/testdata/", root.display());
        let path = std::env::temp_dir().join(format!("ferric-full-{}.toml", std::process::id()));
        std::fs::write(&path, text.replace("xyz = \"testdata/", &absolute)).unwrap();
        let loaded = load_config(path.to_str().unwrap());
        std::fs::remove_file(&path).unwrap();
        match loaded {
            Ok(cfg) => {
                if !root.join(&cfg.molecule.xyz).is_file() {
                    problems.push(format!("{}: xyz {:?} not found", t.name, cfg.molecule.xyz));
                }
                if let Err(e) = cfg.validate_cli_wired_keys() {
                    problems.push(format!("{}: {e}", t.name));
                }
            }
            // The published wheels' libint2 takes no generated fitting basis.
            Err(e) if spherical_aux_only() && e.contains(SPHERICAL_AUX_ONLY) => {}
            Err(e) => problems.push(format!("{}: {e}", t.name)),
        }
    }
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}
