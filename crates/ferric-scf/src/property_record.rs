//! The record of molecular properties a calculation can hand to a file writer or
//! a front end, and the sink for the messages printed while it is computed.
//!
//! Plain arrays only. `ferric_rpa::property_bundle` computes the record on a
//! PDEP-RPA reference and re-exports these types; `ferric_export::pdep_bundle`
//! writes it. Both crates build on this one, so neither needs the other.

use ndarray::Array2;

type Tensor3 = [[f64; 3]; 3];

/// Sink for the progress lines and warnings of the property computation.
pub trait PropertyReporter {
    /// A progress / result line (the CLI prints it to stdout).
    fn info(&mut self, msg: &str);
    /// A warning (the CLI prints it to stderr). The text carries its own
    /// `warning:` prefix.
    fn warn(&mut self, msg: &str);
}

/// Prints [`PropertyReporter::info`] to stdout and
/// [`PropertyReporter::warn`] to stderr.
pub struct StdReporter;

impl PropertyReporter for StdReporter {
    fn info(&mut self, msg: &str) {
        println!("{msg}");
    }
    fn warn(&mut self, msg: &str) {
        eprintln!("{msg}");
    }
}

/// The C6 / dynamic-α block of the bundle with its provenance.
#[derive(Debug, Clone)]
pub struct C6Properties {
    /// Atomic partition that produced the per-atom arrays (`"becke"` / `"hirshfeld"`).
    pub partition: &'static str,
    /// α(iω) source (`"ts"` / `"pdep"` / `"mbd"`).
    pub source: &'static str,
    /// Functional of the free atoms behind the volume ratios (`"ts"` and
    /// `"mbd"` sources; `None` for `"pdep"`, which uses none).
    pub free_atom_functional: Option<String>,
    /// Imaginary-frequency nodes.
    pub freqs: Vec<f64>,
    /// Quadrature weights.
    pub weights: Vec<f64>,
    /// Per-atom α^A(iω), `[natoms][nfreq]`.
    pub alpha_atomic_dynamic: Vec<Vec<Tensor3>>,
    /// α_CT(iω), `[nfreq]` (PDEP source only).
    pub alpha_ct_dynamic: Option<Vec<Tensor3>>,
    /// Per-atom-pair isotropic C6, (N, N).
    pub c6_iso: Array2<f64>,
    /// Per-atom-pair anisotropic C6, `[N][N]` 3x3.
    pub c6_aniso: Vec<Vec<Tensor3>>,
    /// Molecular isotropic C6.
    pub c6_molecular_iso: f64,
}

/// The computed bundle. A `None` field was not requested or failed (a failure
/// is also listed in [`Self::gaps`]).
#[derive(Debug, Clone, Default)]
pub struct PdepProperties {
    /// Atomic coordinates (N, 3), Bohr.
    pub coords: Array2<f64>,
    /// Atomic numbers.
    pub atomic_numbers: Vec<usize>,
    /// ESP at the nuclei.
    pub esp_atoms: Option<Vec<f64>>,
    /// ESP on the surface shell.
    pub esp_surface: Option<Vec<f64>>,
    /// The shell's points (N, 3), Bohr.
    pub esp_points: Option<Array2<f64>>,
    /// Electric field at the nuclei, one `[x, y, z]` per atom.
    pub electric_field: Option<Vec<[f64; 3]>>,
    /// Molecular static polarizability.
    pub alpha_tensor: Option<Tensor3>,
    /// Per-atom intrinsic Becke polarizability.
    pub alpha_atomic: Option<Vec<Tensor3>>,
    /// Charge-transfer remainder `alpha_tensor - sum(alpha_atomic)`.
    pub alpha_ct: Option<Tensor3>,
    /// Whether the AO density matrix was requested.
    pub density_matrix: bool,
    /// Molecular dipole.
    pub dipole: Option<[f64; 3]>,
    /// Löwdin charges.
    pub lowdin: Option<Vec<f64>>,
    /// Hirshfeld charges.
    pub hirshfeld: Option<Vec<f64>>,
    /// Atoms whose Hirshfeld proatom was the crude single-Slater model (their
    /// free-atom SCF failed), ascending. `Some(empty)` when every atom used
    /// its SCF proatom; `None` when the charges were not computed.
    pub hirshfeld_fallback_atoms: Option<Vec<usize>>,
    /// Mulliken charges.
    pub mulliken: Option<Vec<f64>>,
    /// CHELPG charges.
    pub chelpg: Option<Vec<f64>>,
    /// RESP charges.
    pub resp: Option<Vec<f64>>,
    /// C6 block.
    pub c6: Option<C6Properties>,
    /// Orbital centroids (nmo, 3) (restricted references).
    pub orbital_centers: Option<Array2<f64>>,
    /// Orbital spreads (restricted references).
    pub orbital_spreads: Option<Vec<f64>>,
    /// Density second moment (3, 3) about the origin.
    pub density_second_moment: Option<Array2<f64>>,
    /// Requested properties that failed, one message each.
    pub gaps: Vec<String>,
}
