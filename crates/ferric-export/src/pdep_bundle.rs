//! Writing a PDEP-RPA property bundle: the NPZ feature file and the
//! eigenpotential cube files.
//!
//! The data (`PdepProperties`, `PropertyInputs`, `PdepRpaResult`) is computed
//! and owned by `ferric-rpa`; this module only turns it into files, so the
//! method crate no longer depends on the writer. The CLI (`[rpa] export_npz`)
//! and the Python `run_pdep_rpa(export_npz=...)` both call it, so the files are
//! the same by construction.

use crate::ml::{
    C6Export, C6Provenance, ChargeSchemes, DispersionBundle, NpzBundle, PolarizabilityBundle,
};
use ferric_core::basis::BasisSet;
use ferric_core::mol::Molecule;
use ferric_rpa::property_bundle::{PdepProperties, PropertyInputs, PropertyReporter};
use ferric_rpa::PdepRpaResult;
use ferric_scf::result::Spin;

/// Write the NPZ feature bundle: the property arrays plus the reference's MOs
/// and density, the PDEP eigenpotentials and the result certificate.
///
/// Under MPI only the artifact writer (rank 0, `writes_artifacts`) writes; the
/// other ranks return [`NpzWrite::OtherRank`] having written nothing, since N
/// ranks replacing one path would race each other's renames. Callers report
/// the file only on [`NpzWrite::Written`].
pub fn write_pdep_npz(
    path: &str,
    inp: &PropertyInputs,
    props: &PdepProperties,
    rpa_result: &PdepRpaResult,
    certificate_json: &str,
) -> Result<NpzWrite, crate::cube::ExportError> {
    if !ferric_core::parallel::writes_artifacts() {
        return Ok(NpzWrite::OtherRank);
    }
    let result = inp.result;
    let restricted = result.spin == Spin::Restricted;
    let dm_ref = props.density_matrix.then(|| result.density_total());
    let bundle = NpzBundle {
        mo_coeffs: restricted.then(|| result.mos_r()),
        orbital_energies: restricted.then(|| result.eps_r()),
        pdep_eigenvectors: Some(&rpa_result.eigenpotentials),
        boys_coeffs: None,
        orbital_centers: props.orbital_centers.as_ref(),
        orbital_spreads: props.orbital_spreads.as_deref(),
        density_second_moment: props.density_second_moment.as_ref(),
        coords: Some(&props.coords),
        atomic_numbers: Some(&props.atomic_numbers),
        density_matrix: dm_ref,
        dipole: props.dipole.as_ref(),
        charges: ChargeSchemes {
            hirshfeld: props.hirshfeld.as_deref(),
            lowdin: props.lowdin.as_deref(),
            mulliken: props.mulliken.as_deref(),
            chelpg: props.chelpg.as_deref(),
            resp: props.resp.as_deref(),
        },
        polarizability: PolarizabilityBundle {
            esp_atoms: props.esp_atoms.as_deref(),
            esp_surface: props.esp_surface.as_deref(),
            esp_points: props.esp_points.as_ref(),
            alpha_tensor: props.alpha_tensor.as_ref(),
            electric_field: props.electric_field.as_deref(),
            alpha_atomic: props.alpha_atomic.as_deref(),
            alpha_ct: props.alpha_ct.as_ref(),
        },
        dispersion: DispersionBundle {
            // All-or-nothing: the provenance is non-Option inside `C6Export`,
            // so the arrays are never written without their partition/source.
            c6: props.c6.as_ref().map(|c| C6Export {
                provenance: C6Provenance {
                    partition: c.partition,
                    source: c.source,
                },
                c6_freqs: c.freqs.as_slice(),
                c6_weights: c.weights.as_slice(),
                alpha_atomic_dynamic: c.alpha_atomic_dynamic.as_slice(),
                alpha_ct_dynamic: c.alpha_ct_dynamic.as_deref(),
                c6_iso: &c.c6_iso,
                c6_aniso: c.c6_aniso.as_slice(),
                c6_molecular_iso: c.c6_molecular_iso,
            }),
        },
        certificate: Some(certificate_json),
    };
    crate::export_npz(path, &bundle).map(|()| NpzWrite::Written)
}

/// What [`write_pdep_npz`] did on this process.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NpzWrite {
    /// This process wrote the file.
    Written,
    /// Another MPI rank writes the file; this one wrote nothing.
    OtherRank,
}

/// Cube-export settings for the eigenpotentials.
#[derive(Debug, Clone, Copy)]
pub struct EigpotCubeSpec {
    /// Grid spacing, Bohr.
    pub spacing: f64,
    /// Margin beyond the bounding box, Bohr.
    pub margin: f64,
    /// Number of leading eigenpotentials to write (capped at the number kept).
    pub count: usize,
}

impl Default for EigpotCubeSpec {
    fn default() -> Self {
        Self {
            spacing: 0.2,
            margin: 4.0,
            count: 10,
        }
    }
}

/// Write the leading PDEP eigenpotentials' charge densities as cube files
/// `{prefix}_eigpot_{NNN}.cube`. Returns the paths written; a file that cannot
/// be written is a warning. Under MPI only the artifact writer (rank 0) writes;
/// the other ranks return an empty list.
pub fn export_eigenpotential_cubes(
    prefix: &str,
    spec: &EigpotCubeSpec,
    mol: &Molecule,
    aux_name: &str,
    aux_bs: &BasisSet,
    rpa_result: &PdepRpaResult,
    rep: &mut dyn PropertyReporter,
) -> Vec<String> {
    use crate::cube::GridSpec;
    use crate::export_basis_function_cube;
    if !ferric_core::parallel::writes_artifacts() {
        return Vec::new();
    }
    let n_export = spec.count.min(rpa_result.n_eigenpotentials);
    let grid = GridSpec::bounding_box(mol, spec.margin, spec.spacing);
    rep.info(&format!(
        "Exporting {} eigenpotential cubes (grid {}×{}×{}, spacing {} Bohr)…",
        n_export, grid.n_x, grid.n_y, grid.n_z, spec.spacing
    ));
    let mut written = Vec::new();
    for alpha in 0..n_export {
        let coeffs: Vec<f64> = rpa_result
            .eigenpotentials
            .column(alpha)
            .iter()
            .copied()
            .collect();
        let lam = rpa_result.eigenvalues_static[alpha];
        let path = format!("{prefix}_eigpot_{:03}.cube", alpha);
        let comment = format!(
            "PDEP eigenpotential α={alpha} λ(0)={lam:.6}: its charge density (basis {aux_name})"
        );
        if let Err(e) = export_basis_function_cube(&path, mol, aux_bs, &grid, &coeffs, &comment) {
            rep.warn(&format!("  warning: failed to write {}: {}", path, e));
        } else {
            rep.info(&format!("  wrote {} (λ(0)={:.6})", path, lam));
            written.push(path);
        }
    }
    written
}
