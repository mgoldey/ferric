#![allow(rustdoc::broken_intra_doc_links, rustdoc::private_intra_doc_links)]
//! Export of ferric results to downstream formats.
//!
//! - **Gaussian cube files** ([`cube`]) — volumetric data (densities, MOs) on a
//!   regular grid, for visualization.
//! - **GTO evaluation** ([`gto_eval`]) — basis-function values on an arbitrary grid,
//!   the shared kernel behind cube and ML export.
//! - **NPZ ML-feature export** ([`ml`]) — a bundle of machine-learning-ready arrays
//!   (MO coefficients, orbital energies, PDEP eigenvectors, ESP, polarizability
//!   tensors, Hirshfeld/Löwdin charges, density matrix) for conditioning generative
//!   models on quantum-chemical features.

/// Gaussian cube file writer for volumetric data (densities, MOs).
pub mod cube;
/// GTO basis-function evaluation on arbitrary real-space grids.
pub mod gto_eval;
/// NPZ export of ML-ready arrays (MOs, ESP, polarizability, charges).
pub mod ml;
/// Writing a PDEP-RPA property bundle (NPZ file, eigenpotential cubes).
pub mod pdep_bundle;

pub use cube::{export_cube, export_mo_cubes, GridSpec};
pub use gto_eval::{eval_basis_on_grid, nbasis as eval_nbasis, GtoEvalError};
pub use ml::export_npz;

use ferric_core::basis::BasisSet;
use ferric_core::mol::Molecule;
use ndarray::Array3;

/// Export a real-space function f(r) = Σ_P c_P · χ_P(r) to a Gaussian cube file.
///
/// `coeffs` are the basis-set coefficients (one per basis function, in the order
/// matching `eval_basis_on_grid`). `bs` is the basis the coefficients are in
/// (typically the auxiliary basis, where f is the charge density of a PDEP
/// mode; its Coulomb potential, not f itself, is the eigenpotential).
pub fn export_basis_function_cube(
    path: &str,
    mol: &Molecule,
    bs: &BasisSet,
    grid: &GridSpec,
    coeffs: &[f64],
    comment: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let chi = eval_basis_on_grid(mol, bs, grid)?;
    let nbf = chi.nrows();
    if coeffs.len() != nbf {
        return Err(format!(
            "coefficient length {} does not match basis size {}",
            coeffs.len(),
            nbf
        )
        .into());
    }
    // f[g] = Σ_P c_P · χ[P, g]
    let coeff_arr = ndarray::ArrayView1::from(coeffs);
    let f_flat = coeff_arr.dot(&chi); // shape (n_grid,)

    let mut data = Array3::<f64>::zeros((grid.n_x, grid.n_y, grid.n_z));
    for ix in 0..grid.n_x {
        for iy in 0..grid.n_y {
            for iz in 0..grid.n_z {
                let g = (ix * grid.n_y + iy) * grid.n_z + iz;
                data[[ix, iy, iz]] = f_flat[g];
            }
        }
    }
    cube::export_cube(path, mol, grid, &data, comment)?;
    Ok(())
}
