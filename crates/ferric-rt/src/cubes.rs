//! Density snapshots as Gaussian cube files, written by a second thread while
//! the propagation goes on.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::sync_channel;

use ferric_core::basis::BasisSet;
use ferric_core::memory::{check_alloc, resolve_budget_bytes};
use ferric_core::mol::Molecule;
use ferric_core::FerricError;
use ferric_export::{eval_basis_on_grid, export_cube, GridSpec};
use ndarray::{s, Array2, Array3, Axis, Zip};

use crate::hamiltonian::refuse;

/// Which samples to write, and on what grid.
#[derive(Debug, Clone, PartialEq)]
pub struct DensityCubes {
    /// Files are `{prefix}_density_{step:06}.cube`.
    pub prefix: String,
    /// Write steps 0, `every`, `2 every`, ...
    pub every: usize,
    /// Grid step (Bohr).
    pub spacing: f64,
    /// Grid margin around the atoms (Bohr).
    pub margin: f64,
}

impl DensityCubes {
    /// Every 20th step on the default cube grid of `ferric-export`.
    pub fn new(prefix: impl Into<String>) -> Self {
        Self {
            prefix: prefix.into(),
            every: 20,
            spacing: ferric_export::DEFAULT_CUBE_SPACING,
            margin: ferric_export::DEFAULT_CUBE_PADDING,
        }
    }

    /// The file of one step.
    pub fn path(&self, step: usize) -> String {
        format!("{}_density_{step:06}.cube", self.prefix)
    }

    /// Refuse, before any work, settings that cannot be written.
    ///
    /// # Errors
    ///
    /// A zero `every`, a grid that is not finite and positive or does not fit
    /// the memory budget, or a prefix whose directory does not exist.
    pub fn check(&self, mol: &Molecule) -> Result<(), FerricError> {
        if self.every == 0 {
            return Err(refuse("density_every must be at least 1"));
        }
        if !(self.spacing.is_finite() && self.spacing > 0.0) {
            return Err(refuse("cube_spacing must be positive"));
        }
        if !(self.margin.is_finite() && self.margin >= 0.0) {
            return Err(refuse("cube_margin must not be negative"));
        }
        let dir = Path::new(&self.prefix).parent();
        if let Some(dir) = dir.filter(|d| !d.as_os_str().is_empty() && !d.is_dir()) {
            return Err(refuse(&format!(
                "density_cubes: {} is not a directory",
                dir.display()
            )));
        }
        let grid = self.grid(mol);
        let values = grid.n_x.saturating_mul(grid.n_y).saturating_mul(grid.n_z);
        check_alloc(
            "density cube (raise cube_spacing to shrink it)",
            values.saturating_mul(8),
            resolve_budget_bytes(None),
        )
    }

    fn grid(&self, mol: &Molecule) -> GridSpec {
        GridSpec::bounding_box(mol, self.margin, self.spacing)
    }
}

/// One density on its way to the writer.
struct Snapshot {
    step: usize,
    time: f64,
    density: Array2<f64>,
}

/// Takes `(step, time, density)` of every sample.
pub(crate) type Sink<'a> = dyn FnMut(usize, f64, &Array2<f64>) -> Result<(), FerricError> + 'a;

/// Run `propagate` with a sink that passes the chosen samples to a writer
/// thread. Returns its result with the time and path of each file.
///
/// The sink copies the density and returns. It waits only when the copies not
/// yet written fill a quarter of the memory budget. An error on either side
/// stops the other at its next snapshot; files already written stay.
///
/// Under MPI only the rank that writes artifacts does, and the others return
/// no files.
pub(crate) fn with_writer<R>(
    cubes: &DensityCubes,
    mol: &Molecule,
    basis: &BasisSet,
    samples: usize,
    nao: usize,
    propagate: impl FnOnce(&mut Sink<'_>) -> Result<R, FerricError>,
) -> Result<(R, Vec<(f64, String)>), FerricError> {
    cubes.check(mol)?;
    if !ferric_core::parallel::writes_artifacts() {
        return Ok((propagate(&mut |_, _, _| Ok(()))?, Vec::new()));
    }
    let bytes = nao.saturating_mul(nao).saturating_mul(8).max(1);
    let depth = (resolve_budget_bytes(None) / 4 / bytes).clamp(1, samples.clamp(1, 1 << 16));
    let (tx, rx) = sync_channel::<Snapshot>(depth);
    let cancelled = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let cancelled = &cancelled;
        let writer = std::thread::Builder::new()
            .name("density-cubes".into())
            .spawn_scoped(scope, move || -> Result<Vec<(f64, String)>, FerricError> {
                let mut files = Vec::new();
                for snapshot in rx {
                    if cancelled.load(Ordering::Relaxed) {
                        break;
                    }
                    files.push((snapshot.time, write(cubes, mol, basis, &snapshot)?));
                }
                Ok(files)
            })
            .map_err(FerricError::Io)?;
        let out = propagate(&mut |step, time, density| {
            if step % cubes.every != 0 {
                return Ok(());
            }
            let density = density.clone();
            tx.send(Snapshot {
                step,
                time,
                density,
            })
            .map_err(|_| refuse("the density cube writer stopped"))
        });
        cancelled.store(out.is_err(), Ordering::Relaxed);
        drop(tx);
        let files = writer
            .join()
            .map_err(|_| refuse("the density cube writer panicked"))?;
        // The writer's error first: it is why the propagation stopped.
        let files = files?;
        Ok((out?, files))
    })
}

/// Evaluate one density on the grid, a plane at a time so that the orbital
/// values of the whole grid are never held, and write it.
fn write(
    cubes: &DensityCubes,
    mol: &Molecule,
    basis: &BasisSet,
    snapshot: &Snapshot,
) -> Result<String, FerricError> {
    let grid = cubes.grid(mol);
    let mut rho = Array3::<f64>::zeros((grid.n_x, grid.n_y, grid.n_z));
    for ix in 0..grid.n_x {
        let mut plane = grid.clone();
        plane.n_x = 1;
        plane.origin[0] += ix as f64 * grid.step_x[0];
        let chi = eval_basis_on_grid(mol, basis, &plane)
            .map_err(|e| FerricError::General(format!("density cube: {e}")))?;
        let d_chi = snapshot.density.dot(&chi);
        let values = (&chi * &d_chi).sum_axis(Axis(0));
        let mut out = rho.slice_mut(s![ix, .., ..]);
        Zip::from(&mut out)
            .and(
                &values
                    .into_shape_with_order((grid.n_y, grid.n_z))
                    .map_err(|e| FerricError::General(format!("density cube: {e}")))?,
            )
            .for_each(|o, &v| *o = v);
    }
    let path = cubes.path(snapshot.step);
    let comment = format!(
        "electron density (e/Bohr^3) at t = {:.6} au, step {}",
        snapshot.time, snapshot.step
    );
    export_cube(&path, mol, &grid, &rho, &comment)?;
    Ok(path)
}
